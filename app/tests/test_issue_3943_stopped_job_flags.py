"""#3943: A job that has stopped is neither paused nor being cancelled, whatever ended it."""
import signal
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

import app as app_module
import core
from tests import hypothesis_profile  # noqa: F401 - load the bounded profile
from tests.property_rules_pools import stateful_settings

FLAGS = ("paused", "cancel")
WITH_WORKER = sorted(name for name, state in core.process_state.items() if "process" in state)


class Jobs:
    """The real task registry on a data folder of its own; only the worker processes are not real."""

    def __init__(self):
        self.folder = tempfile.TemporaryDirectory()
        self.dicts = dict(core.process_state)
        self.saved = {name: dict(state) for name, state in self.dicts.items()}
        self.patches = [patch.object(core, "DATA_DIR", self.folder.name),
                        patch.object(core.project_manager, "ensure_idle_local_models_released", return_value=True),
                        patch.object(core, "_send_signal_tree"),
                        patch.object(core, "pause_resume_supported", return_value=True),
                        patch.object(core.signal, "SIGSTOP", 19, create=True),
                        patch.object(core.signal, "SIGCONT", 18, create=True)]
        for patcher in self.patches:
            patcher.start()
        self.client = TestClient(app_module.app)

    def close(self):
        for name, claim in list(core._task_claims.items()):
            core.release_gpu_task_claim(name, claim["id"] if isinstance(claim, dict) and "id" in claim else None)
        for patcher in reversed(self.patches):
            patcher.stop()
        for name, state in self.dicts.items():
            state.clear()
            state.update(self.saved[name])
        self.folder.cleanup()

    def get_wrong(self, names=None):
        """-> the stopped jobs that say something else in GET /api/status or in the dict that readers hold.

        Without names: every job, and only what the status route reads."""
        wrong = {}
        for name in names or core.process_state:
            live = core.process_state[name]
            shown = self.client.get(f"/api/status/{name}").json() if names else {**live, **core.get_task_lifecycle(name)}
            if live is not self.dicts[name]:
                wrong[name] = "another dict"
            elif not live["running"]:
                bad = [flag for flag in FLAGS if live.get(flag) or shown.get(flag)]
                if bad or shown["running"] or shown["status"] in ("running", "paused", "cancelling"):
                    wrong[name] = (*bad, shown["status"])
        return wrong


def set_flags(state):
    for flag in FLAGS:
        if flag in state:
            state[flag] = True


class EveryTaskTests(unittest.TestCase):
    def setUp(self):
        self.jobs = Jobs()
        self.addCleanup(self.jobs.close)

    def end(self, name, way):
        state = core.process_state[name]
        claim = core.reserve_background_task(name, cpu_only=True)

        def body():
            set_flags(state)
            if way == "failed":
                raise RuntimeError("synthetic failure")
        if way == "cancelled before it started":
            set_flags(state)
            core.release_gpu_task_claim(name, claim, pending_only=True)
        elif way == "claimed again inside":
            core._run_owned_background_task(name, claim, lambda: core._run_claimed_background_task(name, body))
        else:
            try:
                core._run_owned_background_task(name, claim, body)
            except RuntimeError:
                self.assertEqual("failed", way)

    def test_no_way_to_end_leaves_a_flag(self):
        for way in ("done", "failed", "cancelled before it started", "claimed again inside"):
            for name in core.process_state:
                with self.subTest(way=way, task=name):
                    self.end(name, way)
                    self.assertEqual({}, self.jobs.get_wrong([name]))

    def test_a_job_whose_worker_could_not_be_cleaned_up_has_no_flag_either(self):
        for name in core.process_state:
            with self.subTest(name):
                claim = core.reserve_background_task(name, cpu_only=True)
                set_flags(core.process_state[name])
                core.process_state[name]["_windows_cleanup_failed"] = True
                with patch.object(core, "_get_retained_windows_controls", return_value=[Mock()]), \
                        patch.object(core, "_reap_gpu_leases"):
                    self.assertFalse(core.release_gpu_task_claim(name, claim))
                    self.assertEqual({}, self.jobs.get_wrong([name]))
                    self.assertEqual("failed", core.process_state[name]["status"])
                core.release_gpu_task_claim(name, claim)

    def test_a_cancelled_job_stays_cancelled_until_the_next_start(self):
        for name, state in core.process_state.items():
            if "cancel" not in state:
                continue
            with self.subTest(name):
                state.pop("status", None)
                claim = core.reserve_background_task(name, cpu_only=True)
                state["cancel"] = True
                self.assertTrue(core.get_task_lifecycle(name)["running"])
                core.release_gpu_task_claim(name, claim)
                self.assertEqual("cancelled", core.get_task_lifecycle(name)["status"])
                claim = core.reserve_background_task(name, cpu_only=True)
                self.assertNotEqual("cancelled", core.get_task_lifecycle(name)["status"])
                core.release_gpu_task_claim(name, claim)
                self.assertNotEqual("cancelled", core.get_task_lifecycle(name)["status"])

    def test_a_stop_after_the_script_was_published_is_not_a_cancelled_job(self):
        state, claim = core.process_state["script"], core.claim_gpu_task("script")
        state["start_time"] = 1.0
        state.update(cancel=True, _script_published_cleanup_stop=True)
        core.release_gpu_task_claim("script", claim)
        self.assertEqual({}, self.jobs.get_wrong(["script"]))
        self.assertNotEqual("cancelled", core.get_task_lifecycle("script")["status"])

    def test_a_refused_start_gives_back_the_status_of_the_job_before_it(self):
        state, claim = core.process_state["script"], core.claim_gpu_task("script")
        state.update(start_time=1.0, cancel=True)
        core.release_gpu_task_claim("script", claim)
        before = dict(state)
        self.assertEqual("cancelled", core.get_task_lifecycle("script")["status"])
        refused = core.claim_gpu_task("script", defer_process_state=True)  # as the script routes do
        core.activate_background_task_claim("script", refused)
        self.assertEqual("starting", core.get_task_lifecycle("script")["status"])
        self.assertTrue(core.set_running_task_flag(state, "cancel"))
        core.release_gpu_task_claim("script", refused)
        self.assertEqual(before, state)

    def test_an_end_that_the_job_reported_itself_is_kept(self):
        for status in ("done", "failed", "partial"):
            claim = core.reserve_background_task("audio", cpu_only=True)
            core.process_state["audio"].update(status=status, cancel=True)
            core.release_gpu_task_claim("audio", claim)
            self.assertEqual((status, False), (core.get_task_lifecycle("audio")["status"],
                                               core.process_state["audio"]["cancel"]))

    def test_a_running_job_still_says_paused_and_cancelling(self):
        claim = core.reserve_background_task("script", cpu_only=True)
        state = core.process_state["script"]
        state["running"] = True
        for flag in FLAGS:
            self.assertTrue(core.set_running_task_flag(state, flag))
        shown = self.jobs.client.get("/api/status/script").json()
        self.assertEqual((True, True, True), (shown["running"], shown["paused"], shown["cancel"]))
        core.release_gpu_task_claim("script", claim)
        self.assertEqual({}, self.jobs.get_wrong(["script"]))

    def test_a_cancel_at_the_moment_of_the_end_leaves_no_flag(self):
        state = core.process_state["review"]
        for _ in range(60):
            claim = core.reserve_background_task("review", cpu_only=True)
            state.update(running=True)
            gate = threading.Barrier(3)

            def end(gate=gate, claim=claim):
                gate.wait()
                core.release_gpu_task_claim("review", claim)

            def press(flag, gate=gate):
                gate.wait()
                for _ in range(5):
                    core.set_running_task_flag(state, flag)
            threads = [threading.Thread(target=end), *(threading.Thread(target=press, args=(flag,)) for flag in FLAGS)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual((False, False, False), (state["running"], state["paused"], state["cancel"]))

    def test_a_cancel_of_a_persona_job_that_has_just_ended_changes_nothing(self):
        class JustEnded(dict):
            """The job ends between the two looks of the route: the first one still says that it runs."""
            def __getitem__(self, key):
                return True if key == "running" else super().__getitem__(key)

        state = JustEnded(core.process_state["persona"], running=False, cancel=False, logs=[])
        with patch.dict(core.process_state, persona=state):
            answer = self.jobs.client.post("/api/cancel_persona", json={})
        self.assertEqual(({"status": "idle"}, False, []), (answer.json(), state["cancel"], state["logs"]))

    def test_a_batch_goes_on_unpaused_when_its_paused_worker_dies(self):
        self.jobs.patches[2].stop()  # A real worker this time.
        try:
            claim = core.reserve_background_task("batch_script", cpu_only=True)
            state, seen = core.process_state["batch_script"], []

            def kill_paused():
                while not state.get("process"):
                    pass
                state["paused"] = True
                if sys.platform == "win32":
                    state["process"].kill()
                else:
                    core._send_signal_tree(state["process"], signal.SIGKILL)

            def run():
                threading.Thread(target=kill_paused).start()
                core._stream_subprocess_to_logs(
                    [sys.executable, "-c", "import time; time.sleep(60)"], self.jobs.folder.name, state)
                seen.append((state["running"], state["paused"]))
            core._run_owned_background_task("batch_script", claim, run)
        finally:
            self.jobs.patches[2].start()
        self.assertEqual([(True, False)], seen)
        self.assertEqual({}, self.jobs.get_wrong(["batch_script"]))


class FlagMachine(RuleBasedStateMachine):
    """Any series of start, pause, resume, cancel, kill and finish, for any task."""

    def __init__(self):
        super().__init__()
        self.jobs = Jobs()
        self.claims = {}

    def teardown(self):
        for name, claim in self.claims.items():
            core.release_gpu_task_claim(name, claim)
        self.jobs.close()

    @rule(name=st.sampled_from(sorted(core.process_state)))
    def start(self, name):
        try:
            self.claims[name] = core.reserve_background_task(name, cpu_only=True)
        except HTTPException:
            return
        state = core.process_state[name]
        state["running"] = True
        if name in WITH_WORKER:
            state.update(process=Mock(pid=4_000_000, poll=lambda: None), pid=4_000_000)

    @rule(name=st.sampled_from(WITH_WORKER), action=st.sampled_from(("pause", "resume", "cancel", "cancel batch")))
    def press(self, name, action):
        """Also on a job that stopped or never ran: an old page still shows its buttons."""
        try:
            if action == "pause":
                core._pause_task(name, "Not running.", "Starting.", name)
            elif action == "resume":
                core._resume_task(name, "Not running.", name)
            elif action == "cancel":
                core._cancel_task(name, "Not running.", "Ended.")
            else:
                core._batch_cancel_helper(name)
        except HTTPException:
            pass

    @precondition(lambda self: self.claims)
    @rule(data=st.data(), end=st.sampled_from((None, "done", "failed", "idle")), worker_gone=st.booleans())
    def finish(self, data, end, worker_gone):
        name = data.draw(st.sampled_from(sorted(self.claims)))
        state = core.process_state[name]
        if end and "status" in state:
            state["status"] = end
        if worker_gone and "process" in state:
            state.update(process=None, pid=None)
        core.release_gpu_task_claim(name, self.claims.pop(name))

    @invariant()
    def no_stopped_job_contradicts_itself(self):
        assert self.jobs.get_wrong() == {}


FlagMachine.TestCase.settings = stateful_settings(30, 20)


class FlagSeriesTests(FlagMachine.TestCase):
    pass


if __name__ == "__main__":
    unittest.main()
