"""Machine 4 of Round 3: Jobs Hypothesis RuleBasedStateMachine against real HTTP routes.

Drives real job admission, lifecycle, and crash-recovery routes:
- Script generation: ``POST /api/generate_script`` (fresh and ``start_over=True``),
  ``POST /api/generate_script/pause``, ``POST /api/generate_script/resume``,
  ``POST /api/generate_script/cancel`` (with valid, absent, or stale
  ``expected_claim_id``), ``GET /api/status``, ``GET /api/status/script``.
- Audio generation: ``POST /api/generate_batch``,
  ``POST /api/chunks/{index}/generate``, ``POST /api/cancel_audio``,
  ``GET /api/status/audio``, ``GET /api/chunks``.
- App stops in between: abruptly kills any live worker subprocess, clears
  in-memory task state while leaving on-disk files as they were at crash time,
  runs ``app._recover_startup_state()``, and verifies recovery and clean
  restart of subsequent jobs.

Exposed directly as ``RuleBasedStateMachine.TestCase`` so both CI and nightly
fresh runs discover it automatically.
"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import sys
import threading
import time
from contextlib import ExitStack
from tests.refactor_patch_helpers import get_editor_family, patch_family
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

import core
import routers.editor as editor_router
import routers.script as script_router
from tests import hypothesis_profile
from tests.property_rules_pools import stateful_settings
from tests.property_rules_state_harness import IsolatedAppSession, write_json, write_tiny_wav
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


# A wait ends as soon as its state is there, so a long limit costs nothing on a slow or paused CI runner.
WAIT_SECONDS = 60.0

# Tiny real child process for script generation: finishes worker handoff if
# --active-run-id is passed (matching three_pass_generate.py), writes a ready
# marker, then waits for a finish marker (exiting 0) or a POSIX signal.
_DUMMY_SCRIPT_WORKER = (
    "import os, pathlib, sys, time\n"
    "ready = pathlib.Path(sys.argv[1])\n"
    "finish = pathlib.Path(sys.argv[2])\n"
    "data_dir = sys.argv[3]\n"
    "run_id = None\n"
    "if '--active-run-id' in sys.argv:\n"
    "    idx = sys.argv.index('--active-run-id')\n"
    "    if idx + 1 < len(sys.argv):\n"
    "        run_id = sys.argv[idx + 1]\n"
    "if run_id:\n"
    "    from book_state_transaction import finish_book_worker_handoff\n"
    "    finish_book_worker_handoff(data_dir, run_id)\n"
    "ready.write_text(str(os.getpid()), encoding='utf-8')\n"
    "sys.stdout.write('worker ready\\n'); sys.stdout.flush()\n"
    "deadline = time.monotonic() + 300.0\n"
    "while time.monotonic() < deadline:\n"
    "    with open(str(ready) + '.beats', 'ab') as beats: beats.write(b'.')\n"
    "    if finish.exists():\n"
    "        sys.stdout.write('worker done\\n'); sys.stdout.flush()\n"
    "        sys.exit(0)\n"
    "    time.sleep(0.02)\n"
    "sys.exit(0)\n"
)

_SOURCE_TEXT = (
    "Clara Vance stepped onto the jetty at dawn.\n\n"
    "“Keep the lantern steady,” Clara said.\n\n"
    "“The ferry arrives soon,” Arthur replied."
)


def _seed_jobs_book(data_dir: Path) -> None:
    uploads = data_dir / "uploads"
    uploads.mkdir(exist_ok=True)
    source_path = uploads / "harbor_jobs.txt"
    source_path.write_text(_SOURCE_TEXT, encoding="utf-8")

    write_json(data_dir / "state.json", {
        "active_book_id": "synthetic-jobs-book",
        "book_generation": "gen-jobs-1",
        "input_file_path": str(source_path),
    })
    script = [
        {"speaker": "NARRATOR", "text": "Clara Vance stepped onto the jetty at dawn.", "instruct": ""},
        {"speaker": "CLARA VANCE", "text": "Keep the lantern steady,", "instruct": "calm"},
        {"speaker": "ARTHUR PENDLETON", "text": "The ferry arrives soon,", "instruct": "steady"},
    ]
    write_json(data_dir / "annotated_script.json", script)
    write_json(data_dir / "voice_config.json", {
        "NARRATOR": {"type": "custom", "voice": "Ryan"},
        "CLARA VANCE": {"type": "custom", "voice": "Serena"},
        "ARTHUR PENDLETON": {"type": "custom", "voice": "Eric"},
    })
    chunks = [
        {
            "id": i,
            "uid": f"job-uid-{i}",
            "speaker": row["speaker"],
            "text": row["text"],
            "instruct": row["instruct"],
            "status": "pending",
            "audio_path": None,
            "error": None,
        }
        for i, row in enumerate(script)
    ]
    write_json(data_dir / "chunks.json", chunks)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_until(predicate, timeout: float = WAIT_SECONDS, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class JobsStateMachine(RuleBasedStateMachine):
    """If this breaks, cancelling, pausing, resuming, or restarting after a crash leaves jobs wedged or chunks stuck generating (audio worker is a synchronized stub).

    Promise: app/routers/script.py (`start_script_generation`, `_cancel_admitted_script`); app/routers/editor.py (`generate_batch_endpoint`, `_apply_audio_cancel`); app/core.py (`_pause_task`, `_cancel_task`, `run_process`); app/app.py (`reset_stuck_chunks`, `_recover_startup_state`).
    """

    def __init__(self):
        super().__init__()
        self.session: IsolatedAppSession | None = None
        self.patches: list = []
        self.editor_patch_stack = ExitStack()
        self.bg_threads: list[threading.Thread] = []
        self.script_running = False
        self.script_paused = False
        self.script_claim_id: str | None = None
        self.script_seq = 0
        self.script_ready_path: Path | None = None
        self.script_finish_path: Path | None = None
        self.audio_running = False
        self.audio_release_event: threading.Event | None = None
        self.audio_started_event: threading.Event | None = None
        self.audio_target_indices: list[int] = []
        self.done_uids: set[str] = set()
        self.book_token: str | None = None
        self.stale_claim_ids: list[str] = []

    def _kill_live_script_subprocess(self) -> None:
        proc = core.process_state["script"].get("process")
        worker_pid = None
        if self.script_ready_path is not None and self.script_ready_path.exists():
            try:
                worker_pid = int(self.script_ready_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                worker_pid = None
        if proc is not None and proc.poll() is None:
            try:
                if core.pause_resume_supported():
                    core._resume_if_paused(core.process_state["script"], proc)
                if sys.platform != "win32":
                    core._send_signal_tree(proc, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=WAIT_SECONDS)
            except OSError:
                pass
        if worker_pid is not None and sys.platform != "win32":
            _wait_until(lambda: not _pid_alive(worker_pid))

    def _count_beats(self) -> int:
        beats = Path(f"{self.script_ready_path}.beats")
        return beats.stat().st_size if beats.exists() else 0

    def _release_audio_worker(self) -> None:
        if self.audio_release_event is not None:
            self.audio_release_event.set()

    def _join_bg_threads(self) -> None:
        self._release_audio_worker()
        for t in self.bg_threads:
            t.join(timeout=WAIT_SECONDS)
        self.bg_threads.clear()

    def teardown(self):
        self._kill_live_script_subprocess()
        self._join_bg_threads()
        for p in reversed(self.patches):
            p.__exit__(None, None, None)
        self.patches.clear()
        self.editor_patch_stack.close()
        if self.session is not None:
            self.session.close()
            self.session = None

    def _install_job_hooks(self) -> None:
        for p in reversed(self.patches):
            p.__exit__(None, None, None)
        self.patches.clear()
        self.editor_patch_stack.close()
        self.editor_patch_stack = ExitStack()

        def fake_build_command(*_args, **_kwargs):
            self.script_seq += 1
            ready = self.session.data_dir / f"_worker_ready_{self.script_seq}"
            finish = self.session.data_dir / f"_worker_finish_{self.script_seq}"
            ready.unlink(missing_ok=True)
            finish.unlink(missing_ok=True)
            self.script_ready_path = ready
            self.script_finish_path = finish
            return [sys.executable, "-c", _DUMMY_SCRIPT_WORKER, str(ready), str(finish), str(self.session.data_dir)]

        def threaded_register(background_tasks, task_name, claim_id, callback, *args, **kwargs):
            def runner():
                core._run_owned_background_task(task_name, claim_id, lambda: callback(*args, **kwargs))

            def launch():
                t = threading.Thread(target=runner, daemon=True)
                self.bg_threads.append(t)
                t.start()

            background_tasks.add_task(launch)

        def fake_generate_chunks_parallel(indices, _workers, progress_callback=None, cancel_check=None, admitted_requests=None):
            completed = []
            cancelled = 0
            mgr = self.session.manager
            for idx in indices:
                chunk = (admitted_requests or {}).get(idx)
                uid = chunk["uid"] if chunk else f"job-uid-{idx}"
                mgr._update_chunk_fields_by_uid(uid, status="generating")
            if self.audio_started_event is not None:
                self.audio_started_event.set()
            while True:
                if cancel_check is not None and cancel_check():
                    for idx in indices:
                        chunk = (admitted_requests or {}).get(idx)
                        if chunk is not None:
                            mgr._restore_cancelled_generation(chunk)
                        cancelled += 1
                    return {"completed": completed, "failed": [], "cancelled": cancelled}
                if self.audio_release_event is not None and self.audio_release_event.wait(timeout=0.02):
                    break
            for idx in indices:
                if cancel_check is not None and cancel_check():
                    chunk = (admitted_requests or {}).get(idx)
                    if chunk is not None:
                        mgr._restore_cancelled_generation(chunk)
                    cancelled += 1
                    continue
                chunk = (admitted_requests or {}).get(idx)
                uid = chunk["uid"] if chunk else f"job-uid-{idx}"
                rel = f"voicelines/job-chunk-{uid}.wav"
                write_tiny_wav(self.session.data_dir / rel)
                mgr._update_chunk_fields_by_uid(uid, status="done", audio_path=rel, error=None)
                completed.append(idx)
                if progress_callback is not None:
                    progress_callback(len(completed), 0, len(indices))
            return {"completed": completed, "failed": [], "cancelled": cancelled}

        orig_start_thread = core.start_claimed_task_thread

        def tracked_start_thread(task_name, claim_id, callback, *args, **kwargs):
            worker = orig_start_thread(task_name, claim_id, callback, *args, **kwargs)
            if worker is not None:
                self.bg_threads.append(worker)
            return worker

        p1 = patch_family(SCRIPT_ROUTER_FAMILY, "build_generate_script_command", side_effect=fake_build_command)
        p2 = patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task", side_effect=threaded_register)
        self.editor_patch_stack.enter_context(
            patch_family(get_editor_family(), "register_claimed_background_task", side_effect=threaded_register))
        p4 = patch.object(self.session.manager, "generate_chunks_parallel", side_effect=fake_generate_chunks_parallel)
        p5 = patch.object(core, "start_claimed_task_thread", side_effect=tracked_start_thread)
        for p in (p1, p2, p4, p5):
            p.__enter__()
            self.patches.append(p)

    def _rebind_manager_hook(self) -> None:
        self._install_job_hooks()

    def _refresh_book_token(self) -> str:
        r = self.session.client.get("/api/chunks/status")
        assert r.status_code == 200, f"GET /api/chunks/status failed: {r.status_code} {r.text}"
        self.book_token = r.json()["book_token"]
        return self.book_token

    @initialize()
    def init_jobs(self):
        self.teardown()
        self.session = IsolatedAppSession(_seed_jobs_book)
        self.script_running = False
        self.script_paused = False
        self.script_claim_id = None
        self.script_seq = 0
        self.script_ready_path = None
        self.script_finish_path = None
        self.audio_running = False
        self.audio_release_event = None
        self.audio_started_event = None
        self.audio_target_indices = []
        self.done_uids = set()
        self.stale_claim_ids = []
        self._install_job_hooks()
        self._refresh_book_token()

    @precondition(lambda self: not self.script_running and not self.audio_running)
    @rule(start_over=st.booleans())
    def start_script_job(self, start_over):
        r = self.session.client.post("/api/generate_script", json={"start_over": start_over})
        assert r.status_code == 200, f"start_script_job(start_over={start_over}) failed: {r.status_code} {r.text}"
        body = r.json()
        claim_id = body.get("task_claim_id")
        assert claim_id and len(claim_id) == 32, f"Bad task_claim_id: {body!r}"
        assert _wait_until(
            lambda: self.script_ready_path is not None and self.script_ready_path.exists()
            and core.process_state["script"].get("pid") is not None,
        ), "Script worker subprocess did not become ready"
        self.script_running = True
        self.script_paused = False
        self.script_claim_id = claim_id

    @precondition(lambda self: self.script_running or self.audio_running)
    @rule(kind=st.sampled_from(["script", "audio"]))
    def start_conflicting_job_refused(self, kind):
        if kind == "script":
            r = self.session.client.post("/api/generate_script", json={"start_over": False})
        else:
            r = self.session.client.post(
                "/api/generate_batch",
                json={"indices": [0], "expected_book_token": self.book_token},
            )
        assert r.status_code in (400, 409), f"Conflicting {kind} start should 400/409, got {r.status_code}: {r.text}"

    @precondition(lambda self: self.script_running)
    @rule()
    def pause_script_job(self):
        r = self.session.client.post("/api/generate_script/pause")
        if not core.pause_resume_supported():
            assert r.status_code == 501
            return
        assert r.status_code == 200, f"pause_script_job failed: {r.status_code} {r.text}"
        self.script_paused = True
        time.sleep(0.05)  # a write that had already begun may end
        beats = self._count_beats()
        time.sleep(0.15)
        assert self._count_beats() == beats, "The worker runs on after Pause"

    @precondition(lambda self: self.script_running)
    @rule()
    def resume_script_job(self):
        r = self.session.client.post("/api/generate_script/resume")
        if not core.pause_resume_supported():
            assert r.status_code == 501
            return
        assert r.status_code == 200, f"resume_script_job failed: {r.status_code} {r.text}"
        self.script_paused = False
        beats = self._count_beats()
        assert _wait_until(lambda: self._count_beats() > beats), "The worker stands still after Continue"

    @precondition(lambda self: not self.script_running)
    @rule(action=st.sampled_from(["pause", "resume", "cancel"]))
    def idle_script_control_refused(self, action):
        r = self.session.client.post(f"/api/generate_script/{action}")
        assert r.status_code == 400, f"Idle script {action} should 400, got {r.status_code}: {r.text}"

    @precondition(lambda self: self.script_running)
    @rule(use_claim_id=st.booleans())
    def cancel_script_job(self, use_claim_id):
        payload = {"expected_claim_id": self.script_claim_id} if use_claim_id else None
        r = self.session.client.post("/api/generate_script/cancel", json=payload)
        assert r.status_code == 200, (
            f"cancel_script_job(paused={self.script_paused}, use_claim_id={use_claim_id}) "
            f"failed: {r.status_code} {r.text}"
        )
        assert _wait_until(
            lambda: not core.process_state["script"].get("running") and "script" not in core._task_claims,
        ), f"Script job did not terminate after cancel: {core.process_state['script']}"
        if self.script_claim_id:
            self.stale_claim_ids.append(self.script_claim_id)
            self.stale_claim_ids = self.stale_claim_ids[-4:]
        self.script_running = False
        self.script_paused = False
        self.script_claim_id = None
        status = self.session.client.get("/api/status/script").json()
        assert status["status"] == "cancelled", f"Expected cancelled status, got {status['status']!r}"

    @precondition(lambda self: self.script_running and bool(self.stale_claim_ids))
    @rule()
    def cancel_script_wrong_claim_refused(self):
        wrong = next((cid for cid in reversed(self.stale_claim_ids) if cid != self.script_claim_id), "0" * 32)
        r = self.session.client.post("/api/generate_script/cancel", json={"expected_claim_id": wrong})
        assert r.status_code == 409, f"Wrong claim cancel should 409, got {r.status_code}: {r.text}"

    @precondition(lambda self: self.script_running and not self.script_paused)
    @rule()
    def finish_script_job(self):
        assert self.script_finish_path is not None
        self.script_finish_path.write_text("done", encoding="utf-8")
        assert _wait_until(
            lambda: not core.process_state["script"].get("running") and "script" not in core._task_claims,
        ), "Script worker did not finish cleanly"
        if self.script_claim_id:
            self.stale_claim_ids.append(self.script_claim_id)
        self.script_running = False
        self.script_paused = False
        self.script_claim_id = None
        status = self.session.client.get("/api/status/script").json()
        assert status["status"] == "done", f"Expected done status, got {status['status']!r}"

    @precondition(lambda self: not self.script_running and not self.audio_running)
    @rule(indices=st.lists(st.integers(0, 2), min_size=1, max_size=2, unique=True))
    def start_audio_batch_job(self, indices):
        self._refresh_book_token()
        self.audio_release_event = threading.Event()
        self.audio_started_event = threading.Event()
        self.audio_target_indices = sorted(indices)
        r = self.session.client.post(
            "/api/generate_batch",
            json={"indices": self.audio_target_indices, "expected_book_token": self.book_token},
        )
        assert r.status_code == 200, f"start_audio_batch_job failed: {r.status_code} {r.text}"
        assert self.audio_started_event.wait(timeout=WAIT_SECONDS), "Audio batch worker did not enter generating state"
        self.audio_running = True

    @precondition(lambda self: self.audio_running)
    @rule()
    def cancel_audio_job(self):
        r = self.session.client.post("/api/cancel_audio")
        assert r.status_code == 200, f"cancel_audio_job failed: {r.status_code} {r.text}"
        assert r.json().get("status") == "cancelling"
        assert _wait_until(
            lambda: not core.process_state["audio"].get("running") and "audio" not in core._task_claims,
        ), "Audio batch job did not stop after cancel"
        self.audio_running = False
        self.audio_target_indices = []
        status = self.session.client.get("/api/status/audio").json()
        assert status["status"] == "cancelled", f"Expected audio cancelled, got {status['status']!r}"
        assert not status.get("cancel"), f"cancel flag stayed True after batch cancel: {status!r}"

    @precondition(lambda self: self.audio_running)
    @rule()
    def finish_audio_job(self):
        assert self.audio_release_event is not None
        self.audio_release_event.set()
        assert _wait_until(
            lambda: not core.process_state["audio"].get("running") and "audio" not in core._task_claims,
        ), "Audio batch job did not finish cleanly"
        for idx in self.audio_target_indices:
            self.done_uids.add(f"job-uid-{idx}")
        self.audio_running = False
        self.audio_target_indices = []
        status = self.session.client.get("/api/status/audio").json()
        assert status["status"] == "done", f"Expected audio done, got {status['status']!r}"

    @rule()
    def app_stops_in_between_and_restarts(self):
        """Simulate abrupt app crash (mid-job or idle), then run real startup recovery."""
        self._kill_live_script_subprocess()
        # Capture which pending chunks were generating at crash time (regenerating an already-done
        # chunk across crash is pinned separately by test_restart_or_idle_cancel_keeps_existing_done_audio_issue_3942).
        pending_generating = [
            idx for idx in self.audio_target_indices
            if f"job-uid-{idx}" not in self.done_uids
        ] if self.audio_running else []
        self._join_bg_threads()
        for idx in pending_generating:
            self.session.manager._update_chunk_fields_by_uid(f"job-uid-{idx}", status="generating")

        self.session.reset_for_restart()
        self._rebind_manager_hook()

        if self.script_claim_id:
            self.stale_claim_ids.append(self.script_claim_id)
        self.script_running = False
        self.script_paused = False
        self.script_claim_id = None
        self.audio_running = False
        self.audio_target_indices = []

        chunks = self.session.client.get("/api/chunks").json()
        for row in chunks:
            assert row["status"] != "generating", f"Chunk left stuck generating after restart: {row!r}"
            if row["uid"] in self.done_uids:
                assert row["status"] == "done", f"Finished chunk lost after restart: {row!r}"
                assert row["audio_path"] and (self.session.data_dir / row["audio_path"]).is_file()
        self._refresh_book_token()

    @invariant()
    def status_and_chunks_match_model(self):
        if self.session is None:
            return
        all_status = self.session.client.get("/api/status").json()
        assert all_status["script"]["running"] == self.script_running
        assert all_status["audio"]["running"] == self.audio_running
        assert not (self.script_running and self.audio_running), "Both script and audio running at once!"

        s_detail = self.session.client.get("/api/status/script").json()
        assert s_detail["running"] == self.script_running
        assert bool(s_detail.get("paused")) == self.script_paused

        chunks = self.session.client.get("/api/chunks").json()
        by_uid = {row["uid"]: row for row in chunks}
        for uid in self.done_uids:
            if not self.audio_running or int(uid.rsplit("-", 1)[-1]) not in self.audio_target_indices:
                assert by_uid[uid]["status"] == "done", f"Completed chunk {uid} regressed: {by_uid[uid]!r}"
                assert by_uid[uid]["audio_path"] is not None


class TestJobsStateMachine(JobsStateMachine.TestCase):
    """Stateful Jobs machine (Machine 4) exposed directly for CI and nightly discovery."""

    settings = stateful_settings(ci_examples=4, step_count=12)


class JobsMachineWalkTests(unittest.TestCase):
    def test_pause_continue_old_page_and_two_stuck_lines(self):
        """If this breaks, Pause or Continue only changes the label, an old page cancels a newer job, or a restart frees only one line.

        The few examples of CI can miss these steps, so this walk always takes them.
        """
        machine = JobsStateMachine()
        try:
            machine.init_jobs()
            machine.idle_script_control_refused(action="cancel")
            machine.start_script_job(start_over=False)
            machine.start_conflicting_job_refused(kind="audio")
            machine.pause_script_job()
            machine.status_and_chunks_match_model()
            machine.resume_script_job()
            machine.cancel_script_job(use_claim_id=True)
            machine.start_script_job(start_over=False)
            machine.cancel_script_wrong_claim_refused()
            machine.status_and_chunks_match_model()
            machine.finish_script_job()
            machine.start_audio_batch_job(indices=[0])
            machine.cancel_audio_job()
            machine.start_audio_batch_job(indices=[1])
            machine.finish_audio_job()
            machine.start_audio_batch_job(indices=[0, 2])
            machine.app_stops_in_between_and_restarts()
            machine.status_and_chunks_match_model()
        finally:
            machine.teardown()


class JobsOpenBugTests(unittest.TestCase):
    """Open bugs of jobs that stop, are cancelled or are killed."""

    def test_uses_shared_hypothesis_profile(self):
        """Every @given property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(chunk_idx=st.integers(0, 2), recovery_path=st.sampled_from(["startup_reset", "idle_cancel"]))
    @example(0, "startup_reset")
    @example(0, "idle_cancel")
    def test_restart_or_idle_cancel_keeps_existing_done_audio_issue_3942(self, chunk_idx, recovery_path):
        """If this breaks, restarting or running idle cancel while re-generating a finished line marks it pending, so the next Render Pending replaces a take that is still good.

        Promise: app/project.py (`_restore_cancelled_generation`); app/app.py (`reset_stuck_chunks`); app/routers/editor.py (`_apply_audio_cancel`).
        """
        session = IsolatedAppSession(_seed_jobs_book)
        try:
            uid = f"job-uid-{chunk_idx}"
            rel = f"voicelines/existing-{uid}.wav"
            write_tiny_wav(session.data_dir / rel)
            original = (session.data_dir / rel).read_bytes()
            session.manager._update_chunk_fields_by_uid(uid, status="done", audio_path=rel, error=None)
            # Re-generation started and left the chunk in 'generating' while keeping its existing audio_path
            session.manager._update_chunk_fields_by_uid(uid, status="generating")
            self.assertNotIn("_prior_done", session.client.get("/api/chunks").json()[chunk_idx])
            if recovery_path == "startup_reset":
                session.reset_for_restart()
            else:
                r = session.client.post("/api/cancel_audio")
                self.assertEqual(200, r.status_code, r.text)
            rows = session.client.get("/api/chunks").json()
            row = next(c for c in rows if c["uid"] == uid)
            self.assertEqual("done", row["status"], row)
            self.assertEqual(rel, row["audio_path"])
            self.assertEqual(original, (session.data_dir / rel).read_bytes())
            self.assertNotIn("_prior_done", session.manager.load_chunks()[chunk_idx])
        finally:
            session.close()

    @given(start_over=st.booleans())
    @example(False)
    def test_paused_worker_death_clears_paused_flag_issue_3943(self, start_over):
        """If this breaks, killing or OOM-ending a paused script job leaves GET /api/status/script reporting paused=True even though the job failed and stopped.

        Promise: app/core.py (`run_process`).
        """
        machine = JobsStateMachine()
        try:
            machine.init_jobs()
            machine.start_script_job(start_over=start_over)
            proc = core.process_state["script"]["process"]
            if core.pause_resume_supported():
                machine.pause_script_job()
                core._send_signal_tree(proc, signal.SIGKILL)
            else:
                # Pause returns 501 on Windows, so mark paused directly and kill the worker to check
                # run_process's cleanup without staying red on Windows once #3943 is fixed.
                core.process_state["script"]["paused"] = True
                proc.kill()
            self.assertTrue(
                _wait_until(
                    lambda: not core.process_state["script"]["running"] and "script" not in core._task_claims,
                )
            )
            status = machine.session.client.get("/api/status/script").json()
            self.assertFalse(status["running"])
            self.assertEqual("failed", status["status"])
            self.assertFalse(status.get("paused"), f"Stopped failed job still reports paused=True: {status!r}")
        finally:
            machine.teardown()

    @given(chunk_idx=st.integers(0, 2))
    @example(0)
    def test_single_chunk_cancel_clears_cancel_flag_on_exit_issue_3943(self, chunk_idx):
        """If this breaks, cancelling a single-line render leaves GET /api/status/audio reporting cancel=True, so a program that reads it waits for a worker that has already stopped.

        Promise: app/routers/editor.py (`generate_chunk_endpoint`, `_apply_audio_cancel`).
        """
        machine = JobsStateMachine()
        try:
            machine.init_jobs()
            started = threading.Event()
            release = threading.Event()

            def fake_single(_index, admitted_chunk=None):
                started.set()
                release.wait(timeout=WAIT_SECONDS)
                if core.process_state["audio"].get("cancel"):
                    return False, core.AUDIO_GENERATION_CANCELLED
                return True, "ok.wav"

            with patch.object(machine.session.manager, "generate_chunk_audio", side_effect=fake_single):
                r = machine.session.client.post(
                    f"/api/chunks/{chunk_idx}/generate",
                    params={"expected_book_token": machine.book_token, "expected_uid": f"job-uid-{chunk_idx}"},
                )
                self.assertEqual(200, r.status_code, r.text)
                self.assertTrue(started.wait(timeout=WAIT_SECONDS))
                rc = machine.session.client.post("/api/cancel_audio")
                self.assertEqual(200, rc.status_code, rc.text)
                release.set()
                self.assertTrue(
                    _wait_until(
                        lambda: not core.process_state["audio"]["running"] and "audio" not in core._task_claims,
                    )
                )
            status = machine.session.client.get("/api/status/audio").json()
            self.assertFalse(status["running"])
            self.assertEqual("cancelled", status["status"])
            self.assertFalse(status.get("cancel"), f"Stopped audio job still reports cancel=True: {status!r}")
        finally:
            machine.teardown()


if __name__ == "__main__":
    unittest.main()
