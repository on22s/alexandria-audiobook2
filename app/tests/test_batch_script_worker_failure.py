"""A batch worker that raises must fail its own book, keep the other books
running to completion, and report every worker's failure (#2271)."""
import asyncio
import contextlib
import copy
import errno
import json
import string
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import core
from file_access import TakeCopyError, get_file_refusal
from routers import ruijerd_script_batch, script, scripts_library
from utils import file_lock
from tests import hypothesis_profile  # noqa: F401
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class BatchScriptWorkerFailureTests(unittest.TestCase):
    def _dispatch(self, names, stream, file_lock_factory=None, existing=(), late_save=None,
                  overrides=None, after_start=None):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            source = data / "active.json"
            source.write_text('[{"text":"manual save"}]')
            for name in names:
                (root / name).write_text("A short source story.")
            for name in existing:
                (root / name).write_text('[{"text":"saved earlier"}]')
            config = {}
            api_logs = root / "api-logs"
            api_logs.mkdir()
            for owner, name, value in (
                    (scripts_library, "DATA_DIR", str(data)),
                    (scripts_library, "SCRIPTS_DIR", str(root)),
                    (scripts_library, "SCRIPT_PATH", str(source)),
                    (scripts_library, "VOICE_CONFIG_PATH", str(data / "absent-voices.json"))):
                stack.enter_context(patch.object(owner, name, value))
            stack.enter_context(patch.object(
                scripts_library, "get_active_book_id", return_value="book-id"))
            stack.enter_context(patch.object(
                scripts_library, "_saved_book_meta_path",
                side_effect=lambda name: str(root / f"{name}.meta.json")))
            states = copy.deepcopy(core.process_state)
            for value in states.values():
                value["running"] = False
            # The page still shows the last batch until this one replaces its rows and log.
            states["batch_script"]["tasks"] = [{"filename": "last-batch.txt", "status": "done"}]
            (api_logs / "batch_script-latest.log").write_text("last batch log")
            for owner, name, value in (
                    (core, "process_state", states),
                    (script, "process_state", states),
                    (core, "_task_claims", {}),
                    (core, "_gpu_leases", {}),
                    (script, "UPLOADS_DIR", str(root)),
                    (script, "SCRIPTS_DIR", str(root)),
                    (script, "DATA_DIR", str(data)),
                    (core, "DATA_DIR", str(data)),
                    (core, "RUN_HISTORY_DIR", str(root / "run_history")),
                    (core, "API_LOG_DIR", str(api_logs))):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if owner is script else patch.object(owner, name, value))
            if file_lock_factory is not None:
                stack.enter_context(
                    patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", file_lock_factory))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value=config))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort",
                                             return_value=None))
            stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "_get_batch_script_workers", return_value=(2, 100, 4096)))
            stack.enter_context(patch_family(
                SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(True, {}, "CPU test provider")))
            streamed = stack.enter_context(
                patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream))
            for name, value in (overrides or {}).items():
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value))
            app = FastAPI()
            app.include_router(scripts_library.router)
            stack.enter_context(TestClient(app))
            tasks = BackgroundTasks()
            request = script.BatchScriptRequest(
                tasks=[script.BatchScriptTask(filename=name) for name in names])
            try:
                response = asyncio.run(script.generate_script_batch_start(request, tasks))
                self.assertEqual("started", response["status"])
                config.update(late_save or {})
                if after_start is not None:
                    after_start(root)
                asyncio.run(tasks())
                self.log_text = (api_logs / "batch_script-latest.log").read_text()
                runs = [json.loads(path.read_text())
                        for path in (root / "run_history").glob("*.json")]
                return states["batch_script"], streamed, runs
            finally:
                core.release_pending_task_claims()

    def test_raising_worker_fails_its_book_and_every_failure_is_logged(self):
        def stream(command, *args, **kwargs):
            if "--output" in command:
                output = command[command.index("--output") + 1]
                if "book-1" in output:
                    raise RuntimeError("provider failed for book-1")
                if "book-2" in output:
                    raise RuntimeError("provider failed for book-2")
                Path(output).write_text('[{"text":"generated"}]')
            return 0, []

        state, streamed, runs = self._dispatch(
            ["book-1.txt", "book-2.txt", "book-3.txt"], stream)

        statuses = [task["status"] for task in state["tasks"]]
        self.assertEqual(["failed", "failed", "done"], statuses)
        self.assertFalse(state["running"])
        logs = "\n".join(state["logs"])
        self.assertIn("provider failed for book-1", logs)
        self.assertIn("provider failed for book-2", logs)
        self.assertNotIn("Batch script generation finished.", logs)
        # One run is recorded as failed with the error, and the book that
        # succeeded stays "done" instead of the run claiming success (#2271).
        self.assertEqual(1, len(runs))
        self.assertEqual("failed", runs[0]["status"])
        self.assertIn("provider failed", runs[0]["error"])
        self.assertEqual("done", state["tasks"][2]["status"])

    def test_a_late_setup_save_fails_every_queued_book_and_no_other_row(self):
        state, streamed, runs = self._dispatch(
            ["book-1.txt", "book-2.txt", "book-3.txt"], lambda *args, **kwargs: (0, []),
            existing=["book-2.json"], late_save={"generation": {"temperature": 0.5}})

        streamed.assert_not_called()
        self.assertEqual(["failed", "skipped", "failed"], [task["status"] for task in state["tasks"]])
        self.assertFalse(state["running"])
        # The batch stops once, so the log says it once (#4666).
        self.assertEqual(1, "\n".join(state["logs"]).count("Batch generation settings changed after preflight"))
        self.assertEqual("failed", runs[0]["status"])
        self.assertIn("Batch generation settings changed after preflight", runs[0]["error"])
        self.assertEqual([runs[0]["error"], None, runs[0]["error"]],
                         [task.get("failure_message") for task in state["tasks"]])

    def test_a_worker_sizing_error_fails_the_queued_books_with_its_reason(self):
        def fail_sizing(jobs, *, config=None):
            raise ValueError("No room for /srv/private/books/book-1.txt with key sk-abcdefghijklmnop1234")

        state, streamed, runs = self._dispatch(
            ["book-1.txt", "book-2.txt", "book-3.txt", "book-4.txt"], lambda *args, **kwargs: (0, []),
            existing=["book-2.json"], overrides={"_get_batch_script_workers": fail_sizing},
            after_start=lambda root: (root / "book-3.txt").unlink())

        streamed.assert_not_called()
        reason = "No room for book-1.txt with key [REDACTED]"
        # A book that already has its own outcome keeps it (#4673).
        self.assertEqual([
            {"filename": "book-1.txt", "status": "failed", "failure_message": reason},
            {"filename": "book-2.txt", "status": "skipped"},
            {"filename": "book-3.txt", "status": "failed"},
            {"filename": "book-4.txt", "status": "failed", "failure_message": reason}], state["tasks"])
        self.assertFalse(state["running"])
        self.assertNotIn("Batch script generation finished.", state["logs"])
        self.assertEqual(["failed"], [run["status"] for run in runs])
        self.assertIn("No room for book-1.txt", runs[0]["error"])

    @given(tail=st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=24),
           os_error=st.booleans())
    @example(tail="SyntheticTail987654321", os_error=False)
    @example(tail="SyntheticTail987654321", os_error=True)
    def test_sizing_redacts_credentials_before_shortening_paths(self, tail, os_error):
        def fail_sizing(*args, **kwargs):
            message = f"Sizing blocked at /srv/private/input.txt with api_key=firstpart/{tail}"
            raise OSError(errno.EIO, message) if os_error else ValueError(message)

        state, streamed, runs = self._dispatch(
            ["book-1.txt", "book-2.txt"], lambda *args, **kwargs: (0, []),
            overrides={"_get_batch_script_workers": fail_sizing})

        streamed.assert_not_called()
        reason = "Sizing blocked at input.txt with api_key=[REDACTED]"
        if os_error:
            reason = f"OSError ({reason})"
        self.assertEqual([("failed", reason)] * 2,
                         [(task["status"], task.get("failure_message")) for task in state["tasks"]])
        self.assertEqual(["failed"], [run["status"] for run in runs])

    def test_the_sentence_for_a_refused_file_hides_a_credential_in_its_name(self):
        def fail_sizing(*args, **kwargs):
            raise TakeCopyError(OSError(errno.EIO, "Input/output error"), "/srv/private/sk-abcdefghijklmnop1234.wav")

        state, _, _ = self._dispatch(["book-1.txt"], lambda *args, **kwargs: (0, []),
                                     overrides={"_get_batch_script_workers": fail_sizing})

        sentence = get_file_refusal(TakeCopyError(None, "[REDACTED].wav")).message
        self.assertIn("[REDACTED].wav", sentence)
        self.assertEqual([sentence], [task["failure_message"] for task in state["tasks"]])

    def test_a_book_that_turns_unreadable_after_start_fails_the_queued_books(self):
        state, streamed, runs = self._dispatch(
            ["book-1.txt", "book-2.txt"], lambda *args, **kwargs: (0, []),
            overrides={"_get_batch_script_workers": script._get_batch_script_workers,
                       "get_planned_request_context": lambda config: {"parallel": 2, "context": 32768, "known": True}},
            after_start=lambda root: (root / "book-2.txt").write_bytes(b"A short\x00 source story."))

        streamed.assert_not_called()
        self.assertIn("book-2.txt: source text contains unsupported control characters", runs[0]["error"])
        self.assertEqual([("failed", runs[0]["error"])] * 2,
                         [(task["status"], task.get("failure_message")) for task in state["tasks"]])

    def test_any_error_before_the_workers_start_fails_the_queued_books(self):
        def fail(*args, **kwargs):
            raise RuntimeError("setup step failed")

        def fail_later(name, calls):
            """Let the start request use the real function, then fail in the batch."""
            real, seen = getattr(ruijerd_script_batch, name), []

            def run(*args, **kwargs):
                seen.append(name)
                return fail() if len(seen) > calls else real(*args, **kwargs)
            return run

        names = ["book-1.txt", "book-2.txt"]
        steps = {
            "saved book recovery": {"ensure_saved_book_state": fail},
            "log start": {"_init_task_log": fail},
            # The request resolves both books; the batch then queues book 1 and fails on book 2.
            "output choice": {"get_batch_script_output": fail_later("get_batch_script_output", 3)},
            "settings check": {"get_batch_admission_digest": fail_later("get_batch_admission_digest", 1)},
            "model settings": {"ensure_ideal_settings": fail},
            "worker sizing": {"_get_batch_script_workers": fail},
            "worker pool": {"ThreadPoolExecutor": fail}}
        for step, overrides in steps.items():
            with self.subTest(step=step):
                state, streamed, runs = self._dispatch(names, lambda *args, **kwargs: (0, []), overrides=overrides)

                streamed.assert_not_called()
                self.assertEqual([{"filename": name, "status": "failed", "failure_message": "setup step failed"}
                                  for name in names], state["tasks"])
                self.assertEqual([("failed", "setup step failed")], [(run["status"], run["error"]) for run in runs])
                # A batch that stops before its own log starts leaves the last batch's log alone (#2743).
                self.assertEqual(step in ("saved book recovery", "log start"), self.log_text == "last batch log")

    def test_a_pool_that_stops_taking_books_keeps_the_finished_book(self):
        class ShortPool(ThreadPoolExecutor):
            taken = 0

            def submit(self, *args, **kwargs):
                if self.taken:
                    raise RuntimeError("can't start new thread")
                self.taken += 1
                return super().submit(*args, **kwargs)

        def stream(command, *args, **kwargs):
            Path(command[command.index("--output") + 1]).write_text('[{"text":"generated"}]')
            return 0, []

        state, _, runs = self._dispatch(["book-1.txt", "book-2.txt"], stream,
                                        overrides={"ThreadPoolExecutor": ShortPool})

        self.assertEqual([
            {"filename": "book-1.txt", "status": "done", "saved_as": "book-1"},
            {"filename": "book-2.txt", "status": "failed", "failure_message": "can't start new thread"}],
            state["tasks"])
        self.assertEqual(["failed"], [run["status"] for run in runs])

    def test_cancel_during_worker_sizing_agrees_with_history(self):
        for error, status in ((None, "cancelled"), (ValueError("sizing failed"), "failed")):
            def size(jobs, *, config=None, error=error):
                core.process_state["batch_script"]["cancel"] = True
                if error is not None:
                    raise error
                return 2, 100, 4096

            with self.subTest(status=status):
                state, streamed, runs = self._dispatch(
                    ["book-1.txt", "book-2.txt"], lambda *args, **kwargs: (0, []),
                    overrides={"_get_batch_script_workers": size})

                streamed.assert_not_called()
                self.assertEqual([status] * 2, [task["status"] for task in state["tasks"]])
                self.assertEqual([status], [run["status"] for run in runs])

    def test_cancel_with_a_real_exception_logs_it_and_agrees_with_history(self):
        def stream(command, *args, **kwargs):
            if "--output" in command:
                core.process_state["batch_script"]["cancel"] = True
                raise RuntimeError("provider failed during cancel")
            return 0, []

        state, _, runs = self._dispatch(["book-1.txt"], stream)

        # A real failure is not erased by an in-flight cancel: the row and the
        # run history both say failed, and the error reaches the log (#2271).
        self.assertEqual(["failed"], [task["status"] for task in state["tasks"]])
        self.assertIn("provider failed during cancel", "\n".join(state["logs"]))
        self.assertEqual(1, len(runs))
        self.assertEqual("failed", runs[0]["status"])
        self.assertIn("provider failed during cancel", runs[0]["error"])

    def test_cleanup_failure_after_publish_keeps_the_done_row_and_reports_it(self):
        def stream(command, *args, **kwargs):
            if "--output" in command:
                Path(command[command.index("--output") + 1]).write_text(
                    '[{"text":"generated"}]')
            return 0, []

        @contextlib.contextmanager
        def failing_unlock(path, *args, **kwargs):
            with file_lock(path, *args, **kwargs):
                yield
            raise OSError("cleanup unlock failed")

        state, _, runs = self._dispatch(
            ["book-1.txt"], stream, file_lock_factory=failing_unlock)

        # The book was generated and saved before the cleanup error, so its row
        # stays "done"; the cleanup error is neither hidden from the log nor
        # from the run history (#2271).
        self.assertEqual(["done"], [task["status"] for task in state["tasks"]])
        self.assertIn("Cleanup failed after 'book-1' was saved: cleanup unlock failed",
                      "\n".join(state["logs"]))
        self.assertEqual(1, len(runs))
        self.assertEqual("failed", runs[0]["status"])
        self.assertIn("cleanup unlock failed", runs[0]["error"])

    def test_all_success_still_reports_finished(self):
        def stream(command, *args, **kwargs):
            if "--output" in command:
                Path(command[command.index("--output") + 1]).write_text(
                    '[{"text":"generated"}]')
            return 0, []

        state, _, runs = self._dispatch(["book-1.txt", "book-2.txt"], stream)

        self.assertEqual(["done", "done"], [task["status"] for task in state["tasks"]])
        self.assertFalse(state["running"])
        self.assertIn("Batch script generation finished.", "\n".join(state["logs"]))
        self.assertEqual(["completed"], [run["status"] for run in runs])


if __name__ == "__main__":
    unittest.main()
