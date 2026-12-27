"""#3884: While a book's journal can't be read, nothing on the server writes to a file of that book.

Two doors keep this. A direct change takes the book lock, which refuses. A task
also writes outside that lock, so its claim refuses. The walk goes through every
way in WRITERS; the other tests check the doors themselves.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import app as app_module
import book_state_transaction as books
import core
from project import ProjectManager
from routers import script, scripts_library
import voice_drift
from tests import _damaged_journal_walk as walk
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

APP = Path(__file__).resolve().parents[1]
NEWER = json.dumps({"version": 99, "phase": "publishing", "workspace": ".book-switch-future", "entries": []}).encode()
JOURNALS = {"half written": b"{bad", "empty": b"", "newer version": NEWER}
# Every sentence that names the state of the book as the reason.
BOOK_REASONS = (books.BookTransactionError.DETAIL, "Book recovery is required", "Saved book state",
                "Book metadata requires inspection", "Refresh Editor before checking outliers")


def run_walk(journal=None):
    """-> one result for each row that a real app with this journal answered."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve() / "data"
        root.mkdir()
        run = subprocess.run(
            [sys.executable, "-m", "tests._damaged_journal_walk", *([] if journal is None else [journal.hex()])],
            cwd=APP, env={**os.environ, "ALEXANDRIA_DATA_DIR": str(root), "PYTHONIOENCODING": "utf-8"},
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if run.returncode:
        raise AssertionError(run.stderr[-3000:])
    return {row["name"]: row for row in map(json.loads, (line for line in run.stdout.splitlines() if line[:1] == "{"))}


class BookWriteWalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ThreadPoolExecutor(2) as pool:
            cls.healthy = pool.submit(run_walk)
            cls.damaged = {name: pool.submit(run_walk, journal) for name, journal in JOURNALS.items()}
        cls.healthy = cls.healthy.result()
        cls.damaged = {name: walked.result() for name, walked in cls.damaged.items()}
        cls.rows = walk.get_writers("a" * 64, {"revision": "a" * 64, "book_token": "a" * 64}, ["a", "b"])

    def test_the_same_requests_change_a_healthy_book(self):
        expected = {row[0]: row[4] for row in self.rows if row[4] is not walk.NEEDS_MORE}
        self.assertEqual(set(expected), set(self.healthy))
        for name, files in expected.items():
            with self.subTest(name):
                self.assertEqual(200, self.healthy[name]["status"], self.healthy[name])
                self.assertLessEqual(files, set(self.healthy[name]["changed"]))

    def test_no_way_in_changes_a_book_with_a_damaged_journal(self):
        for journal, walked in self.damaged.items():
            self.assertEqual({row[0] for row in self.rows}, set(walked))
            for name, answer in walked.items():
                with self.subTest(journal=journal, name=name):
                    self.assertEqual([], answer["changed"])
                    self.assertIn(answer["status"], (409, 500))
                    self.assertTrue(any(reason in answer["text"] for reason in BOOK_REASONS), answer)


class TaskDoorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        walk.write_book(self.root)
        for module in (core, app_module):
            patcher = patch.object(module, "DATA_DIR", str(self.root))
            patcher.start()
            self.addCleanup(patcher.stop)

    def claim(self, task):
        claim_id = core.claim_gpu_task(task, cpu_only=task in core.NON_GPU_TASKS)
        core.release_gpu_task_claim(task, claim_id)

    def test_only_the_named_tasks_start_beside_a_damaged_journal(self):
        # Every task here was read to its end: it writes no file of the active book.
        # Read a new one the same way before you add it to both lists.
        self.assertEqual({"lora_training", "lora_test", "voice_design", "lmstudio_optimize", "llm_test",
                          "dataset_builder", "preparer", "batch_preparer", "voicelab", "benchmark"},
                         core.BOOK_INDEPENDENT_TASKS)
        self.assertLessEqual(core.BOOK_INDEPENDENT_TASKS, set(core.process_state))
        for task in core.process_state:
            self.claim(task)  # The healthy book refuses none of them.
        for name, journal in JOURNALS.items():
            (self.root / books.JOURNAL).write_bytes(journal)
            for task in core.process_state:
                with self.subTest(journal=name, task=task):
                    if task in core.BOOK_INDEPENDENT_TASKS:
                        self.claim(task)
                        continue
                    with self.assertLogs("AlexandriaUI", "WARNING"), self.assertRaises(core.AppError) as refused:
                        self.claim(task)
                    self.assertEqual("safety.generation.book_recovery_detail", refused.exception.message_key)
                    self.assertFalse(core.is_task_running(task))
            self.assertEqual(journal, (self.root / books.JOURNAL).read_bytes())

    def test_a_record_of_an_older_version_refuses_a_task_too(self):
        entry = {"path": "state.json", "existed": False, "old_sha256": None, "new_sha256": None}
        (self.root / books.JOURNAL).write_text(json.dumps(
            {"version": 1, "phase": "committed", "workspace": ".book-switch-" + "b" * 32, "entries": [entry]}))
        self.assertEqual("legacy", books.get_book_journal_status(self.root))
        with self.assertLogs("AlexandriaUI", "WARNING"), self.assertRaises(core.AppError) as refused:
            self.claim("audio")
        self.assertEqual(books.BOOK_JOURNAL_MIGRATION_DETAIL, refused.exception.detail)

    def test_a_task_starts_while_another_change_of_the_book_runs(self):
        (self.root / books.JOURNAL).write_bytes(b"{}")
        with patch.object(books, "ensure_book_state", side_effect=TimeoutError):
            self.claim("audio")

    def test_an_upload_that_leaves_the_active_book_alone_still_works(self):
        (self.root / books.JOURNAL).write_bytes(b"{bad")
        for name, folder in (("DATA_DIR", self.root), ("UPLOADS_DIR", self.root / "uploads")):
            patcher = patch_family(SCRIPT_ROUTER_FAMILY, name, str(folder))
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        answer = TestClient(app_module.app).post(
            "/api/upload?select_active=false", files={"file": ("new.txt", b"A new book.", "text/plain")})
        self.assertEqual(200, answer.status_code, answer.text)
        self.assertEqual(b"A new book.", (self.root / "uploads" / "new.txt").read_bytes())

    def test_the_book_is_asked_before_the_gpu_mutex_is_taken(self):
        held = []

        def ask():
            # Another thread may hold the mutex for a moment. This one never gets it if the claim holds it.
            free = core._gpu_lock.acquire(timeout=5)
            if free:
                core._gpu_lock.release()
            held.append(not free)

        with patch.object(core, "ensure_active_book_usable", ask):
            self.claim("audio")
        self.assertEqual([False], held)

    def test_the_sentence_names_the_book_whose_record_is_stuck(self):
        client = TestClient(app_module.app, raise_server_exceptions=False)
        scripts = self.root / "scripts"
        for patcher in (patch.object(core, "SCRIPTS_DIR", str(scripts)), patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(scripts)), patch.object(scripts_library, "SCRIPTS_DIR", str(scripts))):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        patcher = patch.object(scripts_library, "DATA_DIR", str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)
        saved = ("saved books", "scripts/" + books.JOURNAL, "delete nothing")
        uploads = patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(self.root / "uploads"))
        uploads.__enter__()
        self.addCleanup(uploads.__exit__, None, None, None)
        (self.root / "uploads").mkdir(exist_ok=True)
        bodies = {"/api/review_script/batch/start": {"script_names": ["demo"]},
                  "/api/generate_script/batch/start": {"tasks": [{"filename": "new.txt"}]}}
        (self.root / "uploads" / "new.txt").write_text("A new book.", encoding="utf-8")
        for folder, url, words in (
                (scripts, "/api/review_script/batch/start", saved),
                (scripts, "/api/generate_script/batch/start", saved),
                (self.root, "/api/scripts/demo/preflight", ("active book", "Workspace")),
                (scripts, "/api/scripts/demo/preflight", saved),
                (self.root, "/api/speaker_review/preview", ("active book", "Workspace")),
                (scripts, "/api/speaker_review/preview", saved)):
            with self.subTest(folder=folder.name, url=url):
                (folder / books.JOURNAL).write_bytes(b"{bad")
                with self.assertLogs("AlexandriaUI", "WARNING"):
                    detail = client.post(url, json=bodies.get(url, {"reference_name": "demo"})).json()["detail"]
                (folder / books.JOURNAL).unlink()
                for word in words:
                    self.assertIn(word, detail)
        (scripts / books.JOURNAL).write_bytes(b"{bad")
        with self.assertLogs("AlexandriaUI", "WARNING"):
            self.assertEqual(books.SavedBookTransactionError.DETAIL, client.get("/api/scripts").json()["detail"])
        for word in ("active book", books.JOURNAL, "Nothing was deleted", "Workspace"):
            self.assertIn(word, books.BookTransactionError.DETAIL)
        self.assertNotIn("Workspace", books.SavedBookTransactionError.DETAIL)

    def test_the_saved_books_admission_keeps_its_options_and_the_cause(self):
        scripts = self.root / "scripts"
        (scripts / books.JOURNAL).write_bytes(b"{bad")
        with self.assertRaises(books.SavedBookTransactionError) as damaged, \
                books.ensure_saved_book_state(self.root, scripts):
            self.fail("A damaged record let the caller in.")
        self.assertIsInstance(damaged.exception.__cause__, json.JSONDecodeError)
        (scripts / books.JOURNAL).unlink()
        fault = books.BookTransactionError("The caller's own.")
        with self.assertRaises(books.BookTransactionError) as own, books.ensure_saved_book_state(self.root, scripts):
            raise fault
        self.assertIs(fault, own.exception)
        (scripts / books.JOURNAL).write_bytes(b"{bad")
        with patch.object(books, "recover_book_state_locked") as recover, \
                self.assertRaisesRegex(ValueError, "Later"), \
                books.ensure_saved_book_state(self.root, scripts, recover=False, pending_detail="Later"):
            self.fail("A pending record let the reader in.")
        recover.assert_not_called()
        with patch.object(books, "book_operator_locked", side_effect=TimeoutError) as lock, \
                self.assertRaises(TimeoutError), books.ensure_saved_book_state(self.root, scripts, timeout=0.25):
            self.fail("A held lock let the caller in.")
        lock.assert_called_once_with(scripts, timeout=0.25)

    def test_a_check_that_was_running_does_not_write_after_the_journal_broke(self):
        manager = ProjectManager(str(self.root))
        rows = manager.load_chunks()

        def save_results(cosine):
            results = [{"uid": row["uid"], "score": cosine, "flagged": True, "reference": "clip"} for row in rows]
            return voice_drift.apply_drift_results(manager, results, 0.45)

        self.assertEqual(3, save_results(0.2))
        before = walk.get_files(self.root)
        (self.root / books.JOURNAL).write_bytes(b"{bad")
        with self.assertRaises(books.BookTransactionError):
            save_results(0.3)
        self.assertEqual({**before, books.JOURNAL: b"{bad"}, walk.get_files(self.root))

    def test_drift_scores_wait_for_an_export_that_holds_the_book(self):
        manager = ProjectManager(str(self.root))
        uid = manager.load_chunks()[0]["uid"]
        waits, ensure = [], books.ensure_book_state

        def record(root, timeout=10, **options):
            waits.append(timeout)
            return ensure(root, timeout, **options)

        with patch.object(books, "ensure_book_state", record):
            voice_drift.apply_drift_results(
                manager, [{"uid": uid, "score": 0.2, "flagged": True, "reference": "clip"}], 0.45)
        self.assertGreaterEqual(min(waits), 60)

    def test_every_journal_fault_gets_a_text_and_no_path(self):
        probe = FastAPI()
        for kind in (*app_module.BOOK_JOURNAL_FAULTS, ValueError):
            async def fail(kind=kind):
                raise kind(f"{self.root} is damaged")
            probe.add_api_route(f"/{kind.__name__}", fail)
        probe.exception_handlers.update(app_module.app.exception_handlers)
        client = TestClient(probe, raise_server_exceptions=False)
        for kind in app_module.BOOK_JOURNAL_FAULTS:
            with self.subTest(kind.__name__):
                with self.assertLogs("AlexandriaUI", "WARNING"):
                    answer = client.get(f"/{kind.__name__}")
                self.assertEqual("safety.generation.book_recovery_detail", answer.json()["message_key"])
                self.assertNotIn(str(self.root), answer.text)
                self.assertEqual(500 if kind is books.BookTransactionError else 409, answer.status_code)
        self.assertEqual("Internal Server Error", client.get("/ValueError").text)


if __name__ == "__main__":
    unittest.main()
