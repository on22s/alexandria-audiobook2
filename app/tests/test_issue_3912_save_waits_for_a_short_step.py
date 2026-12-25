"""#3912: A save waits for another short step, and a refusal names the reason that is true."""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app as app_module
import book_state_transaction as books
import core
from routers import dataset_builder, scripts_library
from task_ownership import (TaskAdmissionBusy, TaskOwnershipBusy, TaskResourceBusy,
                            ensure_task_resources_available)
from tests import _damaged_journal_walk as walk
from utils import file_lock


class SaveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for target, name, value in ((core, "DATA_DIR", str(self.root)),
                                    (core.project_manager, "ensure_idle_local_models_released", lambda *a, **k: True)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.root / ".task_ownership").mkdir()

    def get_book(self, name):
        return os.path.join(self.root, "scripts", name + ".json")

    @contextmanager
    def hold_admission(self, seconds):
        """Another step holds the lock that every start, save and book switch takes for a moment."""
        ready, free = threading.Event(), threading.Event()

        def hold():
            with file_lock(self.root / ".task_ownership" / "admission", timeout=5):
                ready.set()
                free.wait(seconds)
        thread = threading.Thread(target=hold)
        thread.start()
        try:
            self.assertTrue(ready.wait(10))
            yield
        finally:
            free.set()
            thread.join()

    def reserve(self, timeout, resource="book", tasks=("batch_review",)):
        """-> how long the reservation took, and the refusal or None."""
        begin = time.monotonic()
        try:
            with ensure_task_resources_available(self.root, tasks, [resource], mutation_timeout=timeout):
                return time.monotonic() - begin, None
        except TaskOwnershipBusy as error:
            return time.monotonic() - begin, error

    def test_a_save_waits_for_a_short_step_and_then_works(self):
        with self.hold_admission(.4):
            begin = time.monotonic()
            with core.ensure_saved_book_destination_available(self.get_book("a")):
                waited = time.monotonic() - begin
        self.assertGreater(waited, .2)
        self.assertLess(waited, 8)

    def test_two_saves_of_different_books_at_the_same_moment_both_work(self):
        for _ in range(40):
            gate, refused = threading.Barrier(2), []

            def save(name, gate=gate, refused=refused):
                gate.wait()
                try:
                    with core.ensure_saved_book_destination_available(self.get_book(name)):
                        pass
                except HTTPException as error:
                    refused.append(error.detail)
            threads = [threading.Thread(target=save, args=(name,)) for name in "ab"]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual([], refused)

    def test_both_waits_share_one_limit(self):
        with self.hold_admission(10):
            waited, error = self.reserve(.5)
        self.assertIsInstance(error, TaskAdmissionBusy)
        self.assertTrue(.4 < waited < 3, waited)
        with ensure_task_resources_available(self.root, [], ["book"]):
            waited, error = self.reserve(.5)
            self.assertIsInstance(error, TaskResourceBusy)
            self.assertTrue(.4 < waited < 3, waited)
            with self.hold_admission(.7):
                waited, error = self.reserve(1)
            self.assertIsInstance(error, TaskResourceBusy)
            self.assertTrue(.9 < waited < 1.6, f"the second wait started a new limit: {waited}")
            answers = []
            saving = threading.Thread(target=lambda: answers.append(self.reserve(1.6)))
            saving.start()
            time.sleep(.8)
            with self.hold_admission(10):  # The save meets this one when half of its limit is over.
                saving.join()
            waited, error = answers[0]
        self.assertIsInstance(error, TaskAdmissionBusy)
        self.assertTrue(1.5 < waited < 2.1, f"the second wait started a new limit: {waited}")

    def test_without_a_limit_a_step_still_refuses_at_once(self):
        # Task starts and Cancel take this path while they hold the GPU mutex.
        with self.hold_admission(10):
            waited, error = self.reserve(0)
            self.assertIsInstance(error, TaskAdmissionBusy)
            self.assertLess(waited, .4)
            begin = time.monotonic()
            with self.assertRaises(HTTPException):
                core.reserve_background_task("outlier_check", cpu_only=True)
            self.assertLess(time.monotonic() - begin, .4)

    def test_batch_review_is_named_at_once_and_only_for_its_books(self):
        claim = core.reserve_background_task("batch_review", saved_destinations=[self.get_book("a")], cpu_only=True)
        try:
            with core.ensure_saved_book_destination_available(self.get_book("b")):
                pass
            begin = time.monotonic()
            with self.assertRaises(core.AppError) as refused, \
                    core.ensure_saved_book_destination_available(self.get_book("a")):
                self.fail("Batch review shared its book.")
            self.assertLess(time.monotonic() - begin, 1)
            self.assertEqual("error.book.owned_by_batch_review", refused.exception.message_key)
            # The same owner in another process: this one knows it from the lease alone.
            waited, error = self.reserve(1, get_resource(self.get_book("a")))
            self.assertEqual((TaskOwnershipBusy, True), (type(error), waited < .8), waited)
        finally:
            core.release_gpu_task_claim("batch_review", claim)

    def test_each_refusal_says_what_is_true(self):
        real = ensure_task_resources_available

        def soon(*arguments, mutation_timeout):
            self.assertEqual(10, mutation_timeout)
            return real(*arguments, mutation_timeout=.2)

        def save():
            with self.assertRaises(HTTPException) as refused, \
                    core.ensure_saved_book_destination_available(self.get_book("a")):
                self.fail("Two owners at once.")
            return refused.exception.message_key

        def change():
            with self.assertRaises(HTTPException) as refused, \
                    dataset_builder.ensure_builder_project_mutation("demo", "The builder owns it."):
                self.fail("Two owners at once.")
            return refused.exception.message_key

        with patch.object(core, "ensure_task_resources_available", soon), \
                patch.object(dataset_builder, "ensure_task_resources_available", soon):
            with self.hold_admission(10):
                self.assertEqual(["error.task.admission_busy"] * 2, [save(), change()])
            with real(self.root, [], [get_resource(self.get_book("a")), dataset_builder._get_builder_project_key("demo")]):
                self.assertEqual(["error.book.save_running", "error.dataset.change_running"], [save(), change()])

    def test_two_owners_never_share_a_book(self):
        inside, most, results = Counter(), Counter(), Counter()
        guard = threading.Lock()
        end = time.monotonic() + 40

        def is_over():
            # Long enough that both kinds of owner got in, however slow the computer is.
            return time.monotonic() > end or (results["saved"] > 200 and results["reviewed"] > 10)

        def own(name):
            with guard:
                inside[name] += 1
                most[name] = max(most[name], inside[name])
            time.sleep(.002)
            with guard:
                inside[name] -= 1

        def save(names):
            while not is_over():
                time.sleep(.004)
                for name in names:
                    try:
                        with core.ensure_saved_book_destination_available(self.get_book(name)):
                            own(name)
                        results["saved"] += 1
                    except core.AppError as error:
                        results[error.message_key] += 1

        def review():
            while not is_over():
                try:
                    claim = core.reserve_background_task(
                        "batch_review", saved_destinations=[self.get_book("a")], cpu_only=True)
                except HTTPException:
                    results["review refused"] += 1
                    time.sleep(.001)
                    continue
                own("a")
                results["reviewed"] += 1
                core.release_gpu_task_claim("batch_review", claim)
                time.sleep(.003)

        threads = [threading.Thread(target=save, args=(names,)) for names in ("ab", "ba", "cb")]
        threads.append(threading.Thread(target=review))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual({"a": 1, "b": 1, "c": 1}, dict(most), results)
        self.assertGreater(results["saved"], 200, results)
        self.assertGreater(results["reviewed"], 10, results)
        self.assertLessEqual(set(results), {"saved", "reviewed", "review refused", "error.book.owned_by_batch_review"})

    def test_cancel_does_not_wait_behind_a_waiting_save(self):
        client = TestClient(app_module.app)
        claim = core.reserve_background_task("audio", cpu_only=True)
        answers = []

        def save():
            with core.ensure_saved_book_destination_available(self.get_book("a")):
                answers.append("saved")
        try:
            with self.hold_admission(10):
                saving = threading.Thread(target=save)
                saving.start()
                time.sleep(.2)
                begin = time.monotonic()
                answer = client.post("/api/cancel_audio")
                self.assertLess(time.monotonic() - begin, 2)
                self.assertEqual((200, "cancelling", []), (answer.status_code, answer.json()["status"], answers))
            saving.join()
        finally:
            core.release_gpu_task_claim("audio", claim)
        self.assertEqual(["saved"], answers)

    def test_a_save_holds_no_book_lock_while_it_waits(self):
        walk.write_book(self.root)
        real, held = ensure_task_resources_available, []

        def look(*arguments, **options):
            held.append(books.is_book_state_admitted(self.root))
            return real(*arguments, **options)

        saved = self.root / "scripts"
        for name, value in (("DATA_DIR", str(self.root)), ("SCRIPTS_DIR", str(saved)),
                            ("SCRIPT_PATH", str(self.root / "annotated_script.json")),
                            ("VOICE_CONFIG_PATH", str(self.root / "voice_config.json"))):
            patcher = patch.object(scripts_library, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch.object(core, "ensure_task_resources_available", look):
            TestClient(app_module.app).post("/api/scripts/save", json={"name": "new"})
        self.assertEqual([False], held)


def get_resource(path):
    return core.get_saved_book_destination_path(path)


if __name__ == "__main__":
    unittest.main()
