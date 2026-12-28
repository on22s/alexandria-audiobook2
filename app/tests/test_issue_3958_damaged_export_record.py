"""#3958: A damaged record of a stopped export must not stop the app.

The app starts and keeps the file. Reading works, a change of the book or of its
exports is refused by name, and Workspace says what to do. A record in order is
still finished or undone at the start.
"""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import errno
import json
import ntpath
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from contextlib import ExitStack
from tests.refactor_patch_helpers import get_editor_family, patch_family
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import app as app_module
import book_state_transaction as books
import core
from export_file_io import EXPORT_RETIREMENT_DIRECTORY
import export_staging
from export_staging_directory import StageDirectoryChanged
import file_access
import geese_export_journals
import geese_export_publish
import project_scope_exports as exports
from tests import _damaged_journal_walk as walk
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests import test_book_workspace_js as workspace_page
from tests.refactor_patch_helpers import patch_family
from tests.test_issue_3884_damaged_journal_startup import _run_startup
from tests.refactor_patch_helpers import get_editor_family, patch_family

APP = Path(__file__).resolve().parents[1]
SINGLE, SET = RECORDS = (exports.PUBLICATION_JOURNAL, exports.PUBLICATION_SET_JOURNAL)
NEWER = b'{"version": 99, "phase": "publishing"}'
DAMAGE = {
    "half written": b"{bad", "empty": b"", "empty object": b"{}", "empty list": b"[]", "zeros": b"\0" * 8,
    "not text": b"\xff\xfe\x00", "a number": b"7", "null": b"null", "deep": b"[" * 20000, "newer": NEWER,
    "a list as version": b'{"version": [], "phase": "publishing"}',
    "members that are text": b'{"version": 2, "phase": "publishing", "members": ["x"]}',
}
STARTED = {"voices": True, "runs": True, "prune": True}
# Runs an export in a second process and ends it like a power cut, at the first or the second `os.replace`.
STOPPED_EXPORT = """
import os, sys
from pathlib import Path
import project_scope_exports as exports
from book_state_transaction import ensure_book_state
root, last = Path(sys.argv[1]), int(sys.argv[2])
target, source, replace, calls = root / 'cloned_audiobook.mp3', root / 'made.mp3', os.replace, []
def stop_after(*args, **options):
    replace(*args, **options)
    if args[1] == target or Path(args[1]).name == exports.PUBLICATIONS_FILE:
        calls.append(args)
        if len(calls) == last:
            os._exit(9)
with ensure_book_state(root):
    os.replace = stop_after
    exports.publish_export_with_receipt(root, source, target, None, lambda: os.replace(source, target))
os._exit(3)
"""

# Leaves the older version of an export in the working folder and ends like a crash.
STOPPED_STAGING = """
import os, sys
from book_state_transaction import ensure_book_state
from export_staging import create_export_staging
with ensure_book_state(sys.argv[1]):
    staging = create_export_staging(sys.argv[1], 'sidecar')
    (staging.path / 'old.mp3').write_bytes(b'ID3 the older export')
    print(staging.path / 'old.mp3', flush=True)
    os._exit(9)
"""


def get_files(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*"))
            if path.is_file() and not path.name.endswith(".lock")
            and path.relative_to(root).parts[0] not in ("logs", "reports", "run_history")}


class StartTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        walk.write_book(self.root)

    def start(self):
        with self.assertLogs("AlexandriaUI", "WARNING") as logs:
            steps = _run_startup(self.root)
        return steps, "\n".join(logs.output)

    def test_every_damage_lets_the_app_start_and_keeps_the_file(self):
        for names in ((SINGLE,), (SET,), RECORDS):
            for damage, content in DAMAGE.items():
                with self.subTest(names=names, damage=damage):
                    for name in names:
                        (self.root / name).write_bytes(content)
                    before = get_files(self.root)
                    steps, log = self.start()
                    self.assertEqual(STARTED, steps)
                    self.assertEqual(before, get_files(self.root))
                    for name in names:
                        self.assertIn(name, log)
                        (self.root / name).unlink()

    def test_a_folder_or_a_link_in_place_of_the_record_stays_too(self):
        for name in RECORDS:
            (self.root / name).mkdir()
            steps, log = self.start()
            self.assertEqual((STARTED, True), (steps, name in log))
            self.assertTrue((self.root / name).is_dir())
            (self.root / name).rmdir()
            try:
                (self.root / name).symlink_to("missing")
            except OSError:  # Windows lets only some users make a link.
                continue
            steps, log = self.start()
            self.assertEqual((STARTED, True), (steps, name in log))
            self.assertTrue((self.root / name).is_symlink())
            (self.root / name).unlink()

    def test_a_damaged_book_journal_beside_it_is_named_first(self):
        (self.root / SINGLE).write_bytes(b"{bad")
        (self.root / books.JOURNAL).write_bytes(b"{bad")
        before = get_files(self.root)
        steps, log = self.start()
        self.assertEqual((STARTED, before), (steps, get_files(self.root)))
        self.assertIn(books.JOURNAL, log)
        (self.root / books.JOURNAL).unlink()
        self.assertIn(SINGLE, self.start()[1])

    def test_a_start_without_a_record_runs_every_step(self):
        self.assertEqual({**STARTED, "reset": True}, _run_startup(self.root))

    def test_a_record_in_order_is_still_settled_at_the_start(self):
        target = self.root / "cloned_audiobook.mp3"
        for last in (1, 2):
            with self.subTest(stopped_after=last):
                target.write_bytes(b"ID3 the older export")
                exports.record_export_publication(self.root, target)
                (self.root / "made.mp3").write_bytes(b"ID3 the newer export")
                stopped = subprocess.run([sys.executable, "-c", STOPPED_EXPORT, str(self.root), str(last)], cwd=APP,
                                         env={**os.environ, "PYTHONPATH": str(APP)}, stdin=subprocess.DEVNULL,
                                         capture_output=True, text=True, timeout=120)
                self.assertEqual(9, stopped.returncode, stopped.stderr[-2000:])
                self.assertTrue((self.root / SINGLE).is_file())
                self.assertEqual({**STARTED, "reset": True}, _run_startup(self.root))
                self.assertFalse((self.root / SINGLE).exists())
                self.assertIn(target.read_bytes(), (b"ID3 the older export", b"ID3 the newer export"))
                self.assertFalse(exports.is_scope_export_historical(self.root, target))

    def test_a_switch_waits_when_a_file_error_keeps_a_record_in_order_from_being_settled(self):
        target = self.root / "cloned_audiobook.mp3"
        target.write_bytes(b"ID3 the older export")
        exports.record_export_publication(self.root, target)
        (self.root / "made.mp3").write_bytes(b"ID3 the newer export")
        stopped = subprocess.run([sys.executable, "-c", STOPPED_EXPORT, str(self.root), "1"], cwd=APP,
                                 env={**os.environ, "PYTHONPATH": str(APP)}, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(9, stopped.returncode, stopped.stderr[-2000:])
        (self.root / "other.txt").write_text("Chapter 1. Another story.", encoding="utf-8")

        def switch():
            return books.apply_book_input_selection(str(self.root), str(self.root / "other.txt"), "other")
        names = (exports.PUBLICATIONS_FILE, SINGLE, "state.json", "annotated_script.json")
        before = {name: (self.root / name).read_bytes() for name in names}
        with patch_family((geese_export_journals, geese_export_publish), "_get_owned_ledger",
                          side_effect=OSError(errno.EIO, "Input/output error")), \
                self.assertRaises(books.ExportUnsettledError) as refused:
            switch()
        self.assertEqual(before, {name: (self.root / name).read_bytes() for name in names})
        fault = books.get_book_fault_response(refused.exception)
        self.assertEqual((409, "error.book.export_waiting", {"files": SINGLE}),
                         (fault.status_code, fault.key, fault.values))
        self.assertIn("Try again", fault.detail)
        switch()  # The advice works: the record is settled first, then the book opens.
        self.assertFalse((self.root / SINGLE).exists())
        self.assertEqual(b"ID3 the older export", target.read_bytes())
        self.assertEqual("other", json.loads((self.root / "state.json").read_bytes())["active_book_id"])

    def test_only_a_change_of_the_exports_waits_for_a_record_in_order(self):
        record = self.root / SINGLE
        record.write_bytes(b"{}")
        with books.allow_damaged_export_records(), books.ensure_book_state(self.root):
            for name in (exports.PUBLICATIONS_FILE, "cloned_audiobook.mp3", "audiobook.m4b"):
                with self.subTest(name), self.assertRaises(books.ExportUnsettledError):
                    books.apply_book_state_locked(self.root, {name: b"{}"}, [])
                with self.subTest(removed=name), self.assertRaises(books.ExportUnsettledError):
                    books.apply_book_state_locked(self.root, {}, [name])
            books.apply_book_state_locked(self.root, {"voice_config.json": b"{}"}, [])
        self.assertEqual(b"{}", record.read_bytes())

    def test_a_damaged_record_does_not_keep_the_other_one_from_being_finished(self):
        settled = []
        for damaged, other, name in (("recover_publication_journal", "recover_set_journal", SINGLE),
                                     ("recover_set_journal", "recover_publication_journal", SET)):
            with patch_family((geese_export_journals, geese_export_publish, exports), damaged,
                              side_effect=ValueError("broken")), \
                    patch_family((geese_export_journals, geese_export_publish, exports), other,
                                 side_effect=settled.append):
                fault = exports.get_export_record_fault(self.root, recover=True)
            self.assertEqual((name,), fault.files)
        self.assertEqual([self.root, self.root], settled)

    def test_the_reason_tells_a_newer_version_and_an_unreadable_file_from_damage(self):
        for content, reason in ((b"{bad", "damaged"), (NEWER, "newer"), (b'{"version": true}', "damaged"),
                                (b'{"version": "9"}', "damaged"), (b'{"version": 3}', "damaged")):
            for name in RECORDS:
                (self.root / name).write_bytes(content)
                fault = exports.get_export_record_fault(self.root, recover=False)
                self.assertEqual(((name,), reason), (fault.files, fault.reason), content)
                self.assertIn(name, str(fault))
                self.assertIn(name, fault.evidence)
                (self.root / name).unlink()
        with patch_family((geese_export_journals, geese_export_publish, exports), "read_set_journal",
                          side_effect=PermissionError(errno.EACCES, "denied")), \
                patch.object(file_access, "get_file_refusal", return_value=None):
            fault = exports.get_export_record_fault(self.root, recover=False)
        self.assertEqual(((SET,), "folder"), (fault.files, fault.reason))
        (self.root / SINGLE).write_bytes(NEWER)
        (self.root / SET).write_bytes(b"{bad")
        fault = exports.get_export_record_fault(self.root, recover=True)
        self.assertEqual((RECORDS, "damaged"), (fault.files, fault.reason))

    def test_a_held_lock_a_full_disk_and_a_file_in_use_are_not_called_damage(self):
        for error in (OSError(errno.ENOSPC, "No space left on device"),
                      OSError(errno.ENAMETOOLONG, "File name too long", str(self.root / SINGLE))):
            with patch_family((geese_export_journals, geese_export_publish, exports),
                              "recover_publication_journal", side_effect=error):
                self.assertIs(error, exports.get_export_record_fault(self.root, recover=True))
        with patch_family((geese_export_journals, geese_export_publish, exports),
                          "recover_publication_journal", side_effect=TimeoutError("held")), \
                self.assertRaises(TimeoutError):
            exports.get_export_record_fault(self.root, recover=True)

    @given(single=st.none() | st.binary(max_size=200) | st.sampled_from(sorted(DAMAGE.values())),
           several=st.none() | st.binary(max_size=200) | st.sampled_from(sorted(DAMAGE.values())),
           book=st.none() | st.binary(max_size=60), starts=st.integers(1, 2))
    @example(single=b"{bad", several=None, book=None, starts=2)
    @example(single=NEWER, several=b"", book=b"{bad", starts=1)
    def test_property_no_damage_stops_a_start_loses_a_file_or_lets_a_change_in(self, single, several, book, starts):
        contents = {name: content for name, content in ((SINGLE, single), (SET, several), (books.JOURNAL, book))
                    if content is not None}
        for name in (*RECORDS, books.JOURNAL):
            (self.root / name).unlink(missing_ok=True)
        for name, content in contents.items():
            (self.root / name).write_bytes(content)
        before = get_files(self.root)
        for _ in range(starts):
            steps = _run_startup(self.root)
            self.assertEqual({**STARTED, **({} if contents else {"reset": True})}, steps)
        self.assertEqual(before, get_files(self.root))
        if contents:
            with self.assertRaises((books.BookTransactionError, books.BookJournalMigrationRequired)), \
                    books.ensure_book_state(self.root):
                self.fail("A change came in.")
        if book is None:
            with books.allow_damaged_export_records(), books.ensure_book_state(self.root):
                self.assertEqual(before, get_files(self.root))


def run_walk(*arguments):
    """-> {name: result} of tests._damaged_journal_walk in a process of its own."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve() / "data"
        root.mkdir()
        run = subprocess.run([sys.executable, "-m", "tests._damaged_journal_walk", *arguments], cwd=APP,
                             env={**os.environ, "ALEXANDRIA_DATA_DIR": str(root), "PYTHONIOENCODING": "utf-8"},
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if run.returncode:
        raise AssertionError(run.stderr[-3000:])
    return {row["name"]: row for row in map(json.loads, (line for line in run.stdout.splitlines() if line[:1] == "{"))}


class RouteTests(unittest.TestCase):
    """Every way in, sent to a real app: what changes the book is refused, what reads it answers as before."""

    @classmethod
    def setUpClass(cls):
        runs = {"healthy": ("--readers",),
                "read, single": (b"{bad".hex(), "--readers", "--files", SINGLE),
                "read, both": (b"\0\0".hex(), "--readers", "--files", *RECORDS),
                "write, single": (b"{bad".hex(), "--files", SINGLE),
                "write, set": (NEWER.hex(), "--files", SET)}
        with ThreadPoolExecutor(2) as pool:
            runs = {name: pool.submit(run_walk, *arguments) for name, arguments in runs.items()}
        cls.walked = {name: run.result() for name, run in runs.items()}

    def test_every_reader_answers_as_with_a_healthy_book(self):
        healthy = self.walked["healthy"]
        self.assertGreater(len(healthy), 100)
        for url in ("/", "/api/chunks", "/api/audiobook", "/api/workspace", "/api/annotated_script", "a recording"):
            self.assertEqual(200, healthy[url]["status"], url)
        for name in ("read, single", "read, both"):
            self.assertEqual(set(healthy), set(self.walked[name]))
            for url, answer in self.walked[name].items():
                with self.subTest(records=name, url=url):
                    self.assertEqual((healthy[url]["status"], []), (answer["status"], answer["changed"]), answer)

    def test_workspace_says_which_record_is_damaged(self):
        self.assertEqual([None, {"files": [SINGLE], "reason": "damaged"}, {"files": list(RECORDS), "reason": "damaged"}],
                         [self.walked[name]["/api/workspace"]["export_record"]
                          for name in ("healthy", "read, single", "read, both")])

    def test_no_way_in_changes_the_book_and_each_names_the_record(self):
        names = {row[0] for row in walk.get_writers("a" * 64, {"revision": "", "book_token": "a" * 64}, ["a", "b"])}
        for walked, record in (("write, single", SINGLE), ("write, set", SET)):
            self.assertEqual(names, set(self.walked[walked]))
            for name, answer in self.walked[walked].items():
                with self.subTest(record=record, name=name):
                    self.assertEqual([], answer["changed"])
                    self.assertIn(answer["status"], (409, 500))
                    # routers/script.py has a sentence of its own for this one.
                    self.assertTrue(record in answer["text"] or (
                        name == "choose an uploaded file" and "Book metadata requires inspection" in answer["text"]), answer)


class AnswerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        walk.write_book(self.root)
        for module in (core, app_module):
            patcher = patch.object(module, "DATA_DIR", str(self.root))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_only_a_task_that_uses_the_book_is_refused(self):
        (self.root / SINGLE).write_bytes(b"{bad")
        for task in core.process_state:
            with self.subTest(task):
                if task in core.BOOK_INDEPENDENT_TASKS:
                    core.release_gpu_task_claim(task, core.claim_gpu_task(task))
                    continue
                with self.assertLogs("AlexandriaUI", "WARNING"), self.assertRaises(core.AppError) as refused:
                    core.claim_gpu_task(task, cpu_only=task in core.NON_GPU_TASKS)
                self.assertEqual((books.EXPORT_RECORD_KEY, {"files": SINGLE}),
                                 (refused.exception.message_key, refused.exception.message_values))
                self.assertFalse(core.is_task_running(task))

    def write_chapters(self, *names):
        folder = self.root / "chapter_exports"
        folder.mkdir()
        for name in names:
            (folder / name).write_bytes(b"ID3 " + name.encode())
        (folder / "manifest.json").write_text(json.dumps({"chapters": [{"index": i, "file": name} for i, name in enumerate(names)]}))
        for path in folder.iterdir():
            exports.record_export_publication(self.root, path)
        return folder

    def test_a_download_of_all_chapters_never_leaves_one_out_beside_a_damaged_record(self):
        folder = self.write_chapters("1.mp3", "2.mp3", "3.mp3")
        client = TestClient(app_module.app, raise_server_exceptions=False)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch_family(get_editor_family(), "DATA_DIR", str(self.root)))
        (self.root / SET).write_bytes(b"{bad")
        self.assertEqual(200, client.get("/api/chapter_exports/zip").status_code)  # All three are finished.
        (folder / "1.mp3").rename(folder / "1.aside")  # The export was stopped between two moves.
        answer = client.get("/api/chapter_exports/zip")
        self.assertEqual((500, "error.book.export_record"), (answer.status_code, answer.json()["message_key"]))
        (folder / "2.mp3").write_bytes(b"ID3 from the stopped export")
        for url in ("/api/chapter_exports/zip", "/api/chapter_exports/file/2.mp3"):
            with self.subTest(url):
                self.assertIn(SET, client.get(url).json()["detail"])  # Not "belongs to a previous book".
        (folder / "1.aside").rename(folder / "1.mp3")
        self.assertIn(SET, client.get("/api/chapter_exports/zip").json()["detail"])  # Not chapters 1 and 3 only.
        (folder / "manifest.json").unlink()
        self.assertIn(SET, client.get("/api/chapter_exports/zip").json()["detail"])  # Not "Export first".

    def test_a_chapter_that_was_asked_for_by_name_is_never_left_out_beside_a_damaged_record(self):
        self.write_chapters("1.mp3", "2.mp3")
        client = TestClient(app_module.app, raise_server_exceptions=False)
        with patch_family(get_editor_family(), 'DATA_DIR', str(self.root)):
            (self.root / SET).write_bytes(b"{bad")
            self.assertEqual(200, client.get("/api/chapter_exports/zip?names=1.mp3,2.mp3").status_code)
            answer = client.get("/api/chapter_exports/zip?names=1.mp3,3.mp3")  # The list is older than chapter 3.
        self.assertEqual((500, "error.book.export_record"), (answer.status_code, answer.json().get("message_key")))

    def test_a_reader_never_removes_the_older_version_of_the_stopped_export(self):
        stopped = subprocess.run([sys.executable, "-c", STOPPED_STAGING, str(self.root)], cwd=APP,
                                 env={**os.environ, "PYTHONPATH": str(APP)}, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(9, stopped.returncode, stopped.stderr[-2000:])
        older = Path(stopped.stdout.strip())
        (self.root / SET).write_bytes(b"{bad")
        before = get_files(self.root)
        with books.allow_damaged_export_records(), books.ensure_book_state(self.root):
            pass
        self.assertEqual(before, get_files(self.root))
        (self.root / SET).unlink()
        with books.ensure_book_state(self.root):
            pass
        self.assertFalse(older.exists())  # So the check above had something to keep.

    def stop_set_export(self, committed=False):
        """Leave the export of one file as a crash does: the file is new, the record is not finished."""
        from export_quality import get_export_file_identity
        target = self.root / "cloned_audiobook.mp3"
        target.write_bytes(b"ID3 the older export")
        exports.record_export_publication(self.root, target)
        with books.ensure_book_state(self.root):
            staging = export_staging.create_export_staging(self.root, "sidecar")
            source, backup = staging.path / "new.mp3", staging.path / "old" / target.name
            source.write_bytes(b"ID3 the newer export")
            backup.parent.mkdir()
            report = get_export_file_identity(source)
            exports.write_set_journal(self.root, [target], [backup], staged=[report], sources=[source])
            member, = exports.read_set_journal(self.root)["members"]
            made = exports.publish_export_set_member(self.root, member, report)
            if committed:
                exports.record_export_publication(self.root, target, made["sha256"], made["file_version"], export_set=True)
                with patch_family((geese_export_journals, geese_export_publish, exports),
                                  "recover_set_journal", return_value=False):
                    exports.write_set_journal(self.root, [target], [backup], committed=True)
                self.assertEqual("committed", exports.read_set_journal(self.root)["phase"])
            staging.finish(remove=False)
        (self.root / "other.txt").write_text("Chapter 1. Another story.", encoding="utf-8")
        return target

    def open_other_book(self):
        books.apply_book_input_selection(str(self.root), str(self.root / "other.txt"), "other")
        self.assertEqual("other", json.loads((self.root / "state.json").read_bytes())["active_book_id"])

    def get_named_record(self):
        with patch("routers.scripts_library.DATA_DIR", str(self.root)):
            return TestClient(app_module.app).get("/api/workspace").json().get("export_record")

    @contextlib.contextmanager
    def open_work_folder_to_all(self):
        """The app refuses its work folder then. Windows has no such rights, so there the refusal is made up."""
        folder = self.root / EXPORT_RETIREMENT_DIRECTORY
        if os.name != "nt":
            folder.chmod(0o777)
            yield
            return
        create = export_staging.create_export_staging

        def refuse(*args, **options):
            if folder.exists():
                raise StageDirectoryChanged("Unsafe or replaced retirement root")
            return create(*args, **options)
        with patch.object(export_staging, "create_export_staging", refuse):
            yield

    def check_the_user_can_go_on(self, record):
        """The one rule: a record that is still there after a try is named, and the step of the guide works."""
        for _try in range(2):
            with self.assertRaises(books.ExportUnsettledError) as refused:
                self.open_other_book()
        self.assertEqual(((record,), "waiting"), (refused.exception.files, refused.exception.reason))
        self.assertIn("Workspace says what to do", str(refused.exception))
        self.assertEqual({"files": [record], "reason": "waiting"}, self.get_named_record())
        with books.ensure_book_state(self.root):  # A line can still be changed.
            books.apply_book_state_locked(self.root, {"voice_config.json": b"{}"}, [])
        (self.root / record).rename(self.root / "moved away")
        self.assertIsNone(self.get_named_record())
        self.open_other_book()

    def test_a_record_that_waits_for_a_refused_work_folder_is_named(self):
        """After `chmod -R` no new try settles the record."""
        self.stop_set_export()
        with self.open_work_folder_to_all():
            self.check_the_user_can_go_on(SET)

    def test_a_set_is_named_whatever_keeps_it_from_being_settled(self):
        """Main opens the other book in each of these states, so "try again" alone would be a trap (#3958)."""
        def change_older_version(target):
            older, = self.root.glob(f"{EXPORT_RETIREMENT_DIRECTORY}/*/stage/old/{target.name}")
            older.write_bytes(b"ID3 retagged by a music player")

        def write_as_an_older_app(target):
            record = json.loads((self.root / SET).read_bytes())
            del record["ledger"]
            record["version"] = 2
            for member in record["members"]:
                for key in ("before", "new", "source", "parents"):
                    del member[key]
            (self.root / SET).write_text(json.dumps(record), encoding="utf-8")
            change_older_version(target)

        def delete_work_folder(_target):
            shutil.rmtree(self.root / EXPORT_RETIREMENT_DIRECTORY)
        for name, committed, change in (
                ("a chapter was retagged", False, lambda target: target.write_bytes(b"ID3 retagged")),
                ("a finished chapter was retagged", True, lambda target: target.write_bytes(b"ID3 retagged")),
                ("the older version was retagged", True, change_older_version),
                ("the work folder was deleted", False, delete_work_folder),
                ("an older app wrote the record", False, write_as_an_older_app)):
            with self.subTest(name):
                self.setUp()
                target = self.stop_set_export(committed=committed)
                change(target)
                made = target.read_bytes()
                self.check_the_user_can_go_on(SET)
                if change is not write_as_an_older_app:  # That kind of record puts the older version back first.
                    self.assertEqual(made, target.read_bytes())

    def test_a_record_that_only_waits_for_the_work_folder_does_not_keep_the_user_in_the_book(self):
        """The app stopped again while it cleaned up, then the folder came back from a backup."""
        target = self.stop_set_export()
        with patch.object(export_staging, "retire_settled_export_staging", side_effect=OSError(errno.EIO, "stopped")), \
                books.ensure_book_state(self.root):
            self.assertEqual("settled", exports.read_set_journal(self.root)["phase"])
        self.assertEqual(b"ID3 the older export", target.read_bytes())
        folder = self.root / EXPORT_RETIREMENT_DIRECTORY
        shutil.copytree(folder, self.root / "backup")
        folder.rename(self.root / "first")  # It stays, so the copy can't get the same inode.
        (self.root / "backup").rename(folder)
        self.assertEqual({"files": [SET], "reason": "waiting"}, self.get_named_record())
        self.open_other_book()

    def test_a_single_record_beside_a_settled_set_still_waits(self):
        self.stop_set_export()
        (self.root / SINGLE).write_bytes(b"{}")
        with patch.object(export_staging, "retire_settled_export_staging", side_effect=OSError(errno.EIO, "stopped")), \
                patch_family((geese_export_journals, geese_export_publish, exports),
                             "recover_publication_journal", return_value=False):
            with self.assertRaises(books.ExportUnsettledError) as refused:
                self.open_other_book()
        self.assertEqual("settled", exports.read_set_journal(self.root)["phase"])
        self.assertEqual(RECORDS, refused.exception.files)

    def test_opening_a_saved_book_names_a_record_that_no_try_settles(self):
        self.stop_set_export().write_bytes(b"ID3 retagged by a music player")
        (self.root / "scripts").mkdir(exist_ok=True)
        (self.root / "scripts" / "saved.json").write_text('[{"speaker": "NARRATOR", "text": "A line."}]', encoding="utf-8")
        with patch.multiple("routers.scripts_library", DATA_DIR=str(self.root), SCRIPTS_DIR=str(self.root / "scripts")):
            answer = TestClient(app_module.app, raise_server_exceptions=False).post("/api/scripts/load", json={"name": "saved"})
        self.assertEqual((409, books.EXPORT_WAITING_KEY), (answer.status_code, answer.json().get("message_key")), answer.text)

    def test_a_finished_set_is_settled_by_the_switch(self):
        target = self.stop_set_export(committed=True)
        self.open_other_book()
        self.assertEqual((b"ID3 the newer export", False), (target.read_bytes(), (self.root / SET).exists()))
        self.assertIsNone(self.get_named_record())

    def test_a_book_that_cannot_be_read_does_not_hide_the_record(self):
        """The Workspace page answers 409 then, but another book opens, so the record is all that keeps the user in."""
        def stick():
            self.stop_set_export().write_bytes(b"ID3 retagged by a music player")
        for record, reason, leave in ((SET, "waiting", stick), (SINGLE, "damaged", lambda: (self.root / SINGLE).write_bytes(b"{bad"))):
            for name, content in (("annotated_script.json", b'[{"speaker"'), ("voice_config.json", bytes(64))):
                with self.subTest(record=record, unreadable=name):
                    self.setUp()
                    leave()
                    (self.root / "other.txt").write_text("Chapter 1. Another story.", encoding="utf-8")
                    (self.root / name).write_bytes(content)
                    with patch("routers.scripts_library.DATA_DIR", str(self.root)):
                        client = TestClient(app_module.app)
                        self.assertEqual(409, client.get("/api/workspace").status_code)
                        with self.assertRaises(books.ExportTransactionError):
                            self.open_other_book()
                        summary = client.get("/api/book/recovery").json()
                        self.assertEqual(("clean", {"files": [record], "reason": reason}),
                                         (summary["status"], summary["export_record"]))
                        (self.root / record).rename(self.root / "moved away")
                        self.assertIsNone(client.get("/api/book/recovery").json()["export_record"])
                    self.open_other_book()

    def read_page(self):
        """-> what the user reads: the real answers in the real page."""
        paths = {"DATA_DIR": str(self.root), "AUDIOBOOK_PATH": str(self.root / "cloned_audiobook.mp3")}
        answers = {}
        with patch.multiple("routers.scripts_library", **paths):
            client = TestClient(app_module.app)
            for path in ("/api/workspace", "/api/book/recovery"):
                answer = client.get(path)
                answers[path] = answer.json() if answer.status_code == 200 else None
        shown = self.root.parent / f"{self.root.name}.page"
        self.addCleanup(shown.unlink, missing_ok=True)
        workspace_page.BookWorkspaceJsTests.run_js(self, "const answers=" + json.dumps(answers) + ",shown=" + json.dumps(str(shown)) + r''';
(async()=>{
 for(const [path,answer] of Object.entries(answers)){responses[path]=answer||new Error('409');}
 await context.refreshBookWorkspace();fs.writeFileSync(shown,elements('workspace-feedback').textContent);
})().catch(e=>{console.error(e);process.exitCode=1;});
''')
        return shown.read_text(encoding="utf-8")

    def test_the_user_reads_the_name_of_the_record_beside_an_exported_file(self):
        """The page used to refuse the whole answer, because the server sent an output status that it did not declare."""
        self.assertIn("Book status updated", self.read_page())
        target = self.stop_set_export()
        for name in RECORDS:
            for content in (b"{bad", b"", NEWER):
                with self.subTest(record=name, content=content):
                    (self.root / SET).unlink(missing_ok=True)
                    (self.root / name).write_bytes(content)
                    self.assertTrue(target.exists())
                    text = self.read_page()
                    self.assertTrue(text.startswith("You can read and listen") and name in text, text)
                    (self.root / name).unlink()
        target.write_bytes(b"ID3 the older export")
        exports.record_export_publication(self.root, target)
        self.open_other_book()  # The exported file of the book before is no fault either.
        self.assertIn("Book status updated", self.read_page())

    def test_the_question_after_a_failed_read_changes_no_file_and_a_busy_book_is_no_fault(self):
        self.stop_set_export()
        before = get_files(self.root)
        with patch("routers.scripts_library.DATA_DIR", str(self.root)):
            client = TestClient(app_module.app, raise_server_exceptions=False)
            self.assertEqual({"files": [SET], "reason": "waiting"}, client.get("/api/book/recovery").json()["export_record"])
            self.assertEqual(before, get_files(self.root))
            with books.book_operator_locked(self.root):  # A running export has a record too.
                answer = client.get("/api/book/recovery")
        self.assertEqual((200, True, None), (answer.status_code, answer.json()["locked"], answer.json()["export_record"]))

    def test_a_waiting_record_beside_a_damaged_one_is_named_too(self):
        self.stop_set_export().write_bytes(b"ID3 retagged by a music player")
        (self.root / SINGLE).write_bytes(b"{bad")
        self.assertEqual({"files": list(RECORDS), "reason": "damaged"}, self.get_named_record())

    def test_a_record_that_the_system_refuses_to_open_is_named_too(self):
        """Another program holds it open, for example. The refusal has a text of its own, and Workspace must not be silent."""
        self.stop_set_export()
        held = PermissionError(errno.EACCES, "The process cannot access the file", str(self.root / SET))
        with patch.object(file_access, "get_file_refusal", return_value=True), \
                patch_family((geese_export_journals, geese_export_publish, exports),
                             "recover_set_journal", side_effect=held):
            self.assertEqual({"files": [SET], "reason": "folder"}, self.get_named_record())
        self.assertIsNone(self.get_named_record())  # The next look settles it, and the message goes away.

    def test_a_file_error_that_passes_needs_no_step_of_the_guide(self):
        self.stop_set_export()
        with patch_family((geese_export_journals, geese_export_publish), "_get_owned_ledger",
                          side_effect=OSError(errno.EIO, "Input/output error")), \
                self.assertRaises(books.ExportUnsettledError):
            self.open_other_book()
        self.open_other_book()  # "Try again" was right.
        self.assertIsNone(self.get_named_record())

    def ask(self, method):
        probe = FastAPI()

        async def use_book():
            with books.ensure_book_state(self.root):
                return {}
        probe.add_api_route("/book", use_book, methods=[method])
        probe.add_middleware(core.TaskClaimMiddleware)
        probe.exception_handlers.update(app_module.app.exception_handlers)
        return TestClient(probe, raise_server_exceptions=False).request(method, "/book")

    def test_a_reader_comes_in_and_a_change_gets_the_text_without_a_path(self):
        (self.root / SET).write_bytes(b"{bad")
        self.assertEqual(200, self.ask("GET").status_code)
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            with self.assertLogs("AlexandriaUI", "WARNING") as logs:
                answer = self.ask(method)
            self.assertEqual((500, books.EXPORT_RECORD_KEY), (answer.status_code, answer.json()["message_key"]))
            self.assertIn(SET, answer.json()["detail"])
            self.assertNotIn(str(self.root), answer.text)
            self.assertNotIn("Expecting property name", answer.text)
            self.assertIn("Expecting property name", "\n".join(logs.output))
        self.assertFalse(books._book_reader.get())

    def test_a_record_that_another_program_holds_open_is_no_damage_on_windows(self):
        (self.root / SINGLE).write_bytes(b"{}")
        error = PermissionError(errno.EACCES, "The process cannot access the file", str(self.root / SINGLE))
        error.winerror = 32
        windows = SimpleNamespace(name="nt", path=ntpath, fsdecode=os.fsdecode, PathLike=os.PathLike,
                                  walk=lambda path: iter(()))
        with patch.multiple(file_access, os=windows, _is_open_elsewhere=lambda path: True,
                            is_windows_read_only=lambda path: False, are_long_windows_paths_enabled=lambda: True), \
                patch_family((geese_export_journals, geese_export_publish, exports),
                             "recover_publication_journal", side_effect=error):
            answer = self.ask("POST")
            with self.assertLogs("AlexandriaUI", "WARNING"):
                self.assertEqual(STARTED, _run_startup(self.root))
        self.assertEqual((409, "error.file.in_use"), (answer.status_code, answer.json().get("message_key")), answer.text)
        self.assertIn(SINGLE, answer.json()["detail"])
        self.assertNotIn(str(self.root), answer.text)

    def test_a_reader_leaves_other_leftovers_alone_until_the_record_is_gone(self):
        left = self.root / "retired_take_history" / f".pending-{'c' * 32}"
        left.mkdir(parents=True)
        (left / "0.wav").write_bytes(b"RIFF")
        (self.root / SINGLE).write_bytes(b"{bad")
        self.assertEqual((200, True), (self.ask("GET").status_code, left.exists()))
        (self.root / SINGLE).unlink()
        self.assertEqual((200, False), (self.ask("GET").status_code, left.exists()))


class WorkspaceTests(unittest.TestCase):
    def test_the_page_names_the_record_and_the_next_step(self):
        workspace_page.BookWorkspaceJsTests.run_js(self, "const single=" + json.dumps(SINGLE) + ",both=" + json.dumps(RECORDS) + r''';
(async()=>{
 const feedback=()=>elements('workspace-feedback').textContent;
 for(const [reason,words] of [['damaged','copy the whole Alexandria folder'],[undefined,'copy the whole Alexandria folder'],
   ['newer','Click Update in Pinokio'],['waiting','start Alexandria again. If this message is still here'],['folder','Close other programs that use the Alexandria folder']]){
  responses['/api/workspace']={...snapshot(),export_record:{files:[single],reason}};
  assert.notEqual(await context.refreshBookWorkspace(),null);
  assert(feedback().startsWith('You can read')&&feedback().includes(words)&&feedback().includes(single),feedback());
  assert.equal(elements('workspace-book-name').textContent,'Book A');
 }
 responses['/api/workspace']={...snapshot(),export_record:{files:both,reason:'damaged'}};await context.refreshBookWorkspace();
 assert(both.every(name=>feedback().includes(name)),feedback());
 for(const record of [undefined,null,'x',{},{files:[]},{files:'x'},{files:[7]}]){
  responses['/api/workspace']={...snapshot(),export_record:record};await context.refreshBookWorkspace();
  assert(feedback().startsWith('Book status updated'),JSON.stringify(record)+feedback());
 }
 responses['/api/workspace']=new Error('409');
 responses['/api/book/recovery']={status:'clean',commands:[],export_record:{files:both,reason:'waiting'}};
 assert.equal(await context.refreshBookWorkspace(),null);
 assert(feedback().startsWith("Alexandria can't read the open book.")&&both.every(name=>feedback().includes(name)),feedback());
 responses['/api/book/recovery'].status='pending';await context.refreshBookWorkspace();  // The stopped book switch comes first.
 assert(feedback().startsWith('An interrupted book save'),feedback());responses['/api/book/recovery'].status='clean';
 responses['/api/workspace']={...snapshot(),name:7};await context.refreshBookWorkspace();
 assert(feedback().startsWith("Alexandria can't read the open book.")&&both.every(name=>feedback().includes(name)),feedback());
 responses['/api/book/recovery']={status:'clean',commands:[],export_record:null};await context.refreshBookWorkspace();
 assert(feedback().startsWith('Book status was incomplete'),feedback());
 responses['/api/workspace']=new Error('409');await context.refreshBookWorkspace();
 assert(feedback().includes('earlier reading'),feedback());
})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_every_language_and_its_guide_say_the_same_steps(self):
        project = APP.parent
        for language, suffix in (("en", ""), ("es-419", "_ES"), ("ja", "_JA"), ("zh-CN", "_CN")):
            with self.subTest(language):
                texts = json.loads((project / f"app/static/i18n/ui.{language}.json").read_text(encoding="utf-8"))
                guide = f"docs/guides/BOOK_SWITCH_RECOVERY{suffix}.md"
                for reason in ("book_unreadable", "damaged", "folder", "newer", "waiting"):
                    text = texts[f"safety.home.export_record.{reason}"]
                    self.assertIn(guide, text)
                    self.assertIn("{files}", text)
                for words in ("Files", "Open in File Explorer"):
                    self.assertIn(words, texts["safety.home.export_record.damaged"])
                self.assertIn("Update", texts["safety.home.export_record.newer"])
                steps = (project / guide).read_text(encoding="utf-8")
                for name in RECORDS:
                    self.assertIn(f"`{name}`", steps)


if __name__ == "__main__":
    unittest.main()
