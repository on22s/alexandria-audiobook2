"""Book loading must invalidate exports and exclude running/starting exporters."""
import asyncio
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import core
import book_state_transaction as book_transaction
from project import CHAPTER_EXPORT_DIR
from routers import editor, scripts_library as library
from tests.test_support import HANG_SECONDS, book_publication_mutations, intercept_book_publications
from tests.refactor_patch_helpers import patch_target


class SavedBookExportTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.scripts = self.root / "scripts"
        self.scripts.mkdir()
        (self.scripts / "book_b.json").write_text("[]")
        self.active = self.root / "annotated_script.json"
        self.active.write_text('[{"text":"old"}]')
        self.exports = [self.root / "cloned_audiobook.mp3", self.root / "audiobook.m4b",
                        self.root / "audacity_export.zip", self.root / CHAPTER_EXPORT_DIR]
        for path in self.exports[:3]:
            path.write_bytes(b"old book audio")
        self.exports[3].mkdir()
        (self.exports[3] / "chapter.mp3").write_bytes(b"old chapter")
        (self.exports[3] / "manifest.json").write_text(json.dumps(
            {"chapters": [{"file": "chapter.mp3"}]}))
        self.state = {name: {"running": False} for name in (
            "audio", "script", "review", "persona", "nicknames",
            "audacity_export", "m4b_export", "chapter_export")}
        for module in (library, editor):
            for name, value in (("DATA_DIR", str(self.root)),
                                ("AUDIOBOOK_PATH", str(self.exports[0])),
                                ("M4B_PATH", str(self.exports[1]))):
                self.stack.enter_context(patch_target(module, name, value, create=True))
        for name, value in (("SCRIPT_PATH", str(self.active)),
                            ("SCRIPTS_DIR", str(self.scripts)),
                            ("VOICE_CONFIG_PATH", str(self.root / "voice_config.json")),
                            ("CHUNKS_PATH", str(self.root / "chunks.json")),
                            ("process_state", self.state)):
            self.stack.enter_context(patch.object(library, name, value))
        self.stack.enter_context(patch.object(core, "DATA_DIR", str(self.root)))
        self.stack.enter_context(patch.object(core, "process_state", self.state))
        self.stack.enter_context(patch.object(core, "_task_claims", {}))
        self.stack.enter_context(patch.object(core, "_gpu_leases", {}))
        self.stack.enter_context(patch.object(library, "_get_saved_book_id", return_value="b"))

    def load(self, name="book_b"):
        return asyncio.run(library.load_script(library.ScriptLoadRequest(name=name)))

    def test_load_removes_all_previous_book_downloads(self):
        self.load()
        self.assertEqual("[]", self.active.read_text())
        self.assertFalse(any(path.exists() for path in self.exports))
        for download in (editor.get_audiobook, editor.get_audiobook_m4b,
                         editor.export_zip, editor.get_audacity_export,
                         editor.download_chapters_zip,
                         lambda: editor.download_chapter("chapter.mp3")):
            with self.subTest(download=download), self.assertRaises(HTTPException) as error:
                asyncio.run(download())
            self.assertEqual(404, error.exception.status_code)
        self.assertEqual([], asyncio.run(editor.list_chapter_exports())["chapters"])

    def test_each_busy_writer_refuses_load_without_discarding_exports(self):
        for task in self.state:
            with self.subTest(task=task):
                self.state[task]["running"] = True
                try:
                    with self.assertRaises(HTTPException) as error:
                        self.load()
                    self.assertEqual(409, error.exception.status_code)
                    self.assertIn(task, error.exception.detail)
                    self.assertTrue(all(path.exists() for path in self.exports))
                    self.assertIn("old", self.active.read_text())
                finally:
                    self.state[task]["running"] = False

    def test_missing_book_preserves_exports(self):
        with self.assertRaises(HTTPException) as error:
            self.load("missing")
        self.assertEqual(404, error.exception.status_code)
        self.assertTrue(all(path.exists() for path in self.exports))

    def test_load_without_exports_succeeds(self):
        for path in self.exports[:3]:
            path.unlink()
        import shutil
        shutil.rmtree(self.exports[3])
        self.assertEqual("loaded", self.load()["status"])

    def test_failed_export_invalidation_restores_exact_book_and_downloads(self):
        before = {str(path.relative_to(self.root)):path.read_bytes()
                  for path in [self.active,*self.exports[:3],self.exports[3]/'chapter.mp3',self.exports[3]/'manifest.json']}
        def fail_export(ordinal,name,args):
            # The export's own invalidation: a v3 backup move or a v4 removal
            # exchange both start at the export name (#1660).
            if args and Path(args[0]) == self.exports[1]:
                raise PermissionError("export is open")
        with book_publication_mutations(book_transaction,before=fail_export),self.assertRaisesRegex(PermissionError,'export is open'):
            self.load()
        self.assertEqual(before,{name:(self.root/name).read_bytes() for name in before})
        self.assertFalse((self.root/'state.json').exists())
        owner=core.claim_gpu_task("audacity_export")
        self.assertTrue(core.release_gpu_task_claim("audacity_export",owner))

    def test_export_reservation_waits_until_book_switch_finishes(self):
        copying = threading.Event()
        release_copy = threading.Event()
        attempted = threading.Event()
        try_reserve = threading.Event()
        fence_exiting = threading.Event()
        release_fence = threading.Event()
        mutex = threading.Lock()
        real_switch = library.ensure_book_switch_allowed

        class ObservedLock:
            def __enter__(self):
                if threading.current_thread().name == "export-reservation":
                    attempted.set()
                    if not try_reserve.wait(HANG_SECONDS):
                        raise RuntimeError("test did not release export reservation")
                mutex.acquire()
            def __exit__(self, *args):
                mutex.release()
        lock = ObservedLock()

        @contextmanager
        def pause_fence_exit(**kwargs):
            with real_switch(**kwargs):
                yield
                fence_exiting.set()
                if not release_fence.wait(3):
                    raise RuntimeError("test did not release task admission")

        def pause_before_active(target):
            if Path(target) == self.active:
                copying.set()
                if not release_copy.wait(3):
                    raise RuntimeError("test did not release native publication")
        errors, observations = [], []
        def load():
            try:
                self.load()
            except Exception as error:
                errors.append(error)
        def reserve():
            try:
                owner=core.claim_gpu_task("audacity_export")
                try:
                    observations.append((self.active.read_text(), self.exports[0].exists()))
                finally:core.release_gpu_task_claim("audacity_export",owner)
            except Exception as error:
                errors.append(error)
        with patch.object(core, "_gpu_lock", lock), \
             patch.object(library, "_gpu_lock", lock, create=True), \
             patch.object(library, "ensure_book_switch_allowed", pause_fence_exit), \
             intercept_book_publications(book_transaction, before=pause_before_active):
            loader = threading.Thread(target=load)
            exporter = threading.Thread(target=reserve, name="export-reservation")
            loader.start()
            try:
                self.assertTrue(copying.wait(HANG_SECONDS), 'the load never started to copy the book')
                exporter.start()
                self.assertTrue(attempted.wait(2))
                self.assertTrue(mutex.locked(), "book switch did not hold the task mutex during publication")
                release_copy.set()
                self.assertTrue(fence_exiting.wait(HANG_SECONDS), 'the load never finished the book switch')
                self.assertTrue(mutex.locked(), "task mutex released before kernel admission")
            finally:
                release_copy.set()
                try_reserve.set()
                release_fence.set()
                loader.join(3)
                if exporter.ident is not None:
                    exporter.join(3)
        self.assertFalse(loader.is_alive() or exporter.is_alive())
        self.assertEqual([], errors)
        self.assertEqual([("[]", False)], observations)
