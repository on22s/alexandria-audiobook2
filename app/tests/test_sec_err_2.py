"""Regression tests for #3488 (EPUB 409 path leak), #3487 (ABS send and download journal states), and #3492 (Japanese casting-marks term)."""
import errno
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import editor
from tests.test_chunk_lock_journal_safety import editor_http_fixture
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
from tests.refactor_patch_helpers import get_editor_family, patch_family


class SecErr2Tests(unittest.TestCase):
    def _epub_fixture(self, root):
        import project_scope_exports as exports
        import readalong_export
        epub = Path(readalong_export.get_epub_output_path(root))
        receipt_path = Path(readalong_export.get_epub_receipt_output_path(root))
        mp3 = root / "cloned_audiobook.mp3"
        epub_bytes = b"synthetic epub"
        mp3_bytes = b"synthetic mp3"
        epub.write_bytes(epub_bytes)
        receipt_path.write_bytes(b"{}")
        mp3.write_bytes(mp3_bytes)
        for path in (epub, receipt_path, mp3):
            exports.record_export_publication(root, path)
        receipt = {
            "epub_sha256": hashlib.sha256(epub_bytes).hexdigest(),
            "audio_sha256": hashlib.sha256(mp3_bytes).hexdigest(),
        }
        return epub, receipt_path, mp3, receipt, len(mp3_bytes)

    def _app(self):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(editor.router)
        return app

    def test_epub_readaloud_409_logs_oserror_cause_without_leaking_path(self):
        import audio_source_io
        import epub_readaloud
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            epub, receipt_path, mp3, receipt, mp3_len = self._epub_fixture(root)
            err_msg = "Permission denied"
            app = self._app()

            cases = (
                ("receipt_read", "error.epub.receipt_invalid",
                 "EPUB read-aloud receipt is invalid. Check the server log and rebuild the EPUB read-aloud.",
                 readalong_export, "read_bounded_metadata_bytes", str(receipt_path)),
                ("epub_hash_read", "error.epub.invalid",
                 "EPUB read-aloud is invalid. Check the server log and rebuild the EPUB read-aloud.",
                 audio_source_io, "read_bounded_audio_hash", str(epub)),
                ("epub_validate", "error.epub.invalid",
                 "EPUB read-aloud is invalid. Check the server log and rebuild the EPUB read-aloud.",
                 epub_readaloud, "validate_epub_readaloud", str(epub)),
                ("audio_hash_read", "error.epub.invalid",
                 "EPUB read-aloud is invalid. Check the server log and rebuild the EPUB read-aloud.",
                 readalong_sidecar, "get_audio_file_sha256", str(mp3)),
            )

            for label, key, detail, mod, attr, leaked_path in cases:
                with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                        patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                        patch.object(epub_readaloud, "validate_epub_readaloud"), \
                        patch.object(readalong_sidecar, "get_audio_file_sha256",
                                     return_value=(receipt["audio_sha256"], mp3_len)), \
                        patch.object(mod, attr, side_effect=PermissionError(errno.EACCES, err_msg, leaked_path)), \
                        TestClient(app, raise_server_exceptions=False) as client:
                    for route in ("/api/readaloud_epub", "/api/readaloud_epub/audio"):
                        with self.subTest(case=label, route=route), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            response = client.get(route)
                        self.assertEqual(409, response.status_code, response.text)
                        body = response.json()
                        self.assertEqual(key, body["message_key"])
                        self.assertEqual(detail, body["detail"])
                        self.assertNotIn(str(root), response.text)
                        self.assertNotIn(leaked_path, response.text)
                        self.assertNotIn(err_msg, response.text)
                        joined = "\n".join(captured.output)
                        expected_log = (
                            "EPUB read-aloud receipt is invalid"
                            if key == "error.epub.receipt_invalid"
                            else "EPUB read-aloud is invalid"
                        )
                        self.assertTrue(
                            any(record.getMessage() == expected_log for record in captured.records),
                            joined)
                        self.assertIn(err_msg, joined)
                        self.assertIn(leaked_path, joined)

    def test_abs_send_reports_damaged_legacy_and_busy_journals(self):
        with editor_http_fixture() as (root, _, _, _):
            token = books.get_book_operation_token(root)
            journal = root / books.JOURNAL
            app = self._app()
            payload = {
                "expected_book_token": token,
                "base_url": "http://abs.invalid:13378",
                "export_file": "cloned_audiobook.mp3",
                "library_id": "lib1",
                "folder_id": "fol1",
                "title": "Synthetic Book",
                "preview_id": "preview-1",
                "right_to_share": True,
            }
            lock = books.book_operator_locked

            def short_wait(folder, timeout=10):
                return lock(folder, timeout=min(0.05, timeout))

            with patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                damaged = b"{malformed"
                journal.write_bytes(damaged)
                with self.subTest(fault="damaged"), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.post("/api/abs/send", json=payload)
                self._assert_fault(response, root, 500, books.BookTransactionError.DETAIL,
                                   "safety.generation.book_recovery_detail")
                self.assertEqual(damaged, journal.read_bytes())
                self.assertIn("Book storage failure", "\n".join(captured.output))
                recover.assert_not_called()

                journal.unlink()
                legacy = b'{"version":1}'
                journal.write_bytes(legacy)
                with self.subTest(fault="legacy"), \
                        patch_family((ghislaine_book_transaction_recovery, books), '_validate_recovery_journal_shape',
                                     side_effect=books.BookJournalMigrationRequired("legacy v1 journal")), \
                        self.assertLogs("AlexandriaUI", level="WARNING"):
                    response = client.post("/api/abs/send", json=payload)
                self._assert_fault(response, root, 409, books.BOOK_JOURNAL_MIGRATION_DETAIL,
                                   "safety.generation.book_recovery_detail")
                self.assertEqual(legacy, journal.read_bytes())

                journal.unlink()
                with self.subTest(fault="busy"), \
                        patch.object(books, "book_operator_locked", short_wait):
                    with books.book_operator_locked(root):
                        response = client.post("/api/abs/send", json=payload)
                self._assert_fault(response, root, 409, books.BOOK_STATE_BUSY_DETAIL,
                                   books.BOOK_STATE_BUSY_KEY)

    def test_download_routes_report_damaged_legacy_and_pending_journals_without_recovery(self):
        import project_scope_exports as exports

        class _InterruptBeforeCommit(RuntimeError):
            pass

        with editor_http_fixture() as (root, _, _, _):
            mp3 = root / "cloned_audiobook.mp3"
            m4b = root / "audiobook.m4b"
            aud = root / "audacity_export.zip"
            ch_dir = Path(editor._chapter_export_dir())
            ch_dir.mkdir()
            ch = ch_dir / "one.mp3"
            epub = root / "readaloud.epub"
            for path in (mp3, m4b, aud, ch, epub):
                path.write_bytes(b"synthetic")
                exports.record_export_publication(root, path)
            (ch_dir / "manifest.json").write_text(
                json.dumps({"chapters": [{"file": "one.mp3", "index": 0}]}), encoding="utf-8")
            journal = root / books.JOURNAL
            app = self._app()
            download_calls = (
                ("HEAD /api/audiobook", lambda c: c.head("/api/audiobook")),
                ("GET /api/audiobook", lambda c: c.get("/api/audiobook")),
                ("GET /api/audiobook_m4b", lambda c: c.get("/api/audiobook_m4b")),
                ("GET /api/export_audacity", lambda c: c.get("/api/export_audacity")),
                ("GET /api/export_zip", lambda c: c.get("/api/export_zip")),
                ("GET /api/chapter_exports/file/one.mp3", lambda c: c.get("/api/chapter_exports/file/one.mp3")),
                ("GET /api/chapter_exports/zip", lambda c: c.get("/api/chapter_exports/zip")),
                ("GET /api/readaloud_epub", lambda c: c.get("/api/readaloud_epub")),
                ("GET /api/readaloud_epub/audio", lambda c: c.get("/api/readaloud_epub/audio")),
            )

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "M4B_PATH", str(m4b)), \
                    patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                damaged = b"{malformed"
                journal.write_bytes(damaged)
                for name, call in download_calls:
                    with self.subTest(route=name, fault="damaged"):
                        response = call(client)
                        if name.startswith("HEAD "):
                            self.assertEqual(500, response.status_code)
                        else:
                            self._assert_fault(response, root, 500, books.BookTransactionError.DETAIL,
                                               "safety.generation.book_recovery_detail")
                        self.assertEqual(damaged, journal.read_bytes())
                recover.assert_not_called()

                journal.unlink()
                legacy = b'{"version":1}'
                journal.write_bytes(legacy)
                with patch_family((ghislaine_book_transaction_recovery, books), '_validate_recovery_journal_shape',
                                  side_effect=books.BookJournalMigrationRequired("legacy v1 journal")):
                    for name, call in download_calls:
                        with self.subTest(route=name, fault="legacy"):
                            response = call(client)
                            if name.startswith("HEAD "):
                                self.assertEqual(409, response.status_code)
                            else:
                                self._assert_fault(response, root, 409, books.BOOK_JOURNAL_MIGRATION_DETAIL,
                                                   "safety.generation.book_recovery_detail")
                            self.assertEqual(legacy, journal.read_bytes())
                recover.assert_not_called()

                journal.unlink()

                def interrupt(*_args, **_kwargs):
                    raise _InterruptBeforeCommit()

                with patch.object(books, "_validate_staged_replacement", side_effect=interrupt), \
                        patch.object(books, "_retire_unpublished_journal", side_effect=interrupt), \
                        self.assertRaises(_InterruptBeforeCommit):
                    with books.ensure_book_state(root):
                        books.apply_book_state_locked(root, {"state.json": b'{"active_book_id":"next"}'}, [])
                self.assertEqual("valid", books.get_book_journal_status(root))
                recover.reset_mock()
                pending_bytes = journal.read_bytes()
                pending_detail = (
                    "Saved book state is unreadable. Reload or switch books before continuing; "
                    "saved progress and audio have been preserved."
                )
                for name, call in download_calls:
                    with self.subTest(route=name, fault="valid_pending"):
                        response = call(client)
                        if name.startswith("HEAD "):
                            self.assertEqual(409, response.status_code)
                        else:
                            self._assert_fault(response, root, 409, pending_detail,
                                               "error.book.chunk_snapshot_unreadable")
                        self.assertEqual(pending_bytes, journal.read_bytes())
                recover.assert_not_called()

            # Body errors raised after admission succeeded must propagate untouched.
            journal.unlink()
            with self.assertRaises(books.BookJournalMigrationRequired) as caught_legacy:
                with exports.export_reader_admission(root):
                    raise books.BookJournalMigrationRequired("body legacy")
            self.assertEqual("body legacy", str(caught_legacy.exception))
            with self.assertRaises(ValueError) as caught_value:
                with exports.export_reader_admission(root):
                    raise ValueError("body value error")
            self.assertEqual("body value error", str(caught_value.exception))

    def test_japanese_casting_marks_corrupt_uses_matching_term(self):
        ja_path = Path(__file__).resolve().parent.parent / "static" / "i18n" / "ui.ja.json"
        ja = json.loads(ja_path.read_text(encoding="utf-8"))
        self.assertIn("キャスティングの評価", ja["casting.action.save-mark"])
        self.assertIn("キャスティングの評価", ja["research.action.save-marks"])
        value = ja["error.voice.casting_marks_corrupt"]
        self.assertIn("キャスティングの評価", value)
        self.assertNotIn("キャスティングマーク", value)

    def _assert_fault(self, response, root, status, detail, key):
        self.assertEqual(status, response.status_code, response.text)
        self.assertNotIn(str(root), response.text)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(detail, response.json()["detail"])
        self.assertEqual(key, response.json()["message_key"])


if __name__ == "__main__":
    unittest.main()
