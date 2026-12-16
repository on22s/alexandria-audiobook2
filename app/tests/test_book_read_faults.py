"""#3345: Script and Editor readers share the book journal's HTTP contract."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import editor, script
from tests.test_chunk_lock_journal_safety import editor_http_fixture


class BookReadFaultTests(unittest.TestCase):
    def test_chapter_listing_distinguishes_missing_files_from_book_faults(self):
        with editor_http_fixture() as (root, _, _, _):
            folder = Path(editor._chapter_export_dir())
            folder.mkdir()
            audio = folder / "one.mp3"
            audio.write_bytes(b"synthetic audio")
            manifest = folder / "manifest.json"
            chapters = [{"file": audio.name, "index": 0}, {"file": "missing.wav", "index": 1}]
            raw = json.dumps({"chapters": chapters}).encode()
            manifest.write_bytes(raw)
            app = FastAPI()
            app.include_router(editor.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            journal = root / books.JOURNAL
            route = "/api/chapter_exports"

            def assert_listing():
                response = client.get(route)
                self.assertEqual(200, response.status_code, response.text)
                self.assertNotIn(str(root), response.text)
                self.assertEqual([(audio.name, True, len(b"synthetic audio")), ("missing.wav", False, 0)],
                                 [(r["file"], r["exists"], r["bytes"]) for r in response.json()["chapters"]])

            with patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                assert_listing()
                with books.book_operator_locked(root):
                    with self.subTest(fault="busy"):
                        self._assert_fault(client.get(route), root, 409,
                                           books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY)
                assert_listing()
                journal.write_bytes(b"{synthetic damage")
                with self.subTest(fault="damaged"):
                    self._assert_fault(client.get(route), root, 500, books.BookTransactionError.DETAIL,
                                       "safety.generation.book_recovery_detail")
                self.assertEqual(b"{synthetic damage", journal.read_bytes())
                journal.unlink()
                assert_listing()
                recover.assert_not_called()
                self.assertEqual(raw, manifest.read_bytes())
                self.assertEqual(b"synthetic audio", audio.read_bytes())

    def test_reads_report_busy_and_damaged_books_and_recover_after_release(self):
        rows = [{"id": i, "uid": f"line-{i}", "speaker": "A", "text": text, "status": "pending"}
                for i, text in enumerate(("Synthetic", "sentence."))]
        with editor_http_fixture(rows) as (root, manager, states, _client):
            app = FastAPI()
            app.include_router(script.router)
            app.include_router(editor.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            token = books.get_book_operation_token(root)
            auth = f"expected_book_token={token}"
            audio = f"{auth}&expected_uid=line-0&sha256=" + "b" * 64
            missing_audio = {
                "take_snapshots/" + "a" * 32 + f"/audio?{audio}&source_book_token={token}":
                    "Saved snapshot changed or no longer exists. Refresh history.",
                f"chunks/0/word_timing/audio?{audio}": "Invalid chunk audio path",
            }
            preview = {"expected_book_token": token, "speakers": ["A"],
                       "expected_options_revision": editor.get_snapshot_digest(manager.load_chunks())}
            routes = (
                "generate_script/recovery/detail", "annotated_script", "annotated_script/diff",
                "chunks", "chunks/playback_plan", "chunks/playback_gap?from_id=0&to_id=1",
                "chunks/status", f"chunks/repair_options?expected_book_token={token}",
                f"chunks/quality?expected_book_token={token}", "audio/estimate", "editor/integrity",
                f"export_quality?expected_book_token={token}", f"export_mastering?expected_book_token={token}",
                "annotated_script/delivery_review", "take_history_policy", f"take_snapshots?{auth}",
                *missing_audio, "m4b_publication", f"abs/deliveries?{auth}", "chunks/repair_preview",
            )

            def read(route):
                if route == "chunks/repair_preview":
                    return client.post("/api/" + route, json=preview)
                return client.get("/api/" + route)

            lock = books.book_operator_locked

            def short_wait(folder, timeout=10):
                return lock(folder, timeout=min(0.05, timeout))

            with patch.multiple(script, DATA_DIR=str(root), SCRIPT_PATH=editor.SCRIPT_PATH,
                                CONFIG_PATH=editor.CONFIG_PATH, process_state=states), \
                    patch.object(books, "book_operator_locked", short_wait), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with books.book_operator_locked(root):
                    for route in routes:
                        with self.subTest(route=route, fault="busy"):
                            self._assert_fault(read(route), root, 409,
                                               books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY)
                for route in routes:
                    with self.subTest(route=route, fault="released"):
                        response = read(route)
                        if route in missing_audio:
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertEqual(missing_audio[route], response.json()["detail"])
                        else:
                            self.assertEqual(200, response.status_code, response.text)
                        self.assertNotIn(str(root), response.text)
                        self.assertIsInstance(response.json(), (list, dict))
                (root / books.JOURNAL).write_text("{broken", encoding="utf-8")
                for route in routes:
                    with self.subTest(route=route, fault="damaged"):
                        response = read(route)
                        if route == "m4b_publication":
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertEqual("Book recovery is required before previewing saved state",
                                             response.json()["detail"])
                            self.assertNotIn(str(root), response.text)
                            self.assertEqual(b"{broken", (root / books.JOURNAL).read_bytes())
                            continue
                        self._assert_fault(response, root, 500,
                                           books.BookTransactionError.DETAIL, "safety.generation.book_recovery_detail")

    def _assert_fault(self, response, root, status, detail, key):
        self.assertEqual(status, response.status_code, response.text)
        self.assertNotIn(str(root), response.text)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(detail, response.json()["detail"])
        self.assertEqual(key, response.json()["message_key"])
