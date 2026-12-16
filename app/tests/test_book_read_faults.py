"""#3345: Script and Editor readers share the book journal's HTTP contract."""
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import editor, script
from tests.test_chunk_lock_journal_safety import editor_http_fixture


class BookReadFaultTests(unittest.TestCase):
    def test_reads_report_busy_and_damaged_books_and_recover_after_release(self):
        rows = [{"id": i, "uid": f"line-{i}", "speaker": "A", "text": text, "status": "pending"}
                for i, text in enumerate(("Synthetic", "sentence."))]
        with editor_http_fixture(rows) as (root, _manager, states, _client):
            app = FastAPI()
            app.include_router(script.router)
            app.include_router(editor.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            token = books.get_book_operation_token(root)
            routes = (
                "generate_script/recovery/detail", "annotated_script", "annotated_script/diff",
                "chunks", "chunks/playback_plan", "chunks/playback_gap?from_id=0&to_id=1",
                "chunks/status", f"chunks/repair_options?expected_book_token={token}",
                f"chunks/quality?expected_book_token={token}", "audio/estimate", "editor/integrity",
                f"export_quality?expected_book_token={token}", f"export_mastering?expected_book_token={token}",
            )

            def short_wait(folder):
                return books.ensure_book_state(folder, timeout=0.05)

            with patch.multiple(script, DATA_DIR=str(root), SCRIPT_PATH=editor.SCRIPT_PATH,
                                CONFIG_PATH=editor.CONFIG_PATH, process_state=states, ensure_book_state=short_wait), \
                    patch.object(editor, "ensure_book_state", short_wait), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with books.book_operator_locked(root):
                    for route in routes:
                        with self.subTest(route=route, fault="busy"):
                            self._assert_fault(client.get("/api/" + route), root, 409,
                                               books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY)
                for route in routes:
                    with self.subTest(route=route, fault="released"):
                        response = client.get("/api/" + route)
                        self.assertEqual(200, response.status_code, response.text)
                        self.assertNotIn(str(root), response.text)
                        self.assertIsInstance(response.json(), (list, dict))
                (root / books.JOURNAL).write_text("{broken", encoding="utf-8")
                for route in routes:
                    with self.subTest(route=route, fault="damaged"):
                        self._assert_fault(client.get("/api/" + route), root, 500,
                                           books.BookTransactionError.DETAIL, "safety.generation.book_recovery_detail")

    def _assert_fault(self, response, root, status, detail, key):
        self.assertEqual(status, response.status_code, response.text)
        self.assertNotIn(str(root), response.text)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(detail, response.json()["detail"])
        self.assertEqual(key, response.json()["message_key"])
