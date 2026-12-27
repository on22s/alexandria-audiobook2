"""Regression tests for corrupt script routes (#4081, #4080) and delivery review (#4040).

Zero top-level hypothesis imports so this module runs under bare Python CI.
"""
import copy
from contextlib import ExitStack
import errno
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import delivery_review
from project import ProjectManager, group_into_chunks
from routers import script as script_router
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


def _make_app():
    app = FastAPI()
    app.add_exception_handler(core.AppError, core.handle_app_error)
    app.include_router(script_router.router)
    return app


def _deep_nested_array_json(depth=1500):
    return ("[" * depth + "]" * depth).encode("utf-8")


def _deep_nested_field_entry_json(depth=1500):
    return (
        '[{"speaker": "NARRATOR", "text": "Hello.", "extra": '
        + ("[" * depth)
        + ("]" * depth)
        + "}]"
    ).encode("utf-8")


class AnnotatedScriptCorruptRoutesTests(unittest.TestCase):
    """#4081: GET /api/annotated_script and /diff never return HTTP 500 on corrupt files."""

    def _run_route_case(self, script_bytes, *, state_obj=None, source_text="Hello world."):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            source.write_text(source_text, encoding="utf-8")
            script_path = root / "annotated_script.json"
            if script_bytes is not None:
                script_path.write_bytes(script_bytes)
            state_data = {"input_file_path": str(source)} if state_obj is None else state_obj
            (root / "state.json").write_text(json.dumps(state_data), encoding="utf-8")
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 TestClient(app, raise_server_exceptions=False) as client:
                script_resp = client.get("/api/annotated_script")
                diff_resp = client.get("/api/annotated_script/diff")
            return script_resp, diff_resp, tmp

    def test_corrupt_utf8_json_nan_depth_and_row_shapes_return_consistent_4xx(self):
        cases = (
            ("malformed_json", b"{bad", 409, 409),
            ("empty_file", b"", 409, 409),
            ("invalid_utf8", b"\xff\xfe\x80\x81", 409, 409),
            ("invalid_utf8_raw", b"\x80\x81\x82", 409, 409),
            ("nan_constant", b'[{"speaker": "A", "text": "Hello.", "pause_after": NaN}]', 409, 409),
            ("infinity_constant", b'[{"speaker": "A", "text": "Hello.", "pause_after": Infinity}]', 409, 409),
            ("overflow_pos_float", b'[{"speaker": "A", "text": "Hello.", "pause_after": 1e309}]', 409, 409),
            ("overflow_neg_float", b'[{"speaker": "A", "text": "Hello.", "pause_after": -1e309}]', 409, 409),
            ("lone_high_surrogate_text", b'[{"speaker": "A", "text": "\\ud800"}]', 409, 409),
            ("lone_low_surrogate_speaker", b'[{"speaker": "\\udc00", "text": "Hello."}]', 409, 409),
            ("lone_surrogate_key", b'[{"speaker": "A", "text": "Hello.", "\\udfff": 1}]', 409, 409),
            ("lone_surrogate_nested", b'[{"speaker": "A", "text": "Hello.", "meta": ["\\ud800"]}]', 409, 409),
            ("lone_surrogate_root_str", b'"\\ud800"', 409, 409),
            ("utf16_le_bom", b"\xff\xfe" + '[{"speaker": "A", "text": "Hello."}]'.encode("utf-16-le"), 409, 409),
            ("utf32_le_bom", b"\xff\xfe\x00\x00" + '[{"speaker": "A", "text": "Hello."}]'.encode("utf-32-le"), 409, 409),
            ("depth_65_field_in_entry", _deep_nested_field_entry_json(63), 409, 409),
            ("depth_1500_array", _deep_nested_array_json(1500), 409, 409),
            ("depth_1500_field_in_entry", _deep_nested_field_entry_json(1500), 409, 409),
            ("non_dict_row_int", b"[123]", 409, 409),
            ("non_dict_row_list", b"[[]]", 409, 409),
            ("non_string_text_field", b'[{"speaker": "A", "text": 123}]', 409, 409),
            ("non_list_int", b"5", 409, 400),
            ("non_list_dict", b'{"speaker": "A", "text": "Hello."}', 409, 400),
            ("non_list_null", b"null", 409, 400),
        )
        for label, payload, expected_script_status, expected_diff_status in cases:
            with self.subTest(case=label):
                script_resp, diff_resp, tmp = self._run_route_case(payload)
                self.assertEqual(expected_script_status, script_resp.status_code, script_resp.text)
                self.assertEqual(expected_diff_status, diff_resp.status_code, diff_resp.text)
                self.assertNotIn(tmp, script_resp.text)
                self.assertNotIn(tmp, diff_resp.text)
                if expected_script_status == 409:
                    self.assertEqual("error.book.chunk_snapshot_unreadable", script_resp.json().get("message_key"))
                if expected_diff_status == 409:
                    self.assertEqual("error.book.chunk_snapshot_unreadable", diff_resp.json().get("message_key"))
                elif expected_diff_status == 400:
                    self.assertEqual("Script is not a list of entries", diff_resp.json().get("detail"))
        nested = {}
        for _ in range(63):
            nested = {"a": nested}
        self.assertFalse(script_router._exceeds_json_depth(nested))
        self.assertTrue(script_router._exceeds_json_depth({"a": nested}))
        self.assertFalse(script_router._exceeds_json_depth([{"tags": ["plain"]}], reject_surrogates=True))
        self.assertTrue(script_router._is_valid_annotated_script_entries([{"speaker": "Nia"}]))

    def test_valid_and_missing_script_and_damaged_book_journal_preserve_contracts(self):
        # Missing script stays 404 on both routes.
        script_resp, diff_resp, _ = self._run_route_case(None)
        self.assertEqual(404, script_resp.status_code)
        self.assertEqual(404, diff_resp.status_code)

        # Valid script returns 200 with exact rows and verified diff.
        valid = [{"speaker": "NARRATOR", "text": "Hello world."}]
        script_resp, diff_resp, _ = self._run_route_case(json.dumps(valid).encode("utf-8"))
        self.assertEqual(200, script_resp.status_code, script_resp.text)
        self.assertEqual(valid, script_resp.json())
        self.assertEqual(200, diff_resp.status_code, diff_resp.text)
        self.assertEqual("verified", diff_resp.json()["status"])

        # Valid UTF-16 emoji surrogate pair and underflowing finite float (1e-500 -> 0.0) stay 200.
        emoji_and_underflow = b'[{"speaker": "NARRATOR", "text": "Hello \\ud83d\\ude00 world.", "pause_after": 1e-500}]'
        script_resp, diff_resp, _ = self._run_route_case(emoji_and_underflow, source_text="Hello \U0001f600 world.")
        self.assertEqual(200, script_resp.status_code, script_resp.text)
        self.assertEqual("Hello \U0001f600 world.", script_resp.json()[0]["text"])
        self.assertEqual(0.0, script_resp.json()[0]["pause_after"])
        self.assertEqual(200, diff_resp.status_code, diff_resp.text)

        # Valid depth-64 nested field entry stays 200 (pins exact max depth 64 vs 65 boundary).
        script_resp, diff_resp, _ = self._run_route_case(_deep_nested_field_entry_json(62), source_text="Hello.")
        self.assertEqual(200, script_resp.status_code, script_resp.text)
        self.assertEqual(200, diff_resp.status_code, diff_resp.text)

        # Damaged book transaction journal keeps server-side 500 BookTransactionError contract.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotated_script.json").write_text(json.dumps(valid), encoding="utf-8")
            (root / books.JOURNAL).write_bytes(b"{damaged")
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 TestClient(app, raise_server_exceptions=False) as client:
                for route in ("/api/annotated_script", "/api/annotated_script/diff"):
                    resp = client.get(route)
                    self.assertEqual(500, resp.status_code, resp.text)
                    self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                    self.assertNotIn(tmp, resp.text)

    def test_corrupt_script_as_directory_returns_409_without_path_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_dir = root / "annotated_script.json"
            script_dir.mkdir()
            (root / "state.json").write_text("{}", encoding="utf-8")
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_dir)), \
                 TestClient(app, raise_server_exceptions=False) as client:
                for route in ("/api/annotated_script", "/api/annotated_script/diff"):
                    resp = client.get(route)
                    self.assertEqual(409, resp.status_code, resp.text)
                    self.assertEqual("error.book.chunk_snapshot_unreadable", resp.json().get("message_key"))
                    self.assertNotIn(tmp, resp.text)

    def test_diff_preserves_book_fault_and_maps_integrity_recursion_error(self):
        """Pin M08 (_raise_script_book_fault) and M31 (RecursionError in get_source_integrity)."""
        valid = [{"speaker": "NARRATOR", "text": "Hello world."}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_text(json.dumps(valid), encoding="utf-8")
            (root / "state.json").write_text("{}", encoding="utf-8")
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 TestClient(app, raise_server_exceptions=False) as client:
                with patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                                  side_effect=books.BookTransactionError("injected book fault")):
                    resp = client.get("/api/annotated_script/diff")
                    self.assertEqual(500, resp.status_code, resp.text)
                    self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                with patch_family(SCRIPT_ROUTER_FAMILY, "get_source_integrity",
                                  side_effect=RecursionError("deep integrity")):
                    resp = client.get("/api/annotated_script/diff")
                    self.assertEqual(409, resp.status_code, resp.text)
                    self.assertEqual("error.book.chunk_snapshot_unreadable", resp.json().get("message_key"))

    def test_enospc_reraises_storage_fault_and_state_recursion_error_does_not_500(self):
        """Pin M04 (ENOSPC re-raise) and M05 (RecursionError around safe_load_json(state.json))."""
        valid = [{"speaker": "NARRATOR", "text": "Hello world."}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_text(json.dumps(valid), encoding="utf-8")
            (root / "state.json").write_text("{}", encoding="utf-8")
            app = _make_app()
            real_open = open

            def enospc_on_script(path, *args, **kwargs):
                if os.path.abspath(str(path)) == os.path.abspath(str(script_path)):
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real_open(path, *args, **kwargs)

            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 TestClient(app, raise_server_exceptions=False) as client:
                with patch("builtins.open", side_effect=enospc_on_script):
                    for route in ("/api/annotated_script", "/api/annotated_script/diff"):
                        resp = client.get(route)
                        self.assertEqual(507, resp.status_code, resp.text)
                        self.assertNotIn(tmp, resp.text)
                with patch_family(SCRIPT_ROUTER_FAMILY, "safe_load_json",
                                  side_effect=RecursionError("deep state")):
                    resp = client.get("/api/annotated_script/diff")
                    self.assertLess(resp.status_code, 500, resp.text)
                    self.assertEqual(404, resp.status_code, resp.text)
                    self.assertNotIn(tmp, resp.text)


class ContextualReviewCorruptScriptTests(unittest.TestCase):
    """#4080: POST /api/review_script_contextual handles non-list and deep-nested scripts."""

    def _post_contextual_review(self, script_bytes, *, config_bytes=b"{}"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            script_path.write_bytes(script_bytes)
            config_path = root / "config.json"
            config_path.write_bytes(config_bytes)
            (root / "state.json").write_text("{}", encoding="utf-8")
            state = copy.deepcopy(core.process_state)
            for item in state.values():
                item["running"] = False
            scheduled = []

            def fake_schedule(background_tasks, request, cmd, claim_id):
                scheduled.append(cmd)
                core.release_gpu_task_claim("review", claim_id, pending_only=True)

            app = _make_app()
            with ExitStack() as stack:
                stack.enter_context(patch.object(core, "process_state", state))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state))
                stack.enter_context(patch.object(core, "DATA_DIR", tmp))
                stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
                stack.enter_context(patch.object(core, "_gpu_leases", {}))
                stack.enter_context(patch.object(core, "_task_claims", {}))
                stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(config_path)))
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_schedule_review_start", side_effect=fake_schedule))
                client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
                resp = client.post("/api/review_script_contextual", json={"window_size": 4, "dedupe_speakers": False})
            return resp, scheduled

    def test_non_list_and_corrupt_and_deep_nested_scripts_return_200_with_zero_counts(self):
        cases = (
            ("int_scalar", b"5"),
            ("bool_scalar", b"true"),
            ("null_scalar", b"null"),
            ("dict_object", b'{"a": 1, "b": 2}'),
            ("string_scalar", b'"hello"'),
            ("malformed_json", b"{bad"),
            ("invalid_utf8", b"\xff\xfe\x80\x81"),
            ("depth_65_field_in_entry", _deep_nested_field_entry_json(63)),
            ("depth_1500_array", _deep_nested_array_json(1500)),
            ("depth_1500_field_in_entry", _deep_nested_field_entry_json(1500)),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                resp, scheduled = self._post_contextual_review(payload)
                self.assertEqual(200, resp.status_code, resp.text)
                body = resp.json()
                self.assertEqual("started", body["status"])
                self.assertEqual(0, body["total_entries"])
                self.assertEqual(0, body["estimated_calls"])
                self.assertEqual(1, len(scheduled))

    def test_valid_list_still_reports_exact_counts(self):
        entries = [{"speaker": "ALICE", "text": f"Line {i}."} for i in range(6)]
        resp, scheduled = self._post_contextual_review(json.dumps(entries).encode("utf-8"))
        self.assertEqual(200, resp.status_code, resp.text)
        body = resp.json()
        self.assertEqual(6, body["total_entries"])
        self.assertEqual(1, body["estimated_calls"])
        self.assertEqual(1, len(scheduled))

    def test_config_recursion_error_falls_back_to_default_review_batching(self):
        """Pin M32: RecursionError from config loading falls back cleanly to default batching."""
        entries = [{"speaker": "ALICE", "text": f"Line {i}."} for i in range(6)]
        with patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", side_effect=RecursionError("deep config")):
            resp, scheduled = self._post_contextual_review(json.dumps(entries).encode("utf-8"))
        self.assertEqual(200, resp.status_code, resp.text)
        body = resp.json()
        self.assertEqual(6, body["total_entries"])
        self.assertEqual(25, body["batch_size"])
        self.assertEqual(1, body["estimated_calls"])
        self.assertEqual(1, len(scheduled))


class DeliveryReviewZeroCountFastPathTests(unittest.TestCase):
    """#4040: skip get_delivery_retry_chunks when info['count'] == 0."""

    def test_zero_review_entries_skips_chunk_grouping_and_returns_exact_payload(self):
        rows = [
            {"speaker": "NARRATOR", "text": "The wind blew gently.", "instruct": "Calm."},
            {"speaker": "ALICE", "text": "We should leave soon.", "instruct": "Steady."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotated_script.json").write_text(json.dumps(rows), encoding="utf-8")
            chunks = [dict(group, id=idx, uid=f"u-{idx}", status="pending", audio_path=None)
                      for idx, group in enumerate(group_into_chunks(rows))]
            ProjectManager(tmp).save_chunks(chunks)
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch.object(
                     delivery_review, "get_delivery_retry_chunks",
                     side_effect=AssertionError("get_delivery_retry_chunks must not run when count == 0"),
                 ) as spy, \
                 TestClient(app) as client:
                resp = client.get("/api/annotated_script/delivery_review")
            self.assertEqual(200, resp.status_code, resp.text)
            spy.assert_not_called()
            body = resp.json()
            self.assertEqual(
                {"count", "entries", "snapshot", "retry_available", "retry_refusal", "rows"},
                set(body),
            )
            self.assertEqual(0, body["count"])
            self.assertEqual([], body["entries"])
            self.assertEqual([], body["rows"])
            self.assertRegex(body["snapshot"], r"^[0-9a-f]{64}$")
            self.assertIs(False, body["retry_available"])
            self.assertIsNone(body["retry_refusal"])

    def test_nonzero_review_entries_still_runs_retry_check_and_reports_availability_or_refusal(self):
        rows = [
            {"speaker": "NARRATOR", "text": "The room was dark.", "instruct": "Neutral.", "instruct_unchecked": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotated_script.json").write_text(json.dumps(rows), encoding="utf-8")
            chunks = [dict(group, id=idx, uid=f"u-{idx}", status="pending", audio_path=None)
                      for idx, group in enumerate(group_into_chunks(rows))]
            ProjectManager(tmp).save_chunks(chunks)
            app = _make_app()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch.object(
                     delivery_review, "get_delivery_retry_chunks",
                     wraps=delivery_review.get_delivery_retry_chunks,
                 ) as spy, \
                 TestClient(app) as client:
                resp = client.get("/api/annotated_script/delivery_review")
                self.assertEqual(200, resp.status_code, resp.text)
                self.assertEqual(1, spy.call_count)
                body = resp.json()
                self.assertEqual(1, body["count"])
                self.assertEqual([1], body["entries"])
                self.assertIs(True, body["retry_available"])
                self.assertIsNone(body["retry_refusal"])
                self.assertEqual(1, len(body["rows"]))

                # Edited chunk triggers refusal when count > 0.
                edited = [dict(chunks[0], text="Edited in editor.")]
                ProjectManager(tmp).save_chunks(edited)
                refused = client.get("/api/annotated_script/delivery_review")
                self.assertEqual(200, refused.status_code, refused.text)
                refused_body = refused.json()
                self.assertEqual(1, refused_body["count"])
                self.assertIs(False, refused_body["retry_available"])
                self.assertIsInstance(refused_body["retry_refusal"], str)
                self.assertTrue(refused_body["retry_refusal"])


if __name__ == "__main__":
    unittest.main()
