"""Batch prompt errors (#4200) and damaged delivery snapshots (#4201)."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import core
import delivery_review
from json_depth import SCRIPT_MAX_JSON_DEPTH
from routers import ruijerd_script_batch as batch, ruijerd_script_status as status
from tests import hypothesis_profile  # noqa: F401
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_json_depth import _forbid_decode


_BATCH = "/api/generate_script/batch/"
_DELIVERY = "/api/annotated_script/delivery_review"
_CLEAR = "\n\n".join(f'Anna walked. “Wait for me, number {i},” said Ben.' for i in range(12))
_BROKEN = _CLEAR.replace("“", '"', 3).replace("”", "")


class ScriptRouteRefusalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.script = self.root / "annotated_script.json"
        self.config = self.root / "config.json"
        for name, path in (("DATA_DIR", directory), ("UPLOADS_DIR", directory),
                           ("SCRIPTS_DIR", directory), ("CONFIG_PATH", str(self.config)),
                           ("SCRIPT_PATH", str(self.script))):
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, path))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                                         return_value={"context": 32768, "parallel": 1, "known": True}))
        stack.enter_context(patch.object(batch, "check_global_gpu_lock"))
        self.schedule = stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "schedule_claimed_background_task"))
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(batch.router)
        app.include_router(status.router)
        self.client = stack.enter_context(TestClient(app))

    def save_preset(self, field, source=_BROKEN, mode="auto", name="legacy"):
        (self.root / "book.txt").write_text(source, encoding="utf-8")
        preset = {"name": name, "system_prompt": "S", "user_prompt": field + "\n{chunk}"}
        self.config.write_text(json.dumps({
            "generation": {"three_pass_segmentation": mode, "chunk_size": 3000, "max_tokens": 4096},
            "prompts": {"pass1_preset": name, "pass1_prompt_presets": [preset]},
        }), encoding="utf-8")

    def post_batch(self, action):
        return self.client.post(_BATCH + action, json={"tasks": [{"filename": "book.txt"}]})

    @given(index=st.integers(0, 20), name=st.text(alphabet="abcxyz", min_size=1, max_size=8))
    @example(index=0, name="missing")
    @example(index=0, name="abc")
    @example(index=9, name="abc")
    def test_used_invalid_lookups_get_the_same_localized_refusal_before_scheduling(self, index, name):
        # A lookup after an index can fail differently on a short sample and the actual book.
        prefix = "chunk" if index == 0 else f"chunk[{index}]"
        for field in ("{" + prefix + "." + name + "}", "{" + prefix + "[" + name + "]}"):
            self.save_preset(field)
            for action in ("preflight", "start"):
                response = self.post_batch(action)
                self.assertEqual(400, response.status_code, response.text)
                body = response.json()
                self.assertEqual("error.prompts.saved_unescaped_braces", body["message_key"])
                self.assertEqual({"step": "Step 1", "preset": "legacy", "allowed": "{chunk}"},
                                 body["message_values"])
                self.assertIn("Setup", body["detail"])
                self.assertNotIn(field, response.text)
                self.assertNotIn(str(self.root), response.text)
                self.assertNotIn("Traceback", response.text)
        self.schedule.assert_not_called()

    def test_presets_cannot_expose_a_host_path_or_trace_in_localized_values(self):
        cases = (
            ("/srv/books/preset", "/srv/books", "preset"),
            (r"C:\books\preset", r"C:\books", "preset"),
            ("legacy\nTraceback (most recent call last):", "Traceback", "<redacted>"),
        )
        for name, secret, expected in cases:
            self.save_preset("{chunk[abc]}", name=name)
            for action in ("preflight", "start"):
                response = self.post_batch(action)
                self.assertEqual(400, response.status_code)
                self.assertNotIn(str(self.root), response.text)
                self.assertNotIn(secret, response.text)
                self.assertNotIn("Traceback", response.text)
                self.assertEqual(expected, response.json()["message_values"]["preset"])

    def test_sizing_keeps_the_string_contract_and_does_not_relabel_caller_errors(self):
        self.save_preset("{chunk[abc]}")
        settings = batch.get_script_sizing_settings(batch.load_app_config(str(self.config)))
        template = settings["segment_user_prompt_template"]
        self.assertEqual("{chunk[abc]}\n{chunk}", template)
        with self.assertRaises(KeyError):
            template.format()
        with self.assertRaises(TypeError):
            template.format(chunk=None)
        self.assertEqual("ok\n{'abc': 'ok'}", template.format(chunk={"abc": "ok"}))
        with self.assertRaises(TypeError):
            template.format("unused", chunk="text")
        with self.assertRaises(TypeError):
            template.format(chunk="text", extra="unused")
        with self.assertRaises(ValueError) as invalid:
            template.format(chunk="text")
        self.assertIsInstance(invalid.exception.__cause__, TypeError)
        self.assertEqual("Invalid saved Step 1 prompt placeholder.", str(invalid.exception))

    def test_unused_and_valid_prompts_still_start(self):
        for field, source, mode in (("{chunk.missing}", _CLEAR, "auto"),
                                    ("{chunk[abc]}", _CLEAR, "quotes"),
                                    ("{{example}} {chunk[0]} {chunk!s}", _BROKEN, "auto")):
            with self.subTest(field=field):
                self.save_preset(field, source, mode)
                self.assertEqual(200, self.post_batch("preflight").status_code)
                self.assertEqual({"status": "started", "task_count": 1}, self.post_batch("start").json())
                self.schedule.assert_called_once()
                self.schedule.reset_mock()

        self.save_preset("{chunk:>1001}")
        for action in ("preflight", "start"):
            response = self.post_batch(action)
            self.assertEqual(400, response.status_code)
            self.assertEqual("error.prompts.saved_unescaped_braces", response.json()["message_key"])
        self.schedule.assert_not_called()

    def test_an_unrelated_sizing_bug_with_the_same_message_propagates(self):
        for field in ("{chunk.missing}", "{chunk[abc]}", "{unknown}", "{0}"):
            self.save_preset(field, _CLEAR)
            with self.assertRaises((AttributeError, TypeError, KeyError, IndexError)) as caught:
                field.format(chunk="SAMPLE")
            error = caught.exception
            for action in ("preflight", "start"):
                with self.subTest(action=action, field=field), patch_family(
                        SCRIPT_ROUTER_FAMILY, "get_batch_script_sizing", side_effect=error):
                    with self.assertRaises(type(error)) as propagated:
                        self.post_batch(action)
                    self.assertIs(error, propagated.exception)
        self.schedule.assert_not_called()

    def test_batch_file_errors_keep_host_paths_private(self):
        with patch.object(batch, "load_app_config", side_effect=PermissionError(13, "Denied", str(self.config))):
            for action in ("preflight", "start"):
                response = self.post_batch(action)
                self.assertEqual(400, response.status_code)
                self.assertNotIn(str(self.root), response.text)
                self.assertIn("Denied", response.json()["detail"])
        self.schedule.assert_not_called()

    def assert_unreadable(self, raw):
        self.script.write_bytes(raw)
        for response in (self.client.get(_DELIVERY),
                         self.client.post(_DELIVERY + "/retry", json={"snapshot": "0" * 64})):
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("error.book.chunk_snapshot_unreadable", response.json().get("message_key"),
                             response.text)
            self.assertIn("Reload", response.json()["detail"])
            self.assertNotIn(str(self.root), response.text)
            self.assertNotIn("Traceback", response.text)
        self.assertEqual(raw, self.script.read_bytes())
        self.schedule.assert_not_called()

    @given(depth=st.integers(SCRIPT_MAX_JSON_DEPTH + 1, 5000))
    @example(depth=5000)
    @example(depth=SCRIPT_MAX_JSON_DEPTH + 1)
    def test_delivery_review_and_retry_reject_deep_scripts(self, depth):
        field = b"[" * (depth - 2) + b"]" * (depth - 2)
        for raw in (b"[" * depth + b"]" * depth, b'[{"speaker":"A","text":"Hi","extra":' + field + b"}]"):
            with _forbid_decode(raw):
                self.assert_unreadable(raw)

    def test_delivery_review_accepts_the_script_depth_limit(self):
        depth = SCRIPT_MAX_JSON_DEPTH - 2
        self.script.write_bytes(b'[{"speaker":"A","text":"Hi","instruct_unchecked":true,"extra":'
                                + b"[" * depth + b"]" * depth + b"}]")
        review = self.client.get(_DELIVERY)
        self.assertEqual(200, review.status_code, review.text)
        self.assertEqual([{"entry": 1, "speaker": "A", "text": "Hi", "instruct": ""}], review.json()["rows"])
        self.assertTrue(review.json()["retry_available"])
        refusal = ValueError(f"Editor changed in {self.root / 'draft.json'}")
        with patch.object(delivery_review, "get_delivery_retry_chunks", side_effect=refusal):
            review = self.client.get(_DELIVERY)
            self.assertEqual(200, review.status_code)
            self.assertFalse(review.json()["retry_available"])
            self.assertEqual("Editor changed in draft.json", review.json()["retry_refusal"])
            retry = self.client.post(_DELIVERY + "/retry", json={"snapshot": review.json()["snapshot"]})
            self.assertEqual(409, retry.status_code)
            self.assertEqual({"detail": review.json()["retry_refusal"]}, retry.json())
        self.schedule.assert_not_called()

    def test_delivery_review_refuses_corrupt_json_before_response_encoding(self):
        for token in (b'"\\ud800"', b"NaN", b"1e309", b'"\\udfff"', b'"\\xff"'):
            with self.subTest(token=token):
                self.assert_unreadable(b'[{"speaker":"A","text":"Hi","instruct_unchecked":true,"instruct":'
                                       + token + b"}]")

        self.script.write_bytes(b'[{"text":"Missing speaker"}]')
        for response in (self.client.get(_DELIVERY),
                         self.client.post(_DELIVERY + "/retry", json={"snapshot": "0" * 64})):
            self.assertEqual(409, response.status_code)
            self.assertEqual({"detail": "Delivery review requires a valid annotated script."}, response.json())
        self.assert_unreadable(b'["\xff"]')
        with patch_family(SCRIPT_ROUTER_FAMILY, "loads_bounded", side_effect=RecursionError(str(self.root))):
            self.assert_unreadable(b'[{"speaker":"A","text":"Hi"}]')

    def test_delivery_file_errors_keep_host_paths_private(self):
        for response in (self.client.get(_DELIVERY),
                         self.client.post(_DELIVERY + "/retry", json={"snapshot": "0" * 64})):
            self.assertEqual(409, response.status_code)
            self.assertNotIn(str(self.root), response.text)
            self.assertTrue(response.json()["detail"])
            self.assertTrue(response.json()["message_key"])
        self.schedule.assert_not_called()

    def test_delivery_does_not_translate_a_grouping_bug(self):
        self.script.write_bytes(b'[{"speaker":"A","text":"Hi","instruct_unchecked":true}]')
        with patch.object(delivery_review, "get_delivery_retry_chunks", side_effect=RecursionError("bug")):
            with self.assertRaisesRegex(RecursionError, "bug"):
                self.client.get(_DELIVERY)
