"""Regression tests for AppError 400->409 translation metadata preservation (#4120)."""

import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core
from routers import lora, sound_design
import pursena_lora_catalog
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family


def _make_app():
    api = FastAPI()
    api.add_exception_handler(core.AppError, core.handle_app_error)
    api.include_router(lora.router)
    api.include_router(sound_design.router)
    return api


class AppError409PreservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.datasets_dir = self.root / "lora_datasets"
        self.datasets_dir.mkdir()
        (self.datasets_dir / "ds_one").mkdir()
        self.app = _make_app()
        states = copy.deepcopy(core.process_state)
        for entry in states.values():
            entry["running"] = False
            entry["cancel"] = False
        self.states = states

    def test_lora_delete_dataset_preserves_apperror_when_same_task_or_other_gpu_task_runs(self):
        cases = (
            (
                "same_task_running",
                "lora_training",
                "error.task.already_running",
                {"task": "Lora training"},
                "Lora training is already running.",
            ),
            (
                "cross_task_gpu_busy",
                "audio",
                "error.task.gpu_busy",
                {"task": "lora training", "running": "audio"},
                "Cannot start lora training: audio is currently running.",
            ),
        )
        for label, busy_task, expected_key, expected_values, expected_detail_prefix in cases:
            with self.subTest(case=label):
                states = copy.deepcopy(self.states)
                states[busy_task]["running"] = True
                with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(self.datasets_dir)), \
                        patch.object(core, "DATA_DIR", str(self.root)), \
                        patch.object(core, "process_state", states), \
                        patch.object(lora, "process_state", states), \
                        patch.object(core, "_task_claims", {}), \
                        patch.object(core, "_gpu_leases", {}), \
                        patch.object(core, "llm_is_on_this_gpu", return_value=True), \
                        TestClient(self.app) as client:
                    response = client.delete("/api/lora/datasets/ds_one")
                self.assertEqual(409, response.status_code, response.text)
                body = response.json()
                self.assertEqual(expected_key, body.get("message_key"), body)
                self.assertEqual(expected_values, body.get("message_values"), body)
                self.assertTrue(body["detail"].startswith(expected_detail_prefix), body)
                self.assertTrue((self.datasets_dir / "ds_one").is_dir())

    def test_lora_delete_dataset_preserves_data_headers_and_handles_plain_httpexception(self):
        source_error = core.AppError(
            400,
            "Busy with metadata.",
            key="error.task.gpu_busy",
            values={"task": "lora training", "running": "audio"},
            headers={"X-Test-Busy": "yes"},
            data={"blocking": ["audio"], "nested": {"count": 2}},
        )
        with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(self.datasets_dir)), \
                patch_family((lora, pursena_lora_serving), "claim_gpu_task", side_effect=source_error), \
                TestClient(self.app) as client:
            response = client.delete("/api/lora/datasets/ds_one")
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual("yes", response.headers.get("x-test-busy"))
        self.assertEqual(
            {
                "detail": "Busy with metadata.",
                "message_key": "error.task.gpu_busy",
                "message_values": {"task": "lora training", "running": "audio"},
                "data": {"blocking": ["audio"], "nested": {"count": 2}},
            },
            response.json(),
        )
        # Source AppError was not mutated in place.
        self.assertEqual(400, source_error.status_code)

        # Plain HTTPException(400) keeps plain 409 behavior without message_key.
        plain_error = HTTPException(status_code=400, detail="Plain busy detail.")
        with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(self.datasets_dir)), \
                patch_family((lora, pursena_lora_serving), "claim_gpu_task", side_effect=plain_error), \
                TestClient(self.app) as client:
            plain_resp = client.delete("/api/lora/datasets/ds_one")
        self.assertEqual(409, plain_resp.status_code, plain_resp.text)
        self.assertEqual({"detail": "Plain busy detail."}, plain_resp.json())

        # Existing 409 AppError passes through untouched.
        admission_error = core.AppError(
            409,
            "Admission busy.",
            key="error.task.admission_busy",
        )
        with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(self.datasets_dir)), \
                patch_family((lora, pursena_lora_serving), "claim_gpu_task", side_effect=admission_error), \
                TestClient(self.app) as client:
            adm_resp = client.delete("/api/lora/datasets/ds_one")
        self.assertEqual(409, adm_resp.status_code, adm_resp.text)
        self.assertEqual("error.task.admission_busy", adm_resp.json().get("message_key"))

    def test_dispatch_sound_candidate_preserves_apperror_on_busy_conflicts(self):
        class DummyRequest:
            async def is_disconnected(self):
                return False

        # Live check_global_gpu_lock AppError when audio is already running.
        states = copy.deepcopy(self.states)
        states["audio"]["running"] = True
        with patch.object(core, "DATA_DIR", str(self.root)), \
                patch.object(core, "process_state", states), \
                patch.object(core, "_task_claims", {}), \
                patch.object(core, "_gpu_leases", {}):
            with self.assertRaises(core.AppError) as raised:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        lambda _cancel: {"ok": True},
                        busy_conflicts=True,
                    )
                )
        err = raised.exception
        self.assertEqual(409, err.status_code)
        self.assertEqual("error.task.already_running", err.message_key)
        self.assertEqual({"task": "Audio"}, err.message_values)
        self.assertEqual("Audio is already running.", err.detail)

        # AppError carrying data + headers also preserves every field.
        source_error = core.AppError(
            400,
            "Audio is already running.",
            key="error.task.already_running",
            values={"task": "Audio"},
            headers={"X-Sound-Busy": "1"},
            data={"owner": "audio", "details": {"step": 3}},
        )

        async def raise_source(*_args, **_kwargs):
            raise source_error

        with patch.object(sound_design, "run_claimed_task_worker", side_effect=raise_source):
            with self.assertRaises(core.AppError) as raised_rich:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        lambda _cancel: {"ok": True},
                        busy_conflicts=True,
                    )
                )
        rich = raised_rich.exception
        self.assertEqual(409, rich.status_code)
        self.assertEqual("error.task.already_running", rich.message_key)
        self.assertEqual({"task": "Audio"}, rich.message_values)
        self.assertEqual({"owner": "audio", "details": {"step": 3}}, rich.data)
        self.assertEqual({"X-Sound-Busy": "1"}, rich.headers)
        self.assertEqual(400, source_error.status_code)

        # Plain HTTPException(400) keeps fallback 409 detail.
        async def raise_plain(*_args, **_kwargs):
            raise HTTPException(status_code=400, detail="plain 400")

        with patch.object(sound_design, "run_claimed_task_worker", side_effect=raise_plain):
            with self.assertRaises(HTTPException) as raised_plain:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        lambda _cancel: {"ok": True},
                        busy_conflicts=True,
                    )
                )
        self.assertNotIsInstance(raised_plain.exception, core.AppError)
        self.assertEqual(409, raised_plain.exception.status_code)
        self.assertEqual(
            "Sound operation is busy; refresh before retrying.",
            raised_plain.exception.detail,
        )

        # Once the worker has started, an inner 400 AppError is NOT rewritten to 409.
        async def start_then_raise(_task, fn, _cancel_check, **_kwargs):
            return fn(lambda: False)

        def inner_400(_cancel):
            raise core.AppError(400, "Inner 400.", key="error.task.already_running", values={"task": "Inner"})

        with patch.object(sound_design, "run_claimed_task_worker", side_effect=start_then_raise):
            with self.assertRaises(core.AppError) as raised_inner:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        inner_400,
                        busy_conflicts=True,
                    )
                )
        self.assertEqual(400, raised_inner.exception.status_code)
        self.assertEqual("error.task.already_running", raised_inner.exception.message_key)

        # With busy_conflicts=False, pre-start 400 AppError keeps 400.
        with patch.object(sound_design, "run_claimed_task_worker", side_effect=raise_source):
            with self.assertRaises(core.AppError) as raised_non_conflict:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        lambda _cancel: {"ok": True},
                        busy_conflicts=False,
                    )
                )
        self.assertEqual(400, raised_non_conflict.exception.status_code)

    def test_sound_design_http_routes_return_localized_409_when_audio_is_busy(self):
        states = copy.deepcopy(self.states)
        states["audio"]["running"] = True
        with patch.object(core, "DATA_DIR", str(self.root)), \
                patch.object(sound_design, "DATA_DIR", str(self.root)), \
                patch.object(core, "process_state", states), \
                patch.object(core, "_task_claims", {}), \
                patch.object(core, "_gpu_leases", {}), \
                patch.object(sound_design, "parse_sound_design_cue_request", return_value={}), \
                patch.object(sound_design, "parse_sound_rendition_request", return_value={}), \
                TestClient(self.app) as client:
            for path in (
                "/api/sound_design/cues/revise",
                "/api/sound_design/cues/select",
                "/api/sound_design/renditions/record",
                "/api/sound_design/renditions/consume",
            ):
                with self.subTest(path=path):
                    response = client.post(path, content=json.dumps({}).encode("utf-8"))
                    self.assertEqual(409, response.status_code, response.text)
                    body = response.json()
                    self.assertEqual("error.task.already_running", body.get("message_key"), body)
                    self.assertEqual({"task": "Audio"}, body.get("message_values"), body)
                    self.assertEqual("Audio is already running.", body.get("detail"), body)

    def test_get_app_error_with_status_deep_copies_values_data_and_handles_mapping_headers(self):
        # Kills P30 (shallow data) and P31 (shallow message_values), and tests Mapping/non-Mapping headers.
        source = core.AppError(
            400,
            "Busy.",
            key="error.task.gpu_busy",
            values={"task": "lora training", "nested_vals": ["audio"]},
            headers=MappingProxyType({"X-Proxy-Header": "ok"}),
            data={"blocking": ["audio"], "nested": {"count": 2}},
        )
        rewritten = core.get_app_error_with_status(source, 409)
        self.assertEqual(409, rewritten.status_code)
        self.assertEqual(400, source.status_code)
        self.assertEqual({"X-Proxy-Header": "ok"}, rewritten.headers)

        # Mutate nested structures in rewritten; source must remain untouched.
        rewritten.data["blocking"].append("mutated")
        rewritten.data["nested"]["count"] = 999
        rewritten.message_values["task"] = "mutated"
        rewritten.message_values["nested_vals"].append("mutated")
        rewritten.headers["X-Proxy-Header"] = "mutated"

        self.assertEqual({"blocking": ["audio"], "nested": {"count": 2}}, source.data)
        self.assertEqual({"task": "lora training", "nested_vals": ["audio"]}, source.message_values)
        self.assertEqual("ok", source.headers["X-Proxy-Header"])

        # Non-Mapping headers mutated onto an AppError do not crash status rewriting.
        for bad_headers in ("bad", 123, ["a", "b"]):
            with self.subTest(bad_headers=bad_headers):
                malformed = core.AppError(400, "Busy.", key="error.task.already_running")
                malformed.headers = bad_headers
                safe_copy = core.get_app_error_with_status(malformed, 409)
                self.assertEqual(409, safe_copy.status_code)
                self.assertIsNone(safe_copy.headers)

        # Structured mutable detail is also deep-copied so mutations do not leak back.
        structured = core.AppError(400, {"message": "Busy", "items": [1]}, key="error.task.already_running")
        structured_copy = core.get_app_error_with_status(structured, 409)
        structured_copy.detail["items"].append(2)
        self.assertEqual({"message": "Busy", "items": [1]}, structured.detail)


if __name__ == "__main__":
    unittest.main()
