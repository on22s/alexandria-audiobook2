"""External-mode Voice Designer previews: design call, saved audio, errors."""
import copy
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
import wave

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
import soundfile as sf

import core
from external_tts_client import ExternalTTSClient, run_client_worker
from routers import voice_design
from tts import UnsupportedVoiceBackendError


def _tone(path, rate=48000, frames=480, channels=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        samples = []
        for index in range(frames):
            value = int(12000 * math.sin(2 * math.pi * 440 * index / rate))
            samples.extend([value] * channels)
        handle.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    return path


def make_report(design_status="supported", design_preview=True):
    feature = {"design_preview": design_preview and design_status == "supported",
               "per_line_instruct": True, "speaker_name": True}
    design = {"status": design_status,
              "endpoint": "/generate_voice_design" if design_status == "supported" else None,
              "adapter": "external-tts-capabilities-v1",
              "parameters": ["description", "sample_text"] if design_status == "supported" else [],
              "missing": [] if design_status == "supported" else ["description", "sample_text"],
              "optional_parameters": [],
              "features": feature,
              "error": None if design_status == "supported" else "External TTS endpoint is not available for this operation."}
    return {"fingerprint": "fixture-schema",
            "operations": {
                "custom": {"status": "supported", "endpoint": "/generate_custom_voice", "adapter": "external-tts-capabilities-v1",
                           "parameters": ["text"], "missing": [], "optional_parameters": [], "features": dict(feature), "error": None},
                "clone": {"status": "supported", "endpoint": "/generate_voice_clone", "adapter": "external-tts-capabilities-v1",
                          "parameters": ["ref_audio"], "missing": [], "optional_parameters": [], "features": dict(feature), "error": None},
                "design": design},
            "unsupported_operations": ["ensemble"] if design_status == "supported" else ["design", "ensemble"]}


class FakePrediction:
    def __init__(self, path):
        self.path = path
        self.closed = False

    def __getitem__(self, index):
        if index == 0:
            return self.path
        raise IndexError(index)

    def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, report, audio_path, *, capability_error=None, predict_error=None):
        self.report = report
        self.audio_path = audio_path
        self.capability_error = capability_error
        self.predict_error = predict_error
        self.capabilities_calls = 0
        self.design_calls = []
        self.predictions = []

    def get_capabilities(self):
        self.capabilities_calls += 1
        if self.capability_error is not None:
            raise self.capability_error
        return self.report

    def get_design_capability(self):
        # The real worker reads the design row from the schema alone.
        self.capabilities_calls += 1
        if self.capability_error is not None:
            raise self.capability_error
        return self.report["operations"]["design"]

    def predict_design(self, **kwargs):
        self.design_calls.append(kwargs)
        if self.predict_error is not None:
            raise self.predict_error
        prediction = FakePrediction(self.audio_path)
        self.predictions.append(prediction)
        # The real worker resolves the language; this fake records the explicit choice or the hint.
        return prediction, kwargs.get("language") or kwargs.get("language_hint")


class FakeExternalEngine:
    mode = "external"
    _language = "English"

    def __init__(self, client):
        self.client = client
        self.lock = threading.Lock()
        self.local_calls = []

    def _external_endpoint(self):
        return self.client, self.lock

    def generate_voice_design(self, **kwargs):
        self.local_calls.append(kwargs)
        raise UnsupportedVoiceBackendError(
            "design voices require local TTS mode; external TTS supports custom and clone voices.")


class _StopWorker(BaseException):
    pass


class WorkerSdk:
    def __init__(self, metadata=None, error=None, audio_path=None):
        self.metadata = metadata
        self.error = error
        self.audio_path = audio_path
        self.inspections = 0
        self.predictions = 0
        self.calls = []

    def view_api(self, **kwargs):
        assert kwargs == {"return_format": "dict", "print_info": False}
        self.inspections += 1
        if self.error is not None:
            raise self.error
        return copy.deepcopy(self.metadata)

    def predict(self, *args, **kwargs):
        self.predictions += 1
        self.calls.append((args, kwargs))
        if self.audio_path is None:
            raise AssertionError("prediction must not run during a schema outage")
        return str(self.audio_path)


def _worker_schema(entries, custom_entries=None, clone_entries=None):
    named = {"/generate_voice_design": {"parameters": entries}}
    if custom_entries is not None:
        named["/generate_custom_voice"] = {"parameters": custom_entries}
    if clone_entries is not None:
        named["/generate_voice_clone"] = {"parameters": clone_entries}
    return {"named_endpoints": named, "unnamed_endpoints": {}}


def _worker_parameter(name, kind="str", default=None, use_default=False, enum=None):
    entry = {"parameter_name": name, "python_type": {"type": kind}, "parameter_has_default": use_default}
    if use_default:
        entry["parameter_default"] = default
    if enum is not None:
        entry["type"] = {"enum": enum}
    return entry


def _gradio_design_endpoint(extra_component, handler):
    """Design parameters exactly as Gradio's own Blocks.get_api_info() reports them (no server), and the inputs."""
    import gradio as gr
    # Gradio sets HF_HUB_DISABLE_TELEMETRY='True' when analytics_enabled=False;
    # keep that mutation local so later forkserver tests see the worker env.
    with patch.dict(os.environ), gr.Blocks(analytics_enabled=False) as demo:
        inputs = [gr.Textbox(), gr.Textbox(), extra_component()]
        gr.Button("Preview").click(handler, inputs, gr.File(), api_name="generate_voice_design")
    return demo.get_api_info()["named_endpoints"]["/generate_voice_design"]["parameters"], inputs


def _gradio_design_parameters(extra_component, handler):
    return _gradio_design_endpoint(extra_component, handler)[0]


_NO_LANGUAGE = object()


class GradioWorkerSdk(WorkerSdk):
    """Assemble each call as the installed Gradio SDK does, then run the handler on the preprocessed inputs."""
    def __init__(self, entries, inputs, handler, audio_path):
        super().__init__(metadata=_worker_schema(entries), audio_path=audio_path)
        self.entries = entries
        self.inputs = inputs
        self.handler = handler
        self.received = []

    def predict(self, *args, **kwargs):
        from gradio_client.utils import construct_args
        super().predict(*args, **kwargs)
        assembled = construct_args(self.entries, args, {k: v for k, v in kwargs.items() if k != "api_name"})
        values = [component.preprocess(value) for component, value in zip(self.inputs, assembled, strict=True)]
        self.received.append(values)
        self.handler(*values)
        return str(self.audio_path)


class RealWorkerClient(ExternalTTSClient):
    """Drive the real external TTS worker in-process with a fake SDK."""
    def __init__(self, sdk, root):
        super().__init__("http://fixture.invalid", timeout=5)
        self.sdk = sdk
        self.root = Path(root)

    def _dispatch(self, operation, args, kwargs, retire_worker):
        request_id = uuid.uuid4().hex
        directory = self.root / ("worker-" + request_id)
        workspace = directory / ("request-" + request_id)
        workspace.mkdir(parents=True)
        request = {"version": 1, "id": request_id, "url": self.url,
                   "operation": operation, "args": args, "kwargs": kwargs}
        (directory / "request.json").write_text(json.dumps(request))

        def finish(document, path, **options):
            Path(path).write_text(json.dumps(document))
            raise _StopWorker()

        fake_sdk = SimpleNamespace(Client=lambda url: self.sdk, handle_file=lambda path: path)
        with patch.dict(sys.modules, {"gradio_client": fake_sdk}), \
                patch("external_tts_client.atomic_json_write", finish):
            try:
                run_client_worker(directory)
            except _StopWorker:
                pass
        response = json.loads((workspace / "response.json").read_text())
        if "error" in response:
            raise RuntimeError(response["error"])
        return response, workspace


# A fake Gradio SDK for the real owned worker subprocess: it serves the
# schema in metadata.json, records each prediction and returns source.wav.
_SUBPROCESS_SDK = """
import json
from pathlib import Path
FIXTURE = Path(__file__).parent
class Client:
    def __init__(self, url):
        self.url = url
    def view_api(self, **kwargs):
        return json.loads((FIXTURE / "metadata.json").read_text(encoding="utf-8"))
    def predict(self, *args, **kwargs):
        with (FIXTURE / "predictions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"api_name": kwargs.get("api_name"), "language": kwargs.get("language")}) + "\\n")
        return str(FIXTURE / "source.wav")
"""


def _transport_parameter(name, kind="str", **extra):
    return {"parameter_name": name, "python_type": {"type": kind}, "parameter_has_default": False, **extra}


def _transport_optional(name, value, kind="str", **extra):
    return _transport_parameter(name, kind, parameter_has_default=True, parameter_default=value, **extra)


def _transport_schema(suffix_length, language_entry=None):
    """A custom endpoint with 24 long unknown required fields, a legacy clone and a usable design endpoint."""
    custom = [_transport_parameter(name) for name in ("text", "language", "speaker", "instruct", "model_size")]
    custom.append(_transport_parameter("seed", "float"))
    custom.extend(_transport_parameter("required_option_%d_" % index + "x" * suffix_length) for index in range(24))
    kinds = {"ref_audio": "FileData", "use_xvector_only": "bool", "seed": "float", "max_chunk_chars": "float", "chunk_gap": "float"}
    clone = [_transport_parameter(name, kinds.get(name, "str")) for name in (
        "ref_audio", "ref_text", "text", "language", "use_xvector_only", "model_size", "max_chunk_chars", "chunk_gap", "seed")]
    design = [_transport_parameter("description"), _transport_parameter("sample_text"),
              language_entry or _transport_optional("language", "Auto")]
    return {"named_endpoints": {"/generate_custom_voice": {"parameters": custom},
                                "/generate_voice_clone": {"parameters": clone},
                                "/voice_design": {"parameters": design}}}


class ExternalDesignPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.designed_dir = self.root / "designed_voices"
        self.previews = self.designed_dir / "previews"
        self.manifest = self.designed_dir / "manifest.json"
        self.state = copy.deepcopy(core.process_state)
        for row in self.state.values():
            row["running"] = False
        for name, value in (("process_state", self.state), ("_task_claims", {}),
                            ("_gpu_leases", {}), ("DATA_DIR", str(self.root)),
                            ("acquire_gpu_lock", lambda *a, **k: None),
                            ("check_global_gpu_lock", lambda *a, **k: None),
                            ("llm_is_on_this_gpu", lambda *a, **k: True),
                            ("DESIGNED_VOICES_DIR", str(self.designed_dir))):
            ctx = patch.object(core, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        for name, value in (("DESIGNED_VOICES_DIR", str(self.designed_dir)),
                            ("DESIGNED_VOICES_MANIFEST", str(self.manifest))):
            ctx = patch.object(voice_design, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.audio_source = _tone(self.root / "provider-response.wav", rate=48000, frames=960)

    def tearDown(self):
        for name, owner in list(core._task_claims.items()):
            core.release_gpu_task_claim(name, owner["id"])

    def _app(self, engine):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(voice_design.router)
        ctx = patch.object(voice_design.project_manager, "get_engine", return_value=engine)
        ctx.start()
        self.addCleanup(ctx.stop)
        return app

    def _post(self, engine, path, payload):
        with TestClient(self._app(engine), raise_server_exceptions=False) as client:
            return client.post(path, json=payload)

    def _payload(self, **overrides):
        payload = {"description": "Synthetic warm narrator", "sample_text": "Synthetic sample line."}
        payload.update(overrides)
        return payload

    def test_supported_design_preview_writes_resampled_wav_receipt_and_saves(self):
        client = FakeClient(make_report(), str(self.audio_source))
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload(seed=733))
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual("ok", body["status"])
        self.assertEqual("English", body["language"])
        audio_url = body["audio_url"]
        self.assertRegex(audio_url, r"^/designed_voices/previews/preview_[0-9a-f]+\.wav$")
        filename = audio_url.rsplit("/", 1)[-1]
        preview_path = self.previews / filename
        self.assertTrue(preview_path.is_file())
        with wave.open(str(preview_path), "rb") as clip:
            self.assertEqual(24000, clip.getframerate())
            self.assertEqual(480, clip.getnframes())
        self.assertEqual([], engine.local_calls)
        self.assertEqual(1, client.capabilities_calls)
        self.assertEqual(1, len(client.design_calls))
        call = client.design_calls[0]
        self.assertEqual("Synthetic warm narrator", call["description"])
        self.assertEqual("Synthetic sample line.", call["sample_text"])
        # No explicit language: the saved engine language goes to the worker as a hint only.
        self.assertEqual((None, "English"), (call["language"], call["language_hint"]))
        self.assertEqual(733, call["seed"])
        # The Designer supplies no instruction; unset fields are not sent.
        self.assertIsNone(call["instruct"])
        self.assertTrue(client.predictions[0].closed)
        receipt_path = self.root / "design_preview_receipts" / (filename + ".json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual({"version", "seed", "language", "description", "sample_text", "sha256"}, set(receipt))
        self.assertEqual(1, receipt["version"])
        self.assertEqual(733, receipt["seed"])
        self.assertEqual("English", receipt["language"])
        self.assertEqual("Synthetic warm narrator", receipt["description"])
        self.assertEqual("Synthetic sample line.", receipt["sample_text"])
        self.assertEqual(hashlib.sha256(preview_path.read_bytes()).hexdigest(), receipt["sha256"])

        saved = self._post(engine, "/api/voice_design/save", {
            "name": "Synthetic Design", "description": "Synthetic warm narrator",
            "sample_text": "Synthetic sample line.", "preview_file": filename, "seed": 733})
        self.assertEqual(200, saved.status_code, saved.text)
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(1, len(manifest))
        self.assertEqual(733, manifest[0]["seed"])
        self.assertEqual("English", manifest[0]["language"])
        saved_audio = self.designed_dir / manifest[0]["filename"]
        self.assertEqual(preview_path.read_bytes(), saved_audio.read_bytes())

    def test_v1_server_keeps_local_mode_refusal_without_fallback(self):
        client = FakeClient(make_report(design_status="unsupported", design_preview=False), str(self.audio_source))
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(400, response.status_code, response.text)
        self.assertIn("design voices require local TTS mode", response.json()["detail"])
        self.assertEqual(1, len(engine.local_calls))
        self.assertEqual([], client.design_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))

    def test_design_without_preview_feature_keeps_local_mode_refusal(self):
        client = FakeClient(make_report(design_status="supported", design_preview=False), str(self.audio_source))
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(400, response.status_code, response.text)
        self.assertIn("design voices require local TTS mode", response.json()["detail"])
        self.assertEqual([], client.design_calls)

    def test_design_preview_provider_failure_is_clear_and_not_retried_or_published(self):
        client = FakeClient(make_report(), str(self.audio_source), predict_error=RuntimeError("provider fixture failed"))
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])
        self.assertIn("External voice design preview failed", response.json()["detail"])
        self.assertEqual(1, len(client.design_calls))
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))

    def test_design_preview_capability_failure_is_not_retried_or_published(self):
        client = FakeClient(make_report(), str(self.audio_source), capability_error=TimeoutError("fixture timeout"))
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual(1, client.capabilities_calls)
        self.assertEqual([], client.design_calls)
        self.assertEqual([], engine.local_calls)

    def test_design_preview_unusable_audio_is_refused_without_publication(self):
        bad = self.root / "not-audio.wav"
        bad.write_bytes(b"not a wave file")
        for path in (bad, self.root / "missing.wav"):
            with self.subTest(path=path.name):
                client = FakeClient(make_report(), str(path))
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(502, response.status_code, response.text)
                self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])
                self.assertEqual(1, len(client.design_calls))
                self.assertTrue(client.predictions[0].closed)
                self.assertEqual([], engine.local_calls)
                self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))


    def test_nonfinite_provider_audio_is_refused_without_publication(self):
        all_nan = self.root / "all-nan.wav"
        sf.write(all_nan, np.full(480, np.nan, dtype=np.float32), 24000, subtype="FLOAT")
        mixed = self.root / "mixed-nonfinite.wav"
        partial = np.linspace(-0.1, 0.1, 480, dtype=np.float32)
        partial[10] = np.nan
        partial[100] = np.inf
        sf.write(mixed, np.column_stack([partial, partial]), 24000, subtype="FLOAT")
        for path in (all_nan, mixed):
            with self.subTest(name=path.name):
                client = FakeClient(make_report(), str(path))
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(502, response.status_code, response.text)
                self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])
                self.assertNotIn(str(self.root), response.json()["detail"])
                self.assertEqual(1, len(client.design_calls))
                self.assertTrue(client.predictions[0].closed)
                self.assertEqual([], engine.local_calls)
                self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
                receipts = self.root / "design_preview_receipts"
                self.assertFalse(receipts.exists() and any(receipts.iterdir()))

    def test_schema_outage_through_real_worker_returns_keyed_provider_error(self):
        cases = (
            ("view-error", WorkerSdk(error=RuntimeError("synthetic schema failure with path " + str(self.root)))),
            ("malformed-report", WorkerSdk(metadata={"broken": True})),
        )
        for name, sdk in cases:
            with self.subTest(name=name):
                client = RealWorkerClient(sdk, self.root / ("transport-" + name))
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(502, response.status_code, response.text)
                self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])
                self.assertNotIn(str(self.root), response.json()["detail"])
                self.assertNotIn("synthetic schema failure", response.text)
                self.assertEqual(1, sdk.inspections)
                self.assertEqual(0, sdk.predictions)
                self.assertEqual([], engine.local_calls)
                self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
                receipts = self.root / "design_preview_receipts"
                self.assertFalse(receipts.exists() and any(receipts.iterdir()))

    def test_legacy_report_without_design_operation_keeps_local_mode_refusal(self):
        legacy_metadata = {"named_endpoints": {
            "/generate_custom_voice": {"parameters": [
                {"parameter_name": name, "python_type": {"type": kind}}
                for name, kind in (("text", "str"), ("language", "str"), ("speaker", "str"),
                                   ("instruct", "str"), ("model_size", "str"), ("seed", "int"))]},
            "/generate_voice_clone": {"parameters": [
                {"parameter_name": name, "python_type": {"type": kind}}
                for name, kind in (("ref_audio", "file"), ("ref_text", "str"), ("text", "str"),
                                   ("language", "str"), ("use_xvector_only", "bool"),
                                   ("model_size", "str"), ("max_chunk_chars", "int"),
                                   ("chunk_gap", "int"), ("seed", "int"))]},
        }}
        sdk = WorkerSdk(metadata=legacy_metadata)
        client = RealWorkerClient(sdk, self.root / "transport-legacy")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(400, response.status_code, response.text)
        self.assertIn("design voices require local TTS mode", response.json()["detail"])
        self.assertEqual(1, sdk.inspections)
        self.assertEqual(0, sdk.predictions)
        self.assertEqual([], sdk.calls)
        self.assertEqual(1, len(engine.local_calls))

    def test_two_malformed_design_aliases_return_keyed_provider_error_and_one_valid_alias_falls_back(self):
        malformed = {"named_endpoints": {
            "/generate_voice_design": {"parameters": None},
            "/voice_design": {"parameters": None},
        }}
        sdk = WorkerSdk(metadata=malformed)
        client = RealWorkerClient(sdk, self.root / "transport-malformed-aliases")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])
        self.assertEqual(1, sdk.inspections)
        self.assertEqual(0, sdk.predictions)
        self.assertEqual([], sdk.calls)
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
        valid_entries = [
            {"parameter_name": "description", "python_type": {"type": "str"}},
            {"parameter_name": "sample_text", "python_type": {"type": "str"}},
        ]
        fallback = {"named_endpoints": {
            "/generate_voice_design": {"parameters": None},
            "/voice_design": {"parameters": valid_entries},
        }}
        sdk = WorkerSdk(metadata=fallback, audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-valid-alias")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(1, len(sdk.calls))
        self.assertEqual("/voice_design", sdk.calls[0][1]["api_name"])
        self.assertEqual(2, sdk.inspections)
        self.assertEqual(1, sdk.predictions)
        self.assertEqual([], engine.local_calls)
        self.assertTrue(any(self.previews.iterdir()))

    def test_design_preview_uses_declared_engine_model_default_through_real_worker(self):
        def param(name, kind="str", default=None, use_default=False, enum=None):
            entry = {"parameter_name": name, "python_type": {"type": kind}, "parameter_has_default": use_default}
            if use_default:
                entry["parameter_default"] = default
            if enum is not None:
                entry["type"] = {"enum": enum}
            return entry
        cases = (
            ("model_size", [param("description"), param("sample_text"),
                            param("model_size", default="medium", use_default=True, enum=["medium", "large"])],
             "model_size", "medium"),
            ("model_id", [param("description"), param("sample_text"),
                          param("model_id", default="voice-v2", use_default=True, enum=["voice-v2"])],
             "model_id", "voice-v2"),
            ("legacy-model", [param("description"), param("sample_text"),
                              param("model_size", default="1.7B", use_default=True, enum=["1.7B"])],
             "model_size", "1.7B"),
        )
        for name, entries, expected_key, expected_value in cases:
            with self.subTest(name=name):
                sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
                client = RealWorkerClient(sdk, self.root / ("transport-model-" + name))
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, sdk.predictions)
                self.assertEqual(1, len(sdk.calls))
                kwargs = sdk.calls[0][1]
                self.assertEqual("/generate_voice_design", kwargs["api_name"])
                self.assertEqual(expected_value, kwargs[expected_key])
                if not (expected_key == "model_size" and expected_value == "1.7B"):
                    self.assertNotIn("1.7B", kwargs.values())
                self.assertEqual([], engine.local_calls)

    def test_design_preview_submits_compatible_legacy_model_for_required_model_through_real_worker(self):
        from external_tts_capabilities import DESIGN_MODEL_ID
        cases = (
            ("model_size", [_worker_parameter("description"), _worker_parameter("sample_text"),
                            _worker_parameter("model_size", enum=["1.7B"])],
             "model_size", "1.7B"),
            ("model_id", [_worker_parameter("description"), _worker_parameter("sample_text"),
                          _worker_parameter("model_id", enum=[DESIGN_MODEL_ID])],
             "model_id", DESIGN_MODEL_ID),
        )
        for name, entries, expected_key, expected_value in cases:
            with self.subTest(name=name):
                sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
                client = RealWorkerClient(sdk, self.root / ("transport-required-model-" + name))
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, sdk.predictions)
                self.assertEqual(1, len(sdk.calls))
                self.assertEqual(expected_value, sdk.calls[0][1][expected_key])
                self.assertEqual([], engine.local_calls)
        unavailable = _worker_schema([
            _worker_parameter("description"), _worker_parameter("sample_text"),
            _worker_parameter("model_size", enum=["medium", "large"]),
        ])
        sdk = WorkerSdk(metadata=unavailable, audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-unavailable-model")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(400, response.status_code, response.text)
        self.assertIn("design voices require local TTS mode", response.json()["detail"])
        self.assertEqual(1, sdk.inspections)
        self.assertEqual(0, sdk.predictions)
        self.assertEqual([], sdk.calls)
        self.assertEqual(1, len(engine.local_calls))

    def test_malformed_design_alias_body_preserves_valid_sibling_through_worker(self):
        entries = [_worker_parameter("description"), _worker_parameter("sample_text")]
        metadata = {"named_endpoints": {
            "/generate_voice_design": None,
            "/voice_design": {"parameters": entries},
        }}
        sdk = WorkerSdk(metadata=metadata, audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-malformed-design-body")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(2, sdk.inspections)
        self.assertEqual(1, sdk.predictions)
        self.assertEqual(1, len(sdk.calls))
        self.assertEqual("/voice_design", sdk.calls[0][1]["api_name"])
        self.assertEqual([], engine.local_calls)
        self.assertTrue(any(self.previews.iterdir()))

    def test_two_valid_design_aliases_return_keyed_conflict_error_through_worker(self):
        entries = [_worker_parameter("description"), _worker_parameter("sample_text")]
        metadata = {"named_endpoints": {
            "/generate_voice_design": {"parameters": entries},
            "/voice_design": {"parameters": entries},
        }}
        sdk = WorkerSdk(metadata=metadata, audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-ambiguous-design")
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_conflict", response.json()["message_key"])
        self.assertIn("/generate_voice_design", response.json()["detail"])
        self.assertIn("/voice_design", response.json()["detail"])
        self.assertIn("ambiguous", response.json()["detail"])
        self.assertIn(response.json()["message_values"]["reason"], response.json()["detail"])
        self.assertEqual(1, sdk.inspections)
        self.assertEqual(0, sdk.predictions)
        self.assertEqual([], sdk.calls)
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
        receipts = self.root / "design_preview_receipts"
        self.assertFalse(receipts.exists() and any(receipts.iterdir()))

    def _assert_local_refusal_without_prediction(self, sdk, engine, response):
        self.assertEqual(400, response.status_code, response.text)
        self.assertIn("design voices require local TTS mode", response.json()["detail"])
        self.assertEqual(1, sdk.inspections)
        self.assertEqual(0, sdk.predictions)
        self.assertEqual(1, len(engine.local_calls))

    def test_provider_instruct_default_reaches_provider_through_real_worker(self):
        entries = [_worker_parameter("description"), _worker_parameter("sample_text"),
                   _worker_parameter("instruct", default="neutral", use_default=True, enum=["neutral", "bright"])]
        sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "transport-instruct-default"))
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(1, sdk.predictions)
        self.assertEqual("neutral", sdk.calls[0][1]["instruct"])
        self.assertEqual([], engine.local_calls)
        # A required instruction with choices the Designer cannot fill is design-unavailable.
        required = entries[:2] + [_worker_parameter("instruct", enum=["neutral", "bright"])]
        sdk = WorkerSdk(metadata=_worker_schema(required), audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "transport-instruct-required"))
        self._assert_local_refusal_without_prediction(
            sdk, engine, self._post(engine, "/api/voice_design/preview", self._payload()))

    def test_over_limit_design_alias_is_unavailable_and_custom_still_inspects(self):
        from tests.test_external_tts_capabilities import custom_parameters
        entries = [_worker_parameter("description"), _worker_parameter("sample_text")] + [
            _worker_parameter("provider_option_%d" % index, default="", use_default=True) for index in range(32)]
        sdk = WorkerSdk(metadata=_worker_schema(entries, custom_entries=custom_parameters()), audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-oversize")
        report = client.get_capabilities()
        self.assertEqual("supported", report["operations"]["custom"]["status"])
        self.assertEqual("unsupported", report["operations"]["design"]["status"])
        sdk.inspections = 0
        engine = FakeExternalEngine(client)
        self._assert_local_refusal_without_prediction(
            sdk, engine, self._post(engine, "/api/voice_design/preview", self._payload()))

    def test_two_unusable_design_aliases_keep_the_unsupported_refusal(self):
        base = [_worker_parameter("description"), _worker_parameter("sample_text")]
        metadata = {"named_endpoints": {
            "/generate_voice_design": {"parameters": base + [_worker_parameter("unknown_required")]},
            "/voice_design": {"parameters": base + [_worker_parameter("another_required")]},
        }}
        sdk = WorkerSdk(metadata=metadata, audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "transport-two-unusable"))
        self._assert_local_refusal_without_prediction(
            sdk, engine, self._post(engine, "/api/voice_design/preview", self._payload()))

    def _receipt_language(self, response):
        filename = response.json()["audio_url"].rsplit("/", 1)[-1]
        receipt = json.loads((self.root / "design_preview_receipts" / (filename + ".json")).read_text(encoding="utf-8"))
        return receipt["language"]

    def test_saved_language_is_a_hint_and_explicit_override_is_kept_through_real_worker(self):
        import gradio as gr

        def handler(description, sample_text, language="Auto"):
            raise AssertionError("schema generation must not call the handler")
        entries = _gradio_design_parameters(lambda: gr.Dropdown(["Auto", "Spanish"], value="Auto"), handler)
        self.assertEqual({"parameter_has_default": True, "parameter_default": "Auto"},
                         {key: entries[-1][key] for key in ("parameter_has_default", "parameter_default")})
        cases = (
            # (saved engine language, explicit request language, sent language, receipt language)
            ("English", None, "Auto", "Auto"),
            ("Spanish", None, "Spanish", "Spanish"),
            (None, None, "Auto", "Auto"),
            ("English", "Spanish", "Spanish", "Spanish"),
        )
        for saved, explicit, sent, recorded in cases:
            with self.subTest(saved=saved, explicit=explicit):
                sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
                engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / ("hint-%s-%s" % (saved, explicit))))
                engine._language = saved
                payload = self._payload(language=explicit) if explicit else self._payload()
                response = self._post(engine, "/api/voice_design/preview", payload)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, sdk.predictions)
                self.assertEqual(sent, sdk.calls[0][1]["language"])
                self.assertEqual(recorded, self._receipt_language(response))
                self.assertEqual([], engine.local_calls)
        # An explicit override the server rejects is a keyed error before any prediction.
        sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "hint-explicit-rejected"))
        response = self._post(engine, "/api/voice_design/preview", self._payload(language="English"))
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_language_unsupported", response.json()["message_key"])
        self.assertEqual({"language": "English", "choices": "Auto, Spanish"}, response.json()["message_values"])
        self.assertEqual(0, sdk.predictions)
        self.assertEqual([], sdk.calls)
        self.assertEqual([], engine.local_calls)
        self.assertEqual(len(cases), len(list(self.previews.iterdir())))

    def test_required_language_without_a_usable_value_is_keyed_before_dispatch(self):
        import gradio as gr

        def handler(description, sample_text, language):
            raise AssertionError("schema generation must not call the handler")
        entries = _gradio_design_parameters(lambda: gr.Dropdown(["Auto", "Spanish"], value=None), handler)
        self.assertFalse(entries[-1]["parameter_has_default"])
        for saved, key, values in (
                ("English", "error.voice.design.external_language_unsupported", {"language": "English", "choices": "Auto, Spanish"}),
                (None, "error.voice.design.external_language_required", {"choices": "Auto, Spanish"})):
            with self.subTest(saved=saved):
                sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
                engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / ("required-language-%s" % saved)))
                engine._language = saved
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual(key, response.json()["message_key"])
                self.assertEqual(values, response.json()["message_values"])
                # Inspection, then the dispatch read that refuses before prediction.
                self.assertEqual(2, sdk.inspections)
                self.assertEqual(0, sdk.predictions)
                self.assertEqual([], engine.local_calls)
        sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "required-language-accepted"))
        engine._language = "Spanish"
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("Spanish", sdk.calls[0][1]["language"])

    def test_gradio_null_defaults_preview_without_a_value_through_real_worker(self):
        import gradio as gr

        def instruction(description, sample_text, instruct=None):
            self.assertIsNone(instruct)

        def model(description, sample_text, model_size=None):
            self.assertIsNone(model_size)
        for label, name, component, handler in (
                ("textbox-instruct", "instruct", gr.Textbox, instruction),
                ("dropdown-instruct", "instruct", lambda: gr.Dropdown(["neutral", "warm"], value=None), instruction),
                ("dropdown-model", "model_size", lambda: gr.Dropdown(["small", "large"], value=None), model)):
            with self.subTest(label=label):
                entries, inputs = _gradio_design_endpoint(component, handler)
                self.assertEqual((name, True, None), tuple(entries[-1][key] for key in ("parameter_name", "parameter_has_default", "parameter_default")))
                sdk = GradioWorkerSdk(entries, inputs, handler, self.audio_source)
                client = RealWorkerClient(sdk, self.root / label)
                report = client.get_capabilities()
                self.assertEqual("supported", report["operations"]["design"]["status"], report["operations"]["design"])
                self.assertIn(name, report["operations"]["design"]["optional_parameters"])
                engine = FakeExternalEngine(client)
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, sdk.predictions)
                # The field is omitted, so Gradio's SDK supplies the declared null default.
                self.assertNotIn(name, sdk.calls[0][1])
                self.assertIsNone(sdk.received[0][-1])
                self.assertEqual([], engine.local_calls)
        # A generated Dropdown with no default is required: nothing to send, so it is refused.
        def required(description, sample_text, instruct):
            raise AssertionError("a refused preview must not reach the handler")
        entries, inputs = _gradio_design_endpoint(lambda: gr.Dropdown(["neutral", "warm"], value=None), required)
        self.assertFalse(entries[-1]["parameter_has_default"])
        sdk = GradioWorkerSdk(entries, inputs, required, self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "dropdown-required"))
        self._assert_local_refusal_without_prediction(
            sdk, engine, self._post(engine, "/api/voice_design/preview", self._payload()))

    def _gradio_language_endpoint(self, default, choices):
        """A generated design schema with an optional language Dropdown, or none when choices is None."""
        import gradio as gr
        received = []

        def with_language(description, sample_text, language=default):
            received.append(language)

        def without_language(description, sample_text):
            received.append(_NO_LANGUAGE)
        with patch.dict(os.environ), gr.Blocks(analytics_enabled=False) as demo:
            inputs = [gr.Textbox(), gr.Textbox()]
            handler = without_language
            if choices is not None:
                inputs.append(gr.Dropdown(choices, value=default))
                handler = with_language
            gr.Button("Preview").click(handler, inputs, gr.File(), api_name="generate_voice_design")
        entries = demo.get_api_info()["named_endpoints"]["/generate_voice_design"]["parameters"]
        return entries, inputs, handler, received

    def _drifting_sdk(self, first, second):
        """Inspection sees the first generated schema; dispatch sees and runs the second."""
        entries, inputs, handler, received = second
        sdk = GradioWorkerSdk(entries, inputs, handler, self.audio_source)
        later = sdk.metadata
        sdk.metadata = _worker_schema(first[0])
        view_api = sdk.view_api

        def changing_view_api(**kwargs):
            metadata = view_api(**kwargs)
            return copy.deepcopy(later) if sdk.inspections > 1 else metadata
        sdk.view_api = changing_view_api
        sdk.handler_received = received
        return sdk

    def _save_language(self, engine, response):
        filename = response.json()["audio_url"].rsplit("/", 1)[-1]
        saved = self._post(engine, "/api/voice_design/save", {
            "name": "Synthetic %s" % uuid.uuid4().hex[:8], "description": "Synthetic warm narrator",
            "sample_text": "Synthetic sample line.", "preview_file": filename})
        self.assertEqual(200, saved.status_code, saved.text)
        return json.loads(self.manifest.read_text(encoding="utf-8"))[-1].get("language")

    def test_receipt_and_saved_language_match_the_dispatch_schema_when_it_drifts(self):
        choices = ["Auto", "Spanish"]
        rows = (
            # (label, inspected (default, choices), dispatched (default, choices), value the handler receives)
            ("null-stays-null", (None, choices), (None, choices), None),
            ("null-to-value", (None, choices), ("Spanish", choices), "Spanish"),
            ("empty-to-value", ("", ["", *choices]), ("Spanish", choices), "Spanish"),
            ("default-changes", ("Auto", choices), ("Spanish", choices), "Spanish"),
            ("default-value-removed", ("Auto", choices), ("Spanish", ["Spanish"]), "Spanish"),
            ("field-removed", ("Auto", choices), (None, None), _NO_LANGUAGE),
            ("field-absent", (None, None), (None, None), _NO_LANGUAGE),
        )
        for label, first, second, applied in rows:
            with self.subTest(row=label):
                sdk = self._drifting_sdk(self._gradio_language_endpoint(*first), self._gradio_language_endpoint(*second))
                engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / label))
                engine._language = "English"
                response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual((2, 1), (sdk.inspections, sdk.predictions))
                self.assertEqual([applied], sdk.handler_received)
                recorded = None if applied is _NO_LANGUAGE else applied
                # The receipt and the saved voice record what the provider received; absent is null.
                self.assertEqual(recorded, self._receipt_language(response))
                self.assertEqual(recorded, self._save_language(engine, response))
                self.assertEqual([], engine.local_calls)

    def test_explicit_language_the_dispatch_schema_lost_is_keyed_before_prediction(self):
        choices = ["Auto", "Spanish"]
        for label, second, key, values in (
                ("value-removed", ("Auto", ["Auto"]), "error.voice.design.external_language_unsupported",
                 {"language": "Spanish", "choices": "Auto"}),
                ("field-removed", (None, None), "error.voice.design.external_language_unavailable", None)):
            with self.subTest(row=label):
                sdk = self._drifting_sdk(self._gradio_language_endpoint("Auto", choices),
                                         self._gradio_language_endpoint(*second))
                engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / ("explicit-" + label)))
                before = sorted(self.previews.iterdir()) if self.previews.exists() else []
                response = self._post(engine, "/api/voice_design/preview", self._payload(language="Spanish"))
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual(key, response.json()["message_key"])
                self.assertEqual(values, response.json().get("message_values"))
                self.assertEqual((2, 0, []), (sdk.inspections, sdk.predictions, sdk.handler_received))
                self.assertEqual(before, sorted(self.previews.iterdir()) if self.previews.exists() else [])
                self.assertFalse((self.root / "design_preview_receipts").exists())
                self.assertEqual([], engine.local_calls)

    def test_worker_language_refusal_is_bounded_for_the_response_limit(self):
        from external_tts_capabilities import DesignLanguageError, get_protocol_document_bytes
        from external_tts_client import MAX_RESPONSE_BYTES, _get_design_language_refusal
        astral = "\U0001F600" * 200
        refusal = _get_design_language_refusal(DesignLanguageError(
            "fixture", language=astral, choices=[astral + str(index) for index in range(40)]))
        # Measured as the worker writes it (indented UTF-8), not as compact ASCII JSON.
        self.assertLessEqual(get_protocol_document_bytes(refusal), 8 * 1024)
        self.assertTrue(refusal["truncated"])
        self.assertLess(8 * 1024, MAX_RESPONSE_BYTES)
        self.assertEqual(80, len(refusal["language"]))
        self.assertTrue(refusal["choices"])
        self.assertTrue(all(len(choice) <= 80 for choice in refusal["choices"]))
        short = _get_design_language_refusal(DesignLanguageError(
            "fixture", language=None, choices=["C%02d" % index for index in range(30)], declared=False))
        self.assertEqual({"language": None, "declared": False, "truncated": True,
                          "choices": ["C%02d" % index for index in range(21)]}, short)
        whole = _get_design_language_refusal(DesignLanguageError("fixture", language=None, choices=["Auto", "Spanish"]))
        self.assertFalse(whole["truncated"])

    def _subprocess_fixture(self, metadata):
        """A real owned worker environment serving `metadata` from a fake SDK."""
        fixture = Path(tempfile.mkdtemp(dir=self.root))
        (fixture / "gradio_client.py").write_text(_SUBPROCESS_SDK, encoding="utf-8")
        (fixture / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        _tone(fixture / "source.wav", rate=24000, frames=480)
        environment = dict(os.environ, PYTHONPATH=str(fixture), TMPDIR=str(fixture), TEMP=str(fixture), TMP=str(fixture))
        return fixture, environment

    def _subprocess_predictions(self, fixture):
        path = fixture / "predictions.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def _setup_report(self, environment, url):
        from functools import partial
        from routers import system
        app = FastAPI()
        app.include_router(system.router)
        with patch.object(system, "ExternalTTSClient", partial(ExternalTTSClient, environment=environment)), \
                patch.object(system, "get_external_capability_settings", return_value=({"mode": "external"}, [url])), \
                TestClient(app) as client:
            response = client.post("/api/tts/external-capabilities", json={"server_index": 0})
        self.assertEqual(200, response.status_code, response.text)
        return response.json()["capabilities"]

    def _written_bytes(self, document):
        """The size of `document` as the worker's own writer puts it on disk."""
        from utils import atomic_json_write
        path = Path(tempfile.mkdtemp(dir=self.root)) / "response.json"
        atomic_json_write(document, str(path), allow_nonatomic_fallback=False)
        return path.stat().st_size

    def test_real_worker_design_row_never_costs_custom_and_clone_their_main_result(self):
        import external_tts_capabilities as capabilities
        from external_tts_client import MAX_RESPONSE_BYTES
        url = "http://fixture.invalid"
        enum_language = _transport_optional("language", "Auto", type={"type": "string", "enum": ["Auto"]})
        # (suffix length, design language entry, worker writes main's report, design row shown)
        cases = ((550, None, True, True), (585, None, True, False), (610, None, False, False),
                 # A 15,923-byte legacy report with an enumerated language default.
                 (610, enum_language, False, False))
        for suffix_length, language_entry, main_fits, design_shown in cases:
            with self.subTest(suffix_length=suffix_length, enumerated=language_entry is not None):
                metadata = _transport_schema(suffix_length, language_entry)
                main_report = capabilities._build_main_capability_report(url, metadata)[0]
                main_bytes = self._written_bytes({"version": 1, "id": "0" * 32, "capabilities": main_report})
                self.assertEqual(main_fits, main_bytes <= MAX_RESPONSE_BYTES)
                fixture, environment = self._subprocess_fixture(metadata)
                report = self._setup_report(environment, url)
                statuses = {name: row["status"] for name, row in report["operations"].items()}
                if not main_fits:
                    # Main's own report does not fit the worker response either: same unknown result.
                    self.assertEqual({"custom": "unknown", "clone": "unknown"}, statuses)
                elif design_shown:
                    self.assertEqual({"custom": "unsupported", "clone": "supported", "design": "supported"}, statuses)
                    for name in ("custom", "clone"):
                        legacy = {key: report["operations"][name][key] for key in main_report["operations"][name]}
                        self.assertEqual(main_report["operations"][name], legacy)
                else:
                    # Neither the design row nor its compact marker fits: main's report exactly.
                    self.assertEqual(main_report, report)
                # Preview dispatch follows the design schema, not the display report's spare space.
                client = ExternalTTSClient(url, timeout=10, environment=environment)
                try:
                    response = self._post(FakeExternalEngine(client), "/api/voice_design/preview", self._payload())
                finally:
                    client.close()
                self.assertEqual(200, response.status_code, response.text)
                # A free-text language takes the saved hint; an enumerated one keeps its default.
                expected = "Auto" if language_entry is not None else "English"
                self.assertEqual([{"api_name": "/voice_design", "language": expected}], self._subprocess_predictions(fixture))

    def test_real_worker_records_long_language_defaults_up_to_the_response_budget(self):
        from external_tts_client import MAX_RESPONSE_BYTES
        url = "http://fixture.invalid"
        # The longest value whose success response fits the worker limit, measured as written.
        overhead = self._written_bytes({"version": 1, "id": "0" * 32, "audio": "audio.wav", "language": ""})
        fitting = MAX_RESPONSE_BYTES - overhead
        self.assertEqual(MAX_RESPONSE_BYTES, self._written_bytes(
            {"version": 1, "id": "0" * 32, "audio": "audio.wav", "language": "L" * fitting}))
        for length, fits in ((257, True), (fitting, True), (fitting + 1, False)):
            with self.subTest(length=length):
                value = "L" * length
                language = _transport_optional("language", value, type={"type": "string", "enum": [value]})
                metadata = {"named_endpoints": {"/voice_design": {"parameters": [
                    _transport_parameter("description"), _transport_parameter("sample_text"), language]}}}
                fixture, environment = self._subprocess_fixture(metadata)
                published = set(self.previews.iterdir()) if self.previews.exists() else set()
                client = ExternalTTSClient(url, timeout=10, environment=environment)
                try:
                    response = self._post(FakeExternalEngine(client), "/api/voice_design/preview", self._payload())
                finally:
                    client.close()
                predictions = self._subprocess_predictions(fixture)
                if fits:
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual([value], [row["language"] for row in predictions])
                    filename = response.json()["audio_url"].rsplit("/", 1)[-1]
                    receipt = json.loads((self.root / "design_preview_receipts" / (filename + ".json")).read_text(encoding="utf-8"))
                    self.assertEqual(value, receipt["language"])
                else:
                    self.assertEqual(502, response.status_code, response.text)
                    self.assertEqual("error.voice.design.external_language_too_long", response.json()["message_key"])
                    self.assertNotIn(value, response.text)
                    self.assertEqual([], predictions)
                    self.assertEqual(published, set(self.previews.iterdir()))

    def test_size_limited_design_row_returns_a_keyed_preview_error(self):
        from tests.test_external_tts_capabilities import custom_parameters
        entries = [_worker_parameter("description"), _worker_parameter("sample_text")] + [
            _worker_parameter("required_provider_field_%02d_" % index + "x" * 600) for index in range(27)]
        sdk = WorkerSdk(metadata=_worker_schema(entries, custom_entries=custom_parameters()), audio_path=self.audio_source)
        client = RealWorkerClient(sdk, self.root / "transport-report-size")
        design = client.get_capabilities()["operations"]["design"]
        self.assertEqual((["/generate_voice_design"], "unsupported"), (design.get("declared_aliases"), design["status"]))
        sdk.inspections = 0
        engine = FakeExternalEngine(client)
        response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_schema_too_large", response.json()["message_key"])
        self.assertEqual((1, 0), (sdk.inspections, sdk.predictions))
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))

    def test_language_errors_show_path_free_bounded_values(self):
        import gradio as gr
        provider_path = os.path.join(os.path.abspath(os.sep), "srv", "provider-models", "voice.bin")
        long_choice = "Synthetic" * 20

        def handler(description, sample_text, language):
            raise AssertionError("schema generation must not call the handler")
        entries = _gradio_design_parameters(lambda: gr.Dropdown(["Spanish", provider_path, long_choice], value=None), handler)
        for explicit in (None, provider_path):
            with self.subTest(explicit=explicit is not None):
                sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
                engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / ("path-%s" % (explicit is not None))))
                engine._language = "English"
                hostile = provider_path + "x"
                payload = self._payload(language=hostile) if explicit else self._payload()
                response = self._post(engine, "/api/voice_design/preview", payload)
                self.assertEqual(400, response.status_code, response.text)
                body = response.json()
                self.assertEqual("error.voice.design.external_language_unsupported", body["message_key"])
                shown = json.dumps(body)
                self.assertNotIn(os.path.dirname(provider_path), shown)
                self.assertNotIn(json.dumps(os.path.dirname(provider_path))[1:-1], shown)
                self.assertNotIn(long_choice, shown)
                choices = body["message_values"]["choices"].split(", ")
                self.assertEqual(["Spanish", "voice.bin", long_choice[:64] + "..."], choices)
                self.assertEqual("voice.binx" if explicit else "English", body["message_values"]["language"])
                self.assertEqual(0, sdk.predictions)
                self.assertEqual([], engine.local_calls)

    def test_partial_language_list_from_the_worker_is_marked_however_short(self):
        # Choices that JSON escapes (six bytes a character) make the worker's
        # refusal budget keep fewer than the display's 20.
        options = ["spoken_%02d_" % index + "\x01" * 70 for index in range(25)]
        entries = [_worker_parameter("description"), _worker_parameter("sample_text"),
                   _worker_parameter("language", enum=options)]
        sdk = WorkerSdk(metadata=_worker_schema(entries), audio_path=self.audio_source)
        engine = FakeExternalEngine(RealWorkerClient(sdk, self.root / "partial-language-list"))
        response = self._post(engine, "/api/voice_design/preview", self._payload(language="Unknown"))
        self.assertEqual(400, response.status_code, response.text)
        body = response.json()
        self.assertEqual("error.voice.design.external_language_unsupported", body["message_key"])
        shown = body["message_values"]["choices"].split(", ")
        self.assertLess(len(shown) - 1, 20)
        self.assertEqual("...", shown[-1])
        self.assertEqual(0, sdk.predictions)
        # A complete short list carries no marker.
        self.assertEqual("Auto, Spanish", voice_design._get_design_language_choices_display(["Auto", "Spanish"], False))
        self.assertEqual("Auto, ...", voice_design._get_design_language_choices_display(["Auto"], True))

    def test_language_choice_display_is_bounded_in_count(self):
        choices = ["Synthetic%02d" % index for index in range(25)]
        shown = voice_design._get_design_language_choices_display(choices).split(", ")
        self.assertEqual(choices[:20] + ["..."], shown)
        self.assertEqual("Auto, Spanish", voice_design._get_design_language_choices_display(["Auto", "Spanish"]))

    def test_disk_full_at_wav_publication_returns_507_and_cleans_staging(self):
        client = FakeClient(make_report(), str(self.audio_source))
        engine = FakeExternalEngine(client)
        error = OSError(errno.ENOSPC, "fixture disk full")
        with patch("external_tts_design.os.replace", side_effect=error):
            response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(507, response.status_code, response.text)
        self.assertEqual("error.voice.disk_full", response.json()["message_key"])
        self.assertNotIn(str(self.root), response.json()["detail"])
        self.assertTrue(client.predictions[0].closed)
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
        receipts = self.root / "design_preview_receipts"
        self.assertFalse(receipts.exists() and any(receipts.iterdir()))

    def test_disk_full_at_receipt_publication_returns_507_and_removes_wav(self):
        client = FakeClient(make_report(), str(self.audio_source))
        engine = FakeExternalEngine(client)
        error = OSError(errno.ENOSPC, "fixture disk full")
        with patch("routers.voice_design._write_preview_receipt", side_effect=error):
            response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(507, response.status_code, response.text)
        self.assertEqual("error.voice.disk_full", response.json()["message_key"])
        self.assertNotIn(str(self.root), response.json()["detail"])
        self.assertTrue(client.predictions[0].closed)
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
        receipts = self.root / "design_preview_receipts"
        self.assertFalse(receipts.exists() and any(receipts.iterdir()))

    def test_local_libsndfile_encode_failure_returns_local_error_without_provider_guidance(self):
        from audio_validation import GeneratedAudioError
        secret_path = str(self.root / "private-staging.wav")
        client = FakeClient(make_report(), str(self.audio_source))
        engine = FakeExternalEngine(client)
        with patch("soundfile.write", side_effect=sf.LibsndfileError(1, "System error writing " + secret_path)):
            response = self._post(engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(500, response.status_code, response.text)
        # Direct encode error carries the exact local message without leaking paths.
        from external_tts_design import ExternalDesignEncodeError, _write_design_preview
        with patch("soundfile.write", side_effect=sf.LibsndfileError(1, "System error writing " + secret_path)):
            with self.assertRaisesRegex(ExternalDesignEncodeError, r"^Local design preview audio encoding failed\.$"):
                _write_design_preview(np.zeros(240, dtype=np.float32), str(self.previews))
        detail = response.json()["detail"]
        self.assertNotIn("External", detail)
        self.assertNotIn("TTS server", detail)
        self.assertNotIn("provider", detail.lower())
        self.assertNotIn(str(self.root), response.text)
        self.assertNotIn("private-staging.wav", response.text)
        self.assertNotEqual("error.voice.design.external_failed", response.json().get("message_key"))
        self.assertTrue(client.predictions[0].closed)
        self.assertEqual([], engine.local_calls)
        self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
        receipts = self.root / "design_preview_receipts"
        self.assertFalse(receipts.exists() and any(receipts.iterdir()))
        # Disk full from sf.write still maps to 507.
        disk_client = FakeClient(make_report(), str(self.audio_source))
        with patch("soundfile.write", side_effect=OSError(errno.ENOSPC, "fixture disk full")):
            disk_response = self._post(FakeExternalEngine(disk_client), "/api/voice_design/preview", self._payload())
        self.assertEqual(507, disk_response.status_code, disk_response.text)
        self.assertEqual("error.voice.disk_full", disk_response.json()["message_key"])
        # Genuine upstream / validation errors still return 502 provider guidance.
        for label, ctx in (
            ("provider-predict", None),
            ("validation-error", patch("external_tts_design.validate_generated_audio", side_effect=GeneratedAudioError("silent provider audio"))),
        ):
            with self.subTest(label=label):
                err_client = FakeClient(
                    make_report(), str(self.audio_source),
                    predict_error=RuntimeError("provider failed") if ctx is None else None)
                if ctx is None:
                    err_response = self._post(FakeExternalEngine(err_client), "/api/voice_design/preview", self._payload())
                else:
                    with ctx:
                        err_response = self._post(FakeExternalEngine(err_client), "/api/voice_design/preview", self._payload())
                self.assertEqual(502, err_response.status_code, err_response.text)
                self.assertEqual("error.voice.design.external_failed", err_response.json()["message_key"])
                self.assertIn("TTS server logs", err_response.json()["detail"])

    def test_local_staging_os_errors_return_local_500_while_enospc_and_timeouts_keep_their_codes(self):
        from external_tts_design import ExternalDesignEncodeError, _write_design_preview
        secret_dir = str(self.root / "private-storage")
        secret_file = os.path.join(secret_dir, "preview.wav")

        def write_partial_then_raise(error):
            def _writer(path, *args, **kwargs):
                Path(path).write_bytes(b"RIFFpartial")
                raise error
            return _writer

        real_makedirs = os.makedirs

        def fail_previews_makedirs(error):
            # Only intercept the preview directory itself so lazy imports
            # (such as librosa/numba cache setup) stay unaffected by test order.
            target_dir = os.path.normpath(str(self.previews))
            def _makedirs(path, *args, **kwargs):
                if os.path.normpath(os.fspath(path)) == target_dir:
                    raise error
                return real_makedirs(path, *args, **kwargs)
            return _makedirs

        local_cases = (
            ("makedirs-eacces", "external_tts_design.os.makedirs",
             fail_previews_makedirs(PermissionError(errno.EACCES, "denied", secret_dir))),
            ("sf-write-eacces", "soundfile.write",
             write_partial_then_raise(PermissionError(errno.EACCES, "denied", secret_file))),
            ("sf-write-eio", "soundfile.write",
             write_partial_then_raise(OSError(errno.EIO, "io error", secret_file))),
            ("sf-write-erofs", "soundfile.write",
             write_partial_then_raise(OSError(errno.EROFS, "read only", secret_file))),
            ("replace-eacces", "external_tts_design.os.replace",
             PermissionError(errno.EACCES, "denied", secret_file)),
        )
        for label, target, side_effect in local_cases:
            with self.subTest(case=label):
                client = FakeClient(make_report(), str(self.audio_source))
                engine = FakeExternalEngine(client)
                with patch(target, side_effect=side_effect):
                    response = self._post(engine, "/api/voice_design/preview", self._payload())
                self.assertEqual(500, response.status_code, response.text)
                body = response.json()
                self.assertNotEqual("error.voice.design.external_failed", body.get("message_key"))
                detail = body["detail"]
                self.assertNotIn("External", detail)
                self.assertNotIn("TTS server", detail)
                self.assertNotIn(secret_dir, response.text)
                self.assertNotIn("preview.wav", response.text)
                self.assertNotIn(str(self.root), response.text)
                self.assertTrue(client.predictions[0].closed)
                self.assertEqual([], engine.local_calls)
                self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))
                with patch(target, side_effect=side_effect):
                    with self.assertRaisesRegex(ExternalDesignEncodeError, r"^Local design preview storage failed\.$"):
                        _write_design_preview(np.zeros(240, dtype=np.float32), str(self.previews))

        # ENOSPC on every local staging step still maps to 507 error.voice.disk_full.
        for label, target, side_effect in (
            ("makedirs-enospc", "external_tts_design.os.makedirs",
             fail_previews_makedirs(OSError(errno.ENOSPC, "fixture disk full"))),
            ("sf-write-enospc", "soundfile.write", OSError(errno.ENOSPC, "fixture disk full")),
            ("replace-enospc", "external_tts_design.os.replace", OSError(errno.ENOSPC, "fixture disk full")),
        ):
            with self.subTest(case=label):
                client = FakeClient(make_report(), str(self.audio_source))
                with patch(target, side_effect=side_effect):
                    response = self._post(FakeExternalEngine(client), "/api/voice_design/preview", self._payload())
                self.assertEqual(507, response.status_code, response.text)
                self.assertEqual("error.voice.disk_full", response.json()["message_key"])
                self.assertFalse(self.previews.exists() and any(self.previews.iterdir()))

        # TimeoutError (an OSError subclass) from predict_design or owned.close() stays 502 external_failed.
        timeout_predict = FakeClient(make_report(), str(self.audio_source),
                                     predict_error=TimeoutError("upstream timed out"))
        response = self._post(FakeExternalEngine(timeout_predict), "/api/voice_design/preview", self._payload())
        self.assertEqual(502, response.status_code, response.text)
        self.assertEqual("error.voice.design.external_failed", response.json()["message_key"])

        owned_client = FakeClient(make_report(), str(self.audio_source))
        def fail_close():
            raise TimeoutError("worker close timed out")
        owned_client.close = fail_close
        closing_engine = SimpleNamespace(
            mode="external", _language="English", _external_timeout=5,
            external_endpoints=lambda: ["http://fixture.invalid"],
        )
        with patch("external_tts_design.ExternalTTSClient", return_value=owned_client):
            close_response = self._post(closing_engine, "/api/voice_design/preview", self._payload())
        self.assertEqual(502, close_response.status_code, close_response.text)
        self.assertEqual("error.voice.design.external_failed", close_response.json()["message_key"])


if __name__ == "__main__":
    unittest.main()
