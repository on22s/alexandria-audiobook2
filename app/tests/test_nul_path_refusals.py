"""A NUL byte in a name or path is refused with HTTP 400, never a crash (#4030)."""
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import tests.hypothesis_profile  # noqa: F401 - use the deterministic CI settings
from hypothesis import example, given, strategies as st

import core
import pursena_lora_catalog
from routers import ariel_reports, dataset_builder, lora, voice_design, voicelab


def _get_wav_bytes():
    target = BytesIO()
    with wave.open(target, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\1\0" * 24000)
    return target.getvalue()


def _get_dataset_zip(rows):
    target = BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("metadata.jsonl", "\n".join(json.dumps(row) for row in rows))
        archive.writestr("ok.wav", _get_wav_bytes())
    return target.getvalue()


class NulPathRefusalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.reports, self.projects, self.datasets, self.voices = (
            self.root / name for name in ("reports", "projects", "datasets", "voices"))
        for folder in (self.reports, self.projects, self.datasets, self.voices / "previews"):
            folder.mkdir(parents=True)
        self.config = self.root / "voicelab_config.json"
        self.config.write_text(json.dumps({"zips_dir": str(self.root)}), encoding="utf-8")
        for module, name, value in (
                (ariel_reports, "REPORTS_DIR", self.reports),
                (dataset_builder, "DATASET_BUILDER_DIR", self.projects),
                (lora, "LORA_DATASETS_DIR", self.datasets),
                (pursena_lora_catalog, "LORA_DATASETS_DIR", self.datasets),
                (voice_design, "DESIGNED_VOICES_DIR", self.voices),
                (voicelab, "DATA_DIR", self.root),
                (voicelab, "VOICELAB_CONFIG_PATH", self.config),
                (core, "VOICELAB_CONFIG_PATH", self.config)):
            stack.enter_context(patch.object(module, name, str(value)))
        stack.enter_context(patch.object(lora, "check_global_gpu_lock"))
        api = FastAPI()
        api.add_exception_handler(core.AppError, core.handle_app_error)
        for module in (ariel_reports, dataset_builder, lora, voice_design, voicelab):
            api.include_router(module.router)
        self.client = stack.enter_context(TestClient(api, raise_server_exceptions=False))

    def assert_refused(self, response, detail):
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual(detail, response.json()["detail"])

    def test_safe_subpath_refuses_nul_and_still_resolves_a_plain_name(self):
        for name in ("\0", "a\0b", "a\0/../../b", "child/a\0.wav"):
            with self.subTest(name=name), self.assertRaises(HTTPException) as refusal:
                core._safe_subpath(str(self.root), name)
            self.assertEqual((400, "Invalid name."), (refusal.exception.status_code, refusal.exception.detail))
        self.assertEqual(str((self.root / "child").resolve()), core._safe_subpath(str(self.root), "child"))

    def test_report_routes_refuse_nul_and_still_serve_a_report(self):
        (self.reports / "a.md").write_text("# Review", encoding="utf-8")
        for method, path in (("GET", "/api/reports/a%00.md"), ("GET", "/api/reports/%00.md"),
                             ("POST", "/api/reports/a%00.md/explain")):
            with self.subTest(method=method, path=path):
                self.assert_refused(self.client.request(method, path), "Invalid report filename.")
        self.assertEqual(200, self.client.get("/api/reports/a.md").status_code)

    def test_dataset_and_preview_routes_refuse_nul(self):
        # Truncating at the NUL would reach these real entries.
        for folder in (self.projects, self.datasets):
            (folder / "a").mkdir()
        (self.voices / "previews" / "a").write_bytes(_get_wav_bytes())
        for method, path, body, detail in (
                ("DELETE", "/api/dataset_builder/a%00b", None, "Invalid dataset name"),
                ("DELETE", "/api/lora/datasets/a%00b", None, "Invalid dataset name"),
                ("POST", "/api/lora/train", {"name": "voice", "dataset_id": "a\0b"}, "Invalid name."),
                ("POST", "/api/voice_design/save", {"name": "voice", "description": "calm", "sample_text": "Hello.",
                                                    "preview_file": "a\0b.wav"}, "Invalid name.")):
            with self.subTest(path=path):
                self.assert_refused(self.client.request(method, path, json=body), detail)
        self.assertTrue((self.projects / "a").is_dir() and (self.datasets / "a").is_dir())
        self.assertEqual(["previews"], [path.name for path in self.voices.iterdir()])

    def test_voicelab_routes_refuse_nul_before_saving_or_starting(self):
        before = self.config.read_bytes()
        for value in ("a\0b", str(self.root) + "\0b"):
            cases = [("GET", "inspect", {"params": {"zips_dir": value}}, "zips_dir"),
                     ("POST", "config", {"json": {"zips_dir": value}}, "zips_dir"),
                     ("POST", "config", {"json": {"epub_dirs": [value]}}, "epub_dirs")]
            cases += [("POST", action, {"json": {field: value, "stages": ["name"]}}, field)
                      for action in ("preflight", "start") for field in ("zips_dir", "profiler_model")]
            for method, action, request, label in cases:
                with self.subTest(value=value, action=action, label=label):
                    response = self.client.request(method, "/api/voicelab/" + action, **request)
                    self.assert_refused(response, f"{label} must not contain a NUL character.")
        self.assertEqual(before, self.config.read_bytes())
        self.assertFalse(core.process_state["voicelab"]["running"])

    def test_voicelab_deny_list_never_treats_nul_as_outside_it(self):
        # A containment check that answers False would let this path through.
        with patch.object(core, "is_path_inside", return_value=False):
            core._validate_voicelab_path(self.root / "tools", "zips_dir")
            for path in ("a\0b", self.root / "a\0b"):
                with self.subTest(path=path), self.assertRaises(HTTPException) as refusal:
                    core._validate_voicelab_path(path, "zips_dir")
                self.assertEqual(400, refusal.exception.status_code)

    def test_dataset_upload_refuses_nul_in_metadata_and_publishes_nothing(self):
        def upload(name, rows):
            return self.client.post("/api/lora/upload_dataset",
                                    files={"file": (name, _get_dataset_zip(rows), "application/zip")})

        good = {"audio_filepath": "ok.wav", "text": "Hello."}
        for rows in ([{"audio_filepath": "a\0.wav", "text": "Hello."}],
                     [{"audio": "ok.wav\0", "text": "Hello."}],
                     [good, {"audio_filepath": "ok\0.wav", "text": "Hello."}]):
            with self.subTest(rows=rows):
                self.assert_refused(upload("bad.zip", rows), "Invalid audio filepath in metadata.jsonl")
                self.assertFalse((self.datasets / "bad").exists())
        self.assertEqual(200, upload("good.zip", [good]).status_code)
        self.assertTrue((self.datasets / "good" / "ok.wav").is_file())

    def test_safe_subpath_refuses_nul_in_a_path_object(self):
        with self.assertRaises(HTTPException) as refusal:
            core._safe_subpath(str(self.root), Path("a\0b"))
        self.assertEqual((400, "Invalid name."), (refusal.exception.status_code, refusal.exception.detail))
        self.assertEqual(str((self.root / "child").resolve()), core._safe_subpath(str(self.root), Path("child")))

    @given(name=st.builds("{}\0{}".format, st.text(), st.text()))
    @example(name="\0")
    @example(name="a\0b")
    @example(name="a\0/../../b")
    @example(name="../a\0")
    @example(name="/a\0.md")
    @example(name="\ud800\0")
    def test_every_name_with_a_nul_is_refused_by_each_path_guard(self, name):
        def assert_guard_refuses(detail, guard, *args):
            with self.assertRaises(HTTPException) as refusal:
                guard(*args)
            self.assertEqual((400, detail), (refusal.exception.status_code, refusal.exception.detail))

        assert_guard_refuses("Invalid name.", core._safe_subpath, str(self.root), name)
        # Only the NUL is wrong with the second name. The first can also fail the suffix check.
        for filename in (name, name.replace("/", "_").replace("\\", "_") + ".md"):
            assert_guard_refuses("Invalid report filename.", ariel_reports._get_report_path, filename)
        label = "zips_dir must not contain a NUL character."
        assert_guard_refuses(label, core._validate_voicelab_path, name, "zips_dir")
        with patch.object(core, "is_path_inside", return_value=False):
            assert_guard_refuses(label, core._validate_voicelab_path, name, "zips_dir")


if __name__ == "__main__":
    unittest.main()
