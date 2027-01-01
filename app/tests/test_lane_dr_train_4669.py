"""Regression tests for #4669 (DR-Train-4669): Voice Preparer source follow-ups.

Covers all four items:
1. Early CLI --source validation before transcription in alexandria_preparer_rocm_compatible.py.
2. Format-neutral "Source file" refusal wording in zanoba_preparer_annotation.py.
3. Keyed AppError responses in all four UI catalogs and .md in the Preparer source picker.
4. Exact ftfy version pin in requirements-preparer.txt matching app/requirements.txt.
"""
import copy
import html.parser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import zlib

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from packaging.requirements import Requirement
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alexandria_alignment as alignment
import alexandria_preparer_rocm_compatible as preparer_cli
import core
from routers import preparer as preparer_router
from tests.refactor_patch_helpers import patch_family
from tests.test_ui_help_js import DOM_FIXTURE
import zanoba_preparer_annotation
import zanoba_preparer_runtime
import zanoba_preparer_transcription

STATIC = ROOT / "app" / "static"
I18N = STATIC / "i18n"
LOCALES = ("zh-CN", "ja", "es-419")
STORY = (
    "“It’s the harbour that keeps us here,” Mara said — quietly.\n"
    "She carried the lamp past the café… and nobody answered.\n"
) * 10
PDF_BYTES = (
    b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n"
    + zlib.compress(STORY.encode("utf-8"))
    + b"\nendstream\nendobj\n%%EOF"
)
UNSUPPORTED_FORMAT_KEY = "error.preparer.unsupported_source_format"
UNREADABLE_TEXT_KEY = "error.preparer.unreadable_source_text"
UNSUPPORTED_FORMAT_ENGLISH = "Supported source text formats are EPUB (.epub), TXT (.txt) and Markdown (.md)."
UNREADABLE_TEXT_ENGLISH = "The source text could not be decoded. Save it as UTF-8 text and try again."


def _write_wav(path: Path, seconds: float = 1.0, samplerate: int = 16000) -> str:
    samples = np.zeros(int(seconds * samplerate), dtype=np.float32)
    sf.write(str(path), samples, samplerate)
    return str(path)


class _InputFinder(html.parser.HTMLParser):
    def __init__(self, target_id: str):
        super().__init__()
        self.target_id = target_id
        self.attrs = None

    def handle_starttag(self, tag, attrs):
        if tag == "input":
            mapping = dict(attrs)
            if mapping.get("id") == self.target_id:
                self.attrs = mapping


def _parse_requirements(path: Path, python_version: str) -> dict:
    env = {
        "python_version": python_version,
        "python_full_version": f"{python_version}.0",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
    }
    resolved = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.partition(" #")[0].strip()
        if not text or text.startswith(("#", "-")):
            continue
        req = Requirement(text)
        if not req.marker or req.marker.evaluate(env):
            resolved[re.sub(r"[-_.]+", "-", req.name).lower()] = str(req.specifier)
    return resolved


class PreparerCliEarlySourceValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = _write_wav(self.root / "book.wav", seconds=1.5)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"fixture")

    def _make_args(self, source_path):
        return SimpleNamespace(
            audio=self.audio,
            model=str(self.model),
            fallback_model=None,
            source=str(source_path) if source_path is not None else None,
            phase="asr",
        )

    def test_validate_inputs_refuses_unsupported_source_extension_before_audio_probe(self):
        for name in ("book.pdf", "BOOK.PDF", "book.docx", "book.mobi", "book"):
            source = self.root / name
            source.write_bytes(STORY.encode("utf-8"))
            with self.subTest(name=name), \
                    patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")), \
                    self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                    self.assertRaises(SystemExit) as caught:
                preparer_cli.validate_inputs(self._make_args(source))
            self.assertEqual(1, caught.exception.code)
            self.assertIn(UNSUPPORTED_FORMAT_ENGLISH, "\n".join(logs.output))

    def test_validate_inputs_refuses_undecodable_text_and_markdown_sources(self):
        cases = {
            "cp1252 undefined byte": ("book.txt", STORY.encode("cp1252") + b"\x81"),
            "truncated utf-8": ("notes.md", STORY.encode("utf-8") + "é".encode("utf-8")[:1]),
            "pdf disguised as txt": ("book.txt", PDF_BYTES),
            "unsigned utf-16 with nuls": ("book.TXT", ("小さな船が海を渡る。\n" * 40).encode("utf-16-le")),
        }
        for label, (name, raw) in cases.items():
            source = self.root / name
            source.write_bytes(raw)
            with self.subTest(label=label), \
                    patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")), \
                    self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                    self.assertRaises(SystemExit) as caught:
                preparer_cli.validate_inputs(self._make_args(source))
            self.assertEqual(1, caught.exception.code)
            self.assertIn(UNREADABLE_TEXT_ENGLISH, "\n".join(logs.output))

    def test_validate_inputs_refuses_directory_as_source(self):
        for name in ("folder.txt", "folder.epub"):
            folder = self.root / name
            folder.mkdir()
            with self.subTest(name=name), \
                    patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")), \
                    self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                    self.assertRaises(SystemExit) as caught:
                preparer_cli.validate_inputs(self._make_args(folder))
            self.assertEqual(1, caught.exception.code)
            self.assertTrue(logs.output)

    def test_validate_inputs_accepts_valid_txt_md_and_epub_without_double_read(self):
        cases = (
            ("utf8.txt", STORY.encode("utf-8"), 1),
            ("UPPER.TXT", STORY.encode("utf-8"), 1),
            ("cp1252.txt", STORY.encode("cp1252"), 1),
            ("utf16.txt", STORY.encode("utf-16"), 1),
            ("notes.md", STORY.encode("utf-8"), 1),
            ("NOTES.MD", STORY.encode("utf-8"), 1),
            ("empty.txt", b"", 1),
            ("book.epub", b"not-parsed-as-plain-text", 0),
            ("BOOK.EPUB", b"not-parsed-as-plain-text", 0),
        )
        for name, raw, expected_text_reads in cases:
            source = self.root / name
            source.write_bytes(raw)
            with self.subTest(name=name), \
                    patch.object(alignment, "load_text_source", wraps=alignment.load_text_source) as load_text:
                duration = preparer_cli.validate_inputs(self._make_args(source))
            self.assertAlmostEqual(1.5, duration, places=2)
            self.assertEqual(expected_text_reads, load_text.call_count)

    def test_asr_phase_fails_fast_on_bad_source_before_audio_load_or_transcription(self):
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)
        for name, raw, expected_msg in (
            ("bad.pdf", PDF_BYTES, UNSUPPORTED_FORMAT_ENGLISH),
            ("bad.txt", PDF_BYTES, UNREADABLE_TEXT_ENGLISH),
        ):
            source = self.root / name
            source.write_bytes(raw)
            with self.subTest(name=name), \
                    patch.object(sys, "argv", ["preparer", "--audio", self.audio, "--source", str(source), "--phase", "asr"]), \
                    patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                    patch.object(preparer_cli, "acquire_run_lock", return_value=1), \
                    patch.object(preparer_cli, "get_run_identity", return_value={"audio": "a", "source": name}), \
                    patch_family((zanoba_preparer_annotation, preparer_cli), "ensure_run_manifest"), \
                    patch_family((zanoba_preparer_transcription, preparer_cli), "get_missing_speech_model_message", return_value=None), \
                    patch.object(zanoba_preparer_runtime, "_lazy_import_torch", return_value=object()), \
                    patch.object(zanoba_preparer_runtime, "resolve_cuda_device", return_value="cpu"), \
                    patch.object(zanoba_preparer_runtime, "log_torch_info"), \
                    patch.object(zanoba_preparer_runtime, "_lazy_import_librosa", side_effect=AssertionError("must not load audio")), \
                    patch.object(preparer_cli, "decode_audio_to_asr_streams", side_effect=AssertionError("must not decode audio")), \
                    patch.object(preparer_cli, "choose_and_transcribe", side_effect=AssertionError("must not transcribe")), \
                    self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                    self.assertRaises(SystemExit) as caught:
                preparer_cli.main()
            self.assertEqual(1, caught.exception.code)
            self.assertIn(expected_msg, "\n".join(logs.output))

    def test_asr_phase_reads_valid_txt_source_once_before_transcription(self):
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)
        source = self.root / "book.txt"
        source.write_bytes(STORY.encode("cp1252"))

        def fake_load(path, sr=None, mono=True):
            data, rate = sf.read(path, dtype="float32")
            return data, rate

        def fake_resample(wav, orig_sr, target_sr):
            return np.zeros(int(round(len(wav) * target_sr / orig_sr)), dtype=np.float32)

        with patch.object(sys, "argv", ["preparer", "--audio", self.audio, "--source", str(source), "--phase", "asr"]), \
                patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                patch.object(preparer_cli, "acquire_run_lock", return_value=1), \
                patch.object(preparer_cli, "get_run_identity", return_value={"audio": "a", "source": "book.txt"}), \
                patch_family((zanoba_preparer_annotation, preparer_cli), "ensure_run_manifest"), \
                patch_family((zanoba_preparer_transcription, preparer_cli), "get_missing_speech_model_message", return_value=None), \
                patch.object(preparer_cli, "validate_scratch_path"), \
                patch.object(preparer_cli, "mark_artifact_complete"), \
                patch.object(zanoba_preparer_runtime, "_lazy_import_torch", return_value=object()), \
                patch.object(zanoba_preparer_runtime, "resolve_cuda_device", return_value="cpu"), \
                patch.object(zanoba_preparer_runtime, "log_torch_info"), \
                patch.object(zanoba_preparer_runtime, "_lazy_import_librosa",
                             return_value=SimpleNamespace(load=fake_load, resample=fake_resample)), \
                patch.object(preparer_cli, "choose_and_transcribe",
                             return_value=([{"word": "harbour", "start": 0.0, "end": 0.5}], "en")) as transcribe, \
                patch.object(zanoba_preparer_runtime, "clear_vram"), \
                patch.object(alignment, "load_text_source", wraps=alignment.load_text_source) as load_text:
            rc = preparer_cli.main()
        self.assertEqual(0, rc)
        self.assertEqual(1, load_text.call_count)
        transcribe.assert_called_once()

    def test_validate_inputs_refuses_unreadable_source_oserror_before_audio_probe(self):
        source = self.root / "locked.txt"
        source.write_bytes(STORY.encode("utf-8"))
        err = PermissionError(13, "Permission denied", str(source))
        with patch.object(alignment, "load_text_source", side_effect=err), \
                patch.object(preparer_cli.sf, "info", side_effect=AssertionError("must refuse before audio probe")), \
                self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                self.assertRaises(SystemExit) as caught:
            preparer_cli.validate_inputs(self._make_args(source))
        self.assertEqual(1, caught.exception.code)
        self.assertIn("Source file cannot be used:", "\n".join(logs.output))
        self.assertIn("Permission denied", "\n".join(logs.output))

    def test_main_refuses_bad_source_before_force_deletes_or_moves_unfinished_work(self):
        import alexandria_run_manifest as run_manifest

        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)

        other_audio = _write_wav(self.root / "other.wav", seconds=1.5)
        good_txt = self.root / "good.txt"
        good_txt.write_text(STORY, encoding="utf-8")
        bad_pdf = self.root / "bad.pdf"
        bad_pdf.write_bytes(PDF_BYTES)
        bad_txt = self.root / "bad.txt"
        bad_txt.write_bytes(PDF_BYTES)
        llm_model = self.root / "llm.gguf"
        llm_model.write_bytes(b"fixture")

        work = self.root / "dataset_temp"
        work.mkdir()
        identity = run_manifest.get_run_identity(SimpleNamespace(audio=self.audio, source=str(good_txt)))
        run_manifest.ensure_run_manifest(work, identity, fresh=True)
        sample_wav = work / "sample_0000.wav"
        scratch_wav = work / "audio_24k_scratch.wav"
        asr_json = work / "asr_segments.json"
        sample_wav.write_bytes(b"saved-clip")
        scratch_wav.write_bytes(b"saved-scratch")
        asr_json.write_text('{"detected_lang": "en", "word_segments": []}', encoding="utf-8")
        run_manifest.mark_artifact_complete(work, identity, "asr", asr_json)

        scenarios = (
            ("force+pdf", ["--audio", self.audio, "--model", str(self.model), "--source", str(bad_pdf), "--force"], UNSUPPORTED_FORMAT_ENGLISH),
            ("force+bad_txt", ["--audio", self.audio, "--model", str(self.model), "--source", str(bad_txt), "--force"], UNREADABLE_TEXT_ENGLISH),
            ("other_book+bad_txt", ["--audio", other_audio, "--model", str(self.model), "--source", str(bad_txt)], UNREADABLE_TEXT_ENGLISH),
            ("standalone_asr+bad_txt", ["--audio", other_audio, "--source", str(bad_txt), "--phase", "asr"], UNREADABLE_TEXT_ENGLISH),
            ("standalone_enrich+bad_txt", [
                "--audio", self.audio, "--model", str(self.model), "--source", str(bad_txt),
                "--phase", "enrich", "--enrich-with-llm", "--llm-model-path", str(llm_model),
                "--enrich-narration-style",
            ], UNREADABLE_TEXT_ENGLISH),
        )
        for label, argv_tail, expected_msg in scenarios:
            with self.subTest(label=label), \
                    patch.object(sys, "argv", ["preparer", *argv_tail]), \
                    patch.object(zanoba_preparer_runtime, "LLAMA_CPP_AVAILABLE", True), \
                    patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                    patch.object(preparer_cli, "acquire_run_lock", side_effect=AssertionError("must refuse before run lock")), \
                    patch.object(preparer_cli, "run_phase_with_lock", side_effect=AssertionError("must refuse before spawning phases")), \
                    patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=AssertionError("must refuse before torch import")), \
                    self.assertLogs(preparer_cli.logger, "ERROR") as logs, \
                    self.assertRaises(SystemExit) as caught:
                preparer_cli.main()
            self.assertEqual(1, caught.exception.code)
            self.assertIn(expected_msg, "\n".join(logs.output))
            self.assertEqual(b"saved-clip", sample_wav.read_bytes())
            self.assertEqual(b"saved-scratch", scratch_wav.read_bytes())
            self.assertTrue(asr_json.is_file())
            self.assertEqual([], list(self.root.glob("dataset_temp_kept_*")))

    def test_orchestrated_main_reads_valid_txt_source_once_across_parent_and_asr(self):
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)
        source = self.root / "book.txt"
        source.write_bytes(STORY.encode("cp1252"))

        def fake_load(path, sr=None, mono=True):
            data, rate = sf.read(path, dtype="float32")
            return data, rate

        def fake_resample(wav, orig_sr, target_sr):
            return np.zeros(int(round(len(wav) * target_sr / orig_sr)), dtype=np.float32)

        phases_run = []

        def fake_run_phase(cmd, _lock_fd):
            phase = cmd[cmd.index("--phase") + 1]
            phases_run.append(phase)
            if phase == "asr":
                with patch.dict(os.environ, {preparer_cli.LOCK_ENV: "1"}), \
                        patch.object(sys, "argv", cmd[1:]):
                    rc = preparer_cli.main()
                return SimpleNamespace(returncode=rc)
            return SimpleNamespace(returncode=0)

        with patch.object(sys, "argv", ["preparer", "--audio", self.audio, "--model", str(self.model), "--source", str(source)]), \
                patch.object(zanoba_preparer_runtime, "LLAMA_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                patch.object(preparer_cli, "acquire_run_lock", return_value=1), \
                patch.object(preparer_cli, "get_run_identity", return_value={"audio": "a", "source": "book.txt"}), \
                patch.object(preparer_cli, "ensure_own_work", return_value=(False, [])), \
                patch_family((zanoba_preparer_annotation, preparer_cli), "ensure_run_manifest"), \
                patch.object(preparer_cli, "cleanup_run_artifacts"), \
                patch_family((zanoba_preparer_transcription, preparer_cli), "get_missing_speech_model_message", return_value=None), \
                patch.object(preparer_cli, "validate_scratch_path"), \
                patch.object(preparer_cli, "mark_artifact_complete"), \
                patch.object(preparer_cli, "run_phase_with_lock", side_effect=fake_run_phase), \
                patch.object(zanoba_preparer_runtime, "_lazy_import_torch", return_value=object()), \
                patch.object(zanoba_preparer_runtime, "resolve_cuda_device", return_value="cpu"), \
                patch.object(zanoba_preparer_runtime, "log_torch_info"), \
                patch.object(zanoba_preparer_runtime, "_lazy_import_librosa",
                             return_value=SimpleNamespace(load=fake_load, resample=fake_resample)), \
                patch.object(preparer_cli, "choose_and_transcribe",
                             return_value=([{"word": "harbour", "start": 0.0, "end": 0.5}], "en")), \
                patch.object(zanoba_preparer_runtime, "clear_vram"), \
                patch.object(alignment, "load_text_source", wraps=alignment.load_text_source) as load_text, \
                self.assertRaises(SystemExit) as caught:
            preparer_cli.main()
        self.assertEqual(0, caught.exception.code)
        self.assertEqual(["asr", "annotate"], phases_run)
        self.assertEqual(1, load_text.call_count)


class PreparerNeutralSourceErrorTests(unittest.TestCase):
    def test_build_source_state_uses_format_neutral_source_file_wording(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "book.pdf"
            pdf.write_bytes(PDF_BYTES)
            bad_txt = root / "book.txt"
            bad_txt.write_bytes(PDF_BYTES)

            for label, call, reason in (
                ("pdf", lambda: zanoba_preparer_annotation._build_source_state(str(pdf), no_auto_anchor=True),
                 UNSUPPORTED_FORMAT_ENGLISH),
                ("txt", lambda: zanoba_preparer_annotation._build_source_state(str(bad_txt), no_auto_anchor=True),
                 UNREADABLE_TEXT_ENGLISH),
            ):
                with self.subTest(label=label), self.assertRaises(SystemExit) as caught:
                    call()
                message = str(caught.exception)
                self.assertTrue(message.startswith("Source file cannot be used for guided chunking:"), message)
                self.assertNotIn("Source EPUB", message)
                self.assertIn(reason, message)

            epub_refusal = alignment.EpubMarkupRefusal("EPUB resource is UTF-32 encoded: 'ch1.xhtml'")
            with patch.object(alignment, "load_source", side_effect=epub_refusal), \
                    self.assertRaises(SystemExit) as caught:
                zanoba_preparer_annotation._build_source_state("book.epub", no_auto_anchor=True)
            message = str(caught.exception)
            self.assertTrue(message.startswith("Source file cannot be used for guided chunking:"), message)
            self.assertNotIn("Source EPUB", message)
            self.assertIn("UTF-32", message)


class PreparerUiPickerAndI18nTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.uploads = self.root / "uploads"
        self.uploads.mkdir()
        state = copy.deepcopy(core.process_state)
        for row in state.values():
            row["running"] = False
        for context in (
            patch.object(core, "process_state", state),
            patch.object(preparer_router, "process_state", state),
            patch.object(core, "_task_claims", {}),
            patch.object(core, "_gpu_leases", {}),
            patch.object(core, "DATA_DIR", str(self.root)),
            patch.object(core, "acquire_gpu_lock", return_value=None),
            patch.object(preparer_router, "UPLOADS_DIR", str(self.uploads)),
            patch.object(preparer_router, "PREPARER_OUTPUT_DIR", str(self.root)),
            patch.object(preparer_router, "ensure_preparer_can_start", AsyncMock(return_value=sys.executable)),
            patch.object(preparer_router, "_get_preparer_path_error", return_value=None),
            patch.object(preparer_router, "check_disk_space", return_value=(True, 100)),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_preparer_source_picker_accepts_epub_txt_and_md(self):
        finder = _InputFinder("prep-source-file")
        finder.feed((STATIC / "index.html").read_text(encoding="utf-8"))
        self.assertIsNotNone(finder.attrs, "prep-source-file input not found in index.html")
        accepted = [token.strip().lower() for token in finder.attrs.get("accept", "").split(",") if token.strip()]
        self.assertEqual([".epub", ".txt", ".md"], accepted)

    def test_preparer_start_returns_keyed_app_errors_matching_alignment_messages(self):
        api = FastAPI()
        api.include_router(preparer_router.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        config = json.dumps({"model": "model.gguf", "audio_filename": "book.wav"})

        # Pin alignment messages against router AppError messages so the two cannot drift.
        with self.assertRaises(alignment.SourceFileRefusal) as ext_err:
            alignment.get_source_extension("book.pdf")
        bad_txt = self.root / "bad.txt"
        bad_txt.write_bytes(PDF_BYTES)
        with self.assertRaises(alignment.SourceFileRefusal) as decode_err:
            alignment.load_text_source(str(bad_txt))

        with TestClient(api) as client:
            resp_fmt = client.post(
                "/api/preparer/start",
                data={"config_json": config},
                files={
                    "audio_file": ("book.wav", b"audio", "audio/wav"),
                    "source_file": ("book.pdf", PDF_BYTES, "application/pdf"),
                },
            )
            self.assertEqual(400, resp_fmt.status_code, resp_fmt.text)
            body_fmt = resp_fmt.json()
            self.assertEqual(UNSUPPORTED_FORMAT_KEY, body_fmt.get("message_key"))
            self.assertEqual(str(ext_err.exception), body_fmt.get("detail"))
            self.assertEqual(UNSUPPORTED_FORMAT_ENGLISH, body_fmt.get("detail"))

            resp_txt = client.post(
                "/api/preparer/start",
                data={"config_json": config},
                files={
                    "audio_file": ("book.wav", b"audio", "audio/wav"),
                    "source_file": ("book.txt", PDF_BYTES, "text/plain"),
                },
            )
            self.assertEqual(400, resp_txt.status_code, resp_txt.text)
            body_txt = resp_txt.json()
            self.assertEqual(UNREADABLE_TEXT_KEY, body_txt.get("message_key"))
            self.assertEqual(str(decode_err.exception), body_txt.get("detail"))
            self.assertEqual(UNREADABLE_TEXT_ENGLISH, body_txt.get("detail"))

    def test_preparer_source_refusal_keys_exist_and_translate_in_all_four_catalogs(self):
        en = json.loads((I18N / "ui.en.json").read_text(encoding="utf-8"))
        self.assertEqual(UNSUPPORTED_FORMAT_ENGLISH, en.get(UNSUPPORTED_FORMAT_KEY))
        self.assertEqual(UNREADABLE_TEXT_ENGLISH, en.get(UNREADABLE_TEXT_KEY))

        catalogs = {}
        for locale in LOCALES:
            payload = json.loads((I18N / f"ui.{locale}.json").read_text(encoding="utf-8"))
            catalogs[locale] = payload
            for key, english in (
                (UNSUPPORTED_FORMAT_KEY, UNSUPPORTED_FORMAT_ENGLISH),
                (UNREADABLE_TEXT_KEY, UNREADABLE_TEXT_ENGLISH),
            ):
                with self.subTest(locale=locale, key=key):
                    self.assertIn(key, payload)
                    translated = payload[key]
                    self.assertTrue(translated.strip())
                    self.assertNotEqual(english, translated)
            for ext in (".epub", ".txt", ".md"):
                self.assertIn(ext, payload[UNSUPPORTED_FORMAT_KEY], (locale, ext))
            self.assertIn("UTF-8", payload[UNREADABLE_TEXT_KEY], locale)
            if locale == "zh-CN":
                self.assertNotIn("「", payload[UNSUPPORTED_FORMAT_KEY])
                self.assertNotIn("「", payload[UNREADABLE_TEXT_KEY])

        # Verify app-i18n.js resolves both keys in Node for all three translated locales and English.
        js_lines = [
            DOM_FIXTURE,
            "document.documentElement = new Element('html');",
            f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / 'js' / 'app-i18n.js'))}, 'utf8'), context);",
        ]
        for locale in LOCALES:
            msgs = {k: catalogs[locale][k] for k in (UNSUPPORTED_FORMAT_KEY, UNREADABLE_TEXT_KEY)}
            payload = {"meta": {"review_status": {"all": "machine-draft", "safety": "not-reviewed"}}, "messages": msgs}
            js_lines.append(
                f"vm.runInContext('uiCatalogs.set(' + {json.dumps(json.dumps(locale))} + ',' + {json.dumps(json.dumps(payload))} + ')', context);"
            )
        js_lines.append(f"""
const results = {{}};
for (const locale of ['zh-CN', 'ja', 'es-419', 'en']) {{
  context.applyUiLocale(locale);
  results[locale] = [
    context.t({json.dumps(UNSUPPORTED_FORMAT_KEY)}, {json.dumps(UNSUPPORTED_FORMAT_ENGLISH)}),
    context.t({json.dumps(UNREADABLE_TEXT_KEY)}, {json.dumps(UNREADABLE_TEXT_ENGLISH)}),
  ];
}}
console.log(JSON.stringify(results));
""")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write("\n".join(js_lines))
            script_path = Path(handle.name)
        try:
            run = subprocess.run(["node", str(script_path)], capture_output=True, text=True, encoding="utf-8", timeout=20)
        finally:
            script_path.unlink(missing_ok=True)
        self.assertEqual(0, run.returncode, run.stdout + run.stderr)
        rendered = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual([UNSUPPORTED_FORMAT_ENGLISH, UNREADABLE_TEXT_ENGLISH], rendered["en"])
        for locale in LOCALES:
            self.assertEqual(
                [catalogs[locale][UNSUPPORTED_FORMAT_KEY], catalogs[locale][UNREADABLE_TEXT_KEY]],
                rendered[locale],
            )


class PreparerRequirementsFtfyPinTests(unittest.TestCase):
    def test_requirements_preparer_pins_ftfy_matching_app_requirements(self):
        for python_version in ("3.10", "3.12", "3.13", "3.14"):
            with self.subTest(python=python_version):
                app_pins = _parse_requirements(ROOT / "app" / "requirements.txt", python_version)
                prep_pins = _parse_requirements(ROOT / "requirements-preparer.txt", python_version)
                self.assertIn("ftfy", app_pins)
                self.assertTrue(app_pins["ftfy"].startswith("=="), app_pins["ftfy"])
                self.assertEqual(app_pins["ftfy"], prep_pins.get("ftfy"))


if __name__ == "__main__":
    unittest.main()
