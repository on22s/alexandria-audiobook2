"""Redirected Windows output must not stop a CLI before it saves its results."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import tts_vram_benchmark as benchmark
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests import test_model_download_publication as publication
from tests.test_lora_evaluation import evaluation
from tests.test_support import apply_test_module_providers, write_test_serving_adapter
from tests.test_voicelab_pipeline_scripts import voice_profiler
from tests.voicelab_language_support import get_speaker_model_modules


ROOT = Path(__file__).resolve().parents[2]


class CliStdoutTests(unittest.TestCase):
    def test_compare_writes_corrected_rows_through_a_legacy_pipe(self):
        script = ROOT / "alexandria_compare.py"
        row = {"text": "Each yellow kite floats across the sky."}
        for encoding, cwd in (("cp1252", ROOT), ("cp932", None)):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp, "source.txt")
                source.write_text(row["text"], encoding="utf-8")
                metadata = Path(tmp, "metadata.jsonl")
                metadata.write_text(json.dumps(row) + "\n", encoding="utf-8")
                env = dict(os.environ, PYTHONIOENCODING=encoding, PYTHONUTF8="0")
                env.pop("PYTHONPATH", None)
                result = subprocess.run(
                    [sys.executable, str(script), "--source", str(source), "--jsonl", str(metadata)],
                    env=env, cwd=cwd or tmp, capture_output=True, stdin=subprocess.DEVNULL, timeout=30)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn("✓ Corrected JSONL written →".encode(encoding, "backslashreplace"), result.stdout)
                self.assertEqual(row, json.loads(Path(tmp, "metadata_corrected.jsonl").read_bytes()))

    def assert_cli_output(self, main, message, expected_code=0):
        for encoding in ("cp1252", "cp932", "utf-8", None):
            data = io.BytesIO()
            stream = (io.TextIOWrapper(data, encoding=encoding, write_through=True)
                      if encoding else io.StringIO())
            with self.subTest(encoding=encoding), stream, redirect_stdout(stream):
                self.assertEqual(expected_code, main())
                if isinstance(stream, io.StringIO):
                    self.assertIn(message, stream.getvalue())
                else:
                    self.assertEqual(encoding, stream.encoding)
                    self.assertIn(message.encode(stream.encoding, "backslashreplace"), data.getvalue())

    def test_evaluation_reports_the_adapter_and_saves_its_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp, "manifest.json")
            write_test_serving_adapter(Path(tmp, "voice声"))
            manifest.write_text(json.dumps([{"id": "voice声", "language": "auto", "dataset_language": "pl"}]),
                                encoding="utf-8")
            argv = ["evaluate_lora.py", "--manifest", str(manifest), "--models-dir", tmp,
                    "--config", str(Path(tmp, "config.json")), "--device", "cpu", "--overwrite"]
            with patch.object(sys, "argv", argv), apply_test_module_providers(get_speaker_model_modules()), \
                    patch.object(evaluation, "TTSEngine"):
                self.assert_cli_output(evaluation.main, "NOT TESTED voice声 — ")
            self.assertEqual("not_tested", json.loads(manifest.read_bytes())[0]["evaluation"]["status"])

    def test_profiler_reports_an_empty_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp, "manifest.json")
            manifest.write_bytes(b"[]")
            with patch.object(sys, "argv", ["voice_profiler.py", "--manifest", str(manifest), "--dry_run"]):
                self.assert_cli_output(voice_profiler.main, "0 adapters with zip_source — 0 to profile")

    def test_benchmark_prints_sweep_and_saves_utf8_summary(self):
        self.addCleanup(random.setstate, random.getstate())
        engine = Mock()
        engine.run_benchmark_batch.return_value = {"completed": [0], "failed": [], "peak_vram_gb": None}
        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark, "APP_DIR", tmp), \
                patch.object(sys, "argv", ["tts_vram_benchmark.py", "--sizes", "1", "--chunks", "1"]), \
                patch.object(benchmark, "load_app_config", return_value={}), \
                patch.object(benchmark, "gpu_name", return_value="Café"), \
                patch("tts.TTSEngine", return_value=engine), patch("torch.cuda.is_available", return_value=False), \
                patch("experiments.gpu_guard.acquire_gpu_lock"), patch("experiments.gpu_guard.release_gpu_lock"):
            self.assert_cli_output(benchmark.main, "→ done=1 fail=0", expected_code=None)
            self.assertIn("Café", Path(tmp, "benchmark_summary.txt").read_text(encoding="utf-8"))

    @given(detail=st.text(max_size=50), encoding=st.sampled_from(("cp1252", "cp932")))
    @example(detail="✓ voice声", encoding="cp1252")
    @example(detail="adapter — café", encoding="cp932")
    def test_download_reports_the_original_error_and_removes_staged_files(self, detail, encoding):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", sys.path.copy()):
            module = publication.ModelDownloadPublicationTests().load(Path(tmp))
            data = io.BytesIO()
            with io.TextIOWrapper(data, encoding=encoding, newline="") as stream, \
                    redirect_stdout(stream), redirect_stderr(io.StringIO()) as errors, \
                    patch.object(module, "snapshot_download", side_effect=OSError(detail)):
                self.assertEqual(1, module.download_model())
                stream.flush()
                self.assertIn(f"✗ ERROR: {detail}".encode(encoding, "backslashreplace"), data.getvalue())
                self.assertIn("OSError", errors.getvalue())
            self.assertEqual([], list(Path(tmp, "models").iterdir()))
