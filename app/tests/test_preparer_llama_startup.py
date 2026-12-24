"""Tests for graceful startup when llama_cpp is installed but cannot load (#3819)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from routers import voicelab

ROOT = Path(__file__).resolve().parents[2]
PREPARER_SCRIPT = ROOT / "alexandria_preparer_rocm_compatible.py"
VOICE_LAB_DIR = ROOT / "tools" / "voice_lab"


def _write_llama_stub(directory: Path, body: str) -> Path:
    pkg = directory / "llama_cpp"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(body, encoding="utf-8")
    return pkg


def _write_torch_stub(directory: Path) -> None:
    (directory / "torch.py").write_text(
        "import types\n"
        "__version__ = 'synthetic'\n"
        "version = types.SimpleNamespace(hip=None)\n"
        "cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)\n"
        "backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))\n",
        encoding="utf-8",
    )


class PreparerLlamaStartupTests(unittest.TestCase):
    def test_preparer_starts_and_logs_reason_when_llama_cpp_cannot_load(self):
        for exc_name in ("RuntimeError", "OSError", "AttributeError"):
            with self.subTest(exc_name=exc_name), tempfile.TemporaryDirectory() as tmp:
                stub_root = Path(tmp)
                _write_llama_stub(
                    stub_root,
                    f"raise {exc_name}('Failed to load shared library libggml-hip.so')\n",
                )
                env = {
                    **os.environ,
                    "PYTHONPATH": str(stub_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                }
                help_run = subprocess.run(
                    [sys.executable, str(PREPARER_SCRIPT), "--help"],
                    env=env, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(0, help_run.returncode, help_run.stdout + help_run.stderr)
                self.assertIn("--audio", help_run.stdout)

                check_code = (
                    f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                    "import alexandria_preparer_rocm_compatible as p; "
                    "assert p.LLAMA_CPP_AVAILABLE is False; "
                    "assert p.Llama is None; "
                    f"assert {exc_name!r} in (p._LLAMA_CPP_LOAD_ERROR or '')"
                )
                import_run = subprocess.run(
                    [sys.executable, "-c", check_code],
                    env=env, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(0, import_run.returncode, import_run.stdout + import_run.stderr)
                self.assertIn("failed to load", import_run.stdout + import_run.stderr)
                self.assertIn(exc_name, import_run.stdout + import_run.stderr)

    def test_voice_profiler_preflight_reports_runtime_load_error_without_traceback(self):
        for exc_name in ("RuntimeError", "OSError"):
            with self.subTest(exc_name=exc_name), tempfile.TemporaryDirectory() as tmp:
                stub_root = Path(tmp)
                _write_llama_stub(
                    stub_root,
                    f"raise {exc_name}('Failed to load shared library')\n",
                )
                manifest = stub_root / "manifest.json"
                manifest.write_text("[]", encoding="utf-8")
                model = stub_root / "model.gguf"
                model.write_bytes(b"fixture")
                output = stub_root / "out.csv"
                code = (
                    f"import json, sys; sys.path.insert(0, {str(VOICE_LAB_DIR)!r}); "
                    "import voice_profiler as vp; vp.DEPENDENCY_ERROR = None; "
                    f"print(json.dumps(vp.run_preflight({str(manifest)!r}, {str(model)!r}, {str(output)!r}, [])))"
                )
                env = {
                    **os.environ,
                    "PYTHONPATH": str(stub_root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                }
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertIn(f"llama_cpp unavailable: {exc_name}", result.stdout)

    def test_voicelab_probe_distinguishes_broken_from_loadable_llama_cpp(self):
        cases = (
            ("runtime_error", "raise RuntimeError('Failed to load shared library')\n", False),
            ("os_error", "raise OSError('missing libggml')\n", False),
            # These must not hide the Torch report: most stages don't use llama_cpp.
            ("missing_symbol", "raise AttributeError('undefined symbol: llama_new')\n", False),
            ("crash", "import os\nos.abort()\n", False),
            ("prints_at_exit", "import atexit\natexit.register(print, 'bye')\nclass Llama: pass\n", True),
            ("loadable", "class Llama: pass\n", True),
        )
        for label, body, expected in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                stub_root = Path(tmp)
                _write_torch_stub(stub_root)
                _write_llama_stub(stub_root, body)
                path = str(stub_root) + os.pathsep + os.environ.get("PYTHONPATH", "")
                with patch.dict(os.environ, {"PYTHONPATH": path}):
                    report = voicelab._probe_voicelab_interpreter(sys.executable, "cpu")
                self.assertEqual("synthetic", report.get("torch"), report)
                self.assertIs(expected, report.get("deps", {}).get("llama_cpp"), report)


if __name__ == "__main__":
    unittest.main()
