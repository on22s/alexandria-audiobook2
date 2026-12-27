"""G4 startup isolation and lazy Transformers probe tests for the preparer."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREPARER_SCRIPT = ROOT / "alexandria_preparer_rocm_compatible.py"


def _run_fresh(code: str, extra_pythonpath: Path | None = None, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    py_paths = [str(ROOT), str(ROOT / "app")]
    if extra_pythonpath is not None:
        py_paths.insert(0, str(extra_pythonpath))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env.pop("PYTHONOPTIMIZE", None)
    cmd = [sys.executable, *(args or ["-c", code])]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


class PreparerTransformersLazyTests(unittest.TestCase):
    def test_g4_import_and_help_skip_torch_transformers_and_probe(self):
        probe = """
import json, sys
import alexandria_preparer_rocm_compatible as preparer

assert 'TRANSFORMERS_WHISPER_AVAILABLE' in dir(preparer)
assert 'pipeline' in dir(preparer)
assert not hasattr(preparer, 'nonexistent_probe_attr')
print(json.dumps({
    'torch': 'torch' in sys.modules,
    'transformers': 'transformers' in sys.modules,
    'probe': '_preparer_transformers_probe' in sys.modules,
    'flag_in_dict': 'TRANSFORMERS_WHISPER_AVAILABLE' in preparer.__dict__,
    'pipeline_in_dict': 'pipeline' in preparer.__dict__,
}))
"""
        done = _run_fresh(probe)
        self.assertEqual(0, done.returncode, done.stderr)
        data = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(
            {
                "torch": False,
                "transformers": False,
                "probe": False,
                "flag_in_dict": False,
                "pipeline_in_dict": False,
            },
            data,
        )

        help_run = _run_fresh("", args=[str(PREPARER_SCRIPT), "--help"])
        self.assertEqual(0, help_run.returncode, help_run.stdout + help_run.stderr)
        self.assertIn("--audio", help_run.stdout)

    def test_real_import_probe_reports_available_missing_and_broken_installs(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub_dir = Path(tmp)
            # Case 1: valid transformers with pipeline; verify llama_cpp loads before transformers.
            order_log = stub_dir / "order.txt"
            llama_pkg = stub_dir / "llama_cpp"
            llama_pkg.mkdir()
            (llama_pkg / "__init__.py").write_text(
                f"open({str(order_log)!r}, 'a', encoding='utf-8').write('llama_cpp\\n')\n"
                "class Llama:\n    pass\n",
                encoding="utf-8",
            )
            tf_pkg = stub_dir / "transformers"
            tf_pkg.mkdir()
            (tf_pkg / "__init__.py").write_text(
                f"open({str(order_log)!r}, 'a', encoding='utf-8').write('transformers\\n')\n"
                "def pipeline(*args, **kwargs):\n    return ('stub', args, kwargs)\n",
                encoding="utf-8",
            )
            code_ok = """
import json, sys
import alexandria_preparer_rocm_compatible as preparer
before = 'transformers' in sys.modules
flag = preparer.TRANSFORMERS_WHISPER_AVAILABLE
pipe = preparer.pipeline
assert pipe('asr') == ('stub', ('asr',), {})
print(json.dumps({
    'before': before,
    'flag': flag,
    'flag_in_dict': 'TRANSFORMERS_WHISPER_AVAILABLE' in preparer.__dict__,
    'pipeline_in_dict': 'pipeline' in preparer.__dict__,
}))
"""
            res_ok = _run_fresh(code_ok, extra_pythonpath=stub_dir)
            self.assertEqual(0, res_ok.returncode, res_ok.stdout + res_ok.stderr)
            self.assertEqual(
                {"before": False, "flag": True, "flag_in_dict": False, "pipeline_in_dict": False},
                json.loads(res_ok.stdout.strip().splitlines()[-1]),
            )
            self.assertEqual(["llama_cpp", "transformers"], order_log.read_text(encoding="utf-8").splitlines())

            # Case 2: ImportError returns False and keeps pipeline absent.
            (tf_pkg / "__init__.py").write_text("raise ImportError('missing backend dep')\n", encoding="utf-8")
            code_missing = """
import json
import alexandria_preparer_rocm_compatible as preparer
flag = preparer.TRANSFORMERS_WHISPER_AVAILABLE
has_pipe = hasattr(preparer, 'pipeline')
print(json.dumps({'flag': flag, 'has_pipe': has_pipe}))
"""
            res_missing = _run_fresh(code_missing, extra_pythonpath=stub_dir)
            self.assertEqual(0, res_missing.returncode, res_missing.stdout + res_missing.stderr)
            self.assertEqual({"flag": False, "has_pipe": False}, json.loads(res_missing.stdout.strip().splitlines()[-1]))

            # Case 3: non-ImportError (broken native install) does not crash import and propagates on first check.
            (tf_pkg / "__init__.py").write_text("raise RuntimeError('broken native lib')\n", encoding="utf-8")
            code_broken = """
import sys
import alexandria_preparer_rocm_compatible as preparer
assert 'transformers' not in sys.modules
try:
    _ = preparer.TRANSFORMERS_WHISPER_AVAILABLE
except RuntimeError as exc:
    assert 'broken native lib' in str(exc)
    print('PROPAGATED')
else:
    raise AssertionError('expected RuntimeError')
"""
            res_broken = _run_fresh(code_broken, extra_pythonpath=stub_dir)
            self.assertEqual(0, res_broken.returncode, res_broken.stdout + res_broken.stderr)
            self.assertIn("PROPAGATED", res_broken.stdout)

    def test_spec_loaded_module_reads_own_globals_without_loading_probe(self):
        code = """
import importlib, importlib.util, json, sys
from pathlib import Path
from unittest.mock import patch

root = Path.cwd()
spec = importlib.util.spec_from_file_location('isolated_preparer_copy', root / 'alexandria_preparer_rocm_compatible.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert 'isolated_preparer_copy' not in sys.modules
import zanoba_preparer_runtime as rt
import zanoba_preparer_transcription as tr

rt.TRANSFORMERS_WHISPER_AVAILABLE = False
rt.WHISPER_CPP_AVAILABLE = False
rt.WHISPERX_AVAILABLE = False
message = mod.get_missing_speech_model_message('en')
assert message and 'No speech model is installed' in message
assert '_preparer_transformers_probe' not in sys.modules
assert 'transformers' not in sys.modules

called = []
def fake_wav2vec2(*args, **kwargs):
    called.append('wav2vec2')
    raise RuntimeError('wav2vec2 boom')

def fake_whisper_cpp(*args, **kwargs):
    called.append('whisper_cpp')
    return ([{'word': 'ok', 'start': 0.0, 'end': 0.5}], 'en')

import numpy as np
rt.TRANSFORMERS_WHISPER_AVAILABLE = True
with patch.object(tr, 'get_whisper_cpp_model', return_value='/tmp/model.bin'), \\
     patch.object(tr, 'transcribe_with_wav2vec2', side_effect=fake_wav2vec2), \\
     patch.object(tr, 'transcribe_with_whisper_cpp', side_effect=fake_whisper_cpp):
    words, lang = mod.choose_and_transcribe(np.zeros(16000, np.float32), 'cpu', 'en')
assert called == ['wav2vec2', 'whisper_cpp'], called
assert lang == 'en' and words[0]['word'] == 'ok'
assert '_preparer_transformers_probe' not in sys.modules
print(json.dumps({'ok': True}))
"""
        done = _run_fresh(code)
        self.assertEqual(0, done.returncode, done.stderr)
        self.assertEqual({"ok": True}, json.loads(done.stdout.strip().splitlines()[-1]))

    def test_reload_keeps_cached_transformers_probe_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub_dir = Path(tmp)
            tf_pkg = stub_dir / "transformers"
            tf_pkg.mkdir()
            (tf_pkg / "__init__.py").write_text(
                "def pipeline(*args, **kwargs):\n    return 'first'\n",
                encoding="utf-8",
            )
            code = """
import importlib, json, sys
import alexandria_preparer_rocm_compatible as preparer
assert preparer.TRANSFORMERS_WHISPER_AVAILABLE is True
probe_before = sys.modules['_preparer_transformers_probe']
importlib.reload(preparer)
assert sys.modules['_preparer_transformers_probe'] is probe_before
assert preparer.TRANSFORMERS_WHISPER_AVAILABLE is True
assert preparer.pipeline() == 'first'
print(json.dumps({'ok': True}))
"""
            done = _run_fresh(code, extra_pythonpath=stub_dir)
            self.assertEqual(0, done.returncode, done.stdout + done.stderr)
            self.assertEqual({"ok": True}, json.loads(done.stdout.strip().splitlines()[-1]))

