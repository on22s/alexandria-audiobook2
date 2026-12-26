"""Exercise the root comparison script and the app in fresh interpreters (#4072)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class SilentWordImportTests(unittest.TestCase):
    def run_python(self, *args, cwd=ROOT, answer=""):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-S", *args], cwd=cwd, env=env, input=answer,
                                capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)
        return result.stdout.strip()

    def test_both_import_modes_register_the_same_code_and_source(self):
        probe = """
from importlib import import_module
from pathlib import Path
import sys

words = import_module(sys.argv[1] + 'silent_word_characters')
loaded = import_module(sys.argv[1] + 'loaded_module_code')
print(loaded.get_loaded_module_source(words.__name__) == Path(words.__file__).read_bytes())
print(words._LOADED_RECOVERY_CODE_SHA256)
"""
        flat = self.run_python("-c", probe, "", cwd=ROOT / "app")
        package = self.run_python("-c", probe, "app.")
        self.assertRegex(flat, r"^True\n[0-9a-f]{64}$")
        self.assertEqual(flat, package)

    def test_broken_package_imports_cannot_pick_up_flat_helpers(self):
        probe = """
import app
import sys

sys.path.append('app')
sys.modules[sys.argv[1]] = None
try:
    import app.silent_word_characters
except ModuleNotFoundError as error:
    print(error.name)
"""
        for helper in ("app.loaded_module_code", "app.windows_file_identity"):
            with self.subTest(helper=helper):
                self.assertEqual(helper, self.run_python("-c", probe, helper))

    def test_compare_writes_the_accepted_source_without_pythonpath(self):
        with tempfile.TemporaryDirectory() as folder:
            metadata = Path(folder, "metadata.jsonl")
            source = Path(folder, "source.txt")
            output = Path(folder, "corrected.jsonl")
            metadata.write_text('{"text":"a bright lantern lit the square"}\n', encoding="utf-8")
            source.write_text("A bright lan\u00adtern lit the square.", encoding="utf-8")
            self.run_python("alexandria_compare.py", "--jsonl", metadata, "--source", source,
                            "--output", output, "--no-auto-anchor", "--review-all", answer="a\n")
            self.assertEqual("A bright lan\u00adtern lit the square.",
                             json.loads(output.read_text(encoding="utf-8"))["text"])
