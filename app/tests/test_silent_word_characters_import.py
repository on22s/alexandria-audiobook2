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
        env.pop("PYTHONOPTIMIZE", None)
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

    def test_mixed_imports_share_the_registry_and_windows_wrappers(self):
        probe = """
import importlib, os, pathlib, sys
from types import SimpleNamespace
import app

calls = ('stat', 'lstat', 'fstat')
sys.path.append('app')
order = ('app.', '') if sys.argv[1] == 'package' else ('', 'app.')
import_finders = sys.meta_path[:]
names = ('silent_word_characters', 'loaded_module_code', 'windows_file_identity')
# Exercise real wrapper installation without requiring Windows birth times.
rule = importlib.import_module(order[0] + 'windows_file_identity')
rule.sys = SimpleNamespace(platform='win32', version_info=(3, 14, 8))
rule.get_kept_stat_result = lambda info: info
first = [importlib.import_module(order[0] + name) for name in names]
first_calls = [getattr(os, name) for name in calls]
assert all(type(call).__name__ == '_KeptCall' for call in first_calls)
second = [importlib.import_module(order[1] + name) for name in names]
assert sys.meta_path[1:] == import_finders
assert all(sys.meta_path[0].find_spec(name) is None for name in names)
assert all(left is right for left, right in zip(first, second, strict=True))
assert all(getattr(os, name) is call for name, call in zip(calls, first_calls, strict=True))
source = pathlib.Path(first[0].__file__).read_bytes()
for prefix in order:
    assert first[1].get_loaded_module_source(prefix + names[0]) == source
sys.modules['unregistered'] = first[0]
assert first[1].get_loaded_module_source('unregistered') is None
del sys.modules[names[0]]
assert first[1].get_loaded_module_source('app.' + names[0]) is None
"""
        for first in ("package", "flat"):
            with self.subTest(first=first):
                self.run_python("-c", probe, first)

    def test_simultaneous_imports_share_all_three_modules(self):
        self.run_python("-c", """
import app
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import sys
from threading import Barrier

sys.path.append('app')
start = Barrier(2)
def load(name):
    start.wait()
    return import_module(name)

with ThreadPoolExecutor(2) as pool:
    flat, package = pool.map(load, ('silent_word_characters', 'app.silent_word_characters'))
assert flat is package
for name in ('loaded_module_code', 'windows_file_identity'):
    assert sys.modules[name] is sys.modules['app.' + name]
""")

    def test_package_import_refuses_a_cached_unrelated_flat_module(self):
        probe = """
import sys
from types import ModuleType

import_finders = sys.meta_path[:]
impostor = ModuleType(sys.argv[1])
sys.modules[impostor.__name__] = impostor
try:
    import app.silent_word_characters
except ImportError as error:
    assert error.name == 'app.' + impostor.__name__
    assert sys.modules[impostor.__name__] is impostor
    assert 'app.silent_word_characters' not in sys.modules
    loaded = [name for name in ('loaded_module_code', 'windows_file_identity')
              if 'app.' + name in sys.modules]
    if loaded:
        assert sys.meta_path[1:] == import_finders
        assert sys.meta_path[0].find_spec(impostor.__name__, target=impostor) is None
        for name in loaded:
            assert sys.meta_path[0].find_spec(name) is None
            assert sys.meta_path[0].find_spec(name, target=sys.modules[name]) is not None
    else:
        assert sys.meta_path == import_finders
else:
    raise AssertionError('Accepted an unrelated module')
"""
        for name in ("silent_word_characters", "loaded_module_code", "windows_file_identity"):
            with self.subTest(name=name):
                self.run_python("-c", probe, name)

    def test_reloading_package_helpers_keeps_sources_and_windows_wrappers(self):
        probe = """
from importlib import import_module, reload
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from alexandria_alignment import get_source_word_lists
from app import loaded_module_code, silent_word_characters, windows_file_identity

modules = (windows_file_identity, loaded_module_code, silent_word_characters)
sources = {module: module.__file__ for module in modules}
source = Path(sources[silent_word_characters]).read_bytes()
error_class = loaded_module_code.LoadedCodeIdentityUnavailable
lock = windows_file_identity._KEEP_LOCK
text = 'A lan\\u00adtern glows.'
assert get_source_word_lists(text)[1] == ['a', 'lantern', 'glows']

def simulate_windows():
    windows_file_identity.sys = SimpleNamespace(platform='win32', version_info=(3, 14, 8))
    windows_file_identity.get_kept_stat_result = lambda info: info
    windows_file_identity.ensure_windows_file_identity()

simulate_windows()
calls = (os.stat, os.lstat, os.fstat)
with TemporaryDirectory() as folder:
    for module in modules:
        Path(folder, module.__name__ + '.py').write_text('raise AssertionError("wrong source")\\n')
    if sys.argv[1] == 'shadow':
        sys.path.insert(0, folder)
    for module in modules:
        assert reload(module) is module
        if module is windows_file_identity:
            assert module._KEEP_LOCK is lock
            simulate_windows()
        for name in ('silent_word_characters', 'app.silent_word_characters'):
            assert loaded_module_code.get_loaded_module_source(name) == source
        assert module.__file__ == sources[module]
        assert import_module('app.' + module.__name__) is import_module(module.__name__) is module
    assert loaded_module_code.LoadedCodeIdentityUnavailable is error_class
    assert (os.stat, os.lstat, os.fstat) == calls
    assert get_source_word_lists(text)[1] == ['a', 'lantern', 'glows']
"""
        for mode in ("root", "shadow"):
            with self.subTest(mode=mode):
                self.run_python("-c", probe, mode)

    def test_reimporting_an_alias_keeps_one_finder_and_ignores_other_modules(self):
        self.run_python("-c", """
from importlib import import_module, reload
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

key = 'app.silent_word_characters'
words = import_module(key)
finders = sys.meta_path[:]
reload(import_module('app._local_flat_module'))
for _ in range(3):
    del sys.modules[key]
    assert import_module(key) is words
    assert reload(words) is words
    assert sys.meta_path == finders

# An unrelated flat module with the same name still owns its own reload.
with TemporaryDirectory() as folder:
    sys.path.insert(0, folder)
    Path(folder, 'silent_word_characters.py').write_text('LOCAL_VALUE = 42', encoding='utf-8')
    del sys.modules['silent_word_characters']
    other = import_module('silent_word_characters')
    assert other is not words and other.LOCAL_VALUE == 42
    del other.LOCAL_VALUE
    assert reload(other).LOCAL_VALUE == 42
""")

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
