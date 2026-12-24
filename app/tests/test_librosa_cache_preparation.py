"""The installer compiles librosa's functions in one process, so that two later ones cannot break them (#3685)."""
import contextlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import librosa
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import prepare_librosa_cache as preparation

# librosa 1.1.0 replaced pitch._pi_wrapper with NumPy/SciPy and renamed
# utils.__peak_pick to utils.__peak_pick_greedy, cutting compiled cache files
# from >60 to 29 while still caching the remaining numba functions used by the app.
_IS_LIBROSA_V1 = Version(librosa.__version__) >= Version("1.0")
MIN_CACHE_FILES = 25 if _IS_LIBROSA_V1 else 60
CHECKED_FUNCTIONS = (
    ("filters.__window_ss_fill", "utils.__peak_pick_greedy", "utils._cabs2",
     "utils._localmin", "spectrum.__overlap_add")
    if _IS_LIBROSA_V1 else
    ("pitch._pi_wrapper", "utils.__peak_pick", "utils._cabs2", "spectrum.__overlap_add")
)
PRIMARY_FUNCTION = "utils.__peak_pick_greedy" if _IS_LIBROSA_V1 else "pitch._pi_wrapper"

# The calls in voice_acoustics.py, voice_analysis.py and tts.mix_to_unison, for both number types.
APP_WORK = """
import librosa, numpy
from voice_acoustics import get_profiler_acoustic_operations
for dtype in ("float32", "float64"):
    tone = numpy.sin(numpy.arange(32000) / 20).astype(dtype)
    for operation in get_profiler_acoustic_operations(tone, 16000).values():
        operation()
    librosa.pyin(tone, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=16000)
    librosa.effects.time_stretch(librosa.resample(tone, orig_sr=24000, target_sr=16000), rate=0.8)
"""


def get_index_sizes(folder):
    """Return {function: number of saved versions} from numba's index files."""
    sizes = {}
    for path in Path(folder).rglob("*.nbi"):
        with open(path, "rb") as file:
            pickle.load(file)
            sizes[path.name] = len(pickle.loads(file.read())[1])
    return sizes


def get_file_contents(folder):
    return {path.name: path.read_bytes() for path in Path(folder).rglob("*.nb?")}


def break_function(folder, name):
    """Give every saved version of one function the code of another version, as the race does.

    numba saves some functions twice, the second time as "guf-". One good copy hides a broken one.
    """
    for copy in (name, f"guf-{name}"):
        files = sorted(Path(folder).rglob(f"{copy}-*.nbc"))
        contents = [path.read_bytes() for path in files]
        for path, content in zip(files, contents[1:] + contents[:1], strict=True):
            path.write_bytes(content)


class LibrosaCachePreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.healthy = cls.folder / "healthy"
        cls.output = cls.run_python(cls.healthy, str(ROOT / "tools" / "prepare_librosa_cache.py"))

    @staticmethod
    def run_python(cache, *arguments):
        app_path = str(ROOT / "app")
        existing = os.environ.get("PYTHONPATH", "")
        pythonpath = f"{existing}{os.pathsep}{app_path}" if existing else app_path
        environment = dict(os.environ, NUMBA_CACHE_DIR=str(cache), PYTHONPATH=pythonpath)
        result = subprocess.run([sys.executable, *arguments], env=environment, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=600)
        return result.returncode, result.stdout

    def get_copy(self, name):
        shutil.copytree(self.healthy, self.folder / name)
        return self.folder / name

    def test_the_app_finds_every_function_already_compiled(self):
        self.assertEqual(0, self.output[0], self.output[1])
        self.assertTrue(self.output[1].endswith("librosa is ready.\n"), self.output[1])
        self.assertNotIn("again", self.output[1])
        before = get_file_contents(self.healthy)
        self.assertGreater(len(before), MIN_CACHE_FILES)
        code, output = self.run_python(self.healthy, "-c", APP_WORK)
        self.assertEqual(0, code, output)
        self.assertEqual(before, get_file_contents(self.healthy))

    def test_every_broken_function_is_noticed(self):
        for name in CHECKED_FUNCTIONS:
            with self.subTest(name=name):
                cache = self.get_copy(name)
                break_function(cache, name)
                with mock.patch.dict(os.environ, NUMBA_CACHE_DIR=str(cache)):
                    self.assertIsNotNone(preparation.run_work(preparation.WORK))

    def test_a_broken_cache_is_made_again(self):
        cache = self.get_copy("broken")
        break_function(cache, PRIMARY_FUNCTION)
        self.assertNotEqual(0, self.run_python(cache, "-c", APP_WORK)[0])
        code, output = self.run_python(cache, str(ROOT / "tools" / "prepare_librosa_cache.py"))
        self.assertEqual(0, code, output)
        self.assertIn("Making them again", output)
        self.assertTrue(output.endswith("librosa is ready.\n"), output)
        self.assertEqual(get_index_sizes(self.healthy), get_index_sizes(cache))
        code, output = self.run_python(cache, "-c", APP_WORK)
        self.assertEqual(0, code, output)

    def test_a_failure_lets_the_install_continue(self):
        # Pinokio stops a step whose output holds "error:" or "errno ", in any case.
        failures = {
            "missing": "import a_module_that_is_not_there",
            "system": "raise OSError(13, 'no access')",
            "crash": "import os; os.abort()",
        }
        for name, code in failures.items():
            with self.subTest(name=name), mock.patch.multiple(preparation, WORK=code, REBUILD=""):
                self.check_failure_text()
        for error in (OSError(2, "gone"), subprocess.TimeoutExpired("python", 1), RuntimeError("error: lost")):
            with self.subTest(error=error), mock.patch.object(preparation, "run_owned_capture", side_effect=error):
                self.check_failure_text()

    def test_an_index_that_cannot_be_read_is_made_again(self):
        cache = self.get_copy("unreadable")
        next(cache.rglob(f"{PRIMARY_FUNCTION}-*.nbi")).write_bytes(b"")
        self.assertNotEqual(0, self.run_python(cache, "-c", APP_WORK)[0])
        code, output = self.run_python(cache, str(ROOT / "tools" / "prepare_librosa_cache.py"))
        self.assertEqual(0, code, output)
        self.assertTrue(output.endswith("librosa is ready.\n"), output)
        code, output = self.run_python(cache, "-c", APP_WORK)
        self.assertEqual(0, code, output)

    def test_a_repair_that_changed_nothing_is_a_failure(self):
        # numba hides a file that Windows refuses to replace, so only another run shows it.
        with mock.patch.object(preparation, "run_work", side_effect=["broken", None, "broken"]):
            self.check_failure_text()

    def test_the_failure_message_fits_every_console_and_names_no_system_folder(self):
        console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with mock.patch.object(preparation, "run_work", return_value="broken"), \
                mock.patch.object(sys, "prefix", "/books/\u540d/env"), contextlib.redirect_stdout(console):
            preparation.prepare_librosa_cache()
        console.flush()
        self.assertIn(b"delete /books/\\u540d/env", console.buffer.getvalue())
        with mock.patch.object(preparation, "run_work", return_value="broken"), \
                mock.patch.object(sys, "prefix", sys.base_prefix), contextlib.redirect_stdout(io.StringIO()) as output:
            preparation.prepare_librosa_cache()
        self.assertNotIn(sys.base_prefix, output.getvalue())

    def test_a_timeout_and_colour_codes_keep_the_message_short_and_safe(self):
        late = subprocess.TimeoutExpired(["python", "-c", preparation.WORK], 900)
        with mock.patch.object(preparation, "run_owned_capture", side_effect=late):
            self.assertEqual("no answer after 900 seconds", preparation.run_work(preparation.WORK))
        with mock.patch.object(preparation, "run_work", return_value="\x1b[31mError\x1b[0m: the file is gone"):
            self.check_failure_text()

    def check_failure_text(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            preparation.prepare_librosa_cache()
        text = output.getvalue()
        self.assertIn("The install continues.", text)
        self.assertIn("click Update", text)
        self.assertNotIn("librosa is ready", text)
        self.assertNotRegex(text.replace("\n", ""), r"(?i)error:|errno ")


class LibrosaInstallStepTests(unittest.TestCase):
    def test_each_environment_with_librosa_gets_the_step_before_its_next_use(self):
        steps = json.loads(subprocess.check_output(
            ["node", "-p", "JSON.stringify(require('./install.js').run)"], cwd=ROOT, text=True))
        prepared = []
        for index, step in enumerate(steps):
            params = step.get("params", {})
            messages = params.get("message", "")
            messages = messages.split(" && ") if isinstance(messages, str) else messages
            files = [ROOT / params.get("path", "") / message.split(" -r ")[1] for message in messages if " -r " in message]
            if any(line.startswith("librosa=") for file in files for line in file.read_text(encoding="utf-8").splitlines()):
                environment = (Path(params.get("path", "")) / params["venv"]).as_posix()
                # Either the last command of the same step does it, or the next step.
                following, command = step, messages[-1]
                if " -r " in command:
                    following, command = steps[index + 1], steps[index + 1]["params"]["message"]
                target = following["params"]
                self.assertEqual(environment, (Path(target.get("path", "")) / target["venv"]).as_posix())
                self.assertEqual((ROOT / "tools/prepare_librosa_cache.py").resolve(),
                                 (ROOT / target.get("path", "") / command.removeprefix("python ")).resolve())
                self.assertEqual(step.get("when"), following.get("when"))
                prepared.append(environment)
        self.assertEqual(["app/env", "app/{{local.venv}}", "app/../preparer_env", "app/{{local.venv}}"], prepared)


if __name__ == "__main__":
    unittest.main()
