"""Compile librosa's functions in one process, before the app uses this environment (#3685).

numba compiles them at their first use and saves the result beside librosa. It
takes no lock. Two processes that do this together can save files that do not
belong together, and every later pitch analysis then crashes. The installer
runs this file, so the app finds a complete set.

The work runs in a child process, because a broken file ends the process that
reads it. When the child fails, a second one ignores the saved files and writes
them again. A failure here never stops the install. Pinokio stops a step whose
output holds "error:" or "errno ", so this file prints neither.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from subprocess_ownership import run_owned_capture

TIMEOUT_SECONDS = 900

# numba compiles some functions at the import, for every number type, and the
# others at their first call. These calls reach every one that the app uses.
WORK = """
import librosa, librosa.beat, librosa.sequence, numpy
for dtype in ("float32", "float64"):
    tone = numpy.sin(numpy.arange(22050) * 2 * numpy.pi * 220 / 22050).astype(dtype)
    librosa.pyin(tone, fmin=50, fmax=400, sr=22050)
    librosa.onset.onset_detect(y=tone, sr=22050)
    librosa.effects.time_stretch(tone, rate=1.1)
"""

# numba then finds no saved function, compiles each one, and writes its file again. An index that it cannot read counts as empty.
REBUILD = """
from numba.core.caching import IndexDataCacheFile
load_index = IndexDataCacheFile._load_index
def get_index(self):
    try:
        return load_index(self)
    except Exception:
        return {}
IndexDataCacheFile._load_index = get_index
IndexDataCacheFile.load = lambda self, key: None
"""


def run_work(code):
    """Run code in a child process. Return None, or a short text that says how it failed."""
    try:
        result = run_owned_capture([sys.executable, "-c", code], timeout=TIMEOUT_SECONDS,
                                   text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return f"no answer after {TIMEOUT_SECONDS} seconds"
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        return f"{type(error).__name__} {error}"
    if result.returncode == 0:
        return None
    return " ".join([f"exit code {result.returncode}", *result.stderr.strip().splitlines()[-1:]])


def prepare_librosa_cache():
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print("Preparing librosa. After a new install this can take a few minutes.", flush=True)
    failure = run_work(WORK)
    if failure:
        print("The saved librosa functions do not work. Making them again.", flush=True)
        failure = run_work(REBUILD + WORK) or run_work(WORK)
    if failure:
        detail = re.sub(r"(?i)(error|errno)[: ]", r"\1, ", re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", failure))
        # Outside an environment sys.prefix is the computer's own Python. Never tell the user to delete that.
        folder = sys.prefix if sys.prefix != sys.base_prefix else "the environment folder"
        print(f"librosa could not be prepared ({detail}). The install continues. Voice Lab and unison voices may "
              f"stop while they run. If they do, click Update. If that does not help, delete {folder} and click Install or Reinstall.")
    else:
        print("librosa is ready.")


if __name__ == "__main__":
    prepare_librosa_cache()
