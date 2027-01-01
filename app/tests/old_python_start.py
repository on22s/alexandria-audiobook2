"""Start the app on the Python that runs this file. .github/workflows/old-python-start.yml uses Python 3.10.

    python -m tests.old_python_start modules   # everything that the app loads or starts can load; needs its packages
    python -m tests.old_python_start app       # app.py opens its page and stops; needs its packages
    python -m tests.old_python_start names     # the app uses nothing that this Python does not have; needs ty

This proves that the app starts, and nothing about the work it does then.
"""
import ast
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache, partial
import importlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.request import urlopen

import python_support

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
VERSION = "%d.%d" % sys.version_info[:2]
# test_python_support.py and ruff_checks.py say the same. Nothing here reads the clock.
OLD_PYTHON_PROMISE = (
    f"Up to and including {python_support.LAST_DAY_OF_OLDER_PYTHON}, every new version of the app must start on Python 3.10 and 3.11. "
    "The app tells its users that day. Take this change out, or write it so that Python 3.10 can run it. "
    "After that day, change or remove this check in the pull request that works through the list in "
    "https://github.com/on22s/alexandria-audiobook2/issues/3923. Only the owner, on22s, can move the day. ")
# The job installs most packages without an exact version, so a new release can stop it too.
NEW_RELEASE_HINT = (
    "If this pull request changes nothing of that kind, a package may have a new release. "
    "Compare the versions from uv pip freeze with those of the last green run. "
    "If the app only uses an optional package that this check does not install, name it in NOT_INSTALLED in app/tests/old_python_start.py.")
# What app/requirements.txt does not install on a Linux computer without a GPU. Any other missing package is an error.
NOT_INSTALLED = {
    "_winapi": "only Windows has it",
    "argostranslate": "the user adds it for translated editions",
    "bs4": "requirements-preparer.txt",
    "ebooklib": "requirements-preparer.txt",
    "gliner": "only for cast_list.py --gliner-audit",
    "intervaltree": "requirements-preparer.txt",
    "llama_cpp": "llama_cpp.js builds it for the GPU",
    "lxml": "requirements-preparer.txt, through EbookLib",
    "mlx": "requirements-mlx.txt, for a Mac",
    "mlx_audio": "requirements-mlx.txt, for a Mac",
    "msvcrt": "only Windows has it",
    "pyannote": "requirements-diarization.txt",
    "pyloudnorm": "optional loudness meter; app/chunk_outliers.py falls back to active RMS",
    "qwen_asr": "app/requirements-qwen.txt",
    "triton": "only PyTorch for a GPU has it",
    "whisperx": "the user adds it for the Preparer",
}
# The files that need one of these packages to load at all. The others need it only for a part of their work.
NOT_LOADED = {"llm_enricher.py"}
MISSING_NAMES = ("import-not-found", "missing-module-member", "missing-attribute", "unknown-argument", "unresolved-reference",
                 "missing-argument", "no-matching-overload")
# Python 3.12 can run each of these lines, and 3.10 cannot. Each rule above finds one of them. Python 3.11 can run two of them.
SAMPLE = """import tomllib  # 3.11
import itertools, pathlib, random, tempfile
from typing import override
def sample(path: pathlib.Path):
    itertools.batched([], 1)
    path.exists(follow_symlinks=False)
    ExceptionGroup  # 3.11
    random.expovariate()
    tempfile.TemporaryDirectory(delete=False)
"""
# Where the app looks for a module of its own, besides the folder of the file that needs it.
FOLDERS = ("app", ".", "tools/voice_lab")
PAGES = ("/", "/api/system/stats", "/api/config", "/api/scripts", "/api/voice_library")


def get_imports(file, guarded=True):
    """Return (statement, names) for each import in this file, also inside functions. A name can be a module or something in one.

    With guarded=False, leave out those in an if statement that asks for the version of Python.
    """
    # Callers compile these nodes. Keep the cached statements and their names private.
    return [(deepcopy(node), list(names)) for node, names, conditional in _get_imports(file.read_text(encoding="utf-8"))
            if guarded or not conditional]


@lru_cache(maxsize=1024)
def _get_imports(source):
    """Parse a source revision once for discovery and the unguarded startup check."""
    imports, conditional = [], set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.If) and "version_info" in ast.unparse(node.test):
            conditional.update(ast.walk(node))
        elif isinstance(node, ast.Import):
            imports.append((node, [alias.name for alias in node.names]))
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module != "__future__":
            imports.append((node, [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]))
    return [(node, names, node in conditional) for node, names in imports]


def get_own_files(names, file, files, root):
    """Return those of the files that can be behind these names in an import of this file."""
    return {path for name in names for folder in (*(root / folder for folder in FOLDERS), file.parent) for end in (".py", "/__init__.py")
            if (path := folder / (name.replace(".", "/") + end)) in files}


def get_app_files(root=ROOT):
    """Return app.py and every file that it imports or starts, itself or through another one of them.

    The app starts a file by its name. So a text in quotes that is the name of a file here counts: "train_lora.py".
    """
    files = {path for pattern in ("*.py", "app/*.py", "app/routers/*.py", "app/experiments/*.py", "tools/**/*.py")
             for path in root.glob(pattern)}
    found, left = set(), [root / "app/app.py"]
    while left:
        file = left.pop()
        if file not in found:
            found.add(file)
            left += (path for _, names in get_imports(file) for path in get_own_files(names, file, files, root))
            started = tuple("/" + name for name in re.findall(r"""["']([\w/]*\w\.py)["']""", file.read_text(encoding="utf-8")))
            left += (path for path in files if path.as_posix().endswith(started))
    return sorted(found)


def get_newer_names(files, root=ROOT):
    """Return each use of a name or an argument that the oldest supported Python has and this one does not.

    A use inside a function stops the app only when it gets there, so to load the file does not show it.
    """
    found = []
    with tempfile.TemporaryDirectory() as folder:
        sample = Path(folder, "sample.py")
        sample.write_text(SAMPLE, encoding="utf-8")
        for version in (VERSION, "%d.%d" % python_support.OLDEST_PYTHON):
            output = subprocess.run(
                ["ty", "check", "--exit-zero", "--output-format=concise", "--python-version", version, "--python-platform=all",
                 "--extra-search-path=app", "--ignore=all", *(f"--error={rule}" for rule in MISSING_NAMES), *files, sample],
                cwd=root, stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
            found.append({line for line in output.splitlines() if ": error[" in line})
    newer = sorted(found[0] - found[1])
    missed = [text for number, text in enumerate(SAMPLE.splitlines(), 1)
              if not text.startswith(("def ", "import itertools")) and not text.endswith(VERSION) and not any(f"{sample.name}:{number}:" in line for line in newer)]
    if missed:
        raise RuntimeError(f"ty did not find {missed}, so this check would miss such a use in the app: {output}")
    return [line for line in newer if sample.name not in line]


def load_modules(files, root=ROOT):
    """Load each file, and run each import of a package in it, also inside functions.

    An import behind a check of the Python version runs only while its file loads, so that the check decides. get_newer_names reads both sides.
    Return the files that need each package of NOT_INSTALLED. Any other error goes on, because its traceback says most.
    """
    skipped = defaultdict(set)
    sys.path[:0] = [str(root / folder) for folder in FOLDERS]
    for file in files:
        folder, name = file.parent, file.stem
        while (folder / "__init__.py").exists():
            folder, name = folder.parent, f"{folder.name}.{name}"
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
        imports = [compile(ast.Module([statement], []), file, "exec") for statement, names in get_imports(file, guarded=False)
                   if not get_own_files(names, file, files, root)]
        load_file = partial(importlib.import_module, name)
        for load in (load_file, *(partial(exec, code, {}) for code in imports)):
            try:
                load()
            except ModuleNotFoundError as error:
                package = (error.name or "").partition(".")[0]
                if package not in NOT_INSTALLED or (load is load_file and file.name not in NOT_LOADED):
                    raise
                skipped[package].add(file.name)
            except SystemExit as error:
                place = traceback.extract_tb(error.__traceback__)[-1]
                raise RuntimeError(f"{place.filename}, line {place.lineno}, stops the app while it loads: {error}") from error
    # The app can load a file in a way that get_app_files does not know. That must not go unseen.
    for module in list(sys.modules.values()):
        path = Path(vars(module).get("__file__") or "") if hasattr(module, "__dict__") else Path()
        if root in path.parents and not {Path(sys.prefix), root / "app/tests"} & {*path.parents} and path not in files:
            raise RuntimeError(f"The app loads {path}, and get_app_files does not find it")
    return skipped


def get_problems_of_running_app():
    """Start app.py with an empty data folder, read some pages, stop it like Ctrl+C does, and return what was wrong."""
    problems = []
    with tempfile.TemporaryDirectory() as folder, open(Path(folder, "log"), "w+", encoding="utf-8", errors="replace") as log:
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        data = Path(folder, "data")
        data.mkdir()
        server = subprocess.Popen([sys.executable, "app.py"], cwd=APP, stdout=log, stderr=subprocess.STDOUT, env={
            **os.environ, "ALEXANDRIA_DATA_DIR": str(data), "ALEXANDRIA_PORT": str(port), "PYTHONIOENCODING": "utf-8"})
        try:
            end = time.monotonic() + 180
            while server.poll() is None and time.monotonic() < end:
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close()
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                problems.append(f"The app did not open its port. Exit code: {server.poll()}")
            answers = {}
            for page in () if problems else PAGES:
                try:
                    with urlopen(f"http://127.0.0.1:{port}{page}", timeout=60) as answer:
                        answers[page] = answer.read()
                    if answer.status != 200:
                        problems.append(f"{page} answers {answer.status}")
                except OSError as error:
                    problems.append(f"{page}: {error}")
            if not problems:
                expected = {"version": VERSION, "oldest": "%d.%d" % python_support.OLDEST_PYTHON,
                            "last_day": python_support.LAST_DAY_OF_OLDER_PYTHON}
                told = json.loads(answers["/api/system/stats"]).get("unsupported_python")
                if told != expected:
                    problems.append(f"/api/system/stats tells the page {told}, not {expected}")
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                server.wait(60)
        except subprocess.TimeoutExpired:
            problems.append("The app did not stop.")
        finally:
            server.kill()
            server.wait()
        log.seek(0)
        text = log.read()
    notices = text.count(python_support.get_unsupported_python_notice())
    if notices != 1:
        problems.append(f"The log has the notice about the old Python {notices} times, not once.")
    if "Application shutdown complete." not in text or "Traceback" in text:
        problems.append("The app did not run and stop without an error.")
    print(text)
    return problems


def main(part):
    if not python_support.get_unsupported_python():
        return f"Python {VERSION} is supported. This check is for an older one."
    files, problems = get_app_files(), []
    if part == "modules":
        with tempfile.TemporaryDirectory() as data:
            os.environ["ALEXANDRIA_DATA_DIR"] = data
            for package, users in sorted(load_modules(files).items()):
                print(f"Skipped {package} ({NOT_INSTALLED[package]}), for {', '.join(sorted(users))}")
    elif part == "app":
        problems = get_problems_of_running_app()
    else:
        problems = get_newer_names(files)
    print(f"Python {VERSION}, {part}: {len(problems)} problems in {len(files)} files of the app", *problems, sep="\n")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
