"""The Docker image is built from a few COPY lines, so a file that they leave out is missing in the image."""
import ast
import base64
import contextlib
import functools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import yaml
from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENT_FLAG = r"(?:-r|-c|--requirement|--constraint)[ =]\s*(\S+)"
IGNORE_TOKENS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}


def get_ignore_rules(text):
    """Return [(regex, excluded)] for the lines of a .dockerignore file."""
    rules = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tokens = re.split(r"(\*\*/|\*\*|\*|\?)", line.lstrip("!").strip("/"))
            regex = "".join(IGNORE_TOKENS.get(token, re.escape(token)) for token in tokens)
            rules.append((re.compile(regex), not line.startswith("!")))
    return rules


def is_ignored(path, rules):
    """Docker's rule: the last line that matches the path or one of its folders decides."""
    names = [str(name) for name in (path, *path.parents)]
    return next((excluded for regex, excluded in reversed(rules) if any(map(regex.fullmatch, names))), False)


def get_context_files(source, root, rules):
    """Yield the files that COPY takes from one source path."""
    if is_ignored(PurePosixPath(source.relative_to(root).as_posix()), rules):
        return
    if source.is_file():
        yield source
    elif source.is_dir():
        for child in sorted(source.iterdir()):
            yield from get_context_files(child, root, rules)


def get_dockerfile_steps(dockerfile, root, ignore_text):
    """Yield (instruction, text, workdir, {image path: source file}) after each line of the Dockerfile."""
    workdir, copied, rules = PurePosixPath("/"), {}, get_ignore_rules(ignore_text)
    for line in dockerfile.replace("\\\n", " ").splitlines():
        instruction, _, rest = line.strip().partition(" ")
        if instruction == "WORKDIR":
            workdir /= rest.strip()
        elif instruction == "COPY":
            *sources, target = shlex.split(rest)
            for source in (path for name in sources
                           for path in (sorted(root.glob(name)) if "*" in name else [root / name])):
                for path in get_context_files(source, root, rules):
                    inside = path.relative_to(source) if source.is_dir() else path.name
                    copied[workdir / target / inside if target.endswith("/") else workdir / target] = path
        yield instruction, rest, workdir, copied


def get_missing_requirement_files(dockerfile, root, ignore_text=""):
    """Return the files a `pip install -r` reads that no earlier COPY put in the image."""
    missing = []

    def visit(path, copied):
        source = copied.get(path)
        if source is None:
            missing.append(str(path))
            return
        for line in source.read_text(encoding="utf-8").splitlines():
            nested = re.match(REQUIREMENT_FLAG, line.strip())
            if nested:
                visit(path.parent / nested[1], copied)

    for instruction, rest, workdir, copied in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction == "RUN" and "pip install" in rest:
            for name in re.findall(REQUIREMENT_FLAG, rest):
                visit(workdir / name, copied)
    return missing


@functools.lru_cache(maxsize=None)
def get_used_modules(path):
    """Return the modules a file imports anywhere, and the scripts it names, such as "llm_enricher.py"."""
    used = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            used.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            used.add(node.module.partition(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            used.add(node.value[:-3])
    return used


def get_missing_root_modules(dockerfile, root, ignore_text=""):
    """Return {root module: a file that uses it} for each root module the image needs and lacks."""
    *_, (_, _, workdir, copied) = get_dockerfile_steps(dockerfile, root, ignore_text)
    # The app puts its own folder and the one above it on sys.path. The unit tests never run in the image.
    present = {path.stem for path in copied if path.suffix == ".py" and path.parent in (workdir, workdir / "app")}
    absent = {path.stem for path in root.glob("*.py")} - present
    missing = {}
    todo = [source for path, source in copied.items() if path.suffix == ".py" and "tests" not in path.parts]
    while todo:
        source = todo.pop()
        for name in (get_used_modules(source) & absent) - missing.keys():
            missing[name] = source.relative_to(root).as_posix()
            todo.append(root / f"{name}.py")
    return missing


def get_missing_app_files(dockerfile, root, ignore_text=""):
    """Return the app's modules, pages and prompt files that the image lacks."""
    *_, (_, _, workdir, copied) = get_dockerfile_steps(dockerfile, root, ignore_text)
    needed = (path.relative_to(root).as_posix() for pattern in (
        "app/*.py", "app/routers/*.py", "app/*.txt", "app/static/**/*.*", "*_prompts.txt") for path in root.glob(pattern) if path.is_file())
    return sorted(path for path in needed if workdir / path not in copied)


def get_dockerfile_cmd_argv(dockerfile, root, ignore_text="", name="CMD"):
    """Return the exec-form JSON argv of the last instruction with this name."""
    cmds = [rest.strip() for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text)
            if instruction == name]
    if not cmds:
        raise AssertionError(f"Dockerfile has no {name} instruction")
    argv = json.loads(cmds[-1])
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        raise AssertionError(f"Dockerfile {name} must be a non-empty JSON string array, got {argv!r}")
    return argv


def get_dockerfile_env(dockerfile, root, ignore_text=""):
    """Return KEY=VALUE pairs declared by ENV instructions in the Dockerfile."""
    env = {}
    for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction == "ENV":
            tokens = shlex.split(rest)
            if tokens and "=" not in tokens[0]:
                _, _, value = rest.strip().partition(" ")
                env[tokens[0]] = value.strip()
            else:
                for token in tokens:
                    key, sep, value = token.partition("=")
                    if sep:
                        env[key] = value
    return env


def get_dockerfile_users(dockerfile, root, ignore_text=""):
    """Return the USER values declared in the Dockerfile in order."""
    return [rest.strip() for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text)
            if instruction == "USER"]


def get_dockerfile_exposed_ports(dockerfile, root, ignore_text=""):
    """Return the port specs declared by EXPOSE instructions in the Dockerfile."""
    ports = []
    for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction == "EXPOSE":
            ports.extend(shlex.split(rest))
    return ports


def get_dockerfile_healthcheck(dockerfile, root, ignore_text=""):
    """Return (options_dict, cmd_argv) for the final HEALTHCHECK instruction."""
    checks = [rest.strip() for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text)
              if instruction == "HEALTHCHECK"]
    if not checks:
        raise AssertionError("Dockerfile has no HEALTHCHECK instruction")
    raw = checks[-1]
    if raw == "NONE":
        raise AssertionError("Dockerfile HEALTHCHECK is NONE")
    match = re.search(r"(?:^|\s)CMD\s+(.+)$", raw)
    if not match:
        raise AssertionError(f"Dockerfile HEALTHCHECK has no CMD clause: {raw!r}")
    options_text = raw[:match.start()].strip()
    options = {}
    for token in shlex.split(options_text):
        if not token.startswith("--") or "=" not in token:
            raise AssertionError(f"Unexpected HEALTHCHECK option token: {token!r}")
        key, _, value = token[2:].partition("=")
        options[key] = value
    argv = json.loads(match.group(1).strip())
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        raise AssertionError(f"Dockerfile HEALTHCHECK CMD must be a non-empty JSON string array, got {argv!r}")
    return options, argv


def _split_shell_statements(script):
    """Split a RUN shell command into per-statement token lists."""
    lexer = shlex.shlex(script, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    statements, current = [], []
    for token in lexer:
        if token in {";", "&&", "||", "&", "|"}:
            if current:
                statements.append(current)
                current = []
        else:
            current.append(token)
    if current:
        statements.append(current)
    return statements


def get_dockerfile_chown_targets(dockerfile, root, ignore_text=""):
    """Return [(owner_spec, [paths...])] for every chown command in RUN steps."""
    chowns = []
    for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction != "RUN":
            continue
        for tokens in _split_shell_statements(rest):
            if tokens and tokens[0] == "chown":
                args = [t for t in tokens[1:] if not t.startswith("-")]
                if len(args) >= 2:
                    chowns.append((args[0], args[1:]))
    return chowns


def get_dockerfile_mkdir_targets(dockerfile, root, ignore_text=""):
    """Return every directory path passed to mkdir in RUN steps."""
    dirs = []
    for instruction, rest, _, _ in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction != "RUN":
            continue
        for tokens in _split_shell_statements(rest):
            if tokens and tokens[0] == "mkdir":
                dirs.extend(t for t in tokens[1:] if not t.startswith("-"))
    return dirs


def _path_covered_by(target, owned_paths):
    """Return True if target equals or is inside any directory in owned_paths."""
    target_path = PurePosixPath(target)
    return any(
        target_path == PurePosixPath(owned) or PurePosixPath(owned) in target_path.parents
        for owned in owned_paths
    )


def get_final_shell_command(script):
    """Return the tokens of the final shell statement, ignoring comments."""
    lexer = shlex.shlex(script, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    tokens = list(lexer)
    operators = {";", "&&", "||", "&", "|"}
    last_op = max((idx for idx, token in enumerate(tokens) if token in operators), default=-1)
    return tokens[last_op + 1:]


class DockerfileRequirementTests(unittest.TestCase):
    def setUp(self):
        self.dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    def test_every_requirement_file_is_copied_before_the_install(self):
        self.assertIn("-r app/requirements.txt", self.dockerfile)
        self.assertEqual([], get_missing_requirement_files(self.dockerfile, ROOT, self.ignore))

    def test_pip_may_change_the_python_of_the_image(self):
        """This image has the Python 3.12 of Ubuntu, and pip installs nothing into it without the setting."""
        before = self.dockerfile.partition("RUN pip install")[0]
        self.assertIn("\nFROM pytorch/pytorch:${ALEXANDRIA_PYTORCH}-cudnn9-runtime\n", before)
        self.assertIn("\nENV PIP_BREAK_SYSTEM_PACKAGES=1\n", before)

    def test_the_image_runs_todays_cards_and_a_setting_chooses_the_one_for_older_cards(self):
        """No image of PyTorch 2.14.1 runs both an RTX 50 and the cards and drivers of CUDA 12.8."""
        before = self.dockerfile.partition("\nFROM ")[0]
        self.assertEqual(["ARG ALEXANDRIA_PYTORCH=2.10.0-cuda12.8"], [line for line in before.splitlines() if line.startswith("ARG ")])
        build = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["alexandria"]["build"]
        self.assertEqual({"context": ".", "args": {"ALEXANDRIA_PYTORCH": "${ALEXANDRIA_PYTORCH:-2.10.0-cuda12.8}"}}, build)
        for name in ("README.md", "README_CN.md", "README_ES.md", "README_JA.md"):
            with self.subTest(name=name):
                self.assertIn("`ALEXANDRIA_PYTORCH=2.14.1-cuda12.6`", (ROOT / name).read_text(encoding="utf-8"))

    def test_apt_installs_ffmpeg_and_setpriv_without_redundant_compiler_or_libsndfile(self):
        apt_runs = [text for inst, text, _, _ in get_dockerfile_steps(self.dockerfile, ROOT, self.ignore)
                    if inst == "RUN" and "apt-get install" in text]
        self.assertEqual(1, len(apt_runs))
        tokens = apt_runs[0].split()
        self.assertIn("ffmpeg", tokens)
        self.assertIn("util-linux", tokens)
        self.assertIn("command -v setpriv", apt_runs[0])
        for redundant in ("libsndfile1", "g++", "make"):
            self.assertNotIn(redundant, tokens)

    def test_a_late_or_missing_copy_is_reported(self):
        install = "RUN pip install -r app/requirements.txt\n"
        requirements = "WORKDIR /alexandria\nCOPY app/requirements.txt /alexandria/app/requirements.txt\n"
        constraints = "COPY app/constraints-fastapi.txt /alexandria/app/constraints-fastapi.txt\n"
        both = requirements + constraints + install
        lost = ["/alexandria/app/constraints-fastapi.txt"]
        for text, ignore, expected in (
            (requirements + install, "", lost),
            (requirements + "RUN python -m pip install -r app/requirements.txt\n", "", lost),
            (requirements + install + constraints, "", lost),
            ("WORKDIR /alexandria\n" + install, "", ["/alexandria/app/requirements.txt"]),
            (both, "", []),
            (both, "app/", ["/alexandria/app/requirements.txt"]),
            (both, "app/constraints-*.txt", lost),
            (both, "**/constraints-fastapi.txt", lost),
            (both, "constraints-fastapi.txt", []),
            (both, "app/*.txt\n!app/requirements.txt", lost),
            ("WORKDIR /alexandria\nCOPY app/ /alexandria/app/\n" + install, "app/tests/", []),
        ):
            with self.subTest(text=text, ignore=ignore):
                self.assertEqual(expected, get_missing_requirement_files(text, ROOT, ignore))

    def test_the_image_holds_every_root_module_that_its_code_uses(self):
        self.assertEqual({}, get_missing_root_modules(self.dockerfile, ROOT, self.ignore))

    def test_the_image_holds_the_app_and_its_prompts(self):
        self.assertEqual([], get_missing_app_files(self.dockerfile, ROOT, self.ignore))
        for ignored in ("app/routers/system.py", "app/utils.py", "app/static/index.html", "persona_prompts.txt"):
            with self.subTest(ignored=ignored):
                self.assertEqual([ignored], get_missing_app_files(self.dockerfile, ROOT, f"{self.ignore}\n{ignored}"))

    def test_a_wildcard_copy_is_understood(self):
        text = self.dockerfile.replace("COPY alexandria_alignment.py", "COPY *.py")
        self.assertNotEqual(text, self.dockerfile)
        self.assertEqual({}, get_missing_root_modules(text, ROOT, self.ignore))

    def test_a_root_module_without_a_copy_is_reported(self):
        # Each name is left out of the COPY lines in turn. gpu_stats is used by the app itself,
        # alexandria_run_manifest only by other root modules, llm_enricher only as a script path.
        for name in ("alexandria_file_lock", "alexandria_run_manifest", "alexandria_zip_publication", "app_venv",
                     "gpu_stats", "llm_enricher"):
            with self.subTest(name=name):
                self.assertIn(f"{name}.py", self.dockerfile)
                self.assertEqual([name], list(get_missing_root_modules(
                    self.dockerfile.replace(f" {name}.py", ""), ROOT, self.ignore)))
                self.assertEqual([name], list(get_missing_root_modules(
                    self.dockerfile, ROOT, f"{self.ignore}\n{name}.py")))
        # Only the preparer uses llm_enricher, so its absence has to show while the preparer is absent too.
        both = self.dockerfile.replace(" alexandria_preparer_rocm_compatible.py", "").replace(" llm_enricher.py", "")
        self.assertEqual({"alexandria_preparer_rocm_compatible": "app/core.py",
                          "llm_enricher": "alexandria_preparer_rocm_compatible.py"},
                         get_missing_root_modules(both, ROOT, self.ignore))

    def _stage_container_startup(self, stage, *, app_script, prepare_script=None):
        """Build a minimal container WORKDIR from Dockerfile COPY paths."""
        *_, (_, _, workdir, copied) = get_dockerfile_steps(self.dockerfile, ROOT, self.ignore)
        self.assertEqual(PurePosixPath("/alexandria"), workdir)
        for rel in ("tools/prepare_librosa_cache.py", "app/subprocess_ownership.py"):
            source = copied.get(workdir / rel)
            self.assertEqual(ROOT / rel, source, f"Dockerfile does not copy {workdir / rel}")
            destination = stage / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if prepare_script is not None:
            (stage / "tools/prepare_librosa_cache.py").write_text(prepare_script, encoding="utf-8")
        (stage / "app/app.py").write_text(app_script, encoding="utf-8")
        bin_dir = stage / "bin"
        bin_dir.mkdir(exist_ok=True)
        python_shim = bin_dir / "python"
        python_shim.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
        python_shim.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ARGV0")}
        env.update(get_dockerfile_env(self.dockerfile, ROOT, self.ignore))
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        return env

    def test_the_image_copies_librosa_cache_preparation_and_runs_it_at_startup_not_build(self):
        """Compile librosa's CPU-specific numba cache on container startup, never at build time (#3715)."""
        steps = list(get_dockerfile_steps(self.dockerfile, ROOT, self.ignore))
        workdir, copied = steps[-1][2], steps[-1][3]
        self.assertEqual(ROOT / "tools/prepare_librosa_cache.py", copied.get(workdir / "tools/prepare_librosa_cache.py"))
        self.assertEqual(ROOT / "app/subprocess_ownership.py", copied.get(workdir / "app/subprocess_ownership.py"))
        self.assertFalse(any("prepare_librosa_cache" in rest for inst, rest, _, _ in steps if inst == "RUN"))
        self.assertEqual(1, sum(inst == "ENTRYPOINT" for inst, _, _, _ in steps))
        cmd = get_dockerfile_cmd_argv(self.dockerfile, ROOT, self.ignore)
        self.assertEqual(["sh", "-c"], cmd[:2])
        self.assertEqual(3, len(cmd))
        self.assertIn("tools/prepare_librosa_cache.py", cmd[2])
        self.assertEqual(["exec", "python", "app/app.py"], get_final_shell_command(cmd[2]))

    def test_container_startup_warms_reuses_and_tolerates_readonly_librosa_cache(self):
        """Real Dockerfile CMD warms a cold cache, reuses a warm cache, and still starts on a read-only cache."""
        cmd = get_dockerfile_cmd_argv(self.dockerfile, ROOT, self.ignore)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, marker = root / "alexandria", root / "app_starts.log"
            stage.mkdir()
            app_script = (
                "import os; from pathlib import Path\n"
                "cache = Path(os.environ['NUMBA_CACHE_DIR'])\n"
                "count = len(list(cache.rglob('*.nb?'))) if cache.is_dir() else 0\n"
                f"with Path({str(marker)!r}).open('a', encoding='utf-8') as f: f.write(f'{{count}}\\n')\n"
            )
            env = self._stage_container_startup(stage, app_script=app_script)
            env["NUMBA_CACHE_LOCATOR_CLASSES"] = "UserProvidedCacheLocator"

            # Cold start populates the cache before app/app.py runs; warm restart reuses it without rebuilding.
            cache_dir = root / "numba_cache"
            cache_dir.mkdir()
            cold_env = dict(env, NUMBA_CACHE_DIR=str(cache_dir))
            cold = subprocess.run(cmd, cwd=stage, env=cold_env, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=600)
            self.assertEqual(0, cold.returncode, cold.stdout + cold.stderr)
            self.assertIn("librosa is ready.", cold.stdout)
            self.assertNotIn("Making them again", cold.stdout)
            cold_files = {p.relative_to(cache_dir): p.read_bytes() for p in cache_dir.rglob("*.nb?")}
            self.assertGreaterEqual(len(cold_files), 25)
            self.assertTrue({p.suffix for p in cold_files} >= {".nbi", ".nbc"})

            warm = subprocess.run(cmd, cwd=stage, env=cold_env, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=600)
            self.assertEqual(0, warm.returncode, warm.stdout + warm.stderr)
            self.assertIn("librosa is ready.", warm.stdout)
            self.assertNotIn("Making them again", warm.stdout)
            self.assertEqual(cold_files, {p.relative_to(cache_dir): p.read_bytes() for p in cache_dir.rglob("*.nb?")})

            # Read-only NUMBA_CACHE_DIR: prepare_librosa_cache.py warns and exits 0; app still starts.
            ro_cache, used_chmod = root / "readonly_cache", hasattr(os, "geteuid") and os.geteuid() != 0
            if used_chmod:
                ro_cache.mkdir()
                ro_cache.chmod(0o555)
            else:
                ro_cache.write_text("not-a-directory", encoding="utf-8")
            try:
                ro = subprocess.run(cmd, cwd=stage, env=dict(env, NUMBA_CACHE_DIR=str(ro_cache)),
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
            finally:
                if used_chmod and ro_cache.exists():
                    ro_cache.chmod(0o755)
            self.assertEqual(0, ro.returncode, ro.stdout + ro.stderr)
            self.assertIn("librosa could not be prepared", ro.stdout)
            self.assertEqual([len(cold_files), len(cold_files), 0],
                             [int(line) for line in marker.read_text(encoding="utf-8").splitlines()])

    def test_container_startup_starts_app_even_if_prepare_script_exits_nonzero(self):
        """An unexpected non-zero exit in prepare_librosa_cache.py must never block app startup."""
        cmd = get_dockerfile_cmd_argv(self.dockerfile, ROOT, self.ignore)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, order = root / "alexandria", root / "order.log"
            stage.mkdir()
            env = self._stage_container_startup(
                stage,
                prepare_script=f"import sys\nwith open({str(order)!r}, 'a', encoding='utf-8') as f: f.write('prepare_failed\\n')\nsys.exit(7)\n",
                app_script=f"with open({str(order)!r}, 'a', encoding='utf-8') as f: f.write('app_started\\n')\n",
            )
            result = subprocess.run(cmd, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(["prepare_failed", "app_started"], order.read_text(encoding="utf-8").splitlines())

    def test_container_startup_runs_sequentially_and_execs_app_to_receive_sigterm(self):
        """Startup waits for prepare_librosa_cache.py, then execs app/app.py as top-level PID for SIGTERM."""
        # A suite started in the background ignores SIGINT, and a shell cannot trap a signal that it inherits as ignored.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        cmd = get_dockerfile_cmd_argv(self.dockerfile, ROOT, self.ignore)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, order, ready, sigterm_log = root / "alexandria", root / "order.log", root / "ready.pid", root / "sigterm.log"
            stage.mkdir()
            prepare_script = (
                "import time\n"
                f"with open({str(order)!r}, 'a', encoding='utf-8') as f: f.write('prepare_start\\n')\n"
                "time.sleep(0.2)\n"
                f"with open({str(order)!r}, 'a', encoding='utf-8') as f: f.write('prepare_end\\n')\n"
            )
            app_script = (
                "import os, signal, sys, time; from pathlib import Path\n"
                f"with open({str(order)!r}, 'a', encoding='utf-8') as f: f.write('app_start\\n')\n"
                "def on_term(signum, _frame):\n"
                f"    Path({str(sigterm_log)!r}).write_text(f'sigterm:{{signum}}', encoding='utf-8')\n"
                "    sys.exit(42)\n"
                "signal.signal(signal.SIGTERM, on_term)\n"
                f"tmp = Path({str(ready)!r} + '.tmp'); tmp.write_text(str(os.getpid()), encoding='utf-8'); tmp.replace(Path({str(ready)!r}))\n"
                "end = time.monotonic() + 20.0\n"
                "while time.monotonic() < end: time.sleep(0.05)\n"
                "sys.exit(99)\n"
            )
            env = self._stage_container_startup(stage, prepare_script=prepare_script, app_script=app_script)
            with subprocess.Popen(cmd, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  start_new_session=True) as proc:
                app_pid = None
                try:
                    deadline = time.monotonic() + 15.0
                    while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    if not ready.exists():
                        self.fail(f"app did not start (rc={proc.poll()})")
                    app_pid = int(ready.read_text(encoding="utf-8").strip())
                    self.assertEqual(proc.pid, app_pid, "CMD must exec python app/app.py so Python stays top-level PID")
                    self.assertEqual(["prepare_start", "prepare_end", "app_start"],
                                     order.read_text(encoding="utf-8").splitlines())
                    proc.send_signal(signal.SIGTERM)
                    stdout, stderr = proc.communicate(timeout=15)
                    self.assertEqual(42, proc.returncode, stdout + stderr)
                    self.assertEqual(f"sigterm:{int(signal.SIGTERM)}", sigterm_log.read_text(encoding="utf-8"))
                finally:
                    if proc.poll() is None:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
                    elif app_pid is not None and app_pid != proc.pid:
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(app_pid, signal.SIGKILL)

            # SIGTERM and SIGINT during prepare_librosa_cache.py stop preparation promptly and skip app startup.
            for sig, expected_rc in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
                with self.subTest(signal=sig.name):
                    prep_pid_file = root / f"prep_{sig.name}.pid"
                    prep_term_log = root / f"prep_term_{sig.name}.log"
                    app_marker = root / f"app_after_{sig.name}.log"
                    slow_prepare = (
                        "import os, signal, time; from pathlib import Path\n"
                        "def on_term(signum, _frame):\n"
                        f"    Path({str(prep_term_log)!r}).write_text(f'sigterm:{{signum}}', encoding='utf-8')\n"
                        "    raise SystemExit(143)\n"
                        "signal.signal(signal.SIGTERM, on_term)\n"
                        f"Path({str(prep_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                        "time.sleep(20.0)\n"
                    )
                    term_env = self._stage_container_startup(
                        stage,
                        prepare_script=slow_prepare,
                        app_script=f"from pathlib import Path\nPath({str(app_marker)!r}).write_text('started', encoding='utf-8')\n",
                    )
                    with subprocess.Popen(cmd, cwd=stage, env=term_env, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                          start_new_session=True) as proc:
                        try:
                            deadline = time.monotonic() + 10.0
                            while not prep_pid_file.exists() and proc.poll() is None and time.monotonic() < deadline:
                                time.sleep(0.02)
                            if not prep_pid_file.exists():
                                self.fail(f"prepare script did not start (rc={proc.poll()})")
                            started = time.monotonic()
                            proc.send_signal(sig)
                            stdout, stderr = proc.communicate(timeout=10)
                            elapsed = time.monotonic() - started
                            self.assertLess(elapsed, 5.0, f"{sig.name} during prepare waited {elapsed:.1f}s")
                            self.assertEqual(expected_rc, proc.returncode, stdout + stderr)
                            self.assertEqual(f"sigterm:{int(signal.SIGTERM)}", prep_term_log.read_text(encoding="utf-8"))
                            self.assertFalse(app_marker.exists(), f"app/app.py must not start after {sig.name} during prepare")
                        finally:
                            if proc.poll() is None:
                                with contextlib.suppress(ProcessLookupError):
                                    os.killpg(proc.pid, signal.SIGKILL)
                                proc.wait(timeout=5)

    def test_dockerignore_excludes_tests_env_scripts_and_nested_pycache_while_preserving_runtime_assets(self):
        """Exclude test suites, local .env files, non-runtime scripts, and bytecode caches, while preserving runtime assets (#4146)."""
        rules = get_ignore_rules(self.ignore)
        for excluded in (
            "app/tests",
            "app/tests/test_dockerfile_requirements.py",
            "app/tests/fixtures/sample.json",
            "app/.env",
            "app/.env.local",
            ".env",
            ".env.local",
            "app/scripts",
            "app/scripts/dev_helper.py",
            "app/__pycache__/app.cpython-312.pyc",
            "app/__pycache__/marker",
            "app/routers/__pycache__/system.cpython-312.pyc",
            "app/routers/stale.pyc",
            "app/routers/stale.pyo",
            "app/.pytest_cache/README.md",
        ):
            with self.subTest(excluded=excluded):
                self.assertTrue(
                    is_ignored(PurePosixPath(excluded), rules),
                    f".dockerignore must exclude {excluded}",
                )

        *_, (_, _, workdir, copied) = get_dockerfile_steps(self.dockerfile, ROOT, self.ignore)
        copied_test_files = [
            str(path) for path in copied
            if (workdir / "app" / "tests") in path.parents or path == (workdir / "app" / "tests")
        ]
        self.assertEqual([], copied_test_files, "Runtime image must not copy files from app/tests/")

        # Verify every runtime-referenced experiment module and fixture stays included.
        for required_asset in (
            "app/experiments/gpu_guard.py",
            "app/experiments/verify_adapter_identity.py",
            "app/experiments/provenance.py",
            "app/experiments/library_voice_fidelity.py",
            "app/experiments/_ecapa_batch.py",
            "app/fixtures/attribution_gold.json",
            "app/fixtures/alice_pd_listening.json",
        ):
            with self.subTest(required_asset=required_asset):
                self.assertFalse(
                    is_ignored(PurePosixPath(required_asset), rules),
                    f".dockerignore must not exclude runtime asset {required_asset}",
                )
                self.assertEqual(
                    ROOT / required_asset,
                    copied.get(workdir / required_asset),
                    f"Dockerfile must still copy {required_asset}",
                )

        # Verify every experiments.* import in copied runtime code resolves in the image.
        missing_experiments = {}
        for image_path, source in copied.items():
            if image_path.suffix != ".py" or "experiments" in image_path.parts:
                continue
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names if alias.name.startswith("experiments.")]
                elif isinstance(node, ast.ImportFrom) and not node.level and node.module and node.module.startswith("experiments."):
                    names = [node.module]
                for mod in names:
                    rel_mod = Path(*mod.split("."))
                    candidates = (
                        workdir / "app" / f"{rel_mod.as_posix()}.py",
                        workdir / "app" / rel_mod.as_posix() / "__init__.py",
                    )
                    if not any(candidate in copied for candidate in candidates):
                        missing_experiments[mod] = source.relative_to(ROOT).as_posix()
        self.assertEqual({}, missing_experiments)

    @functools.cached_property
    def entrypoint(self):
        argv = get_dockerfile_cmd_argv(self.dockerfile, ROOT, self.ignore, "ENTRYPOINT")
        self.assertEqual(["sh", "-c"], argv[:2])
        self.assertEqual(4, len(argv), "sh -c needs a name for $0 before the command arguments")
        subprocess.run(["sh", "-n", "-c", argv[2]], check=True, timeout=5)
        return argv

    @ACTIVE_SETTINGS
    @example(uid=0, arg="a book *")
    @example(uid=1234, arg="")
    @given(uid=st.one_of(st.just(0), st.integers(1, 65535)), arg=st.text(alphabet="ab '/*?-$", max_size=30))
    def test_entrypoint_repairs_mounts_only_as_root_and_preserves_the_command(self, uid, arg):
        # Restrict PATH to stand-ins. Even a root CI runner must never chown host files.
        with tempfile.TemporaryDirectory() as tmp:
            scripts = {
                "id": 'test "$1" = -u && echo "$TEST_UID"',
                "find": r'''printf 'find %s\n' "$*"''',
                "setpriv": r'''printf 'setpriv %s %s %s\n' "$1" "$2" "$3"; shift 3; exec "$@"''',
                "probe": r'''printf '%s\n' "$HOME" "$#" "$@"''',
            }
            for name, script in scripts.items():
                path = Path(tmp) / name
                path.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
                path.chmod(0o755)
            env = dict(os.environ, PATH=tmp, TEST_UID=str(uid), HOME="/caller")
            # Verify the fixed PATH, then let the fixture substitute its stand-ins.
            shell, option, script, name = self.entrypoint
            repair_path = "PATH=/usr/bin:/bin find "
            self.assertIn(repair_path, script)
            script = script.replace(repair_path, "find ", 1)
            cmd = [shutil.which(shell), option, script, name, "probe", arg, "last"]
            result = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("", result.stderr)
            expected = [
                "find /alexandria/runtime /alexandria/config /alexandria/cache ! -user alexandria "
                "-execdir chown -h alexandria:alexandria {} +",
                "setpriv --reuid=alexandria --regid=alexandria --init-groups",
                "/var/lib/alexandria",
            ] if uid == 0 else ["/caller"]
            self.assertEqual([*expected, "2", arg, "last"], result.stdout.splitlines())

    def test_dockerfile_runs_as_non_root_user_with_writable_runtime_and_cache_dirs(self):
        """The entrypoint must start as root before it can drop to the image's UID 1000."""
        steps = list(get_dockerfile_steps(self.dockerfile, ROOT, self.ignore))
        users = get_dockerfile_users(self.dockerfile, ROOT, self.ignore)
        self.assertFalse(users, "A static USER would prevent the entrypoint from repairing bind mounts")
        user_name = "alexandria"

        # Verify user creation step creates UID/GID 1000 cleanly even when UID/GID 1000 already exists (Ubuntu 24.04).
        useradd_runs = [rest for inst, rest, _, _ in steps if inst == "RUN" and "useradd" in rest]
        self.assertEqual(1, len(useradd_runs), "Dockerfile must create the non-root user in a RUN step")
        user_stmts = _split_shell_statements(useradd_runs[0])
        user_tokens = [tok for stmt in user_stmts for tok in stmt]
        self.assertIn(user_name, user_tokens)
        self.assertIn("getent passwd", useradd_runs[0])
        self.assertIn("getent group", useradd_runs[0])
        self.assertIn("userdel", user_tokens, "UID 1000 setup must remove any pre-existing UID 1000 user")
        self.assertIn("groupdel", user_tokens, "GID 1000 setup must remove any pre-existing GID 1000 group")
        self.assertTrue(
            any(stmt[0] == "groupadd" and "--gid" in stmt and stmt[stmt.index("--gid") + 1] == "1000"
                for stmt in user_stmts if len(stmt) >= 3 and stmt[-1] == user_name),
            "Dockerfile must create group with --gid 1000",
        )
        self.assertTrue(
            any(stmt[0] == "useradd" and "--uid" in stmt and stmt[stmt.index("--uid") + 1] == "1000"
                and "--gid" in stmt and stmt[stmt.index("--gid") + 1] == "1000"
                for stmt in user_stmts if len(stmt) >= 5 and stmt[-1] == user_name),
            "Dockerfile must create user with --uid 1000 --gid 1000",
        )

        # Verify non-root cache and runtime env paths.
        env = get_dockerfile_env(self.dockerfile, ROOT, self.ignore)
        self.assertEqual("/alexandria/runtime", env.get("ALEXANDRIA_DATA_DIR"))
        self.assertEqual("generic", env.get("NUMBA_CPU_NAME"))
        for var in ("HF_HOME", "NUMBA_CACHE_DIR", "TORCH_HOME"):
            value = env.get(var, "")
            self.assertTrue(value.startswith("/"), f"{var} must be an absolute path, got {value!r}")
            self.assertFalse(
                value == "/root" or value.startswith("/root/"),
                f"{var} must not live under /root, got {value!r}",
            )

        # Verify recursive user:group chown covers runtime, caches, and builtin_lora after COPY, while keeping /alexandria/app root-owned.
        created_dirs = get_dockerfile_mkdir_targets(self.dockerfile, ROOT, self.ignore)
        recursive_owned = []
        chown_indices = []
        for idx, (inst, rest, _, _) in enumerate(steps):
            if inst != "RUN":
                continue
            for tokens in _split_shell_statements(rest):
                if tokens and tokens[0] == "chown":
                    flags = [t for t in tokens[1:] if t.startswith("-")]
                    args = [t for t in tokens[1:] if not t.startswith("-")]
                    if len(args) >= 2 and args[0] == f"{user_name}:{user_name}" and any(
                        t == "--recursive" or (t.startswith("-") and not t.startswith("--") and ("R" in t[1:] or "r" in t[1:]))
                        for t in flags
                    ):
                        recursive_owned.extend(args[1:])
                        chown_indices.append((idx, args[1:]))
        self.assertTrue(recursive_owned, f"Dockerfile must recursively chown writable directories to {user_name}:{user_name}")
        for required_writable in (
            env["ALEXANDRIA_DATA_DIR"],
            "/alexandria/config",
            env["HF_HOME"],
            env["NUMBA_CACHE_DIR"],
            env["TORCH_HOME"],
            "/alexandria/builtin_lora",
        ):
            with self.subTest(required_writable=required_writable):
                self.assertTrue(
                    _path_covered_by(required_writable, recursive_owned),
                    f"{required_writable} must be recursively chowned to {user_name}:{user_name} (chowned: {recursive_owned})",
                )
        builtin_copy_indices = [
            idx for idx, (inst, rest, _, _) in enumerate(steps)
            if inst == "COPY" and "/alexandria/builtin_lora" in shlex.split(rest)[-1]
        ]
        builtin_chown_indices = [idx for idx, paths in chown_indices if _path_covered_by("/alexandria/builtin_lora", paths)]
        self.assertTrue(builtin_copy_indices and builtin_chown_indices)
        self.assertLess(
            max(builtin_copy_indices),
            min(builtin_chown_indices),
            "COPY builtin_lora/ must run before chown -R on /alexandria/builtin_lora",
        )
        for required_created in (
            env["ALEXANDRIA_DATA_DIR"],
            "/alexandria/config",
            env["HF_HOME"],
            env["NUMBA_CACHE_DIR"],
            env["TORCH_HOME"],
        ):
            with self.subTest(required_created=required_created):
                self.assertTrue(
                    any(
                        PurePosixPath(d) == PurePosixPath(required_created)
                        or PurePosixPath(required_created) in PurePosixPath(d).parents
                        for d in created_dirs
                    ),
                    f"{required_created} must be created with mkdir -p before chown",
                )
        all_chowned_paths = [
            path for _, paths in get_dockerfile_chown_targets(self.dockerfile, ROOT, self.ignore) for path in paths
        ]
        self.assertFalse(
            _path_covered_by("/alexandria/app", all_chowned_paths),
            "Application code under /alexandria/app must stay root-owned and read-only",
        )

    def test_dockerfile_healthcheck_probes_exposed_port_with_and_without_auth(self):
        """HEALTHCHECK probes exposed port 4200 over loopback, bypassing proxies and supporting Basic auth (#4147)."""
        exposed = get_dockerfile_exposed_ports(self.dockerfile, ROOT, self.ignore)
        self.assertIn("4200", exposed)

        options, cmd = get_dockerfile_healthcheck(self.dockerfile, ROOT, self.ignore)
        for key in ("interval", "timeout", "start-period", "retries"):
            self.assertIn(key, options, f"HEALTHCHECK must configure --{key}")
        self.assertEqual("python", cmd[0])
        self.assertEqual("-c", cmd[1])
        self.assertIn("4200", cmd[2])
        self.assertIn("127.0.0.1", cmd[2])

        # Execute the real HEALTHCHECK command against a live local HTTP server.
        state = {"status": 200, "required_auth": None, "paths": [], "delay": 0.0}
        stop_event = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                state["paths"].append(self.path)
                if state["delay"] > 0:
                    stop_event.wait(state["delay"])
                expected = state["required_auth"]
                if expected is not None and self.headers.get("Authorization") != expected:
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Basic realm="Alexandria"')
                    self.end_headers()
                    return
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(state["status"])
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                bin_dir = Path(tmp) / "bin"
                bin_dir.mkdir()
                python_shim = bin_dir / "python"
                python_shim.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
                python_shim.chmod(0o755)
                base_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ARGV0", "ALEXANDRIA_AUTH_USERNAME", "ALEXANDRIA_AUTH_PASSWORD")}
                base_env["PATH"] = f"{bin_dir}{os.pathsep}{base_env.get('PATH', '')}"
                base_env["ALEXANDRIA_PORT"] = str(port)

                def run_probe(extra_env=None):
                    env = dict(base_env)
                    if extra_env:
                        env.update(extra_env)
                    return subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)

                # Unauthenticated 200 succeeds even when HTTP_PROXY points at a dead endpoint.
                res = run_probe({"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1"})
                self.assertEqual(0, res.returncode, res.stdout + res.stderr)
                self.assertEqual(["/api/status/version"], state["paths"][-1:])

                # Non-200 status codes fail the healthcheck cleanly (exit 1, never reserved exit 2).
                for bad_status in (500, 404, 204):
                    state["status"] = bad_status
                    res = run_probe()
                    self.assertEqual(1, res.returncode, f"Expected exit 1 for HTTP {bad_status}, got {res.returncode}")

                # Basic auth enabled: succeeds with matching env credentials, fails with wrong credentials.
                state["status"] = 200
                default_token = base64.b64encode(b"alexandria:s3cr3t-pass").decode("ascii")
                state["required_auth"] = f"Basic {default_token}"
                res_unauth = run_probe()
                self.assertEqual(1, res_unauth.returncode)
                res_auth = run_probe({"ALEXANDRIA_AUTH_PASSWORD": "s3cr3t-pass"})
                self.assertEqual(0, res_auth.returncode, res_auth.stdout + res_auth.stderr)

                custom_token = base64.b64encode(b"operator:custom-pw").decode("ascii")
                state["required_auth"] = f"Basic {custom_token}"
                res_custom = run_probe({
                    "ALEXANDRIA_AUTH_USERNAME": "operator",
                    "ALEXANDRIA_AUTH_PASSWORD": "custom-pw",
                })
                self.assertEqual(0, res_custom.returncode, res_custom.stdout + res_custom.stderr)
                res_wrong = run_probe({
                    "ALEXANDRIA_AUTH_USERNAME": "operator",
                    "ALEXANDRIA_AUTH_PASSWORD": "wrong-pw",
                })
                self.assertEqual(1, res_wrong.returncode)

                # Closed loopback port fails the healthcheck.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_sock:
                    closed_sock.bind(("127.0.0.1", 0))
                    closed_port = closed_sock.getsockname()[1]
                res_down = run_probe({"ALEXANDRIA_PORT": str(closed_port)})
                self.assertEqual(1, res_down.returncode)

                # Slow server times out before Docker's 5s HEALTHCHECK timeout.
                state["status"] = 200
                state["required_auth"] = None
                state["delay"] = 10.0
                try:
                    res_slow = subprocess.run(cmd, env=base_env, stdin=subprocess.DEVNULL,
                                              capture_output=True, text=True, timeout=8)
                except subprocess.TimeoutExpired:
                    self.fail("HEALTHCHECK command did not enforce a request timeout under 8s")
                self.assertEqual(1, res_slow.returncode)
        finally:
            stop_event.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_docker_compose_hardening_and_cache_mount_alignment(self):
        """docker-compose.yml sets init: true, restart: unless-stopped, and mounts hf_cache to Dockerfile HF_HOME (#4147)."""
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        self.assertIsInstance(compose, dict)
        service = compose["services"]["alexandria"]

        self.assertIs(True, service.get("init"), "docker-compose.yml must set init: true")
        self.assertEqual("unless-stopped", service.get("restart"), "docker-compose.yml must set restart: unless-stopped")
        for override in ("user", "entrypoint", "command"):
            self.assertNotIn(override, service)
        self.assertIn("hf_cache", compose.get("volumes", {}))

        env = get_dockerfile_env(self.dockerfile, ROOT, self.ignore)
        hf_home = env.get("HF_HOME", "")
        self.assertTrue(hf_home, "Dockerfile must declare HF_HOME")

        volumes = service.get("volumes", [])
        self.assertFalse(
            any("/root/" in vol or vol.endswith(":/root") for vol in volumes),
            f"docker-compose.yml must not mount under /root: {volumes}",
        )
        self.assertIn(
            f"hf_cache:{hf_home}",
            volumes,
            f"docker-compose.yml must mount hf_cache to Dockerfile HF_HOME ({hf_home})",
        )
        self.assertIn("127.0.0.1:4200:4200", service.get("ports", []))
        self.assertIn("./data/runtime:/alexandria/runtime", volumes)


if __name__ == "__main__":
    unittest.main()
