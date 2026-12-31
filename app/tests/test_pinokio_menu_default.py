"""Pinokio launcher keeps Start as default after an interrupted install when app/env works (#3809)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import venv

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_APP_MODULES = (
    "fastapi",
    "uvicorn",
    "starlette",
    "pydantic",
    "aiofiles",
    "requests",
    "openai",
    "numpy",
    "soundfile",
    "pydub",
    "rapidfuzz",
    "h11",
    "httpcore2",
    "httpx2",
)
# What an installed app offers after Start and its repair entry, in order.
STANDARD_INSTALLED_ACTIONS = [
    ("Open Voicelines", "voicelines"),
    ("Update", "update.js"),
    ("Reinstall", "install.js"),
    ("Reset", "reset.js"),
]


def _site_packages(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Lib" / "site-packages"
    candidates = sorted((env_dir / "lib").glob("python*/site-packages"))
    if not candidates:
        raise AssertionError(f"Could not locate site-packages inside {env_dir}")
    return candidates[0]


def _env_python(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


class PinokioMenuFixture(unittest.TestCase):
    """A temporary checkout with the real launcher and a configurable Python environment."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "checkout"
        self.root.mkdir()
        shutil.copy2(ROOT / "pinokio.js", self.root / "pinokio.js")
        self._write_file(self.root / "app" / "app.py", "print('placeholder app')\n")

    def _write_file(self, path: Path, text: str, executable: bool = False) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if executable and os.name != "nt":
            path.chmod(0o700)
        return path

    def _make_venv(
        self,
        root: Path | None = None,
        *,
        modules: tuple[str, ...] = REQUIRED_APP_MODULES,
        overrides: dict[str, str] | None = None,
        link_real_site: bool = False,
    ) -> Path:
        target_root = root or self.root
        env_dir = target_root / "app" / "env"
        if env_dir.exists() or env_dir.is_symlink():
            if env_dir.is_dir() and not env_dir.is_symlink():
                shutil.rmtree(env_dir)
            else:
                env_dir.unlink()
        venv.EnvBuilder(with_pip=False, symlinks=(os.name != "nt")).create(env_dir)
        site = _site_packages(env_dir)
        site.mkdir(parents=True, exist_ok=True)
        if link_real_site:
            paths = []
            for key in ("purelib", "platlib"):
                value = sysconfig.get_path(key)
                if value and value not in paths:
                    paths.append(value)
            (site / "real_env.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")
        else:
            overrides = overrides or {}
            for name in modules:
                pkg = site / name
                pkg.mkdir(parents=True, exist_ok=True)
                (pkg / "__init__.py").write_text(overrides.get(name, ""), encoding="utf-8")
        return env_dir

    def _add_complete_whisper(self, root: Path | None = None) -> None:
        target_root = root or self.root
        self._write_file(target_root / "models" / "whisper.cpp" / "ggml-small.en.bin", "model-bytes")
        binary_rel = (
            "whisper.cpp/build/bin/Release/whisper-cli.exe"
            if os.name == "nt"
            else "whisper.cpp/build/bin/whisper-cli"
        )
        self._write_file(target_root / binary_rel, "binary-bytes", executable=True)

    def _write_optional_python(self, name: str, script: str = "process.exit(0)") -> Path:
        return self._write_file(self.root / name, f"#!/usr/bin/env node\n{script}\n", executable=True)

    def _run_menu(
        self,
        *,
        root: Path | None = None,
        kernel: dict[str, str] | None = None,
        running: dict[str, bool] | None = None,
        local: dict[str, dict] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> list[dict]:
        target_root = root or self.root
        script = r"""
const fs = require('fs');
const path = require('path');
const [root, runningJson, localJson, kernelJson] = process.argv.slice(1);
const running = JSON.parse(runningJson);
const local = JSON.parse(localJson);
const kernel = JSON.parse(kernelJson);
// Windows needs an explicit interpreter for the POSIX fixtures' Node shebangs.
if (process.platform === 'win32' && ['darwin', 'linux'].includes(kernel.platform)) {
  const cp = require('child_process');
  const { promisify } = require('util');
  const run = promisify(cp.execFile);
  cp.execFile = cp.execFile.bind(cp);
  cp.execFile[promisify.custom] = (file, args, opts) => file.endsWith('.exe')
    ? run(file, args, opts)
    : run(process.execPath, [file, ...args], opts);
}
const launcher = require(path.join(root, 'pinokio.js'));
const info = {
  exists: rel => fs.existsSync(path.join(root, rel)),
  running: name => Boolean(running[name]),
  local: name => local[name] || null,
};
launcher.menu(kernel, info).then(
  items => process.stdout.write(JSON.stringify(items)),
  err => {
    console.error(err && err.stack ? err.stack : String(err));
    process.exit(1);
  }
);
"""
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        output = subprocess.check_output(
            [
                "node",
                "-e",
                script,
                str(target_root),
                json.dumps(running or {}),
                json.dumps(local or {}),
                json.dumps(kernel or {}),
            ],
            text=True,
            encoding="utf-8",
            env=env,
            timeout=30,
        )
        return json.loads(output)

    def _assert_start_default_repair_second(self, menu: list[dict], expected_repair_text: str) -> None:
        self.assertGreaterEqual(len(menu), 2)
        self.assertEqual("start.js", menu[0]["href"])
        self.assertEqual("Start", menu[0]["text"])
        self.assertIs(True, menu[0].get("default"))
        self.assertEqual("install.js", menu[1]["href"])
        self.assertEqual(expected_repair_text, menu[1]["text"])
        self.assertFalse(menu[1].get("default"))
        defaults = [item for item in menu if item.get("default")]
        self.assertEqual(1, len(defaults))
        self.assertEqual("start.js", defaults[0]["href"])

    def _assert_repair_first_no_default(self, menu: list[dict]) -> None:
        self.assertGreaterEqual(len(menu), 2)
        self.assertEqual("install.js", menu[0]["href"])
        self.assertEqual("Repair app Python environment", menu[0]["text"])
        self.assertEqual("start.js", menu[1]["href"])
        self.assertIs(False, menu[1].get("default"))
        self.assertFalse(any(item.get("default") for item in menu))


class PinokioMenuDefaultTests(PinokioMenuFixture):
    def test_interrupted_install_with_working_app_env_keeps_start_default_and_repair_second(self) -> None:
        env_dir = self._make_venv()
        self._write_file(self.root / "app" / ".whisper-install-pending", "Whisper install in progress or incomplete.\n")

        menu = self._run_menu()

        self._assert_start_default_repair_second(menu, "Repair bundled Whisper installation")
        # Probe runs with -B so it never leaves bytecode behind in app/env.
        self.assertFalse((_site_packages(env_dir) / "fastapi" / "__pycache__").exists())
        self.assertFalse((_site_packages(env_dir) / "uvicorn" / "__pycache__").exists())
        # Remaining installed actions stay intact.
        texts = [item["text"] for item in menu]
        for expected in ("Open Voicelines", "Update", "Reinstall", "Reset"):
            self.assertIn(expected, texts)

    def test_installed_menu_offers_only_the_standard_actions(self) -> None:
        """An installed app must not offer the checkpoint runner or fixed GGUF models (#4639)."""
        self._make_venv()
        app_file = self.root / "app" / "app.py"
        move = self.root / "app" / ".env-next"
        start = ("Start", "start.js")
        finish = ("Finish the Python update", "install.js")
        cases = (
            (True, False, [start, ("Repair bundled Whisper installation", "install.js")], [start]),
            (True, True, [start, finish], [start]),
            (False, False, [("Repair app Python environment", "install.js"), start], []),
            (False, True, [finish, start], [finish]),
        )
        for ready, moving, first_entries, default in cases:
            with self.subTest(ready=ready, moving=moving):
                app_file.write_text("print('placeholder app')\n" if ready else "", encoding="utf-8")
                if moving:
                    move.mkdir(exist_ok=True)
                elif move.exists():
                    move.rmdir()

                menu = self._run_menu()

                self.assertEqual(
                    first_entries + STANDARD_INSTALLED_ACTIONS,
                    [(item["text"], item["href"]) for item in menu],
                )
                self.assertEqual(default, [(item["text"], item["href"]) for item in menu if item.get("default")])
                # Params and nested menus can also start a script or name a model.
                whole_menu = json.dumps(menu).lower()
                for removed in ("run_stage4_checkpoint", "start_llm", ".gguf"):
                    self.assertNotIn(removed, whole_menu)

    def test_scripts_started_by_hand_show_only_while_they_run(self) -> None:
        self._make_venv()
        for script, label in (
            ("start_llm.js", "LLM Server"),
            ("run_stage4_checkpoint.js", "Stage 4 Checkpoint Running"),
        ):
            with self.subTest(script=script):
                view = self._run_menu(running={script: True})[0]
                self.assertEqual((label, script, True), (view["text"], view["href"], view.get("default")))
                self.assertNotIn(script, [item["href"] for item in self._run_menu()])

    def test_interrupted_install_with_real_installed_site_packages_keeps_start_default(self) -> None:
        self._make_venv(link_real_site=True)
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")

        menu = self._run_menu()

        self._assert_start_default_repair_second(menu, "Repair bundled Whisper installation")

    def test_interrupted_install_variants_with_working_app_env_keep_start_default(self) -> None:
        self._make_venv(overrides={"fastapi": "print('noisy warning before ok')\n"})

        # Case 1: pending marker even when old whisper files exist on disk.
        self._add_complete_whisper()
        pending = self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
        self._write_file(self.root / "app" / ".whisper-install-ok", "stale\n")
        self._assert_start_default_repair_second(self._run_menu(), "Repair bundled Whisper installation")

        # Case 2: pending cleared, but whisper model is empty (0 bytes).
        pending.unlink()
        self._write_file(self.root / "models" / "whisper.cpp" / "ggml-small.en.bin", "")
        self._assert_start_default_repair_second(self._run_menu(), "Repair bundled Whisper installation")

        # Case 3: whisper missing and .preparer_env-next exists -> still Start default, Whisper repair second.
        self._write_file(self.root / ".preparer_env-next" / "pyvenv.cfg", "home = x\n")
        self._assert_start_default_repair_second(self._run_menu(), "Repair bundled Whisper installation")

        # Case 4: checkout path with spaces still succeeds.
        spaced_root = Path(self.temp.name) / "alexandria dir with spaces"
        spaced_root.mkdir()
        shutil.copy2(ROOT / "pinokio.js", spaced_root / "pinokio.js")
        self._write_file(spaced_root / "app" / "app.py", "print('placeholder')\n")
        self._make_venv(root=spaced_root)
        self._write_file(spaced_root / "app" / ".whisper-install-pending", "pending\n")
        self._assert_start_default_repair_second(
            self._run_menu(root=spaced_root),
            "Repair bundled Whisper installation",
        )

    def test_fresh_install_without_app_env_defaults_to_install(self) -> None:
        # Clean first-time install.
        menu = self._run_menu()
        self.assertEqual(1, len(menu))
        self.assertEqual("install.js", menu[0]["href"])
        self.assertEqual("Install", menu[0]["text"])
        self.assertIs(True, menu[0].get("default"))

        # Interrupted first-time install before activate swaps .env-next into app/env.
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
        self._write_file(self.root / "app" / ".env-next" / "pyvenv.cfg", "home = x\n")
        interrupted_fresh = self._run_menu()
        self.assertEqual(1, len(interrupted_fresh))
        self.assertEqual("install.js", interrupted_fresh[0]["href"])
        self.assertEqual("Install", interrupted_fresh[0]["text"])
        self.assertIs(True, interrupted_fresh[0].get("default"))

    def test_update_stopped_between_its_two_renames_offers_to_finish(self) -> None:
        """app/env is gone for that moment, but the old environment is still there (#4229)."""
        for folders, label, icon in (
            ((".env-previous", ".env-next"), "Finish the Python update", "fa-triangle-exclamation"),
            # No update is open here: a first install that stopped, and a finished update whose app/env a user deleted.
            ((".env-next",), "Install", "fa-plug"),
            ((".env-previous",), "Install", "fa-plug"),
        ):
            for pending in (False, True):
                with self.subTest(folders=folders, whisper_pending=pending):
                    shutil.rmtree(self.root / "app")
                    self._write_file(self.root / "app" / "app.py", "print('placeholder app')\n")
                    for folder in folders:
                        self._write_file(self.root / "app" / folder / "pyvenv.cfg", "home = x\n")
                    if pending:
                        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
                    menu = self._run_menu()
                    self.assertEqual(
                        [(label, "install.js", True, f"fa-solid {icon}")],
                        [(item["text"], item["href"], item.get("default"), item["icon"]) for item in menu],
                    )
        # While the installer runs, the menu shows that and nothing else.
        self._write_file(self.root / "app" / ".env-next" / "pyvenv.cfg", "home = x\n")
        self.assertEqual(["Installing"], [item["text"] for item in self._run_menu(running={"install.js": True})])

    def test_cache_reset_leaves_app_repair_first_even_with_a_pending_preparer(self) -> None:
        python = _env_python(self._make_venv())
        self._add_complete_whisper()
        python.unlink()
        self._assert_repair_first_no_default(self._run_menu())
        if os.name != "nt":
            python.symlink_to(self.root / "cache" / "deleted-python")
        self._write_file(self.root / ".preparer_env-next" / "pyvenv.cfg", "home = x\n")
        self._assert_repair_first_no_default(self._run_menu())

    def test_optional_python_repairs_keep_start_default_on_the_right_platform(self) -> None:
        self._make_venv()
        self._add_complete_whisper()
        apple = {"platform": "darwin", "arch": "arm64"}
        amd = {"platform": "linux", "gpu": "amd"}
        whisper = "Repair bundled Whisper installation"
        mlx = "Repair MLX Python environment"
        preparer = "Repair the Preparer and bundled Whisper"
        self._write_file(self.root / "preparer_env" / "pyvenv.cfg", "home = x\n")
        self._write_file(self.root / "mlx_env" / "bin" / "python", "", executable=True)
        versioned = self._write_optional_python("mlx_env/bin/python3.11")
        for kernel, label in (
            (apple, mlx), (amd, preparer), (dict(apple, arch="x64"), whisper),
            (dict(apple, platform="linux"), whisper), (dict(amd, gpu="nvidia"), whisper),
            (dict(amd, platform="win32"), whisper),
        ):
            with self.subTest(kernel=kernel):
                self._assert_start_default_repair_second(self._run_menu(kernel=kernel), label)

        self._write_optional_python("preparer_env/bin/python")
        self._write_optional_python("mlx_env/bin/python")
        versioned.unlink()
        self._assert_start_default_repair_second(self._run_menu(kernel=apple), mlx)
        self._write_optional_python("mlx_env/bin/python3.11")
        for kernel in (apple, amd):
            self._assert_start_default_repair_second(self._run_menu(kernel=kernel), whisper)

    def test_optional_python_that_exits_with_an_error_names_its_environment(self) -> None:
        self._make_venv()
        self._add_complete_whisper()
        apple = {"platform": "darwin", "arch": "arm64"}
        amd = {"platform": "linux", "gpu": "amd"}
        cases = (
            ("mlx_env/bin/python", apple, "Repair MLX Python environment"),
            ("mlx_env/bin/python3.11", apple, "Repair MLX Python environment"),
            ("preparer_env/bin/python", amd, "Repair the Preparer and bundled Whisper"),
        )
        for name, _, _ in cases:
            self._write_optional_python(name)
        for name, kernel, label in cases:
            with self.subTest(name=name):
                self._write_optional_python(name, "process.exit(1)")
                self._assert_start_default_repair_second(self._run_menu(kernel=kernel), label)
            self._write_optional_python(name)

        # The second launch can throw ENOEXEC while the first process is still running.
        self._write_optional_python("mlx_env/bin/python", "process.exit(1)")
        (self.root / "mlx_env/bin/python3.11").write_bytes(b"\xff\x00\xa9\x11\x00")
        self._assert_start_default_repair_second(self._run_menu(kernel=apple), "Repair MLX Python environment")

    def test_stalled_preparer_python_keeps_start_default_and_offers_repair(self) -> None:
        self._make_venv()
        self._add_complete_whisper()
        self._write_optional_python("preparer_env/bin/python", "setTimeout(() => process.exit(0), 5000)")
        self._assert_start_default_repair_second(
            self._run_menu(kernel={"platform": "linux", "gpu": "amd"}),
            "Repair the Preparer and bundled Whisper",
        )

    def test_broken_or_incomplete_app_env_does_not_default_to_start(self) -> None:
        # Empty app/env directory.
        (self.root / "app" / "env").mkdir(parents=True)
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
        self._assert_repair_first_no_default(self._run_menu())

        # app/env is a regular file instead of a directory.
        shutil.rmtree(self.root / "app" / "env")
        self._write_file(self.root / "app" / "env", "not a directory")
        self._assert_repair_first_no_default(self._run_menu())

        # Empty venv created by uv/Pinokio before installing any packages.
        self._make_venv(modules=())
        self._assert_repair_first_no_default(self._run_menu())

        # Outer PYTHONPATH poisoning must not trick isolated -I probe.
        poison = Path(self.temp.name) / "poison_site"
        for name in REQUIRED_APP_MODULES:
            self._write_file(poison / name / "__init__.py", "")
        self._assert_repair_first_no_default(self._run_menu(extra_env={"PYTHONPATH": str(poison)}))

        # Local app/ shadowing files must not trick isolated -I probe.
        for name in REQUIRED_APP_MODULES:
            self._write_file(self.root / "app" / f"{name}.py", "")
        self._assert_repair_first_no_default(self._run_menu())
        for name in REQUIRED_APP_MODULES:
            (self.root / "app" / f"{name}.py").unlink()

        # Partial install with only torch (stopped before requirements.txt).
        self._make_venv(modules=("torch",))
        self._assert_repair_first_no_default(self._run_menu())

    def test_missing_any_required_package_or_broken_import_or_entry_rejects_start_default(self) -> None:
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")

        # Dropping any single required startup package makes app/env unready.
        for missing in REQUIRED_APP_MODULES:
            with self.subTest(missing=missing):
                remaining = tuple(name for name in REQUIRED_APP_MODULES if name != missing)
                self._make_venv(modules=remaining)
                self._assert_repair_first_no_default(self._run_menu())

        # Broken import in fastapi or uvicorn fails even though module spec exists.
        for broken in ("fastapi", "uvicorn"):
            with self.subTest(broken_import=broken):
                self._make_venv(overrides={broken: "raise ImportError('broken wheel')\n"})
                self._assert_repair_first_no_default(self._run_menu())

        # Silent exit 0 without printing sentinel token must not pass.
        self._make_venv(overrides={"fastapi": "import sys; sys.exit(0)\n"})
        self._assert_repair_first_no_default(self._run_menu())

        # Working venv, but app/app.py is empty or missing.
        self._make_venv()
        self._write_file(self.root / "app" / "app.py", "")
        self._assert_repair_first_no_default(self._run_menu())
        (self.root / "app" / "app.py").unlink()
        self._assert_repair_first_no_default(self._run_menu())

        # Restore app/app.py, replace python binary with corrupt / 0-byte file.
        self._write_file(self.root / "app" / "app.py", "print('placeholder')\n")
        py_bin = _env_python(self.root / "app" / "env")
        py_bin.unlink()
        self._write_file(py_bin, "not a python executable", executable=True)
        self._assert_repair_first_no_default(self._run_menu())
        py_bin.unlink()
        self._write_file(py_bin, "", executable=True)
        self._assert_repair_first_no_default(self._run_menu())

    def test_installed_menu_checks_live_python_even_with_whisper_or_an_unfinished_move(self) -> None:
        marker = Path(self.temp.name) / "probe_ran.txt"
        self._make_venv(overrides={"fastapi": f"open({str(marker)!r}, 'w').write('ran')\n"})

        self._add_complete_whisper()
        self._assert_start_default_repair_second(self._run_menu(), "Repair bundled Whisper installation")
        self.assertTrue(marker.exists())
        marker.unlink()

        self._write_file(self.root / ".preparer_env-next" / "pyvenv.cfg", "home = x\n")
        self._assert_start_default_repair_second(self._run_menu(), "Finish installing the Preparer")
        self.assertTrue(marker.exists())
        marker.unlink()

        self._write_file(self.root / "app" / ".env-next" / "pyvenv.cfg", "home = x\n")
        self._assert_start_default_repair_second(self._run_menu(), "Finish the Python update")
        self.assertTrue(marker.exists())

    def test_broken_live_python_defaults_to_finish_only_during_a_move(self) -> None:
        self._make_venv(overrides={"fastapi": "raise ImportError('broken wheel')\n"})
        self._add_complete_whisper()
        self._assert_repair_first_no_default(self._run_menu())
        self._write_file(self.root / "app" / ".env-next" / "pyvenv.cfg", "home = x\n")
        for pending in (False, True):
            with self.subTest(whisper_pending=pending):
                if pending:
                    self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
                menu = self._run_menu()
                self.assertEqual(["install.js", "start.js"], [item["href"] for item in menu[:2]])
                self.assertEqual(["Finish the Python update", "Start"], [item["text"] for item in menu[:2]])
                self.assertEqual([menu[0]], [item for item in menu if item.get("default")])

    def test_timed_out_import_keeps_start_default(self) -> None:
        self._make_venv(overrides={"fastapi": "import time\ntime.sleep(60)\n"})
        # Exercise Node's real timeout and kill signal without waiting ten seconds per case.
        preload = self._write_file(self.root / "timeout.js", """
const cp = require('child_process');
const run = cp.execFile;
cp.execFile = (file, args, opts, done) => run(file, args, { ...opts, timeout: 100 }, done);
""")
        env = {"NODE_OPTIONS": f'--require="{preload.as_posix()}"'}
        self._assert_start_default_repair_second(self._run_menu(extra_env=env), "Repair bundled Whisper installation")
        self._write_file(self.root / "app" / ".env-next" / "pyvenv.cfg", "home = x\n")
        self._assert_start_default_repair_second(self._run_menu(extra_env=env), "Finish the Python update")

    def test_running_state_menus_are_preserved(self) -> None:
        marker = Path(self.temp.name) / "probe_ran_while_running.txt"
        self._make_venv(overrides={"fastapi": f"open({str(marker)!r}, 'w').write('ran')\n"})
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")

        cases = (
            ({"install.js": True}, {}, [("Installing", "install.js", True)]),
            ({"start.js": True}, {}, [("Starting", "start.js", True)]),
            (
                {"start.js": True},
                {"start.js": {"url": "http://127.0.0.1:4200"}},
                [("Open Web UI", "http://127.0.0.1:4200", True), ("Terminal", "start.js", False)],
            ),
            (
                {"start.js": True, "start_llm.js": True},
                {"start.js": {"url": "http://127.0.0.1:4200"}},
                [
                    ("Open Web UI", "http://127.0.0.1:4200", True),
                    ("Terminal", "start.js", False),
                    ("LLM Server", "start_llm.js", False),
                ],
            ),
            (
                {"start_llm.js": True},
                {},
                [("LLM Server", "start_llm.js", True), ("Start App", "start.js", False)],
            ),
            (
                {"run_stage4_checkpoint.js": True},
                {},
                [("Stage 4 Checkpoint Running", "run_stage4_checkpoint.js", True)],
            ),
            ({"reset.js": True}, {}, [("Resetting", "reset.js", True)]),
            ({"update.js": True}, {}, [("Updating", "update.js", True)]),
        )
        for running, local, expected in cases:
            with self.subTest(running=running, local=local):
                menu = self._run_menu(running=running, local=local)
                actual = [(item["text"], item["href"], bool(item.get("default"))) for item in menu]
                self.assertEqual(expected, actual)
        self.assertFalse(marker.exists())

    def test_empty_namespace_dir_rejects_start_default(self) -> None:
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
        for empty_pkg in ("numpy", "rapidfuzz"):
            with self.subTest(empty_pkg=empty_pkg):
                remaining = tuple(name for name in REQUIRED_APP_MODULES if name != empty_pkg)
                env_dir = self._make_venv(modules=remaining)
                (_site_packages(env_dir) / empty_pkg).mkdir(parents=True, exist_ok=True)
                self._assert_repair_first_no_default(self._run_menu())

    def test_exec_file_options_and_win32_python_path(self) -> None:
        self._write_file(self.root / "app" / ".whisper-install-pending", "pending\n")
        script = r"""
const cp = require('child_process');
const fs = require('fs');
const path = require('path');
const { promisify } = require('util');
const [root, platform] = process.argv.slice(1);
let captured = null;
const fakeExecFile = (file, args, opts, cb) => {
  captured = { file, args, opts };
  cb(null, 'ALEXANDRIA_APP_ENV_OK\n', '');
};
fakeExecFile[promisify.custom] = async (file, args, opts) => {
  captured = { file, args, opts };
  return { stdout: 'ALEXANDRIA_APP_ENV_OK\n', stderr: '' };
};
cp.execFile = fakeExecFile;
Object.defineProperty(process, 'platform', { value: platform });
const modulePath = path.join(root, 'pinokio.js');
delete require.cache[require.resolve(modulePath)];
const launcher = require(modulePath);
const info = {
  exists: rel => fs.existsSync(path.join(root, rel)),
  running: () => false,
  local: () => null,
};
launcher.menu({}, info).then(items => {
  process.stdout.write(JSON.stringify({ captured, items }));
}, err => {
  console.error(err);
  process.exit(1);
});
"""
        # POSIX python path and execFile hardening options.
        posix_py = self._write_file(self.root / "app" / "env" / "bin" / "python", "stub", executable=True)
        out = subprocess.check_output(
            ["node", "-e", script, str(self.root), "linux"],
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        posix_res = json.loads(out)
        self.assertEqual(posix_py.resolve(), Path(posix_res["captured"]["file"]).resolve())
        self.assertEqual(["-I", "-B", "-c"], posix_res["captured"]["args"][:3])
        self.assertEqual(10000, posix_res["captured"]["opts"]["timeout"])
        self.assertEqual("SIGKILL", posix_res["captured"]["opts"]["killSignal"])
        self.assertEqual(1024 * 1024, posix_res["captured"]["opts"]["maxBuffer"])
        self.assertIs(True, posix_res["captured"]["opts"]["windowsHide"])
        self._assert_start_default_repair_second(posix_res["items"], "Repair bundled Whisper installation")

        # win32 rejects bin/python-only env and accepts Scripts/python.exe.
        out_missing = subprocess.check_output(
            ["node", "-e", script, str(self.root), "win32"],
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        missing_res = json.loads(out_missing)
        self.assertIsNone(missing_res["captured"])
        self._assert_repair_first_no_default(missing_res["items"])

        win_py = self._write_file(self.root / "app" / "env" / "Scripts" / "python.exe", "stub", executable=True)
        out_win = subprocess.check_output(
            ["node", "-e", script, str(self.root), "win32"],
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        win_res = json.loads(out_win)
        self.assertEqual(win_py.resolve(), Path(win_res["captured"]["file"]).resolve())
        self.assertEqual("SIGKILL", win_res["captured"]["opts"]["killSignal"])
        self._assert_start_default_repair_second(win_res["items"], "Repair bundled Whisper installation")


if __name__ == "__main__":
    unittest.main()
