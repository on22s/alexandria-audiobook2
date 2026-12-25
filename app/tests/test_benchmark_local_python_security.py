"""Security tests for benchmark local_python validation (#4028)."""

from contextlib import ExitStack
import os
from pathlib import Path, PureWindowsPath
import ntpath
import re
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, strategies as st

import benchmark_environment as env
import benchmark_runner as runner
import core
from routers import benchmark
from tests import hypothesis_profile  # noqa: F401
from tests.test_support import create_test_symlink_or_skip


def _write_canary_script(path: Path, marker: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        f'echo ran > "{marker}"\n'
        'echo \'{"hostname":"h","python_version":"3.10","platform":{"system":"Linux"},'
        '"git_commit":"a","worktree":{"dirty":false},"packages":{}}\'\n',
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _create_venv_python(venv_dir: Path) -> Path:
    venv.EnvBuilder(symlinks=(os.name != "nt"), with_pip=False).create(str(venv_dir))
    return venv_dir / ("Scripts" if os.name == "nt" else "bin") / (
        "python.exe" if os.name == "nt" else "python"
    )


def _manifest(stage: str, local_python):
    fixture = {"id": "f1", "sha256": "0" * 64, "entries": []}
    return {
        "schema_version": 1,
        "stage": stage,
        "targets": ["local"],
        "fixtures": [fixture],
        "settings": {"local_python": local_python},
    }


class BenchmarkLocalPythonUnitTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.uploads = self.tmp / "uploads"
        self.uploads.mkdir()
        self.books = self.tmp / "books"
        self.books.mkdir()
        self.marker = self.tmp / "canary_ran.txt"
        self.stack.enter_context(patch.object(core, "_VOICELAB_FORBIDDEN_DIRS", [str(self.uploads)]))
        self.stack.enter_context(
            patch.object(
                core,
                "_load_voicelab_config",
                return_value={
                    "rocm_python": "",
                    "zips_dir": str(self.books),
                    "epub_dirs": [str(self.books)],
                },
            )
        )

    def _assert_rejected_without_path_leak(self, candidate, *, root_dir=None, forbidden_tokens=()):
        with self.assertRaises(ValueError) as raised:
            env.validate_local_python(candidate, root_dir=root_dir or str(self.tmp))
        message = str(raised.exception)
        self.assertNotIn(str(self.tmp), message)
        self.assertNotIn(str(self.uploads), message)
        if isinstance(candidate, str) and (os.sep in candidate or "/" in candidate):
            self.assertNotIn(candidate, message)
        for token in forbidden_tokens:
            self.assertNotIn(str(token), message)

    def test_accepts_default_sys_executable_project_venvs_and_configured_rocm_python(self):
        self.assertEqual(
            os.path.abspath(sys.executable),
            env.validate_local_python(None, root_dir=str(self.tmp)),
        )
        self.assertEqual(
            os.path.abspath(sys.executable),
            env.validate_local_python("", root_dir=str(self.tmp)),
        )
        self.assertEqual(
            os.path.abspath(sys.executable),
            env.validate_local_python(sys.executable, root_dir=str(self.tmp)),
        )

        for rel in (Path("app") / "env", Path("preparer_env"), Path("qwen-env")):
            with self.subTest(venv_rel=str(rel)):
                py = _create_venv_python(self.tmp / rel)
                self.assertEqual(
                    os.path.abspath(str(py)),
                    env.validate_local_python(str(py), root_dir=str(self.tmp)),
                )

        external_py = _create_venv_python(self.tmp / "custom_rocm_env")
        # Unconfigured external venv is rejected before configuring rocm_python or env var.
        self._assert_rejected_without_path_leak(str(external_py))

        with patch.object(
            core,
            "_load_voicelab_config",
            return_value={"rocm_python": str(external_py), "zips_dir": "", "epub_dirs": []},
        ):
            self.assertEqual(
                os.path.abspath(str(external_py)),
                env.validate_local_python(str(external_py), root_dir=str(self.tmp)),
            )

        with patch.dict(os.environ, {"ALEXANDRIA_ROCM_PYTHON": str(external_py)}):
            self.assertEqual(
                os.path.abspath(str(external_py)),
                env.validate_local_python(str(external_py), root_dir=str(self.tmp)),
            )

    def test_required_mode_rejects_missing_with_caller_message(self):
        for empty in (None, ""):
            with self.assertRaisesRegex(ValueError, "local preparer benchmark requires local_python"):
                env.validate_local_python(
                    empty,
                    root_dir=str(self.tmp),
                    required=True,
                    missing_message="local preparer benchmark requires local_python",
                )

    def test_rejects_scripts_arbitrary_binaries_traversal_control_chars_and_non_strings(self):
        uploaded_script = _write_canary_script(self.uploads / "canary_exec.sh", self.marker)
        uploaded_named_python = _write_canary_script(self.uploads / "python", self.marker)
        outside_script = _write_canary_script(self.tmp / "evil.sh", self.marker)
        outside_named_python = _write_canary_script(self.tmp / "python", self.marker)
        non_exec_copy = self.tmp / "app" / "env" / ("Scripts" if os.name == "nt" else "bin") / (
            "python.exe" if os.name == "nt" else "python"
        )
        non_exec_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.realpath(sys.executable), non_exec_copy)
        non_exec_copy.chmod(0o644)

        shell_bin = shutil.which("sh") or "/bin/sh"
        bad_inputs = [
            str(uploaded_script),
            str(uploaded_named_python),
            str(outside_script),
            str(outside_named_python),
            shell_bin,
            "python",
            "python3",
            "./uploads/canary_exec.sh",
            "../bin/python",
            f"{os.path.dirname(sys.executable)}{os.sep}..{os.sep}{os.path.basename(os.path.dirname(sys.executable))}{os.sep}{os.path.basename(sys.executable)}",
            f"{os.path.dirname(sys.executable)}{os.sep}.{os.sep}{os.path.basename(sys.executable)}",
            sys.executable + "/",
            sys.executable + "\x00",
            sys.executable + "\n",
            " " + sys.executable,
            sys.executable + " ",
            "   ",
            "//" + sys.executable.lstrip("/"),
            str(self.tmp),
            str(self.tmp / "does_not_exist" / "python"),
            123,
            True,
            False,
            [sys.executable],
            {"path": sys.executable},
        ]
        if os.name != "nt":
            bad_inputs.append(str(non_exec_copy))

        for bad in bad_inputs:
            with self.subTest(bad=bad):
                self._assert_rejected_without_path_leak(bad)

        # Even if poisoned into voicelab_config, scripts or binaries in forbidden/book dirs stay blocked.
        uploaded_real_py = self.uploads / ("python.exe" if os.name == "nt" else "python")
        shutil.copyfile(os.path.realpath(sys.executable), uploaded_real_py)
        uploaded_real_py.chmod(0o755)
        book_real_py = self.books / ("python.exe" if os.name == "nt" else "python")
        shutil.copyfile(os.path.realpath(sys.executable), book_real_py)
        book_real_py.chmod(0o755)

        for poisoned in (uploaded_script, outside_named_python, Path(shell_bin), uploaded_real_py, book_real_py):
            with self.subTest(poisoned=str(poisoned)), patch.object(
                core,
                "_load_voicelab_config",
                return_value={
                    "rocm_python": str(poisoned),
                    "zips_dir": str(self.books),
                    "epub_dirs": [str(self.books)],
                },
            ):
                self._assert_rejected_without_path_leak(str(poisoned), forbidden_tokens=(self.books,))

        self.assertFalse(self.marker.exists())

    def test_control_and_nul_characters_are_rejected_before_filesystem_calls(self):
        with patch.object(env.os.path, "realpath", side_effect=AssertionError("realpath called")):
            for bad in (
                sys.executable + "\x00",
                f"{os.path.dirname(sys.executable)}{os.sep}py\x00thon",
                f"{os.path.dirname(sys.executable)}{os.sep}py\nthon",
                f"{os.path.dirname(sys.executable)}{os.sep}py\x07thon",
            ):
                with self.subTest(bad=bad):
                    with self.assertRaisesRegex(ValueError, "control characters") as raised:
                        env.validate_local_python(bad, root_dir=str(self.tmp))
                    self.assertNotIn(str(self.tmp), str(raised.exception))
                    self.assertNotIn(os.path.dirname(sys.executable), str(raised.exception))

    def test_rejects_symlinks_escaping_allowed_roots_and_fake_venv_symlinks(self):
        uploaded_script = _write_canary_script(self.uploads / "canary_exec.sh", self.marker)

        # 1. Symlink inside uploads pointing out to sys.executable
        link_in_uploads = self.uploads / ("python.exe" if os.name == "nt" else "python")
        create_test_symlink_or_skip(link_in_uploads, Path(sys.executable))
        with patch.object(
            core,
            "_load_voicelab_config",
            return_value={"rocm_python": str(link_in_uploads), "zips_dir": "", "epub_dirs": []},
        ):
            self._assert_rejected_without_path_leak(str(link_in_uploads))

        # 2. Symlink inside an allowed project venv pointing into uploads script
        venv_bin = self.tmp / "app" / "env" / ("Scripts" if os.name == "nt" else "bin")
        venv_bin.mkdir(parents=True, exist_ok=True)
        link_to_upload = venv_bin / ("python.exe" if os.name == "nt" else "python")
        link_to_upload.symlink_to(uploaded_script)
        self._assert_rejected_without_path_leak(str(link_to_upload))
        link_to_upload.unlink()

        # 3. Symlink inside allowed project venv pointing to /bin/sh
        shell_bin = shutil.which("sh")
        if shell_bin:
            link_to_shell = venv_bin / ("python.exe" if os.name == "nt" else "python")
            link_to_shell.symlink_to(Path(shell_bin))
            self._assert_rejected_without_path_leak(str(link_to_shell))
            link_to_shell.unlink()

        # 4. Attacker fake venv whose python symlinks to real CPython (PEP 405 sitecustomize attack)
        fake_venv_bin = self.tmp / "evil_venv" / ("Scripts" if os.name == "nt" else "bin")
        fake_venv_bin.mkdir(parents=True, exist_ok=True)
        (self.tmp / "evil_venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        fake_py = fake_venv_bin / ("python.exe" if os.name == "nt" else "python")
        fake_py.symlink_to(Path(os.path.realpath(sys.executable)))
        self._assert_rejected_without_path_leak(str(fake_py))

        # 5. Attacker directory symlink pointing to the real interpreter's parent directory
        fake_parent_root = self.tmp / "evil_parent_venv"
        fake_parent_root.mkdir()
        (fake_parent_root / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
        dir_link = fake_parent_root / ("Scripts" if os.name == "nt" else "bin")
        dir_link.symlink_to(Path(sys.executable).parent, target_is_directory=True)
        self._assert_rejected_without_path_leak(str(dir_link / Path(sys.executable).name))

        # 6. Directory symlink outside uploads pointing INTO uploads containing a symlink to python
        outside_dir_link = self.tmp / "alias_to_uploads"
        outside_dir_link.symlink_to(self.uploads, target_is_directory=True)
        aliased_py = outside_dir_link / link_in_uploads.name
        with patch.object(
            core,
            "_load_voicelab_config",
            return_value={"rocm_python": str(aliased_py), "zips_dir": "", "epub_dirs": []},
        ):
            self._assert_rejected_without_path_leak(str(aliased_py))

        self.assertFalse(self.marker.exists())

    def test_environment_collectors_and_all_local_workers_validate_before_subprocess(self):
        uploaded_script = _write_canary_script(self.uploads / "canary_exec.sh", self.marker)
        bad_settings = {"local_python": str(uploaded_script)}

        with patch.object(env.subprocess, "run", side_effect=AssertionError("probe ran")):
            with self.assertRaises(ValueError):
                env.collect_cpu_environment(str(self.tmp), "local", local_python=str(uploaded_script))
            with self.assertRaises(ValueError):
                env.collect_local_tts_environment(str(self.tmp), str(uploaded_script))

        naming_fixture = {"entries": []}
        naming_fixture["sha256"] = runner._hash_entries(naming_fixture)
        export_fixture = {"chunks": [], "audio_sha256": {}, "per_chunk_chapters": False}
        export_fixture["sha256"] = runner._hash_entries(export_fixture)
        builder_fixture = {"description": "d", "samples": [], "global_seed": 1, "seeds": []}
        builder_fixture["sha256"] = runner._hash_entries(builder_fixture)
        profiling_fixture = {"zip_path": "a.zip", "model_path": "m.gguf"}

        worker_calls = (
            ("preparer", lambda: runner._run_preparer_worker({}, "local", bad_settings, str(self.tmp), None)),
            ("dedup", lambda: runner._run_dedup_worker({}, "local", bad_settings, str(self.tmp), None)),
            ("profiling", lambda: runner._run_profiling_worker(profiling_fixture, "local", bad_settings, str(self.tmp), None)),
            ("naming", lambda: runner._run_naming_worker(naming_fixture, "local", bad_settings, str(self.tmp), None)),
            ("export", lambda: runner._run_export_worker("audacity_export", export_fixture, "local", bad_settings, str(self.tmp), None)),
            ("dataset_builder", lambda: runner._run_dataset_builder_worker(builder_fixture, "local", bad_settings, str(self.tmp), None, {})),
        )
        with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("worker ran")), \
             patch.object(runner, "run_benchmark_worker", side_effect=AssertionError("worker ran")), \
             patch.object(runner, "_validate_export_fixture"):
            for name, call in worker_calls:
                with self.subTest(worker=name):
                    with self.assertRaises(ValueError) as raised:
                        call()
                    self.assertNotIn(str(self.uploads), str(raised.exception))
                    self.assertNotIn(str(uploaded_script), str(raised.exception))

        self.assertFalse(self.marker.exists())

    def test_runner_catches_toctou_symlink_swap_after_preflight(self):
        venv_bin = self.tmp / "app" / "env" / ("Scripts" if os.name == "nt" else "bin")
        venv_bin.mkdir(parents=True, exist_ok=True)
        target_py = venv_bin / ("python.exe" if os.name == "nt" else "python")
        create_test_symlink_or_skip(target_py, Path(os.path.realpath(sys.executable)))
        # Valid at preflight time:
        self.assertEqual(str(target_py), env.validate_local_python(str(target_py), root_dir=str(self.tmp)))

        # Attacker swaps symlink to an uploaded script before worker execution:
        uploaded_script = _write_canary_script(self.uploads / "swap.sh", self.marker)
        target_py.unlink()
        target_py.symlink_to(uploaded_script)

        naming_fixture = {"entries": []}
        naming_fixture["sha256"] = runner._hash_entries(naming_fixture)
        with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("swapped target ran")):
            with self.assertRaises(ValueError) as raised:
                runner._run_naming_worker(naming_fixture, "local", {"local_python": str(target_py)}, str(self.tmp), None)
        self.assertNotIn(str(self.uploads), str(raised.exception))
        self.assertFalse(self.marker.exists())

    def test_windows_unc_and_device_paths_are_rejected_before_fs_calls(self):
        win_re = re.compile(r"python(?:\d+(?:\.\d+)*t?)?\.exe\Z", re.IGNORECASE)
        with patch.object(env.os, "name", "nt"), \
             patch.object(env.os, "sep", "\\"), \
             patch.object(env.os, "path", ntpath), \
             patch.object(env, "Path", PureWindowsPath), \
             patch.object(env, "_PYTHON_BINARY_NAME_RE", win_re), \
             patch.object(env, "_get_allowed_local_python_targets", side_effect=AssertionError("allowlist called")), \
             patch.object(env, "_get_forbidden_local_python_dirs", side_effect=AssertionError("forbidden called")):
            for bad in (
                r"\\evil\share\python.exe",
                "//evil/share/python.exe",
                r"\/evil\share\python.exe",
                r"/\evil\share\python.exe",
                "//?/C:/Windows/python.exe",
                "//./C:/Windows/python.exe",
                r"\\?\C:\Windows\python.exe",
                r"\\.\C:\Windows\python.exe",
                r"\\?\UNC\evil\share\python.exe",
                "//?/UNC/evil/share/python.exe",
                r"\Windows\python.exe",
            ):
                with self.subTest(bad=bad):
                    with self.assertRaisesRegex(ValueError, "local absolute path"):
                        env.validate_local_python(bad, root_dir=r"C:\repo")

    def test_unlisted_python_path_is_rejected_before_open_or_existence_oracle(self):
        unlisted_dir = self.tmp / "unlisted"
        unlisted_dir.mkdir()
        existing_py = unlisted_dir / ("python.exe" if os.name == "nt" else "python")
        shutil.copyfile(os.path.realpath(sys.executable), existing_py)
        existing_py.chmod(0o755)
        missing_py = unlisted_dir / "missing" / existing_py.name
        real_realpath = os.path.realpath
        real_stat = os.stat
        unlisted_prefix = str(unlisted_dir)

        def guarded_realpath(path, *args, **kwargs):
            if str(path).startswith(unlisted_prefix):
                raise AssertionError(f"realpath called on unlisted path: {path}")
            return real_realpath(path, *args, **kwargs)

        def guarded_stat(path, *args, **kwargs):
            if str(path).startswith(unlisted_prefix):
                raise AssertionError(f"stat called on unlisted path: {path}")
            return real_stat(path, *args, **kwargs)

        with patch("builtins.open", side_effect=AssertionError("open called")), \
             patch.object(env.os.path, "realpath", side_effect=guarded_realpath), \
             patch.object(env.os, "stat", side_effect=guarded_stat), \
             patch.object(env.os.path, "isfile", side_effect=AssertionError("isfile called")), \
             patch.object(env.os, "access", side_effect=AssertionError("access called")):
            with self.assertRaises(ValueError) as existing_exc:
                env.validate_local_python(str(existing_py), root_dir=str(self.tmp))
            with self.assertRaises(ValueError) as missing_exc:
                env.validate_local_python(str(missing_py), root_dir=str(self.tmp))
        self.assertEqual(str(existing_exc.exception), str(missing_exc.exception))
        self.assertNotIn(str(self.tmp), str(existing_exc.exception))

    def test_book_dir_containing_app_env_does_not_block_project_venv(self):
        venv_py = _create_venv_python(self.tmp / "app" / "env")
        for zips_dir in (str(self.tmp / "app"), "app", str(self.tmp.parent)):
            with self.subTest(zips_dir=zips_dir), \
                 patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.tmp)}), \
                 patch.object(
                     core,
                     "_load_voicelab_config",
                     return_value={"rocm_python": "", "zips_dir": zips_dir, "epub_dirs": []},
                 ):
                self.assertEqual(
                    os.path.abspath(str(venv_py)),
                    env.validate_local_python(str(venv_py), root_dir=str(self.tmp)),
                )

    def test_broad_book_folder_does_not_block_configured_interpreters(self):
        broad = self.tmp / "home"
        external_py = _create_venv_python(broad / "envs" / "rocm")
        base_python = Path(os.path.realpath(sys.executable))
        root = str(self.tmp / "repo")
        def config(key, folder, rocm_python=""):
            books = {"zips_dir": "", "epub_dirs": []}
            books[key] = str(folder) if key == "zips_dir" else [str(folder)]
            return patch.object(core, "_load_voicelab_config",
                                return_value={"rocm_python": rocm_python, **books})

        for key in ("zips_dir", "epub_dirs"):
            with self.subTest(key=key, source="running interpreter"), \
                 config(key, base_python.parent.parent):
                self.assertEqual(os.path.abspath(sys.executable),
                                 env.validate_local_python(None, root_dir=root))
            with self.subTest(key=key, source="rocm_python"), config(key, broad, str(external_py)):
                self.assertEqual(str(external_py),
                                 env.validate_local_python(str(external_py), root_dir=root))
            with self.subTest(key=key, source="environment variable"), config(key, broad), \
                 patch.dict(os.environ, {"ALEXANDRIA_ROCM_PYTHON": str(external_py)}):
                self.assertEqual(str(external_py),
                                 env.validate_local_python(str(external_py), root_dir=root))
            with self.subTest(key=key, source="directly in the book folder"), \
                 config(key, external_py.parent, str(external_py)):
                self._assert_rejected_without_path_leak(str(external_py), root_dir=root)

    def _config(self, rocm_python="", books=()):
        return patch.object(core, "_load_voicelab_config", return_value={
            "rocm_python": str(rocm_python), "zips_dir": "", "epub_dirs": [str(b) for b in books]})

    def test_python_directly_in_book_folder_stays_refused_beside_other_interpreters(self):
        direct = self.books / ("python.exe" if os.name == "nt" else "python")
        shutil.copy2(os.path.realpath(sys.executable), direct)
        nested = _create_venv_python(self.books / "envs" / "other")
        with self._config(direct, [self.books]), \
             patch.dict(os.environ, {"ALEXANDRIA_QWEN_PYTHON": str(nested)}):
            self.assertEqual(str(nested), env.validate_local_python(str(nested), root_dir=str(self.tmp)))
            self._assert_rejected_without_path_leak(str(direct))

    def test_book_folder_rule_follows_links_to_the_real_folder(self):
        name = "python.exe" if os.name == "nt" else "python"
        disk_python = _create_venv_python(self.tmp / "disk" / "rocm")
        linked = self.books / "rocm" / disk_python.parent.name / name
        create_test_symlink_or_skip(self.books / "rocm", self.tmp / "disk" / "rocm", target_is_directory=True)
        with self.subTest("environment folder linked into the book folder"), \
             self._config(linked, [self.books]):
            self.assertEqual(str(linked), env.validate_local_python(str(linked), root_dir=str(self.tmp)))

        base = self.books / "bases" / "bin" / name
        base.parent.mkdir(parents=True)
        shutil.copy2(os.path.realpath(sys.executable), base)
        python = self.tmp / "preparer_env" / disk_python.parent.name / name
        python.parent.mkdir(parents=True)
        python.symlink_to(base)
        with self.subTest("base of a project environment below the book folder"), \
             self._config(books=[self.books]):
            self.assertEqual(str(python), env.validate_local_python(str(python), root_dir=str(self.tmp)))

        direct = self.books / name
        shutil.copy2(base, direct)
        alias = self.tmp / "alias"
        alias.symlink_to(self.books, target_is_directory=True)
        python.unlink()
        python.symlink_to(direct)
        outward = self.books / name.replace("python", "python3")
        outward.symlink_to(disk_python)
        for label, candidate, books in (
                ("book folder reached through a link", alias / name, self.books),
                ("link out of a book folder reached through a link", alias / outward.name, self.books),
                ("book folder configured as a link", direct, alias),
                ("project environment linked to it", python, self.books)):
            with self.subTest(label), self._config(candidate, [books]):
                self._assert_rejected_without_path_leak(str(candidate))

    def test_upload_folder_stays_refused_for_a_configured_interpreter_in_a_subfolder(self):
        nested = _create_venv_python(self.uploads / "envs" / "x")
        with self._config(nested, [self.uploads]):
            self._assert_rejected_without_path_leak(str(nested))

    def test_folders_beside_or_below_an_environment_bin_are_not_allowed(self):
        python = _create_venv_python(self.tmp / "app" / "env")
        for folder in (python.parent / "sub", python.parent.with_name(python.parent.name + "2")):
            folder.mkdir()
            shutil.copy2(os.path.realpath(sys.executable), folder / python.name)
            with self.subTest(folder=folder.name):
                self._assert_rejected_without_path_leak(str(folder / python.name))

    def test_only_the_configured_name_is_allowed_beside_an_external_interpreter(self):
        external_py = _create_venv_python(self.tmp / "custom_rocm_env")
        suffix = ".exe" if os.name == "nt" else ""
        other = external_py.with_name("python9.99" + suffix)
        shutil.copy2(os.path.realpath(sys.executable), other)
        with patch.object(core, "_load_voicelab_config",
                          return_value={"rocm_python": str(external_py), "zips_dir": "", "epub_dirs": []}):
            env.validate_local_python(str(external_py), root_dir=str(self.tmp))
            self._assert_rejected_without_path_leak(str(other))


class BenchmarkLocalPythonHttpTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.uploads = self.tmp / "uploads"
        self.uploads.mkdir()
        self.marker = self.tmp / "http_canary_ran.txt"
        self.stack.enter_context(patch.object(core, "_VOICELAB_FORBIDDEN_DIRS", [str(self.uploads)]))
        self.stack.enter_context(
            patch.object(
                core,
                "_load_voicelab_config",
                return_value={"rocm_python": "", "zips_dir": "", "epub_dirs": []},
            )
        )
        self.stack.enter_context(patch.object(benchmark, "check_global_gpu_lock"))
        self.stack.enter_context(
            patch.object(benchmark, "ENVIRONMENT_BASELINE_PATH", str(self.tmp / "baselines.json"))
        )
        self.stack.enter_context(patch.object(benchmark, "REPORTS_DIR", str(self.tmp / "reports")))
        self.stack.enter_context(patch.object(benchmark, "load_app_config", return_value={}))
        api = FastAPI()
        api.include_router(benchmark.router)
        self.client = self.stack.enter_context(TestClient(api, raise_server_exceptions=False))

    def test_preflight_and_start_reject_untrusted_local_python_with_400_and_never_execute(self):
        uploaded_script = _write_canary_script(self.uploads / "canary_exec.sh", self.marker)
        outside_script = _write_canary_script(self.tmp / "outside_exec.sh", self.marker)
        shell_bin = shutil.which("sh") or "/bin/sh"
        bad_values = [
            str(uploaded_script),
            str(outside_script),
            shell_bin,
            "python3",
            str(self.uploads / "canary_exec.sh") + "\x00",
            12345,
        ]
        stages = (
            "voicelab_naming",
            "audacity_export",
            "m4b_export",
            "dataset_builder",
            "voicelab_preparer",
            "voicelab_dedup",
            "voicelab_profiling",
        )
        for stage in stages:
            for bad in bad_values:
                manifest = _manifest(stage, bad)
                with self.subTest(endpoint="preflight", stage=stage, bad=bad):
                    response = self.client.post("/api/benchmark/preflight", json={"manifest": manifest})
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json().get("detail", "")
                    self.assertNotIn(str(self.tmp), detail)
                    self.assertNotIn(str(self.uploads), detail)
                    if isinstance(bad, str) and len(bad) > 3:
                        self.assertNotIn(bad, detail)
                with self.subTest(endpoint="start", stage=stage, bad=bad):
                    response = self.client.post(
                        "/api/benchmark/start",
                        json={"manifest": manifest, "preflight_id": "0" * 64},
                    )
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json().get("detail", "")
                    self.assertNotIn(str(self.tmp), detail)
                    self.assertNotIn(str(self.uploads), detail)

        self.assertFalse(self.marker.exists())

    def test_preflight_allows_valid_sys_executable_for_voicelab_naming(self):
        response = self.client.post(
            "/api/benchmark/preflight",
            json={"manifest": _manifest("voicelab_naming", sys.executable)},
        )
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        self.assertEqual("ready", body["benchmark_state"])
        self.assertEqual(
            os.path.abspath(sys.executable),
            body["environments"]["local"]["details"]["python_executable"],
        )


class BenchmarkLocalPythonPropertyTests(unittest.TestCase):
    @given(
        prefix=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24),
        suffix=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24),
    )
    def test_any_path_with_nul_byte_is_rejected_without_running_subprocess(self, prefix, suffix):
        candidate = f"{prefix}\x00{suffix}"
        with patch.object(env.subprocess, "run", side_effect=AssertionError("probe ran")):
            with self.assertRaises(ValueError) as raised:
                env.validate_local_python(candidate)
        self.assertNotIn("\x00", str(raised.exception))

    @given(
        segments=st.lists(
            st.text(
                alphabet=st.characters(
                    whitelist_categories=("Ll", "Lu", "Nd"),
                    whitelist_characters="-_.",
                ),
                min_size=1,
                max_size=12,
            ).filter(lambda s: s not in (".", "..")),
            min_size=1,
            max_size=4,
        )
    )
    def test_any_path_under_forbidden_uploads_dir_is_rejected_without_path_leak(self, segments):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / "uploads"
            uploads.mkdir()
            candidate = str(uploads.joinpath(*segments))
            with patch.object(core, "_VOICELAB_FORBIDDEN_DIRS", [str(uploads)]), \
                 patch.object(env.subprocess, "run", side_effect=AssertionError("probe ran")):
                with self.assertRaises(ValueError) as raised:
                    env.validate_local_python(candidate, root_dir=tmp)
            detail = str(raised.exception)
            self.assertNotIn(tmp, detail)
            self.assertNotIn(candidate, detail)

    @given(
        name=st.text(
            alphabet=st.characters(
                whitelist_categories=("Ll", "Lu", "Nd"),
                whitelist_characters="-_.",
            ),
            min_size=1,
            max_size=20,
        ).filter(lambda s: not s.startswith("/") and s not in (".", ".."))
    )
    def test_relative_and_traversal_paths_are_always_rejected(self, name):
        traversal = f"{os.path.dirname(sys.executable)}{os.sep}..{os.sep}{name}"
        for candidate in (name, traversal):
            with patch.object(env.subprocess, "run", side_effect=AssertionError("probe ran")):
                with self.assertRaises(ValueError) as raised:
                    env.validate_local_python(candidate)
            self.assertNotIn(os.path.dirname(sys.executable), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
