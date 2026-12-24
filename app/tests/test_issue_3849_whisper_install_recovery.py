"""#3849: Second Install finishes interrupted whisper.cpp and model fetches safely."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_support import get_isolated_git_environment, isolate_git_environment

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "verify_whisper_assets_under_test", ROOT / "tools" / "verify_whisper_assets.py",
)
VERIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFIER)

# Stand-in for Pinokio's whisper steps in install.js (rules from kernel/api/index.js).
RUN_INSTALL_WHISPER_STEPS = r"""
const fs = require('fs'), path = require('path');
const [, installPath, prepareOutput] = process.argv;
const desc = require(installPath);
const regex = e => {
  const m = /^\/(.+)\/([a-z]*)$/s.exec(e);
  return new RegExp(m[1], m[2] + 'g');
};
const start = desc.run.findIndex(s => String(s.params?.message || '').includes('verify_whisper_assets.py --prepare'));
const slice = desc.run.slice(start, start + 3);
const ran = [];
let input = null;
let stopped = false;
for (const step of slice) {
  if ('when' in step && !eval(step.when.slice(2, -2))) {
    input = null;
    continue;
  }
  ran.push({ method: step.method, params: step.params });
  if (step.method === 'shell.run' && String(step.params?.message || '').includes('--prepare')) {
    const printed = step.params.message + '\n' + prepareOutput;
    // Its default handlers read the output. The exit code alone stops nothing.
    if (/error:/i.test(printed) || /errno /i.test(printed)) {
      stopped = true;
      break;
    }
    const on = step.params.on || [];
    const seen = on.map(h => [...printed.matchAll(regex(h.event))][0]).filter(Boolean);
    input = { event: seen[0] || null };
  } else {
    input = null;
  }
}
process.stdout.write(JSON.stringify({ ran, stopped }));
"""


class WhisperInstallRecoveryTests(unittest.TestCase):
    def setUp(self):
        isolate_git_environment(self)
        self.env = get_isolated_git_environment()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.remote = self.base / "remote_whisper"
        self.remote.mkdir()
        (self.remote / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.14)\n", encoding="utf-8")
        (self.remote / "whisper.c").write_text("int whisper_ok(void) { return 1; }\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(self.remote)], check=True, env=self.env)
        subprocess.run(["git", "-C", str(self.remote), "add", "."], check=True, env=self.env)
        subprocess.run(
            ["git", "-C", str(self.remote), "-c", "user.name=Fixture",
             "-c", "user.email=fixture@example.test", "commit", "-qm", "pinned"],
            check=True, env=self.env,
        )
        self.commit = subprocess.check_output(
            ["git", "-C", str(self.remote), "rev-parse", "HEAD"], text=True, env=self.env,
        ).strip()
        self.model_bytes = b"GGML_SYNTHETIC_WHISPER_MODEL" * 4096
        self.root = self.base / "install_copy"
        self.root.mkdir()
        self.assets = {
            "source_repo": str(self.remote),
            "source_commit": self.commit,
            "model_repo": "fixture/whisper.cpp",
            "model_revision": "1" * 40,
            "model_filename": "ggml-small.en.bin",
            "model_sha256": hashlib.sha256(self.model_bytes).hexdigest(),
            "model_size": len(self.model_bytes),
            "model_header": self.model_bytes[:48].hex(),
        }
        (self.root / "whisper_assets.json").write_text(json.dumps(self.assets), encoding="utf-8")
        self.model_path = self.root / "models" / "whisper.cpp" / self.assets["model_filename"]

    def _run_install_runner(self, prepare_output):
        raw = subprocess.check_output(
            ["node", "-e", RUN_INSTALL_WHISPER_STEPS, str(ROOT / "install.js"), prepare_output],
            text=True,
        )
        return json.loads(raw)

    def _run_helper(self, *args, path=None):
        """Run the script itself in the copy, the way install.js calls it."""
        (self.root / "tools").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "tools" / "verify_whisper_assets.py", self.root / "tools")
        env = {**self.env, "PYTHONPATH": str(ROOT / "app")}
        if path is not None:
            env["PATH"] = path
        return subprocess.run([sys.executable, str(self.root / "tools" / "verify_whisper_assets.py"), *args],
                              capture_output=True, text=True, env=env)

    def _git(self, *args):
        subprocess.run(["git", "-C", str(self.root / "whisper.cpp"), *args], check=True, env=self.env,
                       capture_output=True)

    def _write_complete_model(self):
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_bytes(self.model_bytes)

    def test_interrupted_source_clone_stages_all_recover_on_second_install(self):
        def prep_empty_dir(src):
            src.mkdir()

        def prep_git_init(src):
            subprocess.run(["git", "init", "-q", str(src)], check=True, env=self.env)

        def prep_remote_added(src):
            prep_git_init(src)
            subprocess.run(["git", "-C", str(src), "remote", "add", "origin", str(self.remote)],
                           check=True, env=self.env)

        def prep_fetched_not_checked_out(src):
            prep_remote_added(src)
            subprocess.run(["git", "-C", str(src), "fetch", "-q", "--depth", "1", "origin", self.commit],
                           check=True, env=self.env)

        for label, setup_fn, expected_status in (
            ("missing", lambda s: None, "cloned"),
            ("empty_dir", prep_empty_dir, "recovered"),
            ("after_git_init", prep_git_init, "recovered"),
            ("after_remote_add", prep_remote_added, "recovered"),
            ("after_fetch_before_checkout", prep_fetched_not_checked_out, "recovered"),
        ):
            with self.subTest(stage=label):
                src = self.root / "whisper.cpp"
                if src.exists():
                    shutil.rmtree(src)
                self._write_complete_model()
                setup_fn(src)
                status = VERIFIER.prepare_whisper_assets(self.root)
                self.assertEqual(expected_status, status["source_status"])
                self.assertEqual("ready", status["model_status"])
                verified = VERIFIER.verify_whisper_assets(self.root)
                self.assertEqual(self.commit, verified["source_commit"])
                self.assertEqual(self.assets["model_sha256"], verified["model_sha256"])

    def test_complete_source_and_model_are_not_fetched_again(self):
        self._write_complete_model()
        first = VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual({"source_status": "cloned", "model_status": "ready"}, first)

        with patch.object(VERIFIER, "_fetch_source",
                          side_effect=AssertionError("complete checkout must not fetch again")):
            second = VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual({"source_status": "ready", "model_status": "ready"}, second)

        runner = self._run_install_runner("whisper_source_status: ready\nwhisper_model_status: ready\n")
        self.assertFalse(runner["stopped"])
        methods = [step["method"] for step in runner["ran"]]
        self.assertNotIn("fs.download", methods)
        self.assertEqual(["shell.run", "shell.run"], methods)

    def test_truncated_model_triggers_fs_download_and_finishes_on_retry(self):
        self._write_complete_model()
        VERIFIER.prepare_whisper_assets(self.root)
        # Cut the model short to simulate an interrupted download.
        self.model_path.write_bytes(self.model_bytes[:128])
        status = VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("ready", status["source_status"])
        self.assertEqual("download", status["model_status"])
        # Partial bytes are kept so Pinokio's fs.download can resume them.
        self.assertEqual(self.model_bytes[:128], self.model_path.read_bytes())

        runner = self._run_install_runner("whisper_source_status: ready\nwhisper_model_status: download\n")
        self.assertFalse(runner["stopped"])
        methods = [step["method"] for step in runner["ran"]]
        self.assertEqual(["shell.run", "fs.download", "shell.run"], methods)
        # Stand-in fs.download resumes and completes the file.
        self.model_path.write_bytes(self.model_bytes)
        verified = VERIFIER.verify_whisper_assets(self.root)
        self.assertEqual(self.assets["model_sha256"], verified["model_sha256"])

    def test_user_modified_or_foreign_source_is_preserved_without_deletion(self):
        self._write_complete_model()

        # 1. Tracked change in pinned checkout.
        VERIFIER.prepare_whisper_assets(self.root)
        edited = self.root / "whisper.cpp" / "whisper.c"
        edited.write_text("/* user custom change */\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tracked changes"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("/* user custom change */\n", edited.read_text(encoding="utf-8"))

        # 2. Different commit checked out.
        shutil.rmtree(self.root / "whisper.cpp")
        VERIFIER.prepare_whisper_assets(self.root)
        (self.root / "whisper.cpp" / "whisper.c").write_text("int v2(void){return 2;}\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.root / "whisper.cpp"), "add", "whisper.c"], check=True, env=self.env)
        subprocess.run(
            ["git", "-C", str(self.root / "whisper.cpp"), "-c", "user.name=User",
             "-c", "user.email=user@example.test", "commit", "-qm", "local user commit"],
            check=True, env=self.env,
        )
        with self.assertRaisesRegex(ValueError, "commit differs"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("int v2(void){return 2;}\n", (self.root / "whisper.cpp" / "whisper.c").read_text(encoding="utf-8"))

        # 3. Non-git folder with user file.
        shutil.rmtree(self.root / "whisper.cpp")
        (self.root / "whisper.cpp").mkdir()
        user_file = self.root / "whisper.cpp" / "my_notes.txt"
        user_file.write_text("do not delete me\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not a git checkout"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("do not delete me\n", user_file.read_text(encoding="utf-8"))

        # 4. Unborn git repo pointing to a different remote.
        shutil.rmtree(self.root / "whisper.cpp")
        subprocess.run(["git", "init", "-q", str(self.root / "whisper.cpp")], check=True, env=self.env)
        subprocess.run(
            ["git", "-C", str(self.root / "whisper.cpp"), "remote", "add", "origin", "https://example.invalid/other.git"],
            check=True, env=self.env,
        )
        with self.assertRaisesRegex(ValueError, "different git remote"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertTrue((self.root / "whisper.cpp" / ".git").is_dir())

        # 5. Unborn git repo with an extra user file in the working tree.
        shutil.rmtree(self.root / "whisper.cpp")
        subprocess.run(["git", "init", "-q", str(self.root / "whisper.cpp")], check=True, env=self.env)
        extra = self.root / "whisper.cpp" / "draft.txt"
        extra.write_text("keep\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no checked-out commit"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("keep\n", extra.read_text(encoding="utf-8"))

        # Runner must stop before fs.download when --prepare fails.
        runner = self._run_install_runner("Error: Whisper source contains tracked changes\n")
        self.assertTrue(runner["stopped"])
        self.assertEqual(["shell.run"], [step["method"] for step in runner["ran"]])

    def test_verify_reports_clear_error_on_unborn_head_or_non_git(self):
        self._write_complete_model()
        # Missing whisper.cpp
        with self.assertRaisesRegex(ValueError, "whisper\\.cpp is missing"):
            VERIFIER.verify_whisper_assets(self.root)

        # Non-git folder
        (self.root / "whisper.cpp").mkdir()
        with self.assertRaisesRegex(ValueError, "not a git checkout"):
            VERIFIER.verify_whisper_assets(self.root)

        # Unborn HEAD (git init only): must raise ValueError, not CalledProcessError.
        subprocess.run(["git", "init", "-q", str(self.root / "whisper.cpp")], check=True, env=self.env)
        with self.assertRaisesRegex(ValueError, "no checked-out commit"):
            VERIFIER.verify_whisper_assets(self.root)

        # A link to nothing is refused without deleting it.
        shutil.rmtree(self.root / "whisper.cpp")
        if os.name != "nt":
            (self.root / "whisper.cpp").symlink_to(self.base / "missing-target")
            with self.assertRaisesRegex(ValueError, "link to a folder that is missing"):
                VERIFIER.prepare_whisper_assets(self.root)
            self.assertTrue((self.root / "whisper.cpp").is_symlink())

    def _stop_and_install_again(self, stop_at, leave_locks):
        shutil.rmtree(self.root / "whisper.cpp", ignore_errors=True)
        real_step, real_rename, done = VERIFIER._run_git_step, os.rename, []

        def stop(*_args):
            raise KeyboardInterrupt

        def step(name, *args):
            if len(done) == stop_at:
                stop()
            done.append(name)
            real_step(name, *args)

        with patch.object(VERIFIER, "_run_git_step", step), \
             patch.object(VERIFIER.os, "rename", stop if stop_at == 4 else real_rename), \
             self.assertRaises(KeyboardInterrupt):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertFalse(os.path.lexists(self.root / "whisper.cpp"))
        unfinished = self.root / VERIFIER.UNFINISHED_SOURCE
        if leave_locks and unfinished.exists():
            for name in ("shallow.lock", "config.lock", "index.lock", "HEAD.lock"):
                (unfinished / ".git" / name).write_bytes(b"")
        status = VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("cloned", status["source_status"])
        self.assertFalse(unfinished.exists())
        VERIFIER.verify_whisper_assets(self.root)

    def test_a_stop_at_any_git_step_is_finished_by_the_next_install(self):
        self._write_complete_model()
        for stop_at in range(5):
            for leave_locks in (False, True):
                with self.subTest(stop_at=stop_at, leave_locks=leave_locks):
                    self._stop_and_install_again(stop_at, leave_locks)

    def test_locks_left_by_an_older_install_do_not_block(self):
        self._write_complete_model()
        source = self.root / "whisper.cpp"
        for name in ("shallow.lock", "config.lock", "index.lock", "shallow_a1B2c3", "objects/pack/tmp_pack_x1"):
            with self.subTest(name=name):
                shutil.rmtree(source, ignore_errors=True)
                subprocess.run(["git", "init", "-q", str(source)], check=True, env=self.env)
                self._git("remote", "add", "origin", str(self.remote))
                (source / ".git" / name).write_bytes(b"cut")
                self.assertEqual("recovered", VERIFIER.prepare_whisper_assets(self.root)["source_status"])
                VERIFIER.verify_whisper_assets(self.root)

    def test_work_that_only_git_knows_is_never_taken_for_a_leftover(self):
        self._write_complete_model()
        source = self.root / "whisper.cpp"

        def add_hook():
            (source / ".git" / "hooks").mkdir(exist_ok=True)
            (source / ".git" / "hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")

        def add_staged_file():
            (source / "mine.c").write_text("int mine;\n", encoding="utf-8")
            self._git("add", "mine.c")
            (source / "mine.c").unlink()

        def add_branch():
            (source / "mine.c").write_text("int mine;\n", encoding="utf-8")
            self._git("add", "mine.c")
            self._git("-c", "user.name=U", "-c", "user.email=u@example.test", "commit", "-qm", "mine")
            self._git("rm", "-qf", "mine.c")

        def add_note():
            (source / ".git" / "notes.txt").write_text("mine\n", encoding="utf-8")

        def add_copy_of_head():
            (source / ".git" / "HEAD.mine").write_text("mine\n", encoding="utf-8")

        def add_branch_without_log():
            (source / ".git" / "refs" / "heads" / "mine").write_text("a" * 40 + "\n", encoding="utf-8")

        for setup in (add_hook, add_staged_file, add_branch, add_note, add_copy_of_head, add_branch_without_log):
            with self.subTest(setup=setup.__name__):
                shutil.rmtree(source, ignore_errors=True)
                subprocess.run(["git", "init", "-q", str(source)], check=True, env=self.env)
                setup()
                before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
                with self.assertRaisesRegex(ValueError, "Rename it, or delete it"):
                    VERIFIER.prepare_whisper_assets(self.root)
                self.assertEqual(before, {path: path.read_bytes() for path in source.rglob("*") if path.is_file()})

    def test_a_link_to_the_right_source_or_model_is_accepted(self):
        if os.name == "nt":
            return  # Windows needs a privilege to make links; the junction test below stands in.
        self._write_complete_model()
        VERIFIER.prepare_whisper_assets(self.root)
        for path in (self.root / "whisper.cpp", self.model_path):
            moved = self.base / f"moved-{path.name}"
            os.rename(path, moved)
            path.symlink_to(moved)
        self.assertEqual({"source_status": "ready", "model_status": "ready"},
                         VERIFIER.prepare_whisper_assets(self.root))
        VERIFIER.verify_whisper_assets(self.root)
        # Through a link, even a leftover belongs to somebody else.
        shutil.rmtree(self.base / "moved-whisper.cpp")
        subprocess.run(["git", "init", "-q", str(self.base / "moved-whisper.cpp")], check=True, env=self.env)
        with self.assertRaisesRegex(ValueError, "no checked-out commit"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertTrue((self.base / "moved-whisper.cpp" / ".git").is_dir())

    def test_a_windows_junction_counts_as_a_link(self):
        real = os.lstat(self.root)
        junction = SimpleNamespace(st_mode=real.st_mode, st_reparse_tag=0xA0000003)
        with patch.object(VERIFIER.os, "lstat", return_value=junction):
            self.assertTrue(VERIFIER._is_link(self.root))
        self.assertFalse(VERIFIER._is_link(self.root))

    def test_read_only_object_files_are_deleted_where_windows_would_refuse(self):
        real_unlink = os.unlink

        def unlink(path, *, dir_fd=None):
            if not os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode & stat.S_IWRITE:
                raise PermissionError(13, "Access is denied", path)
            real_unlink(path, dir_fd=dir_fd) if dir_fd is not None else real_unlink(path)

        folder = self.root / VERIFIER.UNFINISHED_SOURCE
        subprocess.run(["git", "clone", "-q", str(self.remote), str(folder)], check=True, env=self.env)
        read_only = folder / ".git" / "objects" / "ab" / ("c" * 38)
        read_only.parent.mkdir(parents=True, exist_ok=True)
        read_only.write_bytes(b"object")
        read_only.chmod(stat.S_IREAD)
        with patch.object(os, "unlink", unlink):
            with self.assertRaises(PermissionError):
                shutil.rmtree(folder)
            VERIFIER._delete_folder(folder)
        self.assertFalse(folder.exists())

    def test_a_git_that_still_ends_does_not_stop_the_next_install(self):
        """A fetch of an older Install starts "git maintenance" in the background, which outlives a stop."""
        self._write_complete_model()
        source, real_chmod, gone = self.root / "whisper.cpp", os.chmod, []
        subprocess.run(["git", "init", "-q", str(source)], check=True, env=self.env)
        (source / ".git" / "objects" / "maintenance.lock").write_bytes(b"")

        def chmod(path, mode):
            if str(path).endswith("maintenance.lock"):
                gone.append(path)
                os.unlink(path)
            real_chmod(path, mode)

        with patch.object(VERIFIER.os, "chmod", chmod), patch.object(VERIFIER.time, "sleep") as wait:
            self.assertEqual("recovered", VERIFIER.prepare_whisper_assets(self.root)["source_status"])
        self.assertEqual((1, 1), (len(gone), wait.call_count))
        VERIFIER.verify_whisper_assets(self.root)

    def test_install_leaves_no_git_running_in_the_background(self):
        self._write_complete_model()
        trace = self.base / "trace.txt"
        with patch.dict(os.environ, {"GIT_TRACE": str(trace)}):
            VERIFIER.prepare_whisper_assets(self.root)
        commands = trace.read_text(encoding="utf-8")
        self.assertIn("fetch --progress --depth 1 origin", commands)
        self.assertNotIn("maintenance run", commands)
        self.assertNotIn("gc --auto", commands)

    def test_the_rename_waits_for_a_virus_scanner_and_then_says_what_to_do(self):
        self._write_complete_model()
        real_rename, calls = os.rename, []

        def busy(source, target):
            calls.append(source)
            if len(calls) < 3:
                raise PermissionError(13, "Access is denied")
            real_rename(source, target)

        with patch.object(VERIFIER.os, "rename", busy), patch.object(VERIFIER.time, "sleep") as wait:
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual(2, wait.call_count)
        VERIFIER.verify_whisper_assets(self.root)

        shutil.rmtree(self.root / "whisper.cpp")
        printed = io.StringIO()
        with patch.object(VERIFIER, "prepare_whisper_assets", lambda _root: VERIFIER._repeat_while_busy(lambda: os.rename("a", "b"))), \
             patch.object(VERIFIER.os, "rename", side_effect=PermissionError(13, "Access is denied")), \
             patch.object(VERIFIER.time, "sleep"), contextlib.redirect_stderr(printed):
            self.assertEqual(1, VERIFIER.main(["--prepare"]))
        self.assertIn("Close other programs", printed.getvalue())

    def test_a_slow_download_shows_progress_and_has_no_time_limit(self):
        self._write_complete_model()
        real_run, calls = subprocess.run, []

        def run(command, **options):
            calls.append((command, options))
            return real_run(command, **options)

        with patch.object(VERIFIER.subprocess, "run", run):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual(4, len(calls))
        for command, options in calls:
            self.assertEqual({}, options, command)
        self.assertIn("--progress", calls[2][0])

    def test_only_the_beginning_of_the_pinned_model_is_downloaded_further(self):
        VERIFIER.prepare_whisper_source(self.root)
        self.model_path.parent.mkdir(parents=True)
        for name, content, status in (
            ("missing", None, "download"),
            ("nothing yet", b"", "download"),
            ("cut in the header", self.model_bytes[:20], "download"),
            ("one byte short", self.model_bytes[:-1], "download"),
            ("complete", self.model_bytes, "ready"),
            ("error page", b"<html>Not found</html>", None),
            ("another small model", b"GGML_ANOTHER" * 90, None),
            ("same size", self.model_bytes[:-1] + b"!", None),
            ("one byte too long", self.model_bytes + b"!", None),
        ):
            with self.subTest(name):
                self.model_path.unlink(missing_ok=True)
                if content is not None:
                    self.model_path.write_bytes(content)
                if status:
                    self.assertEqual(status, VERIFIER.prepare_whisper_model(self.root))
                    continue
                with self.assertRaisesRegex(ValueError, "Rename it, or delete it"):
                    VERIFIER.prepare_whisper_model(self.root)
                self.assertEqual(content, self.model_path.read_bytes())

    def test_a_download_is_never_written_through_a_link(self):
        if os.name == "nt":
            return
        elsewhere = self.base / "elsewhere.bin"
        elsewhere.write_bytes(self.model_bytes[:100])
        self.model_path.parent.mkdir(parents=True)
        self.model_path.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "Rename it, or delete it"):
            VERIFIER.prepare_whisper_model(self.root)

    def test_every_failure_prints_the_word_that_stops_pinokio_and_exits_with_1(self):
        (self.root / "whisper.cpp").mkdir()
        (self.root / "whisper.cpp" / "mine.txt").write_text("mine\n", encoding="utf-8")
        refused = self._run_helper("--prepare")
        shutil.rmtree(self.root / "whisper.cpp")
        self.assets["source_repo"] = str(self.base / "no-such-remote")
        (self.root / "whisper_assets.json").write_text(json.dumps(self.assets), encoding="utf-8")
        offline = self._run_helper("--prepare")
        without_git = self._run_helper("--prepare", path=str(self.base))
        unchecked = self._run_helper()
        for name, result in dict(refused=refused, offline=offline, without_git=without_git, unchecked=unchecked).items():
            with self.subTest(name):
                self.assertEqual(1, result.returncode, result.stderr)
                self.assertRegex(result.stderr, r"(?m)^Error: ")
                self.assertIn("click Install", result.stderr)
                runner = self._run_install_runner(result.stdout + result.stderr)
                self.assertTrue(runner["stopped"])
                self.assertEqual(["shell.run"], [step["method"] for step in runner["ran"]])
        with patch.object(VERIFIER, "prepare_whisper_assets", side_effect=subprocess.TimeoutExpired("git", 20)), \
             contextlib.redirect_stderr(io.StringIO()) as printed:
            self.assertEqual(1, VERIFIER.main(["--prepare"]))
        self.assertIn("Error: ", printed.getvalue())

    def test_install_checks_everything_again_after_the_download(self):
        self._write_complete_model()
        ready = self._run_helper("--prepare")
        self.assertEqual(0, ready.returncode, ready.stderr)
        self.assertNotRegex(ready.stdout + ready.stderr, r"(?i)error:|errno ")
        for output, methods in ((ready.stdout + ready.stderr, ["shell.run", "shell.run"]),
                                ("whisper_model_status: download\n", ["shell.run", "fs.download", "shell.run"])):
            runner = self._run_install_runner(output)
            self.assertEqual(methods, [step["method"] for step in runner["ran"]])
            self.assertEqual("python tools/verify_whisper_assets.py", runner["ran"][-1]["params"]["message"])
        self.assertEqual(0, self._run_helper().returncode)
        self.model_path.write_bytes(self.model_bytes[:-1] + b"!")
        self.assertEqual(1, self._run_helper().returncode)

    def test_the_pins_of_the_real_model_belong_together(self):
        assets = json.loads((ROOT / "whisper_assets.json").read_text(encoding="utf-8"))
        # ggml magic, then n_vocab 51864: the English-only small model.
        self.assertTrue(bytes.fromhex(assets["model_header"]).startswith(b"lmgg" + (51864).to_bytes(4, "little")))
        self.assertGreater(assets["model_size"], 480_000_000)


if __name__ == "__main__":
    unittest.main()
