"""#3849: Second Install finishes interrupted whisper.cpp and model fetches safely."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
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
const [, installPath, prepareStdout, prepareRc] = process.argv;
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
    const printed = step.params.message + '\n' + prepareStdout;
    if (Number(prepareRc) !== 0 || /error:/i.test(printed) || /errno /i.test(printed)) {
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
        }
        (self.root / "whisper_assets.json").write_text(json.dumps(self.assets), encoding="utf-8")
        self.model_path = self.root / "models" / "whisper.cpp" / self.assets["model_filename"]

    def _run_install_runner(self, prepare_stdout, prepare_rc=0):
        raw = subprocess.check_output(
            ["node", "-e", RUN_INSTALL_WHISPER_STEPS, str(ROOT / "install.js"),
             prepare_stdout, str(prepare_rc)],
            text=True,
        )
        return json.loads(raw)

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
            ("empty_dir", prep_empty_dir, "cloned"),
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

        with patch.object(VERIFIER, "_fetch_and_checkout",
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
        with self.assertRaisesRegex(ValueError, "incomplete and contains files"):
            VERIFIER.prepare_whisper_assets(self.root)
        self.assertEqual("keep\n", extra.read_text(encoding="utf-8"))

        # Runner must stop before fs.download when --prepare fails.
        runner = self._run_install_runner("Error: Whisper source contains tracked changes\n", prepare_rc=1)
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

        # Broken or foreign symlink is refused without deleting it.
        shutil.rmtree(self.root / "whisper.cpp")
        if os.name != "nt":
            (self.root / "whisper.cpp").symlink_to(self.base / "missing-target")
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                VERIFIER.prepare_whisper_assets(self.root)
            self.assertTrue((self.root / "whisper.cpp").is_symlink())


if __name__ == "__main__":
    unittest.main()
