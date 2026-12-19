"""Pin the shared tracked-file copy helper and selftest checks (#3435)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_support import get_isolated_git_environment

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
COMMON_HELPER = TOOLS / "mutation_copy_common.sh"
CHANGED_SCRIPT = TOOLS / "mutation_changed.sh"
CHECK_SCRIPT = TOOLS / "mutation_check.sh"
CHANGED_SELFTEST = TOOLS / "mutation_changed_selftest.sh"
CHECK_SELFTEST = TOOLS / "mutation_check_selftest.sh"

_RUNTIME_ENV_VARS = (
    "ALEXANDRIA_DATA_DIR",
    "ALEXANDRIA_RUNTIME_ROOT",
    "ALEXANDRIA_MANUAL_LLM_DATA_DIR",
    "ALEXANDRIA_REVIEW_CANCEL_FILE",
)


class MutationCopyContractTests(unittest.TestCase):
    def test_both_wrappers_source_shared_helper_without_duplicating_exclusions(self):
        helper_text = COMMON_HELPER.read_text(encoding="utf-8")
        self.assertIn("copy_tracked_repo_files()", helper_text)
        self.assertIn("copy_named_ab_test_runtime_files()", helper_text)
        self.assertIn("tools/listening_lab/*", helper_text)
        for wrapper in (CHANGED_SCRIPT, CHECK_SCRIPT):
            text = wrapper.read_text(encoding="utf-8")
            with self.subTest(wrapper=wrapper.name):
                self.assertIn("mutation_copy_common.sh", text)
                self.assertIn("copy_tracked_repo_files ", text)
                self.assertIn("copy_named_ab_test_runtime_files ", text)
                self.assertNotIn("tools/listening_lab/*", text)
        for selftest in (CHANGED_SELFTEST, CHECK_SELFTEST):
            with self.subTest(selftest=selftest.name):
                self.assertIn("mutation_copy_common.sh", selftest.read_text(encoding="utf-8"))

    def test_changed_selftest_pins_all_four_runtime_env_vars_and_non_tmpfs_note(self):
        text = CHANGED_SELFTEST.read_text(encoding="utf-8")
        for var in _RUNTIME_ENV_VARS:
            self.assertIn(var, text)
        self.assertIn("hard-link copy path was not tested", text)
        self.assertIn("AA2_SELFTEST_SHM_DIR", text)


@unittest.skipIf(os.name == "nt", "mutation wrappers are POSIX bash scripts")
class MutationCopyHelperBehaviorTests(unittest.TestCase):
    def _make_git_repo(self, root: Path) -> None:
        env = get_isolated_git_environment()
        subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "t"], check=True, env=env)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "t@example.invalid"], check=True, env=env)
        (root / "app" / "tests").mkdir(parents=True)
        (root / "app" / "env").mkdir(parents=True)
        (root / "docs").mkdir(parents=True)
        (root / "tools" / "listening_lab").mkdir(parents=True)
        (root / "ab_test_runtime" / "fixtures").mkdir(parents=True)
        (root / "app" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        (root / "app" / "deleted.txt").write_text("gone\n", encoding="utf-8")
        (root / "app" / "env" / "secret.py").write_text("secret\n", encoding="utf-8")
        (root / "docs" / "note.md").write_text("doc\n", encoding="utf-8")
        (root / "tools" / "listening_lab" / "app.js").write_text("js\n", encoding="utf-8")
        (root / "ab_test_runtime" / "fixtures" / "needed.json").write_text("{}\n", encoding="utf-8")
        (root / "ab_test_runtime" / "fixtures" / "unused.json").write_text("{}\n", encoding="utf-8")
        (root / "app" / "tests" / "test_sample.py").write_text(
            "DATA = 'ab_test_runtime/fixtures/needed.json'\n", encoding="utf-8"
        )
        os.symlink("missing-target", root / "app" / "dangling")
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "init"], check=True, env=env)
        # Working-tree edit, deletion, and untracked secret.
        (root / "app" / "mod.py").write_text("x = 2\n", encoding="utf-8")
        (root / "app" / "deleted.txt").unlink()
        (root / "app" / ".env").write_text("SECRET=1\n", encoding="utf-8")

    def _run_helper(self, script: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script, "probe", *args],
            env=get_isolated_git_environment(),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_copies_tracked_edits_and_named_runtime_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            tracked = Path(tmp) / "tracked"
            dst.mkdir()
            self._make_git_repo(root)
            script = (
                f'source "{COMMON_HELPER}"\n'
                'fail_probe() { echo "FAIL_PROBE: $*" >&2; exit 9; }\n'
                'copy_tracked_repo_files "$1" "$2" "$3" "$4" fail_probe\n'
                'copy_named_ab_test_runtime_files "$1" "$2" tests.test_sample\n'
            )
            res = self._run_helper(script, str(root), str(dst), str(tracked), sys.executable)
            self.assertEqual(0, res.returncode, res.stderr)
            self.assertEqual("x = 2\n", (dst / "app" / "mod.py").read_text(encoding="utf-8"))
            self.assertTrue((dst / "app" / "dangling").is_symlink())
            self.assertFalse((dst / "app" / "deleted.txt").exists())
            self.assertFalse((dst / "app" / ".env").exists())
            for excluded in (
                "app/env/secret.py",
                "docs/note.md",
                "tools/listening_lab/app.js",
                "ab_test_runtime/fixtures/unused.json",
            ):
                self.assertFalse((dst / excluded).exists(), f"{excluded} must not be copied")
            self.assertEqual(
                "{}\n",
                (dst / "ab_test_runtime" / "fixtures" / "needed.json").read_text(encoding="utf-8"),
            )

    def test_inaccessible_tracked_file_invokes_fail_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            tracked = Path(tmp) / "tracked"
            dst.mkdir()
            self._make_git_repo(root)
            locked = root / "app" / "locked"
            locked.mkdir()
            (locked / "tracked.txt").write_text("hi\n", encoding="utf-8")
            env = get_isolated_git_environment()
            subprocess.run(["git", "-C", str(root), "add", "app/locked/tracked.txt"], check=True, env=env)
            os.chmod(locked, 0o000)
            try:
                try:
                    os.lstat(locked / "tracked.txt")
                except PermissionError:
                    pass
                else:
                    return  # Root or capability bypasses mode 000.
                script = (
                    f'source "{COMMON_HELPER}"\n'
                    'fail_probe() { echo "FAIL_PROBE: $*" >&2; exit 9; }\n'
                    'copy_tracked_repo_files "$1" "$2" "$3" "$4" fail_probe\n'
                )
                res = self._run_helper(script, str(root), str(dst), str(tracked), sys.executable)
            finally:
                os.chmod(locked, 0o755)
            self.assertEqual(9, res.returncode, res.stderr)
            self.assertIn("FAIL_PROBE: cannot copy tracked file: app/locked/tracked.txt", res.stderr)
