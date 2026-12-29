"""Pin the shared tracked-file copy helper and selftest checks (#3435)."""
import os
import shutil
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

    def test_a_workflow_test_passes_its_baseline_inside_the_copy(self):
        # #4575: like test_release_verifier, this module joins the parts of a path
        # and lists the folder. The helper for literally named files finds neither.
        with tempfile.TemporaryDirectory() as tmp:
            root, dst, tracked = Path(tmp) / "src", Path(tmp) / "dst", Path(tmp) / "tracked"
            dst.mkdir()
            self._make_git_repo(root)
            shutil.copytree(ROOT / ".github", root / ".github")
            workflows = sorted(p.name for p in (root / ".github" / "workflows").glob("*.yml"))
            self.assertIn("tests.yml", workflows)
            os.symlink("release.yml", root / ".github" / "link.yml")
            (root / "app" / "tests" / "__init__.py").write_text("", encoding="utf-8")
            (root / "app" / "tests" / "test_workflows.py").write_text(
                "import unittest\n"
                "from pathlib import Path\n"
                "FOLDER = Path(__file__).resolve().parents[2] / '.github' / 'workflows'\n"
                "class WorkflowTests(unittest.TestCase):\n"
                "    def test_named(self):\n"
                "        self.assertIn('unit', (FOLDER / 'tests.yml').read_text(encoding='utf-8'))\n"
                "    def test_listed(self):\n"
                f"        self.assertEqual({workflows!r}, sorted(p.name for p in FOLDER.glob('*.yml')))\n",
                encoding="utf-8")
            env = {k: v for k, v in get_isolated_git_environment().items() if k != "PYTHONPATH"}
            subprocess.run(["git", "-C", str(root), "add", "-f", "--", ".github", "app/tests"], check=True, env=env)
            (root / ".github" / "untracked.yml").write_text("SECRET\n", encoding="utf-8")
            script = (
                f'source "{COMMON_HELPER}"\n'
                'fail_probe() { echo "FAIL_PROBE: $*" >&2; exit 9; }\n'
                'copy_tracked_repo_files "$1" "$2" "$3" "$4" fail_probe\n'
            )
            res = self._run_helper(script, str(root), str(dst), str(tracked), sys.executable)
            self.assertEqual(0, res.returncode, res.stderr)
            baseline = subprocess.run([sys.executable, "-m", "unittest", "tests.test_workflows"], cwd=dst / "app",
                                      env=env, capture_output=True, text=True, check=False)
            self.assertEqual(0, baseline.returncode, baseline.stderr)
            self.assertIn("Ran 2 tests", baseline.stderr)

            def get_files(tree):
                return {p.relative_to(tree).as_posix() for p in (tree / ".github").rglob("*") if not p.is_dir()}

            self.assertEqual({".github/untracked.yml"}, get_files(root) - get_files(dst))
            self.assertEqual("release.yml", os.readlink(dst / ".github" / "link.yml"))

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

    def test_copy_named_github_and_runtime_refuses_untracked_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "src"
            dst = base / "dst"
            outside = base / "outside_secret.txt"
            outside.write_text("EXTERNAL_SECRET\n", encoding="utf-8")
            dst.mkdir()
            self._make_git_repo(root)
            env = get_isolated_git_environment()

            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".claude").mkdir(parents=True)
            (root / ".claude" / "secret.txt").write_text("CLAUDE_SECRET\n", encoding="utf-8")
            (root / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
            exec_script = root / ".github" / "workflows" / "run.sh"
            exec_script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            exec_script.chmod(0o755)
            (root / ".github" / "workflows" / "a..b.yml").write_text("dots: ok\n", encoding="utf-8")
            (root / ".github" / "workflows" / "unused.yml").write_text("unused\n", encoding="utf-8")
            os.symlink(str(outside), root / ".github" / "workflows" / "evil_link.yml")
            os.symlink(str(outside), root / "ab_test_runtime" / "fixtures" / "evil_link.json")
            # Materialised 120000 index entry (regular file on disk, symlink mode in Git index).
            mat_path = root / ".github" / "workflows" / "mat_link.yml"
            mat_path.write_text("outside_secret.txt", encoding="utf-8")
            blob = subprocess.run(
                ["git", "-C", str(root), "hash-object", "-w", "--stdin"],
                input="outside_secret.txt", capture_output=True, text=True, check=True, env=env,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(root), "update-index", "--add", "--cacheinfo",
                 f"120000,{blob},.github/workflows/mat_link.yml"],
                check=True, env=env,
            )
            # Tracked file replaced by symlink in working tree.
            (root / ".github" / "workflows" / "swapped.yml").write_text("orig\n", encoding="utf-8")
            subprocess.run(
                ["git", "-C", str(root), "add", "-f",
                 ".claude/secret.txt",
                 ".github/workflows/ci.yml",
                 ".github/workflows/run.sh",
                 ".github/workflows/a..b.yml",
                 ".github/workflows/unused.yml",
                 ".github/workflows/evil_link.yml",
                 ".github/workflows/swapped.yml",
                 "ab_test_runtime/fixtures/evil_link.json"],
                check=True, env=env,
            )
            # Tracked file under a directory swapped to a symlink in the working tree.
            sym_parent = root / ".github" / "dirswap"
            sym_parent.mkdir(parents=True)
            (sym_parent / "file.yml").write_text("orig\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "-f", ".github/dirswap/file.yml"], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "commit", "-qm", "github fixtures"], check=True, env=env)

            # Working-tree mutations: swap tracked regular file and directory to symlinks, add untracked files.
            (root / ".github" / "workflows" / "swapped.yml").unlink()
            os.symlink(str(outside), root / ".github" / "workflows" / "swapped.yml")
            (sym_parent / "file.yml").unlink()
            sym_parent.rmdir()
            os.symlink(str(root / ".claude"), sym_parent)
            (root / ".github" / "workflows" / "untracked.yml").write_text("untracked\n", encoding="utf-8")
            (root / "ab_test_runtime" / "fixtures" / "untracked.json").write_text("{}\n", encoding="utf-8")
            # Symlinked destination parent directory must not be written through.
            (dst / ".github").mkdir(parents=True)
            os.symlink(str(base / "dst_escape"), dst / ".github" / "escaped")
            (base / "dst_escape").mkdir()
            (root / ".github" / "escaped").mkdir(parents=True)
            (root / ".github" / "escaped" / "ok.yml").write_text("safe\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "-f", ".github/escaped/ok.yml"], check=True, env=env)

            (root / "app" / "tests" / "test_github_probe.py").write_text(
                "\n".join([
                    "A = '.github/workflows/ci.yml'",
                    "B = '.github/workflows/run.sh'",
                    "C = '.github/workflows/a..b.yml'",
                    "D = '.github/workflows/untracked.yml'",
                    "E = '.github/workflows/evil_link.yml'",
                    "F = '.github/workflows/mat_link.yml'",
                    "G = '.github/workflows/swapped.yml'",
                    "H = '.github/dirswap/file.yml'",
                    "I = '.github/workflows/../../app/env/secret.py'",
                    "J = '.github/../.claude/secret.txt'",
                    "K = '.github/./workflows/unused.yml'",
                    "L = '.github//workflows/unused.yml'",
                    "M = '.github/escaped/ok.yml'",
                    "N = 'ab_test_runtime/fixtures/needed.json'",
                    "O = 'ab_test_runtime/fixtures/untracked.json'",
                    "P = 'ab_test_runtime/fixtures/evil_link.json'",
                    "Q = 'ab_test_runtime/../.claude/secret.txt'",
                    "R = 'ab_test_runtime/fixtures/../../app/env/secret.py'",
                ]) + "\n",
                encoding="utf-8",
            )
            script = (
                f'source "{COMMON_HELPER}"\n'
                'copy_named_github_files "$1" "$2" tests.test_github_probe\n'
                'copy_named_ab_test_runtime_files "$1" "$2" tests.test_github_probe\n'
            )
            res = self._run_helper(script, str(root), str(dst))
            self.assertEqual(0, res.returncode, res.stderr)

            for allowed, expected in (
                (".github/workflows/ci.yml", "name: ci\n"),
                (".github/workflows/run.sh", "#!/bin/sh\necho ok\n"),
                (".github/workflows/a..b.yml", "dots: ok\n"),
                ("ab_test_runtime/fixtures/needed.json", "{}\n"),
            ):
                self.assertEqual(expected, (dst / allowed).read_text(encoding="utf-8"), allowed)

            for forbidden in (
                "app/env/secret.py",
                ".claude/secret.txt",
                ".github/workflows/unused.yml",
                ".github/workflows/untracked.yml",
                ".github/workflows/evil_link.yml",
                ".github/workflows/mat_link.yml",
                ".github/workflows/swapped.yml",
                ".github/dirswap/file.yml",
                "ab_test_runtime/fixtures/untracked.json",
                "ab_test_runtime/fixtures/evil_link.json",
            ):
                self.assertFalse((dst / forbidden).exists() or (dst / forbidden).is_symlink(),
                                 f"{forbidden} must not be copied")
            self.assertFalse((base / "dst_escape" / "ok.yml").exists())

    def test_is_safe_repo_rel_path_and_is_tracked_regular_file_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            self._make_git_repo(root)
            script = (
                f'source "{COMMON_HELPER}"\n'
                'for bad in "" "/app/mod.py" "-flag.py" "app/" "app\\\\mod.py" '
                '"app/../app/mod.py" "app/./mod.py" "app//mod.py" "app/.."; do\n'
                '  ! is_safe_repo_rel_path "$bad" || { echo "ACCEPTED_BAD:$bad"; exit 1; }\n'
                'done\n'
                'is_safe_repo_rel_path "app/a..b.py"\n'
                'is_tracked_regular_file "$1" "app/mod.py"\n'
                '! is_tracked_regular_file "$1" "app/.env"\n'
                '! is_tracked_regular_file "$1" "app/dangling"\n'
            )
            res = self._run_helper(script, str(root))
            self.assertEqual(0, res.returncode, res.stdout + res.stderr)
