"""The resolver must fix generated conflicts and refuse everything else.

Five pull requests in one morning came back CONFLICTING, every one on the same
derived files. Resolving those by regeneration is safe. Resolving a REAL
disagreement that way silently discards one side - which nearly happened on
2026-08-20, when one branch moved goal 1.2 to Part II while another added
evidence to it in Part I. Taking either side alone would have lost work.

So the refusal is the load-bearing behaviour, and it is tested first.
"""
from tests.test_support import (
    copy_bash_fixture,
    get_bash_path,
    get_isolated_git_environment,
    run_bash_fixture,
    write_bash_fixture,
    write_python_bash_launcher,
)
import os
import subprocess
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "resolve_generated.sh")


@unittest.skipUnless(os.path.exists(SCRIPT), "resolve_generated.sh missing")
class ResolveGeneratedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")

    def git(self, *args, check=True):
        return subprocess.run(["git", "-C", self.repo, *args],
                              capture_output=True, text=True, check=check, env=get_isolated_git_environment())

    def write(self, rel, text):
        path = os.path.join(self.repo, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def conflicting_merge(self, rel):
        """Make `rel` conflict between main and a side branch."""
        self.write(rel, "base\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "base")
        self.git("checkout", "-q", "-b", "side")
        self.write(rel, "side change\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "side")
        self.git("checkout", "-q", "main")
        self.write(rel, "main change\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "main")
        self.git("merge", "side", check=False)

    def run_script(self):
        return run_bash_fixture([get_bash_path(SCRIPT)], cwd=self.repo,
                                capture_output=True, text=True, timeout=120,
                                env=get_isolated_git_environment())

    def test_it_refuses_a_conflict_in_real_code(self):
        """The load-bearing case: regenerating would discard one side."""
        self.conflicting_merge("app/app.py")
        result = self.run_script()
        self.assertEqual(2, result.returncode, result.stdout + result.stderr)
        self.assertIn("REFUSING", result.stdout)
        self.assertIn("app/app.py", result.stdout)

    def test_it_refuses_when_a_real_file_conflicts_alongside_generated_ones(self):
        """A mixed merge must not be half-resolved."""
        self.write("RESULTS_INDEX.md", "base\n")
        self.conflicting_merge("app/tts.py")
        result = self.run_script()
        self.assertEqual(2, result.returncode)
        self.assertIn("app/tts.py", result.stdout)

    def test_it_reports_when_nothing_is_conflicted(self):
        self.write("README.md", "hi\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "c")
        result = self.run_script()
        self.assertEqual(0, result.returncode)
        self.assertIn("nothing is conflicted", result.stdout)

    def test_goals_pointer_conflict_with_prose_is_refused(self):
        self.write("GOALS.md", "met goals begin at line 10\nbase prose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "base")
        self.git("checkout", "-q", "-b", "side")
        self.write("GOALS.md", "met goals begin at line 11\nside prose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "side")
        self.git("checkout", "-q", "main")
        self.write("GOALS.md", "met goals begin at line 12\nmain prose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "main")
        self.git("merge", "side", check=False)
        result = self.run_script()
        self.assertEqual(2, result.returncode)
        self.assertIn("REFUSING", result.stdout)

    def _goals_pointer_conflict_with_labels(self, left_label, right_label, *, base_line=None):
        """Create an unmerged GOALS.md pointer conflict with custom marker labels."""
        self.write("GOALS.md", "met goals begin at line 10\nprose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "base")
        self.git("checkout", "-q", "-b", "side")
        self.write("GOALS.md", "met goals begin at line 11\nprose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "side")
        self.git("checkout", "-q", "main")
        self.write("GOALS.md", "met goals begin at line 12\nprose\n")
        self.git("add", "GOALS.md"); self.git("commit", "-q", "-m", "main")
        self.git("merge", "side", check=False)
        middle = f"||||||| {base_line}\nmet goals begin at line 10\n" if base_line is not None else ""
        text = (
            f"<<<<<<< {left_label}\n"
            "met goals begin at line 12\n"
            f"{middle}"
            "=======\n"
            "met goals begin at line 11\n"
            f">>>>>>> {right_label}\n"
            "prose\n"
        )
        self.write("GOALS.md", text)
        return text

    def _install_stub_regen(self, repo):
        fake_py = os.path.join(repo, "fake-python")
        write_python_bash_launcher(fake_py)
        regen_path = os.path.join(repo, "tools", "regen_derived.sh")
        os.makedirs(os.path.dirname(regen_path), exist_ok=True)
        marker_log = get_bash_path(os.path.join(repo, "regen_called"))
        fake_py_bash = get_bash_path(fake_py)
        write_bash_fixture(
            regen_path,
            "#!/bin/bash\n"
            f'echo "$*" >> \'{marker_log}\'\n'
            'if [ "${1:-}" = "--metadata" ]; then\n'
            f"  printf '%s\\nRESULTS_INDEX.md\\n' '{fake_py_bash}'\n"
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
        )
        copy_bash_fixture(
            os.path.join(REPO, "tools", "stage_derived.sh"),
            os.path.join(repo, "tools", "stage_derived.sh"),
        )

    def test_goals_pointer_conflict_with_non_head_labels_is_refused(self):
        cases = [
            ("stash", "Updated upstream", "Stashed changes", None),
            ("checkout_merge", "ours", "theirs", None),
            ("diff3", "HEAD", "side", "merged common ancestors"),
        ]
        for label, left_label, right_label, base_line in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    orig = self.repo
                    try:
                        self.repo = tmp
                        self.git("init", "-q", "-b", "main")
                        self.git("config", "user.email", "t@example.com")
                        self.git("config", "user.name", "t")
                        # Stub regen_derived.sh so pre-fix code reaches stage_derived.sh
                        # instead of failing for lack of a venv.
                        self._install_stub_regen(tmp)
                        self.write("RESULTS_INDEX.md", "ok\n")
                        expected = self._goals_pointer_conflict_with_labels(
                            left_label, right_label, base_line=base_line
                        )
                        result = self.run_script()
                        self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                        self.assertIn("REFUSING", result.stdout + result.stderr)
                        self.assertFalse(os.path.exists(os.path.join(tmp, "regen_called")))
                        self.assertIn("GOALS.md", self.git("diff", "--name-only", "--diff-filter=U").stdout)
                        with open(os.path.join(tmp, "GOALS.md"), encoding="utf-8") as fh:
                            self.assertEqual(expected, fh.read())
                    finally:
                        self.repo = orig

    def test_generated_file_with_remaining_conflict_marker_is_refused(self):
        for marker in ("<<<<<<< HEAD", "=======", ">>>>>>> side", "||||||| base"):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    self._install_stub_regen(tmp)
                    self.conflicting_merge("RESULTS_INDEX.md")
                    self.write("RESULTS_INDEX.md", f"row\n{marker}\n")
                    result = self.run_script()
                    self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                    self.assertIn("REFUSING", result.stdout + result.stderr)
                    self.assertIn("RESULTS_INDEX.md", self.git("diff", "--name-only", "--diff-filter=U").stdout)
                finally:
                    self.repo = orig

    def test_goals_pointer_conflict_with_stray_marker_is_refused(self):
        for stray in ("=======", ">>>>>>> side", "||||||| base", "<<<<<<< other"):
            with self.subTest(stray=stray), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    self._install_stub_regen(tmp)
                    self.write("RESULTS_INDEX.md", "ok\n")
                    text = self._goals_pointer_conflict_with_labels("HEAD", "side")
                    self.write("GOALS.md", text + stray + "\n")
                    result = self.run_script()
                    self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                    self.assertIn("REFUSING", result.stdout + result.stderr)
                    self.assertFalse(os.path.exists(os.path.join(tmp, "regen_called")))
                    self.assertIn("GOALS.md", self.git("diff", "--name-only", "--diff-filter=U").stdout)
                finally:
                    self.repo = orig

    def test_goals_pointer_conflict_with_malformed_closing_marker_at_eof_is_refused(self):
        cases = [
            ("bare_gt", "<<<<<<< HEAD\nmet goals begin at line 12\n=======\nmet goals begin at line 11\n>>>>>>>\n"),
            ("no_space", "<<<<<<< HEAD\nmet goals begin at line 12\n=======\nmet goals begin at line 11\n>>>>>>>side\n"),
            ("no_newline", "<<<<<<< HEAD\nmet goals begin at line 12\n=======\nmet goals begin at line 11\n>>>>>>> side"),
        ]
        for label, body in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    regen_path = os.path.join(tmp, "tools", "regen_derived.sh")
                    os.makedirs(os.path.dirname(regen_path), exist_ok=True)
                    marker_log = get_bash_path(os.path.join(tmp, "regen_called"))
                    write_bash_fixture(
                        regen_path,
                        "#!/bin/bash\n"
                        f'echo "$*" >> \'{marker_log}\'\n'
                        'echo "no interpreter found" >&2\n'
                        "exit 1\n",
                    )
                    self.write("RESULTS_INDEX.md", "ok\n")
                    self._goals_pointer_conflict_with_labels("HEAD", "side")
                    with open(os.path.join(tmp, "GOALS.md"), "wb") as fh:
                        fh.write(body.encode("utf-8"))
                    result = self.run_script()
                    self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                    self.assertIn("REFUSING", result.stdout + result.stderr)
                    self.assertFalse(os.path.exists(os.path.join(tmp, "regen_called")))
                    self.assertIn("GOALS.md", self.git("diff", "--name-only", "--diff-filter=U").stdout)
                    with open(os.path.join(tmp, "GOALS.md"), "rb") as fh:
                        self.assertEqual(body.encode("utf-8"), fh.read())
                finally:
                    self.repo = orig

    def test_goals_pointer_conflict_from_head_merge_still_resolves_cleanly(self):
        self._install_stub_regen(self.repo)
        self.write("RESULTS_INDEX.md", "ok\n")
        self._goals_pointer_conflict_with_labels("HEAD", "side")
        result = self.run_script()
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual("", self.git("diff", "--name-only", "--diff-filter=U").stdout.strip())
        staged = self.git("show", ":GOALS.md").stdout
        self.assertIn("met goals begin at line 12", staged)
        self.assertNotIn("<<<<<<<", staged)
        self.assertNotIn("=======", staged)
        self.assertNotIn(">>>>>>>", staged)


if __name__ == "__main__":
    unittest.main()
