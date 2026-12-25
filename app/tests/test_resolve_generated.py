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
        self._install_real_helpers(self.repo)

    def _install_real_helpers(self, repo):
        os.makedirs(os.path.join(repo, "tools"), exist_ok=True)
        for name in ("regen_derived.sh", "stage_derived.sh"):
            copy_bash_fixture(
                os.path.join(REPO, "tools", name),
                os.path.join(repo, "tools", name),
            )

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
        self.write("app/static/i18n/ui.en.json", "base\n")
        self.write("app/tts.py", "base\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "base")
        self.git("checkout", "-q", "-b", "side")
        self.write("RESULTS_INDEX.md", "side\n")
        self.write("app/static/i18n/ui.en.json", "side\n")
        self.write("app/tts.py", "side\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "side")
        self.git("checkout", "-q", "main")
        self.write("RESULTS_INDEX.md", "main\n")
        self.write("app/static/i18n/ui.en.json", "main\n")
        self.write("app/tts.py", "main\n")
        self.git("add", "-A"); self.git("commit", "-q", "-m", "main")
        self.git("merge", "side", check=False)
        with open(os.path.join(self.repo, "RESULTS_INDEX.md"), "rb") as fh:
            index_before = fh.read()
        with open(os.path.join(self.repo, "app/static/i18n/ui.en.json"), "rb") as fh:
            ui_before = fh.read()
        with open(os.path.join(self.repo, "app/tts.py"), "rb") as fh:
            tts_before = fh.read()
        result = self.run_script()
        self.assertEqual(2, result.returncode, result.stdout + result.stderr)
        self.assertIn("app/tts.py", result.stdout)
        self.assertNotIn("RESULTS_INDEX.md", result.stdout)
        self.assertNotIn("app/static/i18n/ui.en.json", result.stdout)
        with open(os.path.join(self.repo, "RESULTS_INDEX.md"), "rb") as fh:
            self.assertEqual(index_before, fh.read())
        with open(os.path.join(self.repo, "app/static/i18n/ui.en.json"), "rb") as fh:
            self.assertEqual(ui_before, fh.read())
        with open(os.path.join(self.repo, "app/tts.py"), "rb") as fh:
            self.assertEqual(tts_before, fh.read())
        self.assertEqual(
            ["RESULTS_INDEX.md", "app/static/i18n/ui.en.json", "app/tts.py"],
            sorted(self.git("diff", "--name-only", "--diff-filter=U").stdout.splitlines()),
        )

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

    def _install_stub_regen(self, repo, paths=("RESULTS_INDEX.md",), regen_body=""):
        fake_py = os.path.join(repo, "fake-python")
        write_python_bash_launcher(fake_py)
        regen_path = os.path.join(repo, "tools", "regen_derived.sh")
        os.makedirs(os.path.dirname(regen_path), exist_ok=True)
        marker_log = get_bash_path(os.path.join(repo, "regen_called"))
        fake_py_bash = get_bash_path(fake_py)
        quoted_paths = " ".join("'" + p.replace("'", "'\"'\"'") + "'" for p in paths)
        write_bash_fixture(
            regen_path,
            "#!/bin/bash\n"
            'if [ "${1:-}" = "--paths" ]; then\n'
            f"  printf '%s\\n' {quoted_paths}\n"
            "  exit 0\n"
            "fi\n"
            f'echo "$*" >> \'{marker_log}\'\n'
            'if [ "${1:-}" = "--python" ]; then\n'
            f"  printf '%s\\n' '{fake_py_bash}'\n"
            "  exit 0\n"
            "fi\n"
            'if [ "${1:-}" = "--metadata" ]; then\n'
            f"  printf '%s\\n' '{fake_py_bash}' {quoted_paths}\n"
            "  exit 0\n"
            "fi\n"
            f"{regen_body}\n"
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
                        'if [ "${1:-}" = "--paths" ]; then\n'
                        "  printf '%s\\n' RESULTS_INDEX.md\n"
                        "  exit 0\n"
                        "fi\n"
                        f'echo "$*" >> \'{marker_log}\'\n'
                        'echo "no interpreter found" >&2\n'
                        "exit 1\n",
                    )
                    copy_bash_fixture(
                        os.path.join(REPO, "tools", "stage_derived.sh"),
                        os.path.join(tmp, "tools", "stage_derived.sh"),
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

    def test_ui_en_json_conflict_resolves_cleanly(self):
        """Issue #4086: app/static/i18n/ui.en.json from regen_derived --paths resolves."""
        real_paths = run_bash_fixture(
            [get_bash_path(os.path.join(REPO, "tools", "regen_derived.sh")), "--paths"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
            env=get_isolated_git_environment(),
        ).stdout.splitlines()
        self.assertIn("app/static/i18n/ui.en.json", real_paths)
        self._install_stub_regen(
            self.repo,
            paths=real_paths,
            regen_body='printf \'{"_meta":{"locale":"en"}}\\n\' > app/static/i18n/ui.en.json',
        )
        self.conflicting_merge("app/static/i18n/ui.en.json")
        with open(os.path.join(self.repo, "app/static/i18n/ui.en.json"), encoding="utf-8") as fh:
            self.assertIn("<<<<<<<", fh.read())
        result = self.run_script()
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual("", self.git("diff", "--name-only", "--diff-filter=U").stdout.strip())
        self.assertEqual(
            '{"_meta":{"locale":"en"}}',
            self.git("show", ":app/static/i18n/ui.en.json").stdout.strip(),
        )

    def test_every_regen_derived_path_is_recognized_as_generated(self):
        """Every path printed by tools/regen_derived.sh --paths resolves when conflicted."""
        real_paths = run_bash_fixture(
            [get_bash_path(os.path.join(REPO, "tools", "regen_derived.sh")), "--paths"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
            env=get_isolated_git_environment(),
        ).stdout.splitlines()
        self.assertGreater(len(real_paths), 0)
        for derived in real_paths:
            with self.subTest(path=derived), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    quoted = "'" + derived.replace("'", "'\"'\"'") + "'"
                    self._install_stub_regen(
                        tmp,
                        paths=real_paths,
                        regen_body=f'printf "rebuilt\\n" > {quoted}',
                    )
                    self.conflicting_merge(derived)
                    result = self.run_script()
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertEqual("", self.git("diff", "--name-only", "--diff-filter=U").stdout.strip())
                    self.assertEqual("rebuilt", self.git("show", f":{derived}").stdout.strip())
                finally:
                    self.repo = orig

    def test_exact_matching_refuses_lookalikes_and_regex_metacharacters(self):
        """Matching against --paths is literal, never regex or wildcard."""
        # Non-derived lookalikes against the real --paths list must be refused
        # without overwriting user files.
        lookalikes = (
            "app/static/i18n/uiXenXjson",
            "app/static/i18n/ui.en.json.bak",
            "ab_test_runtime/audit/user_notes.json",
            "LEGACY_ATTRIBUTION_AUDIT_other.md",
            "GOALSXmd",
        )
        for rel in lookalikes:
            with self.subTest(lookalike=rel), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    self._install_real_helpers(tmp)
                    self.conflicting_merge(rel)
                    with open(os.path.join(tmp, rel), "rb") as fh:
                        before = fh.read()
                    env = get_isolated_git_environment()
                    env.pop("AA2_PYTHON", None)
                    result = run_bash_fixture(
                        [get_bash_path(SCRIPT)],
                        cwd=tmp,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        env=env,
                    )
                    self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                    self.assertIn("REFUSING", result.stdout)
                    self.assertIn(rel, result.stdout)
                    with open(os.path.join(tmp, rel), "rb") as fh:
                        self.assertEqual(before, fh.read())
                finally:
                    self.repo = orig

        # A --paths entry with regex/glob metacharacters matches only itself literally
        # and does not stage unstaged edits in a glob-matching neighbor.
        for candidate, expect_rc in (
            ("foo+bar[1].json", 0),
            ("foooobar1.json", 2),
            ("foo+bar1.json", 2),
        ):
            with self.subTest(candidate=candidate), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    self._install_stub_regen(
                        tmp,
                        paths=("foo+bar[1].json",),
                        regen_body='printf "clean\\n" > \'foo+bar[1].json\'',
                    )
                    if expect_rc == 0:
                        self.write("foo+bar1.json", "user-committed\n")
                    self.conflicting_merge(candidate)
                    if expect_rc == 0:
                        self.write("foo+bar1.json", "user-unstaged-edit\n")
                    with open(os.path.join(tmp, candidate), "rb") as fh:
                        before = fh.read()
                    result = self.run_script()
                    self.assertEqual(expect_rc, result.returncode, result.stdout + result.stderr)
                    if expect_rc == 2:
                        self.assertIn("REFUSING", result.stdout)
                        with open(os.path.join(tmp, candidate), "rb") as fh:
                            self.assertEqual(before, fh.read())
                    else:
                        self.assertEqual("clean", self.git("show", f":{candidate}").stdout.strip())
                        self.assertEqual("user-committed", self.git("show", ":foo+bar1.json").stdout.strip())
                        with open(os.path.join(tmp, "foo+bar1.json"), encoding="utf-8") as fh:
                            self.assertEqual("user-unstaged-edit\n", fh.read())
                finally:
                    self.repo = orig

        # A --paths entry containing spaces resolves and stages literally.
        with tempfile.TemporaryDirectory() as tmp:
            orig = self.repo
            try:
                self.repo = tmp
                self.git("init", "-q", "-b", "main")
                self.git("config", "user.email", "t@example.com")
                self.git("config", "user.name", "t")
                spaced = "dir with spaces/file.json"
                self._install_stub_regen(
                    tmp,
                    paths=(spaced,),
                    regen_body=f'printf "clean\\n" > \'{spaced}\'',
                )
                self.conflicting_merge(spaced)
                result = self.run_script()
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertEqual("", self.git("diff", "--name-only", "--diff-filter=U").stdout.strip())
                self.assertEqual("clean", self.git("show", f":{spaced}").stdout.strip())
            finally:
                self.repo = orig

        # A filename that looks like an echo flag must still be refused.
        with tempfile.TemporaryDirectory() as tmp:
            orig = self.repo
            try:
                self.repo = tmp
                self.git("init", "-q", "-b", "main")
                self.git("config", "user.email", "t@example.com")
                self.git("config", "user.name", "t")
                self._install_stub_regen(tmp)
                self.conflicting_merge("-n")
                result = self.run_script()
                self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                self.assertIn("REFUSING", result.stdout)
                self.assertIn("-n", result.stdout)
                self.assertFalse(os.path.exists(os.path.join(tmp, "regen_called")))
            finally:
                self.repo = orig

        # A GOALS.md pointer-only conflict alongside GOALSXmd or docs/GOALS.md must refuse without editing GOALS.md.
        for neighbor in ("GOALSXmd", "docs/GOALS.md"):
            with self.subTest(neighbor=neighbor), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    self._install_stub_regen(tmp)
                    self.write("GOALS.md", "met goals begin at line 10\nprose\n")
                    self.write(neighbor, "base\n")
                    self.git("add", "-A"); self.git("commit", "-q", "-m", "base")
                    self.git("checkout", "-q", "-b", "side")
                    self.write("GOALS.md", "met goals begin at line 11\nprose\n")
                    self.write(neighbor, "side\n")
                    self.git("add", "-A"); self.git("commit", "-q", "-m", "side")
                    self.git("checkout", "-q", "main")
                    self.write("GOALS.md", "met goals begin at line 12\nprose\n")
                    self.write(neighbor, "main\n")
                    self.git("add", "-A"); self.git("commit", "-q", "-m", "main")
                    self.git("merge", "side", check=False)
                    with open(os.path.join(tmp, "GOALS.md"), "rb") as fh:
                        goals_before = fh.read()
                    result = self.run_script()
                    self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                    self.assertIn("REFUSING", result.stdout)
                    self.assertIn(neighbor, result.stdout)
                    with open(os.path.join(tmp, "GOALS.md"), "rb") as fh:
                        self.assertEqual(goals_before, fh.read())
                    self.assertFalse(os.path.exists(os.path.join(tmp, "regen_called")))
                finally:
                    self.repo = orig

    def test_failing_or_empty_regen_paths_exits_nonzero_safely(self):
        """A broken or empty --paths helper fails non-zero and leaves conflicts untouched."""
        cases = (
            ("exit_nonzero", "exit 7", "could not read derived file paths"),
            ("partial_then_fail", "printf 'app/static/i18n/ui.en.json\\n'; exit 7", "could not read derived file paths"),
            ("empty", "exit 0", "derived file paths were empty"),
            ("whitespace_only", "printf '\\n  \\t\\n'; exit 0", "derived file paths were empty"),
        )
        for label, body, expected_err in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    regen_path = os.path.join(tmp, "tools", "regen_derived.sh")
                    os.makedirs(os.path.dirname(regen_path), exist_ok=True)
                    regen_marker = os.path.join(tmp, "ran_regen")
                    regen_marker_bash = get_bash_path(regen_marker)
                    write_bash_fixture(
                        regen_path,
                        "#!/bin/bash\n"
                        'if [ "${1:-}" = "--paths" ]; then\n'
                        f"  {body}\n"
                        "fi\n"
                        f"touch '{regen_marker_bash}'\n"
                        "exit 0\n",
                    )
                    copy_bash_fixture(
                        os.path.join(REPO, "tools", "stage_derived.sh"),
                        os.path.join(tmp, "tools", "stage_derived.sh"),
                    )
                    self.conflicting_merge("app/static/i18n/ui.en.json")
                    with open(os.path.join(tmp, "app/static/i18n/ui.en.json"), "rb") as fh:
                        before = fh.read()
                    result = self.run_script()
                    self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertIn(expected_err, result.stderr)
                    self.assertFalse(os.path.exists(regen_marker))
                    with open(os.path.join(tmp, "app/static/i18n/ui.en.json"), "rb") as fh:
                        self.assertEqual(before, fh.read())
                    self.assertIn(
                        "app/static/i18n/ui.en.json",
                        self.git("diff", "--name-only", "--diff-filter=U").stdout,
                    )
                finally:
                    self.repo = orig

    def test_goals_pointer_conflict_fails_safely_when_python_lookup_fails_or_is_empty(self):
        """A broken or empty --python lookup exits non-zero without editing GOALS.md."""
        cases = (
            ("exit_nonzero", "echo 'no interpreter' >&2; exit 1", "no interpreter"),
            ("empty", "exit 0", "interpreter path was empty"),
        )
        for label, body, expected_err in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                orig = self.repo
                try:
                    self.repo = tmp
                    self.git("init", "-q", "-b", "main")
                    self.git("config", "user.email", "t@example.com")
                    self.git("config", "user.name", "t")
                    regen_path = os.path.join(tmp, "tools", "regen_derived.sh")
                    os.makedirs(os.path.dirname(regen_path), exist_ok=True)
                    regen_marker = os.path.join(tmp, "ran_regen")
                    regen_marker_bash = get_bash_path(regen_marker)
                    write_bash_fixture(
                        regen_path,
                        "#!/bin/bash\n"
                        'if [ "${1:-}" = "--paths" ]; then\n'
                        "  printf '%s\\n' RESULTS_INDEX.md\n"
                        "  exit 0\n"
                        "fi\n"
                        'if [ "${1:-}" = "--python" ]; then\n'
                        f"  {body}\n"
                        "fi\n"
                        f"touch '{regen_marker_bash}'\n"
                        "exit 0\n",
                    )
                    copy_bash_fixture(
                        os.path.join(REPO, "tools", "stage_derived.sh"),
                        os.path.join(tmp, "tools", "stage_derived.sh"),
                    )
                    self.write("RESULTS_INDEX.md", "ok\n")
                    self._goals_pointer_conflict_with_labels("HEAD", "side")
                    with open(os.path.join(tmp, "GOALS.md"), "rb") as fh:
                        before = fh.read()
                    result = self.run_script()
                    self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertIn(expected_err, result.stderr)
                    self.assertFalse(os.path.exists(regen_marker))
                    with open(os.path.join(tmp, "GOALS.md"), "rb") as fh:
                        self.assertEqual(before, fh.read())
                finally:
                    self.repo = orig


if __name__ == "__main__":
    unittest.main()
