"""The derived-file merge scheme, tested against the ways it silently failed.

Five CI failures and repeated manual conflict resolution came from one thing:
RESULTS_INDEX.md, results_index.csv and the two audit JSONs are rebuilt from
other committed content, and every branch that regenerates one rewrites the
same aggregate lines. Any two such branches conflict, always, on lines that
carry no information.

The fix is .gitattributes `merge=ours` plus a post-merge/post-rewrite hook that
rebuilds the file from the merged tree. Both halves are required and BOTH
HALVES FAILED SILENTLY WHILE LOOKING CORRECT during development on 2026-08-20:

  * `.gitignore` line 8 is `.*`, which swallowed `.gitattributes`. `git add -A`
    reported nothing, the file was never committed, and merges kept conflicting
    with no visible cause.
  * The hook inherited GIT_DIR from git with no GIT_WORK_TREE beside it, in
    which state `git rev-parse --show-toplevel` fails - so the helper exited on
    its first line behind a `|| exit 0` and produced no output at all.
  * The helper's own "don't run mid-operation" guard tested for MERGE_HEAD, but
    git still holds MERGE_HEAD *while post-merge runs*, so the guard disabled
    the hook entirely.

Each of those produced a clean, quiet, successful-looking merge carrying a
stale index - the exact failure being fixed. So these tests assert the
properties that were violated, not that the scripts merely exist. Rule 21: the
instrument gets checked on cases whose answer is already known.
"""
from tests.test_support import get_isolated_git_environment
from contextlib import contextmanager
import os
import re
import subprocess
import unittest
from pathlib import Path

from tests import test_derived_metadata
from tests.test_support import get_bash_executable

REPO = Path(__file__).parent.parent.parent
DERIVED = ["RESULTS_INDEX.md", "results_index.csv",
           "ab_test_runtime/audit/artifact_structural_audit.json",
           "app/tests/unit_test_inventory.json",
           "app/static/i18n/ui.en.json"]


def posix_path(path):
    """Git Bash only searches POSIX-style PATH entries (C:/x -> /c/x)."""
    text = str(path).replace(os.sep, "/")
    if len(text) > 1 and text[1] == ":":
        return "/" + text[0].lower() + text[2:]
    return text


def bash_path(path):
    """One quoted, forward-slash word for a bash command string."""
    return "'" + str(path).replace(os.sep, "/").replace("'", "'\"'\"'") + "'"


STAGING_HELPER = "tools/stage_derived.sh"


def copy_staging_helper(repo):
    """Every staging caller runs tools/stage_derived.sh from its own repo.

    regen_derived_commit.sh, pre-commit, resolve_generated.sh and ready.sh all
    stage (or list) derived files through that one helper, so a fixture that
    copies a caller needs it too.
    """
    import shutil
    target = Path(repo) / STAGING_HELPER
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / STAGING_HELPER, target)
    target.chmod(0o755)
    return target


def run_with_fake_git(fake_bin, command, cwd, environment):
    """Run a bash command with fake_bin FIRST on the shell's own PATH.

    MEASURED on Windows: Git Bash prepends its /usr/bin to whatever PATH the
    process inherited, so a fake `git` handed over in env=... is never reached
    - the failure injection then runs the real git, and the test asserts an
    error the script never saw. The ordering only holds when PATH is set
    inside the shell that runs the script, which is the same technique
    InterpreterResolutionTest uses for its fake `git`.
    """
    script = 'PATH="%s:$PATH"; export PATH; %s' % (posix_path(fake_bin), command)
    return subprocess.run([get_bash_executable(), "--noprofile", "--norc", "-c", script],
                          cwd=cwd, env=environment, capture_output=True,
                          text=True, timeout=20)


class GitAttributesTest(unittest.TestCase):
    def test_gitattributes_is_not_swallowed_by_the_dotfile_ignore_rule(self):
        """`.*` in .gitignore hid it once; a negation must keep it visible."""
        ignore = (REPO / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".*", ignore.split("\n"),
                      "the broad dotfile rule this guards against is gone; "
                      "re-check whether the negation below is still needed")
        self.assertIn("!.gitattributes", ignore.split("\n"),
                      ".gitattributes is invisible to `git add -A` without "
                      "this negation, and the merge driver silently does "
                      "nothing")

    def test_gitattributes_is_actually_tracked(self):
        """Not ignored is not the same as committed. Ask git, not the file."""
        out = subprocess.run(["git", "ls-files", "--", ".gitattributes"],
                             cwd=REPO, capture_output=True, text=True)
        self.assertEqual(".gitattributes", out.stdout.strip(),
                         "the file exists but git is not tracking it, so no "
                         "clone or CI checkout has the merge driver")

    def test_every_derived_file_is_marked_merge_ours(self):
        for path in DERIVED:
            with self.subTest(path=path):
                out = subprocess.run(["git", "check-attr", "merge", "--", path],
                                     cwd=REPO, capture_output=True, text=True)
                self.assertIn("merge: ours", out.stdout,
                              f"{path} is rebuilt from committed content, so a "
                              f"textual merge of it is always wrong")


class HookHelperTest(unittest.TestCase):
    """Properties of tools/regen_derived_commit.sh, read as source.

    These are static assertions rather than a live merge because a live merge
    needs a scratch clone and ~9s of regeneration per case. What they pin are
    exactly the three lines whose absence made the hook a no-op.
    """

    def setUp(self):
        self.src = (REPO / "tools" / "regen_derived_commit.sh").read_text(encoding="utf-8")

    def test_it_drops_the_inherited_git_environment(self):
        """GIT_DIR without GIT_WORK_TREE breaks rev-parse --show-toplevel."""
        self.assertRegex(self.src, r"(?m)^unset .*\bGIT_DIR\b")

    def test_it_does_not_bail_out_on_merge_head(self):
        """git still holds MERGE_HEAD while post-merge runs.

        A guard on MERGE_HEAD is not a conservative choice here - it disables
        the hook on every merge, which is the only case it exists for.
        """
        code = re.sub(r"#[^\n]*", "", self.src)   # comments discuss it freely
        self.assertNotIn("MERGE_HEAD", code,
                         "a MERGE_HEAD guard makes this hook a no-op on merges")

    def test_it_commits_with_plumbing_not_git_commit(self):
        """`git commit -- <paths>` dies with 'partial commit during a merge',
        and a pathspec-free `git commit` would see MERGE_HEAD and build a
        second merge commit. commit-tree is immune to both."""
        code = re.sub(r"#[^\n]*", "", self.src)
        self.assertIn("commit-tree", code)
        # `commit-tree` contains "commit", so match the porcelain form exactly.
        self.assertNotRegex(code, r"git [^\n]*\bcommit\b(?!-tree)")

    def test_it_refuses_when_unrelated_changes_are_staged(self):
        """It commits the index, so anything else staged would ride along."""
        code = re.sub(r"#[^\n]*", "", self.src)
        self.assertIn("diff --cached --name-only", code)

    def test_it_is_guarded_against_re_entry(self):
        self.assertIn("ALEXANDRIA_REGEN_HOOK", self.src)


class InheritedGitEnvironmentTest(unittest.TestCase):
    """Every script a hook can reach must drop the git env it inherits.

    This is the bug that bit twice in one hour, in two different scripts, with
    two different symptoms: the merge helper exited silently, and the
    pre-commit path wrote an inventory EMPTY of the module being committed
    while printing "Unit test inventory matches discovery" over it. The second
    is the worse kind - a fallback that returns a plausible answer.
    """

    def test_regen_derived_unsets_it_before_running_git(self):
        src = (REPO / "tools" / "regen_derived.sh").read_text(encoding="utf-8")
        unset_at = src.index("unset GIT_DIR")
        first_git = src.index("git rev-parse")
        self.assertLess(unset_at, first_git,
                        "the unset must precede the first git call, or the "
                        "call it is protecting has already run")

    def test_the_pre_commit_hook_unsets_it_too(self):
        """It runs its own git-backed checks, outside regen_derived.sh."""
        src = (REPO / ".githooks" / "pre-commit").read_text(encoding="utf-8")
        self.assertIn("unset GIT_DIR", src)

    def test_the_merge_helper_unsets_it_too(self):
        src = (REPO / "tools" / "regen_derived_commit.sh").read_text(encoding="utf-8")
        self.assertIn("unset GIT_DIR", src)


class LiveCheckoutTest(unittest.TestCase):
    """The hook must never put a commit on the live tree's main.

    That checkout sits on main at origin/main and runs the GPU queue (Rule 24).
    Its derived files are whatever main has, which CI already validated, so a
    regeneration there can only differ because of artifacts a RUNNING job has
    written and not committed. Committing those would bake in-flight state into
    main and leave an unpushed commit behind.

    Not hypothetical: two such commits accumulated by 2026-08-20 and turned the
    next `git pull --ff-only` into "Not possible to fail-forward", with one of
    them holding the only copy of a chain script. A hook that recreated that on
    every pull would be a worse bug than the conflicts it removes.
    """

    def setUp(self):
        self.src = (REPO / "tools" / "regen_derived_commit.sh").read_text(encoding="utf-8")
        self.code = re.sub(r"#[^\n]*", "", self.src)

    def test_it_stops_when_head_is_exactly_at_upstream(self):
        self.assertIn("@{upstream}", self.code,
                      "without this the hook commits on the live tree's main "
                      "every time a pull moves an artifact")

    def test_the_upstream_check_comes_before_the_regeneration(self):
        """Ordering is the whole point on the live tree: a pull there should
        cost nothing, not nine seconds of regeneration thrown away."""
        upstream_at = self.code.index("@{upstream}")
        regen_at = self.code.index("regen_derived.sh")
        self.assertLess(upstream_at, regen_at,
                        "the guard runs after the work it exists to skip")

    def test_a_branch_ahead_of_upstream_is_not_skipped(self):
        """The guard must test equality, not merely 'has an upstream' - a
        feature branch always has one and always needs the rebuild."""
        self.assertRegex(self.code, r'\[ "\$upstream" = "\$\(git[^)]*rev-parse HEAD\)" \]')


class SingleSourceTest(unittest.TestCase):
    """Rule 15: one answer to "which files are derived and how".

    ready.sh, resolve_generated.sh and both hooks all needed this list. Four
    hand-maintained copies is precisely the drift that has already cost this
    repo an hour on llm_mode/base_url.
    """

    def test_the_derived_list_lives_in_exactly_one_script(self):
        regen = REPO / "tools" / "regen_derived.sh"
        self.assertTrue(regen.exists())
        for caller in ["ready.sh", "resolve_generated.sh",
                       ".githooks/pre-commit", ".githooks/post-merge",
                       ".githooks/post-rewrite"]:
            with self.subTest(caller=caller):
                text = (REPO / caller).read_text(encoding="utf-8")
                self.assertIn("regen_derived", text,
                              f"{caller} must delegate to tools/regen_derived.sh "
                              f"rather than keep its own copy of the list")

    def _run(self, flag):
        # This pins AUTOMATIC resolution in this checkout. An AA2_PYTHON
        # inherited from the caller is a different subject - InterpreterResolutionTest
        # owns the explicit-override cases - and an invalid one would make the
        # script refuse for a reason this test does not assert.
        return subprocess.run([get_bash_executable(), str(REPO / "tools" / "regen_derived.sh"), flag],
                              cwd=REPO, capture_output=True, text=True,
                              env=test_derived_metadata.fixture_environment())

    def test_paths_works_without_an_interpreter(self):
        """--paths must answer in ANY checkout, venv or not.

        CI has no app/env, and resolve_generated.sh's refusal path has to work
        there too - a script that cannot say which files are derived until it
        finds a venv fails for the wrong reason, which is the mistake that
        version of resolve_generated.sh already made once.
        """
        out = self._run("--paths")
        self.assertEqual(0, out.returncode, out.stderr)
        self.assertTrue(out.stdout.strip(), "--paths printed nothing")

    def test_python_either_answers_or_fails_loudly(self):
        """It must never invent a plausible interpreter.

        This test asserted a bare success and CI failed it on the first run,
        correctly: there is no app/env on a runner. The contract is not "always
        succeeds", it is "prints a real interpreter or refuses with a legible
        reason" - falling back to a bare python3 would get a
        ModuleNotFoundError halfway through a regeneration and read as a broken
        branch ([[Rule 21]]: the dangerous fallback is the one that looks fine).
        """
        out = self._run("--python")
        if out.returncode == 0:
            path = out.stdout.strip()
            self.assertTrue(os.access(path, os.X_OK),
                            f"reported {path!r} but it is not executable")
        else:
            self.assertIn("no interpreter", (out.stderr + out.stdout).lower(),
                          "it failed without saying why")
            self.assertFalse(out.stdout.strip(),
                             "it printed something on stdout while failing; a "
                             "caller doing python=$(... --python) would use it")

    def test_every_path_it_claims_is_derived_exists(self):
        out = subprocess.run([get_bash_executable(), str(REPO / "tools" / "regen_derived.sh"), "--paths"],
                             cwd=REPO, capture_output=True, text=True, env=get_isolated_git_environment())
        for path in out.stdout.split():
            with self.subTest(path=path):
                self.assertTrue((REPO / path).exists(),
                                f"{path} is listed as derived but is not here; "
                                f"a stale entry means the hooks stage nothing "
                                f"for it and it goes quietly out of date")


class InterpreterResolutionTest(unittest.TestCase):
    """The interpreter resolver, run against the real script in a tiny repo.

    Every fixture is a local `git init` under TemporaryDirectory - no clone, no
    venv, no generator. `--python` and `--metadata` stop before the generators,
    so the fake interpreter only has to be a file with the executable bit.

    The cases are the ones that were wrong or untested: a reusable interpreter
    outside app/env chosen explicitly, a bad value refused instead of silently
    falling back, the Windows Scripts/ layout, and the worktree path with a
    space in it that `awk '{print $2}'` truncated.
    """

    def _git(self, repo, *args):
        result = subprocess.run(["git", "-C", str(repo), *args],
                                capture_output=True, text=True, env=get_isolated_git_environment())
        self.assertEqual(0, result.returncode, result.stderr)
        return result.stdout

    def _repo(self, root):
        repo = root / "repo"
        repo.mkdir()
        self._git(repo, "init", "-q")
        self._git(repo, "config", "user.name", "Interpreter Fixture")
        self._git(repo, "config", "user.email", "fixture@example.invalid")
        self._git(repo, "config", "core.hooksPath", "no-hooks")
        return repo

    def _fake_python(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    @staticmethod
    def _forward(path):
        """Git and the script print drive paths with forward slashes."""
        return str(path).replace(os.sep, "/")

    @staticmethod
    def _posix(path):
        """Git Bash only searches POSIX-style PATH entries (C:/x -> /c/x)."""
        return posix_path(path)

    def _run(self, repo, arguments, extra_env=None):
        environment = test_derived_metadata.fixture_environment(extra_env)
        arguments = [arguments] if isinstance(arguments, str) else list(arguments)
        return subprocess.run(
            [get_bash_executable(), str(REPO / "tools" / "regen_derived.sh"), *arguments],
            cwd=repo, env=environment, capture_output=True, text=True,
            timeout=20)

    def test_explicit_override_is_used_verbatim_and_not_the_local_venv(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            local = self._fake_python(repo / "app" / "env" / "bin" / "python")
            override = self._fake_python(root / "override python")
            out = self._run(repo, "--python", {"AA2_PYTHON": str(override)})
            self.assertEqual(0, out.returncode, out.stderr)
            self.assertEqual(str(override), out.stdout.strip())
            self.assertNotEqual(str(local), out.stdout.strip())

    def test_relative_override_survives_generator_directory_changes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(Path(tmp))
            caller = repo / "caller"
            caller.mkdir()
            decoy = self._fake_python(repo / "app/env/bin/python")
            decoy.write_text('#!/bin/sh\nexit 64\n', encoding="utf-8")
            interpreter = self._fake_python(caller / "app/env/bin/python")
            interpreter.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$*" >> "$AA2_TEST_CALLS"\n',
                encoding="utf-8")
            marker = repo / "calls"
            environment = {"AA2_PYTHON": "app/env/bin/python",
                           "AA2_TEST_CALLS": str(marker)}
            query = self._run(caller, "--python", environment)
            self.assertEqual(0, query.returncode, query.stderr)
            self.assertTrue(query.stdout.strip().startswith("/"), query.stdout)
            self.assertTrue(query.stdout.strip().endswith(
                "/" + interpreter.relative_to(repo).as_posix()), query.stdout)
            result = self._run(caller, "--quiet", environment)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            calls = marker.read_text(encoding="utf-8").splitlines()
            self.assertEqual(6, len(calls), calls)
            self.assertEqual("update_test_inventory.py", calls[-1])

    def test_pre_commit_uses_the_shared_explicit_interpreter(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            tools = repo / "tools"
            tools.mkdir()
            shutil.copyfile(REPO / "tools/regen_derived.sh",
                            tools / "regen_derived.sh")
            (tools / "regen_derived.sh").chmod(0o755)
            interpreter = self._fake_python(root / "override python")
            interpreter.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$*" >> "$AA2_TEST_CALLS"\n',
                encoding="utf-8")
            (repo / "app").mkdir()
            marker = root / "calls"
            environment = test_derived_metadata.fixture_environment({
                "AA2_PYTHON": str(interpreter),
                "AA2_TEST_CALLS": str(marker),
            })
            result = subprocess.run(
                [get_bash_executable(), str(REPO / ".githooks/pre-commit")], cwd=repo,
                env=get_isolated_git_environment(environment), capture_output=True, text=True, timeout=20)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertTrue(marker.exists(), result.stdout + result.stderr)
            self.assertEqual(["update_api_contract_snapshots.py --check",
                              "update_test_inventory.py --check"],
                             marker.read_text(encoding="utf-8").splitlines())

    def test_invalid_explicit_override_refuses_instead_of_falling_back(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            self._fake_python(repo / "app" / "env" / "bin" / "python")
            directory = root / "a directory"
            directory.mkdir()
            values = {
                "missing path": str(root / "no such python"),
                "directory": str(directory),
                "shell command": "python3 -c pass",
            }
            for label, value in values.items():
                for flag in ("--python", "--metadata"):
                    with self.subTest(value=label, flag=flag):
                        out = self._run(repo, flag, {"AA2_PYTHON": value})
                        self.assertNotEqual(0, out.returncode,
                                            "a bad override silently resolved")
                        self.assertEqual("", out.stdout.strip(),
                                         "it printed a fallback interpreter")
                        self.assertIn("AA2_PYTHON", out.stderr)
                        self.assertIn("not an executable file", out.stderr)

    def test_no_interpreter_refuses_and_invents_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(Path(tmp))
            for flag in ("--python", "--metadata"):
                with self.subTest(flag=flag):
                    out = self._run(repo, flag)
                    self.assertNotEqual(0, out.returncode)
                    self.assertEqual("", out.stdout.strip())
                    self.assertIn("no interpreter", out.stderr.lower())

    def test_paths_answers_before_interpreter_resolution(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(Path(tmp))
            for label, extra_env in (
                    ("no interpreter", None),
                    ("an invalid override", {"AA2_PYTHON": "python3 -c pass"})):
                with self.subTest(case=label):
                    out = self._run(repo, "--paths", extra_env)
                    self.assertEqual(0, out.returncode, out.stderr)
                    self.assertEqual(
                        ["RESULTS_INDEX.md", "results_index.csv",
                         "LEGACY_ATTRIBUTION_AUDIT_2026-08-05.md",
                         "ab_test_runtime/audit/artifact_structural_audit.json",
                         "ab_test_runtime/audit/legacy_attribution_audit.json",
                         "ab_test_runtime/audit/goal_evidence_audit.json",
                         "app/tests/unit_test_inventory.json",
                         "app/static/i18n/ui.en.json"],
                        out.stdout.split())

    def test_automatic_resolution_accepts_windows_scripts_and_prefers_posix(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(Path(tmp))
            windows = self._fake_python(
                repo / "app" / "env" / "Scripts" / "python.exe")
            out = self._run(repo, "--python")
            self.assertEqual(0, out.returncode, out.stderr)
            self.assertEqual(self._forward(windows), out.stdout.strip())

            posix = self._fake_python(repo / "app" / "env" / "bin" / "python")
            out = self._run(repo, "--python")
            self.assertEqual(0, out.returncode, out.stderr)
            self.assertEqual(self._forward(posix), out.stdout.strip(),
                             "the POSIX venv layout must stay the first choice")

    def test_main_checkout_path_with_spaces_is_not_truncated(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            main = root / "main checkout with spaces"
            interpreter = self._fake_python(
                main / "app" / "env" / "bin" / "python")
            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            wrapper = fake_bin / "git"
            wrapper.write_text(
                '#!/bin/bash\n'
                'case " $* " in\n'
                '  *" worktree list --porcelain "*)\n'
                '    printf \'worktree %s\\n\' "$AA2_TEST_MAIN"\n'
                '    exit 0\n'
                '    ;;\n'
                'esac\n'
                'exec "$AA2_TEST_REAL_GIT" "$@"\n',
                encoding="utf-8")
            wrapper.chmod(0o755)
            environment = test_derived_metadata.fixture_environment({
                "AA2_TEST_MAIN": self._forward(main),
                "AA2_TEST_REAL_GIT": shutil.which("git"),
            })
            # Git Bash puts its own /usr/bin ahead of any inherited PATH, so a
            # fake `git` is only first when PATH is set inside the shell that
            # sources the script. Sourcing is still the real script.
            command = ('PATH="%s:$PATH"; export PATH; . "%s" --python'
                       % (self._posix(fake_bin),
                          self._posix(REPO / "tools" / "regen_derived.sh")))
            out = subprocess.run(
                [get_bash_executable(), "--noprofile", "--norc", "-c", command],
                cwd=repo, env=environment, capture_output=True, text=True,
                timeout=20)
            self.assertEqual(0, out.returncode, out.stderr)
            self.assertEqual(self._forward(interpreter), out.stdout.strip())
            self.assertIn("main checkout with spaces", out.stdout)
            interpreter.unlink()
            windows = self._fake_python(
                main / "app" / "env" / "Scripts" / "python.exe")
            out = subprocess.run(
                [get_bash_executable(), "--noprofile", "--norc", "-c", command],
                cwd=repo, env=environment, capture_output=True, text=True,
                timeout=20)
            self.assertEqual(0, out.returncode, out.stderr)
            self.assertEqual(self._forward(windows), out.stdout.strip())

    def test_invalid_override_and_absent_interpreter_have_distinct_exit_codes(self):
        """A caller must be able to tell "misconfigured" from "no venv here".

        Both used to exit 1, so the pre-commit hook could not tell a typo in
        AA2_PYTHON from a checkout that simply has no venv - and treated the
        first as the second.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(Path(tmp))
            for flag in ("--python", "--metadata"):
                with self.subTest(flag=flag, case="absent"):
                    out = self._run(repo, flag)
                    self.assertEqual(1, out.returncode, out.stderr)
                    self.assertIn("no interpreter", out.stderr.lower())
                with self.subTest(flag=flag, case="invalid"):
                    out = self._run(repo, flag, {"AA2_PYTHON": "python3 -c pass"})
                    self.assertEqual(2, out.returncode, out.stderr)
                    self.assertIn("AA2_PYTHON", out.stderr)

    def pre_commit_fixture(self, root, interpreter=None):
        """A disposable repo holding the real hook's own resolver and paths."""
        import shutil
        repo = self._repo(root)
        tools = repo / "tools"
        tools.mkdir()
        shutil.copyfile(REPO / "tools/regen_derived.sh", tools / "regen_derived.sh")
        (tools / "regen_derived.sh").chmod(0o755)
        (repo / "app").mkdir()
        if interpreter is not None:
            self._fake_python(root / "override python").write_text(interpreter, encoding="utf-8")
        return repo

    def run_pre_commit(self, repo, extra_env):
        return subprocess.run(
            [get_bash_executable(), str(REPO / ".githooks/pre-commit")], cwd=repo,
            env=get_isolated_git_environment(test_derived_metadata.fixture_environment(extra_env)),
            capture_output=True, text=True, timeout=20)

    def test_invalid_override_blocks_the_commit_instead_of_skipping_the_checks(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "calls"
            repo = self.pre_commit_fixture(root)
            result = self.run_pre_commit(repo, {"AA2_PYTHON": "python3 -c pass",
                                                "AA2_TEST_CALLS": str(marker)})
            self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn("fix or unset AA2_PYTHON", result.stderr)
            self.assertNotIn("skipping snapshot checks", result.stderr)
            self.assertFalse(marker.exists(), "a bad override ran the checks anyway")

    def test_absent_interpreter_skips_both_checks_with_an_explicit_not_verified_notice(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "calls"
            repo = self.pre_commit_fixture(root)
            result = self.run_pre_commit(repo, {"AA2_TEST_CALLS": str(marker)})
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn("NOT verified", result.stderr)
            self.assertIn("API contract snapshots", result.stderr)
            self.assertIn("unit-test inventory", result.stderr)
            self.assertIn("CI runs both", result.stderr)
            self.assertFalse(marker.exists(), "it claimed to skip and ran them anyway")

    def test_unverifiable_inventory_is_not_reported_as_drift(self):
        """The pair that must never be merged: 2 cannot verify, 1 drift.

        Before this, every non-zero from the inventory check was printed as
        "unit-test inventory drift" - including a traceback, where nothing had
        been compared at all.
        """
        import tempfile
        interpreter = (
            '#!/bin/sh\n'
            'printf "%s\\n" "$*" >> "$AA2_TEST_CALLS"\n'
            'case "$1" in\n'
            '  update_api_contract_snapshots.py) exit 0 ;;\n'
            '  update_test_inventory.py) exit "$AA2_TEST_INVENTORY_STATUS" ;;\n'
            'esac\n'
            'exit 0\n')
        for status, expected in ((2, "could not be verified"), (1, "drift")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                marker = root / "calls"
                repo = self.pre_commit_fixture(root, interpreter=interpreter)
                result = self.run_pre_commit(repo, {
                    "AA2_PYTHON": str(root / "override python"),
                    "AA2_TEST_CALLS": str(marker),
                    "AA2_TEST_INVENTORY_STATUS": str(status)})
                self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertIn(expected, result.stderr)
                if status == 2:
                    self.assertNotIn("drift", result.stderr)
                self.assertEqual(
                    ["update_api_contract_snapshots.py --check",
                     "update_test_inventory.py --check"],
                    marker.read_text(encoding="utf-8").splitlines())

    def test_invalid_override_during_regeneration_is_fatal_and_rebuilds_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            tools = repo / "tools"
            tools.mkdir()
            copy_staging_helper(repo)
            producer = tools / "regen_derived.sh"
            producer.write_text(
                '#!/bin/sh\ncase "${1:-}" in\n'
                '  --quiet) exit 2 ;;\n'
                '  --python) printf "/nonexistent\\n" ; exit 0 ;;\n'
                '  --paths) printf "RESULTS_INDEX.md\\n" ;;\n'
                'esac\nexit 0\n', encoding="utf-8")
            producer.chmod(0o755)
            (repo / "app" / "tests").mkdir(parents=True)
            (repo / "app" / "tests" / "test_probe.py").write_text(
                "import unittest\n", encoding="utf-8")
            self._git(repo, "add", "app/tests/test_probe.py")
            marker = root / "calls"
            result = self.run_pre_commit(repo, {"AA2_TEST_CALLS": str(marker)})
            self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn("no derived file was rebuilt", result.stderr)
            self.assertIn("fix or unset AA2_PYTHON", result.stderr)
            self.assertNotIn("CI will check them", result.stderr)
            self.assertFalse(marker.exists(), "the checks ran after a fatal regeneration")

    def test_regeneration_keeps_the_inventory_tools_own_diagnostics(self):
        """The inventory's stderr is how a missing import reaches the operator.

        Measured on a host without fcntl: discarding stderr left
        "regen_derived: update_test_inventory FAILED" as the only symptom, and
        the tool's own "cannot verify / missing module fcntl" lines - the ones
        that name the fix - were gone. The other generators keep 2>&1.
        """
        source = (REPO / "tools/regen_derived.sh").read_text(encoding="utf-8")
        self.assertNotIn("update_test_inventory.py >/dev/null 2>&1", source)
        self.assertIn("update_test_inventory.py >/dev/null )", source)

    def test_metadata_prints_one_interpreter_and_paths_without_generators(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = self._repo(root)
            marker = root / "interpreter-ran"
            interpreter = repo / "app" / "env" / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_text(
                '#!/bin/sh\nprintf "ran" > "$AA2_TEST_MARKER"\n',
                encoding="utf-8")
            interpreter.chmod(0o755)
            out = self._run(repo, "--metadata", {
                "AA2_TEST_MARKER": str(marker),
            })
            self.assertEqual(0, out.returncode, out.stderr)
            lines = out.stdout.splitlines()
            self.assertEqual(self._forward(interpreter), lines[0])
            self.assertEqual(8, len(lines) - 1,
                             "--metadata must still print the full derived set")
            self.assertIn("RESULTS_INDEX.md", lines[1:])
            self.assertIn("app/tests/unit_test_inventory.json", lines[1:])
            self.assertFalse(marker.exists(),
                             "--metadata ran a generator; it must only report")
            for arguments in (("--metdata",), ("--quiet", "extra"),
                              ("--python", "extra"), ("--metadata", "extra"),
                              ("--paths", "extra"), ("--quiet", "--quiet")):
                with self.subTest(arguments=arguments):
                    marker.unlink(missing_ok=True)
                    invalid = self._run(repo, arguments, {
                        "AA2_TEST_MARKER": str(marker),
                    })
                    self.assertEqual(2, invalid.returncode,
                                     invalid.stdout + invalid.stderr)
                    self.assertIn("Usage:", invalid.stderr)
                    self.assertEqual("", invalid.stdout)
                    self.assertFalse(marker.exists(),
                                     "invalid arguments ran a generator")


class InstallerTest(unittest.TestCase):
    def test_the_installer_sets_both_halves(self):
        """.gitattributes alone does nothing: `ours` is not a built-in driver,
        and with merge.ours.driver unset git ignores the attribute silently."""
        src = (REPO / "tools" / "install_git_hooks.sh").read_text(encoding="utf-8")
        self.assertIn("merge.ours.driver", src)
        self.assertIn("core.hooksPath", src)

    def test_ready_installs_the_hooks(self):
        """A checkout where nobody ran the installer has none of this, and the
        conflicts come straight back. ready.sh is the habit that already
        exists, so it is where installation belongs."""
        self.assertIn("install_git_hooks.sh",
                      (REPO / "ready.sh").read_text(encoding="utf-8"))





class DerivedPathFailureArtifactTests(unittest.TestCase):
    def test_missing_or_failed_path_list_cannot_commit_unrelated_staged_work(self):
        import shutil
        import tempfile
        for mode in ('exit 7', "printf '\\n \\t\\n'; exit 0", "echo derived.txt; exit 7"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                def git(*args):
                    return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,check=True, env=get_isolated_git_environment()).stdout.strip()
                git('init','-q')
                git('config','user.name','Hook Fixture')
                git('config','user.email','fixture@example.invalid')
                git('config','core.hooksPath',str(repo/'no-hooks'))
                (repo/'derived.txt').write_text('old index\n')
                (repo/'unrelated.txt').write_text('original work\n')
                git('add','derived.txt','unrelated.txt');git('commit','-qm','Fixture')
                before_head=git('rev-parse','HEAD')
                (repo/'unrelated.txt').write_text('user staged change\n');git('add','unrelated.txt')
                before_index=git('write-tree')
                tools=repo/'tools';tools.mkdir()
                helper=tools/'regen_derived_commit.sh'
                shutil.copy2(REPO/'tools/regen_derived_commit.sh',helper)
                copy_staging_helper(repo)
                regen=tools/'regen_derived.sh'
                regen.write_text('#!/bin/bash\nif [ "$1" = "--paths" ]; then\n'+mode+'\nfi\nprintf "new index\\n" > derived.txt\n')
                regen.chmod(0o755)
                environment=get_isolated_git_environment()
                environment.pop('ALEXANDRIA_REGEN_HOOK', None)
                result=subprocess.run([get_bash_executable(),str(helper),'fixture-hook'],cwd=repo,env=environment,
                                      capture_output=True,text=True,timeout=10)
                self.assertEqual(0,result.returncode,result.stderr)
                self.assertEqual(before_head,git('rev-parse','HEAD'),'Path-list failure committed user work')
                self.assertEqual(before_index,git('write-tree'),'Path-list failure modified user staging')
                self.assertEqual('user staged change\n',(repo/'unrelated.txt').read_text())
                self.assertEqual('new index\n',(repo/'derived.txt').read_text())
                self.assertIn('derived file paths',result.stderr)


    def test_valid_path_list_commits_only_derived_artifact_and_keeps_user_work_dirty(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)
            def git(*args):
                return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,check=True, env=get_isolated_git_environment()).stdout.strip()
            git('init','-q');git('config','user.name','Hook Fixture');git('config','user.email','fixture@example.invalid')
            git('config','core.hooksPath',str(repo/'no-hooks'))
            (repo/'derived.txt').write_text('old index\n');(repo/'unrelated.txt').write_text('original work\n')
            git('add','derived.txt','unrelated.txt');git('commit','-qm','Fixture')
            original=git('rev-parse','HEAD')
            (repo/'unrelated.txt').write_text('user unstaged change\n')
            tools=repo/'tools';tools.mkdir()
            helper=tools/'regen_derived_commit.sh';shutil.copy2(REPO/'tools/regen_derived_commit.sh',helper)
            copy_staging_helper(repo)
            regen=tools/'regen_derived.sh'
            regen.write_text('#!/bin/bash\nif [ "$1" = "--paths" ]; then echo derived.txt; exit 0; fi\nprintf "new index\\n" > derived.txt\n')
            regen.chmod(0o755)
            environment=get_isolated_git_environment()
            environment.pop('ALEXANDRIA_REGEN_HOOK', None)
            result=subprocess.run([get_bash_executable(),str(helper),'fixture-hook'],cwd=repo,env=environment,
                                  capture_output=True,text=True,timeout=10)
            self.assertEqual(0,result.returncode,result.stderr)
            self.assertNotEqual(original,git('rev-parse','HEAD'))
            self.assertEqual(original,git('rev-parse','HEAD^'))
            self.assertEqual('new index',git('show','HEAD:derived.txt'))
            self.assertEqual('original work',git('show','HEAD:unrelated.txt'))
            self.assertEqual('user unstaged change\n',(repo/'unrelated.txt').read_text())
            self.assertEqual('derived.txt',git('diff-tree','--no-commit-id','--name-only','-r','HEAD'))
            self.assertEqual('',git('diff','--cached','--name-only'))
            self.assertIn('rebuilt derived files',result.stdout)


class DerivedCommitFailureTests(unittest.TestCase):
    def make_repo(self, root):
        from pathlib import Path
        tools = root / "tools"
        tools.mkdir()
        helper = tools / "regen_derived_commit.sh"
        helper.write_bytes((REPO / "tools/regen_derived_commit.sh").read_bytes())
        helper.chmod(0o755)
        copy_staging_helper(root)
        producer = tools / "regen_derived.sh"
        producer.write_text("#!/bin/bash\nif [ \"${1:-}\" = \"--paths\" ]; then\n"
                            "  printf '%s\\n' RESULTS_INDEX.md results_index.csv\nfi\n", encoding="utf-8")
        producer.chmod(0o755)
        (root / "RESULTS_INDEX.md").write_text("old index\n")
        (root / "results_index.csv").write_text("old csv\n")
        (root / "unrelated_RESULTS_INDEX.md").write_text("foreign old\n")
        self.git(root, "init", "-q")
        self.git(root, "config", "user.name", "Fixture")
        self.git(root, "config", "user.email", "fixture@example.invalid")
        self.git(root, "config", "core.hooksPath", "/dev/null")
        self.git(root, "add", ".")
        self.git(root, "commit", "-qm", "fixture base")
        return helper

    def git(self, root, *args):
        result = subprocess.run(["git", "-C", str(root), *args],
                                capture_output=True, text=True, env=get_isolated_git_environment())
        self.assertEqual(0, result.returncode, result.stderr)
        return result.stdout.strip()

    def test_foreign_staged_path_containing_derived_name_cannot_ride_in_commit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = self.make_repo(root)
            before = self.git(root, "rev-parse", "HEAD")
            (root / "RESULTS_INDEX.md").write_text("new index\n")
            (root / "unrelated_RESULTS_INDEX.md").write_text("foreign new\n")
            self.git(root, "add", "unrelated_RESULTS_INDEX.md")
            result = subprocess.run([get_bash_executable(), str(helper), "fixture"], cwd=root,
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(before, self.git(root, "rev-parse", "HEAD"))
            self.assertIn("other changes are staged", result.stderr)
            self.assertEqual("foreign old", self.git(root, "show", "HEAD:unrelated_RESULTS_INDEX.md"))
            self.assertEqual("foreign new", self.git(root, "show", ":unrelated_RESULTS_INDEX.md"))
            self.assertEqual("old index", self.git(root, "show", ":RESULTS_INDEX.md"))

    def test_staging_failure_stops_before_commit_tree_and_preserves_original_head(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = self.make_repo(root)
            before = self.git(root, "rev-parse", "HEAD")
            (root / "RESULTS_INDEX.md").write_text("new index\n")
            (root / "results_index.csv").write_text("new csv\n")
            executable = root / "bin" / "git"
            executable.parent.mkdir()
            executable.write_text(
                '#!/bin/bash\nprintf "%s\\n" "$*" >> "$HOOK_TEST_COMMANDS"\n'
                'if [ "${3:-}" = "add" ]; then\n'
                '  "$HOOK_TEST_GIT" -C "$2" add -- RESULTS_INDEX.md || exit $?\n'
                '  echo "fixture staging failure" >&2\n  exit 57\nfi\n'
                'exec "$HOOK_TEST_GIT" "$@"\n', encoding="utf-8")
            executable.chmod(0o755)
            commands = root / "commands.log"
            environment = get_isolated_git_environment()
            environment.update(HOOK_TEST_GIT=shutil.which("git"), HOOK_TEST_COMMANDS=str(commands))
            result = run_with_fake_git(executable.parent,
                                       "bash %s fixture" % bash_path(helper),
                                       root, environment)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(before, self.git(root, "rev-parse", "HEAD"))
            self.assertIn("could not stage derived files", result.stderr)
            calls = commands.read_text().splitlines()
            self.assertFalse(any("commit-tree" in line for line in calls), calls)
            self.assertEqual("new index", self.git(root, "show", ":RESULTS_INDEX.md"))
            self.assertEqual("old csv", self.git(root, "show", ":results_index.csv"))
            self.assertEqual("old index", self.git(root, "show", "HEAD:RESULTS_INDEX.md"))

    def test_exact_derived_staged_paths_and_working_changes_commit_only_rebuild(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = self.make_repo(root)
            before = self.git(root, "rev-parse", "HEAD")
            (root / "RESULTS_INDEX.md").write_text("new index\n")
            self.git(root, "add", "RESULTS_INDEX.md")
            (root / "results_index.csv").write_text("new csv\n")
            result = subprocess.run([get_bash_executable(), str(helper), "fixture"], cwd=root,
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertNotEqual(before, self.git(root, "rev-parse", "HEAD"))
            self.assertEqual(before, self.git(root, "rev-parse", "HEAD^"))
            self.assertEqual("new index", self.git(root, "show", "HEAD:RESULTS_INDEX.md"))
            self.assertEqual("new csv", self.git(root, "show", "HEAD:results_index.csv"))
            self.assertEqual("foreign old", self.git(root, "show", "HEAD:unrelated_RESULTS_INDEX.md"))
            self.assertEqual("", self.git(root, "diff", "--cached", "--name-only"))


class DerivedCommitDetectorTests(unittest.TestCase):
    make_repo = DerivedCommitFailureTests.make_repo
    git = DerivedCommitFailureTests.git

    def make_audit_repo(self, root):
        helper = self.make_repo(root)
        audit = root / "ab_test_runtime" / "audit"
        audit.mkdir(parents=True)
        (audit / "artifact_structural_audit.json").write_text('{"old": true}\n')
        producer = root / "tools" / "regen_derived.sh"
        producer.write_text("#!/bin/bash\nif [ \"${1:-}\" = \"--paths\" ]; then\n"
                            "  printf '%s\\n' RESULTS_INDEX.md results_index.csv ab_test_runtime/audit/artifact_structural_audit.json ab_test_runtime/audit/goal_evidence_audit.json\nfi\n")
        self.git(root, "add", "tools/regen_derived.sh", "ab_test_runtime/audit/artifact_structural_audit.json")
        self.git(root, "commit", "-qm", "audit fixture base")
        return helper, audit

    def test_registered_audit_output_is_allowed_but_foreign_directory_is_not(self):
        import tempfile
        for foreign in (False, True):
            with self.subTest(foreign=foreign), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                helper, audit = self.make_audit_repo(root)
                before = self.git(root, "rev-parse", "HEAD")
                (root / "RESULTS_INDEX.md").write_text("new index\n")
                target = (root / "ab_test_runtime" / "audit_extra") if foreign else audit
                target.mkdir(exist_ok=True)
                new = target / "goal_evidence_audit.json"
                new.write_text('{"new": true}\n')
                self.git(root, "add", str(new.relative_to(root)))
                result = subprocess.run([get_bash_executable(), str(helper), "fixture"], cwd=root,
                                        capture_output=True, text=True, env=get_isolated_git_environment())
                self.assertEqual(0, result.returncode, result.stderr)
                if foreign:
                    self.assertEqual(before, self.git(root, "rev-parse", "HEAD"))
                    self.assertIn("other changes are staged", result.stderr)
                    self.assertEqual(new.relative_to(root).as_posix(), self.git(root, "diff", "--cached", "--name-only"))
                else:
                    self.assertNotEqual(before, self.git(root, "rev-parse", "HEAD"))
                    self.assertEqual('{"new": true}', self.git(root, "show", "HEAD:ab_test_runtime/audit/goal_evidence_audit.json"))
                    self.assertEqual("new index", self.git(root, "show", "HEAD:RESULTS_INDEX.md"))

    def test_new_untracked_and_already_staged_derived_outputs_trigger_real_commit(self):
        import tempfile
        for staged in (False, True):
            with self.subTest(staged=staged), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                helper, audit = self.make_audit_repo(root)
                before = self.git(root, "rev-parse", "HEAD")
                new = audit / "goal_evidence_audit.json"
                new.write_text('{"new": true}\n')
                if staged:
                    self.git(root, "add", str(new.relative_to(root)))
                self.assertEqual("", self.git(root, "diff", "--name-only"))
                result = subprocess.run([get_bash_executable(), str(helper), "fixture"], cwd=root,
                                        capture_output=True, text=True, env=get_isolated_git_environment())
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertNotEqual(before, self.git(root, "rev-parse", "HEAD"))
                self.assertEqual(before, self.git(root, "rev-parse", "HEAD^"))
                self.assertEqual('{"new": true}', self.git(root, "show", "HEAD:ab_test_runtime/audit/goal_evidence_audit.json"))
                self.assertEqual("", self.git(root, "diff", "--cached", "--name-only"))

    def test_clean_derived_state_does_not_commit_unrelated_working_changes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper, audit = self.make_audit_repo(root)
            before = self.git(root, "rev-parse", "HEAD")
            (root / "unrelated_RESULTS_INDEX.md").write_text("foreign new\n")
            result = subprocess.run([get_bash_executable(), str(helper), "fixture"], cwd=root,
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(before, self.git(root, "rev-parse", "HEAD"))
            self.assertEqual("", self.git(root, "diff", "--cached", "--name-only"))
            self.assertEqual("foreign new\n", (root / "unrelated_RESULTS_INDEX.md").read_text())


    def test_git_inspection_failure_preserves_head_and_the_entire_index(self):
        import shutil
        import tempfile
        for command in ("status", "diff"):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                helper, audit = self.make_audit_repo(root)
                (root / "RESULTS_INDEX.md").write_text("new index\n")
                (audit / "goal_evidence_audit.json").write_text('{"new": true}\n')
                self.git(root, "add", "ab_test_runtime/audit/goal_evidence_audit.json")
                before_head = self.git(root, "rev-parse", "HEAD")
                before_index = self.git(root, "write-tree")
                executable = root / "bin" / "git"
                executable.parent.mkdir()
                executable.write_text(
                    '#!/bin/bash\nprintf "%s\\n" "$*" >> "$HOOK_TEST_COMMANDS"\n'
                    'if [ "${3:-}" = "$HOOK_TEST_FAIL" ]; then\n'
                    '  echo "fixture inspection failure" >&2\n  exit 58\nfi\n'
                    'exec "$HOOK_TEST_GIT" "$@"\n', encoding="utf-8")
                executable.chmod(0o755)
                commands = root / "commands.log"
                environment = get_isolated_git_environment()
                environment.update(HOOK_TEST_GIT=shutil.which("git"), HOOK_TEST_COMMANDS=str(commands),
                                   HOOK_TEST_FAIL=command)
                result = run_with_fake_git(executable.parent,
                                           "bash %s fixture" % bash_path(helper),
                                           root, environment)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn("could not inspect", result.stderr)
                self.assertEqual(before_head, self.git(root, "rev-parse", "HEAD"))
                self.assertEqual(before_index, self.git(root, "write-tree"))
                self.assertFalse(any("commit-tree" in line or " add " in line
                                     for line in commands.read_text().splitlines()))


class ReadyStagingGateTests(unittest.TestCase):
    def _fixture(self, repo):
        import shutil
        for name in ("tools", "app/tests", "ab_test_runtime/audit"):
            (repo / name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "ready.sh", repo / "ready.sh")
        copy_staging_helper(repo)
        scripts = {
            "tools/install_git_hooks.sh": "#!/bin/bash\nexit 0\n",
            "tools/regen_derived.sh": ('#!/bin/bash\n'
                                       'if [ "${1:-}" = "--python" ]; then echo "$(dirname "$0")/fixture-python"; fi\n'
                                       'if [ "${1:-}" = "--paths" ]; then printf "%s\\n" '
                                       'app/tests/unit_test_inventory.json ab_test_runtime/audit/goal_evidence_audit.json; fi\n'),
            "tools/fixture-python": '#!/bin/bash\ncase "$1" in *verify_release.py) touch "$(dirname "$0")/../verifier-ran";; esac\nexit 0\n',
        }
        for name, text in scripts.items():
            (repo / name).write_text(text)
            (repo / name).chmod(0o755)
        (repo / "app/tests/unit_test_inventory.json").write_text('{"old": []}\n')
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=get_isolated_git_environment())
        subprocess.run(["git", "config", "user.name", "Ready Fixture"], cwd=repo, check=True, env=get_isolated_git_environment())
        subprocess.run(["git", "config", "user.email", "ready@example.invalid"], cwd=repo, check=True, env=get_isolated_git_environment())
        subprocess.run(["git", "config", "core.hooksPath", "no-hooks"], cwd=repo, check=True, env=get_isolated_git_environment())
        subprocess.run(["git", "add", "."], cwd=repo, check=True, env=get_isolated_git_environment())
        subprocess.run(["git", "commit", "-qm", "Fixture"], cwd=repo, check=True, env=get_isolated_git_environment())

    def test_untracked_and_unstaged_derived_files_refuse_before_release_verifier(self):
        import tempfile
        for kind in ("new_inventory", "new_audit", "modified", "deleted"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                self._fixture(repo)
                inventory = repo / "app/tests/unit_test_inventory.json"
                if kind == "new_inventory":
                    subprocess.run(["git", "rm", "--cached", str(inventory)], cwd=repo, check=True, capture_output=True, env=get_isolated_git_environment())
                elif kind == "new_audit":
                    (repo / "ab_test_runtime/audit/goal_evidence_audit.json").write_text('{"artifact": "new"}')
                elif kind == "modified":
                    inventory.write_text('{"new": []}')
                else:
                    inventory.unlink()
                before_index = subprocess.check_output(["git", "write-tree"], cwd=repo, env=get_isolated_git_environment())
                before_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=get_isolated_git_environment())
                result = subprocess.run([get_bash_executable(), str(repo / "ready.sh")], cwd=repo, capture_output=True, text=True, env=get_isolated_git_environment())
                self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                self.assertIn("NOT READY", result.stdout)
                self.assertFalse((repo / "verifier-ran").exists())
                self.assertEqual(before_index, subprocess.check_output(["git", "write-tree"], cwd=repo, env=get_isolated_git_environment()))
                self.assertEqual(before_head, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=get_isolated_git_environment()))

    def test_clean_or_fully_staged_derived_changes_reach_verifier_despite_unrelated_untracked_work(self):
        import tempfile
        for staged in (False, True):
            with self.subTest(staged=staged), tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                self._fixture(repo)
                (repo / "unrelated.py").write_text("user work")
                if staged:
                    (repo / "app/tests/unit_test_inventory.json").write_text('{"new": []}')
                    (repo / "ab_test_runtime/audit/goal_evidence_audit.json").write_text('{"artifact": "new"}')
                    subprocess.run(["git", "add", "app/tests/unit_test_inventory.json", "ab_test_runtime/audit/goal_evidence_audit.json"], cwd=repo, check=True, env=get_isolated_git_environment())
                before_index = subprocess.check_output(["git", "write-tree"], cwd=repo, env=get_isolated_git_environment())
                result = subprocess.run([get_bash_executable(), str(repo / "ready.sh")], cwd=repo, capture_output=True, text=True, env=get_isolated_git_environment())
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertTrue((repo / "verifier-ran").is_file())
                self.assertEqual("user work", (repo / "unrelated.py").read_text())
                self.assertEqual(before_index, subprocess.check_output(["git", "write-tree"], cwd=repo, env=get_isolated_git_environment()))

    def test_git_status_failure_cannot_report_a_clean_staging_gate(self):
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._fixture(repo)
            bin_dir = repo / "bin"
            bin_dir.mkdir()
            git = shutil.which("git")
            (bin_dir / "git").write_text('#!/bin/bash\nif [ "${3:-}" = "status" ]; then exit 61; fi\nexec "' + git + '" "$@"\n')
            (bin_dir / "git").chmod(0o755)
            result = run_with_fake_git(bin_dir, "bash %s" % bash_path(repo / "ready.sh"),
                                       repo, get_isolated_git_environment())
            self.assertEqual(2, result.returncode, result.stdout + result.stderr)
            self.assertIn("cannot inspect", result.stderr)
            self.assertFalse((repo / "verifier-ran").exists())


    def test_only_registered_derived_paths_block_and_excluded_new_ones_count(self):
        """ready.sh reads the derived list from regen_derived.sh --paths.

        Its old hand-kept list covered the whole ab_test_runtime/audit
        directory, and its status call had no --ignored. A machine-local file
        there blocked it, and a new derived file hidden by a local exclude
        passed as "nothing unstaged".
        """
        import tempfile
        with self.subTest(case="new derived file under an excluded directory"), \
                tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._fixture(repo)
            (repo / ".git" / "info" / "exclude").write_text("/ab_test_runtime/\n", encoding="utf-8")
            (repo / "ab_test_runtime/audit/goal_evidence_audit.json").write_text('{"new": true}\n')
            result = subprocess.run([get_bash_executable(), str(repo / "ready.sh")], cwd=repo,
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(2, result.returncode, result.stdout + result.stderr)
            self.assertIn("NOT READY", result.stdout)
            self.assertIn("git add -f -- ab_test_runtime/audit/goal_evidence_audit.json", result.stdout)
            self.assertFalse((repo / "verifier-ran").exists())
        with self.subTest(case="machine-local file beside the derived files"), \
                tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._fixture(repo)
            (repo / "ab_test_runtime/audit/machine_local.json").write_text('{"local": true}\n')
            result = subprocess.run([get_bash_executable(), str(repo / "ready.sh")], cwd=repo,
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn("nothing unstaged", result.stdout)
            self.assertTrue((repo / "verifier-ran").is_file())


class ActualDerivedPathSafetyTests(unittest.TestCase):
    def test_real_helpers_publish_only_registered_outputs_and_refuse_foreign_staging(self):
        import shutil
        import tempfile
        for staged in (False, True):
            with self.subTest(staged=staged), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                def git(*args):
                    return subprocess.check_output(['git','-C',str(root),*args],text=True, env=get_isolated_git_environment()).strip()
                git('init','-q');git('config','user.name','Fixture')
                git('config','user.email','fixture@example.invalid');git('config','core.hooksPath','/dev/null')
                tools=root/'tools';tools.mkdir()
                for name in ('regen_derived.sh','regen_derived_commit.sh','stage_derived.sh'):
                    shutil.copy2(REPO/'tools'/name,tools/name)
                outputs=('RESULTS_INDEX.md','results_index.csv','LEGACY_ATTRIBUTION_AUDIT_2026-08-05.md',
                         'ab_test_runtime/audit/artifact_structural_audit.json',
                         'ab_test_runtime/audit/legacy_attribution_audit.json',
                         'app/tests/unit_test_inventory.json','app/static/i18n/ui.en.json','GOALS.md')
                for name in outputs:
                    target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('old fixture')
                local=root/'ab_test_runtime/audit/machine_local.json';local.write_text('original local')
                python=root/'app/env/bin/python';python.parent.mkdir(parents=True)
                python.write_text('#!/bin/sh\nprintf "rebuilt" > "$FIXTURE_ROOT/RESULTS_INDEX.md"\nprintf "generated" > "$FIXTURE_ROOT/ab_test_runtime/audit/goal_evidence_audit.json"\n')
                python.chmod(0o755)
                git('add','.');git('commit','-qm','fixture base');before=git('rev-parse','HEAD')
                local.write_text('edited local')
                untracked=local.with_name('private_machine.json');untracked.write_text('untracked local')
                if staged:git('add',str(untracked.relative_to(root)))
                result=subprocess.run([get_bash_executable(),str(tools/'regen_derived_commit.sh'),'fixture'],cwd=root,
                                      env=test_derived_metadata.fixture_environment({'FIXTURE_ROOT':str(root)}),capture_output=True,text=True,timeout=10)
                self.assertEqual(0,result.returncode,result.stdout+result.stderr)
                if staged:
                    self.assertEqual(before,git('rev-parse','HEAD'))
                    self.assertIn('other changes are staged',result.stderr)
                    self.assertEqual(untracked.relative_to(root).as_posix(),git('diff','--cached','--name-only'))
                else:
                    self.assertNotEqual(before,git('rev-parse','HEAD'))
                    self.assertEqual('rebuilt',git('show','HEAD:RESULTS_INDEX.md'))
                    self.assertEqual('generated',git('show','HEAD:ab_test_runtime/audit/goal_evidence_audit.json'))
                    self.assertEqual('original local',git('show','HEAD:ab_test_runtime/audit/machine_local.json'))
                    self.assertNotIn(str(untracked.relative_to(root)),git('ls-tree','-r','--name-only','HEAD'))
                    self.assertEqual('',git('diff','--cached','--name-only'))
                self.assertEqual('edited local',local.read_text())
                self.assertEqual('untracked local',untracked.read_text())


class HookExcludeAndLoudFailureTests(unittest.TestCase):
    """Pin #2909 and derived-file staging under local .git/info/exclude rules."""

    def _git(self, repo, *args, check=True):
        result = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True,
            env=get_isolated_git_environment(),
        )
        if check:
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result

    def _init_repo(self, root, *, exclude_ab_test_runtime=True):
        self._git(root, "init", "-q", "-b", "main")
        self._git(root, "config", "user.name", "Hook Fixture")
        self._git(root, "config", "user.email", "fixture@example.invalid")
        self._git(root, "config", "core.hooksPath", "no-hooks")
        if exclude_ab_test_runtime:
            exclude = root / ".git" / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text("/ab_test_runtime/\n", encoding="utf-8")

    def _copy_hook_files(self, repo, *rel_paths):
        import shutil
        for rel in rel_paths:
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, target)
            target.chmod(0o755)
        copy_staging_helper(repo)

    def test_post_merge_hook_has_no_xtrace_and_no_redirect(self):
        src = (REPO / ".githooks" / "post-merge").read_text(encoding="utf-8")
        code = re.sub(r"#[^\n]*", "", src)
        self.assertNotRegex(code, r"\bbash\s+-[^\s]*x\b",
                            "post-merge must not run bash -x")
        self.assertNotIn("set -x", code)
        self.assertNotRegex(code, r"[0-9]*>>?",
                            "post-merge must not redirect stdout or stderr")
        self.assertNotIn("/tmp/trace", src)
        self.assertIn("exec ", code)
        self.assertIn("git rev-parse --show-toplevel", code)
        self.assertIn("tools/regen_derived_commit.sh", code)
        self.assertIn("post-merge", code)

    @contextmanager
    def _divergent_merge_repo(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._init_repo(repo, exclude_ab_test_runtime=True)
            self._copy_hook_files(
                repo,
                ".githooks/post-merge",
                ".githooks/post-rewrite",
                "tools/regen_derived_commit.sh",
            )
            (repo / ".gitattributes").write_text(
                "ab_test_runtime/audit/goal_evidence_audit.json merge=ours\n"
                "app/tests/unit_test_inventory.json merge=ours\n",
                encoding="utf-8",
            )
            regen = repo / "tools" / "regen_derived.sh"
            regen.write_text(
                '#!/bin/bash\n'
                'if [ "${1:-}" = "--paths" ]; then\n'
                '  printf "%s\\n" RESULTS_INDEX.md ab_test_runtime/audit/goal_evidence_audit.json app/tests/unit_test_inventory.json\n'
                '  exit 0\n'
                'fi\n'
                'printf "rebuilt audit\\n" > ab_test_runtime/audit/goal_evidence_audit.json\n'
                'printf "rebuilt inventory\\n" > app/tests/unit_test_inventory.json\n',
                encoding="utf-8",
            )
            regen.chmod(0o755)
            (repo / "ab_test_runtime" / "audit").mkdir(parents=True)
            (repo / "app" / "tests").mkdir(parents=True)
            (repo / "RESULTS_INDEX.md").write_text("unchanged index\n", encoding="utf-8")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("base audit\n", encoding="utf-8")
            (repo / "app" / "tests" / "unit_test_inventory.json").write_text("base inventory\n", encoding="utf-8")
            (repo / "note.txt").write_text("base\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--",
                      ".gitattributes", ".githooks/post-merge", ".githooks/post-rewrite",
                      "tools/regen_derived_commit.sh", "tools/regen_derived.sh", STAGING_HELPER,
                      "RESULTS_INDEX.md",
                      "ab_test_runtime/audit/goal_evidence_audit.json",
                      "app/tests/unit_test_inventory.json", "note.txt")
            self._git(repo, "commit", "-qm", "base")

            self._git(repo, "checkout", "-qb", "side")
            (repo / "side.txt").write_text("side\n", encoding="utf-8")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("side audit\n", encoding="utf-8")
            (repo / "app" / "tests" / "unit_test_inventory.json").write_text("side inventory\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--", "side.txt",
                      "ab_test_runtime/audit/goal_evidence_audit.json",
                      "app/tests/unit_test_inventory.json")
            self._git(repo, "commit", "-qm", "side change")

            self._git(repo, "checkout", "-q", "main")
            (repo / "main.txt").write_text("main\n", encoding="utf-8")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("main audit\n", encoding="utf-8")
            (repo / "app" / "tests" / "unit_test_inventory.json").write_text("main inventory\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--", "main.txt",
                      "ab_test_runtime/audit/goal_evidence_audit.json",
                      "app/tests/unit_test_inventory.json")
            self._git(repo, "commit", "-qm", "main change")

            # Unrelated ignored file must stay untracked even with git add -f on derived paths.
            private = repo / "ab_test_runtime" / "audit" / "private_ignored.json"
            private.write_text("private local\n", encoding="utf-8")

            self._git(repo, "config", "core.hooksPath", ".githooks")
            self._git(repo, "config", "merge.ours.driver", "true")

            yield repo, private

    def test_detached_merge_warns_without_rebuilding_or_committing(self):
        with self._divergent_merge_repo() as (repo, _):
            self._git(repo, "checkout", "-q", "--detach")
            merge = self._git(repo, "merge", "--no-edit", "side")
            self.assertIn("detached HEAD", merge.stderr)
            self.assertIn("./ready.sh", merge.stderr)
            self.assertEqual(self._git(repo, "rev-parse", "main", "side").stdout.splitlines(),
                             self._git(repo, "log", "-1", "--format=%P").stdout.split())
            self.assertEqual("main inventory",
                             self._git(repo, "show", "HEAD:app/tests/unit_test_inventory.json").stdout.strip())
            self.assertEqual("", self._git(repo, "status", "--porcelain").stdout)

    def test_detached_rebase_warns_but_amend_stays_silent(self):
        with self._divergent_merge_repo() as (repo, _):
            self._git(repo, "checkout", "-q", "--detach")
            amend = self._git(repo, "commit", "-q", "--amend", "-m", "amended change")
            self.assertEqual("", amend.stderr)
            rebase = self._git(repo, "rebase", "side")
            self.assertIn("post-rewrite: detached HEAD", rebase.stderr)
            self.assertIn("./ready.sh", rebase.stderr)
            self.assertEqual("amended change", self._git(repo, "log", "-1", "--format=%s").stdout.strip())
            self.assertEqual("side inventory",
                             self._git(repo, "show", "HEAD:app/tests/unit_test_inventory.json").stdout.strip())
            self.assertEqual("", self._git(repo, "status", "--porcelain").stdout)

    def test_post_merge_commits_excluded_derived_path_after_real_merge(self):
        with self._divergent_merge_repo() as (repo, private):
            merge = self._git(repo, "merge", "--no-edit", "side")
            self.assertNotIn("detached HEAD", merge.stderr)
            self.assertIn("rebuilt derived files into a follow-up commit", merge.stdout + merge.stderr)
            self.assertEqual("Rebuild derived files after post-merge",
                             self._git(repo, "log", "-1", "--format=%s").stdout.strip())
            self.assertEqual("rebuilt audit",
                             self._git(repo, "show", "HEAD:ab_test_runtime/audit/goal_evidence_audit.json").stdout.strip())
            self.assertEqual("rebuilt inventory",
                             self._git(repo, "show", "HEAD:app/tests/unit_test_inventory.json").stdout.strip())
            committed = set(self._git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").stdout.splitlines())
            self.assertEqual(
                {"ab_test_runtime/audit/goal_evidence_audit.json", "app/tests/unit_test_inventory.json"},
                committed,
            )
            self.assertEqual("", self._git(repo, "status", "--porcelain").stdout.strip())
            self.assertNotIn("ab_test_runtime/audit/private_ignored.json",
                             self._git(repo, "ls-tree", "-r", "--name-only", "HEAD").stdout.splitlines())
            self.assertEqual("private local\n", private.read_text(encoding="utf-8"))

    def test_post_merge_commits_newly_created_excluded_derived_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._init_repo(repo, exclude_ab_test_runtime=True)
            self._copy_hook_files(repo, "tools/regen_derived_commit.sh")
            regen = repo / "tools" / "regen_derived.sh"
            regen.write_text(
                '#!/bin/bash\n'
                'if [ "${1:-}" = "--paths" ]; then\n'
                '  printf "%s\\n" RESULTS_INDEX.md ab_test_runtime/audit/goal_evidence_audit.json\n'
                '  exit 0\n'
                'fi\n'
                'mkdir -p ab_test_runtime/audit\n'
                'printf "brand new audit\\n" > ab_test_runtime/audit/goal_evidence_audit.json\n',
                encoding="utf-8",
            )
            regen.chmod(0o755)
            (repo / "RESULTS_INDEX.md").write_text("unchanged\n", encoding="utf-8")
            self._git(repo, "add", "RESULTS_INDEX.md", "tools/regen_derived_commit.sh", "tools/regen_derived.sh",
                      STAGING_HELPER)
            self._git(repo, "commit", "-qm", "base")
            before = self._git(repo, "rev-parse", "HEAD").stdout.strip()
            private = repo / "ab_test_runtime" / "audit" / "private_ignored.json"
            private.parent.mkdir(parents=True, exist_ok=True)
            private.write_text("private\n", encoding="utf-8")

            env = get_isolated_git_environment()
            env.pop("ALEXANDRIA_REGEN_HOOK", None)
            result = subprocess.run(
                [get_bash_executable(), str(repo / "tools" / "regen_derived_commit.sh"), "post-merge"],
                cwd=repo, env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertNotEqual(before, self._git(repo, "rev-parse", "HEAD").stdout.strip())
            self.assertEqual("brand new audit",
                             self._git(repo, "show", "HEAD:ab_test_runtime/audit/goal_evidence_audit.json").stdout.strip())
            self.assertEqual(
                ["ab_test_runtime/audit/goal_evidence_audit.json"],
                self._git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").stdout.splitlines(),
            )
            self.assertNotIn("ab_test_runtime/audit/private_ignored.json",
                             self._git(repo, "ls-tree", "-r", "--name-only", "HEAD").stdout.splitlines())

    def _logged_git_fixture(self, root):
        """A repo whose `git` is a wrapper that logs every call it runs.

        Returns the repo, the wrapper's directory and the fake interpreter.
        """
        repo = root / "repo"
        repo.mkdir()
        self._init_repo(repo, exclude_ab_test_runtime=True)
        self._copy_hook_files(repo, "tools/regen_derived_commit.sh", ".githooks/pre-commit")
        (repo / "ab_test_runtime" / "audit").mkdir(parents=True)
        (repo / "app" / "tests").mkdir(parents=True)
        (repo / "RESULTS_INDEX.md").write_text("base index\n", encoding="utf-8")
        (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("base audit\n", encoding="utf-8")
        (repo / "app" / "tests" / "unit_test_inventory.json").write_text("base inv\n", encoding="utf-8")
        (repo / "app" / "tests" / "test_probe.py").write_text("import unittest\n", encoding="utf-8")
        fake_py = root / "fake-python"
        fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_py.chmod(0o755)
        regen = repo / "tools" / "regen_derived.sh"
        regen.write_text(
            '#!/bin/bash\n'
            'case "${1:-}" in\n'
            '  --paths)\n'
            '    printf "%s\\n" RESULTS_INDEX.md ab_test_runtime/audit/goal_evidence_audit.json app/tests/unit_test_inventory.json\n'
            '    exit 0 ;;\n'
            '  --python)\n'
            '    printf "%s\\n" "$AA2_TEST_FAKE_PY"\n'
            '    exit 0 ;;\n'
            'esac\n'
            'if [ -n "${AA2_TEST_CHANGE_PATH:-}" ]; then\n'
            '  printf "changed\\n" > "$AA2_TEST_CHANGE_PATH"\n'
            'fi\n',
            encoding="utf-8",
        )
        regen.chmod(0o755)
        self._git(repo, "add", "-f", "--",
                  "RESULTS_INDEX.md", "ab_test_runtime/audit/goal_evidence_audit.json",
                  "app/tests/unit_test_inventory.json", "app/tests/test_probe.py",
                  "tools/regen_derived_commit.sh", "tools/regen_derived.sh", ".githooks/pre-commit",
                  STAGING_HELPER)
        self._git(repo, "commit", "-qm", "base")

        fake_bin = root / "fake-bin"
        fake_bin.mkdir()
        wrapper = fake_bin / "git"
        wrapper.write_text(
            '#!/bin/bash\n'
            'printf "%s\\n" "$*" >> "$HOOK_TEST_COMMANDS"\n'
            'exec "$HOOK_TEST_GIT" "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        return repo, fake_bin, fake_py

    def _logged_git_environment(self, fake_py, commands, change_path):
        import shutil
        env = get_isolated_git_environment({
            "HOOK_TEST_GIT": shutil.which("git"),
            "HOOK_TEST_COMMANDS": str(commands),
            "AA2_TEST_FAKE_PY": posix_path(fake_py),
            "AA2_TEST_CHANGE_PATH": change_path,
        })
        env.pop("ALEXANDRIA_REGEN_HOOK", None)
        return env

    def test_unchanged_derived_paths_are_not_passed_to_git_add(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, fake_bin, fake_py = self._logged_git_fixture(root)

            # Case 1: post-merge helper changes only unit_test_inventory.json.
            commands = root / "commands-merge.log"
            env = self._logged_git_environment(fake_py, commands, "app/tests/unit_test_inventory.json")
            result = run_with_fake_git(
                fake_bin,
                "bash %s post-merge" % bash_path(repo / "tools" / "regen_derived_commit.sh"),
                repo, env,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            add_calls = [line for line in commands.read_text(encoding="utf-8").splitlines() if " add " in line]
            self.assertEqual(1, len(add_calls), add_calls)
            self.assertIn("app/tests/unit_test_inventory.json", add_calls[0])
            self.assertNotIn("RESULTS_INDEX.md", add_calls[0])
            self.assertNotIn("ab_test_runtime/audit/goal_evidence_audit.json", add_calls[0])
            self.assertEqual("changed", self._git(repo, "show", "HEAD:app/tests/unit_test_inventory.json").stdout.strip())

            # Case 2: already-staged derived file with no working-tree edits does not invoke git add.
            (repo / "RESULTS_INDEX.md").write_text("prestaged index\n", encoding="utf-8")
            self._git(repo, "add", "RESULTS_INDEX.md")
            commands_staged = root / "commands-prestaged.log"
            env_staged = dict(env, HOOK_TEST_COMMANDS=str(commands_staged), AA2_TEST_CHANGE_PATH="")
            result = run_with_fake_git(
                fake_bin,
                "bash %s post-merge" % bash_path(repo / "tools" / "regen_derived_commit.sh"),
                repo, env_staged,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            add_calls_staged = [line for line in commands_staged.read_text(encoding="utf-8").splitlines() if " add " in line]
            self.assertEqual([], add_calls_staged, add_calls_staged)
            self.assertEqual("prestaged index", self._git(repo, "show", "HEAD:RESULTS_INDEX.md").stdout.strip())

            # A watched input triggers pre-commit, but nothing needs staging.
            self._git(repo, "config", "core.hooksPath", ".githooks")
            (repo / "app/tests/test_probe.py").write_text("# changed\n", encoding="utf-8")
            self._git(repo, "add", "app/tests/test_probe.py")
            result = subprocess.run(["git", "commit", "-qm", "unchanged outputs"], cwd=repo,
                                    env=env_staged, capture_output=True, text=True)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertNotIn("rebuilt and staged derived files", result.stdout + result.stderr)

    def test_pre_commit_stages_excluded_derived_path(self):
        """Only the changed derived file is staged, with -f past the exclude."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, fake_bin, fake_py = self._logged_git_fixture(root)
            # pre-commit changes only the excluded audit file; unchanged paths are not staged.
            (repo / "app" / "tests" / "test_probe.py").write_text("import unittest\n# edit\n", encoding="utf-8")
            self._git(repo, "add", "app/tests/test_probe.py")
            commands_pre = root / "commands-precommit.log"
            env_pre = self._logged_git_environment(
                fake_py, commands_pre, "ab_test_runtime/audit/goal_evidence_audit.json")
            result = run_with_fake_git(
                fake_bin,
                "bash %s" % bash_path(repo / ".githooks" / "pre-commit"),
                repo, env_pre,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            add_calls_pre = [line for line in commands_pre.read_text(encoding="utf-8").splitlines() if " add " in line]
            self.assertEqual(1, len(add_calls_pre), add_calls_pre)
            self.assertIn("ab_test_runtime/audit/goal_evidence_audit.json", add_calls_pre[0])
            self.assertNotIn("RESULTS_INDEX.md", add_calls_pre[0])
            self.assertNotIn("app/tests/unit_test_inventory.json", add_calls_pre[0])
            self.assertEqual("changed", self._git(repo, "show", ":ab_test_runtime/audit/goal_evidence_audit.json").stdout.strip())

    def test_post_merge_staging_failure_prints_to_stderr_not_trace_file(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self._init_repo(repo, exclude_ab_test_runtime=False)
            self._copy_hook_files(repo, ".githooks/post-merge", "tools/regen_derived_commit.sh")
            # The trace file #2909 found was a literal /tmp path. Send every
            # /tmp path in the copied scripts, and TMPDIR, to a sandbox this
            # test owns, so it never reads the machine-wide /tmp/trace2 that
            # other checkouts may be writing.
            sandbox = root / "tmp-sandbox"
            sandbox.mkdir()
            for rel in (".githooks/post-merge", "tools/regen_derived_commit.sh", STAGING_HELPER):
                copied = repo / rel
                copied.write_text(copied.read_text(encoding="utf-8").replace(
                    "/tmp/", posix_path(sandbox) + "/"), encoding="utf-8")
            regen = repo / "tools" / "regen_derived.sh"
            regen.write_text(
                '#!/bin/bash\n'
                'if [ "${1:-}" = "--paths" ]; then echo RESULTS_INDEX.md; exit 0; fi\n'
                'printf "updated\\n" > RESULTS_INDEX.md\n',
                encoding="utf-8",
            )
            regen.chmod(0o755)
            (repo / "RESULTS_INDEX.md").write_text("old\n", encoding="utf-8")
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-qm", "base")

            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            wrapper = fake_bin / "git"
            wrapper.write_text(
                '#!/bin/bash\n'
                'if [ "${3:-}" = "$HOOK_TEST_FAIL_CMD" ]; then\n'
                '  echo "fixture $HOOK_TEST_FAIL_CMD failure" >&2\n'
                '  exit 57\n'
                'fi\n'
                'exec "$HOOK_TEST_GIT" "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(0o755)

            for fail_cmd, expected_msg in (
                ("add", "could not stage derived files"),
                ("write-tree", "could not write derived tree"),
                ("commit-tree", "could not commit derived files"),
                ("update-ref", "could not update HEAD"),
            ):
                with self.subTest(fail_cmd=fail_cmd):
                    self._git(repo, "reset", "-q", "--hard", "HEAD")
                    env = get_isolated_git_environment({
                        "HOOK_TEST_GIT": shutil.which("git"),
                        "HOOK_TEST_FAIL_CMD": fail_cmd,
                        "TMPDIR": posix_path(sandbox),
                    })
                    env.pop("ALEXANDRIA_REGEN_HOOK", None)
                    result = run_with_fake_git(
                        fake_bin,
                        "bash %s" % bash_path(repo / ".githooks" / "post-merge"),
                        repo, env,
                    )
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertIn(expected_msg, result.stderr)
                    self.assertIn(f"fixture {fail_cmd} failure", result.stderr)
                    self.assertNotIn("ready.sh", result.stderr, "the cause is git, not a stale tree")
                    self.assertFalse(
                        any(line.startswith("+ ") for line in result.stderr.splitlines()),
                        f"unexpected bash -x trace in stderr: {result.stderr!r}",
                    )
                    self.assertEqual([], sorted(p.name for p in sandbox.iterdir()),
                                     "post-merge wrote a file under /tmp or TMPDIR")

    def test_pre_commit_staging_failure_fails_loudly_to_stderr(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self._init_repo(repo, exclude_ab_test_runtime=False)
            self._copy_hook_files(repo, ".githooks/pre-commit")
            (repo / "app" / "tests").mkdir(parents=True)
            (repo / "app" / "tests" / "unit_test_inventory.json").write_text("old\n", encoding="utf-8")
            (repo / "app" / "tests" / "test_probe.py").write_text("import unittest\n", encoding="utf-8")
            fake_py = root / "fake-python"
            fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_py.chmod(0o755)
            (repo / "tools").mkdir(exist_ok=True)
            regen = repo / "tools" / "regen_derived.sh"
            regen.write_text(
                '#!/bin/bash\n'
                'case "${1:-}" in\n'
                '  --paths) echo app/tests/unit_test_inventory.json; exit 0 ;;\n'
                '  --python) printf "%s\\n" "$AA2_TEST_FAKE_PY"; exit 0 ;;\n'
                'esac\n'
                'printf "rebuilt\\n" > app/tests/unit_test_inventory.json\n',
                encoding="utf-8",
            )
            regen.chmod(0o755)
            self._git(repo, "add", ".")
            self._git(repo, "commit", "-qm", "base")
            (repo / "app" / "tests" / "test_probe.py").write_text("import unittest\n# change\n", encoding="utf-8")
            self._git(repo, "add", "app/tests/test_probe.py")

            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            wrapper = fake_bin / "git"
            wrapper.write_text(
                '#!/bin/bash\n'
                'if [ "${3:-}" = "add" ] || [ "${1:-}" = "add" ]; then\n'
                '  echo "fixture pre-commit add failure" >&2\n'
                '  exit 57\n'
                'fi\n'
                'exec "$HOOK_TEST_GIT" "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
            env = get_isolated_git_environment({
                "HOOK_TEST_GIT": shutil.which("git"),
                "AA2_TEST_FAKE_PY": posix_path(fake_py),
            })
            result = run_with_fake_git(
                fake_bin,
                "bash %s" % bash_path(repo / ".githooks" / "pre-commit"),
                repo, env,
            )
            self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn("could not stage derived files", result.stderr)
            self.assertIn("fixture pre-commit add failure", result.stderr)
            self.assertNotIn("rebuilt and staged derived files", result.stdout)
            self.assertNotIn("ready.sh", result.stderr, "the cause is git add, not a stale tree")

    def test_resolve_generated_stages_excluded_derived_paths_and_fails_loudly(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            self._init_repo(repo, exclude_ab_test_runtime=True)
            self._copy_hook_files(repo, "resolve_generated.sh")
            (repo / "tools").mkdir(exist_ok=True)
            fake_py = root / "fake-python"
            fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_py.chmod(0o755)
            regen = repo / "tools" / "regen_derived.sh"
            regen.write_text(
                '#!/bin/bash\n'
                'if [ "${1:-}" = "--paths" ]; then\n'
                '  printf "%s\\n" RESULTS_INDEX.md ab_test_runtime/audit/goal_evidence_audit.json\n'
                '  exit 0\n'
                'fi\n'
                'if [ "${1:-}" = "--metadata" ]; then\n'
                '  printf "%s\\n" "$AA2_TEST_FAKE_PY" RESULTS_INDEX.md ab_test_runtime/audit/goal_evidence_audit.json\n'
                '  exit 0\n'
                'fi\n'
                'printf "resolved audit\\n" > ab_test_runtime/audit/goal_evidence_audit.json\n',
                encoding="utf-8",
            )
            regen.chmod(0o755)
            (repo / "ab_test_runtime" / "audit").mkdir(parents=True)
            (repo / "RESULTS_INDEX.md").write_text("base index\n", encoding="utf-8")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("base audit\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--", "resolve_generated.sh", "tools/regen_derived.sh", STAGING_HELPER,
                      "RESULTS_INDEX.md", "ab_test_runtime/audit/goal_evidence_audit.json")
            self._git(repo, "commit", "-qm", "base")

            self._git(repo, "checkout", "-qb", "side")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("side audit\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--", "ab_test_runtime/audit/goal_evidence_audit.json")
            self._git(repo, "commit", "-qm", "side")

            self._git(repo, "checkout", "-q", "main")
            (repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json").write_text("main audit\n", encoding="utf-8")
            self._git(repo, "add", "-f", "--", "ab_test_runtime/audit/goal_evidence_audit.json")
            self._git(repo, "commit", "-qm", "main")

            merge = self._git(repo, "merge", "side", check=False)
            self.assertNotEqual(0, merge.returncode)

            # First verify loud failure when git add fails.
            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            wrapper = fake_bin / "git"
            wrapper.write_text(
                '#!/bin/bash\n'
                'if [ "${3:-}" = "add" ]; then\n'
                '  echo "fixture resolve add failure" >&2\n'
                '  exit 57\n'
                'fi\n'
                'exec "$HOOK_TEST_GIT" "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
            env = get_isolated_git_environment({
                "HOOK_TEST_GIT": shutil.which("git"),
                "AA2_TEST_FAKE_PY": posix_path(fake_py),
            })
            failed = run_with_fake_git(
                fake_bin,
                "bash %s" % bash_path(repo / "resolve_generated.sh"),
                repo, env,
            )
            self.assertNotEqual(0, failed.returncode)
            self.assertIn("could not stage", failed.stderr)
            self.assertIn("fixture resolve add failure", failed.stderr)

            # Now run with real git: excluded conflicted derived file is staged cleanly.
            result = subprocess.run(
                [get_bash_executable(), str(repo / "resolve_generated.sh")],
                cwd=repo, env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual("", self._git(repo, "diff", "--name-only", "--diff-filter=U").stdout.strip())
            self.assertEqual("resolved audit",
                             self._git(repo, "show", ":ab_test_runtime/audit/goal_evidence_audit.json").stdout.strip())

    def test_ready_suggests_force_add_for_excluded_unstaged_derived_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ReadyStagingGateTests()._fixture(repo)
            audit = repo / "ab_test_runtime" / "audit" / "goal_evidence_audit.json"
            audit.write_text('{"old": true}\n', encoding="utf-8")
            self._git(repo, "add", "ab_test_runtime/audit/goal_evidence_audit.json")
            self._git(repo, "commit", "-qm", "track audit")
            (repo / ".git" / "info" / "exclude").write_text("/ab_test_runtime/\n", encoding="utf-8")

            audit.write_text('{"new": true}\n', encoding="utf-8")
            excluded = subprocess.run(
                [get_bash_executable(), str(repo / "ready.sh")],
                cwd=repo, capture_output=True, text=True,
                env=get_isolated_git_environment(), timeout=20,
            )
            self.assertEqual(2, excluded.returncode, excluded.stdout + excluded.stderr)
            self.assertIn("git add -f -- ab_test_runtime/audit/goal_evidence_audit.json", excluded.stdout)

            self._git(repo, "checkout", "--", "ab_test_runtime/audit/goal_evidence_audit.json")
            (repo / "app" / "tests" / "unit_test_inventory.json").write_text('{"changed": []}\n', encoding="utf-8")
            plain = subprocess.run(
                [get_bash_executable(), str(repo / "ready.sh")],
                cwd=repo, capture_output=True, text=True,
                env=get_isolated_git_environment(), timeout=20,
            )
            self.assertEqual(2, plain.returncode, plain.stdout + plain.stderr)
            self.assertIn("git add -- app/tests/unit_test_inventory.json", plain.stdout)
            self.assertNotIn("git add -f", plain.stdout)


def get_shell_commands(source):
    """Drop whole-line comments and echo lines, which only print advice.

    `#` inside `${#x}` and `${x##*/}` stays, because only lines that start
    with `#` are removed.
    """
    return "\n".join(line for line in source.splitlines()
                     if not line.lstrip().startswith(("#", "echo ")))


class SharedStagingHelperTest(unittest.TestCase):
    """Rule 15: one copy of the status flags and the forced add.

    Round 1 left the same status-parse-and-`git add -f` loop in three scripts,
    and two of them could lose `--ignored=traditional` without any test
    failing (score-1 review, M1 and L1). Now tools/stage_derived.sh is the only
    place that runs either command, and every caller must go through it.
    """

    CALLERS = ("tools/regen_derived_commit.sh", ".githooks/pre-commit",
               "resolve_generated.sh", "ready.sh")
    OWN_GIT_STATUS_OR_ADD = re.compile(
        r"(?:^|[;&|(!]|\$\(|\bthen\b|\bdo\b|\bwith_commit_index\b)\s*"
        r"git\s+(?:-C\s+\S+\s+)?(?:add|status)\b", re.MULTILINE)

    def test_every_caller_uses_one_derived_path_reader(self):
        for caller in self.CALLERS:
            with self.subTest(caller=caller):
                code = get_shell_commands((REPO / caller).read_text(encoding="utf-8"))
                self.assertNotRegex(code, r"\w+//\[\[:space:\]\]")
                self.assertNotRegex(code, r"\w*path%\$'\\r'")
                self.assertRegex(code, r"\bread_derived_paths\b")

    def test_every_staging_caller_goes_through_the_shared_helper(self):
        for caller in self.CALLERS:
            with self.subTest(caller=caller):
                code = get_shell_commands((REPO / caller).read_text(encoding="utf-8"))
                self.assertIn("tools/stage_derived.sh", code,
                              f"{caller} must stage or list derived files through the helper")
                self.assertIsNone(self.OWN_GIT_STATUS_OR_ADD.search(code),
                                  f"{caller} runs its own git status or git add")
                self.assertNotIn("--ignored", code,
                                 f"{caller} keeps its own copy of the status flags")

    def test_the_pattern_sees_the_forms_the_callers_used(self):
        """The check above is only as good as this pattern."""
        for line in ('changes=$(git -C "$REPO" status --porcelain=v1 -- "$@")',
                     '    git -C "$ROOT" add -f -- "${to_stage[@]}"',
                     '    git add -- $("$ROOT/tools/regen_derived.sh" --paths)',
                     '  if ! git -C "$ROOT" add -f -- x; then'):
            with self.subTest(line=line):
                self.assertIsNotNone(self.OWN_GIT_STATUS_OR_ADD.search(get_shell_commands(line)))
        for line in ('          add_command="git add -f --"',
                     '    echo "   git add ${add_flag}-- x"',
                     '    echo "   $python x.py && git add RESULTS_INDEX.md"',
                     '# git -C "$REPO" add -f -- "${paths[@]}"'):
            with self.subTest(line=line):
                self.assertIsNone(self.OWN_GIT_STATUS_OR_ADD.search(get_shell_commands(line)))

    def test_list_reports_a_new_derived_file_under_an_excluded_directory(self):
        """`--ignored=matching` folds it to `!! ab_test_runtime/`, which matches nothing."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for args in (("init", "-q"), ("config", "user.name", "Fixture"),
                         ("config", "user.email", "fixture@example.invalid")):
                subprocess.run(["git", "-C", str(repo), *args], check=True,
                               capture_output=True, env=get_isolated_git_environment())
            (repo / ".git" / "info" / "exclude").write_text("/ab_test_runtime/\n", encoding="utf-8")
            helper = copy_staging_helper(repo)
            audit = repo / "ab_test_runtime" / "audit"
            audit.mkdir(parents=True)
            (audit / "goal_evidence_audit.json").write_text("new\n", encoding="utf-8")
            (audit / "machine_local.json").write_text("local\n", encoding="utf-8")
            result = subprocess.run(
                [get_bash_executable(), str(helper), "--list", "fixture",
                 "RESULTS_INDEX.md", "ab_test_runtime/audit/goal_evidence_audit.json"],
                cwd=repo, capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(["ab_test_runtime/audit/goal_evidence_audit.json"], result.stdout.splitlines())
            staged = subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--name-only"],
                                    capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual("", staged.stdout.strip(), "--list staged something")

    def test_a_derived_file_replaced_by_a_directory_stages_nothing(self):
        """Status shows ` D <path>` while <path> is now a directory.

        Without the directory guard, or with a prefix match on the path, the
        forced add would stage ignored files from inside that directory.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args):
                return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                      text=True, env=get_isolated_git_environment())

            for args in (("init", "-q"), ("config", "user.name", "Fixture"),
                         ("config", "user.email", "fixture@example.invalid")):
                git(*args).check_returncode()
            derived = repo / "app" / "tests" / "unit_test_inventory.json"
            derived.parent.mkdir(parents=True)
            derived.write_text("{}\n", encoding="utf-8")
            git("add", ".").check_returncode()
            git("commit", "-qm", "base").check_returncode()
            helper = copy_staging_helper(repo)
            derived.unlink()
            derived.mkdir()
            (derived / "creds.txt").write_text("secret\n", encoding="utf-8")
            (repo / ".gitignore").write_text("creds.txt\n", encoding="utf-8")
            result = subprocess.run(
                [get_bash_executable(), str(helper), "fixture", "app/tests/unit_test_inventory.json"],
                cwd=repo, capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("", result.stdout.strip())
            self.assertEqual("", git("diff", "--cached", "--name-only").stdout.strip())

    def test_list_reports_a_renamed_derived_file_edited_again(self):
        """With rename detection, status prints `RM old -> new`, which matches no path.

        A dated derived name such as LEGACY_ATTRIBUTION_AUDIT_<date>.md can
        move this way: the rename is staged, then regeneration edits the new
        file again, and that edit must still be listed.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args):
                result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                        text=True, env=get_isolated_git_environment())
                self.assertEqual(0, result.returncode, result.stderr)
                return result.stdout

            git("init", "-q")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            body = "".join(f"line {number}\n" for number in range(40))
            (repo / "AUDIT_old.md").write_text(body, encoding="utf-8")
            git("add", "AUDIT_old.md")
            git("commit", "-qm", "base")
            git("mv", "AUDIT_old.md", "AUDIT_new.md")
            (repo / "AUDIT_new.md").write_text(body + "regenerated\n", encoding="utf-8")
            self.assertIn("RM AUDIT_old.md -> AUDIT_new.md",
                          git("status", "--porcelain=v1"), "the fixture no longer makes a rename")
            helper = copy_staging_helper(repo)
            result = subprocess.run(
                [get_bash_executable(), str(helper), "--list", "fixture", "AUDIT_old.md", "AUDIT_new.md"],
                cwd=repo, capture_output=True, text=True, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(["AUDIT_new.md"], result.stdout.splitlines())


class GoalAuditHookTests(unittest.TestCase):
    """Use the real source fingerprint and a synthetic goal in a disposable repo."""

    AUDIT = "ab_test_runtime/audit/goal_evidence_audit.json"
    PROBE = "app/experiments/probe.py"

    def git(self, *args):
        result = subprocess.run(["git", *args], cwd=self.repo, env=self.env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result.stdout.strip()

    def setUp(self):
        import shutil
        import sys
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = root = Path(tmp.name)
        interpreter = root / "fixture-python"
        interpreter.write_text(
            '#!/bin/sh\ncase "$1" in\n'
            '  -|*/goal_evidence_audit.py|*/check_goal_audit_base.py) exec %s -I -B "$@" ;;\n'
            'esac\n' % bash_path(sys.executable), encoding="utf-8")
        interpreter.chmod(0o755)
        self.env = get_isolated_git_environment({"AA2_PYTHON": posix_path(interpreter)})
        self.env.pop("ALEXANDRIA_REGEN_HOOK", None)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Hook Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "core.hooksPath", "no-hooks")
        self.git("config", "core.autocrlf", "false")
        for rel in (".githooks/pre-commit", ".githooks/post-merge", "gpu_job.sh",
                    "tools/audit/check_goal_audit_base.py",
                    "tools/regen_derived.sh", "tools/regen_derived_commit.sh", STAGING_HELPER,
                    "app/experiments/__init__.py", "app/experiments/manifest.py",
                    "app/experiments/provenance.py", "app/experiments/goal_evidence_audit.py"):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, target)
            if target.suffix != ".py":
                target.chmod(0o755)
        (root / self.PROBE).write_text("VALUE = 1\n", encoding="utf-8")
        (root / "GOALS.md").write_text("### 1.1 First\n`fixture.json`\n", encoding="utf-8")
        audit = root / "ab_test_runtime/audit/artifact_structural_audit.json"
        audit.parent.mkdir(parents=True)
        audit.write_text('{"artifacts":[{"artifact":"fixture.json","classification":"exploratory"}]}',
                         encoding="utf-8")
        self.git("add", "-f", ".")
        self.git("commit", "-qm", "inputs")
        self.regenerate()
        self.git("add", "-f", self.AUDIT)
        self.git("commit", "-qm", "initial audit")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("config", "core.hooksPath", ".githooks")

    def regenerate(self):
        result = subprocess.run([get_bash_executable(), "tools/regen_derived.sh"],
                                cwd=self.repo, env=self.env, text=True, capture_output=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_experiment_commit_updates_fingerprint_once(self):
        import json
        from experiments.manifest import _source_fingerprint

        for value, paths in ((2, [self.PROBE]), (3, [self.PROBE, "app/tests/test_fixture.py"])):
            with self.subTest(paths=paths):
                (self.repo / self.PROBE).write_text(f"VALUE = {value}\n", encoding="utf-8")
                if len(paths) == 2:
                    (self.repo / "app/tests").mkdir()
                    (self.repo / paths[1]).write_text("# fixture\n", encoding="utf-8")
                self.git("add", *paths)
                # Each edit is the first commit after the published parent.
                self.git("update-ref", "refs/remotes/origin/main", "HEAD")
                self.git("commit", "-qm", "edit experiment")
                recorded = json.loads(self.git("show", "HEAD:" + self.AUDIT))["provenance"]["git"]
                self.assertEqual(_source_fingerprint(self.repo / "app/experiments"),
                                 recorded["harness_sha256"])
                self.assertTrue(recorded["dirty"])
                self.assertEqual(self.git("rev-parse", "HEAD^"), recorded["commit"])
                self.regenerate()
                self.assertEqual("", self.git("status", "--porcelain"))

    def test_non_python_experiment_commit_ignores_untracked_notes(self):
        notes = self.repo / "app/experiments/notes.txt"
        notes.write_text("saved\n", encoding="utf-8")
        self.git("add", "app/experiments/notes.txt")
        (notes.parent / "local.txt").write_text("local\n", encoding="utf-8")
        self.git("commit", "-qm", "save notes")
        self.assertEqual("saved", self.git("show", "HEAD:app/experiments/notes.txt"))
        self.assertEqual("?? app/experiments/local.txt", self.git("status", "--porcelain"))
        self.assertEqual("", self.git("diff", "HEAD^", "HEAD", "--", self.AUDIT))

    def test_experiment_commit_refuses_a_different_worktree_fingerprint(self):
        probe = self.repo / self.PROBE
        probe.write_text("VALUE = 2\n", encoding="utf-8")
        self.git("add", self.PROBE)
        before = self.git("write-tree")
        head = self.git("rev-parse", "HEAD")
        probe.write_text("VALUE = 3\n", encoding="utf-8")
        result = subprocess.run(["git", "commit", "-qm", "partial"], cwd=self.repo,
                                env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("app/experiments", result.stderr)
        self.assertEqual(before, self.git("write-tree"))
        self.assertEqual(head, self.git("rev-parse", "HEAD"))
        self.git("commit", "-qam", "all")
        self.regenerate()
        self.assertEqual("", self.git("status", "--porcelain"))

    def test_post_merge_does_not_commit_an_untracked_experiment(self):
        self.git("checkout", "-qb", "side")
        self.git("commit", "--allow-empty", "-qm", "side")
        self.git("checkout", "-q", "main")
        extra = self.repo / "app/experiments/extra.py"
        extra.write_text("VALUE = 4\n", encoding="utf-8")
        original = self.git("show", "HEAD:" + self.AUDIT)
        self.git("merge", "--no-ff", "--no-edit", "side")
        self.assertEqual(original, self.git("show", "HEAD:" + self.AUDIT))
        self.assertEqual("?? app/experiments/extra.py", self.git("status", "--porcelain"))

    def test_merge_keeps_verified_origin_but_repairs_stale_rows(self):
        import json

        original = self.git("rev-parse", "HEAD:" + self.AUDIT)
        self.git("checkout", "-qb", "unrelated")
        self.git("commit", "--allow-empty", "-qm", "unrelated")
        self.git("checkout", "-q", "main")
        self.git("merge", "--no-ff", "--no-edit", "unrelated")
        self.assertEqual(original, self.git("rev-parse", "HEAD:" + self.AUDIT))
        self.assertEqual(2, len(self.git("show", "-s", "--format=%P").split()))

        # The recorded parent survives as a strict ancestor of origin/main.
        self.git("checkout", "-qb", "published")
        self.git("commit", "--allow-empty", "-qm", "main advanced")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "main")
        (self.repo / "GOALS.md").write_text("### 1.1 Second\n`fixture.json`\n", encoding="utf-8")
        self.regenerate()
        self.git("add", "GOALS.md", self.AUDIT)
        self.git("commit", "--no-verify", "-qm", "edited goal and audit")
        original = self.git("show", "HEAD:" + self.AUDIT)
        self.assertTrue(json.loads(original)["provenance"]["git"]["dirty"])
        self.git("merge", "--no-ff", "--no-edit", "published")
        self.assertEqual(original, self.git("show", "HEAD:" + self.AUDIT))
        self.assertEqual(2, len(self.git("show", "-s", "--format=%P").split()))
        self.assertEqual("", self.git("status", "--porcelain"))

        self.git("checkout", "-qb", "changed")
        (self.repo / "GOALS.md").write_text("### 1.1 Third\n`fixture.json`\n", encoding="utf-8")
        self.git("commit", "--no-verify", "-qam", "changed")
        self.git("checkout", "-q", "main")
        self.git("merge", "--no-ff", "--no-edit", "changed")
        current = json.loads(self.git("show", "HEAD:" + self.AUDIT))
        self.assertEqual("Third", current["rows"][0]["title"])
        self.assertEqual("", self.git("status", "--porcelain"))

    def test_missing_origin_main_rebuilds_dirty_audit_with_clean_proof(self):
        import json

        self.git("update-ref", "-d", "refs/remotes/origin/main")
        (self.repo / self.PROBE).write_text("VALUE = 2\n", encoding="utf-8")
        self.git("commit", "-qam", "edit without a remote")
        original = json.loads(self.git("show", "HEAD:" + self.AUDIT))["provenance"]["git"]
        self.assertIs(True, original["dirty"])
        self.regenerate()
        current = json.loads((self.repo / self.AUDIT).read_bytes())["provenance"]["git"]
        self.assertIs(False, current["dirty"])
        self.assertTrue(current["harness_commit_proof"])
        self.assertEqual(self.git("rev-parse", "HEAD"), current["commit"])

    def check_base(self, expected, base="main"):
        import sys

        result = subprocess.run(
            [sys.executable, "-I", "-B", "tools/audit/check_goal_audit_base.py", base],
            cwd=self.repo, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(expected, result.returncode, result.stdout + result.stderr)
        if expected:
            self.assertIn("./ready.sh in a clean tree and commit", result.stderr)
            self.assertIn(f"merge origin/{base} locally", result.stderr)

    def test_pr_guard_checks_the_target_after_two_audit_edits(self):
        self.git("checkout", "-qb", "lane")
        (self.repo / self.PROBE).write_text("VALUE = 2\n", encoding="utf-8")
        self.git("commit", "-qam", "first edit")
        self.check_base(0)
        (self.repo / "GOALS.md").write_text("### 1.1 Second\n`fixture.json`\n", encoding="utf-8")
        self.git("commit", "-qam", "second edit")
        self.check_base(1)

        # The fork contains the parent, but the PR targets a different branch.
        self.git("update-ref", "refs/remotes/origin/release/v1", "main")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.regenerate()
        self.assertEqual("", self.git("status", "--porcelain"))
        self.check_base(0)
        self.check_base(1, "release/v1")

    def test_pr_guard_refuses_an_unreadable_record(self):
        (self.repo / self.AUDIT).write_text("{}", encoding="utf-8")
        self.check_base(1)

    def test_pr_guard_treats_an_option_shaped_commit_as_a_commit(self):
        import json

        path = self.repo / self.AUDIT
        audit = json.loads(path.read_bytes())
        audit["provenance"]["git"].update(dirty=True, commit="--help")
        path.write_text(json.dumps(audit), encoding="utf-8")
        self.check_base(1)

    def test_clean_record_without_commit_proof_needs_an_ancestor_commit(self):
        import json

        self.git("checkout", "-qb", "lane")
        self.git("commit", "--allow-empty", "-qm", "private parent")
        (self.repo / self.PROBE).write_text("VALUE = 2\n", encoding="utf-8")
        self.git("commit", "-qam", "edit on the lane")
        self.regenerate()
        self.git("commit", "-qam", "clean proof")
        self.check_base(0)
        path = self.repo / self.AUDIT
        audit = json.loads(path.read_bytes())
        recorded = audit["provenance"]["git"]
        self.assertIs(False, recorded["dirty"])
        self.assertNotEqual("", self.git("rev-list", "origin/main.." + recorded["commit"]))
        del recorded["harness_commit_proof"]
        path.write_text(json.dumps(audit), encoding="utf-8")
        self.git("commit", "--no-verify", "-qam", "strip the proof")
        self.check_base(1)
        self.regenerate()
        rebuilt = json.loads(path.read_bytes())["provenance"]["git"]
        self.assertIs(False, rebuilt["dirty"])
        self.assertTrue(rebuilt["harness_commit_proof"])
        self.git("commit", "-qam", "rebuilt proof")
        self.check_base(0)

    def test_pr_guard_rejects_dirty_merge_until_clean_regeneration(self):
        import json

        self.git("checkout", "-qb", "lane")
        self.git("commit", "--allow-empty", "-qm", "private parent")
        (self.repo / self.PROBE).write_text("VALUE = 2\n", encoding="utf-8")
        self.git("commit", "-qam", "second edit")
        self.check_base(1)
        self.git("checkout", "-q", "main")
        self.git("commit", "--allow-empty", "-qm", "main advanced")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "lane")
        notes = self.repo / "scratch.txt"
        notes.write_text("local\n", encoding="utf-8")
        self.git("merge", "--no-ff", "--no-edit", "main")
        notes.unlink()
        recorded = json.loads(self.git("show", "HEAD:" + self.AUDIT))["provenance"]["git"]
        self.assertIs(True, recorded["dirty"])
        self.assertEqual(self.git("rev-parse", "HEAD^"), recorded["commit"])
        self.check_base(1)
        self.regenerate()
        self.git("commit", "-qam", "clean proof")
        self.check_base(0)

    def test_unknown_dirty_state_rebuilds_even_when_private_parent_verifies(self):
        import json
        import sys

        self.git("checkout", "-qb", "lane")
        self.git("commit", "--allow-empty", "-qm", "private parent")
        parent = self.git("rev-parse", "HEAD")
        (self.repo / "GOALS.md").write_text("### 1.1 Second\n`fixture.json`\n", encoding="utf-8")
        self.git("commit", "-qam", "change goal without changing the experiment")
        path = self.repo / self.AUDIT
        audit = json.loads(path.read_bytes())
        recorded = audit["provenance"]["git"]
        self.assertEqual(parent, recorded["commit"])
        recorded["dirty"] = None
        path.write_text(json.dumps(audit), encoding="utf-8")
        self.git("commit", "--no-verify", "-qam", "unknown source state")
        result = subprocess.run(
            [sys.executable, "-I", "-B", "app/experiments/goal_evidence_audit.py", "--check"],
            cwd=self.repo, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        with self.subTest(check="pull request"):
            self.check_base(1)
        self.regenerate()
        rebuilt = json.loads(path.read_bytes())["provenance"]["git"]
        self.assertIs(False, rebuilt["dirty"])
        self.assertTrue(rebuilt["harness_commit_proof"])
        self.assertEqual(self.git("rev-parse", "HEAD"), rebuilt["commit"])

    def check_squashed_audit(self, path, edit):
        import json
        import sys
        import tempfile

        self.git("checkout", "-qb", "lane")
        self.git("commit", "--allow-empty", "-qm", "first")
        parent = self.git("rev-parse", "HEAD")
        (self.repo / path).write_text(edit, encoding="utf-8")
        self.git("commit", "-qam", "change the audit")
        dirty = json.loads(self.git("show", "HEAD:" + self.AUDIT))["provenance"]["git"]
        self.assertIs(True, dirty["dirty"])
        self.assertEqual(parent, dirty["commit"])

        self.git("checkout", "-q", "main")
        self.git("commit", "--allow-empty", "-qm", "main advanced")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "lane")
        self.git("merge", "--no-ff", "--no-edit", "main")
        self.git("config", "core.hooksPath", "no-hooks")
        self.git("checkout", "-q", "main")
        self.git("merge", "--squash", "lane")
        self.git("commit", "-qm", "squashed lane")
        self.git("branch", "-D", "lane")

        # A local clone would copy even unreachable objects from the lane.
        with tempfile.TemporaryDirectory() as fresh:
            self.git("clone", "-q", "--no-local", "--single-branch", ".", fresh)
            missing = subprocess.run(["git", "cat-file", "-e", parent], cwd=fresh,
                                     env=self.env, capture_output=True, timeout=30)
            self.assertNotEqual(0, missing.returncode)
            result = subprocess.run(
                [sys.executable, "-I", "-B", "app/experiments/goal_evidence_audit.py", "--check"],
                cwd=fresh, env=self.env, capture_output=True, text=True, timeout=30)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            clean = json.loads((Path(fresh) / self.AUDIT).read_bytes())["provenance"]["git"]
            self.assertIs(False, clean["dirty"])
            self.assertTrue(clean["harness_commit_proof"])

    def test_goal_audit_survives_squash_after_goal_edit(self):
        self.check_squashed_audit("GOALS.md", "### 1.1 Second\n`fixture.json`\n")

    def test_goal_audit_survives_squash_after_experiment_edit(self):
        self.check_squashed_audit(self.PROBE, "VALUE = 2\n")


class ResultsPublicationTests(unittest.TestCase):
    def test_both_outputs_replace_complete_files_and_clean_up_failed_writes(self):
        import tempfile
        from unittest.mock import patch
        from tests.test_collect_audit_snapshot import CollectorSnapshotTests

        fixture = CollectorSnapshotTests()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = fixture.fixture(root)
            fixture.run_collector(root, *inputs)
            outputs = (root / "results_index.csv", root / "RESULTS_INDEX.md")
            expected = {path: path.read_bytes() for path in outputs}
            for path in outputs:
                with self.subTest(output=path.name):
                    path.write_bytes(b"previous complete file\n")
                    path.chmod(0o640)
                    mode = path.stat().st_mode & 0o777
                    before = set(root.iterdir())
                    replace = os.replace

                    def fail_one(source, destination):
                        if Path(destination) == path:
                            self.assertEqual(root, Path(source).parent)
                            self.assertEqual(expected[path], Path(source).read_bytes())
                            self.assertEqual(b"previous complete file\n", path.read_bytes())
                            raise OSError("publication refused")
                        return replace(source, destination)

                    with patch.object(os, "replace", side_effect=fail_one):
                        with self.assertRaisesRegex(OSError, "publication refused"):
                            fixture.run_collector(root, *inputs)
                    self.assertEqual(b"previous complete file\n", path.read_bytes())
                    self.assertEqual(before, set(root.iterdir()))
                    fixture.run_collector(root, *inputs)
                    self.assertEqual(expected[path], path.read_bytes())
                    self.assertEqual(mode, path.stat().st_mode & 0o777)


class PreCommitCommitFormTests(unittest.TestCase):
    """pre-commit, run by a real `git commit` in each of its four forms (H1).

    git hands the hook the index it is about to commit: .git/index for a plain
    commit, .git/index.lock for `-a` and `-i`, and a temporary
    .git/next-index-<pid>.lock for `git commit <paths>`. While `-a`, `-i` or
    `<paths>` runs, git holds .git/index.lock, so a hook that stages into the
    default index fails with "File exists". Calling the hook directly holds no
    lock, so these go through `git commit`.

    `/ab_test_runtime/` is excluded in every fixture, as on the owner's machine,
    so the audit file also needs the forced add.
    """

    INVENTORY = "app/tests/unit_test_inventory.json"
    AUDIT = "ab_test_runtime/audit/goal_evidence_audit.json"
    NEW_TEST = "app/tests/test_new.py"

    def git(self, *args, check=True):
        result = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True,
                                text=True, env=self.env)
        if check:
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result

    def setUp(self):
        import shutil
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.repo = repo = root / "repo"
        repo.mkdir()
        fake_py = root / "fake-python"
        fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_py.chmod(0o755)
        self.env = get_isolated_git_environment({"AA2_TEST_FAKE_PY": posix_path(fake_py)})
        for name in ("ALEXANDRIA_REGEN_HOOK", "AA2_PYTHON"):
            self.env.pop(name, None)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Hook Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "core.hooksPath", "no-hooks")
        for rel in (".githooks/pre-commit", STAGING_HELPER):
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, target)
            target.chmod(0o755)
        regen = repo / "tools" / "regen_derived.sh"
        regen.write_text(
            '#!/bin/bash\n'
            'case "${1:-}" in\n'
            '  --paths) printf "%s\\n" app/tests/unit_test_inventory.json '
            'ab_test_runtime/audit/goal_evidence_audit.json; exit 0 ;;\n'
            '  --python) printf "%s\\n" "$AA2_TEST_FAKE_PY"; exit 0 ;;\n'
            'esac\n'
            'mkdir -p ab_test_runtime/audit\n'
            'for f in app/tests/test_*.py; do printf "%s %s\\n" "$f" "$(grep -c test_ "$f")"; done'
            ' > app/tests/unit_test_inventory.json\n'
            '{ echo audit; cat app/tests/unit_test_inventory.json; } > ab_test_runtime/audit/goal_evidence_audit.json\n',
            encoding="utf-8")
        regen.chmod(0o755)
        (repo / "app" / "tests").mkdir(parents=True)
        (repo / "app" / "tests" / "test_a.py").write_text("# a\n", encoding="utf-8")
        (repo / "README.md").write_text("base\n", encoding="utf-8")
        self.regenerate()
        self.git("add", "-f", "--", ".")
        self.git("commit", "-qm", "base")
        (repo / ".git" / "info" / "exclude").write_text("/ab_test_runtime/\n", encoding="utf-8")
        self.git("config", "core.hooksPath", ".githooks")
        self.base = self.git("rev-parse", "HEAD").stdout.strip()

    def regenerate(self):
        result = subprocess.run([get_bash_executable(), str(self.repo / "tools" / "regen_derived.sh")],
                                cwd=self.repo, capture_output=True, text=True, env=self.env)
        self.assertEqual(0, result.returncode, result.stderr)

    def add_new_test(self):
        (self.repo / self.NEW_TEST).write_text("# new\n", encoding="utf-8")
        self.git("add", self.NEW_TEST)

    def assert_commit_carries_rebuilt_files(self, result, expected="app/tests/test_new.py"):
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual(self.base, self.git("rev-parse", "HEAD^").stdout.strip())
        self.assertIn(expected, self.git("show", "HEAD:" + self.INVENTORY).stdout)
        # Rebuilding again must change nothing: HEAD, index and tree all agree.
        self.regenerate()
        self.assertEqual("", self.git("status", "--porcelain").stdout.strip(),
                         "the commit, the real index or the tree holds a stale derived file")

    def test_empty_path_list_stops_commit(self):
        self.add_new_test()
        regen = self.repo / "tools/regen_derived.sh"
        regen.write_text(
            '#!/bin/bash\ncase "$1" in\n'
            '  --paths) printf " \\t\\r\\n\\n" ;;\n'
            '  --python) echo "$AA2_TEST_FAKE_PY" ;;\nesac\n', encoding="utf-8")
        result = self.git("commit", "-m", "empty", check=False)
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("derived file paths were empty", result.stderr)
        self.assertEqual(self.base, self.git("rev-parse", "HEAD").stdout.strip())

    def test_failed_comparison_stops_path_commit(self):
        self.add_new_test()
        fake_bin = self.repo / "fake-bin"
        fake_bin.mkdir()
        wrapper = fake_bin / "git"
        wrapper.write_text(
            '#!/bin/bash\ncase " $* " in *" status "*) exit 7 ;; esac\n'
            'exec "$REAL_GIT" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        hook = self.repo / ".githooks/pre-commit"
        hook.write_text(hook.read_text(encoding="utf-8").replace(
            "set -e", 'set -e\nexport REAL_GIT="$(command -v git)"\nexport PATH="$PWD/fake-bin:$PATH"'),
            encoding="utf-8")
        result = self.git("commit", "-m", "compare", "--", self.NEW_TEST, check=False)
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("could not compare derived files with the commit's index", result.stderr)
        self.assertEqual(self.base, self.git("rev-parse", "HEAD").stdout.strip())

    def test_plain_commit_carries_rebuilt_files(self):
        self.add_new_test()
        # Also exercise the shared reader with blank lines and CRLF output.
        regen = self.repo / "tools/regen_derived.sh"
        regen.write_text(regen.read_text(encoding="utf-8").replace(
            r'--paths) printf "%s\n"', r'--paths) printf " \t\r\n%s\r\n"'), encoding="utf-8")
        self.git("add", "tools/regen_derived.sh")
        result = self.git("commit", "-m", "plain", check=False)
        self.assert_commit_carries_rebuilt_files(result)
        self.assertIn("rebuilt and staged derived files", result.stdout + result.stderr)

    def test_commit_all_carries_rebuilt_files_while_git_holds_the_index_lock(self):
        self.add_new_test()
        (self.repo / "README.md").write_text("edited\n", encoding="utf-8")
        self.assert_commit_carries_rebuilt_files(self.git("commit", "-a", "-m", "all", check=False))

    def test_commit_all_with_files_already_rebuilt_is_not_refused(self):
        self.add_new_test()
        self.regenerate()
        self.assert_commit_carries_rebuilt_files(self.git("commit", "-a", "-m", "all", check=False))

    def test_commit_all_sees_a_test_edit_that_was_never_staged(self):
        """The gate reads the commit's index, which `-a` filled from the tree."""
        (self.repo / "app" / "tests" / "test_a.py").write_text("# a\ndef test_two(): pass\n",
                                                               encoding="utf-8")
        result = self.git("commit", "-a", "-m", "all", check=False)
        self.assert_commit_carries_rebuilt_files(result, expected="app/tests/test_a.py 1")

    def test_commit_include_carries_rebuilt_files(self):
        self.add_new_test()
        (self.repo / "README.md").write_text("edited\n", encoding="utf-8")
        result = self.git("commit", "-i", "-m", "include", "--", "README.md", check=False)
        self.assert_commit_carries_rebuilt_files(result)
        self.assertEqual("edited", self.git("show", "HEAD:README.md").stdout.strip())

    def test_commit_paths_naming_the_rebuilt_files_is_not_refused(self):
        self.add_new_test()
        self.regenerate()
        result = self.git("commit", "-m", "paths", "--", self.NEW_TEST, self.INVENTORY, self.AUDIT,
                          check=False)
        self.assert_commit_carries_rebuilt_files(result)

    def test_commit_paths_leaving_out_rebuilt_files_refuses_with_the_exact_command(self):
        self.add_new_test()
        before_index = self.git("ls-files", "-s").stdout
        result = self.git("commit", "-m", "paths", "--", self.NEW_TEST, check=False)
        self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual(self.base, self.git("rev-parse", "HEAD").stdout.strip())
        self.assertEqual(before_index, self.git("ls-files", "-s").stdout,
                         "a refused commit changed the real index")
        self.assertIn("   " + self.AUDIT + "\n", result.stderr)
        self.assertIn("   " + self.INVENTORY + "\n", result.stderr)
        command = "git add -f -- %s %s" % (self.AUDIT, self.INVENTORY)
        self.assertIn("   " + command + "\n", result.stderr)
        self.assertNotIn("ready.sh", result.stderr)
        self.assertNotIn("index.lock", result.stderr)

        # The advice works as printed.
        self.git(*command.split()[1:])
        result = self.git("commit", "-m", "paths", "--", self.NEW_TEST, self.INVENTORY, self.AUDIT,
                          check=False)
        self.assert_commit_carries_rebuilt_files(result)


if __name__ == "__main__":
    unittest.main()
