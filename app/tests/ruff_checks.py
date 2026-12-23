"""Run in the Ruff workflow, which installs the pinned executable.

The general unit jobs have no Ruff dependency. Use real Git file discovery
and real diagnostics here, including on an unstaged file in a subdirectory.
"""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import ruff_gate
from python_support import LAST_DAY_OF_OLDER_PYTHON
from tests.test_support import get_isolated_git_environment

# test_python_support.py says the same when app.py stops there. No test reads the clock.
OLD_PYTHON_PROMISE = (
    f"Up to and including {LAST_DAY_OF_OLDER_PYTHON}, every new version of the app must start on Python 3.10 and 3.11. "
    "The app tells its users that day. Take this change out, or write it so that Python 3.10 can run it. "
    "After that day, change this test in the pull request that works through the list in "
    "https://github.com/on22s/alexandria-audiobook2/issues/3923. Only the owner, on22s, can move the day. ")


class RuffGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True,
                       env=get_isolated_git_environment())
        self.script = self.root / "tools" / "new file.py"
        self.script.parent.mkdir()
        self.baseline = self.root / "baseline.tsv"
        self.baseline.write_text("", encoding="utf-8")

    def check(self, source, expected):
        self.script.write_text(source, encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = ruff_gate.main(self.root, self.baseline)
        self.assertEqual(expected, status, output.getvalue())
        return output.getvalue()

    def test_clean_then_undefined_name_and_bare_except(self):
        self.check("print('hello')\n", 0)
        # Only Pyflakes owns F findings. An undefined name alone must
        # never become a second decision here.
        self.check("print(missing)\n", 0)
        output = self.check("try:\n    print(missing)\nexcept:  # noqa\n    pass\n", 1)
        self.assertIn("tools/new file.py:3:1: S110", output)

    def test_bugbear_and_exception_rules(self):
        output = self.check(
            "def run(items=[]):\n"
            "    for item in items:\n"
            "        try:\n            print(item)\n"
            "        except Exception:\n            continue\n", 1)
        for code in ("B006", "BLE001", "S112"):
            self.assertIn(code, output)

    def test_allowance_survives_line_shifts_but_not_another_or_changed_handler(self):
        source = "try:\n    print(1)\nexcept Exception:\n    print(0)\n"
        output = self.check(source, 1)
        signature = output.split("[")[1].split("]")[0]
        self.baseline.write_text(
            f"tools/new file.py\tBLE001\t{signature}\tFixture fallback\n", encoding="utf-8")
        self.assertNotIn("Stale", self.check("\n" + source, 0))
        self.assertIn("BLE001", self.check(source + source, 1))
        self.assertIn("BLE001", self.check(source.replace("print(0)", "print(2)"), 1))

    def test_syntax_error_fails_and_missing_executable_cannot_pass(self):
        self.assertIn("invalid-syntax", self.check("def x(:\n", 1))
        with patch.object(ruff_gate, "run_ruff", side_effect=FileNotFoundError("ruff")):
            self.assertIn("requirements-lint.txt", self.check("pass\n", 2))

    def run_prune(self, source):
        app = self.root / "app"
        app.mkdir()
        for name in ("ruff_gate.py", "requirements-lint.txt"):
            shutil.copy(ruff_gate.APP / name, app)
        shutil.copy(ruff_gate.ROOT / "ruff.toml", self.root)
        self.baseline = self.baseline.rename(app / "ruff_baseline.tsv")
        self.script.write_text(source, encoding="utf-8")
        return subprocess.run([sys.executable, "app/ruff_gate.py", "--prune"],
                                cwd=self.root, text=True, capture_output=True,
                                env=get_isolated_git_environment())

    def test_stale_counts_are_advisory_and_prune_only_removes_unused_copies(self):
        source = "try:\n    print(1)\nexcept Exception:\n    print(0)\n"
        sig = self.check(source, 1).split("[")[1].split("]")[0]
        header = "# reviewed\n"
        row = f"tools/new file.py\tBLE001\t{sig} {sig} {sig}\tFixture fallback\n"
        original = header + row + "gone.py\tB006\tabc\tOld default\n"
        self.baseline.write_text(original, encoding="utf-8")
        output = self.check(source, 0)
        self.assertIn(f"tools/new file.py BLE001 {sig} (x2)", output)
        self.assertIn("gone.py B006 abc (x1)", output)
        self.assertIn("Remove", output)
        self.assertEqual(original, self.baseline.read_text(encoding="utf-8"))

        result = self.run_prune(source + "def f(items=[]): pass\n")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("B006", result.stdout)
        self.assertEqual(header + f"tools/new file.py\tBLE001\t{sig}\tFixture fallback\n",
                         self.baseline.read_text(encoding="utf-8"))

    def test_prune_preserves_allowances_when_syntax_errors_hide_findings(self):
        row = "tools/new file.py\tB006\tabc\tOld default\n"
        self.baseline.write_text(row, encoding="utf-8")
        result = self.run_prune("def invalid(:\n")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("Fix syntax errors", result.stdout)
        self.assertEqual(row, self.baseline.read_text(encoding="utf-8"))

    def test_multiline_except_signature_covers_the_header_and_body(self):
        source = ("try:\n    pass\nexcept (\n    ValueError,\n    Exception,\n):\n"
                  "    print(0)\n")
        output = self.check(source, 1)
        self.assertIn("tools/new file.py:5:5: BLE001", output)
        sig = output.split("[")[1].split("]")[0]
        self.baseline.write_text(f"tools/new file.py\tBLE001\t{sig}\tFixture\n", encoding="utf-8")
        self.check("\n" + source, 0)
        self.check(source.replace("ValueError", "TypeError"), 1)
        self.check(source.replace("print(0)", "print(1)"), 1)

    def test_malformed_baseline_fails_closed(self):
        for row in ("m.py\tB006\tabc\t  ", "m.py\tB006\tabc", "m.py\tB006\tabc\tx\ty", ""):
            with self.subTest(row=row):
                self.baseline.write_text("# header\n" + row + "\n", encoding="utf-8")
                output = self.check("pass\n", 2)
                self.assertIn("Ruff gate failed", output)
                if row.count("\t") != 3:
                    self.assertIn(f"{self.baseline}:2: expected 4 tab-separated columns", output)

    def test_wrong_ruff_version_fails_closed(self):
        pin = self.root / "requirements-lint.txt"
        shutil.copy(ruff_gate.APP / pin.name, pin)
        lines = pin.read_text(encoding="utf-8").splitlines()
        pin.write_text("\n".join("ruff==0.0.1" if line.startswith("ruff==") else line
                                 for line in lines), encoding="utf-8")
        with patch.object(ruff_gate, "APP", self.root):
            output = self.check("pass\n", 2)
            self.assertIn("Required version", output)
            self.assertIn("uv venv ~/.local/share/aa2-lint", output)

    def test_warning_or_inconsistent_report_fails_closed(self):
        finding = json.dumps([{"filename": str(self.script), "code": "B006",
                               "location": {"row": 1, "column": 11}, "message": "Mutable default"}])
        for status, report, warning in ((0, "[]", "unreadable file"), (1, "[]", ""), (0, finding, "")):
            with self.subTest(status=status, report=report, warning=warning):
                result = subprocess.CompletedProcess(["ruff"], status, report, warning)
                with patch.object(ruff_gate, "get_targets", return_value=["tools/new file.py"]), \
                        patch.object(subprocess, "run", return_value=result):
                    output = self.check("pass\n", 2)
                    self.assertIn(warning or "inconsistent Ruff report", output)
                    # A source problem is not an install problem.
                    self.assertNotIn("uv venv", output)

    def test_missing_ruff_prints_both_documented_installs(self):
        requirements = (ruff_gate.APP / "requirements-lint.txt").read_text(encoding="utf-8")
        with patch.object(ruff_gate, "run_ruff", side_effect=FileNotFoundError("ruff")):
            output = self.check("pass\n", 2)
        for setup in ("mkdir -p ~/.local/bin && uv venv ~/.local/share/aa2-lint && uv pip install --python ~/.local/share/aa2-lint/bin/python",
                      "mkdir -p ~/.local/bin && python -m venv ~/.local/share/aa2-lint && ~/.local/share/aa2-lint/bin/python -m pip install"):
            command = (setup + " -r app/requirements-lint.txt && "
                       "ln -sf ~/.local/share/aa2-lint/bin/ruff ~/.local/bin/ruff")
            self.assertIn(command, requirements)
            self.assertIn(command, output)

    def test_help_and_discovery_include_untracked_sources_and_stubs(self):
        result = subprocess.run([sys.executable, str(ruff_gate.APP / "ruff_gate.py"), "--help"],
                                capture_output=True, text=True, check=True)
        self.assertIn("untracked, non-ignored .py", " ".join(result.stdout.split()))
        (self.root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
        (self.root / "ignored.py").write_text("def invalid(:\n", encoding="utf-8")
        (self.root / "types.pyi").touch()
        self.script = self.root / "--flag.py"
        output = self.check("def run(items=[]): pass\n", 1)
        self.assertIn("--flag.py:1:", output)
        self.assertNotIn("ignored.py", output)
        self.assertIn("Ruff checked 2 files", output)

    def test_each_occurrence_key_has_one_reason(self):
        reasons = {}
        for line in ruff_gate.BASELINE.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                continue
            path, code, signatures, reason = line.split("\t")
            for sig in signatures.split():
                key = path, code, sig
                self.assertEqual(reasons.setdefault(key, reason), reason, key)

    def test_device_architecture_reason_names_the_warned_fallback(self):
        for line in ruff_gate.BASELINE.read_text(encoding="utf-8").splitlines():
            # Retiring the handler may also retire its allowance.
            if line.startswith("app/device_utils.py\tBLE001\t") and "e73841ef7a1926b9" in line:
                self.assertIn("float32", line)
                self.assertIn("warn", line.lower())

    def test_app_still_starts_on_an_old_python_to_say_what_to_do(self):
        """No run of CI covers 3.10. Without newer syntax, its user reads the notice of app/python_support.py."""
        def get_errors(root, paths):
            # Ruff reports syntax that is too new for the target with any rule set.
            result = subprocess.run(["ruff", "check", "--isolated", "--no-cache", "--target-version", "py310",
                                     "--select", "E902", "--output-format", "concise", *paths],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual("", result.stderr)
            return [line for line in result.stdout.splitlines() if "invalid-syntax" in line]
        for version, source in (("3.11", "try:\n    print()\nexcept* OSError:\n    raise\n"),
                                ("3.12", 'print(f"{chr(10)} {"new"}")\n')):
            self.script.write_text(source, encoding="utf-8")
            self.assertIn(f"added in Python {version}", "".join(get_errors(self.root, ["tools/new file.py"])),
                          OLD_PYTHON_PROMISE + "This check must find newer syntax.")
        self.assertEqual([], get_errors(ruff_gate.ROOT, ["."]), OLD_PYTHON_PROMISE)

    def test_repository_matches_baseline(self):
        result = ruff_gate.main()
        self.assertEqual(0, result)
