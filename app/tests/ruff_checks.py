"""Run in the Ruff workflow, which installs the pinned executable.

The general unit jobs have no Ruff dependency. Use real Git file discovery
and real diagnostics here, including on an unstaged file in a subdirectory.
"""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import ruff_gate
from tests.test_support import get_isolated_git_environment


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
        output = self.check("try:\n    print(missing)  # noqa\nexcept:\n    pass\n", 1)
        self.assertIn("tools/new file.py:2:11: F821", output)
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
        self.check("\n" + source, 0)
        self.assertIn("BLE001", self.check(source + source, 1))
        self.assertIn("BLE001", self.check(source.replace("print(0)", "print(2)"), 1))

    def test_pyflakes_allowance_is_shared_and_counted(self):
        self.script = self.root / "app" / "example.py"
        self.script.parent.mkdir()
        with patch.object(ruff_gate.pyflakes_baseline, "load_baseline", return_value={
                "app/example.py: 'os as unused' imported but unused": 1}):
            source = "def f():\n    import os as unused\n"
            self.check(source, 0)
            output = self.check(source + source.replace("f()", "g()"), 1)
            self.assertIn("F401", output)
            self.assertIn("1 new", output)

    def test_syntax_error_fails_and_missing_executable_cannot_pass(self):
        self.assertIn("invalid-syntax", self.check("def x(:\n", 1))
        with patch.object(ruff_gate, "run_ruff", side_effect=FileNotFoundError("ruff")):
            self.assertIn("requirements-lint.txt", self.check("pass\n", 2))

    def test_repository_matches_baseline(self):
        result = ruff_gate.main()
        self.assertEqual(0, result)
