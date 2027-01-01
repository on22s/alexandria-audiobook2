"""Run in the Ruff workflow, which installs the pinned executable.

The general unit jobs have no Ruff dependency. Use real Git file discovery
and real diagnostics here, including on an unstaged file in a subdirectory.
"""
import ast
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
from tests.old_python_start import OLD_PYTHON_PROMISE
from tests.test_support import app_python_files, get_isolated_git_environment


def _is_import_of(node, module):
    """Whether this statement imports `module` or something in it."""
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        # `from . import x` in a test module is `from tests import x`.
        start = ".".join(filter(None, ("tests" if node.level else "", node.module)))
        names = [start, *(f"{start}.{alias.name}" for alias in node.names)]
    else:
        return False
    return any(name == module or name.startswith(module + ".") for name in names)


def get_hypothesis_imports_without_profile(source):
    """-> the line of each `hypothesis` import that runs its properties without the shared profile (#4791).

    `@given` reads the active settings when Python defines the test. So `tests.hypothesis_profile` must be imported in the
    same module or function, before its first class or function. An import by a computed name is not found."""
    missing = []

    def visit(scope):
        nodes, inner = list(ast.iter_child_nodes(scope)), []
        imports, profiles, tests = [], [], []
        while nodes:
            node = nodes.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner.append(node)
                tests.append(min([node.lineno, *(item.lineno for item in node.decorator_list)]))
            elif _is_import_of(node, "tests.hypothesis_profile"):
                profiles.append(node.lineno)
            elif _is_import_of(node, "hypothesis"):
                imports.append(node.lineno)
            else:
                nodes.extend(ast.iter_child_nodes(node))
        if not any(line < min(tests, default=line + 1) for line in profiles):
            missing.extend(imports)
            for node in inner:
                visit(node)

    visit(ast.parse(source))
    return sorted(missing)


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
        self.assertIn("F821", self.check("print(missing)\n", 1))
        # A route annotation must resolve when the handler is defined on 3.10-3.13.
        source = "def handle(body: RequestBody): pass\nclass RequestBody: pass\n"
        self.assertIn("F821", self.check(source, 1))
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

    def test_unused_name_exception_and_async_rules(self):
        sources = {
            "ASYNC230": "async def run(path):\n    with open(path) as handle:\n        return handle.read()\n",
            "B904": "try:\n    print()\nexcept OSError:\n    raise ValueError('x')\n",
            "F401": "import os\n",
            "F541": "print(f'plain')\n",
            "F811": "def run():\n    pass\ndef run():\n    pass\n",
            "F841": "def run():\n    unused = print()\n",
            "LOG014": "import logging\nlogging.error('x', exc_info=True)\n",
            "PERF102": "def run(rows):\n    for _, value in rows.items():\n        print(value)\n",
            "PERF401": "def run(rows):\n    out = []\n    for row in rows:\n        out.append(row + 1)\n    return out\n",
            "PIE810": "def run(name):\n    return name.startswith('b') or name.startswith('c')\n",
            "PLW0127": "value = 1\nvalue = value\n",
            "PLW1508": "import os\nprint(os.environ.get('X', 1))\n",
            "RUF024": "print(dict.fromkeys(('a', 'b'), []))\n",
        }
        for code, source in sources.items():
            with self.subTest(code=code):
                self.assertIn(f": {code} ", self.check(source, 1))

    def test_late_imports_are_reported_in_app_code_only(self):
        source = "import sys\nROOT = '.'\nsys.path.insert(0, ROOT)\nimport json\nprint(json)\n"
        for name in ("app/new.py", "app/routers/new.py", "new.py"):
            with self.subTest(name=name):
                self.script = self.root / name
                self.script.parent.mkdir(parents=True, exist_ok=True)
                self.assertIn(f"{name}:4:1: E402", self.check(source, 1))
                self.script.unlink()
        for name in ("app/tests/new.py", "app/experiments/new.py", "tools/voice_lab/new.py"):
            with self.subTest(name=name):
                self.script = self.root / name
                self.script.parent.mkdir(parents=True, exist_ok=True)
                self.check(source, 0)
                # The directory exemption covers this rule only.
                self.assertIn("F401", self.check("import os\n" + source, 1))
                self.script.unlink()

    def test_the_profile_import_of_a_test_module_is_not_an_unused_import(self):
        self.script = self.root / "app" / "tests" / "test_new.py"
        self.script.parent.mkdir(parents=True)
        # The import loads the bounded Hypothesis profile. Nothing reads the name.
        self.check("from tests import hypothesis_profile\n", 0)
        self.check("import tests.hypothesis_profile\n", 0)
        output = self.check("from tests import hypothesis_profile, test_support\n", 1)
        self.assertIn("F401 `tests.test_support` imported but unused", output)
        self.assertNotIn("hypothesis_profile", output)

    def test_every_hypothesis_test_uses_the_shared_profile(self):
        tests = Path(__file__).parent
        found = {path: get_hypothesis_imports_without_profile(path.read_text(encoding="utf-8"))
                 for path in app_python_files(tests) if path != tests / "hypothesis_profile.py"}
        self.assertGreater(len(found), 1000, "the search must find the test modules")
        self.assertEqual([], [f"{path.relative_to(tests.parent).as_posix()}:{line}" for path, lines in found.items() for line in lines],
                         "Add `from tests import hypothesis_profile` above the tests. Without it, a run can be slow, can differ "
                         "each time, and leaves a .hypothesis folder.")

    def test_redefinition_allowance_survives_edits_above_it(self):
        source = "def run():\n    pass\ndef run():\n    pass\n"
        output = self.check(source, 1)
        self.assertIn("F811", output)
        signature = output.split("[")[1].split("]")[0]
        self.baseline.write_text(
            f"tools/new file.py\tF811\t{signature}\tFixture\n", encoding="utf-8")
        self.assertNotIn("Stale", self.check("print(1)\n" + source, 0))
        self.assertIn("F811", self.check(source + "def run():\n    pass\n", 1))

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
        """Without newer syntax, the user of 3.10 reads the notice of app/python_support.py."""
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
