"""Run in the ESLint workflow, which installs the pinned tools/eslint packages.

The general unit jobs install no Node packages. These checks lint synthetic
pages with the real config and real ESLint, in a fresh Git repository.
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

import eslint_gate
from tests.test_support import get_isolated_git_environment

PAGE = """<!DOCTYPE html>
<html><body>
<script>
var fromInline = 1;
{inline}
</script>
<script src="/static/js/a.js?v=__APP_BUILD__"></script>
<script src="/static/js/b.js?v=__APP_BUILD__"></script>
</body></html>
"""
SHARED = """function sharedHelper(flag) {
    if (flag) { return 1; }
    for (let i = 0; i < 1; i++) { return i; }
    while (flag) { return 2; }
    return 0;
}
"""


class EslintGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True,
                       env=get_isolated_git_environment())
        self.js = self.root / "app" / "static" / "js"
        self.js.mkdir(parents=True)
        (self.js / "a.js").write_text(SHARED, encoding="utf-8")
        self.script = self.js / "b.js"
        self.write_page()

    def write_page(self, inline=""):
        (self.root / "app" / "static" / "index.html").write_text(
            PAGE.format(inline=inline), encoding="utf-8")

    def check(self, source, expected, **options):
        self.script.write_text(source, encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = eslint_gate.main(self.root, **options)
        self.assertEqual(expected, status, output.getvalue())
        return output.getvalue()

    def copy_tools(self, *, pins=None, ignores=None, config_override=None, link_modules=True):
        tools = self.root / "tools-copy"
        shutil.rmtree(tools, ignore_errors=True)
        tools.mkdir()
        if link_modules:
            (tools / "node_modules").symlink_to(eslint_gate.TOOLS / "node_modules",
                                                target_is_directory=True)
        manifest = json.loads((eslint_gate.TOOLS / "package.json").read_text(encoding="utf-8"))
        if pins is not None:
            manifest["dependencies"] = pins
        (tools / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
        if config_override is not None:
            config = config_override
        else:
            config = (eslint_gate.TOOLS / "eslint.config.mjs").read_text(encoding="utf-8")
            if ignores:
                self.assertEqual(1, config.count("export default ["))
                config = config.replace("export default [", f"export default [{{ ignores: {ignores} }},")
        (tools / "eslint.config.mjs").write_text(config, encoding="utf-8")
        return tools

    def test_braced_if_for_while_else_and_do_pass(self):
        source = (
            "function demo(items, flag) {\n"
            "    if (flag) {\n"
            "        document.title = 'a';\n"
            "    } else if (items.length) {\n"
            "        for (const item of items) { document.title = item; }\n"
            "    } else {\n"
            "        do { flag = false; } while (flag);\n"
            "    }\n"
            "    while (flag) { flag = false; }\n"
            "}\n"
        )
        output = self.check(source, 0)
        self.assertIn("ESLint checked 3 files, 0 findings", output)

    def test_unbraced_if_for_while_else_and_do_fail_with_location(self):
        cases = [
            ("const ready = true;\nif (ready) document.title = 'x';\n",
             "app/static/js/b.js:2:12: curly"),
            ("for (let i = 0; i < 2; i++) document.title = String(i);\n",
             "app/static/js/b.js:1:29: curly"),
            ("for (const item of ['a']) document.title = item;\n",
             "app/static/js/b.js:1:27: curly"),
            ("let ok = false;\nwhile (ok) ok = false;\n",
             "app/static/js/b.js:2:12: curly"),
            ("const ok = false;\nif (ok) { document.title = 'a'; } else document.title = 'b';\n",
             "app/static/js/b.js:2:40: curly"),
            ("let ok = false;\ndo ok = false; while (ok);\n",
             "app/static/js/b.js:2:4: curly"),
        ]
        for source, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, self.check(source, 1))

    def test_inline_page_script_is_linted(self):
        self.write_page(inline="if (fromInline) fromInline = 2;")
        output = self.check("const ok = true;\nif (ok) { document.title = 'ok'; }\n", 1)
        self.assertIn("app/static/index.html:5:17: curly", output)

    def test_disable_comments_are_rejected(self):
        # Alongside an unbraced statement, curly still fails and the directive is rejected.
        output = self.check(
            "const ready = true;\nif (ready) document.title = 'x'; // eslint-disable-line curly\n", 1)
        self.assertIn("app/static/js/b.js:2:12: curly", output)
        self.assertIn("noInlineConfig", output)
        # Even on an otherwise clean file, disable directives fail the gate with exit 1.
        for comment in (
            "/* eslint-disable curly */\nconst ok = true;\nif (ok) { document.title = 'ok'; }\n",
            "// eslint-disable-next-line curly\nconst ok = true;\nif (ok) { document.title = 'ok'; }\n",
        ):
            with self.subTest(comment=comment.splitlines()[0]):
                output = self.check(comment, 1)
                self.assertIn("app/static/js/b.js:1:1: eslint", output)
                self.assertIn("noInlineConfig", output)

    def test_parse_errors_fail_closed(self):
        output = self.check("if (\n", 1)
        self.assertIn("app/static/js/b.js:2:1: fatal Parsing error", output)
        self.write_page(inline="if (")
        output = self.check("const ok = true;\n", 1)
        self.assertIn("app/static/index.html:", output)
        self.assertIn("fatal Parsing error", output)

    def test_missing_eslint_binary_and_node_fail_closed(self):
        empty = self.copy_tools(link_modules=False)
        output = self.check("const ok = true;\n", 2, tools=empty)
        self.assertIn("eslint is not installed", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

        no_bin = self.copy_tools(link_modules=False)
        manifest = json.loads((eslint_gate.TOOLS / "package.json").read_text(encoding="utf-8"))
        for name, version in manifest["dependencies"].items():
            pkg = no_bin / "node_modules" / name / "package.json"
            pkg.parent.mkdir(parents=True)
            pkg.write_text(json.dumps({"version": version}), encoding="utf-8")
        output = self.check("const ok = true;\n", 2, tools=no_bin)
        self.assertIn("ESLint executable is missing", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

        with patch.object(eslint_gate.shutil, "which", return_value=None):
            output = self.check("const ok = true;\n", 2)
        self.assertIn("node is not on PATH", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

    def test_version_mismatches_and_missing_eslint_pin_fail_closed(self):
        self.check("const ok = true;\n", 0, tools=self.copy_tools())
        bad_eslint = self.copy_tools(pins={"eslint": "10.16.0", "eslint-plugin-html": "8.2.1"})
        output = self.check("const ok = true;\n", 2, tools=bad_eslint)
        self.assertIn("Required version: eslint 10.16.0, installed 10.17.0", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

        bad_plugin = self.copy_tools(pins={"eslint": "10.17.0", "eslint-plugin-html": "8.2.0"})
        output = self.check("const ok = true;\n", 2, tools=bad_plugin)
        self.assertIn("Required version: eslint-plugin-html 8.2.0, installed 8.2.1", output)

        no_pin = self.copy_tools(pins={"eslint-plugin-html": "8.2.1"})
        output = self.check("const ok = true;\n", 2, tools=no_pin)
        self.assertIn("must pin eslint", output)

    def test_unlinted_target_eslint_exit_2_and_bad_reports_fail_closed(self):
        ignored = self.copy_tools(ignores='["app/static/js/b.js"]')
        output = self.check("if (ok) y();\n", 2, tools=ignored)
        self.assertIn("did not lint app/static/js/b.js", output)

        broken_cfg = self.copy_tools(config_override="export default 'not-an-array';\n")
        output = self.check("const ok = true;\n", 2, tools=broken_cfg)
        self.assertIn("ESLint gate failed:", output)

        self.script.write_text("const ok = true;\n", encoding="utf-8")
        targets = eslint_gate.get_targets(self.root)
        empty_report = json.dumps([
            {"filePath": str(self.root / p), "messages": []} for p in targets
        ])
        bad_cases = [
            (subprocess.CompletedProcess(["eslint"], 1, empty_report, ""),
             "inconsistent ESLint report"),
            (subprocess.CompletedProcess(["eslint"], 0, "{}", ""),
             "must be a list"),
            (subprocess.CompletedProcess(["eslint"], 0, json.dumps([
                {"filePath": str(self.root / targets[0]),
                 "messages": [{"ruleId": "curly", "severity": 2, "message": "Expected {"}]}
            ]), ""), "inconsistent ESLint report"),
            (subprocess.CompletedProcess(["eslint"], 2, "", "Config boom"),
             "Config boom"),
        ]
        for proc, expected in bad_cases:
            with self.subTest(expected=expected):
                with patch.object(eslint_gate, "get_targets", return_value=targets), \
                        patch.object(eslint_gate.subprocess, "run", return_value=proc):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                        status = eslint_gate.main(self.root)
                self.assertEqual(2, status, output.getvalue())
                self.assertIn(expected, output.getvalue())

    def test_missing_frontend_targets_fail_closed(self):
        (self.root / "app" / "static" / "index.html").unlink()
        output = self.check("const ok = true;\n", 2)
        self.assertIn("not found", output)

    def test_cli_passes_on_repository_head(self):
        result = subprocess.run([sys.executable, str(eslint_gate.APP / "eslint_gate.py")],
                                cwd=eslint_gate.APP, capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("0 findings", result.stdout)


if __name__ == "__main__":
    unittest.main()
