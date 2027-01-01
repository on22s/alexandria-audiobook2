"""Run in the ESLint workflow, which installs the pinned tools/eslint packages.

The general unit jobs install no Node packages. These checks lint synthetic
pages with the real config and real ESLint, in a fresh Git repository.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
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
HTML_HELPERS = """var a, b, c;
function ping() {}
function pong() {}
function poke() {}
function wave() {}
function ring() {}
function done() {}
function next() {}
function y() {}
"""
CLEAN_B = "const ok = true;\n"


class EslintGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True,
                       env=get_isolated_git_environment())
        self.js = self.root / "app" / "static" / "js"
        self.js.mkdir(parents=True)
        (self.js / "a.js").write_text(HTML_HELPERS + SHARED, encoding="utf-8")
        self.script = self.js / "b.js"
        self.write_page()

    def write_page(self, inline="", *, raw_html=None):
        html = raw_html if raw_html is not None else PAGE.format(inline=inline)
        (self.root / "app" / "static" / "index.html").write_text(
            html, encoding="utf-8")

    def check(self, source, expected, **options):
        self.script.write_text(source, encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = eslint_gate.main(self.root, **options)
        self.assertEqual(expected, status, output.getvalue())
        return output.getvalue()

    def copy_tools(
        self,
        *,
        pins=None,
        ignores=None,
        config_override=None,
        include_modules=True,
        include_lock=True,
        lock_override=None,
        dest=None,
    ):
        tools = dest if dest is not None else (self.root / "tools-copy")
        shutil.rmtree(tools, ignore_errors=True)
        tools.mkdir(parents=True)
        if include_modules:
            shutil.copytree(
                eslint_gate.TOOLS / "node_modules",
                tools / "node_modules",
                symlinks=True,
            )
        manifest = json.loads((eslint_gate.TOOLS / "package.json").read_text(encoding="utf-8"))
        if pins is not None:
            manifest["dependencies"] = pins
        (tools / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
        if include_lock:
            if lock_override is None:
                lock_text = (eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8")
            elif isinstance(lock_override, str):
                lock_text = lock_override
            else:
                lock_text = json.dumps(lock_override)
            (tools / "package-lock.json").write_text(lock_text, encoding="utf-8")
        if config_override is not None:
            config = config_override
        else:
            config = (eslint_gate.TOOLS / "eslint.config.mjs").read_text(encoding="utf-8")
            if ignores:
                self.assertEqual(1, config.count("export default ["))
                config = config.replace("export default [", f"export default [{{ ignores: {ignores} }},")
        (tools / "eslint.config.mjs").write_text(config, encoding="utf-8")
        return tools

    @contextlib.contextmanager
    def _replace_manifest(self, path, payload):
        original_mode = stat.S_IMODE(path.stat().st_mode)
        original = path.read_bytes()
        try:
            if payload == "directory":
                path.unlink()
                path.mkdir()
            elif payload == "unreadable":
                path.chmod(0)
            else:
                path.write_bytes(payload)
            yield
        finally:
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
            path.touch(exist_ok=True)
            path.chmod(original_mode)
            path.write_bytes(original)

    @contextlib.contextmanager
    def _park_as_symlink(self, path, tools):
        parked = tools / f".parked-{path.name}"
        self.assertFalse(path.is_symlink(), str(path))
        self.assertFalse(parked.exists(), str(parked))
        is_dir = path.is_dir()
        path.rename(parked)
        try:
            path.symlink_to(parked, target_is_directory=is_dir)
            yield parked
        finally:
            if path.is_symlink():
                path.unlink()
            parked.rename(path)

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

    def test_inline_script_executable_mime_types_are_linted_and_inert_types_ignored(self):
        clean_js = "const ok = true;\nif (ok) { document.title = 'ok'; }\n"
        executable_types = [
            None,
            "",
            "application/ecmascript",
            "application/javascript",
            "application/x-ecmascript",
            "application/x-javascript",
            "text/ecmascript",
            "text/javascript",
            "text/javascript1.0",
            "text/javascript1.1",
            "text/javascript1.2",
            "text/javascript1.3",
            "text/javascript1.4",
            "text/javascript1.5",
            "text/jscript",
            "text/livescript",
            "text/x-ecmascript",
            "text/x-javascript",
            "TEXT/ECMASCRIPT",
            " text/javascript1.5 ; charset=utf-8 ",
            "Text/JScript; charset=UTF-8",
        ]
        for mime in executable_types:
            attr = "" if mime is None else f' type="{mime}"'
            with self.subTest(mime=mime):
                self.write_page(
                    raw_html=(
                        "<!DOCTYPE html><html><body>\n"
                        f"<script{attr}>if (true) console.log('probe');</script>\n"
                        "</body></html>\n"
                    ))
                output = self.check(clean_js, 1)
                self.assertIn("app/static/index.html:2:", output)
                self.assertIn("curly", output)

        inert_cases = [
            ("application/json", '{"if": true}'),
            ("application/ld+json", '{"@context": "https://schema.org"}'),
            ("importmap", '{"imports": {}}'),
            ("speculationrules", '{"prerender": []}'),
            ("text/plain", "if (true) console.log('inert');"),
            ("text/html", "<div>if (true) x();</div>"),
            ("text/template", "if (true) x();"),
            ("text/javascript1.6", "if (true) x();"),
            ("   ", "if (true) x();"),
        ]
        for mime, body in inert_cases:
            with self.subTest(inert=mime):
                self.write_page(
                    raw_html=(
                        "<!DOCTYPE html><html><body>\n"
                        f'<script type="{mime}">{body}</script>\n'
                        "</body></html>\n"
                    ))
                output = self.check(clean_js, 0)
                self.assertIn("ESLint checked 3 files, 0 findings", output)

        # External scripts with src do not execute inline text; HTML comments cannot disable linting.
        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                '<script src="/static/js/a.js">if (true) x();</script>\n'
                "</body></html>\n"
            ))
        self.assertIn("0 findings", self.check(clean_js, 0))

        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                "<!-- eslint-disable -->\n"
                "<script>if (true) console.log('probe');</script>\n"
                "</body></html>\n"
            ))
        self.assertIn("app/static/index.html:3:19: curly", self.check(clean_js, 1))

    def test_script_data_double_escape_preserves_the_whole_body(self):
        self.write_page(raw_html=(
            "<!doctype html>\n<script>\n// <!-- <script> </script> -->\n"
            "if (true) ping();\n</script>"))
        self.assertIn("index.html:4:11: curly", self.check(CLEAN_B, 1))

    def test_inert_and_external_bodies_are_skipped(self):
        for markup in (
            '<script type=" module ">export {}; if (true) ping();</script>',
            '<script src="">if (</script>',
            '<script src>if (</script>',
            '<noscript><script>if (</script></noscript>',
            '<math><script>if (</script></math>',
            '<template><script>if (</script></template>',
        ):
            with self.subTest(markup=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_svg_script_text_and_raw_html_script_text(self):
        self.write_page(raw_html=(
            "<svg><script><![CDATA[if (a < b) { ping(); }]]></script>"
            "<script>if (a &lt; b &amp;&amp; c) { ping(); }</script></svg>"
            '<script src="/static/js/a.js?v=__APP_BUILD__"></script>'))
        self.assertIn("0 findings", self.check(CLEAN_B, 0))

        raw = '<script type="text&#47;javascript">if ("&amp;") ping();</script>'
        self.write_page(raw_html=raw)
        self.assertIn(f"index.html:1:{raw.index('ping') + 1}: curly", self.check(CLEAN_B, 1))

    def test_svg_locations_follow_physical_lines_and_columns(self):
        lines = [
            '<svg><script><![CDATA[if ("&amp;") ping();]]>',
            'if (2 &lt; 3) pong();',
            'if (true)&#10;&#x70;oke();',
            'if ("&#x1F600;&amp;&NotEqualTilde;") <!-- ignored -->wave();',
            'if (a && b) ring();</script></svg><script>if (ok) done();</script>',
        ]
        page = (lines[0] + "\r\n" + lines[1] + "\r" + lines[2] + "\n" + "\r\n".join(lines[3:])
                + '<script src="/static/js/a.js?v=__APP_BUILD__"></script>'
                + '<script src="/static/js/b.js?v=__APP_BUILD__"></script>')
        (self.root / "app/static/index.html").write_bytes(page.encode())
        output = self.check("const ok = true;\n", 1)
        for line, marker in [(1, "ping"), (2, "pong"), (3, "&#x70;"),
                             (4, "wave"), (5, "ring"), (5, "done")]:
            column = lines[line - 1].index(marker) + 1
            self.assertIn(f"index.html:{line}:{column}: curly", output)
        self.assertIn("6 findings", output)

    def test_svg_diagnostic_span_excludes_cdata_markers(self):
        page = ('<svg><script>&#xfeff;if (a &lt; b) <![CDATA[ping();]]></script></svg>'
                '<script src="/static/js/a.js?v=__APP_BUILD__"></script>')
        self.write_page(raw_html=page)
        self.script.write_text(CLEAN_B, encoding="utf-8")
        targets = eslint_gate.get_targets(self.root)
        [(path, message)] = eslint_gate.run_eslint(self.root, targets)
        self.assertEqual(path, "app/static/index.html")
        self.assertEqual(message["ruleId"], "curly")
        self.assertEqual((message["line"], message["endLine"]), (1, 1))
        self.assertEqual(message["column"], page.index("ping") + 1)
        self.assertEqual(message["endColumn"], page.index("]]>") + 1)

    def test_svg_syntax_errors_use_the_original_column(self):
        page = '<svg><script>if (a &lt; b) <![CDATA[const = ;]]></script></svg>'
        self.write_page(raw_html=page)
        output = self.check(CLEAN_B, 2)
        self.assertIn(f"index.html:1:{page.index('const') + 1}: fatal Parsing error", output)

    def test_svg_exclusive_end_precedes_cdata_gap_and_comment(self):
        page = ('<svg><script><![CDATA[if (true) ping();]]><!--between--><![CDATA[next();]]></script></svg>'
                '<script src="/static/js/a.js?v=__APP_BUILD__"></script>')
        self.write_page(raw_html=page)
        [(path, message)] = eslint_gate.run_eslint(self.root, eslint_gate.get_targets(self.root))
        self.assertEqual((path, message["ruleId"]), ("app/static/index.html", "curly"))
        self.assertEqual((message["endLine"], message["endColumn"]), (1, page.index("]]>") + 1))

    def test_svg_external_attributes_ignore_src_and_skip_href(self):
        for markup in (
            '<svg><script src="">if (true) ping();</script></svg>',
            '<svg><script src="/local.js">if (true) ping();</script></svg>',
            '<svg><script foo:href="local.js">if (true) ping();</script></svg>',
            '<script href="/local.js">if (true) ping();</script>',
            '<script xlink:href="/local.js">if (true) ping();</script>',
        ):
            with self.subTest(executable=markup):
                self.write_page(raw_html=markup)
                output = self.check(CLEAN_B, 1)
                self.assertIn(f"index.html:1:{markup.index('ping') + 1}: curly", output)

        for markup in (
            '<svg><script href="local.js">if (</script></svg>',
            '<svg><script href="">if (</script></svg>',
            '<svg><script href>if (</script></svg>',
            '<svg><script xlink:href="local.js">if (</script></svg>',
            '<svg><script xlink:href="">if (</script></svg>',
            '<svg><script type="module" href="local.js">export {</script></svg>',
        ):
            with self.subTest(external=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_declarative_shadow_root_traversal_and_inert_templates(self):
        for markup in (
            '<!doctype html><html><head></head><body><template shadowrootmode="open">'
            '<script>if (true) ping();</script></template></body></html>',
            '<div><template shadowrootmode="open"><script>if (true) ping();</script></template></div>',
            '<section><template shadowrootmode="CLOSED"><script>if (true) ping();</script></template></section>',
            '<p><template shadowrootmode="open"><script>if (true) ping();</script></template></p>',
            '<my-widget><template shadowrootmode="open"><script>if (true) ping();</script></template></my-widget>',
            '<a-!><template shadowrootmode="open"><script>if (true) ping();</script></template></a-!>',
            '<div><template shadowrootmode="open"><article><template shadowrootmode="closed">'
            '<svg><script>if (a &lt; b) ping();</script></svg></template></article></template></div>',
            '<div><template shadowrootmode="foo"><script>if (</script></template>'
            '<template shadowrootmode="open"><script>if (true) ping();</script></template></div>',
        ):
            with self.subTest(attached=markup):
                self.write_page(raw_html=markup)
                output = self.check(CLEAN_B, 1)
                self.assertIn(f"index.html:1:{markup.index('ping') + 1}: curly", output)

        for markup in (
            '<template><script>if (</script></template>',
            '<div><template shadowrootmode="foo"><script>if (</script></template></div>',
            '<div><template shadowrootmode=" open "><script>if (</script></template></div>',
            '<form><template shadowrootmode="open"><script>if (</script></template></form>',
            '<a><template shadowrootmode="open"><script>if (</script></template></a>',
            '<button><template shadowrootmode="open"><script>if (</script></template></button>',
            '<font-face><template shadowrootmode="open"><script>if (</script></template></font-face>',
            '<template><div><template shadowrootmode="open"><script>if (</script></template></div></template>',
            '<svg><foreignObject><template shadowrootmode="open"><script>if (</script></template></foreignObject></svg>',
            '<div><template shadowrootmode="open"><span>ok</span></template>'
            '<template shadowrootmode="open"><script>if (</script></template></div>',
            '<div><template shadowrootmode="open"><template shadowrootmode="closed">'
            '<script>if (</script></template></template></div>',
        ):
            with self.subTest(inert=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_ordinary_template_in_valid_shadow_host_stays_inert(self):
        self.write_page(raw_html="<div><template><script>if (</script></template></div>")
        self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_shadow_hosts_in_customizable_selects(self):
        for mode, markup in (
            ("open", "<select><option><span>{}</span></option></select>"),
            ("closed", "<select><optgroup><div>{}</div></optgroup></select>"),
            ("open", "<select><my-widget>{}</my-widget></select>"),
            ("open", "<table><tr><td><select><option><span>{}</span></option></select></td></tr></table>"),
            ("open", "<select><option><template></template><div>{}</div></option></select>"),
            ("open", "<div><select><option>one</select>{}</div>"),
            ("open", "<div><select><input>{}</div>"),
            ("open", '<div><select><input type="hidden">{}</div>'),
            ("open", "<div><select><select>{}</div>"),
            ("open", "<div><select><option><div><input>{}</div></option></select></div>"),
            ("open", "<div><select><button><input>{}</button></select></div>"),
            ("open", "<div><select><option><button></select>{}</div>"),
            ("open", "<table><tr><td><div><select><input>{}</div></td></tr></table>"),
            ("open", "<div><table><tr><td><select></table>{}</div>"),
            ("open", "<table><tr><td><select><template></template></td><td><div>{}</div></td></tr></table>"),
            ("open", '<table><tr><td><div><template shadowrootmode="open"><select><div><template></template>'
                     '</td>{}</div></select></template></div></td></tr></table>'),
            ("open", '<div><table><select><div><input type="HIDDEN">{}</div></select></table></div>'),
            ("open", '<div><table><tbody><select><div><input type="hidden">{}</div></select></tbody></table></div>'),
            ("open", '<div><table><tr><select><div><input type="hidden">{}</div></select></tr></table></div>'),
            ("open", "<div><select></body><input>{}</div>"),
            ("open", "<div><select></body><select>{}</div>"),
            ("open", "<div><select></body></select>{}</div>"),
        ):
            with self.subTest(attached=markup):
                page = markup.format(f'<template shadowrootmode="{mode}">'
                                     '<script>if (true) ping();</script></template>')
                self.write_page(raw_html=page)
                self.assertIn(f"index.html:1:{page.index('ping') + 1}: curly", self.check(CLEAN_B, 1))

        for markup in (
            '<select><option><span><template>{}</template></span></option></select>',
            '<select><option><template shadowrootmode="open">{}</template></option></select>',
            '<select><optgroup><template shadowrootmode="closed">{}</template></optgroup></select>',
            '<select><template shadowrootmode="open">{}</template></select>',
            '<select><option><span><template shadowrootmode="invalid">{}</template></span></option></select>',
            '<select><option><div><template shadowrootmode="open"></template>'
            '<template shadowrootmode="closed">{}</template></div></option></select>',
            '<div><select><textarea></textarea><template shadowrootmode="open">{}</template></div>',
            '<div><select><keygen><template shadowrootmode="open">{}</template></div>',
            '<div><select><select><select><template shadowrootmode="open">{}</template></div>',
            '<button><select><option><div></select><template shadowrootmode="open">{}</template></button>',
            '<div><select><table><tr><td></select><template shadowrootmode="open">{}</template>'
            '</td></tr></table></select></div>',
            '<div><table><caption><select><div></caption><template shadowrootmode="open">{}</template></table></div>',
            '<div><select><template><input></template><template shadowrootmode="open">{}</template></div>',
            '<div><select><svg><foreignObject><input><template shadowrootmode="open">{}</template>'
            '</foreignObject></svg></div>',
        ):
            with self.subTest(inert=markup):
                self.write_page(raw_html=markup.format("<script>if (</script>"))
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_mime_whitespace_is_ascii_only(self):
        for markup in (
            '<script type="&#160;text/javascript">if (</script>',
            '<script type="text/javascript&#160;">if (</script>',
            '<script type="\u2003text/javascript">if (</script>',
            '<script type="\x0btext/javascript">if (</script>',
        ):
            with self.subTest(inert=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

        ascii_padded = '<script type="\t\f text/javascript\t\f ; charset=utf-8">if (true) ping();</script>'
        self.write_page(raw_html=ascii_padded)
        output = self.check(CLEAN_B, 1)
        self.assertIn(f"index.html:1:{ascii_padded.index('ping') + 1}: curly", output)

    def test_html_language_attribute_fallback(self):
        for markup in (
            '<script language="">if (true) ping();</script>',
            '<script language="javascript">if (true) ping();</script>',
            '<script language="JavaScript1.5">if (true) ping();</script>',
            '<script language="ecmascript">if (true) ping();</script>',
            '<script language="jscript">if (true) ping();</script>',
            '<script language="livescript">if (true) ping();</script>',
            '<script language="x-javascript">if (true) ping();</script>',
            '<script language="x-ecmascript">if (true) ping();</script>',
            '<script language="vbscript" type="">if (true) ping();</script>',
            '<svg><script language="vbscript">if (true) ping();</script></svg>',
        ):
            with self.subTest(executable=markup):
                self.write_page(raw_html=markup)
                output = self.check(CLEAN_B, 1)
                self.assertIn(f"index.html:1:{markup.index('ping') + 1}: curly", output)

        for markup in (
            '<script language="vbscript">if (</script>',
            '<script language="python">if (</script>',
            '<script language="javascript1.6">if (</script>',
            '<script language=" javascript">if (</script>',
            '<script language="javascript ">if (</script>',
            '<script language="javascript; charset=utf-8">if (</script>',
            '<script language=" ">if (</script>',
            '<script language="javascript" type="text/plain">if (</script>',
        ):
            with self.subTest(inert=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(CLEAN_B, 0))

    def test_inline_module_scripts_parse_as_module_alongside_classic_scripts(self):
        clean_js = "const ok = true;\nif (ok) { document.title = 'ok'; }\n"
        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                "<script>\n"
                "function classicNonStrict(a, a) { if (a) { return a; } }\n"
                "</script>\n"
                '<script type="module">\n'
                'export {}; if (true) { console.log("probe"); }\n'
                "</script>\n"
                "</body></html>\n"
            ))
        output = self.check(clean_js, 1)
        self.assertIn("app/static/index.html:3:30: no-redeclare", output)
        self.assertNotIn("fatal", output)
        self.assertNotIn("curly", output)
        self.assertIn("ESLint checked 3 files, 1 findings", output)

        for mod_type in ("module", "MODULE"):
            with self.subTest(mod_type=mod_type):
                self.write_page(
                    raw_html=(
                        "<!DOCTYPE html><html><body>\n"
                        f'<script type="{mod_type}">export {{}}; if (true) console.log(1);</script>\n'
                        "</body></html>\n"
                    ))
                output = self.check(clean_js, 1)
                self.assertIn("app/static/index.html:2:", output)
                self.assertIn("curly", output)

        # Classic inline scripts still parse as sourceType "script" (export is a fatal parse error).
        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                "<script>export {};</script>\n"
                "</body></html>\n"
            ))
        output = self.check(clean_js, 2)
        self.assertIn("app/static/index.html:2:9: fatal Parsing error", output)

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

    def test_inline_disable_directive_prints_once_and_deduplicates_reports(self):
        clean_js = "const ok = true;\nif (ok) { document.title = 'ok'; }\n"
        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                "<script>\n"
                '/* eslint curly: "off" */\n'
                'if (true) { console.log("probe"); }\n'
                "</script>\n"
                "</body></html>\n"
            ))
        output = self.check(clean_js, 1)
        diagnostic_lines = [line for line in output.splitlines() if "noInlineConfig" in line]
        self.assertEqual(1, len(diagnostic_lines), output)
        self.assertIn("app/static/index.html:3:1: eslint", diagnostic_lines[0])
        self.assertIn("ESLint checked 3 files, 1 findings", output)

        # Direct deduplication proof in eslint_gate even if ESLint emits duplicate entries.
        self.script.write_text(clean_js, encoding="utf-8")
        targets = eslint_gate.get_targets(self.root)
        dup_msg = {
            "ruleId": None,
            "severity": 1,
            "line": 3,
            "column": 1,
            "message": "'/* eslint curly: \"off\" */' has no effect because you have 'noInlineConfig' setting in your config.",
        }
        other_col_msg = {**dup_msg, "column": 12}
        report = [
            {"filePath": str(self.root / p),
             "messages": [dup_msg, dict(dup_msg), other_col_msg] if p == "app/static/index.html" else []}
            for p in targets
        ]
        proc = subprocess.CompletedProcess(["eslint"], 0, json.dumps(report), "")
        with patch.object(eslint_gate, "get_targets", return_value=targets), \
                patch.object(eslint_gate.subprocess, "run", return_value=proc):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                status = eslint_gate.main(self.root)
        self.assertEqual(1, status, buf.getvalue())
        self.assertEqual(1, buf.getvalue().count("app/static/index.html:3:1: eslint"), buf.getvalue())
        self.assertEqual(1, buf.getvalue().count("app/static/index.html:3:12: eslint"), buf.getvalue())
        self.assertIn("ESLint checked 3 files, 2 findings", buf.getvalue())

    def test_parse_errors_fail_closed(self):
        output = self.check("if (\n", 2)
        self.assertIn("app/static/js/b.js:2:1: fatal Parsing error", output)
        self.write_page(inline="if (")
        output = self.check("const ok = true;\n", 2)
        self.assertIn("app/static/index.html:", output)
        self.assertIn("fatal Parsing error", output)
        # Fatal parse error in an inline module also exits 2.
        self.write_page(
            raw_html='<!DOCTYPE html><html><body><script type="module">export {</script></body></html>\n')
        output = self.check("const ok = true;\n", 2)
        self.assertIn("app/static/index.html:1:58: fatal Parsing error", output)
        # A fatal parse error mixed with a curly violation prints both and still exits 2.
        output = self.check("if (ok) y();\n", 2)
        self.assertIn("app/static/js/b.js:1:9: curly", output)
        self.assertIn("app/static/index.html:1:58: fatal Parsing error", output)

    def test_missing_eslint_binary_and_node_fail_closed(self):
        empty = self.copy_tools(include_modules=False)
        output = self.check("const ok = true;\n", 2, tools=empty)
        self.assertIn("eslint is not installed", output)
        self.assertIn("node_modules/eslint/package.json", output)
        self.assertIn(eslint_gate.INSTALL, output)

        no_bin = self.copy_tools(include_modules=False)
        manifest = json.loads((eslint_gate.TOOLS / "package.json").read_text(encoding="utf-8"))
        for name, version in manifest["dependencies"].items():
            pkg = no_bin / "node_modules" / name / "package.json"
            pkg.parent.mkdir(parents=True)
            pkg.write_text(json.dumps({"version": version}), encoding="utf-8")
        output = self.check("const ok = true;\n", 2, tools=no_bin)
        self.assertIn("ESLint executable is missing", output)
        self.assertIn(eslint_gate.INSTALL, output)

        with patch.object(eslint_gate.shutil, "which", return_value=None):
            output = self.check("const ok = true;\n", 2)
        self.assertIn("node is not on PATH", output)
        self.assertIn(eslint_gate.INSTALL, output)

    def test_version_mismatches_and_missing_pins_fail_closed(self):
        tools = self.copy_tools()
        self.check("const ok = true;\n", 0, tools=tools)
        manifest_path = tools / "package.json"
        base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pins = {"eslint": "10.17.0", "parse5": "8.1.1", "entities": "9.0.0", "acorn": "8.19.2"}
        for name, version in pins.items():
            with self.subTest(package=name):
                manifest_path.write_text(
                    json.dumps({**base_manifest, "dependencies": {**pins, name: "0.0.0"}}),
                    encoding="utf-8",
                )
                output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(f"Required version: {name} 0.0.0, installed {version}", output)
                self.assertIn(f"node_modules/{name}/package.json", output)
                self.assertIn(eslint_gate.INSTALL, output)

                manifest_path.write_text(
                    json.dumps({**base_manifest, "dependencies": {k: v for k, v in pins.items() if k != name}}),
                    encoding="utf-8",
                )
                self.assertIn(f"must pin {name}", self.check(CLEAN_B, 2, tools=tools))

                manifest_path.write_text(
                    json.dumps({**base_manifest, "dependencies": {**pins, name: ""}}),
                    encoding="utf-8",
                )
                self.assertIn(f"must pin {name}", self.check(CLEAN_B, 2, tools=tools))

        manifest_path.write_text("[]", encoding="utf-8")
        output = self.check(CLEAN_B, 2, tools=tools)
        self.assertIn("must contain a JSON object", output)
        self.assertIn("Restore", output)
        self.assertIn(eslint_gate.INSTALL, output)

    def test_package_lock_validation_fails_closed_with_installed_modules(self):
        tools = self.copy_tools()
        lock_path = tools / "package-lock.json"
        base_lock = json.loads(lock_path.read_text(encoding="utf-8"))

        lock_path.unlink()
        output = self.check(CLEAN_B, 2, tools=tools)
        self.assertIn("package-lock.json", output)
        self.assertIn("Restore", output)
        self.assertIn(eslint_gate.INSTALL, output)

        lock_path.write_text("{not valid json", encoding="utf-8")
        output = self.check(CLEAN_B, 2, tools=tools)
        self.assertIn("ESLint gate failed:", output)
        self.assertIn("Restore", output)
        self.assertIn(eslint_gate.INSTALL, output)

        for label, bad_lock, expected in (
            ("not_object", "[]", "must contain a packages object"),
            ("missing_packages", {}, "must contain a packages object"),
            ("missing_root_deps", {"packages": {}}, "must declare root dependencies"),
        ):
            with self.subTest(case=label):
                lock_path.write_text(
                    bad_lock if isinstance(bad_lock, str) else json.dumps(bad_lock),
                    encoding="utf-8",
                )
                output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(expected, output)
                self.assertIn("Restore", output)
                self.assertIn(eslint_gate.INSTALL, output)

        pins = {"eslint": "10.17.0", "parse5": "8.1.1", "entities": "9.0.0", "acorn": "8.19.2"}
        for name, version in pins.items():
            with self.subTest(locked_version_mismatch=name):
                altered = json.loads(json.dumps(base_lock))
                altered["packages"][f"node_modules/{name}"]["version"] = "0.0.0"
                lock_path.write_text(json.dumps(altered), encoding="utf-8")
                output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(f"locks {name} 0.0.0, expected {version}", output)

            with self.subTest(locked_entry_missing=name):
                altered = json.loads(json.dumps(base_lock))
                del altered["packages"][f"node_modules/{name}"]
                lock_path.write_text(json.dumps(altered), encoding="utf-8")
                output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(f"locks {name} None, expected {version}", output)

            with self.subTest(root_dep_mismatch=name):
                altered = json.loads(json.dumps(base_lock))
                altered["packages"][""]["dependencies"][name] = "0.0.0"
                lock_path.write_text(json.dumps(altered), encoding="utf-8")
                output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(f"root pin for {name} is 0.0.0, expected {version}", output)
                self.assertIn("Restore the tracked manifest file in tools/eslint", output)
                self.assertIn(eslint_gate.INSTALL, output)

    def test_truncated_lock_fails_with_installed_modules(self):
        tools = self.copy_tools()
        lock_path = tools / "package-lock.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        packages = lock["packages"]
        direct = {f"node_modules/{name}" for name in packages[""]["dependencies"]}
        lock["packages"] = {key: packages[key] for key in direct | {""}}
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        self.assertTrue((tools / "node_modules/eslint/bin/eslint.js").is_file())
        self.assertIn("package-lock.json", self.check(CLEAN_B, 2, tools=tools))

        lock["packages"] = packages
        packages[""]["dependencies"]["missing-root-package"] = "1"
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        self.assertIn("missing-root-package", self.check(CLEAN_B, 2, tools=tools))

    def test_installed_transitive_package_versions_match_lock(self):
        tools = self.copy_tools()
        lock_path = tools / "package-lock.json"
        base_lock_text = lock_path.read_text(encoding="utf-8")
        base_lock = json.loads(base_lock_text)
        uri_version = base_lock["packages"]["node_modules/uri-js"]["version"]

        bad_lock = json.loads(base_lock_text)
        bad_lock["packages"]["node_modules/uri-js"]["version"] = "0.0.0"
        lock_path.write_text(json.dumps(bad_lock), encoding="utf-8")
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn(f"Required version: node_modules/uri-js 0.0.0, installed {uri_version}", output)
            self.assertIn("node_modules/uri-js/package.json", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            lock_path.write_text(base_lock_text, encoding="utf-8")

        uri_dir = tools / "node_modules" / "uri-js"
        parked = tools / ".parked-missing-uri-js"
        uri_dir.rename(parked)
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("node_modules/uri-js is not installed", output)
            self.assertIn("node_modules/uri-js/package.json", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            parked.rename(uri_dir)

        pkg_json = uri_dir / "package.json"
        for manifest_body, expected in (
            (json.dumps({"version": "9.9.9"}),
             f"Required version: node_modules/uri-js {uri_version}, installed 9.9.9"),
            ("[]", f"Required version: node_modules/uri-js {uri_version}, installed None"),
        ):
            with self.subTest(manifest_body=manifest_body):
                with self._replace_manifest(pkg_json, manifest_body.encode("utf-8")):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(expected, output)
                self.assertIn("node_modules/uri-js/package.json", output)
                self.assertIn(eslint_gate.INSTALL, output)

    def test_malformed_and_unreadable_package_manifests_report_path_and_repair_command(self):
        tools = self.copy_tools()
        lock = json.loads((tools / "package-lock.json").read_text(encoding="utf-8"))
        uri_version = lock["packages"]["node_modules/uri-js"]["version"]
        hookified_version = lock["packages"]["node_modules/qified/node_modules/hookified"]["version"]

        # Direct, transitive, and locked nested dependencies: all malformed, structural,
        # directory, and symlink manifest defects must emit exit 2, exact package.json path,
        # and the full repair command.
        for pkg, label, version in (
            ("eslint", "eslint", "10.17.0"),
            ("uri-js", "node_modules/uri-js", uri_version),
            ("qified/node_modules/hookified", "node_modules/qified/node_modules/hookified", hookified_version),
        ):
            pkg_json = tools / "node_modules" / pkg / "package.json"
            rel_manifest = f"node_modules/{pkg}/package.json"
            for case, payload, expected in (
                ("invalid_json", b"{not valid json", "is not valid JSON"),
                ("non_utf8", b"\xff\xfe{\"version\":\"1\"}", "is not valid UTF-8"),
                ("array_json", b"[]", "must contain a JSON object"),
                ("null_json", b"null", "must contain a JSON object"),
                ("empty_object", b"{}", f"Required version: {label} {version}, installed None"),
                ("missing_version", b'{"name":"sample"}', f"Required version: {label} {version}, installed None"),
                ("numeric_version", b'{"version":42}', f"Required version: {label} {version}, installed 42"),
                ("wrong_version", b'{"version":"9.9.9"}', f"Required version: {label} {version}, installed 9.9.9"),
                ("directory", "directory", "expected a file, found a directory"),
            ):
                with self.subTest(pkg=pkg, case=case):
                    with self._replace_manifest(pkg_json, payload):
                        output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn(rel_manifest, output)
                    self.assertIn(expected, output)
                    self.assertIn(eslint_gate.INSTALL, output)
                    self.assertNotIn("Traceback (most recent call last)", output)

            with self.subTest(pkg=pkg, case="symlink_manifest"):
                with self._park_as_symlink(pkg_json, tools):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(rel_manifest, output)
                self.assertIn("symlink", output)
                self.assertIn(eslint_gate.INSTALL, output)
                self.assertNotIn("Traceback (most recent call last)", output)

        # Unreadable installed manifest (read_text, is_file, and is_symlink OSError paths).
        target_pj = tools / "node_modules" / "uri-js" / "package.json"
        orig_read_text = Path.read_text
        orig_is_file = Path.is_file
        orig_is_symlink = Path.is_symlink

        def fail_read(path_self, *args, **kwargs):
            if path_self == target_pj:
                raise PermissionError(13, "denied", str(path_self))
            return orig_read_text(path_self, *args, **kwargs)

        def fail_is_file(path_self):
            if path_self == target_pj:
                raise PermissionError(13, "denied", str(path_self))
            return orig_is_file(path_self)

        def fail_is_symlink(path_self):
            if path_self == target_pj:
                raise PermissionError(13, "denied", str(path_self))
            return orig_is_symlink(path_self)

        for label, attr, side_effect in (
            ("read_text", "read_text", fail_read),
            ("is_file", "is_file", fail_is_file),
            ("is_symlink", "is_symlink", fail_is_symlink),
        ):
            with self.subTest(unreadable=label):
                with patch.object(Path, attr, side_effect):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn("cannot read", output)
                self.assertIn("node_modules/uri-js/package.json", output)
                self.assertIn(eslint_gate.INSTALL, output)

        # Root package.json and package-lock.json: all 6 failure modes emit exit 2,
        # manifest path, restore guidance, and full repair command with zero tracebacks.
        root_cases = {
            "package.json": (
                ("invalid_json", b"{bad", "is not valid JSON"),
                ("non_utf8", b"\xff\xfe", "is not valid UTF-8"),
                ("non_object", b"[]", "must contain a JSON object"),
                ("invalid_shape", b"{}", "must pin eslint in dependencies"),
                ("directory", "directory", "cannot read"),
            ),
            "package-lock.json": (
                ("invalid_json", b"{bad", "is not valid JSON"),
                ("non_utf8", b"\xff\xfe", "is not valid UTF-8"),
                ("non_object", b"[]", "must contain a packages object"),
                ("invalid_shape", b"{}", "must contain a packages object"),
                ("directory", "directory", "cannot read"),
            ),
        }
        for fname, cases in root_cases.items():
            target = tools / fname
            for case, payload, expected in cases:
                with self.subTest(root_file=fname, case=case):
                    with self._replace_manifest(target, payload):
                        output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn(str(target), output)
                    self.assertIn(expected, output)
                    self.assertIn("Restore", output)
                    self.assertIn(eslint_gate.INSTALL, output)
                    self.assertNotIn("Traceback (most recent call last)", output)

            with self.subTest(root_file=fname, case="unreadable"):
                def fail_root_read(path_self, *args, _target=target, **kwargs):
                    if path_self == _target:
                        raise PermissionError(13, "denied", str(path_self))
                    return orig_read_text(path_self, *args, **kwargs)

                with patch.object(Path, "read_text", fail_root_read):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(str(target), output)
                self.assertIn("cannot read", output)
                self.assertIn("Restore", output)
                self.assertIn(eslint_gate.INSTALL, output)
                self.assertNotIn("Traceback (most recent call last)", output)

        self.assertIn("0 findings", self.check(CLEAN_B, 0, tools=tools))

    def test_unexpected_and_shadowing_node_modules_fail_with_path_and_repair_command(self):
        tools = self.copy_tools()
        nm = tools / "node_modules"

        # Clean install with legitimate nested packages, .bin symlinks, .package-lock.json,
        # and nested .bin (with a symlink inside) passes.
        qnm_bin = nm / "qified" / "node_modules" / ".bin"
        qnm_bin.mkdir()
        (qnm_bin / "hookified-bin").symlink_to("../hookified/package.json")
        try:
            self.assertIn("0 findings", self.check(CLEAN_B, 0, tools=tools))
        finally:
            shutil.rmtree(qnm_bin)

        uri_version = json.loads(
            (tools / "package-lock.json").read_text(encoding="utf-8")
        )["packages"]["node_modules/uri-js"]["version"]

        # Stale, matching, malformed, scoped, empty, .bin, and symlink nested shadows under ajv.
        ajv_nm = nm / "ajv" / "node_modules"
        ajv_cases = [
            ("stale_uri", "uri-js/package.json", json.dumps({"version": "4.2.2"}),
             "ajv/node_modules/uri-js"),
            ("same_version_uri", "uri-js/package.json", json.dumps({"version": uri_version}),
             "ajv/node_modules/uri-js"),
            ("bad_json_uri", "uri-js/package.json", "{bad", "ajv/node_modules/uri-js"),
            ("scoped_pkg", "@scope/pkg/package.json", json.dumps({"version": "0.1.0"}),
             "ajv/node_modules/@scope/pkg"),
            ("scoped_locked_name", "@eslint-community/eslint-utils/package.json",
             json.dumps({"version": "4.10.1"}), "ajv/node_modules/@eslint-community/eslint-utils"),
            ("scope_file", "@file", "not a dir", "ajv/node_modules/@file"),
            ("bin_dir", ".bin/fake", "", "ajv/node_modules/.bin"),
        ]
        for label, rel, body, expected_path in ajv_cases:
            with self.subTest(case=label):
                dest = ajv_nm / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dest.write_text(body, encoding="utf-8")
                    output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn(expected_path, output)
                    self.assertIn(eslint_gate.INSTALL, output)
                finally:
                    shutil.rmtree(ajv_nm)

        for label, setup in (
            ("empty_scope", lambda p: (p / "@empty-scope").mkdir(parents=True)),
            ("empty_nm", lambda p: p.mkdir(parents=True)),
            ("broken_symlink_nm", lambda p: p.symlink_to(self.root / "missing-target")),
            ("dir_symlink_nm", lambda p: p.symlink_to(self.root, target_is_directory=True)),
        ):
            with self.subTest(case=label):
                try:
                    setup(ajv_nm)
                    output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn("ajv/node_modules", output)
                    self.assertIn(eslint_gate.INSTALL, output)
                finally:
                    if ajv_nm.is_symlink():
                        ajv_nm.unlink()
                    elif ajv_nm.exists():
                        shutil.rmtree(ajv_nm)

        # Deep subpath nested node_modules inside a package.
        deep_nm = nm / "ajv" / "lib" / "node_modules"
        deep_pkg = deep_nm / "uri-js" / "package.json"
        deep_pkg.parent.mkdir(parents=True)
        try:
            deep_pkg.write_text(json.dumps({"version": "4.2.2"}), encoding="utf-8")
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("ajv/lib/node_modules", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            shutil.rmtree(deep_nm)

        # Extra nested package (or empty scope) alongside a legitimate locked nested package.
        qnm = nm / "qified" / "node_modules"
        for label, rel in (("unscoped", "uri-js"), ("scoped", "@scope/shadow")):
            with self.subTest(beside_legit=label):
                extra = qnm / rel / "package.json"
                extra.parent.mkdir(parents=True)
                try:
                    extra.write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
                    output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn(f"qified/node_modules/{rel}", output)
                    self.assertIn(eslint_gate.INSTALL, output)
                finally:
                    shutil.rmtree(qnm / rel.split("/", 1)[0])

        empty_qscope = qnm / "@empty-scope"
        empty_qscope.mkdir()
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("qified/node_modules/@empty-scope", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            empty_qscope.rmdir()

        # Depth-3 nested package inside a legitimate nested package.
        depth3_nm = qnm / "hookified" / "node_modules"
        extra3 = depth3_nm / "extra" / "package.json"
        extra3.parent.mkdir(parents=True)
        try:
            extra3.write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("qified/node_modules/hookified/node_modules/extra", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            shutil.rmtree(depth3_nm)

        # Unexpected top-level package, scoped package, hidden entry, empty scope,
        # regular file directly under node_modules, and unlisted symlink.
        for label, rel, cleanup_rel in (
            ("extra_root", "extra-pkg/package.json", "extra-pkg"),
            ("extra_scoped_root", "@eslint/extra-pkg/package.json", "@eslint/extra-pkg"),
            ("extra_dot_root", ".staging/package.json", ".staging"),
        ):
            with self.subTest(root_extra=label):
                extra = nm / rel
                extra.parent.mkdir(parents=True)
                try:
                    extra.write_text(json.dumps({"version": "1.0.0"}), encoding="utf-8")
                    output = self.check(CLEAN_B, 2, tools=tools)
                    self.assertIn(f"node_modules/{cleanup_rel}", output)
                    self.assertIn(eslint_gate.INSTALL, output)
                finally:
                    shutil.rmtree(nm / cleanup_rel)

        empty_scope_root = nm / "@empty-scope"
        empty_scope_root.mkdir()
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("node_modules/@empty-scope", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            empty_scope_root.rmdir()

        extra_regular_file = nm / "unexpected-extra.txt"
        extra_regular_file.write_text("stray file", encoding="utf-8")
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("node_modules/unexpected-extra.txt", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            extra_regular_file.unlink()

        unlisted_link = nm / "external-probe"
        unlisted_link.symlink_to(self.root, target_is_directory=True)
        try:
            output = self.check(CLEAN_B, 2, tools=tools)
            self.assertIn("node_modules/external-probe", output)
            self.assertIn(eslint_gate.INSTALL, output)
        finally:
            unlisted_link.unlink()

        # Symlinks at locked node_modules, top-level package, scope, scoped package,
        # nested node_modules, and nested package locations must all fail closed.
        for label, target, expected_sub in (
            ("root_node_modules", nm, "node_modules"),
            ("locked_top_pkg", nm / "uri-js", "node_modules/uri-js"),
            ("locked_scope", nm / "@eslint", "node_modules/@eslint"),
            ("locked_scoped_pkg", nm / "@eslint" / "core", "node_modules/@eslint/core"),
            ("locked_nested_nm", nm / "qified" / "node_modules", "node_modules/qified/node_modules"),
            ("locked_nested_pkg", nm / "qified" / "node_modules" / "hookified",
             "node_modules/qified/node_modules/hookified"),
        ):
            with self.subTest(locked_symlink=label):
                with self._park_as_symlink(target, tools):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn(expected_sub, output)
                self.assertIn("symlink", output)
                self.assertIn(eslint_gate.INSTALL, output)
                self.assertNotIn("Traceback (most recent call last)", output)

        # OSError while inspecting node_modules, a scope dir, or walking a package.
        orig_iterdir = Path.iterdir
        orig_is_dir = Path.is_dir
        orig_walk = eslint_gate.os.walk

        def fail_nm_iterdir(path_self):
            if path_self == nm:
                raise PermissionError(13, "denied", str(path_self))
            return orig_iterdir(path_self)

        def fail_scope_is_dir(path_self):
            if path_self == nm / "@eslint":
                raise PermissionError(13, "denied", str(path_self))
            return orig_is_dir(path_self)

        def fail_scope_iterdir(path_self):
            if path_self == nm / "@eslint":
                raise PermissionError(13, "denied", str(path_self))
            return orig_iterdir(path_self)

        def fail_walk(top, followlinks=False, onerror=None):
            if Path(top) == nm / "ajv" and onerror is not None:
                onerror(PermissionError(13, "denied", top))
            return orig_walk(top, followlinks=followlinks, onerror=onerror)

        for label, target_obj, attr, side_effect, expected_sub in (
            ("nm_iterdir", Path, "iterdir", fail_nm_iterdir, "node_modules"),
            ("scope_is_dir", Path, "is_dir", fail_scope_is_dir, "@eslint"),
            ("scope_iterdir", Path, "iterdir", fail_scope_iterdir, "@eslint"),
            ("pkg_walk", eslint_gate.os, "walk", fail_walk, "node_modules/ajv"),
        ):
            with self.subTest(inspect_error=label):
                with patch.object(target_obj, attr, side_effect):
                    output = self.check(CLEAN_B, 2, tools=tools)
                self.assertIn("cannot inspect", output)
                self.assertIn(expected_sub, output)
                self.assertIn(eslint_gate.INSTALL, output)

        self.assertIn("0 findings", self.check(CLEAN_B, 0, tools=tools))

    def _prepare_cli(self):
        self.script.write_text(CLEAN_B, encoding="utf-8")
        tools = self.copy_tools(dest=self.root / "tools" / "eslint")
        cli = self.root / "app" / "eslint_gate.py"
        shutil.copyfile(eslint_gate.__file__, cli)

        def run_cli():
            result = subprocess.run(
                [sys.executable, str(cli)], cwd=self.root, capture_output=True, text=True,
                env={**os.environ, "PYTHONINTMAXSTRDIGITS": "4300"},
            )
            return result.returncode, result.stdout + result.stderr

        return tools, run_cli

    def test_cli_manifest_parser_errors_and_root_pin_repair(self):
        tools, run_cli = self._prepare_cli()
        nm = tools / "node_modules"
        lock_path = tools / "package-lock.json"
        install = "npm --prefix tools/eslint ci --ignore-scripts --no-audit --no-fund"
        restore = "Restore the tracked manifest file in tools/eslint"
        for manifest in (
            tools / "package.json", lock_path, nm / "eslint/package.json",
            nm / "uri-js/package.json", nm / "qified/node_modules/hookified/package.json",
        ):
            # Keep the real pins intact so accepting a bad token can produce a false pass.
            original = manifest.read_bytes().rstrip()
            self.assertTrue(original.endswith(b"}"))
            for case, token in (
                ("zero", b"0"), ("NaN", b"NaN"), ("Infinity", b"Infinity"),
                ("-Infinity", b"-Infinity"), ("deep", b"[" * 200000 + b"]" * 200000),
                ("integer", b"1" + b"0" * 5000),
            ):
                with self.subTest(manifest=manifest, case=case):
                    payload = original[:-1] + b',"probe":' + token + b'}'
                    with self._replace_manifest(manifest, payload):
                        rc, out = run_cli()
                    if case == "zero":
                        self.assertEqual(0, rc, out)
                        self.assertIn("ESLint checked 3 files, 0 findings", out)
                        continue
                    self.assertEqual(2, rc, out)
                    self.assertIn(f"{manifest} is not valid JSON", out)
                    if case in ("NaN", "Infinity", "-Infinity"):
                        self.assertIn(f"Invalid JSON constant: {case}", out)
                    if manifest.parent == tools:
                        self.assertIn(restore, out)
                    self.assertIn(install, out)
                    self.assertNotIn("Traceback", out)

        lock = json.loads(lock_path.read_bytes())
        lock["packages"][""]["dependencies"]["eslint"] = "0.0.0"
        with self._replace_manifest(lock_path, json.dumps(lock).encode()):
            rc, out = run_cli()
        self.assertEqual(2, rc, out)
        self.assertIn(f"{lock_path} root pin for eslint is 0.0.0", out)
        self.assertIn(restore, out)
        self.assertIn(install, out)

    def test_cli_names_broken_locked_links_before_reading_manifests(self):
        tools, run_cli = self._prepare_cli()
        nm = tools / "node_modules"
        for link, destination in (
            (nm / "eslint", "missing"), (nm / "uri-js", "missing"),
            (nm / "qified/node_modules/hookified", "missing"),
            (nm / "@eslint", "@eslint"), (nm / "@eslint/core", "core"),
            (nm, "node_modules"), (nm / "qified/node_modules", "node_modules"),
        ):
            with self.subTest(link=link):
                with self._park_as_symlink(link, tools):
                    link.unlink()
                    link.symlink_to(destination, target_is_directory=True)
                    rc, out = run_cli()
                self.assertEqual(2, rc, out)
                self.assertIn("symlink", out)
                self.assertTrue(out.splitlines()[0].endswith(f": {link}"), out)
                self.assertIn(eslint_gate.INSTALL, out)
                self.assertNotIn("Traceback", out)

    def test_cli_refusals_for_symlinks_manifests_and_extra_files(self):
        tools, run_cli = self._prepare_cli()
        nm = tools / "node_modules"
        rc, out = run_cli()
        self.assertEqual(0, rc, out)
        self.assertIn("ESLint checked 3 files, 0 findings", out)

        # Locked symlink escapes: top-level package, scope, nested package, and manifest.
        for label, target, expected_rel in (
            ("locked_top_pkg", nm / "uri-js", "tools/eslint/node_modules/uri-js"),
            ("locked_scope", nm / "@eslint", "tools/eslint/node_modules/@eslint"),
            ("locked_nested_pkg", nm / "qified" / "node_modules" / "hookified",
             "tools/eslint/node_modules/qified/node_modules/hookified"),
            ("locked_manifest", nm / "uri-js" / "package.json",
             "tools/eslint/node_modules/uri-js/package.json"),
        ):
            with self.subTest(cli_symlink=label):
                with self._park_as_symlink(target, tools):
                    rc, out = run_cli()
                self.assertEqual(2, rc, out)
                self.assertIn(expected_rel, out)
                self.assertIn(eslint_gate.INSTALL, out)
                self.assertNotIn("Traceback (most recent call last)", out)

        # Installed manifest refusals must include exact package.json path on CLI.
        for pkg in ("eslint", "uri-js", "qified/node_modules/hookified"):
            manifest = nm / pkg / "package.json"
            expected_rel = f"tools/eslint/node_modules/{pkg}/package.json"
            for case, payload in (
                ("directory", "directory"),
                ("empty", b"{}"),
                ("missing_version", b'{"name":"sample"}'),
                ("numeric_version", b'{"version":42}'),
            ):
                with self.subTest(cli_installed=pkg, case=case):
                    with self._replace_manifest(manifest, payload):
                        rc, out = run_cli()
                    self.assertEqual(2, rc, out)
                    self.assertIn(expected_rel, out)
                    self.assertIn(eslint_gate.INSTALL, out)
                    self.assertNotIn("Traceback (most recent call last)", out)

        # Tracked root manifest refusals: all 6 failure modes on both files via CLI.
        root_payloads = [
            ("json", b"{oops"),
            ("utf8", b"\xff"),
            ("non_object", b"[]"),
            ("invalid_shape", b"{}"),
            ("directory", "directory"),
        ]
        if getattr(os, "geteuid", lambda: 1)() != 0:
            root_payloads.append(("unreadable", "unreadable"))
        for fname in ("package.json", "package-lock.json"):
            manifest = tools / fname
            expected_rel = f"tools/eslint/{fname}"
            for case, payload in root_payloads:
                with self.subTest(cli_root=fname, case=case):
                    with self._replace_manifest(manifest, payload):
                        rc, out = run_cli()
                    self.assertEqual(2, rc, out)
                    self.assertIn(expected_rel, out)
                    self.assertIn("Restore", out)
                    self.assertIn(eslint_gate.INSTALL, out)
                    self.assertNotIn("Traceback (most recent call last)", out)

        # Unexpected regular file directly under node_modules via CLI.
        stray = nm / "unexpected-regular.txt"
        stray.write_text("stray", encoding="utf-8")
        try:
            rc, out = run_cli()
        finally:
            stray.unlink()
        self.assertEqual(2, rc, out)
        self.assertIn("tools/eslint/node_modules/unexpected-regular.txt", out)
        self.assertIn(eslint_gate.INSTALL, out)
        self.assertNotIn("Traceback (most recent call last)", out)

        rc, out = run_cli()
        self.assertEqual(0, rc, out)
        self.assertIn("ESLint checked 3 files, 0 findings", out)

    def test_nested_and_hoisted_lock_dependencies(self):
        lock = json.loads((eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8"))
        packages = lock["packages"]
        parent = "node_modules/eslint"
        child = f"{parent}/node_modules/@fixture/child"
        leaf = f"{parent}/node_modules/leaf"
        packages[parent]["dependencies"]["@fixture/child"] = "1"
        packages[child] = {"version": "1", "dependencies": {"leaf": "1", "eslint": "*"}}
        packages[leaf] = {"version": "1"}
        nested_tools = self.copy_tools(lock_override=lock)
        for rel in (child, leaf):
            pkg = nested_tools / rel / "package.json"
            pkg.parent.mkdir(parents=True)
            pkg.write_text(json.dumps({"version": "1"}), encoding="utf-8")
        self.assertIn("0 findings", self.check(CLEAN_B, 0, tools=nested_tools))

        del packages[leaf]
        (nested_tools / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
        self.assertIn("leaf", self.check(CLEAN_B, 2, tools=nested_tools))
        # A malformed nearer entry must produce CLI exit 2 even with a valid fallback.
        packages["node_modules/leaf"] = {"version": "1"}
        tools = self.root / "tools" / "eslint"
        tools.parent.mkdir()
        nested_tools.rename(tools)
        cli = self.root / "app" / "eslint_gate.py"
        shutil.copyfile(eslint_gate.__file__, cli)
        for invalid in (None, {}, {"version": ""}, {"version": " "}, {"version": 1},
                        {"version": "1", "dependencies": []}):
            with self.subTest(nearest=invalid):
                packages[leaf] = invalid
                (tools / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
                result = subprocess.run([sys.executable, str(cli)], cwd=self.root, capture_output=True, text=True)
                self.assertEqual(2, result.returncode, result.stdout + result.stderr)
                self.assertIn(leaf, result.stderr)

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

    def test_cross_file_undef_assign_redeclare_and_duplicate_decl_rules(self):
        # typeof on an undeclared binding must still fail (#4303 class).
        output = self.check(
            "const hasLegacy = typeof undeclaredLegacyToken !== 'undefined';\n"
            "if (hasLegacy) { document.title = 'legacy'; }\n", 1)
        self.assertIn("app/static/js/b.js:1:26: no-undef", output)
        self.assertIn("undeclaredLegacyToken", output)

        # Assigning to another classic script's top-level declaration fails.
        output = self.check("sharedHelper = 1;\n", 1)
        self.assertIn("app/static/js/b.js:1:1: no-global-assign", output)
        self.assertIn("sharedHelper", output)

        # Duplicate declaration within one file fails.
        output = self.check("var dupLocal = 1;\nvar dupLocal = 2;\n", 1)
        self.assertIn("app/static/js/b.js:2:5: no-redeclare", output)

        # Duplicate top-level declarations across classic scripts fail (#4302 class).
        for decl, label in (
            ("function sharedHelper() { return 9; }\n", "Top-level function 'sharedHelper'"),
            ("const a = 2;\n", "Top-level const 'a'"),
            ("let b = 3;\n", "Top-level let 'b'"),
            ("var c = 4;\n", "Top-level var 'c'"),
        ):
            with self.subTest(decl=label):
                output = self.check(decl, 1)
                self.assertIn("aa2/no-duplicate-global-decl", output)
                self.assertIn(label, output)
                self.assertIn("app/static/js/a.js", output)

        # Inline classic scripts also participate in duplicate detection.
        self.write_page(
            raw_html=(
                "<!DOCTYPE html><html><body>\n"
                "<script>var inlineDup = 1;</script>\n"
                "<script>var inlineDup = 2;</script>\n"
                '<script src="/static/js/a.js?v=__APP_BUILD__"></script>\n'
                '<script src="/static/js/b.js?v=__APP_BUILD__"></script>\n'
                "</body></html>\n"
            ))
        output = self.check("const ok = true;\nif (ok) { document.title = 'ok'; }\n", 1)
        self.assertIn("app/static/index.html:3:13: aa2/no-duplicate-global-decl", output)
        self.assertIn("inlineDup", output)

    def test_var_in_a_block_is_a_global_declaration(self):
        """It replaces the global of another classic script, like a var outside a block (#4368)."""
        raw = 'sharedHelper = () => "raw"'
        for source in (
            f"if (true) {{ var {raw}; }}",
            f"if (a) {{ b(); }} else if (b) {{ c(); }} else {{ var {raw}; }}",
            f"{{ {{ var {raw}; }} }}",
            f"for (var {raw}; ;) {{ break; }}",
            "for (var sharedHelper in a) { b(); }",
            "for (const x of a) { for (var sharedHelper of x) { b(); } }",
            f"while (a) {{ var {raw}; }}",
            f"do {{ var {raw}; }} while (a);",
            f"try {{ var {raw}; }} catch {{ b(); }}",
            f"try {{ b(); }} catch (e) {{ var {raw}; }}",
            f"try {{ b(); }} finally {{ var {raw}; }}",
            f"switch (a) {{ case 1: b(); break; default: var {raw}; }}",
            f"outer: {{ var {raw}; }}",
            "if (a) { var { x: [sharedHelper = 1] } = b; }",
        ):
            with self.subTest(source=source):
                column = source.index("sharedHelper") + 1
                output = self.check(source + "\n", 1)
                self.assertIn(
                    f"app/static/js/b.js:1:{column}: aa2/no-duplicate-global-decl "
                    "Top-level var 'sharedHelper' is already declared in app/static/js/a.js (function).", output)

        # These names stay in their own block, function or class.
        for source in (
            "if (a) { let sharedHelper = 1; b(sharedHelper); }",
            "for (const sharedHelper of a) { b(sharedHelper); }",
            "try { b(); } catch (sharedHelper) { c(sharedHelper); }",
            "if (a) { class sharedHelper {} b(sharedHelper); }",
            "function own() { if (a) { var sharedHelper = 1; b(sharedHelper); } }",
            "const own = () => { for (var sharedHelper of a) { b(sharedHelper); } };",
            "for (let own = function () { var sharedHelper = 1; return sharedHelper; }; ;) { own(); break; }",
            "let own; for (own = a ? () => { var sharedHelper = 1; b(sharedHelper); } : 0; ;) { break; }",
            "for (a ? function () { var sharedHelper = 1; b(sharedHelper); } : 0; ;) { break; }",
            "class Own { static { var sharedHelper = 1; b(sharedHelper); } }",
            "{ class Own { go() { var sharedHelper = 1; b(sharedHelper); } } b(Own); }",
        ):
            with self.subTest(source=source):
                self.check(source + "\n", 0)

        # A class outside a block is still one.
        self.assertIn("Top-level class 'sharedHelper'", self.check("class sharedHelper {}\n", 1))
        # The var can also come first, and in an inline script.
        self.write_page("if (a) { var late = 1; }")
        self.assertIn("app/static/js/b.js:1:10: aa2/no-duplicate-global-decl", self.check("function late() {}\n", 1))
        # Other scripts can read it, and only its own script can assign it.
        self.check("b(late);\n", 0)
        self.assertIn("app/static/js/b.js:1:1: no-global-assign", self.check("late = 2;\n", 1))

    def test_function_in_a_block_is_a_global_declaration(self):
        """Sloppy-mode block FunctionDeclarations hoist via Annex B and shadow other scripts (#4700)."""
        for source in (
            "if (true) { function sharedHelper() { return 1; } }",
            "if (a) { b(); } else if (b) { c(); } else { function sharedHelper() { return 1; } }",
            "{ { function sharedHelper() { return 1; } } }",
            "while (a) { function sharedHelper() { return 1; } }",
            "do { function sharedHelper() { return 1; } } while (a);",
            "for (; a;) { function sharedHelper() { return 1; } }",
            "for (const x of a) { function sharedHelper() { return 1; } }",
            "try { function sharedHelper() { return 1; } } catch { b(); }",
            "try { b(); } catch (e) { function sharedHelper() { return 1; } }",
            "try { b(); } finally { function sharedHelper() { return 1; } }",
            "switch (a) { case 1: b(); break; default: function sharedHelper() { return 1; } }",
            "outer: { function sharedHelper() { return 1; } }",
            "outer: function sharedHelper() { return 1; }",
            "try { b(); } catch (sharedHelper) { { function sharedHelper() { return 1; } } }",
            "a; 'use strict'; if (true) { function sharedHelper() { return 1; } }",
            "'use\\x20strict'; if (true) { function sharedHelper() { return 1; } }",
        ):
            with self.subTest(source=source):
                column = source.index("sharedHelper") + 1
                if source.startswith("try { b(); } catch (sharedHelper)"):
                    column = source.rindex("sharedHelper") + 1
                output = self.check(source + "\n", 1)
                self.assertIn(
                    f"app/static/js/b.js:1:{column}: aa2/no-duplicate-global-decl "
                    "Top-level function 'sharedHelper' is already declared in app/static/js/a.js (function).",
                    output,
                )

        # Strict mode, async/generator block functions, enclosing lexical bindings, and nested functions stay local.
        for source in (
            "'use strict'; if (a) { function sharedHelper() { return 1; } b(sharedHelper); }",
            "if (a) { async function sharedHelper() { return 1; } b(sharedHelper); }",
            "if (a) { function* sharedHelper() { yield 1; } b(sharedHelper); }",
            "{ let sharedHelper = 1; { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "{ const sharedHelper = 1; { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "{ class sharedHelper {} { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "{ async function sharedHelper() { return 1; } { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "{ function* sharedHelper() { yield 1; } { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "switch (a) { case 1: async function sharedHelper() { return 1; } b(sharedHelper); break; case 2: { function sharedHelper() { return 2; } b(sharedHelper); } break; }",
            "for (let sharedHelper = 0; ;) { { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); break; }",
            "for (let sharedHelper in a) { { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "for (let sharedHelper of a) { { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "switch (a) { case 1: { let sharedHelper = 1; { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); } break; }",
            "try { b(); } catch ({ x: sharedHelper }) { { function sharedHelper() { return 2; } b(sharedHelper); } b(sharedHelper); }",
            "for (a ? function sharedHelper() { return 1; } : 0; ;) { break; }",
            "function own() { if (a) { function sharedHelper() { return 1; } b(sharedHelper); } }",
            "const own = () => { if (a) { function sharedHelper() { return 1; } b(sharedHelper); } };",
            "class Own { static { if (a) { function sharedHelper() { return 1; } b(sharedHelper); } } }",
        ):
            with self.subTest(local_source=source):
                self.check(source + "\n", 0)

        # Top-level async and generator functions still collide across scripts.
        self.assertIn("Top-level function 'sharedHelper'", self.check("async function sharedHelper() {}\n", 1))
        self.assertIn("Top-level function 'sharedHelper'", self.check("function* sharedHelper() {}\n", 1))

        # A block function in an inline script also becomes a visible readonly global for later scripts.
        self.write_page("if (a) { function lateFn() { return 1; } }")
        self.assertIn("app/static/js/b.js:1:10: aa2/no-duplicate-global-decl",
                      self.check("function lateFn() {}\n", 1))
        self.check("b(lateFn);\n", 0)
        self.assertIn("app/static/js/b.js:1:1: no-global-assign", self.check("lateFn = 2;\n", 1))

    def test_equality_radix_and_finally_rules(self):
        cases = {
            "eqeqeq": ("if (a == b) { ping(); }\n", "app/static/js/b.js:1:7: eqeqeq"),
            "eqeqeq negated": ("if (a != 'x') { ping(); }\n", "app/static/js/b.js:1:7: eqeqeq"),
            "eqeqeq typeof": ("if (typeof a == 'x') { ping(); }\n", "app/static/js/b.js:1:14: eqeqeq"),
            "radix": ("parseInt(a);\n", "app/static/js/b.js:1:1: radix"),
            "radix member": ("Number.parseInt(a);\n", "app/static/js/b.js:1:1: radix"),
            "finally return": ("function run() { try { ping(); } finally { return 1; } }\n",
                               "app/static/js/b.js:1:44: no-unsafe-finally"),
            "finally throw": ("function run() { try { ping(); } finally { throw a; } }\n",
                              "app/static/js/b.js:1:44: no-unsafe-finally"),
        }
        for name, (source, expected) in cases.items():
            with self.subTest(name):
                self.assertIn(expected, self.check(source, 1))
        # The null comparison is the existing idiom for null or undefined.
        self.check("if (a == null || b != null) { ping(); }\n"
                   "if (a === b && parseInt(a, 10) !== 2) { pong(); }\n"
                   "function run() { try { ping(); } finally { pong(); } }\n", 0)

    def test_equality_radix_and_finally_rules_cover_inline_scripts(self):
        for kind in ("", ' type="module"'):
            with self.subTest(kind=kind):
                self.write_page(raw_html=(
                    "<!DOCTYPE html><html><body>\n"
                    f"<script{kind}>var a = 1; if (a == 1) {{ parseInt(a); }}</script>\n"
                    '<script src="/static/js/b.js?v=__APP_BUILD__"></script>\n'
                    "</body></html>\n"))
                output = self.check(CLEAN_B, 1)
                self.assertIn(": eqeqeq", output)
                self.assertIn(": radix", output)
                self.assertIn("app/static/index.html:2:", output)

    def test_cli_passes_on_repository_head(self):
        result = subprocess.run([sys.executable, str(eslint_gate.APP / "eslint_gate.py")],
                                cwd=eslint_gate.APP, capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("0 findings", result.stdout)
        self.assertIn("75 files", result.stdout)

    def test_stage2_removes_temp_global_writers_and_enforces_single_writer(self):
        # A name that no script declares stays undefined.
        output = self.check("legacyChunkSize = 1;\n", 1)
        self.assertIn("app/static/js/b.js:1:1: no-undef", output)
        config = (eslint_gate.TOOLS / "eslint.config.mjs").read_text(encoding="utf-8")
        self.assertNotIn("STAGE1_TEMP_GLOBAL_WRITERS", config)
        # Every previously allowlisted cross-file let must now reject writes outside its owner.
        static = eslint_gate.ROOT / "app" / "static"
        shutil.rmtree(self.js)
        shutil.copytree(static / "js", self.js)
        shutil.copy(static / "index.html", self.root / "app" / "static" / "index.html")
        self.script = self.js / "app-eris-editor.js"
        original = self.script.read_text(encoding="utf-8")
        self.assertIn("75 files, 0 findings", self.check(original, 0))
        for var_name in ("legacyChunkSize", "scriptBatchUploads", "_voiceSaveSnapshot"):
            with self.subTest(variable=var_name):
                output = self.check(original + f"\n{var_name} = 99;\n", 1)
                self.assertIn("app/static/js/app-eris-editor.js", output)
                self.assertIn("no-global-assign", output)
                self.assertIn(var_name, output)


if __name__ == "__main__":
    unittest.main()
