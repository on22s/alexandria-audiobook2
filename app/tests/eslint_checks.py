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
        link_modules=True,
        include_lock=True,
        lock_override=None,
    ):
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
        self.assertIn("index.html:4:11: curly", self.check(SHARED, 1))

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
                self.assertIn("0 findings", self.check(SHARED, 0))

    def test_svg_script_text_and_raw_html_script_text(self):
        self.write_page(raw_html=(
            "<svg><script><![CDATA[if (a < b) { ping(); }]]></script>"
            "<script>if (a &lt; b &amp;&amp; c) { ping(); }</script></svg>"))
        self.assertIn("0 findings", self.check(SHARED, 0))

        raw = '<script type="text&#47;javascript">if ("&amp;") ping();</script>'
        self.write_page(raw_html=raw)
        self.assertIn(f"index.html:1:{raw.index('ping') + 1}: curly", self.check(SHARED, 1))

    def test_svg_locations_follow_physical_lines_and_columns(self):
        lines = [
            '<svg><script><![CDATA[if ("&amp;") ping();]]>',
            'if (2 &lt; 3) pong();',
            'if (true)&#10;&#x70;oke();',
            'if ("&#x1F600;&amp;&NotEqualTilde;") <!-- ignored -->wave();',
            'if (a && b) ring();</script></svg><script>if (ok) done();</script>',
        ]
        page = lines[0] + "\r\n" + lines[1] + "\r" + lines[2] + "\n" + "\r\n".join(lines[3:])
        (self.root / "app/static/index.html").write_bytes(page.encode())
        output = self.check(SHARED, 1)
        for line, marker in [(1, "ping"), (2, "pong"), (3, "&#x70;"),
                             (4, "wave"), (5, "ring"), (5, "done")]:
            column = lines[line - 1].index(marker) + 1
            self.assertIn(f"index.html:{line}:{column}: curly", output)
        self.assertIn("6 findings", output)

    def test_svg_diagnostic_span_excludes_cdata_markers(self):
        page = '<svg><script>&#xfeff;if (a &lt; b) <![CDATA[ping();]]></script></svg>'
        self.write_page(raw_html=page)
        self.script.write_text(SHARED, encoding="utf-8")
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
        output = self.check(SHARED, 2)
        self.assertIn(f"index.html:1:{page.index('const') + 1}: fatal Parsing error", output)

    def test_svg_exclusive_end_precedes_cdata_gap_and_comment(self):
        page = '<svg><script><![CDATA[if (true) ping();]]><!--between--><![CDATA[next();]]></script></svg>'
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
                output = self.check(SHARED, 1)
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
                self.assertIn("0 findings", self.check(SHARED, 0))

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
                output = self.check(SHARED, 1)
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
                self.assertIn("0 findings", self.check(SHARED, 0))

    def test_ordinary_template_in_valid_shadow_host_stays_inert(self):
        self.write_page(raw_html="<div><template><script>if (</script></template></div>")
        self.assertIn("0 findings", self.check(SHARED, 0))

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
                self.assertIn(f"index.html:1:{page.index('ping') + 1}: curly", self.check(SHARED, 1))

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
                self.assertIn("0 findings", self.check(SHARED, 0))

    def test_mime_whitespace_is_ascii_only(self):
        for markup in (
            '<script type="&#160;text/javascript">if (</script>',
            '<script type="text/javascript&#160;">if (</script>',
            '<script type="\u2003text/javascript">if (</script>',
            '<script type="\x0btext/javascript">if (</script>',
        ):
            with self.subTest(inert=markup):
                self.write_page(raw_html=markup)
                self.assertIn("0 findings", self.check(SHARED, 0))

        ascii_padded = '<script type="\t\f text/javascript\t\f ; charset=utf-8">if (true) ping();</script>'
        self.write_page(raw_html=ascii_padded)
        output = self.check(SHARED, 1)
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
                output = self.check(SHARED, 1)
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
                self.assertIn("0 findings", self.check(SHARED, 0))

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
        output = self.check(clean_js, 0)
        self.assertIn("ESLint checked 3 files, 0 findings", output)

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

    def test_version_mismatches_and_missing_pins_fail_closed(self):
        self.check("const ok = true;\n", 0, tools=self.copy_tools())
        pins = {"eslint": "10.17.0", "parse5": "8.1.1", "entities": "9.0.0"}
        for name, version in pins.items():
            with self.subTest(package=name):
                mismatch = self.copy_tools(pins={**pins, name: "0.0.0"})
                output = self.check(SHARED, 2, tools=mismatch)
                self.assertIn(f"Required version: {name} 0.0.0, installed {version}", output)
                self.assertIn("npm --prefix tools/eslint ci", output)

                missing = self.copy_tools(pins={k: v for k, v in pins.items() if k != name})
                self.assertIn(f"must pin {name}", self.check(SHARED, 2, tools=missing))

                empty_pin = self.copy_tools(pins={**pins, name: ""})
                self.assertIn(f"must pin {name}", self.check(SHARED, 2, tools=empty_pin))

        bad_manifest = self.copy_tools()
        (bad_manifest / "package.json").write_text("[]", encoding="utf-8")
        self.assertIn("must contain a JSON object", self.check(SHARED, 2, tools=bad_manifest))

    def test_package_lock_validation_fails_closed_with_installed_modules(self):
        missing = self.copy_tools(include_lock=False)
        output = self.check(SHARED, 2, tools=missing)
        self.assertIn("package-lock.json", output)

        corrupt = self.copy_tools(lock_override="{not valid json")
        output = self.check(SHARED, 2, tools=corrupt)
        self.assertIn("ESLint gate failed:", output)

        for label, bad_lock, expected in (
            ("not_object", "[]", "must contain a packages object"),
            ("missing_packages", {}, "must contain a packages object"),
            ("missing_root_deps", {"packages": {}}, "must declare root dependencies"),
        ):
            with self.subTest(case=label):
                tools = self.copy_tools(lock_override=bad_lock)
                self.assertIn(expected, self.check(SHARED, 2, tools=tools))

        base_lock = json.loads((eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8"))
        pins = {"eslint": "10.17.0", "parse5": "8.1.1", "entities": "9.0.0"}
        for name, version in pins.items():
            with self.subTest(locked_version_mismatch=name):
                altered = json.loads(json.dumps(base_lock))
                altered["packages"][f"node_modules/{name}"]["version"] = "0.0.0"
                output = self.check(SHARED, 2, tools=self.copy_tools(lock_override=altered))
                self.assertIn(f"locks {name} 0.0.0, expected {version}", output)

            with self.subTest(locked_entry_missing=name):
                altered = json.loads(json.dumps(base_lock))
                del altered["packages"][f"node_modules/{name}"]
                output = self.check(SHARED, 2, tools=self.copy_tools(lock_override=altered))
                self.assertIn(f"locks {name} None, expected {version}", output)

            with self.subTest(root_dep_mismatch=name):
                altered = json.loads(json.dumps(base_lock))
                altered["packages"][""]["dependencies"][name] = "0.0.0"
                output = self.check(SHARED, 2, tools=self.copy_tools(lock_override=altered))
                self.assertIn(f"root pin for {name} is 0.0.0, expected {version}", output)

    def test_truncated_lock_fails_with_installed_modules(self):
        lock = json.loads((eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8"))
        packages = lock["packages"]
        direct = {f"node_modules/{name}" for name in packages[""]["dependencies"]}
        lock["packages"] = {key: packages[key] for key in direct | {""}}
        tools = self.copy_tools(lock_override=lock)
        self.assertTrue((tools / "node_modules/eslint/bin/eslint.js").is_file())
        self.assertIn("package-lock.json", self.check(SHARED, 2, tools=tools))

        lock["packages"] = packages
        packages[""]["dependencies"]["missing-root-package"] = "1"
        self.assertIn("missing-root-package", self.check(SHARED, 2, tools=self.copy_tools(lock_override=lock)))

    def _copy_tools_with_mutable_node_modules(self, *, lock_override=None, expand=(), omit=()):
        tools = self.copy_tools(link_modules=False, lock_override=lock_override)
        source_modules = eslint_gate.TOOLS / "node_modules"
        target_modules = tools / "node_modules"
        target_modules.mkdir()
        expand_set = set(expand)
        omit_set = set(omit)
        for entry in source_modules.iterdir():
            if entry.name in omit_set:
                continue
            dest = target_modules / entry.name
            if entry.name in expand_set and entry.is_dir():
                dest.mkdir()
                for child in entry.iterdir():
                    (dest / child.name).symlink_to(child, target_is_directory=child.is_dir())
            else:
                dest.symlink_to(entry, target_is_directory=entry.is_dir())
        return tools

    def test_installed_transitive_package_versions_match_lock(self):
        base_lock = json.loads((eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8"))
        uri_version = base_lock["packages"]["node_modules/uri-js"]["version"]

        bad_lock = json.loads(json.dumps(base_lock))
        bad_lock["packages"]["node_modules/uri-js"]["version"] = "0.0.0"
        output = self.check(SHARED, 2, tools=self.copy_tools(lock_override=bad_lock))
        self.assertIn(f"Required version: node_modules/uri-js 0.0.0, installed {uri_version}", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

        missing_pkg = self._copy_tools_with_mutable_node_modules(omit=("uri-js",))
        output = self.check(SHARED, 2, tools=missing_pkg)
        self.assertIn("node_modules/uri-js is not installed", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

        for manifest_body, expected in (
            (json.dumps({"version": "9.9.9"}),
             f"Required version: node_modules/uri-js {uri_version}, installed 9.9.9"),
            ("[]", f"Required version: node_modules/uri-js {uri_version}, installed None"),
        ):
            with self.subTest(manifest_body=manifest_body):
                tampered = self._copy_tools_with_mutable_node_modules(expand=("uri-js",))
                pkg_json = tampered / "node_modules" / "uri-js" / "package.json"
                pkg_json.unlink()
                pkg_json.write_text(manifest_body, encoding="utf-8")
                output = self.check(SHARED, 2, tools=tampered)
                self.assertIn(expected, output)
                self.assertIn("npm --prefix tools/eslint ci", output)

    def test_nested_and_hoisted_lock_dependencies(self):
        lock = json.loads((eslint_gate.TOOLS / "package-lock.json").read_text(encoding="utf-8"))
        packages = lock["packages"]
        parent = "node_modules/eslint"
        child = f"{parent}/node_modules/@fixture/child"
        leaf = f"{parent}/node_modules/leaf"
        packages[parent]["dependencies"]["@fixture/child"] = "1"
        packages[child] = {"version": "1", "dependencies": {"leaf": "1", "eslint": "*"}}
        packages[leaf] = {"version": "1"}
        nested_tools = self._copy_tools_with_mutable_node_modules(
            lock_override=lock, expand=("eslint",))
        for rel in (child, leaf):
            pkg = nested_tools / rel / "package.json"
            pkg.parent.mkdir(parents=True)
            pkg.write_text(json.dumps({"version": "1"}), encoding="utf-8")
        self.assertIn("0 findings", self.check(SHARED, 0, tools=nested_tools))

        del packages[leaf]
        (nested_tools / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
        self.assertIn("leaf", self.check(SHARED, 2, tools=nested_tools))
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

    def test_malformed_installed_package_json_reports_path_and_repair_command(self):
        for pkg_name in ("uri-js", "eslint"):
            with self.subTest(package=pkg_name):
                tampered = self._copy_tools_with_mutable_node_modules(expand=(pkg_name,))
                pkg_json = tampered / "node_modules" / pkg_name / "package.json"
                pkg_json.unlink()
                pkg_json.write_text("{invalid json", encoding="utf-8")
                output = self.check(SHARED, 2, tools=tampered)
                self.assertIn(str(pkg_json), output)
                self.assertIn("npm --prefix tools/eslint ci", output)

    def test_shadowed_nested_install_fails_closed_with_repair_command(self):
        shadowed = self._copy_tools_with_mutable_node_modules(expand=("ajv",))
        nested_pkg = shadowed / "node_modules" / "ajv" / "node_modules" / "uri-js" / "package.json"
        nested_pkg.parent.mkdir(parents=True)
        nested_pkg.write_text(json.dumps({"version": "0.0.1"}), encoding="utf-8")
        output = self.check(SHARED, 2, tools=shadowed)
        self.assertIn(str(nested_pkg.parent), output)
        self.assertIn("node_modules/uri-js", output)
        self.assertIn("npm --prefix tools/eslint ci", output)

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
