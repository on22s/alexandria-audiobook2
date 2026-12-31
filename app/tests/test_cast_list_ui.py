"""Script-tab cast list (#653): the page is wired, model text stays text, and a
batch waiting on a manual reply shows the paste panel."""
import json
import re
import subprocess
import unittest
from pathlib import Path
from paul_cast_parts import iter_source_windows
from tests.frontend_source import build_frontend_js_dir
from tests.test_field_help import load_field_help


STATIC = Path(__file__).resolve().parent.parent / "static"
INDEX = (STATIC / "index.html").read_text(encoding="utf-8")
CORE = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")


class CastListUITests(unittest.TestCase):
    def test_every_element_the_script_uses_is_on_the_page(self):
        for element_id in ("btn-build-cast-list", "btn-cancel-cast-list", "cast-list-status",
                           "cast-list-panel", "script-batch-build-cast-lists"):
            self.assertIn(f'id="{element_id}"', INDEX, element_id)
            self.assertIn(f"'{element_id}'", CORE, element_id)
        self.assertIn('id="btn-edit-cast-list"', INDEX)

    def test_every_handler_the_page_calls_exists(self):
        handlers = set(re.findall(r'onclick="(\w+)\(', INDEX))
        for name in ("buildCastList", "loadCastList", "cancelCastList"):
            self.assertIn(name, handlers)
            self.assertRegex(CORE, rf"(async function {name}\(|window\.{name} =)")
        for name in ("addCastListRow", "saveCastList", "deleteCastList"):
            self.assertRegex(CORE, rf"(async function {name}\(|window\.{name} =)")

    def test_incremental_cast_controls_default_on_have_limits_and_are_persisted(self):
        tag = re.search(r'<input\b[^>]*id="cast-list-incremental"[^>]*>', INDEX)
        self.assertIsNotNone(tag)
        self.assertIn(' checked', tag.group(0))
        for element_id, key, default in (('cast-list-source-chars', 'cast_list_source_chars', '30000'), ('cast-list-max-tokens', 'cast_list_max_tokens', '8000')):
            field = re.search(r'<input\b[^>]*id="' + element_id + r'"[^>]*>', INDEX)
            self.assertIsNotNone(field)
            self.assertIn('min="1"', field.group(0))
            self.assertIn('value="' + default + '"', field.group(0))
            self.assertIn("'" + element_id + "': '" + key + "'", CORE)
            self.assertIn(key + ': getNumFieldValue', CORE)
        self.assertIn("cast_list_incremental: document.getElementById('cast-list-incremental').checked", CORE)
        self.assertIn("getElementById('cast-list-incremental').checked = g.cast_list_incremental !== false", CORE)
        self.assertIn('accumulated roster and aliases', CORE)
        self.assertNotIn('the whole book in one request', CORE)

    def test_batch_poller_renders_the_manual_request(self):
        start = CORE.index("_startPolling('batch_script'")
        block = CORE[start:CORE.index("loadSavedScripts();", start)]
        self.assertIn("renderManualRequest(state, 'batch_script')", block)
        self.assertIn("renderManualRequest({ running: false }, 'batch_script')", block)

    def test_a_name_from_the_model_is_rendered_as_text(self):
        script = r'''
const fs = require('fs');
const core = fs.readFileSync(process.argv[1], 'utf8');
const take = (name) => {
    const start = core.indexOf('function ' + name + '(');
    let depth = 0, i = core.indexOf('{', start);
    for (; i < core.length; i++) {
        if (core[i] === '{') { depth++; }
        if (core[i] === '}') { depth--; if (depth === 0) { break; } }
    }
    return core.slice(start, i + 1);
};
const t = (key, english, values = {}) => Object.keys(values)
    .reduce((text, name) => text.split(String.fromCharCode(123) + name + String.fromCharCode(125)).join(String(values[name])), String(english));
eval(take('escapeHtml') + take('getCastListRowHtml'));
process.stdout.write(getCastListRowHtml({name: '<img src=x onerror=alert(1)>', aliases: ['"><b>X</b>']}));
'''
        html = subprocess.run(["node", "-e", script, str((build_frontend_js_dir() / 'app-core.js'))],
                              check=True, capture_output=True, text=True).stdout
        self.assertNotIn("<img", html)
        self.assertNotIn("<b>", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)


class CastSourceCharsHelpTests(unittest.TestCase):
    """The size-limit tooltip says what the builder does with a paragraph over the limit (#4702)."""

    KEY = "help.field.cast-list-source-chars.what"
    # locale -> (the old claim that a paragraph is never split, the statement that one over the limit is)
    CLAIMS = {
        "en": (r"(?i)whole paragraphs only|cannot fit", r"paragraph over the limit is split"),
        "es-419": (r"Conserva párrafos|no cabe", r"párrafo supera el límite, se divide"),
        "ja": (r"段落を分断せず|収まらない場合", r"上限を超える段落は[^。]*分割します"),
        "zh-CN": (r"段落保持完整，|无法容纳", r"超过上限的段落会[^。]*拆分"),
    }

    def assert_split_is_described(self, locale, text):
        stale, current = self.CLAIMS[locale]
        self.assertNotRegex(text, stale)
        self.assertRegex(text, current)

    def test_the_builder_splits_only_a_paragraph_over_the_limit(self):
        # The fact that the tooltip states. "Short.\n\n" fits in 10 characters and stays whole.
        windows = [text for _, _, text in iter_source_windows("Short.\n\n" + "x" * 25, 10)]
        self.assertEqual(["Short.\n\n", "x" * 10, "x" * 10, "x" * 5], windows)

    def test_the_tooltip_says_so_in_every_language(self):
        with self.subTest(source="app-help.js"):
            self.assert_split_is_described("en", load_field_help()["cast-list-source-chars"]["what"])
        for locale in self.CLAIMS:
            with self.subTest(source=f"ui.{locale}.json"):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                self.assert_split_is_described(locale, catalog[self.KEY])


if __name__ == "__main__":
    unittest.main()
