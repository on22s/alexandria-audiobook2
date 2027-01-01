"""Regression tests for #4748, #4724, #4742, and #4809 (Cast UI, i18n, docs, and worker startup warning).

All test inputs are synthetic.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from cast_list import CAST_BUILDER_VERSION
from tests.frontend_source import build_frontend_js_dir
from tests.test_issue_4705_cast_older_reading import RUSSIAN, build_document, get_misread
from tests.test_task_log_redaction import assert_private_free, make_root, run_task, run_three_pass
import three_pass_generate as tp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC = REPO_ROOT / "app" / "static"
JS_DIR = build_frontend_js_dir()
CORE_JS = JS_DIR / "app-core.js"
DOC_PATH = REPO_ROOT / "docs" / "features" / "incremental-cast.md"


class CastListCommaAliasRoundTripTests(unittest.TestCase):
    """#4748: aliases containing commas (and quotes) round-trip cleanly through the cast editor."""

    def run_node(self, script):
        result = subprocess.run(
            ["node", "-e", script, str(CORE_JS)],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_aliases_with_commas_and_quotes_round_trip_through_editor_and_save(self):
        self.run_node(r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm'), path = require('path');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const source = fs.readFileSync(process.argv[1], 'utf8');
const slice = (text, from, to) => {
  const a = text.indexOf(from), b = text.indexOf(to, a);
  assert(a >= 0 && b > a, from);
  return text.slice(a, b);
};

// Decode HTML attribute values just as the browser DOM does when parsing innerHTML.
const unescapeHtml = s => String(s)
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

function extractRowValues(html) {
  const rows = [];
  const rowRe = /<div[^>]*cast-list-row[^>]*>[\s\S]*?<\/div>/g;
  let m;
  while ((m = rowRe.exec(html)) !== null) {
    const chunk = m[0];
    const nameMatch = /class="[^"]*cast-list-name[^"]*"[^>]*value="([^"]*)"/.exec(chunk);
    const aliasMatch = /class="[^"]*cast-list-aliases[^"]*"[^>]*value="([^"]*)"/.exec(chunk);
    assert(nameMatch && aliasMatch, 'row must contain name and aliases inputs: ' + chunk);
    rows.push([unescapeHtml(nameMatch[1]), unescapeHtml(aliasMatch[1])]);
  }
  return rows;
}

const SHA1 = '1'.repeat(64), SHA2 = '2'.repeat(64), SHA3 = '3'.repeat(64);
const initialCast = [
  {name: 'JOHN SMITH', aliases: ['Smith, Jr.', 'the tall, quiet guard', 'AL']},
  {name: 'JANE DOE', aliases: ['John "Red" Smith', '"The Ghost"', ',,,', '"']},
  {name: 'PLAIN', aliases: ['BOB', 'ROBERT']},
];
let currentRows = [];
const elements = {};
const el = id => elements[id] || (elements[id] = {
  style: {display: 'none'}, dataset: {}, _html: '', textContent: '', value: '', disabled: false,
  get innerHTML() { return this._html; },
  set innerHTML(v) {
    this._html = String(v);
    if (id === 'cast-list-panel') { currentRows = extractRowValues(this._html); }
  },
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){},
});
let savedPayloads = [];
let serverCast = initialCast;
let serverSha = SHA1;
const c = {
  currentBookFilename: 'book.txt', currentTabName: 'script',
  document: {
    getElementById: el,
    querySelector: s => el(s.slice(1)),
    querySelectorAll: () => currentRows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {
    get: async () => ({cast: serverCast, count: serverCast.length, cast_sha256: serverSha}),
    post: async (url, body) => {
      savedPayloads.push(body);
      serverCast = body.cast;
      serverSha = serverSha === SHA1 ? SHA2 : SHA3;
      return {status: 'saved', count: body.cast.length, cast_sha256: serverSha};
    },
  },
  escapeHtml: v => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  showToast(){},
  showActionError(title, e) { throw new Error('unexpected action error: ' + title + ' ' + e); },
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'round-trip assertions must finish'));
(async () => {
  const plain = value => JSON.parse(JSON.stringify(value));

  // 1. Open and immediately save without touching any row.
  await c.loadCastList(true);
  assert.strictEqual(currentRows.length, 3);
  await c.saveCastList();
  assert.strictEqual(savedPayloads.length, 1);
  assert.deepStrictEqual(plain(savedPayloads[0].cast), initialCast);

  // 2. Edit an unrelated row and save again: comma-containing rows stay intact.
  currentRows[2][1] = 'BOB, ROBERT, "Rob, Sr."';
  await c.saveCastList();
  assert.strictEqual(savedPayloads.length, 2);
  assert.deepStrictEqual(plain(savedPayloads[1].cast[0]), initialCast[0]);
  assert.deepStrictEqual(plain(savedPayloads[1].cast[1]), initialCast[1]);
  assert.deepStrictEqual(plain(savedPayloads[1].cast[2]), {name: 'PLAIN', aliases: ['BOB', 'ROBERT', 'Rob, Sr.']});

  // 3. Reload from saved cast and save a third time (idempotent round-trip).
  await c.loadCastList(true);
  await c.saveCastList();
  assert.strictEqual(savedPayloads.length, 3);
  assert.deepStrictEqual(plain(savedPayloads[2].cast), plain(savedPayloads[1].cast));

  // 4. Direct parser edge cases for manual user typing.
  const parse = raw => plain(c.parseCastListAliases(raw));
  assert.strictEqual(typeof c.parseCastListAliases, 'function', 'parseCastListAliases helper must exist');
  assert.deepStrictEqual(parse(''), []);
  assert.deepStrictEqual(parse(' , , '), []);
  assert.deepStrictEqual(parse('AL, ALLY'), ['AL', 'ALLY']);
  assert.deepStrictEqual(parse('"Smith, Jr.", "the tall, quiet guard"'), ['Smith, Jr.', 'the tall, quiet guard']);
  assert.deepStrictEqual(parse('AL, "Smith, Jr.", BOB'), ['AL', 'Smith, Jr.', 'BOB']);
  assert.deepStrictEqual(parse('John "Red" Smith, Johnny'), ['John "Red" Smith', 'Johnny']);
  assert.deepStrictEqual(parse('"The Ghost" of London, Bob'), ['"The Ghost" of London', 'Bob']);
  assert.deepStrictEqual(parse('"   ", AL, '), ['AL']);
  assert.deepStrictEqual(parse(',"Smith, Jr.",'), ['Smith, Jr.']);
  assert.deepStrictEqual(parse('"unclosed, alias'), ['"unclosed', 'alias']);

  // 5. XSS payload containing a comma and quotes stays HTML-escaped.
  const rowHtml = c.getCastListRowHtml({name: 'A', aliases: ['"<b>x, y</b>"']});
  assert(!rowHtml.includes('<b>'), 'raw HTML must stay escaped');
  assert(rowHtml.includes('&lt;b&gt;x, y&lt;/b&gt;'));
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")


class SetupIncrementalHelpWordingTests(unittest.TestCase):
    """#4724: setup.cast.incremental.help describes dropping disputed aliases rather than stopping."""

    KEY = "setup.cast.incremental.help"
    EXPECTATIONS = {
        "en": (r"(?i)conflicting ownership stops the build", r"(?i)disputed aliases.*dropped|drops? disputed aliases", r"On by default"),
        "es-419": (r"detienen la creación", r"descartan.*continúa", r"Activado por defecto"),
        "ja": (r"作成を停止します", r"除外し、作成を続けます", r"オンです"),
        "zh-CN": (r"冲突会停止构建", r"丢弃，构建会继续", r"默认开启"),
    }

    def test_help_text_in_html_and_all_four_locales_explains_dropped_disputed_aliases(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        match = re.search(r'data-i18n="setup\.cast\.incremental\.help">([^<]+)<', html)
        self.assertIsNotNone(match, "index.html must contain setup.cast.incremental.help")
        html_text = match.group(1)
        en_catalog = json.loads((STATIC / "i18n" / "ui.en.json").read_text(encoding="utf-8"))
        self.assertEqual(en_catalog[self.KEY], html_text)
        for locale, (stale_re, current_re, default_on_re) in self.EXPECTATIONS.items():
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                text = catalog[self.KEY]
                self.assertNotRegex(text, stale_re)
                self.assertRegex(text, current_re)
                self.assertRegex(text, default_on_re)


class IncrementalCastDocAccuracyTests(unittest.TestCase):
    """#4742: docs/features/incremental-cast.md matches batch checks, Setup saves, and alias joins."""

    def test_four_statements_match_live_implementation(self):
        doc = DOC_PATH.read_text(encoding="utf-8")
        # 1. Batch settings check runs again before each book, not only while starting.
        self.assertNotIn("while a batch is starting, the batch stops", doc)
        self.assertNotIn("temperature, while it is starting.", doc)
        self.assertRegex(doc, r"(?i)before each book")
        # 2. Setup save cannot remove a field that it already added.
        self.assertRegex(doc, r"(?i)Setup save cannot remove a field")
        # 3. Batch snapshot note clarifies changing a cast control still stops the batch.
        self.assertRegex(doc, r"(?i)snapshot does not isolate.*running batch|changing a cast control.*stops the batch")
        # 4. New names stay separate in their own row, but join a known row when claimed as an alias.
        self.assertNotIn("New names remain separate; there is no fuzzy identity merge.", doc)
        self.assertRegex(doc, r"(?i)joins a known character.*alias|lists it as an alias")


class CastUiAndWorkerFollowUpTests(unittest.TestCase):
    """#4809: roster refresh vs in-flight Edit click, Reload dialog wording, and worker older-reading warning."""

    def run_node(self, script):
        result = subprocess.run(
            ["node", "-e", script, str(CORE_JS)],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_roster_refresh_does_not_cancel_inflight_edit_cast_list_click(self):
        self.run_node(r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm'), path = require('path');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const source = fs.readFileSync(process.argv[1], 'utf8');
const slice = (text, from, to) => {
  const a = text.indexOf(from), b = text.indexOf(to, a);
  assert(a >= 0 && b > a, from);
  return text.slice(a, b);
};
const SHA1 = '1'.repeat(64), SHA2 = '2'.repeat(64);
const elements = {};
const el = id => elements[id] || (elements[id] = {
  style: {display: 'none'}, dataset: {}, innerHTML: '', textContent: '', value: '', disabled: false,
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){},
});
const pendingGets = [];
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {getElementById: el, querySelector: s => el(s.slice(1)), querySelectorAll: () => []},
  API: {get: url => new Promise(resolve => pendingGets.push({url, resolve}))},
  escapeHtml: String, showToast(){}, showActionError(){},
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'roster refresh assertions must finish'));
(async () => {
  // User clicks Edit cast list while editor is closed; request #1 is in flight.
  const editClick = c.loadCastList(true);
  assert.strictEqual(pendingGets.length, 1);

  // Character roster finishes approving/reloading while request #1 is still pending.
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 2, 'roster refresh starts a fresh cast fetch');

  // Stale request #1 resolves first; fresh request #2 resolves with post-roster cast.
  pendingGets[0].resolve({cast: [{name: 'OLD_NAME', aliases: []}], count: 1, cast_sha256: SHA1});
  pendingGets[1].resolve({cast: [{name: 'NEW_ROSTER_NAME', aliases: []}], count: 1, cast_sha256: SHA2});
  await editClick;
  for (let i = 0; i < 10; i++) { await null; }

  assert.strictEqual(el('cast-list-panel').style.display, 'block', 'Edit click must still open the cast editor');
  assert(el('cast-list-panel').innerHTML.includes('NEW_ROSTER_NAME'), 'editor must show the post-roster cast');
  assert(!el('cast-list-panel').innerHTML.includes('OLD_NAME'), 'stale pre-roster fetch must not win');

  // Negative control: after closing/clearing, a roster refresh without an Edit click keeps editor closed.
  c.clearCastListEditor();
  el('cast-list-panel').style.display = 'none';
  pendingGets.length = 0;
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 1);
  pendingGets[0].resolve({cast: [{name: 'BACKGROUND_ONLY', aliases: []}], count: 1, cast_sha256: SHA2});
  for (let i = 0; i < 10; i++) { await null; }
  assert.strictEqual(el('cast-list-panel').style.display, 'none', 'background refresh alone must not open editor');

  // Real app-character-roster.js reloadSavedCast() invokes refreshCastListAfterRoster() and preserves in-flight Edit click.
  const roster = read('app-character-roster.js');
  const rStart = roster.indexOf('function reloadSavedCast()'), rEnd = roster.indexOf('async function load(', rStart);
  assert(rStart >= 0 && rEnd > rStart);
  vm.runInContext(roster.slice(rStart, rEnd), c);
  pendingGets.length = 0;
  const secondClick = c.loadCastList(true);
  c.reloadSavedCast();
  assert.strictEqual(pendingGets.length, 2);
  pendingGets[0].resolve({cast: [{name: 'STALE_BEFORE_ROSTER', aliases: []}], count: 1, cast_sha256: SHA1});
  pendingGets[1].resolve({cast: [{name: 'AFTER_ROSTER_RELOAD', aliases: []}], count: 1, cast_sha256: SHA2});
  await secondClick;
  for (let i = 0; i < 10; i++) { await null; }
  assert.strictEqual(el('cast-list-panel').style.display, 'block');
  assert(el('cast-list-panel').innerHTML.includes('AFTER_ROSTER_RELOAD'));
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_reload_conflict_changed_rows_notice_refers_to_reloading_not_switching_books(self):
        self.run_node(r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm'), path = require('path');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const source = fs.readFileSync(process.argv[1], 'utf8');
const slice = (text, from, to) => {
  const a = text.indexOf(from), b = text.indexOf(to, a);
  assert(a >= 0 && b > a, from);
  return text.slice(a, b);
};
const SHA1 = '1'.repeat(64);
const elements = {};
const el = id => elements[id] || (elements[id] = {
  style: {display: 'none'}, dataset: {}, innerHTML: '', textContent: '', value: '', disabled: false,
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){},
});
let rows = [['ALICE', '']];
const toasts = [];
let onConfirm = () => true;
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {
    getElementById: el, querySelector: s => el(s.slice(1)),
    querySelectorAll: () => rows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {get: async () => ({cast: [{name: 'ALICE', aliases: []}], count: 1, cast_sha256: SHA1})},
  escapeHtml: String,
  showToast: (msg, kind) => toasts.push([msg, kind]),
  showConfirm: async () => onConfirm(),
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'reload wording assertions must finish'));
(async () => {
  await c.loadCastList(true);
  rows = [['ALICE', 'EDITED']];
  onConfirm = () => { rows = [['ALICE', 'EDITED_AGAIN']]; return true; };
  await c.reloadConflictingCastList();
  assert.strictEqual(toasts.length, 1);
  assert(toasts[0][0].includes('reloading the cast list'), 'reload notice must refer to reloading: ' + toasts[0][0]);
  assert(!toasts[0][0].includes('switching books'), 'reload notice must not mention switching books: ' + toasts[0][0]);

  // Book-switch discard check still uses the switching-books notice.
  rows = [['ALICE', 'EDITED']];
  onConfirm = () => { rows = [['ALICE', 'CHANGED_DURING_SWITCH']]; return true; };
  assert.strictEqual(await c.ensureCastListEditsDiscardable(), false);
  assert.strictEqual(toasts.length, 2);
  assert(toasts[1][0].includes('switching books'), 'book switch notice must mention switching books: ' + toasts[1][0]);
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")
        # All 4 locales carry the reload-changed key and refer to reloading, not switching books.
        expectations = {
            "en": (r"reloading the cast list", r"switching books"),
            "es-419": (r"recargar la lista del reparto", r"cambiar de libro"),
            "ja": (r"キャスト一覧を再読み込みする前", r"本を切り替える前"),
            "zh-CN": (r"重新加载声音阵容列表前", r"切换书籍前"),
        }
        for locale, (must_have, must_not) in expectations.items():
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                self.assertIn("safety.script.cast_list.reload.book_changed", catalog)
                text = catalog["safety.script.cast_list.reload.book_changed"]
                self.assertRegex(text, must_have)
                self.assertNotRegex(text, must_not)

    def test_single_book_worker_logs_older_source_decoding_warning_end_to_end(self):
        raw_ru = RUSSIAN.encode("cp1251")
        misread_name = get_misread("Станислав", "cp1251")

        def dummy_client():
            def create(**_kw):
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="[]"), finish_reason="stop")],
                    usage=None,
                )
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        # 1. Older source decoding only (current builder version).
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "book.txt").write_bytes(raw_ru)
            cast_path = root / "script_generation_cast.json"
            old_reading = build_document(raw_ru, misread_name)
            cast_path.write_text(json.dumps(old_reading), encoding="utf-8")
            extra = ["--segmentation", "llm", "--cast-file", str(cast_path)]
            command = ["python", "-u", str(Path(tp.__file__)), str(root / "book.txt"),
                       "--output", str(root / "out.json"), *extra]
            log_text = run_task(
                "script", root, command,
                lambda: print(run_three_pass(root, extra=extra, client=dummy_client())),
            )
            self.assertIn("Cast list: 1 characters from script_generation_cast.json", log_text)
            self.assertIn(
                "Warning: cast list script_generation_cast.json was built from an older source decoding",
                log_text,
            )
            self.assertNotIn("older app version", log_text)
            assert_private_free(self, log_text, root)

        # 2. Both older builder version and older source decoding.
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "book.txt").write_bytes(raw_ru)
            cast_path = root / "script_generation_cast.json"
            both = build_document(raw_ru, misread_name, builder_version=CAST_BUILDER_VERSION - 1)
            cast_path.write_text(json.dumps(both), encoding="utf-8")
            extra = ["--segmentation", "llm", "--cast-file", str(cast_path)]
            command = ["python", "-u", str(Path(tp.__file__)), str(root / "book.txt"),
                       "--output", str(root / "out.json"), *extra]
            log_text = run_task(
                "script", root, command,
                lambda: print(run_three_pass(root, extra=extra, client=dummy_client())),
            )
            self.assertIn(
                "Warning: cast list script_generation_cast.json was built by an older app version "
                "and built from an older source decoding",
                log_text,
            )
            assert_private_free(self, log_text, root)

        # 3. Clean control: current builder and current decoding produce no warning.
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "book.txt").write_bytes(raw_ru)
            cast_path = root / "script_generation_cast.json"
            clean = {
                "cast": [{"name": "СТАНИСЛАВ", "aliases": []}],
                "provenance": {"written": "2026-12-31T10:00:00", "builder_version": CAST_BUILDER_VERSION},
            }
            cast_path.write_text(json.dumps(clean), encoding="utf-8")
            extra = ["--segmentation", "llm", "--cast-file", str(cast_path)]
            command = ["python", "-u", str(Path(tp.__file__)), str(root / "book.txt"),
                       "--output", str(root / "out.json"), *extra]
            log_text = run_task(
                "script", root, command,
                lambda: print(run_three_pass(root, extra=extra, client=dummy_client())),
            )
            self.assertIn("Cast list: 1 characters from script_generation_cast.json", log_text)
            self.assertNotIn("Warning: cast list", log_text)

        # 4. Preflight does not emit the older-source-decoding warning.
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "book.txt").write_bytes(raw_ru)
            cast_path = root / "script_generation_cast.json"
            old_reading = build_document(raw_ru, misread_name)
            cast_path.write_text(json.dumps(old_reading), encoding="utf-8")
            extra = ["--segmentation", "llm", "--cast-file", str(cast_path), "--preflight"]
            preflight_out = run_three_pass(root, extra=extra, client=dummy_client())
            self.assertNotIn("Warning: cast list", preflight_out)


if __name__ == "__main__":
    unittest.main()
