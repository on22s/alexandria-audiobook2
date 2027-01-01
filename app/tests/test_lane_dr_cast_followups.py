"""Regression and Hypothesis property tests for DR-Cast-Followups (#4812, #4815, #4710, #4816, #4820).

All fixtures and book sentences are synthetic or public historical names.
"""

import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import cast_list
import paul_cast_identity
import paul_cast_parsing
import paul_cast_parts
import project
from routers import voice_library
import speaker_identity
import take_code_identity
import three_pass_generate
import voice_config_store as store
from tests.frontend_source import build_frontend_js_dir
from tests.test_cast_identity_graph import ENGLISH, build_parts, is_one_row, write_text
from tests.test_damaged_cast_and_books import LibraryCase
from tests.test_earlier_voice_offers import _DESCRIPTION_JOIN_REASON, OLD, YARD, OfferCase, dropped, row
from tests.test_issue_4630_4594_4622_4626_cast_core import CROWD, GUARD, UNSPACED
from tests.test_issue_4757_4753_4749_4744_cast_voices import CASTING_PAGE, TENOR

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC = REPO_ROOT / "app" / "static"
JS_DIR = build_frontend_js_dir()
CORE_JS = JS_DIR / "app-core.js"
LOCALES = ("en", "es-419", "ja", "zh-CN")


class _CannedClient:
    """Minimal fake OpenAI client returning canned replies."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **_kwargs):
        payload = self._replies.pop(0) if self._replies else []
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(finish_reason="stop", message=types.SimpleNamespace(content=content))],
            usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=5),
        )


def _row_sets(cast):
    return [frozenset((entry["name"], *entry["aliases"])) for entry in cast]


class Issue4812CastIdentityFollowupsTests(unittest.TestCase):
    """#4812: independent restatement merge survives another row's unmergeable proposal + group_keys guard."""

    def test_unmergeable_second_character_never_discards_independent_clara_restatement(self):
        text = write_text("Anne, Anne Stone, Clara, Miss Clara Hart, Clara Hart, Miles, Miles Vane")
        p1 = [("ANNE", [])]
        p2 = [("CLARA", ["MISS CLARA HART"])]
        p3 = [
            ("CLARA HART", ["MISS CLARA HART"]),
            ("CLARA", []),
            ("ANNE", ["ANNE STONE"]),
            ("ANNE STONE", []),
        ]
        for ordered in (p3, p3[::-1]):
            with self.subTest(ordered=ordered):
                cast, _, _, report = build_parts([p1, p2, ordered], text)
                self.assertEqual(["completed"] * 3, [w["status"] for w in report])
                self.assertTrue(is_one_row(cast, "CLARA", "CLARA HART"), cast)
                self.assertTrue(is_one_row(cast, "CLARA", "MISS CLARA HART"), cast)
                self.assertFalse(is_one_row(cast, "ANNE", "ANNE STONE"), cast)
        # Direct check: a bare row for a brand-new longer full name (ANNE STONE []) is not rewritten even alone.
        prior_anne = {"anne": ("anne", frozenset(), ("ANNE",))}
        anne_only = [{"name": "ANNE", "aliases": ["ANNE STONE"]}, {"name": "ANNE STONE", "aliases": []}]
        self.assertEqual(anne_only, paul_cast_identity._get_rows_with_known_names(anne_only, prior_anne, text))

    def test_unmergeable_multi_row_or_bare_alias_for_second_owner_preserves_first_owner_merge(self):
        text = write_text(
            "Clara, Miss Clara Hart, Clara Hart, Edward Bell, Edward, the cook, the old man, the landlady, Miss Bell"
        )
        # Case 1: Edward keeps two unmergeable rows while Clara has a valid restatement merge.
        cast_multi, _, _, rep_multi = build_parts(
            [
                [("CLARA", ["MISS CLARA HART"]), ("EDWARD BELL", ["THE COOK"])],
                [
                    ("CLARA HART", ["MISS CLARA HART"]),
                    ("CLARA", []),
                    ("EDWARD", ["EDWARD BELL", "THE OLD MAN"]),
                    ("EDWARD BELL", ["THE LANDLADY"]),
                ],
            ],
            text,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in rep_multi])
        self.assertTrue(is_one_row(cast_multi, "CLARA", "CLARA HART"), cast_multi)

        # Case 2: Edward's row carries a new alias that also appears as a bare row (MISS BELL []).
        cast_bare, _, _, rep_bare = build_parts(
            [
                [("CLARA", ["MISS CLARA HART"]), ("EDWARD BELL", ["THE COOK"])],
                [
                    ("CLARA HART", ["MISS CLARA HART"]),
                    ("CLARA", []),
                    ("EDWARD", ["EDWARD BELL"]),
                    ("EDWARD BELL", ["THE COOK", "MISS BELL"]),
                    ("MISS BELL", []),
                ],
            ],
            text,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in rep_bare])
        self.assertTrue(is_one_row(cast_bare, "CLARA", "CLARA HART"), cast_bare)

        # Case 3: Accent collision on Jose in the same part does not discard Clara's valid restatement merge.
        accent_text = write_text(
            "Clara, Miss Clara Hart, Clara Hart, Jose Moreno, Jose, José Moreno, José, el guardia"
        )
        prior_clara = ("clara", frozenset({"missclarahart"}), ("CLARA", "MISS CLARA HART"))
        prior_jose = ("josemoreno", frozenset({"elguardia"}), ("JOSE MORENO", "EL GUARDIA"))
        mixed_prior = {
            "clara": prior_clara,
            "missclarahart": prior_clara,
            "josemoreno": prior_jose,
            "elguardia": prior_jose,
        }
        mixed_rows = [
            {"name": "CLARA HART", "aliases": ["MISS CLARA HART"]},
            {"name": "CLARA", "aliases": []},
            {"name": "JOSE", "aliases": ["JOSE MORENO"]},
            {"name": "JOSÉ", "aliases": ["EL GUARDIA"]},
        ]
        proposed = paul_cast_identity._get_rows_with_known_names(mixed_rows, mixed_prior, accent_text)
        self.assertTrue(
            any({"CLARA", "CLARA HART", "MISS CLARA HART"} <= {r["name"], *r["aliases"]} for r in proposed),
            proposed,
        )
        self.assertIn({"name": "JOSE", "aliases": ["JOSE MORENO"]}, proposed)
        self.assertIn({"name": "JOSÉ", "aliases": ["EL GUARDIA"]}, proposed)

        # Case 4: Second owner whose changed row touches a contested alias does not block Clara's merge.
        contested_text = write_text(
            "Clara, Miss Clara Hart, Clara Hart, Edward Bell, Edward, the guard, the cook, Miles"
        )
        cast_contested, _, _, rep_contested = build_parts(
            [
                [("CLARA", ["MISS CLARA HART"]), ("EDWARD BELL", []), ("MILES", [GUARD])],
                [("EDWARD BELL", [GUARD]), ("MILES", [GUARD])],
                [
                    ("CLARA HART", ["MISS CLARA HART"]),
                    ("CLARA", []),
                    ("EDWARD", ["EDWARD BELL"]),
                    ("EDWARD BELL", [GUARD]),
                ],
            ],
            contested_text,
            clear=False,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in rep_contested])
        self.assertTrue(is_one_row(cast_contested, "CLARA", "CLARA HART"), cast_contested)

    @given(
        other_kind=st.sampled_from(("bare_longer", "two_new_descriptions", "bare_side_alias")),
        reversed_order=st.booleans(),
    )
    @example(other_kind="bare_longer", reversed_order=False)
    @example(other_kind="bare_longer", reversed_order=True)
    @example(other_kind="two_new_descriptions", reversed_order=False)
    @example(other_kind="bare_side_alias", reversed_order=False)
    def test_independent_unmergeable_owner_never_blocks_valid_clara_restatement(self, other_kind, reversed_order):
        """Property (#4812): adding an unmergeable proposal for Anne/Edward never prevents Clara's valid merge."""
        text = write_text(
            "Anne, Anne Stone, Clara, Miss Clara Hart, Clara Hart, Edward Bell, Edward, "
            "the cook, the old man, the landlady, Miss Bell"
        )
        clara_part3 = [("CLARA HART", ["MISS CLARA HART"]), ("CLARA", [])]
        if other_kind == "bare_longer":
            prior_parts = [[("ANNE", [])], [("CLARA", ["MISS CLARA HART"])]]
            extra = [("ANNE", ["ANNE STONE"]), ("ANNE STONE", [])]
        elif other_kind == "two_new_descriptions":
            prior_parts = [[("EDWARD BELL", ["THE COOK"])], [("CLARA", ["MISS CLARA HART"])]]
            extra = [("EDWARD", ["EDWARD BELL", "THE OLD MAN"]), ("EDWARD BELL", ["THE LANDLADY"])]
        else:
            prior_parts = [[("EDWARD BELL", ["THE COOK"])], [("CLARA", ["MISS CLARA HART"])]]
            extra = [("EDWARD", ["EDWARD BELL"]), ("EDWARD BELL", ["THE COOK", "MISS BELL"]), ("MISS BELL", [])]
        part3 = [*clara_part3, *extra]
        if reversed_order:
            part3 = list(reversed(part3))
        cast, _, _, report = build_parts([*prior_parts, part3], text)
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertTrue(is_one_row(cast, "CLARA", "CLARA HART"), cast)
        self.assertTrue(is_one_row(cast, "CLARA", "MISS CLARA HART"), cast)

    def test_get_people_member_in_group_keys_branch_skips_question(self):
        """Pin the `member in group_keys` half of `_get_people` where key itself is not a group key."""
        row_labels = {"theguard": GUARD, "thecrowd": UNSPACED, "miles": "MILES"}
        row_cast = [{"name": UNSPACED, "aliases": []}, {"name": "MILES", "aliases": []}]
        row_text = ENGLISH + " The speaker heard Thecrowd cheer. Thecrowd shouted. The guard answered."
        # Direct unit check: key is 'theguard' (not in group_keys, not closed), while member 'thecrowd'
        # has kind 'name' (not closed) and IS in group_keys.
        self.assertNotEqual("closed", paul_cast_identity._get_label_kind(UNSPACED, row_text))
        self.assertNotEqual("closed", paul_cast_identity._get_label_kind(GUARD, row_text))
        _, with_group, _ = paul_cast_identity._get_people(
            row_cast,
            [(1, ["theguard", "thecrowd", "miles"])],
            (),
            row_labels,
            row_text,
            group_keys=frozenset({"thecrowd"}),
        )
        self.assertEqual([], with_group)
        _, without_group, _ = paul_cast_identity._get_people(
            row_cast,
            [(1, ["theguard", "thecrowd", "miles"])],
            (),
            row_labels,
            row_text,
            group_keys=frozenset(),
        )
        self.assertEqual([(GUARD, [UNSPACED], ["MILES"])], without_group)

        # End-to-end incremental build where THECROWD becomes a group_key via THE CROWD.
        e2e_text = ENGLISH + " Thecrowd shouted. The crowd roared. The guard spoke to Miles."
        cast, _, model, report = build_parts(
            [
                [(CROWD, [])],
                [(UNSPACED, [])],
                [(GUARD, [UNSPACED, "MILES"])],
            ],
            e2e_text,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertEqual([], model.questions)
        self.assertFalse(is_one_row(cast, UNSPACED, "MILES"), cast)


class Issue4815CastEditorFollowupsTests(unittest.TestCase):
    """#4815: reload/refresh race, Hypothesis alias CSV round-trip, castListOpenRequested clears, i18n."""

    _node_proc = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        worker_script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path'), readline = require('readline');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const source = fs.readFileSync(process.argv[1], 'utf8');
const a = source.indexOf('let castListLoaded ='), b = source.indexOf('let characterAliasesLoaded', a);
const c = {
  currentBookFilename: 'book.txt', currentTabName: 'script',
  document: { getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] },
  escapeHtml: v => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(source.slice(a, b), c);
const unescapeHtml = s => String(s)
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', line => {
  if (!line) { return; }
  const req = JSON.parse(line);
  if (req.op === 'roundtrip') {
    const html = c.getCastListRowHtml({ name: 'ALICE', aliases: req.aliases });
    const match = /class="[^"]*cast-list-aliases[^"]*"[^>]*value="([^"]*)"/.exec(html);
    const attrVal = match ? unescapeHtml(match[1]) : '';
    const parsed = Array.from(c.parseCastListAliases(attrVal));
    process.stdout.write(JSON.stringify({ attrVal, parsed }) + '\n');
  } else if (req.op === 'parse') {
    const parsed = Array.from(c.parseCastListAliases(req.raw));
    process.stdout.write(JSON.stringify({ parsed }) + '\n');
  }
});
"""
        cls._node_proc = subprocess.Popen(
            ["node", "-e", worker_script, str(CORE_JS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        proc = cls._node_proc
        cls._node_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            finally:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
        super().tearDownClass()

    def _call_node_worker(self, payload):
        proc = self._node_proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        self.assertTrue(line, f"Node worker exited early (rc={proc.poll()})")
        return json.loads(line)

    def run_node(self, script):
        result = subprocess.run(
            ["node", "-e", script, str(CORE_JS)],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_roster_refresh_does_not_cancel_confirmed_conflict_reload(self):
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
const SHA1 = '1'.repeat(64), SHA2 = '2'.repeat(64), SHA3 = '3'.repeat(64);
const elements = {};
const el = id => elements[id] || (elements[id] = {
  style: {display: 'none'}, dataset: {}, _html: '', textContent: '', value: '', disabled: false,
  get innerHTML() { return this._html; },
  set innerHTML(v) {
    this._html = String(v);
    if (id === 'cast-list-panel') {
      const parsed = [];
      const re = /<div[^>]*cast-list-row[^>]*>[\s\S]*?<\/div>/g;
      let m;
      while ((m = re.exec(this._html)) !== null) {
        const nm = /class="[^"]*cast-list-name[^"]*"[^>]*value="([^"]*)"/.exec(m[0]);
        const al = /class="[^"]*cast-list-aliases[^"]*"[^>]*value="([^"]*)"/.exec(m[0]);
        if (nm && al) { parsed.push([nm[1], al[1]]); }
      }
      currentRows = parsed;
      const conflictMatch = /id="cast-list-conflict"[^>]*style="display:([^;"]+);?"/.exec(this._html);
      if (conflictMatch && elements['cast-list-conflict']) {
        elements['cast-list-conflict'].style.display = conflictMatch[1];
      }
    }
  },
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){},
});
let currentRows = [];
const pendingGets = [];
const toasts = [];
let confirmResult = true;
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {
    getElementById: el,
    querySelector: s => el(s.slice(1)),
    querySelectorAll: () => currentRows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {
    get: url => new Promise((resolve, reject) => pendingGets.push({url, resolve, reject})),
    post: async () => {
      const err = new Error('Conflict');
      err.status = 409;
      err.messageKey = 'error.cast_list.save_conflict';
      err.data = {cast_sha256: SHA2};
      throw err;
    },
  },
  escapeHtml: v => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  showToast: (msg, kind) => toasts.push([msg, kind]),
  showActionError(){},
  getActionErrorMessage: (title, e) => `${title}: ${e && e.message ? e.message : e}`,
  showConfirm: async () => confirmResult,
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'reload race assertions must finish'));
(async () => {
  // 1. Open editor with initial cast.
  const openP = c.loadCastList(true);
  pendingGets.shift().resolve({cast: [{name: 'ALICE', aliases: ['AL']}], count: 1, cast_sha256: SHA1});
  await openP;
  assert.deepStrictEqual(currentRows, [['ALICE', 'AL']]);

  // 2. Edit a row and trigger the 409 conflict banner.
  currentRows[0][1] = 'EDITED_DRAFT';
  await c.saveCastList();
  assert.strictEqual(el('cast-list-conflict').style.display, 'block');

  // 3. Click Reload and confirm; while the reload GET is in flight, a roster refresh starts.
  const reloadP = c.reloadConflictingCastList();
  for (let i = 0; i < 5; i++) { await null; }
  assert.strictEqual(pendingGets.length, 1, 'confirmed reload must start a GET');
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 2, 'roster refresh starts a fresh GET');

  // Stale reload GET resolves first; post-roster GET resolves second with the newest cast.
  pendingGets[0].resolve({cast: [{name: 'PRE_ROSTER', aliases: []}], count: 1, cast_sha256: SHA2});
  pendingGets[1].resolve({cast: [{name: 'POST_ROSTER', aliases: ['FRESH']}], count: 1, cast_sha256: SHA3});
  await reloadP;
  for (let i = 0; i < 10; i++) { await null; }

  assert.deepStrictEqual(currentRows, [['POST_ROSTER', 'FRESH']], 'editor must show the fresh post-roster cast');
  assert.strictEqual(el('cast-list-conflict').style.display, 'none', 'conflict banner must be gone after reload');

  // 4. Negative control: if the user edits rows AGAIN while a confirmed reload is in flight,
  //    a roster refresh must NOT overwrite the newer draft.
  pendingGets.length = 0;
  currentRows[0][1] = 'DRAFT_ONE';
  const reload2 = c.reloadConflictingCastList();
  for (let i = 0; i < 5; i++) { await null; }
  assert.strictEqual(pendingGets.length, 1);
  currentRows[0][1] = 'DRAFT_TWO_NEWER';
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 2);
  pendingGets[0].resolve({cast: [{name: 'OLD_SERVER', aliases: []}], count: 1, cast_sha256: SHA2});
  pendingGets[1].resolve({cast: [{name: 'NEW_SERVER', aliases: []}], count: 1, cast_sha256: SHA3});
  await reload2;
  for (let i = 0; i < 10; i++) { await null; }
  assert.deepStrictEqual(currentRows, [['POST_ROSTER', 'DRAFT_TWO_NEWER']], 'newer draft edits must stay protected');

  // 5. Negative control: if a confirmed reload fails, a later roster refresh must NOT wipe the kept draft.
  pendingGets.length = 0;
  currentRows[0][1] = 'DRAFT_AFTER_FAIL';
  const reload3 = c.reloadConflictingCastList();
  for (let i = 0; i < 5; i++) { await null; }
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().reject(Object.assign(new Error('offline'), {status: 503}));
  await reload3;
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().resolve({cast: [{name: 'SERVER_SHOULD_NOT_WIPE', aliases: []}], count: 1, cast_sha256: SHA3});
  for (let i = 0; i < 10; i++) { await null; }
  assert.deepStrictEqual(currentRows, [['POST_ROSTER', 'DRAFT_AFTER_FAIL']], 'failed reload must not arm future background overwrite');

  // 6. Negative control: if a non-forced read supersedes an in-flight confirmed reload,
  //    a later background roster refresh must NOT overwrite the kept draft.
  pendingGets.length = 0;
  currentRows[0][1] = 'DRAFT_SUPERSEDED';
  const reload4 = c.reloadConflictingCastList();
  for (let i = 0; i < 5; i++) { await null; }
  assert.strictEqual(pendingGets.length, 1);
  const nonForced = c.loadCastList(true);
  assert.strictEqual(pendingGets.length, 2);
  pendingGets[0].resolve({cast: [{name: 'STALE_RELOAD', aliases: []}], count: 1, cast_sha256: SHA2});
  pendingGets[1].resolve({cast: [{name: 'NON_FORCED_READ', aliases: []}], count: 1, cast_sha256: SHA2});
  await Promise.all([reload4, nonForced]);
  pendingGets.length = 0;
  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().resolve({cast: [{name: 'LATER_ROSTER_SHOULD_NOT_WIPE', aliases: []}], count: 1, cast_sha256: SHA3});
  for (let i = 0; i < 10; i++) { await null; }
  assert.deepStrictEqual(currentRows, [['POST_ROSTER', 'DRAFT_SUPERSEDED']], 'superseded non-forced read must clear armed force-reload snapshot');
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    @given(
        aliases=st.lists(
            st.text(
                alphabet=st.characters(
                    blacklist_categories=("Cs", "Cc"),
                    blacklist_characters="\r\n",
                ),
                min_size=1,
                max_size=20,
            ).map(str.strip).filter(bool),
            max_size=6,
        )
    )
    @example(aliases=["Smith, Jr."])
    @example(aliases=["Smith, Jr.", 'John "Red" Smith', '"Quoted"', ',,,', '"'])
    def test_alias_csv_round_trip_property(self, aliases):
        """Property (#4815): any trimmed alias list round-trips through getCastListRowHtml + parseCastListAliases."""
        result = self._call_node_worker({"op": "roundtrip", "aliases": aliases})
        self.assertEqual(aliases, result["parsed"], result)

    def test_alias_parser_handles_space_between_closing_quote_and_comma(self):
        result = self._call_node_worker({"op": "parse", "raw": '"Smith, Jr." , AL'})
        self.assertEqual(["Smith, Jr.", "AL"], result["parsed"])
        result2 = self._call_node_worker({"op": "parse", "raw": '  "Smith, Jr."  ,  "Bob, Sr."  ,  AL  '})
        self.assertEqual(["Smith, Jr.", "Bob, Sr.", "AL"], result2["parsed"])

    def test_cast_list_open_requested_clears_after_failed_read_and_after_delete(self):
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
const pendingGets = [];
let delDeferred = null;
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {getElementById: el, querySelector: s => el(s.slice(1)), querySelectorAll: () => []},
  API: {
    get: url => new Promise((resolve, reject) => pendingGets.push({url, resolve, reject})),
    del: () => new Promise(resolve => { delDeferred = resolve; }),
  },
  escapeHtml: String,
  showToast(){},
  showActionError(){},
  getActionErrorMessage: (title, e) => `${title}: ${e && e.message ? e.message : e}`,
  showConfirm: async () => true,
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'castListOpenRequested assertions must finish'));
(async () => {
  // 1. Failed read (:274): Edit click starts GET, GET rejects; later roster refresh must NOT open editor.
  const failRead = c.loadCastList(true);
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().reject(Object.assign(new Error('network error'), {status: 500}));
  await failRead;
  assert.strictEqual(el('cast-list-panel').style.display, 'none');

  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().resolve({cast: [{name: 'SHOULD_NOT_OPEN', aliases: []}], count: 1, cast_sha256: SHA1});
  for (let i = 0; i < 10; i++) { await null; }
  assert.strictEqual(el('cast-list-panel').style.display, 'none', 'failed read must clear castListOpenRequested');

  // 2. Delete (:500): Edit click sets castListOpenRequested=true while GET is in flight;
  //    user deletes the cast list, and a subsequent roster refresh must NOT reopen the closed editor.
  const openP = c.loadCastList(true);
  assert.strictEqual(pendingGets.length, 1);
  const delP = c.deleteCastList();
  for (let i = 0; i < 5; i++) { await null; }
  assert(delDeferred, 'delete must call API.del');
  delDeferred({status: 'deleted'});
  for (let i = 0; i < 5; i++) { await null; }
  // Resolve the post-delete loadCastList(false) GET and the earlier stale GET.
  while (pendingGets.length) {
    pendingGets.shift().resolve({cast: null, count: 0, cast_sha256: ''});
  }
  await Promise.all([openP, delP]);
  assert.strictEqual(el('cast-list-panel').style.display, 'none');

  c.refreshCastListAfterRoster();
  assert.strictEqual(pendingGets.length, 1);
  pendingGets.shift().resolve({cast: [{name: 'AFTER_DELETE', aliases: []}], count: 1, cast_sha256: SHA1});
  for (let i = 0; i < 10; i++) { await null; }
  assert.strictEqual(el('cast-list-panel').style.display, 'none', 'delete must clear castListOpenRequested');
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_aliases_placeholder_and_chinese_incremental_help_wording(self):
        for locale in LOCALES:
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                placeholder = catalog["script.cast_list.aliases-placeholder"]
                self.assertIn('"Smith, Jr."', placeholder)
        zh = json.loads((STATIC / "i18n" / "ui.zh-CN.json").read_text(encoding="utf-8"))
        self.assertIn("有争议的别名会被丢弃，构建会继续", zh["setup.cast.incremental.help"])
        self.assertNotIn("有争议的别名会被丢弃并继续构建", zh["setup.cast.incremental.help"])
        # Verify the inline JS fallback in app-eris-cast-list.js matches ui.en.json.
        en = json.loads((STATIC / "i18n" / "ui.en.json").read_text(encoding="utf-8"))
        js_text = (STATIC / "js" / "app-eris-cast-list.js").read_text(encoding="utf-8")
        self.assertIn(en["script.cast_list.aliases-placeholder"], js_text)


class Issue4710VoiceConfigSizeBoundTests(LibraryCase):
    """#4710: enforce 16 MiB serialized voice_config.json bound in cast apply and project line edits."""

    def test_saved_book_cast_apply_uses_compact_fallback_and_refuses_oversized_without_corruption(self):
        """_apply_cast_to_config_file and /api/voice_library/apply_bulk enforce MAX_VOICE_CONFIG_BYTES."""
        self.write_pools({"anna": {"name": "Anna", "config": {**TENOR, "description": "x" * 120}}})
        self.save_book("fits", {}, ["ANNA"])
        self.save_book("too_big", {}, ["ANNA"])
        fits_path = self.saved_file("fits")
        big_path = self.saved_file("too_big")

        # 1. Compact fallback: deep nested notes blow up indented JSON past the limit while compact fits.
        nested = [0] * 40
        for _ in range(12):
            nested = [nested]
        fits_path.write_text(json.dumps({"OTHER": {"notes": nested}}, separators=(",", ":")), encoding="utf-8")
        indented_size = len(json.dumps({"OTHER": {"notes": nested}, "ANNA": {**TENOR, "description": "x" * 120}}, indent=2))
        compact_size = len(json.dumps({"OTHER": {"notes": nested}, "ANNA": {**TENOR, "description": "x" * 120}}, separators=(",", ":")))
        # Pick a limit strictly between compact and indented size (with headroom for metadata keys).
        limit = compact_size + 500
        self.assertGreater(indented_size, limit)
        big_path.write_text(json.dumps({"OTHER": {"notes": "n" * (limit + 200)}}, separators=(",", ":")), encoding="utf-8")
        # Shrink big_path below limit initially so applying Anna pushes it over the limit!
        big_path.write_text(json.dumps({"OTHER": {"notes": "n" * (limit - 40)}}, separators=(",", ":")), encoding="utf-8")
        big_before = big_path.read_bytes()

        with patch.object(store, "MAX_VOICE_CONFIG_BYTES", limit):
            results = self.get_answer(
                "POST", "/api/voice_library/apply_bulk",
                cast="series", mapping={"ANNA": "anna"}, script_names=["fits", "too_big"],
            )["results"]
        by_name = {item["name"]: item for item in results}
        self.assertEqual(["ANNA"], by_name["fits"]["applied"], by_name["fits"])
        self.assertLessEqual(fits_path.stat().st_size, limit)
        self.assertEqual(nested, json.loads(fits_path.read_text(encoding="utf-8"))["OTHER"]["notes"])
        self.assertEqual([], by_name["too_big"]["applied"])
        self.assertIn("The voices were not saved", by_name["too_big"]["error"])
        self.assertEqual(big_before, big_path.read_bytes(), "oversized saved-book apply must leave voice_config.json untouched")

    def test_current_book_cast_apply_refuses_oversized_without_modifying_files(self):
        self.write_pools({"anna": {"name": "Anna", "config": {**TENOR, "description": "y" * 200}}})
        self.write_book({"OTHER": {"description": "z" * 150}}, ["ANNA"])
        match = self.get_answer("POST", "/api/voice_library/match", name="series")
        before = self.config.read_bytes()
        with patch.object(store, "MAX_VOICE_CONFIG_BYTES", 240):
            reply = self.send(
                "POST", "/api/voice_library/apply",
                cast="series", mapping={"ANNA": "anna"}, book_token=match["book_token"],
            )
        self.assertEqual(400, reply.status_code, reply.text)
        self.assertIn("The voices were not saved", reply.json()["detail"])
        self.assertEqual(before, self.config.read_bytes())

        # Unrelated damaged character must not mask a size-limit refusal as a damaged-voice 409 error.
        self.write_book({"OTHER": {"description": "z" * 150}, "BROKEN": "not-a-dict"}, ["ANNA"])
        damaged_before = self.config.read_bytes()
        match2 = self.get_answer("POST", "/api/voice_library/match", name="series")
        with patch.object(store, "MAX_VOICE_CONFIG_BYTES", 240):
            reply2 = self.send(
                "POST", "/api/voice_library/apply",
                cast="series", mapping={"ANNA": "anna"}, book_token=match2["book_token"],
            )
        self.assertEqual(400, reply2.status_code, reply2.text)
        self.assertIn("The voices were not saved", reply2.json()["detail"])
        self.assertEqual(damaged_before, self.config.read_bytes())

    def test_project_delete_and_restore_chunk_enforce_size_bound_and_compact_fallback(self):
        """app/project.py delete_chunk & restore_chunk enforce MAX_VOICE_CONFIG_BYTES on voice_config.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks = [
                {"id": 0, "uid": "u0", "speaker": "ALICE", "text": "Line zero.", "status": "pending", "audio_path": None},
                {"id": 1, "uid": "u1", "speaker": "ALICE", "text": "Line one.", "status": "pending", "audio_path": None},
                {"id": 2, "uid": "u2", "speaker": "ALICE", "text": "Line two.", "status": "pending", "audio_path": None},
            ]
            chunks_path = root / "chunks.json"
            voice_path = root / "voice_config.json"
            chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

            # Timeline anchor on line 1 moves when line 1 is deleted, triggering a voice_config.json write.
            nested = [0] * 35
            for _ in range(10):
                nested = [nested]
            base_voices = {
                "ALICE": {
                    "type": "custom",
                    "voice": "Serena",
                    "version_timeline": [{"from_index": 1, "anchor_uid": "u1", "version_id": "v1"}],
                    "notes": nested,
                }
            }
            compact_bytes = json.dumps(base_voices, separators=(",", ":")).encode("utf-8")
            indented_bytes = json.dumps(base_voices, indent=2).encode("utf-8")
            self.assertGreater(len(indented_bytes), len(compact_bytes) + 1000)

            pm = project.ProjectManager(str(root))

            # 1. Oversized on delete_chunk: refuse cleanly without changing chunks.json or voice_config.json.
            small_voices = {
                "ALICE": {
                    "type": "custom",
                    "voice": "Serena",
                    "version_timeline": [{"from_index": 1, "anchor_uid": "u1", "version_id": "v1"}],
                }
            }
            voice_path.write_text(json.dumps(small_voices, separators=(",", ":")), encoding="utf-8")
            before_chunks, before_voices = chunks_path.read_bytes(), voice_path.read_bytes()
            limit = len(before_voices) + 60
            oversized_moved = {**small_voices, "EXTRA": {"notes": "n" * (limit + 200)}}
            with (
                patch.object(store, "MAX_VOICE_CONFIG_BYTES", limit),
                patch.object(
                    project.ProjectManager._get_timeline_module(),
                    "get_voices_without_line",
                    return_value=(oversized_moved, [{"kind": "shift"}]),
                ),
            ):
                with self.assertRaises(store.VoiceConfigTooLargeError):
                    pm.delete_chunk(1)
            self.assertEqual(before_chunks, chunks_path.read_bytes(), "refused delete must leave chunks.json untouched")
            self.assertEqual(before_voices, voice_path.read_bytes(), "refused delete must leave voice_config.json untouched")

            # 2. Compact fallback on delete_chunk: indented > limit, compact <= limit -> writes compact JSON <= limit.
            voice_path.write_bytes(compact_bytes)
            mid_limit = len(compact_bytes) + 200
            self.assertLess(mid_limit, len(indented_bytes))
            with patch.object(store, "MAX_VOICE_CONFIG_BYTES", mid_limit):
                deleted, updated_chunks = pm.delete_chunk(1)
            self.assertEqual(2, len(updated_chunks))
            self.assertLessEqual(voice_path.stat().st_size, mid_limit)
            self.assertEqual(nested, store.read_voice_config(voice_path)["ALICE"]["notes"])

            # 3. Oversized on restore_chunk: refuse cleanly without corrupting chunks.json or voice_config.json.
            after_del_chunks, after_del_voices = chunks_path.read_bytes(), voice_path.read_bytes()
            # Ensure restore pushes voices over restore_limit while existing file <= restore_limit.
            restore_limit = len(after_del_voices) + 40
            oversized_restored = {**store.read_voice_config(voice_path), "EXTRA": {"notes": "r" * (restore_limit + 200)}}
            with (
                patch.object(store, "MAX_VOICE_CONFIG_BYTES", restore_limit),
                patch.object(
                    project.ProjectManager._get_timeline_module(),
                    "get_voices_with_line",
                    return_value=oversized_restored,
                ),
            ):
                with self.assertRaises(store.VoiceConfigTooLargeError):
                    pm.restore_chunk(1, deleted)
            self.assertEqual(after_del_chunks, chunks_path.read_bytes(), "refused restore must leave chunks.json untouched")
            self.assertEqual(after_del_voices, voice_path.read_bytes(), "refused restore must leave voice_config.json untouched")

            # 4. Compact fallback on restore_chunk: succeeds compactly within mid_limit.
            with patch.object(store, "MAX_VOICE_CONFIG_BYTES", mid_limit):
                restored_chunks = pm.restore_chunk(1, deleted)
            self.assertEqual(3, len(restored_chunks))
            self.assertLessEqual(voice_path.stat().st_size, mid_limit)
            self.assertEqual(nested, store.read_voice_config(voice_path)["ALICE"]["notes"])

            # 5. Rollback compactness: if chunks replace fails after publish_voices wrote compact JSON,
            #    rollback restores saved_voices compactly without exceeding mid_limit.
            voice_path.write_bytes(compact_bytes)
            chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

            def fail_after_before_replace(rows, *, uids_backfilled=False, before_replace=None):
                if before_replace is not None:
                    before_replace()
                raise OSError("simulated replace failure")

            with (
                patch.object(store, "MAX_VOICE_CONFIG_BYTES", mid_limit),
                patch.object(pm, "_save_chunks_locked", side_effect=fail_after_before_replace),
            ):
                with self.assertRaises(OSError):
                    pm.delete_chunk(1)
            self.assertLessEqual(voice_path.stat().st_size, mid_limit)
            self.assertEqual(base_voices, store.read_voice_config(voice_path))

    @given(
        note_len=st.integers(min_value=0, max_value=400),
        limit=st.integers(min_value=120, max_value=600),
    )
    @example(note_len=300, limit=200)
    @example(note_len=20, limit=500)
    def test_cast_apply_to_config_file_respects_size_limit_property(self, note_len, limit):
        """Property (#4710): _apply_cast_to_config_file never writes a file exceeding limit when starting within limit."""
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "book.voice_config.json"
            config_path.write_text("{}", encoding="utf-8")
            lib = {
                "casts": {
                    "series": {
                        "members": {
                            "anna": {
                                "name": "Anna",
                                "config": {**TENOR, "description": "n" * note_len},
                            }
                        }
                    }
                },
                "shared": {},
                "favorites": [],
            }
            with patch.object(store, "MAX_VOICE_CONFIG_BYTES", limit):
                try:
                    applied, _, _ = voice_library._apply_cast_to_config_file(
                        str(config_path), lib, "series", {"ANNA": "anna"}, chars={"ANNA": 3},
                    )
                except store.VoiceConfigTooLargeError:
                    self.assertEqual(b"{}", config_path.read_bytes())
                    return
            self.assertEqual(["ANNA"], applied)
            self.assertLessEqual(config_path.stat().st_size, limit)


class Issue4816CastVoicesFollowupsTests(OfferCase):
    """#4816: article-less unclear fallback, linear misread-name matching, exact Casting stale key + wording."""

    def test_articleless_unclear_label_matches_article_bearing_description_behavior(self):
        """OLD MAN (stored in unclear) behaves identically to A MAN IN THE YARD when other description is dropped."""
        for label in (YARD, "OLD MAN"):
            with self.subTest(label=label, case="other_description_dropped"):
                built = [row("TOM"), row(label, "THE BAKER"), row("MABEL")]
                edited = [row("TOM"), row("MABEL", label, "HARRY REED")]
                self.write_cast(*built, dropped_aliases=[dropped("TOM", label, _DESCRIPTION_JOIN_REASON)])
                self.edit_cast(*edited)
                self.write_book({label: OLD}, ["TOM", "HARRY REED"])
                self.assertEqual([(label, ["TOM", "HARRY REED"])], self.names())

            with self.subTest(label=label, case="other_description_kept"):
                built = [row("TOM"), row(label, "THE BAKER"), row("MABEL")]
                edited = [row("TOM"), row("THE BAKER"), row("MABEL", label, "HARRY REED")]
                self.write_cast(*built, dropped_aliases=[dropped("TOM", label, _DESCRIPTION_JOIN_REASON)])
                self.edit_cast(*edited)
                self.write_book({label: OLD}, ["TOM", "HARRY REED"])
                self.assertEqual([(label, ["HARRY REED"])], self.names())

    def test_misread_name_lookup_avoids_repeated_tuple_hashing_and_scales_linearly(self):
        """_get_speakers_with_misread_name returns early when unmatched and keys by id(labels) without hashing tuples."""
        class CountingTuple(tuple):
            hash_calls = 0

            def __hash__(self):
                type(self).hash_calls += 1
                return super().__hash__()

        class CountingDict(dict):
            item_scans = 0

            def items(self):
                type(self).item_scans += 1
                return super().items()

        wide_labels = CountingTuple(f"ÉLIAS {i}" for i in range(4000))
        speaker_labels = CountingDict({label: wide_labels for label in wide_labels})
        forms = [voice_library._get_misread_forms(label) for label in wide_labels]
        # Build row_forms keyed by id(labels) as get_earlier_voices does.
        row_forms = {id(wide_labels): forms}

        CountingTuple.hash_calls = 0
        CountingDict.item_scans = 0
        unmatched_name = "ЖОРЖ НЕИЗВЕСТНЫЙ"
        for _ in range(50):
            self.assertEqual([], voice_library._get_speakers_with_misread_name(unmatched_name, speaker_labels, row_forms))
        self.assertEqual(0, CountingTuple.hash_calls, "unmatched lookup must not hash the N-element tuple")
        self.assertEqual(0, CountingDict.item_scans, "empty matched set must return early without scanning speaker_labels")

        misread_match = "ÉLIAS 7".encode("utf-8").decode("cp1252").upper()
        matched_speakers = voice_library._get_speakers_with_misread_name(misread_match, speaker_labels, row_forms)
        self.assertEqual(4000, len(matched_speakers))
        self.assertEqual(0, CountingTuple.hash_calls, "matched lookup must key by id(labels), never hashing tuples")

        # End-to-end get_earlier_voices with 4,000 aliases and 50 non-listed non-ASCII old voices stays linear.
        aliases = [f"ÉLIAS {i}" for i in range(4000)]
        document = {
            "cast": [row("TOM"), row("MABEL", *aliases)],
            "provenance": {"built_cast": [row("TOM"), row("MABEL", *aliases)], "dropped_aliases": []},
        }
        speakers = ["TOM", "MABEL", *aliases]
        old_voices = {f"ЖОРЖ {i}": OLD for i in range(50)}
        old_voices[misread_match] = OLD
        # Count _is_misread_form calls: linear in (old_voices * unique_aliases), zero quadratic speaker_labels hashing.
        offers = voice_library.get_earlier_voices(document, old_voices, speakers)
        self.assertEqual([{"name": misread_match, "speakers": ["MABEL", *aliases]}], offers)

    def test_casting_page_matches_exact_stale_key_and_uses_casting_specific_wording(self):
        root = REPO_ROOT
        code = r"""
const staleMsg = 'The cast or book changed. Select Review saved cast for active book again before submitting these matches.';
// 1. Exact match safety.voice.cast_changed_apply replaces review panel with Casting-specific wording.
const env1 = await open({}, refuse('Server stale.', 'safety.voice.cast_changed_apply'));
await env1.apply();
assert.equal(env1.panel.textContent, staleMsg);
assert.deepEqual([env1.panel.querySelectorAll('button').length, env1.panel.querySelectorAll('select').length], [0, 0]);
assert.deepEqual(env1.errors, [['Apply collection', 'Server stale.']]);

// 2. Prefix/suffix look-alike keys must NOT match (exact equality, not /\.cast_changed_apply$/ regex).
for (const fakeKey of ['other.cast_changed_apply', 'x.safety.voice.cast_changed_apply', 'safety.voice.cast_changed_apply.extra']) {
    const envFake = await open({}, refuse('Fake key.', fakeKey));
    const review = envFake.panel.children[0], btn = envFake.panel.querySelector('button');
    await envFake.apply();
    assert.equal(envFake.panel.children[0], review, 'non-exact key must keep the review panel: ' + fakeKey);
    assert.equal(btn.disabled, false);
}
"""
        page = subprocess.run(
            ["node", "-", str(root)],
            input=CASTING_PAGE + "(async () => {" + code
            + "})().catch(error => { console.error(error); process.exitCode = 1; });",
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, page.returncode, page.stderr)

        # Verify all 4 locales define safety.casting.cast_changed_apply naming each locale's casting.saved.review label.
        for locale in LOCALES:
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                self.assertIn("safety.casting.cast_changed_apply", catalog)
                button_label = catalog["casting.saved.review"]
                note_text = catalog["safety.casting.cast_changed_apply"]
                self.assertIn(button_label, note_text)
                self.assertNotEqual(catalog["safety.voice.cast_changed_apply"], note_text)


class Issue4820MultilingualGroupGuardFollowupsTests(unittest.TestCase):
    """#4820: bare initial E, Korean 들 names, Japanese two-role commas, Korean name+job, Italian plural surnames."""

    def test_bare_middle_initial_e_stays_single_while_it_pt_es_pairs_stay_groups(self):
        for single in (
            "JOHN E GABRIEL",
            "ROBERT E LA FOLLETTE",
            "Robert E La Follette",
            "John E Gabriel",
            "WILLIAM E LA CROIX",
            "MARY E CLARA",
            "THOMAS E BRUNO",
            "MR. JOHN E GABRIEL",
            "MR. JOHN E LUIGI",
            "DR. ROBERT E LA FOLLETTE",
            "ROBERT E O'BRIEN",
            "JOHN E SU",
            "JOHN E SU LIN",
            "Robert E Lee",
            "Eduardo Dato e Iradier",
        ):
            with self.subTest(single=single):
                self.assertIs(False, speaker_identity.is_group_speaker_label(single))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(single))
                self.assertIs(True, three_pass_generate.is_cast_alias_allowed(single, "ALICE"))

        for group in (
            "Marco e Lucia",
            "MARCO E LUCIA",
            "MARIO E LUIGI",
            "LUCA E GIULIA",
            "RENZO E LUCIA",
            "DANTE E BEATRICE",
            "ROMEO E GIULIETTA",
            "LUCAS E MARIA",
            "FABIO E ELENA",
            "TOMMASO E MARCO",
            "GIANNI E PAOLO",
            "LEONARDO E MATTEO",
            "GABRIELE E PAOLO",
            "MARIO ROSSI E LUCIA",
            "CORRADO E LUIGI",
            "CORRADO ROSSI E MARIA",
            "Paolo e Francesca",
            "il re e la regina",
            "un uomo e una donna",
            "signor Rossi e signora Rossi",
            "João e Maria",
            "Pedro e Ana",
            "o homem e a mulher",
            "senhor Silva e senhora Silva",
            "Juan e Inés",
            "Carlos e Isabel",
            "Elena e Irene",
            "padre e hijo",
            "madre e hija",
            "Marco e la regina",
            "Henry e il re",
            "Henry e la regina",
            "Henry e a mulher",
            "l'uomo e la donna",
        ):
            with self.subTest(group=group):
                self.assertIs(True, speaker_identity.is_group_speaker_label(group))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(group))

    def test_korean_personal_names_ending_in_deul_stay_single_while_plurals_stay_groups(self):
        for single in ("김산들", "강버들", "박산들", "이버들", "최한들", "정산들", "남궁산들", "실버들", "버들", "산들", "아들", "큰아들"):
            with self.subTest(single=single):
                self.assertIs(False, speaker_identity.is_group_speaker_label(single))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(single))
                self.assertIs(True, three_pass_generate.is_cast_alias_allowed(single, "ALICE"))

        for group in (
            "사람들", "병사들", "학생들", "마을 사람들", "아들들", "친구들", "식구들",
            "멤버들", "드라이버들", "양반들", "괴한들", "악한들", "나한들", "선한들", "천한들",
            "화가들", "작가들", "후보들", "바보들", "진보들", "하늘들",
        ):
            with self.subTest(group=group):
                self.assertIs(True, speaker_identity.is_group_speaker_label(group))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(group))

    def test_japanese_comma_joined_two_role_labels_flagged_as_groups(self):
        for group in (
            "村人、隊長", "隊長、村人", "村人，隊長", "村人,隊長",
            "兵士、隊長", "衛兵、隊長", "盗賊、隊長", "旅人、隊長", "町人、隊長", "仲間、隊長", "貴族、隊長",
            "騎士、隊長", "老師、校長", "王様、隊長", "奥様、隊長", "国王，王后",
        ):
            with self.subTest(group=group):
                self.assertIs(True, speaker_identity.is_group_speaker_label(group))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(group))
                self.assertIs(False, three_pass_generate.is_cast_alias_allowed(group, "ALICE"))

        for single in ("太郎、隊長", "佐藤、課長", "鈴木一郎、探偵", "隊長、太郎", "花子、姫", "张三，队长", "王明，老师"):
            with self.subTest(single=single):
                self.assertIs(False, speaker_identity.is_group_speaker_label(single))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(single))

    def test_korean_name_plus_job_outside_closed_suffixes_stays_single_while_two_speakers_stay_groups(self):
        for single in (
            "김철수, 농부", "이민호, 학생", "최지훈, 화가", "박영희, 어부",
            "김철수, 시인", "이민호, 목수", "최지훈, 상인", "박영희, 대학생",
            "김철수, 탐험가", "이민호, 예술가", "최지훈, 경비원",
            "김철수, 주인공", "김철수, 공무원", "김철수, 연구원", "김철수, 소설가",
            "김철수, 정치가", "김철수, 지휘자", "김철수, 성직자", "김철수, 방문객",
            "김철수, 안내인", "김철수, 여학생", "김철수, 남학생", "김철수, 신입생",
            "김철수, 은행원", "김철수, 우체부", "철수, 농부",
            "농부, 김철수", "김철수, 대장", "김철수, 대장장이", "박영희, 간호사",
            "김철수, 마을 대장장이", "이순신, 조선의 장군",
            "올가, 공주", "에드가, 왕자", "헬가, 박사", "올가, 대장", "에드가, 선생님", "올가, 왕비",
            "김철수, 비서", "김철수, 신부님", "김철수, 화가, 시인",
        ):
            with self.subTest(single=single):
                self.assertIs(False, speaker_identity.is_group_speaker_label(single))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(single))
                self.assertIs(True, three_pass_generate.is_cast_alias_allowed(single, "ALICE"))

        for group in (
            "김철수, 박영희", "이민호, 최지훈", "철수，영희", "철수, 영희",
            "김철수, 영희", "박영희, 철수", "이민호, 지수", "김철수, 미나", "김철수, 알리스",
            "김지원, 박서원", "김영자, 이순자",
            "올가, 마샤", "올가, 이리나", "타티아나, 올가", "캐서린, 에드가", "히스클리프, 에드가",
            "에드먼드, 에드가", "헬가, 안나", "잉가, 마리아", "알라딘, 아부", "노부, 아키라",
            "공길, 장생", "김영부, 박철수", "루가, 마태", "베가, 알타이르",
            "형, 동생", "언니, 동생", "오빠, 동생", "누나, 동생", "신랑, 신부",
            "노인, 소년", "노인, 소녀", "어부, 아내", "농부, 아내", "군인, 아내",
            "학생, 어머니", "학생, 아버지", "학생, 아이", "선생님, 어머니", "의사, 어머니",
            "하인, 아가씨", "시녀, 아가씨", "주인, 아가씨", "거지, 아이", "상인, 소년",
            "왕, 왕비", "사장, 비서", "김철수, 박영희, 농부", "김철수, 박영희, 대장",
            "농부, 학생", "주인공, 농부", "남학생, 학생", "공무원, 학생", "성직자, 농부",
            "농부, 대장", "학생, 교수", "대장, 부대장", "병사, 대장",
        ):
            with self.subTest(group=group):
                self.assertIs(True, speaker_identity.is_group_speaker_label(group))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(group))

    def test_italian_plural_noun_surnames_stay_single_while_article_plurals_stay_groups(self):
        for full_name, surname in (
            ("MARIO VICINI", "VICINI"),
            ("MARIO CITTADINI", "CITTADINI"),
            ("LUCA CONSIGLIO", "CONSIGLIO"),
            ("PIETRO MONACI", "MONACI"),
        ):
            with self.subTest(surname=surname):
                self.assertIs(False, speaker_identity.is_group_speaker_label(surname))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(surname))
                self.assertIs(True, speaker_identity.is_speaker_merge_allowed(surname, full_name))
                text = f"{full_name.title()} spoke. {surname.title()} nodded."
                cast, _, _ = paul_cast_parts.request_incremental_cast(
                    _CannedClient([[{"name": full_name, "aliases": [surname]}]]),
                    "fixture",
                    text,
                    len(text) + 10,
                    1000,
                )
                self.assertEqual([frozenset({full_name, surname})], _row_sets(cast))

        for group in ("I VICINI", "I CITTADINI", "IL CONSIGLIO", "I MONACI", "DUE MONACI", "TUTTI I CITTADINI", "LE GUARDIE", "I SOLDATI"):
            with self.subTest(group=group):
                self.assertIs(True, speaker_identity.is_group_speaker_label(group))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(group))

    @given(
        surname=st.sampled_from(("김", "이", "박", "최", "정", "강", "조", "윤", "장", "한")),
        given_name=st.sampled_from(("산들", "버들", "한들", "보들")),
    )
    @example(surname="김", given_name="산들")
    @example(surname="강", given_name="버들")
    def test_korean_surname_plus_singular_deul_given_name_never_flags_group(self, surname, given_name):
        label = surname + given_name
        self.assertIs(False, speaker_identity.is_group_speaker_label(label))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))

    @given(
        s1=st.sampled_from(("김", "이", "박", "최", "정")),
        g1=st.sampled_from(("철수", "민호", "지훈", "영희", "수진")),
        job=st.sampled_from(("농부", "학생", "화가", "어부", "목수", "상인", "시인", "작가", "대학생", "탐험가")),
        comma=st.sampled_from((", ", "，", ",")),
    )
    @example(s1="김", g1="철수", job="농부", comma=", ")
    @example(s1="이", g1="민호", job="학생", comma=", ")
    @example(s1="최", g1="지훈", job="화가", comma=", ")
    def test_korean_full_name_plus_job_stays_single_property(self, s1, g1, job, comma):
        label = f"{s1}{g1}{comma}{job}"
        self.assertIs(False, speaker_identity.is_group_speaker_label(label))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_hard_invariants_cast_builder_version_and_take_code_identity(self):
        self.assertEqual(6, cast_list.CAST_BUILDER_VERSION)
        digest = take_code_identity.get_take_code_sha256()
        self.assertEqual(64, len(digest))
        self.assertTrue(all(ch in "0123456789abcdef" for ch in digest), digest)
        # ProjectManager._save_chunks_with_voices_locked must stay outside covered take-code definitions (#4710).
        app_dir = REPO_ROOT / "app"
        code = take_code_identity._read_take_code(
            lambda name: next((p.read_bytes() for p in (app_dir / f"{name}.py", REPO_ROOT / f"{name}.py") if p.is_file()), None)
        )
        self.assertNotIn("project.ProjectManager._save_chunks_with_voices_locked", code.found)


if __name__ == "__main__":
    unittest.main()
