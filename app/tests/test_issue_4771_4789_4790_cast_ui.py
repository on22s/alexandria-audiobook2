"""Regression tests for #4771, #4789, and #4790 (cast UI state, i18n, earlier voices, concurrency, and startup warnings).

All test inputs are synthetic.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cast_list import CAST_BUILDER_VERSION, get_cast_list_path, save_cast_list
from routers import ruijerd_script_review, voice_library
from tests.frontend_source import build_frontend_js_dir
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_cast_apply_keeps_voices import BASS, ApplyCase
from tests.test_earlier_voice_offers import OLD, PLAIN, row
from tests.test_issue_4705_cast_older_reading import POLISH, RUSSIAN, build_document, get_misread, patch_reading
from tests.test_task_log_redaction import assert_private_free, make_root, run_task, run_three_pass
from tests.test_voice_collisions import api_client
import three_pass_generate as tp
from utils import atomic_json_write

STATIC = Path(__file__).resolve().parent.parent / "static"
JS_DIR = build_frontend_js_dir()
CORE_JS = JS_DIR / "app-core.js"


class CastListClientCase(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "book.txt"
        self.source.write_text("Synthetic story text for cast concurrency checks.", encoding="utf-8")
        atomic_json_write({"input_file_path": str(self.source)}, self.root / "state.json")
        self.cast_path = Path(get_cast_list_path(str(self.source), str(self.root)))
        save_cast_list(str(self.cast_path), [{"name": "ALICE", "aliases": []}])
        data_patch = patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root))
        data_patch.__enter__()
        self.addCleanup(data_patch.__exit__, None, None, None)
        client_ctx = api_client(ruijerd_script_review.router)
        self.client = client_ctx.__enter__()
        self.addCleanup(client_ctx.__exit__, None, None, None)


class CastListOptimisticConcurrencyTests(CastListClientCase):
    """#4790 item 1: GET /api/cast_list returns cast_sha256 and POST /api/cast_list validates expected_cast_sha256."""

    def test_get_returns_exact_cast_sha256_and_post_validates_expected_digest(self):
        before_bytes = self.cast_path.read_bytes()
        expected_sha = hashlib.sha256(before_bytes).hexdigest()
        got = self.client.get("/api/cast_list")
        self.assertEqual(200, got.status_code)
        self.assertEqual(expected_sha, got.json()["cast_sha256"])

        # Matching expected_cast_sha256 succeeds and returns the new file digest.
        updated = [{"name": "ALICE", "aliases": ["AL"]}, {"name": "BOB", "aliases": []}]
        saved = self.client.post("/api/cast_list", json={"cast": updated, "expected_cast_sha256": expected_sha})
        self.assertEqual(200, saved.status_code, saved.text)
        new_bytes = self.cast_path.read_bytes()
        new_sha = hashlib.sha256(new_bytes).hexdigest()
        self.assertNotEqual(expected_sha, new_sha)
        self.assertEqual(new_sha, saved.json()["cast_sha256"])

        # Stale expected_cast_sha256 returns 409 Conflict with localized message_key and leaves file untouched.
        stale = self.client.post("/api/cast_list", json={"cast": [{"name": "CHARLIE", "aliases": []}],
                                                         "expected_cast_sha256": expected_sha})
        self.assertEqual(409, stale.status_code, stale.text)
        body = stale.json()
        self.assertEqual("error.cast_list.save_conflict", body["message_key"])
        self.assertEqual({"cast_sha256": new_sha}, body["data"])
        self.assertEqual(new_bytes, self.cast_path.read_bytes())

        # Omitting expected_cast_sha256 stays backward compatible.
        compat = self.client.post("/api/cast_list", json={"cast": [{"name": "CHARLIE", "aliases": []}]})
        self.assertEqual(200, compat.status_code, compat.text)
        self.assertEqual(hashlib.sha256(self.cast_path.read_bytes()).hexdigest(), compat.json()["cast_sha256"])

    def test_absent_and_deleted_cast_concurrency_and_validation(self):
        self.cast_path.unlink()
        self.assertEqual({"cast": None}, self.client.get("/api/cast_list").json())

        # Stale hash against deleted file refuses with 409 and data.cast_sha256 = None.
        deleted_conflict = self.client.post("/api/cast_list", json={
            "cast": [{"name": "ALICE", "aliases": []}],
            "expected_cast_sha256": "a" * 64,
        })
        self.assertEqual(409, deleted_conflict.status_code)
        self.assertEqual("error.cast_list.save_conflict", deleted_conflict.json()["message_key"])
        self.assertEqual({"cast_sha256": None}, deleted_conflict.json()["data"])
        self.assertFalse(self.cast_path.exists())

        # Empty expected_cast_sha256 succeeds when no cast file exists yet.
        created = self.client.post("/api/cast_list", json={
            "cast": [{"name": "ALICE", "aliases": []}],
            "expected_cast_sha256": "",
        })
        self.assertEqual(200, created.status_code, created.text)
        created_sha = hashlib.sha256(self.cast_path.read_bytes()).hexdigest()
        self.assertEqual(created_sha, created.json()["cast_sha256"])

        # Empty expected_cast_sha256 now conflicts because the cast file exists.
        exists_conflict = self.client.post("/api/cast_list", json={
            "cast": [{"name": "BOB", "aliases": []}],
            "expected_cast_sha256": "",
        })
        self.assertEqual(409, exists_conflict.status_code)
        self.assertEqual({"cast_sha256": created_sha}, exists_conflict.json()["data"])

        # Malformed digests fail validation with 422.
        for bad_digest in ("not-a-sha", "A" * 64, "a" * 63, 123, True):
            with self.subTest(bad_digest=bad_digest):
                resp = self.client.post("/api/cast_list", json={
                    "cast": [{"name": "ALICE", "aliases": []}],
                    "expected_cast_sha256": bad_digest,
                })
                self.assertEqual(422, resp.status_code, resp.text)


class DamagedCastSaveTests(CastListClientCase):
    """A cast file that nothing else changed must not look like a conflict, even if the app cannot read its names."""

    def test_editor_can_replace_a_damaged_cast_file_without_a_false_conflict(self):
        for label, raw in (("cut off", b'{"cast": [{"name"'), ("not UTF-8", b'{"cast": [{"name": "\xff"}]}'),
                           ("empty", b""), ("bare list", b'[{"name": "ALICE", "aliases": []}]')):
            with self.subTest(label=label):
                self.cast_path.write_bytes(raw)
                got = self.client.get("/api/cast_list").json()
                self.assertEqual({"cast": None, "cast_sha256": hashlib.sha256(raw).hexdigest()}, got)
                saved = self.client.post("/api/cast_list", json={
                    "cast": [{"name": "ALICE", "aliases": []}], "expected_cast_sha256": got["cast_sha256"]})
                self.assertEqual(200, saved.status_code, saved.text)

    def test_save_reports_an_unreadable_cast_file_and_keeps_it(self):
        before = self.cast_path.read_bytes()
        with patch.object(Path, "read_bytes", side_effect=PermissionError(13, "synthetic denial")):
            refused = self.client.post("/api/cast_list", json={"cast": [{"name": "BOB", "aliases": []}]})
        self.assertEqual(409, refused.status_code, refused.text)
        self.assertNotIn(str(self.root), refused.text)
        self.assertEqual(before, self.cast_path.read_bytes())


class OlderCastNoticeLocaleTests(unittest.TestCase):
    """#4789 item 1: all 4 locales explain both merged rows and misspelled/mis-decoded names."""

    KEY = "script.cast_list.older-version"
    EXPECTATIONS = {
        "en": (r"two characters in one row", r"misspelled.*mis-decoded|mis-decoded.*misspelled"),
        "es-419": (r"dos personajes en una misma fila", r"mal escritos.*mal decodificados"),
        "ja": (r"2 人の登場人物が 1 つの行に", r"誤表記・文字化け"),
        "zh-CN": (r"两个角色被放在同一行", r"拼写错误.*解码乱码"),
    }

    def test_all_four_locales_and_js_fallbacks_mention_merged_rows_and_misdecoded_names(self):
        en_catalog = json.loads((STATIC / "i18n" / "ui.en.json").read_text(encoding="utf-8"))
        for locale, (merged_re, misdecoded_re) in self.EXPECTATIONS.items():
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                text = catalog[self.KEY]
                self.assertRegex(text, merged_re)
                self.assertRegex(text, misdecoded_re)
        for js_name in ("app-eris-cast-list.js", "app-eris-script-batch.js"):
            with self.subTest(js=js_name):
                js_text = (STATIC / "js" / js_name).read_text(encoding="utf-8")
                self.assertIn(en_catalog[self.KEY], js_text)


class EncodingRepairedEarlierVoicesTests(ApplyCase):
    """#4789 item 2: earlier-voice offers match encoding-repaired spellings without false positives."""

    def setUp(self):
        super().setUp()
        self.source = self.root / "book.txt"
        self.source.write_text("Synthetic text.", encoding="utf-8")
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        atomic_json_write({**state, "input_file_path": str(self.source)}, str(self.root / "state.json"))

    def write_cast(self, *rows):
        path = get_cast_list_path(str(self.source), str(self.root))
        (self.root / "cast_lists").mkdir(exist_ok=True)
        atomic_json_write({"cast": [*rows], "provenance": {"written": 1}}, path)

    def test_encoding_repaired_cast_matches_earlier_mojibake_voice_cards(self):
        cases = (
            ("cp1250 Polish ł", "STANISŁAW", "Stanisław".encode("cp1250").decode("cp1252").upper()),
            ("cp1250 Polish Ł", "ŁUKASZ", "Łukasz".encode("cp1250").decode("cp1252").upper()),
            ("cp1250 Polish ż", "GRAŻYNA", "Grażyna".encode("cp1250").decode("cp1252").upper()),
            ("cp1250 Polish Ż", "ŻANETA", "Żaneta".encode("cp1250").decode("cp1252").upper()),
            ("cp1250 Polish multi", "ŚWIĘTOPEŁK", "Świętopełk".encode("cp1250").decode("cp1252").upper()),
            ("cp1250 Czech ř", "DVOŘÁK", "Dvořák".encode("cp1250").decode("cp1252").upper()),
            ("cp1251 Russian", "СТАНИСЛАВ", "Станислав".encode("cp1251").decode("cp1252").upper()),
            ("cp1251 Russian Я title", "ЯКОВ", "Яков".encode("cp1251").decode("cp1252").upper()),
            ("cp1251 Russian я lower", "ЯКОВ", "яков".encode("cp1251").decode("cp1252").upper()),
            ("utf-8 as cp1252 ë", "ZOË", "Zoë".encode("utf-8").decode("cp1252").upper()),
            ("utf-8 as cp1252 é", "JOSÉ", "José".encode("utf-8").decode("cp1252").upper()),
            ("utf-8 as cp1252 final à", "ÉLIÀ", "Élià".encode("utf-8").decode("cp1252").upper()),
            ("gb18030 as cp1252", "张三", "张三".encode("gb18030").decode("cp1252").upper()),
        )
        for label, clean, misread in cases:
            with self.subTest(label=label, clean=clean, misread=misread):
                self.assertNotEqual(clean, misread)
                doc = {"cast": [row(clean), row("MAREK")], "provenance": {"written": 1}}
                offers = voice_library.get_earlier_voices(doc, {misread: OLD, clean: PLAIN}, [clean, "MAREK"])
                self.assertEqual([{"name": misread, "speakers": [clean]}], offers)

    def test_encoding_repaired_alias_and_apply_route(self):
        misread = "Stanisław".encode("cp1250").decode("cp1252").upper()
        self.write_cast(row("MR. KOWALSKI", "STANISŁAW"), row("MAREK"))
        self.write_book({misread: OLD, "MR. KOWALSKI": PLAIN}, ["MR. KOWALSKI", "MAREK"])
        app = FastAPI()
        app.include_router(voice_library.router)
        with TestClient(app) as client:
            got = client.get("/api/voice_library/earlier_voices")
            self.assertEqual(200, got.status_code, got.text)
            payload = got.json()
            self.assertEqual([{"name": misread, "speakers": ["MR. KOWALSKI"], "persona": OLD["description"]}],
                             payload["offers"])
            applied = client.post("/api/voice_library/earlier_voices/apply", json={
                "book_token": payload["book_token"], "name": misread, "speaker": "MR. KOWALSKI",
            })
            self.assertEqual(200, applied.status_code, applied.text)
            self.assertEqual(OLD, {k: self.read_voices()["MR. KOWALSKI"][k] for k in OLD})

    def test_encoding_repair_avoids_false_positive_cross_character_offers(self):
        misread = "Stanisław".encode("cp1250").decode("cp1252").upper()
        # Distinct non-ASCII names must not cross-match.
        for clean, other in (("MÁREK", "MÄREK"), ("RENÉ", "RENÉE"), ("JOSÉ", "JOSE"), ("MAREK", misread)):
            with self.subTest(clean=clean, other=other):
                doc = {"cast": [row(clean)], "provenance": {"written": 1}}
                self.assertEqual([], voice_library.get_earlier_voices(doc, {other: OLD}, [clean]))
        # If the old spelling is its own listed row in the current cast, do not steal it for another row.
        separate_doc = {"cast": [row("STANISŁAW"), row(misread)], "provenance": {"written": 1}}
        self.assertEqual([], voice_library.get_earlier_voices(separate_doc, {misread: OLD}, ["STANISŁAW"]))
        # If the repaired speaker already has a voice, do not offer the old card.
        doc = {"cast": [row("STANISŁAW")], "provenance": {"written": 1}}
        self.assertEqual([], voice_library.get_earlier_voices(doc, {misread: OLD, "STANISŁAW": BASS}, ["STANISŁAW"]))
        # If the old spelling still speaks, do not offer it.
        self.assertEqual([], voice_library.get_earlier_voices(doc, {misread: OLD}, ["STANISŁAW", misread]))

    def test_a_wide_cast_reads_each_label_once_for_all_old_voices(self):
        names = [f"СТАНИСЛАВ {chr(0x410 + i // 32)}{chr(0x410 + i % 32)}" for i in range(60)]
        old = {f"£UKASZ {i}": OLD for i in range(20)}
        with patch.object(voice_library, "_get_misread_forms", wraps=voice_library._get_misread_forms) as read:
            offers = voice_library.get_earlier_voices(
                {"cast": [row(name) for name in names], "provenance": {"written": 1}}, old, names)
        self.assertEqual([], offers)
        self.assertEqual(len(names), read.call_count)


class OlderCastStartupWarningTests(unittest.TestCase):
    """#4790 item 2: single-book worker startup logs older-cast warnings and survives run_process log reset."""

    def test_older_builder_and_older_reading_warnings_and_clean_controls(self):
        raw_pl = POLISH.encode("cp1250")
        raw_ru = RUSSIAN.encode("cp1251")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pl_src = root / "polish.txt"
            pl_src.write_bytes(raw_pl)
            ru_src = root / "russian.txt"
            ru_src.write_bytes(raw_ru)
            cast_path = root / "script_generation_cast.json"

            # Older builder version only.
            old_builder = {"cast": [{"name": "MAREK", "aliases": []}],
                           "provenance": {"written": "2026-10-01T10:00:00", "builder_version": CAST_BUILDER_VERSION - 1}}
            cast_path.write_text(json.dumps(old_builder), encoding="utf-8")
            warn = tp._get_older_cast_warning(str(cast_path), str(pl_src))
            self.assertIsNotNone(warn)
            self.assertIn("built by an older app version", warn)
            self.assertNotIn("older source decoding", warn)
            self.assertNotIn(str(root), warn)

            # Older source reading only (Russian cp1251 needs no patch).
            old_reading = build_document(raw_ru, get_misread("Станислав", "cp1251"))
            cast_path.write_text(json.dumps(old_reading), encoding="utf-8")
            warn_ru = tp._get_older_cast_warning(str(cast_path), str(ru_src))
            self.assertIsNotNone(warn_ru)
            self.assertIn("built from an older source decoding", warn_ru)
            self.assertNotIn("older app version", warn_ru)
            # Bytes that changed after the run captured the source say nothing about this run.
            self.assertIsNone(tp._get_older_cast_warning(str(cast_path), str(ru_src), expected_source_sha256="0" * 64))
            self.assertNotIn(str(root), warn_ru)

            # Both older builder and older reading (Polish cp1250).
            both = build_document(raw_pl, get_misread("Stanisław", "cp1250"), builder_version=CAST_BUILDER_VERSION - 1)
            cast_path.write_text(json.dumps(both), encoding="utf-8")
            with patch_reading("cp1250"):
                warn_both = tp._get_older_cast_warning(str(cast_path), str(pl_src))
            self.assertIsNotNone(warn_both)
            self.assertIn("built by an older app version", warn_both)
            self.assertIn("built from an older source decoding", warn_both)

            # Clean current cast, roster-approved cast, and bare list produce no warning.
            for label, doc in (
                ("current", {"cast": [{"name": "MAREK", "aliases": []}],
                             "provenance": {"written": "2026-12-31T10:00:00", "builder_version": CAST_BUILDER_VERSION}}),
                ("roster", {"cast": [{"name": "MAREK", "aliases": []}], "provenance": {"character_roster": 1}}),
                ("bare list", [{"name": "MAREK", "aliases": []}]),
            ):
                with self.subTest(label=label):
                    cast_path.write_text(json.dumps(doc), encoding="utf-8")
                    self.assertIsNone(tp._get_older_cast_warning(str(cast_path), str(pl_src)))

    def test_single_book_worker_logs_older_cast_warning_through_run_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            cast_path = root / "script_generation_cast.json"
            old_builder = {"cast": [{"name": "Quill Varnaby", "aliases": []}],
                           "provenance": {"written": "2026-10-01T10:00:00", "builder_version": CAST_BUILDER_VERSION - 1}}
            cast_path.write_text(json.dumps(old_builder), encoding="utf-8")
            extra = ["--segmentation", "llm", "--cast-file", str(cast_path)]
            command = ["python", "-u", str(Path(tp.__file__)), str(root / "book.txt"),
                       "--output", str(root / "out.json"), *extra]
            log_text = run_task("script", root, command, lambda: print(run_three_pass(root, extra=extra)))
            self.assertIn("Cast list: 1 characters from script_generation_cast.json", log_text)
            self.assertIn("Warning: cast list script_generation_cast.json was built by an older app version", log_text)
            assert_private_free(self, log_text, root)


class CastEditorUiStateRegressionTests(unittest.TestCase):
    """#4771 + #4790 UI tests: conflict reload/overwrite, roster book-switch guard, and startup Edit-cast-list recovery."""

    def run_node(self, script):
        result = subprocess.run(
            ["node", "-e", script, str(CORE_JS)],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_conflict_banner_offers_reload_and_overwrite_without_silent_clobber(self):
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
  style: {display: 'none'}, dataset: {}, innerHTML: '', textContent: '', value: '', disabled: false,
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){}
});
let rows = [['STANIS³AW', '']];
let getReply = {cast: [{name: 'STANIS³AW', aliases: []}], count: 1, cast_sha256: SHA1};
const posts = [], toasts = [], confirms = [];
let postHandler = async () => ({status: 'saved', count: 1, cast_sha256: SHA3});
let confirmAnswer = true;
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {
    getElementById: el,
    querySelector: s => el(s.slice(1)),
    querySelectorAll: () => rows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {
    get: async () => getReply,
    post: async (url, body) => { posts.push([url, body]); return postHandler(url, body); },
  },
  escapeHtml: v => String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'),
  showToast: (msg, kind) => toasts.push([msg, kind]),
  showConfirm: async (msg, opts) => { confirms.push([msg, opts]); return confirmAnswer; },
  showActionError: () => { throw new Error('409 save conflict must render conflict banner, not generic error'); },
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'conflict assertions must finish'));
(async () => {
  await c.loadCastList(true);
  // Dirty edit while roster approval advances the server digest to SHA2.
  rows = [['ANNA', '']];
  getReply = {cast: [{name: 'STANISŁAW', aliases: []}, {name: 'TOM', aliases: []}], count: 2, cast_sha256: SHA2};
  await c.loadCastList(false); // Background roster refresh updates status, keeps draft AND keeps base SHA1.
  postHandler = async (url, body) => {
    assert.strictEqual(body.expected_cast_sha256, SHA1, 'must send base digest SHA1, not background SHA2');
    throw Object.assign(new Error('conflict'), {status: 409, messageKey: 'error.cast_list.save_conflict', data: {cast_sha256: SHA2}});
  };
  await c.saveCastList();
  assert.strictEqual(el('cast-list-conflict').style.display, 'block');
  assert(el('cast-list-panel').innerHTML.includes('reloadConflictingCastList()'));
  assert(el('cast-list-panel').innerHTML.includes('overwriteConflictingCastList()'));

  // Cancel overwrite leaves server untouched and banner visible.
  confirmAnswer = false;
  await c.overwriteConflictingCastList();
  assert.strictEqual(posts.length, 1);
  assert.strictEqual(confirms.length, 1);
  assert.strictEqual(confirms[0][1].danger, true);

  // Confirm overwrite sends the server's conflict digest SHA2 and clears banner on 200.
  confirmAnswer = true;
  postHandler = async (url, body) => {
    assert.strictEqual(body.expected_cast_sha256, SHA2, 'overwrite must guard against a third write with SHA2');
    return {status: 'saved', count: 1, cast_sha256: SHA3};
  };
  await c.overwriteConflictingCastList();
  assert.strictEqual(posts.length, 2);
  assert.strictEqual(el('cast-list-conflict').style.display, 'none');

  // Next conflict + Reload latest replaces stale draft and updates base digest to SHA2.
  rows = [['STALE', '']];
  postHandler = async (url, body) => {
    assert.strictEqual(body.expected_cast_sha256, SHA3);
    throw Object.assign(new Error('conflict'), {status: 409, messageKey: 'error.cast_list.save_conflict', data: {cast_sha256: SHA2}});
  };
  await c.saveCastList();
  assert.strictEqual(el('cast-list-conflict').style.display, 'block');
  await c.reloadConflictingCastList();
  assert(el('cast-list-panel').innerHTML.includes('STANISŁAW'));
  assert(el('cast-list-panel').innerHTML.includes('TOM'));
  rows = [['STANISŁAW', ''], ['TOM', '']];
  postHandler = async (url, body) => {
    assert.strictEqual(body.expected_cast_sha256, SHA2, 'reload must adopt server digest SHA2');
    return {status: 'saved', count: 2, cast_sha256: SHA3};
  };
  await c.saveCastList();
  assert.strictEqual(posts.length, 4);
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_overwrite_after_a_failed_reload_still_refuses_a_newer_save(self):
        self.run_node(r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm'), path = require('path');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const source = fs.readFileSync(process.argv[1], 'utf8');
const from = source.indexOf('let castListLoaded ='), to = source.indexOf('let characterAliasesLoaded', from);
assert(from >= 0 && to > from);
const SHA1 = '1'.repeat(64), SHA2 = '2'.repeat(64), SHA3 = '3'.repeat(64);
const elements = {};
const el = id => elements[id] || (elements[id] = {
  style: {display: 'none'}, dataset: {}, innerHTML: '', textContent: '', value: '', disabled: false,
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){}
});
let rows = [['ALICE', '']], server = SHA1, offline = false, confirmAnswer = true, onGet = () => {};
let replyData = () => ({cast_sha256: server});
const posts = [], confirms = [];
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script', escapeHtml: String, showToast(){}, showActionError(){},
  getActionErrorMessage: title => title,
  showConfirm: async text => { confirms.push(text); return confirmAnswer; },
  document: {
    getElementById: el, querySelector: s => el(s.slice(1)),
    querySelectorAll: () => rows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {
    get: async () => { onGet(); if (offline) { throw new Error('offline'); } return {cast: [{name: server === SHA1 ? 'ALICE' : 'SAVED', aliases: []}], count: 1, cast_sha256: server}; },
    post: async (url, body) => {
      posts.push(body.expected_cast_sha256);
      if (body.expected_cast_sha256 !== server) {
        throw Object.assign(new Error('conflict'), {status: 409, messageKey: 'error.cast_list.save_conflict', data: replyData()});
      }
      return {status: 'saved', count: 1, cast_sha256: server};
    },
  },
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(source.slice(from, to), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'overwrite assertions must finish'));
(async () => {
  await c.loadCastList(true);
  rows = [['MINE', '']];
  server = SHA2;
  await c.saveCastList();

  // Reload replaces the draft, so it asks first. No keeps the rows and sends nothing.
  confirmAnswer = false;
  const before = el('cast-list-panel').innerHTML;
  await c.reloadConflictingCastList();
  assert.strictEqual(confirms.length, 1);
  assert.strictEqual(el('cast-list-panel').innerHTML, before);

  // The reload fails, somebody else saves, and Edit cast list confirms the saved list but keeps the draft.
  confirmAnswer = true; offline = true;
  await c.reloadConflictingCastList();
  offline = false; server = SHA3;
  await c.loadCastList(true);
  await c.overwriteConflictingCastList();
  assert.deepStrictEqual(posts, [SHA1, SHA2], 'overwrite must send a digest, or the newer save is lost');

  // A conflict reply without a digest must not turn Overwrite into a save without a check.
  replyData = () => undefined;
  await c.saveCastList();
  await c.overwriteConflictingCastList();
  assert.deepStrictEqual(posts.slice(2), [SHA1, SHA1]);

  // A row typed while the reload runs stays.
  onGet = () => { rows = [['MINE', 'TYPED']]; };
  const panel = el('cast-list-panel').innerHTML;
  await c.reloadConflictingCastList();
  assert.strictEqual(el('cast-list-panel').innerHTML, panel);
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_startup_settings_failure_or_slow_load_does_not_ignore_edit_cast_list_click(self):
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
const wbBlock = slice(read('app-workbench.js'), 'const startupConfig = loadConfig();', 'loadSavedScripts();');
const SHA1 = 'a'.repeat(64);
const CAST = {cast: [{name: 'ALICE', aliases: []}], count: 1, cast_sha256: SHA1};

async function runScenario(mode) {
  const elements = {};
  const el = id => elements[id] || (elements[id] = {
    style: {display: 'none'}, dataset: {}, innerHTML: '', textContent: '', value: '',
    setAttribute(){}, getAttribute(){return null;}, removeAttribute(){}
  });
  const waiting = [];
  const c = {
    document: {getElementById: el, querySelector: s => el(s.slice(1)), querySelectorAll: () => []},
    API: {get: url => new Promise(resolve => waiting.push({url, resolve}))},
    escapeHtml: String, showToast(){}, showActionError(){}, describeApiError: e => e.message,
    loadVoices: async () => {},
  };
  c.window = c;
  vm.createContext(c);
  for (const name of ['app-i18n.js', 'app-ui-followups.js', 'app-eris-book-state.js']) { vm.runInContext(read(name), c); }
  vm.runInContext('let currentTabName = "script";' + slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);
  let settleConfig;
  c.loadConfig = () => new Promise((resolve, reject) => {
    settleConfig = () => {
      if (mode === 'fail') { reject(Error('offline')); return; }
      c.applyCurrentBookFilename('A.txt');
      resolve();
    };
  });
  vm.runInContext('(() => {' + wbBlock + '})()', c);

  // User clicks Edit cast list while startupConfig is still pending.
  const click = c.loadCastList(true);
  settleConfig();
  for (let i = 0; i < 20; i++) { await null; }

  const castRequests = waiting.filter(w => w.url === '/api/cast_list');
  if (mode === 'fail') {
    assert.strictEqual(castRequests.length, 1, 'failed startup config must not cancel user Edit click with loadCastList(false)');
  } else {
    assert.strictEqual(castRequests.length, 2, 'book change triggers fresh startup load for A.txt');
  }
  while (waiting.some(w => w.url === '/api/cast_list')) {
    const idx = waiting.findIndex(w => w.url === '/api/cast_list');
    waiting.splice(idx, 1)[0].resolve(CAST);
    for (let i = 0; i < 20; i++) { await null; }
  }
  await click;
  assert.strictEqual(el('cast-list-panel').style.display, 'block', mode + ': Edit cast list must open the editor');
  assert(el('cast-list-panel').innerHTML.includes('ALICE'), mode + ': editor must render cast rows');
}

let finished = false;
process.on('beforeExit', () => assert(finished, 'startup assertions must finish'));
(async () => {
  await runScenario('fail');
  await runScenario('succeed');
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_roster_approval_does_not_reload_cast_after_book_switch_during_readback(self):
        self.run_node(r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm'), path = require('path');
const dir = path.dirname(process.argv[1]);
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const roster = read('app-character-roster.js');
const part = (from, to) => {
  const a = roster.indexOf(from), b = roster.indexOf(to, a);
  assert(a >= 0 && b > a, from);
  return roster.slice(a, b);
};
let reloads = 0, resolveReadback;
const c = {
  currentBookFilename: 'A.txt',
  showConfirm: async () => true,
  formatUiSafetyText: (k, text) => text,
  API: {
    post: async () => ({status: 'ok'}),
    get: url => {
      if (url === '/api/character_roster') { return new Promise(r => { resolveReadback = r; }); }
      return Promise.resolve({available: false, can_undo: false, revision: null});
    },
  },
  dropScriptIngestCheck(){ reloads++; },
  refreshScriptIngestFacts(){ reloads++; },
  refreshCastListAfterRoster(){ reloads++; },
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(`(() => {
  let writes = 0, epoch = 0;
  const endpoint = '/api/character_roster', s = {dirty: false, preview: {review: {can_approve: true}}, undo: {available: false}, meta: {undo_revision: null}}, el = () => ({checked: true});
  const owner = () => ({epoch, book: currentBookFilename}), current = o => o.epoch === epoch && o.book === currentBookFilename;
  const fingerprint = () => 'f', remember = () => {}, status = () => {}, sync = () => {}, setRows = () => {}, render = () => {}, request = () => ({});
  window.resetCharacterRosterBook = () => { epoch++; s.meta = null; s.undo = null; };
  window.applyRoster = () => mutate('apply');
` + part('function reloadSavedCast()', 'function addCharacter()') + part('async function mutate(kind) {', 'function safe(action)') + '})()', c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'book switch assertions must finish'));
(async () => {
  const pending = c.applyRoster();
  for (let i = 0; i < 10; i++) { await null; }
  // User switches from A.txt to B.txt while post-approval readback is in flight.
  c.currentBookFilename = 'B.txt';
  resolveReadback({context_revision: 'a'.repeat(64), source_sha256: 'a'.repeat(64), undo_revision: null, cast: [], roster: null});
  await pending;
  assert.strictEqual(reloads, 0, 'approval on A.txt must not reload cast/ingest on B.txt');
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_failed_cast_refresh_preserves_draft_and_base_digest_for_conflict_detection(self):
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
  setAttribute(){}, getAttribute(){return null;}, removeAttribute(){}
});
let rows = [['ALICE', '']];
let getFail = false, getReply = {cast: [{name: 'ALICE', aliases: []}], count: 1, cast_sha256: SHA1};
const posts = [], toasts = [];
let postHandler = async () => ({status: 'saved', count: 1, cast_sha256: SHA2});
const c = {
  currentBookFilename: 'A.txt', currentTabName: 'script',
  document: {
    getElementById: el,
    querySelector: s => el(s.slice(1)),
    querySelectorAll: () => rows.map(v => ({querySelector: s => ({value: v[s === '.cast-list-name' ? 0 : 1]})})),
  },
  API: {
    get: async () => { if (getFail) { throw new Error('offline'); } return getReply; },
    post: async (url, body) => { posts.push([url, body]); return postHandler(url, body); },
  },
  escapeHtml: String,
  showToast: (msg, kind) => toasts.push([msg, kind]),
  showActionError(){},
  getActionErrorMessage: (title) => title,
};
c.window = c;
vm.createContext(c);
vm.runInContext(read('app-i18n.js'), c);
vm.runInContext(slice(source, 'let castListLoaded =', 'let characterAliasesLoaded'), c);

let finished = false;
process.on('beforeExit', () => assert(finished, 'failed-load assertions must finish'));
(async () => {
  await c.loadCastList(true);
  rows = [['ALICE EDITED', '']];
  // Background refresh fails -> castListLoaded becomes false.
  getFail = true;
  await c.loadCastList(false);
  // Save refuses until reloaded.
  await c.saveCastList();
  assert.strictEqual(posts.length, 0);
  // Retry Edit cast list succeeds with newer server cast SHA2 without clobbering draft or base SHA1.
  getFail = false;
  getReply = {cast: [{name: 'ROSTER APPROVED', aliases: []}], count: 1, cast_sha256: SHA2};
  await c.loadCastList(true);
  assert(el('cast-list-panel').innerHTML.includes('ALICE'), 'draft panel kept');
  // Next Save sends original base SHA1, so server catches conflict against SHA2!
  postHandler = async (url, body) => {
    assert.strictEqual(body.expected_cast_sha256, SHA1);
    throw Object.assign(new Error('conflict'), {status: 409, messageKey: 'error.cast_list.save_conflict', data: {cast_sha256: SHA2}});
  };
  await c.saveCastList();
  assert.strictEqual(posts.length, 1);
  assert.strictEqual(el('cast-list-conflict').style.display, 'block');
  finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
""")


if __name__ == "__main__":
    unittest.main()
