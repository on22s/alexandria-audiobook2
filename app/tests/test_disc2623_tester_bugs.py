"""Regression tests for Discussion #2623 tester-reported bugs 1 through 6."""
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app as app_module
import core
import generate_personas as personas
import routers.script as script_router
import routers.voice_library as vl_router
import routers.voices as voices_router
from book_state_transaction import apply_book_input_selection
from script_selection_binding import capture_generation_selection
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path
from tts import TTSEngine


def _write_silence_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        handle.writeframes(b"\x00\x00" * 2400)


class Bug1CompletedOtherSelectionCheckpointTests(unittest.TestCase):
    """Bug 1: Generate Annotated Script on a newly uploaded text after a prior
    completed generation must start cleanly instead of returning 409."""

    def _make_fixture(self, tmp: str, *, checkpoint: dict, manifest: dict,
                      record_selection: bool = True):
        root = Path(tmp)
        uploads = root / "uploads"
        uploads.mkdir()
        book_a = uploads / "book_a.txt"
        book_b = uploads / "book_b.txt"
        book_a.write_text('Alice said, "Hello."\n', encoding="utf-8")
        book_b.write_text('Bob said, "Good morning."\n', encoding="utf-8")
        script_path = root / "annotated_script.json"
        script_path.write_text(
            json.dumps([{"speaker": "ALICE", "text": "Hello."}]),
            encoding="utf-8",
        )
        apply_book_input_selection(str(root), str(book_a), "book_a")
        sel_a = capture_generation_selection(str(root), str(book_a))
        state_path = root / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if record_selection:
            state["script_generation_selection"] = sel_a
        state_path.write_text(json.dumps(state), encoding="utf-8")
        Path(three_pass_checkpoint_path(str(script_path))).write_text(
            json.dumps(checkpoint), encoding="utf-8"
        )
        Path(three_pass_manifest_path(str(script_path))).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        # Upload / select the new book B.
        apply_book_input_selection(str(root), str(book_b), "book_b")
        return root, uploads, script_path, book_b

    def test_fresh_upload_starts_over_completed_prior_book_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            bg = Mock()
            started_event = threading.Event()

            def fake_run_process(*_args, **_kwargs):
                started_event.set()
                return 0

            with patch.object(script_router, "DATA_DIR", str(root)), \
                 patch.object(script_router, "SCRIPT_PATH", str(script_path)), \
                 patch.object(script_router, "UPLOADS_DIR", str(uploads)), \
                 patch.object(script_router, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(script_router, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch.object(script_router, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch.object(script_router, "three_pass_refusal", return_value=None), \
                 patch.object(script_router, "run_process", side_effect=fake_run_process) as run_proc:
                result = script_router.start_script_generation(
                    background_tasks=bg,
                    input_file=str(book_b),
                    request=script_router.GenerateScriptRequest(start_over=False),
                )
                self.assertTrue(started_event.wait(timeout=5), "start_over worker did not invoke run_process")
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and (
                    core.is_task_running("script", core.process_state) or "script" in core._task_claims
                ):
                    time.sleep(0.01)
            self.assertEqual(result.get("status"), "started")
            # The prior completed checkpoint must be replaced by fresh initial artifacts.
            new_cp = json.loads(Path(three_pass_checkpoint_path(str(script_path))).read_text(encoding="utf-8"))
            self.assertNotEqual(new_cp.get("stage"), "done")
            run_proc.assert_called_once()

    def test_incomplete_prior_book_checkpoint_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "segment", "failed": {"pass": "segment", "chunk": 1}, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "incomplete", "failed_pass": "segment", "failed_chunk": 1, "diagnostic_failures": []},
            )
            with patch.object(script_router, "DATA_DIR", str(root)), \
                 patch.object(script_router, "SCRIPT_PATH", str(script_path)), \
                 patch.object(script_router, "UPLOADS_DIR", str(uploads)), \
                 patch.object(script_router, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(script_router, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch.object(script_router, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch.object(script_router, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertIn("another or unverified selection", str(ctx.exception.detail))

    def test_legacy_checkpoint_without_selection_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
                record_selection=False,
            )
            with patch.object(script_router, "DATA_DIR", str(root)), \
                 patch.object(script_router, "SCRIPT_PATH", str(script_path)), \
                 patch.object(script_router, "UPLOADS_DIR", str(uploads)), \
                 patch.object(script_router, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(script_router, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch.object(script_router, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch.object(script_router, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)

    def test_publishing_prior_book_checkpoint_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "publishing", "diagnostic_failures": []},
            )
            with patch.object(script_router, "DATA_DIR", str(root)), \
                 patch.object(script_router, "SCRIPT_PATH", str(script_path)), \
                 patch.object(script_router, "UPLOADS_DIR", str(uploads)), \
                 patch.object(script_router, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(script_router, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch.object(script_router, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch.object(script_router, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)


class Bug2StableSeedRepairAfterAutosaveTests(unittest.TestCase):
    """Bug 2: Auto-saving default voice configs on Voices load must keep
    _voiceCardsRevision and the seed-repair banner in sync so Apply stable seeds succeeds."""

    def test_voice_save_returns_updated_seed_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            voice_path = root / "voice_config.json"
            script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": "Once upon a time."}]), encoding="utf-8")
            voice_path.write_text(json.dumps({"OLD_CHAR": {"type": "custom", "voice": "Ryan", "seed": -1}}), encoding="utf-8")
            with patch.object(voices_router, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch.object(voices_router, "SCRIPT_PATH", str(script_path)), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(core, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch.object(core, "SCRIPT_PATH", str(script_path)):
                client = TestClient(app_module.app)
                snap = client.get("/api/voice_config/snapshot").json()
                self.assertEqual([c["name"] for c in snap["seed_changes"]], ["OLD_CHAR"])
                resp = client.post(
                    "/api/voice_config/save",
                    json={
                        "revision": snap["revision"],
                        "book_token": snap["book_token"],
                        "voices": {"NARRATOR": {"type": "custom", "voice": "Aiden", "seed": "-1"}},
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertIn("seed_changes", body)
                names = {c["name"] for c in body["seed_changes"]}
                self.assertEqual(names, {"OLD_CHAR", "NARRATOR"})

    def test_apply_stable_seeds_succeeds_after_autosave_advances_revision_js(self):
        js_path = Path(__file__).parent.parent / "static" / "js" / "app-core.js"
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const r1 = 'a'.repeat(64), r2 = 'b'.repeat(64), tok = 'c'.repeat(64);
const initialSeeds = [{name: 'OLD_CHAR', seed: 12345}];
const updatedSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'NARRATOR', seed: 67890}];
const native = {
  book_token: tok, book_identity_token: 'id1', revision: r1, book_id: 'book2',
  voices: [{name: 'NARRATOR', line_count: 1, config: {}}],
  seed_changes: initialSeeds
};
const posts = [], toasts = [];
let bannerHtml = '';
const existingBanner = {
  get outerHTML() { return bannerHtml; },
  set outerHTML(v) { bannerHtml = v; },
  remove() { bannerHtml = ''; }
};
const container = {
  _html: '',
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; bannerHtml = v; },
  querySelector(sel) { return sel === '[data-voice-seed-repair="1"]' && bannerHtml ? existingBanner : null; },
  insertAdjacentHTML(_pos, html) { bannerHtml = html; }
};
let queuedWrite = null;
const ctx = {
  window: null, console, performance: {now: () => 0},
  localStorage: {getItem: () => null, setItem: () => {}, removeItem: () => {}},
  document: {getElementById: id => id === 'voices-list' ? container : null},
  currentBookFilename: 'book2.json', _bookSelectionEpoch: 1,
  _voiceResourcesRefreshedAt: -Infinity, _voiceRecoveryDrafts: [],
  _voiceSaveSnapshot: null, _voiceCardsRevision: null, _voiceCardsBookToken: null,
  _voiceDraftRecord: null, _voiceDraftStorageError: false, _voiceStatusClearTimer: null,
  clearTimeout: () => {},
  createSerializedSaveQueue: opts => {
    queuedWrite = opts.write;
    return {isDirty: () => false, getRevision: () => 0};
  },
  removeVoiceDraftRecord: () => {}, saveVoiceDraftRecord: () => {},
  escapeHtml: s => String(s),
  t: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  formatUiSafetyText: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  tSafety: (k, e, v = {}) => ({primary: e, secondary: null}),
  uiMessageMarkup: (k, e) => e,
  showToast: (m, kind) => toasts.push({m, kind}),
  renderVoiceDrafts: () => {}, ensureVoiceRosterCache: () => {},
  getVoiceListFocusSnapshot: () => null, getVoicePanelSnapshot: () => null,
  restoreVoicePanels: () => {}, restoreVoiceListFocus: () => {},
  getStateVoiceCardsMarkup: v => v.map(() => '<article>card</article>').join(''),
  refreshVoicesScope: () => {}, updateNarratorPreviewFields: () => {},
  loadCastLibrary: async () => {}, renderReadyCount: () => {}, onToggleHideReady: () => {},
  createVoiceCard: () => '<article>card</article>',
  flushVoiceSaves: async () => {},
  saveVoicesDebounced: () => {},
  API: {
    get: async url => url === '/api/voice_config/snapshot' ? native : [],
    post: async (url, data) => {
      posts.push({url, data});
      if (url === '/api/voice_config/save') {
        return {status: 'saved', revision: r2, book_token: tok, seed_changes: updatedSeeds};
      }
      if (url === '/api/voice_config/seed_unseeded') {
        return {status: 'saved', changes: updatedSeeds, backup: 'voice_config.json.bak-1'};
      }
      throw new Error('Unexpected POST ' + url);
    }
  }
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('function showActionError('), src.indexOf('function showConfirm(')), ctx);
vm.runInContext(src.slice(src.indexOf('async function refreshVoiceMetadata()'), src.indexOf('let _voiceResourcesRefreshedAt =')), ctx);
vm.runInContext(src.slice(src.indexOf('let _voiceResourcesRefreshedAt ='), src.indexOf('function getVoicePanelSnapshot(')), ctx);
vm.runInContext(src.slice(src.indexOf('function getVoiceCardMetadata('), src.indexOf('function createVoiceCard(')), ctx);
vm.runInContext(src.slice(src.indexOf('async function loadVoices('), src.indexOf('window.selectVoiceVersion =')), ctx);
vm.runInContext(src.slice(src.indexOf('const voiceSaveQueue = createSerializedSaveQueue('), src.indexOf('function saveVoicesDebounced(')), ctx);
(async () => {
  await ctx.loadVoices();
  // Auto-save fires and advances revision from r1 -> r2 with updated seed_changes
  await queuedWrite({book_token: tok, voices: {NARRATOR: {type: 'custom', voice: 'Aiden', seed: '-1'}}});
  assert.strictEqual(vm.runInContext('_voiceCardsRevision', ctx), r1, '_voiceCardsRevision must stay at rendered card revision');
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), r2, '_voiceSeedRepairBannerRevision must advance with auto-save');
  assert(bannerHtml.includes('NARRATOR'), 'Seed repair banner must update to include new unseeded entry');
  ctx.loadVoices = async () => {};
  await ctx.applyStableVoiceSeeds();
  const seedPost = posts.find(p => p.url === '/api/voice_config/seed_unseeded');
  assert(seedPost, 'applyStableVoiceSeeds must POST /api/voice_config/seed_unseeded after auto-save');
  assert.strictEqual(seedPost.data.revision, r2);
  assert.strictEqual(toasts.at(-1).kind, 'success');
  // Mid-click flush that changes seed_changes must refuse THAT click while updating the banner,
  // and the next click must succeed without a manual reload.
  const r3 = 'd'.repeat(64);
  const thirdSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'NARRATOR', seed: 67890}, {name: 'BOB', seed: 11111}];
  ctx.API.post = async (url, data) => {
    posts.push({url, data});
    if (url === '/api/voice_config/save') {
      return {status: 'saved', revision: r3, book_token: tok, seed_changes: thirdSeeds};
    }
    return {status: 'saved', changes: thirdSeeds, backup: 'voice_config.json.bak-2'};
  };
  let flushRan = false;
  ctx.flushVoiceSaves = async () => {
    if (!flushRan) {
      flushRan = true;
      await queuedWrite({book_token: tok, voices: {BOB: {type: 'custom', voice: 'Aiden', seed: '-1'}}});
    }
  };
  const beforeCount = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length;
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length, beforeCount,
    'Mid-click seed_changes change must refuse that click');
  assert(bannerHtml.includes('BOB'), 'Banner must still update to show new seed suggestions');
  await ctx.applyStableVoiceSeeds();
  const secondSeedPost = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').at(-1);
  assert.strictEqual(secondSeedPost.data.revision, r3, 'Second click after reviewing updated banner must succeed');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


class Bug3VoiceLibraryCreateCastExistOkTests(unittest.TestCase):
    """Bug 3: keepCurrentVoicesIfAsked must not trigger a routine 409 when the cast exists."""

    def test_create_cast_exist_ok_returns_200_without_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / "voice_library.json"
            lib_path.write_text(
                json.dumps({"casts": {"synthetic_series": {"members": {"ALICE": {"name": "ALICE"}}}}, "shared": {}}),
                encoding="utf-8",
            )
            with patch.object(vl_router, "VOICE_LIBRARY_PATH", str(lib_path)), \
                 patch.object(core, "VOICE_LIBRARY_PATH", str(lib_path)):
                client = TestClient(app_module.app)
                # Default exist_ok=False still refuses with 409.
                r_default = client.post("/api/voice_library/casts", json={"name": "synthetic_series"})
                self.assertEqual(r_default.status_code, 409)
                # exist_ok=True returns 200 and preserves existing members.
                r_ok = client.post("/api/voice_library/casts", json={"name": "synthetic_series", "exist_ok": True})
                self.assertEqual(r_ok.status_code, 200, r_ok.text)
                self.assertEqual(r_ok.json(), {"status": "exists", "name": "synthetic_series"})
                saved = json.loads(lib_path.read_text(encoding="utf-8"))
                self.assertIn("ALICE", saved["casts"]["synthetic_series"]["members"])
                # exist_ok=True on a brand-new cast creates it and returns status='created'.
                r_new = client.post("/api/voice_library/casts", json={"name": "brand_new_cast", "exist_ok": True})
                self.assertEqual(r_new.status_code, 200, r_new.text)
                self.assertEqual(r_new.json(), {"status": "created", "name": "brand_new_cast"})

    def test_keep_current_voices_sends_exist_ok_js(self):
        js_path = Path(__file__).parent.parent / "static" / "js" / "app-core.js"
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const posts = [];
const ctx = {
  document: {
    getElementById: id => id === 'voices-keep-wrap' ? {style: {display: ''}} : id === 'voices-keep-in-library' ? {checked: true} : null
  },
  _voicesScopeState: () => ({have: ['ALICE']}),
  _keepCastName: () => 'synthetic_series',
  t: (_k, e) => e,
  showToast: () => {},
  showActionError: (_m, e) => { throw e; },
  loadCastLibrary: async () => {},
  API: { post: async (url, data) => { posts.push({url, data}); return {status: 'ok'}; } }
};
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('async function keepCurrentVoicesIfAsked()'), src.indexOf('async function generatePersonas()')), ctx);
(async () => {
  const ok = await ctx.keepCurrentVoicesIfAsked();
  assert.strictEqual(ok, true);
  assert.strictEqual(posts[0].url, '/api/voice_library/casts');
  assert.strictEqual(posts[0].data.exist_ok, true);
  assert.strictEqual(posts[1].url, '/api/voice_library/save');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


class Bugs456ExternalPersonaDesignTests(unittest.TestCase):
    """Bugs 4, 5, 6: External TTS mode must dispatch persona previews and
    design_from_chosen_line through external_tts_design, and must not switch
    failed entries to unsupported type='design'."""

    def test_external_persona_preview_uses_external_design_and_saves_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previews_dir = root / "designed_voices" / "previews"
            temp_wav = previews_dir / ("preview_" + "a" * 32 + ".wav")
            _write_silence_wav(temp_wav)
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860", "language": "English"}})
            voice_config = {"ALICE": {"type": "custom", "voice": "Aiden"}}
            with patch("external_tts_design.generate_external_design",
                       return_value=(str(temp_wav), "English")) as ext_design:
                ok = personas._save_generated_preview(
                    str(root), engine, voice_config, "ALICE",
                    "Warm, steady narrator voice.", "Good morning, everyone.",
                    book_id="synthetic_book",
                )
            self.assertTrue(ok)
            ext_design.assert_called_once()
            self.assertEqual(voice_config["ALICE"]["type"], "clone")
            self.assertTrue(voice_config["ALICE"]["ref_audio"].startswith("designed_voices/persona/"))
            self.assertTrue((root / voice_config["ALICE"]["ref_audio"]).is_file())
            self.assertFalse(temp_wav.exists(), "Temporary Designer preview must be cleaned up")

    def test_external_design_from_chosen_line_uses_external_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previews_dir = root / "designed_voices" / "previews"
            temp_wav = previews_dir / ("preview_" + "b" * 32 + ".wav")
            _write_silence_wav(temp_wav)
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
            voice_config = {
                "ALICE": {
                    "type": "clone",
                    "description": "Warm, steady narrator voice.",
                    "ref_audio": "designed_voices/persona/old.wav",
                    "ref_text": "Old line.",
                }
            }
            with patch("external_tts_design.generate_external_design",
                       return_value=(str(temp_wav), None)) as ext_design:
                updated = personas.design_from_chosen_line(
                    voice_config, "ALICE", "Good morning, everyone.",
                    ["Good morning, everyone."], engine, str(root),
                    book_id="synthetic_book",
                )
            ext_design.assert_called_once()
            self.assertEqual(updated["ALICE"]["type"], "clone")
            self.assertEqual(updated["ALICE"]["ref_text"], "Good morning, everyone.")
            self.assertTrue((root / updated["ALICE"]["ref_audio"]).is_file())

    def test_external_preview_failure_preserves_existing_voice_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
            voice_config = {"ALICE": {"type": "custom", "voice": "Aiden"}}
            # External server reports no design endpoint -> returns None -> UnsupportedVoiceBackendError.
            with patch("external_tts_design.generate_external_design", return_value=None):
                ok = personas._save_generated_preview(
                    str(root), engine, voice_config, "ALICE",
                    "Warm, steady narrator voice.", "Good morning, everyone.",
                    book_id="synthetic_book",
                )
            self.assertFalse(ok)
            self.assertEqual(voice_config["ALICE"].get("type"), "custom")
            self.assertEqual(voice_config["ALICE"]["description"], "Warm, steady narrator voice.")
            self.assertEqual(voice_config["ALICE"]["persona_status"], "generated")


if __name__ == "__main__":
    unittest.main()
