"""User-requested seed repair preserves explicit choices, snapshots and original bytes."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from repair_voice_config import apply_unseeded_voice_seeds
from utils import character_voice_seed
from tests.frontend_source import build_frontend_js_dir


class VoiceSeedRepairTests(unittest.TestCase):
    def test_seed_transform_returns_detached_flat_and_nested_configs(self):
        characters = {'ALICE': {'seed': '-1', 'audit': {'keep': True}},
                      'BOB': {'seed': '12'}}
        for nested in (False, True):
            with self.subTest(nested=nested):
                raw = json.loads(json.dumps(characters))
                if nested:
                    raw = {'characters': raw, 'ALICE': {'seed': '99'},
                           'metadata': {'keep': True}}
                before = json.loads(json.dumps(raw))
                expected = json.loads(json.dumps(raw))
                expected_characters = expected['characters'] if nested else expected
                expected_characters['ALICE']['seed'] = str(character_voice_seed('ALICE'))
                updated = apply_unseeded_voice_seeds(raw)
                self.assertEqual(before, raw, 'The transform must not mutate its input')
                self.assertEqual(expected, updated)
                updated_characters = updated['characters'] if nested else updated
                updated_characters['ALICE']['audit']['keep'] = False
                self.assertEqual(before, raw, 'Returned nested metadata must be detached too')

    def fixture(self, root, stack):
        raw = {'ALICE': {'type': 'custom', 'voice': 'Aiden', 'seed': '-1', 'audit': {'keep': True}},
               'BOB': {'type': 'clone', 'seed': '12', 'ref_audio': 'unchanged.wav'},
               'CAROL': {'type': 'design', 'seed': ''}, 'DAVE': {'type': 'lora'},
               'EVE': {'type': 'custom', 'seed': '0'}}
        path = root / 'voice_config.json'
        path.write_text(json.dumps(raw, indent=3) + '\n')
        script = root / 'annotated_script.json'
        script.write_text(json.dumps([{'speaker': name, 'text': name} for name in raw]))
        (root / 'state.json').write_text('{"active_book_id":"book","book_generation":"one"}')
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(path)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)))
        app = FastAPI(); app.include_router(voices.router)
        return stack.enter_context(TestClient(app)), path, raw

    def payload(self, snapshot):
        return {key: snapshot[key] for key in ('revision', 'book_token')}

    def test_native_preview_apply_preserves_explicit_seeds_metadata_and_original_backup(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, path, raw = self.fixture(root, stack)
            before = path.read_bytes()
            snapshot = client.get('/api/voice_config/snapshot').json()
            expected = [{'name': name, 'seed': str(character_voice_seed(name))}
                        for name in ('ALICE', 'CAROL', 'DAVE')]
            self.assertEqual(expected, snapshot.get('seed_changes'))
            self.assertEqual(before, path.read_bytes())
            result = client.post('/api/voice_config/seed_unseeded', json=self.payload(snapshot))
            self.assertEqual(200, result.status_code, result.text)
            self.assertEqual(expected, result.json()['changes'])
            backup = root / result.json()['backup']
            self.assertTrue(backup.exists(), 'Original-file backup must exist before success')
            self.assertEqual(before, backup.read_bytes())
            saved = json.loads(path.read_bytes())
            for change in expected:
                raw[change['name']]['seed'] = change['seed']
            self.assertEqual(raw, saved)
            fresh = client.get('/api/voice_config/snapshot').json()
            self.assertEqual([], fresh['seed_changes'])
            unchanged = path.read_bytes()
            repeated = client.post('/api/voice_config/seed_unseeded', json=self.payload(fresh))
            self.assertEqual(200, repeated.status_code, repeated.text)
            self.assertIsNone(repeated.json()['backup'])
            self.assertEqual(unchanged, path.read_bytes())
            self.assertEqual(1, len(list(root.glob('voice_config.json.bak-*'))))

    def test_stale_voice_or_book_refuses_without_backup_or_write(self):
        for changed in ('voice', 'book'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp); client, path, raw = self.fixture(root, stack)
                snapshot = client.get('/api/voice_config/snapshot').json()
                if changed == 'voice':
                    raw['ALICE']['seed'] = '7'; path.write_text(json.dumps(raw))
                else:
                    (root / 'state.json').write_text('{"active_book_id":"other","book_generation":"two"}')
                before = path.read_bytes()
                result = client.post('/api/voice_config/seed_unseeded', json=self.payload(snapshot))
                self.assertEqual(409, result.status_code, result.text)
                self.assertEqual(before, path.read_bytes())
                self.assertEqual([], list(root.glob('voice_config.json.bak-*')))

    def test_backup_failure_preserves_config_and_refuses_success(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, path, raw = self.fixture(root, stack)
            snapshot = client.get('/api/voice_config/snapshot').json(); before = path.read_bytes()
            with patch('voice_config_store.shutil.copy2', side_effect=OSError('fixture backup failed')):
                with self.assertRaisesRegex(OSError, 'fixture backup failed'):
                    client.post('/api/voice_config/seed_unseeded', json=self.payload(snapshot))
            self.assertEqual(before, path.read_bytes())


class VoiceSeedRepairUiTests(unittest.TestCase):
    def test_native_preview_one_click_and_changed_displayed_snapshot_refusal(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            fixture = VoiceSeedRepairTests()
            client, path, raw = fixture.fixture(root, stack)
            raw['<ALICE>&'] = raw.pop('ALICE')
            path.write_text(json.dumps(raw))
            (root / 'annotated_script.json').write_text(json.dumps([{'speaker': name, 'text': name} for name in raw]))
            native = client.get('/api/voice_config/snapshot').json()
        source = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const assert=require('assert'),fs=require('fs'),vm=require('vm');
const native=JSON.parse(process.argv[2]),source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('let _voiceSeedRepairPending ='),end=source.indexOf('async function loadVoices(',start);
assert(start>=0 && end>start,'Seed UI handlers must be installed');
const posts=[],events=[],toasts=[];let dirty=false,failFlush=false;
const ctx={window:null,_voiceSaveSnapshot:native,_voiceCardsRevision:native.revision,_voiceCardsBookToken:native.book_token,
voiceSaveQueue:{isDirty:()=>dirty,getRevision:()=>0},escapeHtml:s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'),
flushVoiceSaves:async()=>{events.push('flush');if(failFlush){throw Error('pending edit failed');}},
loadVoices:async full=>{assert.strictEqual(full,false);events.push('load');},showToast:message=>toasts.push(message),
API:{post:async(url,data)=>{events.push('post');posts.push({url,data});return{changes:native.seed_changes,backup:'voice_config.json.bak-fixture'};}}};
ctx.window=ctx;(vm.createContext(ctx),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]])),ctx);vm.runInContext(source.slice(source.indexOf('function showActionError('),source.indexOf('function showConfirm(')),ctx);vm.runInContext(source.slice(start,end),ctx);
const markup=ctx.getVoiceSeedRepairMarkup(native);
assert(markup.includes('&lt;ALICE&gt;&amp;'));assert(!markup.includes('<ALICE>'));
for(const change of native.seed_changes){assert(markup.includes(change.seed));}
assert(markup.includes('original-file backup'));assert(markup.includes('Existing rendered audio is kept'));
assert(markup.includes('fast-batch'));assert(markup.includes('onclick="applyStableVoiceSeeds()"'));
assert(markup.includes('use saved character seeds'));assert(markup.includes('nonnegative batch seed overrides them'));
assert.strictEqual(ctx.getVoiceSeedRepairMarkup({...native,seed_changes:[]}), '');
let finished=false;process.on('beforeExit',()=>assert(finished,'All seed UI assertions must finish'));
(async()=>{
const container={innerHTML:''};ctx.document={getElementById:id=>id==='voices-list'?container:null};
ctx.performance={now:()=>0};ctx._voiceResourcesRefreshedAt=-Infinity;ctx._voiceRecoveryDrafts=[];
// Current-book identity for the REAL loadVoices/refreshVoiceMetadata
// guards (established navigation-fixture pattern): a valid matching
// snapshot only — no auto-adoption of any other book.
ctx.currentBookFilename='seed-book.json';ctx._bookSelectionEpoch=1;
ctx.renderVoiceDrafts=()=>{};ctx.ensureVoiceRosterCache=()=>{};
ctx.getVoiceListFocusSnapshot=()=>null;ctx.getVoicePanelSnapshot=()=>null;ctx.restoreVoicePanels=()=>{};ctx.restoreVoiceListFocus=()=>{};
ctx.getStateVoiceCardsMarkup=voices=>voices.map(()=>'<article>fixture card</article>').join('');
ctx.refreshVoicesScope=()=>{};ctx.updateNarratorPreviewFields=()=>{};
ctx.loadCastLibrary=async()=>{};ctx.API.get=async url=>url==='/api/voice_config/snapshot'?native:[];ctx.createVoiceCard=()=>'<article>fixture card</article>';
vm.runInContext(source.slice(source.indexOf('async function refreshVoiceMetadata()'),source.indexOf('let _voiceResourcesRefreshedAt =')),ctx);
ctx.renderReadyCount=()=>{};ctx.onToggleHideReady=()=>{};ctx.window._voicesByName={};
vm.runInContext(source.slice(source.indexOf('function getVoiceCardMetadata('),source.indexOf('function createVoiceCard(')),ctx);
vm.runInContext(source.slice(source.indexOf('async function loadVoices('),source.indexOf('window.selectVoiceVersion =')),ctx);
await ctx.loadVoices();assert(container.innerHTML.includes('onclick="applyStableVoiceSeeds()"'),'Real voice loading must display the action');
assert(container.innerHTML.includes('&lt;ALICE&gt;&amp;'));assert(container.innerHTML.includes('fixture card'));
ctx.loadVoices=async full=>{assert.strictEqual(full,false);events.push('load');};events.length=0;
assert.strictEqual(posts.length,0,'Showing the preview must not write');
await ctx.applyStableVoiceSeeds();assert.strictEqual(posts.length,1);
assert.strictEqual(posts[0].url,'/api/voice_config/seed_unseeded');
assert.strictEqual(posts[0].data.revision,native.revision);assert.strictEqual(posts[0].data.book_token,native.book_token);
assert.deepStrictEqual(events,['flush','post','load']);assert(toasts.at(-1).includes('Backup: voice_config.json.bak-fixture'));
for(const changed of ['dirty','revision','book']){
 dirty=changed==='dirty';ctx._voiceCardsRevision=changed==='revision'?'0'.repeat(64):native.revision;
 ctx._voiceCardsBookToken=changed==='book'?'0'.repeat(64):native.book_token;
 await ctx.applyStableVoiceSeeds();assert.strictEqual(posts.length,1,'Changed displayed preview cannot apply');
 assert(toasts.at(-1).includes('reload voices'));
}
dirty=false;ctx._voiceCardsRevision=native.revision;ctx._voiceCardsBookToken=native.book_token;
failFlush=true;await ctx.applyStableVoiceSeeds();assert.strictEqual(posts.length,1);assert(toasts.at(-1).includes('pending edit failed'));
let releaseFlush,pendingFlushes=0;
const flushPending=new Promise(resolve=>{releaseFlush=resolve;});
ctx.flushVoiceSaves=async()=>{pendingFlushes++;await flushPending;};
const firstClick=ctx.applyStableVoiceSeeds(),secondClick=ctx.applyStableVoiceSeeds();
const flushAttempts=pendingFlushes;releaseFlush();await Promise.all([firstClick,secondClick]);
assert.strictEqual(flushAttempts,1,'A pending repair must block a second click before flushing');
assert.strictEqual(posts.length,2,'Two overlapping clicks must publish just one additional repair');
finished=true;
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', harness, str(source), json.dumps(native)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


class VoiceSeedValidationAndUseNormalizationTests(unittest.TestCase):
    """#3684 single voice-seed validator and #3683 candidate Use seed normalization."""

    def _candidate_client(self, root, stack, voices_data, speakers=("ALICE",)):
        path = root / "voice_config.json"
        path.write_text(json.dumps(voices_data), encoding="utf-8")
        script = root / "annotated_script.json"
        script.write_text(json.dumps([{"speaker": name, "text": "Hello there."} for name in speakers]),
                          encoding="utf-8")
        (root / "state.json").write_text('{"active_book_id":"book","book_generation":"one"}',
                                         encoding="utf-8")
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(path)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)))
        app = FastAPI()
        app.include_router(voices.router)
        return stack.enter_context(TestClient(app)), path

    def test_is_valid_voice_seed_enforces_bool_ascii_and_lower_bound(self):
        import voice_candidates
        from fastapi import HTTPException

        valid_seeds = (-1, 0, 1, 7, 4294967295, "-1", "-0", "-01", "0", "7", "007", "9" * 5000)
        invalid_seeds = (
            True, False, -2, -999, "-2", "-02", "-10", "-999", "-" + "9" * 5000,
            "\u0667", "-\u0661", "\u0967", "\uff10", "\u00b2",
            " 7 ", "+7", "7\n", "1_0", "", "abc", "7.0", "true",
            7.0, 7.9, -1.0, float("inf"), float("nan"), None, [7], {"seed": 7},
        )
        card = {"type": "custom", "voice": "Ryan", "description": "Warm.", "seed": 5}
        for seed in valid_seeds:
            with self.subTest(valid=seed):
                self.assertTrue(voice_candidates.is_valid_voice_seed(seed))
                self.assertNotIn("seed", voice_candidates.get_refused_fields({"seed": seed}))
                voices.get_validated_voice_changes("ALICE", card, {**card, "seed": seed})
        for seed in invalid_seeds:
            with self.subTest(invalid=seed):
                self.assertFalse(voice_candidates.is_valid_voice_seed(seed))
                self.assertIn("seed", voice_candidates.get_refused_fields({"seed": seed}))
                with self.assertRaises(HTTPException) as caught:
                    voices.get_validated_voice_changes("ALICE", card, {**card, "seed": seed})
                self.assertEqual(422, caught.exception.status_code)

    def test_changing_valid_int_seed_to_equal_bool_or_float_is_refused(self):
        from fastapi import HTTPException

        for before_seed, after_seed in ((1, True), (0, False), (7, 7.0)):
            with self.subTest(before=before_seed, after=after_seed):
                before = {"type": "custom", "voice": "Ryan", "seed": before_seed}
                after = {**before, "seed": after_seed}
                with self.assertRaises(HTTPException) as caught:
                    voices.get_validated_voice_changes("ALICE", before, after)
                self.assertEqual(422, caught.exception.status_code)

        # Non-dict previous version entries must be validated without raising TypeError.
        before_bad_ver = {"type": "custom", "voice": "Ryan", "versions": {"v1": 123}}
        voices.get_validated_voice_changes(
            "ALICE", before_bad_ver,
            {"type": "custom", "voice": "Ryan", "versions": {"v1": {"type": "custom", "seed": "7"}}},
        )
        for bad_seed in (True, -2):
            with self.subTest(bad_prev_version_seed=bad_seed):
                with self.assertRaises(HTTPException) as caught:
                    voices.get_validated_voice_changes(
                        "ALICE", before_bad_ver,
                        {"type": "custom", "voice": "Ryan", "versions": {"v1": {"type": "custom", "seed": bad_seed}}},
                    )
                self.assertEqual(422, caught.exception.status_code)

    def test_get_played_seed_always_returns_valid_seed(self):
        import voice_candidates

        cases = (
            ({"seed": 7}, 7),
            ({"seed": "7"}, "7"),
            ({"seed": -1}, -1),
            ({"seed": "-1"}, "-1"),
            ({"seed": "-0"}, "-0"),
            ({"seed": "9" * 5000}, "9" * 5000),
            ({}, -1),
            ({"seed": "abc"}, -1),
            ({"seed": None}, -1),
            ({"seed": ""}, -1),
            ({"seed": " 7 "}, 7),
            ({"seed": "+7"}, 7),
            ({"seed": 7.9}, 7),
            ({"seed": True}, 1),
            ({"seed": False}, 0),
            ({"seed": -2}, -1),
            ({"seed": "-2"}, -1),
            ({"seed": -7.9}, -1),
            ({"seed": "\u0667"}, 7),
            ({"seed": "-\u0667"}, -1),
            ({"seed": float("inf")}, -1),
            ({"seed": float("nan")}, -1),
            ({"seed": [7]}, -1),
        )
        for voice, expected in cases:
            with self.subTest(voice=voice):
                played = voice_candidates.get_played_seed(voice)
                self.assertEqual(expected, played)
                self.assertIs(type(expected), type(played))
                self.assertTrue(voice_candidates.is_valid_voice_seed(played))

    def test_use_normalizes_stored_non_int_seeds_and_restores_original_voice(self):
        # Exact #3683 repro flow: broken seed on active card -> Use other -> Use original back.
        other = {"candidate_id": "other", "type": "custom", "voice": "Aiden",
                 "description": "Deep, steady voice.", "seed": 7}
        cases = (
            ("abc", -1),
            (None, -1),
            ("", -1),
            (" 7 ", 7),
            (7.9, 7),
            (True, 1),
            (False, 0),
            (-2, -1),
            ("-2", -1),
            ("\u0667", 7),
            ("7", "7"),
            (7, 7),
        )
        for stored_seed, expected_seed in cases:
            with self.subTest(stored_seed=stored_seed), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                first_voice = {"type": "custom", "voice": "Ryan",
                               "description": "Warm, bright voice.", "seed": stored_seed}
                client, path = self._candidate_client(
                    root, stack, {"ALICE": {**first_voice, "candidates": [dict(other)]}})
                step1 = client.post("/api/voices/ALICE/candidates/other/select", json={})
                self.assertEqual(200, step1.status_code, step1.text)
                after_other = json.loads(path.read_text(encoding="utf-8"))["ALICE"]
                archived_id = next(c["candidate_id"] for c in after_other["candidates"]
                                   if c["candidate_id"] != "other")
                step2 = client.post(f"/api/voices/ALICE/candidates/{archived_id}/select", json={})
                self.assertEqual(200, step2.status_code, step2.text)
                restored = json.loads(path.read_text(encoding="utf-8"))["ALICE"]
                self.assertEqual("Ryan", restored["voice"])
                self.assertEqual(archived_id, restored["active_candidate"])
                self.assertEqual(expected_seed, restored["seed"])
                self.assertIs(type(expected_seed), type(restored["seed"]))

    def test_use_preserves_seedless_candidate_inheritance_and_add_still_refuses_bad_seeds(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            seedless = {"candidate_id": "seedless", "type": "lora",
                        "adapter_id": "warm", "adapter_path": "lora_models/warm"}
            card = {"type": "custom", "voice": "Ryan", "description": "Warm.", "seed": 11,
                    "candidates": [seedless]}
            client, path = self._candidate_client(root, stack, {"ALICE": card})

            # Adding a new candidate with a bad seed is still refused with 422.
            for bad_seed in ("abc", True, -2, "-2", "\u0667", 7.9, None):
                with self.subTest(add_bad_seed=bad_seed):
                    resp = client.post("/api/voices/ALICE/candidates", json={
                        "candidate_id": "bad_new",
                        "config": {"type": "lora", "adapter_id": "warm",
                                   "adapter_path": "lora_models/warm", "seed": bad_seed},
                    })
                    self.assertEqual(422, resp.status_code, resp.text)

            # Selecting a seedless candidate inherits the card's valid seed.
            resp = client.post("/api/voices/ALICE/candidates/seedless/select", json={})
            self.assertEqual(200, resp.status_code, resp.text)
            saved = json.loads(path.read_text(encoding="utf-8"))["ALICE"]
            self.assertEqual(11, saved["seed"])

            # Selecting a candidate with non-text ensemble members is still refused with 422.
            saved["candidates"].append({
                "candidate_id": "bad_members", "type": "ensemble",
                "members": ["ALICE", None], "seed": 7,
            })
            path.write_text(json.dumps({"ALICE": saved}), encoding="utf-8")
            bad_resp = client.post("/api/voices/ALICE/candidates/bad_members/select", json={})
            self.assertEqual(422, bad_resp.status_code, bad_resp.text)

    def test_use_does_not_rewrite_seedless_candidates_when_stored_seed_plays_same(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            # Card plays with seed 7; candidate has stored " 7 " (also plays as 7).
            # A sibling seedless candidate should not be stamped unnecessarily.
            spaced = {"candidate_id": "spaced", "type": "custom", "voice": "Aiden",
                      "description": "Deep.", "seed": " 7 "}
            sibling = {"candidate_id": "sibling", "type": "lora",
                       "adapter_id": "warm", "adapter_path": "lora_models/warm"}
            card = {"type": "custom", "voice": "Ryan", "description": "Warm.", "seed": 7,
                    "candidates": [spaced, sibling]}
            client, path = self._candidate_client(root, stack, {"ALICE": card})
            resp = client.post("/api/voices/ALICE/candidates/spaced/select", json={})
            self.assertEqual(200, resp.status_code, resp.text)
            saved = json.loads(path.read_text(encoding="utf-8"))["ALICE"]
            self.assertEqual(7, saved["seed"])
            kept_sibling = next(c for c in saved["candidates"] if c["candidate_id"] == "sibling")
            self.assertNotIn("seed", kept_sibling)

    def test_use_seedless_candidate_repairs_broken_active_card_seed(self):
        for broken_seed, expected_seed in (("abc", -1), (True, 1), (-2, -1)):
            with self.subTest(broken_seed=broken_seed), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                seedless = {"candidate_id": "seedless", "type": "lora",
                            "adapter_id": "warm", "adapter_path": "lora_models/warm"}
                card = {"type": "custom", "voice": "Ryan", "description": "Warm.",
                        "seed": broken_seed, "candidates": [seedless]}
                client, path = self._candidate_client(root, stack, {"ALICE": card})
                resp = client.post("/api/voices/ALICE/candidates/seedless/select", json={})
                self.assertEqual(200, resp.status_code, resp.text)
                saved = json.loads(path.read_text(encoding="utf-8"))["ALICE"]
                self.assertEqual(expected_seed, saved["seed"])
                self.assertIs(int, type(saved["seed"]))
