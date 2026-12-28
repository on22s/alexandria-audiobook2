"""Regression and held-out tests for the Voices page card fixes (#3866, #3678, #3681, #3731).

Every test runs the real app-core.js code in Node and the real FastAPI routes in
app/routers/voices.py against synthetic books in temporary directories.
"""
import errno
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import AppError, handle_app_error
from project import ProjectManager
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests.test_voice_candidate_page_save import DESIGNED, LINES, VoicesPageCase
from tests.test_voice_design_text_range import state_book
from tests.test_voice_page_unedited_save import FinishedBookCase, PRESET
from tests.frontend_source import build_frontend_js_dir

APP_DIR = Path(__file__).resolve().parent.parent
CORE_JS = (build_frontend_js_dir() / 'app-core.js')
I18N_DIR = APP_DIR / "static" / "i18n"
PAGE_FIXTURE = Path(__file__).resolve().with_name("voice_card_page_save_fixture.js")


def run_node_page(snapshot_voices, models, steps, *, switched=False):
    result = subprocess.run(
        ["node", str(PAGE_FIXTURE), str(CORE_JS)],
        input=json.dumps({
            "voices": snapshot_voices,
            "models": models,
            "steps": steps,
            "switched": switched,
        }),
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    return json.loads(result.stdout)


def run_open_voice_states(speaker, *, status=None, body=None, network_error=None, initial_html=""):
    script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path');
const src = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const target = {innerHTML: input.initial_html || '', isConnected: true, querySelectorAll: () => []};
const card = {dataset: {voice: input.speaker}, isConnected: true, querySelector: () => target};
const button = {disabled: false, closest: () => card, setAttribute() {}, removeAttribute() {}};
const toasts = [];
const ctx = {
    currentBookFilename: 'book.json', window: null, console: {debug() {}},
    escapeHtml: v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;'),
    showToast: (m, kind) => toasts.push({message: m, kind}),
    renderVoiceStateRows: () => 'rendered-rows',
    API: {get: async () => {
        if (input.network_error) { throw new Error(input.network_error); }
        const body = input.body || {};
        const err = new Error(body.detail || ('HTTP ' + input.status));
        err.status = input.status;
        err.detail = body.detail;
        if (body.message_key) { err.messageKey = body.message_key; }
        if (body.message_values) { err.messageValues = body.message_values; }
        if (body.data) { err.data = body.data; }
        throw err;
    }},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'app-i18n.js'), 'utf8'), ctx);
const dStart = src.indexOf('function formatServerValues(');
const dEnd = src.indexOf('function getBracketRoleLabels(', dStart);
vm.runInContext(src.slice(dStart, dEnd), ctx);
const descStart = src.indexOf('function describeApiError(');
const descEnd = src.indexOf('function setFieldFeedback(', descStart);
vm.runInContext(src.slice(descStart, descEnd), ctx);
const a = src.indexOf('const pendingVoiceStateLoads =');
vm.runInContext(src.slice(a, src.indexOf('async function applyVoiceStates(', a)), ctx);
ctx.openVoiceStates(button).then(() => {
    console.log(JSON.stringify({
        html: target.innerHTML,
        toasts,
        stored: ctx._voiceStateSuggestions?.[input.speaker] || null,
    }));
}).catch(err => { console.error(err); process.exitCode = 1; });
"""
    res = subprocess.run(
        ["node", "-e", script, str(CORE_JS)],
        input=json.dumps({
            "speaker": speaker,
            "status": status,
            "body": body,
            "network_error": network_error,
            "initial_html": initial_html,
        }),
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(res.stderr or res.stdout)
    return json.loads(res.stdout)


class DamagedCandidatesSaveTests(FinishedBookCase):
    """#3866: one damaged card never blocks healthy saves; editing the damaged card refuses by name."""

    def setUp(self):
        super().setUp()
        self.app.add_exception_handler(AppError, handle_app_error)

    def test_damaged_candidates_card_does_not_block_saving_healthy_card_and_shows_warning(self):
        for bad in (5, 0, False, "", "text", {"one": PRESET}, True):
            with self.subTest(candidates=bad):
                cards = {"ANNA": {**PRESET, "candidates": bad}, "BOB": PRESET, "CARL": PRESET}
                self.open_finished_book(cards)
                self.save_page({"BOB": {"character-style": "Warm"}})
                saved = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
                self.assertEqual("Warm", saved["BOB"]["character_style"])
                self.assertEqual(cards["ANNA"], saved["ANNA"])
                self.assertEqual(cards["CARL"], saved["CARL"])
                self.assertEqual({"BOB"}, self.get_reset_speakers())

        # Card markup warns visibly on damaged candidates and stays quiet on healthy/empty ones.
        script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path');
const src = fs.readFileSync(process.argv[1], 'utf8');
const ctx = {window: null, escapeHtml: v => String(v), getLocalAudioUrl: String, getLoraModelsById: () => new Map(), getInlineStringArgument: JSON.stringify};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'app-i18n.js'), 'utf8'), ctx);
const a = src.indexOf('function getVoiceCandidateMarkup(');
const b = src.indexOf('function getLibraryVoiceReference(', a);
vm.runInContext(src.slice(a, b), ctx);
console.log(JSON.stringify({
    damaged: ctx.getVoiceCandidateMarkup(5, null),
    damaged_map: ctx.getVoiceCandidateMarkup({a: {candidate_id: 'x'}}, null),
    falsy_empty_map: ctx.getVoiceCandidateMarkup({}, null),
    falsy_zero: ctx.getVoiceCandidateMarkup(0, null),
    falsy_false: ctx.getVoiceCandidateMarkup(false, null),
    falsy_str: ctx.getVoiceCandidateMarkup('', null),
    empty: ctx.getVoiceCandidateMarkup([], null),
    nil: ctx.getVoiceCandidateMarkup(null, null),
    null_row: ctx.getVoiceCandidateMarkup([null], null),
    mixed_rows: ctx.getVoiceCandidateMarkup([{candidate_id: 'c1', type: 'custom', voice: 'Ryan'}, null, 5], null),
}));
"""
        out = json.loads(subprocess.check_output(["node", "-e", script, str(CORE_JS)], text=True))
        self.assertIn("voice_config.json", out["damaged"])
        self.assertIn("damaged", out["damaged"].lower())
        self.assertIn("damaged", out["damaged_map"].lower())
        for key in ("falsy_empty_map", "falsy_zero", "falsy_false", "falsy_str", "empty", "nil", "null_row"):
            self.assertEqual("", out[key], key)
        self.assertIn("c1", out["mixed_rows"])
        self.assertNotIn("damaged", out["mixed_rows"].lower())

    def test_editing_damaged_card_refuses_with_candidates_damaged_naming_character(self):
        for edit_name, edit in (
            ("voice", {"ANNA": {"voice-select": "Serena"}}),
            ("ready", {"ANNA": {"voice-ready": [""]}}),
            ("presentation", {"ANNA": {"voice-presentation": "Lower tone"}}),
        ):
            with self.subTest(edit=edit_name):
                cards = {"ANNA": {**PRESET, "candidates": 5}, "BOB": PRESET}
                self.open_finished_book(cards)
                before = (self.root / "voice_config.json").read_bytes()
                snapshot = self.client.get("/api/voice_config/snapshot").json()
                payload = run_node_page(snapshot["voices"], [], [edit])[0]
                self.assertIn("ANNA", payload)
                resp = self.client.post("/api/voice_config/save", json={
                    "voices": payload, "revision": snapshot["revision"], "book_token": snapshot["book_token"],
                })
                body = resp.json()
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual("error.voice.candidates_damaged_save", body.get("message_key"))
                self.assertEqual({"character": "ANNA", "file": "voice_config.json"}, body.get("message_values"))
                self.assertIn('"ANNA"', body.get("detail", ""))
                self.assertEqual(before, (self.root / "voice_config.json").read_bytes())

    def test_unsendable_null_or_mixed_list_candidates_still_allow_healthy_edit_and_preserve_data(self):
        for value in (None, [5, {"candidate_id": "x", "type": "custom", "voice": "Serena"}]):
            with self.subTest(candidates=value):
                cards = {"ANNA": {**PRESET, "candidates": value}, "BOB": PRESET}
                self.open_finished_book(cards)
                self.save_page({"ANNA": {"character-style": "Calm"}})
                saved = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
                self.assertEqual("Calm", saved["ANNA"]["character_style"])
                self.assertEqual(value, saved["ANNA"]["candidates"])

    def test_damaged_base_card_with_state_version_allows_unedited_other_save_and_refuses_state_edit(self):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        first = targets[0]["version_id"]
        saved["ARTHUR"]["candidates"] = 5
        saved["NARRATOR"] = PRESET
        (self.root / "voice_config.json").write_text(json.dumps(saved), encoding="utf-8")
        self.finish_lines()

        # Editing NARRATOR leaves ARTHUR (with its damaged candidates and unedited state card) untouched.
        self.save_page({"NARRATOR": {"character-style": "Measured"}})
        after = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
        self.assertEqual("Measured", after["NARRATOR"]["character_style"])
        self.assertEqual(5, after["ARTHUR"]["candidates"])

        # Editing ARTHUR's state card refuses cleanly with error.voice.candidates_damaged naming ARTHUR.
        before = (self.root / "voice_config.json").read_bytes()
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        payload = run_node_page(snapshot["voices"], [], [{first: {"voice-seed": "9"}}])[0]
        resp = self.client.post("/api/voice_config/save", json={
            "voices": payload, "revision": snapshot["revision"], "book_token": snapshot["book_token"],
        })
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual("error.voice.candidates_damaged_save", resp.json().get("message_key"))
        self.assertEqual("ARTHUR", resp.json().get("message_values", {}).get("character"))
        self.assertEqual(before, (self.root / "voice_config.json").read_bytes())


class EditedDetailsTests(VoicesPageCase):
    """An edit that was saved and then undone is saved again, and no edit is dropped without a refusal."""
    rewrites = False

    def test_an_undone_detail_is_undone_in_the_file(self):
        voice = {"type": "custom", "voice": "Ryan", "seed": 7}
        for control, key, value, undone in (("alias-select", "alias_of", "BOB", ""), ("voice-presentation", "voice_presentation", "Warm", ""),
                                            ("voice-ready", "ready", [""], [])):
            with self.subTest(control):
                self.open_book({"ALICE": voice, "BOB": voice}, ["BOB"])
                self.save_page({"ALICE": {control: value}}, {"ALICE": {control: undone}})
                self.assertFalse(self.get_card().get(key))

    def test_edits_of_a_character_with_damaged_saved_voices_are_refused_until_undone(self):
        clone = {**DESIGNED, "candidates": 5}
        self.open_book({"ALICE": clone, "BOB": {"type": "custom", "voice": "Ryan"}}, ["BOB"])
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        steps = [{"ALICE": {"persona-description": "New"}}, {"ALICE": {"persona-description": clone["description"]}, "BOB": {"character-style": "Calm"}}]
        edited, undone = run_node_page(snapshot["voices"], [], steps)
        self.assertEqual([], edited["ALICE"]["candidates"])
        self.assertEqual({"BOB"}, set(undone))

    def test_an_undone_edit_of_a_character_with_other_damaged_data_lets_the_others_save(self):
        voice, other = {"type": "custom", "voice": "Ryan"}, {"type": "custom", "voice": "Serena"}
        for damage in ({"versions": {"old": 5}}, {"versions": None}, {"persona_status": 5}, {"adapter_generation_sha256": "short"},
                       {"active_candidate": 5}, {"candidates": 5, "voice_presentation": "Low\nand warm"}, {"candidates": 5, "voice_presentation": 5}):
            with self.subTest(damage):
                self.open_book({"ALICE": {**voice, **damage}, "BOB": other}, ["BOB"])
                snapshot = self.client.get("/api/voice_config/snapshot").json()
                shown = str(damage.get("voice_presentation", "")).replace("\n", "")
                untouched, edited, undone = run_node_page(snapshot["voices"], [], [
                    {"BOB": {"character-style": "Calm"}}, {"ALICE": {"voice-presentation": "Dry", "voice-select": "Vivian"}},
                    {"ALICE": {"voice-presentation": shown, "voice-select": "Ryan"}}])
                self.assertEqual([{"BOB"}, {"ALICE", "BOB"}, {"BOB"}], [set(untouched), set(edited), set(undone)])

    def test_saved_voice_buttons_work_beside_a_bad_row(self):
        for row in (None, 5):
            with self.subTest(row):
                good = {"candidate_id": "a", "type": "custom", "voice": "Vivian"}
                self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": [row, good]}})
                url = "/api/voices/ALICE/candidates/a"
                self.assertTrue(self.request("post", url + "/favorite", json={"favorite": True})["favorite"])
                self.request("delete", url)
                self.assertEqual([row], self.get_card()["candidates"])

    def test_an_undone_edit_is_saved_beside_an_empty_object_of_saved_voices(self):
        self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": {}}})
        self.save_page({"ALICE": {"voice-ready": [""], "voice-select": "Vivian"}}, {"ALICE": {"voice-ready": [], "voice-select": "Ryan"}})
        self.assertEqual((False, "Ryan"), (self.get_card()["ready"], self.get_card()["voice"]))

    def test_use_keeps_a_saved_adapter_path(self):
        saved = {"candidate_id": "warm", "type": "lora", "adapter_id": "warm", "adapter_path": "lora_models/warm_v2"}
        self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": [saved]}})
        self.assertEqual("lora_models/warm_v2", self.use("warm")["adapter_path"])
        self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": [
            {"candidate_id": "b", "type": "builtin_lora", "adapter_id": "builtin_alto", "adapter_path": None}]}})
        self.assertFalse(self.use("b").get("adapter_path"))

    def test_a_state_version_keeps_saved_voices_beside_a_bad_row(self):
        targets, _ = state_book(self.root)
        self.speaker, self.version = "ARTHUR", targets[1]["version_id"]
        config = json.loads((self.root / "voice_config.json").read_text())
        saved = config["ARTHUR"]["versions"][self.version]["candidates"] = [{"candidate_id": "a", "type": "custom", "voice": "Vivian"}, 5]
        (self.root / "voice_config.json").write_text(json.dumps(config))
        self.save_page({self.version: {"ref-text": "New words."}})
        self.assertEqual(("New words.", saved), (self.get_card()["ref_text"], self.get_card()["candidates"]))

    def test_one_voice_for_the_book_ignores_damaged_saved_voices(self):
        self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": 5}, "BOB": {"type": "custom", "voice": "Serena"}}, ["BOB"])
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        guards = {"revision": snapshot["revision"], "book_token": snapshot["book_token"]}
        proposal = self.request("post", "/api/voice_config/single-voice-preview", json={"source_speaker": "BOB", **guards})
        self.request("post", "/api/voice_config/save", json={"voices": proposal["voices"], **guards})
        self.assertEqual(("Serena", 5), (self.get_card()["voice"], self.get_card()["candidates"]))

    def test_falsy_candidates_allow_suggest_and_edits(self):
        self.app.add_exception_handler(AppError, handle_app_error)
        for falsy in ({}, "", 0, False):
            with self.subTest(candidates=falsy):
                self.open_book({"ALICE": {"type": "custom", "voice": "Ryan", "candidates": falsy}, "BOB": PRESET}, ["BOB"])
                (self.root / "chunks.json").write_text(json.dumps([
                    {"id": 0, "uid": "1" * 32, "speaker": "ALICE", "text": LINES[0], "instruct": "", "status": "pending", "audio_path": None},
                ]))
                self.save_page({"ALICE": {"character-style": "Warm"}})
                self.assertEqual("Warm", self.get_card()["character_style"])
                with patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", str(self.root / "voice_library.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"ALICE": 3, "BOB": 3}), \
                     patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", lambda **k: [
                         {"adapter_id": "warm", "type": "lora", "name": "Warm", "gender": "female", "description": "", "age_group": "adult"}
                     ]):
                    resp = self.client.post("/api/suggest_voices/apply", json={
                        "character": "ALICE", "suggestion": {"adapter_id": "warm", "book_id": ""},
                    })
                self.assertEqual(200, resp.status_code, resp.text)
                self.assertEqual("lora", self.get_card()["type"])
                self.assertEqual("warm", self.get_card()["adapter_id"])

    def test_state_card_detail_edits_with_damaged_base_refuse_until_undone(self):
        targets, _ = state_book(self.root)
        version_id = targets[1]["version_id"]
        config = json.loads((self.root / "voice_config.json").read_text())
        config["ARTHUR"]["candidates"] = 5
        config["NARRATOR"] = PRESET
        (self.root / "voice_config.json").write_text(json.dumps(config))
        snap = self.client.get("/api/voice_config/snapshot").json()
        orig_desc = config["ARTHUR"]["versions"][version_id]["description"]
        for control, edited, restored in (
            ("voice-ready", [""], []),
            ("voice-presentation", "Warm", ""),
            ("persona-description", "Changed persona", orig_desc),
        ):
            with self.subTest(control=control):
                p_edit, p_undo = run_node_page(snap["voices"], [], [
                    {version_id: {control: edited}},
                    {version_id: {control: restored}, "NARRATOR": {"character-style": "Calm"}},
                ])
                self.assertEqual([], p_edit["ARTHUR"]["candidates"])
                self.assertNotIn("ARTHUR", p_undo)
                self.assertIn("NARRATOR", p_undo)


class SuggestedTrainedAdapterTests(VoicesPageCase):
    """#3678: suggested trained adapters carry lora_models/<id> immediately on save and Use."""

    rewrites = False

    def setUp(self):
        super().setUp()
        self.app.add_exception_handler(AppError, handle_app_error)

    def test_suggested_trained_adapter_renders_on_first_use_without_duplicate_after_save(self):
        self.open_book({"ALICE": DESIGNED})
        node_script = r"""
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(process.argv[1], 'utf8');
const a = src.indexOf('function getLoraModelsById('), b = src.indexOf('async function suggestVoices(', a);
const ctx = {window: {_loraModelsCache: [
    {id: 'warm_tenor', name: 'Warm tenor', description: 'Warm voice', gender: 'male', age_group: 'adult'},
    {id: 'builtin_alto', name: 'Alto', builtin: true, downloaded: true, adapter_path: 'builtin_lora/builtin_alto'},
    {id: 'builtin_missing', name: 'Pending', builtin: true, downloaded: false, adapter_path: null},
]}};
vm.createContext(ctx);
vm.runInContext(src.slice(a, b), ctx);
console.log(JSON.stringify({
    trained: ctx.getSuggestionCandidateConfig({type: 'lora'}, 'warm_tenor', 0),
    unknown: ctx.getSuggestionCandidateConfig({type: 'lora'}, 'mystery', 0),
    builtin: ctx.getSuggestionCandidateConfig({type: 'builtin_lora'}, 'builtin_alto', 0),
    undownloaded: ctx.getSuggestionCandidateConfig({type: 'builtin_lora'}, 'builtin_missing', 0),
}));
"""
        configs = json.loads(subprocess.check_output(["node", "-e", node_script, str(CORE_JS)], text=True))
        self.assertEqual("lora_models/warm_tenor", configs["trained"]["adapter_path"])
        self.assertIsNone(configs["unknown"]["adapter_path"])
        self.assertEqual("builtin_lora/builtin_alto", configs["builtin"]["adapter_path"])
        self.assertIsNone(configs["undownloaded"]["adapter_path"])

        # Add suggested candidate and press Use: adapter_path is ready before any page save.
        self.candidate_request("", candidate_id="warm_tenor", config=configs["trained"])
        card = self.use("warm_tenor")
        self.assertEqual("lora_models/warm_tenor", card["adapter_path"])
        self.assertEqual("warm_tenor", card["active_candidate"])
        # Saving the Voices page and switching back does not duplicate warm_tenor.
        self.save_page()
        first_saved_id = next(c["candidate_id"] for c in card["candidates"] if c["candidate_id"] != "warm_tenor")
        after = self.use(first_saved_id)
        warm_copies = [c for c in after["candidates"] if c.get("adapter_id") == "warm_tenor"]
        self.assertEqual(1, len(warm_copies))
        self.assertEqual("lora_models/warm_tenor", warm_copies[0]["adapter_path"])

    def test_use_fills_missing_adapter_path_on_already_saved_trained_candidate_and_refuses_bad_id(self):
        for missing_path in (None, ""):
            with self.subTest(adapter_path=missing_path):
                self.open_book({"ALICE": {**DESIGNED, "candidates": [
                    {"candidate_id": "warm_tenor", "type": "lora", "adapter_id": "warm_tenor",
                     "adapter_path": missing_path, "source": "auto_suggest"},
                ]}})
                card = self.use("warm_tenor")
                self.assertEqual("lora_models/warm_tenor", card["adapter_path"])
                # Re-using the legacy candidate a second time still yields a renderable path.
                other = next(c["candidate_id"] for c in card["candidates"] if c["candidate_id"] != "warm_tenor")
                self.use(other)
                card_again = self.use("warm_tenor")
                self.assertEqual("lora_models/warm_tenor", card_again["adapter_path"])

        # Path traversal / invalid adapter_id is still refused.
        self.open_book({"ALICE": {**PRESET, "candidates": [
            {"candidate_id": "bad", "type": "lora", "adapter_id": "../escape", "adapter_path": None},
        ]}})
        resp = self.client.post("/api/voices/ALICE/candidates/bad/select", json={})
        self.assertEqual(422, resp.status_code, resp.text)
        self.assertEqual("error.voice.invalid_adapter_id", resp.json().get("message_key"))


class BuiltinAdapterGenderTests(FinishedBookCase):
    """#3681: built-in LoRA adapters without male/female gender render in Other and survive save."""

    def test_non_binary_unknown_or_missing_gender_builtin_adapters_survive_unedited_save(self):
        models = [
            {"id": "builtin_male", "name": "Male Voice", "gender": "male", "builtin": True, "downloaded": True,
             "adapter_path": "builtin_lora/builtin_male", "description": "Deep."},
            {"id": "builtin_female", "name": "Female Voice", "gender": "female", "builtin": True, "downloaded": True,
             "adapter_path": "builtin_lora/builtin_female", "description": "Warm."},
            {"id": "builtin_unknown", "name": "Unknown Voice", "gender": "unknown", "builtin": True, "downloaded": True,
             "adapter_path": "builtin_lora/builtin_unknown", "description": "Neutral."},
            {"id": "builtin_nonbinary", "name": "Nonbinary Voice", "gender": "nonbinary", "builtin": True, "downloaded": True,
             "adapter_path": "builtin_lora/builtin_nonbinary", "description": "Clear."},
            {"id": "builtin_missing", "name": "Missing Gender", "builtin": True, "downloaded": True,
             "adapter_path": "builtin_lora/builtin_missing", "description": "Plain."},
            {"id": "builtin_pending", "name": "Pending Other", "gender": "unknown", "builtin": True, "downloaded": False,
             "adapter_path": None, "description": "Not fetched."},
        ]
        cards = {
            f"CHAR_{idx}": {
                "type": "builtin_lora",
                "adapter_id": model["id"],
                "adapter_path": model["adapter_path"],
                "seed": "-1",
            }
            for idx, model in enumerate(models[:5])
        }
        self.open_finished_book(cards)
        before_bytes = (self.root / "voice_config.json").read_bytes()
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        payload = run_node_page(snapshot["voices"], models, [{}])[0]
        resp = self.client.post("/api/voice_config/save", json={
            "voices": payload, "revision": snapshot["revision"], "book_token": snapshot["book_token"],
        })
        self.assertEqual(200, resp.status_code, resp.text)
        self.assertEqual(before_bytes, (self.root / "voice_config.json").read_bytes())
        self.assertEqual(set(), self.get_reset_speakers())

        # Verify the rendered HTML puts Other entries in an Other optgroup and disables undownloaded ones.
        script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path');
const src = fs.readFileSync(process.argv[1], 'utf8');
const models = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = {
    console, document: {querySelectorAll: () => [], getElementById: () => null},
    localStorage: {getItem: () => null, setItem() {}, removeItem() {}},
    getLocalAudioUrl: String, renderStyleTimeline: () => '',
    AVAILABLE_VOICES: ['Aiden', 'Ryan'],
    _loraModelsCache: models, _cloneVoicesCache: [], _designedVoicesCache: [],
    _voicesNames: ['ALICE'], _voicesByName: {ALICE: {name: 'ALICE', config: {type: 'builtin_lora', adapter_id: 'builtin_unknown'}}},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'app-i18n.js'), 'utf8'), ctx);
for (const [first, last] of [
    ['// Voice roster dropdowns:', '// End voice roster dropdowns.'],
    ['function escapeHtml(', '// Parse a numeric input'],
    ['function getVoiceCandidateMarkup(', '// One look for every Voices-tab preview button'],
    ['function suggestEnsembleMembers(', 'function showVoiceTypeOptions('],
    ['function getTraitBadgeHtml(', '// Suggest members'],
]) {
    const start = src.indexOf(first), end = src.indexOf(last, start);
    vm.runInContext(src.slice(start, end), ctx);
}
console.log(ctx.createVoiceCard({name: 'ALICE', config: {type: 'builtin_lora', adapter_id: 'builtin_unknown'}}, 0, 'b'.repeat(64)));
"""
        html = subprocess.check_output(["node", "-e", script, str(CORE_JS)], input=json.dumps(models), text=True)
        self.assertIn('<optgroup label="Other">', html)
        self.assertIn('value="builtin_unknown" selected', html)
        self.assertIn('value="builtin_pending"  disabled', html)
        self.assertIn("(not downloaded)", html)


class DamagedVoiceChangesTests(unittest.TestCase):
    """#3731: damaged version_timeline reports damaged error + Clear (with backup), not connection error."""

    def _setup_book(self, root: Path, voice_config: dict, speakers=("ANNA", "BOB")):
        script = [{"speaker": name, "text": line} for name in speakers for line in LINES]
        (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
        (root / "voice_config.json").write_text(json.dumps(voice_config), encoding="utf-8")
        manager = ProjectManager(str(root))
        rows = manager.load_chunks()
        for index, row in enumerate(rows):
            audio = root / "voicelines" / f"{index}.mp3"
            audio.parent.mkdir(exist_ok=True)
            audio.write_bytes(b"synthetic")
            row.update(status="done", audio_path=f"voicelines/{index}.mp3")
        manager.save_chunks(rows)
        return manager

    def _client(self):
        app = FastAPI()
        app.include_router(voices.router)
        app.add_exception_handler(AppError, handle_app_error)
        return TestClient(app, raise_server_exceptions=False)

    def test_damaged_timeline_variants_expose_clear_backup_original_and_invalidate_speaker_only(self):
        cases = (
            ("non_int_index", [{"from_index": "x", "version_id": "older"}], 409, "error.voice.timeline_malformed"),
            ("empty_version_id", [{"from_index": 0, "version_id": ""}], 400, "error.voice.timeline_invalid_voice_data"),
            ("non_list_timeline", "corrupt", 409, "error.voice.timeline_malformed"),
        )
        for label, bad_timeline, expected_status, expected_key in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = {
                    "ANNA": {
                        "type": "custom", "voice": "Ryan",
                        "versions": {"older": {"type": "custom", "voice": "Serena"}},
                        "version_timeline": bad_timeline,
                    },
                    "BOB": PRESET,
                }
                manager = self._setup_book(root, cfg)
                original_bytes = (root / "voice_config.json").read_bytes()
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                     self._client() as client:
                    resp = client.get("/api/voices/ANNA/state_timeline")
                    body = resp.json()
                    self.assertEqual(expected_status, resp.status_code, resp.text)
                    self.assertEqual(expected_key, body.get("message_key"))
                    self.assertTrue(body.get("data", {}).get("can_clear"))
                    rev = body["data"]["timeline_revision"]

                    ui = run_open_voice_states("ANNA", status=resp.status_code, body=body)
                    self.assertNotIn("Check that Alexandria is running", ui["html"])
                    self.assertIn("clearVoiceStates(this)", ui["html"])
                    self.assertIn("Retry voice changes", ui["html"])
                    self.assertEqual(rev, ui["stored"]["timeline_revision"])

                    # Stale revision is refused with no write and no backup.
                    snap = client.get("/api/voice_config/snapshot").json()
                    stale = client.delete("/api/voices/ANNA/version_timeline", params={
                        "book_token": snap["book_token"], "expected_timeline_revision": "0" * 64,
                    })
                    self.assertEqual(409, stale.status_code)
                    self.assertEqual([], list(root.glob("voice_config.json.bak-*")))
                    self.assertEqual(original_bytes, (root / "voice_config.json").read_bytes())

                    # Matching revision clears version_timeline and saves an exact backup first.
                    cleared = client.delete("/api/voices/ANNA/version_timeline", params={
                        "book_token": snap["book_token"], "expected_timeline_revision": rev,
                    })
                    self.assertEqual(200, cleared.status_code, cleared.text)
                    backup_name = cleared.json().get("backup")
                    self.assertTrue(backup_name and backup_name.startswith("voice_config.json.bak-"))
                    self.assertEqual(original_bytes, (root / backup_name).read_bytes())

                    after = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
                    self.assertNotIn("version_timeline", after["ANNA"])
                    self.assertEqual({"older": {"type": "custom", "voice": "Serena"}}, after["ANNA"]["versions"])
                    self.assertEqual(PRESET, after["BOB"])

                    # ANNA's chunks are pending; BOB's finished audio stays done.
                    rows = manager.load_chunks()
                    self.assertTrue(all(r["status"] == "pending" for r in rows if r["speaker"] == "ANNA"))
                    self.assertTrue(all(r["status"] == "done" for r in rows if r["speaker"] == "BOB"))

                    # Opening Voice changes again now succeeds cleanly.
                    reloaded = client.get("/api/voices/ANNA/state_timeline")
                    self.assertEqual(200, reloaded.status_code, reloaded.text)

    def test_other_speaker_corruption_or_backup_failure_refuses_clear_safely(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "ANNA": {"type": "custom", "voice": "Ryan",
                         "version_timeline": [{"from_index": "x", "version_id": "older"}]},
                "BOB": {"type": "custom", "voice": "Serena", "versions": []},
            }
            manager = self._setup_book(root, cfg)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                 self._client() as client:
                resp = client.get("/api/voices/ANNA/state_timeline")
                body = resp.json()
                self.assertEqual(400, resp.status_code)
                self.assertFalse((body.get("data") or {}).get("can_clear"))

                ui = run_open_voice_states("ANNA", status=400, body={
                    "detail": "Saved voice data is invalid.",
                    "message_key": "error.voice.timeline_invalid_voice_data",
                })
                self.assertNotIn("clearVoiceStates(this)", ui["html"])
                self.assertNotIn("Check that Alexandria is running", ui["html"])
                self.assertIn("voice_config.json", ui["html"])

        # Backup I/O failure cleans up partial backups, returns a clear error,
        # and leaves voice_config.json and chunks untouched.
        for label, exc, expected_status, expected_key in (
            ("permission", PermissionError(errno.EACCES, "denied"), 409, "error.voice.timeline_backup_failed"),
            ("disk_full", OSError(errno.ENOSPC, "disk full"), 507, "error.voice.disk_full"),
        ):
            with self.subTest(backup_error=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = {"ANNA": {"type": "custom", "voice": "Ryan",
                                "version_timeline": [{"from_index": "x", "version_id": "older"}]}}
                manager = self._setup_book(root, cfg, speakers=("ANNA",))
                before_cfg = (root / "voice_config.json").read_bytes()
                before_chunks = (root / "chunks.json").read_bytes()

                def partial_copy(src, dst, _exc=exc, **kwargs):
                    Path(dst).write_bytes(Path(src).read_bytes()[:20])
                    raise _exc

                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                     self._client() as client:
                    rev = client.get("/api/voices/ANNA/state_timeline").json()["data"]["timeline_revision"]
                    snap = client.get("/api/voice_config/snapshot").json()
                    with patch.object(shutil, "copy2", side_effect=partial_copy):
                        resp = client.delete("/api/voices/ANNA/version_timeline", params={
                            "book_token": snap["book_token"], "expected_timeline_revision": rev,
                        })
                    self.assertEqual(expected_status, resp.status_code, resp.text)
                    self.assertEqual(expected_key, resp.json().get("message_key"))
                    self.assertEqual(before_cfg, (root / "voice_config.json").read_bytes())
                    self.assertEqual(before_chunks, (root / "chunks.json").read_bytes())
                    self.assertEqual([], list(root.glob("voice_config.json.bak-*")))

        # An older backup is never overwritten.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manager = self._setup_book(root, {"ANNA": {"type": "custom", "voice": "Ryan", "version_timeline": "damaged"}}, speakers=("ANNA",))
            (root / "voice_config.json.bak-5").write_text("older")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                 patch.object(voices.time, "time_ns", return_value=5), self._client() as client:
                rev = client.get("/api/voices/ANNA/state_timeline").json()["data"]["timeline_revision"]
                resp = client.delete("/api/voices/ANNA/version_timeline", params={"expected_timeline_revision": rev})
            self.assertEqual((409, "error.voice.timeline_backup_failed"), (resp.status_code, resp.json().get("message_key")))
            self.assertEqual("older", (root / "voice_config.json.bak-5").read_text())

        # Clear confirmation tells the user that ALL lines of the character reset when damaged.
        confirm_script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path');
const src = fs.readFileSync(process.argv[1], 'utf8');
const seen = [];
const card = {dataset: {voice: 'ANNA'}, isConnected: true, querySelectorAll: () => []};
const button = {disabled: false, innerHTML: 'Clear', closest: () => card, setAttribute() {}, removeAttribute() {}};
const ctx = {
    currentBookFilename: 'book.json', window: null, _voiceSaveSnapshot: {book_token: 'a'.repeat(64)},
    _voiceStateSuggestions: {ANNA: {timeline_revision: 'b'.repeat(64), damaged: true}},
    showConfirm: async msg => { seen.push(msg); return false; },
    showToast() {}, showActionError() {}, flushVoiceSaves: async () => {},
    API: {del: async () => ({})}, loadVoices: async () => {},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'app-i18n.js'), 'utf8'), ctx);
const a = src.indexOf('const pendingVoiceStateSaves =');
const b = src.indexOf('// Editor: from this line on,', a);
vm.runInContext(src.slice(a, b), ctx);
(async () => {
    await ctx.clearVoiceStates(button);
    ctx._voiceStateSuggestions.ANNA.damaged = false;
    await ctx.clearVoiceStates(button);
    console.log(JSON.stringify(seen));
})();
"""
        prompts = json.loads(subprocess.check_output(["node", "-e", confirm_script, str(CORE_JS)], text=True))
        self.assertIn("All lines of ANNA", prompts[0])
        self.assertIn("backup", prompts[0].lower())
        self.assertIn("Affected lines", prompts[1])

    def test_only_a_clear_of_damaged_voice_changes_passes_the_damage_and_makes_a_backup(self):
        for timeline, damaged in (([{"from_index": 1, "version_id": "older"}], False), ("damaged", True)):
            with self.subTest(timeline), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                manager = self._setup_book(root, {"ANNA": {
                    "type": "custom", "voice": "Ryan", "versions": {"older": {"type": "custom", "voice": "Serena"}},
                    "version_timeline": timeline}}, speakers=("ANNA",))
                before = (root / "voice_config.json").read_bytes()
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), self._client() as client:
                    if damaged:
                        token = client.get("/api/voice_config/snapshot").json()["book_token"]
                        saved = client.post("/api/voices/ANNA/style_timeline", json={
                            "from_index": 0, "book_token": token, "character_style": "Dry"})
                        self.assertEqual((409, "error.voice.timeline_malformed"), (saved.status_code, saved.json().get("message_key")))
                        self.assertEqual(before, (root / "voice_config.json").read_bytes())
                    else:
                        revision = client.get("/api/voices/ANNA/state_timeline").json()["timeline_revision"]
                        cleared = client.delete("/api/voices/ANNA/version_timeline", params={"expected_timeline_revision": revision})
                        self.assertEqual({"status": "cleared", "speaker": "ANNA"}, cleared.json())
                self.assertEqual([], list(root.glob("voice_config.json.bak-*")))

    def test_narrator_legacy_spelling_and_non_damaged_vs_network_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {"Narrator": {"type": "custom", "voice": "Ryan",
                                "version_timeline": [{"from_index": "x", "version_id": "older"}]}}
            manager = self._setup_book(root, cfg, speakers=("Narrator",))
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                 self._client() as client:
                rev = client.get("/api/voices/NARRATOR/state_timeline").json()["data"]["timeline_revision"]
                snap = client.get("/api/voice_config/snapshot").json()
                cleared = client.delete("/api/voices/NARRATOR/version_timeline", params={
                    "book_token": snap["book_token"], "expected_timeline_revision": rev,
                })
                self.assertEqual(200, cleared.status_code, cleared.text)
                self.assertNotIn("version_timeline", json.loads((root / "voice_config.json").read_text())["Narrator"])
                self.assertEqual(1, len(list(root.glob("voice_config.json.bak-*"))))

        # Non-damaged server error never blames connection and never shows Clear.
        ui_server = run_open_voice_states("ANNA", status=409, body={
            "detail": "Active chunks could not be verified. Restore the book state or reload Editor.",
            "message_key": "error.voice.timeline_chunks_unverified",
        })
        self.assertNotIn("Check that Alexandria is running", ui_server["html"])
        self.assertNotIn("clearVoiceStates(this)", ui_server["html"])
        self.assertIn("Active chunks could not be verified", ui_server["html"])

        # True connection error keeps connection message, no Clear, no leaked raw text.
        ui_net = run_open_voice_states("ANNA", network_error="<secret>")
        self.assertIn("Check that Alexandria is running", ui_net["html"])
        self.assertNotIn("clearVoiceStates(this)", ui_net["html"])
        self.assertNotIn("<secret>", ui_net["html"])

        # Retry replaces an earlier error banner with a newer error banner.
        ui_retry = run_open_voice_states("ANNA", status=409, body={
            "detail": "The saved timeline is malformed.",
            "message_key": "error.voice.timeline_malformed",
            "data": {"timeline_revision": "a" * 64, "can_clear": True},
        }, initial_html=ui_net["html"])
        self.assertIn("clearVoiceStates(this)", ui_retry["html"])

    def test_new_locale_keys_exist_in_all_supported_catalogs(self):
        new_keys = (
            "error.voice.candidates_damaged_save",
            "error.voice.timeline_backup_failed",
            "safety.voice.clear_states_damaged",
            "voice.candidate.damaged",
            "voice.card.builtin-other",
            "voice.states.load-damaged-clearable",
            "voice.states.load-damaged",
            "voice.states.load-refused",
            "voice.states.cleared-backup",
        )
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((I18N_DIR / f"ui.{locale}.json").read_text(encoding="utf-8"))
            for key in new_keys:
                self.assertIn(key, catalog, f"{locale} missing {key}")
                self.assertTrue(catalog[key].strip(), f"{locale} blank {key}")


if __name__ == "__main__":
    unittest.main()
