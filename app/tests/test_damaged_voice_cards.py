"""One damaged character never blocks the voices of the others, and the page says what is wrong.

An unknown voice type (#3947), a damaged voice timeline (#3949), the button that clears one (#3950)
and the time an error stays on the page (#3730). The tests run the real page code in Node and the
real routes on a synthetic book.
"""
import json
from pathlib import Path
import subprocess
import unittest

from hypothesis import example, given, strategies as st
from pydantic import ValidationError

from core import AppError, handle_app_error
from rudeus_voice_schemas import VoiceConfigItem
from rudeus_voice_timeline import _get_version_timeline_revision, _is_damaged_timeline
from tests import hypothesis_profile
from tests.frontend_source import build_frontend_js_dir
from tests.test_voice_design_text_range import state_book
from tests.test_voice_page_unedited_save import FinishedBookCase, PRESET
from tests.test_voices_page_cards_fixes import run_node_page, run_open_voice_states
from timeline_anchors import normalize_anchor_uid

CORE_JS = build_frontend_js_dir() / "app-core.js"
I18N = Path(__file__).resolve().parent.parent / "static" / "i18n"
OLDER = {"older": {"type": "custom", "voice": "Vivian"}}
SOFT = {"BOB": {"character-style": "Soft"}}
MALFORMED = "error.voice.timeline_malformed"

UNKNOWN_TYPES = ("bark", 5, True, 1.5, ["custom"], {"custom": 1}, "Custom", " ")

# Damage that no edit can read. The server refuses an edit of a character that has it.
DAMAGED = (
    {"version_timeline": [{"from_index": "x", "version_id": "older"}]},
    {"version_timeline": [{"from_index": -1, "version_id": "older"}]},
    {"version_timeline": [{"from_index": None, "version_id": "older"}]},
    {"version_timeline": [{"from_index": True, "version_id": "older"}]},
    {"version_timeline": [{"from_index": 0.5, "version_id": "older"}]},
    {"version_timeline": [{"from_index": 0, "version_id": 7}]},
    {"version_timeline": [{"from_index": 0, "version_id": []}]},
    {"version_timeline": [{"from_index": 0, "version_id": "older"}, "x"]},
    {"version_timeline": [[]]},
    {"version_timeline": "damaged"},
    {"version_timeline": 5},
    {"version_timeline": 0},
    {"version_timeline": ""},
    {"version_timeline": {"a": 1}},
    {"style_timeline": [{"from_index": "x", "character_style": "Dry"}]},
    {"style_timeline": [{"from_index": 0, "character_style": 7}]},
    {"style_timeline": "damaged"},
    {"style_timeline": False},
    {"style_timeline": "damaged", "version_timeline": [{"from_index": 0, "version_id": "older"}]},
    {"style_timeline": 5, "version_timeline": 5},
)
# The save route takes none of these in a request, but the other fields of the card can be edited.
UNSENDABLE = (
    {"version_timeline": [{"from_index": 0, "version_id": ""}]},
    {"version_timeline": [{"from_index": 0, "version_id": "v" * 81}]},
    {"version_timeline": [{"from_index": 0, "version_id": "older", "from_uid": ""}]},
    {"version_timeline": [{"from_index": 0, "version_id": "older", "from_uid": " u "}]},
    {"version_timeline": [{"from_index": 0, "version_id": "older", "from_uid": "u" * 129}]},
    {"style_timeline": [{"from_index": 0, "character_style": "Dry", "from_uid": ""}]},
)


class DamagedCardCase(FinishedBookCase):
    def setUp(self):
        super().setUp()
        self.app.add_exception_handler(AppError, handle_app_error)

    def open_cards(self, anna, **others):
        """ANNA with `anna`, a plain BOB and `others`. Every line has finished audio."""
        self.open_finished_book({"ANNA": anna, "BOB": {**PRESET, "versions": OLDER}, **others})
        return self.client.get("/api/voice_config/snapshot").json()

    def get_saved(self):
        return json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))

    def send_steps(self, *steps, snapshot=None):
        """The answers to the saves of one open page. As on the page, a refused save changes nothing."""
        snapshot = snapshot or self.client.get("/api/voice_config/snapshot").json()
        revision, answers = snapshot["revision"], []
        self.payloads = run_node_page(snapshot["voices"], [], list(steps))
        for payload in self.payloads:
            answer = self.client.post("/api/voice_config/save", json={
                "voices": payload, "revision": revision, "book_token": snapshot["book_token"]})
            if answer.status_code == 200:
                revision = answer.json()["revision"]
            answers.append(answer)
        return answers

    def assert_names(self, name, answer):
        body = answer.json()
        self.assertEqual((409, MALFORMED, {"character": name}),
                         (answer.status_code, body.get("message_key"), body.get("message_values")), answer.text)
        self.assertIn(f'"{name}"', body["detail"])


class UnknownVoiceTypeTests(DamagedCardCase):
    def test_the_other_characters_are_saved_and_the_card_stays_as_it_is(self):
        for kind in UNKNOWN_TYPES:
            for extra in ({}, {"seed": None}, {"members": 7, "seed": 7, "version_timeline": 5}, {"voice": 5, "ref_text": 5}):
                with self.subTest(kind=kind, extra=extra):
                    anna = {"type": kind, "voice": "Ryan", "custom_field": "kept", **extra}
                    self.open_cards(anna)
                    self.assertEqual([200], [answer.status_code for answer in self.send_steps(SOFT)])
                    saved = self.get_saved()
                    self.assertEqual((anna, "Soft"), (saved["ANNA"], saved["BOB"]["character_style"]))
                    self.assertEqual({"BOB"}, self.get_reset_speakers())

    def test_a_detail_of_the_card_is_saved_beside_its_unknown_type(self):
        for kind in ("bark", 5):
            with self.subTest(kind):
                anna = {"type": kind, "voice": "Ryan", "seed": 7}
                self.open_cards(anna)
                edited, undone = self.send_steps({"ANNA": {"voice-ready": [""], "voice-presentation": "Warm"}},
                                                 {"ANNA": {"voice-ready": [], "voice-presentation": ""}})
                self.assertEqual((200, 200), (edited.status_code, undone.status_code), edited.text + undone.text)
                self.assertEqual((True, "Warm"), tuple(self.payloads[0]["ANNA"][key] for key in ("ready", "voice_presentation")))
                saved = self.get_saved()["ANNA"]
                self.assertEqual(anna, {key: saved[key] for key in anna})
                self.assertEqual((False, ""), (saved["ready"], saved["voice_presentation"]))
                self.assertEqual(set(), self.get_reset_speakers())

    def test_a_voice_type_chosen_on_the_card_replaces_the_unknown_one(self):
        for kind in ("bark", 5):
            with self.subTest(kind):
                self.open_cards({"type": kind, "voice": "Ryan"})
                self.assertEqual([200], [answer.status_code for answer in self.send_steps(
                    {"ANNA": {"voice-type": "custom", "voice-select": "Serena"}})])
                self.assertEqual(("custom", "Serena"), tuple(self.get_saved()["ANNA"][key] for key in ("type", "voice")))
                self.assertEqual({"ANNA"}, self.get_reset_speakers())

    def test_a_state_with_an_unknown_type_keeps_its_voice(self):
        for kind in ("bark", 5):
            # The page leaves the main card with the last base out of a save, unless a state is edited.
            for base in ({}, {"type": kind}, {"type": kind, **UNSENDABLE[0]}):
                with self.subTest(kind=kind, base=base):
                    self.speaker = "ARTHUR"
                    targets, saved = state_book(self.root)
                    first, second = (target["version_id"] for target in targets)
                    saved["NARRATOR"] = PRESET
                    saved["ARTHUR"].update(base)
                    saved["ARTHUR"]["versions"][first].update(type=kind, seed=7, voice="Ryan")
                    (self.root / "voice_config.json").write_text(json.dumps(saved), encoding="utf-8")
                    narrator, seed = self.send_steps({"NARRATOR": {"character-style": "Soft"}}, {first: {"voice-seed": "8"}})
                    self.assertEqual((200, 200), (narrator.status_code, seed.status_code), narrator.text + seed.text)
                    before, after = saved["ARTHUR"], self.get_saved()["ARTHUR"]
                    self.assertEqual(before.get("type"), after.get("type"))
                    state = {**before["versions"][first], "seed": "8"}
                    self.assertEqual(state, {key: after["versions"][first][key] for key in state})
                    self.assertEqual(before["versions"][second], {key: after["versions"][second][key] for key in before["versions"][second]})
                    self.assertEqual("Soft", self.get_saved()["NARRATOR"]["character_style"])


class DamagedTimelineTests(DamagedCardCase):
    def test_the_other_characters_are_saved_and_the_timeline_stays_as_it_is(self):
        for damage in (*DAMAGED, *UNSENDABLE):
            with self.subTest(damage):
                anna = {**PRESET, "versions": OLDER, **damage}
                self.open_cards(anna)
                self.assertEqual([200], [answer.status_code for answer in self.send_steps(SOFT)])
                saved = self.get_saved()
                self.assertEqual((anna, "Soft"), (saved["ANNA"], saved["BOB"]["character_style"]))
                self.assertEqual({"BOB"}, self.get_reset_speakers())

    def test_an_edit_of_the_damaged_character_is_refused_by_name_until_it_is_undone(self):
        for damage in DAMAGED:
            with self.subTest(damage):
                self.open_cards({**PRESET, "versions": OLDER, **damage})
                before = (self.root / "voice_config.json").read_bytes()
                snapshot = self.client.get("/api/voice_config/snapshot").json()
                refused, = self.send_steps({**SOFT, "ANNA": {"voice-select": "Serena"}}, snapshot=snapshot)
                self.assert_names("ANNA", refused)
                self.assertEqual(before, (self.root / "voice_config.json").read_bytes())
                self.assertEqual(set(), self.get_reset_speakers())
                refused, saved = self.send_steps({**SOFT, "ANNA": {"voice-select": "Serena", "voice-ready": [""]}},
                                                 {"ANNA": {"voice-select": "Ryan", "voice-ready": []}}, snapshot=snapshot)
                self.assert_names("ANNA", refused)
                self.assertEqual(200, saved.status_code, saved.text)
                self.assertEqual("Soft", self.get_saved()["BOB"]["character_style"])

    def test_an_edit_beside_a_timeline_that_is_only_left_out_is_saved_and_undone(self):
        for damage in UNSENDABLE:
            with self.subTest(damage):
                self.open_cards({**PRESET, "versions": OLDER, **damage})
                edited, undone = self.send_steps({"ANNA": {"voice-ready": [""]}}, {"ANNA": {"voice-ready": []}})
                self.assertEqual((200, 200), (edited.status_code, undone.status_code), edited.text + undone.text)
                self.assertTrue(self.payloads[0]["ANNA"]["ready"])
                saved = self.get_saved()["ANNA"]
                self.assertEqual((False, damage), (saved["ready"], {key: saved[key] for key in damage}))

    def test_a_state_of_the_damaged_character_is_refused_by_name(self):
        for damage in ({"version_timeline": "damaged"}, {"style_timeline": [{"from_index": "x", "character_style": "Dry"}]}):
            with self.subTest(damage):
                self.speaker = "ARTHUR"
                targets, saved = state_book(self.root)
                saved["NARRATOR"] = PRESET
                saved["ARTHUR"].update(damage)
                (self.root / "voice_config.json").write_text(json.dumps(saved), encoding="utf-8")
                state = targets[0]["version_id"]
                narrator, refused = self.send_steps({"NARRATOR": {"character-style": "Soft"}}, {state: {"ref-text": "New words."}})
                self.assertEqual(200, narrator.status_code, narrator.text)
                self.assert_names("ARTHUR", refused)
                self.assertEqual(saved["ARTHUR"], self.get_saved()["ARTHUR"])

    def test_a_request_that_repeats_the_damaged_card_changes_nothing_on_it(self):
        anna = {**PRESET, "versions": OLDER, "version_timeline": "damaged"}
        snapshot = self.open_cards(anna)
        guards = {"revision": snapshot["revision"], "book_token": snapshot["book_token"]}
        for ready, status in ((True, 409), (False, 200)):
            answer = self.client.post("/api/voice_config/save", json={
                "voices": {"ANNA": {**PRESET, "ready": ready}, "BOB": {"character_style": "Soft"}}, **guards})
            self.assertEqual(status, answer.status_code, answer.text)
        saved = self.get_saved()
        self.assertEqual((anna, "Soft"), (saved["ANNA"], saved["BOB"]["character_style"]))

    def test_the_other_voice_buttons_of_the_page_work_beside_the_damage(self):
        for damage in DAMAGED:
            anna = {**PRESET, "versions": OLDER, **damage}
            for path, body, changed in (("approval", {"voice_status": "approved"}, "voice_status"),
                                        ("versions/older/select", {}, "voice")):
                with self.subTest(damage=damage, path=path):
                    self.open_cards(anna)
                    answer = self.client.post(f"/api/voices/BOB/{path}", json=body)
                    self.assertEqual(200, answer.status_code, answer.text)
                    saved = self.get_saved()
                    self.assertEqual(anna, saved["ANNA"])
                    self.assertNotEqual(PRESET.get(changed), saved["BOB"].get(changed))
                    self.assertLessEqual(self.get_reset_speakers(), {"BOB"})

    def test_the_voice_changes_of_the_others_wait_for_the_damaged_character_by_name(self):
        for damage in DAMAGED:
            with self.subTest(damage):
                anna = {**PRESET, "versions": OLDER, **damage}
                token = self.open_cards(anna)["book_token"]
                before = self.get_saved()
                for path, body in (("style_timeline", {"from_index": 1, "character_style": "Dry"}),
                                   ("version_timeline", {"points": [{"from_index": 0, "version_id": "older"}]})):
                    self.assert_names("ANNA", self.client.post(f"/api/voices/BOB/{path}", json={**body, "book_token": token}))
                panel = self.client.get("/api/voices/BOB/state_timeline")
                self.assert_names("ANNA", panel)
                page = run_open_voice_states("BOB", status=panel.status_code, body=panel.json())
                self.assertIn("The saved voice changes of &quot;ANNA&quot; are damaged.", page["html"])
                self.assertNotIn("clearVoiceStates(this)", page["html"])
                self.assertEqual((before, set()), (self.get_saved(), self.get_reset_speakers()))

    def test_a_timeline_edit_of_the_damaged_character_is_refused_by_name(self):
        for damage in DAMAGED:
            for path, body in (("style_timeline", {"from_index": 1, "character_style": "Dry"}),
                               ("version_timeline", {"points": []})):
                with self.subTest(damage=damage, path=path):
                    anna = {**PRESET, "versions": OLDER, **damage}
                    token = self.open_cards(anna)["book_token"]
                    self.assert_names("ANNA", self.client.post(f"/api/voices/ANNA/{path}", json={**body, "book_token": token}))
                    self.assertEqual(anna, self.get_saved()["ANNA"])

    def test_a_voice_button_of_the_damaged_character_works_or_names_it(self):
        for path, body, refused in (("approval", {"voice_status": "approved"}, 7), ("versions/older/select", {}, 10)):
            for damage in DAMAGED:
                with self.subTest(damage=damage, path=path):
                    anna = {**PRESET, "versions": OLDER, **damage}
                    self.open_cards(anna)
                    answer = self.client.post(f"/api/voices/ANNA/{path}", json=body)
                    saved = self.get_saved()["ANNA"]
                    if answer.status_code == 200:
                        self.assertEqual(damage, {key: saved[key] for key in damage})
                        self.assertNotEqual(anna, saved)
                    else:
                        refused -= 1
                        self.assert_names("ANNA", answer)
                        self.assertEqual((anna, set()), (saved, self.get_reset_speakers()))
            self.assertEqual(0, refused, path)

    def test_a_refusal_for_another_reason_does_not_blame_the_damage(self):
        self.open_cards({**PRESET, "version_timeline": ""}, CARL={**PRESET, "alias_of": "DORA"}, DORA={**PRESET, "alias_of": "CARL"})
        answer = self.client.post("/api/voices/ANNA/approval", json={"voice_status": "approved"})
        self.assertEqual((400, "error.voice.alias_resolution"), (answer.status_code, answer.json()["message_key"]), answer.text)

    def test_a_character_without_a_voice_is_not_damaged(self):
        for damage, path, body in (({"version_timeline": "damaged"}, "approval", {"voice_status": "approved"}),
                                   ({}, "style_timeline", {"from_index": 1, "character_style": "Dry"})):
            with self.subTest(path):
                token = self.open_cards({**PRESET, **damage}, CARL=None)["book_token"]
                answer = self.client.post(f"/api/voices/BOB/{path}", json={**body, "book_token": token} if not damage else body)
                self.assertEqual(200, answer.status_code, answer.text)
                self.assertEqual(({**PRESET, **damage}, None), tuple(self.get_saved()[name] for name in ("ANNA", "CARL")))

    def test_lines_that_start_or_stop_using_the_damaged_voice_are_reset(self):
        for damage in ({"version_timeline": "damaged"}, {"version_timeline": [{"from_index": "x", "version_id": "older"}]}):
            for before, after in ((None, "ANNA"), ("ANNA", None)):
                with self.subTest(damage=damage, after=after):
                    # The two voices sound alike, so only the alias tells the lines apart.
                    snapshot = self.open_cards({**PRESET, **damage}, CARL={**PRESET, "alias_of": before})
                    answer = self.client.post("/api/voice_config/save", json={
                        "voices": {"CARL": {"alias_of": after}}, "revision": snapshot["revision"], "book_token": snapshot["book_token"]})
                    self.assertEqual(200, answer.status_code, answer.text)
                    self.assertEqual({"CARL"}, self.get_reset_speakers())


class ClearDamagedChangesTests(DamagedCardCase):
    def clear(self, revision, token):
        return self.client.delete("/api/voices/ANNA/version_timeline", params={
            "book_token": token, "expected_timeline_revision": revision})

    def test_every_damage_can_be_cleared_with_a_backup(self):
        healthy_style = [{"from_index": 0, "character_style": "Dry"}]
        for damage in (*DAMAGED, UNSENDABLE[0], {"version_timeline": "damaged", "style_timeline": healthy_style}):
            with self.subTest(damage):
                for backup in self.root.glob("voice_config.json.bak-*"):
                    backup.unlink()
                token = self.open_cards({**PRESET, "versions": OLDER, **damage}, CARL={**PRESET, "alias_of": "ANNA"})["book_token"]
                before = (self.root / "voice_config.json").read_bytes()
                panel = self.client.get("/api/voices/ANNA/state_timeline")
                self.assertTrue(panel.json()["data"]["can_clear"], panel.text)
                page = run_open_voice_states("ANNA", status=panel.status_code, body=panel.json())
                self.assertIn("clearVoiceStates(this)", page["html"])
                self.assertEqual(409, self.clear("0" * 64, token).status_code)
                self.assertEqual(before, (self.root / "voice_config.json").read_bytes())
                cleared = self.clear(panel.json()["data"]["timeline_revision"], token)
                self.assertEqual(200, cleared.status_code, cleared.text)
                self.assertEqual(before, (self.root / cleared.json()["backup"]).read_bytes())
                kept = {"style_timeline": healthy_style} if damage.get("style_timeline") == healthy_style else {}
                self.assertEqual({**PRESET, "versions": OLDER, **kept}, self.get_saved()["ANNA"])
                self.assertEqual({"ANNA", "CARL"}, self.get_reset_speakers())
                self.assertEqual(200, self.client.get("/api/voices/ANNA/state_timeline").status_code)
                self.assertEqual([200], [answer.status_code for answer in self.send_steps({"ANNA": {"voice-ready": [""]}})])
                self.assertIs(True, self.get_saved()["ANNA"]["ready"])

    def test_a_card_of_another_spelling_is_cleared_only_if_it_is_healthy(self):
        for timeline, status in (([{"from_index": 0, "version_id": "older"}], 200), ("damaged", 409)):
            with self.subTest(timeline):
                self.open_cards({**PRESET, "versions": OLDER, "version_timeline": timeline})
                saved = self.get_saved()
                saved = {"Anna": saved.pop("ANNA"), **saved}
                (self.root / "voice_config.json").write_text(json.dumps(saved), encoding="utf-8")
                token = self.client.get("/api/voice_config/snapshot").json()["book_token"]
                panel = self.client.get("/api/voices/ANNA/state_timeline")
                self.assertEqual(status, panel.status_code, panel.text)
                answer = self.clear(_get_version_timeline_revision(saved["Anna"]), token)
                self.assertEqual(status, answer.status_code, answer.text)
                self.assertEqual([], list(self.root.glob("voice_config.json.bak-*")))
                self.assertEqual(saved["Anna"], self.get_saved()["Anna"])
                if status == 200:
                    self.assertEqual({**PRESET, "versions": OLDER}, self.get_saved()["ANNA"])
                else:
                    self.assert_names("Anna", answer)
                    page = run_open_voice_states("ANNA", status=409, body=panel.json())
                    self.assertNotIn("clearVoiceStates(this)", page["html"])
                    self.assertIn("Restore voice_config.json from a backup", page["html"])

    def test_a_clear_that_repairs_nothing_makes_no_backup(self):
        styles = {"style_timeline": [{"from_index": 0, "character_style": "Dry"}]}
        token = self.open_cards({**PRESET, "versions": OLDER, "version_timeline": [{"from_index": 0, "version_id": "older"}], **styles})["book_token"]
        for _ in range(2):  # the second one has nothing left to clear
            revision = self.client.get("/api/voices/ANNA/state_timeline").json()["timeline_revision"]
            answer = self.clear(revision, token)
            self.assertEqual({"status": "cleared", "speaker": "ANNA"}, answer.json(), answer.text)
            self.assertEqual({**PRESET, "versions": OLDER, **styles}, self.get_saved()["ANNA"])
            (self.root / "voice_config.json").write_text(json.dumps(self.get_saved()), encoding="utf-8")
            before = (self.root / "voice_config.json").read_bytes()
        self.assertEqual(200, self.clear(revision, token).status_code)
        self.assertEqual(before, (self.root / "voice_config.json").read_bytes())
        self.assertEqual([], list(self.root.glob("voice_config.json.bak-*")))

    def test_an_edit_of_the_damaged_styles_makes_the_clear_stale(self):
        token = self.open_cards({**PRESET, "style_timeline": "damaged"})["book_token"]
        revision = self.client.get("/api/voices/ANNA/state_timeline").json()["data"]["timeline_revision"]
        saved = self.get_saved()
        saved["ANNA"]["style_timeline"] = "damaged again"
        (self.root / "voice_config.json").write_text(json.dumps(saved), encoding="utf-8")
        self.assertEqual(409, self.clear(revision, token).status_code)
        self.assertEqual(saved, self.get_saved())

    def test_a_clear_beside_another_damaged_character_leaves_that_one_alone(self):
        for damage in ({"version_timeline": "damaged"}, {"version_timeline": [{"from_index": "x", "version_id": "older"}]}):
            with self.subTest(damage):
                carl = {**PRESET, "versions": OLDER, **damage}
                token = self.open_cards({**PRESET, "version_timeline": 5}, CARL=carl)["book_token"]
                revision = self.client.get("/api/voices/ANNA/state_timeline").json()["data"]["timeline_revision"]
                self.assertEqual(200, self.clear(revision, token).status_code)
                self.assertEqual((PRESET, carl), tuple(self.get_saved()[name] for name in ("ANNA", "CARL")))
                self.assertEqual({"ANNA"}, self.get_reset_speakers())


PAGE = r"""
const assert = require('assert'), fs = require('fs'), path = require('path'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
function load(first, last) {
    const start = source.indexOf(first), end = source.indexOf(last, start);
    assert(start >= 0 && end > start, first);
    vm.runInContext(source.slice(start, end), context);
}
const context = {console: {error() {}}, input};
context.window = context;
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'app-i18n.js'), 'utf8'), context);
const print = value => console.log(JSON.stringify(value));
"""


def run_page(code, payload=None):
    result = subprocess.run(["node", "-e", PAGE + code, str(CORE_JS)], input=json.dumps(payload),
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
    if result.returncode:
        raise AssertionError(result.stderr or result.stdout)
    return json.loads(result.stdout)


CARDS = r"""
Object.assign(context, {document: {getElementById: () => null, querySelectorAll: () => []}, renderStyleTimeline: () => '',
    AVAILABLE_VOICES: ['Ryan'], _voicesNames: ['ANNA'], _voicesByName: {}, localStorage: {getItem: () => null}});
load('// Voice roster dropdowns:', '// End voice roster dropdowns.');
load('function escapeHtml(', '// Parse a numeric input');
load('function getVoiceCandidateMarkup(', '// One look for every Voices-tab preview button');
load('function getTraitBadgeHtml(', '// Suggest members');
load('function suggestEnsembleMembers(', 'window.toggleVoiceType =');
load('function collectVoiceConfig()', 'function onVoiceReadyChange(');
"""


class CardTests(unittest.TestCase):
    def test_the_card_names_an_unknown_type(self):
        shown = ["bark", 5, True, ["custom"], {"custom": 1}, "customs", '"><img src=x onerror=alert(1)>', "custom", "builtin_lora",
                 "clone", "lora", "design", "ensemble", None, "", "absent"]
        cards = run_page(CARDS + "print(input.map(config => context.createVoiceCard({name: 'ANNA', config}, 0)));",
                         [{} if kind == "absent" else {"type": kind} for kind in shown])
        for kind, html in zip(shown, cards, strict=True):
            with self.subTest(kind):
                unknown = kind in shown[:7]
                self.assertEqual((1, not unknown), (html.count("voice-type-unknown"), 'voice-type-unknown" role="status" hidden>' in html))
                self.assertEqual(0 if unknown else 1, len([row for row in html.split("<input") if "voice-type" in row and " checked " in row.split(">")[0]]))
                self.assertNotIn("<img", html)
        self.assertIn('Unknown voice type &quot;bark&quot;.', cards[0])
        self.assertIn('Unknown voice type &quot;5&quot;.', cards[1])
        self.assertIn('Unknown voice type &quot;{&quot;custom&quot;:1}&quot;.', cards[4])

    def test_choosing_a_type_hides_the_warning(self):
        warning = run_page(CARDS + r"""
const run = warning => {
    const card = {querySelector: name => name === '.voice-type-unknown' ? warning : {style: {}}};
    context.showVoiceTypeOptions({value: 'custom', closest: () => card});
};
const warning = {hidden: false};
run(warning);
run(null);
print(warning);""")
        self.assertEqual({"hidden": True}, warning)

    def test_every_damaged_timeline_has_the_voice_changes_button(self):
        point = {"from_index": 0, "version_id": "older"}
        states = {"traits": {"states": [{}, {}, {}]}}
        cases = [({"config": damage}, max(1, len(damage["version_timeline"]) if isinstance(damage.get("version_timeline"), list) else 1))
                 for damage in DAMAGED]
        cases += [({"config": {"version_timeline": "damaged"}, **states}, 2),
                  ({"config": {"version_timeline": [point, point], "style_timeline": 5}}, 2),
                  ({"config": {"version_timeline": None, "style_timeline": None}}, 0),
                  ({"config": {"version_timeline": [], "style_timeline": [{"from_index": 0, "character_style": "Dry"}]}}, 0),
                  ({"config": {"version_timeline": "damaged"}, "version_id": "older"}, 0)]
        cards = run_page(CARDS + "print(input.map(voice => context.createVoiceCard({name: 'ANNA', ...voice}, 0)));",
                         [voice for voice, _ in cases])
        for (voice, count), html in zip(cases, cards, strict=True):
            with self.subTest(voice):
                self.assertEqual(int(count > 0), html.count('onclick="openVoiceStates(this)"'))
                self.assertEqual(count > 0, f"Voice changes ({count} change" in html)

    def test_every_locale_has_the_new_texts(self):
        for key, value in (("voice.card.type.unknown", "{type}"), (MALFORMED, "{character}"), ("safety.voice.collect_recovery", "")):
            for locale in ("en", "es-419", "ja", "zh-CN"):
                with self.subTest(key=key, locale=locale):
                    self.assertIn(value, json.loads((I18N / f"ui.{locale}.json").read_text(encoding="utf-8")).get(key, "no such key"))


SAVES = r"""
const elements = {'voice-save-status': {innerHTML: '', textContent: ''}}, store = new Map(), timers = [], posts = [], toasts = [], events = {};
let cardsFail = false, confirmed = true;
Object.assign(context, {
    _voiceSaveSnapshot: {revision: 'a'.repeat(64), book_token: 'b'.repeat(64)}, renderReadyCount() {},
    document: {getElementById: id => elements[id] ?? null, querySelectorAll: () => [{}]},
    localStorage: {get length() { return store.size; }, key: index => [...store.keys()][index] ?? null,
        getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value), removeItem: key => store.delete(key)},
    addEventListener: (name, run) => { events[name] = run; }, reportBrowserFailure() {}, syncVoiceSaveSeedRepair() {},
    setTimeout: run => timers.push(run), clearTimeout: id => { if (id) { timers[id - 1] = null; } },
    showToast: (...toast) => toasts.push(toast), showConfirm: async () => confirmed, loadVoices: async () => context.flushVoiceSaves(),
    API: {post: async (url, body) => { posts.push(body); return {revision: 'c'.repeat(64), book_token: body.book_token}; }}});
load('function escapeHtml(', '// Parse a numeric input');
load('function showActionError(', 'function getBracketRoleLabels(');
load('function describeApiError(', 'function setFieldFeedback(');
load('function createSerializedSaveQueue(', '// --- API Helpers ---');
load('function getVoiceCardMetadata(', 'function createVoiceCard(');
load('function collectVoiceConfig()', 'function onVoiceReadyChange(');
load('let _voiceStatusClearTimer =', '// Auto-save on any change inside the voices list');
context.collectVoiceConfig = () => { if (cardsFail) { throw new TypeError('<card> is damaged'); } return {BOB: {character_style: 'Soft'}}; };
const status = elements['voice-save-status'];
"""


class SaveStatusTests(unittest.TestCase):
    def test_cards_that_cannot_be_read_are_reported_and_never_called_saved(self):
        shown = run_page(SAVES + r"""
(async () => {
    const leave = () => { const event = {preventDefault() { this.stopped = true; }}; events.beforeunload(event); return event.stopped === true; };
    const seen = {quiet: leave()};
    context.saveVoicesDebounced();  // one good edit waits for its save
    cardsFail = true;
    context.saveVoicesDebounced();
    seen.failed = status.innerHTML;
    seen.leave = leave();
    await assert.rejects(context.flushVoiceSaves(), /is damaged/);
    seen.after = [posts.length, status.innerHTML === seen.failed, leave()];
    cardsFail = false;
    context.saveVoicesDebounced();
    await context.flushVoiceSaves();
    seen.saved = [posts.length, status.innerHTML, leave()];
    print(seen);
})().catch(error => { console.error(error); process.exit(1); });""")
        self.assertFalse(shown["quiet"])
        for text in ("Voice save failed", "Your latest edits are not saved, and no draft holds them.", "&lt;card&gt; is damaged",
                     "discardVoiceEditsAndReload()"):
            self.assertIn(text, shown["failed"])
        self.assertTrue(shown["leave"])
        self.assertEqual([1, True, True], shown["after"])  # the good edit is saved, the message stays
        self.assertEqual([2, False], [shown["saved"][0], shown["saved"][2]])
        self.assertIn("saved", shown["saved"][1])
        self.assertNotIn("failed", shown["saved"][1])

    def test_a_status_that_is_about_to_clear_does_not_take_the_failure_with_it(self):
        shown = run_page(SAVES + r"""
(async () => {
    context.saveVoicesDebounced();
    await context.flushVoiceSaves();
    cardsFail = true;
    context.saveVoicesDebounced();
    for (const run of timers) { run?.(); }
    print(status.innerHTML);
})().catch(error => { console.error(error); process.exit(1); });""")
        self.assertIn("Voice save failed", shown)

    def test_discarding_the_edits_ends_the_failure(self):
        shown = run_page(SAVES + r"""
(async () => {
    cardsFail = true;
    context.saveVoicesDebounced();
    await context.discardVoiceEditsAndReload();
    await context.flushVoiceSaves();
    print([toasts, posts]);
})().catch(error => { console.error(error); process.exit(1); });""")
        self.assertEqual([[], []], shown)

    def test_a_refused_save_still_says_that_the_draft_is_kept(self):
        shown = run_page(SAVES + r"""
(async () => {
    context.API.post = async () => { throw Object.assign(new Error('refused'), {status: 409}); };
    context.saveVoicesDebounced();
    await assert.rejects(context.flushVoiceSaves(), /refused/);
    print([status.innerHTML, store.size]);
})().catch(error => { console.error(error); process.exit(1); });""")
        self.assertIn("Your edits are retained in this browser.", shown[0])
        self.assertIn("refused", shown[0])
        self.assertEqual(1, shown[1])

    def test_an_old_draft_is_recovered_without_its_damaged_timelines(self):
        point = {"from_index": 0, "version_id": "older"}
        voices = {"ANNA": {"ready": True, "version_timeline": [{"from_index": "x"}], "style_timeline": [{"from_index": 1}]},
                  "BOB": {"character_style": "Soft", "version_timeline": [point], "style_timeline": None}, "CARL": None}
        code = SAVES + r"""
(async () => {
    const key = 'alexandria.voice-draft.v1.old';
    const record = {version: 1, key, book_token: 'b'.repeat(64), revision: 'a'.repeat(64), voices: input};
    const recover = async () => {
        store.set(key, JSON.stringify(record));
        vm.runInContext('_voiceRecoveryDrafts = [JSON.parse(localStorage.getItem("' + key + '"))]', context);
        await context.recoverVoiceDraft(0);
        return [posts.length, store.size, toasts.length];
    };
    cardsFail = true;
    context.saveVoicesDebounced();
    const blocked = await recover();
    await context.discardVoiceEditsAndReload();
    print([blocked, await recover(), posts[0].voices]);
})().catch(error => { console.error(error); process.exit(1); });"""
        blocked, recovered, sent = run_page(code, voices)
        self.assertEqual([0, 1, 1], blocked)  # the edits on the page come first
        self.assertEqual([1, 0, 1], recovered)
        self.assertEqual({**voices, "ANNA": {"ready": True, "style_timeline": [{"from_index": 1}]}}, sent)


TOASTS = r"""
const shown = new Map(), options = [], box = {scrollTop: 0, scrollHeight: 500, insertAdjacentHTML(place, html) {
    const el = {html, listeners: {}, addEventListener(name, run) { this.listeners[name] = run; }, remove() { shown.delete(this.id); }};
    el.id = /id="([^"]+)"/.exec(html)[1];
    shown.set(el.id, el);
}};
context.document = {getElementById: id => id === 'toast-container' ? box : shown.get(id)};
context.bootstrap = {Toast: class { constructor(el, given) { options.push(given); } show() {} }};
load('function escapeHtml(', '// Parse a numeric input');
load('let toastSequence =', 'function getBracketRoleLabels(');
load('function describeApiError(', 'function setFieldFeedback(');
"""


class ErrorToastTests(unittest.TestCase):
    def test_errors_and_failed_actions_stay_until_they_are_closed(self):
        lasting = run_page(TOASTS + r"""
context.showToast('steps', 'error');
context.showToast('long steps', 'error', 20000);
context.showActionError('Save failed', new Error('no answer'), 'Try again.');
context.showActionError('Reload failed', new Error('no answer'), 'Try again.', 'warning');
context.showToast('note');
context.showToast('done', 'success');
context.showToast('look', 'warning', 12000);
context.showActionError('Load failed', Object.assign(new Error('old'), {voiceLoadObsolete: true}), 'Try again.');
print(options.map(given => given.autohide === false));""")
        self.assertEqual([True] * 4 + [False] * 4, lasting)

    def test_the_steps_to_settle_two_voices_stay(self):
        text = "Two voices are saved for one person. 1. Open Voices. 2. Choose one voice. 3. Save."
        html, given = run_page(TOASTS + r"""
context.showActionError('Audio did not start', Object.assign(new Error(input), {status: 409}), 'Then start again.', 'error');
print([[...shown.values()][0].html, options[0]]);""", text)
        self.assertFalse(given["autohide"])
        self.assertIn(text, html)
        self.assertIn('data-bs-dismiss="toast"', html)

    def test_the_same_error_is_on_the_page_once(self):
        first, second, closed, notes, scrolled = run_page(TOASTS + r"""
const count = text => [...shown.values()].filter(el => el.html.includes('>' + text + '<')).length;
context.showToast('busy', 'error');
context.showToast('other', 'error');
const last = context.showToast('busy', 'error');
const first = [count('busy'), count('other'), shown.has(last.id)];
last.listeners['hidden.bs.toast']();
const closed = count('busy');
context.showToast('busy', 'error');
const second = count('busy');
context.showToast('note'); context.showToast('note');
print([first, second, closed, count('note'), box.scrollTop]);""")
        self.assertEqual(([1, 1, True], 1, 0, 2, 500), (first, second, closed, notes, scrolled))

    def test_a_pile_of_errors_stays_inside_the_window(self):
        page = (I18N.parent / "index.html").read_text(encoding="utf-8")
        tag = next(line for line in page.splitlines() if 'id="toast-container"' in line)
        self.assertIn("mh-100 overflow-auto", tag)


INDEXES = st.one_of(st.integers(-3, 9), st.floats(-2, 9, allow_nan=False), st.booleans(), st.none(),
                    st.text(alphabet="0123456789+-_ .exA٣", max_size=5), st.just([]))
POINTS = st.one_of(st.none(), st.integers(0, 2), st.just("x"), st.just([]), st.fixed_dictionaries({}, optional={
    "from_index": INDEXES,
    "version_id": st.one_of(st.none(), st.integers(0, 2), st.sampled_from(["", "older", "v" * 80, "v" * 81, "😀" * 80, "😀" * 81])),
    "character_style": st.one_of(st.none(), st.integers(0, 2), st.sampled_from(["", "Dry"])),
    "from_uid": st.one_of(st.none(), st.integers(0, 2), st.sampled_from(["", "u", " u", "u\n", "u" * 128, "u" * 129])),
}))
TIMELINES = st.one_of(st.none(), st.booleans(), st.integers(0, 2), st.just(""), st.just("damaged"), st.just({}), st.lists(POINTS, max_size=3))


def is_sendable(key, points):
    """Whether the save route takes `points` in a request."""
    try:
        VoiceConfigItem(**{key: points})
        for point in points or []:
            normalize_anchor_uid((point or {}).get("from_uid"))
    except (ValidationError, ValueError):
        return False
    return True


class TimelineRulePropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(configured)
        self.assertEqual({hypothesis_profile.ACTIVE_SETTINGS}, set(configured.values()))

    @given(timelines=st.lists(TIMELINES, min_size=1, max_size=12))
    @example(timelines=[[{"from_index": "x", "version_id": "older"}], "damaged", 5, {}, 0, "", False, None, []])
    @example(timelines=[[{"from_index": value}] for value in
                        ("3", " 3 ", "+3", "1_0", "1__0", "_1", "-0", "-0_0", "-1", "- 0", "٣", "3.0", "", 3.0, 2.5, -1, True, None, 0)] + [[{}]])
    @example(timelines=[[{"from_uid": value}] for value in ("", "u", " u", "u\n", "u" * 128, "u" * 129, 3, None)])
    @example(timelines=[[{"version_id": value}] for value in ("", "v" * 80, "v" * 81, "😀" * 80, "😀" * 81, 3, None)])
    @example(timelines=[[{"character_style": value}] for value in ("", "v" * 81, 3, None)] + [["x"], [7], [True], [[]], [None]])
    def test_the_page_and_the_server_agree_on_every_timeline(self, timelines):
        """The page leaves out what the route refuses, and it knows when the server refuses an edit."""
        keys = ("style_timeline", "version_timeline")
        rows = run_page("load('function getVoiceCardMetadata(', 'function createVoiceCard(');\n"
                        "load('function collectVoiceConfig()', 'function onVoiceReadyChange(');\n"
                        "print(input.map(([key, value]) => [context.hasDamagedVoiceTimeline({[key]: value}, key),"
                        " context.isVoiceTimelineSendable({[key]: value}, key)]));", [[key, value] for key in keys for value in timelines])
        for (key, value), (damaged, sendable) in zip(((key, value) for key in keys for value in timelines), rows, strict=True):
            self.assertEqual(_is_damaged_timeline({key: value}, key), damaged, (key, value))
            if value is None or isinstance(value, list):
                self.assertEqual(is_sendable(key, value), sendable, (key, value))
            else:
                self.assertFalse(sendable)


if __name__ == "__main__":
    unittest.main()
