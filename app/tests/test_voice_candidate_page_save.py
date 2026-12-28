"""One voice stays one saved candidate when the Voices page saves between designs (#3658).

The page saves every card before it asks for a design. A card that was edited is
rewritten: a number seed becomes text, an empty box "", and a character state loses
the fields left over from an earlier type of voice. A card that nobody edited stays
as it is (#3674). These tests run the real page code, the real routes and the real
persona program. All names and lines are synthetic.
"""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from book_state_transaction import get_book_snapshot, get_book_snapshot_token
from casting_catalog import get_persona_clone_entry
from project import ProjectManager
from routers import voices
from tests.test_voice_design_text_range import FakeEngine, run_main, state_book
from voice_candidates import get_candidate_events

TESTS = Path(__file__).resolve().parent
LINES = ["Bring the second lantern before the wind rises.", "The tide is late again tonight.",
         "Leave the gate open for the carter."]
MODELS = [{"id": "warm_tenor", "name": "Warm tenor"}, {"id": "dark_alto", "name": "Dark alto"},  # trained rows have no path
          {"id": "builtin_alto", "name": "Alto", "gender": "female", "builtin": True, "downloaded": True,
           "adapter_path": "builtin_lora/builtin_alto"}]
SUGGESTED = {"type": "builtin_lora", "adapter_id": "builtin_alto", "adapter_path": "builtin_lora/builtin_alto",
             "description": "Warm alto.", "age_group": "adult", "gender": "female", "source": "auto_suggest"}
DESIGNED = get_persona_clone_entry("designed_voices/persona/a/preview.wav", LINES[0], "Bright, quick voice.", "ALICE")


class VoicesPageCase(unittest.TestCase):
    """A book in a temporary folder and the buttons of the Voices page."""
    speaker, version = "ALICE", None
    rewrites = True  # the page sends its own form of every card

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = FakeEngine(folder.name)
        self.open_book({})
        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES
        for name, value in (("SCRIPT_PATH", str(self.root / "annotated_script.json")),
                            ("VOICE_CONFIG_PATH", str(self.root / "voice_config.json")),
                            ("project_manager", ProjectManager(folder.name))):
            patcher = patch_family(VOICE_ROUTE_MODULES, name, value)
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        self.app = FastAPI()
        self.app.include_router(voices.router)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def open_book(self, voice_config, speakers=()):
        script = [{"speaker": name, "text": line} for name in (self.speaker, *speakers) for line in LINES]
        (self.root / "annotated_script.json").write_text(json.dumps(script))
        (self.root / "voice_config.json").write_text(json.dumps(voice_config))

    def get_card(self, speaker=None):
        entry = json.loads((self.root / "voice_config.json").read_text())[speaker or self.speaker]
        return entry["versions"][self.version] if self.version else entry

    def save_page(self, *steps):
        """The saves of one open page. Each step is what is typed before that save, and no step is
        one save like the design button's. `rewrites`: every type was switched and set back first."""
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        from tests.frontend_source import build_frontend_js_dir
        page = subprocess.run(["node", str(TESTS / "voice_card_page_save_fixture.js"),
                               str(build_frontend_js_dir() / "app-core.js")],
                              input=json.dumps({"voices": snapshot["voices"], "models": MODELS, "steps": steps or [{}],
                                                "switched": self.rewrites}),
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(0, page.returncode, page.stderr)
        revision = snapshot["revision"]
        for payload in json.loads(page.stdout):
            revision = self.request("post", "/api/voice_config/save", json={
                "voices": payload, "revision": revision, "book_token": snapshot["book_token"]})["revision"]

    def request(self, method, url, **options):
        response = getattr(self.client, method)(url, **options)
        self.assertEqual(200, response.status_code, response.text)
        return response.json()

    def get_token(self):
        return get_book_snapshot_token(get_book_snapshot(str(self.root)))

    def candidate_request(self, path, speaker=None, **body):
        scope = {"version_id": self.version, "book_token": self.get_token()} if self.version else {}
        self.request("post", f"/api/voices/{speaker or self.speaker}/candidates{path}", json={**scope, **body})
        return self.get_card(speaker)

    def use(self, candidate_id, speaker=None):
        return self.candidate_request(f"/{candidate_id}/select", speaker)

    def design(self, line, count=1):
        scope = ["--state-version", self.version, "--book-token", self.get_token()] if self.version else []
        run_main(str(self.root), ["--speaker", self.speaker, f"--ref-text={line}", "--design-count", str(count), *scope],
                 engine=self.engine)
        return self.get_card()

    def assert_each_voice_once(self, card, count):
        """`count` saved voices, none twice, and the one on the card is the active one."""
        def get_sound(voice):
            return voice["type"], voice.get("ref_audio") if voice["type"] == "clone" else voice.get("adapter_id")
        saved = {voice["candidate_id"]: get_sound(voice) for voice in card["candidates"]}
        self.assertEqual((count, count, count), (len(card["candidates"]), len(saved), len(set(saved.values()))))
        self.assertEqual(get_sound(card), saved[card["active_candidate"]])


class DesignAfterPageSaveTests(VoicesPageCase):
    def test_each_design_adds_one_voice_and_the_trace_says_so(self):
        run_main(str(self.root), ["--speaker", "ALICE"], engine=self.engine,
                 reply=lambda *_, **__: {"description": "Bright, quick voice.", "ref_text": LINES[0]})
        card = self.get_card()
        self.assertIs(int, type(card["seed"]))
        self.assert_each_voice_once(card, 1)
        for count, line in ((2, LINES[1]), (3, LINES[2])):
            self.save_page()
            self.assertIs(str if self.rewrites else int, type(self.get_card()["seed"]))
            earlier = card["candidates"]
            card = self.design(line)
            self.assert_each_voice_once(card, count)
            self.assertEqual(earlier, card["candidates"][:-1])  # ids, order and save times stay
            self.assertEqual(card["candidates"][-1]["candidate_id"], card["active_candidate"])
        new_voice = ["ref_audio:changed", "ref_text:changed"]
        self.assertEqual([("design_archive_previous", "reused", 1, 1, [], 0),
                          ("design_save_new", "appended", 1, 2, new_voice, 0),
                          ("design_archive_previous", "reused", 2, 2, [], 0),
                          ("design_save_new", "appended", 2, 3, new_voice, 0)],
                         [(event["stage"], event["action"], event["count_before"], event["count_after"],
                           event["active_before_diff_keys"], event["duplicate_audio_pairs"])
                          for event in get_candidate_events(self.root)])

    def test_several_voices_per_press(self):
        self.open_book({"ALICE": DESIGNED})
        for count, total in ((3, 4), (2, 6)):  # the voice the card began with is saved too
            self.save_page()
            self.assert_each_voice_once(self.design(LINES[1], count), total)

    def test_using_saved_voices_in_turn(self):
        self.open_book({"ALICE": DESIGNED})
        first, second = self.design(LINES[1])["candidates"]
        for voice in (first, second, first):
            self.save_page()
            card = self.use(voice["candidate_id"])
            self.assertEqual([first, second], card["candidates"])
            self.assertEqual((voice["ref_audio"], voice["candidate_id"]), (card["ref_audio"], card["active_candidate"]))
        self.save_page()
        self.assert_each_voice_once(self.design(LINES[2]), 3)

    def test_an_edit_made_on_the_page_is_another_voice(self):
        self.open_book({"ALICE": DESIGNED})
        first = self.design(LINES[1])["candidates"]
        self.save_page({"ALICE": {"persona-description": "Low, slow voice."}})
        card = self.design(LINES[2])
        self.assertEqual(first, card["candidates"][:2])
        self.assertEqual(["Low, slow voice."] * 2, [voice["description"] for voice in card["candidates"][2:]])

    def test_a_book_that_already_holds_a_voice_twice(self):
        """Nothing saved is removed or renamed, and a design adds one voice only."""
        one, two = DESIGNED, {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav", "seed": 7}
        saved = [{**voice, "candidate_id": f"design-{number}", "saved_at": f"2026-12-20T10:00:0{number}Z"}
                 for number, voice in enumerate((one, {**one, "seed": str(one["seed"])}, two, {**two, "seed": "7"}), 1)]
        saved[1]["favorite"] = True
        for active in ("design-3", "design-4"):  # designed last, or its copy after "Use"
            with self.subTest(active=active):
                self.open_book({"ALICE": {**two, "seed": "7", "candidates": saved, "active_candidate": active}})
                self.save_page()
                self.assertEqual(active, self.get_card()["active_candidate"])
                card = self.design(LINES[1])
                self.assertEqual(saved, card["candidates"][:-1])
                self.assertEqual(5, len(card["candidates"]))
                archived = get_candidate_events(self.root)[-2]
                self.assertEqual(("reused", archived["active_before"]), (archived["action"], archived["active_after"]))
        # The user deletes one of the two copies: the other one is the saved voice.
        self.use("design-3")
        self.request("delete", "/api/voices/ALICE/candidates/design-3")
        self.save_page()
        card = self.design(LINES[2])
        self.assertEqual(["design-1", "design-2", "design-4"], [voice["candidate_id"] for voice in card["candidates"][:3]])
        self.assertEqual(5, len(card["candidates"]))


class StateAfterPageSaveTests(VoicesPageCase):
    speaker = "ARTHUR"

    def setUp(self):
        super().setUp()
        targets, _ = state_book(self.root)
        self.version, self.sibling = targets[1]["version_id"], targets[0]["version_id"]

    def get_others(self):
        entry = json.loads((self.root / "voice_config.json").read_text())["ARTHUR"]
        return {**entry, "versions": {self.sibling: entry["versions"][self.sibling]}}

    def test_each_design_adds_one_voice_to_its_own_state(self):
        card = self.design("This is adult line number 1.")
        self.assert_each_voice_once(card, 2)
        for number, count, total in ((2, 1, 3), (3, 2, 5)):
            self.save_page()
            self.assertIs(str if self.rewrites else int, type(self.get_card()["seed"]))
            others = self.get_others()
            card = self.design(f"This is adult line number {number}.", count)
            self.assert_each_voice_once(card, total)
            self.assertEqual(others, self.get_others())

    def test_designing_over_suggested_voices(self):
        """The state keeps its own description and gender, and a rewrite drops the adapter
        fields the designed voice still carries. Neither makes another voice."""
        self.candidate_request("", candidate_id="builtin_alto", config=SUGGESTED)
        card = self.use("builtin_alto")
        self.assertEqual("adult voice.", card["description"])
        self.assert_each_voice_once(card, 2)  # the suggested voice and the one it replaced
        card = self.design("This is adult line number 1.")
        self.assert_each_voice_once(card, 3)
        self.assertIn("adapter_id", card)
        self.save_page()
        self.assertEqual(not self.rewrites, "adapter_id" in self.get_card())
        self.assert_each_voice_once(self.design("This is adult line number 2."), 4)
        self.assert_each_voice_once(self.use("builtin_alto"), 4)
        self.save_page()
        self.assert_each_voice_once(self.design("This is adult line number 3."), 5)

    def test_a_seed_typed_on_the_page_is_another_voice(self):
        self.design("This is adult line number 1.")
        self.save_page({self.version: {"voice-seed": "9"}})
        card = self.design("This is adult line number 2.")
        self.assertEqual("9", card["candidates"][2]["seed"])
        self.assertEqual(card["candidates"][1]["ref_audio"], card["candidates"][2]["ref_audio"])
        self.assertEqual(4, len(card["candidates"]))


class DesignAfterUntouchedSaveTests(DesignAfterPageSaveTests):
    rewrites = False


class StateAfterUntouchedSaveTests(StateAfterPageSaveTests):
    rewrites = False


class EveryKindOfVoiceTests(VoicesPageCase):
    OTHER = {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav", "candidate_id": "other"}

    def use_other_voice_after_page_save(self, voices_by_speaker):
        """Every card holds its voice and one more, all already saved. -> the lists after the page
        save, when another voice is used and the voice it replaces is saved again. A voice without
        a seed then gets the random one that it played with (#3746): the page saves that as "-1"."""
        saved = {name: [{**voice, "candidate_id": "own", "saved_at": "2026-12-20T10:00:00Z", "favorite": True}, self.OTHER]
                 for name, voice in voices_by_speaker.items()}
        self.open_book({name: {**copy.deepcopy(voice), "candidates": saved[name], "active_candidate": "own"}
                        for name, voice in voices_by_speaker.items()}, voices_by_speaker)
        self.save_page()
        saved = {name: [{"seed": "-1", **voice} for voice in voices] for name, voices in saved.items()}
        return saved, {name: self.use("other", name)["candidates"] for name in voices_by_speaker}

    def test_a_page_save_does_not_make_another_voice(self):
        saved, after = self.use_other_voice_after_page_save({
            "DESIGNED": DESIGNED,
            "UPLOADED": {"type": "clone", "ref_audio": "clone_voices/a.wav", "ref_text": LINES[0]},
            "DESCRIBED": {"type": "design", "description": "Bright, quick voice.", "seed": 7},
            "TRAINED": {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7},
            "SUGGESTED": {key: value for key, value in SUGGESTED.items() if key != "age_group"},
            "PRESET": {"type": "custom", "voice": "Ryan", "description": "Bright, quick voice.", "seed": 7},
            "UNTYPED": {"voice": "Ryan", "description": "Bright, quick voice."},
            "CROWD": {"type": "ensemble", "members": ["UNTYPED", "DESIGNED"], "seed": 7},
            "OLDER": {**DESIGNED, "default_style": None, "voice_presentation": None, "adapter_path": None},
        })
        self.assertEqual(saved, after)

    def test_a_page_save_that_changes_the_sound_keeps_both_voices(self):
        saved, after = self.use_other_voice_after_page_save({
            # The engine reads Ryan for a missing name, and the page shows and saves Aiden.
            "UNNAMED": {"type": "custom", "description": "Bright, quick voice."},
            # Without its path this adapter cannot render, and the page fills the path in.
            "TRAINED": {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": None},
            # A box of one line loses the line break.
            "BROKEN": {**DESIGNED, "ref_text": "The tide is late.\nWe wait."},
        })
        for name, candidates in after.items():
            with self.subTest(name):
                self.assertEqual(saved[name], candidates[:2])
                self.assertEqual(3, len(candidates))

    def test_the_user_can_go_back_to_a_voice_whose_first_copy_is_refused(self):
        """"Use" refuses these copies, and the page save writes a form of the same voice that it takes."""
        saved, after = self.use_other_voice_after_page_save({
            "SPACED": {**DESIGNED, "seed": " 7 "},
            "UNSEEDED": {**DESIGNED, "seed": None},
            "CROWD": {"type": "ensemble", "members": ["SPACED", None], "seed": 7},
        })
        for name, candidates in after.items():
            with self.subTest(name):
                self.assertEqual(saved[name], candidates[:2])
                self.assertEqual(3, len(candidates))
                self.assertEqual(candidates[2]["candidate_id"], self.use(candidates[2]["candidate_id"], name)["active_candidate"])
                self.save_page()
                self.assertEqual(candidates, self.use("other", name)["candidates"])


if __name__ == "__main__":
    unittest.main()
