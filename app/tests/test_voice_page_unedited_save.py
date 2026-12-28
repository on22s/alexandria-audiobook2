"""Saving the Voices page keeps the finished audio of every voice that nobody edited (#3674).

The page sends every card with every save and shows some saved values in another form: a number seed
as text, a missing style as "". That alone must not reset a line. A real edit resets the lines of its
character. These tests run the real page code, routes, chunk store and persona program. All text is
synthetic. `test_replaced_voice_lines` has the lines of a voice that a program replaces.
"""
import json
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_voice_candidate_page_save import DESIGNED, LINES, SUGGESTED, VoicesPageCase
from tests.test_voice_design_text_range import state_book
from tts import VOICE_RENDER_IDENTITY_FIELDS, anchored_instruct, get_voice_config_for_version

DESIGNER = {"type": "clone", "ref_audio": "designed_voices/fern.wav", "ref_text": LINES[1], "description": "Soft alto."}
PRESET = {"type": "custom", "voice": "Ryan", "character_style": "", "seed": "-1"}
TRAINED = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}


class FinishedBookCase(VoicesPageCase):
    rewrites = False

    def open_finished_book(self, voice_config):
        """Every card of `voice_config` in its stored form, and every line rendered."""
        self.speaker = next(iter(voice_config))
        self.open_book(voice_config, list(voice_config)[1:])
        (self.root / "chunks.json").unlink(missing_ok=True)
        self.finish_lines()

    def finish_lines(self):
        from routers import voices
        rows = voices.project_manager.load_chunks()
        for index, row in enumerate(rows):
            audio = self.root / "voicelines" / f"{index}.mp3"
            audio.parent.mkdir(exist_ok=True)
            audio.write_bytes(b"synthetic audio")
            row.update(status="done", audio_path=f"voicelines/{index}.mp3")
        voices.project_manager.save_chunks(rows)

    def get_reset_speakers(self):
        rows = json.loads((self.root / "chunks.json").read_text())
        rows = rows["chunks"] if isinstance(rows, dict) else rows
        self.assertTrue(rows)
        for row in rows:
            self.assertIn((row["status"], bool(row["audio_path"])), {("done", True), ("pending", False)})
        return {row["speaker"] for row in rows if row["status"] == "pending"}

    def get_voices(self):
        """What `tts.get_voice_render_identity` compares, for every card and state."""
        saved = json.loads((self.root / "voice_config.json").read_text())
        cards = {(name, key): card for name, entry in saved.items()
                 for key, card in (("", entry), *entry.get("versions", {}).items())}
        return {key: {field: card.get(field, "no such key") for field in VOICE_RENDER_IDENTITY_FIELDS}
                for key, card in cards.items()}


class UneditedVoiceTests(FinishedBookCase):
    def test_no_stored_form_loses_its_audio(self):
        cards = {
            "PERSONA": DESIGNED,
            "DESIGNER": DESIGNER,
            "BROKEN": {**DESIGNED, "ref_text": "The tide is late.\nWe wait."},
            "DESCRIBED": {"type": "design", "description": "Bright, quick voice.", "seed": 7},
            "BROKEN DESIGN": {"type": "design", "description": "Bright,\r\nquick voice."},
            "TRAINED": TRAINED,
            "SUGGESTED": SUGGESTED,
            "PRESET": {"type": "custom", "voice": "Ryan", "seed": 7},
            "UNTYPED": {"voice": "Serena"},
            "OLD PRESET": {"type": "custom", "voice": "Ryan", "default_style": "Warm"},
            "OLD CLONE": {**DESIGNER, "default_style": "Warm"},
            "EMPTY": {**PRESET, "character_style": None, "default_style": None, "ref_audio": None, "members": None},
            "SWITCHED": {**DESIGNED, "voice": "Ryan", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor"},
            "FRACTION": {**DESIGNED, "seed": 7.5},  # the save route takes no such seed, so the page can't send it
            "CROWD": {"type": "ensemble", "members": ["PRESET", "PERSONA", "PRESET"], "seed": 7},  # not as the page lists them
            "ALIAS": {**PRESET, "seed": 7, "alias_of": "PERSONA"},
            "OLD ALIAS": {**PRESET, "seed": 7, "alias": "PERSONA"},
            "STYLED": {**DESIGNED, "style_timeline": [{"from_index": 0, "character_style": "Hushed"}]},
            "AGED": {**DESIGNED, "versions": {"storm": DESIGNER}, "version_timeline": [{"from_index": 0, "version_id": "storm"}]},
            "MARA": PRESET,
        }
        self.open_finished_book(cards)
        saved = self.get_voices()
        self.save_page({}, {})  # twice from one open page, then from a page that loaded the result
        self.save_page()
        self.assertEqual(saved, self.get_voices())
        self.assertEqual(set(), self.get_reset_speakers())
        self.save_page({"MARA": {"voice-select": "Serena"}})
        self.assertEqual({**saved, ("MARA", ""): {**saved["MARA", ""], "voice": "Serena"}}, self.get_voices())
        self.assertEqual({"MARA"}, self.get_reset_speakers())

    def test_states_keep_their_audio(self):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        first, second = (target["version_id"] for target in targets)
        saved["NARRATOR"] = PRESET
        saved["ARTHUR"]["version_timeline"] = [{"from_index": target["from_entry"], "version_id": target["version_id"]}
                                               for target in targets]
        states = saved["ARTHUR"]["versions"]
        states[first] = {**SUGGESTED, **{key: states[first][key] for key in ("age_group", "persona_state")}, "default_style": "Warm"}
        states[second] |= {"type": "design", "description": "Bright,\nquick voice.", "seed": 7, "ref_audio": None}
        (self.root / "voice_config.json").write_text(json.dumps(saved))
        self.finish_lines()
        before = self.get_voices()
        self.save_page({}, {"NARRATOR": {"voice-ready": ["on"]}})
        self.assertEqual(before, self.get_voices())
        self.assertEqual(set(), self.get_reset_speakers())
        self.save_page({second: {"voice-seed": "8"}})
        after = self.get_voices()
        self.assertEqual((before["ARTHUR", first], "8"), (after["ARTHUR", first], after["ARTHUR", second]["seed"]))
        rows = json.loads((self.root / "chunks.json").read_text())
        reset = {" ".join(row["text"].split()[2:3]) for row in rows if row["status"] == "pending"}
        self.assertEqual({"adult"}, reset)
        for voice_type, boxes in (("custom", {"voice", "character_style"}), ("design", {"description"})):
            self.save_page({first: {"voice-type": voice_type}})
            state = json.loads((self.root / "voice_config.json").read_text())["ARTHUR"]["versions"][first]
            self.assertEqual({"type", "seed", "description", *boxes}, set(VOICE_RENDER_IDENTITY_FIELDS) & set(state))

    def test_a_design_of_another_character_keeps_finished_audio(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav"}})
        voice = self.get_voices()["BOB", ""]
        self.save_page()  # the Design button saves the page first
        self.design(LINES[2])
        self.save_page()
        self.save_page({"ALICE": {"voice-type": "custom"}})
        self.assertEqual(voice, self.get_voices()["BOB", ""])
        self.assertEqual({"ALICE"}, self.get_reset_speakers())

    def test_persona_text_is_saved_and_is_not_a_voice(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        self.save_page({"ALICE": {"persona-description": "Low, slow voice."}})
        self.assertEqual({**DESIGNED, "description": "Low, slow voice."}["description"], self.get_card()["description"])
        self.assertIs(int, type(self.get_card()["seed"]))
        self.assertEqual(set(), self.get_reset_speakers())


class EditedVoiceTests(FinishedBookCase):
    def test_an_edit_of_each_compared_field_resets_that_character(self):
        self.open_finished_book({
            "CLONE": DESIGNED, "PRESET": {"type": "custom", "voice": "Ryan", "seed": 7}, "TRAINED": TRAINED, "SUGGESTED": SUGGESTED,
            "DESCRIBED": {"type": "design", "description": "Bright, quick voice.", "seed": 7},
            "CROWD": {"type": "ensemble", "members": ["ONE", "TWO"], "seed": 7}, "ONE": PRESET, "TWO": PRESET})
        for speaker, box, value, saved in (
                ("CLONE", "ref-audio", "clone_voices/b.wav", {"ref_audio": "clone_voices/b.wav"}),
                ("CLONE", "ref-text", LINES[2], {"ref_text": LINES[2]}),
                ("PRESET", "voice-select", "Serena", {"voice": "Serena"}),
                ("PRESET", "character-style", "Hushed", {"character_style": "Hushed"}),
                ("TRAINED", "lora-adapter-select", "dark_alto", {"adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto"}),
                ("TRAINED", "lora-character-style", "Hushed", {"character_style": "Hushed"}),
                ("SUGGESTED", "builtin-lora-style", "Hushed", {"character_style": "Hushed"}),
                ("DESCRIBED", "design-description", "Low, slow voice.", {"description": "Low, slow voice."}),
                ("CROWD", "ensemble-member", ["TWO"], {"members": ["TWO"]}),
                ("CLONE", "voice-type", "custom", {"type": "custom", "voice": "Aiden"})):
            with self.subTest(speaker=speaker, box=box):
                self.save_page({speaker: {box: value}})
                self.assertEqual(saved, {key: self.get_card(speaker)[key] for key in saved})
                self.assertEqual({speaker}, self.get_reset_speakers())
                self.finish_lines()
                self.save_page({}, {})
                self.assertEqual(set(), self.get_reset_speakers())

    def test_an_edit_that_was_saved_and_taken_back_is_saved_again(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": {"type": "custom", "voice": "Ryan", "seed": 7}})
        self.save_page({"ALICE": {"ref-text": LINES[2]}, "BOB": {"voice-select": "Serena"}},
                       {"ALICE": {"ref-text": LINES[0]}, "BOB": {"voice-select": "Ryan"}})
        self.assertEqual((LINES[0], "Ryan"), (self.get_card()["ref_text"], self.get_card("BOB")["voice"]))

    def test_a_value_that_cannot_be_rendered_or_shown_is_still_repaired(self):
        self.open_finished_book({
            "NO SEED": {**DESIGNED, "seed": None}, "BLANK SEED": {**DESIGNED, "seed": ""}, "SPACED SEED": {**DESIGNED, "seed": " 7 "},
            "NO PATH": {**TRAINED, "adapter_path": None}, "NO NAME": {"type": "custom", "seed": 7},
            "CROWD": {"type": "ensemble", "members": ["NO NAME", "GONE"], "seed": 7},
            "ONE": PRESET, "TWO": PRESET, "ONE and TWO": {"type": "ensemble", "members": 7, "seed": 7}})  # the page suggests both
        self.save_page()
        saved = self.get_voices()
        self.assertEqual(["-1", "-1", "7"], [saved[name, ""]["seed"] for name in ("NO SEED", "BLANK SEED", "SPACED SEED")])
        self.assertEqual(("lora_models/warm_tenor", "Aiden", ["NO NAME"], ["ONE", "TWO"]),
                         (saved["NO PATH", ""]["adapter_path"], saved["NO NAME", ""]["voice"],
                          saved["CROWD", ""]["members"], saved["ONE and TWO", ""]["members"]))


OLD = {"type": "custom", "voice": "Ryan", "default_style": "Old style"}
STYLES = st.sampled_from(["", " ", "Old style", "Hushed, slow.", "\u843d\u3061\u7740\u3044\u305f"])
SAVED_STYLES = st.fixed_dictionaries({}, optional={key: st.none() | STYLES for key in ("character_style", "default_style")})


class OldPresetStyleTests(FinishedBookCase):
    """A preset of an older book has its style in `default_style`. An emptied style box empties that too (#3948)."""

    def get_style(self, speaker, version=None):
        """The style that the recording of a line without its own style uses."""
        entry = json.loads((self.root / "voice_config.json").read_text())[speaker]
        return anchored_instruct(get_voice_config_for_version(entry, version), "")

    def test_an_emptied_style_stays_empty(self):
        self.open_finished_book({"OLD": OLD, "BOTH": {**OLD, "character_style": "Hushed"}, "SPACED": OLD, "KEPT": OLD, "NEW": PRESET})
        before = self.get_voices()
        self.save_page({"OLD": {"character-style": ""}, "BOTH": {"character-style": ""}, "SPACED": {"character-style": " "}})
        self.assertEqual({"OLD", "BOTH", "SPACED"}, self.get_reset_speakers())
        for speaker in ("OLD", "BOTH", "SPACED"):
            self.assertEqual(("neutral", ""), (self.get_style(speaker), self.get_card(speaker)["default_style"]), speaker)
        after = self.get_voices()
        self.assertEqual([before[name, ""] for name in ("KEPT", "NEW")], [after[name, ""] for name in ("KEPT", "NEW")])
        self.save_page({"OLD": {"voice-select": "Serena"}})  # a page that loaded the result saves the style that it shows
        self.assertEqual(("Serena", "", "neutral"), (*(self.get_card("OLD")[key] for key in ("voice", "character_style")), self.get_style("OLD")))

    def test_another_style_or_voice_replaces_only_that(self):
        self.open_finished_book({"STYLE": OLD, "VOICE": OLD})
        self.save_page({"STYLE": {"character-style": "Hushed"}, "VOICE": {"voice-select": "Serena"}})
        self.assertEqual([("Ryan", "Hushed"), ("Serena", "Old style")],
                         [(self.get_card(name)["voice"], self.get_style(name)) for name in ("STYLE", "VOICE")])

    def test_a_style_that_is_typed_again_fits_the_earlier_takes(self):
        self.open_finished_book({"BOTH": {**PRESET, "character_style": "Hushed", "default_style": "Old style"}})
        before = self.get_voices()
        self.save_page({"BOTH": {"character-style": ""}}, {"BOTH": {"character-style": "Hushed"}})
        self.assertEqual(before, self.get_voices())

    def test_a_damaged_old_style_does_not_stop_the_save(self):
        self.open_finished_book({"DAMAGED": {**OLD, "character_style": "Hushed", "default_style": 5}, "OTHER": PRESET})
        self.save_page({"DAMAGED": {"voice-select": "Serena"}, "OTHER": {"voice-select": "Aiden"}})
        self.assertEqual(["Serena", "Aiden"], [self.get_card(name)["voice"] for name in ("DAMAGED", "OTHER")])
        self.assertEqual("Hushed", self.get_style("DAMAGED"))

    def test_an_emptied_state_does_not_speak_with_the_old_style_of_its_character(self):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        first, second = (target["version_id"] for target in targets)
        saved["ARTHUR"] |= OLD
        states = saved["ARTHUR"]["versions"]
        for key, style in ((first, {"default_style": "Old style"}), (second, {"character_style": "Hushed"})):
            states[key] = {**PRESET, **{field: states[key][field] for field in ("age_group", "persona_state")}, **style}
        (self.root / "voice_config.json").write_text(json.dumps(saved))
        self.save_page({first: {"character-style": ""}, second: {"character-style": ""}})
        self.assertEqual(["neutral", "neutral", "Old style"], [self.get_style("ARTHUR", key) for key in (first, second, None)])

    @given(st.lists(st.tuples(SAVED_STYLES, STYLES), min_size=1, max_size=6))
    @example([({"default_style": "Old style"}, "")])
    def test_a_typed_style_is_the_style_of_the_voice(self, cases):
        """Any saved pair of styles and any typed text: the voice has what was typed, or it stays as it was."""
        cards = {f"VOICE {index}": {"type": "custom", "voice": "Ryan", **styles} for index, (styles, _typed) in enumerate(cases)}
        self.open_finished_book(cards)
        self.save_page({name: {"character-style": typed} for name, (_styles, typed) in zip(cards, cases, strict=True)})
        for (name, card), (_styles, typed) in zip(cards.items(), cases, strict=True):
            if typed == (card.get("character_style") or card.get("default_style") or ""):
                self.assertEqual(card, self.get_card(name))
            else:
                self.assertEqual(typed.strip() or "neutral", self.get_style(name))

    def test_the_rule_runs_under_the_shared_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual({"OldPresetStyleTests.test_a_typed_style_is_the_style_of_the_voice": hypothesis_profile.ACTIVE_SETTINGS}, found)


if __name__ == "__main__":
    unittest.main()
