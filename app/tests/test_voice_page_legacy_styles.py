"""The Voices page saves the style the listener will hear (#4460, #4484)."""
import json
import sys

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_voice_candidate_page_save import MODELS
from tests.test_voice_design_text_range import state_book
from tests.test_voice_page_unedited_save import FinishedBookCase, OLD, PRESET, TRAINED
from tests.test_voices_page_cards_fixes import run_node_page
from tts import anchored_instruct, get_lora_served_instruct, get_voice_config_for_version

SELECT_TRAINED = {"voice-type": "lora", "lora-adapter-select": "warm_tenor"}


class LegacyStyleTests(FinishedBookCase):
    def test_switching_to_lora_uses_only_the_style_on_the_card(self):
        self.open_finished_book({"ANNA": OLD, "TYPED": OLD, "BUILTIN": OLD, "KEPT": OLD})
        self.save_page({"ANNA": SELECT_TRAINED, "TYPED": {**SELECT_TRAINED, "lora-character-style": "Quiet"},
                        "BUILTIN": {"voice-type": "builtin_lora", "builtin-lora-select": "builtin_alto"}})
        for name, adapter, style in (("ANNA", "warm_tenor", ""), ("TYPED", "warm_tenor", "Quiet"),
                                     ("BUILTIN", "builtin_alto", "")):
            card = self.get_card(name)
            self.assertEqual((adapter, style, ""), (card["adapter_id"], card["character_style"], card["default_style"]), name)
            self.assertEqual(f"Line {style}".strip(), get_lora_served_instruct(card, "Line"), name)
        self.assertEqual(OLD, self.get_card("KEPT"))
        self.assertEqual({"ANNA", "TYPED", "BUILTIN"}, self.get_reset_speakers())

    def test_unedited_trained_voice_loses_only_a_hidden_style(self):
        hidden = {**TRAINED, "default_style": "Hidden", "adapter_generation_sha256": "a" * 64}
        spaced = {**hidden, "character_style": " "}
        shown = {**hidden, "character_style": "Bright"}
        self.open_finished_book({"HIDDEN": hidden, "SPACED": spaced, "SHOWN": shown, "PLAIN": TRAINED})
        self.save_page()
        self.assertEqual({**hidden, "default_style": ""}, self.get_card("HIDDEN"))
        self.assertEqual({**spaced, "default_style": ""}, self.get_card("SPACED"))
        self.assertEqual("Line", get_lora_served_instruct(self.get_card("HIDDEN"), "Line"))
        self.assertEqual(shown, self.get_card("SHOWN"))
        self.assertEqual(TRAINED, self.get_card("PLAIN"))
        self.assertEqual({"HIDDEN", "SPACED"}, self.get_reset_speakers())
        self.finish_lines()
        self.save_page()
        self.assertEqual(set(), self.get_reset_speakers())

    def test_a_refused_ready_edit_keeps_voice_fields_out_of_the_draft(self):
        damaged = {**TRAINED, "default_style": "Hidden", "version_timeline": "damaged"}
        self.open_finished_book({"ANNA": damaged})
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        draft, = run_node_page(snapshot["voices"], MODELS, [{"ANNA": {"voice-ready": [""]}}])
        self.assertTrue(draft["ANNA"]["ready"])
        self.assertNotIn("default_style", draft["ANNA"])

    def test_clearing_a_trained_voice_does_not_restore_the_old_style(self):
        self.open_finished_book({"CLEAR": {**TRAINED, "character_style": "Quiet", "default_style": "Old"}})
        self.save_page({"CLEAR": {"lora-character-style": ""}})
        self.assertEqual("", self.get_card()["default_style"])
        self.assertEqual("Line", get_lora_served_instruct(self.get_card(), "Line"))

    def open_states(self, first, second, *, base=OLD):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        saved[self.speaker] |= base
        states = saved[self.speaker]["versions"]
        for target, fields in zip(targets, (first, second), strict=True):
            states[target["version_id"]] = {"age_group": target["age_group"], "persona_state": target, **fields}
        (self.root / "voice_config.json").write_text(json.dumps(saved))
        return [target["version_id"] for target in targets]

    def test_lora_state_clears_the_fallback_of_its_character(self):
        for parent, fallback in ((OLD, {}), (PRESET, {"default_style": "State"})):
            switch, untouched = self.open_states({**PRESET, **fallback}, {**TRAINED, **fallback}, base=parent)
            self.save_page({switch: SELECT_TRAINED})
            base = self.get_card()
            self.assertEqual(anchored_instruct(parent, ""), anchored_instruct(base, ""))
            for key in (switch, untouched):
                self.assertEqual("", base["versions"][key].get("default_style"))
                self.assertEqual("Line", get_lora_served_instruct(get_voice_config_for_version(base, key), "Line"))

    @given(st.text(alphabet=" Soft&'\"<>\u843d", max_size=16), st.booleans())
    @example(" ", False)
    @example("State", False)
    @example("Hushed", True)
    def test_retyping_a_preset_style_preserves_the_state_fallback(self, typed, save_clear):
        state = {**PRESET, "default_style": "State"}
        retype, clear = self.open_states(state, state)
        snapshot = self.client.get("/api/voice_config/snapshot").json()
        drafts = run_node_page(snapshot["voices"], MODELS, [
            {key: {"character-style": ""} for key in (retype, clear)},
            {retype: {"character-style": typed}},
        ])
        # A quick retype replaces the pending draft. A slower one follows an acknowledged clear.
        revision = snapshot["revision"]
        for payload in (drafts if save_clear else drafts[-1:]):
            revision = self.request("post", "/api/voice_config/save", json={
                "voices": payload, "revision": revision, "book_token": snapshot["book_token"]})["revision"]
        base = self.get_card()
        self.assertEqual("Old style", base["default_style"])
        for key, text in ((clear, ""), (retype, typed)):
            version = base["versions"][key]
            self.assertEqual((text, "State" if text.strip() else ""), (version["character_style"], version.get("default_style")))
            self.assertEqual(text.strip() or "neutral", anchored_instruct(get_voice_config_for_version(base, key), ""))

    def test_the_rule_runs_under_the_shared_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual({"LegacyStyleTests.test_retyping_a_preset_style_preserves_the_state_fallback":
                          hypothesis_profile.ACTIVE_SETTINGS}, found)
