"""Per-line speaker gender/age (#653): opt-in, normalised never retried, and a
per-character summary that follows a time skip but ignores a one-band drift."""
import contextlib
import io
import json
import re
import subprocess
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import config_settings
import speaker_traits as st
import three_pass_generate as tp
from attribution_prompt_variants import _texts_for
from generate_script import LLMGenParams
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parent.parent / "static"


def _line(gender, age, ageless=False):
    return {"speaker": "X", "speaker_gender": gender, "speaker_age_group": age,
            "speaker_ageless": ageless}


class ValuesTest(unittest.TestCase):
    def test_values_outside_the_lists_become_unknown(self):
        self.assertEqual({"speaker_gender": "unknown", "speaker_age_group": "unknown",
                          "speaker_ageless": False},
                         st.get_traits_from_answer({"gender": "BOTH", "age_group": "42"}))
        self.assertEqual({"speaker_gender": "female", "speaker_age_group": "young_child",
                          "speaker_ageless": True},
                         st.get_traits_from_answer({"gender": "FEMALE", "age_group": "Young-Child",
                                                    "ageless": "true"}))

    def test_age_is_the_voice_age_and_ageless_covers_appearance(self):
        self.assertIn("SOUNDS AND LOOKS", st.TRAITS_RULE)
        self.assertIn("child's voice even with an adult's mind", st.TRAITS_RULE)
        self.assertIn("long-lived race", st.TRAITS_RULE)

    def test_childhood_stages_follow_the_table(self):
        self.assertEqual(("infant", "toddler", "young_child", "child", "teen"),
                         st.AGE_GROUP_NAMES[:5])
        self.assertIn("TODDLER (1-3)", st.TRAITS_RULE)


class SeriesVoiceTests(unittest.TestCase):
    def test_one_band_per_volume_uses_cast_age_until_recast(self):
        seed = st.get_voice_snapshot([_line("male", "child")] * 10)
        for age, change in (("teen", False), ("young_adult", True), ("adult", True)):
            lines = [_line("male", age) for _ in range(10)]
            lines[0]["speaker_trait_seed"] = seed
            before = json.dumps(lines)
            targets = st.get_persona_state_targets(lines)
            self.assertEqual(change, bool(targets))
            if change:
                self.assertEqual([0], [t["from_entry"] for t in targets["X"]])
                self.assertEqual(age, targets["X"][0]["age_group"])
            seed = st.get_voice_snapshot(lines)
            self.assertEqual((age, "child"), (seed["age_group"], seed["voice_anchor_age"]))
            self.assertEqual(before, json.dumps(lines))
        lines[0]["speaker_trait_override"] = {"voice_anchor_age": "young_adult"}
        self.assertEqual({}, st.get_state_timeline(lines))
        self.assertEqual("young_adult", st.get_voice_snapshot(lines)["voice_anchor_age"])

    def test_overrides_apply_at_the_book_and_chapter_boundary(self):
        lines = [_line("unknown", "unknown") for _ in range(4)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        lines[0]["speaker_trait_override"] = {"age_group": "adult"}
        lines[2]["speaker_trait_override"] = {"gender": "female", "age_group": "middle_aged"}
        self.assertEqual([(0, "male", "adult"), (2, "female", "middle_aged")],
                         [(s["from_entry"], s["gender"], s["age_group"])
                          for s in st.get_state_timeline(lines)["X"]])
        self.assertEqual("female, middle aged", st.get_established_traits(lines)["X"])
        self.assertTrue(st.get_state_timeline(lines)["X"][1]["possible_gender_reveal"])

    def test_seed_retains_unknown_and_short_evidence_without_pinning_child_roster(self):
        for age in st.UNANCHORED_AGES:
            lines = [_line("unknown", "unknown")] + [_line("female", "elderly")] * 9
            lines[0] = dict(lines[0], speaker_trait_seed={"age_group": age, "gender": "male"})
            self.assertEqual({"X": "male"}, st.get_established_traits(lines))
            self.assertEqual({}, st.get_state_timeline(lines))
            self.assertEqual(age, st.get_voice_snapshot(lines)["age_group"])
            lines.append(_line("female", "elderly"))
            self.assertEqual([0, 1], [s["from_entry"] for s in st.get_state_timeline(lines)["X"]])

    def test_ageless_freezes_seeded_aging_but_keeps_gender_review(self):
        for inherited in (True, False):
            lines = [_line("male", "elderly", ageless=not inherited) for _ in range(10)]
            lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "ageless": inherited}
            self.assertEqual({}, st.get_state_timeline(lines))
            self.assertEqual({"X": "male, ageless"}, st.get_established_traits(lines))
            changed = [dict(e, speaker_gender="female") for e in lines]
            self.assertTrue(st.get_state_timeline(changed)["X"][0]["possible_gender_reveal"])

    def test_reveal_compares_last_appearance_and_not_the_older_cast_anchor(self):
        lines = [_line("female", "young_adult") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        self.assertTrue(st.get_state_timeline(lines)["X"][0]["possible_gender_reveal"])
        lines[0]["speaker_trait_seed"]["age_group"] = "child"
        self.assertFalse(st.get_state_timeline(lines)["X"][0]["possible_gender_reveal"])

    def test_channels_keep_the_thinker_and_mimic_on_one_card(self):
        from routers.voices import get_voice_rows
        from elinalise_advanced_personas import get_state_advanced_prompt
        channels = ["outward", "inner_monologue", "alt_timeline", "telepathy", "dream_void"]
        schema = tp.get_attribution_response_schema(True)
        self.assertEqual(channels, schema["schema"]["items"]["properties"]["voice_channel"]["enum"])
        frozen = [{"type": "SPOKEN", "text": text} for text in
                  ['"Next!"', '"I should go."', '"Later."', '"Listen."', '"Wake up."', '"Next!"']]
        answer = [{"speaker": "KIT", "gender": "male", "age_group": "child" if c == "outward" else "adult",
                   "voice_channel": c} for c in channels + ["outward"]]
        answer[0]["imitated_speaker"] = "JAY"
        script = tp.get_named_from_answer(frozen, answer, {"alias_to_name": {"KIT": "X"}}, True)
        self.assertEqual(["X"] * 6, [e["speaker"] for e in script])
        self.assertEqual(channels + ["outward"], [e["voice_channel"] for e in script])
        self.assertEqual({"X": "male"}, st.get_established_traits(script))
        rows = get_voice_rows(script, {})
        self.assertEqual(["X"], [row["name"] for row in rows])
        targets = rows[0]["persona_states"]
        self.assertEqual(channels, [t["voice_channel"] for t in targets])
        self.assertEqual([2, 1, 1, 1, 1], [t["line_count"] for t in targets])
        self.assertEqual(5, len({t["version_id"] for t in targets}))
        for i, target in enumerate(targets):
            self.assertEqual([frozen[i]["text"]] * target["line_count"], st.get_state_spoken_lines(script, target))
            self.assertIn(channels[i], get_state_advanced_prompt("Describe.", "X", target))
            self.assertEqual([i] if i else [0, 5], [e["_source_entry_index"]
                             for e in st.get_persona_state_entries(script, target)])

    def test_channels_settle_aging_separately_and_keep_evidence_fresh(self):
        script = []
        for age in ("teen", "young_adult"):
            for i in range(st.PERSIST_LINES):
                script.extend([dict(_line("male", age), text=f"Say {age} {i}"),
                               dict(_line("female", "adult"), voice_channel="alt_timeline", text=f"Other {i}")])
        script[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        script[0]["speaker_trait_override"] = {"age_group": "teen"}
        targets = st.get_persona_state_targets(script)["X"]
        self.assertEqual([0, 1, 20], [t["from_entry"] for t in targets])
        self.assertEqual([10, 20, 10], [len(st.get_state_spoken_lines(script, t)) for t in targets])
        self.assertEqual("adult", st.get_voice_snapshot(script, voice_channel="alt_timeline")["age_group"])
        script[1]["text"] = "Revised."
        revised = st.get_persona_state_targets(script)["X"]
        self.assertEqual([True, False, True], [old == new for old, new in zip(targets, revised, strict=True)])
        script[1]["voice_channel"] = "telepathy"
        self.assertNotEqual(revised, st.get_persona_state_targets(script)["X"])

    def test_overrides_reject_malformed_and_misplaced_seeds(self):
        line = _line("male", "adult")
        for script in (
            [dict(line, speaker_trait_seed=[])],
            [dict(line, speaker_trait_override="child")],
            [line, dict(line, speaker_trait_seed={"age_group": "child"})],
            [dict(line, speaker_trait_seed={"gender": "male", "extra": 1})],
            [dict(line, speaker_trait_seed={"gender": "male", "extra": "adult"})],
            [dict(line, speaker_trait_seed={"gender": "male", "pad": "A" * 10000})],
            [dict(line, speaker_trait_seed={"gender": "male", "obj": object()})],
            [dict(line, speaker_trait_seed={"gender": 123})],
            [dict(line, speaker_trait_seed={"gender": " " * 65})],
            [dict(line, speaker_trait_override={"age_group": "adult" + " " * 65})],
            [dict(line, speaker_trait_override={"voice_anchor_age": object()})],
            [dict(line, speaker_trait_seed={"gender": "male-ish"})],
            [dict(line, speaker_trait_seed={"ageless": 1})],
            [dict(line, speaker_trait_seed={"age_group": ["child"]})],
            [dict(line, speaker_trait_seed={"ageless": "maybe"})],
            [dict(line, speaker_trait_seed={"voice_anchor_age": "invalid_band"})],
            [dict(line, speaker_trait_seed={"other": "child"})],
            [{"speaker": "", "text": "x", "speaker_trait_seed": "bad"}],
        ):
            with self.assertRaises(ValueError):
                st.get_state_timeline(script)

    def test_bad_channel_is_left_out_of_an_answer_and_rejected_in_a_script(self):
        for bad in ("narrator", "imitation", "", None, 3, [], {}):
            with self.subTest(bad=bad):
                self.assertNotIn("voice_channel", st.get_traits_from_answer({"voice_channel": bad}))
                with self.assertRaises(ValueError):
                    st.get_persona_state_targets([{"speaker": "X", "voice_channel": bad}])

                for read in (st.get_persona_state_targets, st.get_established_traits,
                             st.get_speaker_trait_summary, st.get_voice_snapshot):
                    with self.assertRaises(ValueError):
                        read([{"speaker": "", "text": "x", "voice_channel": bad}])
                    with self.assertRaises(ValueError):
                        read([{"speaker": "X", "text": "x", "voice_channel": bad}])
        for read in (st.get_established_traits, st.get_speaker_trait_summary, st.get_voice_snapshot):
            with self.assertRaises(ValueError):
                read([{"speaker": "", "voice_channel": "telepathy", "speaker_trait_seed": {"ageless": 1}}])

    def test_seeded_gender_normalization_and_anchor_reversion_stay_consistent(self):
        lines = [_line("male", "child") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "MALE", "age_group": "CHILD", "voice_anchor_age": "child"}
        self.assertEqual({}, st.get_state_timeline(lines))
        self.assertEqual([], st.get_speaker_trait_summary(lines)["states"])
        unknown_ov = [_line("unknown", "child") for _ in range(10)]
        unknown_ov[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "voice_anchor_age": "child"}
        unknown_ov[0]["speaker_trait_override"] = {"gender": "unknown"}
        self.assertEqual({}, st.get_state_timeline(unknown_ov))
        reverted = [_line("male", "unknown")] + [_line("male", "child") for _ in range(10)]
        reverted[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "young_adult", "voice_anchor_age": "child"}
        timeline = st.get_state_timeline(reverted)["X"]
        self.assertEqual([(0, "young_adult"), (1, "child")],
                         [(row["from_entry"], row["age_group"]) for row in timeline])
        summary = st.get_speaker_trait_summary(reverted)
        self.assertEqual("child", summary["current"]["age_group"])
        self.assertEqual("child", summary["states"][-1]["age_group"])

    def test_non_speakable_boundaries_map_for_seeded_and_channel_timelines(self):
        seeded = [dict(_line("male", "young_adult"), text="...")] + [
            dict(_line("male", "young_adult"), text=f"Line {i}.") for i in range(9)]
        seeded[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        chunks = [{"speaker": "X", "text": f"Line {i}."} for i in range(9)]
        mapping = st.get_persona_state_chunk_indices(seeded, chunks, "X")
        self.assertEqual(0, mapping[0])
        channeled = [
            dict(_line("male", "child"), text="Out 1.", voice_channel="outward"),
            dict(_line("male", "adult"), text="...", voice_channel="inner_monologue"),
            dict(_line("male", "adult"), text="Thought.", voice_channel="inner_monologue"),
            dict(_line("male", "child"), text="Out 2.", voice_channel="outward"),
        ]
        ch_chunks = [{"speaker": "X", "text": t} for t in ("Out 1.", "Thought.", "Out 2.")]
        ch_map = st.get_persona_state_chunk_indices(channeled, ch_chunks, "X")
        self.assertEqual((0, 1, 2), (ch_map[0], ch_map[1], ch_map[3]))
        # A silent channel cannot claim the next channel's speech or a merged chunk.
        empty = channeled[:2] + channeled[3:]
        self.assertNotIn(1, st.get_persona_state_chunk_indices(empty, ch_chunks[::2], "X"))
        merged = [dict(ch_chunks[0], text="Out 1. Thought."), ch_chunks[2]]
        self.assertNotIn(1, st.get_persona_state_chunk_indices(channeled, merged, "X"))

    def test_reversion_to_a_neighbor_of_the_anchor_ends_the_drift(self):
        lines = [_line("male", "unknown")] + [_line("male", "teen")] * 10
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "young_adult", "voice_anchor_age": "child"}
        self.assertEqual([(0, "young_adult"), (1, "teen")],
                         [(e["from_entry"], e["age_group"]) for e in st.get_state_timeline(lines)["X"]])

    def test_seeded_distant_states_keep_two_band_separation_and_preserve_reversions(self):
        # Five adult lines plus twelve middle-aged lines settle one distant voice, never a 5-line 1-band split.
        shifted = [_line("male", "adult") for _ in range(5)] + [_line("male", "middle_aged") for _ in range(12)]
        shifted[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "teen"}
        self.assertEqual([(0, "adult")], [(e["from_entry"], e["age_group"]) for e in st.get_state_timeline(shifted)["X"]])
        # One unknown opening line before a one-band distant continuation must not fabricate a 1-line state.
        lead_unknown = [_line("male", "unknown")] + [_line("male", "adult") for _ in range(10)]
        lead_unknown[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "young_adult", "voice_anchor_age": "child"}
        self.assertEqual([(0, "young_adult")],
                         [(e["from_entry"], e["age_group"]) for e in st.get_state_timeline(lead_unknown)["X"]])
        # Returning inside the anchor threshold after mixed distant lines still emits the reversion.
        mixed_revert = ([_line("male", "young_adult") for _ in range(5)]
                        + [_line("male", "adult") for _ in range(5)]
                        + [_line("male", "teen") for _ in range(10)])
        mixed_revert[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "voice_anchor_age": "child"}
        self.assertEqual([(0, "young_adult"), (10, "teen")],
                         [(e["from_entry"], e["age_group"]) for e in st.get_state_timeline(mixed_revert)["X"]])
        self.assertEqual("teen", st.get_speaker_trait_summary(mixed_revert)["current"]["age_group"])
        # Reversion near the anchor on or before a gender change keeps the near-anchor age.
        same_entry = [_line("male", "child") for _ in range(14)] + [_line("female", "young_child") for _ in range(14)]
        same_entry[0]["speaker_trait_seed"] = {"gender": "female", "age_group": "unknown", "voice_anchor_age": "toddler"}
        self.assertEqual([(0, "male", "child"), (14, "female", "young_child")],
                         [(e["from_entry"], e["gender"], e["age_group"]) for e in st.get_state_timeline(same_entry)["X"]])
        after_revert = ([_line("male", "child") for _ in range(12)]
                        + [_line("male", "young_child") for _ in range(10)]
                        + [_line("female", "young_child") for _ in range(10)])
        after_revert[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "voice_anchor_age": "toddler"}
        self.assertEqual([(0, "male", "child"), (12, "male", "young_child"), (22, "female", "young_child")],
                         [(e["from_entry"], e["gender"], e["age_group"]) for e in st.get_state_timeline(after_revert)["X"]])
        # Alternating adjacent distant ages keep snapshot age aligned with the settled distant voice.
        alternating = [_line("male", "young_adult" if i % 2 == 0 else "adult") for i in range(20)]
        alternating[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        self.assertEqual("young_adult", st.get_voice_snapshot(alternating)["age_group"])

    def test_seeded_gender_and_override_transitions_stay_consistent_with_summary(self):
        # Crossing out of the anchor threshold from a non-anchor near age on a gender change keeps the distant age.
        crossed = ([_line("male", "teen") for _ in range(12)]
                   + [_line("female", "middle_aged") for _ in range(10)]
                   + [_line("male", "elderly") for _ in range(12)])
        crossed[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "middle_aged", "voice_anchor_age": "adult"}
        self.assertEqual([(0, "male", "teen"), (12, "female", "middle_aged"), (22, "male", "elderly")],
                         [(e["from_entry"], e["gender"], e["age_group"]) for e in st.get_state_timeline(crossed)["X"]])
        self.assertEqual("elderly", st.get_speaker_trait_summary(crossed)["current"]["age_group"])
        # An unknown gender override on a distant voice must not emit a spurious unknown gender card.
        unknown_ov = [_line("male", "adult") for _ in range(10)] + [_line("unknown", "adult") for _ in range(10)]
        unknown_ov[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "adult", "voice_anchor_age": "child"}
        unknown_ov[10]["speaker_trait_override"] = {"gender": "unknown"}
        self.assertEqual([(0, "male", "adult")],
                         [(e["from_entry"], e["gender"], e["age_group"])
                          for e in st.get_state_timeline(unknown_ov)["X"]])
        # Skipped overrides keep the last emitted gender as baseline instead of fabricating duplicate near states.
        skipped = ([_line("female", "young_adult") for _ in range(7)]
                   + [_line("unknown", "infant") for _ in range(9)]
                   + [_line("male", "toddler") for _ in range(14)]
                   + [_line("unknown", "unknown") for _ in range(16)])
        skipped[0]["speaker_trait_seed"] = {
            "gender": "genderless", "age_group": "young_adult", "voice_anchor_age": "adult", "ageless": False}
        skipped[7]["speaker_trait_override"] = {"gender": "unknown", "ageless": False}
        skipped[16]["speaker_trait_override"] = {"ageless": True}
        skipped[30]["speaker_trait_override"] = {"gender": "genderless", "age_group": "unknown", "ageless": False}
        self.assertEqual([(0, "genderless", "young_adult"), (16, "male", "young_adult"), (30, "genderless", "adult")],
                         [(e["from_entry"], e["gender"], e["age_group"]) for e in st.get_state_timeline(skipped)["X"]])
        # Mid-book ageless override with unknown age keeps the known cast anchor rather than short distant labels.
        ageless_unk = [_line("unknown", "middle_aged") for _ in range(7)] + [_line("genderless", "middle_aged") for _ in range(6)]
        ageless_unk[0]["speaker_trait_seed"] = {
            "gender": "genderless", "age_group": "unknown", "voice_anchor_age": "teen", "ageless": False}
        ageless_unk[7]["speaker_trait_override"] = {"ageless": True}
        self.assertEqual({}, st.get_state_timeline(ageless_unk))
        self.assertEqual("teen", st.get_voice_snapshot(ageless_unk)["age_group"])
        # Ending ageless mode mid-book keeps the active distant voice baseline for later two-band aging.
        unfreeze = ([_line("male", "adult", ageless=True) for _ in range(10)]
                    + [_line("male", "middle_aged") for _ in range(10)]
                    + [_line("male", "elderly") for _ in range(10)])
        unfreeze[0]["speaker_trait_seed"] = {
            "gender": "male", "age_group": "adult", "voice_anchor_age": "child", "ageless": True}
        unfreeze[10]["speaker_trait_override"] = {"ageless": False}
        self.assertEqual([(0, "male", "adult"), (20, "male", "elderly")],
                         [(e["from_entry"], e["gender"], e["age_group"]) for e in st.get_state_timeline(unfreeze)["X"]])
        # Alternating near-anchor lines returning from a recast do not revert to the stale recast observation.
        alt_return = ([_line("male", "adult") for _ in range(20)]
                      + [_line("genderless", "teen" if i % 2 == 0 else "young_adult") for i in range(13)])
        alt_return[0]["speaker_trait_seed"] = {"gender": "female", "age_group": "toddler", "voice_anchor_age": "teen"}
        alt_return[20]["speaker_trait_override"] = {"age_group": "elderly"}
        self.assertEqual([(0, "male", "adult"), (20, "genderless", "teen")],
                         [(e["from_entry"], e["gender"], e["age_group"])
                          for e in st.get_state_timeline(alt_return)["X"]])
        # Moving from anchor to a mixed distant run and flipping gender keeps the settled distant age.
        mixed_gender = ([_line("male", "child") for _ in range(10)]
                        + [_line("male", "young_adult") for _ in range(5)]
                        + [_line("male", "adult") for _ in range(12)]
                        + [_line("female", "adult") for _ in range(12)])
        mixed_gender[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "voice_anchor_age": "child"}
        self.assertEqual([(0, "male", "child"), (10, "male", "young_adult"), (27, "female", "young_adult")],
                         [(e["from_entry"], e["gender"], e["age_group"])
                          for e in st.get_state_timeline(mixed_gender)["X"]])

    def test_sustained_moves_back_and_forth_across_the_cast_threshold(self):
        lines = [_line("male", age) for age in ("young_adult", "teen", "young_adult") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        self.assertEqual([(0, "young_adult"), (10, "teen"), (20, "young_adult")],
                         [(e["from_entry"], e["age_group"]) for e in st.get_state_timeline(lines)["X"]])
        # Two neighbors on opposite sides of the same anchor both fit that voice.
        lines = [_line("male", age) for age in ("young_child", "teen") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        self.assertEqual({}, st.get_state_timeline(lines))

    def test_neighboring_ages_on_one_side_of_the_cast_threshold_add_no_state(self):
        for ages, want in ((("young_adult", "adult"), ["young_adult"]),
                           (("young_adult", "young_child", "teen"), ["young_adult", "young_child"])):
            lines = [_line("male", age) for age in ages for _ in range(10)]
            lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
            self.assertEqual(want, [s["age_group"] for s in st.get_state_timeline(lines)["X"]])

    def test_a_seeded_character_can_age_twice_beyond_the_cast_voice(self):
        lines = [_line("male", age) for age in ("young_adult", "elderly") for _ in range(12)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        states = st.get_state_timeline(lines)["X"]
        self.assertEqual([(0, "young_adult"), (12, "elderly")],
                         [(state["from_entry"], state["age_group"]) for state in states])
        self.assertEqual("elderly", st.get_voice_snapshot(lines)["age_group"])

    def test_a_recast_keeps_its_baseline_when_both_neighbors_fit(self):
        lines = [_line("male", age) for age in ("elderly", "adult") for _ in range(12)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child", "voice_anchor_age": "infant"}
        lines[0]["speaker_trait_override"] = {"age_group": "middle_aged"}
        self.assertEqual([(0, "middle_aged")],
                         [(s["from_entry"], s["age_group"]) for s in st.get_state_timeline(lines)["X"]])
        self.assertEqual("adult", st.get_voice_snapshot(lines)["age_group"])

        lines = [_line(g, age) for g, age in (("female", "young_adult"), ("male", "young_adult"),
                                              ("male", "child")) for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "toddler", "voice_anchor_age": "elderly"}
        lines[0]["speaker_trait_override"] = {"age_group": "teen"}
        self.assertEqual([(0, "female", "teen"), (10, "male", "teen")],
                         [(s["from_entry"], s["gender"], s["age_group"]) for s in st.get_state_timeline(lines)["X"]])
        self.assertEqual("child", st.get_voice_snapshot(lines)["age_group"])

    def test_a_manual_recast_wins_over_labels_one_band_away(self):
        ages = [age for age in st.AGE_GROUP_NAMES if age != "unknown"]
        for cast, chosen, label in product(ages, repeat=3):
            if (st.get_age_distance(cast, chosen) < 2 or st.get_age_distance(cast, label) < 2
                    or st.get_age_distance(chosen, label) != 1):
                continue
            for start in (0, 12):
                with self.subTest(cast=cast, chosen=chosen, label=label, start=start):
                    lines = [_line("male", cast) for _ in range(start)] + [_line("male", label) for _ in range(12)]
                    lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": cast}
                    lines[start]["speaker_trait_override"] = {"age_group": chosen}
                    last = st.get_state_timeline(lines)["X"][-1]
                    self.assertEqual((start, chosen), (last["from_entry"], last["age_group"]))

    def test_a_later_chapter_can_recast_an_ageless_character(self):
        lines = [_line("female", "elderly") for _ in range(24)]
        lines[0]["speaker_trait_seed"] = {"gender": "female", "age_group": "child", "ageless": True}
        lines[12]["speaker_trait_override"] = {"age_group": "adult"}
        states = st.get_state_timeline(lines)["X"]
        self.assertEqual([(0, "child"), (12, "adult")],
                         [(state["from_entry"], state["age_group"]) for state in states])
        self.assertEqual({"gender": "female", "age_group": "adult", "ageless": True, "voice_anchor_age": "child"},
                         st.get_voice_snapshot(lines))

    def test_explicit_ageless_with_no_seed_keeps_first_apparent_age(self):
        lines = [_line("male", age) for age in ("child", "adult") for _ in range(10)]
        lines[0]["speaker_trait_override"] = {"ageless": True}
        self.assertEqual("child", st.get_voice_snapshot(lines)["age_group"])
        self.assertEqual({}, st.get_state_timeline(lines))

    def test_first_silent_channel_never_claims_another_channels_opening_chunk(self):
        lines = [dict(_line("male", "child"), text="...", voice_channel="telepathy"),
                 dict(_line("male", "child"), text="Here.")]
        self.assertEqual({1: 0}, st.get_persona_state_chunk_indices(lines, [lines[1]], "X"))

    def test_an_answer_channel_keeps_its_meaning_in_another_spelling(self):
        for value, channel in (("OUTWARD", "outward"), (" Inner Monologue ", "inner_monologue"),
                               ("dream-void", "dream_void")):
            self.assertEqual(channel, st.get_traits_from_answer({"voice_channel": value})["voice_channel"])

    def test_explicit_outward_speech_matches_untagged_speech(self):
        from routers.voices import get_voice_rows
        lines = [_line("male", "child") for _ in range(10)] + [_line("male", "adult") for _ in range(10)]
        legacy = [{**e, "type": e["speaker"]} for e in lines]
        for entry in legacy:
            del entry["speaker"]
        self.assertEqual({}, st.get_state_timeline(legacy))
        # Legacy speaker names still identify explicitly channelled dialogue.
        thought = dict(legacy[0], voice_channel="inner_monologue")
        targets = st.get_persona_state_targets([legacy[0], thought])
        self.assertEqual(["outward", "inner_monologue"], [t["voice_channel"] for t in targets["X"]])
        for script in (lines[:3], lines, legacy):
            tagged = [dict(e, voice_channel="outward") for e in script]
            self.assertEqual(st.get_state_timeline(script), st.get_state_timeline(tagged))
            plain, outward = get_voice_rows(script, {})[0], get_voice_rows(tagged, {})[0]
            self.assertEqual(plain.get("persona_states_pending"), outward.get("persona_states_pending"))
            self.assertEqual([t["version_id"] for t in plain.get("persona_states", [])],
                             [t["version_id"] for t in outward.get("persona_states", [])])

    def test_a_channel_left_on_narration_adds_no_narrator_voice(self):
        for name in ("NARRATOR", "Narration"):
            self.assertEqual({}, st.get_persona_state_targets(
                [{"speaker": name, "text": "He left.", "voice_channel": "telepathy"}]))

    def test_a_narrator_seed_still_carries_an_aged_voice(self):
        lines = [dict(_line("male", "young_adult"), speaker="NARRATOR") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        expected = st.get_state_timeline(lines)
        self.assertEqual(["young_adult"], [s["age_group"] for s in expected["NARRATOR"]])
        # A leftover channel must not split the seeded narrator's evidence.
        lines[2]["voice_channel"] = "telepathy"
        self.assertEqual(expected, st.get_state_timeline(lines))
        self.assertEqual("young_adult", st.get_voice_snapshot(lines)["age_group"])
        # Invalid channels on narration still fail validation.
        with self.assertRaises(ValueError):
            st.get_state_timeline([dict(lines[0], voice_channel="whisper")])

    def test_an_ageless_override_wins_until_the_next_one(self):
        seed = {"gender": "male", "age_group": "child", "ageless": True}
        lines = [_line("male", "adult", ageless=True) for _ in range(20)]
        lines[0].update(speaker_trait_seed=seed, speaker_trait_override={"ageless": False})
        lines[10]["speaker_trait_override"] = {"gender": "male"}
        self.assertEqual(["adult"], [s["age_group"] for s in st.get_state_timeline(lines)["X"]])
        self.assertFalse(st.get_voice_snapshot(lines)["ageless"])
        lines[10]["speaker_trait_override"] = {"ageless": True}
        self.assertTrue(st.get_voice_snapshot(lines)["ageless"])

    def test_ageless_blocks_inferred_drift_even_with_a_distant_anchor(self):
        lines = [_line("male", "elderly") for _ in range(10)]
        lines[0].update(speaker_trait_seed={"gender": "male", "age_group": "adult", "voice_anchor_age": "child"},
                        speaker_trait_override={"ageless": True})
        # The adult voice from the last book stays. The elderly labels never move it.
        self.assertEqual([(0, "adult")], [(s["from_entry"], s["age_group"]) for s in st.get_state_timeline(lines)["X"]])
        self.assertEqual("adult", st.get_voice_snapshot(lines)["age_group"])
        self.assertFalse(st.get_voice_snapshot([_line("male", "child", ageless=i < 5) for i in range(10)])["ageless"])

    def test_a_book_override_recasts_an_ageless_character(self):
        lines = [_line("male", "child") for _ in range(10)]
        lines[0].update(speaker_trait_seed={"gender": "male", "age_group": "child", "ageless": True},
                        speaker_trait_override={"age_group": "adult"})
        self.assertEqual([(0, "adult")], [(s["from_entry"], s["age_group"]) for s in st.get_state_timeline(lines)["X"]])

    def test_an_ageless_character_keeps_an_established_voice_in_the_next_book(self):
        recast = [_line("male", "child", ageless=True) for _ in range(10)]
        recast[0].update(speaker_trait_seed={"gender": "male", "age_group": "child", "ageless": True},
                         speaker_trait_override={"age_group": "adult"})
        aged = [_line("male", "adult") for _ in range(10)]
        aged[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        for book in (recast, aged):
            self.assertEqual(["adult"], [s["age_group"] for s in st.get_state_timeline(book)["X"]])
            following = [_line("male", "elderly", ageless=True) for _ in range(20)]
            following[0]["speaker_trait_seed"] = st.get_voice_snapshot(book)
            self.assertEqual([(0, "adult")],
                             [(s["from_entry"], s["age_group"]) for s in st.get_state_timeline(following)["X"]])

    def test_a_hand_edited_gender_still_gives_a_usable_seed(self):
        book = [_line("Nonbinary", "child") for _ in range(10)]
        following = [_line("Nonbinary", "young_adult") for _ in range(10)]
        following[0]["speaker_trait_seed"] = st.get_voice_snapshot(book)
        self.assertEqual([("Nonbinary", "young_adult")],
                         [(s["gender"], s["age_group"]) for s in st.get_state_timeline(following)["X"]])

    def test_an_unknown_first_line_does_not_hide_a_settled_gender(self):
        lines = [_line("unknown", "adult")] + [_line("male", "adult") for _ in range(10)]
        lines[0]["speaker_trait_override"] = {"age_group": "adult"}
        lines.append(dict(_line("male", "adult"), voice_channel="telepathy"))
        self.assertEqual({"male"}, {s["gender"] for s in st.get_state_timeline(lines)["X"]})
        del lines[0]["speaker_trait_override"], lines[-1]
        lines[0]["speaker_trait_seed"] = {"gender": "unknown", "age_group": "adult", "voice_anchor_age": "child"}
        self.assertEqual([(0, "male")], [(s["from_entry"], s["gender"]) for s in st.get_state_timeline(lines)["X"]])

    def test_one_stray_ageless_label_does_not_stop_aging_in_later_books(self):
        book = [_line("male", "child", ageless=i == 5) for i in range(20)]
        seed = st.get_voice_snapshot(book)
        self.assertFalse(seed["ageless"])
        lines = [_line("male", "young_adult", ageless=i == 5) for i in range(20)]
        lines[0]["speaker_trait_seed"] = seed
        self.assertEqual(["young_adult"], [s["age_group"] for s in st.get_state_timeline(lines)["X"]])
        self.assertTrue(st.get_voice_snapshot([_line("male", "child", ageless=True)] * 3)["ageless"])

        self.assertTrue(st.get_voice_snapshot([_line("male", "child", ageless=i > 0) for i in range(4)])["ageless"])

    def test_the_last_observed_age_survives_a_book_and_labels_its_states(self):
        seed = {"gender": "male", "age_group": "teen", "voice_anchor_age": "child"}
        silent = {"speaker": "X", "speaker_trait_seed": seed}
        self.assertEqual({**seed, "ageless": False}, st.get_voice_snapshot([silent]))
        self.assertEqual({"X": "male, teen"}, st.get_established_traits([silent]))
        lines = [_line("male", age) for age in ("teen", "young_adult") for _ in range(10)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": "child"}
        self.assertEqual([(0, "teen"), (10, "young_adult")],
                         [(s["from_entry"], s["age_group"]) for s in st.get_state_timeline(lines)["X"]])
        older = [_line("male", "young_adult") for _ in range(10)]
        older[0]["speaker_trait_seed"] = seed
        self.assertEqual([{"gender": "male", "age_group": "young_adult"}], st.get_speaker_trait_summary(older)["states"])

    def test_seed_spelling_does_not_look_like_a_gender_change(self):
        for gender in ("MALE", " male ", "", "  ", None, "Unknown"):
            lines = [_line("male", "adult") for _ in range(10)]
            lines[0]["speaker_trait_seed"] = {"gender": gender, "age_group": "adult"}
            self.assertEqual({}, st.get_state_timeline(lines))

    def test_single_book_does_not_gain_channel_or_seed_fields(self):
        lines = [_line("male", "child")] * 10 + [_line("male", "teen")] * 10
        self.assertEqual({"gender": "male", "age_group": "child", "lines": 20, "ageless": False,
                          "current": {"gender": "male", "age_group": "child"}, "states": []},
                         st.get_speaker_trait_summary(lines))
        self.assertEqual({}, st.get_persona_state_targets(lines))
        self.assertEqual(_line("male", "child"), {"speaker": "X", **st.get_traits_from_answer(
            {"speaker": "X", "gender": "male", "age_group": "child"})})


class SummaryTest(unittest.TestCase):
    def test_persistent_known_traits_fill_initial_unknowns_without_accepting_short_noise(self):
        for early, later, field in ((('male', 'unknown'), ('male', 'adult'), 'age_group'),
                                    (('unknown', 'adult'), ('male', 'adult'), 'gender')):
            with self.subTest(field=field):
                initial = [_line(*early)] * st.PERSIST_LINES
                short = initial + [_line(*later)] * (st.PERSIST_LINES - 1)
                self.assertEqual('unknown', st.get_speaker_trait_summary(short)['current'][field])
                entries = initial + [_line(*later)] * st.PERSIST_LINES
                self.assertEqual({'gender': later[0], 'age_group': later[1]}, st.get_speaker_trait_summary(entries)['current'])
                self.assertEqual('male, adult', st.get_established_traits(entries)['X'])
                timeline = st.get_state_timeline(entries)['X']
                self.assertEqual(st.PERSIST_LINES, timeline[-1]['from_entry'])
                self.assertEqual('male', timeline[-1]['gender'])
                self.assertEqual('adult', timeline[-1]['age_group'])
                missing = entries + [_line('unknown', 'unknown')] * st.PERSIST_LINES
                self.assertEqual({'gender': 'male', 'age_group': 'adult'}, st.get_speaker_trait_summary(missing)['current'])

    def test_a_time_skip_is_a_state_change(self):
        lines = [_line("male", "child")] * 12 + [_line("male", "adult")] * 14
        summary = st.get_speaker_trait_summary(lines)
        self.assertEqual("adult", summary["age_group"])
        self.assertEqual([{"gender": "male", "age_group": "child"},
                          {"gender": "male", "age_group": "adult"}], summary["states"])

    def test_a_one_band_drift_is_not(self):
        lines = [_line("female", "teen"), _line("female", "young_adult"), _line("female", "teen")]
        self.assertEqual([], st.get_speaker_trait_summary(lines)["states"])

    def test_a_gender_change_is_a_state_change(self):
        lines = [_line("male", "teen")] * 10 + [_line("female", "teen")] * 10
        self.assertEqual(2, len(st.get_speaker_trait_summary(lines)["states"]))

    def test_unknowns_do_not_break_or_start_states(self):
        lines = [_line("unknown", "unknown"), _line("male", "elderly"), _line("unknown", "unknown")]
        summary = st.get_speaker_trait_summary(lines)
        self.assertEqual(("male", "elderly", []), (summary["gender"], summary["age_group"],
                                                   summary["states"]))

    def test_ageless_is_a_flag_beside_the_age(self):
        summary = st.get_speaker_trait_summary([_line("female", "child", ageless=True)])
        self.assertEqual(("child", True), (summary["age_group"], summary["ageless"]))

    def test_stray_labels_never_become_a_state(self):
        """Paul's stray 'infant'/'teen' lines and Vela's batch-by-batch swings
        (time_skip_traits.json): short runs of a different age must not count."""
        lines = ([_line("male", "adult")] * 10 + [_line("male", "infant")]
                 + [_line("male", "adult")] * 5 + [_line("male", "child")] * 7
                 + [_line("male", "adult")] * 10)
        summary = st.get_speaker_trait_summary(lines)
        self.assertEqual([], summary["states"])
        self.assertEqual({"gender": "male", "age_group": "adult"}, summary["current"])

    def test_a_sustained_jump_settles_and_becomes_current(self):
        lines = [_line("male", "infant")] * 10 + [_line("male", "young_child")] * 10
        summary = st.get_speaker_trait_summary(lines)
        self.assertEqual("young_child", summary["current"]["age_group"])
        self.assertEqual(2, len(summary["states"]))

    def test_established_traits_are_the_settled_current_state(self):
        named = ([dict(_line("female", "teen"), speaker="VELA")] * 10
                 + [dict(_line("female", "adult", ageless=True), speaker="VELA")] * 3
                 + [None, {"speaker": "NARRATOR", "text": "x"}])
        self.assertEqual({"VELA": "female, teen, ageless"}, st.get_established_traits(named))

    def test_children_get_no_age_anchor_adults_and_teens_do(self):
        named = ([dict(_line("male", "toddler"), speaker="ZAVY")] * 12
                 + [dict(_line("male", "adult"), speaker="PAUL")] * 12)
        self.assertEqual({"ZAVY": "male", "PAUL": "male, adult"}, st.get_established_traits(named))

    def test_no_per_line_data_means_no_summary(self):
        self.assertIsNone(st.get_speaker_trait_summary([{"speaker": "X", "text": "hi"}]))

    def test_noisy_or_missing_other_trait_does_not_block_settling(self):
        later = ([_line("male", "adult")] * 9 + [_line("male", "teen")]) * 3
        for opening_gender in ("unknown", "female"):
            with self.subTest(opening_gender=opening_gender):
                lines = [_line(opening_gender, "adult")] * st.PERSIST_LINES + later
                summary = st.get_speaker_trait_summary(lines)
                self.assertEqual({"gender": "male", "age_group": "adult"}, summary["current"])
                self.assertEqual("male, adult", st.get_established_traits(lines)["X"])
        alternating_gender = [_line("male", "adult"), _line("female", "adult")] * 10
        age_from_alt = st.get_speaker_trait_summary(
            [_line("male", "child")] * st.PERSIST_LINES + alternating_gender)
        self.assertEqual({"gender": "male", "age_group": "adult"}, age_from_alt["current"])
        with_unknown_age = ([_line("male", "adult")] * 8 + [_line("male", "unknown")]) * 2
        age_with_unknown = st.get_speaker_trait_summary(
            [_line("male", "child")] * st.PERSIST_LINES + with_unknown_age)
        self.assertEqual({"gender": "male", "age_group": "adult"}, age_with_unknown["current"])

    def test_early_time_skip_inside_first_persist_window_settles_at_change_start(self):
        for child_n, adult_n in ((5, 14), (9, 10), (9, 11)):
            with self.subTest(child=child_n, adult=adult_n):
                lines = [_line("male", "child")] * child_n + [_line("male", "adult")] * adult_n
                summary = st.get_speaker_trait_summary(lines)
                self.assertEqual({"gender": "male", "age_group": "adult"}, summary["current"])
                timeline = st.get_state_timeline(lines)["X"]
                self.assertEqual(
                    [{"from_entry": 0, "gender": "male", "age_group": "child"},
                     {"from_entry": child_n, "gender": "male", "age_group": "adult"}],
                    timeline,
                )
        # Near cases that must not create a false early split or accept <PERSIST_LINES.
        short_adult = [_line("male", "child")] * 6 + [_line("male", "adult")] * 9
        self.assertEqual("child", st.get_speaker_trait_summary(short_adult)["current"]["age_group"])
        self.assertEqual({}, st.get_state_timeline(short_adult))
        three_child = [_line("male", "child")] * 3 + [_line("male", "adult")] * 30
        self.assertEqual("adult", st.get_speaker_trait_summary(three_child)["current"]["age_group"])
        self.assertEqual({}, st.get_state_timeline(three_child))
        brief_child_mid = [_line("male", "adult")] * 30 + [_line("male", "child")] * 9 + [_line("male", "adult")] * 30
        self.assertEqual("adult", st.get_speaker_trait_summary(brief_child_mid)["current"]["age_group"])
        self.assertEqual({}, st.get_state_timeline(brief_child_mid))

    def test_traits_that_change_a_few_lines_apart_make_one_new_state_and_never_one_band_age_change(self):
        for between in (("male", "child"), ("female", "adult"), ("unknown", "adult"), ("male", "unknown")):
            with self.subTest(between=between):
                lines = ([_line("female", "child")] * 20 + [_line(*between)] * 3 + [_line("male", "adult")] * 20)
                states = st.get_state_timeline(lines)["X"]
                self.assertEqual([("female", "child"), ("male", "adult")],
                                 [(row["gender"], row["age_group"]) for row in states])
                self.assertEqual(20, states[1]["from_entry"])
        apart = ([_line("female", "child")] * 20 + [_line("male", "child")] * 10 + [_line("male", "adult")] * 20)
        self.assertEqual(3, len(st.get_state_timeline(apart)["X"]))
        # Two short intermediate mixes in a row must keep the start index of the FIRST short mix.
        two_short_mixes = (
            [_line("female", "child")] * 20
            + [_line("male", "child")] * 5
            + [_line("male", "adult")] * 5
            + [_line("female", "adult")] * 15
        )
        two_states = st.get_state_timeline(two_short_mixes)["X"]
        self.assertEqual([("female", "child"), ("female", "adult")],
                         [(row["gender"], row["age_group"]) for row in two_states])
        self.assertEqual(20, two_states[1]["from_entry"])
        # Lines without any label don't make a short mix long enough.
        with_blanks = ([_line("female", "child")] * 20 + [_line("female", "adult")] * 5
                       + [_line("unknown", "unknown")] * 12 + [_line("male", "adult")] * 20)
        self.assertEqual([(0, "female", "child"), (20, "male", "adult")],
                         [(row["from_entry"], row["gender"], row["age_group"])
                          for row in st.get_state_timeline(with_blanks)["X"]])
        # Gender and age change on one line; two stray labels let one of them settle ten lines later. Still one change.
        for stray in (("female", "adult"), ("male", "child")):
            both = [_line("male", "adult")] * 30 + [
                _line(*(stray if number in (5, 14) else ("female", "child"))) for number in range(40)]
            self.assertEqual([(0, "male", "adult"), (30, "female", "child")],
                             [(row["from_entry"], row["gender"], row["age_group"])
                              for row in st.get_state_timeline(both)["X"]])
        # Chained short intermediate states that collapse to the same gender and a 1-band age offset
        # (young_adult -> adult) must not emit a new voice state.
        one_band_collapse = (
            [_line("male", "young_adult")] * 20
            + [_line("male", "child")] * 5
            + [_line("female", "child")] * 5
            + [_line("female", "adult")] * 5
            + [_line("male", "adult")] * 20
        )
        self.assertEqual({}, st.get_state_timeline(one_band_collapse))
        self.assertEqual("young_adult", st.get_speaker_trait_summary(one_band_collapse)["current"]["age_group"])

    def test_conflicting_candidate_values_reset_and_winner_is_modal(self):
        # 5 adult + 5 elderly (2 bands apart) must reset candidate instead of combining to 10.
        split_age = (
            [_line("male", "child")] * 10
            + [_line("male", "adult")] * 5
            + [_line("male", "elderly")] * 5
            + [_line("male", "child")] * 10
        )
        self.assertEqual({}, st.get_state_timeline(split_age))
        self.assertEqual("child", st.get_speaker_trait_summary(split_age)["current"]["age_group"])
        # 5 female + 5 genderless must reset candidate instead of combining to 10.
        split_gender = (
            [_line("male", "adult")] * 10
            + [_line("female", "adult")] * 5
            + [_line("genderless", "adult")] * 5
            + [_line("male", "adult")] * 10
        )
        self.assertEqual({}, st.get_state_timeline(split_gender))
        self.assertEqual("male", st.get_speaker_trait_summary(split_gender)["current"]["gender"])
        # 1 young_adult + 9 adult (1 band apart from each other, both >=2 from child) settles modal "adult".
        modal_age = [_line("male", "child")] * 10 + [_line("male", "young_adult")] + [_line("male", "adult")] * 9
        self.assertEqual("adult", st.get_speaker_trait_summary(modal_age)["current"]["age_group"])

    def test_possible_gender_reveal_flags_unknown_age_but_not_large_age_jump(self):
        for first, second in (
            (("male", "unknown"), ("female", "unknown")),
            (("male", "unknown"), ("female", "adult")),
            (("female", "unknown"), ("male", "unknown")),
            (("male", "adult"), ("female", "unknown")),
        ):
            with self.subTest(first=first, second=second):
                script = [_line(*first)] * st.PERSIST_LINES + [_line(*second)] * st.PERSIST_LINES
                before, after = st.get_state_timeline(script)["X"]
                self.assertTrue(st.is_possible_gender_reveal(before, after))
        self.assertTrue(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": None}, {"gender": "female"}))
        # Exact boundary: 1 band apart flags reveal, 2 bands apart (STATE_CHANGE_BANDS) does not.
        self.assertTrue(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "teen"}, {"gender": "female", "age_group": "young_adult"}))
        self.assertFalse(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "teen"}, {"gender": "female", "age_group": "adult"}))
        self.assertFalse(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "child"}, {"gender": "female", "age_group": "adult"}))
        self.assertFalse(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "unknown"}, {"gender": "genderless", "age_group": "unknown"}))


class MalformedTraitsRegressionTest(unittest.TestCase):
    """#4108: missing, unknown, non-string, and non-dict trait inputs normalize instead of crashing."""

    def test_missing_speaker_age_group_normalizes_to_unknown(self):
        summary = st.get_speaker_trait_summary([{"speaker": "ALICE", "speaker_gender": "female"}])
        self.assertEqual(
            {
                "gender": "female",
                "age_group": "unknown",
                "ageless": False,
                "lines": 1,
                "current": {"gender": "female", "age_group": "unknown"},
                "states": [],
            },
            summary,
        )
        script = (
            [{"speaker": "ALICE", "text": f"Early {i}.", "speaker_gender": "female"} for i in range(st.PERSIST_LINES)]
            + [{"speaker": "ALICE", "text": f"Late {i}.", "speaker_gender": "male"} for i in range(st.PERSIST_LINES)]
        )
        timeline = st.get_state_timeline(script)
        self.assertEqual(
            [
                {"from_entry": 0, "gender": "female", "age_group": "unknown"},
                {"from_entry": st.PERSIST_LINES, "gender": "male", "age_group": "unknown"},
            ],
            timeline["ALICE"],
        )
        targets = st.get_persona_state_targets(script)
        self.assertEqual(2, len(targets["ALICE"]))
        self.assertEqual({"ALICE": "male"}, st.get_established_traits(script))
        self.assertTrue(st._is_refuted_by_own_lines(("male", "adult"), [{"speaker_gender": "female"}]))

    def test_unknown_age_group_string_normalizes_instead_of_crashing(self):
        self.assertEqual(0, st.get_age_distance("ancient", "adult"))
        self.assertEqual(0, st.get_age_distance("adult", "ancient"))
        self.assertEqual(4, st.get_age_distance("Young-Child", "ADULT"))
        self.assertEqual("unknown", st.get_library_age_group("ancient"))
        self.assertEqual("child", st.get_library_age_group("Young-Child"))

        # Unknown "ancient" after settled "child" behaves like "unknown" (no ValueError, no bogus split).
        ancient_tail = (
            [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "ancient"}] * st.PERSIST_LINES
        )
        self.assertEqual({}, st.get_state_timeline(ancient_tail))
        summary = st.get_speaker_trait_summary(ancient_tail)
        self.assertEqual({"gender": "female", "age_group": "child"}, summary["current"])

        # Unknown "ancient" followed by sustained "adult" settles cleanly.
        ancient_head = (
            [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "ancient"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "adult"}] * st.PERSIST_LINES
        )
        self.assertEqual(
            [
                {"from_entry": 0, "gender": "female", "age_group": "unknown"},
                {"from_entry": st.PERSIST_LINES, "gender": "female", "age_group": "adult"},
            ],
            st.get_state_timeline(ancient_head)["ALICE"],
        )

        # Gender change while age_group is "ancient" settles gender without crashing.
        gender_flip = (
            [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_gender": "male", "speaker_age_group": "ancient"}] * st.PERSIST_LINES
        )
        self.assertEqual(
            [
                {"from_entry": 0, "gender": "female", "age_group": "child"},
                {"from_entry": st.PERSIST_LINES, "gender": "male", "age_group": "child"},
            ],
            st.get_state_timeline(gender_flip)["ALICE"],
        )

        # Short intermediate mix with unknown/missing age hits _is_refuted_by_own_lines without crashing.
        mixed = (
            [{"speaker": "ALICE", "speaker_gender": "male", "speaker_age_group": "adult"}] * 30
            + [
                {"speaker": "ALICE", "speaker_gender": "male", "speaker_age_group": "ancient"}
                if number in (5, 14)
                else {"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}
                for number in range(40)
            ]
        )
        self.assertEqual(
            [(0, "male", "adult"), (30, "female", "child")],
            [(row["from_entry"], row["gender"], row["age_group"]) for row in st.get_state_timeline(mixed)["ALICE"]],
        )

    def test_missing_speaker_gender_age_only_entries_are_ignored_safely(self):
        age_only = [{"speaker": "ALICE", "speaker_age_group": "adult"}]
        self.assertIsNone(st.get_speaker_trait_summary(age_only))
        age_only_shift = (
            [{"speaker": "ALICE", "speaker_age_group": "child"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_age_group": "adult"}] * st.PERSIST_LINES
        )
        self.assertEqual({}, st.get_state_timeline(age_only_shift))
        self.assertEqual({}, st.get_established_traits(age_only_shift))
        self.assertTrue(st._is_refuted_by_own_lines(("male", "adult"), [{"speaker_age_group": "child"}]))
        self.assertFalse(st._is_refuted_by_own_lines(("male", "adult"), [None]))
        mixed_age_only = (
            [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_age_group": "adult"}] * st.PERSIST_LINES
        )
        mixed_summary = st.get_speaker_trait_summary(mixed_age_only)
        self.assertEqual({"gender": "female", "age_group": "child"}, mixed_summary["current"])
        self.assertEqual([], mixed_summary["states"])
        self.assertEqual({}, st.get_state_timeline(mixed_age_only))

    def test_non_string_values_and_non_dict_entries_normalize_without_crashing(self):
        bad_values = (None, 123, [], {}, True, ["female"], {"age": "adult"})
        for bad in bad_values:
            with self.subTest(bad=bad):
                self.assertEqual("unknown", st.get_normalized_gender(bad))
                self.assertEqual("unknown", st.get_normalized_age_group(bad))
                self.assertEqual(0, st.get_age_distance(bad, "adult"))
                self.assertEqual(0, st.get_age_distance("adult", bad))
                self.assertEqual("unknown", st.get_library_age_group(bad))
                summary = st.get_speaker_trait_summary([
                    {"speaker": "ALICE", "speaker_gender": bad, "speaker_age_group": bad}
                ])
                self.assertEqual("unknown", summary["gender"])
                self.assertEqual("unknown", summary["age_group"])
                self.assertEqual({"gender": "unknown", "age_group": "unknown"}, summary["current"])
                bad_gender_valid_age = st.get_speaker_trait_summary([
                    {"speaker": "ALICE", "speaker_gender": bad, "speaker_age_group": "adult"}
                ])
                self.assertEqual("unknown", bad_gender_valid_age["gender"])
                self.assertEqual("adult", bad_gender_valid_age["age_group"])
                self.assertEqual({"gender": "unknown", "age_group": "adult"}, bad_gender_valid_age["current"])
                self.assertEqual({}, st.get_state_timeline([
                    {"speaker": "ALICE", "speaker_gender": bad, "speaker_age_group": bad}
                ] * 12))

        class _FakeTrait:
            def __init__(self, text):
                self._text = text

            def __str__(self):
                return self._text

        self.assertEqual("unknown", st.get_normalized_gender(_FakeTrait("female")))
        self.assertEqual("unknown", st.get_normalized_age_group(_FakeTrait("adult")))
        for truthy in (True, 1, "true", " TRUE ", "yes", "1"):
            self.assertTrue(st.get_normalized_ageless(truthy), truthy)
        for falsy in (False, 0, 2, -1, 1.0, None, "false", "no", "0", ["1"], _FakeTrait("true")):
            self.assertFalse(st.get_normalized_ageless(falsy), falsy)

        non_dicts = [None, 123, "speaker_gender", ["speaker_gender"]]
        self.assertIsNone(st.get_speaker_trait_summary(non_dicts))
        self.assertEqual({}, st.get_state_timeline(non_dicts))
        self.assertEqual({}, st.get_established_traits(non_dicts))
        self.assertEqual(
            {"speaker_gender": "unknown", "speaker_age_group": "unknown", "speaker_ageless": False},
            st.get_traits_from_answer(None),
        )
        self.assertFalse(st.is_possible_gender_reveal(None, {"gender": "female"}))
        self.assertFalse(st.is_possible_gender_reveal({"gender": "male"}, None))
        self.assertFalse(st.is_possible_gender_reveal({"gender": ["male"]}, {"gender": "female"}))
        self.assertTrue(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "child"},
            {"gender": "FEMALE", "age_group": "child"},
        ))
        self.assertFalse(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "ADULT"},
            {"gender": "female", "age_group": "child"},
        ))
        self.assertFalse(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "child"},
            {"gender": "female", "age_group": "ADULT"},
        ))
        self.assertTrue(st.is_possible_gender_reveal(
            {"gender": "male", "age_group": "ancient"},
            {"gender": "female", "age_group": "adult"},
        ))

        mixed = [*non_dicts, {"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": None}]
        summary = st.get_speaker_trait_summary(mixed)
        self.assertEqual("female", summary["gender"])
        self.assertEqual("unknown", summary["age_group"])
        self.assertEqual(1, summary["lines"])
        self.assertEqual({"ALICE": "female"}, st.get_established_traits(mixed))
        # Hand-edited string genders (e.g. "f{x}") survive while blank or non-string genders become "unknown".
        custom = st.get_speaker_trait_summary([
            {"speaker": "ALICE", "speaker_gender": "f{x}", "speaker_age_group": "ancient"},
        ])
        self.assertEqual("f{x}", custom["gender"])
        self.assertEqual("unknown", custom["age_group"])
        blank = st.get_speaker_trait_summary([
            {"speaker": "ALICE", "speaker_gender": "   ", "speaker_age_group": "adult"},
        ])
        self.assertEqual("unknown", blank["gender"])
        self.assertEqual("adult", blank["age_group"])
        self.assertEqual({"gender": "unknown", "age_group": "adult"}, blank["current"])
        mixed_case_gender = (
            [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "adult"}] * st.PERSIST_LINES
            + [{"speaker": "ALICE", "speaker_gender": "FEMALE", "speaker_age_group": "adult"}] * st.PERSIST_LINES
        )
        self.assertEqual("female", st.get_speaker_trait_summary(mixed_case_gender)["current"]["gender"])
        self.assertEqual({}, st.get_state_timeline(mixed_case_gender))

    def test_valid_trait_roundtrip_parity_preserved(self):
        script = (
            [{"speaker": "NARRATOR", "text": "Opening."}]
            + [_line("male", "child") | {"speaker": "LEO", "text": f"Child {i}."} for i in range(12)]
            + [_line("male", "adult", ageless=True) | {"speaker": "LEO", "text": f"Adult {i}."} for i in range(12)]
        )
        leo_lines = [entry for entry in script if entry["speaker"] == "LEO"]
        summary = st.get_speaker_trait_summary(leo_lines)
        self.assertEqual("male", summary["gender"])
        self.assertEqual("child", summary["age_group"])
        self.assertTrue(summary["ageless"])
        self.assertEqual(24, summary["lines"])
        self.assertEqual({"gender": "male", "age_group": "adult"}, summary["current"])
        self.assertEqual(
            [{"gender": "male", "age_group": "child"}, {"gender": "male", "age_group": "adult"}],
            summary["states"],
        )
        self.assertEqual(
            [
                {"from_entry": 1, "gender": "male", "age_group": "child"},
                {"from_entry": 13, "gender": "male", "age_group": "adult"},
            ],
            st.get_state_timeline(script)["LEO"],
        )
        self.assertEqual({"LEO": "male, adult, ageless"}, st.get_established_traits(script))
        self.assertEqual("child", st.get_library_age_group("toddler"))
        self.assertEqual("adult", st.get_library_age_group("adult"))
        self.assertEqual(3, st.get_age_distance("child", "adult"))


class PromptTest(unittest.TestCase):
    def test_off_sends_the_builtin(self):
        for generation in ({}, {"three_pass_speaker_traits": False}):
            self.assertIsNone(tp.resolve_attribute_prompt({"generation": generation})[1])

    def test_on_asks_every_answer_for_the_fields(self):
        variant, texts = tp.resolve_attribute_prompt({"generation": {"three_pass_speaker_traits": True}})
        sent = _texts_for(variant, texts)
        self.assertTrue(sent["system"].endswith(st.TRAITS_RULE))
        self.assertIn(st.TRAITS_FIELDS, sent["user"])
        self.assertTrue(tp.is_speaker_traits_prompt(texts))

    def test_a_prompt_without_the_answer_shape_is_left_alone(self):
        variant, texts = tp.resolve_attribute_prompt(
            {"generation": {"three_pass_speaker_traits": True}}, "default")
        self.assertFalse(tp.is_speaker_traits_prompt(texts))

    def test_off_keeps_the_checkpoint_identity_on_changes_it(self):
        params = LLMGenParams(system_prompt="s", user_prompt_template="{batch}",
                              max_tokens=500, temperature=0.0)
        fp = lambda traits: tp.three_pass_fingerprint("t", "m", 3000, params, speaker_traits=traits)
        self.assertEqual(tp.three_pass_fingerprint("t", "m", 3000, params), fp(False))
        self.assertNotEqual(fp(False), fp(True))

    def test_the_schema_allows_but_does_not_require_the_fields(self):
        schema = tp.get_attribution_response_schema(True)["schema"]["items"]
        self.assertEqual(["n", "speaker"], schema["required"])
        self.assertIn("age_group", schema["properties"])
        self.assertIs(tp.ATTRIBUTION_RESPONSE_SCHEMA, tp.get_attribution_response_schema(False))


def _client(answer):
    def create(**_):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(answer)), finish_reason="stop")], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class PassTwoTest(unittest.TestCase):
    BATCH = [{"type": "SPOKEN", "text": "Who goes there?"}, {"type": "NARRATOR", "text": "said Mr. Hall."}]
    ANSWER = [{"n": 0, "speaker": "MR. HALL", "gender": "MALE", "age_group": "MIDDLE_AGED",
               "ageless": False}, {"n": 1, "speaker": "NARRATOR", "gender": "UNKNOWN",
                                   "age_group": "UNKNOWN", "ageless": False}]

    def attribute(self, traits, on_exhaustion="fail"):
        params = LLMGenParams(system_prompt="s", user_prompt_template="{batch}",
                              max_tokens=500, temperature=0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            return tp.attribute_batch(_client(self.ANSWER), "m", self.BATCH, params, roster=[],
                                      max_retries=0, on_exhaustion=on_exhaustion, speaker_traits=traits)

    def test_on_records_the_fields_on_spoken_lines_only(self):
        spoken, narration = self.attribute(True)
        self.assertEqual(("male", "middle_aged", False),
                         (spoken["speaker_gender"], spoken["speaker_age_group"],
                          spoken["speaker_ageless"]))
        self.assertNotIn("speaker_gender", narration)

    def test_an_unsupported_channel_does_not_stop_the_run(self):
        answer = self.ANSWER
        for channel in (None, "", "SPOKEN", "narration", []):
            self.ANSWER = [dict(answer[0], voice_channel=channel), answer[1]]
            for how in ("fail", "keep"):
                with self.subTest(channel=channel, how=how):
                    spoken = self.attribute(True, how)[0]
                    self.assertEqual("MR. HALL", spoken["speaker"])
                    self.assertNotIn("voice_channel", spoken)

    def test_keep_and_resume_ignore_optional_channel_noise(self):
        import tempfile
        from tests.test_three_pass_window_numbering import answering_client, SOURCE
        from tests.test_three_pass_generate import _load_orchestration_fixture_cast
        from sylphiette_annotate_steps import keep_exhausted_answer
        kept = keep_exhausted_answer([{"type": "SPOKEN", "text": "Hi."}],
                                     [{"n": 0, "speaker": "ELENA", "voice_channel": "hushed"}],
                                     {"findings": [{"entry_number": 1, "code": "speaker_not_in_source"}]},
                                     [], speaker_traits=True)
        self.assertEqual("ELENA", kept[0]["speaker"])
        self.assertNotIn("voice_channel", kept[0])
        client, calls = answering_client()
        create = client.chat.completions.create

        def noisy(**kwargs):
            reply = create(**kwargs)
            if calls[-1] == "attribute":
                message = reply.choices[0].message
                message.content = json.dumps([dict(e, voice_channel="whisper") for e in json.loads(message.content)])
            return reply

        client.chat.completions.create = noisy
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            def run(resume):
                return tp.run_three_pass(client, "m", SOURCE,
                    LLMGenParams(max_tokens=800, temperature=0.1, segmentation="auto"),
                    chunk_size=6000, cast=_load_orchestration_fixture_cast(), speaker_traits=True,
                    output_path=str(Path(tmp) / "book.json"), defer_final_publication=True,
                    require_matching_checkpoint=resume, on_exhaustion="keep")
            entries = run(False)
            self.assertTrue(any(e["speaker"] == "ELENA" for e in entries))
            self.assertTrue(all("voice_channel" not in e for e in entries))
            calls.clear()
            self.assertEqual(entries, run(True))
            self.assertEqual([], calls)

    def test_a_spoken_line_answered_narrator_records_nothing(self):
        params = LLMGenParams(system_prompt="s", user_prompt_template="{batch}",
                              max_tokens=500, temperature=0.0)
        ordered = [{"n": 0, "speaker": "NARRATOR", "gender": "MALE", "age_group": "ADULT"}]
        named = tp.get_named_from_answer([{"type": "SPOKEN", "text": "x"}], ordered,
                                         speaker_traits=True)
        self.assertNotIn("speaker_gender", named[0])

    def test_off_records_nothing(self):
        self.assertTrue(all("speaker_gender" not in entry for entry in self.attribute(False)))


class SettingAndPageTest(unittest.TestCase):
    def test_defaults_off_and_round_trips(self):
        self.assertFalse(config_settings.GenerationConfig().three_pass_speaker_traits)
        saved = config_settings.GenerationConfig(three_pass_speaker_traits=True).model_dump()
        self.assertTrue(config_settings.GenerationConfig(**saved).three_pass_speaker_traits)

    def test_switch_is_off_by_default_and_saved(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        js = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")
        tag = re.search(r'<input\b[^>]*id="tp-speaker-traits"[^>]*>', html).group(0)
        self.assertIn('type="checkbox"', tag)
        self.assertNotRegex(tag, r'\bchecked(?:\s|=|>)')
        self.assertIn("three_pass_speaker_traits: document.getElementById('tp-speaker-traits').checked", js)
        self.assertIn("getElementById('tp-speaker-traits').checked = g.three_pass_speaker_traits === true", js)

    def test_voice_rows_carry_the_summary(self):
        from routers.voices import get_voice_rows
        script = [{"speaker": "ANNA", "text": "Hi.", "speaker_gender": "female",
                   "speaker_age_group": "teen", "speaker_ageless": False},
                  {"speaker": "NARRATOR", "text": "she said."}]
        rows = {row["name"]: row for row in get_voice_rows(script, {})}
        self.assertEqual("female", rows["ANNA"]["traits"]["gender"])
        self.assertNotIn("traits", rows["NARRATOR"])

    def test_badge_shows_a_time_skip_and_escapes_model_text(self):
        script = r'''
const fs = require('fs');
const core = fs.readFileSync(process.argv[1], 'utf8');
const take = (name) => {
    const start = core.indexOf('function ' + name + '(');
    let depth = 0, i = core.indexOf('{', start);
    for (; i < core.length; i++) {
        if (core[i] === '{') { depth++; }
        if (core[i] === '}') { depth--; if (depth === 0) { break; } }
    }
    return core.slice(start, i + 1);
};
const t = (key, english, values = {}) => Object.keys(values)
    .reduce((text, name) => text.split(String.fromCharCode(123) + name + String.fromCharCode(125)).join(String(values[name])), String(english));
eval(take('escapeHtml') + take('getTraitBadgeHtml'));
process.stdout.write(JSON.stringify([
  getTraitBadgeHtml({gender: 'male', age_group: 'adult', ageless: false, lines: 9,
                     states: [{gender: 'male', age_group: 'child'}, {gender: 'male', age_group: 'adult'}]}),
  getTraitBadgeHtml({gender: '<img src=x onerror=1>', age_group: 'teen', ageless: true, lines: 1, states: []}),
  getTraitBadgeHtml(null)]));
'''
        skip, hostile, none = json.loads(subprocess.run(
            ["node", "-e", script, str((build_frontend_js_dir() / 'app-core.js'))],
            check=True, capture_output=True, text=True).stdout)
        self.assertIn("male · child → male · adult", skip)
        self.assertNotIn("<img", hostile)
        self.assertIn("ageless", hostile)
        self.assertEqual("", none)




class StickyRosterTest(unittest.TestCase):
    def test_roster_text_is_unchanged_without_traits(self):
        from attribution_prompt_variants import roster_line
        self.assertEqual("VELA (also: MASTER), PAUL", roster_line(["VELA", "PAUL"], [["VELA", "MASTER"]]))
        self.assertEqual("VELA (also: MASTER) [female, teen, ageless], PAUL",
                         roster_line(["VELA", "PAUL"], [["VELA", "MASTER"]],
                                     {"VELA": "female, teen, ageless"}))

    def test_traits_reach_the_provider_only_when_given(self):
        seen = []

        def provider(*_args, **kwargs):
            seen.append(kwargs.get("roster_traits"))
            entries = [{"n": 0, "speaker": "VELA"}]
            kwargs["validate_entries"](entries)
            return entries
        params = LLMGenParams(system_prompt="s", user_prompt_template="{batch}",
                              max_tokens=500, temperature=0.0)
        batch = [{"type": "SPOKEN", "text": "Hello."}]
        for traits in ({"VELA": "female, teen"}, None):
            with contextlib.redirect_stdout(io.StringIO()):
                tp.attribute_batch(SimpleNamespace(), "m", batch, params, roster=["VELA"],
                                   max_retries=0, entries_provider=provider, roster_traits=traits)
        self.assertEqual([{"VELA": "female, teen"}, None], seen)


if __name__ == "__main__":
    unittest.main()
