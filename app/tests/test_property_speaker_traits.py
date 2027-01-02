"""Property tests for per-line speaker trait settling and gender-reveal hints.

Covers #3902 (gender and age settle independently), #3903 (a sustained change
beginning inside the first PERSIST_LINES lines settles at its true start), and
#3911 (a binary gender flip flags a possible reveal unless both ages are known
and at least STATE_CHANGE_BANDS apart).

Deterministic and bounded for CI via ``tests.hypothesis_profile``. All inputs
are synthetic.
"""
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import speaker_traits as traits

KNOWN_GENDERS = ("male", "female", "genderless")
KNOWN_AGES = traits.AGE_GROUP_NAMES[:-1]
ALL_GENDERS = traits.GENDERS
ALL_AGES = traits.AGE_GROUP_NAMES


def _line(gender, age, speaker="KAI"):
    return {
        "speaker": speaker,
        "text": "Sample line.",
        "speaker_gender": gender,
        "speaker_age_group": age,
        "speaker_ageless": False,
    }


def _distant_age_pairs():
    return st.sampled_from([
        (first, second)
        for first in KNOWN_AGES
        for second in KNOWN_AGES
        if traits.get_age_distance(first, second) >= traits.STATE_CHANGE_BANDS
    ])


def _arbitrary_trait_values():
    return st.one_of(
        st.sampled_from((*ALL_GENDERS, *ALL_AGES, "ancient", "FEMALE", "Young-Child", "ADULT", "", "   ")),
        st.text(max_size=16),
        st.none(),
        st.booleans(),
        st.integers(min_value=-10, max_value=100),
        st.lists(st.text(max_size=8), max_size=3),
        st.dictionaries(st.text(max_size=8), st.integers(min_value=0, max_value=3), max_size=2),
    )


def _malformed_script_entries():
    trait_val = _arbitrary_trait_values()
    speaker_val = st.one_of(
        st.sampled_from(("ALICE", "BOB", "NARRATOR", "", "   ", "\u200b")),
        st.none(),
        st.integers(min_value=0, max_value=5),
        st.lists(st.text(max_size=6), max_size=2),
    )
    entry_dict = st.dictionaries(
        keys=st.sampled_from(("speaker", "type", "text", "speaker_gender", "speaker_age_group", "speaker_ageless", "extra")),
        values=st.one_of(trait_val, speaker_val),
        max_size=6,
    )
    non_dict = st.one_of(
        st.none(),
        st.integers(min_value=-5, max_value=5),
        st.sampled_from(("speaker_gender", "speaker_age_group", "", "alice")),
        st.lists(st.sampled_from(("speaker_gender", "speaker_age_group", "x")), max_size=3),
    )
    return st.lists(st.one_of(entry_dict, non_dict), max_size=40)


class SpeakerTraitsPropertyTests(unittest.TestCase):
    @given(st.integers(0, 8), st.integers(0, 8), st.integers(1, 15))
    @example(3, 5, 10)
    def test_seeded_voice_drift_requires_sustained_distance_from_cast(self, anchor, now, count):
        previous = anchor + (now > anchor) - (now < anchor)
        lines = [_line("male", KNOWN_AGES[now]) for _ in range(count)]
        lines[0]["speaker_trait_seed"] = {"gender": "male", "age_group": KNOWN_AGES[previous],
                                          "voice_anchor_age": KNOWN_AGES[anchor]}
        self.assertEqual(count >= 10 and abs(now - anchor) >= 2, bool(traits.get_state_timeline(lines)))

    @given(st.lists(st.sampled_from(["outward", "inner_monologue", "alt_timeline", "telepathy", "dream_void"]),
                    min_size=1, max_size=35))
    @example(["outward", "inner_monologue", "outward"])
    def test_channel_evidence_partitions_exact_speaker_lines(self, channels):
        lines = [dict(_line("male", "adult"), voice_channel=c, text=str(i)) for i, c in enumerate(channels)]
        if set(channels) == {"outward"}:
            self.assertEqual({}, traits.get_persona_state_targets(lines))
            return
        targets = traits.get_persona_state_targets(lines)["KAI"]
        self.assertEqual(len(set(channels)), len(targets))
        for target in targets:
            expected = [str(i) for i, c in enumerate(channels) if c == target["voice_channel"]]
            self.assertEqual(expected, traits.get_state_spoken_lines(lines, target))

    def test_property_tests_use_the_shared_profile(self):
        import sys
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(
        initial_gender=st.sampled_from(ALL_GENDERS),
        target_gender=st.sampled_from(KNOWN_GENDERS),
        initial_age=st.sampled_from(KNOWN_AGES),
        noisy_ages=st.lists(st.sampled_from(ALL_AGES), min_size=traits.PERSIST_LINES, max_size=25),
    )
    @example(
        initial_gender="unknown",
        target_gender="male",
        initial_age="adult",
        noisy_ages=["adult"] * 9 + ["teen"],
    )
    @example(
        initial_gender="female",
        target_gender="male",
        initial_age="adult",
        noisy_ages=["adult"] * 9 + ["teen"],
    )
    def test_noisy_ages_never_block_gender_settling(
        self, initial_gender, target_gender, initial_age, noisy_ages
    ):
        opening = [_line(initial_gender, initial_age)] * traits.PERSIST_LINES
        later = [_line(target_gender, age) for age in noisy_ages]
        summary = traits.get_speaker_trait_summary(opening + later)
        self.assertIsNotNone(summary)
        self.assertEqual(target_gender, summary["current"]["gender"])

    @given(
        ages=_distant_age_pairs(),
        noisy_genders=st.lists(
            st.sampled_from(KNOWN_GENDERS),
            min_size=traits.PERSIST_LINES,
            max_size=25,
        ),
        unknown_age_positions=st.lists(
            st.integers(min_value=0, max_value=9), max_size=5
        ),
    )
    @example(
        ages=("child", "adult"),
        noisy_genders=["male", "female"] * 5,
        unknown_age_positions=[],
    )
    @example(
        ages=("child", "adult"),
        noisy_genders=["male"] * 10,
        unknown_age_positions=[8],
    )
    def test_noisy_genders_and_unknown_ages_never_block_age_settling(
        self, ages, noisy_genders, unknown_age_positions
    ):
        initial_age, target_age = ages
        opening = [_line("male", initial_age)] * traits.PERSIST_LINES
        later = []
        for idx, gender in enumerate(noisy_genders):
            later.append(_line(gender, target_age))
            if idx in unknown_age_positions:
                later.append(_line(gender, "unknown"))
        summary = traits.get_speaker_trait_summary(opening + later)
        self.assertIsNotNone(summary)
        self.assertEqual(target_age, summary["current"]["age_group"])

    @given(
        ages=_distant_age_pairs(),
        early_count=st.integers(min_value=5, max_value=traits.PERSIST_LINES - 1),
        later_count=st.integers(min_value=traits.PERSIST_LINES, max_value=20),
    )
    @example(ages=("child", "adult"), early_count=5, later_count=14)
    @example(ages=("child", "adult"), early_count=9, later_count=10)
    def test_early_time_skip_inside_initial_window_settles_at_transition(
        self, ages, early_count, later_count
    ):
        initial_age, target_age = ages
        lines = (
            [_line("male", initial_age, speaker="TOBY")] * early_count
            + [_line("male", target_age, speaker="TOBY")] * later_count
        )
        summary = traits.get_speaker_trait_summary(lines)
        timeline = traits.get_state_timeline(lines)
        self.assertEqual(target_age, summary["current"]["age_group"])
        self.assertIn("TOBY", timeline)
        self.assertEqual(
            [
                {"from_entry": 0, "gender": "male", "age_group": initial_age},
                {"from_entry": early_count, "gender": "male", "age_group": target_age},
            ],
            timeline["TOBY"],
        )

    @given(
        prev_gender=st.sampled_from((*ALL_GENDERS, "", None)),
        curr_gender=st.sampled_from((*ALL_GENDERS, "", None)),
        prev_age=st.sampled_from((*ALL_AGES, "", None)),
        curr_age=st.sampled_from((*ALL_AGES, "", None)),
    )
    @example(prev_gender="male", curr_gender="female", prev_age="unknown", curr_age="unknown")
    @example(prev_gender="male", curr_gender="female", prev_age="unknown", curr_age="adult")
    @example(prev_gender="male", curr_gender="female", prev_age="child", curr_age="unknown")
    @example(prev_gender="male", curr_gender="female", prev_age="child", curr_age="adult")
    def test_gender_reveal_hint_contract(self, prev_gender, curr_gender, prev_age, curr_age):
        previous = {"gender": prev_gender, "age_group": prev_age}
        current = {"gender": curr_gender, "age_group": curr_age}
        binary_flip = (
            prev_gender in {"male", "female"}
            and curr_gender in {"male", "female"}
            and prev_gender != curr_gender
        )
        both_ages_known = prev_age in KNOWN_AGES and curr_age in KNOWN_AGES
        large_age_jump = (
            both_ages_known
            and traits.get_age_distance(prev_age, curr_age) >= traits.STATE_CHANGE_BANDS
        )
        expected = binary_flip and not large_age_jump
        self.assertEqual(expected, traits.is_possible_gender_reveal(previous, current))

    @given(
        runs=st.lists(
            st.tuples(
                st.sampled_from(ALL_GENDERS),
                st.sampled_from(ALL_AGES),
                st.integers(min_value=1, max_value=15),
            ),
            min_size=1,
            max_size=16,
        )
    )
    @example(runs=[("female", "child", 20), ("male", "child", 3), ("male", "adult", 20)])
    @example(runs=[("male", "young_adult", 20), ("male", "child", 5), ("female", "child", 5), ("female", "adult", 5), ("male", "adult", 20)])
    def test_settled_states_never_have_short_middle_or_one_band_age_jump(self, runs):
        lines = [_line(gender, age) for gender, age, count in runs for _ in range(count)]
        known = [index for index, entry in enumerate(lines)
                 if (entry["speaker_gender"], entry["speaker_age_group"]) != ("unknown", "unknown")]
        pos = {index: number for number, index in enumerate(known)}
        states = traits._get_settled_states(lines)
        for number in range(1, len(states) - 1):
            _, start = states[number]
            _, following = states[number + 1]
            self.assertGreaterEqual(pos[following] - pos[start], traits.PERSIST_LINES)
        for ((g1, a1), _), ((g2, a2), _) in zip(states[:-1], states[1:], strict=True):
            if g1 == g2 and a1 in KNOWN_AGES and a2 in KNOWN_AGES:
                self.assertGreaterEqual(traits.get_age_distance(a1, a2), traits.STATE_CHANGE_BANDS)

    @given(entries=_malformed_script_entries())
    @example(entries=[{"speaker": "ALICE", "speaker_gender": "female"}])
    @example(entries=(
        [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}] * traits.PERSIST_LINES
        + [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "ancient"}] * traits.PERSIST_LINES
    ))
    @example(entries=[{"speaker": "ALICE", "speaker_age_group": "adult"}])
    @example(entries=[
        None, 123, "speaker_gender", ["speaker_gender"],
        {"speaker": "ALICE", "speaker_gender": ["female"], "speaker_age_group": {"x": 1}},
    ])
    @example(entries=[{"speaker": "ALICE", "speaker_gender": ["female"], "speaker_age_group": "adult"}])
    @example(entries=(
        [{"speaker": "ALICE", "speaker_gender": "female", "speaker_age_group": "child"}] * traits.PERSIST_LINES
        + [{"speaker": "ALICE", "speaker_age_group": "adult"}] * traits.PERSIST_LINES
    ))
    def test_malformed_entries_never_crash_summary_timeline_or_established_traits(self, entries):
        summary = traits.get_speaker_trait_summary(entries)
        expected_traited = sum(1 for entry in entries if isinstance(entry, dict) and "speaker_gender" in entry)
        if expected_traited == 0:
            self.assertIsNone(summary)
        else:
            self.assertIsNotNone(summary)
            self.assertEqual(expected_traited, summary["lines"])
            self.assertIsInstance(summary["gender"], str)
            self.assertTrue(summary["gender"])
            self.assertIn(summary["age_group"], ALL_AGES)
            self.assertIsInstance(summary["current"]["gender"], str)
            self.assertTrue(summary["current"]["gender"])
            self.assertIn(summary["current"]["age_group"], ALL_AGES)
            for state in summary["states"]:
                self.assertIsInstance(state["gender"], str)
                self.assertTrue(state["gender"])
                self.assertIn(state["age_group"], ALL_AGES)

        timeline = traits.get_state_timeline(entries)
        self.assertIsInstance(timeline, dict)
        for speaker, rows in timeline.items():
            self.assertIsInstance(speaker, str)
            self.assertGreater(len(rows), 1)
            for row in rows:
                self.assertGreaterEqual(row["from_entry"], 0)
                self.assertLess(row["from_entry"], len(entries))
                self.assertIsInstance(row["gender"], str)
                self.assertTrue(row["gender"])
                self.assertIn(row["age_group"], ALL_AGES)

        established = traits.get_established_traits(entries)
        self.assertIsInstance(established, dict)
        for speaker, label in established.items():
            self.assertIsInstance(speaker, str)
            self.assertIsInstance(label, str)

    @given(
        first=_arbitrary_trait_values(),
        second=_arbitrary_trait_values(),
        prev_gender=_arbitrary_trait_values(),
        curr_gender=_arbitrary_trait_values(),
    )
    @example(first="ancient", second="adult", prev_gender=["male"], curr_gender="female")
    @example(first=None, second=[], prev_gender=123, curr_gender={})
    def test_arbitrary_values_never_crash_normalizers_distance_or_reveal(
        self, first, second, prev_gender, curr_gender
    ):
        self.assertIn(traits.get_normalized_gender(first), ALL_GENDERS)
        self.assertIn(traits.get_normalized_age_group(first), ALL_AGES)
        self.assertIn(traits.get_library_age_group(first), ALL_AGES)
        distance = traits.get_age_distance(first, second)
        self.assertIsInstance(distance, int)
        self.assertGreaterEqual(distance, 0)
        self.assertEqual(distance, traits.get_age_distance(second, first))
        reveal = traits.is_possible_gender_reveal(
            {"gender": prev_gender, "age_group": first},
            {"gender": curr_gender, "age_group": second},
        )
        self.assertIsInstance(reveal, bool)
        parsed = traits.get_traits_from_answer({"gender": prev_gender, "age_group": first, "ageless": second})
        self.assertIn(parsed["speaker_gender"], ALL_GENDERS)
        self.assertIn(parsed["speaker_age_group"], ALL_AGES)
        self.assertIsInstance(parsed["speaker_ageless"], bool)


if __name__ == "__main__":
    unittest.main()
