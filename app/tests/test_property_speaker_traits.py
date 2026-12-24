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


class SpeakerTraitsPropertyTests(unittest.TestCase):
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
        for (g1, a1), (g2, a2) in zip((s for s, _ in states), (s for s, _ in states[1:])):
            if g1 == g2 and a1 in KNOWN_AGES and a2 in KNOWN_AGES:
                self.assertGreaterEqual(traits.get_age_distance(a1, a2), traits.STATE_CHANGE_BANDS)


if __name__ == "__main__":
    unittest.main()
