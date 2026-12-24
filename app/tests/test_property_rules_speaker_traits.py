"""Hypothesis rules for speaker traits and voice-state timelines (R08-R12, #3902, #3903).

All inputs are synthetic and built from ``tests.property_rules_pools``. Bounded
and deterministic in CI via ``tests.hypothesis_profile``.
"""
import copy
import sys
import unittest

from hypothesis import example, given, strategies as st

import speaker_identity as si
import speaker_traits as traits
from tests import hypothesis_profile
from tests.property_rules_pools import FULL_NAMES, WORDS, known_bug

GENDERS = ("male", "female", "genderless", "unknown")
KNOWN_GENDERS = ("male", "female", "genderless")
AGE_GROUPS = (
    "infant", "toddler", "young_child", "child", "teen",
    "young_adult", "adult", "middle_aged", "elderly", "unknown",
)
KNOWN_AGES = (
    "infant", "toddler", "young_child", "child", "teen",
    "young_adult", "adult", "middle_aged", "elderly",
)
UNANCHORED_AGES = ("infant", "toddler", "young_child", "child")
ANCHORED_AGES = ("teen", "young_adult", "adult", "middle_aged", "elderly")
PERSIST_LINES = 10
STATE_CHANGE_BANDS = 2

GENDERS_ST = st.sampled_from(GENDERS)
KNOWN_GENDERS_ST = st.sampled_from(KNOWN_GENDERS)
AGES_ST = st.sampled_from(AGE_GROUPS)
KNOWN_AGES_ST = st.sampled_from(KNOWN_AGES)
NARRATOR_NAMES_ST = st.sampled_from(["NARRATOR", "Narrator", "Narration"])
NAME_ST = st.sampled_from(FULL_NAMES)
WORD_ST = st.sampled_from(WORDS)


@st.composite
def multi_state_script(draw, min_states=1):
    """Build a script where a drawn speaker has 1-3 settled states plus narration and another speaker."""
    pair = draw(st.lists(NAME_ST, min_size=2, max_size=2, unique=True))
    target, other = pair[0], pair[1]
    if draw(st.booleans()):
        target = target.upper()
    if draw(st.booleans()):
        other = other.upper()
    num_states = draw(st.integers(min_states, 3))
    states = []
    g0 = draw(KNOWN_GENDERS_ST)
    a0 = draw(KNOWN_AGES_ST)
    states.append((g0, a0))
    for _ in range(num_states - 1):
        prev_g, prev_a = states[-1]
        if draw(st.booleans()):
            next_g = draw(st.sampled_from([g for g in KNOWN_GENDERS if g != prev_g]))
            next_a = prev_a
        else:
            pi = KNOWN_AGES.index(prev_a)
            far = [a for i, a in enumerate(KNOWN_AGES) if abs(i - pi) >= STATE_CHANGE_BANDS]
            next_g = prev_g
            next_a = draw(st.sampled_from(far))
        states.append((next_g, next_a))

    script = []
    line_id = 0
    for s_idx, (g, a) in enumerate(states):
        count = draw(st.integers(PERSIST_LINES, PERSIST_LINES + 2))
        for j in range(count):
            w1, w2 = draw(WORD_ST), draw(WORD_ST)
            if draw(st.integers(0, 3)) == 0:
                for _ in range(draw(st.integers(1, 3))):
                    nw = draw(WORD_ST)
                    script.append({
                        "speaker": draw(NARRATOR_NAMES_ST),
                        "text": f"Narration {nw} {line_id}.",
                    })
                    line_id += 1
            if draw(st.integers(0, 4)) == 0:
                ow = draw(WORD_ST)
                script.append({
                    "speaker": other,
                    "speaker_gender": draw(GENDERS_ST),
                    "speaker_age_group": draw(AGES_ST),
                    "text": f"Other {ow} {line_id}.",
                })
                line_id += 1
            script.append({
                "speaker": target,
                "speaker_gender": g,
                "speaker_age_group": a,
                "speaker_ageless": False,
                "text": f"Target {w1} {w2} {s_idx}_{j}_{line_id}.",
            })
            line_id += 1
    if draw(st.booleans()):
        script.append({"speaker": "NARRATOR", "text": f"Ending {draw(WORD_ST)} {line_id}."})
    return target, other, num_states, script


@st.composite
def established_trait_cases(draw):
    """Draw two distinct speakers and rows split ~50/50 between settled and unsettled."""
    pair = draw(st.lists(NAME_ST, min_size=2, max_size=2, unique=True))
    sp_a, sp_b = pair[0], pair[1]
    variant_style = draw(st.sampled_from(["upper", "lower", "title", "padded"]))
    if variant_style == "upper":
        sp_a_var = sp_a.upper()
    elif variant_style == "lower":
        sp_a_var = sp_a.lower()
    elif variant_style == "title":
        sp_a_var = sp_a
    else:
        sp_a_var = f"  {sp_a.lower()}  "

    want_unsettled = draw(st.booleans())
    if want_unsettled:
        unsettled_ages = ("unknown",) + UNANCHORED_AGES
        rows = draw(st.lists(
            st.tuples(st.just("unknown"), st.sampled_from(unsettled_ages), st.just(False)),
            min_size=1, max_size=8,
        ))
    else:
        g = draw(KNOWN_GENDERS_ST)
        a = draw(st.sampled_from(ANCHORED_AGES))
        ag = draw(st.booleans())
        n = draw(st.integers(3, 8))
        rows = [(g, a, ag) for _ in range(n)]
        if draw(st.booleans()):
            rows.append((draw(GENDERS_ST), draw(AGES_ST), draw(st.booleans())))
    return sp_a.upper(), sp_a_var, sp_b.upper(), rows, want_unsettled


class SpeakerTraitsRuleTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(7, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(multi_state_script())
    def test_r08_segment_sha256_sensitivity_and_isolation(self, case):
        """If this breaks, a character's voice-state persona fails to update when their lines change or churns when another character changes.

        Promise: app/speaker_traits.py (`get_segment_sha256`).
        """
        target, other, _num_states, script = case
        n = len(script)
        start = n // 4
        end = max(start + 1, (3 * n) // 4)
        base = traits.get_segment_sha256(script, target, start, end)

        own_in = [i for i in range(start, end) if script[i]["speaker"] == target]
        narr_in = [i for i in range(start, end) if script[i]["speaker"].upper() in ("NARRATOR", "NARRATION")]
        other_in = [i for i in range(start, end) if script[i]["speaker"] == other]
        outside = [i for i in range(n) if i < start or i >= end]

        for i in range(n):
            edited = copy.deepcopy(script)
            edited[i]["text"] += " EDITED"
            check = self.assertNotEqual if i in own_in or i in narr_in else self.assertEqual
            check(base, traits.get_segment_sha256(edited, target, start, end), (i, start, end))
        self.assertEqual(set(range(n)), {*own_in, *narr_in, *other_in, *outside})
        moved = [script[-1], *script]
        self.assertNotEqual(base, traits.get_segment_sha256(moved, target, start + 1, end + 1))

    @given(multi_state_script())
    def test_r09_persona_state_targets_partition_and_preserve_spoken_lines(self, case):
        """If this breaks, a character who ages or changes state loses spoken lines or has overlapping voice-state spans.

        Promise: app/speaker_traits.py (`get_persona_state_targets`, `get_state_spoken_lines`, `get_segment_sha256`).
        """
        target, _other, num_states, script = case
        targets_by_speaker = traits.get_persona_state_targets(script)
        if num_states == 1:
            self.assertNotIn(target, targets_by_speaker)
            return
        self.assertIn(target, targets_by_speaker)
        tlist = targets_by_speaker[target]
        self.assertEqual(num_states, len(tlist))
        self.assertEqual(0, tlist[0]["segment_start"])
        self.assertEqual(len(script), tlist[-1]["segment_end"])
        for prev, curr in zip(tlist, tlist[1:], strict=False):
            self.assertEqual(prev["segment_end"], curr["segment_start"])
            self.assertLess(prev["from_entry"], curr["from_entry"])
        own = [i for i, e in enumerate(script) if e["speaker"] == target]
        traits_of = [(script[i]["speaker_gender"], script[i]["speaker_age_group"]) for i in own]
        first_lines = [own[k] for k in range(1, len(own)) if traits_of[k] != traits_of[k - 1]]
        self.assertEqual(first_lines, [t["from_entry"] for t in tlist[1:]])
        reconstructed = []
        for t in tlist:
            self.assertEqual(
                t["segment_sha256"],
                traits.get_segment_sha256(script, target, t["segment_start"], t["segment_end"]),
            )
            reconstructed.extend(traits.get_state_spoken_lines(script, t))
        expected = [e["text"] for e in script if e["speaker"] == target]
        self.assertEqual(expected, reconstructed)

    @given(multi_state_script(min_states=2), st.integers(0, 3), st.integers(0, 3))
    def test_r10_persona_state_entries_exact_speaker_and_window_monotonicity(self, case, w_a, w_b):
        """If this breaks, a character's voice persona is designed from another character's dialogue or drops nearby narration cues.

        Promise: app/speaker_traits.py (`get_persona_state_entries`).
        """
        target, other, _num_states, script = case
        targets = traits.get_persona_state_targets(script).get(target, [])
        self.assertTrue(len(targets) >= 2)
        t = targets[0]
        w_small, w_large = sorted((w_a, w_b))

        e_small = traits.get_persona_state_entries(script, t, narration_window=w_small)
        e_large = traits.get_persona_state_entries(script, t, narration_window=w_large)
        e_all = traits.get_persona_state_entries(script, t, narration_window=None)

        def _split_indices(entries):
            idxs = [e["_source_entry_index"] for e in entries]
            self.assertEqual(sorted(set(idxs)), idxs)
            own = {e["_source_entry_index"] for e in entries if e["speaker"] == target}
            narr = {
                e["_source_entry_index"] for e in entries
                if e["speaker"].upper() in ("NARRATOR", "NARRATION")
            }
            foreign = {e["_source_entry_index"] for e in entries if e["speaker"] == other}
            self.assertEqual(set(), foreign)
            return own, narr

        own_s, narr_s = _split_indices(e_small)
        own_l, narr_l = _split_indices(e_large)
        own_a, narr_a = _split_indices(e_all)

        expected_own = {
            i for i in range(t["segment_start"], t["segment_end"])
            if script[i]["speaker"] == target
        }
        self.assertEqual(expected_own, own_s)
        self.assertEqual(expected_own, own_l)
        self.assertEqual(expected_own, own_a)
        in_segment = {
            i for i in range(t["segment_start"], t["segment_end"])
            if script[i]["speaker"].upper() in ("NARRATOR", "NARRATION")
        }
        self.assertEqual(in_segment, narr_a)
        for window, got in ((w_small, narr_s), (w_large, narr_l)):
            near = {i + step for i in expected_own for step in range(-window, window + 1)}
            self.assertEqual(in_segment & near, got, window)

    @given(multi_state_script(min_states=2))
    def test_r11_persona_state_chunk_indices_speaker_order_and_merged_boundary_refusal(self, case):
        """If this breaks, a character's voice-state switch lands on the wrong chunk or on another character's line.

        Promise: app/speaker_traits.py (`get_persona_state_chunk_indices`).
        """
        target, _other, _num_states, base_script = case
        for mode in ("exact", "merge_within", "merge_across", "repeated_text"):
            script = copy.deepcopy(base_script)
            if mode == "repeated_text":
                for e in script:
                    if e["speaker"] == target:
                        e["text"] = "Yes."
            targets = traits.get_persona_state_targets(script)[target]
            boundary = targets[1]["from_entry"]

            target_indices = [i for i, e in enumerate(script) if e["speaker"] == target]
            b_pos = target_indices.index(boundary)

            chunks = []
            if mode == "merge_across" and b_pos > 0:
                prev_i = target_indices[b_pos - 1]
                for i, e in enumerate(script):
                    if i == prev_i:
                        chunks.append({"speaker": target, "text": e["text"] + " " + script[boundary]["text"]})
                    elif i == boundary:
                        continue
                    else:
                        chunks.append({"speaker": e["speaker"], "text": e["text"]})
            elif mode == "merge_within" and b_pos >= 2:
                i0, i1 = target_indices[0], target_indices[1]
                for i, e in enumerate(script):
                    if i == i0:
                        chunks.append({"speaker": target, "text": e["text"] + " " + script[i1]["text"]})
                    elif i == i1:
                        continue
                    else:
                        chunks.append({"speaker": e["speaker"], "text": e["text"]})
            else:
                chunks = [{"speaker": e["speaker"], "text": e["text"]} for e in script]

            mapping = traits.get_persona_state_chunk_indices(script, chunks, target)
            prev_ci = -1
            for t in targets:
                fe = t["from_entry"]
                if fe in mapping:
                    ci = mapping[fe]
                    self.assertEqual(target, chunks[ci]["speaker"])
                    self.assertGreaterEqual(ci, prev_ci)
                    prev_ci = ci
            if mode == "merge_across" and b_pos > 0:
                self.assertNotIn(boundary, mapping)
            else:
                for t in targets:
                    self.assertIn(t["from_entry"], mapping)

    @given(established_trait_cases(), KNOWN_AGES_ST, KNOWN_AGES_ST, KNOWN_AGES_ST)
    def test_r12_established_traits_and_age_distance_metric(self, case, a1, a2, a3):
        """If this breaks, settled character traits drift across batches or age-band switches become asymmetric.

        Promise: app/speaker_traits.py (`get_established_traits`, `get_age_distance`).
        """
        sp_a, sp_a_var, sp_b, rows, want_unsettled = case
        base_entries = [
            {"speaker": sp_a, "text": f"Base {i}.", "speaker_gender": g, "speaker_age_group": a, "speaker_ageless": ag}
            for i, (g, a, ag) in enumerate(rows)
        ]
        # Production runs stabilize_speaker_identities before get_established_traits.
        var_entries = si.stabilize_speaker_identities(
            [
                {"speaker": sp_a_var, "text": f"Var {i}.", "speaker_gender": g, "speaker_age_group": a, "speaker_ageless": ag}
                for i, (g, a, ag) in enumerate(rows)
            ],
            established_speakers=[sp_a],
        )["entries"]
        interleaved = []
        for idx, e in enumerate(base_entries):
            interleaved.append(e)
            if idx % 2 == 0:
                interleaved.append({
                    "speaker": sp_b,
                    "text": f"Other {idx}.",
                    "speaker_gender": "male",
                    "speaker_age_group": "elderly",
                    "speaker_ageless": True,
                })

        t_base = traits.get_established_traits(base_entries)
        t_var = traits.get_established_traits(var_entries)
        t_inter = traits.get_established_traits(interleaved)
        is_settled = sp_a in t_base
        self.assertEqual(not want_unsettled, is_settled)
        if is_settled:
            self.assertEqual(any(ageless for _g, _a, ageless in rows), "ageless" in t_base[sp_a], (rows, t_base[sp_a]))
        self.assertEqual(t_base.get(sp_a), t_var.get(sp_a))
        self.assertEqual(t_base.get(sp_a), t_inter.get(sp_a))

        self.assertEqual(0, traits.get_age_distance(a1, a1))
        d12 = traits.get_age_distance(a1, a2)
        d21 = traits.get_age_distance(a2, a1)
        d23 = traits.get_age_distance(a2, a3)
        d13 = traits.get_age_distance(a1, a3)
        self.assertEqual(d12, d21)
        self.assertLessEqual(d13, d12 + d23)
        self.assertEqual(0, traits.get_age_distance("unknown", a1))
        self.assertEqual(0, traits.get_age_distance(a1, "unknown"))

    @known_bug("!= 'unknown'")  # Open bug #3902 (fixed on fix/traits-and-editor): one stray age label resets gender settling
    @given(NAME_ST, KNOWN_GENDERS_ST, st.integers(2, 3))
    @example("Clara Vance", "female", 2)
    def test_issue_3902_stray_age_does_not_prevent_gender_settling(self, name, gender, cycles):
        """If this breaks, one stray age tag in every ten lines keeps a character's settled gender unknown or out of date (#3902).

        Promise: app/speaker_traits.py (`get_speaker_trait_summary`).
        """
        speaker = name.upper()
        opening = [
            {"speaker": speaker, "text": f"Open {i}.", "speaker_gender": "unknown", "speaker_age_group": "adult", "speaker_ageless": False}
            for i in range(PERSIST_LINES)
        ]
        later = []
        for c in range(cycles):
            for i in range(9):
                later.append({
                    "speaker": speaker, "text": f"Line {c}_{i}.",
                    "speaker_gender": gender, "speaker_age_group": "adult", "speaker_ageless": False,
                })
            later.append({
                "speaker": speaker, "text": f"Stray {c}.",
                "speaker_gender": gender, "speaker_age_group": "child", "speaker_ageless": False,
            })
        summary = traits.get_speaker_trait_summary(opening + later)
        self.assertIsNotNone(summary)
        self.assertEqual(gender, summary["current"]["gender"])

    @known_bug('not found in {}')  # Open bug #3903 (fixed on fix/traits-and-editor): early age jump missed inside first 10 lines
    @given(NAME_ST, KNOWN_GENDERS_ST, st.integers(5, 9))
    @example("Tobias Bramwell", "male", 9)
    def test_issue_3903_early_growth_transition_is_detected(self, name, gender, child_lines):
        """If this breaks, a character who grows up within their first ten lines keeps the child voice for the whole book (#3903).

        Promise: app/speaker_traits.py (`get_state_timeline`).
        """
        speaker = name.upper()
        entries = [
            {"speaker": speaker, "text": f"Child {i}.", "speaker_gender": gender, "speaker_age_group": "child", "speaker_ageless": False}
            for i in range(child_lines)
        ] + [
            {"speaker": speaker, "text": f"Adult {i}.", "speaker_gender": gender, "speaker_age_group": "adult", "speaker_ageless": False}
            for i in range(10)
        ]
        timeline = traits.get_state_timeline(entries)
        self.assertIn(speaker, timeline)
        self.assertEqual(2, len(timeline[speaker]))
        self.assertEqual("child", timeline[speaker][0]["age_group"])
        self.assertEqual("adult", timeline[speaker][1]["age_group"])


if __name__ == "__main__":
    unittest.main()
