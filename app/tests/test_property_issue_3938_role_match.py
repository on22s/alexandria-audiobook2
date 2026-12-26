"""Property-based tests for #3938 monotonic token-order role matching.

Deterministic and bounded for CI via `tests/hypothesis_profile.py`.
Synthetic text only (Rule 27).
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import pass_quality as pq


SHARED_PHRASES = (
    "Wait here.",
    "She waited.",
    "Move on.",
    "Stay calm.",
    "Look back.",
    "Hold on.",
)

STYLES = (("“", "”"), ('"', '"'), ("«", "»"), ("「", "」"))


def _build_chunk(turns, style, trailing_unclosed=False):
    opener, closer = style
    parts = []
    truth = []
    for role, phrase, extra in turns:
        text = f"{phrase} {extra}".strip() if extra else phrase
        if role == "SPOKEN":
            parts.append(f"{opener}{text}{closer}")
            truth.append({"type": "SPOKEN", "text": text})
        else:
            parts.append(text)
            truth.append({"type": "NARRATOR", "text": text})
    if trailing_unclosed:
        parts.append(f"{opener}Still talking quietly.")
        truth.append({"type": "SPOKEN", "text": "Still talking quietly."})
    return "\n\n".join(parts), truth


def _turns_strategy():
    turn = st.tuples(
        st.sampled_from(("SPOKEN", "NARRATOR")),
        st.sampled_from(SHARED_PHRASES),
        st.sampled_from(("", "Clara said.", "Arthur paused.", "by the gate.")),
    )
    return st.lists(turn, min_size=2, max_size=6).filter(
        lambda items: any(role == "SPOKEN" for role, _, _ in items)
        and any(role == "NARRATOR" for role, _, _ in items)
    )


class MonotonicRoleMatchPropertyTests(unittest.TestCase):
    @example(
        turns=[
            ("SPOKEN", "Wait here.", ""),
            ("NARRATOR", "Clara said.", "She told him to wait here."),
            ("SPOKEN", "Move on.", ""),
            ("NARRATOR", "Arthur said.", ""),
        ],
        flip_index=0,
        style=("“", "”"),
        trailing_unclosed=False,
    )
    @example(
        turns=[
            ("SPOKEN", "She waited.", "by the gate."),
            ("NARRATOR", "Clara said.", ""),
            ("NARRATOR", "She waited.", ""),
            ("SPOKEN", "Move on.", ""),
            ("NARRATOR", "Arthur said.", ""),
        ],
        flip_index=2,
        style=("“", "”"),
        trailing_unclosed=False,
    )
    @example(
        turns=[
            ("SPOKEN", "Wait here.", ""),
            ("NARRATOR", "Clara said.", "She told him to wait here."),
            ("SPOKEN", "Move on.", ""),
            ("NARRATOR", "Arthur said.", ""),
        ],
        flip_index=0,
        style=("“", "”"),
        trailing_unclosed=True,
    )
    @example(
        turns=[
            ("SPOKEN", "She waited.", "by the gate."),
            ("NARRATOR", "Clara said.", ""),
            ("NARRATOR", "She waited.", ""),
            ("SPOKEN", "Move on.", ""),
            ("NARRATOR", "Arthur said.", ""),
        ],
        flip_index=2,
        style=("“", "”"),
        trailing_unclosed=True,
    )
    @given(
        turns=_turns_strategy(),
        flip_index=st.integers(min_value=0, max_value=5),
        style=st.sampled_from(STYLES),
        trailing_unclosed=st.booleans(),
    )
    def test_valid_truth_passes_and_single_role_flip_always_fails(
        self, turns, flip_index, style, trailing_unclosed
    ):
        source, truth = _build_chunk(turns, style, trailing_unclosed=trailing_unclosed)
        auto = trailing_unclosed
        analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
        if auto and analysis.get("auto_quote_spans"):
            # Only test the _quote_region_findings fallback path when auto_quote_spans is absent.
            return
        good = pq.validate_segment_quality(source, truth, quote_analysis=analysis, auto_quote_roles=auto)
        self.assertTrue(good["passed"], (source, truth, good["findings"]))

        idx = flip_index % len(turns)
        flipped = [dict(row) for row in truth]
        flipped[idx]["type"] = "NARRATOR" if flipped[idx]["type"] == "SPOKEN" else "SPOKEN"
        bad = pq.validate_segment_quality(source, flipped, quote_analysis=analysis, auto_quote_roles=auto)
        self.assertFalse(bad["passed"], (source, flipped, bad))
        self.assertIn(
            "quote_region_misclassified",
            [finding["code"] for finding in bad["findings"]],
            (source, flipped, bad["findings"]),
        )

    @example(
        phrase="Wait here.",
        repeats=3,
        style=("“", "”"),
    )
    @given(
        phrase=st.sampled_from(SHARED_PHRASES),
        repeats=st.integers(min_value=2, max_value=5),
        style=st.sampled_from(STYLES),
    )
    def test_repeated_alternating_turns_accept_truth_and_reject_any_flip(self, phrase, repeats, style):
        opener, closer = style
        parts = []
        truth = []
        for idx in range(repeats):
            if idx % 2 == 0:
                parts.append(f"{opener}{phrase}{closer}")
                truth.append({"type": "SPOKEN", "text": phrase})
            else:
                parts.append(phrase)
                truth.append({"type": "NARRATOR", "text": phrase})
        source = "\n\n".join(parts)
        analysis = pq.analyze_outer_quote_regions(source)
        good = pq.validate_segment_quality(source, truth, quote_analysis=analysis)
        self.assertTrue(good["passed"], (source, good["findings"]))
        for idx in range(len(truth)):
            flipped = [dict(row) for row in truth]
            flipped[idx]["type"] = "NARRATOR" if flipped[idx]["type"] == "SPOKEN" else "SPOKEN"
            bad = pq.validate_segment_quality(source, flipped, quote_analysis=analysis)
            self.assertFalse(bad["passed"], (source, idx, flipped))
            self.assertIn(
                "quote_region_misclassified",
                [finding["code"] for finding in bad["findings"]],
            )

    @example(phrase="Stay here.", single_first=False, trailing_unclosed=False)
    @given(phrase=st.sampled_from(SHARED_PHRASES), single_first=st.booleans(), trailing_unclosed=st.booleans())
    def test_tagged_mixed_quote_keeps_its_role_across_multiple_rows(self, phrase, single_first, trailing_unclosed):
        first, rest = phrase.split(" ", 1)
        speech = (f"“{phrase}” Mira said.", [{"type": "SPOKEN", "text": phrase},
                                            {"type": "NARRATOR", "text": "Mira said."}])
        tagged = (f"‘{phrase}’ Tom said.", [{"type": "SPOKEN", "text": first},
                                          {"type": "SPOKEN", "text": rest},
                                          {"type": "NARRATOR", "text": "Tom said."}])
        turns = (tagged, speech) if single_first else (speech, tagged)
        source = " ".join(text for text, _ in turns)
        rows = [row for _, parts in turns for row in parts]
        if trailing_unclosed:
            source += "\n\n“Still talking."
            rows.append({"type": "SPOKEN", "text": "Still talking."})
        analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=trailing_unclosed)
        good = pq.validate_segment_quality(source, rows, quote_analysis=analysis, auto_quote_roles=trailing_unclosed)
        self.assertTrue(good["passed"], (source, good["findings"]))
        start = 0 if single_first else len(speech[1])
        for index in (start, start + 1):
            flipped = [*rows[:index], dict(rows[index], type="NARRATOR"), *rows[index + 1:]]
            bad = pq.validate_segment_quality(source, flipped, quote_analysis=analysis, auto_quote_roles=trailing_unclosed)
            self.assertFalse(bad["passed"], (source, index, bad["findings"]))


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
