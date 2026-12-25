"""Property rules for comma-adjunct matching parity and linear latency (#4160).

Deterministic and bounded for CI via ``tests/hypothesis_profile.py``.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
from tests import hypothesis_profile
from tests.test_pass_quality_comma_adjunct import (
    LEGACY_COMMA_ADJUNCT_RE,
    LEGACY_LEADING_COMMA_ADJUNCT_RE,
    WHITESPACE_UNITS,
    best_elapsed_seconds,
    find_comma_adjunct_span,
    strip_leading_comma_adjunct,
)


class CommaAdjunctPropertyTests(unittest.TestCase):
    """Property checks for exact parity and bounded linear latency."""

    @given(text=st.text(alphabet=", \t\n\r\u00a0\u2003\u3000ab", max_size=24))
    @example(text=", after the bell,")
    @example(text=",  ,")
    @example(text=",a,,b,")
    @example(text=",,a,")
    @example(text=",\t\n\u00a0a\u3000, \nrest")
    @example(text="," + " " * 20 + "x")
    def test_patterns_match_linear_reference_and_legacy_forms(self, text):
        expected_span = find_comma_adjunct_span(text)
        actual_match = pq._COMMA_ADJUNCT_RE.search(text)
        legacy_match = LEGACY_COMMA_ADJUNCT_RE.search(text)
        self.assertEqual(expected_span, actual_match.span() if actual_match else None)
        self.assertEqual(expected_span, legacy_match.span() if legacy_match else None)

        expected_stripped = strip_leading_comma_adjunct(text)
        self.assertEqual(expected_stripped, pq._LEADING_COMMA_ADJUNCT_RE.sub("", text))
        self.assertEqual(expected_stripped, LEGACY_LEADING_COMMA_ADJUNCT_RE.sub("", text))

    @given(
        ws=st.sampled_from(WHITESPACE_UNITS),
        count=st.integers(min_value=200, max_value=450),
        tail=st.sampled_from(("the word Beta", "the shift clerk Nadia")),
    )
    @example(ws=" ", count=450, tail="the word Beta")
    @example(ws=" ", count=450, tail="the shift clerk Nadia")
    def test_unclosed_comma_whitespace_runs_stay_fast_for_both_sites(self, ws, count, tail):
        lead_in = "The sign," + ws * count + tail
        self.assertEqual(lead_in, pq._collapse_lead_in_adjuncts(lead_in))
        elapsed_lead = best_elapsed_seconds(pq._collapse_lead_in_adjuncts, lead_in, runs=3)
        self.assertLess(elapsed_lead, 0.15, f"site 1 took {elapsed_lead:.3f}s for count={count}")

        clause = f"The director confirmed that,{ws * count}{tail} would voice the next question"
        self.assertIsNotNone(pq._evaluate_single_clause_quote_source(clause, clause))
        elapsed_clause = best_elapsed_seconds(
            lambda text: pq._evaluate_single_clause_quote_source(text, text),
            clause,
            runs=3,
        )
        self.assertLess(elapsed_clause, 0.15, f"site 2 took {elapsed_clause:.3f}s for count={count}")


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
