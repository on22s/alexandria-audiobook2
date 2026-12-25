"""Linear-time and behavioral-parity regression tests for comma-adjunct regexes (#4160).

Both ``_COMMA_ADJUNCT_RE`` and ``_LEADING_COMMA_ADJUNCT_RE`` in ``pass_quality``
used ``(?:,\\s*[^,]+\\s*)+,``, where ``[^,]`` already matches whitespace and
triggered cubic ``O(n^3)`` backtracking on an unclosed comma followed by spaces.
These tests verify exact match parity against a linear reference and the legacy
patterns on short inputs, plus linear scaling up to 4,000 spaces through both
regexes, their helper callers, and ``analyze_outer_quote_regions``.
"""
import itertools
import re
import time
import unittest

import pass_quality as pq


LEGACY_COMMA_ADJUNCT_RE = re.compile(r"(?:,\s*[^,]+\s*)+,")
LEGACY_LEADING_COMMA_ADJUNCT_RE = re.compile(r"^(?:,\s*[^,]+\s*)+,\s*")
WHITESPACE_UNITS = (" ", "\t", "\n", "\u00a0", "\u3000")


def find_comma_adjunct_span(text: str) -> tuple[int, int] | None:
    """Linear reference for ``(?:,[^,]+)+,``: earliest maximal non-empty comma chain."""
    length = len(text)
    index = 0
    while index < length:
        if text[index] != ",":
            index += 1
            continue
        pos = index
        end = None
        while pos + 1 < length and text[pos + 1] != ",":
            next_comma = text.find(",", pos + 1)
            if next_comma == -1:
                break
            end = next_comma + 1
            pos = next_comma
        if end is not None:
            return (index, end)
        index += 1
    return None


def strip_leading_comma_adjunct(text: str) -> str:
    """Linear reference for ``^(?:,[^,]+)+,\\s*`` substitution at string start."""
    span = find_comma_adjunct_span(text)
    if span is None or span[0] != 0:
        return text
    end = span[1]
    while end < len(text) and text[end].isspace():
        end += 1
    return text[end:]


def best_elapsed_seconds(call, arg, *, runs: int = 5) -> float:
    """Return the shortest elapsed time across up to ``runs`` calls."""
    best = None
    spent = 0.0
    for _ in range(runs):
        start = time.perf_counter()
        call(arg)
        took = time.perf_counter() - start
        best = took if best is None else min(best, took)
        spent += took
        if spent > 0.05:
            break
    assert best is not None
    return best


class CommaAdjunctParityTests(unittest.TestCase):
    """Exact behavioral parity across normal, edge, and non-matching inputs."""

    def test_regex_parity_across_edge_comma_adjunct_cases(self):
        samples = (
            "",
            "no commas here",
            ",",
            ",,",
            ",,,",
            ",a",
            "a,",
            ",a,",
            ", after the bell,",
            ",   after the bell   ,",
            ",  ,",
            ",\t\n ,",
            ", after the bell, in the foyer,",
            ",a, b, c, trailing",
            "prefix, after the bell, suffix",
            ",a,,b,",
            ",,a,",
            ",\u00a0after\u2003the\u3000bell,\u00a0\u3000rest",
            ",\nline one\r\n,\n\trest",
            "The sign," + " " * 20 + "the word Beta",
            "," + " " * 20 + "x",
        )
        for sample in samples:
            with self.subTest(sample=sample):
                expected_span = find_comma_adjunct_span(sample)
                legacy_match = LEGACY_COMMA_ADJUNCT_RE.search(sample)
                actual_match = pq._COMMA_ADJUNCT_RE.search(sample)
                self.assertEqual(expected_span, legacy_match.span() if legacy_match else None)
                self.assertEqual(expected_span, actual_match.span() if actual_match else None)

                expected_stripped = strip_leading_comma_adjunct(sample)
                self.assertEqual(expected_stripped, LEGACY_LEADING_COMMA_ADJUNCT_RE.sub("", sample))
                self.assertEqual(expected_stripped, pq._LEADING_COMMA_ADJUNCT_RE.sub("", sample))

    def test_exhaustive_small_string_equivalence(self):
        alphabet = (",", " ", "\t", "\n", "a")
        for length in range(6):
            for chars in itertools.product(alphabet, repeat=length):
                sample = "".join(chars)
                expected_span = find_comma_adjunct_span(sample)
                actual_match = pq._COMMA_ADJUNCT_RE.search(sample)
                legacy_match = LEGACY_COMMA_ADJUNCT_RE.search(sample)
                self.assertEqual(expected_span, actual_match.span() if actual_match else None, sample)
                self.assertEqual(expected_span, legacy_match.span() if legacy_match else None, sample)

                expected_stripped = strip_leading_comma_adjunct(sample)
                self.assertEqual(expected_stripped, pq._LEADING_COMMA_ADJUNCT_RE.sub("", sample), sample)
                self.assertEqual(expected_stripped, LEGACY_LEADING_COMMA_ADJUNCT_RE.sub("", sample), sample)

    def test_collapse_lead_in_adjuncts_edge_cases(self):
        cases = (
            (
                "The director confirmed that, after the bell, the shift clerk Nadia",
                "The director confirmed that the shift clerk Nadia",
            ),
            (
                "The director proved that, after the bell, in the foyer, the next question",
                "The director proved that the next question",
            ),
            (
                "The director wondered whether, after the bell, that the shift clerk Nadia",
                "The director wondered whether that the shift clerk Nadia",
            ),
            (
                "The clerk stated, after the bell, that the shift clerk Nadia",
                "The clerk stated, after the bell, that the shift clerk Nadia",
            ),
            (
                "The director noted,\u00a0after the bell\n,\t\u3000the shift clerk Nadia",
                "The director noted the shift clerk Nadia",
            ),
            (
                "The director paused, after the bell,",
                "The director paused ",
            ),
            (
                "The sign,   the word Beta",
                "The sign,   the word Beta",
            ),
            (
                "No comma adjunct here",
                "No comma adjunct here",
            ),
        )
        for lead_in, expected in cases:
            with self.subTest(lead_in=lead_in):
                self.assertEqual(expected, pq._collapse_lead_in_adjuncts(lead_in))

    def test_evaluate_single_clause_quote_source_that_adjuncts(self):
        context = "The hall console is nicknamed “Nadia”. The shift clerk Nadia stood beside it."
        live_expected = {
            "kind": "live",
            "np": {"det": "the", "tokens": ("shift", "clerk", "Nadia")},
            "scheduled": True,
        }
        for adjunct in (
            ", after the bell, ",
            ",   after the bell   ,   ",
            ", after the bell, in the foyer, ",
            ",\t\n after the bell \u00a0,\n\u3000",
        ):
            clause = f"The director confirmed that{adjunct}the shift clerk Nadia would voice the next question"
            with self.subTest(adjunct=adjunct):
                self.assertEqual(
                    live_expected,
                    pq._evaluate_single_clause_quote_source(clause, f"{context} {clause}"),
                )

        neg_before = (
            "The director did not confirm that, after the bell, "
            "the shift clerk Nadia would voice the next question"
        )
        self.assertEqual(
            {"kind": "unresolved"},
            pq._evaluate_single_clause_quote_source(neg_before, f"{context} {neg_before}"),
        )
        neg_after = (
            "The director confirmed that, after the bell, "
            "the shift clerk Nadia would not voice the next question"
        )
        self.assertIsNone(
            pq._evaluate_single_clause_quote_source(neg_after, f"{context} {neg_after}"),
        )

    def test_analyze_outer_quote_regions_end_to_end_parity(self):
        nadia = "The hall console is nicknamed “Nadia”. The shift clerk Nadia stood beside it. "
        confirmed = (
            f"‘{nadia}The director confirmed that, after the bell, in the foyer, "
            "the shift clerk Nadia would voice the next question.’ "
            "'À quelle 「heure」?' Nadia asked."
        )
        wondered = (
            f"‘{nadia}The director wondered whether, after the bell, in the foyer, "
            "the shift clerk Nadia would voice the next question.’ "
            "'À quelle 「heure」?' Nadia asked."
        )
        self.assertFalse(bool(pq.analyze_outer_quote_regions(confirmed).get("unresolved_single_boundary")))
        self.assertTrue(bool(pq.analyze_outer_quote_regions(wondered).get("unresolved_single_boundary")))

        base_chunk = "‘“x” The sign, the word Beta was printed on the box.’ 'Second.' Beta said."
        spaced_chunk = "‘“x” The sign," + " " * 400 + "the word Beta was printed on the box.’ 'Second.' Beta said."
        base_regions = [
            (row["type"], " ".join(row["text"].split()))
            for row in pq.analyze_outer_quote_regions(base_chunk)["regions"]
        ]
        spaced_regions = [
            (row["type"], " ".join(row["text"].split()))
            for row in pq.analyze_outer_quote_regions(spaced_chunk)["regions"]
        ]
        self.assertEqual(base_regions, spaced_regions)


class CommaAdjunctLatencyTests(unittest.TestCase):
    """Linear-time scaling and non-catastrophic bounds for both comma-adjunct sites."""

    def _assert_linear_growth(self, call, make, *, start: int = 50, factors=(8, 16, 80)):
        for factor in factors:
            ratios = []
            while not ratios or ratios[-1] >= 6 * factor:
                self.assertLess(
                    len(ratios),
                    3,
                    f"non-linear growth at {start * factor} vs {start}: {ratios}",
                )
                t_long = best_elapsed_seconds(call, make(start * factor))
                t_short = best_elapsed_seconds(call, make(start))
                ratios.append(t_long / max(t_short, 1e-9))

    def test_comma_adjunct_regexes_run_linearly_up_to_4000_spaces(self):
        for unit in WHITESPACE_UNITS:
            with self.subTest(unit=unit):
                # Step through 400 -> 600 -> 4000 so a cubic regression fails quickly at 400/600.
                for count in (400, 600, 4000):
                    payload = "," + unit * count + "x"
                    self.assertIsNone(pq._COMMA_ADJUNCT_RE.search(payload))
                    self.assertEqual(payload, pq._LEADING_COMMA_ADJUNCT_RE.sub("", payload))
                    self.assertLess(
                        best_elapsed_seconds(pq._COMMA_ADJUNCT_RE.search, payload),
                        0.15,
                        f"_COMMA_ADJUNCT_RE exceeded linear bound at n={count}",
                    )
                    self.assertLess(
                        best_elapsed_seconds(lambda text: pq._LEADING_COMMA_ADJUNCT_RE.sub("", text), payload),
                        0.15,
                        f"_LEADING_COMMA_ADJUNCT_RE exceeded linear bound at n={count}",
                    )

                self._assert_linear_growth(
                    pq._COMMA_ADJUNCT_RE.search,
                    lambda n, u=unit: "," + u * n + "x",
                )
                self._assert_linear_growth(
                    lambda text: pq._LEADING_COMMA_ADJUNCT_RE.sub("", text),
                    lambda n, u=unit: "," + u * n + "x",
                )

    def test_helpers_run_linearly_up_to_4000_spaces(self):
        for count in (400, 600, 4000):
            lead_in = "The sign," + " " * count + "the word Beta"
            self.assertEqual(lead_in, pq._collapse_lead_in_adjuncts(lead_in))
            self.assertLess(
                best_elapsed_seconds(pq._collapse_lead_in_adjuncts, lead_in),
                0.15,
                f"_collapse_lead_in_adjuncts exceeded linear bound at n={count}",
            )

            clause = (
                "The director confirmed that," + " " * count
                + "the shift clerk Nadia would voice the next question"
            )
            result = pq._evaluate_single_clause_quote_source(clause, clause)
            self.assertIsNotNone(result)
            self.assertLess(
                best_elapsed_seconds(
                    lambda text: pq._evaluate_single_clause_quote_source(text, text),
                    clause,
                ),
                0.15,
                f"_evaluate_single_clause_quote_source exceeded linear bound at n={count}",
            )

        self._assert_linear_growth(
            pq._collapse_lead_in_adjuncts,
            lambda n: "The sign," + " " * n + "the word Beta",
        )
        self._assert_linear_growth(
            lambda text: pq._evaluate_single_clause_quote_source(text, text),
            lambda n: (
                "The director confirmed that," + " " * n
                + "the shift clerk Nadia would voice the next question"
            ),
        )

    def test_analyze_outer_quote_regions_end_to_end_latency(self):
        # Site 1 public repro (473 B at n=400 took >1.0 s on main) plus n=4000.
        for count in (400, 4000):
            chunk = (
                "‘“x” The sign," + " " * count
                + "the word Beta was printed on the box.’ 'Second.' Beta said."
            )
            elapsed = best_elapsed_seconds(pq.analyze_outer_quote_regions, chunk)
            self.assertLess(
                elapsed,
                0.5,
                f"analyze_outer_quote_regions (site 1) took {elapsed:.3f}s at n={count}",
            )

        # Site 2 public repro (n=410 stays inside the 500-char clause lookback window) plus n=4000.
        for count, expected_unresolved in ((410, True), (4000, None)):
            lead = "Box “Nadia”. She said that," + " " * count + "Nadia would voice the next line."
            chunk = f"‘{lead}’ 'Hi 「there」?' Nadia asked."
            analysis = pq.analyze_outer_quote_regions(chunk)
            self.assertEqual(expected_unresolved, analysis.get("unresolved_single_boundary"))
            elapsed = best_elapsed_seconds(pq.analyze_outer_quote_regions, chunk)
            self.assertLess(
                elapsed,
                0.2,
                f"analyze_outer_quote_regions (site 2) took {elapsed:.3f}s at n={count}",
            )


if __name__ == "__main__":
    unittest.main()
