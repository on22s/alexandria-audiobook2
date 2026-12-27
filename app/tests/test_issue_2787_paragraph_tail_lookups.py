"""#2787: the paragraph-tail lookups in `analyze_outer_quote_regions` are linear.

Two lookups in the quote walk need the rest of the paragraph after a mark: a
nested `“` checks for two closers ahead, and a `”` at depth 1 checks whether
the next closer comes before the next opener. Both used to split a copy of the
whole remaining text at the first blank line, once per mark, which made a long
paragraph quadratic. They now search the text in place.

The oracle is the function as it was: its source with the two old lookups put
back, compiled against this module's globals. Every input must give the same
analysis from both. The deterministic cases also count which way each old
lookup decided, so the comparison is known to reach both outcomes of both.
If the new lookup lines change, `build_oracle` fails loudly: update the
replacement text below, or retire this module with the change that replaced it.

Deterministic and bounded for CI: ``tests/hypothesis_profile.py``.
"""
import inspect
import sys
import unittest
from collections import Counter

from hypothesis import given, strategies as st

from tests import hypothesis_profile
import roxy_quote_regions
from pass_quality import analyze_outer_quote_regions

# (new line(s) in the function, old line(s) restored in the oracle). The old
# lines also count which way each lookup decided, in `_TAIL_DECISIONS`.
REPLACEMENTS = (
    ("                if len(closers_after(index, 2)) >= 2:\n",
     "                paragraph_tail = _BLANK_LINE.split(text[index + 1:], 1)[0]\n"
     "                _TAIL_DECISIONS['nested_opener', paragraph_tail.count('”') >= 2] += 1\n"
     "                if paragraph_tail.count('”') >= 2:\n"),
    ("                next_close = closers_after(index, 1)\n"
     "                if (next_close and text.find('“', index + 1, next_close[0]) < 0\n"
     "                        and text.find('„', index + 1, next_close[0]) < 0\n"
     "                        and not _is_inch_mark(text, next_close[0], '”')):\n",
     "                paragraph_tail = _BLANK_LINE.split(text[index + 1:], 1)[0]\n"
     "                next_close = paragraph_tail.find('”')\n"
     "                next_open = next((i for i, c in enumerate(paragraph_tail) if c in '“„'), -1)\n"
     "                _TAIL_DECISIONS['closer', (\n"
     "                    'no closer' if next_close < 0\n"
     "                    else 'opener first' if 0 <= next_open < next_close\n"
     "                    else 'inch mark' if _is_inch_mark(text, index + 1 + next_close, '”')\n"
     "                    else 'decorative')] += 1\n"
     "                if (next_close >= 0 and (next_open < 0 or next_close < next_open)\n"
     "                        and not _is_inch_mark(text, index + 1 + next_close, '”')):\n"),
)


def build_oracle():
    """-> (pre-#2787 analyze_outer_quote_regions, its decision Counter)."""
    source = inspect.getsource(roxy_quote_regions.analyze_outer_quote_regions)
    for new, old in REPLACEMENTS:
        if source.count(new) != 1:
            raise AssertionError(
                "the #2787 lookup lines changed; update REPLACEMENTS: " + new)
        source = source.replace(new, old)
    namespace = dict(vars(roxy_quote_regions))
    namespace["_TAIL_DECISIONS"] = decisions = Counter()
    exec(compile(source, "<pre-#2787 analyze_outer_quote_regions>", "exec"), namespace)
    return namespace["analyze_outer_quote_regions"], decisions


OLD_ANALYZE, TAIL_DECISIONS = build_oracle()


def run(analyze, text, **options):
    """-> the analysis, or the exception's type and message."""
    try:
        return analyze(text, **options)
    except Exception as error:  # compared, never swallowed: both must agree
        return type(error).__name__, str(error)


# Hand-written cases that each reach one outcome of one lookup.
CASES = {
    # A nested `“` with two closers ahead in its paragraph nests.
    "nested opener, two closers": "“He said “run” and go” she said.",
    # Only one closer ahead: the stray opener is ignored.
    "nested opener, one closer": "“He said “run now” she said.",
    # The second closer is past a blank line, which ends the paragraph.
    "nested opener, LF blank line": "“He said “run” now\n\nNext” one.",
    "nested opener, spaced blank line": "“He said “run” now\n \t\nNext” one.",
    "nested opener, CRLF blank line": "“He said “run” now\r\n\r\nNext” one.",
    "nested opener, CR blank line": "“He said “run” now\r\rNext” one.",
    # A CRLF hard wrap is one line break, not a blank line (#2507).
    "nested opener, CRLF hard wrap": "“He said “run” now\r\nNext” one.",
    # Decorative closers between fragments of one cry.
    "decorative closers": "“Ha!”Haha!”Hahaha!” he cried.",
    # The next opener comes first, so the speech closes here.
    "opener before closer": "“Ha!” he said. “Go.”",
    "low opener before closer": "„A” she said. „B” he said.",
    # The next closer is an inch mark in narration.
    "inch mark ahead": "“Ha!” he said, holding a 6” board.",
    # The next closer is past a blank line.
    "closer past blank line": "“Ha!” he said.\n\nThen” she left.",
    "closer past CRLF blank line": "“Ha!” he said.\r\n \r\nThen” she left.",
    # No closer after this one at all, and the text ends mid-paragraph.
    "no closer, open end": "“Ha!” he said and",
}

# Token weights favour curly double quotes so the two lookups fire often.
TOKENS = (
    ["“"] * 8 + ["”"] * 10
    + ["‘", "’", "'", '"', "„", "«", "»"]
    + ["「", "」", "『", "』", "‚", "‹", "›", "\n— Run!"]
    + ["6", "12", "6\u201d", "a", "he said", "Run", "!", ".", ",", " "] * 2
    + ["\n\n", "\n \n", "\n\t\n", "\r\n\r\n", "\r\n \r\n", "\r\r", "\r\n", "\n", "\r"]
)
texts = st.lists(st.sampled_from(TOKENS), min_size=8, max_size=60).map("".join)


class ParagraphTailLookupTests(unittest.TestCase):
    def test_the_oracle_reaches_every_outcome_and_agrees_on_the_cases(self):
        TAIL_DECISIONS.clear()
        for label, text in CASES.items():
            for options in ({}, {"allow_open_end": True}):
                with self.subTest(label=label, **options):
                    self.assertEqual(run(OLD_ANALYZE, text, **options),
                                     run(analyze_outer_quote_regions, text, **options))
        # Every outcome of both old lookups ran, so the agreement above
        # covers the code that changed, not only the code around it.
        self.assertEqual({
            ("nested_opener", True), ("nested_opener", False),
            ("closer", "no closer"), ("closer", "opener first"),
            ("closer", "inch mark"), ("closer", "decorative"),
        }, set(TAIL_DECISIONS))

    @given(texts, st.sampled_from((0, 1)), st.booleans())
    def test_generated_text_gets_the_old_analysis(self, text, initial_depth, allow_open_end):
        options = {"initial_depth": initial_depth, "allow_open_end": allow_open_end}
        self.assertEqual(run(OLD_ANALYZE, text, **options),
                         run(analyze_outer_quote_regions, text, **options))

    @given(st.lists(texts, min_size=2, max_size=6))
    def test_long_paragraphs_get_the_old_analysis(self, parts):
        # Many marks in one paragraph is where a reused paragraph end could
        # go stale; joining without blank lines makes long paragraphs.
        text = " ".join(parts) * 3
        self.assertEqual(run(OLD_ANALYZE, text), run(analyze_outer_quote_regions, text))


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual({
            "ParagraphTailLookupTests.test_generated_text_gets_the_old_analysis",
            "ParagraphTailLookupTests.test_long_paragraphs_get_the_old_analysis",
        }, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
