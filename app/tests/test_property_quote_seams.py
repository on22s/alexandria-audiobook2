"""Rules for where a long line may be cut beside a quote (#3909).

The rules build a line from quoted sentences, so they know which marks open and which close,
and run the real planner on it. Deterministic and bounded for CI: `tests/hypothesis_profile.py`.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from synthesis_windows import plan_synthesis_windows

# English, German, Danish, Swedish, Swiss, Japanese, and marks set apart by spaces as in French.
STYLES = (("“", "”"), ("‘", "’"), ("„", "“"), ("‚", "‘"), ("»", "«"), ("›", "‹"), ("”", "”"), ("’", "’"), ("«", "»"), ("‹", "›"),
          ("「", "」"), ("（", "）"), ('"', '"'), ("« ", " »"), ("“ ", " ”"))
WORDS = ("Ja", "Nein", "a b", "C’est ça", "It is late", "4 Uhr")
PARTS = st.lists(st.tuples(st.sampled_from(("", "Er rief: ", "Dann sagte er ", "She said, ")), st.sampled_from(WORDS),
                           st.sampled_from(("", ".", "!", "?", ",", "—", ".)")), st.sampled_from((" ", ", ", " sagte er. ", "\n\n"))),
                 min_size=1, max_size=4)


class QuoteSeamTests(unittest.TestCase):
    @example(style=("„", "“"), parts=[("", "Ja", ".", " "), ("", "Nein", ".", " ")])
    @example(style=("»", "«"), parts=[("Er rief: ", "Ja", ".", " "), ("", "Nein", ".", " ")])
    @given(style=st.sampled_from(STYLES), parts=PARTS)
    def test_a_cut_never_parts_a_quote_from_its_words(self, style, parts):
        text, inside = "", []
        for before, words, stop, after in parts:
            text += before
            start = len(text)
            text += style[0] + words + stop
            inside += [(start, start + len(style[0])), (len(text), len(text) + len(style[1]))]
            text += style[1] + after
        for cap in range(max(map(len, text.split())) + 3, len(text)):
            try:
                windows = plan_synthesis_windows(text, max_chars=cap).windows
            except ValueError:
                continue
            for window in windows[:-1]:
                for (start, end), closes in zip(inside, (False, True) * len(parts), strict=True):
                    parted = start < window.end <= end if not closes else start <= window.end < end
                    self.assertFalse(parted, (text[:window.end], text[window.end:], cap))

    @example(words="Well, it was late", stop=",", after=" she said, and closed the door.")
    @given(words=st.sampled_from(("Well, it was late", "Ja", "4")), stop=st.sampled_from(("", ".", "?", ",", ";", ":", "—", "-", "'", ")")),
           after=st.sampled_from((" she said, and closed the door.", "\nShe closed the door.", " Er ging.")))
    def test_a_straight_quote_after_words_closes_without_its_opening_quote(self, words, stop, after):
        text = words + stop + '"' + after
        for cap in range(max(map(len, text.split())) + 1, len(text)):
            for window in plan_synthesis_windows(text, max_chars=cap).windows[1:]:
                self.assertNotEqual(len(words + stop), window.start, cap)


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
