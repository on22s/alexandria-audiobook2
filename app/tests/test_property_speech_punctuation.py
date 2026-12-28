"""Rules for the dots and closing marks of a line on its way to the voice (#3904, #3905).

Every rule runs the real `get_speech_normalization`. Text is made up of a few marks, spaces,
digits and letters, so that each run meets many odd orders of them.
Deterministic and bounded for CI: `tests/hypothesis_profile.py`.
"""
import re
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from speech_text import normalize_for_speech
from synthesis_windows import plan_synthesis_windows

DOTS = st.text(st.sampled_from(". \n\ta4٥"), max_size=12)
NUMBERS = st.text(st.sampled_from("0123456789"), min_size=1, max_size=3)


class DecimalPointTests(unittest.TestCase):
    @example(before="Colt. ", number="45")
    @given(before=st.sampled_from(("", " ", "\n", "The ", "Colt. ", "Colt.\n", "Wait... ", "... ", "Yes! ", "“No.” ", "— ")), number=NUMBERS)
    def test_a_point_directly_before_a_digit_stays(self, before, number):
        self.assertRegex(normalize_for_speech(f"{before}.{number} caliber"), rf"(\A|\s)\.{number} caliber")

    @example(dots="...", space="")
    @example(dots=". . .", space="")
    @given(dots=st.sampled_from(("..", "...", "....", ". . .", ". . . .")), space=st.sampled_from(("", " ", "\n")))
    def test_the_dots_of_an_ellipsis_go(self, dots, space):
        self.assertEqual("45 men.", normalize_for_speech(f"{dots}{space}45 men"))
        self.assertEqual("Wait. 45 men.", normalize_for_speech(f"Wait{dots}{space}45 men"))

    @example(text="a.. .a")
    @given(text=DOTS)
    def test_text_without_a_decimal_point_is_prepared_as_before(self, text):
        """Before #3904 every run of dots became one, and a line lost all dots at its start."""
        if re.search(r"(\A|\s)\.\d", text):
            return
        before = re.sub(r"[ \t]{2,}", " ", re.sub(r"(?:\.\s*){2,}", ". ", text)).strip(" \t\r\n").lstrip(" .\t\r\n")
        self.assertEqual(before + ("." if before and not before.endswith(".") else ""), normalize_for_speech(text))

    @example(text="4. . .4")
    @given(text=DOTS)
    def test_a_second_pass_changes_nothing_and_no_digit_is_lost(self, text):
        spoken = normalize_for_speech(text)
        self.assertEqual(spoken, normalize_for_speech(spoken))
        self.assertEqual(re.findall(r"\w", text), re.findall(r"\w", spoken))

    @example(words=["Colt.", ".45", "fired.", "He", "ran."], cap=9)
    @given(words=st.lists(st.sampled_from(("Colt.", ".45", "-.5", "He", "ran", "home.", "“No.”", "3.14", "men,")), min_size=3, max_size=12),
           cap=st.integers(8, 30))
    def test_a_long_line_is_never_cut_after_the_point(self, words, cap):
        text = normalize_for_speech(" ".join(words))
        for window in plan_synthesis_windows(text, max_chars=cap).windows[:-1]:
            self.assertNotRegex(text[:window.end][-2:] + text[window.end:][:1], r"\A\W?\.\d\Z")


QUOTES = ("“”", "‘’", "„“", "‚‘", "»«", "«»", "›‹", "‹›", "””", "’’", "「」", "『』", "\"\"", "''", "()", "（）", "[]", "【】")


class ClosingMarkTests(unittest.TestCase):
    @example(quotes=["„“"], words="Wirklich", stop="?", space="")
    @given(quotes=st.lists(st.sampled_from(QUOTES), max_size=3), words=st.sampled_from(("Wirklich", "Ja, gut", "はい", "a “b” c")),
           stop=st.sampled_from(("", ".", "!", "?", "。", "！", "？", ",", ";", ":", "…")), space=st.sampled_from(("", " ", "\u202f")))
    def test_quotes_never_decide_whether_a_full_stop_is_added(self, quotes, words, stop, space):
        text = "".join(quote[0] for quote in quotes) + words + stop + "".join(space + quote[1] for quote in reversed(quotes))
        cjk_bracket_omits_period = (
            not stop and bool(quotes) and quotes[0][1] in "」』】" and words == "はい"
        )
        self.assertEqual(text + ("" if (stop or cjk_bracket_omits_period) else "."), normalize_for_speech(text))


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(6, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
