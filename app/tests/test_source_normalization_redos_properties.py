"""Hypothesis differential parity tests for source_normalization regexes (#4163).

Deterministic and bounded for CI via ``tests/hypothesis_profile.py``. All
generated inputs are synthetic.
"""
import re
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import source_normalization as sn


_REF_ILLUSTRATION_CAPTION_RE = re.compile(
    r"Illustration from Volume\s+\d+\s*,\s*coloring by\s+[^\n]{1,100}?\s*"
    r"\(source\)\s*",
    re.IGNORECASE,
)
_REF_CYRILLIC_WORD_RE = re.compile(r"\w*[Ѐ-ӿ]\w*", re.UNICODE)
_REF_FRONT_MATTER_ANCHOR = re.compile(
    r"Original (?:Web Novel|Light Novel) Chapter\s*[―—-]\s*(?:In)?[Cc]omplete\.\s*\n+"
    r"Original Translation by [^\n]+\.\s*\n+"
)

_CAPTION_ATOM = st.one_of(
    st.sampled_from((
        "Illustration from Volume ",
        "ILLUSTRATION FROM VOLUME ",
        "1",
        "12",
        ",",
        "coloring by",
        "COLORING BY",
        "(source)",
        "(SOURCE)",
        " ",
        "  ",
        "\t",
        "\r",
        "\n",
        "\u00a0",
        "\u2028",
        "Artist",
        "O'Connor",
        "a-b",
        "a",
        "a" * 50,
        "a" * 98,
        "a" * 99,
        "a" * 100,
        "a" * 101,
        " " * 25,
        ".",
        "(",
        ")",
    )),
    st.text(alphabet=" a\t\r\n(source)1,b\u00a0'-", min_size=0, max_size=20),
)

_CYRILLIC_TEXT = st.text(
    alphabet=(
        "abcABC012_'-!. \t\n"
        "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0455\u0458"
        "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0433\u043f"
        "\u0436\u0431\u0434\u044f\u0400\u04ff"
        "\u0482\u0483\u0484\u0488\u0489"
        "\u00e9\u0301"
    ),
    min_size=0,
    max_size=60,
)

_FRONT_MATTER_ATOM = st.sampled_from((
    "Manifesto.\n",
    "Original Web Novel Chapter",
    "Original Light Novel Chapter",
    "―",
    "—",
    "-",
    "Complete.",
    "Incomplete.",
    "complete.",
    "incomplete.",
    "Original Translation by Someone.",
    " ",
    "\t",
    "\r",
    "\n",
    "\u00a0",
    "x",
))


class SourceNormalizationRegexPropertyTests(unittest.TestCase):
    @example("Illustration from Volume 1, coloring by  (source)")
    @example("Illustration from Volume 1, coloring by  (source) (source)")
    @example("Illustration from Volume 1, coloring by \n (source)")
    @example("Illustration from Volume 1, coloring by \n\n(source)")
    @example("Illustration from Volume 1, coloring by " + "a" * 100 + " (source)")
    @example("Illustration from Volume 1, coloring by " + "a" * 101 + " (source)")
    @given(st.lists(_CAPTION_ATOM, min_size=0, max_size=12).map("".join))
    def test_illustration_caption_regex_matches_reference(self, text):
        self.assertEqual(
            [(m.span(), m.group(0)) for m in _REF_ILLUSTRATION_CAPTION_RE.finditer(text)],
            [(m.span(), m.group(0)) for m in sn._ILLUSTRATION_CAPTION_RE.finditer(text)],
        )
        ref_full = _REF_ILLUSTRATION_CAPTION_RE.fullmatch(text)
        new_full = sn._ILLUSTRATION_CAPTION_RE.fullmatch(text)
        self.assertEqual(
            ref_full.span() if ref_full else None,
            new_full.span() if new_full else None,
        )

    @example("")
    @example("\u0430\u0483b")
    @example("abc\u0483\u0430def")
    @example("c\u0430\u0483re")
    @example("don't-st\u043ep")
    @given(_CYRILLIC_TEXT)
    def test_cyrillic_word_regex_matches_reference(self, text):
        self.assertEqual(
            [(m.span(), m.group(0)) for m in _REF_CYRILLIC_WORD_RE.finditer(text)],
            [(m.span(), m.group(0)) for m in sn._CYRILLIC_WORD_RE.finditer(text)],
        )
        ref_search = _REF_CYRILLIC_WORD_RE.search(text)
        new_search = sn._CYRILLIC_WORD_RE.search(text)
        self.assertEqual(
            ref_search.span() if ref_search else None,
            new_search.span() if new_search else None,
        )
        ref_full = _REF_CYRILLIC_WORD_RE.fullmatch(text)
        new_full = sn._CYRILLIC_WORD_RE.fullmatch(text)
        self.assertEqual(
            ref_full.span() if ref_full else None,
            new_full.span() if new_full else None,
        )

    @example("Manifesto.\nOriginal Web Novel Chapter - Complete. \n \nOriginal Translation by Someone.\nStory.")
    @given(st.lists(_FRONT_MATTER_ATOM, min_size=0, max_size=12).map("".join))
    def test_front_matter_anchor_regex_matches_reference(self, text):
        self.assertEqual(
            [(m.span(), m.group(0)) for m in _REF_FRONT_MATTER_ANCHOR.finditer(text)],
            [(m.span(), m.group(0)) for m in sn._FRONT_MATTER_ANCHOR.finditer(text)],
        )


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
