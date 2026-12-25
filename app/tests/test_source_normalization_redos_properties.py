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

_WS_CHAR = st.sampled_from((" ", "\t", "\r", "\n", "\u00a0", "\u2028"))
_WS_RUN = st.lists(_WS_CHAR, min_size=0, max_size=5).map("".join)

_ARTIST_SPAN = st.one_of(
    st.sampled_from((
        "",
        "A",
        "Artist",
        "O'Connor",
        "a b",
        "a\rb",
        "a\nb",
        "a" * 98,
        "a" * 99,
        "a" * 100,
        "a" * 101,
        "a" + " " * 98 + "b",
        "a" + " " * 99 + "b",
    )),
    st.text(alphabet=" a\t\r\nb'-", min_size=0, max_size=12),
)

_STRUCTURED_CAPTION_TEXT = st.builds(
    lambda pre, vol_hdr, num, sp1, sp2, col, lead_ws, artist, mid_ws, src1, gap, src2, tail_ws, suf: (
        f"{pre}{vol_hdr}{num}{sp1},{sp2}{col}{lead_ws}{artist}{mid_ws}{src1}{gap}{src2}{tail_ws}{suf}"
    ),
    pre=st.sampled_from(("", "Before. ", "Line.\n")),
    vol_hdr=st.sampled_from(("Illustration from Volume ", "ILLUSTRATION FROM VOLUME ", "Illustration from Volume\t")),
    num=st.sampled_from(("1", "12")),
    sp1=st.sampled_from(("", " ")),
    sp2=st.sampled_from(("", " ", "\t")),
    col=st.sampled_from(("coloring by", "COLORING BY")),
    lead_ws=_WS_RUN,
    artist=_ARTIST_SPAN,
    mid_ws=_WS_RUN,
    src1=st.sampled_from(("(source)", "(SOURCE)", "")),
    gap=st.sampled_from(("", " ", " c ", "\n", " " + "x" * 105 + " ")),
    src2=st.sampled_from(("", "(source)")),
    tail_ws=_WS_RUN,
    suf=st.sampled_from(("", " After.", "\nEnd.")),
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

_FM_WS_LINE = st.lists(
    st.sampled_from((" ", "\t", "\r", "\n", "\u00a0")),
    min_size=0,
    max_size=5,
).map("".join)

_STRUCTURED_FRONT_MATTER_TEXT = st.builds(
    lambda pre, kind, sp1, dash, sp2, status, sep1, trans, sep2, body: (
        f"{pre}Original {kind} Chapter{sp1}{dash}{sp2}{status}.{sep1}"
        f"Original Translation by {trans}.{sep2}{body}"
    ),
    pre=st.sampled_from(("", "Manifesto.\n", "\ufeffManifesto.\r\n")),
    kind=st.sampled_from(("Web Novel", "Light Novel")),
    sp1=st.sampled_from(("", " ", "\t")),
    dash=st.sampled_from(("―", "—", "-")),
    sp2=st.sampled_from(("", " ")),
    status=st.sampled_from(("Complete", "complete", "Incomplete", "incomplete")),
    sep1=st.one_of(
        _FM_WS_LINE.map(lambda ws: f"{ws}\n"),
        st.builds(lambda a, b: f"{a}\n{b}\n", _FM_WS_LINE, _FM_WS_LINE),
        _FM_WS_LINE,
    ),
    trans=st.sampled_from(("Someone", "Translator One", "")),
    sep2=st.one_of(
        _FM_WS_LINE.map(lambda ws: f"{ws}\n"),
        st.builds(lambda a, b: f"{a}\n{b}\n", _FM_WS_LINE, _FM_WS_LINE),
        _FM_WS_LINE,
    ),
    body=st.sampled_from(("", "Story begins.", "Next line.\n")),
)


class SourceNormalizationRegexPropertyTests(unittest.TestCase):
    @example("Illustration from Volume 1, coloring by  (source)")
    @example("Illustration from Volume 1, coloring by  (source) (source)")
    @example("Illustration from Volume 1, coloring by \n (source)")
    @example("Illustration from Volume 1, coloring by \n\n(source)")
    @example("Illustration from Volume 1, coloring by \r(source)")
    @example("Illustration from Volume 1, coloring by a\rb (source)")
    @example("Illustration from Volume 1, coloring by a b (source) c (source)")
    @example("Illustration from Volume 1, coloring byArtist (source)")
    @example("Illustration from Volume 1, coloring by " + "a" * 100 + " (source)")
    @example("Illustration from Volume 1, coloring by " + "a" * 101 + " (source)")
    @given(_STRUCTURED_CAPTION_TEXT)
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
    @example("a\u0483b\u0483c")
    @example("\u0430\u0483\u0483b")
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
    @example("Manifesto.\r\nOriginal Light Novel Chapter - Incomplete.\r\n\t\nOriginal Translation by Someone.\u00a0\r\n\nStory.")
    @example("Manifesto.\nOriginal Web Novel Chapter - Complete.Original Translation by Someone.\nStory.")
    @given(_STRUCTURED_FRONT_MATTER_TEXT)
    def test_front_matter_anchor_regex_matches_reference(self, text):
        self.assertEqual(
            [(m.span(), m.group(0)) for m in _REF_FRONT_MATTER_ANCHOR.finditer(text)],
            [(m.span(), m.group(0)) for m in sn._FRONT_MATTER_ANCHOR.finditer(text)],
        )
        ref_full = _REF_FRONT_MATTER_ANCHOR.fullmatch(text)
        new_full = sn._FRONT_MATTER_ANCHOR.fullmatch(text)
        self.assertEqual(
            ref_full.span() if ref_full else None,
            new_full.span() if new_full else None,
        )


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
