"""Hypothesis parity property tests for qwen_align linear splitting and regexes (#4165)."""
import re
import sys
import unittest

from hypothesis import example, given, strategies as st

import linia_sentence_boundaries as lsb
import qwen_align as qa
from tests import hypothesis_profile


_REF_RANK_FINITE_PAST = re.compile(rf"(?:[a-z]*[aeiouy][a-z]*ed|{lsb._RANK_IRREGULAR_PAST})\b")
_REF_RANK_FINITE_PAST_I = re.compile(rf"(?:[a-z]*[aeiouy][a-z]*ed|{lsb._RANK_IRREGULAR_PAST})\b", re.I)


def _ref_split_sentences(text, *, accept_ambiguous_starts=False,
                         accept_terminal_abbreviations=True,
                         additional_abbreviations=(),
                         rank_boundary_policy=None):
    """Reference implementation matching pre-#4165 backward-scan semantics."""
    if (type(accept_terminal_abbreviations) is not bool
            and accept_terminal_abbreviations != qa.TTS_UNGUARDED_COMPANY_SUFFIXES):
        raise ValueError("Unknown TTS terminal abbreviation policy: %r"
                         % (accept_terminal_abbreviations,))
    length = len(text)
    if not text.strip():
        return []
    bounds = []
    index = 0
    while index < length:
        char = text[index]
        if char not in qa.TERMINATORS:
            index += 1
            continue
        if (char == "." and 0 < index < length - 1
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()):
            index += 1
            continue
        end = index + 1
        explicit_stop = False
        while end < length and text[end] in qa.TERMINATORS:
            if text[end] in "!?！？":
                explicit_stop = True
            end += 1
        while end < length and text[end] in qa.CLOSERS:
            end += 1
        if (char == "."
                and lsb._is_abbreviation(text, index, additional_abbreviations, rank_boundary_policy)
                and not lsb._is_terminal_acronym(text, index, end)
                and not (accept_ambiguous_starts
                         and lsb._is_confident_tts_sentence_start(
                             text, index, end, accept_terminal_abbreviations, explicit_stop))):
            index = end
            continue
        if end >= length or text[end].isspace() or char in "。！？":
            bounds.append(end)
        index = end
    ranges = []
    start = 0
    for boundary in bounds:
        if boundary > start:
            ranges.append((start, boundary))
            start = boundary
    if start < length:
        ranges.append((start, length))
    return [item for item in ranges if text[item[0]:item[1]].strip()]


_TOKEN_ALPHABET = (
    "A", "B", "Z", "a", "b", "Dr", "Mr", "Mrs", "St", "Co", "Inc", "Ltd", "Corp",
    "No", "Etc", "p.m", "a.m", "Cmdr", "U.S", "U.S.A", "Ph.D", "5", "3.50",
    "He", "She", "The", "And", "and", "&", "labels", "arrived", "had", "shed",
    "walked", ".", "..", "...", "!", "?", "。", '"', "'", "\u201d", "\u2019", ")",
    " ", "-", "\u2010", "\u00c9", "\u0130", "\u00df", "3U.S", "non-U.S",
)
_SENTENCE_STRINGS = st.lists(st.sampled_from(_TOKEN_ALPHABET), min_size=0, max_size=24).map("".join)
_TERMINAL_POLICIES = st.sampled_from((False, True, qa.TTS_UNGUARDED_COMPANY_SUFFIXES))
_EXTRA_ABBRS = st.sampled_from(((), ("cmdr",), ("3u.s", "non-u.s"), ("superintendent",)))
_RANK_POLICIES = st.sampled_from((None, "legacy", "clause_v1", "event_phrase"))
_WORD_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_! \u017f\u212a\u0130\u0131"
_PAST_CANDIDATES = st.one_of(
    st.text(alphabet=_WORD_ALPHABET, min_size=0, max_size=20),
    st.text(alphabet="bcdfghjklmnpqrstvwxz", min_size=0, max_size=12).map(lambda s: s + "ed"),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12).map(lambda s: s + "ed"),
)


class QwenAlignParityPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        text=_SENTENCE_STRINGS,
        accept_ambiguous_starts=st.booleans(),
        accept_terminal_abbreviations=_TERMINAL_POLICIES,
        additional_abbreviations=_EXTRA_ABBRS,
        rank_boundary_policy=_RANK_POLICIES,
    )
    @example(
        text="A.B.C. He left.",
        accept_ambiguous_starts=False,
        accept_terminal_abbreviations=True,
        additional_abbreviations=(),
        rank_boundary_policy=None,
    )
    @example(
        text=".U.S. He left.",
        accept_ambiguous_starts=True,
        accept_terminal_abbreviations=True,
        additional_abbreviations=(),
        rank_boundary_policy=None,
    )
    @example(
        text="3U.S. He left.",
        accept_ambiguous_starts=True,
        accept_terminal_abbreviations=True,
        additional_abbreviations=("3u.s", "non-u.s"),
        rank_boundary_policy="event_phrase",
    )
    @example(
        text="....Dr. Smith. 5 p.m. He left.",
        accept_ambiguous_starts=True,
        accept_terminal_abbreviations=True,
        additional_abbreviations=(),
        rank_boundary_policy=None,
    )
    def test_split_sentences_matches_reference_backward_scanner(
        self,
        text,
        accept_ambiguous_starts,
        accept_terminal_abbreviations,
        additional_abbreviations,
        rank_boundary_policy,
    ):
        expected = _ref_split_sentences(
            text,
            accept_ambiguous_starts=accept_ambiguous_starts,
            accept_terminal_abbreviations=accept_terminal_abbreviations,
            additional_abbreviations=additional_abbreviations,
            rank_boundary_policy=rank_boundary_policy,
        )
        actual = qa.split_sentences(
            text,
            accept_ambiguous_starts=accept_ambiguous_starts,
            accept_terminal_abbreviations=accept_terminal_abbreviations,
            additional_abbreviations=additional_abbreviations,
            rank_boundary_policy=rank_boundary_policy,
        )
        self.assertEqual(expected, actual)

    @given(word=_PAST_CANDIDATES)
    @example(word="shed")
    @example(word="walked")
    @example(word="ed")
    @example(word="used")
    @example(word="SHED")
    @example(word="WALKED")
    @example(word="\u017fed")
    @example(word="\u017faed")
    @example(word="\u0130ed")
    def test_rank_finite_past_matches_reference_regex(self, word):
        new_rx = re.compile(lsb._RANK_FINITE_PAST)
        new_rx_i = re.compile(lsb._RANK_FINITE_PAST, re.I)
        old_m = _REF_RANK_FINITE_PAST.match(word)
        new_m = new_rx.match(word)
        self.assertEqual(
            old_m.span() if old_m else None,
            new_m.span() if new_m else None,
        )
        old_mi = _REF_RANK_FINITE_PAST_I.match(word)
        new_mi = new_rx_i.match(word)
        self.assertEqual(
            old_mi.span() if old_mi else None,
            new_mi.span() if new_mi else None,
        )


if __name__ == "__main__":
    unittest.main()
