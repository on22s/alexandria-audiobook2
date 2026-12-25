"""Property tests for cut German „…“ quote boundary marks (#3790). Synthetic text only."""
import copy
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
from tests import hypothesis_profile  # noqa: F401 - register and load the bounded CI profile


_WORDS = st.sampled_from((
    "Mara", "Karl", "warte", "am", "Tor", "bis", "zum", "Abend",
    "bleib", "ruhig", "hier", "und", "komm", "schnell", "zurück",
))
_PHRASE = st.lists(_WORDS, min_size=2, max_size=6).map(" ".join)
_END_PUNCT = st.sampled_from((".", "!", "?", ","))


class GermanCutQuotePropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(found)
        for name, configured in found.items():
            self.assertIs(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    @given(lead=_PHRASE, head=_PHRASE, tail=_PHRASE, punct=_END_PUNCT, after=_PHRASE,
           auto_roles=st.booleans())
    @example(lead="Mara turned", head="Wait for me", tail="by the gate", punct=".",
             after="He left", auto_roles=True)
    @example(lead="Mara turned", head="Wait for me", tail="by the gate", punct=".",
             after="He left", auto_roles=False)
    def test_cut_german_closing_mark_kept_on_spoken_row_passes_and_restores_clean_text(
            self, lead, head, tail, punct, after, auto_roles):
        chunks = [f"{lead}. „{head}", f"{tail}{punct}“ {after}."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto_roles))[1]
        rows = [{"type": "SPOKEN", "text": f"{tail}{punct}“"}, {"type": "NARRATOR", "text": f"{after}."}]
        snapshot = copy.deepcopy(rows)
        report = pq.validate_segment_quality(
            chunks[1], rows, quote_analysis=analysis, auto_quote_roles=auto_roles,
        )
        self.assertEqual(rows, snapshot)
        self.assertTrue(report["passed"], report["findings"])
        spelled = pq.get_book_spelled_rows(chunks[1], rows, analysis)
        self.assertEqual(rows, snapshot)
        self.assertEqual(f"{tail}{punct}", spelled[0]["text"])
        self.assertEqual(f"{after}.", spelled[1]["text"])

    @given(lead=_PHRASE, head=_PHRASE, tail=_PHRASE, punct=_END_PUNCT, after=_PHRASE)
    @example(lead="Mara turned", head="Wait for me", tail="by the gate", punct=".", after="He left")
    def test_cut_german_opening_mark_kept_on_spoken_row_passes_and_restores_clean_text(
            self, lead, head, tail, punct, after):
        chunks = [f"{lead}. „{head}", f"{tail}{punct}“ {after}."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[0]
        rows = [{"type": "NARRATOR", "text": f"{lead}."}, {"type": "SPOKEN", "text": f"„{head}"}]
        snapshot = copy.deepcopy(rows)
        report = pq.validate_segment_quality(
            chunks[0], rows, quote_analysis=analysis, auto_quote_roles=True,
        )
        self.assertEqual(rows, snapshot)
        self.assertTrue(report["passed"], report["findings"])
        spelled = pq.get_book_spelled_rows(chunks[0], rows, analysis)
        self.assertEqual(head, spelled[1]["text"])

    @given(lead=_PHRASE, head=_PHRASE, tail=_PHRASE, punct=_END_PUNCT, after=_PHRASE)
    @example(lead="Mara turned", head="Wait for me", tail="by the gate", punct=".", after="He left")
    def test_cut_english_speech_never_accepts_opening_mark_as_closer(
            self, lead, head, tail, punct, after):
        chunks = [f"{lead}. “{head}", f"{tail}{punct}” {after}."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
        bad_rows = [{"type": "SPOKEN", "text": f"{tail}{punct}“"}, {"type": "NARRATOR", "text": f"{after}."}]
        self.assertIs(bad_rows, pq.get_book_spelled_rows(chunks[1], bad_rows, analysis))
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], bad_rows, quote_analysis=analysis, auto_quote_roles=True,
        )["passed"])


if __name__ == "__main__":
    unittest.main()
