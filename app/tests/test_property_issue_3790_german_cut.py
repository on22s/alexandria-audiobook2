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

    @given(phrase=_PHRASE, gap=st.sampled_from(("\n", "\r\n", "\t", "  ")), auto_roles=st.booleans())
    @example(phrase="am Tor", gap="\n", auto_roles=True)
    def test_wrapped_repeat_strips_only_the_final_closer(self, phrase, gap, auto_roles):
        wrapped = phrase.replace(" ", gap, 1)
        chunks = ["Mara sagte: „Warte", f"{wrapped}. {phrase}.“ Sie ging."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto_roles))[1]
        rows = [
            {"type": "SPOKEN", "text": f"{phrase}."},
            {"type": "SPOKEN", "text": f"{phrase}.“"},
            {"type": "NARRATOR", "text": "Sie ging."},
        ]
        report = pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis, auto_quote_roles=auto_roles)
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual([rows[0], rows[0], rows[2]], pq.get_book_spelled_rows(chunks[1], rows, analysis))
        misplaced = [rows[1], rows[0], rows[2]]
        report = pq.validate_segment_quality(
            chunks[1], misplaced, quote_analysis=analysis, auto_quote_roles=auto_roles,
        )
        self.assertFalse(report["passed"])
        self.assertIs(misplaced, pq.get_book_spelled_rows(chunks[1], misplaced, analysis))

    @given(phrase=_PHRASE, inner=st.sampled_from(("‚‘", "‹›")), auto_roles=st.booleans())
    @example(phrase="am Tor", inner="‚‘", auto_roles=True)
    def test_omitted_inner_marks_and_different_dashes_keep_the_closer_on_the_last_repeat(
            self, phrase, inner, auto_roles):
        chunks = ["Ada sagte: „Bitte", f"Lies {inner[0]}{phrase}{inner[1]}. Komm — jetzt. Komm — jetzt.“ Theo nickte."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto_roles))[1]
        lead = {"type": "SPOKEN", "text": f"Lies {phrase}."}
        plain = {"type": "SPOKEN", "text": "Komm - jetzt."}
        marked = {"type": "SPOKEN", "text": "Komm - jetzt.“"}
        tail = {"type": "NARRATOR", "text": "Theo nickte."}
        rows = [lead, plain, marked, tail]
        report = pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis, auto_quote_roles=auto_roles)
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual([lead, plain, plain, tail], pq.get_book_spelled_rows(chunks[1], rows, analysis))
        misplaced = [lead, marked, plain, tail]
        report = pq.validate_segment_quality(chunks[1], misplaced, quote_analysis=analysis, auto_quote_roles=auto_roles)
        self.assertFalse(report["passed"])
        self.assertIs(misplaced, pq.get_book_spelled_rows(chunks[1], misplaced, analysis))

    @given(phrase=_PHRASE, auto_roles=st.booleans())
    @example(phrase="Ich komme", auto_roles=True)
    def test_cut_opener_is_independent_of_the_previous_closer(self, phrase, auto_roles):
        rows = [
            {"type": "SPOKEN", "text": "am Tor."},
            {"type": "NARRATOR", "text": "Dann sagte sie:"},
            {"type": "SPOKEN", "text": f"„{phrase}"},
        ]
        for closer in ("“", "”"):
            chunks = ["Mara sagte: „Warte", f"am Tor.{closer} Dann sagte sie: „{phrase}", "gleich.“"]
            analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto_roles))[1]
            report = pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis, auto_quote_roles=auto_roles)
            self.assertTrue(report["passed"], report["findings"])
            self.assertEqual([*rows[:2], {"type": "SPOKEN", "text": phrase}],
                             pq.get_book_spelled_rows(chunks[1], rows, analysis))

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
