"""Regression tests for #3246: a reply may encode `á` in another way than the book.

`á` is one character (NFC) or `a` and a combining mark (NFD). The Step 1 quote
gate refused every row whose encoding differed from the source. Synthetic text
only (Rule 27).
"""
import contextlib
import io
import unicodedata
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_quote_region_match as match
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401 - register the shared profile
from tests.test_issue_3938_monotonic_role_match import _auto_params, _codes, _llm_params, _rows, _stub_client


def _nfc(text):
    return unicodedata.normalize("NFC", text)


def _nfd(text):
    return unicodedata.normalize("NFD", text)


def _mixed(text):
    """Decompose every second letter that can be decomposed."""
    parts, count = [], 0
    for char in _nfc(text):
        if _nfd(char) != char:
            count += 1
            char = _nfd(char) if count % 2 else char
        parts.append(char)
    return "".join(parts)


FORMS = {"nfc": _nfc, "nfd": _nfd, "mixed": _mixed}
MODES = {"llm": (_llm_params, {}), "auto": (_auto_params, {"auto_quote_roles": True})}


def _encode_rows(rows, form):
    return [{**row, "text": form(row["text"])} for row in rows]


def _check(source, rows, mode):
    params, options = MODES[mode]
    return tp.validate_segment_for_params(
        source, rows, params(), quote_analysis=pq.analyze_outer_quote_regions(source, **options))


ISSUE = "Mara sáid it.\n\n“Run!” Bob said."
ISSUE_ROWS = _rows(("NARRATOR", "Mara sáid it."), ("SPOKEN", "Run!"), ("NARRATOR", "Bob said."))

FAITHFUL = {
    "issue": (ISSUE, ISSUE_ROWS),
    "accents in speech and narration": (
        "“Señor, corré ya!” José said.\n\nThe café closed.",
        _rows(("SPOKEN", "Señor, corré ya!"), ("NARRATOR", "José said."), ("NARRATOR", "The café closed."))),
    "straight marks": (
        '"Señor, corré!" José said. "Olé."',
        _rows(("SPOKEN", "Señor, corré!"), ("NARRATOR", "José said."), ("SPOKEN", "Olé."))),
    "guillemets": (
        "« Où êtes-vous ? » demanda Zoé.\n\nLa forêt était sombre.",
        _rows(("SPOKEN", "Où êtes-vous ?"), ("NARRATOR", "demanda Zoé."), ("NARRATOR", "La forêt était sombre."))),
    "quotation inside a speech": (
        "‘He said “très bien” to Zoé,’ Mara said. The café closed.",
        _rows(("SPOKEN", "He said “très bien” to Zoé,"), ("NARRATOR", "Mara said. The café closed."))),
    "apostrophes": (
        "“L’été d’André’s café!” José’s émigré said.",
        _rows(("SPOKEN", "L’été d’André’s café!"), ("NARRATOR", "José’s émigré said."))),
    "dash dialogue": (
        "— Où êtes-vous ? demanda Zoé.\n\nLa forêt était sombre.",
        _rows(("SPOKEN", "Où êtes-vous ?"), ("NARRATOR", "demanda Zoé."), ("NARRATOR", "La forêt était sombre."))),
    "two marks on one letter": (
        "“Đường này tiếp tục!” Hạnh nói.\n\nTrời tối rồi.",
        _rows(("SPOKEN", "Đường này tiếp tục!"), ("NARRATOR", "Hạnh nói."), ("NARRATOR", "Trời tối rồi."))),
    "kana with a voicing mark": (
        "「がんばって!」とジョンが言った。\n\nグラスが割れた。",
        _rows(("SPOKEN", "がんばって!"), ("NARRATOR", "とジョンが言った。"), ("NARRATOR", "グラスが割れた。"))),
    "hangul as jamo": (
        "“빨리 가자!” 민수가 말했다.\n\n문이 닫혔다.",
        _rows(("SPOKEN", "빨리 가자!"), ("NARRATOR", "민수가 말했다."), ("NARRATOR", "문이 닫혔다."))),
    "the same word in both roles": (
        "“Olé!” José said.\n\nOlé was painted there.\n\n“Olé!” José said.",
        _rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said."), ("NARRATOR", "Olé was painted there."),
              ("SPOKEN", "Olé!"), ("NARRATOR", "José said."))),
}

# Each reply breaks one rule, with an accented letter in a row that it does not break.
WRONG = {
    "narration joined to speech": (
        ISSUE, _rows(("NARRATOR", "Mara sáid it. Run!"), ("NARRATOR", "Bob said.")),
        [("crosses_quote_boundary", 1)]),
    "speech joined to its tag": (
        "The café closed.\n\n“Olé!” José said.",
        _rows(("NARRATOR", "The café closed."), ("SPOKEN", "Olé! José said.")),
        [("crosses_quote_boundary", 2)]),
    "a delimiter inside a row": (
        "The café closed.\n\n“Olé!” José said.",
        _rows(("NARRATOR", "The café closed."), ("NARRATOR", "“Olé!” José said.")),
        [("mixed_quote_region", 2)]),
    "speech as narration": (
        "The café closed.\n\n“Olé!” José said.",
        _rows(("NARRATOR", "The café closed."), ("NARRATOR", "Olé!"), ("NARRATOR", "José said.")),
        [("quote_region_misclassified", 2)]),
    "narration as speech": (
        "The café closed.\n\n“Olé!” José said.",
        _rows(("SPOKEN", "The café closed."), ("SPOKEN", "Olé!"), ("NARRATOR", "José said.")),
        [("quote_region_misclassified", 1)]),
}


class LetterEncodingTests(unittest.TestCase):
    def test_a_faithful_reply_passes_in_every_encoding(self):
        for name, (source, rows) in FAITHFUL.items():
            for source_form, encode_source in FORMS.items():
                for reply_form, encode_reply in FORMS.items():
                    for mode in MODES:
                        with self.subTest(name, source=source_form, reply=reply_form, mode=mode):
                            report = _check(encode_source(source), _encode_rows(rows, encode_reply), mode)
                            self.assertEqual([], _codes(report))

    def test_a_wrong_split_is_refused_with_the_same_row_in_every_encoding(self):
        for name, (source, rows, expected) in WRONG.items():
            for source_form, encode_source in FORMS.items():
                for reply_form, encode_reply in FORMS.items():
                    for mode in MODES:
                        with self.subTest(name, source=source_form, reply=reply_form, mode=mode):
                            report = _check(encode_source(source), _encode_rows(rows, encode_reply), mode)
                            self.assertEqual(expected, _codes(report))

    def test_a_wrong_or_missing_accent_is_not_an_encoding(self):
        for typed in ("Mara sàid it.", "Mara sâid it.", "Mara said it."):
            rows = [{"type": "NARRATOR", "text": typed}, *ISSUE_ROWS[1:]]
            with self.subTest(typed=typed):
                findings, _ = pq._quote_region_findings(_nfd("à â. ") + _nfc(ISSUE), _encode_rows(rows, _nfc))
                self.assertIn(("crosses_quote_boundary", 1), _codes({"findings": findings}))
                if typed != "Mara said it.":
                    findings, _ = pq._quote_region_findings(_nfd("à â. " + ISSUE), _encode_rows(rows, _nfc))
                    self.assertIn(("crosses_quote_boundary", 1), _codes({"findings": findings}))

    def test_a_wrong_accent_that_case_folds_into_marks_is_still_wrong(self):
        """`ΐ` and `ῗ` fold to the same letter with different marks, and a comparison without marks sees one letter."""
        source = _nfd("Ταΐστε όλους.\n\n“Ναι!” είπε.")
        for word, expected in (("Ταΐστε", []), ("Ταῗστε", [("crosses_quote_boundary", 1)])):
            rows = _rows(("NARRATOR", f"{word} όλους."), ("SPOKEN", "Ναι!"), ("NARRATOR", "είπε."))
            with self.subTest(word=word):
                findings, _ = pq._quote_region_findings(source, _encode_rows(rows, _nfc))
                self.assertEqual(expected, _codes({"findings": findings}))

    def test_a_reply_in_another_case_takes_the_encoding_and_keeps_its_case(self):
        source = "CHAPITRE DEUX, L’ÉTÉ.\n\n“Olé!” José said."
        rows = _rows(("NARRATOR", "Chapitre deux, l’été."), ("SPOKEN", "Olé!"), ("NARRATOR", "José said."))
        for source_form, encode_source in FORMS.items():
            for reply_form, encode_reply in FORMS.items():
                with self.subTest(source=source_form, reply=reply_form):
                    self.assertEqual([], _codes(_check(encode_source(source), _encode_rows(rows, encode_reply), "llm")))
        self.assertEqual(
            _nfd("Chapitre deux, l’été."),
            match._get_source_spelled_rows(_nfd(source), _encode_rows(rows, _nfc))[0]["text"])

    def test_only_letters_that_differ_change_and_the_reply_is_left_alone(self):
        source = _nfd("José’s café -- “Olé!”")
        reply = _rows(("NARRATOR", _nfc("José's  café —")), ("SPOKEN", _nfc("Olé!")))
        before = [dict(row) for row in reply]
        rows = match._get_source_spelled_rows(source, reply)
        self.assertEqual([_nfd("José's  café —"), _nfd("Olé!")], [row["text"] for row in rows])
        self.assertEqual(before, reply)
        # `ß` folds to two letters. Its marks are stored in another order here, and it must come back once.
        self.assertEqual("Stra\u00df\u0301\u0323e.", match._get_source_spelled_rows(
            "Stra\u00df\u0301\u0323e.", _rows(("NARRATOR", "Stra\u00df\u0323\u0301e.")))[0]["text"])

    def test_rows_that_need_no_change_are_returned_as_they_are(self):
        for source, rows in ((_nfc(ISSUE), _encode_rows(ISSUE_ROWS, _nfc)), (_nfd(ISSUE), _encode_rows(ISSUE_ROWS, _nfd)),
                             (_nfd("á"), []), ("", _rows(("NARRATOR", _nfd("á")))), (_nfd("á"), [None, {"type": "NARRATOR"}])):
            with self.subTest(source=source, rows=rows):
                self.assertIs(rows, match._get_source_spelled_rows(source, rows))

    def test_a_reply_copied_from_a_source_with_both_encodings_passes_as_typed(self):
        """Without the narration, `Olé` is placed at the narrated copy, which has the other encoding."""
        source = _nfc("Olé was sung.\n\n") + _nfd("“Olé!” José said.")
        reply = _encode_rows(_rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said.")), _nfd)
        self.assertEqual(_nfc("Olé!"), match._get_source_spelled_rows(source, reply)[0]["text"])
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, reply))
        # The second reading keeps the controls of the run.
        source, reply = source + " “Go!”", [*reply, {"type": "NARRATOR", "text": "Go!"}]
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, reply, quoted_must_be_spoken=False))
        self.assertIn(("quote_region_misclassified", 3), _codes({"findings": pq._quote_region_findings(source, reply)[0]}))

    def test_the_controls_and_the_analysis_of_the_caller_still_apply(self):
        source = _nfd("“Olé!” José said. “Go!”")
        rows = _encode_rows(_rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said."), ("NARRATOR", "Go!")), _nfc)
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, quoted_must_be_spoken=False))
        source = _nfd("“Olé!” José said.")
        rows = _encode_rows(_rows(("NARRATOR", "Olé!"), ("NARRATOR", "José said.")), _nfc)
        # An analysis whose only region is narration makes the same rows right.
        analysis = {"regions": [{"type": "NARRATOR", "text": _nfd("Olé! José said.")}]}
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, analysis))
        self.assertEqual([("quote_region_misclassified", 1)],
                         _codes({"findings": pq._quote_region_findings(source, rows)[0]}))

    def test_nfc_text_never_pays_for_an_offset_map(self):
        with mock.patch.object(match, "_normalized_with_offsets", side_effect=AssertionError("mapped")):
            self.assertEqual(([], "ran"), pq._quote_region_findings(_nfc(ISSUE), _encode_rows(ISSUE_ROWS, _nfc)))

    def test_step1_accepts_the_first_reply_and_the_saved_rows_resume(self):
        for source_form, encode_source in FORMS.items():
            for reply_form, encode_reply in FORMS.items():
                with self.subTest(source=source_form, reply=reply_form):
                    source, reply = encode_source(ISSUE), _encode_rows(ISSUE_ROWS, encode_reply)
                    attempts = []
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = tp.segment_chunk_adaptively(
                            _stub_client([reply]), "stub-model", source, _llm_params(), attempt_sink=attempts)
                    self.assertEqual(["accepted"], [attempt["outcome"] for attempt in attempts])
                    self.assertEqual(_encode_rows(ISSUE_ROWS, _nfc), [
                        {"type": row["type"], "text": _nfc(row["text"])} for row in result])
                    for counts in (None, [len(result)]):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            result, [source], 1, segment_controls={"segmentation": "llm"}, quote_resolutions=[None],
                            resolutions=["clean"], segment_chunk_counts=counts))


WORDS = ("café", "Où", "señor", "tiếp", "がんばって", "닫혔다", "Zoé", "plain", "naïve", "ÉTÉ")
TURN = st.tuples(st.booleans(), st.lists(st.sampled_from(WORDS), min_size=1, max_size=4))


class LetterEncodingPropertyTests(unittest.TestCase):
    @example(turns=[(False, ["Zoé"]), (True, ["plain"])], source_form="nfd", reply_form="nfc")
    @given(turns=st.lists(TURN, min_size=1, max_size=5), source_form=st.sampled_from(sorted(FORMS)),
           reply_form=st.sampled_from(sorted(FORMS)))
    def test_the_encoding_never_changes_the_verdict(self, turns, source_form, reply_form):
        """Right roles pass and swapped roles are refused, whatever encoding the source and the reply use."""
        rows = [{"type": "SPOKEN" if spoken else "NARRATOR", "text": f"{' '.join(words)} n{number}."}
                for number, (spoken, words) in enumerate(turns)]
        source = "\n\n".join(f"“{row['text']}”" if row["type"] == "SPOKEN" else row["text"] for row in rows)
        source, reply = FORMS[source_form](source), _encode_rows(rows, FORMS[reply_form])
        if not any(spoken for spoken, _ in turns):
            return
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, reply))
        swapped = [{**row, "type": "NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN"} for row in reply]
        self.assertEqual(
            [("quote_region_misclassified", number) for number in range(1, len(rows) + 1)],
            _codes({"findings": pq._quote_region_findings(source, swapped)[0]}))


if __name__ == "__main__":
    unittest.main()
