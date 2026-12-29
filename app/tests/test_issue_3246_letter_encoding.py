"""Regression tests for #3246: a reply may encode `á` in another way than the book.

`á` is one character (NFC) or `a` and a combining mark (NFD). The Step 1 quote
gate refused every row whose encoding differed from the source. Synthetic text
only (Rule 27).
"""
import contextlib
import io
import itertools
import json
import sys
import unicodedata
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import chunk_quality
import pass_quality as pq
import roxy_quote_region_match as match
from script_repair import build_deterministic_repair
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
    return [{key: value if key == "type" else form(value) for key, value in row.items()} for row in rows]


def _get_encodings(letter):
    """Every canonically equal spelling: whole, in pieces, and with the marks in another order."""
    base, *marks = _nfd(letter)
    return {spelling for order in itertools.permutations(marks) for cut in range(len(marks) + 1)
            for spelling in (_nfc(base + "".join(order[:cut])) + "".join(order[cut:]),)
            if _nfc(spelling) == _nfc(letter)} | {letter}


def _count_searches(source, rows):
    """-> how often `_get_source_spelled_rows` calls `str.find`. A clock would depend on the load of the machine."""
    count = 0

    def on_event(_frame, event, function):
        nonlocal count
        count += event == "c_call" and function.__name__ == "find"

    before = sys.getprofile()
    sys.setprofile(on_event)
    try:
        match._get_source_spelled_rows(source, rows)
    finally:
        sys.setprofile(before)
    return count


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
    "Russian": (
        "“Идёшь, твой ёжик?” спросил Юрий.\n\nЙогурт стоял на столе.",
        _rows(("SPOKEN", "Идёшь, твой ёжик?"), ("NARRATOR", "спросил Юрий."), ("NARRATOR", "Йогурт стоял на столе."))),
    "Ukrainian": (
        "“Їдьмо!” сказав Юрій.\n\nКиїв чекав.",
        _rows(("SPOKEN", "Їдьмо!"), ("NARRATOR", "сказав Юрій."), ("NARRATOR", "Київ чекав."))),
    "printed speaker labels": (
        "The café closed.\n\nJosé: “Olé, Zoé!”\n\nЮрий: “Run!”\n\nZoé: “…”",
        [{"type": "NARRATOR", "text": "The café closed."},
         {"type": "SPOKEN", "text": "Olé, Zoé!", "source_label": "José"},
         {"type": "SPOKEN", "text": "Run!", "source_label": "Юрий:"},
         {"type": "SPOKEN", "text": "…", "source_label": "Zoé"}]),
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
    "a label with another accent": (
        "José: “Olé, Zoé!”\n\nThe café closed.",
        [{"type": "SPOKEN", "text": "Olé, Zoé!", "source_label": "Josè"}, {"type": "NARRATOR", "text": "The café closed."}],
        [("quote_region_misclassified", 1)]),
    "a label without its accent": (
        "José: “Olé, Zoé!”\n\nThe café closed.",
        [{"type": "SPOKEN", "text": "Olé, Zoé!", "source_label": "Jose"}, {"type": "NARRATOR", "text": "The café closed."}],
        [("quote_region_misclassified", 1)]),
    "a label with a compatibility letter": (
        "José: “Olé, Zoé!”\n\nThe café closed.",
        [{"type": "SPOKEN", "text": "Olé, Zoé!", "source_label": "Ｊosé"}, {"type": "NARRATOR", "text": "The café closed."}],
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

    def test_every_letter_takes_any_encoding_and_keeps_its_case(self):
        """The gate compares lower case, so the spelled row must equal the source there, and nowhere lose its own case."""
        pairs = 0
        for letter in map(chr, range(0xC0, 0x2200)):
            if _nfd(letter) == letter or not letter.isalpha():
                continue
            for cased in {_nfc(letter), _nfc(letter.upper()), _nfc(letter.lower()), _nfc(letter.title())}:
                if len(cased) > 1 or cased.lower() != _nfc(letter).lower():
                    continue  # The gate does not accept this pair in NFC either.
                for spelling in _get_encodings(letter):
                    spelled = match._make_row_speller(f"x {spelling}y")(f"{cased}y")
                    # The iota U+1FBE is its own lower case, so a capital iota in its place must change case.
                    kept = "ιy" if spelling == "\u1fbe" else f"{cased}y"
                    if (_nfc(spelled), spelled.lower()) != (kept, f"{spelling}y".lower()):
                        self.fail(f"{ascii(cased)} at {ascii(spelling)} became {ascii(spelled)}")
                    pairs += 1
        self.assertGreater(pairs, 3000)

    def test_a_row_is_placed_at_whole_words_only(self):
        """Each source holds the text of the row twice, first inside a word and in the other encoding."""
        for source, row, expected in (
                (_nfc("xá ") + _nfd("á!"), "á", _nfd("á")),
                (_nfc("áx ") + _nfd("á!"), "á", _nfd("á")),
                (_nfc("ßá ") + _nfd("sá!"), "sá", _nfd("sá")),  # `ß` folds to `ss`.
                (_nfd("á b"), "á", _nfd("á")),
                # A soft hyphen can stand between a letter and its mark. `ß` has no accent, so it only keeps its case.
                ("cafe\u00ad\u0301!", "café", "cafe\u00ad\u0301"),
                (_nfd("straße, á!"), "STRAẞE, Á", _nfd("STRAẞE, Á")),
                # A wrong accent in a row does not stop the letters after it.
                (_nfd("Ταΐστε όλους."), "Ταῗστε όλους.", _nfc("Ταῗστε ") + _nfd("όλους."))):
            with self.subTest(source=ascii(source), row=row):
                self.assertEqual(ascii(expected), ascii(match._make_row_speller(source)(_nfc(row))))

    def test_a_row_that_is_not_in_the_source_changes_nothing(self):
        spell = match._make_row_speller(_nfd("José ran. Zoé sat."))
        # The second search for one missing row takes another path than the first.
        for row, expected in (("Olé", "Olé"), ("…", "…"), ("José ran.", _nfd("José ran.")), ("Olé", "Olé"), ("", ""),
                              ("José ran.", "José ran."), ("Zoé sat.", _nfd("Zoé sat."))):
            with self.subTest(row=row):
                self.assertEqual(ascii(expected), ascii(spell(row)))

    def test_a_reply_in_another_case_passes_where_a_letter_is_only_partly_decomposed(self):
        cases = (
            ("“ĐƯỜNG LÊ\u0323!” HẠNH NÓI.\n\nÊ\u0323 RỒI.",
             _rows(("SPOKEN", "Đường lệ!"), ("NARRATOR", "Hạnh nói."), ("NARRATOR", "ệ rồi."))),
            ("“ĐƯỜNG LÊ\u0323 ca\u0301!” HẠNH NÓI.", _rows(("SPOKEN", "Đường lệ cá!"), ("NARRATOR", "Hạnh nói."))),
            ("\u1fbbΡΑ ΚΑΛΌ.\n\n“Ναι!” είπε.", _rows(("NARRATOR", "\u03acρα καλό."), ("SPOKEN", "Ναι!"), ("NARRATOR", "είπε."))),
            ("TEN \u212b AT CA\u0301FE.\n\n“Run!” Bob said.",
             _rows(("NARRATOR", "Ten \u00e5 at cáfe."), ("SPOKEN", "Run!"), ("NARRATOR", "Bob said."))),
            (_nfd("The café closed.\n\n“Olé!” José said."),
             _rows(("NARRATOR", "THE CAFÉ CLOSED."), ("SPOKEN", "OLÉ!"), ("NARRATOR", "JOSÉ SAID."))),
        )
        for source, rows in cases:
            with self.subTest(source=source):
                self.assertEqual(([], "ran"), pq._quote_region_findings(source, _encode_rows(rows, _nfc)))

    def test_a_compatibility_letter_is_not_an_encoding(self):
        """`ﬁ` and `fi`, or the two mu signs, look alike but are not canonically equal."""
        for printed, typed in (("The ﬁnal café.", "The final café."), ("Area x² at café.", "Area x2 at café."),
                               ("The café had 5 µm.", "The café had 5 μm."), ("The café had a ſong.", "The café had a song.")):
            rows = _rows(("NARRATOR", typed), ("SPOKEN", "Run!"), ("NARRATOR", "Bob said."))
            with self.subTest(typed=typed):
                findings, _ = pq._quote_region_findings(_nfd(f"{printed}\n\n“Run!” Bob said."), _encode_rows(rows, _nfc))
                self.assertIn(("crosses_quote_boundary", 1), _codes({"findings": findings}))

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
                             (_nfd("straße, á"), _rows(("NARRATOR", "STRAẞE"))),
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

    def test_an_nfc_reply_is_placed_in_its_own_role_where_the_source_holds_both_encodings(self):
        """With the narration before it edited or missing, `Olé!` is first placed at the narrated or printed copy."""
        said = _nfd("“Olé!” José said.")
        speech = _rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said."))
        edited, system = {"type": "NARRATOR", "text": "Olé was sang."}, {"type": "SYSTEM", "text": "Olé alert"}
        for source, rows, options in (
                (_nfc("Olé was sung.\n\n") + said, speech, {}),
                (_nfc("Olé was sung.\n\n") + said, [edited, *speech], {"quoted_must_be_spoken": False}),
                (_nfc("[Olé notice]\n\n") + said, [system, *speech], {"model_system": True}),
                # Nothing but `Olé` has an accent, so the first reading leaves the reply as it is.
                (_nfc("Olé was sung.\n\n") + _nfd("“Olé!” Bob said."), _rows(("SPOKEN", "Olé!"), ("NARRATOR", "Bob said.")), {}),
                # The row before it takes the encoding of the source in the first reading, and must keep it in the second.
                (_nfd("[Zoé alert]\n\n") + _nfc("Olé was sung.\n\n") + said,
                 [{"type": "SYSTEM", "text": "Zoé alert"}, *speech], {"model_system": True})):
            with self.subTest(rows=rows, options=options):
                rows = _encode_rows(rows, _nfc)
                self.assertEqual(([], "ran"), pq._quote_region_findings(_nfc(source), rows, **options))
                self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, **options))
        # The second reading reads each role from the regions of the caller, and a region ends the word before it.
        regions = [{"type": "SPOKEN", "text": _nfc("Olé")}, {"type": "NARRATOR", "text": _nfc("Zoé")},
                   {"type": "SPOKEN", "text": _nfd("Zoé")}, {"type": "NARRATOR", "text": _nfd("Olé")}]
        source = " ".join(region["text"] for region in regions)
        rows = json.loads(json.dumps(_rows(("SPOKEN", "Zoé"), ("NARRATOR", "Olé"), ("SYSTEM", "Olé"))))
        self.assertEqual([_nfd("Zoé"), _nfd("Olé"), "Olé"], [
            row["text"] for row in match._get_role_spelled_rows(source, rows, json.loads(json.dumps({"regions": regions})))])
        source = _nfc("Olé was sung.\n\n") + said
        rows = _encode_rows(_rows(("NARRATOR", "Olé!"), ("NARRATOR", "José said.")), _nfc)
        analysis = {"regions": [{"type": "NARRATOR", "text": _nfd("Olé! José said.")}]}
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, analysis))
        # The second reading does not let a wrong role pass.
        rows = _encode_rows(_rows(("NARRATOR", "Olé!"), ("NARRATOR", "José said."), ("SPOKEN", "Olé was sung.")), _nfc)
        for source in (said + "\n\n" + _nfc("Olé was sung."), _nfc(said + "\n\nOlé was sung.")):
            with self.subTest(source=source):
                self.assertEqual([("quote_region_misclassified", 1), ("quote_region_misclassified", 3)],
                                 _codes({"findings": pq._quote_region_findings(source, rows)[0]}))

    def test_a_row_that_is_not_text_gets_the_same_findings_in_every_encoding(self):
        for broken in (None, "Olé", {"type": "NARRATOR"}, {"type": "NARRATOR", "text": 3}, {"type": ["SPOKEN"], "text": "Olé!"}):
            verdicts = []
            for source_form, reply_form in itertools.product(FORMS.values(), repeat=2):
                rows = [broken, *_encode_rows(_rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said.")), reply_form)]
                source = source_form("Olé was sung.\n\n“Olé!” José said.")
                verdicts.append(_codes({"findings": pq._quote_region_findings(source, rows)[0]}))
            with self.subTest(broken=broken):
                self.assertEqual([verdicts[0]] * len(verdicts), verdicts)
        # The second reading looks up the role, and a list cannot be a key.
        source = _nfc("Olé was sung.\n\n") + _nfd("“Olé!” José said.")
        findings, _ = pq._quote_region_findings(source, [{"type": ["SPOKEN"], "text": _nfc("Olé! José")}])
        self.assertEqual([("crosses_quote_boundary", 1)], _codes({"findings": findings}))

    def test_short_rows_are_placed_without_a_search_at_every_letter(self):
        # A row that is only found inside a word goes on at the next word.
        self.assertLess(_count_searches(_nfd("á" * 3000 + " “Run!”"), _rows(*[("NARRATOR", "á" * size) for size in range(1, 60)])), 400)
        # A row that is nowhere is searched for once, although each word begins like it.
        self.assertLess(_count_searches(_nfd("áb " * 1000 + "“Run!”"), _rows(*[("NARRATOR", "á")] * 60)), 1200)

    def test_cyrillic_letters_are_compared_composed(self):
        get = chunk_quality.get_unsupported_cyrillic_characters
        for source_form, reply_form in itertools.product((_nfc, _nfd), repeat=2):
            with self.subTest(source=source_form.__name__, reply=reply_form.__name__):
                self.assertEqual([], get(source_form("Йогурт, ёж и Київ"), reply_form("йОГУРТ, ЁЖ И КИЇВ")))
                # A new mark on a letter of the source is a new letter.
                self.assertEqual(["Й", "ё"], get(source_form("Инок ест"), reply_form("Йнок ёст")))
        self.assertEqual((["н"], []), (get("\u1d78", "н"), get("x", "\u1d78")))  # A superscript is not the letter.

    def test_the_controls_and_the_analysis_of_the_caller_still_apply(self):
        source = _nfd("“Olé!” José said. “Go!”")
        rows = _encode_rows(_rows(("SPOKEN", "Olé!"), ("NARRATOR", "José said."), ("NARRATOR", "Go!")), _nfc)
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, quoted_must_be_spoken=False))
        source = _nfd("The café closed.\n\n“Olé!” José said.")
        rows = _encode_rows(_rows(("SPOKEN", "The café closed."), ("SPOKEN", "Olé!"), ("NARRATOR", "José said.")), _nfc)
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, unquoted_must_be_narrator=False))
        self.assertEqual([("quote_region_misclassified", 1)], _codes({"findings": pq._quote_region_findings(source, rows)[0]}))
        source = _nfd("[Olé notice]\n\n“Olé!” José said.")
        rows = _encode_rows(_rows(("SYSTEM", "Olé alert"), ("SPOKEN", "Olé!"), ("NARRATOR", "José said.")), _nfc)
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, model_system=True))
        self.assertIn(("crosses_quote_boundary", 1), _codes({"findings": pq._quote_region_findings(source, rows)[0]}))
        source = _nfd("“Olé!” José said.")
        rows = _encode_rows(_rows(("NARRATOR", "Olé!"), ("NARRATOR", "José said.")), _nfc)
        # An analysis whose only region is narration makes the same rows right.
        analysis = {"regions": [{"type": "NARRATOR", "text": _nfd("Olé! José said.")}]}
        self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows, analysis))
        self.assertEqual([("quote_region_misclassified", 1)],
                         _codes({"findings": pq._quote_region_findings(source, rows)[0]}))

    def test_nfc_text_never_pays_for_an_offset_map(self):
        with mock.patch.object(match, "_normalized_with_offsets", side_effect=AssertionError("mapped")):
            # `…` and `²` are NFC, but not NFKC.
            self.assertEqual(([], "ran"), pq._quote_region_findings(
                _nfc(ISSUE) + " x²…", _encode_rows([*ISSUE_ROWS[:2], {"type": "NARRATOR", "text": "Bob said. x²…"}], _nfc)))

    def test_rows_are_judged_again_only_if_they_fail_and_another_spelling_exists(self):
        wrong = _rows(("NARRATOR", "Mara sáid it. Run!"), ("NARRATOR", "Bob said."))
        for source, rows, readings, indexes in (
                (_nfd(ISSUE), ISSUE_ROWS, 1, 1), (_nfc(ISSUE), wrong, 1, 0), (_nfd(ISSUE), wrong, 2, 1),
                (_nfd(ISSUE) + _nfc(" Olé!"), wrong, 2, 3)):
            with (mock.patch.object(match, "_get_typed_quote_region_findings",
                                    wraps=match._get_typed_quote_region_findings) as judge,
                  mock.patch.object(match, "_make_row_speller", wraps=match._make_row_speller) as speller,
                  self.subTest(source=ascii(source), rows=rows)):
                pq._quote_region_findings(source, _encode_rows(rows, _nfc))
                self.assertEqual((readings, indexes), (judge.call_count, speller.call_count))

    def test_step1_accepts_the_first_reply_and_the_saved_rows_resume(self):
        for name in ("issue", "printed speaker labels", "Russian", "Ukrainian", "two marks on one letter"):
            text, rows = FAITHFUL[name]
            for (source_form, encode_source), (reply_form, encode_reply) in itertools.product(FORMS.items(), repeat=2):
                with self.subTest(name, source=source_form, reply=reply_form):
                    source, reply = encode_source(text), _encode_rows(rows, encode_reply)
                    attempts = []
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = tp.segment_chunk_adaptively(
                            _stub_client([reply]), "stub-model", source, _llm_params(), attempt_sink=attempts)
                    self.assertEqual(["accepted"], [attempt["outcome"] for attempt in attempts])
                    self.assertEqual(_encode_rows(rows, _nfc), [
                        {key: _nfc(row[key]) for key in ("type", "text", "source_label") if key in row} for row in result])
                    for counts in (None, [len(result)]):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            result, [source], 1, segment_controls={"segmentation": "llm"}, quote_resolutions=[None],
                            resolutions=["clean"], segment_chunk_counts=counts))


class ScriptRepairEncodingTests(unittest.TestCase):
    """#4501. Repair runs before the Step 1 fidelity checks."""

    def test_only_the_source_backed_corrections_change_the_reply(self):
        source = "Été. Мой ёж. Take a nap\u0332 at the café. Ёлка."
        for encode in FORMS.values():
            # Keep the soft hyphen, underline and Latin accent beside the Cyrillic lookalikes.
            reply = encode("Été. Мой ёж. Ta\u00adke a пар\u0332 at the сafé. Ёлка.")
            expected = reply.replace("пар", "nap").replace("с", "c")
            rows = _rows(("NARRATOR", reply))
            repair = build_deterministic_repair(rows, source)
            self.assertEqual([], repair["unresolved"])
            self.assertEqual(reply, rows[0]["text"])
            self.assertEqual(_rows(("NARRATOR", expected)), repair["entries"])
            self.assertEqual([{"type": "unicode_homoglyph", "entry_number": 1,
                               "before": reply, "after": expected}], repair["changes"])

    def test_a_different_word_still_needs_source_evidence(self):
        for source, reply, reason in (
                ("и", "й", "unsupported_cyrillic_character"),
                ("Е", "Ё", "unsupported_cyrillic_character"),
                ("Мой ёж", "Мой еж", "unsupported_cyrillic_character"),
                ("Мой ёж", "Мой йож", "unsupported_cyrillic_character"),
                ("Мой file", "Мой ｆilе", "candidate_not_in_source"),
                ("Мой café", "Мой сafè", "candidate_not_in_source")):
            for encode in FORMS.values():
                with self.subTest(source=source, reply=reply, encoding=encode.__name__):
                    rows = _rows(("NARRATOR", encode(reply)))
                    repair = build_deterministic_repair(rows, source)
                    self.assertEqual([reason], [item["reason"] for item in repair["unresolved"]])
                    self.assertEqual([], repair["changes"])
                    self.assertEqual(rows, repair["entries"])

    @example(kept="Мой ёж идёт", missing="домой", source_form="nfc", reply_form="nfd")
    @given(kept=st.sampled_from(("Юрий", "Ёлка", "Київ", "Їжак", "Йогурт", "ёлка и чай")),
           missing=st.sampled_from(("домой", "café", "Zoé", "tiếp", "naïve")),
           source_form=st.sampled_from(sorted(FORMS)), reply_form=st.sampled_from(sorted(FORMS)))
    def test_missing_words_and_changed_accents_reach_the_fidelity_check_and_fail(
            self, kept, missing, source_form, reply_form):
        for source, reply, code in (
                (f"{kept} {missing}.", f"{kept}.", "low_source_token_recall"),
                (f"Été. {kept}.", f"Êté. {kept}.", "unsupported_unicode_character")):
            rows = _rows(("NARRATOR", FORMS[reply_form](reply)))
            attempts = []
            with contextlib.redirect_stdout(io.StringIO()):
                result = tp.segment_chunk(_stub_client(itertools.repeat(rows)), "stub-model", FORMS[source_form](source),
                                          _llm_params(), max_retries=1, attempt_sink=attempts)
            self.assertEqual([], result)
            self.assertEqual("quality_rejected", attempts[0]["outcome"])
            self.assertIn(code, attempts[0]["failure_codes"])

    @example(words=["Йогурт", "Мой", "ёж", "Ёлка"], source_form="nfc", reply_form="nfd")
    @given(words=st.lists(st.sampled_from(("Юрий", "Ёлка", "Київ", "Їжак", "быў", "цёплы", "Ѓорѓи",
                                          "café", "Zoé", "tiếp", "naïve")), min_size=1, max_size=6),
           source_form=st.sampled_from(sorted(FORMS)), reply_form=st.sampled_from(sorted(FORMS)))
    def test_repair_keeps_faithful_spelling_and_refuses_an_invented_word(self, words, source_form, reply_form):
        sentence = " ".join(words)
        source = FORMS[source_form](sentence)
        reply = FORMS[reply_form](sentence)
        repair = build_deterministic_repair([{"text": reply}], source)
        self.assertEqual([], repair["unresolved"])
        self.assertEqual([], repair["changes"])
        self.assertEqual([{"text": reply}], repair["entries"])
        changed = build_deterministic_repair([{"text": reply + " " + FORMS[reply_form]("чужой")}], source)
        self.assertEqual(["unsupported_cyrillic_character"], [item["reason"] for item in changed["unresolved"]])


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

    @example(turns=[(False, ["Olé"]), (True, ["Olé"])], source_form="mixed", reply_form="nfc", edits=[(True, False), (False, True)])
    @given(turns=st.lists(st.tuples(st.booleans(), st.lists(st.sampled_from(("Olé", "Zoé", "l’été", "go")), min_size=1, max_size=3)),
                          min_size=1, max_size=5),
           source_form=st.sampled_from(sorted(FORMS)), reply_form=st.sampled_from(sorted(FORMS)),
           edits=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=5, max_size=5))
    def test_no_encoding_lets_a_reply_pass_that_nfc_refuses(self, turns, source_form, reply_form, edits):
        """Some rows are missing or have the other role, and the same few words come back in both roles."""
        rows = [{"type": "SPOKEN" if spoken else "NARRATOR", "text": f"{' '.join(words)}."} for spoken, words in turns]
        source = "\n\n".join(f"“{row['text']}”" if row["type"] == "SPOKEN" else row["text"] for row in rows)
        other = {"SPOKEN": "NARRATOR", "NARRATOR": "SPOKEN"}
        reply = [{**row, "type": other[row["type"]] if swap else row["type"]}
                 for row, (drop, swap) in zip(rows, edits, strict=False) if not drop]
        if pq._quote_region_findings(_nfc(source), _encode_rows(reply, _nfc))[0]:
            self.assertNotEqual([], pq._quote_region_findings(
                FORMS[source_form](source), _encode_rows(reply, FORMS[reply_form]))[0])


if __name__ == "__main__":
    unittest.main()
