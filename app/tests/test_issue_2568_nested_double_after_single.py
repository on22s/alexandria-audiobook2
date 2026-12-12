"""#2568: a double-quoted follow-up must not turn a nested quotation into speech.

`‘I told him “go” before dawn.␩That was the last time I saw him.’ “Let me in,”
Mara said.` holds a single-quoted speech that nests `“go”`, then a separate
double-quoted speech. The adoption veto saw `“Let me in,”` outside the single
span and adopted nothing, so `“go”` became top-level speech: the inside-out
rows passed both gate paths and `/api/generate_script/inject` saved them,
while the completed outer speech was refused. A span that
`is_speech_shaped_single_span` accepts is now adopted beside double-quoted
speech; a quotation in a double-quoted book's narration is not, apart from
the shapes where the model chooses the role (#2861). All text is synthetic.
"""
import contextlib
import io
import json
import unittest
from pathlib import Path

import pass_quality as pq
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import quote_regions_decision

try:
    from pass_quality import is_speech_shaped_single_span
except ImportError:  # an older tree: the behaviour tests still run there
    is_speech_shaped_single_span = None
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

FIRST = "I told him “go” before dawn."
SECOND = "That was the last time I saw him."
TAIL = " “Let me in,” Mara said."
OUTER = {"curly": ("‘", "’"), "straight": ("'", "'")}


def _source(opener, closer, closed=True):
    return f"{opener}{FIRST} {SECOND}{closer if closed else ''}{TAIL}"


ENDING = [{"type": "SPOKEN", "text": "Let me in,"}, {"type": "NARRATOR", "text": "Mara said."}]
INSIDE_OUT = [{"type": "NARRATOR", "text": "I told him"},
              {"type": "SPOKEN", "text": "go"},
              {"type": "NARRATOR", "text": f"before dawn. {SECOND}"}] + ENDING
COMPLETED = [{"type": "SPOKEN", "text": f"{FIRST} {SECOND}"}] + ENDING


def _codes(report):
    return {finding["code"] for finding in report["findings"]}


def _decide(source):
    analysis = analyze_outer_quote_regions(source)
    with contextlib.redirect_stdout(io.StringIO()):
        decisions = {mode: quote_regions_decision(mode, source, analysis)
                     for mode in ("auto", "lexical", "quotes")}
    return analysis, decisions


class NestedQuoteBesideDoubleSpeechTests(unittest.TestCase):
    def _gate(self, source, rows):
        analysis = analyze_outer_quote_regions(source)
        return (validate_segment_quality(source, rows),
                validate_segment_quality(source, rows, quote_analysis=analysis))

    def test_the_outer_speech_is_adopted_and_split_from_the_follow_up(self):
        for label, (opener, closer) in OUTER.items():
            with self.subTest(outer=label):
                source = _source(opener, closer)
                analysis = analyze_outer_quote_regions(source)
                closer_at = len(opener) + len(FIRST) + 1 + len(SECOND)
                self.assertEqual([(0, 1, closer_at, closer_at)],
                                 analysis["adopted_single_quote_spans"])
                self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
                self.assertEqual(
                    [{"type": "SPOKEN", "text": f"I told him go before dawn. {SECOND}"},
                     {"type": "SPOKEN", "text": "Let me in,"},
                     {"type": "NARRATOR", "text": "Mara said."}],
                    analysis["regions"])

    def test_the_inside_out_rows_fail_both_gate_paths(self):
        for label, (opener, closer) in OUTER.items():
            for path, report in zip(("analysis-free", "analysis-backed"),
                                    self._gate(_source(opener, closer), INSIDE_OUT)):
                with self.subTest(outer=label, gate=path):
                    self.assertFalse(report["passed"])
                    self.assertIn("quote_region_misclassified", _codes(report))

    def test_the_completed_outer_speech_passes_both_gate_paths(self):
        for label, (opener, closer) in OUTER.items():
            for path, report in zip(("analysis-free", "analysis-backed"),
                                    self._gate(_source(opener, closer), COMPLETED)):
                with self.subTest(outer=label, gate=path):
                    self.assertTrue(report["passed"], report["findings"])

    def test_split_speech_keeps_its_nested_marks_in_either_row(self):
        for opener, closer in OUTER.values():
            for first, second in ((FIRST, SECOND), (SECOND, FIRST)):
                for gap in (" ", "\u2029"):
                    for follow in ("", TAIL):
                        source = f"{opener}{first}{gap}{second}{closer}{follow}"
                        rows = [{"type": "SPOKEN", "text": part} for part in (first, second)]
                        if follow:
                            rows.extend(ENDING)
                        with self.subTest(source=source):
                            for report in self._gate(source, rows):
                                self.assertTrue(report["passed"], report["findings"])
                            # A real delimiter on a different row is still an error.
                            extra = [{**rows[0], "text": f"“{first}”"}, *rows[1:]]
                            for report in self._gate(source, extra):
                                self.assertIn("mixed_quote_region", _codes(report))

    def test_repeated_nested_words_do_not_license_outer_delimiters(self):
        for source, index, rows in (
                ("‘I said “go” before dawn. Another.’ “go”", 1,
                 [{"type": "SPOKEN", "text": "I said “go” before dawn. Another."},
                  {"type": "SPOKEN", "text": "go"}]),
                (f"“go” he cried. ‘{FIRST}’{TAIL}", 0,
                 [{"type": "SPOKEN", "text": "go"},
                  {"type": "NARRATOR", "text": "he cried."},
                  {"type": "SPOKEN", "text": "I told him"},
                  {"type": "SPOKEN", "text": "“go” before dawn."}] + ENDING)):
            with self.subTest(source=source):
                for report in self._gate(source, rows):
                    self.assertTrue(report["passed"], report["findings"])
                marked = rows.copy()
                marked[index] = {"type": "SPOKEN", "text": "“go”"}
                for report in self._gate(source, marked):
                    self.assertFalse(report["passed"])
                    self.assertIn(("mixed_quote_region", index + 1),
                                  [(f["code"], f.get("entry_number")) for f in report["findings"]])

    def test_speech_after_a_tag_colon_or_ending_inside_a_pair(self):
        for opener, closer in OUTER.values():
            for lead, words in (("She said: ", "I told him “go”."),
                                ("Mara whispered: ", "I told him “go”."),
                                ("", "I told him “go.”"), ("", 'I told him "go."')):
                source = f"{lead}{opener}{words}{closer}{TAIL}"
                with self.subTest(source=source):
                    analysis, decisions = _decide(source)
                    self.assertTrue(analysis["adopted_single_quote_spans"])
                    prefix = [{"type": "NARRATOR", "text": lead.strip()}] if lead else []
                    correct = prefix + [{"type": "SPOKEN", "text": words}] + ENDING
                    stripped = prefix + [{"type": "SPOKEN", "text": "I told him go."}] + ENDING
                    self.assertEqual((stripped, "quote_presegmented"), decisions["quotes"])
                    for mode in ("auto", "lexical"):
                        self.assertEqual((None, None), decisions[mode])
                    for report in self._gate(source, correct):
                        self.assertTrue(report["passed"], report["findings"])
                    wrong = [{"type": "NARRATOR", "text": lead + "I told him"},
                             {"type": "SPOKEN", "text": "go."}] + ENDING
                    for report in self._gate(source, wrong):
                        self.assertFalse(report["passed"])
                        self.assertIn("quote_region_misclassified", _codes(report))

    def test_the_unclosed_variant_refuses_both_competing_splits(self):
        for label, (opener, closer) in OUTER.items():
            source = _source(opener, closer, closed=False)
            analysis = analyze_outer_quote_regions(source)
            self.assertEqual([], analysis["adopted_single_quote_spans"])
            self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
            for rows_label, rows in (("inside-out", INSIDE_OUT), ("completed", COMPLETED)):
                for path, report in zip(("analysis-free", "analysis-backed"),
                                        self._gate(source, rows)):
                    with self.subTest(outer=label, rows=rows_label, gate=path):
                        self.assertFalse(report["passed"])

    def test_a_quotation_in_narration_stays_unadopted_beside_a_speech(self):
        # One chunk holds both shapes: only the speech is adopted, and the
        # narration's quotation keeps main's regions.
        narration = "He read ‘the sign said “closed”’ twice. "
        speech = f"‘{FIRST}’"
        source = narration + speech + TAIL
        analysis = analyze_outer_quote_regions(source)
        opener = len(narration)
        self.assertEqual([(opener, opener + 1, opener + 1 + len(FIRST), opener + 1 + len(FIRST))],
                         analysis["adopted_single_quote_spans"])
        self.assertEqual(
            [{"type": "NARRATOR", "text": "He read ‘the sign said"},
             {"type": "SPOKEN", "text": "closed"},
             {"type": "NARRATOR", "text": "’ twice."},
             {"type": "SPOKEN", "text": "I told him go before dawn."},
             {"type": "SPOKEN", "text": "Let me in,"},
             {"type": "NARRATOR", "text": "Mara said."}],
            analysis["regions"])

    def test_a_plain_sibling_of_the_adopted_speech_stays_unadopted(self):
        # Only a span that nests a pair can be adopted. The plain sibling is
        # reported as unadopted, so "quotes" mode does not certify the split.
        speech = f"‘{FIRST}’"
        source = f"{speech} ‘Wait here.’{TAIL}"
        analysis = analyze_outer_quote_regions(source)
        sibling = len(speech) + 1
        self.assertEqual([(0, 1, len(speech) - 1, len(speech) - 1)],
                         analysis["adopted_single_quote_spans"])
        self.assertEqual([(sibling, sibling + 1, sibling + 11, sibling + 11)],
                         analysis["unadopted_single_quote_spans"])

    def test_a_title_or_narration_quotation_in_a_double_quoted_book_stays_unadopted(self):
        for source in (
            "He read ‘the sign said “closed”’ twice." + TAIL,
            "He read ‘Who Said “No”?’ twice." + TAIL,
            "He read\t‘Who Said “No”?’ twice." + TAIL,
            # Hard-wrapped text: one line break after a word is a space.
            "He read\n‘Who Said “No”?’ twice." + TAIL,
            "He read the old\n‘Who Said “No”?’ poster twice." + TAIL,
            "He read\r\n‘Who Said “No”?’ twice." + TAIL,
            "Later, ‘the sign said “closed”’ was all he read." + TAIL,
            "Room 9 ‘the sign said “closed” first.’ was shut." + TAIL,
            # Text quoted after a colon may be an inscription (#2690).
            "The sign said: ‘Use the “East” door!’" + TAIL,
            "Mara\n\nsaid: ‘Use the “East” door!’" + TAIL,
            "She said nothing. The sign read: ‘Use the “East” door!’" + TAIL,
            "The sign read: \u2018Use the \u201cEast\u201d door!\u2019" + TAIL,
            # A plain single-quoted speech nests no pair: still unadopted (#2331).
            "‘Wait here.’" + TAIL,
        ):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertEqual([], analysis["adopted_single_quote_spans"])
                self.assertFalse(analysis.get("nested_single_quoted_speech"))


    def test_a_speech_that_starts_a_paragraph_is_adopted(self):
        # A blank line or U+2029 ends the heading's paragraph, so the speech
        # opens at a paragraph start, not after the word `One`.
        for label, gap in (("blank line", "\n\n"), ("CRLF blank line", "\r\n\r\n"),
                           ("whitespace line", "\n \t\n"), ("U+2029", "\u2029"),
                           ("line separators", "\u2028\u2028"), ("NBSP line", "\n\xa0\n")):
            with self.subTest(gap=label):
                lead = "Chapter One" + gap
                source = f"{lead}‘{FIRST}’{TAIL}"
                analysis = analyze_outer_quote_regions(source)
                opener = len(lead)
                closer = opener + 1 + len(FIRST)
                self.assertEqual([(opener, opener + 1, closer, closer)],
                                 analysis["adopted_single_quote_spans"])
                self.assertEqual(
                    [{"type": "NARRATOR", "text": "Chapter One"},
                     {"type": "SPOKEN", "text": "I told him go before dawn."}] + ENDING,
                    analysis["regions"])

    def test_punctuation_against_the_opener_opens_speech(self):
        for lead in ("He stopped—", "He kept the note (", "“No,”"):
            with self.subTest(lead=lead):
                source = f"{lead}‘{FIRST}’{TAIL}"
                opener = len(lead)
                closer = opener + 1 + len(FIRST)
                self.assertEqual([(opener, opener + 1, closer, closer)],
                                 analyze_outer_quote_regions(source)["adopted_single_quote_spans"])

    def test_two_speeches_beside_double_speech_are_both_adopted(self):
        second = "She said “stay” after."
        source = f"‘{FIRST}’ Then: no. ‘{second}’{TAIL}"
        first_close = 1 + len(FIRST)
        second_open = first_close + len("’ Then: no. ")
        second_close = second_open + 1 + len(second)
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([(0, 1, first_close, first_close),
                          (second_open, second_open + 1, second_close, second_close)],
                         analysis["adopted_single_quote_spans"])
        self.assertEqual(
            [{"type": "SPOKEN", "text": "I told him go before dawn."},
             {"type": "NARRATOR", "text": "Then: no."},
             {"type": "SPOKEN", "text": "She said stay after."}] + ENDING,
            analysis["regions"])

    def test_a_speech_broken_off_on_an_ascii_dash_is_adopted(self):
        words = "I told him “go” and--"
        source = f"‘{words}’{TAIL}"
        analysis = analyze_outer_quote_regions(source)
        closer = 1 + len(words)
        self.assertEqual([(0, 1, closer, closer)], analysis["adopted_single_quote_spans"])
        self.assertEqual([{"type": "SPOKEN", "text": "I told him go and--"}] + ENDING,
                         analysis["regions"])

    def test_a_confirmed_sibling_is_not_adopted_beside_double_speech(self):
        # The plain straight-quoted sibling is a confirmed mixed-convention
        # sibling, but a double-quoted speech pairs outside both spans, so only
        # the speech-shaped span that nests a pair is adopted.
        lead = f"‘{FIRST}’ "
        source = lead + "'Wait here.' She left. Then “Let me in!” came from the hall."
        sibling = (len(lead), len(lead) + 1, len(lead) + 11, len(lead) + 11)
        spans = pq._scan_single_quoted_speech_spans(source)[0]
        # The fixture must keep confirming the sibling, or it tests nothing.
        self.assertEqual([sibling], pq._get_mixed_sibling_evidence(source, spans)[1])
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([(0, 1, len(lead) - 2, len(lead) - 2)],
                         analysis["adopted_single_quote_spans"])
        self.assertIn(sibling, analysis["unadopted_single_quote_spans"])

    def test_nested_narration_quotation_allows_either_whole_role(self):
        for lead, words, after in (
                ("His motto, ", "never say “never”,", " was gone."),
                ("His motto, ", "never say “never,”", " was gone."),
                ("Later, ", "Who Said “No”!", " was banned."),
                ("Later--", "the sign said “closed”--", " was all."),
                ("Later, ", "the sign said “closed.”", " was all he read."),
                ("(", "the “end.”", ") he read.")):
            for left, right in OUTER.values():
                sentence = f"{lead}{left}{words}{right}{after}"
                source = sentence + TAIL
                with self.subTest(source=source):
                    analysis, decisions = _decide(source)
                    self.assertEqual((None, None), decisions["auto"])
                    self.assertEqual((None, None), decisions["lexical"])
                    self.assertEqual((analysis["regions"], "quote_presegmented"), decisions["quotes"])
                    close = len(lead) + len(words) + 1
                    self.assertEqual([(len(lead), len(lead) + 1, close, close)],
                                     analysis["adopted_single_quote_spans"])
                    plain = words.replace("“", "").replace("”", "")
                    self.assertEqual([{"type": "NARRATOR", "text": lead.strip()},
                                      {"type": "SPOKEN", "text": plain},
                                      {"type": "NARRATOR", "text": after.strip()}] + ENDING,
                                     analysis["regions"])
                    narration = [{"type": "NARRATOR", "text": sentence}]
                    spoken = [{"type": "NARRATOR", "text": lead.strip()},
                              {"type": "SPOKEN", "text": words},
                              {"type": "NARRATOR", "text": after.strip()}]
                    stripped = [{"type": "NARRATOR", "text": lead + plain + after}]
                    for rows in (narration, stripped, spoken):
                        for report in self._gate(source, rows + ENDING):
                            self.assertTrue(report["passed"], report["findings"])
                        for report in self._gate(source, rows + [{**ENDING[0], "type": "NARRATOR"}, ENDING[1]]):
                            self.assertFalse(report["passed"])
                    prefix, inner = words.split("“")
                    middle, suffix = inner.split("”")
                    inverted = [{"type": "NARRATOR", "text": (lead + prefix).strip()},
                                {"type": "SPOKEN", "text": middle},
                                {"type": "NARRATOR", "text": (suffix + after).strip()}]
                    for report in self._gate(source, inverted + ENDING):
                        self.assertFalse(report["passed"])


    def test_nested_narration_exception_needs_both_quote_controls(self):
        sentence = "His motto, ‘never say “never”,’ was gone."
        rows = [{"type": "NARRATOR", "text": sentence}] + ENDING
        for analysis in (None, analyze_outer_quote_regions(sentence + TAIL)):
            with self.subTest(supplied=analysis is not None):
                report = validate_segment_quality(sentence + TAIL, rows, analysis,
                                                  unquoted_must_be_narrator=False)
                self.assertEqual({"crosses_quote_boundary"}, _codes(report))

    def test_a_paragraph_initial_quotation_is_not_read_as_narration(self):
        # A quotation that opens a paragraph is speech-shaped, so the relaxed
        # nested reading must not let the model narrate it.
        for sentence in ("He wrote,\n\n‘never say “never,”’ was gone.",
                         "She paused,\n\n‘I told you “never,”’ was gone.",
                         "His motto—\n\n‘never say “never,”’ was gone."):
            with self.subTest(sentence=sentence):
                for report in self._gate(sentence + TAIL,
                                         [{"type": "NARRATOR", "text": sentence}] + ENDING):
                    self.assertFalse(report["passed"])

    def test_nested_quotation_keeps_an_identical_speech_separate(self):
        sentence = "His motto, ‘never say “Go!”’ was gone."
        source = sentence + " “Go!” Mara said."
        rows = [{"type": "NARRATOR", "text": sentence}, {"type": "SPOKEN", "text": "Go!"}, ENDING[1]]
        for report in self._gate(source, rows):
            self.assertTrue(report["passed"], report["findings"])
        for report in self._gate(source, [{"type": "NARRATOR", "text": source}]):
            self.assertFalse(report["passed"])
        for tagged in ("Mara said, ‘never say “Go!”’", "Later, ‘never say “Go!”’ she said."):
            for report in self._gate(tagged + TAIL, [{"type": "NARRATOR", "text": tagged}] + ENDING):
                self.assertFalse(report["passed"])


class SpeechShapePredicateTests(unittest.TestCase):
    """`is_speech_shaped_single_span` at each edge of its two conditions."""

    def _accepts(self, text):
        if is_speech_shaped_single_span is None:
            self.fail("is_speech_shaped_single_span is missing on this tree")
        opener = next(i for i, char in enumerate(text) if char in "‘'")
        closer = text.rindex("’") if "’" in text else text.rindex("'")
        return is_speech_shaped_single_span(text, (opener, opener + 1, closer, closer))

    def test_where_the_span_may_open(self):
        for before, accepted in (
            ("", True), ("\n", True), (" ", True), ("Saying, ", True),
            ("he said; ", True), ("At last: ", False), ("At last:\t", False),
            ("He left. ", True),
            ("“No,” ", True), ("He read ", False), ("He read\t", False),
            ("He read\xa0", False), ("He read\x85", False),
            ("He read", False), ("Room 9 ", False), ("I ", False),
            # A single line break is a hard wrap: still after a word.
            ("He read\n", False), ("He read\r\n", False), ("He read \n\t", False),
            ("He read\u2028", False), ("At last:\n", False),
            # A blank line or U+2029 starts a paragraph.
            ("Chapter One\n\n", True), ("Chapter One\r\n\r\n", True),
            ("Chapter One\n \t\n", True), ("Chapter One\u2029", True),
            ("Chapter One \u2029 ", True),
            # Punctuation right against the opener.
            ("He stopped—", True), ("He kept the note (", True), ("“No,”", True),
        ):
            with self.subTest(before=before):
                self.assertEqual(
                    accepted, self._accepts(before + "‘I told him “go” first.’"))

    def test_where_the_words_may_end(self):
        for ending, accepted in (
            (".", True), ("!", True), ("?", True), ("…", True), (",", True),
            ("—", True), ("–", True), (". ", True), (".\n", True),
            ("", False), (";", False), (":", False), ("”", False),
            # The plain-text dash ends speech; a lone hyphen before the
            # closer is usually an elision (`a-’owling`), so it does not.
            ("--so", False), ("--a", False), ("--", True), (" --", True), ("---", True), ("-", False),
        ):
            with self.subTest(ending=ending):
                self.assertEqual(
                    accepted, self._accepts(f"‘I told him “go” first{ending}’"))
        self.assertFalse(self._accepts("‘I told him “go”’"))
        self.assertTrue(self._accepts("‘I told him “go.”’"))
        self.assertFalse(self._accepts("‘I told him “go” later.”’"))


class PastedRecoveryTests(unittest.TestCase):
    """The production paste path: `POST /api/generate_script/inject`."""

    def _inject(self, source, rows):
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        harness.script_path.write_text(
            json.dumps([{"type": "NARRATOR", "text": "Prior draft."}]), encoding="utf-8")
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(harness.worker(
                command, _factory(_payloads(), fail=("segment",)), policy="fail"))
        paths = {key: Path(value) for key, value in harness.artifact_paths().items()}
        checkpoint = json.loads(paths["checkpoint"].read_text())
        self.assertEqual(source, checkpoint["failed"]["source"])
        token = script.get_script_recovery_token(checkpoint)
        before = {key: path.read_bytes() for key, path in paths.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            response = harness.api("post", "/api/generate_script/inject",
                                   {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
        after = {key: path.read_bytes() for key, path in paths.items()}
        after_token = script.get_script_recovery_token(json.loads(after["checkpoint"]))
        return response, before, after, token, after_token

    def test_the_inside_out_paste_is_refused_and_the_completed_one_saved(self):
        for label, (opener, closer) in OUTER.items():
            source = _source(opener, closer)
            with self.subTest(outer=label, rows="inside-out"):
                response, before, after, token, after_token = self._inject(source, INSIDE_OUT)
                self.assertEqual(422, response.status_code)
                self.assertEqual(before, after)
                self.assertEqual(token, after_token)
            with self.subTest(outer=label, rows="completed"):
                response, before, after, token, after_token = self._inject(source, COMPLETED)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(COMPLETED, json.loads(after["checkpoint"])["segmented"])
                self.assertNotEqual(token, after_token)

    def test_paste_keeps_a_narrated_motto_and_a_separate_speech(self):
        sentence = "His motto, ‘never say “never,”’ was gone."
        rows = [{"type": "NARRATOR", "text": sentence}] + ENDING
        response, before, after, token, after_token = self._inject(sentence + TAIL, rows)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, json.loads(after["checkpoint"])["segmented"])
        self.assertNotEqual(token, after_token)

    def test_the_unclosed_variant_refuses_both_pastes(self):
        for label, (opener, closer) in OUTER.items():
            source = _source(opener, closer, closed=False)
            for rows_label, rows in (("inside-out", INSIDE_OUT), ("completed", COMPLETED)):
                with self.subTest(outer=label, rows=rows_label):
                    response, before, after, token, after_token = self._inject(source, rows)
                    self.assertEqual(422, response.status_code)
                    self.assertEqual(before, after)
                    self.assertEqual(token, after_token)


if __name__ == "__main__":
    unittest.main()
