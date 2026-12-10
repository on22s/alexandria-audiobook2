"""#2568: a double-quoted follow-up must not turn a nested quotation into speech.

`‘I told him “go” before dawn.␩That was the last time I saw him.’ “Let me in,”
Mara said.` holds a single-quoted speech that nests `“go”`, then a separate
double-quoted speech. The adoption veto saw `“Let me in,”` outside the single
span and adopted nothing, so `“go”` became top-level speech: the inside-out
rows passed both gate paths and `/api/generate_script/inject` saved them,
while the completed outer speech was refused. A span that
`is_speech_shaped_single_span` accepts is now adopted beside double-quoted
speech; a quotation in a double-quoted book's narration is not. All text is
synthetic.
"""
import contextlib
import io
import json
import unittest
from pathlib import Path

from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script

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
            "Later, ‘the sign said “closed”’ was all he read." + TAIL,
            "Room 9 ‘the sign said “closed” first.’ was shut." + TAIL,
            # Text quoted after a colon may be an inscription (#2690).
            "The sign read: \u2018Use the \u201cEast\u201d door!\u2019" + TAIL,
            # A plain single-quoted speech nests no pair: still unadopted (#2331).
            "‘Wait here.’" + TAIL,
        ):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertEqual([], analysis["adopted_single_quote_spans"])
                self.assertFalse(analysis.get("nested_single_quoted_speech"))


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
            ("He read", False), ("Room 9 ", False), ("I ", False),
        ):
            with self.subTest(before=before):
                self.assertEqual(
                    accepted, self._accepts(before + "‘I told him “go” first.’"))

    def test_where_the_words_may_end(self):
        for ending, accepted in (
            (".", True), ("!", True), ("?", True), ("…", True), (",", True),
            ("—", True), ("–", True), (". ", True), (".\n", True),
            ("", False), (";", False), (":", False), ("”", False),
        ):
            with self.subTest(ending=ending):
                self.assertEqual(
                    accepted, self._accepts(f"‘I told him “go” first{ending}’"))
        self.assertFalse(self._accepts("‘I told him “go”’"))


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
