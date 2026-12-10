"""#2852: the quote gate certified the inverted split after a displayed exhibit.

In `‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. Mara yelled
‘Run!’ …` the marks `Yes’` and `jurors’` can each close the speech or be a
plural possessive. The scan read `Yes’` as a possessive because a paired quote
lies before `jurors’`, so the analysis adopted one span from `‘Yes` to
`jurors’`. Both gate paths, `/api/generate_script/inject` and native Pass 1
then refused the truthful rows and accepted the inverted ones, while Skip
refused the same split (#2700).

Now an opened span that closes on a possessive-shaped mark after skipping an
earlier one is `unresolved_single_boundary`, so every reader refuses both
readings. The displayed-object recognizer settles a later speech that a
lead-in tag introduces, so the #2571 completed controls admit the truthful
rows. All text is synthetic (Rule 27).
"""
import contextlib
import io
import json
import unittest
from pathlib import Path

import pass_quality
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

HEAD = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces."
REPORT = "she said, holding up 'Exhibit «Q»' to the jurors’ faces."
LEAD = " Mara yelled ‘Run!’ (her sole warning) and "
# The #2571 sources: the issue's clipped endings and the completed controls.
# The #2852 source is the first completed control.
TAILS = {
    "2571a completed (#2852)": "dashed past the Rev. Green.",
    "2571b completed": "ran across the flooded road.",
    "2571a clipped": "dashed past the Rev.",
    "2571b clipped": "ran across the flooded.",
}
SETTLED = {label: HEAD + LEAD + tail for label, tail in TAILS.items()}
SETTLED["2700"] = HEAD + " Mara yelled ‘Run!’ and left."
PASSWORD = HEAD + " She said the password ‘Silver birch’"
# #2569: the clipped chunk, the completed sentence, and the numbered
# handbook controls. The marks do not settle which `s’` closes `‘Yes`.
UNSETTLED_2569 = {
    "2569 clipped": PASSWORD + " from the old manual",
    "2569 completed": PASSWORD + " from the old manual.",
    "2569 Rev. 2": PASSWORD + " from the Rev. 2",
    "2569 Rev. 2 handbook": PASSWORD + " from the Rev. 2 handbook",
}
# The exhibit shape without the display grammar the recognizer knows: the
# marks give two readings and nothing settles them.
UNSETTLED_OTHER = {
    "raising": "‘Yes’ she said, raising 'Exhibit «Q»' to the jurors’ faces. Mara yelled ‘Run!’ and left.",
    "curly exhibit": "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara yelled ‘Run!’ and left.",
    "bare guillemets": "‘Yes’ she said, holding up «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.",
}
UNRESOLVED = {"code": "mixed_quote_region", "entry_number": 1, "rule": "unresolved_single_boundary",
              "message": "The source does not establish where the single-quoted speech ends."}


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


def _truthful(source):
    """`Yes` and the later speech as SPOKEN, the rest as NARRATOR."""
    report, rest = source.split("’ ", 1)[1].split(" ‘", 1)
    speech, tail = rest.split("’", 1)
    return _rows(("SPOKEN", "Yes"), ("NARRATOR", report), ("SPOKEN", speech), ("NARRATOR", tail.strip()))


def _inverted(source):
    """The split the base tree certified: one span from `‘Yes` to `jurors’`."""
    span, rest = source[1:].split(" to the jurors’ ", 1)
    return _rows(("SPOKEN", span.replace("«", "").replace("»", "") + " to the jurors"), ("NARRATOR", rest))


def _password_readings(source):
    """#2569's two readings: the password as speech, and inside the narration."""
    ending = source.split("‘Silver birch’ ", 1)[1]
    return {
        "password spoken": _rows(("SPOKEN", "Yes"), ("NARRATOR", REPORT + " She said the password"),
                                 ("SPOKEN", "Silver birch"), ("NARRATOR", ending)),
        "password narrated": _rows(("SPOKEN", "Yes"),
                                   ("NARRATOR", REPORT + " She said the password ‘Silver birch’ " + ending)),
    }


def _gates(source, rows):
    analysis = analyze_outer_quote_regions(source)
    return (validate_segment_quality(source, rows),
            validate_segment_quality(source, rows, quote_analysis=analysis))


class SettledDisplayTests(unittest.TestCase):
    def test_the_truthful_rows_pass_both_gate_paths(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                for report in _gates(source, _truthful(source)):
                    self.assertTrue(report["passed"], report["findings"])
                    self.assertEqual("ran", report["quote_gate"])

    def test_the_inverted_rows_are_refused_by_both_gate_paths(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                free, backed = _gates(source, _inverted(source))
                for report in (free, backed):
                    self.assertFalse(report["passed"])
                    self.assertEqual([("quote_region_misclassified", "displayed_object")],
                                     [(f["code"], f.get("rule")) for f in report["findings"]])

    def test_the_analysis_settles_the_display_and_the_later_speech(self):
        source = SETTLED["2571a completed (#2852)"]
        analysis = analyze_outer_quote_regions(source)
        self.assertTrue(analysis["exact_displayed_object"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual(_truthful(source), analysis["regions"])

    def test_the_rows_may_split_at_whitespace_but_not_inside_the_display(self):
        source = SETTLED["2571b completed"]
        finer = _rows(("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors’ faces."),
                      ("NARRATOR", "Mara yelled"), ("SPOKEN", "Run!"),
                      ("NARRATOR", "(her sole warning) and ran across the flooded road."))
        for report in _gates(source, finer):
            self.assertTrue(report["passed"], report["findings"])
        inside = _rows(("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit"),
                       ("NARRATOR", "«Q»' to the jurors’ faces. Mara yelled"), ("SPOKEN", "Run!"),
                       ("NARRATOR", "(her sole warning) and ran across the flooded road."))
        for report in _gates(source, inside):
            self.assertFalse(report["passed"])

    def test_a_speech_tagged_after_it_is_settled_as_before(self):
        # The existing order: the speech opens a sentence and its tag follows.
        source = HEAD + " ‘Run!’ Mara shouted."
        self.assertTrue(analyze_outer_quote_regions(source)["exact_displayed_object"])
        rows = _rows(("SPOKEN", "Yes"), ("NARRATOR", REPORT), ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted."))
        for report in _gates(source, rows):
            self.assertTrue(report["passed"], report["findings"])

    def test_the_later_speech_must_be_spoken(self):
        source = SETTLED["2571b completed"]
        narrated = _rows(("SPOKEN", "Yes"),
                         ("NARRATOR", REPORT + " Mara yelled ‘Run!’ (her sole warning) and ran across the flooded road."))
        for report in _gates(source, narrated):
            self.assertFalse(report["passed"])


class LeadInTagTests(unittest.TestCase):
    def test_a_lead_in_is_a_whole_sentence_of_speaker_and_verb(self):
        for prefix, expected in (
                (" Mara yelled", True),
                (" She said", True),
                (" The clerk said", True),
                (" He waited. Mara yelled", True),
                (" Mara yelled,", True),
                (" Then Mara yelled", False),
                (" The clerk saw that Mara yelled", False),
                (" Mara waved", False),
                (" The rock said", False),
                (" yelled", False),
                ("", False)):
            with self.subTest(prefix=prefix):
                self.assertIs(expected, pass_quality._is_display_lead_in_tag(prefix))

    def test_a_speech_inside_a_longer_clause_is_not_settled(self):
        source = HEAD + " The clerk saw that Mara yelled ‘Run!’ and left."
        analysis = analyze_outer_quote_regions(source)
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])

    def test_the_tail_after_the_speech_must_end_a_sentence(self):
        analysis = analyze_outer_quote_regions(HEAD + " Mara yelled ‘Run!’ and left")
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])


class UnsettledCloserTests(unittest.TestCase):
    def test_both_readings_of_2569_are_refused_as_unresolved(self):
        for label, source in UNSETTLED_2569.items():
            for reading, rows in _password_readings(source).items():
                with self.subTest(source=label, reading=reading):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_the_inverted_rows_of_2569_are_refused_as_unresolved(self):
        for label, source in UNSETTLED_2569.items():
            with self.subTest(source=label):
                for report in _gates(source, _inverted(source)):
                    self.assertEqual([UNRESOLVED], report["findings"])

    def test_an_unsettled_pairing_refuses_both_pastes(self):
        for label, source in UNSETTLED_OTHER.items():
            with self.subTest(source=label):
                for rows in (_truthful(source), _inverted(source)):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_the_quote_controls_still_govern_the_refusal(self):
        source = UNSETTLED_2569["2569 clipped"]
        rows = _password_readings(source)["password spoken"]
        report = validate_segment_quality(source, rows, unquoted_must_be_narrator=False)
        self.assertNotIn(UNRESOLVED, report["findings"])

    def test_where_the_closer_counts_as_unsettled(self):
        # (source, unresolved): the closer and an earlier mark of the same
        # glyph inside the span must both be `s` followed by whitespace.
        for source, expected in (
                ("‘Yes’ she said to the jurors’ faces about «Q». Mara left.", False),
                ("‘Yes’ she said «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", True),
                ("‘YES’ she said «Q» to the JURORS’ faces. Mara yelled ‘Run!’ and left.", True),
                ("'Yes' she said «Q» to the jurors' faces. Mara yelled 'Run!' and left.", True),
                # The earlier mark is the other glyph, so only one reading closes here.
                ("‘Yes' she said «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", False),
                # The closer is punctuated, so it is no possessive.
                ("‘The dogs’ “bones” are here,’ she said.", False),
                # An earlier `s’` before a letter is inside a word, not a possessive.
                ("‘The dogs’x «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", False),
                # Only the closer is possessive-shaped.
                ("‘He said “run” to the boys’ she said.", False)):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertIs(expected, bool(analysis.get("unresolved_single_boundary")),
                              analysis.get("adopted_single_quote_spans"))

    def test_only_a_span_the_analysis_opens_is_checked(self):
        # A narration quotation in a double-quoted book is not adopted (#2568),
        # so its own pairing certifies nothing and main's regions stay.
        source = "He read ‘the dogs’ “bones” are the boys’ twice. “Let me in,” Mara said."
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([], analysis["adopted_single_quote_spans"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual("bones", analysis["regions"][1]["text"])

    def test_the_predicate_reads_the_closer_and_the_span_content(self):
        text = "‘Yes’ she said «Q» to the jurors’ faces."
        span = (0, 1, 32, 32)
        self.assertTrue(pass_quality._has_unsettled_possessive_closer(text, [span]))
        # The earlier mark lies outside the content the span is given.
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, [(0, 5, 32, 32)]))
        self.assertTrue(pass_quality._has_unsettled_possessive_closer(text, [(0, 4, 32, 32)]))
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, [(0, 1, 4, 32)]))
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, []))
        for index, expected in ((4, True), (32, True), (len(text) - 1, False), (0, False)):
            with self.subTest(index=index):
                self.assertIs(expected, pass_quality._is_possessive_shaped_mark(text, index))
        # Nothing precedes the first mark and nothing follows the last one.
        self.assertFalse(pass_quality._is_possessive_shaped_mark("’ is",  0))
        self.assertFalse(pass_quality._is_possessive_shaped_mark("dogs’", 4))


class KnownLimitTests(unittest.TestCase):
    def test_a_closer_before_punctuation_is_not_in_doubt(self):
        # The walker reads `jurors’,` as a closer, not a possessive, so only
        # `Yes’` is in doubt and the scan keeps its nested reading. The marks'
        # split is still certified here; filed as a leftover of #2852.
        source = "‘Yes’ she said, holding «Q» up to the jurors’, and left. Mara yelled ‘Run!’ and left."
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([(0, 1, 44, 44)], analysis["adopted_single_quote_spans"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual("Yes’ she said, holding Q up to the jurors", analysis["regions"][0]["text"])


class RecoveryRouteTests(unittest.TestCase):
    """The production paste and native Pass 1 follow the gate."""

    def _failed(self, source):
        case = {"case": "issue-2852", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual("segment", checkpoint["failed"]["pass"])
        self.assertEqual(source, checkpoint["failed"]["source"])
        return harness, path, checkpoint

    def _paste(self, harness, checkpoint, rows):
        return harness.api("post", "/api/generate_script/inject",
                           {"chunk": checkpoint["failed"]["chunk"], "entries": rows})

    def _assert_refused(self, source, rows, findings):
        harness, path, checkpoint = self._failed(source)
        token = script.get_script_recovery_token(checkpoint)
        self.assertTrue(token)
        before = harness.snapshot()
        response = self._paste(harness, checkpoint, rows)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(findings, [(f["code"], f.get("rule")) for f in response.json()["detail"]["findings"]])
        after = json.loads(path.read_text())
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        self.assertEqual(0, after.get("chunks_done", 0))
        self.assertTrue(harness.api("get", "/api/generate_script/recovery/detail").json()["recoverable"])

    def test_the_inverted_paste_is_refused_and_the_checkpoint_kept(self):
        source = SETTLED["2571a completed (#2852)"]
        self._assert_refused(source, _inverted(source), [("quote_region_misclassified", "displayed_object")])

    def test_the_truthful_paste_is_saved(self):
        for label in ("2571a completed (#2852)", "2571b completed"):
            with self.subTest(source=label):
                source = SETTLED[label]
                harness, path, checkpoint = self._failed(source)
                token = script.get_script_recovery_token(checkpoint)
                response = self._paste(harness, checkpoint, _truthful(source))
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads(path.read_text())
                self.assertEqual(_truthful(source), after["segmented"])
                self.assertNotEqual(token, script.get_script_recovery_token(after))

    def test_both_readings_of_2569_are_refused_through_the_route(self):
        # #2854: each paste is refused with the unresolved-boundary finding,
        # and the five artifacts and the recovery token are unchanged.
        for label in ("2569 clipped", "2569 Rev. 2", "2569 Rev. 2 handbook"):
            for reading, rows in _password_readings(UNSETTLED_2569[label]).items():
                with self.subTest(source=label, reading=reading):
                    self._assert_refused(UNSETTLED_2569[label], rows,
                                         [("mixed_quote_region", "unresolved_single_boundary")])

    def test_an_unsettled_pairing_refuses_both_pastes_through_the_route(self):
        source = UNSETTLED_OTHER["raising"]
        for rows in (_truthful(source), _inverted(source)):
            with self.subTest(rows=rows[0]["text"]):
                self._assert_refused(source, rows, [("mixed_quote_region", "unresolved_single_boundary")])

    def test_native_pass_1_follows_the_gate(self):
        source = SETTLED["2571a completed (#2852)"]
        for rows, failed_pass in ((_inverted(source), "segment"), (_truthful(source), "attribute")):
            with self.subTest(rows=rows[0]["text"]):
                harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                factory = _factory(dict(_payloads(), segment_by_source={source: rows}),
                                   fail=("attribute", "instruct"))
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.worker(command, factory, policy="fail")
                checkpoint = json.loads(Path(three_pass_checkpoint_path(str(harness.script_path))).read_text())
                self.assertEqual(failed_pass, checkpoint["failed"]["pass"])
                if failed_pass == "attribute":
                    self.assertEqual(rows, checkpoint["segmented"])


if __name__ == "__main__":
    unittest.main()
