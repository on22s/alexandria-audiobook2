"""#2901, #2902, #2903: three single-quote shapes the #2852 check missed.

Each source has a single-quoted reply, a quoted exhibit or bracketed object,
and a later speech after a lead-in (`Mara yelled ‘Run!’`). Base certified a
wrong split: the inverted span (#2901), the exhibit as speech (#2902), or the
bracketed object and a quoted sign as speech through Skip (#2903). After a
lead-in nothing is settled (owner decision, 2026-12-11), so every reading is
now refused with `unresolved_single_boundary`, and the checkpoint is kept.

- #2901: the closer `jurors’,` stands before punctuation.
- #2902: the adopted span follows a word (`holding up 'Exhibit «Q»'`), as a
  title does, and does not end on speech punctuation.
- #2903: a span the analysis did not adopt opens a sentence and holds a
  pair, so the analysis read that pair as the speech.

Synthetic text only (Rule 27).
"""
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pass_quality
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests.test_recovery_validation_matrix import _Harness, _config, _factory
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


# source -> {reading: rows}. The first reading is the truthful one.
SOURCES = {
    "2901": ("‘Yes’ she said, holding «Q» up to the jurors’, and left. Mara yelled ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes"),
                          ("NARRATOR", "she said, holding «Q» up to the jurors’, and left. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "inverted": _rows(("SPOKEN", "Yes’ she said, holding Q up to the jurors"),
                          ("NARRATOR", ", and left. Mara yelled ‘Run!’ and left.")),
    }),
    "2902 comma reply": ("‘Yes,’ she said, holding up 'Exhibit «Q»' to the jurors. Mara yelled ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes,"),
                          ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "exhibit": _rows(("NARRATOR", "‘Yes,’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                         ("NARRATOR", "to the jurors. Mara yelled ‘Run!’ and left.")),
    }),
    "2902 title ends inside guillemets": ("‘Yes,’ she said, holding up 'Exhibit «Q.»' to the jurors. Mara yelled ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes,"),
                          ("NARRATOR", "she said, holding up 'Exhibit «Q.»' to the jurors. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "exhibit": _rows(("NARRATOR", "‘Yes,’ she said, holding up"), ("SPOKEN", "Exhibit Q."),
                         ("NARRATOR", "to the jurors. Mara yelled ‘Run!’ and left.")),
    }),
    "2902 title ends inside curly quotes": ("‘Yes,’ she said, holding up 'Exhibit “Q.”' to the jurors. Mara yelled ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes,"),
                          ("NARRATOR", "she said, holding up 'Exhibit “Q.”' to the jurors. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "exhibit": _rows(("NARRATOR", "‘Yes,’ she said, holding up"), ("SPOKEN", "Exhibit Q."),
                         ("NARRATOR", "to the jurors. Mara yelled ‘Run!’ and left.")),
    }),
    "2902 unknown target": ("‘Yes’ she said, holding up 'Exhibit «Q»' to the wall. Mara yelled ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes"),
                          ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the wall. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "exhibit": _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                         ("NARRATOR", "to the wall. Mara yelled ‘Run!’ and left.")),
    }),
    "2902 unknown lead-in": ("‘Yes’ she said, holding up 'Exhibit «Q»' to the window. Mara read ‘Run!’ and left.", {
        "truthful": _rows(("SPOKEN", "Yes"),
                          ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the window. Mara read"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and left.")),
        "exhibit": _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                         ("NARRATOR", "to the window. Mara read ‘Run!’ and left.")),
    }),
    "2903": ("‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. Mara yelled ‘Run!’ and read “Exit” aloud.", {
        "truthful": _rows(("SPOKEN", "Yes"),
                          ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors’ faces. Mara yelled"),
                          ("SPOKEN", "Run!"), ("NARRATOR", "and read “Exit” aloud.")),
        # The rows base Skip saved with 200.
        "skip on base": _rows(("NARRATOR", "‘Yes’ she said, holding up 'Exhibit"), ("SPOKEN", "Q"),
                              ("NARRATOR", "' to the jurors’ faces. Mara yelled ‘Run!’ and read"),
                              ("SPOKEN", "Exit"), ("NARRATOR", "aloud.")),
    }),
}
UNRESOLVED = ("mixed_quote_region", "unresolved_single_boundary")
# Single-quoted speech the new checks must leave settled.
CONTROLS = {
    "nested speech": "‘He said “run” to me,’ she said. ‘Go,’ Mara said.",
    "title opens a sentence": "‘Yes,’ she said. 'Hamlet' was sold out. ‘Go,’ Mara said.",
    "lead-in speech ending on a comma": "She said ‘He said “run”,’ and left. ‘Go,’ Mara said.",
}


def _findings(report):
    return [(finding["code"], finding.get("rule")) for finding in report["findings"]]


class AnalysisTests(unittest.TestCase):
    def test_every_reading_is_refused_by_both_gate_paths(self):
        for label, (source, readings) in SOURCES.items():
            analysis = analyze_outer_quote_regions(source)
            self.assertTrue(analysis.get("unresolved_single_boundary"), label)
            self.assertTrue(analysis["uncertain_single_quoted_speech"], label)
            for reading, rows in readings.items():
                for path, quote_analysis in (("no analysis", None), ("analysis", analysis)):
                    with self.subTest(source=label, reading=reading, path=path):
                        report = validate_segment_quality(source, rows, quote_analysis=quote_analysis)
                        self.assertEqual([UNRESOLVED], _findings(report))

    def test_nested_single_marks_alone_do_not_make_the_closer_uncertain(self):
        text = "‘She says ‘yes’ to the boys’ he said."
        analysis = analyze_outer_quote_regions(text)
        self.assertFalse(analysis["adopted_single_quote_spans"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual([(0, text.rindex("’"), "SPOKEN")], analysis["auto_quote_spans"])

    def test_the_controls_stay_settled(self):
        for label, source in CONTROLS.items():
            with self.subTest(source=label):
                self.assertNotIn("unresolved_single_boundary", analyze_outer_quote_regions(source))

    def test_only_a_nearby_tagged_reply_resolves_a_possessive_copy(self):
        first = "'Go to the Smiths' house.'"
        reply = " she said. 'Now.'"
        for source, expected in (
                (first + reply, ["Go to the Smiths' house.", "Now."]),
                (first + " she said.\n\n'Now.'", ["Now."]),
                (first.replace("Smiths", "Smith") + reply, ["Now."]),
                ("She read " + first + reply, ["Now."]),
                (first + " the heading. 'Now.'", ["Now."])):
            with self.subTest(source=source):
                spans = pass_quality.get_unambiguous_single_quoted_speech_spans(source)
                self.assertEqual(expected, [source[a:b] for _, a, b, _ in spans])

    def test_a_possessive_closer_may_stand_before_punctuation(self):
        for text, index, expected in (
                ("the jurors’, and", 10, True),
                ("the jurors’. And", 10, True),
                ("the jurors’", 10, True),
                ("the jurors’ faces", 10, True),
                # Inside a word, or not after `s`.
                ("the dogs’x", 8, False),
                ("the juror’, and", 9, False)):
            with self.subTest(text=text):
                self.assertIs(expected, pass_quality._is_possessive_shaped_closer(text, index))

    def test_a_title_shaped_span_follows_a_word_and_ends_without_speech_punctuation(self):
        source = SOURCES["2902 unknown target"][0]
        opener = source.index("'")
        closer = source.index("'", opener + 1)
        self.assertTrue(pass_quality._is_title_shaped_single_span(source, (opener, opener + 1, closer, closer)))
        # At the start of a sentence it is not after a word.
        text = "He left. 'Exhibit «Q»' was shown."
        opener = text.index("'")
        closer = text.index("'", opener + 1)
        self.assertFalse(pass_quality._is_title_shaped_single_span(text, (opener, opener + 1, closer, closer)))
        # A speech after a lead-in ends on speech punctuation.
        text = "She said 'Run!' and left."
        opener = text.index("'")
        closer = text.index("'", opener + 1)
        self.assertFalse(pass_quality._is_title_shaped_single_span(text, (opener, opener + 1, closer, closer)))

    def test_a_sentence_opens_at_the_start_a_paragraph_or_after_a_stop(self):
        for text, index, expected in (
                ("‘Yes’", 0, True),
                ("He left. ‘Yes’", 9, True),
                ("He left\n\n‘Yes’", 9, True),
                ("He said ‘Yes’", 8, False)):
            with self.subTest(text=text):
                self.assertIs(expected, pass_quality._opens_sentence(text, index))


# #2902 with no lead-in (owner decision, 2026-12-11): a later speech that
# opens its sentence and closes on its own tag settles the exhibit when the
# display grammar does not know the target (`to the wall`).
NO_LEAD_IN_HEAD = "‘Yes’ she said, holding up 'Exhibit «Q»' to the wall."
NO_LEAD_IN = NO_LEAD_IN_HEAD + " ‘Run!’ Mara shouted."
NO_LEAD_IN_READINGS = {
    "truthful": _rows(("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the wall."),
                      ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted.")),
    "exhibit": _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                     ("NARRATOR", "to the wall. ‘Run!’ Mara shouted.")),
}
# The negative #2331 rows, plus independent controls for the target and
# subject. The later tag is evidence for "Run!", not for the display.
REJECTED_REPORTS = (
    "the guide said, holding up 'Pass «B»' to the viewer’s attention.",
    "the guide said, holding up 'Pass «B»' to the seated sculpture’s attention.",
    "the guide said, holding up 'Pass «B»' to the reader’s attention. The reader stood to gain from every diagram.",
    "the guide said, holding up 'Pass «B»' to the seated reader’s attention. "
    "The reader sat in another room studying the chart.",
    "the brochure said, holding up 'Pass «B»' to the seated reader’s attention.",
    "the handbook said, holding up 'Pass «B»' to the seated reader’s face.",
    "the 2 brochures said, holding up 'Pass «B»' to the apprentice’s face.",
    "the guide said, holding up 'Pass «B»' to the reader’s attention. "
    "The guide was only a booklet. The reader stood at home to study its diagram.",
    "the guide said, holding 'Pass «B»' to the reader’s attention.",
    "Vogue said, holding up 'Look «B»' to ridicule.",
    "she said, holding up 'Pass «B»' to the viewer’s attention.",
    "she said, holding up 'Pass «B»' to the sculpture’s face.",
    "she said, holding up 'Pass «B»' to her window.",
    "the guide said, holding up 'Pass «B»' to the wall.",
    "Vogue said, holding up 'Look «B»' to the wall.",
)
# The same head with no settling speech after it: every one stays refused.
NOT_SETTLED = {
    "no later speech": NO_LEAD_IN_HEAD,
    "later speech, no tag": NO_LEAD_IN_HEAD + " ‘Run!’",
    "later speech, untagged tail": NO_LEAD_IN_HEAD + " ‘Run!’ and left.",
    # After a lead-in nothing is settled (#2852), even when a tag follows too.
    "lead-in": NO_LEAD_IN_HEAD + " Mara yelled ‘Run!’ and left.",
    "lead-in and a tag": NO_LEAD_IN_HEAD + " Mara yelled ‘Run!’ Tom said.",
}


class NoLeadInTests(unittest.TestCase):
    """#2902 with no lead-in: a later tagged speech settles the exhibit."""

    def test_a_later_tagged_speech_settles_the_exhibit(self):
        analysis = analyze_outer_quote_regions(NO_LEAD_IN)
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertTrue(analysis.get("exact_displayed_object"))
        self.assertEqual(NO_LEAD_IN_READINGS["truthful"], analysis["regions"])
        for path, quote_analysis in (("no analysis", None), ("analysis", analysis)):
            with self.subTest(path=path):
                truthful = validate_segment_quality(NO_LEAD_IN, NO_LEAD_IN_READINGS["truthful"],
                                                    quote_analysis=quote_analysis)
                self.assertEqual([], _findings(truthful))
                exhibit = validate_segment_quality(NO_LEAD_IN, NO_LEAD_IN_READINGS["exhibit"],
                                                   quote_analysis=quote_analysis)
                self.assertEqual([("quote_region_misclassified", "displayed_object")], _findings(exhibit))

    def test_a_later_tag_cannot_rescue_a_rejected_target_or_weak_subject(self):
        for report in REJECTED_REPORTS:
            with self.subTest(report=report):
                source = f"‘Yes’ {report} ‘Run!’ Mara shouted."
                analysis = analyze_outer_quote_regions(source)
                self.assertFalse(analysis.get("exact_displayed_object"))
                rows = _rows(("SPOKEN", "Yes"), ("NARRATOR", report),
                             ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted."))
                for supplied in (None, analysis):
                    self.assertEqual([UNRESOLVED], _findings(validate_segment_quality(source, rows, supplied)))

    def test_the_exhibit_stays_unsettled_without_a_later_tagged_speech(self):
        for label, source in NOT_SETTLED.items():
            analysis = analyze_outer_quote_regions(source)
            with self.subTest(source=label):
                self.assertTrue(analysis.get("unresolved_single_boundary"))
                self.assertFalse(analysis.get("exact_displayed_object"))
                exhibit = _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                                ("NARRATOR", source[source.index("to the wall."):]))
                for path, quote_analysis in (("no analysis", None), ("analysis", analysis)):
                    report = validate_segment_quality(source, exhibit, quote_analysis=quote_analysis)
                    self.assertEqual([UNRESOLVED], _findings(report), path)


class RecoveryRouteTests(unittest.TestCase):
    """Check the saved rows and the failed checkpoint through the recovery routes."""

    def _failed(self, source, mode="llm"):
        case = {"case": "issue-2901", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        config = _config()
        config["generation"]["three_pass_segmentation"] = mode
        harness = _Harness(case, config=config, source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual(("segment", source), (checkpoint["failed"]["pass"], checkpoint["failed"]["source"]))
        return harness, path, checkpoint

    def _assert_kept(self, harness, path, checkpoint, response, expected=(UNRESOLVED,)):
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(list(expected), _findings(response.json()["detail"]))
        after = json.loads(path.read_text())
        self.assertEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        self.assertEqual(0, after.get("chunks_done", 0))

    def test_every_paste_is_refused_and_the_checkpoint_kept(self):
        for label, (source, readings) in SOURCES.items():
            for reading, rows in readings.items():
                with self.subTest(source=label, reading=reading):
                    harness, path, checkpoint = self._failed(source)
                    before = harness.snapshot()
                    response = harness.api("post", "/api/generate_script/inject",
                                           {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
                    self._assert_kept(harness, path, checkpoint, response)
                    self.assertEqual(before, harness.snapshot())

    def test_the_no_lead_in_paste_and_skip_save_the_truthful_rows(self):
        for action in ("inject", "skip"):
            with self.subTest(action=action):
                harness, path, checkpoint = self._failed(NO_LEAD_IN)
                body = {"chunk": checkpoint["failed"]["chunk"]}
                if action == "inject":
                    body["entries"] = NO_LEAD_IN_READINGS["truthful"]
                response = harness.api("post", f"/api/generate_script/{action}", body)
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads(path.read_text())
                saved = after["segmented"][len(checkpoint.get("segmented") or []):]
                self.assertEqual(NO_LEAD_IN_READINGS["truthful"],
                                 [{"type": row["type"], "text": row["text"]} for row in saved])
                self.assertEqual(checkpoint["failed"]["chunk"], after["chunks_done"])
        # The exhibit is never SPOKEN.
        harness, path, checkpoint = self._failed(NO_LEAD_IN)
        response = harness.api("post", "/api/generate_script/inject",
                               {"chunk": checkpoint["failed"]["chunk"], "entries": NO_LEAD_IN_READINGS["exhibit"]})
        self._assert_kept(harness, path, checkpoint, response,
                          expected=[("quote_region_misclassified", "displayed_object")])

    def test_a_comma_in_the_first_reply_survives_paste_and_skip(self):
        source = NO_LEAD_IN.replace("Yes", "Yes,")
        rows = [{"type": "SPOKEN", "text": "Yes,"}, *NO_LEAD_IN_READINGS["truthful"][1:]]
        for action in ("inject", "skip"):
            with self.subTest(action=action):
                harness, path, checkpoint = self._failed(source)
                body = {"chunk": checkpoint["failed"]["chunk"]}
                if action == "inject":
                    body["entries"] = rows
                response = harness.api("post", f"/api/generate_script/{action}", body)
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(path.read_text())["segmented"]
                self.assertEqual(rows, [{"type": row["type"], "text": row["text"]} for row in saved])
        bad = source.replace("‘Run!’ Mara shouted.", "Mara yelled ‘Run!’ and left.")
        harness, path, checkpoint = self._failed(bad)
        response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
        self._assert_kept(harness, path, checkpoint, response)

    def test_skip_keeps_the_checkpoint_for_rejected_displays_with_a_later_tag(self):
        for report in REJECTED_REPORTS:
            with self.subTest(report=report):
                harness, path, checkpoint = self._failed(f"‘Yes’ {report} ‘Run!’ Mara shouted.")
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
                self._assert_kept(harness, path, checkpoint, response)
                self.assertEqual(before, harness.snapshot())

    def test_paste_uses_the_run_mode_and_book_end_for_unpaired_quotes(self):
        source = "She sang “Fall down, fall down . . . “\n\nThe lights went down.\n\n“We close at ten,” Mara said."
        rows = _rows(("NARRATOR", "She sang"), ("SPOKEN", "Fall down, fall down . . ."),
                     ("NARRATOR", "The lights went down."), ("SPOKEN", "We close at ten,"),
                     ("NARRATOR", "Mara said."))
        narrated = [rows[0], dict(rows[1], type="NARRATOR"), *rows[2:]]
        for mode, text, paste, refused in (
                # The lights paragraph is unmarked. Only Auto also
                # leaves the opening words of the song to the model.
                ("quotes", source, narrated, [2]), ("llm", source, narrated, [2]),
                ("quotes", source, rows, []), ("llm", source, rows, []),
                ("auto", source, narrated, []), ("auto", source.replace("”", ""), rows, [])):
            with self.subTest(mode=mode, source=text):
                # Quotes can resolve this chunk without a request. Force the
                # failure only to create a checkpoint under each run policy.
                with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", return_value=[]):
                    harness, path, checkpoint = self._failed(text, mode)
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/inject", {"chunk": 1, "entries": paste})
                if refused:
                    self._assert_kept(harness, path, checkpoint, response,
                                      expected=[("quote_region_misclassified", None)] * len(refused))
                    self.assertEqual(refused, [f["entry_number"] for f in response.json()["detail"]["findings"]])
                    self.assertEqual(before, harness.snapshot())
                else:
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(paste, json.loads(path.read_text())["segmented"])

    def test_paste_checks_only_the_rows_outside_an_unpairable_stretch(self):
        from tests.test_issue_2768_auto_quote_reopen_edges import LOST_TRUTH, _lost_closer
        from tests.test_issue_2815_unpaired_quote_stretch import STRETCH, _stretch_source, _stretch_truth

        cases = [(_stretch_source(label), _stretch_truth(label)) for label in STRETCH]
        cases.append((_lost_closer("“", "”"), LOST_TRUTH))
        for source, truth in cases:
            with self.subTest(source=source):
                harness, path, checkpoint = self._failed(source, "auto")
                rows = _rows(*truth)
                # Narrating the last closed speech must still fail.
                wrong = [*rows[:3], dict(rows[3], type="NARRATOR"), *rows[4:]]
                before = harness.snapshot()
                refused = harness.api("post", "/api/generate_script/inject", {"chunk": 1, "entries": wrong})
                self._assert_kept(harness, path, checkpoint, refused,
                                  expected=[("quote_region_misclassified", None)])
                self.assertEqual(4, refused.json()["detail"]["findings"][0]["entry_number"])
                self.assertEqual(before, harness.snapshot())
                response = harness.api("post", "/api/generate_script/inject", {"chunk": 1, "entries": rows})
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads(path.read_text())
                self.assertEqual(rows, after["segmented"])
                self.assertEqual(checkpoint["failed"]["chunk"], after["chunks_done"])
                self.assertIsNone(after["failed"])

    def test_skip_is_refused_and_the_checkpoint_kept(self):
        for label, (source, _readings) in SOURCES.items():
            with self.subTest(source=label):
                harness, path, checkpoint = self._failed(source)
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/skip", {"chunk": checkpoint["failed"]["chunk"]})
                self._assert_kept(harness, path, checkpoint, response)
                self.assertEqual(before, harness.snapshot())


if __name__ == "__main__":
    unittest.main()
