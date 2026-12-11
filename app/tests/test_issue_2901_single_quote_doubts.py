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

import pass_quality
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests.test_recovery_validation_matrix import _Harness, _config, _factory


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

    def test_the_controls_stay_settled(self):
        for label, source in CONTROLS.items():
            with self.subTest(source=label):
                self.assertNotIn("unresolved_single_boundary", analyze_outer_quote_regions(source))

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


class RecoveryRouteTests(unittest.TestCase):
    """The production paste and Skip refuse every reading and keep the checkpoint."""

    def _failed(self, source):
        case = {"case": "issue-2901", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual(("segment", source), (checkpoint["failed"]["pass"], checkpoint["failed"]["source"]))
        return harness, path, checkpoint

    def _assert_kept(self, harness, path, checkpoint, response):
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual([UNRESOLVED], _findings(response.json()["detail"]))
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
