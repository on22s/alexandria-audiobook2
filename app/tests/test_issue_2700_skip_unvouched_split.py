"""#2700: Skip must not save a quote split the quote decision cannot vouch for.

`POST /api/generate_script/skip` saves a failed chunk split at its quote marks.
When the chunk holds single-quoted speech the analysis did not adopt, or a
single-quote range it could not resolve, Auto and lexical abstain and "quotes"
mode keeps the split `quote_forced`. Skip saved that split anyway: on the #2700
source the narration became SPOKEN and the next speech NARRATOR, with HTTP 200.
Skip now refuses with a finding and leaves the failed checkpoint as it was.
All text is synthetic.
"""
import contextlib
import io
import json
import unittest
from pathlib import Path

from pass_quality import analyze_outer_quote_regions
from routers import script
from three_pass_generate import (is_single_quote_split_unvouched, quote_regions_decision,
                                 three_pass_checkpoint_path)
from tests.test_recovery_validation_matrix import _Harness, _config, _factory

HEAD = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces."
ISSUE_SOURCE = HEAD + " Mara yelled ‘Run!’ and left."
# Main saved these rows for ISSUE_SOURCE: narration as speech, speech as narration.
WRONG_ROWS = [
    {"type": "SPOKEN", "text": "Yes’ she said, holding up 'Exhibit Q' to the jurors"},
    {"type": "NARRATOR", "text": "faces. Mara yelled ‘Run!’ and left."},
]
UNVOUCHED_SOURCES = {
    "2700": ISSUE_SOURCE,
    "2569 clipped": HEAD + " She said the password ‘Silver birch’ from the old manual",
    "2569 completed": HEAD + " She said the password ‘Silver birch’ from the old manual.",
    "2571a clipped": HEAD + " Mara yelled ‘Run!’ (her sole warning) and dashed past the Rev.",
    "2571a completed": HEAD + " Mara yelled ‘Run!’ (her sole warning) and dashed past the Rev. Green.",
    "2571b clipped": HEAD + " Mara yelled ‘Run!’ (her sole warning) and ran across the flooded.",
    "2571b completed": HEAD + " Mara yelled ‘Run!’ (her sole warning) and ran across the flooded road.",
    # Only `uncertain_single_quoted_speech` is set: no sibling speech is left out.
    "uncertain only": "‘Yes’ she said, raising 'Exhibit «Q»' to the jurors’ faces. Mara left.",
    # Only `unadopted_single_quote_spans` is set: `‘Then go,’` would be NARRATOR.
    "unadopted only": "‘He said “run”,’ she said. ‘Then go,’ he said.",
}


class SkipUnvouchedSplitTests(unittest.TestCase):
    def _failed_segment(self, source, *, quoted_must_be_spoken=True):
        case = {"case": "issue-2700", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        config = _config(force_segment_llm=True)
        if not quoted_must_be_spoken:
            config["generation"]["three_pass_quoted_must_be_spoken"] = False
        harness = _Harness(case, config=config, source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")),
                           policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual("segment", checkpoint["failed"]["pass"])
        self.assertEqual(source, checkpoint["failed"]["source"])
        return harness, path, checkpoint

    def _skip(self, harness, checkpoint):
        return harness.api("post", "/api/generate_script/skip",
                           {"chunk": checkpoint["failed"]["chunk"]})

    def test_skip_refuses_an_unvouched_split_and_keeps_the_checkpoint(self):
        for label, source in UNVOUCHED_SOURCES.items():
            with self.subTest(source=label):
                harness, path, checkpoint = self._failed_segment(source)
                token = script.get_script_recovery_token(checkpoint)
                before = harness.snapshot()
                response = self._skip(harness, checkpoint)
                self.assertEqual(422, response.status_code, response.text)
                detail = response.json()["detail"]
                self.assertIn("paste a segmentation by hand", detail["message"])
                self.assertEqual(
                    [{"code": "mixed_quote_region", "entry_number": 1,
                      "message": "The quote marks do not settle which single-quoted text is speech."}],
                    detail["findings"])
                after = json.loads(path.read_text())
                self.assertEqual(before, harness.snapshot())
                self.assertEqual(token, script.get_script_recovery_token(after))
                self.assertEqual("segment_failed", after["stage"])
                self.assertEqual(0, after.get("chunks_done", 0))
                self.assertEqual([], after.get("segmented") or [])
                info = harness.api("get", "/api/generate_script/recovery/detail").json()
                self.assertTrue(info.get("recoverable"), info)

    def test_after_the_refusal_a_truthful_paste_is_still_accepted(self):
        # The refusal is Skip's alone: the chunk stays open for the user's own
        # segmentation, which the gate judges as before.
        source = UNVOUCHED_SOURCES["unadopted only"]
        harness, path, checkpoint = self._failed_segment(source)
        self.assertEqual(422, self._skip(harness, checkpoint).status_code)
        rows = [{"type": "SPOKEN", "text": "He said “run”,"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Then go,"},
                {"type": "NARRATOR", "text": "he said."}]
        response = harness.api("post", "/api/generate_script/inject",
                               {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, json.loads(path.read_text())["segmented"])

    def test_the_refusal_follows_the_quote_decision(self):
        # One rule (Rule 15): the predicate that keeps "quotes" mode
        # `quote_forced` is the one Skip refuses on; Auto and lexical abstain.
        for label, source in UNVOUCHED_SOURCES.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertTrue(is_single_quote_split_unvouched(analysis))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual((None, None), quote_regions_decision("auto", source, analysis))
                    self.assertEqual((None, None), quote_regions_decision("lexical", source, analysis))
                    _rows, resolution = quote_regions_decision("quotes", source, analysis)
                self.assertEqual("quote_forced", resolution)

    def test_controls_skip_exactly_as_before(self):
        # Each row list is what main saves for the same failed chunk.
        controls = {
            "balanced double quotes": (
                "“Come here,” she said. He waited by the door. “Now,” she added.",
                [{"type": "SPOKEN", "text": "Come here,"},
                 {"type": "NARRATOR", "text": "she said. He waited by the door."},
                 {"type": "SPOKEN", "text": "Now,"},
                 {"type": "NARRATOR", "text": "she added."}]),
            # Forced but right: the gate pins this exact displayed-object
            # partition, so Skip still saves it.
            "displayed exhibit": (
                HEAD,
                [{"type": "SPOKEN", "text": "Yes"},
                 {"type": "NARRATOR", "text": "she said, holding up 'Exhibit «Q»' to the jurors’ faces."}]),
        }
        for label, (source, rows) in controls.items():
            with self.subTest(source=label):
                harness, path, checkpoint = self._failed_segment(source)
                response = self._skip(harness, checkpoint)
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads(path.read_text())
                self.assertEqual(rows, after["segmented"])
                self.assertEqual(1, after["chunks_done"])
                self.assertIsNone(after["failed"])

    def test_a_chunk_without_dialogue_keeps_its_gate_refusal(self):
        # Main refuses this Skip already (the marks give no regions); the new
        # check runs after the gate, so the response is unchanged.
        harness, path, checkpoint = self._failed_segment(
            "He waited by the door for an hour. Then he left the house.")
        token = script.get_script_recovery_token(checkpoint)
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["missing_entries"],
                         [finding["code"] for finding in response.json()["detail"]["findings"]])
        self.assertEqual(token, script.get_script_recovery_token(json.loads(path.read_text())))

    def test_a_disabled_quote_control_keeps_the_old_skip(self):
        # With a quote control off the gate enforces no quote roles, and Skip
        # saves the marks' split as it did before.
        harness, path, checkpoint = self._failed_segment(ISSUE_SOURCE, quoted_must_be_spoken=False)
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(WRONG_ROWS, json.loads(path.read_text())["segmented"])


if __name__ == "__main__":
    unittest.main()
