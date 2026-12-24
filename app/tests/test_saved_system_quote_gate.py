"""Saved SYSTEM rows for a guessed speech span with model SYSTEM disabled (#3289)."""
import unittest

import bracket_roles
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_3214_auto_quote_gate import TAG, TAIL, narrated


class SavedSystemQuoteGateTests(unittest.TestCase):
    def setUp(self):
        self.params = LLMGenParams(segmentation="auto", model_system=False,
                                   quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.AUTO_QUOTE_CUT_PLAN)
        # The exclamation mark keeps the guess. A full stop leaves the quote to the model (#2928).
        self.before = "Players could pick the ‘Extreme’ mode. He copied the old motto"
        self.first = self.before + " “We never close!” in blue.\n\n" + TAG

    def saved_rows(self, message):
        reply = narrated(self.before) + [{"type": "SYSTEM", "text": message}]
        return bracket_roles.get_model_system_rows(reply + narrated("in blue.") + TAIL)

    def test_live_gate_requires_marks_on_saved_speech_guess(self):
        analysis = worker.get_segment_analysis(self.first, self.params)
        for message, accepted in (("We never close!", False), ("“We never close!”", True)):
            with self.subTest(message=message):
                result = worker.validate_segment_for_params(
                    self.first, self.saved_rows(message), self.params, analysis)
                self.assertEqual(accepted, result["passed"], result["findings"])
                if not accepted:
                    self.assertIn("quote_region_misclassified", [f["code"] for f in result["findings"]])

    def test_chunk_end_requires_marks_with_and_without_saved_counts(self):
        # A missing comma forces per-chunk validation of the completed prefix.
        second = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway "
                  "in the evening breeze. She paused beside the wooden gate, adjusted her heavy wool cloak, "
                  "and stepped onto the wet cobblestones.")
        chunks = [self.first, second]
        decisions = worker.get_step1_quote_decisions(chunks, self.params)
        self.assertIn({"type": "SPOKEN", "text": "We never close!"}, decisions[0][0])
        for message, accepted in (("We never close!", False), ("“We never close!”", True)):
            first_rows = self.saved_rows(message)
            rows = first_rows + narrated(second.replace("harbor,", "harbor"))
            for counts in (None, [len(first_rows), 1]):
                with self.subTest(message=message, counts=counts):
                    self.assertEqual(accepted, pq.is_completed_prefix_matching(
                        rows, chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=[decision[1] for decision in decisions],
                        resolutions=[pq.QUOTE_PRESEGMENTED, "clean"], segment_chunk_counts=counts))
