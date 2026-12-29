"""Check the worker and recovery reader on an identical pair of stripped chunks."""

import unittest

from routers import script
import three_pass_generate as tp
from tests.test_issue_3250_3098_step1_recovery import _Step1CancelHarness
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads


LEFT = "“Follow the road. " + " ".join(f"Pass gate {n} and keep walking." for n in range(20))
RIGHT = "Bring the map and the blue lantern.”"


class AdmittedSpeechRecoveryTests(unittest.TestCase):
    def test_cancelled_after_a_speech_can_resume_without_requesting_its_last_words(self):
        harness = _Step1CancelHarness(LEFT + " " + RIGHT + "\n\nThe next day was warm.", chunk_size=len(LEFT))
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(
            lambda _: self.fail("the cut speech reached the model"), cancel_after_chunks=2)
        self.assertTrue(cancelled)
        self.assertEqual(3, receipt["chunk_count"])
        self.assertEqual(["quote_presegmented_continuation"] * 2, checkpoint["resolutions"])
        self.assertEqual([{"type": "SPOKEN", "text": LEFT[1:]}, {"type": "SPOKEN", "text": RIGHT[:-1]}],
                         checkpoint["segmented"])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_stripped_line_feed_still_refuses_skip_after_model_failure(self):
        harness = _Harness({}, config=_config(custom_chunk=len(LEFT)), source_text=LEFT + "\n" + RIGHT)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertEqual(2, receipt["chunk_count"])
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
        saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
        self.assertEqual(("segment_failed", 1), (saved["stage"], saved["chunks_done"]))
        before = harness.snapshot()
        response = harness.api("post", "/api/generate_script/skip", {"chunk": 2})
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual("unvouched_quote_split", response.json()["detail"]["findings"][0]["code"])
        self.assertEqual(before, harness.snapshot())
