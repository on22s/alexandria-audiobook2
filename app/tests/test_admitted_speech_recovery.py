"""Check the worker and recovery reader on an identical pair of stripped chunks."""

import unittest
from unittest.mock import patch

import lara_auto_quote_rows as auto_rows
import lara_single_turns as turns
import roxy_system_quotes as quotes
from routers import script
import three_pass_generate as tp
from tests.test_issue_3250_3098_step1_recovery import _exact_regions, _Step1CancelHarness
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

    def test_a_book_in_its_own_marks_resumes_after_an_update_reads_them_in_another_way(self):
        walk = "Mira saw the dog sleeping by the old gate in the dark and she walked on. " * 3
        plain = f"‘Good morning, all of you.’ She sat down. {walk[:73]}{walk}".strip()
        elided = f"‘Give ‘em all the lamps,’ he said. ‘The boys’ boat came in.’ {walk}".strip()
        harness = _Step1CancelHarness("\n\n".join([plain] * 6 + [elided, plain] * 18), chunk_size=6000)
        self.addCleanup(harness.close)
        harness.config["llm"].update(context_length=4096, max_output_tokens=2400)
        script.atomic_json_write(harness.config, harness.root / "config.json")
        # Before #4250 and #4446 the mark of `‘em` left the end of the later speeches in doubt.
        with (patch.object(quotes, "get_copy_apostrophes", return_value=[]),
              patch.object(auto_rows, "get_copy_apostrophes", return_value=[]),
              patch.object(turns, "_get_marks_without_elisions", side_effect=lambda marks, _stops: marks)):
            _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertEqual((True, ["quote_presegmented"]), (cancelled, checkpoint["resolutions"]))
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
