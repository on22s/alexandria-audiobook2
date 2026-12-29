"""Check the worker and recovery reader on an identical pair of stripped chunks."""

import contextlib
import hashlib
import io
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import lara_auto_quote_rows as auto_rows
import lara_single_turns as turns
import roxy_system_quotes as quotes
from routers import script
import sylphiette_segment_step as step
import three_pass_generate as tp
from tests.test_admitted_speech_cuts import TIGHT, get_open_speech_book, get_prompt_sizes
from tests.test_issue_3250_3098_step1_recovery import _CancelRun, _exact_regions, _Step1CancelHarness
from tests.test_issue_3433_step1_estimate_resume import _step1_client
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from three_pass_run_spec import canonical_spec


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

    def test_a_run_saved_before_open_speeches_counted_finishes_on_the_cuts_that_it_has(self):
        # `・` saves an output estimate, which a new run of this book saves too. Only the name of the plan tells them apart (#4580).
        book = get_open_speech_book("‘’") + "\n\nThe menu listed tea・rice."
        params = replace(TIGHT, quotation_style="‘’", segment_user_prompt_template="SOURCE TEXT:\n{chunk}")

        def get_layout(plan):
            return [r["text"] for r in tp.get_segment_chunk_records(
                book, 1500, params, relocate_source_cuts=plan, context_windows=[10000])]

        params = replace(params, max_input_tokens=max(get_prompt_sizes(get_layout(True), params, True)) - 1)
        before, fresh = get_layout(step.SPEECH_CONTEXT_AUTO_PLAN), get_layout(True)
        self.assertEqual([204, 1379, 1379, 1471, 827, 25], list(map(len, before)))  # The cuts of the build before #4580.
        self.assertEqual((len(before), before[:3]), (len(fresh), fresh[:3]))
        self.assertNotEqual(before[4], fresh[4])
        admitted = canonical_spec(
            prepared_text=book, model_name="fixture", chunk_size=1500, params=params, options={},
            relocate_source_cuts=step.SPEECH_CONTEXT_AUTO_PLAN, context_rescue={"context_rescue_windows": [10000]})
        receipt = {**admitted, "schema": 1, "run_id": "c" * 32, "sha256": "d" * 64,
                   "prepared_text_sha256": hashlib.sha256(book.encode("utf-8")).hexdigest()}

        def run(output, cancel_after, **options):
            sent, checkpoint_path = [], tp.three_pass_checkpoint_path(output)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_CancelRun):
                tp.run_three_pass(_step1_client(checkpoint_path, cancel_after, sent), "fixture", book, params, 1500,
                                  output_path=output, context_windows=[10000], **options)
            return sent, tp.load_generation_delta_checkpoint(checkpoint_path)

        for route in ("receipt", "native"):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / "book.json")
                options = {"run_spec_receipt": receipt} if route == "receipt" else {
                    "relocate_source_cuts": step.SPEECH_CONTEXT_AUTO_PLAN}
                _, saved = run(output, 4, **options)
                self.assertEqual(4, saved["chunks_done"])
                if route == "native":
                    plan, saved, _ = tp.get_output_source_cut_plan(output, book, True)
                    options = {"relocate_source_cuts": plan,
                               "count_unspaced_scripts": tp.get_layout_output_estimate(saved["fingerprint"])}
                sent, finished = run(output, 0, **options)
                self.assertEqual(before[4:], sent)
                # No word is missing, and none is there twice.
                texts = " ".join(row["text"] for row in finished["segmented"])
                self.assertEqual(*(re.sub("[‘’]", "", text).split() for text in (book, texts)))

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
