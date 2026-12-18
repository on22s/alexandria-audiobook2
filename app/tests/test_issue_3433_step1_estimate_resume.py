"""#3433: runs saved before the Chinese/Japanese Step 1 estimate still resume through Generate.

Each run is admitted and cancelled under the estimate main used (characters / 3,
no saved estimate field), then resumed with the current code through the real
start_script_generation -> three_pass_generate.main path. The sentences are
synthetic, written for this test.
"""
import contextlib
import io
import json
import re
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import three_pass_run_spec
from routers import script
from tests.test_issue_3250_3098_step1_recovery import (_CancelRun, _exact_regions, _Step1CancelHarness,
                                                       worker)

_SENTENCES = ("小林推开木门，看见院子里堆满了刚劈好的柴火。", "“你今天怎么回来得这么早？”母亲在厨房里问。",
              "他放下书包，走到井边打了一桶凉水。", "“老师说下午不上课，让我们回家帮忙。”小林答道。",
              "天色渐渐暗下来，远处的山上起了一层薄雾。", "邻居家的狗叫了几声，又趴回门口睡着了。")


def _source(paragraphs):
    return "\n\n".join("".join(_SENTENCES[(index + offset) % len(_SENTENCES)] for offset in range(8))
                       for index in range(paragraphs))


@contextlib.contextmanager
def _planned_before_3433():
    """Admit and run as main did: one estimate, characters / 3, nothing saved about it."""
    ceiling = worker.resolve_completion_ceiling

    def old_ceiling(*args, count_unspaced_scripts=True, **kwargs):
        return ceiling(*args, count_unspaced_scripts=False, **kwargs)
    with patch.object(worker, "resolve_completion_ceiling", old_ceiling), \
            patch.object(worker, "get_output_estimate_fields", return_value={}), \
            patch.object(three_pass_run_spec, "get_output_estimate_fields", return_value={}), \
            patch.object(script, "get_output_estimate_fields", return_value={}):
        yield


class Step1EstimateResumeTests(unittest.TestCase):
    def _harness(self, paragraphs, chunk_size):
        harness = _Step1CancelHarness(_source(paragraphs), chunk_size=chunk_size, config_overrides={
            "three_pass_segmentation": "llm", "three_pass_quoted_must_be_spoken": False})
        self.addCleanup(harness.close)
        return harness

    def _resume(self, harness):
        """Press Generate again and run the worker it schedules through Step 1."""
        script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        command = harness.scheduled[-1][4]
        sent = []

        def create(**kwargs):
            text = "\n".join(str(m.get("content", "")) for m in kwargs.get("messages", []))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            if not match:
                raise _CancelRun("Step 1 finished")
            chunk = match.group(1).strip()
            sent.append(kwargs.get("max_tokens"))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps(_exact_regions(chunk), ensure_ascii=False)), finish_reason="stop")], usage=None)

        def factory(*_args, **_kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.object(sys, "argv", [command[0]] + list(command[3:])), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(_CancelRun):
                worker.main(client_factory=factory)
        return sent, worker.load_generation_delta_checkpoint(
            worker.three_pass_checkpoint_path(str(harness.script_path)))

    def test_run_near_the_output_ceiling_resumes_on_the_chunks_it_has_left(self):
        # Output ceiling 4,096; the finished first chunk needs more than that
        # under the new estimate, the one left needs less (F2).
        harness = self._harness(40, 4500)
        with _planned_before_3433():
            receipt, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertEqual((2, 1), (receipt["chunk_count"], checkpoint["chunks_done"]))
        self.assertNotIn(worker.OUTPUT_ESTIMATE_KEY, receipt["spec"])
        settings = script.get_script_sizing_settings(harness.config)
        self.assertTrue(worker.build_three_pass_request_preflight(
            harness.source.read_text(encoding="utf-8"), settings, 32768, 1)["exceeds_output_ceiling"])
        sent, resumed = self._resume(harness)
        self.assertEqual(1, len(sent))
        self.assertEqual(2, resumed["chunks_done"])

    def test_context_sized_run_replays_the_layout_it_was_admitted_with(self):
        harness = self._harness(120, 40000)
        with _planned_before_3433():
            receipt, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertNotIn(worker.OUTPUT_ESTIMATE_KEY, receipt["spec"])
        # A new run plans this source differently, so a replay on the new
        # estimate would not match the saved chunk digests.
        spec = receipt["spec"]
        fresh = worker.get_segment_chunk_records(
            harness.source.read_text(encoding="utf-8"), 40000, worker.LLMGenParams(**spec["params"]),
            relocate_source_cuts=worker.get_source_cut_plan(spec))
        self.assertNotEqual(spec["chunk_digests"], worker.get_segment_chunk_digests(fresh))
        sent, resumed = self._resume(harness)
        self.assertEqual(receipt["chunk_count"] - 1, len(sent))
        self.assertEqual(receipt["chunk_count"], resumed["chunks_done"])
        # Requests still ask for the new budget, capped at the output ceiling.
        self.assertTrue(all(tokens <= 4096 for tokens in sent))

    def test_new_context_sized_run_saves_its_estimate_and_resumes(self):
        harness = self._harness(120, 40000)
        receipt, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertEqual(worker.UNSPACED_OUTPUT_ESTIMATE, receipt["spec"][worker.OUTPUT_ESTIMATE_KEY])
        sent, resumed = self._resume(harness)
        self.assertEqual(receipt["chunk_count"] - 1, len(sent))
        self.assertEqual(receipt["chunk_count"], resumed["chunks_done"])


if __name__ == "__main__":
    unittest.main()
