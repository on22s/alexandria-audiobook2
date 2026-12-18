"""#3433: runs saved before the Chinese/Japanese Step 1 estimate still resume through Generate.

Each run is admitted and cancelled under the estimate main used (characters / 3,
no saved estimate field), then resumed with the current code through the real
start_script_generation -> three_pass_generate.main path. The sentences are
synthetic, written for this test.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import three_pass_run_spec
from routers import script
from tests.test_issue_3250_3098_step1_recovery import (_CancelRun, _exact_regions, _Step1CancelHarness,
                                                       worker)
from utils import atomic_json_write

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


    def test_resume_sizing_uses_the_saved_estimate_and_the_chunks_left(self):
        settings = {"chunk_size": 4500}
        saved = {"relocate_source_cuts": "auto_quote_roles_bounded_splits",
                 worker.OUTPUT_ESTIMATE_KEY: worker.UNSPACED_OUTPUT_ESTIMATE}
        checkpoint = {"chunks_done": 3, "fingerprint": {}}
        for receipt, checkpoint_identity, expected in (
                ({"spec": saved}, {}, (True, 3)), ({"spec": {}}, {}, (False, 3)),
                (None, saved, (True, 3)), (None, {}, (False, 3))):
            with self.subTest(receipt=receipt is not None, identity=checkpoint_identity):
                sized = script.get_resume_sizing_settings(
                    settings, receipt, dict(checkpoint, fingerprint=checkpoint_identity))
                self.assertEqual(expected, (sized["count_unspaced_scripts"], sized["segment_chunks_done"]))
        failed = dict(checkpoint, diagnostic_failures=[{"pass": "segment"}],
                      diagnostic_segment_resume={"chunks_done": 1})
        self.assertEqual(1, script.get_resume_sizing_settings(settings, {"spec": {}}, failed)["segment_chunks_done"])


class CliStep1EstimateResumeTests(unittest.TestCase):
    """A native CLI run keeps the estimate its checkpoint was planned with."""

    def test_cli_checkpoint_saved_before_3433_replays_its_layout(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "book.txt"
        source.write_text(_source(120), encoding="utf-8")
        output = root / "out.json"
        atomic_json_write({"llm_mode": "local", "llm": {
            "model_name": "synthetic-local", "base_url": "http://localhost:1234/v1",
            "context_length": 32768, "max_output_tokens": 4096, "retry_initial_delay_seconds": 0,
            "retry_multiplier": 1, "retry_max_delay_seconds": 0.01, "retry_jitter": 0},
            "generation": {"three_pass_segmentation": "llm", "three_pass_chunk_size": 40000,
                           "three_pass_attribute_context_chars": 0, "three_pass_quoted_must_be_spoken": False,
                           "three_pass_delivery_direction": "off", "temperature": 0.3}}, root / "config.json")
        checkpoint_path = worker.three_pass_checkpoint_path(str(output))

        def run(cancel_after):
            sent = []

            def create(**kwargs):
                text = "\n".join(str(m.get("content", "")) for m in kwargs.get("messages", []))
                match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
                saved = (worker.load_generation_delta_checkpoint(checkpoint_path)
                         if os.path.exists(checkpoint_path) else None)
                if not match or (cancel_after and saved and saved["chunks_done"] >= cancel_after):
                    raise _CancelRun("stop")
                sent.append(match.group(1).strip())
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=json.dumps(_exact_regions(sent[-1]), ensure_ascii=False)),
                    finish_reason="stop")], usage=None)

            def factory(*_args, **_kwargs):
                return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            argv = ["three_pass_generate", str(source), "--output", str(output), "--pass2-on-exhaustion", "keep"]
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), patch.object(sys, "argv", argv), \
                    patch.object(worker, "get_runtime_data_dir", return_value=str(root)), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_CancelRun):
                worker.main(client_factory=factory)
            return sent, worker.load_generation_delta_checkpoint(checkpoint_path)

        with _planned_before_3433():
            _, saved = run(cancel_after=1)
        self.assertEqual(1, saved["chunks_done"])
        self.assertNotIn(worker.OUTPUT_ESTIMATE_KEY, saved["fingerprint"])
        sent, resumed = run(cancel_after=0)
        self.assertGreater(len(sent), 1)
        self.assertEqual(1 + len(sent), resumed["chunks_done"])
        old = worker.get_segment_chunk_records(
            source.read_text(encoding="utf-8"), 40000,
            worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, max_tokens=4096, segmentation="llm",
                                quoted_must_be_spoken=False),
            relocate_source_cuts=worker.NATIVE_AUTO_QUOTE_PLAN, count_unspaced_scripts=False)
        self.assertEqual([record["text"] for record in old[1:]], sent)
        fresh = worker.get_segment_chunk_records(
            source.read_text(encoding="utf-8"), 40000,
            worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, max_tokens=4096, segmentation="llm",
                                quoted_must_be_spoken=False),
            relocate_source_cuts=worker.NATIVE_AUTO_QUOTE_PLAN)
        self.assertNotEqual(len(old), len(fresh))


if __name__ == "__main__":
    unittest.main()
