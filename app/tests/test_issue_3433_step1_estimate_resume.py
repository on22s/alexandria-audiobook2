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


def _planned_step1(printed):
    """-> the Step 1 call count the worker printed in its plan line."""
    return int(re.search(r"Plan: Step 1 ~ (\d+) chunks", printed).group(1))


def _step1_client(checkpoint_path, cancel_after, sent):
    """A provider that answers Step 1 exactly and stops the run at Step 2, or
    once the checkpoint holds cancel_after chunks."""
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
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


_PARAMS = dict(context_length=32768, hard_max_tokens=4096, max_tokens=4096, segmentation="llm",
               quoted_must_be_spoken=False)


_AUTO_PARAMS = dict(_PARAMS, segmentation="auto", quoted_must_be_spoken=True)


def _layout(text, params=_PARAMS, **kwargs):
    return [record["text"] for record in worker.get_segment_chunk_records(
        text, 40000, worker.LLMGenParams(**params), relocate_source_cuts=worker.NATIVE_AUTO_QUOTE_PLAN,
        **kwargs)]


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
        printed = io.StringIO()
        with patch.object(sys, "argv", [command[0]] + list(command[3:])), contextlib.redirect_stdout(printed):
            with self.assertRaises(_CancelRun):
                worker.main(client_factory=factory)
        self.last_planned_step1 = _planned_step1(printed.getvalue())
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
        self.assertEqual(receipt["chunk_count"], self.last_planned_step1)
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
        # The plan line counts the admitted layout, which the old estimate would not give.
        self.assertEqual(receipt["chunk_count"], self.last_planned_step1)
        spec = receipt["spec"]
        self.assertNotEqual(receipt["chunk_count"], len(worker.get_segment_chunk_records(
            harness.source.read_text(encoding="utf-8"), 40000, worker.LLMGenParams(**spec["params"]),
            relocate_source_cuts=worker.get_source_cut_plan(spec), count_unspaced_scripts=False)))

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
    """A native CLI or direct worker run keeps the estimate its checkpoint was planned with."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "book.txt"
        self.text = _source(120)
        self.source.write_text(self.text, encoding="utf-8")
        self.output = self.root / "out.json"
        self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
        atomic_json_write({"llm_mode": "local", "llm": {
            "model_name": "synthetic-local", "base_url": "http://localhost:1234/v1",
            "context_length": 32768, "max_output_tokens": 4096, "retry_initial_delay_seconds": 0,
            "retry_multiplier": 1, "retry_max_delay_seconds": 0.01, "retry_jitter": 0},
            "generation": {"three_pass_segmentation": "llm", "three_pass_chunk_size": 40000,
                           "three_pass_attribute_context_chars": 0, "three_pass_quoted_must_be_spoken": False,
                           "three_pass_delivery_direction": "off", "temperature": 0.3}}, self.root / "config.json")
        self.old, self.fresh = _layout(self.text, count_unspaced_scripts=False), _layout(self.text)
        self.assertNotEqual(len(self.old), len(self.fresh))

    def run_cli(self, cancel_after):
        sent, printed = [], io.StringIO()
        argv = ["three_pass_generate", str(self.source), "--output", str(self.output),
                "--pass2-on-exhaustion", "keep"]
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}), patch.object(sys, "argv", argv), \
                patch.object(worker, "get_runtime_data_dir", return_value=str(self.root)), \
                contextlib.redirect_stdout(printed), self.assertRaises(_CancelRun):
            worker.main(client_factory=lambda *_a, **_k: _step1_client(self.checkpoint_path, cancel_after, sent))
        return sent, _planned_step1(printed.getvalue()), worker.load_generation_delta_checkpoint(
            self.checkpoint_path)

    def run_worker(self):
        """Run the worker directly, as experiments do: no cut plan named, Auto
        quote roles on. These synthetic paragraphs resolve without Step 1
        calls, so the run stops at Step 2 with every chunk in the checkpoint."""
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_CancelRun):
            worker.run_three_pass(_step1_client(self.checkpoint_path, 0, []), "synthetic-local", self.text,
                                  worker.LLMGenParams(**_AUTO_PARAMS), 40000, on_exhaustion="keep",
                                  output_path=str(self.output))
        return worker.load_generation_delta_checkpoint(self.checkpoint_path)

    def test_cli_checkpoint_saved_before_3433_replays_its_layout(self):
        with _planned_before_3433():
            _, _, saved = self.run_cli(cancel_after=1)
        self.assertEqual(1, saved["chunks_done"])
        self.assertNotIn(worker.OUTPUT_ESTIMATE_KEY, saved["fingerprint"])
        sent, planned, resumed = self.run_cli(cancel_after=0)
        self.assertEqual(self.old[1:], sent)
        self.assertEqual(len(self.old), resumed["chunks_done"])
        self.assertEqual(len(self.old), planned)

    def test_cli_new_run_saves_its_estimate_and_resumes_on_its_layout(self):
        sent, planned, saved = self.run_cli(cancel_after=1)
        self.assertEqual(self.fresh[:1], sent)
        self.assertEqual(len(self.fresh), planned)
        self.assertEqual(worker.UNSPACED_OUTPUT_ESTIMATE, saved["fingerprint"][worker.OUTPUT_ESTIMATE_KEY])
        sent, planned, resumed = self.run_cli(cancel_after=0)
        self.assertEqual(self.fresh[1:], sent)
        self.assertEqual(len(self.fresh), resumed["chunks_done"])
        # A checkpoint naming an estimate this code does not know is refused
        # before its layout is trusted.
        damaged = json.loads(json.dumps(resumed))
        damaged["fingerprint"][worker.OUTPUT_ESTIMATE_KEY] = "unspaced_v9"
        import generation_checkpoint_deltas
        with patch.object(generation_checkpoint_deltas, "get_generation_checkpoint_snapshot",
                          return_value=(damaged, "0" * 64)), \
                self.assertRaisesRegex(ValueError, "unknown output estimate"):
            worker.get_output_source_cut_plan(str(self.output), self.text, worker.NATIVE_AUTO_QUOTE_PLAN)

    def test_direct_worker_run_plans_new_and_replays_saved_layouts(self):
        old, fresh = (len(_layout(self.text, params=_AUTO_PARAMS, count_unspaced_scripts=False)),
                      len(_layout(self.text, params=_AUTO_PARAMS)))
        self.assertNotEqual(old, fresh)
        saved = self.run_worker()
        self.assertEqual(fresh, saved["chunks_done"])
        self.assertEqual(worker.UNSPACED_OUTPUT_ESTIMATE, saved["fingerprint"][worker.OUTPUT_ESTIMATE_KEY])
        self.output = self.root / "saved_before.json"
        self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
        with _planned_before_3433():
            self.assertEqual(old, self.run_worker()["chunks_done"])
        resumed = self.run_worker()
        self.assertEqual(old, resumed["chunks_done"])
        self.assertNotIn(worker.OUTPUT_ESTIMATE_KEY, resumed["fingerprint"])

    def test_direct_model_segmented_run_restarts_a_checkpoint_saved_before_3433(self):
        # Without Auto quote roles a direct call reads no saved plan (as on
        # main), so it cannot replay the old layout: it starts Step 1 again
        # on the new one and never mixes the two.
        with _planned_before_3433(), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_CancelRun):
            worker.run_three_pass(_step1_client(self.checkpoint_path, 1, []), "synthetic-local", self.text,
                                  worker.LLMGenParams(**_PARAMS), 40000, on_exhaustion="keep",
                                  output_path=str(self.output))
        self.assertEqual(1, worker.load_generation_delta_checkpoint(self.checkpoint_path)["chunks_done"])
        sent = []
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_CancelRun):
            worker.run_three_pass(_step1_client(self.checkpoint_path, 0, sent), "synthetic-local", self.text,
                                  worker.LLMGenParams(**_PARAMS), 40000, on_exhaustion="keep",
                                  output_path=str(self.output))
        self.assertEqual(self.fresh, sent)
        restarted = worker.load_generation_delta_checkpoint(self.checkpoint_path)
        self.assertEqual(len(self.fresh), restarted["chunks_done"])
        self.assertEqual(worker.UNSPACED_OUTPUT_ESTIMATE, restarted["fingerprint"][worker.OUTPUT_ESTIMATE_KEY])


if __name__ == "__main__":
    unittest.main()
