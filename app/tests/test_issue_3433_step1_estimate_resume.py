"""#3433: runs saved before the Chinese/Japanese Step 1 estimate still resume through Generate.

Each run is admitted and cancelled under the estimate main used (characters / 3,
no saved estimate field), then resumed with the current code through the real
start_script_generation -> three_pass_generate.main path. The sentences are
synthetic, written for this test.
"""
import asyncio
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import core
import sylphiette_three_pass_settings
import three_pass_run_spec
from almanfi_failover import FailoverClient
from attribution_prompt_variants import USER_VARIANTS, builtin_texts
from cast_list import get_cast_list_path, save_cast_list
from config_settings import AppConfig, GenerationConfig, LLMConfig, PromptConfig, TTSConfig, load_app_config
from julie_config_secrets import get_config_to_save
from lmstudio_settings import get_active_llm_config, get_failover_llm_config
from paul_cast_parts import get_cast_prompt_settings
from routers import ruijerd_script_batch, script
from tests.test_issue_3250_3098_step1_recovery import (_CancelRun, _exact_regions, _Step1CancelHarness,
                                                       worker)
from utils import atomic_json_write
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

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
    with patch_family(THREE_PASS_FAMILY, "resolve_completion_ceiling", old_ceiling), \
            patch.object(worker, "get_output_estimate_fields", return_value={}), \
            patch.object(three_pass_run_spec, "get_output_estimate_fields", return_value={}), \
            patch.object(ruijerd_script_recovery_admission, "get_output_estimate_fields", return_value={}):
        yield


def _with_failover(client):
    """The client of a run whose settings name a second model."""
    return FailoverClient(client, "synthetic-local", client, "synthetic-second")


def _save_large_cast(root, source):
    """Save a cast whose aliases take about 3,700 tokens of every Step 2 prompt; -> its path."""
    path = get_cast_list_path(str(source), str(root))
    save_cast_list(path, [{"name": "小林", "aliases": [f"THE DETECTIVE AT STATION {index}" for index in range(350)]}])
    return path


def _planned_step1(printed):
    """-> the Step 1 call count the worker printed in its plan line, or None if it stopped before that."""
    plan = re.search(r"Plan: Step 1 ~ (\d+) chunks", printed)
    return int(plan.group(1)) if plan else None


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
        text, 40000, worker.LLMGenParams(**params),
        relocate_source_cuts=kwargs.pop("relocate_source_cuts", worker.NATIVE_AUTO_QUOTE_PLAN), **kwargs)]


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

    def _admit_before_receipts(self, harness, cast=None):
        """-> the worker command an app admission made before run receipts existed."""
        if cast:
            shutil.copyfile(cast, script.get_run_cast_path())
        source = str(harness.source)
        selection = script.capture_generation_selection(str(harness.root), source)
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        atomic_json_write(dict(state, script_generation_input_file=source, script_generation_options={
            "strip_front_matter": True, "first_person_narrator": None,
            "cast_sha256": hashlib.sha256(Path(cast).read_bytes()).hexdigest() if cast else None},
            script_generation_selection=selection, script_generation_base_sha256=None,
            script_generation_run_id="b" * 32), harness.root / "state.json")
        return script.build_generate_script_command(
            source, strip_front_matter=True, selection_binding=dict(selection, run_id="b" * 32),
            cast_file=script.get_run_cast_path() if cast else None)

    def _run_worker(self, command, responder, wrap=lambda client: client):
        sent = []

        def create(**kwargs):
            text = "\n".join(str(m.get("content", "")) for m in kwargs.get("messages", []))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            if not match:
                raise _CancelRun("Step 1 finished")
            sent.append(match.group(1).strip())
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps(responder(sent[-1]), ensure_ascii=False)), finish_reason="stop")], usage=None)
        with patch.object(sys, "argv", [command[0]] + list(command[3:])), contextlib.redirect_stdout(io.StringIO()):
            try:
                worker.main(client_factory=lambda *_a, **_k: wrap(SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=create)))))
            except (_CancelRun, SystemExit):
                pass
        return sent

    def _cancel_before_receipts(self, harness, layout, before_3433, cast=None):
        """Run an admission made before receipts and stop it while it sends the second chunk."""
        with _planned_before_3433() if before_3433 else contextlib.nullcontext():
            self.assertEqual(layout[:2], self._run_worker(
                self._admit_before_receipts(harness, cast), lambda chunk: (_ for _ in ()).throw(_CancelRun("stop"))
                if chunk != layout[0] else _exact_regions(chunk)))
        checkpoint_path = worker.three_pass_checkpoint_path(str(harness.script_path))
        self.assertEqual(1, worker.load_generation_delta_checkpoint(checkpoint_path)["chunks_done"])
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        state.pop("script_generation_run_id")
        atomic_json_write(state, harness.root / "state.json")
        self.assertFalse(Path(script.run_spec_receipt.receipt_path(str(harness.root))).exists())
        return checkpoint_path

    def test_run_admitted_before_receipts_resumes_on_its_saved_estimate(self):
        # Score2 assumption 3: Generate resumes a run with no receipt and
        # requires the worker to match its checkpoint. Without a cut plan to
        # read, the worker still needs the checkpoint's estimate (main resumes it).
        for before_3433 in (True, False):
            with self.subTest(before_3433=before_3433):
                harness = self._harness(120, 40000)
                text = harness.source.read_text(encoding="utf-8")
                layout = _layout(text, count_unspaced_scripts=not before_3433, relocate_source_cuts=False)
                self.assertNotEqual(len(layout), len(_layout(
                    text, count_unspaced_scripts=before_3433, relocate_source_cuts=False)))
                checkpoint_path = self._cancel_before_receipts(harness, layout, before_3433)
                script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
                command = harness.scheduled[-1][4]
                self.assertIn("--require-matching-checkpoint", command)
                self.assertNotIn("--run-spec-receipt", command)
                self.assertEqual(layout[1:], self._run_worker(command, _exact_regions))
                self.assertEqual(len(layout), worker.load_generation_delta_checkpoint(checkpoint_path)["chunks_done"])

    def test_generate_sizes_a_run_from_before_receipts_with_the_old_cast_default(self):
        # The aliases do not fit this input ceiling. The run was saved while an
        # unset option meant off, so Generate admits it and the worker resumes it.
        harness = self._harness(40, 2600)
        harness.config["llm"]["max_input_tokens"] = 5000
        atomic_json_write(harness.config, harness.root / "config.json")
        cast = _save_large_cast(harness.root, harness.source)
        layout = [record["text"] for record in worker.get_segment_chunk_records(
            harness.source.read_text(encoding="utf-8"), 2600, worker.LLMGenParams(**_PARAMS))]
        with patch('cast_list_settings.DEFAULT_INCREMENTAL', False):
            checkpoint_path = self._cancel_before_receipts(harness, layout, False, cast)

        def generate():
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        self._set_choice(harness, True)
        with self.assertRaises(script.HTTPException) as refused:
            generate()
        self.assertEqual(400, refused.exception.status_code)
        self.assertIn("does not fit", str(refused.exception.detail))
        self.assertEqual([], harness.scheduled)

        self._set_choice(harness, None)
        generate()
        command = harness.scheduled[-1][4]
        self.assertIn("--require-matching-checkpoint", command)
        self.assertEqual(layout[1:], self._run_worker(command, _exact_regions))
        self.assertEqual(len(layout), worker.load_generation_delta_checkpoint(checkpoint_path)["chunks_done"])

    def _set_choice(self, harness, incremental):
        generation = {key: value for key, value in harness.config["generation"].items() if key != "cast_list_incremental"}
        if incremental is not None:
            generation["cast_list_incremental"] = incremental
        atomic_json_write(dict(harness.config, generation=generation), harness.root / "config.json")

    def test_run_admitted_before_receipts_is_sized_on_its_saved_layout(self):
        # Generate sizes the resumed run before a worker starts: its own
        # layout at 12,000 is over the 4,096 ceiling, so it is refused.
        harness = self._harness(120, 12000)
        text = harness.source.read_text(encoding="utf-8")
        with _planned_before_3433():
            layout = [record["text"] for record in worker.get_segment_chunk_records(
                text, 12000, worker.LLMGenParams(**_PARAMS), count_unspaced_scripts=False)]
            self._cancel_before_receipts(harness, layout, True)
        with self.assertRaises(script.HTTPException) as refused:
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        self.assertEqual(400, refused.exception.status_code)
        self.assertIn("4096", str(refused.exception.detail))
        self.assertEqual([], harness.scheduled)

    def test_unreadable_saved_estimate_is_left_to_the_worker_loader(self):
        # A checkpoint naming an estimate this code does not know is not read
        # for its layout; the worker's loader then refuses it, because a new
        # run would write over the saved progress (#3646).
        harness = self._harness(120, 40000)
        text = harness.source.read_text(encoding="utf-8")
        layout = _layout(text, relocate_source_cuts=False)
        checkpoint_path = self._cancel_before_receipts(harness, layout, False)
        from generation_checkpoint_deltas import GenerationCheckpointDeltas
        damaged = worker.load_generation_delta_checkpoint(checkpoint_path)
        damaged["fingerprint"][worker.OUTPUT_ESTIMATE_KEY] = "unspaced_v9"
        GenerationCheckpointDeltas(checkpoint_path, reset=True).save_checkpoint(damaged, compact=True)
        before = Path(checkpoint_path).read_bytes()
        self.assertEqual([], self._run_worker(self._admit_before_receipts(harness), _exact_regions))
        self.assertEqual(before, Path(checkpoint_path).read_bytes())

    def test_generate_and_retry_resume_a_native_checkpoint_with_the_original_url_spelling(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            for route in ("/api/generate_script", "/api/generate_script/retry"):
                with self.subTest(route=route):
                    harness = self._harness(120, 40000)
                    url = "HTTP://LOCALHOST:1234/v1"
                    config = harness.root / "config.json"
                    harness.config["llm"]["base_url"] = url
                    atomic_json_write(harness.config, config)
                    layout = _layout(harness.source.read_text(encoding="utf-8"), relocate_source_cuts=False)
                    # Only the old writer used the exact spelling from Setup. Fail on chunk two.
                    with patch("sylphiette_three_pass_checkpoint.get_endpoint_identity", lambda value: value):
                        self._run_worker(self._admit_before_receipts(harness), lambda chunk, layout=layout: (
                            _exact_regions(chunk) if chunk == layout[0] else [{"type": "NARRATOR", "text": "x"}]))
                    checkpoint = worker.three_pass_checkpoint_path(str(harness.script_path))
                    saved = worker.load_generation_delta_checkpoint(checkpoint)
                    self.assertIsInstance(saved["failed"], dict)
                    self.assertEqual(1, saved["chunks_done"])

                    def saved_files(root=harness.root):
                        return {path: path.read_bytes() for path in root.rglob("*")
                                if path.is_file() and path.suffix != ".lock"}

                    harness.config["llm"]["base_url"] = url + "/other"
                    atomic_json_write(harness.config, config)
                    before = saved_files()
                    response = client.post(route, json={"strip_front_matter": True})
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual([], harness.scheduled)
                    self.assertEqual(before, saved_files())

                    harness.config["llm"]["base_url"] = url
                    atomic_json_write(harness.config, config)
                    response = client.post(route, json={"strip_front_matter": True})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(1, len(harness.scheduled))
                    receipt = script.run_spec_receipt.load_receipt(str(harness.root))
                    self.assertTrue(receipt["spec"]["legacy_runtime"])
                    self.assertEqual(saved["fingerprint"]["settings_sha256"], receipt["fingerprint"]["settings_sha256"])
                    self.assertEqual(layout[1:], self._run_worker(harness.scheduled[0][4], _exact_regions))
                    resumed = worker.load_generation_delta_checkpoint(checkpoint)
                    self.assertEqual(len(layout), resumed["chunks_done"])
                    self.assertEqual(saved["segmented"], resumed["segmented"][:len(saved["segmented"])])

    def test_failed_run_from_before_receipts_is_upgraded_on_its_own_layout(self):
        # S2: Retry upgrades a failed native run that has no receipt. The new
        # receipt keeps the checkpoint's identity and the layout its estimate
        # planned, and the worker resumes that layout at the failed chunk.
        def one_model(client):
            return client
        for before_3433, cast_enabled, wrap, has_cast in (
                (True, True, one_model, False), (False, True, one_model, False), (True, False, one_model, False),
                (False, False, one_model, False), (False, False, _with_failover, False),
                (False, True, _with_failover, False), (False, True, one_model, True), (False, False, one_model, True)):
            with self.subTest(before_3433=before_3433, cast_enabled=cast_enabled, wrap=wrap.__name__, has_cast=has_cast):
                harness = self._harness(120, 40000)
                cast = _save_large_cast(harness.root, harness.source) if has_cast else None
                if wrap is _with_failover:
                    harness.config.update(llm_failover=True, llm_local=harness.config["llm"], llm_remote=dict(
                        harness.config["llm"], model_name="synthetic-second", base_url="http://localhost:1235/v1"))
                    atomic_json_write(harness.config, harness.root / "config.json")
                text = harness.source.read_text(encoding="utf-8")
                layout = _layout(text, count_unspaced_scripts=not before_3433, relocate_source_cuts=False)
                with (_planned_before_3433() if before_3433 else contextlib.nullcontext(),
                      patch('cast_list_settings.DEFAULT_INCREMENTAL', cast_enabled)):
                    self._run_worker(self._admit_before_receipts(harness, cast), lambda chunk, layout=layout: (
                        _exact_regions(chunk) if chunk == layout[0] else [{"type": "NARRATOR", "text": "x"}]), wrap)
                saved = worker.load_generation_delta_checkpoint(
                    worker.three_pass_checkpoint_path(str(harness.script_path)))
                self.assertIsInstance(saved["failed"], dict)
                self.assertEqual(1, saved["chunks_done"])
                self.assertEqual(not before_3433, worker.OUTPUT_ESTIMATE_KEY in saved["fingerprint"])

                def retry(harness=harness):
                    script.start_script_generation(
                        script.BackgroundTasks(), str(harness.source),
                        script.GenerateScriptRequest(strip_front_matter=True), require_recovery=True)
                self._set_choice(harness, not cast_enabled)     # The user's own choice is a real change.
                with self.assertRaises(script.HTTPException) as refused:
                    retry()
                self.assertEqual(409, refused.exception.status_code)
                self.assertEqual([], harness.scheduled)
                self._set_choice(harness, None)
                retry()
                receipt = script.run_spec_receipt.load_receipt(str(harness.root))
                self.assertTrue(receipt["spec"]["legacy_runtime"])
                self.assertEqual((cast_enabled, cast_enabled), (receipt["spec"]["settings"].get("cast_aliases", False),
                                                                receipt["spec"]["params"]["cast_aliases"]))
                self.assertEqual(worker.get_segment_chunk_digests([{"text": chunk} for chunk in layout]),
                                 receipt["spec"]["chunk_digests"])
                self.assertEqual({key: value for key, value in saved["fingerprint"].items() if key != "model_binding"},
                                 receipt["fingerprint"])
                self.assertEqual(layout[1:], self._run_worker(harness.scheduled[-1][4], _exact_regions, wrap))

    def test_manual_recovery_of_a_run_from_before_receipts_counts_words_on_its_own_layout(self):
        # S4: with no receipt, the progress the manifest reports after a
        # pasted Step 1 reply is counted on the layout the run was planned with.
        for before_3433 in (True, False):
            with self.subTest(before_3433=before_3433):
                harness = self._harness(120, 40000)
                text = harness.source.read_text(encoding="utf-8")
                layout = _layout(text, count_unspaced_scripts=not before_3433, relocate_source_cuts=False)
                other = _layout(text, count_unspaced_scripts=before_3433, relocate_source_cuts=False)
                done = sum(len(chunk.split()) for chunk in layout[:2])
                self.assertNotEqual(done, sum(len(chunk.split()) for chunk in other[:2]))
                with _planned_before_3433() if before_3433 else contextlib.nullcontext():
                    self._run_worker(self._admit_before_receipts(harness), lambda chunk, layout=layout: (
                        _exact_regions(chunk) if chunk == layout[0] else [{"type": "NARRATOR", "text": "x"}]))
                checkpoint = script.get_current_generation_checkpoint()
                self.assertEqual(layout[1], checkpoint["failed"]["source"])
                result = script.apply_manual_recovery(
                    _exact_regions(layout[1]), "manual",
                    expected_checkpoint_token=script.get_script_recovery_token(checkpoint))
                self.assertTrue(result["accepted"], result)
                manifest = json.loads(Path(worker.three_pass_manifest_path(str(harness.script_path))).read_text(
                    encoding="utf-8"))
                self.assertEqual(done, manifest["progress"]["source_words_completed"])

    def test_resume_sizing_uses_the_saved_layout_estimate_and_counts_every_chunk(self):
        settings = {"chunk_size": 4500}
        saved = {"relocate_source_cuts": "auto_quote_roles_bounded_splits",
                 worker.OUTPUT_ESTIMATE_KEY: worker.UNSPACED_OUTPUT_ESTIMATE}
        # A run without a saved quotation style keeps the reading without one.
        for receipt, checkpoint_identity, expected, style in (
                ({"spec": saved}, {}, True, ""), ({"spec": {}}, saved, False, ""),
                (None, saved, True, ""), (None, {}, False, ""),
                ({"spec": dict(saved, quotation_style="‘’")}, {}, True, "‘’"),
                (None, dict(saved, quotation_style="‘’"), True, "‘’")):
            with self.subTest(receipt=receipt is not None, identity=checkpoint_identity):
                sized = script.get_resume_sizing_settings(
                    settings, receipt, {"chunks_done": 3, "fingerprint": checkpoint_identity})
                self.assertEqual({"chunk_size": 4500, "relocate_source_cuts": sized["relocate_source_cuts"],
                                  "count_unspaced_scripts": expected, "quotation_style": style}, sized)


    def test_resume_sizing_uses_the_cast_setting_of_the_receipt(self):
        for now in ({}, {"cast_aliases": True}):
            for then in ({}, {"cast_aliases": True}):
                with self.subTest(now=now, then=then):
                    others = {"attribute_batch_size": 7, "cast": {"names": ["HOLMES"]}, "chunk_size": 4500}
                    sized = script.get_resume_sizing_settings({**others, **now}, {"spec": {"settings": then}}, None)
                    self.assertEqual({**others, **then}, {key: value for key, value in sized.items()
                                                          if key in others or key == "cast_aliases"})


def _check_admission_defaults(test):
    """Before #4727 only the separate admission check still counts an empty body."""
    separate = getattr(ruijerd_script_batch, "_UNSHARED_DEFAULTS", None)
    if separate is None:
        return test

    def check(self):
        self.assertEqual(separate | {"cast_list_incremental"},
                         sylphiette_three_pass_settings._UNSHARED_DEFAULTS | {"provider_extra_body"})
        self.assertNotIn("provider_extra_body", sylphiette_three_pass_settings._UNSHARED_DEFAULTS)

    return check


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

    def run_cli(self, cancel_after, *flags, stops=_CancelRun, argv=None, wrap=lambda client: client):
        sent, printed = [], io.StringIO()
        argv = argv or ["three_pass_generate", str(self.source), "--output", str(self.output),
                        "--pass2-on-exhaustion", "keep", *flags]
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}), patch.object(sys, "argv", argv), \
                patch_family(THREE_PASS_FAMILY, "get_runtime_data_dir", return_value=str(self.root)), \
                contextlib.redirect_stdout(printed), self.assertRaises(stops) as stopped:
            worker.main(client_factory=lambda *_a, **_k: wrap(_step1_client(self.checkpoint_path, cancel_after, sent)))
        self.printed, self.stopped = printed.getvalue(), stopped.exception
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

    def test_native_resume_uses_the_old_cast_default_only_for_matching_work(self):
        for wrap in (lambda client: client, _with_failover):
            with self.subTest(failover=wrap is _with_failover):
                self.set_chunk_size(40000)
                self.output = self.root / f"{wrap.__name__}.json"
                self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
                with patch('cast_list_settings.DEFAULT_INCREMENTAL', False):
                    _, _, saved = self.run_cli(cancel_after=1, wrap=wrap)
                self.assertEqual(1, saved["chunks_done"])
                sent, planned, resumed = self.run_cli(cancel_after=0, wrap=wrap)
                self.assertEqual(planned - 1, len(sent))
                self.assertEqual(saved["fingerprint"], resumed["fingerprint"])
                self.assertEqual(saved["segmented"], resumed["segmented"][:len(saved["segmented"])])

                # A real settings change must not reuse that checkpoint.
                self.set_chunk_size(12000)
                sent, planned, restarted = self.run_cli(cancel_after=0, wrap=wrap)
                self.assertEqual(planned, len(sent))
                self.assertNotEqual(saved["fingerprint"], restarted["fingerprint"])

    def test_the_old_cast_default_needs_finished_chunks_and_an_unchanged_file(self):
        from generation_checkpoint_deltas import GenerationCheckpointDeltas
        with patch('cast_list_settings.DEFAULT_INCREMENTAL', False):
            _, _, saved = self.run_cli(cancel_after=1)
        # The worker reads the file again later. If it changed, that must not start a run with the old default.
        with patch.object(worker, "run_three_pass", side_effect=_CancelRun("stop")) as run:
            self.run_cli(cancel_after=0)
        self.assertIs(True, run.call_args.kwargs["require_matching_checkpoint"])

        # Nothing to resume: the run starts with the new default.
        GenerationCheckpointDeltas(self.checkpoint_path, reset=True).save_checkpoint(
            dict(saved, chunks_done=0, segmented=[], resolutions=[], segment_chunk_counts=[]), compact=True)
        sent, planned, started = self.run_cli(cancel_after=0)
        self.assertEqual(planned, len(sent))
        self.assertNotEqual(saved["fingerprint"], started["fingerprint"])

    def test_an_explicit_choice_does_not_use_the_old_cast_default(self):
        for name, flags, saved_choice in (("flag", ["--cast-aliases"], None), ("saved", [], True)):
            with self.subTest(name=name):
                self.output = self.root / f"{name}.json"
                self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
                self.set_generation(cast_list_incremental=None)
                with patch('cast_list_settings.DEFAULT_INCREMENTAL', False):
                    _, _, saved = self.run_cli(1)
                self.set_generation(cast_list_incremental=saved_choice)
                sent, planned, restarted = self.run_cli(0, *flags)
                self.assertEqual(planned, len(sent))
                self.assertNotEqual(saved["fingerprint"], restarted["fingerprint"])

    def test_the_matching_checkpoint_flag_is_only_for_app_and_batch_runs(self):
        # Those runs name the source that the checkpoint must match. A native
        # run does not, so it is refused before it sends anything.
        _, _, saved = self.run_cli(1)
        for output in ([], ["--output", str(self.output)]):
            with self.subTest(output=bool(output)):
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    sent, _, kept = self.run_cli(0, stops=(SystemExit, _CancelRun), argv=[
                        "three_pass_generate", str(self.source), "--require-matching-checkpoint", *output])
                self.assertEqual([], sent)
                self.assertEqual("2", str(self.stopped))
                self.assertIn("Active generation identity requires both digests", errors.getvalue())
                self.assertEqual(saved, kept)

    def test_the_old_cast_default_leaves_the_keep_scope_to_the_loader(self):
        native = worker.get_native_three_pass_fingerprint

        def before_scopes(*args, **kwargs):
            return native(*args, **dict(kwargs, keep_scope=None))
        for saved_scope, scope in (("line", "batch"), ("batch", "line"), (None, "line")):
            with self.subTest(saved_scope=saved_scope, scope=scope):
                self.output = self.root / f"{saved_scope}.json"
                self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
                with patch('cast_list_settings.DEFAULT_INCREMENTAL', False), \
                        (patch.object(worker, "get_native_three_pass_fingerprint", before_scopes)
                         if saved_scope is None else contextlib.nullcontext()):
                    _, _, saved = self.run_cli(1, "--pass2-keep-scope", saved_scope or "line")
                self.assertEqual(1, saved["chunks_done"])
                if saved_scope is None:
                    sent, planned, resumed = self.run_cli(0, "--pass2-keep-scope", scope)
                    self.assertEqual(planned - 1, len(sent))
                    self.assertEqual(planned, resumed["chunks_done"])
                    continue
                sent, _, kept = self.run_cli(0, "--pass2-keep-scope", scope, stops=SystemExit)
                self.assertEqual([], sent)
                self.assertIn("different pass-2 keep scope", self.printed)
                self.assertEqual(saved, kept)

    def test_a_batch_resumes_older_progress_whose_aliases_no_longer_fit(self):
        # Fixed input ceiling: the prompt fits without the aliases only.
        config = self.set_chunk_size(2600)
        config["llm"]["max_input_tokens"] = 9000
        atomic_json_write(config, self.root / "config.json")
        cast = _save_large_cast(self.root, self.source)
        self.output = self.root / "scripts" / "book.json"
        self.output.parent.mkdir()
        self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
        with self.assertRaisesRegex(script.HTTPException, "does not fit"):
            self.run_batch()                                    # A new run has no smaller prompt to fall back on.
        with patch('cast_list_settings.DEFAULT_INCREMENTAL', False):
            _, planned, saved = self.run_cli(1, "--cast-file", cast)
        with self.assertRaisesRegex(script.HTTPException, "does not fit"):
            self.run_batch(incremental=True)

        # A changed setting: the worker keeps the progress, because it cannot
        # start a run whose own prompt was never shown to fit.
        self.set_generation(temperature=0.5)
        command, sent, kept = self.run_batch(stops=SystemExit)
        self.assertEqual([], sent)
        self.assertIn("does not match this source and settings; it was preserved", self.printed)
        self.assertEqual(saved, kept)

        # It is sized as a run with the option off; nothing else is left out.
        job = {"filename": "book.txt", "input_path": str(self.source), "output_path": str(self.output)}
        fallback, off = (script.get_batch_script_sizing(
            {**job, "cast_list_settings": {"incremental": incremental}, "cast_aliases_use_default": incremental},
            self.text, script.get_script_sizing_settings(config), 32768, None, cast)[0] for incremental in (True, False))
        self.assertEqual({**off, "needs_saved_progress": True}, fallback)

        # docs/features/incremental-cast.md: put the setting back to resume,
        # or turn the option off to start the book over.
        self.set_generation(temperature=0.3)
        command, sent, resumed = self.run_batch()
        self.assertEqual([], [part for part in command if part in ("--cast-aliases", "--no-cast-aliases")])
        self.assertEqual(planned - 1, len(sent))
        self.assertEqual((saved["fingerprint"], planned), (resumed["fingerprint"], resumed["chunks_done"]))
        self.set_generation(temperature=0.5, cast_list_incremental=False)
        _, sent, _ = self.run_batch()
        self.assertEqual(planned, len(sent))

    def run_batch(self, *, incremental=None, stops=_CancelRun, late=None, workers=1):
        """Start the book as a batch and run it; -> (worker command, sent chunks, checkpoint), if a worker ran.

        late: the moment of the run at which Setup saves, and the settings (see set_generation) or the save itself."""
        ran = []
        size_workers = ruijerd_script_batch._get_batch_script_workers

        def save_at(moment):
            if late and late[0] == moment:
                late[1]() if callable(late[1]) else self.set_generation(**late[1])

        def size(*args, **kwargs):
            save_at("workers sized")
            return size_workers(*args, **kwargs)

        def stream(command, *_args, **_kwargs):
            save_at("worker started")
            sent, _, checkpoint = self.run_cli(0, stops=stops, argv=[command[0], *command[3:]])
            ran.append((command, sent, checkpoint))
            return 1, None
        states = copy.deepcopy(core.process_state)
        for state in states.values():
            state["running"] = False
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        tasks = script.BackgroundTasks()
        with contextlib.ExitStack() as stack:
            for name, value in (("DATA_DIR", str(self.root)), ("UPLOADS_DIR", str(self.root)),
                                ("SCRIPTS_DIR", str(self.output.parent)), ("process_state", states),
                                ("CONFIG_PATH", str(self.root / "config.json"))):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value))
            for name, value in (("process_state", states), ("_task_claims", {}), ("_gpu_leases", {}),
                                ("RUN_HISTORY_DIR", str(logs)), ("API_LOG_DIR", str(logs)), ("DATA_DIR", str(self.root))):
                stack.enter_context(patch.object(core, name, value))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings", return_value=(True, {}, "test")))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream))
            stack.enter_context(patch.object(ruijerd_script_batch, "_get_batch_script_workers", size))
            try:
                asyncio.run(script.generate_script_batch_start(script.BatchScriptRequest(
                    tasks=[{"filename": "book.txt"}], cast_list_settings={"incremental": incremental}), tasks))
                save_at("admitted")
                asyncio.run(tasks())
            finally:
                core.release_pending_task_claims()
            self.batch_log = "\n".join(states["batch_script"]["logs"])
            self.batch_rows = [row["status"] for row in states["batch_script"]["tasks"]]
            self.assertEqual(workers, len(ran), self.batch_log)
        return ran[0] if ran else None

    def save_batch_progress(self, name, default=True, *flags):
        """Finish one chunk of the book under this cast default and these flags; -> (planned chunks, checkpoint)."""
        self.output = self.root / name / "book.json"
        self.output.parent.mkdir()
        self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
        with patch('cast_list_settings.DEFAULT_INCREMENTAL', default):
            _, planned, saved = self.run_cli(1, *flags)
        self.assertEqual(1, saved["chunks_done"])
        return planned, saved

    def test_a_batch_admitted_without_a_cast_choice_stops_when_setup_saves_one(self):
        # The saved choice differs from the mode of the saved progress, so a
        # worker that followed it would start over and replace that progress.
        self.set_chunk_size(2600)
        for index, (moment, workers, refusal) in enumerate((
                ("admitted", 0, "Batch cast settings changed after preflight"),
                ("workers sized", 0, "Batch generation settings changed after pool sizing"),
                ("worker started", 1, "Batch generation settings changed after sizing"))):
            for default in (False, True):
                with self.subTest(moment=moment, default=default):
                    self.set_generation(cast_list_incremental=None)
                    _, saved = self.save_batch_progress(f"{index}_{default}", default)
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        ran = self.run_batch(late=(moment, {"cast_list_incremental": not default}), workers=workers,
                                             stops=(SystemExit, _CancelRun))
                    self.assertIn(refusal, errors.getvalue() if workers else self.batch_log)
                    self.assertEqual([], ran[1] if ran else [])
                    self.assertEqual(saved, worker.load_generation_delta_checkpoint(self.checkpoint_path))

    def test_a_batch_keeps_a_saved_cast_choice_that_setup_changes_or_removes(self):
        self.set_chunk_size(2600)
        for choice, late in ((True, False), (False, True), (True, None), (False, None)):
            with self.subTest(choice=choice, late=late):
                self.set_generation(cast_list_incremental=choice)
                planned, saved = self.save_batch_progress(f"{choice}_{late}")
                command, sent, resumed = self.run_batch(late=("admitted", {"cast_list_incremental": late}))
                self.assertIn("--cast-aliases" if choice else "--no-cast-aliases", command)
                self.assertEqual(planned - 1, len(sent))
                self.assertEqual((saved["fingerprint"], planned), (resumed["fingerprint"], resumed["chunks_done"]))

    def get_checkpoint_files(self):
        """-> the bytes of each checkpoint file. A restart leaves the base file alone and adds part files."""
        return {path: path.read_bytes() for path in self.output.parent.rglob("*")
                if path.is_file() and str(path).startswith(self.checkpoint_path)}

    def assert_batch_resumes(self, planned, saved, **kwargs):
        _, sent, resumed = self.run_batch(**kwargs)
        self.assertEqual(planned - 1, len(sent))
        self.assertEqual((saved["fingerprint"], planned), (resumed["fingerprint"], resumed["chunks_done"]))

    def test_a_batch_stops_when_setup_saves_another_setting_before_its_workers_are_sized(self):
        # #4666: a worker that followed the new setting would start the book
        # over and replace the saved progress.
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        for index, (late, before) in enumerate((
                ({"temperature": 0.5}, {"temperature": 0.3}),
                ({"three_pass_chunk_size": 2000}, {"three_pass_chunk_size": 2600}),
                ({"temperature": 0.5, "cast_list_incremental": False}, {"temperature": 0.3, "cast_list_incremental": True}),
                ({"section": "llm", "model_name": "synthetic-other"}, {"section": "llm", "model_name": "synthetic-local"}))):
            with self.subTest(late=late):
                planned, saved = self.save_batch_progress(str(index))
                files = self.get_checkpoint_files()
                self.assertIn(Path(self.checkpoint_path), files)
                self.assertIsNone(self.run_batch(late=("admitted", late), workers=0))
                self.assertIn("Batch generation settings changed after preflight. Run preflight again.", self.batch_log)
                self.assertEqual(["failed"], self.batch_rows)
                # It stops before it can load another model in LM Studio.
                self.assertNotIn("Batch LM Studio preflight", self.batch_log)
                self.assertEqual(files, self.get_checkpoint_files())
                # docs/features/incremental-cast.md: the old value resumes the book.
                self.set_generation(**before)
                self.assert_batch_resumes(planned, saved)

    def test_a_batch_keeps_going_when_a_late_save_does_not_reach_its_books(self):
        # The batch has its own copy of the cast build settings, and only
        # Review reads its batch size.
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        for name, value in (("cast_list_source_chars", 20000), ("cast_list_max_tokens", 4000), ("review_batch_size", 35)):
            with self.subTest(name=name):
                planned, saved = self.save_batch_progress(name)
                self.assert_batch_resumes(planned, saved, late=("admitted", {name: value}))

    def test_a_late_save_counts_unless_the_batch_has_a_copy_or_never_reads_the_setting(self):
        # A setting added later counts too, until its author names it.
        copied = {f"cast_list_{name}" for name in script.resolve_cast_build_settings(config={})}
        unread = {name for name in GenerationConfig.model_fields if name.startswith(("review_", "persona_"))}
        self.assertTrue(copied and unread)
        digest = ruijerd_script_batch.get_batch_admission_digest
        self.assertEqual(copied | unread, {name for name in GenerationConfig.model_fields
                                           if digest({"generation": {name: "changed"}}) == digest({})})
        unread_prompts = {"system_prompt", "user_prompt", "voice_design_system_prompt",
                          "voice_design_preset", "voice_design_prompt_presets"}
        unread_prompts.update(name for name in PromptConfig.model_fields if name.startswith(("review_", "persona_")))
        self.assertEqual(unread_prompts,
                         {name for name in PromptConfig.model_fields if digest({"prompts": {name: "changed"}}) == digest({})})
        saved = {"llm": {"model_name": "synthetic"}}
        for late in ({"llm": {**saved["llm"], "structured_output": "off"}}, {"llm_mode": "remote"},
                     {"llm_remote_ssh": "changed"}, {"prompt_presets": ["changed"]}):
            with self.subTest(late=late):
                self.assertNotEqual(digest(saved), digest({**saved, **late}))

    def save_setup(self, *, displayed_prompts=None):
        """Save Setup without an edit. The save writes every field, so it adds the ones the config lacks."""
        path = self.root / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config = {"tts": TTSConfig().model_dump(), **config, "llm": {"api_key": "local", **config["llm"]}}
        submitted = {"llm_local": config["llm"], **config}
        if displayed_prompts is not None:
            submitted["prompts"] = {**(config.get("prompts") or {}), **displayed_prompts}
        saved = get_config_to_save(AppConfig(**submitted), config).model_dump()
        atomic_json_write(saved, path)
        return saved

    def test_a_setup_save_that_restores_prompt_display_text_keeps_its_batch(self):
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        path = self.root / "config.json"
        config = self.save_setup()
        config["prompts"] = {"attribution_preset": "michel2_full"}
        atomic_json_write(config, path)
        # The form shows the active preset and posts its text on an unedited save.
        texts = builtin_texts("michel2_full")
        displayed = {"system_prompt": texts["system"], "user_prompt": texts["user"]}
        planned, saved = self.save_batch_progress("prompt-display")
        self.assert_batch_resumes(planned, saved, late=("admitted", lambda: self.save_setup(displayed_prompts=displayed)))
        current_prompts = load_app_config(str(path))["prompts"]
        self.assertEqual(displayed, {key: current_prompts[key] for key in displayed})

    def test_the_worker_does_not_use_the_prompt_text_that_setup_shows(self):
        # This is why a late save of that text does not count. The name
        # "custom" is not special: the worker reads the preset with that name.
        own = {"name": "custom", "variant": "default", "system_prompt": "Own.", "user_prompt": "Own {roster} {batch}."}
        shown = {"system_prompt": "Shown.", "user_prompt": "Shown {roster} {batch}."}

        def get_settings(preset, presets, **prompts):
            return script.get_script_sizing_settings(
                {"prompt_presets": presets, "prompts": {"attribution_preset": preset, **prompts}})
        for preset, presets in (*((variant, []) for variant in USER_VARIANTS), ("custom", []), ("custom", [own])):
            with self.subTest(preset=preset, presets=presets):
                self.assertEqual(get_settings(preset, presets), get_settings(preset, presets, **shown))
        self.assertEqual("Own.", get_settings("custom", [own], **shown)["attribute_prompt_texts"]["system"])

    def test_a_setup_save_that_fills_in_an_older_config_keeps_its_batch(self):
        # An app update adds settings. Until the next save the config lacks
        # them, and its books already run with their defaults.
        self.set_chunk_size(2600)
        self.set_generation(**{
            name: field.get_default(call_default_factory=True) for name, field in GenerationConfig.model_fields.items()
            if name in sylphiette_three_pass_settings._UNSHARED_DEFAULTS})
        self.set_generation("llm", provider_extra_body={})
        config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        for index, prompts in enumerate(({}, {"prompts": {"system_prompt": "Synthetic.", "user_prompt": "Synthetic."}})):
            with self.subTest(**prompts):
                older = {**config, **prompts}
                atomic_json_write(older, self.root / "config.json")
                planned, saved = self.save_batch_progress(str(index))
                self.assert_batch_resumes(planned, saved, late=("admitted", self.save_setup))
                newer = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
                for section, model in (("generation", GenerationConfig), ("llm", LLMConfig),
                                       *((name, PromptConfig) for name in prompts)):
                    self.assertLess(set(older[section]), set(model.model_fields))
                    self.assertEqual(set(model.model_fields), set(newer[section]))

    def test_a_setup_save_stops_the_batch_when_it_fills_in_a_setting_its_books_do_not_use_yet(self):
        # Without these settings the worker does not use the Setup default, so
        # it would start the book over and replace the saved progress.
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        full = self.save_setup()
        # The cast choice has its own check and refusal message.
        for name in sorted(sylphiette_three_pass_settings._UNSHARED_DEFAULTS - {"cast_list_incremental"}):
            with self.subTest(name=name):
                atomic_json_write({**full, **{section: {key: value for key, value in full[section].items() if key != name}
                                              for section in ("generation", "llm", "llm_local")}}, self.root / "config.json")
                self.save_batch_progress(name)
                files = self.get_checkpoint_files()
                self.assertIsNone(self.run_batch(late=("admitted", self.save_setup), workers=0))
                self.assertIn("Batch generation settings changed after preflight. Run preflight again.", self.batch_log)
                self.assertEqual(files, self.get_checkpoint_files())

    def test_filling_in_a_default_counts_only_when_it_changes_what_the_worker_uses(self):
        # Every Setup field, so that a new one cannot stop a batch for nothing
        # or start its books over unnoticed.
        def load(config):
            atomic_json_write(config, self.root / "config.json")
            return load_app_config(str(self.root / "config.json"))

        def get_worker_settings(config):
            llm = get_active_llm_config(config)
            self.assertEqual(("primary", "secondary"), (llm["model_name"], get_failover_llm_config(config)["model_name"]))
            # The failover profile is left out: a book resumes whatever it holds.
            return (script.get_script_sizing_settings(config), vars(worker.get_three_pass_run_params(config, {})),
                    worker.get_context_rescue_settings(config["generation"]), get_cast_prompt_settings(config),
                    three_pass_run_spec.get_provider_request_digest(llm, {}))
        digest = ruijerd_script_batch.get_batch_admission_digest
        # The checks after worker sizing and at the start of a worker use this one (#4677).
        later = worker.get_batch_config_digest
        older = {"generation": {}, "prompts": {}, "llm_failover": True,
                 "llm_local": {"base_url": "http://localhost:1234/v1", "model_name": "primary"},
                 "llm_remote": {"base_url": "http://localhost:4321/v1", "model_name": "secondary"}}
        absent = load(older)
        for section, model in (("generation", GenerationConfig), ("prompts", PromptConfig),
                               ("llm_local", LLMConfig), ("llm_remote", LLMConfig)):
            for name, field in model.model_fields.items():
                if field.is_required() or name in ruijerd_script_batch._ADMITTED_CAST_FIELDS:
                    continue
                with self.subTest(section=section, name=name):
                    filled = load({**older, section: {**older[section], name: field.get_default(call_default_factory=True)}})
                    # Before #4727 admission also compares the raw body. The worker sees one request either way.
                    legacy_body = (section == "llm_local" and name == "provider_extra_body"
                                   and hasattr(ruijerd_script_batch, "_UNSHARED_DEFAULTS"))
                    self.assertEqual(not legacy_body and get_worker_settings(absent) == get_worker_settings(filled),
                                     digest(absent) == digest(filled))
                    self.assertEqual(get_worker_settings(absent) == get_worker_settings(filled), later(absent) == later(filled))
        # A reasoning effort fills the request body, so an empty saved body adds nothing to it.
        older["llm_local"]["reasoning_effort"] = "low"
        absent, filled = load(older), load({**older, "llm_local": {**older["llm_local"], "provider_extra_body": {}}})
        self.assertEqual((get_worker_settings(absent), digest(absent)), (get_worker_settings(filled), digest(filled)))
        self.assertEqual(later(absent), later(filled))

    def test_a_setup_save_that_fills_in_an_older_config_keeps_a_batch_that_is_sized(self):
        # #4677: the batch reads the settings again after it sized its workers and when a worker starts.
        self.set_chunk_size(2600)
        self.set_generation(**{
            name: field.get_default(call_default_factory=True) for name, field in GenerationConfig.model_fields.items()
            if name in sylphiette_three_pass_settings._UNSHARED_DEFAULTS})
        self.set_generation("llm", provider_extra_body={})
        older = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.assertNotIn("three_pass_turn_slip_recheck", older["generation"])
        texts = builtin_texts("michel2_full")
        displayed = {"system_prompt": texts["system"], "user_prompt": texts["user"]}
        for index, moment in enumerate(("workers sized", "worker started")):
            for shown in ({}, displayed):
                with self.subTest(moment=moment, shown=bool(shown)):
                    atomic_json_write(older, self.root / "config.json")
                    planned, saved = self.save_batch_progress(f"{index}_{len(shown)}")
                    self.assert_batch_resumes(planned, saved, late=(
                        moment, lambda shown=shown: self.save_setup(displayed_prompts=shown)))
                    newer = load_app_config(str(self.root / "config.json"))
                    self.assertEqual(set(GenerationConfig.model_fields), set(newer["generation"]))
                    self.assertEqual(shown, {key: newer["prompts"][key] for key in shown})

    def test_a_sized_batch_stops_when_a_save_changes_what_its_books_use(self):
        # A real change to the request body still stops a batch before the worker replaces saved progress.
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        full = self.save_setup()
        cases = (("provider_extra_body", full, {"section": "llm_local", "provider_extra_body": {"seed": 0}}),
                 ("temperature", full, {"temperature": 0.5}),
                 ("three_pass_turn_slip_recheck", full, {"three_pass_turn_slip_recheck": False}))
        for index, (moment, workers, refusal) in enumerate((
                ("workers sized", 0, "Batch generation settings changed after pool sizing. Run preflight again."),
                ("worker started", 1, "Batch generation settings changed after sizing. Run preflight again."))):
            for name, config, late in cases:
                with self.subTest(moment=moment, name=name):
                    atomic_json_write(config, self.root / "config.json")
                    self.save_batch_progress(f"{index}_{name}")
                    files = self.get_checkpoint_files()
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        ran = self.run_batch(late=(moment, late), workers=workers, stops=(SystemExit, _CancelRun))
                    self.assertIn(refusal, errors.getvalue() if workers else self.batch_log)
                    self.assertEqual([], ran[1] if ran else [])
                    self.assertEqual(files, self.get_checkpoint_files())

    def test_a_batch_restart_keeps_progress_when_setup_adds_an_empty_provider_body(self):
        self.set_chunk_size(2600)
        self.set_generation(cast_list_incremental=True)
        full = self.save_setup()
        for section in ("llm", "llm_local"):
            del full[section]["provider_extra_body"]
        atomic_json_write(full, self.root / "config.json")
        planned, saved = self.save_batch_progress("without-body")
        self.assertEqual({}, self.save_setup()["llm"]["provider_extra_body"])
        self.assert_batch_resumes(planned, saved)

    def test_a_batch_keeps_progress_across_url_spelling_and_voice_design_edits(self):
        self.set_chunk_size(2600)
        url = "http://localhost:1234/v1"
        for index, (moment, section, edit) in enumerate((
                ("admitted", "prompts", {"voice_design_system_prompt": "Soft."}),
                ("workers sized", "llm", {"base_url": " HTTP://LOCALHOST:1234/v1 "}),
                ("worker started", "llm", {"base_url": "HTTP://localhost:1234/v1"}),
                ("workers sized", "llm", {"provider_extra_body": {}}),
                ("worker started", "llm", {"provider_extra_body": {}}))):
            with self.subTest(moment=moment, edit=edit):
                path = self.root / "config.json"
                config = json.loads(path.read_text(encoding="utf-8"))
                config["llm"].pop("provider_extra_body", None)
                config["llm"]["base_url"] = url
                atomic_json_write({**config, "prompts": {}}, path)
                planned, saved = self.save_batch_progress(f"save-{index}")
                self.assert_batch_resumes(planned, saved, late=(moment, {"section": section, **edit}))

    def test_a_batch_reopens_pre_normalization_checkpoints(self):
        # Recorded by save_batch_progress on 13822bc1b, before the writer normalized these settings.
        from generation_checkpoint_deltas import GenerationCheckpointDeltas
        self.set_chunk_size(2600)
        for name, digest in (
                ("absent", "c3824d99e20d5285bd8b9479384caf6b61157eb9442d32badbbc35c0a01d687e"),
                ("empty", "8ec652895496df2f7c9bba55431cd3fdd3c5f784cb6c56a8d327480556aa355c"),
                ("HTTP", "ff73eb1826d1462d572f78413b2216ab780d639e8dcba57dac2f1e9de3fd91b3"),
                ("upper_host", "ef9b007e392e4af6fdb694015e7bb57f65b9a2ff67294e4b294c646c1a1ee500"),
                ("padded", "aa14d4652e158003a63d12d40574ff65ce30b9119e51c29de1d301f25c3ea237"),
                ("padded_upper_empty", "3cd82411b964d9e9295a12c5ee7ad768d5d2d91033886a592e752210dd5b6f9f")):
            with self.subTest(name=name):
                planned, saved = self.save_batch_progress(name)
                legacy = dict(saved, fingerprint=dict(saved["fingerprint"], settings_sha256=digest))
                GenerationCheckpointDeltas(self.checkpoint_path, reset=True).save_checkpoint(legacy, compact=True)
                _, sent, resumed = self.run_batch()
                self.assertEqual(planned - 1, len(sent))
                self.assertEqual(saved["segmented"], resumed["segmented"][:len(saved["segmented"])])
                self.assertEqual(saved["fingerprint"], resumed["fingerprint"])

    def test_the_later_batch_checks_count_every_change_of_a_setting_that_a_book_uses(self):
        # A setting added later counts too, until its author names it.
        digest = worker.get_batch_config_digest
        unread = {name for name in GenerationConfig.model_fields if name.startswith(("review_", "persona_"))}
        unread_prompts = {"system_prompt", "user_prompt", "voice_design_system_prompt",
                          "voice_design_preset", "voice_design_prompt_presets"}
        unread_prompts.update(name for name in PromptConfig.model_fields if name.startswith(("review_", "persona_")))
        for section, model, expected in (("generation", GenerationConfig, unread), ("prompts", PromptConfig, unread_prompts)):
            defaults = {name: field.get_default(call_default_factory=True) for name, field in model.model_fields.items()}
            for saved in ({}, defaults):
                with self.subTest(section=section, saved=bool(saved)):
                    self.assertEqual(expected, {name for name in defaults if digest(
                        {section: {**saved, name: "changed"}}) == digest({section: saved})})
        profile = {"base_url": "http://localhost:1234/v1", "model_name": "synthetic"}
        changes = {"base_url": "http://localhost:4321/v1", "model_name": "other", "context_length": 8192,
                   "max_input_tokens": 4096, "max_output_tokens": 2048, "provider_headers": {"X-Route": "b"},
                   "provider_extra_body": {"seed": 7}, "transport": "manual", "reasoning_effort": "low",
                   "request_timeout_seconds": 90.0, "connect_timeout_seconds": 9.0, "request_interval_seconds": 1.0,
                   "api_retry_limit": 3, "on_api_exhaustion": "pause", "structured_output": "off",
                   "retry_initial_delay_seconds": 2.0, "retry_multiplier": 3.0, "retry_max_delay_seconds": 60.0,
                   "retry_jitter": 0.5}
        # The key is a credential, and the GPU switch decides only which tasks may run beside each other.
        self.assertEqual({"api_key", "on_this_gpu"}, set(LLMConfig.model_fields) - set(changes))
        for section in ("llm_local", "llm_remote"):
            saved = {"llm_failover": True, "llm_local": profile, "llm_remote": profile}
            for name, value in changes.items():
                with self.subTest(section=section, name=name):
                    self.assertNotEqual(digest(saved), digest({**saved, section: {**profile, name: value}}))
        filled = {"llm_mode": "local", "llm_remote_ssh": None, "prompt_presets": []}
        self.assertEqual(digest({}), digest(filled))
        for late in ({"llm_mode": "remote"}, {"llm_remote_ssh": "changed"}, {"prompt_presets": ["changed"]}):
            with self.subTest(late=late):
                self.assertNotEqual(digest({}), digest(late))

    def test_a_save_of_the_cast_choice_counts_but_its_default_sizes_do_not(self):
        digest = worker.get_batch_config_digest
        for name, counts in (("cast_list_incremental", True), ("cast_list_source_chars", False), ("cast_list_max_tokens", False)):
            with self.subTest(name=name):
                filled = {"generation": {name: GenerationConfig.model_fields[name].default}}
                self.assertEqual(script.resolve_cast_build_settings(config={}), script.resolve_cast_build_settings(config=filled))
                self.assertEqual(counts, digest({}) != digest(filled))

    def test_the_later_batch_checks_read_the_prompt_variant_of_a_config_without_a_preset_name(self):
        # Such a config is older than the presets. Its variant names the Step 2 prompt of the worker.
        digest = worker.get_batch_config_digest
        start = ruijerd_script_batch.get_batch_admission_digest
        for variant in ("default", "michel2_full"):
            older = {"generation": {"three_pass_attribute_prompt_variant": variant}}
            for name in ("default", "michel2_full"):
                with self.subTest(variant=variant, name=name):
                    named = {**older, "prompts": {"attribution_preset": name}}
                    self.assertEqual(name == variant, digest(older) == digest(named))
                    self.assertEqual(name == variant,
                                     worker.resolve_attribute_prompt(older) == worker.resolve_attribute_prompt(named))
                    self.assertEqual(name == variant, start(older) == start(named))

    def test_a_batch_resumes_only_when_the_new_preset_matches_the_older_prompt_variant(self):
        self.set_chunk_size(2600)
        self.set_generation(three_pass_attribute_prompt_variant="default")
        path = self.root / "config.json"
        older = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("prompts", older)
        planned, saved = self.save_batch_progress("older-variant")
        files = self.get_checkpoint_files()

        def add_preset(name):
            atomic_json_write({**older, "prompts": {"attribution_preset": name}}, path)

        self.assertIsNone(self.run_batch(late=("admitted", lambda: add_preset("michel2_full")), workers=0))
        self.assertIn("Batch generation settings changed after preflight.", self.batch_log)
        self.assertNotIn("Batch LM Studio preflight", self.batch_log)
        self.assertEqual(files, self.get_checkpoint_files())
        atomic_json_write(older, path)
        self.assert_batch_resumes(planned, saved, late=("admitted", lambda: add_preset("default")))

    @_check_admission_defaults
    def test_the_batch_start_and_the_later_checks_leave_out_the_same_defaults(self):
        # Measure which defaults change admission when Setup supplies them for the first time.
        start = ruijerd_script_batch.get_batch_admission_digest
        older = {"llm": {"model_name": "primary", "base_url": "http://localhost:1234/v1"}}
        before = start(older)
        changed = set()
        for section, model in (("generation", GenerationConfig), ("prompts", PromptConfig), ("llm", LLMConfig)):
            for name, field in model.model_fields.items():
                if not field.is_required():
                    filled = {**older.get(section, {}), name: field.get_default(call_default_factory=True)}
                    if start({**older, section: filled}) != before:
                        changed.add(name)
        self.assertEqual(changed | {"cast_list_incremental"},
                         sylphiette_three_pass_settings._UNSHARED_DEFAULTS)

    def test_only_the_cast_option_a_book_started_with_resumes_it(self):
        # docs/features/incremental-cast.md: Setup saved the option as on while
        # the batch started. Before the default changed, a book had it off
        # unless its run turned it on.
        self.set_chunk_size(2600)
        for started_with, restart_with in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(started_with=started_with, restart_with=restart_with):
                self.set_generation(cast_list_incremental=None)
                planned, saved = self.save_batch_progress(
                    f"{started_with}_{restart_with}", False, *(("--cast-aliases",) if started_with else ()))
                self.assertIsNone(self.run_batch(late=("admitted", {"cast_list_incremental": True}), workers=0))
                self.assertEqual(saved, worker.load_generation_delta_checkpoint(self.checkpoint_path))
                self.set_generation(cast_list_incremental=restart_with)
                if restart_with == started_with:
                    self.assert_batch_resumes(planned, saved)
                else:
                    _, sent, restarted = self.run_batch()
                    self.assertEqual(planned, len(sent))
                    self.assertNotEqual(saved["fingerprint"], restarted["fingerprint"])

    def set_generation(self, section="generation", **changes):
        """Save these generation settings, or those of another section; None removes one."""
        config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        settings = {**config[section], **changes}
        config[section] = {key: value for key, value in settings.items() if value is not None}
        atomic_json_write(config, self.root / "config.json")

    def set_chunk_size(self, chunk_size):
        config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        config["generation"]["three_pass_chunk_size"] = chunk_size
        atomic_json_write(config, self.root / "config.json")
        return config

    def size_batch(self, chunk_size, *, with_output=True):
        """-> the batch pre-run sizing of this book at chunk_size, with or without its saved output."""
        settings = script.get_script_sizing_settings(self.set_chunk_size(chunk_size))
        job = {"filename": "book.txt", "input_path": str(self.source),
               **({"output_path": str(self.output)} if with_output else {})}
        with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root)):
            report, _ = script.get_batch_script_sizing(job, self.text, settings, 32768, None, NO_CAST_YET)
        return {key: report[key] for key in ("exceeds_output_ceiling", "largest_predicted_completion",
                                             "suggested_chunk_size", "chunk_count")}

    def test_batch_sizing_counts_every_chunk_of_progress_saved_under_other_settings(self):
        # S1: progress saved at 2,600 (7 of 8 chunks done) does not make a
        # 12,000 job fit. The worker will not resume it and sends every chunk,
        # so the job is refused exactly as with no saved output.
        for before_3433 in (False, True):
            with self.subTest(before_3433=before_3433):
                self.output = self.root / f"out_{before_3433}.json"
                self.checkpoint_path = worker.three_pass_checkpoint_path(str(self.output))
                self.set_chunk_size(2600)
                with _planned_before_3433() if before_3433 else contextlib.nullcontext():
                    _, planned, saved = self.run_cli(cancel_after=7)
                    # Sized as main sized it: one estimate, no saved output.
                    expected = self.size_batch(12000, with_output=False)
                self.assertEqual((8, 7), (planned, saved["chunks_done"]))
                sized = self.size_batch(12000)
                self.assertTrue(sized["exceeds_output_ceiling"])
                self.assertEqual(dict(expected, suggested_chunk_size=None), dict(sized, suggested_chunk_size=None))
                # A retry at the suggested size is a new run, so it is suggested on the new estimate.
                self.assertEqual(self.size_batch(12000, with_output=False)["suggested_chunk_size"],
                                 sized["suggested_chunk_size"])
                # The worker indeed sends every chunk of the new layout.
                sent, planned, _ = self.run_cli(cancel_after=0)
                self.assertEqual(sized["chunk_count"], len(sent))

    def test_batch_sizing_admits_progress_saved_before_3433_on_its_own_estimate(self):
        # The batch counterpart of F2: an unchanged job resumes a layout saved
        # before #3433 and is admitted as main admitted it, although the same
        # job with no saved output is refused on the new estimate.
        self.set_chunk_size(4500)
        with _planned_before_3433():
            self.run_cli(cancel_after=1)
            before = self.size_batch(4500)
        self.assertFalse(before["exceeds_output_ceiling"])
        self.assertTrue(self.size_batch(4500, with_output=False)["exceeds_output_ceiling"])
        self.assertEqual(before, self.size_batch(4500))
        sent, _, resumed = self.run_cli(cancel_after=0)
        self.assertEqual(before["chunk_count"] - 1, len(sent))
        self.assertEqual(before["chunk_count"], resumed["chunks_done"])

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
