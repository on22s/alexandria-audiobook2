"""Regression tests for #3250 (Step 1 cancelled resume) and #3098 (CLI completion boundaries)."""
import contextlib
import hashlib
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

import book_state_transaction as books
import core
import generate_script as gs
import script_selection_binding as binding
import three_pass_generate as worker
from fastapi import HTTPException
from generation_completion import get_generation_completion_error
from pass_quality import split_outer_quote_regions
from routers import script
from utils import atomic_json_write


PARA_A = (
    "Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway in the evening breeze. "
    "She paused beside the wooden gate, adjusted her heavy wool cloak, and listened carefully for footsteps on the gravel lane. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater."
)
PARA_B = (
    "Dana came through the wooden gate carrying a tin lantern, a brass compass, and a folded harbor chart under one arm. "
    "She checked the iron latch twice, brushed the sea mist from her sleeves, and stepped onto the wet cobblestones. "
    "Neither of them spoke until the footsteps on the upper road faded completely into the steady sound of the surf."
)
PARA_C = (
    "At the foot of the stairs Mira pointed toward the low timber shed where the oars, spare coils of rope, and lanterns were kept. "
    "The padlock hung open on its iron hasp, damp with salt spray, though the heavy oak door had been pushed nearly shut. "
    "Inside the narrow room a single candle flickered beside the weathered pine workbench."
)
PARA_D = (
    "Tomas lifted the wooden lid of the chest and examined the wax seal, the brass key, and the folded harbor ledger inside. "
    "He set the lantern on the timber bench, listened for any sound along the stone quay, and closed the shuttered window. "
    "Outside the rain tapped steadily against the slate roof while the evening tide rose along the breakwater."
)
CHUNK1_QUOTED = (
    "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze. "
    "“Where did Tomas leave the brass key?” she asked quietly. "
    "“Beside the cellar door,” Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
    "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."
)
CHUNK1_SINGLE = (
    "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze. "
    "‘Where did Tomas leave the brass key?’ she asked quietly. "
    "‘Beside the cellar door,’ Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
    "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."
)
CHUNK2 = (
    "Dana lit a fresh candle inside the boathouse, spreading the harbor chart across the weathered pine table. "
    "“The tide turns before midnight,” she warned. "
    "Mira traced the channel markers with one finger while rain tapped steadily against the narrow shuttered window. "
    "Tomas checked the coiled ropes beside the timber door, lifted the tin lantern from its hook, and waited for the signal bell."
)
RELOC_SOURCE = (
    "The brass plaque on the stone wall displayed the name of the Rev. Alder in crisp dark letters. "
    + PARA_A + " " + PARA_B + " They paused outside the gate beside the Rev. Alder. "
    + PARA_C + "\n\n" + CHUNK2
)


class _CancelRun(BaseException):
    pass


def _exact_regions(chunk):
    rows = [
        {"type": row["type"], "text": row["text"]}
        for row in split_outer_quote_regions(chunk)
        if row.get("text", "").strip()
    ]
    return rows or [{"type": "NARRATOR", "text": chunk}]


def _drop_comma(chunk):
    rows = _exact_regions(chunk)
    for row in rows:
        if "," in row["text"]:
            row["text"] = row["text"].replace(",", "", 1)
            break
    return rows


def _drop_one_word(chunk):
    rows = _exact_regions(chunk)
    words = rows[-1]["text"].split()
    rows[-1]["text"] = " ".join(words[:-1])
    return rows


def _punct_change(chunk):
    rows = _exact_regions(chunk)
    rows[0]["text"] = rows[0]["text"].replace("breeze.", "breeze...")
    return rows


def _strip_single_quotes(_chunk):
    return [
        {"type": "NARRATOR", "text": "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze."},
        {"type": "SPOKEN", "text": "Where did Tomas leave the brass key?"},
        {"type": "NARRATOR", "text": "she asked quietly."},
        {"type": "SPOKEN", "text": "Beside the cellar door,"},
        {"type": "NARRATOR", "text": "Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
         "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
         "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."},
    ]


def _near_miss_missing_run(chunk):
    words = chunk.split()
    kept = words[:15] + words[20:]
    return [{"type": "NARRATOR", "text": " ".join(kept)}]


def _adaptive_split_drop_comma(chunk):
    if len(chunk) > 700:
        return [{"type": "NARRATOR", "text": "short"}]
    return _drop_comma(chunk)


def _adaptive_split_recomb_near_miss(chunk):
    if len(chunk) > 700:
        return [{"type": "NARRATOR", "text": "short"}]
    if "wooden gate carrying" in chunk:
        words = chunk.split()
        kept = words[:12] + words[17:]
        return [{"type": "NARRATOR", "text": " ".join(kept)}]
    return _exact_regions(chunk)


class _Step1CancelHarness:
    """Drive real admission -> three_pass_generate.main(client_factory=...) -> cancel -> recovery."""

    def __init__(self, source_text, *, config_overrides=None, chunk_size=550):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "book.txt"
        self.source.write_text(source_text, encoding="utf-8")
        self.script_path = self.root / "annotated_script.json"
        atomic_json_write({"input_file_path": str(self.source)}, self.root / "state.json")
        self.config = {
            "llm_mode": "local",
            "llm": {
                "model_name": "synthetic-local",
                "base_url": "http://localhost:1234/v1",
                "context_length": 32768,
                "max_output_tokens": 4096,
                "retry_initial_delay_seconds": 0,
                "retry_multiplier": 1,
                "retry_max_delay_seconds": 0.01,
                "retry_jitter": 0,
            },
            "generation": {
                "three_pass_segmentation": "auto",
                "three_pass_chunk_size": chunk_size,
                "three_pass_attribute_context_chars": 0,
                "three_pass_attribute_prompt_variant": "default",
                "three_pass_delivery_direction": "off",
                "temperature": 0.3,
                **(config_overrides or {}),
            },
        }
        atomic_json_write(self.config, self.root / "config.json")
        self.states = {
            "script": {"running": False, "logs": [], "cancel": False},
            "review": {"running": False, "logs": [], "cancel": False},
        }
        self.scheduled = []

        def reserve(*_args, **_kwargs):
            core._task_claims["script"] = {"id": "a" * 32, "phase": "pending"}
            return "a" * 32

        def register(*args, **_kwargs):
            self.scheduled.append(args)
            claim = core._task_claims.get("script")
            if isinstance(claim, dict):
                claim["phase"] = "done"

        self.patches = [
            patch.object(script, "DATA_DIR", str(self.root)),
            patch.object(script, "SCRIPT_PATH", str(self.script_path)),
            patch.object(script, "CONFIG_PATH", str(self.root / "config.json")),
            patch.object(script, "check_global_gpu_lock"),
            patch.object(script, "get_active_reasoning_effort", return_value=None),
            patch.object(script, "reserve_background_task", side_effect=reserve),
            patch.object(script, "register_claimed_background_task", side_effect=register),
            patch.object(core, "process_state", self.states),
            patch.object(script, "process_state", self.states),
            patch.object(core, "_task_claims", {}),
            patch.object(core, "_gpu_leases", {}),
            patch.object(core, "acquire_gpu_lock", return_value=None),
            patch.object(worker, "get_runtime_data_dir", return_value=str(self.root)),
        ]
        for item in self.patches:
            item.start()

    def close(self):
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def run_and_cancel(self, responder, *, cancel_after_chunks=1):
        script.start_script_generation(script.BackgroundTasks(), str(self.source), None)
        command = self.scheduled[-1][4]
        receipt_path = command[command.index("--run-spec-receipt") + 1]
        receipt = script.run_spec_receipt.load_receipt_file(receipt_path)
        cp_path = worker.three_pass_checkpoint_path(str(self.script_path))

        def create(**kwargs):
            messages = kwargs.get("messages", [])
            text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            chunk = match.group(1).strip() if match else text
            if Path(cp_path).exists():
                saved = worker.load_generation_delta_checkpoint(cp_path)
                if saved and saved.get("chunks_done", 0) >= cancel_after_chunks:
                    raise _CancelRun("cancelled during next chunk")
            payload = responder(chunk)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                usage=None,
            )

        def factory(*_args, **_kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        cancelled = False
        with patch.object(sys, "argv", [command[0]] + list(command[3:])), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                worker.main(client_factory=factory)
            except _CancelRun:
                cancelled = True

        # Revoke active run ownership just as cancel_script_generation does.
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        run_id = state.pop("script_generation_run_id", None)
        if run_id:
            state["script_generation_cancel_requested_run_id"] = run_id
        atomic_json_write(state, self.root / "state.json")
        checkpoint = worker.load_generation_delta_checkpoint(cp_path)
        return receipt, checkpoint, cancelled


class Step1CancelledRecoveryTests(unittest.TestCase):
    """#3250: worker acceptance and recovery prefix checks share one decision."""

    def test_cancelled_step1_with_auto_classifier_off_resumes_for_each_worker_accepted_variation(self):
        cases = (
            ("drop_comma", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _drop_comma, "clean"),
            ("drop_one_word", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _drop_one_word, "clean"),
            ("punct_change", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _punct_change, "clean"),
            ("strip_single_quotes", CHUNK1_SINGLE + "\n\n" + CHUNK2, 550, _strip_single_quotes, "clean"),
            ("near_miss_missing_run", PARA_A + "\n\n" + PARA_B + "\n\n" + CHUNK2, 750,
             _near_miss_missing_run, "near_miss"),
        )
        for label, source_text, chunk_size, responder, expected_res in cases:
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    source_text,
                    config_overrides={"three_pass_quoted_must_be_spoken": False},
                    chunk_size=chunk_size,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
                self.assertEqual(2, receipt["chunk_count"])
                self.assertFalse(script.get_spec_auto_quote_policy(receipt["spec"]))
                self.assertTrue(cancelled)
                self.assertEqual(1, checkpoint["chunks_done"])
                self.assertEqual([expected_res], checkpoint["resolutions"])
                self.assertEqual([len(checkpoint["segmented"])], checkpoint.get("segment_chunk_counts"))
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_cancelled_step1_source_cut_relocation_and_classifier_on_controls(self):
        cases = (
            ("reloc_classifier_off", RELOC_SOURCE, {"three_pass_quoted_must_be_spoken": False}, 700, 1),
            ("classifier_on_plain_chunk", PARA_A + "\n\n" + PARA_B + "\n\n" + CHUNK2, {}, 750, 1),
        )
        for label, source_text, overrides, chunk_size, cancel_after in cases:
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    source_text, config_overrides=overrides, chunk_size=chunk_size,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(
                    _drop_comma, cancel_after_chunks=cancel_after,
                )
                self.assertGreaterEqual(receipt["chunk_count"], 2)
                self.assertTrue(cancelled)
                self.assertGreaterEqual(checkpoint["chunks_done"], 1)
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_cancelled_step1_after_adaptive_split_and_recombination_near_miss(self):
        split_book = (PARA_A + " " + PARA_B) + "\n\n" + (PARA_C + " " + PARA_D) + "\n\n" + CHUNK2
        for label, responder, expected_res in (
            ("adaptive_split", _adaptive_split_drop_comma, "adaptive_split"),
            ("recombination_near_miss", _adaptive_split_recomb_near_miss, "recombination_near_miss"),
        ):
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    split_book,
                    config_overrides={"three_pass_quoted_must_be_spoken": False},
                    chunk_size=1500,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
                self.assertEqual(2, receipt["chunk_count"])
                self.assertTrue(cancelled)
                self.assertEqual(1, checkpoint["chunks_done"])
                self.assertEqual([expected_res], checkpoint["resolutions"])
                self.assertEqual([len(checkpoint["segmented"])], checkpoint.get("segment_chunk_counts"))
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_prefixed_multichunk_checkpoint_without_segment_chunk_counts_still_resumes(self):
        three_chunk_book = CHUNK1_QUOTED + "\n\n" + PARA_A + " " + PARA_B + "\n\n" + CHUNK2
        harness = _Step1CancelHarness(
            three_chunk_book,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertGreaterEqual(receipt["chunk_count"], 3)
        self.assertTrue(cancelled)
        self.assertEqual(2, checkpoint["chunks_done"])
        # Simulate a checkpoint saved before segment_chunk_counts existed.
        cp_path = worker.three_pass_checkpoint_path(str(harness.script_path))
        legacy_checkpoint = dict(checkpoint)
        legacy_checkpoint.pop("segment_chunk_counts", None)
        atomic_json_write(legacy_checkpoint, cp_path, allow_nonatomic_fallback=False)
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])

    def test_tampered_checkpoint_is_still_refused_with_clear_non_malformed_wording(self):
        harness = _Step1CancelHarness(
            CHUNK1_QUOTED + "\n\n" + CHUNK2,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        cp_path = worker.three_pass_checkpoint_path(str(harness.script_path))

        def mutate_and_assert_refused(mutator):
            mutated = json.loads(json.dumps(checkpoint))
            mutator(mutated)
            atomic_json_write(mutated, cp_path, allow_nonatomic_fallback=False)
            refusals = []
            real_record = script.record_recovery_refusal

            def spy(kind, field, expected=script._NOT_COMPARED, found=script._NOT_COMPARED):
                refusals.append((kind, field))
                return real_record(kind, field, expected, found)

            with patch.object(script, "record_recovery_refusal", side_effect=spy):
                with self.assertRaises(HTTPException) as caught:
                    script.ensure_script_recovery_response()
            self.assertEqual(409, caught.exception.status_code)
            self.assertNotIn("malformed", caught.exception.detail.lower())
            self.assertNotIn("failed batch", caught.exception.detail.lower())
            self.assertIn("could not be verified for resume", caught.exception.detail.lower())
            self.assertEqual([("evidence", "checkpoint.segmented")], refusals)

        with self.subTest(tamper="replaced_text"):
            mutate_and_assert_refused(
                lambda cp: cp.update(
                    segmented=[{"type": "NARRATOR", "text": "Unrelated fabricated prose."}],
                    segment_chunk_counts=[1],
                )
            )
        with self.subTest(tamper="truncated_rows"):
            mutate_and_assert_refused(
                lambda cp: cp.update(segmented=cp["segmented"][:1], segment_chunk_counts=[1])
            )
        with self.subTest(tamper="deterministic_resolution_with_altered_text"):
            mutate_and_assert_refused(
                lambda cp: cp.update(resolutions=["quote_presegmented"])
            )
        with self.subTest(tamper="tampered_chunk_counts"):
            mutated = json.loads(json.dumps(checkpoint))
            mutated["segment_chunk_counts"] = [len(mutated["segmented"]) + 1]
            atomic_json_write(mutated, cp_path, allow_nonatomic_fallback=False)
            with self.assertRaises(HTTPException) as caught:
                script.ensure_script_recovery_response()
            self.assertEqual(409, caught.exception.status_code)
            exact_rows = _exact_regions(CHUNK1_QUOTED)
            self.assertFalse(worker.is_completed_prefix_matching(
                exact_rows, [CHUNK1_QUOTED, CHUNK2], 1,
                segment_controls={"segmentation": "auto", "quoted_must_be_spoken": False,
                                  "unquoted_must_be_narrator": True},
                resolutions=["clean"],
                segment_chunk_counts=[len(exact_rows) + 1],
            ))
        with self.subTest(tamper="mixed_deterministic_chunk_altered_beside_model_chunk"):
            chunk0_altered = _drop_comma(CHUNK1_QUOTED)
            chunk1_model = _drop_comma(CHUNK2)
            self.assertFalse(worker.is_completed_prefix_matching(
                chunk0_altered + chunk1_model, [CHUNK1_QUOTED, CHUNK2], 2,
                segment_controls={"segmentation": "auto", "quoted_must_be_spoken": False,
                                  "unquoted_must_be_narrator": True},
                resolutions=["quote_presegmented", "clean"],
                segment_chunk_counts=[len(chunk0_altered), len(chunk1_model)],
            ))


class CliCompletionBoundaryTests(unittest.TestCase):
    """#3098: interrupting CLI runs between writes never reports completion for the wrong script."""

    OLD_SCRIPT = [{"speaker": "NARRATOR", "text": "Old active script line.", "instruct": "Calm."}]
    NEW_SCRIPT = [{"speaker": "NARRATOR", "text": "New generated script line.", "instruct": "Calm."}]
    CONFIG = {
        "llm_mode": "local",
        "llm_local": {"model_name": "synthetic-local", "base_url": "http://localhost:1234/v1"},
        "generation": {"max_tokens": 4096},
    }

    def _seed_active_book(self, root):
        source = root / "book.txt"
        source.write_text("New generated script line.", encoding="utf-8")
        active = root / "annotated_script.json"
        old_bytes = json.dumps(self.OLD_SCRIPT, ensure_ascii=False, indent=2).encode("utf-8")
        active.write_bytes(old_bytes)
        (root / "chunks.json").write_text('[{"id": 0, "text": "Old active script line."}]', encoding="utf-8")
        atomic_json_write({"active_book_id": "synthetic", "book_generation": "gen-1",
                           "input_file_path": str(source)}, root / "state.json")
        return source, active, old_bytes

    def _run_three_pass_interrupt_case(self, label, batch_backup, fail_at):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, active, old_bytes = self._seed_active_book(root)
            new_bytes = json.dumps(self.NEW_SCRIPT, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            manifest_path = Path(worker.three_pass_manifest_path(str(active)))

            def fake_run_three_pass(client, model, text, params, chunk_size, **kwargs):
                status = "publishing" if kwargs.get("defer_final_publication") else "complete"
                manifest = {
                    "status": status,
                    "run_id": kwargs["run_id"],
                    "passes": {},
                    "diagnostic_failures": [],
                    "completion": {
                        "status": status,
                        "run_id": kwargs["run_id"],
                        "script_sha256": hashlib.sha256(new_bytes).hexdigest(),
                        "entries": len(self.NEW_SCRIPT),
                    },
                }
                atomic_json_write(manifest, str(manifest_path), allow_nonatomic_fallback=False)
                return list(self.NEW_SCRIPT)

            argv = ["three_pass_generate", str(source), "--output", str(active)]
            if batch_backup:
                snapshot = root / "captured.txt"
                snapshot.write_bytes(source.read_bytes())
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                argv += ["--batch-source-snapshot", str(snapshot), digest, "--batch-backup-output"]

            real_publish = binding.publish_active_cli_generation
            real_backup = worker.backup_file_with_timestamp
            real_apply = books.apply_book_state_locked

            def patched_backup(path):
                if fail_at == "backup":
                    raise RuntimeError("interrupted before backup")
                return real_backup(path)

            def patched_publish(*args, **kwargs):
                if fail_at == "publish":
                    raise RuntimeError("interrupted before publish")
                if fail_at == "before_replace":
                    kwargs = dict(kwargs, before_replace=lambda: (_ for _ in ()).throw(
                        RuntimeError("interrupted before journal commit")))
                return real_publish(*args, **kwargs)

            def patched_apply(*args, **kwargs):
                real_apply(*args, **kwargs)
                if fail_at == "post_commit":
                    raise RuntimeError("interrupted after journal commit")

            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(worker, "load_app_config", return_value=self.CONFIG), \
                    patch.object(worker, "ensure_ideal_settings",
                                 return_value=(None, {"context_length": 32768}, "fixture")), \
                    patch.object(worker, "make_run_client", return_value=object()), \
                    patch.object(worker, "run_three_pass", side_effect=fake_run_three_pass), \
                    patch.object(worker, "backup_file_with_timestamp", side_effect=patched_backup), \
                    patch.object(binding, "publish_active_cli_generation", side_effect=patched_publish), \
                    patch.object(books, "apply_book_state_locked", side_effect=patched_apply), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    worker.main()

            with books.ensure_book_state(str(root)):
                active_now = active.read_bytes()
                manifest_now = json.loads(manifest_path.read_text(encoding="utf-8"))

            if fail_at == "post_commit":
                self.assertEqual(new_bytes, active_now)
                self.assertEqual("complete", manifest_now["status"])
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 manifest_now["publication"]["script_sha256"])
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 manifest_now["completion"]["script_sha256"])
            else:
                self.assertEqual(old_bytes, active_now)
                self.assertNotEqual(
                    "complete", manifest_now["status"],
                    f"manifest must not report complete while old script is still active ({label})",
                )
                self.assertEqual("publishing", manifest_now["status"])

    def test_three_pass_cli_interrupted_between_each_write_never_reports_wrong_completion(self):
        for label, batch_backup, fail_at in (
            ("no_backup_before_publish", False, "publish"),
            ("backup_before_backup", True, "backup"),
            ("backup_after_backup_before_publish", True, "publish"),
            ("before_journal_commit", False, "before_replace"),
            ("after_journal_commit_replay", True, "post_commit"),
        ):
            with self.subTest(case=label):
                self._run_three_pass_interrupt_case(label, batch_backup, fail_at)

    def _run_single_pass_interrupt_case(self, fail_at):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, active, old_bytes = self._seed_active_book(root)
            new_bytes = json.dumps(self.NEW_SCRIPT, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            quality_path = Path(gs.get_generation_quality_path(str(active)))
            checkpoint_path = Path(gs.get_generation_checkpoint_path(str(active)))

            real_publish = binding.publish_active_cli_generation
            real_save_quality = gs.save_generation_quality_manifest
            real_clear_cp = gs.clear_generation_checkpoint
            real_apply = books.apply_book_state_locked

            def patched_save_quality(output_path, manifest):
                if fail_at == "complete_manifest_write" and manifest.get("status") == "complete":
                    raise RuntimeError("interrupted before unjournaled complete quality manifest write")
                return real_save_quality(output_path, manifest)

            def patched_publish(*args, **kwargs):
                if fail_at == "publish":
                    raise RuntimeError("interrupted before active publish")
                if fail_at == "before_replace":
                    kwargs = dict(kwargs, before_replace=lambda: (_ for _ in ()).throw(
                        RuntimeError("interrupted before journal commit")))
                return real_publish(*args, **kwargs)

            def patched_clear_cp(output_path):
                if fail_at == "clear_checkpoint":
                    raise RuntimeError("interrupted before clear_generation_checkpoint")
                return real_clear_cp(output_path)

            def patched_apply(*args, **kwargs):
                real_apply(*args, **kwargs)
                if fail_at == "post_commit":
                    raise RuntimeError("interrupted after journal commit")

            argv = ["generate_script.py", str(source), "--output", str(active)]
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(gs, "load_app_config", return_value=self.CONFIG), \
                    patch.object(gs, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": 32768, "parallel": 1}, "fixture")), \
                    patch("llm_provider.make_llm_client", return_value=SimpleNamespace()), \
                    patch.object(gs, "process_chunk_adaptively", return_value=(list(self.NEW_SCRIPT), False)), \
                    patch.object(gs, "validate_chunk_quality", return_value={"passed": True}), \
                    patch.object(gs, "build_final_generation_repair",
                                 return_value={"entries": list(self.NEW_SCRIPT), "unresolved": [], "changes": []}), \
                    patch.object(gs, "apply_dialogue_map",
                                 return_value={"entries": list(self.NEW_SCRIPT), "convention": None}), \
                    patch.object(gs, "passes_final_generation_gate", return_value=True), \
                    patch.object(gs, "save_generation_quality_manifest", side_effect=patched_save_quality), \
                    patch.object(binding, "publish_active_cli_generation", side_effect=patched_publish), \
                    patch.object(gs, "clear_generation_checkpoint", side_effect=patched_clear_cp), \
                    patch.object(books, "apply_book_state_locked", side_effect=patched_apply), \
                    contextlib.redirect_stdout(io.StringIO()):
                if fail_at == "complete_manifest_write":
                    gs.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        gs.main()

            with books.ensure_book_state(str(root)):
                active_now = active.read_bytes()
                quality_now = json.loads(quality_path.read_text(encoding="utf-8"))
                completion_error = get_generation_completion_error(str(active), str(source))
                checkpoint_exists = checkpoint_path.exists()
                shard_dirs = list(root.glob(checkpoint_path.name + ".parts-*"))

            if fail_at in ("clear_checkpoint", "complete_manifest_write", "post_commit"):
                self.assertEqual(new_bytes, active_now)
                self.assertEqual("complete", quality_now["status"])
                self.assertIsNone(completion_error)
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 quality_now["completion_artifact"]["output_sha256"])
                self.assertFalse(checkpoint_exists, "checkpoint header must be retired with publication")
                self.assertEqual([], shard_dirs, "checkpoint shard dirs must be retired with publication")
            else:
                self.assertEqual(old_bytes, active_now)
                self.assertEqual("verified", quality_now["status"])
                self.assertIsNotNone(completion_error)
                self.assertTrue(checkpoint_exists, "interrupted run before publish must preserve checkpoint")

    def test_single_pass_cli_interrupted_between_each_write_never_reports_wrong_completion(self):
        for label, fail_at in (
            ("after_verified_manifest_before_publish", "publish"),
            ("before_journal_commit", "before_replace"),
            ("after_publish_before_checkpoint_cleanup", "clear_checkpoint"),
            ("separate_complete_quality_write_blocked", "complete_manifest_write"),
            ("after_journal_commit_replay", "post_commit"),
        ):
            with self.subTest(case=label):
                self._run_single_pass_interrupt_case(fail_at)


if __name__ == "__main__":
    unittest.main()
