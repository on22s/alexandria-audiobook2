"""Unit and HTTP tests for corrupt-file resilience in app/routers/lora.py (#4079)."""

from contextlib import ExitStack
import copy
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import zlib

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core
from adapter_checkpoint_transaction import save_lora_preview_signature
from lora_evidence import (
    EVALUATION_EVIDENCE_VERSION,
    get_adapter_generation_sha256,
    get_evaluation_spec_sha256,
    get_file_sha256,
    get_lora_preview_generation,
    get_tts_model_settings,
)
from routers import lora
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
from tests.test_support import get_deep_json_array, use_private_cpu_fixture_lock, write_test_serving_adapter

BAD_UTF8 = b"\xff\xfe\x80\x81"
DEEP_OBJ = '{"a":' * 1500 + "1" + "}" * 1500
DEEP_LIST = "[" * 1500 + "1" + "]" * 1500


def _build_lora_app() -> FastAPI:
    api = FastAPI()
    api.include_router(lora.router)
    return api


def _try_symlink(test_case: unittest.TestCase, target: Path, link: Path) -> bool:
    try:
        os.symlink(target, link)
    except OSError:
        test_case.assertEqual("win32", sys.platform)
        return False
    return True


def _write_valid_evaluation(checkpoint_dir: Path, variant: int, *, recommendation=None) -> None:
    write_test_serving_adapter(checkpoint_dir, variant)
    probe_path = checkpoint_dir / "probe_0.wav"
    probe_path.write_bytes(f"synthetic-probe-{variant}".encode("ascii"))
    doc = {
        "version": EVALUATION_EVIDENCE_VERSION,
        "synthesis_settings": get_tts_model_settings({}),
        "thresholds": {},
        "probes": [{
            "id": "probe_0",
            "audio_file": "probe_0.wav",
            "audio_sha256": get_file_sha256(str(probe_path)),
            "text": "The quick brown fox jumps over the lazy dog.",
            "seed": 1,
            "metrics": {},
            "warnings": [],
        }],
        "evidence": {
            "adapter_generation_sha256": get_adapter_generation_sha256(str(checkpoint_dir)),
            "checkpoint_sha256": get_file_sha256(str(checkpoint_dir / "adapter_model.safetensors")),
            "reference_audio_sha256": get_file_sha256(str(checkpoint_dir / "ref_sample.wav")),
            "evaluation_spec_sha256": get_evaluation_spec_sha256(
                (("probe_0", "The quick brown fox jumps over the lazy dog."),), 1, {}
            ),
        },
        "candidate_recommendation": (
            {"reason": "candidate ranked higher", "ranking": []}
            if recommendation is None
            else recommendation
        ),
    }
    (checkpoint_dir / "evaluation.json").write_text(json.dumps(doc), encoding="utf-8")


class LoraDatasetsCorruptFilesTests(unittest.TestCase):
    def test_datasets_list_handles_invalid_utf8_partial_utf8_directory_and_deep_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "lora_datasets"
            root.mkdir()

            valid_dir = root / "ds_valid"
            valid_dir.mkdir()
            (valid_dir / "metadata.jsonl").write_text(
                json.dumps({"audio_filepath": "a.wav", "text": "The river runs under the old stone bridge.", "language": "english"}) + "\n"
                + json.dumps({"audio_filepath": "b.wav", "text": "She opened the window before dawn.", "language": "english"}) + "\n",
                encoding="utf-8",
            )

            bad_utf8_dir = root / "ds_bad_utf8"
            bad_utf8_dir.mkdir()
            (bad_utf8_dir / "metadata.jsonl").write_bytes(BAD_UTF8)

            partial_utf8_dir = root / "ds_partial_utf8"
            partial_utf8_dir.mkdir()
            (partial_utf8_dir / "metadata.jsonl").write_bytes(
                b'{"audio_filepath": "a.wav", "text": "First valid line."}\n'
                + (b'{"audio_filepath": "b.wav", "text": "' + b"A" * 32768 + b'"}\n')
                + BAD_UTF8
            )

            dir_meta_dir = root / "ds_dir_meta"
            dir_meta_dir.mkdir()
            (dir_meta_dir / "metadata.jsonl").mkdir()

            deep_dir = root / "ds_deep_json"
            deep_dir.mkdir()
            (deep_dir / "metadata.jsonl").write_text(DEEP_OBJ + "\n", encoding="utf-8")

            unhash_merge_dir = root / "ds_unhash_merge"
            unhash_merge_dir.mkdir()
            (unhash_merge_dir / "metadata.jsonl").write_text(
                json.dumps({"audio_filepath": {"k": 1}, "text": "Hello world."}) + "\n",
                encoding="utf-8",
            )
            (unhash_merge_dir / "merge_manifest.json").write_text(
                json.dumps({
                    "sources": [{"path": "narr/a.zip"}],
                    "provenance": [{"output_audio": ["x"], "source_zip": "narr/a.zip"}],
                }),
                encoding="utf-8",
            )

            expected_ids = {"ds_valid", "ds_bad_utf8", "ds_partial_utf8", "ds_dir_meta", "ds_deep_json", "ds_unhash_merge"}
            outside_file = Path(tmp) / "outside_meta.jsonl"
            outside_file.write_text('{"audio_filepath":"x.wav","text":"outside"}\n', encoding="utf-8")
            sym_dir = root / "ds_sym_meta"
            sym_dir.mkdir()
            has_symlink = _try_symlink(self, outside_file, sym_dir / "metadata.jsonl")
            expected_ids.add("ds_sym_meta")
            if hasattr(os, "mkfifo"):
                fifo_dir = root / "ds_fifo_meta"
                fifo_dir.mkdir()
                os.mkfifo(fifo_dir / "metadata.jsonl")
                expected_ids.add("ds_fifo_meta")

            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(root)), \
                 TestClient(_build_lora_app(), raise_server_exceptions=False) as client:
                response = client.get("/api/lora/datasets")

            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn(tmp, response.text)
            by_id = {row["dataset_id"]: row for row in response.json()}
            self.assertEqual(expected_ids, set(by_id))
            self.assertEqual(2, by_id["ds_valid"]["sample_count"])
            self.assertEqual("english", by_id["ds_valid"]["language"])
            self.assertEqual(0, by_id["ds_bad_utf8"]["sample_count"])
            self.assertEqual(0, by_id["ds_partial_utf8"]["sample_count"])
            self.assertEqual(0, by_id["ds_dir_meta"]["sample_count"])
            self.assertEqual(1, by_id["ds_deep_json"]["sample_count"])
            self.assertEqual(1, by_id["ds_unhash_merge"]["sample_count"])
            self.assertIsNone(by_id["ds_unhash_merge"].get("language"))
            self.assertEqual(0, by_id["ds_sym_meta"]["sample_count"])
            if has_symlink:
                self.assertNotIn("language", by_id["ds_sym_meta"])
            if hasattr(os, "mkfifo"):
                self.assertEqual(0, by_id["ds_fifo_meta"]["sample_count"])

    def test_datasets_list_returns_empty_when_datasets_root_is_regular_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            not_a_dir = Path(tmp) / "not_a_dir"
            not_a_dir.write_text("plain file", encoding="utf-8")
            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(not_a_dir)), \
                 TestClient(_build_lora_app(), raise_server_exceptions=False) as client:
                response = client.get("/api/lora/datasets")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], response.json())


class LoraModelsAndSwapJournalCorruptFilesTests(unittest.TestCase):
    def test_checkpoint_swap_journal_handles_corrupt_inputs_and_preserves_valid_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "voice"
            adapter_dir.mkdir()
            journal_path = adapter_dir / pursena_lora_promotion.CHECKPOINT_SWAP_JOURNAL

            self.assertIsNone(lora._get_checkpoint_swap_journal(str(adapter_dir)))

            for label, payload in (
                ("bad_utf8", BAD_UTF8),
                ("deep_json", DEEP_OBJ.encode("utf-8")),
                ("deep_operation", ('{"operation":' + DEEP_OBJ + '}').encode("utf-8")),
                ("valid_op_deep_extra", ('{"operation":"promotion","extra":' + DEEP_OBJ + '}').encode("utf-8")),
                ("non_str_operation", b'{"operation": 123}'),
                ("empty_operation", b'{"operation": ""}'),
                ("missing_operation", b'{"foo": "bar"}'),
                ("bad_json", b"{broken"),
                ("empty_obj", b"{}"),
                ("non_dict_list", b"[1, 2]"),
                ("non_dict_int", b"123"),
            ):
                with self.subTest(label=label):
                    journal_path.write_bytes(payload)
                    self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))

            journal_path.unlink()
            journal_path.mkdir()
            self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))
            journal_path.rmdir()

            outside = Path(tmp) / "outside_journal.json"
            outside.write_text('{"operation": "promotion"}', encoding="utf-8")
            if _try_symlink(self, outside, journal_path):
                self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))
                journal_path.unlink()

            if hasattr(os, "mkfifo"):
                os.mkfifo(journal_path)
                self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))
                journal_path.unlink()

            # Cross-platform non-regular fstat guard closes the descriptor and rejects.
            journal_path.write_text('{"operation": "promotion"}', encoding="utf-8")
            closed_fds = []
            real_close = os.close
            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)
            with patch.object(lora.os, "fstat", return_value=SimpleNamespace(st_mode=stat.S_IFIFO | 0o600)), \
                 patch.object(lora.os, "close", side_effect=track_close):
                self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))
            self.assertEqual(1, len(closed_fds))

            valid_journal = {"operation": "promotion", "recovery_dir": "promotion_backups/b1"}
            journal_path.write_text(json.dumps(valid_journal), encoding="utf-8")
            self.assertEqual(valid_journal, lora._get_checkpoint_swap_journal(str(adapter_dir)))

    def test_models_list_handles_corrupt_adapter_files_and_missing_id_rows(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            models_dir = root / "lora_models"
            reviews_dir = root / "evaluation_reviews"
            models_dir.mkdir()
            reviews_dir.mkdir()
            adapter_dir = models_dir / "ad1"
            adapter_dir.mkdir()
            manifest_path = models_dir / "manifest.json"
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            manifest_path.write_text(
                json.dumps([{"name": "missing_id"}, {"id": "ad1", "name": "Ad 1", "language": "french"}]),
                encoding="utf-8",
            )

            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "CONFIG_PATH", str(config_path)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_serving), "_load_builtin_lora_manifest", return_value=[]))
            stack.enter_context(patch.object(pursena_lora_serving, "_load_voice_library", return_value={"favorites": []}))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            swap_path = adapter_dir / pursena_lora_promotion.CHECKPOINT_SWAP_JOURNAL
            for label, writer in (
                ("bad_utf8_swap", lambda: swap_path.write_bytes(BAD_UTF8)),
                ("deep_json_swap", lambda: swap_path.write_text(DEEP_OBJ, encoding="utf-8")),
                ("dir_swap", lambda: swap_path.mkdir()),
            ):
                with self.subTest(label=label):
                    if swap_path.is_dir():
                        swap_path.rmdir()
                    elif swap_path.exists():
                        swap_path.unlink()
                    writer()
                    resp = client.get("/api/lora/models")
                    self.assertEqual(200, resp.status_code, resp.text)
                    self.assertNotIn(tmp, resp.text)
                    rows = resp.json()
                    self.assertEqual(["ad1"], [row["id"] for row in rows])
                    self.assertEqual(
                        {"status": "recovery_required", "operation": "unknown"},
                        rows[0]["checkpoint_swap"],
                    )
            if swap_path.is_dir():
                swap_path.rmdir()
            elif swap_path.exists():
                swap_path.unlink()

            (adapter_dir / "evaluation.json").write_text(DEEP_OBJ, encoding="utf-8")
            (adapter_dir / "training_meta.json").write_text(DEEP_OBJ, encoding="utf-8")
            (reviews_dir / "ad1.json").write_text(DEEP_OBJ, encoding="utf-8")
            resp = client.get("/api/lora/models")
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertNotIn(tmp, resp.text)
            row = resp.json()[0]
            self.assertEqual("french", row["language"])
            self.assertIsNone(row["checkpoint_swap"])
            self.assertEqual("no_candidates", row["candidate_summary"]["state"])
            self.assertEqual(0, row["review_summary"]["count"])

            # Non-dict / invalid review items in review store do not 500 models listing.
            (reviews_dir / "ad1.json").write_text(
                json.dumps({"version": 1, "reviews": [123, {"created_at": 5, "human": 9}, {"created_at": "2026-01-01", "human": {"choice_role": ["candidate"]}}]}),
                encoding="utf-8",
            )
            resp = client.get("/api/lora/models")
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual(0, resp.json()[0]["review_summary"]["count"])

            # Unhashable skip and duplicate candidate ids do not 500 models listing.
            manifest_path.write_text(
                json.dumps([{"id": "ad1", "evaluation_candidate_skips": [{"id": {"x": 1}}]}]),
                encoding="utf-8",
            )
            (adapter_dir / "evaluation.json").write_text(
                json.dumps({"candidate_recommendation": {"duplicate_candidates": [{"id": ["y"]}]}}),
                encoding="utf-8",
            )
            resp_unhash = client.get("/api/lora/models")
            self.assertEqual(200, resp_unhash.status_code, resp_unhash.text)
            self.assertEqual(0, resp_unhash.json()[0]["candidate_summary"]["duplicate_count"])
            (adapter_dir / "evaluation.json").unlink()

            if hasattr(os, "mkfifo"):
                if (adapter_dir / "training_meta.json").exists():
                    (adapter_dir / "training_meta.json").unlink()
                os.mkfifo(adapter_dir / "evaluation.json")
                os.mkfifo(adapter_dir / "training_meta.json")
                resp_fifo = client.get("/api/lora/models")
                self.assertEqual(200, resp_fifo.status_code, resp_fifo.text)
                (adapter_dir / "evaluation.json").unlink()
                (adapter_dir / "training_meta.json").unlink()

            # Symlinked training_meta.json is ignored by _resolve_adapter_language_safe.
            outside_meta = root / "outside_training_meta.json"
            outside_meta.write_text(json.dumps({"language": "german"}), encoding="utf-8")
            tmeta_path = adapter_dir / "training_meta.json"
            if tmeta_path.exists():
                tmeta_path.unlink()
            if _try_symlink(self, outside_meta, tmeta_path):
                manifest_path.write_text(json.dumps([{"id": "ad1", "language": "french"}]), encoding="utf-8")
                resp_sym_meta = client.get("/api/lora/models")
                self.assertEqual(200, resp_sym_meta.status_code, resp_sym_meta.text)
                self.assertEqual("french", resp_sym_meta.json()[0]["language"])
                tmeta_path.unlink()

            # Non-dict builtin manifest rows are skipped cleanly.
            with patch_family((lora, pursena_lora_catalog, pursena_lora_serving), "_load_builtin_lora_manifest", return_value=[123]):
                resp_bad_builtin = client.get("/api/lora/models")
                self.assertEqual(200, resp_bad_builtin.status_code, resp_bad_builtin.text)
                self.assertEqual(["ad1"], [row["id"] for row in resp_bad_builtin.json()])

            # Deeply nested config.json returns 409 without path leak.
            config_path.write_text(DEEP_OBJ, encoding="utf-8")
            resp_deep_cfg = client.get("/api/lora/models")
            self.assertEqual(409, resp_deep_cfg.status_code, resp_deep_cfg.text)
            self.assertEqual("Application configuration could not be read", resp_deep_cfg.json()["detail"])
            self.assertNotIn(tmp, resp_deep_cfg.text)
            with self.assertRaises(HTTPException) as raised_cfg:
                pursena_lora_promotion._get_candidate_summary({}, str(adapter_dir))
            self.assertEqual(409, raised_cfg.exception.status_code)
            self.assertEqual("Application configuration could not be read", raised_cfg.exception.detail)
            config_path.write_text("{}", encoding="utf-8")

            # Deeply nested manifest.json and adapter_id_aliases.json return 409 without path leak.
            manifest_path.write_text(DEEP_LIST, encoding="utf-8")
            resp_deep_manifest = client.get("/api/lora/models")
            self.assertEqual(409, resp_deep_manifest.status_code, resp_deep_manifest.text)
            self.assertNotIn(tmp, resp_deep_manifest.text)

            manifest_path.write_text(json.dumps([{"id": "ad1"}]), encoding="utf-8")
            (models_dir / "adapter_id_aliases.json").write_text(DEEP_OBJ, encoding="utf-8")
            resp_deep_aliases = client.get("/api/lora/models")
            self.assertEqual(409, resp_deep_aliases.status_code, resp_deep_aliases.text)
            self.assertNotIn(tmp, resp_deep_aliases.text)

    @use_private_cpu_fixture_lock()
    def test_recover_checkpoint_swap_rejects_corrupt_journal_and_non_string_recovery_dir(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            models_dir = root / "lora_models"
            adapter_dir = models_dir / "ad1"
            adapter_dir.mkdir(parents=True)
            manifest_path = models_dir / "manifest.json"
            manifest_path.write_text(json.dumps([{"id": "ad1", "name": "Ad 1"}]), encoding="utf-8")
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False

            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch.object(lora, "process_state", state))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            swap_path = adapter_dir / pursena_lora_promotion.CHECKPOINT_SWAP_JOURNAL
            for label, payload in (
                ("bad_utf8", BAD_UTF8),
                ("deep_json", DEEP_OBJ.encode("utf-8")),
                ("non_str_recovery_dir", json.dumps({
                    "operation": "promotion",
                    "recovery_dir": 123,
                    "manifest_entry": {"id": "ad1"},
                }).encode("utf-8")),
                ("empty_recovery_dir", json.dumps({
                    "operation": "promotion",
                    "recovery_dir": "",
                    "manifest_entry": {"id": "ad1"},
                }).encode("utf-8")),
            ):
                with self.subTest(label=label):
                    swap_path.write_bytes(payload)
                    resp = client.post("/api/lora/models/ad1/recover-checkpoint-swap")
                    self.assertEqual(409, resp.status_code, resp.text)
                    self.assertEqual("Checkpoint recovery journal is invalid", resp.json()["detail"])
                    self.assertNotIn(tmp, resp.text)


class LoraComparisonEvaluationCorruptFilesTests(unittest.TestCase):
    def test_load_comparison_evaluation_rejects_corrupt_files_without_leaking_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = Path(tmp) / "evaluation.json"
            for label, payload in (
                ("bad_utf8", BAD_UTF8),
                ("deep_json", DEEP_OBJ.encode("utf-8")),
                ("deep_thresholds", ('{"probes":[],"thresholds":' + DEEP_OBJ + '}').encode("utf-8")),
                ("bad_json", b"{broken"),
                ("non_dict_list", b"[1, 2]"),
                ("non_dict_int", b"42"),
                ("non_list_probes", b'{"probes": 5}'),
            ):
                with self.subTest(label=label):
                    eval_path.write_bytes(payload)
                    with self.assertRaises(HTTPException) as raised:
                        pursena_lora_promotion._load_comparison_evaluation(str(eval_path))
                    self.assertEqual(409, raised.exception.status_code)
                    self.assertNotIn(tmp, str(raised.exception.detail))

            eval_path.unlink()
            eval_path.mkdir()
            with self.assertRaises(HTTPException) as raised:
                pursena_lora_promotion._load_comparison_evaluation(str(eval_path))
            self.assertEqual(409, raised.exception.status_code)
            self.assertNotIn(tmp, str(raised.exception.detail))
            eval_path.rmdir()

            outside = Path(tmp) / "outside_eval.json"
            outside.write_text(json.dumps({"probes": [{"id": "p1"}]}), encoding="utf-8")
            if _try_symlink(self, outside, eval_path):
                with self.assertRaises(HTTPException) as raised:
                    pursena_lora_promotion._load_comparison_evaluation(str(eval_path))
                self.assertEqual(409, raised.exception.status_code)
                eval_path.unlink()

            if hasattr(os, "mkfifo"):
                os.mkfifo(eval_path)
                with self.assertRaises(HTTPException) as raised:
                    pursena_lora_promotion._load_comparison_evaluation(str(eval_path))
                self.assertEqual(409, raised.exception.status_code)
                eval_path.unlink()

            valid = {"probes": [{"id": "p1"}]}
            eval_path.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(valid, pursena_lora_promotion._load_comparison_evaluation(str(eval_path)))

    def test_http_comparison_and_review_session_reject_corrupt_evaluation_and_manifest_shapes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            models_dir = root / "lora_models"
            reviews_dir = root / "evaluation_reviews"
            adapter_dir = models_dir / "ad1"
            cand_dir = adapter_dir / "candidates" / "cand1"
            cand_dir.mkdir(parents=True)
            reviews_dir.mkdir()
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            manifest_path = models_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps([{
                    "id": "ad1",
                    "name": "Ad 1",
                    "evaluation": {"recommended_candidate": "cand1"},
                    "evaluation_candidates": [{"id": "cand1"}],
                }]),
                encoding="utf-8",
            )

            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "CONFIG_PATH", str(config_path)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            eval_path = adapter_dir / "evaluation.json"
            for label, setup in (
                ("bad_utf8", lambda: eval_path.write_bytes(BAD_UTF8)),
                ("deep_json", lambda: eval_path.write_text(DEEP_OBJ, encoding="utf-8")),
                ("dir", lambda: eval_path.mkdir()),
            ):
                with self.subTest(label=label):
                    if eval_path.is_dir():
                        eval_path.rmdir()
                    elif eval_path.exists():
                        eval_path.unlink()
                    setup()
                    for method, url in (
                        ("GET", "/api/lora/models/ad1/comparison"),
                        ("POST", "/api/lora/models/ad1/review/session"),
                    ):
                        resp = client.request(method, url)
                        self.assertEqual(409, resp.status_code, resp.text)
                        self.assertNotIn(tmp, resp.text)
            if eval_path.is_dir():
                eval_path.rmdir()
            elif eval_path.exists():
                eval_path.unlink()

            # Non-dict manifest evaluation field -> 409 instead of 500 AttributeError.
            manifest_path.write_text(json.dumps([{"id": "ad1", "evaluation": 123}]), encoding="utf-8")
            resp = client.get("/api/lora/models/ad1/comparison")
            self.assertEqual(409, resp.status_code, resp.text)
            self.assertNotIn(tmp, resp.text)

    def test_probe_comparison_and_non_dict_candidate_recommendation_handle_corrupt_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_probes, expected_detail in (
                ([123], "Evaluation probe identities are invalid"),
                ([{"id": 5, "audio_file": "a.wav"}], "Evaluation probe identities are invalid"),
                ([{"id": "p1", "audio_file": 5}], "Evaluation audio is missing: p1"),
            ):
                with self.subTest(bad_probes=bad_probes), self.assertRaises(HTTPException) as raised:
                    pursena_lora_promotion._get_probe_comparison({"probes": bad_probes}, str(root), "/lora_models/ad1")
                self.assertEqual(409, raised.exception.status_code)
                self.assertEqual(expected_detail, raised.exception.detail)

            models_dir = root / "lora_models"
            adapter_dir = models_dir / "ad1"
            cand_dir = adapter_dir / "candidates" / "cand1"
            cand_dir.mkdir(parents=True)
            _write_valid_evaluation(adapter_dir, 1, recommendation=123)
            _write_valid_evaluation(cand_dir, 2)
            manifest_path = models_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps([{
                    "id": "ad1",
                    "evaluation": {"recommended_candidate": "cand1"},
                    "evaluation_candidates": [{"id": "cand1"}],
                }]),
                encoding="utf-8",
            )
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            with patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "CONFIG_PATH", str(config_path)):
                comparison, _prod, _cand = pursena_lora_promotion._load_candidate_comparison_full(
                    "ad1", str(models_dir), str(manifest_path)
                )
            self.assertEqual("", comparison["reason"])
            self.assertEqual([], comparison["ranking"])


class LoraSiblingRoutesCorruptFilesTests(unittest.TestCase):
    def test_backups_and_promotion_routes_handle_corrupt_manifest_entries(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            models_dir = root / "lora_models"
            adapter_dir = models_dir / "ad1"
            adapter_dir.mkdir(parents=True)
            manifest_path = models_dir / "manifest.json"
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False

            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch.object(lora, "process_state", state))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            manifest_path.write_text(
                json.dumps([
                    {"promotion": {"backup_id": "b0"}},
                    {"id": "ad1", "promotion": 123, "evaluation": 456},
                ]),
                encoding="utf-8",
            )
            resp_backups = client.get("/api/lora/backups")
            self.assertEqual(200, resp_backups.status_code, resp_backups.text)
            self.assertEqual([], resp_backups.json()["backups"])

            manifest_path.write_text(
                json.dumps([{"id": "ad1", "promotion": {"status": "promoted", "backup_id": 999}}]),
                encoding="utf-8",
            )
            resp_backups2 = client.get("/api/lora/backups")
            self.assertEqual(200, resp_backups2.status_code, resp_backups2.text)
            self.assertEqual([], resp_backups2.json()["backups"])

            resp_del_backup = client.delete("/api/lora/models/ad1/rollback-backup")
            self.assertEqual(404, resp_del_backup.status_code, resp_del_backup.text)

            with use_private_cpu_fixture_lock():
                resp_rollback = client.post("/api/lora/models/ad1/rollback-promotion")
                self.assertEqual(409, resp_rollback.status_code, resp_rollback.text)
                resp_promote = client.post("/api/lora/models/ad1/promote")
                self.assertEqual(409, resp_promote.status_code, resp_promote.text)

            manifest_path.write_text(json.dumps([{"id": "ad1", "promotion": 123}]), encoding="utf-8")
            self.assertEqual(404, client.delete("/api/lora/models/ad1/rollback-backup").status_code)
            with use_private_cpu_fixture_lock():
                self.assertEqual(409, client.post("/api/lora/models/ad1/rollback-promotion").status_code)

            backup_dir = adapter_dir / "promotion_backups" / "b1"
            backup_dir.mkdir(parents=True)
            outside_blob = root / "outside_blob.bin"
            outside_blob.write_bytes(b"X" * 1024)
            _try_symlink(self, root / "gone", backup_dir / "dangling")
            _try_symlink(self, outside_blob, backup_dir / "linked_blob")
            manifest_path.write_text(
                json.dumps([{"id": "ad1", "promotion": {"status": "promoted", "backup_id": "b1"}}]),
                encoding="utf-8",
            )
            resp_dangling = client.get("/api/lora/backups")
            self.assertEqual(200, resp_dangling.status_code, resp_dangling.text)
            self.assertEqual(0, resp_dangling.json()["total_size_bytes"])

            manifest_path.write_text(DEEP_LIST, encoding="utf-8")
            resp_deep = client.get("/api/lora/backups")
            self.assertEqual(409, resp_deep.status_code, resp_deep.text)
            self.assertNotIn(tmp, resp_deep.text)

    def test_upload_dataset_rejects_corrupt_zip_and_deep_json_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "datasets"
            root.mkdir()
            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(root)), \
                 TestClient(_build_lora_app(), raise_server_exceptions=False) as client:
                resp_bad_zip = client.post(
                    "/api/lora/upload_dataset",
                    files={"file": ("corrupt.zip", b"not-a-zip-archive", "application/zip")},
                )
                self.assertEqual(400, resp_bad_zip.status_code, resp_bad_zip.text)
                self.assertNotIn(tmp, resp_bad_zip.text)
                self.assertFalse((root / "corrupt").exists())

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("metadata.jsonl", DEEP_OBJ + "\n")
                resp_deep = client.post(
                    "/api/lora/upload_dataset",
                    files={"file": ("deep_meta.zip", buf.getvalue(), "application/zip")},
                )
                self.assertEqual(400, resp_deep.status_code, resp_deep.text)
                self.assertNotIn(tmp, resp_deep.text)
                self.assertFalse((root / "deep_meta").exists())

                buf_nul = io.BytesIO()
                with zipfile.ZipFile(buf_nul, "w") as zf:
                    zf.writestr("metadata.jsonl", json.dumps({"audio_filepath": "a\x00.wav", "text": "hello"}) + "\n")
                resp_nul = client.post(
                    "/api/lora/upload_dataset",
                    files={"file": ("nul_meta.zip", buf_nul.getvalue(), "application/zip")},
                )
                self.assertEqual(400, resp_nul.status_code, resp_nul.text)
                self.assertNotIn(tmp, resp_nul.text)

                with patch.object(pursena_lora_catalog, "_safe_extractall", side_effect=zlib.error("corrupt stream")):
                    resp_zlib = client.post(
                        "/api/lora/upload_dataset",
                        files={"file": ("bad_zlib.zip", buf.getvalue(), "application/zip")},
                    )
                self.assertEqual(400, resp_zlib.status_code, resp_zlib.text)
                self.assertNotIn(tmp, resp_zlib.text)

    @use_private_cpu_fixture_lock()
    def test_delete_model_preview_text_and_reviews_handle_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            models_dir = root / "lora_models"
            reviews_dir = root / "evaluation_reviews"
            data_dir = root / "data"
            scripts_dir = data_dir / "scripts"
            adapter_dir = models_dir / "ad1"
            adapter_dir.mkdir(parents=True)
            reviews_dir.mkdir()
            scripts_dir.mkdir(parents=True)
            manifest_path = models_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps([{"name": "orphan"}, {"id": "ad1", "name": "Ad 1"}]),
                encoding="utf-8",
            )
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False

            # Deeply nested, symlinked, or FIFO training_meta.json falls back to default preview text.
            tmeta_path = adapter_dir / "training_meta.json"
            tmeta_path.write_text(DEEP_OBJ, encoding="utf-8")
            self.assertEqual(lora.LORA_PREVIEW_TEXT, pursena_lora_serving._get_lora_preview_text(str(adapter_dir), None))
            tmeta_path.unlink()
            outside_ref = root / "outside_ref_meta.json"
            outside_ref.write_text(json.dumps({"ref_sample_text": "Should not read outside"}), encoding="utf-8")
            if _try_symlink(self, outside_ref, tmeta_path):
                self.assertEqual(lora.LORA_PREVIEW_TEXT, pursena_lora_serving._get_lora_preview_text(str(adapter_dir), None))
                tmeta_path.unlink()
            if hasattr(os, "mkfifo"):
                os.mkfifo(tmeta_path)
                self.assertEqual(lora.LORA_PREVIEW_TEXT, pursena_lora_serving._get_lora_preview_text(str(adapter_dir), None))
                tmeta_path.unlink()

            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch.object(lora, "process_state", state))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch.object(pursena_lora_catalog, "VOICE_CONFIG_PATH", str(data_dir / "voice_config.json")))
            stack.enter_context(patch.object(pursena_lora_catalog, "VOICE_LIBRARY_PATH", str(data_dir / "voice_library.json")))
            stack.enter_context(patch.object(pursena_lora_catalog, "SCRIPTS_DIR", str(scripts_dir)))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_serving), "_load_builtin_lora_manifest", return_value=[]))
            stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            # Malformed / deeply nested review history does not 500 reviews list or cleanup.
            (reviews_dir / "ad1.json").write_text(
                json.dumps({"version": 1, "reviews": [123, {"created_at": 5}, {"created_at": "2026-01-01"}]}),
                encoding="utf-8",
            )
            resp_rev = client.get("/api/lora/models/ad1/reviews")
            self.assertEqual(200, resp_rev.status_code, resp_rev.text)
            self.assertEqual([{"created_at": "2026-01-01"}, {"created_at": 5}], resp_rev.json()["reviews"])

            for deep_label, deep_val in (("deep_dict", DEEP_OBJ), ("deep_list", DEEP_LIST)):
                with self.subTest(deep_label=deep_label):
                    (reviews_dir / "ad1.json").write_text(
                        '{"version":1,"reviews":[{"created_at":"2026-01-01","extra":' + deep_val + '}]}',
                        encoding="utf-8",
                    )
                    resp_rev_deep = client.get("/api/lora/models/ad1/reviews")
                    self.assertIn(resp_rev_deep.status_code, (200, 400), resp_rev_deep.text)
                    if resp_rev_deep.status_code == 200:
                        self.assertEqual([], resp_rev_deep.json()["reviews"])
                    self.assertNotIn(tmp, resp_rev_deep.text)

            (reviews_dir / "ad1.json").write_text(DEEP_OBJ, encoding="utf-8")
            resp_clean_deep = client.post("/api/lora/models/ad1/reviews/cleanup")
            self.assertIn(resp_clean_deep.status_code, (200, 400), resp_clean_deep.text)
            self.assertNotIn(tmp, resp_clean_deep.text)

            ds_root = root / "datasets"
            (ds_root / "ds_dup").mkdir(parents=True)
            (models_dir / "dup_1").mkdir(exist_ok=True)
            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(ds_root)), \
                 patch.object(lora, "get_unique_id", return_value="dup_1"):
                resp_dup = client.post("/api/lora/train", json={"name": "dup", "dataset_id": "ds_dup", "language": "english"})
            self.assertEqual(409, resp_dup.status_code, resp_dup.text)
            self.assertNotIn(tmp, resp_dup.text)

            # Unhashable merged metadata in POST /api/lora/train returns 400 language_needed, not 500 TypeError.
            ds_unhash = ds_root / "ds_unhash_train"
            ds_unhash.mkdir(parents=True)
            (ds_unhash / "metadata.jsonl").write_text(
                json.dumps({"audio_filepath": {"k": 1}, "text": "Hello world."}) + "\n",
                encoding="utf-8",
            )
            (ds_unhash / "merge_manifest.json").write_text(
                json.dumps({
                    "sources": [{"path": "narr/a.zip"}],
                    "provenance": [{"output_audio": ["x"], "source_zip": "narr/a.zip"}],
                }),
                encoding="utf-8",
            )
            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(ds_root)):
                resp_unhash_train = client.post("/api/lora/train", json={"name": "ut", "dataset_id": "ds_unhash_train"})
            self.assertEqual(400, resp_unhash_train.status_code, resp_unhash_train.text)
            self.assertNotIn(tmp, resp_unhash_train.text)

            if hasattr(os, "mkfifo"):
                (ds_root / "ds_f").mkdir(parents=True)
                os.mkfifo(ds_root / "ds_f/metadata.jsonl")
                with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(ds_root)), \
                     patch.object(lora, "schedule_claimed_background_task", return_value=None):
                    resp_tf = client.post("/api/lora/train", json={"name": "tf", "dataset_id": "ds_f", "language": "english"})
                self.assertEqual(200, resp_tf.status_code, resp_tf.text)

                os.mkfifo(data_dir / "voice_config.json")
                resp_del_fifo = client.delete("/api/lora/models/ad1")
                self.assertEqual(409, resp_del_fifo.status_code, resp_del_fifo.text)
                self.assertNotIn(tmp, resp_del_fifo.text)
                (data_dir / "voice_config.json").unlink()

            # Non-dict builtin manifest entry does not raise AttributeError.
            with patch_family((lora, pursena_lora_catalog, pursena_lora_serving), "_load_builtin_lora_manifest", return_value=[123]):
                resp_nd = client.delete("/api/lora/models/missing")
                self.assertEqual(404, resp_nd.status_code, resp_nd.text)
                with self.assertRaises(HTTPException) as raised_srv:
                    pursena_lora_catalog._get_lora_serving_entry("missing")
                self.assertEqual(404, raised_srv.exception.status_code)

            # Deleting ad1 succeeds even with a missing-id sibling row in manifest.json.
            resp_del = client.delete("/api/lora/models/ad1")
            self.assertEqual(200, resp_del.status_code, resp_del.text)
            self.assertEqual("deleted", resp_del.json()["status"])


class LoraStoredValueRefusalTests(unittest.TestCase):
    """Damage that a stored file or row can hold beyond text that does not parse."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        self.models_dir, self.reviews_dir = root / "lora_models", root / "reviews"
        self.adapter_dir = self.models_dir / "ad1"
        self.datasets_dir, self.data_dir = root / "datasets", root / "data"
        for folder in (self.adapter_dir, self.reviews_dir, self.datasets_dir, self.data_dir / "scripts"):
            folder.mkdir(parents=True)
        self.manifest_path = self.models_dir / "manifest.json"
        self.manifest_path.write_text('[{"id": "ad1"}]', encoding="utf-8")
        state = copy.deepcopy(core.process_state)
        for entry in state.values():
            entry["running"] = False
        stack.enter_context(patch.object(core, "process_state", state))
        stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
        for name, value in {
            "process_state": state, "LORA_MODELS_DIR": str(self.models_dir),
            "LORA_MODELS_MANIFEST": str(self.manifest_path), "LORA_DATASETS_DIR": str(self.datasets_dir),
            "EVALUATION_REVIEWS_DIR": str(self.reviews_dir), "CONFIG_PATH": str(root / "config.json"),
            "VOICE_CONFIG_PATH": str(self.data_dir / "voice_config.json"),
            "VOICE_LIBRARY_PATH": str(self.data_dir / "voice_library.json"),
            "SCRIPTS_DIR": str(self.data_dir / "scripts"), "project_manager": SimpleNamespace(engine=None),
        }.items():
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_promotion, pursena_lora_review, pursena_lora_serving), name, value))
        stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_serving), "_load_builtin_lora_manifest", return_value=[]))
        stack.enter_context(patch.object(pursena_lora_serving, "_load_voice_library", return_value={"favorites": []}))
        stack.enter_context(use_private_cpu_fixture_lock())
        self.client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

    def assert_response(self, status, method, url, **options):
        response = self.client.request(method, url, **options)
        self.assertEqual(status, response.status_code, response.text)
        self.assertNotIn(str(self.root), response.text)
        return response

    def test_json_too_deep_to_walk_or_return_is_refused_where_it_is_read(self):
        (self.adapter_dir / "evaluation.json").write_text(
            '{"candidate_recommendation":{"cleanup":{"status":' + DEEP_OBJ + "}}}", encoding="utf-8")
        row = self.assert_response(200, "GET", "/api/lora/models").json()[0]
        self.assertIsNone(row["candidate_summary"]["cleanup_status"])
        (self.data_dir / "voice_library.json").write_text('{"casts":' + DEEP_OBJ + "}", encoding="utf-8")
        self.assert_response(409, "DELETE", "/api/lora/models/ad1")
        self.assertTrue(self.adapter_dir.is_dir())

    def test_names_that_no_path_can_hold_are_refused(self):
        for name in ("a\x00b", "\ud800", "\udc80"):
            with self.subTest(name=ascii(name)):
                self.manifest_path.write_text(json.dumps(
                    [{"id": "ad1", "promotion": {"status": "promoted", "backup_id": name}}]), encoding="utf-8")
                self.assertEqual([], self.assert_response(200, "GET", "/api/lora/backups").json()["backups"])
                self.assert_response(409, "POST", "/api/lora/models/ad1/rollback-promotion")
                self.assert_response(404, "DELETE", "/api/lora/models/ad1/rollback-backup")

    def test_recovery_folder_that_cannot_exist_or_is_gone_is_refused(self):
        journal = self.adapter_dir / pursena_lora_promotion.CHECKPOINT_SWAP_JOURNAL
        for name in ("a\x00b", "promotion_backups/gone"):
            with self.subTest(name=ascii(name)):
                journal.write_text(json.dumps({"operation": "promotion", "recovery_dir": name,
                                               "manifest_entry": {"id": "ad1"}}), encoding="utf-8")
                response = self.assert_response(409, "POST", "/api/lora/models/ad1/recover-checkpoint-swap")
                self.assertEqual("Checkpoint recovery journal is invalid", response.json()["detail"])
                self.assertTrue(journal.is_file())

    def test_upload_refuses_damaged_compression_and_unusable_audio_names(self):
        row = json.dumps({"audio_filepath": "a.wav", "text": "The river runs under the old bridge."})
        uploads = {}
        for label, method in (("bzip2", zipfile.ZIP_BZIP2), ("lzma", zipfile.ZIP_LZMA)):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", method) as archive:
                archive.writestr("metadata.jsonl", row * 200)
                start = archive.infolist()[0].header_offset + 30 + len("metadata.jsonl") + 12
            damaged = bytearray(buffer.getvalue())
            damaged[start:start + 20] = bytes(byte ^ 0xFF for byte in damaged[start:start + 20])
            uploads[label] = bytes(damaged)
        for label, bad_name in (("surrogate_high", "\ud800.wav"), ("surrogate_low", "\udc80.wav")):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": bad_name, "text": "x"}))
            uploads[label] = buffer.getvalue()
        for label, payload in uploads.items():
            with self.subTest(label=label):
                self.assert_response(400, "POST", "/api/lora/upload_dataset",
                                     files={"file": (label + ".zip", payload, "application/zip")})
                self.assertFalse((self.datasets_dir / label).exists())
        with patch.object(pursena_lora_catalog, "_safe_extractall", side_effect=OSError(28, "No space left on device")):
            response = self.client.post("/api/lora/upload_dataset",
                                        files={"file": ("full.zip", uploads["lzma"], "application/zip")})
        self.assertNotEqual(400, response.status_code)  # a full disk does not mean a damaged ZIP

    def test_cleanup_handles_a_history_that_is_not_a_list(self):
        store = self.reviews_dir / "ad1.json"
        store.write_text('{"version": 1, "reviews": 7}', encoding="utf-8")
        with patch.object(lora.evaluation_reviews, "cleanup", side_effect=TypeError("bad reviews")):
            self.assert_response(400, "POST", "/api/lora/models/ad1/reviews/cleanup")
            self.assertTrue(store.is_file())
        response = self.assert_response(200, "POST", "/api/lora/models/ad1/reviews/cleanup")
        self.assertEqual(0, response.json()["removed_count"])
        self.assertGreater(response.json()["freed_bytes"], 0)
        self.assertFalse(store.exists())

    def test_unhashable_candidate_and_adapter_ids_are_refused(self):
        self.manifest_path.write_text(json.dumps(
            [{"id": "ad1", "evaluation": {"recommended_candidate": ["cand1"]},
              "evaluation_candidates": [{"id": ["cand1"]}]}]), encoding="utf-8")
        response = self.assert_response(409, "POST", "/api/lora/models/ad1/promote")
        self.assertEqual("No retained candidate is recommended", response.json()["detail"])
        cmp_resp = self.assert_response(409, "GET", "/api/lora/models/ad1/comparison")
        self.assertEqual("No retained candidate is available to compare", cmp_resp.json()["detail"])
        self.manifest_path.write_text(DEEP_LIST, encoding="utf-8")
        with self.assertRaises(HTTPException) as raised:
            lora.list_adapters_needing_recovery(str(self.models_dir), str(self.manifest_path))
        self.assertEqual(409, raised.exception.status_code)
        # OSError from catalog reads maps to 409 without leaking local paths.
        with patch_family((pursena_lora_promotion, pursena_lora_serving), "get_adapter_manifest_rows",
                          side_effect=PermissionError(str(self.root / "secret_manifest.json"))):
            err_resp = self.assert_response(409, "GET", "/api/lora/models")
            self.assertEqual("Adapter catalog could not be read", err_resp.json()["detail"])
        # Vanished regular file during backup size scan is skipped cleanly.
        backup_dir = self.adapter_dir / "promotion_backups" / "b_vanish"
        backup_dir.mkdir(parents=True)
        (backup_dir / "weights.bin").write_bytes(b"data")
        self.manifest_path.write_text(json.dumps(
            [{"id": "ad1", "promotion": {"status": "promoted", "backup_id": "b_vanish"}}]), encoding="utf-8")
        with patch.object(lora.os.path, "getsize", side_effect=FileNotFoundError("vanished")):
            bk_resp = self.assert_response(200, "GET", "/api/lora/backups")
            self.assertEqual(0, bk_resp.json()["total_size_bytes"])

    def test_registration_preserves_a_manifest_that_is_too_deep_to_read(self):
        dataset = self.datasets_dir / "ds1"
        dataset.mkdir()
        (dataset / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"x"}\n', encoding="utf-8")
        # After the first rename, adapter IDs come from this separate map.
        (self.models_dir / "adapter_id_aliases.json").write_text(
            '{"version":1,"aliases":{"former":"ad1"}}', encoding="utf-8")
        with patch.object(lora, "schedule_claimed_background_task") as schedule, \
             patch.object(lora, "run_process", return_value=0):
            adapter_id = self.assert_response(200, "POST", "/api/lora/train", json={
                "name": "independent", "dataset_id": "ds1", "language": "english"}).json()["adapter_id"]
            (self.models_dir / adapter_id / "training_meta.json").write_text('{"epochs":1}', encoding="utf-8")
            nested = get_deep_json_array()
            before = b'[{"id":"ad1","name":"prior"},{"note":' + nested + b'}]'
            self.manifest_path.write_bytes(before)
            schedule.call_args.args[2]()
        self.assertEqual("failed", lora.process_state["lora_training"]["status"])
        self.assertEqual(before, self.manifest_path.read_bytes())

    def test_a_finished_training_with_damaged_metadata_is_not_registered(self):
        (self.datasets_dir / "ds1").mkdir()
        (self.datasets_dir / "ds1" / "metadata.jsonl").write_text(
            '{"audio_filepath": "a.wav", "text": "x"}\n', encoding="utf-8")
        before = self.manifest_path.read_bytes()
        outside = self.root / "outside_meta.json"
        outside.write_text('{"epochs": 1}', encoding="utf-8")
        for label, damage in (("list", lambda path: path.write_text("[1]", encoding="utf-8")),
                              ("deep", lambda path: path.write_text('{"lr":' + DEEP_OBJ + "}", encoding="utf-8")),
                              ("symlink", lambda path: _try_symlink(self, outside, path) or path.write_text("[]"))):
            with self.subTest(label=label), \
                 patch.object(lora, "schedule_claimed_background_task") as schedule, \
                 patch.object(lora, "run_process", return_value=0):
                adapter_id = self.assert_response(200, "POST", "/api/lora/train", json={
                    "name": label, "dataset_id": "ds1", "language": "english"}).json()["adapter_id"]
                damage(self.models_dir / adapter_id / "training_meta.json")
                schedule.call_args.args[2]()
                self.assertEqual("failed", lora.process_state["lora_training"]["status"])
                self.assertEqual(before, self.manifest_path.read_bytes())
        self.manifest_path.write_text(DEEP_LIST, encoding="utf-8")
        self.assert_response(409, "POST", "/api/lora/train",
                             json={"name": "x", "dataset_id": "ds1", "language": "english"})

    def test_promotion_and_comparison_refuse_a_config_that_is_too_deep(self):
        candidate_dir = self.adapter_dir / "candidates" / "cand1"
        candidate_dir.mkdir(parents=True)
        _write_valid_evaluation(self.adapter_dir, 1)
        _write_valid_evaluation(candidate_dir, 2)
        self.manifest_path.write_text(json.dumps([{
            "id": "ad1", "evaluation": {"recommended_candidate": "cand1"},
            "evaluation_candidates": [{"id": "cand1"}]}]), encoding="utf-8")
        self.assert_response(200, "GET", "/api/lora/models/ad1/comparison")
        (self.root / "config.json").write_text(DEEP_OBJ, encoding="utf-8")
        for method, url in (("GET", "/api/lora/models/ad1/comparison"), ("POST", "/api/lora/models/ad1/promote")):
            with self.subTest(url=url):
                response = self.assert_response(409, method, url)
                self.assertEqual("Application configuration could not be read", response.json()["detail"])
        # Preview refuses a deep config.json with 409 and ignores symlink/deep training_meta.json.
        stub_engine = SimpleNamespace(generate_voice=lambda **_kw: None)
        with patch_family((lora, pursena_lora_promotion, pursena_lora_serving), "project_manager", SimpleNamespace(get_engine=lambda: stub_engine)):
            prev_cfg_resp = self.assert_response(409, "POST", "/api/lora/preview/ad1")
            self.assertEqual("Application configuration could not be read", prev_cfg_resp.json()["detail"])
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        self.manifest_path.write_text(json.dumps([{"id": "ad1", "language": "french"}]), encoding="utf-8")
        (self.adapter_dir / "preview_sample_french.wav").write_bytes(b"RIFF")
        outside_meta = self.root / "outside_preview_meta.json"
        outside_meta.write_text(json.dumps({"language": "german"}), encoding="utf-8")
        tmeta = self.adapter_dir / "training_meta.json"
        for label, setup in (
            ("deep_meta", lambda: tmeta.write_text(DEEP_OBJ, encoding="utf-8")),
            ("symlink_meta", lambda: _try_symlink(self, outside_meta, tmeta)),
        ):
            with self.subTest(preview_meta=label):
                if tmeta.exists() or tmeta.is_symlink():
                    tmeta.unlink()
                if setup() is False:
                    continue
                save_lora_preview_signature(self.adapter_dir / "preview_sample_french.wav",
                                            get_lora_preview_generation(self.adapter_dir))
                with patch.object(pursena_lora_serving, "validate_generated_audio", return_value=None):
                    prev_resp = self.assert_response(200, "POST", "/api/lora/preview/ad1")
                self.assertEqual("cached", prev_resp.json()["status"])
                self.assertTrue(prev_resp.json()["audio_url"].endswith("/preview_sample_french.wav"))

    def test_upload_refuses_an_encrypted_zip(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("metadata.jsonl", '{"audio_filepath": "a.wav", "text": "x"}')
        payload = bytearray(buffer.getvalue())
        payload[payload.index(b"PK\x01\x02") + 8] |= 1
        payload[payload.index(b"PK\x03\x04") + 6] |= 1
        self.assert_response(400, "POST", "/api/lora/upload_dataset",
                             files={"file": ("locked.zip", bytes(payload), "application/zip")})


if __name__ == "__main__":
    unittest.main()
