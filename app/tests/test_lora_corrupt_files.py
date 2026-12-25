"""Unit and HTTP tests for corrupt-file resilience in app/routers/lora.py (#4079)."""

from contextlib import ExitStack
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core
from lora_evidence import (
    EVALUATION_EVIDENCE_VERSION,
    get_adapter_generation_sha256,
    get_evaluation_spec_sha256,
    get_file_sha256,
    get_tts_model_settings,
)
from routers import lora
from tests.test_support import use_private_cpu_fixture_lock, write_test_serving_adapter

BAD_UTF8 = b"\xff\xfe\x80\x81"
DEEP_OBJ = '{"a":' * 1500 + "1" + "}" * 1500
DEEP_LIST = "[" * 1500 + "1" + "]" * 1500


def _build_lora_app() -> FastAPI:
    api = FastAPI()
    api.include_router(lora.router)
    return api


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
                b'{"audio_filepath": "a.wav", "text": "Synthetic line."}\n' + BAD_UTF8
            )

            dir_meta_dir = root / "ds_dir_meta"
            dir_meta_dir.mkdir()
            (dir_meta_dir / "metadata.jsonl").mkdir()

            deep_dir = root / "ds_deep_json"
            deep_dir.mkdir()
            (deep_dir / "metadata.jsonl").write_text(DEEP_OBJ + "\n", encoding="utf-8")

            with patch.object(lora, "LORA_DATASETS_DIR", str(root)), \
                 TestClient(_build_lora_app(), raise_server_exceptions=False) as client:
                response = client.get("/api/lora/datasets")

            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn(tmp, response.text)
            by_id = {row["dataset_id"]: row for row in response.json()}
            self.assertEqual({"ds_valid", "ds_bad_utf8", "ds_partial_utf8", "ds_dir_meta", "ds_deep_json"}, set(by_id))
            self.assertEqual(2, by_id["ds_valid"]["sample_count"])
            self.assertEqual("english", by_id["ds_valid"]["language"])
            self.assertEqual(0, by_id["ds_bad_utf8"]["sample_count"])
            self.assertEqual(0, by_id["ds_partial_utf8"]["sample_count"])
            self.assertEqual(0, by_id["ds_dir_meta"]["sample_count"])
            self.assertEqual(1, by_id["ds_deep_json"]["sample_count"])

    def test_datasets_list_returns_empty_when_datasets_root_is_regular_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            not_a_dir = Path(tmp) / "not_a_dir"
            not_a_dir.write_text("plain file", encoding="utf-8")
            with patch.object(lora, "LORA_DATASETS_DIR", str(not_a_dir)), \
                 TestClient(_build_lora_app(), raise_server_exceptions=False) as client:
                response = client.get("/api/lora/datasets")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], response.json())


class LoraModelsAndSwapJournalCorruptFilesTests(unittest.TestCase):
    def test_checkpoint_swap_journal_handles_corrupt_inputs_and_preserves_valid_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "voice"
            adapter_dir.mkdir()
            journal_path = adapter_dir / lora.CHECKPOINT_SWAP_JOURNAL

            self.assertIsNone(lora._get_checkpoint_swap_journal(str(adapter_dir)))

            for label, payload in (
                ("bad_utf8", BAD_UTF8),
                ("deep_json", DEEP_OBJ.encode("utf-8")),
                ("deep_operation", ('{"operation":' + DEEP_OBJ + '}').encode("utf-8")),
                ("non_str_operation", b'{"operation": 123}'),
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

            with patch.object(lora.os.path, "islink", return_value=True), \
                 patch("builtins.open", side_effect=AssertionError("must not open symlinked journal")):
                self.assertEqual({"operation": "unknown"}, lora._get_checkpoint_swap_journal(str(adapter_dir)))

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

            stack.enter_context(patch.object(lora, "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch.object(lora, "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch.object(lora, "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch.object(lora, "CONFIG_PATH", str(config_path)))
            stack.enter_context(patch.object(lora, "_load_builtin_lora_manifest", return_value=[]))
            stack.enter_context(patch.object(lora, "_load_voice_library", return_value={"favorites": []}))
            stack.enter_context(patch.object(lora, "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            swap_path = adapter_dir / lora.CHECKPOINT_SWAP_JOURNAL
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
                json.dumps({"version": 1, "reviews": [123, {"created_at": 5, "human": 9}]}),
                encoding="utf-8",
            )
            resp = client.get("/api/lora/models")
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual(0, resp.json()[0]["review_summary"]["count"])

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
            stack.enter_context(patch.object(lora, "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch.object(lora, "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch.object(lora, "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            swap_path = adapter_dir / lora.CHECKPOINT_SWAP_JOURNAL
            for label, payload in (
                ("bad_utf8", BAD_UTF8),
                ("deep_json", DEEP_OBJ.encode("utf-8")),
                ("non_str_recovery_dir", json.dumps({
                    "operation": "promotion",
                    "recovery_dir": 123,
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
                ("bad_json", b"{broken"),
                ("non_dict_list", b"[1, 2]"),
                ("non_dict_int", b"42"),
                ("non_list_probes", b'{"probes": 5}'),
            ):
                with self.subTest(label=label):
                    eval_path.write_bytes(payload)
                    with self.assertRaises(HTTPException) as raised:
                        lora._load_comparison_evaluation(str(eval_path))
                    self.assertEqual(409, raised.exception.status_code)
                    self.assertNotIn(tmp, str(raised.exception.detail))

            eval_path.unlink()
            eval_path.mkdir()
            with self.assertRaises(HTTPException) as raised:
                lora._load_comparison_evaluation(str(eval_path))
            self.assertEqual(409, raised.exception.status_code)
            self.assertNotIn(tmp, str(raised.exception.detail))
            eval_path.rmdir()

            valid = {"probes": [{"id": "p1"}]}
            eval_path.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(valid, lora._load_comparison_evaluation(str(eval_path)))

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

            stack.enter_context(patch.object(lora, "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch.object(lora, "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch.object(lora, "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch.object(lora, "CONFIG_PATH", str(config_path)))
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
            for bad_probes in ([123], [{"id": 5, "audio_file": "a.wav"}], [{"id": "p1", "audio_file": 5}]):
                with self.subTest(bad_probes=bad_probes), self.assertRaises(HTTPException) as raised:
                    lora._get_probe_comparison({"probes": bad_probes}, str(root), "/lora_models/ad1")
                self.assertEqual(409, raised.exception.status_code)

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
            with patch.object(lora, "CONFIG_PATH", str(config_path)):
                comparison, _prod, _cand = lora._load_candidate_comparison_full(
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
            stack.enter_context(patch.object(lora, "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch.object(lora, "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch.object(lora, "project_manager", SimpleNamespace(engine=None)))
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

            manifest_path.write_text(DEEP_LIST, encoding="utf-8")
            resp_deep = client.get("/api/lora/backups")
            self.assertEqual(409, resp_deep.status_code, resp_deep.text)
            self.assertNotIn(tmp, resp_deep.text)

    def test_upload_dataset_rejects_corrupt_zip_and_deep_json_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "datasets"
            root.mkdir()
            with patch.object(lora, "LORA_DATASETS_DIR", str(root)), \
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

            # Deeply nested training_meta.json falls back to default preview text on Py 3.10 and Py 3.14.
            (adapter_dir / "training_meta.json").write_text(DEEP_OBJ, encoding="utf-8")
            self.assertEqual(lora.LORA_PREVIEW_TEXT, lora._get_lora_preview_text(str(adapter_dir), None))

            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch.object(lora, "process_state", state))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))
            stack.enter_context(patch.object(lora, "LORA_MODELS_DIR", str(models_dir)))
            stack.enter_context(patch.object(lora, "LORA_MODELS_MANIFEST", str(manifest_path)))
            stack.enter_context(patch.object(lora, "EVALUATION_REVIEWS_DIR", str(reviews_dir)))
            stack.enter_context(patch.object(lora, "VOICE_CONFIG_PATH", str(data_dir / "voice_config.json")))
            stack.enter_context(patch.object(lora, "VOICE_LIBRARY_PATH", str(data_dir / "voice_library.json")))
            stack.enter_context(patch.object(lora, "SCRIPTS_DIR", str(scripts_dir)))
            stack.enter_context(patch.object(lora, "_load_builtin_lora_manifest", return_value=[]))
            stack.enter_context(patch.object(lora, "project_manager", SimpleNamespace(engine=None)))
            client = stack.enter_context(TestClient(_build_lora_app(), raise_server_exceptions=False))

            # Malformed / deeply nested review history does not 500 reviews list or cleanup.
            (reviews_dir / "ad1.json").write_text(
                json.dumps({"version": 1, "reviews": [123, {"created_at": 5}]}),
                encoding="utf-8",
            )
            resp_rev = client.get("/api/lora/models/ad1/reviews")
            self.assertEqual(200, resp_rev.status_code, resp_rev.text)
            self.assertEqual([{"created_at": 5}], resp_rev.json()["reviews"])

            (reviews_dir / "ad1.json").write_text(DEEP_OBJ, encoding="utf-8")
            resp_rev_deep = client.get("/api/lora/models/ad1/reviews")
            self.assertIn(resp_rev_deep.status_code, (200, 400), resp_rev_deep.text)
            self.assertNotIn(tmp, resp_rev_deep.text)

            resp_clean_deep = client.post("/api/lora/models/ad1/reviews/cleanup")
            self.assertIn(resp_clean_deep.status_code, (200, 400), resp_clean_deep.text)
            self.assertNotIn(tmp, resp_clean_deep.text)

            # Deleting ad1 succeeds even with a missing-id sibling row in manifest.json.
            resp_del = client.delete("/api/lora/models/ad1")
            self.assertEqual(200, resp_del.status_code, resp_del.text)
            self.assertEqual("deleted", resp_del.json()["status"])


if __name__ == "__main__":
    unittest.main()
