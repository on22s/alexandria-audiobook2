from book_state_transaction import ensure_saved_book_state
import asyncio
import contextlib
import copy
import errno
import gc
import json
import logging
import lzma
import ntpath
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import uuid
from urllib.parse import quote
from typing import Optional
import zipfile
import zlib

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from config_settings import load_app_config, load_app_config_result
_DEFAULT_LOAD_APP_CONFIG = load_app_config

from dataset_publication import apply_dataset_publication
from dataset_metadata import get_dataset_metadata, require_dataset_wav
from link_check import is_link_or_junction
from book_state_transaction import ensure_book_state
from voice_storage import _lock_voice_library, translate_book_storage_errors
from archive_utils import validate_zip_members
from audio_validation import GeneratedAudioError, validate_generated_audio
from adapter_publication import CHECKPOINT_SWAP_JOURNAL, get_adapter_publication_recovery_command, get_adapter_publication_owner
from adapter_checkpoint_transaction import (apply_adapter_checkpoint_locked,
    get_adapter_checkpoint_journal, recover_adapter_checkpoint_locked)
from adapter_naming_transaction import apply_adapter_deletion_locked, apply_rollback_backup_deletion_locked, lock_adapter_naming

from core import (
    AppError,
    CONFIG_PATH,
    VOICE_CONFIG_PATH, VOICE_LIBRARY_PATH, SCRIPTS_DIR,
    BUILTIN_LORA_DIR,
    EVALUATION_REVIEWS_DIR,
    LORA_DATASETS_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    ROOT_DIR,
    _cancel_task,
    _load_builtin_lora_manifest,
    _load_manifest,
    _load_voice_library,
    _require_safe_filename,
    _safe_subpath,
    _save_manifest,
    _save_upload_limited,
    check_global_gpu_lock,
    claim_gpu_task, get_app_error_with_status, schedule_claimed_background_task, release_gpu_task_claim, run_claimed_task_worker,
    process_state,
    project_manager,
    run_process,
)
from hf_utils import (
    builtin_hf_name,
    download_builtin_adapter,
    fetch_builtin_manifest,
    is_adapter_downloaded,
    get_builtin_manifest_entry,
)
from lora_evidence import (get_evidence_error, get_tts_model_settings,
                           get_engine_lora_serving_identity, get_evaluation_serving_identity_error)
from train_lora import DEFAULT_LEARNING_RATE
from utils import atomic_json_write, file_lock, get_unique_id, is_path_inside, secure_filename
from voicelab_language import (
    PROBES_BY_LANGUAGE,
    get_changed_language_reason,
    get_voice_speech_plan,
    resolve_adapter_language,
    resolve_dataset_language,
    validate_training_language_override,
)
from voice_manifest import get_resolved_adapter_path_locked, validate_adapter_name, get_adapter_asset_snapshot, get_adapter_identity_ids_locked, get_resolved_adapter_ids, validate_adapter_registration_id_locked, get_resolved_adapter_manifest_rows_locked, get_adapter_manifest_rows, get_adapter_identity_read_recovery_command
from runtime_info import get_runtime_info
import evaluation_reviews


logger = logging.getLogger("AlexandriaUI")
router = APIRouter()


def _require_cli_publication_recovered(models_dir, ignore_checkpoint_journal=None):
    command = get_adapter_publication_recovery_command(models_dir, ignore_checkpoint_journal)
    if command:
        raise HTTPException(status_code=409, detail=
                            f"CLI adapter publication recovery is required: run {command}")


def _run_lora_catalog_read(operation):
    try:
        return operation()
    except (OSError, RecursionError) as error:
        raise ValueError("Adapter catalog could not be read") from error


def _read_lora_catalog_http(operation):
    try:
        return _run_lora_catalog_read(operation)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _get_lora_models_manifest_locked(models_dir, manifest_path):
    return _read_lora_catalog_http(
        lambda: get_resolved_adapter_manifest_rows_locked(models_dir, _load_manifest(manifest_path))
    )


def _open_regular_fd(path: str, flags: int) -> int:
    if is_link_or_junction(path):
        raise OSError(errno.ELOOP, "File must not be a symlink or junction")
    open_flags = flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, open_flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("Path is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_regular_text_file(path: str, encoding: str = "utf-8"):
    return open(path, "r", encoding=encoding, opener=_open_regular_fd)


def _load_lora_app_config_http(path: str) -> dict:
    def _read():
        try:
            if load_app_config is _DEFAULT_LOAD_APP_CONFIG:
                result = load_app_config_result(path)
                if result.read_error is not None or any(
                    warning.field == "$" for warning in result.warnings
                ):
                    raise ValueError("Application configuration could not be read")
            return load_app_config(path)
        except RecursionError as error:
            raise ValueError("Application configuration could not be read") from error
    return _read_lora_catalog_http(_read)


def _has_excessive_nesting(value, max_depth: int = 128) -> bool:
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            if depth >= max_depth:
                return True
            for child in current.values():
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
        elif isinstance(current, list):
            if depth >= max_depth:
                return True
            for child in current:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
    return False


def _load_regular_json(path: str):
    """Read one stored JSON file; every reader here refuses the same damaged files.

    Python 3.14 parses JSON that is too deep for the code that later walks or returns it.
    """
    with _open_regular_text_file(path) as handle:
        value = json.load(handle)
    if _has_excessive_nesting(value):
        raise ValueError("Stored JSON is nested too deeply")
    return value


def _is_stored_path_name(value) -> bool:
    """Say whether a stored value can be part of a path at all; its location is checked apart."""
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
        os.fsencode(value)
    except UnicodeEncodeError:
        return False
    return True


def _is_regular_non_symlink(path: str) -> bool:
    if is_link_or_junction(path):
        return False
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def _resolve_adapter_language_safe(adapter_dir, entry):
    meta_path = os.path.join(adapter_dir, "training_meta.json")
    if os.path.lexists(meta_path) and not _is_regular_non_symlink(meta_path):
        return resolve_adapter_language(os.devnull, entry)
    try:
        return resolve_adapter_language(adapter_dir, entry)
    except RecursionError:
        return resolve_adapter_language(os.devnull, entry)


def _require_adapter_identity_read_recovered(models_dir):
    command = get_adapter_identity_read_recovery_command(models_dir)
    if command:
        raise HTTPException(status_code=409, detail='Adapter publication recovery is required: ' + command)


def _get_user_adapter_path_locked(models_dir, adapter_id):
    """Resolve one historical ID; caller holds shared publication admission."""
    try:
        validate_adapter_name(adapter_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail='Invalid adapter ID') from error
    if get_adapter_publication_owner(models_dir):
        _require_cli_publication_recovered(models_dir)
    path = _safe_subpath(models_dir, adapter_id)
    try:
        path = _run_lora_catalog_read(lambda: get_resolved_adapter_path_locked(path))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return _safe_subpath(models_dir, os.path.basename(path))


def get_lora_adapter_location_locked(adapter_id, is_builtin, models_dir=None):
    """Return one admitted bundle path and encoded URL prefix; user root is locked."""
    root = BUILTIN_LORA_DIR if is_builtin else (models_dir or LORA_MODELS_DIR)
    path = (_safe_subpath(root, adapter_id) if is_builtin
            else _get_user_adapter_path_locked(root, adapter_id))
    namespace = "builtin_lora" if is_builtin else "lora_models"
    return path, "/" + namespace + "/" + quote(os.path.basename(path), safe="")


def _get_lora_serving_entry(adapter_id):
    builtin = _load_builtin_lora_manifest()
    entry = next((row for row in builtin if isinstance(row, dict) and row.get('id') == adapter_id), None)
    if entry:
        return entry, get_lora_adapter_location_locked(adapter_id, True)[0]
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_cli_publication_recovered(LORA_MODELS_DIR)
        path, _ = get_lora_adapter_location_locked(adapter_id, False)
        current_id = os.path.basename(path)
        entry = next((row for row in _get_lora_models_manifest_locked(LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
                      if row.get('id') == current_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail='Adapter not found')
        if not os.path.isdir(path):
            raise HTTPException(status_code=404, detail='Adapter files not found')
        return entry, path


LORA_TEST_AUDIO_KEEP = 20


def apply_lora_test_retention(adapter_dir, adapter_ids, newest):
    """Keep recent generated auditions, leaving unrelated assets and symlinks."""
    prefixes = tuple("test_" + identity + "_" for identity in adapter_ids)
    def is_generated(filename):
        return any(filename.startswith(prefix) and
                   re.fullmatch(r"[0-9]+(?:_[0-9a-f]{32})?\.wav", filename[len(prefix):])
                   for prefix in prefixes)
    if not is_generated(newest):
        return
    candidates = []
    with os.scandir(adapter_dir) as entries:
        for entry in entries:
            if not is_generated(entry.name):
                continue
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and entry.name != newest:
                candidates.append((info.st_mtime_ns, entry.name, entry.path))
    candidates.sort(reverse=True)
    for _, _, path in candidates[LORA_TEST_AUDIO_KEEP - 1:]:
        os.remove(path)


def apply_lora_audio_publication(adapter_id, is_builtin, staged, filename):
    """Publish outside-root staged audio to the current bundle under admission."""
    root = BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR
    with file_lock(os.path.join(root, 'manifest.json')):
        _require_cli_publication_recovered(root)
        path, url_prefix = get_lora_adapter_location_locked(adapter_id, is_builtin)
        if not os.path.isdir(path):
            raise HTTPException(status_code=404, detail='Adapter files not found')
        os.replace(staged, os.path.join(path, filename))
        identities = ([adapter_id] if is_builtin else get_adapter_identity_ids_locked(root, adapter_id))
        try:
            apply_lora_test_retention(path, identities, filename)
        except OSError as error:
            logger.warning("LoRA audio published; retention cleanup failed for %s: %s", path, error)
        return url_prefix + '/' + quote(filename, safe='')


def _safe_extractall(zf: "zipfile.ZipFile", dest_dir: str) -> None:
    """zipfile.extractall, but reject members that would escape dest_dir
    (Zip-Slip path traversal via '../' entries or absolute paths)."""
    try:
        validate_zip_members(zf, dest_dir)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    zf.extractall(dest_dir)


class LoraTrainingRequest(BaseModel):
    name: str
    dataset_id: str
    epochs: int = Field(default=5, ge=1, le=1000)
    lr: float = Field(default=DEFAULT_LEARNING_RATE, gt=0, le=1)
    batch_size: int = Field(default=1, ge=1, le=64)
    lora_r: int = Field(default=32, ge=1, le=1024)
    lora_alpha: int = Field(default=128, ge=1, le=4096)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=1024)
    language: Optional[str] = None  # default: the dataset's own language

    @field_validator("language", mode="before")
    @classmethod
    def validate_training_language(cls, value):
        return validate_training_language_override(value)

class LoraTestRequest(BaseModel):
    adapter_id: str
    text: str = Field(min_length=1, max_length=5000)
    instruct: str = Field(default="", max_length=400)


PROMOTION_FILES = ("adapter_config.json", "adapter_model.safetensors", "README.md",
                   "ref_sample.wav", "training_meta.json")
LORA_DISK_WARNING_BYTES = 25 * 1024**3


def _copy_promotion_files(source_dir: str, destination_dir: str) -> None:
    os.makedirs(destination_dir, exist_ok=True)
    for filename in PROMOTION_FILES:
        source = os.path.join(source_dir, filename)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Candidate is incomplete: missing {filename}")
        shutil.copy2(source, os.path.join(destination_dir, filename))
    # This audition belongs to the checkpoint being replaced. The caller
    # stages the complete bundle, so failure still restores the old audition.
    preview = os.path.join(destination_dir, "preview_sample.wav")
    if os.path.exists(preview):
        os.remove(preview)


def _get_directory_size(path: str) -> int:
    total = 0
    for root, _dirs, filenames in os.walk(path):
        for filename in filenames:
            file_path = os.path.join(root, filename)
            if is_link_or_junction(file_path):
                continue
            try:
                total += os.path.getsize(file_path)
            except OSError:
                continue
    return total


def _prune_promotion_backups(adapter_dir: str, keep_backup_id: str) -> list[str]:
    backups_dir = os.path.join(adapter_dir, "promotion_backups")
    removed = []
    if not os.path.isdir(backups_dir):
        return removed
    for backup_id in sorted(os.listdir(backups_dir)):
        backup_dir = os.path.join(backups_dir, backup_id)
        if backup_id != keep_backup_id and os.path.isdir(backup_dir):
            shutil.rmtree(backup_dir)
            removed.append(backup_id)
    return removed


def _get_lora_backup_status(models_dir: str, manifest_path: str) -> dict:
    backups = []
    for entry in _read_lora_catalog_http(
        lambda: get_adapter_manifest_rows(models_dir, manifest_path, _load_manifest)
    ):
        adapter_id = entry.get("id")
        if not isinstance(adapter_id, str) or not adapter_id:
            continue
        promotion = entry.get("promotion")
        if not isinstance(promotion, dict):
            continue
        backup_id = promotion.get("backup_id")
        if not _is_stored_path_name(backup_id):
            continue
        adapter_dir = _safe_subpath(models_dir, adapter_id)
        backup_dir = _safe_subpath(os.path.join(adapter_dir, "promotion_backups"), backup_id)
        if os.path.isdir(backup_dir):
            backups.append({
                "adapter_id": adapter_id, "backup_id": backup_id,
                "size_bytes": _get_directory_size(backup_dir),
                "created_at": promotion.get("promoted_at"),
                "active": promotion.get("status") == "promoted",
            })
    usage = shutil.disk_usage(models_dir)
    return {
        "backups": backups,
        "total_size_bytes": sum(item["size_bytes"] for item in backups),
        "free_bytes": usage.free,
        "warning_threshold_bytes": LORA_DISK_WARNING_BYTES,
        "low_space_warning": usage.free < LORA_DISK_WARNING_BYTES,
    }


def _delete_rollback_backup(adapter_id: str, models_dir: str,
                            manifest_path: str) -> dict:
    with lock_adapter_naming(models_dir, manifest_path):
        adapter_dir = _get_user_adapter_path_locked(models_dir, adapter_id)
        adapter_id = os.path.basename(adapter_dir)
        _require_cli_publication_recovered(models_dir)
        if _get_checkpoint_swap_journal(adapter_dir):
            raise HTTPException(status_code=409, detail="Checkpoint recovery is required first")
        manifest = _get_lora_models_manifest_locked(models_dir, manifest_path)
        entry = next((item for item in manifest if item.get("id") == adapter_id), None)
        promotion = entry.get("promotion") if isinstance(entry, dict) else None
        if not isinstance(promotion, dict):
            promotion = {}
        backup_id = promotion.get("backup_id")
        if not _is_stored_path_name(backup_id):
            raise HTTPException(status_code=404, detail="Rollback backup not found")
        backup_dir = _safe_subpath(os.path.join(adapter_dir, "promotion_backups"), backup_id)
        if not os.path.isdir(backup_dir):
            raise HTTPException(status_code=404, detail="Rollback backup not found")
        promotion["backup_deleted_at"] = time.time()
        promotion["backup_id"] = None
        apply_rollback_backup_deletion_locked(models_dir, manifest_path, manifest, adapter_id, backup_id)
    return {"status": "deleted", "adapter_id": adapter_id, "backup_id": backup_id}


def _load_comparison_evaluation(path: str) -> dict:
    try:
        result = _load_regular_json(path)
    except (OSError, ValueError, RecursionError) as error:
        raise HTTPException(status_code=409, detail="Evaluation evidence is unavailable") from error
    if not isinstance(result, dict) or not isinstance(result.get("probes"), list):
        raise HTTPException(status_code=409, detail="Evaluation evidence is incomplete")
    return result


def _get_candidate_summary(entry: dict, adapter_dir: str, synthesis_settings=None,
                           serving_identity=None) -> dict:
    evaluation = entry.get("evaluation") or {}
    promotion = entry.get("promotion") or {}
    retained = entry.get("evaluation_candidates") or []
    skipped = entry.get("evaluation_candidate_skips") or []
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    promotion = promotion if isinstance(promotion, dict) else {}
    retained = retained if isinstance(retained, list) else []
    skipped = skipped if isinstance(skipped, list) else []
    recommendation = {}
    stored_evaluation = {}
    evaluation_path = os.path.join(adapter_dir, "evaluation.json")
    from review_startup import record_failure
    try:
        stored_evaluation = _load_regular_json(evaluation_path)
        if isinstance(stored_evaluation, dict):
            recommendation = stored_evaluation.get("candidate_recommendation")
            if recommendation is None:
                recommendation = {}
            elif not isinstance(recommendation, dict):
                record_failure('candidate_evaluation_shape_invalid', task='lora', resource=evaluation_path,
                               expected_type='dict', actual_type=type(recommendation).__name__, rate_limit_seconds=300)
        else:
            record_failure('candidate_evaluation_shape_invalid', task='lora', resource=evaluation_path,
                           expected_type='dict', actual_type=type(stored_evaluation).__name__, rate_limit_seconds=300)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, RecursionError) as error:
        record_failure('candidate_evaluation_load_failed', error, task='lora', resource=evaluation_path,
                       rate_limit_seconds=300)
    recommendation = recommendation if isinstance(recommendation, dict) else {}
    settings = synthesis_settings
    if settings is None:
        settings = get_tts_model_settings(_load_lora_app_config_http(CONFIG_PATH))
        serving_identity = get_engine_lora_serving_identity(
            getattr(project_manager, "engine", None), settings)
    settings = get_voice_speech_plan(
        {"tts": settings}, _resolve_adapter_language_safe(adapter_dir, entry))["synthesis_settings"]
    stored_evaluation = stored_evaluation if isinstance(stored_evaluation, dict) else {}
    serving_error = get_evaluation_serving_identity_error(
        stored_evaluation, serving_identity)
    if not stored_evaluation:
        serving_error = "evaluation evidence is unavailable"
    elif stored_evaluation.get("synthesis_settings") != settings:
        serving_error = (get_changed_language_reason(stored_evaluation, settings)
                         or "evaluation synthesis settings have changed")
    metrics = recommendation.get("candidate_metrics") or {}
    metrics = metrics if isinstance(metrics, dict) else {}
    evaluated_candidates = [candidate_id for candidate_id, candidate_metrics in metrics.items()
                            if candidate_id != "production"
                            and isinstance(candidate_metrics, dict)
                            and candidate_metrics.get("status") != "skipped_duplicate"]
    duplicate_ids = {item.get("id") for item in skipped
                     if isinstance(item, dict) and isinstance(item.get("id"), str) and item.get("id")}
    stored_duplicates = recommendation.get("duplicate_candidates") or []
    stored_duplicates = stored_duplicates if isinstance(stored_duplicates, list) else []
    cleanup = recommendation.get("cleanup") or {}
    cleanup = cleanup if isinstance(cleanup, dict) else {}
    duplicate_ids.update(item.get("id") for item in stored_duplicates
                         if isinstance(item, dict) and isinstance(item.get("id"), str) and item.get("id"))
    recommended = evaluation.get("recommended_candidate")
    if promotion.get("status") == "promoted":
        state = "promoted"
    elif promotion.get("status") == "rolled_back":
        state = "rolled_back"
    elif recommended and recommended != "production":
        state = "candidate_recommended"
    elif recommended == "production" and evaluation.get("status") in ("pass", "warning"):
        state = "production_recommended"
    elif retained or skipped:
        state = "awaiting_evaluation"
    else:
        state = "no_candidates"
    return {
        "state": state,
        "evidence_state": "historical" if serving_error else "mode_matched",
        "evidence_reason": serving_error or ("Observed serving mode matches; "
                                             "comparison and promotion verify full evidence."),
        "evaluated_count": len(evaluated_candidates),
        "retained_count": len(retained),
        "duplicate_count": len(duplicate_ids),
        "recommended_candidate": recommended,
        "production_unchanged": state in (
            "candidate_recommended", "production_recommended", "awaiting_evaluation"),
        "promotion_status": promotion.get("status"),
        "cleanup_status": cleanup.get("status"),
    }


def _get_probe_comparison(result: dict, checkpoint_dir: str, url_prefix: str) -> dict:
    probes = {}
    for probe in result["probes"]:
        probe_id = probe.get("id") if isinstance(probe, dict) else None
        audio_file = probe.get("audio_file", "") if isinstance(probe, dict) else ""
        if not isinstance(probe_id, str) or not probe_id or probe_id in probes:
            raise HTTPException(status_code=409, detail="Evaluation probe identities are invalid")
        audio_path = _safe_subpath(checkpoint_dir, audio_file) if isinstance(audio_file, str) and audio_file else ""
        if not audio_path or not os.path.isfile(audio_path):
            raise HTTPException(status_code=409, detail=f"Evaluation audio is missing: {probe_id}")
        probes[probe_id] = {
            "id": probe_id,
            "text": probe.get("text", ""),
            "seed": probe.get("seed"),
            "audio_url": f"{url_prefix}/{quote(audio_file, safe='')}",
            "metrics": probe.get("metrics", {}),
            "warnings": probe.get("warnings", []),
        }
    return probes


def _load_candidate_comparison_full(adapter_id: str, models_dir: str,
                                    manifest_path: str) -> tuple:
    with lock_adapter_naming(models_dir, manifest_path):
        _require_cli_publication_recovered(models_dir)
        adapter_dir = _get_user_adapter_path_locked(models_dir, adapter_id)
        return _load_candidate_comparison_full_locked(os.path.basename(adapter_dir), models_dir, manifest_path)


def _load_candidate_comparison_full_locked(adapter_id: str, models_dir: str,
                                    manifest_path: str, promotion_observation=None) -> tuple:
    """Comparison payload plus the two integrity-checked evaluation results.

    Single loader shared by the advisory comparison endpoint and the human-review
    session builder so the evidence is loaded and validated in exactly one place.
    """
    adapter_dir = _safe_subpath(models_dir, adapter_id)
    if _get_checkpoint_swap_journal(adapter_dir):
        raise HTTPException(status_code=409, detail="Checkpoint recovery is required first")
    entry = next((item for item in _get_lora_models_manifest_locked(models_dir, manifest_path)
                  if item.get("id") == adapter_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Adapter not found")
    evaluation = entry.get("evaluation")
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    candidate_id = evaluation.get("recommended_candidate")
    retained = entry.get("evaluation_candidates") or []
    _validate_retained_candidates(retained)
    if (not isinstance(candidate_id, str) or not candidate_id or candidate_id == "production"
            or not any(item.get("id") == candidate_id for item in retained)):
        raise HTTPException(status_code=409, detail="No retained candidate is available to compare")
    _validate_candidate_name(candidate_id)
    candidate_dir = _safe_subpath(os.path.join(adapter_dir, "candidates"), candidate_id)
    production_result = _load_comparison_evaluation(
        os.path.join(adapter_dir, "evaluation.json"))
    candidate_result = _load_comparison_evaluation(
        os.path.join(candidate_dir, "evaluation.json"))
    base_config = _load_lora_app_config_http(CONFIG_PATH)
    synthesis_settings = get_voice_speech_plan(
        base_config, _resolve_adapter_language_safe(adapter_dir, entry))["synthesis_settings"]
    for result, checkpoint_dir in ((production_result, adapter_dir),
                                   (candidate_result, candidate_dir)):
        try:
            evidence_error = get_evidence_error(result, checkpoint_dir,
                                               expected_synthesis_settings=synthesis_settings)
        except (OSError, ValueError):
            evidence_error = "evaluation integrity evidence could not be verified"
        if evidence_error:
            raise HTTPException(status_code=409, detail=evidence_error)
    adapter_url = quote(adapter_id, safe="")
    candidate_url = quote(candidate_id, safe="")
    production_probes = _get_probe_comparison(
        production_result, adapter_dir, f"/lora_models/{adapter_url}")
    candidate_probes = _get_probe_comparison(
        candidate_result, candidate_dir,
        f"/lora_models/{adapter_url}/candidates/{candidate_url}")
    if production_probes.keys() != candidate_probes.keys():
        raise HTTPException(status_code=409, detail="Production and candidate probes do not match")
    pairs = []
    for probe_id, production_probe in production_probes.items():
        candidate_probe = candidate_probes[probe_id]
        if (production_probe["text"], production_probe["seed"]) != (
                candidate_probe["text"], candidate_probe["seed"]):
            raise HTTPException(status_code=409, detail=f"Probe evidence is not comparable: {probe_id}")
        pairs.append({"id": probe_id, "text": production_probe["text"],
                      "seed": production_probe["seed"],
                      "production": production_probe, "candidate": candidate_probe})
    if (production_result["evidence"]["evaluation_spec_sha256"] !=
            candidate_result["evidence"]["evaluation_spec_sha256"]):
        raise HTTPException(status_code=409, detail="Production and candidate evaluation specifications do not match")
    recommendation = production_result.get("candidate_recommendation")
    if not isinstance(recommendation, dict):
        recommendation = {}
    # The app's engine keeps the app's language; the evaluation used the voice's own.
    serving_identity = _get_promotion_serving_identity(
        get_tts_model_settings(base_config), promotion_observation)
    serving_error = next((error for result in (production_result, candidate_result)
        if (error := get_evaluation_serving_identity_error(result, serving_identity))), None)
    comparison = {
        "adapter_id": adapter_id,
        "evidence_state": "historical" if serving_error else "current",
        "evidence_reason": serving_error or "Observed serving mode matches both evaluations.",
        "candidate_id": candidate_id,
        "advisory_only": True,
        "reason": recommendation.get("reason", ""),
        "ranking": recommendation.get("ranking", []),
        "probe_pairs": pairs,
    }
    return comparison, production_result, candidate_result


def _get_lora_candidate_comparison(adapter_id: str, models_dir: str,
                                   manifest_path: str) -> dict:
    comparison, _production, _candidate = _load_candidate_comparison_full(
        adapter_id, models_dir, manifest_path)
    return comparison


def _get_checkpoint_swap_journal(adapter_dir: str) -> dict | None:
    path = os.path.join(adapter_dir, CHECKPOINT_SWAP_JOURNAL)
    try:
        journal = _load_regular_json(path)
        if (not isinstance(journal, dict)
                or not isinstance(journal.get("operation"), str) or not journal["operation"]):
            return {"operation": "unknown"}
        return journal
    except FileNotFoundError:
        native_journal = get_adapter_checkpoint_journal(adapter_dir)
        if os.path.lexists(native_journal):
            return {"operation": "checkpoint_generation", "native_generation": True}
        return None
    except (OSError, ValueError, RecursionError):
        return {"operation": "unknown"}


def list_adapters_needing_recovery(models_dir: str, manifest_path: str) -> list[dict]:
    """Return user adapters with a pending checkpoint-swap journal.

    Single source of truth for "recovery required" over user adapters so the
    Voice Lab health dashboard and any other caller don't re-derive the check.
    """
    pending = []
    for entry in _read_lora_catalog_http(
        lambda: get_adapter_manifest_rows(models_dir, manifest_path, _load_manifest)
    ):
        if entry.get("builtin"):
            continue
        adapter_id = entry.get("id")
        if not isinstance(adapter_id, str) or not adapter_id:
            continue
        with lock_adapter_naming(models_dir, manifest_path):
            adapter_dir, _ = get_lora_adapter_location_locked(adapter_id, False, models_dir)
            journal = _get_checkpoint_swap_journal(adapter_dir)
        if journal:
            pending.append({"adapter_id": adapter_id,
                            "operation": journal.get("operation", "unknown")})
    return pending


def _recover_checkpoint_swap(adapter_id: str, models_dir: str,
                             manifest_path: str) -> dict:
    with lock_adapter_naming(models_dir, manifest_path):
        adapter_dir = _get_user_adapter_path_locked(models_dir, adapter_id)
        adapter_id = os.path.basename(adapter_dir)
        if os.path.lexists(get_adapter_checkpoint_journal(adapter_dir)):
            _require_cli_publication_recovered(models_dir, get_adapter_checkpoint_journal(adapter_dir))
            recover_adapter_checkpoint_locked(adapter_dir)
            if not os.path.lexists(os.path.join(adapter_dir, CHECKPOINT_SWAP_JOURNAL)):
                return {"status": "recovered", "operation": "checkpoint_generation"}
        journal = _get_checkpoint_swap_journal(adapter_dir)
        _require_cli_publication_recovered(models_dir)
        if not journal:
            raise HTTPException(status_code=409, detail="No checkpoint recovery is pending")
        relative_recovery = journal.get("recovery_dir", "")
        previous_entry = journal.get("manifest_entry")
        if (not _is_stored_path_name(relative_recovery)
                or not isinstance(previous_entry, dict) or previous_entry.get("id") != adapter_id
                or not os.path.isdir(_safe_subpath(adapter_dir, relative_recovery))):
            raise HTTPException(status_code=409, detail="Checkpoint recovery journal is invalid")
        manifest = _get_lora_models_manifest_locked(models_dir, manifest_path)
        entry_index = next((index for index, item in enumerate(manifest)
                            if item.get("id") == adapter_id), None)
        if entry_index is None:
            raise HTTPException(status_code=409, detail="Adapter manifest entry is missing")
        if os.path.realpath(manifest_path) != os.path.realpath(os.path.join(models_dir, "manifest.json")):
            raise ValueError("Checkpoint publication requires the family manifest")
        def stage_legacy_recovery(stage):
            staged_recovery = _safe_subpath(stage, relative_recovery)
            _copy_promotion_files(staged_recovery, stage)
            shutil.rmtree(os.path.join(stage, ".checkpoint_swap_staging"), ignore_errors=True)
            os.remove(os.path.join(stage, CHECKPOINT_SWAP_JOURNAL))
            if not journal.get("keep_recovery", True):
                shutil.rmtree(staged_recovery)
        manifest[entry_index] = previous_entry
        apply_adapter_checkpoint_locked(adapter_dir, stage_legacy_recovery, manifest_entries=manifest)
    return {"status": "recovered", "operation": journal.get("operation", "unknown")}


def _validate_retained_candidates(retained):
    if not isinstance(retained, list) or any(not isinstance(candidate, dict) for candidate in retained):
        raise HTTPException(status_code=409, detail="Retained candidate records are invalid")


def _validate_candidate_name(candidate_id):
    try:
        validate_adapter_name(candidate_id)
    except ValueError as error:
        raise HTTPException(status_code=409, detail="Recommended candidate identity is invalid") from error


def _get_promotion_serving_identity(synthesis_settings, observation):
    engine = getattr(project_manager, "engine", None)
    if observation is None:
        return get_engine_lora_serving_identity(engine, synthesis_settings)
    if engine is not observation["engine"] or synthesis_settings != observation["settings"]:
        return None
    try:
        if engine.get_model_settings() != synthesis_settings:
            return None
    except Exception:
        return None
    return observation["identity"]


def _require_current_candidate_evidence(adapter_id, models_dir, manifest_path, promotion_observation=None):
    comparison, _production, _candidate = _load_candidate_comparison_full_locked(
        adapter_id, models_dir, manifest_path, promotion_observation=promotion_observation)
    if comparison["evidence_state"] != "current":
        raise HTTPException(status_code=409, detail=(
            "Evaluation is historical; generate a LoRA test line in this app and refresh the model list. "
            "Re-evaluate only if the observed mode or settings differ from the report: "
            + comparison["evidence_reason"]))


def _promote_lora_candidate(adapter_id: str, models_dir: str,
                            manifest_path: str, expected_candidate_id: Optional[str] = None,
                            *, promotion_observation=None) -> dict:
    with lock_adapter_naming(models_dir, manifest_path):
        adapter_dir = _get_user_adapter_path_locked(models_dir, adapter_id)
        adapter_id = os.path.basename(adapter_dir)
        _require_cli_publication_recovered(models_dir)
        manifest = _get_lora_models_manifest_locked(models_dir, manifest_path)
        entry = next((item for item in manifest if item.get("id") == adapter_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail="Adapter not found")
        evaluation = entry.get("evaluation")
        evaluation = evaluation if isinstance(evaluation, dict) else {}
        recommended = evaluation.get("recommended_candidate")
        if expected_candidate_id is not None and recommended != expected_candidate_id:
            raise HTTPException(status_code=409,
                                detail="The recommended candidate changed; refresh and confirm it again")
        if not isinstance(recommended, str) or not recommended or recommended == "production":
            raise HTTPException(status_code=409, detail="No retained candidate is recommended")
        _validate_candidate_name(recommended)
        retained = entry.get("evaluation_candidates") or []
        _validate_retained_candidates(retained)
        if is_link_or_junction(os.path.join(adapter_dir, "candidates", recommended)):
            raise HTTPException(status_code=409, detail="Recommended candidate cannot be a symlink")
        candidate_dir = _safe_subpath(os.path.join(adapter_dir, "candidates"), recommended)
        if not os.path.isdir(candidate_dir):
            raise HTTPException(status_code=409, detail="Recommended candidate is no longer available")
        _require_current_candidate_evidence(
            adapter_id, models_dir, manifest_path, promotion_observation=promotion_observation)

        promotion_id = f"{int(time.time())}-{recommended}"
        backup_dir = os.path.join(adapter_dir, "promotion_backups", promotion_id)
        if _get_checkpoint_swap_journal(adapter_dir):
            raise HTTPException(status_code=409, detail="Checkpoint recovery is required first")
        if os.path.realpath(manifest_path) != os.path.realpath(os.path.join(models_dir, "manifest.json")):
            raise ValueError("Checkpoint publication requires the family manifest")
        def stage_promotion(stage):
            _copy_promotion_files(stage, os.path.join(stage, "promotion_backups", promotion_id))
            _copy_promotion_files(os.path.join(stage, "candidates", recommended), stage)

        entry["evaluation_candidates"] = [candidate for candidate in retained
                                          if candidate.get("id") != recommended]
        entry["evaluation"]["recommended_candidate"] = "production"
        entry["promotion"] = {
            "status": "promoted", "candidate": recommended,
            "backup_id": promotion_id, "promoted_at": time.time(),
        }
        apply_adapter_checkpoint_locked(adapter_dir, stage_promotion, manifest_entries=manifest)
        try:
            shutil.rmtree(candidate_dir)
        except OSError as exc:
            logger.warning("LoRA promotion committed; candidate cleanup failed for %s: %s",
                           candidate_dir, exc)
        try:
            _prune_promotion_backups(adapter_dir, promotion_id)
        except OSError as exc:
            logger.warning("LoRA promotion committed; backup cleanup failed for %s: %s",
                           adapter_dir, exc)
    return entry["promotion"]


def _rollback_lora_promotion(adapter_id: str, models_dir: str,
                             manifest_path: str) -> dict:
    with lock_adapter_naming(models_dir, manifest_path):
        adapter_dir = _get_user_adapter_path_locked(models_dir, adapter_id)
        adapter_id = os.path.basename(adapter_dir)
        _require_cli_publication_recovered(models_dir)
        manifest = _get_lora_models_manifest_locked(models_dir, manifest_path)
        entry = next((item for item in manifest if item.get("id") == adapter_id), None)
        promotion = entry.get("promotion") if isinstance(entry, dict) else None
        backup_id = promotion.get("backup_id") if isinstance(promotion, dict) else None
        if (not isinstance(promotion, dict) or promotion.get("status") != "promoted"
                or not _is_stored_path_name(backup_id)):
            raise HTTPException(status_code=409, detail="No promotion is available to roll back")
        backup_dir = _safe_subpath(os.path.join(adapter_dir, "promotion_backups"), backup_id)
        if _get_checkpoint_swap_journal(adapter_dir):
            raise HTTPException(status_code=409, detail="Checkpoint recovery is required first")
        if os.path.realpath(manifest_path) != os.path.realpath(os.path.join(models_dir, "manifest.json")):
            raise ValueError("Checkpoint publication requires the family manifest")
        def stage_rollback(stage):
            _copy_promotion_files(os.path.join(stage, "promotion_backups", retained_backup_id), stage)
        retained_backup_id = promotion["backup_id"]
        promotion["status"] = "rolled_back"
        promotion["rolled_back_at"] = time.time()
        promotion["backup_id"] = None
        promotion["backup_deleted_at"] = time.time()
        apply_adapter_checkpoint_locked(adapter_dir, stage_rollback, manifest_entries=manifest)
        shutil.rmtree(backup_dir, ignore_errors=True)
    return promotion


## ── LoRA Training ──────────────────────────────────────────────


def _extract_lora_dataset_archive(archive_path, dataset_dir):
    """Perform potentially multi-gigabyte extraction outside the event loop."""
    os.makedirs(dataset_dir, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            _safe_extractall(archive, dataset_dir)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, zlib.error, lzma.LZMAError, RuntimeError) as error:
        raise ValueError("Invalid or corrupted ZIP archive") from error
    except OSError as error:
        if error.errno is not None:  # a disk or permission fault, not the archive
            raise
        raise ValueError("Invalid or corrupted ZIP archive") from error  # damaged bzip2 data

@router.post("/api/lora/upload_dataset")
async def lora_upload_dataset(file: UploadFile = File(...)):
    """Upload a ZIP containing WAV files and metadata.jsonl."""
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="File must be a .zip archive")

    # Derive dataset name from ZIP filename
    base_name = os.path.splitext(file.filename)[0]
    dataset_name = secure_filename(base_name)
    if not dataset_name:
        raise HTTPException(status_code=400, detail="Invalid dataset name from filename")

    os.makedirs(LORA_DATASETS_DIR, exist_ok=True)
    # Save ZIP temporarily, then extract
    tmp_path = os.path.join(LORA_DATASETS_DIR, f"_tmp_{dataset_name}_{uuid.uuid4().hex}.zip")
    worker_owns_upload = False
    try:
        await _save_upload_limited(file, tmp_path, 4 * 1024**3)

        def _prepare_dataset_upload(dataset_dir):
            try:
                _extract_lora_dataset_archive(tmp_path, dataset_dir)
                # Check for metadata.jsonl (may be inside a subdirectory)
                metadata_path = os.path.join(dataset_dir, "metadata.jsonl")
                if not os.path.exists(metadata_path):
                    # Check one level deep
                    for entry in os.listdir(dataset_dir):
                        candidate = os.path.join(dataset_dir, entry, "metadata.jsonl")
                        if os.path.isdir(os.path.join(dataset_dir, entry)) and os.path.exists(candidate):
                            if not os.path.isfile(candidate):
                                raise HTTPException(status_code=400, detail="metadata.jsonl must be a regular file")
                            # Refuse ambiguous archive members before moving any contents.
                            nested = os.path.join(dataset_dir, entry)
                            items = os.listdir(nested)
                            conflicts = [item for item in items
                                         if os.path.lexists(os.path.join(dataset_dir, item))]
                            if conflicts:
                                raise HTTPException(status_code=400, detail=
                                                    "Nested dataset conflicts with root members: " + ", ".join(sorted(conflicts)))
                            for item in items:
                                shutil.move(os.path.join(nested, item), os.path.join(dataset_dir, item))
                            os.rmdir(nested)
                            metadata_path = os.path.join(dataset_dir, "metadata.jsonl")
                            break

                if not os.path.isfile(metadata_path):
                    raise HTTPException(status_code=400, detail="ZIP must contain metadata.jsonl as a regular file")

                # Validate all rows before accepting any usable sample. Keep the
                # submitted metadata verbatim for the standalone training reader.
                try:
                    entries = get_dataset_metadata(metadata_path)
                except (OSError, RecursionError) as error:
                    raise ValueError("metadata.jsonl could not be read") from error
                for entry in entries:
                    audio_rel = entry.get("audio_filepath") or entry.get("audio", "")
                    if not _is_stored_path_name(audio_rel):
                        raise ValueError("Invalid audio filepath in metadata.jsonl")
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            sample_count = len(entries)
            valid_sample_count = 0
            missing_audio = []
            for entry in entries:
                audio_rel = entry.get("audio_filepath") or entry.get("audio", "")
                audio_path = os.path.realpath(os.path.join(dataset_dir, audio_rel))
                if not is_path_inside(audio_path, dataset_dir) or not os.path.isfile(audio_path):
                    missing_audio.append(audio_rel)
                else:
                    try:
                        require_dataset_wav(audio_path)
                    except ValueError as error:
                        raise HTTPException(status_code=400, detail=f"Invalid training WAV {audio_rel}: {error}") from error
                    valid_sample_count += 1

            wav_count = sum(1 for f in os.listdir(dataset_dir) if f.lower().endswith(".wav"))
            ref_wav = os.path.exists(os.path.join(dataset_dir, "ref.wav"))
            ref_text = os.path.exists(os.path.join(dataset_dir, "ref_text.txt"))

            logger.info(
                f"LoRA dataset '{dataset_name}': {sample_count} metadata entries, "
                f"{wav_count} WAV files, ref.wav={'yes' if ref_wav else 'MISSING'}, "
                f"ref_text.txt={'yes' if ref_text else 'missing'}"
            )
            if missing_audio:
                logger.warning(
                    f"LoRA dataset '{dataset_name}': {len(missing_audio)} audio file(s) in "
                    f"metadata.jsonl not found in ZIP: {missing_audio[:5]}"
                    f"{'  (+more)' if len(missing_audio) > 5 else ''}"
                )
            else:
                logger.info(f"LoRA dataset '{dataset_name}': all {sample_count} audio files present in ZIP")
            if valid_sample_count == 0:
                raise HTTPException(status_code=400, detail="Dataset contains no usable training audio.")

            return {"status": "uploaded", "dataset_id": dataset_name,
                    "sample_count": valid_sample_count, "metadata_count": sample_count,
                    **_get_dataset_language_fields(entries)}

        def _publish_dataset_upload():
            try:
                with apply_dataset_publication(LORA_DATASETS_DIR, dataset_name) as dataset_dir:
                    result = _prepare_dataset_upload(dataset_dir)
                return result
            except FileExistsError as error:
                raise HTTPException(status_code=400, detail=f"Dataset '{dataset_name}' already exists") from error
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        worker_owns_upload = True
        return await asyncio.to_thread(_publish_dataset_upload)
    finally:
        if not worker_owns_upload and os.path.exists(tmp_path):
            os.remove(tmp_path)

@router.get("/api/lora/datasets")
async def lora_list_datasets():
    """List uploaded LoRA training datasets without blocking request handling."""
    return await asyncio.to_thread(get_lora_datasets)


def get_lora_datasets():
    """Read the complete dataset list in one filesystem worker."""
    datasets = []
    if not os.path.isdir(LORA_DATASETS_DIR):
        return datasets

    for name in sorted(os.listdir(LORA_DATASETS_DIR)):
        if name.startswith("."):
            continue
        dataset_dir = os.path.join(LORA_DATASETS_DIR, name)
        if not os.path.isdir(dataset_dir):
            continue
        metadata_path = os.path.join(dataset_dir, "metadata.jsonl")
        sample_count = 0
        metadata_is_link = is_link_or_junction(metadata_path)
        try:
            if not metadata_is_link:
                with _open_regular_text_file(metadata_path, encoding="utf-8") as f:
                    count = 0
                    for line in f:
                        if line.strip():
                            count += 1
                    sample_count = count
        except (OSError, ValueError):
            # Missing, vanished mid-listing, symlink, non-regular, or unreadable metadata.
            sample_count = 0
        if metadata_is_link:
            language_fields = {}
        else:
            try:
                language_fields = _get_dataset_language_fields(dataset_dir)
            except (OSError, ValueError, TypeError):
                language_fields = {}  # unreadable metadata; training reports the line
        datasets.append({"dataset_id": name, "sample_count": sample_count, **language_fields})
    return datasets

def _get_dataset_language_fields(source) -> dict:
    """What the Training tab shows about a dataset's language."""
    resolution = resolve_dataset_language(source)
    return {"language": resolution.dataset_language, "training_language": resolution.training_language,
            "language_source": resolution.source, "language_reason": resolution.reason,
            "language_candidates": list(resolution.candidates)}


def _get_training_language(request: LoraTrainingRequest, dataset_dir: str) -> str:
    """Return the trainer's --language, or refuse a dataset whose language only the user knows."""
    dataset = request.dataset_id
    try:
        language = resolve_dataset_language(dataset_dir, override=request.language).training_language
    except (OSError, ValueError, TypeError):
        # The trainer names the broken line; a chosen language does not depend on it.
        language = request.language
    if language is None:
        raise AppError(400, f"The language of dataset “{dataset}” is not known. "
                       "Choose the language and start the training again.",
                       key="error.lora.language_needed", values={"dataset": dataset})
    return language


def get_lora_dataset_path(dataset_id):
    """Dataset consumers cannot target private publication or lock directories."""
    dataset_dir = _safe_subpath(LORA_DATASETS_DIR, dataset_id)
    relative = os.path.relpath(dataset_dir, os.path.realpath(LORA_DATASETS_DIR))
    if relative.split(os.sep)[0].startswith("."):
        raise HTTPException(status_code=400, detail="Invalid dataset name")
    return dataset_dir


def _get_lora_delete_target(dataset_id: str) -> str:
    """Resolve and validate a LoRA dataset directory for deletion without following links."""
    if (
        not isinstance(dataset_id, str)
        or not dataset_id
        or "\x00" in dataset_id
        or "/" in dataset_id
        or "\\" in dataset_id
        or dataset_id.lstrip().startswith(".")
        or os.path.isabs(dataset_id)
        or ntpath.splitdrive(dataset_id)[0]
    ):
        _require_safe_filename("", "Invalid dataset name")
    base_real = os.path.realpath(LORA_DATASETS_DIR)
    raw_dir = os.path.normpath(os.path.join(base_real, dataset_id))
    if raw_dir == base_real or os.path.islink(raw_dir) or is_link_or_junction(raw_dir):
        _require_safe_filename("", "Invalid dataset name")
    dataset_dir = get_lora_dataset_path(dataset_id)
    relative = os.path.relpath(dataset_dir, base_real)
    parts = relative.split(os.sep)
    if (
        len(parts) != 1
        or parts[0].lstrip().startswith(".")
        or os.path.normcase(parts[0]) != os.path.normcase(dataset_id)
    ):
        _require_safe_filename("", "Invalid dataset name")
    return dataset_dir


@router.delete("/api/lora/datasets/{dataset_id}")
async def lora_delete_dataset(dataset_id: str):
    """Delete an uploaded dataset."""
    dataset_dir = _get_lora_delete_target(dataset_id)
    # Voice Lab also reads these datasets.  Claim atomically rather than only
    # inspecting this process's LoRA flag; foreign server leases count too.
    try:
        claim_id = claim_gpu_task("lora_training")
    except HTTPException as exc:
        if exc.status_code == 400:
            if isinstance(exc, AppError):
                raise get_app_error_with_status(exc, 409) from exc
            raise HTTPException(status_code=409, detail=exc.detail) from exc
        raise
    try:
        norm_dataset_dir = os.path.normpath(dataset_dir)
        if (
            os.path.normcase(os.path.realpath(LORA_DATASETS_DIR)) != os.path.normcase(os.path.dirname(norm_dataset_dir))
            or os.path.islink(dataset_dir)
            or is_link_or_junction(dataset_dir)
            or os.path.normcase(os.path.realpath(dataset_dir)) != os.path.normcase(norm_dataset_dir)
        ):
            _require_safe_filename("", "Invalid dataset name")
        if not os.path.isdir(dataset_dir):
            raise HTTPException(status_code=404, detail="Dataset not found")
        shutil.rmtree(dataset_dir)
    finally:
        release_gpu_task_claim("lora_training", claim_id)
    logger.info(f"LoRA dataset deleted: {dataset_id}")
    return {"status": "deleted", "dataset_id": dataset_id}

@router.post("/api/lora/train/cancel")
async def lora_cancel_training():
    """Cancel a running LoRA training subprocess (it holds the global GPU lock for
    hours, so without this the only way to stop it was killing the whole server)."""
    return _cancel_task("lora_training",
                        "No LoRA training is currently running.",
                        "LoRA training already exited.")


@router.post("/api/lora/train")
async def lora_start_training(request: LoraTrainingRequest, background_tasks: BackgroundTasks):
    """Start LoRA training as a subprocess."""
    check_global_gpu_lock("lora_training")

    # Validate dataset exists
    dataset_dir = get_lora_dataset_path(request.dataset_id)
    if not os.path.isdir(dataset_dir):
        raise HTTPException(status_code=400, detail=f"Dataset '{request.dataset_id}' not found")
    training_language = await asyncio.to_thread(_get_training_language, request, dataset_dir)

    # Build output directory
    safe_name = _require_safe_filename(request.name, "Invalid adapter name")

    adapter_id = get_unique_id(safe_name)
    output_dir = os.path.join(LORA_MODELS_DIR, adapter_id)
    os.makedirs(LORA_MODELS_DIR, exist_ok=True)
    try:
        with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
            _require_cli_publication_recovered(LORA_MODELS_DIR)
            _run_lora_catalog_read(lambda: validate_adapter_registration_id_locked(
                LORA_MODELS_DIR, adapter_id, _load_manifest(LORA_MODELS_MANIFEST)))
            # Reserve the physical destination before a naming writer can claim it.
            try:
                os.mkdir(output_dir)
            except FileExistsError as error:
                raise ValueError("Adapter output directory already exists") from error
    except (ValueError, FileExistsError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    # Log dataset details and effective settings before training
    try:
        meta_path = os.path.join(dataset_dir, "metadata.jsonl")
        with _open_regular_text_file(meta_path, encoding="utf-8") as metadata_file:
            dataset_sample_count = sum(1 for line in metadata_file if line.strip())
        total_passes = dataset_sample_count * request.epochs
        alpha_r = request.lora_alpha / request.lora_r
        logger.info(
            f"LoRA training '{request.name}': dataset='{request.dataset_id}' "
            f"samples={dataset_sample_count}, epochs={request.epochs}, "
            f"total_passes={total_passes}, lr={request.lr:.2e}, "
            f"r={request.lora_r}, alpha={request.lora_alpha} (scale={alpha_r:.1f}x), "
            f"grad_accum={request.gradient_accumulation_steps}, language={training_language}"
        )
    except (OSError, ValueError, ZeroDivisionError):
        pass
    if project_manager.engine is not None:
        logger.info("Unloading TTS engine for LoRA training...")
        project_manager.engine = None
        gc.collect()

    # Build subprocess command
    command = [
        sys.executable, "-u", "train_lora.py",
        "--data_dir", dataset_dir,
        "--output_dir", output_dir,
        "--epochs", str(request.epochs),
        "--lr", str(request.lr),
        "--batch_size", str(request.batch_size),
        "--lora_r", str(request.lora_r),
        "--lora_alpha", str(request.lora_alpha),
        "--gradient_accumulation_steps", str(request.gradient_accumulation_steps),
        "--language", training_language,
    ]

    def on_training_complete():
        """After training subprocess finishes, update manifest if adapter was saved."""
        state = process_state["lora_training"]
        state.update(status="running", error=None)
        return_code = run_process(command, "lora_training")
        if return_code != 0 or process_state["lora_training"].get("cancel"):
            state["status"] = "cancelled" if state.get("cancel") else "failed"
            logger.warning("LoRA training did not complete successfully; adapter not registered: %s", adapter_id)
            return

        state["status"] = "registering"
        state["logs"].append("Registering the trained adapter in the library...")

        # Check if training produced an adapter
        if os.path.isdir(output_dir) and os.path.exists(os.path.join(output_dir, "training_meta.json")):
            try:
                meta = _load_regular_json(os.path.join(output_dir, "training_meta.json"))
                if not isinstance(meta, dict):
                    raise ValueError("training_meta.json must contain a JSON object")

                with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
                    _require_cli_publication_recovered(LORA_MODELS_DIR)
                    manifest = _load_manifest(LORA_MODELS_MANIFEST)
                    validate_adapter_registration_id_locked(LORA_MODELS_DIR, adapter_id, manifest)
                    manifest_entry = {
                        "id": adapter_id,
                        "name": request.name,
                        "dataset_id": request.dataset_id,
                        "epochs": meta.get("epochs", request.epochs),
                        "final_loss": meta.get("final_loss"),
                        "sample_count": meta.get("num_samples"),
                        "lora_r": meta.get("lora_r"),
                        "lr": meta.get("lr"),
                        "language": meta.get("language", training_language),
                        "checkpoint_sha256": meta.get("checkpoint_sha256"),
                        "evaluation_candidates": meta.get("evaluation_candidates", []),
                        "evaluation_candidate_skips": meta.get(
                            "evaluation_candidate_skips", []),
                        "created": time.time(),
                    }
                    if meta.get("dataset_language"):
                        manifest_entry["dataset_language"] = meta["dataset_language"]
                    manifest.append(manifest_entry)
                    _save_manifest(LORA_MODELS_MANIFEST, manifest)
                logger.info(f"LoRA adapter registered: {adapter_id}")
                state["status"] = "done"
                state["logs"].append("Adapter registration completed successfully.")
            except Exception as e:
                logger.error(f"Failed to update LoRA manifest: {e}")
                state["status"] = "failed"
                state["error"] = "Adapter registration failed; trained files are retained. Resolve the library error before retrying registration."
                state["logs"].append("[ERROR] " + state["error"])
        else:
            state["status"] = "failed"
            state["error"] = "Training exited without the adapter metadata required for registration."
            state["logs"].append("[ERROR] " + state["error"])

    try:
        schedule_claimed_background_task(background_tasks, "lora_training", on_training_complete)
    except BaseException:
        # The claim was never owned: undo only the empty directory this request
        # reserved under the naming lock. rmdir (not rmtree) refuses to remove
        # anything a worker may have written there in the meantime.
        try:
            if os.path.isdir(output_dir):
                os.rmdir(output_dir)
        except OSError as cleanup_error:
            from review_startup import record_failure
            record_failure('lora_adapter_dir_cleanup_failed', cleanup_error,
                           task='lora_training', operation='remove_reserved_adapter_dir',
                           resource=output_dir)
        # Diagnostics are best-effort; the claim error is the caller's error.
        raise
    return {"status": "started", "adapter_id": adapter_id}

@router.get("/api/lora/models")
async def lora_list_models():
    """List all LoRA adapters without blocking request handling."""
    return await asyncio.to_thread(ensure_lora_models)


def ensure_lora_models():
    """Read adapter metadata and recover review histories in one worker."""
    user_models, favorites = _read_lora_catalog_http(lambda: (
        get_adapter_manifest_rows(LORA_MODELS_DIR, LORA_MODELS_MANIFEST, _load_manifest),
        get_resolved_adapter_ids(LORA_MODELS_DIR, _load_voice_library().get("favorites") or []),
    ))
    raw_models = _load_builtin_lora_manifest() + user_models
    models = []
    synthesis_settings = get_tts_model_settings(_load_lora_app_config_http(CONFIG_PATH))
    serving_identity = get_engine_lora_serving_identity(
        getattr(project_manager, "engine", None), synthesis_settings)
    for m in raw_models:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"]:
            continue
        m["favorite"] = m["id"] in favorites
        is_builtin = m.get("builtin", False)
        is_downloaded = m.get("downloaded", True)  # user-trained are always downloaded

        if not is_downloaded:
            m["preview_audio_url"] = None
            models.append(m)
            continue

        if is_builtin:
            adapter_dir, url_prefix = get_lora_adapter_location_locked(m["id"], True)
            preview_name = _get_lora_preview_file_name(_resolve_adapter_language_safe(adapter_dir, m))
            preview_path = os.path.join(adapter_dir, preview_name)
            m["preview_audio_url"] = f"{url_prefix}/{preview_name}" if os.path.exists(preview_path) else None
            m["checkpoint_swap"] = None
        else:
            with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
                adapter_dir, url_prefix = get_lora_adapter_location_locked(m["id"], False)
                voice = _resolve_adapter_language_safe(adapter_dir, m)
                m["language"], m["dataset_language"] = voice.training_language, voice.dataset_language
                preview_name = _get_lora_preview_file_name(voice)
                preview_path = os.path.join(adapter_dir, preview_name)
                m["preview_audio_url"] = f"{url_prefix}/{preview_name}" if os.path.exists(preview_path) else None
                journal = _get_checkpoint_swap_journal(adapter_dir)
                m["checkpoint_swap"] = ({"status": "recovery_required",
                                          "operation": journal.get("operation", "unknown")}
                                        if journal else None)
                m["candidate_summary"] = _get_candidate_summary(
                    m, adapter_dir, synthesis_settings, serving_identity)

            # Human-review tally, kept separate from the automated recommendation.
            try:
                reviews = ensure_lora_review_history(m['id'])
                valid_reviews = [
                    r for r in reviews
                    if isinstance(r, dict) and (
                        r.get("human") is None or (
                            isinstance(r.get("human"), dict)
                            and (r["human"].get("choice_role") is None
                                 or isinstance(r["human"].get("choice_role"), str))
                        )
                    )
                ]
                m["review_summary"] = evaluation_reviews.get_review_summary(valid_reviews)
            except evaluation_reviews.ReviewError as error:
                logger.warning("Could not summarize review history for %s: %s", m["id"], type(error).__name__)
                m["review_summary"] = evaluation_reviews.get_review_summary([])
        models.append(m)
    return models


@router.get("/api/lora/backups")
async def lora_list_backups():
    """Report rollback-backup storage and host free-space pressure."""
    return await asyncio.to_thread(
        _get_lora_backup_status, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)


@router.get("/api/lora/models/{adapter_id}/comparison")
async def lora_get_candidate_comparison(adapter_id: str):
    """Return validated, paired evaluation audio for a retained candidate."""
    return await asyncio.to_thread(
        _get_lora_candidate_comparison, adapter_id,
        LORA_MODELS_DIR, LORA_MODELS_MANIFEST)


class ReviewSubmitRequest(BaseModel):
    choice: str = Field(pattern="^(?:" + "|".join(re.escape(choice) for choice in evaluation_reviews.VALID_CHOICES) + ")$")
    rating: int | None = Field(default=None, ge=evaluation_reviews.MIN_RATING, le=evaluation_reviews.MAX_RATING)
    notes: str = Field(default="", max_length=evaluation_reviews.MAX_NOTE_CHARS)

    @field_validator("rating", mode="before")
    @classmethod
    def validate_rating(cls, value):
        try:
            return evaluation_reviews._clean_rating(value)
        except evaluation_reviews.ReviewError as exc:
            raise ValueError(str(exc)) from exc


def _current_evidence_fingerprint(adapter_id: str) -> dict:
    """Re-load + integrity-check both sides, returning their evidence fingerprint.

    Raises the same 409s as the comparison endpoint when evidence is missing or
    no longer matches on disk (checkpoint retrained/promoted/rolled back).
    """
    _comparison, production_result, candidate_result = _load_candidate_comparison_full(
        adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    return evaluation_reviews.evidence_fingerprint(production_result, candidate_result)


def _role_audio_paths(result: dict, checkpoint_dir: str) -> dict:
    """probe_id -> real audio path for one side's evaluation result."""
    return {probe.get("id"): os.path.join(checkpoint_dir, probe.get("audio_file", ""))
            for probe in result.get("probes", []) if probe.get("id")}


def _open_review_session(adapter_id: str) -> dict:
    comparison, production_result, candidate_result = _load_candidate_comparison_full(
        adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    fingerprint = evaluation_reviews.evidence_fingerprint(production_result, candidate_result)
    adapter_dir = _safe_subpath(LORA_MODELS_DIR, comparison['adapter_id'])
    candidate_dir = _safe_subpath(
        os.path.join(adapter_dir, "candidates"), comparison["candidate_id"])
    audio_paths_by_role = {
        "production": _role_audio_paths(production_result, adapter_dir),
        "candidate": _role_audio_paths(candidate_result, candidate_dir),
    }
    try:
        session = evaluation_reviews.create_session(
            EVALUATION_REVIEWS_DIR, adapter_id, comparison["candidate_id"],
            fingerprint, comparison["probe_pairs"], audio_paths_by_role,
            build={"short_revision": get_runtime_info(ROOT_DIR).get("short_revision")},
            automated_recommended=comparison["candidate_id"])
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    # Attach identity-neutral proxy URLs. The candidate's real URL contains
    # "/candidates/", so serving raw URLs would break blindness — stream via a
    # session/label-scoped endpoint that resolves the side server-side.
    adapter_q = quote(adapter_id, safe="")
    session_q = quote(session["session_id"], safe="")
    base = f"/api/lora/models/{adapter_q}/review/session/{session_q}/audio"
    for pair in session["pairs"]:
        probe_q = quote(str(pair["id"]), safe="")
        pair["A"] = {"audio_url": f"{base}/A/{probe_q}"}
        pair["B"] = {"audio_url": f"{base}/B/{probe_q}"}
    return session


class _ReviewAudioSnapshotResponse(FileResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass


def _serve_review_audio(adapter_id: str, session_id: str, label: str, probe_id: str):
    if label not in ("A", "B"):
        raise HTTPException(status_code=404, detail="Unknown sample")
    try:
        path = evaluation_reviews.get_session_audio_path(
            EVALUATION_REVIEWS_DIR, session_id, label, probe_id, adapter_id=adapter_id)
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if not is_path_inside(path, LORA_MODELS_DIR):
        raise HTTPException(status_code=404, detail="Audio not found")
    try:
        _resolved, audio = get_adapter_asset_snapshot(path, recording=True)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=404, detail="Audio not found") from error
    # Stream a captured file so later renames cannot invalidate the response.
    descriptor, snapshot = tempfile.mkstemp(prefix='alexandria-review-', suffix='.wav')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(audio)
        return _ReviewAudioSnapshotResponse(snapshot, media_type='audio/wav')
    except BaseException:
        os.remove(snapshot)
        raise


def _submit_review_decision(adapter_id: str, session_id: str, req: "ReviewSubmitRequest") -> dict:
    current = _current_evidence_fingerprint(adapter_id)
    try:
        return evaluation_reviews.submit(
            EVALUATION_REVIEWS_DIR, adapter_id, session_id, req.choice, current,
            rating=req.rating, notes=req.notes)
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/api/lora/models/{adapter_id}/review/session")
async def lora_open_review_session(adapter_id: str):
    """Open a blind A/B human-review session (identities hidden until submit)."""
    return await asyncio.to_thread(_open_review_session, adapter_id)


@router.get("/api/lora/models/{adapter_id}/review/session/{session_id}/audio/{label}/{probe_id}")
async def lora_review_audio(adapter_id: str, session_id: str, label: str, probe_id: str):
    """Stream one blind sample (A/B) without revealing which side it is."""
    return await asyncio.to_thread(
        _serve_review_audio, adapter_id, session_id, label, probe_id)


@router.post("/api/lora/models/{adapter_id}/review/session/{session_id}")
async def lora_submit_review(adapter_id: str, session_id: str, request: ReviewSubmitRequest):
    """Record a human listening decision; rejects if evidence changed. Never promotes."""
    return await asyncio.to_thread(_submit_review_decision, adapter_id, session_id, request)


def _get_lora_review_identity_ids_locked(adapter_id):
    try:
        validate_adapter_name(adapter_id)
    except ValueError as error:
        raise evaluation_reviews.ReviewError('Invalid adapter id') from error
    try:
        return _run_lora_catalog_read(lambda: get_adapter_identity_ids_locked(LORA_MODELS_DIR, adapter_id))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def ensure_lora_review_history(adapter_id):
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_adapter_identity_read_recovered(LORA_MODELS_DIR)
        identities = _get_lora_review_identity_ids_locked(adapter_id)
        reviews = []
        for identity in identities:
            try:
                loaded = evaluation_reviews.list_reviews(EVALUATION_REVIEWS_DIR, identity)
            except RecursionError as error:
                raise evaluation_reviews.ReviewError("Review history could not be read") from error
            reviews.extend(item for item in loaded if isinstance(item, dict))
        if _has_excessive_nesting(reviews):
            raise evaluation_reviews.ReviewError("Review history could not be read")
        return sorted(
            reviews,
            key=lambda review: review.get('created_at') if isinstance(review.get('created_at'), str) else '',
            reverse=True,
        )[:evaluation_reviews.MAX_REVIEWS]


def apply_lora_review_cleanup(adapter_id):
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_adapter_identity_read_recovered(LORA_MODELS_DIR)
        identities = _get_lora_review_identity_ids_locked(adapter_id)
        results = []
        for identity in identities:
            try:
                results.append(evaluation_reviews.cleanup(EVALUATION_REVIEWS_DIR, identity))
            except (RecursionError, TypeError) as error:
                raise evaluation_reviews.ReviewError("Review history could not be read") from error
        return {key: sum(result[key] for result in results)
                for key in ('removed_count', 'freed_bytes')}


@router.get("/api/lora/models/{adapter_id}/reviews")
async def lora_list_reviews(adapter_id: str):
    """Return this adapter's bounded human-review history, newest first."""
    try:
        reviews = await asyncio.to_thread(
            ensure_lora_review_history, adapter_id)
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"reviews": reviews}


@router.post("/api/lora/models/{adapter_id}/reviews/cleanup")
async def lora_cleanup_reviews(adapter_id: str):
    """Delete this adapter's human-review history, reporting count and space freed."""
    try:
        return await asyncio.to_thread(
            apply_lora_review_cleanup, adapter_id)
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


class LoraPromotionRequest(BaseModel):
    expected_candidate_id: Optional[str] = Field(None, min_length=1)


@router.post("/api/lora/models/{adapter_id}/promote")
async def lora_promote_candidate(adapter_id: str, request: Optional[LoraPromotionRequest] = None):
    """Promote the evaluated recommendation while preserving production for rollback."""
    def capture_observation():
        settings = get_tts_model_settings(_load_lora_app_config_http(CONFIG_PATH))
        engine = getattr(project_manager, "engine", None)
        return {"engine": engine, "settings": copy.deepcopy(settings),
                "identity": get_engine_lora_serving_identity(engine, settings)}
    observation = await asyncio.to_thread(capture_observation)
    def apply_checkpoint_change():
        result = _promote_lora_candidate(
            adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST,
            expected_candidate_id=request.expected_candidate_id if request else None,
            promotion_observation=observation)
        project_manager.engine = None
        gc.collect()
        return result
    result = await run_claimed_task_worker("lora_training", apply_checkpoint_change)
    logger.info("LoRA candidate promoted: %s <- %s", adapter_id, result["candidate"])
    return {"status": "promoted", "adapter_id": adapter_id, "promotion": result}


@router.post("/api/lora/models/{adapter_id}/rollback-promotion")
async def lora_rollback_promotion(adapter_id: str):
    """Restore the production checkpoint preserved by the last promotion."""
    def apply_checkpoint_change():
        result = _rollback_lora_promotion(adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
        project_manager.engine = None
        gc.collect()
        return result
    result = await run_claimed_task_worker("lora_training", apply_checkpoint_change)
    logger.info("LoRA promotion rolled back: %s", adapter_id)
    return {"status": "rolled_back", "adapter_id": adapter_id, "promotion": result}


@router.post("/api/lora/models/{adapter_id}/recover-checkpoint-swap")
async def lora_recover_checkpoint_swap(adapter_id: str):
    """Restore production after a process interruption left a swap journal."""
    def apply_checkpoint_change():
        result = _recover_checkpoint_swap(adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
        project_manager.engine = None
        gc.collect()
        return result
    result = await run_claimed_task_worker("lora_training", apply_checkpoint_change)
    logger.warning("Recovered interrupted LoRA checkpoint swap: %s", adapter_id)
    return {"adapter_id": adapter_id, **result}


@router.delete("/api/lora/models/{adapter_id}/rollback-backup")
async def lora_delete_rollback_backup(adapter_id: str):
    """Delete the preserved production checkpoint after explicit confirmation."""
    result = await asyncio.to_thread(
        _delete_rollback_backup, adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    logger.warning("LoRA rollback backup deleted: %s", adapter_id)
    return result

@contextlib.contextmanager
def ensure_lora_reference_snapshot():
    """Hold book/library admissions and config locks through adapter deletion."""
    data_dir = os.path.dirname(VOICE_CONFIG_PATH)
    with contextlib.ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(data_dir))
            locks.enter_context(_lock_voice_library(VOICE_LIBRARY_PATH))
            locks.enter_context(ensure_saved_book_state(data_dir, SCRIPTS_DIR))
        paths = [VOICE_LIBRARY_PATH, VOICE_CONFIG_PATH]
        try:
            names = sorted(os.listdir(SCRIPTS_DIR))
        except OSError as error:
            logger.exception("Could not list saved books for LoRA adapter references in %s", SCRIPTS_DIR)
            raise AppError(409, "Could not check LoRA adapter references. Check the server log and try again.",
                           key="error.voice.lora_references_unavailable") from error
        paths.extend(os.path.join(SCRIPTS_DIR, name) for name in names
                     if name.endswith('.voice_config.json'))
        documents = {}
        for path in paths:
            if path != VOICE_LIBRARY_PATH:
                with translate_book_storage_errors():
                    locks.enter_context(file_lock(path))
            try:
                if os.path.islink(path):
                    raise ValueError('Reference file must not be a symlink')
                value = _load_regular_json(path)
                if not isinstance(value, dict):
                    raise ValueError('Reference file must contain an object')
                if path == VOICE_LIBRARY_PATH and not isinstance(value.get('favorites', []), list):
                    raise ValueError('Voice-library favorites must contain a list')
                documents[path] = value
            except FileNotFoundError:
                continue
            except (ValueError, OSError, RecursionError) as error:
                logger.exception("Could not check LoRA adapter references in %s", path)
                raise AppError(409, "Could not check LoRA adapter references. Check the server log and try again.",
                               key="error.voice.lora_references_unavailable") from error
        yield documents


def get_lora_reference_sources(documents, identities):
    """Find stored current/historical IDs, including nested versions and casts."""
    identities = {os.path.normcase(identity) for identity in identities}

    def is_referenced(value):
        if isinstance(value, dict):
            if value.get('type') != 'builtin_lora':
                identity = value.get('adapter_id')
                if isinstance(identity, str) and os.path.normcase(identity) in identities:
                    return True
                path = value.get('adapter_path')
                if isinstance(path, str):
                    components = path.replace('\\', '/').split('/')
                    if len(components) >= 2 and components[-2] == 'lora_models' and os.path.normcase(components[-1]) in identities:
                        return True
            return any(is_referenced(child) for child in value.values())
        if isinstance(value, list):
            return any(is_referenced(child) for child in value)
        return False

    sources = []
    for path, value in documents.items():
        favorites = value.get('favorites', []) if path == VOICE_LIBRARY_PATH else []
        if (is_referenced(value) or any(isinstance(identity, str) and
                os.path.normcase(identity) in identities for identity in favorites)):
            sources.append(os.path.basename(path))
    return sources


@router.delete("/api/lora/models/{adapter_id}")
async def lora_delete_model(adapter_id: str):
    """Delete a trained LoRA adapter. Built-in adapters cannot be deleted."""
    builtin = _load_builtin_lora_manifest()
    if any(isinstance(m, dict) and m.get("id") == adapter_id for m in builtin):
        raise HTTPException(status_code=403, detail="Built-in adapters cannot be deleted")
    claim_id = claim_gpu_task("lora_training")
    try:
        with ensure_lora_reference_snapshot() as references, lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
            _require_adapter_identity_read_recovered(LORA_MODELS_DIR)
            adapter_dir = _get_user_adapter_path_locked(LORA_MODELS_DIR, adapter_id)
            adapter_id = os.path.basename(adapter_dir)
            manifest = _get_lora_models_manifest_locked(LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
            entry = next((m for m in manifest if m.get("id") == adapter_id), None)
            if not entry:
                raise HTTPException(status_code=404, detail="Adapter not found")
            if _get_checkpoint_swap_journal(adapter_dir):
                raise HTTPException(status_code=409, detail="Checkpoint recovery is required first")
            sources = get_lora_reference_sources(references,
                get_adapter_identity_ids_locked(LORA_MODELS_DIR, adapter_id))
            if sources:
                raise HTTPException(status_code=409, detail=
                                    'Adapter is still referenced; remove its assignments or favorites first: ' + ', '.join(sources))
            project_manager.engine = None
            gc.collect()
            manifest = [m for m in manifest if m.get("id") != adapter_id]
            if os.path.isdir(adapter_dir):
                apply_adapter_deletion_locked(LORA_MODELS_DIR, LORA_MODELS_MANIFEST,
                                              manifest, adapter_id)
            else:
                _save_manifest(LORA_MODELS_MANIFEST, manifest)

    finally:
        release_gpu_task_claim("lora_training", claim_id)

    logger.info(f"LoRA adapter deleted: {adapter_id}")
    return {"status": "deleted", "adapter_id": adapter_id}

@router.post("/api/lora/download/{adapter_id}")
async def lora_download_builtin(adapter_id: str):
    """Download a built-in LoRA adapter from HuggingFace."""
    manifest = await asyncio.to_thread(fetch_builtin_manifest, BUILTIN_LORA_DIR)
    entry = get_builtin_manifest_entry(adapter_id, manifest)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Unknown built-in adapter: {adapter_id}")

    if is_adapter_downloaded(adapter_id, BUILTIN_LORA_DIR):
        return {"status": "already_downloaded", "adapter_id": adapter_id}

    try:
        await asyncio.to_thread(download_builtin_adapter, adapter_id, BUILTIN_LORA_DIR)
        logger.info(f"Built-in adapter downloaded: {adapter_id}")
        return {"status": "downloaded", "adapter_id": adapter_id}
    except Exception as e:
        logger.exception("Download failed for %s", adapter_id)
        raise HTTPException(status_code=500, detail="Built-in adapter download failed — see server logs for details.") from e

@router.post("/api/lora/test")
async def lora_test_model(request: LoraTestRequest):
    """Generate test audio without blocking request handling."""
    return await asyncio.to_thread(generate_lora_test_audio, request)


def generate_lora_test_audio(request):
    """Own the GPU claim, render, publication and cleanup until this worker exits."""
    # Fail fast before the manifest lookup / possible adapter auto-download
    # below. See F-039.
    check_global_gpu_lock("lora_test")
    entry, adapter_dir = _get_lora_serving_entry(request.adapter_id)
    adapter_id = entry['id']
    is_builtin = entry.get('builtin', False)

    # Claim the GPU slot now, before the possible adapter download and the
    # engine load below - both can take real time and the engine load
    # allocates VRAM. Claiming only after them (the old order) left a window
    # where two concurrent /api/lora/test (or .../preview, which shares this
    # slot) requests could both pass check_global_gpu_lock above and both
    # start that slow/VRAM work before either's claim landed.
    claim_id = claim_gpu_task("lora_test")
    output_path = None
    try:
        if not os.path.isdir(adapter_dir) and is_builtin:
            try:
                download_builtin_adapter(request.adapter_id, BUILTIN_LORA_DIR)
                adapter_dir, _ = get_lora_adapter_location_locked(request.adapter_id, True)
            except Exception as e:
                logger.exception("Auto-download failed for %s", request.adapter_id)
                raise HTTPException(status_code=500, detail="Adapter auto-download failed — see server logs for details.") from e

        engine = project_manager.get_engine()
        if not engine:
            raise HTTPException(status_code=500, detail="Failed to initialize TTS engine")

        root = BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR
        with tempfile.TemporaryDirectory(prefix='.lora-test-', dir=root) as staging:
            output_filename = f"test_{adapter_id}_{int(time.time())}_{uuid.uuid4().hex}.wav"
            output_path = os.path.join(staging, output_filename)

            voice_data = {
                "type": "lora",
                "adapter_id": adapter_id,
                "adapter_path": adapter_dir,
            }
            voice_config = {"_lora_test_": voice_data}
            generated = engine.generate_voice(
                text=request.text,
                instruct_text=request.instruct or "",
                speaker="_lora_test_",
                voice_config=voice_config,
                output_path=output_path,
            )

            if generated is False:
                raise GeneratedAudioError("LoRA test generation was rejected")
            validate_generated_audio(output_path, "LoRA test generation")

            audio_url = apply_lora_audio_publication(adapter_id, is_builtin, output_path, output_filename)
            return {"status": "ok", "audio_url": audio_url}
    except HTTPException:
        raise
    except Exception as e:
        if output_path and os.path.lexists(output_path):
            os.remove(output_path)
        logger.exception("LoRA test generation failed")
        raise HTTPException(status_code=500, detail="LoRA test generation failed — see server logs for details.") from e
    finally:
        release_gpu_task_claim("lora_test", claim_id)

LORA_PREVIEW_TEXT = "The ancient library stood at the crossroads of two forgotten paths, its weathered stone walls covered in ivy that had been growing for centuries."

@router.post("/api/lora/preview/{adapter_id}")
async def lora_preview(adapter_id: str):
    """Generate or return cached preview audio without blocking request handling."""
    return await asyncio.to_thread(ensure_lora_preview_audio, adapter_id)


def _get_engine_in_language(engine, language):
    """Return the loaded engine speaking ``language``, without a second model and without changing it.

    The result shares every attribute with ``engine`` except the language, so work that runs on
    ``engine`` at the same time keeps the language from Setup.
    """
    if getattr(engine, "_language", language) == language:
        return engine
    view_type = type("EngineInLanguage", (type(engine),), {"_language": property(lambda _self: language)})
    view = object.__new__(view_type)
    view.__dict__ = engine.__dict__
    return view


def _get_lora_preview_file_name(voice):
    """Name a voice's saved preview.

    ``preview_sample.wav`` of a voice in another language may be from before previews followed the
    voice, and then speaks English. Such a voice gets a name of its own.
    """
    language = voice.training_language
    return "preview_sample.wav" if language == "english" else f"preview_sample_{language}.wav"


def _get_lora_preview_text(adapter_dir, probes):
    """Return a sentence in the voice's own language: a test sentence, else what its sample recording says."""
    if probes is not None:
        return LORA_PREVIEW_TEXT if probes == PROBES_BY_LANGUAGE["english"] else probes[0][1]
    meta_path = os.path.join(adapter_dir, "training_meta.json")
    try:
        meta = _load_regular_json(meta_path)
    except (OSError, ValueError, RecursionError):
        meta = {}
    spoken = meta.get("ref_sample_text") if isinstance(meta, dict) else None
    return spoken.strip()[:500] if isinstance(spoken, str) and spoken.strip() else LORA_PREVIEW_TEXT


def ensure_lora_preview_audio(adapter_id):
    """Keep cache checks and the entire claimed render inside one worker."""
    entry, adapter_dir = _get_lora_serving_entry(adapter_id)
    adapter_id = entry['id']
    is_builtin = entry.get('builtin', False)
    if is_builtin:
        adapter_dir, url_prefix = get_lora_adapter_location_locked(adapter_id, True)
    else:
        with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
            adapter_dir, url_prefix = get_lora_adapter_location_locked(adapter_id, False)

    preview_name = _get_lora_preview_file_name(_resolve_adapter_language_safe(adapter_dir, entry))
    preview_path = os.path.join(adapter_dir, preview_name)

    # Return cached if exists. This check intentionally runs BEFORE the lock -
    # no GPU/download work happens on a cache hit, regardless of whether the
    # adapter directory exists yet (a cached preview implies it does).
    if os.path.exists(preview_path):
        try:
            validate_generated_audio(preview_path, "cached LoRA preview")
        except GeneratedAudioError as e:
            logger.warning("Rebuilding invalid LoRA preview for %s: %s", adapter_id, e)
        else:
            return {"status": "cached", "audio_url": f"{url_prefix}/{preview_name}"}

    # Cache miss past this point. Shares the "lora_test" slot with
    # /api/lora/test since both are "try out this adapter" operations that
    # shouldn't run concurrently with each other either. See F-040.
    check_global_gpu_lock("lora_test")
    # Claim immediately after the check, before the possible adapter download
    # AND the engine load below - both can take real time and the engine
    # load allocates VRAM, so the claim has to land before either starts, not
    # after, or two concurrent preview/test requests can both pass the check
    # above and both begin downloading/loading the model.
    claim_id = claim_gpu_task("lora_test")
    try:
        if not os.path.isdir(adapter_dir) and is_builtin:
            try:
                download_builtin_adapter(adapter_id, BUILTIN_LORA_DIR)
                adapter_dir, _ = get_lora_adapter_location_locked(adapter_id, True)
            except Exception as e:
                logger.exception("Auto-download failed for %s", adapter_id)
                raise HTTPException(status_code=500, detail="Adapter auto-download failed — see server logs for details.") from e

        engine = project_manager.get_engine()
        if not engine:
            raise HTTPException(status_code=500, detail="Failed to initialize TTS engine")

        voice_data = {
            "type": "lora",
            "adapter_id": adapter_id,
            "adapter_path": adapter_dir,
        }
        voice_config = {"_lora_preview_": voice_data}
        voice = _resolve_adapter_language_safe(adapter_dir, entry)  # a download brought its files only now
        preview_name = _get_lora_preview_file_name(voice)
        plan = get_voice_speech_plan(_load_lora_app_config_http(CONFIG_PATH), voice)
        engine = _get_engine_in_language(engine, plan["synthesis_settings"]["language"])
        with tempfile.TemporaryDirectory(prefix=".preview_", dir=BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR) as staging:
            staging_path = os.path.join(staging, preview_name)
            engine.generate_voice(
                text=_get_lora_preview_text(adapter_dir, plan["probes"]),
                instruct_text="",
                speaker="_lora_preview_",
                voice_config=voice_config,
                output_path=staging_path,
            )
            validate_generated_audio(staging_path, "LoRA preview")
            audio_url = apply_lora_audio_publication(adapter_id, is_builtin, staging_path, preview_name)
        return {"status": "generated", "audio_url": audio_url}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("LoRA preview generation failed")
        raise HTTPException(status_code=500, detail="LoRA preview generation failed — see server logs for details.") from e
    finally:
        release_gpu_task_claim("lora_test", claim_id)
