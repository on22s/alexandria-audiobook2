"""LoRA candidate comparison, promotion, rollback, backup status, and checkpoint-swap recovery."""

import os
import shutil
import time

from urllib.parse import quote
from typing import Optional
from fastapi import HTTPException
from link_check import is_link_or_junction
from adapter_publication import CHECKPOINT_SWAP_JOURNAL
from adapter_checkpoint_transaction import (
    apply_adapter_checkpoint_locked,
    get_adapter_checkpoint_journal,
    recover_adapter_checkpoint_locked,
)
from adapter_naming_transaction import apply_rollback_backup_deletion_locked, lock_adapter_naming
from core import CONFIG_PATH, _load_manifest, _safe_subpath, project_manager
from lora_evidence import (
    get_engine_lora_serving_identity,
    get_evaluation_serving_identity_error,
    get_evidence_error,
    get_tts_model_settings,
)
from voicelab_language import get_changed_language_reason, get_voice_speech_plan
from voice_manifest import get_adapter_manifest_rows, validate_adapter_name

from pursena_lora_catalog import (
    _get_lora_models_manifest_locked,
    _get_user_adapter_path_locked,
    _is_stored_path_name,
    _load_lora_app_config_http,
    _load_regular_json,
    _read_lora_catalog_http,
    _require_cli_publication_recovered,
    _resolve_adapter_language_safe,
    get_lora_adapter_location_locked,
    logger,
)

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
