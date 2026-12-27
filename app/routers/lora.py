import asyncio
import copy
import gc
import os
import re
import shutil
import sys
import time
import uuid
import evaluation_reviews

from typing import Optional
from core import (
    AppError,
    BUILTIN_LORA_DIR,
    BoundedJSONRoute,
    CONFIG_PATH,
    EVALUATION_REVIEWS_DIR,
    LORA_DATASETS_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    _cancel_task,
    _load_builtin_lora_manifest,
    _load_manifest,
    _require_safe_filename,
    _save_manifest,
    _save_upload_limited,
    check_global_gpu_lock,
    claim_gpu_task,
    get_app_error_with_status,
    process_state,
    project_manager,
    release_gpu_task_claim,
    run_claimed_task_worker,
    run_process,
    schedule_claimed_background_task,
)
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator
from dataset_publication import apply_dataset_publication
from dataset_metadata import get_dataset_metadata, require_dataset_wav
from link_check import is_link_or_junction
from adapter_naming_transaction import apply_adapter_deletion_locked, lock_adapter_naming
from hf_utils import (
    builtin_hf_name,
    download_builtin_adapter,
    fetch_builtin_manifest,
    get_builtin_manifest_entry,
    is_adapter_downloaded,
)
from lora_evidence import get_engine_lora_serving_identity, get_tts_model_settings
from train_lora import DEFAULT_LEARNING_RATE
from utils import atomic_json_write, get_unique_id, is_path_inside, secure_filename
from voicelab_language import resolve_dataset_language, validate_training_language_override
from voice_manifest import get_adapter_identity_ids_locked, validate_adapter_registration_id_locked

from pursena_lora_catalog import (
    _extract_lora_dataset_archive,
    _get_dataset_language_fields,
    _get_lora_delete_target,
    _get_lora_models_manifest_locked,
    _get_lora_serving_entry,
    _get_user_adapter_path_locked,
    _is_stored_path_name,
    _load_lora_app_config_http,
    _load_regular_json,
    _open_regular_text_file,
    _require_adapter_identity_read_recovered,
    _require_cli_publication_recovered,
    _run_lora_catalog_read,
    _safe_extractall,
    apply_lora_audio_publication,
    ensure_lora_reference_snapshot,
    get_lora_dataset_path,
    get_lora_datasets,
    get_lora_reference_sources,
    logger,
)
from pursena_lora_promotion import (
    PROMOTION_FILES,
    _copy_promotion_files,
    _delete_rollback_backup,
    _get_candidate_summary,
    _get_checkpoint_swap_journal,
    _get_lora_backup_status,
    _get_lora_candidate_comparison,
    _get_probe_comparison,
    _load_candidate_comparison_full,
    _load_comparison_evaluation,
    _promote_lora_candidate,
    _recover_checkpoint_swap,
    _require_current_candidate_evidence,
    _rollback_lora_promotion,
    list_adapters_needing_recovery,
)
from pursena_lora_review import (
    _ReviewAudioSnapshotResponse,
    _current_evidence_fingerprint,
    _open_review_session,
    _role_audio_paths,
    _serve_review_audio,
    apply_lora_review_cleanup,
    ensure_lora_review_history,
)
from pursena_lora_serving import (
    LORA_PREVIEW_TEXT,
    _get_engine_in_language,
    _get_lora_preview_text,
    ensure_lora_models,
    ensure_lora_preview_audio,
    generate_lora_test_audio,
)

__all__ = [
    "LORA_PREVIEW_TEXT",
    "PROMOTION_FILES",
    "_ReviewAudioSnapshotResponse",
    "_copy_promotion_files",
    "_get_candidate_summary",
    "_get_engine_in_language",
    "_get_lora_preview_text",
    "_get_lora_serving_entry",
    "_get_probe_comparison",
    "_load_candidate_comparison_full",
    "_load_comparison_evaluation",
    "_require_current_candidate_evidence",
    "_role_audio_paths",
    "_safe_extractall",
    "apply_lora_audio_publication",
    "list_adapters_needing_recovery",
]

router = APIRouter(route_class=BoundedJSONRoute)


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

## ── LoRA Training ──────────────────────────────────────────────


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


@router.post("/api/lora/preview/{adapter_id}")
async def lora_preview(adapter_id: str):
    """Generate or return cached preview audio without blocking request handling."""
    return await asyncio.to_thread(ensure_lora_preview_audio, adapter_id)
