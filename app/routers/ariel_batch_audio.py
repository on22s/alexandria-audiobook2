"""M4B cover, batch generation, and audio cancellation routes for the Editor."""
import asyncio
import os
import time
import uuid
from collections import deque
import core
from diagnostics import get_task_failure_text
from review_startup import get_exception_evidence
from book_state_transaction import ensure_book_state
from chunk_status_journal import ChunkStatusJournal
from voice_storage import raise_book_fault
from task_ownership import ensure_startup_recovery
from contextlib import ExitStack
from core import (
    AppError,
    ScriptJSONRoute,
    CONFIG_PATH,
    DATA_DIR,
    M4B_PATH,
    SCRIPT_PATH,
    _save_upload_limited,
    _warn_corrupted_json,
    _gpu_lock,
    check_global_gpu_lock,
    register_claimed_background_task,
    release_gpu_task_claim,
    process_state,
    is_task_running,
    set_running_task_flag,
    project_manager,
)
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from pydantic import BaseModel
from config_settings import load_app_config
from project_scope_exports import (
    get_export_reader_identity,
    open_current_export_reader,
    require_scope_export_current,
)
from export_download import ExportFileResponse
from ariel_render_errors import _get_render_error, _get_render_log_reason, _set_audio_task_state
from ariel_editor_views import (
    BatchGenerateRequest,
    BatchToken,
    ensure_audio_generation_claim,
    ensure_audio_generation_requests,
    logger,
)
from ariel_export_helpers import _require_export_download

router = APIRouter(route_class=ScriptJSONRoute)


class AudioCancelRequest(BaseModel):
    batch_token: BatchToken | None = None


# A lost start reply can let Cancel reach this process before Render. Keep
# recent misses under the claim mutex so either order honours the same token.
_cancelled_batch_tokens: deque[str] = deque(maxlen=256)


def _block_late_batch_start(token, status):
    """Record a scoped miss under _gpu_lock without touching any current task."""
    if token not in _cancelled_batch_tokens:
        _cancelled_batch_tokens.append(token)
    return {"status": status, "start_blocked": True}


def _bind_batch_token(claim_id, token):
    """Bind to this reservation or release it if Cancel arrived first."""
    if token is None:
        return True
    with _gpu_lock:
        owner = core._task_claims.get("audio")
        if owner is None or owner["id"] != claim_id:
            return False
        owner["batch_token"] = token
        if token not in _cancelled_batch_tokens:
            return True
        # A lost Cancel reply and a lost Render reply can coincide. Leave a
        # result for the Editor even though no worker will publish one.
        owner["batch_start_blocked"] = True
    release_gpu_task_claim("audio", claim_id, pending_only=True)
    return False


@router.get("/api/audiobook_m4b")
async def get_audiobook_m4b():
    expected = get_export_reader_identity(DATA_DIR)
    _require_export_download(M4B_PATH, "M4B audiobook not found. Export it first.")
    require_scope_export_current(DATA_DIR, M4B_PATH)
    stream = await asyncio.to_thread(open_current_export_reader, DATA_DIR,
                                      M4B_PATH, expected=expected)
    return ExportFileResponse(M4B_PATH, filename="audiobook.m4b",
                              media_type="audio/mp4", stream=stream)


def _raise_cover_book_fault(error):
    """Translate book-state admission failures for cover routes into path-free HTTP errors."""
    raise_book_fault(error)
    raise AppError(
        409,
        "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
        key="error.book.chunk_snapshot_unreadable",
    ) from error


def _apply_m4b_cover(cover_tmp, cover_path):
    """Validate uploaded image data before publishing an MP4-compatible cover."""
    from m4b_cover import CoverValidationError, MAX_COVER_BYTES, get_normalized_cover
    normalized = cover_tmp + ".jpg"
    try:
        try:
            with open(cover_tmp, 'rb') as source:
                raw = source.read(MAX_COVER_BYTES + 1)
        except OSError as exc:
            raise HTTPException(status_code=400, detail="Cover must contain a complete, decodable image") from exc
        try:
            cover = get_normalized_cover(raw)
        except CoverValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with open(normalized, 'wb') as output:
            output.write(cover['data'])
        entered = False
        try:
            with ensure_book_state(os.path.dirname(os.path.abspath(cover_path))) as root:
                entered = True
                os.replace(normalized, os.path.join(str(root), os.path.basename(cover_path)))
        except (TimeoutError, ValueError, OSError, RecursionError) as error:
            if not entered:
                _raise_cover_book_fault(error)
            raise
    finally:
        for path in (cover_tmp, normalized):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass


def _remove_m4b_cover(data_dir):
    """Remove the active book's uploaded cover under book-state admission."""
    entered = False
    try:
        with ensure_book_state(data_dir) as root:
            entered = True
            try:
                os.remove(os.path.join(str(root), "m4b_cover.jpg"))
            except FileNotFoundError:
                pass
    except (TimeoutError, ValueError, OSError, RecursionError) as error:
        if not entered:
            _raise_cover_book_fault(error)
        raise


@router.post("/api/m4b_cover")
async def upload_m4b_cover(file: UploadFile = File(...)):
    """Upload a cover image for M4B export."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    cover_path = os.path.join(DATA_DIR, "m4b_cover.jpg")
    cover_tmp = cover_path + f".upload.{uuid.uuid4().hex}"
    try:
        await _save_upload_limited(file, cover_tmp, 25 * 1024**2)
        await asyncio.to_thread(_apply_m4b_cover, cover_tmp, cover_path)
    finally:
        try:
            os.remove(cover_tmp)
        except FileNotFoundError:
            pass
    return {"status": "uploaded", "path": "m4b_cover.jpg"}


@router.delete("/api/m4b_cover")
async def delete_m4b_cover():
    """Remove the uploaded cover image."""
    await asyncio.to_thread(_remove_m4b_cover, DATA_DIR)
    return {"status": "removed"}


@router.post("/api/generate_batch")
async def generate_batch_endpoint(request: BatchGenerateRequest, background_tasks: BackgroundTasks):
    """Generate multiple chunks in parallel using configured worker count."""
    check_global_gpu_lock("audio")
    with ensure_audio_generation_claim() as claim_id:
        if not _bind_batch_token(claim_id, request.batch_token):
            return {"status": "cancelled"}

        # Load worker count from config
        workers = 2
        cfg = await asyncio.to_thread(load_app_config, CONFIG_PATH)
        workers = max(1, cfg.get("tts", {}).get("parallel_workers", 2))

        try:
            indices, requested = await asyncio.to_thread(
                ensure_audio_generation_requests, request.indices,
                request.expected_book_token, request.expected_uids, request.expected_repair_revision)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        total = len(indices)

        def progress_callback(completed, failed, total):
            """Update logs with progress."""
            _set_audio_task_state(logs_append=(
                f"Progress: {completed + failed}/{total} ({completed} done, {failed} failed)"))

        def cancel_check():
            return process_state["audio"]["cancel"]

        def task():
            # A poll can miss the whole worker. Publish its token only once
            # it actually starts, never on a reservation that might roll back.
            _set_audio_task_state(running=True, start_time=time.time(), last_batch_token=request.batch_token,
                status="running", error=None,
                logs=[f"Starting parallel generation of {total} chunks with {workers} workers..."])
            try:
                results = project_manager.generate_chunks_parallel(
                    indices, workers, progress_callback, cancel_check=cancel_check,
                    admitted_requests=requested
                )
                completed = len(results["completed"])
                failed = len(results["failed"])
                cancelled = results.get("cancelled", 0)
                msg = f"Batch generation complete: {completed} succeeded, {failed} failed"
                if cancelled:
                    msg += f", {cancelled} cancelled"
                # Each batch owns its terminal status: a prior cancelled merge
                # must not linger once this operation succeeds (R6).
                status = "failed" if failed else ("cancelled" if cancelled else "done")
                error = _get_render_error(results["failed"][0][1]) if results["failed"] else None
                _set_audio_task_state(status=status, error=error,
                                          logs_append=msg)
                if results["failed"]:
                    for idx, err in results["failed"]:
                        _set_audio_task_state(logs_append=f"  Chunk {idx} failed: {_get_render_log_reason(err)}")
            except Exception as e:
                logger.error("Batch generation error: %s", get_exception_evidence(e))
                _set_audio_task_state(status="failed", error=get_task_failure_text(e),
                                          logs_append=f"Batch generation error: {type(e).__name__}")
            finally:
                _set_audio_task_state(running=False, cancel=False)

        register_claimed_background_task(background_tasks, "audio", claim_id, task)
        return {"status": "started", "workers": workers, "total_chunks": total}


@router.post("/api/generate_batch_fast")
async def generate_batch_fast_endpoint(request: BatchGenerateRequest, background_tasks: BackgroundTasks):
    """Render chunks in batches using saved voice seeds unless a batch seed overrides them."""
    check_global_gpu_lock("audio")
    with ensure_audio_generation_claim() as claim_id:
        if not _bind_batch_token(claim_id, request.batch_token):
            return {"status": "cancelled"}

        # Load batch_seed and batch_size from config
        batch_seed = -1
        batch_size = 4
        batch_group_by_type = False
        cfg = await asyncio.to_thread(load_app_config, CONFIG_PATH)
        try:
            tts_cfg = cfg.get("tts", {})
            seed_val = tts_cfg.get("batch_seed")
            if seed_val is not None and seed_val != "":
                batch_seed = int(seed_val)
            batch_size = max(1, tts_cfg.get("parallel_workers", 4))
            batch_group_by_type = tts_cfg.get("batch_group_by_type", False)
        except (TypeError, ValueError) as e:
            _warn_corrupted_json("config", CONFIG_PATH, "using default batch settings", e)

        try:
            indices, requested = await asyncio.to_thread(
                ensure_audio_generation_requests, request.indices,
                request.expected_book_token, request.expected_uids, request.expected_repair_revision)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        total = len(indices)

        def progress_callback(completed, failed, total):
            _set_audio_task_state(logs_append=(
                f"Progress: {completed + failed}/{total} ({completed} done, {failed} failed)"))

        def cancel_check():
            return process_state["audio"]["cancel"]

        def task():
            _set_audio_task_state(running=True, start_time=time.time(), last_batch_token=request.batch_token,
                status="running", error=None,
                logs=[f"Starting batch generation of {total} chunks (batch_size={batch_size}, seed={batch_seed})..."])
            try:
                results = project_manager.generate_chunks_batch(
                    indices, batch_seed, batch_size, progress_callback,
                    batch_group_by_type=batch_group_by_type,
                    cancel_check=cancel_check, admitted_requests=requested,
                )
                completed = len(results["completed"])
                failed = len(results["failed"])
                cancelled = results.get("cancelled", 0)
                msg = f"Batch generation complete: {completed} succeeded, {failed} failed"
                if cancelled:
                    msg += f", {cancelled} cancelled"
                status = "failed" if failed else ("cancelled" if cancelled else "done")
                error = _get_render_error(results["failed"][0][1]) if results["failed"] else None
                _set_audio_task_state(status=status, error=error,
                                          logs_append=msg)
                if results["failed"]:
                    for idx, err in results["failed"]:
                        _set_audio_task_state(logs_append=f"  Chunk {idx} failed: {_get_render_log_reason(err)}")
            except Exception as e:
                logger.error("Batch generation error: %s", get_exception_evidence(e))
                _set_audio_task_state(status="failed", error=get_task_failure_text(e),
                                          logs_append=f"Batch generation error: {type(e).__name__}")
            finally:
                _set_audio_task_state(running=False, cancel=False)

        register_claimed_background_task(background_tasks, "audio", claim_id, task)
        return {"status": "started", "batch_seed": batch_seed, "batch_size": batch_size, "total_chunks": total}


@router.post("/api/cancel_audio")
async def cancel_audio(request: AudioCancelRequest | None = None):
    return await asyncio.to_thread(_apply_audio_cancel, request.batch_token if request else None)


def _apply_audio_cancel(batch_token=None):
    """Cancel ongoing audio generation and reset in-progress chunks."""
    def request_owned_cancel():
        if is_task_running("audio", process_state):
            if batch_token is not None and core._task_claims.get("audio", {}).get("batch_token") != batch_token:
                return _block_late_batch_start(batch_token, "different_task")
            set_running_task_flag(process_state["audio"], "cancel")
            logs = process_state["audio"].get("logs")
            if not isinstance(logs, list):
                logs = []
                process_state["audio"]["logs"] = logs
            logs.append("[CANCEL] Cancellation requested")
            return {"status": "cancelling"}
        return None

    # An owned active task needs only the claim mutex: flag it immediately,
    # never wait on a book journal that an edit may be holding.
    with _gpu_lock:
        outcome = request_owned_cancel()
        if outcome is not None:
            return outcome

    # Idle: keep the startup admission and book-state fences through the reset.
    # The GPU mutex guards ownership checks, never chunk I/O.
    reset_count = 0
    try:
        with ExitStack() as admission:
            try:
                idle = admission.enter_context(ensure_startup_recovery(DATA_DIR, timeout=0))
            except TimeoutError:
                # A local claimant holds the GPU mutex until its lease is
                # registered. The failed admission attempt owns no lock here.
                with _gpu_lock:
                    outcome = request_owned_cancel()
                if outcome is not None:
                    return outcome
                raise
            if not idle:
                # A local audio claim may have landed between the fast check
                # above and this fence. Recheck local ownership under the GPU
                # mutex: a real local task needs its cancel flag, not a
                # foreign-owner refusal.
                with _gpu_lock:
                    outcome = request_owned_cancel()
                if outcome is not None:
                    return outcome
                raise HTTPException(status_code=409, detail="Another worker owns an active task; cancel it on its owning server")
            if batch_token is not None:
                # A scoped Cancel must never repair unrelated rows. The startup
                # barrier excludes a new lease until its token is recorded.
                with _gpu_lock:
                    outcome = request_owned_cancel()
                    if outcome is not None:
                        return outcome
                    return _block_late_batch_start(batch_token, "not_running")
            with ensure_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25), ChunkStatusJournal.recovery_scan():
                # The startup admission barrier rejects new task leases while
                # the idle reset holds it. An Editor writer can hold the chunk
                # lock while waiting for the commit validator's task mutex.
                with _gpu_lock:
                    outcome = request_owned_cancel()
                if outcome is not None:
                    return outcome
                # A foreign server may own the render even when our local
                # flag is idle. Update only still-generating UIDs, never
                # replace a full snapshot over newer journal completions.
                from publication_chunks import get_interrupted_chunk_statuses
                chunks = project_manager.load_chunks()
                decisions = get_interrupted_chunk_statuses(project_manager, chunks)
                for index, status in decisions.items():
                    updated = project_manager._update_chunk_fields_by_uid(
                        chunks[index].get("uid"), expected_chunk=chunks[index],
                        recovery_check=(lambda i=index: decisions.ensure_current(i)) if status == "done" else None,
                        required_status="generating", expected_fields=chunks[index], status=status)
                    if updated is not None:
                        reset_count += 1
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail="Task admission is busy; retry cancellation") from error
    return {"status": "not_running", "reset_chunks": reset_count}
