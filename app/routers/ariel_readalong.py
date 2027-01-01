"""Read-along sidecar and read-aloud EPUB routes for the Editor."""
import asyncio
import hashlib
import os
import subprocess
import time
from audio_generation_owner import AudioGenerationCancelled
from merge_integrity import is_source_integrity_admitted
from diagnostics import get_shareable_text, get_task_failure_text
from review_startup import get_path_free_text
from book_state_transaction import ensure_book_state, get_book_operation_identity
from voice_storage import translate_book_storage_errors
from windows_subprocess_owner import WindowsOwnerCleanupError
from typing import Any, Optional
from core import (
    ScriptJSONRoute,
    _init_task_log,
    AppError,
    AUDIOBOOK_PATH,
    DATA_DIR,
    ROOT_DIR,
    UPLOADS_DIR,
    reserve_background_task,
    register_claimed_background_task,
    release_gpu_task_claim,
    process_state,
    project_manager,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from audio_take_history import _version
from project_scope_exports import open_current_export_reader, require_scope_export_current
from audio_stream_response import AudioStreamResponse
from export_download import open_export_reader
from editor_poll_snapshot import get_snapshot_digest
from json_metadata import safe_load_json
from tts import ExportCancelled
from ariel_render_errors import get_export_task_result
from ariel_editor_views import _ensure_editor_integrity_locked, logger
from ariel_export_helpers import _cancel_cpu_export

router = APIRouter(route_class=ScriptJSONRoute)


class ReadalongSidecarRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    include_text: bool = Field(default=False, strict=True)
    integrity_confirmation: Optional[str] = Field(None, min_length=64, max_length=64,
                                                  pattern="^[0-9a-f]{64}$")


class ReadaloudEpubRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    integrity_confirmation: Optional[str] = Field(None, min_length=64, max_length=64,
                                                  pattern="^[0-9a-f]{64}$")
    timing_mode: Optional[str] = Field(None, pattern="^(auto|qwen|chunk)$")
    timing_device: Optional[str] = Field(None, max_length=32, pattern="^(auto|cpu|cuda:[0-9]+)$")
    timing_language: Optional[str] = Field(None, max_length=32,
                                                   pattern="^[A-Za-z][A-Za-z0-9_-]*$|^$")


def _get_readaloud_timing_preference():
    """Persisted timing preference; single source in readalong_export."""
    from readalong_export import get_readaloud_timing_preference
    try:
        return get_readaloud_timing_preference(DATA_DIR)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _save_readaloud_timing_preference(preference):
    """Persist the user's timing choice; caller holds book state."""
    from readalong_export import save_readaloud_timing_preference
    return save_readaloud_timing_preference(preference, DATA_DIR)


def get_timing_language_unavailable_detail(error):
    """One 409 detail for a timing-language lookup failure (#2355).

    Some shared refusals already end with their own rebuild advice; appending
    it again produced "rebuild it. Rebuild it." Keep exactly one.
    """
    detail = "EPUB read-aloud timing language is unavailable: %s" % error
    if "rebuild it" not in detail.lower():
        detail += " Rebuild it."
    return detail


def _require_readaloud_timing_current(receipt):
    """Fail closed unless the receipt's timing identity is still current.

    Recomputes from the persisted preference and the provider's current
    on-disk identity (model files hash + interpreter version read from
    the qwen-env install metadata). The isolated probe reads device metadata;
    no model is loaded and no inference runs. Legacy (7-key) receipts keep
    existing download semantics.
    """
    from readalong_export import get_epub_receipt_timing_mode
    preference = _get_readaloud_timing_preference()
    receipt_mode = get_epub_receipt_timing_mode(receipt)
    # Legacy (7-key) receipts resolve to chunk semantics. An
    # explicit chunk preference with a chunk artifact is
    # dependency-free: no Qwen probe or heavy import runs. Any
    # other combination still gets mode-currency checking below —
    # a switch to qwen, or an auto preference that now resolves to
    # qwen, invalidates the chunk artifact; auto that still falls
    # back to chunk remains honest and downloadable.
    if receipt_mode == "chunk" and preference["timing_mode"] == "chunk":
        return
    if preference["timing_mode"] != "auto" and receipt_mode != preference["timing_mode"]:
        raise HTTPException(status_code=409, detail=(
            "EPUB read-aloud timing mode is no longer the current choice. Rebuild it."))
    from qwen_runtime import (get_qwen_capability, get_qwen_device_policy,
                              get_qwen_model_candidates)
    # Cheap-first: a chunk receipt under auto only needs the
    # metadata probe to decide mode currency (no model stream).
    try:
        if receipt_mode == "chunk":
            capability = get_qwen_capability(ROOT_DIR, status_only=True)
        else:
            capability = get_qwen_capability(ROOT_DIR)
    except OSError as error:
        _raise_epub_timing_runtime_unavailable(error)
    try:
        policy = get_qwen_device_policy(preference["timing_mode"],
                                        preference["timing_device"], capability, require_free_vram=False)
    except OSError as error:
        _raise_epub_timing_runtime_unavailable(error)
    except ValueError as error:
        if isinstance(capability, dict) and capability.get("runtime_os_error"):
            _raise_epub_timing_runtime_unavailable(error)
        raise HTTPException(status_code=409, detail=(
            "EPUB read-aloud timing runtime is unavailable: %s Rebuild it "
            "with current timing settings." % error)) from error
    if receipt_mode != policy["timing_mode"]:
        raise HTTPException(status_code=409, detail=(
            "EPUB read-aloud timing mode is no longer the current choice. Rebuild it."))
    if receipt_mode == "chunk":
        # Chunk artifact whose current policy is still chunk (explicit
        # chunk handled above, or auto falling back to chunk): no
        # provider/language currency applies, so it stays downloadable
        # without probing the provider digest.
        return
    requested_device = preference.get("timing_device")
    if requested_device not in (None, "", "auto"):
        if receipt.get("timing_device") != policy["device"]:
            raise HTTPException(status_code=409, detail=(
                "EPUB read-aloud timing device is no longer current. Rebuild it."))
    elif receipt.get("timing_mode") == "qwen" and receipt.get("timing_device") != "cpu":
        # Auto choice: the receipt device is current if it is still a
        # real probed device, even when the transient auto pick differs
        # (VRAM pressure must not flap downloads between 200 and 409).
        valid_devices = {"cpu"}
        for entry in capability.get("devices") or []:
            if isinstance(entry, dict) and isinstance(entry.get("device"), str):
                valid_devices.add(entry["device"])
        if receipt.get("timing_device") not in valid_devices:
            raise HTTPException(status_code=409, detail=(
                "EPUB read-aloud timing device is no longer current. Rebuild it."))
    want_language = preference.get("timing_language")
    if receipt.get("timing_mode") == "qwen":
        from qwen_align import get_aligner_language_name
        try:
            if want_language:
                want_language = get_aligner_language_name(want_language, capability.get("languages"))
            else:
                # Cleared to EPUB language: derive from the current
                # retained EPUB so a language shift still invalidates.
                state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}) or {}
                input_path = state.get("input_file_path")
                if not isinstance(input_path, str) or not input_path:
                    raise HTTPException(status_code=409, detail=(
                        "EPUB read-aloud source is unavailable. Rebuild it."))
                from readalong_export import (get_retained_epub_receipt_sha256,
                                              get_verified_retained_epub)
                # resolve_saved_book_origin is lock-free; this runs outside the
                # book lock. The download caller's identity/provenance fence
                # re-checks book state afterwards and fails closed on a change.
                # Parse the hashed bytes, as the build does: reopening the
                # path would read whatever replaced it after the hash (#2679).
                _retained_path, retained_bytes = get_verified_retained_epub(
                    input_path, get_retained_epub_receipt_sha256(receipt),
                    data_dir=DATA_DIR, uploads_dir=UPLOADS_DIR, read_bytes=True)
                from io import BytesIO
                from epub_readaloud import get_epub_language_from_path
                tag = get_epub_language_from_path(BytesIO(retained_bytes))
                if tag in ("", "und"):
                    raise ValueError("EPUB has no usable dc:language")
                want_language = get_aligner_language_name(tag, capability.get("languages"))
        except HTTPException:
            raise
        except OSError as error:
            _raise_epub_timing_language_unavailable(error)
        except ValueError as error:
            if isinstance(error.__cause__, OSError):
                _raise_epub_timing_language_unavailable(error)
            raise HTTPException(
                status_code=409, detail=get_timing_language_unavailable_detail(error)) from error
        if receipt.get("timing_language") != want_language:
            raise HTTPException(status_code=409, detail=(
                "EPUB read-aloud timing language is no longer current. Rebuild it."))
        # AC8 v3 receipts carry human-readable model/version; drift
        # in either invalidates. v2 receipts bind the version only
        # via the provider digest below.
        if "timing_model" in receipt or "timing_qwen_asr_version" in receipt:
            from qwen_runtime import MODEL_NAME as _QWEN_MODEL_NAME
            if receipt.get("timing_model") != _QWEN_MODEL_NAME:
                raise HTTPException(status_code=409, detail=(
                    "EPUB read-aloud timing model is no longer current. Rebuild it."))
            if receipt.get("timing_qwen_asr_version") != capability.get("qwen_asr_version"):
                raise HTTPException(status_code=409, detail=(
                    "EPUB read-aloud qwen-asr version is no longer current. Rebuild it."))
    if receipt.get("timing_mode") == "qwen":
        models = get_qwen_model_candidates(ROOT_DIR)
        if not models:
            raise HTTPException(status_code=409, detail=(
                "Qwen model is unavailable; rebuild the EPUB to validate its timing."))
        from qwen_runtime import (get_qwen_provider_digest,
                                  get_qwen_runtime_identity)
        # Same-phase reuse (raw79/80): the capability call just
        # captured a fresh runtime identity and streamed exactly one
        # selected-policy provider digest in this same download
        # phase. Reuse it only when it binds the receipt's pinned
        # device/dtype; otherwise capture a fresh one. Distinct
        # phases (admission/prelaunch/prepublish) still re-capture.
        if (receipt.get("timing_device") == capability.get("device")
                and receipt.get("timing_dtype") == capability.get("dtype")
                and isinstance(capability.get("provider_digest"), str)):
            current = capability["provider_digest"]
            if current != receipt.get("timing_provider"):
                raise HTTPException(status_code=409, detail=(
                    "Qwen provider changed since the build; rebuild the EPUB "
                    "to validate its timing."))
            return
        try:
            # The capability call in this same download phase
            # already captured the interpreter identity; reuse it
            # (runtime identity does not depend on device/dtype).
            fresh_runtime = capability.get("runtime_identity") \
                if isinstance(capability.get("runtime_identity"), dict) else None
            if fresh_runtime is None:
                fresh_runtime = get_qwen_runtime_identity(capability["python"])
            current = get_qwen_provider_digest(
                models[0], runtime_identity={
                    "qwen_asr_version": capability.get("qwen_asr_version"),
                    "torch_version": capability.get("torch_version"),
                    "device": receipt.get("timing_device"),
                    "dtype": receipt.get("timing_dtype"),
                    "identity": fresh_runtime},
                _model_digest=capability.get("model_digest"))
        except OSError as error:
            _raise_epub_timing_provider_unavailable(error)
        except ValueError as error:
            if isinstance(error.__cause__, (OSError, subprocess.TimeoutExpired)):
                _raise_epub_timing_provider_unavailable(error)
            raise HTTPException(status_code=409, detail=str(error)) from error
        if current != receipt.get("timing_provider"):
            raise HTTPException(status_code=409, detail=(
                "Qwen provider changed since the build; rebuild the EPUB "
                "to validate its timing."))


@router.get("/api/readaloud_epub/capability")
async def get_readaloud_epub_capability():
    """Bounded, non-inference timing capability + effective policy."""
    def load():
        from qwen_runtime import get_qwen_capability, get_qwen_device_policy
        preference = _get_readaloud_timing_preference()
        capability = get_qwen_capability(ROOT_DIR, status_only=True)
        try:
            policy = get_qwen_device_policy(preference["timing_mode"],
                                            preference["timing_device"], capability)
        except ValueError as error:
            # A saved explicit qwen preference with a now-broken
            # runtime is a useful not-ready status, never a 500.
            policy = {"timing_mode": preference["timing_mode"],
                      "device": preference["timing_device"],
                      "cpu_only": False, "available": False,
                      "reason": "Qwen not ready: %s" % error}
        public_capability = {
            "available": capability.get("available"),
            "devices": capability.get("devices") or [],
            "device": capability.get("device"),
            "dtype": capability.get("dtype"),
            "languages": capability.get("languages") or [],
            "qwen_asr_version": capability.get("qwen_asr_version"),
            "cpu_fallback": capability.get("cpu_fallback"),
            "reason": capability.get("reason"),
        }
        return {"preference": preference, "capability": public_capability,
                "policy": policy}
    return await asyncio.to_thread(load)


@router.post("/api/readalong/sidecar")
async def build_readalong_sidecar_endpoint(background_tasks: BackgroundTasks,
                                           request: Optional[ReadalongSidecarRequest] = None):
    return await asyncio.to_thread(_start_readalong_sidecar, background_tasks, request)


def _get_readalong_book_token():
    """Current book-operation token; caller holds book state."""
    return get_snapshot_digest(get_book_operation_identity(DATA_DIR))


def _is_current_readalong_generation(task_name, generation):
    """Refuse stale workers: only the latest start owns process_state writes."""
    return process_state[task_name].get("readalong_generation") == generation


def _readalong_task_error(error):
    if isinstance(error, (ExportCancelled, AudioGenerationCancelled)):
        return {'status': 'cancelled', 'message': 'Export cancelled'}
    return {'status': 'failed', 'message': get_task_failure_text(error)}


def _start_readalong_sidecar(background_tasks, request):
    with ensure_book_state(DATA_DIR):
        report, _chunks = _ensure_editor_integrity_locked()
        confirmation = request.integrity_confirmation if request is not None else None
        if not is_source_integrity_admitted(report, confirmation):
            raise HTTPException(status_code=409, detail=report)
        admitted_snapshot = report["snapshot"]
        book_token = _get_readalong_book_token()
        include_text = bool(request.include_text) if request is not None else False
        # Reserve the claim first: a duplicate start is refused here without
        # mutating the live owner's generation/result.
        claim_id = reserve_background_task("readalong_sidecar", cpu_only=True)
        state: dict[str, Any] = process_state["readalong_sidecar"]
        # Initialize BEFORE scheduling: an eager worker that completes
        # during registration must never have its result erased.
        state.pop("status", None)
        state["result"] = None
        state["logs"] = ["Starting read-along sidecar..."]
        state["readalong_generation"] = int(state.get("readalong_generation") or 0) + 1
        state["readalong_book_token"] = book_token
        state["readalong_snapshot"] = admitted_snapshot
        generation = state["readalong_generation"]

        def task():
            state: dict[str, Any] = process_state["readalong_sidecar"]
            if not _is_current_readalong_generation("readalong_sidecar", generation):
                return
            state["start_time"] = time.time()
            state["logs"] = ["Starting read-along sidecar..."]
            try:
                with ensure_book_state(DATA_DIR):
                    current, chunks = _ensure_editor_integrity_locked()
                    if current["snapshot"] != admitted_snapshot:
                        raise ValueError("Source or editor chunks changed after admission; review again.")
                from readalong_export import build_sidecar_export
                success, msg = build_sidecar_export(
                    project_manager,
                    lambda: state.get("cancel", False),
                    lambda m: state["logs"].append(get_path_free_text(m)) if _is_current_readalong_generation(
                        "readalong_sidecar", generation) else None,
                    includes_text=include_text, chunks=chunks)
                if not _is_current_readalong_generation("readalong_sidecar", generation):
                    return
                state["result"] = get_export_task_result(success, msg)
                state["logs"].append(f"Read-along sidecar complete: {get_path_free_text(msg)}" if success
                                     else f"Read-along sidecar failed: {get_shareable_text(msg)}")
            except Exception as e:
                if _is_current_readalong_generation("readalong_sidecar", generation):
                    state["result"] = _readalong_task_error(e)
                    state["logs"].append('Read-along sidecar cancelled' if isinstance(
                        e, (ExportCancelled, AudioGenerationCancelled))
                        else f"Read-along sidecar error: {get_task_failure_text(e)}")
                if isinstance(e, WindowsOwnerCleanupError):
                    raise
            finally:
                if _is_current_readalong_generation("readalong_sidecar", generation):
                    state["running"] = False
                    state["cancel"] = False

    try:
        register_claimed_background_task(background_tasks, "readalong_sidecar", claim_id, task)
    except BaseException:
        release_gpu_task_claim("readalong_sidecar", claim_id, pending_only=True)
        raise
    process_state["readalong_sidecar"]["task_claim_id"] = claim_id
    return {"status": "started", "task_name": "readalong_sidecar",
            "claim_id": claim_id, "book_token": book_token,
            "include_text": include_text}


class ReadalongCancelRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claim_id: Optional[str] = Field(None, pattern=r"^[0-9a-f]{32}$")
    book_token: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")


@router.post("/api/readalong/sidecar/cancel")
async def cancel_readalong_sidecar(request: Optional[ReadalongCancelRequest] = None):
    claim_id = request.claim_id if request is not None else None
    book_token = request.book_token if request is not None else None
    return await asyncio.to_thread(
        _cancel_cpu_export, 'readalong_sidecar', 'No read-along sidecar build is running.',
        expected_claim_id=claim_id, expected_book_token=book_token)


def _get_current_readalong_identity():
    """Live book/rows/source/settings identity for download currentness.

    Recomputes exactly the values the builder bound into the receipt
    (book token, saved-rows digest, source-bytes sha, settings digest).
    Any failure to establish identity is fail-closed (409), never a guess.
    Caller holds book state.
    """
    from export_publication import _get_saved_rows_digest
    from readalong_export import get_current_settings_digest
    book_token = _get_readalong_book_token()
    rows_digest = _get_saved_rows_digest(project_manager)
    if not isinstance(rows_digest, str) or len(rows_digest) != 64:
        raise HTTPException(status_code=409, detail="Read-along receipt identity is unavailable.")
    state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}) or {}
    input_path = state.get("input_file_path")
    if not isinstance(input_path, str) or not input_path:
        raise HTTPException(status_code=409, detail="Read-along receipt identity is unavailable.")
    try:
        from project_scope_files import MAX_SCRIPT_BYTES
        from readalong_sidecar import get_audio_file_sha256
        source_sha256, _size = get_audio_file_sha256(
            input_path, limit=MAX_SCRIPT_BYTES, allow_empty=True)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=409, detail="Read-along source is unavailable. Rebuild the sidecar.") from error
    try:
        pause_defaults = project_manager._load_pause_defaults()
        settings_digest = get_current_settings_digest(project_manager, pause_defaults)
    except OSError as error:
        raise HTTPException(status_code=409, detail="Read-along settings are unavailable. Restore the settings and rebuild the export.") from error
    return {"book_token": book_token, "rows_digest": rows_digest,
            "source_sha256": source_sha256,
            "settings_digest": settings_digest}


def _require_readalong_identity_current(receipt, label):
    """Fail closed unless every receipt field equals the live identity."""
    if not isinstance(receipt, dict):
        raise HTTPException(status_code=409, detail=f"{label} has no source receipt. Rebuild it.")
    for key in ("book_token", "rows_digest", "source_sha256", "settings_digest"):
        value = receipt.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise HTTPException(status_code=409, detail=f"{label} has no current source receipt. Rebuild it.")
    current = _get_current_readalong_identity()
    for key in ("book_token", "rows_digest", "source_sha256", "settings_digest"):
        if receipt[key] != current[key]:
            raise HTTPException(status_code=409, detail=f"{label} does not match the current book or settings. Rebuild it.")


def _serve_bound_audio(expected_sha256, filename, label):
    """Stream the MP3 pinned by an open descriptor, verified by content.

    The descriptor pins the inode, so a replacement after verification can
    never change the bytes served; the hash is computed from the same
    descriptor that is then rewound and streamed.
    """
    if not os.path.isfile(AUDIOBOOK_PATH):
        raise HTTPException(status_code=404, detail="Read-along MP3 is unavailable. Build the sidecar first.")
    try:
        stream = open_export_reader(AUDIOBOOK_PATH)
    except OSError as error:
        raise HTTPException(status_code=404, detail="Read-along MP3 is unavailable. Build the sidecar first.") from error
    try:
        from project_scope_exports import require_scope_export_current
        opened = os.fstat(stream.fileno())
        require_scope_export_current(DATA_DIR, AUDIOBOOK_PATH,
                                     expected_version=list(_version(opened)))
        size = opened.st_size
        digest = hashlib.sha256()
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise HTTPException(status_code=409, detail=f"{label} does not match the current exported audio. Rebuild it.")
        stream.seek(0)
    except HTTPException:
        stream.close()
        raise
    except OSError as error:
        stream.close()
        if label == "Read-along sidecar":
            _raise_readalong_sidecar_invalid(error)
        _raise_epub_readaloud_invalid(error)
    return AudioStreamResponse(stream, size, ".mp3", filename=filename)


def _validated_sidecar_doc():
    """Read, scope-fence and receipt-check the sidecar; return (doc, raw)."""
    from readalong_export import get_sidecar_output_path
    from readalong_sidecar import get_validated_sidecar, get_audio_file_sha256
    path = get_sidecar_output_path(DATA_DIR)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Read-along sidecar not found. Build it from the Result tab first.")
    stream = None
    try:
        stream = open_current_export_reader(DATA_DIR, path)
        from readalong_sidecar import MAX_SIDECAR_BYTES
        raw = stream.read(MAX_SIDECAR_BYTES + 1)
        if len(raw) > MAX_SIDECAR_BYTES:
            raise ValueError('sidecar exceeds its bound')
        doc = get_validated_sidecar(raw)
    except HTTPException:
        raise
    except OSError as error:
        _raise_readalong_sidecar_invalid(error)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=f"Read-along sidecar is invalid: {error}") from error
    finally:
        if stream is not None:
            stream.close()
    if not os.path.isfile(AUDIOBOOK_PATH):
        raise HTTPException(status_code=409, detail="Read-along sidecar needs its MP3; rebuild the sidecar.")
    try:
        current_sha, _size = get_audio_file_sha256(AUDIOBOOK_PATH)
    except OSError as error:
        _raise_readalong_sidecar_invalid(error)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=f"Read-along sidecar is invalid: {error}") from error
    if doc["binding"]["audio_sha256"] != current_sha:
        raise HTTPException(status_code=409, detail="Read-along sidecar does not match the current exported audio. Rebuild the sidecar.")
    with ensure_book_state(DATA_DIR):
        _require_readalong_identity_current(doc.get("source"), "Read-along sidecar")
    return doc, raw


@router.get("/api/readalong/sidecar")
async def download_readalong_sidecar():
    with translate_book_storage_errors():
        _doc, raw = await asyncio.to_thread(_validated_sidecar_doc)
    return Response(raw, media_type="application/json",
                    headers={'Content-Disposition': 'attachment; filename="readalong.sidecar.json"',
                             'Cache-Control': 'no-store'})


@router.get("/api/readalong/sidecar/audio")
async def download_readalong_sidecar_audio():
    def load():
        doc, _raw = _validated_sidecar_doc()
        return _serve_bound_audio(doc["binding"]["audio_sha256"], "audiobook.mp3",
                                  "Read-along sidecar")
    with translate_book_storage_errors():
        return await asyncio.to_thread(load)


@router.get("/api/readalong/player")
async def download_readalong_player():
    path = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "static", "readalong-player.html"))
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Read-along player is unavailable.")
    return FileResponse(path, filename="readalong-player.html", media_type="text/html")


@router.post("/api/readaloud_epub")
async def build_readaloud_epub_endpoint(background_tasks: BackgroundTasks,
                                        request: Optional[ReadaloudEpubRequest] = None):
    return await asyncio.to_thread(_start_readaloud_epub, background_tasks, request)


def _read_bounded_preference_bytes(path, *, file_description="Timing preference"):
    """Read preference bytes under the shared bounded/no-follow contract."""
    from readalong_export import read_bounded_metadata_bytes
    return read_bounded_metadata_bytes(path, file_description=file_description)


def _restore_readaloud_timing_preference_bytes(path, prior_bytes):
    """Restore prior preference bytes atomically under the book lock.

    Caller holds book state. A missing prior file removes the newly
    persisted one; otherwise prior bytes are staged beside the
    target and atomically replaced into place.
    """
    if prior_bytes is None:
        if os.path.isfile(path):
            os.unlink(path)
        return
    # Reuse the transaction layer's exclusive, fsynced raw-byte writer.
    # A fixed scratch name could follow or destroy an unrelated file/link.
    from adapter_publication import save_adapter_publication_bytes
    save_adapter_publication_bytes(path, prior_bytes)


def _get_epub_export_task_result(success, msg):
    result = get_export_task_result(success, msg)
    skipped = getattr(msg, "skipped_spine_items", None)
    if success and skipped:
        result["skipped_spine_items"] = list(skipped)
    return result


def _save_readaloud_log(state):
    """Keep a finished build's log on disk so a failure can be attached to a bug report.

    The progress panel only shows the live tail; the reason a build refused
    (#1844) belongs in a file the user can find and post, at
    logs/api/readaloud_epub-latest.log. The panel's own lines are left
    unchanged: their last line is the build outcome. Never raises.
    """
    lines = state.get("logs")
    if not isinstance(lines, list):
        return
    path = _init_task_log("readaloud_epub")
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(f"{line}\n" for line in lines)
    except OSError:
        pass


def _start_readaloud_epub(background_tasks, request):
    # Phase A: admit (under book state).
    with ensure_book_state(DATA_DIR):
        report, _chunks = _ensure_editor_integrity_locked()
        confirmation = request.integrity_confirmation if request is not None else None
        if not is_source_integrity_admitted(report, confirmation):
            raise HTTPException(status_code=409, detail=report)
        admitted_snapshot = report["snapshot"]
        book_token = _get_readalong_book_token()
    # Phase B (no book lock): merge preference, validate, probe, resolve
    # policy. Heavy or failing work here must never mutate anything.
    from qwen_align import get_aligner_language_name
    from qwen_runtime import (get_qwen_capability, get_qwen_device_policy,
                              get_qwen_provider_digest,
                              get_qwen_runtime_identity)
    preference = _get_readaloud_timing_preference()
    merged = dict(preference)
    if request is not None:
        if request.timing_mode is not None:
            merged["timing_mode"] = request.timing_mode
        if request.timing_device is not None:
            merged["timing_device"] = request.timing_device
        if request.timing_language is not None:
            merged["timing_language"] = request.timing_language
    timing_language = merged["timing_language"]
    if timing_language == "":
        timing_language = None
        merged["timing_language"] = None
    capability = None
    policy = {"timing_mode": "chunk", "device": "cpu", "dtype": "float32",
              "cpu_only": True, "reason": "Chunk timing selected; low-resource CPU path."}
    # Reject an already-owned instance before probing. GPU conflicts
    # still depend on the effective policy and are checked atomically
    # in Phase C; guessing here would block legitimate CPU fallback.
    from core import is_task_running
    if is_task_running("readaloud_epub"):
        raise HTTPException(status_code=400, detail="EPUB read-aloud is already running.")
    if merged["timing_mode"] != "chunk":
        # Explicit qwen validates its purely local language string
        # BEFORE the expensive probe/digest; auto still resolves
        # the CPU chunk fallback BEFORE any Qwen-only language
        # validation, so a chunk-persisted unsupported language
        # cannot block the fallback. Either way refusal happens
        # before any preference mutation (Phase B never writes).
        if merged["timing_mode"] == "qwen" and isinstance(timing_language, str) and timing_language:
            try:
                timing_language = get_aligner_language_name(timing_language)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            merged["timing_language"] = timing_language
        capability = get_qwen_capability(ROOT_DIR)
        try:
            policy = get_qwen_device_policy(merged["timing_mode"],
                                            merged["timing_device"], capability)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if policy["timing_mode"] == "qwen":
            if isinstance(timing_language, str) and timing_language:
                try:
                    timing_language = get_aligner_language_name(timing_language, capability.get("languages"))
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
                # Canonicalize the persisted representation (en ->
                # English) so the UI select, receipts and the file
                # all agree. An explicit "" clear stays None.
                merged["timing_language"] = timing_language
    provider_digest = None
    runtime = None
    if policy["timing_mode"] == "qwen":
        # Reuse the capability-phase identity capture (same phase, same
        # interpreter): a second capture here could straddle a package
        # replacement and pin a mixed digest. The provider digest is
        # still computed once with the policy-pinned device/dtype.
        # Only a successful capability probe can select the Qwen policy.
        assert isinstance(capability, dict)
        runtime = capability.get("runtime_identity")
        if not isinstance(runtime, dict):
            try:
                runtime = get_qwen_runtime_identity(capability["python"])
            except (OSError, subprocess.TimeoutExpired, ValueError) as error:
                _raise_epub_timing_runtime_start_error(error)
        # Same-phase reuse (raw79): when the policy-pinned
        # device/dtype match the capability-phase selection, the
        # digest just streamed by get_qwen_capability in this same
        # phase is the selected-policy identity — reuse it instead
        # of streaming the model a second time. An explicit
        # cpu/cuda policy that differs still computes its own.
        if (policy["device"] == capability.get("device")
                and policy.get("dtype") == capability.get("dtype")
                and isinstance(capability.get("provider_digest"), str)):
            provider_digest = capability["provider_digest"]
        else:
            try:
                provider_digest = get_qwen_provider_digest(
                    capability["model_dir"],
                    runtime_identity={"qwen_asr_version": capability["qwen_asr_version"],
                                      "torch_version": capability.get("torch_version"),
                                      "device": policy["device"],
                                      "dtype": policy.get("dtype"),
                                      "identity": runtime},
                    _model_digest=capability.get("model_digest"))
            except (OSError, subprocess.TimeoutExpired, ValueError) as error:
                _raise_epub_timing_provider_start_error(error)
    timing = {"timing_mode": policy["timing_mode"], "device": policy["device"],
              "dtype": policy.get("dtype"), "language": timing_language,
              "provider_digest": provider_digest,
              "qwen_asr_version": (capability or {}).get("qwen_asr_version"),
              "torch_version": (capability or {}).get("torch_version"),
              "runtime": runtime,
              "capability": capability, "preference": dict(merged),
              "reason": policy["reason"]}
    # Resolve effective policy before the real shared claim. GPU admission
    # may release idle models, so no book transaction lock is held here.
    # Recheck the captured book/settings after reservation before persisting.
    claim_id = reserve_background_task("readaloud_epub", cpu_only=policy["cpu_only"])
    try:
        with ensure_book_state(DATA_DIR):
            current, _chunks = _ensure_editor_integrity_locked()
            if current["snapshot"] != admitted_snapshot:
                raise HTTPException(status_code=409, detail=(
                    "Source or editor chunks changed during start; retry the build."))
            if _get_readaloud_timing_preference() != preference:
                raise HTTPException(status_code=409, detail=(
                    "Timing settings changed during start; retry the build."))
            _pref_path = os.path.join(DATA_DIR, "readalong_timing.json")
            try:
                _prior_pref_bytes = _read_bounded_preference_bytes(_pref_path)
                _merged_pref_bytes = _save_readaloud_timing_preference(merged)
                if not isinstance(_merged_pref_bytes, bytes) or len(_merged_pref_bytes) > 16384:
                    raise ValueError("Timing writer did not return bounded committed bytes.")
            except Exception as error:
                logger.warning("Could not persist timing settings", exc_info=error)
                raise AppError(
                    409,
                    "Could not persist timing settings; no build started. Check the server log and verify the timing settings before retrying.",
                    key="error.epub.timing_persist_failed",
                ) from error
            state: dict[str, Any] = process_state["readaloud_epub"]
            # Initialize BEFORE scheduling (see _start_readalong_sidecar).
            state.pop("status", None)  # Clear the previous Windows cleanup failure.
            state["result"] = None
            state["logs"] = ["Starting EPUB read-aloud export..."]
            state["readalong_generation"] = int(state.get("readalong_generation") or 0) + 1
            state["readalong_book_token"] = book_token
            state["readalong_snapshot"] = admitted_snapshot
            generation = state["readalong_generation"]

            def task():
                state: dict[str, Any] = process_state["readaloud_epub"]
                if not _is_current_readalong_generation("readaloud_epub", generation):
                    return
                state["start_time"] = time.time()
                state["logs"] = ["Starting EPUB read-aloud export..."]
                try:
                    with ensure_book_state(DATA_DIR):
                        current, chunks = _ensure_editor_integrity_locked()
                        if current["snapshot"] != admitted_snapshot:
                            raise ValueError("Source or editor chunks changed after admission; review again.")
                    from core import get_gpu_task_environment, get_task_lease_descriptor
                    active_timing = dict(timing)
                    active_timing["task_lease_fd"] = get_task_lease_descriptor(state)
                    if active_timing.get("timing_mode") == "qwen":
                        active_timing["worker_env"] = get_gpu_task_environment(state, env={})
                        assert isinstance(active_timing["runtime"], dict)
                        assert isinstance(active_timing["capability"], dict)
                        # Re-observe the pinned interpreter and model before
                        # launching the worker: a replaced interpreter or
                        # model after admission refuses without inference.
                        from qwen_runtime import (get_qwen_provider_digest,
                                                   get_qwen_runtime_digest,
                                                   get_qwen_runtime_identity)
                        try:
                            runtime_now = get_qwen_runtime_identity(
                                active_timing["runtime"]["python"],
                                cancel_check=lambda: state.get("cancel", False))
                        except ValueError as error:
                            if state.get("cancel", False) and "cancelled" in str(error).lower():
                                raise ExportCancelled("Export cancelled") from error
                            raise RuntimeError(str(error)) from error
                        if (get_qwen_runtime_digest(runtime_now)
                                != active_timing["runtime"].get("runtime_digest")):
                            raise RuntimeError(
                                "Qwen runtime changed after admission (interpreter "
                                "or package replaced); refusing to align.")
                        try:
                            current_digest = get_qwen_provider_digest(
                                active_timing["capability"]["model_dir"],
                                runtime_identity={
                                    "qwen_asr_version": active_timing.get("qwen_asr_version"),
                                    "torch_version": active_timing.get("torch_version"),
                                    "device": active_timing.get("device"),
                                    "dtype": active_timing.get("dtype"),
                                    "identity": runtime_now},
                                cancel_check=lambda: state.get("cancel", False))
                        except ValueError as error:
                            if state.get("cancel", False) and "cancelled" in str(error).lower():
                                raise ExportCancelled("Export cancelled") from error
                            raise RuntimeError(str(error)) from error
                        if current_digest != active_timing.get("provider_digest"):
                            raise RuntimeError(
                                "Qwen provider changed after admission (model or "
                                "interpreter replaced); refusing to align.")
                    from readalong_export import build_epub_export
                    success, msg = build_epub_export(
                        project_manager,
                        lambda: state.get("cancel", False),
                        lambda m: state["logs"].append(get_path_free_text(m)) if _is_current_readalong_generation(
                            "readaloud_epub", generation) else None,
                        chunks=chunks, timing=active_timing)
                    if not _is_current_readalong_generation("readaloud_epub", generation):
                        return
                    state["result"] = _get_epub_export_task_result(success, msg)
                    if success:
                        state["logs"].append(f"EPUB read-aloud complete: {msg}")
                    elif msg == "Export cancelled":
                        state["logs"].append("EPUB read-aloud cancelled: Export cancelled")
                    else:
                        state["logs"].append(f"EPUB read-aloud failed: {get_shareable_text(msg)}")
                except Exception as e:
                    if _is_current_readalong_generation("readaloud_epub", generation):
                        state["result"] = _readalong_task_error(e)
                        state["logs"].append('EPUB read-aloud cancelled' if isinstance(
                            e, (ExportCancelled, AudioGenerationCancelled))
                            else f"EPUB read-aloud error: {get_task_failure_text(e)}")
                    if isinstance(e, WindowsOwnerCleanupError):
                        raise
                finally:
                    if _is_current_readalong_generation("readaloud_epub", generation):
                        _save_readaloud_log(state)
                        state["running"] = False
                        state["cancel"] = False

    except BaseException:
        release_gpu_task_claim("readaloud_epub", claim_id, pending_only=True)
        raise

    try:
        register_claimed_background_task(background_tasks, "readaloud_epub", claim_id, task)
    except BaseException as registration_error:
        release_gpu_task_claim("readaloud_epub", claim_id, pending_only=True)
        # Stale-owner fence: rollback is bound to the original book
        # token, captured generation, and still-owned merged
        # preference bytes, under the same book-state lock. If any
        # of them changed (a successor start or an external write),
        # restoring would clobber the successor — preserve it and
        # surface the original error with an honest explanation.
        stale_reason = None
        try:
            with ensure_book_state(DATA_DIR):
                try:
                    if _get_readalong_book_token() != book_token:
                        stale_reason = "the book identity changed"
                    elif process_state["readaloud_epub"].get("readalong_generation") != generation:
                        stale_reason = "a newer start owns this book now"
                    elif _read_bounded_preference_bytes(_pref_path) != _merged_pref_bytes:
                        stale_reason = "the timing preference changed after this start persisted it"
                except Exception as verify_error:
                    stale_reason = "ownership could not be verified (%s)" % verify_error
                if stale_reason is not None:
                    raise RuntimeError(
                        "Start registration failed (%s); timing-preference "
                        "rollback was skipped because %s. The successor "
                        "preference was preserved; no stale state was "
                        "restored." % (registration_error, stale_reason)) from registration_error
                _restore_readaloud_timing_preference_bytes(
                    _pref_path, _prior_pref_bytes)
        except RuntimeError:
            raise
        except (OSError, ValueError) as rollback_error:
            # Explicit, never silent: under failed I/O the merged
            # preference remains on disk and must not be promised
            # restored. The original registration failure stays in
            # the exception chain.
            raise RuntimeError(
                "Start registration failed and timing-preference "
                "rollback also failed (%s). Restoration could not be "
                "confirmed; verify settings before retrying the build."
                % rollback_error) from rollback_error
        raise
    process_state["readaloud_epub"]["task_claim_id"] = claim_id
    return {"status": "started", "task_name": "readaloud_epub",
            "claim_id": claim_id, "book_token": book_token,
            "preference": dict(merged), "timing_mode": policy["timing_mode"], "timing_device": policy["device"]}


@router.post("/api/readaloud_epub/cancel")
async def cancel_readaloud_epub(request: Optional[ReadalongCancelRequest] = None):
    claim_id = request.claim_id if request is not None else None
    book_token = request.book_token if request is not None else None
    return await asyncio.to_thread(
        _cancel_cpu_export, 'readaloud_epub', 'No EPUB read-aloud export is running.',
        expected_claim_id=claim_id, expected_book_token=book_token)


def _raise_epub_size_limit(error):
    raise AppError(409, "EPUB grew beyond its size limit.", key="error.epub.size_limit") from error


def _raise_epub_readaloud_invalid(error, *, receipt=False):
    if receipt:
        logger.warning("EPUB read-aloud receipt is invalid", exc_info=error)
        raise AppError(
            409,
            "EPUB read-aloud receipt is invalid. Check the server log and rebuild the EPUB read-aloud.",
            key="error.epub.receipt_invalid",
        ) from error
    logger.warning("EPUB read-aloud is invalid", exc_info=error)
    raise AppError(
        409,
        "EPUB read-aloud is invalid. Check the server log and rebuild the EPUB read-aloud.",
        key="error.epub.invalid",
    ) from error


def _raise_readalong_sidecar_invalid(error):
    logger.warning("Read-along sidecar is invalid", exc_info=error)
    raise AppError(
        409,
        "Read-along sidecar is invalid. Check the server log and rebuild the read-along sidecar.",
        key="error.readalong.sidecar_invalid",
    ) from error


def _raise_epub_retained_source_unavailable(error):
    logger.warning("EPUB read-aloud retained source is unavailable", exc_info=error)
    raise AppError(
        409,
        "EPUB read-aloud retained source is unavailable. Check the server log and rebuild the EPUB read-aloud.",
        key="error.epub.retained_source_unavailable",
    ) from error


def _raise_epub_timing_language_unavailable(error):
    logger.warning("EPUB read-aloud timing language is unavailable", exc_info=error)
    raise AppError(
        409,
        "EPUB read-aloud timing language is unavailable. Check the server log and rebuild it.",
        key="error.epub.timing_language_unavailable",
    ) from error


def _raise_epub_timing_runtime_unavailable(error):
    logger.warning("EPUB read-aloud timing runtime is unavailable", exc_info=error)
    raise AppError(
        409,
        "EPUB read-aloud timing runtime is unavailable. Check the server log and rebuild it with current timing settings.",
        key="error.epub.timing_runtime_unavailable",
    ) from error


def _raise_epub_timing_provider_unavailable(error):
    logger.warning("EPUB read-aloud timing provider check failed", exc_info=error)
    raise AppError(
        409,
        "EPUB read-aloud timing provider could not be verified. Check the server log and rebuild the EPUB read-aloud.",
        key="error.epub.timing_provider_unavailable",
    ) from error


def _raise_epub_timing_runtime_start_error(error):
    from qwen_runtime import _is_runtime_io_error
    if _is_runtime_io_error(error):
        logger.warning("EPUB read-aloud timing runtime is unavailable", exc_info=error)
        raise AppError(
            400,
            "EPUB read-aloud timing runtime is unavailable; no build started. Check the server log and verify the timing settings before retrying.",
            key="error.epub.timing_runtime_start_unavailable",
        ) from error
    logger.warning("EPUB read-aloud timing runtime check failed", exc_info=error)
    raise AppError(
        400,
        "EPUB read-aloud timing runtime is invalid; no build started. Check the server log and verify the timing settings before retrying.",
        key="error.epub.timing_runtime_start_invalid",
    ) from error


def _raise_epub_timing_provider_start_error(error):
    from qwen_runtime import _is_runtime_io_error
    if _is_runtime_io_error(error):
        logger.warning("EPUB read-aloud timing provider check failed", exc_info=error)
        raise AppError(
            400,
            "EPUB read-aloud timing provider could not be verified; no build started. Check the server log and verify the timing settings before retrying.",
            key="error.epub.timing_provider_start_unavailable",
        ) from error
    logger.warning("EPUB read-aloud timing provider check rejected", exc_info=error)
    raise AppError(
        400,
        "EPUB read-aloud timing provider is invalid; no build started. Check the server log and verify the timing settings before retrying.",
        key="error.epub.timing_provider_start_invalid",
    ) from error


def _validated_epub_bytes():
    """Read, scope-fence and receipt-check the EPUB; return (receipt, raw)."""
    from readalong_export import (get_epub_output_path, get_epub_receipt_output_path,
                                  get_validated_epub_receipt)
    from epub_readaloud import validate_epub_readaloud
    from readalong_sidecar import get_audio_file_sha256
    path = get_epub_output_path(DATA_DIR)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="EPUB read-aloud not found. Build it from the Result tab first.")
    require_scope_export_current(DATA_DIR, path)
    receipt_path = get_epub_receipt_output_path(DATA_DIR)
    if not os.path.exists(receipt_path):
        raise HTTPException(status_code=409, detail="EPUB read-aloud has no receipt. Rebuild the EPUB read-aloud.")
    require_scope_export_current(DATA_DIR, receipt_path)
    try:
        receipt = get_validated_epub_receipt(_read_bounded_preference_bytes(
            receipt_path, file_description="EPUB read-aloud receipt"))
    except (ValueError, OSError) as error:
        _raise_epub_readaloud_invalid(error, receipt=True)
    from export_quality import ensure_export_file
    from audio_source_io import EpubSizeLimitError, read_bounded_audio_hash
    try:
        with ensure_export_file(path) as (stream, version):
            require_scope_export_current(DATA_DIR, path, expected_version=list(version))
            digest, size = read_bounded_audio_hash(stream, version[2], lambda: None, epub=True)
            if size != version[2] or digest != receipt["epub_sha256"]:
                raise HTTPException(status_code=409, detail="EPUB read-aloud does not match its receipt. Rebuild the EPUB read-aloud.")
            stream.seek(0)
            raw = stream.read(version[2] + 1)
            if len(raw) != version[2]:
                raise ValueError("Finished EPUB changed while reading.")
    except EpubSizeLimitError as error:
        _raise_epub_size_limit(error)
    except (ValueError, OSError) as error:
        _raise_epub_readaloud_invalid(error)
    if hashlib.sha256(raw).hexdigest() != receipt["epub_sha256"]:
        raise HTTPException(status_code=409, detail="EPUB read-aloud does not match its receipt. Rebuild the EPUB read-aloud.")
    # Structural validation on download: rejects truncated or dangling
    # overlays rather than serving a broken read-aloud.
    try:
        validate_epub_readaloud(raw)
    except (ValueError, OSError) as error:
        _raise_epub_readaloud_invalid(error)
    if not os.path.isfile(AUDIOBOOK_PATH):
        raise HTTPException(status_code=409, detail="EPUB read-aloud needs its MP3; rebuild the EPUB read-aloud.")
    try:
        current_sha, _size = get_audio_file_sha256(AUDIOBOOK_PATH)
    except (ValueError, OSError) as error:
        _raise_epub_readaloud_invalid(error)
    if receipt["audio_sha256"] != current_sha:
        raise HTTPException(status_code=409, detail="EPUB read-aloud does not match the current exported audio. Rebuild the EPUB read-aloud.")
    # Cheap-first (V50): the book/source/settings identity fence
    # (small files only) runs BEFORE the heavy timing probe+hash,
    # so a stale artifact is refused without ever paying for it.
    # Heavy timing probing stays outside the book lock; the
    # preference snapshot is re-read under the lock cheaply and any
    # drift between the reads fails closed.
    with ensure_book_state(DATA_DIR):
        _require_readalong_identity_current(receipt, "EPUB read-aloud")
        state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}) or {}
        input_path = state.get("input_file_path")
        if not isinstance(input_path, str) or not input_path:
            raise HTTPException(status_code=409, detail="EPUB read-aloud source is unavailable.")
        from publication_source import get_publication_source_capture
        try:
            publication_before = get_publication_source_capture(input_path)
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=409, detail="EPUB read-aloud source provenance is unavailable.") from error

    _timing_preference_before = _get_readaloud_timing_preference()
    _require_readaloud_timing_current(receipt)
    _timing_preference_after = _get_readaloud_timing_preference()
    if _timing_preference_before != _timing_preference_after:
        raise HTTPException(status_code=409, detail=(
            "EPUB read-aloud timing settings changed during download; rebuild it."))
    # Resolve/hash outside the book lock; the final identity and provenance
    # fence below rejects concurrent book or source-publication changes.
    # resolve_saved_book_origin is lock-free; the receipt hash, not the binding,
    # remains the authority (the binding only supplies a candidate), and a
    # mismatch falls back to the bounded scan inside the shared lookup.
    from readalong_export import (get_retained_epub_receipt_sha256,
                                  get_verified_retained_epub)
    try:
        get_verified_retained_epub(
            input_path, get_retained_epub_receipt_sha256(receipt),
            data_dir=DATA_DIR, uploads_dir=UPLOADS_DIR)
    except EpubSizeLimitError as error:
        _raise_epub_size_limit(error)
    except OSError as error:
        _raise_epub_retained_source_unavailable(error)
    except ValueError as error:
        if isinstance(error.__cause__, OSError):
            _raise_epub_retained_source_unavailable(error)
        raise HTTPException(status_code=409, detail="EPUB read-aloud retained source is unavailable: %s" % error) from error
    with ensure_book_state(DATA_DIR):
        _require_readalong_identity_current(receipt, "EPUB read-aloud")
        if _get_readaloud_timing_preference() != _timing_preference_after:
            raise HTTPException(status_code=409, detail=(
                "EPUB read-aloud timing settings changed during download; rebuild it."))
        current_state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}) or {}
        try:
            publication_after = get_publication_source_capture(current_state.get("input_file_path"))
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=409, detail="EPUB read-aloud source provenance changed during download.") from error
        if publication_after != publication_before:
            raise HTTPException(status_code=409, detail="EPUB read-aloud source provenance changed during download; rebuild it.")
    return receipt, raw


@router.get("/api/readaloud_epub")
async def download_readaloud_epub():
    with translate_book_storage_errors():
        _receipt, raw = await asyncio.to_thread(_validated_epub_bytes)
    return Response(raw, media_type="application/epub+zip",
                    headers={'Content-Disposition': 'attachment; filename="readaloud.epub"',
                             'Cache-Control': 'no-store'})


@router.get("/api/readaloud_epub/audio")
async def download_readaloud_epub_audio():
    def load():
        receipt, _raw = _validated_epub_bytes()
        return _serve_bound_audio(receipt["audio_sha256"], "audiobook.mp3",
                                  "EPUB read-aloud")
    with translate_book_storage_errors():
        return await asyncio.to_thread(load)
