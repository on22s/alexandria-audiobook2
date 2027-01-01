"""Audio merge, Audacity, ZIP, M4B publication, and chapter export routes for the Editor."""
import asyncio
import os
import time
from json_depth import SCRIPT_MAX_JSON_DEPTH, check_json_depth, loads_bounded
from audio_generation_owner import AudioGenerationCancelled
from merge_integrity import is_source_integrity_admitted
from pathlib import Path
from diagnostics import get_redacted_credentials, get_shareable_text, get_task_failure_text
from review_startup import get_path_free_text
from book_state_transaction import (
    allow_damaged_export_records,
    ensure_book_state,
    raise_if_book_journal_invalid,
)
from voice_storage import raise_book_fault, translate_book_storage_errors
from windows_subprocess_owner import WindowsOwnerCleanupError
from typing import Annotated, Any, List, Optional
import core
from core import (
    ScriptJSONRoute,
    AppError,
    AUDIOBOOK_PATH,
    DATA_DIR,
    M4B_PATH,
    SCRIPT_PATH,
    schedule_claimed_background_task,
    update_claimed_task_state,
    project_manager,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field, StrictInt, StrictBool
from publication_preview import get_publication_review, get_publication_preview, get_publication_selection
from audio_mastering import MasteringOptions
from export_quality import ExportQualityOptions
from export_publication import get_export_editor_revision
from project_scope_exports import (
    get_export_reader_identity,
    open_current_export_reader,
    require_scope_export_current,
)
from export_download import ExportFileResponse
from book_placeholder import is_book_placeholder
from json_metadata import safe_load_json
from utils import is_path_inside, is_windows_reserved_device_name
from project import (
    CHAPTER_EXPORT_DIR,
    CHAPTER_TEMPLATE_FIELDS,
    DEFAULT_CHAPTER_TEMPLATE,
    get_chapter_export_rows,
    get_chapter_selection,
)
from routers.voices import get_script_speaker
from tts import voice_category, get_chunk_render_voice_selection, get_ensemble_member_names, ExportCancelled
from timeline_anchors import resolve_timeline_anchors
from m4b_metadata import PublicationCoverSelection
from ariel_render_errors import _set_audio_task_state, get_export_task_error, get_export_task_result
from ariel_editor_views import _ensure_editor_integrity_locked
from ariel_export_helpers import (
    MergeRequest,
    _assert_export_admission_locked,
    _cancel_cpu_export,
    _chapter_preview_with_rows,
    _require_export_chunks,
    _require_export_download,
    _reserve_export_task,
    build_zip_download,
    ensure_export_mastering_context,
    get_export_quality_attempt,
    record_export_quality_error,
)

router = APIRouter(route_class=ScriptJSONRoute)
# core infers each task record from its first values, which is narrower than what a task stores.
process_state: dict[str, Any] = core.process_state


@router.post("/api/merge")
async def merge_audio_endpoint(background_tasks: BackgroundTasks, request: Optional[MergeRequest] = None):
    return await asyncio.to_thread(_start_merge_audio, background_tasks, request)


def _start_merge_audio(background_tasks, request):
    with ensure_book_state(DATA_DIR):
        report, _chunks = _ensure_editor_integrity_locked()
        confirmation = request.integrity_confirmation if request is not None else None
        if not is_source_integrity_admitted(report, confirmation):
            raise HTTPException(status_code=409, detail=report)
        admitted_snapshot = report["snapshot"]

        def task():
            # Every public-state write below is claim-aware: once a successor
            # owns "audio", this obsolete worker must not clobber its status,
            # cancel flag, logs or running state (R4/R6).
            _set_audio_task_state(start_time=time.time(),
                                      logs_append=None, logs=["Starting merge..."],
                                      status="running", error=None)
            quality_attempt = None

            def log(message):
                _set_audio_task_state(logs_append=get_path_free_text(message))

            try:
                with ensure_book_state(DATA_DIR):
                    current, chunks = _ensure_editor_integrity_locked()
                    if current["snapshot"] != admitted_snapshot:
                        raise ValueError("Source or editor chunks changed after merge admission; review again.")
                quality_attempt = get_export_quality_attempt(request, process_state["audio"])
                success, msg = project_manager.merge_audio(
                    cancel_check=lambda: process_state["audio"]["cancel"],
                    progress_callback=log,
                    chunks=chunks, **ensure_export_mastering_context(request, process_state["audio"]),
                    **quality_attempt.kwargs)
                quality_attempt.finish(success, msg)
                if success:
                    _set_audio_task_state(status="done",
                                              logs_append=f"Merge complete: {get_path_free_text(msg)}")
                elif msg == "Merge cancelled":
                    _set_audio_task_state(status="cancelled",
                                              logs_append="Merge cancelled")
                else:
                    reason = get_shareable_text(msg)
                    _set_audio_task_state(status="failed", error=reason,
                                              logs_append=f"Merge failed: {reason}")
            except Exception as e:
                record_export_quality_error(quality_attempt, e)
                cancelled = isinstance(e, (ExportCancelled, AudioGenerationCancelled))
                reason = None if cancelled else get_task_failure_text(e)
                _set_audio_task_state(
                    status="cancelled" if cancelled else "failed", error=reason,
                    logs_append='Merge cancelled' if cancelled else f"Merge error: {reason}")
                if isinstance(e, WindowsOwnerCleanupError):
                    raise
            finally:
                # Release owns running-state removal only for the live claim;
                # clearing cancel here must not erase a successor's request.
                _set_audio_task_state(running=False, cancel=False)

        # Keep the existing atomic owned GPU/TTS admission after integrity approval.
    schedule_claimed_background_task(background_tasks, "audio", task)
    return {"status": "started"}


@router.post("/api/export_audacity")
async def export_audacity_endpoint(background_tasks: BackgroundTasks):
    # Atomic check-and-set on the request thread (closes the double-start TOCTOU
    # where two rapid POSTs both pass a plain running check before either sets it).
    # audacity_export is a NON_GPU_TASK, so this only guards against self-double-start.

    admission = await asyncio.to_thread(_require_export_chunks)

    def task():
        process_state["audacity_export"]["logs"] = ["Starting Audacity export..."]
        quality_attempt = None
        try:
            quality_attempt = get_export_quality_attempt(None, process_state["audacity_export"],
                audacity=True, expected_token=admission.token)
            success, msg = project_manager.export_audacity(
                progress_callback=lambda m: process_state["audacity_export"]["logs"].append(get_path_free_text(m)),
                **quality_attempt.kwargs)
            quality_attempt.finish(success, msg)
            process_state["audacity_export"]["result"] = get_export_task_result(success, msg)
            if success:
                process_state["audacity_export"]["logs"].append(f"Export complete: {get_path_free_text(msg)}")
            else:
                process_state["audacity_export"]["logs"].append(f"Export failed: {get_shareable_text(msg)}")
        except Exception as e:
            record_export_quality_error(quality_attempt, e)
            process_state["audacity_export"]["result"] = get_export_task_error(e)
            process_state["audacity_export"]["logs"].append(f"Export error: {get_task_failure_text(e)}")
        finally:
            process_state["audacity_export"]["running"] = False

    await asyncio.to_thread(_reserve_export_task, background_tasks,
                            "audacity_export", admission, task)
    process_state["audacity_export"]["result"] = None
    return {"status": "started"}


@router.get("/api/export_zip")
async def export_zip():
    expected = get_export_reader_identity(DATA_DIR)
    return await asyncio.to_thread(_build_export_zip_response, expected=expected)


def _build_export_zip_response(expected=None):
    """One zip of whatever exported audio exists (MP3, M4B); 404 when nothing does."""
    members = [(path, name) for path, name in ((AUDIOBOOK_PATH, "audiobook.mp3"), (M4B_PATH, "audiobook.m4b"))
               if os.path.exists(path) and not is_book_placeholder(path)]
    if not members:
        raise HTTPException(status_code=404, detail="No exported audio found. Merge or export first.")
    for path, _name in members:
        require_scope_export_current(DATA_DIR, path)
    return build_zip_download(members, "alexandria_export.zip",
                              fence_root=DATA_DIR, expected=expected)


@router.get("/api/export_audacity")
async def get_audacity_export():
    zip_path = os.path.join(DATA_DIR, "audacity_export.zip")
    expected = get_export_reader_identity(DATA_DIR)
    _require_export_download(zip_path, "Audacity export not found. Generate it first.")
    require_scope_export_current(DATA_DIR, zip_path)
    stream = await asyncio.to_thread(open_current_export_reader, DATA_DIR,
                                      zip_path, expected=expected)
    return ExportFileResponse(zip_path, filename="audacity_export.zip",
                              media_type="application/zip", stream=stream)


def get_unready_export_speakers(admitted_rows):
    """Read readiness without treating unusable state as an empty roster.

    Admitted rows are immutable evidence captured under the selection token;
    never reread a different book's chunks for a request that already admitted
    its rows. The legacy script fallback applies only to a genuinely absent
    snapshot/journal pair, never to a storage read failure or an empty book.
    """
    script = safe_load_json(SCRIPT_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH, raise_on_recursion=True)
    voices = safe_load_json(os.path.join(DATA_DIR, "voice_config.json"), raise_on_recursion=True)
    if not isinstance(script, list):
        raise HTTPException(status_code=503, detail="Export readiness unavailable: active script must be a JSON array")
    if not isinstance(voices, dict):
        raise HTTPException(status_code=503, detail="Export readiness unavailable: voice config must be a JSON object")
    for speaker, config in voices.items():
        if not isinstance(config, dict):
            raise HTTPException(status_code=503, detail=f"Export readiness unavailable: voice config for {speaker} must be an object")
    chunks = admitted_rows
    if chunks is None and not any(config.get("version_timeline") for config in voices.values()):
        chunks = script
    if not isinstance(chunks, list) or any(not isinstance(chunk, dict) for chunk in chunks):
        raise HTTPException(status_code=503, detail="Export readiness unavailable: rebuild the active chunks")
    voices = resolve_timeline_anchors(voices, chunks)
    missing = set()
    try:
        for index, chunk in enumerate(chunks):
            speaker = get_script_speaker(chunk)
            if not speaker:
                continue
            canonical, effective, _ = get_chunk_render_voice_selection(
                voices, speaker, chunk, index)
            config = effective.get(canonical) or {}
            if not config.get("ready"):
                missing.add(speaker)
            if voice_category(config) == "ensemble":
                for member in get_ensemble_member_names(config):
                    if not (effective.get(member) or {}).get("ready"):
                        missing.add(speaker)
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(status_code=503, detail="Export readiness unavailable: invalid effective voice configuration") from exc
    missing = sorted(missing)
    return missing


async def validate_export_readiness(require_ready, admission):
    def check():
        with ensure_book_state(DATA_DIR, recover=False):
            # Validate the admitted book before reading readiness: a completed
            # switch must never report another book's unready speakers.
            _assert_export_admission_locked(admission)
            if require_ready:
                missing = get_unready_export_speakers(admission.rows)
                _assert_export_admission_locked(admission)
                if missing:
                    raise HTTPException(status_code=409, detail={
                        "message": "Mark every speaker ready before exporting.", "speakers": missing})
    try:
        await asyncio.to_thread(check)
    except (ValueError, OSError, RecursionError) as error:
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error


class PublicationSelectionRequest(PublicationCoverSelection):
    title_index: Annotated[int, Field(strict=True, ge=0, le=31)] | None = None
    author_index: Annotated[int, Field(strict=True, ge=0, le=31)] | None = None
    select_cover: StrictBool = False


def _get_publication_review_sync(selection=None):
    try:
        with allow_damaged_export_records(), ensure_book_state(DATA_DIR, recover=False):
            review = get_publication_review(DATA_DIR)
            return (get_publication_selection(review, selection.model_dump()) if selection is not None
                    else get_publication_preview(review))
    except (OSError, ValueError, RecursionError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)[:500]) from error


@router.get('/api/m4b_publication')
async def preview_m4b_publication():
    return await asyncio.to_thread(_get_publication_review_sync)


def _get_uploaded_cover_preview_sync(data_dir, expected_book_token, sha256):
    from book_state_transaction import get_book_operation_token
    from m4b_cover import MAX_COVER_BYTES, get_validated_cover_bytes
    from project_scope_files import capture_scope_file
    try:
        with ensure_book_state(data_dir, recover=False):
            if get_book_operation_token(data_dir) != expected_book_token:
                raise ValueError('Selected book changed')
            facts, raw = capture_scope_file(data_dir, 'm4b_cover.jpg',
                limit=MAX_COVER_BYTES, include_bytes=True)
            if not raw or facts['sha256'] != sha256:
                raise ValueError('Selected cover changed')
            media_type = 'image/png' if raw.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
            get_validated_cover_bytes(raw, media_type)
            current, _ = capture_scope_file(data_dir, 'm4b_cover.jpg', limit=MAX_COVER_BYTES)
            if current != facts or get_book_operation_token(data_dir) != expected_book_token:
                raise ValueError('Selected cover or book changed')
            return raw, media_type
    except (OSError, ValueError, RecursionError) as error:
        raise HTTPException(status_code=409,
            detail='Selected cover is unavailable or changed. Refresh cover options.',
            headers={'Cache-Control': 'no-store'}) from error


@router.get('/api/m4b_cover/preview')
async def preview_uploaded_m4b_cover(
        expected_book_token: str = Query(pattern=r'^[0-9a-f]{64}$', max_length=64),
        sha256: str = Query(pattern=r'^[0-9a-f]{64}$', max_length=64)):
    data_dir = DATA_DIR
    raw, media_type = await asyncio.to_thread(_get_uploaded_cover_preview_sync,
        data_dir, expected_book_token, sha256)
    return Response(raw, media_type=media_type,
        headers={'Cache-Control': 'no-store'})


@router.post('/api/m4b_publication/resolve')
async def resolve_m4b_publication(request: PublicationSelectionRequest):
    return await asyncio.to_thread(_get_publication_review_sync, request)


class M4bExportRequest(BaseModel):
    level_narrator: StrictBool = False
    export_quality: Optional[ExportQualityOptions] = None
    mastering: Optional[MasteringOptions] = None
    per_chunk_chapters: bool = False
    title: str | None = Field(default=None, max_length=20000)
    author: str | None = Field(default=None, max_length=20000)
    narrator: str | None = Field(default=None, max_length=20000)
    year: str | None = Field(default=None, max_length=20000)
    description: str | None = Field(default=None, max_length=20000)
    source_cover: PublicationCoverSelection | None = None
    expected_book_token: str | None = Field(default=None, strict=True, pattern=r'^[0-9a-f]{64}$')
    require_ready: bool = False


@router.post("/api/merge_m4b")
async def merge_m4b_endpoint(request: M4bExportRequest, background_tasks: BackgroundTasks):
    # Journal readability is authoritative: report a stale book before optional
    # readiness, which would otherwise mask it with an unrelated speaker list.
    admission = await asyncio.to_thread(_require_export_chunks)
    await validate_export_readiness(request.require_ready, admission)
    # Atomic check-and-set on the request thread (closes the double-start TOCTOU
    # where two rapid POSTs both pass a plain running check before either sets it).

    def task():
        process_state["m4b_export"]["logs"] = ["Starting M4B export..."]
        quality_attempt = None
        try:
            quality_attempt = get_export_quality_attempt(request, process_state["m4b_export"],
                expected_token=admission.token)
            meta = {name: getattr(request, name) for name in ('title', 'author', 'narrator', 'year', 'description')
                    if getattr(request, name) is not None}
            meta['cover_path'] = os.path.join(DATA_DIR, 'm4b_cover.jpg') if os.path.exists(os.path.join(DATA_DIR, 'm4b_cover.jpg')) else ''
            publication_options = {}
            if request.source_cover is not None:
                publication_options['source_cover'] = request.source_cover.model_dump()
            if request.expected_book_token is not None:
                publication_options['expected_book_token'] = request.expected_book_token
            if request.require_ready:
                publication_options['expected_editor_revision'] = get_export_editor_revision(
                    admission.token, admission.rows)
            success, msg = project_manager.merge_m4b(
                per_chunk_chapters=request.per_chunk_chapters, metadata=meta,
                cancel_check=lambda: process_state["m4b_export"].get("cancel", False),
                progress_callback=lambda message: process_state["m4b_export"]["logs"].append(get_path_free_text(message)),
                **ensure_export_mastering_context(request, process_state["m4b_export"]),
                **publication_options,
                **quality_attempt.kwargs)
            quality_attempt.finish(success, msg)
            process_state["m4b_export"]["result"] = get_export_task_result(success, msg)
            if success:
                process_state["m4b_export"]["logs"].append(f"Export complete: {get_path_free_text(msg)}")
            else:
                process_state["m4b_export"]["logs"].append(f"Export failed: {get_shareable_text(msg)}")
        except Exception as e:
            record_export_quality_error(quality_attempt, e)
            process_state["m4b_export"]["result"] = get_export_task_error(e)
            process_state["m4b_export"]["logs"].append(f"Export error: {get_task_failure_text(e)}")
            if isinstance(e, WindowsOwnerCleanupError):
                raise
        finally:
            process_state["m4b_export"]["running"] = False

    await asyncio.to_thread(_reserve_export_task, background_tasks,
                            "m4b_export", admission, task)
    process_state["m4b_export"].pop("status", None)
    process_state["m4b_export"]["result"] = None
    return {"status": "started"}


@router.post("/api/merge_m4b/cancel")
async def cancel_m4b_export():
    return await asyncio.to_thread(_cancel_cpu_export, 'm4b_export', 'No M4B export is running.')


class ChapterExportRequest(BaseModel):
    level_narrator: StrictBool = False
    export_quality: Optional[ExportQualityOptions] = None
    mastering: Optional[MasteringOptions] = None
    format: str = "mp3"
    per_chunk_chapters: bool = False
    template: str = DEFAULT_CHAPTER_TEMPLATE
    padding: int = Field(2, ge=0, le=6)
    book_name: str = ""
    series_name: str = ""
    volume_number: str = ""
    chapters: Optional[List[StrictInt]] = None     # indices to export; None = all
    changed_only: bool = False     
    require_ready: bool = False


def _chapter_export_dir():
    return os.path.join(DATA_DIR, CHAPTER_EXPORT_DIR)


@router.post("/api/export_chapters")
async def export_chapters(request: ChapterExportRequest, background_tasks: BackgroundTasks):
    """Write chapters as separate MP3/WAV files (CPU only, no GPU lock)."""
    if request.format not in ("mp3", "wav"):
        raise HTTPException(status_code=400, detail="format must be mp3 or wav")
    admission = await asyncio.to_thread(_require_export_chunks)
    await validate_export_readiness(request.require_ready, admission)
    chapters = request.chapters
    if chapters is not None:
        try:
            preview = await asyncio.to_thread(
                _chapter_preview_with_rows, admission,
                fmt=request.format, per_chunk_chapters=request.per_chunk_chapters,
                template=request.template, padding=request.padding,
                book_name=request.book_name, series_name=request.series_name,
                volume_number=request.volume_number)
            # Book chapter numbers: a chapter is selectable once it has audio (#1921).
            chapters = get_chapter_selection(chapters, {row["number"] - 1 for row in preview})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    state = process_state["chapter_export"]

    def task():
        # A superseded chapter worker (replaced claim) must not overwrite a
        # successor's result, logs, running bit or acknowledged cancel, in the
        # body or in the finally block (F08). Direct/legacy callers with no
        # bound claim keep the historical write.
        def publish(**fields):
            if update_claimed_task_state("chapter_export", **fields) is None:
                state.update(fields)

        def log(message):
            message = get_path_free_text(message)
            if update_claimed_task_state("chapter_export", logs_append=message) is None:
                state.setdefault("logs", []).append(message)

        publish(logs=["Starting chapter export..."])
        quality_attempt = None
        try:
            quality_attempt = get_export_quality_attempt(request, state,
                expected_token=admission.token)
            # Chapter indices refer to the previewed row order even when
            # speaker readiness is optional.
            expected_editor_revision = (get_export_editor_revision(admission.token, admission.rows)
                                        if request.require_ready or chapters is not None else None)
            success, msg = project_manager.export_chapters(
                fmt=request.format, per_chunk_chapters=request.per_chunk_chapters,
                template=request.template, padding=request.padding,
                book_name=request.book_name, series_name=request.series_name,
                volume_number=request.volume_number, chapters=chapters,
                changed_only=request.changed_only,
                expected_editor_revision=expected_editor_revision,
                progress_callback=log,
                cancel_check=lambda: state["cancel"], **ensure_export_mastering_context(request, state),
                **quality_attempt.kwargs)
            quality_attempt.finish(success, msg)
            publish(result=get_export_task_result(success, msg))
            log(f"Export complete: {msg}" if success else f"Export failed: {get_redacted_credentials(msg)}")
        except Exception as e:
            record_export_quality_error(quality_attempt, e)
            publish(result=get_export_task_error(e))
            log(f"Export error: {get_task_failure_text(e)}")
            if isinstance(e, WindowsOwnerCleanupError):
                raise
        finally:
            publish(running=False, cancel=False)

    await asyncio.to_thread(_reserve_export_task, background_tasks,
                            "chapter_export", admission, task)
    state.pop("status", None)
    state["result"] = None
    return {"status": "started"}


@router.post("/api/export_chapters/cancel")
async def cancel_chapter_export():
    return await asyncio.to_thread(_cancel_cpu_export, 'chapter_export', 'No chapter export is running.')


@router.get("/api/export_chapters/preview")
async def preview_chapter_filenames(format: str = "mp3", per_chunk_chapters: bool = False,
                                    template: str = DEFAULT_CHAPTER_TEMPLATE, padding: int = 2,
                                    book_name: str = "", series_name: str = "",
                                    volume_number: str = "", chapters: Annotated[Optional[List[int]], Query()] = None,
                                    changed_only: bool = False, require_ready: bool = False,
                                    level_narrator: bool = False,
                                    mastering: Annotated[Optional[str], Query(max_length=512)] = None):
    """The selected filenames an export would write after existing-file reuse."""
    if format not in ("mp3", "wav"):
        raise HTTPException(status_code=400, detail="format must be mp3 or wav")
    if not 0 <= padding <= 6:
        raise HTTPException(status_code=400, detail="padding must be 0-6 digits")
    admission = await asyncio.to_thread(_require_export_chunks)
    await validate_export_readiness(require_ready, admission)
    try:
        mastering_options = None
        if mastering is not None:
            check_json_depth(mastering, SCRIPT_MAX_JSON_DEPTH)
            mastering_options = MasteringOptions.model_validate_json(mastering).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail='Invalid mastering options.') from exc
    try:
        rows = await asyncio.to_thread(_chapter_preview_with_rows, admission,
            fmt=format, per_chunk_chapters=per_chunk_chapters, template=template,
            padding=padding, book_name=book_name,
            series_name=series_name, volume_number=volume_number,
            chapters=chapters, changed_only=changed_only,
            **({"level_narrator": True} if level_narrator else {}),
            **({"mastering": mastering_options} if mastering_options is not None else {}))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"fields": list(CHAPTER_TEMPLATE_FIELDS), "chapters": rows}


@router.get("/api/chapter_exports")
async def list_chapter_exports():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_chapter_export_listing)


def _get_chapter_export_listing():
    def check_journal():
        # recover=False treats pending and damaged journals alike. Check
        # under the same lock without finishing a pending book switch.
        raise_if_book_journal_invalid(DATA_DIR)

    try:
        with ensure_book_state(DATA_DIR, timeout=0, recover=False, guard=check_journal):
            return _get_chapter_export_listing_locked()
    except ValueError as error:
        raise_book_fault(error)
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error


_HISTORICAL_CHAPTER_KEYS = frozenset((
    "safety.export.previous_book",
    "safety.export.pending_recovery",
    "safety.export.previous_scope",
))


def _get_chapter_export_listing_locked():
    manifest = safe_load_json(os.path.join(_chapter_export_dir(), "manifest.json"), {}) or {}
    rows = []
    for row in get_chapter_export_rows(manifest):
        try:
            path, _ = _exported_chapter_path(row["file"])
        except HTTPException as error:
            historical = error.status_code == 409 and getattr(error, "message_key", None) in _HISTORICAL_CHAPTER_KEYS
            if error.status_code != 404 and not historical:
                raise
            rows.append({**row, "exists": False, "bytes": 0})
        else:
            rows.append({**row, "exists": True, "bytes": os.path.getsize(path)})
    return {**manifest, "chapters": rows}


def _exported_chapter_path(name):
    safe = os.path.basename(name)
    path = os.path.join(_chapter_export_dir(), safe)
    if (safe != name or "\\" in name or ":" in name
            or is_windows_reserved_device_name(name)
            or os.path.splitext(safe)[1].lower() not in {".mp3", ".wav"}
            or not is_path_inside(path, _chapter_export_dir())
            or not os.path.isfile(path)):
        raise HTTPException(status_code=404, detail="No such exported chapter")
    require_scope_export_current(DATA_DIR, path)
    return path, safe


@router.get("/api/chapter_exports/file/{name}")
async def download_chapter(name: str):
    expected = get_export_reader_identity(DATA_DIR)
    path, safe = await asyncio.to_thread(_get_listed_chapter_path, name)
    media = "audio/mpeg" if safe.lower().endswith(".mp3") else "audio/wav"
    require_scope_export_current(DATA_DIR, path)
    stream = await asyncio.to_thread(open_current_export_reader, DATA_DIR,
                                      path, expected=expected)
    return ExportFileResponse(path, filename=safe, media_type=media, stream=stream)


def _get_listed_chapter_path(name):
    manifest = safe_load_json(os.path.join(_chapter_export_dir(), "manifest.json"), {}) or {}
    if not any(row["file"] == name for row in get_chapter_export_rows(manifest)):
        raise HTTPException(status_code=404, detail="No such exported chapter")
    return _exported_chapter_path(name)


@router.get("/api/chapter_exports/zip")
async def download_chapters_zip(names: Optional[str] = None):
    expected = get_export_reader_identity(DATA_DIR)
    return await asyncio.to_thread(_build_chapter_zip_response, names, expected=expected)


def _build_chapter_zip_response(names: Optional[str] = None, expected=None):
    """All exported chapters, or the comma-separated `names`, in one zip."""
    from project_scope_exports import (export_reader_admission, is_export_set_pending, raise_damaged_export_record,
                                       read_prior_export_set_member, read_valid_set_journal)
    with export_reader_admission(DATA_DIR):
        directory = _chapter_export_dir()
        manifest_path = os.path.join(directory, "manifest.json")
        wanted = set(n for n in (names or "").split(",") if n) or None
        pending_set = read_valid_set_journal(DATA_DIR)
        pending_manifest = None
        if is_export_set_pending(pending_set):
            relative_dir = Path(os.path.relpath(directory, DATA_DIR))
            for member in pending_set['members']:
                target = Path(member['target'])
                if target.parent != relative_dir:
                    continue
                if wanted is None or target.name in wanted:
                    require_scope_export_current(DATA_DIR, os.path.join(directory, target.name))
                if target.name == 'manifest.json':
                    pending_manifest = member
        if pending_manifest is None:
            manifest = safe_load_json(manifest_path, {}) or {}
        else:
            try:
                raw = read_prior_export_set_member(DATA_DIR, pending_manifest)
                manifest = loads_bounded(raw) if raw is not None else None
            except (OSError, ValueError):
                manifest = None
            if not isinstance(manifest, dict) or not isinstance(manifest.get('chapters'), list):
                require_scope_export_current(DATA_DIR, manifest_path)
        members = []
        rows = get_chapter_export_rows(manifest)
        if wanted is not None and wanted - {row["file"] for row in rows}:
            raise_damaged_export_record(DATA_DIR)  # This list can be older than the chapters that were asked for.
        for row in rows:
            name = row["file"]
            if wanted is not None and name not in wanted:
                continue
            valid = (isinstance(name, str) and name == os.path.basename(name)
                     and "\\" not in name and ":" not in name
                     and not is_windows_reserved_device_name(name)
                     and os.path.splitext(name)[1].lower() in {".mp3", ".wav"}
                     and is_path_inside(os.path.join(_chapter_export_dir(), name),
                                        _chapter_export_dir()))
            if not valid:
                continue
            try:
                members.append(_exported_chapter_path(name))
            except HTTPException as error:
                if error.status_code == 404:
                    raise_damaged_export_record(DATA_DIR)
                if error.status_code in (409, 500) or (error.status_code == 404
                        and wanted is not None):
                    raise
                continue
        if not members:
            if os.path.isdir(directory) and any(name.endswith((".mp3", ".wav")) for name in os.listdir(directory)):
                raise_damaged_export_record(DATA_DIR)
            raise HTTPException(status_code=404, detail="No exported chapters found. Export first.")
        return build_zip_download(
            members,
            "chapters.zip", fence_root=DATA_DIR, expected=expected)
