from json_depth import loads_bounded
from audio_generation_owner import AUDIO_GENERATION_CANCELLED
from merge_integrity import get_source_integrity, is_source_integrity_admitted
from pathlib import Path
from diagnostics import get_safe_error, get_shareable_text, get_task_failure_text
from review_startup import get_exception_evidence, get_path_free_text, get_safe_file_name
from validation_reporting import get_log_safe_value
from review_report import get_review_report_info
from book_state_transaction import (
    allow_damaged_export_records,
    ensure_book_state,
    reuse_book_state,
    get_book_operation_identity,
    get_book_operation_token,
    get_book_snapshot,
    get_book_snapshot_token,
)
from voice_storage import raise_book_fault, raise_book_record_fault, translate_book_storage_errors
from chunk_status_journal import get_chunk_state_file_version
from task_ownership import ensure_startup_recovery
from windows_subprocess_owner import WindowsOwnerCleanupError
import asyncio
import copy
import errno
import hashlib
import pronunciation
import json
import os
import re
import soundfile
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from bisect import bisect_right
from contextlib import contextmanager, ExitStack
from typing import TYPE_CHECKING, Annotated, List, Optional
from core import ScriptJSONRoute
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, Path as PathParameter
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from publication_preview import get_publication_review
from config_settings import load_app_config
from export_limits import MAX_PAUSE_MS
from audio_mastering import MasteringOptions, get_audio_sha256
from audio_take_history import _version
from export_quality_session import ExportQualityAttempt, get_session_evidence
from project_scope_exports import (get_export_reader_identity, open_current_export_reader,
                                   require_scope_export_current)
from export_download import ExportFileResponse, open_export_reader
from core import (
    _init_task_log,
    AppError,
    AUDIOBOOK_PATH,
    CONFIG_PATH,
    DATA_DIR,
    M4B_PATH,
    REPORTS_DIR,
    ROOT_DIR,
    run_claimed_task_worker,
    _validate_voicelab_path,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    UPLOADS_DIR,
    _load_voicelab_config,
    _llm_summarize_report,
    _save_upload_limited,
    _warn_corrupted_json,
    _gpu_lock,
    check_global_gpu_lock,
    claim_gpu_task,
    schedule_claimed_background_task,
    reserve_background_task,
    register_claimed_background_task,
    release_gpu_task_claim,
    process_state,
    is_task_running,
    set_running_task_flag,
    update_claimed_task_state,
    project_manager,
)
from generation_checkpoint_deltas import load_generation_checkpoint_document
from generation_checkpoint_shards import get_generation_checkpoint_artifacts
from editor_poll_snapshot import EditorPollSnapshots, get_snapshot_digest
from editor_review_facts import get_editor_review_facts
from take_retention import admit_take_history_edit
from json_metadata import safe_load_json
from utils import file_lock, is_path_inside
from project import (
    CHAPTER_EXPORT_DIR,
    NARRATOR_GENERATION_FIELDS,
    get_chapter_selection,
    get_playback_pause_plan,
    get_playback_trim_plan,
    get_speaker,
)
from runtime_estimate import get_book_runtime_estimate
from tts import (
    GeneratedAudioError,
    UnsupportedVoiceBackendError,
    get_tts_failure_classification,
    get_voice_config_key,
    is_narrator_name,
    voice_category,
    get_chunk_render_voice_selection,
    get_ensemble_member_names,
    ExportCancelled,
    ensure_audio_export_active,
    get_pause_duration_ms,
)
from voice_collisions import require_one_voice_per_person
from delivery_clips import DELIVERY_VIEW_FIELDS
import voice_drift
from audio_stream_response import AudioStreamResponse as WordTimingAudioResponse

from ariel_render_errors import (
    _FIXED_RENDER_REASONS,
    _RENDER_ACTIONS,
    _get_path_free_row,
    _get_render_error,
    _get_render_log_reason,
    _set_audio_task_state,
    get_export_task_error,
)
from ariel_editor_views import (
    BatchGenerateRequest,
    _EditorDeliveryCast,
    _capture_editor_view,
    _ensure_editor_html_sources,
    _ensure_editor_integrity,
    _ensure_editor_integrity_locked,
    _ensure_editor_selection,
    _get_editor_chunk_views,
    _get_editor_delivery_clip_orphans,
    _get_editor_delivery_voices,
    _is_clone_delivery,
    _refuse_unusable_voices,
    check_chunk_identity,
    ensure_audio_generation_claim,
    ensure_audio_generation_requests,
    get_audio_repair_revision,
    get_chunk_audio_durations,
    get_editor_book_identity,
    logger,
)
from ariel_export_helpers import (
    CHUNK_SNAPSHOT_CONFLICT_DETAIL,
    _cancel_cpu_export,
    _ensure_editor_chunks,
    _require_export_chunks,
    _require_export_download,
    build_zip_download,
    get_export_quality_attempt,
)
from routers.ariel_abs import (
    AbsConfigRequest,
    _MAX_ABS_CONFIG_BYTES,
    _abs_book_check,
    _save_abs_config_sync,
    _sync_abs_config_dir,
)
from routers.ariel_exports import (
    ChapterExportRequest,
    M4bExportRequest,
    _chapter_export_dir,
    _exported_chapter_path,
    _get_chapter_export_listing,
    _get_listed_chapter_path,
    _get_uploaded_cover_preview_sync,
    _start_merge_audio,
    cancel_chapter_export,
    cancel_m4b_export,
    download_chapter,
    download_chapters_zip,
    export_audacity_endpoint,
    export_chapters,
    export_zip,
    get_audacity_export,
    get_unready_export_speakers,
    list_chapter_exports,
    merge_audio_endpoint,
    merge_m4b_endpoint,
    preview_chapter_filenames,
    validate_export_readiness,
)
from routers.ariel_readalong import (
    ReadalongSidecarRequest,
    ReadaloudEpubRequest,
    _get_current_readalong_identity,
    _get_readalong_book_token,
    _get_readaloud_timing_preference,
    _read_bounded_preference_bytes,
    _readalong_task_error,
    _require_readalong_identity_current,
    _require_readaloud_timing_current,
    _restore_readaloud_timing_preference_bytes,
    _save_readaloud_log,
    _save_readaloud_timing_preference,
    _serve_bound_audio,
    _start_readalong_sidecar,
    _start_readaloud_epub,
    _validated_epub_bytes,
    _validated_sidecar_doc,
    download_readalong_sidecar,
    download_readalong_sidecar_audio,
    download_readaloud_epub,
    get_readaloud_epub_capability,
)
from routers.ariel_batch_audio import (
    _apply_audio_cancel,
    _apply_m4b_cover,
    cancel_audio,
    generate_batch_endpoint,
    generate_batch_fast_endpoint,
    get_audiobook_m4b,
)
from routers.ariel_reports import (
    _get_report_path,
    _get_reports,
    _get_review_checkpoint_rows,
    _get_review_checkpoint_snapshot,
    _summarize_review_checkpoint,
    explain_report,
    get_report,
)

from routers.ariel_abs import router as ariel_abs_router
from routers.ariel_exports import router as ariel_exports_router
from routers.ariel_readalong import router as ariel_readalong_router
from routers.ariel_batch_audio import router as ariel_batch_audio_router
from routers.ariel_reports import router as ariel_reports_router

__all__ = [
    "AbsConfigRequest",
    "AppError",
    "BatchGenerateRequest",
    "CHAPTER_EXPORT_DIR",
    "CHUNK_SNAPSHOT_CONFLICT_DETAIL",
    "ChapterExportRequest",
    "DELIVERY_VIEW_FIELDS",
    "EditorPollSnapshots",
    "ExportCancelled",
    "ExportQualityAttempt",
    "GeneratedAudioError",
    "M4B_PATH",
    "M4bExportRequest",
    "MasteringOptions",
    "NARRATOR_GENERATION_FIELDS",
    "REPORTS_DIR",
    "ReadalongSidecarRequest",
    "ReadaloudEpubRequest",
    "Response",
    "SCRIPTS_DIR",
    "UPLOADS_DIR",
    "UnsupportedVoiceBackendError",
    "WindowsOwnerCleanupError",
    "_EditorDeliveryCast",
    "_FIXED_RENDER_REASONS",
    "_MAX_ABS_CONFIG_BYTES",
    "_RENDER_ACTIONS",
    "_abs_book_check",
    "_apply_audio_cancel",
    "_apply_m4b_cover",
    "_cancel_cpu_export",
    "_chapter_export_dir",
    "_ensure_editor_integrity_locked",
    "_ensure_editor_selection",
    "_exported_chapter_path",
    "_get_chapter_export_listing",
    "_get_current_readalong_identity",
    "_get_editor_chunk_views",
    "_get_listed_chapter_path",
    "_get_readalong_book_token",
    "_get_readaloud_timing_preference",
    "_get_report_path",
    "_get_reports",
    "_get_review_checkpoint_rows",
    "_get_review_checkpoint_snapshot",
    "_get_uploaded_cover_preview_sync",
    "_init_task_log",
    "_llm_summarize_report",
    "_read_bounded_preference_bytes",
    "_readalong_task_error",
    "_refuse_unusable_voices",
    "_require_export_chunks",
    "_require_readalong_identity_current",
    "_require_readaloud_timing_current",
    "_restore_readaloud_timing_preference_bytes",
    "_save_abs_config_sync",
    "_save_readaloud_log",
    "_save_readaloud_timing_preference",
    "_save_upload_limited",
    "_serve_bound_audio",
    "_start_merge_audio",
    "_start_readalong_sidecar",
    "_start_readaloud_epub",
    "_summarize_review_checkpoint",
    "_sync_abs_config_dir",
    "_validated_epub_bytes",
    "_validated_sidecar_doc",
    "_version",
    "_warn_corrupted_json",
    "admit_take_history_edit",
    "allow_damaged_export_records",
    "bisect_right",
    "build_zip_download",
    "cancel_audio",
    "cancel_chapter_export",
    "cancel_m4b_export",
    "claim_gpu_task",
    "contextmanager",
    "download_chapter",
    "download_chapters_zip",
    "download_readalong_sidecar",
    "download_readalong_sidecar_audio",
    "download_readaloud_epub",
    "ensure_audio_export_active",
    "ensure_startup_recovery",
    "errno",
    "explain_report",
    "export_audacity_endpoint",
    "export_chapters",
    "export_zip",
    "file_lock",
    "generate_batch_endpoint",
    "generate_batch_fast_endpoint",
    "get_audacity_export",
    "get_audiobook_m4b",
    "get_book_operation_identity",
    "get_chapter_selection",
    "get_chunk_render_voice_selection",
    "get_chunk_state_file_version",
    "get_ensemble_member_names",
    "get_export_quality_attempt",
    "get_export_task_error",
    "get_generation_checkpoint_artifacts",
    "get_log_safe_value",
    "get_publication_review",
    "get_readaloud_epub_capability",
    "get_report",
    "get_review_report_info",
    "get_source_integrity",
    "get_tts_failure_classification",
    "get_unready_export_speakers",
    "get_voice_config_key",
    "hashlib",
    "is_narrator_name",
    "is_source_integrity_admitted",
    "json",
    "list_chapter_exports",
    "load_generation_checkpoint_document",
    "loads_bounded",
    "merge_audio_endpoint",
    "merge_m4b_endpoint",
    "open_export_reader",
    "preview_chapter_filenames",
    "pronunciation",
    "re",
    "release_gpu_task_claim",
    "require_one_voice_per_person",
    "reserve_background_task",
    "shutil",
    "soundfile",
    "subprocess",
    "tempfile",
    "update_claimed_task_state",
    "validate_export_readiness",
    "voice_category",
    "zipfile",
]


router = APIRouter(route_class=ScriptJSONRoute)


class SelectedTakeRequest(BaseModel):
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_uid: str = Field(min_length=1, max_length=128)
    expected_audio_revision: Optional[str] = Field(default=None, max_length=128)


class WordTimingRequest(SelectedTakeRequest):
    analyze_sentence_gaps: bool = Field(default=False, strict=True)


@router.post("/api/chunks/{index}/word_timing")
async def create_chunk_word_timing(index: int, request: WordTimingRequest):
    from whisper_cpp_runtime import get_whisper_cpp_runtime
    from editor_word_timing import publish_word_timing
    if index < 0:
        raise HTTPException(status_code=400, detail="Choose a valid Editor line.")
    runtime = get_whisper_cpp_runtime(ROOT_DIR)
    if not runtime['available']:
        raise HTTPException(status_code=400, detail="Word timing needs the already installed whisper.cpp Small.en runtime. No model will be downloaded.")
    for key in ('binary', 'model'):
        _validate_voicelab_path(runtime[key], 'Word-timing ' + key)
    runtime = {**runtime, **{key: str(Path(runtime[key]).resolve()) for key in ('binary', 'model')}}
    def run():
        state = process_state['word_timing']
        state['logs'] = [('Sentence-gap analysis' if request.analyze_sentence_gaps else 'Word timing')
                         + ': one selected chunk, cached English provider, CPU only.']
        try:
            for key in ('binary', 'model'):
                _validate_voicelab_path(runtime[key], 'Word-timing ' + key)
            result = publish_word_timing(project_manager, index, request, runtime,
                check_chunk_identity, lambda: state.get('cancel', False))
            state['logs'].append('Sentence-gap report ready. Audio unchanged.' if request.analyze_sentence_gaps
                                 else 'Timing ready. ASR spans do not certify pronunciation.')
            return result
        except WindowsOwnerCleanupError:
            # The task runner logs it and keeps the worker's owner and claim.
            raise
        except (ValueError, OSError, KeyError, TypeError) as error:
            reason = get_task_failure_text(error)
            state['logs'].append('Timing failed: ' + reason)
            raise HTTPException(status_code=409, detail=reason) from error
    # Both the bounded ffmpeg decode and whisper.cpp --no-gpu provider are CPU
    # work. Keep the per-task lease and cancellation ownership through cleanup.
    return await run_claimed_task_worker('word_timing', run, cpu_only=True)


@router.get("/api/chunks/{index}/word_timing/audio")
def get_word_timing_audio(index: int,
    expected_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    expected_uid: Annotated[str, Query(min_length=1, max_length=128)],
    sha256: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    expected_audio_revision: Annotated[Optional[str], Query(max_length=128)] = None):
    from editor_word_timing import open_verified_word_audio
    try:
        stream, size, suffix = open_verified_word_audio(project_manager, index, expected_book_token,
            expected_uid, expected_audio_revision, sha256, check_chunk_identity)
    except (ValueError, OSError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=get_task_failure_text(error)) from error
    return WordTimingAudioResponse(stream, size, suffix)


class TakeHistoryPolicyRequest(BaseModel):
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    enabled: bool = Field(strict=True)


@router.get("/api/take_history_policy")
async def get_take_history_policy_endpoint():
    from editor_take_history import get_editor_take_policy
    try:
        return await asyncio.to_thread(get_editor_take_policy, project_manager)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/api/take_history_policy")
async def change_take_history_policy_endpoint(request: TakeHistoryPolicyRequest):
    from editor_take_history import change_editor_take_policy
    try:
        return await asyncio.to_thread(change_editor_take_policy, project_manager, request)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


class TakeSnapshotRequest(SelectedTakeRequest):
    pass


class TakeHistoryAction(BaseModel):
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_uid: str = Field(min_length=1, max_length=128)
    version: str = Field(pattern=r"^[0-9a-f]{32}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: str = Field(pattern=r"^(protect|unprotect|delete|undo|purge)$")


class TakeRestoreRequest(SelectedTakeRequest):
    source_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    version: str = Field(pattern=r"^[0-9a-f]{32}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_audio_path: Optional[str] = Field(..., max_length=4096)
    expected_take: Optional[StrictInt] = Field(..., ge=0)


@router.post("/api/chunks/{index}/take_restore")
async def restore_take_snapshot(index: int, request: TakeRestoreRequest, background_tasks: BackgroundTasks):
    from audio_generation_owner import AudioGenerationCancelled, ensure_audio_generation_book_work
    from take_restoration import capture_restore_target, restore_editor_take
    with ensure_audio_generation_claim() as claim_id:
        try:
            expected = await asyncio.to_thread(capture_restore_target, project_manager, index, request)
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise_book_fault(error)
            raise HTTPException(status_code=409, detail=str(error)) from error

        def task():
            state = process_state['audio']
            state.update(start_time=time.time(), logs=[f'Checking saved take for line {index}...'],
                         status='running', error=None)
            try:
                if _has_live_undo_receipts(project_manager.root_dir):
                    with ensure_audio_generation_book_work(project_manager.root_dir):
                        expire_stale_undos()
                restore_editor_take(project_manager, index, request, expected)
                state['status'] = 'done'
                state['logs'].append('Restore complete. Original saved bytes selected; displaced take retained.')
            except AudioGenerationCancelled:
                state['status'] = 'cancelled'
                state['logs'].append('Restoration cancelled. Selected line audio was preserved.')
            except Exception as error:
                logger.error("Saved take restoration failed: %s", get_exception_evidence(error))
                state['status'] = 'failed'
                state['error'] = get_task_failure_text(error)
                state['logs'].append('Restoration refused: ' + state['error'])
            finally:
                state['running'] = False

        register_claimed_background_task(background_tasks, 'audio', claim_id, task)
        return {'status': 'started'}


@router.post("/api/chunks/{index}/take_snapshots")
async def save_take_snapshot(index: int, request: TakeSnapshotRequest):
    from editor_take_history import capture_editor_take
    try:
        return await asyncio.to_thread(capture_editor_take, project_manager, index, request)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/api/take_snapshots")
async def list_take_snapshots(
    expected_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    uid: Annotated[Optional[str], Query(min_length=1, max_length=128)] = None,
    all_books: bool = False, offset: Annotated[int, Query(ge=0, le=4096)] = 0):
    from editor_take_history import get_editor_takes
    try:
        return await asyncio.to_thread(get_editor_takes, project_manager, expected_book_token,
            uid, all_books=all_books, offset=offset)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/api/take_snapshots/action")
async def change_take_snapshot(request: TakeHistoryAction):
    from editor_take_history import change_editor_take
    try:
        return await asyncio.to_thread(change_editor_take, project_manager, request, _get_undo_take_rows)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/api/take_snapshots/{version}/audio")
def audition_take_snapshot(version: Annotated[str, PathParameter(pattern=r"^[0-9a-f]{32}$")],
    expected_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    source_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    expected_uid: Annotated[str, Query(min_length=1, max_length=128)],
    sha256: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")]):
    from editor_take_history import open_editor_take
    try:
        stream, size, suffix = open_editor_take(project_manager, expected_book_token, version, sha256, source_book_token, expected_uid)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error
    return WordTimingAudioResponse(stream, size, suffix)


@router.post("/api/word_timing/cancel")
async def cancel_word_timing():
    if not process_state['word_timing'].get('running'):
        raise HTTPException(status_code=400, detail='No word-timing task is running.')
    set_running_task_flag(process_state['word_timing'], 'cancel')
    return {'status': 'cancellation requested'}


class SpeechVerificationRequest(BaseModel):
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')
    expected_uid: str = Field(min_length=1,max_length=128)
    expected_audio_revision: str = Field(min_length=1,max_length=128)


@router.post('/api/chunks/{index}/speech_verification')
async def recheck_chunk_speech(index: int, request: SpeechVerificationRequest):
    from editor_speech_verification import recheck_editor_speech
    from speech_verification_runtime import get_verification_runtime
    if index < 0:
        raise HTTPException(status_code=400,detail='Choose a valid Editor line.')
    def run():
        state=process_state['speech_verification']
        state['logs']=['Rechecking one saved take with its recorded synthesis input. CPU only.']
        try:
            result=recheck_editor_speech(project_manager,index,request,
                get_verification_runtime(ROOT_DIR),get_verification_runtime(ROOT_DIR,confirmation=True),
                check_chunk_identity)
            state['logs'].append('Speech check: '+result['receipt']['status']+'. Listening review is still needed.')
            return result
        except WindowsOwnerCleanupError:
            # The task runner logs it and keeps the worker's owner and claim.
            raise
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as error:
            reason = get_task_failure_text(error)
            state['logs'].append('Speech check failed: '+reason)
            raise HTTPException(status_code=409,detail=reason) from error
    return await run_claimed_task_worker('speech_verification',run,cpu_only=True)


@router.post('/api/speech_verification/cancel')
async def cancel_speech_verification():
    with _gpu_lock:
        state=process_state['speech_verification']
        if not state.get('running'):
            raise HTTPException(status_code=400,detail='No speech verification task is running.')
        state['cancel']=True
    return {'status':'cancellation requested'}


class ChunkUpdate(BaseModel):
    text: Optional[str] = None
    instruct: Optional[str] = None
    speaker: Optional[str] = None
    take: Optional[int] = Field(default=None, ge=0, le=1_000_000)
    pause_after: Optional[int] = Field(default=None, le=MAX_PAUSE_MS)

    @field_validator("text", "instruct", "speaker", mode="before")
    @classmethod
    def validate_render_field(cls, value):
        if value is None:
            raise ValueError("Render fields cannot be null; omit unchanged fields")
        return value


class NarrationMarkupSelection(BaseModel):
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_uid: str = Field(min_length=1, max_length=128)


class NarrationMarkupApplication(NarrationMarkupSelection):
    binding: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: str = Field(pattern=r"^(apply|keep|replace)$")


class AudioRepairSelection(BaseModel):
    # Refuse the retired single `chapter` field instead of ignoring it: an
    # ignored chapter would silently widen the selection to the whole book.
    model_config = ConfigDict(extra="forbid")
    expected_options_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Zero-based chapter numbers from repair_options; None means the whole book.
    chapters: Optional[List[Annotated[StrictInt, Field(ge=0)]]] = Field(
        default=None, min_length=1, max_length=10000)
    speakers: List[Annotated[str, Field(max_length=500)]] = Field(min_length=1, max_length=10000)


def get_audio_repair_options(chunks):
    groups = project_manager._chapter_groups(chunks, False) if chunks else []
    return {"chapters": [{"index": i, "title": title, "first": first, "last": last}
                         for i, (title, first, last) in enumerate(groups)],
            "speakers": sorted({get_speaker(chunk) for chunk in chunks
                                if chunk.get("text", "").strip()}),
            "grouping_note": "Uses export chapter detection; without headings, the whole script is one chapter."}


@router.get("/api/chunks/repair_options")
async def get_audio_repair_options_endpoint(expected_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_audio_repair_options_sync, expected_book_token)


def _get_audio_repair_options_sync(expected_book_token):
    with ensure_book_state(os.path.dirname(SCRIPT_PATH)):
        check_chunk_identity(0, expected_book_token)
        chunks = _ensure_editor_chunks()
        return {"book_token": expected_book_token, "options_revision": get_snapshot_digest(chunks),
                **get_audio_repair_options(chunks)}


@router.post("/api/chunks/repair_preview")
async def get_audio_repair_preview_endpoint(request: AudioRepairSelection):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_audio_repair_preview_sync, request)


def _get_audio_repair_preview_sync(request):
    with ensure_book_state(os.path.dirname(SCRIPT_PATH)):
        check_chunk_identity(0, request.expected_book_token)
        chunks = _ensure_editor_chunks()
        if request.expected_options_revision != get_snapshot_digest(chunks):
            raise HTTPException(status_code=409, detail="Chapter options are stale. Load current chapters and speakers again.")
        options = get_audio_repair_options(chunks)
        chosen = None
        if request.chapters is not None:
            if max(request.chapters) >= len(options["chapters"]):
                raise HTTPException(status_code=409, detail="Chapter selection changed; refresh repair options.")
            chosen = set()
            for number in set(request.chapters):
                chapter = options["chapters"][number]
                chosen.update(range(chapter["first"], chapter["last"] + 1))
        if not set(request.speakers).issubset(options["speakers"]):
            raise HTTPException(status_code=409, detail="Speaker selection changed; refresh repair options.")
        selected = [chunk for i, chunk in enumerate(chunks)
                    if (chosen is None or i in chosen)
                    and chunk.get("text", "").strip() and get_speaker(chunk) in request.speakers]
        return {"book_token": request.expected_book_token,
                "repair_revision": get_audio_repair_revision(chunks), "rows": selected,
                "rendered_count": sum(bool(chunk.get("audio_path")) for chunk in selected)}


class DriftCheckRequest(BaseModel):
    indices: Optional[List[int]] = None       # default: every done chunk


class OutlierCheckRequest(BaseModel):
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')


# FastAPI injects a Request. Direct Python callers can omit it.
if TYPE_CHECKING:
    _AudiobookRequest = Request | None
else:
    _AudiobookRequest = Request


@router.head("/api/audiobook")
@router.get("/api/audiobook")
async def get_audiobook(request: _AudiobookRequest = None):
    expected = get_export_reader_identity(DATA_DIR)
    _require_export_download(AUDIOBOOK_PATH, "Audiobook not found",
                             probe=request is not None and request.method == "HEAD")
    require_scope_export_current(DATA_DIR, AUDIOBOOK_PATH)
    stream = await asyncio.to_thread(open_current_export_reader, DATA_DIR,
                                      AUDIOBOOK_PATH, expected=expected)
    return ExportFileResponse(AUDIOBOOK_PATH, filename="audiobook.mp3",
                              media_type="audio/mpeg", stream=stream)


# --- Chunk Management Endpoints ---
@router.get("/api/chunks/playback_plan")
async def get_playback_plan():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_playback_plan)


def _ensure_playback_plan():
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        chunks = _ensure_editor_chunks()
        pause_ms, same_speaker_pause_ms = project_manager._load_pause_defaults()
    # Decoding every clip can take seconds. Do it outside the book journal
    # lock so chunk edits, status polls and export publication are not blocked
    # behind the read-only playback plan.
    try:
        plan = get_playback_pause_plan(chunks, pause_ms, same_speaker_pause_ms,
                                       has_audio=project_manager.has_chunk_audio_file)
        trims = get_playback_trim_plan(
            chunks, project_manager.get_chunk_audio_segment,
            has_audio=project_manager.has_chunk_audio_file)
    except (TypeError, ValueError) as error:
        # A stored pause export would also refuse; say which, as export does.
        raise HTTPException(status_code=422, detail=f"Playback pauses unavailable: {error}") from error
    return {'pauses': [{'chunk_id': chunk_id, 'pause_ms': pause}
                       for chunk_id, pause in sorted(plan.items())],
            'trims': [{'chunk_id': chunk_id, 'start_ms': start_ms, 'end_ms': end_ms}
                      for chunk_id, (start_ms, end_ms) in sorted(trims.items())]}


@router.get("/api/chunks/playback_gap")
async def get_playback_gap(from_id: int, to_id: int):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_playback_gap, from_id, to_id)


def _ensure_playback_gap(from_id, to_id):
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        chunks = _ensure_editor_chunks()
        by_id = {chunk.get('id'): chunk for chunk in chunks}
        pause_ms, same_speaker_pause_ms = project_manager._load_pause_defaults()
    if from_id not in by_id or to_id not in by_id:
        raise HTTPException(status_code=404, detail="Playback chunk not found")
    try:
        pause = get_pause_duration_ms(by_id[from_id], by_id[to_id],
                                      pause_ms, same_speaker_pause_ms)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Playback pause unavailable: {error}") from error
    return {'pause_ms': max(0, pause)}


@router.get("/api/chunks")
async def get_chunks():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_chunk_listing)


def _ensure_chunk_listing():
    root=os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        chunks = _ensure_editor_chunks()
        view = _capture_editor_view(chunks, get_snapshot_digest(get_editor_book_identity(root)))
    return view.cast.ensure_chunk_views(view.chunks)


@router.get("/api/audio/estimate")
async def get_audio_estimate():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_audio_estimate)


def _ensure_audio_estimate():
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        chunks = _ensure_editor_chunks()
        pause_ms, same_speaker_pause_ms = project_manager._load_pause_defaults()
    durations, unreadable = get_chunk_audio_durations(chunks)
    return {**get_book_runtime_estimate(chunks, durations, pause_ms, same_speaker_pause_ms),
            "unreadable": unreadable}


@router.get("/api/chunks/status")
async def get_chunk_status_snapshot(revision: Annotated[Optional[str], Query(max_length=64)] = None):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_chunk_status_snapshot, revision)


def _ensure_chunk_status_snapshot(revision):
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        chunks = _ensure_editor_chunks()
        identity = get_editor_book_identity(root)
        view = _capture_editor_view(chunks, get_snapshot_digest(identity))
    chunks = view.cast.ensure_chunk_views(view.chunks)
    return view.polls.ensure_snapshot(chunks, identity, revision)


@router.get("/api/chunks/quality")
async def get_editor_quality(expected_book_token: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_editor_quality_sync, expected_book_token)


def _get_editor_quality_sync(expected_book_token):
    from script_selection_binding import get_publication_rule_report
    from chunk_outlier_check import OutlierCheckError, OUTLIER_LABELS, get_outlier_voice_config
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        identity = get_editor_book_identity(root)
        if get_snapshot_digest(identity) != expected_book_token:
            raise HTTPException(status_code=409, detail="The selected book changed. Refresh Editor before reviewing its lines.")
        saved = _ensure_editor_chunks()
        view = _capture_editor_view(saved, expected_book_token)
        outlier_error = None
        try:
            voices = get_outlier_voice_config(project_manager.root_dir)
        except OutlierCheckError as exc:
            voices = None
            outlier_error = str(exc)
        rows = get_editor_review_facts(view.chunks, project_manager.get_chunk_audio_path,
                                      expected_book_token, voice_config=voices)
        losses, losses_revision = get_publication_rule_report(root, expected_book_token)
        orphans = _get_editor_delivery_clip_orphans(saved)
        delivery = {}
        if orphans:
            # Voice writes check the script snapshot and the unadorned saved rows.
            snapshot = get_book_snapshot(root, include_voices=False, allow_missing_script=True)
            delivery = {"delivery_book_token": get_book_snapshot_token(snapshot),
                        "delivery_chunks_revision": get_snapshot_digest(saved)}
    chunks = view.cast.ensure_chunk_views(view.chunks)
    snapshot = view.polls.ensure_snapshot(chunks, identity, None)
    return {'book_token': snapshot['book_token'], 'revision': snapshot['revision'],
            'outlier_labels': OUTLIER_LABELS, 'outlier_error': outlier_error, 'rows': rows,
            'pronunciation_rule_losses': losses,
            'pronunciation_losses_revision': losses_revision,
            'delivery_clip_orphans': {name: len(points) for name, points in orphans.items()},
            'delivery_clip_missing': [{'speaker': name, **point}
                                      for name, points in orphans.items() for point in points], **delivery}


class DismissPronunciationLossesRequest(BaseModel):
    expected_book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_revision: str = Field(pattern=r"^[0-9a-f]{64}$")


def _dismiss_pronunciation_losses(request):
    from book_state_transaction import apply_book_state_locked
    from script_selection_binding import RULE_LOSSES_NAME, get_publication_rule_report
    root = os.path.dirname(SCRIPT_PATH)
    if get_book_operation_token(root) != request.expected_book_token:
        return False
    losses, losses_revision = get_publication_rule_report(root, request.expected_book_token)
    if not losses or losses_revision != request.expected_revision:
        return False
    apply_book_state_locked(root, {}, [RULE_LOSSES_NAME])
    return True


@router.post("/api/chunks/quality/dismiss-pronunciation-losses")
async def dismiss_pronunciation_losses(request: DismissPronunciationLossesRequest):
    dismissed = await asyncio.to_thread(_apply_chunk_edit, _dismiss_pronunciation_losses, request)
    return {"dismissed": dismissed}


_DELETED_CHUNK_UNDO_TTL_SECONDS = 1800


_deleted_chunk_receipts_lock = threading.RLock()


_deleted_chunk_receipts = {}


def _get_undo_take_rows():
    """Caller holds the book lock; unexpired deletion undo still owns its audio.

    Snapshot under the receipts' own leaf lock and filter outside it: the
    writers prune, cap and rewrite receipts while a take action reads them,
    and a resizing dict must never be iterated mid-mutation. The leaf lock is
    never held while acquiring the book or GPU lock, so it adds no ordering.
    """
    book = get_editor_book_identity(os.path.dirname(SCRIPT_PATH))
    now = time.monotonic()
    with _deleted_chunk_receipts_lock:
        receipts = [dict(receipt) for receipt in _deleted_chunk_receipts.values()]
    return [receipt['chunk'] for receipt in receipts
            if receipt['book'] == book and now - receipt['created'] <= _DELETED_CHUNK_UNDO_TTL_SECONDS]


def _has_live_undo_receipts(root_dir=None):
    with _deleted_chunk_receipts_lock:
        books = [receipt['book'] for receipt in _deleted_chunk_receipts.values() if receipt.get('revision')]
    if not books:
        return False
    if root_dir is not None:
        if not isinstance(root_dir, (str, os.PathLike)):
            return False
        return get_editor_book_identity(root_dir) in books
    return True


def expire_stale_undos():
    """Caller holds the book lock, before an edit. An undo that missed a change never works again.

    Two edits can bring the lines back to what they were, and then the digest
    alone would accept that undo (#4249). The second edit still sees the change.
    """
    with _deleted_chunk_receipts_lock:
        books = [receipt['book'] for receipt in _deleted_chunk_receipts.values() if receipt.get('revision')]
    if not books or (book := get_editor_book_identity(os.path.dirname(SCRIPT_PATH))) not in books:
        return
    try:
        revision = get_snapshot_digest(project_manager.read_saved_chunk_rows())
    except (FileNotFoundError, ValueError):  # the edit itself reports lines that are gone or damaged
        revision = None
    with _deleted_chunk_receipts_lock:
        for receipt in _deleted_chunk_receipts.values():
            if receipt['book'] == book and receipt.get('revision') != revision:
                receipt['revision'] = None  # keep the receipt: it still owns the audio of its line


def apply_chunk_update(index, updates, expected_book_token, expected_uid):
    with reuse_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25):
        chunks = check_chunk_identity(index, expected_book_token, expected_uid)
        if "text" in updates and (chunks is None or chunks[index].get("text") != updates["text"]):
            _ensure_editor_html_sources(index, expected_uid, new_text=updates["text"])
        saved = project_manager.update_chunk(index, updates)
        if saved and 'speaker' in updates:
            voices = _get_editor_delivery_voices(chunks)
            view = saved.copy()
            if _is_clone_delivery(voices, saved, index):
                view['clone_ignores_delivery'] = True
            else:
                view.pop('clone_ignores_delivery', None)
            return view
        return saved


def apply_editor_gap(index, expected_book_token, expected_uid, expected_revision):
    with reuse_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25):
        check_chunk_identity(index, expected_book_token, expected_uid)
        if expected_revision is None:
            return project_manager.get_gap_suggestion(index)
        return project_manager.apply_gap_suggestion(index, expected_uid, expected_revision)


class GapSuggestionRequest(BaseModel):
    expected_revision: str = Field(pattern=r'^[0-9a-f]{64}$')


@router.get('/api/chunks/{index}/gap_suggestion')
async def get_gap_suggestion_endpoint(index: int,
        expected_book_token: Annotated[str, Query(min_length=64, max_length=64)],
        expected_uid: Annotated[str, Query(min_length=1, max_length=128)]):
    return await asyncio.to_thread(_apply_chunk_edit, apply_editor_gap, index,
        expected_book_token, expected_uid, None)


@router.post('/api/chunks/{index}/gap_suggestion')
async def apply_gap_suggestion_endpoint(index: int, request: GapSuggestionRequest,
        expected_book_token: Annotated[str, Query(min_length=64, max_length=64)],
        expected_uid: Annotated[str, Query(min_length=1, max_length=128)]):
    return _get_path_free_row(await asyncio.to_thread(_apply_chunk_edit, apply_editor_gap, index,
        expected_book_token, expected_uid, request.expected_revision))


def apply_chunk_insertion(index, expected_book_token=None, expected_uid=None):
    with reuse_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25, recover=False):
        check_chunk_identity(index, expected_book_token)
        if expected_uid is not None:
            return project_manager.insert_chunk(index, expected_uid=expected_uid)
        return project_manager.insert_chunk(index)


def apply_chunk_deletion(index, expected_book_token=None, expected_uid=None):
    root = os.path.dirname(SCRIPT_PATH)
    with reuse_book_state(root, timeout=0.25, recover=False):
        check_chunk_identity(index, expected_book_token)
        _ensure_editor_html_sources(index, expected_uid, deleting=True)
        result = project_manager.delete_chunk(index, expected_uid=expected_uid, include_before_revision=True)
        if result is None:
            return None
        deleted, chunks, before_revision = result
        # Kept beside the row, because an Undo has to send back the row that it got (#3921).
        voice_changes = deleted.pop('_deleted_voice_changes', [])
        now = time.monotonic()
        identity = get_editor_book_identity(root)
        revision = get_snapshot_digest(chunks)
        with _deleted_chunk_receipts_lock:
            for token, receipt in list(_deleted_chunk_receipts.items()):
                if now - receipt['created'] > _DELETED_CHUNK_UNDO_TTL_SECONDS:
                    del _deleted_chunk_receipts[token]
            while len(_deleted_chunk_receipts) >= 128:
                del _deleted_chunk_receipts[next(iter(_deleted_chunk_receipts))]
            for receipt in _deleted_chunk_receipts.values():
                if receipt['book'] == identity and receipt.get('revision') == before_revision:
                    receipt['revision'] = revision
            token = uuid.uuid4().hex
            _deleted_chunk_receipts[token] = {'created': now, 'book': identity, 'revision': revision,
                'chunk': copy.deepcopy(deleted), 'index': index, 'voice_changes': voice_changes}
        return deleted, chunks, token


def apply_chunk_restore(request):
    root = os.path.dirname(SCRIPT_PATH)
    with reuse_book_state(root, timeout=0.25):
        revision = get_snapshot_digest(project_manager.load_chunks())
        identity = get_editor_book_identity(root)
        with _deleted_chunk_receipts_lock:
            receipt = dict(_deleted_chunk_receipts[request.undo_token]) if request.undo_token in _deleted_chunk_receipts else None
            latest = next((token for token in reversed(_deleted_chunk_receipts)
                if _deleted_chunk_receipts[token]['book'] == identity
                and _deleted_chunk_receipts[token].get('revision') == revision), None)
        if (receipt is None or time.monotonic() - receipt['created'] > _DELETED_CHUNK_UNDO_TTL_SECONDS
                or request.undo_token != latest or receipt.get('revision') != revision
                or receipt['book'] != identity
                or request.chunk != _get_path_free_row(receipt['chunk'])
                or request.at_index != receipt['index']):
            raise HTTPException(status_code=409, detail='Undo expired or belongs to another book or deletion; refresh the Editor')
        chunks = project_manager.restore_chunk(receipt['index'], {
            **copy.deepcopy(receipt['chunk']), '_deleted_voice_changes': receipt['voice_changes']})
        if chunks is not None:
            restored_revision = get_snapshot_digest(chunks)
            with _deleted_chunk_receipts_lock:
                del _deleted_chunk_receipts[request.undo_token]
                for previous in _deleted_chunk_receipts.values():
                    if previous['book'] == receipt['book'] and previous.get('revision') == revision:
                        previous['revision'] = restored_revision
        return chunks


class ChunkRestoreRequest(BaseModel):
    chunk: dict
    at_index: int
    undo_token: Optional[str] = Field(default=None, max_length=64)


def _apply_chunk_edit(operation, *args, recover=True):
    """Book lock then GPU mutex — the one order for edits and generation start.

    start_script_generation holds the book journal across its task claim, so
    taking the GPU mutex first here inverts that order and stalls both paths.
    The book admission is re-used by the operation's own reuse_book_state, and
    no local lock path is ever exposed in a user-visible detail. Markup passes
    recover=False so its preview/apply/replay never auto-recovers a pending
    journal on the caller's behalf.

    The GPU mutex and task check run as a guard under the already-held book
    lock, before ensure_book_state recovers anything. A busy refusal therefore
    leaves a pending journal byte-for-byte intact; recovery only happens once
    the task is admitted and the book admission is still held.
    """
    try:
        with ExitStack() as stack:
            def guard():
                stack.enter_context(_gpu_lock)
                check_global_gpu_lock("audio")

            with ensure_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25,
                                   recover=recover, guard=guard):
                expire_stale_undos()
                return operation(*args)
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/api/chunks/restore")
async def restore_chunk(request: ChunkRestoreRequest):
    """Re-insert a previously deleted chunk at a specific index."""
    chunks = await asyncio.to_thread(_apply_chunk_edit, apply_chunk_restore, request)
    if chunks is None:
        raise HTTPException(status_code=400, detail="Failed to restore chunk")
    return {"status": "ok", "total": len(chunks)}


# Registered before /api/chunks/{index}: FastAPI matches routes in order, and
# the integer wildcard swallowed this literal path (422 since #525).
@router.post("/api/chunks/drift_check")
async def drift_check_endpoint(request: DriftCheckRequest, background_tasks: BackgroundTasks):
    """Score done chunks against their speaker's reference voice (ECAPA cosine,
    CPU, sibling interpreter) and flag the ones that drifted. Never
    regenerates anything; the per-chunk Gen button is the fix."""
    state = process_state["drift_check"]
    if state["running"]:
        raise HTTPException(status_code=400, detail="A voice-drift check is already running.")
    threshold = voice_drift.get_drift_threshold(await asyncio.to_thread(load_app_config, CONFIG_PATH))
    python_bin = voice_drift.get_speaker_model_python(await asyncio.to_thread(_load_voicelab_config))
    indices = request.indices

    def task():
        state["running"] = True
        state["logs"] = ["Checking generated chunks against their reference voices..."]
        try:
            from tts import _resolve_asset_path
            chunks = project_manager.load_chunks()
            voice_config = safe_load_json(project_manager.voice_config_path, default={}, raise_on_recursion=True) or {}
            report = voice_drift.check_voice_drift(
                chunks, voice_config, project_manager.root_dir, python_bin, threshold,
                indices=indices, resolve_alias=project_manager._resolve_alias,
                resolve_asset_path=_resolve_asset_path)
            if report["error"]:
                state["logs"].append(f"NOT MEASURED: {get_shareable_text(report['error'])}")
                return
            flagged = voice_drift.apply_drift_results(
                project_manager, report["results"], threshold, expected_chunks=chunks)
            scored = sum(1 for r in report["results"] if r["score"] is not None)
            errors = sum(1 for r in report["results"] if r.get("error"))
            state["logs"].append(
                f"Checked {scored} chunk(s) at threshold {threshold}: {flagged} flagged. {errors} with errors.")
            for r in report["results"]:
                if r["flagged"]:
                    state["logs"].append(f"  Chunk {r['index']} drifted: {r['score']} vs {get_safe_file_name(r['reference'])}")
        except Exception as e:
            logger.error("Voice-drift check error: %s", get_exception_evidence(e))
            state["logs"].append(f"Voice-drift check error: {get_safe_error(e)}")
        finally:
            state["running"] = False

    # Reserve the task before handing it to FastAPI's background runner.  The
    # request-time running check above is only an early rejection; this atomic
    # claim closes the gap between two rapid requests both seeing it as idle.
    schedule_claimed_background_task(background_tasks, "drift_check", task)
    return {"status": "started", "threshold": threshold, "measured": python_bin is not None}


@router.post('/api/chunks/outlier_check')
async def outlier_check_endpoint(request: OutlierCheckRequest, background_tasks: BackgroundTasks):
    from chunk_outlier_check import (get_outlier_snapshot, check_chunk_outliers,
        OutlierCheckCancelled, OutlierCheckError, MAX_SCAN_CHUNKS)
    if is_task_running('audio'):
        raise HTTPException(status_code=409, detail='Wait for audio rendering to stop before checking outliers.')
    try:
        snapshot = await asyncio.to_thread(get_outlier_snapshot, project_manager, request.expected_book_token)
    except OutlierCheckError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise_book_record_fault(exc)
        raise HTTPException(status_code=409, detail='Book inputs changed. Refresh Editor before checking outliers.') from exc
    if len(snapshot['chunks']) > MAX_SCAN_CHUNKS:
        raise HTTPException(status_code=422, detail=f'Outlier check supports at most {MAX_SCAN_CHUNKS} saved lines. Use a smaller book.')
    state = process_state['outlier_check']

    def task():
        state.update(status='running', error=None, progress={'done': 0, 'total': 0},
                     logs=['Checking acoustic proxies against same-character takes.'])

        def check_active():
            if state.get('cancel'):
                raise OutlierCheckCancelled('Outlier check cancelled; no results saved.')
            if is_task_running('audio'):
                raise OutlierCheckError('Audio rendering started; no outlier results saved. Wait for it to stop and repeat the check.')

        def progress(done, total):
            state['progress'] = {'done': done, 'total': total}

        try:
            results = check_chunk_outliers(snapshot, check_active, progress)
            project_manager.apply_outlier_results(snapshot, results, check_active)
            from chunk_outlier_check import get_outlier_fact
            from editor_poll_snapshot import get_snapshot_digest
            voices_key = get_snapshot_digest(snapshot['book']['voices'])
            facts = [get_outlier_fact({'status': 'done', 'outlier': dict(result,
                population_key=snapshot['population_key'], voices_key=voices_key)},
                snapshot['population_key'], voices_key) for result in results]
            flagged = sum(fact['status'] == 'flagged' for fact in facts)
            unavailable = sum(fact['status'] == 'unavailable' for fact in facts)
            state['logs'].append(f'Acoustic proxies: {len(results)} takes, {flagged} flagged, '
                                 f'{unavailable} incomplete/unavailable. Listen before deciding; not quality certification.')
            state['status'] = 'done'
        except OutlierCheckCancelled as exc:
            state.update(status='cancelled', error=None)
            state['logs'].append(get_path_free_text(exc))
        except OutlierCheckError as exc:
            state.update(status='failed', error=get_task_failure_text(exc))
            state['logs'].append(state['error'])
        except Exception as exc:
            logger.error("Outlier check failed: %s", get_exception_evidence(exc))
            state.update(status='failed', error='Outlier check failed; no results saved. Refresh and try again.')
            state['logs'].append(state['error'])
        finally:
            state['running'] = False

    schedule_claimed_background_task(background_tasks, 'outlier_check', task, cpu_only=True)
    with _gpu_lock:
        state.update(book_token=request.expected_book_token, progress={'done': 0, 'total': 0})
    return {'status': 'started', 'experimental': True}


@router.post('/api/chunks/outlier_check/cancel')
async def cancel_outlier_check(request: OutlierCheckRequest):
    state = process_state['outlier_check']
    with _gpu_lock:
        if not state.get('running'):
            raise HTTPException(status_code=409, detail='No outlier check is running.')
        if state.get('book_token') != request.expected_book_token:
            raise HTTPException(status_code=409, detail='This outlier check belongs to another book snapshot.')
        state['cancel'] = True
    return {'status': 'cancellation_requested'}


@router.post("/api/chunks/{index}")
async def update_chunk(index: int, update: ChunkUpdate,
                       expected_book_token: Annotated[str, Query(min_length=64, max_length=64)],
                       expected_uid: Annotated[str, Query(min_length=1, max_length=128)]):
    updates = update.model_dump(exclude_unset=True)
    fields = {key: len(value) if isinstance(value, str) else None for key, value in updates.items()}
    logger.info("Updating chunk %s, field lengths: %s", index, fields)
    chunk = await asyncio.to_thread(_apply_chunk_edit, apply_chunk_update, index, updates,
                                    expected_book_token, expected_uid)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")
    logger.info("Chunk %s updated, instruct chars=%s", index, len(chunk.get("instruct") or ""))
    return _get_path_free_row(chunk)


@router.post("/api/chunks/{index}/insert")
async def insert_chunk(index: int,
                       expected_book_token: Annotated[Optional[str], Query(min_length=64, max_length=64)] = None,
                       expected_uid: Annotated[Optional[str], Query(max_length=128)] = None):
    """Insert an empty chunk after the given index."""
    chunks = await asyncio.to_thread(_apply_chunk_edit, apply_chunk_insertion, index,
                                    expected_book_token, expected_uid, recover=False)
    if chunks is None:
        raise HTTPException(status_code=404, detail="Invalid chunk index")
    return {"status": "ok", "total": len(chunks)}


@router.post("/api/chunks/{index}/narration-markup/preview")
async def preview_narration_markup(index: int, request: NarrationMarkupSelection):
    from narration_markup_edit import get_saved_narration_markup_preview
    try:
        return await asyncio.to_thread(get_saved_narration_markup_preview,
            project_manager, index, request.expected_book_token, request.expected_uid)
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/api/chunks/{index}/narration-markup/apply")
async def apply_narration_markup(index: int, request: NarrationMarkupApplication):
    from narration_markup_edit import apply_saved_narration_markup
    return await asyncio.to_thread(_apply_chunk_edit, apply_saved_narration_markup,
        project_manager, index, request.expected_book_token, request.expected_uid,
        request.binding, request.decision, recover=False)


@router.delete("/api/chunks/{index}")
async def delete_chunk(index: int,
                       expected_book_token: Annotated[Optional[str], Query(min_length=64, max_length=64)] = None,
                       expected_uid: Annotated[Optional[str], Query(max_length=128)] = None):
    """Delete a chunk at the given index."""
    result = await asyncio.to_thread(_apply_chunk_edit, apply_chunk_deletion, index,
                                    expected_book_token, expected_uid, recover=False)
    if result is None:
        raise HTTPException(status_code=400, detail="Cannot delete chunk (invalid index or last remaining chunk)")
    deleted, chunks, token = result
    return {"status": "ok", "deleted": _get_path_free_row(deleted), "undo_token": token, "total": len(chunks)}


@router.post("/api/chunks/{index}/generate")
async def generate_chunk_endpoint(index: int, background_tasks: BackgroundTasks,
                                  expected_book_token: Annotated[Optional[str], Query(min_length=64, max_length=64)] = None,
                                  expected_uid: Annotated[Optional[str], Query(min_length=1, max_length=128)] = None):
    with ensure_audio_generation_claim() as claim_id:
        try:
            _indices, requested = await asyncio.to_thread(
                ensure_audio_generation_requests, [index], expected_book_token,
                [expected_uid] if expected_uid is not None else None)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Invalid chunk index") from exc
        if not requested[index].get("text", "").strip():
            raise HTTPException(status_code=400, detail="Cannot generate audio for an empty line")

        def task():
            # Every public lifecycle write is bound to this worker's exact
            # claim. A successor that installed its own claim (or acknowledged
            # its own cancel) while this worker ran must not be overwritten
            # during completion or in the finally block (F08).
            _set_audio_task_state(start_time=time.time(),
                                  logs=[f"Generating chunk {index}..."],
                                  status="running", error=None)

            def log(message):
                _set_audio_task_state(logs_append=message)

            try:
                success, message = project_manager.generate_chunk_audio(index, admitted_chunk=requested[index])
                cancelled = not success and message == AUDIO_GENERATION_CANCELLED
                _set_audio_task_state(
                    status="cancelled" if cancelled else ("done" if success else "failed"),
                    error=None if success or cancelled else _get_render_error(message))
                if success:
                    log(f"Generation complete: {get_safe_file_name(message)}")
                else:
                    log(f"Generation failed: {_get_render_log_reason(message)}")
            except Exception as exc:
                logger.error("Single-chunk generation error: %s", get_exception_evidence(exc))
                _set_audio_task_state(status="failed", error=get_task_failure_text(exc))
                log(f"Generation failed: {type(exc).__name__}")
            finally:
                _set_audio_task_state(running=False)

        # Same GPU resource as /api/generate_batch - must not race it. See F-032.
        register_claimed_background_task(background_tasks, "audio", claim_id, task)
        return {"status": "started"}


@router.get("/api/editor/integrity")
async def get_editor_integrity():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_editor_integrity)


@router.get('/api/export_quality')
async def get_export_quality(expected_book_token: Annotated[str, Query(pattern=r'^[0-9a-f]{64}$')]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_export_quality_sync, expected_book_token)


def _get_export_quality_sync(token):
    with ensure_book_state(DATA_DIR):
        check_chunk_identity(0, token)
    result = get_session_evidence(DATA_DIR, process_state, token)
    with ensure_book_state(DATA_DIR):
        check_chunk_identity(0, token)
    return result


@router.get('/api/export_mastering')
async def get_export_mastering(expected_book_token: Annotated[str, Query(pattern=r'^[0-9a-f]{64}$')]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_export_mastering_sync, expected_book_token)


def _get_export_mastering_sync(token):
    with ensure_book_state(DATA_DIR):
        check_chunk_identity(0, token)
        captured = [(name, copy.deepcopy(state.get('mastering_reports', [])))
                    for name in ('audio', 'm4b_export', 'chapter_export')
                    if not (state := process_state[name]).get('running')]
    reports, unavailable = [], 0
    for name, candidates in captured:
        for report in candidates:
            if report.get('book_token') != token:
                continue
            path = os.path.join(DATA_DIR, report['file'])
            if not is_path_inside(path, DATA_DIR):
                unavailable += 1
                continue
            try:
                stat = os.stat(path)
                before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                digest = get_audio_sha256(path)
                stat = os.stat(path)
                after = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if digest != report['sha256'] or before != after:
                    unavailable += 1
                    continue
            except OSError:
                unavailable += 1
                continue
            # A newly admitted export invalidates an older measurement snapshot.
            state = process_state[name]
            if state.get('running') or report not in state.get('mastering_reports', []):
                unavailable += 1
                continue
            reports.append(report)
    with ensure_book_state(DATA_DIR):
        check_chunk_identity(0, token)
    return {'book_token': token, 'reports': reports, 'unavailable': unavailable}


router.include_router(ariel_abs_router)
router.include_router(ariel_exports_router)
router.include_router(ariel_readalong_router)
router.include_router(ariel_batch_audio_router)
router.include_router(ariel_reports_router)
