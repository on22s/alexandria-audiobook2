from json_depth import SCRIPT_MAX_JSON_DEPTH, check_json_depth, loads_bounded
from audio_generation_owner import AUDIO_GENERATION_CANCELLED, AudioGenerationCancelled
from merge_integrity import get_source_integrity, is_source_integrity_admitted
from pathlib import Path
from file_access import get_task_failure_text
from review_startup import get_exception_evidence, get_path_free_text, get_safe_error, get_safe_file_name
from validation_reporting import get_log_safe_value
from review_report import get_review_report_info, apply_review_report_explanation
from completed_review_receipt import get_review_progress_paths
from book_state_transaction import (allow_damaged_export_records, ensure_book_state, reuse_book_state,
    get_book_operation_identity, get_book_operation_token, get_book_snapshot, get_book_snapshot_token,
    raise_if_book_journal_invalid)
from voice_storage import raise_book_fault, raise_book_record_fault, translate_book_storage_errors
from chunk_status_journal import get_chunk_state_file_version, get_chunk_status_journal_path
from task_ownership import ensure_startup_recovery
from windows_subprocess_owner import WindowsOwnerCleanupError
import asyncio
import copy
import errno
import functools
import hashlib
import pronunciation
import logging
import json
import os
import re
import soundfile
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from bisect import bisect_right
from contextlib import contextmanager, ExitStack
from typing import Annotated, Any, List, NamedTuple, Optional

from core import ScriptJSONRoute
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, Query, Request, Path as PathParameter
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse, Response
from starlette.background import BackgroundTask
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StrictInt, StrictBool, field_validator
from publication_preview import get_publication_review, get_publication_preview, get_publication_selection
from config_settings import load_app_config
from export_limits import MAX_PAUSE_MS
from audio_mastering import MasteringOptions, get_audio_sha256
from audio_take_history import _version
from export_quality import ExportQualityOptions
from export_quality_session import ExportQualityAttempt, get_session_evidence
from export_publication import get_export_editor_revision
from project_scope_exports import (get_export_reader_identity, open_current_export_reader,
                                   require_scope_export_current)
from audio_stream_response import AudioStreamResponse
from export_download import ExportFileResponse, open_export_reader

from book_placeholder import is_book_placeholder, is_book_placeholder_stream
from export_download import SWITCH_IN_PROGRESS
from core import (
    _init_task_log,
    AppError,
    mark_expected_probe_response,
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
    _load_voicelab_config, _llm_summarize_report, _is_evidence_bound_summary,
    _save_upload_limited,
    _warn_corrupted_json,
    _gpu_lock,
    check_global_gpu_lock,
    claim_gpu_task, schedule_claimed_background_task,
    reserve_background_task, register_claimed_background_task, release_gpu_task_claim,
    process_state, is_task_running, set_running_task_flag, update_claimed_task_state,
    project_manager,
)
from generation_checkpoint_deltas import load_generation_checkpoint_document
from generation_checkpoint_shards import get_generation_checkpoint_artifacts
from editor_poll_snapshot import EditorPollSnapshots, get_snapshot_digest
from editor_html_sources import get_active_html_choices, get_bound_html_rows, get_editor_html_choices
from editor_review_facts import get_editor_review_facts
from speech_verification_receipt import get_speech_verification_chunk_view
from take_retention import admit_take_history_edit
from json_metadata import safe_load_json
from utils import file_lock, is_path_inside, is_windows_reserved_device_name
from project import (GENERATION_INPUTS_CHANGED, CHAPTER_EXPORT_DIR, CHAPTER_TEMPLATE_FIELDS, NARRATOR_GENERATION_FIELDS,
                     DEFAULT_CHAPTER_TEMPLATE, get_chapter_export_rows, get_chapter_selection, get_index_selection,
                     get_chunk_generation_requests, get_playback_pause_plan,
                     get_playback_trim_plan, get_speaker)
from runtime_estimate import get_book_runtime_estimate
from routers.voices import get_script_speaker
from tts import (GeneratedAudioError, UnsupportedVoiceBackendError, get_tts_failure_classification,
                 get_configured_narrator_spelling, get_voice_config_key, is_narrator_name,
                 iter_dispatch_voice_names, voice_category, get_chunk_render_voice_selection, get_ensemble_member_names,
                 ExportCancelled, ensure_audio_export_active, get_pause_duration_ms)
from timeline_anchors import TIMELINE_KEYS, build_uid_index, get_style_timeline_index, resolve_timeline_anchors
from voice_collisions import require_one_voice_per_person
from delivery_clips import (DELIVERY_VIEW_FIELDS, _get_timed_config, get_delivery_clip_problems,
                            get_delivery_clip_refused_lines, get_delivery_clip_views,
                            get_orphaned_delivery_assignments)
import voice_drift


logger = logging.getLogger("AlexandriaUI")
router = APIRouter(route_class=ScriptJSONRoute)


def build_zip_download(members, filename, *, fence_root=None, expected=None):
    """Build a ZIP on disk and remove it after FileResponse finishes.

    Each member is copied from one opened file, so a book switch's
    placeholder (#1660) is left out by what was opened, not by its name.
    409 when every member was one."""
    fd, path = tempfile.mkstemp(prefix=".alexandria-export-", suffix=".zip", dir=DATA_DIR)
    os.close(fd)
    try:
        written = 0
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            for source, name in members:
                stream = (open_current_export_reader(fence_root, source, expected=expected)
                          if fence_root is not None else open(source, "rb"))
                with stream:
                    info = os.fstat(stream.fileno())
                    if is_book_placeholder_stream(stream, info.st_size):
                        continue
                    entry = zipfile.ZipInfo(name, time.localtime(info.st_mtime)[:6])
                    with archive.open(entry, "w", force_zip64=True) as out:
                        shutil.copyfileobj(stream, out, 65536)   # bounded source reads
                    written += 1
        if members and not written:
            raise HTTPException(status_code=409, detail=SWITCH_IN_PROGRESS)
    except BaseException:
        os.unlink(path)
        raise
    return FileResponse(path, filename=filename, media_type="application/zip",
                        background=BackgroundTask(os.unlink, path))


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
        except (ValueError, OSError, KeyError, TypeError) as error:
            state['logs'].append('Timing failed: ' + get_safe_error(error))
            raise HTTPException(status_code=409, detail=str(error)) from error
    # Both the bounded ffmpeg decode and whisper.cpp --no-gpu provider are CPU
    # work. Keep the per-task lease and cancellation ownership through cleanup.
    return await run_claimed_task_worker('word_timing', run, cpu_only=True)


from audio_stream_response import AudioStreamResponse as WordTimingAudioResponse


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
        raise HTTPException(status_code=409, detail=str(error)) from error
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
    from audio_generation_owner import AudioGenerationCancelled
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
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as error:
            state['logs'].append('Speech check failed: '+get_safe_error(error))
            raise HTTPException(status_code=409,detail=str(error)) from error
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

class BatchGenerateRequest(BaseModel):
    indices: List[StrictInt] = Field(min_length=1)
    expected_book_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_uids: Optional[List[Annotated[str, Field(min_length=1, max_length=128)]]] = None
    expected_repair_revision: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")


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


def get_audio_repair_revision(chunks):
    """Bind a preview to rows and the voice/settings inputs generation will read."""
    files = []
    for path in (project_manager.voice_config_path,
                 os.path.join(project_manager.root_dir, "character_aliases.json"), CONFIG_PATH,
                 pronunciation.get_pronunciation_path()):
        try:
            value = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except FileNotFoundError:
            value = None
        files.append(value)
    return get_snapshot_digest([chunks, files])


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


def _require_export_download(path, missing_detail, *, probe=False):
    """404 for a missing export, 409 while a book switch holds its name.

    Downloads run without the book lock. A switch creating or removing an
    export briefly leaves a placeholder there (#1660); serving it would hand
    the user 64 bytes named audiobook.mp3."""
    if not os.path.exists(path):
        with mark_expected_probe_response(expected=probe):
            raise HTTPException(status_code=404, detail=missing_detail)
    if is_book_placeholder(path):   # early answer; the served descriptor is checked again
        raise HTTPException(status_code=409, detail=SWITCH_IN_PROGRESS)


@router.head("/api/audiobook")
@router.get("/api/audiobook")
async def get_audiobook(request: Request = None):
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


def _get_editor_delivery_voices(chunks):
    try:
        return resolve_timeline_anchors(project_manager.get_voice_config_for_update(), chunks)
    except (ValueError, OSError, RecursionError):
        # Voice data is optional for editing a line.
        return {}


def _get_editor_delivery_clip_views(chunks):
    """Per-row delivery clip fields; empty for a book without delivery data."""
    try:
        return get_delivery_clip_views(project_manager.get_voice_config_for_update(), chunks)
    except (ValueError, OSError, RecursionError):
        # Voice data is optional for editing a line.
        return {}


def _get_editor_delivery_clip_orphans(chunks):
    """List missing assignments without exposing the rest of the voice config."""
    try:
        return get_orphaned_delivery_assignments(project_manager.get_voice_config_for_update(), chunks)
    except (ValueError, OSError, RecursionError):
        # Voice data is optional for reviewing lines.
        return {}


def _is_clone_delivery(voices, chunk, index):
    if not voices:
        return False
    try:
        name, effective, _ = get_chunk_render_voice_selection(voices, chunk.get('speaker'), chunk, index)
        return voice_category(effective.get(name)) == 'clone'
    except (ValueError, TypeError, AttributeError, RecursionError):
        # An unusable saved alias or timeline cannot identify a clone.
        return False


def _get_delivery_boundaries(entry):
    boundaries = set()
    if isinstance(entry, dict):
        for key in TIMELINE_KEYS:
            points = entry.get(key)
            if not isinstance(points, list):
                continue
            for point in points:
                if isinstance(point, dict):
                    try:
                        boundaries.add(get_style_timeline_index(point))
                    except ValueError:
                        # The dispatcher rejects a reached invalid index at every position.
                        continue
    return boundaries


def _get_delivery_window(voices, speaker, index, by_name, narrator_boundaries):
    """The active path cannot change until a reached entry crosses a timeline point."""
    name = get_voice_config_key(speaker, voices)
    try:
        path = iter_dispatch_voice_names(voices, name, index)
        uses_narrator = any(is_narrator_name(key) for key, _ in path)
    except (ValueError, TypeError, AttributeError, RecursionError):
        # Malformed paths still go through the authoritative selector below.
        uses_narrator = True
    if uses_narrator:
        # A narrator can redirect to a focus voice, a sibling alias, or a whole
        # version entry that carries its own timeline.
        points = narrator_boundaries
    else:
        points = sorted(set().union(*(by_name.get(key, ()) for key, _ in path)))
    offset = bisect_right(points, index)
    return (points[offset - 1] if offset else -1,
            points[offset] if offset < len(points) else float('inf'), uses_narrator)


class _EditorDeliveryCast:
    """A detached, ordered cast and a bounded memo of its last completed view."""

    def __init__(self, voices):
        self.voices = voices
        narrator = voices.get(get_configured_narrator_spelling(voices))
        narrator = narrator if isinstance(narrator, dict) else {}
        self.dynamic_narrator = narrator.get('narrator_strategy') not in (None, 'global')
        self.by_name = {name: _get_delivery_boundaries(entry) for name, entry in voices.items()}
        all_points = set().union(*self.by_name.values())
        versions = narrator.get('versions')
        if isinstance(versions, dict):
            for entry in versions.values():
                all_points.update(_get_delivery_boundaries(entry))
        self.narrator_boundaries = sorted(all_points)
        self.answers = {}

    def ensure_chunk_views(self, chunks):
        prior_answers = self.answers
        answers = {}
        windows = {}
        views = []
        for index, chunk in enumerate(chunks):
            speaker = chunk.get('speaker')
            if isinstance(speaker, str):
                window = windows.get(speaker)
                if window is None or index >= window[1]:
                    window = windows[speaker] = _get_delivery_window(
                        self.voices, speaker, index, self.by_name, self.narrator_boundaries)
                key = (speaker, window[0])
                if window[2] and self.dynamic_narrator:
                    context = tuple(map(chunk.get, NARRATOR_GENERATION_FIELDS))
                    if any(value is not None and not isinstance(value, str) for value in context):
                        context = json.dumps(context, separators=(',', ':'))
                    key += (context,)
                if key not in answers:
                    answers[key] = (prior_answers[key] if key in prior_answers else
                                    _is_clone_delivery(self.voices, chunk, index))
                if answers[key]:
                    chunk = {**chunk, 'clone_ignores_delivery': True}
            views.append(chunk)
        # Concurrent readers share only complete answers for this exact cast.
        self.answers = answers
        return views


def _ensure_editor_html_sources(index, expected_uid, *, new_text=None, deleting=False):
    """Bind legacy choices to their rows before a deletion or text edit loses order."""
    choices = get_active_html_choices(SCRIPT_PATH)
    if not choices:
        return
    manager = project_manager
    with admit_take_history_edit(manager.root_dir), manager._chunks_lock, file_lock(manager.chunks_path):
        chunks = manager._get_structure_edit_rows_locked(index, expected_uid)
        if not 0 <= index < len(chunks) or (deleting and len(chunks) <= 1):
            return
        bound = get_bound_html_rows(chunks, choices, index, new_text)
        if bound != chunks:
            manager._save_chunks_locked(bound)


def _get_editor_chunk_views(chunks, book_token):
    views = []
    try:
        active_choices = get_active_html_choices(SCRIPT_PATH)
    except RecursionError:
        active_choices = []  # The lines still show, without reading labels. Edits refuse.
    choices = get_editor_html_choices(chunks, active_choices)
    for index, chunk in enumerate(chunks):
        view = get_speech_verification_chunk_view(chunk, book_token, project_manager.get_chunk_audio_path)
        view.pop('html_choice', None)
        view.pop('html_choices', None)
        if index in choices:
            indices, flags = choices[index]
            if flags and len(indices) == 1:
                view['html_choice'] = dict(flags[0])
            elif flags:
                # A speaker change would affect the other entries in this group.
                view['html_choices'] = [dict(flag) for flag in flags]
        view.pop('_retained_take', None)
        view.pop('clone_ignores_delivery', None)
        for field in DELIVERY_VIEW_FIELDS:
            view.pop(field, None)
        views.append(_get_path_free_row(view))
    return views


class _CapturedEditorView(NamedTuple):
    chunks: list
    cast: _EditorDeliveryCast
    polls: EditorPollSnapshots


_editor_book_token = None
_editor_poll_snapshots = EditorPollSnapshots()
_editor_delivery_cast = (None, None)


def _capture_editor_view(chunks, book_token):
    """Caller holds the book lock. Bind history and cast before releasing it."""
    global _editor_book_token, _editor_poll_snapshots, _editor_delivery_cast
    views = _get_editor_chunk_views(chunks, book_token)
    for index, fields in _get_editor_delivery_clip_views(chunks).items():
        views[index] = {**views[index], **fields}
    voices = _get_editor_delivery_voices(chunks)
    if book_token != _editor_book_token:
        _editor_book_token = book_token
        _editor_poll_snapshots = EditorPollSnapshots()
        _editor_delivery_cast = (None, None)
    # The order of matching narrator versions affects the selected voice.
    digest = hashlib.sha256(json.dumps(voices, separators=(',', ':')).encode()).digest()
    if digest != _editor_delivery_cast[0]:
        _editor_delivery_cast = (digest, _EditorDeliveryCast(voices))
    return _CapturedEditorView(views, _editor_delivery_cast[1], _editor_poll_snapshots)


def _ensure_editor_selection():
    """Refuse operations against retained chunks from an older selection."""
    from script_selection_binding import (
        MalformedSelectionState, SELECTION_STATE_RESTORE_ADVICE, require_published_selection)

    try:
        require_published_selection(os.path.dirname(SCRIPT_PATH))
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        detail = str(error)
        if isinstance(error, MalformedSelectionState):
            detail = f"{detail}. {SELECTION_STATE_RESTORE_ADVICE} before retrying."
        raise HTTPException(status_code=409, detail=detail) from error


CHUNK_SNAPSHOT_CONFLICT_DETAIL = (
    "Saved book state is unreadable. Reload or switch books before continuing; "
    "saved progress and audio have been preserved."
)


class _ExportAdmission(NamedTuple):
    rows: list | None
    token: str
    versions: tuple


def _export_chunk_versions():
    snapshot = project_manager.chunks_path
    return (get_chunk_state_file_version(snapshot),
            get_chunk_state_file_version(get_chunk_status_journal_path(snapshot)))


def _require_export_chunks():
    """Request-time export admission: refuse before a worker is enqueued.

    Read the saved rows only, under non-recovering admission. The mutating
    loader would regenerate/backfill a corrupt or absent snapshot, silently
    repairing the very evidence a stale journal conflict is meant to protect.
    A genuinely absent snapshot is not a conflict; any other unreadable state
    is. Keep the absent pair distinct from a saved empty array, and bind the
    rows to the selected book and the two files that supplied them.
    """
    try:
        with ensure_book_state(DATA_DIR, recover=False):
            _ensure_editor_selection()
            versions = _export_chunk_versions()
            try:
                rows = project_manager.read_saved_chunk_rows()
            except FileNotFoundError:
                rows = None
            if _export_chunk_versions() != versions:
                raise ValueError("Editor rows changed during export admission")
            return _ExportAdmission(rows, get_book_operation_token(DATA_DIR), versions)
    except (ValueError, OSError, RecursionError) as error:
        # Non-recovering admission refuses a pending book transaction without
        # mutating its staged publication artifacts.
        raise_book_record_fault(error)
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error


def _assert_export_admission_locked(admission):
    """Verify the same selection and row versions under book admission."""
    _ensure_editor_selection()
    if get_book_operation_token(DATA_DIR) != admission.token:
        raise ValueError("The selected book changed during export admission")
    if _export_chunk_versions() != admission.versions:
        raise ValueError("Editor rows changed during export admission")


class _ExportReadAdmission:
    """Non-recovering admission whose *entry* conflict is an actionable 409.

    Errors raised inside the scope (for example a malformed chapter request)
    pass through unchanged so genuine content validation keeps its own codes.
    """
    def __enter__(self):
        try:
            self._context = ensure_book_state(DATA_DIR, recover=False)
            return self._context.__enter__()
        except (ValueError, OSError, RecursionError) as error:
            raise_book_record_fault(error)
            raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
                                key='error.book.chunk_snapshot_unreadable') from error

    def __exit__(self, *exc_info):
        return self._context.__exit__(*exc_info)


def _chapter_preview_with_rows(admission, **options):
    """Validate identity and consume admitted rows under one read-only admission."""
    def checked():
        try:
            _assert_export_admission_locked(admission)
        except (ValueError, OSError, RecursionError) as error:
            raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error
    with _ExportReadAdmission():
        checked()
        result = project_manager.preview_chapter_filenames(rows=admission.rows or [], **options)
        checked()
        return result


def _reserve_export_task(background_tasks, task_name, admission, callback):
    """Verify identity, then reserve under the held book lock (book before GPU).

    The reservation's verify hook runs while that admission is still held and
    reuses it, so a completed switch cannot slip between the last check and the
    claim. The worker verifies its source again independently.
    """
    try:
        with ensure_book_state(DATA_DIR, recover=False):
            _assert_export_admission_locked(admission)
            def verify():
                with reuse_book_state(DATA_DIR):
                    _assert_export_admission_locked(admission)
            return schedule_claimed_background_task(
                background_tasks, task_name, callback, verify=verify)
    except (ValueError, OSError, RecursionError) as error:
        raise_book_record_fault(error)
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
                            key='error.book.chunk_snapshot_unreadable') from error


def _ensure_editor_chunks():
    """Load rows without inventing IDs or discarding persisted progress."""
    try:
        _ensure_editor_selection()
        chunks = project_manager.load_chunks()
    except (ValueError, OSError) as error:
        raise_book_fault(error)
        raise HTTPException(status_code=409, detail=str(error)) from error
    seen = set()
    for position, chunk in enumerate(chunks):
        chunk_id = chunk.get('id')
        if type(chunk_id) is not int or chunk_id < 0 or chunk_id in seen:
            raise HTTPException(status_code=409, detail=(
                f"Editor chunk at position {position} has a missing, invalid or duplicate id. "
                "Repair chunks.json before continuing; saved progress and audio are retained."))
        seen.add(chunk_id)
    return chunks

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


_audio_duration_cache = {}


def get_audio_duration(path):
    """Seconds of audio at path, cached by path, mtime and size so Editor polls stay cheap."""
    stat = os.stat(path)
    key = (path, stat.st_mtime_ns, stat.st_size)
    if key not in _audio_duration_cache:
        if len(_audio_duration_cache) > 50000:
            _audio_duration_cache.clear()
        _audio_duration_cache[key] = soundfile.info(path).duration
    return _audio_duration_cache[key]


def get_chunk_audio_durations(chunks):
    """Measure rendered chunk audio inside the project; count unreadable files."""
    durations = {}
    unreadable = 0
    for chunk in chunks:
        if not isinstance(chunk, dict) or chunk.get('status') != 'done':
            continue
        path = chunk.get('audio_path')
        if not project_manager._is_project_audio_path(path):
            continue
        try:
            durations[chunk.get('id')] = get_audio_duration(
                os.path.join(project_manager.root_dir, path))
        except Exception:
            unreadable += 1
    return durations, unreadable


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


def get_editor_book_identity(root):
    """Caller holds the book transaction lock across reading and using identity."""
    return get_book_operation_identity(root)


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



def check_chunk_identity(index, expected_book_token=None, expected_uid=None):
    """Caller holds the book lock through the following mutation."""
    root = os.path.dirname(SCRIPT_PATH)
    _ensure_editor_selection()
    if (expected_book_token is not None
            and expected_book_token != get_snapshot_digest(get_editor_book_identity(root))):
        raise HTTPException(status_code=409, detail="Active book changed; reload the Editor before saving")
    if expected_uid is not None:
        chunks = project_manager.load_chunks()
        if not (0 <= index < len(chunks)) or chunks[index].get("uid") != expected_uid:
            raise HTTPException(status_code=409, detail="Editor row changed; reload before saving")
        return chunks


@contextmanager
def ensure_audio_generation_claim():
    """Exclude book switching before any admission await, rolling back failures."""
    claim_id = reserve_background_task("audio")
    try:
        yield claim_id
    except BaseException:
        release_gpu_task_claim("audio", claim_id, pending_only=True)
        raise


def ensure_audio_generation_requests(indices, expected_book_token=None, expected_uids=None,
                                     expected_repair_revision=None):
    """Read and bind selection once while its caller owns the audio reservation."""
    root = os.path.dirname(SCRIPT_PATH)
    with ensure_book_state(root):
        _ensure_editor_selection()
        identity = get_snapshot_digest(get_editor_book_identity(root))
        if (expected_book_token is not None and expected_book_token != identity):
            raise HTTPException(status_code=409, detail="Active book changed; reload before rendering")
        chunks = project_manager.load_chunks()
        if get_snapshot_digest(get_editor_book_identity(root)) != identity:
            raise HTTPException(status_code=409, detail="Active book changed; reload before rendering")
        if expected_repair_revision is not None:
            if (expected_book_token is None or expected_uids is None
                    or expected_repair_revision != get_audio_repair_revision(chunks)):
                raise HTTPException(status_code=409, detail="Repair preview changed; preview the selection again.")
        selected = get_index_selection(indices, len(chunks))
        if expected_uids is not None:
            if len(expected_uids) != len(indices):
                raise HTTPException(status_code=422, detail="Provide one UID per selected index")
            if any(chunks[index].get("uid") != uid for index, uid in zip(indices, expected_uids)):
                raise HTTPException(status_code=409, detail="Editor row changed; reload before rendering")
        _refuse_unusable_voices(chunks, selected)
        return selected, get_chunk_generation_requests(chunks, selected)


def _refuse_unusable_voices(chunks, selected, voices=None):
    """Refuse lines of a person with two saved voices (#3413), then, by line,
    assigned delivery clips generation could not use (Rule 8).

    A caller that already loaded the voice config passes it as ``voices``.
    """
    if voices is None:
        try:
            voices = project_manager.get_voice_config_for_update()
        except (ValueError, OSError):
            # Unreadable voices fail every line at generation, as before.
            return
    # A delivery clip is another take of the same voice, so the lines that use one do not count.
    speakers = [get_speaker(chunk) for chunk in chunks]
    require_one_voice_per_person(_get_timed_config(voices, build_uid_index(chunks)), speakers,
                                 [speakers[index] for index in selected])
    problems = get_delivery_clip_problems(voices, chunks, selected)
    if problems:
        lines = get_delivery_clip_refused_lines(problems)
        raise AppError(409, f"Delivery clips cannot be used on {lines}. "
                            "Fix the clip or clear these assignments, then generate again.",
                       key="error.generation.delivery_clips_unusable", values={"lines": lines},
                       data={"delivery_problems": problems})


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
                'chunk': copy.deepcopy(deleted), 'index': index}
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
        chunks = project_manager.restore_chunk(receipt['index'], copy.deepcopy(receipt['chunk']))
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
                state["logs"].append(f"NOT MEASURED: {get_path_free_text(report['error'])}")
                return
            flagged = voice_drift.apply_drift_results(
                project_manager, report["results"], threshold, expected_chunks=chunks)
            scored = sum(1 for r in report["results"] if r["score"] is not None)
            state["logs"].append(
                f"Checked {scored} chunk(s) at threshold {threshold}: {flagged} flagged.")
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

class MergeRequest(BaseModel):
    export_quality: Optional[ExportQualityOptions] = None
    mastering: Optional[MasteringOptions] = None
    integrity_confirmation: Optional[str] = Field(None, min_length=64, max_length=64,
                                                  pattern="^[0-9a-f]{64}$")


def _ensure_editor_integrity_locked():
    """Caller holds book state; fence the selection before reading any rows.

    Without the fence a source switch can leave a pending publication whose
    old compacted rows - or rows regenerated from the retained old script -
    would otherwise be certified as belonging to the newly selected book.
    """
    _ensure_editor_selection()
    try:
        chunks = project_manager.load_chunks()
    except (ValueError, OSError) as error:
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error
    state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
    try:
        script_bytes = Path(SCRIPT_PATH).read_bytes()
    except FileNotFoundError:
        script_bytes = b""
    return get_source_integrity(state, script_bytes, chunks, data_dir=DATA_DIR), chunks


def _ensure_editor_integrity():
    with ensure_book_state(DATA_DIR):
        report, _chunks = _ensure_editor_integrity_locked()
        return report


@router.get("/api/editor/integrity")
async def get_editor_integrity():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_editor_integrity)


def get_export_quality_attempt(request, state, *, audacity=False, expected_token=None):
    # A cancelled queued worker must not start book I/O for evidence capture.
    ensure_audio_export_active(lambda: state.get('cancel', False))
    options = getattr(request, 'export_quality', None)
    with ensure_book_state(DATA_DIR, recover=expected_token is None):
        _ensure_editor_selection()
        token = get_snapshot_digest(get_editor_book_identity(DATA_DIR))
        if expected_token is not None and token != expected_token:
            raise ValueError("The selected book changed during export admission")
        # Stamp the input revision at admitted start under the book lock.
        return ExportQualityAttempt(state, token,
            options.model_dump() if options is not None else None, audacity=audacity,
            data_dir=DATA_DIR)


def record_export_quality_error(attempt, error):
    if attempt is None:
        return
    if isinstance(error, ExportCancelled):
        attempt.finish(False, 'Export cancelled')
    else:
        attempt.fail(error)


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


def ensure_export_mastering_context(request, state):
    """Initialize measurements only after this worker owns its task slot."""
    state['mastering_reports'] = []
    if request is None or request.mastering is None:
        return {}
    with ensure_book_state(DATA_DIR):
        token = get_snapshot_digest(get_editor_book_identity(DATA_DIR))
    def publish(report):
        state['mastering_reports'].append({**report, 'book_token': token})
    return {'mastering': request.mastering.model_dump(), 'mastering_callback': publish}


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


class AbsConfigRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_url: str = Field(max_length=2048)
    # Any JSON value at parse time: Pydantic's 422 echoes a non-string
    # api_key verbatim despite SecretStr, so the type is checked manually in
    # _save_abs_config_sync with a sanitized 400 (N4). Strings still work.
    api_key: Optional[Any] = Field(default=None)
    library_id: Optional[str] = Field(default=None, max_length=200)
    folder_id: Optional[str] = Field(default=None, max_length=200)


class AbsPreviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')
    export_file: str = Field(pattern=r'^(cloned_audiobook\.mp3|audiobook\.m4b)$')
    library_id: str = Field(max_length=200)
    folder_id: str = Field(max_length=200)
    title: str = Field(max_length=500)
    author: Optional[str] = Field(default='', max_length=1000)
    series: Optional[str] = Field(default='', max_length=1000)
    base_url: str = Field(max_length=2048)


class AbsSendRequest(AbsPreviewRequest):
    preview_id: str = Field(max_length=64)
    right_to_share: StrictBool = False
    acknowledge_unknown: StrictBool = False


class AbsReconcileRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    delivery_id: str = Field(max_length=64)


class AbsDiscardRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    delivery_id: str = Field(max_length=64)
    confirm: StrictBool = False


class AbsCancelRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    preview_id: str = Field(max_length=64)


def _abs_book_check(token):
    with ensure_book_state(DATA_DIR, guard=lambda: raise_if_book_journal_invalid(DATA_DIR)):
        check_chunk_identity(0, token)


def _read_abs_key_presence(base_url):
    """(present, reason): True/False when known, None when the store cannot answer.

    A store failure is not the same as "no key stored". An insecure backend is
    also not the same as an unavailable one: it has its own advice. Neither the
    key nor the store error text ever leaves this process.
    """
    import audiobookshelf_delivery as delivery
    if not base_url:
        return False, None
    try:
        return bool(delivery.get_api_key(base_url)), None
    except delivery.InsecureBackendError:
        return None, 'credential-store-insecure'
    except delivery.DeliveryError as error:
        if error.status != 503:
            raise
        return None, 'credential-store-unavailable'


def _abs_config_response(config, key_present, key_status=None):
    response = {'base_url': config.get('base_url'), 'has_key': key_present,
                'library_id': config.get('library_id'), 'folder_id': config.get('folder_id')}
    if key_status:
        response['key_status'] = key_status
    return response


_abs_config_save_lock = threading.Lock()
_MAX_ABS_CONFIG_BYTES = 1024 * 1024


def _sync_abs_config_dir(directory):
    if os.name == 'nt':
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, AttributeError):
        pass


def _get_abs_config_snapshot(config_path):
    """Snapshot regular-file bytes and mode without following symlinks or blocking."""
    try:
        info = os.lstat(config_path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, 'Audiobookshelf server config is not a regular file')
    flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    try:
        fd = os.open(config_path, flags)
    except FileNotFoundError:
        return None
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EINVAL, 'Audiobookshelf server config is not a regular file')
        if opened.st_size > _MAX_ABS_CONFIG_BYTES:
            raise OSError(errno.EFBIG, 'Audiobookshelf server config exceeds snapshot limit')
        handle = os.fdopen(fd, 'rb')
        fd = None
        with handle:
            data = handle.read(_MAX_ABS_CONFIG_BYTES + 1)
        if len(data) > _MAX_ABS_CONFIG_BYTES:
            raise OSError(errno.EFBIG, 'Audiobookshelf server config exceeds snapshot limit')
        return (data, stat.S_IMODE(opened.st_mode))
    finally:
        if fd is not None:
            os.close(fd)


def _replace_abs_config(temporary, abs_path):
    """os.replace with the short Windows sharing-violation retry of atomic_json_write."""
    for attempt in range(5):
        try:
            os.replace(temporary, abs_path)
            return
        except OSError as error:
            if attempt == 4 or getattr(error, 'winerror', None) not in (5, 32):
                raise
            time.sleep(0.05 * (2 ** attempt))


def _get_abs_send_state(delivery):
    """Copy the live previews and cancel events that save_server_config clears."""
    with delivery._preview_lock:
        return dict(delivery._previews), dict(delivery._cancel_events)


def _restore_abs_send_state(delivery, send_state, *, config_restored):
    """A failed save must not take away Cancel or a preview of the unchanged server."""
    previews, cancel_events = send_state
    with delivery._preview_lock:
        for preview_id, event in cancel_events.items():
            # An upload that ended meanwhile has no progress entry; leave it gone.
            if preview_id in delivery._upload_progress:
                delivery._cancel_events.setdefault(preview_id, event)
        if config_restored:
            for preview_id, preview in previews.items():
                if preview_id not in delivery._upload_progress:
                    delivery._previews.setdefault(preview_id, preview)


def _restore_abs_config_bytes(config_path, snapshot):
    abs_path = os.path.abspath(config_path)
    directory = os.path.dirname(abs_path) or '.'
    if snapshot is None:
        try:
            os.unlink(abs_path)
        except FileNotFoundError:
            return
        _sync_abs_config_dir(directory)
        return
    previous_bytes, previous_mode = snapshot
    fd, temporary = tempfile.mkstemp(prefix='.publication-', dir=directory)
    replaced = False
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(previous_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, previous_mode)
        _replace_abs_config(temporary, abs_path)
        replaced = True
        _sync_abs_config_dir(directory)
    finally:
        if not replaced:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                logger.warning(
                    'Could not remove temporary Audiobookshelf config rollback file: %s',
                    get_exception_evidence(cleanup_error),
                )


@router.post('/api/abs/config')
async def save_abs_config(request: AbsConfigRequest):
    return await asyncio.to_thread(_save_abs_config_sync, request)


def _save_abs_config_sync(request):
    import audiobookshelf_delivery as delivery
    stored = None
    if request.api_key is not None and not isinstance(request.api_key, str):
        raise HTTPException(status_code=400, detail='API key must be a string.')
    raw_key = request.api_key if isinstance(request.api_key, str) and request.api_key.strip() else None
    config_path = os.path.join(DATA_DIR, delivery.CONFIG_NAME)
    try:
        if raw_key is not None:
            delivery._validate_base_url(request.base_url)
        with _abs_config_save_lock:
            snapshot = None
            if raw_key is not None:
                try:
                    snapshot = _get_abs_config_snapshot(config_path)
                except OSError as snapshot_error:
                    logger.warning(
                        'Could not snapshot Audiobookshelf server config before key save: %s',
                        get_exception_evidence(snapshot_error),
                    )
                    raise delivery.DeliveryError(
                        'Could not safely back up the existing Audiobookshelf server settings '
                        'before saving the API key. Nothing was changed. Save the server once '
                        'without the API key to replace the settings file, then add the key.',
                        503,
                    ) from snapshot_error
                send_state = _get_abs_send_state(delivery)
            config = delivery.save_server_config(DATA_DIR, request.base_url,
                                                 request.library_id, request.folder_id)
            if raw_key is not None:
                try:
                    stored = delivery.save_api_key(config['base_url'], raw_key)
                except BaseException as error:
                    config_restored = False
                    try:
                        _restore_abs_config_bytes(config_path, snapshot)
                        config_restored = True
                    except OSError as rollback_error:
                        logger.warning(
                            'Could not restore Audiobookshelf server config after key save failed: %s',
                            get_exception_evidence(rollback_error),
                        )
                        if isinstance(error, delivery.DeliveryError):
                            recovery_note = (
                                'New server settings could not be removed; '
                                'save the server settings again.'
                                if snapshot is None
                                else 'Previous server settings could not be restored; '
                                'save the server settings again.'
                            )
                            raise delivery.DeliveryError(
                                f'{error} {recovery_note}',
                                error.status,
                            ) from error
                    finally:
                        _restore_abs_send_state(delivery, send_state, config_restored=config_restored)
                    raise
        key_present, key_status = _read_abs_key_presence(config['base_url'])
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    response = _abs_config_response(config, key_present, key_status)
    response['key_store'] = stored
    return response


@router.get('/api/abs/config')
async def get_abs_config():
    return await asyncio.to_thread(_get_abs_config_sync)


def _get_abs_config_sync():
    import audiobookshelf_delivery as delivery
    with translate_book_storage_errors():
        config = delivery.get_server_config(DATA_DIR)
    try:
        key_present, key_status = _read_abs_key_presence(config.get('base_url'))
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return _abs_config_response(config, key_present, key_status)


@router.get('/api/abs/libraries')
async def list_abs_libraries(base_url: Annotated[Optional[str], Query(max_length=2048)] = None):
    return await asyncio.to_thread(_list_abs_libraries_sync, base_url)


def _list_abs_libraries_sync(base_url):
    import audiobookshelf_delivery as delivery
    with translate_book_storage_errors():
        config = delivery.get_server_config(DATA_DIR)
    try:
        server = delivery._validate_base_url(base_url or config.get('base_url'))
        token = delivery.get_api_key(server)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server. Save one first.')
    try:
        libraries = delivery.get_libraries(server, token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return {'base_url': server, 'libraries': libraries}


@router.post('/api/abs/preview')
async def preview_abs_send(request: AbsPreviewRequest):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_preview_abs_send_sync, request)


def _preview_abs_send_sync(request):
    import audiobookshelf_delivery as delivery
    _abs_book_check(request.expected_book_token)
    config = delivery.get_server_config(DATA_DIR)
    saved_base = config.get('base_url')
    if not saved_base:
        raise HTTPException(status_code=400, detail='Configure the server first (Save server).')
    try:
        requested_base = delivery._validate_base_url(request.base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if requested_base != saved_base:
        raise HTTPException(status_code=409, detail='The server URL changed. Save the new server first, then preview again.')
    try:
        token = delivery.get_api_key(saved_base)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    try:
        preview = delivery.save_preview(DATA_DIR, process_state, request.expected_book_token,
                                        request.export_file, request.library_id,
                                        request.folder_id, request.title,
                                        request.author or '', request.series or '',
                                        base_url=requested_base, token=token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    public = dict(preview)
    public.pop('created_at', None)
    return public


@router.post('/api/abs/send')
async def send_abs_export(request: AbsSendRequest):
    if not request.right_to_share:
        raise HTTPException(status_code=400, detail='Confirm you have the right to share this export before sending.')
    with translate_book_storage_errors():
        return await asyncio.to_thread(_send_abs_export_sync, request)


def _send_abs_export_sync(request):
    import audiobookshelf_delivery as delivery
    _abs_book_check(request.expected_book_token)
    config = delivery.get_server_config(DATA_DIR)
    base_url = config.get('base_url')
    if not base_url:
        raise HTTPException(status_code=400, detail='Configure the server first.')
    try:
        requested_base = delivery._validate_base_url(request.base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if requested_base != base_url:
        raise HTTPException(status_code=409, detail='The server URL changed after the preview. Preview again.')
    try:
        token = delivery.get_api_key(base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    confirm = {'book_token': request.expected_book_token, 'export_file': request.export_file,
               'library_id': request.library_id, 'folder_id': request.folder_id,
               'title': request.title, 'author': request.author or '', 'series': request.series or '',
               'base_url': requested_base}
    try:
        entry = delivery.send_preview(DATA_DIR, process_state, base_url, token,
                                      request.preview_id, confirm,
                                      acknowledge_unknown=request.acknowledge_unknown)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return entry


@router.get('/api/abs/deliveries')
async def list_abs_deliveries(expected_book_token: Annotated[str, Query(pattern=r'^[0-9a-f]{64}$')]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_list_abs_deliveries_sync, expected_book_token)


def _list_abs_deliveries_sync(token):
    import audiobookshelf_delivery as delivery
    _abs_book_check(token)
    entries = [entry for entry in delivery.get_ledger(DATA_DIR)
               if entry.get('book_token') == token]
    return {'book_token': token, 'deliveries': entries}


@router.post('/api/abs/reconcile')
async def reconcile_abs_delivery(request: AbsReconcileRequest):
    return await asyncio.to_thread(_reconcile_abs_delivery_sync, request)


def _reconcile_abs_delivery_sync(request):
    import audiobookshelf_delivery as delivery
    # Reconcile against the ledger-bound server only; never fall back to the
    # saved config server or reuse a key from a different saved server.
    entry = next((item for item in delivery.get_ledger(DATA_DIR)
                  if item.get('id') == request.delivery_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail='No such delivery record.')
    entry_server = entry.get('server') or entry.get('base_url')
    if not entry_server:
        raise HTTPException(status_code=409, detail='The delivery record names no server; re-export and send again.')
    server = entry_server
    try:
        token = delivery.get_api_key(server)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    try:
        updated = delivery.reconcile_delivery(DATA_DIR, request.delivery_id, server, token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return updated


@router.post('/api/abs/discard')
async def discard_abs_delivery(request: AbsDiscardRequest):
    return await asyncio.to_thread(_discard_abs_delivery_sync, request)


def _discard_abs_delivery_sync(request):
    import audiobookshelf_delivery as delivery
    try:
        return delivery.discard_unknown_delivery(DATA_DIR, request.delivery_id,
                                                 request.confirm)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error


@router.get('/api/abs/progress')
async def get_abs_progress(preview_id: Annotated[str, Query(max_length=64)]):
    import audiobookshelf_delivery as delivery
    state = delivery.get_upload_progress(preview_id)
    return {'preview_id': preview_id, 'progress': state}


@router.post('/api/abs/cancel')
async def cancel_abs_send(request: AbsCancelRequest):
    import audiobookshelf_delivery as delivery
    cancelling = delivery.cancel_preview_upload(request.preview_id)
    return {'preview_id': request.preview_id, 'cancelling': cancelling}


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
                    reason = get_path_free_text(msg)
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

# Project returns the formatted TTSFailure message. Recover the category
# from its fixed action without copying the classifier's wording here.
_RENDER_ACTIONS = {
    action: category
    for category, action in map(get_tts_failure_classification, (
        UnsupportedVoiceBackendError(), MemoryError(), GeneratedAudioError(),
        FileNotFoundError(), TimeoutError()))
    if action
}
# Actions tts.py passes to apply_tts_failure explicitly. A test parses tts.py
# and fails when a literal action is missing here.
_RENDER_ACTIONS.update({
    "Assign a voice to this speaker before retrying.": "missing_configuration",
    "Give this voice a reference clip and its transcript before retrying.": "missing_configuration",
    "Assign a trained adapter before retrying.": "missing_configuration",
    "Set both clone reference audio and its transcript before retrying.": "missing_configuration",
    "Re-run Install on this Apple Silicon Mac to create mlx_env, or switch TTS mode to Local.":
        "missing_asset",
    "Restore the clone reference audio before retrying.": "missing_asset",
    "Check the TTS server logs before retrying.": "invalid_audio",
})
# Whole messages that hold no book text or speaker name, logged as written.
_FIXED_RENDER_REASONS = frozenset({
    AUDIO_GENERATION_CANCELLED, GENERATION_INPUTS_CHANGED,
    "TTS engine not initialized", "Invalid chunk index", "Generation returned False",
    "Batch returned no waveform for this chunk", "Row voice generation failed",
    "Design voice generation failed", "Internal synthesis window generation failed",
    "TTS returned no audio. Check the TTS logs and voice settings before retrying.",
    # Bare literal details, as batch paths report failure.detail alone.
    "TTS returned no audio.", "LoRA voice has no adapter_path.",
    "External TTS returned no audio file.", "External TTS returned an empty audio file.",
})


def _get_render_error(message):
    """-> a render failure for the status: its fixed advice as written, the rest without folders."""
    message = str(message)
    if message in _RENDER_ACTIONS:
        return message
    for action in _RENDER_ACTIONS:
        if message.endswith(" " + action):
            return f"{get_path_free_text(message[:-len(action) - 1])} {action}"
    return get_path_free_text(message)


@functools.lru_cache(maxsize=2 ** 15)  # more than the lines of a long book
def _get_line_error(error, speaker):
    """-> the saved failure text of a line, without folders. Each poll asks again for every failed line."""
    if "/" not in speaker and "\\" not in speaker:
        return _get_render_error(error)
    mask = "\ue000"  # "Guard/Soldier" is a name, not a path, unless it stands inside one.
    masked = re.sub(rf"(?<![\w/\\]){re.escape(speaker)}(?![\w/\\])", mask, error)
    return _get_render_error(masked).replace(mask, speaker)


def _get_path_free_row(row):
    """-> a line for the browser (#3885). The saved line keeps the whole text of its failure."""
    if "_prior_done" in row:
        row = row.copy()
        del row["_prior_done"]
    if not row.get("error") or not isinstance(row["error"], str):
        return row
    return {**row, "error": _get_line_error(row["error"], str(row.get("speaker") or ""))}


def _get_render_log_reason(message):
    if message in _FIXED_RENDER_REASONS:
        return message
    fingerprint = get_log_safe_value(message, allow_label=False)
    if isinstance(message, str):
        for action, category in _RENDER_ACTIONS.items():
            if message.endswith(" " + action):
                return f"{category} {fingerprint}"
    return fingerprint


def _set_audio_task_state(*, logs_append=None, **fields):
    """Publish audio worker state only while its exact claim is current.

    Direct/legacy callers with no bound owner (``None``) keep the historical
    write; a stale worker (``False``) is silently dropped so it cannot erase a
    successor's terminal status, cancel flag or logs (R4/R6).
    """
    result = update_claimed_task_state("audio", logs_append=logs_append, **fields)
    if result is None:
        state = process_state["audio"]
        state.update(fields)
        if logs_append is not None:
            state.setdefault("logs", []).append(logs_append)
    return result is not False


def get_export_task_result(success, message):
    """Adapt the project's success flag and exact cancellation sentinel, not logs."""
    return {"status": "done" if success else ("cancelled" if message == "Export cancelled" else "failed"),
            "message": str(message) if success else get_path_free_text(message)}


def get_export_task_error(error):
    if isinstance(error, (ExportCancelled, AudioGenerationCancelled)):
        return {'status': 'cancelled', 'message': 'Export cancelled'}
    return {'status': 'failed', 'message': get_task_failure_text(error)}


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
                process_state["audacity_export"]["logs"].append(f"Export failed: {get_path_free_text(msg)}")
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


from m4b_metadata import PublicationCoverSelection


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
                process_state["m4b_export"]["logs"].append(f"Export failed: {get_path_free_text(msg)}")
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

def _cancel_cpu_export(task_name, missing_message, *, expected_claim_id=None,
                       expected_book_token=None):
    """Cancel a CPU export. When an expected owner is supplied (read-along
    start responses), the cancel only applies to that exact owner/book."""
    with _gpu_lock:
        state = process_state[task_name]
        if not state["running"]:
            raise HTTPException(status_code=400, detail=missing_message)
        if expected_claim_id is not None or expected_book_token is not None:
            if (expected_claim_id is None or expected_book_token is None
                    or state.get("task_claim_id") != expected_claim_id
                    or state.get("readalong_book_token") != expected_book_token):
                raise HTTPException(
                    status_code=409,
                    detail="That build is no longer the active one; no cancel was sent.")
        state["cancel"] = True
    return {"status": "cancelling"}


@router.post("/api/merge_m4b/cancel")
async def cancel_m4b_export():
    return await asyncio.to_thread(_cancel_cpu_export, 'm4b_export', 'No M4B export is running.')


class ChapterExportRequest(BaseModel):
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
            log(f"Export complete: {msg}" if success else f"Export failed: {msg}")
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


def _get_chapter_export_listing_locked():
    manifest = safe_load_json(os.path.join(_chapter_export_dir(), "manifest.json"), {}) or {}
    rows = []
    for row in get_chapter_export_rows(manifest):
        try:
            path, _ = _exported_chapter_path(row["file"])
        except HTTPException:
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
                                  get_qwen_runtime_digest,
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
        state = process_state["readalong_sidecar"]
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
            state = process_state["readalong_sidecar"]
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
                outcome = "complete" if success else "failed"
                state["logs"].append(f"Read-along sidecar {outcome}: {get_path_free_text(msg)}")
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
                              get_qwen_runtime_digest,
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
        runtime = capability.get("runtime_identity") if isinstance(capability, dict) else None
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
            state = process_state["readaloud_epub"]
            # Initialize BEFORE scheduling (see _start_readalong_sidecar).
            state.pop("status", None)  # Clear the previous Windows cleanup failure.
            state["result"] = None
            state["logs"] = ["Starting EPUB read-aloud export..."]
            state["readalong_generation"] = int(state.get("readalong_generation") or 0) + 1
            state["readalong_book_token"] = book_token
            state["readalong_snapshot"] = admitted_snapshot
            generation = state["readalong_generation"]

            def task():
                state = process_state["readaloud_epub"]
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
                    state["result"] = get_export_task_result(success, msg)
                    if success:
                        state["logs"].append(f"EPUB read-aloud complete: {msg}")
                    elif msg == "Export cancelled":
                        state["logs"].append("EPUB read-aloud cancelled: Export cancelled")
                    else:
                        state["logs"].append(f"EPUB read-aloud failed: {get_path_free_text(msg)}")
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


@router.get("/api/audiobook_m4b")
async def get_audiobook_m4b():
    expected = get_export_reader_identity(DATA_DIR)
    _require_export_download(M4B_PATH, "M4B audiobook not found. Export it first.")
    require_scope_export_current(DATA_DIR, M4B_PATH)
    stream = await asyncio.to_thread(open_current_export_reader, DATA_DIR,
                                      M4B_PATH, expected=expected)
    return ExportFileResponse(M4B_PATH, filename="audiobook.m4b",
                              media_type="audio/mp4", stream=stream)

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
        os.replace(normalized, cover_path)
    finally:
        for path in (cover_tmp, normalized):
            if os.path.exists(path):
                os.remove(path)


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
        if os.path.exists(cover_tmp):
            os.remove(cover_tmp)
    return {"status": "uploaded", "path": "m4b_cover.jpg"}

@router.delete("/api/m4b_cover")
async def delete_m4b_cover():
    """Remove the uploaded cover image."""
    cover_path = os.path.join(DATA_DIR, "m4b_cover.jpg")
    if os.path.exists(cover_path):
        os.remove(cover_path)
    return {"status": "removed"}

@router.post("/api/generate_batch")
async def generate_batch_endpoint(request: BatchGenerateRequest, background_tasks: BackgroundTasks):
    """Generate multiple chunks in parallel using configured worker count."""
    check_global_gpu_lock("audio")
    with ensure_audio_generation_claim() as claim_id:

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
            _set_audio_task_state(running=True, start_time=time.time(),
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
            _set_audio_task_state(running=True, start_time=time.time(),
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
async def cancel_audio():
    return await asyncio.to_thread(_apply_audio_cancel)


def _apply_audio_cancel():
    """Cancel ongoing audio generation and reset in-progress chunks."""
    def request_owned_cancel():
        if is_task_running("audio", process_state):
            set_running_task_flag(process_state["audio"], "cancel")
            process_state["audio"]["logs"].append("[CANCEL] Cancellation requested")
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
            with ensure_book_state(os.path.dirname(SCRIPT_PATH), timeout=0.25):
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

## ── Saved Scripts ──────────────────────────────────────────────

@router.get("/api/reports")
async def list_reports():
    return await asyncio.to_thread(_get_reports)


def _get_report_path(filename: str):
    """Resolve one regular Markdown report within the configured report root."""
    if (os.path.basename(filename) != filename or "\\" in filename
            or not filename.endswith(".md")):
        raise HTTPException(status_code=400, detail="Invalid report filename.")
    filepath = os.path.realpath(os.path.join(REPORTS_DIR, filename))
    if not is_path_inside(filepath, REPORTS_DIR):
        raise HTTPException(status_code=400, detail="Invalid report path.")
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Report not found.")
    return filepath


def _get_reports():
    """List all generated review reports in the reports/ directory, newest first."""
    if not os.path.isdir(REPORTS_DIR):
        return []
    reports = []
    for f in os.listdir(REPORTS_DIR):
        if not f.endswith(".md"):
            continue
        try:
            filepath = _get_report_path(f)
            entry = {
                "filename": f,
                "type": ("batch" if f.startswith("batch_review_")
                         else "pauses" if f.startswith("comma_pauses_") else "review"),
                "mtime": os.path.getmtime(filepath),
                "size": os.path.getsize(filepath),
            }
        except (OSError, HTTPException):
            # File vanished between listdir and stat (concurrent delete) - skip it.
            continue
        entry["can_explain"] = False
        try:
            entry["can_explain"] = not get_review_report_info(filepath)["incomplete"]
        except (OSError, ValueError):
            # Legacy, edited and incomplete records remain readable in the list.
            pass
        reports.append(entry)
    reports.sort(key=lambda r: r["mtime"], reverse=True)
    return reports


@router.get("/api/reports/{filename}")
async def get_report(filename: str):
    return await asyncio.to_thread(_get_report_response, filename)


@router.post("/api/reports/{filename}/explain")
async def explain_report(filename: str, background_tasks: BackgroundTasks):
    filepath = _get_report_path(filename)
    try:
        info = await asyncio.to_thread(get_review_report_info, filepath)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if info["incomplete"]:
        raise HTTPException(status_code=409, detail="Incomplete reviews retain their deterministic summary")

    def run():
        from manual_llm_context import ManualRequestCancelled, apply_manual_cancellation
        state = process_state["report_explanation"]
        state.update(status="running", filename=filename, error=None, logs=[])
        try:
            if state.get("cancel"):
                state["status"] = "cancelled"
                return
            with apply_manual_cancellation(lambda: state.get("cancel")):
                candidate = _llm_summarize_report(info["content"])
            if state.get("cancel"):
                state["status"] = "cancelled"
                return
            if not candidate or not _is_evidence_bound_summary(candidate):
                raise ValueError("Explanation unavailable or unsupported; the original report was retained")
            apply_review_report_explanation(filepath, info["sha256"], candidate)
            state["status"] = "done"
            state["logs"].append("Report explanation saved")
        except ManualRequestCancelled:
            state["status"] = "cancelled"
        except Exception as exc:
            state["status"] = "failed"
            state["error"] = get_task_failure_text(exc)
            state["logs"].append(f"Report explanation failed: {type(exc).__name__}")

    run_id = schedule_claimed_background_task(background_tasks, "report_explanation", run)
    process_state["report_explanation"].update(run_id=run_id, filename=filename,
                                              status="pending", error=None, logs=[])
    return {"status":"started", "filename":filename, "run_id":run_id}


class ReportExplanationCancelRequest(BaseModel):
    run_id: str


@router.post("/api/reports/explanation/cancel")
async def cancel_report_explanation(request: ReportExplanationCancelRequest):
    state = process_state["report_explanation"]
    if not state["running"] or state.get("run_id") != request.run_id:
        raise HTTPException(status_code=409, detail="This explanation run is no longer active")
    set_running_task_flag(state, "cancel")
    return {"status":"cancel_requested"}


def _get_report_response(filename: str):
    """Return the raw Markdown contents of a generated report."""
    filepath = _get_report_path(filename)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    return PlainTextResponse(content, media_type="text/markdown")


def _summarize_review_checkpoint(path: str) -> Optional[dict]:
    """Summarize a *.review_checkpoint.json for the UI: how far it got and where
    a resumed review would pick up. Returns None if the file isn't a usable
    checkpoint."""
    try:
        data = load_generation_checkpoint_document(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "completed_batches" not in data:
        return None
    completed = data.get("completed_batches")
    total = data.get("total_batches", 0)
    failed = data.get("failed_batches")
    batch_lengths = data.get("batch_lengths")
    stats = data.get("total_stats")
    corrected = data.get("all_corrected")
    # Legacy optional null fields still mean no progress; other shapes cannot
    # safely support arithmetic, sorting, or the UI's entry counts.
    completed = 0 if completed is None else completed
    total = 0 if total is None else total
    failed = [] if failed is None else failed
    batch_lengths = [] if batch_lengths is None else batch_lengths
    stats = {} if stats is None else stats
    corrected = [] if corrected is None else corrected
    if (not isinstance(completed, int) or not isinstance(total, int)
            or not isinstance(failed, list)
            or any(not isinstance(batch, int) for batch in failed)
            or not isinstance(batch_lengths, list)
            or not isinstance(stats, dict) or not isinstance(corrected, list)):
        return None
    failed = sorted(failed)
    # Mirror load_checkpoint's rewind: a failed batch (with full batch_lengths
    # coverage) rewinds the resume point back to the first failed batch.
    resume_from_batch = completed + 1
    if failed and len(batch_lengths) == completed:
        resume_from_batch = failed[0]
    try:
        mtime = os.path.getmtime(path)
        for directory in get_generation_checkpoint_artifacts(path)[1:]:
            mtime = max(mtime, os.path.getmtime(directory))
    except FileNotFoundError:
        return None
    return {
        "completed_batches": completed,
        "total_batches": total,
        "resume_from_batch": resume_from_batch,
        "entries_done": len(corrected),
        "batch_size": data.get("batch_size"),
        "context_window": data.get("context_window"),
        "failed_batches": failed,
        "batches_skipped_vram": stats.get("batches_skipped_vram", 0),
        "text_changed": stats.get("text_changed", 0),
        "speaker_changed": stats.get("speaker_changed", 0),
        "mtime": mtime,
    }


@router.get("/api/review/checkpoints")
async def list_review_checkpoints():
    """List saved review checkpoints (what's done + where a re-run resumes), plus
    the live pass/order if a batch review is currently running."""
    try:
        out, book_token = await asyncio.to_thread(_get_review_checkpoint_snapshot)
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        raise

    # Live pass/order while a bidirectional batch is mid-flight.
    bstate = process_state.get("batch_review", {})
    live = None
    if bstate.get("running"):
        live = {
            "bidirectional": bstate.get("bidirectional", False),
            "current_pass": bstate.get("current_pass"),  # "fwd" / "bwd" / None
            "current_task_idx": bstate.get("current_task_idx"),
            "tasks": [
                {"name": t.get("name"), "status": t.get("status")}
                for t in bstate.get("tasks", []) if isinstance(t, dict)
            ],
        }
    return {"checkpoints": out, "live": live, "book_token": book_token}


def _get_review_checkpoint_snapshot():
    from book_state_transaction import get_book_operation_token
    with ensure_book_state(DATA_DIR):
        return _get_review_checkpoint_rows(), get_book_operation_token(DATA_DIR)


def _get_review_checkpoint_rows():
    out = []
    suffix = get_review_progress_paths('')[0]

    active_cp = get_review_progress_paths(SCRIPT_PATH)[0]
    if os.path.exists(active_cp):
        s = _summarize_review_checkpoint(active_cp)
        if s:
            out.append({"book": "(active script)", **s})

    if os.path.isdir(SCRIPTS_DIR):
        for f in sorted(os.listdir(SCRIPTS_DIR)):
            if not f.endswith(suffix):
                continue
            book = f[:-len(suffix)]
            if book.endswith(".json"):
                book = book[:-5]  # "{name}.json.review_checkpoint.json" -> "{name}"
            s = _summarize_review_checkpoint(os.path.join(SCRIPTS_DIR, f))
            if s:
                out.append({"book": book, **s})

    out.sort(key=lambda c: c.get("mtime") or 0, reverse=True)

    return out
