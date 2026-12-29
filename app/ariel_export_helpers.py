"""Shared export admission, ZIP streaming, and CPU export cancellation helpers for the Editor."""
import os
import shutil
import tempfile
import time
import zipfile
from book_state_transaction import ensure_book_state, reuse_book_state, get_book_operation_token
from voice_storage import raise_book_fault, raise_book_record_fault
from chunk_status_journal import get_chunk_state_file_version, get_chunk_status_journal_path
from typing import NamedTuple, Optional
from fastapi import HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, StrictBool
from audio_mastering import MasteringOptions
from export_quality import ExportQualityOptions
from export_quality_session import ExportQualityAttempt
from project_scope_exports import open_current_export_reader
from book_placeholder import is_book_placeholder, is_book_placeholder_stream
from export_download import SWITCH_IN_PROGRESS
from core import (
    AppError,
    mark_expected_probe_response,
    DATA_DIR,
    _gpu_lock,
    schedule_claimed_background_task,
    process_state,
    project_manager,
)
from editor_poll_snapshot import get_snapshot_digest
from tts import ExportCancelled, ensure_audio_export_active
from ariel_editor_views import _ensure_editor_selection, get_editor_book_identity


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


class MergeRequest(BaseModel):
    level_narrator: StrictBool = False
    export_quality: Optional[ExportQualityOptions] = None
    mastering: Optional[MasteringOptions] = None
    integrity_confirmation: Optional[str] = Field(None, min_length=64, max_length=64,
                                                  pattern="^[0-9a-f]{64}$")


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


def ensure_export_mastering_context(request, state):
    """Initialize measurements only after this worker owns its task slot."""
    state['mastering_reports'] = []
    options = {'level_narrator': True} if request is not None and request.level_narrator else {}
    if request is None or request.mastering is None:
        return options
    with ensure_book_state(DATA_DIR):
        token = get_snapshot_digest(get_editor_book_identity(DATA_DIR))
    def publish(report):
        state['mastering_reports'].append({**report, 'book_token': token})
    return {**options, 'mastering': request.mastering.model_dump(), 'mastering_callback': publish}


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
