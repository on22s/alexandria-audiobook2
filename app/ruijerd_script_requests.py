"""Shared request models, constants, and leaf helpers for the script router (#4261)."""

import contextlib
import copy
import errno
import json
import math
import os
import re
from json_depth import SCRIPT_MAX_JSON_DEPTH, is_json_depth_exceeded, loads_bounded
from book_state_transaction import ensure_book_state, get_book_operation_token
from diagnostics import get_task_failure_text
from typing import List, Literal, Optional, get_args
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from bracket_roles import BRACKET_ROLES, BRACKET_SHAPES
from merge_integrity import get_source_integrity
from json_metadata import safe_load_json
from project_scope_files import MAX_SCRIPT_BYTES
from core import AppError, DATA_DIR, SCRIPT_PATH, _combine_pass_stats, _task_log_path
from voice_storage import raise_book_record_fault

MAX_SCRIPT_BATCH_ITEMS = 1000


MAX_MANUAL_REPLY_CHARACTERS = 2 * 1024 * 1024


MAX_UPLOAD_STORAGE_BYTES = 8 * 1024**3


# Held-file publication failure (issue #1784): the native rename did not commit
# and nothing was published. Wording stays honest about the cause: the file
# "appears" to be held and "may" be held by scanning or sync software.
_HELD_UPLOAD_DETAIL = (
    'The upload could not be completed because the file appears to be held by '
    'another program; nothing was published. The file may be held by antivirus '
    'scanning, backup or sync software. Try again shortly, and check that '
    'software if it keeps failing.')


class ReviewRequest(BaseModel):
    dedupe_speakers: bool = True
    force_review: bool = False
    start_over: bool = False
    book_token: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{64}$')


class ContextualReviewRequest(ReviewRequest):
    window_size: int = 4
    context_mode: Literal['entries', 'chars'] = 'entries'
    dedupe_speakers: bool = True
    force_review: bool = False


class BatchReviewRequest(ReviewRequest):
    script_names: List[str] = Field(max_length=MAX_SCRIPT_BATCH_ITEMS)  # library names without .json
    context_window: int = 0            # >0 enables contextual review
    dedupe_speakers: bool = True       # merge same-character aliases, consistent across the batch
    force_review: bool = False
    find_nicknames: bool = True        # run nickname discovery per book first, into the shared series alias file
    bidirectional: bool = False        # after the forward pass, re-scan in reverse so early books get
                                       # discovery seeded with full-series hindsight (requires find_nicknames)


def get_batch_review_task_snapshot(task, bidirectional):
    """Derive display fields from pass results without changing live task state."""
    snapshot = copy.deepcopy(task)
    passes = ("fwd", "bwd") if bidirectional else ("fwd",)
    if not any(f"{field}_{key}" in snapshot
               for key in ("fwd", "bwd") for field in ("stats", "diffs", "failures")):
        return snapshot  # Retain generic-only historical status records.
    for field in ("stats", "diffs", "failures"):
        snapshot.pop(field, None)
    if any(snapshot.get(f"stats_{key}") for key in passes):
        snapshot["stats"] = _combine_pass_stats(
            *(snapshot.get(f"stats_{key}") for key in passes))
    diffs = [snapshot[f"diffs_{key}"] for key in passes if snapshot.get(f"diffs_{key}")]
    if diffs:
        snapshot["diffs"] = {
            field: [item for diff in diffs for item in diff.get(field, [])]
            for field in ("text_rewrites", "speaker_changes")}
    for key in passes:
        failures = snapshot.get(f"failures_{key}")
        if failures and failures.get("sections"):
            snapshot["failures"] = failures
    return snapshot


# A book's choice for whole-bracket paragraphs (#2808): one field per
# bracket_roles.BRACKET_SHAPES shape, each one of BRACKET_ROLES, so the model
# cannot drift from the module that applies it (Rule 15).
_BracketRole = Literal["narration", "speech", "system"]


class BracketRolesChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    square: _BracketRole = "narration"
    angle: _BracketRole = "narration"
    double_angle: _BracketRole = "narration"
    lenticular: _BracketRole = "narration"


if (tuple(BracketRolesChoice.model_fields) != tuple(BRACKET_SHAPES)
        or get_args(_BracketRole) != BRACKET_ROLES):
    raise RuntimeError("BracketRolesChoice drifted from bracket_roles.BRACKET_SHAPES / BRACKET_ROLES")


def _get_review_startup_path(task_name):
    return os.path.join(os.path.dirname(_task_log_path(task_name)), task_name + '-startup.log')


def _require_published_selection():
    from script_selection_binding import require_published_selection
    try:
        require_published_selection(DATA_DIR)
    except (OSError, ValueError, RecursionError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


class CastListBuildRequest(BaseModel):
    strip_front_matter: bool = True
    incremental: Optional[StrictBool] = None
    source_chars: Optional[int] = Field(default=None, ge=1, le=1200000, strict=True)
    max_tokens: Optional[int] = Field(default=None, gt=0, strict=True)


_MAX_ANNOTATED_SCRIPT_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH


_JSON_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_json_constant(token):
    raise ValueError(f"Invalid JSON constant: {token}")


def _parse_finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def _exceeds_json_depth(value, max_depth=_MAX_ANNOTATED_SCRIPT_JSON_DEPTH, *, reject_surrogates=False):
    """Iteratively reject deeply nested JSON (and optionally lone surrogates) (#4080, #4081)."""
    if is_json_depth_exceeded(value, max_depth):
        return True
    if not reject_surrogates:
        return False
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str) and _JSON_SURROGATE_RE.search(item):
            return True
    return False


def _raise_unreadable_annotated_script(exc=None):
    raise AppError(
        409,
        "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
        key="error.book.chunk_snapshot_unreadable",
    ) from exc


def _is_valid_annotated_script_entries(entries):
    return isinstance(entries, list) and all(
        isinstance(row, dict) and isinstance(row.get("text", ""), str) for row in entries
    )


def ensure_queued_books_cancelled(state):
    """Mark still-pending batch rows cancelled so rows, counts, and history stay in sync (#4698)."""
    for task in state.get("tasks", ()):
        if task.get("status") == "pending":
            task["status"] = "cancelled"


@contextlib.contextmanager
def ensure_queued_books_end_with_batch(state):
    """Align still-queued batch rows with terminal error or cancellation (#4673, #4698)."""
    try:
        yield
    except Exception as error:
        reason = get_task_failure_text(error)
        for task in state.get("tasks", ()):
            if task.get("status") == "pending":
                task.update(status="failed", failure_message=reason)
        raise
    else:
        if state.get("cancel"):
            ensure_queued_books_cancelled(state)


def _read_annotated_script_bytes():
    """Read raw annotated_script.json bytes within size limits, or return None if missing (#4081, #4805)."""
    try:
        with open(SCRIPT_PATH, "rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_SCRIPT_BYTES:
                _raise_unreadable_annotated_script()
            script_bytes = stream.read(size + 1)
        if len(script_bytes) != size:
            _raise_unreadable_annotated_script()
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise
        _raise_unreadable_annotated_script(exc)
    return script_bytes


def _read_annotated_script_document():
    """Read and explicitly UTF-8 decode annotated_script.json, or return (None, None) if missing (#4081)."""
    script_bytes = _read_annotated_script_bytes()
    if script_bytes is None:
        return None, None
    return script_bytes, decode_annotated_script_document(script_bytes)


def _read_optional_snapshot_bytes(path, *, limit=MAX_SCRIPT_BYTES):
    """Capture optional companion bytes and stat identity for TOCTOU detection (#4805).

    Distinguishes missing files from unreadable or mid-write files and records
    stat identity so an identical-byte atomic replacement (for example, a
    voice-only save replacing the active binding and saved companions) never
    slips past Lock 2 after tripping capture_scope_file.
    """
    try:
        with open(path, "rb") as stream:
            info = os.fstat(stream.fileno())
            size = info.st_size
            identity = (
                info.st_dev,
                info.st_ino,
                info.st_mtime_ns,
                info.st_ctime_ns,
                info.st_nlink,
            )
            if size > limit:
                return ("oversize", identity, size)
            data = stream.read(size + 1)
        if len(data) != size:
            return ("changing", object())
        return ("bytes", identity, data)
    except FileNotFoundError:
        return ("missing",)
    except OSError as exc:
        return ("error", exc.errno)


def _get_book_comparison_token(state):
    """Return the active book operation token when state carries a valid identity, else None."""
    if not isinstance(state, dict):
        return None
    try:
        return get_book_operation_token(DATA_DIR, state=state)
    except ValueError:
        return None


def decode_annotated_script_document(script_bytes):
    """Apply the same limits to the active script and a locked delivery snapshot."""
    try:
        entries = loads_bounded(
            script_bytes, encoding="utf-8", max_depth=SCRIPT_MAX_JSON_DEPTH,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        _raise_unreadable_annotated_script(exc)
    if _exceeds_json_depth(entries, reject_surrogates=True):
        _raise_unreadable_annotated_script()
    return entries


_COMPARISON_MAX_ATTEMPTS = 2


def _read_annotated_script_comparison(*, expected_source_sha256=None):
    from script_selection_binding import BINDING_NAME, MAX_BINDING_BYTES
    state_path = os.path.join(DATA_DIR, "state.json")
    binding_path = os.path.join(DATA_DIR, BINDING_NAME)
    for _ in range(_COMPARISON_MAX_ATTEMPTS):
        with ensure_book_state(DATA_DIR):
            _require_published_selection()
            script_bytes = _read_annotated_script_bytes()
            if script_bytes is None:
                return {'status': 'not_built'}
            state_snapshot = _read_optional_snapshot_bytes(state_path)
            binding_snapshot = _read_optional_snapshot_bytes(binding_path, limit=MAX_BINDING_BYTES)
            try:
                state = safe_load_json(state_path, {})
            except RecursionError:
                state = {}
            book_token = _get_book_comparison_token(state)
        entries = decode_annotated_script_document(script_bytes)
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="Script is not a list of entries")
        if not _is_valid_annotated_script_entries(entries):
            _raise_unreadable_annotated_script()
        binding = {} if expected_source_sha256 is None else {'expected_source_sha256': expected_source_sha256}
        try:
            result = get_source_integrity(state, script_bytes, entries, comparison="annotated script",
                                          data_dir=DATA_DIR, **binding)
        except (ValueError, RecursionError) as exc:
            raise_book_record_fault(exc)
            _raise_unreadable_annotated_script(exc)
        with ensure_book_state(DATA_DIR):
            if (_read_annotated_script_bytes() == script_bytes
                    and _read_optional_snapshot_bytes(state_path) == state_snapshot
                    and _read_optional_snapshot_bytes(binding_path, limit=MAX_BINDING_BYTES) == binding_snapshot
                    and (book_token is None or _get_book_comparison_token(state) == book_token)):
                return result
    raise TimeoutError("Active book or script changed during comparison")
