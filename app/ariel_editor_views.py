"""Editor chunk views, delivery cast resolution, integrity checks, and audio admission helpers."""
import hashlib
import pronunciation
import logging
import json
import os
import soundfile
from merge_integrity import get_source_integrity
from pathlib import Path
from book_state_transaction import ensure_book_state, get_book_operation_identity
from voice_storage import raise_book_fault
from bisect import bisect_right
from contextlib import contextmanager
from typing import Annotated, List, NamedTuple, Optional
from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictInt
from core import (
    AppError,
    CONFIG_PATH,
    DATA_DIR,
    SCRIPT_PATH,
    reserve_background_task,
    release_gpu_task_claim,
    project_manager,
)
from editor_poll_snapshot import EditorPollSnapshots, get_snapshot_digest
from editor_html_sources import get_active_html_choices, get_bound_html_rows, get_editor_html_choices
from speech_verification_receipt import get_speech_verification_chunk_view
from take_retention import admit_take_history_edit
from json_metadata import safe_load_json
from utils import file_lock
from project import (
    NARRATOR_GENERATION_FIELDS,
    get_index_selection,
    get_chunk_generation_requests,
    get_speaker,
)
from tts import (
    get_configured_narrator_spelling,
    get_voice_config_key,
    is_narrator_name,
    iter_dispatch_voice_names,
    voice_category,
    get_chunk_render_voice_selection,
)
from timeline_anchors import (
    TIMELINE_KEYS,
    build_uid_index,
    get_style_timeline_index,
    resolve_timeline_anchors,
)
from voice_collisions import require_one_voice_per_person
from delivery_clips import (
    DELIVERY_VIEW_FIELDS,
    _get_timed_config,
    get_delivery_clip_problems,
    get_delivery_clip_refused_lines,
    get_delivery_clip_views,
    get_orphaned_delivery_assignments,
)
from ariel_render_errors import _get_path_free_row


logger = logging.getLogger("AlexandriaUI")


BatchToken = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class BatchGenerateRequest(BaseModel):
    indices: List[StrictInt] = Field(min_length=1)
    batch_token: BatchToken | None = None
    expected_book_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_uids: Optional[List[Annotated[str, Field(min_length=1, max_length=128)]]] = None
    expected_repair_revision: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")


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
    cast = _editor_delivery_cast[1]
    if digest != _editor_delivery_cast[0] or cast is None:
        cast = _EditorDeliveryCast(voices)
        _editor_delivery_cast = (digest, cast)
    return _CapturedEditorView(views, cast, _editor_poll_snapshots)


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


def get_editor_book_identity(root):
    """Caller holds the book transaction lock across reading and using identity."""
    return get_book_operation_identity(root)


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
