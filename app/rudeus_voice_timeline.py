"""Style and version timeline validation, UID anchoring, and display helpers for voice routes (#4261)."""

import re
from collections import defaultdict, deque
from typing import NoReturn
from pydantic import ValidationError
from editor_poll_snapshot import get_snapshot_digest
from voice_config_store import ensure_voice_config_storable
from project import _new_chunk_uid
from core import AppError
from tts import get_style_timeline_index, get_voice_config_for_version
from replaced_voice_lines import get_voice_card_entry
from timeline_anchors import (
    TIMELINE_KEYS,
    TIMELINE_VIEW_FIELDS,
    canonical_point_payload,
    get_anchor_uid,
    get_timeline_index_spelling,
    normalize_anchor_uid,
    resolve_timeline_index,
)

from rudeus_voice_schemas import VoiceVersionPoint
from rudeus_voice_common import _get_lora_adapter_id, _require_versions_dict


def _get_version_timeline_revision(entry):
    points = entry.get("version_timeline", [])
    if _is_damaged_timeline(entry, "style_timeline"):
        points = [points, entry["style_timeline"]]  # Clear removes both
    return get_snapshot_digest(points)


def _require_version_timeline_capacity(points, stored, *, new=0):
    if len(points) > max(50, len(stored or [])) or new > 50:
        raise AppError(422, 'A voice timeline can contain up to 50 new change points.',
                       key='error.voice.timeline_point_limit')


def _request_anchor_uid(request):
    try:
        return normalize_anchor_uid(getattr(request, "from_uid", None))
    except ValueError as exc:
        _refuse_invalid_timeline_uid(exc)


def _refuse_invalid_timeline_uid(cause):
    raise AppError(400, 'The timeline line identity is invalid. Reload Editor and select the line again.',
                   key='error.voice.timeline_invalid_uid') from cause


def _refuse_timeline_write_conflict(cause=None) -> NoReturn:
    raise AppError(409, 'The change point could not be saved. Reload voices and Editor, then try again.',
                   key='error.voice.timeline_write_conflict') from cause


def _refuse_invalid_timeline_voice_document(cause=None):
    raise AppError(400, 'Saved voice data is invalid. Restore the voice configuration and reload voices.',
                   key='error.voice.timeline_invalid_voice_data') from cause


def _refuse_timeline_voice_read(cause):
    raise AppError(409, 'Active voices could not be read.',
                   key='error.voice.timeline_voice_read') from cause


def _refuse_guarded_timeline_anchor():
    raise AppError(400, 'A change point no longer matches its line. Reload Editor and select it again.',
                   key='error.voice.timeline_guarded_anchor')


def _refuse_new_null_timeline_point():
    raise AppError(400, 'New timeline points must be objects.',
                   key='error.voice.timeline_point_object')


def _get_stored_timeline(speaker, entry, key):
    """Admit an editable timeline without discarding malformed legacy history."""
    points = entry.get(key)
    if points is None:
        return []
    field = "character_style" if key == "style_timeline" else "version_id"
    try:
        if not isinstance(points, list):
            raise ValueError
        for point in points:
            if point is None:
                continue
            if (not isinstance(point, dict)
                    or (point.get(field) is not None and not isinstance(point[field], str))):
                raise ValueError
            get_style_timeline_index(point)
    except ValueError as exc:
        _refuse_damaged_timeline(speaker, exc)
    return points


def _refuse_damaged_timeline(speaker, cause):
    raise AppError(409, f'The saved voice changes of "{speaker}" are damaged. Undo any unsaved edits of this '
                        "character. Then open Voice changes on its card and press Clear, or restore "
                        "voice_config.json from a backup.",
                   key="error.voice.timeline_malformed", values={"character": speaker}) from cause


def _is_damaged_timeline(entry, key):
    """Whether a saved card holds a timeline that no edit can read."""
    try:
        _get_stored_timeline("", entry, key)
    except AppError:
        return True
    return False


def _require_editable_timelines(voices):
    """Refuse an edit that needs a damaged timeline, and name its character (#3949)."""
    for speaker, entry in voices.items():
        if isinstance(entry, dict):
            for key in TIMELINE_KEYS:
                _get_stored_timeline(speaker, entry, key)


def _validate_timeline_voice_document(data):
    try:
        ensure_voice_config_storable(data)
    except ValueError as exc:
        _refuse_invalid_timeline_voice_document(exc)


def _validate_editable_timeline_document(data):
    """Validate what every timeline edit reads. `_require_editable_timelines` checks the timelines."""
    _validate_timeline_voice_document(data)
    for name, entry in data.items():
        versions = _require_versions_dict(name, entry)
        if isinstance(entry, dict):
            _get_lora_adapter_id(entry, status_code=400)
            for version_id, version in versions.items():
                if isinstance(version, dict):
                    _get_lora_adapter_id(get_voice_config_for_version(entry, version_id), status_code=400)


def _validate_voice_changes(speaker, entry):
    """Refuse a card whose saved voice changes only Clear or a backup can repair."""
    _get_replayable_version_timeline(speaker, entry)
    _get_stored_timeline(speaker, entry, "style_timeline")


def _has_damaged_voice_changes(entry):
    if not isinstance(entry, dict):
        return False
    try:
        _validate_voice_changes("", entry)
    except AppError:
        return True
    return False


def _get_timeline_voice_entry(data, speaker):
    _, entry = get_voice_card_entry(data, speaker)
    if entry is not None and not isinstance(entry, dict):
        _refuse_invalid_timeline_voice_document()
    return entry


def _get_replayable_version_timeline(speaker, entry):
    stored = _get_stored_timeline(speaker, entry, "version_timeline")
    try:
        for point in stored:
            if point is not None:
                VoiceVersionPoint.model_validate(point)
                normalize_anchor_uid(point.get("from_uid"))
    except (ValidationError, ValueError) as exc:
        _refuse_invalid_timeline_voice_document(exc)
    return stored


def _refuse_unverified_timeline_chunks(cause):
    raise AppError(409, 'Active chunks could not be verified. Restore the book state or reload Editor.',
                   key='error.voice.timeline_chunks_unverified') from cause


def _get_timeline_chunks_revision(chunks):
    try:
        return get_snapshot_digest(chunks)
    except (ValueError, RecursionError) as exc:
        _refuse_unverified_timeline_chunks(exc)


def _get_authoritative_chunks_locked(manager):
    """Read the snapshot and any retained journal. Only an absent pair is legacy."""
    try:
        rows = manager._get_saved_chunk_rows_locked()
        for row in rows:
            uid = row.get("uid")
            if uid is not None and uid != "":
                normalize_anchor_uid(uid)
        return rows
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        _refuse_unverified_timeline_chunks(exc)


def _ensure_timeline_uid(row):
    uid = row.get("uid")
    if not isinstance(uid, str) or not uid:
        uid = row["uid"] = _new_chunk_uid()
    return uid


class _NoOpEcho(Exception):
    def __init__(self, points=None):
        self.points = points


def _get_matching_point(points, submitted, field):
    """Match a dedicated edit while preserving extension data in the stored point."""
    uid = submitted.get("from_uid")
    index = get_style_timeline_index(submitted)
    for point in reversed(points):
        if not isinstance(point, dict) or point.get("from_uid") != uid:
            continue
        try:
            same_index = get_style_timeline_index(point) == index
        except ValueError:
            continue
        value = point.get(field)
        if field == "character_style" and isinstance(value, str):
            value = value.strip()
        if same_index and value == submitted[field]:
            return point
    return None


def _get_storable_timeline_fields(point):
    return {key: value for key, value in point.items() if key not in TIMELINE_VIEW_FIELDS}


def _get_timeline_browser_value(value):
    """Project numbers whose JSON representation is lost in the browser."""
    if type(value) is int and abs(value) > 2**53 - 1:
        return str(value)
    if type(value) is float and value.is_integer():
        return str(int(value))
    if isinstance(value, list):
        return [_get_timeline_browser_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _get_timeline_browser_value(item) for key, item in value.items()}
    return value


def _with_display_index(points, uid_index, *, style_badges=False):
    """Expose display positions and references to records that need lossless replay."""
    if not isinstance(points, list):
        return points
    result = []
    revision = get_snapshot_digest(points) if style_badges else None
    for ordinal, point in enumerate(points):
        if not isinstance(point, dict):
            result.append(point)
            continue
        try:
            index = resolve_timeline_index(point, uid_index)
        except ValueError:
            index = point.get("from_index")
        raw = _get_storable_timeline_fields(point)
        view = _get_timeline_browser_value(raw)
        if view != raw:
            revision = revision or get_snapshot_digest(points)
            view["saved_point"] = f"{revision}:{ordinal}"
        view["display_index"] = _get_timeline_browser_value(index)
        if style_badges:
            view["delete_key"] = f"{revision}:{ordinal}"
        result.append(view)
    return result


class _SavedTimelinePoints:
    """Match each submitted point to at most one saved record in original order."""

    def __init__(self, points, kind):
        self.points = points if isinstance(points, list) else []
        self.available = dict(enumerate(self.points))
        self.kind = kind
        self.revision = None
        self.exact = defaultdict(deque)
        self.by_anchor = defaultdict(list)
        for ordinal, point in self.available.items():
            if point is None:
                self.exact[None].append(ordinal)
            elif isinstance(point, dict):
                uid = point.get("from_uid")
                if uid is None or isinstance(uid, str):
                    self.exact[canonical_point_payload(point, kind, exact=True)].append(ordinal)
                    self.by_anchor[(uid, get_style_timeline_index(point))].append(ordinal)

    def match(self, submissions):
        """Reserve exact records before compatibility matching or replacement."""
        matches = []
        for point, uid, _ in submissions:
            if point is not None and "saved_point" in point:
                matches.append(self.take_reference(point, uid))
                continue
            key = canonical_point_payload(point, self.kind, exact=True) if point is not None else None
            ordinals = self.exact.get(key)
            while ordinals and ordinals[0] not in self.available:
                ordinals.popleft()
            if point is None and not ordinals:
                _refuse_new_null_timeline_point()
            matches.append(self.available.pop(ordinals.popleft()) if ordinals else None)
        return [self.take_legacy_match(point, uid, minimal) if point is not None and match is None else match
                for (point, uid, minimal), match in zip(submissions, matches)]

    def get_unmatched_at_anchor(self, point, uid):
        return [ordinal for ordinal in self.by_anchor.get((uid, get_style_timeline_index(point)), ())
                if ordinal in self.available]

    def take_legacy_match(self, point, uid, minimal_version):
        spelling = get_timeline_index_spelling(point)
        payload = canonical_point_payload(point, self.kind)
        best = None
        for ordinal in self.get_unmatched_at_anchor(point, uid):
            saved = self.available[ordinal]
            exact_payload = canonical_point_payload(saved, self.kind) == payload
            if not exact_payload and (not minimal_version or saved.get("version_id") != point.get("version_id")):
                continue
            priority = (get_timeline_index_spelling(saved) != spelling, not exact_payload, ordinal)
            if best is None or priority < best:
                best = priority
        return self.available.pop(best[-1]) if best is not None else None

    def take_replacement(self, point, uid):
        """Retained records and other recorded indices never donate metadata."""
        candidates = self.get_unmatched_at_anchor(point, uid)
        spelling = get_timeline_index_spelling(point)
        exact = [i for i in candidates if get_timeline_index_spelling(self.available[i]) == spelling]
        candidates = exact or candidates
        return self.available.pop(candidates[0]) if len(candidates) == 1 else None

    def take_reference(self, point, uid):
        # A browser reference may recover the exact saved JSON, but cannot
        # authorize an edit, a different record, or a second use of a record.
        key = point["saved_point"]
        match = re.fullmatch(r"([0-9a-f]{64}):([0-9]{1,10})", key) if isinstance(key, str) else None
        if match is None:
            _refuse_timeline_write_conflict()
        ordinal = int(match[2])
        saved = self.available.get(ordinal)
        self.revision = self.revision or get_snapshot_digest(self.points)
        if self.revision != match[1] or not isinstance(saved, dict) or saved.get("from_uid") != uid:
            _refuse_timeline_write_conflict()
        projected = _get_timeline_browser_value(_get_storable_timeline_fields(saved))
        if (canonical_point_payload(projected, self.kind, exact=True)
                != canonical_point_payload(point, self.kind, exact=True)):
            _refuse_timeline_write_conflict()
        return self.available.pop(ordinal)


def _normalize_submitted_timeline(points, kind, stored, chunks, uid_index, ambiguous):
    """Preserve legacy records and authorize every new anchor against saved rows."""
    if points is None:
        return None
    if kind == "version_timeline":
        _require_version_timeline_capacity(points, stored)
    saved = _SavedTimelinePoints(stored, kind)
    submissions = []
    for item in points:
        try:
            uid = normalize_anchor_uid(item.get("from_uid")) if item is not None else None
        except ValueError as exc:
            _refuse_invalid_timeline_uid(exc)
        submissions.append((item, uid, False))
    matches = saved.match(submissions)
    if kind == "version_timeline":
        _require_version_timeline_capacity(points, stored, new=sum(
            point is not None and match is None for point, match in zip(points, matches)))
    result = []
    for (item, uid, _), match in zip(submissions, matches):
        if item is None or match is not None:
            result.append(match)
            continue
        row_index = get_style_timeline_index(item)
        if uid in ambiguous:
            _refuse_guarded_timeline_anchor()
        if chunks is not None and not 0 <= row_index < len(chunks):
            _refuse_guarded_timeline_anchor()
        if uid is not None and uid_index.get(uid) != row_index:
            _refuse_guarded_timeline_anchor()
        if uid is None and chunks is not None:
            uid = get_anchor_uid(chunks, row_index)
            if uid in ambiguous:
                _refuse_guarded_timeline_anchor()
            uid = uid or _ensure_timeline_uid(chunks[row_index])
        point = _get_storable_timeline_fields(item)
        point.pop("from_uid", None)
        if kind == "style_timeline" or "from_index" not in point:
            point["from_index"] = row_index
        if kind == "style_timeline":
            point.setdefault("character_style", "")
        else:
            point.setdefault("version_id", None)
        if uid is not None:
            point["from_uid"] = uid
        result.append(point)
    return result
