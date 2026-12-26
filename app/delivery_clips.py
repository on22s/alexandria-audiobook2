"""Per-line delivery reference clips for clone voices (#2688).

A clone voice may carry frozen ``delivery_clips`` (``whisper``/``shout``)
recorded against its neutral reference. A speaker's ``delivery_lines``
assign one of them to single lines, anchored by chunk uid like the voice
timelines. ``resolve_delivery_clips`` is the one place the choice is made:
``timeline_anchors.resolve_timeline_anchors`` calls it, so every generation,
restoration, invalidation and editor path reads the same answer (Rule 15).
Each usable assignment becomes a one-line ``version_timeline`` point whose
synthetic version overlays the clip's ``ref_audio``/``ref_text``, which take
identity already binds. Without ``delivery_lines`` nothing changes.

An assignment that cannot be used is never rendered neutral silently: the
resolver leaves it out and ``get_delivery_clip_problems`` names the line so
generation refuses it (Rule 8).

A clip belongs to its line, not to a position. Unlike a timeline point, an
assignment whose uid is missing from a non-empty whole-book uid index applies
to no line (``get_delivery_line_index``); ``get_orphaned_delivery_lines``
counts those so the editor can show them.
"""
from collections import OrderedDict
import copy
import os
import re
import threading
from typing import NamedTuple

from timeline_anchors import build_uid_index, get_style_timeline_index, normalize_anchor_uid, resolve_timeline_index

DELIVERY_CLIP_NAMES = ("whisper", "shout")
DELIVERY_VERSION_PREFIX = "delivery:"
DELIVERY_CLIP_DIRS = ("designed_voices", "clone_voices")
MAX_DELIVERY_LINES = 500
DELIVERY_VIEW_FIELDS = ("delivery_clip", "delivery_clip_problem", "delivery_clip_suggestion")
VIEW_DIGEST_CACHE_SIZE = 256

_KEYWORDS = (("whisper", ("whisper", "hush")),
             ("shout", ("shout", "yell", "scream", "bellow", "roar")))
_SUFFIX = r"(?:s|es|ed|ing|y)?"
# Up to two words may sit between the negation and the keyword, with no
# punctuation: "not quite a whisper" is negated, "Not loud; whispering" is not.
_NEGATION = r"\b(?:not|no\s+longer|stops?)(?:\s+\w+){0,2}?\s+"


def _get_keyword_pattern(words):
    return r"\b(?:" + "|".join(words) + ")" + _SUFFIX + r"\b"


_SUGGESTION_RULES = tuple((clip, re.compile(_get_keyword_pattern(words), re.IGNORECASE),
                           re.compile(_NEGATION + _get_keyword_pattern(words), re.IGNORECASE))
                          for clip, words in _KEYWORDS)


def get_delivery_clip_suggestion(instruct):
    """-> "whisper", "shout" or None for a line's Delivery text.

    Only a suggestion: the stored assignment decides. Both kinds, or a
    keyword after not / no longer / stop(s), suggest nothing.
    """
    if not isinstance(instruct, str):
        return None
    found = set()
    for clip, keyword, negated in _SUGGESTION_RULES:
        if keyword.search(instruct):
            if negated.search(instruct):
                return None
            found.add(clip)
    return found.pop() if len(found) == 1 else None


class _LinePlan(NamedTuple):
    applied: dict    # index -> (clip, version_id, version_fields)
    problems: dict   # index -> (clip, reason)


def is_delivery_version_id(version_id):
    """True for a version id reserved for the resolver's clip versions."""
    return isinstance(version_id, str) and version_id.startswith(DELIVERY_VERSION_PREFIX)


def get_spoken_version_id(version_id):
    """The saved version a line speaks with, also while a clip replaces its reference. None: the voice itself."""
    if is_delivery_version_id(version_id) and version_id.count(":") > 1:
        version_id = version_id.split(":", 2)[2]
    return version_id or None


def get_validated_delivery_lines(lines):
    """-> stored ``delivery_lines`` as a list, or ValueError when malformed.

    The one check for stored assignments: the save route, the scope rebase
    and generation all refuse what it refuses (Rule 15). None means none.
    """
    if lines is None:
        return []
    if not isinstance(lines, list) or any(not isinstance(point, dict) for point in lines):
        raise ValueError("delivery_lines must be a list of points")
    for point in lines:
        get_style_timeline_index(point)
        normalize_anchor_uid(point.get("from_uid"))
    return lines


def get_delivery_line_index(point, uid_index):
    """-> the line one assignment applies to, or None when its line is gone.

    A point whose uid is absent from a non-empty whole-book uid index applies
    to no line. A point without a uid keeps its recorded index.
    """
    index = resolve_timeline_index(point, uid_index)
    uid = point.get("from_uid")
    if isinstance(uid, str) and uid and uid_index and uid not in uid_index:
        return None
    return index


def _get_line_assignments(lines, uid_index):
    """-> {index: clip}; the last point naming a line wins. ValueError when malformed."""
    assignments = {}
    for point in get_validated_delivery_lines(lines):
        index = get_delivery_line_index(point, uid_index)
        if index is not None:
            assignments[index] = point.get("clip")
    return assignments


def _get_clip_reason(name, entry, clip, index):
    """-> (reason or None, materialized entry) for one assignment."""
    from tts import get_materialized_voice_entry, is_narrator_name, voice_category
    if clip not in DELIVERY_CLIP_NAMES:
        return "unknown_clip", None
    if is_narrator_name(name):
        return "narrator", None
    voice = get_materialized_voice_entry({name: entry}, name, index)
    if voice_category(voice) != "clone":
        return "not_clone", voice
    clips = voice.get("delivery_clips")
    record = clips.get(clip) if isinstance(clips, dict) else None
    if record is None:
        return "clip_missing", voice
    if not isinstance(record, dict) or any(not isinstance(record.get(key), str) or not record[key]
                                           for key in ("ref_audio", "ref_text", "sha256")):
        return "clip_invalid", voice
    if record.get("for_ref_audio") != voice.get("ref_audio"):
        return "clip_stale", voice
    return None, voice


def _get_line_plan(name, entry, lines, uid_index):
    """Which assigned lines of one timeline-resolved entry can use their clip."""
    from tts import active_version_id, get_version_fields
    plan = _LinePlan({}, {})
    for index, clip in sorted(_get_line_assignments(lines, uid_index).items()):
        try:
            reason, voice = _get_clip_reason(name, entry, clip, index)
            base = active_version_id(entry, index) or ""
        except (TypeError, ValueError, AttributeError):
            # A malformed timeline already fails this speaker's rows in dispatch.
            plan.problems[index] = (clip, "voice_invalid")
            continue
        if reason is not None:
            plan.problems[index] = (clip, reason)
            continue
        record = voice["delivery_clips"][clip]
        fields = {**((get_version_fields(entry, base) or {}) if base else {}),
                  "ref_audio": record["ref_audio"], "ref_text": record["ref_text"],
                  "delivery_clip": clip}
        plan.applied[index] = (clip, f"{DELIVERY_VERSION_PREFIX}{clip}:{base}", fields)
    return plan


def _get_entry_with_clips(name, entry, uid_index):
    """A copy of one entry whose usable assignments are one-line versions."""
    resolved = {key: value for key, value in entry.items() if key != "delivery_lines"}
    plan = _get_line_plan(name, entry, entry.get("delivery_lines"), uid_index)
    if not plan.applied:
        return resolved
    from tts import active_version_id
    versions = entry.get("versions")
    if versions is not None and not isinstance(versions, dict):
        return resolved
    points = entry.get("version_timeline") or []
    ordered, others, occupied = [], [], set()
    for point in points:
        if not isinstance(point, dict):
            others.append(point)
            continue
        index = get_style_timeline_index(point)
        occupied.add(index)
        if index not in plan.applied:
            ordered.append((index, point))
    for index, (_clip, version_id, _fields) in plan.applied.items():
        ordered.append((index, {"from_index": index, "version_id": version_id}))
        after = index + 1
        if after not in plan.applied and after not in occupied:
            ordered.append((after, {"from_index": after,
                                    "version_id": active_version_id(entry, after) or None}))
    ordered.sort(key=lambda item: item[0])
    resolved["versions"] = {**(versions or {}),
                            **{version_id: fields for _clip, version_id, fields in plan.applied.values()}}
    resolved["version_timeline"] = others + [point for _index, point in ordered]
    return resolved


def has_delivery_lines(voice_config):
    return isinstance(voice_config, dict) and any(
        isinstance(entry, dict) and "delivery_lines" in entry for entry in voice_config.values())


def resolve_delivery_clips(voice_config, uid_index):
    """-> a copy where each usable assigned line is cloned from its clip.

    ``voice_config`` must already have timeline anchors resolved with the same
    ``uid_index``. The input is never mutated (Rule 17). The copy carries no
    ``delivery_lines``, so resolving it again is a no-op.
    """
    if not has_delivery_lines(voice_config):
        return voice_config
    resolved = copy.deepcopy(voice_config)
    for name, entry in resolved.items():
        if isinstance(entry, dict) and "delivery_lines" in entry:
            try:
                resolved[name] = _get_entry_with_clips(name, entry, uid_index)
            except (TypeError, ValueError):
                # A malformed timeline is reported by dispatch for this speaker.
                resolved[name] = {key: value for key, value in entry.items() if key != "delivery_lines"}
    return resolved


def get_voice_asset_sha256(value):
    """SHA-256 of a saved reference path, read the way the engine reads it."""
    from tts import _resolve_asset_path
    from voice_manifest import get_adapter_asset_sha256
    path = value if os.path.isabs(value) else _resolve_asset_path(value)
    return get_adapter_asset_sha256(path, recording=True)


def _get_clip_dir_path(value):
    """-> "<dir>/<name>" when ``value`` names a file directly inside a clip
    folder (designed_voices/ or clone_voices/), else None."""
    if not isinstance(value, str):
        return None
    parts = value.replace("\\", "/").split("/")
    return "/".join(parts) if len(parts) == 2 and parts[0] in DELIVERY_CLIP_DIRS else None


_view_digests = OrderedDict()  # file key -> sha256, least recently used first
_view_digests_lock = threading.Lock()


def _get_file_key(path):
    from voice_manifest import get_bounded_asset_file_info
    info, _ = get_bounded_asset_file_info(path, recording=True)
    return path, info.st_size, info.st_mtime_ns, info.st_ino, info.st_ctime_ns


def _get_view_sha256(value):
    """The editor view's digest: cached by file identity, at most
    ``VIEW_DIGEST_CACHE_SIZE`` files (#2703 item 6).

    Only a file directly inside a clip folder is cached: its own stat key
    describes the bytes read. Any other path, such as an adapter bundle
    asset read from its current checkpoint, is read every time. Generation
    admission never calls this: it reads every file fresh.
    """
    relative = _get_clip_dir_path(value)
    if relative is None:
        return get_voice_asset_sha256(value)
    from tts import _resolve_asset_path
    key = _get_file_key(_resolve_asset_path(relative))
    with _view_digests_lock:
        if key in _view_digests:
            _view_digests.move_to_end(key)
            return _view_digests[key]
    digest = get_voice_asset_sha256(value)
    with _view_digests_lock:
        _view_digests[key] = digest
        while len(_view_digests) > VIEW_DIGEST_CACHE_SIZE:
            _view_digests.popitem(last=False)
    return digest


def _get_memo_sha256(value, digests, cached):
    """One read per file per check; never reused across checks (in-place
    rewrites). Only the editor view (``cached``) may reuse a digest."""
    if value not in digests:
        try:
            digests[value] = _get_view_sha256(value) if cached else get_voice_asset_sha256(value)
        except (OSError, ValueError, TypeError):
            digests[value] = None
    return digests[value]


def _get_asset_reason(record, voice, digests, cached):
    digest = _get_memo_sha256(record["ref_audio"], digests, cached)
    if digest is None:
        return "file_missing"
    if digest != record["sha256"]:
        return "clip_changed"
    reference = _get_memo_sha256(voice.get("ref_audio"), digests, cached)
    return None if reference is not None and reference == record.get("for_ref_sha256") else "reference_changed"


def _get_speaker_reason(name, row, voice_config):
    from tts import VoiceAliasResolutionError, get_resolved_speaker, is_narrator_name
    speaker = row.get("speaker")
    if not isinstance(speaker, str):
        return "speaker_mismatch"
    if is_narrator_name(speaker):
        return "narrator"
    try:
        return None if get_resolved_speaker(speaker, voice_config) == name else "speaker_mismatch"
    except VoiceAliasResolutionError:
        return "speaker_mismatch"


def _get_timed_config(voice_config, uid_index):
    from timeline_anchors import resolve_timeline_anchors
    stripped = {name: ({key: value for key, value in entry.items() if key != "delivery_lines"}
                       if isinstance(entry, dict) else entry)
                for name, entry in voice_config.items()}
    return resolve_timeline_anchors(stripped, uid_index=uid_index)


def _iter_delivery_lines(voice_config, chunks, indices, *, cached=False):
    """Yield (index, voice name, clip, reason-or-None) per assignment in range.

    ``cached`` lets the editor view reuse file digests between polls.
    """
    uid_index = build_uid_index(chunks)
    timed = _get_timed_config(voice_config, uid_index)
    wanted = None if indices is None else set(indices)
    digests = {}
    for name, entry in voice_config.items():
        if not isinstance(entry, dict) or "delivery_lines" not in entry:
            continue
        try:
            plan = _get_line_plan(name, timed[name], entry["delivery_lines"], uid_index)
        except ValueError:
            # Malformed storage: refuse every line this voice speaks (Rule 8).
            for index, row in enumerate(chunks):
                if ((wanted is None or index in wanted) and isinstance(row, dict)
                        and _get_speaker_reason(name, row, timed) is None):
                    yield index, name, None, "lines_invalid"
            continue
        rows = sorted({*plan.applied, *plan.problems})
        for index in rows:
            if not 0 <= index < len(chunks) or (wanted is not None and index not in wanted):
                continue
            clip, reason = plan.problems.get(index, (plan.applied.get(index, (None,))[0], None))
            if reason is None:
                reason = _get_speaker_reason(name, chunks[index], timed)
            if reason is None:
                from tts import get_materialized_voice_entry
                voice = get_materialized_voice_entry(timed, name, index)
                reason = _get_asset_reason(voice["delivery_clips"][clip], voice, digests, cached)
            yield index, name, clip, reason


def get_delivery_clip_problems(voice_config, chunks, indices=None):
    """-> {index: [{"speaker", "clip", "reason"}]} for assigned lines that
    cannot use their clip. Reads clip and reference files (I/O)."""
    problems = {}
    if not has_delivery_lines(voice_config) or not isinstance(chunks, list):
        return problems
    for index, name, clip, reason in _iter_delivery_lines(voice_config, chunks, indices):
        if reason is not None:
            problems.setdefault(index, []).append({"speaker": name, "clip": clip, "reason": reason})
    return problems


_REASON_TEXT = {
    "unknown_clip": "unknown delivery clip",
    "narrator": "narrator lines cannot use delivery clips",
    "not_clone": "only clone voices can use delivery clips",
    "clip_missing": "the voice has no such clip at this line",
    "clip_invalid": "the clip record is incomplete",
    "clip_stale": "the clip was made for a different reference",
    "voice_invalid": "the voice timeline is malformed",
    "lines_invalid": "the saved delivery clip assignments are malformed",
    "speaker_mismatch": "the line is not spoken by this voice",
    "file_missing": "the clip file is missing or unreadable",
    "clip_changed": "the clip file changed after it was registered",
    "reference_changed": "the voice's reference audio changed after the clip was made",
}


def get_delivery_clip_refused_lines(problems):
    """-> one text naming every refused line and why, for the refusal (Rule 8)."""
    return "; ".join(f"chunk {index} ({' '.join(filter(None, (problem['speaker'], problem['clip'])))}: "
                     f"{_REASON_TEXT[problem['reason']]})"
                     for index in sorted(problems) for problem in problems[index])


def get_delivery_clip_views(voice_config, chunks):
    """-> {index: editor view fields}. Empty without delivery data."""
    views = {}
    if not isinstance(voice_config, dict) or not isinstance(chunks, list):
        return views
    if has_delivery_lines(voice_config):
        for index, name, clip, reason in _iter_delivery_lines(voice_config, chunks, None, cached=True):
            view = views.setdefault(index, {})
            if reason is None:
                view["delivery_clip"] = clip
            else:
                view["delivery_clip_problem"] = {"speaker": name, "clip": clip, "reason": reason}
    clipped = {name for name, entry in voice_config.items() if _has_clips(entry)}
    if clipped:
        _add_suggestions(views, voice_config, chunks, clipped)
    return views


def is_orphaned_delivery_line(point, uid_index, chunks):
    """An empty uid index still uses recorded positions in legacy books."""
    index = get_delivery_line_index(point, uid_index)
    return index is None or index >= len(chunks)


def get_orphaned_delivery_lines(voice_config, chunks):
    """-> {voice name: count} of assignments that apply to no line of the book.

    Their line was deleted or regenerated with a new uid, or the recorded
    index is past the end. Malformed storage is reported per line instead.
    """
    return {name: len(points) for name, points in get_orphaned_delivery_assignments(voice_config, chunks).items()}


def get_orphaned_delivery_assignments(voice_config, chunks):
    """Return only the saved anchors and clip names needed for Editor cleanup."""
    missing = {}
    if not isinstance(voice_config, dict) or not isinstance(chunks, list):
        return missing
    uid_index = build_uid_index(chunks)
    for name, entry in voice_config.items():
        if not isinstance(entry, dict):
            continue
        try:
            lines = get_validated_delivery_lines(entry.get("delivery_lines"))
        except ValueError:
            continue
        for point in lines:
            if is_orphaned_delivery_line(point, uid_index, chunks):
                missing.setdefault(name, []).append({
                    "from_index": get_style_timeline_index(point), "from_uid": point.get("from_uid"),
                    "clip": point.get("clip") if isinstance(point.get("clip"), str) else None})
    return missing


def _has_clips(entry):
    if not isinstance(entry, dict):
        return False
    versions = entry.get("versions")
    return bool(entry.get("delivery_clips")) or isinstance(versions, dict) and any(
        isinstance(version, dict) and version.get("delivery_clips") for version in versions.values())


def _add_suggestions(views, voice_config, chunks, clipped):
    from tts import (VoiceAliasResolutionError, get_materialized_voice_entry,
                     get_resolved_speaker, voice_category)
    timed = _get_timed_config(voice_config, build_uid_index(chunks))
    for index, row in enumerate(chunks):
        if not isinstance(row, dict) or not isinstance(row.get("speaker"), str):
            continue
        try:
            name = get_resolved_speaker(row["speaker"], timed)
        except VoiceAliasResolutionError:
            continue
        if name not in clipped:
            continue
        suggestion = get_delivery_clip_suggestion(row.get("instruct"))
        if suggestion is None:
            continue
        try:
            voice = get_materialized_voice_entry(timed, name, index)
        except (TypeError, ValueError):
            continue
        if voice_category(voice) == "clone" and voice.get("delivery_clips"):
            views.setdefault(index, {})["delivery_clip_suggestion"] = suggestion


class DeliveryClipRecordError(ValueError):
    """Why a clip file cannot be registered. The route turns ``reason`` into
    its keyed refusal, so the English text lives at that one raise site."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def get_delivery_clip_record(voice, ref_audio, ref_text, *, staged_audio_validated=False):
    """-> the stored record for a clip file registered against one clone voice.

    The clip must be a file directly inside designed_voices/ or clone_voices/,
    the same depth as an ordinary reference. Refusals raise
    ``DeliveryClipRecordError`` with reason not_clone, path, symlink,
    file_missing, reference_unreadable, audio_invalid or clip_unreadable.
    """
    from tts import voice_category
    if voice_category(voice) != "clone" or not isinstance(voice.get("ref_audio"), str) or not voice["ref_audio"]:
        raise DeliveryClipRecordError("not_clone")
    relative = _get_clip_dir_path(ref_audio)
    if relative is None:
        raise DeliveryClipRecordError("path")
    from tts import _resolve_asset_path
    try:
        # Refuses a traversing name and a real path outside the data root.
        path = _resolve_asset_path(relative)
    except ValueError as exc:
        raise DeliveryClipRecordError("path") from exc
    if os.path.islink(path):
        raise DeliveryClipRecordError("symlink")
    if not os.path.isfile(path):
        raise DeliveryClipRecordError("file_missing")
    try:
        reference = get_voice_asset_sha256(voice["ref_audio"])
    except (OSError, ValueError) as exc:
        raise DeliveryClipRecordError("reference_unreadable") from exc
    from audio_validation import GeneratedAudioError, validate_generated_audio
    try:
        if not staged_audio_validated:
            before = _get_file_key(path)
            validate_generated_audio(path, "delivery clip")
        digest = get_voice_asset_sha256(relative)
        if not staged_audio_validated and before != _get_file_key(path):
            raise ValueError("Delivery clip changed during registration")
    except GeneratedAudioError as exc:
        raise DeliveryClipRecordError("audio_invalid") from exc
    except (OSError, ValueError) as exc:
        raise DeliveryClipRecordError("clip_unreadable") from exc
    return {"ref_audio": relative, "ref_text": ref_text, "sha256": digest,
            "for_ref_audio": voice["ref_audio"], "for_ref_sha256": reference, "source": "register"}


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
