"""Delivery lines and designed delivery clip preview, staging, publishing, and freezing helpers (#4261)."""

import copy
import errno
import os
import shutil
from book_state_transaction import ensure_book_state
from dataclasses import dataclass
from types import SimpleNamespace
from typing import NoReturn
from fastapi import HTTPException
from voice_config_store import read_voice_config
from core import (
    AppError,
    VOICE_CONFIG_PATH,
    _load_manifest,
    _safe_subpath,
    _save_manifest,
)
from voice_storage import translate_book_storage_errors
from tts import get_voice_config_for_version
from replaced_voice_lines import get_voice_card_entry
from delivery_clips import (
    DeliveryClipRecordError,
    get_delivery_clip_record,
    get_validated_delivery_lines,
)
from delivery_clip_design import (
    DESIGN_IDENTITY_KEYS,
    get_catalogue_clip,
    get_delivery_clip_filename,
    get_delivery_design_description,
    get_delivery_phrase,
    get_design_availability,
    get_designed_row,
    is_child_voice,
)
from utils import file_lock, get_unique_id

from rudeus_voice_common import (
    _require_book_token,
    _require_script_speaker,
    _require_versions_dict,
    get_clone_reference_path,
    get_script_narrator_speaker,
    logger,
)
from rudeus_voice_mutations import _mutate_book_voice_entry, get_validated_voice_changes


def _get_stored_delivery_lines(entry):
    try:
        return get_validated_delivery_lines(entry.get("delivery_lines"))
    except ValueError as exc:
        raise AppError(409, "The saved delivery clip assignments are malformed. "
                            "Restore the voice configuration before editing.",
                       key="error.voice.delivery_lines_malformed") from exc


def _refuse_delivery_clip_record(exc) -> NoReturn:
    """One keyed error per reason get_delivery_clip_record refuses a clip file."""
    if exc.reason == "audio_invalid":
        raise AppError(400, "Choose a delivery clip with valid, non-empty audio.",
                       key="error.voice.delivery_clip_invalid_file") from exc
    if exc.reason == "not_clone":
        raise AppError(422, "Delivery clips need a clone voice with a reference recording.",
                       key="error.voice.delivery_clip_not_clone") from exc
    if exc.reason == "path":
        raise AppError(422, "A delivery clip must be a file directly inside designed_voices/ or clone_voices/.",
                       key="error.voice.delivery_clip_path") from exc
    if exc.reason == "symlink":
        raise AppError(422, "A delivery clip must not be a symbolic link.",
                       key="error.voice.delivery_clip_symlink") from exc
    if exc.reason == "file_missing":
        raise AppError(422, "The delivery clip file does not exist.",
                       key="error.voice.delivery_clip_missing") from exc
    if exc.reason == "reference_unreadable":
        raise AppError(422, "The voice's reference recording could not be read.",
                       key="error.voice.delivery_clip_reference_unreadable") from exc
    raise AppError(422, "The delivery clip file could not be read.",
                   key="error.voice.delivery_clip_unreadable") from exc


def _get_delivery_clip_target(speaker, entry, version_id):
    """-> (the dict that stores the clip, the voice it is recorded against)."""
    if version_id is None:
        return entry, entry
    target = _require_versions_dict(speaker, entry).get(version_id)
    if not isinstance(target, dict):
        raise AppError(404, "Voice version not found", key="error.voice.version_not_found")
    return target, get_voice_config_for_version(entry, version_id)


def _refuse_changed_design(cause=None) -> NoReturn:
    raise AppError(409, "The designed voice changed since the preview. Generate a new preview.",
                   key="error.voice.delivery_clip_design_changed") from cause


def _get_entry_with_clip_record(speaker, entry, version_id, clip, ref_audio, ref_text, manifest,
                                design_row_id=None):
    """-> a copy of ``entry`` with one clip record bound. The one write shared by
    register and freeze (Rule 15).

    A catalogue file of the voice's designed row must still match the neutral
    it was frozen against, and carries the design provenance. With
    ``design_row_id``, the voice must still be that row's voice.
    """
    after = copy.deepcopy(entry)
    target, voice = _get_delivery_clip_target(speaker, after, version_id)
    row = get_designed_row(voice, manifest, get_clone_reference_path)
    if design_row_id is not None and (row is None or row.get("id") != design_row_id):
        _refuse_changed_design()
    try:
        record = get_delivery_clip_record(voice, ref_audio, ref_text,
                                          staged_audio_validated=design_row_id is not None)
    except DeliveryClipRecordError as exc:
        _refuse_delivery_clip_record(exc)
    catalogued = get_catalogue_clip(row, record["ref_audio"])
    if catalogued is not None:
        if catalogued.get("for_sha256") != record["for_ref_sha256"]:
            raise AppError(409, "This catalogue clip was made for an earlier version of the voice's reference. "
                                "Design a new clip.", key="error.voice.delivery_clip_catalogue_stale")
        record.update(source="design", design_row=row["id"], design_description=catalogued.get("description"),
                      design_seed=catalogued.get("seed"))
    clips = target.get("delivery_clips")
    target["delivery_clips"] = {**(clips if isinstance(clips, dict) else {}), clip: record}
    get_validated_voice_changes(speaker, entry, after)
    return after


def _bind_delivery_clip(speaker, clip, request, ref_audio, ref_text, design_row_id=None):
    from routers.voice_design import DESIGNED_VOICES_MANIFEST
    manifest = _load_manifest(DESIGNED_VOICES_MANIFEST, record_diagnostics=False)
    def bind(entry):
        after = _get_entry_with_clip_record(speaker, entry, request.version_id, clip, ref_audio, ref_text,
                                            manifest, design_row_id)
        entry.clear()
        entry.update(after)
    entry, revision = _mutate_book_voice_entry(speaker, bind, request.book_token)
    target = entry if request.version_id is None else entry["versions"][request.version_id]
    return {"status": "saved", "speaker": speaker, "clip": clip,
            "delivery_clips": target["delivery_clips"], "revision": revision}


@dataclass(frozen=True)
class _DeliveryDesign:
    row: dict
    description: str
    phrase: str


def _refuse_design_unavailable(reason):
    """One keyed 422 per reason get_design_availability refuses a voice."""
    if reason == "not_clone":
        _refuse_delivery_clip_record(DeliveryClipRecordError(reason))
    if reason == "not_designed":
        raise AppError(422, "Only a voice saved in the Voice Designer can have designed delivery clips.",
                       key="error.voice.delivery_clip_not_designed")
    if reason == "seed_unknown":
        raise AppError(422, "This designed voice has no recorded seed, so its delivery clips cannot match it. "
                            "Save the voice again from a seeded preview.",
                       key="error.voice.delivery_clip_seed_unknown")
    raise AppError(422, "This designed voice has no saved description or sample text.",
                   key="error.voice.delivery_clip_design_incomplete")


def _get_delivery_design(speaker, clip, request, *, for_update=False):
    """Validation shared by preview and freeze: no GPU, and no lock kept."""
    from routers.voice_design import DESIGNED_VOICES_MANIFEST, MAX_DESIGN_SEED, _load_voice_manifest_for_update
    root = os.path.dirname(VOICE_CONFIG_PATH)
    with translate_book_storage_errors(), ensure_book_state(root):
        _require_book_token(root, request.book_token)
        if speaker == "NARRATOR":
            speaker = get_script_narrator_speaker()
        _require_script_speaker(speaker)
        _, entry = get_voice_card_entry(read_voice_config(VOICE_CONFIG_PATH), speaker, same_person_only=True)
    target, voice = _get_delivery_clip_target(speaker, entry if isinstance(entry, dict) else {},
                                              request.version_id)
    load_manifest = _load_voice_manifest_for_update if for_update else _load_manifest
    row = get_designed_row(voice, load_manifest(DESIGNED_VOICES_MANIFEST), get_clone_reference_path)
    available, reason = get_design_availability(voice, row, max_seed=MAX_DESIGN_SEED)
    if not available:
        _refuse_design_unavailable(reason)
    if clip == "shout" and is_child_voice(target, voice, row) and not request.confirm_child_shout:
        raise AppError(422, "This is a child voice. Confirm before designing a shouting clip for it.",
                       key="error.voice.delivery_clip_child_shout_unconfirmed")
    return _DeliveryDesign(row, get_delivery_design_description(row["description"], clip, request.phrase),
                           get_delivery_phrase(clip, request.phrase))


def _require_bounded_delivery_clip(path):
    from voice_manifest import get_bounded_asset_file_info
    try:
        get_bounded_asset_file_info(path, recording=True)
    except (OSError, ValueError) as exc:
        if isinstance(exc, TimeoutError) or getattr(exc, "errno", None) == errno.ENOSPC:
            raise  # Keep the route's busy and disk-full responses.
        _refuse_delivery_clip_record(DeliveryClipRecordError("clip_unreadable"))


def _stage_delivery_clip(preview_path, receipt, row_id, clip):
    """-> a hidden staging copy of the preview, checked against its receipt and validated."""
    from audio_validation import GeneratedAudioError, validate_generated_audio
    from routers.voice_design import DESIGNED_VOICES_DIR, _verify_staged_preview
    staging = os.path.join(DESIGNED_VOICES_DIR, f".{row_id}__{clip}.{get_unique_id('stage')}.tmp")
    _require_bounded_delivery_clip(preview_path)
    try:
        shutil.copy2(preview_path, staging)
        _require_bounded_delivery_clip(staging)
        _verify_staged_preview(staging, receipt)
        try:
            validate_generated_audio(staging, "delivery clip")
        except GeneratedAudioError as exc:
            raise AppError(422, "The preview audio is not usable as a delivery clip. Generate a new preview.",
                           key="error.voice.delivery_clip_audio_invalid") from exc
    except BaseException:
        if os.path.exists(staging):
            os.remove(staging)
        raise
    return staging


def _publish_delivery_clip(staging, receipt, name):
    """-> True when this call created the file. Never overwrites one (#2703 item 4).

    ``os.link`` fails on an existing name instead of replacing it, so two
    freezes of one preview cannot both publish: the second reuses the file.
    A file system without hard links (FAT, exFAT, some network shares) gets
    the same rule from an exclusive create that reserves the name; the staged
    file then replaces only that empty reservation. An empty reservation that
    a crash left is replaced on either path. The caller holds the manifest lock.
    """
    from routers.voice_design import DESIGNED_VOICES_DIR, _sha256_file
    dest = os.path.join(DESIGNED_VOICES_DIR, name)
    try:
        try:
            os.link(staging, dest)
        except FileExistsError:
            raise
        except OSError as exc:
            logger.info("No hard link for delivery clip %s (%s); publishing through a reserved name", name, exc)
            os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)))
            try:
                os.replace(staging, dest)
            except BaseException:
                if not os.path.islink(dest) and os.path.isfile(dest) and os.path.getsize(dest) == 0:
                    os.remove(dest)  # this call's empty reservation, nothing else
                raise
    except FileExistsError:
        if _is_crash_left_reservation(dest, name):
            logger.warning("Replacing the empty delivery clip file %s that an interrupted freeze left", name)
            os.replace(staging, dest)
            return True
        if os.path.islink(dest) or not os.path.isfile(dest) or _sha256_file(dest) != receipt["sha256"]:
            raise AppError(409, "Another file already has this delivery clip's name.",
                           key="error.voice.delivery_clip_name_taken") from None
        return False
    return True


def _is_crash_left_reservation(dest, name):
    """True for an empty regular file under a clip name that no catalogue names.

    The caller holds the manifest lock, so no freeze is between its
    reservation and its replace: such a file is what a crash in that gap
    left, and it holds no bytes to lose.
    """
    return (not os.path.islink(dest) and os.path.isfile(dest) and os.path.getsize(dest) == 0
            and not _is_catalogued_clip_file(name))


def _is_catalogued_clip_file(name):
    """True when a Designer row's catalogue names this file, or the manifest cannot be read."""
    from routers.voice_design import DESIGNED_VOICES_MANIFEST
    try:
        manifest = _load_manifest(DESIGNED_VOICES_MANIFEST, for_update=True)  # raises when unreadable
    except Exception:
        logger.warning("Kept delivery clip %s: the Designer manifest could not be read", name, exc_info=True)
        return True
    return any(get_catalogue_clip(row, "designed_voices/" + name) is not None for row in manifest)


def _save_delivery_clip_catalogue(row, clip, staging, design, receipt):
    """Publish the staged clip and record it in its Designer row; -> the clip's file name.

    Both happen under the manifest lock, so a freeze that fails can tell
    whether another one catalogued the same file, and keeps it if so.
    """
    from routers.voice_design import DESIGNED_VOICES_DIR, DESIGNED_VOICES_MANIFEST, _load_voice_manifest_for_update
    from delivery_clips import get_voice_asset_sha256
    name = get_delivery_clip_filename(row["id"], clip, receipt["sha256"])
    with file_lock(DESIGNED_VOICES_MANIFEST):
        manifest = _load_voice_manifest_for_update(DESIGNED_VOICES_MANIFEST)
        current = next((item for item in manifest if item.get("id") == row["id"]), None)
        if current is None or any(current.get(key) != row.get(key) for key in DESIGN_IDENTITY_KEYS):
            _refuse_changed_design()
        try:
            reference = get_voice_asset_sha256("designed_voices/" + current["filename"])
        except TimeoutError:  # the route answers that the Designer is busy
            raise
        except (OSError, ValueError):
            _refuse_delivery_clip_record(DeliveryClipRecordError("reference_unreadable"))
        created = _publish_delivery_clip(staging, receipt, name)
        try:
            clips = current.get("delivery_clips")
            current["delivery_clips"] = {**(clips if isinstance(clips, dict) else {}), clip: {
                "filename": name, "description": design.description, "phrase": design.phrase, "seed": row["seed"],
                "language": receipt["language"], "sha256": receipt["sha256"],
                "for_sha256": reference}}
            _save_manifest(DESIGNED_VOICES_MANIFEST, manifest)
        except BaseException:
            if created and not _is_catalogued_clip_file(name):
                os.remove(os.path.join(DESIGNED_VOICES_DIR, name))
            raise
    return name


def _freeze_delivery_clip(speaker, clip, request):
    from routers.voice_design import DESIGNED_VOICES_DIR, _load_checked_preview_receipt
    design = _get_delivery_design(speaker, clip, request, for_update=True)
    row = design.row
    try:
        preview_path = _safe_subpath(os.path.join(DESIGNED_VOICES_DIR, "previews"), request.preview_file)
    except HTTPException as exc:
        raise AppError(400, "The preview file must be inside the Voice Designer's previews folder.",
                       key="error.voice.delivery_clip_preview_path") from exc
    receipt = _load_checked_preview_receipt(SimpleNamespace(
        description=design.description, sample_text=row["sample_text"], seed=row["seed"]),
        os.path.basename(preview_path))
    if row.get("language") is not None and receipt["language"] != row["language"]:
        raise AppError(409, "The preview was made in another language than the designed voice. "
                            "Generate a new preview.", key="error.voice.delivery_clip_language_changed")
    if not os.path.isfile(preview_path):
        raise AppError(404, "The preview file no longer exists. Generate a new preview.",
                       key="error.voice.delivery_clip_preview_missing")
    staging = _stage_delivery_clip(preview_path, receipt, row["id"], clip)
    try:
        name = _save_delivery_clip_catalogue(row, clip, staging, design, receipt)
    finally:
        try:
            if os.path.exists(staging):
                os.remove(staging)
        except OSError:
            # After a failed freeze its own error still propagates. After a successful one the
            # clip is published and catalogued, so a left hidden staging file costs only disk.
            logger.warning("Could not remove delivery clip staging file %s", staging, exc_info=True)
    # The catalogue clip stays valid on its own if this bind is refused.
    return _bind_delivery_clip(speaker, clip, request, "designed_voices/" + name, row["sample_text"],
                               design_row_id=row["id"])
