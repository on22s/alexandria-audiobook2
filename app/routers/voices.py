"""FastAPI voice, persona, timeline, delivery-clip, and voice-suggestion routes facade (#4261)."""

import copy
import asyncio
import gc
import json
import os
import shutil
import signal
import sys
import time
from json_depth import (
    JSONDepthError,
    SCRIPT_MAX_JSON_DEPTH,
    loads_bounded,
)
from book_state_transaction import (
    JOURNAL,
    ensure_book_state,
    get_admitted_book_root,
    get_book_snapshot,
    get_book_snapshot_token,
)
from chunk_status_journal import capture_chunk_state_file, get_chunk_status_journal_path
from contextlib import ExitStack
from typing import Annotated, Any, Dict, Optional
from core import (
    AppError,
    BoundedJSONRoute,
    CONFIG_PATH,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    _save_manifest,
    _send_signal_tree,
    check_global_gpu_lock,
    process_state,
    project_manager,
    register_claimed_background_task,
    release_gpu_task_claim,
    reserve_background_task,
    run_claimed_task_worker,
    run_process,
    schedule_claimed_background_task,
    set_running_task_flag,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException, Path, Query
from config_settings import load_app_config
from editor_poll_snapshot import get_snapshot_digest
from voice_config_store import (
    InvalidVoiceConfigError,
    VoiceConfigConflict,
    VoiceConfigReadError,
    get_voice_config_revision,
    read_voice_config,
)
from tts import (
    VERSION_OVERLAY_EXCLUDED,
    get_style_timeline_index,
    get_version_fields,
    get_voice_config_for_version,
    resolve_narrator_voice_config,
)
from voice_storage import (
    _lock_voice_library,
    translate_book_storage_errors,
    translate_voice_storage_errors,
)
from replaced_voice_lines import get_speaking_card, get_voice_card_entry
from elinalise_voice_config import get_card_with_shared_versions
from delivery_clips import MAX_DELIVERY_LINES, get_delivery_line_index, is_orphaned_delivery_line
from delivery_clip_design import get_clip_record_users
from timeline_anchors import (
    TIMELINE_VIEW_FIELDS,
    build_uid_index,
    delete_style_points,
    get_anchor_uid,
    normalize_anchor_uid,
    replace_style_point,
    resolve_timeline_index,
    validate_write_anchor,
)
from speaker_traits import (
    get_persona_state_chunk_indices,
    get_persona_state_targets,
    get_state_version_identity,
    is_possible_gender_reveal,
    is_state_version_current,
)
from utils import atomic_json_write, file_lock
from persona_validation import get_design_text_range
from voice_candidates import (
    CANDIDATE_CONTROL,
    get_card_with_seeds,
    get_entry_using_candidate,
    get_narrator_selection,
    get_played_seed,
    get_version_seed,
    is_same_voice,
    is_valid_voice_seed,
    record_candidate_transitions,
)

from rudeus_voice_schemas import (
    BOOK_TOKEN_PATTERN,
    DeliveryClipDesignRequest,
    DeliveryClipFreezeRequest,
    DeliveryClipName,
    DeliveryClipRequest,
    DeliveryLinesRequest,
    GeneratePersonasRequest,
    GuardedVoiceSaveRequest,
    NarratorPreviewRequest,
    NarratorStrategy,
    NarratorStrategyRequest,
    PersonaDescriptionRequest,
    PersonaRecoveryRequest,
    PersonaVoiceAuditRequest,
    SingleVoicePreviewRequest,
    StylePointRequest,
    SuggestVoicesRequest,
    VersionTimelineRequest,
    VoiceApprovalRequest,
    VoiceBookScope,
    VoiceCandidateFavoriteRequest,
    VoiceCandidateRequest,
    VoiceConfigItem,
    VoiceSeedRepairRequest,
    VoiceSuggestionApplyBulkRequest,
    VoiceSuggestionApplyRequest,
    VoiceTargetScope,
    VoiceVersionPoint,
    VoiceVersionRequest,
    _VOICE_RESPONSES as _VOICE_RESPONSE_SCHEMAS,
    _validate_persona_recovery,
)
from rudeus_voice_common import (
    _get_book_voice_manager,
    _get_lora_adapter_id,
    _get_saved_candidates,
    _get_voice_json_or_default,
    _get_voice_with_checked_archive,
    _read_voice_json,
    _refuse_reserved_delivery_version,
    _refuse_split_persona_run,
    _require_script_speaker,
    _require_versions_dict,
    _validate_consumed_description,
    _validate_consumed_overlay,
    _voice_adapter_identity_same,
    get_adapter_users,
    get_chapter_label,
    get_clone_reference_path,
    get_current_persona_state,
    get_library_voice_config,
    get_persona_steps_view,
    get_script_narrator_speaker,
    get_script_speaker,
    get_speaker_design_texts,
    logger,
    require_chosen_design_line,
    require_current_state_target,
    require_voice_card_depth,
    save_persona_description,
)
from rudeus_voice_timeline import (
    _NoOpEcho,
    _SavedTimelinePoints,
    _ensure_timeline_uid,
    _get_authoritative_chunks_locked,
    _get_matching_point,
    _get_replayable_version_timeline,
    _get_storable_timeline_fields,
    _get_stored_timeline,
    _get_timeline_chunks_revision,
    _get_timeline_voice_entry,
    _get_version_timeline_revision,
    _is_damaged_timeline,
    _refuse_invalid_timeline_uid,
    _refuse_invalid_timeline_voice_document,
    _refuse_timeline_voice_read,
    _refuse_timeline_write_conflict,
    _refuse_unverified_timeline_chunks,
    _request_anchor_uid,
    _require_editable_timelines,
    _require_version_timeline_capacity,
    _validate_editable_timeline_document,
    _validate_timeline_voice_document,
    _validate_voice_changes,
    _with_display_index,
)
from rudeus_voice_mutations import (
    _TimelineMutation,
    _apply_book_voice_update,
    _ensure_voice_listing,
    _get_candidate_kept_fields,
    _mutate_book_voice_entry,
    _mutate_candidate,
    _mutate_voice_target,
    _validate_candidate_use,
    get_validated_voice_changes,
    get_voice_rows,
)
from rudeus_voice_delivery import (
    _bind_delivery_clip,
    _freeze_delivery_clip,
    _get_delivery_clip_target,
    _get_delivery_design,
    _get_stored_delivery_lines,
    _publish_delivery_clip,
    _save_delivery_clip_catalogue,
)
from rudeus_voice_save_preview import (
    _apply_voice_save,
    _apply_voice_seed_repair,
    _direct_source_asset,
    _ensure_single_voice_preview,
    _ensure_voice_snapshot,
    _voice_asset_summary,
    build_single_voice_proposal,
    get_masking_override_changes,
    get_masking_voice_overrides,
)
from rudeus_voice_matching import (
    _build_lora_candidates,
    _infer_age_group,
    _infer_character_gender,
    _infer_character_traits,
    _infer_lora_age,
    _infer_lora_gender,
    _rank_heuristic_candidates,
    get_state_voice_candidates,
    get_state_voice_sources,
    get_voice_allocation,
    get_voice_matching_profile,
)
from rudeus_voice_suggest import _apply_voice_suggestions, _suggest_voices_impl

__all__ = [
    "NarratorStrategy",
    "VoiceVersionPoint",
    "_build_lora_candidates",
    "_direct_source_asset",
    "_infer_age_group",
    "_infer_character_gender",
    "_infer_character_traits",
    "_infer_lora_age",
    "_infer_lora_gender",
    "_lock_voice_library",
    "_publish_delivery_clip",
    "_rank_heuristic_candidates",
    "_refuse_reserved_delivery_version",
    "_save_delivery_clip_catalogue",
    "_save_manifest",
    "_validate_consumed_description",
    "_voice_asset_summary",
    "add_style_point",
    "add_voice_candidate",
    "atomic_json_write",
    "build_single_voice_proposal",
    "clear_version_timeline",
    "delete_voice_candidate",
    "favorite_voice_candidate",
    "file_lock",
    "generate_personas",
    "get_clone_reference_path",
    "get_library_voice_config",
    "get_masking_override_changes",
    "get_masking_voice_overrides",
    "get_voice_allocation",
    "get_voice_config_revision",
    "get_voice_matching_profile",
    "get_voice_rows",
    "get_voice_state_timeline",
    "get_voices",
    "preview_narrator",
    "record_candidate_transitions",
    "recover_persona",
    "remove_style_point",
    "save_narrator_strategy",
    "save_version_timeline",
    "save_voice_config",
    "save_voice_version",
    "select_voice_candidate",
    "select_voice_version",
    "set_voice_approval",
    "shutil",
    "suggest_voices",
    "time",
    "update_persona_voice_audit",
]


router = APIRouter(route_class=BoundedJSONRoute)
_VOICE_RESPONSES: dict[int | str, dict[str, Any]] = {**_VOICE_RESPONSE_SCHEMAS}


@router.get("/api/voices")
async def get_voices():
    return await asyncio.to_thread(_ensure_voice_listing)


@router.post("/api/voices/{speaker}/versions", responses=_VOICE_RESPONSES)
async def save_voice_version(speaker: str, request: VoiceVersionRequest):
    def save_version(current):
        _versions = _require_versions_dict(speaker, current)
        config = dict(request.config or {key: value for key, value in current.items()
                                         if key not in VERSION_OVERLAY_EXCLUDED
                                         and key not in ("delivery_lines", "alias_of", "alias")})
        voice_type = config.get("type")
        if voice_type is not None and (
            not isinstance(voice_type, str)
            or voice_type not in {"custom", "clone", "design", "lora", "builtin_lora", "ensemble"}
        ):
            raise HTTPException(status_code=422, detail="Unsupported voice version type")
        previous = _versions.get(request.version_id) or {}
        if "persona_state" in previous:
            # Saving over a state version keeps its server-owned state (C5).
            config["persona_state"] = previous["persona_state"]
        # A request without a config copies the saved card two levels deeper.
        require_voice_card_depth(speaker, config, request.version_id)
        age = previous.get("age_group", request.age_group) if "persona_state" in previous and "age_group" not in request.model_fields_set else request.age_group
        updated = {**current, "versions": {**_versions,
                    request.version_id: {**config, "age_group": age}}}
        _validate_consumed_overlay(speaker, get_voice_config_for_version(updated, request.version_id))
        get_validated_voice_changes(speaker, current, updated)
        current["versions"] = updated["versions"]
    entry, _revision = await asyncio.to_thread(_mutate_book_voice_entry, speaker, save_version, request.book_token)
    return {"status": "saved", "speaker": speaker, "version_id": request.version_id,
            "versions": entry.get("versions", {})}


@router.delete("/api/voices/{speaker}/versions/{version_id}", responses=_VOICE_RESPONSES)
async def remove_voice_version(speaker: str, version_id: str, book_token: Optional[str] = None):
    def remove(entry):
        if book_token is None:
            raise HTTPException(status_code=409, detail="State actions require the current book token")
        _versions = _require_versions_dict(speaker, entry)
        if version_id not in _versions:
            raise HTTPException(status_code=404, detail="Voice version not found")
        versions = {key: value for key, value in _versions.items() if key != version_id}
        get_validated_voice_changes(speaker, entry, {**entry, "versions": versions}, allow_state_removal=True)
        entry["versions"] = versions
    entry, revision = await asyncio.to_thread(_mutate_book_voice_entry, speaker, remove, book_token)
    return {"status": "removed", "speaker": speaker, "version_id": version_id,
            "versions": entry.get("versions", {}), "revision": revision}


@router.post("/api/voices/{speaker}/versions/{version_id}/select", responses=_VOICE_RESPONSES)
async def select_voice_version(speaker: str, version_id: str, request: VoiceBookScope = VoiceBookScope()):
    await asyncio.to_thread(_require_script_speaker, speaker)
    def select(entry):
        version = _require_versions_dict(speaker, entry).get(version_id)
        if not isinstance(version, dict):
            raise HTTPException(status_code=404, detail="Voice version not found")
        if "persona_state" in version:
            # A state voice belongs to its part of the book: it is applied on
            # the voice timeline, never copied over the whole character (C3).
            raise HTTPException(status_code=409, detail="This is a character-state voice; apply it from Voice changes on its state card")
        after = {**get_voice_config_for_version(entry, version_id), "age_group": version.get("age_group"),
                 "active_version": version_id, "voice_status": "assigned"}
        _get_lora_adapter_id(after)
        # DS3010: if the chosen version does not explicitly define a
        # pin and its adapter differs from the entry's, the old pin
        # must not follow the new asset. Same-adapter versions keep it.
        if "adapter_generation_sha256" not in (get_version_fields(entry, version_id) or {}):
            if not _voice_adapter_identity_same(
                    entry.get("type") or "custom", entry.get("adapter_id"),
                    after.get("type") or "custom", after.get("adapter_id")):
                after["adapter_generation_sha256"] = None
        _validate_consumed_overlay(speaker, after)
        get_validated_voice_changes(speaker, entry, after)
        entry.clear()
        entry.update(after)
    entry, revision = await asyncio.to_thread(_mutate_book_voice_entry, speaker, select, request.book_token)
    return {"status": "selected", "speaker": speaker, "version_id": version_id,
            "config": entry, "revision": revision}


@router.post("/api/voices/{speaker}/candidates", responses=_VOICE_RESPONSES)
async def add_voice_candidate(speaker: str, request: VoiceCandidateRequest):
    await asyncio.to_thread(_require_script_speaker, speaker)
    control = sorted(CANDIDATE_CONTROL.intersection(request.config))
    if control:
        raise HTTPException(status_code=422, detail=(
            "A voice candidate holds a voice only; remove the character fields: " + ", ".join(control)))
    def add(entry, _card):
        saved = _get_saved_candidates(speaker, entry)
        candidate = {**request.config, "candidate_id": request.candidate_id}
        _validate_candidate_use(speaker, entry, get_entry_using_candidate(
            entry, candidate, _get_candidate_kept_fields(request.version_id, entry, candidate)))
        candidates = [c for c in saved
                      if isinstance(c, dict) and c.get("candidate_id") != request.candidate_id]
        candidates.append(candidate)
        entry["candidates"] = candidates
        return "add", None
    entry = await asyncio.to_thread(_mutate_candidate, speaker, add, request.version_id, request.book_token)
    return {"status": "saved", "speaker": speaker, "candidates": entry.get("candidates", [])}


@router.post("/api/voices/{speaker}/candidates/{candidate_id}/select", responses=_VOICE_RESPONSES)
async def select_voice_candidate(speaker: str, candidate_id: str, request: VoiceTargetScope = VoiceTargetScope()):
    await asyncio.to_thread(_require_script_speaker, speaker)
    def select(entry, card):
        candidate = next((c for c in _get_saved_candidates(speaker, entry)
                          if isinstance(c, dict) and c.get("candidate_id") == candidate_id), None)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Voice candidate not found")
        # Save the voice being replaced first, so "Use" can never lose it -
        # including voices made before every voice was saved (#1297). The voices
        # that play with the seed in use keep it when the new voice has its own.
        seed = get_version_seed(speaker, card, request.version_id) if request.version_id else get_played_seed(entry)
        entry["candidates"] = _get_voice_with_checked_archive(speaker, entry, request.version_id)["candidates"]
        next_seed = get_played_seed(candidate) if "seed" in candidate else seed
        entry.update(get_card_with_seeds(
            speaker, entry, next_seed, get_narrator_selection(speaker, entry), seed))
        # The card takes exactly the candidate's voice (no fields left over from
        # the previous one); a state version keeps its own identity fields.
        archived = dict(entry)
        selected = get_entry_using_candidate(entry, candidate, _get_candidate_kept_fields(request.version_id, entry, candidate))
        if "seed" in candidate or ("seed" in selected and not is_valid_voice_seed(selected["seed"])):
            selected["seed"] = next_seed
        if selected.get("type") == "lora" and not selected.get("adapter_path"):
            adapter_id = _get_lora_adapter_id(selected)
            if adapter_id:
                selected["adapter_path"] = f"lora_models/{adapter_id}"
        _validate_candidate_use(speaker, entry, selected)
        entry.clear()
        entry.update(selected)
        entry["voice_status"] = "assigned"
        return "select_apply", archived
    entry = await asyncio.to_thread(_mutate_candidate, speaker, select, request.version_id, request.book_token)
    return {"status": "selected", "speaker": speaker, "candidate_id": candidate_id,
            "config": entry}


@router.delete("/api/voices/{speaker}/candidates/{candidate_id}", responses=_VOICE_RESPONSES)
async def delete_voice_candidate(speaker: str, candidate_id: str, version_id: Optional[str] = None, book_token: Optional[str] = None):
    await asyncio.to_thread(_require_script_speaker, speaker)
    def remove(entry, _card):
        candidates = _get_saved_candidates(speaker, entry)
        if not any(isinstance(c, dict) and c.get("candidate_id") == candidate_id for c in candidates):
            raise HTTPException(status_code=404, detail="Voice candidate not found")
        entry["candidates"] = [c for c in candidates if not isinstance(c, dict) or c.get("candidate_id") != candidate_id]
        if entry.get("active_candidate") == candidate_id:
            entry.pop("active_candidate", None)
        return "delete", None
    await asyncio.to_thread(_mutate_candidate, speaker, remove, version_id, book_token)
    return {"status": "deleted", "speaker": speaker, "candidate_id": candidate_id}


@router.post("/api/voices/{speaker}/candidates/{candidate_id}/favorite", responses=_VOICE_RESPONSES)
async def favorite_voice_candidate(speaker: str, candidate_id: str,
                                   request: VoiceCandidateFavoriteRequest):
    await asyncio.to_thread(_require_script_speaker, speaker)
    def update(entry):
        candidate = next((c for c in _get_saved_candidates(speaker, entry)
                          if isinstance(c, dict) and c.get("candidate_id") == candidate_id), None)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Voice candidate not found")
        candidate["favorite"] = request.favorite
    entry = await asyncio.to_thread(_mutate_voice_target, speaker, update, request.version_id, request.book_token)
    return {"status": "saved", "speaker": speaker, "candidate_id": candidate_id,
            "favorite": next(c.get("favorite", False) for c in entry.get("candidates", [])
                              if isinstance(c, dict) and c.get("candidate_id") == candidate_id)}


@router.post("/api/narrator/strategy", responses=_VOICE_RESPONSES)
async def save_narrator_strategy(request: NarratorStrategyRequest):
    entry, revision, seed_changes = await asyncio.to_thread(
        _mutate_book_voice_entry,
        "NARRATOR",
        lambda current: current.update({"narrator_strategy": request.strategy}),
        request.book_token,
        include_seed_changes=True,
    )
    return {
        "status": "saved",
        "strategy": entry.get("narrator_strategy"),
        "revision": revision,
        "seed_changes": seed_changes,
    }


@router.post("/api/narrator/preview", responses=_VOICE_RESPONSES)
async def preview_narrator(request: NarratorPreviewRequest):
    speaker = await asyncio.to_thread(get_script_narrator_speaker)
    config = await asyncio.to_thread(_get_voice_json_or_default, VOICE_CONFIG_PATH, {})
    _, narrator_entry = get_voice_card_entry(config, speaker)
    narrator = dict(narrator_entry) if isinstance(narrator_entry, dict) else {}
    narrator["narrator_strategy"] = request.strategy
    config["NARRATOR"] = narrator
    resolved = resolve_narrator_voice_config("NARRATOR", config, {
        "focus_speaker": request.focus_speaker,
        "narrator_version": request.narrator_version,
    })
    selected = resolved.get("NARRATOR", {})
    return {"strategy": request.strategy, "focus_speaker": request.focus_speaker,
            "narrator_version": request.narrator_version,
            "selected": {"type": selected.get("type", "custom"),
                          "voice": selected.get("voice"),
                          "adapter_id": selected.get("adapter_id"),
                          "description": selected.get("description", "")}}


@router.post("/api/voices/{speaker}/style_timeline", responses=_VOICE_RESPONSES)
async def add_style_point(speaker: str, request: StylePointRequest):
    """Set the character's style from the chosen line onward, or clear it with an empty style."""
    style = request.character_style.strip()
    display = None
    def add(current, chunks):
        nonlocal display
        request_uid = _request_anchor_uid(request)
        points = _get_stored_timeline(speaker, current, "style_timeline")
        uid_index = build_uid_index(chunks)
        live_uid = request_uid or get_anchor_uid(chunks, request.from_index)
        submitted = {"from_index": request.from_index, "from_uid": request_uid,
                     "character_style": style}
        effective = next((point for point in reversed(points) if isinstance(point, dict)
                          and resolve_timeline_index(point, uid_index) ==
                              uid_index.get(live_uid, request.from_index)), None)
        echo = bool(style) and any(_get_matching_point([effective], {**submitted, "from_uid": candidate},
            "character_style") is not None for candidate in {request_uid, live_uid})
        index, uid = validate_write_anchor(chunks, request.from_index, request_uid, exact=echo)
        if echo:
            raise _NoOpEcho(_with_display_index(points, build_uid_index(chunks)))
        if style and uid is None and chunks is not None:
            uid = _ensure_timeline_uid(chunks[index])
        updated = replace_style_point(points, index, uid, style, uid_index=build_uid_index(chunks))
        display = _with_display_index(updated, build_uid_index(chunks))
        if updated == points:
            raise _NoOpEcho(display)
        current["style_timeline"] = updated
    try:
        entry, _revision = await asyncio.to_thread(
            _mutate_book_voice_entry, speaker, _TimelineMutation(add, request.expected_book_token),
            request.book_token)
    except _NoOpEcho as echo:
        display = echo.points
    except ValueError as exc:
        _refuse_timeline_write_conflict(exc)
    else:
        if display is None:
            display = entry.get("style_timeline", [])
    return {"status": "saved", "speaker": speaker, "style_timeline": display}


@router.get("/api/voices/{speaker}/design_lines", responses=_VOICE_RESPONSES)
async def get_voice_design_lines(speaker: str, version_id: Optional[str] = None, book_token: Optional[str] = None):
    """The speaker's or state's lines for the card design picker, in-range first (#1232)."""
    def read():
        texts = get_speaker_design_texts(speaker, version_id, book_token)
        min_chars, max_chars = get_design_text_range(load_app_config(CONFIG_PATH))
        lines = [{"text": text, "chars": len(text), "in_range": min_chars <= len(text) <= max_chars}
                 for text in texts]
        lines.sort(key=lambda line: not line["in_range"])
        return {"speaker": speaker, "min_chars": min_chars, "max_chars": max_chars, "lines": lines}
    return await asyncio.to_thread(read)


@router.get("/api/voices/{speaker}/state_timeline", responses=_VOICE_RESPONSES)
async def get_voice_state_timeline(speaker: str):
    """The suggested voice timeline for a character whose settled gender/age
    changes (#653). Suggests only: nothing changes audio until it is applied."""
    def get_input_versions(manager):
        """Fence a lock-free filesystem read against book replacement and publication."""
        def stamp(path):
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                return None
            return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        try:
            root = get_admitted_book_root(manager.root_dir)
            if stamp(root / JOURNAL) is not None:
                raise ValueError("Book recovery is pending")
            return tuple(map(stamp, (root, SCRIPT_PATH, VOICE_CONFIG_PATH, manager.chunks_path,
                get_chunk_status_journal_path(manager.chunks_path), root / "state.json")))
        except (OSError, ValueError) as exc:
            _refuse_unverified_timeline_chunks(exc)

    def build():
        manager = _get_book_voice_manager(VOICE_CONFIG_PATH, read_only=True)
        with manager._chunks_lock:
            before = get_input_versions(manager)
            try:
                raw_script = capture_chunk_state_file(SCRIPT_PATH, what="script")
                script = loads_bounded(raw_script, max_depth=SCRIPT_MAX_JSON_DEPTH) if raw_script is not None else None
                if raw_script is not None and (not isinstance(script, list)
                        or any(not isinstance(row, dict) for row in script)):
                    raise ValueError("Invalid active script")
            except (OSError, ValueError, RecursionError) as exc:
                _refuse_unverified_timeline_chunks(exc)
            name = get_script_narrator_speaker(script=script) if speaker == "NARRATOR" else speaker
            _require_script_speaker(name, script=script)
            try:
                voice_config = read_voice_config(VOICE_CONFIG_PATH)
            except InvalidVoiceConfigError as exc:
                _refuse_invalid_timeline_voice_document(exc)
            except VoiceConfigReadError as exc:
                _refuse_timeline_voice_read(exc)
            _validate_timeline_voice_document(voice_config)
            entry = _get_timeline_voice_entry(voice_config, name) or {}
            _validate_editable_timeline_document(voice_config)
            try:
                _validate_voice_changes(name, entry)
            except AppError as exc:
                # This speaker's voice changes are damaged: attach timeline_revision +
                # can_clear so the page can offer Clear via
                # DELETE /api/voices/{speaker}/version_timeline (#3731). That route refuses
                # to clear a damaged card that is saved under another spelling.
                if get_voice_card_entry(voice_config, name)[0] == name:
                    exc.data = {**exc.data, "timeline_revision": _get_version_timeline_revision(entry), "can_clear": True}
                raise
            _require_editable_timelines(voice_config)
            chunks = _get_authoritative_chunks_locked(manager) or []
            applied = _with_display_index(entry.get("version_timeline", []), build_uid_index(chunks))
            if before != get_input_versions(manager):
                _refuse_unverified_timeline_chunks(None)
        result = build_suggestions(script, chunks, voice_config, name, entry, applied)
        result["chunks_revision"] = _get_timeline_chunks_revision(chunks)
        result["timeline_revision"] = _get_version_timeline_revision(entry)
        result["chunk_count"] = len(chunks)
        _validate_timeline_voice_document(result)
        return result

    def build_suggestions(script, chunks, voice_config, name, entry, applied):
        # One pass, exact speaker identity: the same targets every state route
        # and the validator use (C14: "Lee" and "LEE" are different people).
        try:
            state_targets = get_persona_state_targets(script)
        except ValueError as exc:
            _refuse_unverified_timeline_chunks(exc)
        targets = state_targets.get(name.strip(), [])
        targets_by_entry = {index: target for target in targets
                            for index in target.get("from_entries", [target["from_entry"]])}
        if not targets_by_entry:
            return {"speaker": speaker, "states": [], "applied": applied}
        strict_mapping = get_persona_state_chunk_indices(script, chunks, name, state_targets=state_targets)
        try:
            candidates = get_state_voice_candidates()
        except (OSError, ValueError) as exc:
            _refuse_timeline_voice_read(exc)
        users = get_adapter_users(voice_config, candidates)
        # Positional mapping applies to every source, including manual/library
        # versions; repeated text cannot identify a state boundary safely.
        out = []
        for index, target in sorted(targets_by_entry.items()):
            state = {key: target[key] for key in ("gender", "age_group", "voice_channel") if key in target}
            state["from_entry"] = index
            line = script[index]
            has_generated = target and target["version_id"] in (entry.get("versions") or {})
            chunk_index = strict_mapping.get(state["from_entry"])
            sources = get_state_voice_sources(state, name, entry, candidates, users)
            sources["versions"] = [version for version in sources["versions"]
                if "persona_state" not in entry["versions"][version["version_id"]]
                or (target and version["version_id"] == target["version_id"]
                    and is_state_version_current(entry["versions"][version["version_id"]], target))]
            sources["offer_generate"] = not any(sources[key] for key in ("versions", "library_unused", "library_used"))
            if has_generated:
                sources["versions"].sort(key=lambda version: version["version_id"] != target["version_id"])
            reveal = (index == target["from_entry"] and target["possible_gender_reveal"]
                      if "voice_channel" in target else bool(out and is_possible_gender_reveal(out[-1], state)))
            out.append({**state, "possible_gender_reveal": reveal,
                        "from_index": chunk_index,
                        "uid": get_anchor_uid(chunks, chunk_index) if chunk_index is not None else None,
                        "chapter": get_chapter_label(script, state["from_entry"]),
                        "line": (line.get("text") or "")[:120],
                        "sources": sources, "state_version": target["version_id"] if target else None})
        return {"speaker": speaker, "states": out, "applied": applied,
                "chunks_built": bool(chunks)}
    return await asyncio.to_thread(build)


@router.post("/api/voices/{speaker}/version_timeline", responses=_VOICE_RESPONSES)
async def save_version_timeline(speaker: str, request: VersionTimelineRequest):
    """Apply a character's voice timeline. Every version must exist.

    An empty list for an unconfigured speaker is a no-op when
    expected_timeline_revision matches the State snapshot. Without that
    revision the request returns 422. A stale revision returns 409.
    """
    def save(current, chunks):
        if (request.expected_chunks_revision is not None
                and request.expected_chunks_revision != _get_timeline_chunks_revision(chunks or [])):
            _refuse_timeline_write_conflict()
        stored = _get_replayable_version_timeline(speaker, current)
        if (request.expected_timeline_revision is not None
                and request.expected_timeline_revision != _get_version_timeline_revision(current)):
            _refuse_timeline_write_conflict()
        if request.points is None:
            if "version_timeline" in current and current["version_timeline"] is None:
                raise _NoOpEcho(None)
            _refuse_timeline_write_conflict()
        _require_version_timeline_capacity(request.points, stored)
        available = _SavedTimelinePoints(stored, "version_timeline")
        submissions = [
            (point.model_dump(exclude_unset=True), _request_anchor_uid(point),
             not ((point.model_extra or {}).keys() - {"from_uid", *TIMELINE_VIEW_FIELDS}))
            if point is not None else (None, None, False)
            for point in request.points]
        matches = available.match(submissions)
        _require_version_timeline_capacity(request.points, stored, new=sum(
            point is not None and match is None for point, match in zip(request.points, matches)))
        records = []
        for (submitted, request_uid, _), exact in zip(submissions, matches):
            if submitted is None or exact is not None:
                entry = exact
            else:
                index, uid = validate_write_anchor(chunks, get_style_timeline_index(submitted), request_uid)
                previous = available.take_replacement(submitted, request_uid)
                entry = {**_get_storable_timeline_fields(previous or {}),
                         **_get_storable_timeline_fields(submitted),
                         "version_id": submitted.get("version_id"), "from_index": index}
                if uid is None and chunks is not None and 0 <= index < len(chunks):
                    uid = _ensure_timeline_uid(chunks[index])
                if uid:
                    entry["from_uid"] = uid
            records.append(entry)
        if records == stored and get_snapshot_digest(records) == get_snapshot_digest(stored):
            raise _NoOpEcho(current.get("version_timeline", []))
        if not stored:
            uid_index = build_uid_index(chunks)
            ordered = iter(sorted((point for point in records if point is not None),
                                  key=lambda point: resolve_timeline_index(point, uid_index)))
            records = [next(ordered) if point is not None else None for point in records]
        get_validated_voice_changes(speaker, current, {**current, "version_timeline": records},
                                    check_timeline=True, timeline_chunks=chunks or [])
        current["version_timeline"] = records
    replay_unconfigured = request.points == [] and request.expected_timeline_revision is not None
    try:
        entry, _revision = await asyncio.to_thread(
            _mutate_book_voice_entry, speaker,
            _TimelineMutation(save, replay_unconfigured=replay_unconfigured), request.book_token)
    except _NoOpEcho as echo:
        return {"status": "saved", "speaker": speaker, "version_timeline": echo.points}
    except ValueError as exc:
        _refuse_timeline_write_conflict(exc)
    return {"status": "saved", "speaker": speaker, "version_timeline": entry.get("version_timeline", [])}


@router.delete("/api/voices/{speaker}/version_timeline", responses=_VOICE_RESPONSES)
async def clear_version_timeline(
        speaker: str,
        expected_timeline_revision: Annotated[str, Query(
            pattern=BOOK_TOKEN_PATTERN, description="Current timeline_revision from the State snapshot.")],
        book_token: Optional[str] = None):
    """Clear a voice timeline using the required timeline revision from the State snapshot."""
    def clear(current, chunks):
        if expected_timeline_revision != _get_version_timeline_revision(current):
            _refuse_timeline_write_conflict()
        # A damaged style_timeline is cleared too, because no other control can repair one (#3950).
        damaged_style = _is_damaged_timeline(current, "style_timeline")
        if "version_timeline" not in current and not damaged_style:
            raise _NoOpEcho()
        current.pop("version_timeline", None)
        if damaged_style:
            current.pop("style_timeline")
    backup_holder = {}
    try:
        await asyncio.to_thread(
            _mutate_book_voice_entry, speaker,
            _TimelineMutation(clear, clear_damaged_version_timeline=True), book_token,
            backup_holder=backup_holder)
    except _NoOpEcho:
        pass
    response = {"status": "cleared", "speaker": speaker}
    if backup_holder.get("path"):
        response["backup"] = os.path.basename(backup_holder["path"])
    return response


@router.post("/api/voices/{speaker}/delivery_lines", responses=_VOICE_RESPONSES)
async def save_delivery_lines(speaker: str, request: DeliveryLinesRequest):
    """Assign a clone voice's delivery clip to lines, or clear lines (clip null).

    Clear a deleted line by sending its stored from_uid with clip null.
    A keyword match on Delivery only suggests; this stored choice decides.
    Lines whose clip cannot be used are refused by generation, by name.
    """
    def save(current, chunks):
        if (request.expected_chunks_revision is not None
                and request.expected_chunks_revision != _get_timeline_chunks_revision(chunks or [])):
            _refuse_timeline_write_conflict()
        stored = _get_stored_delivery_lines(current)
        uid_index = build_uid_index(chunks)
        lines = list(stored)
        for item in request.lines:
            requested_uid = _request_anchor_uid(item)
            if (item.clip is None and requested_uid and chunks is not None and requested_uid not in uid_index):
                # A deleted line may share its former index with a live assignment.
                validate_write_anchor(chunks, item.from_index, requested_uid, exact=True)
                kept = [point for point in lines if point.get("from_uid") != requested_uid
                        or not is_orphaned_delivery_line(point, uid_index, chunks)]
                if len(kept) == len(lines):
                    _refuse_timeline_write_conflict()
                lines = kept
                continue
            index, uid = validate_write_anchor(chunks, item.from_index, requested_uid)
            if uid is None and chunks is not None and 0 <= index < len(chunks):
                uid = _ensure_timeline_uid(chunks[index])
            # An assignment whose line is gone matches no index and stays stored:
            # undoing the deletion restores the uid, and with it the clip.
            lines = [point for point in lines if get_delivery_line_index(point, uid_index) != index]
            if item.clip is not None:
                lines.append({**({"from_uid": uid} if uid else {}), "from_index": index, "clip": item.clip})
        if len(lines) > max(MAX_DELIVERY_LINES, len(stored)):
            raise AppError(422, f"A voice can have up to {MAX_DELIVERY_LINES} delivery clip lines.",
                           key="error.voice.delivery_lines_limit", values={"limit": MAX_DELIVERY_LINES})
        if lines:
            current["delivery_lines"] = lines
        else:
            current.pop("delivery_lines", None)
    try:
        entry, _revision = await asyncio.to_thread(
            _mutate_book_voice_entry, speaker, _TimelineMutation(save), request.book_token)
    except ValueError as exc:
        _refuse_timeline_write_conflict(exc)
    return {"status": "saved", "speaker": speaker, "delivery_lines": entry.get("delivery_lines", [])}


@router.post("/api/voices/{speaker}/delivery_clips/{clip}", responses=_VOICE_RESPONSES)
async def register_delivery_clip(speaker: str, clip: DeliveryClipName, request: DeliveryClipRequest):
    """Register an existing clip file for a clone voice (or one of its versions).

    The record binds the clip to the voice's current neutral reference by path
    and bytes, so a later reference change makes generation refuse its lines.
    """
    return await asyncio.to_thread(_bind_delivery_clip, speaker, clip, request, request.ref_audio,
                                   request.ref_text)


@router.post("/api/voices/{speaker}/delivery_clips/{clip}/preview", responses=_VOICE_RESPONSES)
async def preview_delivery_clip(speaker: str, clip: DeliveryClipName, request: DeliveryClipDesignRequest):
    """Render a delivery clip from the voice's own design, through the Designer's preview worker.

    The worker holds the ``voice_design`` GPU claim, so the global GPU lock and
    ``process_state["voice_design"]`` apply. The preview is not bound to anything.
    """
    from routers.voice_design import VoiceDesignPreviewRequest, _generate_voice_design_preview
    design = await asyncio.to_thread(_get_delivery_design, speaker, clip, request)
    row = design.row
    result = await run_claimed_task_worker("voice_design", _generate_voice_design_preview, VoiceDesignPreviewRequest(
        description=design.description, sample_text=row["sample_text"], language=row.get("language"),
        seed=row["seed"]))
    return {"audio_url": result["audio_url"], "preview_file": result["audio_url"].rsplit("/", 1)[-1],
            "description": design.description, "seed": row["seed"], "language": result["language"],
            "clip": clip}


@router.post("/api/voices/{speaker}/delivery_clips/{clip}/freeze", responses=_VOICE_RESPONSES)
async def freeze_delivery_clip(speaker: str, clip: DeliveryClipName, request: DeliveryClipFreezeRequest):
    """Keep a delivery preview as this voice's clip. CPU only.

    Publishes the preview's file, catalogues it on the Designer row, and
    binds it to the voice or version.
    """
    with translate_voice_storage_errors():
        return await asyncio.to_thread(_freeze_delivery_clip, speaker, clip, request)


@router.delete("/api/voices/{speaker}/delivery_clips/{clip}", responses=_VOICE_RESPONSES)
async def delete_delivery_clip(speaker: str, clip: DeliveryClipName,
                               book_token: str = Query(pattern=r"^[0-9a-f]{64}$"),
                               version_id: Optional[str] = Query(default=None, min_length=1, max_length=80),
                               clear_lines: bool = False):
    """Unbind a clip from a voice or version. Never deletes a file.

    Lines still using it refuse the delete with their count unless
    ``clear_lines`` removes those assignments in the same write. Deleting a
    state version's last clip makes that state read its base voice's clips, so
    ``fallback_lines`` lists the state's other assigned lines that generation
    will now render from a base voice clip, and ``refusing_lines`` those it
    still refuses, such as a base clip made for another neutral than the
    state's. Those lines refused before the delete (the state had only this
    clip), so they do not block it. Both lists are sorted.
    """
    from delivery_clips import _get_line_assignments, _get_timed_config, get_delivery_clip_problems
    cleared = []
    fallback = []
    refusing = []
    def remove(current, chunks):
        target, _voice = _get_delivery_clip_target(speaker, current, version_id)
        clips = target.get("delivery_clips")
        if not isinstance(clips, dict) or clip not in clips:
            raise AppError(404, "This voice has no such delivery clip.", key="error.voice.delivery_clip_not_found")
        stored = _get_stored_delivery_lines(current)
        uid_index = build_uid_index(chunks)
        timed = _get_timed_config({speaker: current}, uid_index)[speaker]
        assignments = _get_line_assignments(stored, uid_index)
        users = get_clip_record_users(timed, assignments, clip, version_id)
        if users and not clear_lines:
            count = len(users)
            raise AppError(409, f"Lines using this delivery clip: {count}. Remove the clip together with those "
                                "lines' assignments, or keep it.",
                           key="error.voice.delivery_clip_in_use", values={"count": count})
        cleared.extend(users)
        kept = [point for point in stored if get_delivery_line_index(point, uid_index) not in users]
        if kept:
            current["delivery_lines"] = kept
        else:
            current.pop("delivery_lines", None)
        remaining = {name: record for name, record in clips.items() if name != clip}
        moved = []
        if version_id is not None and not remaining:  # before the pop: ``timed`` shares the version dict
            moved = sorted(index for name in set(assignments.values()) - {clip}
                           for index in get_clip_record_users(timed, assignments, name, version_id))
        if remaining:
            target["delivery_clips"] = remaining
        else:
            target.pop("delivery_clips")
        if moved:
            # Generation's own refusal check decides, on the config this write saves (Rule 15).
            problems = get_delivery_clip_problems({**read_voice_config(VOICE_CONFIG_PATH), speaker: current},
                                                  chunks, moved)
            for index in moved:
                refused = any(problem["speaker"] == speaker for problem in problems.get(index, ()))
                (refusing if refused else fallback).append(index)
    try:
        entry, revision = await asyncio.to_thread(
            _mutate_book_voice_entry, speaker, _TimelineMutation(remove), book_token)
    except ValueError as exc:
        _refuse_timeline_write_conflict(exc)
    target = entry if version_id is None else entry["versions"][version_id]
    return {"status": "deleted", "speaker": speaker, "clip": clip,
            "delivery_clips": target.get("delivery_clips", {}), "cleared_lines": len(cleared),
            "fallback_lines": fallback, "refusing_lines": refusing, "revision": revision}


@router.delete("/api/voices/{speaker}/style_timeline/{from_index}", responses=_VOICE_RESPONSES)
async def remove_style_point(speaker: str, from_index: int = Path(ge=0, le=2**53 - 1), from_uid: Optional[str] = None,
                             book_token: Optional[str] = None, legacy_only: bool = False,
                             delete_key: str | None = None):
    """Remove a style change by live index or by its exact saved badge identity."""
    try:
        uid = normalize_anchor_uid(from_uid)
    except ValueError as exc:
        _refuse_invalid_timeline_uid(exc)
    display = None
    def remove(current, chunks):
        nonlocal display
        points = _get_stored_timeline(speaker, current, "style_timeline")
        uid_index = build_uid_index(chunks)
        current_uid = get_anchor_uid(chunks, from_index) if uid is None and not legacy_only else None
        if current_uid not in uid_index:
            current_uid = None
        if delete_key is not None:
            revision = get_snapshot_digest(points)
            selected = next((i for i, point in enumerate(points) if isinstance(point, dict)
                             and delete_key == f"{revision}:{i}"
                             and point.get("from_uid") == uid
                             and get_style_timeline_index(point) == from_index), None)
            if selected is None:
                _refuse_timeline_write_conflict()
            kept = points[:selected] + points[selected + 1:]
        else:
            targeted = [point for point in points if isinstance(point, dict)
                        and point.get("from_uid") == uid
                        and get_style_timeline_index(point) == from_index]
            if (len(targeted) > 1 and (legacy_only or uid is not None
                    or len({json.dumps(point.get("from_index", 0)) for point in targeted}) > 1)):
                _refuse_timeline_write_conflict()
            kept = delete_style_points(points, from_index, uid, current_uid=current_uid)
        display = _with_display_index(kept, uid_index)
        if kept == points:
            raise _NoOpEcho(display)
        current["style_timeline"] = kept
    try:
        entry, _revision = await asyncio.to_thread(
            _mutate_book_voice_entry, speaker, _TimelineMutation(remove), book_token)
    except _NoOpEcho as echo:
        display = echo.points
    else:
        if display is None:
            display = entry.get("style_timeline", [])
    return {"status": "saved", "speaker": speaker, "style_timeline": display}


@router.post("/api/voices/{speaker}/approval", responses=_VOICE_RESPONSES)
async def set_voice_approval(speaker: str, request: VoiceApprovalRequest):
    """Set persona and voice approval independently for a character."""
    await asyncio.to_thread(_require_script_speaker, speaker)
    if request.persona_status is None and request.voice_status is None:
        raise HTTPException(status_code=422, detail="At least one approval status is required")
    def update_status(current):
        if request.persona_status is not None:
            current["persona_status"] = request.persona_status
        if request.voice_status is not None:
            current["voice_status"] = request.voice_status
    entry = await asyncio.to_thread(_mutate_voice_target, speaker, update_status, request.version_id, request.book_token)
    return {"status": "saved", "speaker": speaker,
            "persona_status": entry.get("persona_status"),
            "voice_status": entry.get("voice_status")}


@router.post("/api/voices/{speaker}/persona-voice-audit", responses=_VOICE_RESPONSES)
async def update_persona_voice_audit(speaker: str, request: PersonaVoiceAuditRequest):
    """Allow a user to correct the provenance note for an assignment."""
    await asyncio.to_thread(_require_script_speaker, speaker)
    audit = {key: value.strip() for key, value in request.model_dump().items()
             if key not in VoiceTargetScope.model_fields and value is not None and value.strip()}
    if not audit:
        raise HTTPException(status_code=422, detail="At least one audit field is required")
    def update_audit(current):
        note = {**(current.get("persona_voice_audit") or {}), **audit}
        # The saved copy of this voice gets the note too, so it comes back with the voice.
        saved = current["candidates"] if isinstance(current.get("candidates"), list) else []
        for item in [item for item in saved if isinstance(item, dict) and is_same_voice(item, current)]:
            item["persona_voice_audit"] = dict(note)
        current["persona_voice_audit"] = note
    entry = await asyncio.to_thread(_mutate_voice_target, speaker, update_audit, request.version_id, request.book_token)
    return {"status": "saved", "speaker": speaker,
            "persona_voice_audit": entry.get("persona_voice_audit", {})}


@router.post("/api/generate_personas", responses=_VOICE_RESPONSES)
async def generate_personas(background_tasks: BackgroundTasks, request: GeneratePersonasRequest = GeneratePersonasRequest()):
    """Generate LLM-derived voice persona descriptions and VoiceDesign previews.

    This runs `app/generate_personas.py` which:
    - reads `annotated_script.json`,
    - asks the configured LLM to produce a short `description` and `ref_text` for each character,
    - uses the VoiceDesign model to synthesize a preview and saves it,
    - updates `voice_config.json` with a clone-style reference for each character.

    An advanced run can also do one part at a time (`stage`, #4307): `personas` and `descriptions`
    save their results without changing a voice, and `voices` makes the voices from those results.
    """
    await asyncio.to_thread(_require_script_speaker, request.speaker)
    if request.stage != "all" and (not (request.advanced or request.state_version)
                                   or request.ref_text is not None or request.age_group):
        raise AppError(422, "A separate persona part needs the advanced option, without a chosen line or an age group",
                       key="error.voice.persona_part_needs_advanced")
    if request.design_count is not None and request.ref_text is None:
        raise HTTPException(status_code=422, detail="A design count needs a chosen line")
    if request.ref_text is not None:
        await asyncio.to_thread(require_chosen_design_line, request)
    if request.state_version:
        if not request.speaker or request.age_group or not request.book_token:
            raise HTTPException(status_code=422, detail="State regeneration requires a speaker and book token, without an age override")
        await asyncio.to_thread(require_current_state_target, request.speaker, request.state_version, request.book_token)
    await asyncio.to_thread(_refuse_split_persona_run, request)
    check_global_gpu_lock("persona")

    command = [sys.executable, "-u", "generate_personas.py",
               "--context-lines", str(request.context_lines)]
    if request.speaker:
        command.extend(["--speaker", request.speaker])   # exact: names may contain commas
    if request.age_group:
        command.extend(["--age-group", request.age_group])
    if request.state_version:
        command.extend(["--state-version", request.state_version, "--book-token", request.book_token])
    if (request.advanced or request.state_version) and request.ref_text is None:
        batch_size = max(1, min(int(request.batch_size or 40), 200))
        command.extend(["--advanced", "--batch-size", str(batch_size)])
    if request.stage != "all":
        command.extend(["--stage", request.stage])
    if request.new_only:
        command.append("--new-only")
    if request.ref_text is not None:
        # One argv element, so a line starting with "-" is never read as an option.
        command.append("--ref-text=" + request.ref_text)
        if (request.design_count or 1) > 1:
            command.extend(["--design-count", str(request.design_count)])
    # Claim the GPU task before unloading the TTS engine; claim_gpu_task
    # resets process_state["persona"]["cancel"] atomically under _gpu_lock (#4082).
    claim_id = schedule_claimed_background_task(background_tasks, "persona", run_process, command, "persona")
    persona_state: dict[str, Any] = process_state["persona"]
    had_manual_flag = "accepts_manual_requests" in persona_state
    prior_manual_flag = persona_state.get("accepts_manual_requests")
    had_stage = "stage" in persona_state
    prior_stage = persona_state.get("stage")
    try:
        # Chosen-line design and the voices of saved descriptions skip the LLM, including any unrelated manual request.
        persona_state["accepts_manual_requests"] = request.ref_text is None and request.stage != "voices"
        persona_state["stage"] = request.stage  # a reloaded page shows the part that runs
        # Unload TTS engine to free GPU for the subprocess
        if project_manager.engine is not None:
            logger.info("Unloading TTS engine for persona generation...")
            project_manager.engine = None
            gc.collect()
    except BaseException:
        if isinstance(claim_id, str) and release_gpu_task_claim("persona", claim_id, pending_only=True):
            if had_manual_flag:
                persona_state["accepts_manual_requests"] = prior_manual_flag
            else:
                persona_state.pop("accepts_manual_requests", None)
            if had_stage:
                persona_state["stage"] = prior_stage
            else:
                persona_state.pop("stage", None)
        raise
    return {"status": "started", "advanced": bool((request.advanced or request.state_version) and request.ref_text is None)}


@router.get("/api/persona/steps", responses=_VOICE_RESPONSES)
async def get_persona_steps():
    """List the personas and voice descriptions that the separate persona parts saved for the active book."""
    return await asyncio.to_thread(get_persona_steps_view)


@router.post("/api/persona/steps", responses=_VOICE_RESPONSES)
async def save_persona_step(request: PersonaDescriptionRequest):
    """Save an edited voice description, which the voices part of an advanced persona run then uses."""
    await asyncio.to_thread(save_persona_description, request)
    return {"status": "saved", "speaker": request.speaker, "version_id": request.version_id}


@router.post("/api/cancel_persona")
async def cancel_persona():
    persona_state: dict[str, Any] = process_state["persona"]
    if not persona_state["running"]:
        return {"status": "idle"}

    if not set_running_task_flag(persona_state, "cancel"):
        return {"status": "idle"}
    persona_state["logs"].append("[CANCEL] Cancellation requested")

    proc = persona_state.get("process")
    if proc and proc.poll() is None:
        try:
            _send_signal_tree(proc, signal.SIGTERM)
        except (ProcessLookupError, OSError) as e:
            logger.warning(f"Failed to terminate persona process cleanly: {e}")

    return {"status": "cancelling"}


@router.post("/api/persona/recover", responses=_VOICE_RESPONSES)
async def recover_persona(background_tasks: BackgroundTasks, request: PersonaRecoveryRequest):
    """Validate and save one externally generated persona without rerunning the batch."""
    description, ref_text = _validate_persona_recovery(request.persona_json)

    if request.resume:
        check_global_gpu_lock("persona")

    if not os.path.exists(SCRIPT_PATH):
        raise HTTPException(status_code=422, detail="Generate or open an active script before recovery")
    data_dir = os.path.dirname(SCRIPT_PATH)

    def check_book():
        # Snapshot, parse and state lookup are blocking: off the event loop (C31).
        with translate_voice_storage_errors(book=True), ExitStack() as locks:
            # Keep script read errors on the persona 503 path after book admission.
            with translate_book_storage_errors():
                locks.enter_context(ensure_book_state(data_dir))
            snapshot = get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False)
            token = get_book_snapshot_token(snapshot)
            script = _read_voice_json(SCRIPT_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH)
            if not isinstance(script, list):
                raise ValueError("active script must be a JSON array")
            speakers = {get_script_speaker(entry) for entry in script}
            if request.speaker not in speakers:
                raise HTTPException(status_code=422, detail="Speaker is not present in the active script")
            if request.state_version:
                require_current_state_target(request.speaker, request.state_version, request.book_token,
                                             script=script, snapshot_token=token)
            return token

    try:
        book_token = await asyncio.to_thread(check_book)
    except HTTPException:
        raise
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("Could not read the active script for persona recovery")
        status = 409 if isinstance(exc.__cause__, (JSONDepthError, RecursionError)) else 503
        raise AppError(status, "The active script is unavailable. Check the server log and try again.",
                       key="error.voice.persona_script_unavailable") from exc

    def _save():
        with translate_book_storage_errors(), ensure_book_state(data_dir):
            current = get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False)
            if get_book_snapshot_token(current) != book_token:
                raise HTTPException(status_code=409, detail="Active book changed; recover this persona again for the current book")
            def update(current_config):
                config = copy.deepcopy(current_config)
                # Same canonical-null/malformed-entry seam as the shared
                # mutator: explicit null is unconfigured (clear 422, no
                # crash/fabrication); absent keys keep create-{} behavior.
                _stored_key, _stored_base = get_voice_card_entry(config, request.speaker)
                if request.speaker in config and _stored_base is None:
                    raise HTTPException(status_code=422, detail=(
                        f"Speaker '{request.speaker}' has no voice configured; "
                        "assign a voice before recovering a persona for it."))
                if _stored_base is not None and not isinstance(_stored_base, dict):
                    raise HTTPException(status_code=422, detail=(
                        f"Speaker '{request.speaker}' has a malformed voice entry (not an object). "
                        "Restore the saved voice configuration before continuing."))
                if request.speaker in config:
                    base = config[request.speaker]
                elif _stored_key is not None:
                    base = get_card_with_shared_versions(get_speaking_card(_stored_key, config))
                else:
                    base = {}
                _require_versions_dict(request.speaker, base)
                before = copy.deepcopy(base)
                if request.state_version:
                    target = get_current_persona_state(request.speaker, request.state_version)
                    entry = copy.deepcopy(_require_versions_dict(request.speaker, base).get(request.state_version) or {})
                    entry.update(get_state_version_identity(target))
                    entry["persona_status"] = "generated"
                else:
                    entry = base
                entry.update({"description": description, "character_style": description,
                              "ref_text": ref_text})
                if not entry.get("type"):
                    entry["type"] = "design"
                if request.state_version:
                    _recovered_versions = _require_versions_dict(request.speaker, base)
                    _recovered_versions[request.state_version] = entry
                    base["versions"] = _recovered_versions
                get_validated_voice_changes(request.speaker, before, base,
                                            trusted_states={request.state_version} if request.state_version else ())
                config[request.speaker] = base
                return config
            _apply_book_voice_update(update)

    if request.resume:
        await asyncio.to_thread(_refuse_split_persona_run, GeneratePersonasRequest(speaker=request.speaker), is_resume=True)
    claim_id = reserve_background_task("persona") if request.resume else None
    try:
        await asyncio.to_thread(_save)
        if request.resume:
            command = [sys.executable, "-u", "generate_personas.py", "--speaker", request.speaker,
                       "--recovered-speaker", request.speaker]
            if request.state_version:
                command.extend(["--advanced", "--state-version", request.state_version,
                                "--book-token", book_token])
            register_claimed_background_task(background_tasks, "persona", claim_id, run_process, command, "persona")
            persona_state: dict[str, Any] = process_state["persona"]
            persona_state["accepts_manual_requests"] = True
            persona_state["stage"] = "all"
    except BaseException:
        if claim_id is not None:
            release_gpu_task_claim("persona", claim_id, pending_only=True)
        raise
    return {"status": "resuming" if request.resume else "saved", "speaker": request.speaker}


@router.post("/api/save_voice_config", responses=_VOICE_RESPONSES)
async def save_voice_config(config_data: Dict[str, Optional[VoiceConfigItem]],
                            revision: Optional[str] = None, book_token: Optional[str] = None):
    """Accept legacy raw maps only with explicitly supplied snapshot query guards."""
    if not revision or not book_token:
        raise HTTPException(status_code=409, detail=(
            "Legacy voice saves require revision and book_token query parameters from "
            "/api/voice_config/snapshot; migrate to /api/voice_config/save with those guards."))
    try:
        await asyncio.to_thread(_apply_voice_save, config_data, revision, book_token)
    except VoiceConfigConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "saved"}


@router.get("/api/voice_config/snapshot")
async def get_guarded_voice_snapshot():
    with translate_voice_storage_errors(book=True):
        return await asyncio.to_thread(_ensure_voice_snapshot)


@router.post("/api/voice_config/save", responses=_VOICE_RESPONSES)
async def save_guarded_voice_config(request: GuardedVoiceSaveRequest):
    try:
        return await asyncio.to_thread(_apply_voice_save, request.voices,
                                       request.revision, request.book_token)
    except VoiceConfigConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/voice_config/single-voice-preview", responses=_VOICE_RESPONSES)
async def preview_single_voice(request: SingleVoicePreviewRequest):
    try:
        with translate_voice_storage_errors(book=True):
            return await asyncio.to_thread(_ensure_single_voice_preview, request)
    except VoiceConfigConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        # Corrupt script/voice JSON or book state (JSONDecodeError and
        # UnicodeDecodeError both subclass ValueError) is a clear refusal,
        # never an unhandled 500 (#1724 C004). Deep stored script JSON
        # is converted to ValueError at the narrow parse seam inside
        # _ensure_single_voice_preview; a RecursionError elsewhere
        # (e.g. in the proposal builder) is a programmer failure and
        # propagates instead of being masked as corrupt data.
        raise HTTPException(status_code=400, detail=(
            "Active book data is corrupt and cannot be previewed. "
            "Restore the book state or reload the script, then preview again.")) from exc
    except OSError as exc:
        # Filesystem admission/read failures (lock, state, voice files) are
        # honest 409 refusals matching the source-preview sibling, never
        # an unhandled 500. Narrow: only this preview route's read seam.
        raise HTTPException(status_code=409, detail=(
            "Active book could not be verified while previewing. "
            "Restore the book state or try again.")) from exc


@router.post("/api/voice_config/seed_unseeded")
async def apply_voice_seed_repair(request: VoiceSeedRepairRequest):
    try:
        return await asyncio.to_thread(_apply_voice_seed_repair, request)
    except VoiceConfigConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/suggest_voices")
async def suggest_voices(request: SuggestVoicesRequest = SuggestVoicesRequest()):
    """Suggest the best-matching downloaded LoRA voice for each character based on
    the character's dialogue + persona, ranked by the configured LLM (heuristic fallback).

    Offloaded to threadpool via asyncio.to_thread to avoid blocking the event loop."""
    # Reserve the GPU slot for the duration of the (local-LLM) suggestion so it
    # can't run concurrently with TTS/review and trigger a VRAM OOM. The worker
    # releases ownership after completion even if the HTTP request is cancelled.
    return await run_claimed_task_worker("voices", _suggest_voices_impl, request)


@router.post("/api/suggest_voices/apply")
async def apply_voice_suggestion(request: VoiceSuggestionApplyRequest):
    return await asyncio.to_thread(
        _apply_voice_suggestions, {request.character: request.suggestion},
        (request.cast or "").strip() or None, request.clear_overrides)


@router.post("/api/suggest_voices/apply_bulk")
async def apply_voice_suggestions_bulk(request: VoiceSuggestionApplyBulkRequest):
    return await asyncio.to_thread(
        _apply_voice_suggestions, request.suggestions,
        (request.cast or "").strip() or None, request.clear_overrides)
