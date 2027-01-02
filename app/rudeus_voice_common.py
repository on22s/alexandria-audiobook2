"""Shared logger, read/admission helpers, and speaker/persona lookups for voice routes (#4261)."""

import copy
import logging
import os
import re
from typing import NoReturn
from json_depth import (
    JSONDepthError,
    SCRIPT_MAX_JSON_DEPTH,
    STATE_MAX_JSON_DEPTH,
    is_json_depth_exceeded,
    load_bounded,
    loads_bounded,
)
from book_state_transaction import ensure_book_state, get_book_snapshot, get_book_snapshot_token
from fastapi import HTTPException
from project import ProjectManager
from core import (
    AppError,
    CHUNKS_PATH,
    DESIGNED_VOICES_DIR,
    LORA_MODELS_DIR,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    _warn_corrupted_json,
    is_task_running,
    project_manager,
)
from voice_storage import translate_book_storage_errors, translate_voice_storage_errors
from voice_manifest import get_resolved_adapter_id_mapping, validate_adapter_name
from tts import get_voice_alias, get_voice_config_for_version, voice_category
from replaced_voice_lines import get_voice_card_entry
from speaker_traits import (
    find_state_target,
    get_entry_speaker,
    get_persona_state_targets,
    get_state_spoken_lines,
)
from json_metadata import safe_load_json
from generate_personas import get_run_targets, get_selected_speakers
from elinalise_failed_previews import get_run_voices
from elinalise_persona_parts import PersonaSteps, get_targets_without_input
from persona_validation import get_selectable_design_texts
from voice_collisions import get_timed_voices, require_one_voice_per_person
from voice_candidates import get_entry_with_current_candidate, has_voice_to_save

from rudeus_voice_schemas import GeneratePersonasRequest, get_validated_adapter_generation


logger = logging.getLogger("AlexandriaUI")


def _get_book_voice_manager(config_path, *, read_only=False):
    root = os.path.dirname(config_path)
    chunks_path = CHUNKS_PATH if os.path.dirname(CHUNKS_PATH) == root else os.path.join(root, "chunks.json")
    manager = (project_manager if project_manager.chunks_path == chunks_path else
               ProjectManager(root, create_audio_dir=not read_only))
    if manager is not project_manager:
        manager.chunks_path = chunks_path
        manager.voice_config_path = config_path
    return manager


def _require_book_token(root, book_token):
    """The one voice-write book check; the caller holds ensure_book_state(root)."""
    if book_token is not None:
        snapshot = get_book_snapshot(root, allow_missing_script=True, include_voices=False)
        if snapshot["script_bytes"] is None:
            _refuse_no_active_script()
        if get_book_snapshot_token(snapshot) != book_token:
            raise AppError(409, 'Active book changed; reload voices before saving', key='safety.voice.book_changed_before_save')


def _get_voice_json_or_default(path, default):
    """Keep optional voice and script reads on the malformed JSON fallback."""
    try:
        limit = SCRIPT_MAX_JSON_DEPTH if isinstance(default, list) else STATE_MAX_JSON_DEPTH
        return safe_load_json(path, default=default, raise_on_recursion=True, max_depth=limit)
    except RecursionError as exc:
        _warn_corrupted_json("JSON", path, "using default", exc)
        return default


def _get_validated_persona_state_targets(script):
    """Map invalid script voice channels or continuity snapshots to HTTP 409."""
    try:
        return get_persona_state_targets(script)
    except ValueError as exc:
        from rudeus_voice_timeline import _refuse_unverified_timeline_chunks
        _refuse_unverified_timeline_chunks(exc)


def get_current_persona_state(speaker, version_id, script=None):
    """-> the current target, or 409. Pass `script` when it is already parsed (C32)."""
    if speaker == "NARRATOR":
        speaker = get_script_narrator_speaker()
    if script is None:
        script = _get_voice_json_or_default(SCRIPT_PATH, [])
    target = find_state_target(_get_validated_persona_state_targets(script), speaker, version_id)
    if target is None:
        raise HTTPException(status_code=409, detail="Character state changed; reload voices")
    return target


STATE_VERSION_ID = re.compile(r"state_[0-9a-f]{24}")


def require_current_state_target(speaker, version_id, book_token, *, script=None, snapshot_token=None):
    """The one guard for every state request (generate, recover, suggest):
    the client is showing the active book, and the state still exists.
    -> the current target (#1040 review C28). Blocking: call from a thread."""
    if not book_token:
        raise HTTPException(status_code=409, detail="State actions require the current book token")
    if snapshot_token is None:
        data_dir = os.path.dirname(SCRIPT_PATH)
        with translate_book_storage_errors(), ensure_book_state(data_dir):
            snapshot_token = get_book_snapshot_token(
                get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False))
    if snapshot_token != book_token:
        raise AppError(409, 'Active book changed; reload voices', key='safety.voice.book_changed')
    return get_current_persona_state(speaker, version_id, script=script)


def _require_versions_dict(speaker, entry):
    """The one shared versions-container policy for every mutation seam.

    Canonical null/absent means no saved versions (existing empty
    semantics, returned as {}); a present non-object container is
    malformed data and refuses with an actionable HTTPException 400
    BEFORE any mutator consumes it or any write/invalidation happens.
    Legitimate dict histories pass through untouched (never healed).
    """
    versions = entry.get("versions") if isinstance(entry, dict) else None
    if versions is None:
        return {}
    if not isinstance(versions, dict):
        raise HTTPException(status_code=400, detail=(
            f"Speaker '{speaker}' has malformed voice versions (not an object); "
            "restore the saved voice configuration before continuing."))
    return versions


def _get_lora_adapter_id(config, *, status_code=422):
    """Validate the identifier consumed by an effective voice configuration."""
    if voice_category(config) != "lora":
        return None
    adapter_id = config.get("adapter_id")
    if adapter_id is None or adapter_id == "":
        return None
    try:
        validate_adapter_name(adapter_id)
    except ValueError as exc:
        raise AppError(status_code, 'A LoRA adapter ID must be a valid adapter name.',
                       key='error.voice.invalid_adapter_id') from exc
    return adapter_id


def _refuse_reserved_delivery_version():
    """The one refusal for a saved version id in the delivery: namespace."""
    raise AppError(422, "Version ids starting with delivery: are reserved for delivery clips",
                   key="error.voice.delivery_version_reserved")


def get_script_speaker(entry):
    """Read the active script's modern or legacy speaker field."""
    return get_entry_speaker(entry)


def get_script_narrator_speaker(*, script=None):
    """Resolve only the supported modern and legacy narrator spellings."""
    if script is None:
        _require_script_speaker(None)
        script = _get_voice_json_or_default(SCRIPT_PATH, [])
    speakers = {get_script_speaker(entry) for entry in script}
    for name in ("NARRATOR", "Narrator"):
        if name in speakers:
            return name
    raise HTTPException(status_code=404, detail="Narrator is not present in the active script")


def _refuse_no_active_script():
    raise HTTPException(status_code=422, detail="Generate or open an active script first")


def _require_script_speaker(speaker, *, script=None):
    if script is None and not os.path.isfile(SCRIPT_PATH):
        _refuse_no_active_script()
    if speaker is None:
        return
    if script is None:
        script = _get_voice_json_or_default(SCRIPT_PATH, [])
    speakers = {get_script_speaker(entry) for entry in script}
    if speaker not in speakers:
        raise HTTPException(status_code=404, detail="Speaker is not present in the active script")


def _validate_consumed_description(speaker, entry):
    """Refuse an entry whose category now consumes a malformed description.

    The one narrow consumed-field rule shared by active reads, proposal
    merges and guarded saves: a custom/design entry with a present
    non-None non-string description is corrupt data. Absent/null stays
    the legitimate unconfigured contract; other categories leave the
    legacy value byte-preserved and untouched. Domain ValueError so
    HTTP facades map it consistently; callers run it on the RESULTING
    merged entry (preview or save), never on untouched entries.
    """
    if isinstance(entry, dict) and voice_category(entry) in ("custom", "design"):
        description = entry.get("description")
        if description is not None and not isinstance(description, str):
            raise ValueError(
                f"Speaker '{speaker}' has a malformed voice description; "
                "restore the saved voice configuration before continuing.")


def _validate_consumed_overlay(speaker, overlaid):
    """Refuse a card as a version or candidate would leave it when it carries
    a consumed value the top-level save refuses (#1804, #1799): a malformed
    custom/design description, adapter identifier, or generation pin. -> HTTP 422."""
    _get_lora_adapter_id(overlaid)
    try:
        _validate_consumed_description(speaker, overlaid)
        get_validated_adapter_generation(overlaid.get("adapter_generation_sha256"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Voice configuration for '{speaker}' is invalid: {exc}") from exc


def _enter_read_admission(stack, *factories):
    """Enter read-admission managers, mapping entry failures honestly.

    Factories are called inside the try so entry-stage construction
    failures are mapped too. Entry-stage TimeoutError is a busy 409;
    entry-stage OSError/ValueError (filesystem, lock, invalid
    journal/root admission) is a 409 integrity refusal. Body-stage
    corrupt JSON/domain errors are mapped separately by each facade
    (400), so this wrapper never masks them, and real programmer
    TypeError/AttributeError errors propagate unchanged.
    """
    for factory in factories:
        try:
            with translate_voice_storage_errors(book=True):
                stack.enter_context(factory())
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading voices. "
                "Restore the book state or try again.")) from exc


def require_voice_card_depth(character, card, version_id=None):
    """Check the finished card at its destination before any write or audio change."""
    # The book surrounds the card. A version also sits below the speaker and versions map.
    if is_json_depth_exceeded(card, STATE_MAX_JSON_DEPTH - (3 if version_id else 1)):
        raise AppError(409, f'Saving the voice for "{character}" would exceed the JSON nesting limit of '
                            f'{STATE_MAX_JSON_DEPTH} levels.',
                       key="error.voice.nesting_limit", values={"character": character, "limit": STATE_MAX_JSON_DEPTH})


def _get_voice_with_checked_archive(character, entry, version_id=None):
    """Archive the old voice only if its candidate list fits at the saved location."""
    archived = get_entry_with_current_candidate(entry, any_preset=has_voice_to_save(entry))
    require_voice_card_depth(character, archived, version_id)
    return archived


def get_library_voice_config(candidate):
    """The voice config a library candidate is assigned with - the one shape
    _apply_voice_suggestions writes, reused for a state's version."""
    if candidate["type"] == "clone":
        return copy.deepcopy(candidate["config"])
    return {"type": candidate["type"], "adapter_id": candidate["adapter_id"],
            "adapter_path": (f"builtin_lora/{candidate['adapter_id']}"
                             if candidate["type"] == "builtin_lora"
                             else f"lora_models/{candidate['adapter_id']}")}


def get_clone_reference_path(value):
    """Resolve relative, absolute and Windows-style saved reference paths."""
    return os.path.normcase(os.path.realpath(os.path.join(
        os.path.dirname(DESIGNED_VOICES_DIR), value.replace("\\", "/"))))


def _has_matching_clone_reference(config):
    value = config.get("ref_audio") if isinstance(config, dict) else None
    return isinstance(value, str) and bool(value) and "\x00" not in value


def get_adapter_users(voice_config, candidates=()):
    """-> {adapter_id: [speakers]} for every LoRA voice the book already uses,
    as a main voice or as a version; optionally include Designer references."""
    clone_ids = {get_clone_reference_path(c["config"]["ref_audio"]): c["adapter_id"]
                 for c in candidates if c.get("type") == "clone" and _has_matching_clone_reference(c.get("config"))}
    users = {}
    for name, entry in (voice_config or {}).items():
        if not isinstance(entry, dict):
            continue
        versions = _require_versions_dict(name, entry)
        configs = [(None, entry), *((key, v) for key, v in versions.items() if isinstance(v, dict))]
        for version_id, config in configs:
            adapter_id = _get_lora_adapter_id(get_voice_config_for_version(entry, version_id), status_code=400)
            if config.get("type") == "clone" and _has_matching_clone_reference(config):
                adapter_id = clone_ids.get(get_clone_reference_path(config["ref_audio"]))
            if adapter_id:
                users.setdefault(adapter_id, [])
                if name not in users[adapter_id]:
                    users[adapter_id].append(name)
    return users


def get_chapter_label(script, index):
    """The chapter heading in force at a script line, from narration, or None."""
    for entry in reversed(script[:index + 1]):
        if isinstance(entry, dict) and get_script_speaker(entry) == "NARRATOR":
            found = re.findall(r"\b(?:Chapter \d+|Prologue|Epilogue)\b", entry.get("text") or "")
            if found:
                return found[-1]
    return None


def get_speaker_design_texts(speaker, version_id=None, book_token=None):
    """-> the selectable Voice Design texts for one speaker, or for one of its
    states (#1251). Blocking: call from a thread."""
    _require_script_speaker(speaker)
    script = _get_voice_json_or_default(SCRIPT_PATH, [])
    if version_id:
        target = require_current_state_target(speaker, version_id, book_token, script=script)
        return get_selectable_design_texts(get_state_spoken_lines(script, target))
    return get_selectable_design_texts([(entry.get("text") or "") for entry in script
                                        if isinstance(entry, dict) and get_script_speaker(entry) == speaker])


def require_chosen_design_line(request):
    """Refuse a chosen design line that is not this speaker's or state's own (#1232). Blocking."""
    if not request.speaker or request.age_group or request.advanced or request.new_only:
        raise HTTPException(status_code=422, detail="Designing from a chosen line needs one character and no other options")
    if request.ref_text not in get_speaker_design_texts(request.speaker, request.state_version, request.book_token):
        raise HTTPException(status_code=422, detail="The chosen line is not one of this character's lines; reload Voices")
    _, entry = get_voice_card_entry(
        _get_voice_json_or_default(VOICE_CONFIG_PATH, {}), request.speaker, same_person_only=True)
    if request.state_version and isinstance(entry, dict):
        entry = (entry.get("versions") or {}).get(request.state_version)
    if not isinstance(entry, dict) or not str(entry.get("description") or "").strip():
        raise HTTPException(status_code=409, detail="Generate a persona for this character first; a chosen line reuses its description")


def _refuse_split_persona_run(request, *, is_resume=False):
    """Refuse a persona run over a person with two voices before it takes the GPU (#3413).

    The run asks the same question first, so a book that cannot be read here still
    starts it and the run's log reports the damage. Blocking: call from a thread.
    """
    data_dir = os.path.dirname(SCRIPT_PATH)
    try:
        with ensure_book_state(data_dir):
            snapshot = get_book_snapshot(data_dir)
        script = loads_bounded(snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH)
        state_targets = _get_validated_persona_state_targets(script) if request.advanced or request.state_version else {}
        saved = snapshot["voices"] if is_resume else get_run_voices(snapshot["voices"], data_dir, snapshot["book_id"], request)
        selected = get_selected_speakers(script, saved, request, state_targets)
        voices = get_timed_voices(saved, data_dir)
    except (AttributeError, LookupError, OSError, RecursionError, TypeError, ValueError):
        return
    require_one_voice_per_person(voices, map(get_entry_speaker, script), selected)
    if request.stage in ("descriptions", "voices"):
        # The run names each character that lacks something. Only the clear case is refused here,
        # because the run can also link two of the selected spellings to one voice.
        targets = get_run_targets(script, selected, saved, request, state_targets)
        with translate_voice_storage_errors(book=True):
            missing = get_targets_without_input(_get_persona_steps(data_dir, snapshot), request.stage, targets)
        if targets and len(missing) == len(targets):
            if request.stage == "descriptions":
                _refuse_missing_personas()
            raise AppError(409, 'No selected character has a saved voice description yet. Run "2. Voice descriptions" first.',
                           key="error.voice.persona_part_needs_descriptions")


def _refuse_missing_personas():
    raise AppError(409, 'No selected character has a saved persona yet. Run "1. Personas" first.',
                   key="error.voice.persona_part_needs_personas")


def _get_persona_steps(data_dir, snapshot):
    return PersonaSteps(data_dir, snapshot["book_id"], snapshot["script_sha256"])


def get_persona_steps_view():
    """-> what the separate persona parts saved for the active book, in script order (#4307). Blocking: call from a thread."""
    data_dir = os.path.dirname(SCRIPT_PATH)
    with translate_book_storage_errors(), ensure_book_state(data_dir):
        snapshot = get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False)
        script = _get_voice_json_or_default(SCRIPT_PATH, [])
        everyone = GeneratePersonasRequest(advanced=True)
        state_targets = _get_validated_persona_state_targets(script)
        targets = get_run_targets(script, get_selected_speakers(script, {}, everyone, state_targets), {}, everyone, state_targets)
        steps = _get_persona_steps(data_dir, snapshot)
        characters = [
            {"speaker": speaker, "version_id": target["version_id"] if target else None,
             "state": {field: target[field] for field in ("gender", "age_group", "state_number")} if target else None,
             "traits": steps.get_traits(record), "description": record["description"], "ref_text": record["ref_text"],
             "outdated": steps.is_outdated(record)}
            for (speaker, target), record in zip(targets, steps.get_records(targets), strict=True) if record is not None]
    return {"book_token": get_book_snapshot_token(snapshot), "characters": characters}


def save_persona_description(request):
    """Save the user's text of one voice description for part 3 (#4307). Blocking: call from a thread."""
    if is_task_running("persona"):
        raise AppError(409, "A persona task is running. Wait until it has finished, then save the description again.",
                       key="error.voice.persona_description_busy")
    data_dir = os.path.dirname(SCRIPT_PATH)
    with translate_book_storage_errors(), ensure_book_state(data_dir):
        snapshot = get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False)
        if get_book_snapshot_token(snapshot) != request.book_token:
            raise AppError(409, 'Active book changed; reload voices', key='safety.voice.book_changed')
        target = get_current_persona_state(request.speaker, request.version_id) if request.version_id else None
        steps = _get_persona_steps(data_dir, snapshot)
        try:
            steps.save_description(request.speaker, target, request.description)
        except LookupError:
            _refuse_missing_personas()


def _read_voice_json(path, *, max_depth=STATE_MAX_JSON_DEPTH):
    with open(path, "r", encoding="utf-8") as f:
        # Only decoder recursion is malformed data. Keep the caller's error policy.
        try:
            return load_bounded(f, max_depth=max_depth)
        except (JSONDepthError, RecursionError) as exc:
            raise ValueError("Stored JSON is too deeply nested") from exc


def _refuse_unverified_adapter_identity(exc: Exception) -> NoReturn:
    raise AppError(409, 'Adapter identity could not be verified; restore the adapter manifest or reload voices before saving.', key='safety.voice.adapter_identity_unverified') from exc


def _voice_adapter_identity_same(old_type, old_adapter_id, new_type, new_adapter_id):
    """Whether two LoRA identities name the same physical adapter (DS3031).

    Identity is the type plus the manifest-resolved adapter id, never a
    raw adapter_path string: relative/absolute spellings and catalog
    moves of the same id are the same asset, and a manifest rename
    (previous_ids) resolves both spellings to one current id through the
    existing voice_manifest seam. If identity equivalence cannot be
    established (manifest/admission/data/I/O failure), fail CLOSED by
    refusing the write (409) — never assume identity equality (which
    would persist a stale pin on a new adapter) and never clear/unpin on
    unknown lookup. Only a genuine replacement with a different resolved
    identity, or a type change, is a different asset. Unexpected
    programmer errors propagate unchanged.
    """
    if (old_type or "custom") != (new_type or "custom"):
        return False
    if not old_adapter_id or not new_adapter_id:
        return False
    if os.path.normcase(str(old_adapter_id)) == os.path.normcase(str(new_adapter_id)):
        return True
    try:
        resolved = get_resolved_adapter_id_mapping(
            LORA_MODELS_DIR, [str(old_adapter_id), str(new_adapter_id)])
    except (ValueError, OSError) as exc:
        _refuse_unverified_adapter_identity(exc)
    return (os.path.normcase(str(resolved[str(old_adapter_id)]))
            == os.path.normcase(str(resolved[str(new_adapter_id)])))


def _has_damaged_candidates(entry):
    """Whether a card's saved candidates hold something that is not a list."""
    return isinstance(entry, dict) and not isinstance(entry.get("candidates") or [], list)


def _refuse_damaged_candidates(character):
    file = os.path.basename(VOICE_CONFIG_PATH)
    raise AppError(409, f'The saved voices of "{character}" are damaged, so no voice was changed. '
                        f"Restore {file} from a backup, then apply the suggestion again.",
                   key="error.voice.candidates_damaged", values={"character": character, "file": file})


def _get_saved_candidates(speaker, entry):
    """Unlike whole-card edits, candidate actions accept only lists, null or a missing field."""
    saved = entry.get("candidates")
    if saved is None:
        return []
    if not isinstance(saved, list):
        _refuse_damaged_candidates(speaker)
    return saved


def _is_unchanged_voice_echo(metadata: dict, fields: dict) -> bool:
    """True when a save payload for an alternate spelling echoes its resolved card unchanged."""
    for key, value in fields.items():
        match key:
            case "alias_of":
                if value != get_voice_alias(metadata):
                    return False
            case "ready":
                if bool(value) != bool(metadata.get("ready")):
                    return False
            case "voice_presentation" | "character_style" | "default_style" | "description":
                if (value or "") != (metadata.get(key) or ""):
                    return False
            case "seed":
                saved_seed = metadata.get("seed")
                if str(-1 if saved_seed is None else saved_seed) != str(-1 if value is None else value):
                    return False
            case _:
                if value != metadata.get(key):
                    return False
    return True
