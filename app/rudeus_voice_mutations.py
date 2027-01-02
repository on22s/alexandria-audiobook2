"""Book voice config updates, version/candidate validation and mutation, and voice listing rows (#4261)."""

import copy
import errno
import os
import shutil
import time
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from book_state_transaction import ensure_book_state, get_book_snapshot, get_book_operation_token
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from typing import Callable, Optional
from fastapi import HTTPException
from voice_config_store import (
    InvalidVoiceConfigError,
    VoiceConfigReadError,
    apply_voice_config_update,
    ensure_voice_config_storable,
    get_voice_config_revision,
    get_voice_config_write_options,
)
from tts import (
    VoiceAliasResolutionError,
    get_voice_alias,
    get_voice_config_for_version,
    validate_ensemble_members,
    voice_category,
    voice_is_set,
)
from bracket_roles import SYSTEM_SPEAKER, is_bracket_system_row
from elinalise_failed_previews import FailedPreviews
from core import (
    AppError,
    CHUNKS_PATH,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    get_cast_importance_order,
    get_script_line_counts,
)
from voice_storage import translate_book_storage_errors, translate_voice_storage_errors
from replaced_voice_lines import get_speaking_name, get_voice_card_entry, is_same_person_card
from delivery_clips import is_delivery_version_id
from timeline_anchors import TIMELINE_KEYS, build_uid_index, resolve_timeline_index
from speaker_traits import (
    get_persona_state_chunk_indices,
    get_persona_state_targets,
    get_persona_state_entries,
    get_speaker_trait_summary,
    is_state_version_current,
)
from json_metadata import safe_load_json
from utils import atomic_json_write, file_lock
from repair_voice_config import get_unseeded_voice_seed_changes
from voice_candidates import (
    is_valid_voice_seed,
    record_candidate_transitions,
    reserve_candidate_event_seqs,
)

from rudeus_voice_common import (
    STATE_VERSION_ID,
    _enter_read_admission,
    _get_book_voice_manager,
    _get_lora_adapter_id,
    _get_validated_persona_state_targets,
    _get_voice_json_or_default,
    _refuse_reserved_delivery_version,
    _require_book_token,
    _require_script_speaker,
    _require_versions_dict,
    _validate_consumed_description,
    _validate_consumed_overlay,
    get_current_persona_state,
    get_script_narrator_speaker,
    get_script_speaker,
    logger,
)
from rudeus_voice_timeline import (
    _NoOpEcho,
    _get_authoritative_chunks_locked,
    _has_damaged_voice_changes,
    _is_damaged_timeline,
    _refuse_damaged_timeline,
    _refuse_invalid_timeline_voice_document,
    _refuse_timeline_voice_read,
    _require_editable_timelines,
    _validate_editable_timeline_document,
)


def _get_comparable_voices(before, after, saved):
    """-> both maps in a form whose lines can be compared, and the changed cards with a damaged timeline.

    A line of a damaged card has no readable voice. A card that this save keeps is compared
    without its timelines and with a shared sentinel seed, so its own lines stay as they are
    (#3949) while lines that start or stop aliasing it still reset even if the healthy card
    shares the same base voice fields (#3734).
    """
    before, after, changed = dict(before), dict(after), []
    sentinel_stamp = time.time_ns()
    for name, card in saved.items():
        if not isinstance(card, dict) or not any(_is_damaged_timeline(card, key) for key in TIMELINE_KEYS):
            continue
        if after.get(name) != card:
            changed.append(name)
            continue
        sentinel = f"__damaged_timeline_kept_{name}_{sentinel_stamp}__"
        for voices in (before, after):
            voices[name] = {
                **{key: value for key, value in voices[name].items() if key not in TIMELINE_KEYS},
                "seed": sentinel,
            }
    return before, after, changed


def _apply_book_voice_update(transform, expected_revision=None, config_path=None, *,
                             publish=None, timeline_edit=False,
                             clear_damaged_speaker=None, backup_holder=None, keep_damaged=True):
    """Publish voice changes while fencing affected renders under chunk locks.

    `keep_damaged`: a card with a damaged timeline that `transform` leaves alone stays as it is.
    Without it, a timeline that no line can read stops the save with ValueError.

    Timeline transforms receive the saved rows and may assign a missing UID
    in memory. Publish those assignments only after the config passes validation.
    """
    config_path = VOICE_CONFIG_PATH if config_path is None else config_path
    manager = _get_book_voice_manager(config_path)
    from take_retention import admit_take_history_edit
    with admit_take_history_edit(manager.root_dir), manager._chunks_lock, file_lock(manager.chunks_path):
        def update(current):
            damaged_clear = False
            if timeline_edit:
                _validate_editable_timeline_document(current)
                damaged_clear = (clear_damaged_speaker is not None
                                 and _has_damaged_voice_changes(current.get(clear_damaged_speaker)))
                chunks = _get_authoritative_chunks_locked(manager)
                old_uids = [row.get("uid") for row in chunks or []]
                updated = transform(current, chunks)
            else:
                updated = transform(current)
            # Pre-invalidation strict-map validation (DS3021 remainder):
            # the one storable validator runs on the FINAL proposed map
            # BEFORE any audio invalidation side effect, so a nonfinite
            # or storage-unserializable payload is an all-file no-write
            # refusal. It matches the actual stored encoding (indent=2),
            # not only the compact revision digest. Valid updates keep
            # the crucial order: invalidation fences old/in-flight audio
            # BEFORE the config publish inside apply_voice_config_update
            # (which re-validates before writing), preserving
            # conservative fencing on publication I/O failure.
            ensure_voice_config_storable(updated, config_path)
            if damaged_clear and backup_holder is not None and os.path.exists(config_path):
                backup_path = f"{config_path}.bak-{time.time_ns()}"
                try:
                    if os.path.lexists(backup_path):
                        raise FileExistsError(f"Voice config backup already exists: {backup_path}")
                    shutil.copy2(config_path, backup_path)
                except OSError as exc:
                    if not isinstance(exc, FileExistsError):
                        with suppress(OSError):
                            os.unlink(backup_path)  # half a copy must not look like a backup
                    if exc.errno == errno.ENOSPC:
                        raise
                    raise AppError(
                        409,
                        "Could not save a backup of voice_config.json before clearing voice changes. "
                        "Check folder permissions and disk space, then try again.",
                        key="error.voice.timeline_backup_failed",
                    ) from exc
                backup_holder["path"] = backup_path
            # A new card for another spelling starts as a copy of the card that speaks for the name.
            # The lines keep their audio unless the copy sounds different.
            copies = {name: card for name in updated if name not in current
                      and isinstance((card := get_voice_card_entry(current, name)[1]), dict)}
            before_for_invalidation = {**copies, **current}
            for name, card in current.items():
                # A saved link to the new card led to no voice until now, so the lines with that link sound different.
                if isinstance(card, dict) and get_voice_alias(card) in copies and get_speaking_name(name, current) is None:
                    before_for_invalidation[name] = {**card, "alias_of": "(no card)"}
            after_for_invalidation, damaged_edits = updated, []
            if keep_damaged:
                before_for_invalidation, after_for_invalidation, damaged_edits = _get_comparable_voices(
                    before_for_invalidation, updated, {**copies, **current})
            if damaged_clear and isinstance(before_for_invalidation.get(clear_damaged_speaker), dict):
                # Damaged version_timeline entries (e.g. non-integer from_index) raise
                # ValueError inside active_version_id during invalidation; replace with a
                # sentinel so chunks voiced by this speaker (and aliases/ensembles) reset safely.
                before_for_invalidation = copy.deepcopy(before_for_invalidation)
                for key in TIMELINE_KEYS:
                    before_for_invalidation[clear_damaged_speaker].pop(key, None)
                before_for_invalidation[clear_damaged_speaker]["seed"] = f"__damaged_timeline_cleared_{time.time_ns()}__"
            if not timeline_edit:
                try:
                    manager._apply_voice_timeline_audio_invalidation_locked(before_for_invalidation, after_for_invalidation)
                except (AttributeError, TypeError, ValueError) as exc:
                    if not damaged_edits or isinstance(exc, VoiceAliasResolutionError):
                        raise
                    _refuse_damaged_timeline(damaged_edits[0], exc)
            elif chunks is not None:
                manager._apply_voice_timeline_audio_invalidation_locked(
                    before_for_invalidation, after_for_invalidation, chunks=chunks,
                    uids_added=old_uids != [row.get("uid") for row in chunks])
            return updated
        try:
            return apply_voice_config_update(config_path, update, expected_revision=expected_revision,
                                             publish=publish)
        except VoiceAliasResolutionError as exc:
            reason = str(exc)
            raise AppError(400, f"Could not resolve the voice alias. {reason}",
                           key="error.voice.alias_resolution", values={"reason": reason}) from exc
        except InvalidVoiceConfigError as exc:
            if not timeline_edit:
                raise
            _refuse_invalid_timeline_voice_document(exc)
        except VoiceConfigReadError as exc:
            if not timeline_edit:
                raise
            _refuse_timeline_voice_read(exc)


@dataclass(frozen=True)
class _TimelineMutation:
    apply: Callable
    expected_book_token: Optional[str] = None
    replay_unconfigured: bool = False
    clear_damaged_version_timeline: bool = False

    def __call__(self, entry, chunks=None):
        self.apply(entry, chunks)


def _mutate_book_voice_entry(speaker, mutator, book_token=None, *, include_seed_changes=False, publish=None,
                             backup_holder=None):
    timeline_edit = isinstance(mutator, _TimelineMutation)
    root = os.path.dirname(VOICE_CONFIG_PATH)
    with translate_voice_storage_errors(book=True), ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(root))
            expected_book_token = mutator.expected_book_token if timeline_edit else None
            if expected_book_token is not None and get_book_operation_token(root) != expected_book_token:
                raise AppError(409, 'Active book changed; reload Editor before saving',
                               key='safety.voice.timeline_editor_book_changed')
            _require_book_token(root, book_token)
        if speaker == "NARRATOR":
            speaker = get_script_narrator_speaker()
        _require_script_speaker(speaker)
        def update(current, *args):
            config = copy.deepcopy(current)
            # Canonical-null + malformed-entry seam: explicit null is
            # declared unconfigured, so entry-consuming actions refuse
            # clearly (422) instead of crashing on None or fabricating
            # defaults. Absent keys keep the existing create-{} behavior;
            # explicit ordinary/bulk assignment never reaches this seam.
            _stored_key, _stored_entry = get_voice_card_entry(config, speaker)
            if timeline_edit and _stored_entry is not None and not isinstance(_stored_entry, dict):
                _refuse_invalid_timeline_voice_document()
            if timeline_edit and not (mutator.clear_damaged_version_timeline and _stored_key == speaker):
                _require_editable_timelines(current)
            if speaker in config and _stored_entry is None:
                if timeline_edit and mutator.replay_unconfigured:
                    # An empty State replay checks its fences but cannot initialize a voice.
                    mutator({}, *args)
                    raise _NoOpEcho([])
                raise HTTPException(status_code=422, detail=(
                    f"Speaker '{speaker}' has no voice configured; "
                    "assign a voice before modifying it."))
            if _stored_entry is not None and not isinstance(_stored_entry, dict):
                raise HTTPException(status_code=422, detail=(
                    f"Speaker '{speaker}' has a malformed voice entry (not an object). "
                    "Restore the saved voice configuration before continuing."))
            if speaker not in config:
                config[speaker] = copy.deepcopy(_stored_entry) if isinstance(_stored_entry, dict) else {}
            mutator(config[speaker], *args)
            return config
        clear_damaged_speaker = speaker if (timeline_edit and mutator.clear_damaged_version_timeline) else None
        config = _apply_book_voice_update(
            update, publish=publish, timeline_edit=timeline_edit,
            clear_damaged_speaker=clear_damaged_speaker, backup_holder=backup_holder)
        revision = get_voice_config_revision(config)
        if include_seed_changes:
            return config[speaker], revision, get_unseeded_voice_seed_changes(config)
        return config[speaker], revision


def get_validated_voice_changes(speaker, before, after, *, check_timeline=False, allow_state_removal=False,
                                trusted_states=(), timeline_chunks=None):
    """Validate state invariants for every public voice-config write path.

    `persona_state` is server-owned: only generation and recovery set it
    (they pass `trusted_states`). A client may keep the stored value but never
    introduce or change one, and `state_<24 hex>` ids are reserved for state
    versions (#1040 review C6)."""
    # Central consumed-container validation via the one shared policy
    # above (HTTPException so every facade answers 4xx, never 500).
    old_versions = _require_versions_dict(speaker, before)
    versions = _require_versions_dict(speaker, after)
    _get_lora_adapter_id(after)
    for version_id, version in versions.items():
        if not isinstance(version, dict):
            continue
        _get_lora_adapter_id(get_voice_config_for_version(after, version_id))
        if version_id in trusted_states:
            continue
        old_version = old_versions.get(version_id)
        old_state = old_version.get("persona_state") if isinstance(old_version, dict) else None
        if version.get("persona_state") != old_state and "persona_state" in version:
            raise HTTPException(status_code=409, detail="Character-state identity is set by persona generation; reload voices")
        if STATE_VERSION_ID.fullmatch(version_id) and "persona_state" not in version and version_id not in old_versions:
            raise HTTPException(status_code=422, detail="Version ids of the form state_<id> are reserved for character states")
        if is_delivery_version_id(version_id) and version_id not in old_versions:
            _refuse_reserved_delivery_version()
    # Only seeds this save writes are checked: a legacy invalid seed already
    # stored (e.g. by a voice-library apply) must not refuse every later save.
    seed_configs = [(after, before)] + [(version, old_versions.get(version_id) or {})
                                         for version_id, version in versions.items()]
    for config, previous in seed_configs:
        if isinstance(config, dict) and "seed" in config and (
                not isinstance(previous, dict) or "seed" not in previous
                or type(config["seed"]) is not type(previous["seed"])
                or config["seed"] != previous["seed"]):
            if not is_valid_voice_seed(config["seed"]):
                raise HTTPException(status_code=422, detail="Voice seed must be an integer or -1")
    # Only member collections this save writes are validated: an already
    # persisted partial collection keeps the runtime normalization policy so
    # unrelated edits are not refused, but a new write must not silently drop
    # part of what the client submitted (#2170 F4).
    for config, previous in seed_configs:
        previous_members = previous.get("members") if isinstance(previous, dict) else None
        if (isinstance(config, dict)
                and config.get("members") != previous_members):
            try:
                validate_ensemble_members(config.get("members"))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
    points = after.get("version_timeline") or []
    removed = set(old_versions) - set(versions)
    try:
        applied = {point.get("version_id") for point in points if isinstance(point, dict)}
    except TypeError as exc:
        _refuse_damaged_timeline(speaker, exc)
    if removed & (applied | {after.get("active_version")}):
        raise AppError(409, 'Voice version is applied; select another base version or clear its timeline points first', key='error.voice.version_applied')
    changed_states = [(version_id, version) for version_id, version in versions.items()
                      if isinstance(version, dict) and version != old_versions.get(version_id)
                      and ("persona_state" in version or (
                          isinstance(old_versions.get(version_id), dict)
                          and "persona_state" in old_versions[version_id]))]
    changed_states.extend((version_id, old_versions[version_id]) for version_id in removed
                          if isinstance(old_versions[version_id], dict) and "persona_state" in old_versions[version_id])
    timeline_changed = check_timeline or points != (before.get("version_timeline") or [])
    if timeline_changed:
        missing = [point["version_id"] for point in points
                   if isinstance(point, dict) and point.get("version_id") is not None
                   and point["version_id"] not in versions]
        if missing:
            raise HTTPException(status_code=400, detail=f"Unknown voice version: {', '.join(missing)}")
    state_points = [point for point in points if isinstance(point, dict) and point.get("version_id")
                    and isinstance(versions.get(point["version_id"]), dict)
                    and "persona_state" in versions[point["version_id"]]] if timeline_changed else []
    if not changed_states and not state_points:
        return after
    script = _get_voice_json_or_default(SCRIPT_PATH, [])
    targets = _get_validated_persona_state_targets(script)
    if speaker == "NARRATOR":
        speaker = get_script_narrator_speaker()
    by_id = {target["version_id"]: target for target in targets.get(speaker, [])}
    for version_id, version in changed_states:
        if allow_state_removal and version_id in removed:
            continue  # An unapplied state (current, stale or orphaned) can always be removed with the current book token.
        if version_id not in by_id or not is_state_version_current(version, by_id[version_id]):
            raise HTTPException(status_code=409, detail="State source changed; reload and regenerate that persona")
    if state_points:
        chunks = timeline_chunks if timeline_chunks is not None else safe_load_json(CHUNKS_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH, default=[])
        mapping = get_persona_state_chunk_indices(script, chunks, speaker, state_targets=targets)
        uid_index = build_uid_index(chunks)
        for point in state_points:
            target = by_id.get(point["version_id"])
            version = versions[point["version_id"]]
            if (target is None or not is_state_version_current(version, target)
                    or resolve_timeline_index(point, uid_index) not in {
                        mapping[i] for i in target.get("from_entries", [target["from_entry"]]) if i in mapping}):
                raise HTTPException(status_code=409, detail="State boundary is stale or lies inside an edited/merged chunk; rebuild chunks and review the timeline")
    return after


def get_validated_voice_target(entry, speaker, version_id, book_token):
    if book_token is None:
        raise HTTPException(status_code=409, detail="State actions require the current book token")
    version = _require_versions_dict(speaker, entry).get(version_id)
    if not isinstance(version, dict):
        raise HTTPException(status_code=404, detail="Generate this state persona first")
    if "persona_state" in version:
        target = get_current_persona_state(speaker, version_id)
        if not is_state_version_current(version, target):
            raise HTTPException(status_code=409, detail="State persona belongs to an earlier script; regenerate it")
    return version


def _mutate_voice_target(speaker, mutator, version_id=None, book_token=None, *, publish=None, with_card=False):
    """Apply a card action to exactly one book-bound voice version.

    `with_card` also gives the mutator the whole card, which it only reads."""
    def apply(entry):
        target = get_validated_voice_target(entry, speaker, version_id, book_token) if version_id else entry
        mutator(target, entry) if with_card else mutator(target)
    entry, _revision = _mutate_book_voice_entry(speaker, apply, book_token, publish=publish)
    return entry["versions"][version_id] if version_id else entry


def get_voice_rows(script_data, voice_config):
    """Build one backend eligibility/roster view for legacy and guarded reads."""
    # Most-spoken characters first (owner, 2026-10-09): the same order casting
    # uses, so the list shows who gets first pick of unused voices.
    line_counts = get_script_line_counts(script_data)
    roster = get_cast_importance_order({name for entry in script_data if (name := get_script_speaker(entry))}, line_counts)
    lines = {name: [] for name in roster}
    for entry in script_data:
        name = get_script_speaker(entry)
        if name in lines and isinstance(entry, dict):
            lines[name].append(entry)
    # Narrow domain-boundary validation of malformed external field
    # shapes (CF60009, narrowed): only fields actually consumed are
    # validated. Trait summary consumes roster rows with speaker_gender
    # present; the state timeline consumes dict rows with speaker_gender
    # and a truthy raw speaker (including whitespace-only and legacy
    # type-derived speakers via the roster). Speakerless or age-only
    # metadata is ignored exactly as before. Description is consumed
    # only for custom AND design categories (voice_is_set .strip()s
    # custom descriptions; TTS design generation .strip()s design
    # descriptions) — unused legacy descriptions on other categories
    # stay byte-preserved. Absent/null description stays the legitimate
    # unconfigured contract; inactive entries are not validated. No
    # broad TypeError/AttributeError catch and no silent coercion:
    # genuine programmer errors propagate.
    for entry in script_data:
        if not isinstance(entry, dict) or "speaker_gender" not in entry:
            continue
        consumed = (get_script_speaker(entry) in lines
                    or bool(entry.get("speaker")))
        if not consumed:
            continue
        if ("speaker_age_group" not in entry
                or not isinstance(entry.get("speaker_gender"), str)
                or not isinstance(entry.get("speaker_age_group"), str)):
            raise ValueError(
                "Active script has malformed speaker trait fields; "
                "restore the book state or reload the script, then try again.")
    state_targets = get_persona_state_targets(script_data)
    if not isinstance(voice_config, dict):
        raise ValueError(
            "Saved voice configuration must be an object; "
            "restore the saved voice configuration before continuing.")
    # A present-but-non-object ACTIVE entry is corrupt saved data, not an
    # unconfigured voice: refuse clearly instead of reading it as {} /
    # persona_pending. The canonical null representation is the ONE
    # exception: null means unconfigured (readable, persona_pending,
    # no persistence/default writes on reads) in the canonical
    # consumer contract. Absent active keys stay unconfigured;
    # inactive legacy keys are not in the roster, are not validated
    # here, and are never touched by this read. Domain ValueError (not
    # HTTPException) so compound callers can map it to their
    # unavailable/partial contract; HTTP facades map it to 400.
    resolved = {name: get_voice_card_entry(voice_config, name) for name in roster}
    for name in roster:
        active_key, active_entry = resolved[name]
        if active_key == name and active_entry is not None and not isinstance(active_entry, dict):
            raise ValueError(
                f"Speaker '{name}' has a malformed voice entry (not an object); "
                "restore the saved voice configuration before continuing.")
        if isinstance(active_entry, dict):
            _validate_consumed_description(name, active_entry)
    rows = []
    for name in roster:
        active_key, active_entry = resolved[name]
        entry = active_entry if active_key == name else (active_entry if isinstance(active_entry, dict) else {})
        row = {"name": name, "config": entry, "line_count": line_counts.get(name, 0),
               # ANN ABELL speaks with the card of ANNA BELL until she has one, and still needs a voice (#3699).
               "persona_pending": not voice_is_set(entry) or (active_key is not None and not is_same_person_card(name, active_key))}
        # A speaker voicing the book's System bracket paragraphs (#2838). The
        # page shows it as a label; the voice resolves like any character.
        if name == SYSTEM_SPEAKER and any(is_bracket_system_row(line) for line in lines[name]):
            row["reserved_role"] = "system"
        # Null (unconfigured) entries keep their canonical None config
        # in the row; read-only logic below uses an empty view and
        # never writes defaults back.
        entry_view = entry if isinstance(entry, dict) else {}
        # Per-line gender/age from pass 2, only when the run asked for them, so
        # a book generated without the switch gets exactly the old rows.
        # Alias eligibility matches the canonical runtime
        # (tts.get_resolved_speaker): only an alias that normalizes to a
        # non-empty label counts (tts.get_voice_alias), so a silent-only legacy
        # value is ignored by both the runtime and this row.
        _effective_alias = get_voice_alias(entry_view)
        _has_effective_alias = _effective_alias is not None
        if name in state_targets and not _has_effective_alias:
            # Nullable contract: versions null/absent means no saved states.
            # A present non-object versions container (or a non-object saved
            # state for a current target) is malformed ACTIVE data: refuse
            # via domain ValueError instead of raising AttributeError.
            saved = entry_view.get("versions", {})
            if saved is None:
                saved = {}
            if not isinstance(saved, dict):
                raise ValueError(
                    f"Speaker '{name}' has malformed voice versions (not an object); "
                    "restore the saved voice configuration before continuing.")
            for _target in state_targets[name]:
                # Null saved state is absent/unconfigured (voice_is_set
                # and is_state_version_current already treat it so);
                # only non-null non-objects are malformed.
                if (_target["version_id"] in saved and saved[_target["version_id"]] is not None
                        and not isinstance(saved[_target["version_id"]], dict)):
                    raise ValueError(
                        f"Speaker '{name}' has a malformed saved voice state "
                        f"'{_target['version_id']}'; restore the saved voice configuration "
                        "before continuing.")
                if (_target["version_id"] in saved and isinstance(saved[_target["version_id"]], dict)
                        and voice_category(saved[_target["version_id"]]) in ("custom", "design")):
                    _saved_description = saved[_target["version_id"]].get("description")
                    if _saved_description is not None and not isinstance(_saved_description, str):
                        raise ValueError(
                            f"Speaker '{name}' has a malformed saved voice state "
                            f"description '{_target['version_id']}'; restore the saved voice "
                            "configuration before continuing.")
            # Each state says whether its saved version is current, by the
            # server's own rule, so the cards never re-derive it (C37).
            # Each state carries its own line count (the character's spoken
            # lines inside its segment) for the card's badge.
            row["persona_states"] = []
            for target in state_targets[name]:
                evidence = (get_persona_state_entries(script_data, target) if "voice_channel" in target
                            else script_data[target["segment_start"]:target["segment_end"]])
                row["persona_states"].append({
                    **target, "current": is_state_version_current(saved.get(target["version_id"]), target),
                    "line_count": get_script_line_counts(evidence).get(name, 0)})
            row["persona_states_pending"] = any(
                not voice_is_set(saved.get(target["version_id"])) or not state["current"]
                for target, state in zip(state_targets[name], row["persona_states"]))
        traits = get_speaker_trait_summary(lines[name])
        if traits:
            row["traits"] = traits
        rows.append(row)
    return rows


def _ensure_voice_listing():
    # Strict listing (DS3005): reuse the same snapshot admission the
    # guarded snapshot route uses. Corrupt/unreadable PRESENT script or
    # voice data refuses clearly instead of folding into plausible
    # defaults; absent files stay ordinary (empty roster / unconfigured).
    with ExitStack() as stack:
        _enter_read_admission(stack, lambda: ensure_book_state(os.path.dirname(SCRIPT_PATH)))
        try:
            snapshot = get_book_snapshot(os.path.dirname(SCRIPT_PATH),
                                         allow_missing_script=True)
            script_data = (loads_bounded(snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH)
                           if snapshot["script_bytes"] is not None else [])
            if not isinstance(script_data, list):
                raise ValueError("Active script must contain an entry list")
            voice_config = snapshot["voices"]
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=400, detail=(
                "Active book data is invalid and cannot be read. "
                "Restore the book state or reload the script, then try again.")) from exc
        except OSError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading voices. "
                "Restore the book state or try again.")) from exc
        try:
            return FailedPreviews(os.path.dirname(SCRIPT_PATH), snapshot["book_id"]).get_marked_rows(
                get_voice_rows, script_data, voice_config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


def _get_candidate_kept_fields(version_id, entry, candidate):
    """Fields a candidate never replaces: a state version keeps its own identity.

    A described voice is its description, so that comes with it, and the text it
    replaces comes back with the voice that had it (#3680)."""
    if not version_id:
        return set()
    kept = {"persona_state", "age_group", "gender", "versions", "version_timeline"}
    is_described = "design" in (voice_category(entry), voice_category(candidate))
    return kept if is_described and candidate.get("description") else kept | {"description"}


def _validate_candidate_use(speaker, entry, selected):
    """Refuse a card that using a candidate would leave with a malformed
    consumed value (#1799): the same seed, description and pin rules as any
    other voice save."""
    get_validated_voice_changes(speaker, entry, selected)
    _validate_consumed_overlay(speaker, selected)


def _mutate_candidate(speaker, mutator, version_id, book_token):
    # Capture shallow snapshots as the callbacks replace lists. Reserve sequence
    # numbers inside the voice-config lock right after the atomic commit, then
    # format and flush all events in one batch after every lock is released.
    root = os.path.dirname(VOICE_CONFIG_PATH)
    transitions = []
    seq_start = [None]

    def apply(entry, card):
        before = dict(entry)
        stage, archived = mutator(entry, card)
        if archived is not None:
            transitions.append(("select_archive_previous", before, archived))
            before = archived
        transitions.append((stage, before, dict(entry)))

    def publish(updated, path):
        atomic_json_write(updated, path, allow_nonatomic_fallback=False, **get_voice_config_write_options(updated, path))
        seq_start[0] = reserve_candidate_event_seqs(root, len(transitions))

    result = _mutate_voice_target(speaker, apply, version_id, book_token, publish=publish, with_card=True)
    record_candidate_transitions(
        root,
        [(stage, before, after, bool(version_id), None,
          None if seq_start[0] is None else seq_start[0] + index)
         for index, (stage, before, after) in enumerate(transitions)],
        logger=logger,
        assign_seq=False,
    )
    return result
