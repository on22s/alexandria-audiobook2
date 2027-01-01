"""Guarded voice saves, snapshots, single-voice preview proposals, masking overrides, and seed repair (#4261)."""

from contextlib import ExitStack
import copy
import json
import os
import re
import time
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from book_state_transaction import (
    ensure_book_state,
    get_book_operation_token,
    get_book_snapshot,
    get_book_snapshot_token,
)
from fastapi import HTTPException
from voice_config_store import (
    VoiceConfigConflict,
    apply_voice_config_update,
    ensure_voice_config_storable,
    get_voice_config_revision,
    read_voice_config,
)
from core import AppError, VOICE_CONFIG_PATH
from voice_storage import translate_book_storage_errors, translate_voice_storage_errors
from voice_manifest import validate_adapter_name
from tts import get_voice_alias, voice_category
from elinalise_failed_previews import FailedPreviews
from replaced_voice_lines import get_voice_card_entry
from timeline_anchors import TIMELINE_KEYS, ambiguous_uids, build_uid_index
from utils import file_lock
from repair_voice_config import get_unseeded_voice_seed_changes, apply_unseeded_voice_seeds

from rudeus_voice_schemas import VoiceConfigItem
from rudeus_voice_common import (
    _enter_read_admission,
    _get_book_voice_manager,
    _has_damaged_candidates,
    _is_unchanged_voice_echo,
    _validate_consumed_description,
    _voice_adapter_identity_same,
    get_library_voice_config,
)
from rudeus_voice_timeline import (
    _NoOpEcho,
    _get_authoritative_chunks_locked,
    _is_damaged_timeline,
    _normalize_submitted_timeline,
    _require_editable_timelines,
    _with_display_index,
)
from rudeus_voice_mutations import _apply_book_voice_update, get_validated_voice_changes, get_voice_rows


def _apply_voice_save(config_data, expected_revision=None, book_token=None):
    with translate_voice_storage_errors(book=True), ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)))
            if book_token is not None:
                snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH),
                                             allow_missing_script=True, include_voices=False)
                if get_book_snapshot_token(snapshot) != book_token:
                    raise VoiceConfigConflict("Active book changed; reload voices before saving")
        def apply_updates(current_config, chunks):
            uid_index = build_uid_index(chunks)
            ambiguous = ambiguous_uids(chunks)
            updated = dict(current_config)
            for voice_name, config in config_data.items():
                if config is None:
                    if voice_name not in current_config or current_config[voice_name] is not None:
                        raise AppError(400, 'Only an already unconfigured speaker can be saved as null.',
                                       key='error.voice.timeline_null_speaker')
                    continue
                resolved_key, existing = get_voice_card_entry(current_config, voice_name)
                resolved_alternate = resolved_key is not None and resolved_key != voice_name
                # A present-but-non-object saved entry is malformed data:
                # refuse instead of silently replacing it with {}. The
                # canonical null (unconfigured) entry is the exception:
                # an explicitly confirmed/ordinary valid update may
                # initialize a null target safely.
                if voice_name in current_config and existing is not None and not isinstance(existing, dict):
                    raise ValueError(
                        f"Speaker '{voice_name}' has a malformed voice entry (not an object).")
                metadata = dict(existing) if isinstance(existing, dict) else {}
                # Canonical null is the unconfigured equivalent of {}:
                # a metadata-only update (e.g. ready) must not
                # materialize Pydantic defaults (custom/Ryan) the way a
                # full dump for an ABSENT key does. Explicit valid
                # proposals still initialize every field they set.
                fields = config.model_dump(exclude_unset=isinstance(existing, dict)
                                           or (existing is None and voice_name in current_config))
                # A list in the request would replace the damaged saved voices. A save
                # that sends none (one voice for the whole book) keeps them.
                if "candidates" in fields and _has_damaged_candidates(existing):
                    file = os.path.basename(VOICE_CONFIG_PATH)
                    raise AppError(409, f'The saved voices of "{voice_name}" are damaged, so your edits were not saved. '
                                        f"Undo the edits of this character to save the others, or restore {file} "
                                        "from a backup and make the edits again.",
                                   key="error.voice.candidates_damaged_save", values={"character": voice_name, "file": file})
                if any(_is_damaged_timeline(metadata, key) for key in TIMELINE_KEYS):
                    if _is_unchanged_voice_echo(metadata, fields):
                        continue  # nobody edited this card, so it stays as it is and the others are saved
                    _require_editable_timelines({voice_name: metadata})
                for key in TIMELINE_KEYS:
                    if key in fields:
                        points = getattr(config, key)
                        if points is None and (key not in metadata or metadata[key] is not None):
                            raise AppError(400, 'Use an empty list to clear a voice timeline.',
                                           key='error.voice.timeline_null_clear')
                        fields[key] = _normalize_submitted_timeline(
                            [point.model_dump(exclude_unset=True) if point is not None else None
                             for point in points] if points is not None else None,
                            key, metadata.get(key), chunks, uid_index, ambiguous)
                if resolved_alternate and _is_unchanged_voice_echo(metadata, fields):
                    continue  # after the timelines, because the page sends them in its own form
                candidate = {**metadata, **fields}
                # One canonical seam for the legacy alias key (#1724 C020):
                # whenever alias_of is explicitly provided (set or cleared),
                # the legacy fallback key is removed, because
                # tts.get_resolved_speaker would otherwise resurrect it the
                # moment alias_of becomes empty. Saves that do not mention
                # alias_of leave a legacy alias untouched.
                if 'alias_of' in fields:
                    candidate.pop('alias', None)
                _validate_consumed_description(voice_name, candidate)
                get_validated_voice_changes(voice_name, metadata, candidate,
                                            allow_state_removal=book_token is not None,
                                            timeline_chunks=chunks or [])
                # Adapter generation pin seam (#1724 DS030): explicit wins.
                # If the pin key is supplied, preserve that exact validated
                # P/null even when it equals the old pin (value equality is
                # NOT proof of a stale echo: the bulk path explicitly sends
                # source P, including when the target already holds P).
                # Only when the pin is omitted does the conservative rule
                # apply, and it uses genuine adapter identity (type +
                # manifest-resolved adapter id), never inactive voice/ref
                # fields and never a raw adapter_path string compare
                # (DS3031): same adapter keeps its pin across path
                # spellings/catalog moves; any genuine adapter replacement
                # or move to a non-LoRA type clears the old pin.
                if 'adapter_generation_sha256' not in fields:
                    new_type = fields.get("type", metadata.get("type")) or "custom"
                    old_type = metadata.get("type") or "custom"
                    new_adapter = fields.get("adapter_id", metadata.get("adapter_id")) or None
                    old_adapter = metadata.get("adapter_id") or None
                    if not _voice_adapter_identity_same(
                            old_type, old_adapter, new_type, new_adapter):
                        # Only clear a pin the metadata actually held:
                        # materializing None where no pin ever existed is
                        # unwanted metadata noise (explicit/omitted-pin
                        # semantics above are unchanged).
                        if "adapter_generation_sha256" in metadata:
                            candidate["adapter_generation_sha256"] = None
                updated[voice_name] = candidate
            if updated == current_config and get_voice_config_revision(updated) == get_voice_config_revision(current_config):
                raise _NoOpEcho()
            return updated

        try:
            updated = _apply_book_voice_update(apply_updates, expected_revision=expected_revision,
                                               timeline_edit=True)
        except _NoOpEcho:
            return {"status": "saved", "revision": expected_revision, "book_token": book_token}
        return {"status": "saved", "revision": get_voice_config_revision(updated),
                "book_token": book_token,
                "seed_changes": get_unseeded_voice_seed_changes(updated)}


def _ensure_voice_snapshot():
    manager = _get_book_voice_manager(VOICE_CONFIG_PATH)
    with ExitStack() as stack:
        _enter_read_admission(stack, lambda: ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)),
                              lambda: manager._chunks_lock, lambda: file_lock(manager.chunks_path),
                              lambda: file_lock(VOICE_CONFIG_PATH))
        # Only the structured book-data reads are mapped: get_book_snapshot
        # raises ValueError (incl. JSONDecodeError) for malformed top-level
        # book/voice JSON, and the script bytes are parsed here. A malformed
        # top-level map must be a clear 400, never 500. Other ValueErrors
        # downstream are programmer errors and stay visible (not caught).
        try:
            snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH),
                                         allow_missing_script=True, include_voices=False)
            config = read_voice_config(VOICE_CONFIG_PATH)
            script = loads_bounded(snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH) if snapshot["script_bytes"] is not None else []
            if not isinstance(script, list):
                raise ValueError("Active script must contain an entry list")
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=400, detail=(
                "Active book data is invalid and cannot be read. "
                "Restore the book state or reload the script, then try again.")) from exc
        except OSError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading voices. "
                "Restore the book state or try again.")) from exc
        # Revision/token/identity/rows are also intended snapshot reads:
        # nonfinite/corrupt book data (NaN/Infinity via plain loads) makes
        # the digest helpers raise ValueError, which must be an honest
        # 400, never 500. The try is narrow to these calls only.
        try:
            ensure_voice_config_storable(config)
            revision = get_voice_config_revision(config)
            book_token = get_book_snapshot_token(snapshot)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=(
                "Active book data is invalid and cannot be read. "
                f"{exc} Restore the book state or reload the script, then try again.")) from exc
        # Operation-token derivation can raise ValueError for a transient
        # root/admission race (DS3085): that is a retryable 409, not a
        # corrupt-data 400. Narrow try only, mirroring the source preview.
        try:
            book_identity_token = get_book_operation_token(os.path.dirname(VOICE_CONFIG_PATH))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading voices. "
                "Restore the book state or try again.")) from exc
        except OSError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading voices. "
                "Restore the book state or try again.")) from exc
        try:
            voices = FailedPreviews(os.path.dirname(VOICE_CONFIG_PATH), snapshot["book_id"]).get_marked_rows(
                get_voice_rows, script, config)
            seed_changes = get_unseeded_voice_seed_changes(config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=(
                "Active book data is invalid and cannot be read. "
                f"{exc} Restore the book state or reload the script, then try again.")) from exc
        display_uid_index = build_uid_index(_get_authoritative_chunks_locked(manager))
        for row in voices:
            if not isinstance(row, dict):
                continue
            row_config = row.get("config")
            if not isinstance(row_config, dict):
                continue
            row_config = row["config"] = dict(row_config)
            for key in TIMELINE_KEYS:
                if key in row_config:
                    row_config[key] = _with_display_index(
                        row_config[key], display_uid_index, style_badges=key == "style_timeline")
        display_config = copy.deepcopy(config)
        for data in display_config.values():
            if not isinstance(data, dict):
                continue
            for key in TIMELINE_KEYS:
                if key in data:
                    data[key] = _with_display_index(data[key], display_uid_index)
        return {"revision": revision,
                "book_token": book_token, "book_id": snapshot["book_id"], "config": display_config,
                "book_identity_token": book_identity_token,
                "voices": voices,
                "seed_changes": seed_changes}


def _direct_source_asset(source_speaker, source_config):
    """Return the asset fields of a direct base voice, or refuse clearly.

    An alias, ensemble or dynamically versioned/strategised entry is not
    one direct voice, so there is no hidden source voice to guess: the
    caller is directed to choose a direct base asset instead.
    """
    if not isinstance(source_config, dict):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' has a malformed voice entry (not an object). "
            "Choose a speaker with a direct base voice, then use its voice for the book."))
    # Malformed non-string alias metadata (either key) refuses clearly
    # instead of bypassing the direct-asset alias refusal and being
    # silently cleared as a side effect. Canonical runtime alias
    # resolution (tts.get_resolved_speaker) is unchanged.
    for alias_key in ("alias_of", "alias"):
        alias_value = source_config.get(alias_key)
        if alias_value is not None and alias_value != "" and not isinstance(alias_value, str):
            raise HTTPException(status_code=422, detail=(
                f"Speaker '{source_speaker}' has malformed alias metadata (not text). "
                "Restore the saved voice configuration before applying it."))
    alias = get_voice_alias(source_config)
    if alias is not None:
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' is an alias of '{alias.strip()}'. "
            "Choose a speaker with a direct base voice, then use its voice for the book."))
    if source_config.get("active_version"):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' speaks with a selected version. "
            "Choose a speaker whose base voice is direct, then use its voice for the book."))
    if source_config.get("version_timeline"):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' has a version timeline. "
            "Choose a speaker whose base voice is direct, then use its voice for the book."))
    strategy = source_config.get("narrator_strategy")
    # Empty string is the legacy global spelling (summary normalizes
    # None/"global"/"" to the same effective strategy); support it
    # narrowly, keeping dynamic and malformed-type refusals.
    if strategy not in (None, "", "global"):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' uses an active narrator strategy ('{strategy}'). "
            "Choose a speaker whose base voice is direct, then use its voice for the book."))
    voice_type = source_config.get("type") or "custom"
    if voice_type == "design":
        # A raw design description asks for a NEW voice; choosing an existing
        # asset must never create one implicitly. Saved designed voices are
        # stored as clone references (designed_voices/<file> + sample text)
        # via onDesignedVoiceSelect, so they arrive as type 'clone' above.
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' holds a Voice Design description, which would create a "
            "new voice. Choose a speaker whose saved asset is direct (custom, LoRA, clone or "
            "saved designed reference), then use its voice for the book."))
    if voice_category(source_config) == "ensemble":
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' is an ensemble. "
            "Choose a speaker with one direct base voice, then use its voice for the book."))
    def _text(key):
        value = source_config.get(key)
        return value if isinstance(value, str) else ""
    # Adapter generation pin: strict 64-lowercase-hex or null. A malformed
    # pin on the chosen source refuses with no write instead of silently
    # unpinning a pinned source or transferring garbage. The pin P is
    # transferred unchanged to targets; it is never recomputed from disk Q.
    source_pin = source_config.get("adapter_generation_sha256")
    if source_pin is not None and (not isinstance(source_pin, str)
            or not re.fullmatch(r"[0-9a-f]{64}", source_pin)):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' has a malformed adapter generation pin; "
            "restore the saved voice configuration before applying it."))
    if voice_type == "custom":
        if not _text("voice").strip():
            raise HTTPException(status_code=422, detail=(
                f"Speaker '{source_speaker}' has no custom voice selected. "
                "Pick a voice on its card first, then use its voice for the book."))
        # No "description" in the patch: each target's own persona
        # description is preserved by the exclude_unset merge (#1724 C014).
        # A non-LoRA asset carries no adapter generation: explicit null
        # clears any stale target pin instead of preserving it by omission.
        return {"type": "custom", "voice": _text("voice"), "ref_audio": None, "ref_text": None,
                "adapter_id": None, "adapter_path": None, "members": None,
                "adapter_generation_sha256": None}
    if voice_type == "clone":
        if not _text("ref_audio").strip() or not _text("ref_text").strip():
            raise HTTPException(status_code=422, detail=(
                f"Speaker '{source_speaker}' is a clone voice without reference audio and text. "
                "Choose a complete direct base asset, then use its voice for the book."))
        return {"type": "clone", "voice": None, "ref_audio": _text("ref_audio"),
                "ref_text": _text("ref_text"), "adapter_id": None, "adapter_path": None,
                "members": None, "adapter_generation_sha256": None}
    if voice_type in ("lora", "builtin_lora"):
        if not _text("adapter_id").strip():
            raise HTTPException(status_code=422, detail=(
                f"Speaker '{source_speaker}' is a LoRA voice without an adapter identity. "
                "Choose a complete direct base asset, then use its voice for the book."))
        # Canonical representation: keep a stored path when present;
        # otherwise reuse the one fallback rule already owned by
        # get_library_voice_config (builtin_lora/{id} / lora_models/{id}).
        # TTS requires adapter_path (tts.get_lora_voice_request returns None
        # without it), so an adapter_id-only source must still resolve to a
        # renderable path; reusing the library helper keeps one formula (#1724 C068).
        # Source-local normalization: strip surrounding whitespace BEFORE
        # validation so ' . ' / ' .. ' are rejected as '.'/'..', and the
        # canonical stripped id is used for the fallback path/patch. The
        # shared validate_adapter_name semantics are unchanged (it returns
        # None; spaced folder identities elsewhere stay as they were).
        adapter_id = _text("adapter_id").strip()
        try:
            validate_adapter_name(adapter_id)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=(
                f"Speaker '{source_speaker}' has an unsafe adapter identity. "
                "Choose a complete direct base asset, then use its voice for the book.")) from error
        # Present adapter_path must be a nonblank string: whitespace-only
        # or non-string present values are corruption (422), never
        # silently replaced by the canonical fallback. Legacy absent /
        # None / empty keeps the canonical fallback. A legitimate
        # nonblank path keeps its EXACT spelling (never stripped).
        _raw_path = source_config.get("adapter_path")
        if _raw_path is not None and _raw_path != "":
            if not isinstance(_raw_path, str) or not _raw_path.strip():
                raise HTTPException(status_code=422, detail=(
                    f"Speaker '{source_speaker}' has a malformed adapter path; "
                    "restore the saved voice configuration before applying it."))
            adapter_path = _raw_path
        else:
            adapter_path = get_library_voice_config(
                {"type": voice_type, "adapter_id": adapter_id})["adapter_path"]
        # Transfer the chosen source's pin P unchanged to targets. Never
        # recompute it from current disk Q: TTS must still refuse Q vs P.
        # The normalized adapter_id is used for the fallback path and the
        # patch; the pin value itself is never altered by normalization.
        return {"type": voice_type, "voice": None, "ref_audio": None, "ref_text": None,
                "adapter_id": adapter_id, "adapter_path": adapter_path,
                "members": None, "adapter_generation_sha256": source_pin}
    raise HTTPException(status_code=422, detail=(
        f"Speaker '{source_speaker}' uses unsupported voice type '{voice_type}'. "
        "Choose a speaker with a direct base voice, then use its voice for the book."))


def _voice_asset_summary(config):
    data = config if isinstance(config, dict) else {}
    timeline = data.get("version_timeline")
    # Effective-alias COMPARISON uses the canonical runtime rule
    # (tts.get_voice_alias, DS3039): a silent-only or non-string alias is
    # ignored by the runtime, so it must not read as an audible voice change
    # here either. The raw override-clearing disclosure in
    # build_single_voice_proposal still inspects the stored keys directly;
    # stored bytes are untouched.
    _effective_alias = get_voice_alias(data)
    return {"type": data.get("type") or "custom", "voice": data.get("voice"),
            "ref_audio": data.get("ref_audio"), "ref_text": data.get("ref_text"),
            "adapter_id": data.get("adapter_id"), "adapter_path": data.get("adapter_path"),
            "adapter_generation_sha256": data.get("adapter_generation_sha256"),
            "members": data.get("members"),
            "alias_of": _effective_alias,
            "alias": _effective_alias, "active_version": data.get("active_version"),
            # A malformed (non-list) timeline passes through untouched so the
            # change detection sees it instead of a list of characters (#1724 C045).
            "version_timeline": list(timeline) if isinstance(timeline, list)
            else ([] if timeline is None else timeline),
            # None and "global" are the same effective strategy (#1724 C007).
            "narrator_strategy": data.get("narrator_strategy") or "global"}


def get_masking_voice_overrides(character, entry):
    """-> the settings on `entry` that would keep a voice other than its base
    asset effective, or None when the base asset is what renders (#1800, #2015).

    THE one answer for both apply paths (Rule 15): this project's single-voice
    apply (build_single_voice_proposal) and a voice-suggestion apply
    (_apply_voice_suggestions). It reads the effective values through
    _voice_asset_summary, so an alias the runtime ignores (blank/non-string) is
    not a mask (DS3039). Keys are present only when they are set:

      alias_of          the EFFECTIVE alias (alias_of or the legacy alias)
      version_timeline  a per-chunk version timeline (any stored shape)
      narrator_strategy the strategy when it is not "global"; it masks because
                        tts.resolve_narrator_voice_config routes a narration
                        chunk with focus_speaker to the focus voice (#2015)

    Not masks, by design — each is a marker or history, not another voice:

      active_version   only `version_timeline` is read at render time
                       (tts.active_version_id), and selecting a version bakes
                       its fields into the entry itself
                       (select_voice_version's entry.update), so the key alone
                       changes nothing audible
      active_candidate a UI marker with no audible effect of its own
      ready            approval state
      versions         history the runtime reaches only through the keys above

    build_single_voice_proposal still DISCLOSES those keys being cleared (its
    patch clears them); that is a statement about the stored bytes, not about
    masking, so it stays beside this verdict rather than inside it. Pure: the
    caller's entry is never mutated, a new dict is built (Rule 17).
    """
    summary = _voice_asset_summary(entry)
    overrides = {"character": character, "alias_of": summary["alias_of"],
                 "version_timeline": bool(summary["version_timeline"])}
    if summary["narrator_strategy"] != "global":
        overrides["narrator_strategy"] = summary["narrator_strategy"]
    if not (overrides["alias_of"] or overrides["version_timeline"]
            or overrides.get("narrator_strategy")):
        return None
    return overrides


def get_masking_override_changes(overrides):
    """-> the clearing disclosures for a get_masking_voice_overrides verdict.

    The sentences are the single-voice apply's own, reused by the suggestion
    apply so a reset is reported with one wording everywhere (Rule 15).
    """
    overrides = overrides or {}
    changes = []
    if overrides.get("alias_of"):
        changes.append("alias cleared")
    if overrides.get("version_timeline"):
        changes.append("version timeline/active version cleared")
    if overrides.get("narrator_strategy"):
        changes.append("narrator strategy reset to global")
    return changes


def build_single_voice_proposal(voices, script, source_speaker):
    """Build patch-only proposals for the ACTIVE script speakers, read-only.

    Pure with respect to its inputs: the caller owns the book snapshot
    lock and revision/token guards. Returns one patch per active speaker
    (asset fields, explicit override clears, ready=False) so the client
    can apply exactly the previewed scope through the ordinary guarded
    save queue. Unrelated metadata (seeds, styles, versions, persona,
    inactive/legacy entries) is never sent: the server's exclude_unset
    merge preserves it, and untouched entries are not revalidated.
    Readiness is cleared for ALL affected speakers on a confirmed apply,
    because clearing an active version/timeline/strategy can change the
    effective voice even when the base asset already matches.
    """
    if not isinstance(script, list):
        raise HTTPException(status_code=400, detail="Active script must contain an entry list.")
    if any(not isinstance(entry, dict) for entry in script):
        raise HTTPException(status_code=400, detail="Active script data is corrupt (non-object entry).")
    if not isinstance(voices, dict):
        raise HTTPException(status_code=400, detail="Saved voice configuration must be an object.")
    # A non-dict source entry is a clear 422 before the roster build touches
    # it (get_voice_rows/voice_is_set assume dict entries) (#1724 C002).
    # Canonical null (unconfigured) is NOT malformed: it falls through
    # to the direct-asset unset handling ("has no custom voice
    # selected"). Only non-null non-object shapes refuse as malformed.
    if source_speaker in voices and voices[source_speaker] is not None and not isinstance(voices[source_speaker], dict):
        raise HTTPException(status_code=422, detail=(
            f"Speaker '{source_speaker}' has a malformed voice entry (not an object). "
            "Choose a speaker with a direct base voice, then use its voice for the book."))
    # Malformed ACTIVE entries refuse clearly; missing/unconfigured active
    # speakers stay {}. Inactive legacy entries are never validated here.
    # get_voice_rows is a domain seam (ValueError); this HTTP proposal
    # facade maps it to a clear 400, while compound callers of the same
    # seam keep their unavailable/partial contract.
    try:
        rows = get_voice_rows(script, voices)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # No second active-entry loop: get_voice_rows already refused every
    # present malformed active entry before returning rows, so a loop
    # here could never trigger. Source-specific 422 above is distinct
    # (source may be inactive/outside roster) and is preserved.
    names = [row["name"] for row in rows]
    if source_speaker not in names:
        raise HTTPException(status_code=404, detail=f"Speaker '{source_speaker}' is not in the active script.")
    _, source_config = get_voice_card_entry(voices, source_speaker)
    if source_config is None:
        source_config = {}
    asset = _direct_source_asset(source_speaker, source_config)
    patch_template = dict(asset)
    # alias_of: None is explicit in the patch, so the guarded save merge
    # clears BOTH alias keys at its one seam (#1724 C020) — the legacy
    # "alias" key is never sent as a writable field.
    patch_template.update({"alias_of": None, "version_timeline": [],
                           "active_version": None, "narrator_strategy": "global",
                           "active_candidate": None, "ready": False})
    # Per-speaker voice_status: only speakers whose effective voice or
    # active overrides change lose stale voice approval (reset to
    # unassigned). persona_status and persona/performance metadata
    # (descriptions, styles, seeds, versions/history) are never sent, so
    # the exclude_unset merge preserves them; same asset with no override
    # change keeps its approval. Unchanged asset != same performance, so
    # styles/seeds are NOT wiped to claim identical delivery.
    # The patch is identical for every speaker except this per-speaker
    # approval reset, which depends on that speaker's own before-state.
    VoiceConfigItem(**patch_template)
    # Amplification bound (CR2016/2075): the identical patch is copied once
    # per active speaker, so estimate the expanded serialized size BEFORE
    # building the per-speaker map. Reuses the existing scope voice-mapping
    # budget (MAX_SCOPE_VOICE_MAPPING_BYTES); oversize refuses with no
    # writes and no massive allocation/serialization.
    import project_scope_voices
    # Maximum actual patch includes the optional per-speaker
    # voice_status='unassigned' augmentation, plus key/separator overhead
    # per speaker, so a near-budget map cannot exceed the reused budget
    # after augmentation.
    _max_patch = {**patch_template, "voice_status": "unassigned"}
    _patch_bytes = len(json.dumps(_max_patch, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    _expanded = _patch_bytes * len(rows)
    for _row in rows:
        _expanded += len(json.dumps(_row["name"], ensure_ascii=False, allow_nan=False).encode('utf-8')) + 16
    if _expanded > project_scope_voices.MAX_SCOPE_VOICE_MAPPING_BYTES:
        raise HTTPException(status_code=422, detail=(
            "The selected voice is too large to copy to every speaker in this book. "
            "Choose a speaker with a compact direct voice, then use its voice for the book."))
    proposed = {}
    speakers = []
    affected_lines = 0
    after_summary = _voice_asset_summary(patch_template)
    for row in rows:
        name = row["name"]
        _, before = get_voice_card_entry(voices, name)
        patch = dict(patch_template)
        changes = []
        before_summary = _voice_asset_summary(before)
        # Persona description is preserved per target, not part of the
        # applied asset, and ready is detected separately below: neither
        # is part of the "voice changed" comparison.
        voice_changed = before_summary != after_summary
        if voice_changed:
            changes.append("voice changed")
        # The patch clears these stored keys, so clearing them is disclosed
        # even where the runtime ignores the value (a whitespace alias,
        # DS3039) or where the key is a marker rather than a mask (an
        # active_version alone). This is the stored-bytes view; the audible
        # verdict is the one shared helper below, and the approval reset and
        # the suggestion apply both read it (Rule 15).
        masking = get_masking_voice_overrides(name, before)
        if isinstance(before, dict) and (before.get("alias_of") or before.get("alias")):
            changes.append("alias cleared")
        if isinstance(before, dict) and (before.get("version_timeline") or before.get("active_version")):
            changes.append("version timeline/active version cleared")
        for change in get_masking_override_changes(masking):
            if change not in changes:
                changes.append(change)
        if isinstance(before, dict) and before.get("active_candidate"):
            # UI-only marker: the saved candidate no longer names the
            # applied voice. Disclosed in the preview; clearing it does
            # not reset voice approval (no audible change by itself).
            changes.append("active candidate cleared (saved candidates kept)")
        if isinstance(before, dict) and bool(before.get("ready")):
            changes.append("ready reset (needs new listening approval)")
        # Reset stale voice approval exactly where the effective voice or a
        # masking override changes; otherwise preserve (omit the key). An
        # alias the runtime ignores (whitespace/non-string) does not make
        # the effective voice change, even though its raw key is cleared
        # and disclosed above (DS3039) — which is why this is the shared
        # verdict, not "was anything disclosed".
        effective_changed = voice_changed or bool(masking)
        if effective_changed:
            patch["voice_status"] = "unassigned"
            if isinstance(before, dict) and before.get("voice_status"):
                changes.append("voice approval reset (needs new listening approval)")
        # Revalidate the per-speaker patch when the approval reset was added.
        if "voice_status" in patch:
            VoiceConfigItem(**patch)
        # Resulting-entry boundary: the patch is applied over the stored
        # entry by the guarded save merge, so refuse here (before any
        # proposal can back a save) when the RESULTING type would consume
        # a malformed legacy description — with no coercion/dropping of
        # persona metadata, and only for this relevant updated speaker.
        _merged_entry = {**(before if isinstance(before, dict) else {}), **patch}
        try:
            _validate_consumed_description(name, _merged_entry)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # Never offer a proposal that the canonical guarded save would
        # refuse: run the same central change validation on the resulting
        # entry here (read-only; its HTTPException refusals propagate
        # with their own clear status, ValueError maps to 400).
        try:
            get_validated_voice_changes(name, before if isinstance(before, dict) else {}, _merged_entry)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        proposed[name] = patch
        # The client renders only name/line_count/changes; before/after
        # summaries and a top-level asset copy are dead payload (#1724 C096/C097).
        line_count = row.get("line_count", 0)
        affected_lines += int(line_count)
        speakers.append({"name": name, "line_count": line_count, "changes": changes})
    return {"source_speaker": source_speaker,
            "speakers": speakers,
            "affected_speakers": len(speakers),
            "affected_lines": affected_lines,
            "voices": proposed}


def _ensure_single_voice_preview(request):
    with ExitStack() as stack:
        # Entry-stage admission failures (book state / voice lock) are
        # honest 409/503 refusals, not corrupt-data 400s; body-stage
        # corrupt JSON still reaches the route's 400 handler below.
        _enter_read_admission(stack, lambda: ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)),
                              lambda: file_lock(VOICE_CONFIG_PATH))
        snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH), allow_missing_script=True)
        book_token = get_book_snapshot_token(snapshot)
        if book_token != request.book_token:
            raise VoiceConfigConflict("Active book changed; reload voices before previewing")
        # Narrow JSON seam only: deep stored script JSON is corrupt data
        # (ValueError -> route 400). A RecursionError from the proposal
        # builder below is a programmer failure and must propagate.
        try:
            script = loads_bounded(snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH) if snapshot["script_bytes"] is not None else []
        except RecursionError as exc:
            raise ValueError("Active script JSON is too deeply nested") from exc
        config = snapshot["voices"]
        revision = get_voice_config_revision(config)
        if revision != request.revision:
            raise VoiceConfigConflict("Voice configuration changed; reload it before previewing")
        proposal = build_single_voice_proposal(config, script, request.source_speaker)
        # Echo the verified guards (recomputed values equal the request's
        # on success, so the echo is exact); no dead book_id payload.
        proposal.update({"book_token": book_token, "revision": revision})
        return proposal


def _apply_voice_seed_repair(request):
    with translate_voice_storage_errors(book=True), ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)))
            with file_lock(VOICE_CONFIG_PATH):
                snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH), allow_missing_script=True)
                if get_book_snapshot_token(snapshot) != request.book_token:
                    raise VoiceConfigConflict("Active book changed; reload voices before seeding")
                config = snapshot["voices"]
                if get_voice_config_revision(config) != request.revision:
                    raise VoiceConfigConflict("Voice configuration changed; reload it before seeding")
                changes = get_unseeded_voice_seed_changes(config)
        backup = None
        updated = config
        if changes:
            backup = f"{VOICE_CONFIG_PATH}.bak-{time.time_ns()}"
            updated = apply_voice_config_update(VOICE_CONFIG_PATH, apply_unseeded_voice_seeds,
                expected=config, expected_revision=request.revision, backup_path=backup)
        return {"status": "saved" if changes else "unchanged", "changes": changes,
                "backup": os.path.basename(backup) if backup else None,
                "revision": get_voice_config_revision(updated), "book_token": request.book_token}
