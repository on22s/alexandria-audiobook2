"""Voice suggestion orchestration and bulk application helpers for voice routes (#4261)."""

from contextlib import ExitStack
import copy
import json
import os
from json_depth import SCRIPT_MAX_JSON_DEPTH
from book_state_transaction import ensure_book_state, get_book_snapshot, get_book_snapshot_token
from typing import Any, Dict, Optional
from fastapi import HTTPException
from config_settings import load_app_config
from voice_config_store import ensure_voice_config_storable, get_voice_config_write_options
from speaker_identity import get_normalized_speaker_label
from core import (
    CAST_MAJOR_LINE_THRESHOLD,
    CONFIG_PATH,
    LLMConfigError,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    VOICE_LIBRARY_PATH,
    _load_voice_library,
    _make_library_entry,
    _make_llm_client,
    _norm_name,
    _script_line_counts,
    _warn_corrupted_json,
    get_active_book_id,
    get_cast_adapter_usage,
    get_cast_importance_order,
    get_cast_member_key,
    get_cast_storage_pool,
    get_library_pool,
    get_script_line_counts,
    get_stored_member_key,
    get_trait_assignment_metadata,
    require_readable_cast,
)
from lmstudio_settings import get_active_llm_config, get_current_status, get_effective_max_tokens
from voice_storage import _lock_voice_library, translate_book_storage_errors, translate_voice_storage_errors
from tts import get_lora_served_instruct, voice_category
from replaced_voice_lines import get_speaking_card, get_voice_card_entry
from speaker_traits import get_persona_state_entries, is_state_version_current
from json_metadata import extract_bounded_json_object
from utils import atomic_json_write_pair, character_voice_seed, secure_filename
from voice_collisions import get_person_key
from voice_candidates import get_card_with_seeds

from rudeus_voice_schemas import SuggestVoicesRequest
from rudeus_voice_common import (
    _get_voice_with_checked_archive,
    _has_damaged_candidates,
    _read_voice_json,
    _refuse_damaged_candidates,
    _refuse_unverified_adapter_identity,
    _require_versions_dict,
    _voice_adapter_identity_same,
    get_script_speaker,
    logger,
    require_current_state_target,
)
from rudeus_voice_mutations import _apply_book_voice_update
from rudeus_voice_save_preview import get_masking_override_changes, get_masking_voice_overrides
from rudeus_voice_matching import (
    AGE_GROUPS,
    _build_lora_candidates,
    _get_matching_text,
    _infer_character_traits,
    _is_authoritative_confidence,
    _is_stronger_authoritative_confidence,
    _rank_heuristic_candidates,
    _select_representative_lines,
    get_lora_candidate_id_map,
    get_voice_allocation,
    get_voice_matching_profile,
)


def _get_verified_lora_catalog():
    try:
        catalog = _build_lora_candidates()
        identities = get_lora_candidate_id_map(catalog)
    except (ValueError, OSError) as exc:
        _refuse_unverified_adapter_identity(exc)
    return catalog, identities


def _get_assigned_lora_adapter_id(card):
    adapter_id = card.get("adapter_id") if isinstance(card, dict) else None
    if not isinstance(adapter_id, str) or not adapter_id or voice_category(card) != "lora":
        return None
    return adapter_id


def _refuse_invalid_suggestion_script():
    raise HTTPException(status_code=400, detail="Script is not valid JSON.")


def _get_suggestion_line_counts():
    try:
        return _script_line_counts()
    except RecursionError:
        _refuse_invalid_suggestion_script()


def _suggest_voices_impl(request: SuggestVoicesRequest):
    # Sync implementation that makes a blocking LLM call and file I/O.
    # Called via asyncio.to_thread from the async endpoint above.
    data_dir = os.path.dirname(SCRIPT_PATH)
    with translate_book_storage_errors(), ensure_book_state(data_dir):
        if not os.path.exists(SCRIPT_PATH):
            raise HTTPException(status_code=400, detail="No script found. Generate a script first.")

        try:
            script = _read_voice_json(SCRIPT_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH)
        except (json.JSONDecodeError, ValueError):
            _refuse_invalid_suggestion_script()
        if not isinstance(script, list):
            _refuse_invalid_suggestion_script()

        # Existing config (for persona descriptions/styles + only_unset filtering)
        voice_config = {}
        if os.path.exists(VOICE_CONFIG_PATH):
            try:
                voice_config = _read_voice_json(VOICE_CONFIG_PATH)
                if not isinstance(voice_config, dict):
                    raise ValueError("Voice config must be an object")
            except (json.JSONDecodeError, ValueError) as e:
                _warn_corrupted_json("voice config", VOICE_CONFIG_PATH, "treating as empty", e)
                voice_config = {}

        snapshot = get_book_snapshot(data_dir, allow_missing_script=True, include_voices=False)
        book_token = get_book_snapshot_token(snapshot)
        book_id = get_active_book_id()
        line_counts = _get_suggestion_line_counts()
        if request.state_version:
            state_characters = request.characters or []
            if len(state_characters) != 1:
                raise HTTPException(status_code=409, detail="State suggestions require the current book and one character")
            speaker = state_characters[0]
            target = require_current_state_target(speaker, request.state_version, request.book_token,
                                                  script=script, snapshot_token=book_token)
            _, speaker_entry = get_voice_card_entry(voice_config, speaker, same_person_only=True)
            version = _require_versions_dict(speaker, speaker_entry).get(request.state_version)
            if not is_state_version_current(version, target):
                raise HTTPException(status_code=409, detail="Generate the current state persona before suggesting voices")
            script = get_persona_state_entries(script, target)
            voice_config = {speaker: copy.deepcopy(version)}
            line_counts = get_script_line_counts(script)

    # Collect every per-character dialogue line so counts are accurate; sample
    # representative lines across the book only when building the prompt.
    samples = {}
    seen_lines = {}
    for entry in script:
        speaker = get_script_speaker(entry)
        if not speaker:
            continue
        raw_text = entry.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if not speaker or not text:
            continue
        lines = samples.setdefault(speaker, [])
        seen = seen_lines.setdefault(speaker, set())
        if text not in seen:
            seen.add(text)
            lines.append(text)
    if not samples:
        return {"method": "none", "suggestions": {}, "message": "No characters found in script."}

    candidates, identities = _get_verified_lora_catalog()
    if not candidates:
        raise HTTPException(status_code=400, detail="No downloaded LoRA voices available. Download a built-in voice or train an adapter first.")

    line_limit = max(1, min(int(request.max_lines or 8), 30))
    lib = _load_voice_library()
    favorites = {identities.get(os.path.normcase(name), name)
                 for name in lib.get("favorites") or []}
    for c in candidates:
        c["favorite"] = c["adapter_id"] in favorites
    cast_name = (request.cast or "").strip() or None
    if cast_name and cast_name not in lib["casts"]:
        raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found.")
    if cast_name:
        require_readable_cast(lib, cast_name)
    cast_pools = [get_library_pool(lib, cast_name)[0], get_library_pool(lib)[0]] if cast_name else []
    usage = get_cast_adapter_usage(lib, cast_name, identities)

    # Build profiles in importance order: narrator, then most dialogue lines.
    # A provided selector scopes the run even when it filtered down to nothing,
    # so an all-silent request returns no suggestions instead of widening to
    # the whole cast (#2464 A3). An omitted or explicitly empty list still
    # means "every character", main's public contract for this route.
    entries = [name for name in (request.characters or [])
               if isinstance(name, str) and name.strip()]
    selection_provided = bool(entries)
    requested = {name.strip() for name in entries
                 if get_normalized_speaker_label(name)}
    characters: dict[str, dict[str, Any]] = {}
    ordered_names = get_cast_importance_order(
        [name for name in samples if not selection_provided or name in requested],
        {name: len(lines) for name, lines in samples.items()})
    for speaker in ordered_names:
        lines = samples[speaker]
        resolved_key, resolved_cfg = get_voice_card_entry(voice_config, speaker, same_person_only=True)
        if request.only_unset:
            existing = get_speaking_card(resolved_key, voice_config) if resolved_key is not None else {}
            if _get_assigned_lora_adapter_id(existing):
                continue
        cfg = resolved_cfg if isinstance(resolved_cfg, dict) else {}
        persona_bits = (cfg.get(key) for key in ("description", "character_style", "default_style"))
        profile = " ".join(bit for bit in persona_bits if isinstance(bit, str) and bit)
        traits = _infer_character_traits(speaker, profile, lines)
        count = line_counts.get(speaker, len(lines))
        try:
            member_key = get_cast_member_key(speaker, book_id)
        except ValueError:
            member_key = None
        if member_key and cast_name:
            for pool in cast_pools:
                if get_stored_member_key(pool, member_key) in pool:
                    member_key = get_stored_member_key(pool, member_key)
                    break
        characters[speaker] = {
            "profile": profile,
            "voice_matching_profile": get_voice_matching_profile(profile, cfg),
            "lines": _select_representative_lines(lines, line_limit),
            "line_count": count,
            "priority": "major" if _norm_name(speaker) == "narrator" or count >= CAST_MAJOR_LINE_THRESHOLD else "minor",
            "member_key": member_key,
            **traits,
        }

    if not characters:
        return {"method": "none", "suggestions": {}, "message": "No characters to suggest (all already set)."}

    # When only filling unset roles, already-configured current-book roles are
    # fixed assignments and must contribute to reuse pressure unless the same
    # identity is already represented in the selected cast.
    if request.only_unset:
        cast_members = cast_pools[0] if cast_name else {}
        for name, cfg in voice_config.items():
            adapter_id = _get_assigned_lora_adapter_id(cfg)
            if not adapter_id:
                continue
            adapter_id = identities.get(os.path.normcase(adapter_id), adapter_id)
            try:
                key = get_stored_member_key(cast_members, get_cast_member_key(name, book_id))
            except (ValueError, HTTPException):
                continue  # no key, or several members already are this speaker
            if key in cast_members:
                continue
            item = usage.setdefault(adapter_id, {"character_count": 0, "total_lines": 0, "characters": []})
            item["character_count"] += 1
            item["total_lines"] += line_counts.get(name, 0)
            item["characters"].append(name)

    cand_by_id = {c["adapter_id"]: c for c in candidates}
    suggestions = {}
    rankings = {}
    style_by_name = {}
    reason_by_name = {}
    method = "heuristic"
    llm_warning = None

    # --- Try LLM ranking first ---
    try:
        # don't let a stuck model hang the worker thread forever
        client, model_name = _make_llm_client(timeout=120)

        voice_catalog = "\n".join(
            f'- id="{c["adapter_id"]}" | name="{c["name"][:50]}" | gender={c.get("gender", "unknown")} | age={c.get("age_group", "unknown")} | favorite={"yes" if c.get("favorite") else "no"} | series_use={usage.get(c["adapter_id"], {}).get("character_count", 0)} | description: {(c["description"] or "(none)")[:80]}'
            for c in candidates
        )
        system_prompt = (
            "You are a casting director matching narrated audiobook characters to available LoRA TTS voices. "
            "For each character, rank up to three fitting voice ids and write concise TTS delivery guidance based only on the book text. "
            "The style should describe cadence, energy, formality, confidence, and supported emotion; do not invent biography or accent. "
            "Infer gender and broad apparent age only when supported by the supplied book evidence. "
            "User-confirmed voice presentation guides vocal matching, not gender or age inference; a lower female voice remains female. "
            "Known character gender must match voice gender; prefer the closest available age group. "
            "Among compatible voices, prefer one marked favorite=yes. "
            "Only use provided voice ids. Return every requested character in the structured response."
        )
        casting_schema = {
            "name": "audiobook_casting",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "characters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "ranked_adapter_ids": {
                                    "type": "array", "items": {"type": "string"},
                                    "minItems": 1, "maxItems": 3,
                                },
                                "character_style": {"type": "string"},
                                "reason": {"type": "string"},
                                "character_gender": {"type": "string", "enum": ["male", "female", "unknown"]},
                                "age_group": {"type": "string", "enum": ["child", "teen", "young_adult", "adult", "middle_aged", "elderly", "unknown"]},
                                "trait_evidence": {"type": "string"},
                                "trait_confidence": {"type": "string", "enum": ["high", "medium", "low", "unknown"]},
                            },
                            "required": ["name", "ranked_adapter_ids", "character_style", "reason", "character_gender", "age_group", "trait_evidence", "trait_confidence"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["characters"],
                "additionalProperties": False,
            },
        }
        character_items = list(characters.items())
        from llm_provider import get_effective_authorization
        full_cfg = load_app_config(CONFIG_PATH)
        llm_cfg = get_active_llm_config(full_cfg)
        status = get_current_status(
            full_cfg.get("llm_mode", "local"), llm_cfg.get("base_url", ""),
            model_name, (full_cfg.get("llm_remote_ssh") or "").strip(),
            use_cache=True, api_key=llm_cfg.get("api_key"),
            authorization=get_effective_authorization(llm_cfg), llm_config=llm_cfg)
        for start in range(0, len(character_items), 2):
            batch = character_items[start:start + 2]
            char_block = "\n\n".join(
                f'CHARACTER: {name}\nLines: {info["line_count"]} ({info["priority"]})\nCurrent trait estimate: gender={info["gender"]}, age={info["age_group"]}\nPersona/style and user-confirmed voice presentation: {(info["voice_matching_profile"] or "(none)")[:800]}\nSample lines:\n'
                + "\n".join(f'  - "{ln[:140]}"' for ln in info["lines"])
                for name, info in batch
            )
            user_prompt = f"AVAILABLE VOICES:\n{voice_catalog}\n\nCHARACTERS:\n{char_block}"
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            effective_max = get_effective_max_tokens(
                2600, status.get("context_length"), messages, hard_max=12000)
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                response_format={"type": "json_schema", "json_schema": casting_schema},
                temperature=0.3,
                max_tokens=effective_max,
                timeout=120,
            )
            raw = response.choices[0].message.content or ""
            parsed = extract_bounded_json_object(raw)
            if parsed is None:
                finish_reason = response.choices[0].finish_reason
                logger.warning("Unparseable casting response (%s) preview: %s", finish_reason, raw[:500])
                raise ValueError(f"Could not parse a JSON object from casting batch ({len(raw)} chars)")
            parsed_items = parsed.get("characters", []) if isinstance(parsed, dict) else []
            if not isinstance(parsed_items, list):
                raise ValueError("Casting characters must be a JSON array")
            parsed_by_name = {
                item.get("name"): item for item in parsed_items
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            }
            for name, _info in batch:
                pick = parsed_by_name.get(name)
                if isinstance(pick, dict):
                    ranked = pick.get("ranked_adapter_ids") or ([pick.get("adapter_id")] if pick.get("adapter_id") else [])
                    if not isinstance(ranked, list):
                        continue
                    valid_ranked = list(dict.fromkeys(
                        i for i in ranked if isinstance(i, str) and i in cand_by_id))
                    if not valid_ranked or any(
                            pick.get(field) is not None and not isinstance(pick[field], str)
                            for field in ("character_style", "reason", "trait_evidence",
                                          "trait_confidence", "character_gender", "age_group")):
                        continue
                    rankings[name] = valid_ranked
                    style_by_name[name] = (pick.get("character_style") or "").strip()[:500]
                    reason_by_name[name] = (pick.get("reason") or "").strip()[:240]
                    info = characters[name]
                    llm_confidence = pick.get("trait_confidence", "unknown")
                    llm_gender = pick.get("character_gender")
                    llm_age = pick.get("age_group")
                    accepted_traits = []
                    rejected_conflict = False
                    if (llm_gender in ("male", "female")
                            and _is_stronger_authoritative_confidence(
                                info["gender_confidence"], llm_confidence)):
                        info["gender"] = llm_gender
                        info["gender_confidence"] = llm_confidence
                        accepted_traits.append(f"gender={llm_gender}")
                    elif llm_gender in ("male", "female") and llm_gender != info["gender"]:
                        rejected_conflict = True
                    if (llm_age in AGE_GROUPS
                            and _is_stronger_authoritative_confidence(
                                info["age_confidence"], llm_confidence)):
                        info["age_group"] = llm_age
                        info["age_confidence"] = llm_confidence
                        accepted_traits.append(f"age={llm_age.replace('_', ' ')}")
                    elif llm_age in AGE_GROUPS and llm_age != info["age_group"]:
                        rejected_conflict = True
                    info["llm_trait_evidence"] = (pick.get("trait_evidence") or "")[:300]
                    if accepted_traits and info["llm_trait_evidence"]:
                        llm_evidence = ("LM accepted " + ", ".join(accepted_traits)
                                        if rejected_conflict else f"LM: {info['llm_trait_evidence']}")
                        info["trait_evidence"] = (
                            f"Local: {info['local_trait_evidence']}; {llm_evidence}")[:300]
    except LLMConfigError as e:
        # Config issue (e.g. base_url rejected by _validate_local_llm_base_url) -
        # surface to the UI instead of silently falling back to heuristic.
        llm_warning = str(e)
    except Exception as e:
        logger.warning(f"LLM voice suggestion failed, falling back to heuristic: {e}")
        llm_warning = str(e)

    llm_ranked_names = {name for name in characters if rankings.get(name)}
    heuristic_characters = [name for name in characters if name not in llm_ranked_names]
    if heuristic_characters:
        fallback_warning = ("LLM omitted or returned unusable rankings; deterministic ranking used for: "
                            + ", ".join(heuristic_characters))
        llm_warning = (llm_warning + ". " + fallback_warning) if llm_warning else fallback_warning
    method = ("llm" if not heuristic_characters else
              "mixed" if llm_ranked_names else "heuristic")

    # Fill missing rankings/styles deterministically, then allocate in priority
    # order while updating reuse counts after every new distinct character.
    person_adapters: dict[tuple, str] = {}
    for name, info in characters.items():
        profile_text = " ".join([name, info["profile"]] + info["lines"])
        if not rankings.get(name):
            rankings[name] = _rank_heuristic_candidates(
                profile_text, candidates, info["gender"],
                info["age_group"] if _is_authoritative_confidence(info["age_confidence"]) else "unknown",
                filter_gender=_is_authoritative_confidence(info["gender_confidence"]))
        if not style_by_name.get(name):
            style_by_name[name] = info["profile"] or "Natural delivery matching the character's dialogue and role in this book."
        if not reason_by_name.get(name):
            reason_by_name[name] = "Deterministic compatibility and series-diversity ranking"

        existing_member = None
        if cast_name and info["member_key"]:
            existing_member = next((pool[info["member_key"]] for pool in cast_pools if pool.get(info["member_key"])), None)
        existing_adapter = ((existing_member or {}).get("config") or {}).get("adapter_id")
        if existing_adapter:
            existing_adapter = identities.get(os.path.normcase(existing_adapter), existing_adapter)
        person_key = get_person_key(name)
        if not existing_adapter and person_key and person_key in person_adapters:
            existing_adapter = person_adapters[person_key]
        (chosen_id, ranked, is_new_identity, gender_fallback,
         existing_trait_mismatch) = get_voice_allocation(
            profile_text, candidates, rankings[name], info, existing_adapter,
            usage, info["priority"])
        if person_key:
            person_adapters.setdefault(person_key, chosen_id)
        before = usage.get(chosen_id, {}).get("character_count", 0)
        if is_new_identity:
            usage.setdefault(chosen_id, {"character_count": 0, "total_lines": 0, "characters": []})
            usage[chosen_id]["character_count"] += 1
            usage[chosen_id]["total_lines"] += info["line_count"]
            usage[chosen_id]["characters"].append(name)
        chosen = cand_by_id[chosen_id]
        suggestions[name] = {
            "method": "llm" if name in llm_ranked_names else "heuristic",
            "adapter_id": chosen_id, "adapter_name": chosen["name"], "type": chosen["type"],
            "ranked_adapter_ids": ranked,
            "character_style": style_by_name[name], "reason": reason_by_name[name],
            "line_count": info["line_count"], "priority": info["priority"], "book_id": book_id,
            "book_token": book_token, "state_version": request.state_version,
            "cast_member_key": info["member_key"], "reuse_count_before": before,
            "reuse_count_after": before + (1 if is_new_identity else 0),
            "reused": before > 0 and is_new_identity,
            "forced_reuse": info["priority"] == "major" and before > 0 and all(usage.get(i, {}).get("character_count", 0) > 0 for i in ranked),
            "character_gender": info["gender"], "character_age_group": info["age_group"],
            "voice_gender": chosen.get("gender", "unknown"),
            "voice_age_group": chosen.get("age_group", "unknown"),
            "trait_evidence": info["trait_evidence"],
            "local_trait_evidence": info["local_trait_evidence"],
            "llm_trait_evidence": info["llm_trait_evidence"],
            "gender_confidence": info["gender_confidence"],
            "age_confidence": info["age_confidence"],
            "gender_fallback": gender_fallback,
            "existing_trait_mismatch": existing_trait_mismatch,
        }

    return {"method": method, "suggestions": suggestions, "candidate_count": len(candidates),
            "favorites": sorted(favorites),
            "adapter_usage": usage, "book_id": book_id, "cast": cast_name,
            "major_line_threshold": CAST_MAJOR_LINE_THRESHOLD, "llm_warning": llm_warning,
            "heuristic_characters": heuristic_characters}


def _apply_voice_suggestions(suggestions: Dict[str, dict], cast_name: Optional[str],
                             clear_overrides: bool = False) -> dict:
    if any(value.get("state_version") for value in suggestions.values()):
        raise HTTPException(status_code=409, detail="State suggestions must be saved and selected on their state card")
    catalog, identities = _get_verified_lora_catalog()
    candidates = {c["adapter_id"]: c for c in catalog}
    with translate_voice_storage_errors(book=True), ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(os.path.dirname(SCRIPT_PATH)))
        counts = _get_suggestion_line_counts()
        book_id = get_active_book_id()
        if cast_name and not book_id:
            raise HTTPException(status_code=400, detail="Active book identity is required to save suggestions to a cast.")

        with _lock_voice_library(VOICE_LIBRARY_PATH):
            current_token = None
            if any(value.get("book_token") is not None for value in suggestions.values()):
                with translate_book_storage_errors():
                    current_token = get_book_snapshot_token(get_book_snapshot(
                        os.path.dirname(SCRIPT_PATH), allow_missing_script=True, include_voices=False))
            lib = _load_voice_library(for_update=bool(cast_name))
            if cast_name and cast_name not in lib["casts"]:
                raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found.")
            if cast_name:
                require_readable_cast(lib, cast_name)
            applied = []
            blocked = []
            cleared = []
            left_out = []
            def update(current_config):
                voice_config = copy.deepcopy(current_config)
                pools = (get_library_pool(lib)[0], get_library_pool(lib, cast_name)[0]) if cast_name else None
                usage = get_cast_adapter_usage(lib, cast_name, identities, pools)
                for character, suggestion in suggestions.items():
                    if character not in counts:
                        continue
                    if suggestion.get("book_token") is not None and suggestion["book_token"] != current_token:
                        raise HTTPException(status_code=409, detail="Active book changed; generate voice suggestions again")
                    suggestion_book_id = secure_filename(suggestion.get("book_id") or "")
                    if suggestion_book_id != secure_filename(book_id or ""):
                        raise HTTPException(status_code=409, detail=(
                            f"Suggestion for '{character}' belongs to a different book. Generate suggestions again."))
                    adapter_id = suggestion.get("adapter_id")
                    if adapter_id:
                        adapter_id = identities.get(os.path.normcase(adapter_id), adapter_id)
                    candidate = candidates.get(adapter_id)
                    if not candidate:
                        raise HTTPException(status_code=400, detail=f"Unknown or unavailable LoRA adapter: {adapter_id}")
                    style = (suggestion.get("character_style") or "").strip()[:500]
                    _, existing_cfg = get_voice_card_entry(voice_config, character, same_person_only=True)
                    if existing_cfg is not None and not isinstance(existing_cfg, dict):
                        _refuse_damaged_candidates(character)
                    cfg = copy.deepcopy(existing_cfg) if existing_cfg is not None else {}
                    if cast_name:  # The cast copies the manual versions out of this history.
                        _require_versions_dict(character, cfg)
                    override = get_masking_voice_overrides(character, cfg)
                    if override and not clear_overrides:
                        blocked.append(override)
                        continue
                    # Stable per character, so a voice is one draw for the
                    # whole book rather than a fresh draw per line.
                    seed = str(character_voice_seed(character))
                    # Save the voice being replaced, as "Use" does (#3745). Those
                    # that play with its seed keep it (#3746).
                    storable = True
                    try:
                        ensure_voice_config_storable(cfg)  # the saved copy keeps every field
                        damaged = _has_damaged_candidates(cfg)
                    except ValueError:
                        damaged, storable = True, False
                    if damaged:
                        file = os.path.basename(VOICE_CONFIG_PATH)
                        # One damaged card never stops the others, unless the file can't be written with it.
                        if storable and len(suggestions) > 1:
                            left_out.append(f'The voice of "{character}" stays, because its saved voices are damaged. '
                                            f"Restore {file} from a backup, then apply the suggestion again.")
                            continue
                        _refuse_damaged_candidates(character)
                    cfg = get_card_with_seeds(character, _get_voice_with_checked_archive(character, cfg), seed, "global")
                    if override:
                        # Confirmed: make the suggestion effective. Saved
                        # versions stay as history; only what selects
                        # another voice is cleared (the one shared verdict
                        # above). A narrator strategy is RESET, not dropped:
                        # "global" is the stored spelling the single-voice
                        # apply writes, and the reset is reported below with
                        # that path's own wording.
                        for key in ("alias_of", "alias", "version_timeline", "active_version"):
                            cfg.pop(key, None)
                        if override.get("narrator_strategy"):
                            cfg["narrator_strategy"] = "global"
                        cleared.append({"character": character,
                                        "changes": get_masking_override_changes(override)})
                    cfg.pop("active_candidate", None)
                    cfg.pop("active_version", None)
                    # DS3010: a genuine adapter replacement clears the
                    # unrelated old pin; the same adapter keeps it.
                    is_same_adapter = _voice_adapter_identity_same(
                        cfg.get("type") or "custom", cfg.get("adapter_id"),
                        candidate["type"], adapter_id)
                    if not is_same_adapter:
                        cfg["adapter_generation_sha256"] = None
                    # Clear stale legacy default_style when switching onto a LoRA voice,
                    # matching Voices tab save behavior (#4460, #4507). Clearing it resets finished audio, so it
                    # stays if this adapter is already read in this style and nobody hears the default (#4596).
                    if cfg.get("default_style") is not None and not (
                            is_same_adapter and cfg.get("character_style") == style
                            == get_lora_served_instruct(cfg, "")):
                        cfg["default_style"] = ""
                    cfg.update({
                        "type": candidate["type"], "adapter_id": adapter_id,
                        "adapter_path": (f"builtin_lora/{adapter_id}" if candidate["type"] == "builtin_lora"
                                         else f"lora_models/{adapter_id}"),
                        "character_style": style,
                        "seed": seed,
                        **get_trait_assignment_metadata(suggestion),
                    })
                    cfg["persona_voice_audit"] = {
                        "persona_ref": cfg.get("persona_ref"),
                        "persona_description": _get_matching_text(cfg.get("description"))[:1000],
                        "voice_adapter_id": adapter_id,
                        "suggestion_reason": (suggestion.get("reason") or "")[:240],
                    }
                    voice_config[character] = cfg

                    if cast_name and pools is not None:
                        try:
                            key = get_cast_member_key(character, book_id)
                        except ValueError as e:
                            raise HTTPException(status_code=400, detail=str(e)) from e
                        members = get_cast_storage_pool(lib, cast_name, character)
                        key = get_stored_member_key(members, key)
                        casting = {
                            "priority": suggestion.get("priority"),
                            "suggestion_reason": (suggestion.get("reason") or "")[:240],
                            "reuse_count_when_assigned": usage.get(adapter_id, {}).get("character_count", 0),
                            **get_trait_assignment_metadata(suggestion),
                        }
                        members[key] = _make_library_entry(
                            character, cfg, counts[character], book_id, casting, members.get(key))
                        pools[0 if members is lib["shared"] else 1][key] = members[key]
                        usage = get_cast_adapter_usage(lib, cast_name, identities, pools)
                    applied.append(character)
                # Validate the FINAL proposed library INSIDE the
                # transform, after lib-only values (e.g. an untyped
                # suggestion.priority) are constructed but before
                # _apply_book_voice_update invalidates chunks or any
                # publisher writes either file. The voice-map validator
                # cannot see library-only fields, so a nonfinite/deep
                # priority must refuse here as a clear 400 with every
                # file byte-identical.
                if blocked:
                    # Refuse before anything is written: the client confirms
                    # and retries with clear_overrides (#1800).
                    names = ", ".join(item["character"] for item in blocked)
                    raise HTTPException(status_code=409, detail={
                        "code": "voice_overrides", "overrides": blocked,
                        "message": (f"An alias, voice timeline or narrator strategy keeps another voice "
                                    f"in effect for {names}. "
                                    "Confirm to clear it so the suggested voice is used.")})
                if cast_name:
                    try:
                        ensure_voice_config_storable(lib)
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=str(exc)) from exc
                    get_voice_config_write_options(voice_config, VOICE_CONFIG_PATH, needs_indents=True)
                return voice_config

            def publish_pair(updated, path):
                atomic_json_write_pair(updated, path, lib, VOICE_LIBRARY_PATH)

            _apply_book_voice_update(update, publish=publish_pair if cast_name else None)
    return {"applied": applied, "count": len(applied), "cleared_overrides": cleared, "warnings": left_out,
            "cast": cast_name, "book_id": book_id,
            "adapter_usage": get_cast_adapter_usage(lib, cast_name, identities)}
