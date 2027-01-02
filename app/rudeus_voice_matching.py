"""LoRA and character trait inference, candidate ranking, allocation, and state voice source helpers (#4261)."""

import os
import re
from typing import List
from fastapi import HTTPException
from core import (
    DESIGNED_VOICES_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    _load_builtin_lora_manifest,
    _load_manifest,
)
from voice_manifest import get_adapter_id_alias_map, get_adapter_manifest_rows
from speaker_traits import (
    get_age_distance,
    get_library_age_group,
    get_normalized_age_group,
    get_normalized_gender,
)

from rudeus_voice_common import (
    _has_matching_clone_reference,
    _require_versions_dict,
    get_clone_reference_path,
    get_library_voice_config,
    logger,
)


def _is_matching_row(row, id_field: str) -> bool:
    """Keep damaged text out of both the model prompt and the fallback ranking."""
    return (isinstance(row, dict) and isinstance(row.get(id_field), str) and bool(row[id_field])
            and all(isinstance(row.get(field, ""), str)
                    for field in ("name", "description", "voice_profile", "gender", "age_group")))


def _get_matching_candidates(candidates):
    return [c for c in candidates if _is_matching_row(c, "adapter_id")]


def _get_matching_text(value: object) -> str:
    return value if isinstance(value, str) else ""


def get_state_voice_candidates():
    """Downloaded adapters plus playable saved Designer clone references."""
    from routers.voice_design import get_voice_asset_path
    from audio_validation import validate_generated_audio, GeneratedAudioError
    candidates = _build_lora_candidates(read_only=True)
    for row in _load_manifest(os.path.join(DESIGNED_VOICES_DIR, "manifest.json"), record_diagnostics=False):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            continue
        text = row.get("sample_text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            validate_generated_audio(get_voice_asset_path(DESIGNED_VOICES_DIR, row), "saved designed voice")
        except (HTTPException, GeneratedAudioError, OSError, ValueError) as error:
            logger.warning("Skipping unusable designed voice %s: %s", row["id"], error)
            continue
        description = row.get("description") if isinstance(row.get("description"), str) else ""
        name = row.get("name") if isinstance(row.get("name"), str) and row["name"] else row["id"]
        # Casting labels are explicit metadata; vocal style is not identity.
        age = get_normalized_age_group(row.get("age_group"))
        candidates.append({"adapter_id": "designed:" + row["id"], "type": "clone",
            "name": name, "gender": get_normalized_gender(row.get("gender")),
            "age_group": age, "description": description,
            "config": {"type": "clone", "ref_audio": "designed_voices/" + row["filename"],
                       "ref_text": text, "description": description,
                       "gender": get_normalized_gender(row.get("gender")), "reference_age_group": age}})
    return candidates


def get_state_candidate_age_distance(state_age, candidate):
    """Designer metadata retains child bands; adapters use legacy library bands."""
    age = candidate.get("age_group", "unknown")
    if candidate.get("type") == "clone":
        age = get_normalized_age_group(candidate.get("reference_age_group", age))
    else:
        state_age, age = get_library_age_group(state_age), get_library_age_group(age)
    return get_age_distance(state_age, age)


def get_state_voice_sources(state, speaker, entry, candidates, users, limit=6):
    """Ranked voices for one settled state (owner order, 2026-10-03): the
    character's own matching versions, then UNUSED library voices, then ones
    other characters use; generating a version is offered only if none fit."""
    candidates = [c for c in _get_matching_candidates(candidates)
                  if _get_matching_text(c.get("type"))
                  and (c["type"] != "clone" or _has_matching_clone_reference(c.get("config")))]
    age = get_library_age_group(state["age_group"])
    gender = state["gender"]
    versions = []
    reference_ages = {get_clone_reference_path(c["config"]["ref_audio"]): c["age_group"]
                      for c in candidates if c.get("type") == "clone"
                      and c.get("age_group", "unknown") != "unknown"}
    for version_id, version in sorted(_require_versions_dict(speaker, entry).items()):
        if not isinstance(version, dict):
            continue
        if version.get("type") == "clone" and "ref_audio" in version:
            if not _has_matching_clone_reference(version):
                continue
            if "reference_age_group" not in version:
                source_age = reference_ages.get(get_clone_reference_path(version["ref_audio"]))
                if source_age is not None:
                    version = {**version, "reference_age_group": source_age}
        version_age = get_normalized_age_group(version.get("age_group"))
        version_gender = version.get("gender") or "unknown"
        # A channel can be explicit even when its age is unknown. The route
        # verifies the exact version ID and evidence before offering it.
        persona = version.get("persona_state")
        same_channel = (age == "unknown" and "voice_channel" in state and isinstance(persona, dict)
                        and persona.get("voice_channel") == state["voice_channel"])
        if (get_state_candidate_age_distance(state["age_group"], {**version, "age_group": version_age}) <= 1
                and (version_age != "unknown" or same_channel)
                and version_gender in ("unknown", gender)):
            versions.append({"version_id": version_id, "age_group": version.get("age_group")})
    ranked = _rank_heuristic_candidates("", [{**c, "age_group": get_library_age_group(c.get("age_group", "unknown"))} for c in candidates],
                                        gender if gender in ("male", "female") else None, age, filter_gender=False)
    by_id = {c["adapter_id"]: c for c in candidates}
    ranked.sort(key=lambda key: (
        get_state_candidate_age_distance(state["age_group"], by_id[key]),
        0 if gender not in ("male", "female") or by_id[key].get("gender") == gender else 1))
    fitting = [by_id[i] for i in ranked
               if (by_id[i].get("gender") in ("unknown", gender) or gender not in ("male", "female"))
               and (age == "unknown" or (by_id[i].get("age_group", "unknown") != "unknown"
                                         and get_state_candidate_age_distance(state["age_group"], by_id[i]) <= 1))]
    def describe(candidate):
        return {"adapter_id": candidate["adapter_id"], "name": candidate.get("name") or candidate["adapter_id"],
                "gender": candidate.get("gender", "unknown"),
                "age_group": candidate.get("age_group", "unknown"),
                "used_by": [n for n in users.get(candidate["adapter_id"], []) if n != speaker],
                "config": get_library_voice_config(candidate)}
    fitting = [c for c in fitting if speaker not in users.get(c["adapter_id"], [])]
    unused = [describe(c) for c in fitting if not users.get(c["adapter_id"])][:limit]
    used = [describe(c) for c in fitting if users.get(c["adapter_id"])][:limit]
    return {"versions": versions, "library_unused": unused, "library_used": used,
            "offer_generate": not versions and not unused and not used}


# --- Auto-suggest best LoRA voice per character -------------------------------
def _infer_lora_gender(model):
    """Best-effort declared/profile gender; pitch is not identity evidence."""
    g = get_normalized_gender(model.get("gender"))
    if g in ("male", "female"):
        return g
    name_id = " ".join(_get_matching_text(model.get(key)) for key in ("name", "id")).lower()
    if re.search(r"(?:^|[_\s-])f(?:$|[_\s-]|emale)", name_id):
        return "female"
    if re.search(r"(?:^|[_\s-])m(?:$|[_\s-]|ale)", name_id):
        return "male"
    desc = (_get_matching_text(model.get("description")) or _get_matching_text(model.get("voice_profile"))).lower()
    if any(w in desc for w in ("alto", "soprano", "mezzo", "feminine", "woman", "girl")):
        return "female"
    if any(w in desc for w in ("baritone", "tenor", "bass", "masculine", "man", "boy")):
        return "male"
    return "unknown"


def _infer_character_gender(text):
    """Rough gender guess for a character from persona/style/sample text via pronoun counts."""
    t = _get_matching_text(text).lower()
    male = len(re.findall(r"\b(he|him|his|himself|man|men|boy|male|sir|mr|lord|king|father)\b", t))
    female = len(re.findall(r"\b(she|her|hers|herself|woman|women|girl|female|lady|mrs|ms|miss|queen|mother)\b", t))
    if male > female and male > 0:
        return "male"
    if female > male and female > 0:
        return "female"
    return "unknown"


AGE_GROUPS = ("child", "teen", "young_adult", "adult", "middle_aged", "elderly")


def _age_group_from_years(age):
    age = int(age)
    if age <= 12:
        return "child"
    if age <= 19:
        return "teen"
    if age <= 29:
        return "young_adult"
    if age <= 39:
        return "adult"
    if age <= 59:
        return "middle_aged"
    return "elderly"


def _infer_age_group(text):
    """Best-effort normalized apparent age from names, profiles, or dialogue."""
    value = _get_matching_text(text).lower().replace("-", " ").replace("_", " ")
    numeric = re.search(r"\b(?:aged?\s+(\d{1,3})|(\d{1,3})\s+years?\s+old)\b", value)
    if not numeric and re.fullmatch(r"\s*\d{1,3}\s*", value):
        numeric = re.match(r"\s*(\d{1,3})", value)
    if numeric:
        years = next(group for group in numeric.groups() if group is not None)
        if 1 <= int(years) <= 120:
            return _age_group_from_years(years)
    decade = re.search(r"\b([1-9])0s\b", value)
    if decade:
        return _age_group_from_years(int(decade.group(1)) * 10 + 5)
    patterns = (
        ("child", r"\b(child|kid|little boy|little girl|preteen|under ?1[0-2])\b"),
        ("teen", r"\b(teen|teenage|adolescent)\b"),
        ("young_adult", r"\b(young adult|young man|young woman|twent(?:y|ies))\b"),
        ("middle_aged", r"\b(middle aged|middle age|forties|fifties)\b"),
        ("elderly", r"\b(elderly|old man|old woman|senior|sixties|seventies|eighties)\b"),
        ("adult", r"\b(adult|grown man|grown woman|thirties)\b"),
    )
    return next((group for group, pattern in patterns if re.search(pattern, value)), "unknown")


def _infer_lora_age(model):
    age = model.get("age")
    years = str(age) if type(age) in (int, float) and age else _get_matching_text(age)
    explicit = (_get_matching_text(model.get("age_group")) or years).strip().lower().replace("-", "_").replace(" ", "_")
    if explicit in AGE_GROUPS:
        return explicit
    fields = ("name", "id", "description", "voice_profile")
    evidence = " ".join([years, *(_get_matching_text(model.get(k)) for k in fields)])
    return _infer_age_group(evidence)


def _infer_character_traits(name, profile, lines):
    """Infer traits with evidence priority: label, then persona.

    DIALOGUE IS NOT EVIDENCE ABOUT ITS SPEAKER. `_infer_character_gender`
    counts gendered words, and the words a character SPEAKS describe whoever
    they are talking about. Measured on the live book: Subaru's own 412 lines
    contain 46 feminine tokens against 27 masculine - "she" x20, "her" x11,
    "girl" x10 - because he spends the book talking to and about Emilia, Felt
    and Satella. He was classified female. So were ROM and Reinhard; Emilia
    came out male. The signal is inverted for exactly the characters who speak
    most, which is the ones that matter.

    It was rated "low" confidence, which correctly kept it out of the HARD
    gender filter - but `get_voice_allocation` still applies a soft penalty of
    3 against candidates whose gender differs from the inferred one, so a wrong
    guess actively pushed correct-gender voices down the ranking.

    Dropping the source leaves gender "unknown" when only dialogue is
    available, and "unknown" is handled correctly everywhere: no hard filter,
    no soft penalty. Determining gender properly needs coreference - which
    pronoun refers to whom - and that is BookNLP's or the LLM's job, not a
    regex over the wrong text.
    """
    sources = (("character label", name, "high"),
               ("existing persona/style", profile, "medium"))
    result = {"gender": "unknown", "gender_confidence": "unknown",
              "age_group": "unknown", "age_confidence": "unknown", "trait_evidence": ""}
    evidence = []
    for source, text, confidence in sources:
        if result["gender"] == "unknown":
            gender = _infer_character_gender(text)
            if gender != "unknown":
                result.update(gender=gender, gender_confidence=confidence)
                evidence.append(f"{source}: {gender}")
        if result["age_group"] == "unknown":
            age = _infer_age_group(text)
            if age != "unknown":
                result.update(age_group=age, age_confidence=confidence)
                evidence.append(f"{source}: {age.replace('_', ' ')}")
    result["trait_evidence"] = "; ".join(evidence) or "No explicit gender or age evidence"
    result["local_trait_evidence"] = result["trait_evidence"]
    result["llm_trait_evidence"] = ""
    return result


def _age_distance(character_age, voice_age):
    if character_age not in AGE_GROUPS or voice_age not in AGE_GROUPS:
        return 2
    return abs(AGE_GROUPS.index(character_age) - AGE_GROUPS.index(voice_age))


def _is_authoritative_confidence(confidence):
    return confidence in ("high", "medium")


def _is_stronger_authoritative_confidence(current, proposed):
    confidence_rank = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
    return (_is_authoritative_confidence(proposed)
            and confidence_rank.get(proposed, 0) > confidence_rank.get(current, 0))


def _build_lora_candidates(*, read_only=False):
    """Downloaded built-in + user-trained adapters with normalized fields for matching."""
    candidates = []
    builtins = _load_builtin_lora_manifest(refresh=False) if read_only else _load_builtin_lora_manifest()
    for m in builtins:
        if not _is_matching_row(m, "id") or not m.get("downloaded", False):
            continue
        candidates.append({
            "adapter_id": m["id"],
            "name": m.get("name") or m["id"],
            "type": "builtin_lora",
            "gender": _infer_lora_gender(m),
            "age_group": _infer_lora_age(m),
            "description": m.get("description") or m.get("voice_profile") or "",
        })
    def read_manifest(path):
        return _load_manifest(path, record_diagnostics=False) if read_only else _load_manifest(path)
    for m in get_adapter_manifest_rows(LORA_MODELS_DIR, LORA_MODELS_MANIFEST, read_manifest, read_only=read_only):
        if not _is_matching_row(m, "id"):
            continue
        candidates.append({
            "adapter_id": m["id"],
            "name": m.get("name") or m["id"],
            "type": "lora",
            "previous_ids": m.get("previous_ids", []),
            "gender": _infer_lora_gender(m),
            "age_group": _infer_lora_age(m),
            "description": m.get("description") or m.get("voice_profile") or "",
        })
    return candidates


def get_lora_candidate_id_map(candidates):
    """Read all current/historical identities from one admitted catalog snapshot."""
    return get_adapter_id_alias_map([
        {"id": c["adapter_id"], "previous_ids": c.get("previous_ids", [])}
        for c in candidates])


def _select_representative_lines(lines: List[str], limit: int) -> List[str]:
    """Sample dialogue across the whole book rather than only its beginning."""
    if len(lines) <= limit:
        return lines
    if limit <= 1:
        return [lines[0]]
    indices = [round(i * (len(lines) - 1) / (limit - 1)) for i in range(limit)]
    return [lines[i] for i in dict.fromkeys(indices)]


def get_voice_matching_profile(profile, config):
    """Add only user-saved vocal guidance, without altering character traits."""
    profile = _get_matching_text(profile)
    hint = config.get("voice_presentation") if isinstance(config, dict) else None
    if not isinstance(hint, str) or not hint.strip():
        return profile
    return f"User-confirmed voice presentation: {hint.strip()[:500]}. {profile}"


def _rank_heuristic_candidates(profile: object, candidates: List[dict], preferred_gender=None,
                               preferred_age="unknown", filter_gender=True) -> List[str]:
    profile = _get_matching_text(profile)
    candidates = _get_matching_candidates(candidates)
    gender = preferred_gender if preferred_gender in ("male", "female") else _infer_character_gender(profile)
    pool = candidates
    if filter_gender and gender != "unknown":
        pool = [c for c in candidates if c.get("gender") == gender] or candidates
    words = set(re.findall(r"[a-z]{4,}", profile.lower()))
    ranked = sorted(pool, key=lambda c: (
        _age_distance(preferred_age, c.get("age_group", "unknown")),
        0 if c.get("favorite") else 1,
        -len(words & set(re.findall(r"[a-z]{4,}", c.get("description", "").lower()))),
        c["adapter_id"]))
    return [c["adapter_id"] for c in ranked]


def get_voice_allocation(profile, candidates, initial_ranked, traits,
                         existing_adapter, usage, priority):
    """Pure compatibility/reuse decision; the caller owns usage mutation."""
    candidates = _get_matching_candidates(candidates)
    if not candidates:
        raise ValueError("No usable voices for allocation")
    cand_by_id = {c["adapter_id"]: c for c in candidates}
    hard_gender = (traits["gender"] != "unknown"
                   and _is_authoritative_confidence(traits["gender_confidence"]))
    hard_age = _is_authoritative_confidence(traits["age_confidence"])
    gender_matches = [c for c in candidates if c.get("gender") == traits["gender"]]
    gender_fallback = hard_gender and not gender_matches
    ranked = [adapter_id for adapter_id in initial_ranked
              if isinstance(adapter_id, str) and adapter_id in cand_by_id]
    for adapter_id in _rank_heuristic_candidates(
            profile, candidates, traits["gender"],
            traits["age_group"] if hard_age else "unknown",
            filter_gender=False):
        if adapter_id not in ranked:
            ranked.append(adapter_id)
    rank_order = {adapter_id: index for index, adapter_id in enumerate(ranked)}

    def allocation_score(adapter_id):
        candidate = cand_by_id[adapter_id]
        candidate_gender = candidate.get("gender", "unknown")
        hard_gender_tier = 0
        soft_gender_penalty = 0
        if hard_gender:
            if candidate_gender != traits["gender"]:
                hard_gender_tier = 1 if candidate_gender == "unknown" else 2
        elif traits["gender"] != "unknown" and candidate_gender != traits["gender"]:
            soft_gender_penalty = 1 if candidate_gender == "unknown" else 3
        distance = _age_distance(traits["age_group"], candidate.get("age_group", "unknown"))
        age_penalty = distance * (100 if hard_age else 1)
        reuse_penalty = 100 if priority == "major" else 2
        # A starred voice beats a non-favorite ranked above it (one rank step
        # is 10) but never a hard age or gender mismatch (100 / the tier).
        favorite_bonus = -25 if candidate.get("favorite") else 0
        compatibility_and_reuse = (
            rank_order[adapter_id] * 10 + age_penalty + soft_gender_penalty
            + favorite_bonus
            + usage.get(adapter_id, {}).get("character_count", 0) * reuse_penalty)
        return hard_gender_tier, compatibility_and_reuse, adapter_id

    ranked.sort(key=allocation_score)
    existing_adapter = _get_matching_text(existing_adapter)
    if existing_adapter in cand_by_id:
        chosen_id, is_new_identity = existing_adapter, False
    else:
        chosen_id = ranked[0]
        is_new_identity = True
    chosen = cand_by_id[chosen_id]
    existing_trait_mismatch = bool(existing_adapter and (
        (_is_authoritative_confidence(traits["gender_confidence"])
         and traits["gender"] != "unknown"
         and chosen.get("gender") not in (traits["gender"], "unknown"))
        or (_is_authoritative_confidence(traits["age_confidence"])
            and _age_distance(traits["age_group"], chosen.get("age_group", "unknown")) >= 3)))
    return chosen_id, ranked, is_new_identity, gender_fallback, existing_trait_mismatch
