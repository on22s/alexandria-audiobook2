"""Batch discovery, character reference files, preview synthesis, and advanced persona compilation."""

import os
import sys
import json
import copy
import time
import re
import shutil
import tempfile
import hashlib
import persona_ref_check
from json_depth import loads_bounded
from contextlib import suppress
from decimal import Decimal
from math import isfinite
from typing import Any
from generate_script import call_llm_for_object, split_failed_chunk
from tts import VERSION_OVERLAY_EXCLUDED, sanitize_filename
from voice_candidates import describe_candidate_transition, get_entry_with_current_candidate
from casting_catalog import get_persona_clone_entry
from replaced_voice_lines import get_card_for_new_voice, get_speaking_card, get_voice_card_entry
from json_metadata import safe_load_json
from utils import atomic_json_write as _atomic_json_write
from review_startup import get_safe_error, get_safe_file_name
from persona_prompts import PERSONA_ADVANCED_PROMPT
from persona_validation import (
    validate_persona_payload,
    get_reference_samples,
    get_design_text_candidates,
    DESIGN_TEXT_MIN_CHARS,
    DESIGN_TEXT_MAX_CHARS,
    get_selectable_design_texts,
    validate_compiled_persona_payload,
    get_ref_choice_candidates,
)
from speaker_traits import (
    get_persona_state_targets,
    get_persona_state_entries,
    get_state_version_identity,
    is_state_version_current,
)
from speaker_identity import get_case_folded, get_normalized_speaker_label
from elinalise_speaker_aliases import (
    _is_card_voice_set,
    _resolve_to_canonical,
    has_old_link_to_a_voice,
)
from elinalise_persona_llm import (
    DEFAULT_CONTEXT_LINES,
    PERSONA_CUE_INSTRUCTIONS,
    get_voice_design_system_message,
    PersonaContextRecoveryError,
    _as_list,
    _batch_entries,
    _collect_ref_narration,
    _entry_speaker,
    _entry_text,
    _persona_attempt_observer,
    _persona_params,
    _unique_extend,
    get_persona_context_limit,
    pick_ref_text,
    request_persona_with_evidence,
)


def get_persona_reference_basename(label, readable_bytes=16):
    label = label or "unknown"
    # Sanitization loses identity (ALICE/BOB and ALICE&BOB both become alice_bob).
    # Hash the exact canonical label; alias policy is decided before this point.
    safe = sanitize_filename(label).encode("utf-8")[:readable_bytes].decode("utf-8", errors="ignore")
    identity = hashlib.sha256(label.encode("utf-8")).hexdigest()
    return f"{safe}_{identity}"


def get_persona_refs_dir(root, book_id):
    """The folder with every generation of one book's persona files."""
    return os.path.join(root, "persona_refs", get_persona_reference_basename(book_id, readable_bytes=8))


def _character_ref_path(ref_dir, speaker):
    return os.path.join(ref_dir, f"{get_persona_reference_basename(speaker)}.json")


def _load_character_ref(ref_dir, speaker):
    path = _character_ref_path(ref_dir, speaker)
    default = {
        "name": speaker,
        "aliases": [],
        "features": [],
        "personality": [],
        "voice_clues": [],
        "relationships": [],
        "sample_lines": [],
        "observations": [],
    }
    return safe_load_json(path, default=default, raise_on_recursion=True)


def _append_character_ref(ref_dir, speaker, batch_number, character_data):
    ref = _load_character_ref(ref_dir, speaker)
    ref["name"] = ref.get("name") or speaker
    ref["aliases"] = _unique_extend(ref.get("aliases", []), character_data.get("aliases", []), key_fn=get_case_folded)
    ref["features"] = _unique_extend(ref.get("features", []), character_data.get("features", []), limit=120)
    ref["personality"] = _unique_extend(ref.get("personality", []), character_data.get("personality", []), limit=120)
    ref["voice_clues"] = _unique_extend(ref.get("voice_clues", []), character_data.get("voice_clues", []), limit=120)
    ref["relationships"] = _unique_extend(ref.get("relationships", []), character_data.get("relationships", []), limit=120)
    ref["sample_lines"] = _unique_extend(ref.get("sample_lines", []), character_data.get("sample_lines", []), limit=50)

    observation = {
        "batch": batch_number,
        "features": _as_list(character_data.get("features", [])),
        "personality": _as_list(character_data.get("personality", [])),
        "voice_clues": _as_list(character_data.get("voice_clues", [])),
        "relationships": _as_list(character_data.get("relationships", [])),
        "evidence": character_data.get("evidence", []),
        "sample_lines": _as_list(character_data.get("sample_lines", [])),
    }
    ref.setdefault("observations", []).append(observation)
    ref["updated_at"] = int(time.time())
    _atomic_json_write(ref, _character_ref_path(ref_dir, speaker), allow_nonatomic_fallback=False)
    return ref


def _build_batch_discovery_prompt(batch_start, batch, allowed_speakers):
    lines = []
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker and not text:
            continue
        source_index = entry.get("_source_entry_index", batch_start + offset)
        lines.append(f"[{source_index}] {speaker}: {text}")

    allowed = "\n".join(f"- {name}" for name in allowed_speakers) if allowed_speakers else "(none)"
    batch_text = "\n".join(lines)
    return (
        "You are building character reference files for an audiobook voice generator.\n"
        "Read this batch of script entries and do only two things:\n"
        "1. discover which characters/speakers are present from the allowed labels;\n"
        "2. describe observed character features, personality, and voice-relevant clues.\n\n"
        "The ONLY valid character keys are listed below. Do not invent new names.\n"
        "Return ONLY one JSON object where each key is EXACTLY one of the allowed labels:\n"
        "{\n"
        "  \"SPEAKER_LABEL\": {\n"
        "    \"aliases\": [\"optional alternate names\"],\n"
        "    \"features\": [\"physical/social/role facts supported by this batch\"],\n"
        "    \"personality\": [\"personality traits supported by this batch\"],\n"
        "    \"voice_clues\": [\"age, gender, accent, timbre, pace, tone, delivery clues\"],\n"
        "    \"relationships\": [\"relationships to other characters if explicit\"],\n"
        "    \"evidence\": [{\"entry_index\": 0, \"quote\": \"short quote\"}],\n"
        "    \"sample_lines\": [\"good spoken sample lines for this character\"]\n"
        "  }\n"
        "}\n\n"
        f"Allowed speaker labels:\n{allowed}\n\n"
        f"Script batch:\n{batch_text}"
    )


def _fallback_batch_characters(batch, batch_start=0):
    by_speaker = {}
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker:
            continue
        data = by_speaker.setdefault(speaker, {
            "name": speaker,
            "aliases": [],
            "features": [],
            "personality": [],
            "voice_clues": [],
            "relationships": [],
            "evidence": [],
            "sample_lines": [],
        })
        if text and len(data["sample_lines"]) < 3:
            data["sample_lines"].append(text)
        if text and len(data["evidence"]) < 3:
            data["evidence"].append({"entry_index": entry.get("_source_entry_index", batch_start + offset), "quote": text[:240]})
    return list(by_speaker.values())


def get_selected_character_reference(character_ref, sample_limit=30):
    return {
        "name": character_ref.get("name", ""),
        "aliases": character_ref.get("aliases", [])[:20],
        "features": character_ref.get("features", [])[:80],
        "personality": character_ref.get("personality", [])[:80],
        "voice_clues": character_ref.get("voice_clues", [])[:80],
        "relationships": character_ref.get("relationships", [])[:60],
        "sample_lines": character_ref.get("sample_lines", [])[:sample_limit],
        "observations": character_ref.get("observations", [])[-30:],
    }


def get_source_persona_cues(selected):
    """Return bounded literal cues with independent source IDs, without rewriting."""
    items = []
    omitted_ids = []
    seen = set()
    for field in ("voice_clues", "features"):
        for index, text in enumerate(selected[field]):
            if not isinstance(text, str) or not text.strip() or (field, text) in seen:
                continue
            seen.add((field, text))
            item = {"id": f"{field}:{index}", "text": text}
            if len(json.dumps(items + [item], ensure_ascii=False)) <= 4000:
                items.append(item)
            else:
                omitted_ids.append(item["id"])
    return {"subject": selected["name"], "items": items, "omitted_ids": omitted_ids}


def _compile_character_prompt(character_ref, prompt_template=None, reference_text=None, sample_limit=30):
    if reference_text is None:
        reference_text = json.dumps(get_selected_character_reference(character_ref, sample_limit),
                                    ensure_ascii=False, indent=2)
    if prompt_template:
        return prompt_template.format(character_ref=reference_text)
    return (
        "Compile an audiobook character reference into a final TTS voice persona.\n"
        "Use only supported observations. The final description should be practical for voice design.\n"
        "Return ONLY one JSON object with keys:\n"
        "- description: 2-4 concise sentences using only traits explicitly supported in the reference. Include supported delivery changes. Omit unknown traits rather than supplying defaults.\n"
        "- ref_choice: 1-based ref_candidates number, or exact ref_text from one supplied sample line.\n\n"
        f"Character reference:\n{reference_text}"
    )


def _fallback_compiled_persona(character_ref, design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)):
    name = character_ref.get("name", "Character")
    parts = []
    for key in ("voice_clues", "personality", "features"):
        parts.extend(character_ref.get(key, [])[:5])
    description = f"{name} has a clear, natural audiobook voice."
    if parts:
        description = f"{name} should sound like: " + "; ".join(parts[:10]) + "."
    ref_text = pick_ref_text(character_ref.get("sample_lines", []), design_text_range)
    return description, ref_text


def _generate_persona_preview_wav(root, engine, description, ref_text):
    """Generate a temporary voice-design preview WAV via external or local/MLX TTS."""
    from external_tts_design import generate_external_design, is_external_design_engine
    if is_external_design_engine(engine):
        previews_dir = os.path.join(root, "designed_voices", "previews")
        design_result = generate_external_design(
            engine,
            description=description,
            sample_text=ref_text,
            language=None,
            language_hint=getattr(engine, "_language", None),
            seed=-1,
            previews_dir=previews_dir,
        )
        if design_result is not None:
            wav_path, _ = design_result
            return wav_path
    wav_path, _ = engine.generate_voice_design(description=description, sample_text=ref_text)
    return wav_path


def _cleanup_owned_previews(root, generated_paths):
    """Remove only temporary Designer previews owned by this generation call."""
    preview_root = os.path.realpath(os.path.join(root, 'designed_voices', 'previews'))
    for wav_path in generated_paths:
        generated = os.path.realpath(wav_path)
        if (os.path.dirname(generated) == preview_root
                and re.fullmatch(r'preview_[0-9a-f]{32}\.wav', os.path.basename(generated))):
            try:
                os.remove(generated)
            except FileNotFoundError:
                pass


def _save_generated_preview(root, engine, voice_config, speaker, description, ref_text, book_id=None, takes=None):
    generated_paths = []
    generation_succeeded = False
    try:
        for _ in range(persona_ref_check.get_reference_take_count(takes)):
            try:
                generated_paths.append(_generate_persona_preview_wav(root, engine, description, ref_text))
            except Exception as error:
                if not generated_paths:
                    raise
                # An extra take is optional: keep finished takes instead of losing the voice.
                print(f"Another voice preview take for {speaker} failed ({type(error).__name__}); "
                      f"choosing from {len(generated_paths)} finished")
                break
        generation_succeeded = True
    except Exception as e:
        from external_tts_design import is_external_design_engine
        print(f"Error generating voice preview for {speaker}: {type(e).__name__}")
        voice_entry = voice_config.get(speaker, {})
        if is_external_design_engine(engine):
            fallback = {"description": description, "ref_text": ref_text, "persona_status": "generated"}
        else:
            fallback = {"type": "design", "description": description, "ref_text": ref_text,
                        "persona_status": "generated"}
        voice_entry.update(fallback)
        voice_config[speaker] = voice_entry
        return False
    finally:
        if not generation_succeeded:
            _cleanup_owned_previews(root, generated_paths)

    # Persona previews belong to a book, not to the permanent Designer manifest.
    # Unique generations also preserve references held by saved books/versions.
    preview_dir = None
    try:
        if book_id is None:
            state = safe_load_json(os.path.join(root, "state.json"), default={}, raise_on_recursion=True)
            book_id = state.get("active_book_id") or "active_book"
        book_key = sanitize_filename(book_id) + "_" + hashlib.sha256(
            str(book_id).encode("utf-8")).hexdigest()[:16]
        book_dir = os.path.join(root, "designed_voices", "persona", book_key)
        os.makedirs(book_dir, exist_ok=True)
        preview_dir = tempfile.mkdtemp(prefix=sanitize_filename(speaker) + "_", dir=book_dir)
        dest_path = os.path.join(preview_dir, "preview.wav")
        candidate_paths = []
        for index, source_path in enumerate(generated_paths):
            candidate_path = (dest_path if len(generated_paths) == 1
                              else os.path.join(preview_dir, f"candidate_{index + 1}.wav"))
            shutil.copy2(source_path, candidate_path)
            candidate_paths.append(candidate_path)
        try:
            best_path, ref_check, _reports = persona_ref_check.trim_and_select_best_reference_take(
                candidate_paths, ref_text, root, language=getattr(engine, "_language", None))
            if ref_check["status"] == "review" and not isfinite(ref_check["score"]):
                ref_check = {"version": 1, "status": "unavailable", "reason": "Non-finite match score"}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
            best_path = candidate_paths[0]
            ref_check = {"version": 1, "status": "unavailable",
                         "reason": get_safe_error(error)[:240]}
        if best_path != dest_path:
            os.replace(best_path, dest_path)
        for extra_path in candidate_paths:
            if extra_path not in (dest_path, best_path):
                with suppress(OSError):
                    os.remove(extra_path)
        relative_path = os.path.relpath(dest_path, root).replace('\\', '/')
        _atomic_json_write({"book_id": book_id, "speaker": speaker,
                            "description": description, "ref_text": ref_text,
                            "preview": relative_path, "ref_check": ref_check},
                           os.path.join(preview_dir, "meta.json"), allow_nonatomic_fallback=False)
        card = get_card_for_new_voice(voice_config, speaker)
        voice_entry = {} if card is None else copy.deepcopy(card)
        # The casting library builds the same entry for a persona voice (#1532).
        voice_entry.update(get_persona_clone_entry(relative_path, ref_text, description, speaker))
        # The new voice is saved as a candidate too, so replacing it later
        # (Design, "Use") can never lose it (#1297).
        voice_config[speaker] = get_entry_with_current_candidate(voice_entry)
    except Exception as e:
        if preview_dir is not None:
            shutil.rmtree(preview_dir)
        print(f"Error saving voice preview for {speaker}: {get_safe_error(e)}")
        return False
    finally:
        # generate_voice_design creates a unique, temporary Designer preview.
        # Only that owned file is disposable; existing book references survive.
        _cleanup_owned_previews(root, generated_paths)

    print(f"Persona generated and preview saved for {speaker}: {get_safe_file_name(dest_path)}")
    if ref_check["status"] == "review":
        score = Decimal(str(ref_check["score"]))
        percent = int(min(1, max(0, score)) * 100)
        print(f"Check the voice preview for {speaker}: speech recognition matched only "
              f"{percent}% of its text. Listen to it, and generate the voice "
              "again if words are wrong or missing.")
    return True


def design_from_chosen_line(voice_config, speaker, ref_text, lines, engine, root,
                            book_id=None, version_id=None, step=None, *, on_transition=None):
    """Design `speaker`'s voice, or one state version of it, from `ref_text`, one of
    the `lines` spoken there, keeping that voice's persona description (#1232, #1251).
    The voice it replaces and the new voice are both kept as saved candidates on
    the same card, the new one active (#1297).
    -> a new voice_config; raises ValueError when refused."""
    if ref_text not in get_selectable_design_texts(lines):
        raise ValueError("The chosen line is not one of this character's lines")
    voice_config = copy.deepcopy(voice_config)
    if speaker not in voice_config:
        _, existing = get_voice_card_entry(voice_config, speaker, same_person_only=True)
        if isinstance(existing, dict):
            voice_config[speaker] = copy.deepcopy(existing)
    entry = voice_config.get(speaker) or {}
    target = (entry.get("versions") or {}).get(version_id) if version_id else entry
    if not isinstance(target, dict):
        raise ValueError("Character state changed; reload voices")
    description = str(target.get("description") or "").strip()
    if not description:
        raise ValueError("Generate a persona for this character first; a chosen line reuses its description")
    previous = target
    target = get_entry_with_current_candidate(previous)
    pending = []
    if on_transition is not None:
        with suppress(Exception):
            pending.append(describe_candidate_transition(
                "design_archive_previous", previous, target, versioned=bool(version_id), step=step))
    # The preview saver writes one speaker's entry; hand it the target alone.
    designed = {speaker: target}
    if not _save_generated_preview(root, engine, designed, speaker, description, ref_text, book_id=book_id):
        raise RuntimeError(f"Voice design failed for {speaker}")
    if on_transition is not None:
        with suppress(Exception):
            pending.append(describe_candidate_transition(
                "design_save_new", target, designed[speaker], versioned=bool(version_id), step=step))
        for event in pending:
            with suppress(Exception):
                on_transition(event)
    if version_id:
        entry["versions"][version_id] = designed[speaker]
    else:
        voice_config[speaker] = designed[speaker]
    return voice_config


def _parse_discovered_characters(parsed):
    """Normalize a discovery LLM response into a list of character dicts.

    Accepts either {"characters": [...]} or a {name: {...}} mapping.
    """
    characters = []
    if isinstance(parsed, dict):
        if "characters" in parsed and isinstance(parsed["characters"], list):
            characters = parsed["characters"]
        else:
            for key, val in parsed.items():
                if isinstance(val, dict):
                    val["name"] = key
                    characters.append(val)
    return characters


_QUOTE_FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def is_quote_in_text(quote, text):
    """Is an evidence quote taken from `text`? Tolerates what models do to a
    quote they copy - straightened or curly quotes, collapsed whitespace, and
    `...`/`…` elisions (each remaining part must appear, in order) - so real
    observations are not discarded for punctuation (#1040 review C22)."""
    def fold(value):
        return " ".join(str(value or "").translate(_QUOTE_FOLD).split())
    source = fold(text)
    parts = [part.strip(" '\"") for part in fold(quote).split("...")]
    parts = [part for part in parts if part]
    position = 0
    for part in parts:
        found = source.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return bool(parts)


def get_discovered_character_name(character):
    """Read the supported discovery identity fields in their established order."""
    return str(character.get("name") or character.get("speaker")
               or character.get("speaker_label") or "").strip()


def get_validated_state_discovery(characters, batch, batch_start, allowed_speakers, require_evidence=True):
    """Reject invented or borrowed dialogue; settled states also require evidence."""
    sources = {row.get("_source_entry_index", batch_start + offset): row
               for offset, row in enumerate(batch)}
    output = []
    for character in characters:
        speaker = _resolve_to_canonical(get_discovered_character_name(character), allowed_speakers)
        if not speaker:
            continue
        evidence = [item for item in character.get("evidence", []) if isinstance(item, dict)
                    and type(item.get("entry_index")) is int and item["entry_index"] in sources
                    and isinstance(item.get("quote"), str) and item["quote"].strip()
                    and is_quote_in_text(item["quote"], _entry_text(sources[item["entry_index"]]))]
        dialogue = [_entry_text(row) for row in batch
                    if _resolve_to_canonical(_entry_speaker(row), allowed_speakers) == speaker]
        samples = [line for line in _as_list(character.get("sample_lines", []))
                   if any(is_quote_in_text(line, text) if require_evidence else line in text for text in dialogue)]
        if require_evidence and not evidence:
            fallback = next((row for row in _fallback_batch_characters(batch, batch_start)
                             if row["name"] == speaker), None)
            if fallback:
                output.append(fallback)
            continue
        output.append({**character, "name": speaker, "evidence": evidence, "sample_lines": samples})
    return output


def _discover_batch_characters(client, model_name, prompt, batch, batch_number,
                               context_length=None, llm_config=None, batch_start=0,
                               allowed_speakers=None, on_fallback=None):
    """Run one discovery LLM call for a batch, falling back to speaker stubs on
    an empty/unparseable response or an API error. Returns a list of characters.
    `on_fallback` gets the number of a batch that has nothing but those stubs.
    """
    def get_fallback():
        if on_fallback is not None:
            on_fallback(batch_number)
        return _fallback_batch_characters(batch, batch_start)

    try:
        messages = [{"role": "system", "content": "You produce concise JSON only."},
                    {"role": "user", "content": prompt}]
        params = _persona_params(messages[0]["content"], context_length, llm_config, 4000, 0.2)
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        parsed = call_llm_for_object(
            client, model_name, messages[0]["content"], messages[1]["content"], params,
            label=f"PERSONA DISCOVERY {batch_number}", max_retries=2,
            attempt_observer=observe)
        characters = _parse_discovered_characters(parsed)
        if (not characters and allowed_speakers is not None
                and getattr(client, "switched", False)
                and any(attempt.get("error_category") == "context_budget"
                        or attempt.get("finish_reason") == "length" for attempt in attempts)):
            if len(batch) > 1:
                middle = len(batch) // 2
                parts = [(batch_start, batch[:middle]), (batch_start + middle, batch[middle:])]
            elif batch:
                texts = split_failed_chunk(_entry_text(batch[0]), minimum_chars=200)
                parts = [(batch_start, [{**batch[0], "text": text}]) for text in (texts or [])]
            else:
                parts = []
            if parts:
                characters = []
                failed_parts = []
                for start, rows in parts:
                    part_prompt = _build_batch_discovery_prompt(start, rows, allowed_speakers)
                    characters.extend(_discover_batch_characters(
                        client, model_name, part_prompt, rows, batch_number,
                        context_length, llm_config, batch_start=start,
                        allowed_speakers=allowed_speakers, on_fallback=failed_parts.append))
                if on_fallback is not None and len(failed_parts) == len(parts):
                    on_fallback(batch_number)
                return characters
        characters = get_validated_state_discovery(
            characters, batch, batch_start,
            allowed_speakers if allowed_speakers is not None else list(dict.fromkeys(
                _entry_speaker(row) for row in batch if _entry_speaker(row))),
            require_evidence=any("_source_entry_index" in row for row in batch))
        if not characters:
            print(f"Warning: discovery batch {batch_number} returned no parseable characters; using speaker fallback.")
            characters = get_fallback()
        return characters
    except Exception as e:
        print(f"Warning: discovery batch {batch_number} failed: {type(e).__name__}; using speaker fallback.")
        return get_fallback()


def _write_batch_character_refs(ref_dir, characters, selected_speakers, batch_number):
    """Resolve discovered character names to canonical speakers and append each
    one's evidence to its per-character reference file.
    """
    for character in characters:
        if not isinstance(character, dict):
            continue
        speaker = get_discovered_character_name(character)
        if not speaker:
            continue

        # Map raw/fuzzy name to allowed canonical speaker labels
        canonical_speaker = _resolve_to_canonical(speaker, selected_speakers)
        if not canonical_speaker:
            continue

        character["name"] = canonical_speaker
        _append_character_ref(ref_dir, canonical_speaker, batch_number, character)


def ensure_character_ref_lines(ref_dir, speaker, samples, context_lines):
    """-> (the persona of one speaker, how many of its lines a prompt may show). A speaker without
    discovered lines gets lines of the script, and the saved persona says so for a later part (#4307)."""
    ref = _load_character_ref(ref_dir, speaker)
    if ref.get("sample_lines") and not ref.get("lines_from_script"):
        return ref, 30  # Keep the existing bound for discovered reference lines.
    sample_limit = get_persona_context_limit(context_lines)
    if not ref.get("sample_lines"):
        ref["sample_lines"] = [line for line in samples.get(speaker, [])[:sample_limit] if line]
        ref["lines_from_script"] = True
        _atomic_json_write(ref, _character_ref_path(ref_dir, speaker), allow_nonatomic_fallback=False)
    return ref, sample_limit


def compile_persona_text(client, model_name, ref_dir, speaker,
                         samples, system_prompt, advanced_prompt, context_length=None,
                         llm_config=None, context_lines=DEFAULT_CONTEXT_LINES, reference_chars=12000,
                         allow_unknown_network_context=False, llm_mode="local",
                         design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS),
                         narration_lines=None, voice_design_system=None):
    """Compile one speaker's accumulated reference data into the text of a voice:
    (description, ref_text). An empty description means that there is none."""
    ref, sample_limit = ensure_character_ref_lines(ref_dir, speaker, samples, context_lines)

    print(f"Compiling persona for: {speaker}")
    description = ""
    ref_text = ""
    try:
        messages = [{"role": "system", "content": system_prompt or "You produce concise JSON only."},
                    {"role": "user", "content": _compile_character_prompt(ref, advanced_prompt, sample_limit=sample_limit)}]
        messages[0]["content"] = get_voice_design_system_message(messages[0]["content"], voice_design_system)
        params = _persona_params(messages[0]["content"], context_length, llm_config, 600, 0.25)
        selected = get_selected_character_reference(ref, sample_limit)
        source_cues = get_source_persona_cues(selected)
        source_samples = get_reference_samples(selected)
        # Only lines inside the Voice Design length range may become ref_text (#1232).
        min_chars = design_text_range[0]
        source_reference_lines = get_reference_samples(selected, max_chars=sys.maxsize)
        reference_samples = get_design_text_candidates(
            source_reference_lines, *design_text_range, spoken_limit=True)
        ref_choice_candidates = get_ref_choice_candidates(
            source_reference_lines, *design_text_range, narration_lines=narration_lines)
        if not ref_choice_candidates or (not source_samples and not narration_lines):
            raise PersonaContextRecoveryError("No safe source dialogue sample for persona compilation")
        reference_sample = ref_choice_candidates[0]
        active_ref_candidates = list(ref_choice_candidates)
        shown_ref_candidates = list(ref_choice_candidates)
        allowed_reference_samples = list(dict.fromkeys(reference_samples + ref_choice_candidates))

        def validate_compiled(payload):
            try:
                return validate_compiled_persona_payload(
                    payload, allowed_reference_samples, ref_candidates=shown_ref_candidates)
            except ValueError:
                result = validate_persona_payload(payload, ref_candidates=shown_ref_candidates)
                if result["ref_text"] not in source_samples:
                    raise
                # A real line outside the length range: keep the persona and
                # design the voice from the in-range reference sample instead.
                return {**result, "ref_text": reference_sample}
        evidence = []
        for field, value in selected.items():
            if field == "name":
                continue
            evidence.extend((field, json.dumps(item, ensure_ascii=False)) for item in value)

        shared_context = {"voice_clues": [], "personality": []}
        include_cue_context = True
        for field in shared_context:
            for item in selected[field][:8]:
                candidate = {key: list(values) for key, values in shared_context.items()}
                candidate[field].append(item)
                if len(json.dumps(candidate, ensure_ascii=False)) <= 1000:
                    shared_context = candidate

        def build_prompt(parts, repeat_context=True):
            payload: dict[str, Any] = {"name": selected["name"]}
            if parts != evidence:
                payload["partial_evidence"] = True
                if repeat_context:
                    payload["shared_voice_context"] = shared_context
            try:
                for field, text in parts:
                    payload.setdefault(field, []).append(loads_bounded(text))
            except json.JSONDecodeError:
                # A single oversized item may be split by context recovery.
                # Keep its fragments as escaped text inside a valid outer object.
                payload = {"name": selected["name"], "selected_reference_fragments": [
                    {"field": field, "text": text} for field, text in parts]}
            payload["reference_sample"] = reference_sample
            # The numbered list repeats source lines. Split requests leave it out,
            # so it never costs evidence, voice cues or extra calls.
            if active_ref_candidates and repeat_context and parts == evidence:
                shown = list(active_ref_candidates)
                payload["ref_candidates"] = shown
            else:
                shown = []
            shown_ref_candidates[:] = shown
            if repeat_context and include_cue_context:
                payload["source_cue_ledger"] = source_cues
            reference = json.dumps(payload, ensure_ascii=False)
            return (_compile_character_prompt(ref, advanced_prompt, reference_text=reference,
                                              sample_limit=sample_limit)
                    + (PERSONA_CUE_INSTRUCTIONS if repeat_context and include_cue_context else ""))

        def ensure_repeated_context(builder, fits):
            nonlocal shared_context, reference_sample, include_cue_context
            prompt = builder()
            # Only shrink optional copies. All source items and draft text
            # remain in the bounded recovery requests.
            while not fits(prompt):
                if active_ref_candidates:
                    active_ref_candidates.pop()
                elif any(shared_context.values()):
                    shared_context = {field: [] for field in shared_context}
                elif source_cues.get('omitted_ids'):
                    source_cues['omitted_count'] = len(source_cues.pop('omitted_ids'))
                elif source_cues['items']:
                    source_cues.pop('omitted_ids', None)
                    source_cues['items'].pop()
                    source_cues['omitted_count'] = source_cues.get('omitted_count', 0) + 1
                elif include_cue_context:
                    include_cue_context = False
                else:
                    shorter = next((line for line in get_reference_samples(
                        selected, max_chars=max(min_chars, len(reference_sample) // 2))
                        if reference_sample.startswith(line) and min_chars <= len(line) < len(reference_sample)), None)
                    if shorter is None:
                        break
                    reference_sample = shorter
                    if shorter not in allowed_reference_samples:
                        allowed_reference_samples.append(shorter)
                prompt = builder()
            return prompt

        # Bound each source request without cutting serialized JSON or losing its tail.
        # Oversized evidence is processed in smaller calls by the existing recovery path.
        base_prompt_chars = len(_compile_character_prompt(
            ref, advanced_prompt, reference_text=json.dumps({"name": selected["name"]},
                                                          ensure_ascii=False),
            sample_limit=sample_limit))
        parsed = request_persona_with_evidence(
            client, model_name, messages[0]["content"], build_prompt,
            evidence, params, f"PERSONA COMPILE {speaker}",
            max_prompt_chars=base_prompt_chars + reference_chars,
            unknown_context_prompt_chars=base_prompt_chars + 12000,
            allow_unknown_network_context=allow_unknown_network_context,
            llm_mode=llm_mode, llm_config=llm_config,
            validate_object=validate_compiled, ensure_prompt=ensure_repeated_context,
            build_minimal_source_prompt=lambda parts: build_prompt(parts, repeat_context=False))
        if not isinstance(parsed, dict):
            raise PersonaContextRecoveryError("Persona compilation exhausted retries without a validated result")
        if isinstance(parsed, dict):
            try:
                validated = validate_compiled(parsed)
                description, ref_text = validated["description"], validated["ref_text"]
            except ValueError as exc:
                raise PersonaContextRecoveryError("Persona sample validation failed") from exc
    except PersonaContextRecoveryError:
        raise
    except Exception as e:
        raise PersonaContextRecoveryError(f"Persona compilation failed for {speaker}: {e}") from e

    if not description:
        description, ref_text = _fallback_compiled_persona(ref, design_text_range)
    if not ref_text:
        ref_text = get_script_design_text(speaker, samples, design_text_range)
    if not description:
        print(f"Warning: Empty compiled description for {speaker}, skipping")
    return description, ref_text


def get_script_design_text(speaker, samples, design_text_range):
    """The text a new voice speaks when the persona names none: a line of the speaker, or else a plain sentence."""
    return (pick_ref_text(samples.get(speaker, []), design_text_range)
            or f"{speaker} speaks in a clear, natural voice.")


def _compile_persona(client, model_name, engine, voice_config, root, ref_dir, speaker,
                     samples, system_prompt, advanced_prompt, context_length=None,
                     llm_config=None, book_id=None, preview_saver=None, *, steps=None, state_target=None, **text_options):
    """Compile one speaker's accumulated reference data into a final persona
    (description + ref_text) and generate its preview audio. A supplied
    preview_saver handles this call only; production uses its usual saver.
    `text_options` are the keyword options of `compile_persona_text`.
    """
    description, ref_text = compile_persona_text(
        client, model_name, ref_dir, speaker, samples, system_prompt, advanced_prompt,
        context_length, llm_config, **text_options)
    if not description:
        return False
    # Part 2 is complete even if the preview fails or leaves the old voice on the card.
    if steps is not None:
        steps.keep_description(speaker, state_target, description, ref_text)
    return save_persona_voice(engine, voice_config, root, ref_dir, speaker, description, ref_text,
                              book_id, preview_saver)


def save_persona_voice(engine, voice_config, root, ref_dir, speaker, description, ref_text,
                       book_id=None, preview_saver=None):
    """Generate the voice of a finished persona text into `voice_config`. -> False when there is no voice."""
    voice_entry = voice_config.get(speaker, {})
    voice_entry["persona_ref"] = os.path.relpath(_character_ref_path(ref_dir, speaker), root).replace('\\', '/')
    voice_config[speaker] = voice_entry
    save_preview = preview_saver if preview_saver is not None else _save_generated_preview
    if book_id is None:
        saved = save_preview(root, engine, voice_config, speaker, description, ref_text)
    else:
        saved = save_preview(root, engine, voice_config, speaker, description, ref_text, book_id=book_id)
    return saved


def get_recovered_persona(voice_entry, age_group):
    """Select a compatible saved persona without relabelling another age."""
    requested = age_group.strip()
    selected = voice_entry
    if requested:
        versions = voice_entry.get("versions")
        if isinstance(versions, dict) and isinstance(versions.get(requested), dict):
            selected = versions[requested]
            if selected.get("age_group", requested) != requested:
                raise ValueError(f"Saved persona version does not match age group {requested}")
        elif requested not in (voice_entry.get("active_version"), voice_entry.get("age_group")):
            raise ValueError(f"No recovered persona for age group {requested}; generate that version first")
    recovered = copy.deepcopy(voice_entry)
    recovered.update(validate_persona_payload(selected))
    if requested:
        recovered["active_version"] = requested
        recovered["age_group"] = requested
    return recovered


def get_compile_options(args):
    """The options of `compile_persona_text` that a run's arguments set."""
    return {"context_lines": getattr(args, "context_lines", DEFAULT_CONTEXT_LINES),
            "reference_chars": getattr(args, "persona_reference_chars", 12000),
            "allow_unknown_network_context": getattr(args, "persona_allow_unknown_network_context", False),
            "llm_mode": getattr(args, "llm_mode", "local"),
            "design_text_range": getattr(args, "design_text_range",
                                         (DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)),
            "voice_design_system": getattr(args, "voice_design_system_prompt", None)}


def run_persona_discovery(script, selected_speakers, client, model_name, root, args, context_length=None, llm_config=None, book_id="active_book"):
    """Collect what the script says about each speaker into fresh persona files.
    -> (their folder, whether the LLM gave a usable answer for any batch)"""
    # Bound the whole generated reference below the existing 200-character
    # persona audit limit, including its generation directory and JSON suffix.
    book_refs_dir = get_persona_refs_dir(root, book_id)
    os.makedirs(book_refs_dir, exist_ok=True)
    # A fresh run owns fresh references. Saved books and concurrent generations
    # may still point at previous files, so never delete or reuse their directory.
    ref_dir = tempfile.mkdtemp(prefix="generation_", dir=book_refs_dir)

    batch_size = max(1, int(args.batch_size or 40))
    batch_count = (len(script) + batch_size - 1) // batch_size
    batches = _batch_entries(script, batch_size)
    print("Advanced persona generation enabled.")
    print(f"Writing per-character reference files to: {get_safe_file_name(ref_dir)}")
    print(f"Processing {len(script)} script entries in {batch_count} batches of up to {max(1, int(args.batch_size or 40))}")

    # Phase 1: discover characters batch-by-batch, accumulating per-character refs.
    failed_batches = []
    for batch_number, (batch_start, batch) in enumerate(batches, start=1):
        prompt = _build_batch_discovery_prompt(batch_start, batch, selected_speakers)
        print(f"Advanced discovery batch {batch_number}/{batch_count} ({len(batch)} entries)")
        characters = _discover_batch_characters(
            client, model_name, prompt, batch, batch_number, context_length, llm_config,
            batch_start=batch_start, allowed_speakers=selected_speakers, on_fallback=failed_batches.append)
        _write_batch_character_refs(ref_dir, characters, selected_speakers, batch_number)
    return ref_dir, len(failed_batches) < batch_count


def _generate_saved_voices(selected_speakers, samples, voice_config, engine, root, args, book_id, steps, state_target):
    """Make the voices of descriptions that an earlier part saved (#4307). -> the failed speakers"""
    failures = []
    for speaker in selected_speakers:
        try:
            record = steps.get_record(speaker, state_target)
            if record is None or not record["description"]:
                print(f"Voice generation failed for {speaker}: missing saved voice description")
                failures.append(speaker)
                continue
            existing = voice_config.get(speaker, {})
            if not isinstance(existing, dict):
                print(f"Skipping damaged voice entry for {speaker}: expected object, got {type(existing).__name__}")
                failures.append(speaker)
                continue
            print(f"Generating the voice of {speaker} from the saved description")
            ref_text = record["ref_text"] or get_script_design_text(
                speaker, samples, get_compile_options(args)["design_text_range"])
            # A failed voice leaves the card as it was, so the character still counts as one without a voice.
            trial = {**voice_config, speaker: copy.deepcopy(existing)}
            if save_persona_voice(engine, trial, root, steps.get_ref_dir(record), speaker,
                                  record["description"], ref_text, book_id):
                voice_config[speaker] = trial[speaker]
            else:
                failures.append(speaker)
        except (OSError, LookupError, ValueError, RuntimeError, RecursionError) as error:
            print(f"Unhandled error for {speaker}: {type(error).__name__}")
            failures.append(speaker)
    return failures


def _run_advanced_speaker_generation(script, selected_speakers, samples, voice_config, client, model_name, engine, root, args, system_prompt=None, advanced_prompt=None, context_length=None, llm_config=None, book_id=None, steps=None, state_target=None):
    selected_speakers = list(selected_speakers)
    failures = []
    recovered_speaker = getattr(args, "recovered_speaker", "")
    if recovered_speaker in selected_speakers and isinstance(voice_config.get(recovered_speaker), dict):
        try:
            recovered = get_recovered_persona(voice_config[recovered_speaker], getattr(args, "age_group", ""))
            voice_config[recovered_speaker] = recovered
            print(f"Using recovered persona for {recovered_speaker}; skipping discovery and compilation.")
            if not _save_generated_preview(root, engine, voice_config, recovered_speaker,
                                           recovered["description"], recovered["ref_text"], book_id=book_id):
                failures.append(recovered_speaker)
        except Exception as error:
            print(f"Recovered persona failed for {recovered_speaker}: {type(error).__name__}")
            failures.append(recovered_speaker)
        selected_speakers.remove(recovered_speaker)
    if not selected_speakers:
        return failures
    if book_id is None:
        state = safe_load_json(os.path.join(root, "state.json"), default={}, raise_on_recursion=True)
        book_id = state.get("active_book_id") or "active_book"
    if getattr(args, "stage", "all") == "voices":
        return failures + _generate_saved_voices(
            selected_speakers, samples, voice_config, engine, root, args, book_id, steps, state_target)
    ref_dir, has_answer = run_persona_discovery(
        script, selected_speakers, client, model_name, root, args, context_length, llm_config, book_id)
    if not has_answer:
        steps = None  # personas without any detail must not replace the saved ones
    if steps is not None and not steps.keep_personas(selected_speakers, state_target, ref_dir):
        steps = None  # A new description must not attach to an older persona.

    # Phase 2: compile each speaker's refs into a final persona + preview.
    print("Compiling character reference files into final voice personas.")
    for speaker in selected_speakers:
        try:
            narration_lines = _collect_ref_narration(script, speaker)
            if _compile_persona(client, model_name, engine, voice_config, root, ref_dir,
                                speaker, samples, system_prompt, advanced_prompt, context_length,
                                llm_config, book_id=book_id, **get_compile_options(args),
                                narration_lines=narration_lines, steps=steps, state_target=state_target) is False:
                failures.append(speaker)
        except Exception as error:
            print(f"Unhandled error for {speaker}: {type(error).__name__}")
            failures.append(speaker)
    return failures


def get_requested_speakers(args):
    """The speakers a run is limited to, or None when the run is not limited.

    None means no selector was provided (the default empty `--speaker` and
    `--speakers`), so every script speaker stays a candidate. A selector that
    WAS provided and filters down to nothing is an empty set, not None: an
    explicit request for nobody must do no work instead of widening to the
    whole cast (#2464 A3). The exact `--speaker` wins because names may hold
    commas (#1040 review C20); a silent-only name carries no speaker, so the
    shared emptiness rule drops it (#2408, #2464 F3).
    """
    if getattr(args, "speaker", ""):
        name = args.speaker.strip()
        return {name} if get_normalized_speaker_label(name) else set()
    speakers = getattr(args, "speakers", "") or ""
    entries = [name.strip() for name in speakers.split(",") if name.strip()]
    if not entries:
        # An explicitly empty list is the existing all-cast contract, exactly
        # as `--speakers ""` and the API's `characters: []` answer.
        return None
    return {name for name in entries if get_normalized_speaker_label(name)}


def get_pending_state_targets(script, speaker, voice, new_only=False, version_id="", *, state_targets=None):
    targets = (get_persona_state_targets(script) if state_targets is None else state_targets).get(speaker, [])
    if version_id:
        targets = [target for target in targets if target["version_id"] == version_id]
        if not targets:
            raise ValueError("The selected character state is no longer in the script")
    if new_only:
        raw_versions = voice.get("versions") if isinstance(voice, dict) else None
        saved = raw_versions if isinstance(raw_versions, dict) else {}
        targets = [target for target in targets if not _is_card_voice_set(saved.get(target["version_id"]))
                   or not is_state_version_current(saved.get(target["version_id"]), target)]
    return targets


def get_selected_speakers(script, voice_config, options, state_targets):
    """The script's speakers that a run with these options covers, in script order.

    `options` is the run's arguments or the request that starts it, so the route can
    refuse the same people before the run exists (#3413). `state_targets` is empty
    unless the run is advanced.
    """
    selected = list(dict.fromkeys(filter(None, map(_entry_speaker, script))))
    if options.new_only:
        cards = {name: get_voice_card_entry(voice_config, name, same_person_only=True)[1] for name in selected}  # as on the Voices tab
        selected = [
            s for s in selected
            if not _is_card_voice_set(cards[s]) or get_pending_state_targets(script, s, cards[s], True, state_targets=state_targets)
        ]
    requested = get_requested_speakers(options)
    if requested is not None:
        # A provided selector scopes the run even when it filtered down to
        # nothing: an all-invalid request does no work rather than widening
        # back to the whole cast (#2464 A3).
        selected = [s for s in selected if s in requested]
    if not getattr(options, "speaker", None):
        # An old `alias` link is a user-chosen voice, like `alias_of`; only `--speaker NAME` replaces it (#3841).
        speakers = set(map(_entry_speaker, script))
        selected = [s for s in selected if not has_old_link_to_a_voice(s, voice_config, speakers)]
    return selected


def get_initialized_state_base_voice(voice, state):
    """Initialize an unset base without importing state candidate bookkeeping."""
    return {**voice, **{key: copy.deepcopy(value) for key, value in state.items()
                      if key not in VERSION_OVERLAY_EXCLUDED
                      or key in {"age_group", "persona_status", "voice_status"}}}


def get_state_narration_window(args):
    return max(1, int(getattr(args, "narration_window", 4) or 4),
               get_persona_context_limit(getattr(args, "context_lines", DEFAULT_CONTEXT_LINES)) // 2)


def get_state_evidence(script, speaker, target, narration_window):
    """-> the script entries of one settled state of `speaker`, and the lines that the speaker has there."""
    entries = get_persona_state_entries(script, target, narration_window=narration_window)
    return entries, {speaker: [_entry_text(row) for row in entries if _entry_speaker(row) == speaker]}


def get_state_advanced_prompt(advanced_prompt, speaker, target):
    # Everything inserted here is later run through str.format: escape
    # braces in every script-derived value, not only the name (C21).
    def literal(value):
        return str(value).replace("{", "{{").replace("}", "}}")
    base_prompt = advanced_prompt or PERSONA_ADVANCED_PROMPT
    if base_prompt is None:
        raise RuntimeError("Persona advanced prompt is unavailable")
    if "voice_channel" in target:
        base_prompt += f"\nUse the {literal(target['voice_channel'])} delivery for this character."
    return base_prompt + (
        f"\nThis evidence is exclusively {literal(speaker)}'s settled {literal(target['gender'])}, "
        f"{literal(target['age_group'])} state. Use only its supplied lines; do not mix other ages or states.\n")


def get_state_label(speaker, target):
    return f"{speaker} · {target['gender']} · {target['age_group']} · segment {target['state_number']}"


def get_card_for_new_states(speaker, voices, has_shared_voice):
    """A copy of the card that new state voices of `speaker` go on. A damaged card comes back as it is."""
    voice = get_card_for_new_voice(voices, speaker)
    if voice is None or (isinstance(voice, dict) and speaker not in voices
                         and (has_shared_voice or _is_card_voice_set(voice))):
        return {}  # the save adds the shared voice with all its details, and a damaged one adds nothing
    return copy.deepcopy(voice)


def get_run_targets(script, selected_speakers, voice_config, args, state_targets):
    """-> (speaker, settled state or None) for each voice that an advanced run with these arguments makes, in its order."""
    states, regular = [], []
    for speaker in selected_speakers:
        if speaker not in state_targets or getattr(args, "age_group", ""):
            regular.append((speaker, None))
            continue
        card = get_card_for_new_states(
            speaker, voice_config, _is_card_voice_set(get_speaking_card(speaker, voice_config)))
        states.extend((speaker, target) for target in get_pending_state_targets(
            script, speaker, card, getattr(args, "new_only", False), getattr(args, "state_version", ""),
            state_targets=state_targets))
    return states + regular


def run_advanced_persona_generation(script, selected_speakers, samples, voice_config,
                                   client, model_name, engine, root, args, **options):
    """Compile isolated settled-state evidence into versions of a COPY of
    `voice_config`. -> (failures, voice_config): the caller's dict is never
    mutated (Rule 17, #1040 review C24)."""
    saved_voices, voice_config = voice_config, copy.deepcopy(voice_config)
    publish = options.pop("state_publisher", None)
    all_targets = options.pop("state_targets", None)
    if all_targets is None:
        all_targets = get_persona_state_targets(script)
    window = get_state_narration_window(args)
    failures = []
    regular = []
    for speaker in selected_speakers:
        if speaker not in all_targets or getattr(args, "age_group", ""):
            regular.append(speaker)
            continue
        has_shared_voice = _is_card_voice_set(get_speaking_card(speaker, saved_voices))
        voice = get_card_for_new_states(speaker, voice_config, has_shared_voice)
        if not isinstance(voice, dict):
            print(f"Skipping damaged voice entry for {speaker}: expected object, got {type(voice).__name__}")
            failures.append(speaker)
            continue
        targets = get_pending_state_targets(script, speaker, voice,
                    getattr(args, "new_only", False), getattr(args, "state_version", ""), state_targets=all_targets)
        # Completed states may remain after the user clears only the base.
        first = all_targets[speaker][0]
        raw_versions = voice.get("versions")
        saved_versions = raw_versions if isinstance(raw_versions, dict) else {}
        saved_first = saved_versions.get(first["version_id"])
        if (not _is_card_voice_set(voice) and _is_card_voice_set(saved_first)
                and isinstance(saved_first, dict) and saved_first.get("persona_state") == first):
            voice = get_initialized_state_base_voice(voice, saved_first)
            voice_config[speaker] = copy.deepcopy(voice)
        print(f"State personas for {speaker}: {len(targets)} targets")
        for number, target in enumerate(targets, 1):
            version_id = target["version_id"]
            print(f"State {number}/{len(targets)}: {get_state_label(speaker, target)}")
            entries, state_samples = get_state_evidence(script, speaker, target, window)
            # Never import another state's compiled observations or preview.
            raw_versions = voice.get("versions")
            saved_versions = raw_versions if isinstance(raw_versions, dict) else {}
            existing_state = saved_versions.get(version_id)
            state_config = {speaker: copy.deepcopy(existing_state) if isinstance(existing_state, dict) else {}}
            state_args = copy.copy(args)
            state_args.age_group = ""
            state_args.recovered_speaker = (getattr(args, "recovered_speaker", "")
                                            if getattr(args, "state_version", "") == version_id else "")
            state_options = dict(options)
            state_options["advanced_prompt"] = get_state_advanced_prompt(options.get("advanced_prompt"), speaker, target)
            if options.get("steps") is not None:
                state_options["state_target"] = target
            try:
                failed = _run_advanced_speaker_generation(entries, [speaker], state_samples,
                    state_config, client, model_name, engine, root, state_args, **state_options)
            except Exception as error:
                print(f"State persona failed for {speaker}/{version_id}: {type(error).__name__}")
                failed = [speaker]
            if failed:
                failures.append(f"{speaker}/{version_id}")
                continue
            generated = state_config[speaker]
            generated.update(get_state_version_identity(target))
            generated["persona_status"] = "generated"
            generated["voice_status"] = "generated"
            if not isinstance(voice.get("versions"), dict):
                voice["versions"] = {}
            voice["versions"][version_id] = generated
            if target["state_number"] == 1 and not has_shared_voice and not _is_card_voice_set(voice):
                voice = get_initialized_state_base_voice(voice, generated)
            voice_config[speaker] = copy.deepcopy(voice)
            if publish is not None:
                voice_config = copy.deepcopy(publish(voice_config, speaker, version_id))
                if speaker not in voice_config:
                    raise ValueError("Character removed during state persona generation")
                voice = copy.deepcopy(voice_config[speaker])
    if regular:
        failures.extend(_run_advanced_speaker_generation(script, regular, samples,
            voice_config, client, model_name, engine, root, args, **options))
    return failures, voice_config
