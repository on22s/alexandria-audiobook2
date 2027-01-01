if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

import os
import sys
import copy
import argparse
from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, loads_bounded
from core import AppError, get_member_spelling_list, llm_timeout_seconds
from book_state_transaction import ensure_book_state, get_book_snapshot, get_book_snapshot_token
from config_settings import load_app_config
from llm_provider import get_effective_authorization, make_run_client
from generate_script import LLMGenParams
from tts import (
    TTSEngine,
    VERSION_OVERLAY_EXCLUDED,
    get_resolved_speaker,
    get_voice_alias,
    voice_is_set,
)
from voice_candidates import (
    get_entry_with_current_candidate,
    record_candidate_events,
    record_candidate_transitions,
    reserve_candidate_event_seqs,
)
from replaced_voice_lines import get_speaking_card, get_speaking_name, get_voice_card_entry
from json_metadata import safe_load_json
from utils import get_runtime_data_dir, get_app_config_path, file_lock
from review_startup import get_safe_error, get_safe_file_name
from validation_reporting import get_log_safe_value
from language_prompt_packs import PROMPT_LANGUAGE_MODES
from persona_prompts import PERSONA_SYSTEM_PROMPT, PERSONA_USER_PROMPT, PERSONA_ADVANCED_PROMPT
from persona_validation import (
    DESIGN_COUNT_MAX,
    validate_persona_payload,
    get_design_text_candidates,
    get_design_text_range,
    get_ref_choice_candidates,
    format_ref_choice_candidates,
)
from speaker_traits import find_state_target, get_persona_state_targets, get_state_spoken_lines
from speaker_identity import get_safe_alias_proposals
from lmstudio_settings import ensure_ideal_settings, get_active_llm_config, get_effective_max_tokens
from voice_collisions import (
    get_person_key,
    get_saved_spellings,
    is_split_person,
    get_timed_voices,
    require_one_voice_per_person,
)
from elinalise_speaker_aliases import (
    VOICE_FIELDS,
    _is_card_voice_set,
    get_batch_spelling_groups,
    get_exact_alias_match,
    get_exact_alias_proposal,
    get_safe_persona_alias_proposals,
    get_unique_speakers,
    has_old_link_to_a_voice,
    has_user_settings,
    honorifics_are_distinguishing,
    is_fold_only_claim_on_configured_name,
    is_link_in_the_way,
    normalize_speaker_name,
)
from elinalise_persona_llm import (
    DEFAULT_CONTEXT_LINES,
    PERSONA_CUE_INSTRUCTIONS,
    PERSONA_GROUNDING_RULES,
    PersonaContextRecoveryError,
    _collect_narrator_context,
    _collect_ref_narration,
    _entry_speaker,
    _persona_params,
    _resolve_aliases_batch,
    get_persona_context_limit,
    pick_ref_text,
    request_basic_persona,
    request_persona_with_evidence,
    resolve_persona_system_prompt,
    select_persona_context,
)
from elinalise_voice_config import (
    PERSONA_TEXT_FIELDS,
    StatePublisher,
    get_card_with_shared_versions,
    get_validated_voice_alias_map,
    get_voice_source,
    save_generated_voice_config,
)
from elinalise_failed_previews import get_run_voices, is_failed_text_hidden
from elinalise_advanced_personas import (
    _fallback_compiled_persona,
    _save_generated_preview,
    design_from_chosen_line,
    get_pending_state_targets,
    get_recovered_persona,
    get_requested_speakers,
    get_run_targets,
    get_selected_character_reference,
    get_selected_speakers,
    get_source_persona_cues,
    get_validated_state_discovery,
    is_quote_in_text,
    run_advanced_persona_generation,
)
from elinalise_persona_parts import (
    PERSONA_STAGES,
    PersonaSteps,
    get_missing_input_message,
    get_short_list,
    get_targets_without_input,
    get_unfinished_targets,
    run_persona_part,
)

__all__ = (
    "LLMGenParams",
    "PERSONA_ADVANCED_PROMPT",
    "PERSONA_CUE_INSTRUCTIONS",
    "PERSONA_GROUNDING_RULES",
    "PERSONA_SYSTEM_PROMPT",
    "PERSONA_TEXT_FIELDS",
    "PERSONA_USER_PROMPT",
    "PersonaContextRecoveryError",
    "StatePublisher",
    "VOICE_FIELDS",
    "design_from_chosen_line",
    "ensure_book_state",
    "get_effective_max_tokens",
    "get_exact_alias_match",
    "get_exact_alias_proposal",
    "get_pending_state_targets",
    "get_requested_speakers",
    "get_selected_character_reference",
    "get_selected_speakers",
    "get_source_persona_cues",
    "get_speaking_card",
    "get_unique_speakers",
    "get_validated_state_discovery",
    "get_validated_voice_alias_map",
    "has_user_settings",
    "honorifics_are_distinguishing",
    "is_fold_only_claim_on_configured_name",
    "is_quote_in_text",
    "main",
    "normalize_speaker_name",
    "pick_ref_text",
    "record_candidate_events",
    "record_candidate_transitions",
    "request_basic_persona",
    "request_persona_with_evidence",
    "reserve_candidate_event_seqs",
    "resolve_persona_system_prompt",
    "run_advanced_persona_generation",
    "safe_load_json",
    "save_generated_voice_config",
    "select_persona_context",
    "voice_is_set",
)


def main():
    parser = argparse.ArgumentParser(description="Generate personas for speakers in annotated script")
    parser.add_argument("--new-only", action="store_true", help="Only speakers without a voice yet (tts.voice_is_set), and those whose last preview failed")
    parser.add_argument("--alias-check", action="store_true", help="Use LLM + heuristics to decide alias_of vs truly new character")
    parser.add_argument("--advanced", action="store_true", help="Batch the full script into per-character reference files before compiling voice personas")
    parser.add_argument("--batch-size", type=int, default=40, help="Script entries per advanced discovery batch")
    parser.add_argument("--stage", choices=PERSONA_STAGES, default="all",
                        help="With --advanced: run one part only, from what the part before it saved. 'personas' and "
                             "'descriptions' change no voice, and 'voices' uses no LLM ('all' runs the three parts)")
    parser.add_argument("--speakers", default="", help="Optional comma-separated speaker allowlist")
    parser.add_argument("--speaker", default="", help="One exact speaker name (may contain commas); used by the app")
    parser.add_argument("--book-token", default="", help="Expected active-book identity for targeted generation")
    parser.add_argument("--state-version", default="", help="Regenerate one settled state version from its own evidence")
    parser.add_argument("--age-group", default="", help="Optional age profile to store as a separate voice version")
    parser.add_argument("--recovered-speaker", default="", help="Use the saved persona for this speaker and resume preview generation")
    parser.add_argument("--narration-window", type=int, default=4, help="How many preceding narrator lines to include as intro context")
    parser.add_argument("--context-lines", type=int, default=DEFAULT_CONTEXT_LINES,
                        help="Sample spoken lines per character fed to the persona prompt; the narrator window grows to half of it")
    parser.add_argument("--ref-text", default="", help="Design --speaker's voice from this line of theirs, keeping its persona description")
    parser.add_argument("--design-count", type=int, default=1,
                        help=f"With --ref-text: design this many voices (1-{DESIGN_COUNT_MAX}), each saved as a candidate")
    parser.add_argument("--prompt-language", choices=PROMPT_LANGUAGE_MODES, default=None,
                        help="Override prompts.prompt_language (#3406): opt-in dialogue-convention "
                             "pack ('off' default, 'auto', or a supported language code)")
    args = parser.parse_args()
    if args.ref_text and (not args.speaker or args.advanced or args.age_group
                          or args.new_only or args.recovered_speaker):
        parser.error("--ref-text needs --speaker and no other generation option")
    if not 1 <= args.design_count <= DESIGN_COUNT_MAX:
        parser.error(f"--design-count must be 1-{DESIGN_COUNT_MAX}")
    if args.design_count > 1 and not args.ref_text:
        parser.error("--design-count needs --ref-text")
    if args.state_version:
        if args.age_group:
            parser.error("--state-version cannot be combined with --age-group")
        args.advanced = True
    if args.stage != "all" and (not args.advanced or args.ref_text or args.age_group
                                or args.recovered_speaker or args.alias_check):
        parser.error("--stage needs --advanced, and no --ref-text, --age-group, --recovered-speaker or --alias-check")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    script_path = os.path.join(data_dir, "annotated_script.json")
    voice_config_path = os.path.join(data_dir, "voice_config.json")
    app_config_path = get_app_config_path(data_dir, root, app_dir)

    if not os.path.exists(script_path):
        print(f"Error: {get_safe_file_name(script_path)} not found. Generate script first.")
        sys.exit(1)

    with ensure_book_state(data_dir), file_lock(voice_config_path):
        book_snapshot = get_book_snapshot(data_dir)
    if args.book_token and get_book_snapshot_token(book_snapshot) != args.book_token:
        raise ValueError("Active book changed before persona generation started")
    script = loads_bounded(book_snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH)
    state_targets = get_persona_state_targets(script) if args.advanced or args.state_version else {}
    requested = get_requested_speakers(args)
    if args.state_version:
        if not any(find_state_target(state_targets, speaker, args.state_version)
                   for speaker in (requested or ())):
            raise ValueError("Character state changed before persona generation started")

    # Collect sample lines per speaker + first-appearance narrator context
    samples = {}
    for entry in script:
        speaker = _entry_speaker(entry)
        if not speaker:
            continue
        samples.setdefault(speaker, []).append(entry.get("text", "").strip())

    narrator_context = {}
    context_lines = get_persona_context_limit(args.context_lines)
    window = max(1, int(args.narration_window or 4), context_lines // 2)
    for speaker in samples.keys():
        narrator_context[speaker] = _collect_narrator_context(script, speaker, window)

    # Load existing voice_config (preserve other fields)
    voice_config = copy.deepcopy(get_run_voices(book_snapshot["voices"], data_dir, book_snapshot["book_id"], args))
    original_aliases = get_validated_voice_alias_map(voice_config)
    for name in [name for name, card in voice_config.items() if card is None]:  # null stands for a name without a card
        del voice_config[name]
    initial_voice_config = copy.deepcopy(voice_config)

    selected_speakers = get_selected_speakers(script, voice_config, args, state_targets)
    if not selected_speakers:
        print("No speakers to process.")
        return
    try:
        require_one_voice_per_person(get_timed_voices(voice_config, data_dir), samples, selected_speakers)
    except AppError as refusal:
        print(refusal.detail)
        sys.exit(1)

    if args.advanced:
        selected_speakers = get_unique_speakers(
            selected_speakers, {}, voice_config, original_aliases, args.speaker.strip())
        if not selected_speakers:
            print("No unique speakers to process; existing aliases are preserved.")
            return

    # Load LLM config
    config = load_app_config(app_config_path)

    if args.ref_text:
        # A chosen line needs only the TTS engine: no LLM, no alias work.
        tts_cfg = dict(config.get("tts", {}))
        tts_cfg["compile_codec"] = False
        lines = samples.get(args.speaker, [])
        if args.state_version:
            target = find_state_target(state_targets, args.speaker, args.state_version)
            lines = get_state_spoken_lines(script, target)
        engine = TTSEngine({"tts": tts_cfg})
        # Each design is saved as it lands, so a cancel keeps every finished one (#1313).
        for number in range(1, args.design_count + 1):
            pending_events = []
            designed = design_from_chosen_line(
                voice_config, args.speaker, args.ref_text, lines,
                engine, data_dir, book_id=book_snapshot["book_id"],
                version_id=args.state_version or None, step=f"{number}/{args.design_count}",
                on_transition=pending_events.append)
            save_generated_voice_config(voice_config_path, designed, voice_config,
                                        samples.keys(), {}, book_snapshot=book_snapshot,
                                        pending_events=pending_events)
            voice_config = designed
            print(f"Designed voice {number}/{args.design_count} for {args.speaker}", flush=True)
        print(f"Voice designed for {args.speaker} from the chosen line; any previous voice is kept as a saved candidate.")
        return

    llm_cfg = get_active_llm_config(config)
    base_url = llm_cfg.get("base_url", "http://localhost:11434/v1")
    api_key = llm_cfg.get("api_key", "local")
    model_name = llm_cfg.get("model_name", "richardyoung/qwen3-14b-abliterated:Q8_0")
    llm_mode = config.get("llm_mode", "local")

    # Self-heal a stale/misconfigured local or remote LM Studio before making
    # any calls, mirroring review_script.py/find_nicknames.py. This file has
    # no VRAM watchdog or concurrency wave processing of its own (personas
    # are generated sequentially per speaker/batch), so only the self-heal
    # call applies here.
    lm_status, client = {}, None
    if args.stage != "voices":  # the voices of saved descriptions need no LLM
        _, lm_status, heal_msg = ensure_ideal_settings(
            llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
            authorization=get_effective_authorization(llm_cfg), llm_config=llm_cfg)
        print(heal_msg)

        client = make_run_client(config, llm_cfg, llm_timeout_seconds())

    # Load persona prompts from config, fall back to defaults
    prompts_cfg = config.get("prompts") or {}
    args.persona_reference_chars = prompts_cfg.get("persona_reference_chars", 12000)
    args.persona_allow_unknown_network_context = prompts_cfg.get("persona_allow_unknown_network_context", False)
    args.voice_design_system_prompt = prompts_cfg.get("voice_design_system_prompt")
    args.llm_mode = llm_mode
    args.design_text_range = get_design_text_range(config)
    persona_system, _ = resolve_persona_system_prompt(
        prompts_cfg,
        source_text="\n".join(e["text"] for e in script
                              if isinstance(e, dict) and isinstance(e.get("text"), str)),
        cli_language=args.prompt_language,
    )
    persona_user = prompts_cfg.get("persona_user_prompt") or PERSONA_USER_PROMPT
    persona_advanced = prompts_cfg.get("persona_advanced_prompt") or PERSONA_ADVANCED_PROMPT
    age_instruction = ""
    if args.age_group.strip():
        age_instruction = (f"\nCreate this persona for the character's {args.age_group.strip()} age profile; "
                           "keep the same identity while adapting apparent age and delivery.\n")
        if persona_user is not None:
            persona_user = persona_user + age_instruction
        if persona_advanced is not None:
            persona_advanced = persona_advanced + age_instruction

    # Disable compile_codec for persona previews: compilation overhead
    # outweighs benefit for single generations, and subprocess context
    # can trigger HIP kernel errors on ROCm.
    tts_cfg = dict(config.get("tts", {}))
    tts_cfg["compile_codec"] = False
    engine = TTSEngine({"tts": tts_cfg}) if args.stage in ("all", "voices") else None


    print(f"Processing {len(selected_speakers)} speakers")

    # Step 1: Pre-process exact normalized aliases only. Similar names can be
    # distinct people (for example NITA and NITA'S DAD), so fuzzy identity
    # decisions remain behind the explicit alias-check workflow below.
    resolved_aliases = {}
    remaining_speakers = []

    # The spellings that get a voice in this run come first. Two of them can point at each other here, which would
    # leave a third one alone with a voice of its own (#3728).
    is_requested = get_requested_speakers(args) is not None
    selected_states = state_targets.keys() & selected_speakers
    if is_requested:
        # A named character is one person. If another spelling without a voice stayed behind, the audio would not start.
        # But a saved link of another spelling can give the named one the voice of somebody else. Then no spelling gets one here.
        served = {*original_aliases, *get_unique_speakers(selected_speakers, {}, voice_config, original_aliases, args.speaker.strip())}
        named_people = {person for name in selected_speakers if (person := get_person_key(name)) and (
            name in served or get_person_key(get_resolved_speaker(name, voice_config)) == person)}
        same_people = [name for name in samples if name not in {*selected_speakers, *original_aliases} and get_person_key(name) in named_people
                       and isinstance(card := voice_config.get(name, {}), dict) and get_voice_alias(card) is None
                       and not _is_card_voice_set(get_speaking_card(name, voice_config))]
        selected_speakers = selected_speakers + same_people
    damaged = {name for name, card in voice_config.items() if not isinstance(card, dict)}  # the run names such a speaker as failed, and links nobody to it
    exact_aliases = {speaker: None if speaker in damaged else get_exact_alias_proposal(speaker, voice_config) for speaker in selected_speakers}
    designed_here = {None, *selected_speakers} - original_aliases.keys() - damaged  # a name with a saved link gets no voice of its own
    # State previews go beside an existing base voice. Reserve it for the whole person before a saved
    # link can make another spelling the representative for a new design (#4253). A partial run
    # can leave the spelling with the voice out of the selection.
    selected_names = set(selected_speakers)
    state_people = set() if args.age_group else {get_person_key(name) for name in state_targets}
    if state_people:
        state_people.intersection_update(map(get_person_key, selected_names))
    voices = {name: end for name in samples
              if (name in selected_names or get_person_key(name) in state_people)
              and (end := get_speaking_name(name, voice_config)) and _is_card_voice_set(voice_config[end])}
    own_voices = {name for name, end in voices.items() if name == end}
    state_voices = {}
    for name, end in voices.items():
        person = get_person_key(name)
        if person and person in state_people and person == get_person_key(end) and (name in state_targets or person not in state_voices):
            state_voices[person] = end
    keep_voice = {name: voices.get(name, state_voices[person]) for name in selected_speakers
                  if (person := get_person_key(name)) in state_voices and name not in damaged}
    # A link switches a card off, with all that the user set on it. Only two kinds of cards can take one: a preset with nothing
    # set on it, and the card of a character that the user names, if it has no more than a voice or no voice.
    with_details = {name for name in selected_speakers if (name in own_voices or name not in (requested or ())) and get_speaking_name(name, voice_config) == name
                    and has_user_settings(voice_config[name])}
    keep_card = with_details if is_requested else with_details | own_voices
    outside = {
        speaker: target for speaker in selected_speakers
        if (target := exact_aliases[speaker]) is not None and target not in designed_here
    }
    accepted = get_safe_persona_alias_proposals(
        {speaker: name for speaker, name in outside.items() if speaker not in keep_voice and not is_link_in_the_way(name, speaker, voice_config, samples.keys() - damaged, is_requested, speaker in keep_card)},
        list(voice_config) + selected_speakers, original_aliases, voice_config=voice_config)
    # One refused link means a new voice for the person, and then the other spellings link to that and not to an old card.
    designed_people = {get_person_key(speaker) for speaker in selected_speakers if speaker not in accepted and speaker not in keep_voice}
    batch_spelling_aliases, protected_reps = get_batch_spelling_groups(
        [speaker for speaker in selected_speakers if get_person_key(speaker) in designed_people and speaker not in damaged],
        voice_config, original_aliases, requested_speaker=args.speaker.strip(),
        recovered_speaker=args.recovered_speaker or (args.speaker.strip() if args.state_version or args.age_group.strip() else ""),
    )
    # A state belongs to the exact spelling that supplied its lines. Only a spelling without
    # states or a voice of its own can take a link to the card it speaks with.
    batch_spelling_aliases.update({name: end for name, end in keep_voice.items()
                                   if name not in selected_states and name != end})
    skipped_protected_duplicates = {
        name for name in selected_speakers
        if (person := get_person_key(name)) in protected_reps and protected_reps[person] != name
    }
    grouped = {*batch_spelling_aliases, *batch_spelling_aliases.values(), *skipped_protected_duplicates}

    for speaker in selected_speakers:
        if speaker in keep_voice:
            continue
        heuristic_alias = None if speaker in grouped or speaker in (outside.keys() | with_details) - accepted.keys() else exact_aliases[speaker]

        if heuristic_alias:
            print(f"Exact-name alias detected: {speaker} -> {heuristic_alias}")
            resolved_aliases[speaker] = heuristic_alias
        else:
            if is_split_person(voice_config, speaker):
                print(f"[skip] {speaker} is not linked to another spelling of the name, because the saved "
                      f"voices differ: {get_member_spelling_list(get_saved_spellings(voice_config, speaker))}")
            remaining_speakers.append(speaker)

    if batch_spelling_aliases or skipped_protected_duplicates:
        for speaker, canonical in batch_spelling_aliases.items():
            print(f"Exact-name alias detected: {speaker} -> {canonical}")
            if speaker not in keep_card:  # a kept card gets a copy of the new voice below
                resolved_aliases[speaker] = canonical
        remaining_speakers = [
            speaker for speaker in remaining_speakers
            if speaker not in batch_spelling_aliases and speaker not in skipped_protected_duplicates
        ]

    # Step 2: One-shot batch alias resolution for the remaining speakers (if alias-check is enabled)
    if args.alias_check and remaining_speakers:
        print(f"Running one-shot batch alias resolution for {len(remaining_speakers)} candidates...")
        
        # Split remaining speakers into chunks of 25 to prevent context/output token exhaustion
        chunk_size = 25
        batch_mapping = {}
        batch_proposals = []
        
        for idx in range(0, len(remaining_speakers), chunk_size):
            chunk = remaining_speakers[idx:idx + chunk_size]
            speakers_info = {}
            for speaker in chunk:
                speakers_info[speaker] = {
                    "sample_lines": samples.get(speaker, []),
                    "narrator_context": narrator_context.get(speaker, [])
                }
            
            # Use current configured names plus any previously resolved canonical names as existing references
            existing_configured = list(voice_config.keys()) + list(batch_mapping.values())
            
            print(f"Resolving alias batch {idx//chunk_size + 1} ({len(chunk)} speakers)...")
            chunk_mapping = _resolve_aliases_batch(client, model_name, speakers_info, existing_configured,
                                                   lm_status.get("context_length"), llm_cfg,
                                                   comparison_names=list(voice_config) + selected_speakers)
            batch_proposals.append(chunk_mapping)
            batch_mapping = get_safe_alias_proposals(
                batch_proposals, list(voice_config) + selected_speakers, original_aliases, flatten=False)

        for speaker in remaining_speakers:
            llm_key = get_exact_alias_match(speaker, batch_mapping)
            resolved_name = batch_mapping.get(llm_key) or speaker
            if resolved_name != speaker:
                # LLM identified this as an alias!
                all_possible = list(voice_config.keys()) + remaining_speakers
                canonical_target = get_exact_alias_match(resolved_name, all_possible)
                if not canonical_target or canonical_target == speaker:
                    print(f"Batch LLM mapped '{speaker}' to {get_log_safe_value(resolved_name)} but couldn't resolve canonical spelling. Treating as new.")
                elif is_split_person(voice_config, canonical_target):
                    print(f"[skip] {speaker} is not linked to {canonical_target}, because the saved voices "
                          f"differ: {get_member_spelling_list(get_saved_spellings(voice_config, canonical_target))}")
                elif is_fold_only_claim_on_configured_name(speaker, canonical_target, voice_config):
                    print(f"[skip] {speaker} keeps its configured voice instead of "
                          f"folding onto {canonical_target}")
                else:
                    print(f"Batch LLM alias detected: {speaker} -> {canonical_target}")
                    resolved_aliases[speaker] = canonical_target

    raw_aliases = dict(resolved_aliases)
    # A representative being designed in this run will clear any broken legacy `alias` when saved,
    # so its old loop must not stop its other spellings from linking to it (#3846 / #3728).
    alias_check_config = {
        name: ({k: v for k, v in card.items() if k != "alias"}
               if isinstance(card, dict) and name in selected_speakers and name not in resolved_aliases
               and "alias" in card and not card.get("alias_of")
               and (name == args.speaker.strip() or not has_old_link_to_a_voice(name, voice_config, set(samples)))
               else card)
        for name, card in voice_config.items()
    }
    resolved_aliases = get_safe_persona_alias_proposals(
        resolved_aliases, list(voice_config) + selected_speakers, original_aliases, voice_config=alias_check_config
    )
    final_alias_proposals = {speaker: raw_aliases[speaker] for speaker in resolved_aliases}

    # Step 3: Generate personas for remaining truly unique speakers
    unique_speakers = [
        speaker for speaker in get_unique_speakers(
            selected_speakers, resolved_aliases, voice_config, original_aliases, args.speaker.strip())
        if speaker not in skipped_protected_duplicates and (speaker not in keep_voice or speaker in selected_states)
    ]
    # A saved link or a kept card can rule out a new link between two spellings of a person. Then a copy keeps them together.
    unlinkable = {speaker: name for speaker, name in batch_spelling_aliases.items() if speaker in unique_speakers and name in unique_speakers}
    unique_speakers = [name for name in unique_speakers if name not in unlinkable]
    if is_requested:
        # A refused link is no reason for a second voice.
        served_people = {get_person_key(name) for name in unique_speakers if name not in same_people}
        unique_speakers = [name for name in unique_speakers if name not in same_people or get_person_key(name) not in served_people]
    else:
        # A spelling with a saved link keeps its voice here, and then the other spellings of the person keep theirs.
        # New states go beside the voice that a name has, so they are still made.
        others = samples.keys() - {*unique_speakers, *resolved_aliases, *skipped_protected_duplicates, *unlinkable}
        kept_people = {get_person_key(name) for name in others if (voice := get_speaking_name(name, voice_config)) is not None
                       and (get_person_key(voice) != get_person_key(name) if voice in unique_speakers else _is_card_voice_set(get_speaking_card(name, voice_config)))}
        kept = [name for name in unique_speakers
                if get_person_key(name) in kept_people and get_speaking_name(name, voice_config) is not None
                and not (args.advanced and state_targets.get(name))]
        for name in kept:
            print(f"[skip] {name} keeps its voice, because another spelling of the name keeps its voice through a saved link")
        unique_speakers = [name for name in unique_speakers if name not in kept]

    def get_reported_failures():
        """The failed names, and the spellings and links of these people that still have no voice in the saved book."""
        failed_speakers = {item.split("/", 1)[0] for item in failures}
        failed_people = {get_person_key(name) for name in failed_speakers}
        saved = safe_load_json(voice_config_path, default={})
        return failures + [speaker for speaker in selected_speakers if speaker not in failed_speakers
                           and (get_person_key(speaker) in failed_people or final_alias_proposals.get(speaker) in failed_speakers)
                           and not get_speaking_name(speaker, saved)]

    def save_config(initial, added=()):
        failed_speakers = {item.split("/", 1)[0] for item in failures}
        # A protected name takes no link, so its other spelling gets a copy of the new voice and keeps its own saved voices.
        copies = [(speaker, representative) for speaker in selected_speakers if speaker not in original_aliases
                  and (representative := protected_reps.get(get_person_key(speaker)))]
        copies += unlinkable.items()
        # A saved link between two spellings stays. If the one at its end has no lines and no voice, only a copy gives the link a voice.
        copies += [(end, name) for name in unique_speakers for link in initial_voice_config.keys() & samples.keys()
                   if link not in {*unique_speakers, *dict(copies)} and (end := get_speaking_name(link, initial_voice_config)) not in (None, *samples)
                   and get_person_key(end) == get_person_key(link) == get_person_key(name)
                   and not _is_card_voice_set(initial_voice_config[end])]
        for speaker, representative in copies:
            shown, card = ((speaker, voice_config.get(speaker, {})) if speaker in {*voice_config, *unlinkable}
                           else get_voice_card_entry(initial_voice_config, speaker))
            if (isinstance(card, dict)
                    and representative not in (shown, *failed_speakers)
                    and isinstance(voice_config.get(representative), dict)
                    and get_voice_source(voice_config[representative]) != get_voice_source(initial_voice_config.get(representative) or {})):
                own, kept = {}, {"candidates", "active_candidate"}
                if speaker in voice_config:  # the card keeps all that the user set on it
                    own, kept = get_entry_with_current_candidate(card), {*VERSION_OVERLAY_EXCLUDED, *(voice_config[representative].keys() - VOICE_FIELDS)}
                voice_config[speaker] = get_entry_with_current_candidate({**own, **{
                    key: value for key, value in voice_config[representative].items()
                    if key not in (*kept, "narrator_strategy", "alias", "alias_of")}})
        # Never write an alias from a voiceless spelling to a failed voiceless representative (#3728 / Finding 8a).
        # An unset preset is no voice either: a link to it would keep the next run from making one (#3751).
        def has_voice(name):
            end = get_speaking_name(name, initial)
            return end is not None and _is_card_voice_set(initial[end])
        effective_alias_proposals = {
            speaker: canonical for speaker, canonical in final_alias_proposals.items()
            if canonical not in failed_speakers or has_voice(canonical) or has_voice(speaker)
        }
        try:
            save_generated_voice_config(voice_config_path, voice_config, initial,
                                        samples.keys(), effective_alias_proposals, book_snapshot=book_snapshot,
                                        failed=failures, added=added, failed_text_hidden=is_failed_text_hidden(args))
            print(f"Updated voice_config saved to {get_safe_file_name(voice_config_path)}")
        except Exception as error:
            print(f"Failed to save voice_config.json: {get_safe_error(error)}")
            raise

    print(f"Generating personas for {len(unique_speakers)} unique speakers...")
    if (asked := args.speaker.strip()) and not unique_speakers:
        if asked in keep_voice:
            print(f"[skip] {asked} keeps its voice because another spelling of the name has character states.")
        elif shared := final_alias_proposals.get(asked) or get_speaking_name(asked, voice_config):
            print(f"No new voice was made for {asked}, because it uses the voice of {shared}. To change the voice of both, regenerate {shared}.")

    if args.advanced:
        publisher = StatePublisher(voice_config_path, initial_voice_config, book_snapshot, samples, is_failed_text_hidden(args))

        # An unset state card would adopt its first preview as a second base voice. A saved link to
        # an exact name can also prevent that name from taking a link itself. Both need the base.
        shared_bases = {name: end for name, end in keep_voice.items() if name != end and name not in resolved_aliases
                        and (name not in selected_states or name not in voices) and not get_voice_alias(voice_config.get(name))}

        def with_kept_voices(current):
            if not shared_bases:
                return current
            updated = dict(current)
            for name, end in shared_bases.items():
                if current.get(name) != initial_voice_config.get(name) or end not in current:
                    continue
                card = get_speaking_card(end, current)
                if current.get(name):  # a preset keeps its own settings and versions
                    preset = current[name]
                    card = {**preset, **{key: value for key, value in card.items()
                                        if key in VOICE_FIELDS and key not in VERSION_OVERLAY_EXCLUDED
                                        and (key not in ("character_style", "default_style") or key not in preset)}}
                else:
                    # Other spellings' idle states stay on their cards; keep manual and playback versions (#4513).
                    card = get_card_with_shared_versions(card)
                updated[name] = card
            return updated

        def publish_state(generated, speaker, version_id):
            def get_current_card(current, name, card):
                if name not in shared_bases or current.get(name):
                    return card
                shared = with_kept_voices(current).get(name)
                if not _is_card_voice_set(shared):
                    return card
                versions = shared.get("versions")
                versions = dict(versions) if isinstance(versions, dict) else {}
                versions[version_id] = card["versions"][version_id]
                return {**shared, "versions": versions}

            # The source can change during the receiving card's first preview.
            current = publisher.publish(generated, speaker, version_id, get_current_card=get_current_card)
            # Each publication refreshes the working copy from disk. Other spellings still await their turn.
            return with_kept_voices(current)

        steps = PersonaSteps(data_dir, book_snapshot["book_id"], book_snapshot["script_sha256"])
        run_options = {
            "system_prompt": persona_system,
            "advanced_prompt": persona_advanced,
            "context_length": lm_status.get("context_length"),
            "llm_config": llm_cfg,
            "book_id": book_snapshot["book_id"],
        }
        if args.stage != "all":
            targets = get_run_targets(script, unique_speakers, with_kept_voices(voice_config), args, state_targets)
            try:
                if args.new_only:  # as with voices: what is saved stays, so a stopped part goes on where it was
                    unfinished = get_unfinished_targets(steps, args.stage, targets)
                    if targets and not unfinished:
                        print("This part is already saved for every selected character. "
                              'To make it again, set "Apply to" to all characters.')
                        return
                    targets = unfinished
                elif args.stage == "personas":  # the other parts read the file next. Stop before the LLM is paid (#4596)
                    steps.get_records([])
                without_input = get_targets_without_input(steps, args.stage, targets)
            except (JSONDepthError, RecursionError) as error:
                print(f"Cannot read saved persona parts ({get_safe_file_name(steps.path)}): {type(error).__name__}. "
                      "Restore or remove the file, then run this part again.")
                sys.exit(1)
            if without_input:
                print(get_missing_input_message(args.stage, without_input))
                sys.exit(1)
        if args.stage in ("personas", "descriptions"):
            failures = run_persona_part(script, targets, samples, steps, client, model_name, data_dir, args, **run_options)
            saved = len(targets) - len(failures)
            result = "personas" if args.stage == "personas" else "voice descriptions"
            print(f"Saved {result}: {saved} of {len(targets)}. No voice was changed.")
            if failures:
                print(f"No {result} for: {get_short_list(failures)}. Run this part again, or check the log above.")
                sys.exit(1)
            return

        failures, voice_config = run_advanced_persona_generation(
            script=script,
            selected_speakers=unique_speakers,
            samples=samples,
            voice_config=with_kept_voices(voice_config),
            client=client,
            model_name=model_name,
            engine=engine,
            root=data_dir,
            args=args,
            state_publisher=publish_state,
            state_targets=state_targets,
            steps=None if args.age_group.strip() else steps,  # the parts have no age profiles
            **run_options,
        )
        if args.age_group.strip():
            for speaker in unique_speakers:
                if speaker in failures:
                    continue
                current = voice_config.get(speaker)
                if not isinstance(current, dict):
                    continue
                snapshot = {k: v for k, v in current.items()
                            if k not in {"versions", "candidates", "active_version", "active_candidate"}}
                snapshot["age_group"] = args.age_group.strip()
                if not isinstance(current.get("versions"), dict):
                    current["versions"] = {}
                current["versions"][args.age_group.strip()] = snapshot
        save_config(publisher.base, publisher.added)
        if failures:
            raise RuntimeError("Persona generation failed for: " + ", ".join(get_reported_failures()))
        return

    failures = []

    for speaker in unique_speakers:
        lines = samples.get(speaker, [])
        try:
            print(f"Generating persona for: {speaker} ({len(lines)} lines samples)")

            sample_text, intro_blob = select_persona_context(
                lines, narrator_context.get(speaker, []), context_lines)
            ref_candidates = get_ref_choice_candidates(
                lines, *args.design_text_range,
                narration_lines=_collect_ref_narration(script, speaker))
            candidates = get_design_text_candidates(lines, *args.design_text_range, spoken_limit=True)
            allowed_ref_texts = set(candidates) | set(ref_candidates)

            if persona_user is None:
                raise RuntimeError("Persona user prompt is unavailable")
            user_prompt = persona_user.format(
                speaker=speaker,
                narrator_context=intro_blob,
                sample_lines=sample_text,
                ref_candidates=format_ref_choice_candidates(ref_candidates),
            )

            messages = [
                {"role": "system", "content": persona_system},
                {"role": "user", "content": user_prompt}
            ]
            recovered = (speaker == args.recovered_speaker and
                         isinstance(voice_config.get(speaker), dict))
            if recovered:
                parsed = get_recovered_persona(voice_config[speaker], args.age_group)
                voice_config[speaker] = parsed
                print(f"Using recovered persona for {speaker}; skipping the LLM request.")
            elif not allowed_ref_texts:
                print(f"No usable reference passage for {speaker} within the design limits.")
                failures.append(speaker)
                continue
            else:
                params = _persona_params(messages[0]["content"], lm_status.get("context_length"),
                                         llm_cfg, 400, 0.3)
                evidence = [("sample_lines", line) for line in lines[:context_lines]]
                evidence += [("narrator_context", line) for line in
                             narrator_context.get(speaker, [])[:context_lines]]
                parsed = request_basic_persona(
                    client, model_name, messages[0]["content"], persona_user, speaker,
                    evidence, ref_candidates, params)
            description = ""
            ref_text = ""
            if isinstance(parsed, dict):
                try:
                    validated = validate_persona_payload(parsed, ref_candidates=ref_candidates)
                    description, ref_text = validated["description"], validated["ref_text"]
                except ValueError as exc:
                    print(f"Warning: persona integrity check failed for {speaker}: {type(exc).__name__}")

            if not description:
                print(f"Warning: LLM did not return a valid persona for {speaker}; using fallback.")
                # Fallback to compiled fallback persona
                description, ref_text = _fallback_compiled_persona({
                    "name": speaker,
                    "sample_lines": lines
                }, args.design_text_range)

            # The design text must be one of the character's own lines inside
            # the Voice Design length range (#1232), or one of the numbered
            # candidate passages. A recovered persona keeps the user's text.
            if not recovered and ref_text not in allowed_ref_texts:
                ref_text = ref_candidates[0] if ref_candidates else candidates[0]
            if not ref_text:
                ref_text = pick_ref_text(lines, args.design_text_range)

            # Generate and save voice preview
            if not _save_generated_preview(data_dir, engine, voice_config, speaker, description, ref_text,
                                           book_id=book_snapshot["book_id"]):
                failures.append(speaker)
                continue
            if args.age_group.strip() and isinstance(voice_config.get(speaker), dict):
                current = voice_config[speaker]
                snapshot = {k: v for k, v in current.items()
                            if k not in {"versions", "candidates", "active_version", "active_candidate"}}
                snapshot["age_group"] = args.age_group.strip()
                if not isinstance(current.get("versions"), dict):
                    current["versions"] = {}
                current["versions"][args.age_group.strip()] = snapshot

        except Exception as e:
            print(f"Unhandled error for {speaker}: {type(e).__name__}")
            failures.append(speaker)

    save_config(initial_voice_config)

    if failures:
        raise RuntimeError("Persona generation failed for: " + ", ".join(get_reported_failures()))


if __name__ == '__main__':
    main()
