"""Context selection, prompt resolution, and evidence-bounded LLM requests for persona generation."""

import json
import string
from functools import partial
from config_settings import get_llm_retry_delay_settings
from generate_script import (
    LLMGenParams,
    call_llm_for_object,
    split_failed_chunk,
    ensure_run_request_params,
)
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    append_persona_pack,
    get_language_pack_fingerprint,
    is_default,
    resolve_active_language_pack,
    validate_prompt_language_mode,
)
from persona_prompts import PERSONA_SYSTEM_PROMPT
from persona_validation import (
    validate_persona_payload,
    DESIGN_TEXT_MIN_CHARS,
    DESIGN_TEXT_MAX_CHARS,
    get_ref_choice_candidates,
    format_ref_choice_candidates,
    REF_NARRATION_REACH,
    REF_CANDIDATES_NOT_LISTED,
)
from speaker_traits import get_entry_speaker, is_narrator_label
from speaker_identity import get_safe_alias_proposals
from lmstudio_settings import get_effective_max_tokens


DEFAULT_CONTEXT_LINES = 8


def get_persona_context_limit(context_lines):
    """Normalize the documented sample count using the existing CLI bound."""
    return max(1, min(int(context_lines or DEFAULT_CONTEXT_LINES), 200))


def select_persona_context(lines, narrator_context, context_lines=DEFAULT_CONTEXT_LINES):
    """-> (sample_text, intro_blob) for the persona prompt: the first
    `context_lines` spoken lines and up to as many narrator lines (#522 12.1:
    10 / 25 / 50 / 100 or custom, from the Voices tab)."""
    n = get_persona_context_limit(context_lines)
    sample_text = "\n".join(lines[:n])
    intro = narrator_context[:n]
    intro_blob = "\n".join(intro) if intro else "(No nearby narrator intro lines found.)"
    return sample_text, intro_blob


def _collect_narrator_entries(script, speaker, window=4):
    """Gather unique nearest-first (index, text) narrator lines within `window` entries of any appearance."""
    context_entries = []
    seen_lines = set()
    window = max(1, int(window or 4))

    # Find all indices of the speaker's appearances in the script
    speaker_indices = []
    for i, entry in enumerate(script):
        if _entry_speaker(entry) == speaker:
            speaker_indices.append(i)

    # For each appearance, look at the window around it nearest-first:
    # idx + 1, idx - 1, idx + 2, idx - 2, ... so an immediate attribution
    # after a line is not pushed out by earlier narrator lines.
    for idx in speaker_indices:
        for distance in range(1, window + 1):
            for j in (idx + distance, idx - distance):
                if j < 0 or j >= len(script):
                    continue
                entry = script[j]
                entry_speaker = _entry_speaker(entry).upper()
                entry_text = _entry_text(entry)
                if is_narrator_label(entry_speaker) and entry_text:
                    if entry_text not in seen_lines:
                        seen_lines.add(entry_text)
                        context_entries.append((j, entry_text))
                        if len(context_entries) >= window:
                            return context_entries

    return context_entries


def _collect_narrator_context(script, speaker, window=4):
    """Gather unique narrator lines within `window` entries (before and after) of any appearance.

    - Scans both before and after each appearance.
    - Looks at all appearances, not just the first.
    - Accepts the supported narrator labels.
    """
    return [text for _, text in _collect_narrator_entries(script, speaker, window)]


def _collect_ref_narration(script, speaker):
    """The narration near a speaker, in book order, so joined passages read as the book does."""
    return [text for _, text in sorted(_collect_narrator_entries(script, speaker, REF_NARRATION_REACH))]


def _persona_params(system_prompt, context_length, llm_config, max_tokens, temperature):
    llm_config = llm_config or {}
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config, context_length)
    return LLMGenParams(
        system_prompt=system_prompt, user_prompt_template="", max_tokens=max_tokens,
        temperature=temperature, context_length=limits["context_length"],
        max_input_tokens=limits["max_input_tokens"],
        hard_max_tokens=limits["max_output_tokens"] or LLMGenParams.hard_max_tokens,
        task_max_tokens=max_tokens, task_hard_max_tokens=LLMGenParams.hard_max_tokens,
        provider_extra_body=llm_config.get("provider_extra_body"),
        structured_output=llm_config.get("structured_output", "auto"),
        api_retry_limit=llm_config.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm_config),
        on_api_exhaustion=llm_config.get("on_api_exhaustion", "fail"),
    )


def _persona_attempt_observer(record):
    """Keep shared retry diagnostics visible in the persona process log."""
    print(json.dumps({"persona_attempt": record}, ensure_ascii=False), flush=True)


PERSONA_GROUNDING_RULES = (
    " Unknown, unspecified, not reported, or not stated never means absent, neutral, normal, or"
    " lacking. Omit statements about unknown traits entirely. Preserve conflicting age values "
    "separately from conflicting accent values. Do not pair facts from separate source IDs or "
    "observations unless one source explicitly establishes that connection. Avoid unsupported "
    "negative claims and no-indication statements. A concise persona may contain fewer than two"
    " sentences when evidence is sparse.\nUse only supported speaker traits. Do not infer age or"
    " accent from names, occupation, setting, or statements about other people. Omit unknown "
    "age/accent; unspecified accent does not mean neutral or no accent. Preserve explicitly "
    "requested voice-design choices as choices, not source facts. If observations conflict, "
    "preserve that uncertainty. Keep supported delivery cues, including situation-dependent "
    "changes. Choose ref_choice (1-based ref_candidates number) or copy ref_text exactly from "
    "one supplied reference_sample or sample line; do not paraphrase, combine samples, or "
    "invent dialogue. Return one JSON object with description and ref_choice or ref_text."
)


PERSONA_CUE_INSTRUCTIONS = (
    "\nUse the source-indexed entries as independent evidence. Their list positions do not "
    "establish relationships between facts. Describe age uncertainty and accent uncertainty "
    "independently. Unknown accent must be omitted; never say the voice lacks an accent or has "
    "a neutral accent. Keep ALL explicit delivery variations supported by these entries, "
    "including shouting when stated. Do not add statements about traits that are not reported. "
    "Description length is a maximum guideline, not a requirement to fill missing information."
)


class PersonaContextRecoveryError(RuntimeError):
    """Selected evidence could not be recovered on the active runtime."""


def is_persona_network_runtime(client, llm_mode, llm_config):
    """Read endpoint classification from the serving profile or shared dispatch."""
    from llm_provider import FailoverClient
    from lmstudio_settings import is_remote_llm
    if isinstance(client, FailoverClient):
        profile = client.ensure_active_runtime_profile()
        if profile is not None:
            return profile["is_remote"]
    return is_remote_llm(llm_mode, (llm_config or {}).get("base_url", ""))


def request_persona_with_evidence(client, model_name, system_prompt, build_prompt,
                                  evidence, params, label, max_prompt_chars=None, validate_object=None,
                                  ensure_prompt=None, build_minimal_source_prompt=None,
                                  unknown_context_prompt_chars=None, allow_unknown_network_context=False,
                                  llm_mode="local", llm_config=None):
    """Preserve fixed instructions and recover selected evidence in smaller calls."""
    # build_prompt can carry candidate validation/shrinking hooks as attributes
    # so callers keep the existing 7-argument request signature.
    validate = validate_object or partial(
        validate_persona_payload, ref_candidates=getattr(build_prompt, "ref_candidates", None))
    ensure_prompt = ensure_prompt or getattr(build_prompt, "ensure_prompt", None)
    build_minimal_source_prompt = build_minimal_source_prompt or getattr(
        build_prompt, "build_minimal_source_prompt", None)

    def fits(prompt):
        runtime_params = ensure_run_request_params(client, params)
        context = getattr(runtime_params, 'context_length', None)
        limit = max_prompt_chars
        if (not context and unknown_context_prompt_chars is not None
                and not (allow_unknown_network_context
                         and is_persona_network_runtime(client, llm_mode, llm_config))):
            limit = min(limit, unknown_context_prompt_chars) if limit is not None else unknown_context_prompt_chars
        if limit is not None and len(prompt) > limit:
            return False
        if context or runtime_params.max_input_tokens:
            from lmstudio_settings import TokenBudgetError
            budget = getattr(runtime_params, 'max_tokens', 600)
            try:
                return get_effective_max_tokens(
                    budget, context, [{'content': system_prompt}, {'content': prompt}],
                    getattr(runtime_params, 'hard_max_tokens', None), scale_to_context=False,
                    max_input_tokens=runtime_params.max_input_tokens) >= min(budget, runtime_params.hard_max_tokens)
            except TokenBudgetError:
                return False
        return True

    def get_groups(parts, builder):
        # Balance serialized request sizes, preserving item order inside each batch.
        if ensure_prompt is not None:
            ensure_prompt(lambda: builder([]), fits)
        if not fits(builder([])):
            raise PersonaContextRecoveryError(label + ': fixed instructions exceed active budget')
        if any(not fits(builder([part])) for part in parts):
            return None
        import math
        base = len(builder([]))
        capacity = max(1, (max_prompt_chars or len(builder(parts))) - base)
        count = max(2, math.ceil(max(0, len(builder(parts)) - base) / capacity))
        indexed = sorted(enumerate(parts), key=lambda pair: len(builder([pair[1]])), reverse=True)
        while count <= len(parts):
            groups = [[] for _ in range(count)]
            for pair in indexed:
                candidates = [i for i, group in enumerate(groups)
                              if fits(builder([v for _, v in sorted(group + [pair])]))]
                if not candidates:
                    break
                target = min(candidates, key=lambda i: len(builder([v for _, v in groups[i]])))
                groups[target].append(pair)
            else:
                return [[v for _, v in sorted(group)] for group in groups if group]
            count += 1
        return None

    def request(prompt):
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        result = call_llm_for_object(
            client, model_name, system_prompt, prompt, params, label=label,
            validate_object=validate, max_retries=2, attempt_observer=observe)
        exhausted_context = ((getattr(client, "switched", False)
            or (allow_unknown_network_context
                and is_persona_network_runtime(client, llm_mode, llm_config))) and any(
            attempt.get("error_category") == "context_budget"
            or attempt.get("finish_reason") == "length" for attempt in attempts))
        return result, exhausted_context

    def merge(drafts):
        if len(drafts) == 1:
            return drafts[0]

        def build_merge(values):
            return (build_prompt([]) + "\n\nSupported partial persona drafts (not new source text):\n"
                    + json.dumps(values, ensure_ascii=False)
                    + "\nCombine all supported observations into one concise persona. "
                      "Keep ref_text from one draft. Return description and ref_text only.")

        prompt = build_merge(drafts)
        if len(drafts) == 2 and ensure_prompt is not None:
            prompt = ensure_prompt(lambda: build_merge(drafts), fits)
        result = request(prompt)[0] if fits(prompt) else None
        if isinstance(result, dict):
            return validate(result)
        if len(drafts) <= 2:
            raise PersonaContextRecoveryError(label + ": recovered drafts cannot be combined safely")
        if ensure_prompt is not None:
            largest_pair = sorted(drafts, key=lambda draft: len(json.dumps(
                draft, ensure_ascii=False)), reverse=True)[:2]
            ensure_prompt(lambda: build_merge(largest_pair), fits)
        groups = get_groups(drafts, build_merge) if max_prompt_chars is not None else None
        if groups is None:
            middle = len(drafts) // 2
            groups = [drafts[:middle], drafts[middle:]]
        reduced = [merge(group) for group in groups]
        if len(json.dumps(reduced)) >= len(json.dumps(drafts)):
            raise PersonaContextRecoveryError(label + ": recovered drafts did not shrink")
        return merge(reduced)

    def recover(parts, required=False):
        if ensure_prompt is not None:
            ensure_prompt(lambda: build_prompt([]), fits)
        prompt = build_prompt(parts)
        if (not fits(prompt) and ensure_prompt is not None
                and build_minimal_source_prompt is not None
                and fits(build_minimal_source_prompt(parts))):
            prompt = ensure_prompt(lambda: build_prompt(parts), fits)
        elif len(parts) <= 1 and ensure_prompt is not None:
            prompt = ensure_prompt(lambda: build_prompt(parts), fits)
        if not fits(prompt):
            result, exhausted_context = None, True
        else:
            result, exhausted_context = request(prompt)
        if isinstance(result, dict):
            return validate(result)
        if not exhausted_context:
            if required:
                raise PersonaContextRecoveryError(label + ": an evidence request failed")
            return result
        if len(parts) > 1:
            groups = get_groups(parts, build_prompt) if max_prompt_chars is not None else None
            if groups is None:
                middle = len(parts) // 2
                groups = [parts[:middle], parts[middle:]]
        elif parts:
            kind, text = parts[0]
            fragments = split_failed_chunk(text, minimum_chars=200)
            groups = [[(kind, fragment)] for fragment in fragments]
        else:
            groups = []
        if not groups:
            raise PersonaContextRecoveryError(label + ": fixed instructions or minimum evidence exceed active context")
        return merge([recover(group, required=True) for group in groups])

    return recover(list(evidence))


def request_basic_persona(client, model_name, system_prompt, persona_user, speaker, evidence,
                          ref_candidates, params):
    """Ask for one basic persona, showing numbered passages only while they cost no evidence."""
    uses_ref_candidates = any(
        field == "ref_candidates" for _, field, _, _ in string.Formatter().parse(persona_user))
    listed = list(ref_candidates) if uses_ref_candidates else []
    shown = list(listed)

    def build_prompt(parts, show_candidates=True):
        # A split request leaves the list out: it repeats lines, and would crowd out the evidence.
        numbered = listed if show_candidates and uses_ref_candidates and parts == evidence else []
        shown[:] = numbered
        return persona_user.format(
            speaker=speaker,
            narrator_context="\n".join(text for kind, text in parts if kind == "narrator_context")
            or "(No nearby narrator intro lines found.)",
            sample_lines="\n".join(text for kind, text in parts if kind == "sample_lines"),
            ref_candidates=format_ref_choice_candidates(numbered) or REF_CANDIDATES_NOT_LISTED)

    def ensure_shorter_list(builder, fits):
        prompt = builder()
        while listed and not fits(prompt):
            listed.pop()
            prompt = builder()
        return prompt

    vars(build_prompt).update(
        ref_candidates=shown,
        ensure_prompt=ensure_shorter_list,
        build_minimal_source_prompt=partial(build_prompt, show_candidates=False),
    )
    return request_persona_with_evidence(
        client, model_name, system_prompt, build_prompt, evidence, params, f"PERSONA {speaker}")


def _resolve_aliases_batch(client, model_name, speakers_info, existing_names,
                           context_length=None, llm_config=None, comparison_names=None):
    """Resolve aliases for all speakers in a single one-shot LLM call.

    speakers_info is a dict:
    {
      "SPEAKER_NAME": {
         "sample_lines": [...],
         "narrator_context": [...]
      }
    }

    Returns a dict mapping each raw speaker label to its canonical group leader name.
    """
    if not speakers_info:
        return {}

    comparison_names = list(dict.fromkeys(comparison_names if comparison_names is not None
                                         else list(speakers_info) + list(existing_names)))
    prompt_items = []
    for speaker, info in speakers_info.items():
        samples = "\n".join(f"  - {line}" for line in info["sample_lines"][:3])
        context = "\n".join(f"  - {line}" for line in info["narrator_context"][:2])
        prompt_items.append(
            f"Speaker label: '{speaker}'\n"
            f"Nearby narrator context:\n{context or '  (None)'}\n"
            f"Sample spoken lines:\n{samples or '  (None)'}"
        )

    formatted_speakers = "\n\n---\n\n".join(prompt_items)
    candidates = "\n".join(f"- {name}" for name in comparison_names) if comparison_names else "(none)"

    prompt = (
        "You are an expert audiobook production assistant specializing in character identification.\n"
        "Below is a list of speaker labels found in a script, along with their sample lines and surrounding narrator context.\n\n"
        "Your task is to analyze these speakers globally and identify which labels represent the same character (aliases/variants) "
        "and which are truly distinct characters. Group them under a single canonical name (preferably the most complete or common name).\n\n"
        "Rules:\n"
        "1. Identify duplicates, minor spelling variations, honorific variations (e.g., 'Mr. Darcy' and 'Darcy'), and nickname vs full name relationships.\n"
        "2. For each input speaker label, specify its resolved canonical name.\n"
        "3. If a speaker is unique and has no other aliases, its canonical name should just be itself.\n"
        "4. You can also map a speaker label to one of the existing configured characters listed below if it is a match.\n\n"
        f"Comparison character labels (script and configured):\n{candidates}\n\n"
        "Return ONLY one JSON object where keys are the original input speaker labels, and values are their resolved canonical names.\n"
        "Example shape:\n"
        "{\n"
        "  \"DARCY\": \"MR. DARCY\",\n"
        "  \"ELIZABETH BENNET\": \"ELIZABETH BENNET\",\n"
        "  \"LIZZY\": \"ELIZABETH BENNET\"\n"
        "}\n\n"
        f"Speakers to analyze:\n\n{formatted_speakers}"
    )

    try:
        messages = [
            {"role": "system", "content": "You are a precise casting director. You output ONLY valid JSON."},
            {"role": "user", "content": prompt}
        ]
        params = _persona_params(messages[0]["content"], context_length, llm_config,
                                 max(1500, len(speakers_info) * 80), 0.1)
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        result = call_llm_for_object(
            client, model_name, messages[0]["content"], messages[1]["content"], params,
            label="PERSONA ALIAS RESOLUTION", max_retries=2,
            attempt_observer=observe)
        if (not isinstance(result, dict) and getattr(client, "switched", False)
                and any(attempt.get("error_category") == "context_budget"
                        or attempt.get("finish_reason") == "length" for attempt in attempts)):
            targets = list(speakers_info.items())
            if len(targets) > 1:
                middle = len(targets) // 2
                parts = [dict(targets[:middle]), dict(targets[middle:])]
            else:
                speaker, info = targets[0]
                evidence = [("sample_lines", line) for line in info["sample_lines"][:3]]
                evidence += [("narrator_context", line) for line in info["narrator_context"][:2]]
                if len(evidence) > 1:
                    middle = len(evidence) // 2
                    groups = [evidence[:middle], evidence[middle:]]
                elif evidence:
                    kind, text = evidence[0]
                    texts = split_failed_chunk(text, minimum_chars=200)
                    groups = [[(kind, part)] for part in (texts or [])]
                else:
                    groups = []
                parts = [{speaker: {kind: [text for field, text in group if field == kind]
                                   for kind in ("sample_lines", "narrator_context")}}
                         for group in groups]
            if parts:
                proposals = [_resolve_aliases_batch(
                    client, model_name, part, existing_names, context_length, llm_config,
                    comparison_names=comparison_names) for part in parts]
                return get_safe_alias_proposals(proposals, comparison_names)

        if isinstance(result, dict):
            # Normalize keys and values to match exact input names casing
            resolved = {}
            for k, v in result.items():
                if isinstance(k, str) and isinstance(v, str):
                    resolved[k.strip()] = v.strip()
            return resolved
    except Exception as e:
        print(f"Warning: Batch alias resolution failed: {type(e).__name__}")

    return {}


def pick_ref_text(lines, design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)):
    candidates = get_ref_choice_candidates(lines, *design_text_range)
    return candidates[0] if candidates else ""


def _as_list(value):
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _unique_extend(existing, values, limit=80, *, key_fn=str.lower):
    existing = list(existing[:max(0, limit)])
    seen = {key_fn(str(v).strip()) for v in existing if str(v).strip()}
    for value in _as_list(values):
        if len(existing) >= limit:
            break
        key = key_fn(value)
        if key not in seen:
            existing.append(value)
            seen.add(key)
        if len(existing) >= limit:
            break
    return existing


def _entry_speaker(entry):
    return get_entry_speaker(entry)


def _entry_text(entry):
    return (entry.get("text") or "").strip()


def _batch_entries(script, batch_size):
    batch_size = max(1, int(batch_size or 40))
    for start in range(0, len(script), batch_size):
        yield start, script[start:start + batch_size]


def resolve_persona_system_prompt(prompts_cfg, *, source_text=None, cli_language=None):
    """Resolve the persona system prompt and optional active language-pack fingerprint.

    Custom user ``persona_system_prompt`` values are never modified.
    Setup saves the shipped text with every Save, so a stored copy of it is not an edit.
    """
    prompts_cfg = prompts_cfg or {}
    custom = prompts_cfg.get("persona_system_prompt")
    mode = validate_prompt_language_mode(
        cli_language if cli_language is not None else prompts_cfg.get(PROMPT_LANGUAGE_KEY) or "off")
    shipped_defaults = (PERSONA_SYSTEM_PROMPT,) if isinstance(PERSONA_SYSTEM_PROMPT, str) else ()
    if mode == "off" or not is_default(custom, shipped_defaults):
        return custom or PERSONA_SYSTEM_PROMPT, None
    sys_prompt = PERSONA_SYSTEM_PROMPT
    if not sys_prompt:
        return custom or sys_prompt, None
    pack = resolve_active_language_pack(mode, source_text=source_text)
    if pack is None:
        return sys_prompt, None
    return append_persona_pack(sys_prompt, pack), get_language_pack_fingerprint(pack)


# What Setup shows and what a blank or missing prompts.voice_design_system_prompt means (#3608).
VOICE_DESIGN_SYSTEM_PROMPT = PERSONA_GROUNDING_RULES.strip()


def get_voice_design_system_message(persona_system, voice_design_system=None):
    """The whole SYSTEM message of an Advanced persona request.

    The shared persona system prompt comes first, so its custom text and
    language pack apply here too. The Voice Design system prompt follows it.
    """
    rules = (voice_design_system or "").strip() or VOICE_DESIGN_SYSTEM_PROMPT
    return f"{persona_system} {rules}"
