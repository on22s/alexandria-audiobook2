"""Pass 2 attribution, Pass 3 delivery instructions, voting, and PassExhausted.

Layer 4 of the three_pass_generate split (#4261); depends on settings, cast context, and segment step.
"""

import itertools
import json
import math
from bisect import bisect_left
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from llm_provider import apply_script_split_policy
from generate_script import call_llm_for_entries, ensure_run_request_params
from bracket_roles import SYSTEM_SPEAKER, is_bracket_system_row
from speaker_identity import (get_normalized_speaker_label, is_group_speaker_label,
                              stabilize_speaker_identities)
from silent_word_characters import remove_silent_word_characters
from default_prompts import load_attribute_prompts, load_instruct_prompts
from pass_quality import (
    strip_roster_alias_echo,
    validate_attribution,
    get_attribution_tag_evidence,
    get_attribution_shift_feedback_report,
    get_aligned_preceding_entries,
    validate_instruct,
    index_head_check,
    coerce_index,
)
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    append_step2_pack,
    get_language_pack,
    validate_prompt_language_mode,
)
from lmstudio_settings import TokenBudgetError
from roxy_quote_vocabulary import NAME_TITLE_PREFIXES, _AUTO_GROUNDED_LEAD, _AUTO_LEAD_WINDOW
from utils import is_generic_speaker, is_nonverbal_text

from sylphiette_three_pass_settings import (
    ATTRIBUTE_TOKENS_PER_ENTRY,
    CHARACTER_DEFAULT_INSTRUCT,
    INSTRUCT_TOKENS_PER_ENTRY,
    NARRATOR_DEFAULT_INSTRUCT,
    bound_index_request_params,
    validate_instruct_context_chars,
)
from sylphiette_cast_context import (
    build_instruct_surround,
    get_missing_entry_contexts,
    iter_unique_entry_batches,
)
from sylphiette_segment_step import does_request_fit_context


def default_instruct(entry):
    speaker = (entry.get("speaker") or "").strip().upper()
    return NARRATOR_DEFAULT_INSTRUCT if speaker == "NARRATOR" else CHARACTER_DEFAULT_INSTRUCT


# Silence after the previous line when a line's gap asks for it (#1258). Starting
# values to tune by ear in the listening test, not measurements; "normal" keeps
# tts.get_pause_duration_ms's speaker rule (500 ms, 250 ms same speaker).
GAP_PAUSE_MS = {"cut_off": 60, "beat": 900, "trailing": 700}


def compose_directed_instruct(action, delivery, delivery_direction):
    """The instruct the TTS receives from a directed row: "Reassuring: soft, warm."
    In action_only the delivery note is dropped, testing the verb alone."""
    action = action.strip().rstrip(".")
    label = action[:1].upper() + action[1:]
    if delivery_direction == "action_only":
        return f"{label}."
    return f"{label}: {delivery.strip().rstrip('.')}."


def get_directed_entry(prior, item, delivery_direction):
    """Merge one validated Pass 3 row onto its frozen entry (speaker and text
    stay the prior's). Directed modes keep the raw fields under `direction`
    for review; the TTS reads only `instruct`."""
    entry = {key: value for key, value in prior.items() if key != "instruct_unchecked"}
    if delivery_direction == "off":
        return {**entry, "instruct": item.get("instruct")}
    if delivery_direction == "gaps":
        return {**entry, "instruct": item["instruct"], "direction": {"gap": item["gap"]}}
    return {**entry,
            "instruct": compose_directed_instruct(item["action"], item.get("delivery") or "",
                                                  delivery_direction),
            "direction": {"answers": coerce_index(item.get("answers")),
                          "action": item["action"],
                          "delivery": item.get("delivery"), "gap": item["gap"]}}


def apply_gap_pauses(entries):
    """Return copies with gap suggestions filling only missing pause_after fields.
    Existing choices, including zero and None (the speaker-based default), remain
    authoritative. A materialized suggestion also stays unchanged on later runs.
    """
    result = [dict(entry) if isinstance(entry, dict) else entry for entry in entries]
    for previous, current in itertools.pairwise(result):
        if not isinstance(previous, dict) or not isinstance(current, dict):
            continue
        pause = GAP_PAUSE_MS.get((current.get("direction") or {}).get("gap"))
        if pause is not None:
            if "pause_after" not in previous:
                previous["pause_after"] = pause
            elif previous["pause_after"] is not None:
                # Keep the existing malformed-value refusal without replacing
                # a valid explicit value with the model's suggestion.
                int(previous["pause_after"])
    return result


def get_gap_counts(entries):
    """Count of each gap label, plus entries with none (fallback or nonverbal)."""
    counts = {}
    for entry in entries:
        if isinstance(entry, dict):
            gap = (entry.get("direction") or {}).get("gap") or "none"
            counts[gap] = counts.get(gap, 0) + 1
    return counts


def get_deterministic_named_entry(entry, cast=None):
    """Resolve entries whose speaker is explicit without invoking the LLM."""
    if is_bracket_system_row(entry):
        # The book's choice names the speaker (#2838); a cast alias cannot rename it.
        return {"speaker": SYSTEM_SPEAKER, "text": entry["text"], "bracket_role": "system"}
    if entry.get("type") == "NARRATOR":
        return {"speaker": "NARRATOR", "text": entry["text"]}
    if is_nonverbal_text(entry.get("text")):
        return {"speaker": "NARRATOR", "text": entry["text"]}
    if entry.get("source_label"):
        # `Tomas—` and `Tomas:` are one speaker (#4695).
        label = str(entry["source_label"]).strip().rstrip(":：—–―-")
        return {"speaker": get_cast_speaker(label.upper() if label.strip("?") else "UNKNOWN", cast),
                "text": entry["text"]}
    return None


def get_attribute_pending_entries(indexed_batch, named, deterministic, diagnostic_failures):
    """Return the exact still-pending attribution targets and narrator context."""
    return [(index, entry) for index, entry in indexed_batch
            if (named[index] is None or index in deterministic)
            and not any(failure["pass"] == "attribute" and failure.get("entry") == index
                        for failure in diagnostic_failures)]


class PassExhausted(Exception):
    """A pass-2/3 batch could not produce valid output within its retry budget.
    In testing mode (on_exhaustion='fail') this aborts the book so the real
    failure rate is visible. `last_entries` is the final attempt's parsed
    response (or None): it failed validation, so it must never be used as a
    result, but an evaluator may score it row by row rather than lose the
    whole window."""

    votes_observed: int

    def __init__(self, *args, last_entries=None):
        super().__init__(*args)
        self.last_entries = last_entries


SURROUND_BEFORE_HEADER = ("TEXT BEFORE THIS WINDOW (evidence only; do not attribute "
                          "or return it):")
SURROUND_AFTER_HEADER = ("TEXT AFTER THIS WINDOW (evidence only; do not attribute "
                         "or return it):")


def append_cast_alias_evidence(user_prompt, params, alias_groups=None):
    """Explicit canonical associations even when a custom preset omits {roster}."""
    groups = alias_groups if alias_groups is not None else getattr(params, "cast_alias_groups", None)
    if not getattr(params, "cast_aliases", False) or not groups:
        return user_prompt
    rows = [{"name": group[0], "aliases": group[1:]} for group in groups if group]
    return (user_prompt + "\n\nVALIDATED CAST ALIASES (identity evidence only; "
            "keep narration, UNKNOWN and groups separate):\n" + json.dumps(rows, ensure_ascii=False))


def build_attribute_request(frozen_batch, params, roster,
                            neighbor_contexts=None, surround=None):
    """Build the canonical pass-2 system and user prompts. `surround`
    ({"before", "after"} text from build_window_surround) wraps the unchanged
    body in evidence blocks; None or empty strings leave the prompt exactly as
    it was."""
    sys_prompt, usr_template = load_attribute_prompts()
    has_custom_system = bool(params.attribute_system_prompt or params.system_prompt)
    if params.attribute_system_prompt:
        sys_prompt = params.attribute_system_prompt
    elif params.system_prompt:
        sys_prompt = params.system_prompt
    if params.attribute_user_prompt_template:
        usr_template = params.attribute_user_prompt_template
    elif params.user_prompt_template:
        usr_template = params.user_prompt_template
    if not has_custom_system:
        lang_mode = validate_prompt_language_mode(getattr(params, PROMPT_LANGUAGE_KEY, "off"))
        if lang_mode not in ("off", "auto"):
            sys_prompt = append_step2_pack(sys_prompt, get_language_pack(lang_mode))
    neighbor_contexts = neighbor_contexts or [{} for _ in frozen_batch]
    batch_json = json.dumps([
        {"n": i, "type": e["type"], "text": e["text"], **neighbor_contexts[i]}
        for i, e in enumerate(frozen_batch)], ensure_ascii=False)
    user_prompt = usr_template.format(
        roster=", ".join(roster) or "(none yet)", batch=batch_json)
    return sys_prompt, wrap_window_surround(append_cast_alias_evidence(user_prompt, params), surround)


def wrap_window_surround(user_prompt, surround, instruct=False):
    """Wrap formatted user templates in read-only evidence for either pass."""
    before_header, after_header = SURROUND_BEFORE_HEADER, SURROUND_AFTER_HEADER
    if instruct:
        before_header = "TEXT BEFORE THIS WINDOW (context only; do not write instructions for or return it):"
        after_header = "TEXT AFTER THIS WINDOW (context only; do not write instructions for or return it):"
    before = (surround or {}).get("before") or ""
    after = (surround or {}).get("after") or ""
    if instruct and (surround or {}).get("additional"):
        note = " Adjacent boundary entries are already supplied in JSON and omitted here."
        before_header += note
        after_header += note
    if instruct and (surround or {}).get("before_clipped"):
        before_header += " The beginning is clipped at the character limit."
    if instruct and (surround or {}).get("after_clipped"):
        after_header += " The end is clipped at the character limit."
    if before:
        user_prompt = f"{before_header}\n{before}\n\n{user_prompt}"
    if after:
        user_prompt = f"{user_prompt}\n\n{after_header}\n{after}"
    return user_prompt


# What the attribution pass asks the server to constrain replies to, when
# the profile's structured_output is "auto" (issue #522 s9.1). Validation of
# the CONTENT (index head check, text freeze, roster membership) is unchanged:
# the window schema also fixes the already-frozen narration labels.
ATTRIBUTION_RESPONSE_SCHEMA = {
    "name": "speaker_attribution",
    "schema": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "speaker": {"type": "string"}},
            "required": ["n", "speaker"],
            "additionalProperties": False,
        },
    },
}

ATTRIBUTION_SCHEMA_POLICY = "portable_default_frozen_narration_v3"


def get_attribution_response_schema(speaker_traits=False, indexes=None):
    """The pass-2 response schema; with per-line traits on, the three optional
    fields are allowed (speaker_traits.get_traits_response_schema). With
    `indexes`, the schema also fixes the row count and the allowed `n` values
    for that window (get_exact_index_schema)."""
    schema = ATTRIBUTION_RESPONSE_SCHEMA
    if speaker_traits:
        from speaker_traits import get_traits_response_schema
        schema = get_traits_response_schema(schema)
    return schema if indexes is None else get_exact_index_schema(schema, indexes)


SPEAKER_MAX_CHARS = 80


def get_exact_index_schema(schema, indexes, *, frozen_entries=None):
    """Keep the portable schema and offer a positional schema to capable servers.

    Draft-7 tuple items bind every position to one physical source index. The
    portable schema remains separate so rejecting tuple validation cannot turn
    off otherwise working structured output. Native validation remains final.
    """
    indexes = list(indexes)
    portable = get_portable_index_schema(
        {key: value for key, value in schema.items() if key != "ordered_schema"},
        indexes, frozen_entries=frozen_entries)
    if indexes:
        portable["ordered_schema"] = {
            **portable["schema"],
            "items": [get_portable_index_schema(portable, [index])["schema"]["items"]
                      for index in indexes],
            "additionalItems": False,
        }
    return portable


def get_portable_index_schema(schema, indexes, *, frozen_entries=None):
    """Fix the row count and allowed indices without requiring tuple support.

    A grammar-constrained server (llama.cpp) then cannot return a wrong row
    count or an out-of-window index. Measured 2026-10-13 on full Alice with
    Qwen3-14B: 39 of 186 Pass 2 replies ran to the output cap, a 1-entry
    window answered with n=0..149 until truncated, ~46 s each (#1167). Uses
    items + enum + minItems/maxItems rather than prefixItems, which more
    strict-schema providers accept; a server that rejects it falls back for
    the run like any schema rejection. Labels are still the model's.

    With frozen entries, narration indexes can only produce NARRATOR. Each
    alternative is a complete object schema so grammar converters cannot
    discard constraints beside an anyOf. Existing alternatives (judge reasons)
    and sparse index selections retain their own fields.

    `speaker` is also capped at SPEAKER_MAX_CHARS: with only the row count
    fixed, a Pass 2 window on a local run (Qwen3-14B, 2026-10-13) answered
    with one name repeated inside a single speaker value until the cap, four
    times, each retry with a larger budget. The longest gold speaker label in any fixture is 52
    characters."""
    indexes = list(indexes)
    original_items = schema["schema"]["items"]
    if frozen_entries is not None or "anyOf" in original_items:
        alternatives = []
        for item in original_items.get("anyOf", [original_items]):
            allowed = item["properties"]["n"].get("enum", indexes)
            selected = [index for index in indexes if index in allowed]
            groups = [(selected, False)]
            if frozen_entries is not None:
                groups = [([index for index in selected
                            if frozen_entries[index]["type"] == "SPOKEN"], False),
                          ([index for index in selected
                            if frozen_entries[index]["type"] != "SPOKEN"], True)]
            for group, narration in groups:
                if not group:
                    continue
                narrowed = get_portable_index_schema(
                    {**schema, "schema": {**schema["schema"], "items": item}}, group)
                narrowed_item = narrowed["schema"]["items"]
                if narration:
                    narrowed_item["properties"]["speaker"] = {
                        **narrowed_item["properties"]["speaker"], "const": "NARRATOR"}
                alternatives.append(narrowed_item)
        if indexes and not alternatives:
            raise ValueError("No attribution schema alternative covers the requested indexes")
        items = (alternatives[0] if len(alternatives) == 1
                 else {"anyOf": alternatives} if alternatives else original_items)
        return {**schema, "schema": {**schema["schema"], "items": items,
                                     "minItems": len(indexes), "maxItems": len(indexes)}}
    items = dict(schema["schema"]["items"])
    properties = {**items["properties"], "n": {"type": "integer", "enum": indexes}}
    if "speaker" in properties:
        properties["speaker"] = {**properties["speaker"], "maxLength": SPEAKER_MAX_CHARS}
    items["properties"] = properties
    return {**schema, "schema": {**schema["schema"], "items": items,
                                 "minItems": len(indexes), "maxItems": len(indexes)}}


# Checks whose refusal of a single line is not evidence the answer is wrong.
# Audited 2026-09-28 against PDNC on the stage-0 books: of the clear cases,
# speaker_not_in_source refused the PDNC speaker every time (Silas Durgan, named
# once; Louisa Gradgrind) and spoken_not_named was wrong 9 of 32, each a quoted
# phrase pass 1 took for speech ("the Hands," / "Scarlet Coat") where the model
# correctly answered that nobody speaks. narrator_renamed was right 29 of 29 and
# is deliberately NOT here.
KEEPABLE_ATTRIBUTION_FAILURES = frozenset({"speaker_not_in_source", "spoken_not_named",
                                        "speaker_contradicts_source_tag"})


PASS2_KEEP_SCOPES = ("line", "batch")


def is_keepable_exhaustion(frozen_batch, last_entries, last_report):
    """Whether a batch's last answer is aligned and failed ONLY keepable checks.

    The one predicate for both keep scopes: 'line' asks it of a single entry,
    'batch' of a whole batch, so the two cannot disagree about what is keepable.
    """
    findings = (last_report or {}).get("findings", [])
    codes = {finding.get("code") or "unknown" for finding in findings}
    if not last_entries or not codes or not codes <= KEEPABLE_ATTRIBUTION_FAILURES:
        return False
    if not all(isinstance(finding.get("entry_number"), int) for finding in findings):
        return False
    return index_head_check(frozen_batch, last_entries)[0]


def get_cast_speaker(speaker, cast=None):
    """Fold an accepted speaker label through the supplied cast."""
    if isinstance(speaker, str):
        # Only the lookup key is upper-cased (#2316). Without a cast hit the
        # caller keeps its own spelling, minus the invisible characters, so a
        # book without them is byte-identical to before this fix.
        key = remove_silent_word_characters(speaker.strip().upper())
        return ((cast or {}).get("alias_to_name") or {}).get(
            key, remove_silent_word_characters(speaker))
    return speaker


def _pair_answers(rows, answers, step, advice="The finished part of the book is saved. Start the run again to continue from there."):
    """-> (row, answer) pairs. A missing answer stops here, before a line can disappear (#3807)."""
    try:
        return list(zip(rows, answers, strict=True))
    except ValueError:
        raise RuntimeError(f"{step} returned {len(answers)} answers for {len(rows)} lines. {advice}") from None


def get_named_from_answer(frozen_batch, ordered, cast=None, speaker_traits=False):
    """The accepted answer as named entries - the one conversion for a passed
    batch and a kept one: frozen text, the model's speaker, a cast alias folded
    to its name ("GRIFFIN" -> THE STRANGER, one voice per character)."""
    out = []
    for f, item in _pair_answers(frozen_batch, ordered, "The speaker step"):
        speaker = strip_roster_alias_echo(item.get("speaker"))
        speaker = get_cast_speaker(speaker, cast)
        named = {**{k: v for k, v in f.items() if k != "type"}, "speaker": speaker}
        # Traits describe a character: a spoken line the model gave to the
        # narrator (kept unchecked) carries none, so NARRATOR gets no tag.
        if (speaker_traits and f.get("type") == "SPOKEN"
                and str(speaker or "").strip().upper() != "NARRATOR"):
            from speaker_traits import get_traits_from_answer
            named.update(get_traits_from_answer(item))
        out.append(named)
    return out


def keep_exhausted_answer(frozen_batch, last_entries, last_report, roster, cast=None,
                          speaker_traits=False):
    """What on_exhaustion='keep' returns for a batch that ran out of retries.

    A batch whose last answer failed ONLY keepable checks keeps that answer:
    every line takes the model's speaker, and only the lines a check named are
    flagged `attribution_unchecked` with their codes. Anything else (unparsed,
    misaligned, an unkeepable check) gets the fallback labels, all flagged.
    The roster gates skip flagged entries, so a kept name cannot spread to
    later batches. The caller decides whether a multi-entry batch may be kept
    (keep scope 'batch') or must be subdivided first (scope 'line').
    """
    codes = sorted({finding.get("code") or "unknown"
                    for finding in (last_report or {}).get("findings", [])}) or ["unparsed"]
    if is_keepable_exhaustion(frozen_batch, last_entries, last_report):
        ordered = index_head_check(frozen_batch, last_entries)[2]
        flagged = {}
        for finding in last_report["findings"]:
            flagged.setdefault(finding["entry_number"] - 1, set()).add(finding["code"])
        kept = get_named_from_answer(frozen_batch, ordered, cast, speaker_traits)
        for index, entry_codes in flagged.items():
            speaker = kept[index].get("speaker")
            kept[index] = {**kept[index],
                           "speaker": speaker.strip() if isinstance(speaker, str)
                           and get_normalized_speaker_label(speaker) else "UNKNOWN",
                           "attribution_unchecked": sorted(entry_codes)}
        print(f"  Attribution exhausted; kept the model's last answer for "
              f"{len(frozen_batch)} entr{'y' if len(frozen_batch) == 1 else 'ies'}, "
              f"{len(flagged)} unchecked ({', '.join(codes)})")
        return kept
    print(f"  Attribution exhausted; labelled {len(frozen_batch)} entr"
          f"{'y' if len(frozen_batch) == 1 else 'ies'} with the fallback ({', '.join(codes)})")
    seeded = [{**{k: v for k, v in e.items() if k != "type"},
               "speaker": "NARRATOR" if e["type"] == "NARRATOR" else "UNKNOWN"}
              for e in frozen_batch]
    return [{**entry, "attribution_unchecked": codes} for entry in
            stabilize_speaker_identities(seeded, established_speakers=roster)["entries"]]


def get_exhausted_runtime_batch_ranges(client, batch, attempts):
    """Return bounded halves when the fallback runtime cannot serve this batch."""
    if (len(batch) > 1 and getattr(client, "switched", False)
            and any(attempt.get("error_category") == "context_budget"
                    or attempt.get("finish_reason") == "length" for attempt in attempts)):
        middle = len(batch) // 2
        return [(0, middle), (middle, len(batch))]
    return []


def is_attribution_outage(attempts):
    """Only a leaf with no HTTP reply throughout its budget is offline."""
    return bool(attempts) and all(
        attempt.get("outcome") == "api_error" and attempt.get("transport_failure")
        for attempt in attempts)


@apply_script_split_policy()
def attribute_batch(client, model_name, frozen_batch, params, roster,
                    max_retries=3, on_exhaustion="fail", neighbor_contexts=None,
                    attempt_observer=None, source_text=None,
                    exhaustion_sink=None, entries_provider=None, surround=None,
                    cast=None, keep_scope="line", speaker_traits=False, roster_traits=None,
                    *, repair_exact_shift=False, targeted_shift_feedback=False,
                    preceding_entries=None, _batch_offset=0, _tag_evidence=None):
    """Assign speakers to one batch of frozen {type,text} entries. Enforces the
    text freeze; retries on invalid output. On exhaustion: 'fail' raises
    PassExhausted (testing default); 'fallback' keeps frozen text and labels
    unresolved SPOKEN spans UNKNOWN via stabilize_speaker_identities; 'keep'
    raises for a multi-entry batch (so the caller subdivides) and, at one
    entry, returns keep_exhausted_answer instead of aborting the book. With
    keep_scope='batch' a multi-entry batch whose last answer failed only
    keepable checks is kept whole instead of subdivided (#668: one rejected
    label otherwise costs a halving per level, ~25 requests for 25 lines).
    preceding_entries is the script row before each entry, so a quote divided
    between batches keeps the proof from its closing tag (#3225).
    targeted_shift_feedback is an evaluation-only retry-wording opt-in; it
    does not repair labels or change validation, prompts on first attempts,
    schemas or retry budgets."""
    params = ensure_run_request_params(client, params)
    if getattr(params, "cast_aliases", False) and cast:
        params = replace(params, cast_alias_groups=cast.get("alias_groups"))
    sys_prompt, user_prompt = build_attribute_request(
        frozen_batch, params, roster, neighbor_contexts, surround)
    from pass_quality import (get_attribution_tag_proofs, get_attribution_snapshot_digest,
                              get_attribution_tag_evidence_projection,
                              get_exact_attribution_shift_repair)
    if (repair_exact_shift and entries_provider is not None
            and not getattr(entries_provider, "supports_attribution_transform", False)):
        raise ValueError("This attribution provider does not support exact-shift transforms")
    known_names = set((cast or {}).get("known_names") or ())
    established_names = set(roster or ())
    aliases = (cast or {}).get("alias_to_name") or {}
    preceding_entries = get_aligned_preceding_entries(frozen_batch, preceding_entries)
    if repair_exact_shift:
        proofs, continuations = get_attribution_tag_proofs(
            frozen_batch, source_text, established_names | known_names, aliases, preceding_entries)
        tag_evidence = get_attribution_tag_evidence_projection(proofs, continuations)
        snapshot = get_attribution_snapshot_digest([
            frozen_batch, sorted(established_names), sorted(known_names), aliases])
    elif _tag_evidence is not None:
        tag_evidence = _tag_evidence
    else:
        tag_evidence = get_attribution_tag_evidence(
            frozen_batch, source_text, established_names | known_names, aliases, preceding_entries)
    validated = {}
    attempts = []

    def observe(attempt):
        attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    def get_quality(entries):
        report = validate_attribution(frozen_batch, entries, source_text,
                                      known_names=known_names,
                                      tag_evidence=tag_evidence,
                                      speaker_aliases=aliases,
                                      established_names=established_names)
        return (get_attribution_shift_feedback_report(frozen_batch, entries, report)
                if targeted_shift_feedback else report)

    def transform(entries):
        # Keep original parsed evidence even when a later provider gate rejects
        # the native-valid copied candidate. No candidate enters keep/fallback.
        from copy import deepcopy
        validated["last"] = deepcopy(entries)
        validated["last_report"] = get_quality(entries)
        if getattr(entries_provider, "fills_immutable_narration", False):
            # Sparse providers own narration expansion and its stricter gate;
            # never repair raw named narration before that refusal runs.
            return {"entries": entries, "raw_native_report": validated["last_report"]}
        prepared = get_exact_attribution_shift_repair(
            frozen_batch, entries, source_text, proofs, tag_evidence, snapshot,
            known_names=known_names, established_names=established_names,
            speaker_aliases=aliases, speaker_traits=speaker_traits)
        return {**prepared, "raw_native_report": validated["last_report"]}

    def validate(entries):
        report = get_quality(entries)
        if not repair_exact_shift or "last" not in validated:
            validated["last"] = entries
            validated["last_report"] = report
        if report["passed"] and not repair_exact_shift:
            validated["ordered"] = index_head_check(frozen_batch, entries)[2]
        return report

    def decide_retry(quality, repeat_evidence):
        if (len(frozen_batch) > 1 and attempts
                and attempts[-1].get("finish_reason") != "length"
                and any(finding.get("code") == "alignment_violated"
                        and finding.get("expected_entries") != finding.get("returned_entries")
                        for finding in quality.get("findings", []))):
            return "split"
        return "retry"

    call_params = replace(params, temperature=(params.attribute_temperature
                                               if params.attribute_temperature is not None
                                               else params.temperature),
                          response_schema=get_attribution_response_schema(
                              speaker_traits, range(len(frozen_batch))))
    call_params = bound_index_request_params(call_params, len(frozen_batch),
                                             ATTRIBUTE_TOKENS_PER_ENTRY)
    # entries_provider REPLACES ONLY THE LLM CALL. Everything that makes this
    # function safe - validate_attribution's text freeze, the index_head_check
    # binding, the exhaustion path - is shared by any provider, so an
    # alternative attribution strategy cannot quietly skip them. Default None
    # uses the canonical attribution prompt and the same role-bound schema.
    transform_kwargs = {"transform_entries": transform} if repair_exact_shift else {}
    request = getattr(entries_provider, "request_without_memory", None)

    def accept(rows):
        if entries_provider is not None and request is not None:
            entries_provider.commit_memory(
                frozen_batch, rows, client=client, model_name=model_name,
                params=call_params, neighbor_contexts=neighbor_contexts)
        return rows

    if entries_provider is None:
        call_params = replace(call_params, response_schema=get_exact_index_schema(
            call_params.response_schema, range(len(frozen_batch)), frozen_entries=frozen_batch))
        named = call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, call_params,
            log_name="llm_responses.log", label="ATTRIBUTE",
            max_retries=max_retries, validate_entries=validate,
            attempt_observer=observe, retry_decider=decide_retry, **transform_kwargs)
    else:
        # A provider also receives frozen_batch, because a strategy that
        # serialises WITHOUT a second model has to build {n, head, speaker}
        # itself. It still returns through the same validator below.
        named = (request or entries_provider)(
            client, model_name, sys_prompt, user_prompt, call_params,
            log_name="llm_responses.log", label="ATTRIBUTE",
            max_retries=max_retries, validate_entries=validate,
            attempt_observer=observe, retry_decider=decide_retry,
            frozen_batch=frozen_batch, **transform_kwargs,
            # what a provider that rebuilds the prompt its own way needs: the
            # roster and contexts the canonical prompt was built from, and the
            # surrounding text when the user asked for it
            roster=roster, neighbor_contexts=neighbor_contexts, surround=surround,
            # established [gender, age] per speaker, only with per-line traits on
            **({"roster_traits": roster_traits} if roster_traits else {}))
    if named:
        # The model returned only {n, head, speaker} (never full text, so it can't
        # corrupt it). Bind by the validated index order and keep the frozen text
        # byte-exact; take only the assigned speaker.
        if repair_exact_shift:
            ordered = index_head_check(frozen_batch, named)[2]
            if ordered is None or not get_quality(named)["passed"]:
                raise RuntimeError("returned attribution lost its accepted native binding")
            accepted_metadata = next((attempt["accepted_entry_transform"]
                                      for attempt in reversed(attempts)
                                      if attempt.get("outcome") == "accepted"
                                      and "accepted_entry_transform" in attempt), None)
            if (accepted_metadata is not None and accepted_metadata.get("answer_sha256")
                    != get_attribution_snapshot_digest(named)):
                raise RuntimeError("returned attribution differs from the accepted transform")
        else:
            ordered = validated.get("ordered")
        if ordered is None:
            raise RuntimeError("validated attribution response lost its index binding")
        return accept(get_named_from_answer(frozen_batch, ordered, cast, speaker_traits))
    ranges = get_exhausted_runtime_batch_ranges(client, frozen_batch, attempts)
    if ranges:
        combined = []
        # Children can read each other, but only the complete parent is durable.
        exhausted = exhaustion_sink if exhaustion_sink is not None else []
        start_count = len(exhausted)
        hold_memory = getattr(entries_provider, "hold_memory", None)
        with (hold_memory() if hold_memory is not None else nullcontext()):
            for start, end in ranges:
                combined.extend(attribute_batch(
                    client, model_name, frozen_batch[start:end], params, roster,
                    max_retries=max_retries, on_exhaustion=on_exhaustion,
                    neighbor_contexts=(neighbor_contexts[start:end] if neighbor_contexts else None),
                    attempt_observer=attempt_observer, source_text=source_text,
                    exhaustion_sink=exhausted, entries_provider=entries_provider,
                    surround=surround, cast=cast, keep_scope=keep_scope,
                    speaker_traits=speaker_traits, roster_traits=roster_traits,
                    repair_exact_shift=repair_exact_shift,
                    targeted_shift_feedback=targeted_shift_feedback,
                    preceding_entries=preceding_entries[start:end],
                    _batch_offset=_batch_offset + start))
        return accept(combined) if len(exhausted) == start_count else combined
    if not repair_exact_shift:
        reject = getattr(entries_provider, "record_rejected_window", None)
        if reject is not None:
            reject(frozen_batch, client=client, model_name=model_name,
                   params=call_params, neighbor_contexts=neighbor_contexts)
    if exhaustion_sink is not None:
        # Positions refer to the caller's batch, even through nested splits.
        # A later sibling can succeed and replace the global latest attempt.
        outage = attempts[-1] if is_attribution_outage(attempts) else None
        exhaustion_sink.extend((_batch_offset + i, outage) for i in range(len(frozen_batch)))
    if on_exhaustion == "keep" and (
            len(frozen_batch) == 1
            or (keep_scope == "batch" and is_keepable_exhaustion(
                frozen_batch, validated.get("last"), validated.get("last_report")))):
        return keep_exhausted_answer(frozen_batch, validated.get("last"),
                                     validated.get("last_report"), roster, cast, speaker_traits)
    if on_exhaustion in ("fail", "keep"):
        raise PassExhausted(f"attribution failed for a {len(frozen_batch)}-entry batch",
                            last_entries=validated.get("last"))
    seeded = [{**{k: v for k, v in e.items() if k != "type"},
               "speaker": "NARRATOR" if e["type"] == "NARRATOR" else "UNKNOWN"}
              for e in frozen_batch]
    return stabilize_speaker_identities(seeded, established_speakers=roster)["entries"]


def build_instruct_request(prior_batch, params, neighbor_contexts=None, surround=None):
    """Build the canonical pass-3 system and user prompts."""
    direction = getattr(params, "delivery_direction", "off")
    sys_prompt, usr_template = load_instruct_prompts(direction)
    # Explicit fields hold the selected format's preset. Legacy generic
    # fallbacks apply only to ordinary instructions, never experimental modes.
    if params.instruct_system_prompt:
        sys_prompt = params.instruct_system_prompt
    elif direction == "off" and params.system_prompt:
        sys_prompt = params.system_prompt
    if params.instruct_user_prompt_template:
        usr_template = params.instruct_user_prompt_template
    elif direction == "off" and params.user_prompt_template:
        usr_template = params.user_prompt_template
    neighbor_contexts = neighbor_contexts or [{} for _ in prior_batch]
    batch_json = json.dumps([
        {"n": i, "speaker": e["speaker"], "text": e["text"], **neighbor_contexts[i]}
        for i, e in enumerate(prior_batch)], ensure_ascii=False)
    return sys_prompt, wrap_window_surround(usr_template.format(batch=batch_json), surround, instruct=True)


def instruct_batch(client, model_name, prior_batch, params, max_retries=3,
                   neighbor_contexts=None, exhaustion_sink=None,
                   attempt_observer=None, source_entries=None, source_indices=None,
                   instruct_context_chars=0):
    """Add instruct to one batch of {speaker,text} entries. Enforces the freeze
    on text+speaker. On exhaustion, attaches a default instruct per entry so
    pass 3 never fails the book."""
    params = ensure_run_request_params(client, params)
    validate_instruct_context_chars(instruct_context_chars, params)
    if instruct_context_chars:
        if source_entries is None or source_indices is None:
            raise ValueError("Instruction surround requires source entries and indices")
        if (len(source_indices) != len(prior_batch)
                or any(isinstance(index, bool) or not isinstance(index, int)
                       or not 0 <= index < len(source_entries) for index in source_indices)
                or len(set(source_indices)) != len(source_indices)
                or any(not isinstance(source_entries[index], dict)
                       or any(entry.get(key) != source_entries[index].get(key)
                              for key in ("speaker", "text"))
                       for index, entry in zip(source_indices, prior_batch))):
            raise ValueError("Instruction entries must match their physical source indices")
        contexts = get_missing_entry_contexts(source_entries, source_indices)
        if neighbor_contexts is not None:
            if len(neighbor_contexts) != len(contexts):
                raise ValueError("Instruction neighbour contexts must match the target entries")
            for provided, physical in zip(neighbor_contexts, contexts):
                if (not isinstance(provided, dict)
                        or any(key in provided and provided[key] != physical.get(key)
                               for key in ("previous_context", "next_context"))):
                    raise ValueError("Instruction neighbours must match the physical source")
            contexts = [{**provided, **physical}
                        for provided, physical in zip(neighbor_contexts, contexts)]
        neighbor_contexts = contexts
    surround = build_instruct_surround(source_entries, source_indices, instruct_context_chars)
    sys_prompt, user_prompt = build_instruct_request(
        prior_batch, params, neighbor_contexts, surround)
    validated = {}

    direction = getattr(params, "delivery_direction", "off")

    def validate(entries):
        report = validate_instruct(prior_batch, entries, direction)
        if report["passed"]:
            validated["ordered"] = index_head_check(prior_batch, entries)[2]
        return report

    call_params = replace(params, temperature=(params.instruct_temperature
                                               if params.instruct_temperature is not None
                                               else params.temperature))
    call_params = bound_index_request_params(call_params, len(prior_batch),
                                             INSTRUCT_TOKENS_PER_ENTRY)
    attempts = []

    def observe(attempt):
        attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    annotated = call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, call_params,
        log_name="llm_responses.log", label="INSTRUCT", max_retries=max_retries,
        validate_entries=validate, attempt_observer=observe)
    if annotated:
        # The model returned only {n, head, instruct} (or its direction fields).
        # Keep speaker+text byte-exact from prior (bound by validated index
        # order); take only the direction.
        ordered = validated.get("ordered")
        if ordered is None:
            raise RuntimeError("validated instruct response lost its index binding")
        return [get_directed_entry(p, item, direction) for p, item in zip(prior_batch, ordered)]
    ranges = get_exhausted_runtime_batch_ranges(client, prior_batch, attempts)
    if ranges:
        combined = []
        for start, end in ranges:
            indices = source_indices[start:end] if source_indices is not None else None
            combined.extend(instruct_batch(
                client, model_name, prior_batch[start:end], params,
                max_retries=max_retries,
                neighbor_contexts=(get_missing_entry_contexts(
                    source_entries, indices) if instruct_context_chars and indices is not None else
                    get_missing_entry_contexts(
                        prior_batch, list(range(start, end)), neighbor_contexts=neighbor_contexts)),
                exhaustion_sink=exhaustion_sink, attempt_observer=attempt_observer,
                source_entries=source_entries,
                source_indices=indices,
                instruct_context_chars=instruct_context_chars))
        return combined
    if exhaustion_sink is not None:
        exhaustion_sink.append(True)
    return [{**e, "instruct": default_instruct(e), "instruct_unchecked": True}
            for e in prior_batch]


def get_delivery_review_info(entries):
    """Return 1-based locations of actual pass-3 fallback instructions."""
    indices = [index + 1 for index, entry in enumerate(entries)
               if isinstance(entry, dict) and entry.get("instruct_unchecked") is True]
    return {"count": len(indices), "entries": indices}


def retry_delivery_instructions(client, model_name, entries, params,
                                cancel_check=None, attempt_observer=None, instruct_context_chars=0):
    """Retry only marked delivery entries, retaining frozen text and context.

    Returns new rows; publication and its book/snapshot guard belong to the
    caller. The original generation passes and checkpoint are not invoked.
    """
    validate_instruct_context_chars(instruct_context_chars, params)
    result = [dict(entry) for entry in entries]
    pending = [entry if entry.get("instruct_unchecked") is True else None
               for entry in result]
    for indexed_batch in iter_unique_entry_batches(pending):
        work = [indexed_batch]
        while work:
            if cancel_check:
                cancel_check()
            current = work.pop(0)
            batch = [entry for _, entry in current]
            contexts = get_missing_entry_contexts(
                entries, [index for index, _ in current])
            request_params = ensure_run_request_params(client, params)
            validate_instruct_context_chars(instruct_context_chars, request_params)
            indices = [index for index, _ in current]
            surround = build_instruct_surround(entries, indices, instruct_context_chars)
            if (len(current) > 1 and not does_instruct_batch_fit_context(
                    batch, request_params, contexts, surround)):
                midpoint = len(current) // 2
                work[0:0] = [current[:midpoint], current[midpoint:]]
                continue
            if instruct_context_chars and not does_instruct_batch_fit_context(
                    batch, request_params, contexts, surround):
                raise TokenBudgetError("One instruction entry plus context/output does not fit; use a capable endpoint.")
            attempts = []

            def observe(attempt, attempts=attempts):
                attempts.append(attempt)
                if attempt_observer:
                    attempt_observer(attempt)

            exhausted = []
            updated = instruct_batch(
                client, model_name, batch, request_params,
                neighbor_contexts=contexts, exhaustion_sink=exhausted,
                attempt_observer=observe,
                **({"source_entries": entries, "source_indices": indices,
                    "instruct_context_chars": instruct_context_chars} if instruct_context_chars else {}))
            if cancel_check:
                cancel_check()
            if (exhausted and attempts and all(
                    attempt.get("outcome") == "api_error" for attempt in attempts)):
                raise RuntimeError("instruct LLM unavailable; refusing fallback output")
            for (index, _), entry in _pair_answers(
                    current, updated, "The delivery step", "The script was not changed. Start the retry again."):
                result[index] = entry
    if getattr(params, "delivery_direction", "off") != "off":
        result = apply_gap_pauses(result)
    return result


def does_instruct_batch_fit_context(prior_batch, params, neighbor_contexts=None, surround=None):
    """Return whether an instruction request has room for a plausible response."""
    system_prompt, user_prompt = build_instruct_request(prior_batch, params, neighbor_contexts, surround)
    return does_request_fit_context(system_prompt, user_prompt, params,
                                    max(256, 48 * len(prior_batch)))


def check_deterministic_instruct_budget(regions, params, target_chars, context_chars):
    """Refuse only requests whose frozen text cannot fit even with empty names.

    This lower bound is for fresh deterministic segmentation, not unresolved
    Pass-1 placeholders. Real speaker names and metadata can only add cost.
    Runtime still checks every actual request and its serving profile.
    """
    entries = [{"speaker": "", "text": entry["text"]} for entry in regions]
    params = replace(params, reasoning_allowance=0)
    for indexed in iter_unique_entry_batches(entries, target_chars=target_chars):
        pending = [(index, entry) for index, entry in indexed
                   if not is_nonverbal_text(entry["text"])]
        work = [pending] if pending else []
        while work:
            current = work.pop(0)
            indices = [index for index, _ in current]
            if does_instruct_batch_fit_context(
                    [entry for _, entry in current], params,
                    get_missing_entry_contexts(entries, indices),
                    build_instruct_surround(entries, indices, context_chars)):
                continue
            if len(current) == 1:
                raise TokenBudgetError("Step 3 frozen text plus context/output cannot fit even before attribution; reduce extra context or use a capable endpoint.")
            midpoint = len(current) // 2
            work[0:0] = [current[:midpoint], current[midpoint:]]


def get_attribute_sizing_request(batch, params, roster, contexts, surround,
                                 variant="default", texts=None, cast=None, roster_traits=None):
    """Build the same selected prompt for planning and character-mode fitting."""
    if variant not in (None, "default") or texts:
        from attribution_prompt_variants import build_variant_request
        return build_variant_request(
            variant or "default", batch, params, roster,
            alias_groups=(cast or {}).get("alias_groups"), neighbor_contexts=contexts,
            surround=surround, texts=texts, roster_traits=roster_traits)
    if getattr(params, "cast_aliases", False) and cast:
        params = replace(params, cast_alias_groups=cast.get("alias_groups"))
    return build_attribute_request(batch, params, roster, contexts, surround)


def validate_attribution_vote_settings(votes, temperature):
    """Reject invalid sampling controls before planning or dispatching calls."""
    if isinstance(votes, bool) or not isinstance(votes, int) or votes < 1:
        raise ValueError("attribution votes must be a positive integer")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise ValueError("vote temperature must be a finite number between 0 and 2")


# Fixed, distinct seeds so a vote is reproducible: the same input yields the
# same samples and therefore the same majority on every run.
_VOTE_SEED_BASE = 1000


def vote_seeds(count):
    """Return `count` distinct, stable seeds for one voted attribution."""
    return [_VOTE_SEED_BASE + index for index in range(count)]


def majority_vote(votes):
    """Return (winner, confidence) for one entry's ballots.

    Confidence is the winning share, which is the signal greedy decoding cannot
    produce: measured on seriesa16, greedy agreed with a unanimous vote 81% of
    the time but with a split vote only 42%, so a split reliably marks a
    contested line. With no majority the first sample wins, keeping the result
    deterministic rather than dependent on tie ordering.
    """
    real = [v for v in votes if v is not None]
    if not real:
        return None, 0.0
    tally = Counter(real)
    best = max(tally.values())
    for vote in real:                      # first sample with the top count
        if tally[vote] == best:
            return vote, best / len(real)
    return real[0], best / len(real)


def _is_full_batch_outage(exhausted, batch_size):
    return (batch_size > 0 and len(exhausted) == batch_size
            and {
                item[0] for item in exhausted
                if isinstance(item, tuple) and len(item) == 2 and item[1] is not None
            } == set(range(batch_size)))


def _get_sieved_speakers(rows, source, names, aliases, proofs, continuations):
    """Settle complete quotations with an exact established subject (#2840).

    Validation also accepts fragments, title and surname matches, and new
    source-attested labels. None alone warrants choosing the voice here.
    """
    settled = {}
    for i, proof in proofs.items():
        speaker = proof["speaker"]
        subject = remove_silent_word_characters(source[slice(*proof["name_bounds"])]).upper()
        if (speaker not in names or aliases.get(subject, subject) != speaker
                or subject.split()[0].rstrip(".").casefold() in NAME_TITLE_PREFIXES
                or speaker in ("UNKNOWN", SYSTEM_SPEAKER)
                or is_generic_speaker(speaker) or is_group_speaker_label(speaker)):
            continue
        # A suffix can validate a split quote but cannot speak for its prefix.
        # Leave competing introductions and tags on another line to the model.
        opener = proof["opener_offset"]
        tag = source[proof["closing_offset"] + 1:proof["reporting_tag_bounds"][1]]
        if (source[opener + 1:proof["quote_bounds"][0]].strip()
                or len(tag.splitlines()) > 1
                or _AUTO_GROUNDED_LEAD.search(source[max(0, opener - _AUTO_LEAD_WINDOW):opener])):
            continue
        settled[i] = speaker

    # The resolver checks the intervening tag, paragraph, questions, competing
    # speakers and action beats. Require the same anchor to pass Tier 1 too.
    # Like the resolver, ignore silent characters. It caches this index (#2316).
    from pass_quality import _get_tag_source_index
    _, _, folded, offsets, _ = _get_tag_source_index(source)
    anchor = None
    for i, row in enumerate(rows):
        if row.get("type") != "SPOKEN":
            continue
        if i in continuations and anchor is not None and continuations[i] == settled[anchor]:
            end = bisect_left(offsets, proofs[anchor]["reporting_tag_bounds"][1])
            text = remove_silent_word_characters(row["text"].strip())
            start = folded.find(text, end)
            if start > end and not folded[end:start - 1].strip(" .,\t"):
                settled[i] = continuations[i]
        anchor = i if i in proofs and i in settled else None
    return settled


def _get_speaker_sieve(batch, roster, options):
    """Return the validated fixed rows and the evidence for the model pass."""
    from pass_quality import get_attribution_tag_proofs, get_attribution_tag_evidence_projection
    source = options.get("source_text")
    cast = options.get("cast") or {}
    known = cast.get("known_names") or set()
    names = set(roster or ()) | set(known)
    provider = options.get("entries_provider")
    # A book's System rows must remain in the attribution request as context.
    # Judge, summary and custom providers can require evidence beyond a name.
    if (not source or not names or options.get("speaker_traits")
            or any(is_bracket_system_row(row) for row in batch)
            or options.get("repair_exact_shift") or options.get("targeted_shift_feedback")
            or (options.get("surround") or {}).get("entries")
            or (provider is not None and not hasattr(provider, "remember_speakers"))):
        return {}, None
    aliases = cast.get("alias_to_name") or {}
    proofs, continuations = get_attribution_tag_proofs(
        batch, source, names, aliases, options.get("preceding_entries"))
    evidence = get_attribution_tag_evidence_projection(proofs, continuations)
    speakers = _get_sieved_speakers(batch, source, names, aliases, proofs, continuations)
    if not speakers:
        return {}, evidence
    # Use the native gate even for a window that makes no request. UNKNOWN
    # stands in only for the unresolved rows, which still go through Pass 2.
    answers = [{"n": i, "speaker": speakers.get(i, "UNKNOWN" if row["type"] == "SPOKEN" else "NARRATOR")}
               for i, row in enumerate(batch)]
    if not validate_attribution(batch, answers, source, known_names=known, tag_evidence=evidence,
                                speaker_aliases=aliases, established_names=roster)["passed"]:
        return {}, evidence
    named = get_named_from_answer(batch, answers, cast)
    if all(i in speakers or row["type"] == "NARRATOR" for i, row in enumerate(batch)):
        return dict(enumerate(named)), evidence
    return {i: named[i] for i in speakers}, evidence


def attribute_batch_voted(client, model_name, frozen_batch, params, roster,
                          votes=1, vote_temperature=0.3, **kwargs):
    """Attribute one batch, optionally by majority vote across seeded samples.

    Resolve unambiguous speakers once. Only the remaining entries need
    a greedy call (votes=1) or a ballot for each seed.

    Above 1, the batch is attributed once per fixed seed at vote_temperature
    and the majority wins per entry. Greedy commits to a single path with no
    way to correct itself: measured on seriesa16, in 30 of 49 disagreements it
    chose a speaker that not one of three samples picked, and in one scene it
    scattered four lines addressed to Rudi across two characters while every
    sample said ROXY.

    Returns (entries, confidences). Each confidence is the winning share, so a
    caller can flag contested lines - a signal greedy cannot produce.
    """
    validate_attribution_vote_settings(votes, vote_temperature)
    if kwargs.get("preceding_entries") is not None:
        # Every vote reads the rows again.
        kwargs["preceding_entries"] = get_aligned_preceding_entries(
            frozen_batch, kwargs["preceding_entries"])
    fixed, evidence = _get_speaker_sieve(frozen_batch, roster, kwargs)
    if not fixed:
        if evidence is not None:
            kwargs["_tag_evidence"] = evidence
        return _attribute_model_votes(client, model_name, frozen_batch, params, roster,
                                      votes, vote_temperature, **kwargs)

    pending = [i for i in range(len(frozen_batch)) if i not in fixed]
    exhausted = []
    confidence = [1.0] * len(frozen_batch)
    if pending:
        # Keep the actual script neighbors even when two filtered rows become
        # adjacent. Exhaustion positions belong to the caller's original batch.
        previous = get_aligned_preceding_entries(frozen_batch, kwargs.get("preceding_entries"))
        kwargs["preceding_entries"] = [previous[i] for i in pending]
        kwargs["neighbor_contexts"] = get_missing_entry_contexts(
            frozen_batch, pending, neighbor_contexts=kwargs.get("neighbor_contexts"))
        # Unresolved titles carry a separate index map. Let the native gate
        # rebuild both maps in that case rather than lose a title conflict.
        if not evidence.unresolved_titles:
            kwargs["_tag_evidence"] = {j: evidence[i] for j, i in enumerate(pending) if i in evidence}
        sink = kwargs.get("exhaustion_sink")
        kwargs["exhaustion_sink"] = exhausted
        try:
            result, shares = _attribute_model_votes(
                client, model_name, [frozen_batch[i] for i in pending], params, roster,
                votes, vote_temperature, _commit_memory=False, **kwargs)
        finally:
            if sink is not None:
                sink.extend((pending[i], attempt) for i, attempt in exhausted)
        for i, row, share in zip(pending, result, shares, strict=True):
            fixed[i] = row
            confidence[i] = share
    rows = [fixed[i] for i in range(len(frozen_batch))]
    provider = kwargs.get("entries_provider")
    if provider is not None and not exhausted:
        provider.remember_speakers(frozen_batch, rows)
    return rows, confidence


def _attribute_model_votes(client, model_name, frozen_batch, params, roster,
                           votes, vote_temperature, *, _commit_memory=True, **kwargs):
    provider = kwargs.get("entries_provider")
    hold_memory = getattr(provider, "hold_memory", None)
    commit_memory = getattr(provider, "commit_memory", None)
    if votes == 1:
        rolling = getattr(provider, "request_without_memory", None) is not None
        exhausted = kwargs.get("exhaustion_sink")
        if exhausted is None:
            exhausted = kwargs["exhaustion_sink"] = []
        start_count = len(exhausted)
        with (hold_memory() if hold_memory is not None and (rolling or not _commit_memory) else nullcontext()):
            result = attribute_batch(client, model_name, frozen_batch, params,
                                     roster, **kwargs)
        if rolling and _commit_memory and commit_memory is not None and len(exhausted) == start_count:
            commit_memory(frozen_batch, result, client=client, model_name=model_name,
                          params=params, neighbor_contexts=kwargs.get("neighbor_contexts"))
        return result, [1.0] * len(result or [])

    ballots = []
    fallback = None
    fallback_exhausted = []
    outage_positions = set(range(len(frozen_batch)))
    first_failure = None
    first_exhausted = None
    for vote_number, seed in enumerate(vote_seeds(votes), 1):
        sampled = replace(params, seed=seed, temperature=vote_temperature,
                          attribute_temperature=vote_temperature)
        sample_exhausted = []
        sample_kwargs = {**kwargs, "exhaustion_sink": sample_exhausted}
        try:
            with (hold_memory() if hold_memory is not None else nullcontext()):
                result = attribute_batch(client, model_name, frozen_batch, sampled,
                                         roster, **sample_kwargs)
        except PassExhausted as exc:
            if (_is_full_batch_outage(sample_exhausted, len(frozen_batch))
                    and not ballots and fallback is None):
                # Keep running until every vote confirms the outage or one
                # vote rules it out with a reply or non-outage failure.
                if first_failure is None:
                    first_failure = exc
                    first_exhausted = sample_exhausted
                continue
            # Later votes never ran, so the caller cannot treat this
            # history as proof that every vote was offline.
            exc.votes_observed = vote_number
            raise
        # A reply for a leaf in any vote rules out an outage for that leaf,
        # even when the first fallback supplies the rows we keep.
        outage_positions.intersection_update(
            item[0] for item in sample_exhausted if isinstance(item, tuple) and item[1] is not None)
        if first_failure is not None:
            # A later vote returned without raising, so not every vote disconnected.
            first_failure.votes_observed = vote_number
            raise first_failure
        if sample_exhausted:
            if fallback is None:
                fallback_exhausted = sample_exhausted
                if result and len(result) == len(frozen_batch):
                    fallback = result
            continue
        if result and len(result) == len(frozen_batch):
            ballots.append(result)
    if first_failure is not None:
        if kwargs.get("exhaustion_sink") is not None:
            kwargs["exhaustion_sink"].extend(first_exhausted)
        first_failure.votes_observed = votes
        raise first_failure
    if not ballots:
        if kwargs.get("exhaustion_sink") is not None:
            for item in fallback_exhausted:
                # Preserve a plain exhaustion flag when no row details were supplied.
                if isinstance(item, tuple) and item[0] not in outage_positions:
                    item = (item[0], None)
                kwargs["exhaustion_sink"].append(item)
        return (fallback, [0.0] * len(fallback)) if fallback else ([], [])
    if len(ballots) == 1:
        entries, confidences = ballots[0], [1.0] * len(ballots[0])
    else:
        entries, confidences = [], []
        for position in range(len(ballots[0])):
            speakers = [ballot[position].get("speaker") for ballot in ballots]
            winner, confidence = majority_vote(speakers)
            entry = dict(next(ballot[position] for ballot in ballots
                              if ballot[position].get("speaker") == winner))
            entry["speaker"] = winner
            entries.append(entry)
            confidences.append(confidence)
    if _commit_memory and commit_memory is not None:
        commit_memory(
            frozen_batch, entries, client=client, model_name=model_name,
            params=params, neighbor_contexts=kwargs.get("neighbor_contexts"))
    return entries, confidences
