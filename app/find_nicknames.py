"""Discover nickname / alias relationships between characters in an annotated script.

Unlike the speaker de-dupe pass in review_script.py (which only sees a few sample
lines per speaker label), this pass gathers richer *context* — narration and dialog
where two character names co-occur — so it can find non-obvious aliases such as a
pet name the cast uses for someone (e.g. "Betty" for "Beatrice").

It writes a flat alias map { "ALIAS": "CANONICAL", ... } to an aliases file. The
review pass then loads that file and applies the mappings deterministically, so you
can "re-run review with the nicknames in mind". The file is plain JSON and meant to
be human-editable before you re-run the review.
"""
if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

from json_depth import SCRIPT_MAX_JSON_DEPTH, load_bounded
import os
from core import llm_timeout_seconds, NICKNAME_EVIDENCE_MARKER
from alias_registry_apply import get_nickname_book_key, save_alias_reasons
from book_state_transaction import ensure_book_state
import sys
import json
import re
import time
import unicodedata
import argparse
from contextlib import ExitStack
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from config_settings import load_app_config, get_llm_retry_delay_settings
from llm_provider import get_effective_authorization, make_run_client
from generate_script import LLMGenParams, call_llm_for_object, ensure_run_request_params
from json_metadata import extract_bounded_json_object, safe_load_json
from utils import file_lock, atomic_json_write, warn_unparseable_llm_json, get_runtime_data_dir, get_app_config_path
from llm_bench import ensure_cached_or_benchmarked_concurrency
from review_startup import get_safe_file_name, get_safe_load_error, get_safe_model_name
from lmstudio_settings import ensure_ideal_settings, get_active_llm_config, TokenBudgetError
from silent_word_characters import (ZERO_WIDTH_JOINER, ZERO_WIDTH_NON_JOINER,
                                    remove_silent_word_characters)

# Reuse the group/narrator guards so we never propose collapsing two characters.
from speaker_identity import (get_case_folded,
                              get_normalized_speaker_label,
                              is_abugida_character,
                              is_speaker_merge_allowed,
                              get_validated_alias_graph,
                              get_safe_alias_proposals)

# Reuse the codebase's one near-miss-label similarity check (Rule 15) — here it
# only *reports* dropped near-misses; alias resolution itself stays exact-match.
from speaker_identity import _uncertain_candidates, resolve_speaker_label, get_validated_alias_map


NICKNAME_SYSTEM_PROMPT = (
    "You are an expert at character identity resolution in narrated fiction. "
    "You are given the distinct SPEAKER labels in an audiobook script, sample lines for "
    "each, and CONTEXT passages where multiple character names appear together. Your job "
    "is to find labels that are NICKNAMES, pet names, titles, or alternate names for the "
    "SAME single character, and map each such alias to the character's canonical name.\n\n"
    "Use the context as evidence — e.g. narration like 'Beatrice, or Betty as he called her', "
    "or one character addressing another by a familiar name. Prefer evidence in the text over "
    "guessing.\n\n"
    "Rules:\n"
    "- Only propose a mapping when the context (or unambiguous naming) supports it.\n"
    "- NEVER map a label that denotes MULTIPLE characters (e.g. 'LIO AND LEA', 'TWINS', "
    "'NELORA/TIBBO') — skip those entirely.\n"
    "- NEVER map NARRATOR.\n"
    "- The canonical should be the clearest proper name (usually the full/most common name).\n"
    "- If EXISTING ALIASES are given, stay consistent with them.\n\n"
    'Respond with ONLY JSON of the form {"aliases": {"Betty": "BEATRICE"}, '
    '"evidence": {"Betty": "narration: \'Beatrice, whom Tovin called Betty\'"}}. '
    "Map only aliases that need changing; omit canonicals and anything uncertain. No prose, no markdown."
)


def _prompt_char_budget(context_length, max_tokens, system_chars):
    """Match the shared call budget's three chars/token and 512-token reserve."""
    budget = (context_length - max_tokens - 512) * 3 - system_chars
    if budget < 1:
        raise TokenBudgetError("Nickname system prompt and reply exceed the context; "
                               "reduce max_tokens or increase model context.")
    return budget


def _get_entry_label(e):
    # Empty speakers use the legacy type, as in get_script_line_counts.
    speaker = e.get("speaker", "")
    return speaker or e.get("type", speaker)


def _is_damaged_entry(e):
    """Check both fields before using a line as evidence, even without a sample."""
    return (not isinstance(e, dict) or not isinstance(_get_entry_label(e), str)
            or not isinstance(e.get("text", ""), str))


def _entry_speaker(e):
    if not isinstance(e, dict):
        return ""
    speaker = _get_entry_label(e)
    return speaker.strip() if isinstance(speaker, str) else ""


def _entry_text(e):
    if not isinstance(e, dict):
        return ""
    text = e.get("text")
    return text.strip() if isinstance(text, str) else ""


def _fold_name_words(text):
    """Lower-case `text` for name matching, without the characters that change no word.

    Besides soft hyphens and word joiners, a ZWJ or ZWNJ after an abugida
    character goes: there it only picks a glyph form, so `क्‍ष` and `क्ष` are one
    name, as they are one identity key. Elsewhere it stays, so a Persian ZWNJ
    still separates words here exactly as before.

    The text is NFC-normalised, so decomposed accents match composed ones. A
    combining mark NFC leaves outside an abugida goes too: Arabic harakat,
    Hebrew niqqud and other optional marks, which the identity key also drops
    (#2705). Abugida marks stay; `_mask_abugida_marks` keeps them in the word.
    """
    text = unicodedata.normalize("NFC", get_case_folded(remove_silent_word_characters(text)))
    kept = []
    for char in text:
        if (unicodedata.category(char) in ("Mn", "Mc")
                and not is_abugida_character(char)):
            continue
        if (char in (ZERO_WIDTH_JOINER, ZERO_WIDTH_NON_JOINER)
                and kept and is_abugida_character(kept[-1])):
            continue
        kept.append(char)
    return "".join(kept)


def _mask_abugida_marks(text):
    """`text` with each abugida mark as `a`.

    `\\w` does not match combining marks, so a Devanagari, Bengali, Thai, ...
    name was cut at every vowel sign and virama and its fragments matched inside
    other words (#2666). Masking keeps those marks inside their word for the
    token and word-boundary tests; the result has the same length, so its spans
    index `text`. `_fold_name_words` has already dropped other scripts' marks.
    """
    masked = []
    for char in text:
        if unicodedata.category(char) in ("Mn", "Mc") and is_abugida_character(char):
            masked.append("a")
        else:
            masked.append(char)
    return "".join(masked)


def _name_tokens(name):
    """Lowercased word tokens of a name, ignoring parenthetical qualifiers and short stopwords."""
    base = re.sub(r"\(.*?\)", " ", name)  # drop "(INTERNAL)" etc.
    low = _fold_name_words(base)
    toks = [low[m.start():m.end()] for m in re.finditer(
        r"[^\W\d_]+(?:'[^\W\d_]*)*", _mask_abugida_marks(low))]
    return [t for t in toks if (len(t) >= 3 or not t.isascii())
            and t not in {"the", "and", "voice", "echo"}]


def collect_context(entries, max_per_speaker=6, max_cooccur=300):
    """Return (speakers, samples, cooccurrence_snippets).

    cooccurrence_snippets are entry texts mentioning >=2 distinct character name tokens —
    the strongest textual evidence for an alias relationship.
    """
    samples = {}
    for e in entries:
        sp, txt = _entry_speaker(e), _entry_text(e)
        if not get_normalized_speaker_label(sp) or not txt:
            continue
        lines = samples.setdefault(sp, [])
        if len(lines) < max_per_speaker:
            lines.append(txt[:200])

    speakers = sorted(samples.keys())

    # Map each non-narrator speaker to its leading name token for co-occurrence scanning
    token_to_speaker = {}
    for sp in speakers:
        if sp.upper() == "NARRATOR":
            continue
        for tok in _name_tokens(sp):
            token_to_speaker.setdefault(tok, sp)

    # Share prefixes across the cast, retaining every terminal for overlapping
    # tokens such as James and James'. Start only at Unicode word boundaries.
    token_tree = {}
    for token, speaker in token_to_speaker.items():
        node = token_tree
        for char in token:
            node = node.setdefault(char, {})
        node[None] = speaker
    word_starts = re.compile(r"\b(?=\w)")

    cooccur = []
    seen = set()
    for e in entries:
        if _is_damaged_entry(e):
            continue
        txt = _entry_text(e)
        if not txt or len(txt) > 600:
            continue
        low = _fold_name_words(txt)
        masked = _mask_abugida_marks(low)
        hits = set()
        for start in word_starts.finditer(masked):
            node = token_tree
            for offset in range(start.start(), len(low)):
                node = node.get(low[offset])
                if node is None:
                    break
                following = masked[offset + 1:offset + 2]
                if None in node and (not following or not (following.isalnum() or following == "_")):
                    hits.add(node[None])
            if len(hits) >= 2:
                break
        if len(hits) >= 2:
            key = txt[:120]
            if key not in seen:
                seen.add(key)
                cooccur.append(txt[:400])
                if len(cooccur) >= max_cooccur:
                    break

    return speakers, samples, cooccur


def _warn_near_miss_label(role, label, speakers):
    """Report (never act on) a model-proposed label that isn't an exact match
    but closely resembles a real speaker label, so a silently dropped alias is
    visible in the task log and human-fixable in the aliases file."""
    candidates = _uncertain_candidates(label, speakers)
    if candidates:
        best = candidates[0]
        print(f"  [near-miss] {role} '{label}' matches no label exactly; "
              f"closest is '{best['speaker']}' (similarity {best['similarity']}) - "
              f"not merged, exact matches only")


def _parse_alias_response(raw, speakers, existing_aliases=None):
    """Normalize one LLM response into (aliases, evidence) maps.

    Resolves model casing back to the real speaker label, drops self/NARRATOR/
    group mappings, and keeps only variants that actually appear as a label.
    """
    data = extract_bounded_json_object(raw)
    if data is None:
        warn_unparseable_llm_json("alias", raw, "treating as no aliases found")
        data = {}
    raw_aliases = data.get("aliases", data) if isinstance(data, dict) else {}
    if not isinstance(raw_aliases, dict):
        raise ValueError("nickname aliases must be an object")
    evidence = data.get("evidence", {}) if isinstance(data, dict) else {}
    if not isinstance(evidence, dict):
        warn_unparseable_llm_json("alias evidence", json.dumps(evidence),
                                 "dropping malformed evidence")
        evidence = {}

    aliases = {}
    proposals = []
    for variant, canonical in (raw_aliases or {}).items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            continue
        variant, canonical = variant.strip(), canonical.strip()
        if not get_normalized_speaker_label(variant) or not get_normalized_speaker_label(canonical):
            continue
        actual_variant = resolve_speaker_label(variant, speakers)
        if not actual_variant:  # only aliases that actually appear as a label
            _warn_near_miss_label("variant", variant, speakers)
            continue
        # Prefer an existing label spelling for the canonical when one matches
        resolved_canonical = resolve_speaker_label(canonical, speakers)
        canonical = resolved_canonical if resolved_canonical is not None else canonical
        if actual_variant == canonical:
            continue
        if not is_speaker_merge_allowed(actual_variant, canonical):
            print("  [skip] protected speaker mapping")
            continue
        proposals.append({actual_variant: canonical})
        aliases[actual_variant] = canonical
    safe = get_safe_alias_proposals(proposals, speakers, existing_aliases)
    for variant, canonical in aliases.items():
        if variant not in safe and resolve_speaker_label(canonical, speakers) is None:
            _warn_near_miss_label("canonical", canonical, speakers)
    retained_evidence = {}
    conflicting_evidence = set()
    for label, explanation in evidence.items():
        if not isinstance(label, str):
            continue
        variant = resolve_speaker_label(label.strip(), speakers)
        if variant in safe and variant not in conflicting_evidence:
            previous = retained_evidence.get(variant)
            if previous is not None and previous != explanation:
                retained_evidence.pop(variant, None)
                conflicting_evidence.add(variant)
                continue
            retained_evidence[variant] = explanation
    return safe, retained_evidence


def _chunk_evidence(cooccur, evidence_budget):
    """Pack co-occurrence passages into char-budgeted chunks (>=1 chunk always)."""
    if evidence_budget < 4 and cooccur:
        raise TokenBudgetError("Nickname context has no room for evidence; increase model context.")
    chunks, cur, cur_len = [], [], 0
    for passage in cooccur:
        # Preserve every character while splitting passages too large for one call.
        for start in range(0, len(passage), max(1, evidence_budget - 3)):
            line = "- " + passage[start:start + evidence_budget - 3]
            if cur and cur_len + len(line) + 1 > evidence_budget:
                chunks.append(cur)
                cur, cur_len = [], 0
            cur.append(line)
            cur_len += len(line) + 1
    if cur:
        chunks.append(cur)
    return chunks or [[]]


def find_nicknames(client, model_name, entries, existing_aliases=None,
                   max_tokens=2000, temperature=0.2, context_length=8192,
                   concurrency=1, params=None):
    """Discover nickname/alias relationships. Returns (aliases, evidence).

    The full speaker roster is sent with every request, but the co-occurrence
    evidence is split into chunks that each fit `context_length` (default 8192,
    the VRAM-safe LM Studio setting). This lets the model see ALL the evidence
    across several safe-sized calls instead of overflowing the context window
    (the old single-call approach failed large-cast books with an n_ctx error).

    Chunks are processed `concurrency` at a time ("waves") instead of strictly
    one at a time, so a server that can serve multiple requests at once (e.g.
    `--parallel N`) actually gets used. Aliases found in earlier WAVES are fed
    forward so later waves stay consistent; chunks within the same wave can't
    see each other's results yet (fixed up once that wave finishes), all
    results are merged at the end.
    """
    if not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("Nickname concurrency must be a positive integer")
    trusted_aliases = get_validated_alias_graph({} if existing_aliases is None else existing_aliases)
    existing_aliases = trusted_aliases
    damaged = sum(map(_is_damaged_entry, entries))
    if damaged:
        print(f"WARNING: {damaged} script line(s) have a damaged speaker name or text, so they were left out. "
              "A character who speaks only there is not in the result.")
    speakers, samples, cooccur = collect_context(entries)
    if len(speakers) < 2:
        return {}, {}

    # Keep only registry entries this call could actually use: _parse_alias_response
    # discards any variant that isn't one of this book's speaker labels, so a variant
    # from another book in the series is dead weight - and with a multi-book shared
    # registry (--append across a whole batch) that dead weight is what was blowing
    # the context budget below, since it's otherwise dumped into every chunk uncounted.
    speaker_set = {get_case_folded(sp.strip()) for sp in speakers}
    existing_aliases = {k: v for k, v in (existing_aliases or {}).items()
                        if get_case_folded(k.strip()) in speaker_set}
    budget = _prompt_char_budget(context_length, max_tokens, len(NICKNAME_SYSTEM_PROMPT))

    def get_prompt(roster, snapshot, ev_lines):
        parts = []
        if snapshot:
            parts.extend(["EXISTING ALIASES (stay consistent):",
                          json.dumps(snapshot, ensure_ascii=False), ""])
        parts.append(roster)
        if ev_lines:
            parts.append("\nCONTEXT PASSAGES (multiple names co-occur — alias evidence):")
            parts.extend(ev_lines)
        parts.append("\nReturn the JSON now.")
        return "\n".join(parts)

    roster_lines = ["SPEAKER LABELS + SAMPLE LINES:"] + [
        "- " + json.dumps(sp, ensure_ascii=False) for sp in speakers]
    roster_block = "\n".join(roster_lines)
    context_header_chars = len("\nCONTEXT PASSAGES (multiple names co-occur — alias evidence):\n")
    fixed_chars = len(get_prompt(roster_block, existing_aliases, []))
    if fixed_chars + context_header_chars + 4 > budget:
        raise TokenBudgetError("Nickname full roster and existing aliases exceed the context; "
                               "increase model context or reduce the reply allowance.")
    # Retain all labels; use only the space available for optional sample text.
    sample_room = max(0, min(budget // 2, budget - fixed_chars - context_header_chars - 4))
    per_speaker_chars = sample_room // len(speakers)
    if per_speaker_chars >= 3:
        for index, sp in enumerate(speakers, 1):
            roster_lines[index] += ": " + " | ".join(samples[sp])[:per_speaker_chars - 2]
        roster_block = "\n".join(roster_lines)
    evidence_budget = budget - len(get_prompt(roster_block, existing_aliases, [])) - context_header_chars
    chunks = _chunk_evidence(cooccur, evidence_budget)
    if len(chunks) > 1:
        print(f"  Splitting {len(cooccur)} evidence passages into {len(chunks)} "
              f"context-safe chunk(s) for {context_length}-token model.")
    call_params = replace(params or LLMGenParams(), max_tokens=max_tokens,
                          temperature=temperature, context_length=context_length,
                          hard_max_tokens=12000,
                          task_max_tokens=max_tokens, task_hard_max_tokens=12000,
                          request_output_ceiling=12000)

    def _process_chunk(item):
        ci, ev_lines, accumulated_snapshot, wave_roster, total_chunks = item
        def request(roster, lines, request_params, attempts):
            return call_llm_for_object(
                client, model_name, NICKNAME_SYSTEM_PROMPT,
                get_prompt(roster, accumulated_snapshot, lines), request_params,
                label=f"NICKNAMES {ci + 1}/{total_chunks}",
                attempt_observer=attempts.append)

        def adapt_to_runtime(request_params):
            # Keep every label and evidence character. Sample lines are optional
            # roster decoration; the co-occurrence evidence is not optional.
            minimal_roster = "\n".join(["SPEAKER LABELS + SAMPLE LINES:"] + [
                "- " + json.dumps(sp, ensure_ascii=False) for sp in speakers])
            active_budget = _prompt_char_budget(
                request_params.context_length, max_tokens, len(NICKNAME_SYSTEM_PROMPT))
            room = active_budget - len(get_prompt(minimal_roster, accumulated_snapshot, [])) - context_header_chars
            if room < 4:
                raise TokenBudgetError("Nickname full roster and aliases exceed the serving context")
            parts = _chunk_evidence([line[2:] for line in ev_lines], room)
            proposals, evidence = [], {}
            for lines in parts:
                parsed = request(minimal_roster, lines, request_params, [])
                if not isinstance(parsed, dict):
                    raise RuntimeError("Nickname adapted request failed; alias file was not updated")
                aliases, observations = _parse_alias_response(
                    json.dumps(parsed, ensure_ascii=False), speakers, trusted_aliases)
                proposals.append(aliases)
                evidence.update(observations)
            return get_safe_alias_proposals(proposals, speakers, trusted_aliases), evidence

        request_params = ensure_run_request_params(client, call_params)
        user_prompt = get_prompt(wave_roster, accumulated_snapshot, ev_lines)
        active_budget = _prompt_char_budget(
            request_params.context_length, max_tokens, len(NICKNAME_SYSTEM_PROMPT))
        if len(user_prompt) > active_budget:
            if request_params.context_length != call_params.context_length:
                return adapt_to_runtime(request_params)
            raise TokenBudgetError("Nickname prompt exceeds the context; increase model context.")
        if total_chunks > 1:
            print(f"  Evidence chunk {ci + 1}/{total_chunks}...")
        t0 = time.time()
        attempts = []
        result = request(wave_roster, ev_lines, request_params, attempts)
        print(f"  Evidence chunk {ci + 1}/{total_chunks} took {time.time() - t0:.1f}s")
        if not isinstance(result, dict):
            active_params = ensure_run_request_params(client, call_params)
            if (active_params.context_length != call_params.context_length
                    and any(attempt.get("error_category") == "context_budget" for attempt in attempts)):
                return adapt_to_runtime(active_params)
            raise RuntimeError(f"Nickname discovery failed on chunk {ci + 1}/{total_chunks}; "
                               "alias file was not updated")
        return _parse_alias_response(json.dumps(result, ensure_ascii=False), speakers, trusted_aliases)

    all_aliases, all_evidence = {}, {}
    pending_chunks = list(chunks)
    chunk_index = 0
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while pending_chunks:
            # Join each wave before snapshotting accumulated aliases for the next.
            snapshot = {**existing_aliases, **all_aliases}
            wave_roster = roster_block
            remaining_budget = budget - len(get_prompt(wave_roster, snapshot, [])) - context_header_chars
            if remaining_budget < 4:
                wave_roster = "\n".join(["SPEAKER LABELS + SAMPLE LINES:"] + [
                    "- " + json.dumps(sp, ensure_ascii=False) for sp in speakers])
                remaining_budget = budget - len(get_prompt(wave_roster, snapshot, [])) - context_header_chars
            if any(sum(len(line) + 1 for line in chunk) > remaining_budget for chunk in pending_chunks):
                passages = [line[2:] for chunk in pending_chunks for line in chunk]
                pending_chunks = _chunk_evidence(passages, remaining_budget)
            if len(get_prompt(wave_roster, snapshot, [])) > budget:
                raise TokenBudgetError("Nickname accumulated aliases exceed the context; increase model context.")
            total_chunks = chunk_index + len(pending_chunks)
            wave = pending_chunks[:concurrency]
            pending_chunks = pending_chunks[concurrency:]
            wave_items = [(chunk_index + ci, ev_lines, snapshot, wave_roster, total_chunks)
                          for ci, ev_lines in enumerate(wave)]
            results = list(executor.map(_process_chunk, wave_items))
            chunk_index += len(wave)
            all_aliases = get_safe_alias_proposals(
                [all_aliases] + [aliases for aliases, _ in results], speakers, trusted_aliases)
            for _, evidence in results:
                all_evidence.update(evidence)

    return all_aliases, all_evidence


def get_existing_aliases(path):
    if not os.path.exists(path):
        return {}
    current = safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, default=None)
    if not isinstance(current, dict):
        raise ValueError("Alias registry must contain a valid JSON object")
    return current


def save_discovered_aliases(path, aliases, roster=(), *, book_key=None, evidence=None):
    """Merge discovery into the latest registry without replacing human edits."""
    with file_lock(path):
        current = get_existing_aliases(path)
        safe = get_safe_alias_proposals([aliases], roster, current)
        merged = dict(current)
        merged.update(safe)
        if safe or not os.path.exists(path):
            atomic_json_write(merged, path, allow_nonatomic_fallback=False)
            if book_key:
                reasons = {variant: reason for variant, reason in (evidence or {}).items()
                           if variant in safe and aliases.get(variant) == safe[variant]}
                save_alias_reasons(path, merged, book_key=book_key, discoveries=reasons)
    return merged


def main():
    parser = argparse.ArgumentParser(description="Discover character nickname/alias mappings")
    parser.add_argument("--input", help="Script JSON to scan (default: ../annotated_script.json)")
    parser.add_argument("--aliases-file", help="Where to write the alias map (default: ../character_aliases.json)")
    parser.add_argument("--append", action="store_true", help="Compatibility flag; existing aliases are always preserved")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(base)
    data_dir = get_runtime_data_dir(root)
    script_path = args.input or os.path.join(data_dir, "annotated_script.json")
    aliases_path = args.aliases_file or os.path.join(data_dir, "character_aliases.json")

    if not os.path.exists(script_path):
        print(f"Error: script not found: {get_safe_file_name(script_path)}")
        sys.exit(1)

    with open(script_path, "r", encoding="utf-8") as f:
        entries = load_bounded(f, max_depth=SCRIPT_MAX_JSON_DEPTH)
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        print("Error: script must contain a JSON list of entry objects")
        sys.exit(1)
    print(f"Scanning {len(entries)} entries for character nicknames...")
    existing = {}
    if args.append and os.path.exists(aliases_path):
        try:
            with open(aliases_path, "r", encoding="utf-8") as f:
                existing = get_validated_alias_map(load_bounded(f, max_depth=SCRIPT_MAX_JSON_DEPTH))
        except (OSError, ValueError) as error:
            print(f"Error: invalid alias registry: {get_safe_load_error(error)}")
            sys.exit(1)
    try:
        get_existing_aliases(aliases_path)
    except (OSError, ValueError) as error:
        print(f"Error: invalid alias registry: {get_safe_load_error(error)}")
        sys.exit(1)

    config_path = get_app_config_path(data_dir, root, base)
    config = load_app_config(config_path)
    llm = get_active_llm_config(config)
    base_url = llm.get("base_url", "")
    model_name = llm.get("model_name", "local-model")
    llm_mode = config.get("llm_mode", "local")
    print(f"Using model: {get_safe_model_name(model_name)}")

    # Self-heal LM Studio's load settings every run before deciding what
    # context_length is safe to chunk evidence against - covers the case
    # where LM Studio (local or the remote Thunder instance) was restarted
    # since the last run. config["llm"] never actually stores a
    # context_length, so this replaces a previous hardcoded 8192 guess that
    # was disconnected from whatever was really loaded.
    _, status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=llm.get("api_key"),
        authorization=get_effective_authorization(llm), llm_config=llm)
    print(heal_msg)
    client = make_run_client(config, llm, llm_timeout_seconds())

    if status.get("loaded") and status.get("context_length"):
        context_length = status["context_length"]
    else:
        context_length = 4096  # conservative: LM Studio's own real-world default, not an optimistic guess
        if not status.get("loaded"):
            print(f"WARNING: model not loaded; falling back to a conservative "
                  f"context length of {context_length} for evidence chunk sizing.")
        else:
            print(f"WARNING: loaded model reported no context_length; falling back to a "
                  f"conservative {context_length} for evidence chunk sizing.")

    concurrency = ensure_cached_or_benchmarked_concurrency(
        config_path, llm_mode, base_url, model_name, client,
        ssh_alias=config.get("llm_remote_ssh"), status=status, llm_config=llm)
    if concurrency > 1:
        print(f"Using concurrency: {concurrency}")

    params = LLMGenParams(
        provider_extra_body=llm.get("provider_extra_body"),
        structured_output=llm.get("structured_output", "auto"),
        api_retry_limit=llm.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm),
        on_api_exhaustion=llm.get("on_api_exhaustion", "fail"))
    existing = get_existing_aliases(aliases_path)

    aliases, evidence = find_nicknames(client, model_name, entries,
                                       existing_aliases=existing,
                                       context_length=context_length,
                                       concurrency=concurrency, params=params)

    reasons = {variant: str(evidence[variant]) for variant in aliases if evidence.get(variant)}
    if aliases:
        print(f"\nFound {len(aliases)} nickname/alias mapping(s):")
        for variant, canonical in aliases.items():
            print(f"  '{variant}' -> '{canonical}'")
        # The evidence often quotes the book. This marker line stays out of
        # the task log; batch review's report shows it (#2868). ASCII JSON,
        # so it prints on any stdout encoding (#2062).
        if reasons:
            print(f"{NICKNAME_EVIDENCE_MARKER}: {json.dumps(reasons)}")
    else:
        print("\nNo new nicknames found.")

    roster = collect_context(entries, max_cooccur=0)[0]
    with ExitStack() as locks:
        try:
            locks.enter_context(ensure_book_state(data_dir, recover=False))
            book_key = get_nickname_book_key(data_dir, script_path, entries)
        except (OSError, ValueError, RecursionError):
            # The registry is shared. Only the evidence needs a verified book.
            book_key = None
            print("WARNING: Book unavailable. Saving aliases without nickname reasons.")
        merged = save_discovered_aliases(aliases_path, aliases, roster=roster,
                                         book_key=book_key, evidence=reasons)
    print(f"\nAlias file saved to: {get_safe_file_name(aliases_path)} ({len(merged)} total entries)")
    print("Task find_nicknames completed successfully.")


if __name__ == "__main__":
    main()
