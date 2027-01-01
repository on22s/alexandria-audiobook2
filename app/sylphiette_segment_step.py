"""Pass 1 segmentation prompts, quote decisions, adaptive splitting, and context rescue.

Layer 3 of the three_pass_generate split (#4261); depends on settings and cast context.
"""

import functools
import itertools
import math
from run_spec_receipt import CHECKPOINT_DIGEST
import re
from collections.abc import Mapping
from dataclasses import replace
from llm_provider import apply_script_split_policy
from chunk_quality import is_segment_near_miss
from generate_script import (
    call_llm_for_entries,
    get_chunk_rejection_evidence,
    split_into_chunks,
    LLMGenParams,
    split_failed_chunk,
    ensure_run_request_params,
)
from dialogue_spans import PAIRED, dash_line_unverified_tails, is_inch_mark
from bracket_roles import (
    MODEL_SYSTEM_KEY,
    get_html_hint_prompt,
    get_model_system_prompt,
    is_model_system_allowed,
    is_model_system_row,
)
from scene_breaks import is_scene_break_ornament
from script_repair import build_deterministic_repair
from default_prompts import load_segment_prompts
from pass_quality import (
    OpenSpeech,
    is_displayed_object_narrator_row,
    is_paragraph_final_closer,
    is_paragraph_initial_opener,
    classify_lexical_quote_regions,
    get_auto_quote_reply_spans,
    get_book_spelled_rows,
    get_divider_reconciled_rows,
    matches_auto_quote_roles,
    get_marks_reading,
    get_range_reach,
    get_system_quote_analysis,
    is_apostrophe_shaped,
    get_auto_role_question,
    get_earlier_quote_analysis,
    get_lexical_question,
    get_unasked_analysis,
    UNCLOSED_REGIONS_KEY,
    is_segment_quality_accepted,
    validate_segment_for_controls,
    is_turn_after_pause,
    iter_chunk_quote_analyses,
    LEGACY_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    ATTACHED_AUTO_QUOTE_ROLES,
    GOVERNING_AUTO_QUOTE_ROLES,
    CLAUSE_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    READER_EVENT_AUTO_QUOTE_ROLES,
    ADJACENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    is_attached_auto_quote_policy,
    get_auto_quote_gate_policy,
    validate_segment_quality,
    QUOTE_MARKS,
    QUOTE_PRESEGMENTED,
    QUOTE_PRESEGMENTED_REPAIRED,
    QUOTE_PRESEGMENTED_CONTINUATION,
    QUOTE_FORCED,
)
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    append_step1_pack,
    get_language_pack,
    uses_american_copy_payload,
    validate_prompt_language_mode,
)
from quotation_style import QUOTATION_STYLE_KEY, respell_marks
from review_script import normalize_text
from lmstudio_settings import get_effective_max_tokens, TokenBudgetError
from utils import is_nonverbal_text

from sylphiette_three_pass_settings import (
    ReasoningAllowance,
    _record_resolution,
    get_initial_reasoning_allowance,
    resolve_completion_ceiling,
)


def does_request_fit_context(system_prompt, user_prompt, params, output_tokens,
                             allow_retry_growth=False):
    """Use the production token-budget helper for the full assembled request."""
    try:
        available = get_effective_max_tokens(
            params.hard_max_tokens if allow_retry_growth else params.max_tokens, params.context_length,
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            params.hard_max_tokens, scale_to_context=False,
            max_input_tokens=params.max_input_tokens)
    except TokenBudgetError:
        return False
    return available >= output_tokens + max(0, params.reasoning_allowance or 0)


_WS_ENTRY_GAP = re.compile(r'[\s"“”「」『』]*')


def drop_whitespace_entries(entries, chunk):
    """-> (entries without formatting-only units, the drop records).

    A model shown one paragraph per line sometimes returns the line break
    between two quotations as its own unit - {"type": "NARRATOR", "text":
    "\n"} (#628). That is not dropped content, and finding #7 (an empty unit
    must reach the gate, because it may be a lost line) still holds: a unit is
    dropped ONLY when the source text between its neighbours is itself nothing
    but whitespace and quote marks, checked against the chunk. Any unit whose
    neighbours cannot be located, or with real text between them, is kept for
    the gate's empty_text finding. Pure: returns new lists."""
    kept, dropped, cursor = [], [], 0
    texts = [str(e.get("text") or "") if isinstance(e, dict) else "" for e in entries]
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or texts[i].strip():
            kept.append(entry)
            if isinstance(entry, dict) and texts[i].strip():
                found = chunk.find(texts[i].strip(), cursor)
                if found >= 0:
                    cursor = found + len(texts[i].strip())
            continue
        prev_text = texts[i - 1].strip() if i > 0 else ""
        next_text = next((t.strip() for t in texts[i + 1:] if t.strip()), "")
        prev_end = cursor if prev_text else 0
        next_start = chunk.find(next_text, prev_end) if next_text else len(chunk)
        gap = chunk[prev_end:next_start] if next_start >= 0 else None
        if gap is not None and _WS_ENTRY_GAP.fullmatch(gap):
            dropped.append({"entry_number": i + 1, "code": "dropped_whitespace_entry"})
            continue
        kept.append(entry)
    return kept, dropped


def get_segment_auto_quote_policy(params, plan=None):
    """Return the active Auto quote-role policy, or False when this mode does not use it."""
    if isinstance(params, Mapping):
        segmentation = params.get("segmentation")
        quoted = bool(params.get("quoted_must_be_spoken"))
        unquoted = bool(params.get("unquoted_must_be_narrator"))
        policy = get_auto_quote_policy(plan) if plan is not None else params.get("auto_quote_roles", False)
    else:
        segmentation = params.segmentation
        quoted = params.quoted_must_be_spoken
        unquoted = params.unquoted_must_be_narrator
        policy = get_auto_quote_policy(plan) if plan is not None else params.auto_quote_roles
    return get_auto_quote_gate_policy(segmentation, quoted, unquoted, policy)


def _is_grounded_quote_policy(policy):
    return is_attached_auto_quote_policy(policy) or policy == GROUNDED_AUTO_QUOTE_ROLES


def get_auto_segment_prompt(system_prompt):
    return (system_prompt.rstrip() + "\n\nFor this passage, override the mechanical quote rule. "
            "Distinguish dialogue from quoted words used in narration. Keep quoted modifiers, "
            "names used as labels and inscriptions in NARRATOR. Spoken lines, quoted thoughts, "
            "and mimicked speech in either single or double quotes remain SPOKEN. "
            "Preserve every source word in order, including the reporting clause.")


def get_question_params(chunk, params, analysis):
    """-> (params, analysis) for a request about a chunk: those of Auto where a lexical run asks what Auto asks (#3244)."""
    if (params.segmentation == "lexical" and params.quoted_must_be_spoken and params.unquoted_must_be_narrator
            and analysis and (asked := get_lexical_question(chunk, analysis))):
        return replace(params, segmentation="auto", auto_quote_roles=True), asked[0]
    return params, analysis


def get_segment_analysis(chunk, params, analysis=None):
    """Include bracket context on standalone attempts as well as book runs."""
    roles = getattr(params, "bracket_roles", None)
    if (roles and roles.get("angle", "narration") != "narration" and "<" in chunk
            and "html_lines" not in (analysis or {}) and not (analysis or {}).get("initial_depth")):
        return next(iter_chunk_quote_analyses([chunk], auto_quote_roles=get_segment_auto_quote_policy(params),
                                              bracket_roles=roles, style=params.quotation_style))
    return analysis or next(iter_chunk_quote_analyses(
        [chunk], auto_quote_roles=get_segment_auto_quote_policy(params), style=getattr(params, "quotation_style", None)))


def apply_segment_gate_controls(system_prompt, params, *, chunk=None, quote_analysis=None):
    """Keep the prompt, preflight and context retry on the same HTML decision."""
    if chunk and getattr(params, "bracket_roles", None):
        quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    prompt = get_quote_gate_prompt(system_prompt, params, chunk=chunk, quote_analysis=quote_analysis)
    return prompt + get_html_hint_prompt((quote_analysis or {}).get("html_hints")) + get_model_system_prompt(params)


def get_quote_gate_prompt(system_prompt, params, *, chunk=None, quote_analysis=None):
    """Append the run's quote-policy override to the active pass-1 prompt."""
    if chunk and get_segment_auto_quote_policy(params):
        analysis = quote_analysis or next(iter_chunk_quote_analyses(
            [chunk], auto_quote_roles=params.auto_quote_roles, style=params.quotation_style))
        if analysis.get("auto_quote_spans"):
            return get_auto_segment_prompt(system_prompt)
    if params.quoted_must_be_spoken and params.unquoted_must_be_narrator:
        return system_prompt
    rules = [
        ("Quoted text MUST be SPOKEN."
         if params.quoted_must_be_spoken else
         "Quoted text is not required to be SPOKEN; decide from its meaning."),
        ("Unquoted text MUST be NARRATOR."
         if params.unquoted_must_be_narrator else
         "Unquoted text is not required to be NARRATOR; decide from its meaning."),
    ]
    return (system_prompt.rstrip()
            + "\n\nRUN-SPECIFIC FIDELITY GATE CONTROLS (override any conflicting "
              "quote-classification rule above):\n- " + "\n- ".join(rules))


def get_segment_user_prompt(prompt, analysis):
    """Keep reference text outside the target, including for custom templates."""
    tail = (analysis or {}).get("previous_quote_tail")
    if not tail:
        return prompt
    guidance = ("The text may continue it or resume narration after a missing closing mark."
                if analysis.get("unmarked_start") else "The text continues it.")
    return (f"The previous passage ended inside a quotation. {guidance} Use this previous ending "
            "only for context. Do not return it.\n" + tail + "\n\n" + prompt)


def get_segment_request_prompts(params, *, chunk=None, quote_analysis=None, payload_text=None):
    """Resolve the ordinary Pass 1 request for generation and budget estimates."""
    sys_prompt, usr_template = load_segment_prompts()
    has_custom_system = bool(params.segment_system_prompt or params.system_prompt)
    if params.segment_system_prompt:
        sys_prompt = params.segment_system_prompt
    elif params.system_prompt:
        sys_prompt = params.system_prompt
    if params.segment_user_prompt_template:
        usr_template = params.segment_user_prompt_template
    elif params.user_prompt_template:
        usr_template = params.user_prompt_template
    if not has_custom_system:
        lang_mode = validate_prompt_language_mode(getattr(params, PROMPT_LANGUAGE_KEY, "off"))
        if lang_mode not in ("off", "auto"):
            active_pack = get_language_pack(lang_mode)
            if active_pack is not None:
                sys_prompt = append_step1_pack(
                    sys_prompt, active_pack,
                    american_copy=uses_american_copy_payload(
                        params, quote_analysis=quote_analysis, payload_text=payload_text))
    sys_prompt = apply_segment_gate_controls(sys_prompt, params, chunk=chunk, quote_analysis=quote_analysis)
    if getattr(params, "literal_source_preserving", False):
        from literal_prompts import get_literal_system_prompt
        sys_prompt = get_literal_system_prompt(sys_prompt)
    return sys_prompt, usr_template


def validate_segment_for_params(source_text, entries, params, quote_analysis=None):
    """Run pass 1's shared fidelity gate with the current quote controls (Rule 15)."""
    return validate_segment_for_controls(
        source_text, entries, quote_analysis=quote_analysis,
        auto_quote_roles=get_segment_auto_quote_policy(params),
        bracket_roles=getattr(params, "bracket_roles", None),
        model_system=is_model_system_allowed(params),
        quoted_must_be_spoken=params.quoted_must_be_spoken,
        unquoted_must_be_narrator=params.unquoted_must_be_narrator,
        literal_source_preserving=bool(getattr(params, "literal_source_preserving", False)))


def _is_row_mark_paragraph_final_closer(chunk, row, index, predicate=None):
    """Is the `“` at `row[index]` a misprinted closer wherever the chunk holds `row`? (#2807)

    The row alone cannot show the blank lines around the mark, so each
    verbatim copy of the row in the chunk is read with `predicate`,
    `is_paragraph_final_closer` by default. `is_paragraph_initial_opener`
    reads a `”` printed as an opener the same way (#2815). A row the chunk
    does not hold verbatim is left as it is.
    """
    predicate = predicate or is_paragraph_final_closer
    at = chunk.find(row)
    if at == -1:
        return False
    while at != -1:
        if not predicate(chunk, at + index):
            return False
        at = chunk.find(row, at + 1)
    return True


def _strip_kept_speech_marks(chunk, entries, reading):
    """-> (entries, numbers) without the outer delimiters that speech rows kept, and the numbers of those rows (#3786).

    The source shows which marks are delimiters: the opener and the closer of an outer quotation, and a mark that opens
    a later paragraph of it. An apostrophe at the edge of a row is none of them, so it stays. So do the marks of a
    pause, which the gate compares. A row inside one pair of other marks has its own repair.

    Where the marks leave the end of a speech open, the reply shows whether it means a delimiter. It keeps the opener
    too, and no speech follows directly. A last mark that can be an apostrophe stays, because the closer can be lost.
    """
    openers, closers, open_ends, open_ranges = set(), set(), {}, []
    for start, end, reopened in reading.get("single_speeches", ()):
        openers.update((start, *reopened))
        closers.add(end)
    for start, stop, ends, runs_on, _ in reading.get("open_single_ranges", ()):
        openers.add(start)
        open_ranges.append((start, stop - 1))
        if runs_on and ends and not chunk[ends[-1] + 1:stop].strip() and is_apostrophe_shaped(chunk, ends[-1]):
            ends = ends[:-1]
        open_ends.update(dict.fromkeys(ends, start))
    get_reach = get_range_reach((start, end) for start, end, _ in reading.get("single_speeches", ()))
    get_open_reach = get_range_reach(open_ranges)
    later = {}
    for start, end, reopened in reading.get("outer_quote_pairs", ()):
        # A quotation inside a longer speech keeps its marks.
        if not is_nonverbal_text(chunk[start + 1:end]) and start >= get_reach(start + 1):
            if start < get_open_reach(start + 1):
                later.update({start: end})  # It is a speech of its own only where the reply has ended the one before.
            else:
                openers.update((start, *reopened))
                closers.add(end)
    rows, numbers, kept, narrated, cursor = [], set(), set(), -1, 0
    for number, entry in enumerate(entries, 1):
        text = str(entry.get("text") or "").strip()
        at = chunk.find(text, cursor) if text else -1
        if at >= 0:
            cursor = at + len(text)
            if entry.get("type") == "NARRATOR":
                narrated = get_open_reach(cursor)
            elif at in later and at < narrated:
                openers.add(at)
                closers.add(later[at])
            if entry.get("type") == "SPOKEN" and (text[0], text[-1]) not in PAIRED:
                kept.update({at} & openers)
                is_delimiter = cursor - 1 in closers or (
                    open_ends.get(cursor - 1) in kept
                    and not any(row.get("type") == "SPOKEN" for row in entries[number:number + 1]))
                body = text[at in openers:len(text) - is_delimiter].strip()
                if body != text:
                    entry = {**entry, "text": body}
                    numbers.add(number)
        rows.append(entry)
    return rows, numbers


@apply_script_split_policy()
def _call_segment(client, model_name, chunk, sys_prompt, user_prompt, params,
                  label, max_retries, near_miss_sink, validate=None,
                  attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
    """Shared body for every pass-1 segment call (plain and context-rescue):
    the segment repair transform, the segment fidelity gate (optionally wrapped),
    and trigram-only near-miss capture. Callers build sys_prompt/user_prompt so
    the two paths can't diverge in how they invoke the gate (findings #10, #11)."""
    marks, first_analysis = (quote_analysis or {}).get("marks"), quote_analysis
    if validate is None:
        validate = lambda entries: validate_segment_for_params(
            chunk, entries, params, quote_analysis=quote_analysis)
    # Include per-line JSON overhead while keeping both requests and retries
    # bounded, so short lines fit without letting a weak model expand forever.
    source_words = max(1, len(chunk.split()))

    def get_bounded_params(allowance):
        ceiling = resolve_completion_ceiling(
            source_words, params, reasoning_allowance=allowance, source_text=chunk)
        ceiling = min(params.request_output_ceiling or ceiling, ceiling)
        return replace(
            params, max_tokens=min(params.max_tokens, ceiling),
            hard_max_tokens=min(params.hard_max_tokens, ceiling),
            request_output_ceiling=ceiling, reasoning_allowance=allowance,
            temperature=(params.segment_temperature
                         if params.segment_temperature is not None else params.temperature))

    bounded_params = get_bounded_params(params.reasoning_allowance)

    def get_reasoning_retry_params(tokens):
        # The run observer has already counted this reply. Standalone segment
        # calls without a run observer can still learn from their first trace.
        allowance = params.reasoning_allowance
        if not allowance:
            observed = ReasoningAllowance()
            observed.observe(tokens, truncated=True)
            allowance = observed.current()
        if allowance > bounded_params.reasoning_allowance:
            return get_bounded_params(allowance)

    def repair(entries):
        nonlocal chunk, quote_analysis
        if not marks:
            return repair_rows(entries)
        chunk, rows, quote_analysis = get_marks_reading(chunk, entries, first_analysis)
        if quote_analysis.get("wrong_speech_end"):
            return {"entries": entries, "changes": []}  # Without its marks this reply would look like a right one.
        repaired = repair_rows(rows)
        repaired.setdefault("changes", []).extend(
            {"entry_number": number, "code": "stripped_dialogue_delimiters"}
            for number, (old, new) in enumerate(zip(entries, rows, strict=True), 1) if len(new["text"]) < len(old["text"].strip()))
        return {**repaired, "entries": respell_marks(repaired["entries"], marks.text)}

    def repair_rows(entries):
        repaired = repair_typed(entries)
        # Save the text of the book where the reply only types it another way (#3784), and its scene dividers (#3271).
        if get_segment_auto_quote_policy(params) is True:
            spelled = get_book_spelled_rows(chunk, entries, quote_analysis or {})
        else:
            spelled = get_divider_reconciled_rows(
                chunk, entries, quote_analysis, unquoted_must_be_narrator=params.unquoted_must_be_narrator)
        if spelled is not entries:
            respelled = repair_typed(spelled)
            if validate_segment_for_params(chunk, respelled["entries"], params, quote_analysis=quote_analysis)["passed"]:
                typed = {id(row) for row in entries}
                changed = ({"entry_number": number, "code": "restored_book_spelling"}
                           for number, row in enumerate(spelled, 1) if id(row) not in typed)
                respelled.setdefault("changes", []).extend(changed)
                return respelled
        return repaired

    def repair_typed(entries):
        repaired = build_deterministic_repair(
            entries, chunk, merge_empty_into_pause=False)
        without_ws, ws_dropped = drop_whitespace_entries(repaired["entries"], chunk)
        if ws_dropped:
            repaired["entries"] = without_ws
            repaired.setdefault("changes", []).extend(ws_dropped)
        # A truthful model reply can keep the quotation marks on a modifier.
        # Splitting it mechanically would undo the source-grounded role decision.
        policy = get_segment_auto_quote_policy(params)
        reading = quote_analysis or {}
        if is_model_system_allowed(params):
            reading = get_system_quote_analysis(chunk, repaired["entries"], reading,
                                                auto_quote_roles=policy)
        stripped = ()
        if policy is True and not marks:
            repaired["entries"], stripped = _strip_kept_speech_marks(chunk, repaired["entries"], reading)
            repaired.setdefault("changes", []).extend(
                {"entry_number": number, "code": "stripped_dialogue_delimiters"} for number in sorted(stripped))
        spans = get_auto_quote_reply_spans(reading.get("system_masked_source", chunk), reading, policy)
        if spans and policy and matches_auto_quote_roles(
                chunk, repaired["entries"], spans, reading.get("auto_quote_continuations", ())):
            return repaired
        # A spoken row may still carry its outer marks beside a narrated
        # hint. Repair those marks without retyping the narrator's words.
        keep_roles = (spans and is_attached_auto_quote_policy(policy)) or reading.get("html_attributes")
        if keep_roles and policy is not True:
            return repaired
        adopted = [*((start, end) for _, start, end, _ in reading.get("adopted_single_quote_spans", ())),
                   *((start, end) for start, end, *_ in (*reading.get("single_speeches", ()),
                                                         *reading.get("open_single_ranges", ())))]
        # A narrator row can hold a credit and the lines beside it. Its quotation marks belong to the credit.
        narrator_quote_ranges = list(reading.get("dash_credit_ranges", ()))
        # Where a dash turn defers its roles, keep the model's exact narrator marks for validation.
        if reading.get("unverified_dash"):
            narrator_quote_ranges.extend(dash_line_unverified_tails(chunk))
        narrator_quote_ranges.extend(
            (start, end) for start, end, speech_first in reading.get("reply_ranges", ())
            if not speech_first and chunk.startswith(("—", "–", "--"), start))
        narrator_marks = {at for start, end in narrator_quote_ranges for at in range(start, end)
                          if chunk[at] in QUOTE_MARKS or chunk[at] == "”"}
        def find_source_span(text, start_at):
            """Locate the earliest match of `text` in `chunk` from `start_at`, across wrapped whitespace (#4779)."""
            parts = text.split()
            if not parts:
                return None
            if len(parts) == 1:
                at = chunk.find(text, start_at)
                return (at, at + len(text)) if at >= 0 else None
            found = re.compile(r"\s+".join(map(re.escape, parts))).search(chunk, start_at)
            return (found.start(), found.end()) if found else None

        cursor = 0
        quote_split = []
        for number, entry in enumerate(repaired["entries"], 1):
            text = str(entry.get("text") or "").strip()
            # Locate the row in source order. The same quoted words can
            # occur both inside a single-quoted turn and as a separate turn.
            nested = keeps_narrator_marks = False
            if adopted or narrator_marks:
                span = find_source_span(text, cursor)
                if span is not None:
                    at, end = span
                    cursor = end
                    nested = any(start <= at and end <= stop for start, stop in adopted)
                    keeps_narrator_marks = bool(narrator_marks) and all(
                        pos in narrator_marks for pos in range(at, end)
                        if chunk[pos] in QUOTE_MARKS or chunk[pos] == "”")
            if is_model_system_row(entry, is_model_system_allowed(params)):
                quote_split.append(entry)
                continue
            if entry.get("type") != "SPOKEN" and params.quoted_must_be_spoken and not keep_roles:
                if any(char in text for char in (*QUOTE_MARKS, '”')):
                    # A source-attested displayed object belongs to this exact
                    # narrator row (merged or split at a legitimate boundary).
                    # Where Auto could not verify the marks, a split would only guess who speaks (#4250).
                    if (keeps_narrator_marks or is_displayed_object_narrator_row(chunk, text)
                            or policy and reading.get("auto_quote_unverified")):
                        quote_split.append(entry)
                        continue
                    parts, current, quoted, opener = [], [], False, None
                    for char_index, char in enumerate(text):
                        if is_inch_mark(text, char_index, char, quoted,
                                        opener=opener):
                            # An inch mark is text, not a delimiter (#2314).
                            current.append(char)
                            continue
                        opens = not quoted and (char in QUOTE_MARKS or (
                            char == '”' and _is_row_mark_paragraph_final_closer(
                                chunk, text, char_index, is_paragraph_initial_opener)))
                        # The walkers' closer printed as an opener (#2807),
                        # read where the source holds this row.
                        closes = quoted and ((opener, char) in PAIRED or (
                            opener == '”' and char in ('"', '”')) or (
                            opener == '“' and char == '“'
                            and _is_row_mark_paragraph_final_closer(chunk, text, char_index)))
                        if opens or closes:
                            part = "".join(current).strip()
                            if part:
                                parts.append({**entry, "type": "SPOKEN" if quoted
                                              else "NARRATOR", "text": part})
                            current = []
                            quoted = not quoted
                            opener = char if quoted else None
                        else:
                            current.append(char)
                    part = "".join(current).strip()
                    if part:
                        parts.append({**entry, "type": "SPOKEN" if quoted
                                      else "NARRATOR", "text": part})
                    if not quoted and len(parts) > 1:
                        quote_split.extend(parts)
                        repaired.setdefault("changes", []).append({
                            "entry_number": number, "code": "split_mixed_quote_regions"})
                        continue
            elif (entry.get("type") == "SPOKEN" and not nested and len(text) >= 2 and number not in stripped
                  and (text[0], text[-1]) in PAIRED):
                entry = {**entry, "text": text[1:-1]}
                repaired.setdefault("changes", []).append({
                    "entry_number": number, "code": "stripped_dialogue_delimiters"})
            if entry.get("type") == "SPOKEN" and reading and number not in stripped:
                # A source boundary can supply the missing half of a quote.
                # Remove only the visible outer delimiter; the state-aware
                # fidelity gate still rejects wrong typing or missing words.
                text = str(entry.get("text") or "").strip()
                if reading.get("initial_depth") and text.endswith(('”', '"', '」', '』')):
                    entry = {**entry, "text": text[:-1]}
                elif reading.get("final_depth") and text.startswith(('“', '"', '「', '『')):
                    entry = {**entry, "text": text[1:]}
            quote_split.append(entry)
        repaired["entries"] = quote_split
        return repaired

    return call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, bounded_params,
        log_name="llm_responses.log", label=label, max_retries=max_retries,
        segment_piece=(piece_start, piece_start + len(chunk)),
        reasoning_retry_params=get_reasoning_retry_params if label == "SEGMENT" else None,
        # Same deterministic structural repair (unicode-homoglyph fixups) the
        # single-pass path runs before its gate, so pass 1 doesn't waste a retry
        # on issues single-pass silently repairs. build_deterministic_repair is
        # text-only, so it applies unchanged to the {type,text} segment shape.
        # merge_empty_into_pause=False so empty units reach the gate (finding #7).
        transform_entries=repair,
        validate_entries=validate,
        attempt_observer=attempt_observer,
        retry_decider=retry_decider,
        near_miss_sink=near_miss_sink)


def _reads_copy(step):
    """Give `step` the copy of the chunk in the American style, if its analysis has one, and its rows the marks of the book."""
    @functools.wraps(step)
    def run_step(client, model_name, chunk, *args, params=None, quote_analysis=None, **options):
        if params is None:
            params = next(value for value in args if isinstance(value, LLMGenParams))
        else:
            options["params"] = params
        quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
        marks = quote_analysis.get("marks")
        if marks is None or chunk == marks.copy:
            return step(client, model_name, chunk, *args, quote_analysis=quote_analysis, **options)
        rows = step(client, model_name, marks.copy, *args, quote_analysis=quote_analysis, **options)
        near_misses = options.get("near_miss_sink")
        if near_misses:
            near_misses[:] = [(respell_marks(found, marks.text), quality) for found, quality in near_misses]
        return respell_marks(rows, marks.text)
    return run_step


@_reads_copy
def segment_chunk(client, model_name, chunk, params, max_retries=4,
                  near_miss_sink=None, failure_sink=None, attempt_sink=None,
                  quote_analysis=None, attempt_observer=None, piece_start=0):
    """Pass 1 single attempt-budget over one chunk -> [{type,text}], via the
    segment fidelity gate. Captures a trigram-only near-miss into near_miss_sink
    (same mechanism call_llm_for_entries uses for single-pass). Returns [] on
    exhaustion."""
    quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    marks = quote_analysis.get("marks")
    payload_text = marks.text if marks else chunk
    sys_prompt, usr_template = get_segment_request_prompts(
        params, chunk=chunk, quote_analysis=quote_analysis, payload_text=payload_text)
    user_prompt = get_segment_user_prompt(usr_template.format(chunk=payload_text), quote_analysis)
    if params.segmentation == "lexical":
        quote_analysis = classify_lexical_quote_regions(chunk, quote_analysis)
    attempts = []
    def observe(attempt):
        attempts.append(attempt)
        if attempt_sink is not None:
            attempt_sink.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)
    def decide(quality, repeat_evidence):
        codes = {finding.get("code") for finding in quality.get("findings", [])}
        splittable = {"low_source_token_recall", "low_ordered_trigram_recall",
                      "output_source_ratio", "mixed_quote_region",
                      "quote_region_misclassified", "crosses_quote_boundary"}
        return "split" if repeat_evidence >= 2 and codes & splittable else "retry"
    entries = _call_segment(
        client, model_name, chunk, sys_prompt, user_prompt, params, "SEGMENT",
        max_retries, near_miss_sink, attempt_observer=observe,
        retry_decider=decide, quote_analysis=quote_analysis, piece_start=piece_start,
        validate=lambda candidate: _validate_segment_with_context(
            chunk, candidate, params, quote_analysis, quote_analysis.get("previous_quote_tail"), ""))
    if not entries and failure_sink is not None and attempts:
        failure_sink[:] = [set(attempts[-1].get("failure_codes") or [])]
    return entries


def get_missing_run_warning(quality):
    """The visible line for a chunk accepted with source text still missing."""
    spans = quality.get("missing_source_spans") or []
    unit = "characters" if spans and all(span.get("unit") == "characters" for span in spans) else "words"
    missing = sum(span["token_count"] for span in spans)
    return (f"Warning: Step 1 accepted this chunk with about {missing} source {unit} still "
            "missing after every retry; check this passage in the Editor.")


def _has_missing_run(quality):
    return any(finding.get("code") == "missing_source_run"
               for finding in (quality or {}).get("findings") or [])


def _accept_segment_near_miss(near_miss):
    if not near_miss or not is_segment_near_miss(near_miss[0][1]):
        return []
    entries, quality = near_miss[0]
    codes = {finding.get("code") for finding in quality.get("findings") or []}
    if "missing_source_run" in codes:
        # Accepted as before this check existed, but never silently (#1921).
        print(get_missing_run_warning(quality), flush=True)
    else:
        print("  SEGMENT accepted as trigram-only near-miss "
              f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
    return entries


def _resolved_near_miss(near_miss, resolution_sink):
    """Accept the exhaustion near-miss (if any) and record the resolution."""
    entries = _accept_segment_near_miss(near_miss)
    _record_resolution(resolution_sink, "near_miss" if entries else "fail")
    return entries


# Stored values and the names users see (RECIPES.md, "Pass 1"; the Setup dropdown uses the right-hand side):
#   auto    -> "Quote marks first, model for the rest (recommended)"
#   quotes  -> "Quote marks only (no Step 1 model calls)"
#   lexical -> "Quote-aware (quoted terms as narration)"
#   llm     -> "Model only"
# Do not rename a stored value: config.json, model profiles and old results contain them.
SEGMENTATION_MODES = ("auto", "quotes", "lexical", "llm")
PASS1_FORMATS = ("ordinary", "compact")
LEXICAL_QUOTE_CLASSIFIER_VERSION = 2


def _report_quote_gate_not_met(quality):
    """The one "quotes" telemetry line for a gate that did not vouch (#2331)."""
    print("  quote marks only: segment gate not met, keeping the quote regions "
          f"unverified ({sorted({f.get('code') for f in quality['findings']})})")


def is_single_quote_split_unvouched(analysis):
    """True when the chunk holds single-quoted speech the analysis did not
    adopt, or a single-quote range it could not resolve. Its regions may then
    call real speech narration, so "quotes" mode keeps them `quote_forced`
    (#2331 review 2/3) and Skip refuses to save them (#2700)."""
    return bool(analysis.get("unadopted_single_quote_spans")
                or analysis.get("uncertain_single_quoted_speech"))


def has_quote_boundaries(analysis):
    """True when the marks split the chunk at a boundary the segment gate can
    check: more than one region, or a quote open at either edge. Without one
    "quotes" mode keeps the marks' split `quote_forced`."""
    return bool(not analysis.get("unverified_dash") and not analysis.get("unverified_quote_split")
                and (len(analysis["regions"]) > 1 or analysis.get("initial_depth")
                     or analysis.get("final_depth")))


def is_speech_end_doubtful(analysis):
    """True when the book's marks allow more than one end for a speech of the chunk. Only a reply can settle that."""
    marks = analysis.get("marks")
    return marks is not None and any(doubt.ends or doubt.is_lost for doubt in marks.doubts)


def has_voiced_label(analysis):
    """True when the split of a chunk in the book's marks has a quotation as speech that a rule calls narration (a motto)."""
    marks = analysis.get("marks")
    return marks is not None and any(role == "NARRATOR" and marks.copy[start] == "“"
                                     for start, _, role in analysis.get("auto_quote_defaults", ()))


def is_marks_split_unvouched(analysis):
    """True when Skip may not save the marks' own split of a failed chunk
    (#2700), whatever the quote controls say: "quotes" mode keeps it
    `quote_forced` because the split is ambiguous or a stray closer has
    left speech in narration. The gate pins an exact displayed object to
    its own partition."""
    if analysis.get("unverified_quote_split"):
        return True
    if is_single_quote_split_unvouched(analysis):
        return not analysis.get("exact_displayed_object")
    return not has_quote_boundaries(analysis) and any(
        repair.get("code") == "ignored_unmatched_close_quote" for repair in analysis.get("repairs") or ())


def quote_regions_decision(mode, chunk, analysis, quoted_must_be_spoken=True,
                           unquoted_must_be_narrator=True, *, title_context=True, auto_quote_roles=True,
                           with_reason=False, model_system=False):
    """-> (entries, resolution) when the chunk's quote marks settle pass 1
    without the model, else (None, None). with_reason adds a third item: the
    code for why, which the Step 1 log reports per chunk (#2729).

    "auto": when marks split the chunk into more than one region OR carry an
    open quote across a source boundary, AND the segment gate passes on them - the rule every three-pass result was
    measured with; otherwise the model decides. If either quote gate control is
    disabled, auto also asks the model so that the control is not bypassed by
    deterministic pre-segmentation. "quotes" (issue #588): the
    model is never asked. A chunk auto would accept is accepted the same way;
    any other chunk is what its marks say - the regions if there are any, else
    the whole chunk as one entry typed by whether a quote was open when the
    chunk began - and is recorded as `quote_forced` so the manifest says the
    gate did not vouch for it. A targeted chunk that also holds complete
    single-quoted speeches the analysis did not adopt is never certified: there
    is no model to ask, so its regions stay `quote_forced` (#2331 review 2). A
    chunk whose single-quote range could not be resolved while a paired quote
    sits inside it is uncertain for the same reason (#2331 review 3).
    "llm": never."""
    # Only the model can recognize a system message by meaning (#3130).
    # Quotes-only explicitly forbids Step 1 requests.
    if model_system and mode != "quotes":
        return (None, None, MODEL_SYSTEM_KEY) if with_reason else (None, None)
    entries, resolution, reason = _decide_quote_regions(
        mode, chunk, analysis, quoted_must_be_spoken, unquoted_must_be_narrator,
        title_context=title_context, auto_quote_roles=auto_quote_roles)
    return (entries, resolution, reason) if with_reason else (entries, resolution)


def get_step1_quote_decisions(chunks, controls, quote_analyses=None, *, count=None):
    """-> (regions, resolution, reason) per chunk: what the quote marks settle before any model call.

    The pass-1 loop and checkpoint recovery both ask here (Rule 15), so recovery
    learns which chunks the marks settled from the source and the run's saved
    controls, never from the checkpoint's own `resolutions` (#3250). `controls`
    is the run's params or a mapping of them. `count` limits the answer to the
    first chunks; the quote analysis still reads the whole plan."""
    def read(key):
        return controls.get(key) if isinstance(controls, Mapping) else getattr(controls, key)

    if quote_analyses is None:
        # Only a saved run comes without its analyses, and one without a style is from before the styles.
        bracket_roles, style = (controls.get(key) if isinstance(controls, Mapping) else getattr(controls, key, None)
                                for key in ("bracket_roles", QUOTATION_STYLE_KEY))
        quote_analyses = iter_chunk_quote_analyses(
            chunks, auto_quote_roles=get_segment_auto_quote_policy(controls), bracket_roles=bracket_roles, style=style or "")
    pairs = itertools.islice(zip(chunks, quote_analyses), count)
    return [quote_regions_decision(
        read("segmentation"), chunk, analysis, read("quoted_must_be_spoken"), read("unquoted_must_be_narrator"),
        auto_quote_roles=read("auto_quote_roles"), with_reason=True, model_system=is_model_system_allowed(controls))
        for chunk, analysis in pairs]


def get_step1_quote_resolutions(chunks, controls, count=None):
    """-> one per chunk: the Step 1 resolution its quote marks settle, or None when the model decides."""
    return [resolution for _, resolution, _ in get_step1_quote_decisions(chunks, controls, count=count)]


def get_missing_resolutions(quote_resolutions):
    """-> per completed chunk, the resolution to use when the checkpoint saved none (#3645).

    `quote_resolutions` is `get_step1_quote_resolutions`' answer: a chunk the
    quote marks settle has that resolution, which the resume check requires."""
    return [resolution or "resumed" for resolution in quote_resolutions]


def is_missing_resolutions(checkpoint):
    """True when a run from before run receipts saved no Step 1 labels (#3645).

    Only an absent key counts: a saved value is checked as it is, even an
    empty one. A run with a receipt always saves its labels, so there an
    absent key is damage."""
    return "resolutions" not in checkpoint and CHECKPOINT_DIGEST not in checkpoint


def _decide_quote_regions(mode, chunk, analysis, quoted_must_be_spoken, unquoted_must_be_narrator,
                          *, title_context, auto_quote_roles):
    if mode == "llm":
        return None, None, "llm_mode"
    if mode == "quotes" and (regions := analysis.get(UNCLOSED_REGIONS_KEY)):
        return regions, QUOTE_FORCED, "unclosed_quote"
    if marks := analysis.get("marks"):
        chunk = marks.copy  # The regions and the roles of the analysis are those of the copy.
    if mode != "quotes" and analysis.get("html_hints"):
        return None, None, "html_or_story"
    if mode == "auto" and not (quoted_must_be_spoken and unquoted_must_be_narrator):
        return None, None, "quote_gate_disabled"
    policy = get_auto_quote_gate_policy(mode, quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles)
    spans, question = get_auto_role_question(chunk, analysis, policy) if policy else (None, None)
    if question:
        return None, None, question
    if mode != "quotes" and (analysis.get("nested_single_quoted_speech")
                             or analysis.get("uncertain_single_quoted_speech")):
        # Speech in another convention sits inside matched single-quoted
        # speech (#2331): those marks are inner speech, not this chunk's outer
        # convention, so they do not settle pass 1. Ask the model. The same is
        # true when the single-quote span could not be resolved at all: main's
        # inside-out split must not be certified (#2331 review 3). In "quotes"
        # mode there is no model to ask; below it keeps the analysis split but
        # does not certify a chunk it cannot vouch for.
        return None, None, "single_quoted_speech_uncertain"
    if mode == "quotes" and is_single_quote_split_unvouched(analysis):
        # The analysis can certify only the spans that nest a paired quote; it
        # leaves sibling single-quoted speeches in its NARRATOR text. Returning
        # those regions as `quote_presegmented` would certify a split that calls
        # real speech narration, and an unresolved range is equally unvouched
        # for. "quotes" cannot ask a model, so keep what the marks say and
        # record it uncertified: abstain from certification (#2331 review 2/3).
        regions = analysis["regions"]
        if regions:
            # The fall-through would have run the gate and, when it failed,
            # logged why. Keep that telemetry even though the resolution is
            # already `quote_forced` (#2331 review 3).
            quality = validate_segment_quality(
                chunk, regions, quote_analysis=analysis,
                quoted_must_be_spoken=quoted_must_be_spoken,
                unquoted_must_be_narrator=unquoted_must_be_narrator)
            if not quality["passed"]:
                _report_quote_gate_not_met(quality)
            return regions, QUOTE_FORCED, "single_quote_split_unvouched"
    if mode == "lexical":
        if quoted_must_be_spoken and unquoted_must_be_narrator and (asked := get_lexical_question(chunk, analysis)):
            return None, None, asked[-1]
        analysis = classify_lexical_quote_regions(chunk, analysis, title_context=title_context)
        if analysis.get("nested_single_quoted_speech") or analysis.get("uncertain_single_quoted_speech"):
            return None, None, "single_quoted_speech_uncertain"
    regions = analysis["regions"]
    html = analysis.get("html_lines")
    if (html and mode == "auto" and all(value == "markup" for value in html.values())
            and len(html) == sum(bool(line.strip()) for line in chunk.splitlines())
            and not analysis.get("initial_depth") and not analysis.get("final_depth")
            and not has_quote_boundaries(analysis)):
        if validate_segment_quality(chunk, regions, quote_analysis=analysis)["passed"]:
            return regions, QUOTE_PRESEGMENTED, "html_markup"
    if has_quote_boundaries(analysis):
        quality = validate_segment_quality(
            chunk, regions, quote_analysis=analysis,
            quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator)
        if quality["passed"]:
            # Outer quotes already answer the only pass-1 question: inside is
            # spoken, outside is narration. Do not ask the model to rewrite
            # tiny attribution regions; live testing showed that invites
            # hallucinated expansion despite perfect source coverage.
            # Auto without spans here means the chunk's marks paired but no
            # quote needed a role other than its default (#2735).
            reason = ("auto_quote_roles_agree" if spans else "auto_quote_roles_skipped_no_auto_quote_spans"
                      if policy else "segment_gate_passed")
            return regions, (QUOTE_PRESEGMENTED_REPAIRED if analysis["repairs"]
                             else QUOTE_PRESEGMENTED_CONTINUATION
                             if (analysis.get("initial_depth") or analysis.get("final_depth"))
                             else QUOTE_PRESEGMENTED), reason
        if mode == "quotes":
            _report_quote_gate_not_met(quality)
        reason = "segment_gate_failed"
    else:
        reason = "no_quote_boundaries"
    if mode != "quotes":
        return None, None, reason
    if regions := regions or analysis.get("tagged_single_regions"):
        return regions, QUOTE_FORCED, reason
    return [{"type": "SPOKEN" if analysis.get("initial_depth") else "NARRATOR",
             "text": chunk.strip()}], QUOTE_FORCED, reason


# Progress lines the Script tab's activity row and core._compute_eta both
# read (#588: a slow reply looked like an idle run). "announce" says what is
# about to be waited on, in prose so the ETA parser ignores it; "finish"
# carries the current/total marker the ETA parser counts as done.
STEP_NAMES = {1: "split", 2: "speakers", 3: "delivery"}


def _restore_split_dividers(part, rows):
    """Restore only whole divider lines around verbatim rows, or none at all."""
    restored = []
    cursor = 0
    # A final empty boundary includes the gap after the last row.
    for row in itertools.chain(rows, (None,)):
        at = part.find(row["text"], cursor) if row is not None else len(part)
        if at < 0:
            return rows
        gap = part[cursor:at]
        if gap.strip():
            if cursor and gap.partition("\n")[0].strip():
                return rows
            if row is not None and gap.rpartition("\n")[2].strip():
                return rows
            for line in gap.splitlines():
                if line.strip():
                    if not is_scene_break_ornament(line):
                        return rows
                    restored.append({"type": "NARRATOR", "text": line.strip()})
        if row is not None:
            restored.append(row)
            cursor = at + len(row["text"])
    return restored


def _repair_split_join(parts, pieces, analysis, findings):
    """Reconcile slice-local decisions only where the parent can verify them."""
    repaired = []
    crossings = {f["entry_number"] for f in findings if f["code"] == "crosses_quote_boundary"}
    pairs = {(a, b) for a, b, _ in analysis.get("outer_quote_pairs", ())}
    row_start = 0
    for part, (start, reading, rows) in zip(parts, pieces, strict=True):
        first = row_start + 1
        row_start += len(rows)
        if analysis.get("auto_quote_spans") and not reading.get("auto_quote_spans"):
            repaired.extend(_restore_split_dividers(part, rows))
            continue
        # An unpaired mark elsewhere can leave the parent with the ordinary
        # region gate. A child may have merged a default speech with the tag
        # that follows it. Split only a unique, exact pair inside this child.
        for index, row in enumerate(rows, first):
            if index in crossings and row["type"] == "NARRATOR":
                for a, b, role in reading.get("auto_quote_defaults", ()):
                    if role != "SPOKEN" or (start + a, start + b) not in pairs:
                        continue
                    body = part[a + 1:b].strip()
                    if not row["text"].startswith(body + " ") or part.count(body) != 1:
                        continue
                    tail = row["text"][len(body):].strip()
                    if tail and part[b + 1:].lstrip().startswith(tail):
                        repaired.append({**row, "type": "SPOKEN", "text": body})
                        row = {**row, "text": tail}
                        break
            repaired.append(row)
    return repaired


def get_settled_marks_regions(chunk, analysis):
    """-> the split that the quote marks give a chunk, with the roles that Auto settled after a carried speech (#3787, #3215).

    There the gate refuses a voiced sign and a narrated `‘Stop!’ Bob said.`, so the marks' own regions can't stand when the
    model fails or the user skips the chunk. An open role keeps the default of its marks.
    """
    regions = analysis.get("regions") or []
    if "post_carry_start" not in analysis:
        return regions
    chunk = analysis["marks"].copy if analysis.get("marks") else chunk
    rows, at = [], 0
    continuations = analysis.get("auto_quote_continuations", ())

    def emit(spans):
        nonlocal at
        for start, end, role in spans:
            if isinstance(role, OpenSpeech):
                if role.may_narrate:
                    emit(role.inner)
                elif role.ends:
                    rows.append(("NARRATOR", chunk[at:start]))
                    reopened = [i for i in continuations if start < i < role.ends[0]]
                    rows.extend(("SPOKEN", chunk[a + 1:b])
                                for a, b in itertools.pairwise([start, *reopened, role.ends[0]]))
                    at = role.ends[0] + 1
                    emit(span for span in role.inner if span[0] >= at)
                else:
                    rows.append(("NARRATOR", chunk[at:start]))
                    reopened = [i for i in continuations if start < i <= end]
                    rows.extend(("SPOKEN", chunk[a + 1:b])
                                for a, b in itertools.pairwise([start, *reopened, end + 1]))
                    at = end + 1
                continue
            if role == "NARRATOR" or start >= 0 and role != "SPOKEN" and chunk[start] in "‘'":
                continue
            rows.append(("NARRATOR", chunk[at:max(start, 0)]))
            if start < 0 and role is None:
                rows.append(("SPOKEN", chunk[0:end + 1]))
            else:
                reopened = [i for i in continuations if start < i < end]
                rows.extend(("SPOKEN", chunk[a + 1:b]) for a, b in itertools.pairwise([start, *reopened, end]))
            at = end + 1

    emit(get_auto_quote_reply_spans(chunk, analysis, True))
    rows.append(("NARRATOR", chunk[at:]))
    return [{"type": kind, "text": text.strip()} for kind, text in rows if text.strip()]


def _get_marks_split(chunk, analysis, params):
    """-> the rows that the quote marks give a chunk without the model, or [] when they can't stand."""
    if is_speech_end_doubtful(analysis):
        return []
    if params.segmentation == "lexical":
        analysis = classify_lexical_quote_regions(chunk, analysis)
    elif analysis.get("auto_quote_marks_agree"):
        # The marks settled this chunk before #2928. The reply check would ask for the marks inside a speech, which this split drops.
        analysis = get_earlier_quote_analysis(chunk, analysis)
    regions = get_settled_marks_regions(chunk, analysis)
    if (regions and not is_marks_split_unvouched(analysis)
            and params.quoted_must_be_spoken and params.unquoted_must_be_narrator
            and validate_segment_for_params(chunk, regions, params, quote_analysis=analysis)["passed"]):
        return regions
    return []


def _does_segment_request_fit(chunk, analysis, params):
    """Can the model be asked about this whole chunk in one request?"""
    system_prompt, template = get_segment_request_prompts(params, chunk=chunk, quote_analysis=analysis)
    return does_request_fit_context(
        system_prompt, get_segment_user_prompt(template.format(chunk=chunk), analysis), params,
        resolve_completion_ceiling(max(1, len(chunk.split())), params, source_text=chunk), allow_retry_growth=True)


def get_split_part_analyses(chunk, parts, quote_analysis, params):
    """Compute child quote analyses for a runtime or preflight chunk split (Rule 15)."""
    starts = (len(chunk) - len(chunk.lstrip()), len(chunk.rstrip()) - len(parts[1]))
    marks = quote_analysis.get("marks")
    parts_marks = marks and [
        marks.get_part(start, start + len(part)) for part, start in zip(parts, starts, strict=True)
    ]
    analyses = list(iter_chunk_quote_analyses(
        parts, auto_quote_roles=get_segment_auto_quote_policy(params), style="", marks=parts_marks,
        bracket_roles=getattr(params, "bracket_roles", None),
        initial_depth=quote_analysis.get("initial_depth", 0),
        initial_outer_opener=quote_analysis.get("initial_outer_opener"),
        allow_open_end=bool(quote_analysis.get("final_depth")),
        unverified_parent=is_marks_split_unvouched(quote_analysis),
        previous_tail=quote_analysis.get("previous_quote_tail", ""),
        after_pause=is_turn_after_pause(quote_analysis)))
    return starts, analyses


def should_presplit_segment_chunk(chunk, analysis, params, *, run_analysis=None, run_params=None):
    """True when a splittable Step 1 chunk questioned only by the current quote reading lacks reply room (#4760).

    The cut planner sizes chunks with the earlier quote reading so saved runs keep
    their cuts. When a chunk settled by that earlier reading is asked about only by
    the current quote reading and cannot fit its full reply budget under
    context_length, split it before dispatching a starved whole-chunk request.
    """
    if not params.context_length:
        return False
    if _does_segment_request_fit(chunk, analysis, params):
        return False
    if not split_failed_chunk(chunk):
        return False
    run_analysis = analysis if run_analysis is None else run_analysis
    run_params = params if run_params is None else run_params
    is_lexical = params is not run_params
    if not (is_lexical or get_segment_auto_quote_policy(run_params) is True) or is_speech_end_doubtful(run_analysis):
        return False
    earlier = get_unasked_analysis(run_analysis) if is_lexical else get_earlier_quote_analysis(chunk, run_analysis)
    return quote_regions_decision(
        run_params.segmentation, chunk, earlier,
        run_params.quoted_must_be_spoken, run_params.unquoted_must_be_narrator,
        auto_quote_roles=run_params.auto_quote_roles,
        model_system=is_model_system_allowed(run_params))[0] is not None


def _get_unasked_marks_split(chunk, analysis, params):
    """-> the rows that the marks gave a chunk before #2928, #3784, #3803 and #3244, when its request to the model can't fit.

    Earlier builds never asked about such a chunk, so its length was never a reason to refuse a book. The cuts still
    don't count it. The forecast sizes the chunk with these rows. The run first asks about its halves."""
    asked, reading = get_question_params(chunk, params, analysis)
    is_lexical = asked is not params
    if is_lexical:
        # The run learns the size of the hidden reasoning as it goes. The forecast and a resume don't know it, so it can't decide here.
        asked = replace(asked, reasoning_allowance=0)
    if (not (is_lexical or get_segment_auto_quote_policy(params) is True) or is_speech_end_doubtful(analysis)
            or _does_segment_request_fit(chunk, reading, asked)):
        return []
    earlier = get_unasked_analysis(analysis) if is_lexical else get_earlier_quote_analysis(chunk, analysis)
    return quote_regions_decision(
        params.segmentation, chunk, earlier,
        params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
        auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params))[0] or []


def is_permanent_script_failure(attempts):
    """A mixed history can still benefit from subdivision."""
    return bool(attempts) and all(
        attempt.get("outcome") == "api_error"
        and attempt.get("permanent")
        for attempt in attempts)


@_reads_copy
def segment_chunk_adaptively(client, model_name, chunk, params,
                             resolution_sink=None, failure_sink=None,
                             attempt_sink=None, quote_analysis=None,
                             quote_decision=None, attempt_observer=None,
                             piece_start=0, blocker_sink=None, lexical_reading=None):
    """Pass 1 with the full safety net: full-chunk attempt, then a
    natural-boundary split whose halves each recurse, and exhaustion-only
    trigram-only near-miss acceptance. Mirrors process_chunk_adaptively but for
    the segment gate. Returns [{type,text}] or [] (book failure). When
    resolution_sink is given, appends exactly one resolution string describing
    how the chunk was handled (clean / adaptive_split / recombination_near_miss /
    near_miss / fail). Only the top-level call should pass a sink; recursive
    part-calls do not, so inner resolutions don't pollute the record.
    A half of a chunk that a lexical run asks about as Auto does also gets its
    `lexical_reading`, the (params, analysis) of that run. What they settle in
    a chunk, they settle in a half (#3244)."""
    quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    if params.segmentation != "llm":
        def decide(params, quote_analysis):
            return quote_regions_decision(
                params.segmentation, chunk,
                quote_analysis,
                params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
                auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params))

        regions, resolution = quote_decision if quote_decision is not None else decide(params, quote_analysis)
        if regions is None and lexical_reading:
            regions, resolution = decide(*lexical_reading)
        if regions is not None:
            _record_resolution(resolution_sink, resolution)
            return regions
    run_params, run_analysis = params, quote_analysis
    params, quote_analysis = get_question_params(chunk, params, quote_analysis)
    near_miss = []
    # A recovered branch contributes history, but none of its rejections
    # blocked the chunk. Only propagate evidence when recovery also fails.
    def exhausted(blockers):
        if not near_miss and (regions := _get_unasked_marks_split(chunk, run_analysis, run_params)):
            _record_resolution(resolution_sink, "quote_continuation_fallback")
            return regions
        recovered = _resolved_near_miss(near_miss, resolution_sink)
        if not recovered:
            if failure_sink is not None:
                failure_sink[:] = [get_blocking_codes(blockers)]
            if blocker_sink is not None:
                blocker_sink.extend(blockers)
        return recovered

    if attempt_sink is None:
        attempt_sink = []
    first_attempt = len(attempt_sink)
    presplit_params, presplit_analysis = lexical_reading or (run_params, run_analysis)
    presplit = should_presplit_segment_chunk(
        chunk, quote_analysis, params,
        run_analysis=presplit_analysis, run_params=presplit_params)
    if presplit:
        entries = []
    else:
        entries = segment_chunk(client, model_name, chunk, params,
                                near_miss_sink=near_miss, piece_start=piece_start,
                                attempt_sink=attempt_sink, quote_analysis=quote_analysis,
                                attempt_observer=attempt_observer)
    if entries:
        _record_resolution(resolution_sink, "clean")
        return entries
    # The marks settled a chunk that only a hint of #2928 sends here. Their split still stands when the model fails.
    # A chunk that is too long for one request is split first.
    if (not presplit and (quote_analysis.get("initial_depth") or quote_analysis.get("final_depth")
            or quote_analysis.get("auto_quote_marks_agree")
            and _does_segment_request_fit(chunk, quote_analysis, params))):
        if regions := _get_marks_split(chunk, quote_analysis, params):
            _record_resolution(resolution_sink, "quote_continuation_fallback")
            return regions
    if near_miss and _has_missing_run(near_miss[0][1]):
        # The model answered but kept dropping a run of source words, and no
        # deterministic recovery applies. Before this check that answer was
        # accepted in one call; splitting it to the 800-character floor could
        # cost dozens more for the same warning (#1921).
        return _resolved_near_miss(near_miss, resolution_sink)
    if is_permanent_script_failure(attempt_sink[first_attempt:]):
        return exhausted(attempt_sink[-1:])
    parts = split_failed_chunk(chunk)
    if not parts:
        return exhausted(attempt_sink[-1:] if len(attempt_sink) > first_attempt else [])
    print(f"  Adaptive split (segment): -> {len(parts[0])} + {len(parts[1])} chars")
    pieces, blockers = [], []
    # Splitting cannot prove a reading the whole chunk could not vouch
    # for. Both halves still get their own model attempts.
    # split_failed_chunk strips the separator and both outside edges.
    # Anchor each half to its own edge, even for identical paragraphs.
    starts, part_analyses = get_split_part_analyses(chunk, parts, quote_analysis, params)

    lexical, lexical_analysis = lexical_reading or (run_params, run_analysis)
    lexical_parts = ([(lexical, reading) for reading in get_split_part_analyses(chunk, parts, lexical_analysis, lexical)[1]]
                     if lexical is not params else [None] * len(parts))
    for part, part_analysis, lexical_part, start in zip(
            parts, part_analyses, lexical_parts, starts, strict=True):
        part_entries = segment_chunk_adaptively(
            client, model_name, part, params, attempt_sink=attempt_sink,
            piece_start=piece_start + start, blocker_sink=blockers, lexical_reading=lexical_part,
            quote_analysis=part_analysis, attempt_observer=attempt_observer)
        if part_entries:
            pieces.append((start, part_analysis, part_entries))
    if len(pieces) != len(parts):
        return exhausted(blockers)
    combined = [row for _, _, rows in pieces for row in rows]
    combined_analysis = (classify_lexical_quote_regions(chunk, quote_analysis)
                         if params.segmentation == "lexical" else quote_analysis)
    combined_quality = validate_segment_for_params(
        chunk, combined, params, quote_analysis=combined_analysis)
    if (not combined_quality["passed"] and get_segment_auto_quote_policy(params) is True
            and all(f["code"] in {"quote_region_misclassified", "crosses_quote_boundary"}
                    for f in combined_quality["findings"])):
        repaired = _repair_split_join(parts, pieces, combined_analysis, combined_quality["findings"])
        if repaired != combined:
            quality = validate_segment_for_params(chunk, repaired, params, quote_analysis=combined_analysis)
            if quality["passed"]:
                combined, combined_quality = repaired, quality
    if not combined_quality["passed"]:
        codes = {f.get("code") for f in combined_quality["findings"]}
        m = combined_quality["metrics"]
        # Both halves passed their own segment gate. A whole-chunk trigram dip when trigram is the ONLY defect is a
        # split-seam artifact, not lost content - accept it if it still clears the
        # trigram-only near-miss floor rather than discarding two good halves.
        # Recall / ratio / cyrillic / duplicate defects are NOT waived (real).
        if is_segment_quality_accepted(combined_quality, allow_near_miss=True):
            if _has_missing_run(combined_quality):
                print(get_missing_run_warning(combined_quality), flush=True)
            print(f"  Adaptive split (segment) recombination accepted: both halves "
                  f"passed, trigram-only near-miss at seam "
                  f"(trigram={m['ordered_trigram_recall']} recall={m['source_token_recall']})")
            _record_resolution(resolution_sink, "recombination_near_miss")
            return combined
        # Diagnostic: log exactly why a recombination was rejected so we can tell
        # trigram-seam brittleness from real content loss / duplication.
        print(f"  Adaptive split (segment) recombination REJECTED: codes={sorted(codes)} "
              f"metrics={m}")
        return exhausted([{"failure_codes": sorted(codes), "stop_reason": "recombination_rejected",
                           "split_seam": {"left_end": piece_start + starts[0] + len(parts[0]),
                                          "right_start": piece_start + starts[1],
                                          "failure_codes": sorted(codes)},
                           "rejection_evidence": get_chunk_rejection_evidence(combined_quality, piece_start)}])
    _record_resolution(resolution_sink, "adaptive_split")
    return combined


def get_blocking_codes(blockers):
    return {code for item in blockers for code in item.get("failure_codes", ()) if code} or {"segment_exhausted"}


def get_segment_stop_reason(blocker):
    reason = blocker.get("stop_reason")
    if reason == "adaptive_split":
        return "split_exhausted"
    if reason:
        return reason
    if blocker.get("outcome") == "api_error":
        return "api_error"
    if "reasoning_overflow" in blocker.get("failure_codes", ()):
        return "reasoning_overflow"
    if blocker.get("finish_reason") == "length":
        return "token_budget_exhausted"
    return "retries_exhausted"


def should_rescue_with_context(failure_codes):
    """Context is not a remedy for omission, truncation, or quote structure."""
    return bool(set(failure_codes or ()) & {"context_required"})


def select_preflight_chunks(source_text, chunk_size):
    """Select distinct first, middle, and dialogue-dense real-book chunks."""
    chunks = split_into_chunks(source_text, max_size=chunk_size)
    if not chunks:
        return []
    selected = [("first", 0)]
    middle = len(chunks) // 2
    if middle:
        selected.append(("middle", middle))
    # Endnote/reference sections often contain more quoted terms than the story
    # itself. They are useful source material, but are not a representative
    # dialogue qualification sample.
    prose_candidates = [i for i, chunk in enumerate(chunks)
                        if chunk.count("←") <= 2]
    dialogue_pool = prose_candidates or list(range(len(chunks)))
    dialogue = max(dialogue_pool, key=lambda i: sum(
        chunks[i].count(mark) for mark in ('"', '“', '”')))
    if dialogue not in {index for _, index in selected}:
        selected.append(("dialogue", dialogue))
    return [(label, index, chunks[index]) for label, index in selected]


# Escalating context windows (chars of surrounding source) tried, in order, as a
# last resort when a chunk exhausts normal retries + adaptive split. Defaults;
# overridable via generation config (context_rescue_windows / _retries).
_CONTEXT_RESCUE_WINDOWS = (2000, 4000, 6000)
_CONTEXT_RESCUE_MAX_RETRIES = 2
_CONTEXT_SEGMENT_USER = (
    "The text between the CONTEXT markers below is surrounding material from the "
    "same book, given ONLY as reference for narrative flow and continuity. DO NOT "
    "convert it and DO NOT include any of it in your output.\n\n"
    "=== CONTEXT BEFORE (reference only) ===\n{before}\n=== END CONTEXT ===\n\n"
    "=== CONTEXT AFTER (reference only) ===\n{after}\n=== END CONTEXT ===\n\n"
    "Now convert ONLY the SOURCE TEXT below into the JSON array of "
    '{{"type","text"}} units. Your output must cover exactly the SOURCE TEXT and '
    "nothing from the context.\n\nSOURCE TEXT:\n{chunk}"
)


def get_context_rescue_windows(windows=None):
    """Return positive source-context widths; only None selects defaults."""
    if windows is None:
        return _CONTEXT_RESCUE_WINDOWS
    if (not isinstance(windows, (list, tuple)) or not windows
            or any(isinstance(window, bool) or not isinstance(window, int)
                   or window < 1 for window in windows)):
        raise ValueError("context rescue windows must be a nonempty list of positive integers")
    return tuple(windows)


def get_context_rescue_settings(generation):
    """Resolve configured widths while retaining the legacy default identity."""
    windows = generation.get("context_rescue_windows")
    return (get_context_rescue_windows(windows) if windows is not None else None,
            generation.get("context_rescue_retries"))
MIXED_QUOTE_CUT_PLAN = 'auto_quote_roles_bounded_splits'
GROUNDED_QUOTE_CUT_PLAN = 'grounded_quote_roles_bounded_splits'
ATTACHED_QUOTE_CUT_PLAN = 'attached_quote_roles_bounded_splits'
GOVERNING_QUOTE_CUT_PLAN = 'governing_quote_roles_bounded_splits'
CLAUSE_QUOTE_CUT_PLAN = 'clause_quote_roles_bounded_splits'
READING_QUOTE_CUT_PLAN = 'reading_quote_roles_bounded_splits'
BOUND_QUOTE_CUT_PLAN = 'bound_quote_roles_bounded_splits'
READER_EVENT_QUOTE_CUT_PLAN = 'reader_event_quote_roles_bounded_splits'
ADJACENT_QUOTE_CUT_PLAN = 'adjacent_clause_quote_roles_bounded_splits'
REFERENCE_QUOTE_CUT_PLAN = 'grounded_reference_quote_roles_bounded_splits'
SCOPED_QUOTE_CUT_PLAN = 'scoped_reference_quote_roles_bounded_splits'
CONTEXT_QUOTE_CUT_PLAN = 'context_reference_quote_roles_bounded_splits'
UTTERANCE_QUOTE_CUT_PLAN = 'utterance_source_quote_roles_bounded_splits'
DEVICE_QUOTE_CUT_PLAN = 'grounded_device_quote_roles_bounded_splits'
EVENT_QUOTE_CUT_PLAN = 'device_event_quote_roles_bounded_splits'
TIME_QUOTE_CUT_PLAN = 'event_time_quote_roles_bounded_splits'
ASSERTION_QUOTE_CUT_PLAN = 'assertion_time_quote_roles_bounded_splits'
MAIN_CLAUSE_QUOTE_CUT_PLAN = 'main_clause_quote_roles_bounded_splits'
ASIDE_SPAN_QUOTE_CUT_PLAN = 'aside_span_quote_roles_bounded_splits'
ORDERED_ASIDE_QUOTE_CUT_PLAN = 'ordered_aside_quote_roles_bounded_splits'
HOST_PREDICATE_QUOTE_CUT_PLAN = 'host_predicate_quote_roles_bounded_splits'
QUALIFIED_PREDICATE_QUOTE_CUT_PLAN = 'qualified_predicate_quote_roles_bounded_splits'
ATTACHED_QUALIFIER_QUOTE_CUT_PLAN = 'attached_qualifier_quote_roles_bounded_splits'
TIMED_QUALIFIER_QUOTE_CUT_PLAN = 'timed_qualifier_quote_roles_bounded_splits'
MATRIX_REPORT_QUOTE_CUT_PLAN = 'matrix_report_quote_roles_bounded_splits'
REPORT_SUBJECT_QUOTE_CUT_PLAN = 'report_subject_quote_roles_bounded_splits'
# #2625: report_subject_v1's grammar, accepted only where a dependency parse
# picks the same matrix report verb. The parser versions are saved beside it.
PREVIOUS_AUTO_CUT_PLAN = 'parse_agreement_quote_roles_bounded_splits'
SPEECH_AUTO_CUT_PLAN = 'speech_parse_agreement_quote_roles_bounded_splits'
OPEN_SPEECH_AUTO_CUT_PLAN = 'open_speech_parse_agreement_quote_roles_bounded_splits'
AUTO_QUOTE_CUT_PLAN = 'note_open_speech_parse_agreement_quote_roles_bounded_splits'
TAIL_AUTO_CUT_PLAN = 'tail_parse_agreement_quote_roles_bounded_splits'
BINARY_TAIL_AUTO_CUT_PLAN = 'binary_tail_parse_agreement_quote_roles_bounded_splits'
PREVIOUS_CONTEXT_AUTO_PLAN = 'context_binary_tail_parse_agreement_quote_roles_bounded_splits'
SPEECH_CONTEXT_AUTO_PLAN = 'speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
OPEN_SPEECH_CONTEXT_AUTO_PLAN = 'open_speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
CONTEXT_BINARY_AUTO_CUT_PLAN = 'note_open_speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
# Native CLI without cut relocation still needs a durable segmentation policy.
GROUNDED_NATIVE_QUOTE_PLAN = 'grounded_quote_roles_original_cuts'
ATTACHED_NATIVE_QUOTE_PLAN = 'attached_quote_roles_original_cuts'
GOVERNING_NATIVE_QUOTE_PLAN = 'governing_quote_roles_original_cuts'
CLAUSE_NATIVE_QUOTE_PLAN = 'clause_quote_roles_original_cuts'
READING_NATIVE_QUOTE_PLAN = 'reading_quote_roles_original_cuts'
BOUND_NATIVE_QUOTE_PLAN = 'bound_quote_roles_original_cuts'
READER_EVENT_NATIVE_QUOTE_PLAN = 'reader_event_quote_roles_original_cuts'
ADJACENT_NATIVE_QUOTE_PLAN = 'adjacent_clause_quote_roles_original_cuts'
REFERENCE_NATIVE_QUOTE_PLAN = 'grounded_reference_quote_roles_original_cuts'
SCOPED_NATIVE_QUOTE_PLAN = 'scoped_reference_quote_roles_original_cuts'
CONTEXT_NATIVE_QUOTE_PLAN = 'context_reference_quote_roles_original_cuts'
UTTERANCE_NATIVE_QUOTE_PLAN = 'utterance_source_quote_roles_original_cuts'
DEVICE_NATIVE_QUOTE_PLAN = 'grounded_device_quote_roles_original_cuts'
EVENT_NATIVE_QUOTE_PLAN = 'device_event_quote_roles_original_cuts'
TIME_NATIVE_QUOTE_PLAN = 'event_time_quote_roles_original_cuts'
ASSERTION_NATIVE_QUOTE_PLAN = 'assertion_time_quote_roles_original_cuts'
MAIN_CLAUSE_NATIVE_QUOTE_PLAN = 'main_clause_quote_roles_original_cuts'
ASIDE_SPAN_NATIVE_QUOTE_PLAN = 'aside_span_quote_roles_original_cuts'
ORDERED_ASIDE_NATIVE_QUOTE_PLAN = 'ordered_aside_quote_roles_original_cuts'
HOST_PREDICATE_NATIVE_QUOTE_PLAN = 'host_predicate_quote_roles_original_cuts'
QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN = 'qualified_predicate_quote_roles_original_cuts'
ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN = 'attached_qualifier_quote_roles_original_cuts'
TIMED_QUALIFIER_NATIVE_QUOTE_PLAN = 'timed_qualifier_quote_roles_original_cuts'
MATRIX_REPORT_NATIVE_QUOTE_PLAN = 'matrix_report_quote_roles_original_cuts'
REPORT_SUBJECT_NATIVE_QUOTE_PLAN = 'report_subject_quote_roles_original_cuts'
PARSE_AGREEMENT_NATIVE_QUOTE_PLAN = 'parse_agreement_quote_roles_original_cuts'
PREVIOUS_NATIVE_AUTO_PLAN = 'context_parse_agreement_quote_roles_original_cuts'
SPEECH_NATIVE_AUTO_PLAN = 'speech_context_parse_agreement_quote_roles_original_cuts'
NATIVE_AUTO_QUOTE_PLAN = 'note_open_speech_context_parse_agreement_quote_roles_original_cuts'
# These count the Auto quoted-words prompt note (~119 tokens) and extend
# own-marks repeated-ending accounting to large and native plans (#4588).
NOTE_BUDGET_CUT_PLANS = (AUTO_QUOTE_CUT_PLAN, CONTEXT_BINARY_AUTO_CUT_PLAN, NATIVE_AUTO_QUOTE_PLAN)
# These count a speech that an earlier paragraph leaves open (#4580). SPEECH_AUTO_CUT_PLAN and SPEECH_CONTEXT_AUTO_PLAN
# do not, so a run saved under them keeps its cuts.
OPEN_SPEECH_CUT_PLANS = (AUTO_QUOTE_CUT_PLAN, CONTEXT_BINARY_AUTO_CUT_PLAN)
_PREVIOUS_OPEN_SPEECH_CUT_PLANS = (OPEN_SPEECH_AUTO_CUT_PLAN, OPEN_SPEECH_CONTEXT_AUTO_PLAN)
SPEECH_CUT_PLANS = (AUTO_QUOTE_CUT_PLAN, CONTEXT_BINARY_AUTO_CUT_PLAN,
                    OPEN_SPEECH_AUTO_CUT_PLAN, OPEN_SPEECH_CONTEXT_AUTO_PLAN,
                    SPEECH_AUTO_CUT_PLAN, SPEECH_CONTEXT_AUTO_PLAN,
                    NATIVE_AUTO_QUOTE_PLAN, SPEECH_NATIVE_AUTO_PLAN)


def get_auto_quote_policy(plan):
    """Return the Auto classifier used when this layout was issued."""
    if plan == MIXED_QUOTE_CUT_PLAN:
        return LEGACY_AUTO_QUOTE_ROLES
    if plan in (GROUNDED_QUOTE_CUT_PLAN, GROUNDED_NATIVE_QUOTE_PLAN):
        return GROUNDED_AUTO_QUOTE_ROLES
    if plan in (ATTACHED_QUOTE_CUT_PLAN, ATTACHED_NATIVE_QUOTE_PLAN):
        return ATTACHED_AUTO_QUOTE_ROLES
    if plan in (GOVERNING_QUOTE_CUT_PLAN, GOVERNING_NATIVE_QUOTE_PLAN):
        return GOVERNING_AUTO_QUOTE_ROLES
    if plan in (CLAUSE_QUOTE_CUT_PLAN, CLAUSE_NATIVE_QUOTE_PLAN):
        return CLAUSE_AUTO_QUOTE_ROLES
    if plan in (READING_QUOTE_CUT_PLAN, READING_NATIVE_QUOTE_PLAN):
        return READING_AUTO_QUOTE_ROLES
    if plan in (BOUND_QUOTE_CUT_PLAN, BOUND_NATIVE_QUOTE_PLAN):
        return BOUND_AUTO_QUOTE_ROLES
    if plan in (READER_EVENT_QUOTE_CUT_PLAN, READER_EVENT_NATIVE_QUOTE_PLAN):
        return READER_EVENT_AUTO_QUOTE_ROLES
    if plan in (ADJACENT_QUOTE_CUT_PLAN, ADJACENT_NATIVE_QUOTE_PLAN):
        return ADJACENT_AUTO_QUOTE_ROLES
    if plan in (REFERENCE_QUOTE_CUT_PLAN, REFERENCE_NATIVE_QUOTE_PLAN):
        return REFERENCE_AUTO_QUOTE_ROLES
    if plan in (SCOPED_QUOTE_CUT_PLAN, SCOPED_NATIVE_QUOTE_PLAN):
        return SCOPED_AUTO_QUOTE_ROLES
    if plan in (CONTEXT_QUOTE_CUT_PLAN, CONTEXT_NATIVE_QUOTE_PLAN):
        return CONTEXT_AUTO_QUOTE_ROLES
    if plan in (DEVICE_QUOTE_CUT_PLAN, DEVICE_NATIVE_QUOTE_PLAN):
        return DEVICE_AUTO_QUOTE_ROLES
    if plan in (MATRIX_REPORT_QUOTE_CUT_PLAN, MATRIX_REPORT_NATIVE_QUOTE_PLAN):
        return MATRIX_REPORT_AUTO_QUOTE_ROLES
    if plan in (REPORT_SUBJECT_QUOTE_CUT_PLAN, REPORT_SUBJECT_NATIVE_QUOTE_PLAN):
        return REPORT_SUBJECT_AUTO_QUOTE_ROLES
    if plan in (TIMED_QUALIFIER_QUOTE_CUT_PLAN, TIMED_QUALIFIER_NATIVE_QUOTE_PLAN):
        return TIMED_QUALIFIER_AUTO_QUOTE_ROLES
    if plan in (ATTACHED_QUALIFIER_QUOTE_CUT_PLAN, ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN):
        return ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES
    if plan in (QUALIFIED_PREDICATE_QUOTE_CUT_PLAN, QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN):
        return QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES
    if plan in (HOST_PREDICATE_QUOTE_CUT_PLAN, HOST_PREDICATE_NATIVE_QUOTE_PLAN):
        return HOST_PREDICATE_AUTO_QUOTE_ROLES
    if plan in (ORDERED_ASIDE_QUOTE_CUT_PLAN, ORDERED_ASIDE_NATIVE_QUOTE_PLAN):
        return ORDERED_ASIDE_AUTO_QUOTE_ROLES
    if plan in (ASIDE_SPAN_QUOTE_CUT_PLAN, ASIDE_SPAN_NATIVE_QUOTE_PLAN):
        return ASIDE_SPAN_AUTO_QUOTE_ROLES
    if plan in (MAIN_CLAUSE_QUOTE_CUT_PLAN, MAIN_CLAUSE_NATIVE_QUOTE_PLAN):
        return MAIN_CLAUSE_AUTO_QUOTE_ROLES
    if plan in (ASSERTION_QUOTE_CUT_PLAN, ASSERTION_NATIVE_QUOTE_PLAN):
        return ASSERTION_AUTO_QUOTE_ROLES
    if plan in (TIME_QUOTE_CUT_PLAN, TIME_NATIVE_QUOTE_PLAN):
        return TIME_AUTO_QUOTE_ROLES
    if plan in (EVENT_QUOTE_CUT_PLAN, EVENT_NATIVE_QUOTE_PLAN):
        return EVENT_AUTO_QUOTE_ROLES
    if plan in (UTTERANCE_QUOTE_CUT_PLAN, UTTERANCE_NATIVE_QUOTE_PLAN):
        return UTTERANCE_AUTO_QUOTE_ROLES
    return plan is True or plan in SPEECH_CUT_PLANS or plan in (
        PREVIOUS_AUTO_CUT_PLAN, PREVIOUS_CONTEXT_AUTO_PLAN, PREVIOUS_NATIVE_AUTO_PLAN,
        TAIL_AUTO_CUT_PLAN, BINARY_TAIL_AUTO_CUT_PLAN, PARSE_AGREEMENT_NATIVE_QUOTE_PLAN)


# Short lines such as "Yes." recur in both context and chunk. A match
# on a line that short is not evidence of context bleed.
_CONTEXT_BLEED_MIN_CHARS = 40


def get_context_bleed_entry_number(entries, chunk, before, after):
    """-> the 1-based number of the first entry that leaked from the context, or None."""
    chunk_norm = normalize_text(chunk)
    context_norm = normalize_text((before or "") + " " + (after or ""))
    if not context_norm:
        return None
    context_tokens = context_norm.split()
    chunk_tokens = chunk_norm.split()
    chunk_spans = {tuple(chunk_tokens[i:i + 8])
                   for i in range(max(0, len(chunk_tokens) - 7))}
    context_spans = {tuple(context_tokens[i:i + 8])
                     for i in range(max(0, len(context_tokens) - 7))}
    for number, entry in enumerate(entries, 1):
        text_norm = normalize_text(str((entry or {}).get("text") or "")
                                   if isinstance(entry, dict) else "")
        if (len(text_norm) >= _CONTEXT_BLEED_MIN_CHARS
                and text_norm in context_norm and text_norm not in chunk_norm):
            return number
        entry_tokens = text_norm.split()
        entry_spans = {tuple(entry_tokens[i:i + 8])
                       for i in range(max(0, len(entry_tokens) - 7))}
        if (entry_spans & context_spans) - chunk_spans:
            return number
    return None


def _validate_segment_with_context(chunk, entries, params, quote_analysis, before, after):
    report = validate_segment_for_params(
        chunk, entries, params, quote_analysis=quote_analysis)
    if not before and not after:
        return report
    leaked = get_context_bleed_entry_number(entries, chunk, before, after)
    if leaked is not None:
        from pass_quality import get_segment_finding_evidence
        finding = {"code": "context_bleed",
                   "message": "An entry reproduced reference-context text absent from the target chunk."}
        report = dict(report)
        report["passed"] = False
        report["findings"] = list(report["findings"]) + [finding]
        # The row is named only in the log: the finding the model sees is unchanged.
        report["rejection_evidence"] = [
            *report.get("rejection_evidence", []),
            get_segment_finding_evidence(chunk, entries, {**finding, "entry_number": leaked})]
    return report


@_reads_copy
def segment_chunk_with_context(client, model_name, chunk, before, after, params,
                               max_retries=2, near_miss_sink=None,
                               quote_analysis=None, attempt_observer=None):
    """Last-resort pass-1 retry: give the model surrounding SOURCE text (before /
    after the failing chunk, reference-only) for narrative flow, but validate that
    the output still covers ONLY the target chunk. Captures a trigram-only
    near-miss into near_miss_sink like the normal segment path. Returns
    [{type,text}] or []."""
    marks = quote_analysis.get("marks")
    payload_text = marks.text if marks else chunk
    sys_prompt, _ = get_segment_request_prompts(
        params, chunk=chunk, quote_analysis=quote_analysis, payload_text=payload_text)
    user_prompt = _get_rescue_user_prompt(payload_text, before, after)

    def validate(entries):
        # Fidelity gate PLUS a context-bleed guard: a target-correct output that
        # also pastes a reference-context sentence can otherwise pass recall /
        # trigram / ratio (the leaked sentence adds output but doesn't drop source
        # recall), so reject clear context-only entries as a validation failure.
        lexical_analysis = (classify_lexical_quote_regions(
            chunk, quote_analysis)
            if params.segmentation == "lexical" else quote_analysis)
        return _validate_segment_with_context(chunk, entries, params, lexical_analysis, before, after)

    return _call_segment(client, model_name, chunk, sys_prompt, user_prompt,
                         params, "SEGMENT+CTX", max_retries, near_miss_sink,
                         validate=validate, attempt_observer=attempt_observer,
                         quote_analysis=quote_analysis)


def _tail_join(parts, limit):
    """Join just enough trailing parts to cover `limit` chars from the end,
    instead of materializing the whole list (finding #9). The result may slightly
    exceed limit (the boundary part isn't cut); callers slice [-window:]."""
    acc, total = [], 0
    for part in reversed(parts):
        acc.append(part)
        total += len(part)
        if total >= limit:
            break
    return "".join(reversed(acc))


def _head_join(parts, limit):
    """Join just enough leading parts to cover `limit` chars from the start."""
    acc, total = [], 0
    for part in parts:
        acc.append(part)
        total += len(part)
        if total >= limit:
            break
    return "".join(acc)


def _iter_rescue_contexts(chunks, index, context_windows):
    windows = get_context_rescue_windows(context_windows)
    max_window = max(windows)
    before_all = _tail_join(chunks[:index], max_window)
    after_all = _head_join(chunks[index + 1:], max_window)
    for window in windows:
        yield before_all[-window:], after_all[:window]


def _get_rescue_user_prompt(chunk, before, after):
    return _CONTEXT_SEGMENT_USER.format(before=before or "(start of book)",
                                        after=after or "(end of book)", chunk=chunk)


def _get_rescue_request_budget(chunk, system_chars, user_prompt, params, reserve=512, *,
                               saved_estimate=False, count_unspaced_scripts=True):
    """Return the preflight row for an admissible rescue window, or None."""
    prompt = (system_chars + len(user_prompt) + 2) // 3
    if params.max_input_tokens and prompt > params.max_input_tokens:
        return None
    visible = resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk,
                                         count_unspaced_scripts=count_unspaced_scripts)
    allowance = max(0, params.reasoning_allowance or 0) if saved_estimate else get_initial_reasoning_allowance(params)
    completion = min(int(params.max_tokens), visible) + allowance
    total = prompt + completion + reserve
    if params.context_length and total > params.context_length:
        return None
    return {"stage": "segment_context_rescue", "prompt_tokens": prompt,
            "predicted_completion_tokens": completion, "predicted_total_tokens": total}


def _iter_layout_rescue_windows(chunks, index, segment_system, params, context_windows=None):
    """Score the same candidate windows as the original binary planner.

    Changing this ranking changes chunk digests, even for saved work. It
    never authorizes a request. Preflight and dispatch budget the real prompt.
    """
    chunk = chunks[index]
    overhead = len(segment_system) + len(_CONTEXT_SEGMENT_USER)
    for before, after in _iter_rescue_contexts(chunks, index, context_windows):
        prompt = math.ceil((overhead + len(chunk) + len(before) + len(after)) / 3)
        if params.max_input_tokens and prompt > params.max_input_tokens:
            continue
        if prompt + math.ceil(len(chunk) / 3 * 1.5) + 64 <= params.context_length:
            yield _CONTEXT_SEGMENT_USER.format(before=before, after=after, chunk=chunk)


def _iter_planned_rescue_requests(chunks, index, segment_system, params, context_windows=None, *, reserve=512):
    chunk = chunks[index]
    for before, after in _iter_rescue_contexts(chunks, index, context_windows):
        user = _get_rescue_user_prompt(chunk, before, after)
        budget = _get_rescue_request_budget(chunk, len(segment_system), user, params, reserve)
        if budget is not None:
            yield budget


def _rescue_prompt_fits(chunk, before, after, overhead_chars, params):
    system_chars = overhead_chars - len(_CONTEXT_SEGMENT_USER)
    user = _get_rescue_user_prompt(chunk, before, after)
    return _get_rescue_request_budget(chunk, system_chars, user, params) is not None


def rescue_chunk_with_context(client, model_name, chunks, index, params,
                              resolution_sink=None, windows=None, max_retries=None,
                              quote_analysis=None, attempt_observer=None):
    """When chunk `index` fails normal segmentation, retry it with escalating
    surrounding-source context. Accepts a clean pass, else the best trigram-only
    near-miss any window produced. Returns entries or []. When resolution_sink is
    given, appends the resolution (context_rescue:<window> /
    context_rescue_near_miss / fail). Windows whose prompt would exceed the
    model's context budget are skipped (finding #4). `windows` and `max_retries`
    default to the module constants when None (finding #12: config-tunable)."""
    windows = get_context_rescue_windows(windows)
    if max_retries is None:
        max_retries = _CONTEXT_RESCUE_MAX_RETRIES
    chunk = chunks[index]
    params, quote_analysis = get_question_params(chunk, params, quote_analysis)
    contexts = _iter_rescue_contexts(chunks, index, windows)
    best_near_miss = []  # holds the single best [(entries, quality)] seen so far
    for window, (before, after) in zip(windows, contexts, strict=True):
        request_params = ensure_run_request_params(client, params)
        sys_prompt, _ = get_segment_request_prompts(request_params, chunk=chunk, quote_analysis=quote_analysis)
        overhead_chars = len(sys_prompt) + len(_CONTEXT_SEGMENT_USER)
        if not _rescue_prompt_fits(chunk, before, after, overhead_chars, request_params):
            print(f"  context rescue {window}-char window skipped "
                  "(prompt would exceed context budget)")
            continue
        near_miss = []
        seg = segment_chunk_with_context(
            client, model_name, chunks[index],
            before, after, request_params, max_retries=max_retries, near_miss_sink=near_miss,
            quote_analysis=quote_analysis, attempt_observer=attempt_observer)
        if seg:
            print(f"  chunk {index + 1}/{len(chunks)} rescued with "
                  f"{window}-char surrounding context (clean pass)")
            _record_resolution(resolution_sink, f"context_rescue:{window}")
            return seg
        if near_miss and is_segment_near_miss(near_miss[0][1]):
            trig = near_miss[0][1]["metrics"]["ordered_trigram_recall"]
            best = (best_near_miss[0][1]["metrics"]["ordered_trigram_recall"]
                    if best_near_miss else -1.0)
            if trig > best:
                best_near_miss = near_miss
            print(f"  context rescue at {window} chars: trigram-only near-miss "
                  f"{trig} captured; escalating")
        else:
            print(f"  context rescue at {window} chars did not pass; escalating")
    if best_near_miss:
        entries, quality = best_near_miss[0]
        print(f"  chunk {index + 1}/{len(chunks)} rescued with context as "
              f"trigram-only near-miss "
              f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
        _record_resolution(resolution_sink, "context_rescue_near_miss")
        return entries
    _record_resolution(resolution_sink, "fail")
    return []
