"""Compact Pass 1 (#744): numbered source units in, [{n, type}] labels out.

Opt-in (`pass1_format: "compact"`, default "ordinary"). This is the configuration
the #744 campaign evaluated (experiment branch exp/compact-pass1-20261004,
`make_compact_segmenter`): chunks the quote parser settles are untouched; every
other chunk gets ONE compact request at the Pass 1 temperature, its labels are
rebuilt into ordinary {type, text} entries, and the shipped segment gate must
accept them. Any problem returns [] so the caller falls back to the ordinary
Pass 1 path for that chunk - nothing is defaulted silently.

The source splitting, label parsing and reconstruction retain the evaluated
behavior. Experimental presets can replace instructions while code inserts the
complete numbered source units. Requests go through generate_script.call_llm_for_entries
(Rule 15: one call path - logging, budgets, attempt telemetry, transports).
"""
from sieg_chunk_analysis import as_chunk_analysis
import json
import math
import re
from dataclasses import replace

from bracket_roles import (SYSTEM_SPEAKER, get_model_system_prompt, is_model_system_allowed,
                           is_model_system_row, is_segment_type_allowed)

# The evaluated harness capped compact output at 4,096 tokens; a label per
# unit needs far less, so the cap only stops a runaway reply.
COMPACT_MAX_TOKENS = 4096

COMPACT_SYSTEM = (
    "You label sentences of a book for a TTS system. Output ONLY a valid JSON array, no markdown, no explanation.\n"
    "Each input line is `N<number>: <text>`. For EVERY line return {\"n\": <number>, \"type\": \"SPOKEN\" or \"NARRATOR\"}.\n"
    "- SPOKEN: quoted dialogue, quoted thought, or mimicked speech inside quotation marks "
    "(words a character says aloud, thinks in quotes, or repeats in imitation of someone else).\n"
    "- NARRATOR: everything else (description, action, unquoted thought, attribution such as 'he said').\n"
    "A line that mixes both: label it by the larger share of its words. Return one element per line, in order, no text.")


def split_units(chunk):
    """Chunk -> ordered units: paragraph breaks always cut; a sentence end cuts only outside a quote
    (including the sentence end that sits just inside a closing quote mark). Quote marks stay in the unit text."""
    terminators, closers = ".!?\u2026", "\u201d\"\u2019')]"
    units = []
    for para in re.split(r"\n\s*\n", chunk):
        para = para.strip()
        if not para:
            continue
        depth, start = 0, 0
        for i, ch in enumerate(para):
            if ch == "\u201c":
                depth += 1
            elif ch == "\u201d":
                depth = max(0, depth - 1)
            elif ch == '"':
                depth = 0 if depth else 1
            nxt = para[i + 1] if i + 1 < len(para) else ""
            ends_sentence = depth == 0 and nxt.isspace() and (
                ch in terminators or (ch in closers and i > 0 and para[i - 1] in terminators + closers))
            if ends_sentence:
                unit = para[start:i + 1].strip()
                if unit:
                    units.append(unit)
                start = i + 1
        tail = para[start:].strip()
        if tail:
            units.append(tail)
    return units


def get_compact_units(chunk, analysis):
    """Give each recognized angle line a label and keep attribute quotes literal."""
    lines = as_chunk_analysis(analysis).html_lines if analysis else None
    if not lines:
        return split_units(chunk), set()
    units, tags = [], set()
    cursor = 0
    for start in lines:
        units.extend(split_units(chunk[cursor:start]))
        end = chunk.find("\n", start)
        cursor = len(chunk) if end < 0 else end
        tag = chunk[start:cursor].strip()
        units.append(tag)
        tags.add(tag)
    units.extend(split_units(chunk[cursor:]))
    return units, tags


def norm(t):
    return re.sub(r"\W+", "", t or "").lower()


COMPACT_USER_TEMPLATE = "Label every line.\n\n{units}"


def build_compact_prompt(units, system_prompt=None, user_prompt_template=None, *, chunk=None, quote_analysis=None, params=None):
    body = "\n".join(f"N{i}: {u}" for i, u in enumerate(units, 1))
    system = system_prompt if system_prompt is not None else COMPACT_SYSTEM
    if chunk is not None and quote_analysis and (hints := as_chunk_analysis(quote_analysis).html_hints):
        from bracket_roles import get_html_hint_prompt
        # Compact labels number the units, not the physical source lines.
        cursor, numbers = 0, []
        for number, unit in enumerate(units, 1):
            start = chunk.index(unit, cursor)
            cursor = start + len(unit)
            if chunk.count("\n", 0, start) + 1 in hints:
                numbers.append(number)
        system += get_html_hint_prompt(numbers)
    return (system + get_model_system_prompt(params),
            (user_prompt_template if user_prompt_template is not None else COMPACT_USER_TEMPLATE).format(units=body))


_MAX_JSON_DEPTH = 64


def _reject_json_constant(token):
    raise ValueError(f"non-standard JSON constant: {token}")


def _parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float: {token}")
    return value


def _load_unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _exceeds_json_depth(text, max_depth=_MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > max_depth:
                return True
        elif ch in "]}":
            depth = max(0, depth - 1)
    return False


def parse_compact(content, count, *, params=None):
    """-> (types list of length count with None for missing, problems). Tolerant of think blocks and fences."""
    types, problems = [None] * count, []
    if not isinstance(content, str):
        return types, ["no_json_array"]
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return types, ["no_json_array"]
    payload = text[start:end + 1]
    if _exceeds_json_depth(payload):
        return types, ["bad_json"]
    try:
        rows = json.loads(
            payload,
            parse_float=_parse_finite_float,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_load_unique_object,
        )
    except (ValueError, RecursionError):
        return types, ["bad_json"]
    model_system = is_model_system_allowed(params)
    for row in rows:
        if not isinstance(row, dict):
            problems.append("bad_row"); continue
        n = row.get("n")
        raw_type = row.get("type")
        if type(n) is not int or not isinstance(raw_type, str):
            problems.append("bad_row"); continue
        t = raw_type.upper() if raw_type.isascii() else ""
        if not is_segment_type_allowed(t, model_system=model_system) or not 1 <= n <= count:
            problems.append("bad_label_or_n"); continue
        if types[n - 1] is not None:
            problems.append("duplicate_n"); continue
        types[n - 1] = t
    if any(t is None for t in types):
        problems.append("missing_units")
    return types, problems


def entries_from_labels(units, types, analyze):
    """Model labels per unit -> [{type,text}] with quote delimiters removed, like the shipped Pass 1 output.
    A unit that mixes quoted and unquoted words keeps the quote parser's own regions (the model gave one label for two kinds of text)."""
    entries = []
    for unit, label in zip(units, types, strict=True):
        regions = as_chunk_analysis(analyze(unit)).region_rows()
        if not regions:
            entries.append({"type": label, "text": unit.strip()})
        elif len({r["type"] for r in regions}) > 1:
            entries.extend({"type": label if label == SYSTEM_SPEAKER else r["type"], "text": r["text"]}
                           for r in regions)
        else:
            entries.append({"type": label, "text": " ".join(r["text"] for r in regions)})
    merged = []
    for e in entries:
        if merged and merged[-1]["type"] == e["type"] == "NARRATOR":
            merged[-1]["text"] += " " + e["text"]
        else:
            merged.append(e)
    return merged


def get_compact_entries(rows, units, analyze, *, params=None):
    """Model rows -> {entries, unresolved}, for call_llm_for_entries' transform hook.
    Re-checks the rows with the evaluated parse_compact so the accept/reject
    rules are exactly the experiment's."""
    if not isinstance(rows, list):
        return {"entries": [], "unresolved": ["bad_json"]}
    try:
        serialized = json.dumps(rows, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return {"entries": [], "unresolved": ["bad_json"]}
    types, problems = parse_compact(serialized, len(units), params=params)
    if problems:
        return {"entries": [], "unresolved": problems}
    return {"entries": entries_from_labels(units, types, analyze), "unresolved": []}


def get_compact_gate_analysis(analysis, params):
    """Return the compact reading shared by live replies and saved checkpoints.

    New replies also have to respect tagged single quotes. Older runs could
    save those as narration (#4419). `params` can be a mapping."""
    from three_pass_generate import get_segment_auto_quote_policy
    analysis = as_chunk_analysis(analysis)
    return analysis if (get_segment_auto_quote_policy(params) or analysis.html_lines
                        or analysis.initial_depth or analysis.unverified_carried_ranges) else None


def validate_compact_entries(chunk, entries, params, quote_analysis):
    """Check a compact reply with the same readings at save and resume."""
    from pass_quality import classify_lexical_quote_regions, get_system_mask_views, get_system_quote_analysis
    import three_pass_generate as TPG

    tagged_analysis = (classify_lexical_quote_regions(chunk, quote_analysis)
                       if params.segmentation == "lexical" else quote_analysis)
    gate_analysis = get_compact_gate_analysis(tagged_analysis, params)

    quality = TPG.validate_segment_for_params(chunk, entries, params, quote_analysis=gate_analysis)
    # Keep the compact check first. Some mixed-quote splits pass the
    # full-text gate but cannot resume as compact replies (#4419).
    if quality["passed"] and gate_analysis is None:
        allow_system = is_model_system_allowed(params)
        check_analysis = (
            get_system_quote_analysis(chunk, entries, tagged_analysis, auto_quote_roles=False)
            if allow_system and any(is_model_system_row(row, True) for row in entries)
            else tagged_analysis
        )
        if any(
            (allow_system and (view.tagged_single_regions or view.tagged_single_speech))
            or (params.segmentation == "lexical" and view.lexical_dash_singles)
            or any(mark in (view.system_masked_source or chunk) for mark in ("«", "»"))
            for view in get_system_mask_views(check_analysis)
        ):
            return TPG.validate_segment_for_params(chunk, entries, params, quote_analysis=check_analysis)
    return quality


def segment_chunk_compact(client, model_name, chunk, params, attempt_sink=None, *, quote_analysis=None):
    """One compact attempt over a chunk the quote parser did not settle.

    Returns accepted [{type, text}] entries, or [] so the caller falls back to
    the ordinary path. Single attempt (max_retries=0), as evaluated."""
    from generate_script import call_llm_for_entries
    from pass_quality import analyze_outer_quote_regions
    from sylphiette_segment_step import get_question_params
    import three_pass_generate as TPG

    params, quote_analysis = get_question_params(chunk, params, TPG.get_segment_analysis(chunk, params, quote_analysis))
    units, tags = get_compact_units(chunk, quote_analysis)
    if not units:
        return []
    sys_prompt, user_prompt = build_compact_prompt(
        units, getattr(params, "compact_system_prompt", None),
        getattr(params, "compact_user_prompt_template", None), chunk=chunk, quote_analysis=quote_analysis, params=params)
    ceiling = TPG.resolve_completion_ceiling(
        max(1, len(chunk.split())), params, reasoning_allowance=params.reasoning_allowance)
    cap = min(params.max_tokens, ceiling, COMPACT_MAX_TOKENS)
    bounded = replace(
        params, max_tokens=cap, hard_max_tokens=min(params.hard_max_tokens, cap),
        request_output_ceiling=min(params.request_output_ceiling or cap, cap),
        temperature=(params.segment_temperature
                     if params.segment_temperature is not None else params.temperature))

    def observe(attempt):
        attempt["pass"] = "segment_compact"
        if attempt_sink is not None:
            attempt_sink.append(attempt)

    def analyze_unit(unit):
        if unit in tags:
            return {"regions": []}
        return analyze_outer_quote_regions(unit)

    return call_llm_for_entries(
        client, model_name, sys_prompt, TPG.get_segment_user_prompt(user_prompt, quote_analysis), bounded,
        log_name="llm_responses.log", label="SEGMENT_COMPACT", max_retries=0,
        transform_entries=lambda rows: get_compact_entries(rows, units, analyze_unit, params=params),
        validate_entries=lambda entries: validate_compact_entries(chunk, entries, params, quote_analysis),
        attempt_observer=observe, segment_piece=(0, len(chunk))) or []
