"""JSON reply parsing, depth guards, and salvage helpers extracted from generate_script."""

import itertools
import json
import re
from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, check_json_depth
from silent_word_characters import remove_silent_word_characters
from utils import extract_balanced

class AdjacentArrayOverlapError(ValueError):
    """Adjacent LLM arrays repeat source words at their boundary."""


def _get_boundary_overlap(left_entries, right_entries, minimum_words=3):
    """Return the longest normalized suffix/prefix overlap between two arrays."""
    if (not left_entries or not right_entries
            or not isinstance(left_entries[-1], dict)
            or not isinstance(right_entries[0], dict)):
        return []
    left_text = remove_silent_word_characters(
        str(left_entries[-1].get("text") or ""))
    right_text = remove_silent_word_characters(
        str(right_entries[0].get("text") or ""))
    left_words = re.findall(r"\w+", left_text.casefold(), re.UNICODE)
    right_words = re.findall(r"\w+", right_text.casefold(), re.UNICODE)
    maximum = min(len(left_words), len(right_words))
    for size in range(maximum, minimum_words - 1, -1):
        if left_words[-size:] == right_words[:size]:
            return left_words[-size:]
    return []


# A real reply nests two or three levels. json.loads accepts tens of thousands on
# Python 3.14 (about 1,000 on 3.10), but the repair, quality and save steps copy
# entries with Python recursion and fail before depth 500. One limit, one answer (#4116).
MAX_REPLY_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH


def _json_text_nesting_exceeds(text, limit):
    try:
        check_json_depth(text, limit)
    except JSONDepthError:
        return True
    return False


def load_reply_json(text):
    """json.loads for a model reply; RecursionError when it nests too deep to use."""
    if isinstance(text, (str, bytes, bytearray)) and _json_text_nesting_exceeds(text, MAX_REPLY_JSON_DEPTH):
        raise RecursionError(f"Model reply nests deeper than {MAX_REPLY_JSON_DEPTH} levels")
    return json.loads(text)


def clean_json_string(text):
    """Clean and combine adjacent complete JSON arrays from an LLM response,
    skipping bracketed preamble notes that cannot hold the answer."""
    def fix_control_chars(match):
        s = match.group(0)
        # Replace unescaped control characters
        s = s.replace('\n', '\\n')
        s = s.replace('\r', '\\r')
        s = s.replace('\t', '\\t')
        return s

    def escape_control_characters(value):
        # Escape literal newlines/tabs inside JSON strings (common LLM issue).
        return re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', fix_control_chars, value)

    recursion_abort = object()

    def parse_array_span(value):
        # Judge the span the same way the final payload is parsed: control
        # characters inside strings are escaped below, so a reply that only
        # needs that repair must not be mistaken for a bracketed note.
        value = escape_control_characters(value)
        try:
            parsed = load_reply_json(value)
        except RecursionError:
            return recursion_abort
        except json.JSONDecodeError:
            parsed = repair_json_array(value)
        return parsed if isinstance(parsed, list) else None

    # Remove thinking tags (various formats used by different models)
    # GLM, DeepSeek, Qwen, etc. use different thinking tag formats
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    text = re.sub(r'<thinking>[\s\S]*?</thinking>', '', text)
    text = re.sub(r'<reflection>[\s\S]*?</reflection>', '', text)
    text = re.sub(r'<reasoning>[\s\S]*?</reasoning>', '', text)
    # Handle unclosed thinking tags (model started thinking but didn't close)
    text = re.sub(r'<think>[\s\S]*$', '', text)
    text = re.sub(r'<thinking>[\s\S]*$', '', text)

    # Remove markdown code blocks
    if "```" in text:
        # Find content between ```json and ``` or just ``` and ```
        match = re.search(r'```(?:json)?([\s\S]*?)```', text)
        if match:
            text = match.group(1).strip()

    # Find the JSON array - match from first [ to its closing ]
    start = text.find('[')
    if start == -1:
        return None

    span = extract_balanced(text, '[', ']')
    if span is None:
        # No closing bracket. Hand the whole remainder to the parser, which
        # keeps it only if every object in it is complete (#1111); cutting
        # back to the last "}," here silently dropped the final entry.
        return text[start:]

    # A preamble may carry a bracketed note - "[Note]", "Labels [0]:",
    # "Entry [0] is ANNA." - that is not the answer. A span that does not
    # parse as an array holding at least one object cannot be the payload, so
    # skip it and the prose around it (#2336). Only arrays that hold objects
    # can make the reply ambiguous.
    def holds_answer_objects(value):
        return (value is not None and value is not recursion_abort
                and any(isinstance(item, dict) for item in value))

    while not holds_answer_objects(span_value := parse_array_span(span)):
        if span_value is recursion_abort and "{" in span:
            # It holds an entry, so it is no note: skipping it drops book text.
            return None
        next_start = text.find('[', start + len(span))
        if next_start == -1:
            return None
        next_span = extract_balanced(text, '[', ']', next_start)
        if next_span is None:
            # Same rule as the leading span: let the parser judge a remainder
            # that never closes instead of discarding a complete answer in it.
            return text[next_start:]
        start, span = next_start, next_span

    spans = [span]
    cursor = start + len(span)
    while True:
        next_start = text.find('[', cursor)
        if next_start == -1:
            break
        next_span = extract_balanced(text, '[', ']', next_start)
        if next_span is None:
            if text[cursor:next_start].strip():
                break
            return None
        next_value = parse_array_span(next_span)
        if next_value is recursion_abort:
            return None
        if next_value is None:
            if re.match(r'^\[\s*\{', next_span):
                return None
            break
        if text[cursor:next_start].strip():
            # A later valid array behind prose is ambiguous: do not silently
            # discard either the intervening material or the array.
            return None
        spans.append(next_span)
        cursor = next_start + len(next_span)

    if len(spans) > 1:
        parsed_spans = [parse_array_span(item) for item in spans]
        if any(item is None or item is recursion_abort for item in parsed_spans):
            parsed_spans = []
        for left_entries, right_entries in itertools.pairwise(parsed_spans):
            overlap = _get_boundary_overlap(left_entries, right_entries)
            if overlap:
                raise AdjacentArrayOverlapError(" ".join(overlap))

    json_text = spans[0] if len(spans) == 1 else "[" + ",".join(
        item.strip()[1:-1] for item in spans) + "]"

    # Clean control characters inside strings (common LLM issue)
    json_text = escape_control_characters(json_text)

    return json_text


def _extract_valid_json_objects(json_text):
    """Extract complete JSON objects without assuming a pass-specific schema.

    All or nothing: if any object is unbalanced or unparseable, return [].
    Skipping it (#1111) dropped source text from that object - and, after a
    misplaced quote, from its neighbours - while the survivors still passed
    the approximate 90% quality gate. Refusing sends the chunk to the
    bounded retry path instead."""
    entries = []
    cursor = 0
    while True:
        start = json_text.find("{", cursor)
        if start < 0:
            break
        span = extract_balanced(json_text, "{", "}", start)
        if span is None:
            return []
        try:
            value = load_reply_json(span)
        except (json.JSONDecodeError, RecursionError):
            return []
        if isinstance(value, dict):
            entries.append(value)
        cursor = start + len(span)
    return entries


def repair_json_array(json_text):
    """Attempt to repair common JSON array issues from LLM output."""
    return get_json_array_parse_result(json_text)[0]


def get_json_array_parse_result(json_text):
    """Return the existing parse result and detached repair/filter provenance."""
    def get_result(entries, method, filtered=0):
        return entries, {"method": method, "filtered_entries": filtered}

    if not json_text:
        return get_result(None, "unparsed")

    def _filter_entries(lst, method):
        """Keep only dict entries; LLMs sometimes emit bare strings in the array."""
        filtered = [e for e in lst if isinstance(e, dict)]
        if len(filtered) < len(lst):
            print(f"  Warning: Dropped {len(lst) - len(filtered)} non-object entries from LLM JSON array")
        return get_result(filtered if filtered else None, method, len(lst) - len(filtered))

    # Try parsing as-is first
    try:
        result = load_reply_json(json_text)
        if isinstance(result, list):
            return _filter_entries(result, "strict_json")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 1: Add missing commas between objects (}\s*{" -> },\n{")
    fixed = re.sub(r'\}\s*\{', '},\n{', json_text)
    try:
        result = load_reply_json(fixed)
        if isinstance(result, list):
            return _filter_entries(result, "missing_commas")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 2: Remove trailing commas before ]
    fixed = re.sub(r',\s*\]', ']', fixed)
    try:
        result = load_reply_json(fixed)
        if isinstance(result, list):
            return _filter_entries(result, "trailing_commas")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 3: Try to extract individual entries and rebuild. This is deliberately
    # schema-neutral: single-pass returns speaker/text/instruct, pass 2 returns
    # n/head/speaker, and pass 3 returns n/head/instruct.
    entries = _extract_valid_json_objects(json_text)

    if entries:
        return get_result(entries, "object_extraction")

    # No truncate-to-last-"}," fallback: whatever follows it is malformed,
    # so keeping the prefix always loses source text (#1111).
    return get_result(None, "unparsed")


def salvage_json_entries(json_text):
    """Last resort: extract individual valid objects for any generation pass."""
    entries = _extract_valid_json_objects(json_text)
    return entries if entries else None
