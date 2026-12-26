"""Small strict JSON primitives shared by bounded metadata boundaries."""
import json
import logging
import os

from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH, check_json_depth, loads_bounded


def get_unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON fields are not supported')
        result[key] = value
    return result


def get_metadata_json_bytes(value, limit, label):
    """Callers validate domain structure before this bounded encoding step."""
    parts, size = [], 0
    for part in json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
                                 separators=(',', ':')).iterencode(value):
        raw = part.encode('utf-8'); size += len(raw)
        if size > limit:
            raise ValueError(f'{label} exceeds its byte limit')
        parts.append(raw)
    return b''.join(parts)


def safe_load_json(path, default=None, *, content=None, record_diagnostics=True,
                   raise_on_recursion=False, max_depth=STATE_MAX_JSON_DEPTH):
    """Apply the storage reader's fallback policy to one depth-checked snapshot."""
    import utils

    if content is None and not os.path.exists(path):
        return default
    try:
        if content is None:
            with open(path, "rb") as stream:
                content = stream.read()
        check_json_depth(content, max_depth)
        return utils.safe_load_json(path, default, content=content,
                                    record_diagnostics=record_diagnostics, raise_on_recursion=True,
                                    max_depth=max_depth)
    except (OSError, UnicodeError, JSONDepthError, RecursionError) as error:
        if raise_on_recursion and isinstance(error, RecursionError):
            raise
        utils.logger.warning("Corrupted/unreadable JSON; using default (%s)", type(error).__name__)
        if record_diagnostics:
            from review_startup import record_failure
            record_failure("json_load_failed", error, task="storage", resource=path, level=logging.WARNING)
        return default


def extract_bounded_json_object(text, *, max_depth=SCRIPT_MAX_JSON_DEPTH):
    """Bound each candidate, including objects embedded in free-form text.

    An unmatched quote in the prose can hide the object's nesting from a
    scan of the whole reply. Keep utils' extraction budget and span finder
    until its decoder can take the same guard without changing saved takes.
    """
    from utils import EXTRACT_JSON_OBJECT_WORK_BUDGET, extract_balanced

    if not text:
        return None
    try:
        value = loads_bounded(text, max_depth=max_depth)
        return value if isinstance(value, dict) else None
    except (JSONDepthError, RecursionError):
        if text.lstrip().startswith(("{", "[")):
            return None
    except json.JSONDecodeError:
        pass

    remaining = EXTRACT_JSON_OBJECT_WORK_BUDGET - len(text)
    last = text.rfind("}")
    start = text.find("{")
    while 0 <= start <= last and remaining > 0:
        span = extract_balanced(text, "{", "}", search_from=start)
        remaining -= 2 * len(span) if span is not None else len(text) - start
        if remaining < 0:
            return None
        if span is not None:
            try:
                return loads_bounded(span, max_depth=max_depth)
            except (JSONDepthError, RecursionError):
                return None
            except json.JSONDecodeError:
                pass
        start = text.find("{", start + 1)
    return None
