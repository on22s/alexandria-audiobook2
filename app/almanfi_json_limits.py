"""Refuse LLM and manual-queue JSON that nests too deep to parse.

Part of the llm_provider split (#4403).
"""

from json_depth import JSONDepthError, STATE_MAX_JSON_DEPTH, check_json_depth

_MAX_JSON_DEPTH = STATE_MAX_JSON_DEPTH


def _is_json_nesting_deeper_than(text, limit=None):
    try:
        check_json_depth(text, _MAX_JSON_DEPTH if limit is None else limit)
    except JSONDepthError:
        return True
    return False


def _is_deep_json_document(text):
    return text.lstrip("\ufeff \t\r\n").startswith(("{", "[")) and _is_json_nesting_deeper_than(text)
