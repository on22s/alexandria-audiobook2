"""Limit container nesting before decoding, independent of Python's stack size.

A small, deeply nested file can expand quadratically on the next indented
save. Count objects and arrays (the root container is level one), not keys
or scalar values. Leave JSON syntax and the caller's decoder hooks to json.
"""
import json
import re
from os import PathLike

SCRIPT_MAX_JSON_DEPTH = 64  # Scripts, cast, review and editor data
CHECKPOINT_MAX_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH + 8  # The same rows inside checkpoint wrappers
STATE_MAX_JSON_DEPTH = 100  # Book state, voices, personas and manifests
CONFIG_MAX_JSON_DEPTH = 250  # Application settings


class JSONDepthError(ValueError, RecursionError):
    """A document exceeds the caller's nesting limit.

    json.loads reports deep nesting as RecursionError, and hundreds of readers
    already refuse on that. Being both kinds keeps every one of them working.
    """


# Skip plain strings in a single match. For strings with escapes, consume
# each backslash and its following character together. Neither expression
# repeats a group or needs a stack proportional to the number of escapes.
_TOKEN = re.compile(r'"[^"\\]*"|["{}\[\]]')
_ESCAPE_OR_END = re.compile(r'["\\]')
_BYTE_TOKEN = re.compile(_TOKEN.pattern.encode("ascii"))
_BYTE_ESCAPE_OR_END = re.compile(_ESCAPE_OR_END.pattern.encode("ascii"))


def check_json_depth(raw: str | bytes | bytearray, max_depth: int = STATE_MAX_JSON_DEPTH) -> None:
    """Refuse excessive JSON nesting in linear time before building any containers."""
    if isinstance(raw, (bytes, bytearray)):
        if raw.count(b"{") + raw.count(b"[") <= max_depth:
            return
        # Match json.loads' byte encoding detection. In UTF-16/32 a byte
        # resembling a quote may be only part of an unrelated code point.
        if b"\0" in raw[:4] or raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            raw = raw.decode(json.detect_encoding(raw), "surrogatepass")
    if isinstance(raw, str):
        if raw.count("{") + raw.count("[") <= max_depth:
            return
        token, escape_or_end = _TOKEN.search, _ESCAPE_OR_END.search
        quote, opens = '"', ("{", "[")
    else:
        token, escape_or_end = _BYTE_TOKEN.search, _BYTE_ESCAPE_OR_END.search
        quote, opens = 34, (123, 91)

    depth = pos = 0
    while match := token(raw, pos):
        pos = match.end()
        char = raw[match.start()]
        if char == quote:
            if pos == match.start() + 1:
                while marker := escape_or_end(raw, pos):
                    pos = marker.end()
                    if raw[marker.start()] == quote:
                        break
                    pos += 1
                else:
                    return  # Unterminated string. The decoder reports the syntax error.
        elif char in opens:
            depth += 1
            if depth > max_depth:
                raise JSONDepthError(f"JSON nesting exceeds maximum supported depth ({max_depth})")
        elif depth:
            depth -= 1


def loads_bounded(raw, *, max_depth=STATE_MAX_JSON_DEPTH, encoding=None, **kwargs):
    """Like json.loads, retaining hooks, encoding detection and malformed-input errors."""
    check_json_depth(raw, max_depth)
    if encoding is not None:
        raw = raw.decode(encoding)
    return json.loads(raw, **kwargs)


def load_bounded(fp_or_path, *, max_depth=STATE_MAX_JSON_DEPTH, max_bytes=None, **kwargs):
    """Read a path or an open stream once. Keep caller-owned streams open."""
    if isinstance(fp_or_path, (str, bytes, PathLike)):
        with open(fp_or_path, "rb") as stream:
            return load_bounded(stream, max_depth=max_depth, max_bytes=max_bytes, **kwargs)
    if max_bytes is None:
        raw = fp_or_path.read()
    else:
        if max_bytes < 0:
            raise ValueError("Invalid JSON byte limit")
        raw = fp_or_path.read(max_bytes + 1)
        size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
        if size > max_bytes:
            raise ValueError("JSON document exceeds its byte limit")
    return loads_bounded(raw, max_depth=max_depth, **kwargs)


def is_json_depth_exceeded(value, limit=STATE_MAX_JSON_DEPTH):
    """Check already constructed values before a copy or save, using O(depth) space."""
    frames = [iter((value,))]
    while frames:
        for item in frames[-1]:
            if isinstance(item, dict):
                children = item.values()
            elif isinstance(item, (list, tuple)):
                children = item
            else:
                continue
            if len(frames) > limit:
                return True
            frames.append(iter(children))
            break
        else:
            frames.pop()
    return False


# Standalone scripts and launcher helpers deploy json_depth by itself. Missing
# optional identity code must not break imports; take_code_identity refuses
# when the stamp is absent.
try:
    from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
except ModuleNotFoundError as error:
    if error.name != "loaded_module_code":
        raise
    _LOADED_RECOVERY_CODE_SHA256 = None
else:
    _LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
