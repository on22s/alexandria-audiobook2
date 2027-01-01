"""JSON for chunk snapshots, status records and the editor's saved data."""
from functools import cache
import importlib
import json

from json_depth import SCRIPT_MAX_JSON_DEPTH, check_json_depth


@cache
def _get_json_codec():
    # Minimal startup installs omit msgspec. Avoid an import search per log line.
    try:
        msgspec = importlib.import_module("msgspec")
    except ImportError:
        return None, None
    return msgspec.json.Decoder(float_hook=float).decode, msgspec.json.encode


def decode_script_json(raw):
    """Keep the script depth limit and Python's number and error semantics."""
    check_json_depth(raw, SCRIPT_MAX_JSON_DEPTH)
    # msgspec accepts other buffers that json.loads rejects.
    if type(raw) not in (str, bytes, bytearray):
        return json.loads(raw)
    decode, _ = _get_json_codec()
    if decode is not None:
        try:
            return decode(raw)
        except (ValueError, RecursionError):
            # Python also accepts legacy encodings, lone surrogates and NaN.
            # Let it decide which documents fail and report the original error.
            pass
    return json.loads(raw)


def _can_encode_container(value, depth=0):
    # Bound this check even for cycles. Leave deep values to the original encoder.
    if depth >= SCRIPT_MAX_JSON_DEPTH:
        return False
    if type(value) is dict:
        for key in value:
            if type(key) is not str:
                return False
        items = value.values()
    elif type(value) is list:
        items = value
    else:
        return False
    for item in items:
        if type(item) is str or item is None or type(item) is int or type(item) is bool:
            continue
        if not _can_encode_container(item, depth + 1):
            return False
    return True


def encode_compact_json(value):
    """Preserve compact UTF-8 bytes, including the rejection of non-finite floats."""
    _, encode = _get_json_codec()
    # msgspec writes non-finite floats as null, formats exponents differently
    # and accepts extra types such as bytes. Only send plain, float-free data.
    if encode is not None and _can_encode_container(value):
        try:
            return encode(value)
        except UnicodeEncodeError:
            # Report the surrogate's position in the complete serialized text.
            pass
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
