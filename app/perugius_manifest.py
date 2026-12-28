"""Regular-file JSON manifest validation, writes, and safe path helpers.

Lowest layer of the core.py split (#4261); imports no sibling core modules.
"""
import errno
import math
import os
import stat

from fastapi import HTTPException

from json_depth import STATE_MAX_JSON_DEPTH
from link_check import is_link_or_junction
from utils import atomic_json_write, is_path_inside, secure_filename

__all__ = [
    "ManifestStorageError",
    "_has_invalid_manifest_json",
    "_is_invalid_manifest_string",
    "_open_regular_manifest_bytes",
    "_reject_json_constant",
    "_require_safe_filename",
    "_safe_subpath",
    "_save_manifest",
]


class ManifestStorageError(ValueError):
    """Raised when a voice manifest cannot be read or validated for an update."""


def _reject_json_constant(token: str):
    raise ValueError(f"Invalid JSON constant: {token}")


def _open_regular_manifest_bytes(path) -> bytes:
    """Read a regular non-link manifest file without blocking on FIFOs."""
    if is_link_or_junction(path):
        raise OSError(errno.ELOOP, "Manifest must not be a symlink or junction", path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Manifest must be a regular file", path)
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _is_invalid_manifest_string(text: str) -> bool:
    if text.isascii():
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _has_invalid_manifest_json(value, max_depth: int = STATE_MAX_JSON_DEPTH) -> bool:
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            if depth >= max_depth:
                return True
            for key, child in current.items():
                if isinstance(key, str) and _is_invalid_manifest_string(key):
                    return True
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
                elif isinstance(child, float) and not math.isfinite(child):
                    return True
                elif isinstance(child, str) and _is_invalid_manifest_string(child):
                    return True
        elif isinstance(current, list):
            if depth >= max_depth:
                return True
            for child in current:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
                elif isinstance(child, float) and not math.isfinite(child):
                    return True
                elif isinstance(child, str) and _is_invalid_manifest_string(child):
                    return True
        elif isinstance(current, float) and not math.isfinite(current):
            return True
        elif isinstance(current, str) and _is_invalid_manifest_string(current):
            return True
    return False


def _save_manifest(path, manifest):
    """Write a JSON manifest file."""
    atomic_json_write(manifest, path, allow_nonatomic_fallback=False)


def _safe_subpath(base_dir: str, name: str) -> str:
    """Resolve `name` under `base_dir`, rejecting path traversal (e.g. '..' or
    absolute paths). Returns the realpath; raises HTTP 400 if it escapes.

    Guards endpoints that build a filesystem path from a user-supplied name and
    then delete/extract it, so a value like '..' can't reach outside base_dir.
    """
    # realpath raises ValueError on a NUL byte, so refuse one before resolving.
    target = None if "\0" in os.fspath(name) else os.path.realpath(os.path.join(base_dir, name))
    if target is None or target == os.path.realpath(base_dir) or not is_path_inside(target, base_dir):
        raise HTTPException(status_code=400, detail="Invalid name.")
    return target


def _require_safe_filename(raw_name: str, detail: str) -> str:
    """secure_filename(raw_name), raising HTTPException 400 with `detail` if
    it sanitizes to empty. Factors out the same 2-line sanitize-or-reject
    pattern repeated across the many endpoints below that take a
    user-supplied name/filename and reject the request outright if it's
    invalid (loops that skip/log a single bad item instead of rejecting the
    whole request build the same check inline, since their failure handling
    differs per call site)."""
    safe = secure_filename(raw_name)
    if not safe:
        raise HTTPException(status_code=400, detail=detail)
    return safe
