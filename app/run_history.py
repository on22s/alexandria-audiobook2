"""Durable history records for long-running Alexandria tasks."""

from json_depth import SCRIPT_MAX_JSON_DEPTH
import datetime
import errno
import hashlib
import logging
import math
import os
import stat
import threading
from functools import lru_cache

import utils
from json_metadata import safe_load_json
from utils import (atomic_json_write, file_lock,
                   get_unique_id, is_path_inside, secure_filename)

logger = logging.getLogger(__name__)

MAX_RUN_RECORD_BYTES = 4 * 1024 * 1024
MAX_RUN_RECORD_DEPTH = 64


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _has_surrogate(text):
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _safe_log_name(path):
    name = os.path.basename(os.fspath(path))
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return name.encode("utf-8", "backslashreplace").decode("utf-8")
    return name


def _is_safe_run_id(run_id):
    if not isinstance(run_id, str) or not run_id or "\x00" in run_id:
        return False
    if _has_surrogate(run_id):
        return False
    return secure_filename(run_id) == run_id


def _get_sort_key(record):
    started_at = record.get("started_at")
    return started_at if isinstance(started_at, str) else ""


def _check_run_file_lstat(path):
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, "Run history entry is not a regular file")
    if info.st_size > MAX_RUN_RECORD_BYTES:
        raise OSError(errno.EFBIG, "Run history record exceeds size limit")
    return info


class _BoundedFileReader:
    """Wrap a binary stream and refuse reads past a byte cap."""

    def __init__(self, stream, max_bytes):
        self._stream = stream
        self._max_bytes = max_bytes
        self._total = 0

    def fileno(self):
        return self._stream.fileno()

    def read(self, size=-1):
        remaining = self._max_bytes - self._total
        if size is None or size < 0 or size > remaining + 1:
            to_read = remaining + 1
        else:
            to_read = size
        chunk = self._stream.read(to_read)
        self._total += len(chunk)
        if self._total > self._max_bytes:
            raise OSError(errno.EFBIG, "Run history record exceeds size limit")
        return chunk

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _open_run_file_bounded(path, mode="rb"):
    if mode != "rb":
        raise ValueError(f"Unsupported mode: {mode}")
    flags = (os.O_RDONLY
             | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0)
             | getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EINVAL, "Run history entry is not a regular file")
        if opened.st_size > MAX_RUN_RECORD_BYTES:
            raise OSError(errno.EFBIG, "Run history record exceeds size limit")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError as close_error:
            if close_error.errno != errno.EBADF:
                raise
        raise
    return _BoundedFileReader(stream, MAX_RUN_RECORD_BYTES)


def _read_run_file_bytes(path):
    try:
        _check_run_file_lstat(path)
        with _open_run_file_bounded(path, "rb") as source:
            return source.read()
    except FileNotFoundError:
        return None
    except OSError as error:
        logger.warning("Skipping unreadable run history file %s (%s)",
                       _safe_log_name(path), type(error).__name__)
        return None


def _is_valid_run_json_tree(root, max_depth=MAX_RUN_RECORD_DEPTH):
    """Iteratively reject deep nesting, non-finite numbers, and lone surrogates."""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            return False
        if isinstance(node, float):
            if not math.isfinite(node):
                return False
        elif isinstance(node, str):
            if _has_surrogate(node):
                return False
        elif isinstance(node, dict):
            for key, value in node.items():
                if not isinstance(key, str) or _has_surrogate(key):
                    return False
                stack.append((value, depth + 1))
        elif isinstance(node, list):
            for item in node:
                stack.append((item, depth + 1))
    return True


def _is_valid_run_record(record, *, expected_id=None):
    if not isinstance(record, dict) or not record:
        return False
    run_id = record.get("id")
    if not _is_safe_run_id(run_id):
        return False
    if expected_id is not None and run_id != expected_id:
        return False
    if "status" in record and not isinstance(record["status"], str):
        return False
    for field in ("started_at", "finished_at", "task", "error"):
        if field in record and record[field] is not None and not isinstance(record[field], str):
            return False
    if "artifacts" in record:
        artifacts = record["artifacts"]
        if not isinstance(artifacts, list) or any(not isinstance(item, dict) for item in artifacts):
            return False
    return _is_valid_run_json_tree(record)


def _load_run_record(path, *, content=None, expected_id=None):
    if content is None:
        raw = _read_run_file_bytes(path)
        if raw is None:
            return {}
    else:
        if len(content) > MAX_RUN_RECORD_BYTES:
            logger.warning("Skipping oversized run history file %s",
                           _safe_log_name(path))
            return {}
        raw = content
    try:
        record = safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, default={}, content=raw, raise_on_recursion=True)
    except RecursionError:
        logger.warning("Skipping deeply nested run history file %s",
                       _safe_log_name(path))
        return {}
    if not record:
        return {}
    if not _is_valid_run_record(record, expected_id=expected_id):
        logger.warning("Skipping damaged run history file %s",
                       _safe_log_name(path))
        return {}
    return record


def start_run(history_dir, task_name):
    """Create and persist a running task record, returning its id."""
    os.makedirs(history_dir, exist_ok=True)
    run_id = get_unique_id("run")
    record = {
        "id": run_id,
        "task": task_name,
        "status": "running",
        "started_at": _utc_now(),
        "finished_at": None,
        "error": None,
        "artifacts": [],
    }
    atomic_json_write(record, os.path.join(history_dir, f"{run_id}.json"), allow_nonatomic_fallback=False)
    return run_id


def _get_run_path(history_dir, run_id):
    if not _is_safe_run_id(run_id):
        raise FileNotFoundError(f"Run history record not found: {run_id}")
    return os.path.join(history_dir, f"{run_id}.json")


def _apply_run_update(history_dir, run_id, get_updates):
    """Merge a callback's returned fields into the fresh record under its lock.

    The callback reads the record without mutating it; None skips publication.
    """
    path = _get_run_path(history_dir, run_id)
    with file_lock(path):
        record = get_run(history_dir, run_id)
        if record is None:
            raise FileNotFoundError(f"Run history record not found: {run_id}")
        updates = get_updates(record)
        if updates is None:
            return None
        updated = {**record, **updates}
        atomic_json_write(updated, path, allow_nonatomic_fallback=False)
        return updated


def update_run(history_dir, run_id, updates):
    """Atomically merge bounded task-specific summary fields into one run."""
    if not isinstance(updates, dict):
        raise TypeError("Run updates must be a mapping")
    identity_fields = {"id", "task", "started_at"}
    forbidden = identity_fields.intersection(updates)
    if forbidden:
        raise ValueError("Run identity fields cannot be updated: " +
                         ", ".join(sorted(forbidden)))
    return _apply_run_update(history_dir, run_id, lambda record: updates)


def finish_run(history_dir, run_id, status, error=None):
    """Finish an existing task record without changing its identity/start time."""
    return update_run(history_dir, run_id, {
        "status": status, "finished_at": _utc_now(), "error": error})


def _get_file_snapshot(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        before = os.fstat(source.fileno())
        size = 0
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        after = os.fstat(source.fileno())
    version_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if (size != before.st_size or
            any(getattr(before, field) != getattr(after, field)
                for field in version_fields)):
        raise ValueError(f"Declared file changed while hashing: {path}")
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def record_artifact(history_dir, run_id, artifact_path, kind, data_dir,
                    source_paths=(), config_path=None):
    """Hash an output and its declared inputs, then append it to a run record."""
    _get_run_path(history_dir, run_id)
    data_dir = os.path.abspath(data_dir)
    artifact_path = os.path.abspath(artifact_path)
    if not is_path_inside(artifact_path, data_dir):
        raise ValueError("Artifact path must be inside data directory")
    if not os.path.isfile(artifact_path):
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")

    def describe(path):
        absolute = os.path.abspath(path)
        if not is_path_inside(absolute, data_dir):
            raise ValueError("Declared path must be inside data directory")
        if not os.path.isfile(absolute):
            raise FileNotFoundError(f"Declared file not found: {absolute}")
        return {
            "path": os.path.relpath(absolute, data_dir),
            **_get_file_snapshot(absolute),
        }

    artifact = {
        **describe(artifact_path),
        "kind": kind,
        "recorded_at": _utc_now(),
        "sources": [describe(path) for path in source_paths],
        "config": describe(config_path) if config_path else None,
    }

    def _append_artifact(record):
        existing = record.get("artifacts", [])
        if not isinstance(existing, list) or any(not isinstance(item, dict) for item in existing):
            raise ValueError("Run record artifacts field must be a list of objects")
        return {"artifacts": [*existing, artifact]}

    _apply_run_update(history_dir, run_id, _append_artifact)
    return artifact


def get_run(history_dir, run_id):
    """Return one run record, or None when its safe id does not exist."""
    if not _is_safe_run_id(run_id):
        return None
    record = _load_run_record(os.path.join(history_dir, f"{run_id}.json"), expected_id=run_id)
    return record or None


@lru_cache(maxsize=16)
def _get_run_sort_cache(history_dir):
    # Intentionally shared, lock-protected metadata only; never full records.
    return threading.Lock(), {}


def _get_run_file_version(path):
    _check_run_file_lstat(path)
    return utils.get_file_cache_token(path)


def _get_run_with_version(path, *, expected_id=None):
    try:
        _check_run_file_lstat(path)
        payload, version = utils.read_file_snapshot(path, opener=_open_run_file_bounded)
    except OSError as error:
        logger.warning("Skipping unreadable run history file %s (%s)",
                       _safe_log_name(path), type(error).__name__)
        return {}, None
    return _load_run_record(path, content=payload, expected_id=expected_id), version


def _iter_run_records(history_dir):
    """Read complete history for recovery, priming immutable sorting metadata."""
    history_dir = os.path.abspath(history_dir)
    if not os.path.isdir(history_dir):
        return
    lock, cache = _get_run_sort_cache(history_dir)
    for name in os.listdir(history_dir):
        if name.startswith("run_") and name.endswith(".json"):
            record, version = _get_run_with_version(
                os.path.join(history_dir, name), expected_id=name[:-5])
            with lock:
                if version is not None:
                    cache[name] = (version, _get_sort_key(record), bool(record))
                else:
                    cache.pop(name, None)
            if record:
                yield record


def list_runs(history_dir, limit=100):
    """Return newest complete records, reading only requested rows once indexed.

    The first scan (or changed files) loads sorting metadata. Every listing
    checks cheap platform change tokens, capturing and hashing changed or
    recently written files (or when native change-time queries fail). Sorting
    metadata is parsed from those exact captured bytes; JSON payloads are not cached.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be an integer") from exc
    if limit < 1:
        raise ValueError("limit must be positive")
    history_dir = os.path.abspath(history_dir)
    if not os.path.isdir(history_dir):
        return []
    lock, cache = _get_run_sort_cache(history_dir)
    with lock:
        names = [name for name in os.listdir(history_dir)
                 if name.startswith("run_") and name.endswith(".json")]
        live_names = set(names)
        for removed in set(cache) - live_names:
            cache.pop(removed)
        ordered = []
        for name in names:
            path = os.path.join(history_dir, name)
            try:
                version = _get_run_file_version(path)
            except OSError:
                cache.pop(name, None)
                continue
            metadata = cache.get(name)
            if (metadata is None or version is None or metadata[0][2] != version or
                    not utils.is_file_cache_token_trusted(version, metadata[0][3])):
                record, stable_version = _get_run_with_version(path, expected_id=name[:-5])
                if stable_version is None:
                    cache.pop(name, None)
                    continue
                metadata = (stable_version, _get_sort_key(record), bool(record))
                cache[name] = metadata
            if metadata[2]:
                ordered.append((name, metadata[1]))
        ordered.sort(key=lambda item: item[1], reverse=True)
        records = []
        for name, _ in ordered:
            record = _load_run_record(os.path.join(history_dir, name), expected_id=name[:-5])
            if record:
                records.append(record)
            if len(records) >= min(limit, 500):
                break
        return records


def mark_interrupted_runs(history_dir):
    """Mark records left running by a prior server process as interrupted."""
    changed = []
    for record in _iter_run_records(history_dir):
        if record.get("status") != "running":
            continue
        run_id = record.get("id")
        if not _is_safe_run_id(run_id):
            logger.warning("Skipping damaged run history record with invalid id")
            continue
        try:
            updated = _apply_run_update(history_dir, run_id, lambda current: {
                "status": "interrupted", "finished_at": _utc_now(),
                "error": "Server stopped before the run completed.",
                "next_action": "Review the last completed stage and start a new run.",
            } if current.get("status") == "running" else None)
        except (OSError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as error:
            logger.warning("Skipping run history record %s during startup recovery (%s)",
                           run_id, type(error).__name__)
            # The caller no longer sees this error, so keep its evidence here.
            from review_startup import record_failure
            record_failure("startup_recovery_skipped", error, task="startup",
                           operation="run_history_recovery", resource=run_id, level=logging.WARNING)
            continue
        if updated is not None:
            changed.append(updated)
    return changed


def prune_runs(history_dir, max_count=200, max_age_days=90):
    """Delete expired/excess records while preserving active and newest failed runs."""
    records = sorted(({key: record[key] for key in ("id", "status", "started_at")
                       if key in record} for record in _iter_run_records(history_dir)),
                     key=_get_sort_key, reverse=True)
    newest_failed = next((item.get("id") for item in records
                          if _is_safe_run_id(item.get("id"))
                          and item.get("status") in ("failed", "interrupted")), None)
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=max_age_days)
    removed = []
    kept_finished = 0
    for record in records:
        run_id = record.get("id")
        protected = record.get("status") == "running" or run_id == newest_failed
        try:
            started = datetime.datetime.fromisoformat(record.get("started_at") or "")
            if started.tzinfo is None:
                raise ValueError("Run timestamp has no timezone")
        except (TypeError, ValueError):
            started = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
        expired = started < cutoff
        excessive = kept_finished >= max_count
        if not protected and (expired or excessive):
            if not _is_safe_run_id(run_id):
                continue
            path = os.path.join(history_dir, f"{run_id}.json")
            try:
                info = os.lstat(path)
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                    continue
                os.unlink(path)
                removed.append(run_id)
            except OSError:
                pass
        elif not protected:
            kept_finished += 1
    return removed
