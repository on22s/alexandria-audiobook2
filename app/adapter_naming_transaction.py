"""Durable, replayable adapter-ID renames using the shared manifest lock."""
import contextlib
import copy
import errno
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import shutil
from typing import Any

from adapter_publication import (
    NAMING_PUBLICATION_JOURNAL, is_cli_adapter_publication_pending,
    get_adapter_bundle_sha256, is_adapter_checkpoint_recovery_pending,
    get_adapter_checkpoint_generation_recovery_command,
    save_adapter_publication_bytes, sync_adapter_directory, sync_adapter_tree,
)
from link_check import is_link_or_junction
from utils import atomic_json_write, file_lock, is_path_inside
from voice_manifest import (validate_adapter_name as _validate_name,
                            get_adapter_id_alias_map, get_voice_manifest,
                            get_resolved_adapter_manifest_rows_locked,
                            get_updated_adapter_alias_registry, ADAPTER_ID_ALIASES_FILE)
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

MAX_NAMING_JOURNAL_BYTES = 16 * 1024 * 1024
MAX_NAMING_METADATA_BYTES = 16 * 1024 * 1024
MAX_NAMING_JSON_DEPTH = 64
_READ_CHUNK_BYTES = 64 * 1024
_NAME_SURROGATE_TAG_BIT = 0x20000000
_JSON_OUTSIDE_TOKEN_RE = re.compile(r'["{}\[\]]')
_JSON_STRING_TOKEN_RE = re.compile(r'["\\]')
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_NAMING_JOURNAL_PHASES = ("collect", "publish", "restore", "committed", "recovered")
_LONGEST_NAMING_JOURNAL_PHASE = max(_NAMING_JOURNAL_PHASES, key=len)
_DEFAULT_GET_VOICE_MANIFEST = get_voice_manifest


class _StrictJSONEncoder(json.JSONEncoder):
    """JSON encoder that refuses non-finite NaN and Infinity values."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_nan = False


def _is_reparse_or_link(info):
    """Return True for symlinks and Windows reparse points."""
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    file_attrs = getattr(info, "st_file_attributes", 0) or 0
    reparse_tag = getattr(info, "st_reparse_tag", 0) or 0
    return bool(
        stat.S_ISLNK(info.st_mode)
        or (reparse_attr and (file_attrs & reparse_attr))
        or (reparse_tag & _NAME_SURROGATE_TAG_BIT)
    )


def _same_file_identity(first, second):
    """Compare pre/post stat identity; allow equal st_ino == 0 on matching st_dev."""
    if first.st_dev != second.st_dev or first.st_ino != second.st_ino:
        return False
    if first.st_size != second.st_size:
        return False
    for attr in ("st_mtime_ns", "st_ctime_ns"):
        first_value = getattr(first, attr, None)
        second_value = getattr(second, attr, None)
        if first_value is not None and second_value is not None and first_value != second_value:
            return False
    return True


def _ensure_absent_or_regular_file(path, unsafe_message):
    """Return True if path is a plain regular file, False if missing; raise on unsafe entries."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if _is_reparse_or_link(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(unsafe_message)
    return True


def _read_regular_file_bytes(path, *, max_bytes, label, unsafe_message=None, missing_ok=False):
    """Read one bounded regular file without following links or blocking on FIFOs."""
    non_regular_error = unsafe_message or f"unsafe {label}"
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if _is_reparse_or_link(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError(non_regular_error)
    if before.st_size > max_bytes:
        raise ValueError(f"{label} exceeds size limit")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    non_regular_errnos = {
        errno.ELOOP,
        errno.EISDIR,
        getattr(errno, "EMLINK", -1),
        getattr(errno, "ENXIO", -1),
    }
    try:
        fd = os.open(path, flags)
    except OSError as error:
        if error.errno in non_regular_errnos:
            raise ValueError(non_regular_error) from error
        if error.errno == errno.ENOENT:
            raise ValueError(f"{label} changed while opening") from error
        raise
    try:
        opened = os.fstat(fd)
        if _is_reparse_or_link(opened) or not stat.S_ISREG(opened.st_mode):
            raise ValueError(non_regular_error)
        if opened.st_size > max_bytes:
            raise ValueError(f"{label} exceeds size limit")
        if not _same_file_identity(before, opened):
            raise ValueError(f"{label} changed while opening")
        handle = os.fdopen(fd, "rb")
        fd = None
    finally:
        if fd is not None:
            os.close(fd)
    with handle:
        chunks = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = handle.read(min(remaining, _READ_CHUNK_BYTES))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise ValueError(f"{label} exceeds size limit")
        after = os.fstat(handle.fileno())
        if (_is_reparse_or_link(after) or not stat.S_ISREG(after.st_mode)
                or not _same_file_identity(opened, after)
                or len(data) != opened.st_size):
            raise ValueError(f"{label} changed while reading")
    if not hasattr(os, "O_NOFOLLOW"):
        try:
            current = os.lstat(path)
        except OSError as error:
            raise ValueError(f"{label} changed while reading") from error
        if (_is_reparse_or_link(current) or not stat.S_ISREG(current.st_mode)
                or not _same_file_identity(before, current)):
            raise ValueError(f"{label} changed while reading")
    return data, opened


def _reject_nonfinite_json_constant(token):
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def _parse_finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float is not allowed: {token}")
    return value


def _check_json_text_depth(text, max_depth, label):
    """Verify JSON container nesting depth in O(1) memory before json.loads."""
    depth = 0
    pos = 0
    length = len(text)
    in_string = False
    while pos < length:
        pattern = _JSON_STRING_TOKEN_RE if in_string else _JSON_OUTSIDE_TOKEN_RE
        match = pattern.search(text, pos)
        if match is None:
            break
        index = match.start()
        token = text[index]
        if in_string:
            if token == "\\":
                pos = index + 2
            else:
                in_string = False
                pos = index + 1
        elif token == '"':
            in_string = True
            pos = index + 1
        elif token == "{" or token == "[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{label} exceeds maximum nesting depth")
            pos = index + 1
        else:
            depth -= 1
            if depth < 0:
                raise ValueError(f"invalid {label}")
            pos = index + 1


def _check_json_object_depth(value, max_depth, label):
    """Verify Python container nesting depth iteratively without recursion."""
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"{label} exceeds maximum nesting depth")
            stack.extend((item, next_depth) for item in current.values())
        elif isinstance(current, (list, tuple)):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"{label} exceeds maximum nesting depth")
            stack.extend((item, next_depth) for item in current)


def _reject_lone_surrogates(value, label):
    """Reject decoded JSON strings and keys containing lone UTF-16 surrogates iteratively."""
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            if _LONE_SURROGATE_RE.search(current):
                raise ValueError(f"invalid {label}")
        elif isinstance(current, dict):
            for key, item in current.items():
                if isinstance(key, str) and _LONE_SURROGATE_RE.search(key):
                    raise ValueError(f"invalid {label}")
                stack.append(item)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)


def _load_strict_json_bytes(raw_bytes, *, max_depth, label):
    """Decode UTF-8 JSON with pre-parse depth, RecursionError, and finite-float guards."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"invalid {label}") from error
    _check_json_text_depth(text, max_depth, label)
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonfinite_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"invalid {label}") from error
    _reject_lone_surrogates(parsed, label)
    return parsed


def _encode_strict_json_bytes(value, *, max_depth, max_bytes, label):
    """Encode JSON strictly with depth cap, allow_nan=False, and size cap."""
    _check_json_object_depth(value, max_depth, label)
    try:
        encoded = json.dumps(
            value, indent=2, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"invalid {label}: {error}") from error
    if len(encoded) > max_bytes:
        raise ValueError(f"{label} exceeds size limit")
    return encoded


def _validate_writable_naming_journal(journal):
    """Ensure the journal remains valid and bounded through its longest phase write."""
    _encode_strict_json_bytes(
        {**journal, "phase": _LONGEST_NAMING_JOURNAL_PHASE},
        max_depth=MAX_NAMING_JSON_DEPTH,
        max_bytes=MAX_NAMING_JOURNAL_BYTES,
        label="naming transaction journal",
    )


def _write_naming_journal(journal, journal_path):
    """Validate and atomically persist a naming journal without NaN or Infinity."""
    _encode_strict_json_bytes(
        journal,
        max_depth=MAX_NAMING_JSON_DEPTH,
        max_bytes=MAX_NAMING_JOURNAL_BYTES,
        label="naming transaction journal",
    )
    atomic_json_write(
        journal,
        journal_path,
        newline="\n",
        allow_nonatomic_fallback=False,
        encoder=_StrictJSONEncoder,
    )


def _load_manifest_rows(manifest_path):
    """Read manifest rows safely; honor test patches on get_voice_manifest."""
    if get_voice_manifest is not _DEFAULT_GET_VOICE_MANIFEST:
        return get_voice_manifest(manifest_path)
    raw, _info = _read_regular_file_bytes(
        manifest_path,
        max_bytes=MAX_NAMING_METADATA_BYTES,
        label="naming manifest",
        unsafe_message="unsafe naming metadata target",
        missing_ok=False,
    )
    data = _load_strict_json_bytes(
        raw, max_depth=MAX_NAMING_JSON_DEPTH, label="naming manifest"
    )
    if not isinstance(data, list):
        raise ValueError("manifest must contain a JSON list")
    for index, row in enumerate(data, 1):
        if not isinstance(row, dict):
            raise ValueError(f"manifest row {index} must be a JSON object")
    return data


def _validate_existing_naming_inputs(models_dir, manifest_path):
    """Verify optional alias registry and root manifest files before voice_manifest reads them."""
    alias_path = os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)
    alias_read = _read_regular_file_bytes(
        alias_path,
        max_bytes=MAX_NAMING_METADATA_BYTES,
        label="naming alias registry",
        unsafe_message="unsafe naming alias metadata target",
        missing_ok=True,
    )
    if alias_read is not None:
        _load_strict_json_bytes(
            alias_read[0], max_depth=MAX_NAMING_JSON_DEPTH, label="naming alias registry"
        )
        return
    root_manifest = os.path.join(models_dir, "manifest.json")
    if os.path.normcase(os.path.abspath(manifest_path)) != os.path.normcase(os.path.abspath(root_manifest)):
        root_read = _read_regular_file_bytes(
            root_manifest,
            max_bytes=MAX_NAMING_METADATA_BYTES,
            label="naming manifest",
            unsafe_message="unsafe naming metadata target",
            missing_ok=True,
        )
        if root_read is not None:
            _load_strict_json_bytes(
                root_read[0], max_depth=MAX_NAMING_JSON_DEPTH, label="naming manifest"
            )


def _get_child_path(models_dir, name):
    _validate_name(name)
    path = os.path.join(models_dir, name)
    root = os.path.normcase(os.path.realpath(models_dir))
    resolved = os.path.normcase(os.path.realpath(path))
    if resolved == root or not is_path_inside(resolved, root):
        raise ValueError(f"adapter path escapes models-dir: {name}")
    return path


def _get_change_path(models_dir, pair, key):
    path = _get_child_path(models_dir, pair[key])
    if 'rollback_backup' in pair:
        if pair.get('delete') is not True or pair['old'] != pair['new']:
            raise ValueError('rollback backup changes must be deletions')
        if is_link_or_junction(path):
            raise ValueError('unsafe rollback adapter path')
        path = _get_child_path(path, 'promotion_backups')
        if is_link_or_junction(path):
            raise ValueError('unsafe rollback backup parent')
        path = _get_child_path(path, pair['rollback_backup'])
        if is_link_or_junction(path):
            raise ValueError('unsafe rollback backup path')
    return path


def validate_naming_manifest(manifest):
    get_adapter_id_alias_map(manifest)


@contextlib.contextmanager
def lock_adapter_naming(models_dir, manifest_path):
    """Root admission remains shared even for an explicitly separate manifest."""
    with contextlib.ExitStack() as locks:
        root_manifest = os.path.join(models_dir, "manifest.json")
        locks.enter_context(file_lock(root_manifest))
        if os.path.normcase(os.path.abspath(manifest_path)) != os.path.normcase(os.path.abspath(root_manifest)):
            locks.enter_context(file_lock(manifest_path))
        yield


def _require_promotion_recovered(models_dir):
    checkpoint_recovery = get_adapter_checkpoint_generation_recovery_command(models_dir)
    if checkpoint_recovery:
        raise ValueError('checkpoint recovery is required: run ' + checkpoint_recovery)
    if is_cli_adapter_publication_pending(models_dir):
        raise ValueError("promotion recovery is required: run promote_adapters.py --recover")


def _move_bundle(source, target, digest):
    if is_link_or_junction(source) or not os.path.isdir(source):
        raise ValueError(f"adapter directory is missing or unsafe: {source}")
    if get_adapter_bundle_sha256(source) != digest:
        raise ValueError(f"adapter bundle changed or is corrupt: {source}")
    if os.path.lexists(target):
        raise ValueError(f"adapter target is occupied: {target}")
    os.rename(source, target)
    sync_adapter_directory(os.path.dirname(source))
    sync_adapter_directory(os.path.dirname(target))


def _get_snapshot(workspace, journal, key):
    record = journal.get(key)
    if not isinstance(record, dict) or not isinstance(record.get("present"), bool):
        raise ValueError("invalid naming metadata snapshot")
    filename = os.path.join(workspace, key + ".before")
    data, _info = _read_regular_file_bytes(
        filename,
        max_bytes=MAX_NAMING_METADATA_BYTES,
        label="naming metadata snapshot",
        unsafe_message="unsafe naming metadata snapshot",
        missing_ok=False,
    )
    if hashlib.sha256(data).hexdigest() != record.get("sha256"):
        raise ValueError("corrupt naming metadata snapshot")
    if record["present"] and (type(record.get("mode")) is not int or not 0 <= record["mode"] <= 0o7777):
        raise ValueError("invalid naming snapshot permissions")
    return data


def _restore_snapshot(target, data, record):
    present = _ensure_absent_or_regular_file(target, "unsafe naming metadata target")
    if record["present"]:
        save_adapter_publication_bytes(target, data, mode=record["mode"])
    elif present:
        os.remove(target)
        sync_adapter_directory(os.path.dirname(target))


def recover_adapter_naming_locked(models_dir, manifest_path):
    """Undo pending renames; terminal journals resume cleanup only. Caller locks."""
    _require_promotion_recovered(models_dir)
    path = os.path.join(models_dir, NAMING_PUBLICATION_JOURNAL)
    journal_read = _read_regular_file_bytes(
        path,
        max_bytes=MAX_NAMING_JOURNAL_BYTES,
        label="naming transaction journal",
        unsafe_message="unsafe naming transaction journal",
        missing_ok=True,
    )
    if journal_read is None:
        return False
    journal = _load_strict_json_bytes(
        journal_read[0],
        max_depth=MAX_NAMING_JSON_DEPTH,
        label="naming transaction journal",
    )
    if (not isinstance(journal, dict)
            or type(journal.get("version")) is not int
            or journal.get("version") not in (1, 2)
            or journal.get("manifest_path") != os.path.abspath(manifest_path)
            or journal.get("phase") not in _NAMING_JOURNAL_PHASES):
        raise ValueError("invalid naming transaction journal")
    if journal['version'] == 2 and 'aliases' not in journal:
        raise ValueError('naming alias recovery snapshot is missing')
    component = journal.get("workspace")
    _validate_name(component)
    if not component.startswith(".naming-"):
        raise ValueError("invalid naming transaction workspace")
    workspace = _get_child_path(models_dir, component)
    if is_link_or_junction(workspace):
        raise ValueError("unsafe naming workspace")
    pairs = journal.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("invalid naming transaction pairs")
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("invalid naming transaction pair")
        _validate_name(pair.get("old")); _validate_name(pair.get("new"))
        if not isinstance(pair.get("sha256"), str):
            raise ValueError("invalid naming bundle hash")
        _get_change_path(models_dir, pair, 'old')
        _get_change_path(models_dir, pair, 'new')
    for key in ("old", "new"):
        if len({os.path.normcase(pair[key]) for pair in pairs}) != len(pairs):
            raise ValueError("duplicate naming transaction path")
    history = manifest_path + ".bak." + component[1:]
    if journal["phase"] not in ("committed", "recovered"):
        _validate_writable_naming_journal(journal)
        bundle_dir = _get_child_path(workspace, "adapters")
        if not os.path.isdir(bundle_dir) or is_link_or_junction(bundle_dir):
            raise ValueError("missing naming recovery bundles")
        original_manifest = _get_snapshot(workspace, journal, "manifest")
        original_backup = _get_snapshot(workspace, journal, "backup")
        original_aliases = _get_snapshot(workspace, journal, 'aliases') if 'aliases' in journal else None
        alias_path = os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)
        if original_aliases is not None:
            _ensure_absent_or_regular_file(alias_path, 'unsafe naming alias metadata target')
        for target in (manifest_path, manifest_path + ".bak"):
            _ensure_absent_or_regular_file(target, "unsafe naming metadata target")
        history_read = _read_regular_file_bytes(
            history,
            max_bytes=MAX_NAMING_METADATA_BYTES,
            label="naming backup archive",
            unsafe_message="unsafe naming metadata target",
            missing_ok=True,
        )
        if history_read is not None:
            archived = history_read[0]
            if not journal["backup"]["present"] or archived != original_backup:
                raise ValueError("naming backup archive ownership changed")
        # Validate every original before moving any. The durable phase makes
        # cycles unambiguous: publish gathers all bundles before restore begins.
        for index, pair in enumerate(pairs):
            staged = os.path.join(bundle_dir, str(index))
            fallback = _get_change_path(models_dir, pair, "new" if journal["phase"] == "publish" else "old")
            source = staged if os.path.isdir(staged) else fallback
            if is_link_or_junction(source) or not os.path.isdir(source) or get_adapter_bundle_sha256(source) != pair["sha256"]:
                raise ValueError("naming original bundle is missing or corrupt")
        if journal["phase"] == "publish":
            for index, pair in enumerate(pairs):
                staged = os.path.join(bundle_dir, str(index))
                if not os.path.exists(staged):
                    _move_bundle(_get_change_path(models_dir, pair, "new"), staged, pair["sha256"])
            journal["phase"] = "restore"
            _write_naming_journal(journal, path)
        for index, pair in enumerate(pairs):
            staged = os.path.join(bundle_dir, str(index))
            if os.path.isdir(staged):
                _move_bundle(staged, _get_change_path(models_dir, pair, "old"), pair["sha256"])
        _restore_snapshot(manifest_path, original_manifest, journal["manifest"])
        _restore_snapshot(manifest_path + ".bak", original_backup, journal["backup"])
        if original_aliases is not None:
            _restore_snapshot(alias_path, original_aliases, journal['aliases'])
        if _ensure_absent_or_regular_file(history, "unsafe naming metadata target"):
            os.remove(history)
            sync_adapter_directory(os.path.dirname(history))
        journal["phase"] = "recovered"
        _write_naming_journal(journal, path)
    if os.path.lexists(workspace):
        if is_link_or_junction(workspace) or not os.path.isdir(workspace):
            raise ValueError("unsafe naming workspace")
        shutil.rmtree(workspace)
    sync_adapter_directory(models_dir)
    os.remove(path)
    sync_adapter_directory(models_dir)
    print(f"Naming transaction {journal['phase']}.")
    return True


def apply_adapter_naming_locked(models_dir, manifest_path, new_manifest, renames):
    """All-or-nothing rename with saved metadata; caller holds root/manifest locks."""
    _check_json_object_depth(new_manifest, MAX_NAMING_JSON_DEPTH, "naming manifest")
    _validate_existing_naming_inputs(models_dir, manifest_path)
    try:
        previous = get_resolved_adapter_manifest_rows_locked(
            models_dir, _load_manifest_rows(manifest_path))
        get_adapter_id_alias_map(previous)
        by_id = {row['id']: row for row in previous}
        updated = copy.deepcopy(new_manifest)
    except RecursionError as error:
        raise ValueError("naming manifest exceeds maximum nesting depth") from error
    new_to_old = {new: old for old, new in renames}
    for row in updated:
        old = new_to_old.get(row['id'])
        if old is not None:
            if old not in by_id:
                raise ValueError(f'Cannot rename unknown adapter ID: {old}')
            history = by_id[old].get('previous_ids', [])
            row['previous_ids'] = [*history, old]
    get_adapter_id_alias_map(updated)
    alias_registry = get_updated_adapter_alias_registry(models_dir, previous, renames)
    return _apply_adapter_changes_locked(models_dir, manifest_path, updated,
        [{"old": old, "new": new} for old, new in renames], alias_registry=alias_registry)


def apply_adapter_deletion_locked(models_dir, manifest_path, new_manifest, adapter_id):
    """Keep the bundle recoverable until manifest removal is committed."""
    if any(row.get("id") == adapter_id for row in new_manifest):
        raise ValueError("deleted adapter is still present in the new manifest")
    return _apply_adapter_changes_locked(models_dir, manifest_path, new_manifest,
        [{"old": adapter_id, "new": adapter_id, "delete": True}])


def apply_rollback_backup_deletion_locked(models_dir, manifest_path, new_manifest, adapter_id, backup_id):
    """Stage only the backup; keep it recoverable until its pointer is durably cleared."""
    entry = next((row for row in new_manifest if row.get('id') == adapter_id), None)
    if entry is None or (entry.get('promotion') or {}).get('backup_id') is not None:
        raise ValueError('rollback backup pointer must be cleared in the new manifest')
    return _apply_adapter_changes_locked(models_dir, manifest_path, new_manifest,
        [{'old': adapter_id, 'new': adapter_id, 'delete': True, 'rollback_backup': backup_id}])


def _apply_adapter_changes_locked(models_dir, manifest_path, new_manifest, changes, alias_registry=None):
    _require_promotion_recovered(models_dir)
    journal_path = os.path.join(models_dir, NAMING_PUBLICATION_JOURNAL)
    try:
        os.lstat(journal_path)
    except FileNotFoundError:
        pass
    else:
        raise ValueError("naming recovery is required first")
    manifest_bytes = _encode_strict_json_bytes(
        new_manifest,
        max_depth=MAX_NAMING_JSON_DEPTH,
        max_bytes=MAX_NAMING_METADATA_BYTES,
        label="naming manifest",
    )
    alias_bytes = None
    if alias_registry is not None:
        alias_bytes = _encode_strict_json_bytes(
            alias_registry,
            max_depth=MAX_NAMING_JSON_DEPTH,
            max_bytes=MAX_NAMING_METADATA_BYTES,
            label="naming alias registry",
        )
    pairs = [dict(change) for change in changes]
    old_paths = {os.path.normcase(_get_change_path(models_dir, pair, "old")) for pair in pairs}
    for pair in pairs:
        _validate_name(pair["old"]); _validate_name(pair["new"])
        source, target = (_get_change_path(models_dir, pair, key) for key in ("old", "new"))
        if not os.path.isdir(source) or is_link_or_junction(source):
            raise ValueError(f"adapter directory is missing or unsafe: {source}")
        if is_adapter_checkpoint_recovery_pending(source):
            raise ValueError("checkpoint recovery is required before naming")
        if os.path.lexists(target) and os.path.normcase(target) not in old_paths:
            raise ValueError(f"adapter target is occupied: {target}")
        pair["sha256"] = get_adapter_bundle_sha256(source)
    if len({os.path.normcase(p['old']) for p in pairs}) != len(pairs) or len({os.path.normcase(p['new']) for p in pairs}) != len(pairs):
        raise ValueError("duplicate naming rename paths")
    _encode_strict_json_bytes(
        pairs,
        max_depth=MAX_NAMING_JSON_DEPTH,
        max_bytes=MAX_NAMING_JOURNAL_BYTES,
        label="naming transaction pairs",
    )
    metadata_targets = [('manifest', manifest_path), ('backup', manifest_path + '.bak')]
    if alias_registry is not None:
        metadata_targets.append(('aliases', os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)))
    captured = {}
    for key, target in metadata_targets:
        read_result = _read_regular_file_bytes(
            target,
            max_bytes=MAX_NAMING_METADATA_BYTES,
            label="naming metadata target",
            unsafe_message="unsafe naming metadata target",
            missing_ok=True,
        )
        if read_result is None:
            captured[key] = (False, b"", None)
        else:
            data, opened = read_result
            captured[key] = (True, data, stat.S_IMODE(opened.st_mode))
    journal_records = {
        key: {"present": present, "sha256": hashlib.sha256(data).hexdigest(), "mode": mode}
        for key, (present, data, mode) in captured.items()
    }
    _validate_writable_naming_journal({
        "version": 2 if alias_registry is not None else 1,
        "phase": "collect",
        "workspace": ".naming-00000000",
        "manifest_path": os.path.abspath(manifest_path),
        "pairs": pairs,
        **journal_records,
    })
    workspace = tempfile.mkdtemp(prefix=".naming-", dir=models_dir)
    try:
        journal: dict[str, Any] = {"version": 2 if alias_registry is not None else 1, "phase": "collect", "workspace": os.path.basename(workspace),
                   "manifest_path": os.path.abspath(manifest_path), "pairs": pairs, **journal_records}
        _validate_writable_naming_journal(journal)
        os.mkdir(_get_child_path(workspace, "adapters"))
        snapshots = {}
        for key, _target in metadata_targets:
            present, data, mode = captured[key]
            snapshots[key] = data
            save_adapter_publication_bytes(os.path.join(workspace, key + ".before"), data)
        history = manifest_path + ".bak." + os.path.basename(workspace)[1:]
        if os.path.lexists(history):
            raise FileExistsError("naming backup archive already exists")
        for pair in pairs:
            sync_adapter_tree(_get_change_path(models_dir, pair, "old"))
        sync_adapter_directory(workspace)
        sync_adapter_directory(models_dir)
        _write_naming_journal(journal, journal_path)
        try:
            if journal["backup"]["present"]:
                save_adapter_publication_bytes(history, snapshots["backup"], mode=journal["backup"]["mode"])
            save_adapter_publication_bytes(manifest_path + ".bak", snapshots["manifest"], mode=journal["manifest"]["mode"])
            for index, pair in enumerate(pairs):
                _move_bundle(_get_change_path(models_dir, pair, "old"), os.path.join(workspace, "adapters", str(index)), pair["sha256"])
            journal["phase"] = "publish"
            _write_naming_journal(journal, journal_path)
            for index, pair in enumerate(pairs):
                if not pair.get("delete", False):
                    _move_bundle(os.path.join(workspace, "adapters", str(index)), _get_change_path(models_dir, pair, "new"), pair["sha256"])
            save_adapter_publication_bytes(manifest_path, manifest_bytes, mode=journal["manifest"]["mode"])
            if alias_bytes is not None:
                alias_path = os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)
                mode = journal['aliases']['mode'] if journal['aliases']['present'] else None
                save_adapter_publication_bytes(alias_path, alias_bytes, mode=mode)
            journal["phase"] = "committed"
            _write_naming_journal(journal, journal_path)
        except BaseException:
            recover_adapter_naming_locked(models_dir, manifest_path)
            raise
        recover_adapter_naming_locked(models_dir, manifest_path)
    finally:
        if not os.path.lexists(journal_path) and os.path.isdir(workspace) and not is_link_or_junction(workspace):
            shutil.rmtree(workspace)
