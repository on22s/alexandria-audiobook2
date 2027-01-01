"""Durable indexed checkpoint changes, including edits and cursor rewinds."""
from json_depth import CHECKPOINT_MAX_JSON_DEPTH, load_bounded, loads_bounded
import copy
import hashlib
import json
from pathlib import Path
import uuid

from generation_checkpoint_shards import (
    get_generation_shard_directory, _get_shard_versions)
from file_access import explain_long_path
from run_spec_receipt import CHECKPOINT_DIGEST
from utils import atomic_json_write, file_lock

STORAGE = "indexed-checkpoint-deltas-v1"


def _get_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _get_version(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _get_changes(previous, current):
    changes = {}
    for key, value in current.items():
        old = previous.get(key)
        if key in previous and old == value:
            continue
        if isinstance(old, list) and isinstance(value, list):
            changes[key] = {"length": len(value), "entries": {
                str(index): entry for index, entry in enumerate(value)
                if index >= len(old) or entry != old[index]}}
        else:
            changes[key] = {"value": value}
    return {"fields": changes, "removed": sorted(previous.keys() - current.keys())}


def _apply_changes(previous, changes, *, copy_previous=True):
    if (not isinstance(changes, dict) or set(changes) != {"fields", "removed"}
            or not isinstance(changes["fields"], dict)
            or not isinstance(changes["removed"], list)
            or any(not isinstance(key, str) for key in changes["removed"])):
        raise ValueError("Invalid checkpoint delta fields")
    result = copy.deepcopy(previous) if copy_previous else dict(previous)
    for key in changes["removed"]:
        if key not in result or key in changes["fields"]:
            raise ValueError("Invalid checkpoint delta removal")
        del result[key]
    for key, change in changes["fields"].items():
        if not isinstance(change, dict):
            raise ValueError("Invalid checkpoint delta change")
        if set(change) == {"value"}:
            result[key] = copy.deepcopy(change["value"])
            continue
        if (set(change) != {"length", "entries"}
                or type(change["length"]) is not int or change["length"] < 0
                or not isinstance(change["entries"], dict)
                or not isinstance(result.get(key), list)):
            raise ValueError("Invalid indexed checkpoint delta")
        old = result[key]
        length = change["length"]
        entries = change["entries"]
        for index in entries:
            if (not index.isascii() or not index.isdigit()
                    or str(int(index)) != index or int(index) >= length):
                raise ValueError("Invalid checkpoint delta index")
        if any(str(index) not in entries for index in range(len(old), length)):
            raise ValueError("Checkpoint delta omits appended entries")
        result[key] = [copy.deepcopy(entries[str(index)]) if str(index) in entries
                       else old[index] for index in range(length)]
    return result


def _read_json(path):
    with path.open(encoding="utf-8") as stream:
        return load_bounded(stream, max_depth=CHECKPOINT_MAX_JSON_DEPTH)


def _load_checkpoint(path):
    return _replay_checkpoint(path, _read_json(path), _read_json)


def _replay_checkpoint(path, header, read_json):
    if not isinstance(header, dict):
        raise ValueError("Checkpoint must be an object")
    if header.get("storage") != STORAGE:
        return header, None, None, None
    base = header.get("base")
    if not isinstance(base, dict) or header.get("sha256") != _get_digest(base):
        raise ValueError("Checkpoint base digest mismatch")
    directory = get_generation_shard_directory(path, header)
    versions = _get_shard_versions(directory)
    current, digest = base, header["sha256"]
    for index in range(len(versions)):
        record = read_json(directory / f"{index:08d}.json")
        if (not isinstance(record, dict)
                or set(record) != {"changes", "previous", "sha256"}
                or record["previous"] != digest
                or record["sha256"] != _get_digest({
                    "changes": record["changes"], "previous": digest})):
            raise ValueError("Checkpoint delta digest mismatch")
        # Replay owns the parsed base and all intermediate documents; nothing
        # escapes until the verified final result. Retain the default detached
        # copy for other callers, but do not clone unchanged state per record.
        current = _apply_changes(current, record["changes"], copy_previous=False)
        if current.get(CHECKPOINT_DIGEST) != base.get(CHECKPOINT_DIGEST):
            raise ValueError("Checkpoint delta changes the admitted run spec")
        digest = record["sha256"]
    if versions != _get_shard_versions(directory):
        raise ValueError("Checkpoint deltas changed while reading")
    return current, directory, versions, digest


def get_generation_delta_checkpoint_revision(path):
    """Identify the current header and the committed parts of its active epoch."""
    path = Path(path)
    version = _get_version(path)
    with path.open(encoding="utf-8") as stream:
        header = load_bounded(stream, max_depth=CHECKPOINT_MAX_JSON_DEPTH)
    parts = None
    if isinstance(header, dict) and header.get("storage") == STORAGE:
        parts = _get_shard_versions(get_generation_shard_directory(path, header))
    if _get_version(path) != version:
        raise ValueError(f"{path.name}: checkpoint changed while reading its revision")
    return version, parts


def get_generation_checkpoint_snapshot(path):
    """Read a stable, confined batch checkpoint without acquiring a writer claim."""
    from direct_path_admission import is_plain_path
    from project_scope_files import MAX_SCRIPT_BYTES, capture_scope_file
    from script_selection_binding import _unique_pairs

    path = Path(path).absolute()
    if not is_plain_path(path):
        raise ValueError("Generation checkpoint must use a plain path.")
    if not path.parent.exists():
        return None, None
    proof, raw = capture_scope_file(path.parent, path.name, limit=MAX_SCRIPT_BYTES, include_bytes=True)
    if raw is None:
        return None, None

    def read_part(part):
        _, raw_part = capture_scope_file(path.parent, part.relative_to(path.parent).as_posix(),
                                         limit=MAX_SCRIPT_BYTES, include_bytes=True)
        if raw_part is None:
            raise ValueError("Generation checkpoint delta disappeared while reading.")
        return loads_bounded(raw_part, max_depth=CHECKPOINT_MAX_JSON_DEPTH, object_pairs_hook=_unique_pairs)

    header = loads_bounded(raw, max_depth=CHECKPOINT_MAX_JSON_DEPTH, object_pairs_hook=_unique_pairs)
    current, _, _, digest = _replay_checkpoint(path, header, read_part)
    if _get_version(path) != tuple(proof["file_version"]):
        raise ValueError("Generation checkpoint changed while reading.")
    return current, digest or proof["sha256"]


def load_generation_delta_checkpoint(path, *, locked=False):
    """Replay committed changes; callers already holding the lock say so."""
    if locked:
        return _load_checkpoint(Path(path))[0]
    data = load_generation_checkpoint_document(path)
    if not isinstance(data, dict):
        raise ValueError("Checkpoint must be an object")
    return data


def load_generation_checkpoint_document(path):
    """Read result JSON unchanged, or replay an indexed checkpoint document."""
    # A legacy atomic snapshot needs no replay lock or new lock-file artifact.
    with Path(path).open(encoding="utf-8") as stream:
        header = load_bounded(stream, max_depth=CHECKPOINT_MAX_JSON_DEPTH)
    if not isinstance(header, dict) or header.get("storage") != STORAGE:
        return header
    with file_lock(path):
        return _load_checkpoint(Path(path))[0]


class GenerationCheckpointDeltas:
    """Serialize only changed indexed entries; retain atomic fsync per unit."""
    def __init__(self, path, *, reset=False):
        self.path = Path(path)
        self.reset = reset
        self.current = None
        self.directory = None
        self.versions = None
        self.header_version = None
        self.digest = None

    @explain_long_path()
    def save_checkpoint(self, data, *, compact=False):
        if not isinstance(data, dict):
            raise ValueError("Checkpoint must be an object")
        with file_lock(self.path):
            version = _get_version(self.path) if self.path.exists() else None
            if self.reset:
                self.current, self.directory, self.versions, self.digest = None, None, None, None
            elif (self.current is None or version != self.header_version
                    or (self.directory is not None
                        and _get_shard_versions(self.directory) != self.versions)):
                if version is None:
                    self.current, self.directory, self.versions, self.digest = None, None, None, None
                else:
                    self.current, self.directory, self.versions, self.digest = _load_checkpoint(self.path)
            if self.directory is not None and self.current is not None and self.current.get(CHECKPOINT_DIGEST) != data.get(CHECKPOINT_DIGEST):
                # Never write a new binding into the delta chain of an older
                # or upgraded seed. The new base must authenticate every delta.
                self.directory, self.versions, self.digest = None, None, None
            try:
                if compact:
                    atomic_json_write(data, str(self.path), allow_nonatomic_fallback=False)
                    self.directory, self.versions, self.digest = None, None, None
                elif self.directory is None:
                    directory = self.path.with_name(self.path.name + ".parts-" + uuid.uuid4().hex)
                    directory.mkdir()
                    digest = _get_digest(data)
                    atomic_json_write({"storage": STORAGE, "base": data,
                                       "directory": directory.name, "sha256": digest}, str(self.path), allow_nonatomic_fallback=False)
                    self.directory, self.digest = directory, digest
                else:
                    changes = _get_changes(self.current, data)
                    if changes["fields"] or changes["removed"]:
                        record = {"changes": changes, "previous": self.digest}
                        digest = _get_digest(record)
                        versions = self.versions if self.versions is not None else _get_shard_versions(self.directory)
                        atomic_json_write(dict(record, sha256=digest), str(
                            self.directory / f"{len(versions):08d}.json"), allow_nonatomic_fallback=False)
                        self.digest = digest
                self.current = copy.deepcopy(data)
                self.reset = False
                self.header_version = _get_version(self.path)
                self.versions = (_get_shard_versions(self.directory)
                                 if self.directory is not None else None)
            except BaseException:
                # An atomic publication may have succeeded before a durability error.
                self.current = None
                raise
