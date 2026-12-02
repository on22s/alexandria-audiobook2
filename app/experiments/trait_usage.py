"""Provider token evidence for trait experiment scoring."""

import hashlib
import json
import os
import re
from pathlib import Path

from generation_checkpoint_deltas import (
    get_generation_delta_checkpoint_revision, load_generation_delta_checkpoint,
)
from json_metadata import get_unique_json_object
from utils import atomic_json_write

CHECKPOINT_SUFFIX = ".json.threepass_checkpoint.json"
USAGE_COUNTS = re.compile(r"prompt=([0-9]+)[ \t]+completion=([0-9]+)")


def get_usage_path(directory, checkpoint_path):
    trial = Path(checkpoint_path).name.removesuffix(CHECKPOINT_SUFFIX)
    return Path(directory) / f"{trial}.usage.json"


def get_checkpoint_usage_digest(checkpoint_path, checkpoint=None):
    if checkpoint is None:
        checkpoint = load_generation_delta_checkpoint(str(checkpoint_path))
    if checkpoint.get("stage") != "done":
        raise ValueError(f"{Path(checkpoint_path).name}: usage requires a completed checkpoint")
    # Hash the resolved document, including all replayed deltas.
    payload = json.dumps(checkpoint, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def get_usage_total(records, name):
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name}: no usable token counts")
    total = 0
    for record in records:
        if not isinstance(record, list) or len(record) != 2 or any(
                type(value) is not int or value < 0 for value in record):
            raise ValueError(f"{name}: incomplete token counts")
        total += sum(record)
    if total <= 0:
        raise ValueError(f"{name}: no usable token counts")
    return total


def save_usage_file(path, checkpoint_digest, attempts):
    if not isinstance(checkpoint_digest, str) or not re.fullmatch("[0-9a-f]{64}", checkpoint_digest):
        raise ValueError(f"{path.name}: usage requires a completed checkpoint digest")
    records = [[attempt.get("prompt_tokens"), attempt.get("completion_tokens")]
               for attempt in attempts
               if attempt.get("error") is None or attempt.get("provider_response_received") is True]
    get_usage_total(records, path.name)
    atomic_json_write({
        "version": 2,
        "checkpoint_sha256": checkpoint_digest,
        "provider_tokens": records,
    }, path, allow_nonatomic_fallback=False)


def get_legacy_usage_revision(directory, checkpoint_path):
    usage_path = get_usage_path(directory, checkpoint_path)
    if os.path.lexists(usage_path):
        return None
    legacy_path = get_legacy_log_path(directory, checkpoint_path)
    try:
        stat = legacy_path.stat()
    except FileNotFoundError as exc:
        raise ValueError(f"{legacy_path.name}: missing token log") from exc
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            get_generation_delta_checkpoint_revision(checkpoint_path))


def get_legacy_log_path(directory, checkpoint_path):
    trial = Path(checkpoint_path).name.removesuffix(CHECKPOINT_SUFFIX)
    return Path(directory) / f"{trial}.log"


def get_log_tokens(directory, checkpoint_path, checkpoint=None, allow_legacy=True):
    usage_path = get_usage_path(directory, checkpoint_path)
    try:
        usage = json.loads(usage_path.read_text(encoding="utf-8"),
                           object_pairs_hook=get_unique_json_object)
    except FileNotFoundError:
        if usage_path.is_symlink():
            raise ValueError(f"{usage_path.name}: missing usage file target") from None
        if not allow_legacy:
            raise ValueError(f"{usage_path.name}: usage file changed during scoring") from None
    except ValueError as exc:
        raise ValueError(f"{usage_path.name}: invalid usage file: {exc}") from exc
    else:
        if (not isinstance(usage, dict)
                or set(usage) != {"version", "checkpoint_sha256", "provider_tokens"}
                or type(usage["version"]) is not int or usage["version"] != 2):
            raise ValueError(f"{usage_path.name}: invalid usage file")
        if usage["checkpoint_sha256"] != get_checkpoint_usage_digest(checkpoint_path, checkpoint):
            raise ValueError(f"{usage_path.name}: usage does not match the completed checkpoint")
        return get_usage_total(usage["provider_tokens"], usage_path.name)

    legacy_path = get_legacy_log_path(directory, checkpoint_path)
    total = 0
    try:
        with legacy_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = line.strip()
                if not record:
                    continue
                counts = USAGE_COUNTS.fullmatch(record.removeprefix("tokens:").strip())
                if counts is None:
                    location = f"{legacy_path.name}:{line_number}"
                    if record.startswith(("tokens:", "prompt=", "completion=")):
                        raise ValueError(f"{location}: incomplete token counts")
                    raise ValueError(f"{location}: expected a verified count-only log. "
                                     "Use a captured Pass 2 usage file for new runs.")
                total += int(counts[1]) + int(counts[2])
    except FileNotFoundError as exc:
        raise ValueError(f"{legacy_path.name}: missing token log") from exc
    if total <= 0:
        raise ValueError(f"{legacy_path.name}: no usable token counts")
    return total
