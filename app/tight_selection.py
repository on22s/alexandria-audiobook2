"""Plan one selection row. Truncated tags are read-only historical hints."""
import hashlib
import json
from pathlib import Path
import re
import sys

from experiments.provenance import file_sha256
from experiments.verify_adapter_identity import get_completed_identity_gate
from json_metadata import get_unique_json_object


def get_selection_input(trained_zip, source_dir, seed):
    """Bind the full local names and archive bytes without publishing the names."""
    inputs = [Path(trained_zip).name, Path(source_dir).name, file_sha256(trained_zip), seed]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _read_receipt(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=get_unique_json_object)


def get_selection_key(identity, lines, seed):
    return f"selection_{identity}_{lines}_s{seed}"


def _read_build(path, seed):
    build = _read_receipt(path)
    if (not isinstance(build, dict) or type(build.get("seed")) is not int
            or build.get("seed") != seed or not isinstance(build.get("arms"), dict)
            or not all(isinstance(build["arms"].get(name), dict) for name in ("control", "tight"))):
        raise ValueError("invalid selection build")
    return build


def save_selection_input(runtime, tag, trained_zip, source_dir, seed, lines):
    """Stamp only the build that just succeeded under this input's planned key."""
    from utils import atomic_json_write

    identity = get_selection_input(trained_zip, source_dir, seed)
    if tag != get_selection_key(identity, lines, seed):
        raise SystemExit("Selection input changed during build")
    path = runtime / "tight_selection" / tag / "arms.json"
    build = _read_build(path, seed)
    if "selection_input" in build:
        raise SystemExit("Refusing to relabel an existing selection")
    build["selection_input"] = identity
    atomic_json_write(build, path)


def _get_measured_score(runtime, tag, arm, lines):
    """Require the measured inputs, including the adapter and held-out clips."""
    data = runtime / "tight_selection" / tag / arm
    gate = runtime / "experiments" / f"tight_gate__{tag}__{arm}.json"
    try:
        receipt = _read_receipt(gate)
        checked = get_completed_identity_gate(gate, data / "adapter", data, lines)
        if receipt == checked:
            return checked["median_ecapa"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        pass
    return None


def get_selection_plan(runtime, dataset, trained_zip, source_dir, seed, lines, arm):
    """Return a safe write key and pending arms, or reuse a complete historical set."""
    identity = get_selection_input(trained_zip, source_dir, seed)
    stem = re.sub(rb"[^A-Za-z0-9]", b"_", dataset.removesuffix(".zip").encode())[:60]
    legacy = f"{stem.decode()}_s{seed}"
    fresh = get_selection_key(identity, lines, seed)
    required = ("control", "tight") if arm == "pair" else ("tight", arm)
    for tag in (legacy, fresh):
        directory = runtime / "tight_selection" / tag
        try:
            build = _read_build(directory / "arms.json", seed)
            if build.get("selection_input") != identity:
                raise ValueError("selection inputs do not match")
        except (OSError, ValueError, RecursionError) as error:
            if tag == legacy:
                continue
            if directory.exists():
                raise SystemExit(f"Refusing unverified selection directory {tag}") from error
            return fresh, required if arm == "pair" else ()

        pending = tuple(name for name in required if not isinstance(build["arms"].get(name), dict)
                        or _get_measured_score(runtime, tag, name, lines) is None)
        if not pending:
            return tag, ()
        if tag == fresh:
            if arm != "pair" and "tight" in pending:
                return fresh, ()
            return fresh, pending


if __name__ == "__main__":
    dataset, trained_zip, source_dir, seed, lines, arm = sys.argv[1:]
    runtime = Path("ab_test_runtime")
    if arm == "record":
        save_selection_input(runtime, dataset, trained_zip, source_dir, int(seed), int(lines))
    else:
        key, arms = get_selection_plan(runtime, dataset, trained_zip, source_dir,
                                       int(seed), int(lines), arm)
        print(key, *arms)
