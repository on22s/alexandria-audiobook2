"""Plan one selection row. Separate build directories from gate lengths."""
from json_depth import loads_bounded
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

from link_check import is_link_or_junction
from experiments.provenance import file_sha256
from experiments.verify_adapter_identity import get_completed_identity_gate
from json_metadata import get_unique_json_object

_ADAPTER_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "training_meta.json",
    "ref_sample.wav",
)


class SelectionPlanError(RuntimeError):
    """Per-row planning, publication, or recovery refusal."""


def get_selection_input(trained_zip, source_dir, seed):
    """Bind the full local names and archive bytes without publishing the names."""
    if not str(trained_zip).strip() or not str(source_dir).strip():
        raise SelectionPlanError("Missing trained archive or source directory")
    try:
        digest = file_sha256(trained_zip)
    except OSError as error:
        raise SelectionPlanError(f"Cannot read trained archive {trained_zip}: {error}") from error
    inputs = [Path(trained_zip).name, Path(source_dir).name, digest, seed]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _read_receipt(path):
    return loads_bounded(path.read_text(encoding="utf-8"), object_pairs_hook=get_unique_json_object)


def get_build_key(identity, seed):
    """Return the shared build directory name for one input and seed."""
    return f"selection_{identity}_s{seed}"


def get_legacy_tag(dataset, seed):
    stem = re.sub(rb"[^A-Za-z0-9]", b"_", dataset.removesuffix(".zip").encode())[:60]
    return f"{stem.decode()}_s{seed}"


def get_gate_key(identity, lines, seed):
    """Return the measurement artifact key for one input, gate length, and seed."""
    return f"selection_{identity}_l{lines}_s{seed}"


def read_selection_build(path, seed=None):
    build = _read_receipt(path)
    if (not isinstance(build, dict) or type(build.get("seed")) is not int
            or (seed is not None and build["seed"] != seed) or not isinstance(build.get("arms"), dict)
            or not all(isinstance(build["arms"].get(name), dict) for name in ("control", "tight"))):
        raise ValueError("invalid selection build")
    return build


def _is_arm_built(directory, build, arm):
    return isinstance(build["arms"].get(arm), dict) and (directory / arm).is_dir()


def _read_verified_build(directory, identity, seed):
    build = read_selection_build(directory / "arms.json", seed)
    if build.get("selection_input") != identity:
        raise ValueError("selection inputs do not match")
    if not all((directory / name).is_dir() for name in ("control", "tight")):
        raise ValueError("missing selection arm directory")
    return build


def publish_selection_build(runtime, stage, tag, trained_zip, source_dir, seed, dataset=None):
    """Stamp a staged build and publish it atomically under its planned build key."""
    from utils import atomic_json_write

    identity = get_selection_input(trained_zip, source_dir, seed)
    if tag != get_build_key(identity, seed):
        raise SelectionPlanError("Selection input changed during build")
    stage_path = Path(stage)
    try:
        build = read_selection_build(stage_path / "arms.json", seed)
        if not all((stage_path / name).is_dir() for name in ("control", "tight")):
            raise ValueError("missing selection arm directory")
    except (OSError, ValueError, RecursionError) as error:
        raise SelectionPlanError(f"Invalid staged selection build for {tag}") from error
    if "selection_input" in build:
        raise SelectionPlanError("Refusing to relabel an existing selection")
    build["selection_input"] = identity
    build["legacy_tag"] = get_legacy_tag(dataset or Path(trained_zip).name, seed)
    atomic_json_write(build, stage_path / "arms.json", allow_nonatomic_fallback=False)
    final = Path(runtime) / "tight_selection" / tag
    final.parent.mkdir(parents=True, exist_ok=True)
    # A competing campaign can publish between the existence check and rename.
    if not final.exists():
        try:
            stage_path.rename(final)
            return
        except OSError as error:
            if not final.exists():
                raise SelectionPlanError(f"Failed to publish selection {tag}: {error}") from error
    try:
        _read_verified_build(final, identity, seed)
    except (OSError, ValueError, RecursionError) as error:
        raise SelectionPlanError(f"Refusing to overwrite existing selection {tag}") from error
    shutil.rmtree(stage_path)


def prepare_extension_build(runtime, tag, trained_zip, source_dir, seed, arm):
    """Reset a partial extension arm in a verified build directory before rebuilding."""
    from utils import atomic_json_write

    if arm not in ("half", "middle"):
        raise ValueError(f"unsupported extension arm: {arm}")
    identity = get_selection_input(trained_zip, source_dir, seed)
    directory = Path(runtime) / "tight_selection" / tag
    arms_path = directory / "arms.json"
    try:
        build = _read_verified_build(directory, identity, seed)
    except (OSError, ValueError, RecursionError) as error:
        raise SelectionPlanError(f"Refusing unverified selection directory {tag}") from error
    ext_dir = directory / arm
    if ext_dir.is_dir() and not is_link_or_junction(ext_dir):
        shutil.rmtree(ext_dir)
    elif ext_dir.exists() or is_link_or_junction(ext_dir):
        ext_dir.unlink()
    if arm in build["arms"]:
        del build["arms"][arm]
        atomic_json_write(build, arms_path, allow_nonatomic_fallback=False)


def _get_measured_score(runtime, build_tag, gate_tag, arm, lines, *, check_legacy=False):
    """Require the measured inputs, including the adapter and held-out clips."""
    runtime_path = Path(runtime)
    data = runtime_path / "tight_selection" / build_tag / arm
    candidates = [runtime_path / "experiments" / f"tight_gate__{gate_tag}__{arm}.json"]
    if check_legacy:
        candidates.append(runtime_path / "experiments" / f"tight_gate__{build_tag}__{arm}.json")
    for gate in candidates:
        try:
            receipt = _read_receipt(gate)
            checked = get_completed_identity_gate(gate, data / "adapter", data, lines)
            if receipt == checked:
                return checked["median_ecapa"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            pass
    return None


def get_selection_plan(runtime, dataset, trained_zip, source_dir, seed, lines, arm):
    """Return (build_tag, gate_tag, build_action, pending_arms) for one row."""
    if arm not in ("pair", "half", "middle"):
        raise ValueError(f"unsupported selection arm: {arm}")
    if not str(dataset).strip():
        raise SelectionPlanError("Dataset name is empty")
    runtime_path = Path(runtime)
    identity = get_selection_input(trained_zip, source_dir, seed)
    legacy = get_legacy_tag(dataset, seed)
    fresh = get_build_key(identity, seed)
    gate_key = get_gate_key(identity, lines, seed)
    required = ("control", "tight") if arm == "pair" else ("tight", arm)
    for tag in (legacy, fresh):
        directory = runtime_path / "tight_selection" / tag
        try:
            build = _read_verified_build(directory, identity, seed)
        except (OSError, ValueError, RecursionError) as error:
            if tag == legacy:
                continue
            if directory.exists():
                raise SelectionPlanError(f"Refusing unverified selection directory {tag}") from error
            if arm == "pair":
                return fresh, gate_key, "build", required
            return fresh, gate_key, "reuse", ()

        pending = tuple(
            name for name in required
            if not _is_arm_built(directory, build, name)
            or _get_measured_score(runtime_path, tag, gate_key, name, lines, check_legacy=(tag == legacy)) is None
        )
        if not pending:
            return tag, gate_key, "reuse", ()
        if arm != "pair" and "tight" in pending:
            return tag, gate_key, "reuse", ()
        build_action = "reuse" if arm == "pair" or _is_arm_built(directory, build, arm) else "build"
        return tag, gate_key, build_action, pending


def _has_complete_adapter(adapter_dir):
    return adapter_dir.is_dir() and all((adapter_dir / name).is_file() for name in _ADAPTER_FILES)


def _run_training_command(command, log_handle, lock_fd=None):
    argv = list(command)
    if os.name == "nt" and os.path.isfile(argv[0]):
        with open(argv[0], "rb") as handle:
            if handle.read(2) == b"#!":
                argv = [shutil.which("sh") or "sh", *argv]
    if lock_fd is not None and os.name != "nt":
        return subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
            pass_fds=(lock_fd,),
        ).returncode
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        check=False,
    ).returncode


def _find_output_dir_arg(argv):
    matches = []
    for index, token in enumerate(argv):
        if token == "--output_dir":
            if index + 1 >= len(argv):
                raise SelectionPlanError("Missing value for --output_dir")
            matches.append((index + 1, False, argv[index + 1]))
        elif token.startswith("--output_dir="):
            matches.append((index, True, token.split("=", 1)[1]))
    if len(matches) > 1:
        raise SelectionPlanError("Ambiguous --output_dir in training command")
    return matches[0] if matches else None


def _get_adapter_folders(adapter_dir):
    """-> the rows of os.walk(), top folder first, without the folders behind links.

    os.walk() enters a Windows junction even with `followlinks=False`. A cleanup
    would then delete files of another folder.
    """
    rows = []
    for root, dirs, files in os.walk(adapter_dir, followlinks=False):
        rows.append((root, list(dirs), files))
        dirs[:] = [name for name in dirs if not is_link_or_junction(Path(root) / name)]
    return rows


def _snapshot_adapter_entries(adapter_dir):
    if not adapter_dir.is_dir() or is_link_or_junction(adapter_dir):
        return None
    entries = set()
    for root, dirs, files in _get_adapter_folders(adapter_dir):
        rel_root = Path(root).relative_to(adapter_dir)
        for name in dirs:
            entries.add(rel_root / name)
        for name in files:
            entries.add(rel_root / name)
    return entries


def _cleanup_new_adapter_entries(adapter_dir, preexisting):
    if is_link_or_junction(adapter_dir) or not adapter_dir.is_dir():
        return
    if preexisting is None:
        shutil.rmtree(adapter_dir)
        return
    for root, dirs, files in reversed(_get_adapter_folders(adapter_dir)):
        rel_root = Path(root).relative_to(adapter_dir)
        for name in files:
            rel = rel_root / name
            if rel not in preexisting:
                (Path(root) / name).unlink()
        for name in dirs:
            rel = rel_root / name
            path = Path(root) / name
            if rel not in preexisting:
                if is_link_or_junction(path):
                    path.unlink()
                else:
                    path.rmdir()


def _publish_staged_adapter(stage_dir, adapter_dir):
    if is_link_or_junction(adapter_dir):
        raise SelectionPlanError(f"Refusing symlinked or junction adapter directory {adapter_dir}")
    if adapter_dir.exists() and not adapter_dir.is_dir():
        raise SelectionPlanError(f"Refusing non-directory adapter path {adapter_dir}")
    backup_dir = None
    if adapter_dir.exists():
        backup_dir = adapter_dir.parent / f".adapter_backup_{uuid.uuid4().hex}"
        os.rename(adapter_dir, backup_dir)
    try:
        os.rename(stage_dir, adapter_dir)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not os.path.lexists(adapter_dir):
            os.rename(backup_dir, adapter_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)


def ensure_arm_adapter(runtime, tag, arm, log_path, command):
    """Coordinate per-arm adapter training so competing campaigns reuse one adapter."""
    from utils import file_lock

    if arm not in ("control", "tight", "half", "middle"):
        raise ValueError(f"unsupported selection arm: {arm}")
    if not command:
        raise ValueError("training command is empty")
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        raise SelectionPlanError(f"Invalid selection tag {tag}")
    build_dir = Path(runtime) / "tight_selection" / tag
    arm_dir = build_dir / arm
    if not arm_dir.is_dir():
        raise SelectionPlanError(f"Missing selection arm directory {tag}/{arm}")
    adapter_dir = arm_dir / "adapter"
    log_target = Path(log_path)
    lock_path = build_dir / f".train_{arm}.lock"
    with open(lock_path, "a+b") as lock_handle:
        with file_lock(build_dir / f".train_{arm}", timeout=float("inf"),
                       lock_handle=lock_handle):
            if _has_complete_adapter(adapter_dir):
                return False, 0, True
            run_argv = list(command)
            output_match = _find_output_dir_arg(run_argv)
            stage_root = None
            stage_dir = None
            preexisting_existed = os.path.lexists(adapter_dir)
            preexisting_entries = None
            lock_fd = lock_handle.fileno() if os.name != "nt" else None
            try:
                if output_match is not None:
                    out_index, has_equals, out_value = output_match
                    if Path(os.path.abspath(out_value)) != Path(os.path.abspath(adapter_dir)):
                        raise SelectionPlanError(
                            "Training command --output_dir does not match arm adapter directory"
                        )
                    if is_link_or_junction(adapter_dir):
                        raise SelectionPlanError(f"Refusing symlinked or junction adapter directory {tag}/{arm}")
                    if adapter_dir.exists() and not adapter_dir.is_dir():
                        raise SelectionPlanError(f"Refusing non-directory adapter path {tag}/{arm}")
                    stage_root = Path(tempfile.mkdtemp(prefix=".adapter_stage_", dir=arm_dir))
                    stage_dir = stage_root / "adapter"
                    stage_dir.mkdir()
                    run_argv[out_index] = f"--output_dir={stage_dir}" if has_equals else str(stage_dir)
                else:
                    preexisting_entries = (
                        _snapshot_adapter_entries(adapter_dir) if preexisting_existed else None
                    )
                log_target.parent.mkdir(parents=True, exist_ok=True)
                with open(log_target, "wb") as log_handle:
                    trc = _run_training_command(run_argv, log_handle, lock_fd=lock_fd)
                if stage_dir is not None:
                    if trc != 0:
                        return True, trc, False
                    if not _has_complete_adapter(stage_dir):
                        return True, 0, False
                    _publish_staged_adapter(stage_dir, adapter_dir)
                    return True, 0, True
                if trc != 0:
                    if preexisting_existed:
                        if preexisting_entries is not None:
                            _cleanup_new_adapter_entries(adapter_dir, preexisting_entries)
                    else:
                        _cleanup_new_adapter_entries(adapter_dir, None)
                    return True, trc, False
                return True, 0, _has_complete_adapter(adapter_dir)
            finally:
                if stage_root is not None and stage_root.exists():
                    shutil.rmtree(stage_root)


def _main(argv):
    runtime = Path("ab_test_runtime")
    command = argv[0]
    try:
        if command == "plan":
            dataset, trained_zip, source_dir, seed, lines, arm = argv[1:]
            build_tag, gate_tag, build_action, pending = get_selection_plan(
                runtime, dataset, trained_zip, source_dir, int(seed), int(lines), arm
            )
            print(build_tag, gate_tag, build_action, *pending)
        elif command == "publish":
            stage, tag, trained_zip, source_dir, seed, dataset = argv[1:]
            publish_selection_build(runtime, stage, tag, trained_zip, source_dir, int(seed), dataset)
        elif command == "prepare":
            tag, trained_zip, source_dir, seed, arm = argv[1:]
            prepare_extension_build(runtime, tag, trained_zip, source_dir, int(seed), arm)
        elif command == "train":
            if len(argv) < 6 or argv[4] != "--":
                raise ValueError("train requires tag arm log_path -- command...")
            tag, arm, log_path = argv[1:4]
            trained, trc, ready = ensure_arm_adapter(runtime, tag, arm, log_path, argv[5:])
            if trained:
                ts = datetime.now().astimezone().isoformat(timespec="seconds")
                print(f"[{ts}] TRAIN {tag}/{arm} rc={trc}", flush=True)
            if not ready:
                print("  no adapter", flush=True)
                raise SystemExit(3)
        else:
            raise ValueError(f"unsupported command: {command}")
    except SelectionPlanError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    _main(sys.argv[1:])
