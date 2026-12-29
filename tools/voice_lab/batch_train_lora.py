#!/usr/bin/env python3
"""
batch_train_lora.py — Train a LoRA adapter for every narrator zip in a directory.

Reads all .zip files from --zips_dir (defaults to the _deduped folder), extracts
each one, runs train_lora.py with early stopping at --target_loss, saves the
adapter, updates the manifest, then cleans up. Fully resumable: skips any narrator
whose adapter already exists in --models_dir.

Usage:
    python batch_train_lora.py [options]

    # Dry-run — list what would be trained:
    python batch_train_lora.py --dry_run

    # Full run with defaults:
    python batch_train_lora.py

    # Custom zips folder:
    python batch_train_lora.py --zips_dir /path/to/my/zips
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

REPO2_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP_DIR = os.path.join(REPO2_DIR, "app")
sys.path.insert(0, REPO2_DIR)
sys.path.insert(0, APP_DIR)
from app_venv import get_app_python
from batch_adapter_registration import (
    get_batch_registration_intent, apply_batch_registration_intent,
    get_batch_registration_entry, save_batch_registration_entry, clear_batch_registration_intent,
    acquire_batch_registration_lease, restart_incomplete_batch_registration, BATCH_OWNERSHIP_PROTOCOL,
    get_fresh_batch_adapter_id,
    get_training_sample_count,
)
from task_ownership import TaskOwnershipBusy
from subprocess_ownership import start_owned_subprocess, stop_owned_subprocess
from adapter_artifacts import AdapterValidationError, validate_adapter_artifacts
from archive_utils import validate_zip_members
from device_utils import normalize_device
from dataset_metadata import get_training_dataset_preflight
from link_check import is_link_or_junction
from training_preflight import get_selected_interpreter_preflight, get_training_disk_error
from utils import file_lock, is_path_inside
from review_startup import (WORKER_STDIO_ENCODING, ensure_stdout_prints_all_text, get_path_free_text,
                            get_safe_error, get_safe_file_name, get_safe_load_error,
                            install_path_free_excepthook, worker_environment)
from voice_manifest import get_voice_manifest, validate_adapter_registration_id_locked, validate_adapter_training_output, get_resolved_adapter_manifest_rows_locked
from voicelab_language import (
    DatasetLanguageResolution,
    get_unknown_dataset_choices,
    resolve_adapter_language,
    resolve_dataset_language,
    validate_dataset_language_choices,
    validate_training_language_override,
)
from adapter_naming_transaction import lock_adapter_naming
from adapter_publication import get_adapter_publication_recovery_command
from alexandria_zip_publication import (ensure_zip_archive_readable,
                                       get_zip_directory_snapshot, ZipPublicationError)

# ── Paths ────────────────────────────────────────────────────────────────────

TRAIN_SCRIPT = os.path.join(REPO2_DIR, "app", "train_lora.py")
PYTHON       = get_app_python(REPO2_DIR)
DATASETS_DIR = os.path.join(REPO2_DIR, "lora_datasets")
MODELS_DIR   = os.path.join(REPO2_DIR, "lora_models")
MANIFEST     = os.path.join(MODELS_DIR, "manifest.json")
DEFAULT_ZIPS = os.path.join(os.environ.get("ALEXANDRIA_ZIPS_DIR",
                                           os.path.join(REPO2_DIR, "zips2")), "_deduped")


# ── Helpers ──────────────────────────────────────────────────────────────────

def sanitize(name: str) -> str:
    """Convert a filename into a safe dataset/adapter id."""
    raw_name = os.path.splitext(os.path.basename(name))[0]
    name = raw_name.lower()
    name = re.sub(r"[^a-z0-9_]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        digest = hashlib.sha256(raw_name.lower().encode("utf-8")).hexdigest()[:12]
        name = f"dataset_{digest}"
    return name


def get_dataset_id_collisions(zip_paths: list[str]) -> dict[str, list[str]]:
    """Return lossy normalized IDs shared by more than one input ZIP."""
    by_id = {}
    for path in zip_paths:
        by_id.setdefault(sanitize(path), []).append(path)
    return {dataset_id: paths for dataset_id, paths in by_id.items() if len(paths) > 1}


def load_manifest(path: str) -> list:
    if os.path.exists(path):
        return get_voice_manifest(path)
    return []


def save_manifest(path: str, data: list):
    """Write via temp file + os.replace, so a crash mid-write (Ctrl+C, OOM-kill,
    a training subprocess dying) can't truncate/corrupt manifest.json - this
    is checkpointed after every single narrator specifically so an interrupted
    run can resume, and voice_profiler.py/name_voices.py/the web app's LoRA
    listing all depend on this same file staying valid."""
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def is_completed_adapter(path: str) -> bool:
    """Return whether path contains a complete, structurally valid PEFT artifact."""
    try:
        validate_adapter_artifacts(path, require_training_meta=True)
        return True
    except (AdapterValidationError, RecursionError):
        return False


def adapter_exists(models_dir: str, dataset_id: str, manifest: list) -> str | None:
    """Return the existing adapter path if one was already trained for this dataset_id.

    Checks the manifest's own dataset_id field first - this is the only field
    guaranteed to survive name_voices.py's renaming stage (it rewrites id/name
    to a descriptive slug but leaves dataset_id alone), so it's what makes
    resume-skip still work on a narrator whose adapter has already been
    renamed. Unregistered outputs need matching metadata or a generated legacy
    numeric suffix, and must carry no conflicting dataset identity.
    """
    with file_lock(os.path.join(models_dir, "manifest.json")):
        pending = get_adapter_publication_recovery_command(models_dir)
        if pending:
            raise ValueError("Adapter publication recovery is required: " + pending)
        canonical = get_resolved_adapter_manifest_rows_locked(models_dir, manifest)
        for entry in canonical:
            if entry.get("dataset_id") == dataset_id:
                candidate = os.path.join(models_dir, entry.get("id", ""))
                if is_completed_adapter(candidate):
                    return candidate
        for name in os.listdir(models_dir):
            if not (name == dataset_id or name.startswith(dataset_id + "_")):
                continue
            if any(entry.get("id") == name and entry.get("dataset_id") not in (None, dataset_id)
                   for entry in canonical):
                continue
            candidate = os.path.join(models_dir, name)
            if not is_completed_adapter(candidate):
                continue
            with open(os.path.join(candidate, "training_meta.json"), encoding="utf-8") as handle:
                metadata = json.load(handle)
            if metadata.get("dataset_id") not in (None, dataset_id):
                continue
            if metadata.get("dataset_id") is None and not re.fullmatch(re.escape(dataset_id) + r"(?:_[0-9]+)?", name):
                continue
            return candidate
        return None


def get_trained_voice_language(models_dir: str, dataset_id: str, zip_path: str,
                               manifest: list) -> DatasetLanguageResolution | None:
    """Return the language of the voice this dataset already has, or None if it will be trained.

    Asks in main()'s order: a finished voice that is not registered yet, then a registered one.
    """
    entry = None
    if get_batch_registration_intent(models_dir, dataset_id) is not None:
        try:
            entry = get_batch_registration_entry(models_dir, dataset_id, zip_path)
        except ValueError:
            return None  # interrupted: main() trains it again or refuses it
        adapter = os.path.join(models_dir, entry["id"])
    else:
        adapter = adapter_exists(models_dir, dataset_id, manifest)
    return resolve_adapter_language(adapter, entry) if adapter else None


def parse_language_choices(values: list[str] | None) -> dict[str, str]:
    """Read repeated ``--language_for NAME=LANGUAGE`` options."""
    choices = {}
    for value in values or []:
        name, separator, language = value.rpartition("=")
        if not separator or not name or not language:
            raise ValueError(f"--language_for needs NAME=LANGUAGE, got {value!r}")
        choices[name] = language
    return validate_dataset_language_choices(choices)


def get_requested_language(zip_path: str, args) -> DatasetLanguageResolution:
    """Resolve a ZIP with the choices of this run."""
    return resolve_dataset_language(zip_path, choices=args.language_for, override=args.language,
                                    fallback=args.fallback_language)


def print_unused_choice(zip_path: str, trained: DatasetLanguageResolution, args) -> None:
    """Say that a finished voice keeps its language when this run asked for another one."""
    if not args.language_for and not args.language:
        return
    wanted = get_requested_language(zip_path, args)
    if wanted.source in ("choice", "override") and wanted.training_language != trained.training_language:
        print(f"          This voice was trained as {trained.training_language}. "
              f"Delete it first to train it as {wanted.training_language}.", flush=True)


def _apply_nested_dataset_flattening(staging: str, parent: str) -> None:
    """Flatten a sole top-level dataset directory without overwriting or colliding."""
    if os.path.lexists(os.path.join(staging, "metadata.jsonl")):
        return
    top_entries = os.listdir(staging)
    significant = [
        entry for entry in top_entries
        if not (
            (entry == "__MACOSX"
             and not is_link_or_junction(os.path.join(staging, entry))
             and os.path.isdir(os.path.join(staging, entry)))
            or (entry == ".DS_Store"
                and not is_link_or_junction(os.path.join(staging, entry))
                and os.path.isfile(os.path.join(staging, entry)))
        )
    ]
    nested_dirs = [
        entry for entry in significant
        if os.path.isdir(os.path.join(staging, entry))
        and os.path.lexists(os.path.join(staging, entry, "metadata.jsonl"))
    ]
    if not nested_dirs:
        return
    if any(is_link_or_junction(os.path.join(staging, entry)) for entry in nested_dirs):
        raise ValueError("Nested dataset directory must not be a symlink or junction")
    if len(significant) > 1:
        if all(entry in ("train", "val") for entry in nested_dirs):
            return
        for entry in nested_dirs:
            if entry in ("train", "val"):
                continue
            nested = os.path.join(staging, entry)
            other_entries = {name.casefold() for name in top_entries if name != entry}
            conflicts = sorted(item for item in os.listdir(nested) if item.casefold() in other_entries)
            if conflicts:
                raise ValueError(
                    "Nested dataset conflicts with root archive entries: " + ", ".join(conflicts)
                )
        raise ValueError("Nested dataset directory must be the sole top-level archive entry")
    wrapper = nested_dirs[0]
    nested = os.path.join(staging, wrapper)
    nested_meta = os.path.join(nested, "metadata.jsonl")
    if is_link_or_junction(nested_meta) or not os.path.isfile(nested_meta):
        raise ValueError("Nested dataset metadata must be a regular file")
    items = os.listdir(nested)
    nested_store = os.path.join(nested, ".DS_Store")
    replace_root_ds_store = (
        ".DS_Store" in top_entries
        and not is_link_or_junction(nested_store)
        and os.path.isfile(nested_store)
    )
    other_entries = {
        name.casefold()
        for name in top_entries
        if name != wrapper and not (replace_root_ds_store and name == ".DS_Store")
    }
    conflicts = sorted(item for item in items if item.casefold() in other_entries)
    if conflicts:
        raise ValueError(
            "Nested dataset conflicts with root archive entries: " + ", ".join(conflicts)
        )
    if replace_root_ds_store:
        # Finder writes this file in every folder it opened; the wrapper's copy replaces the root one.
        os.unlink(os.path.join(staging, ".DS_Store"))
    moved_wrapper = tempfile.mkdtemp(prefix=".batch-dataset-flatten-", dir=parent)
    os.rmdir(moved_wrapper)
    try:
        os.replace(nested, moved_wrapper)
        for item in items:
            os.replace(os.path.join(moved_wrapper, item), os.path.join(staging, item))
        os.rmdir(moved_wrapper)
    finally:
        if is_link_or_junction(moved_wrapper):
            os.unlink(moved_wrapper)
        elif os.path.isdir(moved_wrapper):
            shutil.rmtree(moved_wrapper, ignore_errors=True)


def extract_zip(zip_path: str, dest_dir: str, expected=None):
    """Prepare a clean archive tree, then replace the previous extracted dataset."""
    destination = os.path.abspath(dest_dir)
    parent = os.path.dirname(destination)
    os.makedirs(parent, exist_ok=True)
    with file_lock(destination + ".extract"):
        if is_path_inside(zip_path, destination):
            raise ValueError("Source archive is inside the extraction destination")
        if is_link_or_junction(destination):
            raise ValueError("dataset extraction destination is a symlink or junction")
        for root, directories, files in os.walk(destination):
            for name in directories + files:
                if is_link_or_junction(os.path.join(root, name)):
                    raise ValueError("dataset extraction destination contains a symlink or junction")
        staging = tempfile.mkdtemp(prefix=".batch-dataset-stage-", dir=parent)
        backup = None
        try:
            with ensure_zip_archive_readable(zip_path, expected), zipfile.ZipFile(zip_path, "r") as zf:
                validate_zip_members(zf, staging)
                zf.extractall(staging)
            # Preserve the existing single-directory archive layout support.
            _apply_nested_dataset_flattening(staging, parent)
            if is_link_or_junction(destination):
                raise ValueError("dataset extraction destination changed to a symlink or junction")
            if os.path.exists(destination):
                backup = tempfile.mkdtemp(prefix=".batch-dataset-backup-", dir=parent)
                os.rmdir(backup)
                os.replace(destination, backup)
            try:
                os.replace(staging, destination)
            except BaseException:
                if backup is not None:
                    os.replace(backup, destination)
                    backup = None
                raise
        finally:
            if os.path.isdir(staging):
                shutil.rmtree(staging)
        if backup is not None:
            try:
                shutil.rmtree(backup)
            except OSError as error:
                print(f"Dataset published; previous extraction cleanup failed: {get_safe_error(error)}", flush=True)


def get_batch_archive_preflight(zip_paths):
    """Inspect every archive in private scratch, retaining all input bytes."""
    reports, errors = [], []
    for zip_path in zip_paths:
        try:
            with tempfile.TemporaryDirectory(prefix="alexandria-lora-preflight-") as scratch:
                # Keep the sibling .extract.lock inside the temporary directory too.
                dataset = os.path.join(scratch, "dataset")
                extract_zip(zip_path, dataset)
                report = get_training_dataset_preflight(dataset)
                reports.append({"archive": os.path.basename(zip_path), **report})
        except Exception as error:
            errors.append({"archive": os.path.basename(zip_path), "error": str(error)})
    return {"datasets": reports, "errors": errors}


def get_batch_output_preflight(args, zip_paths):
    """Read access and disk snapshots without creating output directories."""
    errors = []
    sizes = []
    for path in zip_paths:
        try:
            with ensure_zip_archive_readable(path), zipfile.ZipFile(path) as archive:
                sizes.append(sum(item.file_size for item in archive.infolist()))
        except ZipPublicationError as error:
            errors.append({'archive': os.path.basename(path), 'error': str(error)})
        except (OSError, zipfile.BadZipFile):
            continue  # Archive preflight supplies the named validation error.
    scratch_need = max(sizes, default=0)
    dataset_need = sum(sizes) if args.keep_datasets else scratch_need
    for label, path, required in (
            ('datasets', args.datasets_dir, dataset_need),
            ('models', args.models_dir, 0),
            ('manifest', os.path.dirname(os.path.abspath(args.manifest)), 0),
            ('scratch', tempfile.gettempdir(), scratch_need)):
        absolute = os.path.abspath(path)
        ancestor = absolute
        while not os.path.exists(ancestor):
            parent = os.path.dirname(ancestor)
            if parent == ancestor:
                break
            ancestor = parent
        if not os.path.exists(ancestor) or not os.path.isdir(ancestor) or not os.access(ancestor, os.W_OK | os.X_OK):
            errors.append({'archive': label, 'error': f'Output path is not writable: {absolute}'})
            continue
        try:
            error = get_training_disk_error(shutil.disk_usage(ancestor).free, required)
            if error:
                errors.append({'archive': label, 'error': f'{absolute}: {error}'})
        except OSError as error:
            errors.append({'archive': label, 'error': f'Cannot measure disk at {absolute}: {error}'})
    return errors


def parse_epoch_losses(lines: list[str]) -> dict[int, float]:
    """Extract {epoch: avg_loss} from train_lora.py output lines."""
    losses = {}
    for line in lines:
        if line.startswith("[EPOCH]"):
            # [EPOCH] 3/5 avg_loss=4.3254
            m = re.search(r"\[EPOCH\]\s+(\d+)/\d+\s+avg_loss=([0-9.]+)", line)
            if m:
                losses[int(m.group(1))] = float(m.group(2))
    return losses


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant in training metadata: {value}")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite float in training metadata")
    return parsed


def _is_finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _load_training_metadata(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        metadata = json.load(
            handle,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_json_float,
        )
    if not isinstance(metadata, dict):
        raise ValueError("training metadata must be a JSON object")
    return metadata


# ── Core training loop ───────────────────────────────────────────────────────

def train_one(zip_path: str, dataset_id: str, adapter_id: str, args) -> dict | None:
    """Extract, train, register. Returns the training_meta dict or None on failure."""
    dataset_dir = getattr(args, "_batch_dataset_path", None) or os.path.join(args.datasets_dir, dataset_id)
    output_dir  = os.path.join(args.models_dir, adapter_id)
    output_existed = os.path.exists(output_dir)
    dataset_existed = os.path.lexists(dataset_dir)
    dataset_prepared = False
    manifest_path = getattr(args, 'manifest', os.path.join(args.models_dir, 'manifest.json'))
    os.makedirs(args.models_dir, exist_ok=True)
    if output_existed:
        try:
            validate_adapter_training_output(output_dir)
        except (OSError, ValueError) as error:
            print(f'  ERROR admitting existing adapter output: {get_safe_error(error)}', flush=True)
            return None
    if not output_existed:
        try:
            with lock_adapter_naming(args.models_dir, manifest_path):
                pending = get_adapter_publication_recovery_command(args.models_dir)
                if pending:
                    raise ValueError('Adapter publication recovery is required: ' + pending)
                validate_adapter_registration_id_locked(args.models_dir, adapter_id, load_manifest(manifest_path))
                os.mkdir(output_dir)
        except (OSError, ValueError) as error:
            print(f'  ERROR reserving adapter output: {get_safe_error(error)}', flush=True)
            return None

    def fail(message: str) -> None:
        print(f"  ERROR {message}", flush=True)
        if dataset_prepared or not dataset_existed:
            shutil.rmtree(dataset_dir, ignore_errors=True)
        if not output_existed:
            shutil.rmtree(output_dir, ignore_errors=True)

    # Extract zip
    print(f"  Extracting...", flush=True)
    os.makedirs(dataset_dir, exist_ok=True)
    try:
        extract_zip(zip_path, dataset_dir, expected=getattr(args, '_zip_input_snapshots', {}).get(zip_path))
        dataset_prepared = True
    except Exception as e:
        fail(f"extracting: {get_safe_error(e)}")
        return None

    # Verify metadata
    meta_path = os.path.join(dataset_dir, "metadata.jsonl")
    if not os.path.exists(meta_path):  # a split dataset may carry only the per-split files
        meta_path = os.path.join(dataset_dir, "train", "metadata.jsonl")
    if not os.path.exists(meta_path):
        fail("no metadata.jsonl after extraction")
        return None

    try:
        with open(meta_path, encoding="utf-8") as metadata_file:
            metadata_count = sum(1 for line in metadata_file if line.strip())
    except (OSError, UnicodeError) as exc:
        fail(f"reading metadata: {get_safe_error(exc)}")
        return None

    # Resolve language through the single shared dispatcher (Rule 15).
    try:
        resolution = resolve_dataset_language(
            dataset_dir, name=os.path.basename(zip_path), choices=getattr(args, "language_for", None),
            override=args.language, fallback=getattr(args, "fallback_language", None))
    except (OSError, ValueError) as exc:
        fail(f"resolving dataset language: {get_safe_error(exc)}")
        return None
    if not resolution.is_resolved:
        reason = resolution.reason or "language could not be determined"
        fail(
            f"dataset language is uncertain ({reason}). Choose it on the Voice Lab page, "
            f'or pass --language_for "{get_safe_file_name(zip_path)}=<language or auto>"'
        )
        return None
    training_language = resolution.training_language
    dataset_language = resolution.dataset_language
    if resolution.reason:
        print(f"  Language: {training_language} ({resolution.reason})", flush=True)
    else:
        print(f"  Language: {training_language} (source={resolution.source})", flush=True)

    # Build command
    command = [
        args.python, "-u", args.train_script,
        "--data_dir",    dataset_dir,
        "--output_dir",  output_dir,
        "--epochs",      str(args.max_epochs),
        "--lr",          str(args.lr),
        "--batch_size",  "1",
        "--lora_r",      str(args.lora_r),
        "--lora_alpha",  str(args.lora_alpha),
        "--gradient_accumulation_steps", str(args.grad_accum),
        "--language",    training_language,
        "--target_loss", str(args.target_loss),
        "--candidate_checkpoints", str(getattr(args, "candidate_checkpoints", 0)),
    ]
    if dataset_language and dataset_language != training_language:
        command += ["--dataset_language", dataset_language]
    if getattr(args, "device", None):
        command += ["--device", args.device]

    print(f"  Training: max_epochs={args.max_epochs} lr={args.lr} "
          f"r={args.lora_r} alpha={args.lora_alpha} target_loss={args.target_loss}", flush=True)

    t0 = time.time()
    log_lines = []
    try:
        lease_fd = getattr(args, "_batch_task_lease_fd", None)
        launch = subprocess.Popen if lease_fd is None else start_owned_subprocess
        ownership = {} if lease_fd is None else {"task_lease_fd": lease_fd}
        proc = launch(
            command,
            **ownership,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # The trainer writes what this reads, and it reads our files as UTF-8 (#3806).
            env=worker_environment(None),
            encoding=WORKER_STDIO_ENCODING,
            errors="replace",
            bufsize=1,
        )
        try:
            for line in proc.stdout:
                line = line.rstrip()
                log_lines.append(line)
                # Print summary lines to console, skip per-step noise
                if any(line.startswith(tag) for tag in
                       ("[EPOCH]", "[DONE]", "[ERROR]", "[TRAIN] Early", "[TRAIN] Safe",
                        "[DATA] Found", "[DATA] Prepared", "[DATA] Duration",
                        "[DATA] Using reference", "[TRAIN] ===", "[TRAIN]   ")):
                    print(f"  {get_path_free_text(line)}", flush=True)
            proc.wait()
        finally:
            try:
                if lease_fd is not None:
                    stop_owned_subprocess(proc, timeout=5, force_after_grace=True)
                elif proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            finally:
                proc.stdout.close()
                control = getattr(proc, "_alexandria_control", None)
                if control is not None:
                    control.close()
        elapsed = time.time() - t0

        if proc.returncode != 0:
            fail(f"train_lora.py exited {proc.returncode}")
            return None

    except Exception as e:
        fail(f"running training: {get_safe_error(e)}")
        return None

    # Load training_meta.json written by train_lora.py
    meta_file = os.path.join(output_dir, "training_meta.json")
    if not is_completed_adapter(output_dir):
        fail("adapter output is incomplete")
        return None

    try:
        training_meta = _load_training_metadata(meta_file)
        sample_count = get_training_sample_count(training_meta)
        epoch_losses = parse_epoch_losses(log_lines)
        final_loss = training_meta.get("final_loss")
        if final_loss is not None and not _is_finite_number(final_loss):
            raise ValueError("training metadata has invalid final_loss")
        best_loss = training_meta.get("best_loss", final_loss)
        if not _is_finite_number(best_loss):
            raise ValueError("training metadata has no finite numeric best_loss or final_loss")
    except (OSError, json.JSONDecodeError, TypeError, ValueError, RecursionError) as e:
        fail(f"invalid training metadata: {get_safe_error(e)}")
        return None

    print(f"  Epoch losses: {epoch_losses}", flush=True)
    if not epoch_losses:
        print("  Epoch count unavailable: no parseable epoch summaries.", flush=True)
    print(f"  Adapter saved — best_loss={best_loss:.4f}  time={elapsed:.0f}s", flush=True)

    # Cleanup extracted dataset
    if not args.keep_datasets:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        print(f"  Cleaned up dataset dir", flush=True)

    entry = {
        "id":           adapter_id,
        "name":         dataset_id,
        "dataset_id":   dataset_id,
        "zip_source":   zip_path,
        "adapter_path": os.path.abspath(output_dir),
        "epochs_run":   max(epoch_losses.keys()) if epoch_losses else None,
        "epoch_losses": epoch_losses,
        "final_loss":   final_loss,
        "best_loss":    best_loss,
        "sample_count": sample_count,
        "metadata_count": metadata_count,
        "lora_r":       args.lora_r,
        "lr":           args.lr,
        "target_loss":  args.target_loss,
        "language":     training_meta.get("language", training_language),
        "checkpoint_sha256": training_meta.get("checkpoint_sha256"),
        "evaluation_candidates": training_meta.get("evaluation_candidates", []),
        "evaluation_candidate_skips": training_meta.get("evaluation_candidate_skips", []),
        "created":      time.time(),
    }
    recorded_dataset_lang = training_meta.get("dataset_language") or (
        dataset_language if dataset_language != entry["language"] else None
    )
    if recorded_dataset_lang:
        entry["dataset_language"] = recorded_dataset_lang
    return entry


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ensure_stdout_prints_all_text()
    parser = argparse.ArgumentParser(description="Batch LoRA training for all narrator zips")
    parser.add_argument("--zips_dir",    default=DEFAULT_ZIPS,
                        help=f"Directory of narrator zips (default: {DEFAULT_ZIPS})")
    parser.add_argument("--datasets_dir", default=DATASETS_DIR,
                        help="Where to extract datasets before training")
    parser.add_argument("--models_dir",  default=MODELS_DIR,
                        help="Where to save trained adapters")
    parser.add_argument("--manifest",    default=MANIFEST,
                        help="manifest.json to update with completed adapters")
    parser.add_argument("--train_script", default=TRAIN_SCRIPT,
                        help=f"Path to train_lora.py (default: {TRAIN_SCRIPT})")
    parser.add_argument("--python",      default=PYTHON,
                        help=f"Python interpreter to run train_script with (default: {PYTHON})")
    parser.add_argument("--target_loss", type=float, default=4.15,
                        help="Early-stop target loss (default: 4.15)")
    parser.add_argument("--max_epochs",  type=int,   default=6,
                        help="Max epochs per narrator if target not reached (default: 6)")
    parser.add_argument("--lr",          type=float, default=1e-6,  help="Learning rate")
    parser.add_argument("--lora_r",      type=int,   default=64,    help="LoRA rank")
    parser.add_argument("--lora_alpha",  type=int,   default=128,   help="LoRA alpha")
    parser.add_argument("--grad_accum",  type=int,   default=4,     help="Gradient accumulation steps")
    parser.add_argument("--language",    default=None,
                        help="Language for every dataset, also those with a known one "
                             "(default: each dataset's own language)")
    parser.add_argument("--language_for", action="append", metavar="NAME=LANGUAGE",
                        help="Language for one dataset, by its ZIP name or its source \"narrator/file.zip\"; repeatable")
    parser.add_argument("--fallback_language", default=None,
                        help="Language only for datasets whose own language is unknown")
    parser.add_argument("--keep_datasets", action="store_true",
                        help="Don't delete extracted datasets after training")
    parser.add_argument("--candidate_checkpoints", type=int, default=0, choices=range(0, 3),
                        help="Temporary evaluation candidates per adapter (0-2)")
    parser.add_argument("--device", type=normalize_device, default="auto",
                        help="Device: auto, cpu, cuda, cuda:N, mps, rocm, or hip")
    parser.add_argument("--dry_run",     action="store_true",
                        help="List what would be trained without running")
    args = parser.parse_args()
    try:
        args.language = validate_training_language_override(args.language)
        args.fallback_language = validate_training_language_override(args.fallback_language)
        args.language_for = parse_language_choices(args.language_for)
    except ValueError as error:
        print(f"ERROR: {error}")
        return 1

    # Find zips
    if not os.path.isdir(args.zips_dir):
        print("ERROR: --zips_dir not found")
        return 1

    try:
        args._zip_input_snapshots = get_zip_directory_snapshot(args.zips_dir, skip_underscore=True)
    except (OSError, ZipPublicationError) as error:
        print(f"ERROR: ZIP input collection is busy or unsafe: {get_safe_error(error)}")
        return 1
    zips = list(args._zip_input_snapshots)

    if not zips:
        print("No .zip files found in --zips_dir")
        return 1

    collisions = get_dataset_id_collisions(zips)
    if collisions:
        for dataset_id, paths in sorted(collisions.items()):
            names = ", ".join(os.path.basename(path) for path in paths)
            print(f"ERROR: ZIP names normalize to the same dataset id '{dataset_id}': {names}")
        return 1

    try:
        manifest = load_manifest(args.manifest)
    except (OSError, ValueError) as e:
        print(f"ERROR: manifest unreadable: {get_safe_error(e)}", flush=True)
        return 1

    preflight = get_selected_interpreter_preflight(args.python, zips, args.device)
    preflight["errors"].extend(get_batch_output_preflight(args, zips))
    for path in zips:
        try:
            with ensure_zip_archive_readable(path, args._zip_input_snapshots[path]):
                pass
        except (OSError, ZipPublicationError) as error:
            preflight["errors"].append({'archive': os.path.basename(path), 'error': str(error)})
    for report in preflight["datasets"]:
        print(f"PREFLIGHT {get_safe_file_name(report['archive'])}: {report['sample_count']} samples, "
              f"{report['audio_count']} validated audio files")
    if preflight["errors"]:
        for error in preflight["errors"]:
            print(f"ERROR: {get_safe_file_name(error['archive'])}: {get_path_free_text(error['error'])}")
        return 1
    unknown_choices = get_unknown_dataset_choices(zips, args.language_for)
    if unknown_choices:
        print("ERROR: --language_for names no dataset in --zips_dir: " + ", ".join(unknown_choices))
        return 1

    if not args.dry_run:
        os.makedirs(args.models_dir, exist_ok=True)
        os.makedirs(args.datasets_dir, exist_ok=True)

    print(f"Found {len(zips)} zip(s) in --zips_dir")
    print(f"Target loss: {args.target_loss}  Max epochs: {args.max_epochs}  LR: {args.lr}")
    print(f"LoRA r={args.lora_r} alpha={args.lora_alpha}  Grad accum: {args.grad_accum}")
    if args.dry_run:
        print("[dry-run] No training will run; locked resume checks are deferred to a full run\n")
    print()

    done = skip = err = recovered = attempted = 0
    start_all = time.time()

    for i, zip_path in enumerate(zips, 1):
        dataset_id = sanitize(zip_path)
        adapter_id = f"{dataset_id}_{int(time.time())}"

        if args.dry_run:
            planned = get_requested_language(zip_path, args)
            print(f"[{i:3d}/{len(zips)}] VALIDATED {os.path.basename(zip_path)}", flush=True)
            print(f"          (language: {planned.training_language or 'must be chosen'}"
                  f"{'; ' + planned.reason if planned.reason else ''})", flush=True)
            continue

        try:
            with ensure_zip_archive_readable(zip_path, args._zip_input_snapshots[zip_path]):
                pass
            lease = acquire_batch_registration_lease(args.models_dir, dataset_id)
        except (OSError, ValueError, TaskOwnershipBusy) as error:
            err += 1
            print(f"  ERROR: batch dataset is busy or unsafe: {get_safe_error(error)}", flush=True)
            continue
        args._batch_task_lease_fd = lease.fileno() if sys.platform in ('linux', 'darwin') else None
        args._batch_dataset_path = None
        try:
            try:
                pending_registration = get_batch_registration_intent(args.models_dir, dataset_id)
                if pending_registration is not None:
                    adapter_id = pending_registration['adapter_id']
                    if (pending_registration.get('ownership') != BATCH_OWNERSHIP_PROTOCOL
                            and pending_registration.get('entry') is None):
                        raise ValueError('Unowned legacy or unsupported batch intent: confirm the original trainer is stopped before manual recovery')
                    with lock_adapter_naming(args.models_dir, args.manifest):
                        pending = get_adapter_publication_recovery_command(args.models_dir)
                        if pending:
                            raise ValueError('Adapter publication recovery is required: ' + pending)
                    try:
                        result = get_batch_registration_entry(args.models_dir, dataset_id, zip_path)
                    except AdapterValidationError:
                        if args._batch_task_lease_fd is None:
                            raise ValueError('Automatic incomplete recovery requires retained POSIX task ownership')
                        with lock_adapter_naming(args.models_dir, args.manifest):
                            pending = get_adapter_publication_recovery_command(args.models_dir)
                            if pending:
                                raise ValueError('Adapter publication recovery is required: ' + pending)
                            replacement_id = get_fresh_batch_adapter_id(args.models_dir, dataset_id)
                            validate_adapter_registration_id_locked(args.models_dir, replacement_id, load_manifest(args.manifest))
                            restart_incomplete_batch_registration(args.models_dir, dataset_id, zip_path,
                                replacement_id, {"lora_r": args.lora_r, "lr": args.lr, "target_loss": args.target_loss})
                        adapter_id = replacement_id
                        pending_registration = None
                        args._batch_dataset_path = tempfile.mkdtemp(prefix=dataset_id + '-', dir=args.datasets_dir)
                        attempted += 1
                        print(f"[{i:3d}/{len(zips)}] RETRY incomplete training {os.path.basename(zip_path)} (prior artifacts preserved)", flush=True)
                        # A retry starts at epoch 0: train_one asks the dataset and this run's choices again.
                        result = train_one(zip_path, dataset_id, adapter_id, args)
                    else:
                        print(f"[{i:3d}/{len(zips)}] RECOVER registration {os.path.basename(zip_path)}", flush=True)
                        print_unused_choice(zip_path, resolve_adapter_language(
                            os.path.join(args.models_dir, result["id"]), result), args)
                else:
                    manifest = load_manifest(args.manifest)
                    existing = adapter_exists(args.models_dir, dataset_id, manifest)
                    if existing:
                        print(f"[{i:3d}/{len(zips)}] SKIP  {os.path.basename(zip_path)}")
                        print(f"          (adapter exists: {os.path.basename(existing)})")
                        print_unused_choice(zip_path, resolve_adapter_language(existing), args)
                        skip += 1
                        continue
                    with lock_adapter_naming(args.models_dir, args.manifest):
                        adapter_id = get_fresh_batch_adapter_id(args.models_dir, dataset_id)
                        apply_batch_registration_intent(args.models_dir, dataset_id, adapter_id, zip_path,
                            {"lora_r": args.lora_r, "lr": args.lr, "target_loss": args.target_loss},
                            ownership=BATCH_OWNERSHIP_PROTOCOL if args._batch_task_lease_fd is not None else None)
                    print(f"[{i:3d}/{len(zips)}] TRAIN {os.path.basename(zip_path)}", flush=True)
                    attempted += 1
                    args._batch_dataset_path = tempfile.mkdtemp(prefix=dataset_id + '-', dir=args.datasets_dir)
                    result = train_one(zip_path, dataset_id, adapter_id, args)
            except (OSError, ValueError) as error:
                err += 1
                print(f"  ERROR: pending registration admission failed: {get_safe_error(error)}\n", flush=True)
                continue

            if result is None:
                err += 1
                if not os.path.exists(os.path.join(args.models_dir, adapter_id)):
                    try:
                        with lock_adapter_naming(args.models_dir, args.manifest):
                            clear_batch_registration_intent(args.models_dir, dataset_id, adapter_id)
                    except (OSError, ValueError) as error:
                        print(f"  WARNING: failed training intent cleanup: {get_safe_error(error)}", flush=True)
                print(f"  FAILED\n", flush=True)
                continue

            # Register in manifest
            try:
                with lock_adapter_naming(args.models_dir, args.manifest):
                    pending = get_adapter_publication_recovery_command(args.models_dir)
                    if pending:
                        raise ValueError('Adapter publication recovery is required: ' + pending)
                    result = save_batch_registration_entry(args.models_dir, dataset_id, result)
                    get_batch_registration_entry(args.models_dir, dataset_id, zip_path)
                    expected_row = json.loads(json.dumps(result, ensure_ascii=False))
                    manifest = load_manifest(args.manifest)
                    existing_row = next((row for row in manifest if row.get('id') == result['id']), None)
                    if existing_row is not None:
                        if any(existing_row.get(key) != value for key, value in expected_row.items()):
                            raise ValueError('Manifest conflicts with the pending registration entry')
                    else:
                        validate_adapter_registration_id_locked(args.models_dir, result['id'], manifest)
                        manifest.append(expected_row)
                        save_manifest(args.manifest, manifest)
                    confirmed = next((row for row in load_manifest(args.manifest) if row.get('id') == result['id']), None)
                    if confirmed is None or any(confirmed.get(key) != value for key, value in expected_row.items()):
                        raise ValueError('Manifest read-back did not confirm pending registration')
                    try:
                        clear_batch_registration_intent(args.models_dir, dataset_id, adapter_id)
                    except OSError as error:
                        print(f"  WARNING: adapter registered; intent cleanup failed: {get_safe_error(error)}", flush=True)
            except (OSError, ValueError) as e:
                err += 1
                print(f"  ERROR: unable to register adapter in manifest: {get_safe_error(e)}\n", flush=True)
                continue
            if pending_registration is not None:
                recovered += 1
                print(f"  Registration recovered without retraining: {result['id']}\n", flush=True)
                continue
            done += 1

            elapsed_all = time.time() - start_all
            try:
                remaining = sum(1 for path in zips[i:]
                                if not adapter_exists(args.models_dir, sanitize(path), manifest))
            except (OSError, ValueError) as e:
                print(f"  Progress: {done} done, {skip} skipped, {err} errors — "
                      f"ETA unavailable: {get_safe_load_error(e)}\n", flush=True)
                continue
            avg_per = elapsed_all / attempted
            eta_s = remaining * avg_per
            eta_min = eta_s / 60
            print(f"  Progress: {done} done, {skip} skipped, {err} errors — "
                  f"ETA: {eta_min:.0f} min for {remaining} remaining\n", flush=True)
        finally:
            # Closing keeps an inherited lease owned until the outside broker
            # has reaped all training descendants, even after parent SIGKILL.
            lease.close()
            args._batch_task_lease_fd = None
            # Remove only the empty directory created by this attempt. A
            # killed or interrupted trainer's extracted data stays untouched.
            if args._batch_dataset_path is not None:
                try:
                    os.rmdir(args._batch_dataset_path)
                except OSError:
                    pass
            args._batch_dataset_path = None

    total = time.time() - start_all
    print(f"\n{'='*60}")
    print(f"Done: {done} trained, {skip} skipped, {err} errors")
    if recovered:
        print(f"Recovered registrations without retraining: {recovered}")
    print(f"Total time: {total/60:.1f} min")
    if done:
        print("Adapters in: --models_dir")
    return 1 if err else 0


if __name__ == "__main__":
    install_path_free_excepthook()
    sys.exit(main())
