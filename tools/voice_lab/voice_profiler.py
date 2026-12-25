#!/usr/bin/env python3
"""
voice_profiler.py — Analyze narrator ref.wav clips and generate voice descriptions.

For each adapter in manifest.json:
  1. Reads the served adapter reference (or ref.wav for ZIP-only legacy rows)
  2. Runs librosa acoustic analysis (pitch, energy, rate, timbre)
  3. Sends feature summary + narrator name to local Qwen LLM
  4. Writes voice_profile back to manifest + exports voice_profiles.csv

Usage:
    python voice_profiler.py
    python voice_profiler.py --dry_run          # acoustic analysis only, no LLM
    python voice_profiler.py --overwrite        # re-profile already-profiled entries
    python voice_profiler.py --model /path/to/other.gguf
"""

import argparse
import copy
import csv
import errno
import io
import json
import math
import os
import posixpath
import re
import stat
import sys
import tempfile
import zipfile
from urllib.parse import unquote, urlsplit

try:
    import numpy as np
    import librosa
    DEPENDENCY_ERROR = None
except ImportError as e:
    np = None
    librosa = None
    DEPENDENCY_ERROR = e

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP_DIR = os.path.join(SCRIPT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

from voicelab_settings import get_profiler_paths
from voice_manifest import (ADAPTER_ID_ALIASES_FILE, get_resolved_adapter_path,
                            get_validated_adapter_alias_registry, validate_adapter_name)
from adapter_naming_transaction import lock_adapter_naming
from adapter_publication import (get_adapter_publication_recovery_command,
                                 is_adapter_checkpoint_recovery_pending)
from adapter_checkpoint_transaction import (AdapterReferenceError, ensure_adapter_checkpoint,
                                            get_adapter_generation_sha256,
                                            get_adapter_serving_metadata, GENERATION_FILES)
from device_utils import normalize_device
from utils import atomic_json_write
from review_startup import get_safe_error, get_safe_file_name, install_path_free_excepthook
from archive_utils import read_zip_member_bounded
# One EPUB markup decision (Rule 15): the shared readers name a UTF-32 or
# NUL-bearing member instead of decoding it into a NUL-interleaved passage
# (#2448, review 3 N6).
from epub_package import parse_epub_xml
from alexandria_alignment import decode_epub_markup

# Bounds apply to expanded bytes; reference clips and passages are read in memory.
MAX_REF_WAV_BYTES = 32 * 1024**2
MAX_REF_TEXT_BYTES = 1024**2
MAX_EPUB_XML_BYTES = 2 * 1024**2
MAX_EPUB_CHAPTER_BYTES = 8 * 1024**2
MAX_EPUB_PASSAGE_BYTES = 32 * 1024**2
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_ALIAS_REGISTRY_BYTES = 4 * 1024**2
MAX_MANIFEST_JSON_DEPTH = 100
_NAME_SURROGATE_TAG_BIT = 0x20000000

CSV_FIELDS = ("id", "narrator", "best_loss", "voice_profile", "gender_est",
              "mean_f0", "std_f0", "speaking_rate")


class _FileChangedError(ValueError):
    """Regular file metadata changed while opening or reading."""


class _StrictJSONEncoder(json.JSONEncoder):
    """JSON encoder that refuses NaN and Infinity values."""

    def __init__(self, *args, **kwargs):
        kwargs["allow_nan"] = False
        super().__init__(*args, **kwargs)


def _is_link_stat(info: os.stat_result) -> bool:
    """Return True for symlinks and Windows name-surrogate reparse points."""
    return bool(
        stat.S_ISLNK(info.st_mode)
        or (getattr(info, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT)
    )


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number is not finite")
    return value


def _has_lone_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _validate_safe_json_value(value, label: str, max_depth: int = MAX_MANIFEST_JSON_DEPTH) -> None:
    """Iteratively enforce container depth and reject lone surrogate code points."""
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, str):
            if _has_lone_surrogate(current):
                raise ValueError(f"{label} JSON must not contain lone surrogates")
        elif isinstance(current, dict):
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{label} JSON exceeds maximum nesting depth")
            for key, item in current.items():
                if isinstance(key, str) and _has_lone_surrogate(key):
                    raise ValueError(f"{label} JSON must not contain lone surrogates")
                stack.append((item, depth))
        elif isinstance(current, (list, tuple)):
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{label} JSON exceeds maximum nesting depth")
            stack.extend((item, depth) for item in current)


def _read_regular_file_bounded(
    path: str,
    max_bytes: int,
    label: str,
    *,
    allow_retry: bool = False,
) -> bytes:
    """Read one bounded regular file without following symlinks or blocking on FIFOs."""
    attempts = 3 if allow_retry else 1
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    non_regular_errnos = (
        errno.ELOOP,
        errno.EISDIR,
        getattr(errno, "EMLINK", -1),
        getattr(errno, "ENXIO", -1),
    )
    for attempt in range(attempts):
        try:
            before = os.lstat(path)
            if _is_link_stat(before) or not stat.S_ISREG(before.st_mode):
                raise ValueError(f"{label} must be a regular file")
            if before.st_size > max_bytes:
                raise ValueError(f"{label} exceeds {max_bytes}-byte limit")
            try:
                fd = os.open(path, flags)
            except OSError as error:
                if error.errno in non_regular_errnos:
                    raise ValueError(f"{label} must be a regular file") from error
                raise
            try:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode):
                    raise ValueError(f"{label} must be a regular file")
                if opened.st_size > max_bytes:
                    raise ValueError(f"{label} exceeds {max_bytes}-byte limit")
                if (
                    opened.st_size != before.st_size
                    or opened.st_mtime_ns != before.st_mtime_ns
                    or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                ):
                    raise _FileChangedError(f"{label} changed while opening")
                handle = os.fdopen(fd, "rb")
                fd = -1
            finally:
                if fd >= 0:
                    os.close(fd)
            chunks = []
            remaining = max_bytes + 1
            with handle:
                while remaining > 0:
                    chunk = handle.read(min(remaining, 64 * 1024))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                after_fd = os.fstat(handle.fileno())
            raw = b"".join(chunks)
            if len(raw) > max_bytes:
                raise ValueError(f"{label} exceeds {max_bytes}-byte limit")
            if (
                len(raw) != opened.st_size
                or after_fd.st_size != opened.st_size
                or after_fd.st_mtime_ns != opened.st_mtime_ns
            ):
                raise _FileChangedError(f"{label} changed while reading")
            if not hasattr(os, "O_NOFOLLOW"):
                after_path = os.lstat(path)
                if _is_link_stat(after_path) or not stat.S_ISREG(after_path.st_mode):
                    raise ValueError(f"{label} must be a regular file")
                if (
                    after_path.st_size != opened.st_size
                    or after_path.st_mtime_ns != opened.st_mtime_ns
                    or (after_path.st_dev, after_path.st_ino) != (opened.st_dev, opened.st_ino)
                ):
                    raise _FileChangedError(f"{label} changed while reading")
            return raw
        except _FileChangedError:
            if attempt + 1 < attempts:
                continue
            raise
    raise _FileChangedError(f"{label} changed while reading")


def _loads_safe_json(raw: bytes, label: str, max_depth: int = MAX_MANIFEST_JSON_DEPTH):
    """Decode UTF-8 JSON with finite-number and nesting-depth bounds."""
    text = raw.decode("utf-8")
    try:
        data = json.loads(
            text,
            parse_constant=_reject_non_finite_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError as error:
        raise ValueError(f"{label} JSON exceeds maximum nesting depth") from error
    _validate_safe_json_value(data, label, max_depth)
    return data


def get_safe_voice_manifest(path: str, *, allow_retry: bool = False) -> list[dict]:
    """Read and validate manifest.json safely with bounded regular-file I/O."""
    raw = _read_regular_file_bounded(path, MAX_MANIFEST_BYTES, "manifest", allow_retry=allow_retry)
    data = _loads_safe_json(raw, "manifest", max_depth=MAX_MANIFEST_JSON_DEPTH)
    if not isinstance(data, list):
        raise ValueError("manifest must contain a JSON list")
    for index, row in enumerate(data, 1):
        if not isinstance(row, dict):
            raise ValueError(f"manifest row {index} must be a JSON object")
    return data


def _get_safe_adapter_alias_map(models_dir: str) -> dict[str, str]:
    """Read adapter_id_aliases.json safely when present; caller holds lock."""
    alias_path = os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)
    try:
        raw = _read_regular_file_bounded(
            alias_path, MAX_ALIAS_REGISTRY_BYTES, "adapter ID alias registry"
        )
    except FileNotFoundError:
        return {}
    data = _loads_safe_json(raw, "adapter ID alias registry", max_depth=MAX_MANIFEST_JSON_DEPTH)
    return get_validated_adapter_alias_registry(data)


def _require_adapter_publication_recovered(models_dir: str) -> None:
    pending = get_adapter_publication_recovery_command(models_dir)
    if pending:
        raise ValueError(f"adapter publication recovery is required: run {pending}")


def _is_identified_row(row: dict) -> bool:
    row_id = row.get("id")
    return isinstance(row_id, str) and bool(row_id)


def _get_row_adapter_family(
    models_dir: str,
    row: dict,
    models_aliases: dict[str, str],
) -> tuple[str, dict[str, str], str | None]:
    """Return (adapter_root, alias_map, adapter_abs) after fencing any external root."""
    adapter_path = row.get("adapter_path")
    if isinstance(adapter_path, str) and adapter_path.strip():
        adapter_abs = os.path.abspath(adapter_path)
        adapter_parent = os.path.dirname(adapter_abs)
        if os.path.normcase(adapter_parent) != os.path.normcase(models_dir):
            _require_adapter_publication_recovered(adapter_parent)
            return adapter_parent, _get_safe_adapter_alias_map(adapter_parent), adapter_abs
        return models_dir, models_aliases, adapter_abs
    return models_dir, models_aliases, None


def _require_row_checkpoint_recovered(
    models_dir: str,
    live_row: dict,
    alias_map: dict[str, str],
) -> None:
    adapter_root, family_aliases, adapter_abs = _get_row_adapter_family(
        models_dir, live_row, alias_map
    )
    candidates = []
    if adapter_abs is not None:
        candidates.append(adapter_abs)
        adapter_name = os.path.basename(adapter_abs)
        if adapter_name:
            resolved_name = family_aliases.get(os.path.normcase(adapter_name), adapter_name)
            try:
                validate_adapter_name(resolved_name)
            except ValueError:
                resolved_name = None
            if resolved_name is not None:
                candidates.append(os.path.join(adapter_root, resolved_name))
    if _is_identified_row(live_row):
        row_id = live_row["id"]
        resolved_id = family_aliases.get(os.path.normcase(row_id), row_id)
        try:
            validate_adapter_name(resolved_id)
        except ValueError:
            resolved_id = None
        if resolved_id is not None:
            candidates.append(os.path.join(adapter_root, resolved_id))
    seen = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(candidate))
        if key in seen:
            continue
        seen.add(key)
        if is_adapter_checkpoint_recovery_pending(candidate):
            raise ValueError("checkpoint recovery is required before updating manifest")


def _find_matching_manifest_index(
    live_manifest: list[dict],
    target_entry: dict,
    alias_map: dict[str, str],
) -> int | None:
    """Locate the live manifest row corresponding to target_entry, or None if deleted."""
    if _is_identified_row(target_entry):
        target_id = target_entry["id"]
        target_key = os.path.normcase(target_id)
        canonical_id = alias_map.get(target_key, target_id)
        canonical_key = os.path.normcase(canonical_id)

        history_keys = {target_key, canonical_key}
        by_history = [
            idx for idx, row in enumerate(live_manifest)
            if isinstance(row.get("previous_ids"), list)
            and any(
                isinstance(prev, str) and os.path.normcase(prev) in history_keys
                for prev in row["previous_ids"]
            )
        ]

        search_ids = [canonical_id] if canonical_id == target_id else [canonical_id, target_id]
        matched_by_id = []
        for candidate_id in search_ids:
            candidate_key = os.path.normcase(candidate_id)
            folded = [
                idx for idx, row in enumerate(live_manifest)
                if _is_identified_row(row) and os.path.normcase(row["id"]) == candidate_key
            ]
            if len(folded) > 1:
                raise ValueError("duplicate adapter ID in manifest")
            if len(folded) == 1:
                matched_by_id.append(folded[0])

        distinct_id_matches = list(dict.fromkeys(matched_by_id))
        if len(distinct_id_matches) > 1:
            raise ValueError("ambiguous historical adapter ID in manifest")
        if len(distinct_id_matches) == 1:
            match_idx = distinct_id_matches[0]
            if any(idx != match_idx for idx in by_history):
                raise ValueError("ambiguous historical adapter ID in manifest")
            return match_idx

        if len(by_history) == 1:
            match_idx = by_history[0]
            matched_row = live_manifest[match_idx]
            if _is_identified_row(matched_row):
                matched_key = os.path.normcase(matched_row["id"])
                same_current = [
                    idx for idx, row in enumerate(live_manifest)
                    if _is_identified_row(row) and os.path.normcase(row["id"]) == matched_key
                ]
                if len(same_current) > 1:
                    raise ValueError("duplicate adapter ID in manifest")
            return match_idx
        if len(by_history) > 1:
            raise ValueError("ambiguous historical adapter ID in manifest")
        return None

    legacy_indices = [
        idx for idx, row in enumerate(live_manifest)
        if not _is_identified_row(row)
    ]
    for idx in legacy_indices:
        if live_manifest[idx] == target_entry:
            return idx
    legacy_key = (
        target_entry.get("dataset_id"),
        target_entry.get("zip_source"),
        target_entry.get("name"),
    )
    by_key = [
        idx for idx in legacy_indices
        if (
            live_manifest[idx].get("dataset_id"),
            live_manifest[idx].get("zip_source"),
            live_manifest[idx].get("name"),
        ) == legacy_key
    ]
    if len(by_key) == 1:
        return by_key[0]
    if len(by_key) > 1:
        raise ValueError("ambiguous legacy row in manifest")
    return None


def _validate_voice_features_finite(voice_features: dict) -> None:
    if not isinstance(voice_features, dict):
        raise ValueError("voice_features must be a JSON object")
    for key, value in voice_features.items():
        if not isinstance(key, str) or _has_lone_surrogate(key):
            raise ValueError("voice_features keys must be valid Unicode strings")
        if key == "pitch_status":
            if not isinstance(value, str) or _has_lone_surrogate(value):
                raise ValueError("voice_features pitch_status must be a valid Unicode string")
            continue
        if type(value) is bool or not isinstance(value, (int, float)):
            raise ValueError(f"voice_features {key} must be a finite number")
        try:
            is_finite = math.isfinite(value)
        except OverflowError:
            is_finite = False
        if not is_finite:
            raise ValueError(f"voice_features {key} must be a finite number")


def _get_locked_voice_manifest(models_dir: str, manifest_path: str) -> list[dict]:
    """Acquire shared naming lock, check pending recovery, and reload manifest."""
    with lock_adapter_naming(models_dir, manifest_path):
        _require_adapter_publication_recovered(models_dir)
        return get_safe_voice_manifest(manifest_path)


def _resolve_matching_manifest_index(
    models_dir: str,
    live_manifest: list[dict],
    target_entry: dict,
    alias_map: dict[str, str],
) -> int | None:
    adapter_root, family_aliases, _ = _get_row_adapter_family(
        models_dir, target_entry, alias_map
    )
    if os.path.normcase(adapter_root) == os.path.normcase(models_dir):
        return _find_matching_manifest_index(live_manifest, target_entry, alias_map)
    effective_aliases = dict(alias_map)
    for old_key, new_id in family_aliases.items():
        existing = effective_aliases.get(old_key)
        if existing is not None and os.path.normcase(existing) != os.path.normcase(new_id):
            raise ValueError("ambiguous historical adapter ID in manifest")
        effective_aliases[old_key] = new_id
    return _find_matching_manifest_index(live_manifest, target_entry, effective_aliases)


def _get_live_target_entry(
    models_dir: str,
    manifest_path: str,
    target_entry: dict,
) -> dict | None:
    """Resolve the current manifest row before starting work, or None if deleted."""
    with lock_adapter_naming(models_dir, manifest_path):
        _require_adapter_publication_recovered(models_dir)
        live_manifest = get_safe_voice_manifest(manifest_path)
        alias_map = _get_safe_adapter_alias_map(models_dir)
        match_index = _resolve_matching_manifest_index(models_dir, live_manifest, target_entry, alias_map)
        if match_index is None:
            return None
        live_row = live_manifest[match_index]
        _require_row_checkpoint_recovered(models_dir, live_row, alias_map)
        return copy.deepcopy(live_row)


def apply_profile_manifest_update(
    manifest_path: str,
    target_entry: dict,
    voice_features: dict,
    voice_profile: str | None = None,
) -> bool:
    """Commit one profiled row under lock_adapter_naming without losing concurrent edits.

    Returns True when the matching row was updated and written atomically, or
    False when the row was concurrently deleted before commit.
    """
    _validate_voice_features_finite(voice_features)
    if voice_profile is not None and (not isinstance(voice_profile, str) or _has_lone_surrogate(voice_profile)):
        raise ValueError("voice_profile must be a valid Unicode string")
    manifest_abs = os.path.abspath(manifest_path)
    models_dir = os.path.dirname(manifest_abs)
    with lock_adapter_naming(models_dir, manifest_abs):
        _require_adapter_publication_recovered(models_dir)
        live_manifest = get_safe_voice_manifest(manifest_abs)
        alias_map = _get_safe_adapter_alias_map(models_dir)
        match_index = _resolve_matching_manifest_index(models_dir, live_manifest, target_entry, alias_map)
        if match_index is None:
            return False
        live_row = live_manifest[match_index]
        _require_row_checkpoint_recovered(models_dir, live_row, alias_map)
        live_row["voice_features"] = copy.deepcopy(voice_features)
        if voice_profile is not None:
            live_row["voice_profile"] = voice_profile
        atomic_json_write(
            live_manifest,
            manifest_abs,
            allow_nonatomic_fallback=False,
            encoder=_StrictJSONEncoder,
        )
        return True


def atomic_csv_write(rows: list[dict], target_path: str) -> None:
    """Atomically replace the profile CSV with rows from the current manifest."""
    directory = os.path.dirname(target_path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=directory)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def run_preflight(manifest_path: str, model_path: str,
                  output_csv: str, epub_dirs: list[str]) -> dict:
    """Check profiler prerequisites, probing output writability with a temp file."""
    errors = []
    warnings = []
    if DEPENDENCY_ERROR is not None:
        errors.append(f"acoustic dependency unavailable: {type(DEPENDENCY_ERROR).__name__}")
    try:
        from llama_cpp import Llama
        if Llama is None:
            errors.append("llama_cpp.Llama is unavailable")
    except (ImportError, OSError, RuntimeError, AttributeError) as e:
        errors.append(f"llama_cpp unavailable: {type(e).__name__}")
    try:
        get_safe_voice_manifest(manifest_path, allow_retry=True)
    except (OSError, ValueError, RecursionError) as e:
        errors.append(f"manifest unreadable: {get_safe_error(e)}")
    try:
        models_dir = os.path.dirname(os.path.abspath(manifest_path))
        _require_adapter_publication_recovered(models_dir)
    except (OSError, ValueError) as e:
        errors.append(get_safe_error(e))
    if not os.path.isfile(model_path):
        errors.append(f"model not found: {get_safe_file_name(model_path)}")
    output_dir = os.path.dirname(os.path.abspath(output_csv))
    probe_dir = output_dir
    while not os.path.exists(probe_dir):
        parent = os.path.dirname(probe_dir)
        if parent == probe_dir:
            break
        probe_dir = parent
    probe_path = None
    try:
        fd, probe_path = tempfile.mkstemp(prefix=".voice_profiler_check_", dir=probe_dir)
        os.close(fd)
    except OSError:
        errors.append("output directory is not writable")
    finally:
        if probe_path:
            try:
                os.remove(probe_path)
            except OSError:
                errors.append(f"preflight probe could not be removed: {get_safe_file_name(probe_path)}")
    for path in epub_dirs:
        if not os.path.isdir(path) or not os.access(path, os.R_OK):
            warnings.append("EPUB directory is not readable")
    return {"status": "passed" if not errors else "failed",
            "errors": errors, "warnings": warnings}


def describe_model_init_error(error: Exception) -> str:
    """Turn common llama.cpp startup failures into an actionable one-line error."""
    detail = str(error).strip() or type(error).__name__
    lowered = detail.lower()
    if "out of memory" in lowered or "memory allocation" in lowered:
        return f"insufficient GPU memory while loading the profiler model: {type(error).__name__}"
    if "gguf" in lowered or "magic" in lowered:
        return f"invalid or incompatible GGUF model: {type(error).__name__}"
    return f"profiler model initialization failed: {type(error).__name__}"
PROFILER_PATHS = get_profiler_paths(SCRIPT_DIR)
MANIFEST = PROFILER_PATHS["manifest"]
MODEL_PATH = PROFILER_PATHS["model"]
OUTPUT_CSV = PROFILER_PATHS["output_csv"]


# ── Acoustic analysis ─────────────────────────────────────────────────────────

from voice_acoustics import is_measured_pitch, get_pitch_gender_estimate, get_profiler_acoustic_operations

def analyze_ref_wav(wav_bytes: bytes) -> dict:
    y, sr = librosa.load(io.BytesIO(wav_bytes), sr=22050, mono=True)
    duration = len(y) / sr
    operations = get_profiler_acoustic_operations(y, sr)

    # Pitch via probabilistic YIN.
    #
    # Plain librosa.yin returns a pitch for EVERY frame, including silence,
    # breaths and unvoiced consonants, and it has no voiced/unvoiced decision.
    # Measured on the eight lora_models reference samples: only 33% of frames
    # are actually voiced, so two thirds of what yin reported was noise that
    # the 60-380Hz filter could not remove - spurious estimates land inside
    # that band. The effect was a mean f0 disagreement of 17.6 Hz and a std_f0
    # inflated 1.4x, on figures that feed voice naming and dedup. 17.6 Hz is
    # the width of a voice category, not a rounding error.
    #
    # pyin makes the voiced/unvoiced decision explicitly and returns NaN where
    # there is no pitch. It is several times slower, which is irrelevant here:
    # this runs once per reference sample, not per generated line.
    #
    # Verified NOT to octave-double, which was the obvious way this could have
    # made things worse: energy at f0/2 relative to f0 is 0.01-0.08 across the
    # reference samples, so the fundamentals it reports are real.
    #
    # CONSEQUENCE WORTH KNOWING. name_voices.py assigns gender from
    # mean_f0 >= 165, and on these samples the corrected pitch moves three of
    # twelve voices across that line. That is not this function's error - a
    # bright male tenor really does sit near 180 Hz, and the threshold was
    # always too crude to separate him from a contralto. Better pitch removes
    # the noise that was hiding it.
    f0, voiced_flag, _ = operations["pyin"]()
    voiced = f0[voiced_flag & ~np.isnan(f0)]
    mean_f0 = float(np.mean(voiced)) if len(voiced) > 0 else 0.0
    std_f0  = float(np.std(voiced))  if len(voiced) > 0 else 0.0

    # Energy
    rms = operations["rms"]()[0]
    mean_rms = float(np.mean(rms))

    # Brightness (spectral centroid)
    centroid = operations["centroid"]()[0]
    mean_centroid = float(np.mean(centroid))

    # Spectral rolloff — where 85% of energy lives; low = dark/warm, high = bright
    rolloff = operations["rolloff"]()[0]
    mean_rolloff = float(np.mean(rolloff))

    # Voice smoothness: harmonic component energy vs total energy
    # Calibrated for speech (speech median ~0.37, max ~0.75 — much lower than instruments)
    harm_rms = float(np.mean(operations["harmonic"]()[0]))
    total_rms = mean_rms + 1e-8
    smoothness = harm_rms / total_rms

    # Spectral flatness — noise-like quality; calibrated for speech (median ~0.037)
    flatness = float(np.mean(operations["flatness"]()[0]))

    # Speaking rate
    onsets = operations["onset"]()
    rate = len(onsets) / duration if duration > 0 else 0.0

    return {
        'pitch_status':  'measured' if len(voiced) else 'unvoiced',
        'voiced_frame_count': len(voiced),
        'mean_f0':       mean_f0,
        'std_f0':        std_f0,
        'mean_rms':      mean_rms,
        'mean_centroid': mean_centroid,
        'mean_rolloff':  mean_rolloff,
        'smoothness':    smoothness,
        'flatness':      flatness,
        'speaking_rate': rate,
        'duration':      duration,
    }


def interpret_features(f: dict) -> str:
    """Rich human-readable feature summary for the LLM prompt."""
    f0  = f['mean_f0']
    std = f['std_f0']
    rms = f['mean_rms']
    rate = f['speaking_rate']
    rolloff  = f['mean_rolloff']
    smooth   = f['smoothness']
    flat     = f['flatness']

    # Pitch / gender / register + rough age decade estimate
    if not is_measured_pitch(f0):
        pitch_label = "unknown pitch (no voiced frames)"
        age_est = "no pitch-based age estimate"
    elif f0 < 100:
        pitch_label = "very deep bass male"
        age_est = "likely 50s–70s"
    elif f0 < 125:
        pitch_label = "deep baritone male"
        age_est = "likely 40s–60s"
    elif f0 < 145:
        pitch_label = "baritone male"
        age_est = "likely 35s–55s"
    elif f0 < 165:
        pitch_label = "tenor / upper-register male"
        age_est = "likely 25s–45s"
    elif f0 < 185:
        pitch_label = "low alto / mature female"
        age_est = "likely 40s–60s"
    elif f0 < 210:
        pitch_label = "mezzo-soprano female"
        age_est = "likely 30s–50s"
    elif f0 < 250:
        pitch_label = "soprano female"
        age_est = "likely 20s–40s"
    else:
        pitch_label = "high soprano female"
        age_est = "likely teens–30s"

    # Pitch variation → delivery style
    if not is_measured_pitch(f0):
        variation = "unknown (no voiced frames)"
    elif std < 18:
        variation = "nearly monotone, flat affect"
    elif std < 30:
        variation = "controlled, measured variation"
    elif std < 50:
        variation = "moderate natural variation"
    elif std < 70:
        variation = "expressive range"
    else:
        variation = "wide dramatic range, theatrical"

    # Voice texture — thresholds calibrated to speech (smoothness median ~0.37, max ~0.75)
    if smooth > 0.55:
        texture = "smooth, clean tone"
    elif smooth > 0.43 and flat < 0.04:
        texture = "warm, slightly rounded texture"
    elif smooth > 0.43:
        texture = "warm but somewhat airy"
    elif smooth > 0.30 and flat > 0.08:
        texture = "breathy, airy quality"
    elif smooth > 0.30 and flat < 0.04:
        texture = "moderately textured, warm"
    elif smooth > 0.30:
        texture = "slightly husky texture"
    elif flat > 0.08:
        texture = "breathy with rough edges"
    elif smooth < 0.20:
        texture = "gravelly, rough, husky"
    else:
        texture = "husky, noticeably textured"

    # Brightness
    if rolloff < 2500:
        brightness = "very dark/warm resonance"
    elif rolloff < 3500:
        brightness = "warm, rounded tone"
    elif rolloff < 5000:
        brightness = "balanced, full tone"
    elif rolloff < 7000:
        brightness = "bright, clear tone"
    else:
        brightness = "very bright, thin/crisp tone"

    # Energy
    if rms < 0.025:
        energy = "soft, intimate volume"
    elif rms < 0.05:
        energy = "moderate conversational volume"
    elif rms < 0.09:
        energy = "strong, projected delivery"
    else:
        energy = "loud, powerful projection"

    # Pace
    if rate < 2.5:
        pace = "very slow, deliberate"
    elif rate < 3.5:
        pace = "slow, measured"
    elif rate < 4.5:
        pace = "moderate pace"
    elif rate < 5.5:
        pace = "brisk pace"
    else:
        pace = "rapid-fire delivery"

    pitch_summary = (f"{f0:.0f}Hz → {pitch_label}, {age_est}" if is_measured_pitch(f0)
                     else f"{pitch_label}; {age_est}")
    return (
        f"Pitch: {pitch_summary}\n"
        f"Pitch variation: {std:.0f}Hz → {variation}\n"
        f"Voice texture: {texture}\n"
        f"Tone brightness: {brightness}\n"
        f"Volume: {energy}\n"
        f"Pace: {pace}"
    )


# ── EPUB extraction ──────────────────────────────────────────────────────────

from html.parser import HTMLParser

class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self._skip = True
        if tag in ('p', 'div', 'br', 'h1', 'h2', 'h3', 'h4'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def text(self):
        return re.sub(r'\n{3,}', '\n\n', ''.join(self.parts)).strip()


def find_epub(dataset_id: str, epub_dirs: list[str]) -> str | None:
    """Find EPUB matching this adapter — first by ASIN, then by title tokens."""
    _, title, asin = get_dataset_identity(dataset_id)
    title_words = [word for word in re.sub(r"[^a-z0-9 ]", " ", title.lower()).split()
                   if len(word) >= 2]

    # Collect all candidates with scores, return best
    candidates = []
    for epub_dir in epub_dirs:
        if not os.path.isdir(epub_dir):
            continue
        for fname in sorted(os.listdir(epub_dir)):
            if not fname.lower().endswith('.epub'):
                continue
            fl = fname.lower()
            # Exact ASIN match wins immediately
            if asin and f"[{asin.lower()}]" in fl:
                return os.path.join(epub_dir, fname)
            if title_words:
                hits = sum(1 for w in title_words if re.search(rf'\b{re.escape(w)}\b', fl))
                ratio = hits / len(title_words)
                # Require >60% of title words to match
                if ratio > 0.6:
                    candidates.append((ratio, os.path.join(epub_dir, fname)))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    # Fallback: if any title word is a standalone number, try matching that alone
    number_words = [w for w in title_words if w.isdigit()]
    for num in number_words:
        for epub_dir in epub_dirs:
            if not os.path.isdir(epub_dir):
                continue
            for fname in sorted(os.listdir(epub_dir)):
                if fname.lower().endswith('.epub') and re.search(rf'\b{num}\b', fname.lower()):
                    return os.path.join(epub_dir, fname)
    return None


def extract_epub_passage(epub_path: str, target_chars: int = 600) -> str:
    """Pull a prose passage from ~20% into the book (past front matter)."""
    def get_local_member_path(href, directory=""):
        uri = urlsplit(href)
        if uri.scheme or uri.netloc:
            return None
        path = unquote(uri.path)
        if not path or path.startswith("/"):
            return None
        resolved = posixpath.normpath(posixpath.join(directory, path))
        if resolved == ".." or resolved.startswith("../"):
            return None
        return resolved

    try:
        with zipfile.ZipFile(epub_path, 'r') as zf:
            names = set(zf.namelist())
            if 'META-INF/container.xml' not in names:
                return ""
            remaining_bytes = MAX_EPUB_PASSAGE_BYTES
            def read_member(name, limit):
                nonlocal remaining_bytes
                data = read_zip_member_bounded(zf, name, min(limit, remaining_bytes))
                remaining_bytes -= len(data)
                return data
            container = parse_epub_xml(
                read_member('META-INF/container.xml', MAX_EPUB_XML_BYTES),
                'META-INF/container.xml', package=True)
            opf_path = None
            for node in container.iter():
                if node.tag.rsplit("}", 1)[-1] == "rootfile":
                    member = get_local_member_path(node.get("full-path", ""))
                    if member and member.endswith(".opf"):
                        opf_path = member
                        break
            if not opf_path or opf_path not in names:
                return ""
            opf_dir = posixpath.dirname(opf_path)
            opf = parse_epub_xml(read_member(opf_path, MAX_EPUB_XML_BYTES), opf_path,
                                 package=True)
            spine_ids = [node.get("idref") for node in opf.iter()
                         if node.tag.rsplit("}", 1)[-1] == "itemref" and node.get("idref")]
            manifest = {node.get("id"): node.get("href") for node in opf.iter()
                        if node.tag.rsplit("}", 1)[-1] == "item" and node.get("id")}

            start = max(1, len(spine_ids) // 5) if len(spine_ids) > 1 else 0  # skip front matter when possible
            collected = ""
            for item_id in spine_ids[start:]:
                href = manifest.get(item_id, "")
                if not href:
                    continue
                fpath = get_local_member_path(href, opf_dir)
                if fpath is None:
                    continue
                if fpath not in names:
                    fpath = get_local_member_path(href)
                if fpath not in names:
                    continue
                # One EPUB markup decision (Rule 15): a UTF-32 or NUL-bearing
                # chapter raises the named refusal instead of being decoded
                # into a NUL-interleaved passage (#2448, review 3 N6). Only the
                # decode is caught below: the bounded member read keeps its
                # archive-budget refusal for the whole book.
                chapter_bytes = read_member(fpath, MAX_EPUB_CHAPTER_BYTES)
                try:
                    html_bytes = decode_epub_markup(chapter_bytes, resource=fpath)
                except ValueError as error:
                    # A refused chapter is extraction's #2368 refusal, so skip
                    # only this chapter and sample the rest (review 9 LOW-1);
                    # discarding the whole book's passage replaced a clean
                    # reading with an empty one when the refusal was in a
                    # comment. origin/main returned a lossy passage instead.
                    print(f"  WARNING skipping EPUB chapter {get_safe_file_name(fpath)}: {get_safe_error(error)}",
                          flush=True)
                    continue
                p = _TextExtractor()
                p.feed(html_bytes)
                raw = p.text()
                paras = [x.strip() for x in raw.split('\n\n') if len(x.strip()) > 80]
                for para in paras[:4]:
                    collected += para + " "
                if len(collected) >= target_chars:
                    break
            return collected[:target_chars].strip()
    except Exception as e:
        print(f"  WARNING reading EPUB passage: {get_safe_error(e)}", flush=True)
        return ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_entry_dataset_id(entry: dict) -> str:
    value = entry.get("dataset_id", entry.get("name", ""))
    return value if isinstance(value, str) else ""


def get_dataset_identity(dataset_id: str) -> tuple[str, str, str | None]:
    """Return narrator, book title, and ASIN parsed from a training dataset ID."""
    if not isinstance(dataset_id, str):
        return "", "", None
    s = dataset_id.removeprefix("narrator_")
    s = re.sub(r"_char\d+_vol\d+$", "", s)
    m = re.search(r"_([bB][a-zA-Z0-9]{9}|\d{10})(?:_|$)", s)
    asin = m.group(1).upper() if m else None
    if m:
        s = s[:m.start()]
    parts = [p for p in s.split("_") if p]
    name_count = 3 if len(parts) >= 3 and len(parts[1]) == 1 else min(2, len(parts))
    narrator = " ".join(part.title() for part in parts[:name_count])
    title = " ".join(part.title() for part in parts[name_count:])
    return narrator, title, asin


def parse_narrator_name(dataset_id: str) -> str:
    """Extract a readable narrator name from dataset_id."""
    narrator, _, _ = get_dataset_identity(dataset_id)
    return narrator


def get_ref_wav(zip_path: str) -> bytes | None:
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            if 'ref.wav' in zf.namelist():
                return read_zip_member_bounded(zf, 'ref.wav', MAX_REF_WAV_BYTES)
    except Exception as e:
        print(f"  ERROR reading zip: {get_safe_error(e)}", flush=True)
    return None


def get_ref_text(zip_path: str) -> str:
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            if 'ref_text.txt' in zf.namelist():
                return read_zip_member_bounded(zf, 'ref_text.txt', MAX_REF_TEXT_BYTES).decode('utf-8').strip()
    except Exception as e:
        print(f"  WARNING reading reference text: {get_safe_error(e)}", flush=True)
    return ""


def get_profile_reference(entry, manifest_path):
    """Capture one admitted serving pair, retaining unidentified ZIP-only rows."""
    adapter_path = entry.get('adapter_path')
    if 'adapter_path' in entry:
        if not isinstance(adapter_path, str) or not adapter_path.strip():
            raise ValueError('adapter_path must identify a trained adapter directory')
    elif entry.get('id'):
        validate_adapter_name(entry['id'])
        candidate = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), entry['id'])
        resolved = get_resolved_adapter_path(candidate)
        if os.path.lexists(resolved) or resolved != candidate:
            adapter_path = candidate
    if adapter_path is None:
        return get_ref_wav(entry['zip_source']), get_ref_text(entry['zip_source'])

    with ensure_adapter_checkpoint(adapter_path) as adapter:
        for name in GENERATION_FILES:
            path = adapter / name
            if path.is_symlink() or not path.is_file():
                raise ValueError('Adapter serving artifact must be a regular file: ' + name)
        if (adapter / 'ref_sample.wav').stat().st_size > MAX_REF_WAV_BYTES:
            raise AdapterReferenceError('Adapter reference audio exceeds the byte limit')
        generation = get_adapter_generation_sha256(adapter)
        with (adapter / 'ref_sample.wav').open('rb') as handle:
            if os.fstat(handle.fileno()).st_size > MAX_REF_WAV_BYTES:
                raise AdapterReferenceError('Adapter reference audio exceeds the byte limit')
            # Bound JSON overhead too; the paired transcript retains its own 1-MiB cap.
            meta = get_adapter_serving_metadata(adapter, MAX_REF_WAV_BYTES + MAX_REF_TEXT_BYTES)
            text = meta['ref_sample_text']
            if len(text.encode('utf-8')) > MAX_REF_TEXT_BYTES:
                raise AdapterReferenceError('Adapter reference text exceeds the byte limit')
            wav_bytes = handle.read(MAX_REF_WAV_BYTES + 1)
        if len(wav_bytes) > MAX_REF_WAV_BYTES:
            raise AdapterReferenceError('Adapter reference audio exceeds the byte limit')
        if get_adapter_generation_sha256(adapter) != generation:
            raise AdapterReferenceError('Adapter generation changed during reference capture')
    return wav_bytes, text


def parse_book_title(dataset_id: str) -> str:
    """Extract book title from dataset_id after stripping narrator name and suffixes."""
    _, title, _ = get_dataset_identity(dataset_id)
    return title


def profile_csv_row(entry: dict) -> dict | None:
    """Build one CSV row from a completed manifest profile."""
    if not isinstance(entry, dict):
        return None
    profile = entry.get("voice_profile")
    features = entry.get("voice_features")
    if not isinstance(profile, str) or not profile or not isinstance(features, dict):
        return None
    dataset_id = _get_entry_dataset_id(entry)
    mean_f0 = features.get("mean_f0", 0)
    try:
        gender_est = get_pitch_gender_estimate(mean_f0)
    except OverflowError:
        gender_est = "unknown"
    return {
        "id": entry.get("id", ""),
        "narrator": parse_narrator_name(dataset_id),
        "best_loss": entry.get("best_loss", entry.get("final_loss", 0)),
        "voice_profile": profile,
        "gender_est": gender_est,
        "mean_f0": mean_f0,
        "std_f0": features.get("std_f0", 0),
        "speaking_rate": features.get("speaking_rate", 0),
    }


# ── LLM description ───────────────────────────────────────────────────────────

SYSTEM_MSG = (
    "You are a voice casting director for audiobooks. "
    "You write precise slate cards telling producers what a voice sounds like "
    "and what character type it should portray. Never use generic filler."
)

USER_TEMPLATE = """\
Write a voice casting description for this audiobook narrator.

Narrator: {narrator}
Book: {book_title}
Narrator's ref clip: "{ref_text}"
Book prose sample: "{book_passage}"

Acoustic data:
{summary}

Write ONE line (12-18 words) with TWO parts separated by " — ":
Part 1: What makes this voice DISTINCTIVE — use the book's genre/tone and the prose sample to inform the voice character
Part 2: Best CHARACTER AGE AND TYPE for this voice, specific to the kind of story it suits

BANNED: highly expressive, dynamic, engaging, tone, delivery
Use register words: baritone / tenor / alto / soprano / bass / mezzo
Use texture words: weathered / crisp / silky / husky / breathy / warm / gravelly / rich / bright / velvety

Examples:
- Rich weathered baritone, battle-worn and deliberate — best for 40s–60s fantasy commanders and veterans
- Bright clear soprano, quick-witted and playful — best for teenage to 20s anime-style heroines
- Warm intimate alto, literary and introspective — best for 30s–40s literary fiction female leads
- Deep gravelly bass, slow gothic authority — best for 60s+ Dracula-era aristocrats and elders
- Crisp bright tenor, urban and irreverent — best for 20s–30s contemporary male protagonists
- Silky cool mezzo, politically sharp and composed — best for 30s–50s sci-fi diplomats and spies

Voice casting line (one line, no quotes):"""


def llm_describe(llm, narrator: str, summary: str,
                 book_title: str = "", ref_text: str = "",
                 book_passage: str = "") -> str:
    ref_preview     = (ref_text[:120]     + "…") if len(ref_text)     > 120 else ref_text
    passage_preview = (book_passage[:400] + "…") if len(book_passage) > 400 else book_passage
    prompt = USER_TEMPLATE.format(
        narrator=narrator,
        book_title=book_title or "unknown",
        ref_text=ref_preview or "(not available)",
        book_passage=passage_preview or "(not available)",
        summary=summary,
    )
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=80,
        temperature=0.6,
        stop=["\n"],
    )
    description = resp['choices'][0]['message']['content'].strip().strip('"').strip("'").strip()
    if not description:
        raise ValueError("empty voice-profile response")
    return description


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    # Preserve the selected output encoding, but escape characters a redirected
    # legacy Windows console cannot represent instead of aborting publication.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Profile narrator voices via acoustics + LLM")
    parser.add_argument("--manifest",   default=MANIFEST)
    parser.add_argument("--model",      default=MODEL_PATH,    help="Path to GGUF model")
    parser.add_argument("--device", type=normalize_device, default="auto",
                        help="Execution device; cpu disables GPU offloading")
    parser.add_argument("--output_csv", default=OUTPUT_CSV)
    parser.add_argument("--epub-dir", dest="epub_dirs", action="append", default=[],
                        help="Optional EPUB search directory (repeatable)")
    parser.add_argument("--dry_run",    action="store_true",   help="Acoustics only, skip LLM")
    parser.add_argument("--overwrite",  action="store_true",   help="Re-profile existing entries")
    parser.add_argument("--check", action="store_true",
                        help="Validate prerequisites without loading the model or writing files")
    args = parser.parse_args()

    if args.check:
        report = run_preflight(args.manifest, args.model, args.output_csv, args.epub_dirs)
        print(json.dumps(report), flush=True)
        return 0 if report["status"] == "passed" else 1

    manifest_abs = os.path.abspath(args.manifest)
    models_dir = os.path.dirname(manifest_abs)
    try:
        initial_manifest = get_safe_voice_manifest(manifest_abs, allow_retry=True)
    except FileNotFoundError:
        print(f"ERROR: manifest not found: {get_safe_file_name(args.manifest)} (run batch_train_lora.py first)")
        return 1
    except (OSError, ValueError) as e:
        print(f"ERROR: manifest unreadable: {get_safe_error(e)}", flush=True)
        return 1

    batch = [e for e in initial_manifest if isinstance(e.get('zip_source'), str) and e['zip_source']]
    todo  = [copy.deepcopy(e) for e in batch if args.overwrite or not e.get('voice_profile')]
    del initial_manifest

    print(f"{len(batch)} adapters with zip_source — {len(todo)} to profile")
    if not todo:
        if not args.dry_run:
            try:
                live_manifest = _get_locked_voice_manifest(models_dir, manifest_abs)
            except (OSError, ValueError) as e:
                print(f"ERROR: manifest unreadable: {get_safe_error(e)}", flush=True)
                return 1
            csv_rows = [row for entry in live_manifest
                        if (row := profile_csv_row(entry)) is not None]
            try:
                atomic_csv_write(csv_rows, args.output_csv)
            except (OSError, ValueError) as e:
                print(f"ERROR: unable to write profile CSV: {get_safe_error(e)}", flush=True)
                return 1
            print(f"CSV: {get_safe_file_name(args.output_csv)}")
        print("All already profiled. Use --overwrite to redo.")
        return 0

    if not args.dry_run:
        report = run_preflight(args.manifest, args.model, args.output_csv, args.epub_dirs)
        if report["status"] != "passed":
            print("ERROR: " + "; ".join(report["errors"]), flush=True)
            return 1

    # Load LLM once (expensive — ~10-20s for 14B Q6)
    llm = None
    if not args.dry_run:
        if not os.path.exists(args.model):
            print(f"ERROR: model not found: {get_safe_file_name(args.model)}")
            return 1
        print(f"Loading LLM: {os.path.basename(args.model)} …", flush=True)
        try:
            from llama_cpp import Llama
            llm = Llama(
                model_path=args.model,
                n_ctx=2048,
                n_gpu_layers=0 if args.device == "cpu" else -1,
                verbose=False,
            )
        except Exception as e:
            print(f"ERROR: {describe_model_init_error(e)}", flush=True)
            return 1
        print("LLM ready.\n", flush=True)

    processed_count = 0
    errors = 0
    # This invocation uses one EPUB match/passage snapshot per book.
    epub_matches = {}
    epub_passages = {}

    for i, target_entry in enumerate(todo, 1):
        entry = target_entry
        if not args.dry_run:
            try:
                live_entry = _get_live_target_entry(models_dir, manifest_abs, target_entry)
            except (OSError, ValueError) as e:
                print(f"ERROR: manifest unreadable: {get_safe_error(e)}", flush=True)
                return 1
            if live_entry is None:
                print(f"[{i:3d}/{len(todo)}] SKIP — adapter removed from manifest", flush=True)
                continue
            if not args.overwrite and live_entry.get("voice_profile"):
                print(f"[{i:3d}/{len(todo)}] SKIP — adapter already profiled", flush=True)
                continue
            entry = live_entry

        dataset_id = _get_entry_dataset_id(entry)
        best_loss  = entry.get('best_loss', entry.get('final_loss', 0))

        print(f"[{i:3d}/{len(todo)}] {get_safe_file_name(dataset_id)[:72]}", flush=True)

        try:
            wav_bytes, ref_text = get_profile_reference(entry, args.manifest)
        except Exception as e:
            # Other validation messages can quote a rejected adapter ID.
            reason = str(e) if isinstance(e, AdapterReferenceError) else type(e).__name__
            print(f"  ERROR reading serving reference: {reason}", flush=True)
            errors += 1
            continue
        if wav_bytes is None:
            print(f"  SKIP — no ref.wav", flush=True)
            errors += 1
            continue

        try:
            features = analyze_ref_wav(wav_bytes)
            summary  = interpret_features(features)
        except Exception as e:
            print(f"  ERROR in acoustic analysis: {type(e).__name__}", flush=True)
            errors += 1
            continue

        print(f"  {summary}", flush=True)

        narrator     = parse_narrator_name(dataset_id)
        book_title   = parse_book_title(dataset_id)
        description  = summary  # fallback for dry_run

        _, title, asin = get_dataset_identity(dataset_id)
        book_key = (title, asin)
        if book_key not in epub_matches:
            epub_matches[book_key] = find_epub(dataset_id, args.epub_dirs)
        epub_path = epub_matches[book_key]
        if epub_path and epub_path not in epub_passages:
            epub_passages[epub_path] = extract_epub_passage(epub_path)
        book_passage = epub_passages.get(epub_path, "")

        if epub_path:
            print(f"  epub: {os.path.basename(epub_path)}", flush=True)
        else:
            print(f"  epub: not found", flush=True)

        llm_failed = False
        if llm is not None:
            try:
                description = llm_describe(llm, narrator, summary,
                                           book_title=book_title, ref_text=ref_text,
                                           book_passage=book_passage)
                print(f"  Voice profile: {len(description)} chars", flush=True)
            except Exception as e:
                print(f"  LLM error ({type(e).__name__}) — leaving profile pending", flush=True)
                llm_failed = True
                errors += 1

        if not args.dry_run:
            voice_features = {
                'pitch_status': 'measured' if is_measured_pitch(features['mean_f0']) else 'unvoiced',
                'mean_f0':       round(features['mean_f0'], 1),
                'std_f0':        round(features['std_f0'], 1),
                'mean_rms':      round(features['mean_rms'], 4),
                'speaking_rate': round(features['speaking_rate'], 2),
                'mean_centroid': round(features['mean_centroid'], 0),
                'smoothness':    round(features['smoothness'], 3),
                'flatness':      round(features['flatness'], 4),
            }
            # Checkpoint manifest under lock_adapter_naming after each narrator
            try:
                committed = apply_profile_manifest_update(
                    manifest_abs,
                    entry,
                    voice_features,
                    None if llm_failed else description,
                )
            except (OSError, ValueError) as e:
                print(f"ERROR: unable to checkpoint profiler manifest: {get_safe_error(e)}", flush=True)
                return 1
            if not committed:
                print("  SKIP — adapter removed from manifest before commit", flush=True)
                continue

        if not llm_failed:
            processed_count += 1

    if not args.dry_run:
        try:
            live_manifest = _get_locked_voice_manifest(models_dir, manifest_abs)
        except (OSError, ValueError) as e:
            print(f"ERROR: unable to read profiler manifest for CSV export: {get_safe_error(e)}", flush=True)
            return 1
        csv_rows = [row for entry in live_manifest if (row := profile_csv_row(entry)) is not None]
        try:
            atomic_csv_write(csv_rows, args.output_csv)
        except (OSError, ValueError) as e:
            print(f"ERROR: unable to write profile CSV: {get_safe_error(e)}", flush=True)
            return 1
        print(f"\nCSV: {get_safe_file_name(args.output_csv)}")

    print(f"Done: {processed_count} profiles processed, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    install_path_free_excepthook()
    sys.exit(main())
