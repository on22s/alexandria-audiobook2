from json_depth import CONFIG_MAX_JSON_DEPTH, SCRIPT_MAX_JSON_DEPTH, load_bounded, loads_bounded
import json
import asyncio
import contextvars
from contextlib import contextmanager, ExitStack, nullcontext
import functools
import logging
import math
import os
from pathlib import PureWindowsPath
import queue
import re
import signal
import shutil
import subprocess
import sys
import tempfile

from subprocess_ownership import (SUBPROCESS_TERMINATE_GRACE_SECONDS,
                                 start_owned_subprocess, stop_owned_subprocess, send_subprocess_signal, get_subprocess_lease_options,
                                 log_subprocess_stop_fallback,
                                 terminate_windows_process_tree as terminate_owned_windows_process_tree)
from voicelab_settings import get_voicelab_python
import threading
import time
import uuid
from review_report import save_review_report
from typing import Any, List, Optional, Tuple, TypedDict

import aiofiles
from fastapi import HTTPException, UploadFile

from speaker_identity import get_normalized_speaker_label
from audio_generation_owner import (AUDIO_GENERATION_CANCELLED, AudioGenerationCancelled, AudioGenerationOwner,
                                    ensure_audio_generation_owner, get_audio_generation_owner)
from project import ProjectManager
from config_settings import load_app_config
from diagnostics import (REDACTED, get_redacted_credentials, get_redacted_credentials_data,
                         is_pending_credential_label, redact_text)
from json_metadata import safe_load_json
from utils import get_app_config_path, get_app_storage_path, get_runtime_data_dir, is_path_inside, secure_filename
from lmstudio_settings import (get_active_llm_config, get_current_status, get_effective_max_tokens,
                               is_local_llm_endpoint)
from hf_utils import fetch_builtin_manifest, get_local_builtin_manifest, is_adapter_downloaded
from run_history import finish_run, prune_runs, record_artifact, start_run
from experiments.gpu_guard import acquire_gpu_lock, release_gpu_lock
from task_ownership import (acquire_task_lease, ensure_startup_recovery, get_task_resource_path,
                            ensure_task_resources_available, TaskAdmissionBusy, TaskOwnershipBusy,
                            TaskResourceBusy)
from file_access import get_file_refusal, get_task_failure_text as get_unmasked_failure_text
from review_startup import (get_exception_evidence, get_safe_command_line, get_safe_file_name,
                            get_safe_error as get_unmasked_safe_error, record_failure)
from windows_subprocess_owner import WindowsOwnerCleanupError


from perugius_http_errors import (
    AppError,
    BoundedJSONRoute,
    ScriptJSONRoute,
    get_app_error_with_status,
    handle_app_error,
    mark_expected_probe_response,
)
from perugius_manifest import (
    ManifestStorageError,
    _has_invalid_manifest_json,
    _open_regular_manifest_bytes,
    _reject_json_constant,
    _require_safe_filename,
    _safe_subpath,
    _save_manifest,
)
from perugius_cast_library import (
    CAST_MAJOR_LINE_THRESHOLD,
    SHARED_DEFAULT_NAMES,
    _get_first_difference,
    _make_library_entry,
    _norm_name,
    add_known_label,
    get_cast_importance_order,
    get_cast_member_identity,
    get_cast_member_key,
    get_cast_storage_pool,
    get_library_member_name,
    get_library_pool,
    get_member_labels,
    get_member_spelling_list,
    get_portable_voice_config,
    get_stored_member_key,
    get_trait_assignment_metadata,
    is_damaged_cast,
    require_readable_cast,
)
from perugius_review_parsing import (
    ETA_TASKS,
    NICKNAME_EVIDENCE_MARKER,
    SPEAKER_MERGE_MARKER,
    _ALIAS_HEADER_RE,
    _ALIAS_LINE_RE,
    _DIFF_PREVIEW_RE,
    _ETA_LINE_RE,
    _FAILED_SECTIONS_RE,
    _MAX_REVIEW_FAILURE_MESSAGE_CHARS,
    _NICKNAME_EVIDENCE_RE,
    _REVIEW_DISPOSITION_RE,
    _REVIEW_ENTRIES_RE,
    _REVIEW_FAILURE_RE,
    _REVIEW_SUMMARY_PATTERNS,
    _RUN_ONLY_MARKERS,
    _combine_pass_stats,
    _combine_pass_totals,
    _compute_eta,
    _has_partial_review_labels,
    _new_review_totals,
    _review_is_incomplete,
    get_review_accounting_warning,
)
from perugius_review_formatting import (
    _REPORT_SUMMARY_SYSTEM_PROMPT,
    _format_book_summary,
    _format_pass_summary,
    _get_deterministic_review_summary,
    _is_evidence_bound_summary,
    _markdown_aliases_lines,
    _markdown_book_pass_lines,
    _markdown_change_density_lines,
    _markdown_diff_highlights_lines,
    _markdown_failed_sections_lines,
    _markdown_heads_up_lines,
    _markdown_stats_table,
)

__all__ = (
    "AppError",
    "BoundedJSONRoute",
    "CAST_MAJOR_LINE_THRESHOLD",
    "ETA_TASKS",
    "ManifestStorageError",
    "NICKNAME_EVIDENCE_MARKER",
    "SHARED_DEFAULT_NAMES",
    "SPEAKER_MERGE_MARKER",
    "ScriptJSONRoute",
    "_ETA_LINE_RE",
    "_combine_pass_stats",
    "_combine_pass_totals",
    "_compute_eta",
    "_format_book_summary",
    "_format_pass_summary",
    "_get_first_difference",
    "_make_library_entry",
    "_markdown_aliases_lines",
    "_markdown_book_pass_lines",
    "_new_review_totals",
    "_norm_name",
    "_require_safe_filename",
    "_safe_subpath",
    "_save_manifest",
    "add_known_label",
    "get_app_error_with_status",
    "get_cast_importance_order",
    "get_cast_member_identity",
    "get_cast_member_key",
    "get_cast_storage_pool",
    "get_library_member_name",
    "get_library_pool",
    "get_member_labels",
    "get_member_spelling_list",
    "get_portable_voice_config",
    "get_review_accounting_warning",
    "get_stored_member_key",
    "get_trait_assignment_metadata",
    "handle_app_error",
    "is_damaged_cast",
    "mark_expected_probe_response",
    "require_readable_cast",
)


logger = logging.getLogger("AlexandriaUI")


def get_safe_error(error):
    """`review_startup.get_safe_error` without credentials, for the errors that this module logs (#4697)."""
    return get_unmasked_safe_error(error, scrub_text=get_redacted_credentials)


def get_task_failure_text(error):
    """`file_access.get_task_failure_text` without credentials, for the run history."""
    return get_unmasked_failure_text(error, scrub_text=get_redacted_credentials)


def _get_credential_free_log_line(line):
    """-> a line that a worker printed, with its credentials masked for the task log (#4718, #4709).

    `_extract_review_failure` reads the reason of a failed review back from the
    log. Masking that line as plain text can also remove the quote and the brace
    that end its JSON. So scrub any prefix before the marker and recursively mask
    sensitive keys, secret-shaped keys, and values inside the decoded payload.
    """
    match = _REVIEW_FAILURE_RE.search(line)
    if match:
        has_duplicate_keys = False

        def _collect_pairs(pairs):
            nonlocal has_duplicate_keys
            obj = {}
            for key, value in pairs:
                if key in obj:
                    has_duplicate_keys = True
                obj[key] = value
            return obj

        try:
            payload = loads_bounded(
                match.group(1),
                max_depth=SCRIPT_MAX_JSON_DEPTH,
                object_pairs_hook=_collect_pairs,
            )
        except ValueError:
            return get_redacted_credentials(line)
        prefix = line[:match.start()]
        prefix_head = prefix.rstrip()
        scrubbed_prefix = get_redacted_credentials(prefix_head) + prefix[len(prefix_head):]
        masked = get_redacted_credentials_data(payload)
        if not has_duplicate_keys and masked == payload:
            return line if scrubbed_prefix == prefix else scrubbed_prefix + line[match.start():]
        return scrubbed_prefix + line[match.start():match.start(1)] + json.dumps(masked)
    return get_redacted_credentials(line)


def _warn_corrupted_json(kind: str, path: str, action: str, e: Exception) -> None:
    """Log a consistent warning for a corrupted/unreadable JSON file that's
    falling back to some default. Shared by every site that catches a JSON
    parse failure on a config/state/manifest file - keeps the message format
    in one place instead of over a dozen independently-written copies."""
    reason = get_safe_error(e) if isinstance(e, (OSError, json.JSONDecodeError)) else type(e).__name__
    logger.warning(f"Corrupted {kind} at {get_safe_file_name(path)}, {action}: {reason}")


def _load_manifest(path, *, for_update=False, record_diagnostics=True):
    """Allow read-only fallback, but never replace an unreadable roster."""
    if for_update:
        try:
            raw = _open_regular_manifest_bytes(path)
            entries = loads_bounded(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except FileNotFoundError:
            entries = []
        except (OSError, ValueError, RecursionError) as error:
            if get_file_refusal(error, path) is not None:
                raise  # in use, read-only or too deep, not damaged: the app names the reason (#3838)
            _warn_corrupted_json("voice manifest", path, "refusing update", error)
            raise ManifestStorageError(
                "Voice manifest is unreadable or corrupt; repair it before making changes."
            ) from error
        if (
            not isinstance(entries, list)
            or any(not isinstance(entry, dict) for entry in entries)
            or _has_invalid_manifest_json(entries)
        ):
            logger.warning("Refusing update on malformed voice manifest %s", get_safe_file_name(path))
            raise ManifestStorageError(
                "Voice manifest is unreadable or corrupt; repair it before making changes."
            )
    else:
        # The LoRA library loads its list here, adds a row and saves it. An empty
        # answer for a list that json accepts would erase every other voice.
        entries = safe_load_json(path, default=[], max_depth=CONFIG_MAX_JSON_DEPTH,
                                 record_diagnostics=record_diagnostics, raise_on_recursion=True)
    valid = [entry for entry in entries if isinstance(entry, dict)]
    if len(valid) != len(entries):
        logger.warning("Ignoring malformed entries in manifest %s", get_safe_file_name(path))
    return valid


def _get_listable_voice_rows(path):
    """-> the rows of a voice manifest that a list route can send. Never save this answer."""
    try:
        entries = safe_load_json(path, default=[], content=_open_regular_manifest_bytes(path),
                                 max_depth=CONFIG_MAX_JSON_DEPTH, raise_on_recursion=True)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, RecursionError) as error:
        _warn_corrupted_json("voice manifest", path, "using empty list", error)
        return []
    rows = [entry for entry in entries if isinstance(entry, dict) and not _has_invalid_manifest_json(entry)]
    if len(rows) != len(entries):
        logger.warning("Ignoring malformed entries in manifest %s", get_safe_file_name(path))
    return rows


def _load_builtin_lora_manifest(*, refresh=True):
    """Load built-in LoRA manifest from HF (with local fallback). Returns ALL entries with download status."""
    entries = (fetch_builtin_manifest(BUILTIN_LORA_DIR) if refresh else
               get_local_builtin_manifest(BUILTIN_LORA_DIR, record_diagnostics=False))
    result = []
    for entry in entries:
        entry = dict(entry)  # avoid mutating cached list
        local_id = entry["id"] if entry["id"].startswith("builtin_") else f"builtin_{entry['id']}"
        downloaded = is_adapter_downloaded(local_id, BUILTIN_LORA_DIR, record_diagnostics=refresh)
        entry["id"] = local_id
        entry["builtin"] = True
        entry["downloaded"] = downloaded
        entry["adapter_path"] = f"builtin_lora/{local_id}" if downloaded else None
        result.append(entry)
    return result


def check_disk_space(path, required_gb):
    """Check if disk has enough space. Returns (has_space, free_gb)."""
    try:
        stat = shutil.disk_usage(path)
        free_gb = stat.free / (1024 ** 3)
        return free_gb >= required_gb, free_gb
    except (OSError, ValueError) as e:
        logger.warning(f"Could not check disk space for {get_safe_file_name(path)}: {get_safe_error(e)}")
        return False, 0.0


async def _save_upload_limited(file: UploadFile, path: str, max_bytes: int) -> None:
    """Stream an upload to disk and remove it if it exceeds max_bytes."""
    from source_upload_stage import OwnedSourceUploadStage
    if isinstance(path, OwnedSourceUploadStage):
        written = 0
        try:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail="Uploaded file is too large.")
                await asyncio.to_thread(path.write, chunk)
        except Exception:
            try:
                await asyncio.to_thread(path.close)
            except Exception as error:
                logger.warning('Upload stage cleanup also failed: %s', type(error).__name__)
            raise
        return
    written = 0
    try:
        async with aiofiles.open(path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail="Uploaded file is too large.")
                await out_file.write(chunk)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = get_runtime_data_dir(ROOT_DIR)
os.makedirs(DATA_DIR, exist_ok=True)
CONFIG_PATH = get_app_config_path(DATA_DIR, ROOT_DIR, BASE_DIR)
VOICE_CONFIG_PATH = os.path.join(DATA_DIR, "voice_config.json")
SCRIPT_PATH = os.path.join(DATA_DIR, "annotated_script.json")
AUDIOBOOK_PATH = os.path.join(DATA_DIR, "cloned_audiobook.mp3")
M4B_PATH = os.path.join(DATA_DIR, "audiobook.m4b")
UPLOADS_DIR = get_app_storage_path(DATA_DIR, ROOT_DIR, BASE_DIR, "uploads")
SCRIPTS_DIR = os.path.join(DATA_DIR, "scripts")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
VOICE_LIBRARY_PATH = os.path.join(DATA_DIR, "voice_library.json")
CHARACTER_ALIASES_PATH = os.path.join(DATA_DIR, "character_aliases.json")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")
API_LOG_DIR = os.path.join(DATA_DIR, "logs", "api")
RUN_HISTORY_DIR = os.path.join(DATA_DIR, "run_history")
# Human evaluation-review history + pending blind sessions (Phase 6). Defined
# here so both routers/lora.py and app.py's startup prune use one path.
EVALUATION_REVIEWS_DIR = os.path.join(DATA_DIR, "evaluation_reviews")
os.makedirs(API_LOG_DIR, exist_ok=True)


def get_active_book_id(*, state=None) -> Optional[str]:
    """Return the stable active-book id stored in state.json, if available."""
    if state is None:
        state = safe_load_json(os.path.join(DATA_DIR, "state.json"), default={}, raise_on_recursion=True)
    book_id = secure_filename(state.get("active_book_id") or "")
    if book_id:
        return book_id
    input_path = state.get("input_file_path") or ""
    stem = os.path.splitext(os.path.basename(input_path))[0]
    return secure_filename(stem) or None


def _saved_book_meta_path(name: str) -> str:
    return os.path.join(SCRIPTS_DIR, f"{name}.meta.json")


def _get_saved_book_id(name: str) -> str:
    meta = safe_load_json(_saved_book_meta_path(name), default={}, raise_on_recursion=True)
    return secure_filename(meta.get("book_id") or name)


def get_cast_adapter_usage(lib: dict, cast_name: Optional[str], adapter_id_map=None, pools=None) -> dict:
    """Derive LoRA usage from distinct stored cast-member identities.

    `pools` is the readable part of the shared pool and of the cast, for a caller that has it:
    get_library_pool checks every member, which is slow for each character of a large cast."""
    usage = {}
    if not cast_name or cast_name not in lib.get("casts", {}):
        return usage
    shared, own = pools or (get_library_pool(lib)[0], get_library_pool(lib, cast_name)[0])
    members = [*shared.items(), *own.items()]
    from voice_manifest import get_resolved_adapter_id_mapping
    adapter_ids = [(member.get("config") or {}).get("adapter_id")
                   for _, member in members]
    identities = adapter_id_map
    if identities is None:
        identities = {os.path.normcase(name): current for name, current in
                      get_resolved_adapter_id_mapping(
                          LORA_MODELS_DIR, [adapter_id for adapter_id in adapter_ids if adapter_id]).items()}
    for key, member in members:
        cfg = member.get("config") or {}
        adapter_id = cfg.get("adapter_id")
        if not adapter_id:
            continue
        adapter_id = identities.get(os.path.normcase(adapter_id), adapter_id)
        item = usage.setdefault(adapter_id, {"character_count": 0, "total_lines": 0, "characters": []})
        item["character_count"] += 1
        assignments = member.get("assignments") or {}
        total_lines = sum(get_stored_line_count(a) for a in assignments.values())
        if not assignments:
            total_lines = get_stored_line_count(member)
        item["total_lines"] += total_lines
        item["characters"].append(member.get("name", key))
    return usage


def get_stored_line_count(entry) -> int:
    """Read a nonnegative count, reporting damaged persisted values."""
    try:
        return max(0, int(entry.get("line_count", 0) or 0))
    except (AttributeError, TypeError, ValueError, OverflowError):
        logger.warning("Invalid stored line count; ignoring it")
        return 0


def _load_voice_library(*, for_update=False) -> dict:
    # favorites: adapter ids the user starred (#522 19.4); user data, so it
    # lives here rather than in the shipped built-in manifest.
    lib = {"shared": {}, "casts": {}, "favorites": []}
    try:
        with open(VOICE_LIBRARY_PATH, "r", encoding="utf-8") as f:
            data = load_bounded(f)
        if not isinstance(data, dict):
            raise ValueError("Voice library must be a JSON object")
        for section in ("shared", "casts", "favorites"):
            value = data.get(section, lib[section])
            if isinstance(value, type(lib[section])):
                lib[section] = value
            elif for_update:
                raise ValueError(f"Invalid voice library section {section}")
            else:
                logger.warning("Invalid voice library section %s; using default", section)
        lib["favorites"] = [str(a) for a in lib["favorites"] if a]
    except FileNotFoundError:
        pass  # First use may create the library; failed reads must not reset it.
    except (ValueError, OSError) as e:
        if for_update:
            _warn_corrupted_json("voice library", VOICE_LIBRARY_PATH, "leaving unchanged", e)
            raise HTTPException(status_code=409, detail=(
                "Voice library could not be read safely and was left unchanged. "
                "Repair or restore voice_library.json before trying again.")) from e
        _warn_corrupted_json("voice library", VOICE_LIBRARY_PATH, "using empty read-only view", e)
    return lib


def _script_line_counts(path: str = SCRIPT_PATH) -> dict:
    """Per-speaker line counts from the given annotated script (defaults to the current one)."""
    return get_script_line_counts(safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, raise_on_recursion=True))


def get_script_line_counts(script):
    """Count spoken rows consistently for whole books and scoped evidence."""
    counts = {}
    if isinstance(script, list):
        for entry in script:
            if (not isinstance(entry, dict)
                    or not isinstance(entry.get("speaker") or entry.get("type") or "", str)
                    or not isinstance(entry.get("text") or "", str)):
                logger.warning("Ignoring malformed script entry when counting lines")
                continue
            speaker = (entry.get("speaker") or entry.get("type") or "").strip()
            if get_normalized_speaker_label(speaker) and (entry.get("text") or "").strip():
                counts[speaker] = counts.get(speaker, 0) + 1
    return counts


def _task_log_path(task_name: str) -> str:
    """Full on-disk log for a task. The in-memory state['logs'] is a capped live tail;
    this file keeps the complete history so nothing is lost on long/batch runs."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", task_name)
    return os.path.join(API_LOG_DIR, f"{safe}-latest.log")


# How many task logs this process has started, by task. A batch appends its
# run_end only to a log it started itself, never to the previous run's (#2743).
_started_task_logs = {}


def _init_task_log(task_name: str, extra_header: str = "") -> str:
    """Start a fresh on-disk log for a task run with a header banner, swallowing
    any OSError (e.g. read-only filesystem). Returns the log path regardless."""
    log_path = _task_log_path(task_name)
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"# {task_name} log — {time.strftime('%Y-%m-%d %H:%M:%S')}\n{extra_header}")
        _started_task_logs[task_name] = _started_task_logs.get(task_name, 0) + 1
    except OSError as error:
        record_failure('task_log_create_failed', error, task=task_name, resource=log_path)
    return log_path


DESIGNED_VOICES_DIR = os.path.join(DATA_DIR, "designed_voices")
CLONE_VOICES_DIR = os.path.join(DATA_DIR, "clone_voices")
LORA_MODELS_DIR = os.path.join(DATA_DIR, "lora_models")
LORA_MODELS_MANIFEST = os.path.join(LORA_MODELS_DIR, "manifest.json")
LORA_DATASETS_DIR = os.path.join(DATA_DIR, "lora_datasets")
BUILTIN_LORA_DIR = os.path.join(ROOT_DIR, "builtin_lora")
DATASET_BUILDER_DIR = os.path.join(DATA_DIR, "dataset_builder")
PREPARER_SCRIPT_PATH = os.path.join(ROOT_DIR, "alexandria_preparer_rocm_compatible.py")
PREPARER_OUTPUT_DIR = os.path.join(DATA_DIR, "preparer_output")
VOICELAB_CONFIG_PATH = os.path.join(DATA_DIR, "voicelab_config.json")


class _VoiceLabDefaults(TypedDict):
    rocm_python: str
    profiler_model: str
    epub_dirs: list[str]
    zips_dir: str


VOICELAB_DEFAULTS: _VoiceLabDefaults = {
    # Interpreter that runs the Voice Lab ML stages. Since 2026-09-11 app/env
    # carries the whole stack (speechbrain, umap, matplotlib, seaborn, peft,
    # librosa) except llama_cpp, which the profile stage needs and which must
    # be the HIP build (see CLAUDE.md, "Voice Lab pipeline"). The default is
    # therefore the interpreter that is running - it exists by definition -
    # and the preflight probe reports per-stage what it lacks. A separate env
    # can still be configured here or via ALEXANDRIA_ROCM_PYTHON.
    "rocm_python": get_voicelab_python({}),
    # GGUF model voice_profiler.py uses for the prose descriptions ("" = its default)
    "profiler_model": os.environ.get("ALEXANDRIA_PROFILER_MODEL", ""),
    # Optional book folders used to enrich voice profiles with a prose sample.
    "epub_dirs": [p for p in os.environ.get("ALEXANDRIA_EPUB_DIRS", "").split(os.pathsep) if p],
    # Default zips2 root (folder of narrator subfolders) the dedup stage reads
    "zips_dir": os.environ.get("ALEXANDRIA_ZIPS_DIR", os.path.join(DATA_DIR, "zips2")),
}

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(SCRIPTS_DIR, exist_ok=True)
os.makedirs(DESIGNED_VOICES_DIR, exist_ok=True)
os.makedirs(CLONE_VOICES_DIR, exist_ok=True)
os.makedirs(LORA_MODELS_DIR, exist_ok=True)
os.makedirs(LORA_DATASETS_DIR, exist_ok=True)
os.makedirs(DATASET_BUILDER_DIR, exist_ok=True)
os.makedirs(PREPARER_OUTPUT_DIR, exist_ok=True)

# Static and generated asset directories
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)

VOICELINES_DIR = os.path.join(DATA_DIR, "voicelines")
os.makedirs(VOICELINES_DIR, exist_ok=True)

os.makedirs(BUILTIN_LORA_DIR, exist_ok=True)

project_manager = ProjectManager(DATA_DIR)


# Directories this app writes user/attacker-suppliable content into (uploads,
# extracted dataset ZIPs, generated samples/previews, preparer output).
# voicelab's rocm_python/profiler_model must never resolve
# inside one of these - otherwise anyone who can upload a file (via
# /api/upload, /api/lora/upload_dataset, etc.) or run the preparer (which
# writes to PREPARER_OUTPUT_DIR with an attacker-chosen filename) could point
# voicelab at content they just planted and have it executed as the
# "trusted" interpreter or pipeline script.
_VOICELAB_FORBIDDEN_DIRS = [
    UPLOADS_DIR, LORA_DATASETS_DIR, LORA_MODELS_DIR, BUILTIN_LORA_DIR,
    DATASET_BUILDER_DIR, DESIGNED_VOICES_DIR, CLONE_VOICES_DIR, VOICELINES_DIR,
    PREPARER_OUTPUT_DIR,
]


def _get_safe_voicelab_path_label(path: str, fallback: str) -> str:
    """Return a path's safe display basename without parent directories or drive roots."""
    raw = str(path or "").strip()
    if not raw:
        return fallback
    name = PureWindowsPath(raw).name
    name = PureWindowsPath(name).name.strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or re.match(r"^[A-Za-z]:", name):
        return fallback
    safe = get_safe_file_name(name)
    return fallback if safe == "<redacted>" else safe


def _validate_voicelab_path(path: str, what: str) -> None:
    """Raise HTTPException 400 if `path` resolves inside a directory this app
    writes uploaded/generated content into - see _VOICELAB_FORBIDDEN_DIRS."""
    # This is a deny list: "not inside" admits the path. A NUL byte cannot be
    # resolved, so refuse it here instead of relying on is_path_inside.
    if "\0" in os.fspath(path):
        raise HTTPException(status_code=400, detail=f"{what} must not contain a NUL character.")
    for forbidden in _VOICELAB_FORBIDDEN_DIRS:
        if is_path_inside(path, forbidden):
            directory_label = _get_safe_voicelab_path_label(forbidden, "a restricted app directory")
            raise HTTPException(
                status_code=400,
                detail=f"{what} cannot be inside {directory_label} - that directory holds "
                       f"uploaded/generated content, not trusted pipeline code.")


def _get_unusable_voicelab_keys(data: dict) -> List[str]:
    """Known settings whose saved value has another type, or has half of a character that needs two (a lone
    surrogate) and cannot be sent to the page. A null holds nothing, so it is a missing setting."""
    unusable = []
    for key, default in VOICELAB_DEFAULTS.items():
        value = data.get(key)
        paths = value if isinstance(value, list) else [value]
        if value is not None and (
                isinstance(value, list) != isinstance(default, list)
                or not all(isinstance(path, str) for path in paths)
                or _has_invalid_manifest_json(paths)):
            unusable.append(key)
    return unusable


def _load_voicelab_config(*, for_update=False) -> dict:
    """Allow read-only defaults, but only start a new file on first use."""
    cfg = {**VOICELAB_DEFAULTS, "epub_dirs": list(VOICELAB_DEFAULTS["epub_dirs"])}
    try:
        with open(VOICELAB_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = load_bounded(f, max_depth=CONFIG_MAX_JSON_DEPTH)
        if not isinstance(data, dict):
            raise ValueError("Voice Lab settings must be a JSON object")
        if for_update and _has_invalid_manifest_json(data, max_depth=CONFIG_MAX_JSON_DEPTH):
            raise ValueError("Invalid JSON value in Voice Lab settings")
    except (OSError, ValueError, RecursionError) as error:
        # Opening a dangling symlink also raises FileNotFoundError.
        if isinstance(error, FileNotFoundError) and not os.path.lexists(VOICELAB_CONFIG_PATH):
            return cfg
        if for_update:
            refusal = get_file_refusal(error, VOICELAB_CONFIG_PATH) if isinstance(error, OSError) else None
            if refusal is not None:  # in use, read-only or too deep, not damaged: name the reason
                failure = AppError(409, refusal.message, key=refusal.key, values=refusal.values)
                raise failure from error
            _warn_corrupted_json("voicelab config", VOICELAB_CONFIG_PATH, "leaving unchanged", error)
            name = os.path.basename(VOICELAB_CONFIG_PATH)
            raise AppError(409, f"The settings file {name} could not be read. Check its permissions, then try again.",
                           key="error.settings.unreadable", values={"name": name}) from error
        _warn_corrupted_json("voicelab config", VOICELAB_CONFIG_PATH, "using defaults", error)
        return cfg

    unusable = _get_unusable_voicelab_keys(data)
    if unusable:
        name, settings = os.path.basename(VOICELAB_CONFIG_PATH), ", ".join(unusable)
        if for_update:  # a save writes every setting, so it would replace what the user has there
            raise AppError(409, f"The settings file {name} has a value for {settings} that cannot be used, so "
                                "nothing was saved. Correct or remove that value in the file, then save again.",
                           key="error.settings.unusable_value", values={"name": name, "settings": settings})
        logger.warning("Using defaults for unusable Voice Lab settings in %s: %s", name, settings)
    usable = {key: value for key, value in data.items() if key not in unusable and value is not None}
    cfg["rocm_python"] = get_voicelab_python(usable, cfg["rocm_python"])
    cfg.update({key: usable[key] for key in ("profiler_model", "epub_dirs", "zips_dir") if key in usable})
    return cfg


def _revalidate_voicelab_paths(*path_label_pairs: Tuple[Optional[str], str]) -> Optional[HTTPException]:
    """Run _validate_voicelab_path on each (path, label) pair, skipping falsy
    paths, and return the first HTTPException raised (or None if all pass).

    Every caller of this is a background_tasks.add_task closure re-checking
    a value that was already validated synchronously before the task was
    scheduled - the deferral until after the HTTP response is sent leaves a
    window where the on-disk target could be repointed in between. Shared
    here specifically because preparer_start, preparer_batch_start, and
    voicelab_start each used to hand-roll this same try/except, and one of
    those three copies (preparer_batch_start) silently covered less than
    its own comment claimed - one canonical implementation can't drift out
    of sync with itself the way three independent copies already did.
    Callers still apply their own state-dict's abort contract (which fields
    to set, return vs. break a loop) since those genuinely differ.
    """
    for path, label in path_label_pairs:
        if path:
            try:
                _validate_voicelab_path(path, label)
            except HTTPException as e:
                return e
    return None


# Global state for process tracking
# Workers add task-specific fields to these live records after admission.
process_state: dict[str, dict[str, Any]]
process_state = {
    "word_timing": {"running": False, "logs": [], "cancel": False},
    "speech_verification": {"running": False, "logs": [], "cancel": False},
    "script": {"running": False, "logs": [], "cancel": False, "pid": None, "process": None, "paused": False, "start_time": None},
    "voices": {"running": False, "logs": []},
    "persona": {"running": False, "logs": [], "cancel": False, "process": None},
    "audio": {"running": False, "logs": [], "cancel": False, "start_time": None},
    "audacity_export": {"running": False, "logs": []},
    "m4b_export": {"running": False, "logs": []},
    "chapter_export": {"running": False, "logs": [], "cancel": False},
    "drift_check": {"running": False, "logs": []},
    "outlier_check": {"running": False, "logs": [], "cancel": False, "status": "idle"},
    "speaker_review": {"running": False, "logs": [], "cancel": False, "status": "idle"},
    "report_explanation": {"running": False, "logs": [], "cancel": False, "status": "idle"},
    "review": {"running": False, "status": "idle", "logs": [], "cancel": False, "pid": None, "process": None, "paused": False, "start_time": None},
    "batch_review": {"running": False, "logs": [], "cancel": False, "tasks": [], "current_task_idx": -1, "process": None, "pid": None, "paused": False, "start_time": None, "bidirectional": False,
                     "totals_fwd": {"text_changed": 0, "speaker_changed": 0, "instruct_changed": 0, "entries_added": 0, "entries_removed": 0, "narrators_merged": 0, "speakers_merged": 0, "batches_failed": 0, "batches_skipped_vram": 0, "total_changes": 0, "annotations_changed": 0, "books_done": 0},
                     "totals_bwd": {"text_changed": 0, "speaker_changed": 0, "instruct_changed": 0, "entries_added": 0, "entries_removed": 0, "narrators_merged": 0, "speakers_merged": 0, "batches_failed": 0, "batches_skipped_vram": 0, "total_changes": 0, "annotations_changed": 0, "books_done": 0},
                     "aliases_fwd": [], "aliases_bwd": []},
    "nicknames": {"running": False, "logs": [], "cancel": False, "pid": None, "process": None, "paused": False, "start_time": None},
    "cast_list": {"running": False, "logs": [], "cancel": False, "pid": None, "process": None, "paused": False, "start_time": None},
    "lora_training": {"running": False, "logs": [], "cancel": False, "process": None, "pid": None, "start_time": None},
    "lora_test": {"running": False, "logs": []},
    "voice_design": {"running": False, "logs": []},
    "lmstudio_optimize": {"running": False, "logs": []},
    "llm_test": {"running": False, "logs": [], "start_time": None},
    "dataset_builder": {"running": False, "logs": [], "cancel": False},
    "preparer": {"running": False, "logs": [], "cancel": False, "process": None, "status": "idle", "output_file": None},
    "batch_preparer": {"running": False, "logs": [], "cancel": False, "tasks": [], "current_task_idx": -1},
    "batch_script":   {"running": False, "logs": [], "cancel": False, "tasks": [], "current_task_idx": -1, "process": None, "pid": None, "paused": False, "start_time": None},
    "voicelab":       {"running": False, "logs": [], "cancel": False, "tasks": [], "current_task_idx": -1, "process": None, "pid": None, "paused": False, "status": "idle", "start_time": None},
    "benchmark":      {"running": False, "logs": [], "cancel": False, "tasks": [], "current_task_idx": -1, "process": None, "pid": None, "paused": False, "status": "idle", "start_time": None},
    "readalong_sidecar": {"running": False, "logs": [], "cancel": False, "start_time": None, "result": None, "task_claim_id": None, "readalong_generation": 0, "readalong_book_token": None, "readalong_snapshot": None},
    "readaloud_epub": {"running": False, "logs": [], "cancel": False, "start_time": None, "result": None, "task_claim_id": None, "readalong_generation": 0, "readalong_book_token": None, "readalong_snapshot": None},
}

# Tasks that don't touch the GPU/LLM and are exempt from the global GPU lock.
# "voices" (suggest_voices) is intentionally NOT here: it runs local LLM
# inference, so it must respect the GPU lock to avoid OOM alongside TTS/review.
# "drift_check" scores audio with ECAPA under the sibling interpreter, which
# pins CPU on purpose (see voice_reference.py) - it never touches the GPU.
# "readaloud_epub" is NOT exempt: chunk timing claims cpu_only=True while
# Qwen GPU inference claims through the GPU lock; the device is pinned at
# admission so a worker can never auto-upgrade after admission (#1844).
NON_GPU_TASKS = {"audacity_export", "m4b_export", "drift_check", "outlier_check", "chapter_export",
                 "readalong_sidecar"}
GPU_TASKS = set(process_state.keys()) - NON_GPU_TASKS
# Tasks whose only accelerator use is the LLM endpoint. When the active LLM
# profile is not on this machine's GPU (hosted API, a CPU-served model, a
# box across the network), these contend with each other for the endpoint
# but not with the TTS/LoRA tasks for the card.
LLM_TASKS = {"speaker_review", "report_explanation", "script", "batch_script", "review", "batch_review", "persona",
             "voices", "nicknames", "cast_list"} & set(process_state.keys())


# These tasks never write a file of the active book. Any other task is refused
# while that book cannot be changed; see ensure_active_book_usable.
BOOK_INDEPENDENT_TASKS = {"lora_training", "lora_test", "voice_design", "lmstudio_optimize", "llm_test",
                          "dataset_builder", "preparer", "batch_preparer", "voicelab", "benchmark"}


def is_llm_on_this_gpu(config) -> bool:
    """The active LLM profile's `on_this_gpu`, or - when unset - whether its
    endpoint is local to this machine. Conservative on any failure: True."""
    try:
        from lmstudio_settings import get_active_llm_config, is_local_llm_endpoint
        llm = get_active_llm_config(config) or {}
        if llm.get("transport") == "manual":
            return False   # the user is the model; no GPU involved
        explicit = llm.get("on_this_gpu")
        if explicit is not None:
            return bool(explicit)
        # Physical placement follows the endpoint, not the billing mode:
        # is_active_llm_remote() would call llm_mode="remote" remote even when
        # base_url is loopback, bypassing the lock against audio (#2134).
        return is_local_llm_endpoint(llm.get("base_url", ""))
    except Exception as error:
        record_failure('gpu_policy_read_failed', error, task='gpu_lock', rate_limit_seconds=300)
        return True


def is_local_llm_marked_off_gpu(profile) -> bool:
    """Whether this profile's explicit No is what lets its LLM work overlap audio.

    True when an HTTP profile has `on_this_gpu` set false and a base URL that
    Auto would treat as on this GPU. Admission honours that No for a CPU-only
    server or a tunnel to another machine (#1193); Setup uses this answer to
    explain the overlap (#2119). Read-only; it changes no admission decision.
    """
    if not isinstance(profile, dict) or profile.get("transport") == "manual":
        return False
    explicit = profile.get("on_this_gpu")
    base_url = profile.get("base_url", "")
    if explicit is None or explicit or not isinstance(base_url, str):
        return False
    return is_local_llm_endpoint(base_url)


def llm_is_on_this_gpu() -> bool:
    """Read the active config through the shared local-GPU dispatch policy."""
    try:
        return is_llm_on_this_gpu(load_app_config(CONFIG_PATH))
    except Exception as error:
        record_failure('gpu_config_read_failed', error, task='gpu_lock', rate_limit_seconds=300)
        return True


def gpu_lock_conflicts(new_task_name: str, *, cpu_only=False, llm_on_gpu=None) -> set:
    """The tasks that must not be running for `new_task_name` to start.

    `llm_on_gpu` lets one admission pass its already-resolved policy here;
    None keeps the shared disk reader for every other caller.
    """
    if cpu_only or new_task_name in NON_GPU_TASKS:
        return set()
    others = {name for name in GPU_TASKS - {new_task_name}
              if not is_task_cpu_only(name)}
    on_gpu = llm_is_on_this_gpu() if llm_on_gpu is None else llm_on_gpu
    if on_gpu:
        return others
    if new_task_name in LLM_TASKS:
        return others & LLM_TASKS
    return others - LLM_TASKS


def _get_retained_windows_controls(state):
    if not state.get('_windows_cleanup_failed'):
        return []
    return [process._alexandria_windows_owner for process in state.get('processes', [])
            if getattr(process, '_alexandria_windows_owner', None) is not None
            and process._alexandria_windows_owner.job.handle is not None]


def _retain_windows_owner_failure(state, error):
    process = error.owner.process
    process._alexandria_windows_owner = error.owner
    if process not in state.setdefault('processes', []):
        state['processes'].append(process)
    state.update(process=process, pid=process.pid, running=False, status='failed',
                 _windows_cleanup_failed=True)
    state.setdefault('logs', []).append(f'Error: {error}')


def is_task_running(task_name, states=None):
    """Owned pending/started work stays admitted through callback cleanup."""
    owner = _task_claims.get(task_name)
    states = process_state if states is None else states
    return bool(states.get(task_name, {}).get("running")
                or _get_retained_windows_controls(states.get(task_name, {}))
                or (owner and owner["phase"] in ("pending", "started", "cleanup_failed")))


def is_task_cpu_only(task_name):
    """Only an owned CPU claim exempts a running task from GPU conflicts."""
    return bool(_task_claims.get(task_name, {}).get("cpu_only"))


def get_task_lifecycle(task_name, states=None):
    """Public execution status is terminal even while failed ownership blocks admission."""
    states = process_state if states is None else states
    state = states.get(task_name, {})
    if task_name == 'script' and is_script_worker_pending(state):
        return {'running': True, 'ownership_unconfirmed': False, 'status': 'starting',
                'worker_pending': True}
    retained = bool(state.get('_windows_cleanup_failed'))
    running = is_task_running(task_name, states=states) and not retained
    status = state.get('status')
    if state.get('stopped_by_cancel') and not running and status in (None, 'idle', 'running'):
        status = 'cancelled'
    return {'running': running, 'ownership_unconfirmed': retained,
            'status': 'failed' if retained else status or ('running' if running else 'idle')}


def check_global_gpu_lock(new_task_name: str, *, cpu_only=False, llm_on_gpu=None):
    """Prevent multiple GPU-intensive tasks from running concurrently and causing an OOM crash.

    Raises HTTPException on conflict (every caller relies on this propagating
    straight out of the route handler) - unlike check_disk_space/
    check_text_loss's return-a-value convention.
    """
    if is_task_running(new_task_name):
        raise AppError(400, f"{new_task_name.replace('_', ' ').capitalize()} is already running.", key='error.task.already_running', values={'task': new_task_name.replace('_', ' ').capitalize()})
    for task_name in gpu_lock_conflicts(new_task_name, cpu_only=cpu_only, llm_on_gpu=llm_on_gpu):
        if is_task_running(task_name):
            raise AppError(400, f"Cannot start {new_task_name.replace('_', ' ')}: {task_name.replace('_', ' ')} is currently running. Please wait for it to finish or cancel it to free up GPU VRAM.", key='error.task.gpu_busy', values={'task': new_task_name.replace('_', ' '), 'running': task_name.replace('_', ' ')})

_gpu_lock = threading.Lock()
_gpu_leases = {}
_task_claims = {}
_saved_book_publications = {}
_request_task_claims: contextvars.ContextVar[Optional["_RequestTaskClaims"]] = contextvars.ContextVar(
    "alexandria_request_task_claims", default=None)
_script_launch_guard = contextvars.ContextVar("alexandria_script_launch_guard", default=None)


@contextmanager
def guard_script_worker_launch(save_launch):
    """Wrap only the scoped script's launch, after subprocess setup has succeeded."""
    token = _script_launch_guard.set(save_launch)
    try:
        yield
    finally:
        _script_launch_guard.reset(token)

_SCRIPT_RESERVATION_FIELDS = ('start_time', 'cancel', 'cpu_only', '_script_published_cleanup_stop',
                              'worker_claim_id', 'stopped_by_cancel')


def is_script_worker_pending(state):
    owner = _task_claims.get('script')
    return (owner is not None and not state.get('_windows_cleanup_failed')
            and (owner.get('defer_process_state')
                 or ('prior_script_status' in owner and state.get('start_time') is None)))


def get_saved_book_destination_path(path):
    """Identify a saved name through directory aliases and platform casing."""
    return get_task_resource_path(path)


def raise_task_admission_busy(error):
    """The one refusal when another step kept the admission lock for the whole wait (#3912)."""
    raise AppError(409, 'Alexandria is still busy with another step, such as opening a book. Nothing was changed. Try again in a moment.', key='error.task.admission_busy') from error


@contextmanager
def ensure_saved_book_destination_available(path):
    """Reserve a snapshot destination without holding the task mutex on I/O."""
    destination = get_saved_book_destination_path(path)
    with _gpu_lock:
        owner = _task_claims.get("batch_review")
        state = process_state.get("batch_review", {})
        if owner or state.get("running"):
            destinations = owner.get("saved_destinations") if owner else None
            if owner is None and state.get("tasks"):
                destinations = tuple(get_saved_book_destination_path(os.path.join(
                    os.path.dirname(path), f"{secure_filename(task['name'])}.json"))
                    for task in state["tasks"] if task.get("name")) or None
            if destinations is None or destination in destinations:
                raise AppError(409, 'This saved book is owned by batch review. Wait for it to finish or cancel it.', key='error.book.owned_by_batch_review')
        _saved_book_publications[destination] = _saved_book_publications.get(destination, 0) + 1
    try:
        try:
            with ensure_task_resources_available(DATA_DIR, ('batch_review',), (destination,), mutation_timeout=10):
                yield
        except TaskAdmissionBusy as error:
            raise_task_admission_busy(error)
        except TaskResourceBusy as error:
            raise AppError(409, 'Another save of this book is still running. Wait for it to finish, then try again.', key='error.book.save_running') from error
        except TaskOwnershipBusy as error:
            raise AppError(409, 'This saved book is owned by batch review. Wait for it to finish or cancel it.', key='error.book.owned_by_batch_review') from error
    finally:
        with _gpu_lock:
            remaining = _saved_book_publications[destination] - 1
            if remaining:
                _saved_book_publications[destination] = remaining
            else:
                del _saved_book_publications[destination]


@contextmanager
def ensure_book_switch_allowed(*, operation="switch books", hold_task_mutex=True):
    """Exclude local and foreign task admission until a book switch commits."""
    try:
        with ExitStack() as task_mutex, ExitStack() as admission:
            task_mutex.enter_context(_gpu_lock)
            idle = admission.enter_context(ensure_startup_recovery(DATA_DIR, timeout=0))
            busy = [name for name in process_state if is_task_running(name)]
            if busy:
                raise AppError(409, f"Cannot {operation} while tasks are running: {', '.join(busy)}. Wait for them to finish or cancel them.", key='error.book.switch_tasks_running', values={'operation': operation, 'tasks': ', '.join(busy)})
            if not idle:
                raise AppError(409, f"Cannot {operation} while another process owns a task. Wait for it to finish or cancel it.", key='error.book.switch_other_process', values={'operation': operation})
            # Short existing book switches retain their waiting task behavior.
            # Long scope scans release only this mutex: the kernel admission
            # barrier still excludes every task claim through the entire yield.
            if not hold_task_mutex:
                task_mutex.close()
            yield
    except TimeoutError as exc:
        raise AppError(409, f"Could not complete or confirm {operation}; check the current state before retrying.", key='safety.book.switch_unconfirmed', values={'operation': operation}) from exc


def _reap_gpu_leases():
    while True:
        with _gpu_lock:
            failed = [(name, claim['id'], process_state[name])
                      for name, claim in _task_claims.items() if claim['phase'] == 'cleanup_failed']
        for name, claim_id, state in failed:
            try:
                for control in _get_retained_windows_controls(state):
                    control.retry_cleanup()
                release_gpu_task_claim(name, claim_id)
            except OSError as error:
                record_failure('windows_owner_recovery_failed', error, task=name, rate_limit_seconds=300)
        with _gpu_lock:
            for task_name, handle in list(_gpu_leases.items()):
                if not is_task_running(task_name):
                    release_gpu_lock(handle)
                    del _gpu_leases[task_name]
            if not _gpu_leases and not any(claim['phase'] == 'cleanup_failed'
                                          for claim in _task_claims.values()):
                return
        time.sleep(0.1)

_AUDIO_LIFECYCLE_FIELDS = ('status', 'error')


def _apply_stopped_task_flags(state):
    """A stopped job is neither paused nor being cancelled (#3943).

    The caller has set running=False already; see set_running_task_flag. A job
    that reports no end of its own keeps the fact that it was cancelled, which
    only the flag told before. Status readers hold this same dict. A stop after
    the script was published ends a finished job, not a cancelled one.
    """
    if (state.get('cancel') and not state.get('_script_published_cleanup_stop')
            and state.get('status') in (None, 'idle', 'running')):
        state['stopped_by_cancel'] = True
    for flag in ('paused', 'cancel'):
        if flag in state:
            state[flag] = False


def set_running_task_flag(state, flag):
    """Set `paused` or `cancel`; -> False when the job has stopped, whose flags stay clear.

    Set first and look second, while a job that ends does it the other way
    round: whichever comes last sees the other. So this needs no lock, and
    callers may hold _gpu_lock.
    """
    state[flag] = True
    if state.get('running'):
        return True
    state[flag] = False
    return False


def _publish_task_claim_state(task_name, cpu_only, owner=None):
    """Initialize the live task entry while holding the admission mutex."""
    state = process_state[task_name]
    state.pop('stopped_by_cancel', None)
    if task_name == 'nicknames':
        state.pop('discovered_aliases', None)
    if "cancel" in state:
        state["cancel"] = False
    if task_name == "script":
        state.pop('_script_published_cleanup_stop', None)
        state.pop('worker_claim_id', None)
        state['start_time'] = None
    if task_name == "audio":
        # Each newly admitted audio operation owns its public result: a
        # previous merge's terminal status (cancelled/done) must not outlive
        # a fresh render or batch that is now starting (R6). Keep the prior
        # lifecycle on the claim so a reservation that never starts work (a
        # refused admission or a synchronous sound render that never owns an
        # audio terminal writer) restores it instead of leaving a false
        # running status (F07).
        if owner is not None:
            owner['prior_audio_lifecycle'] = {
                key: state[key] for key in _AUDIO_LIFECYCLE_FIELDS if key in state}
        state.update(status="running", error=None)
    state.update(running=True, cpu_only=cpu_only)


def update_claimed_task_state(task_name, claim_id=None, *, logs_append=None, **fields):
    """Apply live state only while the caller's exact claim is still current.

    Stale workers (a replaced claim or one whose successor already published)
    must never overwrite a successor's terminal status, cancel flag or logs
    (R4/R6). The captured owner is used when no explicit claim id is supplied.
    Returns True when applied, False when a claim exists but is stale, and
    None when the caller has no bound authority at all (direct/legacy call).
    """
    owner = get_audio_generation_owner()
    if claim_id is None:
        claim_id = owner.claim_id if owner is not None else None
    if claim_id is None:
        # No bound authority at all (direct/legacy caller): the claim check
        # below is inapplicable, distinct from a stale/mismatched claim.
        return None
    with _gpu_lock:
        current = _task_claims.get(task_name)
        if (current is None or current.get('id') != claim_id
                or current.get('phase') != 'started'):
            return False
        state = process_state[task_name]
        state.update(fields)
        if logs_append is not None:
            state.setdefault('logs', []).append(logs_append)
        return True


def ensure_active_book_usable():
    """Refuse work on the active book while its journal refuses every change of it (#3884).

    A direct edit meets this refusal when it takes the book lock. A task also writes
    outside that lock, so its claim asks here before it starts.
    """
    from book_state_transaction import (ensure_book_state, get_book_journal_status, has_export_record,
                                        is_book_state_admitted)
    from voice_storage import raise_book_fault
    if is_book_state_admitted(DATA_DIR) or (
            get_book_journal_status(DATA_DIR) == "absent" and not has_export_record(DATA_DIR)):
        return
    try:
        with ensure_book_state(DATA_DIR, timeout=1):
            pass
    except TimeoutError:
        pass  # A change of the book is running now, so its journal is not left over.
    except (ValueError, OSError) as error:
        raise_book_fault(error)
        raise


def claim_gpu_task(task_name: str, *, llm_config=None, cpu_only=False, resources=None,
                   defer_process_state=False):
    """Atomically re-check and reserve the GPU lock for task_name.

    check_global_gpu_lock() alone has a TOCTOU race: two requests for
    different GPU tasks can both pass the check before either's
    process_state[...]["running"] flag is set, and both start. Call this
    immediately before scheduling the background task (after all validation
    that could fail has already happened) to atomically perform the final
    check and mark the task as running.
    """
    if task_name not in BOOK_INDEPENDENT_TASKS:
        ensure_active_book_usable()  # Takes the book lock, which comes before the GPU mutex.
    with _gpu_lock:
        for old_task, handle in list(_gpu_leases.items()):
            if not is_task_running(old_task):
                release_gpu_lock(handle)
                del _gpu_leases[old_task]
        # One policy for the whole admission: the conflict set, the lock
        # decision and the device choice must agree even if the passed config
        # disagrees with config.json or the file changes between reads (#2098).
        llm_on_gpu = None
        if not cpu_only:
            llm_on_gpu = (llm_is_on_this_gpu() if llm_config is None
                          else is_llm_on_this_gpu(llm_config))
        if cpu_only:
            check_global_gpu_lock(task_name, cpu_only=True)
        else:
            check_global_gpu_lock(task_name, llm_on_gpu=llm_on_gpu)
        if task_name == "audio":
            try:
                with ensure_startup_recovery(DATA_DIR, timeout=0) as idle:
                    if idle:
                        from synthesis_workspace import apply_abandoned_synthesis_workspace_cleanup
                        from book_state_transaction import ensure_book_state
                        with ensure_book_state(DATA_DIR, timeout=0):
                            apply_abandoned_synthesis_workspace_cleanup(DATA_DIR)
            except TimeoutError:
                pass  # Ordinary task-lease admission still determines conflicts.
        needs_local_gpu = (not cpu_only and task_name not in NON_GPU_TASKS
                           and (task_name not in LLM_TASKS or llm_on_gpu))
        task_lease = None
        handle = None
        try:
            conflicts = gpu_lock_conflicts(task_name, cpu_only=cpu_only, llm_on_gpu=llm_on_gpu)
            lease_options = {} if resources is None else {"resources": resources}
            if cpu_only:
                task_lease = acquire_task_lease(DATA_DIR, task_name, conflicts, cpu_only=True, **lease_options)
            else:
                task_lease = acquire_task_lease(DATA_DIR, task_name, conflicts, **lease_options)
            if needs_local_gpu:
                handle = acquire_gpu_lock()
                if task_name != "audio" and not project_manager.ensure_idle_local_models_released():
                    raise HTTPException(status_code=409, detail=(
                        "The local TTS engine is still in use. Wait for it to finish before starting GPU work."))
            if handle is not None:
                _gpu_leases[task_name] = handle
                if len(_gpu_leases) == 1:
                    threading.Thread(target=_reap_gpu_leases, daemon=True).start()
            claim_id = uuid.uuid4().hex
            owner = {"id": claim_id, "phase": "claimed", "lease": task_lease,
                     "cpu_only": cpu_only}
            if defer_process_state:
                # Ownership must block other tasks even before the request
                # publishes its book transaction and live task state.
                owner.update(phase="pending", defer_process_state=True)
            else:
                _publish_task_claim_state(task_name, cpu_only, owner)
            _task_claims[task_name] = owner
            return claim_id
        except BaseException as error:
            if not defer_process_state and task_name in process_state:
                process_state[task_name]["running"] = False
            _task_claims.pop(task_name, None)
            _gpu_leases.pop(task_name, None)
            if handle is not None:
                release_gpu_lock(handle)
            if task_lease is not None:
                task_lease.close()
            if isinstance(error, (OSError, RuntimeError)):
                status = 409 if resources is not None and isinstance(error, TaskOwnershipBusy) else 400
                raise HTTPException(status_code=status, detail=str(error)) from error
            raise


def release_gpu_task_claim(task_name: str, claim_id=None, pending_only=False):
    """Release a claim whose worker could not be started."""
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        if claim_id is not None and (owner is None or owner["id"] != claim_id):
            return False
        if pending_only and (owner is None or owner["phase"] != "pending"):
            return False
        if not (owner and owner.get('defer_process_state')):
            state = process_state[task_name]
            if _get_retained_windows_controls(state):
                if owner is not None:
                    start_reaper = owner['phase'] != 'cleanup_failed' and task_name not in _gpu_leases
                    owner['phase'] = 'cleanup_failed'
                    if start_reaper:
                        threading.Thread(target=_reap_gpu_leases, daemon=True).start()
                state.update(running=False, status='failed')
                _apply_stopped_task_flags(state)
                return False
            if state.pop('_windows_cleanup_failed', False):
                state.update(process=None, pid=None, processes=[])
            never_started = task_name == 'script' and owner is not None and is_script_worker_pending(state)
            if never_started:
                for field in _SCRIPT_RESERVATION_FIELDS:
                    state.pop(field, None)
                state.update(owner['prior_script_status'])
            state["running"] = False
            if task_name == 'audio' and owner is not None:
                # Capture the outcome before a rejected reservation restores the
                # previous task's status. Both batch routes release here, even
                # when the HTTP request ends before the worker starts.
                token = owner.get('batch_token')
                if token is not None:
                    results = state.setdefault('_batch_results', {})
                    results.pop(token, None)
                    result = state.get('status')
                    if owner['phase'] == 'pending':
                        result = 'cancelled' if owner.get('batch_start_blocked') else 'rejected'
                    elif result not in ('done', 'cancelled', 'failed'):
                        result = 'failed'
                    results[token] = result
                    if len(results) > 256:
                        results.pop(next(iter(results)))
                # A reservation that never published a terminal audio status
                # (refused admission, synchronous sound render, crashed worker)
                # must not leave status=running with no owner. Restore the
                # lifecycle this reservation displaced; a worker that did
                # publish a terminal status keeps it (F07).
                prior = owner.get('prior_audio_lifecycle')
                if prior is not None and state.get('status') == 'running':
                    for key in _AUDIO_LIFECYCLE_FIELDS:
                        if key in prior:
                            state[key] = prior[key]
                        else:
                            state.pop(key, None)
            if not never_started:  # else its flags are those of the job before it again
                _apply_stopped_task_flags(state)
        _task_claims.pop(task_name, None)
        handle = _gpu_leases.pop(task_name, None)
        try:
            if handle is not None:
                release_gpu_lock(handle)
        finally:
            if owner is not None and owner.get("lease") is not None:
                owner["lease"].close()
        return True


class _RequestTaskClaims(list):
    """Shared request admission remains closed after ASGI cancellation."""
    closed = False


def reserve_background_task(task_name, *, cpu_only=False, saved_destinations=None,
                            resources=None, verify=None, defer_process_state=False):
    """Reserve unstarted work and bind its token to the current request."""
    destinations = (tuple(get_saved_book_destination_path(path) for path in saved_destinations)
                    if saved_destinations is not None else None)
    if destinations is not None:
        resources = tuple(resources or ()) + destinations
    resource_options = {} if resources is None else {"resources": resources}
    if defer_process_state:
        resource_options["defer_process_state"] = True
    claim_id = (claim_gpu_task(task_name, cpu_only=True, **resource_options) if cpu_only
                else claim_gpu_task(task_name, **resource_options))
    try:
        with _gpu_lock:
            owner = _task_claims.get(task_name)
            if owner is None or owner["id"] != claim_id:
                raise HTTPException(status_code=409, detail="Task reservation is no longer active")
            claims = _request_task_claims.get()
            if claims is not None and getattr(claims, "closed", False):
                raise HTTPException(status_code=409, detail="The initiating request is no longer active")
            if destinations is not None and any(path in _saved_book_publications for path in destinations):
                raise HTTPException(status_code=409, detail=(
                    "A selected saved book is being saved. Wait for it to finish before starting batch review."))
            if verify is not None:
                # Last check before the claim is committed: callers hold book
                # admission across reservation (book lock before GPU lock).
                verify()
            owner["phase"] = "pending"
            if destinations is not None:
                owner["saved_destinations"] = destinations
            if claims is not None:
                claims.append((task_name, claim_id))
    except BaseException:
        release_gpu_task_claim(task_name, claim_id)
        raise
    return claim_id


def activate_background_task_claim(task_name, claim_id):
    """Publish live state after the request commits and registers its worker."""
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        if owner is None or owner["id"] != claim_id:
            raise HTTPException(status_code=409, detail="Task reservation is no longer active")
        if owner.get("defer_process_state"):
            if owner["phase"] == "pending" and getattr(_request_task_claims.get(), "closed", False):
                raise HTTPException(status_code=409, detail="The initiating request is no longer active")
            if task_name == 'script':
                state = process_state[task_name]
                owner['prior_script_status'] = {field: state[field] for field in _SCRIPT_RESERVATION_FIELDS
                                                if field in state}
            _publish_task_claim_state(task_name, owner["cpu_only"], owner)
            del owner["defer_process_state"]


def register_claimed_background_task(background_tasks, task_name, claim_id, callback, *args, **kwargs):
    """Adopt the same pending reservation; registration never double-claims."""
    try:
        with _gpu_lock:
            owner = _task_claims.get(task_name)
            if owner is None or owner["id"] != claim_id or owner["phase"] != "pending":
                raise HTTPException(status_code=409, detail="Task reservation is no longer active")
        background_tasks.add_task(_run_owned_background_task, task_name, claim_id,
                                  functools.partial(callback, *args, **kwargs))
    except BaseException:
        release_gpu_task_claim(task_name, claim_id, pending_only=True)
        raise
    return claim_id


def schedule_claimed_background_task(background_tasks, task_name, callback, *args,
                                     cpu_only=False, saved_destinations=None,
                                     verify=None, **kwargs):
    """Reserve and register one owned worker; failed registration rolls back."""
    if saved_destinations is not None:
        claim_id = reserve_background_task(task_name, cpu_only=cpu_only,
                                           saved_destinations=saved_destinations,
                                           verify=verify)
    else:
        claim_id = reserve_background_task(task_name, cpu_only=cpu_only,
                                           verify=verify)
    return register_claimed_background_task(background_tasks, task_name, claim_id, callback, *args, **kwargs)


async def run_claimed_task_worker(task_name, callback, *args, cpu_only=False, **kwargs):
    """Keep a started thread's exact claim until its callback exits after cancellation."""
    claim_id = (reserve_background_task(task_name, cpu_only=True) if cpu_only
                else reserve_background_task(task_name))
    try:
        return await asyncio.to_thread(_run_owned_background_task, task_name, claim_id,
                                       functools.partial(callback, *args, **kwargs))
    finally:
        release_gpu_task_claim(task_name, claim_id, pending_only=True)


def _ensure_owned_task_started(task_name, claim_id, already_started=False):
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        phase = "started" if already_started else "pending"
        if owner is None or owner["id"] != claim_id or owner["phase"] != phase:
            return False
        owner["phase"] = "started"
        return True


@contextmanager
def _ensure_audio_task_owner(claim_id, *, allow_cancelled=False, task_name='audio'):
    # Entry validation only. No task holds the global mutex across book, chunk
    # or output work: every owner carries a commit-boundary validator instead,
    # so an Editor writer holding chunk/output locks can never cycle with a
    # speech/export worker that needs those locks while admitted.
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        if (owner is None or owner["id"] != claim_id or owner["phase"] != "started"
                or (process_state[task_name].get("cancel", False) and not allow_cancelled)):
            raise AudioGenerationCancelled('Speech verification cancelled' if task_name == 'speech_verification'
                                           else AUDIO_GENERATION_CANCELLED)
    yield


def _audio_task_owner_validation(claim_id, *, task_name='audio'):
    """Coherent commit-time claim/cancel check without reentering owner admission.

    One _gpu_lock acquisition covers both reads so a claim replacement cannot
    pair an old id with its successor's uncancelled flag. The lock is held only
    for this snapshot, never across publication I/O, so unrelated admission
    still proceeds. Book/Editor-held callers may take it: every _gpu_lock ->
    book acquisition in this module is a timeout=0 try-lock, so no path waits
    on a book journal while holding it (idle and active Cancel included).
    """
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        if (owner is None or owner["id"] != claim_id or owner["phase"] != "started"
                or process_state[task_name].get("cancel", False)):
            raise AudioGenerationCancelled('Speech verification cancelled' if task_name == 'speech_verification'
                                           else AUDIO_GENERATION_CANCELLED)


def _audio_task_owner_claim_validation(claim_id, *, task_name='audio'):
    """Coherent claim-only check for cleanup settlement; cancellation is expected."""
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        if owner is None or owner["id"] != claim_id or owner["phase"] != "started":
            raise AudioGenerationCancelled('Speech verification cancelled' if task_name == 'speech_verification'
                                           else AUDIO_GENERATION_CANCELLED)


def _run_owned_background_task(task_name, claim_id, callback, already_started=False):
    if not _ensure_owned_task_started(task_name, claim_id, already_started):
        return
    try:
        # R2: read-along builds publish through ExportSourceSnapshot, whose
        # admission needs the exact-owner callback (cancel + book fencing).
        # Without an owner those checks were no-ops for readalong tasks.
        owner = (AudioGenerationOwner(claim_id,
                    functools.partial(_ensure_audio_task_owner, claim_id, task_name=task_name),
                    validate=functools.partial(_audio_task_owner_validation, claim_id, task_name=task_name),
                    validate_claim=functools.partial(_audio_task_owner_claim_validation,
                                                     claim_id, task_name=task_name))
                 if task_name in ('audio', 'speech_verification', 'm4b_export',
                                  'chapter_export', 'audacity_export',
                                  'readalong_sidecar', 'readaloud_epub') else None)
        with ensure_audio_generation_owner(owner):
            return callback()
    except WindowsOwnerCleanupError as error:
        _retain_windows_owner_failure(process_state[task_name], error)
        raise
    finally:
        release_gpu_task_claim(task_name, claim_id)


def start_claimed_task_thread(task_name, claim_id, callback, *args, **kwargs):
    """Adopt a reservation before OS thread start; an alive worker keeps its claim."""
    worker = None
    try:
        worker = threading.Thread(target=_run_owned_background_task,
                                  args=(task_name, claim_id, functools.partial(callback, *args, **kwargs), True),
                                  daemon=True)
        if not _ensure_owned_task_started(task_name, claim_id):
            raise HTTPException(status_code=409, detail="Task reservation is no longer active")
        worker.start()
    except BaseException:
        if worker is None or not worker.is_alive():
            release_gpu_task_claim(task_name, claim_id)
        raise
    return worker


def release_pending_task_claims():
    """Shutdown releases reservations only; started workers retain admission."""
    with _gpu_lock:
        pending = [(name, owner["id"]) for name, owner in _task_claims.items()
                   if owner["phase"] == "pending"]
    for name, claim_id in pending:
        release_gpu_task_claim(name, claim_id, pending_only=True)


class TaskClaimMiddleware:
    """ASGI request lifetime includes response sending and background execution."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from book_state_transaction import allow_damaged_export_records
        claims = _RequestTaskClaims()
        token = _request_task_claims.set(claims)
        try:
            with allow_damaged_export_records() if scope.get("method") in ("GET", "HEAD") else nullcontext():
                await self.app(scope, receive, send)
        finally:
            with _gpu_lock:
                claims.closed = True
                pending = list(claims)
            for name, claim_id in pending:
                release_gpu_task_claim(name, claim_id, pending_only=True)
            _request_task_claims.reset(token)

def _init_batch_state(state: dict, logs: list, tasks: list) -> None:
    """Reset a process_state[...] entry for the start of a new batch run.

    Common initialization shared by review_script_batch_start,
    generate_script_batch_start, and voicelab_start's background _run().
    """
    retained = _get_retained_windows_controls(state)
    if retained:
        raise retained[0].cleanup_error
    state["running"] = True
    state["paused"] = False
    state["start_time"] = time.time()
    state["_last_eta_fraction"] = 0.0
    state["logs"] = logs
    state["tasks"] = tasks
    state["artifacts"] = []
    state["current_task_idx"] = -1
    # Clear any stale process/pid left over from a previous run so an early
    # cancel (before the first subprocess is spawned) can't signal a dead or
    # recycled PID.
    if "process" in state:
        state["process"] = None
    if "pid" in state:
        state["pid"] = None
    state["processes"] = []


# The speaker alias-merge stage ("Merge duplicate character names", #2037).

def run_process(command: List[str], task_name: str, cwd: Optional[str] = None):
    """Run a subprocess and stream its output into process_state logs."""
    state = process_state[task_name]
    if task_name == 'nicknames':
        state.pop('discovered_aliases', None)
    if task_name == 'script':
        state.pop('_script_published_cleanup_stop', None)

    # NOTE: do NOT bail out here if state["running"] is already True. GPU tasks
    # reserve their slot via claim_gpu_task() on the request thread (which sets
    # running=True before this background task is scheduled). Nicknames also
    # runs LLM work and reserves its slot at the endpoint. A guard here would
    # see claim_gpu_task's own reservation and
    # abort every GPU task, deadlocking the queue.
    state["running"] = True
    state["logs"] = []
    state.pop("failure_message", None)
    state.pop("failure_kind", None)
    if "paused"      in state: state["paused"]      = False
    if "status"      in state: state["status"]      = "running"
    if "return_code" in state: state["return_code"] = None
    if "process"     in state: state["process"]     = None
    if "pid"         in state: state["pid"]         = None
    if task_name == 'script':
        with _gpu_lock:
            owner = _task_claims.get(task_name)
            if owner is not None:
                state['worker_claim_id'] = owner['id']
            state['start_time'] = time.time()
    elif "start_time" in state:
        state["start_time"] = time.time()

    safe_command = get_safe_command_line(command)
    logger.info("Starting task %s: %s", task_name, safe_command)

    # Start a fresh on-disk log for this run (full history; in-memory list is a capped tail).
    # Users post this log publicly, so its command line names no path or URL (#2729).
    log_path = _init_task_log(task_name, extra_header=f"# {safe_command}\n")

    return_code = None
    run_started = time.monotonic()
    run_end = 'failed'
    try:
        env = os.environ.copy()
        if state.get("run_id"):
            env["ALEXANDRIA_RUN_ID"] = state["run_id"]
        return_code, own_lines = _stream_subprocess_to_logs(
            command, cwd or BASE_DIR, state, log_file=log_path, env=env)

        if task_name == "review":
            failure = _extract_review_failure(state["logs"])
            if failure:
                state["failure_message"] = failure["message"]
                if failure["kind"]:
                    state["failure_kind"] = failure["kind"]

        if (task_name == 'script' and state.get('_script_published_cleanup_stop')
                and not state.get('_windows_cleanup_failed')):
            state['logs'].append('The worker was stopped after script publication.')
            state['logs'].append('Task script completed successfully.')
            if 'status' in state: state['status'] = 'done'
            run_end = 'finished'
        elif state.get("cancel"):
            state["logs"].append(f"Task {task_name} cancelled.")
            if "status" in state: state["status"] = "cancelled"
            run_end = 'cancelled'
        elif return_code == 0:
            if "status" in state: state["status"] = "done"
            run_end = 'finished'
            completion_note = f"Task {task_name} completed successfully."
            report_path = None
            if task_name == "nicknames":
                state["discovered_aliases"] = _extract_new_aliases(own_lines)
            if task_name == "review":
                stats = _extract_review_stats(state["logs"])
                failures = _extract_failed_sections(state["logs"])
                if _review_is_incomplete(stats):
                    if "status" in state: state["status"] = "incomplete"
                    run_end = 'waiting'  # saved progress waits for a re-run
                if stats is None:
                    completion_note = (
                        f"Task {task_name} ended without a review summary. "
                        "Review completion could not be verified; re-run the review."
                    )
                if stats:
                    if stats.get("review_incomplete") and not (stats.get("batches_failed") or stats.get("batches_skipped_vram")):
                        if stats.get("post_processing_abort"):
                            stage = "all entries were reviewed; final checks did not finish"
                        elif stats.get("unreviewed_entries"):
                            stage = f"{stats['unreviewed_entries']} entries were left unreviewed"
                        else:
                            stage = "the review stopped before all entries were reviewed"
                        disposition = ("The script, voice settings and audio were left unchanged."
                                       if stats.get("publication_withheld") else
                                       "The assembled entries were written to the output.")
                        resume = ("Re-run to resume from its verified checkpoint."
                                  if stats.get("resumable_checkpoint") else
                                  "No resumable checkpoint was verified; re-run the review.")
                        completion_note = (
                            f"Task {task_name} stopped early: {stage}. {disposition} {resume}")
                    elif _review_is_incomplete(stats) and stats.get("batches_failed"):
                        disposition = (
                            "The original entries were preserved" if failures.get("original_entries_preserved")
                            else "Source-bound partial label edits were retained; unresolved sections still need review"
                            if _has_partial_review_labels(failures)
                            else "The unresolved sections still need review")
                        completion_note = (
                            f"Task {task_name} completed, but {stats['batches_failed']} "
                            f"section(s) could not be reviewed. {disposition}; "
                            f"see the report for exact ranges and retry guidance."
                        )
                    elif _review_is_incomplete(stats) and stats.get("batches_skipped_vram"):
                        completion_note = (
                            f"Task {task_name} completed, but {stats['batches_skipped_vram']} "
                            f"section(s) were skipped because the GPU ran low on memory. "
                            f"Re-run the review to finish the rest."
                        )
                    highlights = _extract_diff_highlights(own_lines)
                    report_path = _write_single_review_report(stats, highlights, failures)
            state["logs"].append(completion_note)
            if report_path:
                state["logs"].append(f"Wrote review report: {os.path.relpath(report_path, ROOT_DIR)}")
        else:
            # Check if process was killed by a signal (negative return code on Unix)
            if return_code < 0:
                try:
                    sig_name = signal.Signals(-return_code).name
                except ValueError:
                    sig_name = f"signal {-return_code}"
                state["logs"].append(f"Task {task_name} was killed by {sig_name} (return code {return_code}).")
                if "status" in state: state["status"] = "failed"
            else:
                state["logs"].append(f"Task {task_name} failed with return code {return_code}.")
                if "status" in state: state["status"] = "failed"

    except WindowsOwnerCleanupError as error:
        _retain_windows_owner_failure(state, error)
        raise
    except Exception as e:
        # Catch-all so we always clean up the task state even if the exception
        # is unexpected (e.g. AttributeError, KeyError from internal bugs).
        logger.error("Error running %s: %s", task_name, get_exception_evidence(e))
        state["logs"].append(f"Error: {get_safe_error(e)}")
        if (task_name == 'script' and state.get('_script_published_cleanup_stop')
                and not state.get('_windows_cleanup_failed')):
            state['logs'].append('The script was published; worker cleanup reported an error.')
            state['logs'].append('Task script completed successfully.')
            if 'status' in state: state['status'] = 'done'
            run_end = 'finished'
        elif "status" in state:
            state["status"] = "failed"
    finally:
        if task_name in RUN_END_TASKS:
            record_task_run_end(task_name, run_end, time.monotonic() - run_started, log_path)
        if not state.get('_windows_cleanup_failed'):
            if "process" in state: state["process"] = None
            if "pid" in state: state["pid"] = None
        state["running"] = False
        if "return_code" in state: state["return_code"] = return_code
    return return_code


def _resume_if_paused(state: dict, proc):
    """Wake a SIGSTOP'd process so a subsequent SIGTERM/cancel actually takes effect.

    A stopped process ignores SIGTERM until resumed, so any cancel path that
    might be cancelling a paused task must SIGCONT it first. Shared by
    _cancel_task and generate_script_batch_cancel so the two stay in sync.
    """
    if proc is not None and state.get("paused") and sys.platform != "win32":
        try:
            _send_signal_tree(proc, signal.SIGCONT)
        except (ProcessLookupError, OSError):
            pass
        state["paused"] = False


def _cancel_task(state_key: str, not_running_msg: str, exited_msg: str):
    """Terminate a running subprocess task, or queue cancel if Popen hasn't run yet."""
    state = process_state[state_key]
    if not state["running"]:
        raise HTTPException(status_code=400, detail=not_running_msg)

    proc = state.get("process")
    _resume_if_paused(state, proc)

    if not set_running_task_flag(state, "cancel"):
        raise HTTPException(status_code=400, detail=exited_msg)
    pid = state.get("pid")
    if not pid:
        # Pre-Popen race window: flag is checked by run_process immediately after Popen
        return {"status": "cancel queued"}
    try:
        # Signal the whole group (grandchildren too); proc when we have it, else pid.
        _send_signal_tree(proc if proc is not None else pid, signal.SIGTERM)
    except ProcessLookupError as error:
        raise HTTPException(status_code=400, detail=exited_msg) from error
    except OSError as error:
        if (sys.platform == 'win32'
                and getattr(proc, '_alexandria_windows_owner', None) is not None):
            from subprocess_ownership import is_subprocess_tree_running
            if is_subprocess_tree_running(proc):
                message = 'Cancellation requested; waiting for the worker to stop. Windows cleanup remains pending.'
                logs = state.setdefault('logs', [])
                if not logs or logs[-1] != message:
                    logs.append(message)
                log_subprocess_stop_fallback(error, message)
                return {"status": "cancel requested", "pid": pid}
        raise HTTPException(status_code=400, detail=exited_msg) from error
    return {"status": "cancel signal sent", "pid": pid}


def _has_surviving_workers(process):
    """After exit, only follow an owned tree or a recorded private POSIX group."""
    from subprocess_ownership import is_subprocess_tree_running
    if sys.platform == 'win32':
        if getattr(process, '_alexandria_windows_owner', None) is None:
            return False  # Never run taskkill on a reaped PID.
    elif getattr(process, '_alexandria_control', None) is None:
        pgid = getattr(process, '_alexandria_pgid', None)
        if type(pgid) is not int or pgid <= 0 or pgid != process.pid:
            return False
    return is_subprocess_tree_running(process)


def _batch_cancel_helper(state_key: str):
    state = process_state[state_key]
    set_running_task_flag(state, "cancel")
    processes = list(state.get("processes") or ([state.get("process")] if state.get("process") else []))
    for proc in processes:
        try:
            if not proc or (proc.poll() is not None and not _has_surviving_workers(proc)):
                continue
            _resume_if_paused(state, proc)
            _send_signal_tree(proc, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass

    return {"status": "cancel_requested"}


CANCEL_TERMINATE_GRACE_SECONDS = SUBPROCESS_TERMINATE_GRACE_SECONDS


def apply_cancel_escalation(process, terminate_requested_at: Optional[float],
                            kill_sent: bool) -> Tuple[Optional[float], bool]:
    """Signal a cancelled process group, escalating from TERM to KILL after grace."""
    now = time.monotonic()
    if terminate_requested_at is None:
        try:
            _send_signal_tree(process, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        return now, kill_sent
    if not kill_sent and now - terminate_requested_at >= CANCEL_TERMINATE_GRACE_SECONDS:
        try:
            if sys.platform == "win32":
                terminate_windows_process_tree(process, force=True)
            else:
                _send_signal_tree(process, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except BrokenPipeError:
            if sys.platform == 'win32' or getattr(process, '_alexandria_control', None) is None:
                raise
            process.wait(timeout=CANCEL_TERMINATE_GRACE_SECONDS)
        return terminate_requested_at, True
    return terminate_requested_at, kill_sent


# Generation and review runs end their task log with one run_end line (#2729).
# run_process writes it for single runs and _run_claimed_background_task for batches.
RUN_END_TASKS = ('script', 'review')
BATCH_RUN_END_TASKS = ('batch_script', 'batch_review')
_RUN_END_STATES = {'completed': 'finished', 'failed': 'failed', 'cancelled': 'cancelled',
                   'incomplete': 'waiting'}


def record_task_run_end(task_name, status, elapsed_seconds, log_path):
    """Append the run_end line to the task log file and write its diagnostics record.

    `log_path` None writes the record only. Best-effort: the callers run it
    ahead of their state cleanup, so no failure here may escape (#2743).
    """
    def report(line):
        if not log_path:
            return
        try:
            with open(log_path, 'a', encoding='utf-8') as handle:
                handle.write(line + '\n')
        except OSError as error:
            record_failure('task_log_write_failed', error, task=task_name, resource=log_path)
    try:
        from review_startup import record_run_event
        record_run_event('run_end', {'task': task_name, 'status': status,
                                     'elapsed_seconds': round(elapsed_seconds, 1)},
                         report=report, one_line=True)
    except Exception as error:
        record_failure('task_run_end_failed', error, task=task_name, resource=log_path)


def _run_claimed_background_task(task_name: str, callback) -> None:
    """Run a claimed callback and always release its process-state slot."""
    state = process_state[task_name]
    run_id = None
    error = None
    run_started = time.monotonic()
    logs_started = _started_task_logs.get(task_name, 0)
    with _gpu_lock:
        owner = _task_claims.get(task_name)
        direct_claim = owner["id"] if owner is not None and owner["phase"] == "claimed" else None
    try:
        try:
            prune_runs(RUN_HISTORY_DIR)
            run_id = start_run(RUN_HISTORY_DIR, task_name)
            state["run_id"] = run_id
        except Exception as exc:
            logger.error("Could not start run history for %s: %s", task_name, get_exception_evidence(exc))
        callback()
    except Exception as e:
        error = get_task_failure_text(e)
        if isinstance(e, WindowsOwnerCleanupError):
            _retain_windows_owner_failure(state, e)
        record_failure('background_task_failed', e, task=task_name, resource=run_id)
        state.setdefault("logs", []).append(f"Error: {get_safe_error(e)}")
        if "status" in state:
            state["status"] = "failed"
    finally:
        if state.get('_windows_cleanup_failed'):
            state['status'] = 'failed'
        if not state.get('_windows_cleanup_failed'):
            if "process" in state:
                state["process"] = None
            if "pid" in state:
                state["pid"] = None
        if task_name in BATCH_RUN_END_TASKS:
            # A batch refused before it started its log records run_end in
            # diagnostics only; the file on disk is the previous run's.
            log_started = _started_task_logs.get(task_name, 0) != logs_started
            record_task_run_end(task_name,
                                _RUN_END_STATES[_run_history_final_status(state, task_name, error)],
                                time.monotonic() - run_started,
                                _task_log_path(task_name) if log_started else None)
        state["running"] = False
        state.pop("run_id", None)
        if run_id:
            for artifact in state.get("artifacts", []):
                try:
                    record_artifact(
                        RUN_HISTORY_DIR, run_id, data_dir=DATA_DIR, **artifact)
                except Exception as exc:
                    logger.error("Could not record artifact for run %s: %s", run_id, get_exception_evidence(exc))
            final_status = _run_history_final_status(state, task_name, error)
            try:
                finish_run(RUN_HISTORY_DIR, run_id, final_status, error=error)
            except Exception as exc:
                logger.error("Could not finish run history record %s: %s", run_id, get_exception_evidence(exc))
        if direct_claim is not None:
            release_gpu_task_claim(task_name, direct_claim)


def _run_history_final_status(state, task_name, error):
    """Map a finished task's terminal status and any children to history vocabulary.

    Only the two child outcomes already used by task state are considered, so
    unrelated task families keep their existing completed/cancelled/failed
    semantics instead of being reinterpreted here.
    """
    if error is not None or state.get("status") == "failed":
        return "failed"
    if task_name == 'script' and state.get('_script_published_cleanup_stop'):
        return 'completed'
    if state.get("cancel") or state.get("status") in ("cancelled", "canceled"):
        return "cancelled"
    children = state.get("tasks")
    if isinstance(children, list):
        child_statuses = {child.get("status") for child in children if isinstance(child, dict)}
        if "failed" in child_statuses:
            return "failed"
        if "incomplete" in child_statuses:
            return "incomplete"
    if state.get("status") in ("incomplete", "partial"):
        return "incomplete"
    return "completed"


def ensure_failed_subprocess_stopped(process, state):
    """Stop owned work before exceptional stream cleanup releases its handles."""
    _resume_if_paused(state, process)
    stop_owned_subprocess(process, timeout=CANCEL_TERMINATE_GRACE_SECONDS,
                          force_after_grace=True)


def get_gpu_task_environment(state: dict, env: Optional[dict] = None) -> dict:
    """Copy subprocess settings and describe this task's held kernel lease.

    A worker inherits this runtime's admitted data root instead of resolving
    an ancestor alias again; an explicitly isolated root that differs from
    this process's own setting keeps the caller's meaning.
    """
    environment = dict(os.environ if env is None else env)
    configured = os.environ.get('ALEXANDRIA_DATA_DIR')
    if configured and environment.get('ALEXANDRIA_DATA_DIR') == configured:
        environment['ALEXANDRIA_DATA_DIR'] = DATA_DIR
    with _gpu_lock:
        for task_name, task_state in process_state.items():
            handle = _gpu_leases.get(task_name)
            if task_state is state and handle is not None and is_task_running(task_name):
                environment.update(
                    GPU_LOCK=os.fspath(handle.name),
                    ALEXANDRIA_GPU_LOCK_HELD="1",
                    ALEXANDRIA_GPU_LOCK_PID=str(os.getpid()),
                    ALEXANDRIA_GPU_LOCK_FD=str(handle.fileno()),
                )
                break
    return environment


def get_task_lease_descriptor(state):
    """Read the current claim's borrowed descriptor for its outside command owner."""
    with _gpu_lock:
        for task_name, task_state in process_state.items():
            owner = _task_claims.get(task_name)
            if task_state is state and owner is not None and owner.get("lease") is not None:
                return owner["lease"].fileno()
    return None


def _stream_subprocess_to_logs(command: List[str], cwd: str, state: dict, log_prefix: str = "",
                               max_logs: int = 20000, log_file: Optional[str] = None,
                               env: Optional[dict] = None) -> Tuple[int, List[str]]:
    """Run a subprocess, appending its merged stdout/stderr into state['logs'].

    Uses a reader thread + Queue so the drain loop can check state['cancel']
    between reads without any platform-specific I/O multiplexing (e.g. no
    select.select(), which does not work on Windows pipes).

    state['logs'] is a capped in-memory tail (last `max_logs` lines) for the live
    UI; when `log_file` is given the *complete* output is also appended there so
    long single runs and multi-book batches never lose earlier lines.
    Both have their credentials masked, because users post these logs (#4718).

    Returns (exit code, lines this call appended). The returned lines are this
    call's own output regardless of any cap-driven truncation of state['logs'],
    so callers can safely scan them for per-run markers (stats, diffs, aliases).
    They are not masked: scan them, and never write them to a log.
    """
    retained = _get_retained_windows_controls(state)
    if retained:
        raise retained[0].cleanup_error
    log_fh = None
    log_lines_since_flush = 0
    last_flush_time = time.time()
    pending_secret = False
    task_name = next((name for name, task_state in process_state.items() if task_state is state), 'subprocess')
    if log_file:
        try:
            log_fh = open(log_file, "a", encoding="utf-8")
        except OSError as error:
            record_failure('worker_log_open_failed', error, task=task_name, resource=log_file)
            log_fh = None
    process = None
    reader = None
    cancel_directory = None
    try:
        from review_startup import (worker_environment, WORKER_STDIO_ENCODING,
                                    event as review_startup_event)
        subprocess_env = get_gpu_task_environment(state, worker_environment(env))
        if sys.platform == 'win32' and task_name in ('review', 'batch_review'):
            cancel_directory = tempfile.TemporaryDirectory(prefix='alexandria-review-cancel-')
            subprocess_env['ALEXANDRIA_REVIEW_CANCEL_FILE'] = os.path.join(cancel_directory.name, 'cancel')
        review_startup_event('subprocess_launch')
        options = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # Decode exactly what worker_environment told the child to write;
            # the two are one constant so a Windows child's cp1252 stdout
            # cannot make every non-ANSI line fail or turn into mojibake (#2062).
            encoding=WORKER_STDIO_ENCODING,
            # Only for bytes a UTF-8 writer cannot produce (e.g. a tool that
            # writes binary to stdout); the *_JSON markers are printed
            # ASCII-safe, so this can never corrupt what the parsers read.
            errors="replace",
            cwd=cwd,
            env=subprocess_env,
            **get_subprocess_lease_options(subprocess_env, get_task_lease_descriptor(state)),
            termination_grace=CANCEL_TERMINATE_GRACE_SECONDS,
            # Linux uses a reaper; macOS a private task job; Windows a Job Object.
            start_new_session=True,
        )
        save_launch = _script_launch_guard.get() if task_name == 'script' else None
        if save_launch is not None and not save_launch(may_have_launched=True):
            return 1, []  # The exact admitted worker was already cancelled.
        try:
            process = start_owned_subprocess(command, **options)
        except OSError as error:
            if save_launch is not None and getattr(error, 'worker_not_launched', False):
                save_launch(may_have_launched=False)
            raise
        review_startup_event('subprocess_started', child_pid=process.pid)
        if cancel_directory is not None:
            process._alexandria_cancel_path = subprocess_env['ALEXANDRIA_REVIEW_CANCEL_FILE']

        if sys.platform != "win32":
            process._alexandria_pgid = process.pid

        if "process" in state:
            state["process"] = process
        if "pid" in state:
            state["pid"] = process.pid
        if "processes" in state:
            state["processes"].append(process)

        log_queue: queue.Queue = queue.Queue()

        def _reader(stream, q):
            try:
                for line in stream:
                    q.put(line)
            except Exception as e:
                # Log the error so we know why the reader died
                record_failure('worker_reader_failed', e, task=task_name, resource=log_file)
            finally:
                # Only the reader can close a buffered pipe without waiting
                # on its own outstanding read, even if EOF comes late.
                try:
                    stream.close()
                except OSError:
                    pass
                # Always put None sentinel even if iteration failed
                try:
                    q.put(None)
                except Exception:
                    pass  # Queue might be closed, nothing we can do

        reader = threading.Thread(target=_reader, args=(process.stdout, log_queue), daemon=True)
        reader.start()

        own_lines: List[str] = []
        terminate_requested_at = None
        kill_sent = False
        workers_stopped = False

        def _stop_surviving_workers():
            nonlocal workers_stopped
            if workers_stopped or not _has_surviving_workers(process):
                return
            _resume_if_paused(state, process)
            # Owner exit must not restart a cancellation already in progress.
            grace = CANCEL_TERMINATE_GRACE_SECONDS
            if kill_sent:
                grace = 0.0
            elif terminate_requested_at is not None:
                grace = max(0.0, grace - (time.monotonic() - terminate_requested_at))
            stop_owned_subprocess(
                process, timeout=grace,
                force_after_grace=(grace == 0.0 or sys.platform != 'win32'))
            workers_stopped = True

        def publish_logs(log_entries):
            # Preserve the shared list and publish the exact bounded tail once
            # per queued burst instead of shifting it for every emitted line.
            logs = state["logs"]
            entries = log_entries[-max_logs:] if max_logs > 0 else []
            overflow = max(0, len(logs) + len(entries) - max_logs)
            if overflow:
                del logs[:overflow]
            logs.extend(entries)
            # Another control path may append while this burst is published.
            overflow = max(0, len(logs) - max_logs)
            if overflow:
                del logs[:overflow]

        def _honor_cancel():
            # Graceful group termination first; force-kill the same group if a child
            # or grandchild ignores SIGTERM and keeps the output pipe open.
            nonlocal terminate_requested_at, kill_sent
            if state.get("cancel") and not workers_stopped:
                was_killed = kill_sent
                terminate_requested_at, kill_sent = apply_cancel_escalation(
                    process, terminate_requested_at, kill_sent)
                if sys.platform == 'win32' and kill_sent and not was_killed:
                    message = 'Stopped after it did not respond to cancel; owned process tree force-terminated.'
                    logger.info(message)
                    state['logs'].append(message)
                    own_lines.append(message)
                    if log_fh is not None:
                        log_fh.write(message + '\n')
                        log_fh.flush()

        while True:
            try:
                line = log_queue.get(timeout=0.2)  # Increased from 0.05 to reduce CPU spinning
            except queue.Empty:
                if log_fh and log_lines_since_flush:
                    # The worker went quiet, e.g. waiting for a Manual reply.
                    # Write out what it printed so the log does not look dead (#2736).
                    try:
                        log_fh.flush()
                    except OSError as e:
                        record_failure('worker_log_write_failed', e, task=task_name, resource=log_file)
                        # As on the write path below: warn once, close, stop writing to disk.
                        publish_logs([f"WARNING: Log file write failed ({type(e).__name__}). "
                                      "Subsequent logs will only appear in memory."])
                        try:
                            log_fh.close()
                        except OSError:
                            pass
                        log_fh = None
                    log_lines_since_flush = 0
                    last_flush_time = time.time()
                if process.poll() is not None:
                    # A surviving worker can hold the writer open indefinitely.
                    # Stop it before waiting for EOF, then drain any final lines.
                    _stop_surviving_workers()
                    reader.join(timeout=1)
                    if log_queue.empty():
                        logger.warning("Subprocess exited without a final stdout marker")
                        break
                _honor_cancel()
                continue
            # Drain only lines already available, without delaying slow output.
            pending_lines = [line]
            while pending_lines[-1] is not None and len(pending_lines) < 128:
                try:
                    pending_lines.append(log_queue.get_nowait())
                except queue.Empty:
                    break
            log_entries = []
            for line in pending_lines:
                # Cancellation remains per line even under continuous output.
                _honor_cancel()
                if line is None:
                    break
                log_line = line.strip()
                if log_line:
                    entry = f"{log_prefix}{log_line}" if log_prefix else log_line
                    own_lines.append(entry)
                    if log_line.startswith(_RUN_ONLY_MARKERS):
                        # Parsed from the returned lines; it quotes book
                        # text, so it stays out of the posted log (#2744).
                        continue
                    is_structured_line = (
                        log_line.startswith(AUTO_PAUSE_MARKER)
                        or _REVIEW_FAILURE_RE.search(log_line) is not None
                    )
                    if pending_secret and not is_structured_line:
                        masked = REDACTED
                        pending_secret = is_pending_credential_label(log_line)
                    else:
                        masked = _get_credential_free_log_line(log_line)
                        pending_secret = not is_structured_line and is_pending_credential_label(log_line)
                    entry = f"{log_prefix}{masked}" if log_prefix else masked
                    log_entries.append(entry)
                    # The child froze itself (generate_script.pause_for_operator) after
                    # exhausting API retries. Mirror that here so the UI shows Paused
                    # and its Resume button - SIGCONT via _resume_task - wakes it.
                    if log_line.startswith(AUTO_PAUSE_MARKER):
                        state["paused"] = "resumed" not in log_line
                    if log_fh:
                        try:
                            log_fh.write(entry + "\n")
                            log_lines_since_flush += 1
                            now = time.time()
                            # Flush on whichever comes first: a burst of 50 lines, or ~1s
                            # since the last flush — so /api/logs/{task_name} (served
                            # directly from this file) doesn't lag the live in-memory
                            # log by much during slow-running tasks.
                            if log_lines_since_flush >= 50 or now - last_flush_time >= 1:
                                log_fh.flush()
                                log_lines_since_flush = 0
                                last_flush_time = now
                        except OSError as e:
                            record_failure('worker_log_write_failed', e, task=task_name, resource=log_file)
                            # Log write failed (e.g., disk full). Notify user and close file handle.
                            log_entries.append(f"WARNING: Log file write failed ({type(e).__name__}). Subsequent logs will only appear in memory.")
                            try:
                                log_fh.close()
                            except OSError:
                                pass
                            log_fh = None  # Stop trying to write to disk

            if log_entries:
                publish_logs(log_entries)
            # A surviving writer can keep the queue busy indefinitely.
            if process.poll() is not None:
                _stop_surviving_workers()
            if pending_lines[-1] is None:
                break

        while True:
            _honor_cancel()
            try:
                process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
        review_startup_event('subprocess_finished', exit_code=process.returncode, child_pid=process.pid)
        if process.returncode and not state.get('cancel'):
            record_failure('worker_exit_failed', task=task_name, resource=log_file, exit_code=process.returncode)
        return process.returncode, own_lines

    except BaseException as error:
        from review_startup import event as review_startup_event
        review_startup_event('subprocess_failed', error=error)
        if isinstance(error, WindowsOwnerCleanupError):
            error.owner.cancel_directory = cancel_directory
            cancel_directory = None
            _retain_windows_owner_failure(state, error)
        if not isinstance(error, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            record_failure('worker_stream_failed', error, task=task_name, resource=log_file)
        if process is not None and not isinstance(error, WindowsOwnerCleanupError):
            try:
                ensure_failed_subprocess_stopped(process, state)
            except WindowsOwnerCleanupError as cleanup_error:
                _retain_windows_owner_failure(state, cleanup_error)
                raise
            except BaseException as exc:
                logger.error("Failed to stop subprocess after stream failure: %s", get_exception_evidence(exc))
        raise
    finally:
        if process is not None:
            windows_owner = getattr(process, "_alexandria_windows_owner", None)
            if windows_owner is not None:
                try:
                    windows_owner.close()
                except WindowsOwnerCleanupError as error:
                    error.owner.cancel_directory = cancel_directory
                    cancel_directory = None
                    _retain_windows_owner_failure(state, error)
                    if log_fh is not None:
                        log_fh.close()
                    raise
                process.wait()
            if "processes" in state and process in state["processes"]:
                state["processes"].remove(process)
            if state.get("process") is process:
                state["process"] = None
            if state.get("pid") == process.pid:
                state["pid"] = None
            if state.get("paused") and not state.get("processes") and state.get("process") is None:
                state["paused"] = False  # the paused worker is gone; a batch goes on with the next book
            if reader is not None and reader.is_alive():
                reader.join(timeout=1)
            if process.stdout is not None and (reader is None or not reader.is_alive()):
                process.stdout.close()
        if process is not None:
            control = getattr(process, "_alexandria_control", None)
            if control is not None and windows_owner is None:
                control.close()
        if log_fh is not None:
            log_fh.close()
        if cancel_directory is not None:
            cancel_directory.cleanup()


def _extract_review_stats(lines: List[str]) -> Optional[dict]:
    """Parse the complete/incomplete 'Review ...: X -> Y entries' summary that
    review_script.py prints at the end of each book's review. Returns None if the
    block isn't present (e.g. the subprocess crashed before finishing)."""
    entries_match = next((m for l in lines if (m := _REVIEW_ENTRIES_RE.search(l))), None)
    if not entries_match:
        return None
    stats: dict[str, int | bool | str | None] = {key: 0 for key in _REVIEW_SUMMARY_PATTERNS}
    stats["review_incomplete"] = entries_match.group(1) == "incomplete"
    stats["review_complete"] = entries_match.group(1) == "complete"
    stats["entries_before"] = int(entries_match.group(2))
    stats["entries_after"] = int(entries_match.group(3))
    stats["unreviewed_entries"] = 0
    stats["post_processing_abort"] = False
    stats["final_check_aborted"] = 0
    stats["abort_stage"] = ""
    stats["retry_offset"] = None
    stats["publication_withheld"] = False
    stats["resumable_checkpoint"] = False
    for line in lines:
        if (match := _REVIEW_DISPOSITION_RE.search(line)) is not None:
            try:
                disposition = loads_bounded(match.group(1), max_depth=SCRIPT_MAX_JSON_DEPTH)
                count = disposition['unreviewed_entries']
                if type(count) is not int or count < 0:
                    raise ValueError('Invalid unreviewed count')
                stats["unreviewed_entries"] = count
                for key in ('post_processing_abort', 'publication_withheld', 'resumable_checkpoint'):
                    if type(disposition.get(key)) is bool:
                        stats[key] = disposition[key]
                stats['final_check_aborted'] = int(stats['post_processing_abort'])
                stats['abort_stage'] = str(disposition.get('abort_stage') or '')
                if type(disposition.get('retry_offset')) is int:
                    stats['retry_offset'] = disposition['retry_offset']
            except (ValueError, KeyError, TypeError):
                logger.warning('Malformed review disposition summary; using counters only.')
        if line.startswith('REVIEW_ACCOUNTING_JSON: '):
            try:
                accounting = loads_bounded(line.split(': ', 1)[1], max_depth=SCRIPT_MAX_JSON_DEPTH)
                unverified = accounting['inherited_unverified']
                if type(unverified) is not bool:
                    raise ValueError('Invalid review accounting flag')
                if unverified:
                    stats['accounting_unverified'] = True
            except (ValueError, KeyError, TypeError):
                logger.warning('Malformed review accounting summary; historical counts are unverified.')
                stats['accounting_unverified'] = True
        for key, pattern in _REVIEW_SUMMARY_PATTERNS.items():
            m = pattern.search(line)
            if m:
                stats[key] = int(m.group(1))
    if stats.get('accounting_unverified'):
        stats['accounting_warning'] = get_review_accounting_warning(stats)
    return stats


def _extract_new_aliases(lines: List[str]) -> List[dict]:
    """Parse the "Found N nickname/alias mapping(s): 'X' -> 'Y'" block that
    find_nicknames.py prints when it discovers new aliases for a book, with
    each alias's evidence from the run-only NICKNAME_EVIDENCE_JSON line."""
    aliases = []
    evidence = {}
    capturing = False
    for line in lines:
        marker = _NICKNAME_EVIDENCE_RE.search(line)
        if marker:
            try:
                evidence = loads_bounded(marker.group(1), max_depth=SCRIPT_MAX_JSON_DEPTH)
            except ValueError as e:
                logger.warning(f"Malformed {NICKNAME_EVIDENCE_MARKER} line, keeping aliases without evidence: {e}")
            capturing = False
            continue
        if _ALIAS_HEADER_RE.search(line):
            capturing = True
            continue
        if capturing:
            m = _ALIAS_LINE_RE.search(line)
            if m:
                aliases.append({"variant": m.group(1), "canonical": m.group(2)})
            else:
                capturing = False
    for alias in aliases:
        why = evidence.get(alias["variant"]) if isinstance(evidence, dict) else None
        alias["evidence"] = why if isinstance(why, str) else ""
    return aliases


def _extract_diff_highlights(lines: List[str]) -> dict:
    """Parse the 'DIFF_PREVIEW_JSON: {...}' line that review_script.py prints after
    its final summary, containing the highest-impact before/after examples for the
    "diff preview" report section. Returns empty lists if not present or unparseable."""
    for line in reversed(lines):
        m = _DIFF_PREVIEW_RE.search(line)
        if m:
            try:
                data = loads_bounded(m.group(1), max_depth=SCRIPT_MAX_JSON_DEPTH)
                return {
                    "text_rewrites": data.get("text_rewrites", []),
                    "speaker_changes": data.get("speaker_changes", []),
                }
            except (ValueError, AttributeError) as e:
                logger.warning(f"Malformed DIFF_PREVIEW_JSON line, returning empty diff preview: {e}")
                break
    return {"text_rewrites": [], "speaker_changes": []}


def _extract_failed_sections(lines: List[str]) -> dict:
    """Parse structured failed-batch details emitted by review_script.py."""
    for line in reversed(lines):
        match = _FAILED_SECTIONS_RE.search(line)
        if match:
            try:
                data = loads_bounded(match.group(1), max_depth=SCRIPT_MAX_JSON_DEPTH)
                sections = data.get("sections")
                if not isinstance(sections, list):
                    break
                return {
                    "sections": sections,
                    "original_entries_preserved": data.get("original_entries_preserved") is True,
                    "checkpoint_retained": data.get("checkpoint_retained") is True,
                    "retry_from_batch": data.get("retry_from_batch"),
                }
            except (ValueError, AttributeError) as e:
                logger.warning(f"Malformed FAILED_SECTIONS_JSON line: {e}")
                break
    return {"sections": []}


def _extract_review_failure(lines: List[str]) -> Optional[dict]:
    """Parse the fatal-error line emitted by review_script.py for the status UI.

    Any fatal review error gets a REVIEW_FAILURE_JSON line with its first line of
    plain text and, only for the misaligned-resume refusal, a machine-readable
    kind. This is the one place that redacts and bounds the message before it is
    stored on the task state; malformed lines are logged and ignored.
    """
    for line in reversed(lines):
        match = _REVIEW_FAILURE_RE.search(line)
        if match:
            try:
                data = loads_bounded(match.group(1), max_depth=SCRIPT_MAX_JSON_DEPTH)
                message = data.get("message")
                if not isinstance(message, str) or not message.strip():
                    break
                message = redact_text(message.strip())
                if len(message) > _MAX_REVIEW_FAILURE_MESSAGE_CHARS:
                    message = message[:_MAX_REVIEW_FAILURE_MESSAGE_CHARS - 1] + '\u2026'
                kind = data.get("kind")
                if not isinstance(kind, str) or not kind:
                    kind = None
                else:
                    kind = get_redacted_credentials(kind)
                return {"message": message, "kind": kind}
            except (ValueError, AttributeError) as e:
                logger.warning(f"Malformed REVIEW_FAILURE_JSON line: {e}")
                break
    return None


def _load_llm_config() -> dict:
    """Return the active profile with inherited global request limits."""
    return get_active_llm_config(load_app_config(CONFIG_PATH))


class LLMConfigError(ValueError):
    """Raised when the configured LLM base_url fails the local/trusted-host check.

    A subclass of ValueError so existing `except ValueError` handlers (e.g. in
    save_config) keep working, while callers that want to distinguish "LLM is
    misconfigured" from other failures (transient connection errors, bad JSON
    responses, etc.) can catch this specifically and surface it to the user.
    """


_THUNDER_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _validate_local_llm_base_url(base_url: str) -> None:
    """Raise LLMConfigError if base_url is set but doesn't point to a local/trusted host.

    Enforced both when an LLM client is constructed (_make_llm_client) and when
    config is saved (save_config). Hosted providers use their documented HTTPS
    API origins; arbitrary public and private-network endpoints remain refused.
    """
    if not base_url:
        return
    from urllib.parse import urlparse
    from lmstudio_settings import normalize_llm_endpoint
    # The host and port check that the failover predicate and runtime client use,
    # plus the rules for an address entered in Setup: userinfo, a query, a
    # fragment or raw control characters are refused before dialing.
    normalized = normalize_llm_endpoint(base_url, strict=True)
    if normalized is None:
        raise LLMConfigError(
            "LLM base_url is invalid. Use an http(s) URL without credentials, query, fragment, or control characters."
        )
    parsed = urlparse(normalized)
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.params
    ):
        raise LLMConfigError(
            "LLM base_url is invalid. Use an http(s) URL without credentials, query, fragment, or control characters."
        )
    if is_local_llm_endpoint(normalized):
        return
    from llm_provider import is_official_openai_endpoint
    # One OpenAI endpoint decision for validation and implicit-key resolution:
    # the same normalized spellings are accepted by both (Rule 15).
    if is_official_openai_endpoint(normalized):
        return
    hostname = (parsed.hostname or "").lower()
    # Thunder Compute forwards instance ports via *.thundercompute.net, so allow
    # that trusted remote host for running LM Studio on a Thunder GPU instance.
    if (
        hostname == "thundercompute.net"
        or (
            hostname.endswith(".thundercompute.net")
            and len(hostname) <= 253
            and all(_THUNDER_LABEL_RE.fullmatch(label) for label in hostname.split("."))
        )
    ):
        return
    hosted_paths = {"api.deepseek.com": ("", "/v1"), "openrouter.ai": ("/api/v1",)}
    if hostname in hosted_paths:
        try:
            port = parsed.port
        except ValueError:
            port = -1
        if (parsed.scheme == "https" and port in (None, 443)
                and parsed.username is None and parsed.password is None
                and not parsed.query and not parsed.fragment
                and parsed.path.rstrip("/") in hosted_paths[hostname]):
            return
    raise LLMConfigError(f"LLM base_url '{normalized}' is not local. Only local/trusted LLM endpoints are permitted.")


# LLM client cache to avoid creating new HTTP sessions for every request.
# Keyed by config (base_url/api_key/model_name/timeout) since different call
# sites use different timeouts - a single-slot cache would thrash between them.
_llm_client_cache: dict = {}

# HOW LONG MAY ONE LLM REQUEST HANG? One answer, imported by every caller.
#
# generate_script built its client with no timeout at all while this module
# defaulted to 60s. On 2026-08-18 that cost two hours: a request never
# returned, nothing bounded it, and the job slept holding the GPU while the
# queue waited behind it. Ten other constructions in this app had the same
# hole.
#
# 600s, not core's old 60s, because a generation batch on a 14B model
# legitimately takes minutes and a timeout shorter than the work turns slow
# into failed. The number matters less than its existence: a finite timeout
# converts a dead request into an error a retry loop can act on.
# Printed by a generation subprocess that has frozen itself after exhausting
# API retries (generate_script.pause_for_operator); the output reader below
# turns it into the task's `paused` flag. Lives here, not in generate_script,
# because generate_script imports core and not the other way round.
AUTO_PAUSE_MARKER = "[AUTO-PAUSE]"


def llm_timeout_seconds():
    """-> seconds any single LLM request may take before it is an error."""
    try:
        timeout = float(os.environ.get("ALEXANDRIA_LLM_TIMEOUT", "600"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        return timeout
    except (TypeError, ValueError):
        logger.warning("Invalid ALEXANDRIA_LLM_TIMEOUT; using the 600-second deadline")
        return 600.0


def _make_llm_client(timeout: Optional[float] = None):
    """Build an OpenAI-compatible client + model name from config.json's `llm` section.

    Validates that the base_url is local/trusted.
    Reuses cached client if config hasn't changed to avoid connection pool leaks.
    """
    from llm_provider import make_llm_client
    # None means "the shared answer", so this function stops being a second
    # opinion on how long a request may hang. An explicit argument still wins:
    # a caller that knows its request is quick may want a tighter bound.
    timeout = llm_timeout_seconds() if timeout is None else timeout
    llm_cfg = _load_llm_config()

    base_url = llm_cfg.get("base_url", "http://localhost:11434/v1")
    _validate_local_llm_base_url(base_url)

    # Create a hash of the config to detect changes
    config_key = json.dumps({"llm": llm_cfg, "timeout": timeout}, sort_keys=True)

    # Reuse cached client if config hasn't changed
    cached_client = _llm_client_cache.get(config_key)
    if cached_client is not None:
        return cached_client, llm_cfg.get("model_name", "")

    client = make_llm_client(llm_cfg, timeout)
    model_name = llm_cfg.get("model_name", "")

    # Cache the client, bounding the cache size to avoid memory growth
    if len(_llm_client_cache) >= 10:
        oldest_key = next(iter(_llm_client_cache))
        evicted = _llm_client_cache.pop(oldest_key, None)
        if evicted is not None:
            evicted.close()
    _llm_client_cache[config_key] = client

    return client, model_name


def _llm_summarize_report(markdown_body: str) -> Optional[str]:
    """Ask the local LLM (the same one used for script review) to write a short,
    friendly plain-language summary of a review report.

    Best-effort: returns None (and the caller falls back to the plain-language
    report on its own) if the LLM is unavailable or the request fails.
    Validates that the configured base_url is local/trusted before sending data."""
    from manual_llm_context import ManualRequestCancelled
    try:
        from llm_provider import get_effective_authorization
        client, model_name = _make_llm_client(timeout=60)

        messages = [
            {"role": "system", "content": _REPORT_SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": markdown_body},
        ]
        full_cfg = load_app_config(CONFIG_PATH)
        llm_cfg = get_active_llm_config(full_cfg)
        status = get_current_status(
            full_cfg.get("llm_mode", "local"), llm_cfg.get("base_url", ""),
            model_name, (full_cfg.get("llm_remote_ssh") or "").strip(), use_cache=True,
            api_key=llm_cfg.get("api_key"),
            authorization=get_effective_authorization(llm_cfg), llm_config=llm_cfg)
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.4,
            max_tokens=get_effective_max_tokens(
                800, status.get("context_length"), messages, hard_max=4000),
        )
        text = (response.choices[0].message.content or "").strip()
        return text or None
    except ManualRequestCancelled:
        raise
    except Exception as e:
        logger.warning(f"LLM report summary failed, continuing without it: {type(e).__name__}")
        return None


def _insert_llm_summary(lines: List[str], intro_len: int, stats: Optional[dict] = None,
                        incomplete: bool = False, *, allow_llm: bool = False) -> List[str]:
    """Insert an evidence-bound plain-language summary after the report intro."""
    stats = stats or {}
    summary = None
    if allow_llm and not incomplete:
        candidate = _llm_summarize_report("\n".join(lines))
        if candidate and _is_evidence_bound_summary(candidate):
            summary = candidate
        elif candidate:
            logger.warning("LLM report summary made an unsupported quality claim; using deterministic summary")
    if not summary:
        summary = _get_deterministic_review_summary(stats, incomplete)
    return lines[:intro_len] + ["", "## In Plain English", "", summary] + lines[intro_len:]


def _write_single_review_report(stats: dict, highlights: Optional[dict] = None,
                                failures: Optional[dict] = None) -> Optional[str]:
    """Write a plain-language Markdown summary of a single (non-batch) review run.

    Returns the path to the written file, or None if it couldn't be written.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(REPORTS_DIR, f"review_{timestamp}_{uuid.uuid4().hex}.md")

    intro = [
        "# Script Review Report",
        "",
        f"*Generated {time.strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "The AI reviewer checked your script for possible mistakes — like the wrong character "
        "speaking a line, awkward wording, or repeated narration — and recorded its changes.",
        "",
        f"Your script went from **{stats['entries_before']}** lines to "
        f"**{stats['entries_after']}** lines.",
    ]

    incomplete = _review_is_incomplete(stats)
    if incomplete and stats.get("batches_skipped_vram"):
        intro += ["", f"**Note:** this script was only partially reviewed — the GPU ran low "
                       f"on memory and {stats['batches_skipped_vram']} section(s) were skipped. "
                       "Re-run the review to finish the rest."]
    elif incomplete:
        if stats.get("post_processing_abort"):
            reason = "all entries were reviewed but final checks did not finish"
        elif stats.get("unreviewed_entries"):
            reason = f"{stats['unreviewed_entries']} entries were left unreviewed"
        else:
            reason = "the review stopped before all entries were checked"
        resume = ("Re-run to resume from its verified checkpoint."
                  if stats.get("resumable_checkpoint") else
                  "No resumable checkpoint was verified; re-run the review.")
        withheld = (" The script and audio were left unchanged."
                    if stats.get("publication_withheld") else "")
        intro += ["", f"**Note:** this script was only partially reviewed — {reason}. "
                      f"{resume}{withheld}"]

    lines = list(intro)
    if _has_partial_review_labels(failures):
        lines += ["", "Source-bound partial label edits were retained in unresolved sections. "
                       "The completed-section counts below exclude those partial edits."]
    if stats["total_changes"] == 0 and _has_partial_review_labels(failures):
        lines += ["", "No completed-section changes were reported during this pass."]
    elif stats["total_changes"] == 0:
        lines += ["", "No changes were reported during this pass."]
    else:
        lines += ["", "## What changed", ""]
        lines += _markdown_stats_table(stats)

        if highlights:
            hl_lines = _markdown_diff_highlights_lines(highlights)
            if hl_lines:
                lines += ["", "## Highlights", ""]
                lines += hl_lines

    heads_up = _markdown_heads_up_lines(stats)
    density_lines = _markdown_change_density_lines(stats)
    if heads_up or density_lines:
        lines += ["", "## Things to check", ""]
        lines += heads_up
        lines += _markdown_failed_sections_lines(failures)
        lines += density_lines

    lines = _insert_llm_summary(lines, len(intro), stats, incomplete=incomplete)

    try:
        save_review_report(path, "\n".join(lines) + "\n",
                           _get_deterministic_review_summary(stats, incomplete), incomplete)
    except OSError:
        return None
    return path


def terminate_windows_process_tree(proc_or_pid, force=False):
    """Dispatch Windows termination through the shared owner backend."""
    return terminate_owned_windows_process_tree(
        proc_or_pid, force=force, timeout=CANCEL_TERMINATE_GRACE_SECONDS)


def _send_signal_tree(proc_or_pid, sig) -> None:
    """Dispatch through the shared subprocess owner, retaining the task grace."""
    return send_subprocess_signal(
        proc_or_pid, sig, termination_grace=CANCEL_TERMINATE_GRACE_SECONDS)


def pause_resume_supported():
    """Pause is SIGSTOP/SIGCONT on the worker's process group, which Windows
    does not have. The one answer for the 501 below and for GET /api/config's
    `capabilities.pause_resume`, which the page reads to disable the Pause
    buttons instead of letting every click fail (issue #588)."""
    return sys.platform != "win32"


def _posix_signal(proc, signame):
    """Send a POSIX signal by name (e.g. "SIGSTOP") to the process's whole group.
    Raises 501 on Windows, where SIGSTOP/SIGCONT don't exist on the signal module
    — the name is resolved here, after the platform check, so callers never
    reference the constant directly and crash with AttributeError on Windows."""
    if not pause_resume_supported():
        raise HTTPException(status_code=501, detail="Pause/resume is not supported on Windows.")
    try:
        sig = getattr(signal, signame)
        _send_signal_tree(proc, sig)
    except AttributeError as error:
        raise HTTPException(status_code=400, detail=f"Invalid signal name: {signame}") from error
    except (ProcessLookupError, OSError) as e:
        raise HTTPException(status_code=400, detail=f"Signal failed: {e}") from e


def _pause_task(state_key: str, not_running_msg: str, starting_up_msg: str, log_label: str):
    """Pause a running subprocess task by sending SIGSTOP."""
    state = process_state[state_key]
    if not state["running"]:
        raise HTTPException(status_code=400, detail=not_running_msg)
    processes = list(state.get("processes") or ([state.get("process")] if state.get("process") else []))
    if not processes:
        raise HTTPException(status_code=503, detail=starting_up_msg)
    for proc in processes:
        _posix_signal(proc, "SIGSTOP")
    if not set_running_task_flag(state, "paused"):
        raise HTTPException(status_code=400, detail=not_running_msg)
    state["logs"].append(f"[PAUSED] {log_label} paused.")
    return {"status": "paused"}


def _resume_task(state_key: str, not_running_msg: str, log_label: str):
    """Resume a paused subprocess task by sending SIGCONT."""
    state = process_state[state_key]
    if not state["running"]:
        raise HTTPException(status_code=400, detail=not_running_msg)
    processes = list(state.get("processes") or ([state.get("process")] if state.get("process") else []))
    if not processes:
        raise HTTPException(status_code=400, detail="Process not available.")
    for proc in processes:
        _posix_signal(proc, "SIGCONT")
    state["paused"] = False
    state["logs"].append(f"[RESUMED] {log_label} resumed.")
    return {"status": "resumed"}
