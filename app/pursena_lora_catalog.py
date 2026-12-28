"""LoRA catalog reads, safe file I/O, dataset paths, reference scans, and audio publication."""

import contextlib
import errno
import logging
import lzma
import ntpath
import os
import re
import stat
import zipfile
import zlib

from json_depth import load_bounded
from book_state_transaction import ensure_book_state, ensure_saved_book_state
from urllib.parse import quote
from fastapi import HTTPException
from link_check import is_link_or_junction
from voice_storage import _lock_voice_library, translate_book_storage_errors
from archive_utils import validate_zip_members
from adapter_checkpoint_transaction import save_lora_preview_signature
from adapter_publication import (
    get_adapter_publication_owner,
    get_adapter_publication_recovery_command,
)
from adapter_naming_transaction import lock_adapter_naming
from core import (
    AppError,
    BUILTIN_LORA_DIR,
    LORA_DATASETS_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    SCRIPTS_DIR,
    VOICE_CONFIG_PATH,
    VOICE_LIBRARY_PATH,
    _load_builtin_lora_manifest,
    _load_manifest,
    _require_safe_filename,
    _safe_subpath,
)
from utils import file_lock
from lora_evidence import get_lora_preview_generation
from voicelab_language import resolve_adapter_language, resolve_dataset_language
from voice_manifest import (
    get_adapter_identity_ids_locked,
    get_adapter_identity_read_recovery_command,
    get_resolved_adapter_manifest_rows_locked,
    get_resolved_adapter_path_locked,
    validate_adapter_name,
)

from config_settings import load_app_config, load_app_config_result
_DEFAULT_LOAD_APP_CONFIG = load_app_config


logger = logging.getLogger("AlexandriaUI")


def _require_cli_publication_recovered(models_dir, ignore_checkpoint_journal=None):
    command = get_adapter_publication_recovery_command(models_dir, ignore_checkpoint_journal)
    if command:
        raise HTTPException(status_code=409, detail=
                            f"CLI adapter publication recovery is required: run {command}")


def _run_lora_catalog_read(operation):
    try:
        return operation()
    except (OSError, RecursionError) as error:
        raise ValueError("Adapter catalog could not be read") from error


def _read_lora_catalog_http(operation):
    try:
        return _run_lora_catalog_read(operation)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _get_lora_models_manifest_locked(models_dir, manifest_path):
    return _read_lora_catalog_http(
        lambda: get_resolved_adapter_manifest_rows_locked(models_dir, _load_manifest(manifest_path))
    )


def _open_regular_fd(path: str, flags: int) -> int:
    if is_link_or_junction(path):
        raise OSError(errno.ELOOP, "File must not be a symlink or junction")
    open_flags = flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, open_flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("Path is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_regular_text_file(path: str, encoding: str = "utf-8"):
    return open(path, "r", encoding=encoding, opener=_open_regular_fd)


def _load_lora_app_config_http(path: str) -> dict:
    def _read():
        try:
            if load_app_config is _DEFAULT_LOAD_APP_CONFIG:
                result = load_app_config_result(path)
                if result.read_error is not None or any(
                    warning.field == "$" for warning in result.warnings
                ):
                    raise ValueError("Application configuration could not be read")
            return load_app_config(path)
        except RecursionError as error:
            raise ValueError("Application configuration could not be read") from error
    return _read_lora_catalog_http(_read)


def _load_regular_json(path: str):
    """Read one stored JSON file; every reader here refuses the same damaged files.

    Python 3.14 parses JSON that is too deep for the code that later walks or returns it.
    """
    with _open_regular_text_file(path) as handle:
        return load_bounded(handle)


def _is_stored_path_name(value) -> bool:
    """Say whether a stored value can be part of a path at all; its location is checked apart."""
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
        os.fsencode(value)
    except UnicodeEncodeError:
        return False
    return True


def _is_regular_non_symlink(path: str) -> bool:
    if is_link_or_junction(path):
        return False
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def _resolve_adapter_language_safe(adapter_dir, entry):
    meta_path = os.path.join(adapter_dir, "training_meta.json")
    if os.path.lexists(meta_path) and not _is_regular_non_symlink(meta_path):
        return resolve_adapter_language(os.devnull, entry)
    try:
        return resolve_adapter_language(adapter_dir, entry)
    except RecursionError:
        return resolve_adapter_language(os.devnull, entry)


def _require_adapter_identity_read_recovered(models_dir):
    command = get_adapter_identity_read_recovery_command(models_dir)
    if command:
        raise HTTPException(status_code=409, detail='Adapter publication recovery is required: ' + command)


def _get_user_adapter_path_locked(models_dir, adapter_id):
    """Resolve one historical ID; caller holds shared publication admission."""
    try:
        validate_adapter_name(adapter_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail='Invalid adapter ID') from error
    if get_adapter_publication_owner(models_dir):
        _require_cli_publication_recovered(models_dir)
    path = _safe_subpath(models_dir, adapter_id)
    try:
        path = _run_lora_catalog_read(lambda: get_resolved_adapter_path_locked(path))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return _safe_subpath(models_dir, os.path.basename(path))


def get_lora_adapter_location_locked(adapter_id, is_builtin, models_dir=None):
    """Return one admitted bundle path and encoded URL prefix; user root is locked."""
    root = BUILTIN_LORA_DIR if is_builtin else (models_dir or LORA_MODELS_DIR)
    path = (_safe_subpath(root, adapter_id) if is_builtin
            else _get_user_adapter_path_locked(root, adapter_id))
    namespace = "builtin_lora" if is_builtin else "lora_models"
    return path, "/" + namespace + "/" + quote(os.path.basename(path), safe="")


def _get_lora_serving_entry(adapter_id):
    builtin = _load_builtin_lora_manifest()
    entry = next((row for row in builtin if isinstance(row, dict) and row.get('id') == adapter_id), None)
    if entry:
        return entry, get_lora_adapter_location_locked(adapter_id, True)[0]
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_cli_publication_recovered(LORA_MODELS_DIR)
        path, _ = get_lora_adapter_location_locked(adapter_id, False)
        current_id = os.path.basename(path)
        entry = next((row for row in _get_lora_models_manifest_locked(LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
                      if row.get('id') == current_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail='Adapter not found')
        if not os.path.isdir(path):
            raise HTTPException(status_code=404, detail='Adapter files not found')
        return entry, path


LORA_TEST_AUDIO_KEEP = 20


def apply_lora_test_retention(adapter_dir, adapter_ids, newest):
    """Keep recent generated auditions, leaving unrelated assets and symlinks."""
    prefixes = tuple("test_" + identity + "_" for identity in adapter_ids)
    def is_generated(filename):
        return any(filename.startswith(prefix) and
                   re.fullmatch(r"[0-9]+(?:_[0-9a-f]{32})?\.wav", filename[len(prefix):])
                   for prefix in prefixes)
    if not is_generated(newest):
        return
    candidates = []
    with os.scandir(adapter_dir) as entries:
        for entry in entries:
            if not is_generated(entry.name):
                continue
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and entry.name != newest:
                candidates.append((info.st_mtime_ns, entry.name, entry.path))
    candidates.sort(reverse=True)
    for _, _, path in candidates[LORA_TEST_AUDIO_KEEP - 1:]:
        os.remove(path)


def apply_lora_audio_publication(adapter_id, is_builtin, staged, filename, preview_generation=None):
    """Publish outside-root staged audio to the current bundle under admission."""
    root = BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR
    with file_lock(os.path.join(root, 'manifest.json')):
        _require_cli_publication_recovered(root)
        path, url_prefix = get_lora_adapter_location_locked(adapter_id, is_builtin)
        if not os.path.isdir(path):
            raise HTTPException(status_code=404, detail='Adapter files not found')
        target = os.path.join(path, filename)
        if preview_generation is not None:
            # CLI promotion shares this lock. Resolve any rename first, then
            # reject a render whose checkpoint has since been replaced.
            _read_lora_catalog_http(lambda: get_lora_preview_generation(path, preview_generation))
        os.replace(staged, target)
        if preview_generation is not None:
            save_lora_preview_signature(target, preview_generation)
        identities = ([adapter_id] if is_builtin else get_adapter_identity_ids_locked(root, adapter_id))
        try:
            apply_lora_test_retention(path, identities, filename)
        except OSError as error:
            logger.warning("LoRA audio published; retention cleanup failed for %s: %s", path, error)
        return url_prefix + '/' + quote(filename, safe='')


def _safe_extractall(zf: "zipfile.ZipFile", dest_dir: str) -> None:
    """zipfile.extractall, but reject members that would escape dest_dir
    (Zip-Slip path traversal via '../' entries or absolute paths)."""
    try:
        validate_zip_members(zf, dest_dir)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    zf.extractall(dest_dir)


def _extract_lora_dataset_archive(archive_path, dataset_dir):
    """Perform potentially multi-gigabyte extraction outside the event loop."""
    os.makedirs(dataset_dir, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            _safe_extractall(archive, dataset_dir)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, zlib.error, lzma.LZMAError, RuntimeError) as error:
        raise ValueError("Invalid or corrupted ZIP archive") from error
    except OSError as error:
        if error.errno is not None:  # a disk or permission fault, not the archive
            raise
        raise ValueError("Invalid or corrupted ZIP archive") from error  # damaged bzip2 data


def get_lora_datasets():
    """Read the complete dataset list in one filesystem worker."""
    datasets = []
    if not os.path.isdir(LORA_DATASETS_DIR):
        return datasets

    for name in sorted(os.listdir(LORA_DATASETS_DIR)):
        if name.startswith("."):
            continue
        dataset_dir = os.path.join(LORA_DATASETS_DIR, name)
        if not os.path.isdir(dataset_dir):
            continue
        metadata_path = os.path.join(dataset_dir, "metadata.jsonl")
        sample_count = 0
        metadata_is_link = is_link_or_junction(metadata_path)
        try:
            if not metadata_is_link:
                with _open_regular_text_file(metadata_path, encoding="utf-8") as f:
                    count = 0
                    for line in f:
                        if line.strip():
                            count += 1
                    sample_count = count
        except (OSError, ValueError):
            # Missing, vanished mid-listing, symlink, non-regular, or unreadable metadata.
            sample_count = 0
        if metadata_is_link:
            language_fields = {}
        else:
            try:
                language_fields = _get_dataset_language_fields(dataset_dir)
            except (OSError, ValueError, TypeError):
                language_fields = {}  # unreadable metadata; training reports the line
        datasets.append({"dataset_id": name, "sample_count": sample_count, **language_fields})
    return datasets


def _get_dataset_language_fields(source) -> dict:
    """What the Training tab shows about a dataset's language."""
    resolution = resolve_dataset_language(source)
    return {"language": resolution.dataset_language, "training_language": resolution.training_language,
            "language_source": resolution.source, "language_reason": resolution.reason,
            "language_candidates": list(resolution.candidates)}


def get_lora_dataset_path(dataset_id):
    """Dataset consumers cannot target private publication or lock directories."""
    dataset_dir = _safe_subpath(LORA_DATASETS_DIR, dataset_id)
    relative = os.path.relpath(dataset_dir, os.path.realpath(LORA_DATASETS_DIR))
    if relative.split(os.sep)[0].startswith("."):
        raise HTTPException(status_code=400, detail="Invalid dataset name")
    return dataset_dir


def _get_lora_delete_target(dataset_id: str) -> str:
    """Resolve and validate a LoRA dataset directory for deletion without following links."""
    if (
        not isinstance(dataset_id, str)
        or not dataset_id
        or "\x00" in dataset_id
        or "/" in dataset_id
        or "\\" in dataset_id
        or dataset_id.lstrip().startswith(".")
        or os.path.isabs(dataset_id)
        or ntpath.splitdrive(dataset_id)[0]
    ):
        _require_safe_filename("", "Invalid dataset name")
    base_real = os.path.realpath(LORA_DATASETS_DIR)
    raw_dir = os.path.normpath(os.path.join(base_real, dataset_id))
    if raw_dir == base_real or os.path.islink(raw_dir) or is_link_or_junction(raw_dir):
        _require_safe_filename("", "Invalid dataset name")
    dataset_dir = get_lora_dataset_path(dataset_id)
    relative = os.path.relpath(dataset_dir, base_real)
    parts = relative.split(os.sep)
    if (
        len(parts) != 1
        or parts[0].lstrip().startswith(".")
        or os.path.normcase(parts[0]) != os.path.normcase(dataset_id)
    ):
        _require_safe_filename("", "Invalid dataset name")
    return dataset_dir


@contextlib.contextmanager
def ensure_lora_reference_snapshot():
    """Hold book/library admissions and config locks through adapter deletion."""
    data_dir = os.path.dirname(VOICE_CONFIG_PATH)
    with contextlib.ExitStack() as locks:
        with translate_book_storage_errors():
            locks.enter_context(ensure_book_state(data_dir))
            locks.enter_context(_lock_voice_library(VOICE_LIBRARY_PATH))
            locks.enter_context(ensure_saved_book_state(data_dir, SCRIPTS_DIR))
        paths = [VOICE_LIBRARY_PATH, VOICE_CONFIG_PATH]
        try:
            names = sorted(os.listdir(SCRIPTS_DIR))
        except OSError as error:
            logger.exception("Could not list saved books for LoRA adapter references in %s", SCRIPTS_DIR)
            raise AppError(409, "Could not check LoRA adapter references. Check the server log and try again.",
                           key="error.voice.lora_references_unavailable") from error
        paths.extend(os.path.join(SCRIPTS_DIR, name) for name in names
                     if name.endswith('.voice_config.json'))
        documents = {}
        for path in paths:
            if path != VOICE_LIBRARY_PATH:
                with translate_book_storage_errors():
                    locks.enter_context(file_lock(path))
            try:
                if os.path.islink(path):
                    raise ValueError('Reference file must not be a symlink')
                value = _load_regular_json(path)
                if not isinstance(value, dict):
                    raise ValueError('Reference file must contain an object')
                if path == VOICE_LIBRARY_PATH and not isinstance(value.get('favorites', []), list):
                    raise ValueError('Voice-library favorites must contain a list')
                documents[path] = value
            except FileNotFoundError:
                continue
            except (ValueError, OSError, RecursionError) as error:
                logger.exception("Could not check LoRA adapter references in %s", path)
                raise AppError(409, "Could not check LoRA adapter references. Check the server log and try again.",
                               key="error.voice.lora_references_unavailable") from error
        yield documents


def get_lora_reference_sources(documents, identities):
    """Find stored current/historical IDs, including nested versions and casts."""
    identities = {os.path.normcase(identity) for identity in identities}

    def is_referenced(value):
        if isinstance(value, dict):
            if value.get('type') != 'builtin_lora':
                identity = value.get('adapter_id')
                if isinstance(identity, str) and os.path.normcase(identity) in identities:
                    return True
                path = value.get('adapter_path')
                if isinstance(path, str):
                    components = path.replace('\\', '/').split('/')
                    if len(components) >= 2 and components[-2] == 'lora_models' and os.path.normcase(components[-1]) in identities:
                        return True
            return any(is_referenced(child) for child in value.values())
        if isinstance(value, list):
            return any(is_referenced(child) for child in value)
        return False

    sources = []
    for path, value in documents.items():
        favorites = value.get('favorites', []) if path == VOICE_LIBRARY_PATH else []
        if (is_referenced(value) or any(isinstance(identity, str) and
                os.path.normcase(identity) in identities for identity in favorites)):
            sources.append(os.path.basename(path))
    return sources
