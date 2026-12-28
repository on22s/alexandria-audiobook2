"""HuggingFace download utilities for built-in LoRA adapters."""
from json_depth import load_bounded
import logging
import os
import shutil
import tempfile
import time
from json_metadata import safe_load_json
from link_check import is_link_or_junction
from adapter_checkpoint_transaction import DEFAULT_LORA_PREVIEW, clear_lora_preview_cache, save_lora_preview_signature
from lora_evidence import get_lora_preview_generation
from utils import atomic_json_write as _atomic_json_write, file_lock

logger = logging.getLogger("AlexandriaUI")

BUILTIN_LORA_HF_REPO = "Finrandojin/Alexandria"

REQUIRED_ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "ref_sample.wav",
    "training_meta.json",
]
OPTIONAL_ADAPTER_FILES = [DEFAULT_LORA_PREVIEW]
_DOWNLOAD_MARKER = ".download_complete.json"

# In-memory manifest cache
_manifest_cache = None
_manifest_cache_key = None
_manifest_cache_time = 0
_MANIFEST_TTL = 3600  # 1 hour


def _is_safe_adapter_id(adapter_id):
    """Built-in adapter IDs are directory names, never paths."""
    return (isinstance(adapter_id, str) and bool(adapter_id)
            and adapter_id not in (".", "..")
            and os.path.basename(adapter_id) == adapter_id
            and "/" not in adapter_id and "\\" not in adapter_id)


def _normalize_manifest_entries(entries):
    """Return only entries safe for every backend and frontend consumer."""
    if not isinstance(entries, list):
        raise ValueError(f"manifest.json is not a list (got {type(entries).__name__})")
    normalized = []
    for item in entries:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not _is_safe_adapter_id(item["id"].strip())):
            logger.warning("Skipping malformed built-in LoRA manifest entry: %r", item)
            continue
        entry = dict(item)
        entry["id"] = entry["id"].strip()
        entry["name"] = str(entry.get("name") or entry["id"])
        for field in ("epochs", "sample_count"):
            if not isinstance(entry.get(field), (int, float)):
                entry[field] = None
        if not isinstance(entry.get("final_loss"), (int, float)):
            entry["final_loss"] = None
        normalized.append(entry)
    return normalized


def builtin_hf_name(adapter_id):
    """Map a local adapter id ('builtin_watson') to its HF subfolder ('watson').

    Single source for this mapping (also used by app.py's manifest lookup) so the
    downloader and the lookup can't drift. Prefix-only, so an id like
    'my_builtin_x' isn't mangled to 'my_x' the way str.replace would.
    """
    prefix = "builtin_"
    return adapter_id[len(prefix):] if adapter_id.startswith(prefix) else adapter_id


def get_builtin_manifest_entry(adapter_id, entries):
    """Return the catalog entry admitting this local built-in adapter ID."""
    if not _is_safe_adapter_id(adapter_id):
        return None
    hf_name = builtin_hf_name(adapter_id)
    return next((entry for entry in entries
                 if entry["id"] in (hf_name, adapter_id)), None)


def get_local_builtin_manifest(builtin_dir, *, record_diagnostics=True):
    """Read the locally published catalog without refreshing it."""
    local_path = os.path.join(builtin_dir, "manifest.json")
    return _normalize_manifest_entries(safe_load_json(
        local_path, default=[], record_diagnostics=record_diagnostics))


def fetch_builtin_manifest(builtin_dir, hf_repo=BUILTIN_LORA_HF_REPO):
    """Fetch manifest.json from HF repo, with local fallback and in-memory caching."""
    global _manifest_cache, _manifest_cache_key, _manifest_cache_time

    now = time.time()
    # Key the cache on the args — a call with a different repo/dir within the TTL
    # must not get the other one's manifest.
    cache_key = (hf_repo, builtin_dir)
    if (_manifest_cache is not None and _manifest_cache_key == cache_key
            and (now - _manifest_cache_time) < _MANIFEST_TTL):
        return _manifest_cache

    # Try remote
    try:
        from huggingface_hub import hf_hub_download
        # app-owned catalog repo; a pin would freeze updates.
        cached_path = hf_hub_download(repo_id=hf_repo, filename="manifest.json")  # nosec B615
        with open(cached_path, "r", encoding="utf-8") as f:
            entries = load_bounded(f)
        entries = _normalize_manifest_entries(entries)
        # Save local copy for offline fallback
        os.makedirs(builtin_dir, exist_ok=True)
        local_path = os.path.join(builtin_dir, "manifest.json")
        _atomic_json_write(entries, local_path, allow_nonatomic_fallback=False)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as e:
        logger.warning(f"Failed to fetch remote LoRA manifest, using local fallback: {e}")
        try:
            entries = get_local_builtin_manifest(builtin_dir)
        except ValueError as validation_error:
            logger.warning("Invalid local LoRA manifest: %s", validation_error)
            entries = []

    _manifest_cache = entries
    _manifest_cache_key = cache_key
    _manifest_cache_time = now
    return entries


def download_builtin_adapter(adapter_id, builtin_dir, hf_repo=BUILTIN_LORA_HF_REPO):
    """Download a built-in LoRA adapter from HF to builtin_dir/adapter_id/.

    Args:
        adapter_id: Local adapter ID (e.g. "builtin_watson")
        builtin_dir: Path to the builtin_lora directory
        hf_repo: HF repo ID

    Returns:
        Path to the adapter directory on disk.

    Raises:
        RuntimeError: If a required file fails to download.
    """
    if not _is_safe_adapter_id(adapter_id):
        raise ValueError("Invalid built-in adapter ID")
    manifest = fetch_builtin_manifest(builtin_dir, hf_repo=hf_repo)
    if get_builtin_manifest_entry(adapter_id, manifest) is None:
        raise ValueError(f"Unknown built-in adapter: {adapter_id}")
    from huggingface_hub import hf_hub_download

    # Strip builtin_ prefix to get HF subfolder name
    hf_name = builtin_hf_name(adapter_id)
    adapter_dir = os.path.join(builtin_dir, adapter_id)
    if is_link_or_junction(adapter_dir):
        raise ValueError("Cannot install files through a linked adapter directory")
    os.makedirs(adapter_dir, exist_ok=True)
    marker_path = os.path.join(adapter_dir, _DOWNLOAD_MARKER)
    publication_lock = os.path.join(builtin_dir, 'manifest.json')
    with file_lock(marker_path):
        recorded = safe_load_json(marker_path, default={}, raise_on_recursion=True)
        if not isinstance(recorded, dict):
            recorded = {}
        sizes = {}
        previews_cleared = False
        for filename in REQUIRED_ADAPTER_FILES + OPTIONAL_ADAPTER_FILES:
            local_path = os.path.join(adapter_dir, filename)
            if filename in REQUIRED_ADAPTER_FILES:
                expected_size = recorded.get(filename)
                if (isinstance(expected_size, int) and expected_size > 0
                        and os.path.isfile(local_path)
                        and os.path.getsize(local_path) == expected_size):
                    sizes[filename] = expected_size
                    continue
            else:
                # A render can finish between the first invalidation and the
                # last required replacement. Clear it before installing the
                # optional preview, sharing the renderer's publication lock.
                if previews_cleared:
                    with file_lock(publication_lock):
                        clear_lora_preview_cache(adapter_dir, warn=logger.warning)
                if not is_link_or_junction(local_path) and os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
                    continue
            staged_path = None
            try:
                # app-owned catalog repo; a pin would freeze updates.
                cached = hf_hub_download(  # nosec B615
                    repo_id=hf_repo, filename=f"{hf_name}/{filename}")
                descriptor, staged_path = tempfile.mkstemp(
                    prefix=f".{filename}.", suffix=".tmp", dir=adapter_dir)
                os.close(descriptor)
                shutil.copy2(cached, staged_path)
                size = os.path.getsize(staged_path)
                if size == 0:
                    raise OSError("downloaded file is empty")
                # Required files precede the optional preview. Invalidate before
                # the first replacement, even if a later repair step fails.
                if filename in REQUIRED_ADAPTER_FILES:
                    if not previews_cleared:
                        with file_lock(publication_lock):
                            clear_lora_preview_cache(adapter_dir, warn=logger.warning)
                        previews_cleared = True
                    os.replace(staged_path, local_path)
                    sizes[filename] = size
                else:
                    with file_lock(publication_lock):
                        os.replace(staged_path, local_path)
                        save_lora_preview_signature(local_path, get_lora_preview_generation(adapter_dir))
                staged_path = None
                logger.info(f"Downloaded {hf_name}/{filename} -> {local_path}")
            except Exception as e:
                if filename in REQUIRED_ADAPTER_FILES:
                    raise RuntimeError(
                        f"Failed to download {hf_name}/{filename} for {adapter_id}: {e}"
                    ) from e
                logger.warning(f"Optional file {hf_name}/{filename} not available: {e}")
            finally:
                if staged_path and os.path.exists(staged_path):
                    os.remove(staged_path)
        _atomic_json_write(sizes, marker_path, allow_nonatomic_fallback=False)

    return adapter_dir


def is_adapter_downloaded(adapter_id, builtin_dir, *, record_diagnostics=True):
    """Check if all required files exist for a built-in adapter."""
    if not _is_safe_adapter_id(adapter_id):
        return False
    adapter_dir = os.path.join(builtin_dir, adapter_id)
    marker = safe_load_json(os.path.join(adapter_dir, _DOWNLOAD_MARKER), default={},
                            record_diagnostics=record_diagnostics)
    return (
        os.path.isdir(adapter_dir)
        and isinstance(marker, dict)
        and all(
            isinstance(marker.get(f), int) and marker[f] > 0
            and os.path.isfile(os.path.join(adapter_dir, f))
            and os.path.getsize(os.path.join(adapter_dir, f)) == marker[f]
            for f in REQUIRED_ADAPTER_FILES
        )
    )
