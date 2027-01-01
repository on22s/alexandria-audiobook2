"""GPU telemetry helpers and cache shared by system status routes."""

import logging
import time
from config_settings import load_app_config
from device_utils import normalize_device
from gpu_stats import nvidia_smi_utilization
from core import CONFIG_PATH
from utils import rocm_smi_utilization as _rocm_smi_utilization, run_rocm_smi_json


logger = logging.getLogger("AlexandriaUI")


# --- System Helpers ---

def _get_torch():
    """Lazily import torch, returning None if it isn't installed."""
    try:
        import torch
        return torch
    except ImportError:
        return None


# GPU stats cache to avoid repeated torch imports and subprocess calls
_gpu_stats_cache = {"data": None, "timestamp": 0}


_GPU_STATS_CACHE_TTL = 5  # seconds


def _gpu_stats_via_rocm_smi():
    """VRAM/util from rocm-smi when torch can't see the GPU (e.g. a CUDA-only
    torch build on an AMD box). Returns the same dict shape as get_gpu_stats(),
    or None on any rocm-smi failure (missing binary, timeout, bad/empty JSON)."""
    data = run_rocm_smi_json(["--showmeminfo", "vram", "--showuse"],
                             rocm_smi_path="/opt/rocm/bin/rocm-smi", timeout=2)
    if not data:
        return None
    for card_data in data.values():
        if not isinstance(card_data, dict):
            continue
        total_b = card_data.get("VRAM Total Memory (B)")
        used_b = card_data.get("VRAM Total Used Memory (B)")
        if total_b is None:
            continue
        try:
            total = int(total_b) / 1e9
            used = int(used_b) / 1e9 if used_b is not None else 0.0
        except (ValueError, TypeError):
            continue
        if total <= 0:
            continue
        stats = {"allocated_gb": used, "reserved_gb": used, "total_gb": total,
                 "allocated_percent": used / total * 100,
                 "utilization_percent": _rocm_smi_utilization(card_data)}
        return stats
    return None


def _get_gpu_utilization(torch, properties):
    """Torch exposes both NVIDIA and ROCm devices through torch.cuda."""
    if not getattr(getattr(torch, 'version', None), 'hip', None):
        return nvidia_smi_utilization(timeout=2, device_properties=properties)
    try:
        data = run_rocm_smi_json(["--showuse"], rocm_smi_path="/opt/rocm/bin/rocm-smi", timeout=2)
        if data and len(data) == 1:
            card = next(iter(data.values()))
            if isinstance(card, dict):
                return _rocm_smi_utilization(card)
    except Exception as e:
        logger.debug(f"Could not get GPU utilization via rocm-smi: {e}")
    return None


def get_gpu_stats():
    """Get current GPU memory and utilization stats with caching."""
    global _gpu_stats_cache
    now = time.time()
    try:
        configured = normalize_device((load_app_config(CONFIG_PATH).get("tts") or {}).get("device", "auto"))
    except (TypeError, ValueError) as error:
        logger.warning("GPU statistics unavailable for configured device: %s", error)
        return None
    if configured in ("cpu", "mps"):
        return None

    torch = _get_torch()
    cuda_available = torch is not None and torch.cuda.is_available()
    device = None
    if cuda_available:
        try:
            device = int(configured.split(":", 1)[1]) if configured.startswith("cuda:") else torch.cuda.current_device()
        except Exception as error:
            logger.debug("Could not resolve GPU statistics device: %s", error)
            return None
    cache_device = (configured, device)

    # Return cached stats if still fresh
    cached = _gpu_stats_cache
    cached_timestamp = cached.get("timestamp")
    if (cached.get("device") == cache_device and
            isinstance(cached_timestamp, (int, float)) and
            (now - cached_timestamp) < _GPU_STATS_CACHE_TTL):
        return cached["data"]

    if not cuda_available:
        # torch can't see the GPU (e.g. a CUDA-only build on an AMD box) —
        # fall back to rocm-smi so AMD GPUs are still detected.
        stats = _gpu_stats_via_rocm_smi() if configured in ("auto", "cuda") else None
        if stats is None:
            logger.debug("GPU stats: No GPU available (torch + rocm-smi both failed)")
        _gpu_stats_cache = {"data": stats, "timestamp": now, "device": cache_device}
        return stats

    stats = {}
    try:
        # Memory stats (works for both NVIDIA and AMD ROCm)
        allocated = torch.cuda.memory_allocated(device) / 1e9  # GB
        reserved = torch.cuda.memory_reserved(device) / 1e9    # GB
        properties = torch.cuda.get_device_properties(device)
        total = properties.total_memory / 1e9  # GB

        if total <= 0:
            logger.warning("GPU stats: Total memory reported as 0, skipping utilization check")
            _gpu_stats_cache = {"data": None, "timestamp": now, "device": cache_device}
            return None

        stats['allocated_gb'] = allocated
        stats['reserved_gb'] = reserved
        stats['total_gb'] = total
        stats['allocated_percent'] = allocated / total * 100
        stats['device_index'] = device
        stats['name'] = torch.cuda.get_device_name(device)
    except Exception as e:
        logger.debug(f"Could not get GPU memory stats: {e}")
        _gpu_stats_cache = {"data": None, "timestamp": now, "device": cache_device}
        return None

    # An unavailable utilization probe must leave the memory readings intact.
    stats['utilization_percent'] = _get_gpu_utilization(torch, properties)

    # Cache the result
    _gpu_stats_cache = {"data": stats, "timestamp": now, "device": cache_device}
    return stats
