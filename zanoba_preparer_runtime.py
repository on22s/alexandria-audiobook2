#!/usr/bin/env python3
"""
Alexandria Master Preparer - ROCm Compatible Version
Handles CUDA/ROCm version mismatches gracefully
"""

# Suppress known noisy warnings before any other imports
import warnings
warnings.filterwarnings("ignore", message="(?s).*torchcodec is not installed correctly.*")
warnings.filterwarnings("ignore", message=".*expandable_segments not supported.*")
warnings.filterwarnings("ignore", message=".*Flash Efficient attention.*")
warnings.filterwarnings("ignore", message=".*Mem Efficient attention.*")

import os
import sys

from gpu_stats import run_rocm_smi_json, system_has_gpu, rocm_smi_utilization

_gpu_mismatch_warned = False


def resolve_cuda_device(torch_module):
    """Return "cuda" if torch can use the GPU, else "cpu" - warning once per
    process if a GPU is physically present but torch can't see it (wrong-build
    install), rather than silently looking identical to "no GPU at all".
    Only warns once since this gets called once per pipeline phase/feature,
    not in a hot per-chunk loop - repeating the same warning per phase would
    just be noise once the first one has already told the user what's wrong.
    """
    global _gpu_mismatch_warned
    if torch_module.cuda.is_available():
        return "cuda"
    if not _gpu_mismatch_warned:
        has_gpu, vendor = system_has_gpu()
        if has_gpu:
            _gpu_mismatch_warned = True
            logger.warning(
                f"{vendor} GPU detected on this system, but torch can't see it "
                f"(torch.cuda.is_available() is False) - falling back to CPU, "
                f"which will be dramatically slower. This usually means torch "
                f"got installed as the wrong build for this GPU."
            )
    return "cpu"

_GPU_BACKEND_LIBS = (
    "libggml-hip.so", "ggml-hip.dll",
    "libggml-cuda.so", "ggml-cuda.dll",
    "libggml-metal.dylib",
    "libggml-vulkan.so", "ggml-vulkan.dll",
)


def _llama_supports_gpu_offload(llama_cpp_mod) -> bool:
    """True when the installed llama_cpp build can offload layers to a GPU.

    Look at the library files first. The call starts the HIP or CUDA runtime,
    also in the ASR process, where only PyTorch must use the card. It also says
    False for a GPU build that cannot see the card right now.
    """
    mod_file = getattr(llama_cpp_mod, "__file__", None)
    if mod_file:
        lib_dir = os.path.join(os.path.dirname(mod_file), "lib")
        if any(os.path.exists(os.path.join(lib_dir, name)) for name in _GPU_BACKEND_LIBS):
            return True
    checker = getattr(llama_cpp_mod, "llama_supports_gpu_offload", None)
    return bool(checker()) if callable(checker) else False


# Force llama_cpp to load first to ensure system ROCm libs are prioritized over torch's bundled ones.
# Do NOT defer this import — llama_cpp's ggml_cuda_init() must bind to the system HIP libs before
# torch's bundled copies get loaded, otherwise ROCm detection fails at runtime.
Llama = None
_LLAMA_CPP_LOAD_ERROR: str | None = None
try:
    import llama_cpp as _llama_cpp_mod
    if not _llama_supports_gpu_offload(_llama_cpp_mod):
        _has_gpu, _gpu_vendor = system_has_gpu()
        if _has_gpu:
            # Only warn when there's actually a GPU to offload to - this used to
            # fire unconditionally, which would also warn on a genuinely
            # GPU-less dev/test machine where a CPU-only build is correct, not
            # a problem.
            import warnings
            _gpu_label = _gpu_vendor or "this GPU"
            warnings.warn(
                "\n\n*** llama-cpp-python is a CPU-only build — GPU acceleration disabled! ***\n"
                f"Rebuild llama-cpp-python with GPU support ({_gpu_label}) in this environment.\n"
                "Annotation will run ~9x slower than expected.\n",
                RuntimeWarning, stacklevel=2
            )
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except (ImportError, OSError, RuntimeError, AttributeError) as _llama_err:
    # ctypes raises AttributeError when a library lacks a function of this version.
    Llama = None
    LLAMA_CPP_AVAILABLE = False
    if not (isinstance(_llama_err, ModuleNotFoundError) and _llama_err.name == "llama_cpp"):
        _LLAMA_CPP_LOAD_ERROR = f"{type(_llama_err).__name__}: {_llama_err}"

script_dir = os.path.dirname(os.path.abspath(__file__))

# ROCm environment fixes
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["GPU_MAX_HW_QUEUES"] = "2"
# Transformers 5 otherwise downloads compiled code for a model on a GPU, and fails offline.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import gc
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

sys.path.append(os.path.join(script_dir, "app"))
from whisper_cpp_runtime import get_whisper_cpp_runtime

# Deferred imports to avoid HIP/CUDA context contamination between phases
torch = None
librosa = None

def _lazy_import_torch():
    global torch
    if torch is None:
        import torch as t
        torch = t
    return torch

def _lazy_import_librosa():
    global librosa
    if librosa is None:
        import librosa as l
        librosa = l
    return librosa

def _lazy_import_intervaltree():
    global IntervalTree, Interval
    if "IntervalTree" not in globals():
        from intervaltree import IntervalTree as IT, Interval as I
        IntervalTree = IT
        Interval = I
    return IntervalTree, Interval


logger = logging.getLogger("alexandria")


def ensure_preparer_logging():
    """Configure CLI logging once, preserving handlers owned by other callers."""
    for handler in logger.handlers:
        if getattr(handler, '_alexandria_preparer_file', False):
            return handler.baseFilename

    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"alexandria_preparer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    handlers = []
    try:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        handlers.append(fh)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter('[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] %(message)s'))
        fh._alexandria_preparer_file = True

        ch = logging.StreamHandler()
        handlers.append(ch)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    except Exception:
        for handler in handlers:
            handler.close()
        raise

    logger.setLevel(logging.DEBUG)
    for handler in handlers:
        logger.addHandler(handler)
    return fh.baseFilename


# Progress tracker
class ProgressTracker:
    def __init__(self):
        self.steps = []
        self.current_step = 0

    def add_step(self, name):
        self.steps.append(name)

    def start(self, step_name):
        if step_name not in self.steps:
            self.steps.insert(min(self.current_step + 1, len(self.steps)), step_name)
        self.current_step = self.steps.index(step_name)
        progress = f"[{self.current_step + 1}/{len(self.steps)}]"
        logger.info(f"▶ {progress} {step_name}...")

    def complete(self):
        logger.info(f"✓ Step {self.current_step + 1}/{len(self.steps)} completed")

progress = ProgressTracker()
progress.add_step("Validate inputs")
progress.add_step("Load audio")
progress.add_step("Transcribe audio")
progress.add_step("Annotate chunks")
progress.add_step("Create output dataset")


def log_torch_info():
    t = _lazy_import_torch()
    logger.info(f"PyTorch version: {t.__version__}")

# Check available ASR options
WHISPERX_AVAILABLE = False
if TYPE_CHECKING:
    TRANSFORMERS_WHISPER_AVAILABLE: bool
    pipeline: Any
_MODEL_REVISIONS = json.loads(
    (Path(script_dir) / "app" / "model_revisions.json").read_text(encoding="utf-8")
)
WAV2VEC2_MODEL_REVISION = _MODEL_REVISIONS["facebook/wav2vec2-large-960h"]
DIARIZATION_MODEL_REVISION = _MODEL_REVISIONS["pyannote/speaker-diarization-community-1"]

_whisper_runtime = get_whisper_cpp_runtime(script_dir)
WHISPER_CPP_BIN = _whisper_runtime['binary']
WHISPER_CPP_MODEL = _whisper_runtime['model']
WHISPER_CPP_AVAILABLE = _whisper_runtime['available']
if WHISPER_CPP_AVAILABLE:
    logger.info("✓ whisper.cpp available")
else:
    logger.debug(
        f"whisper.cpp unavailable (binary={WHISPER_CPP_BIN}, "
        f"model={WHISPER_CPP_MODEL})")

_WHISPERX_LOAD_ERROR: str | None = None
try:
    from whisperx import asr as whisperx_asr
    from whisperx import alignment as whisperx_alignment
    WHISPERX_AVAILABLE = True
    logger.info("✓ WhisperX-ROCm available")
except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
    WHISPERX_AVAILABLE = False
    whisperx_asr = None
    whisperx_alignment = None
    if isinstance(e, ModuleNotFoundError) and e.name == "whisperx":
        logger.debug(f"WhisperX not available: {e}")
    else:
        _WHISPERX_LOAD_ERROR = f"{type(e).__name__}: {e}"
        logger.warning(
            f"WhisperX failed to load ({_WHISPERX_LOAD_ERROR}); "
            "continuing without WhisperX"
        )

try:
    from intervaltree import IntervalTree, Interval
    INTERVALTREE_AVAILABLE = True
    logger.info("✓ intervaltree available")
except ImportError as e:
    INTERVALTREE_AVAILABLE = False
    logger.debug(f"intervaltree not available: {e}")

def _load_transformers_probe():
    """Import the real Transformers probe on first availability check."""
    # AFTER-PY310: use lazy import (3.15)
    import _preparer_transformers_probe
    return _preparer_transformers_probe


def _is_transformers_whisper_available() -> bool:
    """Return Transformers availability, honoring overrides in this module's globals."""
    if "TRANSFORMERS_WHISPER_AVAILABLE" in globals():
        return bool(globals()["TRANSFORMERS_WHISPER_AVAILABLE"])
    return bool(_load_transformers_probe().TRANSFORMERS_WHISPER_AVAILABLE)


def __getattr__(name: str):
    if name == "TRANSFORMERS_WHISPER_AVAILABLE":
        return bool(_load_transformers_probe().TRANSFORMERS_WHISPER_AVAILABLE)
    if name == "pipeline":
        probe = _load_transformers_probe()
        if probe.HAS_PIPELINE:
            return probe.pipeline
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), "TRANSFORMERS_WHISPER_AVAILABLE", "pipeline"})


if LLAMA_CPP_AVAILABLE:
    logger.info("✓ llama-cpp-python available")
elif _LLAMA_CPP_LOAD_ERROR:
    logger.warning(
        f"llama-cpp-python failed to load ({_LLAMA_CPP_LOAD_ERROR}); "
        "ASR phase remains available"
    )
else:
    logger.info("llama-cpp-python unavailable; ASR phase remains available")

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("whisperx").setLevel(logging.ERROR)

def clear_vram():
    """Clear GPU memory and sync."""
    gc.collect()
    t = _lazy_import_torch()
    if t.cuda.is_available():
        t.cuda.empty_cache()
        t.cuda.synchronize()
        # Note: GPU cache clearing is logged silently to reduce spam

def get_gpu_stats():
    """Get current GPU memory and utilization stats."""
    t = _lazy_import_torch()
    if not t.cuda.is_available():
        return None

    stats = {}
    try:
        # Memory stats (works for both NVIDIA and AMD ROCm)
        allocated = t.cuda.memory_allocated() / 1e9  # GB
        reserved = t.cuda.memory_reserved() / 1e9    # GB
        total = t.cuda.get_device_properties(0).total_memory / 1e9  # GB

        stats['allocated_gb'] = allocated
        stats['reserved_gb'] = reserved
        stats['total_gb'] = total
        stats['allocated_percent'] = (allocated / total * 100) if total > 0 else 0
    except Exception as e:
        logger.debug(f"Could not get GPU memory stats: {e}")
        return None

    # Utilization via rocm-smi is a separate, independent try - an odd/
    # unparseable value here (a driver returning something other than a
    # clean "N/A" or float) used to fall into the same except as the memory
    # stats above and discard them too, when the memory stats had already
    # been computed successfully and only utilization needs to degrade.
    stats['utilization_percent'] = None
    try:
        data = run_rocm_smi_json(["--showuse"], rocm_smi_path="/opt/rocm/bin/rocm-smi")
        if data:
            # rocm-smi format: {"card0": {"GPU use (%)": "value"}} - key name
            # varies by rocm-smi version, hence the shared helper.
            for card_data in data.values():
                if not isinstance(card_data, dict):
                    continue
                stats['utilization_percent'] = rocm_smi_utilization(card_data)
                break  # Just get first GPU
        else:
            logger.debug("rocm-smi unavailable or returned no parseable JSON")
    except Exception as e:
        logger.debug(f"Could not get GPU utilization via rocm-smi: {e}")

    return stats

def log_gpu_stats(label=""):
    """Log GPU memory and utilization statistics."""
    stats = get_gpu_stats()
    if not stats:
        return

    label_str = f" ({label})" if label else ""
    logger.info(f"GPU Usage{label_str}:")
    logger.info(f"  ├─ Memory: {stats['allocated_gb']:.2f}GB / {stats['total_gb']:.2f}GB ({stats['allocated_percent']:.1f}%)")
    if stats.get('utilization_percent') is not None:
        logger.info(f"  └─ Utilization: {stats['utilization_percent']:.1f}%")
    else:
        logger.info(f"  └─ Utilization: (rocm-smi unavailable)")

def format_duration(seconds):
    """Format seconds as Xh Ym Zs (or smaller unit when applicable)."""
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    mins = (seconds % 3600) // 60
    secs = seconds % 60
    if hours > 0:
        return f"{hours}h {mins}m"
    elif mins > 0:
        return f"{mins}m {secs}s"
    else:
        return f"{secs}s"
