"""Tiny, dependency-free device-resolution helpers shared between app/tts.py
(the FastAPI server's TTSEngine) and app/train_lora.py (an independent
subprocess that runs in a separate ROCm-enabled venv without app/env's other
dependencies). torch is imported lazily inside each function - never at
module level - so this file can be imported by either environment regardless
of whether torch is installed there yet.
"""
import os
import re
import sys

# Canonical implementation lives in gpu_stats.py at the repo root, shared
# with the standalone alexandria_*.py scripts the same way app/utils.py
# re-exports run_rocm_smi_json from there - this file is imported by
# train_lora.py running under a *different* venv/cwd (the ROCm interpreter,
# possibly invoked from a sibling repo's cwd), so the path is resolved from
# __file__, not cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_stats import system_has_gpu, is_oom_failure, is_allocation_failure  # noqa: F401


def is_numbered_cuda_device(device):
    """True for 'cuda:N'. N has ASCII digits only, because isdigit() also accepts '²'.

    Three digits hold every index that torch can represent (0 to 127) and keep
    int() far from its limit on long numbers. Leading zeros ('cuda:01', 'cuda:00')
    are rejected because PyTorch rejects them (#4654).
    """
    return re.fullmatch(r"cuda:(?:0|[1-9][0-9]{0,2})", device) is not None


def normalize_device(device_str, allow_auto=True):
    """Return the canonical PyTorch device name for accepted user syntax."""
    value = str(device_str or "auto").strip().lower()
    if value in ("rocm", "hip"):
        return "cuda"
    if value == "auto" and allow_auto:
        return value
    if value in ("cpu", "cuda", "mps"):
        return value
    if is_numbered_cuda_device(value):
        return value
    allowed = "auto, cpu, cuda, cuda:N, mps, rocm, or hip"
    raise ValueError(f"Unsupported device '{device_str}'; expected {allowed}")


def get_cuda_device_index(device):
    """Map a normalized CUDA device name to its integer index.

    'cuda' -> 0 (the default device), 'cuda:N' -> N. The runtime preflight and
    the Voice Lab probe both use this one parser, so an explicit cuda:N cannot
    be read as cuda:0 in one place and as N in another.
    """
    value = str(device).strip().lower()
    return int(value.split(':')[1]) if ':' in value else 0


def get_available_gpu_device(torch):
    """Read the supported Torch GPU backend, without loading a model."""
    if torch is None:
        return None
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return None


def get_loaded_torch_device_observation():
    """Probe an already imported runtime; metadata reads never import Torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"state": "runtime_not_loaded", "gpu_backend": None}
    try:
        return {"state": "observed", "gpu_backend": get_available_gpu_device(torch)}
    except (AttributeError, ImportError, OSError, RuntimeError):
        return {"state": "unavailable", "gpu_backend": None}


def get_loaded_torch_memory_observation(device):
    """Observe allocator counters without importing Torch or equating memory domains."""
    torch = sys.modules.get('torch')
    kind = ('apple_unified' if device == 'mps' else 'cpu' if device == 'cpu'
            else 'rocm_vram' if str(device).startswith('cuda') and getattr(getattr(torch, 'version', None), 'hip', None)
            else 'cuda_vram' if str(device).startswith('cuda') else 'unknown')
    metrics = {}
    def observe(name, callback):
        try:
            value = callback()
            metrics[name] = value if type(value) is int and value >= 0 else None
        except Exception:
            metrics[name] = None
    if kind in ('cuda_vram', 'rocm_vram'):
        observe('allocated_bytes', lambda: torch.cuda.memory_allocated(device))
        observe('reserved_bytes', lambda: torch.cuda.memory_reserved(device))
        observe('driver_free_bytes', lambda: torch.cuda.mem_get_info(device)[0])
        observe('driver_total_bytes', lambda: torch.cuda.mem_get_info(device)[1])
    elif kind == 'apple_unified':
        observe('allocated_bytes', lambda: torch.mps.current_allocated_memory())
        observe('driver_allocated_bytes', lambda: torch.mps.driver_allocated_memory())
        observe('recommended_max_bytes', lambda: torch.mps.recommended_max_memory())
    else:
        metrics['model_allocated_bytes'] = None
    return {'device': device, 'kind': kind, 'metrics': metrics}


def resolve_device(device_str):
    """Resolve 'auto' to the best available torch device: cuda > mps > cpu.

    Logs a loud warning - not a quiet fallback - when a GPU is physically
    present but torch can't see it. That combination means an install/build
    mismatch (wrong-vendor torch wheel, or a later pip/uv install silently
    replacing a GPU build with a generic one), not the ordinary "this
    machine has no GPU" case, and it's easy to miss precisely because both
    cases look identical from the outside: everything just runs on CPU.
    """
    device_str = normalize_device(device_str)
    if device_str != "auto":
        return device_str
    torch_unavailable_reason = None
    try:
        import torch
        available = get_available_gpu_device(torch)
        if available is not None:
            return available
        torch_unavailable_reason = "no CUDA or MPS backend is available"
    except ImportError:
        torch_unavailable_reason = "torch isn't importable in this environment"

    # Run this check on every CPU fallback, not just "torch imported fine but
    # found no GPU" - a missing torch install entirely (e.g. the wrong venv,
    # or a partially-failed install) should get the same loud signal, not
    # silently look identical to a machine that genuinely has no GPU.
    has_gpu, vendor = system_has_gpu()
    if has_gpu:
        print(
            f"WARNING: {vendor} GPU detected on this system, but falling back to "
            f"CPU anyway ({torch_unavailable_reason}) - this will be dramatically "
            f"slower. This usually means torch/torchaudio got installed as the "
            f"wrong build for this GPU. Re-run install.js, or check whether a "
            f"later pip/uv install replaced the GPU-specific build with a "
            f"generic one from PyPI.",
            flush=True,
        )
    return "cpu"


_tts_cpu_note_printed = False


def resolve_tts_device(device_str):
    """Resolve the TTS device; 'auto' uses CPU rather than Apple MPS (#1650).

    On an M4 (torch 2.7.0, float32) Qwen3-TTS on MPS crashed on every padded
    batch under SDPA, transcribed exactly on about a quarter of lines under
    eager attention, and rendered a 30-line chapter at 0.15x real time while
    allocating more than the machine's 16 GB. CPU on the same machine had no
    crashes, about nine in ten lines exact and 0.38x real time. An explicit
    'mps' is still honoured. Training keeps resolve_device's own order.
    """
    global _tts_cpu_note_printed
    device = resolve_device(device_str)
    if normalize_device(device_str) == "auto" and is_mps_device(device):
        if not _tts_cpu_note_printed:  # each model load resolves again
            _tts_cpu_note_printed = True
            print("TTS device 'auto' uses CPU on Apple Silicon: Qwen3-TTS on MPS was slower "
                  "and less accurate (#1650). Set the TTS device to 'mps' to use it anyway.",
                  flush=True)
        return "cpu"
    return device


# gfx103x = RDNA2 APUs (Rembrandt/Van Gogh: Radeon 660M/680M, Steam Deck);
# gfx1103 = RDNA3 APUs (Phoenix: 780M). Discrete RDNA2/3 (gfx1030/1100) and
# RDNA4 (gfx1200/1201, the 9070 XT) are not in this list and keep bf16.
ROCM_FP32_ONLY_ARCHES = ("gfx1035", "gfx1036", "gfx1033", "gfx1103")


def compute_dtype(device):
    """-> the torch dtype to load a TTS model with on `device`.

    bf16 on CUDA and on discrete ROCm cards; fp32 on AMD APU iGPUs, where a
    bf16 GEMM SIGSEGVs inside torch.Linear (gfx1035, ROCm 6.4 wheels; seen on
    a Radeon 660M by a downstream fork, cjdell/alexandria-audiobook adb3a66).
    The arch comes from get_device_properties().gcnArchName, not the
    marketing name, so the next APU generation is covered by its gfx id.
    If that query cannot identify the device, use fp32 and report why.
    """
    import torch
    if "cuda" not in str(device):
        return torch.float32
    if getattr(torch.version, "hip", None):
        try:
            arch = str(torch.cuda.get_device_properties(device).gcnArchName or "").split(":")[0].strip()
        except Exception:
            arch = ""
        if not re.fullmatch(r"gfx[0-9a-f]+", arch):
            print(f"WARNING: could not identify ROCm architecture for {device}; using float32.",
                  flush=True)
            return torch.float32
        if arch in ROCM_FP32_ONLY_ARCHES:
            return torch.float32
    return torch.bfloat16


def is_mps_device(device):
    """True for Apple MPS, however the device is spelled ("mps", "mps:0", torch.device)."""
    return str(device).startswith("mps")


def get_attention_load_kwargs(device):
    """-> extra from_pretrained kwargs selecting the attention backend on `device`.

    Eager attention on Apple MPS (#1650): qwen-tts left-pads batched inputs, so
    padding positions attend to no key at all. A fully masked row can make the
    default SDPA kernel emit NaN, which then reaches sampling as "probability
    tensor contains either inf, nan or element < 0"; eager attention adds a
    finite mask and cannot. That cause is inferred, not yet observed on MPS,
    which is why batching on MPS also stays capped at one sequence. Other
    devices keep the transformers default.
    """
    return {"attn_implementation": "eager"} if is_mps_device(device) else {}


def enable_rocm_optimizations():
    """Apply ROCm-specific optimizations. No-op on NVIDIA/CPU.

    1. FLASH_ATTENTION_TRITON_AMD_ENABLE: Lets qwen_tts whisper encoder
       use native flash attention via Triton AMD backend.
    2. MIOPEN_FIND_MODE=2: Forces MIOpen to use fast-find instead of
       exhaustive search, avoiding workspace allocation failures that
       cause fallback to slow GEMM algorithms.
    3. MIOPEN_LOG_LEVEL=4: Suppress noisy MIOpen workspace warnings.
    4. triton_key shim: Bridges older ROCm Triton builds' get_cache_key()
       to the triton_key() that PyTorch's inductor expects.
    """
    try:
        import torch
        if not (hasattr(torch.version, "hip") and torch.version.hip):
            return  # not ROCm
    except ImportError:
        return

    os.environ.setdefault("MIOPEN_FIND_MODE", "2")
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "4")
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")

    try:
        from triton.compiler import compiler as triton_compiler
        if not hasattr(triton_compiler, "triton_key"):
            import triton
            triton_compiler.triton_key = lambda: f"triton-rocm-{triton.__version__}"
    except ImportError:
        pass


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
