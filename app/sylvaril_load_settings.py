"""The LM Studio load settings that fit the GPU.

Part of the lmstudio_settings split (#4403).
"""

from sylvaril_gpu_probe import get_local_vram_bytes

IDEAL_SETTINGS = {"context_length": 8192, "parallel": 1, "gpu": "max"}
DEFAULT_SETTINGS = {"context_length": 4096, "parallel": 4, "gpu": "max"}

# Profiles are enabled only after the exact model/profile has passed a real
# concurrent near-limit run on this machine. Unknown models and unreadable GPU
# metrics retain IDEAL_SETTINGS rather than extrapolating from another model.
_VERIFIED_LOCAL_PROFILES = {
    "gemma-4-e4b-uncensored-hauhaucs-aggressive": {
        "context_length": 32768,
        "parallel": 2,
        "model_vram_bytes": int(8.50 * 1024 ** 3),
        # Measured context growth was smaller; 16 KiB/token deliberately
        # overestimates it so transient backend workspaces remain covered.
        "bytes_per_extra_context_token": 16 * 1024,
    },
    # A 9B (6.55 GB on disk) that leaves ample room for a full 32768 context on
    # a ~16 GB card - added for the script-gen A/B so it runs at the same
    # context as gemma instead of the 8192 fallback the 27B is stuck at. The
    # get_safe_local_settings VRAM guard still gates the actual load, so an
    # over-tight moment falls back to 8192 rather than risking OOM.
    "qwen3.5-9b-uncensored-hauhaucs-aggressive": {
        "context_length": 32768,
        "parallel": 1,
        "model_vram_bytes": int(7.20 * 1024 ** 3),
        "bytes_per_extra_context_token": 16 * 1024,
    },
    # Both ministrals measured 2026-07-24 on this card (15.92 GiB total):
    # ~8.8 GiB of weights, but ~160 KiB/token of KV cache - ten times the
    # gemma/qwen figure, so context is what constrains them, not weights.
    # 32768 was measured and left only ~1.5 GiB, under the 2 GiB reserve;
    # 16384 projects to ~11.9 GiB used with ~4.0 GiB spare. Kept at 16384
    # rather than the 24576 that also fits, because this is a load-time
    # measurement rather than the sustained near-limit run this table wants.
    "ministral-3-14b-instruct-2512": {
        "context_length": 16384,
        "parallel": 1,
        "model_vram_bytes": int(8.90 * 1024 ** 3),
        # Measured 158.90 KiB/token; rounded up to cover transient workspaces.
        "bytes_per_extra_context_token": 176 * 1024,
    },
    # Dense 14B/15B pairs measured 2026-07-26 on this card (15.92 GiB total,
    # 2.25 GiB resident at idle). Both cost ~160 KiB per context token, ten
    # times the compressed-KV models above, so 32768 leaves under 1 GiB of
    # headroom and is refused; 16384 matches ministral and keeps ~2.5-3 GiB.
    "microsoft/phi-4": {
        "context_length": 16384,
        "parallel": 1,
        "model_vram_bytes": int(9.91 * 1024 ** 3),
        # Measured 159.95 KiB/token; rounded up to cover transient workspaces.
        "bytes_per_extra_context_token": 176 * 1024,
    },
    "qwen/qwen3-14b": {
        "context_length": 16384,
        "parallel": 1,
        "model_vram_bytes": int(9.33 * 1024 ** 3),
        # Measured 159.78 KiB/token; rounded up as above.
        "bytes_per_extra_context_token": 176 * 1024,
    },
    # mistralai/magistral-small is deliberately absent. Its weights alone take
    # 13.51 GiB, leaving 0.16 GiB at the 8192 minimum - below any usable
    # reserve. It cannot run here without weakening the VRAM guard, so it gets
    # no profile and falls back to the conservative default rather than being
    # made to fit.
    "ministral-3-14b-instruct-2512-absolute-heresy-i1": {
        "context_length": 16384,
        "parallel": 1,
        "model_vram_bytes": int(8.80 * 1024 ** 3),
        # Measured 163.05 KiB/token; rounded up to cover transient workspaces.
        "bytes_per_extra_context_token": 176 * 1024,
    },
    # gemma-4-12b-coder-fable5-composer2.5-v1 (13.45 GiB) and
    # qwen3.6-27b-uncensored-hauhaucs-aggressive (12.67 GiB) are deliberately
    # absent: both exceed the 2 GiB reserve at the 8192 baseline already
    # (0.53 and 1.33 GiB spare), so no context setting makes them safe here.
    # They stay on the conservative fallback.
}
_LOCAL_VRAM_RESERVE_BYTES = 2 * 1024 ** 3

# "Best settings" for a remote LM Studio on a big cloud GPU (e.g. Thunder A6000,
# 48GB): a large context with headroom under the model's max, vs LM Studio's
# small defaults. Applied over SSH since the forwarded /v1 port can't set these.
REMOTE_IDEAL_SETTINGS = {"context_length": 98304, "parallel": 2}
REMOTE_DEFAULT_SETTINGS = {"context_length": 4096, "parallel": 4}


def get_safe_local_settings(model_name, model_loaded, vram_bytes=None):
    """Select a verified profile from live VRAM, otherwise return the fallback."""
    fallback = dict(IDEAL_SETTINGS)
    fallback["reason"] = "conservative fallback"
    profile = _VERIFIED_LOCAL_PROFILES.get(model_name)
    memory = vram_bytes if vram_bytes is not None else get_local_vram_bytes()
    if not profile or not memory:
        fallback["reason"] = ("model has no verified dynamic profile" if not profile
                              else "GPU memory could not be measured")
        return fallback

    total, used = memory
    baseline = used if model_loaded else used + profile["model_vram_bytes"]
    extra_tokens = max(0, profile["context_length"] - int(IDEAL_SETTINGS["context_length"]))
    projected = baseline + extra_tokens * profile["bytes_per_extra_context_token"]
    if projected + _LOCAL_VRAM_RESERVE_BYTES > total:
        fallback["reason"] = "live VRAM lacks the 2 GiB safety reserve"
        return fallback
    return {"context_length": profile["context_length"],
            "parallel": profile["parallel"], "gpu": "max",
            "reason": "verified profile fits live VRAM with 2 GiB reserved"}


def is_lmstudio_status_optimized(status, ideal_settings):
    """Compare a loaded status against the selected safe settings."""
    return (bool(status["loaded"])
            and status["context_length"] == ideal_settings["context_length"]
            and status["parallel"] == ideal_settings["parallel"])
