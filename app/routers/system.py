from json_depth import CONFIG_MAX_JSON_DEPTH, load_bounded, loads_bounded
import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Optional
from urllib.parse import urlparse

from core import BoundedJSONRoute
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, StrictBool, StrictInt, ValidationError
from starlette.requests import ClientDisconnect

from config_settings import (AppConfig, GenerationConfig, LLMConfig, PromptConfig, PromptVariant,
                             TTSConfig, _MAX_CONFIG_JSON_DEPTH, backup_damaged_app_config,
                             load_app_config, load_app_config_result)
from export_limits import MAX_PAUSE_MS
import file_access
from external_tts_client import (ExternalTTSClient, get_clone_delivery_state, get_external_tts_urls,
                                 get_external_tts_settings)
from external_tts_capabilities import make_unknown_capability_report, UNAVAILABLE_ERROR

from default_prompts import load_default_prompts, load_instruct_prompts, load_segment_prompts
from llm_provider import (get_effective_authorization, is_api_key_reference,
                          resolve_probe_api_key)
from device_utils import get_available_gpu_device, normalize_device
from review_prompts import load_review_prompts
from diagnostics import redact_text
from review_startup import get_path_free_text, get_safe_error, record_failure, redact_known_tokens
from persona_prompts import load_persona_prompts
from lmstudio_settings import (get_lmstudio_status, apply_lmstudio_settings, is_remote_llm,
                               get_failover_llm_config,
                               apply_remote_lmstudio_settings, is_local_llm_endpoint,
                               get_active_llm_config, get_current_status,
                               get_saved_llm_profile, is_active_llm_remote,
                               get_document_with_retained_cache, is_billed_http_profile,
                               get_hydrated_profile_source, BENCHMARK_CACHE_KEYS,
                               get_settings_failure_category)


from core import (
    AppError,
    get_task_lifecycle,
    API_LOG_DIR,
    CONFIG_PATH,
    DATA_DIR,
    ETA_TASKS,
    LLMConfigError,
    ROOT_DIR,
    RUN_HISTORY_DIR,
    STATIC_DIR,
    _compute_eta,
    _init_task_log,
    _load_llm_config,
    _validate_local_llm_base_url,
    pause_resume_supported,
    _warn_corrupted_json,
    check_disk_space,
    claim_gpu_task,
    _run_owned_background_task,
    reserve_background_task,
    release_gpu_task_claim,
    is_local_llm_marked_off_gpu,
    process_state,
    project_manager,
)


def _normalize_openai_base_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible endpoint without duplicating /v1."""
    url = base_url.strip().rstrip("/")
    if not url:
        return ""
    return url if url.endswith("/v1") else url + "/v1"

from utils import (atomic_json_write, file_lock,
                   rocm_smi_utilization as _rocm_smi_utilization,
                   run_rocm_smi_json, system_has_gpu)
from run_history import get_run, list_runs
from runtime_info import get_runtime_info
from book_state_transaction import allow_damaged_export_records, ensure_book_state
from voice_storage import raise_book_record_fault
from chunk_status_journal import get_chunk_status_journal_path
from lora_evidence import get_tts_model_settings
from pronunciation import get_pronunciation_model_context, is_pronunciation_settings_dependent
from python_support import get_unsupported_python
from synthesis_settings import (get_enabled_synthesis_window_settings, get_enabled_synthesis_recovery_settings,
                                get_synthesis_execution_policy)
from project import ProjectManager
from core import ensure_book_switch_allowed, _gpu_lock


logger = logging.getLogger("AlexandriaUI")


class SettingsJSONRoute(BoundedJSONRoute):
    max_depth = CONFIG_MAX_JSON_DEPTH

    def refuse_deep_body(self, error):
        if self.path in ("/api/config", "/api/config/preview"):
            refuse_invalid_request_body()
        super().refuse_deep_body(error)


router = APIRouter(route_class=SettingsJSONRoute)


@router.get("/api/tts/diagnostics")
def get_tts_diagnostics():
    """Read bounded operational observations without initializing a model."""
    from tts_diagnostics import get_tts_diagnostics_bundle
    from tts import TTSEngine
    from device_utils import get_loaded_torch_device_observation
    from lora_evidence import get_tts_model_settings
    from config_settings import load_app_config_result
    def observe_configuration():
        loaded = load_app_config_result(project_manager.config_path)
        if loaded.warnings:
            raise ValueError('Configuration observation unavailable')
        return get_tts_model_settings(loaded.data)
    values = {}
    collection = {}
    for name, observe in (
            ('residency', project_manager.get_model_residency),
            ('runtime', lambda: get_runtime_info(ROOT_DIR)),
            ('assets', TTSEngine.get_local_model_inventory),
            ('device', get_loaded_torch_device_observation),
            ('configuration', observe_configuration)):
        try:
            values[name] = observe()
            collection[name] = 'collected'
        except Exception as error:
            values[name] = None
            collection[name] = 'unavailable'
            logger.warning('Support report collector %s unavailable (%s)', name,
                           'missing_dependency' if isinstance(error, ImportError) else 'collection_failed')
    return get_tts_diagnostics_bundle(**values, collection=collection, data_dir=DATA_DIR)


class ExternalCapabilitiesRequest(BaseModel):
    server_index: StrictInt = 0


_external_capability_check_slot = threading.BoundedSemaphore(1)


def ensure_external_capability_check_slot():
    if not _external_capability_check_slot.acquire(blocking=False):
        raise HTTPException(status_code=409, detail='A saved server check is already running. Wait for it to finish.')
    try:
        yield
    finally:
        _external_capability_check_slot.release()


def get_external_capability_settings():
    loaded = load_app_config_result(project_manager.config_path)
    if loaded.warnings:
        raise ValueError("Repair saved configuration warnings before checking the server.")
    settings = get_external_tts_settings(loaded.data.get('tts', {}))
    return settings, get_external_tts_urls(settings)


@router.post("/api/tts/external-capabilities", dependencies=[Depends(ensure_external_capability_check_slot)])
def get_tts_external_capabilities(request: ExternalCapabilitiesRequest):
    try:
        settings, urls = get_external_capability_settings()
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail="Repair saved TTS configuration before checking the server.") from error
    if settings["mode"] != "external":
        raise HTTPException(status_code=400, detail="Saved TTS mode is not external.")
    if request.server_index < 0 or request.server_index >= len(urls):
        raise HTTPException(status_code=400, detail="Saved TTS server index is out of range.")
    selected_url = urls[request.server_index]
    external_client = ExternalTTSClient(selected_url, timeout=10)
    try:
        try:
            report = external_client.get_capabilities()
        except Exception:
            report = make_unknown_capability_report(selected_url, UNAVAILABLE_ERROR)
    finally:
        try:
            external_client.close()
        except Exception as error:
            raise HTTPException(status_code=503, detail="Saved server worker cleanup failed. Resolve it before checking again.") from error
    try:
        current_settings, current_urls = get_external_capability_settings()
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=409, detail="Saved TTS settings changed during the check. Run the check again.") from error
    if current_settings != settings or current_urls != urls:
        raise HTTPException(status_code=409, detail="Saved TTS settings changed during the check. Run the check again.")
    return {"server_index": request.server_index, "settings": settings, "capabilities": report}


@router.get("/api/tts/external-clone-delivery")
def get_tts_external_clone_delivery():
    """The editor's clone delivery state for the saved server pool. It reads the
    record that every live schema check writes (the Setup check and each clone
    request), so the box matches what clone requests send. No network call."""
    try:
        settings, urls = get_external_capability_settings()
    except (ValueError, TypeError):
        return {"mode": "unchecked"}
    if settings["mode"] != "external":
        return {"mode": "local"}
    return {"mode": get_clone_delivery_state(urls)}


def _builtin_prompt_presets() -> list[dict]:
    """One per attribution prompt variant, carrying the text the variant
    actually sends (attribution_prompt_variants.builtin_presets)."""
    from attribution_prompt_variants import builtin_presets
    return builtin_presets()


class AttributionPreviewRequest(BaseModel):
    cast_aliases: StrictBool = False
    variant: PromptVariant = "default"
    system_prompt: str = ""
    user_prompt: str = ""
    example: str = ""
    context_chars: int = 0


_PREVIEW_WINDOW = [
    {"type": "NARRATOR", "text": "The captain did not look up from the chart."},
    {"type": "SPOKEN", "text": "We sail at dawn, Lena."},
    {"type": "SPOKEN", "text": "Then I had better pack."},
    {"type": "NARRATOR", "text": "Old Piet laughed from the doorway."},
]
_PREVIEW_ROSTER = ["LENA", "THE CAPTAIN", "PIET"]
_PREVIEW_ALIASES = [["PIET", "OLD PIET"]]
_PREVIEW_SURROUND = {
    "before": "The harbour had been quiet all evening. \u201cIs he still in there?\u201d Lena had asked.",
    "after": "Piet shut the door behind her. \u201cDawn, he says,\u201d he muttered.",
}


@router.post("/api/prompts/attribution_preview")
async def attribution_preview(request: AttributionPreviewRequest):
    """The exact system message and user message pass 2 would send for one
    small sample window under the given variant and texts. No model call."""
    from attribution_prompt_variants import build_variant_request, validate_preset_texts
    from generate_script import LLMGenParams
    texts = {"system": request.system_prompt, "user": request.user_prompt,
             "example": request.example}
    problem = validate_preset_texts(request.variant, texts)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    surround = _PREVIEW_SURROUND if request.context_chars > 0 else None
    contexts = [{"previous_context": _PREVIEW_WINDOW[i - 1] if i else None,
                 "next_context": _PREVIEW_WINDOW[i + 1] if i + 1 < len(_PREVIEW_WINDOW) else None}
                for i in range(len(_PREVIEW_WINDOW))]
    try:
        system_prompt, user_message = build_variant_request(
            request.variant, _PREVIEW_WINDOW, LLMGenParams(
                structured_output="off", cast_aliases=request.cast_aliases,
                cast_alias_groups=_PREVIEW_ALIASES),
            _PREVIEW_ROSTER, _PREVIEW_ALIASES, contexts, surround, None, texts)
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not render this prompt: {exc}") from exc
    return {
        "system_prompt": system_prompt,
        "user_message": user_message,
        "note": ("Rendered on a four-line sample window using the current editor controls and "
                 "sample cast aliases. Save Configuration to apply these controls to generation. "
                 "The ROSTER line, the entry markers "
                 "(|n|\"...\"|n| and [n] or the JSON entries), the previous-window and "
                 "surrounding-text blocks, and the JSON answer schema are added by the "
                 "pipeline; the rest is the text from the boxes."),
    }

_REDACTED_SECRET = "[REDACTED]"

# Every LLM profile section the config holds: the two named profiles the Setup
# tab edits, plus `llm`, the mirror of whichever one is active (written from it
# on save). One list for both the GET redaction and the Save restore, so the
# two cannot drift apart (Rule 15).
_LLM_PROFILE_SECTIONS = ("llm", "llm_local", "llm_remote")


def _redact_provider_headers(headers: dict) -> dict:
    """Return provider headers with every VALUE masked and every NAME kept.

    All values, not just credential-looking names (#2006): a provider's own
    auth header (`x-acme-token`, say) carries a credential under a name no
    pattern can recognise, and masking a non-secret header costs nothing
    because Save restores it by name. The Setup tab still sees which headers
    exist, so the user can add, change or remove one.
    """
    if not isinstance(headers, dict):
        return {}
    return {name: _REDACTED_SECRET for name in headers}


def _get_provider_header_lookup(headers: dict) -> dict:
    """One stored header set, keyed by lowercased name.

    HTTP header names are case-insensitive, so `authorization` echoed by the
    browser must find the stored `Authorization` (#2006). The first stored
    spelling of a name wins, which makes a config hand-edited to hold two
    names differing only by case resolve the same way on every save.
    """
    lookup = {}
    if isinstance(headers, dict):
        for name, value in headers.items():
            lookup.setdefault(str(name).lower(), (name, value))
    return lookup


def _restore_provider_headers(incoming: dict, saved: dict) -> dict:
    """Map the GET sentinel back to the stored value, header by header.

    A header whose incoming value is the sentinel keeps the stored value of
    that same name; any other value replaces it; a header the client did not
    send stays removed. Names match case-insensitively and the stored spelling
    is kept, so an editor that lowercased a name neither loses the credential
    nor starts a second copy of the same header. A sentinel with no stored
    counterpart is dropped rather than saved as the literal string: writing
    "[REDACTED]" to disk would send that placeholder to the provider as a
    credential, and refusing the save outright would need a new error key for
    a case the Setup tab cannot produce.
    """
    lookup = _get_provider_header_lookup(saved)
    restored = {}
    for name, value in (incoming or {}).items():
        stored = lookup.get(str(name).lower())
        if value == _REDACTED_SECRET:
            if stored is not None:
                restored[stored[0]] = stored[1]
        else:
            restored[stored[0] if stored is not None else name] = value
    return restored


def _redact_config_secrets(config: dict) -> dict:
    """Return a copy safe to send to the browser.

    API credentials are needed by the server but never by the setup page's
    read endpoint.  Keep the sentinel stable so save_config() can preserve an
    unchanged credential without putting the plaintext back on the wire.
    Custom provider headers are credentials too (#2006): they are sent as the
    OpenAI client's default headers, which is exactly where `Authorization:
    Bearer ...` and `x-api-key` live.
    """
    # deepcopy, not a JSON round trip: the loaded config carries pydantic
    # objects (e.g. ThreePassModelProfile) that FastAPI serialises on the way
    # out but json.dumps cannot - the round trip 500'd every GET /api/config
    # on a real config (caught live, 2026-09-14).
    safe = copy.deepcopy(config)
    for section in ("llm", "llm_local", "llm_remote", "tts"):
        value = safe.get(section)
        if isinstance(value, dict) and value.get("api_key"):
            value["api_key_configured"] = True
            if not is_api_key_reference(value["api_key"]):
                value["api_key"] = _REDACTED_SECRET
    for section in _LLM_PROFILE_SECTIONS:
        value = safe.get(section)
        if isinstance(value, dict) and isinstance(value.get("provider_headers"), dict):
            value["provider_headers"] = _redact_provider_headers(value["provider_headers"])
    return safe


def get_api_key_endpoint(base_url):
    """Identify the endpoint to which a stored credential belongs.

    The saved profile's `base_url` and the posted one go through the same
    normalisation the browser's URLs do (`_normalize_openai_base_url`), so a
    saved `http://host:1234` and a posted `http://host:1234/v1` name one
    endpoint (Rule 15, #2006).
    """
    return _normalize_openai_base_url(base_url) if isinstance(base_url, str) else ""


def get_saved_profile_for_endpoint(base_url, existing=None, *, section=None, llm_mode=None):
    """The stored LLM profile whose endpoint matches `base_url`, or None.

    One answer to "which saved profile does this endpoint belong to?", shared
    by GET hydration, Preview, Save and the Test / Load-models requests so
    they cannot disagree about it.

    Two named profiles may share an endpoint with different credentials. A
    Setup form knows which section it is restoring, so `section` disambiguates
    a tie by that role; for the `llm` mirror the active role (`llm_mode`) owns
    the credential. Requests that carry no section (Test / Load-models post a
    single profile-shaped object, static/js/app-eris-setup.js `getEditedLlmProfile`)
    keep the conservative refusal on a real tie rather than guess.
    """
    existing = existing if existing is not None else load_app_config(CONFIG_PATH)
    wanted = get_api_key_endpoint(base_url)
    if not wanted:
        return None
    existing = existing if isinstance(existing, dict) else {}
    profiles = {"llm_local": get_config_local_profile(existing),
                "llm_remote": existing.get("llm_remote"),
                "llm": existing.get("llm")}
    matches = {name: profile for name, profile in profiles.items()
               if isinstance(profile, dict)
               and get_api_key_endpoint(profile.get("base_url")) == wanted}
    active = ("llm_remote" if (llm_mode or existing.get("llm_mode")) == "remote" else "llm_local")
    if "llm" in matches and active in matches:
        matches.pop("llm")
    if not matches:
        return None
    if len(matches) == 1:
        return next(iter(matches.values()))
    if section in matches:
        return matches[section]
    if section == "llm" and active in matches:
        return matches[active]
    return None


def get_endpoint_credential_source(section, endpoint, saved, existing, llm_mode):
    """The one saved profile whose credentials/headers belong to `endpoint`.

    GET hydration, Preview and Save all use this answer. A neutral named slot
    has no saved endpoint: Setup filled it from the active runtime profile,
    which may be the legacy mirror even when another named profile shares that
    endpoint with its own key and headers. Resolving by role alone cannot tell
    those apart, so the runtime profile is the provenance in that case.
    """
    saved = saved if isinstance(saved, dict) else {}
    saved_endpoint = get_api_key_endpoint(saved.get("base_url"))
    if not endpoint or endpoint == saved_endpoint:
        return saved
    runtime = get_active_llm_config(existing) if isinstance(existing, dict) else {}
    runtime_endpoint = get_api_key_endpoint(runtime.get("base_url"))
    # Persisted pre-Save state is the provenance: a named slot saved without an
    # endpoint was hydrated from the active runtime profile by GET. A mode
    # toggle in the form happens after that, so resolving by the NEW mode at
    # this point would hand the slot another profile's key and headers.
    if (section in ("llm_local", "llm_remote") and not saved_endpoint
            and runtime_endpoint == endpoint):
        return runtime
    bound = get_saved_profile_for_endpoint(endpoint, existing, section=section, llm_mode=llm_mode)
    if bound is not None:
        return bound
    if section == "llm" and runtime_endpoint == endpoint:
        return runtime
    return None


def _resolve_redacted_api_key(api_key, base_url, existing=None):
    """The Setup tab's key field holds the GET sentinel for a stored key, and
    the Test / Load-models buttons send that field as-is. Map the sentinel
    back to the stored key of the profile whose base_url matches, so a
    credential is never inherited by an unrelated endpoint. An ambiguous
    match is refused rather than guessed at - the 400 asks for the key
    explicitly."""
    if api_key != _REDACTED_SECRET:
        return api_key
    profile = get_saved_profile_for_endpoint(base_url, existing)
    if profile is not None and profile.get("api_key"):
        return profile["api_key"]
    raise HTTPException(status_code=400, detail="Enter an API key for the changed endpoint, or clear the key field.")


def _resolve_redacted_provider_headers(headers, base_url, existing=None):
    """The Setup tab's header editor holds the GET sentinel for each stored
    header, and the Test / Load-models buttons send that editor as-is. Map each
    sentinel back to the stored value of the profile whose endpoint matches, so
    a connection test still sends the real credential - and never inherits
    another endpoint's. A sentinel with no matching stored header - or an
    endpoint matching more than one profile, which cannot be attributed - is
    dropped, never sent as the literal "[REDACTED]"."""
    if not headers or _REDACTED_SECRET not in headers.values():
        return dict(headers or {})
    profile = get_saved_profile_for_endpoint(base_url, existing)
    saved = profile.get("provider_headers") if isinstance(profile, dict) else None
    return _restore_provider_headers(headers, saved)


def get_config_local_profile(config: dict):
    """Read the local profile, including the legacy single-profile shape."""
    return get_saved_llm_profile({**config, "llm_mode": "local"})


def _restore_redacted_secrets(config: AppConfig, existing: dict) -> AppConfig:
    """Restore credentials represented by the GET sentinel on a save."""
    updates = {}
    for section in ("llm", "llm_local", "llm_remote", "tts"):
        incoming = getattr(config, section, None)
        if incoming is None:
            continue
        saved = (get_config_local_profile(existing or {}) if section == "llm_local"
                 else (existing or {}).get(section))
        saved = saved if isinstance(saved, dict) else {}
        endpoint = get_api_key_endpoint(getattr(incoming, "base_url", None))
        saved_endpoint = get_api_key_endpoint(saved.get("base_url"))
        # One endpoint-bound provenance decision per section, shared by the
        # credential and the headers. GET, Preview and Save all call the same
        # helper, so a neutral slot hydrated from the legacy mirror resolves to
        # that mirror rather than to another named profile at the endpoint.
        source = get_endpoint_credential_source(section, endpoint, saved, existing,
                                                config.llm_mode)
        changes = {}
        if getattr(incoming, "api_key", None) == _REDACTED_SECRET:
            inactive = "llm_remote" if config.llm_mode == "local" else "llm_local"
            unchanged_inactive_blank = (section == inactive and not endpoint and not saved_endpoint
                                        and isinstance((existing or {}).get(section), dict))
            # A URL-less manual profile has no endpoint to bind a key to; its
            # sentinel still means "keep this profile's own stored key".
            unchanged_manual_blank = (saved.get("transport") == "manual" and not endpoint
                                      and not saved_endpoint and bool(saved.get("api_key")))
            needs_explicit_key = (
                (endpoint != saved_endpoint and source is None)
                or (endpoint == saved_endpoint and not endpoint
                    and not unchanged_inactive_blank and not unchanged_manual_blank)
            )
            if needs_explicit_key:
                raise HTTPException(status_code=400, detail=f"Enter an API key for the changed {section} endpoint, or clear the key field.")
            changes["api_key"] = source.get("api_key", "")
        if section in _LLM_PROFILE_SECTIONS:
            # Headers use the same provenance but do not depend on the api_key
            # field being a sentinel: a typed key or an env reference keeps its
            # sentinelled headers, and a header with no stored counterpart is
            # dropped rather than sent as the literal placeholder.
            restored = _restore_provider_headers(
                incoming.provider_headers,
                source.get("provider_headers") if isinstance(source, dict) else None)
            if restored != incoming.provider_headers:
                changes["provider_headers"] = restored
        if changes:
            updates[section] = incoming.model_copy(update=changes)
    return config.model_copy(update=updates, deep=True) if updates else config


@router.get("/api/runs")
async def get_run_history(limit: int = Query(default=100, ge=1)):
    return {"runs": await asyncio.to_thread(list_runs, RUN_HISTORY_DIR, limit=limit)}


@router.get("/api/runs/{run_id}")
async def get_run_history_entry(run_id: str):
    record = await asyncio.to_thread(get_run, RUN_HISTORY_DIR, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return record


@router.get("/api/status/version")
async def get_version():
    """Current checkout/build identity, including observed uncommitted edits.

    Loaded Python modules can predate checkout changes; this is not a
    guarantee that a running process has reloaded every modified module.
    """
    return get_runtime_info(ROOT_DIR)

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
    if (cached.get("device") == cache_device and
            (now - cached["timestamp"]) < _GPU_STATS_CACHE_TTL):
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
        total = torch.cuda.get_device_properties(device).total_memory / 1e9  # GB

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

    # Utilization via rocm-smi is a separate, independent try - same reason
    # as alexandria_preparer_rocm_compatible.py's twin get_gpu_stats(): an
    # odd/unparseable value here shouldn't discard the memory stats already
    # computed successfully above.
    stats['utilization_percent'] = None
    try:
        data = run_rocm_smi_json(["--showuse"], rocm_smi_path="/opt/rocm/bin/rocm-smi", timeout=2)
        if data is not None and len(data) == 1:
            for card_data in data.values():
                if not isinstance(card_data, dict):
                    continue
                stats['utilization_percent'] = _rocm_smi_utilization(card_data)
                break
        else:
            logger.debug("GPU stats: Failed to get utilization via rocm-smi")
    except Exception as e:
        logger.debug(f"Could not get GPU utilization via rocm-smi: {e}")

    # Cache the result
    _gpu_stats_cache = {"data": stats, "timestamp": now, "device": cache_device}
    return stats


@router.get("/api/system/stats")
def get_system_stats():
    """Return GPU memory, disk, and basic hardware statistics."""
    gpu = get_gpu_stats()
    has_space, free_gb = check_disk_space(ROOT_DIR, 1.0)

    cpu_count = os.cpu_count()

    ram_gb = None
    try:
        with open("/proc/meminfo") as _mf:
            for _line in _mf:
                if _line.startswith("MemTotal:"):
                    ram_gb = round(int(_line.split()[1]) / 1_048_576, 1)
                    break
    except (OSError, ValueError):
        pass

    gpu_name = gpu.get("name") if gpu else None
    torch_gpu_ok = False
    try:
        torch_gpu_ok = get_available_gpu_device(_get_torch()) is not None
    except (RuntimeError, OSError, AttributeError):
        pass
    if gpu_name is None and gpu is not None:
        # torch can't see the GPU — ask rocm-smi for the product name (AMD).
        name_data = run_rocm_smi_json(["--showproductname"],
                                      rocm_smi_path="/opt/rocm/bin/rocm-smi", timeout=2)
        if name_data:
            for card_data in name_data.values():
                if isinstance(card_data, dict):
                    name = card_data.get("Card Series") or card_data.get("Card Model")
                    if name and name != "N/A":
                        gpu_name = name
                        break

    # A GPU physically present (rocm-smi/nvidia-smi/Apple Silicon) but torch
    # unable to use it means generation/training will silently run on CPU -
    # surfaced here so the UI can show this prominently instead of it only
    # showing up as "everything is slow" with no clear cause.
    gpu_mismatch = False
    gpu_vendor = None
    if not torch_gpu_ok:
        has_gpu, gpu_vendor = system_has_gpu()
        gpu_mismatch = has_gpu

    return {
        "runtime": get_runtime_info(ROOT_DIR),
        "unsupported_python": get_unsupported_python(),
        "gpu": gpu,
        "gpu_name": gpu_name,
        "gpu_mismatch": gpu_mismatch,
        "gpu_mismatch_vendor": gpu_vendor,
        "disk": {
            "free_gb": round(free_gb, 2),
            "low_space": not has_space
        },
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
    }


@router.get("/api/status/eta")
async def get_eta_status():
    """Return progress/ETA for the most relevant currently-running task, if any."""
    labels = dict(ETA_TASKS)
    for key in list(labels) + [key for key in process_state if key not in labels]:
        label = labels.get(key, key.replace("_", " ").title())
        state = process_state.get(key)
        lifecycle = get_task_lifecycle(key, states=process_state)
        if state and (lifecycle['running'] or lifecycle['ownership_unconfirmed']):
            eta = _compute_eta(state) if lifecycle['running'] else {'logs': list(state.get('logs', []))}
            eta.update({**lifecycle, "task": key, "label": label})
            return eta
    return get_task_lifecycle('', states={})


class LMStudioOptimizeRequest(BaseModel):
    enable: bool


@router.get("/api/lmstudio/status")
async def lmstudio_status():
    """Report whether the loaded model is using ideal settings (VRAM-safe
    locally, large-context remotely) so the UI can show an at-a-glance indicator."""
    full_cfg = load_app_config(CONFIG_PATH)
    llm_cfg = get_active_llm_config(full_cfg)
    base_url = llm_cfg.get("base_url", "")
    model_name = llm_cfg.get("model_name")
    if llm_cfg.get("transport") == "manual":
        # Manual transport hands every request to the operator; there is no
        # HTTP endpoint to probe (and a stored URL may be malformed).
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False, "model": None, "manual": True}
    if not model_name:
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False, "model": None}
    llm_mode = full_cfg.get("llm_mode", "local")
    ssh_alias = (full_cfg.get("llm_remote_ssh") or "").strip()
    status = dict(await asyncio.to_thread(
        get_current_status, llm_mode, base_url, model_name, ssh_alias,
        use_cache=True, api_key=resolve_probe_api_key(llm_cfg), cache_local=True,
        authorization=get_effective_authorization(llm_cfg), llm_config=llm_cfg,
    ))
    status["model"] = model_name
    if is_remote_llm(llm_mode, base_url):
        status["remote"] = True
    return status


_OPTIMIZE_STDERR_MAX_CHARS = 4096


def _log_llm_failure(kind: str, error=None, *, operation=None, resource=None, exit_code=None, category=None) -> str:
    """Return the legacy log path, retaining only bounded content-free evidence."""
    if kind not in ('test', 'optimize'):
        raise ValueError('Invalid LLM diagnostic kind')
    path = os.path.join(API_LOG_DIR, f"llm_{kind}-latest.log")
    options = {}
    if type(exit_code) is int:
        options['exit_code'] = exit_code
    if isinstance(category, str):
        options['category'] = category
    if not record_failure('llm_test_failed' if kind == 'test' else 'llm_optimize_failed',
                          error if isinstance(error, BaseException) else None,
                          task='llm', resource=resource, operation=operation, mirror_path=path, **options):
        record_failure('llm_log_write_failed', task='llm', resource=path, rate_limit_seconds=60)
        return ""
    return path


def _write_optimize_task_log(category: str, message: str, *, ssh_alias: str = "") -> str:
    """Write a bounded, redacted optimize failure excerpt to the local task log."""
    raw = str(message or "").strip()
    excerpt = redact_text(get_path_free_text(raw[:_OPTIMIZE_STDERR_MAX_CHARS])) if raw else ""
    if ssh_alias:
        excerpt = redact_known_tokens(excerpt, (ssh_alias,))
    lines = [f"# lmstudio_optimize failure ({category})"]
    if excerpt:
        lines.append(excerpt)
    return _init_task_log("lmstudio_optimize", extra_header="\n".join(lines) + "\n")


def _get_reload_failure(message):
    """Extract a safe category and optional exit code from a reload failure."""
    category = get_settings_failure_category(message)
    exit_code = None
    for prefix in ("ssh_exit_", "lms_load_exit_"):
        if category.startswith(prefix):
            try:
                exit_code = int(category[len(prefix):])
            except ValueError:
                exit_code = None
            break
    return category, exit_code


_BROWSER_FAILURE_STAGES = frozenset(('save_flush_timer', 'save_pagehide'))
_BROWSER_ERROR_NAMES = frozenset(('Error', 'TypeError', 'RangeError', 'SyntaxError', 'AbortError',
                                  'NetworkError', 'SecurityError', 'QuotaExceededError',
                                  'InvalidStateError', 'UnknownError'))


@router.post('/api/logs/browser-failure', status_code=204)
async def record_browser_failure(request: Request):
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > 256:
                return Response(status_code=413)
            body.extend(chunk)
    except ClientDisconnect:
        return Response(status_code=400)
    try:
        report = loads_bounded(body)
    except (ValueError, UnicodeError):
        return Response(status_code=400)
    if (not isinstance(report, dict) or set(report) != {'stage', 'error_name'}
            or not isinstance(report['stage'], str) or report['stage'] not in _BROWSER_FAILURE_STAGES
            or not isinstance(report['error_name'], str) or report['error_name'] not in _BROWSER_ERROR_NAMES):
        return Response(status_code=400)
    record_failure(report['stage'], task='browser', operation=report['error_name'], rate_limit_seconds=60)
    return Response(status_code=204)


@router.post("/api/lmstudio/optimize")
async def lmstudio_optimize(req: LMStudioOptimizeRequest):
    """Toggle the loaded model between VRAM-safe/best settings and LM Studio's
    defaults. Local endpoints use the local `lms` CLI; remote endpoints (e.g.
    LM Studio on Thunder) are driven over SSH via the configured host alias."""
    full_cfg = load_app_config(CONFIG_PATH)
    cfg = get_active_llm_config(full_cfg)
    model_name = cfg.get("model_name")
    if not model_name:
        raise HTTPException(status_code=400, detail="No LLM model configured")

    # Reloading the model is a real VRAM operation - keep it from racing any
    # other GPU_TASKS member (review/audio/script/etc.) holding VRAM against
    # the same model. See FINDINGS.md F-029.
    claim_id = reserve_background_task("lmstudio_optimize")

    def _get_reload_response(message):
        status = dict(get_current_status(full_cfg.get("llm_mode", "local"),
            cfg.get("base_url", ""), model_name,
            (full_cfg.get("llm_remote_ssh") or "").strip(), api_key=cfg.get("api_key"),
            authorization=get_effective_authorization(cfg), llm_config=cfg))
        if (not status.get("management_verified") or not status.get("loaded")
                or status.get("optimized") is not req.enable):
            raise HTTPException(status_code=502, detail="CLI reported reload, but fresh endpoint status did not verify the requested settings")
        status["model"] = model_name
        status["message"] = message
        if is_remote_llm(full_cfg.get("llm_mode", "local"), cfg.get("base_url", "")):
            status["remote"] = True
        return status

    def _apply_settings():
        ownership = get_current_status(full_cfg.get("llm_mode", "local"),
            cfg.get("base_url", ""), model_name,
            (full_cfg.get("llm_remote_ssh") or "").strip(), api_key=cfg.get("api_key"),
            authorization=get_effective_authorization(cfg), llm_config=cfg)
        if not ownership.get("management_verified"):
            raise HTTPException(status_code=400, detail="Settings were not applied: " + ownership.get(
                "management_reason", "endpoint management ownership is unverified"))
        if not is_remote_llm(full_cfg.get("llm_mode", "local"), cfg.get("base_url", "")):
            ok, msg = apply_lmstudio_settings(model_name, ideal=req.enable)
            if not ok:
                category, exit_code = _get_reload_failure(msg)
                _log_llm_failure("optimize", operation='reload', resource='local',
                                 exit_code=exit_code, category=category)
                _write_optimize_task_log(category, msg)
                raise AppError(
                    502,
                    f"Could not apply local LM Studio settings ({category}). See the lmstudio_optimize log.",
                    key="error.llm.local_optimize_failed",
                    values={"category": category},
                )
            return _get_reload_response(msg)

        # Remote: needs the SSH host alias (e.g. "tnr-0" from `tnr connect`).
        ssh_alias = (full_cfg.get("llm_remote_ssh") or "").strip()
        if not ssh_alias:
            raise HTTPException(status_code=400, detail=(
                "Remote optimize needs an SSH host alias (e.g. 'tnr-0'). Set it in "
                "the Setup tab's Remote LLM settings (run `tnr connect <id>` once first)."))
        ok, msg = apply_remote_lmstudio_settings(ssh_alias, model_name, req.enable, ownership["management_port"])
        if not ok:
            category, exit_code = _get_reload_failure(msg)
            _log_llm_failure("optimize", operation='reload', resource=ssh_alias,
                             exit_code=exit_code, category=category)
            _write_optimize_task_log(category, msg, ssh_alias=ssh_alias)
            raise HTTPException(
                status_code=502,
                detail=f"Could not apply remote LM Studio settings ({category}). See the lmstudio_optimize log.",
            )
        return _get_reload_response(msg)

    try:
        return await asyncio.to_thread(
            _run_owned_background_task, "lmstudio_optimize", claim_id, _apply_settings)
    except BaseException:
        # Request cancellation releases an unstarted reservation only. An active
        # CPU worker retains ownership until its reload and status read finish.
        release_gpu_task_claim("lmstudio_optimize", claim_id, pending_only=True)
        raise


def _run_llm_test(profile: dict) -> dict:
    """Probe an OpenAI-compatible endpoint: list models, then a tiny completion.

    Returns a dict describing each step. On failure, writes a log file and
    includes its path so the user can hand it back for debugging.
    """
    from llm_provider import MissingAPIKeyError, get_reasoning_effort_error, make_llm_client
    base_url = profile.get("base_url", "")
    model_name = profile.get("model_name", "")
    try:
        _validate_local_llm_base_url(base_url)
    except LLMConfigError:
        return {"ok": False, "step": "validate",
                "error": "The base URL is not valid for this LLM mode. Enter a valid endpoint URL and try again."}

    # Let make_llm_client resolve omitted and blank keys exactly as generation
    # does: a blank official-OpenAI key may inherit OPENAI_API_KEY, and nothing
    # should be forced to "local" before that decision. A configuration error
    # here happens before any request, so report it as a redacted config step
    # (no log file, no outbound call) and let the caller release the claim.
    try:
        client = make_llm_client(profile, timeout=30, respect_profile_timeout=False)
    except MissingAPIKeyError:
        return {"ok": False, "step": "config",
                "error": "This endpoint needs an API key. Add a key to the LLM profile and try again."}
    except ValueError as e:
        return {"ok": False, "step": "config", "error": redact_text(str(e))}
    # Step 1: list models (cheap reachability + model-id check)
    try:
        models = [m.id for m in client.models.list().data]
    except Exception as e:
        return {"ok": False, "step": "models",
                "error": "Could not read the model list from the endpoint. Check the base URL and credentials, then try again.",
                "log_file": _log_llm_failure("test", e, operation='models', resource=base_url)}
    model_present = model_name in models if model_name else None
    # Step 2: tiny chat completion
    try:
        resp = client.chat.completions.create(
            model=model_name or (models[0] if models else ""),
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=8, temperature=0,
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        failure = get_reasoning_effort_error(e) or {
            "error": "The test request did not complete. Check the endpoint and model, then try again."}
        return {"ok": False, "step": "completion", **failure,
                "models": models, "model_present": model_present,
                "log_file": _log_llm_failure("test", e, operation='completion', resource=base_url)}
    return {"ok": True, "base_url": base_url, "model": model_name,
            "models": models, "model_present": model_present, "reply": reply,
            # Computed from the base_url actually tested (not the saved
            # llm_mode) so the caller can label this result correctly even
            # when testing a not-yet-saved profile.
            "is_remote": not is_local_llm_endpoint(base_url)}


class LlmModelsRequest(LLMConfig):
    api_key: str = "local"
    model_name: str = ""


@router.post("/api/llm/models")
async def llm_models(request: LlmModelsRequest):
    """The model ids the endpoint advertises (OpenAI-compatible /models), so the
    Setup tab can offer a picker. Errors are returned, not raised: an
    unreachable server is a normal state while the user is still typing."""
    url = _normalize_openai_base_url(request.base_url)
    if not url:
        raise HTTPException(status_code=400, detail="base_url is required")
    url = _normalize_and_validate_llm(request).base_url
    def fetch():
        from llm_provider import make_llm_client
        profile = request.model_dump()
        profile["base_url"] = url
        profile["api_key"] = _resolve_redacted_api_key(request.api_key, url)
        profile["provider_headers"] = _resolve_redacted_provider_headers(
            profile.get("provider_headers"), url)
        client = make_llm_client(profile, timeout=10, respect_profile_timeout=False)
        return sorted({m.id for m in client.models.list().data})
    try:
        return {"models": await asyncio.to_thread(fetch)}
    except Exception as exc:                                    # noqa: BLE001
        record_failure('llm_models_failed', exc, task='llm', resource=url)
        return {"models": [], "error": redact_text(str(exc))[:200]}

@router.post("/api/llm/test")
async def llm_test(profile: Optional[LLMConfig] = None):
    """Test LLM connectivity. Uses the posted profile if given (so the Setup tab
    can test before saving), otherwise the active config. Writes a log on failure."""
    if profile is not None and profile.base_url.strip():
        url = _normalize_openai_base_url(profile.base_url)
        profile_data = profile.model_dump()
        profile_data["base_url"] = url
        profile_data["api_key"] = _resolve_redacted_api_key(profile_data.get("api_key"), url)
        profile_data["provider_headers"] = _resolve_redacted_provider_headers(
            profile_data.get("provider_headers"), url)
    else:
        cfg = _load_llm_config()
        profile_data = cfg
    if not profile_data.get("base_url"):
        raise HTTPException(status_code=400, detail="No LLM base_url configured")
    state = process_state["llm_test"]
    claim_id = claim_gpu_task("llm_test")

    def probe():
        try:
            return _run_llm_test(profile_data)
        finally:
            release_gpu_task_claim("llm_test", claim_id)

    # Keep the worker alive if the HTTP caller disconnects: its completion
    # still occupies the GPU slot until the actual probe returns.
    try:
        worker = asyncio.create_task(asyncio.to_thread(probe))
    except BaseException:
        release_gpu_task_claim("llm_test", claim_id)
        raise
    return await asyncio.shield(worker)

# Endpoints

# Cache the stamped index.html so we don't re-read + re-string-replace the
# ~300 KB file on every page load. Keyed by (file mtime, build revision, asset
# version) so an edited file, a new build, or a changed static asset recomputes
# automatically.
_INDEX_HTML_CACHE = {"key": None, "html": None}
_ASSET_VERSION_CACHE = {"key": None, "version": None}


def _collect_asset_version_paths(static_dir):
    paths = [("index.html", os.path.join(static_dir, "index.html"))]
    for subdir, suffix in (("css", ".css"), ("js", ".js")):
        folder = os.path.join(static_dir, subdir)
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            if name.endswith(suffix):
                full_path = os.path.join(folder, name)
                if os.path.isfile(full_path):
                    paths.append((f"{subdir}/{name}", full_path))
    return paths


def _get_static_asset_version(static_dir):
    paths = _collect_asset_version_paths(static_dir)
    signature = []
    for rel_path, full_path in paths:
        try:
            st = os.stat(full_path)
        except OSError:
            continue
        signature.append((rel_path, st.st_mtime_ns, st.st_size))
    cache_key = (os.path.abspath(static_dir), tuple(signature))
    if _ASSET_VERSION_CACHE["key"] == cache_key and _ASSET_VERSION_CACHE["version"]:
        return _ASSET_VERSION_CACHE["version"]
    digest = hashlib.sha256()
    for rel_path, full_path in paths:
        try:
            with open(full_path, "rb") as handle:
                raw = handle.read()
        except OSError:
            continue
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(raw)).encode("ascii"))
        digest.update(b"\0")
        digest.update(raw)
        digest.update(b"\0")
    version = digest.hexdigest()[:12]
    _ASSET_VERSION_CACHE["key"] = cache_key
    _ASSET_VERSION_CACHE["version"] = version
    return version


@router.get("/")
async def read_index():
    # Stamp the page with the build it was served from so a tab left open across
    # a backend update can detect it is running stale frontend code (Phase 7).
    # Same runtime build source the backend reports at /api/system/stats.
    index_path = os.path.join(STATIC_DIR, "index.html")
    build = get_runtime_info(ROOT_DIR).get("short_revision") or ""
    # Keep the stale-tab meta tag empty when git metadata is unavailable so the
    # frontend never false-positives a mismatch, but still stamp a deterministic
    # content hash on "?v=" so browsers never mix stale cached scripts with
    # newly split files.
    asset_version = build or _get_static_asset_version(STATIC_DIR)
    try:
        mtime = os.path.getmtime(index_path)
    except OSError:
        mtime = None
    key = (mtime, build, asset_version)
    if _INDEX_HTML_CACHE["key"] != key:
        with open(index_path, encoding="utf-8") as handle:
            html = handle.read()
        # Replace only the meta-tag stamp, not the JS placeholder literal the
        # frontend compares against (a blanket replace would rewrite that guard
        # and permanently disable stale detection on served pages).
        html = html.replace('content="__APP_BUILD__"', f'content="{build}"', 1)
        # Cache-bust the split static/js/*.js files the same targeted way: only
        # the "?v=__APP_BUILD__" query placeholder is replaced, so a browser
        # that cached an old app-*.js after a deploy fetches the new one once
        # the served index.html carries the new build's query string.
        html = html.replace("?v=__APP_BUILD__", f"?v={asset_version}")
        _INDEX_HTML_CACHE["key"] = key
        _INDEX_HTML_CACHE["html"] = html
    return HTMLResponse(
        _INDEX_HTML_CACHE["html"],
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )

@router.get("/favicon.ico")
async def read_favicon():
    favicon_path = os.path.join(ROOT_DIR, "icon.png")
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon not found")

@router.get("/api/config")
async def get_config():
    default_config = {
        "llm": {
            "base_url": "http://localhost:11434/v1",
            "api_key": "local",
            "model_name": "richardyoung/qwen3-14b-abliterated:Q8_0"
        },
        "llm_mode": "local",
        "tts": TTSConfig().model_dump(),
        "prompts": {
            "system_prompt": "",
            "user_prompt": ""
        }
    }

    # A partial, empty, or corrupted config should not make the Setup page
    # unusable. The shared loader returns safe data plus warnings; merging here
    # supplies required sections without rewriting the damaged file during GET.
    load_result = load_app_config_result(CONFIG_PATH)
    if load_result.read_error is not None:
        # Defaults on the page would replace the real settings at the next save.
        raise_unreadable_settings(load_result.read_error)
    loaded_config = load_result.data
    config = {**default_config, **loaded_config}
    configured_presets = config.get("prompt_presets") or []
    config["prompt_presets"] = _builtin_prompt_presets() + [
        p for p in configured_presets if isinstance(p, dict) and not p.get("builtin")
    ]

    # Backfill any TTSConfig field missing from an existing on-disk config.json
    # (e.g. saved before pause_between_speakers_ms/pause_same_speaker_ms or some
    # other field existed) with that field's model default. save_config() always
    # writes every field via the pydantic model, so this only matters for a file
    # that hasn't been re-saved since a field was added - without it, GET would
    # silently omit fields the TTSConfig model promises always have a default.
    config["tts"] = {**TTSConfig().model_dump(), **(config.get("tts") or {})}

    # Ensure prompts section exists with defaults from file. Treat an explicit
    # null (config saved without a prompts field) the same as a missing key so
    # the dict-access branches below don't crash on None.
    if not config.get("prompts"):
        sys_prompt, usr_prompt = load_default_prompts()
        prompts = {"system_prompt": sys_prompt, "user_prompt": usr_prompt}
        try:
            rev_sys, rev_usr = load_review_prompts()
            prompts["review_system_prompt"] = rev_sys
            prompts["review_user_prompt"] = rev_usr
        except RuntimeError:
            pass
        try:
            per_sys, per_usr, per_adv = load_persona_prompts()
            prompts["persona_system_prompt"] = per_sys
            prompts["persona_user_prompt"] = per_usr
            prompts["persona_advanced_prompt"] = per_adv
        except RuntimeError:
            pass
        config["prompts"] = prompts
    else:
        if not config["prompts"].get("system_prompt") or not config["prompts"].get("user_prompt"):
            sys_prompt, usr_prompt = load_default_prompts()
            if not config["prompts"].get("system_prompt"):
                config["prompts"]["system_prompt"] = sys_prompt
            if not config["prompts"].get("user_prompt"):
                config["prompts"]["user_prompt"] = usr_prompt
        if not config["prompts"].get("review_system_prompt") or not config["prompts"].get("review_user_prompt"):
            try:
                rev_sys, rev_usr = load_review_prompts()
                if not config["prompts"].get("review_system_prompt"):
                    config["prompts"]["review_system_prompt"] = rev_sys
                if not config["prompts"].get("review_user_prompt"):
                    config["prompts"]["review_user_prompt"] = rev_usr
            except RuntimeError:
                pass  # review_prompts.txt missing or malformed — leave fields empty
        if not config["prompts"].get("persona_system_prompt") or not config["prompts"].get("persona_user_prompt") or not config["prompts"].get("persona_advanced_prompt"):
            try:
                per_sys, per_usr, per_adv = load_persona_prompts()
                if not config["prompts"].get("persona_system_prompt"):
                    config["prompts"]["persona_system_prompt"] = per_sys
                if not config["prompts"].get("persona_user_prompt"):
                    config["prompts"]["persona_user_prompt"] = per_usr
                if not config["prompts"].get("persona_advanced_prompt"):
                    config["prompts"]["persona_advanced_prompt"] = per_adv
            except RuntimeError:
                pass

    # Local/Remote LLM toggle: ensure mode + both profiles are present so the UI
    # can populate the toggle. Migrate older config.json (only had `llm`) by
    # seeding the local profile from the active section.
    config.setdefault("llm_mode", "local")
    if not config.get("llm_local"):
        config["llm_local"] = dict(get_config_local_profile(config))
    config.setdefault("llm_remote", None)
    config.setdefault("llm_remote_ssh", None)

    # Always include current_file (null when no state or file missing)
    config["current_file"] = None
    config["max_pause_ms"] = MAX_PAUSE_MS
    state_path = os.path.join(DATA_DIR, "state.json")
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                state = load_bounded(sf)
            if not isinstance(state, dict):
                raise ValueError("state.json must contain an object")
            input_path = state.get("input_file_path", "")
            if input_path is not None and not isinstance(input_path, str):
                raise ValueError("state.json input_file_path must be a string or null")
            if input_path and os.path.exists(input_path):
                config["current_file"] = os.path.basename(input_path)
        except (json.JSONDecodeError, ValueError) as e:
            _warn_corrupted_json("state", state_path, "ignoring current_file", e)

    # Precomputed drift-aware answer to "is the active LLM endpoint remote?"
    # so the frontend doesn't have to re-derive it from llm_mode alone (which
    # can drift from the actual active base_url) - see
    # lmstudio_settings.is_active_llm_remote. Resolved from the SAME active
    # profile a run uses, not from the `llm` mirror, which a benchmark's cached
    # concurrency, a hand edit or a script can leave pointing elsewhere (#2007).
    config["is_remote"] = is_active_llm_remote(config)
    # Same question for the profile a failover would switch TO, decided here
    # (Rule 15) so the frontend can warn before a run that might land on a
    # billed endpoint without the user having chosen it as active.
    other = get_failover_llm_config(config)
    other_mode = "remote" if config["llm_mode"] == "local" else "local"
    config["failover_is_remote"] = (is_billed_http_profile(other)
                                    and is_remote_llm(other_mode, other.get("base_url", "")))
    config["config_warnings"] = [
        {"field": warning.field, "message": warning.message}
        for warning in load_result.warnings
    ]
    config["config_needs_backup"] = load_result.needs_backup
    # What this host can do, for the page to grey out rather than fail on
    # click. Not a config field: AppConfig has no such key, so a save drops it.
    from tts_capabilities import get_tts_capability_modes
    config["capabilities"] = {"pause_resume": pause_resume_supported(),
                              "tts_modes": get_tts_capability_modes()}

    safe = _redact_config_secrets(config)
    # Benchmark receipts are machine evidence, not Setup inputs: they are kept
    # on disk by get_document_with_retained_cache across every save, so sending
    # them through the form only offers a stale copy a chance to overwrite a
    # newer measurement. Their raw body values never reach the browser.
    for section in _LLM_PROFILE_SECTIONS:
        value = safe.get(section)
        if isinstance(value, dict):
            for key in BENCHMARK_CACHE_KEYS:
                value.pop(key, None)
            if isinstance(value.get("provider_extra_body"), dict):
                # Exact text for the browser editor: its JSON.parse cannot hold
                # integers above 2^53. AppConfig ignores this helper on POST.
                value["provider_extra_body_json"] = json.dumps(value["provider_extra_body"],
                                                               indent=2)

    def _has_postable_identity(value):
        # Blank profiles are valid (an unused inactive slot keeps empty
        # strings and its own key); only a profile missing the required keys
        # cannot be POSTed back.
        return isinstance(value, dict) and all(
            key in value for key in ("base_url", "api_key", "model_name"))

    def _is_url_less_manual(value):
        return (isinstance(value, dict) and value.get("transport") == "manual"
                and not str(value.get("base_url") or "").strip())

    def _has_endpoint(value):
        return isinstance(value, dict) and bool(str(value.get("base_url") or "").strip())

    def _fill_partial_profile(section, saved, source=None):
        # An empty, neutral or key-only profile cannot be POSTed back as-is.
        # Fill the missing required fields from the public template so GET ->
        # Save round-trips, keeping a stored key only when its endpoint is
        # identifiable; a key with no endpoint is dropped, never guessed.
        # `source` supplies browser-safe values from the active runtime profile.
        template = dict(default_config["llm"])
        endpoint_bound = _has_endpoint(saved)
        values = safe.get(section) if source is None else source
        if isinstance(values, dict):
            template.update(values)
        safe[section] = template
        configured = bool(endpoint_bound and saved.get("api_key")) or (
            source is not None and source.get("api_key") == _REDACTED_SECRET)
        safe[section]["api_key_configured"] = configured
        if not endpoint_bound and source is None:
            safe[section]["api_key"] = template["api_key"]

    def _is_hydrated(section):
        value = safe.get(section)
        if _is_url_less_manual(value):
            return True
        # A normalized blank stub has every required key but empty values; it
        # must be hydrated even though it is postable by key name.
        return (isinstance(value, dict) and "api_key" in value
                and bool(str(value.get("base_url") or "").strip())
                and bool(str(value.get("model_name") or "").strip()))

    # Hydrate the mirror and the active named slot independently: the old early
    # return for a complete legacy mirror left a neutral active slot blank, so
    # the Setup form posted an unusable profile back. The inactive slot keeps
    # its own destination (including a deliberate blank) and only gains missing
    # required keys when it is a key-only stub.
    active_section = "llm_remote" if (config.get("llm_mode") or "local") == "remote" else "llm_local"
    inactive_section = "llm_local" if active_section == "llm_remote" else "llm_remote"
    runtime = get_active_llm_config(config)
    runtime_endpoint = get_api_key_endpoint(runtime.get("base_url")) if runtime else None
    bound_credential = (get_endpoint_credential_source(
        "llm", runtime_endpoint, loaded_config.get("llm"), loaded_config, config["llm_mode"])
        if runtime_endpoint else None)
    # A stored blank key is intentional and must survive hydration; only the
    # complete absence of a saved source calls for a public placeholder.
    saved_credential = bound_credential is not None
    runtime_safe = None
    if isinstance(runtime, dict):
        # Strip machine receipts BEFORE building the browser-safe copy. A
        # pre-digest receipt carried provider body values in plain text, which
        # otherwise leaked into the hydrated active slot again.
        public_runtime = {key: value for key, value in runtime.items()
                          if key not in BENCHMARK_CACHE_KEYS}
        runtime_safe = _redact_config_secrets({"llm": public_runtime})["llm"]
        if isinstance(runtime_safe.get("provider_extra_body"), dict):
            runtime_safe["provider_extra_body_json"] = json.dumps(
                runtime_safe["provider_extra_body"], indent=2)
    if runtime_safe is not None and not saved_credential:
        # Synthesized public placeholder, not a saved credential: a sentinel
        # here would make first setup unsaveable.
        runtime_safe["api_key"] = default_config["llm"]["api_key"]
        runtime_safe["api_key_configured"] = False

    if not _is_url_less_manual(safe.get("llm")) and not _is_hydrated("llm"):
        saved = loaded_config.get("llm")
        _fill_partial_profile("llm", saved,
                              source=runtime_safe if not _has_endpoint(saved) else None)
    if (isinstance(safe.get("llm"), dict) and not saved_credential
            and safe["llm"].get("api_key") == _REDACTED_SECRET and runtime_safe is not None):
        safe["llm"]["api_key"] = default_config["llm"]["api_key"]
        safe["llm"]["api_key_configured"] = False

    if (not saved_credential and _has_endpoint(safe.get(active_section))
            and not _is_url_less_manual(safe.get(active_section))):
        # The active slot was seeded from the default template, not from a
        # stored profile; a sentinel here would make first setup unsaveable.
        safe[active_section]["api_key"] = default_config["llm"]["api_key"]
        safe[active_section]["api_key_configured"] = False

    if (not _is_url_less_manual(safe.get(active_section))
            and not _is_hydrated(active_section)):
        saved = loaded_config.get(active_section)
        if _has_endpoint(saved):
            _fill_partial_profile(active_section, saved)
        elif runtime_safe is not None:
            # Preview derives its baseline from this same source decision.
            source_profile = loaded_config.get(
                get_hydrated_profile_source(loaded_config, active_section)) or runtime
            _fill_partial_profile(active_section, source_profile, source=runtime_safe)
        else:
            _fill_partial_profile(active_section, None)

    inactive = safe.get(inactive_section)
    if (isinstance(inactive, dict) and not _is_url_less_manual(inactive)
            and not _has_postable_identity(inactive)):
        had_endpoint = _has_endpoint(inactive)
        for key in ("base_url", "api_key", "model_name"):
            inactive.setdefault(key, default_config["llm"][key])
        if not had_endpoint:
            # A key with no endpoint cannot be bound to one: drop it rather
            # than leave an unresolvable sentinel in a valid Setup form.
            inactive["api_key"] = default_config["llm"]["api_key"]
            inactive["api_key_configured"] = False
    # Per displayed profile: an explicit No on an address Auto would treat as
    # on this GPU lets LLM work overlap audio. Admission keeps honouring it
    # (CPU-only servers, tunnels); Setup explains the overlap (#2119).
    safe["llm_local_address_marked_off_gpu"] = {
        mode: is_local_llm_marked_off_gpu(safe.get("llm_" + mode)) for mode in ("local", "remote")}
    return safe

@router.get("/api/default_prompts")
async def get_default_prompts():
    system_prompt, user_prompt = load_default_prompts()
    from cast_list import PROMPT as cast_whole_book_prompt, INCREMENTAL_PROMPT as cast_incremental_prompt
    pass1_system_prompt, pass1_user_prompt = load_segment_prompts()
    pass3_system_prompt, pass3_user_prompt = load_instruct_prompts()
    result = {
        "generation": GenerationConfig().model_dump(),
        "persona_reference_chars": PromptConfig().persona_reference_chars,
        "persona_allow_unknown_network_context": PromptConfig().persona_allow_unknown_network_context,
        "review_labels_only": PromptConfig().review_labels_only,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "cast_whole_book_prompt": cast_whole_book_prompt,
        "cast_incremental_prompt": cast_incremental_prompt,
        "pass1_system_prompt": pass1_system_prompt,
        "pass1_user_prompt": pass1_user_prompt,
        "pass3_system_prompt": pass3_system_prompt,
        "pass3_user_prompt": pass3_user_prompt,
    }
    from compact_pass1 import COMPACT_SYSTEM, COMPACT_USER_TEMPLATE
    result.update(pass1_compact_system_prompt=COMPACT_SYSTEM, pass1_compact_user_prompt=COMPACT_USER_TEMPLATE)
    for mode in ("gaps", "directed"):
        system, user = load_instruct_prompts(mode)
        result[f"pass3_{mode}_system_prompt"] = system
        result[f"pass3_{mode}_user_prompt"] = user
    try:
        review_sys, review_usr = load_review_prompts()
        result["review_system_prompt"] = review_sys
        result["review_user_prompt"] = review_usr
    except RuntimeError:
        pass
    try:
        persona_sys, persona_usr, persona_adv = load_persona_prompts()
        result["persona_system_prompt"] = persona_sys
        result["persona_user_prompt"] = persona_usr
        result["persona_advanced_prompt"] = persona_adv
    except RuntimeError:
        pass
    return result

def _normalize_and_validate_llm(profile: "LLMConfig") -> "LLMConfig":
    """Return a copy with a normalized, validated local/trusted base URL."""
    if not profile.base_url.strip():
        raise HTTPException(status_code=400, detail="LLM base_url is required")
    url = _normalize_openai_base_url(profile.base_url)
    try:
        _validate_local_llm_base_url(url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return profile.model_copy(update={"base_url": url}, deep=True)


def keep_unsent_fields(config: AppConfig, existing: dict) -> AppConfig:
    """A field the client did not send keeps its saved value.

    The Setup tab posts the sections it knows; anything it does not render
    (a three-pass temperature set by hand, a context-rescue window) arrived
    here as a pydantic default and was written over the saved value on every
    save. `model_fields_set` says which keys the client actually sent, so
    the merge is decided by the request, not by whether a value happens to
    equal its default."""
    merged = config
    for section in ("tts", "generation", "prompts", "llm_local", "llm_remote"):
        sent = getattr(config, section)
        saved = (get_config_local_profile(existing or {}) if section == "llm_local"
                 else (existing or {}).get(section))
        if sent is None or not isinstance(saved, dict):
            continue
        # This hidden response-format option is absent from the Setup form.
        # Other profile options (especially credential-bearing headers) remain
        # explicit inputs, rather than following an edit to another endpoint.
        preserved_fields = ({"structured_output"} if section.startswith("llm_")
                            else type(sent).model_fields)
        keep = {key: value for key, value in saved.items()
                if key not in sent.model_fields_set and key in preserved_fields}
        if keep:
            merged = merged.model_copy(update={section: sent.model_copy(update=keep)}, deep=False)
    if "prompt_presets" not in config.model_fields_set:
        saved_presets = (existing or {}).get("prompt_presets")
        if isinstance(saved_presets, list):
            merged = merged.model_copy(update={"prompt_presets": saved_presets}, deep=False)
    return merged


def get_config_to_save(config: AppConfig, existing: dict) -> AppConfig:
    """Return the exact validated Save proposal without writing or resetting.

    Callers hold the config lock while reading and using existing settings.
    """
    # Preserve hidden settings in each named profile before deriving the active
    # mirror. The old `llm` mirror may belong to the other mode after a switch.
    normalized_config = keep_unsent_fields(config.model_copy(deep=True), existing)
    if normalized_config.tts.design_text_min_chars > normalized_config.tts.design_text_max_chars:
        raise HTTPException(status_code=400, detail=(
            "Voice Design text length: the minimum is larger than the maximum."))

    # Normalize/validate whichever profiles were sent. The local/remote profiles
    # are persisted side-by-side so toggling never loses the other one's settings.
    if (normalized_config.llm_local is not None and normalized_config.llm_local.base_url.strip()
            and normalized_config.llm_local.transport != "manual"):
        normalized_config.llm_local = _normalize_and_validate_llm(normalized_config.llm_local)
    if (normalized_config.llm_remote is not None and normalized_config.llm_remote.base_url.strip()
            and normalized_config.llm_remote.transport != "manual"):
        normalized_config.llm_remote = _normalize_and_validate_llm(normalized_config.llm_remote)

    # Pick the active profile from the toggle, then mirror it into `llm` - the
    # section every consumer (review/generate/personas/nicknames) reads.
    active = (normalized_config.llm_remote if normalized_config.llm_mode == "remote"
              else normalized_config.llm_local)
    if active is None:
        raise HTTPException(status_code=400, detail=(
            f"llm_mode is '{normalized_config.llm_mode}' but no llm_{normalized_config.llm_mode} "
            f"profile was provided - refusing to save a config where llm_mode "
            f"and the active llm profile would disagree."))
    # The form mirrors the newly selected profile into llm. Its stored key
    # belongs to that named profile, not to the previously active mirror;
    # _restore_redacted_secrets resolves a sentinel by endpoint through the
    # shared resolver when the mirror itself points somewhere else.
    normalized_config.llm = active.model_copy(deep=True)
    normalized_config = _restore_redacted_secrets(normalized_config, existing)
    active = (normalized_config.llm_remote if normalized_config.llm_mode == "remote"
              else normalized_config.llm_local)
    # Manual transport has no endpoint to normalize or validate: every request
    # is handed to the operator instead of sent over HTTP, and a URL-less
    # profile is a deliberate, round-trippable configuration.
    normalized_config.llm = (active.model_copy(deep=True) if active.transport == "manual"
                             else _normalize_and_validate_llm(active))
    # The active attribution preset decides the variant the run uses;
    # derive the generation key from it (after the merge, so a preset the
    # client did not resend is still found) so the CLI agrees with Setup,
    # and refuse a preset whose template lost its placeholders.
    from attribution_prompt_variants import resolve_attribution_preset, validate_preset_texts
    try:
        variant, texts, _ = resolve_attribution_preset(normalized_config.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    problem = validate_preset_texts(variant, texts, check_braces=False)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    generation = normalized_config.generation or GenerationConfig()
    normalized_config.generation = generation.model_copy(
        update={"three_pass_attribute_prompt_variant": variant})
    return normalized_config


# Leave room for the config model and profile around a nested provider body.
_MAX_SETTINGS_JSON_DEPTH = _MAX_CONFIG_JSON_DEPTH


def _validate_settings_json(value, depth=0):
    """Reject depth and number errors before validation can echo input."""
    if depth > _MAX_SETTINGS_JSON_DEPTH:
        refuse_invalid_request_body()
    if isinstance(value, float) and not math.isfinite(value):
        raise HTTPException(status_code=400, detail="Settings contain a non-finite JSON number; use finite values only.")
    if isinstance(value, dict):
        if depth + 1 > _MAX_SETTINGS_JSON_DEPTH:
            refuse_invalid_request_body()
        for item in value.values():
            _validate_settings_json(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        if depth + 1 > _MAX_SETTINGS_JSON_DEPTH:
            refuse_invalid_request_body()
        for item in value:
            _validate_settings_json(item, depth + 1)


def refuse_invalid_request_body():
    raise HTTPException(status_code=400, detail="Settings contain invalid request-body JSON; no settings were applied.")


def validate_authoritative_raw(profile):
    """One controlled rule for a declared-authoritative provider-body editor.

    Any invalid shape is refused generically before the submitted model is
    formatted, so no submitted value can reach an error response. Auxiliary
    text without the explicit flag is ignored: structured input stays
    authoritative for ordinary API callers.
    """
    if not isinstance(profile, dict) or profile.get("provider_extra_body_raw") is not True:
        return
    raw = profile.get("provider_extra_body_json")
    if not isinstance(raw, str) or not raw.strip():
        refuse_invalid_request_body()
    try:
        parsed = loads_bounded(raw, max_depth=CONFIG_MAX_JSON_DEPTH)
    except (TypeError, ValueError, RecursionError):
        refuse_invalid_request_body()
    if not isinstance(parsed, dict):
        refuse_invalid_request_body()
    _validate_settings_json(parsed, depth=2)


def validate_submitted_raw_sections(payload):
    if isinstance(payload, dict):
        for section in _LLM_PROFILE_SECTIONS:
            validate_authoritative_raw(payload.get(section))


@router.post("/api/config/preview")
async def preview_config(proposed: Any = Body(...)):
    """Compare supported saved settings with the normalized Save proposal."""
    if not isinstance(proposed, dict):
        raise HTTPException(status_code=400, detail="Preview requires a settings object.")
    _validate_settings_json(proposed)
    validate_submitted_raw_sections(proposed)
    try:
        config = AppConfig.model_validate(proposed)
        return await asyncio.to_thread(_get_config_preview_sync, config)
    except AppError:
        raise   # the saved settings could not be read; the form is not at fault
    except (ValidationError, HTTPException) as error:
        # Validation errors can include submitted credentials or URL text.
        raise HTTPException(status_code=400, detail=(
            "Settings preview did not pass Save validation. Check the model profiles, "
            "prompt presets, number ranges and JSON fields; no settings were applied.")) from error


def _get_config_preview_sync(config):
    from config_change_preview import get_config_change_preview
    with file_lock(CONFIG_PATH):
        existing = load_app_config_result(CONFIG_PATH)
        if existing.read_error is not None:
            raise_unreadable_settings(existing.read_error)
        proposal = get_config_to_save(config, existing.data)
        return get_config_change_preview(existing, proposal, get_config_local_profile,
                                         exists=os.path.isfile(CONFIG_PATH))


def raise_unreadable_settings(error):
    """Report settings that could not be read, without calling them damaged."""
    refusal = file_access.get_file_refusal(error, CONFIG_PATH)
    if refusal is not None:
        failure = AppError(409, refusal.message, key=refusal.key, values=refusal.values)
        raise failure from error
    name = os.path.basename(CONFIG_PATH)
    raise AppError(409, f"The settings file {name} could not be read. Check its permissions, then try again.",
                   key="error.settings.unreadable", values={"name": name}) from error


def raise_settings_not_saved(problem, error=None):
    """Say why the settings file could not be read or replaced, and that nothing was saved."""
    name = os.path.basename(CONFIG_PATH)
    if problem.kind == file_access.IN_USE:
        raise AppError(409, f"The settings were not saved, because another program has the settings file {name} open. "
                       "Close that program, then save again.",
                       key="error.settings.file_in_use", values={"name": name}) from error
    if problem.kind == file_access.READ_ONLY:
        raise AppError(409, f"The settings were not saved, because the settings file {name} is read-only. "
                       'Clear "Read-only" in the properties of the file, then save again.',
                       key="error.settings.file_read_only", values={"name": name}) from error
    raise AppError(409, "The settings were not saved, because the system did not let the app read or change the "
                   f"settings file {name}. Check the permissions of the file and its folder, then save again.",
                   key="error.settings.file_denied", values={"name": name}) from error


@contextmanager
def translate_settings_file_errors():
    """Only a file problem becomes a refusal; a full disk and other faults stay as they are."""
    try:
        yield
    except OSError as error:
        problem = file_access.get_file_problem(error, CONFIG_PATH)
        if problem is None:
            raise
        raise_settings_not_saved(problem, error)


def load_config_for_save():
    """The saved settings, for a save. The caller holds the config lock.

    Unreadable settings refuse the save: a replacement would lose them.
    """
    existing = load_app_config_result(CONFIG_PATH)
    if existing.read_error is not None:
        with translate_settings_file_errors():
            raise existing.read_error
    return existing


def apply_config_save(existing, normalized_config):
    """The caller holds the config lock; preserve existing damaged-file backup policy."""
    with translate_settings_file_errors():
        if existing.needs_backup:
            try:
                backup_damaged_app_config(CONFIG_PATH)
            except OSError as exc:
                if file_access.get_file_problem(exc, CONFIG_PATH) is not None:
                    raise
                raise HTTPException(status_code=500, detail=(
                    f"Could not preserve damaged config before saving: {get_safe_error(exc)}")) from exc
        document = get_document_with_retained_cache(normalized_config.model_dump(), existing.data)
        atomic_json_write(document, CONFIG_PATH, allow_nonatomic_fallback=False)


def is_pronunciation_config_change(before, after):
    return (get_pronunciation_model_context(get_tts_model_settings(before)) !=
            get_pronunciation_model_context(get_tts_model_settings(after)))



def get_synthesis_window_model_context(settings):
    return get_enabled_synthesis_window_settings(settings.get("synthesis_windows"))


def is_synthesis_window_config_change(before, after):
    return (get_synthesis_window_model_context(get_tts_model_settings(before)) !=
            get_synthesis_window_model_context(get_tts_model_settings(after)))


def is_synthesis_execution_config_change(before, after, engine):
    saved = get_synthesis_execution_policy(before.get('tts', {}))
    proposed = get_synthesis_execution_policy(after.get('tts', {}))
    active = get_synthesis_execution_policy({key: getattr(engine, '_' + key, None) for key in proposed})
    return saved != proposed or engine is not None and active != proposed


def save_config_document(config):
    """Fence effective window policies and conditional pronunciation dependencies."""
    manager = project_manager
    bound = (isinstance(manager, ProjectManager) and
             os.path.abspath(manager.config_path) == os.path.abspath(CONFIG_PATH))
    with file_lock(CONFIG_PATH):
        existing = load_config_for_save()
        normalized = get_config_to_save(config, existing.data)
        if not bound:
            apply_config_save(existing, normalized)
            return False

    try:
        return apply_pronunciation_config_change(config, manager)
    except ValueError as error:
        raise_book_record_fault(error)
        raise HTTPException(status_code=409, detail=(
            "Settings could not be applied safely. Check saved book/config files and retry; "
            "affected lines may require regeneration.")) from error


def apply_pronunciation_config_change(config, manager):
    """Preserve unrelated saves; fence changed captured synthesis dependencies."""
    root = manager.root_dir
    # Inspect rules before consulting the engine: legacy saves must reach
    # reset even while a constructor holds its lock. Book ownership keeps rule
    # approval from racing the configuration write and reset.
    with allow_damaged_export_records(), ensure_book_state(root, recover=False):
        with manager._chunks_lock, file_lock(manager.chunks_path), file_lock(CONFIG_PATH):
            existing = load_config_for_save()
            normalized = get_config_to_save(config, existing.data)
            rows = []
            if (os.path.exists(manager.chunks_path) or
                    os.path.exists(get_chunk_status_journal_path(manager.chunks_path))):
                try:
                    rows = manager._get_saved_chunk_rows_locked()
                except ValueError:
                    if is_pronunciation_config_change(existing.data, normalized.model_dump()):
                        raise
                    # An unrelated save keeps the legacy damaged-chunks policy.
            dependent = any(is_pronunciation_settings_dependent(row) for row in rows)
            active_policy = getattr(manager.engine, "_synthesis_windows", None)
            windows_relevant = (
                get_synthesis_window_model_context(get_tts_model_settings(existing.data)) is not None or
                get_synthesis_window_model_context(get_tts_model_settings(normalized.model_dump())) is not None or
                isinstance(active_policy, dict) and active_policy.get("enabled") is True)
        before = manager.get_pronunciation_preview_settings()["settings"] if dependent or windows_relevant else None
        with file_lock(CONFIG_PATH):
            existing = load_config_for_save()
            normalized = get_config_to_save(config, existing.data)
            after = get_tts_model_settings(normalized.model_dump())
            requires_fence = (
                is_synthesis_execution_config_change(existing.data, normalized.model_dump(), manager.engine) or
                dependent and (is_pronunciation_config_change(existing.data, normalized.model_dump()) or
                               get_pronunciation_model_context(before) != get_pronunciation_model_context(after)) or
                is_synthesis_window_config_change(existing.data, normalized.model_dump()) or
                windows_relevant and get_synthesis_window_model_context(before) != get_synthesis_window_model_context(after))
            if not requires_fence:
                # Preserve legacy write failures and cached engines on failure.
                apply_config_save(existing, normalized)
        if not requires_fence:
            manager.reset_engine()
            return True

    with ensure_book_switch_allowed(operation="change synthesis window, recovery, speech verification or conditional pronunciation settings", hold_task_mutex=False):
        with ensure_book_state(root, timeout=0.25, recover=False), _gpu_lock:
            before = manager.get_pronunciation_preview_settings()["settings"]
            try:
                with manager._chunks_lock, file_lock(manager.chunks_path), file_lock(CONFIG_PATH):
                    existing = load_config_for_save()
                    normalized = get_config_to_save(config, existing.data)
                    after = get_tts_model_settings(normalized.model_dump())
                    if get_pronunciation_model_context(before) != get_pronunciation_model_context(after):
                        rows = (manager._get_saved_chunk_rows_locked()
                                if os.path.exists(manager.chunks_path) or
                                os.path.exists(get_chunk_status_journal_path(manager.chunks_path)) else [])
                        if any(is_pronunciation_settings_dependent(row) for row in rows):
                            # The lines lose their audio first, so refuse here if
                            # the settings cannot be saved after that (#3838).
                            problem = file_access.get_change_problem(CONFIG_PATH)
                            if problem is not None:
                                raise_settings_not_saved(problem)
                            manager._apply_pronunciation_settings_invalidation_locked(before, after)
                    apply_config_save(existing, normalized)
            except OSError as error:
                raise HTTPException(status_code=409, detail=(
                    "Settings could not be applied safely. Check saved book/config files and retry; "
                    "affected lines may require regeneration.")) from error
            manager.reset_engine()
            return True


async def ensure_finite_settings_body(request: Request):
    """Reject non-finite JSON before pydantic embeds it in an error response.

    Raw editor text is a JSON string at this point, so its contents are parsed
    here too. The refusal is field-independent: no submitted key, header, body
    value or property name can reach the response or a traceback.
    """
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return
    _validate_settings_json(payload)
    validate_submitted_raw_sections(payload)
    if isinstance(payload, dict) and isinstance(payload.get("prompts"), dict):
        from experimental_prompts import PromptTemplateBraceError, validate_user_prompt_templates
        saved = await asyncio.to_thread(load_app_config, CONFIG_PATH)
        try:
            validate_user_prompt_templates(
                payload["prompts"], prompt_presets=payload.get("prompt_presets"),
                saved_config=saved)
        except PromptTemplateBraceError as error:
            step, preset, allowed = error.step, error.preset, error.allowed
            raise AppError(
                422,
                f'{step} prompt preset "{preset}" has single curly braces ({{ and }}) '
                f"that are not a supported placeholder ({allowed}). If you included a "
                f"JSON example, double every brace like {{{{ and }}}}, then save again.",
                key="error.prompts.unescaped_braces",
                values={"step": step, "preset": preset, "allowed": allowed},
            ) from error


@router.post("/api/config", dependencies=[Depends(ensure_finite_settings_body)])
async def save_config(config: AppConfig):
    reset = await asyncio.to_thread(save_config_document, config)
    if not reset:
        await asyncio.to_thread(project_manager.reset_engine)
    return {"status": "saved"}


class ClearSynthesisRecoveryRequest(BaseModel):
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')


@router.post('/api/tts/recovery/clear')
async def clear_synthesis_recovery(request: ClearSynthesisRecoveryRequest):
    return await asyncio.to_thread(_clear_synthesis_recovery_sync, request.expected_book_token)


def _clear_synthesis_recovery_sync(expected_book_token):
    from book_state_transaction import get_book_operation_identity
    from editor_poll_snapshot import get_snapshot_digest
    from synthesis_recovery_cache import CACHE_DIRECTORY, RecoveryCacheStorage, RecoveryCacheUnavailable
    root = project_manager.root_dir
    with ensure_book_switch_allowed(operation='clear retained synthesis recovery windows', hold_task_mutex=False):
        with ensure_book_state(root, timeout=0.25), _gpu_lock:
            if get_snapshot_digest(get_book_operation_identity(root)) != expected_book_token:
                raise HTTPException(status_code=409, detail='Active book changed; reload Editor before clearing recovery windows.')
            removed = 0
            if os.path.lexists(os.path.join(root, CACHE_DIRECTORY)):
                try:
                    # The task/startup fence and book lock remain live across
                    # this admission. No audio-owner callback may reenter them.
                    with RecoveryCacheStorage(root, nullcontext) as storage:
                        with storage.read_transaction() as transaction:
                            keys = list(transaction.data['requests'])
                        for key in keys:
                            storage.retire_request(key)
                            removed += 1
                except (RecoveryCacheUnavailable, OSError) as error:
                    raise HTTPException(status_code=409, detail=(
                        'Recovery cache could not be cleared safely. Existing takes were kept; '
                        'damaged or unknown cache files require inspection.')) from error
            return {'status': 'cleared', 'removed_requests': removed, 'book_token': expected_book_token}
