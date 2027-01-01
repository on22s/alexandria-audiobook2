import asyncio
import hashlib
import json
import os
import sys
import threading
import file_access
from json_depth import CONFIG_MAX_JSON_DEPTH, load_bounded, loads_bounded
from contextlib import nullcontext
from typing import Any, Optional
from core import (
    BoundedJSONRoute,
    AppError,
    get_task_lifecycle,
    CONFIG_PATH,
    DATA_DIR,
    ETA_TASKS,
    ROOT_DIR,
    RUN_HISTORY_DIR,
    STATIC_DIR,
    _compute_eta,
    _load_llm_config,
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
    ensure_book_switch_allowed,
    _gpu_lock,
)
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, StrictBool, StrictInt, ValidationError
from starlette.requests import ClientDisconnect
from config_settings import (
    AppConfig,
    GenerationConfig,
    LLMConfig,
    PromptConfig,
    PromptVariant,
    TTSConfig,
    load_app_config,
    load_app_config_result,
)
from cast_list_settings import DEFAULT_INCREMENTAL
from export_limits import MAX_PAUSE_MS
from external_tts_client import (
    ExternalTTSClient,
    get_clone_delivery_state,
    get_external_tts_urls,
    get_external_tts_settings,
)
from external_tts_capabilities import make_unknown_capability_report, UNAVAILABLE_ERROR
from default_prompts import load_default_prompts, load_instruct_prompts, load_segment_prompts
from llm_provider import get_effective_authorization, resolve_probe_api_key
from device_utils import get_available_gpu_device
from review_prompts import load_review_prompts
from diagnostics import redact_text
from review_startup import record_failure
from persona_prompts import load_persona_prompts
from lmstudio_settings import (
    get_lmstudio_status,
    apply_lmstudio_settings,
    is_remote_llm,
    get_failover_llm_config,
    apply_remote_lmstudio_settings,
    get_active_llm_config,
    get_current_status,
    is_active_llm_remote,
    is_billed_http_profile,
    get_hydrated_profile_source,
    BENCHMARK_CACHE_KEYS,
)
from utils import file_lock, run_rocm_smi_json, system_has_gpu
from run_history import get_run, list_runs
from runtime_info import get_runtime_info
from book_state_transaction import allow_damaged_export_records, ensure_book_state
from voice_storage import raise_book_record_fault
from chunk_status_journal import get_chunk_status_journal_path
from lora_evidence import get_tts_model_settings
from pronunciation import get_pronunciation_model_context, is_pronunciation_settings_dependent
from python_support import get_unsupported_python
from project import ProjectManager
from julie_config_secrets import (
    _LLM_PROFILE_SECTIONS,
    _REDACTED_SECRET,
    _normalize_and_validate_llm,
    _normalize_openai_base_url,
    _redact_config_secrets,
    _resolve_redacted_api_key,
    _resolve_redacted_provider_headers,
    get_api_key_endpoint,
    get_config_local_profile,
    get_config_to_save,
    get_endpoint_credential_source,
    keep_unsent_fields,
)
from julie_config_validation import (
    _get_config_preview_sync,
    _validate_settings_json,
    apply_config_save,
    ensure_finite_settings_body,
    get_synthesis_window_model_context,
    is_pronunciation_config_change,
    is_synthesis_execution_config_change,
    is_synthesis_window_config_change,
    load_config_for_save,
    raise_settings_not_saved,
    raise_unreadable_settings,
    refuse_invalid_request_body,
    validate_submitted_raw_sections,
)
from julie_llm_diagnostics import (
    _get_reload_failure,
    _log_llm_failure,
    _run_llm_test,
    _write_optimize_task_log,
)
from julie_gpu_stats import (
    _get_torch,
    get_gpu_stats,
    logger,
)

__all__ = [
    "get_lmstudio_status",
    "keep_unsent_fields",
]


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
    cast_aliases: StrictBool = DEFAULT_INCREMENTAL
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


def _get_ram_gb():
    """Return physical memory in GiB, including on minimal Linux installs."""
    try:
        import psutil
        total = psutil.virtual_memory().total
        if isinstance(total, int) and total > 0:
            return round(total / 1024 ** 3, 1)
    except (ImportError, OSError, AttributeError, RuntimeError, ValueError, LookupError, OverflowError) as error:
        logger.debug("Could not read physical memory via psutil: %s", error)

    if sys.platform != "linux":
        return None
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemTotal:"):
                    total_kib = int(line.split()[1])
                    return round(total_kib / 1_048_576, 1) if total_kib > 0 else None
    except (OSError, ValueError, IndexError, OverflowError) as error:
        logger.debug("Could not read physical memory via meminfo: %s", error)
    return None


@router.get("/api/system/stats")
def get_system_stats():
    """Return GPU memory, disk, and basic hardware statistics."""
    gpu = get_gpu_stats()
    has_space, free_gb = check_disk_space(ROOT_DIR, 1.0)

    cpu_count = os.cpu_count()
    ram_gb = _get_ram_gb()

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
            raw_logs = state.get('logs')
            eta: dict[str, Any] = _compute_eta(state) if lifecycle['running'] else {
                'logs': list(raw_logs) if isinstance(raw_logs, (list, tuple)) else []
            }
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
        # A swapped-in file can keep the old size and time, but not the file number (#4368).
        signature.append((rel_path, st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev))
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
    default_config: dict[str, Any] = {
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
        config["prompts"] = dict(config["prompts"])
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

    if not config["prompts"].get("voice_design_system_prompt"):
        from elinalise_persona_llm import VOICE_DESIGN_SYSTEM_PROMPT
        config["prompts"]["voice_design_system_prompt"] = VOICE_DESIGN_SYSTEM_PROMPT

    # Keep Setup in sync with the worker for legacy configs without
    # prompts.attribution_preset, "prompts": null, or a removed preset (#4739).
    from attribution_prompt_variants import resolve_attribution_preset
    try:
        _, _, resolved_preset = resolve_attribution_preset(loaded_config)
    except ValueError:
        resolved_preset = "michel2_full"
    config["prompts"]["attribution_preset"] = resolved_preset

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
        # The Voice Design preset family's default pair, named like every other family.
        from elinalise_persona_llm import VOICE_DESIGN_SYSTEM_PROMPT
        result["voice_design_system_prompt"] = VOICE_DESIGN_SYSTEM_PROMPT
        result["voice_design_user_prompt"] = persona_adv
    except RuntimeError:
        pass
    return result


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
