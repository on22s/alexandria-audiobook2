"""Helpers for applying VRAM-safe LM Studio load settings via the `lms` CLI.

Background: a long batch_review run keeps the LLM loaded with a large KV
cache. Loading the model with a high `parallel` value multiplies that KV
cache and can exhaust GPU VRAM, crashing the display server (see the
VRAM watchdog in review_script.py for the runtime safety net). These
helpers let both the CLI script and the web UI force/inspect the
VRAM-safe load configuration (context 8192, parallel 1, full GPU offload).

Also covers the remote case: a LM Studio on a Thunder Compute GPU instance,
managed over SSH instead of the local `lms` CLI (see apply_remote_lmstudio_settings).

The runtime status and self-heal entry points live here. The helpers they use are in
the sylvaril_* modules (#4403), and this module re-exports the names that callers read.
"""

import json
from json_depth import CONFIG_MAX_JSON_DEPTH, loads_bounded
import hashlib
import ipaddress
import re
import shlex
import shutil
import subprocess
import threading
import time
import unicodedata
from weakref import WeakValueDictionary
from copy import deepcopy
from urllib.parse import urlparse
from typing import TYPE_CHECKING
from review_startup import get_safe_model_name
from utils import run_rocm_smi_json
from lmstudio_endpoint import (get_http_probe_root, get_lmstudio_endpoint_status,
                               open_no_redirect)
from sylvaril_token_budget import (
    TokenBudgetError, get_effective_max_tokens, get_next_retry_max_tokens,
)
from sylvaril_endpoint_url import (
    is_billed_http_profile, is_local_llm_endpoint, is_remote_llm, is_usable_llm_endpoint,
    normalize_llm_endpoint,
)
from sylvaril_profiles import (
    BENCHMARK_CACHE_KEYS, BENCHMARK_IDENTITY_KEY, get_active_llm_config, get_failover_llm_config,
    get_hydrated_profile_source, get_profile_neutral_values, get_profile_settings,
    get_saved_llm_profile, is_executable_failover_profile, is_profile_configured,
)
from sylvaril_benchmark_identity import (
    BENCHMARK_IDENTITY_VERSION, get_benchmark_destination, get_benchmark_identity,
    get_benchmark_identity_key, get_benchmark_target_slot, get_document_with_retained_cache,
    has_valid_benchmark_environment, is_benchmark_digest, is_qualified_concurrency_cache,
    json_values_equal, predigest_identity_matches,
)
from sylvaril_gpu_probe import (
    get_gpu_name_and_backend, get_local_gpu_info, get_local_vram_bytes,
    get_remote_gpu_name_and_backend,
)
from sylvaril_load_settings import get_safe_local_settings, is_lmstudio_status_optimized
from sylvaril_lms_status import (
    find_lms_binary, get_lmstudio_management_binding, get_lmstudio_status,
    get_remote_lmstudio_status,
)
from sylvaril_status_cache import (
    _status_cache_epoch_locked, ensure_remote_status_cache_entry,
    ensure_remote_status_key_lock, invalidate_local_status_cache,
    invalidate_remote_status_cache, is_local_status_cache_key, save_remote_status_cache,
    save_runtime_status_cache,
)
from sylvaril_lms_reload import (
    apply_lmstudio_settings, apply_remote_lmstudio_settings, ensure_remote_server_running,
    get_settings_failure_category,
)
from sylvaril_llama_props import PROPS_MAX_BYTES, PROPS_MISS_TTL_SECONDS, get_llama_cpp_status
import sylvaril_llama_props as _llama_props
import sylvaril_lms_reload as _lms_reload
import sylvaril_lms_status as _lms_status
import sylvaril_load_settings as _load_settings
import sylvaril_remote_shell as _remote_shell
import sylvaril_status_cache as _status_cache
from llm_runtime_facade import forward_llm_runtime_state as _forward_llm_runtime_state

if TYPE_CHECKING:
    from sylvaril_load_settings import DEFAULT_SETTINGS, IDEAL_SETTINGS, REMOTE_DEFAULT_SETTINGS, REMOTE_IDEAL_SETTINGS

# Private names explicitly imported by callers.
_LOCAL_VRAM_RESERVE_BYTES = _load_settings._LOCAL_VRAM_RESERVE_BYTES
_SettingsFailure = _lms_reload._SettingsFailure
_parse_lms_ps_output = _lms_status._parse_lms_ps_output
_props_miss_key = _llama_props._props_miss_key
_remote_server_bound = _lms_status._remote_server_bound
_ssh_run = _remote_shell._ssh_run
_validate_ssh_alias = _remote_shell._validate_ssh_alias

__all__ = (
    'BENCHMARK_CACHE_KEYS',
    'BENCHMARK_IDENTITY_KEY',
    'BENCHMARK_IDENTITY_VERSION',
    'CONFIG_MAX_JSON_DEPTH',
    'DEFAULT_SETTINGS',
    'IDEAL_SETTINGS',
    'PROPS_MAX_BYTES',
    'PROPS_MISS_TTL_SECONDS',
    'REMOTE_DEFAULT_SETTINGS',
    'REMOTE_IDEAL_SETTINGS',
    'TokenBudgetError',
    'WeakValueDictionary',
    'apply_lmstudio_settings',
    'apply_remote_lmstudio_settings',
    'deepcopy',
    'ensure_ideal_settings',
    'ensure_remote_server_running',
    'ensure_remote_status_cache_entry',
    'ensure_remote_status_key_lock',
    'find_lms_binary',
    'get_active_llm_config',
    'get_benchmark_destination',
    'get_benchmark_identity',
    'get_benchmark_identity_key',
    'get_benchmark_target_slot',
    'get_current_status',
    'get_document_with_retained_cache',
    'get_effective_max_tokens',
    'get_failover_llm_config',
    'get_gpu_name_and_backend',
    'get_http_probe_root',
    'get_hydrated_profile_source',
    'get_llama_cpp_status',
    'get_lmstudio_endpoint_status',
    'get_lmstudio_management_binding',
    'get_lmstudio_status',
    'get_local_gpu_info',
    'get_local_vram_bytes',
    'get_manual_runtime_status',
    'get_next_retry_max_tokens',
    'get_planned_ideal_settings',
    'get_planned_request_context',
    'get_profile_neutral_values',
    'get_profile_settings',
    'get_remote_gpu_name_and_backend',
    'get_remote_lmstudio_status',
    'get_remote_lmstudio_status_cached',
    'get_remote_runtime_status_cached',
    'get_runtime_status_cached',
    'get_safe_local_settings',
    'get_safe_model_name',
    'get_saved_llm_profile',
    'get_settings_failure_category',
    'has_valid_benchmark_environment',
    'hashlib',
    'invalidate_local_status_cache',
    'invalidate_remote_status_cache',
    'ipaddress',
    'is_active_llm_remote',
    'is_benchmark_digest',
    'is_billed_http_profile',
    'is_executable_failover_profile',
    'is_lmstudio_status_optimized',
    'is_local_llm_endpoint',
    'is_local_status_cache_key',
    'is_profile_configured',
    'is_qualified_concurrency_cache',
    'is_remote_llm',
    'is_usable_llm_endpoint',
    'json',
    'json_values_equal',
    'loads_bounded',
    'normalize_llm_endpoint',
    'open_no_redirect',
    'predigest_identity_matches',
    're',
    'run_rocm_smi_json',
    'save_remote_status_cache',
    'save_runtime_status_cache',
    'shlex',
    'shutil',
    'subprocess',
    'threading',
    'time',
    'unicodedata',
    'urlparse',
)

_forward_llm_runtime_state(__name__, {
    '_local_status_cache_epoch': _status_cache,
    '_remote_status_cache_epoch': _status_cache,
    '_remote_status_alias_epochs': _status_cache,
    '_remote_status_cache': _status_cache,
    '_remote_status_cache_lock': _status_cache,
    '_remote_status_key_locks': _status_cache,
    '_props_miss': _llama_props,
    '_props_miss_lock': _llama_props,
    'DEFAULT_SETTINGS': _load_settings,
    'IDEAL_SETTINGS': _load_settings,
    'REMOTE_DEFAULT_SETTINGS': _load_settings,
    'REMOTE_IDEAL_SETTINGS': _load_settings,
    '_VERIFIED_LOCAL_PROFILES': _load_settings,
})

# Distinguishes an omitted legacy argument from an explicitly resolved None:
# None is authoritative ("send no credential"), omission is just old-call shape.
_STATUS_UNSET = object()


def is_active_llm_remote(config):
    """Single source of truth for "will this config's runs go to a remote
    (billed) endpoint?".

    `is_remote_llm` answers "is THIS endpoint remote?", which still leaves the
    caller to have chosen the right endpoint - and choosing the wrong one is
    how the Setup page's cost warning came to be computed from the stale `llm`
    mirror (#2007): with llm_mode=local, a mirror still pointing at localhost
    while the active `llm_local` was a billed hosted endpoint, the prompt was
    skipped and the run then dialled the billed endpoint through
    `get_active_llm_config`. Resolving the active profile here means a caller
    cannot pass the mirror by accident.
    """
    config = config if isinstance(config, dict) else {}
    active = get_active_llm_config(config)
    if not is_billed_http_profile(active):
        return False
    return is_remote_llm(config.get("llm_mode") or "local", active.get("base_url", ""))


def get_remote_lmstudio_status_cached(ssh_alias, model_name, timeout=20):
    """Like get_remote_lmstudio_status, but reuses a result younger than
    _REMOTE_STATUS_CACHE_TTL seconds instead of making a fresh SSH round-trip.

    Multiple browser tabs each poll independently every 30s; without this,
    each poll across every open tab triggers its own live SSH call to the
    remote host just to refresh a status badge. This caps it to at most one
    SSH call per TTL window regardless of how many tabs are open.

    Keyed by (ssh_alias, model_name) - not just ssh_alias - so switching the
    configured model doesn't return a stale status computed for the
    previous one. The actual SSH call runs under a per-key lock (not the
    global _remote_status_cache_lock, which only ever guards the dict's own
    get/set) so concurrent requests for the SAME key block on one real SSH
    call, while requests for a DIFFERENT key aren't held up behind someone
    else's slow round-trip.
    """
    key = (ssh_alias, model_name)
    cached = ensure_remote_status_cache_entry(key)
    if cached:
        return cached[1]

    with ensure_remote_status_key_lock(key):
        cached = ensure_remote_status_cache_entry(key)
        if cached:
            return cached[1]
        with _status_cache._remote_status_cache_lock:
            epoch = _status_cache_epoch_locked(key)
        status = get_remote_lmstudio_status(ssh_alias, model_name, timeout=timeout)
        save_remote_status_cache(key, status, epoch)
        return deepcopy(status)


def get_remote_runtime_status_cached(base_url, ssh_alias, model_name, api_key=None,
                                     authorization=None):
    """Preserve the existing remote runtime-cache API."""
    return get_runtime_status_cached("remote", base_url, ssh_alias, model_name, api_key,
                                     authorization)


def get_runtime_status_cached(llm_mode, base_url, ssh_alias, model_name, api_key=None,
                              authorization=None):
    """Cache an explicitly requested UI runtime observation, including `/props`.

    The credential is part of the cache identity: a profile authenticating by
    a non-Bearer header must not inherit a probe made with an unrelated api_key.
    Only a digest is stored, never the header value itself.
    """
    from llm_provider import resolve_authorization_value
    api_key = resolve_authorization_value(api_key)
    authorization = resolve_authorization_value(authorization)
    remote = is_remote_llm(llm_mode, base_url)
    key = (ssh_alias, model_name, base_url,
           hashlib.sha256(repr((type(api_key).__name__, api_key,
                                type(authorization).__name__, authorization)).encode()).hexdigest()
           if (api_key is not None or authorization is not None) else None)
    if not remote:
        key = (None, *key[1:], "local-ui")
    cached = ensure_remote_status_cache_entry(key)
    if cached:
        return cached[1]
    with ensure_remote_status_key_lock(key):
        cached = ensure_remote_status_cache_entry(key)
        if cached:
            return cached[1]
        with _status_cache._remote_status_cache_lock:
            epoch = _status_cache_epoch_locked(key)
        status = get_current_status(llm_mode, base_url, model_name, ssh_alias, api_key=api_key,
                                    authorization=authorization)
        save_runtime_status_cache(key, status, epoch)
        return deepcopy(status)


def get_manual_runtime_status(llm_config):
    """Declared-limit serial status for Manual transport, with no HTTP at all."""
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config or {})
    return {"runtime": "manual", "available": False, "loaded": False,
            "context_length": limits.get("context_length"), "parallel": 1,
            "optimized": None, "management_verified": False,
            "management_reason": "Manual transport has no runtime to configure"}


def get_current_status(llm_mode, base_url, model_name, ssh_alias=None, use_cache=False,
                       api_key=_STATUS_UNSET, cache_local=False,
                       authorization=_STATUS_UNSET, llm_config=None):
    """Read runtime without reloads; cache_local opts the UI into bounded caching.

    Existing local worker reads stay live even when use_cache=True. An explicit
    `authorization` is the profile's effective credential and is used verbatim
    by the native endpoint probe (a profile may authenticate by header rather
    than by api_key).
    """
    from llm_provider import resolve_authorization_value
    api_key = (None if api_key is _STATUS_UNSET
               else resolve_authorization_value(api_key))
    authorization = (None if authorization is _STATUS_UNSET
                     else resolve_authorization_value(authorization))
    if (llm_config or {}).get("transport") == "manual":
        return get_manual_runtime_status(llm_config)
    remote = is_remote_llm(llm_mode, base_url)
    if use_cache and (remote or cache_local):
        return get_runtime_status_cached(llm_mode, base_url, ssh_alias, model_name,
                                         api_key, authorization)
    native = get_llama_cpp_status(base_url, model_name, api_key=api_key,
                                  authorization=authorization)
    if native is not None:
        return native
    endpoint = get_lmstudio_endpoint_status(base_url, model_name, api_key,
                                            authorization=authorization)
    if endpoint is None:
        return {"runtime": "unknown", "available": False, "loaded": False,
                "context_length": None, "parallel": None, "optimized": False,
                "management_verified": False,
                "management_reason": "endpoint native runtime could not be verified"}
    if remote and not ssh_alias:
        binding = (False, None, "remote API has no SSH management host")
    else:
        binding = get_lmstudio_management_binding(base_url, ssh_alias if remote else None)
    verified, port, reason = binding
    if verified:
        status = (get_remote_lmstudio_status(ssh_alias, model_name) if remote
                  else get_lmstudio_status(model_name))
    else:
        status = endpoint
    return {**status, "runtime": "lmstudio", "management_verified": verified,
            "management_port": port, "management_reason": reason}


def get_planned_ideal_settings(llm_mode, base_url, model_name, ssh_alias=None, api_key=None,
                               authorization=None):
    """Return the settings a subsequent ``ensure_ideal_settings`` will target.

    This is a pure sizing helper for preflight UIs: it reports the verified
    target without reloading a model. Runtime callers must still call
    ``ensure_ideal_settings`` before dispatching work and size against its
    fresh post-heal status.

    ``context_known`` is False only when the context is the conservative
    fallback for a runtime that neither reported one nor can be healed to one.
    """
    status = get_current_status(llm_mode, base_url, model_name, ssh_alias, api_key=api_key,
                                authorization=authorization)
    if status.get("runtime") == "llama.cpp" or not status.get("management_verified"):
        reported = status.get("ideal_context_length") or status.get("context_length")
        return {
            "context_length": reported or _load_settings.IDEAL_SETTINGS["context_length"],
            "context_known": bool(reported),
            "parallel": status.get("ideal_parallel") or status.get("parallel") or 1,
            "settings_reason": status.get("settings_reason") or "current settings or conservative fallback",
        }
    if is_remote_llm(llm_mode, base_url):
        return {"context_length": _load_settings.REMOTE_IDEAL_SETTINGS["context_length"],
                "context_known": True,
                "parallel": _load_settings.REMOTE_IDEAL_SETTINGS["parallel"],
                "settings_reason": "remote ideal profile"}
    return {
        "context_length": (status.get("ideal_context_length")
                           or _load_settings.IDEAL_SETTINGS["context_length"]),
        "context_known": True,
        "parallel": status.get("ideal_parallel") or _load_settings.IDEAL_SETTINGS["parallel"],
        "settings_reason": status.get("settings_reason") or "conservative fallback",
    }


def get_planned_request_context(config):
    """-> {context, known, parallel}: the one pre-run answer to "what context
    will this run size against?" for admission and preflight alike (Rule 15).

    Planned (post-heal) runtime, narrowed by the active profile's declared
    context. A fallback guess never narrows a declaration; when neither is
    known, `known` is False and `context` is that conservative guess, usable
    for sizing but not as evidence that a larger request fits.
    """
    from llm_provider import get_effective_authorization
    from llm_request_budget import get_request_limits
    llm = get_active_llm_config(config)
    if llm.get("transport") == "manual":
        # Manual transport has no runtime to read; only a declaration is known.
        planned = {"context_length": _load_settings.IDEAL_SETTINGS["context_length"],
                   "context_known": False, "parallel": 1}
    else:
        planned = get_planned_ideal_settings(
            config.get("llm_mode", "local"), llm.get("base_url", ""),
            llm.get("model_name", ""), config.get("llm_remote_ssh"),
            api_key=llm.get("api_key"), authorization=get_effective_authorization(llm))
    detected = planned["context_length"] if planned.get("context_known") else None
    context = get_request_limits(llm, detected)["context_length"]
    return {"context": int(context or planned.get("context_length") or 0),
            "known": bool(context),
            "parallel": max(1, int(planned.get("parallel") or 1))}


def ensure_ideal_settings(llm_mode, base_url, model_name, ssh_alias=None, api_key=None,
                          authorization=None, llm_config=None):
    """Self-heal LM Studio's load settings (local or remote) toward the ideal
    config (VRAM-safe locally, large-context remotely), then return the FRESH
    post-heal status so callers can size chunking/context decisions and the
    concurrency benchmark off live truth instead of each re-fetching it.

    Shared by review_script.py and find_nicknames.py instead of each
    hand-rolling its own copy of this branch.

    Returns (is_remote, status, message). status always has the
    {available, loaded, context_length, parallel, optimized} shape. Never
    raises - every call it makes is itself best-effort/non-raising.
    """
    if (llm_config or {}).get("transport") == "manual":
        return (False, get_manual_runtime_status(llm_config),
                "Manual transport: serial execution with declared limits; no runtime to configure.")

    is_remote = is_remote_llm(llm_mode, base_url)

    initial_status = get_current_status(
        llm_mode, base_url, model_name, ssh_alias, api_key=api_key,
        authorization=authorization)
    if initial_status.get("runtime") == "llama.cpp":
        return (is_remote, initial_status,
                "llama.cpp server - context %s, %s slot(s), fixed at "
                "launch. No LM Studio settings to apply."
                % (initial_status.get("context_length"),
                   initial_status.get("parallel")))

    if not initial_status.get("management_verified"):
        return is_remote, initial_status, "Settings were not applied: " + initial_status.get(
            "management_reason", "endpoint management ownership is unverified")

    if is_remote and not ssh_alias:
        return (True, initial_status,
                "Remote LLM endpoint - no SSH alias configured, cannot verify/apply ideal settings.")

    if is_remote:
        get_status = lambda: get_current_status(llm_mode, base_url, model_name, ssh_alias, api_key=api_key, authorization=authorization)
        apply_settings = lambda: apply_remote_lmstudio_settings(ssh_alias, model_name, ideal=True, port=initial_status["management_port"])
        label = "Remote LM Studio"
        ok_warning = ("Proceeding with whatever is currently loaded, which may truncate "
                      "responses or fail outright if the context is too small.")
    else:
        # ASK WHOSE SERVER THIS IS BEFORE CONFIGURING IT. A local endpoint is
        # not necessarily LM Studio - this project runs llama.cpp on 8090 for
        # every chain - and `lms` cannot configure a server it does not own.
        # Every unseen-book run on 2026-08-19 therefore logged "could not apply
        # ideal settings ... increases the risk of an out-of-memory crash",
        # which is both alarming and inapplicable: llama.cpp fixes its context
        # and slot count at launch, so there is nothing to apply and no risk to
        # warn about. get_llama_cpp_status already answers this question and
        # returns None for anything that is not llama.cpp (Rule 15) - the local
        # branch simply never asked it.
        get_status = lambda: get_current_status(llm_mode, base_url, model_name, ssh_alias, api_key=api_key, authorization=authorization)
        apply_settings = lambda: apply_lmstudio_settings(model_name, ideal=True)
        label = "LM Studio"
        ok_warning = ("The model may be running with a higher 'parallel'/context-length "
                      "configuration, which uses more VRAM per request and increases the "
                      "risk of an out-of-memory crash. The VRAM watchdog below will still "
                      "pause batches if usage gets too high, but if you hit OOM, restart "
                      "LM Studio and re-run.")

    model_label = get_safe_model_name(model_name)
    status = initial_status
    if status["loaded"] and status["optimized"]:
        return is_remote, status, f"{label}: {model_label} already loaded with ideal settings."

    # CLI output can include remote paths and arbitrary provider text.
    ok, message = apply_settings()
    status = get_status()
    if ok:
        if not (status.get("management_verified") and status.get("loaded") and status.get("optimized")):
            return is_remote, status, f"{label}: CLI reported reload, but fresh status did not verify ideal settings. {status.get('management_reason', '')}"
        return is_remote, status, f"{label}: Reloaded {model_label} with ideal settings."
    reason = get_settings_failure_category(message)
    if status["loaded"] and status["optimized"]:
        return (is_remote, status,
                f"{label}: could not reload ({reason}), but {model_label} is "
                f"already loaded with ideal settings - continuing.")
    return is_remote, status, f"{label}: WARNING - could not apply ideal settings ({reason}). {ok_warning}"
