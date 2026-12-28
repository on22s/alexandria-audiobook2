"""Provider-specific options for OpenAI-compatible LLM endpoints.

The application sends its own decoding options on each completion.  A provider
may additionally require headers or body keys (for example a reasoning switch).
Keep that configuration in one wrapper so every generation path gets the same
profile settings, while a call's explicit options still take precedence.

The client factories live here. The parts they assemble are in the almanfi_* modules
(#4403), and this module re-exports the names that callers read.
"""

import errno
import json
import logging
import math
import os
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
import random
import re
import stat
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from urllib.parse import urlparse
import h11
import httpcore2
import httpx2
from json_depth import JSONDepthError, STATE_MAX_JSON_DEPTH, check_json_depth
from json_metadata import get_unique_json_object
from lmstudio_settings import is_local_llm_endpoint
from manual_llm_context import (ManualRequestCancelled, apply_manual_cancellation,
                                ensure_manual_request_active)
from almanfi_error_policy import (
    SERVING_EFFORT_LEVELS, classify_llm_error, get_reasoning_effort_error, get_retry_delay,
    is_failover_eligible,
)
from almanfi_script_refusals import (
    apply_script_split_policy, begin_script_attempt, is_transport_failure, read_script_refusal,
    record_script_response,
)
from almanfi_credentials import (
    MissingAPIKeyError, ResolvedCredential, get_effective_authorization, get_explicit_authorization,
    get_provider_headers, has_explicit_authorization_header, has_unresolved_authorization_reference,
    is_api_key_reference, is_authorization_header_unambiguous, is_official_openai_endpoint,
    resolve_api_key, resolve_authorization_value, resolve_client_api_key,
    resolve_historical_api_key, resolve_probe_api_key,
)
from almanfi_request_options import (
    ConfiguredOpenAI, adapt_request_for_reasoning_model, get_completion_extra_body,
    get_profile_timeout, get_provider_extra_body, is_openai_reasoning_model,
    merge_provider_extra_body,
)
from almanfi_failover import (
    FailoverClient, RunProfileChanged, RunRequestAdmissionError, get_run_fingerprint_identity,
    get_run_model_binding,
)
from almanfi_manual_transport import (
    MANUAL_DATA_DIR_ENV, MANUAL_DIR_NAME, ManualClient, get_manual_llm_data_dir,
    get_manual_process_identity, is_manual_request_owner_alive, manual_llm_dir,
    read_manual_pending_locked,
)
import almanfi_error_policy as _error_policy
import almanfi_json_limits as _json_limits
import almanfi_manual_transport as _manual_transport
import almanfi_script_refusals as _script_refusals
from llm_runtime_facade import forward_llm_runtime_state as _forward_llm_runtime_state

if TYPE_CHECKING:  # The facade below loads these two when they are first read.
    from openai import APIConnectionError
    from almanfi_sdk_client import _DeterministicErrorOpenAI as OpenAI

# Private names explicitly imported by callers.
_MAX_JSON_DEPTH = _json_limits._MAX_JSON_DEPTH
_MAX_MANUAL_JSON_DEPTH = _manual_transport._MAX_MANUAL_JSON_DEPTH
_PrefixReplayStream = _script_refusals._PrefixReplayStream
_decode_script_json_bytes = _script_refusals._decode_script_json_bytes
_find_http11_stream = _script_refusals._find_http11_stream
_find_in_memory_bytestream = _script_refusals._find_in_memory_bytestream
_is_deep_json_document = _json_limits._is_deep_json_document
_is_json_nesting_deeper_than = _json_limits._is_json_nesting_deeper_than
_iter_wrapped_streams = _script_refusals._iter_wrapped_streams
_open_manual_json_nofollow = _manual_transport._open_manual_json_nofollow
_peek_http11_body = _script_refusals._peek_http11_body
_read_bounded_script_response_body = _script_refusals._read_bounded_script_response_body
_read_manual_json_locked = _manual_transport._read_manual_json_locked

__all__ = (
    'APIConnectionError',
    'ConfiguredOpenAI',
    'ContextVar',
    'FailoverClient',
    'JSONDepthError',
    'MANUAL_DATA_DIR_ENV',
    'MANUAL_DIR_NAME',
    'ManualClient',
    'ManualRequestCancelled',
    'MissingAPIKeyError',
    'OpenAI',
    'ResolvedCredential',
    'RunProfileChanged',
    'RunRequestAdmissionError',
    'SERVING_EFFORT_LEVELS',
    'STATE_MAX_JSON_DEPTH',
    'SimpleNamespace',
    'adapt_request_for_reasoning_model',
    'apply_manual_cancellation',
    'apply_script_split_policy',
    'begin_script_attempt',
    'check_json_depth',
    'classify_llm_error',
    'contextmanager',
    'deepcopy',
    'ensure_manual_request_active',
    'errno',
    'get_completion_extra_body',
    'get_completion_sampling_options',
    'get_effective_authorization',
    'get_explicit_authorization',
    'get_manual_llm_data_dir',
    'get_manual_process_identity',
    'get_profile_timeout',
    'get_provider_extra_body',
    'get_provider_headers',
    'get_reasoning_effort_error',
    'get_retry_delay',
    'get_run_fingerprint_identity',
    'get_run_model_binding',
    'get_unique_json_object',
    'h11',
    'has_explicit_authorization_header',
    'has_unresolved_authorization_reference',
    'httpcore2',
    'httpx2',
    'is_api_key_reference',
    'is_authorization_header_unambiguous',
    'is_failover_eligible',
    'is_local_llm_endpoint',
    'is_manual_request_owner_alive',
    'is_official_openai_endpoint',
    'is_openai_reasoning_model',
    'is_transport_failure',
    'json',
    'logging',
    'make_llm_client',
    'make_run_client',
    'manual_llm_dir',
    'math',
    'merge_provider_extra_body',
    'os',
    'random',
    're',
    'read_manual_pending_locked',
    'read_script_refusal',
    'record_script_response',
    'resolve_api_key',
    'resolve_authorization_value',
    'resolve_client_api_key',
    'resolve_historical_api_key',
    'resolve_probe_api_key',
    'stat',
    'suppress',
    'threading',
    'time',
    'urlparse',
)

# `OpenAI` is the one client constructor for the whole app, so the retry policy in
# almanfi_sdk_client cannot be bypassed by a caller reaching for the bare SDK class.
# Tests patch this name. The SDK takes about 200 ms to import, so these names load it
# when they are first read, not when the app starts (#4396).
_facade = _forward_llm_runtime_state(__name__, {
    '_manual_request_owners': _manual_transport,
    '_manual_request_owners_lock': _manual_transport,
    '_REASONING_EFFORT_MESSAGES': _error_policy,
    '_script_attempt': _script_refusals,
}, {
    'APIConnectionError': ('openai', 'APIConnectionError'),
    'OpenAI': ('almanfi_sdk_client', '_DeterministicErrorOpenAI'),
    '_DeterministicErrorOpenAI': ('almanfi_sdk_client', '_DeterministicErrorOpenAI'),
    '_SDKOpenAI': ('almanfi_sdk_client', '_SDKOpenAI'),
})


def make_run_client(config, active_llm_config, timeout):
    """The client a generation run should use: the active profile's, wrapped
    with the failover profile's when `llm_failover` is on and the other profile
    is configured (lmstudio_settings.get_failover_llm_config decides which)."""
    from lmstudio_settings import get_failover_llm_config
    primary = make_llm_client(active_llm_config, timeout)
    other = get_failover_llm_config(config)
    if not other:
        return primary
    mode = (config.get("llm_mode") or "local")
    try:
        secondary = make_llm_client(other, timeout)
    except BaseException:
        primary.close()
        raise
    return FailoverClient(primary, str(active_llm_config.get("model_name", "")).strip(),
                          secondary, str(other.get("model_name", "")).strip(),
                          primary_label=mode,
                          secondary_label="remote" if mode == "local" else "local",
                          secondary_config=other, ssh_alias=config.get("llm_remote_ssh"))


def get_completion_sampling_options(client, request, *, run_profile_index=None):
    """Predict sampling for a planned profile, or return None for manual input.

    Applies the same profile body defaults and reasoning-model adaptation as
    `_ConfiguredCompletions.create`, without pacing, admission, or a provider
    request. `run_profile_index` selects the failover profile to predict;
    without it the active profile is used. The supplied fields describe
    sampling only. On the secondary profile its model replaces the caller's
    primary model name, so a post-failover prediction cannot use the wrong
    adapter.
    """
    request = dict(request)
    seen = set()
    while client is not None and id(client) not in seen:
        seen.add(id(client))
        if isinstance(client, ManualClient):
            return None
        if isinstance(client, FailoverClient):
            index = (client.get_active_profile_index() if run_profile_index is None
                     else run_profile_index)
            client, model, _ = client._pair[index]
            run_profile_index = None
            if index == 1:
                request["model"] = model
            continue
        if isinstance(client, ConfiguredOpenAI):
            request["extra_body"] = get_completion_extra_body(client._provider_extra_body, request)
            request = adapt_request_for_reasoning_model(request)
            client = client._client
            continue
        break
    return adapt_request_for_reasoning_model(request)


def make_llm_client(llm_config, timeout, respect_profile_timeout=True):
    """Create an OpenAI-compatible client with the profile's provider options."""
    llm_config = llm_config or {}
    # Declared limits only: no runtime probe here. Construction stays pure and
    # cacheable on config alone; detected context reaches each call through
    # its params (ensure_run_request_params / context_length) instead.
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config)
    limits = limits if any(limits.values()) else None
    if llm_config.get("transport") == "manual":
        client = ManualClient(get_manual_llm_data_dir())
        return ConfiguredOpenAI(client, get_provider_extra_body(llm_config), limits=limits) if limits else client
    from lmstudio_settings import normalize_llm_endpoint
    endpoint = normalize_llm_endpoint(llm_config.get("base_url"))
    client = _facade.OpenAI(
        base_url=endpoint or llm_config.get("base_url", "http://localhost:11434/v1"),
        api_key=resolve_client_api_key(llm_config),
        timeout=(get_profile_timeout(llm_config, timeout)
                 if respect_profile_timeout else timeout),
        default_headers=get_provider_headers(llm_config) or None,
    )
    return ConfiguredOpenAI(
        client, get_provider_extra_body(llm_config),
        request_interval_seconds=llm_config.get("request_interval_seconds", 0), limits=limits)
