"""Read what a llama.cpp server has loaded, from its /props route.

Part of the lmstudio_settings split (#4403).
"""

import json
import hashlib
import threading
import time

from lmstudio_endpoint import get_http_probe_root, open_no_redirect

# /props probe misses, scoped to origin + effective credential: a server that
# answers one profile may refuse another, and the digest must never be the
# credential itself. See get_llama_cpp_status.
PROPS_MISS_TTL_SECONDS = 600
PROPS_MAX_BYTES = 1 << 20
_props_miss = {}
_props_miss_lock = threading.Lock()


def _props_miss_key(origin, api_key=None, authorization=None):
    """One cache scope per origin and wire Authorization, never plaintext."""
    credential = (authorization if authorization else
                  (f'Bearer {api_key}' if api_key else None))
    digest = hashlib.sha256(repr((type(credential).__name__, credential)).encode()).hexdigest()
    return (origin, digest)


def get_llama_cpp_status(base_url, model_name, timeout=5, api_key=None, authorization=None):
    """-> a status dict if `base_url` is llama.cpp, else None.

    WHY THIS EXISTS. `get_lmstudio_status` asks `lms ps`, which is the right
    instrument for LM Studio and the wrong one for anything else. Against the
    llama.cpp server this project actually runs it reported

        {"available": true, "loaded": false, "context_length": null,
         "parallel": null, "optimized": false}

    for a model answering in 0.2 seconds - reading "LM Studio does not know
    about this" as "the model is not loaded". The Setup tab has therefore shown
    an unloaded, unoptimized model on every single load.

    llama.cpp answers /props, which LM Studio does not serve, and that response
    carries the truth this was guessing at: the served alias, the real context
    length, and the slot count. So the honest answer is available rather than a
    third "not applicable" - a llama.cpp server knows exactly what it has
    loaded, it was simply never asked.

    Returns None - not a status - when /props does not answer, so an LM Studio
    endpoint falls through to the LM Studio path untouched.
    """
    import urllib.error
    import urllib.request

    root = get_http_probe_root(base_url)
    if root is None:
        return None
    # An endpoint that is not llama.cpp stays not-llama.cpp: the Setup tab
    # polls status every ~30 s per open tab, and against an OpenAI-compatible
    # gateway every poll was a fresh GET /props answered 404 - hundreds in a
    # row in one user's proxy log (2026-09-17). Remember the miss per URL for
    # a while instead of asking again on every poll.
    from llm_provider import resolve_authorization_value
    api_key = resolve_authorization_value(api_key)
    authorization = resolve_authorization_value(authorization)
    miss_key = _props_miss_key(root, api_key, authorization)
    with _props_miss_lock:
        missed_at = _props_miss.get(miss_key)
    if missed_at is not None and time.monotonic() - missed_at < PROPS_MISS_TTL_SECONDS:
        return None
    # Same credential precedence as the LM Studio endpoint probe: an explicit
    # Authorization header wins verbatim, otherwise a bearer comes from api_key.
    headers = {}
    if authorization:
        headers['Authorization'] = authorization
    elif api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    try:
        props_request = urllib.request.Request(root + "/props", headers=headers)
        with open_no_redirect(props_request, timeout=timeout) as response:
            payload = response.read(PROPS_MAX_BYTES + 1)
            if len(payload) > PROPS_MAX_BYTES:
                return None
            props = json.loads(payload)
    except urllib.error.HTTPError as exc:
        # Cache an unsupported route, not a loading server, rate limit, auth
        # failure or gateway outage. Those do not identify the runtime.
        if exc.code in (404, 405, 501):
            with _props_miss_lock:
                _props_miss[miss_key] = time.monotonic()
        return None
    except Exception:                                       # noqa: BLE001
        return None
    if not isinstance(props, dict) or "default_generation_settings" not in props:
        with _props_miss_lock:
            _props_miss[miss_key] = time.monotonic()
        return None
    with _props_miss_lock:
        _props_miss.pop(miss_key, None)

    generation = props.get("default_generation_settings") or {}
    context = generation.get("n_ctx")
    slots = props.get("total_slots")
    alias = props.get("model_alias")
    # A served alias that is not the configured model is a REAL mismatch and
    # must not be reported as "loaded" - that is how a run gets scored against
    # a model nobody meant to use.
    expected = {model_name, str(model_name).rsplit("/", 1)[-1]}
    return {
        "available": True,
        "loaded": bool(context) and alias in expected,
        "context_length": context,
        "parallel": slots,
        # LM Studio's notion of "optimized" is its own load settings; llama.cpp
        # is configured at launch and has no equivalent, so None means "not a
        # question that applies here" rather than "no".
        "optimized": None,
        "runtime": "llama.cpp",
        "server_alias": alias,
        "build": props.get("build_info"),
        "model_path": props.get("model_path"),
        "model_ftype": props.get("model_ftype"),
        "reasoning_format": (generation.get("params") or {}).get("reasoning_format"),
        "ideal_context_length": context,
        "ideal_parallel": slots,
        "settings_reason": "llama.cpp is configured at launch, not reloaded",
    }
