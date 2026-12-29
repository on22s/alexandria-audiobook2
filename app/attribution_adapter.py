"""Is the attribution LoRA the server claims to have the one we configured?

WHAT THIS IS FOR. A distilled adapter measured +9.8 points cross-book on all
four gold sets (disagreement 149-73 in its favour) and +14.6 through the actual
deployment path - Q4_K_M base plus f16 LoRA served by llama.cpp. That is three
to six times the run-to-run spread of ~1.6-3.7 points seen on repeated
identical configurations, and it is the largest measured attribution gain in
this project.

The adapter lives in the SERVING layer. `llama-server` is started with `--lora`
and the scale is toggled through `POST /lora-adapters`, so the application does
not change - the server it points at does. What the application must gain is
the ability to say which adapter it expects and to NOTICE when that expectation
is not met.

WHY A LOUD CHECK RATHER THAN A QUIET DEFAULT. Without one, a server started
without the adapter, or with its scale at zero, answers every request perfectly
happily at BASE quality. Nothing fails. The book generates. It is simply 9.8
points worse and no artifact records why. That is the same shape as the seed
bug - a configured field silently ignored - which cost six contaminated
comparisons before anyone noticed by ear.

DELIBERATELY NOT A HARD GATE BY DEFAULT. `require=True` raises; the default
warns and returns the finding. A book half-generated overnight should not die
because a server was restarted without its adapter, but the run must carry the
fact.
"""
import json
import math
import urllib.error
import urllib.request
from urllib.parse import urlunsplit
from llama_server_identity import is_expected_adapter_path
from lmstudio_endpoint import get_http_probe_root, parse_http_probe_url

MAX_ADAPTER_RESPONSE_BYTES = 1024 * 1024


def _http_origin(parsed):
    port = parsed.port
    default_port = 443 if parsed.scheme == 'https' else 80
    return parsed.scheme, parsed.hostname, default_port if port is None else port


class _AdapterRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = parse_http_probe_url(newurl)
        if target is None:
            return None
        if req.has_header('Authorization'):
            source = parse_http_probe_url(req.full_url)
            if source is None or _http_origin(source) != _http_origin(target):
                return None
        normalized = urlunsplit((target.scheme.lower(), target.netloc,
                                 target.path, target.query, target.fragment))
        return super().redirect_request(req, fp, code, msg, headers, normalized)


def get_finite_adapter_scale(value):
    if isinstance(value, bool):
        raise ValueError('adapter scale must be a finite number')
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('adapter scale must be a finite number') from error
    if not math.isfinite(scale):
        raise ValueError('adapter scale must be a finite number')
    return scale


class AdapterError(RuntimeError):
    """The configured attribution adapter is not the one being served."""


def adapter_config(config):
    """-> {path, scale, expect} from app config, or None if not configured.

    Read from the same `llm_local` / `llm_remote` block as base_url, so the
    adapter travels with the endpoint it belongs to rather than sitting in a
    second place that can disagree with it.
    The path is the identity reported by that server, in its filesystem.
    """
    if not isinstance(config, dict):
        return None
    from lmstudio_settings import get_active_llm_config
    from llm_provider import (MissingAPIKeyError, get_effective_authorization,
                              resolve_client_api_key)
    block = get_active_llm_config(config)
    spec = block.get("attribution_adapter")
    if not isinstance(spec, dict):
        return None
    path = str(spec.get("path") or "").strip()
    if not path:
        return None
    # Resolve through the client helpers so an explicit Authorization header
    # wins and an unused api_key never becomes a bearer here. A genuinely
    # keyless hosted profile is a config failure, not a silent base-quality run:
    # carry it to check_adapter so a required adapter can refuse as AdapterError.
    try:
        api_key = resolve_client_api_key(block)
        authorization = get_effective_authorization(block)
        key_error = None
    except MissingAPIKeyError as error:
        api_key, authorization, key_error = "", None, str(error)
    return {"path": path,
            "scale": spec.get("scale", 1.0),
            "api_key": api_key,
            "authorization": authorization,
            "key_error": key_error,
            "expect": bool(spec.get("require", False))}


def served_adapters(base_url, timeout=10, api_key=None, authorization=None):
    """-> list of adapters llama.cpp reports, or None if it cannot be asked.

    None means UNKNOWN, not absent. An endpoint that does not implement
    /lora-adapters - LM Studio, Ollama - is not evidence that the adapter is
    missing, and treating it as such would cry wolf on every non-llama.cpp
    setup. `authorization` is the profile's effective credential and wins over
    a derived bearer when present.
    """
    root = get_http_probe_root(base_url)
    if root is None:
        return None
    try:
        headers = {}
        if authorization:
            headers['Authorization'] = authorization
        elif api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        request = urllib.request.Request(root + "/lora-adapters", headers=headers)
        opener = urllib.request.build_opener(_AdapterRedirectHandler())
        with opener.open(request, timeout=timeout) as fh:
            body = fh.read(MAX_ADAPTER_RESPONSE_BYTES + 1)
            if len(body) > MAX_ADAPTER_RESPONSE_BYTES:
                return None
            data = json.loads(body.decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None
    if isinstance(data, dict):
        data = data.get("lora_adapters") or data.get("adapters") or []
    return data if isinstance(data, list) else None


def check_adapter(config, base_url, require=None):
    """-> (ok, message). Never raises unless `require` is set and it fails.

    ok is True when the configured adapter is served at a non-zero scale, and
    also when no adapter is configured at all - that is a valid choice, not a
    fault.
    """
    from lmstudio_settings import get_active_llm_config
    if (get_active_llm_config(config) or {}).get("transport") == "manual":
        # Manual has no HTTP endpoint to probe. A retained hosted URL or a
        # legacy require flag cannot turn a human-in-the-loop run into an
        # outbound /lora-adapters request; required adapters stay fail-closed
        # for transports that really speak HTTP.
        return True, "attribution adapter not probed: Manual transport has no HTTP endpoint"
    from diagnostics import sanitize_url_for_display
    safe_url = sanitize_url_for_display(str(base_url or ""))
    spec = adapter_config(config)
    if spec is None:
        return True, "no attribution adapter configured"
    require = spec["expect"] if require is None else require

    if spec["key_error"]:
        msg = (f"cannot verify attribution adapter {spec['path']}: "
               f"{spec['key_error']}")
        if require:
            raise AdapterError(msg)
        return False, msg

    try:
        configured_scale = get_finite_adapter_scale(spec['scale'])
        if configured_scale <= 0:
            raise ValueError('configured scale must be positive')
    except ValueError as error:
        msg = f"cannot verify attribution adapter {spec['path']}: configured scale must be finite and positive"
        if require:
            raise AdapterError(msg) from error
        return False, msg

    served = served_adapters(base_url, api_key=spec['api_key'],
                             authorization=spec['authorization'])
    if served is None:
        msg = (f"cannot verify the attribution adapter: {safe_url} does not "
               f"answer /lora-adapters. Expected {spec['path']} "
               f"at scale {spec['scale']}.")
        if require:
            raise AdapterError(msg)
        return False, msg

    want = spec["path"]
    for entry in served:
        if not isinstance(entry, dict):
            continue
        if not is_expected_adapter_path(entry.get("path"), want):
            continue
        try:
            scale = get_finite_adapter_scale(entry.get("scale", entry.get("weight", 0)))
        except ValueError as error:
            msg = f"cannot verify attribution adapter {want}: server reported an invalid scale"
            if require:
                raise AdapterError(msg) from error
            return False, msg
        if scale <= 0:
            msg = (f"attribution adapter {want} is loaded but at scale "
                   f"{scale} - generation will run at BASE quality, which "
                   f"measured 9.8 points worse cross-book.")
            if require:
                raise AdapterError(msg)
            return False, msg
        return True, f"attribution adapter {want} serving at scale {scale}"

    names = [str(e.get("path") or e.get("id") or "?")
             for e in served if isinstance(e, dict)] or ["none"]
    msg = (f"attribution adapter {want} is NOT loaded; the server has "
           f"{', '.join(names)}. Generation would run at base quality.")
    if require:
        raise AdapterError(msg)
    return False, msg


def describe(config):
    """One line for an artifact or a log, so a run records what it expected."""
    spec = adapter_config(config)
    if spec is None:
        return "attribution_adapter=none"
    return (f"attribution_adapter={spec['path']} "
            f"scale={spec['scale']} require={spec['expect']}")
