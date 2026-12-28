"""Read LM Studio load state through the `lms` CLI. Nothing here changes a server.

Part of the lmstudio_settings split (#4403).
"""

import json
import shutil
import subprocess
from urllib.parse import urlparse

from sylvaril_endpoint_url import _ANY_IPV4_HOST, is_local_llm_endpoint
from sylvaril_remote_shell import _ssh_run, _validate_ssh_alias
import sylvaril_load_settings as _load_settings
from sylvaril_load_settings import get_safe_local_settings, is_lmstudio_status_optimized


def find_lms_binary():
    """Return the path to the `lms` CLI, or None if it isn't available."""
    return shutil.which("lms")


def _parse_lms_ps_output(stdout, model_name, ideal_settings):
    """Parse `lms ps --json` output and return the status dict for model_name.

    Result dict: {available, loaded, context_length, parallel, optimized}.
    Tries json.loads on the whole string first (the local, no-login-shell
    case always looks like this); only on failure falls back to scanning
    non-empty lines from the end, since a remote login shell (bash -lc)
    prints a decorative banner ahead of the real JSON output - this fallback
    keeps the local path's behavior identical while making the remote path
    robust to one stray trailing non-JSON line too.
    """
    models = None
    try:
        models = json.loads(stdout or "")
    except json.JSONDecodeError:
        for line in reversed([l for l in (stdout or "").splitlines() if l.strip()]):
            try:
                models = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    if not isinstance(models, list):
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}

    for m in models:
        if not isinstance(m, dict):
            continue
        if m.get("identifier") == model_name or m.get("modelKey") == model_name:
            context_length = m.get("contextLength")
            parallel = m.get("parallel")
            status = {"available": True, "loaded": True, "context_length": context_length,
                      "parallel": parallel}
            status["optimized"] = is_lmstudio_status_optimized(status, ideal_settings)
            return status

    return {"available": True, "loaded": False, "context_length": None,
            "parallel": None, "optimized": False}


def get_lmstudio_status(model_name):
    """Return current load status for model_name via `lms ps --json`.

    Result dict: {available, loaded, context_length, parallel, optimized}
    - available: whether the `lms` CLI could be found/run
    - loaded: whether the model is currently loaded
    - optimized: whether the loaded settings match IDEAL_SETTINGS
    """
    lms = find_lms_binary()
    if not lms:
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}

    try:
        result = subprocess.run([lms, "ps", "--json"], capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=15)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, UnicodeDecodeError):
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}

    if result.returncode != 0:
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}
    status = _parse_lms_ps_output(result.stdout, model_name, _load_settings.IDEAL_SETTINGS)
    ideal = get_safe_local_settings(model_name, status["loaded"])
    status["optimized"] = is_lmstudio_status_optimized(status, ideal)
    status.update({"ideal_context_length": ideal["context_length"],
                   "ideal_parallel": ideal["parallel"],
                   "settings_reason": ideal["reason"]})
    return status


def _remote_server_bound(ssh_alias, port, timeout=10):
    """Read whether this port has a network wildcard listener, not loopback.

    Recognize IPv4/IPv6 and ss's abbreviated wildcard spelling. This observes
    a listener, not end-to-end tunnel reachability or IPv6 dual-stack policy.
    SSH failure remains unknown (None); this function never starts anything.
    """
    try:
        result = _ssh_run(ssh_alias, "ss -tlnp", timeout=timeout, connect_timeout=10)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] in ("tcp", "tcp6"):
            fields = fields[1:]
        if len(fields) < 5 or fields[0] != "LISTEN":
            continue
        host, separator, listener_port = fields[3].rpartition(":")
        if (separator and listener_port == str(port)
                and host in (_ANY_IPV4_HOST, "*", "::", "[::]")):
            return True
    return False


def get_remote_lmstudio_status(ssh_alias, model_name, timeout=20, port=None):
    """Like get_lmstudio_status, but for a remote LM Studio reached over SSH
    (ssh_alias e.g. "tnr-0", from config.json's llm_remote_ssh).

    Result dict: {available, loaded, context_length, parallel, optimized} -
    "optimized" compares against REMOTE_IDEAL_SETTINGS, mirroring
    get_lmstudio_status's local IDEAL_SETTINGS comparison. Best-effort: never
    raises, returns available=False on any SSH/parse failure or if ssh_alias
    isn't configured.

    `loaded: True` here only means `lms ps` sees the model in memory - it
    does NOT mean the HTTP server is reachable (a server bound to
    127.0.0.1 or not running at all still reports a loaded model). Pass
    `port` to also get a `server_reachable` field; omitted by default so
    existing callers that don't have a port handy are unaffected.
    """
    if not ssh_alias:
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}

    try:
        result = _ssh_run(ssh_alias, "lms ps --json", timeout=timeout, connect_timeout=10)
    except (subprocess.TimeoutExpired, OSError):
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}

    if result.returncode != 0:
        return {"available": False, "loaded": False, "context_length": None,
                "parallel": None, "optimized": False}
    status = _parse_lms_ps_output(result.stdout, model_name, _load_settings.REMOTE_IDEAL_SETTINGS)
    if port is not None:
        status["server_reachable"] = _remote_server_bound(ssh_alias, port, timeout=timeout)
    return status


def get_lmstudio_management_binding(base_url, ssh_alias=None):
    """Verify a direct native endpoint against its configured CLI server."""
    try:
        url = urlparse(base_url)
        port = url.port or (443 if url.scheme == "https" else 80)
        if url.scheme not in ("http", "https") or url.path.rstrip("/") not in ("", "/v1"):
            return False, None, "proxied or invalid API root has no verified CLI binding"
        if ssh_alias:
            _validate_ssh_alias(ssh_alias)
            if is_local_llm_endpoint(base_url):
                return False, None, "forwarded loopback API has no verified SSH transport binding"
            config = subprocess.run(["ssh", "-G", ssh_alias], capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=5)
            proxies = [line.split(None, 1)[1].strip() for line in config.stdout.splitlines()
                       if line.lower().startswith("proxycommand ")]
            if any(proxy != "none" for proxy in proxies):
                return False, None, "custom SSH proxy transport has no verified direct API binding"
            hosts = [line.split(None, 1)[1].strip() for line in config.stdout.splitlines()
                     if line.lower().startswith("hostname ")]
            if (config.returncode != 0 or len(hosts) != 1
                    or hosts[0].lower().removesuffix(".") != (url.hostname or "").lower().removesuffix(".")):
                return False, None, "SSH destination does not match API hostname"
            result = _ssh_run(ssh_alias, "lms server status --json --quiet", timeout=10)
        else:
            if not is_local_llm_endpoint(base_url):
                return False, None, "nonlocal API has no management host"
            binary = find_lms_binary()
            if not binary:
                return False, None, "local lms CLI unavailable"
            result = subprocess.run([binary, "server", "status", "--json", "--quiet"],
                                    capture_output=True, encoding="utf-8", errors="replace", timeout=5)
        if result.returncode != 0:
            return False, None, "CLI server status failed"
        try:
            parsed = json.loads(result.stdout)
            document = parsed if isinstance(parsed, dict) else None
        except ValueError:
            document = None
        for line in reversed(result.stdout.splitlines()) if document is None else []:
            try:
                candidate = json.loads(line)
                if isinstance(candidate, dict):
                    document = candidate
                    break
            except ValueError:
                continue
        if (not document or document.get("running") is not True
                or type(document.get("port")) is not int or document["port"] != port):
            return False, None, "CLI server port does not match API endpoint"
        return True, port, "native API and direct CLI server binding verified"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False, None, "CLI management binding could not be verified"
