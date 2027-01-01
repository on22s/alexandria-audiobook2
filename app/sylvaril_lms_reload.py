"""Start an LM Studio server and reload a model with new load settings.

Part of the lmstudio_settings split (#4403).
"""

import re
import shlex
import subprocess

from sylvaril_remote_shell import _get_command_error, _ssh_run
import sylvaril_load_settings as _load_settings
from sylvaril_load_settings import get_safe_local_settings
from sylvaril_lms_status import _remote_server_bound, find_lms_binary, get_lmstudio_status
from sylvaril_status_cache import invalidate_local_status_cache, invalidate_remote_status_cache


def ensure_remote_server_running(ssh_alias, port, timeout=30):
    """Start LM Studio's server bound to 0.0.0.0:<port> on ssh_alias if it
    isn't already - `apply_remote_lmstudio_settings`'s `lms load` only
    loads a model into an already-running server; it never starts the
    server itself, so a stopped or localhost-only-bound server "succeeds"
    while staying unreachable through the forwarded tunnel.

    Returns (success, message). Never raises.
    """
    if isinstance(port, str):
        digits = port.strip().lstrip("0")
        if re.fullmatch(r"[0-9]+", port.strip()) and len(digits) <= 5:
            port = int(digits or "0")
    if type(port) is not int or not 1 <= port <= 65535:
        return False, "Invalid server port: expected an integer from 1 to 65535"
    if _remote_server_bound(ssh_alias, port, timeout=10):
        return True, f"Server already bound on a network wildcard at port {port}"
    remote_cmd = f"lms server start --port {port} --bind 0.0.0.0"
    try:
        result = _ssh_run(ssh_alias, remote_cmd, timeout=timeout, connect_timeout=15)
    except (subprocess.TimeoutExpired, OSError) as e:
        return False, f"SSH to '{ssh_alias}' failed: {e}"
    if result.returncode != 0:
        return False, _get_command_error(result, f"ssh exited {result.returncode}")
    return True, f"Started server on 0.0.0.0:{port}"


class _SettingsFailure(str):
    """Keep the original CLI message for the settings UI and a category for logs."""

    category: str

    def __new__(cls, message, category):
        result = super().__new__(cls, message)
        result.category = category
        return result


def get_settings_failure_category(message) -> str:
    """Return the bounded failure category for a settings reload failure."""
    return message.category if isinstance(message, _SettingsFailure) else "reload_failed"


def apply_lmstudio_settings(model_name, ideal=True, ttl=3600):
    """Reload model_name with either the VRAM-safe (ideal) or default settings.

    Best-effort: returns (success, message). Never raises.
    """
    lms = find_lms_binary()
    if not lms:
        return False, _SettingsFailure("lms CLI not found on PATH", "lms_missing")

    if ideal:
        status = get_lmstudio_status(model_name)
        settings = get_safe_local_settings(model_name, status["loaded"])
    else:
        settings = _load_settings.DEFAULT_SETTINGS

    invalidate_local_status_cache()
    try:
        # `lms load` refuses to load if a model is already loaded under the same
        # identifier, so drop any existing instance first. If unload fails (e.g.
        # the model is busy), the load below will likely fail too - remember that
        # so the failure message can explain why the old settings may still be
        # active instead of just reporting the load error in isolation.
        unload_failed = False
        try:
            unload_result = subprocess.run([lms, "unload", model_name], capture_output=True,
                                            encoding="utf-8", errors="replace", timeout=60)
            unload_failed = unload_result.returncode != 0
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
            unload_failed = True

        try:
            result = subprocess.run(
                [lms, "load", model_name,
                 "--context-length", str(settings["context_length"]),
                 "--parallel", str(settings["parallel"]),
                 "--gpu", str(settings["gpu"]),
                 "--identifier", model_name,
                 "--ttl", str(ttl),
                 "-y"],
                capture_output=True, encoding="utf-8", errors="replace", timeout=180
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, FileNotFoundError) as e:
            return False, _SettingsFailure(f"Failed to run lms load: {e}", f"lms_load_error:{type(e).__name__}")

        if result.returncode != 0:
            msg = _get_command_error(result, "lms load failed")
            if unload_failed:
                msg += (" (unloading the previously-loaded model also failed - "
                        "it may still be running with different settings)")
            return False, _SettingsFailure(msg, f"lms_load_exit_{result.returncode}")

        label = "VRAM-safe" if ideal else "default"
        detail = (f" ({settings['context_length']} context, parallel {settings['parallel']}; "
                  f"{settings.get('reason', 'fixed profile')})")
        return True, f"Reloaded {model_name} with {label} settings{detail}"

    finally:
        invalidate_local_status_cache()


def apply_remote_lmstudio_settings(ssh_alias, model_name, ideal=True, port=1234):
    """Reload model_name on a remote LM Studio host via SSH (`lms` over `tnr-N`).

    Returns (success, message). The forwarded OpenAI /v1 port can't change load
    settings, so we drive the remote `lms` CLI directly. Never raises. Unlike
    apply_lmstudio_settings, this intentionally does not pass `--ttl` - that's
    today's existing remote semantics, not an oversight.

    Ensures the server itself is bound to 0.0.0.0:<port> before loading -
    `lms load` only loads a model into an already-running server, so without
    this a stopped or localhost-only-bound server used to "succeed" here
    while staying unreachable through the forwarded tunnel.
    """
    server_ok, server_msg = ensure_remote_server_running(ssh_alias, port)
    if not server_ok:
        return False, _SettingsFailure(f"Could not start remote server: {server_msg}", "remote_server_start_failed")
    settings = _load_settings.REMOTE_IDEAL_SETTINGS if ideal else _load_settings.REMOTE_DEFAULT_SETTINGS
    # model_name is shlex.quote()'d (not hand-wrapped in '...') since it comes
    # from user-editable config with no character restrictions - a bare
    # f"'{model_name}'" would let an embedded single quote break out of the
    # intended argument and inject additional shell commands once bash -lc
    # evaluates remote_cmd on the remote host.
    quoted_model = shlex.quote(model_name)
    remote_cmd = (
        f"lms unload {quoted_model} >/dev/null 2>&1; "
        f"lms load {quoted_model} --context-length {settings['context_length']} "
        f"--parallel {settings['parallel']} --gpu max --identifier {quoted_model} -y"
    )
    try:
        result = _ssh_run(ssh_alias, remote_cmd, timeout=200, connect_timeout=15)
    except (subprocess.TimeoutExpired, OSError) as e:
        return False, _SettingsFailure(f"SSH to '{ssh_alias}' failed: {e}", f"ssh_error:{type(e).__name__}")
    if result.returncode != 0:
        message = _get_command_error(result, f"ssh exited {result.returncode}")
        return False, _SettingsFailure(message, f"ssh_exit_{result.returncode}")
    label = f"best ({_load_settings.REMOTE_IDEAL_SETTINGS['context_length']} ctx)" if ideal else "default"
    invalidate_remote_status_cache(ssh_alias)
    return True, f"Reloaded {model_name} on '{ssh_alias}' with {label} settings"
