"""Run one command on a remote host over SSH.

Part of the lmstudio_settings split (#4403).
"""

import shlex
import subprocess


def _validate_ssh_alias(ssh_alias):
    """Raise OSError if ssh_alias is empty or could be parsed by `ssh` as an
    option rather than a literal hostname (e.g. starts with '-'). Raises
    OSError (not ValueError) specifically because every SSH-driving caller in
    this module already catches OSError for connection failures.
    """
    if not ssh_alias or ssh_alias.startswith("-"):
        raise OSError(f"Invalid SSH host alias: {ssh_alias!r}")


def _get_command_error(result, fallback):
    """Return the reason that lms or ssh gave. On Windows, an unreadable stream is None."""
    return (result.stderr or "").strip() or (result.stdout or "").strip() or fallback


def _ssh_run(ssh_alias, remote_cmd, timeout, connect_timeout=10):
    """Run remote_cmd on ssh_alias via `bash -lc`, returning the CompletedProcess.

    Shared by every remote helper below instead of each one re-building its
    own ssh argv list. Pre-quoting remote_cmd into a single argv element
    (rather than passing "bash", "-lc", remote_cmd as 3 separate argv
    elements) is required: ssh joins all args after the host with bare
    spaces and hands the result to the remote shell as one line, so 3 separate
    elements would let that join split remote_cmd's own `;`-separated
    statements apart, breaking any command after the first.

    lms and a remote shell write UTF-8, so every lms and ssh call here names it.
    Windows would decode the output in its ANSI code page (#3814).
    """
    _validate_ssh_alias(ssh_alias)
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={connect_timeout}",
         ssh_alias, "bash -lc " + shlex.quote(remote_cmd)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
