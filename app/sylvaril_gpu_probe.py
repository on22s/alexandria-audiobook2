"""Read GPU identity and memory, here and on a remote host.

Part of the lmstudio_settings split (#4403).
"""

import shlex
import subprocess

from utils import run_rocm_smi_json
from sylvaril_remote_shell import _ssh_run


def get_local_gpu_info():
    """Return identity and memory from one unambiguous local GPU probe."""
    data = run_rocm_smi_json(["--showmeminfo", "vram", "--showproductname"],
                             rocm_smi_path="/opt/rocm/bin/rocm-smi", timeout=2)
    if data:
        if len(data) != 1:
            return None
        card = next(iter(data.values()))
        if not isinstance(card, dict):
            return None
        name = card.get("Card Series") or card.get("Card Model")
        backend = "rocm"
        try:
            total = int(card["VRAM Total Memory (B)"])
            used = int(card["VRAM Total Used Memory (B)"])
        except (KeyError, TypeError, ValueError):
            total, used = None, None
    else:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
            lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if result.returncode != 0 or len(lines) != 1:
                return None
            name, total_text, used_text = lines[0].rsplit(",", 2)
            backend = "cuda"
            try:
                total = int(total_text.strip()) * 1024 ** 2
                used = int(used_text.strip()) * 1024 ** 2
            except ValueError:
                total, used = None, None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
    name = name.strip() if isinstance(name, str) else None
    if not name or name == "N/A":
        return None
    if total is None or total <= 0 or used is None or not 0 <= used <= total:
        total, used = None, None
    return {"name": name, "backend": backend, "total": total, "used": used}


def get_local_vram_bytes():
    """Return memory only when the local device selection is unambiguous."""
    info = get_local_gpu_info()
    return (info["total"], info["used"]) if info and info["total"] is not None else None


def _gpu_name_from_probes(run):
    """SSH-compatible diagnostic logic for get_remote_gpu_name_and_backend.

    `run` is a callable(argv_list) -> CompletedProcess-like object with
    .returncode/.stdout, so the same probe logic works for a local
    subprocess.run and an SSH-wrapped one.

    Takes the LAST non-empty output line, not the first: a remote login
    shell (bash -lc) prints a decorative banner ahead of any command's real
    output (confirmed live - 4 lines of box-drawing before the actual
    "NVIDIA RTX A6000"), so the real answer is always the most recent line,
    never the first. Local memory/profile selection uses get_local_gpu_info
    instead; this remote diagnostic does not size local profiles.
    """
    try:
        result = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        lines = [l.strip() for l in (result.stdout or "").splitlines() if l.strip()]
        name = lines[-1] if lines else ""
        if result.returncode == 0 and name:
            return name, "cuda"
    except (OSError, IndexError, subprocess.TimeoutExpired):
        pass

    try:
        result = run(["rocm-smi", "--showproductname"])
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0 and result.stdout:
        # rocm-smi's JSON mode is handled by run_rocm_smi_json for local calls;
        # for the shared SSH-compatible path we just scan the plain-text output.
        for line in result.stdout.splitlines():
            if "Card series" in line or "Card model" in line:
                name = line.split(":", 1)[-1].strip()
                if name:
                    return name, "rocm"
    return None, None


def get_gpu_name_and_backend():
    """Return the identity selected by the same local policy as VRAM sizing."""
    info = get_local_gpu_info()
    return (info["name"], info["backend"]) if info else (None, None)


def get_remote_gpu_name_and_backend(ssh_alias):
    """Same as get_gpu_name_and_backend, but probes a remote host over SSH."""
    if not ssh_alias:
        return None, None

    def _run(argv):
        remote_cmd = " ".join(shlex.quote(a) for a in argv)
        return _ssh_run(ssh_alias, remote_cmd, timeout=15, connect_timeout=10)

    return _gpu_name_from_probes(_run)
