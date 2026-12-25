"""Verified local and Thunder observations for benchmark fingerprints."""

from concurrent.futures import ThreadPoolExecutor

import json
import os
from pathlib import Path
import posixpath
import platform
import re
import shlex
import stat
import subprocess
import sys
import time

from benchmark_core import build_environment_fingerprint
from lmstudio_settings import (_ssh_run, get_gpu_name_and_backend,
                               get_lmstudio_status,
                               get_remote_gpu_name_and_backend,
                               get_remote_lmstudio_status)
from runtime_info import get_runtime_info, RUNTIME_PACKAGES
from benchmark_environment_identity import _get_local_worktree_identity
from utils import (atomic_json_write, file_lock, get_app_storage_path,
                   get_runtime_data_dir, is_path_inside, safe_load_json)
from voicelab_settings import get_voicelab_python

BASELINE_STALE_SECONDS = 24 * 60 * 60
REMOTE_STATUS_BEGIN = "ALEXANDRIA_BENCHMARK_GIT_STATUS_BEGIN"
REMOTE_STATUS_END = "ALEXANDRIA_BENCHMARK_GIT_STATUS_END"

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT_DIR = os.path.dirname(_APP_DIR)
_PYTHON_BINARY_NAME_RE = re.compile(
    r"python(?:\d+(?:\.\d+)*t?)?\.exe\Z" if os.name == "nt"
    else r"python(?:\d+(?:\.\d+)*t?)?\Z",
    re.IGNORECASE,
)
_MACHO_MAGIC_HEADERS = frozenset((
    b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xce",
    b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
))
_FORBIDDEN_DATA_SUBDIRS = (
    "uploads",
    "lora_datasets",
    "lora_models",
    "builtin_lora",
    "dataset_builder",
    "designed_voices",
    "clone_voices",
    "voicelines",
    "preparer_output",
    "scripts",
    "reports",
    os.path.join("logs", "api"),
    "run_history",
    "evaluation_reviews",
)
_LOCAL_PYTHON_ENV_VARS = (
    "ALEXANDRIA_ROCM_PYTHON",
    "ALEXANDRIA_PREPARER_PYTHON",
    "ALEXANDRIA_QWEN_PYTHON",
    "ALEXANDRIA_SIBLING_PYTHON",
)
_PROJECT_VENV_RELPATHS = (
    os.path.join("app", "env"),
    "preparer_env",
    "qwen-env",
)


def _has_control_or_nul(value):
    return any(ord(char) < 32 or ord(char) == 127 for char in value)


def _is_path_lexically_inside(path, base_dir):
    """Check path containment without following symlinks on the leaf."""
    norm_base = os.path.normcase(os.path.abspath(base_dir))
    norm_path = os.path.normcase(os.path.abspath(path))
    prefix = norm_base if norm_base.endswith(os.sep) else norm_base + os.sep
    return norm_path == norm_base or norm_path.startswith(prefix)


def _is_in_forbidden_dir(path, forbidden_dirs):
    """Reject paths inside forbidden roots both lexically and after symlink resolution."""
    parent_real = os.path.realpath(os.path.dirname(path))
    for forbidden in forbidden_dirs:
        if not isinstance(forbidden, str) or not forbidden or _has_control_or_nul(forbidden):
            continue
        if (is_path_inside(path, forbidden)
                or _is_path_lexically_inside(path, forbidden)
                or _is_path_lexically_inside(path, os.path.realpath(forbidden))
                or is_path_inside(parent_real, forbidden)):
            return True
    return False


def _is_python_binary_name(path):
    name = os.path.basename(path)
    return bool(name) and _PYTHON_BINARY_NAME_RE.fullmatch(name) is not None


def _is_native_executable_binary(resolved_path):
    """Confirm the target starts with a native binary header, never a script."""
    try:
        info = os.stat(resolved_path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        with open(resolved_path, "rb") as handle:
            header = handle.read(4)
    except OSError:
        return False
    if sys.platform == "win32":
        return header[:2] == b"MZ"
    if sys.platform == "darwin":
        return header in _MACHO_MAGIC_HEADERS
    return header == b"\x7fELF"


def _get_voicelab_config_snapshot():
    """Read Voice Lab config without triggering core import side effects."""
    core_mod = sys.modules.get("core")
    if core_mod is not None:
        loader = getattr(core_mod, "_load_voicelab_config", None)
        if callable(loader):
            try:
                loaded = loader()
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, ValueError):
                return {}
    data_dir = get_runtime_data_dir(_APP_ROOT_DIR)
    config_path = os.path.join(data_dir, "voicelab_config.json")
    raw = safe_load_json(config_path, default={})
    if not isinstance(raw, dict):
        raw = {}
    return {
        "rocm_python": get_voicelab_python(raw),
        "zips_dir": raw.get("zips_dir") if isinstance(raw.get("zips_dir"), str) else "",
        "epub_dirs": [p for p in raw.get("epub_dirs", []) if isinstance(p, str)]
        if isinstance(raw.get("epub_dirs"), list) else [],
    }


def _get_configured_interpreters(voicelab_cfg):
    """Return the running, Voice Lab and environment-variable interpreters."""
    candidates = [sys.executable, voicelab_cfg.get("rocm_python")]
    candidates.extend(os.environ.get(name, "") for name in _LOCAL_PYTHON_ENV_VARS)
    return [value.strip() for value in candidates
            if isinstance(value, str) and value.strip()
            and not _has_control_or_nul(value.strip()) and os.path.isabs(value.strip())]


def _get_forbidden_local_python_dirs(root_dir=None):
    """Collect directories that hold uploaded, generated, or book content."""
    dirs = []
    core_mod = sys.modules.get("core")
    if core_mod is not None:
        dirs.extend(getattr(core_mod, "_VOICELAB_FORBIDDEN_DIRS", ()))
        for attr in ("SCRIPTS_DIR", "REPORTS_DIR", "API_LOG_DIR",
                     "RUN_HISTORY_DIR", "EVALUATION_REVIEWS_DIR"):
            value = getattr(core_mod, attr, None)
            if isinstance(value, str) and value:
                dirs.append(value)

    data_dir = get_runtime_data_dir(_APP_ROOT_DIR)
    dirs.append(get_app_storage_path(data_dir, _APP_ROOT_DIR, _APP_DIR, "uploads"))
    for subdir in _FORBIDDEN_DATA_SUBDIRS:
        dirs.append(os.path.join(data_dir, subdir))
    dirs.append(os.path.join(_APP_ROOT_DIR, "builtin_lora"))

    if isinstance(root_dir, (str, os.PathLike)):
        root_str = os.fspath(root_dir)
        if root_str and not _has_control_or_nul(root_str):
            root_abs = os.path.abspath(root_str)
            dirs.append(os.path.join(root_abs, "app", "uploads"))
            for subdir in _FORBIDDEN_DATA_SUBDIRS:
                dirs.append(os.path.join(root_abs, subdir))

    roots_for_protection = [_APP_ROOT_DIR, data_dir]
    if isinstance(root_dir, (str, os.PathLike)):
        root_str = os.fspath(root_dir)
        if root_str and not _has_control_or_nul(root_str):
            roots_for_protection.append(root_str)
    protected_targets = set()
    for protected in roots_for_protection:
        protected_targets.add(os.path.normcase(os.path.realpath(protected)))
        for rel in _PROJECT_VENV_RELPATHS:
            venv_path = os.path.join(os.path.abspath(protected), rel)
            protected_targets.add(os.path.normcase(venv_path))
            protected_targets.add(os.path.normcase(os.path.realpath(venv_path)))

    voicelab_cfg = _get_voicelab_config_snapshot()
    # The most specific path wins: a broad book folder, such as the home folder,
    # must not refuse an interpreter that is configured in one of its subfolders.
    interpreter_dirs = set()
    for interpreter in _get_configured_interpreters(voicelab_cfg):
        for path in (os.path.abspath(interpreter), os.path.realpath(interpreter)):
            interpreter_dirs.add(os.path.normcase(os.path.realpath(os.path.dirname(path))))
    book_candidates = []
    zips_dir = voicelab_cfg.get("zips_dir") or os.environ.get("ALEXANDRIA_ZIPS_DIR", "")
    if isinstance(zips_dir, str) and zips_dir.strip():
        book_candidates.append(zips_dir.strip())
    epub_dirs = voicelab_cfg.get("epub_dirs")
    if isinstance(epub_dirs, list):
        book_candidates.extend(p.strip() for p in epub_dirs if isinstance(p, str) and p.strip())
    env_epubs = os.environ.get("ALEXANDRIA_EPUB_DIRS", "")
    if env_epubs:
        book_candidates.extend(p.strip() for p in env_epubs.split(os.pathsep) if p.strip())
    for candidate in book_candidates:
        if _has_control_or_nul(candidate):
            continue
        resolved_candidate = (
            os.path.abspath(candidate) if os.path.isabs(candidate)
            else os.path.abspath(os.path.join(data_dir, candidate))
        )
        cand_real = os.path.normcase(os.path.realpath(resolved_candidate))
        cand_prefix = cand_real if cand_real.endswith(os.sep) else cand_real + os.sep
        if not (any(target == cand_real or target.startswith(cand_prefix)
                    for target in protected_targets)
                or any(folder.startswith(cand_prefix) for folder in interpreter_dirs)):
            dirs.append(resolved_candidate)

    return dirs


def _get_allowed_local_python_targets(root_dir=None):
    """Return allowed (dir, basename) pairs and project virtualenv bin dirs."""
    allowed_exact = set()
    allowed_venv_bins = set()

    def _add_exact(candidate):
        parent = os.path.dirname(os.path.abspath(candidate))
        name = os.path.normcase(os.path.basename(candidate))
        if not name:
            return
        allowed_exact.add((os.path.normcase(os.path.abspath(parent)), name))
        allowed_exact.add((os.path.normcase(os.path.realpath(parent)), name))

    def _add_venv_dir(venv_root):
        bin_name = "Scripts" if os.name == "nt" else "bin"
        bin_dir = os.path.join(venv_root, bin_name)
        allowed_venv_bins.add(os.path.normcase(os.path.abspath(bin_dir)))
        allowed_venv_bins.add(os.path.normcase(os.path.realpath(bin_dir)))

    for interpreter in _get_configured_interpreters(_get_voicelab_config_snapshot()):
        _add_exact(interpreter)

    roots = [_APP_ROOT_DIR]
    core_mod = sys.modules.get("core")
    if core_mod is not None:
        core_root = getattr(core_mod, "ROOT_DIR", None)
        if isinstance(core_root, str) and core_root and not _has_control_or_nul(core_root):
            roots.append(core_root)
    if isinstance(root_dir, (str, os.PathLike)):
        root_str = os.fspath(root_dir)
        if root_str and not _has_control_or_nul(root_str):
            roots.append(root_str)

    for repo in roots:
        repo_abs = os.path.abspath(repo)
        for rel in _PROJECT_VENV_RELPATHS:
            _add_venv_dir(os.path.join(repo_abs, rel))
        sibling_repo = os.path.join(os.path.dirname(repo_abs), "alexandria-audiobook.git")
        _add_venv_dir(os.path.join(sibling_repo, "app", "env"))

    return allowed_exact, allowed_venv_bins


def validate_local_python(python_executable, root_dir=None, *, required=False,
                          missing_message=None):
    """Validate a local Python interpreter path before any subprocess launch.

    Raises ValueError with a static, path-free message on any untrusted,
    missing, non-executable, symlink-escaping, or non-Python target.
    """
    if python_executable is None or python_executable == "":
        if required:
            raise ValueError(missing_message or "local_python is required")
        candidate = sys.executable
    elif not isinstance(python_executable, str):
        raise ValueError("local_python must be a path string")
    else:
        candidate = python_executable

    if not candidate or not candidate.strip():
        raise ValueError("local_python must be a non-empty absolute path")
    if candidate != candidate.strip():
        raise ValueError("local_python must not have leading or trailing whitespace")
    if _has_control_or_nul(candidate):
        raise ValueError("local_python contains invalid control characters")
    if os.name == "nt":
        drive, _ = os.path.splitdrive(candidate)
        if (candidate[:2] in ("\\\\", "//", "\\/", "/\\")
                or re.fullmatch(r"[A-Za-z]:", drive) is None):
            raise ValueError("local_python must be a local absolute path")
    elif candidate.startswith("//"):
        raise ValueError("local_python must be a local absolute path")
    if not os.path.isabs(candidate):
        raise ValueError("local_python must be an absolute path")
    if candidate.endswith(("/", "\\")):
        raise ValueError("local_python must refer to a Python interpreter executable")

    raw_parts = candidate.replace("\\", "/").split("/")
    if any(part in (".", "..") for part in raw_parts) or ".." in Path(candidate).parts:
        raise ValueError("local_python must not contain path traversal segments")

    normalized = os.path.abspath(candidate)
    if not _is_python_binary_name(normalized):
        raise ValueError("local_python must refer to a Python interpreter executable")

    allowed_exact, allowed_venv_bins = _get_allowed_local_python_targets(root_dir)
    cand_dir = os.path.normcase(os.path.dirname(normalized))
    cand_name = os.path.normcase(os.path.basename(normalized))
    if (cand_dir, cand_name) not in allowed_exact and cand_dir not in allowed_venv_bins:
        raise ValueError("local_python must be a configured local Python interpreter")

    forbidden_dirs = _get_forbidden_local_python_dirs(root_dir)
    if _is_in_forbidden_dir(normalized, forbidden_dirs):
        raise ValueError(
            "local_python cannot reside inside an uploaded, generated, or book directory"
        )

    resolved = os.path.realpath(normalized)
    if _is_in_forbidden_dir(resolved, forbidden_dirs):
        raise ValueError(
            "local_python cannot reside inside an uploaded, generated, or book directory"
        )

    if not _is_python_binary_name(resolved):
        raise ValueError("local_python must refer to a Python interpreter executable")
    if not (os.path.isfile(normalized) and os.access(normalized, os.X_OK)
            and os.access(resolved, os.X_OK)
            and _is_native_executable_binary(resolved)):
        raise ValueError("local_python must be an existing executable Python binary")

    return normalized




def _get_lmstudio_observations(status, model_name):
    if not status.get("available"):
        raise ValueError("LM Studio status is unavailable")
    if not status.get("loaded"):
        raise ValueError(f"LM Studio model is not loaded: {model_name}")
    return {"model_name": model_name, "model_loaded": status.get("loaded", False),
            "context_length": status.get("context_length"),
            "parallel": status.get("parallel")}


def collect_local_environment(root_dir, model_name):
    """Collect the local cohort identity without changing model settings."""
    runtime = get_runtime_info(root_dir)
    gpu_name, backend = get_gpu_name_and_backend()
    if not gpu_name or not backend:
        raise ValueError("local GPU/backend could not be identified")
    if not runtime.get("revision"):
        raise ValueError("local git revision could not be identified")
    observations = {
        "hostname": platform.node(), "gpu_name": gpu_name, "backend": backend,
        "python_version": runtime["python"], "git_commit": runtime["revision"],
        "worktree": _get_local_worktree_identity(root_dir),
        "platform": runtime["platform"], "packages": runtime["packages"],
        "lmstudio": _get_lmstudio_observations(
            get_lmstudio_status(model_name), model_name),
    }
    return build_environment_fingerprint("local", observations)


def _get_remote_runtime_observations(ssh_alias, remote_python="python3", remote_root=None):
    """Read one JSON line from the inference host after any login banner."""
    if remote_root:
        probe = (f"import json,sys; sys.path.insert(0,{posixpath.join(remote_root, 'app')!r}); "
                 "from benchmark_environment_identity import get_benchmark_runtime_observations; "
                 f"print(json.dumps(get_benchmark_runtime_observations({remote_root!r})))")
    else:
        package_probe = "for name in " + repr(RUNTIME_PACKAGES) + ":\n try: packages[name]=metadata.version(name)\n except metadata.PackageNotFoundError: packages[name]=None"
        probe = ("import json,platform; from importlib import metadata; packages={}; "
                 f"exec({package_probe!r}); "
                 "print(json.dumps({'hostname':platform.node(),'python_version':platform.python_version(),"
                 "'packages':packages,'platform':{'system':platform.system(),"
                 "'release':platform.release(),'machine':platform.machine()}}))")
    command = f"{shlex.quote(remote_python)} -c {shlex.quote(probe)}"
    result = _ssh_run(ssh_alias, command, timeout=20, connect_timeout=10)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode or not lines:
        raise ValueError(result.stderr.strip() or "remote runtime probe failed")
    try:
        observations = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("remote runtime probe returned invalid JSON") from exc
    return observations


def get_remote_checkout_command(remote_root):
    root = shlex.quote(remote_root)
    return (f"git -C {root} rev-parse HEAD && "
            f"printf '%s\\n' {shlex.quote(REMOTE_STATUS_BEGIN)} && "
            f"git -C {root} status --porcelain=v1 && "
            f"printf '%s\\n' {shlex.quote(REMOTE_STATUS_END)}")


def _get_remote_revision_index(lines):
    """Read the Git object ID immediately before its framed status block."""
    if not lines or lines[-1] != REMOTE_STATUS_END:
        return None
    start = next((index for index in range(len(lines) - 2, -1, -1)
                  if lines[index] == REMOTE_STATUS_BEGIN), None)
    if start is None or start == 0:
        return None
    revision = lines[start - 1]
    if len(revision) not in (40, 64) or any(c not in "0123456789abcdef" for c in revision):
        return None
    return start - 1


def _verify_remote_checkout(root_dir, ssh_alias, remote_root):
    """Raise if remote_root's git checkout isn't clean and at the exact
    local HEAD commit. Needed by anything that runs code ON the remote host
    - collect_thunder_tts_environment already has its own inline version of
    this check (combined with a torch/qwen_tts probe in one SSH round trip);
    this is the standalone version for callers that don't need that probe,
    e.g. collect_thunder_environment now that LLM-stage benchmarks can also
    run their worker on the remote host (see llm_benchmark_worker.py)."""
    command = get_remote_checkout_command(remote_root)
    result = _ssh_run(ssh_alias, command, timeout=20, connect_timeout=10)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode or not lines:
        raise ValueError(result.stderr.strip() or "remote checkout probe failed")
    commit_index = _get_remote_revision_index(lines)
    if commit_index is None:
        raise ValueError("remote git revision is unavailable")
    dirty_lines = lines[commit_index + 2:-1]
    runtime = get_runtime_info(root_dir)
    if lines[commit_index] != runtime["revision"] or dirty_lines:
        raise ValueError("remote checkout must be clean and match the local git revision")
    return lines[commit_index]


def validate_remote_runtime_checkout(remote, expected_revision):
    worktree = remote.get("worktree")
    if (remote.get("git_commit") != expected_revision or not isinstance(worktree, dict)
            or worktree.get("dirty") is not False):
        raise ValueError("remote runtime checkout must be clean and match the verified git revision")


def collect_thunder_environment(root_dir, ssh_alias, model_name, remote_root=None,
                                remote_python="python3"):
    """Fingerprint local orchestration plus the Thunder inference host.

    remote_root is optional and only relevant to stages that dispatch a
    worker script onto the remote host (script_generation, script_review,
    persona_generation, nickname_detection via llm_benchmark_worker.py) -
    when given, verifies that checkout is clean and matches local HEAD
    before returning, so a stale/dirty remote checkout fails the preflight
    instead of silently running old code (see PR #186's version-endpoint
    gap for why this class of bug is worth guarding against directly).
    """
    if not ssh_alias:
        raise ValueError("Thunder SSH alias is required")
    # Independent read-only probes retain their own timeouts and validation.
    with ThreadPoolExecutor(max_workers=4) as probes:
        checkout = (probes.submit(_verify_remote_checkout, root_dir, ssh_alias, remote_root)
                    if remote_root else None)
        remote_probe = probes.submit(_get_remote_runtime_observations,
                                     ssh_alias, remote_python, remote_root)
        gpu_probe = probes.submit(get_remote_gpu_name_and_backend, ssh_alias)
        lmstudio_probe = probes.submit(get_remote_lmstudio_status, ssh_alias, model_name)
        runtime = get_runtime_info(root_dir)
        remote_commit = checkout.result() if checkout is not None else None
        remote = remote_probe.result()
        gpu_name, backend = gpu_probe.result()
        lmstudio_status = lmstudio_probe.result()
    if remote_root:
        validate_remote_runtime_checkout(remote, remote_commit)
    if not runtime.get("revision"):
        raise ValueError("local git revision could not be identified")
    if not gpu_name or not backend:
        raise ValueError("Thunder GPU/backend could not be identified")
    observations = {"hostname": remote["hostname"], "gpu_name": gpu_name,
                    "backend": backend, "python_version": remote["python_version"],
                    "git_commit": remote_commit if remote_root else runtime["revision"],
                    "worktree": remote["worktree"] if remote_root else _get_local_worktree_identity(root_dir),
                    "orchestrator_platform": runtime["platform"],
                    "packages": remote["packages"], "remote_platform": remote["platform"],
                    "python_executable": remote_python,
                    "orchestrator_git_commit": runtime["revision"],
                    "orchestrator_worktree": _get_local_worktree_identity(root_dir),
                    "orchestrator_packages": runtime["packages"],
                    "lmstudio": _get_lmstudio_observations(
                        lmstudio_status, model_name)}
    if remote_commit is not None:
        observations["remote_checkout_commit"] = remote_commit
    return build_environment_fingerprint("thunder", observations)


def _get_qwen_import_code(app_dir):
    """Return Python that imports qwen_tts as the app does, on every transformers version."""
    return (f"import sys; sys.path.append({app_dir!r}); import qwen_tts_compat; "
            "qwen_tts_compat.ensure_qwen_tts_compat(); ")


def collect_local_tts_environment(root_dir, python_executable=None):
    """Fingerprint the Python environment that will execute local TTS."""
    python_executable = validate_local_python(python_executable, root_dir=root_dir)
    runtime = get_runtime_info(root_dir)
    gpu_name, backend = get_gpu_name_and_backend()
    probe = subprocess.run([python_executable, "-c",
                            _get_qwen_import_code(os.path.dirname(os.path.abspath(__file__))) +
                            "import json,platform,torch,qwen_tts; print(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'qwen_tts':getattr(qwen_tts,'__version__','unknown')}))"],
                           capture_output=True, text=True, timeout=20, check=False)
    if probe.returncode or not gpu_name or not backend:
        raise ValueError(probe.stderr.strip() or "local TTS environment is unavailable")
    packages = None
    for line in reversed(probe.stdout.splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(candidate, dict)
                and all(isinstance(candidate.get(key), str) and candidate[key]
                        for key in ("python", "torch", "qwen_tts"))):
            packages = candidate
            break
    if packages is None:
        raise ValueError("local TTS environment probe returned no valid JSON payload")
    return build_environment_fingerprint("local", {
        "hostname": platform.node(), "gpu_name": gpu_name, "backend": backend,
        "python_version": packages.pop("python"), "git_commit": runtime["revision"],
        "worktree": _get_local_worktree_identity(root_dir), "packages": packages,
        "python_executable": python_executable})


def collect_thunder_tts_environment(root_dir, ssh_alias, remote_root, remote_python):
    """Fingerprint the exact remote checkout and Python used by the TTS worker."""
    if not ssh_alias or not remote_root or not remote_python:
        raise ValueError("Thunder TTS preflight requires SSH alias, remote_root, and remote_python")
    code = (_get_qwen_import_code(f"{remote_root.rstrip('/')}/app") +
            "import json,platform,torch,qwen_tts; print(json.dumps({"
            "'hostname':platform.node(),'python_version':platform.python_version(),"
            "'torch':torch.__version__,'qwen_tts':getattr(qwen_tts,'__version__','unknown')}))")
    command = (f"{shlex.quote(remote_python)} -c {shlex.quote(code)} && "
               + get_remote_checkout_command(remote_root))
    result = _ssh_run(ssh_alias, command, timeout=30, connect_timeout=10)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode or len(lines) < 2:
        raise ValueError(result.stderr.strip() or "remote TTS environment probe failed")
    json_line = next((line for line in lines if line.startswith("{")), None)
    if not json_line:
        raise ValueError("remote TTS Python probe returned invalid JSON")
    details = json.loads(json_line)
    commit_index = _get_remote_revision_index(lines)
    if commit_index is None:
        raise ValueError("remote TTS git revision is unavailable")
    dirty_lines = lines[commit_index + 2:-1]
    gpu_name, backend = get_remote_gpu_name_and_backend(ssh_alias)
    if not gpu_name or not backend:
        raise ValueError("Thunder GPU/backend could not be identified")
    runtime = get_runtime_info(root_dir)
    if lines[commit_index] != runtime["revision"] or dirty_lines:
        raise ValueError("remote TTS checkout must be clean and match the local git revision")
    observations = {"hostname": details["hostname"], "gpu_name": gpu_name,
                    "backend": backend, "python_version": details["python_version"],
                    "git_commit": lines[commit_index], "remote_worktree_dirty": bool(dirty_lines),
                    "orchestrator_git_commit": runtime["revision"],
                    "orchestrator_worktree": _get_local_worktree_identity(root_dir),
                    "packages": {"torch": details["torch"], "qwen_tts": details["qwen_tts"]},
                    "python_executable": remote_python, "remote_root": remote_root}
    return build_environment_fingerprint("thunder", observations)


def _torch_major_minor(version_string):
    """Return "MAJOR.MINOR" from a Torch version string, stripping any
    build suffix (e.g. "2.10.0+rocm7.0" -> "2.10"), or None if unparseable."""
    if not version_string:
        return None
    parts = str(version_string).split("+")[0].split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
        return None
    return f"{parts[0]}.{parts[1]}"


def verify_comparable_environments(local_env, thunder_env):
    """Raise if local and Thunder fingerprints ran different Torch builds.

    Comparative TTS/LoRA/VoiceLab timings are only meaningful if both sides
    ran the same Torch minor version; a ROCm vs. CUDA build mismatch (seen in
    the 2026-07-18 campaign: local Torch 2.10.0+rocm7.0 vs. Thunder Torch
    2.7.0+cu126) silently turns a hardware comparison into a software-stack
    comparison instead. Fingerprints that don't carry a Torch version (the
    LLM-only stages, which don't run this app's Torch in-process) are skipped.
    """
    local_torch = (local_env.get("details", {}).get("packages", {}) or {}).get("torch")
    thunder_torch = (thunder_env.get("details", {}).get("packages", {}) or {}).get("torch")
    if not local_torch or not thunder_torch:
        return
    local_version = _torch_major_minor(local_torch)
    thunder_version = _torch_major_minor(thunder_torch)
    if local_version is None or thunder_version is None:
        raise ValueError(
            f"Cannot compare unparseable Torch versions: local {local_torch!r}, "
            f"Thunder {thunder_torch!r}.")
    if local_version != thunder_version:
        raise ValueError(
            f"local Torch {local_torch} and Thunder Torch {thunder_torch} are "
            "different builds; a comparative benchmark would measure the "
            "software stack, not the GPU. Align both environments before running.")


def save_environment_baseline(target, environment, path):
    """Persist the most recently collected fingerprint for `target`.

    A later single-target preflight for the OTHER target can then check
    comparability against this instead of only against a sibling collected
    in the same call - real callers never request both targets in one
    preflight, so that same-call check never actually fired in practice.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with file_lock(str(path)):
        baselines = safe_load_json(path, default={}) or {}
        baselines[target] = {"environment": environment, "collected_at": time.time()}
        atomic_json_write(baselines, path, allow_nonatomic_fallback=False)


def load_environment_baseline(target, path):
    """Return {"environment": ..., "collected_at": ...} for target, or None
    if nothing has been saved yet (first run ever, or a CPU/LLM-only stage
    that never collects a Torch-carrying fingerprint)."""
    baselines = safe_load_json(path, default={}) or {}
    return baselines.get(target)


def is_baseline_stale(baseline_entry, now=None):
    """True if a baseline is old enough that it might not reflect the
    machine's current state (e.g. a Torch upgrade since it was collected)."""
    now = now if now is not None else time.time()
    return (now - baseline_entry.get("collected_at", 0)) > BASELINE_STALE_SECONDS


def collect_cpu_environment(root_dir, target, ssh_alias=None, remote_root=None,
                            remote_python="python3", local_python=None):
    """Fingerprint a standard-library-only local or remote benchmark runtime."""
    if target == "local":
        local_python = validate_local_python(local_python, root_dir=root_dir)
        runtime = get_runtime_info(root_dir)
        probe_code = (f"import json,sys; sys.path.insert(0,{os.path.join(root_dir, 'app')!r}); "
                      "from benchmark_environment_identity import get_benchmark_runtime_observations; "
                      f"print(json.dumps(get_benchmark_runtime_observations({str(root_dir)!r})))")
        probe = subprocess.run([local_python, "-c", probe_code],
                               capture_output=True, text=True, timeout=20, check=False)
        if probe.returncode:
            raise ValueError(probe.stderr.strip() or "local CPU runtime probe failed")
        try:
            local = json.loads(probe.stdout.splitlines()[-1])
            hostname = local["hostname"]
            python_version = local["python_version"]
            platform_details = local["platform"]
        except (ValueError, IndexError, KeyError, TypeError) as exc:
            raise ValueError("local CPU runtime probe returned invalid JSON") from exc
    elif target == "thunder":
        runtime = get_runtime_info(root_dir)
        if not ssh_alias:
            raise ValueError("Thunder SSH alias is required")
        if not remote_root:
            raise ValueError("Thunder CPU preflight requires remote_root")
        remote_commit = _verify_remote_checkout(root_dir, ssh_alias, remote_root)
        remote = _get_remote_runtime_observations(ssh_alias, remote_python, remote_root)
        validate_remote_runtime_checkout(remote, remote_commit)
        hostname = remote["hostname"]
        python_version = remote["python_version"]
        platform_details = remote["platform"]
    else:
        raise ValueError("CPU benchmark target must be local or thunder")
    observations = {"hostname": hostname, "gpu_name": "none", "backend": "cpu",
        "python_version": python_version, "git_commit": runtime["revision"],
        "worktree": _get_local_worktree_identity(root_dir), "platform": platform_details}
    if target == "local":
        observations.update(git_commit=local["git_commit"], worktree=local["worktree"],
                            packages=local["packages"], python_executable=local_python)
    if target == "thunder":
        observations.update(git_commit=remote["git_commit"], worktree=remote["worktree"],
            packages=remote["packages"], python_executable=remote_python, remote_root=remote_root,
            orchestrator_git_commit=runtime["revision"],
            orchestrator_worktree=_get_local_worktree_identity(root_dir))
    return build_environment_fingerprint(target, observations)
