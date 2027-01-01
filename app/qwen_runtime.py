"""Qwen3-ForcedAligner runtime discovery and owned worker runs (#1844).

The Qwen stack lives in a separate interpreter (qwen-env/) because it
needs transformers 4.57.6 while the main app pins 4.57.3. Everything
here is lazy: this module never imports torch or qwen_asr. Capability
probing runs a bounded owned subprocess that only reports import
presence and CUDA devices — it never loads the model, never performs
inference, and never downloads anything (unknown stays not-ready).
"""
from json_depth import loads_bounded
import hashlib
import json
import logging
import os
import stat
import subprocess
import time
from pathlib import Path

from subprocess_ownership import (OwnedSubprocessCancelled, release_owned_subprocess,
                                  run_owned_capture, start_owned_subprocess)
from windows_subprocess_owner import WindowsOwnerCleanupError

MODEL_NAME = "Qwen3-ForcedAligner-0.6B"

_LOADER_ENV_VARS = ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD",
                    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
                    "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES")


def _isolated_worker_env(base_env=None):
    """One sanitized environment for capability/identity/worker.

    Strips loader variables so a shadow package cannot satisfy the
    probes while the isolated worker runs different code. The
    operator-configured interpreter/model paths and offline forcing
    live outside the environment values themselves.
    """
    source = os.environ if base_env is None else base_env
    env = {key: value for key, value in source.items()
           if key not in _LOADER_ENV_VARS}
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1")
    return env
DEFAULT_PROBE_TIMEOUT_SECONDS = 120
DEFAULT_RUN_TIMEOUT_SECONDS = 7200
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_JOB_BYTES = 64 * 1024 * 1024

_PROBE_SOURCE = (
    'import json, sys, os\n'
    "os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'\n"
    "out = {'ready': False, 'torch': False, 'qwen_asr': False, 'qwen_asr_version': None, 'torch_version': None, 'devices': [], 'cpu_fallback': False, 'reason': None}\n"
    '# qwen_asr presence first: importlib.util.find_spec never imports torch.\n'
    'import importlib.util\n'
    "if not importlib.util.find_spec('qwen_asr'):\n"
    "    out['reason'] = 'missing module: qwen_asr (install it in the qwen-env interpreter)'\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    'try:\n'
    '    from importlib import metadata as _metadata\n'
    'except Exception:\n'
    "    out['reason'] = 'unknown Python package metadata support'\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    'try:\n'
    "    out['qwen_asr_version'] = _metadata.version('qwen-asr')\n"
    'except Exception:\n'
    "    out['reason'] = 'unknown qwen-asr package metadata; refusing to identify it'\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    "if not out['qwen_asr_version'] or out['qwen_asr_version'] == 'unknown':\n"
    "    out['reason'] = 'unknown qwen-asr package metadata; refusing to identify it'\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    'try:\n'
    '    from qwen_asr import Qwen3ForcedAligner as _Qwen3ForcedAligner\n'
    'except Exception as exc:\n'
    "    out['reason'] = 'missing module: %s' % getattr(exc, 'name', exc)\n"
    '    # QwenLM/Qwen3-ASR#214: qwen-asr 0.0.6 pins nagisa 0.2.11, whose\n'
    '    # DyNet loader cannot open its model under a non-ASCII path on\n'
    '    # Windows, so the aligner import fails with an unhelpful error.\n'
    '    try:\n'
    "        _nagisa = importlib.util.find_spec('nagisa')\n"
    "        _where = (_nagisa.origin or '') if _nagisa else ''\n"
    '    except Exception:\n'
    "        _where = ''\n"
    "    if sys.platform == 'win32' and _where and not _where.isascii():\n"
    "        out['reason'] = ('the Qwen runtime is installed under a folder path with non-ASCII '\n"
    "                         'characters (%s). Its Japanese word splitter (nagisa 0.2.11, '\n"
    "                         'required by qwen-asr 0.0.6) cannot load from such a path on '\n"
    "                         'Windows (QwenLM/Qwen3-ASR#214). Move Alexandria to a folder '\n"
    "                         'whose full path uses only plain English letters, digits and '\n"
    "                         'spaces, then reinstall the Qwen runtime.'\n"
    "                         % os.path.dirname(os.path.dirname(_where)))\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    'try:\n'
    '    import torch\n'
    'except Exception as exc:\n'
    "    out['reason'] = 'missing module: %s' % getattr(exc, 'name', exc)\n"
    '    print(json.dumps(out)); sys.exit(0)\n'
    "out['torch'] = True\n"
    'try:\n'
    "    out['torch_version'] = _metadata.version('torch')\n"
    'except Exception:\n'
    "    out['torch_version'] = None\n"
    "out['qwen_asr'] = True\n"
    "out['cpu_fallback'] = True\n"
    '# Driver device queries create no CUDA context. Let the CUDA driver\n'
    '# resolve visibility/order; match its UUIDs to NVML, never physical indices.\n'
    "if not getattr(getattr(torch, 'version', None), 'cuda', None):\n"
    "    out['reason'] = 'Selected Torch has no CUDA support; CPU remains available.'\n"
    'else:\n'
    '    _nvml_started = False\n'
    '    try:\n'
    '        import uuid as _uuid\n'
    '        from cuda.bindings import driver as _driver\n'
    '        def _driver_value(result):\n'
    '            if result[0] != _driver.CUresult.CUDA_SUCCESS:\n'
    "                raise RuntimeError('CUDA metadata query failed: %s' % result[0])\n"
    '            return result[1] if len(result) > 1 else None\n'
    '        _driver_value(_driver.cuInit(0))\n'
    '        _count = _driver_value(_driver.cuDeviceGetCount())\n'
    '        if _count < 0 or _count > 1024:\n'
    "            raise ValueError('CUDA metadata device count is invalid')\n"
    '        if _count:\n'
    '            import pynvml as _nvml\n'
    '            _nvml.nvmlInit()\n'
    '            _nvml_started = True\n'
    '            for _index in range(_count):\n'
    '                try:\n'
    '                    _device = _driver_value(_driver.cuDeviceGet(_index))\n'
    '                    _uuid_value = _driver_value(_driver.cuDeviceGetUuid(_device))\n'
    '                    _uuid_text = str(_uuid.UUID(bytes=bytes(_uuid_value.bytes)))\n'
    '                    # Current drivers use GPU-UUID or MIG-UUID NVML handles.\n'
    '                    # If neither resolves, refuse this device rather than guess.\n'
    '                    _handle = None\n'
    "                    for _prefix in ('GPU-', 'MIG-'):\n"
    '                        try:\n'
    '                            _handle = _nvml.nvmlDeviceGetHandleByUUID(_prefix + _uuid_text)\n'
    '                            break\n'
    '                        except Exception:\n'
    '                            continue\n'
    '                    if _handle is None:\n'
    "                        raise ValueError('CUDA device UUID is unavailable through NVML')\n"
    '                    _major, _minor = _nvml.nvmlDeviceGetCudaComputeCapability(_handle)\n'
    '                    if type(_major) is not int or type(_minor) is not int or _major <= 0 or _minor < 0:\n'
    "                        raise ValueError('CUDA compute capability is unknown')\n"
    '                    _mem = _nvml.nvmlDeviceGetMemoryInfo(_handle)\n'
    '                    _free, _total = _mem.free, _mem.total\n'
    '                    if type(_free) is not int or type(_total) is not int or not 0 <= _free <= _total or _total <= 0:\n'
    "                        raise ValueError('CUDA memory capacity is unknown')\n"
    '                    _name = _nvml.nvmlDeviceGetName(_handle)\n'
    '                    if isinstance(_name, bytes):\n'
    "                        _name = _name.decode('utf-8', 'replace')\n"
    "                    out['devices'].append({'device': 'cuda:%d' % _index,\n"
    "                        'name': _name, 'capability': [_major, _minor],\n"
    "                        'free_bytes': _free, 'total_bytes': _total})\n"
    '                except Exception as _error:\n'
    "                    out['reason'] = 'Some CUDA metadata is unavailable (%s); CPU remains available.' % type(_error).__name__\n"
    '        else:\n'
    "            out['reason'] = 'No visible CUDA devices; CPU remains available.'\n"
    '    except Exception as _error:\n'
    "        out['devices'] = []\n"
    "        out['reason'] = ('CUDA metadata unavailable (%s); install the isolated Qwen requirements. CPU remains available.' % type(_error).__name__)\n"
    '    finally:\n'
    '        if _nvml_started:\n'
    '            try:\n'
    '                _nvml.nvmlShutdown()\n'
    '            except Exception:\n'
    '                pass\n'
    "out['ready'] = True\n"
    'print(json.dumps(out))\n'
)

# A complete local install. Everything the worker's from_pretrained +
# processor will touch: config (model type gate), tokenizer, processor,
# weights. The inventory check is file-presence + bounds only — no
# inference and no network.
_REQUIRED_MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "preprocessor_config.json",
    "chat_template.json",
)
_MAX_MODEL_FILES = 2048
_MAX_MODEL_TOTAL_BYTES = 8 * 1024**3
_MAX_MODEL_FILE_BYTES = 8 * 1024**3
_MAX_CONFIG_BYTES = 1024**2
_MIN_MODEL_FILE_BYTES = 1
EXPECTED_MODEL_TYPE = "qwen3_asr"


def _open_regular_file(path, *, max_bytes=None, what="file"):
    """Open a regular file without following symlinks.

    Returns (binary stream, size). FIFOs, sockets, devices, symlinks
    and oversized files raise ValueError without blocking: the open
    uses O_NOFOLLOW/O_NONBLOCK where available and fstat verifies
    the descriptor is a regular file before any read.
    """
    name = str(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(name, flags)
    except (OSError, ValueError) as error:
        raise ValueError("Qwen %s is unavailable; refusing to identify it." % what) from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Qwen %s is not a regular file; refusing to identify it." % what)
        if max_bytes is not None and info.st_size > max_bytes:
            raise ValueError("Qwen %s exceeds its bounds." % what)
        return os.fdopen(descriptor, "rb"), int(info.st_size)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def get_qwen_python_candidates(root):
    """Interpreter candidates for the Qwen stack, best first."""
    candidates = []
    env_python = os.environ.get("ALEXANDRIA_QWEN_PYTHON")
    if env_python:
        candidates.append(env_python)
    else:
        base = Path(root) / "qwen-env"
        if os.name == "nt":
            candidates.append(str(base / "Scripts" / "python.exe"))
        else:
            candidates.append(str(base / "bin" / "python"))
    return [c for c in candidates if isinstance(c, str) and c and os.path.isfile(c)]


def get_qwen_model_candidates(root):
    """Local model directory candidates; no hub ids are resolved here."""
    candidates = []
    env_model = os.environ.get("ALEXANDRIA_QWEN_MODEL")
    if env_model:
        candidates.append(env_model)
    else:
        candidates.append(str(Path(root) / "models" / MODEL_NAME))
    return [c for c in candidates if isinstance(c, str) and c and os.path.isdir(c)]


def get_qwen_model_digest(model_dir):
    """Full streamed file digest (weights included) of a model directory."""
    return get_qwen_model_file_digest(model_dir)


def _inventory_model_files(model_dir, cancel_check=None):
    """ONE bounded metadata inventory for status and full digest.

    Returns sorted [(rel_posix, size)] WITHOUT reading file content:
    the UI status path therefore never hashes multi-GB weights,
    infers, downloads, or caches by mtime. Applies the existing
    predicates/bounds: regular/no-follow files only, accepted
    file-name handling (dot/underscore names skipped), symlink
    files and directories refused, unreadable walks refused, and
    file-count/per-file/total-byte bounds enforced. Errors are
    raised, never silently passed.
    """
    if not isinstance(model_dir, str) or not os.path.isdir(model_dir):
        raise ValueError("Qwen model directory is unavailable; refusing to identify it.")
    root = Path(model_dir)

    files = []
    total = 0
    visited = 0
    pending = [root]
    while pending:
        if cancel_check is not None and cancel_check():
            raise ValueError("Provider identity capture cancelled.")
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if cancel_check is not None and cancel_check():
                        raise ValueError("Provider identity capture cancelled.")
                    visited += 1
                    if visited > _MAX_MODEL_FILES:
                        raise ValueError("Qwen model directory has too many entries.")
                    full = Path(entry.path)
                    info = os.lstat(full)
                    if stat.S_ISLNK(info.st_mode):
                        raise ValueError("Qwen model directory contains a symlink; refusing to identify it.")
                    rel = full.relative_to(root).as_posix()
                    if stat.S_ISDIR(info.st_mode):
                        # HF local-dir bookkeeping is not loaded by the model.
                        # Other hidden directories remain content-bound.
                        if os.path.normcase(rel) != os.path.normcase(".cache/huggingface"):
                            pending.append(full)
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError("Qwen model directory contains a non-regular file; refusing to identify it.")
                    if entry.name.startswith((".", "_")):
                        continue
                    size = int(info.st_size)
                    if size < _MIN_MODEL_FILE_BYTES or size > _MAX_MODEL_FILE_BYTES:
                        raise ValueError("Qwen model file %s is empty or exceeds its size bound." % rel)
                    total += size
                    if total > _MAX_MODEL_TOTAL_BYTES:
                        raise ValueError("Qwen model directory exceeds its digest bound.")
                    files.append((rel, size))
        except OSError as error:
            raise ValueError("Qwen model directory is unreadable; refusing to identify it.") from error
    if not files:
        raise ValueError("Qwen model directory holds no files.")
    files.sort()
    return files


def get_qwen_model_file_digest(model_dir, cancel_check=None):
    """Cancel-aware streamed digest over the shared inventory.

    Weights gain by size; tiny config-only directories cannot collide
    with a replaced model. Bounded in files and total bytes; unknown
    errors never fall back to a matching digest.
    """
    root = Path(model_dir)
    files = _inventory_model_files(model_dir, cancel_check=cancel_check)
    digest = hashlib.sha256()
    for rel, size in files:
        if cancel_check is not None and cancel_check():
            raise ValueError("Provider identity capture cancelled.")
        name_bytes = rel.encode("utf-8")
        digest.update(len(name_bytes).to_bytes(8, "big"))
        digest.update(name_bytes)
        digest.update(size.to_bytes(8, "big"))
        remaining = size
        stream, opened_size = _open_regular_file(
            root / rel, max_bytes=_MAX_MODEL_FILE_BYTES, what="model file")
        try:
            if opened_size != size:
                raise ValueError(
                    "Qwen model file %s changed during identity capture." % rel)
            while remaining > 0:
                if cancel_check is not None and cancel_check():
                    raise ValueError("Provider identity capture cancelled.")
                block = stream.read(min(1024**2, remaining))
                if not block:
                    raise ValueError("Qwen model file %s shrank during identity capture." % rel)
                digest.update(block)
                remaining -= len(block)
            if stream.read(1):
                raise ValueError("Qwen model file %s grew during identity capture." % rel)
        finally:
            stream.close()
    return digest.hexdigest()


_MAX_CODE_FILE_BYTES = 4 * 1024**2


def _get_qwen_code_inventory(code_paths=None):
    if code_paths is None:
        here = Path(__file__).resolve().parent
        code_paths = [
            here / "qwen_align_worker.py",
            here / "qwen_score_decoder.py",
            here / "qwen_align.py",
            here / "linia_align_core.py",
            here / "linia_sentence_boundaries.py",
            here / "linia_token_windows.py",
        ]
    paths = [Path(path) for path in code_paths]
    for path in paths:
        try:
            info = os.lstat(path)
        except OSError as error:
            raise ValueError("Qwen worker code is unavailable.") from error
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError("Qwen worker code is not a regular file.")
        if not 0 < info.st_size <= _MAX_CODE_FILE_BYTES:
            raise ValueError("Qwen worker code is empty or exceeds its size bound.")
    return paths


def get_qwen_code_digest(code_paths=None):
    """Digest of the actual local worker/decoder code bytes.

    Mixed into the provider digest so changing the encoder adapter or
    the score decoder changes provider identity: an artifact produced
    before those algorithms changed can never be downloaded as fresh
    afterwards. Hashes file contents (bounded reads); mtime plays no
    role and no hard-coded version string is trusted.
    """
    code_paths = _get_qwen_code_inventory(code_paths)
    digest = hashlib.sha256()
    for path in code_paths:
        digest.update(str(Path(path).name).encode("utf-8"))
        digest.update(b"\x00")
        # No-follow regular-file open (same predicate as model files):
        # a symlinked worker/decoder path is refused, and the bound is
        # inclusive — exactly 4 MiB is accepted, one byte more is not.
        stream, size = _open_regular_file(
            path, max_bytes=_MAX_CODE_FILE_BYTES, what="worker code file")
        try:
            remaining = size
            while remaining > 0:
                block = stream.read(min(1024**2, remaining))
                if not block:
                    raise ValueError("Qwen worker code shrank during identity capture.")
                digest.update(block)
                remaining -= len(block)
            if stream.read(1):
                raise ValueError("Qwen worker code grew during identity capture.")
        finally:
            stream.close()
        digest.update(b"\x00")
    return digest.hexdigest()


def get_qwen_provider_digest(model_dir, runtime_identity=None, cancel_check=None,
                             _model_digest=None):
    """Bounded provider identity: model files + interpreter/runtime + code.

    Captured once at admission; the caller recomputes the same way to
    revalidate before the worker starts, before publication, and at
    download time. No caching; mtime plays no role. ``_model_digest``
    is a same-phase captured inner content identity (valid only for
    the caller phase that captured it); every distinct boundary
    captures fresh unless it reuses its own phase capture.
    """
    if _model_digest is not None:
        if not isinstance(_model_digest, str) or len(_model_digest) != 64:
            raise ValueError("Captured model digest is malformed.")
        inner = _model_digest
    else:
        inner = get_qwen_model_file_digest(model_dir, cancel_check=cancel_check)
    if not isinstance(runtime_identity, dict):
        raise ValueError("Runtime identity is required for the provider digest.")
    version = runtime_identity.get("qwen_asr_version")
    torch_version = runtime_identity.get("torch_version")
    device = runtime_identity.get("device")
    dtype = runtime_identity.get("dtype")
    if not isinstance(version, str) or version in ("", "unknown"):
        raise ValueError("qwen-asr version metadata is unknown; refusing provider identity.")
    outer = hashlib.sha256()
    outer.update(inner.encode("ascii"))
    outer.update(str(version).encode("utf-8"))
    outer.update(str(torch_version or "unknown-torch").encode("utf-8"))
    outer.update(str(device).encode("utf-8"))
    outer.update(str(dtype).encode("utf-8"))
    identity = runtime_identity.get("identity") if isinstance(runtime_identity, dict) else None
    if isinstance(identity, dict) and isinstance(identity.get("runtime_digest"), str):
        outer.update(identity["runtime_digest"].encode("ascii"))
    elif isinstance(identity, dict):
        body = {"python": identity.get("python"),
                "python_version": identity.get("python_version"),
                "executable_sha256": identity.get("executable_sha256"),
                "executable_bytes": identity.get("executable_bytes"),
                "packages": identity.get("packages") or {}}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False)
        outer.update(canonical.encode("utf-8"))
    else:
        raise ValueError("Qwen runtime identity is required for the provider digest.")
    outer.update(get_qwen_code_digest().encode("ascii"))
    return outer.hexdigest()


def _get_model_json(path):
    stream, size = _open_regular_file(path, max_bytes=_MAX_CONFIG_BYTES, what="model metadata")
    try:
        raw = stream.read(_MAX_CONFIG_BYTES + 1)
    finally:
        stream.close()
    if len(raw) != size or len(raw) > _MAX_CONFIG_BYTES:
        raise ValueError("Qwen model metadata changed or exceeds its bound.")
    try:
        return loads_bounded(raw.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError("Qwen model metadata is unreadable.") from error


def get_model_issues(model_dir):
    """Completeness issues for a local model directory (R1 gate)."""
    if not isinstance(model_dir, str) or not os.path.isdir(model_dir):
        return ["Qwen model directory is unavailable."], None
    issues = []
    root = Path(model_dir)
    # ONE shared bounded metadata inventory (no content hashing):
    # status-only readiness can never advertise an install the full
    # provider digest will deterministically refuse. Semantic
    # required/config/weights checks below are kept on top of it.
    inventory = None
    try:
        inventory = dict(_inventory_model_files(model_dir))
    except ValueError as error:
        issues.append(str(error))
    for name in _REQUIRED_MODEL_FILES:
        candidate = root / name
        try:
            info = os.lstat(candidate)
        except OSError:
            issues.append("missing model file: %s" % name)
            continue
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            issues.append("missing model file: %s" % name)
    if issues or inventory is None:
        if inventory is not None and not {"model.safetensors", "model.safetensors.index.json"}.intersection(inventory):
            issues.append("missing model weights (model.safetensors or its shard index)")
        return issues, None
    if "model.safetensors" not in inventory:
        if "model.safetensors.index.json" not in inventory:
            issues.append("missing model weights (model.safetensors or its shard index)")
        else:
            try:
                index = _get_model_json(root / "model.safetensors.index.json")
                weight_map = index.get("weight_map") if isinstance(index, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError("model shard index has no weight map")
                for shard in weight_map.values():
                    if not isinstance(shard, str) or shard not in inventory:
                        raise ValueError("model shard index references a missing or unsafe file")
            except OSError as error:
                logging.getLogger("AlexandriaUI").warning(
                    "Qwen model shard index check failed", exc_info=error)
                issues.append("model shard index is unreadable")
            except ValueError as error:
                if _is_runtime_io_error(error):
                    logging.getLogger("AlexandriaUI").warning(
                        "Qwen model shard index check failed", exc_info=error)
                issues.append(str(error))
    try:
        config = _get_model_json(root / "config.json")
    except (OSError, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen model config.json check failed", exc_info=error)
        config = None
        issues.append("model config.json is unreadable.")
    if not isinstance(config, dict):
        if config is not None:
            issues.append("model config.json is not an object.")
        return issues, None
    if config.get("model_type") != EXPECTED_MODEL_TYPE:
        issues.append("model config model_type is not %r." % EXPECTED_MODEL_TYPE)
    thinker = config.get("thinker_config")
    if not isinstance(thinker, dict) or thinker.get("model_type") != "qwen3_forced_aligner":
        issues.append("model config is not a Qwen3 forced-aligner configuration.")
    languages = config.get("support_languages")
    if not isinstance(languages, list) or not languages or any(not isinstance(lang, str) for lang in languages):
        issues.append("model config lists no support languages.")
    else:
        from qwen_align import SUPPORTED_ALIGNER_LANGUAGES
        supported = set(SUPPORTED_ALIGNER_LANGUAGES)
        known = [lang for lang in languages if lang in supported]
        if not known:
            issues.append("model config languages are unsupported by the forced aligner.")
    return issues, languages


def get_qwen_capability(root, cancel_check=None, timeout=DEFAULT_PROBE_TIMEOUT_SECONDS,
                        probe_command=None, runtime_identity=None,
                        status_only=False):
    """Bounded capability: complete model + interpreter + devices, never inference.

    Returns stop-and-report info only. Any failure (incomplete model,
    missing interpreter, import error, timeout, malformed probe output)
    leaves ``available`` False with a human ``reason``. ``status_only``
    (UI display) skips the full provider-digest hash; freshness fences
    (admission, prelaunch, prepublish, download) always use the full
    form so provider drift still fails closed before inference.
    """
    if cancel_check is not None and cancel_check():
        return {"available": False, "reason": "Capability probe cancelled.",
                "python": None, "model_dir": None, "devices": [],
                "languages": [], "qwen_asr_version": None,
                "cpu_fallback": False, "provider_digest": None,
                "runtime_identity": None}
    pythons = get_qwen_python_candidates(root)
    models = get_qwen_model_candidates(root)
    if not pythons:
        return _not_ready("No Qwen interpreter found. Install it per "
                          "docs/readalong.md (qwen-env + requirements-qwen.txt) "
                          "or set ALEXANDRIA_QWEN_PYTHON.", None, models[0] if models else None)
    if not models:
        return _not_ready("Qwen model is not provisioned locally. Download it once "
                          "with the hf CLI (see docs/readalong.md) or set "
                          "ALEXANDRIA_QWEN_MODEL.", pythons[0], None)
    python, model_dir = os.path.abspath(pythons[0]), os.path.abspath(models[0])
    try:
        issues, languages = get_model_issues(model_dir)
    except (OSError, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen model installation check failed", exc_info=error)
            return _not_ready("Qwen model installation is incomplete.", python, model_dir,
                              runtime_os_error=True)
        return _not_ready("Qwen model installation is incomplete: %s." % error,
                          python, model_dir)
    if issues:
        return _not_ready("Qwen model installation is incomplete: %s. Download the "
                          "model once with the hf CLI (see docs/readalong.md); "
                          "config-only directories are not a model."
                          % "; ".join(issues[:6]), python, model_dir)
    try:
        _get_qwen_code_inventory()
    except (OSError, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen worker code check failed", exc_info=error)
            return _not_ready("Qwen worker code is unavailable.", python, model_dir,
                              runtime_os_error=True)
        return _not_ready(str(error), python, model_dir)
    command = probe_command if probe_command is not None else [python, "-c", _PROBE_SOURCE]
    try:
        completed = run_owned_capture(command, timeout=timeout,
                                      env=_isolated_worker_env())
    except WindowsOwnerCleanupError:
        raise
    except subprocess.TimeoutExpired:
        return _not_ready("Qwen capability probe timed out.", python, model_dir)
    except (OSError, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen capability probe failed", exc_info=error)
            return _not_ready("Qwen capability probe failed.", python, model_dir,
                              runtime_os_error=True)
        return _not_ready("Qwen capability probe failed: %s" % error, python, model_dir)
    if completed.returncode != 0:
        return _not_ready("Qwen capability probe failed with exit code %s."
                          % completed.returncode, python, model_dir)
    try:
        payload = json.loads(completed.stdout.decode("utf-8", "replace"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return _not_ready("Qwen capability probe returned malformed output.", python, model_dir)
    if not isinstance(payload, dict) or payload.get("ready") is not True:
        reason = payload.get("reason") if isinstance(payload, dict) else None
        return _not_ready("Qwen runtime not ready: %s" % (reason or "unknown reason."),
                          python, model_dir)
    version = payload.get("qwen_asr_version")
    if not isinstance(version, str) or version in ("", "unknown"):
        return _not_ready("Qwen runtime not ready: unknown qwen-asr package metadata.", python, model_dir)
    devices = payload.get("devices")
    if not isinstance(devices, list):
        return _not_ready("Qwen capability probe returned malformed devices.", python, model_dir)
    from device_utils import is_numbered_cuda_device
    normalized = []
    for device in devices:
        if isinstance(device, str):
            if not is_numbered_cuda_device(device.lower()):
                return _not_ready("Qwen capability probe returned an unknown device: %r" % device,
                                  python, model_dir)
            normalized.append(device)
        elif isinstance(device, dict) and isinstance(device.get("device"), str) \
                and is_numbered_cuda_device(device["device"].lower()):
            entry = dict(device)
            capability_value = entry.get("capability")
            if (not isinstance(capability_value, list) or len(capability_value) != 2
                    or any(type(v) is not int or isinstance(v, bool) or v < 0
                           for v in capability_value)):
                return _not_ready("Qwen capability probe returned malformed device metadata.",
                                  python, model_dir)
            for key in ("free_bytes", "total_bytes"):
                if key in entry and (type(entry[key]) is not int
                                     or isinstance(entry[key], bool) or entry[key] < 0):
                    return _not_ready(
                        "Qwen capability probe returned malformed device metadata.",
                        python, model_dir)
            normalized.append(entry)
        else:
            return _not_ready("Qwen capability probe returned an unknown device: %r" % device,
                              python, model_dir)
    try:
        device_choice, dtype = get_qwen_device_selection(normalized)
    except ValueError as error:
        return _not_ready(str(error), python, model_dir)
    probe_reason = payload.get("reason") if isinstance(payload.get("reason"), str) else None
    if status_only:
        supported = set(languages) if isinstance(languages, list) else set()
        from qwen_align import SUPPORTED_ALIGNER_LANGUAGES
        ordered = [lang for lang in SUPPORTED_ALIGNER_LANGUAGES if lang in supported]
        if not ordered:
            ordered = [lang for lang in (languages or []) if isinstance(lang, str) and lang]
        return {"available": True, "python": python, "model_dir": model_dir,
                "devices": normalized, "device": device_choice, "dtype": dtype,
                "languages": ordered, "qwen_asr_version": version,
                "torch_version": payload.get("torch_version"),
                "cpu_fallback": bool(payload.get("cpu_fallback")),
                "provider_digest": None, "runtime_identity": None, "reason": probe_reason}
    try:
        identity = (runtime_identity if runtime_identity is not None
                    else get_qwen_runtime_identity(python, cancel_check=cancel_check))
        # Same-phase captured inner content identity: hashed once in
        # this capability phase, reused only for same-phase outer
        # recomputation (distinct boundaries capture fresh).
        model_digest = get_qwen_model_file_digest(
            model_dir, cancel_check=cancel_check)
        provider = get_qwen_provider_digest(
            model_dir,
            runtime_identity={"qwen_asr_version": version,
                              "torch_version": payload.get("torch_version"),
                              "device": device_choice, "dtype": dtype,
                              "identity": identity},
            cancel_check=cancel_check, _model_digest=model_digest)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen provider identity capture failed", exc_info=error)
            return _not_ready(
                "Qwen provider identity is unavailable.", python, model_dir,
                runtime_os_error=True)
        return _not_ready(
            "Qwen provider identity is unavailable: %s" % error, python, model_dir)
    supported = set(languages) if isinstance(languages, list) else set()
    from qwen_align import SUPPORTED_ALIGNER_LANGUAGES
    ordered = [lang for lang in SUPPORTED_ALIGNER_LANGUAGES if lang in supported]
    if not ordered:
        ordered = [lang for lang in (languages or []) if isinstance(lang, str) and lang]
    return {"available": True, "python": python, "model_dir": model_dir,
            "devices": normalized, "device": device_choice, "dtype": dtype,
            "languages": ordered, "qwen_asr_version": version,
            "torch_version": payload.get("torch_version"),
            "cpu_fallback": bool(payload.get("cpu_fallback")),
            "provider_digest": provider, "runtime_identity": identity,
            "model_digest": model_digest,
            "reason": probe_reason}


_RUNTIME_IO_ERRORS = (OSError, subprocess.TimeoutExpired)


def _is_runtime_io_error(error):
    return isinstance(error, _RUNTIME_IO_ERRORS) or isinstance(
        error.__cause__, _RUNTIME_IO_ERRORS)


def _not_ready(reason, python, model_dir, *, runtime_os_error=False):
    result = {"available": False, "python": python, "model_dir": model_dir,
              "devices": [], "languages": [], "qwen_asr_version": None,
              "cpu_fallback": False, "provider_digest": None,
              "runtime_identity": None, "reason": reason}
    if runtime_os_error:
        result["runtime_os_error"] = True
    return result


MIN_FREE_VRAM_BYTES = int(2.5 * 1024**3)

_RUNTIME_PACKAGES = ("qwen-asr", "torch", "transformers", "nvidia-ml-py", "cuda-bindings")

_IDENTITY_SOURCE = (
    "import json, sys\n"
    "out = {'python_version': sys.version.split()[0], 'packages': {}, 'prefix': sys.prefix}\n"
    "try:\n"
    "    from importlib import metadata as _metadata\n"
    "except Exception:\n"
    "    print(json.dumps(out)); sys.exit(0)\n"
    f"for name in {_RUNTIME_PACKAGES!r}:\n"
    "    try:\n"
    "        out['packages'][name] = _metadata.version(name)\n"
    "    except Exception:\n"
    "        out['packages'][name] = None\n"
    "print(json.dumps(out))\n"
)


def get_qwen_runtime_identity(python_path, cancel_check=None, timeout=60):
    """Live selected-runtime identity for a specific interpreter.

    Runs a stdlib-only identity query with the selected interpreter
    (importlib.metadata + sys.version; never torch, never inference)
    and streams a digest of the interpreter file itself. Does not look
    at the SDK-level capability GPU probe.
    """
    if cancel_check is not None and cancel_check():
        raise ValueError("Qwen runtime identity capture cancelled.")
    if not isinstance(python_path, str) or not python_path or not os.path.isfile(python_path):
        raise ValueError("Qwen interpreter is unavailable; refusing to identify it.")
    # Execute the SELECTED entry (a POSIX venv's bin/python symlink
    # binds its pyvenv.cfg/site-packages); hash the canonical actual
    # executable it points to. User symlinks to a real interpreter
    # remain supported — only the resolved target is hashed.
    selected = os.path.abspath(python_path)
    canonical = str(Path(selected).resolve())
    exe = Path(canonical)
    if not exe.is_file():
        raise ValueError("Qwen interpreter is unavailable; refusing to identify it.")
    def file_version(info):
        # Windows pathname stat synthesizes executable permission bits;
        # descriptor stat does not. Compare file type, not those bits.
        return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode), info.st_size,
                info.st_mtime_ns, info.st_ctime_ns)
    before_file = os.lstat(exe)
    capture_options = {} if cancel_check is None else {"cancel_check": cancel_check}
    try:
        completed = run_owned_capture(
            [selected, "-c", _IDENTITY_SOURCE], timeout=timeout,
            env=_isolated_worker_env(), **capture_options)
    except WindowsOwnerCleanupError:
        raise
    except (subprocess.TimeoutExpired, OSError, ValueError) as error:
        if _is_runtime_io_error(error):
            logging.getLogger("AlexandriaUI").warning(
                "Qwen runtime identity capture failed", exc_info=error)
            raise ValueError("Qwen runtime identity capture failed.") from error
        raise ValueError("Qwen runtime identity capture failed: %s" % error) from error
    if completed.returncode != 0:
        raise ValueError("Qwen runtime identity capture failed with exit code %s."
                         % completed.returncode)
    try:
        payload = json.loads(completed.stdout.decode("utf-8", "replace"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Qwen runtime identity capture returned malformed output.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("python_version"), str):
        raise ValueError("Qwen runtime identity capture returned malformed output.")
    packages = payload.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("Qwen runtime identity capture returned malformed packages.")
    normalized = {_runtime_package_name(key): (value if isinstance(value, str) else None)
                  for key, value in packages.items()}
    exe_sha256 = hashlib.sha256()
    total = 0
    # Hash the canonical executable through the shared no-follow
    # regular-file reader (bounded only by actual interpreter size;
    # no arbitrary cap is invented here).
    stream, _size = _open_regular_file(exe, what="interpreter executable")
    try:
        if file_version(os.fstat(stream.fileno())) != file_version(before_file):
            raise ValueError("Qwen interpreter changed during identity capture.")
        remaining = _size
        while remaining:
            if cancel_check is not None and cancel_check():
                raise ValueError("Qwen runtime identity capture cancelled.")
            block = stream.read(min(1024**2, remaining))
            if not block:
                raise ValueError("Qwen interpreter shrank during identity capture.")
            exe_sha256.update(block)
            total += len(block)
            remaining -= len(block)
        if stream.read(1):
            raise ValueError("Qwen interpreter grew during identity capture.")
        if file_version(os.fstat(stream.fileno())) != file_version(before_file) \
                or file_version(os.lstat(exe)) != file_version(before_file) \
                or str(Path(selected).resolve()) != canonical:
            raise ValueError("Qwen interpreter changed during identity capture.")
    finally:
        stream.close()
    if total <= 0:
        raise ValueError("Qwen interpreter is empty; refusing to identify it.")
    identity = {"python": selected,
                "python_prefix": payload.get("prefix") or os.path.dirname(canonical),
                "python_version": payload["python_version"],
                "executable_sha256": exe_sha256.hexdigest(),
                "executable_bytes": int(total),
                "packages": normalized}
    identity["runtime_digest"] = get_qwen_runtime_digest(identity)
    return identity


def _runtime_package_name(key):
    return str(key).lower()


def get_qwen_runtime_digest(identity):
    """Canonical digest of a captured runtime identity."""
    if not isinstance(identity, dict):
        raise ValueError("Qwen runtime identity is unavailable.")
    body = {
        "python": identity.get("python"),
        "python_prefix": identity.get("python_prefix"),
        "python_version": identity.get("python_version"),
        "executable_sha256": identity.get("executable_sha256"),
        "executable_bytes": identity.get("executable_bytes"),
        "packages": dict(sorted((identity.get("packages") or {}).items())),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_qwen_device_selection(devices, *, require_free_vram=True):
    """Choose (device, dtype) from normalized probe devices.

    Donor policy (ReadAloudMaker, adapted): a device needs 2.5 GB of
    free VRAM; the most capable device wins; BF16 needs capability
    >= 8 (Ampere), older cards use FP16, CPU always FP32. No free-VRAM
    guess is ever treated as free==total for dict entries: unknown free
    memory is ineligible in auto selection. String entries are UNKNOWN
    metadata (our own legacy fixture, not a real probe): ineligible.
    """
    from device_utils import is_numbered_cuda_device
    candidates = []
    for device in devices if isinstance(devices, list) else []:
        if isinstance(device, str):
            # Legacy fixture strings: unknown probe data, ineligible.
            continue
        if not isinstance(device, dict) or not isinstance(device.get("device"), str):
            continue
        if not is_numbered_cuda_device(device["device"].lower()):
            continue
        entry = dict(device)
        capability_value = entry.get("capability", [0, 0])
        entry["capability"] = capability_value
        entry.setdefault("free_bytes", 0)
        entry.setdefault("total_bytes", 0)
        if (not isinstance(capability_value, list) or len(capability_value) != 2
                or any(type(v) is not int or isinstance(v, bool) or v < 0
                       for v in capability_value)):
            continue
        if any(type(entry[key]) is not int or isinstance(entry[key], bool)
               or entry[key] < 0 for key in ("free_bytes", "total_bytes")):
            continue
        candidates.append(entry)
    # Downloads validate the identity of an existing artifact, not a new
    # inference admission. Keep transient free-VRAM checks for builds only.
    memory_key = "free_bytes" if require_free_vram else "total_bytes"
    usable = [c for c in candidates if c[memory_key] >= MIN_FREE_VRAM_BYTES]
    if not usable:
        return "cpu", "float32"
    best = max(usable, key=lambda c: (c["capability"][0], c["capability"][1],
                                      c["free_bytes"], c["total_bytes"]))
    dtype = "bfloat16" if best["capability"][0] >= 8 else "float16"
    return best["device"], dtype


def get_qwen_device_policy(mode, device, capability, *, require_free_vram=True):
    """Single dispatch for timing mode + device (Rule 15).

    Pure: never probes, never loads a model. The caller pins the result
    before admission so a worker cannot later upgrade CPU to GPU.
    """
    if mode not in ("auto", "qwen", "chunk"):
        raise ValueError("Qwen timing mode must be auto, qwen or chunk.")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Qwen device must be auto, cpu or cuda:N.")
    device = device.strip()
    if mode == "chunk":
        return {"timing_mode": "chunk", "device": "cpu", "cpu_only": True,
                "reason": "Chunk timing selected; low-resource CPU path."}
    if not isinstance(capability, dict) or not capability.get("available"):
        if mode == "auto":
            return {"timing_mode": "chunk", "device": "cpu", "cpu_only": True,
                    "reason": "Qwen not ready (%s); using chunk timing."
                              % (capability.get("reason") if isinstance(capability, dict) else "unknown reason")}
        raise ValueError(
            "Qwen alignment is not ready: %s Install the isolated qwen-env and "
            "provision the model per docs/readalong.md, or choose chunk timing."
            % (capability.get("reason") if isinstance(capability, dict) else "unknown reason"))
    devices = capability.get("devices") or []
    device_names = [d.get("device") or "" for d in devices
                    if isinstance(d, dict)]
    if device == "auto":
        chosen, dtype = get_qwen_device_selection(devices, require_free_vram=require_free_vram)
        return {"timing_mode": "qwen", "device": chosen, "dtype": dtype,
                "cpu_only": chosen == "cpu",
                "reason": ("Qwen ready; using %s (%s)." % (chosen, dtype))}
    if device == "cpu":
        if not capability.get("cpu_fallback"):
            raise ValueError("Qwen CPU fallback is unavailable in this runtime.")
        return {"timing_mode": "qwen", "device": "cpu", "dtype": "float32",
                "cpu_only": True, "reason": "Qwen CPU selected."}
    if device in device_names:
        chosen, dtype = get_qwen_device_selection(
            [d for d in devices if isinstance(d, dict) and d.get("device") == device],
            require_free_vram=require_free_vram)
        if chosen != device:
            raise ValueError(
                "Device %r does not report enough free VRAM (%.1f GiB free required). "
                "Free memory or choose CPU."
                % (device, MIN_FREE_VRAM_BYTES / 1024**3))
        return {"timing_mode": "qwen", "device": device, "dtype": dtype,
                "cpu_only": False, "reason": "Qwen GPU selected."}
    raise ValueError(
        "Device %r is unavailable here; real devices: %s%s"
        % (device, ", ".join(d for d in device_names if d) or "none (CPU only)",
           ". " + capability["reason"] if isinstance(capability.get("reason"), str) else ""))


def get_qwen_worker_command(python):
    """Owned worker command in the Qwen interpreter."""
    worker = Path(__file__).resolve().parent / "qwen_align_worker.py"
    return [python, str(worker)]


def run_qwen_alignment(command, job_path, result_path, cancel_check,
                       timeout=DEFAULT_RUN_TIMEOUT_SECONDS,
                       max_result_bytes=MAX_RESULT_BYTES, task_lease_fd=None,
                       worker_env=None):
    """Run the Qwen worker as an owned subprocess. Returns tokens by row id."""
    _tokens, _windows, _provider = run_qwen_alignment_full(
        command, job_path, result_path, cancel_check, timeout=timeout,
        max_result_bytes=max_result_bytes, task_lease_fd=task_lease_fd,
        worker_env=worker_env)
    return _tokens


def run_qwen_alignment_full(command, job_path, result_path, cancel_check,
                            timeout=DEFAULT_RUN_TIMEOUT_SECONDS,
                            max_result_bytes=MAX_RESULT_BYTES, task_lease_fd=None,
                            worker_env=None):
    """Run the Qwen worker as an owned subprocess.

    Returns (tokens, windows, provider): merged tokens by row id, the
    worker's actual sequential windows by row id, and its provider
    report. The parent must independently validate windows/tokens;
    this layer only guarantees bounded, owned, offline execution with
    cancel/timeout cleanup before claim release.

    Mirrors word_timing.run_timing_command: cancel is polled every
    0.1s, the child is terminated and reaped by the owner on
    cancel/timeout, and the worker's own error text is preserved.
    The child environment forces offline (HF_HUB_OFFLINE=1) so a build
    can never fetch missing weights or reach credentials.
    """
    if not isinstance(job_path, (str, Path)) or not Path(job_path).is_file():
        raise ValueError("Qwen alignment job is missing.")
    if Path(job_path).stat().st_size > MAX_JOB_BYTES:
        raise ValueError("Qwen alignment job exceeds its size limit.")
    if cancel_check():
        raise ValueError("Qwen alignment cancelled.")
    if Path(result_path).exists():
        Path(result_path).unlink()
    # Isolation policy (the worker_env denylist signals it): loader
    # variables inherited from the trusted server environment are
    # stripped too, so an operator-set PYTHONPATH/LD_PRELOAD cannot
    # hijack the isolated interpreter's imports/libraries.
    env = _isolated_worker_env()
    if worker_env is not None:
        for key in ("GPU_LOCK", "ALEXANDRIA_GPU_LOCK_HELD",
                    "ALEXANDRIA_GPU_LOCK_PID", "ALEXANDRIA_GPU_LOCK_FD"):
            env.pop(key, None)
    if worker_env:
        safe_env = {key: value for key, value in worker_env.items()
                    if key not in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE",
                                   "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD",
                                   "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
                                   "DYLD_FALLBACK_LIBRARY_PATH",
                                   "DYLD_INSERT_LIBRARIES")
                    and isinstance(key, str) and isinstance(value, str)}
        env.update(safe_env)
    env["HF_HUB_OFFLINE"] = "1"
    full_command = [str(part) for part in command] + [str(job_path), str(result_path)]
    process = None
    started = time.monotonic()
    try:
        from subprocess_ownership import get_subprocess_lease_options
        options = get_subprocess_lease_options(env, task_lease_fd)
        process = start_owned_subprocess(
            full_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, env=env, **options)
        while True:
            if cancel_check():
                raise OwnedSubprocessCancelled("Qwen alignment cancelled.")
            if time.monotonic() - started >= timeout:
                raise ValueError("Qwen alignment timed out.")
            try:
                status = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
        if cancel_check():
            raise OwnedSubprocessCancelled("Qwen alignment cancelled.")
        if status:
            message = _read_worker_error(result_path)
            if message:
                raise ValueError("Qwen alignment failed: %s" % message)
            raise ValueError("Qwen alignment worker failed with exit code %s." % status)
    except BaseException as error:
        release_owned_subprocess(process, error)
        raise
    release_owned_subprocess(process)
    return _read_worker_result(result_path, max_result_bytes)


def _sanitize_worker_message(message):
    if not isinstance(message, str) or not message:
        return None
    text = message[:500]
    import re as _re
    text = _re.sub(r"[A-Za-z]:\\[^\s'\"]+", "<path>", text)
    text = _re.sub(r"/(?:[^\s/'\"]+/)+[^\s/'\"]*", "<path>", text)
    return text


def _read_worker_result(result_path, max_result_bytes):
    path = Path(result_path)
    if not path.is_file():
        raise ValueError("Qwen alignment produced no result file.")
    with path.open("rb") as stream:
        data = stream.read(max_result_bytes + 1)
    if len(data) > max_result_bytes:
        raise ValueError("Qwen alignment result exceeds its size limit.")
    try:
        doc = loads_bounded(data.decode("utf-8"))
    except ValueError as error:
        raise ValueError("Qwen alignment result is malformed.") from error
    if not isinstance(doc, dict) or doc.get("ok") is not True:
        message = _sanitize_worker_message(doc.get("error")) if isinstance(doc, dict) else None
        raise ValueError("Qwen alignment failed: %s" % message if message
                         else "Qwen alignment failed.")
    tokens = doc.get("tokens")
    if not isinstance(tokens, dict):
        raise ValueError("Qwen alignment result tokens are malformed.")
    windows = doc.get("windows")
    if windows is None:
        windows = {}
    if not isinstance(windows, dict):
        raise ValueError("Qwen alignment result windows are malformed.")
    provider = doc.get("provider")
    if provider is None:
        provider = {}
    if not isinstance(provider, dict):
        raise ValueError("Qwen alignment result provider is malformed.")
    return tokens, windows, provider


def _read_worker_error(result_path):
    try:
        with Path(result_path).open("rb") as stream:
            data = stream.read(1024**2 + 1)
        doc = loads_bounded(data.decode("utf-8"))
        message = doc.get("error") if isinstance(doc, dict) else None
        return _sanitize_worker_message(message)
    except Exception:
        return None
