from voice_manifest import is_adapter_named
import asyncio
import logging
import json
from json_depth import loads_bounded
import os
import hashlib
import shutil
import subprocess
import sys
import datetime
import time
import zipfile
from typing import Dict, List, Literal, Optional

from core import BoundedJSONRoute
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from pydantic import field_validator
from windows_subprocess_owner import WindowsOwnerCleanupError

from core import (
    get_task_lifecycle,
    mark_expected_probe_response,
    API_LOG_DIR,
    CONFIG_PATH,
    DATA_DIR,
    LORA_DATASETS_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    ROOT_DIR,
    RUN_HISTORY_DIR,
    VOICELAB_CONFIG_PATH,
    VOICELAB_DEFAULTS,
    _batch_cancel_helper,
    _compute_eta,
    _get_safe_voicelab_path_label,
    _init_batch_state,
    _init_task_log,
    _load_manifest,
    _get_unusable_voicelab_keys,
    _load_voicelab_config,
    _pause_task,
    _revalidate_voicelab_paths,
    _resume_task,
    _run_claimed_background_task,
    _stream_subprocess_to_logs,
    _validate_voicelab_path,
    check_global_gpu_lock,
    claim_gpu_task, schedule_claimed_background_task,
    process_state,
)
from device_utils import get_cuda_device_index, normalize_device
from review_startup import get_exception_evidence, get_path_free_text
from training_preflight import get_training_vram_error, get_training_disk_error
from json_metadata import safe_load_json
from utils import atomic_json_write, file_lock
from voicelab_language import (
    QWEN_TRAINING_LANGUAGES,
    get_merged_source_labels,
    resolve_dataset_language,
    validate_dataset_language_choices,
    validate_training_language_override,
)
from voicelab_settings import get_deduped_zip_name, get_profiler_paths, get_voice_lab_script_path
from run_history import list_runs, update_run
from runtime_info import get_runtime_info
from routers.lora import list_adapters_needing_recovery
from config_settings import load_app_config
from lmstudio_settings import get_active_llm_config, is_active_llm_remote
import diagnostics as diagnostics_module
from diagnostics import get_safe_error, get_shareable_text


logger = logging.getLogger("AlexandriaUI")
router = APIRouter(route_class=BoundedJSONRoute)


## ── Voice Lab: end-to-end audiobook → named LoRA pipeline ─────────────────────
#
# Orchestrates the six post-preparer stages as a single sequential job:
#   quality → audit_voice_datasets.py            (this repo, ROCm env)
#   dedup   → voice_analysis.py --phase dedup   (this repo, ROCm env)
#   train   → batch_train_lora.py               (this repo, ROCm env)
#   evaluate→ evaluate_lora.py                  (this repo, ROCm env)
#   profile → voice_profiler.py                 (this repo, ROCm env)
#   name    → name_voices.py                    (this repo, pure stdlib)
#
# Dedup needs packages such as speechbrain that are not installed in the web
# app's venv, so the ML stages run under a configurable ROCm interpreter. The
# interpreter path is machine-specific and lives in a small editable config file
# rather than being hardcoded.

VOICELAB_STAGES = ("quality", "dedup", "train", "evaluate", "profile", "name")


def _rocm_env(rocm_python: str) -> dict:
    """Environment for the ROCm pipeline stages.

    The web app runs inside its own venv (app/env), so os.environ has VIRTUAL_ENV
    and a PATH that front-loads app/env/bin. Dedup needs packages such as
    speechbrain that are available only through rocm_python; without scrubbing,
    any bare `python`/`pip`/tool the ML scripts invoke would resolve back into the
    web environment. Drop VIRTUAL_ENV and front-load the configured interpreter's
    own bin directory instead."""
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    bin_dir = os.path.dirname(os.path.abspath(rocm_python))
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    return env


def _run_profiler_preflight(command: list[str], env: dict) -> dict:
    """Run voice_profiler's canonical lightweight check under its real env."""
    try:
        result = subprocess.run(command + ["--check"], capture_output=True, text=True,
                                env=env, timeout=30, check=False)
    except subprocess.TimeoutExpired as error:
        raise HTTPException(status_code=400, detail="Voice profiler preflight timed out after 30 seconds.") from error
    except OSError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Voice profiler preflight could not start: {get_safe_error(e)}",
        ) from e
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    report = {}
    for line in reversed(lines):
        try:
            candidate = loads_bounded(line)
        except ValueError:
            continue
        if isinstance(candidate, dict) and "status" in candidate:
            report = candidate
            break
    if result.returncode or report.get("status") != "passed":
        exit_hint = (
            f"process crashed with signal {-result.returncode}" if result.returncode < 0
            else f"process exited with code {result.returncode}" if result.returncode > 0
            else "unknown preflight failure"
        )
        raw_detail = "; ".join(str(item) for item in (report.get("errors") or [])) or result.stderr.strip() or exit_hint
        detail = get_shareable_text(raw_detail)
        raise HTTPException(status_code=400, detail=f"Voice profiler is not ready: {detail}")
    return report


def _build_profiler_command(rocm_python: str, profiler_model: str,
                            epub_dirs: List[str], device: Optional[str] = None) -> list[str]:
    """Build the one canonical profile/preflight command."""
    paths = get_profiler_paths(ROOT_DIR, DATA_DIR)
    command = [rocm_python, "-u", get_voice_lab_script_path(ROOT_DIR, "voice_profiler.py"),
               "--manifest", paths["manifest"],
               "--model", profiler_model or paths["model"],
               "--output_csv", paths["output_csv"],
               "--device", normalize_device(device)]
    for epub_dir in epub_dirs:
        command += ["--epub-dir", epub_dir]
    return command


class VoiceLabConfig(BaseModel):
    rocm_python: Optional[str] = None
    profiler_model: Optional[str] = None
    epub_dirs: Optional[List[str]] = None
    zips_dir: Optional[str] = None


class VoiceLabRequest(BaseModel):
    zips_dir: Optional[str] = None                 # narrator-subfolder root; default from config
    stages: List[str] = Field(default=list(VOICELAB_STAGES), max_length=6)
    device: Optional[Literal["auto", "cpu", "cuda", "mps", "rocm", "hip"]] = None
    language: Optional[str] = None                 # used only for datasets whose own language is unknown
    dataset_languages: Dict[str, str] = Field(default_factory=dict)  # dataset name on the page -> language
    target_loss: float = Field(4.15, gt=0, le=100)
    max_epochs: int = Field(6, ge=1, le=100)
    lora_r: int = Field(64, ge=1, le=1024)
    candidate_checkpoints: int = Field(2, ge=0, le=2)
    profiler_model: Optional[str] = None           # override GGUF for the profile stage
    name_apply: bool = True                        # name stage: actually rename (else dry-run)
    name_overwrite: bool = False                   # also re-name already-named adapters
    preflight_id: Optional[str] = None

    @field_validator("device", mode="before")
    @classmethod
    def normalize_requested_device(cls, value):
        return normalize_device(value) if value is not None else None

    @field_validator("language", mode="before")
    @classmethod
    def normalize_requested_language(cls, value):
        return validate_training_language_override(value)

    @field_validator("dataset_languages")
    @classmethod
    def normalize_dataset_languages(cls, value):
        return validate_dataset_language_choices(value)


def _probe_llama_cpp(rocm_python: str) -> tuple[bool, str | None]:
    """Load llama_cpp in a child of its own so crashes/hangs never hide Torch."""
    try:
        result = subprocess.run(
            [rocm_python, "-c", "import llama_cpp"],
            capture_output=True, text=True, timeout=20, check=False,
            env=_rocm_env(rocm_python),
        )
    except subprocess.TimeoutExpired:
        return False, "import timed out after 20s"
    except OSError as error:
        return False, f"check could not start: {get_safe_error(error)}"
    if result.returncode == 0:
        return True, None
    if result.returncode < 0:
        return False, f"crashed with signal {-result.returncode}"
    stderr = diagnostics_module.get_redacted_credentials(result.stderr or "")
    stderr_lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    detail = get_path_free_text(stderr_lines[-1]) if stderr_lines else f"exited with code {result.returncode}"
    return False, detail


def _probe_voicelab_interpreter(rocm_python: str, device: str = "auto", *,
                                check_llama_cpp: bool = True) -> dict:
    """Read Torch/device/dependency state from the interpreter that will run ML stages.

    An explicit cuda:N is passed to the subprocess as a validated integer argv
    so mem_get_info and get_device_name both use that GPU. An index at or above
    device_count is reported rather than raising inside the probe. 'cuda'/'auto'
    keep the unindexed calls (the current device), exactly as before.
    """
    from review_startup import record_failure
    normalized = normalize_device(device)
    index = get_cuda_device_index(normalized) if normalized.startswith("cuda:") else -1
    code = (
        "import importlib.util,json,sys,torch; "
        "idx=int(sys.argv[1]) if len(sys.argv)>1 else -1; "
        "ok=torch.cuda.is_available(); "
        "index_ok=True if not ok else (idx<0 or idx<torch.cuda.device_count()); "
        "mps=bool(getattr(getattr(torch,'backends',None),'mps',None) and torch.backends.mps.is_available()); "
        "gpu=(torch.cuda.get_device_name(idx if idx>=0 else 0) if index_ok else None) "
        "if ok else ('Apple MPS' if mps else None); "
        "vram=((torch.cuda.mem_get_info(idx) if idx>=0 else torch.cuda.mem_get_info()) "
        "if index_ok else None) if ok else None; "
        "print(json.dumps({'python':__import__('sys').version.split()[0],"
        "'torch':torch.__version__,'hip':getattr(torch.version,'hip',None),"
        "'cuda_available':ok,'mps_available':mps,'device_index_ok':index_ok,"
        "'gpu':gpu,'vram':vram,"
        "'deps':{n:importlib.util.find_spec(n) is not None for n in "
        "['speechbrain','librosa','peft','llama_cpp']}}))")
    try:
        result = subprocess.run([rocm_python, "-c", code, str(index)], capture_output=True,
                                text=True, timeout=20, check=False,
                                env=_rocm_env(rocm_python))
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if result.returncode != 0 or not lines:
            record_failure('voicelab_probe_unavailable', task='voicelab', resource=rocm_python,
                           exit_code=result.returncode, level=logging.WARNING)
            return {}
        report = loads_bounded(lines[-1])
        if check_llama_cpp and report.get("deps", {}).get("llama_cpp"):
            llama_ok, llama_err = _probe_llama_cpp(rocm_python)
            report["deps"]["llama_cpp"] = llama_ok
            if llama_err:
                report["llama_cpp_error"] = llama_err
        return report
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        record_failure('voicelab_probe_failed', error, task='voicelab', resource=rocm_python,
                       level=logging.WARNING)
        return {}


def get_voicelab_stages(stages: list[str]) -> list[str]:
    """Validate stage selection and return canonical pipeline order."""
    bad = [stage for stage in stages if stage not in VOICELAB_STAGES]
    if bad:
        raise HTTPException(status_code=400, detail=f"Unknown stage(s): {', '.join(bad)}")
    ordered = [stage for stage in VOICELAB_STAGES if stage in stages]
    if not ordered:
        raise HTTPException(status_code=400, detail="No stages selected.")
    return ordered


def is_voicelab_cpu_only(stages: list[str]) -> bool:
    """Only a canonical naming-only pipeline avoids GPU admission."""
    return stages == ["name"]


def get_voicelab_path_pairs(cfg: dict) -> list[tuple[str, str]]:
    """Collect operator paths using the same ZIP-root resolution as the pipeline."""
    pairs = [(cfg.get("rocm_python") or "", "rocm_python"),
             (cfg.get("profiler_model") or "", "profiler_model")]
    raw = (cfg.get("zips_dir") or "").strip()
    if raw:
        pairs.append((_resolve_zips_dir(raw), "zips_dir"))
    pairs.extend((path, "epub_dirs") for path in cfg.get("epub_dirs") or [])
    return pairs


def _validate_voicelab_config_paths(cfg: dict) -> None:
    for path, label in get_voicelab_path_pairs(cfg):
        if path:
            _validate_voicelab_path(path, label)


def get_voicelab_zip_files(folder: str) -> list[str]:
    """List regular dataset archives for inspection and stage admission."""
    return [name for name in os.listdir(folder)
            if name.lower().endswith(".zip") and os.path.isfile(os.path.join(folder, name))]


def _get_voicelab_language_targets(zips_dir: str, prefer_deduped: bool) -> list[tuple[str, str, str]]:
    """List (name on the page, ZIP to read, deduplicated ZIP the voice is trained from)."""
    deduped = os.path.join(zips_dir, "_deduped")
    deduped_zips = sorted(get_voicelab_zip_files(deduped)) if os.path.isdir(deduped) else []
    outputs = [(name, os.path.join(deduped, name), os.path.join(deduped, name)) for name in deduped_zips]
    if prefer_deduped and outputs:
        return outputs
    merged = {}
    for _name, path, _output in outputs:
        try:
            merged.update(dict.fromkeys(get_merged_source_labels(path), path))
        except (OSError, zipfile.BadZipFile, ValueError):
            continue  # reported by the archive preflight
    targets = []
    for folder_name in sorted(os.listdir(zips_dir)):
        folder = os.path.join(zips_dir, folder_name)
        if folder_name.startswith("_") or not os.path.isdir(folder):
            continue
        for name in sorted(get_voicelab_zip_files(folder)):
            label = f"{folder_name}/{name}"
            output = os.path.join(deduped, get_deduped_zip_name(folder_name, name))
            targets.append((label, os.path.join(folder, name), merged.get(label, output)))
    return targets or outputs


def _inspect_voicelab_languages(zips_dir: str, *, prefer_deduped: bool = True, fallback: Optional[str] = None,
                                choices: Optional[Dict[str, str]] = None) -> dict:
    """Say for every dataset of one Voice Lab root in which language its voice is, or will be, trained."""
    # The train stage decides with the same functions.
    from tools.voice_lab.batch_train_lora import get_trained_voice_language, sanitize
    manifest = _load_manifest(LORA_MODELS_MANIFEST)
    has_voices = os.path.isdir(LORA_MODELS_DIR)
    datasets, uncertain, retrained = [], [], []
    summary: dict[str, int] = {}
    choices = choices or {}
    targets = _get_voicelab_language_targets(zips_dir, prefer_deduped) if zips_dir and os.path.isdir(zips_dir) else []
    for label, path, output in targets:
        trained = None
        try:
            wanted = resolve_dataset_language(path, name=label, fallback=fallback, choices=choices)
        except (OSError, zipfile.BadZipFile, ValueError):
            # Non-ZIP or unreadable archives are reported by archive preflight.
            continue
        if has_voices:
            try:
                trained = get_trained_voice_language(LORA_MODELS_DIR, sanitize(output), output, manifest)
            except (OSError, ValueError) as error:
                logger.warning("Could not check for a finished voice: %s", get_safe_error(error))
        resolution = trained or wanted
        item = {"dataset": label, **resolution.to_dict()}
        datasets.append(item)
        if trained and label in choices and choices[label] != trained.training_language:
            retrained.append(item)
        if resolution.training_language:
            key = resolution.dataset_language or resolution.training_language
            summary[key] = summary.get(key, 0) + 1
        else:
            uncertain.append(item)
    return {
        "fallback": fallback,
        "supported": list(QWEN_TRAINING_LANGUAGES),
        "datasets": datasets,
        "summary": summary,
        "uncertain": uncertain,
        "retrained": retrained,
        "unknown_choices": sorted(set(choices) - {item["dataset"] for item in datasets}),
    }


def get_voicelab_file_identity(path: str):
    """-> [size, sha256] of a reviewed input file, or None if it cannot be read.

    Content identity for the preflight token (#1803). Size and mtime are not
    enough: robocopy, cp -p, rsync -a and unzip preserve the old timestamp, so
    a same-size replacement could pass. The cost is one full read of every
    reviewed ZIP and the profiler model per preflight (and again at START)."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return [os.path.getsize(path), digest.hexdigest()]
    except OSError:
        return None


def _build_voicelab_preflight(request: VoiceLabRequest, cfg: dict) -> dict:
    """Build the canonical read-only start decision and sanitized UI report."""
    stages = get_voicelab_stages(request.stages)
    effective_cfg = {**cfg,
                     "zips_dir": request.zips_dir or cfg.get("zips_dir"),
                     "profiler_model": request.profiler_model or cfg.get("profiler_model") or
                         (get_profiler_paths(ROOT_DIR, DATA_DIR)["model"]
                          if "profile" in stages else "")}
    _validate_voicelab_config_paths(effective_cfg)
    blockers, warnings = [], []
    def finding(target, code, message):
        target.append({"code": code, "message": message})

    raw = (request.zips_dir or cfg.get("zips_dir") or "").strip()
    zips_dir = _resolve_zips_dir(raw) if raw else ""
    if not is_voicelab_cpu_only(stages):
        if not raw:
            finding(blockers, "zips_unconfigured", "Configure an input dataset folder.")
        elif not os.path.isdir(zips_dir):
            finding(blockers, "zips_missing", "The input dataset folder does not exist.")
    narrator_count = zip_count = deduped_count = 0
    zip_identities = []
    def note_zips(folder, label):
        names = get_voicelab_zip_files(folder)
        zip_identities.extend([label, name, get_voicelab_file_identity(os.path.join(folder, name))]
                              for name in names)
        return len(names)
    if os.path.isdir(zips_dir):
        for name in os.listdir(zips_dir):
            folder = os.path.join(zips_dir, name)
            if name.startswith("_") or not os.path.isdir(folder):
                continue
            narrator_count += 1
            zip_count += note_zips(folder, name)
        deduped = os.path.join(zips_dir, "_deduped")
        if os.path.isdir(deduped):
            deduped_count = note_zips(deduped, "_deduped")
        if "train" in stages and "dedup" not in stages and not deduped_count:
            finding(blockers, "dedup_missing", "Training requires deduplicated ZIP files or the dedup stage.")

    ml_stages = {"quality", "dedup", "train", "evaluate", "profile"}
    needs_rocm = bool(ml_stages.intersection(stages))
    rocm = cfg.get("rocm_python") or ""
    interpreter_ok = bool(rocm and os.path.isfile(rocm) and os.access(rocm, os.X_OK))
    requested_device = request.device or "auto"
    probe = (_probe_voicelab_interpreter(rocm, requested_device,
                                         check_llama_cpp="profile" in stages)
             if needs_rocm and interpreter_ok else {})
    if needs_rocm and not interpreter_ok:
        finding(blockers, "interpreter_missing", "Configure an executable ROCm Python interpreter.")
    elif needs_rocm and not probe:
        finding(blockers, "interpreter_probe_failed", "The ROCm interpreter readiness probe failed.")
    deps = probe.get("deps", {})
    required_deps = set()
    if {"quality", "train", "evaluate"}.intersection(stages):
        required_deps.update(("librosa", "peft"))
    if {"dedup", "evaluate"}.intersection(stages):
        required_deps.add("speechbrain")
    if "profile" in stages:
        required_deps.add("llama_cpp")
    missing_deps = sorted(name for name in required_deps if not deps.get(name))
    if missing_deps:
        llama_err = probe.get("llama_cpp_error")
        labels = [
            f"llama_cpp ({llama_err})" if name == "llama_cpp" and llama_err else name
            for name in missing_deps
        ]
        finding(blockers, "dependencies_missing", "Missing stage dependencies: " + ", ".join(labels) + ".")

    profiler_model = (request.profiler_model or cfg.get("profiler_model") or "").strip()
    if "profile" in stages and profiler_model and not os.path.isfile(profiler_model):
        finding(blockers, "profiler_model_missing", "The configured profiler model does not exist.")
    for stage, filename in (("quality", "audit_voice_datasets.py"),
                            ("dedup", "voice_analysis.py"),
                            ("train", "batch_train_lora.py"),
                            ("evaluate", "evaluate_lora.py"),
                            ("profile", "voice_profiler.py"), ("name", "name_voices.py")):
        if stage in stages and not os.path.isfile(get_voice_lab_script_path(ROOT_DIR, filename)):
            finding(blockers, "stage_script_missing", f"The {stage} stage script is missing from this install.")
    if "profile" in stages and interpreter_ok and not any(
            item["code"] in ("dependencies_missing", "profiler_model_missing") for item in blockers):
        try:
            _run_profiler_preflight(
                _build_profiler_command(rocm, profiler_model, cfg.get("epub_dirs") or [], request.device),
                _rocm_env(rocm))
        except HTTPException as exc:
            finding(blockers, "profiler_not_ready", str(exc.detail))

    usage = shutil.disk_usage(DATA_DIR)
    free_gb = round(usage.free / 1024 ** 3, 1)
    if get_training_disk_error(usage.free):
        finding(blockers, "disk_critical", "Less than 2 GB of free disk remains.")
    elif usage.free < 10 * 1024 ** 3:
        finding(warnings, "disk_low", "Less than 10 GB of free disk remains.")
    vram = probe.get("vram") or []
    free_vram_gb = vram[0] / 1024 ** 3 if len(vram) == 2 else None
    cuda_available = probe.get("cuda_available", bool(probe.get("gpu")))
    device_index_ok = probe.get("device_index_ok", True)
    mps_available = probe.get("mps_available", False)
    available = (requested_device == "cpu" or
                 requested_device == "auto" and (cuda_available or mps_available) or
                 requested_device.startswith("cuda") and cuda_available or
                 requested_device == "mps" and mps_available)
    if requested_device == "mps" or requested_device == "auto" and not cuda_available and mps_available:
        free_vram_gb = None
    if needs_rocm and not available:
        finding(blockers, "gpu_unavailable", "The selected interpreter cannot see the requested GPU backend.")
    elif needs_rocm and not device_index_ok:
        finding(blockers, "gpu_unavailable", "Selected CUDA/ROCm device index is unavailable")
    elif "train" in stages and get_training_vram_error(requested_device, free_vram_gb):
        finding(blockers, "vram_low", get_training_vram_error(requested_device, free_vram_gb))
    if request.candidate_checkpoints and request.max_epochs == 1:
        finding(warnings, "candidate_duplicate", "A one-epoch candidate will match production and be discarded.")

    language_info = (
        _inspect_voicelab_languages(
            zips_dir,
            prefer_deduped="dedup" not in stages,
            fallback=request.language,
            choices=request.dataset_languages,
        )
        if ("train" in stages and os.path.isdir(zips_dir))
        else {"fallback": request.language, "supported": list(QWEN_TRAINING_LANGUAGES),
              "datasets": [], "summary": {}, "uncertain": [], "retrained": [], "unknown_choices": []}
    )
    if language_info["unknown_choices"]:
        finding(blockers, "language_choice_unknown",
                "A language was chosen for a dataset that is not in this folder: "
                f"{', '.join(language_info['unknown_choices'][:3])}. Inspect the folder again.")
    for item in language_info["retrained"][:3]:
        finding(blockers, "language_choice_trained",
                f"{item['dataset']} already has a voice, trained as {item['training_language']}. "
                f"Delete that voice first to train it as {request.dataset_languages[item['dataset']]}.")
    if language_info["uncertain"]:
        names = ", ".join(item["dataset"] for item in language_info["uncertain"][:3])
        extra = f" (+{len(language_info['uncertain']) - 3} more)" if len(language_info["uncertain"]) > 3 else ""
        finding(
            blockers,
            "language_uncertain",
            f"Could not determine language for {names}{extra}. Choose a language on the Voice Lab page before starting.",
        )

    stable = {"stages": stages, "zips_dir": zips_dir, "narrators": narrator_count,
              "rocm_python": rocm if needs_rocm else None,
              "zips": zip_count, "deduped": deduped_count, "interpreter_ok": interpreter_ok,
              "zip_identities": sorted(zip_identities),
              "profiler_model_identity": (get_voicelab_file_identity(profiler_model)
                                          if "profile" in stages and profiler_model else None),
              "torch": probe.get("torch"), "hip": probe.get("hip"), "gpu": probe.get("gpu"),
              "cuda_available": cuda_available, "device_index_ok": device_index_ok,
              "mps_available": mps_available,
              "missing_deps": missing_deps, "blockers": [item["code"] for item in blockers],
              "profiler_command": (_build_profiler_command(
                  rocm, profiler_model, cfg.get("epub_dirs") or [], request.device)
                  if "profile" in stages else None),
              "language": request.language,
              "dataset_languages": [(item["dataset"], item["dataset_language"], item["training_language"], item["source"])
                                    for item in language_info["datasets"]],
              "settings": [requested_device, request.target_loss, request.max_epochs,
                           request.lora_r, request.candidate_checkpoints, request.name_apply,
                           request.name_overwrite]}
    preflight_id = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:20]
    return {"preflight_id": preflight_id, "ready": not blockers, "stages": stages,
            "blockers": blockers, "warnings": warnings,
            "languages": language_info,
            "dataset": {"narrator_count": narrator_count, "zip_count": zip_count,
                        "deduped_count": deduped_count},
            "runtime": {"interpreter_configured": interpreter_ok, "python": probe.get("python"),
                        "torch": probe.get("torch"), "hip": probe.get("hip"),
                        "device": requested_device, "gpu": probe.get("gpu"),
                        "free_vram_gb": (round(free_vram_gb, 1) if free_vram_gb is not None else None),
                        "free_disk_gb": free_gb,
                        "dependencies": deps},
            "outputs": {"datasets": "LoRA datasets library", "models": "LoRA models library",
                        "manifest": "LoRA model manifest"},
            "_zips_dir": zips_dir, "_profiler_model": profiler_model}


def _persist_voicelab_run(run_id: Optional[str], updates: dict) -> None:
    """Best-effort durable summary updates must never stop the pipeline."""
    if not run_id:
        return
    try:
        update_run(RUN_HISTORY_DIR, run_id, updates)
    except Exception as error:
        logger.error("Could not update Voice Lab run summary %s: %s", run_id, get_exception_evidence(error))


def _elapsed_seconds(iso: Optional[str]) -> Optional[float]:
    """Whole seconds since an ISO timestamp, or None when unparseable."""
    if iso is None:
        return None
    try:
        started = datetime.datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=datetime.timezone.utc)
    delta = datetime.datetime.now(datetime.timezone.utc) - started
    return round(max(0.0, delta.total_seconds()), 1)


def _summarize_history_run(record: dict) -> dict:
    """Compact, bounded view of one run for the health card — never the raw log."""
    failure = None
    for stage in record.get("stages") or []:
        if stage.get("failure"):
            failure = stage["failure"]  # keep the last (most recent) failing stage
    if failure is None and record.get("error"):
        failure = {"message": record["error"]}
    return {
        "id": record.get("id"),
        "status": record.get("status"),
        "finished_at": record.get("finished_at"),
        "next_action": record.get("next_action"),
        "failure": failure,
    }


def _build_voicelab_health(state: Optional[dict] = None, history_dir: Optional[str] = None,
                           models_dir: Optional[str] = None, manifest_path: Optional[str] = None,
                           root_dir: Optional[str] = None) -> dict:
    """Read-only Voice Lab health snapshot for the dashboard.

    Assembled from the live process state, persisted run summaries, checkpoint
    recovery journals, and runtime build identity. Never mutates process state
    or writes to disk. Recovery-required takes precedence over run status.
    """
    state = process_state.get("voicelab", {}) if state is None else state
    history_dir = RUN_HISTORY_DIR if history_dir is None else history_dir
    models_dir = LORA_MODELS_DIR if models_dir is None else models_dir
    manifest_path = LORA_MODELS_MANIFEST if manifest_path is None else manifest_path
    root_dir = ROOT_DIR if root_dir is None else root_dir

    try:
        runs = [r for r in list_runs(history_dir) if r.get("task") == "voicelab"]
    except Exception as error:
        logger.error("Could not list Voice Lab run history: %s", get_exception_evidence(error))
        runs = []
    try:
        pending_recovery = list_adapters_needing_recovery(models_dir, manifest_path)
    except Exception as error:
        logger.error("Could not scan for pending checkpoint recovery: %s", get_exception_evidence(error))
        pending_recovery = []

    lifecycle = get_task_lifecycle('voicelab', states={'voicelab': state})
    running = lifecycle['running']
    paused = bool(state.get("paused"))
    run_id = state.get("run_id")
    active_record = next((r for r in runs if r.get("id") == run_id), None)

    active = None
    if running:
        idx = state.get("current_task_idx")
        tasks = state.get("tasks") or []
        stage_name = None
        stage_started = None
        if isinstance(idx, int) and 0 <= idx < len(tasks):
            stage_name = tasks[idx].get("name")
        stage_records = (active_record or {}).get("stages") or []
        if isinstance(idx, int) and 0 <= idx < len(stage_records):
            stage_started = stage_records[idx].get("started_at")
        elapsed = _elapsed_seconds(stage_started or (active_record or {}).get("started_at"))
        # Reuse the shared progress/ETA estimator (no new logic, no new poll).
        eta = state.get("eta")
        if eta is None:
            eta = _compute_eta(state)
        active = {
            "run_id": run_id,
            "stage": stage_name,
            "stage_index": idx if isinstance(idx, int) else None,
            "stage_count": len(tasks),
            "paused": paused,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta.get("eta_seconds"),
            "progress": eta.get("progress"),
        }

    last_success = next((_summarize_history_run(r) for r in runs
                         if r.get("status") == "completed"), None)
    last_failure = next((_summarize_history_run(r) for r in runs
                         if r.get("status") in ("failed", "interrupted", "cancelled")), None)

    def _device(record):
        return ((record or {}).get("request") or {}).get("device")

    device = _device(active_record) or (_device(runs[0]) if runs else None)

    if lifecycle['ownership_unconfirmed']:
        status = lifecycle['status']
    elif pending_recovery:
        status = "recovery_required"
    elif running:
        status = "running"
    elif runs:
        newest = runs[0].get("status")
        status = "ok" if newest == "completed" else (newest or "idle")
    else:
        status = "idle"

    if lifecycle['ownership_unconfirmed']:
        next_action = '\n'.join(state.get('logs') or [])
    elif pending_recovery:
        count = len(pending_recovery)
        next_action = (f"Recover {count} interrupted checkpoint operation"
                       f"{'s' if count != 1 else ''} in the LoRA models list "
                       "before starting a new run.")
    elif running:
        next_action = (active_record or {}).get("next_action") or "Wait for the current stage to finish."
    elif runs:
        next_action = runs[0].get("next_action") or "Review the most recent Voice Lab run."
    else:
        next_action = "No Voice Lab runs yet."

    return {
        "status": status,
        "running": running,
        "ownership_unconfirmed": lifecycle['ownership_unconfirmed'],
        "paused": paused,
        "active_run": active,
        "device": device,
        "last_success": last_success,
        "last_failure": last_failure,
        "pending_recovery": pending_recovery,
        "next_action": next_action,
        "build": get_runtime_info(root_dir),
        "run_count": len(runs),
    }


@router.get("/api/voicelab/health")
async def voicelab_health():
    return await asyncio.to_thread(_build_voicelab_health)


def _safe_config_summary() -> dict:
    """Non-sensitive LLM/config fields only — no base_url, api_key, or SSH host."""
    try:
        cfg = load_app_config(CONFIG_PATH)
    except Exception as error:
        logger.error("Could not load app config for diagnostics: %s", get_exception_evidence(error))
        return {"available": False}
    llm = get_active_llm_config(cfg)
    llm_mode = cfg.get("llm_mode", "local")
    return {
        "available": True,
        "llm_mode": llm_mode,
        "model_name": llm.get("model_name"),
        "is_remote_llm": is_active_llm_remote(cfg),
        "remote_ssh_configured": bool((cfg.get("llm_remote_ssh") or "").strip()),
    }


def _voicelab_log_identifiers() -> list:
    """List Voice Lab log file identifiers (name + size) — never their contents."""
    logs = []
    try:
        for name in sorted(os.listdir(API_LOG_DIR)):
            if "voicelab" not in name or not name.endswith(".log"):
                continue
            path = os.path.join(API_LOG_DIR, name)
            try:
                size = os.path.getsize(path)
            except OSError:
                size = None
            logs.append({"name": name, "size_bytes": size})
    except OSError:
        pass
    return logs


def _build_voicelab_diagnostics() -> dict:
    """Assemble a redacted, bounded Voice Lab diagnostics bundle (read-only)."""
    try:
        latest_run = next((r for r in list_runs(RUN_HISTORY_DIR)
                           if r.get("task") == "voicelab"), None)
    except Exception as error:
        logger.error("Could not read latest Voice Lab run for diagnostics: %s", get_exception_evidence(error))
        latest_run = None
    sections = {
        "runtime": get_runtime_info(ROOT_DIR),
        "config": _safe_config_summary(),
        "voicelab_config": _load_voicelab_config(),
        "health": _build_voicelab_health(),
        "latest_run": latest_run,
        "logs": _voicelab_log_identifiers(),
    }
    return diagnostics_module.build_diagnostics(
        sections, home_dir=os.path.expanduser("~"))


@router.get("/api/voicelab/diagnostics")
async def voicelab_diagnostics():
    return await asyncio.to_thread(_build_voicelab_diagnostics)


@router.post("/api/voicelab/preflight")
async def voicelab_preflight(request: VoiceLabRequest):
    report = await asyncio.to_thread(_build_voicelab_preflight, request, _load_voicelab_config())
    return {key: value for key, value in report.items() if not key.startswith("_")}


@router.get("/api/voicelab/config")
async def voicelab_get_config():
    """Return the pipeline paths plus whether each resolves on this machine."""
    cfg = _load_voicelab_config()
    _validate_voicelab_config_paths(cfg)
    zips_dir_ok = False
    try:
        resolved_zips = _resolve_zips_dir(cfg["zips_dir"])
        zips_dir_ok = os.path.isdir(resolved_zips)
    except Exception as e:
        logger.warning("Failed to resolve voicelab zips_dir: %s", get_safe_error(e))

    profiler_paths = get_profiler_paths(ROOT_DIR, DATA_DIR)
    effective_profiler_model = cfg["profiler_model"] or profiler_paths["model"]
    _validate_voicelab_path(effective_profiler_model, "profiler_model")
    profiler_ready = False
    profiler_errors = []
    if os.path.isfile(cfg["rocm_python"]):
        try:
            await asyncio.to_thread(
                _run_profiler_preflight,
                _build_profiler_command(cfg["rocm_python"], effective_profiler_model,
                                        cfg["epub_dirs"]),
                _rocm_env(cfg["rocm_python"]))
            profiler_ready = True
        except HTTPException as e:
            profiler_errors.append(str(e.detail))
    return {
        "config": cfg,
        "checks": {
            "rocm_python": os.path.isfile(cfg["rocm_python"]),
            "batch_train_lora": os.path.isfile(get_voice_lab_script_path(ROOT_DIR, "batch_train_lora.py")),
            "voice_profiler": os.path.isfile(get_voice_lab_script_path(ROOT_DIR, "voice_profiler.py")),
            "voice_analysis": os.path.isfile(get_voice_lab_script_path(ROOT_DIR, "voice_analysis.py")),
            "name_voices": os.path.isfile(get_voice_lab_script_path(ROOT_DIR, "name_voices.py")),
            "profiler_model": os.path.isfile(effective_profiler_model),
            "profiler_environment": profiler_ready,
            "epub_dirs": all(os.path.isdir(path) for path in cfg["epub_dirs"]),
            "zips_dir": zips_dir_ok,
        },
        "profiler_errors": profiler_errors,
        "defaults": VOICELAB_DEFAULTS,
    }


@router.post("/api/voicelab/config")
async def voicelab_save_config(request: VoiceLabConfig):
    def _save():
        with file_lock(VOICELAB_CONFIG_PATH):
            cfg = _load_voicelab_config(for_update=True)
            updates = {k: (v.strip() if isinstance(v, str) else v)
                       for k, v in request.model_dump(exclude_none=True).items()}
            for key in _get_unusable_voicelab_keys(updates):
                raise HTTPException(status_code=400, detail=f"{key} must not contain half of a character "
                                                            "(a lone surrogate).")

            if updates.get("rocm_python"):
                path = updates["rocm_python"]
                if not (os.path.isfile(path) and os.access(path, os.X_OK)):
                    label = _get_safe_voicelab_path_label(path, "rocm_python")
                    raise HTTPException(status_code=400,
                                        detail=f"rocm_python must be an existing, executable file: {label}")
            if updates.get("profiler_model"):
                if not os.path.isfile(updates["profiler_model"]):
                    label = _get_safe_voicelab_path_label(updates["profiler_model"], "profiler_model")
                    raise HTTPException(status_code=400,
                                        detail=f"profiler_model must be an existing file: {label}")
            if "epub_dirs" in updates:
                updates["epub_dirs"] = [path.strip() for path in updates["epub_dirs"] if path.strip()]

            cfg = {**cfg, **updates}
            _validate_voicelab_config_paths(cfg)
            atomic_json_write(cfg, VOICELAB_CONFIG_PATH, allow_nonatomic_fallback=False)
            return {"status": "saved", "config": cfg}

    return await asyncio.to_thread(_save)


def _resolve_zips_dir(raw: str) -> str:
    """Resolve a (possibly relative) zips_dir the same way voicelab_start does.

    zips_dir is a machine-specific path (like rocm_python) and may be
    absolute; relative values are resolved against the runtime data root.
    """
    resolved = os.path.normpath(raw)
    if not os.path.isabs(resolved):
        resolved = os.path.abspath(os.path.join(DATA_DIR, resolved))
    else:
        resolved = os.path.abspath(resolved)
    return resolved


@router.get("/api/voicelab/inspect")
async def voicelab_inspect(zips_dir: Optional[str] = None, dedup: bool = False):
    """Preview what a dedup input folder contains so the UI can show readiness.

    ``dedup`` says that the run will deduplicate first: the datasets are then the source ZIPs."""
    cfg = _load_voicelab_config()
    raw_root = (zips_dir or cfg["zips_dir"]).strip()
    if not raw_root:
        with mark_expected_probe_response(expected=zips_dir is None):
            raise HTTPException(status_code=400, detail="zips_dir is not configured. Set it in Voice Lab settings.")
    root = _resolve_zips_dir(raw_root)
    # Don't enumerate the app's own upload/generated dirs (consistent with the
    # exec-path guard); an external operator-chosen dataset folder is expected.
    _validate_voicelab_path(root, "zips_dir")
    if not os.path.isdir(root):
        missing_default = False
        default_root = _resolve_zips_dir(VOICELAB_DEFAULTS["zips_dir"].strip())
        if os.path.normcase(root) == os.path.normcase(default_root):
            try:
                os.lstat(root)
            except FileNotFoundError:
                missing_default = True
            except OSError:
                pass  # An inaccessible default is still a diagnostic failure.
        folder_label = _get_safe_voicelab_path_label(raw_root, "zips_dir")
        with mark_expected_probe_response(expected=missing_default):
            raise HTTPException(status_code=400, detail=f"Folder not found: {folder_label}")

    narrators = []
    for name in sorted(os.listdir(root)):
        sub = os.path.join(root, name)
        if name.startswith("_") or not os.path.isdir(sub):
            continue
        zips = get_voicelab_zip_files(sub)
        narrators.append({"name": name, "zip_count": len(zips)})

    deduped_dir = os.path.join(root, "_deduped")
    quality_summary = safe_load_json(os.path.join(root, "_quality", "summary.json"), default={})
    deduped_zips = (
        get_voicelab_zip_files(deduped_dir)
        if os.path.isdir(deduped_dir) else []
    )

    manifest = _load_manifest(LORA_MODELS_MANIFEST)
    trained = sum(1 for e in manifest if e.get("zip_source"))
    evaluated = sum(1 for e in manifest if (e.get("evaluation") or {}).get("status") in
                    ("pass", "warning"))
    unnamed = sum(1 for e in manifest
                  if e.get("zip_source") and e.get("dataset_id") and not is_adapter_named(e))
    profiled = sum(1 for e in manifest if e.get("voice_profile"))

    language_info = await asyncio.to_thread(_inspect_voicelab_languages, root, prefer_deduped=not dedup)

    return {
        "zips_dir": root,
        "narrator_count": len(narrators),
        "narrators": narrators,
        "deduped_exists": os.path.isdir(deduped_dir),
        "deduped_count": len(deduped_zips),
        "languages": language_info,
        "quality": {"zip_count": quality_summary.get("zip_count", 0),
                    "warning_clip_count": quality_summary.get("warning_clip_count", 0)},
        "manifest": {"trained": trained, "evaluated": evaluated,
                     "profiled": profiled, "unnamed": unnamed},
    }


def _voicelab_build_commands(req: VoiceLabRequest, cfg: dict, zips_dir: str):
    """Build the (stage_name, command, cwd, env) tuples for the requested stages.

    env is a scrubbed ROCm environment for the stages run under rocm_python, and
    None for the pure-stdlib `name` stage (which correctly runs under the web
    app's own interpreter/env)."""
    rocm = cfg["rocm_python"]
    deduped_dir = os.path.join(zips_dir, "_deduped")
    profiler_model = ((req.profiler_model or cfg["profiler_model"]).strip()
                      or get_profiler_paths(ROOT_DIR, DATA_DIR)["model"])
    rocm_env = _rocm_env(rocm)

    steps = []
    if "quality" in req.stages:
        cmd = [rocm, "-u", get_voice_lab_script_path(ROOT_DIR, "audit_voice_datasets.py"),
               "--zips2", zips_dir]
        steps.append(("quality", cmd, ROOT_DIR, rocm_env))
    if "dedup" in req.stages:
        cmd = [rocm, "-u", get_voice_lab_script_path(ROOT_DIR, "voice_analysis.py"),
               "--phase", "dedup", "--zips2", zips_dir]
        if req.device:
            cmd += ["--device", req.device]
        steps.append(("dedup", cmd, ROOT_DIR, rocm_env))
    if "train" in req.stages:
        cmd = [rocm, "-u", get_voice_lab_script_path(ROOT_DIR, "batch_train_lora.py"),
               "--zips_dir", deduped_dir,
               "--models_dir", LORA_MODELS_DIR,
               "--manifest", LORA_MODELS_MANIFEST,
               # batch_train_lora.py's own --datasets_dir/--train_script/--python
               # defaults are all hardcoded to one specific
               # alexandria-audiobook2.git checkout - pin them to *this* app
               # instance's own paths/train_lora.py/configured rocm_python
               # instead, so a worktree (or any other checkout) running this
               # code extracts/trains with its own paths rather than silently
               # falling back to a different checkout's (datasets_dir was
               # missed in an earlier pass that only caught train_script/python).
               "--datasets_dir", LORA_DATASETS_DIR,
               "--train_script", os.path.join(ROOT_DIR, "app", "train_lora.py"),
               "--python", rocm,
               "--target_loss", str(req.target_loss),
               "--max_epochs", str(req.max_epochs),
               "--lora_r", str(req.lora_r)]
        cmd += ["--candidate_checkpoints", str(req.candidate_checkpoints)]
        if req.language:
            cmd += ["--fallback_language", req.language]
        cmd += [f"--language_for={name}={language}" for name, language in sorted(req.dataset_languages.items())]
        if req.device:
            cmd += ["--device", req.device]
        steps.append(("train", cmd, ROOT_DIR, rocm_env))
    if "evaluate" in req.stages:
        cmd = [rocm, "-u", get_voice_lab_script_path(ROOT_DIR, "evaluate_lora.py"),
               "--manifest", LORA_MODELS_MANIFEST,
               "--models-dir", LORA_MODELS_DIR,
               "--config", CONFIG_PATH]
        if req.device:
            cmd += ["--device", req.device]
        steps.append(("evaluate", cmd, ROOT_DIR, rocm_env))
    if "profile" in req.stages:
        cmd = _build_profiler_command(rocm, profiler_model, cfg["epub_dirs"], req.device)
        steps.append(("profile", cmd, ROOT_DIR, rocm_env))
    if "name" in req.stages:
        # Pure stdlib — safe to run under the web app's own interpreter/env
        cmd = [sys.executable, "-u", get_voice_lab_script_path(ROOT_DIR, "name_voices.py"),
               "--manifest", LORA_MODELS_MANIFEST, "--models-dir", LORA_MODELS_DIR]
        if req.name_apply:
            cmd.append("--apply")
        if req.name_overwrite:
            cmd.append("--overwrite")
        steps.append(("name", cmd, ROOT_DIR, None))
    return steps


def _revalidate_voicelab_runtime(zips_dir: str, rocm_python: str,
                                 profiler_model: str, stages: list[str],
                                 epub_dirs: Optional[list[str]] = None) -> Optional[HTTPException]:
    """Recheck mutable filesystem prerequisites immediately before subprocess launch."""
    error = _revalidate_voicelab_paths(*get_voicelab_path_pairs({
        "zips_dir": zips_dir,
        "rocm_python": rocm_python if any(stage in stages for stage in
            ("quality", "dedup", "train", "evaluate", "profile")) else "",
        "profiler_model": profiler_model if "profile" in stages else "",
        "epub_dirs": epub_dirs if "profile" in stages else [],
    }))
    if error:
        return error
    if any(stage in stages for stage in ("quality", "dedup", "train", "evaluate", "profile")) and not (
            os.path.isfile(rocm_python) and os.access(rocm_python, os.X_OK)):
        label = _get_safe_voicelab_path_label(rocm_python, "rocm_python")
        return HTTPException(status_code=400,
                             detail=f"ROCm interpreter not found or not executable: {label}")
    if "profile" in stages and not os.path.isfile(profiler_model):
        label = _get_safe_voicelab_path_label(profiler_model, "profiler_model")
        return HTTPException(status_code=400,
                             detail=f"profiler_model not found: {label}")
    if "dedup" in stages and not os.path.isdir(zips_dir):
        label = _get_safe_voicelab_path_label(zips_dir, "zips_dir")
        return HTTPException(status_code=400, detail=f"Input folder not found: {label}")
    if "train" in stages and "dedup" not in stages and not os.path.isdir(
            os.path.join(zips_dir, "_deduped")):
        label = _get_safe_voicelab_path_label(zips_dir, "zips_dir")
        return HTTPException(status_code=400,
                             detail=f"No _deduped folder in {label}; run dedup first.")
    return None


@router.post("/api/voicelab/start")
async def voicelab_start(request: VoiceLabRequest, background_tasks: BackgroundTasks):
    """Run the selected pipeline stages in sequence as one cancel/pausable job."""
    request = request.model_copy(update={"stages": get_voicelab_stages(request.stages)})
    cpu_only = is_voicelab_cpu_only(request.stages)

    cfg = _load_voicelab_config()
    preflight = await asyncio.to_thread(_build_voicelab_preflight, request, cfg)
    if not request.preflight_id:
        raise HTTPException(status_code=409, detail="Review the Voice Lab preflight before starting.")
    if request.preflight_id != preflight["preflight_id"]:
        raise HTTPException(status_code=409, detail="Voice Lab inputs changed; review a fresh preflight.")
    if preflight["blockers"]:
        raise HTTPException(status_code=400, detail="; ".join(
            finding["message"] for finding in preflight["blockers"]))
    zips_dir = preflight["_zips_dir"]
    profiler_model = preflight["_profiler_model"]
    _validate_voicelab_config_paths({**cfg, "zips_dir": zips_dir,
                                     "profiler_model": profiler_model})

    steps = _voicelab_build_commands(request, cfg, zips_dir)
    effective_profiler_model = next(
        (command[command.index("--model") + 1]
         for stage, command, _cwd, _env in steps if stage == "profile"), "")
    if cpu_only:
        check_global_gpu_lock("voicelab", cpu_only=True)
    else:
        check_global_gpu_lock("voicelab")
    pending_recovery = list_adapters_needing_recovery(
        LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    if pending_recovery:
        adapters = ", ".join(item["adapter_id"] for item in pending_recovery)
        raise HTTPException(status_code=409,
                            detail=f"Recover pending LoRA checkpoint swaps before Voice Lab starts: {adapters}")

    def _run():
        state = process_state["voicelab"]
        run_id = state.get("run_id")
        _init_batch_state(state,
                          [f"Voice Lab: {len(steps)} stage(s) — {', '.join(s[0] for s in steps)}"],
                          [{"name": s[0], "status": "pending"} for s in steps])
        state["status"] = "running"
        state["process"] = None
        state["pid"] = None

        log_path = _init_task_log("voicelab")
        # The run record goes into the diagnostics bundle: counts per language, no dataset names.
        sanitized_preflight = {key: value for key, value in preflight.items()
                               if not key.startswith("_")}
        sanitized_preflight["languages"] = preflight.get("languages", {}).get("summary", {})
        request_summary = request.model_dump(exclude={"preflight_id", "zips_dir", "dataset_languages"})
        stage_records = [{"name": stage, "status": "pending", "started_at": None,
                          "finished_at": None, "duration_seconds": None,
                          "exit_status": None, "failure": None}
                         for stage, _cmd, _cwd, _env in steps]
        _persist_voicelab_run(run_id, {
            "request": request_summary, "preflight": sanitized_preflight,
            "build": get_runtime_info(ROOT_DIR), "stages": stage_records,
            "log": os.path.relpath(log_path, DATA_DIR) if log_path else None,
            "datasets": sanitized_preflight.get("dataset", {}),
            "adapters_before": len(_load_manifest(LORA_MODELS_MANIFEST)),
            "next_action": "Wait for the current stage to finish.",
        })

        failed = False
        for i, (stage, cmd, cwd, env) in enumerate(steps):
            if state["cancel"]:
                state["logs"].append("Pipeline cancelled.")
                break
            state["current_task_idx"] = i
            state["tasks"][i]["status"] = "running"
            state["logs"].append(f"--- [{i+1}/{len(steps)}] {stage} ---")
            stage_started = time.monotonic()
            stage_records[i] = {**stage_records[i], "status": "running",
                                "started_at": datetime.datetime.now(
                                    datetime.timezone.utc).isoformat()}
            _persist_voicelab_run(run_id, {"stages": stage_records,
                                           "next_action": f"Wait for {stage} to finish."})

            # Each earlier stage may run for hours. Recheck immediately before
            # this subprocess, not only when the background pipeline begins.
            error = _revalidate_voicelab_runtime(
                zips_dir, cfg["rocm_python"], effective_profiler_model, [stage],
                cfg.get("epub_dirs") or [])
            if error:
                reason = get_shareable_text(error.detail)
                state["logs"].append(f"[{stage}] aborted: {reason}")
                state["tasks"][i]["status"] = "failed"
                stage_records[i] = {**stage_records[i], "status": "failed",
                                    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "duration_seconds": round(time.monotonic() - stage_started, 3),
                                    "failure": {"type": "prerequisite_changed",
                                                "message": reason}}
                _persist_voicelab_run(run_id, {"stages": stage_records,
                                               "next_action": "Correct the changed prerequisite and start a new run."})
                failed = True
                break

            try:
                rc, _ = _stream_subprocess_to_logs(cmd, cwd, state, log_prefix=f"[{stage}] ", log_file=log_path, env=env)
            except WindowsOwnerCleanupError:
                raise
            except Exception as e:
                reason = get_safe_error(e)
                state["logs"].append(f"[{stage}] error launching: {reason}")
                state["tasks"][i]["status"] = "failed"
                stage_records[i] = {**stage_records[i], "status": "failed",
                                    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "duration_seconds": round(time.monotonic() - stage_started, 3),
                                    "failure": {"type": "launch_error", "message": reason}}
                _persist_voicelab_run(run_id, {"stages": stage_records,
                                               "next_action": "Review the stage log and retry after correcting the launch error."})
                failed = True
                break

            if state.get("cancel"):
                state["tasks"][i]["status"] = "cancelled"
                stage_records[i] = {**stage_records[i], "status": "cancelled",
                                    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "duration_seconds": round(time.monotonic() - stage_started, 3),
                                    "exit_status": rc, "failure": {"type": "cancelled"}}
                _persist_voicelab_run(run_id, {"stages": stage_records,
                                               "next_action": "Review partial outputs before starting another run."})
                break
            if rc == 0:
                state["tasks"][i]["status"] = "done"
                stage_records[i] = {**stage_records[i], "status": "completed",
                                    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "duration_seconds": round(time.monotonic() - stage_started, 3),
                                    "exit_status": 0}
                _persist_voicelab_run(run_id, {"stages": stage_records,
                                               "adapters_current": len(_load_manifest(LORA_MODELS_MANIFEST)),
                                               "next_action": "Continue to the next stage."})
            else:
                state["tasks"][i]["status"] = "failed"
                state["logs"].append(f"[{stage}] failed (exit {rc}) — stopping pipeline.")
                stage_records[i] = {**stage_records[i], "status": "failed",
                                    "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "duration_seconds": round(time.monotonic() - stage_started, 3),
                                    "exit_status": rc,
                                    "failure": {"type": "nonzero_exit", "exit_status": rc}}
                _persist_voicelab_run(run_id, {"stages": stage_records,
                                               "next_action": f"Review the {stage} log and retry from that stage."})
                failed = True
                break  # later stages depend on earlier ones; don't continue on failure

        state["process"] = None
        state["pid"] = None
        state["running"] = False
        if state.get("cancel"):
            state["status"] = "cancelled"
            _persist_voicelab_run(run_id, {
                "adapters_after": len(_load_manifest(LORA_MODELS_MANIFEST)),
                "next_action": "Review partial outputs before starting another run.",
            })
        elif failed:
            state["status"] = "failed"
            _persist_voicelab_run(run_id, {
                "adapters_after": len(_load_manifest(LORA_MODELS_MANIFEST)),
            })
        else:
            state["status"] = "done"
            state["logs"].append("Voice Lab pipeline finished.")
            _persist_voicelab_run(run_id, {
                "adapters_after": len(_load_manifest(LORA_MODELS_MANIFEST)),
                "next_action": "Review generated adapters and evaluation evidence.",
            })

    schedule_claimed_background_task(background_tasks, "voicelab", _run_claimed_background_task, "voicelab", _run,
                                     cpu_only=cpu_only)
    process_state["voicelab"]["zips_dir"] = zips_dir
    return {"status": "started", "stages": request.stages, "zips_dir": zips_dir}


@router.post("/api/voicelab/cancel")
async def voicelab_cancel():
    return _batch_cancel_helper("voicelab")


@router.post("/api/voicelab/pause")
async def voicelab_pause():
    return _pause_task("voicelab", "No Voice Lab pipeline is currently running.",
                        "Voice Lab is between stages, retry in a moment.",
                        "Voice Lab")


@router.post("/api/voicelab/resume")
async def voicelab_resume():
    return _resume_task("voicelab", "No Voice Lab pipeline is currently running.",
                         "Voice Lab")
