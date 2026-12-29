#!/usr/bin/env python3
"""Generate fixed LoRA probes and write resumable, warning-only evaluations."""

import argparse
import contextlib
import errno
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time
import uuid

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from adapter_artifacts import AdapterValidationError, validate_adapter_artifacts
from adapter_checkpoint_transaction import (ensure_adapter_checkpoint,
    ensure_adapter_generation_snapshot, validate_adapter_checkpoint_generation)
from audio_validation import GeneratedAudioError, remove_stale_audio, validate_finite_audio_values
from config_settings import load_app_config
from lora_evidence import (EVALUATION_EVIDENCE_VERSION, get_evidence_error,
                           get_adapter_generation_sha256, get_adapter_generation_file_identity,
                           get_evaluation_spec_sha256, get_file_sha256, get_tts_model_settings,
                           validate_serving_identity, get_engine_lora_serving_identity)
from device_utils import normalize_device, resolve_device
from link_check import is_link_or_junction
from review_startup import ensure_stdout_prints_all_text, get_path_free_text, get_safe_error, get_safe_file_name
from tts import TTSEngine
from utils import atomic_json_write, is_file_cache_token_trusted, is_path_inside
from voicelab_language import (
    PROBES_BY_LANGUAGE,
    get_score_comparability,
    get_voice_speech_plan,
    normalize_language_code,
    resolve_adapter_language,
)


EVALUATION_VERSION = EVALUATION_EVIDENCE_VERSION
PROBES = PROBES_BY_LANGUAGE["english"]
EVALUATION_SEED = 20260717
MAX_JSON_DEPTH = 100
MAX_JSON_BYTES = 16 * 1024 * 1024
_JSON_TOKEN_RE = re.compile(r'\\.|["{}\[\]]', re.DOTALL)
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_nonfinite_json_constant(token: str):
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _parse_finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON float is not allowed")
    return value


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON object contains duplicate keys")
        result[key] = value
    return result


def _json_text_nesting_exceeds(raw_text: str, limit: int = MAX_JSON_DEPTH) -> bool:
    """Return whether raw JSON text nests containers deeper than limit."""
    depth = 0
    in_string = False
    for match in _JSON_TOKEN_RE.finditer(raw_text):
        token = match.group(0)
        if in_string:
            if token == '"':
                in_string = False
        elif token == '"':
            in_string = True
        elif token in ("{", "["):
            depth += 1
            if depth > limit:
                return True
        elif token in ("}", "]"):
            depth -= 1
            if depth < 0:
                return False
    return False


def _json_nesting_exceeds(value, limit: int = MAX_JSON_DEPTH) -> bool:
    """Return whether container nesting in value exceeds limit."""
    if not isinstance(value, (dict, list, tuple)):
        return False
    if limit < 1:
        return True
    stack = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        children = current.values() if isinstance(current, dict) else current
        for item in children:
            if isinstance(item, (dict, list, tuple)):
                next_depth = depth + 1
                if next_depth > limit:
                    return True
                stack.append((item, next_depth))
    return False


def _has_lone_surrogate(value) -> bool:
    """Return whether any string key or value contains an unpaired UTF-16 surrogate."""
    if isinstance(value, str):
        return bool(_LONE_SURROGATE_RE.search(value))
    if not isinstance(value, (dict, list, tuple)):
        return False
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, item in current.items():
                if isinstance(key, str) and _LONE_SURROGATE_RE.search(key):
                    return True
                if isinstance(item, str):
                    if _LONE_SURROGATE_RE.search(item):
                        return True
                elif isinstance(item, (dict, list, tuple)):
                    stack.append(item)
        else:
            for item in current:
                if isinstance(item, str):
                    if _LONE_SURROGATE_RE.search(item):
                        return True
                elif isinstance(item, (dict, list, tuple)):
                    stack.append(item)
    return False


def _read_regular_json_bytes(path: str, max_bytes: int = MAX_JSON_BYTES) -> bytes:
    """Read bounded bytes from a regular file without following links or blocking on FIFOs."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("JSON byte limit must be a positive integer")
    if is_link_or_junction(path):
        raise OSError(errno.ELOOP, "JSON file must not be a symlink or junction", path)
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise OSError(errno.ELOOP, "JSON file must not be a symlink", path)
    if stat.S_ISDIR(info.st_mode):
        raise OSError(errno.EISDIR, "JSON path is a directory", path)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, "JSON file must be a regular file", path)
    if info.st_size > max_bytes:
        raise ValueError("JSON file exceeds size limit")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(path, flags)
    try:
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EINVAL, "JSON file must be a regular file", path)
        if opened.st_size > max_bytes:
            raise ValueError("JSON file exceeds size limit")
        chunks = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = handle.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    raw_bytes = b"".join(chunks)
    if len(raw_bytes) > max_bytes:
        raise ValueError("JSON file exceeds size limit")
    return raw_bytes


def _load_json_file(
    path: str,
    *,
    expected_type=None,
    max_depth: int = MAX_JSON_DEPTH,
    max_bytes: int = MAX_JSON_BYTES,
):
    """Load one bounded regular UTF-8 JSON file with depth, finite float, and shape checks."""
    raw_bytes = _read_regular_json_bytes(path, max_bytes=max_bytes)
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("JSON file is not valid UTF-8") from error
    if _json_text_nesting_exceeds(raw_text, max_depth):
        raise ValueError("JSON nesting depth exceeds limit")
    try:
        data = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except RecursionError as error:
        raise ValueError("JSON nesting depth exceeds limit") from error
    if _json_nesting_exceeds(data, max_depth):
        raise ValueError("JSON nesting depth exceeds limit")
    if _has_lone_surrogate(data):
        raise ValueError("JSON string contains a lone surrogate")
    if expected_type is not None and not isinstance(data, expected_type):
        raise ValueError(f"Expected JSON {expected_type.__name__}, got {type(data).__name__}")
    return data


def apply_evaluation_seed(seed: int) -> None:
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_evaluation_directory(root: str, name: str) -> str:
    """Resolve one evaluation directory name inside its configured root."""
    if (not isinstance(name, str) or not name or name in (".", "..") or
            os.path.isabs(name) or "/" in name or "\\" in name):
        raise ValueError("evaluation directory ID must be a directory name")
    path = os.path.realpath(os.path.join(root, name))
    if path == os.path.realpath(root) or not is_path_inside(path, root):
        raise ValueError("evaluation directory is outside its root")
    return path


def get_checkpoint_sha256(checkpoint_dir: str) -> str:
    return get_file_sha256(os.path.join(checkpoint_dir, "adapter_model.safetensors"))


def partition_unique_candidates(adapter_dir: str, candidates_root: str, *, production_snapshot=None):
    if not is_path_inside(candidates_root, adapter_dir):
        raise ValueError("evaluation candidates are outside the adapter")
    # Windows st_ctime is creation time: a same-size rewrite can retain every
    # stat field after restoring mtime. Rehash there instead of trusting a
    # cached content identity that native stat cannot attest. Elsewhere, two
    # writes in one clock tick can also leave every stat field equal (#4570), so
    # each file must have been unchanged for a while when the snapshot began.
    if (not sys.platform == "win32"
            and production_snapshot is not None and len(production_snapshot) == 4
            and production_snapshot[1] == get_adapter_generation_file_identity(adapter_dir)
            and all(is_file_cache_token_trusted(entry[1:], production_snapshot[3])
                    for entry in production_snapshot[1])):
        production_generation, _identity, production_hash, _captured_at_ns = production_snapshot
    else:
        production_hash = get_checkpoint_sha256(adapter_dir)
        production_generation = get_adapter_generation_sha256(adapter_dir)
    checkpoint_hashes = {production_generation: "production"}
    unique = []
    duplicates = []
    skipped = []
    if not os.path.isdir(candidates_root):
        return production_hash, unique, duplicates, skipped
    for candidate_id in sorted(os.listdir(candidates_root)):
        candidate_dir = get_evaluation_directory(candidates_root, candidate_id)
        if not os.path.isdir(candidate_dir):
            continue
        try:
            validate_adapter_checkpoint_generation(candidate_dir)
            candidate_hash = get_checkpoint_sha256(candidate_dir)
            candidate_generation = get_adapter_generation_sha256(candidate_dir)
        except (AdapterValidationError, OSError, ValueError, GeneratedAudioError) as error:
            skipped.append({"id": candidate_id, "status": "skipped_incomplete",
                            "reason": str(error)})
            continue
        duplicate_of = checkpoint_hashes.get(candidate_generation)
        if duplicate_of:
            duplicates.append({"id": candidate_id, "duplicate_of": duplicate_of,
                               "sha256": candidate_hash,
                               "adapter_generation_sha256": candidate_generation})
        else:
            checkpoint_hashes[candidate_generation] = candidate_id
            unique.append((candidate_id, candidate_dir, candidate_hash))
    return production_hash, unique, duplicates, skipped


THRESHOLDS = {
    "speaker_similarity_min": 0.55,
    "silence_ratio_max": 0.35,
    "clipping_ratio_max": 0.001,
}


def get_audio_metrics(path: str) -> dict[str, float]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    validate_finite_audio_values(audio, "decoded evaluation PCM")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not len(audio):
        raise ValueError("generated audio is empty")
    absolute = np.abs(audio)
    metrics = {
        "duration_seconds": len(audio) / sample_rate,
        "rms": float(np.sqrt(np.mean(np.square(audio)))),
        "silence_ratio": float(np.mean(absolute < 0.005)),
        "clipping_ratio": float(np.mean(absolute >= 0.99)),
    }
    validate_finite_audio_values(list(metrics.values()), "evaluation metrics")
    return metrics


def get_warnings(metrics: dict) -> list[str]:
    validate_finite_audio_values(list(metrics.values()), "evaluation metrics")
    warnings = []
    if metrics["speaker_similarity"] < THRESHOLDS["speaker_similarity_min"]:
        warnings.append("low_speaker_similarity")
    if metrics["silence_ratio"] > THRESHOLDS["silence_ratio_max"]:
        warnings.append("excess_silence")
    if metrics["clipping_ratio"] > THRESHOLDS["clipping_ratio_max"]:
        warnings.append("clipping")
    return warnings


def load_embedding_audio(path: str):
    import torch
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    peak = np.max(np.abs(audio)) if len(audio) else 0.0
    if peak:
        audio = audio / peak
    return torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)


def get_speaker_similarity(model, reference_path: str, probe_path: str,
                           device: str) -> float:
    import torch
    with torch.no_grad():
        reference = model.encode_batch(load_embedding_audio(reference_path).to(device)).flatten()
        probe = model.encode_batch(load_embedding_audio(probe_path).to(device)).flatten()
        return float(torch.nn.functional.cosine_similarity(reference, probe, dim=0).cpu())


def get_adapter_evaluation_plan(entry: dict, adapter_dir: str, config: dict) -> dict:
    """Return the sentences, engine settings and language one voice is tested with."""
    voice = resolve_adapter_language(adapter_dir, entry)
    return {**get_voice_speech_plan(config, voice), "language": voice.dataset_language or "unknown"}


def build_not_tested_evaluation(adapter_dir: str, language: str, reason: str,
                                synthesis_settings: dict) -> dict:
    """Record a clean not_tested evaluation when no probes exist for a language."""
    with ensure_adapter_generation_snapshot(adapter_dir, validate=True) as (snapshot, generation):
        reference_path = os.path.join(snapshot, "ref_sample.wav")
        return {
            "version": EVALUATION_VERSION,
            "evidence": {
                "checkpoint_sha256": get_checkpoint_sha256(snapshot),
                "reference_audio_sha256": get_file_sha256(reference_path),
                "adapter_generation_sha256": generation,
                "evaluator": "evaluate_lora.py",
            },
            "status": "not_tested",
            "reason": reason,
            "language": language,
            "warning_only": True,
            "warnings": [],
            "thresholds": THRESHOLDS,
            "synthesis_settings": synthesis_settings,
            "score_comparability": get_score_comparability(language, tested=False),
            "evaluated_at": time.time(),
            "probes": [],
        }


def is_complete_evaluation(result: dict, adapter_dir: str, synthesis_settings=None,
                           expected_serving_identity=None, *,
                           probes=PROBES, expected_language: str | None = None) -> bool:
    if not isinstance(result, dict) or _json_nesting_exceeds(result):
        return False
    if type(result.get("version")) is not int or result.get("version") != EVALUATION_VERSION:
        return False
    if probes is None:
        if result.get("status") != "not_tested":
            return False
        evidence = result.get("evidence")
        if not isinstance(evidence, dict):
            return False
        try:
            current_gen = get_adapter_generation_sha256(adapter_dir)
        except OSError:
            return False
        return (
            result.get("version") == EVALUATION_VERSION
            and evidence.get("adapter_generation_sha256") == current_gen
            and (expected_language is None or result.get("language") == expected_language)
        )
    result_probes = result.get("probes")
    if not isinstance(result_probes, list):
        return False
    for probe in result_probes:
        if not isinstance(probe, dict):
            return False
        if "metrics" in probe:
            if not isinstance(probe["metrics"], dict):
                return False
            if any(isinstance(value, (bool, np.bool_)) for value in probe["metrics"].values()):
                return False
            try:
                validate_finite_audio_values(list(probe["metrics"].values()), "cached evaluation metrics")
            except (ValueError, OverflowError):
                return False
    if "candidate_recommendation" in result:
        recommendation = result["candidate_recommendation"]
        if not isinstance(recommendation, dict):
            return False
        cleanup = recommendation.get("cleanup")
        if not isinstance(cleanup, dict) or cleanup.get("status") != "complete":
            return False
    try:
        settings = get_tts_model_settings({}) if synthesis_settings is None else synthesis_settings
        recommendation = result.get("candidate_recommendation")
        if recommendation is not None:
            recommended = recommendation.get("recommended")
            if not isinstance(recommended, str) or not recommended:
                return False
            if recommended != "production":
                candidate_dir = get_evaluation_directory(os.path.join(adapter_dir, "candidates"), recommended)
                candidate_result = _load_json_file(
                    os.path.join(candidate_dir, "evaluation.json"),
                    expected_type=dict,
                )
                if not is_complete_evaluation(
                        candidate_result, candidate_dir, settings, expected_serving_identity,
                        probes=probes, expected_language=expected_language):
                    return False
        return (
            get_evidence_error(
                result, adapter_dir,
                get_evaluation_spec_sha256(probes, EVALUATION_SEED, THRESHOLDS, settings,
                                           serving_identity=expected_serving_identity),
                expected_synthesis_settings=settings,
                expected_serving_identity=expected_serving_identity,
                require_current_serving=True) is None
            and [item.get("id") for item in result.get("probes", [])]
            == [probe_id for probe_id, _text in probes]
        )
    except (OSError, ValueError, RecursionError):
        return False


@contextlib.contextmanager
def ensure_evaluation_source(result, adapter_dir, synthesis_settings,
                             expected_serving_identity=None, require_current_serving=False):
    """Admit current serving bytes before publishing captured evaluation evidence."""
    with ensure_adapter_checkpoint(adapter_dir) as current:
        validate_adapter_checkpoint_generation(current)
        error = get_evidence_error(
            result, str(current), expected_synthesis_settings=synthesis_settings,
            expected_serving_identity=expected_serving_identity,
            require_current_serving=require_current_serving)
        if error:
            raise ValueError(error)
        yield str(current)


class HistoricalEvaluationPreserved(ValueError):
    pass


def remove_unpublished_probe_audio(result, adapter_dir):
    try:
        published = _load_json_file(
            os.path.join(adapter_dir, "evaluation.json"),
            expected_type=dict,
        )
        probes = published.get("probes")
        if not isinstance(probes, list):
            retained = set()
        else:
            retained = set()
            for probe in probes:
                if not isinstance(probe, dict):
                    retained = set()
                    break
                audio_file = probe.get("audio_file")
                if not isinstance(audio_file, str):
                    retained = set()
                    break
                retained.add(audio_file)
    except FileNotFoundError:
        retained = set()
    except (ValueError, RecursionError):
        retained = set()
    for probe in result["probes"]:
        if probe["audio_file"] not in retained:
            remove_stale_audio(os.path.join(adapter_dir, probe["audio_file"]))


def evaluate_adapter(entry: dict, models_dir: str, engine: TTSEngine,
                     embedding_model, device: str, adapter_dir_override: str | None = None,
                     *, synthesis_settings=None, expected_generation=None,
                     allow_historical_replacement=False, probes=None,
                     evaluation_language: str | None = None) -> dict:
    adapter_id = entry["id"]
    production_dir = get_evaluation_directory(models_dir, adapter_id)
    adapter_dir = os.path.realpath(adapter_dir_override) if adapter_dir_override else production_dir
    if not is_path_inside(adapter_dir, production_dir):
        raise ValueError("evaluation override is outside the adapter")
    if not os.path.isfile(os.path.join(adapter_dir, "ref_sample.wav")):
        raise FileNotFoundError(f"missing ref_sample.wav for {adapter_id}")
    settings_reader = getattr(engine, "get_model_settings", None)
    if synthesis_settings is None:
        if not callable(settings_reader):
            raise ValueError("Evaluation requires declared synthesis settings")
        synthesis_settings = settings_reader()
    settings = get_tts_model_settings({"tts": synthesis_settings})
    active_probes = PROBES if probes is None else tuple(probes)
    active_language = (
        normalize_language_code(evaluation_language)
        or normalize_language_code(settings.get("language"))
        or "english"
    )
    with ensure_adapter_generation_snapshot(adapter_dir, validate=True) as (snapshot, generation), \
            contextlib.ExitStack() as probe_cleanup:
        if expected_generation is not None and generation != expected_generation:
            raise ValueError("Adapter serving generation changed since evaluation admission")
        reference_path = os.path.join(snapshot, "ref_sample.wav")
        serving_identity = None
        probe_results = []
        for probe_index, (probe_id, text) in enumerate(active_probes):
            if get_adapter_generation_sha256(snapshot) != generation:
                raise ValueError("Captured evaluation inputs changed during generation")
            if callable(settings_reader) and settings_reader() != settings:
                raise ValueError("Engine synthesis settings changed during evaluation")
            probe_seed = EVALUATION_SEED + probe_index
            apply_evaluation_seed(probe_seed)
            filename = f"evaluation_{probe_id}_{uuid.uuid4().hex}.wav"
            output_path = os.path.join(adapter_dir, filename)
            probe_cleanup.callback(remove_stale_audio, output_path)
            generated = engine.generate_voice(
                text=text, instruct_text="", speaker="_evaluation_",
                voice_config={"_evaluation_": {
                    "type": "lora", "adapter_id": adapter_id, "adapter_path": snapshot,
                    "adapter_generation_sha256": generation, "seed": probe_seed,
                }},
                output_path=output_path,
            )
            if generated is False or not os.path.isfile(output_path):
                raise RuntimeError(f"probe generation failed: {probe_id}")
            observed_identity = get_engine_lora_serving_identity(engine)
            if probe_index == 0:
                serving_identity = observed_identity
                if (serving_identity is None and not allow_historical_replacement
                        and os.path.lexists(os.path.join(adapter_dir, "evaluation.json"))):
                    try:
                        existing = _load_json_file(
                            os.path.join(adapter_dir, "evaluation.json"),
                            expected_type=dict,
                        )
                    except (ValueError, RecursionError) as error:
                        raise ValueError(
                            "Unobserved evaluation cannot replace an existing report without --overwrite"
                        ) from error
                    if get_evidence_error(existing, adapter_dir) is None:
                        raise HistoricalEvaluationPreserved(
                            "Serving mode unobserved; existing report retained as historical. "
                            "Use --overwrite explicitly to replace it.")
                    raise ValueError("Unobserved evaluation cannot replace an existing report without --overwrite")
            elif observed_identity != serving_identity:
                raise ValueError("LoRA serving identity changed during evaluation")
            metrics = get_audio_metrics(output_path)
            metrics["speaker_similarity"] = get_speaker_similarity(
                embedding_model, reference_path, output_path, device)
            warnings = get_warnings(metrics)
            probe_results.append({
                "id": probe_id, "text": text, "audio_file": filename, "seed": probe_seed,
                "audio_sha256": get_file_sha256(output_path),
                "metrics": metrics, "warnings": warnings,
            })
        if (get_adapter_generation_sha256(snapshot) != generation
                or (callable(settings_reader) and settings_reader() != settings)):
            raise ValueError("Captured evaluation inputs changed during generation")
        if get_engine_lora_serving_identity(engine) != serving_identity:
            raise ValueError("LoRA serving identity changed during evaluation")
        warnings = sorted({warning for probe in probe_results for warning in probe["warnings"]})
        result = {
            "version": EVALUATION_VERSION,
            "evidence": {
                "checkpoint_sha256": get_checkpoint_sha256(snapshot),
                "reference_audio_sha256": get_file_sha256(reference_path),
                "adapter_generation_sha256": generation,
                "evaluation_spec_sha256": get_evaluation_spec_sha256(
                    active_probes, EVALUATION_SEED, THRESHOLDS, settings,
                    serving_identity=serving_identity),
                "evaluator": "evaluate_lora.py",
            },
            "status": "warning" if warnings else "pass",
            "language": active_language,
            "score_comparability": get_score_comparability(active_language, tested=True),
            "warning_only": True,
            "warnings": warnings,
            "thresholds": THRESHOLDS,
            "synthesis_settings": settings,
            "evaluated_at": time.time(),
            "probes": probe_results,
        }
        if serving_identity is not None:
            result["evidence"]["serving_identity"] = serving_identity
        with ensure_evaluation_source(result, adapter_dir, settings,
                                      expected_serving_identity=serving_identity,
                                      require_current_serving=serving_identity is not None):
            pass
        probe_cleanup.pop_all()
        return result


def get_evaluation_rank(result: dict) -> tuple:
    probes = result.get("probes", [])
    similarities = [probe["metrics"]["speaker_similarity"] for probe in probes]
    clipping = [probe["metrics"]["clipping_ratio"] for probe in probes]
    silence = [probe["metrics"]["silence_ratio"] for probe in probes]
    return (
        len(result.get("warnings", [])),
        -(sum(similarities) / len(similarities)) if similarities else 0.0,
        sum(clipping) / len(clipping) if clipping else 1.0,
        sum(silence) / len(silence) if silence else 1.0,
    )


def get_candidate_recommendation(evaluations: dict[str, dict]) -> dict:
    ranked = sorted((get_evaluation_rank(result),
                     0 if candidate_id == "production" else 1, candidate_id)
                    for candidate_id, result in evaluations.items())
    _rank, _production_priority, recommended = ranked[0]
    return {
        "recommended": recommended,
        "production_unchanged": True,
        "reason": "fewest warnings, then highest mean speaker similarity, clipping, and silence",
        "ranking": [candidate_id for _rank, _priority, candidate_id in ranked],
    }


def cleanup_candidates(adapter_dir: str, keep_candidate: str | None,
                       admitted_candidates: list[str]) -> list[str]:
    candidates_root = get_evaluation_directory(adapter_dir, "candidates")
    paths = [(name, get_evaluation_directory(candidates_root, name))
             for name in sorted(admitted_candidates)]
    if any(is_link_or_junction(os.path.join(candidates_root, name)) for name, _path in paths):
        raise ValueError("evaluation cleanup candidate must not be a symlink or junction")
    removed = []
    if not os.path.isdir(candidates_root):
        return removed
    for name, path in paths:
        if os.path.isdir(path) and name != keep_candidate:
            shutil.rmtree(path)
            removed.append(name)
    return removed


def get_retained_candidate_records(records: list[dict], recommended: str,
                                   skipped_candidates: list[dict] = ()) -> list[dict]:
    retained = {
        item["id"]
        for item in (skipped_candidates if isinstance(skipped_candidates, (list, tuple)) else ())
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    if isinstance(recommended, str) and recommended and recommended != "production":
        retained.add(recommended)
    if not isinstance(records, (list, tuple)):
        return []
    return [record for record in records if isinstance(record, dict) and record.get("id") in retained]


def main() -> int:
    ensure_stdout_prints_all_text()
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", type=normalize_device, default="auto",
                        help="ECAPA scorer device (not TTS serving): auto, cpu, cuda, cuda:N, mps, rocm, or hip")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = _load_json_file(args.manifest, expected_type=list)
    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError("manifest entries must be JSON objects")
        if entry.get("id") != "":
            get_evaluation_directory(args.models_dir, entry.get("id"))
    device = resolve_device(args.device)
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig
    from model_revisions import get_model_revision
    embedding_model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(args.models_dir, ".evaluation_ecapa"),
        fetch_config=FetchConfig(revision=get_model_revision("speechbrain/spkrec-ecapa-voxceleb")),
        run_opts={"device": device},
    )
    embedding_model.eval()
    config = load_app_config(args.config)
    default_synthesis_settings = get_tts_model_settings(config)
    engine = TTSEngine(config)
    current_engine_language = default_synthesis_settings["language"]

    def _ensure_engine_for_language(target_language: str):
        nonlocal engine, current_engine_language
        if target_language == current_engine_language and engine is not None:
            return engine
        engine = None
        gc.collect()
        lang_config = dict(config)
        lang_config["tts"] = {**dict(config.get("tts") or {}), "language": target_language}
        engine = TTSEngine(lang_config)
        current_engine_language = target_language
        return engine

    def _get_other_engine_language(entry):
        # Voices in one language follow each other: every change of language loads the model again.
        if not entry.get("id"):
            return ""
        plan = get_adapter_evaluation_plan(entry, get_evaluation_directory(args.models_dir, entry["id"]), config)
        language = plan["synthesis_settings"]["language"]
        return "" if language == default_synthesis_settings["language"] else language

    failures = 0
    manifest_needs_save = not manifest
    for entry in sorted(manifest, key=_get_other_engine_language):
        adapter_id = entry.get("id", "")
        if not adapter_id:
            continue
        adapter_dir = get_evaluation_directory(args.models_dir, adapter_id)
        result_path = os.path.join(adapter_dir, "evaluation.json")
        if not os.path.isdir(adapter_dir):
            continue
        plan = get_adapter_evaluation_plan(entry, adapter_dir, config)
        adapter_probes = plan["probes"]
        synthesis_settings = plan["synthesis_settings"]
        adapter_language = plan["language"]
        existing = {}
        try:
            existing = _load_json_file(result_path, expected_type=dict)
        except (OSError, ValueError, RecursionError):
            pass
        expected_identity = get_engine_lora_serving_identity(engine) if adapter_probes is not None else None
        if not args.overwrite and is_complete_evaluation(
                existing, adapter_dir, synthesis_settings,
                expected_serving_identity=expected_identity,
                probes=adapter_probes, expected_language=adapter_language):
            print(f"SKIP {adapter_id} — evaluation complete", flush=True)
            entry["evaluation"] = {key: existing.get(key) for key in
                                   ("version", "status", "warnings", "evaluated_at")}
            if existing.get("language"):
                entry["evaluation"]["language"] = existing["language"]
            if existing.get("reason"):
                entry["evaluation"]["reason"] = existing["reason"]
            recommendation = existing.get("candidate_recommendation")
            if (isinstance(recommendation, dict)
                    and isinstance(recommendation.get("recommended"), str)
                    and recommendation["recommended"]):
                entry["evaluation"]["recommended_candidate"] = recommendation["recommended"]
                entry["evaluation_candidates"] = get_retained_candidate_records(
                    entry.get("evaluation_candidates", []), recommendation["recommended"],
                    recommendation.get("skipped_candidates", []))
            manifest_needs_save = True
            continue
        if adapter_probes is None:
            reason = f"No evaluation test sentences exist for language '{adapter_language}'; not scored on English."
            print(f"NOT TESTED {adapter_id} — {reason}", flush=True)
            try:
                result = build_not_tested_evaluation(
                    adapter_dir, adapter_language, reason, synthesis_settings
                )
                atomic_json_write(result, result_path, allow_nonatomic_fallback=False)
                entry["evaluation"] = {
                    "version": result["version"],
                    "status": "not_tested",
                    "language": adapter_language,
                    "reason": reason,
                    "warnings": [],
                    "evaluated_at": result["evaluated_at"],
                }
            except (AdapterValidationError, OSError, ValueError, GeneratedAudioError) as error:
                failures += 1
                print(f"  EVALUATION FAILED — {get_safe_file_name(adapter_id)}: {get_safe_error(error)}", flush=True)
                entry["evaluation"] = {"version": EVALUATION_VERSION, "status": "failed",
                                       "warnings": [str(error)], "evaluated_at": time.time()}
            atomic_json_write(manifest, args.manifest, allow_nonatomic_fallback=False)
            manifest_needs_save = False
            continue
        active_engine = None  # the last reference: the old model has to go before the next one loads
        active_engine = _ensure_engine_for_language(synthesis_settings["language"])
        print(f"EVALUATE {adapter_id} ({adapter_language})", flush=True)
        probe_attempts = []
        candidate_id = "production"
        publication_started = False
        try:
            captured_at_ns = time.time_ns()  # before the stat, so a slow capture stays conservative
            checkpoint_identity = get_adapter_generation_file_identity(adapter_dir)
            result = evaluate_adapter(entry, args.models_dir, active_engine, embedding_model, device,
                                      synthesis_settings=synthesis_settings,
                                      allow_historical_replacement=args.overwrite,
                                      probes=adapter_probes,
                                      evaluation_language=adapter_language)
            probe_attempts.append((result, adapter_dir, candidate_id))
            serving_identity = (result.get("evidence") or {}).get("serving_identity")
            evaluations = {"production": result}
            candidates_root = os.path.join(adapter_dir, "candidates")
            production_hash, unique_candidates, duplicate_candidates, skipped_candidates = (
                partition_unique_candidates(adapter_dir, candidates_root,
                    production_snapshot=(result["evidence"]["adapter_generation_sha256"],
                        checkpoint_identity, result["evidence"]["checkpoint_sha256"], captured_at_ns)))
            result["checkpoint_sha256"] = production_hash
            available_candidates = [candidate_id for candidate_id, _path, _hash
                                    in unique_candidates]
            available_candidates.extend(item["id"] for item in duplicate_candidates)
            admitted_generations = {item["id"]: item["adapter_generation_sha256"]
                                    for item in duplicate_candidates}
            for item in skipped_candidates:
                print(f"  candidate {item['id']} — incomplete, preserved: {get_path_free_text(item['reason'])}",
                      flush=True)
            for item in duplicate_candidates:
                print(f"  candidate {item['id']} — duplicate of {item['duplicate_of']}, skipped",
                      flush=True)
            for candidate_id, candidate_dir, candidate_hash in unique_candidates:
                print(f"  candidate {candidate_id}", flush=True)
                candidate_generation = get_adapter_generation_sha256(candidate_dir)
                admitted_generations[candidate_id] = candidate_generation
                try:
                    candidate_result = evaluate_adapter(
                        entry, args.models_dir, active_engine, embedding_model, device,
                        adapter_dir_override=candidate_dir, synthesis_settings=synthesis_settings,
                        expected_generation=candidate_generation,
                        allow_historical_replacement=args.overwrite,
                        probes=adapter_probes,
                        evaluation_language=adapter_language)
                except HistoricalEvaluationPreserved as preserved:
                    if serving_identity is not None:
                        raise
                    print(f"  candidate {candidate_id} HISTORICAL RETAINED — {preserved}", flush=True)
                    continue
                probe_attempts.append((candidate_result, candidate_dir, candidate_id))
                if candidate_result["evidence"]["checkpoint_sha256"] != candidate_hash:
                    raise ValueError("Candidate weights changed since evaluation admission")
                candidate_result["checkpoint_sha256"] = candidate_hash
                if (candidate_result.get("evidence") or {}).get("serving_identity") != serving_identity:
                    raise ValueError("Evaluation serving identity changed across candidates")
                with ensure_evaluation_source(
                        candidate_result, candidate_dir, synthesis_settings,
                        expected_serving_identity=get_engine_lora_serving_identity(active_engine),
                        require_current_serving=serving_identity is not None) as current:
                    publication_started = True
                    atomic_json_write(candidate_result, os.path.join(current, "evaluation.json"), allow_nonatomic_fallback=False)
                evaluations[candidate_id] = candidate_result
            candidate_id = "production"
            if serving_identity is None:
                if get_engine_lora_serving_identity(active_engine) is not None:
                    raise ValueError("LoRA serving identity changed before historical publication")
                with ensure_evaluation_source(result, adapter_dir, synthesis_settings) as current:
                    publication_started = True
                    atomic_json_write(result, os.path.join(current, "evaluation.json"), allow_nonatomic_fallback=False)
                entry["evaluation"] = {key: result[key] for key in
                                       ("version", "status", "warnings", "evaluated_at")}
                entry["evaluation"]["language"] = adapter_language
                print("  HISTORICAL — serving mode unobserved; ranking, promotion and cleanup unavailable",
                      flush=True)
                atomic_json_write(manifest, args.manifest, allow_nonatomic_fallback=False)
                manifest_needs_save = False
                continue
            observed_identities = set()
            for evaluated in evaluations.values():
                identity = validate_serving_identity(
                    (evaluated.get("evidence") or {}).get("serving_identity"))
                if identity is None:
                    raise ValueError("Evaluation serving identity is missing or unknown")
                observed_identities.add(json.dumps(identity, sort_keys=True))
            if len(observed_identities) != 1:
                raise ValueError("Evaluation serving identity changed across candidates")
            if get_engine_lora_serving_identity(active_engine) != result["evidence"]["serving_identity"]:
                raise ValueError("LoRA serving identity changed before candidate selection")
            recommendation = get_candidate_recommendation(evaluations)
            keep = (recommendation["recommended"]
                    if recommendation["recommended"] != "production" else None)
            available_candidates = sorted(available_candidates)
            recommendation["skipped_candidates"] = skipped_candidates
            recommendation["duplicate_candidates"] = duplicate_candidates
            recommendation["cleanup"] = {
                "status": "pending",
                "planned_removals": [candidate_id for candidate_id in available_candidates
                                     if candidate_id != keep],
                "removed_candidates": [],
            }
            recommendation["candidate_metrics"] = {
                candidate_id: {"rank": get_evaluation_rank(candidate_result),
                               "status": candidate_result["status"],
                               "warnings": candidate_result["warnings"]}
                for candidate_id, candidate_result in evaluations.items()
            }
            recommendation["candidate_metrics"].update({
                item["id"]: {"status": "skipped_duplicate",
                              "duplicate_of": item["duplicate_of"]}
                for item in duplicate_candidates
            })
            result["candidate_recommendation"] = recommendation
            # Persist the comparison and cleanup plan before removing any
            # generated candidate directory. A crash can then be diagnosed and
            # resumed without silently losing the selection evidence.
            with ensure_evaluation_source(
                    result, adapter_dir, synthesis_settings,
                    expected_serving_identity=get_engine_lora_serving_identity(active_engine),
                    require_current_serving=True) as current:
                for candidate_id, generation in admitted_generations.items():
                    candidate_dir = get_evaluation_directory(os.path.join(current, "candidates"), candidate_id)
                    validate_adapter_checkpoint_generation(candidate_dir)
                    if get_adapter_generation_sha256(candidate_dir) != generation:
                        raise ValueError("Candidate serving generation changed before evaluation cleanup")
                candidate_id = "production"
                current_result_path = os.path.join(current, "evaluation.json")
                publication_started = True
                atomic_json_write(result, current_result_path, allow_nonatomic_fallback=False)
                recommendation["cleanup"]["removed_candidates"] = cleanup_candidates(
                    current, keep, available_candidates)
                recommendation["cleanup"]["status"] = "complete"
                atomic_json_write(result, current_result_path, allow_nonatomic_fallback=False)
            entry["evaluation"] = {key: result[key] for key in
                                   ("version", "status", "warnings", "evaluated_at")}
            entry["evaluation"]["language"] = adapter_language
            entry["evaluation"]["recommended_candidate"] = recommendation["recommended"]
            entry["evaluation_candidates"] = get_retained_candidate_records(
                entry.get("evaluation_candidates", []), recommendation["recommended"],
                recommendation.get("skipped_candidates", []))
            print(f"  {result['status'].upper()} — {', '.join(result['warnings']) or 'clean'}",
                  flush=True)
        except HistoricalEvaluationPreserved as preserved:
            if not probe_attempts:
                print(f"  HISTORICAL RETAINED — {preserved}", flush=True)
                continue
            failures += 1
            message = "Evaluation serving identity became unobserved across candidates"
            print(f"  FAILED — {message}", flush=True)
            if not publication_started:
                continue
            entry["evaluation"] = {"version": EVALUATION_VERSION, "status": "failed",
                                   "warnings": [message], "evaluated_at": time.time()}
        except Exception as error:
            failures += 1
            print(f"  EVALUATION FAILED — {get_safe_file_name(candidate_id)}: {get_safe_error(error)}", flush=True)
            if "evaluation" in entry and not publication_started:
                continue
            entry["evaluation"] = {"version": EVALUATION_VERSION, "status": "failed",
                                   "warnings": [str(error)], "evaluated_at": time.time()}
        finally:
            for attempt, checkpoint_dir, attempt_id in probe_attempts:
                try:
                    remove_unpublished_probe_audio(attempt, checkpoint_dir)
                except OSError as cleanup_error:
                    failures += 1
                    print(f"  PROBE CLEANUP FAILED — {get_safe_file_name(attempt_id)}: "
                          f"{type(cleanup_error).__name__}", flush=True)
        atomic_json_write(manifest, args.manifest, allow_nonatomic_fallback=False)
        manifest_needs_save = False
    if manifest_needs_save:
        atomic_json_write(manifest, args.manifest, allow_nonatomic_fallback=False)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
