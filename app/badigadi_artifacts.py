"""Checkpoint, manifest, path, log, and publication helpers extracted from generate_script."""

import hashlib
import json
import math
import os
import re
import time
from chunk_quality import get_chunk_schema_findings, is_trigram_only_near_miss
from chunk_status_journal import is_active_script_output
from generation_checkpoint_shards import (
    GenerationCheckpointShards,
    get_generation_checkpoint_artifacts,
    load_generation_shard_checkpoint,
    remove_generation_shard_checkpoint,
)
from generation_completion import get_file_sha256
from llm_provider import get_run_fingerprint_identity
from script_repair import build_deterministic_repair
from speaker_identity import stabilize_speaker_identities
from utils import atomic_json_write, get_runtime_data_dir, is_path_inside
from validation_reporting import get_log_safe_value, get_text_fingerprint

def get_generation_checkpoint_path(output_path):
    return output_path + ".generation_checkpoint.json"


def get_generation_quality_path(output_path):
    return output_path + ".generation_quality.json"


def get_response_log_path(log_name):
    """Return a contained response-log path without creating directories."""
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "logs"))
    run_id = os.environ.get("ALEXANDRIA_RUN_ID")
    if not run_id:
        return os.path.join(log_dir, log_name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
        raise ValueError("ALEXANDRIA_RUN_ID must be a single safe run identifier")
    stem, extension = os.path.splitext(log_name)
    response_base = os.path.join(log_dir, "responses")
    response_dir = os.path.join(response_base, run_id)
    log_path = os.path.join(response_dir, stem + (extension or ".log"))
    if not is_path_inside(log_path, response_base):
        raise ValueError("Response log escapes the run-response directory")
    return log_path


# Requests are ~5x the size of replies; one book's Pass 2 is ~1,000 calls.
REQUEST_LOG_MAX_BYTES = 50 * 1024 * 1024


def get_request_log_path(response_log_path):
    """The request log beside a response log: llm_responses.log ->
    llm_responses.requests.log, joined to replies by request id.

    Blocks describe prepared logical attempts, which may fail before a reply
    or contain multiple SDK retries or schema-fallback wire requests.
    """
    stem, extension = os.path.splitext(response_log_path)
    return f"{stem}.requests{extension or '.log'}"


def get_llm_request_log_metadata(request_id, model_name, params, requested_max,
                                 effective_max, response_format, extra_body):
    """Project prepared arguments/state; never inspect client credentials.

    Provider wrappers can still add defaults, intersect budgets or adapt these
    arguments. This snapshot keeps the typed sampling inputs. The log headline
    reports the effective temperature for the selected provider.
    Unknown options are explicitly omitted, not treated as captured.
    """
    options = {}
    for key in ('top_k', 'min_p', 'banned_tokens', 'reasoning_effort', 'seed'):
        if key not in extra_body:
            continue
        value = extra_body[key]
        valid = (value is None or
                 (key in ('top_k', 'seed') and type(value) is int) or
                 (key == 'min_p' and (type(value) is int
                                     or type(value) is float and math.isfinite(value))) or
                 (key == 'reasoning_effort' and type(value) is str) or
                 (key == 'banned_tokens' and type(value) is list
                  and all(type(item) is str for item in value)))
        if valid:
            options[key] = list(value) if isinstance(value, list) else value
    omitted = bool(extra_body.keys() - options.keys())
    if 'chat_template_kwargs' in extra_body:
        template = extra_body['chat_template_kwargs']
        if type(template) is dict:
            projected = {}
            if 'enable_thinking' in template and type(template['enable_thinking']) is bool:
                projected['enable_thinking'] = template['enable_thinking']
            options['chat_template_kwargs'] = projected
            omitted = bool(extra_body.keys() - options.keys() or template.keys() - projected.keys())

    budget, budget_omitted = {}, False
    for name in ('context_length', 'hard_max_tokens', 'max_input_tokens',
                 'request_output_ceiling', 'request_initial_max_tokens',
                 'reasoning_allowance', 'observed_calls'):
        value = getattr(params, name)
        if value is None or type(value) is int:
            budget[name] = value
        else:
            budget_omitted = True
    budget.update(requested_max_tokens=requested_max, effective_max_tokens=effective_max)
    reservation, reservation_omitted = None, False
    original = getattr(params, 'reasoning_reservation', None)
    if original is not None:
        reservation = {}
        if type(original) is dict:
            for name, value in original.items():
                if (name in ('entry_count', 'per_entry_tokens', 'raw', 'applied', 'limit')
                        and (value is None or type(value) is int)):
                    reservation[name] = value
                elif name == 'scope' and value in ('unobserved', 'context', 'output_only'):
                    reservation[name] = value
                else:
                    reservation_omitted = True
        else:
            reservation_omitted = True
    sampling = {}
    for name in ('temperature', 'top_p', 'presence_penalty'):
        value = getattr(params, name)
        if type(value) is int or type(value) is float and math.isfinite(value):
            sampling[name] = value
    return {
        'version': 1, 'request_id': request_id, 'prepared_at_unix_seconds': time.time(),
        'run_id': os.environ.get('ALEXANDRIA_RUN_ID') or None, 'model': model_name,
        'scope': 'shared_completion_arguments_before_provider_adaptation',
        'sampling': sampling, 'sampling_fields_omitted': len(sampling) != 3,
        'response_format': response_format, 'extra_body': options,
        'provider_options_omitted': omitted, 'budget': budget,
        'budget_fields_omitted': budget_omitted, 'reasoning_reservation': reservation,
        'reasoning_reservation_fields_omitted': reservation_omitted,
    }


def get_returned_values_note(quality):
    """Log-only note of what the model answered for each finding that records
    it; kept out of the retry feedback so logging never changes the prompt."""
    returned = [f"entry {finding.get('entry_number')}: {get_log_safe_value(finding['returned'])}"
                for finding in quality.get("findings", []) if "returned" in finding]
    return f"; returned=[{', '.join(returned)}]" if returned else ""


SEGMENT_REPLY_LIMIT = 8192


def get_chunk_rejection_evidence(quality, piece_start):
    """Place the gate's piece-relative evidence in the original chunk."""
    return [{**item, "offset": None if item.get("offset") is None else piece_start + item["offset"]}
            for item in quality.get("rejection_evidence") or []]


def get_rejection_evidence_lines(quality, piece_start=0):
    """Log-only lines naming the rule, row and source span behind each Step 1
    rejection (#2758). Kept out of the retry feedback, like the returned note.
    The task log is posted publicly, so the span and phrase appear as
    fingerprints with the span's length, never as book text (#2744)."""
    def show(value):
        return "none" if value is None else value
    def fingerprint(text):
        return "none" if text is None else get_text_fingerprint(text)
    def counted(item):
        # A duplicate names the phrase it counted and both counts (#2807).
        if "phrase" not in item:
            return ""
        return (f" phrase={fingerprint(item.get('phrase'))}"
                f" source_occurrences={show(item.get('source_occurrences'))}"
                f" output_occurrences={show(item.get('output_occurrences'))}")
    def span(text):
        return "span=none" if text is None else f"span={fingerprint(text)} span_chars={len(text)}"
    return [f"  Rejected by rule={item.get('rule')} check={item.get('check')} "
            f"entry={show(item.get('entry_number'))} type={show(item.get('entry_type'))} "
            f"offset={show(item.get('offset'))} "
            f"{span(item.get('span'))}{counted(item)}"
            for item in get_chunk_rejection_evidence(quality, piece_start)]


def build_generation_quality_manifest(status, fingerprint, accepted_chunks,
                                      source_normalizations, **details):
    return {
        "status": status,
        "fingerprint": fingerprint,
        "source_normalizations": source_normalizations,
        "accepted_chunk_count": len(accepted_chunks),
        # Persist how many chunks were salvaged by the exhaustion-only
        # trigram-only near-miss path (see chunk_quality.is_trigram_only_near_miss)
        # so completed-book rescue counts survive in the manifest instead of only
        # in the per-run checkpoint (cleared on success) and the stdout log.
        "near_miss_accepted_count": sum(
            1 for item in accepted_chunks if item.get("near_miss_accepted")),
        "chunks": [{
            "chunk_number": item["chunk_number"],
            "source_sha256": item["source_sha256"],
            "entry_count": len(item["entries"]),
            "quality": item["quality"],
            "adaptively_split": item.get("adaptively_split", False),
            "near_miss_accepted": item.get("near_miss_accepted", False),
            "attempts": item.get("attempts", []),
            "model_binding": item.get("model_binding"),
        } for item in accepted_chunks],
        **details,
    }


def save_generation_quality_manifest(output_path, manifest):
    atomic_json_write(manifest, get_generation_quality_path(output_path), allow_nonatomic_fallback=False)


def validate_generation_output_path(input_path, output_path):
    """Refuse source/output aliases before any generated artifact is written."""
    collision = (os.path.normcase(os.path.realpath(input_path)) ==
                 os.path.normcase(os.path.realpath(output_path)))
    if not collision:
        try:
            collision = os.path.samefile(input_path, output_path)
        except FileNotFoundError:
            pass
    if collision:
        raise ValueError('Generation output must not replace its source input')


def publish_completed_generation(output_path, entries, manifest, input_path, input_sha256, *,
                                 data_dir=None, expected_token=None):
    """Publish verified output. Active scripts require the token captured before generation."""
    validate_generation_output_path(input_path, output_path)
    if manifest.get('status') != 'verified':
        raise ValueError('Cannot publish an unverified generation')
    # Re-verify the INPUT through the confined digest seam that bound
    # it, not a plain hash: an aliased/hardlinked source must refuse
    # before any output/manifest write, matching binding admission.
    # (Output artifact hashing below stays generic/plain.) The same guard
    # protects the three-pass publication boundary.
    from script_selection_binding import require_unchanged_source
    require_unchanged_source(input_path, input_sha256)
    if data_dir is None:
        data_dir = get_runtime_data_dir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if is_active_script_output(data_dir, output_path):
        from script_selection_binding import publish_active_cli_generation
        try:
            script_bytes = json.dumps(entries, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        except RecursionError as exc:
            raise ValueError('Generation output entries exceed maximum JSON nesting depth') from exc
        completed_manifest = get_completed_quality_manifest(
            manifest, input_sha256, hashlib.sha256(script_bytes).hexdigest())
        quality_rel = os.path.basename(get_generation_quality_path(output_path))
        checkpoint_path = os.path.join(data_dir, os.path.basename(get_generation_checkpoint_path(output_path)))
        checkpoint_removals = [
            os.path.basename(path)
            for path in get_generation_checkpoint_artifacts(checkpoint_path)
        ]
        try:
            manifest_bytes = json.dumps(
                completed_manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        except RecursionError as exc:
            raise ValueError('Generation quality manifest exceeds maximum JSON nesting depth') from exc
        published = publish_active_cli_generation(
            data_dir, script_bytes, input_path, input_sha256, expected_token=expected_token,
            before_replace=lambda: require_unchanged_source(input_path, input_sha256),
            extra_replacements={quality_rel: manifest_bytes},
            extra_removals=checkpoint_removals,
            extra_locks=[checkpoint_path])
        print_pronunciation_rule_losses(published['pronunciation_rule_losses'])
        return
    try:
        atomic_json_write(entries, output_path, allow_nonatomic_fallback=False)
    except RecursionError as exc:
        raise ValueError('Generation output entries exceed maximum JSON nesting depth') from exc
    try:
        save_generation_quality_manifest(output_path, get_completed_quality_manifest(
            manifest, input_sha256, get_file_sha256(output_path)))
    except RecursionError as exc:
        raise ValueError('Generation quality manifest exceeds maximum JSON nesting depth') from exc


def print_pronunciation_rule_losses(losses):
    """Log how many lines lost pronunciation rules on publication, by line UID
    only (#3327). A loss carries no source text; a UID that is not a plain
    identifier is counted without being printed."""
    losses = list(losses or ())
    if not losses:
        return
    uids = [item.get('uid') for item in losses if isinstance(item, dict)]
    named = [uid for uid in uids if isinstance(uid, str) and re.fullmatch(r'[0-9A-Za-z_-]{1,64}', uid)]
    unnamed = len(losses) - len(named)
    line = (f"Pronunciation rules lost on publication: {len(losses)} "
            f"line{'' if len(losses) == 1 else 's'}")
    if named:
        line += f" (line UIDs: {', '.join(named)})"
    if unnamed:
        line += f"; {unnamed} could not be identified"
    print(line + ". The Editor lists them.", flush=True)


def get_completed_quality_manifest(manifest, input_sha256, output_sha256):
    """-> a copy of a verified quality manifest, completed for one published output."""
    return {**manifest, 'status': 'complete',
            'completion_artifact': {'version': 1, 'input_sha256': input_sha256,
                                    'output_sha256': output_sha256}}


def passes_final_generation_gate(whole_quality, preflight, unresolved_repairs=None):
    return bool(whole_quality.get("passed")
                and not preflight.get("counts", {}).get("blocking")
                and not unresolved_repairs)


def build_final_generation_repair(entries, source_text):
    """Apply the same source-backed repair after chunks are reassembled.

    Chunk-local repair cannot see a duplicate block spanning a chunk boundary.
    Running it once more over the assembled book removes only blocks proven to
    occur once in the source and preserves unresolved findings for a loud final
    gate failure.
    """
    structural = build_deterministic_repair(entries, source_text)
    if structural["unresolved"]:
        return structural
    identities = stabilize_speaker_identities(structural["entries"])
    return {"entries": identities["entries"],
            "changes": structural["changes"] + identities["changes"],
            "notes": structural.get("notes", []),
            "unresolved": [], "review": identities["review"]}


def get_generation_fingerprint(source_text, chunks, model_name, base_url, params, chunk_size):
    settings = {
        "model_name": model_name, "base_url": base_url, "chunk_size": chunk_size,
        "system_prompt": params.system_prompt, "user_prompt_template": params.user_prompt_template,
        "max_tokens": params.max_tokens, "temperature": params.temperature,
        "top_p": params.top_p, "top_k": params.top_k, "min_p": params.min_p,
        "presence_penalty": params.presence_penalty, "banned_tokens": params.banned_tokens,
        "context_length": params.context_length, "hard_max_tokens": params.hard_max_tokens,
        "provider_extra_body": getattr(params, "provider_extra_body", None),
        "structured_output": getattr(params, "structured_output", "auto"),
        "response_schema": getattr(params, "response_schema", None),
    }
    # Output-format is added only when non-default. Every checkpoint written
    # before that key existed was a JSON run, so including it unconditionally
    # would discard resumable work that is still valid (Rule 9). Structured
    # output is included above because it changes the request contract.
    if getattr(params, "max_input_tokens", None) is not None:
        settings["max_input_tokens"] = params.max_input_tokens
    from llm_request_budget import get_task_output_fingerprint
    settings.update(get_task_output_fingerprint(params))
    if getattr(params, "literal_source_preserving", False):
        settings["literal_source_preserving"] = "literal_words_v1"
    output_format = getattr(params, "output_format", "json") or "json"
    if output_format != "json":
        settings["output_format"] = output_format
    try:
        encoded = json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("Generation settings exceed maximum JSON nesting depth") from exc
    return {
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "settings_sha256": hashlib.sha256(encoded).hexdigest(),
        "chunk_sha256": [hashlib.sha256(chunk.encode("utf-8")).hexdigest() for chunk in chunks],
    }


def load_generation_checkpoint(output_path, fingerprint):
    try:
        checkpoint = load_generation_shard_checkpoint(get_generation_checkpoint_path(output_path))
    except FileNotFoundError:
        return []
    if (not isinstance(checkpoint, dict)
            or get_run_fingerprint_identity(checkpoint.get("fingerprint"))
            != get_run_fingerprint_identity(fingerprint)):
        return []
    accepted = checkpoint.get("accepted_chunks")
    if not isinstance(accepted, list) or len(accepted) > len(fingerprint["chunk_sha256"]):
        return []
    for index, item in enumerate(accepted):
        if (not isinstance(item, dict) or not isinstance(item.get("entries"), list)
                or item.get("source_sha256") != fingerprint["chunk_sha256"][index]):
            return []
        if get_chunk_schema_findings(item["entries"]):
            # Resume consumes a gapless prefix. Keep validated earlier work,
            # then regenerate this chunk and everything after it, even if an
            # older writer stamped the malformed entries as quality.passed.
            return accepted[:index]
        quality = item.get("quality")
        if not isinstance(quality, dict):
            return accepted[:index]
        if quality.get("passed") is True:
            continue
        if item.get("near_miss_accepted") is not True:
            return accepted[:index]
        try:
            if not is_trigram_only_near_miss(quality):
                return accepted[:index]
        except (AttributeError, TypeError, ValueError):
            return accepted[:index]
    return accepted


def save_generation_checkpoint(output_path, fingerprint, accepted_chunks, writer=None):
    writer = writer or GenerationCheckpointShards(get_generation_checkpoint_path(output_path), fingerprint)
    if (os.path.abspath(writer.path) != os.path.abspath(get_generation_checkpoint_path(output_path))
            or writer.fingerprint != fingerprint):
        raise ValueError("Generation checkpoint writer belongs to a different run")
    writer.save_chunks(accepted_chunks)


def clear_generation_checkpoint(output_path):
    remove_generation_shard_checkpoint(get_generation_checkpoint_path(output_path))


def _rotate_log_if_large(log_path, max_bytes=10 * 1024 * 1024):
    """Rotate <log_path> to <log_path>.bak once it exceeds max_bytes (best-effort)."""
    if os.path.exists(log_path) and os.path.getsize(log_path) > max_bytes:
        backup_path = log_path + ".bak"
        try:
            if os.path.exists(backup_path):
                os.remove(backup_path)
            os.rename(log_path, backup_path)
        except OSError:
            pass  # If rotation fails, just append to existing log
