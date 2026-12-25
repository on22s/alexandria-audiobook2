if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

import argparse
from bisect import bisect_left
from functools import partial
import hashlib
import itertools
import uuid
from typing import Literal
from chunk_status_journal import is_active_script_output
from generation_checkpoint_shards import (GenerationCheckpointShards,
    get_generation_checkpoint_artifacts, load_generation_shard_checkpoint,
    remove_generation_shard_checkpoint)
import os
import sys
import json
import re
import time
import math
from dataclasses import dataclass, field, replace
from core import AUTO_PAUSE_MARKER, llm_timeout_seconds
from review_startup import get_safe_file_name
from generation_completion import get_file_sha256, get_generation_input
from config_settings import load_app_config, get_generation_config, get_llm_retry_delay_settings
from llm_provider import (make_llm_client, make_run_client, merge_provider_extra_body,
                          get_provider_extra_body, get_effective_authorization,
                          get_completion_sampling_options)
from llm_provider import classify_llm_error, get_retry_delay, get_run_model_binding, get_run_fingerprint_identity
from llm_provider import (FailoverClient, RunProfileChanged, RunRequestAdmissionError,
                          get_reasoning_effort_error, is_failover_eligible, read_script_refusal,
                          begin_script_attempt, is_transport_failure, record_script_response)
from chunk_quality import (validate_chunk_quality, is_trigram_only_near_miss, is_segment_near_miss,
                           get_near_miss_rank, get_chunk_schema_findings)
from validation_reporting import format_validation_findings, get_log_safe_value, get_text_fingerprint
from default_prompts import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT
from dialogue_spans import apply_dialogue_map
from narrator_prompt import (add_first_person_awareness, add_narrator_prior,
                             get_valid_narrator_name, is_narrator_attested)
from lmstudio_settings import (ensure_ideal_settings, get_active_llm_config,
                               get_effective_max_tokens, get_next_retry_max_tokens, TokenBudgetError)
from repair_source_encoding import preflight_source
from attribution_adapter import AdapterError
from script_repair import build_deterministic_repair
from apostrophe_repair import restore_stripped_apostrophes
from source_normalization import (normalize_extreme_phrase_repetitions,
                                  normalize_homoglyph_words,
                                  normalize_known_source_corruptions,
                                  strip_known_front_matter,
                                  strip_publisher_matter)
from speaker_identity import (build_speaker_consistency_report,
                              stabilize_speaker_identities)
from silent_word_characters import remove_silent_word_characters
from script_preflight import (MAX_REPLACEMENT_SHARE, audit_script,
                              audit_unicode_text,
                              replacement_load_is_acceptable,
                              replacement_repair_hint)
from utils import (atomic_json_write, extract_balanced, get_runtime_data_dir,
                   get_app_config_path, is_generic_speaker, safe_load_json, file_lock,
                   is_path_inside)
from voice_config_store import _json_nesting_exceeds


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


def get_valid_chunk_size(config_value, cli_value=None):
    """Return the effective single-pass chunk size after validating both inputs."""
    value = cli_value if cli_value is not None else config_value
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        source = "--chunk-size" if cli_value is not None else "generation.chunk_size"
        raise ValueError(f"{source} must be an integer >= 1 (got {value!r})")
    return value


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


class AdjacentArrayOverlapError(ValueError):
    """Adjacent LLM arrays repeat source words at their boundary."""


def _get_boundary_overlap(left_entries, right_entries, minimum_words=3):
    """Return the longest normalized suffix/prefix overlap between two arrays."""
    if (not left_entries or not right_entries
            or not isinstance(left_entries[-1], dict)
            or not isinstance(right_entries[0], dict)):
        return []
    left_text = remove_silent_word_characters(
        str(left_entries[-1].get("text") or ""))
    right_text = remove_silent_word_characters(
        str(right_entries[0].get("text") or ""))
    left_words = re.findall(r"\w+", left_text.casefold(), re.UNICODE)
    right_words = re.findall(r"\w+", right_text.casefold(), re.UNICODE)
    maximum = min(len(left_words), len(right_words))
    for size in range(maximum, minimum_words - 1, -1):
        if left_words[-size:] == right_words[:size]:
            return left_words[-size:]
    return []


# A real reply nests two or three levels. json.loads accepts tens of thousands on
# Python 3.14 (about 1,000 on 3.10), but the repair, quality and save steps copy
# entries with Python recursion and fail before depth 500. One limit, one answer (#4116).
MAX_REPLY_JSON_DEPTH = 100


def _json_text_nesting_exceeds(text, limit):
    """Iteratively check whether JSON container nesting in text exceeds limit."""
    if isinstance(text, (bytes, bytearray)):
        if len(text) >= 2 and (
            text[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in text[:4]
        ):
            try:
                text = text.decode(json.detect_encoding(text), "surrogatepass")
            except (UnicodeDecodeError, LookupError):
                return False
            backslash, quote, opens, closes = "\\", '"', "[{", "]}"
        else:
            backslash, quote, opens, closes = 92, 34, (91, 123), (93, 125)
    else:
        backslash, quote, opens, closes = "\\", '"', "[{", "]}"
    depth = 0
    in_string = False
    escape = False
    for item in text:
        if escape:
            escape = False
        elif item == backslash and in_string:
            escape = True
        elif item == quote:
            in_string = not in_string
        elif not in_string:
            if item in opens:
                depth += 1
                if depth > limit:
                    return True
            elif item in closes and depth > 0:
                depth -= 1
    return False


def load_reply_json(text):
    """json.loads for a model reply; RecursionError when it nests too deep to use."""
    if isinstance(text, (str, bytes, bytearray)) and _json_text_nesting_exceeds(
        text, MAX_REPLY_JSON_DEPTH
    ):
        raise RecursionError(f"Model reply nests deeper than {MAX_REPLY_JSON_DEPTH} levels")
    value = json.loads(text)
    if _json_nesting_exceeds(value, MAX_REPLY_JSON_DEPTH):
        raise RecursionError(f"Model reply nests deeper than {MAX_REPLY_JSON_DEPTH} levels")
    return value


def clean_json_string(text):
    """Clean and combine adjacent complete JSON arrays from an LLM response,
    skipping bracketed preamble notes that cannot hold the answer."""
    def fix_control_chars(match):
        s = match.group(0)
        # Replace unescaped control characters
        s = s.replace('\n', '\\n')
        s = s.replace('\r', '\\r')
        s = s.replace('\t', '\\t')
        return s

    def escape_control_characters(value):
        # Escape literal newlines/tabs inside JSON strings (common LLM issue).
        return re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', fix_control_chars, value)

    recursion_abort = object()

    def parse_array_span(value):
        # Judge the span the same way the final payload is parsed: control
        # characters inside strings are escaped below, so a reply that only
        # needs that repair must not be mistaken for a bracketed note.
        value = escape_control_characters(value)
        try:
            parsed = load_reply_json(value)
        except RecursionError:
            return recursion_abort
        except json.JSONDecodeError:
            parsed = repair_json_array(value)
        return parsed if isinstance(parsed, list) else None

    # Remove thinking tags (various formats used by different models)
    # GLM, DeepSeek, Qwen, etc. use different thinking tag formats
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    text = re.sub(r'<thinking>[\s\S]*?</thinking>', '', text)
    text = re.sub(r'<reflection>[\s\S]*?</reflection>', '', text)
    text = re.sub(r'<reasoning>[\s\S]*?</reasoning>', '', text)
    # Handle unclosed thinking tags (model started thinking but didn't close)
    text = re.sub(r'<think>[\s\S]*$', '', text)
    text = re.sub(r'<thinking>[\s\S]*$', '', text)

    # Remove markdown code blocks
    if "```" in text:
        # Find content between ```json and ``` or just ``` and ```
        match = re.search(r'```(?:json)?([\s\S]*?)```', text)
        if match:
            text = match.group(1).strip()

    # Find the JSON array - match from first [ to its closing ]
    start = text.find('[')
    if start == -1:
        return None

    span = extract_balanced(text, '[', ']')
    if span is None:
        # No closing bracket. Hand the whole remainder to the parser, which
        # keeps it only if every object in it is complete (#1111); cutting
        # back to the last "}," here silently dropped the final entry.
        return text[start:]

    # A preamble may carry a bracketed note - "[Note]", "Labels [0]:",
    # "Entry [0] is ANNA." - that is not the answer. A span that does not
    # parse as an array holding at least one object cannot be the payload, so
    # skip it and the prose around it (#2336). Only arrays that hold objects
    # can make the reply ambiguous.
    def holds_answer_objects(value):
        return (value is not None and value is not recursion_abort
                and any(isinstance(item, dict) for item in value))

    while not holds_answer_objects(span_value := parse_array_span(span)):
        if span_value is recursion_abort and "{" in span:
            # It holds an entry, so it is no note: skipping it drops book text.
            return None
        next_start = text.find('[', start + len(span))
        if next_start == -1:
            return None
        next_span = extract_balanced(text, '[', ']', next_start)
        if next_span is None:
            # Same rule as the leading span: let the parser judge a remainder
            # that never closes instead of discarding a complete answer in it.
            return text[next_start:]
        start, span = next_start, next_span

    spans = [span]
    cursor = start + len(span)
    while True:
        next_start = text.find('[', cursor)
        if next_start == -1:
            break
        next_span = extract_balanced(text, '[', ']', next_start)
        if next_span is None:
            if text[cursor:next_start].strip():
                break
            return None
        next_value = parse_array_span(next_span)
        if next_value is recursion_abort:
            return None
        if next_value is None:
            if re.match(r'^\[\s*\{', next_span):
                return None
            break
        if text[cursor:next_start].strip():
            # A later valid array behind prose is ambiguous: do not silently
            # discard either the intervening material or the array.
            return None
        spans.append(next_span)
        cursor = next_start + len(next_span)

    if len(spans) > 1:
        parsed_spans = [parse_array_span(item) for item in spans]
        if any(item is None or item is recursion_abort for item in parsed_spans):
            parsed_spans = []
        for left_entries, right_entries in itertools.pairwise(parsed_spans):
            overlap = _get_boundary_overlap(left_entries, right_entries)
            if overlap:
                raise AdjacentArrayOverlapError(" ".join(overlap))

    json_text = spans[0] if len(spans) == 1 else "[" + ",".join(
        item.strip()[1:-1] for item in spans) + "]"

    # Clean control characters inside strings (common LLM issue)
    json_text = escape_control_characters(json_text)

    return json_text


def _extract_valid_json_objects(json_text):
    """Extract complete JSON objects without assuming a pass-specific schema.

    All or nothing: if any object is unbalanced or unparseable, return [].
    Skipping it (#1111) dropped source text from that object - and, after a
    misplaced quote, from its neighbours - while the survivors still passed
    the approximate 90% quality gate. Refusing sends the chunk to the
    bounded retry path instead."""
    entries = []
    cursor = 0
    while True:
        start = json_text.find("{", cursor)
        if start < 0:
            break
        span = extract_balanced(json_text, "{", "}", start)
        if span is None:
            return []
        try:
            value = load_reply_json(span)
        except (json.JSONDecodeError, RecursionError):
            return []
        if isinstance(value, dict):
            entries.append(value)
        cursor = start + len(span)
    return entries


def repair_json_array(json_text):
    """Attempt to repair common JSON array issues from LLM output."""
    return get_json_array_parse_result(json_text)[0]


def get_json_array_parse_result(json_text):
    """Return the existing parse result and detached repair/filter provenance."""
    def get_result(entries, method, filtered=0):
        return entries, {"method": method, "filtered_entries": filtered}

    if not json_text:
        return get_result(None, "unparsed")

    def _filter_entries(lst, method):
        """Keep only dict entries; LLMs sometimes emit bare strings in the array."""
        filtered = [e for e in lst if isinstance(e, dict)]
        if len(filtered) < len(lst):
            print(f"  Warning: Dropped {len(lst) - len(filtered)} non-object entries from LLM JSON array")
        return get_result(filtered if filtered else None, method, len(lst) - len(filtered))

    # Try parsing as-is first
    try:
        result = load_reply_json(json_text)
        if isinstance(result, list):
            return _filter_entries(result, "strict_json")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 1: Add missing commas between objects (}\s*{" -> },\n{")
    fixed = re.sub(r'\}\s*\{', '},\n{', json_text)
    try:
        result = load_reply_json(fixed)
        if isinstance(result, list):
            return _filter_entries(result, "missing_commas")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 2: Remove trailing commas before ]
    fixed = re.sub(r',\s*\]', ']', fixed)
    try:
        result = load_reply_json(fixed)
        if isinstance(result, list):
            return _filter_entries(result, "trailing_commas")
    except RecursionError:
        return get_result(None, "unparsed")
    except json.JSONDecodeError:
        pass

    # Fix 3: Try to extract individual entries and rebuild. This is deliberately
    # schema-neutral: single-pass returns speaker/text/instruct, pass 2 returns
    # n/head/speaker, and pass 3 returns n/head/instruct.
    entries = _extract_valid_json_objects(json_text)

    if entries:
        return get_result(entries, "object_extraction")

    # No truncate-to-last-"}," fallback: whatever follows it is malformed,
    # so keeping the prefix always loses source text (#1111).
    return get_result(None, "unparsed")

def salvage_json_entries(json_text):
    """Last resort: extract individual valid objects for any generation pass."""
    entries = _extract_valid_json_objects(json_text)
    return entries if entries else None


def fix_mojibake(text):
    """Fix common mojibake characters resulting from CP1252-as-UTF8."""
    replacements = [
        ('â€™', '\u2019'),  # Right single quote
        ('â€˜', '\u2018'),  # Left single quote
        ('â€œ', '\u201c'),  # Left double quote
        ('â€\x9d', '\u201d'),  # Right double quote
        ('â€?', '\u201d'),  # Sometimes ? if undefined
        ('â€“', '\u2013'),  # En dash (UTF-8 E2 80 93 read as CP1252)
        ('â€”', '\u2014'),  # Em dash (UTF-8 E2 80 94 read as CP1252)
        ('â€¦', '\u2026'),  # Ellipsis
    ]

    for bad, good in replacements:
        text = text.replace(bad, good)

    return text


def get_preprocessed_source(text, strip_front_matter=True):
    """Return source text and cleanup reports exactly as generation uses them."""
    text = fix_mojibake(text)
    # RESTORE APOSTROPHES A SOURCE LOST TO SPACES. 9 of PDNC's 28 novels ship
    # plain text with none, reading "don t" and "Miller s". The model corrects
    # them, and validate_chunk_quality scores the correction as MISSING source
    # content - so the retry loop is unwinnable and the chunk can never pass.
    # DaisyMiller cost 129 rejections, three adaptive splits and a permanent
    # chunk failure on 2026-09-03 before the run gave up. This runs before every
    # other normalisation and is a no-op on healthy text (see looks_damaged).
    text, apostrophe_repairs = restore_stripped_apostrophes(text)
    text, source_normalizations = normalize_known_source_corruptions(text)
    source_normalizations.extend(apostrophe_repairs)
    text, homoglyph_normalizations = normalize_homoglyph_words(text)
    source_normalizations.extend(homoglyph_normalizations)
    text, repetition_normalizations = normalize_extreme_phrase_repetitions(text)
    source_normalizations.extend(repetition_normalizations)
    front_matter_removed = None
    if strip_front_matter:
        text, front_matter_removed = strip_known_front_matter(text)
    text, publisher_matter = strip_publisher_matter(text)
    return text, {
        "source_normalizations": source_normalizations,
        "front_matter_removed": front_matter_removed,
        "publisher_matter": publisher_matter,
    }

def _safe_cut_points(piece, convention=None, weak_dash=None):
    """Offsets in `piece` where a chunk may end without cutting a quotation:
    every newline, and every sentence end (.!?) followed by whitespace, that
    lies outside a spoken span. Spans come from dialogue_spans - the same
    quote/dash/label detector pass 1's gate uses - so "cut inside a quote"
    means the same thing here as it does there. `convention` is the book's,
    detected once on the whole text: detect_convention wants five spans and
    a single paragraph rarely has them, so with none given a piece that holds
    quote marks is read as paired quotes. `weak_dash` is likewise the book's
    whole-book `--` decision, for the same reason."""
    from dialogue_spans import spoken_spans, detect_convention
    convention = convention or detect_convention(piece) or (
        "paired_quotes" if re.search(r'["\u201c\u201d]', piece) else None)
    # Raw pair bounds: a cut must not land in the whitespace just inside a
    # delimiter either, even though that whitespace is not speakable (#2470).
    spans = (spoken_spans(piece, convention, weak_dash, strip_edges=False)
             if convention else [])

    points = set(m.start() for m in re.finditer(r"\n", piece))
    points.update(m.end() for m in re.finditer(r"[.!?][\"'\u201d\u2019)]*(?=\s)", piece))
    cuts = []
    span_index = 0
    for offset in sorted(points):
        while span_index < len(spans) and spans[span_index][1] <= offset:
            span_index += 1
        if 0 < offset < len(piece) and not (
                span_index < len(spans) and spans[span_index][0] < offset < spans[span_index][1]):
            cuts.append(offset)
    return cuts


_RELOCATION_RANKS = ("cmdr",)
_RANK_AND_NAME = re.compile(
    rf"\b(?:{'|'.join(_RELOCATION_RANKS)})\.(?=\s+([^\W\d_][\w'’‐‑-]*))", re.I)
_RELOCATION_TAIL = r"[a-z]{3,}[.!?]"
_RELOCATION_END = re.compile(_RELOCATION_TAIL + "$")
# Preserve the planner's existing sentence-tail filter except for an explicit
# stop after a configured rank. The whole-source quote and sentence gates still apply.
_RANK_RELOCATION_END = re.compile(
    rf"(?:{_RELOCATION_TAIL}|\b(?i:{'|'.join(_RELOCATION_RANKS)})\.[!?]+)$")


def _get_relocation_sentence_ends(text, additional_abbreviations, *, rank_boundary_policy=None):
    """Sentence ends outside paired speech, including pairs continued into another paragraph."""
    from dialogue_spans import spoken_spans
    from pass_quality import get_single_quoted_speech_spans
    from qwen_align import split_sentences, is_scene_quote_policy

    spans = spoken_spans(text, "paired_quotes", strip_edges=False)
    single = get_single_quoted_speech_spans(text, mixed_siblings=is_scene_quote_policy(rank_boundary_policy))
    spans.extend((start, end) for start, _, _, end in single)
    spans.sort()
    index = 0
    ends = set()
    for _, end in split_sentences(text, additional_abbreviations=additional_abbreviations,
                                  rank_boundary_policy=rank_boundary_policy):
        while index < len(spans) and spans[index][1] <= end:
            index += 1
        if index == len(spans) or end <= spans[index][0]:
            ends.add(end)
    return ends


def split_into_chunk_records(text, max_size=3000, *, relocate_source_cuts=False, fits_relocated_chunk=None,
                             legacy_spelling=False, fits_relocated_pair=None,
                             fits_relocated_group=None, allow_split=True, verify_relocated_seams=True,
                             protect_abbreviated_ranks=True, rank_boundary_policy="event_phrase"):
    """Split text with explicit oversized-paragraph continuation metadata.

    A paragraph longer than `max_size` is cut only at a newline or a sentence
    end that is OUTSIDE a quotation (issue #611: a book with one paragraph per
    line has no blank lines, so a chapter was one paragraph and the old
    sentence split put "My dream is not to be a scholar!" and the rest of the
    same quotation in different chunks). When a stretch between safe cuts is
    itself longer than `max_size` the old space split applies and the record
    says so (`cut_inside_quote`)."""
    from dialogue_spans import (detect_convention,
                                _weak_dash_dialogue_established)
    from qwen_align import RANK_NAME_POLICIES, is_rank_name_join, is_scene_quote_policy
    max_size = get_valid_chunk_size(max_size)
    convention = detect_convention(text)
    # Asked once on the whole book: a paragraph cannot tell `--` dialogue from
    # a `--` ToC row, and an em-dash book also detects `dash_lines`
    # (#2447 gate 3 blocker 1). This is the one name for that question
    # (#2447 gate 4 nit 2).
    weak_dash = (convention == "dash_lines"
                 and _weak_dash_dialogue_established(text))
    paragraphs = re.split(r'\n\s*\n', text.strip())
    records = []
    current_chunk = ""

    def emit(text, continues_from=False, continues_to=False, cut_inside_quote=False):
        if text.strip():
            record = {"text": text.strip(),
                      "continues_paragraph_from_previous": continues_from,
                      "continues_paragraph_to_next": continues_to}
            if cut_inside_quote:
                record["cut_inside_quote"] = True
            records.append(record)

    def get_rank_start(spans, offset):
        previous = bisect_left(spans, (offset,)) - 1
        if previous >= 0 and offset < spans[previous][1]:
            return spans[previous][0]
        return None

    def split_long_piece(piece, protected, offset):
        pieces = []
        remaining = piece.lstrip()
        offset += len(piece) - len(remaining)
        remaining = remaining.rstrip()
        while len(remaining) > max_size:
            cut = remaining.rfind(" ", 0, max_size + 1)
            if cut <= 0:
                cut = max_size
            rank_start = get_rank_start(protected, offset + cut)
            if rank_start is not None:
                # Retreat to a word boundary before the title. If it starts
                # this piece, the configured size cannot hold the name.
                cut = rank_start - offset
                while cut and not remaining[cut - 1].isspace():
                    cut -= 1
                if not cut:
                    raise ValueError("The chunk size is too small to keep an abbreviated rank and name together.")
            pieces.append(remaining[:cut].strip())
            tail = remaining[cut:].lstrip()
            offset += len(remaining) - len(tail)
            remaining = tail
        if remaining:
            pieces.append(remaining)
        return pieces

    relocation_ends = None

    def split_paragraph(para, last_paragraph, paragraph_start):
        """-> [(piece, cut_inside_quote)] for an oversized paragraph."""
        nonlocal relocation_ends
        cuts = _safe_cut_points(para, convention, weak_dash)
        # Preserve a rejected rank/name seam through sentence packing and
        # through the bounded whitespace fallback for an overlong sentence.
        protected = []
        if relocate_source_cuts and verify_relocated_seams and rank_boundary_policy in RANK_NAME_POLICIES:
            for match in _RANK_AND_NAME.finditer(para):
                if is_rank_name_join(para, match.end() - 1, _RELOCATION_RANKS, rank_boundary_policy):
                    start = match.start()
                    if protected and protected[-1][1] > start:
                        start = protected.pop()[0]
                    protected.append((start, match.end(1)))
            if protected:
                cuts = [offset for offset in cuts if get_rank_start(protected, offset) is None]
        out: list[tuple[str, bool, int]] = []
        start = 0
        for end in [*cuts, len(para)]:
            unit_start, start = start, end
            unit = para[unit_start:end]
            if not unit.strip():
                continue
            if len(unit.strip()) > max_size:
                for piece in split_long_piece(unit, protected, unit_start):
                    out.append((piece, True, unit_start))
                continue
            if out and len(out[-1][0]) + len(unit) <= max_size:
                previous, flagged, offset = out[-1]
                out[-1] = (previous + unit, flagged, offset)
            else:
                out.append((unit, False, unit_start))
        if relocate_source_cuts:
            from pass_quality import (DOTTED_TITLE_PREFIXES, SEAM_PUNCTUATION,
                                      get_risky_destination_cut, is_attested_destination_cut)
            from qwen_align import split_sentences
            # Replay each sealed plan's own seam punctuation; older plans used periods only.
            punctuation = "." if legacy_spelling else {
                "clause_v1": ".,;", "clause": ".,;:!?", "rank_name": ".,;:!?—…",
                "progressive": SEAM_PUNCTUATION, "grounded": SEAM_PUNCTUATION,
                "conferred": SEAM_PUNCTUATION, "recipient": SEAM_PUNCTUATION,
                "goal": SEAM_PUNCTUATION, "attachment": SEAM_PUNCTUATION,
                "fronted_person": SEAM_PUNCTUATION, "directional": SEAM_PUNCTUATION,
                "headed_dative": SEAM_PUNCTUATION,
                "compound_dative": SEAM_PUNCTUATION, "possessive_dative": SEAM_PUNCTUATION,
                "sculptural_relief": SEAM_PUNCTUATION, "relief_complement": SEAM_PUNCTUATION,
                "attached_artwork": SEAM_PUNCTUATION, "spatial_recipient": SEAM_PUNCTUATION,
                "role_clause": SEAM_PUNCTUATION, "placement": SEAM_PUNCTUATION,
                "complete_placement": SEAM_PUNCTUATION, "timed_placement": SEAM_PUNCTUATION,
                "temporal_head": SEAM_PUNCTUATION, "event_phrase": SEAM_PUNCTUATION}.get(rank_boundary_policy, ".")
            risky_cut = partial(get_risky_destination_cut, punctuation=punctuation)
            attested_cut = partial(is_attested_destination_cut, punctuation=punctuation,
                                   mixed_siblings=is_scene_quote_policy(rank_boundary_policy))
            # The two unflagged pieces still carry their original whitespace.
            # Keep every chunk outside the relocated pair intact.
            def prior_text(index):
                if index < len(records):
                    return records[index]["text"]
                return out[index - len(records)][0].strip()

            def fits_replacement(pieces, index, last_pair):
                stripped = tuple(piece.strip() for piece in pieces)
                if verify_relocated_seams:
                    if previous and attested_cut(previous, stripped[0]) != preceding_attested:
                        return False
                    if following and attested_cut(stripped[-1], following) != following_attested:
                        return False
                    if risky_cut(stripped[0], stripped[1]):
                        return False
                if fits_relocated_chunk is not None and not all(
                        fits_relocated_chunk(piece) for piece in stripped):
                    return False
                if fits_relocated_group is not None:
                    return fits_relocated_group(stripped, index, prior_text, last_pair)
                if fits_relocated_pair is not None and len(stripped) == 2:
                    return fits_relocated_pair(stripped[0], stripped[1], index, prior_text, last_pair)
                return True

            end_pattern = (_RANK_RELOCATION_END if verify_relocated_seams and protect_abbreviated_ranks
                           and rank_boundary_policy is not None else _RELOCATION_END)
            safe_offsets = None
            i = 0
            while i < len(out) - 1:
                left, flagged, start = out[i]
                right, next_flagged, right_start = out[i + 1]
                cut = (None if flagged or next_flagged
                       or para[start:right_start + len(right)] != left + right
                       else risky_cut(left, right.lstrip(), legacy_spelling=legacy_spelling))
                if (cut and rank_boundary_policy in RANK_NAME_POLICIES
                        and not get_risky_destination_cut(left, right.lstrip(), punctuation=".,;:!?")
                        and not attested_cut(left, right.lstrip(),
                                             evidence=lambda end=right_start: para[:end])):
                    cut = None
                if not cut:
                    i += 1
                    continue
                if safe_offsets is None:
                    if verify_relocated_seams:
                        if relocation_ends is None:
                            relocation_ends = _get_relocation_sentence_ends(
                                text, _RELOCATION_RANKS if protect_abbreviated_ranks else (),
                                rank_boundary_policy=rank_boundary_policy)
                        ordered_offsets = [offset for offset in cuts if paragraph_start + offset in relocation_ends]
                    else:
                        ordered_offsets = cuts
                    safe_offsets = set(ordered_offsets)
                if verify_relocated_seams:
                    # Replacing a neighbor can remove the badge or name that
                    # made an unchanged seam refuse. Preserve both verdicts.
                    previous = out[i - 1][0].strip() if i else None
                    following = out[i + 2][0].strip() if i + 2 < len(out) else None
                    preceding_attested = previous and attested_cut(previous, left.strip())
                    following_attested = following and attested_cut(right.strip(), following)
                opener = re.match(r"\s*\S+", right)
                opener_end = opener.end() if opener else len(right)
                last_pair = last_paragraph and i + 2 == len(out)
                step = 1
                for _, end in reversed(split_sentences(left)[:-1]):
                    rest = left[end:]
                    if not allow_split and len((rest + right).strip()) > max_size:
                        break
                    if allow_split and len((rest + right[:opener_end]).strip()) > max_size:
                        break
                    # Avoid quote closers (a reporting clause can follow), title
                    # abbreviations, and cuts inside dialogue from the book convention.
                    if not (start + end in safe_offsets and end_pattern.search(left, 0, end)
                            and rest.lstrip()[:1].isupper()):
                        continue
                    if len((rest + right).strip()) <= max_size:
                        if fits_replacement((left[:end], rest + right), len(records) + i, last_pair):
                            out[i] = (left[:end], False, start)
                            out[i + 1] = (rest + right, False, start + end)
                            break
                        continue
                    if not allow_split:
                        break
                    # When moving the sentence into `right` exceeds max_size, split
                    # `rest + right` at the latest safe sentence cut strictly past
                    # the opening word so every resulting chunk stays <= max_size.
                    first = bisect_left(ordered_offsets, right_start + opener_end)
                    stop = bisect_left(ordered_offsets, right_start + len(right), lo=first)
                    moved = False
                    for pos in range(stop - 1, first - 1, -1):
                        right_end = ordered_offsets[pos] - right_start
                        middle, tail = rest + right[:right_end], right[right_end:]
                        middle_text, tail_text = middle.strip(), tail.strip()
                        if (not middle_text or not tail_text
                                or len(middle_text) > max_size or len(tail_text) > max_size):
                            continue
                        if right_end == opener_end:
                            if cut[1].lower() in DOTTED_TITLE_PREFIXES | {"rev"}:
                                continue
                        elif not end_pattern.search(right, 0, right_end):
                            continue
                        if not (tail_text[:1].isupper() or tail_text.startswith(('“', '"', '‘', "'", '«'))):
                            continue
                        if risky_cut(middle, tail_text, legacy_spelling=legacy_spelling):
                            continue
                        if not fits_replacement((left[:end], middle, tail), len(records) + i, last_pair):
                            continue
                        out[i:i + 2] = [
                            (left[:end], False, start),
                            (middle, False, start + end),
                            (tail, False, right_start + right_end),
                        ]
                        step = 2
                        moved = True
                        break
                    if moved:
                        break
                i += step
        return [(piece.strip(), flagged) for piece, flagged, _ in out if piece.strip()]

    paragraph_end = 0
    for paragraph_index, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue

        paragraph_start = text.index(para, paragraph_end)
        paragraph_end = paragraph_start + len(para)
        if len(current_chunk) + len(para) + 2 > max_size:
            if current_chunk:
                emit(current_chunk)
                current_chunk = ""

            if len(para) > max_size:
                paragraph_pieces = split_paragraph(para, paragraph_index + 1 == len(paragraphs), paragraph_start)
                for index, (piece, flagged) in enumerate(paragraph_pieces):
                    emit(piece, continues_from=index > 0,
                         continues_to=index + 1 < len(paragraph_pieces),
                         cut_inside_quote=flagged)
            else:
                current_chunk = para
        else:
            current_chunk += "\n\n" + para if current_chunk else para

    if current_chunk:
        emit(current_chunk)

    return records


def split_into_chunks(text, max_size=3000):
    """Split text into strings at paragraph/sentence boundaries."""
    return [record["text"] for record in split_into_chunk_records(text, max_size)]

@dataclass
class LLMGenParams:
    """LLM prompt + sampling settings shared by script generation and review.

    Groups the knobs previously threaded as ~9 separate arguments through
    process_chunk()/review_batch() and their callers. `system_prompt` and
    `user_prompt_template` are optional overrides; each caller falls back to its
    own module default when they are None.

    NOTE: the sampling defaults below are a script-generation baseline only. The
    review pass uses different tuned values (higher max_tokens, lower temperature,
    top_k=20) and always constructs this explicitly, so don't rely on these
    defaults for review — pass review's values in.
    """
    system_prompt: str | None = None
    user_prompt_template: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.8
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float = 0.0
    banned_tokens: list | None = None
    context_length: int | None = None
    hard_max_tokens: int = 16384
    segment_temperature: float | None = None
    attribute_temperature: float | None = None
    instruct_temperature: float | None = None
    segment_output_ratio: float = 3.0
    # pass-1 mode (three_pass_generate.SEGMENTATION_MODES); the single-pass
    # path never pre-segments, so "llm" here
    segmentation: str = "llm"
    # #744 pass-1 output format (three_pass_generate.PASS1_FORMATS)
    pass1_format: str = "ordinary"
    reasoning_allowance: int = 0
    # Completed model calls observed in this three-pass run. Until one has been
    # seen, a reasoning model's allowance is unknown, so Pass 2/3 requests stay
    # at the full max_tokens (three_pass_generate.resolve_index_output_ceiling).
    observed_calls: int = 0
    reasoning_effort: str | None = None
    # LM Studio honours seed: same seed twice is identical, a different seed
    # differs, no seed varies. That is what lets sampled voting stay
    # reproducible instead of trading determinism for accuracy.
    seed: int | None = None
    # Kept at the end so legacy positional constructors retain their meaning.
    attribute_system_prompt: str | None = None
    # Wire format the model is asked to emit: "json" (shipped) or "lines".
    # See response_codecs; the compact form drops ~25% of output tokens on real
    # scripts, all of it wrapper around prose the quality gate measures anyway.
    output_format: str = "json"
    provider_extra_body: dict | None = None
    # "auto" sends response_schema (when a pass sets one) as a request-level
    # JSON schema and falls back for the run if the server rejects it; "off"
    # never sends it. response_schema is set per pass, not from config.
    structured_output: str = "auto"
    response_schema: dict | None = None
    api_retry_limit: int | None = None
    retry_initial_delay_seconds: float = 0
    retry_multiplier: float = 2
    retry_max_delay_seconds: float = 30
    retry_jitter: float = 0
    segment_system_prompt: str | None = None
    segment_user_prompt_template: str | None = None
    instruct_system_prompt: str | None = None
    instruct_user_prompt_template: str | None = None
    # What to do when the API retry budget runs out on a RETRYABLE error (rate
    # limit, 5xx, timeout): "fail" gives the chunk up as today; "pause" freezes
    # the run in place so an operator can fix the provider and press Resume,
    # which retries the same request with a fresh budget. A non-retryable
    # error (content policy) never pauses - retrying it cannot succeed.
    on_api_exhaustion: str = "fail"
    # Per-run capability cache shared by dataclasses.replace() retries. Kept at
    # the end so legacy positional constructors retain their meaning.
    schema_rejected_by: set = field(default_factory=set, repr=False,
                                    compare=False)
    # Independent pass-1 quote-classification constraints. These affect only
    # the quote-region gate; source coverage, ordering, duplication, Unicode,
    # schema, and output-size checks remain active when either is disabled.
    # Kept after every older field so legacy positional constructors retain
    # their meaning.
    quoted_must_be_spoken: bool = True
    unquoted_must_be_narrator: bool = True
    request_admission: object = field(default=None, repr=False, compare=False)
    # Appended to preserve positional constructors from older releases.
    max_input_tokens: int | None = None
    # Preserve task policy independently of a serving profile override.
    task_max_tokens: int | None = None
    task_hard_max_tokens: int | None = None
    # A request-specific safety ceiling survives serving-profile switches.
    request_output_ceiling: int | None = None
    # Explicit literal annotation policy; default speech transformations unchanged.
    literal_source_preserving: bool = False
    # Initial window allowance; truncation retries retain the task hard ceiling.
    request_initial_max_tokens: int | None = None
    # Experimental review transport; full-text boundary editing remains default.
    review_labels_only: bool = False
    # Pure resolver(params, profile_bound=False), refreshed after profile changes.
    request_params_resolver: object = field(default=None, repr=False, compare=False)
    reasoning_reservation: dict | None = field(default=None, repr=False, compare=False)
    # Pass 2's user template from a default-shaped attribution preset. Its own
    # field because user_prompt_template is the Pass 1/3 fallback, and a
    # {roster}/{batch} template there crashed Pass 1 with KeyError 'roster'.
    # compare=False: review receipts compare params, and review never sets it.
    attribute_user_prompt_template: str | None = field(default=None, compare=False)
    # Shared live run-capability state, like schema_rejected_by; replace()
    # callers intentionally see the same endpoint-specific negotiation result.
    ordered_schema_rejected_by: set = field(default_factory=set, repr=False,
                                            compare=False)
    # Pass 3 delivery-direction mode (#1258, pass_quality.DELIVERY_DIRECTIONS).
    # "off" sends the shipped instruct prompt and output unchanged.
    delivery_direction: str = "off"
    # Appended so all legacy positional constructors retain their meaning.
    cast_aliases: bool = False
    cast_alias_groups: list | None = None
    # Experimental compact request instructions, separate from ordinary Pass 1.
    compact_system_prompt: str | None = None
    compact_user_prompt_template: str | None = None
    # Derived from the issuing plan on replay. compare=False: review receipts
    # compare params, and review never sets it (#2625).
    auto_quote_roles: bool | Literal["mixed_v1", "grounded_v1", "attached_v1", "governing_v1", "clause_v1", "reading_v1", "bound_v1", "reader_event_v1", "adjacent_v1"] = field(default=True, compare=False)
    # The book's whole-bracket paragraph choice (bracket_roles.get_bracket_roles),
    # None at the default. compare=False: review receipts compare params, and
    # review never sets it (#2808).
    bracket_roles: dict | None = field(default=None, compare=False)
    model_system: bool = field(default=False, compare=False)
    # How Step 1 reads the quotation marks of the book (quotation_style.get_book_style). "" is a book without a clear style
    # or a run saved without one. With None the reader looks for the style itself.
    quotation_style: str | None = field(default=None, compare=False)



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


# The finish identifiers the OpenAI chat API documents. A provider controls
# this string, so anything else can carry reply text (#3346).
DISPLAY_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter", "function_call"})


def get_display_finish_reason(finish_reason):
    """The finish reason as the task log may show it: a documented
    identifier, None, or a fixed placeholder. The checkpoint and the local
    response log keep the original value."""
    if finish_reason is None or (isinstance(finish_reason, str) and finish_reason in DISPLAY_FINISH_REASONS):
        return finish_reason
    return "unrecognized"


def classify_length_finish(content, reasoning_tokens, already_escalated):
    """Decide what a finish_reason=length response means.

    Returns "reasoning_overflow" when a reasoning model spent its whole budget
    thinking and emitted no visible content, and has already been given one
    larger budget. Returns "escalate_once" for the first such response, and
    "truncated_output" for ordinary visible truncation, which keeps its existing
    retry and subdivision handling. Rule 10: one policy, applied the same way on
    every attempt.
    """
    if reasoning_tokens and not (content or "").strip():
        return "reasoning_overflow" if already_escalated else "escalate_once"
    return "truncated_output"


def redact_recovery_value(value, key=None):
    """Copy recovery data while removing values that are likely credentials."""
    def _is_sensitive(item_key):
        return bool(item_key and any(
            token in item_key.lower()
            for token in ("api_key", "apikey", "token", "secret", "password", "authorization")
        ))

    if _is_sensitive(key):
        return "[REDACTED]"
    if not isinstance(value, (dict, list)):
        return value

    def _new_container(item):
        return {} if isinstance(item, dict) else []

    def _frame(item, target):
        children = (list(item.items()) if isinstance(item, dict)
                    else [(None, entry) for entry in item])
        return [item, target, children, 0]

    # Explicit stack avoids RecursionError on deep extra_body dicts/lists on
    # both Python 3.10 and Python 3.14; active-ancestor ids handle cycles while
    # still copying shared non-cyclic references normally.
    root = _new_container(value)
    active = {id(value)}
    stack = [_frame(value, root)]
    while stack:
        source, target, children, index = stack[-1]
        if index >= len(children):
            active.remove(id(source))
            stack.pop()
            continue
        stack[-1][3] = index + 1
        child_key, child_value = children[index]
        if isinstance(source, dict) and _is_sensitive(child_key):
            out = "[REDACTED]"
        elif isinstance(child_value, (dict, list)):
            if id(child_value) in active:
                out = "[CIRCULAR]"
            else:
                out = _new_container(child_value)
                active.add(id(child_value))
                stack.append(_frame(child_value, out))
        else:
            out = child_value
        if isinstance(target, dict):
            target[child_key] = out
        else:
            target.append(out)
    return root


def get_response_format(params, client, *, portable=True):
    """Return a portable response_format; positional schemas require explicit opt-in."""
    if params.structured_output == "off" or not params.response_schema:
        return None
    if str(getattr(client, "base_url", "")) in getattr(
            params, "schema_rejected_by", set()):
        return None
    endpoint = str(getattr(client, "base_url", ""))
    schema = params.response_schema["schema"]
    if not portable and endpoint not in getattr(params, "ordered_schema_rejected_by", set()):
        schema = params.response_schema.get("ordered_schema", schema)
    return {"type": "json_schema",
            "json_schema": {"name": params.response_schema.get("name", "entries"),
                            "strict": True,
                            "schema": schema}}


def is_schema_rejection(error):
    """A 4xx that names the structured-output feature, as opposed to any
    other bad request: the server does not support response_format."""
    if isinstance(error, TypeError):
        text = str(error).lower()
        # An in-process client (distill_eval.LocalClient) without the kwarg.
        return "response_format" in text and "unexpected keyword" in text
    status = getattr(error, "status_code", None)
    if status not in (400, 422):
        return False
    text = str(error).lower()
    # Gateways may prefix an explicit feature rejection with "Invalid schema".
    # Match the rejected response_format itself before checking schema errors.
    if re.search(r"response_format(?:\.type|\s+type)?\s+(?:is\s+)?"
                 r"(?:not supported|unsupported|must be one of|must be ['\"]text['\"])", text):
        return True
    if any(marker in text for marker in (
            "invalid schema", "invalid_json_schema", "json schema error",
            "schema validation error")) or ("schema" in text and "keyword" in text):
        return False
    # The second list is what a server says when it refuses the FEATURE, as
    # opposed to a bad schema ("JSON schema error at #: ..."). "must be one
    # of" / "but got" is llama.cpp's own wording for a response_format type it
    # does not know (`response_format type must be one of "text" or
    # "json_object", but got: json_schema` on a build older than json_schema
    # support), and the usual OpenAI-compatible gateway phrasing.
    return any(k in text for k in ("response_format", "json_schema")) and any(
        k in text for k in ("not supported", "unsupported", "unknown", "unexpected",
                            "must be one of", "but got", "must be 'text'", "invalid parameter",
                            "unavailable"))


def is_ordered_schema_rejection(error):
    """A tuple-specific 400/422, not an unrelated malformed schema or API error."""
    if getattr(error, "status_code", None) not in (400, 422):
        return False
    text = str(error).lower()
    if "schema" not in text and "response_format" not in text:
        return False
    if "tuple" in text and any(word in text for word in (
            "unsupported", "not supported", "not allowed")):
        return True
    if "prefixitems" in text and any(word in text for word in ("required", "use", "expected")):
        return True
    if "items" not in text:
        return False
    unquoted = text.replace("'", "").replace('"', "")
    if any(phrase in unquoted for phrase in (
            "items is not of type object",
            "items must be of type object",
            "items must be an object")):
        return True
    return (any(word in text for word in ("array", "list", "dict_type"))
            and any(word in text for word in ("object", "boolean", "dict_type"))
            and any(word in text for word in (
                "expected", "must", "not of type", "should", "got", "dict_type")))


def create_completion(client, response_format, schema_rejected_by=None,
                      run_profile_index=None, request_admission=None,
                      portable_response_format=None, ordered_schema_rejected_by=None,
                      **kwargs):
    """Negotiate positional/portable schemas, then the existing feature fallback."""
    endpoint = str(getattr(client, "base_url", ""))
    if isinstance(client, FailoverClient) and run_profile_index is not None:
        endpoint = client.get_profile_base_url(run_profile_index)
        kwargs["_run_profile_index"] = run_profile_index
        kwargs["_request_admission"] = request_admission
    while response_format:
        try:
            return client.chat.completions.create(response_format=response_format, **kwargs)
        except Exception as error:  # noqa: BLE001 - classified below
            # A non-SDK client may report a schema rejection without HTTPX hooks.
            if getattr(error, "status_code", None) is not None:
                record_script_response(error)
            if get_reasoning_effort_error(error):
                raise
            if portable_response_format and is_ordered_schema_rejection(error):
                if ordered_schema_rejected_by is not None:
                    ordered_schema_rejected_by.add(endpoint)
                print("  positional schema rejected; retaining the portable JSON schema "
                      "for this server for the rest of this run", flush=True)
                response_format = portable_response_format
                portable_response_format = None
                continue
            if not is_schema_rejection(error):
                raise
            if schema_rejected_by is not None:
                schema_rejected_by.add(endpoint)
            print("  structured output rejected by the server; "
                  "sending free-form JSON for the rest of this run", flush=True)
            break
    return client.chat.completions.create(**kwargs)


def build_extra_body(params):
    """Collect non-standard sampling options for the OpenAI-compatible call."""
    request_extra_body = {k: v for k, v in {
        "top_k": params.top_k,
        "min_p": params.min_p,
        "banned_tokens": params.banned_tokens if params.banned_tokens else None,
        "reasoning_effort": params.reasoning_effort,
        "seed": params.seed,
    }.items() if v is not None}
    return merge_provider_extra_body(params.provider_extra_body, request_extra_body)


def get_effective_request_temperature(params, model_name, client, extra_body, *,
                                      run_profile_index=None):
    """Return the planned provider's numeric temperature or a safe log label.

    The value is the one the SDK puts on the wire. A typed argument wins over
    a profile default, including a copy of that default in extra_body.
    Other request body values overlay typed arguments, and the reasoning
    adapter may remove sampling entirely. Labels ("omitted",
    "null", "invalid", "manual") keep diagnostics from claiming a numeric
    temperature that was not sent.
    """
    sampling = get_completion_sampling_options(client, {
        "model": model_name,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "presence_penalty": params.presence_penalty,
        "extra_body": extra_body,
    }, run_profile_index=run_profile_index)
    if sampling is None:
        return "manual"
    # The SDK overlays explicit extra_body onto its typed JSON body.
    extra_sampling = sampling.get("extra_body") or {}
    if "temperature" not in sampling and "temperature" not in extra_sampling:
        return "omitted"
    temperature = extra_sampling.get("temperature", sampling.get("temperature"))
    if type(temperature) is int or type(temperature) is float and math.isfinite(temperature):
        return temperature
    if temperature is None:
        return "null"
    return "invalid"


def is_overlong_index_response(quality):
    """Whether an indexed (Pass 2/3) response returned MORE rows than asked for.

    That is a runaway, not truncation: a 1-entry window answered with 960 rows
    and finish_reason=length (Qwen3-14B, 2026-10-12). A larger budget only buys
    a longer runaway."""
    return any(finding.get("code") == "alignment_violated"
               and isinstance(finding.get("returned_entries"), int)
               and isinstance(finding.get("expected_entries"), int)
               and finding["returned_entries"] > finding["expected_entries"]
               for finding in quality.get("findings", []))


def get_quality_retry_policy(finish_reason, completion_tokens, effective_max,
                             quality):
    """Return one consistent retry action for a deterministic quality failure."""
    if is_overlong_index_response(quality):
        return "retry_same_budget"
    codes = {finding["code"] for finding in quality.get("findings", [])}
    incomplete = bool({"low_source_token_recall", "low_ordered_trigram_recall",
                       "output_source_ratio"} & codes
                      and quality.get("metrics", {}).get("output_source_ratio", 1.0) < 0.9)
    near_limit = (completion_tokens is not None and effective_max
                  and completion_tokens >= effective_max * 0.9)
    if finish_reason == "length" or (incomplete and near_limit):
        return "increase_tokens"
    return "retry_same_budget"


def is_severe_chunk_truncation(quality):
    """Return whether quality evidence matches the cheap early-stop failure."""
    metrics = quality.get("metrics", {})
    codes = {finding.get("code") for finding in quality.get("findings", [])}
    return (metrics.get("output_source_ratio", 1.0) < 0.6
            and "low_source_token_recall" in codes
            and "low_ordered_trigram_recall" in codes)


def get_chunk_retry_action(quality, consecutive_severe, allow_early_split=False):
    """Choose whether a failed generation attempt should retry or split."""
    if (allow_early_split and is_severe_chunk_truncation(quality)
            and consecutive_severe >= 2):
        return "split"
    return "retry"


def record_attempt_context(observer, attempt, phase, split_part=None):
    """Label one live attempt record before handing it to its observer."""
    attempt["phase"] = phase
    if split_part is not None:
        attempt.setdefault("split_part", split_part)
        attempt["split_path"] = [split_part] + attempt.get("split_path", [])
    observer(attempt)


NEAR_MISS_RECALL_THRESHOLD = 0.75


def _has_extra_text(findings):
    for finding in findings:
        if finding.get("code") == "context_bleed":
            return True
        if finding.get("code") == "output_source_ratio":
            value, maximum = finding.get("value"), finding.get("maximum")
            if isinstance(value, (int, float)) and isinstance(maximum, (int, float)) and value > maximum:
                return True
    return False


def _is_near_miss_recall(metrics):
    """True if source coverage was close to (but under) chunk_quality.py's
    0.90 pass threshold - distinguishes an almost-complete, imprecise
    response from catastrophic early-stop truncation. Shared by
    _build_retry_feedback_message (wording) and process_chunk (bonus-retry
    eligibility) so both use the same definition of "near miss" (Rule 15).

    Diagnosed live (2026-07-19): a chunk's retry sequence hit 11%, 11%,
    11%, then 86% recall on attempt 4 (its last) - a near-complete
    response one attempt away from passing - then regressed to 5% because
    the retry message told it "you barely started, redo everything" when
    it hadn't.
    """
    if not metrics:
        return False
    recall = metrics.get("source_token_recall")
    return recall is not None and recall >= NEAR_MISS_RECALL_THRESHOLD


def _describe_missing_spans(spans, for_log=False):
    """Render chunk_quality.py's missing_source_spans as a plain-English
    clause quoting where the dropped source content begins, so the retry
    message points at specific text instead of only a coverage percentage.
    Returns "" when there are no spans (message unchanged from before).
    The task log (`for_log`) names each span by its position, not its words."""
    clauses = [(f'the passage at {"character" if span.get("unit") == "characters" else "word"} '
                f'{span.get("start_token")} '
                if for_log else f'the passage beginning "{span["preview"]} ..." ')
               + f'(about {span["token_count"]} {span.get("unit", "words")})'
               for span in spans or [] if span.get("preview")]
    if not clauses:
        return ""
    return " The missing content includes " + "; ".join(clauses) + "."


def _build_retry_feedback_message(quality, for_log=False):
    """Plain-English retry instruction instead of a raw JSON findings dump -
    the model has to act on this, not parse it. Diagnosed from a real
    production incident (2026-07-19): fresh single attempts against a known
    failing chunk succeeded 3/3 live, but retries within a rejected session
    kept producing near-identical tiny output across several tries - the
    raw `json.dumps(quality["findings"])` dump this replaced gave the model
    a list of validation codes to parse, not something to act on.

    Falls back to each finding's own human-readable `message`
    (chunk_quality.py already attaches one to every finding) for finding
    types outside the dominant incomplete-output cluster, and to the
    original JSON dump only if no messages exist at all (never worse than
    before this change).

    `for_log` renders the same message for the task log, which users post
    (#2744): source text is named by position or fingerprint, never quoted.
    Extra text takes precedence even if the response also dropped a span.
    """
    findings = quality.get("findings", [])
    if _has_extra_text(findings):
        return ("Remove any text that is not in the source chunk. "
                "Convert the entire chunk in order, using only the chunk's own text.")
    truncation_codes = {"low_source_token_recall", "low_ordered_trigram_recall",
                        "output_source_ratio"}
    codes = {finding.get("code") for finding in findings}
    if codes & truncation_codes:
        metrics = quality.get("metrics", {})
        recall = metrics.get("source_token_recall")
        coverage = f"about {recall * 100:.0f}%" if recall is not None else "too little"
        spans_hint = _describe_missing_spans(quality.get("missing_source_spans"), for_log)
        if _is_near_miss_recall(metrics):
            return (f"Your previous response was close but only covered {coverage} "
                    "of the source text, missing some content or phrasing precisely. "
                    "Review it and produce a complete, precise conversion of the "
                    "entire chunk, filling in whatever was missing." + spans_hint)
        return (f"Your previous response covered only {coverage} of the source "
                "text before stopping early. Convert the ENTIRE source chunk "
                "from beginning to end this time - do not stop partway through "
                "and do not summarize any part of it." + spans_hint)
    if "missing_source_run" in codes:
        return ("Your previous response left out part of the source text."
                + _describe_missing_spans(quality.get("missing_source_spans"), for_log)
                + " Convert every sentence of the chunk, in order, keeping the author's "
                  "wording - do not drop or summarize any part of it.")
    formatted = format_validation_findings(findings, quote_source=not for_log)
    if formatted:
        return formatted
    if for_log:
        return "findings: " + ", ".join(str(finding.get("code")) for finding in findings)
    try:
        return json.dumps(findings, ensure_ascii=False)
    except RecursionError:
        return "findings: " + ", ".join(str(finding.get("code")) for finding in findings)


def pause_for_operator(error_details):
    """Freeze this process until the operator resumes it. Returns True once
    resumed, False where a self-stop is impossible (Windows) so the caller
    falls back to failing the chunk.

    The marker line is the contract with the app: core.py's output reader sets
    the task's `paused` flag when it sees it, so the UI shows Paused and its
    Resume button (SIGCONT) is what wakes this process. Frozen, not exited:
    every accepted chunk, the checkpoint and the retry history stay exactly as
    they are, which is the point of pausing instead of failing."""
    if sys.platform == "win32":
        return False
    import signal
    print(f"{AUTO_PAUSE_MARKER} API retries exhausted "
          f"({error_details['category']}, HTTP {error_details['status_code']}). "
          "Paused; fix the provider and press Resume to retry this request.",
          flush=True)
    os.kill(os.getpid(), signal.SIGSTOP)
    print(f"{AUTO_PAUSE_MARKER} resumed; retrying with a fresh budget.", flush=True)
    return True


def retry_line(attempt, max_retries):
    """The one wording for "about to retry" - `attempt` is the 0-based attempt
    that just failed, so the next one is attempt+2 of max_retries+1, the same
    numbering as "Succeeded on retry N". A bare "Retrying..." left a user
    watching a slow model unable to tell attempt 2 from attempt 4 (#588)."""
    return f"Retrying... (attempt {attempt + 2} of {max_retries + 1})"


def get_failover_request_policy(config):
    """Resolve the request policy used when the secondary provider takes over."""
    defaults = LLMGenParams()
    policy = {name: config.get(name, getattr(defaults, name)) for name in (
        "structured_output", "api_retry_limit", "on_api_exhaustion")}
    # The config loader can return a float for an explicitly saved integer
    # default. Keep equivalent values (including signed zero) identical on disk.
    for name in ("retry_initial_delay_seconds", "retry_multiplier",
                 "retry_max_delay_seconds", "retry_jitter"):
        policy[name] = float(config.get(name, getattr(defaults, name))) or 0.0
    return policy


def ensure_run_request_params(client, params):
    """Return parameters bound to the serving profile without changing the input."""
    # Only our explicit wrapper owns runtime-profile switching; ordinary SDK
    # clients and in-process providers retain their existing caller settings.
    from llm_provider import FailoverClient
    resolver = getattr(params, "request_params_resolver", None)
    if not isinstance(client, FailoverClient):
        return resolver(params) if resolver else params
    profile = client.ensure_active_runtime_profile()
    if profile is None:
        return resolver(params) if resolver else params
    config = profile["config"]
    changes = get_failover_request_policy(config)
    changes["provider_extra_body"] = config.get("provider_extra_body")
    from llm_request_budget import get_request_limits
    limits = get_request_limits(config, profile["context_length"])
    changes["context_length"] = limits["context_length"]
    changes["max_input_tokens"] = limits["max_input_tokens"]
    # A blank secondary limit keeps the run's own task ceiling (review 32768,
    # three-pass 16384+); the dataclass default would lower it on failover.
    changes["hard_max_tokens"] = limits["max_output_tokens"] or params.task_hard_max_tokens or params.hard_max_tokens
    if params.request_output_ceiling is not None:
        changes["hard_max_tokens"] = min(changes["hard_max_tokens"], params.request_output_ceiling)
    changes["max_tokens"] = min(
        params.request_initial_max_tokens or params.task_max_tokens or params.max_tokens,
        changes["hard_max_tokens"])
    resolved = replace(params, **changes)
    return resolver(resolved, profile_bound=True) if resolver else resolved


def get_transform_metadata(transformed, key="accepted_metadata"):
    """Build detached bounded JSON for transform diagnostics or accepted provenance."""
    metadata = (transformed or {}).get(key)
    if metadata is None:
        return
    try:
        raw = json.dumps(metadata, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
        if len(raw.encode("utf-8")) > 65536:
            raise ValueError("Response transform metadata exceeds 64KiB")
        parsed = json.loads(raw)
        if _json_nesting_exceeds(parsed, MAX_REPLY_JSON_DEPTH):
            raise ValueError("Response transform metadata exceeds maximum nesting depth")
        return parsed
    except RecursionError as exc:
        raise ValueError("Response transform metadata exceeds maximum nesting depth") from exc


def call_llm_for_entries(client, model_name, sys_prompt, user_prompt, params,
                         log_name, label, max_retries=2, validate_entries=None,
                         transform_entries=None, attempt_observer=None,
                         retry_decider=None, near_miss_sink=None, codec=None,
                         _resume_state=None, _schema_rejected_by=None, segment_piece=None,
                         reasoning_retry_params=None):
    """Call the LLM and parse a JSON array of entries, with retries.

    Shared by process_chunk() (script generation) and review_batch() (review):
    the two only differed in their log file/label and failure sentinel. Returns a
    list of entries, or [] if every attempt failed to produce parseable JSON.
    `log_name` is the raw-response log basename; `label` tags each block
    (e.g. "CHUNK 3/40" or "BATCH 2/10").
    """
    run_profile_index = (client.get_active_profile_index()
                         if isinstance(client, FailoverClient) else None)
    params = ensure_run_request_params(client, params)
    if run_profile_index == 1:
        model_name = client.secondary_model
    if codec is None:
        from response_codecs import get_codec
        codec = get_codec("json")
    from llm_request_budget import (get_reasoning_token_count, get_suspect_prompt_tokens,
                                    get_suspect_prompt_tokens_message, get_usage_count)
    resume_state = _resume_state or {}
    if resume_state.get("run_profile_index") != run_profile_index:
        resume_state = {}
    retry_feedback = resume_state.get("retry_feedback")
    requested_max = resume_state.get("requested_max", params.max_tokens)
    consecutive_severe = resume_state.get("consecutive_severe", 0)
    response_fingerprints = dict(resume_state.get("response_fingerprints", {}))
    attempt_offset = resume_state.get("attempt_offset", 0)
    # Completed zero-temperature requests on this invocation's profile.
    attempted_prompts = set(resume_state.get("attempted_prompts", ()))
    # Persists across attempts: a reasoning model gets exactly one larger
    # budget before the batch is failed (Rule 10 - one retry policy).
    reasoning_escalated = resume_state.get("reasoning_escalated", False)
    learned_growth_used = resume_state.get("learned_growth_used", False)
    schema_rejected_by = (_schema_rejected_by if _schema_rejected_by is not None
                          else getattr(params, "schema_rejected_by", set()))

    def _retry_same_request(preserve_retry_state=False):
        """Retry after an external event, preserving same-provider state on resume."""
        state = None
        if preserve_retry_state:
            state = {
                "run_profile_index": run_profile_index,
                "retry_feedback": retry_feedback,
                "requested_max": requested_max,
                "consecutive_severe": consecutive_severe,
                "response_fingerprints": response_fingerprints,
                "attempted_prompts": tuple(attempted_prompts),
                "reasoning_escalated": reasoning_escalated,
                "learned_growth_used": learned_growth_used,
                "attempt_offset": attempt_offset + request_attempt,
                "quality_attempt": attempt,
            }
        return call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, params, log_name, label,
            max_retries=max_retries, validate_entries=validate_entries,
            transform_entries=transform_entries, attempt_observer=attempt_observer,
            retry_decider=retry_decider, near_miss_sink=near_miss_sink, codec=codec,
            _resume_state=state, _schema_rejected_by=schema_rejected_by, segment_piece=segment_piece,
            reasoning_retry_params=reasoning_retry_params)

    def _serving_profile_changed():
        return (run_profile_index is not None
                and run_profile_index != client.get_active_profile_index())

    # The guard can fire before the next request has an attempt record.
    last_response = None
    piece_start = segment_piece[0] if segment_piece else 0

    def _stop_identical_retry():
        if segment_piece and last_response is not None:
            last_response["stop_reason"] = "deterministic_repeat"
        print(f"  {label}: identical prompt and budget already "
              f"rejected at temperature 0; further retries cannot "
              f"differ", flush=True)

    base_messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]

    def _attempt_prompt(feedback):
        """The user prompt the next attempt would send, feedback included."""
        prompt = user_prompt
        if feedback:
            prompt += ("\n\nYour previous response was rejected by deterministic "
                       "quality checks. Return the complete result in the required output format. "
                       f"Failures: {feedback}")
        return prompt

    def _prepare_attempt(feedback, max_tokens):
        """The prompt, messages, completion budget and temperature-0 guard key.

        The prompt is derived HERE from `feedback`, so the messages, the guard
        key and the prompt a caller logs cannot disagree about what was sent
        (Rule 15). One function so the loop and the pre-retry check cannot
        disagree about what "the same request" means either: the key is the
        prompt AND the completion budget, because a truncated response raises
        requested_max for the retry and that retry is a different request even
        though its prompt is byte-identical.
        """
        prompt = _attempt_prompt(feedback)
        prepared = base_messages if not feedback else [
            base_messages[0], {"role": "user", "content": prompt}
        ]
        effective = get_effective_max_tokens(
            max_tokens, params.context_length, prepared,
            params.hard_max_tokens, scale_to_context=False,
            max_input_tokens=params.max_input_tokens)
        return prompt, prepared, effective, (run_profile_index, prompt, effective)

    def _identical_retry_would_be_blocked(effective_temperature):
        """True when the retry the loop would send now was already rejected.

        Re-sending is useless only when the request the provider receives is a
        deterministic repeat: the exact (prompt, budget) pair the next attempt
        would carry on this profile is already in attempted_prompts and the
        planned request sends temperature 0. Feedback can change the prompt,
        and truncation can raise the budget. Either creates a different
        request. Use the same key as the guard at the top of the loop.
        """
        _prompt, _messages, _effective, key = _prepare_attempt(
            retry_feedback, requested_max)
        return effective_temperature == 0 and key in attempted_prompts

    attempt = resume_state.get("quality_attempt", 0) - 1
    advance_quality = True
    api_failures = 0
    request_attempt = 0
    retry_blocked = False

    def record_rejection(outcome, codes, quality=None):
        if attempt_record is None:
            return
        attempt_record.update(outcome=outcome, failure_codes=codes)
        if segment_piece:
            attempt_record.update(rejected_reply=reply[:SEGMENT_REPLY_LIMIT], reply_characters=len(reply))
            if quality:
                attempt_record["rejection_evidence"] = get_chunk_rejection_evidence(quality, piece_start)

    def record_acceptance():
        attempt_record["outcome"] = "accepted"
        if segment_piece:
            # Raw-array and regex salvage can recover the same reply.
            for key in ("rejected_reply", "reply_characters", "stop_reason"):
                attempt_record.pop(key, None)

    def _may_retry():
        """Whether this reply may still spend a retry request.

        False when the loop's own budget is spent, and also when the
        missing-payload branch stopped the retry because the deterministic
        repeat guard would block the identical request one iteration later.
        The reply is still parsed, transformed and quality-gated - and the
        last-attempt salvage still runs - but no second identical request is
        sent, and the log does not pretend this attempt was a retry.
        """
        return attempt < max_retries and not retry_blocked

    while True:
        if _serving_profile_changed():
            return _retry_same_request()
        if advance_quality:
            attempt += 1
            api_failures = 0
        if attempt > max_retries:
            break
        advance_quality = True
        request_attempt += 1
        attempt_number = attempt_offset + request_attempt
        t0 = time.time()
        truncation_retry_available = False
        # The budget this attempt was sent with, before any truncation bump.
        attempt_requested_max = requested_max
        attempt_record = None
        begin_script_attempt()
        provider_response_received = False
        prompt_tokens = completion_tokens = None
        effective_max = None
        request_id = None
        attempt_prompt = None
        effective_temperature = "unprepared"
        try:
            attempt_prompt, messages, effective_max, attempt_key = _prepare_attempt(
                retry_feedback, requested_max)
            extra_body = build_extra_body(params)
            effective_temperature = get_effective_request_temperature(
                params, model_name, client, extra_body,
                run_profile_index=run_profile_index)
            # Only when the provider actually receives a zero temperature. The
            # manual transport and reasoning profiles that strip the sampling
            # controls are not deterministic, so their repeats must still go
            # out. The key is the prompt AND the completion budget: a truncated
            # response raises requested_max for the retry, and that retry is a
            # different request even though its prompt is byte-identical.
            # Keyed on the prompt alone, this guard cancelled every budget
            # escalation at temperature 0 - measured 2026-09-12 on Muse at
            # batch 25, where 70% of windows hit max_tokens and none was ever
            # re-sent larger.
            if (effective_temperature == 0 and attempt_key in attempted_prompts
                    and not _serving_profile_changed()):
                _stop_identical_retry()
                break
            # Close the prepared request block before provider work, so a
            # timeout or terminated worker does not erase what was asked.
            # Do not hold the log lock across inference or retry/fallback.
            request_id = uuid.uuid4().hex[:12]
            request_log_error = None
            log_path = None
            response_format = get_response_format(params, client)
            portable_response_format = get_response_format(params, client, portable=True)
            if portable_response_format == response_format:
                portable_response_format = None
            try:
                log_path = get_response_log_path(log_name)
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with file_lock(log_path):
                    request_log_path = get_request_log_path(log_path)
                    if not os.environ.get("ALEXANDRIA_RUN_ID"):
                        _rotate_log_if_large(request_log_path, max_bytes=REQUEST_LOG_MAX_BYTES)
                    metadata = get_llm_request_log_metadata(
                        request_id, model_name, params, attempt_requested_max,
                        effective_max, response_format, extra_body)
                    metadata_json = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
                    with open(request_log_path, "a", encoding="utf-8") as rf:
                        rf.write(f"\n{'='*80}\n")
                        rf.write(f"{label} | attempt {attempt_number} | request={request_id} | "
                                 f"model={model_name} | temperature={effective_temperature} | "
                                 f"max_tokens={effective_max} | scope=prepared_logical_attempt\n")
                        rf.write('REQUEST_METADATA_JSON: ' + metadata_json + '\n')
                        for message in messages:
                            rf.write(f"{'─'*80}\n[{message['role']}]\n{message['content']}\n")
                        rf.write(f"{'='*80}\n")
            except (OSError, UnicodeError, ValueError, TypeError, RecursionError) as exc:
                request_log_error = f"{type(exc).__name__}: {exc}"
                print(f"WARNING: request logging failed for {label}: {request_log_error}. "
                      "Continuing with the provider request.", flush=True)
            response = create_completion(
                client, response_format,
                schema_rejected_by=schema_rejected_by,
                portable_response_format=portable_response_format,
                ordered_schema_rejected_by=getattr(params, "ordered_schema_rejected_by", None),
                run_profile_index=run_profile_index, request_admission=params.request_admission,
                model=model_name,
                messages=messages,
                temperature=params.temperature,
                top_p=params.top_p,
                presence_penalty=params.presence_penalty,
                max_tokens=effective_max,
                extra_body=extra_body
            )
            provider_response_received = True
            usage = getattr(response, "usage", None)
            prompt_tokens = get_usage_count(usage, "prompt_tokens")
            completion_tokens = get_usage_count(usage, "completion_tokens")
            # Some OpenAI-compatible providers return a successful HTTP
            # response with no choices (or a JSON null response) during a
            # transient outage. Raise a clear provider error so the existing
            # bounded API retry path handles it; never let this surface as an
            # opaque AttributeError from ``None.choices``.
            choices = getattr(response, "choices", None) if response is not None else None
            if not choices:
                raise RuntimeError("LLM provider returned no choices")
            choice = choices[0]
            # An OpenAI-compatible server may return JSON null for content when
            # a reasoning model spent its whole budget thinking. Calling
            # .strip() on that raised AttributeError, which the caller booked as
            # a generic api_error - so the one-escalation-then-overflow policy
            # never ran on the exact responses it exists for.
            reply = choice.message.content or ""
            text = reply.strip()
            if effective_temperature == 0:
                # Successful dispatch used the planned profile. A switch
                # during the call cannot assign this response to the secondary.
                attempted_prompts.add(attempt_key)

            response_fingerprint = hashlib.sha256(
                " ".join(text.split()).encode("utf-8")).hexdigest()
            response_fingerprints[response_fingerprint] = (
                response_fingerprints.get(response_fingerprint, 0) + 1)
            repeat_count = response_fingerprints[response_fingerprint]
            finish_reason = choice.finish_reason
            suspect_prompt_tokens = get_suspect_prompt_tokens(messages, usage)
            # Reasoning models bill thinking tokens to completion_tokens but
            # return them in message.reasoning_content, so they are invisible
            # to any budget sized on the visible response.
            reasoning_tokens = get_reasoning_token_count(usage)
            reasoning_tokens_source = 'provider' if reasoning_tokens is not None else 'unreported'
            # llama.cpp returns the trace in message.reasoning_content but
            # reports no reasoning_tokens in usage, so the allowance never
            # grew and a short chunk's ceiling (512) was spent entirely on
            # thinking: local_title_001 vol. 3 failed pass 1 that way on 2026-09-15
            # under Muse reasoning low. Estimate from the trace when the
            # server does not count it.
            if reasoning_tokens is None:
                trace = getattr(choice.message, "reasoning_content", None) or ""
                if trace:
                    reasoning_tokens = max(1, len(trace) // 4)
                    reasoning_tokens_source = 'estimated_from_reasoning_content'

            # A local log failure must not consume the provider retry/failover budget.
            response_id = None
            response_log_error = None
            try:
                raw_response_id = getattr(response, 'id', None)
                response_id = raw_response_id if type(raw_response_id) is str else None
                if log_path is None:
                    log_path = get_response_log_path(log_name)
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with file_lock(log_path):
                    if not os.environ.get("ALEXANDRIA_RUN_ID"):
                        _rotate_log_if_large(log_path)
                    metadata_json = json.dumps({
                        'version': 1, 'request_id': request_id,
                        'response_id': response_id,
                        'response_id_omitted': raw_response_id is not None and response_id is None,
                        'reasoning_tokens': reasoning_tokens,
                        'reasoning_tokens_source': reasoning_tokens_source,
                    }, ensure_ascii=False, allow_nan=False)
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(f"\n{'='*80}\n")
                        lf.write(f"{label} | attempt {attempt_number} | finish_reason={finish_reason} | request={request_id}\n")
                        if usage:
                            lf.write(f"tokens: prompt={prompt_tokens if prompt_tokens is not None else '?'} "
                                     f"completion={completion_tokens if completion_tokens is not None else '?'}\n")
                        if suspect_prompt_tokens:
                            lf.write(f"prompt_tokens_suspect: reported={suspect_prompt_tokens['prompt_tokens_reported']} "
                                     f"estimate={suspect_prompt_tokens['prompt_tokens_estimate']}\n")
                        lf.write('RESPONSE_METADATA_JSON: ' + metadata_json + '\n')
                        lf.write(f"{'─'*80}\n")
                        lf.write(text)
                        lf.write(f"\n{'='*80}\n")
            except (OSError, UnicodeError, ValueError, TypeError) as exc:
                response_log_error = f"{type(exc).__name__}: {exc}"
                print(f"WARNING: response logging failed for {label}: {response_log_error}. "
                      "Keeping the provider response for validation.", flush=True)

            print(f"  finish_reason={get_display_finish_reason(finish_reason)}", end="")
            if usage:
                print(f" | tokens: prompt={prompt_tokens if prompt_tokens is not None else '?'} "
                      f"completion={completion_tokens if completion_tokens is not None else '?'}", end="")
            print(f" | took {time.time() - t0:.1f}s")
            if suspect_prompt_tokens:
                print(f"  {get_suspect_prompt_tokens_message(suspect_prompt_tokens)}", flush=True)
            if attempt_observer:
                attempt_record = {
                    "attempt": attempt_number,
                    "request_id": request_id,
                    "response_id": response_id,
                    "elapsed_seconds": round(time.time() - t0, 3),
                    "finish_reason": finish_reason,
                    "requested_max_tokens": requested_max,
                    "effective_max_tokens": effective_max,
                    "effective_temperature": effective_temperature,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    **({"prompt_tokens_suspect": True,
                        "prompt_tokens_estimate": suspect_prompt_tokens["prompt_tokens_estimate"]}
                       if suspect_prompt_tokens else {}),
                    "reasoning_tokens": reasoning_tokens,
                    "reasoning_tokens_source": reasoning_tokens_source,
                    "error": None,
                    "response_fingerprint": response_fingerprint,
                    "response_repeat_count": repeat_count,
                    **({"reasoning_reservation": dict(params.reasoning_reservation)}
                       if getattr(params, "reasoning_reservation", None) is not None else {}),
                }
                if response_log_error is not None:
                    attempt_record["response_log_error"] = response_log_error
                    if not segment_piece:
                        attempt_record["raw_response"] = text
                if request_log_error is not None:
                    attempt_record["request_log_error"] = request_log_error
                if segment_piece:
                    attempt_record.update(piece_start=piece_start, piece_end=segment_piece[1])
                    last_response = attempt_record
                attempt_observer(attempt_record)

            if finish_reason == "length":
                verdict = classify_length_finish(
                    text, reasoning_tokens, reasoning_escalated)
                if verdict == "reasoning_overflow":
                    print("  Reasoning overflow: the model spent its whole "
                          "budget thinking and returned no content. Failing "
                          "this batch instead of subdividing.")
                    record_rejection("response_rejected", ["reasoning_overflow"])
                    return []
                print(f"  WARNING: Response was truncated (hit effective max_tokens={effective_max}). Consider optimizing LM Studio context.")
                if attempt < max_retries:
                    next_max = get_next_retry_max_tokens(
                        requested_max, "token_truncated", params.hard_max_tokens)
                    retry_params = params
                    if not learned_growth_used and reasoning_tokens and reasoning_retry_params:
                        learned = reasoning_retry_params(reasoning_tokens)
                        if learned is not None:
                            retry_params = ensure_run_request_params(client, learned)
                            next_max = retry_params.hard_max_tokens
                            learned_growth_used = True
                    next_effective = get_effective_max_tokens(
                        next_max, retry_params.context_length, base_messages,
                        retry_params.hard_max_tokens, scale_to_context=False,
                        max_input_tokens=retry_params.max_input_tokens)
                    if next_effective > effective_max:
                        params = retry_params
                        print(f"  Token budget: requested={requested_max}, effective={effective_max}, "
                              f"next_requested={next_max}, next_effective={next_effective}")
                        requested_max = next_max
                        retry_feedback = None
                        truncation_retry_available = True
                        if verdict == "escalate_once":
                            reasoning_escalated = True
                    else:
                        print(f"  Token escalation exhausted: effective budget cannot grow "
                              f"beyond {effective_max} in the loaded context.")

        except Exception as e:
            if isinstance(e, (TokenBudgetError, RunProfileChanged, RunRequestAdmissionError)):
                category = ("context_budget" if isinstance(e, TokenBudgetError) else
                            "profile_changed" if isinstance(e, RunProfileChanged) else "request_admission")
                error_details = {"category": category, "status_code": None, "retryable": False}
            else:
                error_details = classify_llm_error(e)
                refusal = read_script_refusal(e)
                if refusal == "reasoning_effort":
                    error_details["permanent"] = True
                elif refusal and error_details["category"] != "context_budget":
                    error_details = {"category": refusal, "status_code": error_details["status_code"],
                                     "retryable": False, "permanent": True,
                                     "message_key": f"error.llm.{refusal}"}
            # HTTP exceptions include the provider body. Only classifier-owned
            # text may reach a checkpoint, the recovery panel or the task log.
            diagnostic = error_details.get("error", error_details["category"])
            if error_details["status_code"] is None and getattr(e, "body", None) is None:
                diagnostic = e
            api_retry_limit = (params.api_retry_limit if params.api_retry_limit is not None
                               else max_retries)
            can_retry = error_details["retryable"] and api_failures < api_retry_limit
            api_failures += 1
            retry_delay = (get_retry_delay(
                params.retry_initial_delay_seconds, params.retry_multiplier,
                params.retry_max_delay_seconds, api_failures,
                jitter=params.retry_jitter)
                if can_retry else None)
            if attempt_observer:
                # A reply can report usage even when it has no usable choices.
                # If it was already observed above, do not record its usage twice.
                unrecorded_reply = provider_response_received and attempt_record is None
                attempt_observer({"attempt": attempt_number,
                                  **({"piece_start": piece_start, "piece_end": segment_piece[1]}
                                     if segment_piece else {}),
                                  "request_id": request_id,
                                  "elapsed_seconds": round(time.time() - t0, 3),
                                  "finish_reason": None, "requested_max_tokens": requested_max,
                                  "effective_max_tokens": None,
                                  "prompt_tokens": prompt_tokens if unrecorded_reply else None,
                                  "effective_temperature": effective_temperature,
                                  "completion_tokens": completion_tokens if unrecorded_reply else None,
                                  **({"provider_response_received": True} if unrecorded_reply else {}),
                                  **({"reasoning_reservation": dict(params.reasoning_reservation)}
                                     if getattr(params, "reasoning_reservation", None) is not None else {}),
                                  "error": f"{type(e).__name__}: {diagnostic}",
                                  **{key: error_details[key] for key in ("message_key", "message_values", "permanent")
                                     if key in error_details},
                                  **({"transport_failure": True} if is_transport_failure(e)
                                     and not provider_response_received else {}),
                                  "error_category": error_details["category"],
                                  "http_status": error_details["status_code"],
                                  "retryable": error_details["retryable"],
                                  "next_retry_seconds": retry_delay,
                                  # Diagnostic snapshot of the attempt. A
                                  # numeric temperature reflects the prepared
                                  # request. Labels are diagnostic only, and
                                  # "unprepared" means planning did not finish.
                                  "request": {
                                      "model": model_name,
                                      "system_prompt": sys_prompt,
                                      "user_prompt": (attempt_prompt
                                                      if attempt_prompt is not None
                                                      else _attempt_prompt(retry_feedback)),
                                      "temperature": effective_temperature,
                                      "top_p": params.top_p,
                                      "presence_penalty": params.presence_penalty,
                                      "max_tokens": effective_max,
                                      "extra_body_scope": "configured_before_provider_adaptation",
                                      "extra_body": redact_recovery_value(build_extra_body(params)),
                                  },
                                  "outcome": "api_error",
                                  "failure_codes": (["api_error"] if error_details["category"] == "api_error"
                                                    else ["api_error", error_details["category"]])})
            print(f"Error calling LLM API (attempt {attempt_number}) after {time.time() - t0:.1f}s "
                  f"[{error_details['category']}]: {type(e).__name__ if segment_piece else diagnostic}")
            if _serving_profile_changed():
                return _retry_same_request()
            if can_retry:
                advance_quality = False
                if retry_delay:
                    print(f"Retrying in {retry_delay:.1f}s...")
                    time.sleep(retry_delay)
                continue
            # Order of last resorts: the other profile first (a fresh provider
            # is more likely to answer than the same one later), then the
            # operator, then giving up. Local sizing/dispatch failures do not
            # qualify - a second provider cannot fix a prompt that does not
            # fit, and re-sending the book to a billed endpoint is a leak.
            switch = getattr(client, "failover", None)
            if switch is not None and is_failover_eligible(error_details) and switch(error_details):
                # The other profile takes this request and the rest of the
                # run, with a fresh budget: the failure was the provider's.
                # Content-policy refusals and auth/model errors qualify too - a
                # different provider may accept the same request.
                return _retry_same_request()
            if (error_details["retryable"]
                    and getattr(params, "on_api_exhaustion", "fail") == "pause"
                    and pause_for_operator(error_details)):
                # The same provider resumes with a fresh API budget, while the
                # quality feedback and deterministic-response guard remain valid.
                return _retry_same_request(preserve_retry_state=True)
            return []

        # Clean and extract the payload region for whichever wire format
        # this run asked for (see response_codecs).
        try:
            json_text = codec.extract(text)
        except AdjacentArrayOverlapError as exc:
            record_rejection("response_rejected", ["adjacent_array_overlap"])
            retry_feedback = f"adjacent_array_overlap: {exc}"
            print(f"Warning: {label} repeats text across adjacent arrays "
                  f"(attempt {attempt_number}): {len(str(exc).split())} words, "
                  f"{get_text_fingerprint(exc)}")
            if attempt < max_retries and (finish_reason != "length" or truncation_retry_available):
                print(retry_line(attempt, max_retries))
                continue
            return []

        extraction_unchanged = json_text == text
        raw_fallback_used = False
        if not json_text:
            record_rejection("response_rejected", ["missing_json_array"])
            print(f"Warning: Could not find {codec.name} payload in {label} "
                  f"response (attempt {attempt_number})")
            if attempt < max_retries and (finish_reason != "length" or truncation_retry_available):
                if _serving_profile_changed():
                    return _retry_same_request()
                if _identical_retry_would_be_blocked(effective_temperature):
                    # The guard would stop this retry before sending it. Stop
                    # it here instead, but keep the reply: the last-attempt
                    # raw-array salvage below is still allowed to run. Do not
                    # fake the loop index - the acceptance log must not claim
                    # this was a retry.
                    _stop_identical_retry()
                    retry_blocked = True
                else:
                    print(retry_line(attempt, max_retries))
                    continue
            # Last-attempt recovery: clean_json_string deliberately rejects
            # ambiguous multi-array structure, but repair_json_array can still
            # extract complete objects from the raw array region. It remains
            # safe only because the normal transform + deterministic quality
            # gates below must accept the reconstructed source in full.
            json_text = codec.raw_fallback(text)
            raw_fallback_used = True
            if not json_text:
                print(f"Response: {len(text)} chars, {get_text_fingerprint(text)}")
                return []
            print("  Trying quality-gated raw-array salvage after retries exhausted")

        # Try to parse, with repair attempts
        parse_with_provenance = getattr(codec, "parse_with_provenance", None)
        if parse_with_provenance is not None and attempt_record is not None:
            entries, parse_provenance = parse_with_provenance(json_text)
            if attempt_record is not None:
                attempt_record["parse_provenance"] = {
                    **parse_provenance, "codec": codec.name,
                    "extraction_unchanged": extraction_unchanged,
                    "raw_fallback_used": raw_fallback_used, "salvage_used": False}
        else:
            entries = codec.parse(json_text)
        transformed = None

        if entries or (codec.name == "json_object" and isinstance(entries, dict)):
            if transform_entries:
                transformed = transform_entries(entries)
                raw_report = get_transform_metadata(transformed, "raw_native_report")
                if attempt_record is not None and raw_report is not None:
                    attempt_record["raw_native_report"] = raw_report
                if transformed.get("unresolved"):
                    record_rejection("response_rejected", ["unresolved_deterministic_repairs"])
                    retry_feedback = "unresolved_safe_repair"
                    print(f"Warning: {label} has unresolved deterministic repairs "
                          f"(attempt {attempt_number}): {transformed['unresolved']}")
                    if _may_retry():
                        print(retry_line(attempt, max_retries))
                        continue
                    return []
                entries = transformed["entries"]
                if transformed.get("changes"):
                    print(f"  Applied {len(transformed['changes'])} deterministic chunk repair(s)")
                if transformed.get("review"):
                    print(f"  Speaker identity review: {transformed['review']}")
            if validate_entries:
                quality = validate_entries(entries)
                if attempt_record is not None and "raw_native_report" in (transformed or {}):
                    attempt_record["full_provider_report"] = get_transform_metadata({"report": quality}, "report")
                if not quality["passed"]:
                    if attempt_record is not None and (transformed or {}).get("accepted_metadata"):
                        attempt_record["quality_findings"] = quality.get("findings", [])
                    # Same as is_trigram_only_near_miss for single-pass reports,
                    # which never carry pass 1's missing_source_run finding.
                    if near_miss_sink is not None and is_segment_near_miss(quality):
                        if (not near_miss_sink
                                or get_near_miss_rank(quality) > get_near_miss_rank(near_miss_sink[0][1])):
                            near_miss_sink[:] = [(entries, quality)]
                    if attempt_record is not None:
                        record_rejection("quality_rejected", [
                            finding.get("code") for finding in quality.get("findings", [])], quality)
                        attempt_record["quality_metrics"] = quality.get("metrics", {})
                    retry_feedback = _build_retry_feedback_message(quality)
                    metrics = quality.get("metrics", {})
                    retry_policy = get_quality_retry_policy(
                        finish_reason, completion_tokens, effective_max, quality)
                    if retry_policy == "retry_same_budget" and is_severe_chunk_truncation(quality):
                        consecutive_severe += 1
                    else:
                        consecutive_severe = 0
                    if _may_retry() and retry_policy == "increase_tokens":
                        next_max = get_next_retry_max_tokens(
                            requested_max, "incomplete_output", params.hard_max_tokens)
                        if next_max != requested_max:
                            print(f"  Increasing token budget after incomplete output: "
                                  f"{requested_max} -> {next_max}")
                            requested_max = next_max
                    elif _may_retry():
                        if is_overlong_index_response(quality):
                            # The length finish above already raised the budget;
                            # an overlong answer was not cut short, so undo it.
                            requested_max = attempt_requested_max
                        print(f"  Retry policy: {retry_policy}; token budget remains {requested_max}")
                    print(f"Warning: {label} failed quality validation "
                          f"(attempt {attempt_number}): "
                          f"{_build_retry_feedback_message(quality, for_log=True)}; metrics={metrics}"
                          f"{get_returned_values_note(quality)}")
                    for line in get_rejection_evidence_lines(quality, piece_start):
                        print(line)
                    retry_evidence = max(consecutive_severe, repeat_count)
                    if (retry_decider
                            and retry_decider(quality, retry_evidence) == "split"):
                        if segment_piece and attempt_record is not None:
                            attempt_record["stop_reason"] = "adaptive_split"
                        print("  Repeated unproductive response; switching to adaptive split")
                        return []
                    if _may_retry():
                        print(retry_line(attempt, max_retries))
                        continue
                    return []
            if finish_reason == "length":
                record_rejection("response_rejected", ["token_truncated"])
                if _may_retry() and truncation_retry_available:
                    print("Retrying truncated response with a larger token budget...")
                    continue
                return []
            accepted_metadata = get_transform_metadata(transformed)
            if attempt_record is not None and accepted_metadata is not None:
                attempt_record["accepted_entry_transform"] = accepted_metadata
            if attempt > 0:
                print(f"  Succeeded on retry {attempt_number}")
            if attempt_record is not None:
                if attempt_record.get("failure_codes"):
                    attempt_record["recovery_codes"] = attempt_record.pop("failure_codes")
                record_acceptance()
            return entries

        print(f"Warning: Could not parse {label} response as JSON (attempt {attempt_number})")
        record_rejection("response_rejected", ["malformed_json"])
        print(f"JSON: {len(json_text)} chars, {get_text_fingerprint(json_text)}")

        if _may_retry() and (finish_reason != "length" or truncation_retry_available):
            print(retry_line(attempt, max_retries))
            continue
        if finish_reason == "length":
            return []

        # Last resort after every full-response retry is exhausted.
        salvaged_entries = codec.salvage(json_text)
        if salvaged_entries:
            if attempt_record is not None and "parse_provenance" in attempt_record:
                attempt_record["parse_provenance"]["salvage_used"] = True
            transformed = None
            if transform_entries:
                transformed = transform_entries(salvaged_entries)
                raw_report = get_transform_metadata(transformed, "raw_native_report")
                if attempt_record is not None and raw_report is not None:
                    attempt_record["raw_native_report"] = raw_report
                if transformed.get("unresolved"):
                    if segment_piece:
                        record_rejection("response_rejected", ["unresolved_deterministic_repairs"])
                    print("Regex-salvaged response has unresolved deterministic repairs")
                    return []
                salvaged_entries = transformed["entries"]
            if validate_entries:
                quality = validate_entries(salvaged_entries)
                if attempt_record is not None and "raw_native_report" in (transformed or {}):
                    attempt_record["full_provider_report"] = get_transform_metadata({"report": quality}, "report")
                if not quality["passed"]:
                    if attempt_record is not None and (transformed or {}).get("accepted_metadata"):
                        attempt_record["quality_findings"] = quality.get("findings", [])
                    if segment_piece or (transformed or {}).get("accepted_metadata"):
                        record_rejection("quality_rejected", [
                            finding.get("code") for finding in quality.get("findings", [])], quality)
                    codes = ", ".join(finding["code"] for finding in quality["findings"])
                    print(f"Regex-salvaged response failed quality validation: {codes}")
                    for line in get_rejection_evidence_lines(quality, piece_start):
                        print(line)
                    return []
            accepted_metadata = get_transform_metadata(transformed)
            if attempt_record is not None and accepted_metadata is not None:
                attempt_record["accepted_entry_transform"] = accepted_metadata
            print(f"Regex-salvaged {len(salvaged_entries)} entries from malformed response")
            if attempt_record is not None:
                record_acceptance()
                attempt_record["recovery_codes"] = attempt_record.pop(
                    "failure_codes", ["malformed_json"])
            return salvaged_entries

    return []


def call_llm_for_object(client, model_name, sys_prompt, user_prompt, params,
                        label, validate_object=None, max_retries=2,
                        attempt_observer=None):
    """Call the shared reliability pipeline for one JSON object payload."""
    import json
    from response_codecs import ResponseCodec
    from utils import extract_json_object

    def extract(text):
        try:
            parsed = extract_json_object(str(text or ""))
            return json.dumps(parsed, ensure_ascii=False) if isinstance(parsed, dict) else ""
        except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
            return ""

    def parse(payload):
        try:
            parsed = load_reply_json(payload)
        except RecursionError:
            return None
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    codec = ResponseCodec("json_object", extract, parse, parse, lambda _text: None)

    def validate(payload):
        if not isinstance(payload, dict):
            return {"passed": False, "findings": [{"code": "not_object"}]}
        if validate_object is None:
            return {"passed": True, "findings": []}
        try:
            validate_object(payload)
        except (TypeError, ValueError) as exc:
            return {"passed": False, "findings": [{"code": "invalid_object", "message": str(exc)}]}
        return {"passed": True, "findings": []}

    return call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, params,
        log_name="persona_responses.log", label=label,
        max_retries=max_retries, validate_entries=validate,
        attempt_observer=attempt_observer, codec=codec)


def _build_chunk_context(chunk_num, total_chunks, previous_entries):
    """Build the positional + character-roster context block prepended to a chunk."""
    context_parts = []

    if chunk_num == 1:
        context_parts.append("(Beginning of text)")
    elif chunk_num == total_chunks:
        context_parts.append("(End of text)")
    else:
        context_parts.append(f"(Part {chunk_num} of {total_chunks})")

    if previous_entries and len(previous_entries) > 0:
        # Build character roster for name consistency across chunks
        characters_seen = sorted(set(
            entry.get("speaker", "") for entry in previous_entries
            if entry.get("speaker", "") and entry.get("speaker", "") != "NARRATOR"
        ))
        if characters_seen:
            context_parts.append(f"Characters in this book: {', '.join(characters_seen)}")

        # Include last few entries so the model can maintain style and tone continuity
        tail = previous_entries[-3:]
        context_parts.append("\nPrevious section ended with:")
        for entry in tail:
            try:
                context_parts.append(json.dumps(entry, ensure_ascii=False))
            except RecursionError as exc:
                raise ValueError("Previous chunk entry exceeds maximum JSON nesting depth") from exc

    return "\n".join(context_parts)



def build_chunk_request_prompt(chunk, chunk_num, total_chunks, user_prompt_template,
                               previous_entries=None):
    """Render the same complete context for prediction and actual requests."""
    context = _build_chunk_context(chunk_num, total_chunks, previous_entries)
    return user_prompt_template.format(context=context, chunk=chunk)

def build_book_request_preflight(chunks, system_prompt, user_prompt_template,
                                 max_tokens, context_length, parallel,
                                 context_growth_chars=2000, reserve=512,
                                 previous_entries_by_chunk=None):
    """Predict known request contexts; unknown future context cannot promise fit."""
    requests = []
    total_chunks = len(chunks)
    for number, chunk in enumerate(chunks, 1):
        known_contexts = previous_entries_by_chunk or {}
        context_known = number == 1 or number in known_contexts
        user_prompt = build_chunk_request_prompt(
            chunk, number, total_chunks, user_prompt_template, known_contexts.get(number))
        prompt_tokens = math.ceil((len(system_prompt) + len(user_prompt)
                                   + context_growth_chars) / 3)
        predicted_completion = min(int(max_tokens), max(256, math.ceil(len(chunk) * 0.8)))
        requests.append({"chunk_number": number, "prompt_tokens": prompt_tokens,
                         "context_known": context_known,
                         "context_growth_allowance_chars": context_growth_chars,
                         "predicted_completion_tokens": predicted_completion,
                         "predicted_total_tokens": prompt_tokens + predicted_completion + reserve})
    totals = sorted(item["predicted_total_tokens"] for item in requests)
    per_slot = int(context_length or 0) // max(1, int(parallel or 1))
    worst = totals[-1] if totals else 0
    p95 = totals[max(0, math.ceil(len(totals) * 0.95) - 1)] if totals else 0
    return {"chunk_count": len(chunks), "context_length": context_length,
            "parallel": parallel, "per_slot_context": per_slot,
            "worst_predicted_tokens": worst, "p95_predicted_tokens": p95,
            "average_predicted_tokens": round(sum(totals) / len(totals), 1) if totals else 0,
            "context_complete": all(item["context_known"] for item in requests),
            "static_predicted_fits": bool(per_slot and worst <= per_slot),
            "predicted_fits": (False if not per_slot or worst > per_slot else
                               True if all(item["context_known"] for item in requests) else None),
            "required_total_context": {str(level): worst * level for level in range(1, 5)},
            "requests": requests}


def process_chunk(client, model_name, chunk, chunk_num, total_chunks, params,
                  previous_entries=None, max_retries=4, attempt_observer=None,
                  allow_early_split=False, near_miss_sink=None):
    """Process a text chunk and return JSON script entries.

    max_retries=4 (5 total attempts) rather than the previous 2 (3 attempts):
    live reproduction of two real overnight batch failures measured a genuine
    ~40% single-attempt success rate on the specific class of content that
    fails (the model occasionally stops a few lines into a chunk, right after
    a short opening dialogue exchange, despite much more source remaining) --
    NOT a 0% "impossible" case. At that rate 3 attempts succeeds ~78% of the
    time; 5 attempts succeeds ~92%. This is worth the added budget because a
    failing attempt is cheap here (the model stops in 2-10s when it's going to
    fail, vs 60-100s for a real full-length generation) -- so the added
    attempts cost little even in the worst case, while meaningfully reducing
    how often a single unlucky run costs the rest of a book (checkpoint/resume
    requires a gapless accepted-chunk prefix, Rule 9).
    """
    from response_codecs import get_codec
    output_format = getattr(params, "output_format", "json") or "json"
    # two_step runs stage 1 freeform and stage 2 as JSON, so the codec that
    # matters for the gate is the JSON one; stage 1 gets its own below.
    two_step = output_format == "two_step"
    codec = get_codec("json" if two_step else output_format)
    sys_prompt = params.system_prompt or DEFAULT_SYSTEM_PROMPT
    usr_template = params.user_prompt_template or DEFAULT_USER_PROMPT

    user_prompt = build_chunk_request_prompt(
        chunk, chunk_num, total_chunks, usr_template, previous_entries)
    established_speakers = [entry.get("speaker") for entry in (previous_entries or [])
                            if isinstance(entry, dict) and entry.get("speaker")]

    def prepare_entries(entries):
        structural = build_deterministic_repair(entries, chunk)
        if structural["unresolved"]:
            return structural
        identities = stabilize_speaker_identities(structural["entries"], established_speakers)
        return {"entries": identities["entries"],
                "changes": structural["changes"] + identities["changes"],
                "notes": structural.get("notes", []),
                "unresolved": [], "review": identities["review"]}

    local_attempts = []
    last_findings = []

    def validate_entries(entries):
        nonlocal last_findings
        quality = validate_chunk_quality(chunk, entries, literal_source_preserving=params.literal_source_preserving)
        last_findings = quality.get("findings", [])
        return quality

    def observe(attempt):
        local_attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    def call_two_step(retries):
        """Annotate freely, then serialise. The gate still scores the FINAL
        entries against the ORIGINAL chunk, so neither stage can hide a loss."""
        from response_codecs import FREEFORM_KEY
        from two_step import (CONVERSION_SYSTEM, build_conversion_prompt,
                              build_freeform_prompt, PromptShapeError)
        stage1 = call_llm_for_entries(
            client, model_name, build_freeform_prompt(sys_prompt), user_prompt,
            params, log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks} stage1",
            max_retries=retries, attempt_observer=observe,
            codec=get_codec("freeform"))
        if not stage1:
            print(f"  CHUNK {chunk_num}/{total_chunks} stage1 produced nothing")
            return []
        try:
            convert_prompt = build_conversion_prompt(stage1[0].get(FREEFORM_KEY))
        except PromptShapeError as exc:
            print(f"  CHUNK {chunk_num}/{total_chunks} stage1 unusable: {exc}")
            return []
        return call_llm_for_entries(
            client, model_name, CONVERSION_SYSTEM, convert_prompt, params,
            log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks} stage2",
            max_retries=retries,
            validate_entries=validate_entries,
            transform_entries=prepare_entries,
            attempt_observer=observe,
            codec=codec)

    def call(retries):
        if two_step:
            return call_two_step(retries)
        return call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, params,
            log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks}",
            max_retries=retries,
            validate_entries=validate_entries,
            transform_entries=prepare_entries,
            attempt_observer=observe,
            codec=codec,
            retry_decider=(
                (lambda quality, attempt_number: get_chunk_retry_action(
                    quality, attempt_number, allow_early_split=True))
                if allow_early_split and retries else None),
            near_miss_sink=near_miss_sink,
        )

    entries = call(max_retries)
    # One bonus attempt when the model came very close on its last try -
    # diagnosed live (2026-07-19): a chunk hit 86% recall on its final
    # attempt (one attempt away from the 90% pass threshold), then the
    # retry budget was already exhausted. See _is_near_miss_recall.
    # Two properties are deliberate, not oversights: this call passes no
    # retry_feedback (a fresh call_llm_for_entries, same as the first
    # attempt) - fresh samples measured 3/3 where feedback-looped retries
    # looped instead; and it can never trigger an early split, since
    # retry_decider is only wired up when `retries` is truthy above, and
    # this call always passes max_retries=0.
    if (not entries and local_attempts and not _has_extra_text(last_findings)
            and _is_near_miss_recall(local_attempts[-1].get("quality_metrics"))):
        print(f"  CHUNK {chunk_num}/{total_chunks} near-miss on final attempt; "
              "granting one bonus retry")
        entries = call(0)
    return entries


def split_failed_chunk(chunk, minimum_chars=400):
    """Split near the midpoint at a natural boundary, or return [] if unsafe."""
    if len(chunk) < minimum_chars * 2:
        return []
    candidates = [match.end() for match in re.finditer(r"\n\s*\n", chunk)]
    if not candidates:
        candidates = [match.end() for match in re.finditer(r"(?<=[.!?])\s+", chunk)]
    valid = [offset for offset in candidates
             if offset >= minimum_chars and len(chunk) - offset >= minimum_chars]
    if not valid:
        return []
    offset = min(valid, key=lambda value: abs(value - len(chunk) / 2))
    return [chunk[:offset].strip(), chunk[offset:].strip()]


def process_chunk_adaptively(client, model_name, chunk, chunk_num, total_chunks,
                             params, previous_entries=None, attempt_observer=None,
                             near_miss_out=None):
    """Try a full chunk, then a bounded natural-boundary split on exhaustion.

    Each split half gets its own independent retry budget. Measured on real
    production failures: a single attempt on this class of content has roughly
    a 40-60% failure rate even at tuned sampling params (the model occasionally
    "stops" a few lines into a chunk despite the source having much more left),
    so one half failing is not rare and is not evidence the other half will
    fail too. Earlier code returned as soon as the first half failed without
    ever attempting the second half, which meant a single unlucky sample on
    part 1 could silently forfeit the model's independent, often-good chance
    on part 2 -- and since the caller treats any empty result as fatal for the
    whole book (checkpoint/resume requires a gapless accepted-chunk prefix,
    Rule 9), that one unlucky sample cost the rest of the book's chunks too.

    Splitting recurses: a part that itself exhausts its retry budget is split
    again rather than given up on. Diagnosed live (2026-07-19): a chunk failed
    identically across 3 independent full-book runs, oscillating between
    near-perfect (89-93% recall) and near-total collapse (1-11%) on otherwise
    identical retries -- not content-driven (the source text is unremarkable),
    so a smaller target has a real independent chance the original size didn't
    get. `split_failed_chunk`'s own minimum_chars floor (refuses to split
    below 800 chars) already bounds the recursion depth, so no new depth
    limit is needed here.
    """
    # Captures the best full-chunk trigram-only near-miss (see
    # is_trigram_only_near_miss). Only accepted below if BOTH the full-chunk
    # retries and the adaptive split fail, so it never changes a chunk that
    # recovers by any means (Rule 9): a chunk that passes at 0.90 - full retry
    # or split - always takes a success return before the fallback is reached.
    near_miss = []
    entries = process_chunk(client, model_name, chunk, chunk_num, total_chunks,
                            params, previous_entries=previous_entries,
                            allow_early_split=True, near_miss_sink=near_miss,
                            attempt_observer=(
                                (lambda attempt: record_attempt_context(
                                    attempt_observer, attempt, "full"))
                                if attempt_observer else None))
    if entries:
        return entries, False
    parts = split_failed_chunk(chunk)
    if not parts:
        _report_near_miss(near_miss, near_miss_out)
        return _accept_near_miss(near_miss, chunk_num, total_chunks), False
    print(f"  Adaptive split: chunk {chunk_num}/{total_chunks} -> "
          f"{len(parts[0])} + {len(parts[1])} chars")
    combined = []
    any_part_failed = False
    part_results = []
    for part_number, part in enumerate(parts, 1):
        context_entries = list(previous_entries or []) + combined
        part_near_miss = []
        part_entries, _ = process_chunk_adaptively(
            client, model_name, part, chunk_num, total_chunks, params,
            near_miss_out=part_near_miss,
            previous_entries=context_entries,
            attempt_observer=(
                (lambda attempt, part_number=part_number: record_attempt_context(
                    attempt_observer, attempt, "split", part_number))
                if attempt_observer else None))
        part_results.append((part_entries, part_near_miss))
        if not part_entries:
            print(f"  Adaptive split part {part_number}/{len(parts)} failed"
                  + (" (a trigram-only near-miss was kept)" if part_near_miss else ""))
            any_part_failed = True
            continue
        combined.extend(part_entries)
    if any_part_failed:
        # A PART THAT NEARLY SUCCEEDED USED TO BE THROWN AWAY. seriesb06 failed
        # five times on chunk 27 this way: the full chunk never produced a
        # trigram-only near-miss (its recall was below 0.90 too, so two codes
        # fired), the split produced one part at 0.8868 - a clean trigram-only
        # near-miss over the 0.82 floor - and the sibling part failed outright,
        # which discarded it and forfeited the whole book.
        #
        # Rebuild the chunk from whatever each part managed, using a part's
        # near-miss entries where it has them, and judge the RESULT against the
        # full chunk. The 0.90 gate stays authoritative: this is accepted only
        # if the recombined text is itself a trigram-only near-miss, the same
        # test used a few lines below for the all-parts-succeeded case. Still
        # exhaustion-only, and a chunk that recovers by any other means has
        # already returned above (Rule 9).
        salvaged, used_near_miss = [], False
        for part_entries, part_near_miss in part_results:
            if part_entries:
                salvaged.extend(part_entries)
            elif part_near_miss:
                salvaged.extend(part_near_miss)
                used_near_miss = True
            else:
                salvaged = []
                break
        if salvaged and used_near_miss:
            salvaged_quality = validate_chunk_quality(chunk, salvaged, literal_source_preserving=params.literal_source_preserving)
            # PASSING IS THE BEST CASE, not a disqualification. An earlier
            # version asked only is_trigram_only_near_miss, which requires
            # `not passed` - so a rebuild that cleared 0.90 outright was thrown
            # away while a worse one was kept. Accept either, and nothing below.
            if (salvaged_quality["passed"]
                    or is_trigram_only_near_miss(salvaged_quality)):
                print(f"  CHUNK {chunk_num}/{total_chunks} rebuilt from split "
                      f"parts including a trigram-only near-miss "
                      f"({'passes 0.90' if salvaged_quality['passed'] else 'near-miss'}, "
                      f"ordered_trigram_recall="
                      f"{salvaged_quality['metrics']['ordered_trigram_recall']})")
                return salvaged, True
        _report_near_miss(near_miss, near_miss_out)
        return _accept_near_miss(near_miss, chunk_num, total_chunks), True
    combined_quality = validate_chunk_quality(chunk, combined, literal_source_preserving=params.literal_source_preserving)
    if not combined_quality["passed"]:
        # The recombined halves clear the 0.90 gate for most split recoveries.
        # When they instead land as a whole-chunk trigram-only near-miss - the
        # case where the model only reaches near-complete quality on the smaller
        # split targets, never on the full chunk (e.g. real books whose sole
        # near-miss telemetry is in the split phase) - accept it here rather than
        # forfeiting the whole book. Still exhaustion-only and zero blast radius:
        # a combined result that passes 0.90 takes the success return below
        # unchanged, so no already-accepted chunk is affected.
        if is_trigram_only_near_miss(combined_quality):
            print(f"  Adaptive split recombination accepted as trigram-only near-miss "
                  f"(ordered_trigram_recall="
                  f"{combined_quality['metrics']['ordered_trigram_recall']})")
            return combined, True
        print("  Adaptive split recombination failed original-chunk validation")
        return _accept_near_miss(near_miss, chunk_num, total_chunks), True
    return combined, True


def _report_near_miss(near_miss, near_miss_out):
    """Hand a failing call's captured near-miss entries back to its caller.

    A split part that reaches a trigram-only near-miss still returns [] - it did
    not clear the 0.90 gate - but the parent may be able to rebuild the whole
    chunk from it. Without this the material is simply lost, which is how
    seriesb06 forfeited a book five times over a chunk one of whose halves was
    at 0.8868.
    """
    if near_miss_out is None or not near_miss:
        return
    near_miss_out[:] = list(near_miss[0][0])


def _accept_near_miss(near_miss, chunk_num, total_chunks):
    """Return a captured full-chunk trigram-only near-miss's entries as a last
    resort after full retries and adaptive split are both exhausted, else [].

    This is the ONLY place the near-miss is accepted, and only on failure-return
    paths, so a chunk that recovers by any means never reaches it (zero change
    to already-accepted chunks). The caller's post-return gate re-checks the
    same is_trigram_only_near_miss condition before committing the chunk.
    """
    if not near_miss:
        return []
    entries, quality = near_miss[0]
    print(f"  CHUNK {chunk_num}/{total_chunks} accepted as trigram-only near-miss "
          f"after full exhaustion (ordered_trigram_recall="
          f"{quality['metrics']['ordered_trigram_recall']})")
    return entries

def main():
    parser = argparse.ArgumentParser(description="Generate annotated script from a book file.")
    parser.add_argument("input_file", help="Path to the input text/epub file")
    parser.add_argument("--literal-source-preserving", action="store_true",
                        help="Require ordered literal source words; defer speech expansions to speech preparation.")
    parser.add_argument("--output", default=None, help="Output JSON path (default: ../annotated_script.json)")
    parser.add_argument("--model", default=None, help="Generation model for this run; config.json is unchanged.")
    parser.add_argument("--strip-front-matter", action=argparse.BooleanOptionalAction, default=True,
                         help="Strip known non-narrative compiler front matter (translator's "
                              "note / table of contents) before generation")
    parser.add_argument("--chunk-size", type=int, default=None,
                         help="Override generation.chunk_size (chars per LLM call) for this "
                              "run only, without editing config.json. Smaller chunks shorten "
                              "each call's output. The chunk size is part of the generation "
                              "fingerprint, so a different value starts a fresh checkpoint.")
    parser.add_argument("--output-format", choices=("json", "lines", "two_step"),
                        default="json",
                        help="wire format the model is asked to emit. 'lines' "
                             "uses SPEAKER|INSTRUCT|TEXT, which measured ~25%% "
                             "fewer output tokens than the JSON the model "
                             "actually emits, on 100,776 real entries. The "
                             "RULES half of the prompt is identical either way; "
                             "only the format spec is rewritten. It is part of "
                             "the generation fingerprint, so switching starts a "
                             "fresh checkpoint.")
    parser.add_argument("--narrator", default=None,
                        help="Name of the first-person narrator, if the book "
                             "has one. Measured on PDNC gold: telling the model "
                             "who narrates took attribution from 61.7%% to 79.4%% "
                             "over 720 rows (pdnc_narrator_prior__clean-3book.json), "
                             "and production has never passed it.")
    args = parser.parse_args()

    input_file_path = args.input_file
    input_name = get_safe_file_name(input_file_path)
    print(f"Processing book from: {input_name}")

    if not os.path.exists(input_file_path):
        print(f"Error: Input file not found: {input_name}")
        sys.exit(1)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    output_path = args.output or os.path.join(data_dir, "annotated_script.json")
    try:
        validate_generation_output_path(input_file_path, output_path)
    except ValueError as exc:
        parser.error(str(exc))

    from book_state_transaction import get_book_operation_token
    active_token = get_book_operation_token(data_dir) if is_active_script_output(data_dir, output_path) else None
    book_content, input_sha256 = get_generation_input(input_file_path)

    book_content, preprocessing = get_preprocessed_source(
        book_content, strip_front_matter=args.strip_front_matter)
    source_normalizations = preprocessing["source_normalizations"]
    if source_normalizations:
        print(f"Normalized {len(source_normalizations)} known source corruption(s) in memory; "
              "the upload was not modified.")
    front_matter_removed = preprocessing["front_matter_removed"]
    # Publisher colophon: copyright page, ISBN/CIP block, imprint lines. The
    # three-pass path has always stripped this; the single-pass path did not,
    # so a published book's chunk 1 was its legal notice. The model has no way
    # to turn "This book is a work of fiction. Names, characters..." into
    # annotated dialogue, and the coverage gate then failed the chunk for not
    # reproducing it - setcx18 retried chunk 1 eight times before this.
    publisher_matter = preprocessing["publisher_matter"]
    if publisher_matter["front_paragraphs"] or publisher_matter["back_paragraphs"]:
        print(f"Stripped publisher matter: "
              f"{publisher_matter['front_paragraphs']} paragraph(s) from the "
              f"front, {publisher_matter['back_paragraphs']} from the back")
    if front_matter_removed:
        print(f"Stripped {front_matter_removed['removed_chars']} characters of known "
              "front matter (translator's note / table of contents) before generation")
    # PREFLIGHT. Name every known damage class before spending GPU time.
    #
    # Damage in a source file otherwise surfaces as a generation failure
    # twenty minutes in, and reads like a model problem. Daisy Miller died at
    # chunk 2 of 22 because its apostrophes had been stripped - "She s got to
    # give me some candy" - and 17 of the 28 public-domain novels carry the
    # same damage. setcx18 needed five separate fixes before it would generate
    # at all. None of that was visible when the user picked the file.
    preflight = preflight_source(book_content)
    for line in preflight["messages"]:
        print(line)
    book_content = preflight["text"]

    source_unicode = audit_unicode_text(book_content)
    print(f"Source scripts: {', '.join(source_unicode['scripts']) or 'none'}; "
          f"NFC normalized: {source_unicode['is_nfc']}")
    # Unsafe control characters stay a hard refusal: they are never legitimate
    # prose and can break downstream parsing.
    if source_unicode["unsafe_controls"]:
        print("Error: source contains unsafe control characters; "
              f"details={source_unicode}")
        sys.exit(1)
    # Replacement characters are graded rather than absolute. A file decoded
    # with the wrong codec loses every non-ASCII character, and setcx18 - one
    # of the four gold-annotated books - was excluded from every measurement
    # because of 6,662 of them, 1.40% of the file. Deterministic repair brings
    # that to 0.26%, and the remainder is genuinely ambiguous: accented
    # letters, ellipses and dashes that no rule and no model resolved reliably.
    #
    # Refusing at any count meant a repaired book was as unusable as a corrupt
    # one. The threshold sits between the two, so it still refuses the raw file
    # and now accepts the repaired one. It is not a claim that stray
    # replacement characters are harmless - `verbalize_symbols` drops them at
    # the TTS boundary (goal 5.1), so they never reach the engine either way.
    replacement_count = source_unicode["replacement_character_count"]
    replacement_share = replacement_count / max(1, len(book_content))
    if not replacement_load_is_acceptable(replacement_count, len(book_content)):
        print(f"Error: source is {replacement_share:.2%} replacement "
              f"characters ({replacement_count}), above the "
              f"{MAX_REPLACEMENT_SHARE:.2%} limit.")
        print(replacement_repair_hint())
        sys.exit(1)
    if replacement_count:
        print(f"WARNING: source carries {replacement_count} replacement "
              f"characters ({replacement_share:.3%}), under the "
              f"{MAX_REPLACEMENT_SHARE:.2%} limit. These are positions where "
              "the original character is unrecoverable; they are dropped "
              "before synthesis, so affected words will be missing a letter "
              "or mark in the audio.")

    print(f"Read {len(book_content)} characters")

    # Load LLM config
    config_path = get_app_config_path(data_dir, root, app_dir)
    if not os.path.exists(config_path):
        print("Warning: config.json not found. Using defaults.")
    try:
        config = get_generation_config(load_app_config(config_path), args.model)
    except ValueError as exc:
        parser.error(str(exc))

    llm_config = get_active_llm_config(config)
    base_url = llm_config.get("base_url", "http://localhost:11434/v1")
    api_key = llm_config.get("api_key", "local")
    model_name = llm_config["model_name"]
    llm_mode = config.get("llm_mode", "local")

    # The attribution adapter measured +9.8 cross-book and +14.6 through the
    # served path, but a server started WITHOUT it answers happily at base
    # quality and nothing fails. Say so at startup rather than discovering it
    # in the numbers weeks later - the seed bug was exactly this shape.
    try:
        from attribution_adapter import check_adapter, describe
        ok, detail = check_adapter(config, base_url)
        print(f"LLM adapter: {describe(config)}")
        if not ok:
            print(f"WARNING: {detail}", flush=True)
    except AdapterError:
        raise
    except Exception as exc:                            # noqa: BLE001
        print(f"WARNING: adapter check failed: {str(exc)[:160]}", flush=True)

    # Load custom prompts or use defaults
    prompts_config = config.get("prompts") or {}
    system_prompt = prompts_config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    user_prompt_template = prompts_config.get("user_prompt") or DEFAULT_USER_PROMPT
    if args.literal_source_preserving:
        from literal_prompts import ANNOTATION_SYSTEM, ANNOTATION_USER
        system_prompt, user_prompt_template = ANNOTATION_SYSTEM, ANNOTATION_USER

    # WHO IS NARRATING. On two weak first-person PDNC books this took
    # attribution from 61.7% to 79.4% over 720 gold rows, and generation has
    # never passed it - the helper existed, nothing called it. It matters most
    # for exactly the failure seen on seriesa18: a first-person book where the
    # narrator also speaks aloud, and 70% of dialogue stayed with NARRATOR.
    #
    # The name is checked against the book before it is used. A narrator who
    # never appears in their own book is a typo or the wrong book, and seeding
    # the roster from it would teach the model a character that is not there.
    narrator = args.narrator or (config.get("book") or {}).get("narrator")
    if narrator:
        try:
            narrator = get_valid_narrator_name(narrator)
        except ValueError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if not is_narrator_attested(narrator, book_content):
            print(f"Error: '{narrator}' does not appear in this book often "
                  f"enough to be its narrator; check the name.")
            sys.exit(1)
        system_prompt = add_first_person_awareness(
            add_narrator_prior(system_prompt, narrator))
        print(f"First-person narrator: {narrator}")

    # Load generation settings
    generation_config = config.get("generation") or {}
    configured_chunk_size = generation_config.get("chunk_size", 3000)
    try:
        chunk_size = get_valid_chunk_size(configured_chunk_size, args.chunk_size)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    if args.chunk_size is not None:
        print(f"Chunk size overridden via --chunk-size: {configured_chunk_size} -> {chunk_size}")
    max_tokens = generation_config.get("max_tokens", 4096)
    temperature = generation_config.get("temperature", 0.6)
    top_p = generation_config.get("top_p", 0.8)
    # Default to None (not 0) so an unconfigured sampler is omitted from the
    # request, while an explicit 0 is preserved and sent through.
    top_k = generation_config.get("top_k")
    min_p = generation_config.get("min_p")
    presence_penalty = generation_config.get("presence_penalty", 0.0)
    banned_tokens = generation_config.get("banned_tokens", [])

    print(f"Connecting to: {base_url}")
    print(f"Using model: {model_name}")
    print(f"Chunk size: {chunk_size} chars, Max tokens: {max_tokens}")
    if banned_tokens:
        print(f"Banned tokens: {banned_tokens}")

    # Self-heal a stale/misconfigured local or remote LM Studio before making
    # any calls, mirroring review_script.py/find_nicknames.py. This file has
    # no VRAM watchdog or concurrency wave processing of its own (chunks are
    # processed strictly sequentially), so only the self-heal call applies
    # here - is_remote/lm_status aren't needed for anything else in this file.
    _, lm_status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
        authorization=get_effective_authorization(llm_config), llm_config=llm_config)
    print(heal_msg)

    # Create OpenAI client with custom base URL
    #
    # A TIMEOUT, BECAUSE WITHOUT ONE A STALLED SERVER STOPS THE WORLD. This
    # call had none while core._make_llm_client defaults to 60s - two ways to
    # build the same client, disagreeing (Rule 15). On 2026-08-18 the
    # unseen_books run held the GPU for two hours having used two SECONDS of
    # CPU: one request never came back, nothing timed out, and the job sat
    # sleeping while the queue behind it waited and the deadline passed.
    #
    # 600s rather than core's 60s: a generation batch legitimately takes
    # minutes on a 14B model, and a timeout shorter than the work turns a slow
    # request into a failed one. What matters is that SOME finite number
    # exists, so a dead request becomes an error the retry loop can see rather
    # than a silent hang.
    client = make_run_client(config, llm_config, llm_timeout_seconds())

    # Split into chunks at natural boundaries
    chunks = split_into_chunks(book_content, max_size=chunk_size)
    total_chunks = len(chunks)

    print(f"Split into {total_chunks} chunks at paragraph/sentence boundaries")
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config, lm_status.get("context_length"))
    request_preflight = build_book_request_preflight(
        chunks, system_prompt, user_prompt_template, max_tokens,
        limits["context_length"], lm_status.get("parallel"))
    print(f"Request preflight: worst={request_preflight['worst_predicted_tokens']} tokens, "
          f"p95={request_preflight['p95_predicted_tokens']}, "
          f"per-slot={request_preflight['per_slot_context']}, "
          f"fits={request_preflight['predicted_fits']}; "
          "unknown future roster/tail context is checked on each actual request")

    response_log = os.path.relpath(get_response_log_path("llm_responses.log"), data_dir)

    all_entries = []
    chunk_times = []
    start_time = time.monotonic()

    # Sampling/prompt settings are constant across chunks - build once.
    if args.output_format == "two_step":
        print("Output format: two_step (annotate freeform, then serialise)")
    if args.output_format == "lines":
        from response_codecs import build_line_format_prompt
        # Raises rather than half-converting: an arm still told to emit JSON
        # while being parsed as lines would record a format failure that is
        # really a harness bug.
        system_prompt = build_line_format_prompt(system_prompt)
        print("Output format: lines (SPEAKER|INSTRUCT|TEXT)")

    gen_params = LLMGenParams(
        literal_source_preserving=args.literal_source_preserving,
        task_max_tokens=max_tokens, task_hard_max_tokens=LLMGenParams.hard_max_tokens,
        max_input_tokens=limits["max_input_tokens"],
        hard_max_tokens=limits["max_output_tokens"] or LLMGenParams.hard_max_tokens,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        banned_tokens=banned_tokens,
        context_length=limits["context_length"],
        output_format=args.output_format,
        provider_extra_body=(get_provider_extra_body(llm_config) or llm_config.get("provider_extra_body")),
        structured_output=llm_config.get("structured_output", "auto"),
        api_retry_limit=llm_config.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm_config),
        on_api_exhaustion=llm_config.get("on_api_exhaustion", "fail"),
    )

    fingerprint = get_generation_fingerprint(
        book_content, chunks, model_name, base_url, gen_params, chunk_size)
    initial_binding = get_run_model_binding(client, model_name)
    if initial_binding["failover_model"] is not None:
        fingerprint["model_binding"] = initial_binding
    accepted_chunks = load_generation_checkpoint(output_path, fingerprint)
    checkpoint_writer = GenerationCheckpointShards(get_generation_checkpoint_path(output_path), fingerprint)
    if accepted_chunks:
        print(f"Resuming from generation checkpoint: {len(accepted_chunks)}/{total_chunks} validated chunks.")
        all_entries = [entry for item in accepted_chunks for entry in item["entries"]]

    context_speakers = {}

    def apply_context_entries(entries):
        for entry in entries:
            speaker = entry.get("speaker")
            if speaker:
                context_speakers.setdefault(speaker, entry)

    apply_context_entries(all_entries)

    resumed_binding = {"failover_used": any(
        item.get("model_binding", {}).get("failover_used") is True
        for item in accepted_chunks)}

    for i, chunk in enumerate(chunks, 1):
        if i <= len(accepted_chunks):
            continue
        print(f"Processing chunk {i}/{total_chunks} ({len(chunk)} chars)...")

        chunk_start = time.monotonic()
        previous = None
        if all_entries:
            # Keep first-seen identity order and the exact three-entry tail.
            previous = (all_entries if len(all_entries) <= 3 else
                        list(context_speakers.values()) + all_entries[-3:])
        chunk_attempts = []
        entries, adaptively_split = process_chunk_adaptively(
            client, model_name, chunk, i, total_chunks, gen_params,
            previous_entries=previous,
            attempt_observer=chunk_attempts.append,
        )
        chunk_elapsed = time.monotonic() - chunk_start
        chunk_times.append(chunk_elapsed)

        if not entries:
            save_generation_quality_manifest(output_path, build_generation_quality_manifest(
                "failed", fingerprint, accepted_chunks, source_normalizations,
                total_chunks=total_chunks, failed_chunk=i,
                failure="chunk_failed_after_retries", response_log=response_log,
                model_name=model_name,
                model_binding=get_run_model_binding(client, model_name, resumed_binding),
                failed_chunk_attempts=chunk_attempts))
            print(f"Error: chunk {i}/{total_chunks} failed validation after retries; "
                  "preserving existing output and validated checkpoint")
            sys.exit(1)

        quality = validate_chunk_quality(chunk, entries, literal_source_preserving=gen_params.literal_source_preserving)
        # process_chunk_adaptively only ever returns entries that either pass the
        # 0.90 gate or are an exhaustion-time trigram-only near-miss. Re-check the
        # same condition here (Rule 15) before committing: a hard failure still
        # aborts the book, a near-miss is accepted and flagged for telemetry.
        near_miss_accepted = not quality["passed"] and is_trigram_only_near_miss(quality)
        if not quality["passed"] and not near_miss_accepted:
            save_generation_quality_manifest(output_path, build_generation_quality_manifest(
                "failed", fingerprint, accepted_chunks, source_normalizations,
                total_chunks=total_chunks, failed_chunk=i,
                failure="post_return_validation_failed", failed_quality=quality,
                model_name=model_name,
                model_binding=get_run_model_binding(client, model_name, resumed_binding),
                response_log=response_log))
            print(f"Error: chunk {i}/{total_chunks} failed post-return validation; "
                  "preserving existing output and validated checkpoint")
            sys.exit(1)
        if near_miss_accepted:
            print(f"  Chunk {i}/{total_chunks} accepted as trigram-only near-miss "
                  f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
        all_entries.extend(entries)
        apply_context_entries(entries)
        accepted_chunks.append({
            "chunk_number": i,
            "source_sha256": fingerprint["chunk_sha256"][i - 1],
            "entries": entries,
            "quality": quality,
            "adaptively_split": adaptively_split,
            "near_miss_accepted": near_miss_accepted,
            "attempts": chunk_attempts,
            "model_binding": get_run_model_binding(client, model_name, resumed_binding),
        })
        save_generation_checkpoint(output_path, fingerprint, accepted_chunks, writer=checkpoint_writer)
        print(f"  Got {len(entries)} entries (chunk took {chunk_elapsed:.0f}s)")

        remaining = total_chunks - i
        if remaining > 0:
            avg = sum(chunk_times) / len(chunk_times)
            eta_sec = avg * remaining
            if eta_sec < 60:
                eta_str = f"{eta_sec:.0f}s"
            elif eta_sec < 3600:
                eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
            else:
                eta_str = f"{int(eta_sec // 3600)}h {int((eta_sec % 3600) // 60)}m"
            elapsed_total = time.monotonic() - start_time
            print(f"  ETA: ~{eta_str} remaining ({remaining} chunk(s) left, avg {avg:.0f}s/chunk, {elapsed_total:.0f}s elapsed)")

    if not all_entries:
        print("Error: No script entries generated")
        sys.exit(1)

    final_repair = build_final_generation_repair(all_entries, book_content)
    if not final_repair["unresolved"]:
        all_entries = final_repair["entries"]
    try:
        dialogue = apply_dialogue_map(all_entries, book_content)
        all_entries = dialogue["entries"]
        if dialogue["convention"]:
            print(f"Dialogue map: {dialogue['convention']}, "
                  f"{dialogue['spoken']} spoken lines, "
                  f"{dialogue['located']}/{len(all_entries)} entries located in the source")
            if dialogue["speaker_changes"]:
                print(f"Printed speaker labels: corrected "
                      f"{len(dialogue['speaker_changes'])} entries from the source")
            if dialogue["narration_changes"]:
                print(f"Source narration: {len(dialogue['narration_changes'])} entries "
                      "had a character speaker and were set to NARRATOR")
        else:
            print("Dialogue map: no convention detected; entries left unmarked")
    except Exception as exc:                              # noqa: BLE001
        print(f"WARNING: dialogue map failed, entries left unmarked: {str(exc)[:160]}")
    whole_quality = validate_chunk_quality(book_content, all_entries, literal_source_preserving=gen_params.literal_source_preserving)
    preflight = audit_script(all_entries, book_content, is_generic_speaker)
    identity_review = stabilize_speaker_identities(all_entries)["review"]
    final_manifest = build_generation_quality_manifest(
        "verified" if passes_final_generation_gate(
            whole_quality, preflight, final_repair["unresolved"]) else "failed",
        fingerprint, accepted_chunks, source_normalizations,
        total_chunks=total_chunks, response_log=response_log,
        model_name=model_name,
        model_binding=get_run_model_binding(client, model_name, resumed_binding),
        source_unicode=source_unicode,
        request_preflight=request_preflight,
        whole_book_quality=whole_quality,
        preflight=preflight,
        final_repairs={"changes": final_repair["changes"],
                       "unresolved": final_repair["unresolved"]},
        speaker_identity_review=identity_review,
        speaker_consistency=build_speaker_consistency_report(
            all_entries, identity_review),
    )
    save_generation_quality_manifest(output_path, final_manifest)
    if final_manifest["status"] != "verified":
        print("Error: final whole-book quality gate failed; preserving existing output and checkpoint")
        sys.exit(1)

    if gen_params.literal_source_preserving:
        from literal_policy import bind_literal_policy
        all_entries = bind_literal_policy(book_content, all_entries,
            input_sha256=input_sha256, strip_front_matter=args.strip_front_matter)
        final_manifest["literal_source_policy"] = all_entries[0]["_literal_source_policy"]
    publish_completed_generation(output_path, all_entries, final_manifest,
                                 input_file_path, input_sha256, data_dir=data_dir, expected_token=active_token)
    clear_generation_checkpoint(output_path)

    # Summary (check both "speaker" and "type" fields)
    speakers = set(entry.get("speaker") or entry.get("type") or "UNKNOWN" for entry in all_entries)
    print(f"\nGenerated {len(all_entries)} script entries")
    print(f"Speakers found: {', '.join(sorted(speakers))}")
    print(f"Output saved to: {get_safe_file_name(output_path)}")


if __name__ == '__main__':
    main()
