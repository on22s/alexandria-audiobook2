if __name__ == '__main__':
    import os as _startup_os
    import sys as _startup_sys
    from pathlib import Path as _StartupPath
    from typing import Any as _StartupAny
    from utils import get_runtime_data_dir as _startup_data_dir
    from review_startup import ReviewStartupTrace, CURRENT as _STARTUP_CURRENT, ENV_ID, ENV_PATH
    from diagnostics import get_safe_traceback as _startup_traceback
    _startup_path = _startup_os.environ.get(ENV_PATH) or str(_StartupPath(_startup_data_dir(str(_StartupPath(__file__).resolve().parent.parent))) / 'logs' / 'api' / 'review-startup.log')
    _startup_trace = ReviewStartupTrace(_startup_path, _startup_os.environ.get(ENV_ID))
    _startup_current: _StartupAny = _STARTUP_CURRENT
    _startup_current.set(_startup_trace)
    _startup_trace.event('cli_imports_started')
    def _startup_exception(kind, error, traceback):
        _startup_trace.event('cli_failed', error=error)
        # The task log gets file names, not the folders above them (#2869).
        _startup_sys.stderr.write(_startup_traceback(error))
    _startup_sys.excepthook = _startup_exception

import os
from core import llm_timeout_seconds, is_llm_on_this_gpu, get_review_accounting_warning
import sys
import json
import re
import time
import difflib
import copy
import subprocess
import argparse
import threading
from dataclasses import replace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from config_settings import load_app_config, get_review_labels_only, get_llm_retry_delay_settings
from llm_provider import (
    make_run_client,
    get_run_model_binding,
    get_run_fingerprint_identity,
    get_effective_authorization,
)
from completed_review_receipt import (
    get_review_sidecar_identity,
    read_validated_completed_review,
    get_review_receipt_path,
    save_completed_review_receipt,
    remove_completed_review_receipt,
    REVIEW_SUMMARY_FIELDS,
    read_durable_review_fact,
    build_review_fact,
    save_durable_review_fact,
    invalidate_flat_review_receipt,
)
from llm_bench import ensure_cached_or_benchmarked_concurrency
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    PROMPT_LANGUAGE_MODES,
    append_review_pack,
    get_language_pack_fingerprint,
    is_default,
    resolve_active_language_pack,
    validate_prompt_language_mode,
)
from review_prompts import (
    REVIEW_SYSTEM_PROMPT,
    REVIEW_USER_PROMPT,
    REVIEW_TEMPLATE_FIELDS,
    validate_active_review_user_prompt,
)
from generate_script import LLMGenParams, call_llm_for_entries, print_pronunciation_rule_losses
from literal_policy import get_literal_policy, ensure_literal_narration, retain_literal_policy
from lmstudio_settings import (
    ensure_ideal_settings,
    get_active_llm_config,
    get_current_status,
)
from generation_checkpoint_deltas import (
    GenerationCheckpointDeltas,
    load_generation_checkpoint_document,
)
from utils import (
    file_lock,
    atomic_json_write,
    run_rocm_smi_json,
    get_runtime_data_dir,
    get_app_config_path,
)
from speaker_identity import (
    is_speaker_merge_allowed,
    get_resolved_speaker_merge_map,
)
from review_startup import (
    ensure_stdout_prints_all_text,
    event as startup_event,
    bind_current as bind_startup_trace,
    record_failure,
    record_run_info,
    record_run_refusal,
    bind_run_context,
    get_provider_mode,
    get_safe_model_name,
    get_safe_file_name,
)
from diagnostics import (
    get_redacted_credentials,
    get_safe_error,
    get_shareable_text,
)
from bracket_roles import SYSTEM_SPEAKER, is_bracket_system_row
from sara_pov_context import get_pov_windows, get_review_pov_rule, get_saved_row_narrators

from cliff_review_source_order import (
    MAX_REVIEW_JSON_DEPTH,
    MAX_REVIEW_SAVED_SOURCE_HOPS,
    REVIEW_ANNOTATION_SCHEMA,
    REVIEW_ATTRIBUTION_RULE,
    REVIEW_CLASSIC_RESPONSE_RULE,
    REVIEW_LABEL_SYSTEM,
    REVIEW_PARTIAL_EVENT,
    REVIEW_SPEAKER_FIELDS,
    ReviewSourceContradiction,
    _checkpoint_path,
    _entries_fingerprint,
    _loads_bounded_json,
    apply_review_annotations,
    ensure_reused_review_output_key_order,
    ensure_review_not_cancelled,
    get_review_annotations,
    get_review_bracket_role_bound_entry,
    get_review_field_report,
    get_review_label_binding,
    get_review_labelled_entries,
    get_review_prompt_entry,
    get_review_response_contract,
    get_review_rows_bound_to_source_order,
    get_review_rows_in_templates_order,
    get_review_scope_coverage,
    get_review_source_binding,
    get_review_source_entries,
    get_review_source_narration,
    get_review_source_order_templates,
    get_review_source_snapshot,
    get_review_source_text,
    get_review_speaker_bound_entry,
    get_review_text_identity,
    get_typed_metadata,
    is_review_recorded_path,
    is_review_same_file,
    normalize_text,
    verify_review_source_spans,
)
from cliff_review_checkpoint import (
    CONTEXT_CHAR_MAX,
    CONTEXT_ENTRY_MAX,
    CONTEXT_MODE_CHARS,
    CONTEXT_MODE_ENTRIES,
    DEFAULT_CONTEXT_CHARS,
    DEFAULT_CONTEXT_ENTRIES,
    MAX_REVIEW_SCRIPT_BYTES,
    REVIEW_BRACKET_ROLE_RULE,
    REVIEW_EDIT_COUNTERS,
    ReviewResumeMisaligned,
    _has_bracket_role_entries,
    _load_resume_state,
    _read_review_script_bytes,
    are_review_checkpoint_coordinates_valid,
    clear_checkpoint,
    get_coherent_output_snapshot,
    get_completed_review_fingerprint,
    get_legacy_review_fingerprint,
    get_locked_sidecar_identity,
    get_published_companion_identity,
    get_reusable_review_completion,
    get_review_batching,
    get_review_checkpoint_accounting,
    get_review_companion_identity,
    get_review_context_from_args,
    get_review_remaining_windows,
    get_review_resume_source_offsets,
    get_review_runtime_accounting,
    get_review_settings_fingerprint,
    get_saved_review_accounting,
    get_verified_checkpoint,
    get_verified_retry_position,
    is_review_checkpoint_evidence_valid,
    load_checkpoint,
    publish_standalone_review,
    save_checkpoint,
)
from cliff_speaker_dedupe import (
    DedupeResult,
    _is_voice_usable,
    _remap_voice_config,
    _remapped_voice_config,
    dedupe_speakers,
)

__all__ = (
    "CONTEXT_CHAR_MAX",
    "CONTEXT_ENTRY_MAX",
    "CONTEXT_MODE_CHARS",
    "CONTEXT_MODE_ENTRIES",
    "DEFAULT_CONTEXT_CHARS",
    "DEFAULT_CONTEXT_ENTRIES",
    "DedupeResult",
    "MAX_REVIEW_JSON_DEPTH",
    "MAX_REVIEW_SAVED_SOURCE_HOPS",
    "MAX_REVIEW_SCRIPT_BYTES",
    "RESUME_MISALIGNED_KIND",
    "REVIEW_ATTRIBUTION_RULE",
    "REVIEW_BRACKET_ROLE_RULE",
    "REVIEW_CLASSIC_RESPONSE_RULE",
    "REVIEW_EDIT_COUNTERS",
    "REVIEW_LABEL_SCHEMA",
    "REVIEW_LABEL_SYSTEM",
    "REVIEW_PARTIAL_EVENT",
    "REVIEW_SPEAKER_FIELDS",
    "REVIEW_SYSTEM_PROMPT",
    "ReviewResumeMisaligned",
    "ReviewSourceContradiction",
    "atomic_json_write",
    "check_text_loss",
    "clear_checkpoint",
    "copy",
    "dedupe_speakers",
    "diff_entries",
    "emit_review_failure",
    "ensure_reused_review_output_key_order",
    "file_lock",
    "get_coherent_output_snapshot",
    "get_completed_review_fingerprint",
    "get_failed_section",
    "get_legacy_review_fingerprint",
    "get_resolved_speaker_merge_map",
    "get_reusable_review_completion",
    "get_review_batch_status",
    "get_review_batching",
    "get_review_bracket_role_bound_entry",
    "get_review_checkpoint_accounting",
    "get_review_companion_identity",
    "get_review_context_from_args",
    "get_review_context_neighbors",
    "get_review_entry_windows",
    "get_review_failure_message",
    "get_review_field_report",
    "get_review_label_binding",
    "get_review_labelled_entries",
    "get_review_partial_label_retention",
    "get_review_remaining_windows",
    "get_review_resume_source_offsets",
    "get_review_rows_bound_to_source_order",
    "get_review_rows_in_templates_order",
    "get_review_runtime_accounting",
    "get_review_scope_coverage",
    "get_review_settings_fingerprint",
    "get_review_source_binding",
    "get_review_source_entries",
    "get_review_source_narration",
    "get_review_source_order_templates",
    "get_review_source_snapshot",
    "get_review_source_text",
    "get_review_speaker_bound_entry",
    "get_run_fingerprint_identity",
    "get_saved_review_accounting",
    "get_validated_context_setting",
    "get_verified_checkpoint",
    "get_verified_retry_position",
    "get_vram_usage",
    "is_review_checkpoint_evidence_valid",
    "is_speaker_merge_allowed",
    "json",
    "load_checkpoint",
    "load_generation_checkpoint_document",
    "main",
    "merge_consecutive_narrators",
    "normalize_text",
    "os",
    "publish_standalone_review",
    "read_validated_completed_review",
    "resolve_review_system_prompt",
    "review_batch",
    "save_checkpoint",
    "save_completed_review_receipt",
    "subprocess",
    "sys",
    "time",
    "verify_review_source_spans",
    "wait_for_vram_headroom",
)

# ── GPU VRAM watchdog ────────────────────────────────────────────────────────
# A long batch review run can grow VRAM usage (KV cache + other GPU apps) until
# the driver runs out of memory and crashes the whole display server. Before
# each batch we check headroom and pause/abort rather than let that happen.

VRAM_WARN_THRESHOLD = 0.90  # pause once VRAM usage crosses this fraction
VRAM_MAX_WAIT = 180         # seconds to wait for headroom before giving up
VRAM_POLL_INTERVAL = 15     # seconds between checks while waiting


def get_vram_usage():
    """Return (worst_used_bytes, worst_total_bytes) for the most constrained GPU.

    On multi-GPU systems, returns the card with the highest VRAM utilization ratio
    so the headroom check doesn't pass on GPU 0 while GPU 1 is saturated.
    Supports both AMD (rocm-smi) and NVIDIA (nvidia-smi) GPUs.
    """
    worst_ratio = 0.0
    worst_used = 0
    worst_total = 0
    # Inspect both backends: a machine can have AMD and NVIDIA cards.
    data = run_rocm_smi_json(["--showmeminfo", "vram"])
    if data is not None:
        for card_data in data.values():
            if not isinstance(card_data, dict):
                continue
            try:
                used = int(card_data.get("VRAM Total Used Memory (B)", 0))
                total = int(card_data.get("VRAM Total Memory (B)", 0))
                if total <= 0 or used < 0:
                    continue
                ratio = used / total
                # Track the GPU with the highest utilization ratio
                if worst_total == 0 or ratio > worst_ratio:
                    worst_ratio = ratio
                    worst_used = used
                    worst_total = total
            except (ValueError, TypeError):
                continue

    # Try NVIDIA
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                parts = line.split(',')
                if len(parts) != 2:
                    continue
                try:
                    # nvidia-smi returns values in MiB
                    used_mib = float(parts[0].strip())
                    total_mib = float(parts[1].strip())
                    used = int(used_mib * 1024 * 1024)  # Convert to bytes
                    total = int(total_mib * 1024 * 1024)
                    if total <= 0 or used < 0:
                        continue
                    ratio = used / total
                    if worst_total == 0 or ratio > worst_ratio:
                        worst_ratio = ratio
                        worst_used = used
                        worst_total = total
                except (ValueError, TypeError, OverflowError):
                    continue
    except Exception:
        pass  # nvidia-smi not available either
    
    return (worst_used, worst_total) if worst_total > 0 else None


def wait_for_vram_headroom(fail_fast=False):
    """Pause if GPU VRAM usage is above VRAM_WARN_THRESHOLD, polling until it drops
    or VRAM_MAX_WAIT elapses. Returns True if safe to proceed, False if VRAM is
    still saturated after waiting (caller should save progress and stop).

    fail_fast is for the first check of a run, before any batch: a local LLM
    server allocates its KV cache at load, so VRAM already full at that point
    is the server review is about to call and waiting cannot free it (#1114).
    Return False at once with the cause instead of a wait that cannot succeed.
    The threshold is unchanged."""
    usage = get_vram_usage()
    if usage is None:
        return True  # rocm-smi unavailable (e.g. non-AMD GPU) - don't block on it

    used, total = usage
    if used / total < VRAM_WARN_THRESHOLD:
        return True

    if fail_fast:
        print(f"  VRAM is already {used/total:.0%} full ({used/1e9:.1f}/{total/1e9:.1f} GB) "
              f"before review started - probably held by your local LLM server. "
              f"Review needs headroom below {VRAM_WARN_THRESHOLD:.0%}: load the model "
              f"with a smaller context (16k measured working on a 16 GB card) or free "
              f"VRAM, then re-run. Nothing was reviewed; the script is unchanged.")
        return False

    print(f"  WARNING: GPU VRAM at {used/total:.0%} ({used/1e9:.1f}/{total/1e9:.1f} GB) "
          f"- pausing to avoid an OOM crash...")
    waited = 0
    last_reported = 0
    while waited < VRAM_MAX_WAIT:
        ensure_review_not_cancelled()
        time.sleep(VRAM_POLL_INTERVAL)
        waited += VRAM_POLL_INTERVAL
        
        # Report progress every 30 seconds so user knows we're still waiting
        if waited - last_reported >= 30:
            print(f"  Still waiting for VRAM to drop... ({waited}s elapsed, max {VRAM_MAX_WAIT}s)")
            last_reported = waited
        
        usage = get_vram_usage()
        if usage is None:
            return True
        used, total = usage
        if used / total < VRAM_WARN_THRESHOLD:
            print(f"  VRAM back to {used/total:.0%} after {waited}s - resuming.")
            return True

    print(f"  VRAM still at {used/total:.0%} after {VRAM_MAX_WAIT}s - "
          f"stopping early to avoid a crash. Progress so far will be saved.")
    return False


def get_validated_context_setting(mode, value, default, minimum=1):
    """Return (mode, value) after validating a contextual-review context setting.

    One authority for both the single-book and batch-review routes so their
    limits cannot drift. Integers outside the mode's range are clamped, matching
    the old window_size behaviour; non-integers are rejected by Pydantic at the
    route boundary (422) before this is reached. Characters mode is used only
    when explicitly requested; every other value means entries mode.
    """
    if mode == CONTEXT_MODE_CHARS:
        limit = CONTEXT_CHAR_MAX
    else:
        mode = CONTEXT_MODE_ENTRIES
        limit = CONTEXT_ENTRY_MAX
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("context value must be an integer")
    return mode, max(minimum, min(value, limit))


def get_review_context_neighbors(entries, start, end, mode, value):
    """Return (before, after) whole-entry context neighbours for a batch.

    Entries mode is exactly the old +/- N slice. Characters mode accumulates
    whole neighbouring entries nearest-first until the next one would exceed
    the limit, counting only entry text (the same measure review_target_chars
    uses in iter_entry_windows). An entry larger than the limit on its own is
    still included as the single neighbour on that side, then accumulation
    stops - the same "an entry larger than the target goes alone" rule Step 2
    uses, rather than silently dropping the only available context. Sides are
    independent, so a big entry on one side cannot shrink the other.
    """
    if mode != CONTEXT_MODE_CHARS:
        window = max(1, int(value))
        return (entries[max(0, start - window):start],
                entries[end:min(len(entries), end + window)])
    limit = int(value)

    def pack(candidates):
        picked, used = [], 0
        for entry in candidates:
            length = len(str(entry.get("text") or "")) if isinstance(entry, dict) else 0
            if picked and used + length > limit:
                break
            picked.append(entry)
            used += length
            if used >= limit:
                break
        return picked

    before = pack(reversed(entries[:start]))
    before.reverse()
    return before, pack(entries[end:])


def get_review_entry_windows(entries, generation_config):
    """Return (start, end) pairs for each review request, in source-index space.

    Reuses the Step 2 windowing so review cannot develop a second accumulator:
    whole entries only, the next entry that would exceed the target starts a
    new window, and an entry larger than the target goes alone. The import is
    local because three_pass_generate imports normalize_text from this module.
    """
    from three_pass_generate import iter_entry_windows
    batch_size, target_chars = get_review_batching(generation_config)
    return get_pov_windows(((window[0][0], window[-1][0] + 1)
                            for window in iter_entry_windows(entries, batch_size, target_chars)), entries)


def resolve_review_system_prompt(prompts_config, *, source_text=None, cli_language=None,
                                 labels_only=False):
    """Resolve the review system prompt and optional active language-pack fingerprint.

    Custom user ``review_system_prompt`` values and labels-only mode are never modified.
    Setup saves the shipped text with every Save, so a stored copy of it is not an edit.
    """
    prompts_config = prompts_config or {}
    custom = prompts_config.get("review_system_prompt")
    mode = validate_prompt_language_mode(
        cli_language if cli_language is not None else prompts_config.get(PROMPT_LANGUAGE_KEY) or "off")
    defaults = (REVIEW_SYSTEM_PROMPT,) if REVIEW_SYSTEM_PROMPT is not None else ()
    if labels_only or mode == "off" or not is_default(custom, defaults):
        return custom or REVIEW_SYSTEM_PROMPT, None
    sys_prompt = REVIEW_SYSTEM_PROMPT
    if not sys_prompt:
        return custom or sys_prompt, None
    pack = resolve_active_language_pack(mode, source_text=source_text)
    if pack is None:
        return sys_prompt, None
    return append_review_pack(sys_prompt, pack), get_language_pack_fingerprint(pack)


def _is_section_break(text):
    """Check if text looks like a chapter heading or section title."""
    stripped = text.strip()
    # "CHAPTER ONE", "CHAPTER II", "Chapter Three", etc.
    if re.match(r'(?i)^chapter\b', stripped):
        return True
    # All-caps short text = likely a title ("A SCANDAL IN BOHEMIA", "THE RED-HEADED LEAGUE")
    if stripped == stripped.upper() and len(stripped) < 80 and stripped.isascii():
        return True
    return False


def merge_consecutive_narrators(entries, max_merged_length=800):
    """Merge consecutive NARRATOR entries that share the same instruct value.

    Skips merging across section/chapter breaks. Caps merged text at
    max_merged_length characters to avoid creating overly long TTS entries.
    """
    if not entries:
        return entries, 0

    merged = []
    merges = 0
    i = 0
    while i < len(entries):
        entry = entries[i]

        if entry.get("speaker") != "NARRATOR" or _is_section_break(entry.get("text", "")):
            merged.append(entry)
            i += 1
            continue

        # Start a narrator run — accumulate consecutive NARRATORs with same instruct
        combined_text = entry["text"]
        instruct = entry.get("instruct", "")
        metadata = get_typed_metadata(entry)
        run_count = 1
        j = i + 1

        while j < len(entries):
            next_entry = entries[j]
            if next_entry.get("speaker") != "NARRATOR":
                break
            if next_entry.get("instruct", "") != instruct:
                break
            if entry.get("pause_after") or metadata != get_typed_metadata(next_entry):
                break
            if _is_section_break(next_entry.get("text", "")):
                break
            candidate = combined_text + " " + next_entry["text"]
            if len(candidate) > max_merged_length:
                break
            combined_text = candidate
            run_count += 1
            j += 1

        merged.append({**entry, "text": combined_text})
        if run_count > 1:
            merges += run_count - 1
        i = j

    return merged, merges
REVIEW_LABEL_SCHEMA = {"name": "review_labels", "schema": {
    "type": "array", "items": {"type": "object", "properties": {
        "n": {"type": "integer"}, "speaker": {"type": "string"},
        "instruct": {"type": "string"}, **REVIEW_ANNOTATION_SCHEMA},
        "required": ["n", "speaker", "instruct"], "additionalProperties": False}}}


def get_review_batch_status(entries, records):
    """Separate terminal partial status from actual model-attempt records."""
    partial = [record for record in records if record.get('event') == REVIEW_PARTIAL_EVENT]
    return {'status': ('failed' if not entries else 'partial' if partial else 'complete'),
            'attempts': [copy.deepcopy(record) for record in records
                         if record.get('event') != REVIEW_PARTIAL_EVENT],
            'partial_retention': copy.deepcopy(partial[-1]) if partial else None}


def get_review_partial_label_retention(batch_entries, entries, literal):
    """Retain labels only on exact, unique, same-position source text."""
    if (not entries
            or not get_review_field_report(batch_entries, validate_annotations=False)['passed']
            or not get_review_field_report(entries)['passed']):
        return None, None
    try:
        source_ids = [get_review_text_identity(row['text']) for row in batch_entries]
        reply_ids = [get_review_text_identity(row['text']) for row in entries]
    except ValueError:
        return None, None
    source_counts, reply_counts = Counter(source_ids), Counter(reply_ids)
    labels, retained, skipped = [], [], []
    for i, original in enumerate(batch_entries):
        reply = entries[i] if i < len(entries) else None
        same_position = (reply is not None and source_ids[i] == reply_ids[i]
                         and original['text'] == reply['text'])
        exact = (same_position and source_counts[source_ids[i]] == 1
                 and reply_counts[source_ids[i]] == 1)
        if exact and reply is not None:
            changed = (any(original[key] != reply[key] for key in ('speaker', 'instruct'))
                       or get_typed_metadata(apply_review_annotations(copy.deepcopy(original), reply))
                       != get_typed_metadata(original))
            chosen = reply
        else:
            changed = False
            chosen = original
        labels.append({'n': i, 'speaker': chosen['speaker'], 'instruct': chosen['instruct'],
                       **(get_review_annotations(chosen) if exact else {})})
        if exact and changed:
            retained.append(i)
        else:
            skipped.append({'n': i, 'reason': ('labels_unchanged' if exact else
                'ambiguous_text_identity' if same_position else 'text_not_exact_at_source_position')})
    ordered, quality = get_review_label_binding(batch_entries, labels)
    if not retained or not quality['passed']:
        return None, None
    proposed = [{'text': original['text'], 'speaker': row['speaker'], 'instruct': row['instruct'],
                 **get_review_annotations(row)} for original, row in zip(batch_entries, ordered)]
    bound, quality = get_review_source_binding(batch_entries, proposed, literal)
    if not quality['passed']:
        return None, None
    return bound, {'event': REVIEW_PARTIAL_EVENT, 'status': 'partial',
                   'retained_positions': retained, 'skipped_positions': skipped,
                   'reason': 'strict_stop_quality_exhausted', 'warnings': quality.get('warnings', [])}


def review_batch(client, model_name, batch_entries, batch_num, total_batches, params,
                 previous_tail=None, source_context=None, max_retries=2,
                 attempt_observer=None, retain_partial_labels=False, source_text=None, *, section_pov_speaker=None):
    """Send a batch of script entries through the LLM for review and correction.

    Returns the corrected entries, or None if every attempt failed (so the caller
    can keep the originals and retry on the next resume).
    Completion-aware callers can opt into source-bound partial labels, reported
    by a distinct terminal observer event; those batches remain incomplete.
    """
    def ensure_secondary_admission(profile):
        ensure_review_not_cancelled()
        if params.request_admission is not None and not params.request_admission(profile):
            return False
        config = {"llm": profile["config"],
                  "llm_mode": "remote" if profile["is_remote"] else "local"}
        return not is_llm_on_this_gpu(config) or wait_for_vram_headroom()

    request_params = replace(params, request_admission=ensure_secondary_admission)
    sys_prompt = params.system_prompt or REVIEW_SYSTEM_PROMPT
    usr_template = params.user_prompt_template or REVIEW_USER_PROMPT
    literal = params.literal_source_preserving or get_literal_policy(batch_entries) is not None
    if literal:
        from literal_prompts import REVIEW_SYSTEM, REVIEW_USER
        sys_prompt, usr_template = REVIEW_SYSTEM, REVIEW_USER
    labels_only = bool(params.review_labels_only)
    if not labels_only:
        if sys_prompt is None:
            raise RuntimeError("Review system prompt is unavailable")
        sys_prompt += '\n\n' + get_review_response_contract(params)

    # Build context
    context_parts = []
    context_parts.append(f"Batch {batch_num} of {total_batches}.")
    if not labels_only:
        context_parts.append("\n" + REVIEW_ATTRIBUTION_RULE)

    if previous_tail:
        context_parts.append("\nPrevious batch ended with:")
        context_parts.extend(json.dumps(get_review_prompt_entry(entry), ensure_ascii=False) for entry in previous_tail)

    # Optional extra context (e.g. source snippet or surrounding entries)
    if source_context:
        context_parts.append(f"\nADDITIONAL REVIEW CONTEXT:\n{source_context}")

    context = "\n".join(context_parts)
    batch_json = json.dumps([get_review_prompt_entry(e) for e in batch_entries], indent=2, ensure_ascii=False)
    if labels_only:
        sys_prompt = get_review_response_contract(params)
        indexed = [{**get_review_prompt_entry(entry), "n": i}
                   for i, entry in enumerate(batch_entries)]
        user_prompt = context + "\n\nENTRIES TO REVIEW:\n" + json.dumps(indexed, ensure_ascii=False)
        from three_pass_generate import get_exact_index_schema
        request_params = replace(request_params, response_schema=get_exact_index_schema(
            REVIEW_LABEL_SCHEMA, range(len(batch_entries))))
    else:
        if usr_template is None:
            raise RuntimeError("Review user prompt template is unavailable")
        user_prompt = usr_template.format(context=context, batch=batch_json)
    if _has_bracket_role_entries(batch_entries):
        if sys_prompt is None:
            raise RuntimeError("Review system prompt is unavailable")
        sys_prompt += '\n\n' + REVIEW_BRACKET_ROLE_RULE
    if pov_rule := get_review_pov_rule(batch_entries, section_pov_speaker):
        sys_prompt = f"{sys_prompt}\n\n{pov_rule}"

    candidate = None
    attempts = []

    def validate_review_entries(entries):
        nonlocal candidate
        if params.review_labels_only:
            return get_review_label_binding(batch_entries, entries)[1]
        if retain_partial_labels and attempt_observer is not None and attempts:
            candidate = (copy.deepcopy(entries), attempts[-1])
        quality = get_review_source_binding(batch_entries, entries, literal, source_text)[1]
        if any(finding['code'] == 'review_source_span_unverified' for finding in quality['findings']):
            record_failure('review_source_span_rejected', task='review', batch=batch_num,
                           entries=len(batch_entries))
        return quality

    def observe(attempt):
        attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    startup_event('model_request_started', batch=batch_num)
    entries = call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, request_params,
        log_name="review_responses.log",
        label=f"BATCH {batch_num}/{total_batches}",
        max_retries=max_retries,
        attempt_observer=observe, validate_entries=validate_review_entries,
    )
    if entries:
        if params.review_labels_only:
            ordered, _ = get_review_label_binding(batch_entries, entries)
            bound, warnings = get_review_labelled_entries(batch_entries, ordered)
            quality = {'warnings': warnings}
        else:
            bound, quality = get_review_source_binding(batch_entries, entries, literal, source_text)
        for warning in quality.get('warnings', []):
            print(f"Warning: {warning['code']} (entry {warning['entry_number']}): {warning['message']}")
        if quality.get('source_bound_label_recovery'):
            print("  Recovered source-bound review labels after punctuation drift; original text retained.")
        return bound
    # Completion-aware consumers opt in; ordinary list/None callers retain
    # their original semantics. Earlier candidates are never combined.
    if (retain_partial_labels and attempt_observer is not None and candidate is not None
            and not params.review_labels_only and not getattr(client, 'switched', False)
            and type(max_retries) is int and max_retries >= 0
            and len(attempts) == max_retries + 1 and candidate[1] is attempts[-1]
            and all(attempt.get('attempt') == i + 1
                    and attempt.get('finish_reason') == 'stop'
                    and attempt.get('outcome') == 'quality_rejected'
                    and attempt.get('error') is None
                    and 'request_log_error' not in attempt and 'response_log_error' not in attempt
                    and attempt.get('parse_provenance') == {
                        'method': 'strict_json', 'filtered_entries': 0, 'codec': 'json',
                        'extraction_unchanged': True, 'raw_fallback_used': False, 'salvage_used': False}
                    for i, attempt in enumerate(attempts))):
        retained, status = get_review_partial_label_retention(batch_entries, candidate[0], literal)
        if retained is not None:
            for warning in status['warnings']:
                print(f"Warning: {warning['code']} (entry {warning['entry_number']}): {warning['message']}")
            attempt_observer({**status, 'source_attempt': attempts[-1]['attempt']})
            return retained
    # Keep the caller's checkpoint batch intact: adapt only the requests,
    # then validate the complete recombination against that original batch.
    if (not getattr(client, "switched", False)
            or not any(attempt.get("error_category") == "context_budget"
                       or attempt.get("finish_reason") == "length" for attempt in attempts)):
        return None
    if len(batch_entries) > 1:
        middle = len(batch_entries) // 2
        parts = [batch_entries[:middle], batch_entries[middle:]]
    elif batch_entries and not params.review_labels_only:
        from generate_script import split_failed_chunk
        texts = split_failed_chunk(batch_entries[0].get("text", ""), minimum_chars=200)
        if not texts:
            return None
        parts = [[{**batch_entries[0], "text": text}] for text in texts]
    else:
        return None
    if section_pov_speaker is None and pov_rule:
        saved_narrators = get_saved_row_narrators(batch_entries)
        section_pov_speaker = saved_narrators[0] if saved_narrators else None
    pov_kwargs = {"section_pov_speaker": section_pov_speaker} if section_pov_speaker else {}
    combined = []
    failed = False
    for part in parts:
        reviewed = review_batch(
            client, model_name, part, batch_num, total_batches, params,
            previous_tail=(list(previous_tail or []) + combined)[-2:],
            source_context=source_context, max_retries=max_retries,
            attempt_observer=attempt_observer, source_text=source_text, **pov_kwargs)
        if reviewed is None:
            failed = True
        else:
            combined.extend(reviewed)
    if failed:
        return None
    if params.review_labels_only:
        bound, warnings = get_review_labelled_entries(batch_entries, combined)
        for warning in warnings:
            print(f"Warning: {warning['code']} (entry {warning['entry_number']}): {warning['message']}")
        return bound
    bound, quality = get_review_source_binding(batch_entries, combined, literal, source_text)
    if quality['passed']:
        for warning in quality.get('warnings', []):
            print(f"Warning: {warning['code']} (entry {warning['entry_number']}): {warning['message']}")
        return bound
    return None


def check_text_loss(original_entries, corrected_entries, threshold=0.95, upper_bound=None):
    """Check if corrected entries lost or gained significant text.

    Returns (passed, original_text, corrected_text, ratio).
    passed is True if the corrected word count ratio falls within
    [threshold, upper_bound]. If upper_bound is None, it defaults to
    1.0 + (1.0 - threshold), i.e. symmetric around 1.0.
    """
    orig_words = []
    for e in original_entries:
        # Use regex split to handle all Unicode whitespace properly
        text = normalize_text(e.get("text", ""))
        words = re.split(r'\s+', text.strip())
        orig_words.extend([w for w in words if w])  # Filter empty strings

    corr_words = []
    for e in corrected_entries:
        text = normalize_text(e.get("text", ""))
        words = re.split(r'\s+', text.strip())
        corr_words.extend([w for w in words if w])

    if not orig_words:
        return True, "", "", 1.0

    orig_joined = " ".join(orig_words)
    corr_joined = " ".join(corr_words)

    ratio = len(corr_words) / len(orig_words) if orig_words else 1.0

    if upper_bound is None:
        upper_bound = 1.0 + (1.0 - threshold)
    passed = threshold <= ratio <= upper_bound
    return passed, orig_joined, corr_joined, ratio


_MAX_HIGHLIGHT_POOL = 500
_HIGHLIGHT_SNIPPET_LEN = 300
_HIGHLIGHT_CONTEXT_LEN = 160


def get_failed_section(batch, zero_based_start, length, category, word_ratio=None):
    """Return structured metadata for one unresolved source-preserving batch."""
    section = {
        "batch": batch,
        "entry_start": zero_based_start + 1,
        "entry_end": zero_based_start + length,
        "category": category,
    }
    if word_ratio is not None:
        section["word_ratio"] = round(word_ratio, 4)
    return section


def diff_entries(original, corrected, highlight_pool=None, entry_offset=0):
    """Compare original and corrected entries, return a summary dict.

    If highlight_pool is given (a dict with "text" and "speaker" lists), append
    notable per-entry before/after snippets to it for the "diff preview" report,
    capped at _MAX_HIGHLIGHT_POOL each so a huge book can't blow up memory.

    Entries are aligned by their text before paired fields are compared. This
    keeps a split or merge from making every later entry look changed merely
    because its list index moved.
    """
    stats = {
        "text_changed": 0,
        "speaker_changed": 0,
        "instruct_changed": 0,
        "annotations_changed": 0,
        "entries_changed": 0,
        "entries_added": 0,
        "entries_removed": 0,
        "entries_original": len(original),
        "entries_corrected": len(corrected),
    }
    changed_entry_indices = set()

    def compare_pair(orig, corr, orig_index):
        if get_typed_metadata(get_review_annotations(orig)) != get_typed_metadata(get_review_annotations(corr)):
            changed_entry_indices.add(orig_index)
            stats["annotations_changed"] += 1
        orig_text = orig.get("text", "")
        corr_text = corr.get("text", "")
        orig_speaker = orig.get("speaker") or ""
        corr_speaker = corr.get("speaker") or ""

        if orig_text != corr_text:
            changed_entry_indices.add(orig_index)
            stats["text_changed"] += 1
            if highlight_pool is not None and len(highlight_pool["text"]) < _MAX_HIGHLIGHT_POOL:
                ratio = difflib.SequenceMatcher(None, orig_text, corr_text).ratio()
                highlight_pool["text"].append({
                    "speaker": corr_speaker or orig_speaker or "Narrator",
                    "before": orig_text[:_HIGHLIGHT_SNIPPET_LEN],
                    "after": corr_text[:_HIGHLIGHT_SNIPPET_LEN],
                    "magnitude": round(1.0 - ratio, 4),
                })
        if orig_speaker != corr_speaker:
            changed_entry_indices.add(orig_index)
            stats["speaker_changed"] += 1
            if highlight_pool is not None and len(highlight_pool["speaker"]) < _MAX_HIGHLIGHT_POOL:
                speaker_change = {
                    "text": (corr_text or orig_text)[:_HIGHLIGHT_SNIPPET_LEN],
                    "before": orig_speaker or "(unknown)",
                    "after": corr_speaker or "(unknown)",
                    "entry_number": entry_offset + orig_index + 1,
                    "context_before": (
                        original[orig_index - 1].get("text", "")[:_HIGHLIGHT_CONTEXT_LEN]
                        if orig_index > 0 else ""
                    ),
                    "context_after": (
                        original[orig_index + 1].get("text", "")[:_HIGHLIGHT_CONTEXT_LEN]
                        if orig_index + 1 < len(original) else ""
                    ),
                }
                if (orig_speaker.casefold() == "narrator" and
                        corr_speaker.casefold() != "narrator"):
                    speaker_change["manual_review_reason"] = (
                        "Narrator-to-character changes alter which voice reads the line."
                    )
                highlight_pool["speaker"].append(speaker_change)
        if orig.get("instruct") != corr.get("instruct"):
            changed_entry_indices.add(orig_index)
            stats["instruct_changed"] += 1

    original_texts = [entry.get("text", "") for entry in original]
    corrected_texts = [entry.get("text", "") for entry in corrected]
    matcher = difflib.SequenceMatcher(None, original_texts, corrected_texts, autojunk=False)
    for tag, orig_start, orig_end, corr_start, corr_end in matcher.get_opcodes():
        if tag == "equal":
            for offset, (orig, corr) in enumerate(zip(
                    original[orig_start:orig_end], corrected[corr_start:corr_end])):
                compare_pair(orig, corr, orig_start + offset)
            continue
        if tag == "delete":
            stats["entries_removed"] += orig_end - orig_start
            continue
        if tag == "insert":
            stats["entries_added"] += corr_end - corr_start
            continue

        original_block = original[orig_start:orig_end]
        corrected_block = corrected[corr_start:corr_end]
        paired = min(len(original_block), len(corrected_block))
        for offset, (orig, corr) in enumerate(zip(
                original_block[:paired], corrected_block[:paired])):
            compare_pair(orig, corr, orig_start + offset)
        stats["entries_removed"] += len(original_block) - paired
        stats["entries_added"] += len(corrected_block) - paired

    stats["entries_changed"] = len(changed_entry_indices)
    return stats


def _emit_json_marker(marker, payload):
    """Print one machine-read '<MARKER>: {json}' line for the parent to parse.

    ensure_ascii stays at its default so the line is pure ASCII: core reads it
    back with json.loads, which restores every character exactly, while an
    ASCII line cannot fail to print on a stdout whose encoding is not UTF-8 —
    a Windows child's pipe defaults to the ANSI code page (cp1252), where
    U+2770 or any CJK text raised UnicodeEncodeError after a finished review
    (#2062).
    """
    print(f"{marker}: {json.dumps(payload)}")


REVIEW_FAILURE_MARKER = 'REVIEW_FAILURE_JSON'
RESUME_MISALIGNED_KIND = 'resume_misaligned'


def get_review_failure_message(error):
    """Return the first line of a fatal error as plain, user-facing text.

    The marker goes to the task log, so no credential or directory reaches it
    (#2869, #4709). Credentials are scrubbed before shortening paths so a slash
    inside a secret cannot cut off its label. An OSError gives its type, reason
    and file name; any other message keeps its first line with each path cut to
    its file name.
    """
    if isinstance(error, OSError):
        names = [
            get_safe_file_name(
                get_redacted_credentials(os.fsdecode(name) if isinstance(name, bytes) else str(name))
            )
            for name in (error.filename, error.filename2)
            if name is not None
        ]
        return get_safe_error(error) + (': ' + ' -> '.join(names) if names else '')
    return get_shareable_text((str(error).strip().splitlines() or [''])[0])


def emit_review_failure(error):
    """Emit the first line of any fatal review error for the runner to surface.

    The marker is ASCII-only through _emit_json_marker, so it survives a Windows
    ANSI stdout pipe, and it is parsed by core.run_process for every review task
    (single, contextual and per-book batch). Only the misaligned-resume refusal
    carries a kind; every other failure stays kindless, so the UI never has to
    guess remediation from the wording of a message.
    """
    payload = {'message': get_review_failure_message(error)}
    if isinstance(error, ReviewResumeMisaligned):
        payload['kind'] = RESUME_MISALIGNED_KIND
    _emit_json_marker(REVIEW_FAILURE_MARKER, payload)


@record_run_refusal
def main():
    ensure_stdout_prints_all_text()
    ensure_review_not_cancelled()
    parser = argparse.ArgumentParser(description="Review and fix annotated audiobook script")
    parser.add_argument("--context-window", type=int, default=0,
                        help="If > 0, review each entry with +/- N neighboring entries for better segmentation and speaker fixes")
    parser.add_argument("--context-chars", type=int, default=0,
                        help="If > 0, use whole neighbouring entries up to this many characters of entry text on each side (never splits an entry); overrides --context-window")
    parser.add_argument("--labels-only", action="store_true",
                        help="Experimental index-keyed review; preserve source text and boundaries")
    parser.add_argument("--force-review", action="store_true", help="Rerun an unchanged completed review")
    parser.add_argument("--review-pass", choices=("forward", "backward"), default="forward",
                        help="Review direction; only a backward (hindsight) pass changes the review identity")
    parser.add_argument("--prompt-language", choices=PROMPT_LANGUAGE_MODES, default=None,
                        help="Override prompts.prompt_language (#3406): opt-in dialogue-convention "
                             "pack ('off' default, 'auto', or a supported language code)")
    parser.add_argument("--input", help="Path to the script JSON to review (default: ../annotated_script.json)")
    parser.add_argument("--output", help="Where to write the reviewed script (default: same as --input)")
    parser.add_argument("--dedupe-speakers", action="store_true",
                        help="Merge speaker labels that refer to the same character (alias resolution)")
    parser.add_argument("--alias-registry",
                        help="Path to a shared canonical-name JSON file so merges stay consistent across books")
    parser.add_argument("--remap-voice-config",
                        help="Path to a voice_config.json whose keys should follow renamed speakers")
    args = parser.parse_args()
    context_mode, context_value = get_review_context_from_args(args)
    startup_event('arguments_parsed', context_window=args.context_window, context_mode=context_mode,
                  context_chars=context_value, dedupe=args.dedupe_speakers, force=args.force_review)

    # Locate the script to review (default: working annotated_script.json)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    default_script = os.path.join(data_dir, "annotated_script.json")
    script_path = args.input or default_script
    output_path = args.output or script_path
    saved_dir = os.path.join(data_dir, 'scripts')
    canonical_output = os.path.normcase(os.path.realpath(output_path))
    canonical_active = os.path.normcase(os.path.realpath(default_script))
    canonical_saved = os.path.normcase(os.path.realpath(saved_dir))
    canonical_data = os.path.normcase(os.path.realpath(data_dir))
    canonical_parent = os.path.normcase(os.path.dirname(os.path.realpath(output_path)))
    if (canonical_output == canonical_active and os.path.abspath(output_path) != os.path.abspath(default_script)
            or canonical_parent == canonical_saved
            and os.path.abspath(os.path.dirname(output_path)) != os.path.abspath(saved_dir)):
        raise ValueError('Review book destinations must use their direct path, not an alias')
    active_review = (os.path.abspath(script_path) == os.path.abspath(default_script)
                     and os.path.abspath(output_path) == os.path.abspath(default_script))
    bind_run_context('review' if active_review else 'batch_review')
    saved_review = (os.path.abspath(os.path.dirname(output_path)) == os.path.abspath(saved_dir)
                    and os.path.abspath(script_path) == os.path.abspath(output_path))
    from three_pass_generate import three_pass_checkpoint_path
    from script_recovery_facts import three_pass_manifest_path
    reserved_outputs = {
        os.path.normcase(os.path.realpath(os.path.join(data_dir, name)))
        for name in ('state.json', 'voice_config.json', 'chunks.json',
                     'chunks.json.status.jsonl', 'annotated_script.selection_binding.json',
                     '.active_book_transaction.json')
    }
    reserved_outputs.add(canonical_active)
    reserved_outputs.add(os.path.normcase(os.path.realpath(
        get_review_receipt_path(default_script))))
    reserved_outputs.update(os.path.normcase(os.path.realpath(path)) for path in (
        three_pass_checkpoint_path(default_script), three_pass_manifest_path(default_script)))
    # Lock paths are authority too: replacing an inode while another process
    # holds the old lock defeats serialization even though the protected JSON
    # itself remains untouched.
    reserved_outputs.update(os.path.normcase(os.path.realpath(path + '.lock'))
                            for path in tuple(reserved_outputs))
    try:
        relative_output = os.path.relpath(canonical_output, canonical_data)
    except ValueError:
        relative_output = None
    if (not active_review and (canonical_output in reserved_outputs
            or relative_output is not None and relative_output.split(os.sep, 1)[0].casefold().startswith(
                '.book-switch-'))):
        raise ValueError('Review output cannot replace reserved active-book metadata')
    sidecar_paths = [path for path in (args.alias_registry, args.remap_voice_config) if path]
    sidecar_destinations = [os.path.normcase(os.path.realpath(os.path.abspath(path)))
                            for path in sidecar_paths]
    allowed_reserved_sidecars = set()
    if active_review and args.remap_voice_config:
        allowed_reserved_sidecars.add(os.path.normcase(os.path.realpath(
            os.path.join(data_dir, 'voice_config.json'))))
    if (len(set(sidecar_destinations)) != len(sidecar_destinations)
            or any(path in {canonical_output, os.path.normcase(os.path.realpath(script_path))}
                   for path in sidecar_destinations)):
        raise ValueError('Review companion paths must be distinct from the script and each other')
    for path in sidecar_destinations:
        try:
            relative = os.path.relpath(path, canonical_data)
        except ValueError:
            relative = None
        if ((path in reserved_outputs and path not in allowed_reserved_sidecars) or relative is not None
                and relative.split(os.sep, 1)[0].casefold().startswith('.book-switch-')):
            raise ValueError('Review companion cannot replace reserved active-book metadata')
    if (os.path.abspath(output_path) == os.path.abspath(default_script) and not active_review
            or os.path.abspath(os.path.dirname(output_path)) == os.path.abspath(saved_dir) and not saved_review):
        raise ValueError('Reviewing into an existing book requires that book as the input')
    if (active_review or saved_review) and args.dedupe_speakers:
        if args.alias_registry:
            from script_selection_binding import _staged_registry_path
            _staged_registry_path(data_dir, {'path':os.path.abspath(args.alias_registry),
                                             'before':None, 'after':None})
        if args.remap_voice_config:
            expected_voice = (os.path.join(data_dir, 'voice_config.json') if active_review else
                              os.path.splitext(output_path)[0] + '.voice_config.json')
            if os.path.abspath(args.remap_voice_config) != os.path.abspath(expected_voice):
                raise ValueError('Review voice config must belong to the selected book')
    if saved_review:
        from book_state_transaction import ensure_book_state
        from script_selection_binding import saved_script_is_active_source
        with ensure_book_state(data_dir):
            if saved_script_is_active_source(data_dir, output_path):
                raise ValueError('This saved book is currently loaded; switch books before reviewing it')
    if not os.path.exists(script_path):
        print(f"Error: script not found: {get_safe_file_name(script_path)}. Generate a script first.")
        sys.exit(1)

    original_script_bytes = _read_review_script_bytes(script_path)
    try:
        entries = _loads_bounded_json(original_script_bytes.decode('utf-8'))
    except ValueError as error:
        # A ValueError, not sys.exit: the UI shows the first line of an
        # exception, but only an exit code for SystemExit.
        raise ValueError(f"Invalid script JSON: {get_safe_error(error)}") from error
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        print("Error: script JSON must contain a list of entry objects.")
        sys.exit(1)
    if not entries:
        print("Error: script JSON must contain at least one entry.")
        sys.exit(1)
    for index, entry in enumerate(entries, 1):
        if (not isinstance(entry.get("text"), str) or
                any(key in entry and not isinstance(entry[key], str)
                    for key in ("speaker", "type", "instruct"))):
            print(f"Error: script entry {index} must have string text and string label/instruct fields.")
            sys.exit(1)

    print(f"Loaded {len(entries)} script entries for review")
    literal_policy = ensure_literal_narration(entries)

    # Load config
    config_path = get_app_config_path(data_dir, root, app_dir)
    if not os.path.exists(config_path):
        print("Warning: config.json not found. Using defaults.")
    startup_event('config_load_started')
    config = load_app_config(config_path)
    startup_event('config_loaded', entries=len(entries))

    is_voice_usable = partial(_is_voice_usable, config=config, busy_folders=set())
    llm_config = get_active_llm_config(config)
    bind_run_context(config=config, llm=llm_config)
    base_url = llm_config.get("base_url", "http://localhost:11434/v1")
    api_key = llm_config.get("api_key", "local")
    model_name = llm_config.get("model_name", "local-model")

    # Load custom review prompts or use defaults from review_prompts.txt
    prompts_config = config.get("prompts") or {}
    labels_only = args.labels_only or get_review_labels_only(config)
    review_source_sample = (
        "\n".join(e["text"] for e in entries
                  if isinstance(e, dict) and isinstance(e.get("text"), str))
        if entries else ""
    )
    review_sys, active_prompt_language_pack = resolve_review_system_prompt(
        prompts_config,
        source_text=review_source_sample,
        cli_language=args.prompt_language,
        labels_only=labels_only,
    )
    review_usr = prompts_config.get("review_user_prompt") or REVIEW_USER_PROMPT

    if literal_policy is not None:
        from literal_prompts import REVIEW_SYSTEM, REVIEW_USER
        review_sys, review_usr = REVIEW_SYSTEM, REVIEW_USER
        active_prompt_language_pack = None

    # Fail before any LLM work on a hand-edited or pre-fix config whose active
    # prompt lost a payload. Labels-only review ignores custom prompts
    # entirely, so it has nothing to validate here.
    if not labels_only:
        try:
            validate_active_review_user_prompt(review_usr)
        except ValueError as exc:
            detail = str(exc)
            missing = next((name for name in REVIEW_TEMPLATE_FIELDS
                            if "{" + name + "}" in detail), None)
            reason = f"missing {{{missing}}}" if missing else detail
            # A ValueError, not sys.exit: the UI's failure marker carries the
            # first line of an exception, so the remediation must be there.
            raise ValueError(
                f"Review prompt is {reason}: in Setup > Review prompts, restore both "
                "{context} and {batch} in the active user prompt, or clear it to use the "
                f"checked-in default. {detail}") from exc

    generation_config = config.get("generation") or {}
    batch_size, target_chars = get_review_batching(generation_config)
    max_tokens = generation_config.get("max_tokens", 8000)
    temperature = generation_config.get("temperature", 0.4)
    top_p = generation_config.get("top_p", 0.8)
    top_k = generation_config.get("top_k", 20)
    min_p = generation_config.get("min_p", 0)
    presence_penalty = generation_config.get("presence_penalty", 0.0)
    banned_tokens = generation_config.get("banned_tokens", [])

    # Constant across every batch in both review modes - build once.
    prompt_language_mode = validate_prompt_language_mode(
        args.prompt_language if args.prompt_language is not None
        else prompts_config.get(PROMPT_LANGUAGE_KEY) or "off")
    gen_params = LLMGenParams(
        review_labels_only=labels_only,
        literal_source_preserving=literal_policy is not None,
        system_prompt=review_sys,
        user_prompt_template=review_usr,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        banned_tokens=banned_tokens,
        provider_extra_body=llm_config.get("provider_extra_body"),
        structured_output=llm_config.get("structured_output", "auto"),
        api_retry_limit=llm_config.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm_config),
        on_api_exhaustion=llm_config.get("on_api_exhaustion", "fail"),
        prompt_language=prompt_language_mode,
    )

    # Users post this log publicly: no endpoint address or model path (#2729).
    print(f"Connecting to: {get_provider_mode(config, base_url)} endpoint (address not logged)")
    print(f"Using model: {get_safe_model_name(model_name)}")
    print(f"Batch size: {batch_size} entries, Max tokens: {max_tokens}")
    if target_chars:
        print(f"Review text per request: {target_chars} characters of entry text")
    if banned_tokens:
        print(f"Banned tokens: {banned_tokens}")

    # Runtime management follows the endpoint; the VRAM watchdog follows the
    # profile's declared ownership through the same policy as task admission.
    llm_mode = config.get("llm_mode", "local")
    startup_event('model_setup_started')
    is_remote, lm_status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
        authorization=get_effective_authorization(llm_config), llm_config=llm_config)
    print(heal_msg)
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config, lm_status.get("context_length"))
    gen_params.context_length = limits["context_length"]
    gen_params.max_input_tokens = limits["max_input_tokens"]
    gen_params.task_max_tokens = gen_params.max_tokens
    gen_params.task_hard_max_tokens = 32768
    gen_params.hard_max_tokens = limits["max_output_tokens"] or 32768
    gen_params.max_tokens = min(gen_params.max_tokens, gen_params.hard_max_tokens)

    startup_event('client_create_started')
    client = make_run_client(config, llm_config, llm_timeout_seconds())
    startup_event('client_created')

    def is_active_llm_on_this_gpu():
        active_config = config
        if get_run_model_binding(client, model_name)["failover_used"]:
            active_config = {**config, "llm_mode": "remote" if llm_mode == "local" else "local"}
        return is_llm_on_this_gpu(active_config)

    input_entries = entries
    source_sha256 = _entries_fingerprint(entries)
    try:
        # Check even for labels-only: a proven contradiction must also block the
        # annotation-only path from minting a reusable completion receipt.
        verified_snapshot = get_review_source_snapshot(
            data_dir, script_path, original_script_bytes, entries)
    except ReviewSourceContradiction as error:
        raise ValueError(
            'The review source contradicts its verified saved parent; review refused'
        ) from error
    review_source_snapshot = None if gen_params.review_labels_only else verified_snapshot
    review_source_text = review_source_snapshot['text'] if review_source_snapshot is not None else None
    review_source_identity = review_source_snapshot['identity'] if review_source_snapshot is not None else None
    companions = get_review_companion_identity(args)
    receipt_fingerprint = get_completed_review_fingerprint(config, llm_config, gen_params, args, client,
        model_name, review_source_text, entries=entries, companions=companions,
        prompt_language_pack=active_prompt_language_pack)
    legacy_fingerprint = get_legacy_review_fingerprint(config, llm_config, gen_params, args, client,
        model_name, review_source_text, entries=entries, companions=companions,
        prompt_language_pack=active_prompt_language_pack)
    legacy_fingerprints = (() if legacy_fingerprint in (None, receipt_fingerprint)
                           else (legacy_fingerprint,))
    direction = getattr(args, 'review_pass', 'forward')

    def record_review_run_info(resume):
        # The checkpoint decision this run took, after it took it (#2729).
        record_run_info('review' if active_review else 'batch_review', resume, config=config,
                        llm=llm_config, settings={
                            'review_pass': direction, 'context_mode': context_mode,
                            'context_size': context_value, 'batch_size': batch_size,
                            'target_chars': target_chars, 'labels_only': labels_only,
                            'literal_source_preserving': literal_policy is not None,
                            'dedupe_speakers': args.dedupe_speakers, 'force_review': args.force_review,
                            'target_chars_source': 'setup'},
                        setup_fields={'target_chars': ('review_target_chars', 'review-target-chars')})

    in_place = is_review_same_file(script_path, output_path)
    input_stat = os.stat(script_path)
    expected_source_identity = (original_script_bytes, input_stat.st_dev, input_stat.st_ino)
    snapshot = get_coherent_output_snapshot(
        output_path, expected_sha256=source_sha256 if in_place else None)
    if in_place and snapshot is None:
        close = getattr(client, 'close', None)
        if close:
            close()
        raise ValueError('The review input changed or could not be read. Retry from the current script.')
    current_output_sha, output_entry_count, output_snapshot_bytes = (
        snapshot if snapshot else (None, None, None))
    settings_fingerprint = get_review_settings_fingerprint(
        config, llm_config, gen_params, args, client, model_name, review_source_text, entries,
        prompt_language_pack=active_prompt_language_pack)
    backward_fingerprint = None
    if direction == 'forward':
        backward_args = copy.copy(args)
        backward_args.review_pass = 'backward'
        backward_fingerprint = get_completed_review_fingerprint(
            config, llm_config, gen_params, backward_args, client, model_name,
            review_source_text, entries=entries, companions=companions,
            prompt_language_pack=active_prompt_language_pack)
    consumed_forward_sha256 = None
    consumed_forward_fingerprint = None
    start_entry_count = len(input_entries)
    original_entry_count = None
    parent_input_sha256 = None
    parent_publication_sha256 = None
    parent_entry_count = None
    if direction == 'backward':
        forward_fact = read_durable_review_fact(output_path, 'forward')
        if (in_place and forward_fact is not None
                and is_review_recorded_path(forward_fact.get('output_path'), output_path)
                and forward_fact.get('settings_fingerprint') == settings_fingerprint
                and forward_fact.get('output_sha256') == source_sha256
                and forward_fact.get('companions') == companions):
            consumed_forward_sha256 = forward_fact['output_sha256']
            consumed_forward_fingerprint = forward_fact['fingerprint']
            parent_input_sha256 = forward_fact.get('input_sha256')
            parent_publication_sha256 = forward_fact.get('output_sha256')
            parent_entry_count = forward_fact.get('entries_after')
    try:
        with open(get_review_receipt_path(output_path), 'rb') as stream:
            receipt_bytes_before_match = stream.read()
    except OSError:
        receipt_bytes_before_match = None
    matched, receipt_reason, reused_summary, reused_unverified, legacy_fact = get_reusable_review_completion(
        script_path, output_path, source_sha256, current_output_sha, receipt_fingerprint,
        legacy_fingerprints, direction, companions, settings_fingerprint=settings_fingerprint,
        backward_fingerprint=backward_fingerprint,
        output_entry_count=output_entry_count)
    if matched and not args.force_review:
        ensure_review_not_cancelled()
        record_review_run_info('reused')
        ensure_reused_review_output_key_order(
            script_path, output_path, entries, original_script_bytes, current_output_sha,
            source_identity=review_source_identity, data_dir=data_dir,
            receipt_bytes=receipt_bytes_before_match, legacy_fact=legacy_fact,
            direction=direction, observed_output_bytes=output_snapshot_bytes,
            execution_sha256=receipt_fingerprint,
            legacy_execution_sha256=legacy_fingerprints)
        print(receipt_reason)
        print('No changes since the completed review; use --force-review to rerun.')
        before = len(entries) if reused_unverified else reused_summary.get('entries_before', len(entries))
        after = reused_summary.get('entries_after', len(entries))
        print(f"Review complete: {before} -> {after} entries")
        for label, key in (
                ('Text changed', 'text_changed'), ('Speaker changed', 'speaker_changed'),
                ('Instruct changed', 'instruct_changed'), ('Annotations changed', 'annotations_changed'),
                ('Entries changed', 'entries_changed'), ('Entries added', 'entries_added'),
                ('Entries removed', 'entries_removed'), ('Narrators merged', 'narrators_merged'),
                ('Speakers merged', 'speakers_merged'), ('Batches failed', 'batches_failed'),
                ('Batches skipped (low GPU VRAM)', 'batches_skipped_vram'),
                ('Total changes', 'total_changes')):
            print(f"  {label}: {reused_summary[key]}")
        if reused_unverified:
            _emit_json_marker('REVIEW_ACCOUNTING_JSON', {'inherited_unverified': True})
            print('WARNING: ' + get_review_accounting_warning({'accounting_unverified': True}))
        print("Task review completed successfully.")
        close = getattr(client, 'close', None)
        if close:
            close()
        return
    print('Completed-review reuse: ' + ('forced rerun' if args.force_review else receipt_reason))
    if review_source_text is not None:
        entries = get_review_source_entries(entries, review_source_text)
    all_corrected = []
    batch_outcomes = []
    total_stats = {
        "text_changed": 0,
        "speaker_changed": 0,
        "instruct_changed": 0,
        "annotations_changed": 0,
        "entries_changed": 0,
        "entries_added": 0,
        "entries_removed": 0,
        "batches_failed": 0,
        "batches_skipped_vram": 0,
        "unreviewed_rows": 0,
    }
    review_windows = get_review_entry_windows(entries, generation_config)
    row_narrators = get_saved_row_narrators(entries)

    def review_pov_options(start):
        if row_narrators is not None and row_narrators[start] is not None:
            return {"section_pov_speaker": row_narrators[start]}
        return {}

    total_batches_estimate = len(review_windows)
    try:
        (all_corrected, total_stats, previous_tail, completed_batches, batch_lengths,
         failed_batches, resume_offset, checkpoint) = _load_resume_state(
            output_path, total_batches_estimate, batch_size, args.context_window,
            entries, all_corrected, total_stats, execution_sha256=receipt_fingerprint,
            legacy_execution_sha256=legacy_fingerprints,
            input_sha256=source_sha256, input_entries=input_entries,
            review_windows=review_windows)
        source_offsets = get_review_resume_source_offsets(
            checkpoint, entries, batch_size, input_sha256=source_sha256)
        accounting = get_review_runtime_accounting(checkpoint, source_sha256, len(input_entries),
            total_stats, source_offsets, batch_lengths, len(all_corrected))
        remaining_windows = get_review_remaining_windows(review_windows, entries, resume_offset)
    except ValueError:
        close = getattr(client, 'close', None)
        if close:
            try:
                close()
            except Exception as close_error:
                print(f"WARNING: client close failed: {type(close_error).__name__}")
        raise
    # Failed batches the checkpoint recorded were rewound for this run to retry.
    record_review_run_info('fresh' if not checkpoint else 'recovered'
                           if failed_batches or checkpoint.get('rewound_failed_batches') else 'resumed')
    if direction == 'backward' and consumed_forward_sha256 is None and checkpoint is not None \
            and are_review_checkpoint_coordinates_valid(checkpoint, validate_lengths=False):
        forward_fact = read_durable_review_fact(output_path, 'forward')
        if (forward_fact is not None
                and checkpoint.get('settings_fingerprint') == settings_fingerprint
                and checkpoint.get('consumed_forward_sha256') == forward_fact.get('output_sha256')
                and checkpoint.get('consumed_forward_fingerprint') == forward_fact.get('fingerprint')
                and checkpoint.get('companions') == forward_fact.get('companions')
                and in_place
                and is_review_recorded_path(checkpoint.get('input_path'), output_path)):
            consumed_forward_sha256 = checkpoint['consumed_forward_sha256']
            consumed_forward_fingerprint = checkpoint['consumed_forward_fingerprint']
            parent_input_sha256 = checkpoint.get('parent_input_sha256', forward_fact.get('input_sha256'))
            parent_publication_sha256 = (checkpoint.get('parent_publication_sha256')
                or forward_fact.get('output_sha256'))
            parent_entry_count = checkpoint.get('parent_entry_count', forward_fact.get('entries_after'))
    original_entry_count = ((checkpoint or {}).get('original_entry_count')
                            if checkpoint else None)
    if type(original_entry_count) is not int or original_entry_count <= 0:
        original_entry_count = (parent_entry_count
            if type(parent_entry_count) is int and parent_entry_count > 0
            else start_entry_count)
    entries_before = original_entry_count
    checkpoint_writer = GenerationCheckpointDeltas(
        _checkpoint_path(output_path), reset=checkpoint is None)

    def record_checkpoint(output_path, completed_batches, total_batches, batch_size,
                          context_window, all_corrected, total_stats, previous_tail,
                          batch_lengths, failed_batches, source_sha256, *args, **kwargs):
        """Every checkpoint in this run carries the same execution proof."""
        prefix = (checkpoint or {}).get('historic_prefix_count')
        if (isinstance(prefix, int) and prefix > 0 and isinstance(batch_lengths, list)
                and len(batch_lengths) < completed_batches):
            batch_lengths = [prefix] + list(batch_lengths)
        offsets = kwargs.get('source_offsets')
        if (isinstance(offsets, list) and isinstance(batch_lengths, list)
                and len(offsets) > len(batch_lengths)):
            kwargs['source_offsets'] = offsets[-len(batch_lengths):]
        kwargs.setdefault('settings_fingerprint', settings_fingerprint)
        kwargs.setdefault('consumed_forward_sha256', consumed_forward_sha256)
        kwargs.setdefault('consumed_forward_fingerprint', consumed_forward_fingerprint)
        kwargs.setdefault('companions', companions)
        kwargs.setdefault('parent_input_sha256', parent_input_sha256)
        kwargs.setdefault('parent_publication_sha256', parent_publication_sha256)
        kwargs.setdefault('parent_entry_count', parent_entry_count)
        recorded_outcomes = kwargs.get('batch_outcomes', batch_outcomes)
        if isinstance(recorded_outcomes, list) and len(recorded_outcomes) < completed_batches:
            recorded_outcomes = (['ok'] * (completed_batches - len(recorded_outcomes))
                                 + list(recorded_outcomes))
        kwargs['batch_outcomes'] = recorded_outcomes
        kwargs.setdefault('original_entry_count', original_entry_count)
        kwargs.setdefault('historic_prefix_count', (checkpoint or {}).get('historic_prefix_count'))
        kwargs.setdefault('historic_batch_count', (checkpoint or {}).get('historic_batch_count'))
        kwargs.setdefault('input_path', script_path)
        return save_checkpoint(output_path, completed_batches, total_batches, batch_size,
            context_window, all_corrected, total_stats, previous_tail, batch_lengths,
            failed_batches, source_sha256, *args, **kwargs)

    if direction == 'forward':
        remove_completed_review_receipt(output_path)
    else:
        invalidate_flat_review_receipt(output_path, direction)

    startup_event('concurrency_setup_started')
    wave_size = ensure_cached_or_benchmarked_concurrency(
        config_path, llm_mode, base_url, model_name, client,
        ssh_alias=config.get("llm_remote_ssh"), status=lm_status, llm_config=llm_config)
    startup_event('concurrency_setup_complete')
    if wave_size > 1:
        print(f"Using concurrency: {wave_size}")

    # Re-verify settings are still optimized right before review starts, to
    # catch drift between the initial heal and now (e.g. a slow concurrency
    # benchmark, or - for remote - TTL/idle expiry, since
    # apply_remote_lmstudio_settings intentionally doesn't pin a TTL).
    pre_review_status = get_current_status(llm_mode, base_url, model_name,
                                            ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
                                            authorization=get_effective_authorization(llm_config),
                                            llm_config=llm_config)
    if pre_review_status["loaded"] and not pre_review_status["optimized"]:
        label = "Remote LM Studio" if is_remote else "LM Studio"
        print(f"WARNING: {label} model '{model_name}' is loaded but NOT optimized.")
        if not is_remote:
            print("This may cause OOM crashes during batch review. Consider restarting LM Studio")
            print("with VRAM-safe settings or reducing batch size.")

    highlight_pool = {"text": [], "speaker": []}
    failed_sections = []
    vram_aborted = False

    contextual = (context_mode == CONTEXT_MODE_CHARS or
                  (args.context_window and args.context_window > 0))
    if contextual:
        if context_mode == CONTEXT_MODE_CHARS:
            print(f"Contextual review mode enabled: batching ~{batch_size} entries per LLM call with up to "
                  f"{context_value} characters of neighbouring entry text on each side")
        else:
            print(f"Contextual review mode enabled: batching ~{batch_size} entries per LLM call with +/-{args.context_window} neighbors")

        num_remaining_batches = len(remaining_windows)
        total_batches = max(1, completed_batches + num_remaining_batches)
        if checkpoint:
            print(f"Resuming from checkpoint: {completed_batches}/{total_batches} batches already reviewed.")

        unreviewed_remainder = []
        for offset_idx, (start, end) in enumerate(remaining_windows):
            ensure_review_not_cancelled()
            batch_index = completed_batches + 1 + offset_idx

            batch = entries[start:end]
            before, after = get_review_context_neighbors(
                entries, start, end, context_mode, context_value)

            # Only this run's first check fails fast (#1114); later ones wait.
            if is_active_llm_on_this_gpu() and not wait_for_vram_headroom(fail_fast=offset_idx == 0):
                unreviewed_remainder = entries[start:]
                total_stats["batches_skipped_vram"] = total_batches - batch_index + 1
                total_stats["unreviewed_rows"] = total_stats.get("unreviewed_rows", 0) + len(unreviewed_remainder)
                total_stats["abort_stage"] = "vram_rows"
                vram_aborted = True
                break

            print(f"\nReviewing batch {batch_index}/{total_batches} ({len(batch)} entries)...")

            contextual_lines = [
                "Contextual batch review mode.",
                "The 'SCRIPT ENTRIES TO REVIEW' below is your TARGET BATCH.",
                "Use the following PREVIOUS and NEXT entries for context, but DO NOT include them in your output. Only return the corrected TARGET BATCH.",
            ]
            if before:
                contextual_lines.append("\n--- PREVIOUS ENTRIES (Context Only) ---")
                contextual_lines.extend(json.dumps(get_review_prompt_entry(e), ensure_ascii=False) for e in before)
            if after:
                contextual_lines.append("\n--- NEXT ENTRIES (Context Only) ---")
                contextual_lines.extend(json.dumps(get_review_prompt_entry(e), ensure_ascii=False) for e in after)

            batch_attempts = []
            corrected = review_batch(
                client, model_name, batch, batch_index, total_batches, gen_params,
                previous_tail=None,  # contextual mode uses explicit before/after window instead
                source_context="\n".join(contextual_lines),
                source_text=review_source_text,
                attempt_observer=batch_attempts.append, retain_partial_labels=True,
                **review_pov_options(start),
            )
            source_offsets.append(end)

            if corrected is None:
                print(f"  FAILED — keeping original entries for batch {batch_index} (will retry on next resume)")
                all_corrected.extend(batch)
                total_stats["batches_failed"] += 1
                previous_tail = batch[-2:] if len(batch) >= 2 else batch
                batch_lengths.append(len(batch))
                batch_outcomes.append('failed')
                failed_batches.append(batch_index)
                failed_sections.append(get_failed_section(
                    batch_index, start, len(batch), "review_failed"))
                accounting = record_checkpoint(output_path, batch_index, total_batches, batch_size,
                                args.context_window, all_corrected, total_stats, previous_tail,
                                batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                continue

            passed, orig_text, corr_text, ratio = check_text_loss(batch, corrected, threshold=0.95, upper_bound=1.05)
            if not passed:
                print(f"  WARNING: Text length mismatch (loss or gain)! Word ratio: {ratio:.2f} (acceptable range: 0.95-1.05)")
                print(f"  Original words: {len(orig_text.split())}, Corrected words: {len(corr_text.split())}")
                print(f"  Keeping original entries for batch {batch_index} to prevent data corruption (will retry on next resume).")
                all_corrected.extend(batch)
                total_stats["batches_failed"] += 1
                previous_tail = batch[-2:] if len(batch) >= 2 else batch
                batch_lengths.append(len(batch))
                batch_outcomes.append('failed')
                failed_batches.append(batch_index)
                failed_sections.append(get_failed_section(
                    batch_index, start, len(batch), "text_length_mismatch", ratio))
                accounting = record_checkpoint(output_path, batch_index, total_batches, batch_size,
                                args.context_window, all_corrected, total_stats, previous_tail,
                                batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                continue

            if get_review_batch_status(corrected, batch_attempts)['status'] == 'partial':
                print(f"  PARTIAL — source-bound labels retained for batch {batch_index}; unresolved entries will retry.")
                all_corrected.extend(corrected)
                total_stats["batches_failed"] += 1
                previous_tail = corrected[-2:] if len(corrected) >= 2 else corrected
                batch_lengths.append(len(corrected))
                batch_outcomes.append('failed')
                failed_batches.append(batch_index)
                failed_sections.append(get_failed_section(
                    batch_index, start, len(batch), REVIEW_PARTIAL_EVENT))
                accounting = record_checkpoint(output_path, batch_index, total_batches, batch_size,
                                args.context_window, all_corrected, total_stats, previous_tail,
                                batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                continue

            stats = diff_entries(batch, corrected, highlight_pool, entry_offset=start)

            total_stats["entries_added"] += stats["entries_added"]
            total_stats["entries_removed"] += stats["entries_removed"]

            total_stats["text_changed"] += stats["text_changed"]
            total_stats["speaker_changed"] += stats["speaker_changed"]
            total_stats["instruct_changed"] += stats["instruct_changed"]
            total_stats["entries_changed"] += stats["entries_changed"]
            total_stats["annotations_changed"] += stats["annotations_changed"]

            changes = stats["text_changed"] + stats["speaker_changed"] + stats["instruct_changed"] + stats["annotations_changed"]
            if changes > 0 or stats["entries_added"] or stats["entries_removed"]:
                print(f"  Changes: {stats['text_changed']} text, {stats['speaker_changed']} speaker, {stats['instruct_changed']} instruct, {stats['annotations_changed']} annotations", end="")
                if stats["entries_added"] or stats["entries_removed"]:
                    print(f", +{stats['entries_added']}/-{stats['entries_removed']} entries")
                else:
                    print()
            else:
                print("  No changes")

            all_corrected.extend(corrected)
            previous_tail = corrected[-2:] if len(corrected) >= 2 else corrected
            batch_lengths.append(len(corrected))
            batch_outcomes.append('ok')
            accounting = record_checkpoint(output_path, batch_index, total_batches, batch_size,
                            args.context_window, all_corrected, total_stats, previous_tail,
                            batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
    else:
        print(f"Split into {total_batches_estimate} batches of ~{batch_size} entries")

        remaining_batches = [entries[start:end] for start, end in remaining_windows]
        total_batches = completed_batches + len(remaining_batches)
        if checkpoint:
            print(f"Resuming from checkpoint: {completed_batches}/{total_batches} batches already reviewed.")

        unreviewed_remainder = []
        # Guards the per-batch VRAM check below: wave_size>1 batches run
        # concurrently, so a single pre-wave check (the old approach) can't
        # see VRAM consumed by sibling batches still starting up within the
        # same wave. vram_lock serializes each batch's own live check (so it
        # reflects whatever siblings dispatched moments earlier already
        # claimed); vram_abort lets one batch's sustained-saturation timeout
        # tell not-yet-started siblings/waves to stop too.
        vram_abort = threading.Event()
        vram_lock = threading.Lock()
        # Set by the run's first admission check, the only one that fails
        # fast when VRAM is already full before any batch (#1114).
        first_check_done = threading.Event()
        for wave_start in range(0, len(remaining_batches), wave_size):
            ensure_review_not_cancelled()
            wave_batches = remaining_batches[wave_start:wave_start + wave_size]
            wave_windows = remaining_windows[wave_start:wave_start + wave_size]
            wave_indices = [completed_batches + 1 + wave_start + j for j in range(len(wave_batches))]
            # Every batch in this wave gets the SAME previous_tail (from the end of
            # the last wave) - they can't see each other's corrections yet, only
            # results from earlier, already-finished waves. Mirrors find_nicknames.py.
            wave_tail = previous_tail

            if len(wave_batches) > 1:
                print(f"\nReviewing batches {wave_indices[0]}-{wave_indices[-1]}/{total_batches} "
                      f"({sum(len(b) for b in wave_batches)} entries, {len(wave_batches)} concurrent)...")
            else:
                print(f"\nReviewing batch {wave_indices[0]}/{total_batches} ({len(wave_batches[0])} entries)...")

            def _run_one(item, wave_tail=wave_tail):
                ensure_review_not_cancelled()
                i, (start, _), batch = item
                if is_active_llm_on_this_gpu():
                    with vram_lock:
                        if vram_abort.is_set():
                            return "VRAM_SKIP"
                        is_first_check = not first_check_done.is_set()
                        first_check_done.set()
                        if not wait_for_vram_headroom(fail_fast=is_first_check):
                            vram_abort.set()
                            return "VRAM_SKIP"
                batch_attempts = []
                corrected = review_batch(
                    client, model_name, batch, i, total_batches, gen_params,
                    previous_tail=wave_tail,
                    source_context=None,  # Mode 2: would pass source text chunk here
                    source_text=review_source_text,
                    attempt_observer=batch_attempts.append, retain_partial_labels=True,
                    **review_pov_options(start),
                )
                return corrected, get_review_batch_status(corrected, batch_attempts)['status']

            with ThreadPoolExecutor(max_workers=len(wave_batches)) as executor:
                wave_tasks = zip(wave_indices, wave_windows, wave_batches, strict=True)
                wave_results = list(executor.map(bind_startup_trace(_run_one), wave_tasks))

            for i, (start, end), batch, result in zip(wave_indices, wave_windows, wave_batches, wave_results):
                source_offsets.append(end)
                if result == "VRAM_SKIP":
                    total_stats["unreviewed_rows"] += len(batch)
                    # Keep the skipped batch at its original position even if
                    # concurrent workers acquired the VRAM lock out of order.
                    all_corrected.extend(batch)
                    batch_lengths.append(len(batch))
                    batch_outcomes.append('failed')
                    failed_batches.append(i)
                    previous_tail = batch[-2:] if len(batch) >= 2 else batch
                    accounting = record_checkpoint(output_path, i, total_batches, batch_size,
                                    args.context_window, all_corrected, total_stats, previous_tail,
                                    batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                    continue

                corrected, review_status = result
                if corrected is None:
                    print(f"  FAILED — keeping original entries for batch {i} (will retry on next resume)")
                    all_corrected.extend(batch)
                    total_stats["batches_failed"] += 1
                    previous_tail = batch[-2:] if len(batch) >= 2 else batch
                    batch_lengths.append(len(batch))
                    batch_outcomes.append('failed')
                    failed_batches.append(i)
                    entry_start = start + 1
                    failed_sections.append(get_failed_section(
                        i, entry_start - 1, len(batch), "review_failed"))
                    accounting = record_checkpoint(output_path, i, total_batches, batch_size,
                                    args.context_window, all_corrected, total_stats, previous_tail,
                                    batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                    continue

                # Text-loss safety check (same bounds as contextual mode for consistency)
                passed, orig_text, corr_text, ratio = check_text_loss(batch, corrected, threshold=0.95, upper_bound=1.05)
                if not passed:
                    print(f"  WARNING: Text length mismatch (loss or gain)! Word ratio: {ratio:.2f} (acceptable range: 0.95-1.05)")
                    print(f"  Original words: {len(orig_text.split())}, Corrected words: {len(corr_text.split())}")
                    print(f"  Keeping original entries for batch {i} to prevent data corruption (will retry on next resume).")
                    all_corrected.extend(batch)
                    total_stats["batches_failed"] += 1
                    previous_tail = batch[-2:] if len(batch) >= 2 else batch
                    batch_lengths.append(len(batch))
                    batch_outcomes.append('failed')
                    failed_batches.append(i)
                    entry_start = start + 1
                    failed_sections.append(get_failed_section(
                        i, entry_start - 1, len(batch), "text_length_mismatch", ratio))
                    accounting = record_checkpoint(output_path, i, total_batches, batch_size,
                                    args.context_window, all_corrected, total_stats, previous_tail,
                                    batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                    continue

                if review_status == 'partial':
                    print(f"  PARTIAL — source-bound labels retained for batch {i}; unresolved entries will retry.")
                    all_corrected.extend(corrected)
                    total_stats["batches_failed"] += 1
                    previous_tail = corrected[-2:] if len(corrected) >= 2 else corrected
                    batch_lengths.append(len(corrected))
                    batch_outcomes.append('failed')
                    failed_batches.append(i)
                    entry_start = start
                    failed_sections.append(get_failed_section(
                        i, entry_start, len(batch), REVIEW_PARTIAL_EVENT))
                    accounting = record_checkpoint(output_path, i, total_batches, batch_size,
                                    args.context_window, all_corrected, total_stats, previous_tail,
                                    batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
                    continue

                # Diff stats
                batch_start = start
                stats = diff_entries(batch, corrected, highlight_pool, entry_offset=batch_start)

                total_stats["entries_added"] += stats["entries_added"]
                total_stats["entries_removed"] += stats["entries_removed"]

                total_stats["text_changed"] += stats["text_changed"]
                total_stats["speaker_changed"] += stats["speaker_changed"]
                total_stats["instruct_changed"] += stats["instruct_changed"]
                total_stats["entries_changed"] += stats["entries_changed"]
                total_stats["annotations_changed"] += stats["annotations_changed"]

                changes = stats["text_changed"] + stats["speaker_changed"] + stats["instruct_changed"] + stats["annotations_changed"]
                if changes > 0 or stats["entries_added"] or stats["entries_removed"]:
                    print(f"  Changes: {stats['text_changed']} text, {stats['speaker_changed']} speaker, {stats['instruct_changed']} instruct, {stats['annotations_changed']} annotations", end="")
                    if stats["entries_added"] or stats["entries_removed"]:
                        print(f", +{stats['entries_added']}/-{stats['entries_removed']} entries")
                    else:
                        print()
                else:
                    print("  No changes")

                all_corrected.extend(corrected)
                previous_tail = corrected[-2:] if len(corrected) >= 2 else corrected
                batch_lengths.append(len(corrected))
                batch_outcomes.append('ok')
                accounting = record_checkpoint(output_path, i, total_batches, batch_size,
                                args.context_window, all_corrected, total_stats, previous_tail,
                                batch_lengths, failed_batches, source_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)

            if vram_abort.is_set():
                # Some batches in this wave may have already succeeded before
                # the abort was detected (kept above, in all_corrected) -
                # only the genuinely-skipped ones and every later, untried
                # wave count as unreviewed.
                skipped_count = sum(1 for result in wave_results if result == "VRAM_SKIP")
                for remaining in remaining_batches[wave_start + len(wave_batches):]:
                    unreviewed_remainder.extend(remaining)
                    total_stats["unreviewed_rows"] += len(remaining)
                    skipped_count += 1
                total_stats["batches_skipped_vram"] = skipped_count
                total_stats["abort_stage"] = "vram_rows"
                vram_aborted = True
                break

    if args.dedupe_speakers and not vram_aborted and is_active_llm_on_this_gpu():
        if not wait_for_vram_headroom():
            if (failed_batches or unreviewed_remainder
                    or total_stats.get("unreviewed_rows") or total_stats.get("batches_failed")):
                # Rows are still unresolved. Keep the row-level disposition;
                # calling this a final-check-only abort would claim every row
                # was reviewed when some were not.
                print("Skipping final checks: some rows are still unresolved.")
            else:
                total_stats["abort_stage"] = "final_checks"
                vram_aborted = True

    if literal_policy is not None:
        ensure_literal_narration(all_corrected + unreviewed_remainder, literal_policy)
    # Keep incomplete output in the exact layout described by its checkpoint.
    # Post-processing runs only after all batches have completed successfully.
    review_complete = not vram_aborted and not failed_batches
    merge_narrators_enabled = generation_config.get("merge_narrators", False)
    narrator_merges = 0
    speakers_merged = 0
    if merge_narrators_enabled and review_complete:
        pre_merge_count = len(all_corrected)
        all_corrected, narrator_merges = merge_consecutive_narrators(all_corrected, max_merged_length=800)
        if narrator_merges > 0:
            print(f"\nPost-processing: merged {narrator_merges} consecutive narrator entries "
                  f"({pre_merge_count} -> {len(all_corrected)} entries)")
    elif not merge_narrators_enabled:
        print("\nNarrator merging: disabled (enable in Setup > Advanced)")

    # Speaker de-duplication: merge aliases that are the same character.
    # Skipped on a VRAM abort since this step makes additional LLM calls,
    # which is exactly what we're trying to avoid when VRAM is already low.
    ensure_review_not_cancelled()
    dedupe_map = {}
    staged_voice_bytes = None
    staged_alias_bytes = None
    registry_staging = ({} if ((active_review or saved_review) and args.alias_registry
                               and args.dedupe_speakers) else None)
    def observed_companion_identities():
        return {
            'aliases': get_review_sidecar_identity(getattr(args, 'alias_registry', None)),
            'voice': get_review_sidecar_identity(getattr(args, 'remap_voice_config', None))}
    post_dedupe_companions = observed_companion_identities()
    original_voice_speakers = None
    remaining_voice_speakers = set()
    if args.dedupe_speakers and not review_complete:
        print("\nSkipping speaker alias resolution until review is complete.")
    elif args.dedupe_speakers:
        print("\nResolving character aliases (merging duplicate names)...")
        dedupe_result = dedupe_speakers(
            client, model_name, all_corrected, registry_path=args.alias_registry,
            context_length=lm_status.get("context_length"), params=gen_params,
            **({'registry_staging': registry_staging} if registry_staging is not None else {}),
            stage_aliases=not (active_review or saved_review)
        )
        dedupe_map, speakers_merged, dedupe_changes = dedupe_result
        post_dedupe_companions = observed_companion_identities()
        dedupe_alias_identity = getattr(dedupe_result, 'alias_identity', None)
        dedupe_alias_expected = getattr(dedupe_result, 'alias_expected', None)
        if dedupe_alias_expected is not None:
            # The alias baseline was sampled inside the dedicated lock; a
            # later sample could belong to a different writer's change.
            post_dedupe_companions['aliases'] = dedupe_alias_expected
        if dedupe_map:
            from project import get_speaker
            original_voice_speakers = {
                speaker for entry in all_corrected if isinstance(speaker := get_speaker(entry), str)
            }
        for idx, key, new_value in dedupe_changes:
            all_corrected[idx][key] = new_value
        if dedupe_map:
            remaining_voice_speakers = {
                speaker for entry in all_corrected if isinstance(speaker := get_speaker(entry), str)
            }
        if speakers_merged > 0:
            print(f"Merged {len(dedupe_map)} alias label(s), updating {speakers_merged} entries.")
        else:
            print("No duplicate character names found.")
        if not active_review and not saved_review:
            if dedupe_alias_identity is None:
                dedupe_alias_identity = get_locked_sidecar_identity(args.alias_registry)
            if dedupe_alias_identity is not None:
                companions['aliases'] = dedupe_alias_identity
            staged_alias_bytes = getattr(dedupe_result, 'alias_bytes', None)
            preserved_voice_sources = (
                (SYSTEM_SPEAKER,)
                if any(is_bracket_system_row(entry) for entry in all_corrected)
                else ()
            )
            if dedupe_map:
                moved, voice_identity, staged_voice_bytes = _remap_voice_config(
                    args.remap_voice_config, dedupe_map, return_identity=True, strict=True,
                    expected_sha256=(companions.get('voice') or {}).get('sha256')
                    if isinstance(companions, dict) else None, stage_only=True,
                    keep_sources=preserved_voice_sources, remaining_speakers=remaining_voice_speakers,
                    original_speakers=original_voice_speakers, is_usable=is_voice_usable,
                    reviewed_entries=all_corrected)
                if voice_identity is not None:
                    companions['voice'] = voice_identity
                if moved:
                    print(f"Remapped {moved} voice config entr(y/ies) to canonical names.")

    output_entries = all_corrected + unreviewed_remainder
    output_entries = retain_literal_policy(output_entries, literal_policy)
    output_bytes = json.dumps(output_entries, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')

    output_sha256 = _entries_fingerprint(output_entries)
    if not review_complete:
        accounting = record_checkpoint(output_path, len(source_offsets), total_batches, batch_size,
                        args.context_window, all_corrected, total_stats, previous_tail,
                        batch_lengths, failed_batches, source_sha256,
                        output_sha256, writer=checkpoint_writer, source_offsets=source_offsets, literal_policy=literal_policy, execution_sha256=receipt_fingerprint, accounting=accounting)
    in_place_output = is_review_same_file(output_path, script_path)
    output_coordinates = (in_place_output and not (active_review or saved_review)
                          and output_sha256 != source_sha256)
    next_entries = output_entries if output_coordinates else entries
    next_sha256 = output_sha256 if output_coordinates else source_sha256
    next_windows = (get_review_entry_windows(next_entries, generation_config)
                    if output_coordinates else review_windows)
    retry_position = (get_verified_retry_position(
        output_path, total_batches, batch_size, args.context_window, next_entries,
        next_sha256, next_entries, receipt_fingerprint, legacy_fingerprints,
        review_windows=next_windows, published_rows=output_entries
        ) if not review_complete else None)
    checkpoint_saved = retry_position is not None
    retry_offset, retry_from_batch = retry_position if checkpoint_saved else (None, None)
    unreviewed_entries = total_stats.get("unreviewed_rows", len(unreviewed_remainder))
    post_processing_abort = total_stats.get("abort_stage") == "final_checks"
    abort_stage = total_stats.get("abort_stage", "")
    publication_withheld = not review_complete and (active_review or saved_review)

    # An incomplete review never publishes: the resumable checkpoint holds the
    # completed work, while the script, bindings, voice settings, alias registry
    # and audio stay exactly as they were. Explicit --output keeps its legacy
    # behaviour of always receiving the assembled entries.
    if publication_withheld:
        ensure_review_not_cancelled()
        print("\nReview is incomplete: the script, voice settings and audio were left unchanged.")
        if post_processing_abort and not unreviewed_entries:
            print(f"All {len(entries)} entries were reviewed; final checks did not finish.")
        elif unreviewed_entries:
            print(f"{unreviewed_entries} entries were left unreviewed.")
        if checkpoint_saved:
            print("Resume the review to apply the completed batches.")
        else:
            print("No resumable checkpoint was saved; re-run the review from the start.")
    if not review_complete and not publication_withheld:
        if post_processing_abort and not unreviewed_entries:
            print(f"All {len(entries)} entries were reviewed; final checks did not finish.")
        elif unreviewed_entries:
            print(f"{unreviewed_entries} entries were left unreviewed.")
    # Keep active script identity and old chunks in the same recoverable commit.
    # The publisher's proof is the only post-publication identity authority.
    publication_proof = None
    expected_voice_sha256 = ((companions.get('voice') or {}).get('sha256')
                             if isinstance(companions, dict) else None)
    preserved_voice_sources = (
        (SYSTEM_SPEAKER,)
        if any(is_bracket_system_row(entry) for entry in all_corrected)
        else ()
    )
    renamed_voices = 0  # The proof also counts a voice change that only followed its line (#4600, #4647).

    def remap_voices(cards, mapping):
        nonlocal renamed_voices
        remapped, renamed_voices = _remapped_voice_config(
            cards, mapping, keep_sources=preserved_voice_sources, remaining_speakers=remaining_voice_speakers,
            original_speakers=original_voice_speakers, is_usable=is_voice_usable, reviewed_entries=all_corrected)
        return remapped, renamed_voices

    if publication_withheld:
        pass
    elif active_review:
        from script_selection_binding import publish_controlled_script_edit
        ensure_review_not_cancelled()
        publication_proof = publish_controlled_script_edit(data_dir, original_script_bytes,
            output_bytes,
            voice_config_path=args.remap_voice_config, voice_mapping=dedupe_map,
            remap_voice_config=remap_voices, registry_staging=registry_staging,
            alias_registry_path=args.alias_registry,
            expected_voice_sha256=expected_voice_sha256,
            expected_source_identity=review_source_identity)
        if renamed_voices:
            print(f"Remapped {renamed_voices} voice config entr(y/ies) to canonical names.")
    elif saved_review:
        from script_selection_binding import publish_saved_script_edit
        ensure_review_not_cancelled()
        publication_proof = publish_saved_script_edit(data_dir, saved_dir, output_path, original_script_bytes,
            output_bytes,
            voice_config_path=args.remap_voice_config, voice_mapping=dedupe_map,
            remap_voice_config=remap_voices, registry_staging=registry_staging,
            alias_registry_path=args.alias_registry,
            expected_voice_sha256=expected_voice_sha256,
            expected_source_identity=review_source_identity)
        if renamed_voices:
            print(f"Remapped {renamed_voices} voice config entr(y/ies) to canonical names.")
    else:
        ensure_review_not_cancelled()
        publish_standalone_review(script_path, output_path, output_entries, companions,
            expected_companions=post_dedupe_companions,
            expected_sha256=source_sha256 if in_place else None,
            expected_source=expected_source_identity if in_place else None,
            staged_voice_bytes=staged_voice_bytes,
            staged_alias_bytes=staged_alias_bytes)
    print_pronunciation_rule_losses(getattr(publication_proof, 'pronunciation_rule_losses', ()))
    committed_companions = get_published_companion_identity(
        args, dedupe_map, registry_staging, proof=publication_proof, fallback=companions)
    committed_output_sha = (getattr(publication_proof, 'output_entries_sha256', None)
                            or output_sha256)

    # Checkpoint is only needed while a run is incomplete; clear it once the
    # full review (and any post-processing) has finished successfully.
    if review_complete:
        completion_fingerprint = get_completed_review_fingerprint(
            config, llm_config, gen_params, args, client, model_name, review_source_text,
            entries=entries, companions=committed_companions,
            prompt_language_pack=active_prompt_language_pack)
        save_completed_review_receipt(script_path, output_path, source_sha256,
            committed_output_sha, completion_fingerprint, review_pass=direction)
        if direction == 'backward':
            provenance_sha = (consumed_forward_sha256 if consumed_forward_sha256 is not None
                              else source_sha256)
        else:
            provenance_sha = source_sha256
        fact_total_changes = (total_stats["text_changed"] + total_stats["speaker_changed"]
            + total_stats["instruct_changed"] + total_stats["annotations_changed"]
            + total_stats["entries_added"] + total_stats["entries_removed"]
            + narrator_merges + speakers_merged)
        summary = {key: total_stats.get(key, 0) for key in REVIEW_SUMMARY_FIELDS}
        summary.update(narrators_merged=narrator_merges, speakers_merged=speakers_merged,
                       total_changes=fact_total_changes,
                       accounting_unverified=bool(
                           (accounting.get('metadata') or {}).get('inherited_unverified')))
        save_durable_review_fact(output_path, direction,
            build_review_fact(script_path, output_path, provenance_sha, committed_output_sha,
                completion_fingerprint, committed_companions, summary,
                settings_fingerprint=settings_fingerprint,
                consumed_forward_sha256=consumed_forward_sha256,
                consumed_forward_fingerprint=consumed_forward_fingerprint,
                parent_input_sha256=parent_input_sha256,
                parent_publication_sha256=parent_publication_sha256,
                parent_entry_count=parent_entry_count,
                entries_before=entries_before, entries_after=len(output_entries)),
            top_level={'version': 1, 'input_path': os.path.abspath(script_path),
                       'output_path': os.path.abspath(output_path), 'input_sha256': source_sha256,
                       'output_sha256': committed_output_sha, 'fingerprint': completion_fingerprint,
                       'review_pass': direction})
        clear_checkpoint(output_path)

    accounting_unverified = accounting['metadata']['inherited_unverified']
    _emit_json_marker('REVIEW_ACCOUNTING_JSON', {'inherited_unverified': accounting_unverified})
    _emit_json_marker('REVIEW_DISPOSITION_JSON', {
        'incomplete': not review_complete,
        'unreviewed_entries': unreviewed_entries,
        'post_processing_abort': post_processing_abort,
        'final_check_aborted': post_processing_abort,
        'abort_stage': abort_stage,
        'publication_withheld': publication_withheld,
        'resumable_checkpoint': checkpoint_saved,
        'retry_offset': retry_offset,
        'retry_from_batch': retry_from_batch})
    warning = get_review_accounting_warning({'accounting_unverified': accounting_unverified})
    if warning:
        print('WARNING: ' + warning)

    # Final summary
    total_changes = (total_stats["text_changed"] + total_stats["speaker_changed"] +
                     total_stats["instruct_changed"] + total_stats["annotations_changed"] + total_stats["entries_added"] +
                     total_stats["entries_removed"] + narrator_merges + speakers_merged)

    print(f"\n{'='*60}")
    print(f"Review {'complete' if review_complete else 'incomplete'}: {entries_before} -> {len(output_entries)} entries")
    partial_batches = sum(section['category'] == REVIEW_PARTIAL_EVENT for section in failed_sections)
    if partial_batches:
        print(f"  Partial label retention: {partial_batches} batch(es); unresolved review remains pending.")
        print("  Completed-batch changes below exclude those partial label edits.")
    print(f"  Text changed:    {total_stats['text_changed']}")
    print(f"  Speaker changed: {total_stats['speaker_changed']}")
    print(f"  Instruct changed:{total_stats['instruct_changed']}")
    print(f"  Annotations changed: {total_stats['annotations_changed']}")
    print(f"  Entries changed: {total_stats['entries_changed']}")
    print(f"  Entries added:   {total_stats['entries_added']}")
    print(f"  Entries removed: {total_stats['entries_removed']}")
    print(f"  Narrators merged:{narrator_merges}")
    print(f"  Speakers merged: {speakers_merged}")
    if total_stats["batches_failed"] > 0:
        print(f"  Batches failed:  {total_stats['batches_failed']}")
    if total_stats["batches_skipped_vram"] > 0:
        print(f"  Batches skipped (low GPU VRAM): {total_stats['batches_skipped_vram']}")
    print(f"  Total changes:   {total_changes}")
    print(f"{'='*60}")

    if failed_sections:
        failure_details = {
            "sections": failed_sections,
            "original_entries_preserved": not any(
                section['category'] == REVIEW_PARTIAL_EVENT for section in failed_sections),
            "checkpoint_retained": checkpoint_saved,
            "retry_from_batch": retry_from_batch,
        }
        _emit_json_marker('FAILED_SECTIONS_JSON', failure_details)

    # Emit a compact JSON line with the most notable before/after examples so the
    # web UI can show a "diff preview" without re-diffing the whole script.
    diff_highlights = {
        "text_rewrites": sorted(highlight_pool["text"], key=lambda h: h["magnitude"], reverse=True)[:5],
        "speaker_changes": highlight_pool["speaker"][:5],
    }
    if diff_highlights["text_rewrites"] or diff_highlights["speaker_changes"]:
        _emit_json_marker('DIFF_PREVIEW_JSON', diff_highlights)

    if post_processing_abort and not unreviewed_entries and not failed_sections:
        print("Stopped after all rows were reviewed: final checks did not finish.")
        print("Re-run to finish those checks when a verified checkpoint is available.")
    elif vram_aborted:
        print("Stopped early: GPU VRAM stayed too high to safely continue.")
        if checkpoint_saved:
            print(f"{unreviewed_entries} entries were left unreviewed. Free up VRAM "
                  "(e.g. close other GPU apps) and re-run to review the rest.")
        else:
            print(f"{unreviewed_entries} entries were left unreviewed; no verified "
                  "checkpoint holds the work - re-run the review from the start.")
    elif not review_complete:
        if checkpoint_saved:
            print("Review remains incomplete; unresolved batches will retry on resume.")
        else:
            print("Review remains incomplete; no verified checkpoint was saved - "
                  "re-run the review from the start.")
    elif accounting_unverified:
        print(f"Review recorded {total_changes} changes; historical counts are unverified.")
    elif total_changes == 0:
        print("No issues found -- script looks clean.")
    else:
        print(f"Fixed {total_changes} issues across {total_batches} batches.")

    if publication_withheld:
        if checkpoint_saved:
            print(f"Output withheld; the verified checkpoint holds the completed work "
                  f"and {unreviewed_entries} unreviewed row(s).")
        else:
            print("Output withheld; no verified checkpoint holds the work - re-run "
                  "the review from the start.")
    else:
        print(f"Output saved to: {get_safe_file_name(output_path)}")
    if post_processing_abort and not unreviewed_entries and not failed_sections:
        print("Task review completed with final checks unfinished - all rows were reviewed.")
    elif vram_aborted:
        if publication_withheld:
            print("Task review completed with an early VRAM-abort - some entries were left unreviewed.")
        else:
            print("Task review completed with an early VRAM-abort - some entries were saved unreviewed.")
    elif total_stats["batches_failed"] > 0:
        print(f"Task review completed with {total_stats['batches_failed']} unresolved batch(es) - complete review remains pending.")
    elif not review_complete:
        print("Task review incomplete - complete review remains pending.")
    else:
        print("Task review completed successfully.")


if __name__ == "__main__":
    startup_event('cli_imports_complete')
    try:
        main()
    except SystemExit as error:
        startup_event('cli_finished' if error.code in (0, None) else 'cli_failed', exit_code=error.code)
        if error.code not in (0, None):
            emit_review_failure(f"Review stopped with exit code {error.code}.")
        raise
    except BaseException as error:
        emit_review_failure(error)
        raise
    startup_event('cli_finished')
