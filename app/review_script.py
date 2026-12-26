if __name__ == '__main__':
    import os as _startup_os
    import sys as _startup_sys
    from pathlib import Path as _StartupPath
    from utils import get_runtime_data_dir as _startup_data_dir
    from review_startup import (ReviewStartupTrace, CURRENT as _STARTUP_CURRENT, ENV_ID, ENV_PATH,
                                get_path_free_traceback as _startup_traceback)
    _startup_path = _startup_os.environ.get(ENV_PATH) or str(_StartupPath(_startup_data_dir(str(_StartupPath(__file__).resolve().parent.parent))) / 'logs' / 'api' / 'review-startup.log')
    _startup_trace = ReviewStartupTrace(_startup_path, _startup_os.environ.get(ENV_ID))
    _STARTUP_CURRENT.set(_startup_trace)
    _startup_trace.event('cli_imports_started')
    def _startup_exception(kind, error, traceback):
        _startup_trace.event('cli_failed', error=error)
        # The task log gets file names, not the folders above them (#2869).
        _startup_sys.stderr.write(_startup_traceback(error))
    _startup_sys.excepthook = _startup_exception

import bisect
import errno
import os
import stat
from core import (llm_timeout_seconds, is_llm_on_this_gpu, get_review_accounting_warning,
                  SPEAKER_MERGE_MARKER)
import sys
import json
import re
import time
import difflib
import copy
import subprocess
import argparse
import tempfile
import threading
import unicodedata
from dataclasses import fields, replace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from config_settings import (load_app_config, get_review_labels_only, validate_review_batch_size,
                             get_llm_retry_delay_settings)
from llm_provider import (make_llm_client, make_run_client, get_run_model_binding,
                          get_run_fingerprint_identity, get_effective_authorization,
                          get_explicit_authorization, has_unresolved_authorization_reference,
                          is_authorization_header_unambiguous, resolve_client_api_key,
                          resolve_historical_api_key)
from completed_review_receipt import (REVIEW_ALGORITHM_VERSION, REVIEW_SOURCE_SPAN_ALGORITHM_VERSION,
    get_review_entries_fingerprint, get_review_sidecar_identity, is_sha256,
    read_validated_completed_review, get_review_progress_paths, get_review_receipt_path,
    save_completed_review_receipt, remove_completed_review_receipt, REVIEW_SUMMARY_FIELDS,
    load_review_receipt_document, get_durable_review_fact, read_durable_review_fact,
    build_review_fact, save_durable_review_fact, resolve_legacy_review_fact,
    invalidate_flat_review_receipt)
from llm_bench import ensure_cached_or_benchmarked_concurrency
from language_prompt_packs import (PROMPT_LANGUAGE_KEY, PROMPT_LANGUAGE_MODES,
                                   PROMPT_LANGUAGE_PACK_KEY, append_review_pack,
                                   get_language_pack_fingerprint, is_default,
                                   resolve_active_language_pack, validate_prompt_language_mode)
from review_prompts import (REVIEW_SYSTEM_PROMPT, REVIEW_USER_PROMPT,
                            REVIEW_TEMPLATE_FIELDS, validate_active_review_user_prompt)
from generate_script import LLMGenParams, call_llm_for_entries, call_llm_for_object, print_pronunciation_rule_losses
from script_selection_binding import MAX_SOURCE_BINDING_HOPS, get_bound_source_path
from literal_policy import (get_literal_policy, get_literal_policy_identity,
                            get_strip_front_matter_choices,
                            ensure_literal_narration, retain_literal_policy,
                            get_word_identity, get_scope_coverage_digest,
                            get_scope_coverage_intervals, is_scope_cut_proof, get_scope_identity,
                            is_literal_marker_lineage, SCRIPT_POLICY_KEY)
from literal_fidelity import audit_literal_words, iter_literal_words
from lora_evidence import get_tts_model_settings
from lmstudio_settings import (ensure_ideal_settings, get_active_llm_config,
                               get_current_status, get_effective_max_tokens)
from lmstudio_settings import get_failover_llm_config
from generation_checkpoint_deltas import GenerationCheckpointDeltas, load_generation_checkpoint_document
from generation_checkpoint_shards import remove_generation_shard_checkpoint, get_generation_checkpoint_artifacts
from voice_config_store import _MAX_VOICE_CONFIG_DEPTH, _json_nesting_exceeds, is_voice_config_depth_exceeded
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from json_metadata import safe_load_json
from utils import file_lock, atomic_json_write, run_rocm_smi_json, get_runtime_data_dir, get_app_config_path
from speaker_identity import (get_case_folded,
                              get_normalized_speaker_label,
                              resolve_alias_source,
                              resolve_speaker_label, get_validated_alias_map,
                              is_group_speaker_label,
                              is_speaker_merge_allowed, get_resolved_speaker_merge_map,
                              get_validated_alias_graph, get_safe_alias_proposals)


from review_startup import (event as startup_event, bind_current as bind_startup_trace, record_failure,
                            record_run_info, record_run_refusal, bind_run_context, get_provider_mode,
                            get_safe_model_name, get_safe_file_name, get_safe_error,
                            get_path_free_text)
from bracket_roles import (BRACKET_ROLE_FIELD, SYSTEM_SPEAKER, is_bracket_system_row)
from dialogue_spans import get_source_span_fragments, SourceSpanError

# ── GPU VRAM watchdog ────────────────────────────────────────────────────────
# A long batch review run can grow VRAM usage (KV cache + other GPU apps) until
# the driver runs out of memory and crashes the whole display server. Before
# each batch we check headroom and pause/abort rather than let that happen.

VRAM_WARN_THRESHOLD = 0.90  # pause once VRAM usage crosses this fraction
VRAM_MAX_WAIT = 180         # seconds to wait for headroom before giving up
VRAM_POLL_INTERVAL = 15     # seconds between checks while waiting
MAX_REVIEW_SCRIPT_BYTES = 512 * 1024**2
MAX_REVIEW_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH
# A checkpoint holds the script rows one level deeper than the script itself.
MAX_REVIEW_CHECKPOINT_DEPTH = MAX_REVIEW_JSON_DEPTH + 1


def _loads_bounded_json(raw, *, limit=MAX_REVIEW_JSON_DEPTH):
    """Decode JSON and reject container nesting deeper than `limit`."""
    try:
        return loads_bounded(raw, max_depth=limit)
    except RecursionError as error:
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        ) from error


def _load_bounded_checkpoint_document(path, *, limit=MAX_REVIEW_CHECKPOINT_DEPTH):
    """Load a checkpoint document and reject container nesting deeper than `limit`."""
    try:
        data = load_generation_checkpoint_document(path)
    except RecursionError as error:
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        ) from error
    if _json_nesting_exceeds(data, limit):
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        )
    return data


def _read_review_script_bytes(path):
    """Read one exact regular file without following an alias or blocking FIFO."""
    before = os.lstat(path)
    version = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
               before.st_ctime_ns, before.st_mode, before.st_nlink)
    if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
            or not 0 <= before.st_size <= MAX_REVIEW_SCRIPT_BYTES):
        raise ValueError('Review input must be a bounded regular file without aliases')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(descriptor, 'rb') as handle:
        opened = os.fstat(handle.fileno())
        opened_version = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns,
                          opened.st_ctime_ns, opened.st_mode, opened.st_nlink)
        if opened_version != version:
            raise ValueError('Review input changed while opening')
        raw = handle.read(before.st_size + 1)
        after = os.fstat(handle.fileno())
        after_version = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                         after.st_ctime_ns, after.st_mode, after.st_nlink)
        if len(raw) != before.st_size or after_version != version:
            raise ValueError('Review input changed while reading')
    current = os.lstat(path)
    current_version = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns,
                       current.st_ctime_ns, current.st_mode, current.st_nlink)
    if current_version != version:
        raise ValueError('Review input changed while reading')
    return raw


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
            capture_output=True, text=True, timeout=5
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


# ── Resume support ───────────────────────────────────────────────────────────
# A long batch review run that stops early (VRAM, crash, kill) checkpoints its
# progress so the next run can pick up where it left off instead of redoing
# every batch from scratch.

def _checkpoint_path(output_path):
    return get_review_progress_paths(output_path)[0]


def get_verified_checkpoint(output_path, execution_sha256, input_sha256, output_sha256):
    """Read a checkpoint only when it is whole and bound to this exact run."""
    path = _checkpoint_path(output_path)
    if not os.path.exists(path):
        return None
    try:
        data = _load_bounded_checkpoint_document(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (data.get("execution_sha256") != execution_sha256
            or data.get("source_sha256") != input_sha256
            or data.get("output_sha256") != output_sha256):
        return None
    return data


_entries_fingerprint = get_review_entries_fingerprint


# Contextual review's extra context is measured either in whole entries or in
# characters of entry text. These are the one limit/definition shared by the
# HTTP routes and the CLI; see get_validated_context_setting and
# get_review_context_neighbors below.
CONTEXT_MODE_ENTRIES = 'entries'
CONTEXT_MODE_CHARS = 'chars'
CONTEXT_ENTRY_MAX = 100
CONTEXT_CHAR_MAX = 1000000
DEFAULT_CONTEXT_ENTRIES = 4
DEFAULT_CONTEXT_CHARS = 2000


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


def get_review_context_from_args(args):
    """Return (mode, value) for a review run, from its parsed CLI arguments.

    --context-chars takes precedence; --context-window keeps its old entries
    meaning. getattr keeps fake args in older tests working unchanged.
    """
    chars = getattr(args, 'context_chars', 0) or 0
    if chars > 0:
        return CONTEXT_MODE_CHARS, chars
    return CONTEXT_MODE_ENTRIES, args.context_window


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


def get_review_batching(generation_config):
    """Return (batch_size, target_chars): the one authority for review batching.

    Every reader of review batching (the checkpoint identity, both request
    loops and the call-count estimate in the review route) goes through here,
    so they cannot disagree about how a config chunks entries. The packing
    itself is delegated to three_pass_generate.iter_entry_windows. The
    batch-size rule is config_settings.validate_review_batch_size, which
    GenerationConfig also applies, so a save and a review cannot disagree.
    """
    batch_size = validate_review_batch_size(generation_config.get("review_batch_size", 25))
    target_chars = generation_config.get("review_target_chars", 0)
    if (isinstance(target_chars, bool) or not isinstance(target_chars, int)
            or not 0 <= target_chars <= 1000000):
        raise ValueError("generation.review_target_chars must be an integer between 0 and 1000000")
    return batch_size, target_chars


def get_review_entry_windows(entries, generation_config):
    """Return (start, end) pairs for each review request, in source-index space.

    Reuses the Step 2 windowing so review cannot develop a second accumulator:
    whole entries only, the next entry that would exceed the target starts a
    new window, and an entry larger than the target goes alone. The import is
    local because three_pass_generate imports normalize_text from this module.
    """
    from three_pass_generate import iter_entry_windows
    batch_size, target_chars = get_review_batching(generation_config)
    return [(window[0][0], window[-1][0] + 1)
            for window in iter_entry_windows(entries, batch_size, target_chars)]


class ReviewResumeMisaligned(ValueError):
    """A saved review offset is not a batch boundary for the current settings.

    The status UI needs a machine-readable reason to offer Start over; deriving
    it from the exception message would drift as soon as the wording changes.
    """


def get_review_remaining_windows(review_windows, entries, resume_offset):
    """Return the windows a resumed review still owes, never losing entries.

    A checkpoint only records how many source entries were consumed, not which
    request boundaries they belonged to. If that offset is not a window start,
    the saved progress cannot be mapped onto this run's batching: filtering by
    ``start >= resume_offset`` would drop the window containing the offset and
    those entries would be neither reviewed nor reported. Refuse instead, with
    an instruction to start over.
    """
    if (0 < resume_offset < len(entries)
            and resume_offset not in {start for start, _ in review_windows}):
        raise ReviewResumeMisaligned(
            f"Review checkpoint resumes at entry {resume_offset + 1}, which is not a "
            f"batch boundary for the current review settings. Entries cannot be mapped "
            f"safely to requests; start the review over instead of resuming it.")
    return [bounds for bounds in review_windows if bounds[0] >= resume_offset]


def _wire_authorization_digest(profile):
    """Versioned digest of the credential actually sent, never its plaintext."""
    if (profile or {}).get("transport") == "manual":
        return "manual-v1"
    return get_review_entries_fingerprint({
        "version": 1,
        "authorization": get_effective_authorization(profile),
    })


def _has_bracket_role_entries(entries):
    return any(
        isinstance(entry, dict) and entry.get(BRACKET_ROLE_FIELD) in ('system', 'speech')
        for entry in (entries or ())
    )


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
    if labels_only or mode == "off" or not is_default(custom, (REVIEW_SYSTEM_PROMPT,)):
        return custom or REVIEW_SYSTEM_PROMPT, None
    sys_prompt = REVIEW_SYSTEM_PROMPT
    if not sys_prompt:
        return custom or sys_prompt, None
    pack = resolve_active_language_pack(mode, source_text=source_text)
    if pack is None:
        return sys_prompt, None
    return append_review_pack(sys_prompt, pack), get_language_pack_fingerprint(pack)


def get_completed_review_fingerprint(config, llm_config, params, args, client, model_name, source_text=None,
                                      *, entries=(), legacy=False, companions=None,
                                      prompt_language_pack=None):
    generation_config = config.get('generation') or {}
    batch_size, target_chars = get_review_batching(generation_config)
    profiles = []
    for profile in (llm_config, get_failover_llm_config(config)):
        profiles.append({key: value for key, value in profile.items()
                         if key not in ('concurrency', 'concurrency_for', 'concurrency_environment',
                                        'concurrency_revision')})
        # The receipt must describe the key the client for this profile really
        # uses, not force a credential resolution the client itself skips (a
        # Manual profile has no SDK key) or collapse an omitted legacy key into
        # a blank one. resolve_client_api_key is the same helper make_llm_client
        # uses, so a profile the client accepts can never fail fingerprinting.
        # `legacy` rebuilds the pre-fix digest for local matching only. The old
        # resolver inherited OPENAI_API_KEY for ANY empty key, regardless of
        # endpoint; no value it returns here is ever used for a request.
        if legacy:
            profiles[-1]['resolved_api_key'] = resolve_historical_api_key(profile.get('api_key'))
        else:
            profiles[-1]['resolved_api_key'] = resolve_client_api_key(profile)
    identity = {'algorithm': REVIEW_ALGORITHM_VERSION, 'profiles': profiles,
        'model_binding': get_run_model_binding(client, model_name),
        'review_response_contract': get_review_response_contract(params),
        'params': {field.name: getattr(params, field.name) for field in fields(params) if field.compare
                   and (field.name != 'literal_source_preserving' or params.literal_source_preserving)
                   and (field.name != 'review_labels_only' or params.review_labels_only)},
        'context_window': args.context_window, 'dedupe_speakers': args.dedupe_speakers,
        'merge_narrators': generation_config.get('merge_narrators', False),
        'batch_size': batch_size,
        'aliases': (companions.get('aliases') if companions is not None
                    else get_review_sidecar_identity(args.alias_registry)),
        'voice_config': (companions.get('voice') if companions is not None
                         else get_review_sidecar_identity(args.remap_voice_config))}
    # Add the key only when opted in, so default (0) configs keep the exact
    # same receipt identity as before this setting existed.
    if target_chars:
        identity['review_target_chars'] = target_chars
    # The default (entries mode) already varies context_window in the identity
    # above. Characters mode is new, so its keys are added only when selected.
    context_mode, context_value = get_review_context_from_args(args)
    if context_mode == CONTEXT_MODE_CHARS:
        identity['context_mode'] = context_mode
        identity['context_chars'] = context_value
    # A backward ("hindsight") pass is a different review even when every
    # other setting matches: add a direction key only for it, so a forward
    # checkpoint/receipt can never validate a backward run while the default
    # and forward identity stay byte-identical to before this key existed.
    if getattr(args, 'review_pass', 'forward') == 'backward':
        identity['review_pass'] = 'backward'
    if source_text is not None or is_review_source_span_script(entries):
        identity['algorithm'] = REVIEW_SOURCE_SPAN_ALGORITHM_VERSION
        identity['review_source_sha256'] = (get_review_entries_fingerprint(source_text)
                                            if source_text is not None else None)
    # Bind the bracket-role prompt rule only for books that carry bracket_role
    # rows so plain books keep their exact default fingerprint while bracket
    # books never resume or reuse a pre-fix checkpoint/receipt (#2989).
    if _has_bracket_role_entries(entries):
        identity['review_bracket_role_rule'] = REVIEW_BRACKET_ROLE_RULE
    if prompt_language_pack is not None:
        identity[PROMPT_LANGUAGE_PACK_KEY] = prompt_language_pack
    if not legacy:
        # Bind the current identity to the credential that actually goes on the
        # wire. Rotating a referenced secret must invalidate receipts and
        # checkpoints, even when the profile config text did not change. The
        # historical digest keeps the old shape so pre-fix evidence can still be
        # matched when equivalence is provable.
        identity['wire_authorization_digest_v1'] = [
            _wire_authorization_digest(p)
            for p in (llm_config, get_failover_llm_config(config))]
    # Store only a digest, never profile credentials or private headers.
    return get_review_entries_fingerprint(get_run_fingerprint_identity(identity))


def _legacy_dispatch_is_equivalent(profile):
    """True when the old digest's credential cannot have changed dispatch.

    The fingerprint identity drops ``failover_used``, so neither a receipt nor a
    checkpoint can prove a secondary was unused. Equivalence of the effective
    Authorization is the only portable evidence: a Manual profile sends no SDK
    key at all, and an explicit header wins over an unrelated api_key in both
    eras. A changed secondary credential must refuse, not be excused by this
    run's client flag.
    """
    profile = profile or {}
    if profile.get("transport") == "manual":
        # Manual dispatches no HTTP at all: a retained Authorization header is
        # inert, even if it is still an env reference or ambiguously spelled.
        return True
    if not is_authorization_header_unambiguous(profile):
        return False
    if has_unresolved_authorization_reference(profile):
        return False
    try:
        explicit = get_explicit_authorization(profile)
        historical = explicit
        if historical is None:
            key = resolve_historical_api_key(profile.get("api_key"))
            historical = f"Bearer {key}" if key else None
        return historical == get_effective_authorization(profile)
    except Exception:
        return False


def get_legacy_review_fingerprint(config, llm_config, params, args, client, model_name,
                                  source_text=None, *, entries=(), companions=None,
                                  prompt_language_pack=None):
    """The historical credential digest for the current contract, else None.

    ``resolve_client_api_key`` replaced the old resolver in the receipt. The old
    digest can be reused only when it describes the same dispatched credential:
    a Manual primary sends no SDK key, and an unchanged (or explicitly headed)
    secondary has the same credential in both eras. A changed secondary could
    have received the historical ambient key, and the digest cannot prove it was
    unused, so refuse. No historical credential reaches a client, probe or log.
    """
    primary = llm_config or {}
    if not _legacy_dispatch_is_equivalent(primary):
        return None
    secondary = get_failover_llm_config(config)
    if secondary and not _legacy_dispatch_is_equivalent(secondary):
        return None
    try:
        historical_digest = get_completed_review_fingerprint(
            config, llm_config, params, args, client, model_name, source_text,
            entries=entries, legacy=True, companions=companions,
            prompt_language_pack=prompt_language_pack)
        current_digest = get_completed_review_fingerprint(
            config, llm_config, params, args, client, model_name, source_text,
            entries=entries, companions=companions,
            prompt_language_pack=prompt_language_pack)
    except Exception:
        return None
    return historical_digest if historical_digest != current_digest else None


def get_review_settings_fingerprint(config, llm_config, params, args, client, model_name,
                                     source_text, entries, *, prompt_language_pack=None):
    """Direction- and companion-invariant identity of the execution settings.

    A backward pass is the same review under a different direction label, and a
    shared registry can legitimately evolve across a batch. Neither may change
    the answer to "was this the same model and settings?". Model, prompts,
    batching and source identity still participate, so changing any of them
    invalidates both directions.
    """
    neutral = copy.copy(args)
    neutral.review_pass = 'forward'
    neutral.alias_registry = None
    neutral.remap_voice_config = None
    return get_completed_review_fingerprint(
        config, llm_config, params, neutral, client, model_name, source_text,
        entries=entries, prompt_language_pack=prompt_language_pack)


REVIEW_EDIT_COUNTERS = ('text_changed', 'speaker_changed', 'instruct_changed', 'annotations_changed',
                        'entries_changed', 'entries_added', 'entries_removed')


def get_review_companion_identity(args):
    """Post-publication identity of the shared registry/voice companions."""
    return {
        'aliases': get_review_sidecar_identity(getattr(args, 'alias_registry', None)),
        'voice': get_review_sidecar_identity(getattr(args, 'remap_voice_config', None)),
    }


def get_published_companion_identity(args, dedupe_map, registry_staging, proof=None,
                                      fallback=None):
    """Companion digests from the exact bytes the publisher committed.

    Only a publication proof captured under the publisher's locks is trusted.
    On the standalone write path the caller supplies the companion snapshot
    taken at the start of this run; a mutable path is never re-read after the
    output commit to lend its identity to a fact.
    """
    if proof is not None and isinstance(getattr(proof, 'companions', None), dict):
        return dict(proof.companions)
    if fallback is not None:
        return dict(fallback)
    return get_review_companion_identity(args)


def get_coherent_output_snapshot(output_path, expected_sha256=None):
    """Return (digest, count, exact bytes) from one read of the current output.

    The exact bytes are the authentication anchor for completion reuse: a later
    read that re-hashes to the same entry digest is not proof that nothing was
    edited (key order does not change the digest), so reuse must compare bytes.
    When the input and output are the same file, ``expected_sha256`` is the
    digest of the input observation; a disagreement means the file changed
    between observations and no completion may be inferred from that pair.
    """
    try:
        with open(output_path, 'rb') as stream:
            raw = stream.read()
        published = _loads_bounded_json(raw.decode('utf-8'))
        if not isinstance(published, list) or not published:
            return None
        digest = get_review_entries_fingerprint(published)
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        return None
    if expected_sha256 is not None and digest != expected_sha256:
        return None
    return digest, len(published), raw


def get_reusable_review_completion(input_path, output_path, input_sha256, output_sha256,
                                   fingerprint, legacy_fingerprints, direction, companions,
                                   *, settings_fingerprint=None, backward_fingerprint=None,
                                   output_entry_count=None):
    """Return (matched, reason, summary, unverified, legacy_fact) from the receipt.

    The child is the only authority on execution identity. A fact is accepted
    only when strict-valid, bound to these exact paths, the current published
    bytes/companions and the current settings, and not superseded by an active
    same-direction checkpoint. A forward completion is additionally preserved
    across a shared-registry transition only through a backward proof bound to
    that exact forward publication, the exact requested paths and source, the
    current output layout, the backward execution identity and the companions.
    """
    acceptable = {fingerprint, *(item for item in legacy_fingerprints if isinstance(item, str))}
    in_place = is_review_same_file(input_path, output_path)
    document = load_review_receipt_document(output_path)
    checkpoint_path = get_review_progress_paths(output_path)[0]

    def read_checkpoint():
        # Canonical replay: an indexed delta checkpoint stores its current state
        # in shards, so a raw read of the header cannot authenticate a run.
        try:
            return _load_bounded_checkpoint_document(checkpoint_path)
        except (OSError, ValueError, TypeError):
            return None

    def with_counts(fact):
        return {**fact['summary'], 'entries_before': fact.get('entries_before', 0),
                'entries_after': fact.get('entries_after', 0)}

    def direct_hit(fact, checkpoint):
        if fact is None or (checkpoint is not None
                and checkpoint.get('execution_sha256') in acceptable):
            return False
        if (not is_review_recorded_path(fact.get('input_path'), input_path)
                or not is_review_recorded_path(fact.get('output_path'), output_path)
                or fact.get('fingerprint') not in acceptable
                or fact.get('settings_fingerprint') != settings_fingerprint
                or fact.get('output_sha256') != output_sha256
                or fact.get('companions') != companions):
            return False
        if not in_place and fact.get('input_sha256') != input_sha256:
            return False
        return True

    def bound_to_forward(proof, forward, *, completed):
        """Validate a backward proof against this exact forward request.

        The forward fact must name the requested paths; the backward proof must
        carry its own source digest (the bytes it consumed, separate from the
        forward output digest), the current output layout, the backward
        execution identity and the same companions. Nothing may be inferred
        from a mutable path re-read after either pass published.
        """
        if not isinstance(proof, dict) or not isinstance(forward, dict):
            return False
        if in_place and output_sha256 is None:
            return False
        if not completed and not are_review_checkpoint_coordinates_valid(
                proof, validate_lengths=False):
            return False
        if (not is_review_recorded_path(forward.get('input_path'), input_path)
                or not is_review_recorded_path(forward.get('output_path'), output_path)):
            return False
        if (proof.get('settings_fingerprint') != forward.get('settings_fingerprint')
                or settings_fingerprint is None
                or proof.get('settings_fingerprint') != settings_fingerprint
                or proof.get('consumed_forward_sha256') != forward.get('output_sha256')
                or proof.get('consumed_forward_fingerprint') != forward.get('fingerprint')):
            return False
        if proof.get('companions') != companions:
            return False
        proof_execution = (proof.get('fingerprint') if completed
                           else proof.get('execution_sha256'))
        if proof_execution is None or proof_execution != backward_fingerprint:
            return False
        proof_source = proof.get('input_sha256') if completed else proof.get('source_sha256')
        if proof_source != forward.get('output_sha256'):
            # A published partial backward restart keeps its original source
            # digest separately; the validated parent pair identifies the same
            # forward publication even after the in-place bytes moved on.
            if (proof.get('parent_publication_sha256') != forward.get('output_sha256')
                    or proof.get('consumed_forward_sha256') != forward.get('output_sha256')
                    or proof.get('consumed_forward_fingerprint') != forward.get('fingerprint')):
                return False
        if in_place:
            # An explicit in-place partial backward publishes its edited prefix.
            # Its digest and validated layout must match the checkpoint while
            # the forward parent stays bound separately by proof_source.
            retained = proof.get('all_corrected') or []
            accepted = proof.get('accepted_output_count', len(retained))
            published_partial = (not completed
                and is_sha256(proof.get('output_sha256'))
                and input_sha256 == proof.get('output_sha256')
                and output_entry_count is not None
                and type(accepted) is int and 0 <= accepted <= output_entry_count
                and sum(proof.get('batch_lengths') or []) == accepted)
            if (not published_partial
                    and input_sha256 != (proof.get('output_sha256') if completed else proof_source)):
                return False
        else:
            if input_sha256 != forward.get('input_sha256'):
                return False
            if output_sha256 != (proof.get('output_sha256') if completed else proof_source):
                return False
        if completed:
            if proof.get('output_sha256') != output_sha256:
                return False
            parent_count = proof.get('parent_entry_count', proof.get('entries_before'))
            if output_entry_count is not None and (
                    parent_count != forward.get('entries_after')
                    or proof.get('entries_after') != output_entry_count):
                return False
        return True

    checkpoint = read_checkpoint()
    fact = get_durable_review_fact(document, direction)
    if direct_hit(fact, checkpoint):
        return True, f'verified {direction} review is still bound to this book', with_counts(fact), \
            fact['summary']['accounting_unverified'], None

    if direction == 'forward' and fact is not None:
        backward = get_durable_review_fact(document, 'backward')
        if (backward is not None and backward_fingerprint is not None
                and bound_to_forward(backward, fact, completed=True)):
            return True, 'verified backward pass consumed this forward publication', \
                with_counts(fact), fact['summary']['accounting_unverified'], None
        if checkpoint is not None and bound_to_forward(checkpoint, fact, completed=False):
            return True, 'verified backward checkpoint consumes this forward publication', \
                with_counts(fact), fact['summary']['accounting_unverified'], None

    facts = document.get('facts') if isinstance(document, dict) else None
    if not isinstance(facts, dict) or not facts:
        matched, reason, identity = read_validated_completed_review(
            input_path, output_path, input_sha256, fingerprint, legacy_fingerprints,
            companions=companions)
        recorded_direction = document.get('review_pass', 'forward') if isinstance(document, dict) else None
        if matched and recorded_direction == direction:
            resolved = resolve_legacy_review_fact(
                input_path, output_path, identity['input_sha256'], identity['output_sha256'],
                fingerprint, direction, companions=identity['companions'],
                settings_fingerprint=settings_fingerprint,
                entries_after=identity['output_entry_count'] or 0)
            return True, reason + ' (legacy proof; original counts unavailable)', \
                with_counts(resolved), True, resolved
    return False, 'no verified completion for this direction', None, False, None


def get_review_edit_counts(stats, *, required=True):
    """Read native edit counters without coercing unavailable values to zero."""
    for key in REVIEW_EDIT_COUNTERS:
        if key in stats and (type(stats[key]) is not int or stats[key] < 0):
            raise ValueError(f"Saved review counter {key} is unreadable; checkpoint preserved.")
    if any(key not in stats for key in REVIEW_EDIT_COUNTERS):
        if required:
            raise ValueError("Saved review edit counters are unavailable; checkpoint preserved.")
        return None
    return {key: stats[key] for key in REVIEW_EDIT_COUNTERS}


def are_review_checkpoint_coordinates_valid(data, validate_lengths=True):
    """One structural check for every persisted coordinate before any use.

    A missing length list keeps the legacy single-batch rebuild path. Present
    lengths, source offsets and failed-batch indices must be typed and coherent
    with their container before they may drive a slice, rewind or reuse proof.
    """
    count = data.get('completed_batches')
    corrected = data.get('all_corrected')
    if type(count) is not int or count < 0 or not isinstance(corrected, list):
        return False
    if count == 0 and corrected:
        return False
    lengths = data.get('batch_lengths')
    if lengths is not None:
        if not isinstance(lengths, list):
            return False
        if any(type(length) is not int or length < 0 for length in lengths):
            return False
        historic_count = data.get('historic_batch_count')
        expected_lengths = (count - historic_count + 1
                            if type(historic_count) is int and historic_count > 0
                            else count)
        if lengths and len(lengths) != expected_lengths:
            return False
        if validate_lengths and lengths and sum(lengths) != len(corrected):
            return False
    offsets = data.get('source_offsets')
    if offsets is not None:
        historic = data.get('historic_batch_count')
        expected_offsets = (count - historic + 1
                            if type(historic) is int and historic > 0 else count)
        if (not isinstance(offsets, list) or len(offsets) != expected_offsets
                or any(type(offset) is not int or offset <= 0 for offset in offsets)
                or offsets != sorted(offsets)):
            return False
    failed = data.get('failed_batches')
    if failed is not None:
        if (not isinstance(failed, list) or len(set(map(str, failed))) != len(failed)
                or any(type(index) is not int or index < 1 or index > count
                       for index in failed)):
            return False
    return True


def is_review_checkpoint_evidence_valid(data, *, source_rows=None, published_rows=None,
                                        review_windows=None, batch_size=None):
    """Validate the whole checkpoint against real source windows or output prefix.

    Original-source coordinates and published-output coordinates are separate:
    source offsets must match the canonical windows for the completed batches,
    while published coordinates must agree with the retained output prefix and
    the saved interior batch contributions. Missing/unknown historic lengths are
    tolerated only where a cumulative boundary is provable.
    """
    if not are_review_checkpoint_coordinates_valid(data, validate_lengths=False):
        return False
    count = data['completed_batches']
    corrected = data['all_corrected']
    lengths = data.get('batch_lengths') or []
    offsets = data.get('source_offsets')
    accounting = data.get('review_accounting')
    historical = data.get('historic_batch_count')
    expected_lengths = (count - historical + 1
                        if type(historical) is int and historical > 0 else count)
    source_digest = _entries_fingerprint(source_rows) if source_rows is not None else None
    in_source_space = (source_digest is not None
                       and source_digest == data.get('source_sha256')
                       and source_digest != data.get('output_sha256'))
    if in_source_space:
        if count == 0:
            return True
        if not offsets or len(offsets) != expected_lengths:
            return False
        if review_windows and len(offsets) == count:
            expected = [end for _start, end in review_windows[:count]]
            if len(expected) != count or offsets != expected:
                return False
        retained = data.get('retained_sha256')
        if is_sha256(retained):
            if retained != get_review_entries_fingerprint(corrected):
                return False
        else:
            # Older writers may carry a publication digest even when they
            # did not record individual batch lengths. Resume only if it
            # proves the retained rows assembled with the remaining source.
            recorded_sha = data.get('output_sha256')
            if not is_sha256(recorded_sha):
                return False
            assert source_rows is not None
            assembled = corrected + source_rows[offsets[-1]:]
            if get_review_entries_fingerprint(assembled) != recorded_sha:
                return False
    if published_rows is not None and not in_source_space:
        if not lengths:
            # Unknown historic output prefix: the retained rows are still the
            # provable cumulative boundary of the published output.
            return (bool(offsets) and len(offsets) == count
                    and _entries_fingerprint(corrected)
                    == _entries_fingerprint(published_rows[:len(corrected)]))
        total = sum(lengths)
        if total != len(corrected) or total > len(published_rows):
            return False
        if (_entries_fingerprint(corrected)
                != _entries_fingerprint(published_rows[:total])):
            return False
    contributions = data.get('review_batch_contributions')
    failed = set(data.get('failed_batches') or [])
    outcomes = data.get('batch_outcomes')
    structured = (isinstance(contributions, list) and len(contributions) == count
                  and all(isinstance(row, dict) and type(row.get('output_length')) is int
                          and (offsets is None or type(row.get('source_end')) is int)
                          for row in contributions))
    unowned = isinstance(accounting, dict) and accounting.get('mode') == 'unowned'
    if (lengths and not structured and (outcomes is not None or unowned)
            and (count > 1 or failed) and historical is None):
        return False
    if failed and outcomes is None and unowned:
        return False
    accounting = data.get('review_accounting')
    recorded_failures = (data.get('total_stats') or {}).get('batches_failed', 0)
    if ((failed or recorded_failures) and outcomes is None and isinstance(accounting, dict)
            and recorded_failures != len(failed)):
        return False
    if failed and outcomes is None and isinstance(accounting, dict) and structured:
        first_zero = next((index + 1 for index, row in enumerate(contributions)
                           if all(not row.get(key, 0) for key in REVIEW_EDIT_COUNTERS)), None)
        if first_zero is not None and first_zero != min(failed):
            return False
    if structured:
        # These contributions can corroborate the cumulative retained
        # boundary even when an older checkpoint omits batch_lengths. Do
        # not use them as replacement rewind coordinates.
        contribution_lengths = [row['output_length'] for row in contributions]
        if (len(contribution_lengths) != expected_lengths
                or any(length < 0 for length in contribution_lengths)
                or sum(contribution_lengths) != len(corrected)
                or (lengths and lengths != contribution_lengths)):
            return False
        for index, row in enumerate(contributions):
            if offsets is not None and row['source_end'] != offsets[index]:
                return False
        if outcomes is not None:
            if (not isinstance(outcomes, list) or len(outcomes) != count
                    or any(status not in ('ok', 'failed', 'skipped') for status in outcomes)
                    or {i + 1 for i, status in enumerate(outcomes) if status == 'failed'}
                    != failed):
                return False
    return True


def is_review_accounting_coordinates(count, offsets, lengths, source_count, output_count):
    if (type(count) is not int or count < 0 or type(source_count) is not int or source_count < 0
            or not isinstance(offsets, list) or not isinstance(lengths, list)
            or len(offsets) != count or len(lengths) != count
            or any(type(value) is not int or value < 0 for value in offsets + lengths)):
        return False
    return (all(left < right for left, right in zip([0] + offsets, offsets))
            and (not offsets or offsets[-1] <= source_count)
            and sum(lengths) == output_count)


def get_review_contribution(source_end, output_length, counts):
    return {'source_end': source_end, 'output_length': output_length, **counts}


def get_review_checkpoint_accounting(data, entries, keep_count, *, migrated=False):
    """Bind counters before native rewind, independently of content acceptance."""
    counts = get_review_edit_counts(data['total_stats'], required=False)
    source_hash = _entries_fingerprint(entries)
    same_source = source_hash == data.get('source_sha256')
    count, lengths = data['completed_batches'], data['batch_lengths']
    offsets = data.get('source_offsets')
    old = data.get('review_accounting')
    rows = data.get('review_batch_contributions')
    valid = (counts is not None and isinstance(old, dict) and type(old.get('version')) is int
             and old.get('version') == 1 and isinstance(old.get('source_sha256'), str)
             and old.get('mode') == 'owned' and type(old.get('inherited_unverified')) is bool
             and old.get('source_sha256') == data.get('source_sha256')
             and type(keep_count) is int and 0 <= keep_count <= count
             and all(type(index) is int and 1 <= index <= count for index in data['failed_batches'])
             and is_review_accounting_coordinates(count, offsets, lengths,
                 old.get('source_entry_count'), len(data['all_corrected']))
             and isinstance(rows, list) and len(rows) == count)
    inherited = old.get('inherited') if isinstance(old, dict) else None
    if valid:
        try:
            valid = (isinstance(inherited, dict) and set(inherited) == set(REVIEW_EDIT_COUNTERS)
                     and get_review_edit_counts(inherited) is not None)
            for index, row in enumerate(rows):
                valid = (valid and isinstance(row, dict)
                         and set(row) == set(REVIEW_EDIT_COUNTERS) | {'source_end', 'output_length'}
                         and type(row['source_end']) is int and type(row['output_length']) is int
                         and row['source_end'] == offsets[index]
                         and row['output_length'] == lengths[index]
                         and get_review_edit_counts(row) is not None
                         and (index + 1 not in data['failed_batches']
                              or not any(row[key] for key in REVIEW_EDIT_COUNTERS)))
            valid = valid and all(inherited[key] + sum(row[key] for row in rows) == counts[key]
                                  for key in REVIEW_EDIT_COUNTERS)
        except (KeyError, TypeError, ValueError):
            valid = False
    if same_source and valid and old['source_entry_count'] != len(entries):
        valid = False
    if valid and same_source:
        contributions = copy.deepcopy(rows[:keep_count])
        inherited = dict(inherited)
        counts = {key: inherited[key] + sum(row[key] for row in contributions)
                  for key in REVIEW_EDIT_COUNTERS}
        owned = True
    else:
        # Incoming output already contains ALL prior edits, even past a failure.
        # Legacy counters have no removable ownership; retain them as inherited.
        inherited = dict(counts or {})
        incoming_offsets = offsets
        if not same_source:
            incoming_offsets, end = [], 0
            for length in lengths:
                if type(length) is not int or length < 0:
                    break
                end += length
                incoming_offsets.append(end)
        owned = (counts is not None and type(keep_count) is int and 0 <= keep_count <= count
                 and (keep_count == 0 or
            is_review_accounting_coordinates(count, incoming_offsets, lengths,
                                              len(entries), len(data['all_corrected']))))
        zero = {key: 0 for key in REVIEW_EDIT_COUNTERS}
        can_record = (owned or (counts is not None and len(incoming_offsets) >= keep_count
                                and len(lengths) >= keep_count
                                and all(type(length) is int for length in lengths[:keep_count])))
        contributions = ([get_review_contribution(incoming_offsets[i], lengths[i], zero)
                           for i in range(keep_count)] if can_record else [])
    metadata = {'version': 1, 'mode': 'owned' if owned else 'unowned',
                'source_sha256': source_hash, 'source_entry_count': len(entries),
                'inherited': inherited,
                'inherited_unverified': bool(migrated or not valid
                    or old.get('inherited_unverified', False))}
    return metadata, contributions, counts


def get_review_runtime_accounting(checkpoint, source_hash, source_count, total_stats,
                                  source_offsets, batch_lengths, output_count):
    counts = get_review_edit_counts(total_stats)
    metadata = (checkpoint['review_accounting'] if checkpoint else
        {'version': 1, 'mode': 'owned', 'source_sha256': source_hash,
         'source_entry_count': source_count,
         'inherited': {key: 0 for key in REVIEW_EDIT_COUNTERS}, 'inherited_unverified': False})
    return {'metadata': copy.deepcopy(metadata),
            'contributions': copy.deepcopy(checkpoint['review_batch_contributions']) if checkpoint else [],
            'totals': counts, 'source_offsets': list(source_offsets),
            'batch_lengths': list(batch_lengths), 'output_count': output_count}


def get_saved_review_accounting(accounting, data):
    """Project one native per-batch counter update; never split an unknown delta."""
    counts = get_review_edit_counts(data['total_stats'])
    metadata = copy.deepcopy(accounting['metadata'])
    rows = copy.deepcopy(accounting['contributions'])
    previous = len(accounting['batch_lengths'])
    current = data['completed_batches']
    owned = (metadata['mode'] == 'owned' and len(rows) == previous
             and metadata['source_sha256'] == data['source_sha256']
             and is_review_accounting_coordinates(current, data['source_offsets'], data['batch_lengths'],
                     metadata['source_entry_count'], len(data['all_corrected']))
             and data['source_offsets'][:previous] == accounting['source_offsets']
             and data['batch_lengths'][:previous] == accounting['batch_lengths']
             and sum(data['batch_lengths'][:previous]) == accounting['output_count'])
    if owned and current == previous:
        owned = counts == accounting['totals']
    elif owned and current == previous + 1:
        delta = {key: counts[key] - accounting['totals'][key] for key in REVIEW_EDIT_COUNTERS}
        owned = (all(value >= 0 for value in delta.values())
                 and (current not in data['failed_batches'] or not any(delta.values())))
        if owned:
            rows.append(get_review_contribution(data['source_offsets'][-1],
                                                data['batch_lengths'][-1], delta))
    else:
        owned = False
    if not owned:
        metadata.update(mode='unowned', inherited=counts, inherited_unverified=True)
        rows = []
    detached = {**data, 'review_accounting': metadata, 'review_batch_contributions': rows}
    return get_review_runtime_accounting(detached, data['source_sha256'],
        metadata['source_entry_count'], data['total_stats'], data['source_offsets'],
        data['batch_lengths'], len(data['all_corrected']))


def load_checkpoint(output_path, total_batches, batch_size, context_window, entries,
                    execution_sha256=None, legacy_execution_sha256=(),
                    input_sha256=None, input_entries=None, review_windows=None,
                    published_rows=None):
    """Return checkpoint dict if one exists and matches this run's parameters.

    If earlier batches failed (and were filled in with their original,
    unreviewed entries as a fallback), rewind the checkpoint to just before
    the earliest such failure so those batches get retried on this run
    instead of being permanently skipped. If an older checkpoint cannot
    prove the rewind boundary, review the current input from the beginning.

    `total_batches` can legitimately drift between runs - earlier batches may
    have added/removed entries (splits/merges), changing the total entry
    count - so a mismatch here no longer discards the checkpoint. Only
    `batch_size`/`context_window` and execution identity must match. Main
    always supplies the settings fingerprint, so unbound legacy checkpoints
    restart rather than silently mixing settings. The caller re-derives this run's
    `total_batches` from `len(all_corrected)` and the current entry count.
    """
    path = _checkpoint_path(output_path)
    if not os.path.exists(path):
        return None
    try:
        data = _load_bounded_checkpoint_document(path)
    except (ValueError, OSError):
        return None
    if not isinstance(data, dict):
        print("Invalid review checkpoint shape - starting fresh.")
        return None
    if (execution_sha256 is not None
            and data.get("execution_sha256") not in (execution_sha256, *legacy_execution_sha256)):
        print("Review checkpoint execution settings changed or are unbound - starting fresh.")
        return None
    if data.get("literal_source_policy") != get_literal_policy(entries):
        print("Review checkpoint literal-source policy changed - starting fresh.")
        return None
    if (data.get("batch_size") != batch_size or
            data.get("context_window") != context_window):
        print("Found a review checkpoint but parameters changed - starting fresh.")
        return None
    # Inherited source spans can normalize rows after the on-disk digest was
    # taken. Validate against the original input identity while keeping the
    # normalized rows for windows and inference.
    input_rows = input_entries if input_entries is not None else entries
    entries_sha256 = input_sha256 or _entries_fingerprint(input_rows)
    if entries_sha256 not in (data.get("source_sha256"),
                               data.get("output_sha256")):
        print("Review checkpoint source changed or has no fingerprint - starting fresh.")
        return None
    if (not isinstance(data.get("completed_batches"), int) or
            not isinstance(data.get("all_corrected"), list) or
            not isinstance(data.get("previous_tail"), (list, type(None))) or
            not isinstance(data.get("total_stats", {}), dict) or
            not isinstance(data.get("batch_lengths", []), list) or
            not isinstance(data.get("failed_batches", []), list)):
        print("Invalid review checkpoint fields - starting fresh.")
        return None
    published = published_rows
    if published is None:
        try:
            with open(output_path, encoding='utf-8') as stream:
                published = _loads_bounded_json(stream.read())
        except (OSError, ValueError, TypeError):
            published = None
    lengths_are_cursor = entries_sha256 != data.get("source_sha256")
    if (not are_review_checkpoint_coordinates_valid(data, validate_lengths=lengths_are_cursor)
            or not is_review_checkpoint_evidence_valid(
                data, source_rows=input_rows, published_rows=published,
                review_windows=review_windows)):
        print("Review checkpoint coordinates are inconsistent - starting fresh.")
        return None
    offsets = data.get("source_offsets")
    historic = data.get('historic_batch_count')
    expected_offsets = (data["completed_batches"] - historic + 1
                        if type(historic) is int and historic > 0
                        else data["completed_batches"])
    if offsets is not None and (
            not isinstance(offsets, list) or len(offsets) != expected_offsets
            or any(not isinstance(offset, int) or isinstance(offset, bool) or offset < 0 for offset in offsets)
            or offsets != sorted(offsets)
            or (entries_sha256 == data.get("source_sha256")
                and offsets and offsets[-1] > len(input_rows))):
        print("Invalid review checkpoint source offsets - starting fresh.")
        return None
    if get_literal_policy(entries) is not None and (
            data["completed_batches"] or data["all_corrected"]):
        end = ((offsets[-1] if offsets else data["completed_batches"] * batch_size)
               if entries_sha256 == data.get("source_sha256")
               else len(data["all_corrected"]))
        prefix = " ".join(entry.get("text", "") for entry in input_rows[:end])
        if not audit_literal_words(prefix, data["all_corrected"])["passed"]:
            print("Literal review checkpoint changed narration - starting fresh.")
            return None
    if data.get("total_batches") != total_batches:
        print("Note: entry count changed since the checkpoint was saved "
              "(earlier batches added/removed entries) - resuming from the "
              "saved progress anyway.")

    data.setdefault("batch_lengths", [])
    data.setdefault("failed_batches", [])
    data.setdefault("total_stats", {})
    data["total_stats"].setdefault("batches_skipped_vram", 0)
    migrated_counts = any(key not in data['total_stats'] for key in ('entries_changed', 'annotations_changed'))
    data['total_stats'].setdefault('annotations_changed', 0)
    data["total_stats"].setdefault("entries_changed", 0)

    failed_batches = sorted(data["failed_batches"])
    batch_lengths = data["batch_lengths"]
    completed_batches = data["completed_batches"]
    if len(batch_lengths) != completed_batches:
        # Consumed-input offsets are NOT output lengths: a split and a merge
        # can cancel out while every interior boundary is wrong. Only a single
        # accepted batch has a provable boundary; with several, no per-batch
        # output lengths may be inferred from source coordinates at all.
        data.setdefault('accepted_output_count', len(data['all_corrected']))
        offsets = data.get("source_offsets")
        if (isinstance(offsets, list) and len(offsets) == completed_batches
                and all(type(value) is int and 0 <= value <= len(input_rows)
                        for value in offsets)):
            rebuilt = [offset - (offsets[index - 1] if index else 0)
                       for index, offset in enumerate(offsets)]
            if (completed_batches == 1 and all(length > 0 for length in rebuilt)
                    and sum(rebuilt) == len(data["all_corrected"])):
                batch_lengths = rebuilt
                data["batch_lengths"] = rebuilt
            elif (completed_batches > 0 and not batch_lengths
                    and len(data["all_corrected"]) > 0):
                # Historic per-batch output lengths are unknown; the retained
                # prefix still proves a cumulative boundary. Keep that boundary
                # and the number of historic batches separately so a later save
                # can align new per-batch lengths with the completed count
                # without inventing interior splits.
                data['historic_prefix_count'] = len(data['all_corrected'])
                data['historic_batch_count'] = completed_batches
                migrated_counts = True
    if failed_batches and len(batch_lengths) != completed_batches:
        print("Review checkpoint cannot locate the failed batch safely - starting fresh.")
        return None
    keep_count = (max(0, failed_batches[0] - 1)
                  if failed_batches and len(batch_lengths) == completed_batches else completed_batches)
    metadata, contributions, counts = get_review_checkpoint_accounting(
        data, input_rows, keep_count, migrated=migrated_counts)
    data['review_accounting'] = metadata
    data['review_batch_contributions'] = contributions
    if counts is not None:
        data['total_stats'].update(counts)
    if metadata['inherited_unverified']:
        print('WARNING: ' + get_review_accounting_warning({'accounting_unverified': True}))
    if failed_batches and len(batch_lengths) == completed_batches:
        retry_from = failed_batches[0]
        # Keep entries from all batches before the first failed one
        # retry_from is 1-indexed, so batch_lengths[:retry_from - 1] gives us
        # the lengths of batches 1 through (retry_from - 1)
        keep_count = max(0, retry_from - 1)
        keep_entries = sum(batch_lengths[:keep_count])
        all_corrected = data["all_corrected"][:keep_entries]
        data["all_corrected"] = all_corrected
        data["accepted_output_count"] = len(all_corrected)
        data["completed_batches"] = keep_count
        data["batch_lengths"] = batch_lengths[:keep_count]
        if "source_offsets" in data:
            data["source_offsets"] = data["source_offsets"][:keep_count]
        data["previous_tail"] = all_corrected[-2:] if all_corrected else None
        data["total_stats"]["batches_failed"] = max(
            0, data["total_stats"].get("batches_failed", 0) - len(failed_batches))
        data["failed_batches"] = []
        # Not persisted: tells this run's record it retries failures (#2729).
        data["rewound_failed_batches"] = len(failed_batches)
        plural = "es" if len(failed_batches) != 1 else ""
        print(f"Found {len(failed_batches)} previously-failed batch{plural} - "
              f"rewinding checkpoint to retry starting at batch {retry_from}.")

    return data


def save_checkpoint(output_path, completed_batches, total_batches, batch_size,
                     context_window, all_corrected, total_stats, previous_tail,
                     batch_lengths, failed_batches, source_sha256,
                     output_sha256=None, writer=None, source_offsets=None,
                     literal_policy=None, execution_sha256=None, accounting=None,
                      settings_fingerprint=None, consumed_forward_sha256=None,
                      consumed_forward_fingerprint=None, companions=None,
                      parent_input_sha256=None, parent_publication_sha256=None,
                      parent_entry_count=None, input_path=None, batch_outcomes=None,
                      historic_prefix_count=None, historic_batch_count=None,
                      original_entry_count=None):
    path = _checkpoint_path(output_path)
    data = {
        "input_path": os.path.abspath(input_path) if input_path else None,
        "execution_sha256": execution_sha256,
        "completed_batches": completed_batches,
        "total_batches": total_batches,
        "batch_size": batch_size,
        "context_window": context_window,
        "all_corrected": all_corrected,
        "total_stats": total_stats,
        "previous_tail": previous_tail,
        "batch_lengths": batch_lengths,
        "failed_batches": failed_batches,
        "source_sha256": source_sha256,
        "output_sha256": output_sha256,
        "source_offsets": list(source_offsets) if source_offsets is not None else
                          [(index + 1) * batch_size for index in range(completed_batches)],
        "settings_fingerprint": settings_fingerprint,
        "consumed_forward_sha256": consumed_forward_sha256,
        "consumed_forward_fingerprint": consumed_forward_fingerprint,
        "parent_input_sha256": parent_input_sha256,
        "parent_publication_sha256": parent_publication_sha256,
        "parent_entry_count": parent_entry_count,
        "batch_outcomes": list(batch_outcomes) if batch_outcomes is not None else None,
        "historic_prefix_count": historic_prefix_count,
        "historic_batch_count": historic_batch_count,
        "retained_sha256": get_review_entries_fingerprint(all_corrected),
        "original_entry_count": original_entry_count,
        "companions": dict(companions) if companions is not None else None,
    }
    data["accepted_source_offset"] = data["source_offsets"][-1] if data["source_offsets"] else 0
    data["accepted_output_count"] = len(all_corrected)
    if literal_policy is not None:
        data["literal_source_policy"] = literal_policy
    updated_accounting = None
    if accounting is not None:
        updated_accounting = get_saved_review_accounting(accounting, data)
        data['review_accounting'] = updated_accounting['metadata']
        data['review_batch_contributions'] = updated_accounting['contributions']
    # Use atomic_json_write for consistent cross-platform behavior with Windows retry logic
    try:
        if writer is not None:
            writer.save_checkpoint(data, compact=output_sha256 is not None)
        else:
            with file_lock(path):
                atomic_json_write(data, path, allow_nonatomic_fallback=False)
    except OSError as e:
        if e.errno == errno.EXDEV:
            # The strict writer refused a cross-device publish; copying instead
            # would make publication non-atomic. Stop here, before any output is
            # published, rather than continue with a checkpoint that may not
            # exist. Every individual atomic write here publishes or leaves its
            # target untouched, so the last good checkpoint stays resumable.
            record_failure('review_checkpoint_write_exdev', e, task='review',
                           resource=path, operation='save_checkpoint')
            raise OSError(errno.EXDEV,
                f"Review stopped: the checkpoint could not be written atomically at {get_safe_file_name(path)} "
                f"(errno {errno.EXDEV}, EXDEV cross-device link). Keep the data directory "
                "on one filesystem, then retry. No output was published; the last good "
                "checkpoint is retained for resume.") from e
        # If checkpoint save fails (e.g., disk full, permission denied),
        # log the error but don't crash the review process
        print(f"WARNING: Failed to save checkpoint: {get_safe_error(e)}. Review will continue but resume may not work.")
    # Advance the attempted boundary even on I/O failure, since review continues.
    return updated_accounting


def clear_checkpoint(output_path):
    """Retire the checkpoint and its owned epochs under the canonical lock."""
    path = _checkpoint_path(output_path)
    if os.path.exists(path) or len(get_generation_checkpoint_artifacts(path)) > 1:
        try:
            # Use file_lock to coordinate with concurrent reads/writes
            with file_lock(path):
                remove_generation_shard_checkpoint(path, locked=True)
        except (TimeoutError, OSError) as e:
            # If the file is still there, removal genuinely failed (lock
            # contention or e.g. permission error) - warn, since a stale
            # checkpoint can make the next run resume from the wrong place.
            if os.path.exists(path) or len(get_generation_checkpoint_artifacts(path)) > 1:
                print(f"WARNING: Failed to clear checkpoint {get_safe_file_name(path)}: {get_safe_error(e)}. "
                      "Stale checkpoint artifacts may remain.")


def get_review_resume_source_offsets(checkpoint, entries, batch_size, input_sha256=None):
    """Return consumed-input offsets in the coordinate space of this input."""
    if not checkpoint:
        return []
    count = checkpoint["completed_batches"]
    current = input_sha256 or _entries_fingerprint(entries)
    if current == checkpoint.get("source_sha256"):
        return list(checkpoint.get("source_offsets") or
                    [min(len(entries), (index + 1) * batch_size) for index in range(count)])
    lengths = checkpoint["batch_lengths"]
    if len(lengths) == count:
        offsets, consumed = [], 0
        for length in lengths:
            consumed += length
            offsets.append(consumed)
        return offsets
    # A legacy checkpoint opened on its published output uses the retained
    # corrected prefix, whose size can differ from the consumed source rows.
    corrected_count = len(checkpoint["all_corrected"])
    offsets = [min(corrected_count, (index + 1) * batch_size) for index in range(count)]
    if offsets:
        offsets[-1] = corrected_count
    return offsets


def _load_resume_state(output_path, total_batches_estimate, batch_size, context_window,
                       entries, all_corrected, total_stats, execution_sha256=None,
                       legacy_execution_sha256=(), input_sha256=None, input_entries=None,
                       review_windows=None, published_rows=None):
    """Load a checkpoint (if any) and compute where this run should resume from.

    Shared by main()'s contextual and non-contextual review loops, which
    otherwise duplicate this checkpoint-load + resume_offset bookkeeping.

    Returns (all_corrected, total_stats, previous_tail, completed_batches,
    batch_lengths, failed_batches, resume_offset, checkpoint).
    """
    previous_tail = None
    completed_batches = 0
    batch_lengths = []
    failed_batches = []
    checkpoint = load_checkpoint(output_path, total_batches_estimate, batch_size,
                                 context_window, entries, execution_sha256=execution_sha256,
                                 legacy_execution_sha256=legacy_execution_sha256,
                                 input_sha256=input_sha256, input_entries=input_entries,
                                 review_windows=review_windows, published_rows=published_rows)
    if checkpoint:
        completed_batches = checkpoint["completed_batches"]
        all_corrected = checkpoint["all_corrected"]
        total_stats = checkpoint["total_stats"]
        # Failure and skip counts describe the run that wrote the checkpoint;
        # the failing batches are rewound for retry and must not brand a later,
        # successful resume as incomplete.
        total_stats["batches_skipped_vram"] = 0
        total_stats["batches_failed"] = 0
        total_stats["unreviewed_rows"] = 0
        total_stats["abort_stage"] = ""
        previous_tail = checkpoint["previous_tail"]
        batch_lengths = checkpoint["batch_lengths"]
        failed_batches = checkpoint["failed_batches"]

    source_offsets = get_review_resume_source_offsets(
        checkpoint, entries, batch_size, input_sha256=input_sha256)
    if checkpoint and all_corrected:
        consumed = source_offsets[-1] if source_offsets else None
        all_corrected = get_review_rows_bound_to_source_order(
            all_corrected, entries, source_limit=consumed)
    resume_offset = source_offsets[-1] if source_offsets else 0
    return (all_corrected, total_stats, previous_tail, completed_batches,
            batch_lengths, failed_batches, resume_offset, checkpoint)


def get_verified_retry_position(output_path, total_batches, batch_size, context_window,
                                entries, input_sha256, input_entries, execution_sha256,
                                legacy_execution_sha256=(), review_windows=(),
                                published_rows=None):
    """Return the verified input offset and next review batch number, if any.

    Uses the real loader (including delta recovery and rewind) and the same
    offset/windows validation as a fresh invocation, rather than trusting file
    existence or a speculative assembled-output digest.
    """
    stats = {key: 0 for key in REVIEW_EDIT_COUNTERS}
    try:
        (_corrected, _stats, _tail, completed, _lengths, _failed,
         resume_offset, checkpoint) = _load_resume_state(
            output_path, total_batches, batch_size, context_window, entries,
            [], stats, execution_sha256=execution_sha256,
            legacy_execution_sha256=legacy_execution_sha256,
            input_sha256=input_sha256, input_entries=input_entries,
            review_windows=review_windows, published_rows=published_rows)
    except (ValueError, OSError, TypeError):
        return None
    if not checkpoint:
        return None
    try:
        remaining = get_review_remaining_windows(review_windows, entries, resume_offset)
    except ReviewResumeMisaligned:
        return None
    if remaining:
        return remaining[0][0], completed + 1
    return resume_offset, None


# ── Speaker de-duplication (merge aliases that are the same character) ──────────

SPEAKER_DEDUPE_SYSTEM_PROMPT = (
    "You are an expert at character identity resolution in narrated fiction. "
    "You are given the list of distinct SPEAKER labels found in an audiobook script, "
    "with a few sample lines for each. Some labels refer to the SAME character by "
    "different names (e.g. a first name vs full name vs an epithet like 'the old man' "
    "vs a title). Your job is to group labels that denote the same character and choose "
    "one canonical name for each group.\n\n"
    "Rules:\n"
    "- Only merge labels you are confident are the same individual. When in doubt, keep them separate.\n"
    "- NEVER merge distinct characters just because their names are similar.\n"
    "- NEVER merge a label that denotes MULTIPLE characters speaking together "
    "(e.g. 'LIO AND LEA', 'THE TWINS', 'NELORA/TIBBO (DUAL)', 'CROWD', 'CHORUS') into a single "
    "character. Leave any such combined/group label exactly as-is.\n"
    "- Disguises, nicknames, internal monologue, and alternate forms of ONE character DO merge "
    "(e.g. 'VUNARO (INTERNAL)'->'VUNARO', a nickname->the real name).\n"
    "- Keep NARRATOR as its own label; never merge it into a character.\n"
    "- Prefer the clearest proper name as the canonical (usually the most common full name).\n"
    "- If an EXISTING CANONICAL NAMES list is provided, reuse those exact canonical names "
    "when a label refers to one of them, so names stay consistent across books.\n\n"
    "Respond with ONLY a JSON object mapping every label that should change to its canonical "
    'name, like {"Kenji Sato": "KENJI", "the boy": "KENJI"}. Labels that are already canonical '
    "or have no merge must be omitted. No prose, no markdown."
)


def _collect_speaker_samples(entries, max_per_speaker=4):
    samples = {}
    for e in entries:
        if is_bracket_system_row(e):
            continue
        sp = (e.get("speaker") or e.get("type") or "").strip()
        txt = (e.get("text") or "").strip()
        if not get_normalized_speaker_label(sp) or not txt:
            continue
        lines = samples.setdefault(sp, [])
        if len(lines) < max_per_speaker:
            lines.append(txt[:160])
    return samples


def _fsync_directory(directory):
    """Best-effort durability sync on a POSIX parent directory."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _atomic_write_bytes(path, payload):
    """Write exact bytes atomically beside the destination."""
    target = os.fspath(path)
    directory = os.path.dirname(target) or "."
    fd, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=directory)
    stream = None
    replaced = False
    try:
        stream = os.fdopen(fd, "wb")
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        replaced = True
    finally:
        if stream is None:
            try:
                os.close(fd)
            except OSError:
                pass
        if not replaced:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    _fsync_directory(directory)


def publish_standalone_review(script_path, output_path, output_entries, companions, *,
                              expected_sha256=None, expected_source=None,
                              staged_voice_bytes=None, staged_alias_bytes=None,
                              expected_companions=None):
    """Publish a standalone review under one destination lock with rollback."""
    from contextlib import ExitStack
    expected = expected_companions if isinstance(expected_companions, dict) else companions
    alias_path = (expected.get('aliases') or {}).get('path') if isinstance(expected, dict) else None
    voice_path = (expected.get('voice') or {}).get('path') if isinstance(expected, dict) else None
    with ExitStack() as locks:
        locks.enter_context(file_lock(output_path))
        if voice_path:
            locks.enter_context(file_lock(voice_path))
        if alias_path:
            locks.enter_context(file_lock(alias_path))
        if is_review_same_file(script_path, output_path):
            current = get_coherent_output_snapshot(
                output_path, expected_sha256=expected_sha256)
            if current is None:
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.')
        for path, identity, staged in (
                (voice_path, expected.get('voice'), staged_voice_bytes),
                (alias_path, expected.get('aliases'), staged_alias_bytes)):
            if not path or not isinstance(identity, dict):
                continue
            observed = get_review_sidecar_identity(path)
            wanted = identity.get('sha256')
            if is_sha256(wanted):
                if not observed or observed.get('sha256') != wanted:
                    raise ValueError(f'Review companion changed during review: {get_safe_file_name(path)}')
            elif wanted is None and observed and observed.get('sha256') is not None:
                raise ValueError(f'Review companion was created during review: {get_safe_file_name(path)}')
        def read_original(path):
            if not path or not os.path.exists(path):
                return None
            with open(path, 'rb') as stream:
                return stream.read()
        original_output = read_original(output_path)
        if expected_source is not None:
            expected_bytes, expected_dev, expected_ino = expected_source
            try:
                observed = os.stat(output_path)
            except OSError as error:
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.'
                ) from error
            if (original_output != expected_bytes
                    or (observed.st_dev, observed.st_ino) != (expected_dev, expected_ino)
                    or not is_review_same_file(script_path, output_path)):
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.')
        original_voice = read_original(voice_path)
        original_alias = read_original(alias_path)
        # Persist checked recovery copies before touching any destination, so
        # rollback is a rename from durable staged bytes and does not need a
        # second successful write when storage is failing.
        recovery = str(output_path) + '.review_publication_recovery'
        os.makedirs(recovery, exist_ok=True)
        names = {}
        for name, path, payload in (('script.json', output_path, original_output),
                                    ('voice.json', voice_path, original_voice),
                                    ('aliases.json', alias_path, original_alias)):
            if payload is None:
                continue
            names[path] = os.path.join(recovery, name)
            _atomic_write_bytes(names[path], payload)
        committed = []
        try:
            atomic_json_write(output_entries, output_path, allow_nonatomic_fallback=False)
            committed.append(output_path)
            if staged_voice_bytes is not None and voice_path:
                atomic_json_write(staged_voice_bytes, voice_path,
                                  allow_nonatomic_fallback=False)
                committed.append(voice_path)
            if staged_alias_bytes is not None and alias_path:
                atomic_json_write(staged_alias_bytes, alias_path,
                                  allow_nonatomic_fallback=False)
                committed.append(alias_path)
        except Exception as error:
            unrestored = []
            for path in reversed(committed):
                backup = names.get(path)
                try:
                    if backup is not None:
                        os.replace(backup, path)
                    else:
                        os.remove(path)
                except OSError:
                    unrestored.append(path)
            if unrestored:
                record_failure('review_publication_rollback_incomplete', error,
                               task='review', resource=output_path,
                               operation='publish_standalone_review')
                raise OSError(
                    f"Review publication failed and could not restore: {', '.join(unrestored)}. "
                    f"Durable originals remain in {recovery} for recovery.") from error
            try:
                os.rmdir(recovery)
            except OSError:
                pass
            raise
        for backup in names.values():
            try:
                if os.path.exists(backup):
                    os.remove(backup)
            except OSError:
                pass
        try:
            os.rmdir(recovery)
        except OSError:
            pass


def get_locked_sidecar_identity(path):
    """Identity read under the companion's own lock, for non-reporting writers."""
    if not path:
        return None
    with file_lock(path):
        return get_review_sidecar_identity(path)


class DedupeResult(tuple):
    """The usual three-tuple plus the alias identity this operation committed."""

    alias_identity: dict[str, str | None] | None
    alias_bytes: dict | None
    alias_expected: dict[str, str | None] | None

    def __new__(cls, mapping, renamed, changes, alias_identity=None, alias_bytes=None,
                alias_expected=None):
        result = super().__new__(cls, (mapping, renamed, changes))
        result.alias_identity = alias_identity
        result.alias_bytes = alias_bytes
        result.alias_expected = alias_expected
        return result


def dedupe_speakers(client, model_name, entries, registry_path=None,
                    max_tokens=2000, temperature=0.2, context_length=None, params=None,
                    registry_staging=None, stage_aliases=False):
    """Ask the LLM to merge speaker labels that are the same character.
    Does not mutate `entries` - the caller applies the returned changes. If
    `registry_path` is given, the shared canonical names there are fed to the
    model and updated, so the same character keeps one canonical name across
    multiple books (a series).
    Returns (mapping, renamed_count, changes), where changes is a list of
    (index, key, new_value) tuples to apply to the caller's own entries list.

    This stage runs AFTER the review's last batch, so it reports its own
    progress under SPEAKER_MERGE_MARKER instead of leaving the finished
    "Reviewing batch N/N" line as the newest marker (#2037). Every whole label
    list goes to the model in ONE call, so its count is that call's number:
    "call 1/1". The lines are plain stdout like the review's own, so they land
    in the task log the UI reads and in the downloadable review log."""
    import hashlib
    started = time.monotonic()
    samples = _collect_speaker_samples(entries)
    speakers = sorted(samples.keys())
    if not speakers:
        return DedupeResult({}, 0, [])

    planned_calls = 1 if len(speakers) >= 2 else 0
    plan = "1 model call" if planned_calls else "no model call needed"
    print(f"{SPEAKER_MERGE_MARKER} {len(speakers)} speaker label(s), {plan}", flush=True)

    # Load existing alias map / cross-book canonical registry. Entries here are
    # treated as KNOWN aliases and applied deterministically (this is how a
    # nickname file from find_nicknames.py gets honored on a re-run).
    def get_current_registry():
        if not registry_path or not os.path.exists(registry_path):
            return {}
        try:
            with open(registry_path, "r", encoding="utf-8-sig") as f:
                current = _loads_bounded_json(f.read())
            get_validated_alias_graph(current)
            return current
        except (ValueError, OSError) as e:
            raise ValueError(f"Invalid alias registry at {get_safe_file_name(registry_path)}: {e}") from e

    initial_registry = get_current_registry()
    registry = get_resolved_speaker_merge_map(initial_registry, saved=True)
    existing_canonicals = sorted(set(registry.values())) if registry else []

    def _resolve_label(name):
        """Return the actual speaker label that `name` refers to (using the
        same normalization generation uses), or None."""
        return resolve_speaker_label(name, samples.keys())

    def get_script_merges(stored, proposed=None):
        resolved = proposed | stored if proposed else stored
        clean = {}
        for actual in speakers:
            variant = resolve_alias_source(actual, resolved, speakers)
            canonical = resolved.get(variant)
            if not canonical or actual == canonical:
                continue
            # A saved link can keep its old rule, but a punctuation-insensitive
            # lookup must not extend that rule to a newly matched group.
            saved = variant in stored and (is_group_speaker_label(variant) or not is_group_speaker_label(actual))
            if is_speaker_merge_allowed(actual, canonical, saved=saved):
                clean[actual] = canonical
        return clean

    forced_map = get_script_merges(registry)

    catalog_lines = []
    for sp in speakers:
        sample_str = " | ".join(samples[sp])
        catalog_lines.append(f'- "{sp}": {sample_str}')
    user_parts = []
    if existing_canonicals:
        user_parts.append("EXISTING CANONICAL NAMES (reuse these exact spellings when applicable):")
        user_parts.append(", ".join(existing_canonicals))
        user_parts.append("")
    if forced_map:
        user_parts.append("KNOWN ALIASES (already confirmed — apply these and reuse the spelling):")
        user_parts.append(json.dumps(forced_map, ensure_ascii=False))
        user_parts.append("")
    user_parts.append("SPEAKER LABELS IN THIS SCRIPT:")
    user_parts.extend(catalog_lines)
    user_parts.append("\nReturn the JSON merge map now.")
    user_prompt = "\n".join(user_parts)

    mapping = {}
    if planned_calls:
        print(f"{SPEAKER_MERGE_MARKER} call 1/1 - asking the model", flush=True)
    call_started = time.monotonic()
    try:
        call_params = replace(params or LLMGenParams(), max_tokens=max_tokens,
                              temperature=temperature,
                              context_length=(context_length if context_length is not None
                                              else params.context_length if params else None),
                              hard_max_tokens=12000,
                              task_max_tokens=max_tokens, task_hard_max_tokens=12000,
                              request_output_ceiling=12000)
        result = (call_llm_for_object(
            client, model_name, SPEAKER_DEDUPE_SYSTEM_PROMPT, user_prompt, call_params,
            label="SPEAKER DEDUPE") if len(speakers) >= 2 else {})
        # call_llm_for_object returns {} for an accepted (possibly empty) object
        # and [] when every attempt failed, so this is the one place the two are
        # distinguishable - say which happened instead of reporting the failure
        # as a 0-label success.
        mapping = result if isinstance(result, dict) else {}
        if planned_calls:
            outcome = (f"{len(mapping)} label(s) proposed" if isinstance(result, dict)
                       else "no usable response - applying known aliases only")
            print(f"{SPEAKER_MERGE_MARKER} call 1/1 finished in "
                  f"{time.monotonic() - call_started:.1f}s - {outcome}", flush=True)
    except Exception as e:
        # LLM unavailable — still apply the known aliases from the file
        if planned_calls:
            print(f"{SPEAKER_MERGE_MARKER} call 1/1 failed after "
                  f"{time.monotonic() - call_started:.1f}s ({type(e).__name__}: {e}) - "
                  f"applying known aliases only", flush=True)
        print(f"  Speaker dedupe LLM step failed ({e}); applying known aliases only.")

    # Sanitize: drop no-ops, self-maps, and any NARRATOR merges
    proposals = []
    for variant, canonical in mapping.items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            continue
        variant, canonical = variant.strip(), canonical.strip()
        if not get_normalized_speaker_label(variant) or not get_normalized_speaker_label(canonical):
            continue
        actual = _resolve_label(variant)
        if not actual or actual == canonical:
            continue
        # A removed human alias must not be restored by the in-flight model.
        if resolve_alias_source(actual, initial_registry, speakers) is not None:
            continue
        proposals.append({actual: canonical})

    def get_updated_registry(current):
        accepted = get_safe_alias_proposals(proposals, speakers, current)
        updated = dict(current)
        updated.update(accepted)
        # Resolve stored chains separately so a proposal cannot inherit their old rule.
        stored = get_resolved_speaker_merge_map(current, saved=True)
        resolved = get_resolved_speaker_merge_map(updated) if accepted else {}
        return updated, get_script_merges(stored, resolved)

    alias_identity = None
    alias_bytes = None
    alias_expected = None
    if registry_path:
        # Revalidate while locked before deriving either saved aliases or the
        # changes returned to the caller. Keep human registry entries verbatim.
        with file_lock(registry_path):
            current_registry = get_current_registry()
            updated_registry, clean_map = get_updated_registry(current_registry)
            if registry_staging is not None:
                from project_scope_files import capture_scope_file
                parent = os.path.dirname(os.path.abspath(registry_path))
                _, raw = capture_scope_file(parent, os.path.basename(registry_path),
                                             limit=4 * 1024**2, include_bytes=True)
                # Tie the decisions above to the exact bytes that will be
                # compared again under the publication lock.
                try:
                    captured = _loads_bounded_json(raw.decode('utf-8-sig')) if raw is not None else {}
                except (ValueError, UnicodeError) as e:
                    raise ValueError(
                        f"Invalid alias registry at {get_safe_file_name(registry_path)}: {e}"
                    ) from e
                if captured != current_registry:
                    raise ValueError('Alias registry changed during review')
                registry_staging.update(path=os.path.abspath(registry_path), before=raw,
                    after=(json.dumps(updated_registry, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
                           if updated_registry != current_registry else None))
            else:
                # Direct callers keep the historical contract of persisting
                # accepted aliases. main() opts into staging so standalone
                # publication can commit companions with the script.
                from project_scope_files import capture_scope_file
                parent = os.path.dirname(os.path.abspath(registry_path))
                _, observed_alias = capture_scope_file(parent,
                    os.path.basename(registry_path), limit=4 * 1024**2,
                    include_bytes=True)
                alias_expected = ({'path': os.path.abspath(registry_path),
                    'sha256': hashlib.sha256(observed_alias).hexdigest()
                    if observed_alias is not None else None})
                if updated_registry != current_registry:
                    alias_bytes = updated_registry
                    alias_payload = json.dumps(alias_bytes, ensure_ascii=False,
                        indent=2, allow_nan=False).encode('utf-8')
                else:
                    alias_payload = observed_alias
                    alias_bytes = None
                if not stage_aliases and updated_registry != current_registry:
                    atomic_json_write(updated_registry, registry_path,
                                      allow_nonatomic_fallback=False)
                alias_identity = ({'path': os.path.abspath(registry_path),
                                   'sha256': hashlib.sha256(alias_payload).hexdigest()}
                                  if alias_payload is not None
                                  else {'path': os.path.abspath(registry_path), 'sha256': None})
    else:
        _, clean_map = get_updated_registry({})

    if not clean_map:
        print(f"{SPEAKER_MERGE_MARKER} no duplicate names found in "
              f"{time.monotonic() - started:.1f}s", flush=True)
        return DedupeResult({}, 0, [], alias_identity, alias_bytes, alias_expected)

    renamed = 0
    changes = []
    for i, e in enumerate(entries):
        if is_bracket_system_row(e):
            continue
        sp = (e.get("speaker") or e.get("type") or "").strip()
        if sp in clean_map:
            key = "speaker" if "speaker" in e else "type"
            changes.append((i, key, clean_map[sp]))
            renamed += 1

    for variant, canonical in clean_map.items():
        print(f"  [MERGE] '{variant}' -> '{canonical}'")

    print(f"{SPEAKER_MERGE_MARKER} {len(clean_map)} label(s) merged, {renamed} "
          f"entries updated in {time.monotonic() - started:.1f}s", flush=True)
    return DedupeResult(clean_map, renamed, changes, alias_identity, alias_bytes, alias_expected)


# What makes a card's voice. A join takes all of it from one card: a mixture would be a voice that nobody chose.
_CARD_STATES = ("character_style", "default_style", "style_timeline", "versions", "narrator_strategy")
_CARD_VOICE_FIELDS = frozenset((
    "type", "voice", "seed", "ref_audio", "ref_text", "description", "adapter_id", "adapter_path",
    "adapter_generation_sha256", "members", "version_timeline", "active_version", "active_candidate",
    "alias_of", "alias", "ready", "voice_status", *_CARD_STATES))


# The first voice of AVAILABLE_VOICES in app-core.js. A browser shows it for a character without a card.
_PAGE_DEFAULT_VOICE = "Aiden"


# What a card keeps of the voice that a preset replaced. The page never writes these for a character without a card.
_REPLACED_VOICE_FIELDS = ("ref_audio", "adapter_id", "adapter_path", "members")


def _has_own_voice(name, card):
    """Whether somebody chose the voice on the card of `name`, or linked it to another one.

    One edit on the Voices page saves the first voice of its list with seed -1 for every character without
    a card, its button for stable seeds gives each of them the seed of its name, and a card can hold only a
    note or a state. Nobody chose those voices. Any other preset was picked. So was the first one if it
    replaced another kind of voice, or came with a cast: only a cast or a suggestion writes `voice_gender`."""
    from tts import get_voice_alias, voice_category
    from utils import character_voice_seed
    if not isinstance(card, dict):
        return False
    if get_voice_alias(card) or voice_category(card) != "custom" or card.get("version_timeline"):
        return True
    if "voice" not in card:
        return False
    return (card["voice"] not in (None, "", _PAGE_DEFAULT_VOICE)
            or str(card.get("seed")) not in ("None", "", "-1", str(character_voice_seed(name)))
            or any(card.get(field) for field in (*_CARD_STATES, *_REPLACED_VOICE_FIELDS)) or "voice_gender" in card
            or bool(card.get("ready")) or card.get("voice_status") in ("assigned", "reviewed", "approved"))


def _is_voice_finished(card):
    """Whether the recording, the adapter, the description or the group of the kind of voice that was picked is there."""
    from tts import voice_category
    needed = {"clone": ("ref_audio", "ref_text"), "lora": ("adapter_path",), "design": ("description",), "ensemble": ("members",)}
    return all(card.get(field) for field in needed.get(voice_category(card), ()))


def _is_voice_missing(card, is_usable):
    """Whether generation refuses every line of this card, because the voice that was picked is not there yet.

    The local model speaks a design voice without a description, and a voice change can bring a finished voice."""
    from tts import active_version_id, get_voice_alias, get_voice_change_lines, get_voice_config_for_version, voice_category
    try:
        used = [get_voice_config_for_version(card, active_version_id(card, line)) for line in get_voice_change_lines({"": card})]
    except ValueError:  # a damaged voice change, which generation reports
        used = [card]
    return not (any(get_voice_alias(voice) or _is_voice_finished(voice) for voice in (card, *used))
                or any(voice_category(voice) == "design" and (is_usable is None or is_usable(voice)) for voice in used))


def _is_voice_usable(card, config, busy_folders=None):
    """Whether the TTS mode of the settings speaks this kind of voice, and its files are still there.

    None means the recording or adapter could not be checked and may still be usable.
    `busy_folders` collects the folders whose adapter list another program holds: one wait for each of them."""
    from lora_evidence import GENERATION_FILES
    from tts import _resolve_asset_path, voice_category
    from tts_capabilities import get_tts_backend_capabilities
    from voice_manifest import (ensure_adapter_asset_file_info, get_adapter_asset_family,
                                get_resolved_adapter_path, get_saved_recording_file_info)
    kind, folder = voice_category(card), None
    busy = set() if busy_folders is None else busy_folders

    def get_folder():
        folder = get_adapter_asset_family(path) if kind == "clone" else os.path.dirname(path)
        return os.path.normcase(os.path.realpath(folder)) if folder is not None else None

    def has_lora_files(adapter):
        for name in GENERATION_FILES:
            info = os.stat(os.path.join(adapter, name))
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                return False
        return True

    def get_usability_while_busy():
        try:
            if kind == "lora":
                try:
                    os.lstat(path)
                except FileNotFoundError:  # The adapter may have a new name.
                    return None
                return has_lora_files(path)
            info = get_saved_recording_file_info(path)
        except TimeoutError:
            return None
        except (OSError, ValueError):
            return False
        return None if info is None else info.st_size > 0

    try:
        if kind not in get_tts_backend_capabilities(get_tts_model_settings(config)["mode"])["voice_categories"]:
            return False
        path = {"clone": card.get("ref_audio"), "lora": card.get("adapter_path")}.get(kind)
        if not path:
            return True
        path = path if os.path.isabs(path) else _resolve_asset_path(path)
        if kind == "lora" and os.path.basename(path).startswith("builtin_"):  # downloaded when a line needs it
            return True
        # On Python 3.10 even manifest discovery can time out. Never repeat it in the timeout handler.
        folder = get_folder()
        if folder in busy:
            return get_usability_while_busy()
        if kind == "clone":
            info, _ = ensure_adapter_asset_file_info(path, recording=True, for_join=True)
            return info.st_size > 0
        return has_lora_files(get_resolved_adapter_path(path))
    except TimeoutError as error:
        if error.errno == errno.ETIMEDOUT or folder is None:
            return None
        # A lock timeout still allows a metadata check on the saved path.
        busy.add(folder)
        return get_usability_while_busy()
    except (AttributeError, OSError, TypeError, ValueError):  # damaged settings must not stop the review
        return False


def _remapped_voice_config(cfg, mapping, *, keep_sources=(), remaining_speakers=(),
                           original_speakers=None, is_usable=None, reviewed_entries=()):
    """Return (remapped_config, moved) without touching `cfg`.

    Joining Al into Alice keeps Alice's saved spelling, if she has one. Who speaks with it:
    1. the joined card that Alice was linked to;
    2. Alice herself, if somebody chose a voice for her and a line can use it;
    3. the first usable joined voice, with unresolved voices as a last choice;
    4. nobody was chosen: Alice's card, filled up from the joined cards.
    That voice is taken whole. Notes that only a joined card has are added, and so are the voices that
    were saved to choose from and the lines that use a whisper or shout recording. Links and groups that
    named Al follow Alice unless a saved voice still needs Al's card. A broken link stays visible for repair.

    `remaining_speakers` names everyone in the edited script. A card may still serve another spelling.
    `original_speakers` distinguishes a newly introduced spelling from one already in the script.
    `reviewed_entries` locates the lines that still use a partly working voice after the join.
    `is_usable` tells about a card what the cards cannot tell: whether the files and the TTS mode allow it.
    A recording that might resolve later can fill an empty slot if no usable voice can be confirmed.
    A cycle in `mapping` fails loud. Rule 17: the caller owns `cfg`, and the result shares nothing with it.
    """
    from replaced_voice_lines import get_person_words, get_voice_card_entry
    from speaker_identity import get_joined_names, get_person_key
    from timeline_anchors import TIMELINE_KEYS, resolve_timeline_anchors
    from tts import (VERSION_OVERLAY_EXCLUDED, get_chunk_render_voice_selection, get_ensemble_member_names,
                     get_resolved_speaker, get_shared_voice_name, get_voice_alias, get_voice_change_lines,
                     get_voice_config_for_version, get_voice_config_key, iter_dispatch_voice_names,
                     resolve_flat_ensemble_members, voice_category)
    from voice_candidates import get_refused_fields
    from voice_collisions import get_saved_spellings, get_split_people, is_split_person

    if is_voice_config_depth_exceeded(cfg):
        raise ValueError("Voice configuration nesting exceeds maximum supported depth")

    # Read changes at their actual lines. Keep the original points, including
    # their fallback indices, on every card that we write back.
    scheduled = resolve_timeline_anchors(cfg)

    def get_scheduled(voices):
        return scheduled if voices is cfg else resolve_timeline_anchors(voices)

    def get_stored_key(speaker, voices):
        try:
            return get_voice_config_key(speaker, voices)
        except AttributeError:  # Generation reports a malformed legacy style on its own line.
            return None

    # Record the old bindings before moving any cards. Saved links and
    # ensemble members name exact keys, just as they do in the renderer.
    script_joins = get_joined_names(mapping)
    remaining, unbound = {}, {}
    for speaker in remaining_speakers if script_joins else ():
        key = get_stored_key(speaker, scheduled)
        if key in cfg:
            remaining.setdefault(key, set()).add(speaker)
        elif key == speaker:
            unbound[speaker] = get_person_key(speaker)
    sources, protected = {}, set()
    for name, root in script_joins.items():
        try:
            source, _ = get_voice_card_entry(scheduled, name, same_person_only=True)
        except AttributeError:  # Leave the implicated saved cards available for repair.
            continue
        if source is not None:
            if source not in sources or name == source:
                sources[source] = root
            if name in (keep_sources or ()):
                protected.add(source)

    by_root = {}
    for source, root in sources.items():
        by_root.setdefault(root, []).append(source)

    def get_line_voices(voices, name, line):
        speaker, cards, _ = get_chunk_render_voice_selection(voices, name, {}, line)
        voice = cards.get(speaker)
        if not voice:
            return ()
        members = resolve_flat_ensemble_members(cards, voice) if voice_category(voice) == "ensemble" else ()
        return (voice, *(cards[member] for member in members))

    def get_voice_usability(name, voices=cfg):
        """Whether generation can use the voice of `name` on every line. One that it refuses must not replace a voice that works.

        Returns True when verified usable, False when refused, or None when an adapter lock prevented checking.
        The renderer itself says which cards it reads, so links, groups and voice changes count at every depth."""
        voices = get_scheduled(voices)
        card = voices[name]
        if not isinstance(card, dict) or get_refused_fields(card) or not isinstance(card.get("character_style") or "", str):
            return False
        used = {}
        try:
            for line in get_voice_change_lines(voices):
                line_voices = get_line_voices(voices, name, line)
                if not line_voices:
                    return False
                for voice in line_voices:
                    used[repr([voice.get(field) for field in ("type", "ref_audio", "ref_text", "adapter_path", "description")])] = voice
        except (AttributeError, TypeError, ValueError):  # a damaged card, links that form a loop, or a member without a voice
            return False
        unresolved = False
        for voice in used.values():
            if not _is_voice_finished(voice):
                return False
            if is_usable is None:
                continue
            usable = is_usable(voice)
            if usable is None:
                unresolved = True
            elif not usable:
                return False
        return None if unresolved else True

    def can_speak(name, voices=cfg):
        return get_voice_usability(name, voices) is not False

    @cache
    def get_spoken_changes():
        """Only a partly broken voice needs grouping. A saved book can still use an older layout."""
        from bisect import bisect_right
        from project import get_saved_chunk_layouts, group_into_chunks
        changes = get_voice_change_lines(scheduled)
        spoken = {}
        for layout in get_saved_chunk_layouts(reviewed_entries):
            for index, row in enumerate(group_into_chunks(reviewed_entries, **layout)):
                spoken.setdefault(row["speaker"], set()).add(changes[bisect_right(changes, index) - 1])
        return spoken

    def is_broken(voices, name, *, require_all, speaker=None):
        """Check each change the speaker uses. A new spelling must work at every change.

        Without the script, leave a partly working voice with its owner. Generation reports missing recordings."""
        def has_voice(line):
            try:
                return bool(get_line_voices(voices, name, line))
            except (TypeError, ValueError):  # a loop, or a member without a voice
                return False

        try:
            voices = get_scheduled(voices)
            lines = get_voice_change_lines(voices)
            if speaker and reviewed_entries and not require_all and len(lines) > 1:
                failed = {line for line in lines if not has_voice(line)}
                if not failed or len(failed) == len(lines):
                    return bool(failed)
                return not failed.isdisjoint(get_spoken_changes().get(speaker, ()))
            check = all if require_all else any
            return not check(has_voice(line) for line in lines)
        except AttributeError:  # Generation reports a malformed legacy style on its own line.
            return False

    def get_reachable(starts, edges):
        pending, seen = list(starts), set()
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(edges.get(name, ()))
        return seen

    def get_saved_references(card):
        versions = card.get("versions")
        for version in (None, *(versions if isinstance(versions, dict) else ())):
            state = get_voice_config_for_version(card, version)
            alias = get_voice_alias(state)
            members = get_ensemble_member_names(state) if not alias and voice_category(state) == "ensemble" else None
            yield version, alias, members

    # A borrower can be renamed in the same review. Follow saved links
    # before a new spelling can overwrite the card an outside speaker uses.
    borrowers = {}
    if by_root.keys() - cfg.keys():
        for name, card in cfg.items():
            if isinstance(card, dict):
                for _, alias, members in get_saved_references(card):
                    for ref in (alias,) if alias else members or ():
                        borrowers.setdefault(ref, set()).add(name)

    def is_borrowed(target, names):
        owners = get_reachable(borrowers.get(target, ()), borrowers)
        return any(owner not in names and (owner in remaining or owner in sources) for owner in owners)

    def is_unfinished(name):
        """A plain link to an empty card is also unfinished. Keep selectable versions intact."""
        try:
            for key, member in iter_dispatch_voice_names(scheduled, name, 0):
                card = cfg.get(key)
                if (member or not card or not isinstance(card, dict)
                        or any(card.get(field) for field in ("versions", *TIMELINE_KEYS))):
                    return False
                if not get_voice_alias(card):
                    return _is_voice_missing(card, is_usable)
        except (AttributeError, TypeError, ValueError):
            return False  # A damaged change is not an empty card.
        return False

    def follows_join(name, targets):
        """Every scheduled voice reaches one of the joined names by a link, not as a group member."""
        try:
            return all(any(key != name and not member and script_joins.get(key) in targets
                           for key, member in iter_dispatch_voice_names(scheduled, name, line))
                       for line in get_voice_change_lines(scheduled))
        except (TypeError, ValueError):  # A damaged change cannot confirm a join.
            return False

    joined, shared_targets, cards_of_roots, unfinished_fallbacks = {}, {}, {}, {}
    destinations = Counter(get_person_words(name) for name in by_root)
    new_cards = {}
    for root, names in by_root.items():
        try:
            target, _ = get_voice_card_entry(scheduled, root, same_person_only=True)
            preset = None
            # When two joins introduce different spellings of one person,
            # let them agree on a card before filling an unfinished voice.
            if (target not in (None, root) and destinations[get_person_words(root)] == 1
                    and is_unfinished(target) and not is_borrowed(target, names)):
                preset = next((name for name in names if name in script_joins and name not in protected
                               and isinstance(cfg[name], dict) and not get_voice_alias(cfg[name])
                               and can_speak(name)), None)
            new_spelling = original_speakers is not None and root not in original_speakers and root not in cfg
            unused = new_spelling and not (remaining.get(target, set()) - {root})
            # Only an exact source can displace a partly working voice on
            # the lines of an existing speaker. A new spelling must work throughout.
            exact = set(names) & script_joins.keys()
            if (preset is None and target not in (None, root) and cfg[target]
                    and is_broken(cfg, target, require_all=new_spelling, speaker=root if exact else None)):
                target = None
            # A new spelling need not inherit an unused card if the surviving
            # and incoming speakers agree. Never overrule an exact choice.
            if ((target is None or unused) and is_split_person(scheduled, root)
                    and set(names).isdisjoint(get_saved_spellings(cfg, root))):
                active = {key for key in get_saved_spellings(cfg, root) if key in remaining.get(key, ())}
                incoming = {name for name in names if _has_own_voice(name, cfg[name])} if new_spelling else set()
                choices = active | (incoming or set(names))
                # Exact links into this join follow its chosen voice. The
                # completed plan checks whether those links can actually move.
                joining_targets = active | {root}
                # When all of them are links, they may already share a voice.
                comparable = {name for name in choices if not follows_join(name, joining_targets)} or choices
                exact_choices = comparable & (active | exact)
                if (active and get_shared_voice_name(scheduled, root, comparable) is not None
                        and all(can_speak(name) for name in choices)):
                    target = None
                elif (target is None and active and exact
                      and get_shared_voice_name(scheduled, root, exact_choices) is not None
                      and all(can_speak(name) for name in exact)):
                    # A fallback source must not veto an exact join whose
                    # voice already agrees with the surviving spelling.
                    names = [name for name in names if name in exact]
                # Two saved cards that no line uses must not cost the joined
                # speaker a voice that works. Without the script, keep both.
                elif target is None and (active or original_speakers is None):
                    if new_spelling and active and exact and not any(can_speak(name) for name in names):
                        active_key = get_shared_voice_name(scheduled, root, active)
                        if active_key is not None and can_speak(active_key):
                            cards_of_roots[root] = active_key
                    continue
        except AttributeError:
            continue
        names = [name for name in names if name != target]
        if not names:
            cards_of_roots[root] = target
            continue
        # Two joins can introduce Carol and CAROL together. With no card
        # for either, choose once, just as for two joins into Carol.
        if target is None and (person := get_person_key(root)):
            target = new_cards.setdefault(person, root)
        elif preset is not None and target is not None:
            unfinished_fallbacks[target] = preset
        elif target is not None and (remaining.get(target, set()) - {root}
                                     or (target != root and is_borrowed(target, names))):
            # A fallback destination can lend its old voice through an exact
            # link, even when no other line has that speaker's spelling.
            shared_targets[root] = target
            target = root
        cards_of_roots[root] = target or root
        joined.update(dict.fromkeys(names, target or root))
    # An unresolved spelling still in the script needs the same new
    # voice, even if removing a card makes a different fallback possible.
    for key, speakers in remaining.items():
        # A broken fallback may still have a saved version the user can select.
        if not isinstance(cfg[key], dict) or cfg[key].get("versions"):
            continue
        for speaker in speakers - {key}:
            person = get_person_key(speaker)
            if person in new_cards and is_broken(cfg, key, require_all=False):
                unbound[speaker] = person
    for speaker, person in unbound.items():
        if person in new_cards:
            cards_of_roots.setdefault(speaker, new_cards[person])
    kept = {*remaining, *protected, *joined.values()}
    moves = {name: root for name, root in joined.items() if name not in kept}

    def get_linked_card(card, root, *, version=False):
        """The last card on the link path of `card` that is joined into `root`. None: no such card, or a loop."""
        found, seen = None, set()
        while (name := get_voice_alias(card)) is not None:
            if name in seen or card.get("versions") or any(card.get(key) for key in TIMELINE_KEYS):
                return None  # Keep the link. Replacing it would drop the owner's voice changes.
            seen.add(name)
            card = cfg.get(name)
            if version and isinstance(card, dict) and (card.get("versions") or any(card.get(key) for key in TIMELINE_KEYS)):
                return None  # A version overlay cannot carry another card's timeline.
            # Alice now has the voice of Al. A change of his that spoke as Alice keeps the voice she had.
            if moves.get(name) == root or version and name == root and root in replaced:
                found = card
        return found if isinstance(found, dict) and found else None

    def speaks_through(card, root):
        """Whether the voice of `card` leads back to the characters that are joined into `root`."""
        names, seen, cards = set(), set(), [card]
        while cards:
            card = cards.pop()
            alias = get_voice_alias(card)
            names.update([alias] if alias else get_ensemble_member_names(card) if voice_category(card) == "ensemble" else [])
            cards.extend(cfg.get(name) for name in names - seen)
            seen |= names
        return root in names or any(joined.get(name) == root for name in names)

    def get_joined_card(root):
        """The proposed card and whether another speaker would lose the old voice."""
        own_key = shared_targets.get(root, root)
        own, names = cfg.get(own_key), [name for name in joined if joined[name] == root]
        cards = [cfg[name] for name in names if isinstance(cfg[name], dict)]
        if not isinstance(own, dict) or not own:
            own = None
        voice = linked = get_linked_card(own, root)
        chosen = linked is not None or _has_own_voice(own_key, own)
        if not chosen or linked is None and _is_voice_missing(own, is_usable):
            # A protected speaker can only fill an empty place. An ordinary
            # shared source can supply a voice without moving its card.
            unresolved_voice = None
            for name in names:
                if (not (name in moves or own is None or name in remaining and name not in protected)
                        or not _has_own_voice(name, cfg[name])):
                    continue
                usable = get_voice_usability(name)
                if usable is False or speaks_through(cfg[name], root):
                    continue
                if usable is True:
                    voice = cfg[name]
                    break
                # An unchecked LoRA needs a complete set of files. Prefer a single recording in a tie.
                if unresolved_voice is None or (voice_category(unresolved_voice) == "lora" and voice_category(cfg[name]) == "clone"):
                    unresolved_voice = cfg[name]
            else:
                voice = unresolved_voice
        if root in unfinished_fallbacks and (voice is None or linked is not None and _is_voice_missing(linked, is_usable)):
            # The link of the old card may lead to an unfinished card that joins too.
            voice, linked = cfg[unfinished_fallbacks[root]], None
        # A link through a joined card can come back to its owner on a later line.
        # Keep a working source even if its voice is the default.
        if voice is None:
            first = own_key if own else next((name for name in names if isinstance(cfg[name], dict)), None)
            alias = get_voice_alias(cfg.get(first))
            if (alias and (own is None or alias in names and not own.get("versions"))
                    and is_broken(cfg, first, require_all=not reviewed_entries, speaker=root)):
                voice = next((cfg[name] for name in names if name in moves and can_speak(name)
                              and not speaks_through(cfg[name], root)), None)
        if voice is None and own is None:
            if not cards:
                return (cfg[root] if root in cfg else cfg[names[0]]), False
            own = get_linked_card(cards[0], root) or cards[0]
        if voice is None:
            result = dict(own)
        else:
            result = {key: value for key, value in (own or {}).items() if key not in _CARD_VOICE_FIELDS}
            result.update((key, value) for key, value in voice.items() if key in _CARD_VOICE_FIELDS)
            if own is not None and linked is None:  # states that were set before a voice was
                result.update((key, own[key]) for key in _CARD_STATES if own.get(key) and not result.get(key))
        for name, card in ((name, cfg[name]) for name in names if isinstance(cfg[name], dict)):
            only_notes = chosen or voice is not None or _has_own_voice(name, card)
            for key, value in card.items():
                if not (only_notes and key in _CARD_VOICE_FIELDS):
                    result.setdefault(key, value)
        if voice_category(result) != "design" and not result.get("description"):  # then nothing speaks from it: a note
            result.update([("description", card["description"]) for card in (own, *cards)
                           if card is not None and card.get("description")][:1])
        # The speaking card comes last, so its recording, its choice for a line and its saved voice win.
        sources = [*{id(card): card for card in (voice, own, *cards) if card is not None}.values()][::-1]
        clips, lines, saved = ([card[key] for card in sources if key in card] for key in ("delivery_clips", "delivery_lines", "candidates"))
        if len(clips) > 1 and all(isinstance(part, dict) for part in clips):
            result["delivery_clips"] = {name: clip for part in clips for name, clip in part.items()}
        if len(lines) > 1 and all(isinstance(part, list) for part in lines):
            result["delivery_lines"] = [line for part in lines for line in part]
        if len(saved) > 1 and all(isinstance(part, list) for part in saved):
            result["candidates"] = list({repr(item.get("candidate_id") if isinstance(item, dict) else item): item
                                         for part in saved for item in part}.values())
        return result, voice is not None and linked is None

    def get_renamed_card(card, new_names, *, version=False):
        """The card with the new names in its link and its group. Alice speaks once in a group that had her and Al."""
        if not isinstance(card, dict) or not new_names:
            return card
        renamed = dict(card)
        alias, members = get_voice_alias(card), get_ensemble_member_names(card)
        if alias in new_names:
            # An overlay's legacy alias cannot override an inherited alias_of.
            # Keep the spelling of the field on both sides of that overlay.
            if (version or card.get("versions")) and not card.get("alias_of"):
                renamed["alias"] = new_names[alias]
            else:
                renamed.pop("alias", None)
                renamed["alias_of"] = new_names[alias]
        if not new_names.keys().isdisjoint(members):
            renamed["members"] = []
            for name in members:
                if name not in new_names:
                    renamed["members"].append(name)
                elif new_names[name] not in [*members, *renamed["members"]]:
                    renamed["members"].append(new_names[name])
        return renamed

    def get_saved_state(state, owner):
        linked = get_linked_card(state, owner, version=True)
        if linked is not None:  # the state spoke as a joined name, and that voice has no card of its own now
            state = {**{key: value for key, value in state.items() if key not in _CARD_VOICE_FIELDS},
                     "type": "custom", "voice": "Ryan", "seed": -1, "character_style": "", "default_style": "",
                     "adapter_generation_sha256": None,  # nothing of the voice under the state may stay
                     **{key: value for key, value in linked.items()
                        if key in _CARD_VOICE_FIELDS and key not in VERSION_OVERLAY_EXCLUDED}}
        return state

    def get_redirects(cards, moves, owners):
        """Only redirect a link when the destination can take the missing card's place.

        The graph includes every saved state. A line ID can move a change and a version
        with no scheduled lines can be selected again. All these links name exact keys.
        """
        if not moves:
            return {}, set(), set()
        edges, reverse = {}, {}
        saved, groups, members, timed = set(), set(), set(), set()
        saved_members, base_groups = set(), {}
        for name, card in cards.items():
            if not isinstance(card, dict):
                continue
            if any(card.get(key) for key in TIMELINE_KEYS):
                timed.add(name)
            versions = card.get("versions")
            for version, alias, group_members in get_saved_references(card):
                if alias:
                    refs = {alias}
                    if (version is not None and get_voice_alias(versions[version])
                            and (alias not in moves or get_person_key(name) != get_person_key(moves[alias]))):
                        saved.add(alias)
                elif group_members is not None:
                    refs = set(group_members)
                    groups.add(name)
                    members.update(refs)
                    if version is not None:
                        saved_members.update(refs)
                    else:
                        base_groups[name] = group_members
                else:
                    continue
                edges.setdefault(name, set()).update(refs)
                for ref in refs:
                    reverse.setdefault(ref, set()).add(name)

        # A borrowed timeline needs every link on the path to it. Saved
        # versions keep their own choice even when the base voice changes.
        used = get_reachable(cards.keys() - moves.keys(), edges)
        required = get_reachable(timed, reverse)
        # An alias that serves only spellings of the destination follows
        # that person. Keeping two voices here would block both spellings.
        for name in required & moves.keys():
            person = get_person_key(moves[name])
            links = get_reachable(reverse.get(name, ()), reverse)
            if person and all(get_person_key(owner) == person for owner in links):
                required.remove(name)
        active = get_reachable(owners, edges)
        # A surviving spelling can use the source through an exact alias.
        # Moving that link to a different person can split the old speaker.
        for name, target in moves.items():
            person = get_person_key(name)
            if (person and person != get_person_key(target)
                    and any(get_person_key(owner) == person for owner in reverse.get(name, set()) & active)):
                required.add(name)
            # A borrowed link can return to another spelling of the borrower.
            # Keep that shared voice when both spellings still speak.
            prior_voice = get_voice_alias(cfg[name])
            if prior_voice in remaining and get_person_key(prior_voice) != get_person_key(target):
                person = get_person_key(prior_voice)
                if person and any(owner != prior_voice and owner in remaining
                                  and get_person_key(owner) == person and get_voice_alias(cfg[owner]) == name
                                  for owner in reverse.get(name, ())):
                    required.add(name)
            # A spelling fallback finds the joined speaker's card, but an
            # unrelated speaker's exact link still names that old voice.
            if name in script_joins or cards[name] == cards[target]:
                continue
            person = get_person_key(target)
            # The other speaker may get a new name in this review too.
            linked = get_reachable(reverse.get(name, ()), reverse) & owners
            if any(get_voice_alias(cards[owner]) and get_person_key(owner) != person for owner in linked):
                required.add(name)
        # A group keeps its members when redirecting one would change
        # its card or combine two parts, even two copies of the same voice.
        for group in active & base_groups.keys():
            direct_members = base_groups[group]
            counts = Counter(moves.get(member, member) for member in direct_members)
            for member in get_reachable(direct_members, edges) & moves.keys():
                target = moves[member]
                if counts[target] > 1 or cards[member] != cards[target]:
                    required.add(member)
        saved_paths = get_reachable(saved, edges)
        for name in saved_paths & moves.keys():
            if cards[name] != cards[moves[name]]:
                required.add(name)
        for group in groups & saved_paths:
            saved_members.update(edges[group])
        required.update(get_reachable(saved_members, edges))

        # A redirect must neither close a loop nor put a group inside a group.
        # Include the other planned redirects when following a crossed join.
        for name, root in moves.items():
            edges.setdefault(name, set()).add(root)
            reverse.setdefault(root, set()).add(name)
        in_group = get_reachable(members, edges)
        leads_to_group = get_reachable(groups, reverse)
        for root in set(moves.values()):
            paths = get_reachable([root], edges)
            # A broken alias on the destination must not strand a working
            # link on a different card.
            try:
                broken = get_resolved_speaker(root, cards, match_script_spelling=False) not in cards
            except ValueError:
                broken = True
            required.update(name for name, target in moves.items() if target == root and (broken or name in paths))
        nested = {name for name, root in moves.items() if name in in_group and root in leads_to_group}
        redirects = {name: root for name, root in moves.items()
                     if name not in used or (name not in required and name not in nested)}
        return redirects, used - cards.keys(), moves.keys() - redirects.keys() - nested

    proposed, replaced = {}, set()
    for root in dict.fromkeys(joined.values()):
        proposed[root], changed = get_joined_card(root)
        if changed:
            replaced.add(root)
    old_keys = {speaker: key for key, speakers in remaining.items() for speaker in speakers if cfg[key]}
    exact_joins = {joined[name] for name in script_joins.keys() & joined.keys()}
    deferred = set()

    def get_plan():
        """Resolve spelling copies, alias paths and members before testing the exact cards we would save."""
        unchanged = {root: key for root, key in shared_targets.items() if proposed.get(root) == cfg[key]}
        cards = {**cfg, **{root: card for root, card in proposed.items() if root not in unchanged}}
        redirects = {name: unchanged.get(root, root) for name, root in moves.items() if root not in deferred}
        for root in set(redirects.values()) | (replaced - deferred - unchanged.keys()):
            card = cards[root]
            if isinstance(card, dict) and not get_voice_alias(card) and isinstance(card.get("versions"), dict):
                cards[root] = {**card, "versions": {key: get_saved_state(state, root)
                                                   for key, state in card["versions"].items()}}

        # A surviving spelling can need a copy of the old voice. When the
        # old voice was a link into the join, its card is now the joined one.
        # A card with no chosen or finished voice must not win over the voice of an exact join.
        bindings = {**old_keys, **{speaker: unchanged.get(key, key) for speaker, key in cards_of_roots.items()}}
        for speaker, key in old_keys.items():
            if (speaker not in cards_of_roots and key in replaced and key not in deferred and cards[key] != cfg[key]
                    and key not in exact_joins):
                cards[speaker] = cfg[key]
                bindings[speaker] = speaker
        gone, missing, retained = get_redirects(cards, redirects, set(bindings.values()))
        result = {}
        for name, card in cards.items():
            if name in gone:
                continue
            result[name] = get_renamed_card(card, gone)
            if gone and isinstance(card, dict) and isinstance(card.get("versions"), dict):
                result[name]["versions"] = {key: get_renamed_card(state, gone, version=True)
                                            for key, state in card["versions"].items()}

        # A saved version may still need the old card. Only the live link
        # of another spelling of the destination should follow the join.
        for name in dict.fromkeys(bindings.values()):
            alias = get_voice_alias(result.get(name))
            if alias not in retained:
                continue
            target = redirects[alias]
            if name != target and get_person_key(name) == get_person_key(target):
                card = get_renamed_card(result[name], {alias: target})
                if can_speak(name, {**result, name: card}):
                    result[name] = card

        # Adding an exact key may make a different spelling ambiguous. Each
        # pass binds at least one spelling permanently or finishes the check.
        expected = {speaker: key for speaker, key in bindings.items() if key in result}
        conflicts = []
        while cards_of_roots:
            effective = get_scheduled(result)
            added = False
            for speaker, key in expected.items():
                exact = speaker in missing and speaker in cards_of_roots
                if speaker not in result and (exact or get_stored_key(speaker, effective) != key):
                    result[speaker], added = result[key], True
            if added:
                continue
            try:
                conflicts = get_split_people(effective, expected, cards_of_roots)
            except AttributeError:
                break  # A malformed legacy style is checked on its own line.
            # The editor also checks unused spellings if one is missing.
            # Bind those speakers explicitly, then recheck the whole plan.
            for spellings, _ in conflicts:
                for speaker in spellings:
                    if speaker not in result:
                        result[speaker], added = result[expected[speaker]], True
            if not added:
                break
        return result, conflicts, gone, unchanged

    while True:
        result, conflicts, gone, unchanged_targets = get_plan()
        # A borrowed version can point back to the new owner. Check the
        # actual voices at each change, since two links may never play together.
        broken = {key for key in (replaced - deferred) & cfg.keys()
                  if cfg[key] and is_broken(result, key, require_all=True)
                  and not is_broken(cfg, key, require_all=True)}
        if broken:
            proposed.update((key, cfg[key]) for key in broken)
            deferred.update(broken)
            continue
        retry = False
        for spellings, _ in conflicts:
            targets = {cards_of_roots[n] for n in spellings if n in cards_of_roots} & (proposed.keys() - deferred)
            if not targets:
                continue
            try:
                previous = get_shared_voice_name(scheduled, spellings[0], {old_keys[n] for n in spellings if n in old_keys})
            except AttributeError:
                previous = None
            # Defer each destination at most once. Its source cards stay,
            # so rebuild references before checking another conflict.
            for key in targets:
                original = shared_targets.get(key, key)
                if cfg.get(original):
                    proposed[key] = cfg[original]
                elif previous is not None:
                    proposed[key] = cfg[previous]
                else:
                    proposed.pop(key, None)
            deferred.update(targets)
            retry = True
        if not retry:
            break

    moved = len(gone) + len({root for name, root in joined.items()
                            if name not in gone and root not in unchanged_targets
                            and root in proposed and (root not in cfg or result[root] != cfg[root])})
    if not moved and result != cfg:
        moved = 1  # A spelling now needs its own card, even if no source moved.
    try:
        return copy.deepcopy(result), moved
    except RecursionError as error:
        raise ValueError("Voice configuration nesting exceeds maximum supported depth") from error


def _remap_voice_config(voice_config_path, mapping, *, return_identity=False, strict=False,
                        expected_sha256=None, stage_only=False, keep_sources=(), remaining_speakers=(),
                        original_speakers=None, is_usable=None, reviewed_entries=()):
    """Rename voice keys; optionally stage bytes for a shared commit."""
    import hashlib
    def result(moved, identity=None, staged=None):
        if stage_only:
            return moved, identity, staged
        return (moved, identity) if return_identity else moved
    if not voice_config_path or not mapping:
        return result(0, get_review_sidecar_identity(voice_config_path))
    if not os.path.exists(voice_config_path) and not strict:
        return result(0, get_review_sidecar_identity(voice_config_path))
    # Hold the lock across the whole read-modify-write so this can't lose an
    # update to (or clobber) a concurrent write from the UI, e.g. "apply cast
    # to multiple books" writing the same companion voice_config.json.
    try:
        with file_lock(voice_config_path):
            if strict:
                present = os.path.exists(voice_config_path)
                if not present:
                    if expected_sha256 is None:
                        return result(0, get_review_sidecar_identity(voice_config_path))
                    raise OSError(
                        f"Review stopped: the required voice config {get_safe_file_name(voice_config_path)} "
                        "disappeared before remapping. The old script was kept; retry.")
                with open(voice_config_path, 'rb') as stream:
                    raw = stream.read()
                try:
                    cfg = _loads_bounded_json(raw, limit=_MAX_VOICE_CONFIG_DEPTH)
                except (ValueError, UnicodeError) as error:
                    raise ValueError(
                        f"Invalid voice configuration at {get_safe_file_name(voice_config_path)}: "
                        f"{get_safe_error(error)}"
                    ) from error
                if not isinstance(cfg, dict):
                    raise ValueError(f"Invalid voice configuration at {get_safe_file_name(voice_config_path)}")
            else:
                try:
                    cfg = safe_load_json(voice_config_path)
                except RecursionError:
                    cfg = None
                if cfg is not None and (not isinstance(cfg, dict) or is_voice_config_depth_exceeded(cfg)):
                    cfg = None
            if cfg is None:
                return result(0, get_review_sidecar_identity(voice_config_path))
            cfg, moved = _remapped_voice_config(cfg, mapping, keep_sources=keep_sources,
                                                 remaining_speakers=remaining_speakers,
                                                 original_speakers=original_speakers, is_usable=is_usable,
                                                 reviewed_entries=reviewed_entries)
            staged = cfg if moved else None
            staged_payload = (json.dumps(cfg, ensure_ascii=False, indent=2,
                                 allow_nan=False).encode('utf-8') if moved else None)
            if moved and not stage_only:
                try:
                    atomic_json_write(cfg, voice_config_path, allow_nonatomic_fallback=False)
                except OSError as e:
                    if e.errno == errno.EXDEV:
                        # The strict writer refused a cross-device publish. Stop
                        # before the review publishes its output: the in-memory
                        # remap has not reached disk, so the voice config is still
                        # the last good version.
                        record_failure('voice_config_remap_write_exdev', e, task='review',
                                       resource=voice_config_path, operation='remap_voice_config')
                        raise OSError(errno.EXDEV,
                            f"Review stopped: the voice config could not be written atomically "
                            f"at {get_safe_file_name(voice_config_path)} (errno {errno.EXDEV}, EXDEV cross-device "
                            "link). Keep the data directory on one filesystem, then retry. "
                            "The voice config on disk is unchanged.") from e
                    if moved and strict:
                        # A required remap that cannot be written must stop the
                        # review before it publishes a renamed script whose
                        # voice keys were left behind.
                        raise OSError(
                            f"Review stopped: the required voice remap could not be "
                            f"written to {get_safe_file_name(voice_config_path)} ({get_safe_error(e)}). The old voice file "
                            "was kept; retry after the storage error is resolved.") from e
                    print(f"  Warning: failed to write {get_safe_file_name(voice_config_path)}: {get_safe_error(e)}")
                    moved = 0
                    staged = None
            if stage_only:
                identity = ({'path': os.path.abspath(voice_config_path),
                             'sha256': hashlib.sha256(staged_payload).hexdigest()}
                            if staged is not None
                            else get_review_sidecar_identity(voice_config_path))
                return result(moved, identity, staged)
            return result(moved, get_review_sidecar_identity(voice_config_path))
    except TimeoutError as e:
        if mapping and strict:
            raise OSError(
                f"Review stopped: the required voice remap could not lock "
                f"{get_safe_file_name(voice_config_path)} ({get_safe_error(e)}). The old voice file was kept; retry "
                "after the competing writer finishes.") from e
        print(f"  Warning: could not lock {get_safe_file_name(voice_config_path)} for speaker remap ({get_safe_error(e)}); skipping.")
        return result(0, get_review_sidecar_identity(voice_config_path))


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


def get_typed_metadata(entry):
    """Return a recursive JSON-type-preserving identity of non-text fields."""
    return _entries_fingerprint({key: value for key, value in entry.items() if key != 'text'})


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


REVIEW_ATTRIBUTION_RULE = (
    'Speaker labels, including NARRATOR, may be corrected using the text and context. '
    'Input speaker/type labels and Boolean spoken flags are fallible hints, not '
    'attribution locks. Use NARRATOR for actual narration; do not relabel it without '
    'contextual evidence. Return the required labels and any documented optional annotation corrections.')


from speaker_traits import GENDERS, AGE_GROUP_NAMES

REVIEW_ANNOTATION_SCHEMA = {
    'type': {'type': ['string', 'null'], 'enum': ['NARRATOR', 'SPOKEN', None]},
    'spoken': {'type': ['boolean', 'null']},
    'speaker_gender': {'type': ['string', 'null'], 'enum': [*GENDERS, None]},
    'speaker_age_group': {'type': ['string', 'null'], 'enum': [*AGE_GROUP_NAMES, None]},
    'speaker_ageless': {'type': ['boolean', 'null']},
}
REVIEW_ANNOTATION_RULE = (
    'You may also return corrected annotations: type (NARRATOR or SPOKEN), spoken '
    '(Boolean), speaker_gender (' + ', '.join(GENDERS) + '), speaker_age_group ('
    + ', '.join(AGE_GROUP_NAMES) + '), speaker_ageless (Boolean). '
    'Use the passage context and evidence for the corrected speaker at this point '
    'in the story; do not invent traits. Omit type to retain the source role hint. '
    'Omit spoken, speaker_gender, speaker_age_group and speaker_ageless to retain '
    'their existing values when the speaker stays the same or use known values for '
    'a corrected speaker. Stale speaker attributes are cleared and reported when '
    'the corrected speaker has unknown or conflicting attributes and you supply '
    'none. Use null only to explicitly clear an annotation. '
    'The keys source_span, provenance and pause_after, and all other input-only '
    'metadata keys, including unrecognized extra keys, are protected: do not return '
    'or edit them; they are restored from the original entries, so omitting them '
    'does not remove them from the saved script. Do not invent metadata keys. ')
REVIEW_BRACKET_ROLE_RULE = (
    'Entries with bracket_role "system" must keep speaker SYSTEM; entries with '
    'bracket_role "speech" are spoken lines and must not be relabeled NARRATOR.')
REVIEW_CLASSIC_RESPONSE_RULE = (
    'REVIEW RESPONSE CONTRACT (takes precedence over conflicting format instructions): '
    'Return a JSON array with speaker, text and instruct string fields in every entry. '
    + REVIEW_ANNOTATION_RULE +
    'Preserve all text in its original order. Split or '
    'merge only when text and source metadata can be preserved. Never omit '
    'speaker, text or instruct.')
REVIEW_LABEL_SCHEMA = {"name": "review_labels", "schema": {
    "type": "array", "items": {"type": "object", "properties": {
        "n": {"type": "integer"}, "speaker": {"type": "string"},
        "instruct": {"type": "string"}, **REVIEW_ANNOTATION_SCHEMA},
        "required": ["n", "speaker", "instruct"], "additionalProperties": False}}}
REVIEW_LABEL_SYSTEM = (
    'Review speaker identities and TTS delivery instructions for an audiobook. '
    'Use speech tags and surrounding context to correct the speaker of each entry. '
    'Return ONLY a JSON array with n, speaker and instruct in each object, one '
    'object per input index including unchanged entries. Speaker names are '
    'UPPERCASE; narration uses NARRATOR. Never return text, change entry boundaries, '
    'or label the surrounding context. ' + REVIEW_ANNOTATION_RULE + REVIEW_ATTRIBUTION_RULE)


def get_review_response_contract(params):
    return REVIEW_LABEL_SYSTEM if params.review_labels_only else REVIEW_CLASSIC_RESPONSE_RULE


def get_review_annotations(entry):
    return {key: copy.deepcopy(entry[key]) for key in REVIEW_ANNOTATION_SCHEMA if key in entry}


def get_review_annotation_findings(entry, number):
    findings = []
    for key, value in get_review_annotations(entry).items():
        schema = REVIEW_ANNOTATION_SCHEMA[key]
        valid = (value is None or (type(value) is bool if 'boolean' in schema['type']
                 else isinstance(value, str) and value in schema['enum']))
        if not valid:
            findings.append({'code': 'review_annotation_value', 'entry_number': number,
                             'field': key, 'message': ('Review annotation ' + key + ' must be ' +
                                 ('a Boolean or null.' if 'boolean' in schema['type'] else
                                  ', '.join(str(value) for value in schema['enum']) + '.'))})
    return findings



def get_review_prompt_entry(entry):
    """Show only contract-valid optional annotations; bind unchanged facts to source."""
    invalid = {finding['field'] for finding in get_review_annotation_findings(entry, 0)}
    return {key: copy.deepcopy(value) for key, value in entry.items()
            if key != SCRIPT_POLICY_KEY and key not in invalid}


def apply_review_annotations(entry, reply):
    for key, value in get_review_annotations(reply).items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value
    return entry


def get_review_row_in_source_key_order(source, row):
    """Return ``row`` shaped like ``source`` without losing reviewed values.

    A surviving source key keeps its original position with the edited value;
    a key review removed is dropped; a key genuinely introduced by review is
    appended in ``row``'s deterministic insertion order (schema order for plain
    annotation edits, donor order for speaker rebinding). Relative order of
    every surviving source key is therefore identical before and after review
    (#2257).
    """
    order = list(source) + [key for key in row if key not in source]
    return {key: row[key] for key in order if key in row}


def is_review_same_file(first, second):
    """Whether two spellings name one physical file (including parent aliases)."""
    from utils import is_same_review_file
    return is_same_review_file(first, second)


def is_review_recorded_path(recorded, candidate):
    """Compare a fact's recorded path using physical identity when possible."""
    if not isinstance(recorded, str) or not candidate:
        return False
    if os.path.exists(recorded) and os.path.exists(candidate):
        return is_review_same_file(recorded, candidate)
    return os.path.abspath(recorded) == os.path.abspath(candidate)


_LINEAGE_SEPARATOR = object()
_LINEAGE_HASH_BASE = 1000003
_LINEAGE_HASH_MASK = (1 << 64) - 1


def get_review_token_rolling_hash(tokens):
    """Return an order-sensitive digest of ``tokens`` in one linear pass."""
    total = 0
    for token in tokens:
        total = (total * _LINEAGE_HASH_BASE
                 + (hash(token) & _LINEAGE_HASH_MASK)) & _LINEAGE_HASH_MASK
    return total


def get_review_token_prefix_hashes(tokens):
    """Return the rolling digest of every prefix of ``tokens`` (index 0 empty)."""
    hashes = [0]
    total = 0
    for token in tokens:
        total = (total * _LINEAGE_HASH_BASE
                 + (hash(token) & _LINEAGE_HASH_MASK)) & _LINEAGE_HASH_MASK
        hashes.append(total)
    return hashes


class _ReviewSourceRowIndexEntry:
    """One distinct source token tuple at a given length."""

    __slots__ = ('key', 'positions', 'layouts')

    def __init__(self, key, position):
        self.key = key
        self.positions = [position]
        self.layouts = None


def get_review_source_length_index(source_tokens, source_rows):
    """Index source rows by token length, then by order-sensitive digest.

    Grouping by length means a target is only matched against prefix lengths
    that actually occur in the source. Within a length, a single rolling digest
    per distinct row makes prefix lookup a dictionary probe rather than a slice
    and hash of ``target[:length]`` for every candidate length. A digest
    collision is resolved by exact token comparison, and repeated identical
    rows record the maximum position of each layout so a whole-row match costs
    one layout probe per layout instead of one step per duplicate position.
    Returns ``(index, single_length)``. When every non-empty source row has
    one length (the common case), the bucket is keyed by the exact tuple so a
    query is the original one C-level slice-and-hash lookup; otherwise buckets
    are keyed by digest and the query hashes the target once.
    """
    lengths = {len(tokens) for tokens in source_tokens if tokens}
    single_length = next(iter(lengths)) if len(lengths) == 1 else None
    index = {}
    for position, tokens in enumerate(source_tokens):
        if not tokens:
            continue
        bucket = index.setdefault(len(tokens), {})
        key = tuple(tokens)
        if single_length is None:
            bucket_key = get_review_token_rolling_hash(tokens)
        else:
            # The exact tuple is both the bucket key and the verification key.
            bucket_key = key
        existing = bucket.get(bucket_key)
        if existing is None:
            bucket[bucket_key] = _ReviewSourceRowIndexEntry(key, position)
            continue
        if single_length is not None:
            # Exact-key bucket: a repeat is the same row, never a collision.
            entries = (existing,)
        else:
            entries = existing if isinstance(existing, list) else [existing]
            if entries is not existing:
                bucket[bucket_key] = entries
        for entry in entries:
            if entry.key == key:
                entry.positions.append(position)
                if entry.layouts is None:
                    entry.layouts = {}
                    for earlier in entry.positions:
                        entry.layouts[tuple(source_rows[earlier])] = earlier
                else:
                    entry.layouts[tuple(source_rows[position])] = position
                break
        else:
            entries.append(_ReviewSourceRowIndexEntry(key, position))
    return index, single_length


def get_review_token_prefix_equal(target, length, key):
    """Exact equality of ``target[:length]`` and a source row's token tuple."""
    if len(key) != length:
        return False
    for offset in range(length):
        if target[offset] != key[offset]:
            return False
    return True


def get_review_source_prefix_entries(target, index, lengths, single_length=None):
    """Yield ``(length, positions, layouts)`` for source rows prefixing ``target``.

    ``lengths`` is the source's sorted distinct row lengths. One rolling-hash
    pass over ``target`` replaces a slice and hash of ``target[:length]`` per
    length, so a query costs O(target tokens + matching rows), independent of
    unrelated source lengths. When the source has a single distinct row length,
    ``single_length`` selects the exact tuple bucket so the query is one
    C-level slice-and-hash lookup. ``layouts`` maps a full-row layout to its
    greatest position when the matched tuple occurs more than once, else None.
    """
    target_len = len(target)
    if single_length is not None:
        if single_length <= target_len:
            entry = index[single_length].get(tuple(target[:single_length]))
            if entry is not None:
                yield single_length, entry.positions, entry.layouts
        return
    prefix_hashes = get_review_token_prefix_hashes(target)
    for length in lengths:
        if length > target_len:
            break
        entries = index[length].get(prefix_hashes[length])
        if entries is None:
            continue
        if not isinstance(entries, list):
            entries = (entries,)
        for entry in entries:
            if get_review_token_prefix_equal(target, length, entry.key):
                yield length, entry.positions, entry.layouts


def get_review_lineage_z_array(pattern, text):
    """Return ``(z_array, offset)`` for ``pattern + [separator] + text``.

    Exact (no hashing): the window of ``text`` at ``index`` equals ``pattern``
    exactly when ``z_array[offset + index] >= len(pattern)``. Used only when
    many candidate windows share one target so their equality is decided by a
    single linear pass instead of re-walking each window.
    """
    sequence = list(pattern) + [_LINEAGE_SEPARATOR] + list(text)
    size = len(sequence)
    z = [0] * size
    left = right = 0
    for index in range(1, size):
        if index <= right:
            z[index] = min(right - index + 1, z[index - left])
        while index + z[index] < size and sequence[z[index]] == sequence[index + z[index]]:
            z[index] += 1
        if index + z[index] - 1 > right:
            left = index
            right = index + z[index] - 1
    return z, len(pattern) + 1


def get_review_source_order_templates(rows, source_rows, source_limit=None):
    """Derive each reviewed row's source key order from verified text lineage.

    Only the verified consumed prefix of the source is considered when a limit
    is supplied, so retained checkpoint rows cannot borrow a future batch's
    layout. Ambiguous derivations (including empty/punctuation-only rows and
    alternative multi-row groups) return None.

    A character merged row takes its last parent's layout, which is the
    binder's own rule, so reuse and --force-review agree. A NARRATOR run is the
    one legitimate exception: post-review narrator merging emits the run in its
    first row's layout, and that first row may itself be a model merge, so any
    consumed parent layout is authentic for a NARRATOR merge. A NARRATOR row in
    any other layout is a stale publication and is replaced by the last parent.

    Source rows are indexed by token length then rolling digest with exact
    verification, so a row can only start a group when it is a prefix of the
    target. A query hashes the target's tokens once and probes one digest per
    distinct source length, so its cost is O(target tokens) rather than a slice
    and hash of every prefix. An exact-length match is resolved from the
    precomputed distinct layouts, so repeated identical rows cost one layout
    probe rather than one step per duplicate position. A group's end offset is
    fixed by its start row, so candidates reduce to one boundary lookup and one
    exact window check: a full receipt reuse or checkpoint resume is linear in
    the consumed tokens plus the rows that actually start at a matching prefix,
    with no growing prefix copies or repeated suffix scans.
    """
    if not rows or not source_rows:
        return None
    limit = len(source_rows) if source_limit is None else min(len(source_rows), source_limit)
    if limit <= 0:
        return None
    source_rows = source_rows[:limit]
    output_tokens = [normalize_text(row.get('text', '')).split() for row in rows]
    source_tokens = [normalize_text(row.get('text', '')).split() for row in source_rows]
    if any(not tokens for tokens in output_tokens):
        return None

    source_index, source_single_length = get_review_source_length_index(
        source_tokens, source_rows)
    source_lengths = sorted(source_index)
    source_offsets = [0] * (len(source_tokens) + 1)
    for position, tokens in enumerate(source_tokens):
        source_offsets[position + 1] = source_offsets[position] + len(tokens)
    source_token_count = source_offsets[-1]
    # The first row boundary at each token offset. Empty rows repeat an offset,
    # so ``setdefault`` keeps the earliest index, which is the row that actually
    # completed the preceding non-empty row.
    boundary_at = {}
    for position, offset in enumerate(source_offsets):
        boundary_at.setdefault(offset, position)

    def window_matches(first, last, target):
        offset = 0
        for position in range(first, last + 1):
            row_tokens = source_tokens[position]
            width = len(row_tokens)
            if row_tokens != target[offset:offset + width]:
                return False
            offset += width
        return offset == len(target)

    # The same target text can be queried once per skipped source row. Cache
    # the verified prefix entries for the immediately previous target only, so
    # repeated targets re-filter by ``start`` instead of re-verifying prefixes;
    # memory stays O(matches for one target).
    prefix_cache_key = None
    prefix_cache_matches = None

    def get_prefix_matches(target):
        nonlocal prefix_cache_key, prefix_cache_matches
        key = tuple(target)
        if prefix_cache_matches is None or key != prefix_cache_key:
            prefix_cache_key = key
            prefix_cache_matches = list(get_review_source_prefix_entries(
                target, source_index, source_lengths, source_single_length))
        return prefix_cache_matches

    def iter_verified_groups(candidates, target):
        """Yield ``(first, last)`` groups whose rows exactly spell ``target``."""
        if not candidates:
            return
        target_len = len(target)
        first_min = min(first for first, _ in candidates)
        last_max = max(last for _, last in candidates)
        region_size = source_offsets[last_max + 1] - source_offsets[first_min]
        # One exact Z pass over the covered rows is O(target + region); direct
        # per-candidate comparison is bounded by O(candidates * target). Take the
        # cheaper exact route, so duplicate-prefix surpluses never re-walk a
        # shared suffix per candidate.
        if len(candidates) * target_len <= target_len + region_size:
            for first, last in candidates:
                if window_matches(first, last, target):
                    yield first, last
            return
        region = []
        for position in range(first_min, last_max + 1):
            region.extend(source_tokens[position])
        z, base = get_review_lineage_z_array(target, region)
        region_base = source_offsets[first_min]
        for first, last in candidates:
            if z[base + source_offsets[first] - region_base] >= target_len:
                yield first, last

    def iter_target_layout_hits(target, start):
        """Yield ``(layout, trigger position)`` for layouts reachable from ``start``.

        Exact-length occurrences report their own position; a multi-row group
        reports its first row, the greatest position at which it becomes
        reachable. A layout is therefore reachable for a query bounded by
        ``query_start`` exactly when its trigger is ``>= query_start``.
        """
        target_len = len(target)
        for length, positions, exact_layouts in get_prefix_matches(target):
            if positions[-1] < start:
                continue
            if length == target_len:
                # The starting row already consumes the whole target. Duplicate
                # rows share one tuple, so probe the distinct layouts (bounded by
                # the number of key orders) instead of every matching position.
                if exact_layouts is None:
                    first = positions[0]
                    if first >= start:
                        yield tuple(list(source_rows[first])), first
                else:
                    for layout, last_position in exact_layouts.items():
                        if last_position >= start:
                            yield layout, last_position
                continue
            candidates = []
            begin = bisect.bisect_left(positions, start)
            for offset in range(begin, len(positions)):
                first = positions[offset]
                # Not enough tokens remain from this row to reach the target.
                if source_token_count - source_offsets[first] < target_len:
                    continue
                # A group of whole rows can only end where a row boundary sits
                # exactly target_len tokens after its start.
                end = boundary_at.get(source_offsets[first] + target_len)
                if end is None:
                    continue
                candidates.append((first, end - 1))
            for first, last in iter_verified_groups(candidates, target):
                yield tuple(list(source_rows[last])), first

    def scan_target_layouts(target, start):
        """Reachable layouts for one query, verifying each candidate once."""
        layouts = set()
        for layout, _position in iter_target_layout_hits(target, start):
            layouts.add(layout)
            if len(layouts) > 1:
                break
        return layouts

    def analyze_target(target, start):
        """Verify every group of ``target`` reachable from ``start`` once.

        Returns ``(build_start, trigger_positions, trigger_layouts)`` so a later,
        larger start is answered by one bisect instead of re-verifying anything.
        """
        layout_trigger = {}
        for layout, position in iter_target_layout_hits(target, start):
            if layout_trigger.get(layout, -1) < position:
                layout_trigger[layout] = position
        ordered = sorted(layout_trigger.items(), key=lambda item: item[1])
        triggers = [position for _layout, position in ordered]
        layouts = [layout for layout, _position in ordered]
        return start, triggers, layouts

    # Repeated identical targets (a receipt reuse or checkpoint resume of
    # identical multi-row merges) would otherwise rebuild the same exact
    # verification for every output row. A target seen once is answered by the
    # uncached scan, so the distinct-target common path keeps its old cost; on
    # the first repeat its verified trigger summary is built once and stays
    # resident for the rest of the call, so intervening single-use rows cannot
    # evict it. The key is the exact target tokens; source rows, source_limit
    # and starts are fixed/clamped for the call, so no entry can leak across
    # sources or limits. Retained state is one exact key tuple per distinct
    # target plus, for a repeated target, one trigger per distinct layout that
    # was actually verified, i.e. bounded by the one verification pass spent on
    # that target.
    target_analyses = {}
    unseen_target = object()
    last_query_key = None
    last_query_result = None

    def reachable_layouts(analysis, start):
        _build_start, triggers, layouts = analysis
        begin = bisect.bisect_left(triggers, start)
        reachable = len(triggers) - begin
        if reachable > 1:
            return {layouts[begin], layouts[begin + 1]}
        if reachable == 1:
            return {layouts[begin]}
        return set()

    def token_groups(target, start):
        """Distinct contiguous source groups from ``start`` producing ``target``.

        A target's verification is amortized across repeats: the first repeat
        builds the trigger summary, later queries only bisect it. The result is
        capped at two because every caller asks only whether it is ambiguous.
        """
        nonlocal last_query_key, last_query_result
        target_len = len(target)
        # The common fixed-length apposition is the exact-length branch with no
        # multi-row candidate; keep its original O(distinct layouts) cost and
        # skip the amortization bookkeeping entirely.
        if source_single_length is not None:
            if target_len < source_single_length:
                return set()
            if target_len == source_single_length:
                entry = source_index[source_single_length].get(tuple(target))
                if entry is None or entry.positions[-1] < start:
                    return set()
                if entry.layouts is None:
                    first = entry.positions[0]
                    if first < start:
                        return set()
                    return {tuple(list(source_rows[first]))}
                reachable = []
                for layout, last_position in entry.layouts.items():
                    if last_position >= start:
                        reachable.append(layout)
                        if len(reachable) > 1:
                            return {reachable[0], reachable[1]}
                return set(reachable)
        key = tuple(target)
        signature = (key, start)
        # The merge and split checks ask the identical question in one step.
        if signature == last_query_key:
            return last_query_result
        last_query_key = signature
        cached = target_analyses.get(key, unseen_target)
        if cached is unseen_target:
            # First sight: keep the previous uncached scan cost and only record
            # that the target was seen, so a single-use row never pays for the
            # full verification an analysis performs.
            target_analyses[key] = None
            result = scan_target_layouts(target, start)
        elif cached is None or cached[0] > start:
            # First repeat, or a query that starts before the retained build:
            # verify every reachable group once and keep the summary for the
            # rest of the call.
            analysis = analyze_target(target, start)
            target_analyses[key] = analysis
            result = reachable_layouts(analysis, start)
        else:
            result = reachable_layouts(cached, start)
        last_query_result = result
        return result

    templates = [None] * len(rows)
    skipped = set()
    out = 0
    source = 0
    while out < len(rows) and source < len(source_rows):
        tokens = source_tokens[source]
        if not tokens:
            source += 1
            continue
        target = output_tokens[out]
        if len(token_groups(target, source)) > 1:
            return None
        merged = None
        offset = 0
        target_len = len(target)
        # Compare only the newly consumed row against the matching target slice;
        # copying and re-comparing the growing accumulation was quadratic.
        for following in range(source, len(source_tokens)):
            row_tokens = source_tokens[following]
            end = offset + len(row_tokens)
            if end > target_len or row_tokens != target[offset:end]:
                break
            offset = end
            if offset == target_len:
                merged = following
                break
        if merged is not None and merged > source:
            parent_layouts = {tuple(list(source_rows[index]))
                              for index in range(source, merged + 1)}
            narrator_run = (str(rows[out].get('speaker', '')).strip().casefold()
                            == 'narrator')
            if narrator_run and tuple(list(rows[out])) in parent_layouts:
                templates[out] = list(rows[out])
            else:
                templates[out] = list(source_rows[merged])
            out += 1
            source = merged + 1
            continue
        split = None
        offset = 0
        tokens_len = len(tokens)
        for size in range(1, len(rows) - out + 1):
            row_tokens = output_tokens[out + size - 1]
            end = offset + len(row_tokens)
            if end > tokens_len or row_tokens != tokens[offset:end]:
                break
            offset = end
            if offset == tokens_len:
                split = size
                break
        if split is not None:
            if len(token_groups(tokens, source)) > 1:
                return None
            template = list(source_rows[source])
            for index in range(out, out + split):
                templates[index] = template
            out += split
            source += 1
            continue
        skipped.add(tuple(tokens))
        source += 1
    if out != len(rows):
        return None
    emitted = {tuple(tokens) for tokens in output_tokens}
    ambiguous = skipped.union(tuple(tokens) for tokens in source_tokens[source:])
    if ambiguous.intersection(emitted):
        return None
    return templates


def get_review_rows_in_templates_order(rows, templates):
    """Apply ordered source templates to rows without changing their values."""
    return [get_review_row_in_source_key_order(template, row)
            for template, row in zip(templates, rows, strict=True)]


def get_review_rows_bound_to_source_order(rows, source_rows, source_limit=None):
    """Apply the shared lineage protocol to retained or reused rows.

    Ambiguous lineage is never guessed: the rows are returned untouched so a
    publication cannot be reassigned to the wrong source layout.
    """
    templates = get_review_source_order_templates(rows, source_rows, source_limit)
    if templates is None:
        return rows
    return get_review_rows_in_templates_order(rows, templates)


def ensure_reused_review_output_key_order(input_path, output_path, source_entries,
                                          source_bytes, expected_output_sha256, *,
                                          source_identity=None, data_dir=None,
                                          receipt_bytes=None, legacy_fact=None,
                                          direction='forward', observed_output_bytes=None,
                                          execution_sha256=None,
                                          legacy_execution_sha256=()):
    """Validate and rebind one reused publication under the output lock.

    Both files and the source witness are revalidated immediately before the
    single recoverable commit. ``observed_output_bytes`` must be the exact bytes
    captured by the coherent snapshot that authenticated this reuse: anything
    else (including a key-order-only edit that leaves the entry digest intact)
    is refused for in-place and out-of-place outputs alike. An active
    same-execution checkpoint that appeared after the match is refused under the
    same lock. Layout comes from verified lineage; an ambiguous mapping is a
    no-op. Output rebinding and legacy receipt migration share one rollback, so
    neither can be left partially published.
    """
    from script_selection_binding import verify_review_source_identity
    authenticated = ((legacy_fact or {}).get('output_sha256')
                     or expected_output_sha256)
    acceptable_executions = {item for item in (execution_sha256, *legacy_execution_sha256)
                             if isinstance(item, str)}
    receipt_path = get_review_receipt_path(output_path)
    checkpoint_path = _checkpoint_path(output_path)
    same_file = is_review_same_file(input_path, output_path)
    with file_lock(output_path):
        current_receipt = None
        if os.path.exists(receipt_path):
            with open(receipt_path, 'rb') as stream:
                current_receipt = stream.read()
        if receipt_bytes is not None and current_receipt != receipt_bytes:
            raise ValueError('The completed review receipt changed during reuse.')
        if os.path.exists(checkpoint_path):
            try:
                checkpoint = _load_bounded_checkpoint_document(checkpoint_path)
            except (OSError, ValueError, TypeError) as error:
                raise ValueError(
                    'A review checkpoint changed during completion reuse.') from error
            if (isinstance(checkpoint, dict)
                    and checkpoint.get('execution_sha256') in acceptable_executions):
                raise ValueError(
                    'A review checkpoint became active during completion reuse.')
        with open(output_path, 'rb') as stream:
            output_bytes = stream.read()
        if observed_output_bytes is None:
            raise ValueError('The reviewed output was not authenticated for reuse.')
        if output_bytes != observed_output_bytes:
            raise ValueError('The reviewed output changed after it was observed for reuse.')
        try:
            published = _loads_bounded_json(output_bytes.decode('utf-8'))
        except (ValueError, UnicodeError) as error:
            raise ValueError('The reviewed output is unreadable during reuse.') from error
        if not isinstance(published, list) or not published:
            raise ValueError('The reviewed output changed during completion reuse.')
        authenticated_now = get_review_entries_fingerprint(published) == authenticated
        # A direct hit must be authenticated by the coherent snapshot; an edit
        # in the snapshot -> observation window is never a completion reuse.
        # A legacy migration instead records a historical validated digest that
        # may legitimately differ from bytes an editor published since; it is
        # allowed out of place because it authenticates no current byte.
        if legacy_fact is None and not authenticated_now:
            raise ValueError('The reviewed output changed during completion reuse.')
        if legacy_fact is not None and same_file and not authenticated_now:
            raise ValueError('The reviewed output changed during completion reuse.')
        with open(input_path, 'rb') as stream:
            if stream.read() != source_bytes:
                raise ValueError('The review input changed during completion reuse.')
        if source_identity is not None and data_dir is not None:
            verify_review_source_identity(data_dir, source_identity)
        rebound = published
        if not same_file and authenticated_now:
            templates = get_review_source_order_templates(published, source_entries)
            if templates is not None:
                candidate = get_review_rows_in_templates_order(published, templates)
                if [list(row) for row in candidate] != [list(row) for row in published]:
                    rebound = candidate
        with open(input_path, 'rb') as stream:
            if stream.read() != source_bytes:
                raise ValueError('The review input changed during completion reuse.')
        if source_identity is not None and data_dir is not None:
            verify_review_source_identity(data_dir, source_identity)
        ensure_review_not_cancelled()
        if rebound is published and legacy_fact is None:
            return
        recovery = str(output_path) + '.review_reuse_recovery'
        staged = {}
        if legacy_fact is not None:
            os.makedirs(recovery, exist_ok=True)
            for name, payload in (('output.json', output_bytes),
                                  ('receipt.json', current_receipt)):
                if payload is not None:
                    staged[os.path.join(recovery, name)] = (payload, output_path if name.startswith('output') else receipt_path)
            for target, (payload, _) in staged.items():
                _atomic_write_bytes(target, payload)
        try:
            if rebound is not published:
                atomic_json_write(rebound, output_path, allow_nonatomic_fallback=False,
                                  before_replace=ensure_review_not_cancelled)
            if legacy_fact is not None:
                ensure_review_not_cancelled()
                save_durable_review_fact(output_path, direction, legacy_fact,
                                         top_level=load_review_receipt_document(output_path))
        except BaseException:
            for target, (payload, path) in staged.items():
                try:
                    _atomic_write_bytes(path, payload)
                except OSError:
                    record_failure('review_reuse_rollback_incomplete', None,
                                   task='review', resource=path,
                                   operation='ensure_reused_review_output_key_order')
            raise
        finally:
            for target in staged:
                try:
                    os.remove(target)
                except OSError:
                    pass
            try:
                os.rmdir(recovery)
            except OSError:
                pass


def get_review_source_narration(entry):
    """Return the quote-derived role hint for lossless metadata boundary checks."""
    from dialogue_spans import get_source_narration
    return get_source_narration(entry)


def get_review_label_binding(batch_entries, entries):
    """Validate complete indexes and label fields, without trusting model text."""
    from pass_quality import index_head_check
    ok, reason, ordered = index_head_check(batch_entries, entries)
    findings = []
    if not ok:
        findings.append({"code": "review_label_alignment", "message": reason})
    else:
        for i, row in enumerate(ordered):
            findings.extend(get_review_annotation_findings(row, i + 1))
            if not {"n", "speaker", "instruct"} <= set(row) or set(row) - {"n", "speaker", "instruct"} - set(REVIEW_ANNOTATION_SCHEMA):
                findings.append({"code": "review_label_fields", "entry_number": i + 1,
                                 "message": "Return n, speaker, instruct and only the documented editable annotations."})
            for key in ("speaker", "instruct"):
                if (not isinstance(row.get(key), str)
                        or (key == "speaker" and not get_normalized_speaker_label(row[key]))):
                    findings.append({"code": "review_label_value", "entry_number": i + 1,
                                     "message": "Labels must be strings; speaker must be nonempty."})
    return ordered, {"passed": not findings, "findings": findings}


def get_review_field_report(entries, *, validate_annotations=True):
    """Validate the common classic-review fields before source binding."""
    findings = []
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            findings.append({"code": "invalid_entry", "entry_number": number,
                             "message": "Review entries must be JSON objects."})
            continue
        if validate_annotations:
            findings.extend(get_review_annotation_findings(entry, number))
        missing = [key for key in ("speaker", "text", "instruct") if key not in entry]
        if missing:
            findings.append({"code": "missing_fields", "entry_number": number,
                             "fields": missing,
                             "message": "Review entry is missing required fields."})
        for key in ('speaker', 'text', 'instruct'):
            if key in entry and (
                    not isinstance(entry[key], str)
                    or (key == 'speaker' and not get_normalized_speaker_label(entry[key]))
                    or (key == 'text' and not entry[key].strip())):
                findings.append({'code': 'invalid_field', 'entry_number': number,
                                 'field': key, 'message': 'Review labels and text must be strings; speaker and text must be nonempty.'})
    return {"passed": not findings, "findings": findings}


def get_review_text_identity(text):
    """Keep word case/contractions and NFC nonpunctuation symbols."""
    symbols = ''.join(char for char in unicodedata.normalize('NFC', text)
                      if not char.isspace() and not unicodedata.category(char).startswith('P'))
    return get_word_identity([text])['sha256'], symbols


REVIEW_SPEAKER_FIELDS = ('speaker_gender', 'speaker_age_group', 'speaker_ageless', 'spoken')


def get_review_explicit_speaker_annotations(annotations):
    """Return only the speaker annotations a reviewer explicitly supplied."""
    # An explicit null is a request to clear, not evidence about the speaker.
    return {key: value for key, value in (annotations or {}).items()
            if key in REVIEW_SPEAKER_FIELDS and value is not None}


def get_review_speaker_bound_entry(entry, original_entries, reference_entries, batch_entries,
                                   explicit_annotations=None):
    """Rebind changed speaker annotations without moving source provenance.

    A corrected speaker with a known source row follows that row. A corrected
    speaker with no known row keeps the annotations the reviewer supplied for it
    (#2036): they are the model's evidence, so the unresolved warning is only
    for a changed speaker that carries stale attributes and no explicit ones.
    """
    if is_bracket_system_row(entry):
        result = {key: value for key, value in entry.items()
                  if key not in _BRACKET_SYSTEM_DISALLOWED_FIELDS
                  and not (key == 'spoken' and value is True)}
        return result, None
    target = get_case_folded(entry['speaker'].strip())
    if all(get_case_folded(str(original.get('speaker', '')).strip()) == target
           for original in original_entries):
        return entry, None
    def matching(rows):
        return [row for row in rows
                if not is_bracket_system_row(row)
                and get_case_folded(str(row.get('speaker', '')).strip()) == target]
    donors = matching(reference_entries) or matching(batch_entries)
    states = [{key: copy.deepcopy(row[key]) for key in REVIEW_SPEAKER_FIELDS if key in row}
              for row in donors]
    identities = {get_typed_metadata(state) for state in states}
    explicit = get_review_explicit_speaker_annotations(explicit_annotations)
    # A nearby overlapping target entry is stronger evidence than a whole-batch
    # roster. Never choose between conflicting temporal states or invent traits.
    result = {key: value for key, value in entry.items() if key not in REVIEW_SPEAKER_FIELDS}
    if len(identities) == 1 and states[0]:
        result.update(states[0])
        return result, None
    if explicit:
        result.update(copy.deepcopy(explicit))
        return result, None
    if not any(key in entry for key in REVIEW_SPEAKER_FIELDS):
        return result, None
    return result, {'code': 'review_speaker_metadata_unresolved', 'message': (
        'Corrected speaker attributes are unknown or conflicting; stale speaker '
        'attributes were cleared. Source text, provenance and pauses were retained.')}


_BRACKET_NARRATION_LABELS = frozenset({'narrator', 'narration', 'narrative'})
_BRACKET_SYSTEM_DISALLOWED_FIELDS = ('speaker_gender', 'speaker_age_group', 'speaker_ageless')


def _get_filtered_bracket_role_annotations(annotations, role, *, rejected):
    """Return the annotation subset a bracket_role row may receive (#2989)."""
    if rejected:
        return {}
    filtered = dict(annotations)
    if role == 'system':
        if filtered.get('type') == 'SPOKEN':
            filtered.pop('type', None)
        if filtered.get('spoken') is True:
            filtered.pop('spoken', None)
        for field in _BRACKET_SYSTEM_DISALLOWED_FIELDS:
            filtered.pop(field, None)
        return filtered
    if filtered.get('type') == 'NARRATOR':
        filtered.pop('type', None)
    if filtered.get('spoken') is False:
        filtered.pop('spoken', None)
    return filtered


def get_review_bracket_role_bound_entry(entry, original_entries, explicit_annotations=None):
    """Keep a book's bracket_role contract intact during review (#2989).

    System bracket rows (`bracket_role == 'system'`) keep speaker SYSTEM.
    Speech bracket rows (`bracket_role == 'speech'`) may change from one
    character to another, but must not be relabeled NARRATOR. Ordinary
    characters (including a character named SYSTEM without `bracket_role`)
    are unaffected. Returns `(bound_entry, filtered_annotations, warning)`
    without mutating `entry` or `explicit_annotations` (Rule 17).
    """
    annotations = copy.deepcopy(explicit_annotations) if isinstance(explicit_annotations, dict) else {}
    if not original_entries:
        return entry, annotations, None
    roles = {original.get(BRACKET_ROLE_FIELD) for original in original_entries if isinstance(original, dict)}
    if len(roles) != 1:
        return entry, annotations, None
    role = next(iter(roles))
    if role not in ('system', 'speech'):
        return entry, annotations, None

    proposed = str(entry.get('speaker', '')).strip()
    result = dict(entry)
    result[BRACKET_ROLE_FIELD] = role

    rejected = False
    warning = None
    if role == 'system':
        result['speaker'] = SYSTEM_SPEAKER
        if get_case_folded(proposed) != get_case_folded(SYSTEM_SPEAKER):
            rejected = True
            warning = {
                'code': 'review_bracket_role_preserved',
                'message': (f"Bracket system row kept speaker {SYSTEM_SPEAKER} "
                            f"(ignored proposed speaker '{proposed}')."),
            }
    elif get_case_folded(proposed) in _BRACKET_NARRATION_LABELS:
        original_speaker = next(
            (str(original.get('speaker', '')).strip() for original in original_entries
             if isinstance(original, dict)
             and get_case_folded(str(original.get('speaker', '')).strip()) not in _BRACKET_NARRATION_LABELS
             and str(original.get('speaker', '')).strip()),
            None,
        )
        if original_speaker:
            result['speaker'] = original_speaker
            rejected = True
            warning = {
                'code': 'review_bracket_role_preserved',
                'message': (f"Bracket speech row kept speaker {original_speaker} "
                            f"(ignored proposed speaker '{proposed}')."),
            }
    annotations = _get_filtered_bracket_role_annotations(annotations, role, rejected=rejected)
    return result, annotations, warning


def get_review_labelled_entries(batch_entries, ordered):
    """Apply index labels and the same speaker-annotation policy as full review."""
    bound, warnings = [], []
    for number, (original, labels) in enumerate(zip(batch_entries, ordered, strict=True), 1):
        entry = {**copy.deepcopy(original), 'speaker': labels['speaker'],
                 'instruct': labels['instruct']}
        raw_annotations = get_review_annotations(labels)
        entry, annotations, bracket_warning = get_review_bracket_role_bound_entry(
            entry, [original], raw_annotations)
        entry, warning = get_review_speaker_bound_entry(entry, [original], [], batch_entries,
                                                       annotations)
        bound.append(get_review_row_in_source_key_order(
            original, apply_review_annotations(entry, annotations)))
        if bracket_warning:
            warnings.append({**bracket_warning, 'entry_number': number})
        if warning:
            warnings.append({**warning, 'entry_number': number})
    return bound, warnings


def get_review_raw_text_slice(text, start, end):
    """Map a normalized token interval back to the reviewer's exact whitespace."""
    position, left = 0, None
    for match in re.finditer(r'\S+', text):
        stop = position + len(match.group())
        if left is None and position <= start < stop:
            left = match.start() + start - position
        if position < end <= stop:
            if left is None:
                break
            return text[left:match.start() + end - position]
        position = stop + 1
    raise ValueError('Review fragment has no matching raw text interval')


def verify_review_source_spans(entries, source_text):
    """Require exact normalized slices and ordered, non-overlapping intervals."""
    previous_end = 0
    for number, entry in enumerate(entries, 1):
        if 'source_span' not in entry:
            continue
        try:
            get_source_span_fragments(source_text, entry['text'], entry['source_span'], [entry['text']])
        except SourceSpanError as error:
            raise SourceSpanError(error.reason_code, entry_number=number,
                                  fragment_number=error.fragment_number) from error
        start, end = entry['source_span']
        if start < previous_end:
            raise SourceSpanError('source_span_order', entry_number=number)
        previous_end = end


def get_review_source_entries(entries, source_text):
    """Resolve inherited parent intervals only through a complete exact partition."""
    resolved = []
    position = 0
    while position < len(entries):
        entry = entries[position]
        stop = position + 1
        if 'source_span' in entry:
            while stop < len(entries) and entries[stop].get('source_span') == entry['source_span']:
                stop += 1
        group = entries[position:stop]
        if len(group) > 1:
            texts = [row['text'] for row in group]
            try:
                spans = get_source_span_fragments(source_text, ' '.join(texts), entry['source_span'], texts)
            except SourceSpanError as error:
                raise SourceSpanError(error.reason_code, entry_number=position + 1,
                                      fragment_number=error.fragment_number) from error
            resolved.extend({**row, 'source_span': span} for row, span in zip(group, spans))
        else:
            resolved.append(entry)
        position = stop
    verify_review_source_spans(resolved, source_text)
    return resolved


def get_review_source_span_finding(error, *, entry_number=None):
    return {'code': 'review_source_span_unverified',
            'entry_number': error.entry_number or entry_number,
            'fragment_number': error.fragment_number,
            'reason_code': error.reason_code,
            'message': ('Review fragments require verified, ordered source spans; retain original entries. '
                        f'entry={error.entry_number or entry_number}; fragment={error.fragment_number}; '
                        f'reason={error.reason_code}.')}


def get_review_literal_source_digest(policy):
    """Full prepared-source digest bound by a script's literal policy."""
    if policy is None:
        return None
    if policy['boundary'] == 'selected_source_words_v1':
        return policy['scope_source']['prepared_source_sha256']
    return policy['source_sha256']


def is_review_literal_source(text, policy):
    """Verify a prepared source against a script's literal policy and scope."""
    import hashlib
    from literal_fidelity import _words
    if policy is None:
        return True
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != get_review_literal_source_digest(policy):
        return False
    if policy['boundary'] != 'selected_source_words_v1':
        return True
    scope = policy['scope_source']
    words = list(_words(text))
    if len(words) != scope['total_words']:
        return False
    selected = ' '.join(words[scope['start_word']:])
    return (hashlib.sha256(selected.encode('utf-8')).hexdigest() == policy['source_sha256']
            and get_word_identity([selected]) == policy['source_words'])


def get_review_scope_coverage(text, entries):
    """Ordered raw-interval coverage of scoped rows, invariant under splits."""
    spans = []
    position = 0
    while position < len(entries):
        entry = entries[position]
        span = _get_scoped_row_span(entry, len(text))
        stop = position + 1
        while stop < len(entries) and entries[stop].get('source_span') == entry['source_span']:
            stop += 1
        group = entries[position:stop]
        if len(group) > 1:
            texts = [row['text'] for row in group]
            try:
                spans.extend(get_source_span_fragments(text, ' '.join(texts), list(span), texts))
            except SourceSpanError as error:
                raise ValueError('Scoped row intervals do not partition') from error
        else:
            spans.append(list(span))
        position = stop
    return get_scope_coverage_intervals(text, spans)


def _retained_parent_rows(text, scope, entries, parent_entries, parent_policy, active_policy):
    """Select the unique native parent suffix, then bind exact raw coverage.

    The legacy cut is inferred solely from the parent's own word partition;
    the child's ``script_start_entry`` and its local proof never select it.
    Verification compares merged raw intervals, so a genuine split or merge
    is accepted but an inserted excluded row cannot borrow retained authority.
    """
    if active_policy == parent_policy:
        retained = parent_entries
    else:
        cuts = []
        cursor = (parent_policy['scope_source']['start_word']
                  if parent_policy and parent_policy['boundary'] == 'selected_source_words_v1' else 0)
        for index, row in enumerate(parent_entries):
            count = sum(1 for _ in iter_literal_words(row['text']))
            if cursor == scope['start_word']:
                cuts.append(index)
            cursor += count
        cuts = [cut for cut in dict.fromkeys(cuts) if type(cut) is int
                and 0 <= cut < len(parent_entries)]
        if len(cuts) != 1:
            raise ValueError('Retained parent cut is not uniquely evidenced')
        retained = parent_entries[cuts[0]:]
    expected = get_review_scope_coverage(text, get_review_source_entries(retained, text))
    if get_review_scope_coverage(text, entries) != expected:
        raise ValueError('Scoped rows do not match the verified parent partition')
    return retained


def _get_scoped_row_span(entry, source_length):
    span = entry.get('source_span')
    if (not isinstance(span, (list, tuple)) or len(span) != 2
            or any(type(value) is not int for value in span)
            or not 0 <= span[0] < span[1] <= source_length):
        raise ValueError('Scoped row has no verified source span')
    return span


def verify_review_scoped_source_rows(text, entries, policy, *, parent_entries=None, scope_cut=None):
    """Bind inherited row spans to ordered words and an independently verified cut.

    Binding-level ``scope_cut`` evidence (produced by the scope-apply transaction
    over the parent rows) is the authority. A child-local ``cut_proof`` is only a
    hint and never grants authority. Legacy books without binding evidence fall
    back to parent-partition inference that never trusts child coordinates.
    """
    import hashlib
    from script_selection_binding import is_scope_cut_evidence
    scope = policy['scope_source']
    words = list(iter_literal_words(text))
    if scope['total_words'] != len(words) or scope['end_word'] != len(words):
        raise ValueError('Scoped source word count differs')
    expected = words[scope['start_word']:]
    spans = [_get_scoped_row_span(entry, len(text)) for entry in entries]
    for entry, span in zip(entries, spans):
        exact = get_source_span_fragments(text, entry['text'], list(span), [entry['text']])[0]
        if list(exact) != list(span):
            raise ValueError('Scoped row span overruns its exact raw text')
    coverage = get_review_scope_coverage(text, entries)
    if scope_cut is not None and not is_scope_cut_evidence(scope_cut):
        raise ValueError('Scope cut evidence is malformed')
    independent = scope_cut is not None
    if independent:
        if (scope_cut['source_sha256'] != hashlib.sha256(text.encode('utf-8')).hexdigest()
                or scope_cut['scope_policy_sha256'] != get_scope_identity(policy)
                or scope_cut['start_word'] != scope['start_word']):
            raise ValueError('Scope evidence does not match the child policy or prepared source')
    leading_intervals = None
    if independent and parent_entries is not None:
        parent_policy = get_literal_policy(parent_entries)
        if parent_policy is None:
            raise ValueError('Scope evidence parent identity differs from the saved source')
        if scope_cut['parent_policy_sha256'] not in (
                get_literal_policy_identity(parent_policy), scope['parent_policy_sha256']):
            raise ValueError('Scope evidence parent identity differs from the saved source')
    if independent:
        if (get_scope_coverage_digest(coverage) != scope_cut['coverage_sha256']
                or coverage[0][0] != scope_cut['outer_start']
                or coverage[-1][1] != scope_cut['outer_end']):
            raise ValueError('Scoped rows exceed the independently verified retained coverage')
        retained = None
        leading_intervals = [tuple(interval) for interval in coverage]
    else:
        proof = scope.get('cut_proof')
        if proof is not None and not is_scope_cut_proof(proof):
            raise ValueError('Scope cut proof is malformed')
        if parent_entries is not None:
            retained = _retained_parent_rows(text, scope, entries, parent_entries,
                                             get_literal_policy(parent_entries), policy)
            expected_coverage = get_review_scope_coverage(
                text, get_review_source_entries(retained, text))
            leading_intervals = [tuple(interval) for interval in expected_coverage]
        else:
            first_leading = next((position for position, item in enumerate(entries)
                                  if any(True for _ in iter_literal_words(item['text']))), len(entries))
            if first_leading or not spans or not expected or spans[0][0] < expected[0][1]:
                raise ValueError('Ambiguous leading punctuation requires frozen or saved-parent scope evidence')
            retained = None
    first_word = next((position for position, item in enumerate(entries)
                       if any(True for _ in iter_literal_words(item['text']))), len(entries))
    cursor = 0
    leading_end = None
    for index, (entry, span) in enumerate(zip(entries, spans)):
        if leading_intervals is not None and index < first_word:
            if not any(start <= span[0] and span[1] <= end
                       for start, end in leading_intervals):
                raise ValueError('Leading row span is outside the verified retained coverage')
            if leading_end is not None and span[0] < leading_end:
                raise ValueError('Leading rows are out of order')
            leading_end = span[1]
        for word, _, _ in iter_literal_words(entry['text']):
            if cursor >= len(expected) or expected[cursor][0] != word:
                raise ValueError('Scoped rows do not match the selected source words')
            word_start, word_end = expected[cursor][1], expected[cursor][2]
            if not span[0] <= word_start < word_end <= span[1]:
                raise ValueError('Scoped row span leaves its selected words')
            cursor += 1
    if cursor != len(expected):
        raise ValueError('Scoped rows do not cover the selected source words')


def is_review_inherited_literal_policy(active, original):
    """A saved-source hop inherits a policy or a strictly scoped child of it."""
    if original is None:
        return active is None
    if active is None:
        return False
    if active == original:
        return True
    if active['boundary'] != 'selected_source_words_v1':
        return False
    scope = active['scope_source']
    if original['boundary'] == 'selected_source_words_v1':
        parent = original['scope_source']
        parent_start, parent_total = parent['start_word'], parent['total_words']
        parent_prepared = parent['prepared_source_sha256']
    else:
        parent_start, parent_total = 0, original['source_words']['words']
        parent_prepared = original['source_sha256']
    if (scope['total_words'] != parent_total
            or scope['prepared_source_sha256'] != parent_prepared
            or not parent_start <= scope['start_word'] < scope['end_word'] <= parent_total):
        return False
    identity = get_literal_policy_identity(original)
    if scope['parent_policy_sha256'] != identity:
        return False
    return all(is_literal_marker_lineage(marker, original, uid, identity)
               for uid, marker in active['scope_chunks'].items())


def get_review_source_text(data_dir, script_path, script_bytes, entries):
    """Legacy text-only view of capture.

    A proven contradiction is reported distinctly by ``get_review_source_snapshot``
    and refused by the CLI. This read-only helper keeps its historical "no usable
    text" answer so callers that only need coordinates cannot mistake it for a
    usable source.
    """
    try:
        snapshot = get_review_source_snapshot(data_dir, script_path, script_bytes, entries)
    except ReviewSourceContradiction:
        return None
    return snapshot['text'] if snapshot is not None else None


def is_review_source_span_script(entries):
    """True when any entry carries a source_span. The one test for both the
    receipt contract and source capture, so the two cannot disagree."""
    return any('source_span' in entry for entry in entries)


class ReviewSourceContradiction(ValueError):
    """A verified saved parent cannot prove the child's claimed intervals.

    Distinct from a missing, changed or unbound source: the evidence exists and
    disagrees, so an annotation-only or boundary-preserving reply must not be
    allowed to publish, mint a receipt, or reuse an older one.
    """


def _resolve_source_ambiguity(candidates, entries, policy):
    """Choose the one candidate whose covered coordinates are provable.

    Repair/cleanup can differ outside the ranges a script actually covers, so
    several prepared variants can verify at the same saved coordinates. Collapse
    that ambiguity only when every saved interval is byte-identical at those
    coordinates in every candidate. A child that adds coverage over a saved
    parent must pass this test against the parent's *full* candidate set, or it
    inherits coordinates the parent never proved (Rule 21).
    """
    if len(candidates) == 1:
        return next(iter(candidates))
    if policy is None:
        intervals = {tuple(row['source_span']) for row in entries if 'source_span' in row}
        if intervals and all(len({text[start:end] for text in candidates}) == 1
                             for start, end in intervals):
            return min(candidates)
    raise ValueError('Prepared review source coordinates are unavailable or ambiguous')


# Loading a saved script adds one link to the same budget as saved copies.
MAX_REVIEW_SAVED_SOURCE_HOPS = MAX_SOURCE_BINDING_HOPS


def get_review_source_snapshot(data_dir, script_path, script_bytes, entries, *, _saved_ancestors=()):
    """Capture only a bound book source whose prepared coordinates verify."""
    if not is_review_source_span_script(entries):
        return None
    import hashlib
    from pathlib import Path
    from book_state_transaction import reuse_book_state, get_book_operation_token
    from project_scope_files import capture_scope_file
    from script_selection_binding import (_read_selection_state, _read_source_snapshot,
        _validated_script_entries, parse_script_binding, saved_binding_matches,
        check_binding_source, is_script_selection_pending, BINDING_NAME, MAX_BINDING_BYTES,
        get_scope_cut_from_binding)
    from source_encoding import get_decoded_source_text, get_normalized_source_newlines
    from generate_script import get_preprocessed_source
    from three_pass_generate import prepare_source_text
    try:
        active = os.path.abspath(script_path) == os.path.abspath(os.path.join(data_dir, 'annotated_script.json'))
        directory = data_dir if active else os.path.dirname(os.path.abspath(script_path))
        name = BINDING_NAME if active else Path(script_path).stem + '.selection_binding.json'
        with reuse_book_state(data_dir), file_lock(os.path.join(data_dir, 'state.json')):
            state = _read_selection_state(data_dir, required=active)
            _, raw_binding = capture_scope_file(directory, name, limit=MAX_BINDING_BYTES, include_bytes=True)
            binding = parse_script_binding(raw_binding)
            scope_cut = get_scope_cut_from_binding(binding)
            if not saved_binding_matches(binding, script_sha256=hashlib.sha256(script_bytes).hexdigest(),
                                         entries=entries):
                raise ValueError('Review script has no matching source binding')
            selected = state.get('input_file_path')
            if active and (is_script_selection_pending(state) or not isinstance(selected, str)):
                raise ValueError('Review source selection is unavailable')
            source_path = get_bound_source_path(data_dir, binding, active=active, selected=selected)
            saved_source = Path(source_path).suffix.lower() == '.json'
            if saved_source:
                ancestors = (*_saved_ancestors, os.path.normcase(os.path.abspath(script_path)))
                if os.path.normcase(os.path.abspath(source_path)) in ancestors:
                    raise ValueError('Review saved-source binding cycle')
                if len(ancestors) > MAX_REVIEW_SAVED_SOURCE_HOPS:
                    raise ValueError('Review saved-source binding hop limit exceeded')
            digest, raw = _read_source_snapshot(source_path, include_bytes=True, owning_root=data_dir)
            if digest != binding['source_sha256']:
                raise ValueError('Review source bytes changed')
            if active:
                check_binding_source(raw_binding, get_book_operation_token(data_dir, state=state),
                                     digest, source_path=source_path)
            identity = {'book_token': get_book_operation_token(data_dir, state=state) if active else None,
                        'source_path': source_path if active else None,
                        'sources': [{'source_path': source_path, 'source_sha256': digest,
                                     'binding_path': os.path.join(directory, name),
                                     'binding_sha256': hashlib.sha256(raw_binding).hexdigest()}]}
        policy = get_literal_policy(entries)
        scope_policy_mismatch = scope_cut is not None and (policy is None
            or policy['boundary'] != 'selected_source_words_v1'
            or get_scope_identity(policy) != scope_cut['scope_policy_sha256'])
        if saved_source:
            source_entries = _validated_script_entries(raw)
            original = get_review_source_snapshot(data_dir, source_path, raw, source_entries,
                                                  _saved_ancestors=ancestors)
            if original is None:
                raise ValueError('Selected saved source has no verified original coordinates')
            if scope_policy_mismatch:
                raise ReviewSourceContradiction(
                    'Scope evidence requires its established scoped child policy')
            # The parent may be provable only at its own intervals. Keep every
            # candidate it admitted: a child adding coverage has to verify at
            # all of them, or it borrows authority the parent never established.
            parent_candidates = original['candidates']
            child_candidates = set()
            for candidate in parent_candidates:
                if not is_review_literal_source(candidate, policy):
                    continue
                try:
                    resolved = get_review_source_entries(entries, candidate)
                    if policy and policy['boundary'] == 'selected_source_words_v1':
                        verify_review_scoped_source_rows(
                            candidate, resolved, policy, parent_entries=source_entries,
                            scope_cut=scope_cut)
                except ValueError as error:
                    # A child must be proved at every alternative the parent
                    # verified, in every authority mode. Dropping a disagreeing
                    # one lets the child's own claimed offsets pick the witness,
                    # publishing spans into the wrong variant and laundering old
                    # receipts. This strengthens, never replaces, the literal
                    # digest and independent scope-cut checks above.
                    raise ReviewSourceContradiction(
                        'Child source intervals are not proved by every parent candidate'
                    ) from error
                child_candidates.add(candidate)
            if not child_candidates:
                raise ReviewSourceContradiction(
                    'No parent-verified source proves the child literal or scoped policy')
            text = _resolve_source_ambiguity(child_candidates, entries, policy)
            source_policy = get_literal_policy(source_entries)
            if not is_review_inherited_literal_policy(policy, source_policy):
                raise ReviewSourceContradiction(
                    'Review inherited literal policy differs from the saved source policy')
            terminal = original['identity']['sources'][-1]['source_sha256']
            for inherited in (policy, source_policy):
                if (inherited is not None and 'input_sha256' in inherited
                        and inherited['input_sha256'] != terminal):
                    raise ReviewSourceContradiction(
                        'Inherited literal source identity differs from the original source')
            choices = set(original.get('strip_choices', (False, True)))
            if source_policy is not None and 'strip_front_matter' in source_policy:
                parent_choice = source_policy['strip_front_matter']
                if parent_choice not in choices:
                    raise ValueError('Parent literal preprocessing choice is not verified')
                choices = {parent_choice}
            child_choice = policy.get('strip_front_matter') if policy else None
            if child_choice is not None:
                if child_choice not in choices:
                    raise ReviewSourceContradiction(
                        'Child literal preprocessing choice differs from the captured source')
                choices = {child_choice}
            identity['sources'].extend(original['identity']['sources'])
            return {'text': text, 'identity': identity, 'strip_choices': choices,
                    'candidates': frozenset(child_candidates)}
        if scope_policy_mismatch:
            raise ValueError('Scope evidence requires its established scoped child policy')
        if policy and policy.get('input_sha256', digest) != digest:
            raise ValueError('Literal source identity differs from the captured source')
        decoded, _encoding = get_decoded_source_text(raw)
        decoded = get_normalized_source_newlines(decoded)
        strip_choices = get_strip_front_matter_choices(
            policy['strip_front_matter'] if policy
            and 'strip_front_matter' in policy else None)
        sources, valid_choices = set(), set()
        for strip_front_matter in strip_choices:
            try:
                prepared, _report = get_preprocessed_source(decoded, strip_front_matter=strip_front_matter)
                repaired, _report = prepare_source_text(prepared)
            except (ValueError, TypeError, UnicodeError, OSError):
                continue
            for text in (prepared, repaired):
                if not is_review_literal_source(text, policy):
                    continue
                try:
                    resolved = get_review_source_entries(entries, text)
                    if policy and policy['boundary'] == 'selected_source_words_v1':
                        verify_review_scoped_source_rows(text, resolved, policy, scope_cut=scope_cut)
                except ValueError:
                    continue
                sources.add(text)
                valid_choices.add(strip_front_matter)
        text = _resolve_source_ambiguity(sources, entries, policy)
        return {'text': text, 'identity': identity, 'strip_choices': valid_choices,
                'candidates': frozenset(sources)}
    except ReviewSourceContradiction as error:
        # Never collapse a proven contradiction into the legacy "no source"
        # path: that path deliberately tolerates annotation-only reviews, which
        # would otherwise publish over coordinates the parent disproved.
        record_failure('review_source_contradiction', error, task='review')
        raise
    except (OSError, ValueError, TypeError, UnicodeError) as error:
        record_failure('review_source_unavailable', error, task='review')
        return None


def get_review_source_binding(batch_entries, entries, literal_source_preserving=False, source_text=None):
    """Bind classic labels and immutable metadata to ordered source spans.

    Lossless boundary changes inherit only compatible source metadata. A model
    entry crossing conflicting metadata or a pause is partitioned at the source
    boundaries, retaining its labels without moving or discarding source facts.
    Punctuation drift can recover labels only for unique, unchanged per-entry
    word sequences, using the same label contract as index-only review.
    """
    report = get_review_field_report(entries)
    if not report['passed']:
        return None, report
    findings = []

    if source_text is not None:
        try:
            batch_entries = get_review_source_entries(batch_entries, source_text)
        except SourceSpanError as error:
            return None, {'passed': False, 'findings': [get_review_source_span_finding(error)]}

    original_texts = [" ".join(entry.get("text", "").split()) for entry in batch_entries]
    reviewed_texts = [" ".join(entry["text"].split()) for entry in entries]
    original_text = " ".join(original_texts)
    reviewed_text = " ".join(reviewed_texts)
    if literal_source_preserving and reviewed_text == original_text:
        audit = audit_literal_words(original_text, entries)
        if not audit['passed']:
            return None, {"passed": False, "findings": [{
                "code": "literal_source_word_mismatch",
                "message": "Review narration words could not be verified.", "details": audit}]}
    if reviewed_text != original_text:
        try:
            source_ids = [get_review_text_identity(entry['text']) for entry in batch_entries]
            reply_ids = [get_review_text_identity(entry['text']) for entry in entries]
        except ValueError:
            source_ids, reply_ids = None, None
        if (source_ids is not None and source_ids == reply_ids
                and len(set(source_ids)) == len(source_ids)):
            labels = [{"n": i, "speaker": entry["speaker"], "instruct": entry["instruct"],
                       **get_review_annotations(entry)} for i, entry in enumerate(entries)]
            ordered, quality = get_review_label_binding(batch_entries, labels)
            if quality['passed']:
                bound, warnings = get_review_labelled_entries(batch_entries, ordered)
                return bound, {**quality, "source_bound_label_recovery": True, 'warnings': warnings}
            return None, quality
        if literal_source_preserving:
            audit = audit_literal_words(original_text, entries)
            if not audit["passed"]:
                findings.append({"code": "literal_source_word_mismatch",
                                 "message": "Review changed ordered narration words.",
                                 "details": audit})
        if not findings:
            findings.append({"code": "review_text_mismatch", "message": (
                "Reviewed entries must preserve the complete text in its original order; "
                "punctuation-only label recovery requires unique, unchanged entry correspondence.")})
        return None, {"passed": False, "findings": findings}

    source_spans = []
    position = 0
    for original, text in zip(batch_entries, original_texts):
        source_spans.append((position, position + len(text), original))
        position += len(text) + 1
    source_numbers = {start: number for number, (start, _, _) in enumerate(source_spans, 1)}
    bound, warnings, span_fragments = [], [], {}
    position = 0
    for number, (entry, text) in enumerate(zip(entries, reviewed_texts), 1):
        end = position + len(text)
        sources = [(start, stop, original) for start, stop, original in source_spans
                   if start < end and stop > position]
        metadata = [{key: value for key, value in original.items()
                     if key not in ('speaker', 'text', 'instruct', 'pause_after')}
                    for _, _, original in sources]
        source_roles = [get_review_source_narration(original) for _, _, original in sources]
        if not sources:
            findings.append({"code": "review_metadata_conflict", "entry_number": number,
                             "message": "A reviewed entry has no matching source span."})
        else:
            # JSON identity also distinguishes nested bool/int values which
            # compare equal in Python. Never collapse distinct source facts.
            identities = [get_typed_metadata(value) for value in metadata]
            groups = []
            for i, source in enumerate(sources):
                if (i == 0 or identities[i] != identities[i - 1]
                        or source_roles[i] is not source_roles[i - 1]
                        or 'pause_after' in sources[i - 1][2]):
                    groups.append(([source], metadata[i]))
                else:
                    groups[-1][0].append(source)
            for group, facts in groups:
                start, stop, original = group[-1]
                left, right = max(position, group[0][0]), min(end, stop)
                row = {**copy.deepcopy(facts), "speaker": entry["speaker"],
                       "text": (entry["text"] if len(groups) == 1
                                else get_review_raw_text_slice(entry["text"], left - position, right - position)),
                       "instruct": entry["instruct"]}
                if right == stop and 'pause_after' in original:
                    row['pause_after'] = copy.deepcopy(original['pause_after'])
                if len(group) == 1 and start == left and stop == right:
                    row['text'] = original['text']
                if 'source_span' in facts:
                    if len(group) != 1:
                        findings.append(get_review_source_span_finding(
                            SourceSpanError('incompatible_source_intervals', fragment_number=1),
                            entry_number=source_numbers[start]))
                    else:
                        fragment = span_fragments.setdefault(start, {'original': original, 'rows': [],
                            'entry_number': source_numbers[start], 'changed': False})
                        fragment['rows'].append(row)
                        fragment['changed'] |= left != start or right != stop
                group_originals = [original for _, _, original in group]
                row, annotations, bracket_warning = get_review_bracket_role_bound_entry(
                    row, group_originals, get_review_annotations(entry))
                row, warning = get_review_speaker_bound_entry(row,
                    group_originals,
                    [original for _, _, original in sources], batch_entries,
                    annotations)
                row = apply_review_annotations(row, annotations)
                row = get_review_row_in_source_key_order(original, row)
                bound.append(row)
                if 'source_span' in facts and len(group) == 1:
                    span_fragments[start]['rows'][-1] = row
                if bracket_warning:
                    warnings.append({**bracket_warning, 'entry_number': number})
                if warning:
                    warnings.append({**warning, 'entry_number': number})
        position = end + 1
    if any(fragment['changed'] for fragment in span_fragments.values()):
        fragment_errors = []
        for fragment in span_fragments.values():
            if not fragment['changed']:
                continue
            original, rows = fragment['original'], fragment['rows']
            try:
                spans = get_source_span_fragments(source_text, original['text'], original['source_span'],
                                                  [row['text'] for row in rows])
            except SourceSpanError as error:
                fragment_errors.append(get_review_source_span_finding(
                    error, entry_number=fragment['entry_number']))
                continue
            for row, span in zip(rows, spans):
                row['source_span'] = span
        findings.extend(fragment_errors)
        if not fragment_errors:
            try:
                verify_review_source_spans(bound, source_text)
            except SourceSpanError as error:
                findings.append(get_review_source_span_finding(error))
    # Inline findings (conflicting intervals, no source) and deferred fragment
    # errors are produced in different passes. Sort by source entry, stably, so
    # the one-attempt warning is in entry order with no failure moved, lost or
    # duplicated; entries without a number sort last rather than first.
    findings.sort(key=lambda finding: (
        finding['entry_number'] if isinstance(finding.get('entry_number'), int) else 1 << 30,
        finding.get('fragment_number') if isinstance(finding.get('fragment_number'), int) else 0))
    return (None if findings else bound), {"passed": not findings, "findings": findings,
                                         'warnings': warnings}


REVIEW_PARTIAL_EVENT = 'review_partial_label_retention'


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
        changed = exact and (any(original[key] != reply[key] for key in ('speaker', 'instruct'))
                             or get_typed_metadata(apply_review_annotations(copy.deepcopy(original), reply))
                             != get_typed_metadata(original))
        chosen = reply if exact else original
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
                 attempt_observer=None, retain_partial_labels=False, source_text=None):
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
    if not params.review_labels_only:
        sys_prompt += '\n\n' + get_review_response_contract(params)

    # Build context
    context_parts = []
    context_parts.append(f"Batch {batch_num} of {total_batches}.")
    if not params.review_labels_only:
        context_parts.append("\n" + REVIEW_ATTRIBUTION_RULE)

    if previous_tail:
        context_parts.append("\nPrevious batch ended with:")
        for entry in previous_tail:
            context_parts.append(json.dumps(get_review_prompt_entry(entry), ensure_ascii=False))

    # Optional extra context (e.g. source snippet or surrounding entries)
    if source_context:
        context_parts.append(f"\nADDITIONAL REVIEW CONTEXT:\n{source_context}")

    context = "\n".join(context_parts)
    batch_json = json.dumps([get_review_prompt_entry(e) for e in batch_entries], indent=2, ensure_ascii=False)
    if params.review_labels_only:
        sys_prompt = get_review_response_contract(params)
        indexed = [{**get_review_prompt_entry(entry), "n": i}
                   for i, entry in enumerate(batch_entries)]
        user_prompt = context + "\n\nENTRIES TO REVIEW:\n" + json.dumps(indexed, ensure_ascii=False)
        from three_pass_generate import get_exact_index_schema
        request_params = replace(request_params, response_schema=get_exact_index_schema(
            REVIEW_LABEL_SCHEMA, range(len(batch_entries))))
    else:
        user_prompt = usr_template.format(context=context, batch=batch_json)
    if _has_bracket_role_entries(batch_entries):
        sys_prompt += '\n\n' + REVIEW_BRACKET_ROLE_RULE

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
        texts = split_failed_chunk(batch_entries[0].get("text", ""))
        if not texts:
            return None
        parts = [[{**batch_entries[0], "text": text}] for text in texts]
    else:
        return None
    combined = []
    failed = False
    for part in parts:
        reviewed = review_batch(
            client, model_name, part, batch_num, total_batches, params,
            previous_tail=(list(previous_tail or []) + combined)[-2:],
            source_context=source_context, max_retries=max_retries,
            attempt_observer=attempt_observer, source_text=source_text)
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


def normalize_text(text):
    """Normalize text for comparison: lowercase, collapse whitespace, strip punctuation."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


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


def ensure_review_not_cancelled():
    """Stop between review transactions, retaining the last durable checkpoint."""
    path = os.environ.get('ALEXANDRIA_REVIEW_CANCEL_FILE')
    if path:
        try:
            os.stat(path)
        except FileNotFoundError:
            return
        print('Review cancelled; saved checkpoint retained.', flush=True)
        raise SystemExit(0)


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

    The marker goes to the task log, so no directory reaches it (#2869). An
    OSError gives its type, reason and file name; any other message keeps
    its first line with each path cut to its file name.
    """
    if isinstance(error, OSError):
        names = [get_safe_file_name(name) for name in (error.filename, error.filename2)
                 if name is not None]
        return get_safe_error(error) + (': ' + ' -> '.join(names) if names else '')
    return get_path_free_text((str(error).strip().splitlines() or [''])[0])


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
                i, batch = item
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
                )
                return corrected, get_review_batch_status(corrected, batch_attempts)['status']

            with ThreadPoolExecutor(max_workers=len(wave_batches)) as executor:
                wave_results = list(executor.map(bind_startup_trace(_run_one), zip(wave_indices, wave_batches)))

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
                    print(f"  No changes")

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
    voice_remapper = partial(_remapped_voice_config, keep_sources=preserved_voice_sources,
                             remaining_speakers=remaining_voice_speakers,
                             original_speakers=original_voice_speakers, is_usable=is_voice_usable,
                             reviewed_entries=all_corrected)
    if publication_withheld:
        pass
    elif active_review:
        from script_selection_binding import publish_controlled_script_edit
        ensure_review_not_cancelled()
        publication_proof = publish_controlled_script_edit(data_dir, original_script_bytes,
            output_bytes,
            voice_config_path=args.remap_voice_config, voice_mapping=dedupe_map,
            remap_voice_config=voice_remapper, registry_staging=registry_staging,
            alias_registry_path=args.alias_registry,
            expected_voice_sha256=expected_voice_sha256,
            expected_source_identity=review_source_identity)
        moved = publication_proof
        if moved:
            print(f"Remapped {moved} voice config entr(y/ies) to canonical names.")
    elif saved_review:
        from script_selection_binding import publish_saved_script_edit
        ensure_review_not_cancelled()
        publication_proof = publish_saved_script_edit(data_dir, saved_dir, output_path, original_script_bytes,
            output_bytes,
            voice_config_path=args.remap_voice_config, voice_mapping=dedupe_map,
            remap_voice_config=voice_remapper, registry_staging=registry_staging,
            alias_registry_path=args.alias_registry,
            expected_voice_sha256=expected_voice_sha256,
            expected_source_identity=review_source_identity)
        moved = publication_proof
        if moved:
            print(f"Remapped {moved} voice config entr(y/ies) to canonical names.")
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
