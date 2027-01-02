from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from script_recovery_guard import get_fenced_recovery_status
from script_recovery_facts import get_saved_script_recovery_manifest, get_saved_source_proof
from book_state_transaction import (
    apply_book_state_locked,
    ensure_book_state,
    get_book_operation_token,
)
from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from fastapi import HTTPException
from speaker_identity import get_normalized_speaker_label
from diagnostics import redact_text
from llm_provider import SERVING_EFFORT_LEVELS
if TYPE_CHECKING:
    from almanfi_error_policy import _REASONING_EFFORT_MESSAGES
else:
    from llm_provider import _REASONING_EFFORT_MESSAGES
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from generation_checkpoint_shards import get_generation_checkpoint_artifacts
from config_settings import load_app_config, get_llm_retry_delay_settings
from generate_script import get_display_finish_reason
from lmstudio_settings import (
    get_active_llm_config,
    get_failover_llm_config,
    get_planned_request_context,
)
from llm_provider import get_run_fingerprint_identity
from cast_list_settings import has_cast_build_choice
from bracket_roles import (
    BRACKET_SHAPES,
    MODEL_SYSTEM_KEY,
    get_bracket_paragraphs,
    get_bracket_role_rows,
    get_bracket_roles,
    get_html_hint_prompt,
    get_model_system_prompt,
    get_model_system_rows,
    is_model_system_allowed,
)
from three_pass_generate import (
    _load_three_pass_checkpoint,
    build_attribute_request,
    build_instruct_request,
    get_three_pass_unchecked_count,
    get_context_rescue_settings,
    get_deterministic_named_entry,
    get_initial_three_pass_artifacts,
    get_attribution_prompt_params,
    get_native_three_pass_fingerprint,
    is_speaker_traits_prompt,
    get_receipt_checkpoint_fingerprint,
    get_named_from_answer,
    get_source_cut_plan,
    get_interrupted_checkpoint_cut,
    get_layout_output_estimate,
    get_output_estimate_fields,
    get_quotation_style_fields,
    get_run_quotation_style,
    get_missing_resolutions,
    is_missing_resolutions,
    get_step1_quote_resolutions,
    is_spec_literal_source_preserving,
    iter_chunk_quote_analyses,
    get_saved_plan_fields,
    get_segment_auto_quote_policy,
    get_inert_parser_fields,
    get_segment_chunk_digests,
    get_segment_chunk_records,
    get_prepared_source,
    get_prepared_source_from_bytes,
    is_checkpoint_bound_to_spec,
    get_settled_marks_regions,
    has_voiced_label,
    is_marks_split_unvouched,
    is_speech_end_doubtful,
    is_valid_three_pass_segment_cursor,
    apply_segment_gate_controls,
    get_auto_segment_prompt,
    get_directed_entry,
    get_three_pass_run_params,
    resolve_three_pass_generation_settings,
    three_pass_checkpoint_path,
    three_pass_fingerprint,
    three_pass_manifest_path,
    validate_three_pass_checkpoint,
)
from merge_integrity import get_source_preparation
from project_scope_files import MAX_SCOPE_METADATA_BYTES, MAX_SCRIPT_BYTES, capture_scope_file
from roxy_quote_vocabulary import STEP1_READING_CURRENT, get_step1_reading_version, update_step1_reading
from script_selection_binding import _read_source_snapshot, capture_generation_selection
import run_spec_receipt
import three_pass_run_spec
from default_prompts import load_segment_prompts
from pass_quality import (
    analyze_outer_quote_regions,
    get_checkpoint_segment_cut,
    get_divider_reconciled_rows,
    get_marks_reading,
    get_preceding_entries,
    get_segment_chunk_quality,
    get_system_mask_views,
    get_system_quote_analysis,
    index_head_check,
    is_completed_prefix_matching as _completed_prefix_matches,
    is_segment_quality_accepted,
    validate_attribution,
    validate_instruct,
)
from quotation_style import QUOTATION_STYLE_KEY, respell_marks
from lilia_turn_slip import get_record_with_hand_rows
from speaker_identity import stabilize_speaker_identities
from generate_script import LLMGenParams
from json_metadata import safe_load_json
from utils import file_lock
from core import AppError, is_task_running, CONFIG_PATH, DATA_DIR, SCRIPT_PATH, process_state
from utils import atomic_json_write

from ruijerd_skip_source_check import (
    _NOT_COMPARED,
    _get_regular_file_sha256,
    _is_unmarked_skip_source,
    _load_recovery_receipt,
    _recovery_boundary_guard,
    _refuse_recovery_identity,
    _refuse_recovery_proof,
    get_file_sha256,
    get_recovery_state,
    get_run_cast_path,
    record_recovery_refusal,
)


def get_active_reasoning_effort() -> Optional[str]:
    """The active LLM profile's reasoning_effort, or None."""
    return get_active_llm_config(load_app_config(CONFIG_PATH)).get("reasoning_effort") or None


def get_script_recovery_manifest() -> Optional[dict]:
    """Return the active run's resumable manifest, if it is incomplete.

    A three-pass run checkpoints accepted work after each unit.  Restarting the
    same command resumes that checkpoint, but only a failed or diagnostic run
    is a recovery candidate.  A completed manifest must never surface a
    misleading Retry action.
    """
    return get_saved_script_recovery_manifest(DATA_DIR, three_pass_manifest_path(SCRIPT_PATH))


def _refuse_cast_invalidated_recovery():
    """The one 409 for every admission point that refuses a fenced run."""
    raise AppError(
        409,
        'The approved cast changed since this run started, so it cannot resume; '
        'start a new run. The saved checkpoint was preserved.',
        key='script.recovery.cast-changed-detail',
    )


def get_current_generation_checkpoint(*, locked=False, _preflight_error=None):
    """Read the committed checkpoint prefix, including durable indexed changes."""
    try:
        if _preflight_error is not None:
            raise _preflight_error
        return load_generation_delta_checkpoint(three_pass_checkpoint_path(SCRIPT_PATH),
                                                locked=locked)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=409,
                            detail=f"Cannot read generation checkpoint: {redact_text(str(exc))}") from exc


_RECOVERY_READ_CACHE_MAX = 16
_RECOVERY_READ_CACHE_LOCK = threading.Lock()
_RECOVERY_READ_CACHE = OrderedDict()


def clear_recovery_read_cache():
    """Clear cached read-only recovery verification responses."""
    with _RECOVERY_READ_CACHE_LOCK:
        _RECOVERY_READ_CACHE.clear()


@dataclass
class _RecoveryReadSnapshot:
    manifest: Optional[dict]
    state_default: object
    has_receipt_binding: bool
    needs_admission: bool
    skip_admission: bool = False
    manifest_exists: bool = False
    manifest_sha256: Optional[str] = None
    state_sha256: Optional[str] = None
    checkpoint: object = None
    checkpoint_exists: bool = False
    checkpoint_extra_artifacts: list = field(default_factory=list)
    checkpoint_digest: Optional[str] = None
    recovery_state: Optional[dict] = None
    receipt: Optional[dict] = None
    receipt_sha256: Optional[str] = None
    source_path: Optional[str] = None
    source_raw_bytes: Optional[bytes] = None
    source_raw_sha256: Optional[str] = None
    source_error: Optional[BaseException] = None
    has_live_selection: bool = False
    live_selection: Optional[dict] = None
    live_selection_error: Optional[BaseException] = None
    regular_cast_sha256: Optional[str] = None
    unbound_cast_sha256: Optional[str] = None
    cast_parsed: Optional[dict] = None
    config: Optional[dict] = None
    config_sha256: Optional[str] = None
    reasoning_effort: Optional[str] = None
    prompts_sha256: Optional[str] = None
    legacy_confirmation: Optional[dict] = None
    strict_bytes: dict = field(default_factory=dict)
    cacheable: bool = True


def _json_sha256(value) -> Optional[str]:
    try:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(payload).hexdigest()


def _read_confined_bytes(root, path, *, limit, include_bytes=True):
    """Read a regular file through plain-path, O_NOFOLLOW, and byte-limit guards."""
    path_abs = Path(os.path.abspath(path))
    root_abs = Path(os.path.abspath(root))
    try:
        relative = path_abs.relative_to(root_abs)
        capture_root = root_abs
    except ValueError:
        capture_root = path_abs.parent
        relative = Path(path_abs.name)
    if not os.path.lexists(str(capture_root)):
        return {'exists': False, 'sha256': None}, None
    return capture_scope_file(capture_root, relative.as_posix(),
                              limit=limit, include_bytes=include_bytes)


def _snapshot_checkpoint_digest(checkpoint_path, header_sha256, extra_artifacts):
    """Compute a content digest across the checkpoint header and any delta shards."""
    if header_sha256 is None:
        return None
    if not extra_artifacts:
        return header_sha256
    hasher = hashlib.sha256()
    hasher.update(header_sha256.encode("ascii"))
    for artifact in extra_artifacts:
        shard_dir = Path(artifact)
        hasher.update(b"\0dir:")
        hasher.update(shard_dir.name.encode("utf-8"))
        for part in sorted(p for p in shard_dir.iterdir() if not p.name.startswith(".tmp_")):
            proof, _ = _read_confined_bytes(DATA_DIR, str(part), limit=MAX_SCRIPT_BYTES,
                                            include_bytes=False)
            if not proof.get("exists") or not proof.get("sha256"):
                raise ValueError("Generation checkpoint delta shard disappeared while snapshotting.")
            hasher.update(b"\0part:")
            hasher.update(part.name.encode("utf-8"))
            hasher.update(b":")
            hasher.update(proof["sha256"].encode("ascii"))
    return hasher.hexdigest()


def _is_recovery_read_unpatched():
    return (
        get_fenced_recovery_status is _DEFAULT_GET_FENCED_RECOVERY_STATUS
        and get_script_recovery_manifest is _DEFAULT_GET_SCRIPT_RECOVERY_MANIFEST
        and get_current_generation_checkpoint is _DEFAULT_GET_CURRENT_GENERATION_CHECKPOINT
        and get_recovery_state is _DEFAULT_GET_RECOVERY_STATE
        and _load_recovery_receipt is _DEFAULT_LOAD_RECOVERY_RECEIPT
        and run_spec_receipt.load_receipt is _DEFAULT_RUN_SPEC_LOAD_RECEIPT
        and _strict_artifact is _DEFAULT_STRICT_ARTIFACT
        and capture_generation_selection is _DEFAULT_CAPTURE_GENERATION_SELECTION
        and get_prepared_source is _DEFAULT_GET_PREPARED_SOURCE
        and resolve_authoritative_run_spec is _DEFAULT_RESOLVE_AUTHORITATIVE_RUN_SPEC
        and _completed_prefix_matches is _DEFAULT_COMPLETED_PREFIX_MATCHES
        and _read_failure_admission is _DEFAULT_READ_FAILURE_ADMISSION
        and ensure_recovery_identity_pair is _DEFAULT_ENSURE_RECOVERY_IDENTITY_PAIR
        and load_app_config is _DEFAULT_LOAD_APP_CONFIG
        and get_planned_request_context is _DEFAULT_GET_PLANNED_REQUEST_CONTEXT
        and build_recovery_detail is _DEFAULT_BUILD_RECOVERY_DETAIL
        and get_file_sha256 is _DEFAULT_GET_FILE_SHA256
        and _get_regular_file_sha256 is _DEFAULT_GET_REGULAR_FILE_SHA256
    )


def _build_recovery_read_cache_key(snapshot: _RecoveryReadSnapshot, include_detail: bool, detail_only: bool):
    if (not snapshot.cacheable
            or snapshot.receipt is None
            or (snapshot.receipt.get('spec') or {}).get('legacy_runtime', False)
            or snapshot.source_error is not None
            or snapshot.live_selection_error is not None
            or snapshot.config_sha256 is None
            or snapshot.state_sha256 is None):
        return None
    live_selection_digest = _json_sha256(snapshot.live_selection) if snapshot.has_live_selection else None
    legacy_digest = _json_sha256(snapshot.legacy_confirmation) if snapshot.legacy_confirmation is not None else None
    return (
        os.path.abspath(DATA_DIR),
        os.path.abspath(SCRIPT_PATH),
        bool(include_detail),
        bool(detail_only),
        snapshot.manifest_exists,
        snapshot.manifest_sha256,
        snapshot.state_sha256,
        snapshot.receipt_sha256,
        snapshot.checkpoint_exists,
        snapshot.checkpoint_digest,
        snapshot.source_path,
        snapshot.source_raw_sha256,
        live_selection_digest,
        snapshot.regular_cast_sha256,
        snapshot.unbound_cast_sha256,
        snapshot.config_sha256,
        snapshot.reasoning_effort,
        snapshot.prompts_sha256,
        legacy_digest,
    )


def _cache_get_recovery_read(key):
    with _RECOVERY_READ_CACHE_LOCK:
        cached = _RECOVERY_READ_CACHE.get(key)
        if cached is None:
            return None
        _RECOVERY_READ_CACHE.move_to_end(key)
        return copy.deepcopy(cached)


def _cache_put_recovery_read(key, response):
    with _RECOVERY_READ_CACHE_LOCK:
        _RECOVERY_READ_CACHE[key] = copy.deepcopy(response)
        _RECOVERY_READ_CACHE.move_to_end(key)
        while len(_RECOVERY_READ_CACHE) > _RECOVERY_READ_CACHE_MAX:
            _RECOVERY_READ_CACHE.popitem(last=False)


def _capture_recovery_read_snapshot(manifest, state, *, has_receipt_binding, needs_admission,
                                    include_detail, detail_only) -> _RecoveryReadSnapshot:
    """Capture a consistent, symlink-safe snapshot of recovery files under the book lock."""
    snapshot = _RecoveryReadSnapshot(
        manifest=manifest,
        state_default=state,
        has_receipt_binding=has_receipt_binding,
        needs_admission=needs_admission,
    )
    checkpoint_path = three_pass_checkpoint_path(SCRIPT_PATH)
    manifest_path = three_pass_manifest_path(SCRIPT_PATH)
    snapshot.manifest_exists = os.path.lexists(manifest_path)

    if not needs_admission:
        if not detail_only and isinstance(state, dict) and state.get('script_generation_selection') is None:
            try:
                cp = get_current_generation_checkpoint(locked=True)
            except HTTPException:
                cp = None
            if isinstance(cp, dict):
                snapshot.legacy_confirmation = {
                    'checkpoint_token': get_script_recovery_token(cp),
                    'book_token': get_book_operation_token(DATA_DIR),
                }
        snapshot.cacheable = False
        return snapshot

    if manifest is None:
        if (not isinstance(state, dict)
                or not (_get_recovery_attempt_id(state) or _has_saved_receipt_identity(state))
                or state.get('script_generation_input_file') != state.get('input_file_path')
                or '_source_scope' in state):
            snapshot.skip_admission = True
            snapshot.cacheable = False
            return snapshot
        if run_spec_receipt.STATE_DIGEST not in state and snapshot.manifest_exists:
            snapshot.skip_admission = True
            snapshot.cacheable = False
            return snapshot

    # Manifest bytes + digest (bounded and symlink-safe).
    if snapshot.manifest_exists:
        try:
            manifest_proof, manifest_raw = _read_confined_bytes(
                DATA_DIR, manifest_path, limit=MAX_SCOPE_METADATA_BYTES, include_bytes=True)
            snapshot.manifest_sha256 = manifest_proof.get('sha256')
            if manifest_raw is not None:
                snapshot.strict_bytes[manifest_path] = manifest_raw
        except (OSError, ValueError) as exc:
            snapshot.strict_bytes[manifest_path] = exc
            snapshot.cacheable = False

    # Checkpoint bytes + delta shard digests (bounded and symlink-safe).
    snapshot.checkpoint_exists = os.path.lexists(checkpoint_path)
    header_sha256 = None
    checkpoint_preflight_error = None
    if snapshot.checkpoint_exists:
        try:
            cp_proof, cp_raw = _read_confined_bytes(
                DATA_DIR, checkpoint_path, limit=MAX_SCRIPT_BYTES, include_bytes=True)
            header_sha256 = cp_proof.get('sha256')
            if cp_raw is not None:
                snapshot.strict_bytes[checkpoint_path] = cp_raw
            snapshot.checkpoint_extra_artifacts = get_generation_checkpoint_artifacts(checkpoint_path)[1:]
            snapshot.checkpoint_digest = _snapshot_checkpoint_digest(
                checkpoint_path, header_sha256, snapshot.checkpoint_extra_artifacts)
        except (OSError, ValueError) as exc:
            snapshot.strict_bytes[checkpoint_path] = exc
            snapshot.cacheable = False
            checkpoint_preflight_error = exc
    else:
        try:
            snapshot.checkpoint_extra_artifacts = get_generation_checkpoint_artifacts(checkpoint_path)[1:]
        except (OSError, ValueError) as exc:
            snapshot.cacheable = False
            checkpoint_preflight_error = exc

    snapshot.checkpoint = get_current_generation_checkpoint(
        locked=True,
        **({'_preflight_error': checkpoint_preflight_error}
           if checkpoint_preflight_error is not None
           and get_current_generation_checkpoint is _DEFAULT_GET_CURRENT_GENERATION_CHECKPOINT
           else {}),
    )

    # State bytes + strict recovery state + receipt.
    try:
        state_proof, _ = _read_confined_bytes(
            DATA_DIR, os.path.join(DATA_DIR, 'state.json'),
            limit=MAX_SCOPE_METADATA_BYTES, include_bytes=False)
        snapshot.state_sha256 = state_proof.get('sha256')
    except (OSError, ValueError):
        snapshot.cacheable = False
    snapshot.recovery_state = get_recovery_state()
    snapshot.receipt = _load_recovery_receipt(snapshot.recovery_state)
    if snapshot.receipt is not None:
        try:
            receipt_proof, _ = _read_confined_bytes(
                DATA_DIR, run_spec_receipt.receipt_path(DATA_DIR),
                limit=MAX_SCOPE_METADATA_BYTES, include_bytes=False)
            snapshot.receipt_sha256 = receipt_proof.get('sha256')
        except (OSError, ValueError):
            snapshot.receipt_sha256 = snapshot.receipt.get('sha256')
            snapshot.cacheable = False

    # Source raw bytes + live selection snapshot under the lock.
    source_path = snapshot.recovery_state.get('input_file_path') if isinstance(snapshot.recovery_state, dict) else None
    snapshot.source_path = source_path if isinstance(source_path, str) else None
    if isinstance(source_path, str) and source_path:
        try:
            snapshot.source_raw_sha256, snapshot.source_raw_bytes = _read_source_snapshot(
                source_path, include_bytes=True, owning_root=DATA_DIR)
        except (OSError, ValueError) as exc:
            snapshot.source_error = exc
            snapshot.cacheable = False

    if isinstance(snapshot.recovery_state, dict) and 'input_file_path' in snapshot.recovery_state:
        snapshot.has_live_selection = True
        if capture_generation_selection is _DEFAULT_CAPTURE_GENERATION_SELECTION:
            if not isinstance(source_path, str) or not source_path:
                snapshot.live_selection_error = ValueError('Missing source path')
                snapshot.cacheable = False
            elif snapshot.source_error is not None:
                snapshot.live_selection_error = snapshot.source_error
                snapshot.cacheable = False
            else:
                try:
                    snapshot.live_selection = {
                        'book_token': get_book_operation_token(DATA_DIR, state=snapshot.recovery_state),
                        'source_path': source_path,
                        'source_sha256': snapshot.source_raw_sha256,
                    }
                except (OSError, ValueError) as exc:
                    snapshot.live_selection_error = exc
                    snapshot.cacheable = False
        else:
            try:
                snapshot.live_selection = capture_generation_selection(DATA_DIR, source_path)
            except (OSError, ValueError) as exc:
                snapshot.live_selection_error = exc
                snapshot.cacheable = False

    # Run cast snapshot (bounded and symlink-safe).
    cast_path = get_run_cast_path()
    try:
        cast_proof, cast_raw = _read_confined_bytes(
            DATA_DIR, cast_path, limit=MAX_SCOPE_METADATA_BYTES, include_bytes=False)
        if cast_proof.get('exists'):
            snapshot.regular_cast_sha256 = cast_proof.get('sha256')
            snapshot.unbound_cast_sha256 = cast_proof.get('sha256')
            if snapshot.receipt is None or (snapshot.receipt.get('spec') or {}).get('legacy_runtime'):
                try:
                    from three_pass_generate import load_cast
                    snapshot.cast_parsed = load_cast(cast_path)
                except (OSError, ValueError, UnicodeError):
                    snapshot.cast_parsed = None
    except (OSError, ValueError):
        invalid = '<invalid-cast>' if os.path.lexists(cast_path) else None
        snapshot.regular_cast_sha256 = invalid
        snapshot.unbound_cast_sha256 = invalid
        snapshot.cacheable = False

    # Config and prompt snapshot.
    snapshot.config = load_app_config(CONFIG_PATH)
    snapshot.config_sha256 = _json_sha256(snapshot.config)
    snapshot.reasoning_effort = (
        get_active_llm_config(snapshot.config).get("reasoning_effort") or None
        if get_active_reasoning_effort is _DEFAULT_GET_ACTIVE_REASONING_EFFORT
        else get_active_reasoning_effort()
    )
    try:
        segment_prompts = load_segment_prompts()
        from three_pass_generate import resolve_attribute_prompt
        attr_prompt = resolve_attribute_prompt(snapshot.config)
        snapshot.prompts_sha256 = _json_sha256([segment_prompts, attr_prompt])
    except (OSError, ValueError, TypeError):
        snapshot.prompts_sha256 = None
        snapshot.cacheable = False

    if not detail_only and isinstance(state, dict) and state.get('script_generation_selection') is None:
        if isinstance(snapshot.checkpoint, dict):
            snapshot.legacy_confirmation = {
                'checkpoint_token': get_script_recovery_token(snapshot.checkpoint),
                'book_token': get_book_operation_token(DATA_DIR),
            }

    return snapshot


def _format_script_recovery_response(manifest, state, evidence, *, include_detail, detail_only,
                                     legacy_confirmation=None, snapshot=None):
    failed = None
    if evidence is not None:
        checkpoint, retry_only, source_cut = evidence
        if source_cut is not None:
            diagnostic = (
                build_recovery_detail(
                    checkpoint,
                    **({'_snapshot_config': snapshot.config}
                       if snapshot is not None and build_recovery_detail is _DEFAULT_BUILD_RECOVERY_DETAIL
                       else {}),
                )
                if detail_only and not retry_only else {}
            )
            return {**diagnostic, "recoverable": False, "start_over_required": True,
                    "detail": source_cut["message"],
                    "message_key": "safety.generation.recovery_source_cut"}
        if detail_only and retry_only and checkpoint.get('failed'):
            _refuse_recovery_identity(field='mode.detail_only')
        # A missing manifest is a read-only Retry candidate. The
        # worker still owns publication of the real failure evidence.
        if manifest is None:
            manifest = {'status': 'incomplete'}
        if not retry_only:
            failed = checkpoint
    detail_kwargs = ({'_snapshot_config': snapshot.config}
                     if snapshot is not None and build_recovery_detail is _DEFAULT_BUILD_RECOVERY_DETAIL
                     else {})
    if detail_only:
        return ({"recoverable": True, **build_recovery_detail(failed, **detail_kwargs)}
                if failed is not None else {"recoverable": False})
    if manifest is None:
        return {"recoverable": False}
    failures = manifest.get("diagnostic_failures") or []
    try:
        unchecked_count = get_three_pass_unchecked_count(manifest)
        unchecked_count_valid = True
    except ValueError:
        unchecked_count = None
        unchecked_count_valid = False
    response = {
        "recoverable": True,
        "status": manifest["status"],
        "failed_pass": manifest.get("failed_pass"),
        "failed_chunk": manifest.get("failed_chunk"),
        "failure_count": len(failures),
        "unchecked_count": unchecked_count,
        "unchecked_count_valid": unchecked_count_valid,
    }
    if legacy_confirmation is not None:
        response['legacy_confirmation'] = legacy_confirmation
    if include_detail:
        response["detail"] = ({"recoverable": True, **build_recovery_detail(failed, **detail_kwargs)}
                              if failed is not None else None)
    return response


def ensure_script_recovery_response(include_detail=False, *, detail_only=False):
    """Read metadata and optional failed-unit detail with verification outside the book lock."""
    with ensure_book_state(DATA_DIR), file_lock(three_pass_checkpoint_path(SCRIPT_PATH)):
        # The shared decision fences first, even when a manifest holds failed
        # work, so summary and detail never disagree on the Start Over action.
        fenced = get_fenced_recovery_status(DATA_DIR)
        if fenced is not None:
            return fenced
        manifest = get_script_recovery_manifest()
        state = safe_load_json(os.path.join(DATA_DIR, 'state.json'), {})
        has_receipt_binding = (run_spec_receipt.STATE_DIGEST in state
                               or os.path.lexists(run_spec_receipt.receipt_path(DATA_DIR))
                               or 'run_spec_sha256' in (manifest or {}))
        needs_admission = bool(
            include_detail or detail_only or manifest is None or has_receipt_binding
            or isinstance(manifest.get('fingerprint'), dict) or 'progress' in manifest
        )
        if needs_admission and _read_failure_admission is not _DEFAULT_READ_FAILURE_ADMISSION:
            evidence = _read_failure_admission(manifest, locked=True, allow_retry_only=True)
            legacy_confirmation = None
            if not detail_only and isinstance(state, dict) and state.get('script_generation_selection') is None:
                try:
                    checkpoint = get_current_generation_checkpoint(locked=True)
                except HTTPException:
                    checkpoint = None
                if isinstance(checkpoint, dict):
                    legacy_confirmation = {
                        'checkpoint_token': get_script_recovery_token(checkpoint),
                        'book_token': get_book_operation_token(DATA_DIR),
                    }
            return _format_script_recovery_response(
                manifest, state, evidence, include_detail=include_detail,
                detail_only=detail_only, legacy_confirmation=legacy_confirmation)
        snapshot = _capture_recovery_read_snapshot(
            manifest, state, has_receipt_binding=has_receipt_binding,
            needs_admission=needs_admission, include_detail=include_detail,
            detail_only=detail_only)

    cache_key = (_build_recovery_read_cache_key(snapshot, include_detail, detail_only)
                 if _is_recovery_read_unpatched() else None)
    if cache_key is not None:
        cached = _cache_get_recovery_read(cache_key)
        if cached is not None:
            return cached

    evidence = None
    if snapshot.needs_admission and not snapshot.skip_admission:
        evidence = _read_failure_admission(
            snapshot.manifest, locked=False, allow_retry_only=True, snapshot=snapshot)
    response = _format_script_recovery_response(
        snapshot.manifest, snapshot.state_default, evidence,
        include_detail=include_detail, detail_only=detail_only,
        legacy_confirmation=snapshot.legacy_confirmation, snapshot=snapshot)
    if cache_key is not None:
        _cache_put_recovery_read(cache_key, response)
    return response


def _ensure_failed_unit_shape(checkpoint):
    """All recovery surfaces share one bounded saved-evidence contract."""
    failed = checkpoint["failed"]
    if "chunk" in failed and (type(failed["chunk"]) is not int or failed["chunk"] < 1):
        _refuse_recovery_evidence(field='checkpoint.failed.chunk.shape')
    if failed.get("pass") not in ("segment", "attribute", "instruct"):
        _refuse_recovery_evidence(field='checkpoint.failed.pass.shape')
    if failed["pass"] != "segment" and "chunk" in failed:
        _refuse_recovery_evidence(field='checkpoint.failed.chunk.unexpected')
    if failed["pass"] == "segment":
        chunks_done = checkpoint.get('chunks_done')
        if (not isinstance(failed.get("source"), str) or not failed["source"]
                or type(failed.get("chunk")) is not int or failed["chunk"] < 1
                or (type(chunks_done) is int
                    and failed["chunk"] > chunks_done + 1)):
            _refuse_recovery_evidence(field='checkpoint.failed.source.shape')
        return
    entries = failed.get("entries")
    if (not isinstance(entries, list) or not entries
            or any(not isinstance(row, dict) or not isinstance(row.get("text"), str)
                   or not row["text"] for row in entries)):
        _refuse_recovery_evidence(field='checkpoint.failed.entries.shape')
    for row in entries:
        if failed["pass"] == "attribute" and row.get("type") not in ("SPOKEN", "NARRATOR"):
            _refuse_recovery_evidence(field='checkpoint.failed.entries.type')
        if failed["pass"] == "instruct" and not isinstance(row.get("speaker"), str):
            _refuse_recovery_evidence(field='checkpoint.failed.entries.speaker')
    if "roster" in failed:
        roster = failed["roster"]
        if not isinstance(roster, list) or any(
                not isinstance(name, str) or not get_normalized_speaker_label(name)
                for name in roster):
            _refuse_recovery_evidence(field='checkpoint.failed.roster.shape')
    if "indices" in failed:
        indices = failed["indices"]
        if (not isinstance(indices, list) or len(indices) != len(entries)
                or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices)):
            _refuse_recovery_evidence(field='checkpoint.failed.indices.shape')


def _read_failure_admission(manifest, *, locked=False, allow_retry_only=False, snapshot=None):
    """Return a validated failure, its Retry-only flag and any source cut."""
    if manifest is None:
        state = (snapshot.state_default if snapshot is not None
                 else safe_load_json(os.path.join(DATA_DIR, 'state.json'), {}))
        if (not isinstance(state, dict)
                or not (_get_recovery_attempt_id(state) or _has_saved_receipt_identity(state))
                or state.get('script_generation_input_file') != state.get('input_file_path')
                or '_source_scope' in state):
            return None
        manifest_exists = (snapshot.manifest_exists if snapshot is not None
                           else os.path.lexists(three_pass_manifest_path(SCRIPT_PATH)))
        if (run_spec_receipt.STATE_DIGEST not in state and manifest_exists):
            return None
    checkpoint = (snapshot.checkpoint if snapshot is not None
                  else get_current_generation_checkpoint(locked=locked))
    state = snapshot.recovery_state if snapshot is not None else get_recovery_state()
    receipt = snapshot.receipt if snapshot is not None else _load_recovery_receipt(state)
    if not isinstance(checkpoint, dict):
        _get_recovery_provenance(checkpoint, manifest, state, receipt, snapshot=snapshot)
        return None
    stage = checkpoint.get('stage')
    if not isinstance(stage, str) and stage is not None:
        _refuse_recovery_identity(field='checkpoint.stage')
    if manifest is None and receipt is None:
        _get_recovery_provenance(checkpoint, None, state, None, snapshot=snapshot)
        source_cut = _get_interrupted_legacy_cut(checkpoint, state, snapshot=snapshot)
        if source_cut:
            if not allow_retry_only:
                _refuse_source_cut()
            return checkpoint, True, source_cut
        return None
    if stage not in _FAILED_STAGE_PASSES:
        provenance = _get_recovery_provenance(checkpoint, manifest, state, receipt, snapshot=snapshot)
        if (allow_retry_only and receipt and checkpoint['chunks_done'] > 0
                and (manifest is not None or (provenance == 'pending'
                     and _can_retry_pending_checkpoint(checkpoint, state, receipt)))):
            prepared, verified = _get_verified_recovery_source(state, receipt, snapshot=snapshot)
            _ensure_current_recovery_selection(state, snapshot=snapshot)
            spec = verified['spec']
            records = _get_admitted_chunk_records(prepared, spec)
            return checkpoint, True, _get_verified_checkpoint_cut(checkpoint, records, spec)
        return None
    failed = checkpoint.get("failed")
    if not isinstance(failed, dict) or not (failed.get("source") or failed.get("entries")):
        _get_recovery_provenance(checkpoint, manifest, state, receipt, snapshot=snapshot)
        return None
    _ensure_failed_unit_shape(checkpoint)
    _, _, retry_only, _, source_cut, _ = ensure_recovery_identity_pair(
        checkpoint, manifest, state, allow_retry_only=allow_retry_only,
        **({'snapshot': snapshot} if snapshot is not None else {}))
    return checkpoint, retry_only, source_cut


def _load_failed_checkpoint(*, locked=False):
    evidence = _read_failure_admission(get_script_recovery_manifest(), locked=locked)
    return evidence[0] if evidence is not None else None


def ensure_failed_checkpoint():
    """Read a failed unit only after recovering its complete artifact pair."""
    with ensure_book_state(DATA_DIR):
        return _load_failed_checkpoint()


def get_script_recovery_token(checkpoint):
    """Bind a decision to the checkpoint that its validation actually read."""
    return hashlib.sha256(json.dumps(checkpoint, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


_ROW_ROLE_RULES = ("quoted_must_be_spoken", "unquoted_must_be_narrator")
_RECOVERY_QUOTE_RULES = {
    "quote_region_misclassified": (*_ROW_ROLE_RULES, "auto_quote_roles", "displayed_object",
                                   "sibling_regions", "nested_pair_only", "unverified_dash_speech"),
    "mixed_quote_region": (*_ROW_ROLE_RULES, "unresolved_single_boundary"),
    "crosses_quote_boundary": _ROW_ROLE_RULES,
}


def get_recovery_quote_rules(record):
    """Only publish known rule names beside codes this unit actually failed."""
    evidence = record.get("rejection_evidence")
    codes = record.get("failure_codes")
    if not isinstance(evidence, list) or not isinstance(codes, list):
        return {}
    rules = {}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        code, rule = item.get("check"), item.get("rule")
        if (isinstance(code, str) and rule in _RECOVERY_QUOTE_RULES.get(code, ())
                and code in codes):
            names = rules.setdefault(code, [])
            if rule not in names:
                names.append(rule)
    return rules


def get_recovery_error_message(record):
    """Return only allowlisted provider diagnostic keys and safe values."""
    if not isinstance(record, dict):
        return {}
    key = record.get("message_key")
    if type(key) is not str or key not in _REASONING_EFFORT_MESSAGES:
        return {}
    values = {}
    if key == "error.llm.effort_levels":
        raw_values = record.get("message_values")
        raw_levels = raw_values.get("levels") if isinstance(raw_values, dict) else None
        if not isinstance(raw_levels, str):
            return {}
        levels = [part.strip() for part in raw_levels.split(",")]
        if (len(levels) > len(SERVING_EFFORT_LEVELS)
                or any(level not in SERVING_EFFORT_LEVELS for level in levels)):
            return {}
        values = {"levels": ", ".join(levels)}
    return {
        "message_key": key,
        "message_values": values,
        "error": _REASONING_EFFORT_MESSAGES[key].format(**values),
    }


def build_recovery_detail(checkpoint, *, _snapshot_config=None):
    """What the recovery panel shows for the failed chunk (issue #522 s23):
    where it failed, every attempt with its HTTP status and category, the
    chunk's source, and the exact pass-1 prompt so it can be copied."""
    failed = checkpoint["failed"]
    attempts = []
    diagnostics = {}
    segment = failed.get("pass") == "segment"
    for attempt in failed.get("attempts") or []:
        row = {k: attempt.get(k) for k in (
            "attempt", "outcome", "error_category", "http_status", "error",
            "failure_codes", "finish_reason", "completion_tokens",
            "effective_max_tokens", "next_retry_seconds", "elapsed_seconds")}
        # A provider can put arbitrary reply text in the finish reason on any step (#3386).
        row["finish_reason"] = get_display_finish_reason(row["finish_reason"])
        if segment:
            # Provider exceptions can contain local paths. Keep the category and HTTP status.
            row["error"] = None
            if rules := get_recovery_quote_rules(attempt):
                row["quote_rules"] = rules
        if error_message := get_recovery_error_message(attempt):
            row.update(error_message)
        attempts.append(row)
    if segment:
        if rules := get_recovery_quote_rules(failed):
            diagnostics["quote_rules"] = rules
        reason = failed.get("stop_reason")
        if reason in ("deterministic_repeat", "retries_exhausted", "split_exhausted",
                      "token_budget_exhausted", "reasoning_overflow", "source_cut",
                      "recombination_rejected", "api_error"):
            diagnostics["stop_reason"] = reason
    last = attempts[-1] if attempts else {}
    config = (_snapshot_config
              if _snapshot_config is not None and load_app_config is _DEFAULT_LOAD_APP_CONFIG
              else load_app_config(CONFIG_PATH))
    llm = get_active_llm_config(config)
    if failed.get("pass") in ("attribute", "instruct"):
        entries = failed.get("entries") or []
        if failed["pass"] == "attribute":
            sys_prompt, user_prompt = build_attribute_request(
                entries, LLMGenParams(), failed.get("roster") or [])
            label = lambda e: e.get("type")
        else:
            sys_prompt, user_prompt = build_instruct_request(
                entries, LLMGenParams(delivery_direction=failed.get("delivery_direction", "off")))
            # API-error attempts retain the actual dispatched request, including
            # custom templates, surround and retry feedback. Do not reconstruct
            # that request using today's settings or default prompts.
            request = failed["attempts"][-1].get("request") if attempts else None
            if (isinstance(request, dict)
                    and isinstance(request.get("system_prompt"), str)
                    and isinstance(request.get("user_prompt"), str)):
                sys_prompt, user_prompt = request["system_prompt"], request["user_prompt"]
            label = lambda e: e.get("speaker")
        unit = {"failed_chunk": None, "chunks_total": None,
                "batch_indices": failed.get("indices") or [],
                "batch_entries": entries, "roster": failed.get("roster") or [],
                "source": "\n".join(f'[{i}] {label(e)}: {e.get("text")}'
                                    for i, e in enumerate(entries))}
    else:
        sys_prompt, usr_template = load_segment_prompts()
        gate_params = LLMGenParams(
            segmentation="llm",
            quoted_must_be_spoken=failed.get("quoted_must_be_spoken", True),
            unquoted_must_be_narrator=failed.get("unquoted_must_be_narrator", True))
        sys_prompt = (get_auto_segment_prompt(sys_prompt) if failed.get("auto_quote_roles")
                      else apply_segment_gate_controls(sys_prompt, gate_params))
        sys_prompt += get_html_hint_prompt(failed.get("html_hints")) + get_model_system_prompt(failed)
        user_prompt = usr_template.format(chunk=failed["source"])
        unit = {"failed_chunk": failed.get("chunk"), "chunks_total": failed.get("chunks_total"),
                "source": failed["source"]}
    return {
        "stage": checkpoint.get("stage"),
        "failed_pass": failed.get("pass"),
        **({MODEL_SYSTEM_KEY: True} if is_model_system_allowed(failed) else {}),
        **unit,
        "chunks_done": checkpoint.get("chunks_done"),
        **diagnostics,
        "failure_codes": failed.get("failure_codes") or [],
        "reason": failed.get("reason"),
        "last_error": {"category": last.get("error_category"),
                       "http_status": last.get("http_status"),
                       "outcome": last.get("outcome"),
                       "error": last.get("error"),
                       **({"message_key": last["message_key"],
                           "message_values": last["message_values"]}
                          if "message_key" in last else {})},
        "attempts": attempts,
        "prompt": {"system": sys_prompt, "user": user_prompt},
        "retry_profile": {
            "api_retry_limit": llm.get("api_retry_limit"),
            **get_llm_retry_delay_settings(llm),
            "on_api_exhaustion": llm.get("on_api_exhaustion", "fail")},
    }


def _refuse_recovery_destination(cause=None, *, field=None, expected=_NOT_COMPARED,
                                 found=_NOT_COMPARED):
    record_recovery_refusal('destination', field, expected, found)
    raise AppError(409,
                   'The failed batch does not map to unique saved rows; the checkpoint was preserved. '
                   'Start a new run.',
                   key='safety.generation.recovery_destination_refusal') from cause


def _refuse_recovery_shape(cause=None, *, field=None, expected=_NOT_COMPARED, found=_NOT_COMPARED):
    record_recovery_refusal('shape', field, expected, found)
    raise AppError(409,
                   'The recovered checkpoint does not match the saved run shape; '
                   'the checkpoint was preserved. Start a new run.',
                   key='safety.generation.recovery_shape_refusal') from cause


def _refuse_recovery_evidence(cause=None, *, field=None, expected=_NOT_COMPARED,
                              found=_NOT_COMPARED):
    record_recovery_refusal('evidence', field, expected, found)
    raise AppError(409,
                   'Saved progress could not be verified for resume; the checkpoint was preserved. '
                   'Start over discards the saved progress and starts a new run.',
                   key='safety.generation.recovery_evidence_refusal') from cause


# Run-spec settings that have no row in GENERATION_SETUP_FIELDS, by the Setup
# element whose label names them. Any other setting is named by its own key.
_SETUP_SETTING_ELEMENTS = {
    'bracket_roles': 'tp-bracket-roles',
    MODEL_SYSTEM_KEY: 'tp-bracket-model-system',
    'segment_output_ratio': 'tp-segment-output-ratio',
    'quoted_must_be_spoken': 'tp-quoted-must-be-spoken',
    'unquoted_must_be_narrator': 'tp-unquoted-must-be-narrator',
    'keep_scope': 'tp-keep-whole-batch',
    'cast_aliases': 'incremental',
    'profile_output_ceiling': 'llm-max-output-tokens',
    'max_input_tokens': 'llm-max-input-tokens',
    'profile_context_length': 'llm-context-length',
}


def _format_setup_value(value):
    if isinstance(value, dict):
        labels = {'narration': 'Narration (default)', 'speech': 'Speech', 'system': 'System voice'}
        return ', '.join(f"{pair} {labels[role]}" for pair, role in value.items())
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if value is None:
        return 'blank'
    return str(value)


def _get_setup_value(value):
    """A shown setting value: a switch or blank stays as it is, for the browser
    to localize; anything else is its text, so both sides print the same digits."""
    return value if value is None or isinstance(value, bool) else str(value)


def _get_bracket_setup_values(before, after):
    """Only show changed shapes, in the same order as Step 1."""
    default = dict.fromkeys(BRACKET_SHAPES, 'narration')
    saved, current = get_bracket_roles(before) or default, get_bracket_roles(after) or default
    return tuple({''.join(pairs[0]): roles[shape] for shape, pairs in BRACKET_SHAPES.items()
                  if saved[shape] != current[shape]} for roles in (saved, current))


def get_setup_changes(saved_spec, current_spec):
    """-> one entry per Setup setting that differs between two run specs (#2760, #2798).

    Each entry names the run-spec `setting`, the UI catalog key of its Setup-tab
    label (`label_key`, or None when the setting has no Setup row) and that
    label in English (`label`, or the setting's own key). When the values are
    safe to show it also has `was` (the saved run's value) and `now`. The
    settings come from the specs' `settings`; a model change is named too.
    Values that are not plain numbers, switches or short words, and the model
    name, are named without their value. This is the one list the refusal's
    English detail and the browser's localized text are both built from.
    """
    from review_startup import get_setup_label, get_setup_label_key
    from three_pass_generate import GENERATION_SETUP_FIELDS, MODEL_PROFILE_SETTINGS
    elements = {MODEL_PROFILE_SETTINGS.get(key, key): element
                for key, (_field, element) in GENERATION_SETUP_FIELDS.items()}
    elements.update(_SETUP_SETTING_ELEMENTS)
    saved_spec = saved_spec if isinstance(saved_spec, dict) else {}
    current_spec = current_spec if isinstance(current_spec, dict) else {}
    saved = saved_spec['settings'] if isinstance(saved_spec.get('settings'), dict) else {}
    current = current_spec['settings'] if isinstance(current_spec.get('settings'), dict) else {}
    changes: list[tuple[str, str | None, object, object]] = [
        ('model_name', 'llm-model', saved_spec.get('model_name'), current_spec.get('model_name'))]
    changes += [(key, elements.get(key), saved.get(key), current.get(key))
                for key in [*saved, *(key for key in current if key not in saved)]]
    entries, lines = [], []
    for key, element, before, after in changes:
        # The resolver copies a set ceiling to max_tokens. Only hide that derived change.
        if key == 'max_tokens' and saved.get('profile_output_ceiling') != current.get('profile_output_ceiling'):
            if all(not spec.get('profile_output_ceiling') or spec['profile_output_ceiling'] == spec.get('max_tokens')
                   for spec in (saved, current)):
                continue
        if key in ('cast_aliases', MODEL_SYSTEM_KEY):
            before, after = before is True, after is True
        elif key == 'keep_scope':
            before, after = before == 'batch', after == 'batch'
        if before == after:
            continue
        entry = {'setting': key, 'label_key': get_setup_label_key(element) if element else None,
                 'label': (get_setup_label(element) if element else None) or key}
        shown = all(value is None or type(value) in (bool, int, float)
                    or (isinstance(value, str) and len(value) <= 40 and '\n' not in value)
                    for value in (before, after))
        if key == 'bracket_roles':
            try:
                entry['was'], entry['now'] = _get_bracket_setup_values(before, after)
                if not entry['was']:
                    continue
            except ValueError:
                pass  # Name the control without printing invalid stored data.
        elif shown and key != 'model_name':
            entry['was'], entry['now'] = _get_setup_value(before), _get_setup_value(after)
        line = format_setup_change(entry)
        if line not in lines:
            lines.append(line)
            entries.append(entry)
    return entries


def format_setup_change(change):
    """The English text of one get_setup_changes entry, as the refusal names it."""
    if 'was' not in change:
        return change['label']
    return (f"{change['label']} (was {_format_setup_value(change['was'])}, "
            f"now {_format_setup_value(change['now'])})")


def get_changed_setup_settings(saved_spec, current_spec):
    """-> one English line per Setup setting that differs between two run specs (#2760).

    Each line names the setting by its Setup-tab label and shows the value the
    saved run used, then the current one (see get_setup_changes).
    """
    return [format_setup_change(change) for change in get_setup_changes(saved_spec, current_spec)]


def _refuse_recovery_setup_change(saved_spec, current_spec, *, field):
    """The run's own artifacts match; the Setup it would resume with changed.

    The English detail stays for API clients; `data.setup_changes` carries the
    same settings as structured values for the browser to localize (#2798).
    """
    record_recovery_refusal('setup', field, saved_spec, current_spec)
    changes = get_setup_changes(saved_spec, current_spec)
    settings = '; '.join(format_setup_change(change) for change in changes) or 'other run settings'
    raise AppError(409,
                   f'Setup changed after this run started: {settings}. Restore those settings to '
                   'resume, or click Start over. The checkpoint was preserved.',
                   key='safety.generation.recovery_setup_changed', values={'settings': settings},
                   data={'setup_changes': changes})


def _refuse_recovery_receipt_mismatch(mismatch):
    """The one decision on a receipt the current inputs do not reproduce.

    A changed spec with the source identity unchanged is a Setup change: the
    run's artifacts are its own, so it gets its own message. Anything else is
    an identity refusal, as before. `mismatch` is the first differing field in
    run_spec_receipt.RECOMPUTED_FIELDS order.
    """
    field = 'receipt.' + mismatch['field'].removeprefix('receipt.')
    if field == 'receipt.sha256':
        field = 'receipt.seal'
    if field == 'receipt.spec':
        _refuse_recovery_setup_change(mismatch['expected'], mismatch['found'], field=field)
    _refuse_recovery_identity(field=field, expected=mismatch['expected'], found=mismatch['found'])


def _strict_json(raw):
    """Reject duplicate keys and non-finite constants in persisted artifacts."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key in generation artifact')
            result[key] = value
        return result
    return loads_bounded(raw.decode('utf-8'), max_depth=SCRIPT_MAX_JSON_DEPTH, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(
                          ValueError('invalid numeric constant')))


def _strict_artifact(path, field, *, snapshot=None):
    try:
        if snapshot is not None and path in snapshot.strict_bytes:
            raw = snapshot.strict_bytes[path]
            if isinstance(raw, BaseException):
                raise raw
            return _strict_json(raw)
        return _strict_json(Path(path).read_bytes())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        _refuse_recovery_identity(field=field)


def _get_admitted_chunk_records(prepared_text, spec=None):
    """The worker's chunk records under either the receipt spec or live settings."""
    if spec is not None:
        params = LLMGenParams(**{**spec['params'], QUOTATION_STYLE_KEY: spec.get(QUOTATION_STYLE_KEY, "")})
        chunk_size = spec['chunk_size']
        context_windows = (spec.get('context_rescue') or {}).get('context_rescue_windows')
    else:
        config = load_app_config(CONFIG_PATH)
        settings = resolve_three_pass_generation_settings(config)
        llm = get_active_llm_config(config)
        chunk_size = settings['chunk_size']
        params = get_three_pass_run_params(
            config, {'context_length': llm.get('context_length')},
            get_active_reasoning_effort(), settings)
        context_windows, _ = get_context_rescue_settings(config.get('generation') or {})
    # Without a receipt this reads live settings for a run admitted before
    # receipts, whose layout was planned with the old estimate (#3433).
    return get_segment_chunk_records(prepared_text, chunk_size, params,
                                     relocate_source_cuts=get_source_cut_plan(spec),
                                     count_unspaced_scripts=get_layout_output_estimate(spec),
                                     context_windows=context_windows)


def _admitted_chunk_texts(prepared_text, spec=None):
    return [record['text'] for record in _get_admitted_chunk_records(prepared_text, spec)]


def get_resume_sizing_settings(settings, saved_receipt, checkpoint):
    """Size a run that has saved progress on the layout its worker plans (#3433):
    the saved cut plan and the estimate that planned it, every chunk counted.

    The worker plans with these whether it resumes the checkpoint or starts the
    same layout again, so nothing here depends on that choice."""
    if saved_receipt is not None:
        saved = saved_receipt["spec"]
        plan = get_source_cut_plan(saved)
        # Size the prompt this receipt can resume. Admission still compares
        # the saved setting with explicit choices in the current config.
        settings = {key: value for key, value in settings.items() if key != "cast_aliases"}
        if (saved.get("settings") or {}).get("cast_aliases") is True:
            settings["cast_aliases"] = True
    else:
        saved = (checkpoint or {}).get("fingerprint")
        plan = get_native_checkpoint_plan(checkpoint)
    try:
        count_unspaced = get_layout_output_estimate(saved if isinstance(saved, dict) else None)
    except ValueError as error:
        _refuse_recovery_identity(error, field='checkpoint.fingerprint.output_estimate')
    return {**settings, "relocate_source_cuts": plan, "count_unspaced_scripts": count_unspaced,
            QUOTATION_STYLE_KEY: (saved if isinstance(saved, dict) else {}).get(QUOTATION_STYLE_KEY, "")}


def get_native_checkpoint_plan(checkpoint):
    identity = (checkpoint or {}).get("fingerprint")
    try:
        return get_source_cut_plan(identity) if isinstance(identity, dict) else False
    except ValueError as error:
        _refuse_recovery_identity(error, field='checkpoint.fingerprint.plan')


def get_spec_auto_quote_policy(spec):
    return get_segment_auto_quote_policy(spec["params"], get_source_cut_plan(spec))


def get_spec_segment_controls(spec):
    """-> the Step 1 controls an admitted run's worker used, for recovery checks."""
    return dict(spec['params'], auto_quote_roles=get_spec_auto_quote_policy(spec),
                literal_source_preserving=is_spec_literal_source_preserving(spec),
                quotation_style=spec.get(QUOTATION_STYLE_KEY, ""))


def _get_verified_checkpoint_cut(checkpoint, admitted_records, spec, *, legacy=False):
    chunks_done = checkpoint.get('chunks_done')
    chunk_digests = get_segment_chunk_digests(admitted_records)
    if chunk_digests != spec['chunk_digests']:
        _refuse_recovery_evidence(field='chunk_digests', expected=spec['chunk_digests'],
                                  found=chunk_digests)
    if not is_valid_three_pass_segment_cursor(
            checkpoint.get('stage'), chunks_done, len(admitted_records)):
        # The cursor is a bound, not an equality: `expected` is the chunk total.
        # In range, the count is only wrong because the stage has left pass one.
        in_range = type(chunks_done) is int and 0 <= chunks_done <= len(admitted_records)
        _refuse_recovery_evidence(
            field='checkpoint.stage.partial_segment' if in_range else 'checkpoint.chunks_done.range',
            expected=len(admitted_records), found=chunks_done)
    segment_controls = get_spec_segment_controls(spec)
    chunk_texts = [record['text'] for record in admitted_records]
    quote_resolutions = get_step1_quote_resolutions(chunk_texts, segment_controls, chunks_done)
    if not _completed_prefix_matches(
            checkpoint.get('segmented'), chunk_texts,
            chunks_done, auto_quote_roles=get_spec_auto_quote_policy(spec),
            bracket_roles=spec["params"].get("bracket_roles"), model_system=is_model_system_allowed(spec["params"]),
            segment_controls=segment_controls,
            quote_resolutions=quote_resolutions,
            resolutions=(get_missing_resolutions(quote_resolutions) if is_missing_resolutions(checkpoint)
                         else checkpoint.get('resolutions')),
            segment_chunk_counts=checkpoint.get('segment_chunk_counts'),
            step1_reading=checkpoint.get('step1_reading')):
        _refuse_recovery_evidence(field='checkpoint.segmented')
    params = spec['params']
    # Older workers could save the failed unit's quote controls without a
    # receipt. Preserve that unit's own gate while checking the accepted prefix.
    failed_controls = None
    if legacy and checkpoint.get('stage') == 'segment_failed':
        failed_controls = {key: checkpoint['failed'].get(key, True)
                           for key in ('quoted_must_be_spoken', 'unquoted_must_be_narrator')}
    return get_checkpoint_segment_cut(
        admitted_records, chunks_done, checkpoint.get('stage'), failed_quote_controls=failed_controls,
        quoted_must_be_spoken=params['quoted_must_be_spoken'],
        unquoted_must_be_narrator=params['unquoted_must_be_narrator'])


def _refuse_source_cut():
    raise AppError(409, 'A saved chunk boundary splits a destination. Use Start over with a '
                   'chunk size that keeps the phrase together.',
                   key='safety.generation.recovery_source_cut')


def _ensure_checkpoint_admission_shape(checkpoint):
    if not isinstance(checkpoint, dict):
        _refuse_recovery_identity(field='checkpoint.shape')
    stage = checkpoint.get('stage')
    if not isinstance(stage, str) and stage is not None:
        _refuse_recovery_identity(field='checkpoint.stage')
    failed = checkpoint.get('failed')
    if failed is not None or stage in _FAILED_STAGE_PASSES:
        expected_pass = _FAILED_STAGE_PASSES.get(stage)
        if expected_pass is None or not isinstance(failed, dict) or failed.get('pass') != expected_pass:
            _refuse_recovery_identity(field='checkpoint.failed.pass', expected=expected_pass,
                                      found=failed.get('pass') if isinstance(failed, dict) else failed)
        _ensure_failed_unit_shape(checkpoint)


def _recovery_fingerprint_identity(fingerprint):
    """Runtime model binding is execution history, not saved-run identity."""
    value = get_run_fingerprint_identity(fingerprint)
    if isinstance(value, dict):
        value.pop('model_binding', None)
    return value


def _digest_is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _worker_reopens(checkpoint, fingerprint, chunk_count):
    """Reopen a staged candidate with the worker's own loader and identity."""
    with tempfile.TemporaryDirectory() as tmp:
        output = os.path.join(tmp, os.path.basename(SCRIPT_PATH))
        candidate = dict(checkpoint)
        candidate_fp = candidate.get('fingerprint')
        if isinstance(candidate_fp, dict):
            candidate_fp = dict(candidate_fp)
            candidate_fp.pop('model_binding', None)
            candidate['fingerprint'] = candidate_fp
        identity = fingerprint
        if isinstance(identity, dict):
            identity = dict(identity)
            identity.pop('model_binding', None)
        atomic_json_write(candidate, three_pass_checkpoint_path(output),
                          allow_nonatomic_fallback=False)
        try:
            return _load_three_pass_checkpoint(output, identity, chunk_count) is not None
        except (RuntimeError, OSError, ValueError, TypeError):
            return False


def ensure_recovered_checkpoint_shape(checkpoint, fingerprint, chunk_count):
    """A 200 is possible only when the worker reopens the exact candidate."""
    if not _worker_reopens(checkpoint, fingerprint, chunk_count):
        _refuse_recovery_shape(field='checkpoint.reopen')


def _get_resumed_run_config(config, saved_receipt):
    """Settings that never held the cast switch keep the value the saved run started with.

    The switch became on by default in #3781. Without this, an update alone would
    refuse the resume as a Setup change that the user never made.
    """
    generation = config.get('generation') or {}
    if saved_receipt is None or has_cast_build_choice(config):
        return config
    started_on = (saved_receipt['spec'].get('settings') or {}).get('cast_aliases') is True
    return {**config, 'generation': {**generation, 'cast_list_incremental': started_on}}


def resolve_authoritative_run_spec(prepared_text, input_file, options, captured, run_id, *,
                                   legacy_runtime=False, saved_receipt=None, verify_runtime=False, legacy_layout=False,
                                   native_plan=False, native_identity=None, _snapshot=None):
    """Rebuild the run identity from source + saved settings, not artifacts."""
    raw_config = (_snapshot.config
                  if _snapshot is not None and load_app_config is _DEFAULT_LOAD_APP_CONFIG
                  else load_app_config(CONFIG_PATH))
    config = _get_resumed_run_config(raw_config, saved_receipt)
    settings = resolve_three_pass_generation_settings(
        config, bracket_roles=options.get('bracket_roles'), model_system=is_model_system_allowed(options))
    llm = get_active_llm_config(config)
    reasoning_effort = (
        _snapshot.reasoning_effort
        if _snapshot is not None
        else get_active_reasoning_effort()
    )
    effective_context = llm.get('context_length')
    if legacy_runtime or saved_receipt is None or verify_runtime:
        observed = get_planned_request_context(config)
        if observed['known']:
            effective_context = observed['context']
    if saved_receipt is not None and not legacy_runtime:
        # A larger loaded context still serves the admitted chunks. Never
        # shrink their plan in place, or switch to newly discovered limits.
        admitted_context = saved_receipt['spec']['params'].get('context_length')
        if verify_runtime and effective_context is not None and (
                admitted_context is None or effective_context < admitted_context):
            raise ValueError('The loaded context cannot serve the admitted chunk plan.')
        effective_context = admitted_context
    params = get_three_pass_run_params(
        config, {'context_length': effective_context}, reasoning_effort, settings)
    context_windows, rescue_retries = get_context_rescue_settings(config.get('generation') or {})
    from three_pass_generate import load_cast, resolve_attribute_prompt
    attribute_variant, attribute_texts = resolve_attribute_prompt(config)
    keep_scope = settings.get('keep_scope') or 'line'
    cast_sha256 = options.get('cast_sha256')
    fingerprint_controls = {
        'on_exhaustion': 'keep', 'context_windows': context_windows,
        'context_rescue_retries': rescue_retries, 'endpoint': llm.get('base_url', 'http://localhost:1234/v1'),
        'attribute_prompt_variant': attribute_variant, 'attribute_prompt_texts': attribute_texts,
        'cast_sha256': cast_sha256, 'keep_scope': keep_scope,
    }
    if saved_receipt:
        plan = get_source_cut_plan(saved_receipt['spec'])
        saved = saved_receipt['spec']
        count_unspaced = get_layout_output_estimate(saved)
    elif legacy_runtime or legacy_layout:
        plan = native_plan
        saved = native_identity if isinstance(native_identity, dict) else {}
        count_unspaced = get_layout_output_estimate(saved)
    else:
        plan, saved = True, None
        count_unspaced = True
    params.quotation_style = get_run_quotation_style(prepared_text, plan, params, saved)
    if legacy_runtime:
        from dataclasses import replace
        narrator = options.get('first_person_narrator')
        # The saved identity is the receipt's, or the native checkpoint's on upgrade.
        saved_identity = saved_receipt['fingerprint'] if saved_receipt is not None else native_identity

        def get_legacy_fingerprint(run_params):
            if run_params.cast_aliases and cast_sha256:
                cast = (_snapshot.cast_parsed if _snapshot is not None and _snapshot.cast_parsed is not None
                        else load_cast(get_run_cast_path()))
            else:
                cast = {}
            identity_params = replace(
                run_params, literal_source_preserving=options.get('literal_source_preserving', False),
                cast_alias_groups=cast.get('alias_groups'))
            identity_params, identity_texts = get_attribution_prompt_params(
                identity_params, attribute_variant, attribute_texts, narrator)
            fingerprint = get_native_three_pass_fingerprint(
                prepared_text, llm.get('model_name'), settings['chunk_size'], identity_params, settings,
                **dict(fingerprint_controls, attribute_prompt_texts=identity_texts,
                       first_person_narrator=narrator, pov_map=options.get('pov_map'),
                       speaker_traits=is_speaker_traits_prompt(attribute_texts)))
            fingerprint.update(get_saved_plan_fields(plan, params=identity_params))
            fingerprint.update(get_output_estimate_fields(count_unspaced, prepared_text))
            fingerprint.update(get_quotation_style_fields(run_params))
            if isinstance(saved_identity, dict):
                fingerprint.update(get_inert_parser_fields(saved_identity, plan, identity_params))
            return fingerprint

        native_fingerprint = get_legacy_fingerprint(params)
        if (saved_receipt is None and isinstance(saved_identity, dict)
                and params.cast_aliases and not has_cast_build_choice(config)):
            old_params = replace(params, cast_aliases=False)
            old_fingerprint = get_legacy_fingerprint(old_params)
            if _recovery_fingerprint_identity(old_fingerprint) == _recovery_fingerprint_identity(saved_identity):
                params, native_fingerprint = old_params, old_fingerprint
                settings = {key: value for key, value in settings.items() if key != 'cast_aliases'}
        # The native checkpoint and any later receipt share the saved
        # encoding after the current settings verify the whole fingerprint.
        if (isinstance(saved_identity, dict)
                and _recovery_fingerprint_identity(native_fingerprint)
                == _recovery_fingerprint_identity(saved_identity)):
            native_fingerprint = dict(native_fingerprint,
                                      settings_sha256=saved_identity['settings_sha256'])
    else:
        native_fingerprint = three_pass_fingerprint(
            prepared_text, llm.get('model_name'), settings['chunk_size'], params,
            attribute_batch_size=settings['attribute_batch_size'],
            attribute_context_chars=settings['attribute_context_chars'],
            instruct_context_chars=settings['instruct_context_chars'],
            pov_map=options.get('pov_map'),
            **fingerprint_controls)
    secondary = get_failover_llm_config(config) or {}
    resolved = three_pass_run_spec.canonical_spec(
        relocate_source_cuts=plan, count_unspaced_scripts=count_unspaced,
        prepared_text=prepared_text, model_name=llm.get('model_name'),
        chunk_size=settings['chunk_size'], params=params, options=options,
        settings=settings, llm_profile=llm,
        fingerprint=native_fingerprint,
        prompts={'segment_system': getattr(params, 'segment_system_prompt', None),
                 'segment_user': getattr(params, 'segment_user_prompt_template', None),
                 'instruct_system': getattr(params, 'instruct_system_prompt', None),
                 'instruct_user': getattr(params, 'instruct_user_prompt_template', None)},
        binding=getattr(params, 'model_binding', None),
        cast_sha256=options.get('cast_sha256'),
        keep_scope=settings.get('keep_scope') or 'line',
        overrides={'reasoning_effort': reasoning_effort,
                   'strip_front_matter': options.get('strip_front_matter'),
                   'literal_source_preserving': options.get('literal_source_preserving')},
        source_path=input_file, source_sha256=captured['source_sha256'],
        book_token=captured['book_token'], run_id=run_id,
        secondary_model=secondary.get('model_name'),
        secondary_endpoint=secondary.get('base_url'),
        provider_request_sha256=three_pass_run_spec.get_provider_request_digest(llm, secondary),
        legacy_runtime=legacy_runtime,
        context_rescue={key: value for key, value in (
            ('context_rescue_windows', context_windows),
            ('context_rescue_retries', rescue_retries),
        ) if value is not None},
        attribution={
            'attribute_batch_size': settings['attribute_batch_size'],
            'attribute_context_chars': settings['attribute_context_chars'],
            'attribute_target_chars': settings['attribute_target_chars'],
            'instruct_target_chars': settings['instruct_target_chars'],
            'instruct_context_chars': settings['instruct_context_chars'],
            'attribute_prompt_variant': attribute_variant,
            'attribute_prompt_texts': attribute_texts,
            'delivery_direction': settings['delivery_direction']})
    spec = resolved['spec']
    if saved_receipt is not None:
        spec.update(get_inert_parser_fields(saved_receipt['spec'], plan, spec['params']))
    return run_spec_receipt.build_receipt(
        book_token=captured['book_token'], source_path=input_file,
        source_sha256=captured['source_sha256'],
        prepared_sha256=hashlib.sha256(prepared_text.encode('utf-8')).hexdigest(),
        options=options, settings={'digest': three_pass_run_spec.spec_digest(spec),
                                   'chunk_size': settings['chunk_size'],
                                   'context_length': llm.get('context_length')},
        fingerprint=resolved['fingerprint'],
        chunk_count=resolved['chunk_count'], run_id=run_id, spec=spec)


def _is_legacy_recovery_shape(checkpoint, manifest, state):
    """Positive historical shape only; modern leftovers never downgrade."""
    fingerprint = checkpoint.get("fingerprint")
    manifest_fingerprint = manifest.get("fingerprint")
    if isinstance(fingerprint, bool) or isinstance(manifest_fingerprint, bool):
        return False
    if fingerprint is not None and not (isinstance(fingerprint, str) and fingerprint):
        return False
    if manifest_fingerprint != fingerprint:
        return False
    if (checkpoint.get("failed") or {}).get("cast_sha256") is not None:
        return False
    if (manifest.get("progress") is not None or manifest.get("telemetry") is not None
            or manifest.get("model_binding") is not None
            or checkpoint.get("model_binding") is not None):
        return False
    return (isinstance(fingerprint, str) and bool(fingerprint)
            or (fingerprint is None and "script_generation_selection" not in state))


def _has_nonfinite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return True
    if isinstance(value, dict):
        return any(_has_nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_nonfinite(item) for item in value)
    return False


def _is_admission_manifest(manifest, receipt):
    """Only the exact, current attempt's admission marker permits a manifest gap."""
    if receipt is None:
        return False
    try:
        return manifest == get_initial_three_pass_artifacts(receipt)[1]
    except (KeyError, TypeError, AttributeError):
        return False


def _has_saved_receipt_identity(state):
    return (run_spec_receipt.STATE_DIGEST in state
            and 'script_generation_base_sha256' in state)


def _get_recovery_attempt_id(state, receipt=None):
    """A cancelled attempt loses worker ownership and retains recovery identity."""
    if 'script_generation_run_id' in state:
        return state['script_generation_run_id']
    revoked_run_id = state.get('script_generation_cancel_requested_run_id')
    if revoked_run_id is not None:
        return revoked_run_id
    # Older cancellations removed both IDs. Book state still binds the
    # receipt, and the starting script identity is removed on publication.
    if (receipt is not None and _has_saved_receipt_identity(state)
            and state[run_spec_receipt.STATE_DIGEST] == receipt['sha256']
            and state.get('script_generation_published_run_id') != receipt.get('run_id')):
        return receipt.get('run_id')
    return None


def _can_retry_pending_checkpoint(checkpoint, state, receipt):
    """Keep a proven saved prefix resumable across cancellation and re-admission."""
    return (receipt is not None and checkpoint['chunks_done'] > 0
            and ('script_generation_run_id' not in state
                 or receipt.get('pending_manifest_recovery') is True))


def _get_interrupted_legacy_cut(checkpoint, state, *, snapshot=None):
    """Identify a proved cut before a pre-receipt worker wrote its first manifest."""
    manifest_exists = (snapshot.manifest_exists if snapshot is not None
                       else os.path.lexists(three_pass_manifest_path(SCRIPT_PATH)))
    if (not isinstance(checkpoint, dict) or checkpoint.get('stage') not in ('segment', 'attribute', 'instruct')
            or not isinstance(checkpoint.get('fingerprint'), dict)
            or manifest_exists
            or not _get_recovery_attempt_id(state)
            or not isinstance(state.get('script_generation_selection'), dict)
            or not isinstance(state.get('script_generation_options'), dict)
            or state.get('script_generation_input_file') != state.get('input_file_path')
            or '_source_scope' in state):
        return None
    _strict_artifact(three_pass_checkpoint_path(SCRIPT_PATH), 'checkpoint.read',
                     **({'snapshot': snapshot} if snapshot is not None else {}))
    _ensure_checkpoint_admission_shape(checkpoint)
    _ensure_current_recovery_selection(state, snapshot=snapshot)
    prepared, verified = _get_verified_recovery_source(
        state, None, legacy_runtime=True, native_checkpoint=checkpoint, snapshot=snapshot)
    if get_run_fingerprint_identity(checkpoint['fingerprint']) != get_run_fingerprint_identity(
            get_receipt_checkpoint_fingerprint(verified)):
        # The worker owns resume with older settings that cannot be reconstructed.
        return None
    try:
        validate_three_pass_checkpoint(checkpoint, verified['chunk_count'])
    except ValueError:
        _refuse_recovery_evidence(field='checkpoint.invalid')
    spec = verified['spec']
    records = _get_admitted_chunk_records(prepared, spec)
    try:
        return get_interrupted_checkpoint_cut(records, checkpoint, get_spec_segment_controls(spec))
    except ValueError:
        _refuse_recovery_evidence(field='checkpoint.segmented.cut')


def _can_upgrade_failed_legacy(checkpoint, manifest, state):
    """Only a native legacy failure with its original worker manifest can migrate."""
    run_id = _get_recovery_attempt_id(state)
    return (isinstance(checkpoint, dict) and isinstance(checkpoint.get('fingerprint'), dict)
            and isinstance(checkpoint.get('failed'), dict) and isinstance(manifest, dict)
            and isinstance(manifest.get('progress'), dict)
            and isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{32}', run_id) is not None
            and manifest.get('run_id') == run_id)


def _get_recovery_provenance(checkpoint, manifest, state, receipt, *, snapshot=None):
    """Verify the checkpoint and identify its manifest under the admitted attempt."""
    run_id = _get_recovery_attempt_id(state, receipt)
    manifest_id = manifest.get('run_id') if manifest is not None else None
    if receipt is None:
        if manifest is not None and 'run_spec_sha256' in manifest:
            _refuse_recovery_identity(field='manifest.run_spec_sha256.legacy', expected=None,
                                      found=manifest['run_spec_sha256'])
        if checkpoint is not None and not is_checkpoint_bound_to_spec(checkpoint, None):
            _refuse_recovery_identity(field='checkpoint.run_spec_sha256.legacy')
        if isinstance(run_id, str) and isinstance(manifest_id, str) and run_id != manifest_id:
            _refuse_recovery_identity(field='manifest.run_id', expected=run_id, found=manifest_id)
        return 'legacy'
    if (run_spec_receipt.STATE_DIGEST in state
            and state[run_spec_receipt.STATE_DIGEST] != receipt['sha256']):
        _refuse_recovery_identity(field='receipt.sha256', expected=state[run_spec_receipt.STATE_DIGEST],
                                  found=receipt['sha256'])

    path = three_pass_manifest_path(SCRIPT_PATH)
    manifest_exists = snapshot.manifest_exists if snapshot is not None else os.path.lexists(path)
    if manifest is None and manifest_exists:
        _refuse_recovery_identity(field='manifest.read')
    if manifest is not None:
        if _strict_artifact(path, 'manifest.read',
                            **({'snapshot': snapshot} if snapshot is not None else {})) != manifest:
            _refuse_recovery_identity(field='manifest.changed')
        if _has_nonfinite(manifest):
            _refuse_recovery_identity(field='manifest.nonfinite')
    if not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', run_id):
        _refuse_recovery_identity(field='run_id.shape', expected=receipt.get('run_id'), found=run_id)
    if run_id != receipt.get('run_id'):
        _refuse_recovery_identity(field='run_id', expected=receipt.get('run_id'), found=run_id)

    pin = receipt.get('prior_manifest_sha256')
    if pin is not None and not _digest_is_sha256(pin):
        _refuse_recovery_identity(field='receipt.prior_manifest_sha256.shape')
    checkpoint_path = three_pass_checkpoint_path(SCRIPT_PATH)
    if checkpoint is None:
        cp_exists = snapshot.checkpoint_exists if snapshot is not None else os.path.lexists(checkpoint_path)
        extra_artifacts = (snapshot.checkpoint_extra_artifacts if snapshot is not None
                           else get_generation_checkpoint_artifacts(checkpoint_path)[1:])
        if (manifest is not None or pin is not None or receipt.get('manifest_at_start') is not None
                or cp_exists or extra_artifacts):
            _refuse_recovery_identity(field='checkpoint.missing')
        return 'pending'
    _strict_artifact(checkpoint_path, 'checkpoint.read',
                     **({'snapshot': snapshot} if snapshot is not None else {}))
    _ensure_checkpoint_admission_shape(checkpoint)
    try:
        expected_fingerprint = get_receipt_checkpoint_fingerprint(receipt)
        bound = is_checkpoint_bound_to_spec(checkpoint, receipt, manifest)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        _refuse_recovery_identity(error, field='receipt.fingerprint')
    if not bound:
        _refuse_recovery_identity(field='checkpoint.run_spec_sha256')
    admitted_identity = get_run_fingerprint_identity(expected_fingerprint)
    checkpoint_identity = get_run_fingerprint_identity(checkpoint.get('fingerprint'))
    if checkpoint_identity != admitted_identity:
        _refuse_recovery_identity(field='fingerprint', expected=admitted_identity,
                                  found=checkpoint_identity)
    if checkpoint.get('stage') not in _FAILED_STAGE_PASSES:
        try:
            validate_three_pass_checkpoint(checkpoint, receipt['chunk_count'])
        except (ValueError, TypeError) as error:
            _refuse_recovery_identity(error, field='checkpoint.invalid')
    if manifest is None or (manifest.get('status') == 'incomplete' and 'progress' not in manifest):
        expected_start = 'marker' if manifest is not None else None
        if pin is not None:
            _refuse_recovery_identity(field='receipt.prior_manifest_sha256', expected=None, found=pin)
        if 'manifest_at_start' in receipt and receipt['manifest_at_start'] != expected_start:
            _refuse_recovery_identity(field='receipt.manifest_at_start',
                                      expected=receipt['manifest_at_start'], found=expected_start)
        if manifest is not None and not _is_admission_manifest(manifest, receipt):
            _refuse_recovery_identity(field='manifest.admission_marker')
        return 'pending'
    if manifest_id == run_id and manifest.get('run_spec_sha256') == receipt['sha256']:
        return 'current'
    if (pin is not None and isinstance(manifest_id, str) and re.fullmatch(r'[0-9a-f]{32}', manifest_id)
            and pin == three_pass_run_spec.spec_digest(manifest)):
        return 'predecessor'
    if manifest_id != run_id:
        _refuse_recovery_identity(field='manifest.run_id', expected=run_id, found=manifest_id)
    _refuse_recovery_identity(field='manifest.run_spec_sha256', expected=receipt['sha256'],
                              found=manifest.get('run_spec_sha256'))


_FAILED_STAGE_PASSES = {
    "segment_failed": "segment",
    "attribute_failed": "attribute",
    "instruct_failed": "instruct",
}


def _ensure_current_recovery_selection(state, *, snapshot=None):
    try:
        if snapshot is not None and snapshot.has_live_selection:
            if snapshot.live_selection_error is not None:
                raise snapshot.live_selection_error
            selection = snapshot.live_selection
        else:
            selection = capture_generation_selection(DATA_DIR, state['input_file_path'])
    except (OSError, ValueError) as error:
        _refuse_recovery_identity(error, field='selection.read')
    if selection != state.get('script_generation_selection'):
        _refuse_recovery_identity(field='selection', expected=state.get('script_generation_selection'),
                                  found=selection)


def _get_verified_recovery_source(state, receipt, *, legacy_runtime=False, native_checkpoint=None,
                                  snapshot=None):
    legacy = receipt is None
    source_path = state.get('input_file_path')
    selection = state.get('script_generation_selection')
    source_sha256 = selection.get('source_sha256') if isinstance(selection, dict) else None
    book_token = selection.get('book_token') if isinstance(selection, dict) else None
    if (not isinstance(source_path, str) or not _digest_is_sha256(source_sha256)
            or not isinstance(book_token, str) or not book_token):
        _refuse_recovery_identity(field='selection.shape')
    options = state.get('script_generation_options')
    if not isinstance(options, dict):
        _refuse_recovery_identity(field='options.shape')
    try:
        if (snapshot is not None and get_prepared_source is _DEFAULT_GET_PREPARED_SOURCE
                and snapshot.source_path == source_path):
            if snapshot.source_error is not None:
                raise snapshot.source_error
            prepared_text, _, _ = get_prepared_source_from_bytes(
                snapshot.source_raw_bytes, snapshot.source_raw_sha256,
                source_path, options.get('strip_front_matter'),
                recovery_proof=get_saved_source_proof(selection, receipt, native_checkpoint),
                expected_source_sha256=source_sha256 if receipt is not None else None)
        else:
            prepared_text, _ = get_prepared_source(
                source_path, options.get('strip_front_matter'), owning_root=DATA_DIR,
                recovery_proof=get_saved_source_proof(selection, receipt, native_checkpoint),
                expected_source_sha256=source_sha256 if receipt is not None else None)
        recomputed = resolve_authoritative_run_spec(
            prepared_text, source_path, options, captured={
                'book_token': book_token, 'source_sha256': source_sha256},
            run_id=_get_recovery_attempt_id(state, receipt), saved_receipt=receipt,
            legacy_layout=legacy, native_plan=get_native_checkpoint_plan(native_checkpoint),
            native_identity=(native_checkpoint or {}).get('fingerprint'),
            legacy_runtime=(legacy_runtime if legacy
                            else receipt['spec'].get('legacy_runtime', False)),
            **({'_snapshot': snapshot}
               if snapshot is not None and resolve_authoritative_run_spec is _DEFAULT_RESOLVE_AUTHORITATIVE_RUN_SPEC
               else {}))
    except (OSError, ValueError, TypeError):
        _refuse_recovery_identity(field='prepared_source.read')
    if not legacy:
        mismatch = run_spec_receipt.get_receipt_mismatch(
            receipt, book_token=book_token, source_path=source_path,
            source_sha256=source_sha256,
            prepared_sha256=hashlib.sha256(prepared_text.encode('utf-8')).hexdigest(),
            options=options, fingerprint=recomputed['fingerprint'],
            chunk_count=recomputed['chunk_count'], spec=recomputed['spec'])
        if mismatch is not None:
            _refuse_recovery_receipt_mismatch(mismatch)
    return prepared_text, recomputed


def ensure_recovery_identity_pair(checkpoint, manifest, state, *, allow_retry_only=False,
                                  snapshot=None):
    """Validate failure evidence and distinguish a pending manifest from manual recovery."""
    for name, value in (('checkpoint', checkpoint), ('manifest', manifest), ('state', state)):
        if _has_nonfinite(value):
            _refuse_recovery_identity(field=name + '.nonfinite')
    _strict_artifact(three_pass_checkpoint_path(SCRIPT_PATH), 'checkpoint.read',
                     **({'snapshot': snapshot} if snapshot is not None else {}))
    receipt = snapshot.receipt if snapshot is not None else _load_recovery_receipt(state)
    provenance = _get_recovery_provenance(checkpoint, manifest, state, receipt, snapshot=snapshot)
    if receipt is None:
        if manifest is None:
            _refuse_recovery_identity(field='manifest.missing')
        if _strict_artifact(three_pass_manifest_path(SCRIPT_PATH), 'manifest.read',
                            **({'snapshot': snapshot} if snapshot is not None else {})) != manifest:
            _refuse_recovery_identity(field='manifest.changed')
    manifest = manifest or {}
    failed = checkpoint.get("failed")
    if not isinstance(failed, dict):
        _refuse_recovery_identity(field='checkpoint.failed')
    expected_pass = _FAILED_STAGE_PASSES.get(checkpoint.get("stage"))
    if expected_pass is None or failed.get("pass") != expected_pass:
        _refuse_recovery_identity(field='checkpoint.failed.pass', expected=expected_pass,
                                  found=failed.get('pass'))
    if manifest.get("failed_pass") not in (None, expected_pass):
        _refuse_recovery_identity(field='manifest.failed_pass', expected=expected_pass,
                                  found=manifest.get('failed_pass'))
    if manifest.get("failed_chunk") not in (None, failed.get("chunk")):
        _refuse_recovery_identity(field='manifest.failed_chunk', expected=failed.get('chunk'),
                                  found=manifest.get('failed_chunk'))
    legacy = receipt is None
    if legacy and not (_is_legacy_recovery_shape(checkpoint, manifest, state)
                       or isinstance(checkpoint.get('fingerprint'), dict)):
        _refuse_recovery_identity(field='checkpoint.fingerprint.legacy_shape')
    prepared_text, recomputed = _get_verified_recovery_source(
        state, receipt, legacy_runtime=isinstance(checkpoint.get('fingerprint'), dict),
        native_checkpoint=checkpoint if legacy else None, snapshot=snapshot)
    fingerprint = recomputed['fingerprint'] if legacy else receipt['fingerprint']
    chunk_count = recomputed['chunk_count'] if legacy else receipt['chunk_count']
    checkpoint_fingerprint = checkpoint.get("fingerprint")
    pending_manifest = provenance == 'pending'
    retry_only = provenance in ('pending', 'predecessor')
    if retry_only:
        if not allow_retry_only:
            _refuse_recovery_identity(field='mode.retry_only')
        if legacy:
            _refuse_recovery_identity(field='mode.retry_only.legacy')
        if not isinstance(checkpoint_fingerprint, dict):
            _refuse_recovery_identity(field='mode.retry_only.fingerprint')
        try:
            validate_three_pass_checkpoint(checkpoint, chunk_count)
        except (OSError, ValueError) as error:
            _refuse_recovery_identity(error, field='checkpoint.invalid')
        _ensure_current_recovery_selection(state, snapshot=snapshot)
    spec = recomputed['spec']
    if isinstance(checkpoint_fingerprint, str) and checkpoint_fingerprint:
        fingerprint = checkpoint_fingerprint
    if isinstance(checkpoint_fingerprint, dict):
        admitted_identity = _recovery_fingerprint_identity(fingerprint)
        checkpoint_identity = _recovery_fingerprint_identity(checkpoint_fingerprint)
        if checkpoint_identity != admitted_identity:
            _refuse_recovery_identity(field='checkpoint.fingerprint', expected=admitted_identity,
                                      found=checkpoint_identity)
    elif checkpoint_fingerprint is not None and not (
            isinstance(checkpoint_fingerprint, str) and checkpoint_fingerprint):
        _refuse_recovery_identity(field='checkpoint.fingerprint.shape')
    if isinstance(fingerprint, dict):
        if (not _digest_is_sha256(fingerprint.get("source_sha256"))
                or not _digest_is_sha256(fingerprint.get("settings_sha256"))
                or not isinstance(fingerprint.get("model_name"), str)
                or not fingerprint["model_name"]):
            _refuse_recovery_identity(field='fingerprint.shape')
        model = fingerprint["model_name"]
        nested_binding = fingerprint.get("model_binding")
        if isinstance(nested_binding, dict) and nested_binding.get("primary_model") != model:
            _refuse_recovery_identity(field='fingerprint.model_binding.primary_model', expected=model,
                                      found=nested_binding.get('primary_model'))
        if isinstance(checkpoint_fingerprint, dict):
            saved_binding = checkpoint_fingerprint.get("model_binding")
            if (saved_binding is not None
                    and (not isinstance(saved_binding, dict)
                         or saved_binding.get("primary_model") != model)):
                _refuse_recovery_identity(
                    field='checkpoint.fingerprint.model_binding.primary_model', expected=model,
                    found=(saved_binding.get('primary_model') if isinstance(saved_binding, dict)
                           else saved_binding))
        binding = checkpoint.get("model_binding")
        if binding is not None and (
                not isinstance(binding, dict) or binding.get("primary_model") != model
                or binding.get("failover_model") != spec.get('secondary_model')):
            _refuse_recovery_identity(
                field='checkpoint.model_binding',
                expected={'primary_model': model, 'failover_model': spec.get('secondary_model')},
                found=({'primary_model': binding.get('primary_model'),
                        'failover_model': binding.get('failover_model')}
                       if isinstance(binding, dict) else binding))
        telemetry = manifest.get("telemetry")
        if isinstance(telemetry, dict) and telemetry.get("model_name") not in (None, model):
            _refuse_recovery_identity(field='manifest.telemetry.model_name', expected=model,
                                      found=telemetry.get('model_name'))
        if manifest.get("primary_model") not in (None, model):
            _refuse_recovery_identity(field='manifest.primary_model', expected=model,
                                      found=manifest.get('primary_model'))
        failed_cast = failed.get("cast_sha256")
        if failed_cast is not None and not _digest_is_sha256(failed_cast):
            _refuse_recovery_identity(field='checkpoint.failed.cast_sha256.shape')
        cast = telemetry.get("cast") if isinstance(telemetry, dict) else None
        if cast is not None and not isinstance(cast, dict):
            _refuse_recovery_identity(field='manifest.telemetry.cast')
        manifest_cast = cast.get("sha256") if isinstance(cast, dict) else None
        if manifest_cast is not None and not _digest_is_sha256(manifest_cast):
            _refuse_recovery_identity(field='manifest.telemetry.cast.sha256')
        if expected_pass == "attribute" and not pending_manifest:
            if (failed_cast is None) != (manifest_cast is None) or (
                    failed_cast is not None and failed_cast != manifest_cast):
                _refuse_recovery_identity(field='checkpoint.failed.cast_sha256', expected=manifest_cast,
                                          found=failed_cast)
            if failed_cast is None:
                unbound_cast = (
                    snapshot.unbound_cast_sha256
                    if snapshot is not None and get_file_sha256 is _DEFAULT_GET_FILE_SHA256
                    else get_file_sha256(get_run_cast_path())
                )
                if unbound_cast is not None:
                    _refuse_recovery_identity(field='cast.unbound', expected=None, found=unbound_cast)
    progress = manifest.get("progress")
    if not pending_manifest and (isinstance(checkpoint_fingerprint, dict) or progress is not None):
        if (not isinstance(progress, dict) or progress.get("chunks_total") != chunk_count
                or progress.get("chunks_attempted") != checkpoint.get("chunks_done")):
            _refuse_recovery_identity(
                field='manifest.progress',
                expected={'chunks_total': chunk_count, 'chunks_attempted': checkpoint.get('chunks_done')},
                found=({'chunks_total': progress.get('chunks_total'),
                        'chunks_attempted': progress.get('chunks_attempted')}
                       if isinstance(progress, dict) else progress))

    manifest_fingerprint = manifest.get("fingerprint")
    if isinstance(manifest_fingerprint, dict):
        admitted_identity = _recovery_fingerprint_identity(fingerprint)
        manifest_identity = _recovery_fingerprint_identity(manifest_fingerprint)
        if manifest_identity != admitted_identity:
            _refuse_recovery_identity(field='manifest.fingerprint', expected=admitted_identity,
                                      found=manifest_identity)
    recovered = manifest.get("recovered_units")
    if recovered is not None and (not isinstance(recovered, list)
                                  or any(not isinstance(row, dict) or not row
                                         for row in recovered)):
        _refuse_recovery_identity(field='manifest.recovered_units')
    if "attempts" in failed and (not isinstance(failed["attempts"], list)
                                 or any(not isinstance(row, dict) for row in failed["attempts"])):
        _refuse_recovery_evidence(field='checkpoint.failed.attempts')

    admitted_records = None
    source_cut = None
    if isinstance(checkpoint.get("fingerprint"), dict):
        # The failed unit must be derived from the admitted source and cursor, not
        # from editable text in the checkpoint. The worker's own chunker is the
        # authority for both the cursor and the exact pass-1 chunk text.
        spec = recomputed['spec']
        segmented = checkpoint.get('segmented')
        named = checkpoint.get('named') or []
        annotated = checkpoint.get('annotated') or []
        admitted_records = _get_admitted_chunk_records(prepared_text, spec)
        admitted_chunks = [record['text'] for record in admitted_records]
        source_cut = _get_verified_checkpoint_cut(checkpoint, admitted_records, spec, legacy=legacy)
        if expected_pass == 'segment':
            chunk = failed.get('chunk')
            if type(chunk) is not int or not 1 <= chunk <= chunk_count:
                _refuse_recovery_evidence(field='checkpoint.failed.chunk.range')
            if chunk != checkpoint.get('chunks_done', 0) + 1:
                _refuse_recovery_evidence(field='checkpoint.failed.chunk',
                                          expected=checkpoint.get('chunks_done', 0) + 1, found=chunk)
            if failed.get('source') != admitted_chunks[chunk - 1]:
                _refuse_recovery_evidence(field='checkpoint.failed.source',
                                          expected=admitted_chunks[chunk - 1], found=failed.get('source'))
            try:
                changed = is_model_system_allowed(failed) != is_model_system_allowed(spec['params'])
            except ValueError as error:
                _refuse_recovery_evidence(error, field='checkpoint.failed.model_system.type')
            if changed:
                _refuse_recovery_evidence(field='checkpoint.failed.model_system')
            if not legacy and any(
                    failed.get(key, True) is not spec['params'][key]
                    for key in ('quoted_must_be_spoken', 'unquoted_must_be_narrator')):
                controls = ('quoted_must_be_spoken', 'unquoted_must_be_narrator')
                _refuse_recovery_evidence(field='checkpoint.failed.quote_controls',
                                          expected={key: spec['params'][key] for key in controls},
                                          found={key: failed.get(key, True) for key in controls})
        else:
            entries = failed.get('entries')
            indices = failed.get('indices')
            if (not isinstance(segmented, list) or not isinstance(entries, list)
                    or not isinstance(indices, list) or len(indices) != len(entries)):
                _refuse_recovery_evidence(field='checkpoint.failed.shape')
            for index, entry in zip(indices, entries):
                if (type(index) is not int or not 0 <= index < len(segmented)
                        or not isinstance(entry, dict)):
                    _refuse_recovery_evidence(field='checkpoint.failed.indices.range')
                retained = segmented[index]
                if (not isinstance(retained, dict) or retained.get('text') != entry.get('text')
                        or (expected_pass == 'attribute'
                            and retained.get('type') != entry.get('type'))):
                    _refuse_recovery_evidence(field='checkpoint.failed.entries')
            if not isinstance(named, list) or len(named) != len(segmented):
                _refuse_recovery_evidence(field='checkpoint.named.length')
            if expected_pass == 'instruct':
                if not isinstance(annotated, list) or len(annotated) > len(named):
                    _refuse_recovery_evidence(field='checkpoint.annotated')
                # The segmented range check covers named too after the length check.
                for position, index in enumerate(indices):
                    retained = named[index]
                    frozen_entry = entries[position]
                    if retained is not None and (
                            not isinstance(retained, dict)
                            or retained.get('speaker') != frozen_entry.get('speaker')
                            or retained.get('text') != frozen_entry.get('text')):
                        _refuse_recovery_evidence(field='checkpoint.named')


        # The admitted cast is part of run identity. A replaced cast file cannot
        # silently change the roster a recovered batch is validated against.
        admitted_cast = spec.get('cast_sha256')
        if (failed.get('cast_sha256') is not None
                and failed.get('cast_sha256') != admitted_cast):
            _refuse_recovery_identity(field='spec.cast_sha256', expected=admitted_cast,
                                      found=failed.get('cast_sha256'))
        cast_path = get_run_cast_path()
        live_cast = (
            snapshot.regular_cast_sha256
            if snapshot is not None and _get_regular_file_sha256 is _DEFAULT_GET_REGULAR_FILE_SHA256
            else _get_regular_file_sha256(cast_path)
        )
        if live_cast != admitted_cast:
            _refuse_recovery_identity(field='cast', expected=admitted_cast, found=live_cast)

        # Manifest settlement: every representation of committed progress must
        # agree with the checkpoint that is about to be advanced.
        if isinstance(progress, dict):
            expected_counts = {
                'segmented_entries': len(segmented or []),
                'attributed_entries': sum(isinstance(row, dict) for row in named),
                'instructed_entries': sum(isinstance(row, dict) for row in annotated),
            }
            for key, actual in expected_counts.items():
                if key in progress and progress[key] != actual:
                    _refuse_recovery_identity(field='manifest.progress.' + key, expected=actual,
                                              found=progress[key])
            if ('chunks_completed' in progress
                    and (type(progress['chunks_completed']) is not int
                         or progress['chunks_completed'] != checkpoint.get('chunks_done'))):
                _refuse_recovery_identity(field='manifest.progress.chunks_completed',
                                          expected=checkpoint.get('chunks_done'),
                                          found=progress['chunks_completed'])
            chunks = manifest.get('chunks')
            resolutions = checkpoint.get('resolutions') or []
            is_unlabelled = is_missing_resolutions(checkpoint)
            if is_unlabelled:
                # The quote marks still settle some labels; None marks a label
                # that nothing left can prove (#3645).
                resolutions = get_step1_quote_resolutions(
                    admitted_chunks, get_spec_segment_controls(spec), checkpoint['chunks_done'])
                resolutions += ['fail'] if expected_pass == 'segment' else []
            if isinstance(chunks, list):
                if not isinstance(resolutions, list) or len(chunks) != len(resolutions) or any(
                        not isinstance(row, dict) or (
                            row.get('resolution') != value
                            and row.get('resolution') != 'pending'
                            and not (is_unlabelled and value is None))
                        for row, value in zip(chunks, resolutions)):
                    _refuse_recovery_identity(field='manifest.chunks')
    return fingerprint, chunk_count, retry_only, admitted_records, source_cut, spec


def ensure_pass2_evidence_shape(frozen, entries):
    """No malformed saved row may reach the attribution gate as an AttributeError."""
    if (not isinstance(frozen, list) or not frozen
            or any(not isinstance(row, dict) or row.get("type") not in ("SPOKEN", "NARRATOR")
                   or not isinstance(row.get("text"), str) or not row["text"] for row in frozen)
            or not isinstance(entries, list) or len(entries) != len(frozen)
            or any(not isinstance(row, dict) or type(row.get("n")) is not int
                   or not isinstance(row.get("speaker"), str) for row in entries)):
        _refuse_recovery_evidence(field='entries.evidence')


def ensure_recovery_selection_unchanged(admission_selection=None):
    """Compare the saved selection with the one captured at initial admission.

    Re-capturing at the write boundary would let an out-of-band generation
    change replace both the book generation and the saved selection together.
    A genuine legacy run has no selection at either point.
    """
    state = get_recovery_state()
    saved = state.get("script_generation_selection")
    if admission_selection is None:
        if saved is None:
            return
        try:
            admission_selection = capture_generation_selection(
                DATA_DIR, state.get("input_file_path"))
        except (OSError, ValueError):
            _refuse_recovery_identity(field='selection.read')
    if saved != admission_selection:
        record_recovery_refusal('selection', 'selection', saved, admission_selection)
        raise AppError(409, 'The source or book selection changed since this recovery started; the checkpoint was preserved.',
                       key='safety.generation.recovery_selection_changed')


def get_pass2_recovery_source(checkpoint):
    """Recover the full prepared source the live pass-2 gate read.

    A fingerprinted checkpoint proves its source by the prepared-text digest in
    its fingerprint. Rebuild that text through the run's own admitted source and
    saved preparation options; the digest passed to get_prepared_source is the
    RAW upload hash from the run's selection, not the prepared hash, so the
    prepared digest is compared separately. Any mismatch, malformed evidence or
    unsafe source is a stable 409 - never a silent downgrade. Only a checkpoint
    with no fingerprint source digest uses the older segmented-slice evidence.
    """
    fingerprint = checkpoint.get("fingerprint")
    if isinstance(fingerprint, dict) and "source_sha256" in fingerprint:
        expected = fingerprint["source_sha256"]
        if not _digest_is_sha256(expected):
            _refuse_recovery_proof(field='fingerprint.source_sha256')
        try:
            state = get_recovery_state()
            path, strip_front_matter = get_source_preparation(state)
            raw = None
            if "script_generation_selection" in state:
                selection = state["script_generation_selection"]
                raw = selection.get("source_sha256") if isinstance(selection, dict) else None
                if (not _digest_is_sha256(raw)
                        or selection.get("source_path") != path
                        or not isinstance(selection.get("book_token"), str)
                        or not selection["book_token"]):
                    raise ValueError('incomplete run selection')
            receipt = _load_recovery_receipt(state) if raw is not None else None
            if receipt is not None and (receipt.get('source_sha256') != raw
                                        or receipt.get('prepared_text_sha256') != expected):
                raise ValueError('source proof differs from the admitted run')
            prepared, _report = get_prepared_source(
                path, strip_front_matter, report=lambda message: None,
                owning_root=DATA_DIR,
                recovery_proof=get_saved_source_proof(state.get('script_generation_selection'), receipt, checkpoint),
                **({'expected_source_sha256': raw} if raw is not None else {}))
            actual = hashlib.sha256(prepared.encode('utf-8')).hexdigest()
        except (ValueError, OSError, UnicodeError, RecursionError, TypeError):
            _refuse_recovery_proof(field='prepared_source.read')
        if actual != expected:
            _refuse_recovery_proof(field='prepared_source', expected=expected, found=actual)
        return prepared
    failed = checkpoint["failed"]
    segmented = checkpoint.get("segmented")
    indices = failed.get("indices")
    texts = []
    if (isinstance(indices, list) and indices and isinstance(segmented, list)
            and all(type(i) is int and 0 <= i < len(segmented)
                    and isinstance(segmented[i], dict)
                    and isinstance(segmented[i].get("text"), str)
                    and segmented[i]["text"] for i in indices)):
        texts = [segmented[i]["text"] for i in indices]
    else:
        entries = failed.get("entries")
        if (isinstance(entries, list) and entries
                and all(isinstance(entry, dict)
                        and isinstance(entry.get("text"), str)
                        and entry["text"] for entry in entries)):
            texts = [entry["text"] for entry in entries]
    if not texts:
        _refuse_recovery_proof(field='checkpoint.failed.entries.text')
    return "\n".join(texts)


def get_pass2_recovery_destination(checkpoint, frozen, cast=None):
    """The unique, in-range saved rows this batch may replace, checked before
    any failed evidence is retired. A missing `indices` key is the one explicit
    legacy shape: an all-empty named prefix maps consecutively from zero. A
    present but partial, duplicated, boolean or out-of-range index is refused.
    Where segmentation is present every destination must be covered by it and
    retain the frozen text/type; a truncated or altered segmentation cannot make
    those checks fall away. An occupied row is refused unless it is exactly the
    writer's deterministic prefill for that entry.
    """
    failed = checkpoint["failed"]
    named = checkpoint.get("named")
    has_segmented = "segmented" in checkpoint
    segmented = checkpoint.get("segmented")
    if not isinstance(named, list) or (has_segmented and not isinstance(segmented, list)):
        _refuse_recovery_destination(field='checkpoint.named.shape')
    if "indices" in failed:
        indices = failed["indices"]
        if (not isinstance(indices, list) or len(indices) != len(frozen)
                or any(type(i) is not int or not 0 <= i < len(named) for i in indices)
                or len(set(indices)) != len(indices)):
            _refuse_recovery_destination(field='checkpoint.failed.indices.destination')
        destinations = list(indices)
    else:
        # The only shape supported without saved indices is a genuinely old
        # run: no prepared-source proof, no segmentation to prove rows against,
        # and an all-empty destination prefix. A fingerprinted or damaged
        # checkpoint cannot fall into it by simply losing its indices.
        fingerprint = checkpoint.get("fingerprint")
        if ((isinstance(fingerprint, dict) and "source_sha256" in fingerprint)
                or named and (len(named) != len(frozen)
                              or any(row is not None for row in named))):
            _refuse_recovery_destination(field='checkpoint.failed.indices.missing')
        destinations = list(range(len(frozen)))
    for index, entry in zip(destinations, frozen):
        retained = None
        if has_segmented:
            if not 0 <= index < len(segmented):
                _refuse_recovery_destination(field='checkpoint.segmented.range')
            retained = segmented[index]
            if (not isinstance(retained, dict)
                    or retained.get("text") != entry.get("text")
                    or retained.get("type") != entry.get("type")):
                _refuse_recovery_destination(field='checkpoint.segmented.row')
        occupied = named[index] if index < len(named) else None
        if occupied is not None:
            allowed = (get_deterministic_named_entry(retained, cast)
                       if has_segmented else None)
            if occupied != allowed:
                _refuse_recovery_destination(field='checkpoint.named.occupied')
    return destinations


def get_pass2_recovery_preceding_entries(checkpoint, frozen):
    """The saved script row before each failed row, as the live gate read it.

    None when the checkpoint does not place every failed row once. The
    destination check then decides whether that shape is a supported old
    checkpoint. A checkpoint with no saved fingerprint gets here before its
    rows are checked, so a damaged row is refused.
    """
    segmented, indices = checkpoint.get("segmented"), checkpoint["failed"].get("indices")
    if (not isinstance(segmented, list) or not isinstance(indices, list) or len(indices) != len(frozen)
            or any(type(i) is not int or not 0 <= i < len(segmented) for i in indices)
            or len(set(indices)) != len(indices)):
        return None
    preceding = get_preceding_entries(segmented, indices)
    if any(index and not (isinstance(row, dict) and isinstance(row.get("type"), str)
                          and isinstance(row.get("text"), str))
           for index, row in zip(indices, preceding, strict=True)):
        _refuse_recovery_evidence(field='checkpoint.segmented.preceding')
    return preceding


def get_pass2_recovery_evidence(checkpoint):
    """The live gate's source and cast inputs, recovered from the failed run.

    The roster is established identity evidence, but only the cast the writer
    bound to this failed batch supplies names/aliases that bypass the source
    check. Current state alone is not run evidence: a missing, stale or replaced
    cast never confers an exemption, and an unproven legacy cast cannot either.
    """
    failed = checkpoint["failed"]
    raw_roster = failed.get("roster") or []
    if not isinstance(raw_roster, list) or any(not isinstance(name, str) for name in raw_roster):
        _refuse_recovery_evidence(field='checkpoint.failed.roster.type')
    roster = [name for name in raw_roster if name]
    cast = None
    expected = failed.get("cast_sha256")
    cast_path = get_run_cast_path()
    if _digest_is_sha256(expected) and expected == _get_regular_file_sha256(cast_path):
        try:
            from three_pass_generate import load_cast
            parsed = load_cast(cast_path)
        except (OSError, ValueError, UnicodeError):
            parsed = None
        # Bind the parsed aliases to the bytes actually read; a replacement
        # between the hash and the reread cannot confer an exemption.
        if parsed is not None and parsed.get("sha256") == expected:
            cast = parsed
    return {"source_text": get_pass2_recovery_source(checkpoint),
            "known_names": set((cast or {}).get("known_names") or ()),
            "established_names": roster,
            "speaker_aliases": dict((cast or {}).get("alias_to_name") or {}),
            "cast": cast}


def apply_manual_recovery(entries, resolution, expected_checkpoint_token=None,
                          *, pass_fallback=False, admission_selection=None,
                          admission_snapshot=None):
    """Accept hand-supplied output for the failed unit through the SAME gate
    the pass uses - pass 1: a [{type, text}] segmentation of the chunk;
    pass 2: [{n, speaker}] for the batch - and advance the checkpoint past it
    so Retry resumes at the next unit. Returns the gate report on refusal
    (caller -> 422). `pass_fallback` marks the Skip route's fallback rows:
    direction-less default-instruct rows, which are validated and stored in
    off mode even for a directed run (an injected row always uses the failed
    run's direction), and a pass-1 split at the quote marks, which this
    function builds itself (`entries` is None) and refuses when the quote
    decision cannot vouch for it (#2700)."""
    with ensure_book_state(DATA_DIR), file_lock(three_pass_checkpoint_path(SCRIPT_PATH)):
        if get_fenced_recovery_status(DATA_DIR) is not None:
            _refuse_cast_invalidated_recovery()
        if is_task_running("script", process_state):
            raise HTTPException(status_code=409, detail="Script generation is running.")
        checkpoint = _load_failed_checkpoint(locked=True)
        if checkpoint is None:
            raise HTTPException(status_code=409,
                                detail="No failed generation unit is waiting for recovery.")
        if (expected_checkpoint_token is not None
                and get_script_recovery_token(checkpoint) != expected_checkpoint_token):
            raise HTTPException(status_code=409,
                                detail="The failed generation unit changed; reload recovery before applying a decision.")
        manifest = get_script_recovery_manifest()
        if manifest is None:
            raise AppError(409, 'Recovery manifest changed; reload recovery.',
                           key='safety.generation.recovery_manifest_changed')
        fingerprint, chunk_count, _, admitted_records, source_cut, spec = ensure_recovery_identity_pair(
            checkpoint, manifest, get_recovery_state())
        ensure_recovery_selection_unchanged(admission_selection)
        if admitted_records and is_missing_resolutions(checkpoint):
            # The next check reads a label for every completed chunk (#3645).
            checkpoint["resolutions"] = get_missing_resolutions(get_step1_quote_resolutions(
                [record["text"] for record in admitted_records], get_spec_segment_controls(spec),
                checkpoint["chunks_done"]))
        failed = checkpoint["failed"]
        if source_cut is not None and failed.get("pass") != "segment":
            return {"accepted": False, "report": {"passed": False, "findings": [source_cut]}}
        if failed.get("pass") == "attribute":
            frozen = failed.get("entries") or []
            ensure_pass2_evidence_shape(frozen, entries)
            evidence = get_pass2_recovery_evidence(checkpoint)
            report = validate_attribution(
                frozen, entries, evidence["source_text"],
                known_names=evidence["known_names"],
                established_names=evidence["established_names"],
                speaker_aliases=evidence["speaker_aliases"],
                preceding_entries=get_pass2_recovery_preceding_entries(checkpoint, frozen))
            if not report.get("passed"):
                return {"accepted": False, "report": report}
            destinations = get_pass2_recovery_destination(checkpoint, frozen, cast=evidence["cast"])
            ordered = index_head_check(frozen, entries)[2]
            bound = get_named_from_answer(frozen, ordered, cast=evidence["cast"],
                                          speaker_traits=False)
            bound = stabilize_speaker_identities(
                bound, established_speakers=evidence["established_names"])["entries"]
            segmented = checkpoint.get("segmented")
            if isinstance(segmented, list):
                for position, index in enumerate(destinations):
                    if 0 <= index < len(segmented) and isinstance(segmented[index], dict):
                        deterministic = get_deterministic_named_entry(
                            segmented[index], evidence["cast"])
                        if deterministic is not None:
                            bound[position] = deterministic
            named = list(checkpoint.get("named") or [])
            for index, entry in zip(destinations, bound, strict=True):
                while len(named) <= index:
                    named.append(None)
                named[index] = entry
            checkpoint["named"] = named
            if not pass_fallback:
                checkpoint["turn_slip"] = get_record_with_hand_rows(checkpoint.get("turn_slip"), destinations)
                saved_memory = checkpoint.get("pass2_memory")
                if (isinstance(saved_memory, dict) and destinations
                        and any(row.get("type") == "SPOKEN" for row in frozen)):
                    checkpoint["pass2_memory"] = {
                        "indices": list(destinations),
                        "summary": saved_memory.get("summary") if isinstance(saved_memory.get("summary"), str) else "",
                    }
            checkpoint["stage"] = "attribute"
            ensure_recovered_checkpoint_shape(checkpoint, fingerprint, chunk_count)
            unit = {"batch_indices": destinations}
        elif failed.get("pass") == "instruct":
            frozen = failed.get("entries") or []
            direction = "off" if pass_fallback else failed.get("delivery_direction", "off")
            report = validate_instruct(frozen, entries, delivery_direction=direction)
            if not report.get("passed"):
                return {"accepted": False, "report": report}
            by_n = {int(e["n"]): e for e in entries}
            annotated = list(checkpoint.get("annotated") or [])
            named = checkpoint.get("named") or []
            for position, index in enumerate(failed.get("indices") or []):
                while len(annotated) <= index:
                    annotated.append(None)
                base = named[index] if index < len(named) and isinstance(named[index], dict) else frozen[position]
                annotated[index] = get_directed_entry(base, by_n[position], direction)
            checkpoint["annotated"] = annotated
            if not pass_fallback:
                checkpoint["turn_slip"] = get_record_with_hand_rows(
                    checkpoint.get("turn_slip"), failed.get("indices") or ())
            checkpoint["stage"] = "instruct"
            unit = {"batch_indices": failed.get("indices") or []}
        else:
            if admitted_records is None and failed.get("chunk") != 1:
                # A checkpoint saved before admitted_records existed cannot say
                # whether this chunk opens inside a quotation. Read alone, the
                # marks can turn speech into narration, so neither Skip nor a
                # paste is checked against a guessed depth (#2713, #2776).
                raise AppError(409, 'This older checkpoint does not record whether this chunk starts '
                                    'inside a quotation, so a skipped or pasted split cannot be checked. '
                                    'Use Start over to generate the script again. The checkpoint was preserved.',
                               key='safety.generation.recovery_quote_depth_unknown')
            chunk_analysis = marks = None
            segment_controls = get_spec_segment_controls(spec)
            # Older workers could save the failed unit's quote controls without a
            # receipt; keep them, as the failed unit's own gate did.
            segment_controls["quoted_must_be_spoken"] = failed.get("quoted_must_be_spoken", True)
            segment_controls["unquoted_must_be_narrator"] = failed.get("unquoted_must_be_narrator", True)
            policy = segment_controls["auto_quote_roles"]
            bracket_roles = get_bracket_roles(segment_controls.get("bracket_roles"))
            model_system = is_model_system_allowed(segment_controls)
            unmarked_skip = False
            if admitted_records:
                analyses = iter_chunk_quote_analyses(
                    [record["text"] for record in admitted_records], auto_quote_roles=policy or False,
                    bracket_roles=bracket_roles, style=segment_controls[QUOTATION_STYLE_KEY])
                chunk_analysis = next(item for number, item in enumerate(analyses, 1) if number == failed["chunk"])
            if pass_fallback:
                # Skip saves the marks' own split using the full saved or
                # book-aware chunk_analysis whenever available (#4773), falling
                # back to standalone analysis only when no analysis exists (#2700).
                from sieg_chunk_analysis import as_chunk_analysis
                marks = as_chunk_analysis(chunk_analysis if chunk_analysis is not None else analyze_outer_quote_regions(failed["source"]))
                entries = [{"type": r["type"], "text": r["text"].strip(),
                            **({"source_label": r["source_label"]} if r.get("source_label") else {})}
                           for r in get_settled_marks_regions(failed["source"], marks) if r.get("text", "").strip()]
                if marks.marks:
                    entries = respell_marks(entries, failed["source"])
                # Skip itself authorizes one intact row for unmarked text
                # (#3267). Never replace a split or a partially answered unit.
                if (not marks.regions and not marks.initial_depth and not failed.get("entries")
                        and (failed["chunk"] > 1 or not checkpoint.get("segmented"))
                        and not is_marks_split_unvouched(marks)
                        and _is_unmarked_skip_source(failed["source"])):
                    entries = [{"type": "NARRATOR", "text": failed["source"]}]
                    unmarked_skip = True
            else:
                # Never trust caller-supplied source_label metadata on manual saves (#4328).
                if isinstance(entries, list):
                    entries = [{k: v for k, v in e.items() if k != "source_label"}
                               if isinstance(e, dict) else e for e in entries]
                # Persist the divider spelling that the shared Step 1 gate checks.
                _, _, divider_analysis = get_marks_reading(failed["source"], entries, chunk_analysis)
                entries = get_divider_reconciled_rows(
                    failed["source"], entries, divider_analysis,
                    unquoted_must_be_narrator=segment_controls["unquoted_must_be_narrator"])
            # The gate still reads the run's bracket choice (#2808). Only
            # Skip's intact narration row bypasses the later role rewrite.
            system_analysis = chunk_analysis
            if model_system and isinstance(entries, list):
                system_analysis = get_system_quote_analysis(
                    failed["source"], entries, chunk_analysis or analyze_outer_quote_regions(
                        failed["source"], auto_quote_roles=policy or False), auto_quote_roles=policy or False)
            paragraph_view = next(iter(get_system_mask_views(system_analysis)), None)
            bracket_paragraphs = (get_bracket_paragraphs(
                failed["source"], paragraph_view or analyze_outer_quote_regions(failed["source"]), bracket_roles)
                if bracket_roles and isinstance(entries, list) else [])
            # One gate for paste and recovery (Rule 15): the run's own controls,
            # including literal source preservation, bracket roles, the SYSTEM
            # readings and lexical quote classification. A dropped run of words
            # (#1921) triggers retries during generation; recovery refuses those
            # rows too (#3250), so a paste must pass the same gate the next
            # recovery check applies. The gate report is returned so the user
            # can fix the paste on the same page. An older checkpoint without
            # admitted records keeps its analysis-free quote gate.
            gate_analysis = chunk_analysis
            gate_controls = segment_controls
            if gate_analysis is None:
                if model_system:
                    gate_analysis = system_analysis
                elif segment_controls.get("segmentation") == "lexical":
                    gate_analysis = analyze_outer_quote_regions(
                        failed["source"], auto_quote_roles=policy or False)
                else:
                    gate_controls = dict(segment_controls, auto_quote_roles=False)
            report = get_segment_chunk_quality(
                failed["source"], entries, gate_analysis, gate_controls, source_cut=source_cut)
            if not is_segment_quality_accepted(report):
                return {"accepted": False, "report": report}
            if pass_fallback and (is_marks_split_unvouched(marks) or is_speech_end_doubtful(marks) or has_voiced_label(marks)):
                # Skip may not guess where the quote decision abstains, with
                # or without the quote controls (#2700).
                return {"accepted": False, "report": {"passed": False, "findings": [{
                    "code": "unvouched_quote_split", "entry_number": 1,
                    "message": "The quote marks do not settle which text is speech."}]}}
            rows = [{"type": e["type"], "text": e["text"],
                     **({"source_label": e["source_label"]} if pass_fallback and e.get("source_label") else {})}
                    for e in entries]
            if bracket_paragraphs and not unmarked_skip:
                rows, _ = get_bracket_role_rows(
                    failed["source"], rows, bracket_paragraphs, origin="marks" if pass_fallback else "paste")
            if model_system:
                rows = get_model_system_rows(rows)
            checkpoint["segmented"] = list(checkpoint.get("segmented") or []) + rows
            checkpoint["chunks_done"] = int(failed["chunk"])
            if isinstance(checkpoint.get("segment_chunk_counts"), list):
                chunk_counts = list(checkpoint["segment_chunk_counts"])
                if len(chunk_counts) >= failed["chunk"]:
                    chunk_counts[failed["chunk"] - 1] = len(rows)
                else:
                    chunk_counts.append(len(rows))
                checkpoint["segment_chunk_counts"] = chunk_counts
            chunk_version = (get_step1_reading_version(chunk_analysis)
                             if chunk_analysis is not None else STEP1_READING_CURRENT)
            updated_reading = update_step1_reading(
                checkpoint.get("step1_reading"), failed["chunk"] - 1, chunk_version)
            if updated_reading is not None:
                checkpoint["step1_reading"] = updated_reading
            else:
                checkpoint.pop("step1_reading", None)
            resolutions = list(checkpoint.get("resolutions") or [])
            if len(resolutions) >= failed["chunk"]:
                resolutions[failed["chunk"] - 1] = resolution
            else:
                resolutions.append(resolution)
            checkpoint["resolutions"] = resolutions
            checkpoint["stage"] = "segment"
            unit = {"chunk": failed["chunk"]}
        checkpoint["failed"] = None
        manifest_path = three_pass_manifest_path(SCRIPT_PATH)
        manifest["status"] = "incomplete"
        manifest.pop("failed_chunk", None)
        manifest.pop("failed_pass", None)
        progress = manifest.get("progress")
        if isinstance(progress, dict):
            progress["segmented_entries"] = len(checkpoint.get("segmented") or [])
            progress["attributed_entries"] = sum(
                isinstance(row, dict) for row in checkpoint.get("named") or [])
            progress["instructed_entries"] = sum(
                isinstance(row, dict) for row in checkpoint.get("annotated") or [])
            progress["chunks_attempted"] = checkpoint["chunks_done"]
            progress["chunks_completed"] = checkpoint["chunks_done"]
            resolutions_now = checkpoint.get("resolutions") or []
            chunks_now = manifest.get("chunks")
            if isinstance(chunks_now, list):
                for position, resolution_value in enumerate(resolutions_now, start=1):
                    if position <= len(chunks_now) and isinstance(chunks_now[position - 1], dict):
                        chunks_now[position - 1]["resolution"] = resolution_value
            try:
                if admitted_records is not None:
                    admitted_chunks = [record['text'] for record in admitted_records]
                else:
                    live_state = get_recovery_state()
                    source_path_now, strip_now = get_source_preparation(live_state)
                    prepared_now, _ = get_prepared_source(
                        source_path_now, strip_now, owning_root=DATA_DIR)
                    admitted_chunks = _admitted_chunk_texts(prepared_now)
                progress['source_words_completed'] = sum(
                    len(admitted_chunks[index].split())
                    for index, resolution_value in enumerate(resolutions_now)
                    if resolution_value != 'fail' and index < len(admitted_chunks))
            except (OSError, ValueError, TypeError, RecursionError):
                pass
        manifest["recovered_units"] = (manifest.get("recovered_units") or []) + [
            {**unit, "pass": failed.get("pass"), "resolution": resolution}]
        replacements = {
            os.path.relpath(path, DATA_DIR): json.dumps(value, ensure_ascii=False,
                                                       indent=2, allow_nan=False).encode("utf-8")
            for path, value in ((three_pass_checkpoint_path(SCRIPT_PATH), checkpoint),
                                (manifest_path, manifest))}
        removals = [os.path.relpath(path, DATA_DIR) for path in
                    get_generation_checkpoint_artifacts(three_pass_checkpoint_path(SCRIPT_PATH))[1:]]
        ensure_recovery_selection_unchanged(admission_selection)
        if admission_selection is not None:
            live_state = get_recovery_state()
            try:
                live_selection = capture_generation_selection(
                    DATA_DIR, live_state.get("input_file_path"))
            except (OSError, ValueError):
                _refuse_recovery_identity(field='selection.read')
            if live_selection != admission_selection:
                _refuse_recovery_identity(field='selection', expected=admission_selection,
                                          found=live_selection)
        apply_book_state_locked(DATA_DIR, replacements, removals,
                                before_replace=_recovery_boundary_guard(admission_snapshot))
    return {"accepted": True, **unit, "chunks_done": checkpoint["chunks_done"],
            "resolution": resolution}


_DEFAULT_GET_FENCED_RECOVERY_STATUS = get_fenced_recovery_status
_DEFAULT_GET_SCRIPT_RECOVERY_MANIFEST = get_script_recovery_manifest
_DEFAULT_GET_CURRENT_GENERATION_CHECKPOINT = get_current_generation_checkpoint
_DEFAULT_GET_RECOVERY_STATE = get_recovery_state
_DEFAULT_LOAD_RECOVERY_RECEIPT = _load_recovery_receipt
_DEFAULT_RUN_SPEC_LOAD_RECEIPT = run_spec_receipt.load_receipt
_DEFAULT_STRICT_ARTIFACT = _strict_artifact
_DEFAULT_CAPTURE_GENERATION_SELECTION = capture_generation_selection
_DEFAULT_GET_PREPARED_SOURCE = get_prepared_source
_DEFAULT_RESOLVE_AUTHORITATIVE_RUN_SPEC = resolve_authoritative_run_spec
_DEFAULT_COMPLETED_PREFIX_MATCHES = _completed_prefix_matches
_DEFAULT_READ_FAILURE_ADMISSION = _read_failure_admission
_DEFAULT_ENSURE_RECOVERY_IDENTITY_PAIR = ensure_recovery_identity_pair
_DEFAULT_LOAD_APP_CONFIG = load_app_config
_DEFAULT_GET_ACTIVE_REASONING_EFFORT = get_active_reasoning_effort
_DEFAULT_GET_PLANNED_REQUEST_CONTEXT = get_planned_request_context
_DEFAULT_BUILD_RECOVERY_DETAIL = build_recovery_detail
_DEFAULT_GET_FILE_SHA256 = get_file_sha256
_DEFAULT_GET_REGULAR_FILE_SHA256 = _get_regular_file_sha256
