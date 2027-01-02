"""Script generation, preflight, and recovery routes split from routers.script (#4261)."""

import asyncio
import contextlib
from dataclasses import asdict
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
import run_spec_receipt
import three_pass_run_spec
from json_depth import SCRIPT_MAX_JSON_DEPTH
from book_state_transaction import (
    ensure_saved_book_state,
    reuse_book_state,
    ensure_book_state,
    apply_book_state_locked,
    get_book_operation_token,
    book_operator_locked,
    cancel_book_worker_handoff_locked,
    finish_book_worker_handoff,
    get_script_startup_cancel_locked,
    recover_book_state_locked,
    save_script_restart_launch,
    SCRIPT_LAST_ADMITTED_RUN_ID,
)
from script_recovery_guard import RECOVERY_CAST_INVALIDATED, get_fenced_recovery_status
from script_recovery_facts import get_saved_source_proof
from review_startup import get_path_free_text
from functools import partial
from concurrent.futures import Future
from pathlib import Path
from typing import Any, List, Literal, Optional
from core import (
    ScriptJSONRoute,
    AppError,
    _saved_book_meta_path,
    is_task_running,
    get_active_book_id,
    BASE_DIR,
    CONFIG_PATH,
    DATA_DIR,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    _cancel_task,
    _pause_task,
    _resume_task,
    _run_claimed_background_task,
    _stream_subprocess_to_logs,
    check_global_gpu_lock,
    schedule_claimed_background_task,
    ensure_saved_book_destination_available,
    reserve_background_task,
    register_claimed_background_task,
    release_gpu_task_claim,
    guard_script_worker_launch,
    process_state,
    run_process,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from diagnostics import get_safe_load_error, get_task_failure_text, redact_text
from llm_provider import MANUAL_DATA_DIR_ENV, get_run_fingerprint_identity
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from generation_checkpoint_shards import (
    get_generation_checkpoint_artifacts,
    remove_generation_shard_checkpoint,
)
from config_settings import load_app_config
from lmstudio_settings import get_active_llm_config
from narrator_prompt import get_valid_narrator_name
from sara_pov_context import get_pov_chapters, get_valid_pov_map
from bracket_roles import (
    BRACKET_ROLES,
    BRACKET_ROLES_KEY,
    BRACKET_SHAPES,
    MODEL_SYSTEM_KEY,
    get_book_bracket_roles,
    get_bracket_roles,
    is_model_system_allowed,
    is_segment_type_allowed,
)
from three_pass_generate import (
    get_initial_three_pass_artifacts,
    get_three_pass_manifest_snapshot,
    get_receipt_checkpoint_fingerprint,
    get_prepared_source,
    default_instruct,
    three_pass_checkpoint_path,
    three_pass_manifest_path,
)
from script_selection_binding import _read_selection_state, capture_generation_selection
from cast_list import get_cast_list_path
from cast_list_settings import has_cast_build_choice
from json_metadata import safe_load_json
from utils import file_lock, atomic_json_write
from project_scope_files import capture_scope_file
from publication_source import get_saved_publication_source_bytes, get_publication_source_path
from voice_storage import (
    raise_book_fault as _raise_script_book_fault,
    translate_book_storage_errors,
    translate_voice_storage_errors,
)
from ruijerd_epub_text_import import MAX_SCRIPT_UPLOAD_BYTES, logger
from ruijerd_skip_source_check import (
    _get_regular_file_sha256,
    _load_recovery_receipt,
    _refuse_recovery_identity,
    get_file_sha256,
    get_recovery_state,
    get_run_cast_path,
    record_recovery_refusal,
)
from ruijerd_script_recovery_admission import (
    _can_retry_pending_checkpoint,
    _can_upgrade_failed_legacy,
    _get_admitted_chunk_records,
    _get_interrupted_legacy_cut,
    _get_recovery_attempt_id,
    _get_recovery_provenance,
    _get_verified_checkpoint_cut,
    _has_saved_receipt_identity,
    _load_failed_checkpoint,
    _refuse_cast_invalidated_recovery,
    _refuse_recovery_evidence,
    _refuse_recovery_receipt_mismatch,
    _refuse_source_cut,
    _strict_artifact,
    apply_manual_recovery,
    ensure_recovery_identity_pair,
    ensure_script_recovery_response,
    get_active_reasoning_effort,
    get_current_generation_checkpoint,
    get_native_checkpoint_plan,
    get_resume_sizing_settings,
    get_script_recovery_manifest,
    get_script_recovery_token,
    resolve_authoritative_run_spec,
)
from ruijerd_batch_script_jobs import (
    _Step1FormatError,
    _has_excessive_format_width,
    _read_and_validate_batch_script_source,
    get_script_sizing_settings,
    get_three_pass_admission_context,
    three_pass_refusal,
)
from ruijerd_script_requests import (
    BracketRolesChoice,
    _exceeds_json_depth,
    _raise_unreadable_annotated_script,
)

router = APIRouter(route_class=ScriptJSONRoute)


class BracketRolesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bracket_roles: BracketRolesChoice
    model_system: StrictBool = False
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')


def _read_bracket_roles_state(data_dir):
    """-> (state, token) of the active book; caller holds ensure_book_state."""
    try:
        state = _read_selection_state(data_dir, required=False)
        return state, get_book_operation_token(data_dir, state=state)
    except (OSError, ValueError) as error:
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error


def _get_bracket_roles_view_locked(data_dir):
    state, token = _read_bracket_roles_state(data_dir)
    try:
        roles = get_book_bracket_roles(state)
        model_system = is_model_system_allowed(state)
    except ValueError as error:
        raise AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.", key='error.book.chunk_snapshot_unreadable') from error
    return {"bracket_roles": roles or dict.fromkeys(BRACKET_SHAPES, "narration"),
            **({MODEL_SYSTEM_KEY: True} if model_system else {}),
            "shapes": list(BRACKET_SHAPES), "roles": list(BRACKET_ROLES), "book_token": token}


def get_bracket_roles_view():
    """The active book's choice for whole-bracket paragraphs, with its book token (#2808)."""
    with ensure_book_state(DATA_DIR):
        return _get_bracket_roles_view_locked(DATA_DIR)


def save_bracket_roles(request):
    """Record the choice with the active book; the next run of that book uses it.

    A run already admitted keeps the value it started with, and so does its
    Retry. Save As writes the value the active script was generated with to the
    saved book's .meta.json (#3403), loading a saved book restores it, and a
    new book starts at narration. All narration removes the key, so the default
    book state is the same as before the choice existed.
    """
    state_path = os.path.join(DATA_DIR, 'state.json')
    with ensure_book_state(DATA_DIR), file_lock(state_path):
        state, token = _read_bracket_roles_state(DATA_DIR)
        if token != request.expected_book_token:
            raise AppError(409, 'Active book changed; reload Setup before choosing how bracketed paragraphs are read.',
                           key='safety.generation.bracket_roles_book_changed')
        if not get_active_book_id(state=state):
            raise AppError(400, 'No input file selected', key='error.generation.no_input')
        updated = {key: value for key, value in state.items() if key != BRACKET_ROLES_KEY}
        if MODEL_SYSTEM_KEY in request.model_fields_set:
            updated.pop(MODEL_SYSTEM_KEY, None)
            if request.model_system:
                updated[MODEL_SYSTEM_KEY] = True
        if roles := get_bracket_roles(request.bracket_roles.model_dump()):
            updated[BRACKET_ROLES_KEY] = roles
        atomic_json_write(updated, state_path, allow_nonatomic_fallback=False)
        return _get_bracket_roles_view_locked(DATA_DIR)


@router.get("/api/generate_script/bracket_roles")
async def get_bracket_roles_endpoint():
    try:
        return await asyncio.to_thread(get_bracket_roles_view)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


@router.post("/api/generate_script/bracket_roles")
async def save_bracket_roles_endpoint(request: BracketRolesRequest):
    try:
        return await asyncio.to_thread(save_bracket_roles, request)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


def get_pov_chapters_view(strip_front_matter):
    """List the active book's sections for a `pov_map`; headings such as Interlude are candidates."""
    with ensure_book_state(DATA_DIR):
        state, _ = _read_bracket_roles_state(DATA_DIR)
    input_file = state.get("input_file_path")
    if input_file is None or input_file == "":
        raise AppError(400, 'No input file selected', key='error.generation.no_input')
    try:
        if not isinstance(input_file, str):
            raise ValueError("Saved source path must be a string")
        text, _ = _read_and_validate_batch_script_source({
            "filename": os.path.basename(input_file), "input_path": input_file,
            "strip_front_matter": strip_front_matter})
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc
    return {"strip_front_matter": strip_front_matter, "sections": [asdict(row) for row in get_pov_chapters(text)]}


@router.get("/api/generate_script/pov_sections")
async def get_pov_sections_endpoint(strip_front_matter: bool = True):
    """List the sections of the active book that a pov_map can name."""
    try:
        return await asyncio.to_thread(get_pov_chapters_view, strip_front_matter)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


class GenerateScriptRequest(BaseModel):
    strip_front_matter: bool = True
    literal_source_preserving: StrictBool = False
    first_person_narrator: Optional[str] = None
    # Sections that another character tells (#4258). get_valid_pov_map checks it,
    # so a bad map is a 400 with the entry number.
    pov_map: Optional[Any] = None
    # Discard the saved progress for this book and begin at chunk 1. Without
    # it a run on the same text with the same settings resumes where it
    # stopped - by design (a crash or Cancel loses nothing), but there was no
    # way to ask for a fresh run short of changing a setting (#597).
    start_over: bool = False
    # Automatic replacement after a scoped Cancel. An explicit idle Start
    # Over keeps the existing request shape.
    expected_restart_claim_id: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{32}$')
    # Confirmation for legacy Retry or a Generate conflict. A prompted Start
    # over also binds the checkpoint token to the destination source and run.
    legacy_checkpoint_token: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    legacy_book_token: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{64}$')


class ScriptGenerationAdmission(BaseModel):
    status: Literal["started", "resuming"]
    task_claim_id: str = Field(pattern=r'^[0-9a-f]{32}$')


def get_book_preflight_result(job_id):
    """Read only the latest bounded preflight receipt, bound to its exact job."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=400, detail="Invalid preflight job.")
    receipt = safe_load_json(os.path.join(DATA_DIR, "script_preflight.json"), {}, max_depth=SCRIPT_MAX_JSON_DEPTH)
    if not isinstance(receipt, dict) or receipt.get("job_id") != job_id:
        raise HTTPException(status_code=409, detail="This preflight result is no longer current.")
    response = dict(receipt)
    state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
    try:
        stat = os.stat(receipt.get("_source_path", ""))
        signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        response["source_is_current"] = (state.get("input_file_path") == receipt.get("_source_path")
                                         and signature == receipt.get("_source_signature"))
    except OSError:
        response["source_is_current"] = False
    response.pop("_source_path", None)
    response.pop("_source_signature", None)
    return response


def get_completed_book_preflight_summary(output_path):
    """Refuse missing or malformed native sample receipts rather than report success."""
    summary = safe_load_json(output_path + ".preflight_manifest.json", None)
    if (isinstance(summary, dict) and summary.get("status") == "failed"
            and summary.get("samples") == [] and isinstance(summary.get("error"), str)):
        raise ValueError(summary["error"])
    if (not isinstance(summary, dict) or summary.get("status") not in {"complete", "failed"}
            or not isinstance(summary.get("samples"), list) or not summary["samples"]
            or not isinstance(summary.get("planned_calls"), dict)):
        raise ValueError("Missing or malformed preflight receipt.")
    for sample in summary["samples"]:
        if (not isinstance(sample, dict) or sample.get("label") not in {"first", "middle", "dialogue"}
                or type(sample.get("chunk_index")) is not int
                or sample["chunk_index"] < 0
                or sample.get("status") not in {"complete", "failed"}
                or not isinstance(sample.get("failure_codes"), dict)
                or not isinstance(sample.get("planned_calls"), dict)):
            raise ValueError("Malformed preflight sample receipt.")
        native = safe_load_json(three_pass_manifest_path(
            f"{output_path}.preflight_{sample['label']}.json"), None)
        if not isinstance(native, dict) or native.get("status") != sample["status"]:
            # Diagnostic incomplete is represented as a failed preflight sample.
            if not (isinstance(native, dict) and native.get("status") == "incomplete"
                    and sample["status"] == "failed"):
                raise ValueError("Sample receipt does not match its native run manifest.")
    if summary["status"] == "complete" and any(
            sample["status"] != "complete" for sample in summary["samples"]):
        raise ValueError("An unsuccessful sample cannot complete preflight.")
    return summary


def start_book_preflight(background_tasks, request):
    """Freeze source/settings and queue the existing isolated sample CLI."""
    # Count under one cross-process lock, including interrupted workspaces.
    # Never delete an unknown or potentially live child's directory to make room.
    with file_lock(os.path.join(DATA_DIR, ".script_preflight_storage")):
        existing = [name for name in os.listdir(DATA_DIR)
                    if name.startswith("script_preflight_")
                    and os.path.isdir(os.path.join(DATA_DIR, name))]
        if len(existing) >= 4:
            raise HTTPException(status_code=409, detail=(
                "Preflight workspace limit reached (4). Inspect interrupted "
                "script_preflight_ directories before starting another run."))
        private = tempfile.TemporaryDirectory(prefix="script_preflight_", dir=DATA_DIR)
    claim = None
    try:
        with ensure_book_state(DATA_DIR):
            book_state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
            source_path = book_state.get("input_file_path")
            if not source_path:
                raise HTTPException(status_code=400, detail="No input file selected.")
            with open(source_path, "rb") as source:
                before = os.fstat(source.fileno())
                source_bytes = source.read(MAX_SCRIPT_UPLOAD_BYTES + 1)
                stat = os.fstat(source.fileno())
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                        stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
                    raise ValueError("Source changed while preparing preflight.")
                signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            if len(source_bytes) > MAX_SCRIPT_UPLOAD_BYTES:
                raise AppError(400, 'Source exceeds the upload storage limit.', key='error.upload.source_too_large')
            source_copy = os.path.join(private.name, "source" + Path(source_path).suffix)
            Path(source_copy).write_bytes(source_bytes)
            config = load_app_config(CONFIG_PATH)
            atomic_json_write(config, os.path.join(private.name, "config.json"), allow_nonatomic_fallback=False)
            source_book = get_active_book_id()
        output = os.path.join(private.name, "sample.json")
        command = build_generate_script_command(
            source_copy, output_path=output,
            strip_front_matter=request is None or request.strip_front_matter,
            first_person_narrator=request.first_person_narrator if request else None,
            pov_map=request.pov_map if request else None,
            reasoning_effort=get_active_llm_config(config).get("reasoning_effort"),
            cast_file=get_existing_cast_list(source_path),
            bracket_roles=get_book_bracket_roles(book_state),
            model_system=is_model_system_allowed(book_state))
        command.append("--preflight")
        job_id = uuid.uuid4().hex
        receipt = {"job_id": job_id, "status": "running", "book_id": source_book,
                   "source_filename": os.path.basename(source_path),
                   "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                   "_source_path": source_path, "_source_signature": signature}
        receipt_path = os.path.join(DATA_DIR, "script_preflight.json")

        def run():
            state: dict[str, Any] = process_state["script"]
            result = dict(receipt)
            try:
                if state.get("cancel"):
                    result["status"] = "cancelled"
                    return
                # Private data for the samples, but a Manual LLM's requests go
                # where the Script tab shows and answers them (#1920).
                child_env = dict(os.environ, ALEXANDRIA_DATA_DIR=private.name,
                                 **{MANUAL_DATA_DIR_ENV: DATA_DIR})
                code, _ = _stream_subprocess_to_logs(command, BASE_DIR, state, env=child_env)
                if state.get("cancel"):
                    result["status"] = "cancelled"
                else:
                    summary = get_completed_book_preflight_summary(output)
                    result["summary"] = summary
                    result["status"] = "complete" if code == 0 and summary["status"] == "complete" else "failed"
            except Exception as exc:
                result.update(status="failed", error=redact_text(get_task_failure_text(exc)))
                state["logs"].append(f"Preflight failed: {result['error']}")
            finally:
                state["status"] = result["status"]
                try:
                    atomic_json_write(result, receipt_path, allow_nonatomic_fallback=False)
                finally:
                    private.cleanup()

        claim = schedule_claimed_background_task(background_tasks, "script",
                                                 _run_claimed_background_task, "script", run)
        receipt["claim_id"] = claim
        atomic_json_write(receipt, receipt_path, allow_nonatomic_fallback=False)
        return {key: value for key, value in receipt.items() if not key.startswith("_")}
    except BaseException:
        if claim is not None:
            import core
            core.release_gpu_task_claim("script", claim, pending_only=True)
        private.cleanup()
        raise


@router.post("/api/generate_script/preflight")
async def book_preflight(background_tasks: BackgroundTasks,
                         request: Optional[GenerateScriptRequest] = None):
    try:
        return await asyncio.to_thread(start_book_preflight, background_tasks, request)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc


@router.get("/api/generate_script/preflight/{job_id}")
async def book_preflight_status(job_id: str):
    return await asyncio.to_thread(get_book_preflight_result, job_id)


@router.post("/api/generate_script/preflight/{job_id}/cancel")
async def book_preflight_cancel(job_id: str):
    import core
    receipt = get_book_preflight_result(job_id)
    with core._gpu_lock:
        owner = core._task_claims.get("script")
        if owner is None or owner["id"] != receipt.get("claim_id"):
            raise HTTPException(status_code=409, detail="This preflight no longer owns the Script task.")
        process_state["script"]["cancel"] = True
    return {"status": "cancelling"}


def get_existing_cast_list(input_file: str) -> Optional[str]:
    """The cast list built for this source's bytes, if there is one (#653).

    A source that is not there has no list; generation reports the missing
    file itself, in its own words, rather than failing here first."""
    try:
        path = get_cast_list_path(input_file, DATA_DIR)
    except FileNotFoundError:
        return None
    return path if os.path.isfile(path) else None


def build_generate_script_command(input_file: str, output_path: Optional[str] = None,
                                  strip_front_matter: bool = True,
                                  first_person_narrator: Optional[str] = None,
                                  reasoning_effort: Optional[str] = None,
                                  cast_file: Optional[str] = None,
                                  literal_source_preserving: bool = False,
                                  selection_binding: Optional[dict] = None,
                                  cast_aliases: Optional[bool] = None,
                                  bracket_roles: Optional[dict] = None,
                                  model_system: bool = False,
                                  pov_map: Optional[Any] = None) -> List[str]:
    """Build the one production command used by single and batch generation.

    `reasoning_effort` is passed explicitly so three_pass_generate records it
    as `thinking_mode` in the run manifest; the request itself would carry it
    anyway through the profile's request body."""
    command = [sys.executable, "-u", os.path.join(BASE_DIR, "three_pass_generate.py"),
               input_file, "--pass2-on-exhaustion", "keep"]
    if output_path is not None:
        command.extend(["--output", output_path, "--relocate-source-cuts"])
    if reasoning_effort:
        command.extend(["--reasoning-effort", reasoning_effort])
    if not strip_front_matter:
        command.append("--no-strip-front-matter")
    narrator = get_valid_narrator_name(first_person_narrator)
    if narrator:
        command.extend(["--first-person-narrator", narrator])
    if sections := get_valid_pov_map(pov_map):
        command.extend(["--pov-map", json.dumps(sections, ensure_ascii=False, separators=(",", ":"))])
    if cast_file:
        command.extend(["--cast-file", cast_file])
    if cast_aliases is not None:
        command.append("--cast-aliases" if cast_aliases else "--no-cast-aliases")
    if type(literal_source_preserving) is not bool:
        raise ValueError("literal_source_preserving must be a boolean")
    if literal_source_preserving:
        command.append("--literal-source-preserving")
    if is_model_system_allowed({MODEL_SYSTEM_KEY: model_system}):
        command.append("--model-system")
    if bracket_roles := get_bracket_roles(bracket_roles):
        # The book's own choice (#2808); absent at the default.
        command.extend(["--bracket-roles", json.dumps(bracket_roles, sort_keys=True)])
    if selection_binding is not None:
        from script_selection_binding import _digest
        if (not isinstance(selection_binding, dict)
                or set(selection_binding) != {'book_token', 'source_path', 'source_sha256', 'run_id'}
                or selection_binding['source_path'] != input_file or output_path is not None):
            raise ValueError('Invalid active generation selection')
        if not isinstance(selection_binding['run_id'], str) or not re.fullmatch(r'[0-9a-f]{32}', selection_binding['run_id']):
            raise ValueError('Invalid generation attempt')
        command.extend(['--active-book-token', _digest(selection_binding['book_token']),
                        '--active-source-sha256', _digest(selection_binding['source_sha256']),
                        '--active-run-id', selection_binding['run_id']])
    return command


def get_recovery_admission():
    """The one book+checkpoint-locked admission decision for recovery readers.

    Use outside an existing critical section so every surface decides from the
    same snapshot, whether or not a manifest exists.
    """
    with ensure_book_state(DATA_DIR), file_lock(three_pass_checkpoint_path(SCRIPT_PATH)):
        fenced = get_fenced_recovery_status(DATA_DIR)
        return fenced, None if fenced is not None else _load_failed_checkpoint(locked=True)


def completed_script_prefix(checkpoint):
    """The entries a running three-pass has fully finished (all three passes),
    in order, stopping at the first one that has not - the snapshot #600
    asks for. Pass 3 fills `annotated` window by window in source order, so
    the finished part is a prefix; narration filled deterministically ahead
    of its window is skipped past rather than counted, so the snapshot never
    contains a line whose neighbours are still unwritten."""
    annotated = checkpoint.get("annotated") or []
    named = checkpoint.get("named") or []
    prefix = []
    for index, entry in enumerate(annotated):
        if not isinstance(entry, dict) or index >= len(named) or named[index] is None:
            break
        prefix.append({key: value for key, value in entry.items()})
    return prefix


class SnapshotRequest(BaseModel):
    name: str


@router.post("/api/generate_script/snapshot")
async def snapshot_script(request: SnapshotRequest):
    """Save the finished part of the running generation to the library
    without stopping it (#600). Reads the run's checkpoint - the pipeline
    writes it atomically after every unit - and stores the completed prefix
    as a saved script, with the current voice config as its companion, the
    same shape /api/scripts/save produces. The run keeps going; when it
    finishes it becomes the active script as usual, and the snapshot stays
    in the library."""
    with translate_voice_storage_errors(book=True):
        return await asyncio.to_thread(_snapshot_script_sync, request)


def _snapshot_script_sync(request):
    from routers.scripts_library import (_require_saved_book_name, _get_saved_book_companions,
                                         validate_book_json_bytes, _capture_sound_companions)
    from sound_design_registry import ACTIVE_CUES, get_saved_sound_design_path
    from sound_design_renditions import ACTIVE_RENDITIONS, get_saved_sound_renditions_path
    safe_name = _require_saved_book_name(request.name)
    dest = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
    os.makedirs(SCRIPTS_DIR, exist_ok=True)
    companion = os.path.join(SCRIPTS_DIR, f"{safe_name}.voice_config.json")
    metadata = _saved_book_meta_path(safe_name)
    with ensure_saved_book_destination_available(dest), ensure_book_state(DATA_DIR), \
            ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR), contextlib.ExitStack() as locks:
        for path in (dest, VOICE_CONFIG_PATH, *_get_saved_book_companions(dest)):
            locks.enter_context(file_lock(path))
        if not process_state['script'].get('running'):
            raise HTTPException(status_code=409, detail='No script generation is running; use Save script instead.')
        # A live process alone does not establish which source owns its
        # checkpoint. Fence the snapshot to the durable run identity and the
        # currently owned task before attaching any publication provenance.
        import core
        from script_selection_binding import capture_generation_selection
        source_state = safe_load_json(os.path.join(DATA_DIR, 'state.json'), default={})
        try:
            options = source_state.get('script_generation_options', {})
            if not isinstance(options, dict):
                raise ValueError('Generation options are unreadable')
            bracket_roles = get_bracket_roles(options.get('bracket_roles'))
            model_system = is_model_system_allowed(options)
            expected = source_state.get('script_generation_selection')
            captured = capture_generation_selection(DATA_DIR, source_state.get('input_file_path'))
            if not isinstance(expected, dict) or expected != captured:
                raise ValueError('Generation source identity is missing or changed')
            with core._gpu_lock:
                owner = core._task_claims.get('script')
                if (not owner or owner.get('phase') != 'started'
                        or owner.get('id') != source_state.get('script_generation_run_id')
                        or process_state['script'].get('cancel')):
                    raise ValueError('Generation attempt is no longer current')
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise HTTPException(status_code=409, detail=f'Cannot snapshot this generation: {error}') from error
        checkpoint = get_current_generation_checkpoint()
        if not isinstance(checkpoint, dict):
            raise HTTPException(status_code=409, detail="The run has not written a checkpoint yet.")
        entries = completed_script_prefix(checkpoint)
        if _exceeds_json_depth(entries):
            _raise_unreadable_annotated_script()
        if not entries:
            raise HTTPException(status_code=409, detail='Nothing is fully finished yet - Step 3 has not completed a window.')
        if any(os.path.lexists(path) for path in (dest, *_get_saved_book_companions(dest))):
            raise HTTPException(status_code=409,
                                detail="A saved script already uses that snapshot name.")
        book_id = get_active_book_id() or safe_name
        cue_bytes, rendition_bytes = _capture_sound_companions(DATA_DIR, ACTIVE_CUES, ACTIVE_RENDITIONS, book_id)
        script_bytes = json.dumps(entries, ensure_ascii=False, indent=2).encode('utf-8')
        replacements = {os.path.basename(dest): script_bytes}
        if cue_bytes is not None:
            replacements[os.path.basename(get_saved_sound_design_path(dest))] = cue_bytes
        if rendition_bytes is not None:
            replacements[os.path.basename(get_saved_sound_renditions_path(dest))] = rendition_bytes
        if os.path.exists(VOICE_CONFIG_PATH):
            voice_bytes = Path(VOICE_CONFIG_PATH).read_bytes()
            validate_book_json_bytes(voice_bytes, dict, 409, 'Active snapshot voices')
            replacements[os.path.basename(companion)] = voice_bytes
        try:
            publication = get_saved_publication_source_bytes(source_state.get('input_file_path'), script_bytes)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail=f'Publication provenance cannot be snapshotted: {error}') from error
        if publication is not None:
            replacements[os.path.basename(get_publication_source_path(dest))] = publication
        from readalong_export import (get_running_generation_source_normalizations,
                                      get_saved_script_normalization_metadata)
        snapshot_meta = {"book_id": book_id,
                         "snapshot": {"entries": len(entries),
                                      "segmented": len(checkpoint.get("segmented") or []),
                                      "chunks_done": checkpoint.get("chunks_done"),
                                      "stage": checkpoint.get("stage"), "taken": time.time()}}
        try:
            recorded_normalizations = get_running_generation_source_normalizations(
                source_state.get('input_file_path'),
                expected_source_sha256=captured.get('source_sha256'))
        except (OSError, ValueError) as error:
            logger.warning("Snapshot cannot read recorded source normalizations: %s", error)
            recorded_normalizations = []
        if bracket_roles:
            snapshot_meta[BRACKET_ROLES_KEY] = bracket_roles
        if model_system:
            snapshot_meta[MODEL_SYSTEM_KEY] = True
        snapshot_meta.update(get_saved_script_normalization_metadata(
            recorded_normalizations, script_bytes))
        replacements[os.path.basename(metadata)] = json.dumps(
            snapshot_meta, ensure_ascii=False, indent=2).encode('utf-8')
        apply_book_state_locked(SCRIPTS_DIR, replacements, [])
    return {"status": "saved", "name": safe_name, "entries": len(entries),
            "segmented": len(checkpoint.get("segmented") or []),
            "chunks_done": checkpoint.get("chunks_done")}


def discard_script_progress(*, locked=False):
    """Remove the single-book run's checkpoint and manifest so the next run
    starts at chunk 1. -> the paths that existed."""
    removed = []
    checkpoint_path = three_pass_checkpoint_path(SCRIPT_PATH)
    if os.path.exists(checkpoint_path):
        removed.append(checkpoint_path)
    remove_generation_shard_checkpoint(checkpoint_path, locked=locked)
    for path in (three_pass_manifest_path(SCRIPT_PATH),):
        try:
            os.remove(path)
            removed.append(path)
        except FileNotFoundError:
            pass
    return removed


def require_whole_source_generation(state):
    if isinstance(state, dict) and '_source_scope' in state:
        raise HTTPException(status_code=409, detail=(
            'A shortened source scope is active. Undo it or select the full source again before whole-book generation or recovery.'))


_SCRIPT_RESTART_GRANT = 'script_generation_restart_after_cancel'


def _refuse_script_restart(error=None):
    raise AppError(409, 'The cancelled script run or its selected source changed before automatic restart. '
                   'Saved progress was preserved. Review the Script task and selected source before starting over.',
                   key='safety.generation.restart_selection_changed') from error


def _require_script_sizing(refusal):
    if refusal:
        raise HTTPException(status_code=400, detail=refusal)


def _is_completed_other_selection_checkpoint(current_state, input_file):
    """Return True when the on-disk checkpoint is a completed run for a different
    verified selection (no unfinished work to preserve)."""
    if not isinstance(current_state, dict):
        return False
    saved_selection = current_state.get('script_generation_selection')
    if not isinstance(saved_selection, dict):
        return False
    from script_selection_binding import capture_generation_selection
    try:
        captured = capture_generation_selection(DATA_DIR, input_file)
    except (OSError, ValueError):
        return False
    if saved_selection == captured:
        return False
    manifest = safe_load_json(three_pass_manifest_path(SCRIPT_PATH), None)
    if (not isinstance(manifest, dict) or manifest.get('status') != 'complete'
            or manifest.get('diagnostic_failures')):
        return False
    if get_script_recovery_manifest() is not None:
        return False
    try:
        checkpoint = load_generation_delta_checkpoint(
            three_pass_checkpoint_path(SCRIPT_PATH), locked=True)
    except (OSError, ValueError, UnicodeError):
        return False
    return (isinstance(checkpoint, dict)
            and checkpoint.get('stage') == 'done'
            and checkpoint.get('failed') is None)


def _get_discard_confirmation(captured, state):
    """Bind the prompt to the interrupted run and new upload under both locks."""
    return {
        'book_token': captured['book_token'],
        'checkpoint_token': get_script_recovery_token({
            'selection': captured,
            'attempt': _get_recovery_attempt_id(state),
            'checkpoint': get_current_generation_checkpoint(locked=True),
        }),
    }


def _raise_saved_prompt_brace_error(step, preset, allowed, *, cause=None):
    preset = redact_text(get_path_free_text(preset)) if preset.isprintable() else "<redacted>"
    raise AppError(
        400,
        f'Saved {step} prompt preset "{preset}" has single curly braces ({{ and }}) '
        f"that are not a supported placeholder ({allowed}). Open Setup, double any JSON "
        f"example braces like {{{{ and }}}} (or switch back to Default), save Setup, and try again.",
        key="error.prompts.saved_unescaped_braces",
        values={"step": step, "preset": preset, "allowed": allowed},
    ) from cause


def _validate_saved_script_prompts(config, *, step1_uses_model=None):
    """Refuse an already-saved custom prompt with unescaped braces before generation starts (#3925)."""
    from experimental_prompts import (
        PromptTemplateBraceError, get_prompt_templates_to_check, validate_active_saved_script_prompts,
    )
    for check in get_prompt_templates_to_check(config, mode="start", step1_uses_model=step1_uses_model):
        if _has_excessive_format_width(check.text):
            allowed = ", ".join(f"{{{field}}}" for field in check.allowed_fields)
            _raise_saved_prompt_brace_error(check.step, check.preset, allowed)
    try:
        validate_active_saved_script_prompts(config, step1_uses_model=step1_uses_model)
    except PromptTemplateBraceError as error:
        _raise_saved_prompt_brace_error(error.step, error.preset, error.allowed, cause=error)


def _validate_saved_script_prompts_for_format_error(config, exc):
    """Translate only a failure from the saved template itself."""
    if not isinstance(exc, _Step1FormatError):
        return
    from experimental_prompts import get_prompt_templates_to_check
    for check in get_prompt_templates_to_check(config, mode="start", step1_uses_model=True):
        if check.step == "Step 1":
            allowed = ", ".join(f"{{{field}}}" for field in check.allowed_fields)
            _raise_saved_prompt_brace_error(check.step, check.preset, allowed, cause=exc)


def start_script_generation(background_tasks: BackgroundTasks, input_file: str,
                            request: Optional[GenerateScriptRequest],
                            require_recovery: bool = False, *, defer_start_over_cleanup=False):
    """Queue the one production generation command, optionally from a checkpoint."""
    require_whole_source_generation(safe_load_json(os.path.join(DATA_DIR, 'state.json'), {}))
    check_global_gpu_lock("script")
    try:
        options: dict[str, Any] = {
            "strip_front_matter": request is None or request.strip_front_matter,
            "first_person_narrator": get_valid_narrator_name(
                request.first_person_narrator if request is not None else None),
        }
        if pov_map := get_valid_pov_map(request.pov_map if request is not None else None):
            options["pov_map"] = pov_map
        if not require_recovery:
            # The book's own bracket choice (#2808); Retry reads the run's below.
            book_state = safe_load_json(os.path.join(DATA_DIR, 'state.json'), {}, raise_on_recursion=True)
            if is_model_system_allowed(book_state):
                options[MODEL_SYSTEM_KEY] = True
            if bracket_roles := get_book_bracket_roles(book_state):
                options["bracket_roles"] = bracket_roles
            config = load_app_config(CONFIG_PATH)
            _validate_saved_script_prompts(config)
            settings = get_script_sizing_settings(config)
            capacity = get_three_pass_admission_context(config, settings)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc
    if request is not None and getattr(request, "literal_source_preserving", False):
        options["literal_source_preserving"] = True
    if not require_recovery:
        quotes_only = settings["segmentation"] == "quotes"
        job = {"filename": os.path.basename(input_file), "input_path": input_file,
               "first_person_narrator": options["first_person_narrator"],
               **({MODEL_SYSTEM_KEY: True} if options.get(MODEL_SYSTEM_KEY) else {}),
               **({"bracket_roles": options["bracket_roles"]} if "bracket_roles" in options else {})}
        if quotes_only or "pov_map" in options:
            # A map counts places in the prepared text, so check it against that text.
            job.update(options)

        def check_sizing(plan_settings):
            try:
                return three_pass_refusal([job], config=config, settings=plan_settings, admission=capacity)
            except (OSError, ValueError) as exc:
                _validate_saved_script_prompts_for_format_error(config, exc)
                raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc

        # Size a resumed run only after obtaining its saved plan: Auto can
        # require a model under one issuing policy and skip it under another,
        # and every mode replays its saved layout on its saved estimate (#3433).
        sized_fresh = ((request and request.start_over)
                       or not os.path.lexists(three_pass_checkpoint_path(SCRIPT_PATH)))
        if sized_fresh:
            _require_script_sizing(check_sizing(settings))
    claim_id = None
    start_over_admission = None
    start_over_worker = None
    try:
        with ensure_book_state(DATA_DIR), file_lock(three_pass_checkpoint_path(SCRIPT_PATH)):
            starts_over = request is not None and request.start_over
            explicit_discard = starts_over and not require_recovery
            if (not explicit_discard and not require_recovery
                    and os.path.isfile(three_pass_checkpoint_path(SCRIPT_PATH))):
                initial_state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
                if _is_completed_other_selection_checkpoint(initial_state, input_file):
                    explicit_discard = True
            resumes_checkpoint = os.path.lexists(three_pass_checkpoint_path(SCRIPT_PATH)) and not explicit_discard
            # A fenced checkpoint must never be replayed by any launcher path
            # that can reuse it, not just explicit Retry. Ordinary Generate
            # with Start Over off resumes the same checkpoint the worker loads
            # at three_pass_generate.py's _load_three_pass_checkpoint, so it is
            # fenced here under the same book/checkpoint admission. An explicit
            # Start Over discards progress and a truly new baseline has no
            # checkpoint, so neither is blocked and both still clear the marker.
            if (require_recovery or resumes_checkpoint) and get_fenced_recovery_status(DATA_DIR) is not None:
                _refuse_cast_invalidated_recovery()
            current_state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}, raise_on_recursion=True)
            has_active_recovery = (
                not explicit_discard
                and current_state.get("script_generation_input_file") == input_file
                and (_get_recovery_attempt_id(current_state) or _has_saved_receipt_identity(current_state))
                and (run_spec_receipt.STATE_DIGEST in current_state
                     or os.path.lexists(run_spec_receipt.receipt_path(DATA_DIR))
                     or os.path.lexists(three_pass_manifest_path(SCRIPT_PATH))))
            reads_recovery = resumes_checkpoint or require_recovery or has_active_recovery
            saved_receipt = _load_recovery_receipt(get_recovery_state()) if reads_recovery else None
            if require_recovery:
                stored = safe_load_json(os.path.join(DATA_DIR, "state.json"), {}, raise_on_recursion=True)
                stored = (stored.get("script_generation_options") or {}) if isinstance(stored, dict) else {}
                if stored.get("literal_source_preserving") is True:
                    options["literal_source_preserving"] = True
                try:
                    if bracket_roles := get_bracket_roles(stored.get("bracket_roles")):
                        options["bracket_roles"] = bracket_roles
                except ValueError:
                    _refuse_recovery_identity(field='options.bracket_roles')
                try:
                    if is_model_system_allowed(stored):
                        options[MODEL_SYSTEM_KEY] = True
                except ValueError:
                    _refuse_recovery_identity(field='options.model_system')
                options["cast_sha256"] = stored.get("cast_sha256")
                if "cast_sha256" not in stored and saved_receipt is not None:
                    admitted_options = saved_receipt.get("options")
                    if not isinstance(admitted_options, dict):
                        _refuse_recovery_identity(field='receipt.options')
                    options["cast_sha256"] = admitted_options.get("cast_sha256")
                if options["cast_sha256"] and get_file_sha256(get_run_cast_path()) != options["cast_sha256"]:
                    raise HTTPException(status_code=409, detail=(
                        "The cast list this run started with is missing or changed, so it cannot "
                        "resume; start a new run."))
                cast_source = None
            else:
                cast_source = get_existing_cast_list(input_file)
            uses_cast = bool(options.get("cast_sha256") if require_recovery else cast_source)
            try:
                command = build_generate_script_command(
                    input_file,
                    strip_front_matter=options["strip_front_matter"],
                    first_person_narrator=options["first_person_narrator"],
                    reasoning_effort=get_active_reasoning_effort(),
                    cast_file=get_run_cast_path() if uses_cast else None,
                    literal_source_preserving=bool(options.get("literal_source_preserving")),
                    bracket_roles=options.get("bracket_roles"),
                    model_system=is_model_system_allowed(options),
                    pov_map=options.get("pov_map"),
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            current_state = (get_recovery_state() if reads_recovery
                             else safe_load_json(os.path.join(DATA_DIR, "state.json"), {}))
            require_whole_source_generation(current_state)
            if current_state.get("input_file_path") != input_file:
                raise AppError(409, 'Selected source changed before generation started.', key='safety.generation.source_changed_before_start')
            saved_manifest = get_script_recovery_manifest() if reads_recovery else None
            if saved_receipt is not None and not resumes_checkpoint:
                _get_recovery_provenance(None, saved_manifest, current_state, saved_receipt)
                if require_recovery:
                    _refuse_recovery_identity(field='checkpoint.missing')
                saved_receipt = None
            saved_checkpoint = (get_current_generation_checkpoint(locked=True)
                                if resumes_checkpoint and saved_receipt is None else None)
            recovery_proof = get_saved_source_proof(
                current_state.get('script_generation_selection'), saved_receipt, saved_checkpoint)
            if require_recovery and (options["first_person_narrator"] or "pov_map" in options):
                try:
                    _read_and_validate_batch_script_source({
                        "filename": os.path.basename(input_file), "input_path": input_file,
                        "first_person_narrator": options["first_person_narrator"],
                        "pov_map": options.get("pov_map"),
                        "strip_front_matter": options["strip_front_matter"], "recovery_proof": recovery_proof})
                except (OSError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc
            if not require_recovery:
                if resumes_checkpoint:
                    if recovery_proof is not None:
                        job.update(strip_front_matter=options['strip_front_matter'], recovery_proof=recovery_proof)
                    # Without a receipt the worker must match the saved progress or refuse.
                    job["cast_aliases_use_default"] = saved_receipt is None and not has_cast_build_choice(config)
                    _require_script_sizing(check_sizing(get_resume_sizing_settings(
                        {**settings, "saved_layout": True}, saved_receipt, saved_checkpoint)))
                elif not sized_fresh:
                    _require_script_sizing(check_sizing(settings))
            if saved_receipt is None and reads_recovery:
                _get_recovery_provenance(saved_checkpoint, saved_manifest, current_state, saved_receipt)
                if saved_manifest is None and _get_interrupted_legacy_cut(saved_checkpoint, current_state):
                    _refuse_source_cut()
            if require_recovery and saved_manifest is None and saved_receipt is None:
                raise AppError(409, 'No failed or incomplete three-pass generation is available to resume.',
                               key='error.generation.no_recovery')
            from script_selection_binding import capture_generation_selection, require_unchanged_source
            try:
                captured = capture_generation_selection(DATA_DIR, input_file)
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=(
                    'The selected source or book could not be verified. '
                    'Check the selection and try again; saved progress was preserved.')) from error
            expected_restart = request.expected_restart_claim_id if request is not None else None
            if expected_restart is not None:
                if not starts_over or require_recovery:
                    _refuse_script_restart()
                startup_cancel = get_script_startup_cancel_locked(DATA_DIR, current_state, captured)
                grant = current_state.get(_SCRIPT_RESTART_GRANT)
                if startup_cancel is not None:
                    grant = ({'claim_id': startup_cancel['claim_id'], 'selection': startup_cancel['selection']}
                             if startup_cancel['allows_restart'] else None)
                if grant != {'claim_id': expected_restart, 'selection': captured}:
                    _refuse_script_restart()
            if (not require_recovery and not explicit_discard
                    and os.path.isfile(three_pass_checkpoint_path(SCRIPT_PATH))
                    and current_state.get('script_generation_selection') != captured):
                raise AppError(409,
                               'Saved progress could not be verified for resume; the checkpoint was preserved. '
                               'Start over discards the saved progress and starts a new run.',
                               key='safety.generation.recovery_evidence_refusal',
                               data={'discard_confirmation': _get_discard_confirmation(captured, current_state)})
            if starts_over and (request.legacy_checkpoint_token or request.legacy_book_token):
                confirmation = _get_discard_confirmation(captured, current_state)
                if (request.legacy_checkpoint_token != confirmation['checkpoint_token']
                        or request.legacy_book_token != confirmation['book_token']):
                    _refuse_script_restart()
            original = current_state.get('script_generation_selection') if require_recovery else captured
            if require_recovery and original is None:
                checkpoint = get_current_generation_checkpoint(locked=True)
                if (request is None or not isinstance(checkpoint, dict)
                        or request.legacy_checkpoint_token != get_script_recovery_token(checkpoint)
                        or request.legacy_book_token != captured['book_token']):
                    raise HTTPException(status_code=409, detail=(
                        'This older checkpoint has no book-selection identity. '
                        'Review the recovery details and explicitly confirm the current selection; '
                        'the checkpoint was preserved.'))
                # This is an explicit user choice, not a claim that the old
                # checkpoint carried book identity. The child still refuses
                # to resume if the source/settings fingerprint does not match.
                original = captured
            if original is not None and original != captured:
                record_recovery_refusal('selection', 'selection', original, captured)
                raise HTTPException(status_code=409, detail=(
                    'The source or book selection changed since this generation started; '
                    'the checkpoint was preserved.'))
            if original is not None:
                with file_lock(SCRIPT_PATH):
                    base, _ = capture_scope_file(DATA_DIR, os.path.relpath(SCRIPT_PATH, DATA_DIR),
                                                 limit=512 * 1024**2)
                if (os.path.isfile(three_pass_checkpoint_path(SCRIPT_PATH))
                        and not explicit_discard
                        and 'script_generation_base_sha256' in current_state
                        and current_state['script_generation_base_sha256'] != base['sha256']):
                    raise HTTPException(status_code=409, detail=(
                        'The script changed since this checkpoint was started. '
                        'The edit and saved progress were preserved; use Start over in Generate to begin again.'))
                if (os.path.isfile(three_pass_checkpoint_path(SCRIPT_PATH))
                        and not explicit_discard):
                    from three_pass_generate import _refuse_checkpoint_replay_over_edited_publication
                    try:
                        _refuse_checkpoint_replay_over_edited_publication(SCRIPT_PATH)
                    except RuntimeError as error:
                        raise HTTPException(status_code=409, detail=str(error)) from error
            def verify_restart_source():
                try:
                    require_unchanged_source(input_file, captured['source_sha256'], owning_root=DATA_DIR)
                except (OSError, ValueError) as error:
                    _refuse_script_restart(error)
            claim_id = reserve_background_task("script", defer_process_state=True)
            import core

            def require_admission_claim():
                if (core._task_claims.get('script') or {}).get('id') != claim_id:
                    raise AppError(409, 'Task reservation is no longer active; no worker was started.',
                                   key='safety.generation.reservation_expired')

            require_admission_claim()
            if expected_restart is not None:
                verify_restart_source()
            if original is not None:
                command.extend(['--active-book-token', original['book_token'],
                                '--active-source-sha256', original['source_sha256'],
                                '--active-run-id', claim_id])
                if require_recovery or resumes_checkpoint:
                    command.append('--require-matching-checkpoint')
                if require_recovery:
                    # Retry continues a failed run; the run_info says recovered (#2729).
                    command.extend(['--run-intent', 'retry'])
            cast_publication = None
            if not require_recovery:
                if cast_source:
                    cast_bytes = Path(cast_source).read_bytes()
                    cast_publication = (get_run_cast_path(), cast_bytes)
                    options["cast_sha256"] = hashlib.sha256(cast_bytes).hexdigest()
                else:
                    cast_publication = (get_run_cast_path(), None)
                    options["cast_sha256"] = None
            state_path = os.path.join(DATA_DIR, "state.json")
            prior_state = Path(state_path).read_bytes() if Path(state_path).exists() else None
            prior_receipt_path = Path(run_spec_receipt.receipt_path(DATA_DIR))
            prior_receipt = prior_receipt_path.read_bytes() if prior_receipt_path.exists() else None
            prior_cast_path = Path(get_run_cast_path())
            prior_cast = prior_cast_path.read_bytes() if prior_cast_path.is_file() else None
            manifest_path = three_pass_manifest_path(SCRIPT_PATH)
            prior_admission_manifest = None

            def rollback_admission():
                restore = {}
                drop = []
                for name, value in (
                        (os.path.relpath(state_path, DATA_DIR), prior_state),
                        (run_spec_receipt.RECEIPT_NAME, prior_receipt),
                        (os.path.relpath(get_run_cast_path(), DATA_DIR), prior_cast)):
                    if value is None:
                        drop.append(name)
                    else:
                        restore[name] = value
                if prior_admission_manifest is not None:
                    restore[os.path.relpath(manifest_path, DATA_DIR)] = prior_admission_manifest
                apply_book_state_locked(DATA_DIR, restore, drop)

            state = safe_load_json(state_path, {}, raise_on_recursion=True)
            if isinstance(state, dict):
                # Retry reads these instead of the current form. Otherwise a
                # changed checkbox would invalidate the resume fingerprint.
                # A fresh run establishes a new cast baseline, clearing any
                # stale-recovery flag left by a roster approval.
                if not require_recovery and (
                        explicit_discard
                        or not os.path.isfile(three_pass_checkpoint_path(SCRIPT_PATH))):
                    state.pop(RECOVERY_CAST_INVALIDATED, None)
                state.pop(_SCRIPT_RESTART_GRANT, None)
                state[SCRIPT_LAST_ADMITTED_RUN_ID] = claim_id
                state["script_generation_options"] = options
                state["script_generation_input_file"] = input_file
                if original is not None:
                    state['script_generation_selection'] = original
                    state.pop('script_generation_cancel_requested_run_id', None)
                    state['script_generation_run_id'] = claim_id
                    state['script_generation_base_sha256'] = base['sha256']
                try:
                    prepared_text, _ = get_prepared_source(
                        input_file, options['strip_front_matter'], owning_root=DATA_DIR,
                        recovery_proof=recovery_proof,
                        expected_source_sha256=(captured['source_sha256']
                                                if saved_receipt is not None else None))
                except (OSError, ValueError, UnicodeError) as error:
                    raise AppError(409, 'The source could not be prepared for this run; saved progress was preserved.',
                                   key='safety.generation.recovery_source_preparation_failed') from error
                prior_manifest_sha256 = None
                legacy_checkpoint_sha256 = None
                pending_manifest_recovery = False
                absent_manifest = False
                if (saved_receipt is not None
                        and isinstance(state.get('script_generation_selection'), dict)):
                    saved_checkpoint = get_current_generation_checkpoint(locked=True)
                    if saved_checkpoint is None:
                        raise AppError(409, 'Recovery checkpoint changed before start.',
                                       key='safety.generation.recovery_changed')
                    provenance = _get_recovery_provenance(
                        saved_checkpoint, saved_manifest, current_state, saved_receipt)
                    absent_manifest = provenance == 'pending' and saved_manifest is None
                    if saved_manifest is not None and provenance == 'pending':
                        prior_admission_manifest = Path(manifest_path).read_bytes()
                    if isinstance(saved_checkpoint.get('failed'), dict):
                        _, _, _, _, source_cut, _ = ensure_recovery_identity_pair(
                            saved_checkpoint, saved_manifest, current_state, allow_retry_only=True)
                        if source_cut is not None:
                            _refuse_source_cut()
                        pending_manifest_recovery = absent_manifest
                    elif absent_manifest and _can_retry_pending_checkpoint(
                            saved_checkpoint, current_state, saved_receipt):
                        pending_manifest_recovery = True
                    elif require_recovery and saved_manifest is None:
                        raise AppError(409, 'No failed or incomplete three-pass generation is available to resume.',
                                       key='error.generation.no_recovery')
                    if saved_manifest is not None and provenance in ('current', 'predecessor'):
                        prior_manifest_sha256 = three_pass_run_spec.spec_digest(saved_manifest)
                        if run_spec_receipt.CHECKPOINT_DIGEST not in saved_checkpoint:
                            legacy_checkpoint_sha256 = saved_receipt.get('legacy_checkpoint_sha256')
                    saved_segments = saved_checkpoint.get('segmented')
                    if (saved_checkpoint.get('failed') is None
                            and isinstance(saved_checkpoint.get('fingerprint'), dict)):
                        try:
                            spec = saved_receipt['spec']
                            records = _get_admitted_chunk_records(prepared_text, spec)
                            if _get_verified_checkpoint_cut(saved_checkpoint, records, spec):
                                _refuse_source_cut()
                        except HTTPException:
                            raise
                        except (OSError, ValueError, TypeError, KeyError) as error:
                            raise AppError(409, 'Saved progress could not be verified against the source.',
                                           key='safety.generation.recovery_source_mismatch') from error
                    progress = (saved_manifest or {}).get('progress')
                    if (provenance != 'predecessor' and isinstance(progress, dict)
                            and isinstance(saved_segments, list)):
                        if progress.get('segmented_entries') != len(saved_segments):
                            raise AppError(409, 'Saved progress and its manifest disagree; the checkpoint was preserved.',
                                           key='safety.generation.recovery_manifest_mismatch')
                upgrade_legacy = saved_receipt is None and _can_upgrade_failed_legacy(
                    saved_checkpoint, saved_manifest, current_state)
                legacy_fingerprint = None
                if upgrade_legacy:
                    assert saved_checkpoint is not None
                    legacy_fingerprint = saved_checkpoint['fingerprint']
                    _, _, _, _, source_cut, _ = ensure_recovery_identity_pair(
                        saved_checkpoint, saved_manifest, current_state)
                    if source_cut is not None:
                        _refuse_source_cut()
                    legacy_checkpoint_sha256 = three_pass_run_spec.spec_digest(saved_checkpoint)
                    prior_manifest_sha256 = three_pass_run_spec.spec_digest(saved_manifest)
                legacy_resume = ((require_recovery or resumes_checkpoint) and saved_receipt is None
                                 and not upgrade_legacy)
                config_sha256 = (_get_regular_file_sha256(CONFIG_PATH)
                                 if saved_receipt is not None or upgrade_legacy else None)
                legacy_runtime = (upgrade_legacy or (
                    saved_receipt is not None and saved_receipt['spec'].get('legacy_runtime')))
                try:
                    receipt = None if legacy_resume else resolve_authoritative_run_spec(
                        prepared_text, input_file, options, captured,
                        saved_receipt.get('run_id') if saved_receipt is not None else claim_id,
                        legacy_runtime=legacy_runtime, saved_receipt=saved_receipt, verify_runtime=True,
                        native_plan=get_native_checkpoint_plan(saved_checkpoint) if upgrade_legacy else False,
                        native_identity=legacy_fingerprint)
                except (OSError, ValueError) as error:
                    if saved_receipt is not None or upgrade_legacy:
                        _refuse_recovery_identity(error, field='run_spec')
                    raise
                if saved_receipt is not None:
                    assert receipt is not None
                    mismatch = run_spec_receipt.get_attempt_inputs_mismatch(saved_receipt, receipt)
                    if mismatch is not None:
                        # The book switch is in options, compared before the spec.
                        # Only a fresh Generate can supply a changed Setup value.
                        if not require_recovery and mismatch["field"] == "options":
                            before, after = mismatch["expected"], mismatch["found"]
                            try:
                                changed = is_model_system_allowed(before) != is_model_system_allowed(after)
                            except ValueError as error:
                                _refuse_recovery_identity(error, field='receipt.options.model_system.type')
                            if (changed and isinstance(before, dict) and isinstance(after, dict)
                                    and {**before, MODEL_SYSTEM_KEY: False} == {**after, MODEL_SYSTEM_KEY: False}):
                                mismatch = {"field": "spec", "expected": saved_receipt["spec"], "found": receipt["spec"]}
                        _refuse_recovery_receipt_mismatch(mismatch)
                    attempt_id = _get_recovery_attempt_id(current_state, saved_receipt)
                    if saved_receipt.get('run_id') != attempt_id:
                        _refuse_recovery_identity(field='run_id', expected=saved_receipt.get('run_id'),
                                                  found=attempt_id)
                    receipt = saved_receipt
                if upgrade_legacy:
                    legacy_identity = get_run_fingerprint_identity(legacy_fingerprint)
                    upgraded_identity = get_run_fingerprint_identity(
                        get_receipt_checkpoint_fingerprint(receipt))
                    if legacy_identity != upgraded_identity:
                        _refuse_recovery_identity(field='checkpoint.fingerprint.upgrade',
                                                  expected=legacy_identity, found=upgraded_identity)
                    if '--require-matching-checkpoint' not in command:
                        command.append('--require-matching-checkpoint')
                startup_manifest_digest = None
                if receipt is not None:
                    if not explicit_discard:
                        try:
                            startup_manifest_digest, _ = get_three_pass_manifest_snapshot(SCRIPT_PATH)
                        except (OSError, ValueError) as error:
                            _refuse_recovery_identity(error, field='manifest.read')
                    receipt = run_spec_receipt.rebind_attempt(
                        receipt, claim_id, prior_manifest_sha256=prior_manifest_sha256,
                        legacy_checkpoint_sha256=legacy_checkpoint_sha256,
                        pending_manifest_recovery=pending_manifest_recovery,
                        start_over=explicit_discard,
                        manifest_at_start=('marker' if explicit_discard or prior_admission_manifest is not None
                                           else startup_manifest_digest))
                    state[run_spec_receipt.STATE_DIGEST] = receipt['sha256']

                def guard_admission_source():
                    require_admission_claim()
                    if _get_regular_file_sha256(input_file) != captured['source_sha256']:
                        raise AppError(409, 'The selected source changed during admission; no worker was started.',
                                       key='safety.generation.admission_source_changed')
                    if saved_receipt is not None or upgrade_legacy:
                        live_config_sha256 = _get_regular_file_sha256(CONFIG_PATH)
                        if live_config_sha256 != config_sha256:
                            _refuse_recovery_identity(field='config', expected=config_sha256,
                                                      found=live_config_sha256)
                    if (prior_manifest_sha256 is not None
                            and _strict_artifact(manifest_path, 'manifest.read') != saved_manifest):
                        _refuse_recovery_identity(field='manifest.changed')
                    if receipt is not None and not explicit_discard:
                        try:
                            live_manifest_digest, _ = get_three_pass_manifest_snapshot(SCRIPT_PATH)
                        except (OSError, ValueError) as error:
                            _refuse_recovery_identity(error, field='manifest.read')
                        if live_manifest_digest != startup_manifest_digest:
                            published_marker = (prior_admission_manifest is not None
                                                and live_manifest_digest == replacement_marker_digest
                                                and _get_regular_file_sha256(prior_receipt_path)
                                                == replacement_receipt_digest)
                            if not published_marker:
                                _refuse_recovery_identity(field='manifest.sha256', expected=startup_manifest_digest,
                                                          found=live_manifest_digest)
                        if absent_manifest and live_manifest_digest is not None:
                            _refuse_recovery_identity(field='manifest.appeared', expected=None,
                                                      found=live_manifest_digest)
                    if legacy_checkpoint_sha256 is not None:
                        current = get_current_generation_checkpoint(locked=True)
                        current_sha256 = three_pass_run_spec.spec_digest(current)
                        if current_sha256 != legacy_checkpoint_sha256:
                            _refuse_recovery_identity(field='checkpoint.sha256', expected=legacy_checkpoint_sha256,
                                                      found=current_sha256)
                replacements = {
                    os.path.relpath(state_path, DATA_DIR): json.dumps(
                        state, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'),
                }
                if receipt is not None:
                    replacements[run_spec_receipt.RECEIPT_NAME] = run_spec_receipt.receipt_bytes(receipt)
                removals = []
                if prior_admission_manifest is not None:
                    _, manifest = get_initial_three_pass_artifacts(receipt)
                    marker_bytes = json.dumps(
                        manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
                    replacement_marker_digest = hashlib.sha256(marker_bytes).hexdigest()
                    replacement_receipt_digest = hashlib.sha256(
                        replacements[run_spec_receipt.RECEIPT_NAME]).hexdigest()
                    replacements[os.path.relpath(manifest_path, DATA_DIR)] = marker_bytes
                if explicit_discard:
                    checkpoint_path = three_pass_checkpoint_path(SCRIPT_PATH)
                    checkpoint, manifest = get_initial_three_pass_artifacts(receipt)
                    for path, document in ((checkpoint_path, checkpoint), (manifest_path, manifest)):
                        replacements[os.path.relpath(path, DATA_DIR)] = json.dumps(
                            document, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
                    removals.extend(os.path.relpath(path, DATA_DIR) for path in
                                    get_generation_checkpoint_artifacts(checkpoint_path)[1:])
                if cast_publication is not None:
                    cast_path, cast_value = cast_publication
                    if cast_value is None:
                        removals.append(os.path.relpath(cast_path, DATA_DIR))
                    else:
                        replacements[os.path.relpath(cast_path, DATA_DIR)] = cast_value
                if receipt is not None:
                    command.extend(['--run-spec-receipt',
                                    run_spec_receipt.receipt_path(DATA_DIR),
                                    '--run-spec-digest', receipt['sha256']])
                if explicit_discard:
                    # Pending request cleanup can revoke an ASGI callback.
                    # Adopt the owner in a live thread before retiring any
                    # recovery, and gate its subprocess on the book commit.
                    start_over_admission = Future()
                    dispatch_claim = claim_id if defer_start_over_cleanup else None

                    def run_after_admission():
                        if not start_over_admission.result():
                            return
                        if expected_restart is None or dispatch_claim is None:
                            result = run_process(command, 'script')
                        else:
                            save_launch = partial(save_script_restart_launch, DATA_DIR,
                                                  dispatch_claim, expected_restart)
                            with guard_script_worker_launch(save_launch):
                                result = run_process(command, 'script')
                        if dispatch_claim is not None and result == 0 and not process_state['script'].get('cancel'):
                            finish_book_worker_handoff(DATA_DIR, dispatch_claim)

                    start_over_worker = core.start_claimed_task_thread(
                        'script', claim_id, run_after_admission)

                    def report_recovered_commit(error):
                        guard_admission_source()
                        with reuse_book_state(DATA_DIR, recover=False) as root:
                            for name, value in replacements.items():
                                path = root / name
                                if path.is_symlink() or path.read_bytes() != value:
                                    raise error
                            if any(os.path.lexists(root / name) for name in removals):
                                raise error
                        logger.warning('Start Over committed and recovered after cleanup error (errno %s).',
                                       error.errno)

                    committed = False

                    def mark_committed():
                        nonlocal committed
                        committed = True

                    try:
                        apply_book_state_locked(
                            DATA_DIR, replacements, removals, before_replace=guard_admission_source,
                            before_commit=verify_restart_source if expected_restart is not None else None,
                            on_commit=mark_committed if dispatch_claim is not None else None,
                            dispatch_claim=dispatch_claim,
                            on_recovered_commit_error=report_recovered_commit)
                    except (OSError, ValueError):
                        if not committed:
                            raise
                        logger.exception('Script admission committed; book transaction cleanup failed')
                    core.activate_background_task_claim('script', claim_id)
                    start_over_admission.set_result(True)
                    return {'status': 'started', 'task_claim_id': claim_id}
                apply_book_state_locked(DATA_DIR, replacements, removals,
                                        before_replace=guard_admission_source)
            try:
                require_admission_claim()
                register_claimed_background_task(
                    background_tasks, "script", claim_id, run_process, command, "script")
                core.activate_background_task_claim('script', claim_id)
            except BaseException:
                if isinstance(state, dict):
                    rollback_admission()
                raise
    except BaseException:
        if start_over_admission is not None and not start_over_admission.done():
            start_over_admission.set_result(False)
            if start_over_worker is not None:
                start_over_worker.join()
        if claim_id is not None:
            release_gpu_task_claim("script", claim_id, pending_only=True)
        raise
    return {"status": "resuming" if require_recovery else "started", "task_claim_id": claim_id}


async def _start_script_generation_for_route(background_tasks, input_file, request,
                                             require_recovery=False):
    """Report every book recovery class like the Editor, without local paths."""
    try:
        if require_recovery:
            return await asyncio.to_thread(
                start_script_generation, background_tasks, input_file, request,
                require_recovery=True)
        return await asyncio.to_thread(
            start_script_generation, background_tasks, input_file, request,
            defer_start_over_cleanup=True)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


@router.post("/api/generate_script", response_model=ScriptGenerationAdmission)
async def generate_script(background_tasks: BackgroundTasks,
                           request: Optional[GenerateScriptRequest] = None):
    # Get input file from state.json
    state_path = os.path.join(DATA_DIR, "state.json")
    if not os.path.exists(state_path):
        raise AppError(400, 'No input file selected', key='error.generation.no_input')

    state = safe_load_json(state_path, default={})
    input_file = state.get("input_file_path")

    if not input_file:
         raise HTTPException(status_code=400, detail="No input file found in state")

    return await _start_script_generation_for_route(background_tasks, input_file, request)


@router.get("/api/generate_script/recovery")
async def generate_script_recovery(include_detail: bool = False):
    """Return metadata by default; opt in to the validated failed-unit detail."""
    try:
        return await asyncio.to_thread(ensure_script_recovery_response, include_detail)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


class InjectSegmentationRequest(BaseModel):
    # pass 1: `chunk` + entries [{type, text}]; pass 2: entries [{n, speaker}]
    chunk: Optional[int] = None
    entries: List[Any]


class SkipChunkRequest(BaseModel):
    chunk: Optional[int] = None


def _require_failed_unit(chunk):
    """Capture checkpoint, manifest and live selection in one book-locked cut."""
    fenced, checkpoint = get_recovery_admission()
    if fenced is not None:
        _refuse_cast_invalidated_recovery()
    if checkpoint is None:
        raise HTTPException(status_code=409,
                            detail="No failed generation unit is waiting for recovery.")
    failed = checkpoint["failed"]
    if failed.get("pass") == "segment" and int(failed["chunk"]) != int(chunk or -1):
        raise HTTPException(status_code=409,
                            detail=f"The failed chunk is {failed['chunk']}, not {chunk}.")
    state = get_recovery_state()
    admission_selection = None
    if "script_generation_selection" in state:
        try:
            admission_selection = capture_generation_selection(
                DATA_DIR, state.get("input_file_path"))
        except (OSError, ValueError):
            _refuse_recovery_identity(field='selection.read')
    receipt = _load_recovery_receipt(state)
    try:
        config_digest = hashlib.sha256(Path(CONFIG_PATH).read_bytes()).hexdigest()
    except OSError:
        config_digest = None
    snapshot = {'receipt_sha256': receipt['sha256'] if receipt else None,
                'book_generation': state.get('book_generation'),
                'source_path': state.get('input_file_path'),
                'selection': admission_selection,
                'options': state.get('script_generation_options'),
                'config_sha256': config_digest,
                'source_sha256': _get_regular_file_sha256(state.get('input_file_path')),
                'cast_sha256': _get_regular_file_sha256(get_run_cast_path()),
                'task_running': is_task_running('script', process_state)}
    return checkpoint, admission_selection, snapshot


@router.get("/api/generate_script/recovery/detail")
async def generate_script_recovery_detail():
    """The failed chunk in full: attempts, source, prompt, retry profile."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(ensure_script_recovery_response, detail_only=True)


@router.post("/api/generate_script/inject")
async def generate_script_inject(request: InjectSegmentationRequest):
    """Manual output injection (#522 s4.4): a pasted [{type, text}]
    segmentation for a failed pass-1 chunk, or [{n, speaker}] for a failed
    pass-2 batch, validated by the pass's own gate."""
    checkpoint, admission_selection, admission_snapshot = await asyncio.to_thread(_require_failed_unit, request.chunk)
    entries = []
    failed_pass = checkpoint["failed"].get("pass")
    if failed_pass in ("attribute", "instruct"):
        field = "speaker" if failed_pass == "attribute" else "instruct"
        direction = (checkpoint["failed"].get("delivery_direction", "off")
                     if failed_pass == "instruct" else "off")
        needs_field = direction not in ("directed", "action_only")
        for i, e in enumerate(request.entries):
            if (not isinstance(e, dict) or type(e.get("n")) is not int
                    or e.get(field) is not None and not isinstance(e.get(field), str)):
                _refuse_recovery_evidence(field='entries.pass2')
            value = (e.get(field) or "").strip()
            if needs_field and not value:
                raise HTTPException(status_code=422,
                                    detail=f"Entry {i + 1}: needs an integer n and a non-empty {field}.")
            entry = {"n": e["n"]}
            if value or needs_field:
                entry[field] = value
            if failed_pass == "instruct":
                entry.update({key: e[key] for key in ("gap", "action", "delivery", "answers")
                              if key in e})
            entries.append(entry)
    else:
        model_system = is_model_system_allowed(checkpoint["failed"])
        for i, e in enumerate(request.entries):
            if (not isinstance(e, dict) or not isinstance(e.get("type"), str)
                    or not isinstance(e.get("text"), str)):
                _refuse_recovery_evidence(field='entries.pass1')
            kind = e["type"].strip().upper()
            text = e["text"].strip()
            if not is_segment_type_allowed(kind, model_system=model_system) or not text:
                labels = "NARRATOR, SPOKEN or SYSTEM" if model_system else "NARRATOR or SPOKEN"
                raise HTTPException(status_code=422,
                                    detail=f"Entry {i + 1}: type must be {labels} and text non-empty.")
            entries.append({"type": kind, "text": text})
    if not entries:
        raise HTTPException(status_code=422, detail="No entries supplied.")
    result = await asyncio.to_thread(apply_manual_recovery, entries, "manual",
                                     get_script_recovery_token(checkpoint), admission_selection=admission_selection,
                                     admission_snapshot=admission_snapshot)
    if not result["accepted"]:
        raise HTTPException(status_code=422, detail={
            "message": "The segmentation does not pass the fidelity gate.",
            "findings": result["report"].get("findings", []),
            "metrics": result["report"].get("metrics", {})})
    return result


@router.post("/api/generate_script/skip")
async def generate_script_skip(request: SkipChunkRequest):
    """'Skip' that loses nothing. Pass 1: the chunk goes in split only at its
    outer quote marks (the deterministic splitter pass 1's gate itself uses),
    so every word stays and quoted lines are still SPOKEN. A split the quote
    decision cannot vouch for is refused instead (#2700). Pass 2: the batch's
    spoken lines are labelled UNKNOWN - the fallback the run refused to apply
    on its own because the LLM was unavailable, now applied by the user."""
    with translate_book_storage_errors():
        checkpoint, admission_selection, admission_snapshot = await asyncio.to_thread(
            _require_failed_unit, request.chunk)
    failed = checkpoint["failed"]
    if failed.get("pass") == "attribute":
        entries = [{"n": i, "speaker": "NARRATOR" if e.get("type") == "NARRATOR" else "UNKNOWN"}
                   for i, e in enumerate(failed.get("entries") or [])]
    elif failed.get("pass") == "instruct":
        # The pass's own fallback: the neutral default direction per entry.
        entries = [{"n": i, "instruct": default_instruct(e)}
                   for i, e in enumerate(failed.get("entries") or [])]
    else:
        # Pass 1: apply_manual_recovery builds the rows under the book lock,
        # from the same quote analysis it checks them against.
        entries = None
    with translate_book_storage_errors():
        result = await asyncio.to_thread(
            apply_manual_recovery, entries, "narrated_as_is",
            get_script_recovery_token(checkpoint), pass_fallback=True,
            admission_selection=admission_selection, admission_snapshot=admission_snapshot)
    if not result["accepted"]:
        findings = result["report"].get("findings", [])
        # The unvouched check runs only after the gate passed (#2713).
        unvouched = {finding.get("code") for finding in findings} == {"unvouched_quote_split"}
        raise HTTPException(status_code=422, detail={
            "message": ("The quote marks do not settle which text is speech; "
                        "paste a segmentation by hand." if unvouched else
                        "Even the deterministic split does not pass the fidelity gate; "
                        "paste a segmentation by hand."),
            "findings": findings})
    return result


def _read_script_retry_state():
    with ensure_book_state(DATA_DIR):
        return safe_load_json(os.path.join(DATA_DIR, "state.json"), {})


@router.post("/api/generate_script/retry", response_model=ScriptGenerationAdmission)
async def retry_generate_script(background_tasks: BackgroundTasks,
                                request: Optional[GenerateScriptRequest] = None):
    """Resume the current failed three-pass run from its durable checkpoint."""
    try:
        state = await asyncio.to_thread(_read_script_retry_state)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise
    input_file = state.get("input_file_path") if isinstance(state, dict) else None
    if not input_file:
        raise HTTPException(status_code=400, detail="No input file found for recovery")
    stored_options = state.get("script_generation_options") if isinstance(state, dict) else None
    if isinstance(stored_options, dict):
        try:
            options = dict(stored_options)
            if request is not None:
                options['legacy_checkpoint_token'] = request.legacy_checkpoint_token
                options['legacy_book_token'] = request.legacy_book_token
            request = GenerateScriptRequest(**options)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=409,
                                detail="Saved recovery settings are invalid; start a new run.") from exc
    return await _start_script_generation_for_route(background_tasks, input_file, request,
                                                    require_recovery=True)


class CancelScriptRequest(BaseModel):
    expected_claim_id: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{32}$')


@router.post("/api/generate_script/cancel")
async def generate_script_cancel(request: Optional[CancelScriptRequest] = None):
    return await asyncio.to_thread(_cancel_script_generation_sync,
                                   request.expected_claim_id if request else None)


def _refuse_script_cancel_owner_changed():
    raise AppError(409, 'This task is not the current script generation; check its activity before cancelling.',
                   key='safety.generation.cancel_owner_changed')


def _cancel_script_generation_sync(expected_claim_id=None):
    """Revoke this generation before signalling its worker, or report commit."""
    import core
    state_path = os.path.join(DATA_DIR, 'state.json')
    try:
        with book_operator_locked(DATA_DIR) as (root, identity):
            with core._gpu_lock:
                owner = core._task_claims.get('script')
                owner_id = owner['id'] if owner else None
                if expected_claim_id is not None and expected_claim_id != owner_id:
                    _refuse_script_cancel_owner_changed()
                if owner_id and process_state['script'].get('running') and cancel_book_worker_handoff_locked(
                        root, owner_id, for_restart=expected_claim_id is not None):
                    return _cancel_task('script', 'No script generation is currently running.',
                                        'Script generation process already exited.')
            recover_book_state_locked(root, expected_root=root, expected_root_identity=identity)
            with file_lock(state_path), core._gpu_lock:
                return _cancel_admitted_script(expected_claim_id, state_path)
    except (OSError, ValueError, TimeoutError) as error:
        raise HTTPException(status_code=409, detail=(
            'Cancellation could not be safely recorded; check the task state before trying again.')) from error


def _cancel_admitted_script(expected_claim_id, state_path):
    import core
    task = process_state['script']
    owner = core._task_claims.get('script')
    owner_id = owner.get('id') if owner else None
    if expected_claim_id is not None and expected_claim_id != owner_id:
        _refuse_script_cancel_owner_changed()
    if not task.get('running'):
        raise HTTPException(status_code=400, detail='No script generation is currently running.')
    state = safe_load_json(state_path, default={})
    if not isinstance(state, dict):
        raise ValueError('Book state is invalid')
    # Bind consent to the admitted source, before or after publication.
    # Legacy tasks without selection proof can still be cancelled.
    selection = state.get('script_generation_selection')
    restart_grant = {'claim_id': owner_id, 'selection': selection} if (
        expected_claim_id is not None and isinstance(selection, dict)) else None
    if owner is None and not state.get('script_generation_run_id'):
        # Compatibility for a legacy in-memory task without a claim.
        return _cancel_task('script', 'No script generation is currently running.',
                            'Script generation process already exited.')
    if owner_id and state.get('script_generation_published_run_id') == owner_id:
        # Publication won, but the child or its descendants may still
        # be running. Stop their cleanup without calling the committed
        # script cancelled in the task's final status.
        task['_script_published_cleanup_stop'] = True
        try:
            stopped = _cancel_task('script', 'No script generation is currently running.',
                                   'Script generation process already exited.')
        except HTTPException as error:
            process = task.get('process')
            if (error.status_code != 400 or error.detail != 'Script generation process already exited.'
                    or sys.platform != 'win32' or process is None
                    or getattr(process, '_alexandria_windows_owner', None) is None):
                raise HTTPException(status_code=409, detail=(
                    'The script was already published, but stopping its worker was not confirmed. '
                    'Check task activity.')) from error
            from windows_subprocess_job import WindowsJobClosedError
            try:
                core.terminate_windows_process_tree(process, force=True)
            except WindowsJobClosedError:
                # A published owner is exposed only after admission;
                # its normal close waits for zero job membership.
                stopped = {'status': 'published_cleanup_stop', 'worker': 'already stopped'}
            except OSError as force_error:
                raise HTTPException(status_code=409, detail=(
                    'The script was already published, but stopping its worker was not confirmed. '
                    'Check task activity.')) from force_error
            else:
                # The owner retains the job until the kernel confirms exit.
                stopped = {'status': 'published_cleanup_stop_requested',
                           'worker': 'force stop requested'}
        else:
            stopped = {'status': 'published_cleanup_stop', 'worker': stopped['status']}
        if restart_grant is not None:
            state[_SCRIPT_RESTART_GRANT] = restart_grant
            atomic_json_write(state, state_path, allow_nonatomic_fallback=False)
        return stopped
    if not owner_id or state.get('script_generation_run_id') != owner_id:
        _refuse_script_cancel_owner_changed()
    state['script_generation_cancel_requested_run_id'] = owner_id
    atomic_json_write(state, state_path, allow_nonatomic_fallback=False)
    stopped = _cancel_task('script', 'No script generation is currently running.',
                           'Script generation process already exited.')
    state.pop('script_generation_run_id', None)
    if restart_grant is not None:
        state[_SCRIPT_RESTART_GRANT] = restart_grant
    atomic_json_write(state, state_path, allow_nonatomic_fallback=False)
    return stopped


@router.post("/api/generate_script/pause")
async def generate_script_pause():
    return _pause_task("script", "No script generation is currently running.",
                        "Script generation is starting up, retry in a moment.",
                        "Script generation")


@router.post("/api/generate_script/resume")
async def generate_script_resume():
    return _resume_task("script", "No script generation is currently running.",
                         "Script generation")
