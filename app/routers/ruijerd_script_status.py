"""Annotated script, status, manual LLM, log, and delivery-review routes (#4261)."""

import asyncio
import contextlib
import copy
import hashlib
import json
import os
import re
import time
from json_depth import loads_bounded
from ariel_editor_views import BatchToken
from book_state_transaction import ensure_book_state
from pathlib import Path
from typing import Any
from core import (
    ScriptJSONRoute,
    AppError,
    get_task_lifecycle,
    _compute_eta,
    SPEAKER_MERGE_MARKER,
    CONFIG_PATH,
    DATA_DIR,
    _run_claimed_background_task,
    _task_log_path,
    schedule_claimed_background_task,
    process_state,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from review_startup import read_trace, get_failure_log_path
from pydantic import BaseModel, Field
from diagnostics import get_safe_load_error, redact_text
from llm_provider import (
    manual_llm_dir,
    is_manual_request_owner_alive,
    get_effective_authorization,
    read_manual_pending_locked,
)
from config_settings import load_app_config
from lmstudio_settings import ensure_ideal_settings, get_active_llm_config
from three_pass_generate import (
    validate_instruct_context_chars,
    resolve_three_pass_generation_settings,
    three_pass_manifest_path,
)
from utils import file_lock, atomic_json_write
from voice_storage import (
    raise_book_fault as _raise_script_book_fault,
    translate_book_storage_errors,
)
from ruijerd_script_requests import (
    MAX_MANUAL_REPLY_CHARACTERS,
    _get_review_startup_path,
    _is_valid_annotated_script_entries,
    _raise_unreadable_annotated_script,
    _read_annotated_script_comparison,
    _read_annotated_script_document,
    _require_published_selection,
    get_batch_review_task_snapshot,
)

router = APIRouter(route_class=ScriptJSONRoute)


@router.get("/api/annotated_script")
async def get_annotated_script():
    """Return the current working annotated_script.json.

    No SPA caller - intentionally kept as a programmatic/curl-accessible
    read endpoint (exercised by test_api.py's test_get_annotated_script).
    """
    with translate_book_storage_errors():
        return await asyncio.to_thread(_get_annotated_script_sync)


def _get_annotated_script_sync():
    with ensure_book_state(DATA_DIR):
        _require_published_selection()
        script_bytes, entries = _read_annotated_script_document()
        if script_bytes is None:
            raise HTTPException(status_code=404, detail="No annotated script found")
        if not _is_valid_annotated_script_entries(entries):
            _raise_unreadable_annotated_script()
        return entries


@router.get("/api/annotated_script/diff")
async def get_annotated_script_diff():
    with translate_book_storage_errors():
        return await asyncio.to_thread(_ensure_annotated_script_diff)


def _ensure_annotated_script_diff(*, expected_source_sha256=None):
    """Compare annotation with the same source policy as editor merge admission."""
    result = _read_annotated_script_comparison(expected_source_sha256=expected_source_sha256)
    if result['status'] == 'not_built':
        raise HTTPException(status_code=404, detail="No annotated script found")
    if result['status'] == 'unavailable':
        raise HTTPException(status_code=404, detail=result['reason'])
    return result


@router.get("/api/status")
async def get_task_statuses():
    """Discover registered tasks without serializing logs or live process handles.

    ``start_time`` is surfaced per task here, and only for tasks whose entry
    actually carries the key, so a client can tell "no run started since boot"
    (present null) apart from "unknown" (absent). It is deliberately not added
    to ``get_task_lifecycle``, which other routes spread into richer payloads.
    """
    statuses = {}
    for name in process_state:
        lifecycle = get_task_lifecycle(name, states=process_state)
        state = process_state.get(name) or {}
        if 'start_time' in state:
            lifecycle['start_time'] = state.get('start_time')
        statuses[name] = lifecycle
    return statuses


@router.get("/api/status/{task_name}")
async def get_status(task_name: str, include_health: bool = False, batch_token: BatchToken | None = None):
    if task_name not in process_state:
        raise HTTPException(status_code=404, detail="Task not found")
    scoped_batch = task_name == 'audio' and batch_token is not None
    needs_lock = task_name == 'script' or scoped_batch

    def get_snapshot():
        import core
        with (core._gpu_lock if needs_lock else contextlib.nullcontext()):
            status: dict[str, Any] = dict(process_state[task_name])
            lifecycle = get_task_lifecycle(task_name, states={task_name: status})
            # Look up only the caller's batch. Claim release records the
            # terminal result under this same lock, with no gap between them.
            results = status.pop('_batch_results', {})
            if scoped_batch:
                owner = core._task_claims.get('audio', {})
                if owner.get('batch_token') == batch_token:
                    status['batch_status'] = 'pending' if owner['phase'] == 'pending' else 'running'
                else:
                    status['batch_status'] = results.get(batch_token)
            if task_name == 'script':
                owner = core._task_claims.get(task_name, {})
                if lifecycle.get('worker_pending'):
                    # A reservation is busy, but has no worker activity yet.
                    cancelled = not owner.get('defer_process_state') and status.get('cancel', False)
                    status = {'logs': [], 'start_time': None, 'cancel': cancelled,
                              'paused': False, 'cpu_only': owner.get('cpu_only', False),
                              'accepts_manual_requests': False}
                status['task_claim_id'] = owner.get('id')
            status.update(lifecycle)
            return status

    state = await asyncio.to_thread(get_snapshot) if needs_lock else get_snapshot()
    # Export evidence has its own book-token gate and bounded explicit view.
    for key in ('export_quality_reports', 'export_quality_rejections', 'export_quality_attempt'):
        state.pop(key, None)
    state.pop('_windows_cleanup_failed', None)
    state.pop("process", None)
    state.pop("processes", None)
    if task_name == "batch_review":
        state["tasks"] = [get_batch_review_task_snapshot(task, bool(state.get("bidirectional")))
                          for task in state.get("tasks", [])]
    if include_health and task_name == "voicelab":
        state = copy.deepcopy(state)
    # the same estimate /api/status/eta serves, so the polling page needs no
    # second request to show "about 4m left"
    state["eta"] = _compute_eta(state) if state.get("running") else None
    # a manual-transport run waiting on the user: id + where it is, so the
    # page fetches the full prompt only when the request changes
    pending = (await asyncio.to_thread(read_manual_pending)
               if state.get("running") and state.get("accepts_manual_requests", True) else None)
    state["manual_request"] = ({"id": pending["id"], "sequence": pending["sequence"],
                                "stage_hint": _stage_hint(state.get("logs") or [])}
                               if pending else None)
    if include_health and task_name == "voicelab":
        from routers.voicelab import _build_voicelab_health
        state["health"] = await asyncio.to_thread(_build_voicelab_health, state=state)
    return state


_BATCH_LOG_PREFIX_RE = re.compile(r"^\[\d+\] ")


_STAGE_HINT_RE = re.compile(r"^(Step \d \([a-z]+\): .*|Reviewing batch(?:es)? \d.*|"
                            + re.escape(SPEAKER_MERGE_MARKER) +
                            r" .*|Retrying\.\.\..*|Warning: .*)$")


def _stage_hint(logs):
    """The last log lines that say where the run is (#592's markers) and, if
    the previous paste was rejected, why - so the manual panel can say
    'Step 2 (speakers): window 2 of 4 · Retrying... (attempt 2 of 4)'."""
    hints = []
    for line in reversed(logs[-40:]):
        # Batch review prefixes each book's output with "[2] "; strip it so a
        # per-book stage (including the alias-merge stage, #2037) is still
        # recognised in the batch task's log.
        text = _BATCH_LOG_PREFIX_RE.sub("", line.strip())
        if _STAGE_HINT_RE.match(text):
            hints.append(text)
            if text.startswith(("Step", "Reviewing batch", SPEAKER_MERGE_MARKER)):
                break
    return " · ".join(reversed(hints))


def _read_manual_pending_locked(path):
    data = read_manual_pending_locked(path)
    return data if data is not None and is_manual_request_owner_alive(data) else None


def read_manual_pending():
    """The request a live manual-transport owner is waiting on, or None."""
    path = os.path.join(manual_llm_dir(DATA_DIR), "pending.json")
    if not os.path.isdir(os.path.dirname(path)):
        return None
    with file_lock(path):
        return _read_manual_pending_locked(path)


class ManualReply(BaseModel):
    id: str
    content: str = Field(max_length=MAX_MANUAL_REPLY_CHARACTERS)


@router.get("/api/manual_llm/pending")
async def manual_llm_pending():
    """The prompt to copy for the request the run is waiting on (issue #593).
    The messages are the exact request the model would have received."""
    pending = await asyncio.to_thread(read_manual_pending)
    if not pending:
        return {"pending": None}
    running = [name for name, state in process_state.items() if state.get("running")]
    hint = _stage_hint(process_state[running[0]]["logs"]) if running else ""
    return {"pending": {**pending, "stage_hint": hint, "task": running[0] if running else None}}


@router.post("/api/manual_llm/response")
async def manual_llm_response(reply: ManualReply):
    """The user's (or their script's) answer to the pending request. Whether
    the content is acceptable is the pipeline's call - a rejected paste comes
    back as the next pending request, carrying the retry prompt."""
    def save_reply():
        directory = manual_llm_dir(DATA_DIR)
        if os.path.isdir(directory):
            with file_lock(os.path.join(directory, "pending.json")):
                pending = _read_manual_pending_locked(os.path.join(directory, "pending.json"))
                if pending:
                    if reply.id != pending["id"]:
                        raise HTTPException(status_code=409, detail="That request is no longer the one waiting; reload the prompt.")
                    atomic_json_write({"id": reply.id, "content": reply.content, "received": time.time()},
                                      os.path.join(directory, "response.json"), allow_nonatomic_fallback=False)
                    return {"accepted": True, "sequence": pending["sequence"]}
        raise AppError(409, "No request is waiting for a reply.", key="error.manual_llm.no_pending_request")
    return await asyncio.to_thread(save_reply)


@router.get("/api/logs/{task_name}")
async def get_task_log(task_name: str, download: bool = False):
    """Serve the complete on-disk log for a task (the in-memory status only keeps a
    capped tail). Use ?download=true to download the file."""
    if task_name == 'diagnostics':
        trace = await asyncio.to_thread(read_trace, get_failure_log_path())
        headers = {'Content-Disposition': 'attachment; filename="diagnostics.log"'} if download else None
        return StreamingResponse(iter((trace or b'# No failure diagnostics recorded yet.\n',)),
                                 media_type='text/plain', headers=headers)
    if task_name not in process_state:
        raise HTTPException(status_code=404, detail="Task not found")
    log_path = _task_log_path(task_name)
    trace_path = _get_review_startup_path(task_name)
    trace = await asyncio.to_thread(read_trace, trace_path) if task_name in ('review', 'batch_review') else b''
    if task_name in ('review', 'batch_review') and not trace and not os.path.exists(log_path):
        trace = b'# No review startup events yet. Start a review, then download again.\n'
    if trace:
        def content():
            yield b'# Review startup trace (correlate by id; worker log follows)\n'
            yield trace
            if os.path.exists(log_path):
                yield b'\n# Worker log\n'
                with open(log_path, 'rb') as stream:
                    while chunk := stream.read(65536):
                        yield chunk
        headers = {'Content-Disposition': f'attachment; filename="{task_name}.log"'} if download else None
        return StreamingResponse(content(), media_type='text/plain', headers=headers)
    if not os.path.exists(log_path):
        raise HTTPException(status_code=404, detail="No log file for this task yet.")
    filename = f"{task_name}.log"
    return FileResponse(
        log_path,
        media_type="text/plain",
        filename=filename if download else None,
    )


class DeliveryRetryRequest(BaseModel):
    snapshot: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeliveryRetryCancelRequest(BaseModel):
    claim_id: str


def ensure_delivery_review_response():
    from delivery_review import ensure_delivery_review_snapshot, get_delivery_retry_chunks
    from three_pass_generate import get_delivery_review_info
    snapshot = ensure_delivery_review_snapshot(DATA_DIR)
    info = get_delivery_review_info(snapshot["entries"])
    reason = None
    retry_available = False
    if info["count"]:
        try:
            get_delivery_retry_chunks(snapshot["entries"], snapshot["entries"], snapshot["chunks"])
            retry_available = True
        except ValueError as exc:
            reason = redact_text(get_safe_load_error(exc))
    return {**info, "snapshot": snapshot["token"], "retry_available": retry_available,
            "retry_refusal": reason, "rows": [
                {"entry": index, "speaker": snapshot["entries"][index - 1]["speaker"],
                 "text": snapshot["entries"][index - 1]["text"],
                 "instruct": snapshot["entries"][index - 1].get("instruct", "")}
                for index in info["entries"]]}


def _raise_delivery_review_error(exc):
    _raise_script_book_fault(exc)
    raise HTTPException(status_code=409, detail=redact_text(get_safe_load_error(exc))) from exc


@router.get("/api/annotated_script/delivery_review")
async def get_delivery_review():
    try:
        return await asyncio.to_thread(ensure_delivery_review_response)
    except (OSError, ValueError) as exc:
        _raise_delivery_review_error(exc)


def get_delivery_retry_instruct_context(snapshot):
    """Use generation provenance, never today's optional prose setting."""
    name = Path(three_pass_manifest_path("annotated_script.json")).as_posix()
    raw = snapshot["artifacts"].get(name)
    manifest = loads_bounded(raw) if raw is not None else {}
    if not isinstance(manifest, dict) or not isinstance(manifest.get("telemetry", {}), dict):
        raise ValueError("Invalid generation context provenance; delivery retry was not started.")
    # Legacy generations predate this optional control and have no surround.
    chars = manifest.get("telemetry", {}).get("instruct_context_chars", 0)
    validate_instruct_context_chars(chars)
    return chars


def start_delivery_retry(background_tasks, request):
    from delivery_review import (ensure_delivery_review_snapshot, get_delivery_retry_chunks,
                                 apply_delivery_retry)
    from llm_provider import make_run_client, get_run_model_binding
    from three_pass_generate import (get_delivery_review_info, get_three_pass_run_params,
                                     retry_delivery_instructions)
    from core import llm_timeout_seconds
    snapshot = ensure_delivery_review_snapshot(DATA_DIR)
    if snapshot["token"] != request.snapshot:
        raise HTTPException(status_code=409, detail="Delivery review changed; reload before retrying.")
    count = get_delivery_review_info(snapshot["entries"])["count"]
    if not count:
        raise HTTPException(status_code=409, detail="No fallback delivery instructions need retrying.")
    get_delivery_retry_chunks(snapshot["entries"], snapshot["entries"], snapshot["chunks"])
    instruct_context_chars = get_delivery_retry_instruct_context(snapshot)
    config = copy.deepcopy(load_app_config(CONFIG_PATH))

    def run():
        state: dict[str, Any] = process_state["script"]
        state["logs"] = [f"Retrying delivery for {count} entries; segmentation and speakers retained."]
        state["start_time"] = time.time()
        client = None

        def check_cancel():
            if state.get("cancel"):
                raise RuntimeError("Delivery retry cancelled; results were not published.")

        try:
            check_cancel()
            llm = get_active_llm_config(config)
            model = llm.get("model_name", "")
            _, status, message = ensure_ideal_settings(
                config.get("llm_mode", "local"), llm.get("base_url", "http://localhost:1234/v1"),
                model, ssh_alias=config.get("llm_remote_ssh"), api_key=llm.get("api_key"),
                authorization=get_effective_authorization(llm), llm_config=llm)
            state["logs"].append(message)
            check_cancel()
            generation_settings = resolve_three_pass_generation_settings(config)
            generation_settings["instruct_context_chars"] = instruct_context_chars
            params = get_three_pass_run_params(config, status, llm.get("reasoning_effort"), generation_settings)
            client = make_run_client(config, llm, llm_timeout_seconds())
            after = retry_delivery_instructions(client, model, snapshot["entries"], params,
                                               cancel_check=check_cancel,
                                               instruct_context_chars=generation_settings["instruct_context_chars"])
            prompt_digest = hashlib.sha256(json.dumps([
                params.instruct_system_prompt, params.instruct_user_prompt_template],
                ensure_ascii=False).encode("utf-8")).hexdigest()
            info = apply_delivery_retry(DATA_DIR, snapshot, after, cancel_check=check_cancel,
                retry_record={"model_binding": get_run_model_binding(client, model),
                              "created_at": time.time(), "prompt_sha256": prompt_digest,
                              "configured_params": {"max_tokens": params.max_tokens,
                                  "context_length": params.context_length,
                                  "instruct_temperature": params.instruct_temperature,
                                  "instruct_context_chars": generation_settings["instruct_context_chars"]}})
            state["logs"].append(f"Delivery retry saved; {info['count']} entries still need review.")
        except RuntimeError:
            if not state.get("cancel"):
                raise
            state["logs"].append("Delivery retry cancelled; prior artifacts retained.")
        finally:
            if client is not None and hasattr(client, "close"):
                client.close()

    claim_id = schedule_claimed_background_task(
        background_tasks, "script", _run_claimed_background_task, "script", run)
    return {"status": "started", "claim_id": claim_id, "total": count}


@router.post("/api/annotated_script/delivery_review/retry")
async def retry_delivery_review(request: DeliveryRetryRequest, background_tasks: BackgroundTasks):
    try:
        return await asyncio.to_thread(start_delivery_retry, background_tasks, request)
    except (OSError, ValueError) as exc:
        _raise_delivery_review_error(exc)


@router.post("/api/annotated_script/delivery_review/cancel")
async def cancel_delivery_review(request: DeliveryRetryCancelRequest):
    import core
    with core._gpu_lock:
        owner = core._task_claims.get("script")
        if owner is None or owner["id"] != request.claim_id:
            raise HTTPException(status_code=409, detail="This delivery retry is no longer running.")
        process_state["script"]["cancel"] = True
    return {"status": "cancel queued; ownership retained until the provider returns"}


@router.get("/api/annotated_script/delivery_review/status/{claim_id}")
async def get_delivery_retry_status(claim_id: str):
    import core
    with core._gpu_lock:
        owner = core._task_claims.get("script")
        matches = owner is not None and owner["id"] == claim_id
        lifecycle = get_task_lifecycle('script', states=process_state) if matches else get_task_lifecycle('', states={})
        state: dict[str, Any] = process_state["script"] if matches else {}
        return {**lifecycle, "logs": list(state.get("logs", []))[-20:]}
