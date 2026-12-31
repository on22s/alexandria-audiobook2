"""Batch script generation routes split from routers.script (#4261)."""

import asyncio
import contextlib
import os
import shutil
import tempfile
import threading
from book_state_transaction import ensure_saved_book_state, raise_if_saved_book_journal_invalid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal, Optional
from core import (
    ScriptJSONRoute,
    _saved_book_meta_path,
    BASE_DIR,
    CONFIG_PATH,
    DATA_DIR,
    SCRIPTS_DIR,
    _batch_cancel_helper,
    _init_batch_state,
    _init_task_log,
    _pause_task,
    _resume_task,
    _run_claimed_background_task,
    _stream_subprocess_to_logs,
    check_global_gpu_lock,
    schedule_claimed_background_task,
    ensure_saved_book_destination_available,
    process_state,
)
from diagnostics import get_redacted_credentials
from fastapi import APIRouter, BackgroundTasks, HTTPException
from file_access import get_task_failure_text
from review_startup import get_path_free_text, get_safe_load_error
from pydantic import BaseModel, Field, StrictBool
from llm_provider import get_effective_authorization, get_provider_extra_body
from config_settings import (
    AppConfig,
    GenerationConfig,
    LLMConfig,
    PromptConfig,
    _validate_present_fields,
    load_app_config,
)
from generate_script import validate_generation_output_path
from lmstudio_settings import (
    ensure_ideal_settings,
    get_active_llm_config,
    get_planned_request_context,
)
from bracket_roles import (
    MODEL_SYSTEM_KEY,
    get_bracket_roles,
    get_updated_bracket_metadata,
    is_model_system_allowed,
)
from three_pass_generate import get_batch_config_digest
from three_pass_run_spec import spec_digest
from cast_list import get_cast_list_path_for_digest
from cast_list_settings import has_cast_build_choice
from utils import file_lock, atomic_json_write
from ruijerd_batch_script_jobs import (
    _capture_and_validate_batch_script_source,
    _get_batch_script_workers,
    _get_validated_batch_source_capture,
    _resolve_batch_output_path,
    _resolve_batch_script_input,
    build_batch_script_preflight,
    get_batch_script_output,
    get_batch_script_request_jobs,
    get_batch_script_sizing,
    get_batch_script_source_identity,
    get_batch_script_source_preflight,
    get_script_sizing_settings,
    get_three_pass_admission_context,
    output_ceiling_refusal,
    resolve_cast_build_settings,
    three_pass_refusal,
    unquoted_book_refusal,
)
from ruijerd_script_requests import BracketRolesChoice, CastListBuildRequest, MAX_SCRIPT_BATCH_ITEMS
from routers.ruijerd_script_generation import (
    _validate_saved_script_prompts,
    _validate_saved_script_prompts_for_format_error,
    build_generate_script_command,
)
from routers.ruijerd_script_review import build_cast_list_command

router = APIRouter(route_class=ScriptJSONRoute)


class BatchScriptTask(BaseModel):
    filename: str  # filename inside uploads/
    first_person_narrator: Optional[str] = None
    # This book's choice for whole-bracket paragraphs (#2808); absent is narration.
    bracket_roles: Optional[BracketRolesChoice] = Field(default=None, exclude_if=lambda value: value is None)
    model_system: StrictBool = Field(default=False, exclude_if=lambda value: not value)


class BatchScriptRequest(BaseModel):
    tasks: List[BatchScriptTask] = Field(max_length=MAX_SCRIPT_BATCH_ITEMS)
    collision_policy: Literal["cancel", "version", "replace"] = "cancel"
    strip_front_matter: bool = True
    literal_source_preserving: StrictBool = False
    # Build a whole-book cast list for each book that has none before
    # generating it (#653). Off by default: it adds requests for each book.
    build_cast_lists: bool = False
    cast_list_settings: Optional[CastListBuildRequest] = None


@router.post("/api/generate_script/batch/preflight")
async def generate_script_batch_preflight(request: BatchScriptRequest):
    if not request.tasks:
        raise HTTPException(status_code=400, detail="No files provided.")
    def preflight():
        config = load_app_config(CONFIG_PATH)
        jobs = get_batch_script_request_jobs(request, config)
        active_jobs = [job for job in jobs if job["output_action"] != "skip"]
        if active_jobs:
            _validate_saved_script_prompts(config)
        try:
            return build_batch_script_preflight(active_jobs, config=config, include_cast_notices=True)
        except ValueError as exc:
            _validate_saved_script_prompts_for_format_error(config, exc)
            raise
    try:
        return await asyncio.to_thread(preflight)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc


_batch_destination_lock = threading.Lock()


@contextlib.contextmanager
def ensure_batch_script_output(job, state):
    """Recheck collision policy while holding the library writer's claim."""
    candidate = job["output_path"]
    while True:
        # Save As takes the library journal before the output lock. Reserve
        # this destination first so it cannot wait on us while the replacement
        # child needs that journal to commit. Recheck the collision as usual.
        with contextlib.ExitStack() as claim:
            if job.get("collision_policy") == "replace":
                # Serialize entry only, so sibling workers can still generate different books together.
                with _batch_destination_lock:
                    if state.get("cancel"):  # a sibling may have waited up to 10 seconds here (#3912)
                        yield None
                        return
                    claim.enter_context(ensure_saved_book_destination_available(candidate))
            # Recover any interrupted saved-book journal before resolving
            # collisions or starting generation, then release the journal so
            # sibling workers and library operations stay unblocked.
            with ensure_saved_book_state(DATA_DIR, Path(candidate).parent):
                pass
            claim.enter_context(file_lock(candidate))
            if state.get("cancel"):
                yield None
                return
            resolved, action = _resolve_batch_output_path(
                candidate, job.get("collision_policy", "cancel"),
                job.get("other_outputs", ()))
            if action == "skip":
                state["logs"].append(
                    f"[{job['index'] + 1}] Skipping — saved script "
                    f"'{os.path.basename(candidate)}' now exists.")
                # "skipped" tells the worker the policy skipped the book; None
                # stays reserved for a cancellation, which the worker maps to
                # its own status (#2201).
                yield "skipped"
                return
            if resolved == candidate:
                validate_generation_output_path(job["input_path"], candidate)
                yield {**job, "output_path": candidate, "backup_output": action == "backup",
                       "safe_stem": os.path.splitext(os.path.basename(candidate))[0]}
                return
        # Acquire the new name's own lock before trusting its availability.
        candidate = resolved


def _run_batch_script_job(job, state, log_path, total):
    index = job["index"]
    try:
        with ensure_batch_script_output(job, state) as prepared:
            if prepared is None:
                state["tasks"][index]["status"] = (
                    "cancelled" if state.get("cancel") else "failed")
                return
            if prepared == "skipped":
                # The collision policy skipped this book before generation; it was
                # never attempted, so it is not a failure (#2201).
                state["tasks"][index]["status"] = "skipped"
                return
            _run_claimed_batch_script_job(prepared, state, log_path, total)
    except Exception as error:
        # A worker that raises (e.g. the subprocess could not be started) left
        # its row "running" forever and only the first future's error reached
        # the log, because the loop stops at the first future.result() raise
        # (#2271). Terminal state and a per-book log line belong to the worker
        # itself so every failure is reported and the book is never left live.
        task = state["tasks"][index]
        if task.get("status") == "done":
            # The book was already generated and saved; a later cleanup failure
            # must not deny that published success, but it must not vanish
            # either. Keep the row and report the error for the run.
            state["logs"].append(
                f"[{index + 1}] Cleanup failed after "
                f"'{task.get('saved_as', job['safe_stem'])}' was saved: {error}")
        else:
            # A real exception is a failure even while a cancel is in flight:
            # the run history records the error as failed, so the row must
            # agree, and the error is always logged (#2271).
            task["status"] = "failed"
            state["logs"].append(
                f"[{index + 1}] Failed: {job['filename']} — {error}")
        raise


def ensure_batch_dispatch_sizing(job, state, directory):
    # The output claim can move to a new version after pool sizing. Reopen
    # that output's checkpoint and the source before starting this worker.
    config = load_app_config(CONFIG_PATH)
    config_digest = get_batch_config_digest(config)
    if config_digest != job.get("dispatch_config_sha256", config_digest):
        raise ValueError("Batch generation settings changed after pool sizing. Run preflight again.")
    if job.get("cast_aliases_use_default") and has_cast_build_choice(config):
        raise ValueError("Batch cast settings changed after preflight. Run preflight again.")
    settings = get_script_sizing_settings(config)
    text, _, identity = _get_validated_batch_source_capture(job)
    # The library can replace a cast while its book is running. Size and
    # launch with one private copy selected by the validated raw source digest.
    library_cast = get_cast_list_path_for_digest(identity[0], DATA_DIR)
    cast_snapshot = Path(directory, "cast.json")
    if os.path.isfile(library_cast):
        shutil.copyfile(library_cast, cast_snapshot)
    context = job["dispatch_context"]
    report = get_batch_script_source_preflight(
        job, text, settings, context, (config.get("generation") or {}).get("context_rescue_windows"), cast_snapshot)
    reports = [(job["filename"], report)]
    refusal = output_ceiling_refusal(settings, reports) or unquoted_book_refusal(settings, reports)
    if refusal:
        raise ValueError(refusal)
    if state["workers"] > 1 and report["worst_predicted_tokens"] * state["workers"] > context:
        raise ValueError("The batch request no longer fits its selected context slot. Run preflight again.")
    return (identity[0], str(cast_snapshot) if cast_snapshot.is_file() else None, config_digest,
            bool(report.get("needs_saved_progress")))


@contextlib.contextmanager
def ensure_batch_dispatch_source(job, state):
    """Give the child a private copy of the very bytes sized for this output."""
    from script_selection_binding import _read_source_snapshot
    with tempfile.TemporaryDirectory(prefix="batch-source-") as created:
        # The temp root can be a user's alias. Hand the child the real path of
        # the directory created here, which its plain-path checks accept.
        directory = os.path.realpath(created)
        expected, cast, config_digest, needs_saved_progress = ensure_batch_dispatch_sizing(job, state, directory)
        digest, raw = _read_source_snapshot(job["input_path"], include_bytes=True)
        if digest != expected:
            raise ValueError("Batch source changed after sizing. Run preflight again.")
        path = Path(directory, "source.txt")
        path.write_bytes(raw)
        del raw
        yield str(path), digest, cast, config_digest, needs_saved_progress


def _run_claimed_batch_script_job(job, state, log_path, total):
    index = job["index"]
    if state.get("cancel"):
        state["tasks"][index]["status"] = "cancelled"
        return
    state["tasks"][index]["status"] = "running"
    state["logs"].append(f"--- [{index + 1}/{total}] {job['filename']} ---")
    env = os.environ.copy()
    if state.get("run_id"):
        env["ALEXANDRIA_RUN_ID"] = state["run_id"]
    with ensure_batch_dispatch_source(job, state) as (source, digest, cast, config_digest, needs_saved_progress):
        _run_batch_script_from_snapshot(job, state, log_path, env, source, digest, cast, config_digest,
                                        needs_saved_progress)


def save_batch_bracket_choice(job):
    """Record a published batch book's admitted bracket choice in its .meta.json (#2987).

    Save As and the running snapshot write the same keys, and loading the book
    restores them. The child saves the choice with the script (#3403), so this
    normally finds it there; it still reports metadata the child had to leave.
    A default choice on a book without metadata writes nothing. Damaged metadata
    raises ValueError (or RecursionError when nested too deeply) and is left as found.
    """
    path = _saved_book_meta_path(job["safe_stem"])
    roles = get_bracket_roles(job.get("bracket_roles"))
    model_system = is_model_system_allowed(job)
    with file_lock(path):
        updated = get_updated_bracket_metadata(path, roles, model_system)
        if updated is not None:
            atomic_json_write(updated, path, allow_nonatomic_fallback=False)


def _run_batch_script_from_snapshot(job, state, log_path, env, source, digest, cast, config_digest,
                                    needs_saved_progress=False):
    from script_selection_binding import require_unchanged_source
    index = job["index"]
    if job.get("build_cast_list") and cast is None:
        cast_command = build_cast_list_command(
            source, get_cast_list_path_for_digest(digest, DATA_DIR),
            job.get("cast_list_settings") or resolve_cast_build_settings(),
            job.get("strip_front_matter", True))
        cast_command.extend(["--source-name", job["filename"], "--batch-config-sha256", config_digest])
        cast_rc, _ = _stream_subprocess_to_logs(
            cast_command, BASE_DIR, state, log_prefix=f"[{index + 1}] ",
            log_file=log_path, env=env)
        if state.get("cancel"):
            state["tasks"][index]["status"] = "cancelled"
            return
        if cast_rc != 0:
            state["tasks"][index]["status"] = "failed"
            state["logs"].append(f"[{index + 1}] Cast list failed (exit {cast_rc}); "
                                 f"not generating {job['filename']} without it.")
            return
        # Discovery changed the roster. Recheck the selected checkpoint and
        # reject a different upload before using this cast or backing up output.
        current_digest, cast, config_digest, needs_saved_progress = ensure_batch_dispatch_sizing(
            job, state, Path(source).parent)
        if current_digest != digest:
            raise ValueError("Batch source changed during cast discovery. Run preflight again.")
        if cast is None:
            raise ValueError("Cast discovery completed without a saved cast list.")
        require_unchanged_source(job["input_path"], digest)
    command = build_generate_script_command(
        job["input_path"], output_path=job["output_path"],
        strip_front_matter=job.get("strip_front_matter", True),
        first_person_narrator=job.get("first_person_narrator"),
        cast_file=cast,
        cast_aliases=(None if job.get("cast_aliases_use_default")
                      else (job.get("cast_list_settings") or {}).get("incremental")),
        **({"literal_source_preserving": True} if job.get("literal_source_preserving") else {}),
        bracket_roles=job.get("bracket_roles"),
        model_system=is_model_system_allowed(job),
    )
    command.extend(["--batch-source-snapshot", source, digest,
                    "--batch-config-sha256", config_digest])
    if needs_saved_progress:
        command.append("--require-matching-checkpoint")
    if job.get("backup_output"):
        # The child backs up the saved script only when it publishes the
        # replacement, so a refused or failed run leaves no extra copy.
        command.append("--batch-backup-output")
    rc, _ = _stream_subprocess_to_logs(
        command, BASE_DIR, state, log_prefix=f"[{index + 1}] ",
        log_file=log_path, env=env)
    if rc == 0 and not job.get("backup_output"):
        # A replacement already committed its admitted choice with the script.
        try:
            save_batch_bracket_choice(job)
        except (OSError, ValueError, RecursionError) as error:
            state["logs"].append(f"[{index + 1}] '{job['safe_stem']}' was saved, but its bracket choice "
                                 f"was not recorded: {get_path_free_text(error)}")
    if state.get("cancel"):
        state["tasks"][index]["status"] = "cancelled"
    elif rc == 0:
        state["tasks"][index].update({"status": "done", "saved_as": job["safe_stem"]})
        state["logs"].append(f"[{index + 1}] Saved as '{job['safe_stem']}' in Scripts library.")
    else:
        state["tasks"][index]["status"] = "failed"
        state["logs"].append(f"[{index + 1}] Failed (exit {rc}): {job['filename']}")


# Setup fields a batch copies when it starts (cast_list_settings), so a later save does not reach it.
_ADMITTED_CAST_FIELDS = ("cast_list_incremental", "cast_list_source_chars", "cast_list_max_tokens")


# Without one of these, the worker does not use its Setup default. A save that adds it is a real change.
_UNSHARED_DEFAULTS = frozenset((
    "max_tokens", "top_k", "min_p", "three_pass_segment_temperature", "three_pass_attribute_temperature",
    "context_rescue_windows", "context_rescue_retries", "provider_extra_body"))


def _get_shared_defaults(model):
    """The Setup defaults the worker already uses for absent fields, with the types load_app_config gives them."""
    return _validate_present_fields(model.__name__, {
        name: field.get_default(call_default_factory=True) for name, field in model.model_fields.items()
        if not field.is_required() and name not in _UNSHARED_DEFAULTS}, model, [])


# Setup writes every field, so its first save adds the fields that a config from an older version lacks.
_SHARED_APP_DEFAULTS = _get_shared_defaults(AppConfig)
_SHARED_LLM_DEFAULTS = _get_shared_defaults(LLMConfig)
_SHARED_PROMPT_DEFAULTS = _get_shared_defaults(PromptConfig)
_SHARED_GENERATION_DEFAULTS = _get_shared_defaults(GenerationConfig)


def get_batch_admission_digest(config):
    """Digest of the saved settings a batch reads again after its start request (#4666)."""
    generation = {**_SHARED_GENERATION_DEFAULTS, **(config.get("generation") or {})}
    prompts = {**_SHARED_PROMPT_DEFAULTS, **(config.get("prompts") or {})}
    # A batch reads the active preset. Setup also saves the text it shows for it, which only a single-pass run reads.
    prompts.pop("system_prompt", None)
    prompts.pop("user_prompt", None)
    profiles = {name: {**_SHARED_LLM_DEFAULTS, **config[name]}
                for name in ("llm", "llm_local", "llm_remote") if config.get(name)}
    digest = get_batch_config_digest({
        **_SHARED_APP_DEFAULTS, **config, **profiles, "prompts": prompts,
        "generation": {key: value for key, value in generation.items() if key not in _ADMITTED_CAST_FIELDS}})
    # The batch digest reads a missing provider body and an empty one alike, but the worker starts a book over.
    llm = get_active_llm_config(config)
    return spec_digest([digest, get_provider_extra_body(llm) or llm.get("provider_extra_body")])


def get_prepared_batch_script_jobs(request):
    """Validate source identities, narrator evidence and sizing off the event loop."""
    if not request.tasks:
        raise HTTPException(status_code=400, detail="No files provided.")
    config = None
    try:
        config = load_app_config(CONFIG_PATH)
        _validate_saved_script_prompts(config)
        admitted = get_batch_admission_digest(config)
        jobs = [{**job, "admitted_config_sha256": admitted} for job in get_batch_script_request_jobs(request, config)]
        settings = get_script_sizing_settings(config)
        if getattr(request, "literal_source_preserving", False):
            settings["literal_source_preserving"] = True
        context_windows = (config.get("generation") or {}).get("context_rescue_windows")
        admission = get_three_pass_admission_context(config, settings)
        context, refusal = admission
        if refusal:
            raise ValueError(refusal)
        prepared = []
        for job in jobs:
            if job["output_action"] == "skip":
                prepared.append(job)
                continue
            # The cached text and its identity come from the one
            # captured record; the recheck below compares the CURRENT
            # digest-only identity against THAT captured identity, so
            # an A/B/A edit during preparation refuses before sizing
            # and dispatch instead of binding B under A.
            text, normalizations, identity = _capture_and_validate_batch_script_source(job)
            if get_batch_script_source_identity(job["input_path"]) != identity:
                raise ValueError(f"Source changed while preparing: {job['filename']}")
            cached = {"identity": identity, "text": text, "normalizations": normalizations}
            if not context and settings["chunk_size"] and len(text) > settings["chunk_size"]:
                context = get_planned_request_context(config)["context"]
            report, sizing_identity = get_batch_script_sizing(
                job, text, settings, context, context_windows, get_cast_list_path_for_digest(identity[0], DATA_DIR))
            cached["preflight"] = {
                "identity": sizing_identity,
                "report": {key: value for key, value in report.items() if key != "requests"}}
            prepared.append({**job, "prepared_source": cached})
        refusal = three_pass_refusal([job for job in prepared if job["output_action"] != "skip"],
                                     config=config, settings=settings, admission=(context, None))
    except (OSError, ValueError) as exc:
        _validate_saved_script_prompts_for_format_error(config, exc)
        raise HTTPException(status_code=400, detail=get_safe_load_error(exc)) from exc
    if refusal:
        raise HTTPException(status_code=400, detail=refusal)
    return prepared


def get_validated_batch_script_narrators(request):
    return [job["first_person_narrator"] for job in get_prepared_batch_script_jobs(request)]


@contextlib.contextmanager
def ensure_queued_books_fail_with_batch(state):
    """Fail each book still queued when an error ends the batch, so the rows agree with the run history (#4673)."""
    try:
        yield
    except Exception as error:
        # Shortening paths can remove the label from a credential that contains a slash.
        reason = get_task_failure_text(error, scrub_text=get_redacted_credentials)
        for task in state["tasks"]:
            if task["status"] == "pending":
                task.update(status="failed", failure_message=reason)
        raise


@router.post("/api/generate_script/batch/start")
async def generate_script_batch_start(request: BatchScriptRequest, background_tasks: BackgroundTasks):
    """Process multiple text/EPUB files through three_pass_generate.py - the
    same command single-book generation runs (build_generate_script_command)."""
    check_global_gpu_lock("batch_script")
    prepared_jobs = await asyncio.to_thread(get_prepared_batch_script_jobs, request)
    await asyncio.to_thread(raise_if_saved_book_journal_invalid, SCRIPTS_DIR)

    def _run():
        state = process_state["batch_script"]
        _init_batch_state(state,
                          [f"Starting batch of {len(request.tasks)} file(s)..."],
                          [{"filename": t.filename, "status": "pending"} for t in request.tasks])
        with ensure_queued_books_fail_with_batch(state):
            _run_queued_books(state)

    def _run_queued_books(state):
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
            pass

        # One full on-disk log for the whole batch (in-memory list is a capped tail)
        log_path = _init_task_log("batch_script")

        jobs = []
        reserved_outputs = set()
        for i, task in enumerate(request.tasks):
            if state["cancel"]:
                state["logs"].append("Batch cancelled.")
                break
            try:
                input_path = _resolve_batch_script_input(task.filename)
                output = get_batch_script_output(input_path, i, request.collision_policy, reserved_outputs)
            except (OSError, ValueError) as exc:
                state["logs"].append(f"[{i+1}/{len(request.tasks)}] Skipping — {exc}")
                state["tasks"][i]["status"] = "failed"
                continue

            output_path, safe_stem, action = output["output_path"], output["safe_stem"], output["output_action"]
            if action == "skip":
                state["logs"].append(
                    f"[{i+1}] Skipping — saved script '{safe_stem}' already exists. "
                    "Choose version or replace explicitly.")
                # A policy skip never attempted the book, so it is neither a
                # failure nor a cancellation (#2201); reporting it as failed
                # made a re-run of a finished batch read as N failures with
                # checkpoints that do not exist.
                state["tasks"][i]["status"] = "skipped"
                continue
            if action == "version" and request.collision_policy == "replace":
                state["logs"].append(
                    f"[{i+1}] '{task.filename}' shares an output with another book in this batch — "
                    f"writing '{os.path.basename(output_path)}' instead of replacing.")

            reserved_outputs.add(output_path)
            jobs.append({"index": i, "filename": task.filename, "input_path": input_path,
                         "output_path": output_path, "safe_stem": safe_stem,
                         "strip_front_matter": request.strip_front_matter,
                         "build_cast_list": request.build_cast_lists,
                         "cast_list_settings": prepared_jobs[i]["cast_list_settings"],
                         "cast_aliases_use_default": prepared_jobs[i].get("cast_aliases_use_default", False),
                         **({"literal_source_preserving": True} if getattr(request, "literal_source_preserving", False) else {}),
                         "first_person_narrator": prepared_jobs[i]["first_person_narrator"],
                         **({MODEL_SYSTEM_KEY: True} if prepared_jobs[i].get(MODEL_SYSTEM_KEY) else {}),
                         **({"bracket_roles": prepared_jobs[i]["bracket_roles"]}
                            if prepared_jobs[i].get("bracket_roles") else {}),
                         "prepared_source": prepared_jobs[i].get("prepared_source"),
                         "collision_policy": output["collision_policy"]})

        jobs = [{**job, "other_outputs": tuple(
                    path for path in reserved_outputs if path != job["output_path"])}
                for job in jobs]
        if jobs and not state.get("cancel"):
            config = load_app_config(CONFIG_PATH)
            if get_batch_admission_digest(config) != prepared_jobs[0]["admitted_config_sha256"]:
                # A worker with other settings would start its book over and replace the saved progress.
                raise ValueError("Batch generation settings changed after preflight. Run preflight again.")
            llm = get_active_llm_config(config)
            _, _, settings_message = ensure_ideal_settings(
                config.get("llm_mode", "local"), llm.get("base_url", ""),
                llm.get("model_name", ""), config.get("llm_remote_ssh"), api_key=llm.get("api_key"),
                authorization=get_effective_authorization(llm), llm_config=llm)
            state["logs"].append(f"Batch LM Studio preflight: {settings_message}")
            workers, worst, context = _get_batch_script_workers(jobs, config=config)
            config_digest = get_batch_config_digest(config)
            state["workers"] = workers
            state["logs"].append(
                f"Batch preflight: workers={workers}, worst_request={worst}, context={context}")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                dispatch = {"dispatch_context": context, "dispatch_config_sha256": config_digest}
                futures = [executor.submit(_run_batch_script_job, {**job, **dispatch}, state, log_path,
                                           len(request.tasks)) for job in jobs]
                for future in futures:
                    future.result()

        state["running"] = False
        state["logs"].append("Batch script generation finished.")

    schedule_claimed_background_task(background_tasks, "batch_script", _run_claimed_background_task, "batch_script", _run)
    return {"status": "started", "task_count": len(request.tasks)}


@router.post("/api/generate_script/batch/cancel")
async def generate_script_batch_cancel():
    return _batch_cancel_helper("batch_script")


@router.post("/api/generate_script/batch/pause")
async def generate_script_batch_pause():
    return _pause_task("batch_script", "No batch script generation is currently running.",
                        "Batch script generation is starting up, retry in a moment.",
                        "Batch script generation")


@router.post("/api/generate_script/batch/resume")
async def generate_script_batch_resume():
    return _resume_task("batch_script", "No batch script generation is currently running.",
                         "Batch script generation")
