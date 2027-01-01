"""Script review, alias, cast-list, and batch-review routes split from routers.script (#4261)."""

import asyncio
import contextlib
import hashlib
import json
import os
import sys
import time
import uuid
from json_depth import SCRIPT_MAX_JSON_DEPTH, load_bounded
from book_state_transaction import (
    ensure_saved_book_state,
    ensure_book_state,
    raise_if_saved_book_journal_invalid,
)
from review_report import save_review_report
from pathlib import Path
from math import ceil
from typing import Any, Dict, List, Optional
from core import (
    ScriptJSONRoute,
    AppError,
    BASE_DIR,
    CHARACTER_ALIASES_PATH,
    CONFIG_PATH,
    DATA_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    VOICE_CONFIG_PATH,
    _batch_cancel_helper,
    _cancel_task,
    _combine_pass_stats,
    _combine_pass_totals,
    _extract_diff_highlights,
    _extract_failed_sections,
    _extract_new_aliases,
    _extract_review_failure,
    _extract_review_stats,
    _format_book_summary,
    _format_pass_summary,
    _init_batch_state,
    _init_task_log,
    _insert_llm_summary,
    _get_deterministic_review_summary,
    _markdown_aliases_lines,
    _markdown_book_pass_lines,
    _markdown_diff_highlights_lines,
    _markdown_heads_up_lines,
    _markdown_stats_table,
    _new_review_totals,
    _review_is_incomplete,
    _pause_task,
    _resume_task,
    _run_claimed_background_task,
    _stream_subprocess_to_logs,
    _warn_corrupted_json,
    check_global_gpu_lock,
    schedule_claimed_background_task,
    get_saved_book_destination_path,
    reserve_background_task,
    register_claimed_background_task,
    release_gpu_task_claim,
    process_state,
    run_process,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException
from review_startup import ReviewStartupTrace, CURRENT as REVIEW_STARTUP
from pydantic import BaseModel, Field
from speaker_identity import get_normalized_speaker_label, get_saveable_alias_graph
from alias_registry_apply import (
    alias_registry_admission,
    get_alias_reasons,
    get_nickname_book_key,
    save_alias_reasons,
)
from generation_checkpoint_shards import remove_generation_shard_checkpoint
from config_settings import backup_damaged_app_config, load_app_config
from cast_list import get_cast_list_path, is_cast_from_older_builder, save_cast_list
from json_metadata import safe_load_json
from utils import file_lock, atomic_json_write, secure_filename
from review_script import (
    get_review_batching,
    get_review_entry_windows,
    get_validated_context_setting,
    CONTEXT_MODE_CHARS,
    CONTEXT_MODE_ENTRIES,
    DEFAULT_CONTEXT_ENTRIES,
)
from voice_storage import translate_book_storage_errors
from ruijerd_epub_text_import import logger
from ruijerd_batch_script_jobs import resolve_cast_build_settings
from ruijerd_script_requests import (
    BatchReviewRequest,
    CastListBuildRequest,
    ContextualReviewRequest,
    ReviewRequest,
    _get_review_startup_path,
    _require_published_selection,
    ensure_queued_books_cancelled,
    ensure_queued_books_end_with_batch,
    get_batch_review_task_snapshot,
)

router = APIRouter(route_class=ScriptJSONRoute)


def _resolve_batch_review_options(request):
    """Resolve effective batch flags, refusing only explicitly contradictory input.

    Omitted fields keep their legacy defaults and their legacy reduction: with
    ``dedupe_speakers=False`` and discovery omitted, discovery stays off rather
    than becoming a contradiction the caller never asked for.
    """
    sent = getattr(request, 'model_fields_set', set())
    dedupe = bool(request.dedupe_speakers)
    find = bool(request.find_nicknames)
    two_pass = bool(request.bidirectional)
    if find and not dedupe and 'find_nicknames' in sent and 'dedupe_speakers' in sent:
        raise AppError(422,
            'Nickname discovery requires character-name merging. Enable merging or turn off discovery.',
            key='error.review.batch.discover_requires_dedupe')
    discover = find and dedupe
    if two_pass and not discover:
        raise AppError(422,
            'Two-pass review requires nickname discovery and character-name merging. '
            'Enable both or turn off the two-pass option.',
            key='error.review.batch.two_pass_requires_discover')
    return dedupe, discover, two_pass and discover


def get_review_force_args(force_review, backward=False):
    """Build the review-child flags.

    Direction is part of the child's execution identity, so a backward pass has
    its own completion proof. It is not forced unconditionally: an ordinary
    retry of the same batch must be able to honour a verified backward receipt
    for a book that already finished. An explicit force or Start over still
    reruns both directions.
    """
    args = ["--force-review"] if force_review else []
    if backward:
        args += ["--review-pass", "backward"]
    return args


def get_batch_review_highlights(pool: dict) -> dict:
    """Select stable top-five rewrites and first-five speaker changes."""
    return {
        "text": sorted(pool["text"], key=lambda h: h["magnitude"], reverse=True)[:5],
        "speaker": pool["speaker"][:5],
    }


def _write_batch_review_report(state: dict, names: List[str], bidirectional: bool, discover: bool) -> Optional[str]:
    """Write one plain-language Markdown summary covering an entire batch review run
    (whether it was 1 book or many).

    Returns the path to the written file, or None if it couldn't be written.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(REPORTS_DIR, f"batch_review_{timestamp}_{uuid.uuid4().hex}.md")

    tasks = [get_batch_review_task_snapshot(task, bidirectional)
             for task in state.get("tasks", [])]
    total_books = len(names)
    if bidirectional:
        # Require both passes' stats and a "done" status; a forward-only
        # result cannot establish completion of the backward pass.
        done = [t for t in tasks if t.get("stats_fwd") and t.get("stats_bwd") and t.get("status") == "done"]
    else:
        done = [t for t in tasks if t.get("stats_fwd") and t.get("status") == "done"]
    incomplete = [t for t in tasks if t.get("status") == "incomplete"]
    failed = [t for t in tasks if t.get("status") == "failed"]
    cancelled = [t for t in tasks if t.get("status") == "cancelled"]

    book_word = "book" if total_books == 1 else "books"
    intro = [
        "# Batch Review Report",
        "",
        f"*Generated {time.strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        f"The AI reviewer checked **{total_books} {book_word}** for possible mistakes — like "
        "the wrong character speaking a line, awkward wording, or repeated narration — and "
        "recorded its changes.",
    ]

    if bidirectional:
        intro += [
            "",
            "It went through the books twice: once in reading order, then a second "
            '"hindsight" pass from the last book back to the first, so things learned about '
            "characters later in the series could also be applied to earlier books.",
        ]

    if cancelled or state.get("cancel"):
        intro += ["", f"**Note:** this run was stopped early — {len(done)} of {total_books} "
                       f"{book_word} finished before it was cancelled."]
    if failed:
        names_list = ", ".join(f"*{t['name']}*" for t in failed)
        intro += ["", f"**Note:** {len(failed)} {'book' if len(failed) == 1 else 'books'} "
                       f"could not be reviewed (an error occurred): {names_list}"]
    if incomplete:
        names_list = ", ".join(f"*{t['name']}*" for t in incomplete)
        intro += ["", f"**Note:** {len(incomplete)} {'book' if len(incomplete) == 1 else 'books'} "
                       f"{'was' if len(incomplete) == 1 else 'were'} only partially reviewed: "
                       f"{names_list}. See the warnings below for the recorded reason and retry guidance."]

    if bidirectional:
        overall = _combine_pass_totals(state)
    else:
        overall = state["totals_fwd"]

    lines = list(intro)
    lines += ["", "## Overall totals", ""]
    lines += _markdown_stats_table(overall)

    if bidirectional:
        lines += ["", "### First pass (reading order)", ""]
        lines += _markdown_stats_table(state["totals_fwd"])
        lines += ["", "### Second pass (hindsight)", ""]
        lines += _markdown_stats_table(state["totals_bwd"])

    diff_pool = get_batch_review_highlights(state.get("diff_pool", {"text": [], "speaker": []}))
    overall_highlights = {
        "text_rewrites": diff_pool["text"],
        "speaker_changes": diff_pool["speaker"],
    }
    hl_lines = _markdown_diff_highlights_lines(overall_highlights, max_each=5)
    if hl_lines:
        lines += ["", "## Highlights", ""]
        lines += hl_lines

    heads_up = _markdown_heads_up_lines(overall)
    if heads_up:
        lines += ["", "## Things to check", ""]
        lines += heads_up

    if discover:
        aliases_fwd = state.get("aliases_fwd", [])
        aliases_bwd = state.get("aliases_bwd", [])
        lines += ["", "## New character names discovered", ""]
        if not aliases_fwd and not aliases_bwd:
            lines.append("- No new character names were found.")
        elif bidirectional:
            if aliases_fwd:
                lines += _markdown_aliases_lines(aliases_fwd, pass_label=" — first pass")
            if aliases_bwd:
                lines += _markdown_aliases_lines(aliases_bwd, pass_label=" — second/hindsight pass")
        else:
            lines += _markdown_aliases_lines(aliases_fwd)

    # Publish the deterministic summary before the book-by-book breakdown.
    partial = bool(cancelled or failed or incomplete or state.get("cancel") or len(done) < total_books)
    lines = _insert_llm_summary(lines, len(intro), overall, incomplete=partial)

    if total_books > 1:
        lines += ["", "## Book-by-book breakdown", ""]
        for t in tasks:
            name = t.get("name", "?")
            status = t.get("status")
            lines += [f"### {name}", ""]
            if bidirectional:
                stats_fwd = t.get("stats_fwd")
                stats_bwd = t.get("stats_bwd")
                if stats_fwd or stats_bwd:
                    if stats_fwd:
                        lines += ["#### First pass (reading order)", ""]
                        lines += _markdown_book_pass_lines(
                            stats_fwd, t.get("diffs_fwd"), t.get("failures_fwd"), heading="#####")
                    if stats_bwd:
                        if stats_fwd:
                            lines.append("")
                        lines += ["#### Second pass (hindsight)", ""]
                        lines += _markdown_book_pass_lines(
                            stats_bwd, t.get("diffs_bwd"), t.get("failures_bwd"), heading="#####")
                elif status == "cancelled":
                    lines.append("- Not reviewed — the run was cancelled before reaching this book.")
                elif status == "failed":
                    lines.append("- Not reviewed — an error occurred for this book.")
                else:
                    lines.append("- Not reviewed.")
            else:
                stats = t.get("stats_fwd") or t.get("stats")
                if stats:
                    lines += _markdown_book_pass_lines(stats, t.get("diffs"), t.get("failures"))
                elif status == "cancelled":
                    lines.append("- Not reviewed — the run was cancelled before reaching this book.")
                elif status == "failed":
                    lines.append("- Not reviewed — an error occurred for this book.")
                else:
                    lines.append("- Not reviewed.")
            lines.append("")

    try:
        save_review_report(path, "\n".join(lines) + "\n",
                           _get_deterministic_review_summary(overall, partial), partial)
    except OSError:
        return None
    return path


@router.post("/api/review_script")
async def review_script(background_tasks: BackgroundTasks, request: Optional[ReviewRequest] = None):
    """Review the current annotated script. Accepts empty POST or JSON body."""
    return await asyncio.to_thread(_with_review_startup, "review", _with_review_admission, _start_review_script, background_tasks, request)


def _with_review_startup(task_name, callback, *args):
    path = _get_review_startup_path(task_name)
    return ReviewStartupTrace(path).call('admission', callback, *args)


def _with_review_admission(callback, *args):
    check_global_gpu_lock('review')
    claim_id = reserve_background_task('review')
    try:
        return _with_published_script(callback, *args, claim_id)
    except BaseException:
        release_gpu_task_claim('review', claim_id, pending_only=True)
        raise


def _with_published_script(callback, *args):
    _require_published_script()
    return callback(*args)


def _require_published_script():
    from book_state_transaction import reuse_book_state
    with reuse_book_state(DATA_DIR):
        _require_published_selection()
        if not os.path.exists(SCRIPT_PATH):
            raise HTTPException(status_code=400, detail="No annotated script found. Generate a script first.")


def _run_review_worker(command, task_name, trace):
    if trace is None:
        return _run_published_script_process(command, task_name)
    return trace.call('worker', _run_published_script_process, command, task_name)


def _run_published_script_process(command, task_name):
    # Recheck after task ownership is claimed to close the admission race.
    try:
        _require_published_script()
    except HTTPException as error:
        state: dict[str, Any] = process_state[task_name]
        if task_name == 'nicknames':
            state.pop('discovered_aliases', None)
        state['status'] = 'failed'
        state['return_code'] = 1
        state['logs'] = [f"Task {task_name} could not start: {error.detail}"]
        from review_startup import event
        event('publication_recheck_failed', error=error)
        return 1
    return run_process(command, task_name)


def _start_review_script(background_tasks, request, claim_id):
    if request is None:
        request = ReviewRequest()  # Use defaults

    cmd = [sys.executable, "-u", "review_script.py"]
    cmd += get_review_force_args(request.force_review or request.start_over)
    if request.dedupe_speakers:
        cmd += ["--dedupe-speakers", "--remap-voice-config", VOICE_CONFIG_PATH,
                "--alias-registry", CHARACTER_ALIASES_PATH]
    _schedule_review_start(background_tasks, request, cmd, claim_id)
    return {"status": "started", "dedupe_speakers": request.dedupe_speakers}


def _require_review_restart_book(request):
    from book_state_transaction import get_book_operation_token
    if not request.book_token or request.book_token != get_book_operation_token(DATA_DIR):
        raise AppError(409, (
            'The book changed or Start over was not confirmed. '
            'Review the current book and confirm again; saved progress was preserved.'),
            key='safety.review.restart_book_changed')


def discard_review_progress(output_path):
    """Retire review-owned progress only; never rewrite the current script."""
    from completed_review_receipt import get_review_progress_paths, remove_completed_review_receipt
    from review_startup import event
    checkpoint_path = get_review_progress_paths(output_path)[0]
    checkpoint_discarded = False
    try:
        with file_lock(checkpoint_path):
            remove_generation_shard_checkpoint(checkpoint_path, locked=True)
            checkpoint_discarded = True
            remove_completed_review_receipt(output_path)
    except Exception as error:
        event('checkpoint_discard_failed', error=error)
        if checkpoint_discarded:
            raise AppError(409, (
                "The review checkpoint was discarded, but the completed-review receipt was kept "
                "because it could not be removed; the new review didn't start. The script and edits "
                "were kept. Enable the option to review again even if nothing changed, then "
                "Start Review to begin from batch 1."), key='error.review.restart_receipt_discard_failed') from error
        raise AppError(409, (
            "Review checkpoint cleanup failed; some progress may already have been discarded. "
            "The completed-review receipt, script and edits were kept, and the new review didn't "
            "start. Check the review log before retrying; progress may need further cleanup "
            "before starting from batch 1."),
            key='error.review.restart_discard_failed') from error
    event('checkpoint_discarded')


def _schedule_review_start(background_tasks, request, command, claim_id):
    if not request.start_over:
        return register_claimed_background_task(background_tasks, 'review', claim_id,
            _run_review_worker, command, 'review', REVIEW_STARTUP.get())
    progress_discarded = False
    try:
        with ensure_book_state(DATA_DIR):
            _require_review_restart_book(request)
            _require_published_script()
            discard_review_progress(SCRIPT_PATH)
            progress_discarded = True
            return register_claimed_background_task(background_tasks, 'review', claim_id,
                _run_review_worker, command, 'review', REVIEW_STARTUP.get())
    except BaseException as error:
        if progress_discarded and isinstance(error, Exception):
            from review_startup import event
            event('restart_registration_failed', error=error)
            if isinstance(error, HTTPException) and error.detail == 'Task reservation is no longer active':
                raise AppError(error.status_code, (
                    "Review progress (checkpoint and completed-review receipt) was discarded, but "
                    "the new review didn't start because its task reservation is no longer active. "
                    "The script and edits were kept. Start Review to begin from batch 1."),
                    key='error.review.restart_reservation_lost') from error
            raise AppError(error.status_code if isinstance(error, HTTPException) else 500, (
                "Review progress (checkpoint and completed-review receipt) was discarded, but the "
                "new review didn't start because its background task could not be registered. "
                "The script and edits were kept. Check the review log, then Start Review to begin "
                "from batch 1."), key='error.review.restart_start_failed') from error
        raise


@router.post("/api/review_script_contextual")
async def review_script_contextual(request: ContextualReviewRequest, background_tasks: BackgroundTasks):
    return await asyncio.to_thread(_with_review_startup, "review", _with_review_admission, _start_contextual_review, request, background_tasks)


def _start_contextual_review(request, background_tasks, claim_id):

    context_mode, window_size = get_validated_context_setting(
        request.context_mode, request.window_size, DEFAULT_CONTEXT_ENTRIES)
    entries = []
    total_entries = 0
    try:
        with open(SCRIPT_PATH, "r", encoding="utf-8") as f:
            loaded_entries = load_bounded(f, max_depth=SCRIPT_MAX_JSON_DEPTH)
        if not isinstance(loaded_entries, list):
            raise ValueError("Annotated script must be a bounded JSON list")
        entries = loaded_entries
        total_entries = len(loaded_entries)
    except (json.JSONDecodeError, ValueError, OSError, RecursionError) as e:
        _warn_corrupted_json("script", SCRIPT_PATH, "estimated_calls will read 0", e)
        total_entries = 0

    review_batch_size = 25
    estimated_calls = ceil(total_entries / review_batch_size) if total_entries else 0
    try:
        cfg = load_app_config(CONFIG_PATH)
        generation = cfg.get("generation") or {}
        review_batch_size, _ = get_review_batching(generation)
        if entries:
            estimated_calls = len(get_review_entry_windows(entries, generation))
    except (ValueError, TypeError, RecursionError) as e:
        _warn_corrupted_json("config", CONFIG_PATH, "using default review batching", e)
    cmd = [sys.executable, "-u", "review_script.py"]
    if context_mode == CONTEXT_MODE_CHARS:
        cmd += ["--context-chars", str(window_size)]
    else:
        cmd += ["--context-window", str(window_size)]
    cmd += get_review_force_args(request.force_review or request.start_over)
    if request.dedupe_speakers:
        cmd += ["--dedupe-speakers", "--remap-voice-config", VOICE_CONFIG_PATH,
                "--alias-registry", CHARACTER_ALIASES_PATH]
    _schedule_review_start(background_tasks, request, cmd, claim_id)
    return {
        "status": "started",
        "mode": "contextual",
        "window_size": window_size,
        "context_mode": context_mode,
        "batch_size": review_batch_size,
        "total_entries": total_entries,
        "estimated_calls": estimated_calls,
        "dedupe_speakers": request.dedupe_speakers,
    }


@router.post("/api/review_script/cancel")
async def review_script_cancel():
    return _cancel_task("review", "No script review is currently running.", "Script review process already exited.")


@router.post("/api/review_script/pause")
async def review_script_pause():
    return _pause_task("review", "No script review is currently running.",
                        "Script review is starting up, retry in a moment.",
                        "Script review")


@router.post("/api/review_script/resume")
async def review_script_resume():
    return _resume_task("review", "No script review is currently running.",
                         "Script review")


@router.post("/api/find_nicknames")
async def find_nicknames_endpoint(background_tasks: BackgroundTasks):
    """Scan the working script for character nicknames/aliases and write character_aliases.json."""
    return await asyncio.to_thread(_with_published_script, _start_find_nicknames, background_tasks)


def _start_find_nicknames(background_tasks):
    # nicknames runs the LLM, so it must claim the GPU lock (this also guards
    # against a duplicate start, replacing the old running-flag check).
    cmd = [sys.executable, "-u", "find_nicknames.py",
           "--aliases-file", CHARACTER_ALIASES_PATH, "--append"]
    schedule_claimed_background_task(background_tasks, "nicknames", _run_published_script_process, cmd, "nicknames")
    return {"status": "started"}


@router.post("/api/find_nicknames/cancel")
async def find_nicknames_cancel():
    return _cancel_task("nicknames", "No nickname discovery is currently running.", "Nickname discovery already exited.")


@router.post("/api/find_nicknames/pause")
async def find_nicknames_pause():
    return _pause_task("nicknames", "No nickname discovery is currently running.",
                        "Nickname discovery is starting up, retry in a moment.",
                        "Nickname discovery")


@router.post("/api/find_nicknames/resume")
async def find_nicknames_resume():
    return _resume_task("nicknames", "No nickname discovery is currently running.",
                         "Nickname discovery")


@router.get("/api/character_aliases")
async def get_character_aliases(include_reasons: bool = False):
    """Return the current alias map { alias: canonical }."""
    with translate_book_storage_errors():
        if include_reasons:
            try:
                return await asyncio.to_thread(_get_alias_editor)
            except (OSError, ValueError):
                # A busy or unrecovered book cannot supply evidence. The flat
                # registry is independent and still safe to read as usual.
                return {'aliases': _get_visible_aliases(), 'discovered_aliases': []}
        return _get_visible_aliases()


def _refuse_unreadable_aliases(error):
    raise AppError(409, 'The saved character aliases could not be read, so nothing was changed. Restore '
                   'character_aliases.json from a backup, or move it to another folder to start a new list.',
                   key='error.aliases.unreadable') from error


def _get_visible_aliases():
    # The page saves the whole map back, so an unreadable one must not look empty.
    try:
        aliases = load_bounded(CHARACTER_ALIASES_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH)
        if not isinstance(aliases, dict):
            raise ValueError('expected an object')
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        logger.warning('Could not read the character aliases (%s)', type(error).__name__)
        _refuse_unreadable_aliases(error)
    # Hide identity rows (NAME -> NAME) — they're inert and only clutter the editor.
    # Exact-match only, so a legitimate case-fix alias (kenji -> KENJI) stays visible.
    return {k: v for k, v in aliases.items()
            if isinstance(k, str) and isinstance(v, str) and k.strip() != v.strip()}


def _get_alias_editor():
    with ensure_book_state(DATA_DIR, timeout=0, recover=False), file_lock(CHARACTER_ALIASES_PATH, timeout=0):
        aliases = _get_visible_aliases()
        saved = get_alias_reasons(CHARACTER_ALIASES_PATH, aliases)
        discoveries = []
        if saved:
            entries = safe_load_json(SCRIPT_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH, default=[])
            key = get_nickname_book_key(DATA_DIR, SCRIPT_PATH, entries) if entries else None
            if key:
                discoveries = [dict(variant=variant, canonical=row['canonical'], evidence=row['evidence'])
                               for variant, row in saved.items() if row.get('book') == key]
        return {'aliases': aliases, 'discovered_aliases': discoveries}


@router.post("/api/character_aliases")
async def save_character_aliases(aliases: Dict[str, str]):
    """Overwrite the alias map (lets the user correct discovered nicknames before review)."""
    with alias_registry_admission(DATA_DIR):
        cleaned = {k: v for k, v in aliases.items()
                   if get_normalized_speaker_label(k) and get_normalized_speaker_label(v)}
        with file_lock(CHARACTER_ALIASES_PATH):
            try:
                previous = _get_visible_aliases()
            except (AppError, RecursionError) as error:
                logger.warning('Could not prune nickname reasons (%s)', type(error).__name__)
                previous = None
            try:
                cleaned = get_saveable_alias_graph(cleaned, previous=previous)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            # Prune first so a crash cannot leave evidence for a removed pair.
            # Check the old map too in case an earlier prune failed.
            if previous is not None:
                try:
                    unchanged = {k: v for k, v in cleaned.items() if previous.get(k) == v}
                    save_alias_reasons(CHARACTER_ALIASES_PATH, unchanged)
                except (OSError, ValueError, RecursionError) as error:
                    logger.warning('Could not prune nickname reasons (%s)', type(error).__name__)
            else:
                # The page sends the list that it read before the damage. The file may still hold other aliases.
                try:
                    kept = backup_damaged_app_config(CHARACTER_ALIASES_PATH)
                except OSError as error:
                    _refuse_unreadable_aliases(error)
                logger.warning('Kept the unreadable character aliases in %s', os.path.basename(kept))
            atomic_json_write(cleaned, CHARACTER_ALIASES_PATH, allow_nonatomic_fallback=False)
    return {"status": "saved", "count": len(cleaned)}


def build_cast_list_command(input_file, path, settings, strip_front_matter=True):
    from cast_list_settings import get_cast_list_cli_args
    # path was keyed by captured source bytes; the child refuses a later edit.
    command = [sys.executable, "-u", "cast_list.py", input_file, "--out", path,
               "--source-sha256", Path(path).stem, *get_cast_list_cli_args(settings)]
    if not strip_front_matter:
        command.append("--no-strip-front-matter")
    return command


class CastListUpdate(BaseModel):
    cast: List[Dict[str, Any]] = Field(max_length=2000)
    expected_cast_sha256: Optional[str] = Field(default=None, pattern=r"^([0-9a-f]{64})?$")


def get_current_cast_list_target():
    """-> (input file, its cast-list path) for the book selected on the Script tab."""
    state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
    input_file = state.get("input_file_path") if isinstance(state, dict) else None
    if not input_file or not os.path.isfile(input_file):
        raise AppError(400, 'No input file selected', key='error.generation.no_input')
    return input_file, get_cast_list_path(input_file, DATA_DIR)


@router.post("/api/cast_list/build")
async def build_cast_list_endpoint(background_tasks: BackgroundTasks,
                                   request: Optional[CastListBuildRequest] = None):
    """Ask the model for everyone who speaks in the selected book, unnamed people
    included, and save it where generation will find it (#653)."""
    input_file, path = await asyncio.to_thread(get_current_cast_list_target)
    settings = await asyncio.to_thread(resolve_cast_build_settings, request)
    cmd = build_cast_list_command(input_file, path, settings,
                                  request.strip_front_matter if request is not None else True)
    schedule_claimed_background_task(background_tasks, "cast_list", run_process, cmd, "cast_list")
    return {"status": "started"}


@router.post("/api/cast_list/cancel")
async def cast_list_cancel():
    return _cancel_task("cast_list", "No cast list is being built.", "Cast list build already exited.")


def get_saved_cast_identity_collisions(document):
    """Review rows for a saved cast, or [] when generation would refuse the file.

    The editor still shows a saved file generation would refuse, so a refusal
    here means only that there is no collision report to add (#2468)."""
    from three_pass_generate import get_cast_from_data
    try:
        return get_cast_from_data(document)["identity_collisions"]
    except (TypeError, ValueError):
        return []


def _read_cast_file_snapshot(path):
    """Read one consistent (raw_bytes, parsed_document) snapshot of a cast list file."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return None, None
    document = safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, content=raw,
                              default=None, raise_on_recursion=True)
    return raw, document


def get_current_cast_list():
    _, path = get_current_cast_list_target()
    raw, document = _read_cast_file_snapshot(path)
    if not isinstance(document, dict) or not isinstance(document.get("cast"), list):
        # A damaged file still needs its digest, or the next save looks like a conflict with another tab.
        return {"cast": None} if raw is None else {"cast": None, "cast_sha256": hashlib.sha256(raw).hexdigest()}
    provenance = document.get("provenance") or {}
    result = {"cast": document["cast"], "count": len(document["cast"]),
              "written": provenance.get("edited") or provenance.get("written"),
              "edited": bool(provenance.get("edited")),
              "cast_sha256": hashlib.sha256(raw).hexdigest()}
    collisions = get_saved_cast_identity_collisions(document)
    if collisions:
        result["identity_collisions"] = collisions
    if is_cast_from_older_builder(document.get("provenance")):
        result["built_by_older_version"] = True
    return result


@router.get("/api/cast_list")
async def get_cast_list():
    """Return the selected book's cast list, or {"cast": null} if absent.

    Includes cast_sha256 for optimistic concurrency, identity_collisions when
    validation reports accent-fold conflicts, and built_by_older_version when
    an older version built the list.
    """
    with translate_book_storage_errors():
        return await asyncio.to_thread(get_current_cast_list)


def get_saved_cast_rows(document):
    """The names in a saved cast, or [] when we cannot read and write the whole snapshot."""
    from three_pass_generate import get_cast_from_data
    try:
        groups = get_cast_from_data(document)["alias_groups"]
        # JSON can contain an escaped lone surrogate. Copying it would prevent the editor from repairing the cast.
        for group in groups:
            for label in group:
                label.encode("utf-8")
        return [{"name": name, "aliases": aliases} for name, *aliases in groups]
    except (TypeError, ValueError):
        return []


def save_current_cast_list(update: CastListUpdate):
    from three_pass_generate import get_cast_alias_pairs
    _, path = get_current_cast_list_target()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        # Read the provenance being carried forward under the same lock as the
        # write, or a delete or build between them is overwritten by stale data.
        with file_lock(path):
            raw, loaded = _read_cast_file_snapshot(path)
            current_sha256 = hashlib.sha256(raw).hexdigest() if raw is not None else ""
            if update.expected_cast_sha256 is not None and update.expected_cast_sha256 != current_sha256:
                raise AppError(
                    409,
                    "The saved cast list changed since it was loaded. Reload the latest cast list or confirm overwriting it.",
                    key="error.cast_list.save_conflict",
                    data={"cast_sha256": current_sha256 or None},
                )
            previous = loaded if loaded is not None else {}
            provenance = dict((previous.get("provenance") or {}) if isinstance(previous, dict) else {})
            provenance["edited"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            # The Voices tab compares with the rows of the build to find each name that the user gave to somebody (#4690).
            # For a cast that an older version of the app edited, the rows of that edit are the oldest that exist.
            if provenance.get("dropped_aliases") and "built_cast" not in provenance and (rows := get_saved_cast_rows(previous)):
                provenance["built_cast"] = rows
            collisions = save_cast_list(path, update.cast, provenance, lock=False, kept=get_cast_alias_pairs(previous))
            saved_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (ValueError, RecursionError) as exc:
        raise HTTPException(status_code=400, detail=f"Cast list refused: {exc}") from exc
    result = {"status": "saved", "count": len(update.cast), "cast_sha256": saved_sha256}
    if collisions:
        result["identity_collisions"] = collisions
    if is_cast_from_older_builder(provenance):
        result["built_by_older_version"] = True
    return result


@router.post("/api/cast_list")
async def save_cast_list_endpoint(update: CastListUpdate):
    """Save a hand-edited cast list that passes generation validation.

    Validates expected_cast_sha256 when provided (returning 409 on conflict),
    and includes cast_sha256, identity_collisions when validation reports
    accent-fold conflicts, and built_by_older_version when an older version
    built the edited list.
    """
    with translate_book_storage_errors():
        return await asyncio.to_thread(save_current_cast_list, update)


def delete_current_cast_list():
    _, path = get_current_cast_list_target()
    if not os.path.isfile(path):
        return {"status": "deleted"}
    with file_lock(path):
        Path(path).unlink(missing_ok=True)
    return {"status": "deleted"}


@router.delete("/api/cast_list")
async def delete_cast_list():
    return await asyncio.to_thread(delete_current_cast_list)


@router.post("/api/review_script/batch/start")
async def review_script_batch_start(request: BatchReviewRequest, background_tasks: BackgroundTasks):
    """Review multiple saved scripts from the Scripts library, in place.
    A shared alias registry keeps merged character names consistent across the batch."""
    return await asyncio.to_thread(_with_review_startup, "batch_review", _start_batch_review, request, background_tasks)


def get_unique_batch_script_names(names):
    """Deduplicate requested books by their canonical saved destination.

    ``secure_filename`` and platform case/inode aliasing can map several names
    onto one saved-book file. Counting them separately would review the same
    file twice and double-count its changes. The first spelling is kept so
    user-facing messages do not change.
    """
    unique = []
    seen = set()
    for name in dict.fromkeys(names):
        safe_name = secure_filename(name)
        destination = (get_saved_book_destination_path(os.path.join(SCRIPTS_DIR, f"{safe_name}.json"))
                       if safe_name else None)
        if destination is not None and destination in seen:
            continue
        if destination is not None:
            seen.add(destination)
        unique.append(name)
    return unique


def _start_batch_review(request, background_tasks):
    dedupe, discover, bidirectional = _resolve_batch_review_options(request)
    effective_options = {"bidirectional": bidirectional,
                         "find_nicknames": discover, "dedupe_speakers": dedupe}
    check_global_gpu_lock("batch_review")
    if not request.script_names:
        raise HTTPException(status_code=400, detail="No scripts selected.")
    raise_if_saved_book_journal_invalid(SCRIPTS_DIR)

    _, window = get_validated_context_setting(
        CONTEXT_MODE_ENTRIES, request.context_window, 0, minimum=0)

    names = get_unique_batch_script_names(request.script_names)
    total = len(names)
    pending: dict[str, Any] = {
        "tasks": [{"name": name, "status": "pending"} for name in names],
        "current_task_idx": -1, "current_pass": None,
        "totals_fwd": _new_review_totals(), "totals_bwd": _new_review_totals(),
        "aliases_fwd": [], "aliases_bwd": [], "diff_pool": {"text": [], "speaker": []},
        "logs": [], "artifacts": [], "start_time": None, "run_id": None,
    }

    def _run():
        state: dict[str, Any] = process_state["batch_review"]
        state.setdefault("tasks", pending["tasks"])
        with ensure_queued_books_end_with_batch(state):
            _run_queued_books(state)
        state["running"] = False

    def _run_queued_books(state):
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
            pass
        prefix = "bidirectional " if bidirectional else ""
        _init_batch_state(state,
                          [f"Starting {prefix}batch review of {total} script(s)..."],
                          pending["tasks"])

        # One full on-disk log for the whole batch (in-memory list is a capped tail)
        log_path = _init_task_log("batch_review")

        # One shared registry for the whole batch so canonical names align across books
        registry_path = CHARACTER_ALIASES_PATH if dedupe else None
        source_paths = []

        def _process_book_unlocked(i: int, name: str, tag: str = "") -> bool:
            """Discover + review one book in place. Returns False to stop the batch (cancel)."""
            state["current_task_idx"] = i
            orig_status = state["tasks"][i].get("status")
            state["tasks"][i]["status"] = "running"
            state["tasks"][i].pop("failure_message", None)
            state["tasks"][i].pop("failure_kind", None)

            safe_name = secure_filename(name)
            if not safe_name:
                state["logs"].append(f"--- [{i+1}/{total}]{tag} Skipping — invalid name: {name} ---")
                state["tasks"][i]["status"] = "failed"
                return True
            script_path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
            if not os.path.exists(script_path):
                state["logs"].append(f"--- [{i+1}/{total}]{tag} Skipping — not found: {name} ---")
                state["tasks"][i]["status"] = "failed"
                return True

            # Rewriting a saved script that is also the active source would
            # invalidate the active book's identity and could discard edits.
            # Refuse before discovery, checkpoints, or voice settings change;
            # the child rechecks under the publication lock.
            from script_selection_binding import saved_script_is_active_source
            try:
                with ensure_book_state(DATA_DIR):
                    active_source = saved_script_is_active_source(DATA_DIR, script_path)
            except (OSError, ValueError, TimeoutError):
                state['logs'].append(f'[{i+1}]{tag} Cannot verify active book; {name} was not reviewed.')
                state['tasks'][i]['status'] = 'failed'
                return True
            if active_source:
                state['logs'].append(f'[{i+1}]{tag} {name} is currently loaded; switch books before reviewing it.')
                state['tasks'][i]['status'] = 'failed'
                return True

            state["logs"].append(f"--- [{i+1}/{total}]{tag} Reviewing '{name}' ---")
            if script_path not in source_paths:
                source_paths.append(script_path)

            # Optional nickname discovery first, accumulating into the shared series registry
            if discover and registry_path:
                state["logs"].append(f"[{i+1}]{tag} Discovering nicknames...")
                nick_cmd = [
                    sys.executable, "-u",
                    os.path.join(BASE_DIR, "find_nicknames.py"),
                    "--input", script_path,
                    "--aliases-file", registry_path,
                    "--append",
                ]
                nick_rc, nick_lines = _stream_subprocess_to_logs(nick_cmd, BASE_DIR, state, log_prefix=f"[{i+1}] ", log_file=log_path)
                if state.get("cancel"):
                    state["tasks"][i]["status"] = "cancelled"
                    return False
                if nick_rc != 0:
                    state["tasks"][i]["status"] = "failed"
                    state["logs"].append(f"[{i+1}]{tag} Nickname discovery failed (exit {nick_rc}): {name}")
                    return True
                new_aliases = _extract_new_aliases(nick_lines)
                if new_aliases:
                    state["tasks"][i]["aliases_found"] = new_aliases
                    bucket = state["aliases_bwd"] if tag == " [bwd]" else state["aliases_fwd"]
                    for a in new_aliases:
                        bucket.append({**a, "book": name})
                    state["logs"].append(
                        f"[{i+1}]{tag} New alias(es): " +
                        ", ".join(f"'{a['variant']}' -> '{a['canonical']}'" for a in new_aliases)
                    )

            # Ordinary retries keep their checkpoint: the child validates its
            # execution and input identity (including --review-pass) before
            # resuming, and discards a checkpoint it cannot bind. Only an
            # explicit Start over retires progress before model work.
            if request.start_over and tag != " [bwd]":
                discard_review_progress(script_path)

            cmd = [
                sys.executable, "-u",
                os.path.join(BASE_DIR, "review_script.py"),
                "--input", script_path,
                "--output", script_path,
            ]
            if window > 0:
                cmd += ["--context-window", str(window)]
            cmd += get_review_force_args(request.force_review or request.start_over, backward=tag == " [bwd]")
            if registry_path is not None:
                cmd += ["--dedupe-speakers", "--alias-registry", registry_path]
                companion = os.path.join(SCRIPTS_DIR, f"{safe_name}.voice_config.json")
                if os.path.exists(companion):
                    cmd += ["--remap-voice-config", companion]

            rc, own_lines = _stream_subprocess_to_logs(cmd, BASE_DIR, state, log_prefix=f"[{i+1}] ", log_file=log_path)

            if state.get("cancel"):
                state["tasks"][i]["status"] = "cancelled"
                return False
            elif rc == 0:
                # Bidirectional runs review each book twice (forward, then backward); keep
                # each pass's stats/diffs separate so the per-book breakdown doesn't lose
                # the first pass's results when the second pass overwrites them.
                pass_key = "bwd" if tag == " [bwd]" else "fwd"
                stats = _extract_review_stats(own_lines)
                if stats is None:
                    # rc == 0 but the summary line is missing/malformed - we
                    # genuinely don't know whether this book finished cleanly
                    # or hit a VRAM abort with no recorded summary. Treat as
                    # incomplete rather than silently calling it "done".
                    state["tasks"][i]["status"] = "incomplete"
                elif _review_is_incomplete(stats):
                    # The reviewer bailed out early to avoid an OOM; entries past the
                    # abort point or failed batches were left unreviewed, and a checkpoint
                    # may remain on disk for a future resume. Don't report this book as done.
                    state["tasks"][i]["status"] = "incomplete"
                elif tag == " [bwd]" and orig_status != "done":
                    state["tasks"][i]["status"] = orig_status
                else:
                    state["tasks"][i]["status"] = "done"
                if stats:
                    state["tasks"][i][f"stats_{pass_key}"] = stats
                    totals = state["totals_bwd"] if tag == " [bwd]" else state["totals_fwd"]
                    combined = _combine_pass_stats(totals, stats)
                    combined['books_done'] = totals['books_done'] + 1
                    totals.update(combined)
                    state["logs"].append(_format_book_summary(i, total, tag, name, stats))
                else:
                    # The subprocess exited 0 but its "Review complete: X -> Y
                    # entries" summary line wasn't found - surface this rather
                    # than silently recording no stats for an otherwise "done" book.
                    state["logs"].append(
                        f"[{i+1}]{tag} Warning: '{name}' finished but no summary "
                        "stats were found in its output."
                    )
                highlights = _extract_diff_highlights(own_lines)
                failures = _extract_failed_sections(own_lines)
                if failures["sections"]:
                    state["tasks"][i][f"failures_{pass_key}"] = failures
                if highlights["text_rewrites"] or highlights["speaker_changes"]:
                    state["tasks"][i][f"diffs_{pass_key}"] = highlights
                    state["diff_pool"] = get_batch_review_highlights({
                        "text": state["diff_pool"]["text"] + [
                            {**item, "book": name} for item in highlights["text_rewrites"]],
                        "speaker": state["diff_pool"]["speaker"] + [
                            {**item, "book": name} for item in highlights["speaker_changes"]],
                    })
            else:
                state["tasks"][i]["status"] = "failed"
                failure = _extract_review_failure(own_lines)
                if failure:
                    state["tasks"][i]["failure_message"] = failure["message"]
                    if failure["kind"]:
                        state["tasks"][i]["failure_kind"] = failure["kind"]
                state["logs"].append(f"[{i+1}]{tag} Failed (exit {rc}): {name}")
            return True

        def _process_book(i: int, name: str, tag: str = "") -> bool:
            # The batch owns its destination for its entire lifetime. The
            # child takes the short-lived saved-book and file locks at commit
            # and refuses if its exact input changed during inference.
            return _process_book_unlocked(i, name, tag)

        # Forward pass (reading order)
        state["current_pass"] = "fwd"
        if bidirectional:
            state["logs"].append("=== Forward pass (reading order) ===")
        for i, name in enumerate(names):
            if state["cancel"]:
                state["logs"].append("Batch review cancelled.")
                break
            if not _process_book(i, name, tag=" [fwd]" if bidirectional else ""):
                break

        state["logs"].append(_format_pass_summary(
            "Forward pass" if bidirectional else "Batch review",
            state["totals_fwd"], state["aliases_fwd"], show_aliases=discover))

        # Backward pass — re-scan from the end so early books get discovery seeded with the
        # now-complete series registry (catches references that only resolve later in the series).
        if bidirectional and not state["cancel"]:
            state["logs"].append("=== Backward pass (hindsight: re-scanning from the end) ===")
            state["current_pass"] = "bwd"
            for i in range(total - 1, -1, -1):
                if state["cancel"]:
                    state["logs"].append("Batch review cancelled.")
                    break
                forward_task = state["tasks"][i]
                if (forward_task.get("status") != "done" or not forward_task.get("stats_fwd")):
                    state["logs"].append(
                        f"[{i+1}/{total}] [bwd] Skipping hindsight pass: {names[i]} has no verified complete forward review.")
                    continue
                if not _process_book(i, names[i], tag=" [bwd]"):
                    break

            state["logs"].append(_format_pass_summary(
                "Backward pass (hindsight)", state["totals_bwd"], state["aliases_bwd"], show_aliases=discover))

            overall_totals = _combine_pass_totals(state)
            overall_aliases = state["aliases_fwd"] + state["aliases_bwd"]
            state["logs"].append(_format_pass_summary("Overall", overall_totals, overall_aliases, show_aliases=discover))

        if state.get("cancel"):
            ensure_queued_books_cancelled(state)

        report_path = _write_batch_review_report(state, names, bidirectional, discover)
        if report_path:
            state["artifacts"].append({
                "artifact_path": report_path,
                "kind": "batch_review_report",
                "source_paths": source_paths,
                "config_path": CONFIG_PATH,
            })
            state["logs"].append(f"Wrote batch review report: {os.path.relpath(report_path, ROOT_DIR)}")

        incomplete_count = sum(1 for task in state["tasks"] if task.get("status") == "incomplete")
        if incomplete_count:
            state["logs"].append(
                f"Batch review finished with {incomplete_count} incomplete "
                f"book(s); re-run those reviews to finish them.")
        else:
            state["logs"].append("Batch review finished.")

    destinations = [os.path.join(SCRIPTS_DIR, f"{secure_filename(name)}.json")
                    for name in names if secure_filename(name)]
    trace: Any = REVIEW_STARTUP.get()
    def traced_run():
        return trace.call('worker', _run) if trace else _run()
    claim_id = reserve_background_task('batch_review', saved_destinations=destinations)
    try:
        with contextlib.ExitStack() as admission:
            if request.start_over:
                admission.enter_context(ensure_book_state(DATA_DIR))
                _require_review_restart_book(request)
            register_claimed_background_task(background_tasks, 'batch_review', claim_id,
                                            _run_claimed_background_task, 'batch_review', traced_run)
    except BaseException:
        release_gpu_task_claim('batch_review', claim_id, pending_only=True)
        raise
    # BackgroundTasks starts after the response. Publish one coherent new-run
    # view here so polling cannot pair new options with the previous tasks.
    batch_state: dict[str, Any] = process_state["batch_review"]
    batch_state.update(pending, **effective_options)
    return {"status": "started", "task_count": total, **effective_options}


@router.post("/api/review_script/batch/cancel")
async def review_script_batch_cancel():
    return _batch_cancel_helper("batch_review")


@router.post("/api/review_script/batch/pause")
async def review_script_batch_pause():
    return _pause_task("batch_review", "No batch review is currently running.",
                        "Batch review is starting up, retry in a moment.",
                        "Batch review")


@router.post("/api/review_script/batch/resume")
async def review_script_batch_resume():
    return _resume_task("batch_review", "No batch review is currently running.",
                         "Batch review")
