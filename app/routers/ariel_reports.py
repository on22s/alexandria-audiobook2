"""Report viewing, explanation, and review checkpoint routes for the Editor."""
import asyncio
import os
from diagnostics import get_task_failure_text
from review_report import get_review_report_info, apply_review_report_explanation
from completed_review_receipt import get_review_progress_paths
from book_state_transaction import ensure_book_state
from voice_storage import raise_book_fault
from typing import Any, Optional
from core import (
    ScriptJSONRoute,
    DATA_DIR,
    REPORTS_DIR,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    _llm_summarize_report,
    _is_evidence_bound_summary,
    schedule_claimed_background_task,
    process_state,
    set_running_task_flag,
)
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from generation_checkpoint_deltas import load_generation_checkpoint_document
from generation_checkpoint_shards import get_generation_checkpoint_artifacts
from utils import is_path_inside

router = APIRouter(route_class=ScriptJSONRoute)


## ── Saved Scripts ──────────────────────────────────────────────
@router.get("/api/reports")
async def list_reports():
    return await asyncio.to_thread(_get_reports)


def _get_report_path(filename: str):
    """Resolve one regular Markdown report within the configured report root."""
    if (os.path.basename(filename) != filename or "\\" in filename or "\0" in filename
            or not filename.endswith(".md")):
        raise HTTPException(status_code=400, detail="Invalid report filename.")
    filepath = os.path.realpath(os.path.join(REPORTS_DIR, filename))
    if not is_path_inside(filepath, REPORTS_DIR):
        raise HTTPException(status_code=400, detail="Invalid report path.")
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Report not found.")
    return filepath


def _get_reports():
    """List all generated review reports in the reports/ directory, newest first."""
    if not os.path.isdir(REPORTS_DIR):
        return []
    reports = []
    for f in os.listdir(REPORTS_DIR):
        if not f.endswith(".md"):
            continue
        try:
            filepath = _get_report_path(f)
            entry = {
                "filename": f,
                "type": ("batch" if f.startswith("batch_review_")
                         else "pauses" if f.startswith("comma_pauses_") else "review"),
                "mtime": os.path.getmtime(filepath),
                "size": os.path.getsize(filepath),
            }
        except (OSError, HTTPException):
            # File vanished between listdir and stat (concurrent delete) - skip it.
            continue
        entry["can_explain"] = False
        try:
            entry["can_explain"] = not get_review_report_info(filepath)["incomplete"]
        except (OSError, ValueError):
            # Legacy, edited and incomplete records remain readable in the list.
            pass
        reports.append(entry)
    reports.sort(key=lambda r: r["mtime"], reverse=True)
    return reports


@router.get("/api/reports/{filename}")
async def get_report(filename: str):
    return await asyncio.to_thread(_get_report_response, filename)


@router.post("/api/reports/{filename}/explain")
async def explain_report(filename: str, background_tasks: BackgroundTasks):
    filepath = _get_report_path(filename)
    try:
        info = await asyncio.to_thread(get_review_report_info, filepath)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if info["incomplete"]:
        raise HTTPException(status_code=409, detail="Incomplete reviews retain their deterministic summary")

    def run():
        from manual_llm_context import ManualRequestCancelled, apply_manual_cancellation
        state: dict[str, Any] = process_state["report_explanation"]
        state.update(status="running", filename=filename, error=None, logs=[])
        try:
            if state.get("cancel"):
                state["status"] = "cancelled"
                return
            with apply_manual_cancellation(lambda: state.get("cancel")):
                candidate = _llm_summarize_report(info["content"])
            if state.get("cancel"):
                state["status"] = "cancelled"
                return
            if not candidate or not _is_evidence_bound_summary(candidate):
                raise ValueError("Explanation unavailable or unsupported; the original report was retained")
            apply_review_report_explanation(filepath, info["sha256"], candidate)
            state["status"] = "done"
            state["logs"].append("Report explanation saved")
        except ManualRequestCancelled:
            state["status"] = "cancelled"
        except Exception as exc:
            state["status"] = "failed"
            state["error"] = get_task_failure_text(exc)
            state["logs"].append(f"Report explanation failed: {type(exc).__name__}")

    run_id = schedule_claimed_background_task(background_tasks, "report_explanation", run)
    state: dict[str, Any] = process_state["report_explanation"]
    state.update(run_id=run_id, filename=filename, status="pending", error=None, logs=[])
    return {"status":"started", "filename":filename, "run_id":run_id}


class ReportExplanationCancelRequest(BaseModel):
    run_id: str


@router.post("/api/reports/explanation/cancel")
async def cancel_report_explanation(request: ReportExplanationCancelRequest):
    state = process_state["report_explanation"]
    if not state["running"] or state.get("run_id") != request.run_id:
        raise HTTPException(status_code=409, detail="This explanation run is no longer active")
    set_running_task_flag(state, "cancel")
    return {"status":"cancel_requested"}


def _get_report_response(filename: str):
    """Return the raw Markdown contents of a generated report."""
    filepath = _get_report_path(filename)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    return PlainTextResponse(content, media_type="text/markdown")


def _summarize_review_checkpoint(path: str) -> Optional[dict]:
    """Summarize a *.review_checkpoint.json for the UI: how far it got and where
    a resumed review would pick up. Returns None if the file isn't a usable
    checkpoint."""
    try:
        data = load_generation_checkpoint_document(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "completed_batches" not in data:
        return None
    completed = data.get("completed_batches")
    total = data.get("total_batches", 0)
    failed = data.get("failed_batches")
    batch_lengths = data.get("batch_lengths")
    stats = data.get("total_stats")
    corrected = data.get("all_corrected")
    # Legacy optional null fields still mean no progress; other shapes cannot
    # safely support arithmetic, sorting, or the UI's entry counts.
    completed = 0 if completed is None else completed
    total = 0 if total is None else total
    failed = [] if failed is None else failed
    batch_lengths = [] if batch_lengths is None else batch_lengths
    stats = {} if stats is None else stats
    corrected = [] if corrected is None else corrected
    if (not isinstance(completed, int) or not isinstance(total, int)
            or not isinstance(failed, list)
            or any(not isinstance(batch, int) for batch in failed)
            or not isinstance(batch_lengths, list)
            or not isinstance(stats, dict) or not isinstance(corrected, list)):
        return None
    failed = sorted(failed)
    # Mirror load_checkpoint's rewind: a failed batch (with full batch_lengths
    # coverage) rewinds the resume point back to the first failed batch.
    resume_from_batch = completed + 1
    if failed and len(batch_lengths) == completed:
        resume_from_batch = failed[0]
    try:
        mtime = os.path.getmtime(path)
        for directory in get_generation_checkpoint_artifacts(path)[1:]:
            mtime = max(mtime, os.path.getmtime(directory))
    except FileNotFoundError:
        return None
    return {
        "completed_batches": completed,
        "total_batches": total,
        "resume_from_batch": resume_from_batch,
        "entries_done": len(corrected),
        "batch_size": data.get("batch_size"),
        "context_window": data.get("context_window"),
        "failed_batches": failed,
        "batches_skipped_vram": stats.get("batches_skipped_vram", 0),
        "text_changed": stats.get("text_changed", 0),
        "speaker_changed": stats.get("speaker_changed", 0),
        "mtime": mtime,
    }


@router.get("/api/review/checkpoints")
async def list_review_checkpoints():
    """List saved review checkpoints (what's done + where a re-run resumes), plus
    the live pass/order if a batch review is currently running."""
    try:
        out, book_token = await asyncio.to_thread(_get_review_checkpoint_snapshot)
    except (ValueError, OSError, RecursionError) as error:
        raise_book_fault(error)
        raise

    # Live pass/order while a bidirectional batch is mid-flight.
    bstate: dict[str, Any] = process_state.get("batch_review", {})
    live = None
    if bstate.get("running"):
        live = {
            "bidirectional": bstate.get("bidirectional", False),
            "current_pass": bstate.get("current_pass"),  # "fwd" / "bwd" / None
            "current_task_idx": bstate.get("current_task_idx"),
            "tasks": [
                {"name": t.get("name"), "status": t.get("status")}
                for t in bstate.get("tasks", []) if isinstance(t, dict)
            ],
        }
    return {"checkpoints": out, "live": live, "book_token": book_token}


def _get_review_checkpoint_snapshot():
    from book_state_transaction import get_book_operation_token
    with ensure_book_state(DATA_DIR):
        return _get_review_checkpoint_rows(), get_book_operation_token(DATA_DIR)


def _get_review_checkpoint_rows():
    out = []
    suffix = get_review_progress_paths('')[0]

    active_cp = get_review_progress_paths(SCRIPT_PATH)[0]
    if os.path.exists(active_cp):
        s = _summarize_review_checkpoint(active_cp)
        if s:
            out.append({"book": "(active script)", **s})

    if os.path.isdir(SCRIPTS_DIR):
        for f in sorted(os.listdir(SCRIPTS_DIR)):
            if not f.endswith(suffix):
                continue
            book = f[:-len(suffix)]
            if book.endswith(".json"):
                book = book[:-5]  # "{name}.json.review_checkpoint.json" -> "{name}"
            s = _summarize_review_checkpoint(os.path.join(SCRIPTS_DIR, f))
            if s:
                out.append({"book": book, **s})

    out.sort(key=lambda c: c.get("mtime") or 0, reverse=True)

    return out
