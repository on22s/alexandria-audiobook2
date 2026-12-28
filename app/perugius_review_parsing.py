"""Task progress/ETA parsing and review-summary stat combination helpers.

Lowest layer of the core.py split (#4261); imports no sibling core modules.
"""
import time
from typing import Optional

from lazy_regex import lazy_compile

__all__ = [
    "ETA_TASKS",
    "NICKNAME_EVIDENCE_MARKER",
    "SPEAKER_MERGE_MARKER",
    "_ALIAS_HEADER_RE",
    "_ALIAS_LINE_RE",
    "_DIFF_PREVIEW_RE",
    "_ETA_LINE_RE",
    "_FAILED_SECTIONS_RE",
    "_MAX_REVIEW_FAILURE_MESSAGE_CHARS",
    "_NICKNAME_EVIDENCE_RE",
    "_PROGRESS_RE",
    "_REVIEW_DISPOSITION_RE",
    "_REVIEW_ENTRIES_RE",
    "_REVIEW_FAILURE_RE",
    "_REVIEW_SUMMARY_PATTERNS",
    "_RUN_ONLY_MARKERS",
    "_combine_pass_stats",
    "_combine_pass_totals",
    "_compute_eta",
    "_has_partial_review_labels",
    "_new_review_totals",
    "_review_is_incomplete",
    "get_review_accounting_warning",
]


# review_script.dedupe_speakers prints one line per model call prefixed with
# this marker, after the review's own last "Reviewing batch N/N" line - the
# finished batch count that otherwise stays the newest progress marker for
# the whole, potentially long, merge call. One definition, used by the
# producers (review_script.py) and every reader (_compute_eta here,
# routers/script.py's stage hint, static/js/app-eris-task-polling.js's ACTIVITY_MARKER).
SPEAKER_MERGE_MARKER = "Merging duplicate names:"
# find_nicknames.py prints each alias's evidence on one line with this marker.
# The evidence often quotes the book, so the line stays out of the task log
# and goes to the alias editor or batch review report (#2868, #2897).
NICKNAME_EVIDENCE_MARKER = "NICKNAME_EVIDENCE_JSON"

_PROGRESS_RE = lazy_compile(r'(\d+)\s*/\s*(\d+)')
# The three-pass pipeline prints its own estimate after every finished unit
# (three_pass_generate.RunProgress.eta_line): it knows the plan, the actual
# counts and the call rate, which this tail scan cannot. Its fixed tail is
# what is read; the text before it is shown as the progress string.
_ETA_LINE_RE = lazy_compile(r'^ETA: (.*?) \[eta_seconds=(\d+) fraction=([0-9.]+)\]\s*$')

# Tasks worth surfacing a progress/ETA estimate for, most-relevant first.
ETA_TASKS = [
    ("batch_review", "Batch review"),
    ("batch_script", "Batch script generation"),
    ("voicelab", "Voice Lab"),
    ("script", "Script generation"),
    ("review", "Script review"),
    ("nicknames", "Nickname discovery"),
    ("audio", "Audio generation"),
]


def _compute_eta(state: dict) -> dict:
    """Best-effort progress fraction + ETA for a running task.

    Combines wall-clock elapsed time since the task started with the most
    recent "current/total" marker found in its logs (e.g. "Reviewing batch
    71/104", "Progress: 12/40"). For batch tasks (tasks + current_task_idx),
    the per-item log progress is folded in as a fraction of the current item,
    so a 58-book batch reports overall progress rather than just the current
    book's.
    """
    start = state.get("start_time")
    if not start:
        return {"elapsed_seconds": None, "eta_seconds": None, "progress": None, "fraction": None}
    elapsed = time.time() - start

    sub_fraction = 0.0
    sub_progress = None
    pipeline_eta = None
    merge_stage = False
    tail = state.get("logs", [])[-30:]
    # The pipeline's own line wins over any N/M marker after it ("chunk 5/5
    # done" would otherwise read as 100% between two ETA lines).
    for line in reversed(tail):
        m = _ETA_LINE_RE.match(line.strip())
        if m:
            sub_progress = m.group(1)
            sub_fraction = min(1.0, max(0.0, float(m.group(3))))
            pipeline_eta = float(m.group(2))
            break
    for line in reversed(tail if pipeline_eta is None else []):
        if "VRAM" in line:
            # The VRAM watchdog prints lines like "(10.5/12.0 GB)" which can
            # otherwise be mistaken for a "current/total" progress marker.
            continue
        stripped = line.strip()
        if stripped.startswith("---") or stripped.startswith(">>>") or stripped.startswith("==="):
            # Per-book banner/summary lines (e.g. "--- [4/10] Reviewing
            # '...' ---" or ">>> [4/10] '...' done: ... <<<") also match
            # N/M but describe book-level progress, not the current item's
            # sub-batch progress.
            continue
        if SPEAKER_MERGE_MARKER in stripped:
            # The alias-merge stage runs after the last review batch, so its
            # own marker is what the run is doing now - not the frozen
            # "Reviewing batch 5/5" behind it (#2037). It is one long model
            # call whose own count is the stage's unit, so the whole line is
            # the progress text and the review fraction stays complete.
            # Batch review prefixes each book's lines ("[2] ..."), hence `in`
            # rather than a prefix test.
            merge_stage = True
            sub_fraction = 1.0
            sub_progress = stripped
            break
        m = _PROGRESS_RE.search(line)
        if m:
            cur, tot = int(m.group(1)), int(m.group(2))
            if 0 < cur <= tot:
                sub_fraction = cur / tot
                sub_progress = f"{cur}/{tot}"
                break
            # Not a valid "current/total" marker (e.g. cur == 0 or cur > tot) -
            # keep scanning earlier lines for one that is.

    tasks = state.get("tasks")
    idx = state.get("current_task_idx")
    if tasks and idx is not None and idx >= 0:
        num_items = len(tasks)
        if state.get("bidirectional"):
            # A bidirectional batch processes every book twice (forward, then
            # backward). current_task_idx counts down during the backward
            # pass, so map it onto the second half of the overall range to
            # keep progress/ETA monotonically increasing.
            total_items = num_items * 2
            if state.get("current_pass") == "bwd":
                position = total_items - 1 - idx
                # Book number matches the per-book log lines elsewhere
                # (e.g. "--- [{i+1}/{total}] Reviewing ... ---"), which use
                # idx + 1 in both passes - not a reversed countdown.
                progress = f"item {idx + 1}/{num_items} (pass 2/2)"
            else:
                position = idx
                progress = f"item {idx + 1}/{num_items} (pass 1/2)"
        else:
            total_items = num_items
            position = idx
            progress = f"item {idx + 1}/{total_items}"
        fraction = (position + sub_fraction) / total_items
        fraction = min(1.0, max(0.0, fraction))
        # Ensure fraction never decreases (protects against unexpected idx behavior)
        last_fraction = state.get("_last_eta_fraction", 0.0)
        if fraction < last_fraction:
            # If fraction went backwards, clamp it to the last known value
            fraction = last_fraction
        state["_last_eta_fraction"] = fraction
        if sub_progress:
            progress += f" ({sub_progress})"
    else:
        fraction = sub_fraction or None
        progress = sub_progress

    eta_seconds = None
    single_item = not (tasks and idx is not None and idx >= 0)
    if pipeline_eta is not None and single_item:
        eta_seconds = pipeline_eta
    elif merge_stage and single_item:
        # One model call of unknown length: a fraction of 1.0 would report
        # "about 0s left" while it is still running, so report no estimate
        # and let the activity row say it is waiting on the model.
        eta_seconds = None
    elif fraction and fraction > 0.001:  # Avoid enormous ETAs at start
        eta_seconds = elapsed * (1 - fraction) / fraction
    return {"elapsed_seconds": elapsed, "eta_seconds": eta_seconds, "progress": progress, "fraction": fraction}


_REVIEW_ENTRIES_RE = lazy_compile(r'Review (complete|incomplete):\s*(\d+)\s*->\s*(\d+)\s*entries')
_REVIEW_SUMMARY_PATTERNS = {
    "text_changed": lazy_compile(r'Text changed:\s*(\d+)'),
    "speaker_changed": lazy_compile(r'Speaker changed:\s*(\d+)'),
    "instruct_changed": lazy_compile(r'Instruct changed:\s*(\d+)'),
    "annotations_changed": lazy_compile(r'Annotations changed:\s*(\d+)'),
    "entries_changed": lazy_compile(r'Entries changed:\s*(\d+)'),
    "entries_added": lazy_compile(r'Entries added:\s*(\d+)'),
    "entries_removed": lazy_compile(r'Entries removed:\s*(\d+)'),
    "narrators_merged": lazy_compile(r'Narrators merged:\s*(\d+)'),
    "speakers_merged": lazy_compile(r'Speakers merged:\s*(\d+)'),
    "batches_failed": lazy_compile(r'Batches failed:\s*(\d+)'),
    "batches_skipped_vram": lazy_compile(r'Batches skipped \(low GPU VRAM\):\s*(\d+)'),
    "total_changes": lazy_compile(r'Total changes:\s*(\d+)'),
}
_ALIAS_HEADER_RE = lazy_compile(r'Found \d+ nickname/alias mapping')
_ALIAS_LINE_RE = lazy_compile(r"'(.+?)'\s*->\s*'(.+?)'\s*$")
_NICKNAME_EVIDENCE_RE = lazy_compile(NICKNAME_EVIDENCE_MARKER + r':\s*(\{.*\})\s*$')
_DIFF_PREVIEW_RE = lazy_compile(r'DIFF_PREVIEW_JSON:\s*(\{.*\})\s*$')
# Worker lines the parent reads from a run's returned lines only. The review
# diff preview and the nickname evidence carry book text, and users post task
# logs.
_RUN_ONLY_MARKERS = ('DIFF_PREVIEW_JSON:', NICKNAME_EVIDENCE_MARKER + ':')
_FAILED_SECTIONS_RE = lazy_compile(r'FAILED_SECTIONS_JSON:\s*(\{.*\})\s*$')
_REVIEW_FAILURE_RE = lazy_compile(r'REVIEW_FAILURE_JSON:\s*(\{.*\})\s*$')
_REVIEW_DISPOSITION_RE = lazy_compile(r'REVIEW_DISPOSITION_JSON:\s*(\{.*\})\s*$')
_MAX_REVIEW_FAILURE_MESSAGE_CHARS = 500


def _new_review_totals() -> dict:
    """Zeroed accumulator matching the keys _extract_review_stats() may set."""
    totals = {key: 0 for key in _REVIEW_SUMMARY_PATTERNS}
    totals["books_done"] = 0
    totals['accounting_unverified'] = False
    totals["review_incomplete"] = False
    totals["review_complete"] = False
    totals["unreviewed_entries"] = 0
    totals["post_processing_abort"] = False
    totals["final_check_aborted"] = 0
    totals["publication_withheld"] = False
    totals["resumable_checkpoint"] = False
    return totals


def _review_is_incomplete(stats: Optional[dict]) -> bool:
    """Read the producer's completion marker, falling back to old counter-only output.

    A VRAM abort after the batches (e.g. while deduplicating) leaves both
    counters at zero, so the marker is authoritative when present. Older stats
    and persisted batch state may lack it and still rely on the counters.
    """
    if not stats:
        return True
    if stats.get("review_complete") and not stats.get("review_incomplete"):
        return False
    if stats.get("review_incomplete"):
        return True
    return bool(stats.get("batches_failed") or stats.get("batches_skipped_vram"))


def _combine_pass_stats(*stat_dicts: Optional[dict]) -> dict:
    """Sum per-pass review stats (e.g. forward + backward) into one dict, for
    displays — like a per-book badge tooltip — that should reflect a book's
    combined totals rather than only whichever pass ran last.

    Sets combined["partial"] = True if any of the given stat_dicts is None/
    falsy (a pass that crashed or hasn't run yet), so a consumer can tell
    "both passes ran and together found little" apart from "only one pass
    actually contributed to this total"."""
    combined = {key: 0 for key in _REVIEW_SUMMARY_PATTERNS}
    combined["partial"] = False
    combined['accounting_unverified'] = False
    combined["review_incomplete"] = False
    combined["review_complete"] = False
    combined["unreviewed_entries"] = 0
    combined["post_processing_abort"] = False
    combined["final_check_aborted"] = 0
    combined["abort_stage"] = ""
    combined["retry_offset"] = None
    combined["publication_withheld"] = False
    combined["resumable_checkpoint"] = False
    for stats in stat_dicts:
        if not stats:
            combined["partial"] = True
            continue
        for key in _REVIEW_SUMMARY_PATTERNS:
            combined[key] += stats.get(key, 0)
        combined['partial'] = combined['partial'] or bool(stats.get('partial'))
        combined['accounting_unverified'] = (combined['accounting_unverified']
                                            or bool(stats.get('accounting_unverified')))
        combined["review_incomplete"] = (combined["review_incomplete"]
                                          or _review_is_incomplete(stats))
        combined["review_complete"] = combined["review_complete"] or bool(stats.get("review_complete"))
        combined["unreviewed_entries"] += stats.get("unreviewed_entries") or 0
        for key in ("post_processing_abort", "publication_withheld", "resumable_checkpoint"):
            combined[key] = combined[key] or bool(stats.get(key))
        combined["final_check_aborted"] += int(stats.get("final_check_aborted") or 0)
    combined['accounting_warning'] = get_review_accounting_warning(combined)
    return combined


def _combine_pass_totals(state: dict) -> dict:
    """Sum the forward and backward run-wide totals into one "Overall" dict, for
    the combined summary of a bidirectional batch review's two passes.

    books_done is special-cased: both passes process the same set of books, so
    summing would double-count; take the max so "Overall" reports how many
    distinct books completed at least one pass."""
    combined = _combine_pass_stats(state["totals_fwd"], state["totals_bwd"])
    combined["books_done"] = max(state["totals_fwd"]["books_done"], state["totals_bwd"]["books_done"])
    return combined


def _has_partial_review_labels(failures: Optional[dict]) -> bool:
    return bool(failures and any(isinstance(section, dict)
        and section.get("category") == "review_partial_label_retention"
        for section in failures.get("sections", [])))


def get_review_accounting_warning(stats: dict) -> str:
    """Keep uncertainty visible without changing completed-content status."""
    if stats.get('accounting_unverified'):
        return ('Historical review change counts are unverified: saved batch ownership '
                'could not be reconstructed. Saved corrections were preserved.')
    return ''
