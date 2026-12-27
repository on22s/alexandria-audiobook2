"""Plain-English and Markdown formatting helpers for script review reports.

Second layer of the core.py split (#4261); depends only on perugius_review_parsing.
"""
from typing import List, Optional

from perugius_review_parsing import get_review_accounting_warning

__all__ = [
    "_HIGH_CHANGE_DENSITY_MIN_ENTRIES",
    "_HIGH_CHANGE_DENSITY_THRESHOLD",
    "_REPORT_SUMMARY_SYSTEM_PROMPT",
    "_STAT_LABELS",
    "_UNSUPPORTED_SUMMARY_CLAIMS",
    "_format_book_summary",
    "_format_pass_summary",
    "_get_deterministic_review_summary",
    "_is_evidence_bound_summary",
    "_markdown_aliases_lines",
    "_markdown_book_pass_lines",
    "_markdown_change_density_lines",
    "_markdown_diff_highlights_lines",
    "_markdown_failed_sections_lines",
    "_markdown_heads_up_lines",
    "_markdown_stats_table",
]


def _markdown_failed_sections_lines(failures: Optional[dict]) -> List[str]:
    """Format failed review ranges and their safe retry disposition."""
    if not failures or not failures.get("sections"):
        return []
    labels = {
        "review_failed": "the review request or response failed",
        "text_length_mismatch": "text-loss protection rejected the response",
        "review_partial_label_retention": "only source-bound label edits were retained; complete review remains pending",
    }
    lines = []
    for section in failures["sections"]:
        reason = labels.get(section.get("category"), "the section could not be reviewed")
        if section.get("category") == "text_length_mismatch" and section.get("word_ratio") is not None:
            reason += f" (word-count ratio {section['word_ratio']:.2f})"
        lines.append(
            f"- Batch {section.get('batch', '?')}, entries "
            f"{section.get('entry_start', '?')}–{section.get('entry_end', '?')}: {reason}."
        )
    if failures.get("original_entries_preserved"):
        lines.append("- The original entries for these sections were preserved unchanged.")
    if failures.get("checkpoint_retained") and failures.get("retry_from_batch") is not None:
        lines.append(
            f"- A checkpoint was retained at batch {failures['retry_from_batch']}. "
            "Running the single-book review again with the same settings will retry from there."
        )
    return lines


def _format_book_summary(i: int, total: int, tag: str, name: str, stats: dict) -> str:
    """One-line, easy-to-spot summary of a single book's review changes for the live log."""
    bits = [f"{stats['total_changes']} changes",
            f"{stats['text_changed']} text", f"{stats['speaker_changed']} speaker",
            f"{stats['instruct_changed']} instruct",
            f"+{stats['entries_added']}/-{stats['entries_removed']} entries"]
    if stats.get("annotations_changed"):
        bits.append(f"{stats['annotations_changed']} annotation correction(s)")
    if stats["narrators_merged"]:
        bits.append(f"{stats['narrators_merged']} narrators merged")
    if stats["speakers_merged"]:
        bits.append(f"{stats['speakers_merged']} speakers merged")
    if stats["batches_failed"]:
        bits.append(f"{stats['batches_failed']} batch(es) failed")
    if stats["batches_skipped_vram"]:
        bits.append(f"{stats['batches_skipped_vram']} batch(es) skipped (VRAM)")
    if stats.get("review_incomplete"):
        bits.append("review incomplete")
        if stats.get("post_processing_abort"):
            bits.append("all rows reviewed; final checks stopped")
        elif stats.get("unreviewed_entries"):
            bits.append(f"{stats['unreviewed_entries']} unreviewed entries")
    if get_review_accounting_warning(stats):
        bits.append(get_review_accounting_warning(stats))
    return f">>> [{i+1}/{total}]{tag} '{name}' done: {', '.join(bits)} <<<"


def _format_pass_summary(label: str, totals: dict, aliases: List[dict], show_aliases: bool) -> str:
    """Roll-up summary line(s) for a finished pass (or the whole run) over the live log."""
    lines = [f"=== {label}: {totals['books_done']} book(s), {totals['total_changes']} total change(s) ===",
             f"  Text: {totals['text_changed']}, Speaker: {totals['speaker_changed']}, "
             f"Instruct: {totals['instruct_changed']}, Entries: +{totals['entries_added']}/-{totals['entries_removed']}"]
    if totals.get("annotations_changed"):
        lines.append(f"  Annotations: {totals['annotations_changed']}")
    if totals["narrators_merged"] or totals["speakers_merged"]:
        lines.append(f"  Narrators merged: {totals['narrators_merged']}, Speakers merged: {totals['speakers_merged']}")
    if totals["batches_failed"] or totals["batches_skipped_vram"]:
        lines.append(f"  Batches failed: {totals['batches_failed']}, skipped (VRAM): {totals['batches_skipped_vram']}")
    if totals.get("review_incomplete"):
        if totals.get("unreviewed_entries"):
            stopped = "; final checks stopped" if totals.get("post_processing_abort") else ""
            lines.append(f"  Review incomplete: {totals['unreviewed_entries']} unreviewed entries{stopped}")
        elif totals.get("post_processing_abort") and not totals.get("batches_failed"):
            lines.append("  Review incomplete: all rows reviewed; final checks stopped")
        elif totals.get("batches_failed"):
            lines.append(f"  Review incomplete: {totals['batches_failed']} section(s) failed; "
                         "rows remain unresolved")
        else:
            lines.append("  Review incomplete: unresolved rows remain")
    if totals.get("final_check_aborted"):
        lines.append(f"  Final checks stopped for {totals['final_check_aborted']} book(s); unreviewed rows: {totals.get('unreviewed_entries', 0)}")
    if get_review_accounting_warning(totals):
        lines.append('  ' + get_review_accounting_warning(totals))
    if show_aliases:
        if aliases:
            lines.append(f"  New alias(es) found ({len(aliases)}):")
            # No evidence here: it quotes the book, and this goes to the task log (#2868).
            for a in aliases:
                lines.append(f"    '{a['variant']}' -> '{a['canonical']}'  [{a['book']}]")
        else:
            lines.append("  New aliases found: none")
    return "\n".join(lines)


_STAT_LABELS = [
    ("entries_changed", "Existing lines with one or more edits"),
    ("text_changed", "Lines with reworded text"),
    ("speaker_changed", "Lines with a changed speaker"),
    ("instruct_changed", "Lines with updated voice direction"),
    ("annotations_changed", "Lines with corrected annotations"),
    ("entries_added", "New lines added"),
    ("entries_removed", "Lines removed"),
    ("narrators_merged", "Narration lines merged together for smoother flow"),
    ("speakers_merged", "Lines updated for renamed/merged characters"),
]


def _markdown_stats_table(stats: dict) -> List[str]:
    """Plain-language bullet list of what changed, skipping anything that was zero."""
    lines = [f"- **Total changes:** {stats['total_changes']}"]
    for key, label in _STAT_LABELS:
        if stats.get(key):
            lines.append(f"- **{label}:** {stats[key]}")
    return lines


def _markdown_heads_up_lines(stats: dict) -> List[str]:
    """Plain-language notes about anything the reviewer couldn't finish."""
    lines = []
    historical_only = stats.get('review_complete') and not stats.get('review_incomplete')
    if get_review_accounting_warning(stats):
        lines.append('- ' + get_review_accounting_warning(stats))
    if stats.get("batches_failed") and not historical_only:
        lines.append(f"- {stats['batches_failed']} section(s) ran into an error and were left "
                      f"unchanged. Running the review again may fix these.")
    if stats.get("batches_skipped_vram") and not historical_only:
        lines.append(f"- {stats['batches_skipped_vram']} section(s) were skipped because the "
                      f"graphics card was running low on memory. Running the review again may "
                      f"catch these.")
    if stats.get("post_processing_abort") and stats.get("unreviewed_entries"):
        lines.append(f"- Final checks stopped on some book(s), and {stats['unreviewed_entries']} "
                     "entries were left unreviewed. Re-run to finish them when a verified "
                     "checkpoint is available.")
    elif stats.get("post_processing_abort") and not stats.get("batches_failed"):
        lines.append("- All entries were reviewed, but the review stopped during final checks. "
                     "Re-run to finish those checks when a verified checkpoint is available.")
    elif stats.get("post_processing_abort") or stats.get("final_check_aborted"):
        lines.append("- Final checks also stopped on some book(s) while other sections failed. "
                     "Re-run to finish those checks when a verified checkpoint is available.")
    elif stats.get("review_incomplete") and stats.get("unreviewed_entries"):
        lines.append(f"- {stats['unreviewed_entries']} entries were left unreviewed. "
                     "Re-run to finish them when a verified checkpoint is available.")
    return lines


_HIGH_CHANGE_DENSITY_MIN_ENTRIES = 100
_HIGH_CHANGE_DENSITY_THRESHOLD = 0.20


def _markdown_change_density_lines(stats: dict) -> List[str]:
    """Warn about broad review passes without treating change volume as failure."""
    if stats.get('accounting_unverified'):
        return []
    entries_before = stats.get("entries_before", 0)
    entries_changed = stats.get("entries_changed", 0)
    if entries_before < _HIGH_CHANGE_DENSITY_MIN_ENTRIES:
        return []
    density = entries_changed / entries_before
    if density < _HIGH_CHANGE_DENSITY_THRESHOLD:
        return []
    return [
        f"- **High-change review:** {entries_changed} of {entries_before} existing lines "
        f"({density:.1%}) had text, speaker, or direction edits. Structural changes were "
        f"+{stats.get('entries_added', 0)}/-{stats.get('entries_removed', 0)} lines. "
        "Inspect the detailed counts and highlights before generating audio."
    ]


def _markdown_aliases_lines(aliases: List[dict], pass_label: str = "") -> List[str]:
    """Plain-language bullet list of newly-discovered character name variants."""
    lines = []
    for a in aliases:
        evidence = f" — {a['evidence']}" if a.get("evidence") else ""
        book = f" (in *{a['book']}*)" if a.get("book") else ""
        lines.append(f"- **{a['variant']}** is also known as **{a['canonical']}**{book}{pass_label}{evidence}")
    return lines


def _markdown_diff_highlights_lines(highlights: dict, max_each: int = 3, heading: str = "###") -> List[str]:
    """Plain-language 'before vs after' examples for the most notable changes."""
    def _clean(s: str) -> str:
        return " ".join(s.split())

    lines = []
    rewrites = highlights.get("text_rewrites", [])[:max_each]
    if rewrites:
        lines += [f"{heading} Biggest rewrites", ""]
        for r in rewrites:
            book = f" (in *{r['book']}*)" if r.get("book") else ""
            lines.append(f"- **{r.get('speaker') or 'Narrator'}**{book}")
            lines.append(f"  - Before: “{_clean(r.get('before', ''))}”")
            lines.append(f"  - After: “{_clean(r.get('after', ''))}”")

    changes = highlights.get("speaker_changes", [])[:max_each]
    if changes:
        if rewrites:
            lines.append("")
        lines += [f"{heading} Speaker changes to verify", ""]
        for c in changes:
            book = f" (in *{c['book']}*)" if c.get("book") else ""
            entry = f"Entry {c['entry_number']}: " if c.get("entry_number") is not None else ""
            lines.append(f"- {entry}“{_clean(c.get('text', ''))}” — changed from "
                          f"**{c.get('before') or '?'}** to **{c.get('after') or '?'}**{book}")
            if c.get("context_before"):
                lines.append(f"  - Previous: “{_clean(c['context_before'])}”")
            if c.get("context_after"):
                lines.append(f"  - Next: “{_clean(c['context_after'])}”")
            if c.get("manual_review_reason"):
                lines.append(f"  - **Manual check recommended:** {c['manual_review_reason']}")
    return lines


def _markdown_book_pass_lines(stats: dict, diffs: Optional[dict], failures: Optional[dict] = None,
                              heading: str = "####") -> List[str]:
    """Stats table + heads-up notes + top diff highlights for one book (or one
    pass of a book, in a bidirectional run)."""
    lines = _markdown_stats_table(stats)
    hu = _markdown_heads_up_lines(stats)
    if hu:
        lines += [""] + hu
    density_lines = _markdown_change_density_lines(stats)
    if density_lines:
        lines += [""] + density_lines
    failure_lines = _markdown_failed_sections_lines(failures)
    if failure_lines:
        lines += [""] + failure_lines
    if diffs:
        hl = _markdown_diff_highlights_lines(diffs, max_each=2, heading=heading)
        if hl:
            lines += [""] + hl
    return lines


_REPORT_SUMMARY_SYSTEM_PROMPT = (
    "You explain audiobook script-review results to someone with no technical or "
    "programming background. You will be given a Markdown report full of statistics "
    "about an automated review pass over a book script. Write a short summary "
    "(3-6 sentences, plain prose, no headings, no markdown formatting, no field names "
    "verbatim) that a non-technical person could read to understand what happened, "
    "what kinds of changes were reported, and whether anything needs their attention. "
    "Use only facts explicitly present in the report. Describe edits as reported changes, "
    "not proven fixes or improvements. Never judge the script's quality, praise the reviewer, "
    "or claim that every issue was found. Mention any new character names that were discovered, "
    "if listed. Respond with the summary text only."
)


_UNSUPPORTED_SUMMARY_CLAIMS = (
    "everything looks great", "fantastic job", "perfect", "flawless",
    "all issues", "all mistakes", "successfully fixed", "fully polished",
)


def _get_deterministic_review_summary(stats: dict, incomplete: bool) -> str:
    """Describe verified review status without making a quality judgment."""
    total_changes = stats.get("total_changes", 0)
    accounting_warning = get_review_accounting_warning(stats)
    if accounting_warning:
        accounting_warning = ' ' + accounting_warning
    if incomplete:
        failed = stats.get("batches_failed", 0)
        skipped = stats.get("batches_skipped_vram", 0)
        details = []
        if failed:
            details.append(f"{failed} section(s) failed")
        if skipped:
            details.append(f"{skipped} section(s) were skipped for VRAM safety")
        if (stats.get('final_check_aborted', 0) or stats.get('post_processing_abort')) and stats.get('unreviewed_entries', 0):
            books = stats.get('final_check_aborted', 0) or 1
            reason = (f"{books} book(s) stopped in final checks and "
                      f"{stats['unreviewed_entries']} entries were left unreviewed")
        else:
            if stats.get('final_check_aborted', 0) or stats.get('post_processing_abort'):
                books = stats.get('final_check_aborted', 0) or 1
                details.append(f"{books} book(s) stopped in final checks")
            reason = ("; ".join(details) or
                      ("all entries were reviewed but final checks did not finish"
                       if stats.get("post_processing_abort") else
                       "the review stopped before all entries were reviewed"))
        return (
            f"This review was incomplete: {reason}. Completed sections reported "
            f"{total_changes} change(s). Check the warnings below before generating audio."
            + accounting_warning
        )
    return (
        "The automated review completed without recorded failed or skipped sections. "
        f"It reported {total_changes} change(s); the detailed counts and examples below "
        "show what changed." + accounting_warning
    )


def _is_evidence_bound_summary(summary: str) -> bool:
    """Reject common unsupported quality and completeness claims."""
    lowered = summary.casefold()
    return not any(claim in lowered for claim in _UNSUPPORTED_SUMMARY_CLAIMS)
