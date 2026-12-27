from json_depth import SCRIPT_MAX_JSON_DEPTH, is_json_depth_exceeded, load_bounded, loads_bounded
from book_state_transaction import ensure_saved_book_state, reuse_book_state
from script_recovery_guard import RECOVERY_CAST_INVALIDATED, get_fenced_recovery_status
from script_recovery_facts import get_saved_script_recovery_manifest
from review_report import save_review_report
from file_access import get_task_failure_text
from book_state_transaction import (ensure_book_state, raise_if_saved_book_journal_invalid, apply_book_input_selection,
                                     apply_book_state_locked, get_book_operation_token,
                                     book_operator_locked, cancel_book_worker_handoff_locked,
                                     finish_book_worker_handoff,
                                     get_script_startup_cancel_locked, recover_book_state_locked,
                                     save_script_restart_launch, SCRIPT_LAST_ADMITTED_RUN_ID)

import asyncio
import contextlib
import errno
import copy
import dataclasses
import difflib
from functools import partial
import hashlib
import json
import io
import logging
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import unicodedata
import zipfile
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from html import unescape
from pathlib import Path
import xml.etree.ElementTree as ET
from math import ceil
from typing import Any, Dict, List, Literal, Optional
from xml.sax.saxutils import quoteattr

from core import ScriptJSONRoute
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from review_startup import (ReviewStartupTrace, CURRENT as REVIEW_STARTUP, read_trace, get_failure_log_path,
                            get_path_free_text, record_failure, record_run_event, report_diagnostic_sink_failure)
from pydantic import BaseModel, ConfigDict, Field, StrictBool, create_model

from speaker_identity import get_normalized_speaker_label, get_saveable_alias_graph
from scene_breaks import is_scene_break_ornament
from speech_policy import SCENE_BREAK_MARKER
from alias_registry_apply import (alias_registry_admission, get_alias_reasons,
                                  get_nickname_book_key, save_alias_reasons)
from diagnostics import redact_text
from llm_provider import (MANUAL_DATA_DIR_ENV, SERVING_EFFORT_LEVELS, _REASONING_EFFORT_MESSAGES,
                          manual_llm_dir, is_manual_request_owner_alive,
                          get_effective_authorization, read_manual_pending_locked)
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from generation_checkpoint_shards import (get_generation_checkpoint_artifacts,
                                           remove_generation_shard_checkpoint)
from config_settings import load_app_config, get_llm_retry_delay_settings
from generate_script import fix_mojibake, get_display_finish_reason, validate_generation_output_path
from lmstudio_settings import (ensure_ideal_settings, get_active_llm_config,
                                get_failover_llm_config, get_planned_request_context)
from llm_provider import get_run_fingerprint_identity
from narrator_prompt import get_valid_narrator_name, is_narrator_attested
from bracket_roles import (BRACKET_ROLES, BRACKET_ROLES_KEY, BRACKET_SHAPES, MODEL_SYSTEM_KEY,
                           get_book_bracket_roles, get_bracket_paragraphs,
                           get_bracket_role_rows, get_bracket_roles,
                           get_html_hint_prompt, get_model_system_prompt, get_model_system_rows,
                           is_model_system_allowed, is_segment_type_allowed)
from script_preflight import audit_unicode_text
from source_normalization import normalize_known_source_corruptions
from three_pass_generate import (_load_three_pass_checkpoint,
                                  build_attribute_request,
                                  build_instruct_request,
                                 build_three_pass_request_preflight,
                                  get_three_pass_preflight_capacity, get_quote_coverage_refusal,
                                  get_three_pass_unchecked_count,
                                  get_context_rescue_settings,
                                  get_context_rescue_windows,
                                  get_deterministic_named_entry,
                                  get_batch_config_digest, get_initial_three_pass_artifacts,
                                  get_three_pass_manifest_snapshot,
                                  get_attribution_prompt_params,
                                  get_native_three_pass_fingerprint,
                                  is_speaker_traits_prompt,
                                  get_receipt_checkpoint_fingerprint,
                                  get_named_from_answer,
                                  get_source_cut_plan, get_interrupted_checkpoint_cut,
                                  get_layout_output_estimate, get_output_estimate_fields,
                                  get_quotation_style_fields, get_run_quotation_style,
                                  get_missing_resolutions, is_missing_resolutions,
                                  get_step1_quote_resolutions, is_spec_literal_source_preserving,
                                  iter_chunk_quote_analyses, get_saved_plan_fields,
                                  get_segment_auto_quote_policy, get_inert_parser_fields,
                                  get_segment_chunk_digests,
                                  get_segment_chunk_records,
                                  get_output_source_cut_plan, get_prepared_generation_text,
                                  get_prepared_source,
                                  is_checkpoint_bound_to_spec,
                                  get_settled_marks_regions,
                                  has_voiced_label,
                                  is_marks_split_unvouched,
                                  is_speech_end_doubtful,
                                  is_three_pass_context_required,
                                  is_valid_three_pass_segment_cursor,
                                  LARGE_CONTEXT_CHARS,
                                  validate_instruct_context_chars,
                                  apply_segment_gate_controls, get_auto_segment_prompt,
                                  default_instruct,
                                  get_directed_entry,
                                  read_source_text,
                                  get_three_pass_run_params,
                                  resolve_three_pass_generation_settings,
                                  three_pass_checkpoint_path,
                                  three_pass_fingerprint,
                                  three_pass_manifest_path,
                                  validate_three_pass_checkpoint)
from merge_integrity import get_source_integrity, get_source_preparation
from script_selection_binding import _read_selection_state, capture_generation_selection
import run_spec_receipt
import three_pass_run_spec
from cast_list import get_cast_list_path, get_cast_list_path_for_digest, save_cast_list
from default_prompts import (load_segment_prompts, load_attribute_prompts,
                             load_instruct_prompts)
from pass_quality import (analyze_outer_quote_regions, get_checkpoint_segment_cut,
                          get_divider_reconciled_rows, get_marks_reading,
                          get_segment_chunk_quality, get_system_mask_views,
                          get_system_quote_analysis,
                          index_head_check,
                          is_completed_prefix_matching as _completed_prefix_matches,
                          is_segment_quality_accepted,
                          validate_attribution,
                          validate_instruct)
from quotation_style import QUOTATION_STYLE_KEY, respell_marks
from speaker_identity import stabilize_speaker_identities
from generate_script import LLMGenParams
from json_metadata import safe_load_json
from utils import file_lock, is_nonverbal_text, is_path_inside
from ruby_text import RUBY_TAG, RubyCollector
from alexandria_alignment import (
    HTML_RCDATA_TAGS, get_epub_word_text,
    HTML_SKIPPED_TAGS,
    HTML_SKIP_OPEN_RE,
    XHTML_HEAD_OPEN_RE,
    needs_xhtml_projection,
    get_tolerant_xhtml_markup,
    HtmlFlowParser, HTML_BLOCKS, HTML_CONTAINERS, HTML_HEADINGS, HTML_VOID_TAGS,
    get_xhtml_text_cut,
    EPUB_CORRUPT_ARCHIVE_ERRORS, EPUB_XML_DECL_MAX_BYTES,
    decode_epub_markup,
    EpubMarkupRefusal,
    get_epub_mixed_encoding_count,
    get_epub_navigation_export_bytes,
    get_epub_utf8_recovery,
    validate_epub_manifest_ids,
    html_hidden_handling_applies,
    is_safe_epub_member_name,
    is_well_formed_xml,
    validate_epub_archive,
)
from epub_html5 import Html5Reader
from epub_package import (EpubAmbiguousResourceError, UnsafeEpubMember, get_epub_navigation_omissions,
                          EpubNavigationEvidence, _normalize_toc_label, _TITLE_PRESENT_RATIO,
                          EpubMissingSpineResourceError, EpubResourceResolver,
                          _prepare_navigation_import, get_declared_manifest_paths,
                          get_epub_manifest, get_epub_package, get_epub_toc_entries,
                          get_spine_index_by_key, get_spine_itemrefs,
                          is_html_document, is_linear_spine_item,
                          is_navigation_document, is_ncx_document,
                          preflight_retained_members, validate_retained_member_name)
from epub_publication import get_epub_publication_candidate, get_epub_publication_origin
from epub_extraction_report import EpubExtractionReport
from project_scope_files import MAX_SCRIPT_BYTES, capture_scope_file
from source_upload_publication import (create_source_upload_stage, publish_completed_upload,
                                     publish_retained_epub_upload, get_retained_epub_name)

from source_upload_stage import OwnedSourceUploadStage, UploadPublicationHeldError, get_upload_stage_accounting
from docx_preview import extract_docx_preview, MAX_ARCHIVE as MAX_DOCX_ARCHIVE
from docx_publication import DocxStorageLimit, publish_docx_upload
from publication_source import (PublicationSourceLimit, get_upload_publication_update,
    apply_publication_source_update, restore_publication_source_update,
    get_saved_publication_source_bytes, get_publication_source_path,
    get_new_upload_publication_bytes)

from core import (
    AppError,
    mark_expected_probe_response,
    _saved_book_meta_path,
    is_task_running,
    get_task_lifecycle,
    get_active_book_id,
    BASE_DIR,
    _compute_eta,
    SPEAKER_MERGE_MARKER,
    CHARACTER_ALIASES_PATH,
    CONFIG_PATH,
    DATA_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    UPLOADS_DIR,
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
    _insert_llm_summary, _get_deterministic_review_summary,
    _markdown_aliases_lines,
    _markdown_book_pass_lines,
    _markdown_diff_highlights_lines,
    _markdown_heads_up_lines,
    _markdown_stats_table,
    _new_review_totals,
    _review_is_incomplete,
    _pause_task,
    _require_safe_filename,
    _resume_task,
    _run_claimed_background_task,
    _save_upload_limited,
    _stream_subprocess_to_logs,
    _task_log_path,
    _warn_corrupted_json,
    check_global_gpu_lock,
    claim_gpu_task, schedule_claimed_background_task, ensure_active_book_usable, ensure_book_switch_allowed,
    ensure_saved_book_destination_available, get_saved_book_destination_path,
    reserve_background_task, register_claimed_background_task, release_gpu_task_claim,
    guard_script_worker_launch,
    process_state,
    run_process,
)
from review_script import (get_review_batching, get_review_entry_windows,
                           get_validated_context_setting, CONTEXT_MODE_CHARS, CONTEXT_MODE_ENTRIES,
                           DEFAULT_CONTEXT_ENTRIES)
from utils import atomic_json_write, secure_filename
from voice_storage import (raise_book_fault as _raise_script_book_fault, raise_book_record_fault,
                           translate_book_storage_errors, translate_voice_storage_errors)


logger = logging.getLogger("AlexandriaUI")
router = APIRouter(route_class=ScriptJSONRoute)
MAX_SCRIPT_BATCH_ITEMS = 1000
MAX_MANUAL_REPLY_CHARACTERS = 2 * 1024 * 1024
MAX_UPLOAD_STORAGE_BYTES = 8 * 1024**3
MAX_SCRIPT_UPLOAD_BYTES = 512 * 1024**2
MAX_UPLOAD_HASH_CACHE_ENTRIES = 512
SELECTABLE_SOURCE_EXTENSIONS = frozenset({'.txt', '.md'})
BATCH_SOURCE_EXTENSIONS = SELECTABLE_SOURCE_EXTENSIONS | {'.epub'}
_upload_hash_cache = OrderedDict()
_upload_hash_lock = threading.Lock()
_upload_dedupe_lock = threading.Lock()

# Held-file publication failure (issue #1784): the native rename did not commit
# and nothing was published. Wording stays honest about the cause: the file
# "appears" to be held and "may" be held by scanning or sync software.
_HELD_UPLOAD_DETAIL = (
    'The upload could not be completed because the file appears to be held by '
    'another program; nothing was published. The file may be held by antivirus '
    'scanning, backup or sync software. Try again shortly, and check that '
    'software if it keeps failing.')


class ReviewRequest(BaseModel):
    dedupe_speakers: bool = True
    force_review: bool = False
    start_over: bool = False
    book_token: Optional[str] = Field(default=None, pattern=r'^[0-9a-f]{64}$')

class ContextualReviewRequest(ReviewRequest):
    window_size: int = 4
    context_mode: Literal['entries', 'chars'] = 'entries'
    dedupe_speakers: bool = True
    force_review: bool = False

class BatchReviewRequest(ReviewRequest):
    script_names: List[str] = Field(max_length=MAX_SCRIPT_BATCH_ITEMS)  # library names without .json
    context_window: int = 0            # >0 enables contextual review
    dedupe_speakers: bool = True       # merge same-character aliases, consistent across the batch
    force_review: bool = False
    find_nicknames: bool = True        # run nickname discovery per book first, into the shared series alias file
    bidirectional: bool = False        # after the forward pass, re-scan in reverse so early books get
                                       # discovery seeded with full-series hindsight (requires find_nicknames)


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


def get_batch_review_task_snapshot(task, bidirectional):
    """Derive display fields from pass results without changing live task state."""
    snapshot = copy.deepcopy(task)
    passes = ("fwd", "bwd") if bidirectional else ("fwd",)
    if not any(f"{field}_{key}" in snapshot
               for key in ("fwd", "bwd") for field in ("stats", "diffs", "failures")):
        return snapshot  # Retain generic-only historical status records.
    for field in ("stats", "diffs", "failures"):
        snapshot.pop(field, None)
    if any(snapshot.get(f"stats_{key}") for key in passes):
        snapshot["stats"] = _combine_pass_stats(
            *(snapshot.get(f"stats_{key}") for key in passes))
    diffs = [snapshot[f"diffs_{key}"] for key in passes if snapshot.get(f"diffs_{key}")]
    if diffs:
        snapshot["diffs"] = {
            field: [item for diff in diffs for item in diff.get(field, [])]
            for field in ("text_rewrites", "speaker_changes")}
    for key in passes:
        failures = snapshot.get(f"failures_{key}")
        if failures and failures.get("sections"):
            snapshot["failures"] = failures
    return snapshot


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


# Normalize fixed spaces for text matching. alexandria_alignment.get_epub_word_text
# removes zero-width characters for all three EPUB readers.
# Keep standalone numeric lines because they can be chapter numbers.
_INVISIBLE = str.maketrans({
    "\u00a0": " ", "\u202f": " ", "\u2009": " ",              # fixed spaces
})


def normalize_extracted_text(text):
    """-> text with invisible characters removed and blank runs collapsed."""
    text = get_epub_word_text(text).translate(_INVISIBLE)
    # Three or more newlines carry no more meaning than two, and uneven runs
    # make paragraph counts depend on the publisher's spacer markup.
    return re.sub(r"\n{3,}", "\n\n", text)


def _get_anchor_id(tag, attrs):
    """Return the anchor id an XHTML element contributes to navigation lookup.

    MUST match the inline lookup in ``_HTMLTextExtractor.on_start``
    exactly (``id``, then ``xml:id``, then ``name`` on ``<a>``), because the
    extraction report compares this helper's XML-path results with that
    extractor's ``anchor_counts``/``anchor_positions`` for
    ``target_in_hidden_subtree``. Expat reports attribute names as written,
    while HTMLParser lowercases them, so the attribute names are lowercased
    here (``<p ID="x">`` contributes the same anchor as ``id="x"``).
    """
    attributes = {
        str(name).lower(): value
        for name, value in (attrs.items() if isinstance(attrs, dict) else attrs)
    }
    return (attributes.get('id') or attributes.get('xml:id')
            or (attributes.get('name') if tag == 'a' else None))


class _HTMLTextExtractor(HtmlFlowParser):
    """Strip HTML tags from EPUB content, preserving block-level structure.

    A real ``<hr/>`` scene break is written as ``speech_policy.SCENE_BREAK_MARKER``
    in its own paragraph, which the speech pipeline turns into a pause and never
    narrates. Decorative rules (leading, trailing, repeated, under a heading,
    above or inside footnotes, or beside a printed scene-break ornament) stay as
    the plain paragraph break main produced (#2328).
    """
    BLOCK_TAGS = HTML_BLOCKS | HTML_CONTAINERS | {'br', 'hr'}
    SKIP_TAGS = HTML_SKIPPED_TAGS
    HEADING_TAGS = HTML_HEADINGS
    # EPUB footnote sections, matched on the semantics a publisher can state
    # rather than on surrounding prose (see _is_footnote_container).
    FOOTNOTE_EPUB_TYPES = frozenset({
        'footnote', 'footnotes', 'endnote', 'endnotes',
        'rearnote', 'rearnotes',
    })
    FOOTNOTE_ROLES = frozenset({
        'doc-footnote', 'doc-footnotes', 'doc-endnote', 'doc-endnotes',
    })
    FOOTNOTE_CLASS_TOKENS = frozenset({
        'footnote', 'footnotes', 'endnote', 'endnotes',
        'rearnote', 'rearnotes',
    })
    # In text/html these are RCDATA: their content is literal text, so markup
    # that looks like a skipped element inside them is not an element at all.
    RCDATA_TAGS = HTML_RCDATA_TAGS

    # A paragraph ends with a BLANK LINE, not a single newline. `br` is a line
    # break inside one paragraph and stays single.
    #
    # WHY IT MATTERS: everything downstream that reasons about structure keys
    # on "\n\n" - the dialogue span map refuses to let a quote cross a
    # paragraph break, and chunking splits on them. With one newline per block
    # this extractor produced 162 paragraph breaks for a book where ebooklib
    # found 3,830, and 25 against 1,445 for another. The words were all there;
    # the shape was gone, and it depended on the publisher: books that leave an
    # empty <p> between paragraphs looked fine, books that do not looked like
    # one enormous paragraph.
    PARAGRAPH_TAGS = BLOCK_TAGS - {'br', 'td', 'th'}

    def __init__(self, anchor_ids=None, *, html_rcdata=False, joined_tags=frozenset(), older_ruby=False):
        super().__init__(html_rcdata=html_rcdata)
        # Read-along also reads a chapter by the ruby rule from before #4019.
        self._older_ruby = older_ruby
        # Read-along names the tags whose words an older version joined (#3702),
        # to read a chapter as that version did.
        self._joined_tags = joined_tags
        if joined_tags:
            self.BLOCK_TAGS = self.BLOCK_TAGS - joined_tags
            self.PARAGRAPH_TAGS = self.PARAGRAPH_TAGS - joined_tags
            # That version did let these three end a paragraph, and closed
            # hidden paragraphs at the other five HTML5 block tags.
            self._P_END = self._P_END - (joined_tags - {'details', 'summary', 'form'})
            self._ENDS_HIDDEN = {
                **self._ENDS_HIDDEN,
                **{tag: 'p' for tag in joined_tags & {'center', 'dir', 'listing', 'menu', 'search'}},
            }
        self._pending_newline = 0
        self._pending_option_space = False
        self._after_block = None
        self._after_option = False
        self._at_divider = False
        self._page_stack = []
        # Skipped-element names are kept on a stack only so the EOF
        # diagnostic can name the pending element. End tags pop count-wise
        # (the original tolerant balancing): on the qualified raw/RCDATA
        # parsers a skipped close is only delivered for the open skipped
        # element, and XHTML structure is owned by the XML parser before
        # this extractor runs, so no name-mismatch policy is needed here.
        self._skip_stack = []
        self._anchor_ids = frozenset(anchor_ids or ())
        self.anchor_counts = {}
        self.hidden_anchors = set()
        # Ruby is narrated by ruby_text's rule (a kana reading replaces its
        # base), the same rule the read-aloud mapper applies.
        self._ruby = None
        # A rule is a candidate scene break until the block that follows it
        # ends. The block's own words decide whether the rule is a scene break
        # or decoration: a chapter heading's underline and a footnote
        # separator carry no words, and a printed ornament that is already a
        # scene-break rendering (a row of asterisks, bullets or box glyphs)
        # carries the pause itself.
        self._saw_text = False
        self._heading_depth = 0
        self._last_text_was_heading = False
        self._footnote_stack = []
        self._pending_scene_break = None
        self._scene_break_text_seen = False
        self._scene_break_word_seen = False
        self._scene_break_following_text = ''
        # Text in the current paragraph, so a rule can tell that the book
        # printed its own ornament immediately before it.
        self._paragraph_tail = ''
        # Whether a kept marker already separates the text we have read: a run
        # of silent ornament glyphs between two rules is one break, and giving
        # it a pause on both sides would be the "second pause" of #2328.
        self._post_marker_valid = False
        self._post_marker_text = False
        self._post_marker_word = False

    def on_start(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS and not (tag == 'template' and self._may_lack_end(tag)):
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            return
        if self._xhtml and tag == 'body':
            self._pending_newline = 2
        if self._ruby is not None:
            self._ruby.start_tag(tag)
        elif tag == RUBY_TAG and not self._skip_stack:
            self._ruby = RubyCollector(older_rule=self._older_ruby)
        if tag in self.HEADING_TAGS:
            self._heading_depth += 1
        page = self._is_page_marker(attrs)
        if tag not in HTML_VOID_TAGS and (page or self._page_stack):
            self._page_stack.append(tag)
        if self._is_explicit_divider(attrs):
            self._at_divider = True
            if not self._scene_break_text_seen:
                self._drop_pending_scene_break()
        if (tag in self.BLOCK_TAGS and tag not in ('hr', 'br')
                and self._is_footnote_container(tag, attrs)):
            self._footnote_stack.append(tag)
            # A rule immediately above a footnote section separates notes from
            # story; it is not a scene break, and narrating a pause there
            # would also put silence between the text and its own notes.
            if self._pending_scene_break is not None and not self._scene_break_text_seen:
                self._drop_pending_scene_break()
        if tag in self.BLOCK_TAGS:
            self._after_block = None
            self._pending_newline = max(
                self._pending_newline, 2 if tag in self.PARAGRAPH_TAGS else 1)
            if tag == 'hr' and not (page or self._page_stack or self._at_divider):
                self._start_scene_break()
            elif tag != 'br' and self._scene_break_text_seen:
                # Soft line breaks keep the following paragraph open.
                self._resolve_pending_scene_break()
        elif tag == 'option':
            if self._after_option:
                self._pending_newline = max(1, self._pending_newline)
            elif (tag not in self._joined_tags and not self._pending_newline and self._paragraph_tail
                  and not self._paragraph_tail[-1].isspace()):
                self._pending_option_space = True
        if tag in self.BLOCK_TAGS or tag == 'option':
            self._after_option = False
        if not self._skip_stack and self._anchor_ids:
            attributes = dict(attrs)
            anchor_id = (attributes.get('id') or attributes.get('xml:id')
                         or (attributes.get('name') if tag == 'a' else None))
            if anchor_id in self._anchor_ids:
                self.anchor_counts[anchor_id] = self.anchor_counts.get(anchor_id, 0) + 1
                self.parts.append(('anchor', anchor_id))

    def on_end(self, tag):
        tag = tag.lower()
        if self._skip_stack:
            if tag in self.SKIP_TAGS:
                self._skip_stack.pop()
            return
        # Malformed XHTML can close a marker's container before the marker.
        # A self-closing void tag has no corresponding entry to unwind.
        if tag not in HTML_VOID_TAGS:
            while self._page_stack:
                if self._page_stack.pop() == tag:
                    break
        if tag == 'option':
            self._after_option = True
        if self._xhtml and tag == 'body':
            self._pending_newline = 2
        if tag in self.HEADING_TAGS and self._heading_depth:
            self._heading_depth -= 1
        if self._footnote_stack:
            if tag == self._footnote_stack[-1]:
                self._footnote_stack.pop()
            elif tag in self._footnote_stack:
                # Tolerant balancing for a mismatched close, matching the
                # extractor's existing no-name-mismatch policy.
                self._footnote_stack.remove(tag)
        if tag in self.BLOCK_TAGS and tag not in ('br', 'hr'):
            self._after_block = tag
            if self._scene_break_text_seen:
                # The block that followed the rule has ended.
                self._resolve_pending_scene_break()
        if self._ruby is not None and self._ruby.end_tag(tag):
            self._flush_ruby()

    def on_hidden_start(self, tag, attrs):
        anchor_id = _get_anchor_id(tag, attrs) if self._anchor_ids else None
        if anchor_id in self._anchor_ids:
            self.hidden_anchors.add(anchor_id)

    @staticmethod
    def _is_explicit_divider(attrs):
        # Like _is_footnote_container, both checks recognize only literal
        # epub:type. HTMLParser cannot resolve another prefix for the OPS namespace.
        return any(name == 'epub:type' and {'section-divider', 'backmatter', 'part',
                                             'chapter', 'section'}.intersection((value or '').split())
                   for name, value in attrs)

    @staticmethod
    def _is_page_marker(attrs):
        # A page marker applies to its own rule or descendants, never a sibling.
        return any((name == 'role' and 'doc-pagebreak' in (value or '').split())
                   or (name == 'epub:type' and 'pagebreak' in (value or '').split())
                   for name, value in attrs)

    @classmethod
    def _is_footnote_container(cls, tag, attrs):
        """Whether this element opens a footnote/endnote section.

        Judged on the semantics the markup states (``epub:type``, ``role``,
        class tokens), not on the text, so real prose is never guessed at.
        """
        if not attrs:
            return False
        attributes = {str(name).lower(): value or '' for name, value in attrs}
        for name, allowed in (('epub:type', cls.FOOTNOTE_EPUB_TYPES),
                              ('role', cls.FOOTNOTE_ROLES)):
            if set(attributes.get(name, '').split()) & allowed:
                return True
        return bool(set(attributes.get('class', '').split())
                    & cls.FOOTNOTE_CLASS_TOKENS)

    _is_scene_break_ornament = staticmethod(is_scene_break_ornament)

    @classmethod
    def _has_trailing_scene_break_ornament(cls, text):
        """Whether a paragraph ends with a printed ornament next to a rule.

        A soft break can put prose and an ornament in one paragraph:

            <p>Prose.<br/>* * *</p>

        ``_is_scene_break_ornament`` sees the prose and says no, so a rule
        beside that paragraph keeps its marker and the ornament adds a second
        pause (#2521). The ornament line itself is still the printed divider;
        the rule is redundant only when it follows that ornament without
        intervening prose.
        """
        lines = [line for line in (text or '').splitlines() if line.strip()]
        for line in reversed(lines):
            if not is_nonverbal_text(line):
                break
            if cls._is_scene_break_ornament(line):
                return True
        return False

    def _start_scene_break(self):
        """Register an eligible <hr/> as a pending scene-break placeholder.

        Decided when the rule itself is read (leading, heading, ornament and
        already-separated text), and finished when the block after it ends
        (printed scene-break ornament, trailing and repeated rules). The
        placeholder is a tuple part so a later decision can remove it; anchors
        already use that shape.
        """
        # A rule inside a footnote section or inside skipped markup never
        # separates story scenes.
        self._resolve_pending_scene_break()
        if self._footnote_stack or self._skip_stack:
            return
        # A rule with nothing before it has no audio anchor to pause at.
        if not self._saw_text or self._last_text_was_heading:
            return
        # The book printed its own scene-break rendering at the paragraph edge
        # immediately above.
        if self._has_trailing_scene_break_ornament(self._paragraph_tail):
            return
        # A kept marker already pauses before the silent ornament glyphs
        # between it and this rule; a second pause there would read as a long
        # stall around a divider the narrator never speaks.
        if (self._post_marker_valid and self._post_marker_text
                and not self._post_marker_word):
            return
        if (self.parts and isinstance(self.parts[-1], tuple)
                and self.parts[-1][0] == 'scene-break'):
            # Consecutive rules are one break.
            return
        self._pending_scene_break = len(self.parts)
        self._scene_break_text_seen = False
        self._scene_break_word_seen = False
        self._scene_break_following_text = ''
        self.parts.append(('scene-break',))

    def _drop_pending_scene_break(self):
        if self._pending_scene_break is None:
            return
        del self.parts[self._pending_scene_break]
        self._pending_scene_break = None

    def _keep_pending_scene_break(self):
        self._pending_scene_break = None
        # The text that has been read since the marker is the block that
        # followed it; it decides whether a second rule right after silent
        # glyphs would stack a second pause on the same divider.
        self._post_marker_valid = True
        self._post_marker_text = self._scene_break_text_seen
        self._post_marker_word = self._scene_break_word_seen

    def _resolve_pending_scene_break(self):
        """Decide the pending marker from the block that followed the rule."""
        if self._pending_scene_break is None:
            return
        if self._scene_break_word_seen:
            # Keep the marker before prose, even when a leading ornament is
            # folded into the following script entry. Speech preparation
            # coalesces adjacent breaks at the previous speakable part.
            self._keep_pending_scene_break()
            return
        if self._is_scene_break_ornament(self._scene_break_following_text):
            # The following block is entirely a printed ornament.
            self._drop_pending_scene_break()
            return
        if self._scene_break_text_seen:
            # Glyphs such as "❦" and "—" need the rule's marker to pause
            # when the surrounding paragraphs share one entry.
            self._keep_pending_scene_break()
            return
        # Nothing followed the rule: a trailing rule is decoration.
        self._drop_pending_scene_break()

    def _flush_ruby(self):
        """Emit the open ruby collector's text, if any."""
        if self._ruby is None:
            return
        spoken, self._ruby = self._ruby.finish(), None
        if spoken:
            self._append_text(spoken)

    def flush_unclosed_ruby(self):
        """Emit an unterminated <ruby> collector's text at end of document.

        HTMLParser never synthesizes the closing tag at EOF, so a <ruby> left
        open dropped its base text even though a browser shows it (#2383).
        Flush any trailing cut-entity text first so text held inside an open
        ruby reaches the collector before it closes (#3759).
        This is deliberately not HTMLParser.close(): extraction keeps
        feed-only semantics for every other incomplete EOF element.
        """
        self._finalize_pending_rcdata()
        self._flush_ruby()

    def on_text(self, data):
        if self._skip_stack:
            return
        if self.cdata_elem == 'textarea':
            # RCDATA decodes character references; HTMLParser suppresses its
            # own unescape in raw-text mode (script/style stay raw), so apply
            # it here for the one RCDATA element whose text is narration.
            # Decode before any consuming collector (ruby below) sees it.
            data = unescape(data)
        if self._ruby is not None:
            self._ruby.add(data)
            return
        self._append_text(data)

    def _append_text(self, data):
        if self._after_block and data.strip():
            data = data.lstrip(" ")
            self._pending_newline = 2
        if self._pending_newline and self.parts:
            newlines = '\n' * self._pending_newline
            self.parts.append(newlines)
            if self._pending_newline >= 2:
                # A blank line is the paragraph boundary trailing text is
                # measured against.
                self._paragraph_tail = ''
            else:
                # A soft break is a line boundary, not a paragraph boundary.
                # Keep it in the structural text so an ornament on its own
                # line is still recognised beside a rule (#2521).
                self._paragraph_tail = (self._paragraph_tail + newlines)[-400:]
                if self._pending_scene_break is not None:
                    self._scene_break_following_text = (
                        self._scene_break_following_text + newlines)[-400:]
        if self._pending_option_space:
            self._pending_option_space = False
            if not self._pending_newline and data and not data[0].isspace():
                self.parts.append(' ')
        if (self._after_option and 'option' not in self._joined_tags
                and not self._pending_newline and data and data[0].isalnum()):
            last_text = next((part for part in reversed(self.parts) if isinstance(part, str)), '')
            if last_text and not last_text[-1].isspace():
                self.parts.append(' ')
        self._pending_newline = 0
        self.parts.append(data)
        if data.strip():
            self._after_option = False
            self._at_divider = False
            self._after_block = None
            self._saw_text = True
            self._last_text_was_heading = self._heading_depth > 0
            self._paragraph_tail = (self._paragraph_tail + data)[-400:]
            word_seen = any(char.isalnum() for char in data)
            if self._post_marker_valid:
                self._post_marker_text = True
                if word_seen:
                    self._post_marker_word = True
            if self._pending_scene_break is not None:
                self._scene_break_text_seen = True
                self._scene_break_following_text = (
                    self._scene_break_following_text + data)[-400:]
                if word_seen:
                    self._scene_break_word_seen = True

    def _consume_pending_rawdata(self):
        pending = self.rawdata
        self.rawdata = ''
        # Python 3.14 buffers short trailing feeds in _pending instead of rawdata.
        # A chunked feed can leave the trailing suffix there, so include it too;
        # on older versions there is no _pending and rawdata already has it all.
        buffered = getattr(self, '_pending', None)
        if buffered:
            pending += ''.join(buffered)
            self._pending = []
            # close() also clears the buffered-length counter; leave the parser
            # consistent if a caller feeds again after a text accessor.
            if hasattr(self, '_pending_len'):
                self._pending_len = 0
        return pending

    def _finalize_pending_rcdata(self):
        # html.parser buffers RCDATA that is still open at EOF and its close()
        # intentionally will not flush it while cdata_elem is set. Finalise
        # ONLY that buffer, through handle_data so entities are decoded once
        # and the same dispatch applies. Without this, a readable <textarea>
        # left open at EOF silently loses its whole suffix. Unrelated
        # incomplete EOF tags (no cdata_elem) and genuinely unclosed skipped
        # elements (title/script/style) keep their feed-only contracts.
        if self.cdata_elem in ('textarea', 'xmp') and not self._xhtml:
            pending = self._consume_pending_rawdata()
            if pending:
                self.handle_data(pending)
            self.cdata_elem = None
            return
        # #3759: HTMLParser.goahead(0) holds plain text back at EOF when it
        # ends in a cut entity reference (e.g. "tail &am" or "tail &"). Flush
        # only pure text (no '<' markup opener), decoding references once just
        # as HTMLParser.goahead(1) does.
        if self.cdata_elem is None:
            buffered = getattr(self, '_pending', None)
            if self.rawdata or buffered:
                peek = self.rawdata + (''.join(buffered) if buffered else '')
                if '&' in peek and '<' not in peek:
                    pending = self._consume_pending_rawdata()
                    if self.convert_charrefs and getattr(self, '_escapable', True):
                        pending = unescape(pending)
                    self.handle_data(pending)

    def _ensure_skipped_elements_closed(self):
        # Balance is validated here, in the text accessors, rather than by
        # flushing the parser with close(): feed() alone leaves any skipped
        # element still open at the end of the fed document on the stack,
        # while close() would decode/flush buffered trailing data first -
        # including the skipped payload itself - changing extraction
        # semantics for incomplete EOF markup unrelated to skipped elements.
        if self._skip_stack:
            raise ValueError(
                f'unclosed <{self._skip_stack[-1]}> element: '
                'skipped content would hide the rest of the resource')

    def _render_parts(self):
        """Return [(text, anchor_id_or_None)] for the parts stream.

        Scene-break placeholders render as the canonical marker in their own
        paragraph. A placeholder that was still undecided at end of document
        is resolved first, so a trailing rule contributes nothing.
        """
        self._resolve_pending_scene_break()
        rendered = []
        for part in self.parts:
            if isinstance(part, str):
                rendered.append((part, None))
            elif part[0] == 'anchor':
                rendered.append(('', part[1]))
            else:
                # The paragraph break is part of the marker so a dropped
                # placeholder leaves no stray blank line behind, and a
                # navigation label inserted at the next anchor still lands
                # on its own paragraph.
                prefix = ('' if rendered and rendered[-1][0].endswith('\n\n')
                          else '\n\n')
                rendered.append((prefix + SCENE_BREAK_MARKER + '\n\n', None))
        return rendered

    def get_text(self):
        self._finalize_pending_rcdata()
        self._ensure_skipped_elements_closed()
        return ''.join(text for text, _ in self._render_parts())

    def get_text_with_anchor_positions(self):
        """Return extracted text and character offsets for requested anchors."""
        self._finalize_pending_rcdata()
        self._ensure_skipped_elements_closed()
        text_parts = []
        positions = {}
        length = 0
        for text, anchor_id in self._render_parts():
            if anchor_id is not None:
                positions.setdefault(anchor_id, length)
            text_parts.append(text)
            length += len(text)
        return ''.join(text_parts), positions


# Conservative hint for the XML pass below (``HTML_SKIP_OPEN_RE``,
# imported from alexandria_alignment and built from the same SKIP_TAGS set,
# so the #2449 decision shares it): a resource with no possible '<skip-name'
# opening (XML name boundary, case-insensitive) cannot contain a real ignored
# element or a metadata literal that could become a phantom ignored start, so
# it needs neither the UTF-8 copy nor the Expat pass. False positives (e.g.
# a literal opening inside CDATA/PI/DTD text) simply take the XML path.
# Conservative linear hint for possible HTML `hidden` markup. Any occurrence of
# the exact bytes `hidden` engages the strict pass, which then decides with the
# one attribute predicate. This covers a literal `hidden="..."` attribute and a
# DTD internal-subset `<!ATTLIST ... hidden ...>` that defaults it onto every
# element: Expat applies that default exactly as browsers do, so the walker -
# not this hint - must make the hidden decision. False positives (prose,
# `class="hidden"`, `aria-hidden`) simply take the XML path, whose output is
# unchanged when nothing is hidden. A plain substring test is linear and has
# none of the backtracking memory a start-tag regex needs on a huge tag.
_HIDDEN_MARKUP_HINT = 'hidden'
# Conservative linear hint for a possible XHTML ``head`` element (#2561,
# ``XHTML_HEAD_OPEN_RE``, imported from alexandria_alignment): a start
# tag named ``head``, optionally prefixed, never prose that merely contains
# the word. It engages the well-formedness probe and the XML pass, which
# decide by namespace and exact name. The prefix class excludes ``<``, so the
# scans started at different ``<`` never overlap and the search is linear.
# HTML void elements omit no text of their own, so a hidden void element is
# not counted as an omitted element in the extraction report.
_XML_VOID_TAGS = HTML_VOID_TAGS


def _omit_xml_ignored_subtrees(html_content: str, *, anchor_ids=None, stats=None,
                              omit_hidden: bool = True, omit_head: bool = False,
                              keep_subtree_at=None) -> str:
    """Omit true XML ignored subtrees, preserving everything outside them.

    :func:`alexandria_alignment.get_xhtml_text_cut` shares the XML walk and
    omission rules with ``load_epub``. Extraction also tracks anchors, reports
    hidden content and names the resource on failure.

    WHY THE WALK MATTERS. Well-formed XHTML can carry literal skipped-element
    markup inside CDATA sections, comments and processing instructions (only
    the CDATA/comment terminator ends those constructs). HTMLParser's raw-text
    scanning would end the skipped element at the literal close and
    reinterpret a literal open as a phantom element, falsely rejecting the
    book or silently swallowing following chapters. Expat (stdlib, no fetch,
    no entity expansion) locates the real ignored elements in a UTF-8 copy of
    the already-decoded resource; the untouched outside slices - CRLF,
    whitespace, anchors and all - are fed to the HTML extractor instead.
    In XHTML body flow, the XML walk protects foreign names from HTML skips.
    ``omit_hidden`` additionally omits subtrees whose attributes
    match :func:`alexandria_alignment.is_html_hidden_attrs`; the shared
    predicate :func:`html_hidden_handling_applies` answers it for the caller,
    and it is True only for well-formed ``application/xhtml+xml`` resources.
    ``omit_head`` omits every XHTML ``head`` the same way (#2561) and records
    ``stats['head_body_start']`` and ``stats['head_text_line']``;
    ``keep_subtree_at`` returns only the subtree starting at that offset (see
    :func:`alexandria_alignment.cut_xml_subtrees`). A requested anchor that
    either drops is kept as an empty ``<a>`` where the dropped region was, so
    a TOC target there resolves at the cut point, as it did before #2561.
    Nonspoken PIs outside ignored elements are omitted likewise,
    and a DOCTYPE whose internal subset or identifiers could carry literal
    skip markup makes the whole nonspoken prolog be omitted at the root
    element (its lexical start is not directly reported by Expat).
    Resources with no possible skip opening (or hidden markup, when hidden
    handling applies) skip the copy and the XML pass entirely (see
    HTML_SKIP_OPEN_RE and _HIDDEN_MARKUP_HINT).
    This helper is invoked only for application/xhtml+xml resources (see
    extract_epub_text): if the resource is not XML well-formed, a genuine
    ExpatError rejects actionably with the pending ignored element named
    when one is open. No partial transformed output is ever fed on XML
    failure.
    """
    has_hidden_attr = omit_hidden and _HIDDEN_MARKUP_HINT in html_content
    # A malformed chapter with only a template stays readable. The extractor
    # skips the template itself (#3764).
    skip_names = {name.lower() for name in HTML_SKIP_OPEN_RE.findall(html_content)}
    has_skip = bool(skip_names - {'<template'}) or bool(skip_names) and is_well_formed_xml(html_content)
    if (not has_skip and not has_hidden_attr
            and not omit_head and not (needs_xhtml_projection(html_content)
                                       and is_well_formed_xml(html_content))):
        return get_tolerant_xhtml_markup(html_content)

    def track_hidden(name, attrs, line, inside_ignored, in_hidden, hidden_start):
        # Extraction's own extra work: anchors inside a hidden subtree and the
        # hidden_content report. The shared walker owns the cut and the state.
        if not in_hidden:
            return
        lower_name = name.lower()
        if inside_ignored:
            if anchor_ids:
                anchor_id = _get_anchor_id(lower_name, attrs)
                if anchor_id in anchor_ids:
                    stats['hidden_anchors'].add(anchor_id)
            return
        # hidden_start: the outermost hidden element, the one that can omit
        # text and is counted in the report.
        if lower_name not in _XML_VOID_TAGS:
            # A hidden void element (br/img/...) omits no text, so it is not
            # an omitted element in the report.
            stats['hidden_elements'] += 1
            if stats['first_hidden_location'] is None:
                stats['first_hidden_location'] = f'line {line}, <{lower_name}>'
        anchor_id = _get_anchor_id(lower_name, attrs)
        if anchor_ids and anchor_id in anchor_ids:
            stats['hidden_anchors'].add(anchor_id)

    def keep_anchor(name, attrs):
        # The anchor the extractor would have recorded for this element.
        anchor_id = _get_anchor_id(name.lower(), attrs)
        if anchor_id in anchor_ids:
            return f'<a id={quoteattr(anchor_id)}></a>'
        return None

    try:
        cut = get_xhtml_text_cut(
            html_content, omit_hidden=omit_hidden, omit_head=omit_head,
            on_element=track_hidden if stats is not None else None,
            keep_subtree_at=keep_subtree_at,
            relocate_element=keep_anchor if anchor_ids else None,
        )
    except UnicodeEncodeError as error:
        # A declared nonstandard codec can decode to lone surrogates
        # (e.g. unicode_escape with a literal \ud800), which cannot be
        # represented in UTF-8 for the XML pass. Fail closed with an
        # actionable error (the caller adds spine index/resource) instead
        # of silently falling back to the raw-HTML path, which can drop
        # chapters. Ordinary ExpatError tolerant fallback is unaffected.
        raise ValueError(
            'invalid Unicode: decoded resource cannot be encoded as UTF-8'
        ) from error
    except UnicodeDecodeError as error:
        raise ValueError(
            'invalid Unicode: transformed resource cannot be decoded '
            'as UTF-8') from error
    if stats is not None:
        stats['head_body_start'] = cut.head_body_start
        stats['head_text_line'] = cut.dropped_text_line
    if not cut.omitted:
        return html_content
    return cut.visible


def _toc_title_already_present(label, window):
    """Whether `label` is effectively already written in `window`.

    Exact containment first, because it is cheap and covers the common case.
    Then line by line: a heading occupies its own line, so comparing against
    whole lines keeps the ratio meaningful instead of diluting it across 500
    characters of surrounding prose.
    """
    normalized_label = _normalize_toc_label(label)
    if not normalized_label:
        return True
    if normalized_label in _normalize_toc_label(window):
        return True
    for line in window.splitlines():
        normalized_line = _normalize_toc_label(line)
        if not normalized_line:
            continue
        ratio = difflib.SequenceMatcher(
            None, normalized_label, normalized_line).ratio()
        if ratio >= _TITLE_PRESENT_RATIO:
            return True
    return False


def _block_starts_with_toc_label(block, label):
    """Whether `block` opens with the whole `label`, as a heading or a heading
    with a subtitle does. Prose that merely mentions the title does not, and
    `Chapter 10` does not open with `Chapter 1`."""
    normalized_block = _normalize_toc_label(block)
    normalized_label = _normalize_toc_label(label)
    if not normalized_label or not normalized_block.startswith(normalized_label):
        return False
    rest = normalized_block[len(normalized_label):]
    return not rest or not rest[0].isalnum()


def _get_epub_toc_title_decisions(text, anchor_positions, toc_targets, *, hidden_anchors=None):
    decisions = []
    seen = set()
    for fragment, label in toc_targets:
        key = (fragment, label.casefold())
        if key in seen:
            decisions.append({'fragment': fragment, 'label': label, 'position': None,
                              'reason': 'duplicate_navigation_entry'})
            continue
        seen.add(key)
        if fragment is None:
            position = 0
        elif fragment in anchor_positions:
            position = anchor_positions[fragment]
        else:
            reason = ('target_in_hidden_subtree'
                      if hidden_anchors and fragment in hidden_anchors
                      else 'unresolved_anchor')
            decisions.append({'fragment': fragment, 'label': label, 'position': None,
                              'reason': reason})
            continue
        present = _toc_title_already_present(label, text[position:position + 500])
        if position and not present:
            boundary = text.rfind('\n\n', 0, position)
            start = boundary + 2 if boundary >= 0 else 0
            if text.startswith('\n\n', position):
                # A trailing heading anchor and the next block's anchor can
                # share this offset. Only suppress a preceding block that
                # opens with the title, such as the heading itself.
                present = _block_starts_with_toc_label(text[start:position], label)
                if not present:
                    position += 2
            else:
                # Inline anchors use their paragraph start. An anchor after
                # the final paragraph places the title before that paragraph.
                position = start
                present = _toc_title_already_present(label, text[position:position + 500])
                if not present and start >= 2:
                    # The heading just before this paragraph may already say it.
                    previous = text.rfind('\n\n', 0, start - 2)
                    present = _block_starts_with_toc_label(
                        text[previous + 2 if previous >= 0 else 0:start - 2], label)
        reason = 'label_already_near_target' if present else 'insert_navigation_label'
        decisions.append({'fragment': fragment, 'label': label, 'position': position, 'reason': reason})
    return decisions


def _insert_epub_toc_titles(text, anchor_positions, toc_targets, *, decisions=None):
    """Insert missing TOC labels at their resolved positions in one document."""
    if decisions is None:
        decisions = _get_epub_toc_title_decisions(text, anchor_positions, toc_targets)
    insertions = [(row['position'], row['label']) for row in decisions
                  if row['reason'] == 'insert_navigation_label']
    # BACK TO FRONT BY POSITION, not by TOC order. Inserting shifts every
    # offset after the insertion point, so each insert must happen at a
    # position no earlier than the ones already applied. `reversed()` alone
    # gives that only when the TOC happens to list anchors in ascending
    # document order - legal EPUBs need not, and a table of contents that
    # names a later anchor first then lands its title short by the length of
    # everything inserted before it, which can be mid-word.
    # Equal-offset labels are prepended in reverse TOC order so their final
    # order matches the TOC, while distinct offsets still run back to front.
    for position, label in sorted(reversed(insertions), key=lambda entry: entry[0],
                                  reverse=True):
        text = text[:position] + label + '\n\n' + text[position:]
    return text


def get_epub_xhtml_text(data: bytes, *, resource=None) -> str:
    """Decode XHTML using its Unicode byte order or XML encoding declaration.

    ``resource`` names the archive member in the refusal raised when the
    declaration is unreadable and the bytes are not valid UTF-8, so the
    diagnostic identifies the one member that must be fixed.
    """
    return decode_epub_markup(data, resource=resource)


def _is_head_body_chapter(content, href, text):
    """Whether only the body inside the XHTML head is the chapter (#2561).

    Read-aloud's own decision (:func:`epub_readaloud.is_head_body_chapter`),
    asked of the same decoded markup, so extraction and read-aloud choose the
    same chapter text (Rule 15). Read-aloud refuses a document it cannot build
    a tree for - an undefined entity such as ``&nbsp;`` under an external DTD,
    which Expat's well-formedness probe accepts - or cannot segment, so there
    is no decision to share. Extraction then keeps narrating the chapter with
    the words test read-aloud applies: the head body is the chapter when the
    rest of the extracted ``text`` says nothing.
    """
    from epub_readaloud import get_head_body_chapter_decision
    return get_head_body_chapter_decision(content, href, get_fallback_text=lambda: text)


def _get_new_xml_stats():
    return {'hidden_elements': 0, 'first_hidden_location': None, 'hidden_anchors': set(),
            'head_body_start': None, 'head_text_line': None, 'head_body_only': False}


def get_epub_resource_text_with_anchors(html_bytes, href, media_type, anchor_ids, *,
                                        joined_tags=frozenset(), older_ruby=False):
    """Extract a spine resource and retain the positions used for TOC insertions."""
    # text/html RCDATA (<title>, <textarea>) keeps literal markup as
    # text; XHTML stays on the strict XML path with element semantics.
    def extract(content):
        extractor = _HTMLTextExtractor(
            anchor_ids,
            html_rcdata=media_type != 'application/xhtml+xml', joined_tags=joined_tags,
            older_ruby=older_ruby)
        extractor.feed(content)
        # The text accessor validates skipped-element balance.
        # close() is deliberately not called here: it would flush
        # incomplete EOF markup (and decode buffered skipped
        # content) into extraction, changing feed-only semantics.
        # Ruby is the one collector that must still emit at EOF.
        extractor.flush_unclosed_ruby()
        text, positions = extractor.get_text_with_anchor_positions()
        if media_type != 'application/xhtml+xml':
            # XHTML counts these in its own XML pass, before the extractor.
            xml_stats.update(hidden_elements=extractor.hidden_elements,
                             first_hidden_location=extractor.first_hidden_location,
                             hidden_anchors=extractor.hidden_anchors)
        return text, positions, extractor.anchor_counts

    xml_stats = _get_new_xml_stats()
    html_content = get_epub_xhtml_text(html_bytes, resource=href)
    # XHTML resources are XML: omit true ignored subtrees via
    # the strict XML path (a malformed XHTML resource with a
    # skip-tag opening rejects actionably, exactly as before this
    # feature). Hidden omission is gated by the one shared
    # predicate (Rule 15): well-formed application/xhtml+xml.
    # The probe below uses the extraction pass's own Expat
    # configuration (DefaultHandler, no entity expansion), so
    # extraction and load_epub agree on "well-formed". Only a
    # document the predicate accepts may let a hidden attribute
    # engage the strict pass; a malformed one keeps origin/main's
    # gate exactly (skip-tag openings only), so its output or
    # refusal is byte-identical to origin/main and a hidden-only
    # document is narrated, never newly refused. The tolerant HTML
    # parser honors aria-hidden independently of the HTML hidden attribute.
    # The XHTML head is omitted under the same predicate (#2561):
    # read-aloud never maps it, because a reading system parses the
    # document as XML and does not render it. text/html keeps
    # narrating stray head flow, which an HTML parser renders.
    # Rebind so the original string is released before the
    # HTML parser accumulates its parts; html_bytes (used for
    # report hashes) is unchanged by this.
    source = None
    omit_hidden = False
    if media_type == 'application/xhtml+xml':
        has_aria = HtmlFlowParser.needs_aria_projection(html_content)
        has_hidden = _HIDDEN_MARKUP_HINT in html_content
        has_head = bool(XHTML_HEAD_OPEN_RE.search(html_content))
        xml_semantics = (has_hidden or has_head or has_aria) and html_hidden_handling_applies(
            media_type, xml_well_formed=is_well_formed_xml(html_content))
        apply_head = has_head and xml_semantics
        omit_hidden = has_hidden and xml_semantics
        cut_content = _omit_xml_ignored_subtrees(
            html_content, anchor_ids=anchor_ids, stats=xml_stats,
            omit_hidden=omit_hidden, omit_head=apply_head)
        if xml_stats['head_body_start'] is not None:
            # Kept only for the rare older-book fallback below.
            source = html_content
        html_content = cut_content
        if not xml_semantics and has_aria:
            html_content = HtmlFlowParser.get_visible_markup(html_content)
    text, positions, anchor_counts = extract(html_content)
    head_body_start = xml_stats.pop('head_body_start')
    if head_body_start is not None and _is_head_body_chapter(source, href, text):
        # Read-aloud's fallback (epub_readaloud.get_xhtml_segments): that body
        # alone is the chapter. The second walk covers the whole document, so
        # its hidden-content and dropped-text report replaces the first.
        xml_stats = _get_new_xml_stats()
        text, positions, anchor_counts = extract(_omit_xml_ignored_subtrees(
            source, anchor_ids=anchor_ids, stats=xml_stats, omit_hidden=omit_hidden,
            omit_head=True, keep_subtree_at=head_body_start))
        del xml_stats['head_body_start']
        xml_stats['head_body_only'] = True
    return text, positions, anchor_counts, xml_stats


def _apply_epub_encoding_warnings(report, data, visible, member, spine_index):
    """Report only text kept in the script, under its own source encoding."""
    for reason, count in (
            ('literal_replacement_character', visible.count('\ufffd')),
            ('ambiguous_mixed_encoding', get_epub_mixed_encoding_count(data, visible))):
        if count:
            report.apply_row('encoding_warning', resource=member, spine_index=spine_index,
                             reason=reason, count=count)


def extract_epub_text(epub_path: str, *, archive_bytes: bytes | None = None, include_report=False,
                      include_navigation_only=False):
    """Extract plain text from an EPUB file, ordered by spine (reading order).

    Parses the EPUB ZIP structure directly using stdlib only:
    META-INF/container.xml -> .opf manifest+spine -> XHTML content files.

    ``include_report`` returns ``(text, report)``. ``include_navigation_only``
    returns ``(text, report_or_None, navigation_only)``. A captured upload with
    an export warning includes its report even without opt-in. This lets one caller
    (the upload route) act on the extractor's own spine classification without
    a second pass over the same bytes.
    """
    if include_report and archive_bytes is None:
        with open(epub_path, 'rb') as source:
            archive_bytes = source.read(MAX_SCRIPT_UPLOAD_BYTES + 1)
        if len(archive_bytes) > MAX_SCRIPT_UPLOAD_BYTES:
            raise ValueError('EPUB exceeds source upload limit')
    report = EpubExtractionReport(archive_bytes) if include_report else None
    if archive_bytes is None:
        validate_epub_archive(epub_path)
    else:
        validate_epub_archive(epub_path, archive_bytes=archive_bytes)
    source = io.BytesIO(archive_bytes) if archive_bytes is not None else epub_path
    with zipfile.ZipFile(source, 'r') as zf, Html5Reader() as html5_reader:
        # Share the package parser with bounded publication metadata review.
        if report is not None:
            opf_path, opf, package_details = get_epub_package(
                zf, include_details=True, require_safe_names=True)
            report.apply_row('package', resource=opf_path, sha256=hashlib.sha256(zf.read(opf_path)).hexdigest(),
                             digest_scope='original_archive_member_bytes', **package_details)
        else:
            opf_path, opf = get_epub_package(zf, require_safe_names=True)
        # Detect OPF namespace (varies between EPUB 2 and 3)
        opf_ns = opf.tag.split('}')[0] + '}' if '}' in opf.tag else ''

        # Build manifest from the package's direct manifest children. EbookLib
        # reads the same set, so an OPF-namespaced element elsewhere (metadata,
        # for example) cannot supply a spine item or navigation properties.
        manifest_element = opf.find(f'{opf_ns}manifest')
        manifest_items = (manifest_element.findall(f'{opf_ns}item')
                          if manifest_element is not None else ())
        validate_epub_manifest_ids(item.get('id') for item in manifest_items)
        manifest, manifest_item_ids = get_epub_manifest(opf_path, manifest_items)

        # Get spine order. Keep each itemref beside its idref: the ``linear``
        # attribute is read from the same element read-aloud reads.
        spine_items = []
        for itemref in get_spine_itemrefs(opf, opf_ns):
            idref = itemref.get('idref')
            if idref:
                spine_items.append((idref, itemref))
        spine_ids = [item_id for item_id, _itemref in spine_items]

        resolver = EpubResourceResolver(
            zf.namelist(),
            declared_paths=get_declared_manifest_paths(manifest),
            package_path=opf_path)
        if report is not None:
            # Identical duplicate member names are not an ambiguity: zipfile
            # reads the last copy (main's behaviour). Name them once.
            for name, count in resolver.duplicate_members:
                report.apply_row('duplicate_archive_member', member=name,
                                 count=count)
        spine_index_by_key = get_spine_index_by_key(
            manifest[item_id]['path'] if item_id in manifest else None
            for item_id in spine_ids)

        # 3. Read EPUB3 navigation, falling back to EPUB2 NCX.
        from epub_readaloud import (MissingNavTarget, get_readaloud_navigation_points, get_readaloud_toc_status,
                                    validate_readaloud_link, validate_readaloud_spine,
                                    validate_retained_nav_count)
        omitted = get_epub_navigation_omissions(zf, opf, opf_ns, manifest, resolver)
        toc_manifest = {key: item for key, item in manifest.items() if key not in omitted}
        omitted_names = set(omitted.values())
        archive_paths = set(zf.namelist()) - omitted_names
        # Keep the first publication problem outside the report's row budget.
        blocker = None
        try:
            preflight_retained_members(zf.infolist(), omitted_nav=omitted_names)
            validate_retained_nav_count([item for item in manifest_items
                                         if item.get('id') not in omitted
                                         and is_navigation_document(item.get('properties'))])
            validate_readaloud_spine([key for key in spine_ids if key not in omitted])
        except ValueError as error:
            blocker = error

        missing_target = None

        def check_link(path, href, *, ncx=False):
            nonlocal blocker, missing_target
            if blocker is None:
                try:
                    validate_readaloud_link(path, href, archive_paths, resolver=resolver)
                except MissingNavTarget as error:
                    if ncx:
                        blocker = error
                    elif missing_target is None:
                        missing_target = href[:480]
                except ValueError as error:
                    blocker = error

        tocs = []
        encoding_notices = []
        evidence = EpubNavigationEvidence(zf.read, resolver, toc_manifest, opf.find(opf_ns + 'spine'),
                                          on_warning=encoding_notices.append)
        toc_entries, navigation = get_epub_toc_entries(
            zf, opf, opf_ns, toc_manifest, resolver=resolver, report=report, evidence=evidence,
            spine_index_by_key=spine_index_by_key, on_link=check_link, on_toc=tocs.append)
        used_ncx = navigation[-1][1] == 'selected_epub2_navigation'
        replacement = None
        if blocker is None and (report is not None or include_navigation_only):
            try:
                _, replacement = get_readaloud_navigation_points(
                    zf, toc_manifest, opf_path, opf.find(opf_ns + 'spine'),
                    toc_status=get_readaloud_toc_status(tocs, navigation),
                    ncx_selected=used_ncx, omitted=omitted_names, resolver=resolver,
                    prepare_navigation=partial(get_epub_navigation_export_bytes, evidence=evidence))
            except ValueError as error:
                blocker = error
        skipped = []
        for key, member in omitted.items():
            if is_ncx_document(manifest[key]['media_type']):
                reason = 'unusable_ncx_skipped' if is_safe_epub_member_name(member) else 'unsafe_ncx_skipped'
            else:
                reason = 'unsafe_navigation_replaced_by_ncx' if used_ncx else 'unsafe_navigation_skipped'
            skipped.append((member, reason))
        navigation = skipped + navigation
        navigation_head = None
        if report is not None or (include_navigation_only and blocker is None):
            # Export also keeps NCX files that supplied no titles. Check
            # their retained bytes even when the upload omits the report.
            reported = {resource for resource, _ in navigation}
            checked = {resource for resource, reason in navigation if reason == 'selected_epub2_navigation'}
            for item in toc_manifest.values():
                if not is_ncx_document(item['media_type']):
                    continue
                try:
                    member, _ = resolver.resolve(item['path'], context='navigation document')
                except EpubAmbiguousResourceError:
                    continue
                if member and member not in checked and is_safe_epub_member_name(member):
                    checked.add(member)
                    if blocker is not None and member in reported:
                        continue
                    raw = zf.read(member)
                    if report is not None and member not in reported:
                        _prepare_navigation_import(raw, member, report, evidence)
                    if blocker is None:
                        try:
                            get_epub_navigation_export_bytes(raw, member, retained_only=True, evidence=evidence)
                        except EpubMarkupRefusal as error:
                            blocker = error
        if report is not None:
            for resource, reason in navigation:
                report.apply_row('navigation_source', resource=resource, reason=reason)
                if reason in ('selected_epub2_navigation', 'selected_epub3_navigation'):
                    # Inserted titles use the navigation codec, not the chapter's.
                    # Keep only the bounded declaration for the report.
                    with zf.open(resource) as stream:
                        navigation_head = (resource, stream.read(EPUB_XML_DECL_MAX_BYTES + 3))
        toc_by_path = {}
        for path, fragment, label in toc_entries:
            toc_by_path.setdefault(path, []).append((fragment, label))

        # 4. Extract text from each spine item in order.
        chapters = []
        reader_warnings = {}  # by chapter
        processed_paths = set()
        skipped_paths = {}
        # Text documents declared in the spine, and how many of those are
        # navigation documents. An empty import whose only text document was
        # the navigation document can say so instead of refusing generically.
        text_documents = 0
        navigation_documents = 0
        for spine_index, (item_id, itemref) in enumerate(spine_items):
            item = manifest.get(item_id)
            if item is None:
                if item_id in manifest_item_ids:
                    # The item exists but its href is external (or absent), so
                    # it has no in-archive resource to read.
                    reason = 'has no in-archive href'
                else:
                    reason = 'not found'
                raise EpubMissingSpineResourceError(
                    f'Missing EPUB spine resource at spine index {spine_index}: '
                    f'manifest item {item_id!r} {reason}',
                    spine_index=spine_index, item_id=item_id, resource=None)
            # One canonical media-type value drives both spine admission
            # and the strict-XML dispatch below (RFC 6838 sec. 4.2: MIME
            # type/subtype is case-insensitive). Parameters are stripped
            # from the value, never searched for HTML classification.
            media_type = item['media_type'].split(';', 1)[0].strip().lower()
            declared_href = item['path']
            # The EPUB 3 navigation document is a table of contents, not
            # story text. Read-aloud already skips the whole document, so
            # extraction skips it too (either one skipping only part would
            # make the two disagree about what text the book contains).
            # Only an (X)HTML document can be the navigation document: a
            # non-HTML item that also declares properties="nav" is not a
            # table of contents and follows the non-text spine exception
            # below (it must keep importing, as before #2324/#2325).
            if is_html_document(item['media_type']) and is_navigation_document(item['properties']):
                # Every navigation document is advisory, a missing or
                # ambiguous in-spine (X)HTML nav included (#2455's rule,
                # decided for #2461 r7). A nav carries no narrated text, so an
                # absent member drops the table of contents and the chapters
                # still import, exactly as main imported these books. The
                # spine row is the warning; the navigation_source rows above
                # already name the lost nav.
                try:
                    member, recovered = resolver.resolve(
                        declared_href, spine_index=spine_index)
                except EpubAmbiguousResourceError:
                    member, recovered = None, False
                if member is None:
                    skipped_paths[declared_href] = 'missing_archive_resource'
                    if report is not None:
                        report.apply_row('spine', index=spine_index,
                                         item_id=item_id,
                                         resource=declared_href,
                                         reason='missing_archive_resource')
                    continue
                navigation_documents += 1
                skipped_paths[member] = 'navigation_document'
                if report is not None:
                    recovery_fields = {}
                    if recovered:
                        report.apply_resource_recovery(
                            context='spine', spine_index=spine_index,
                            item_id=item_id, href=declared_href, member=member)
                        recovery_fields = {'declared_href': declared_href,
                                           'path_resolution': 'normalized_full_path'}
                    report.apply_row('spine', index=spine_index, item_id=item_id,
                                     resource=member, reason='navigation_document',
                                     **recovery_fields)
                continue
            if not is_html_document(item['media_type']):
                # A deliberately non-text entry is never read. Resolve it so a
                # case-recovered image reports `non_html_resource` against the
                # member a navigation target now names, but keep main's import
                # for a missing or ambiguous image: it cannot change the text.
                try:
                    member, recovered = resolver.resolve(
                        declared_href, spine_index=spine_index)
                except EpubAmbiguousResourceError:
                    member, recovered = None, False
                reported_resource = member if member is not None else declared_href
                skipped_paths[reported_resource] = 'non_html_resource'
                if report is not None:
                    recovery_fields = {}
                    if recovered and member is not None:
                        report.apply_resource_recovery(
                            context='spine', spine_index=spine_index,
                            item_id=item_id, href=declared_href, member=member)
                        recovery_fields = {'declared_href': declared_href,
                                           'path_resolution': 'normalized_full_path'}
                    report.apply_row('spine', index=spine_index, item_id=item_id,
                                     resource=reported_resource,
                                     reason='non_html_resource', **recovery_fields)
                continue
            member, recovered = resolver.resolve(declared_href, spine_index=spine_index)
            if member is None:
                raise EpubMissingSpineResourceError(
                    f'Missing EPUB spine resource at spine index {spine_index}: '
                    f'{declared_href!r} is not in the archive',
                    spine_index=spine_index, item_id=item_id, resource=declared_href)
            validate_retained_member_name(member)
            href = member
            # Counted before the linear decision: this is a declared text
            # document even when it is outside the primary reading order, so a
            # book with a nav plus only non-linear chapters is not misreported
            # as navigation-only.
            text_documents += 1
            if not is_linear_spine_item(itemref):
                # A ``linear="no"`` document is outside the primary reading
                # order. Read-aloud skips it and load_epub skips it, so
                # narration must skip it too (Rule 15): otherwise the script
                # holds text the read-aloud EPUB has no document for. Resolve
                # first, so a missing or ambiguous member still refuses with
                # the same diagnostics as a linear spine item.
                skipped_paths[href] = 'non_linear_spine_item'
                if report is not None:
                    recovery_fields = {}
                    if recovered:
                        report.apply_resource_recovery(
                            context='spine', spine_index=spine_index,
                            item_id=item_id, href=declared_href, member=href)
                        recovery_fields = {'declared_href': declared_href,
                                           'path_resolution': 'normalized_full_path'}
                    report.apply_row('spine', index=spine_index, item_id=item_id,
                                     resource=href, reason='non_linear_spine_item',
                                     **recovery_fields)
                continue
            html_bytes = zf.read(href)
            targets = toc_by_path.get(href, [])
            anchor_ids = {fragment for fragment, _ in targets if fragment}
            html5 = html5_reader.get_chapter(
                html_bytes, media_type, href, on_warning=partial(reader_warnings.__setitem__, href))
            try:
                text, anchor_positions, anchor_counts, xml_stats = get_epub_resource_text_with_anchors(
                    *((html5.xhtml, href, 'application/xhtml+xml') if html5 else (html_bytes, href, media_type)),
                    anchor_ids)
            except ValueError as error:
                # Report and ordinary extraction share this path, so a
                # malformed resource is an actionable error in both. The
                # static reason and bounded spine index come before the
                # user-controlled resource path, so diagnostics truncation
                # (2000 chars) cannot push the reason out of the detail
                # for a very long internal member name. Resource text is
                # never included.
                message = (f'Malformed EPUB resource at spine index '
                           f'{spine_index}: {error}')
                if repr(href) not in str(error):
                    # The shared markup refusals and the #2368 strict
                    # fallback already name the resource; append it only for
                    # a cause that does not, so the name appears once
                    # (review 4 N5).
                    message += f' (resource {href!r})'
                raise ValueError(message) from error
            # The report names a line of the page in the book, not of the XHTML.
            hidden = vars(html5) if html5 else xml_stats
            hidden_count = hidden['hidden_elements']
            first_hidden_location = hidden['first_hidden_location']
            hidden_anchors = xml_stats['hidden_anchors']
            if report is not None:
                recovered_page = get_epub_utf8_recovery(html_bytes)
                if recovered_page is not None:
                    report.apply_row('encoding_warning', resource=href, spine_index=spine_index,
                                     reason='recovered_utf8', count=1)
                _apply_epub_encoding_warnings(report, recovered_page or html_bytes, text, href, spine_index)
            body_characters = len(text.strip())
            processed_paths.add(href)
            decisions = (_get_epub_toc_title_decisions(text, anchor_positions, targets,
                                                       hidden_anchors=hidden_anchors)
                         if report is not None else None)
            insertion_options = {'decisions': decisions} if report is not None else {}
            text = _insert_epub_toc_titles(text, anchor_positions, targets, **insertion_options).strip()
            if report is not None:
                if recovered:
                    report.apply_resource_recovery(
                        context='spine', spine_index=spine_index, item_id=item_id,
                        href=declared_href, member=href)
                if navigation_head is not None:
                    member, head = navigation_head
                    titles = '\n'.join(row['label'] for row in decisions
                                       if row['reason'] == 'insert_navigation_label')
                    _apply_epub_encoding_warnings(report, head, titles, member, spine_index)
                for decision in decisions:
                    report.apply_row('navigation_target', resource=href, spine_index=spine_index,
                                     coordinate_scope='plain_resource_before_titles_and_normalization',
                                     anchor_occurrences=anchor_counts.get(decision['fragment'], 0),
                                     **decision)
                if hidden_count:
                    report.note_html_hidden_omitted()
                    report.apply_row('hidden_content', resource=href, spine_index=spine_index,
                                     reason='html_hidden_attribute',
                                     omitted_elements=hidden_count,
                                     first_location=first_hidden_location)
                if xml_stats['head_text_line'] is not None:
                    # Text the XHTML head rule dropped (#2561); read-aloud
                    # never maps it either.
                    report.apply_row('omitted_content', resource=href, spine_index=spine_index,
                                     reason='xhtml_head_not_spoken',
                                     head_body_only=xml_stats['head_body_only'],
                                     first_location=f"line {xml_stats['head_text_line']}")
                resolved = list(anchor_positions.values())
                report.apply_row('resource_policy', resource=href,
                                 reason='all_extracted_text_kept_including_before_first_target',
                                 characters_before_first_resolved_anchor=min(resolved) if resolved else None,
                                 duplicate_anchor_policy='first_occurrence',
                                 inserted_navigation_labels=sum(row['reason'] == 'insert_navigation_label' for row in decisions),
                                 body_characters_before_titles=body_characters)
                spine_recovery_fields = (
                    {'declared_href': declared_href, 'path_resolution': 'normalized_full_path'}
                    if recovered else {})
                report.apply_row('spine', index=spine_index, item_id=item_id, resource=href,
                                 reason='included' if body_characters else 'navigation_label_only' if text else 'no_readable_text',
                                 resource_sha256=hashlib.sha256(html_bytes).hexdigest(),
                                 text_sha256=hashlib.sha256(normalize_extracted_text(text).encode('utf-8')).hexdigest(),
                                 **spine_recovery_fields)
            if text:
                chapters.append(text)

        if report is not None:
            # main's label parity: a navigation target is "in the manifest"
            # only when an item declares that path exactly. A resolved member
            # must not change the label (it can be another item's exact file).
            manifest_paths = set(get_declared_manifest_paths(manifest))
            for path, fragment, label in toc_entries:
                if path not in processed_paths:
                    report.apply_row('navigation_target', resource=path, fragment=fragment, label=label,
                                     reason=skipped_paths.get(path) or ('missing_archive_resource' if path not in archive_paths
                                         else 'target_not_in_manifest' if path not in manifest_paths else 'target_outside_spine_not_extracted'))
    text = normalize_extracted_text('\n\n'.join(chapters))
    navigation_only = bool(navigation_documents) and not text_documents
    extracted = report.get_report(text) if report is not None else None
    if (blocker or omitted or replacement or missing_target) and (report is not None or include_navigation_only):
        if extracted is None:
            extracted = {}
        if blocker:
            detail = str(blocker)[:512]
            warning = f'Read-along export is unavailable. {detail}'
            if isinstance(blocker, UnsafeEpubMember):
                key = 'script.upload.unsafe-member'
                values = {'member': blocker.member[:480]}
            else:
                key = 'script.upload.readaloud-warning'
                values = {'detail': detail}
        elif replacement:
            members = ', '.join([replacement, *omitted.values()])[:480]
            warning = f'Could not use EPUB navigation files {members}. Read-along export will rebuild navigation from the NCX.'
            key = 'script.upload.rebuilt-nav'
            values = {'members': members}
        elif missing_target:
            warning = f'Read-along export will skip table of contents links to missing files, including {missing_target}.'
            key = 'script.upload.missing-nav-target'
            values = {'href': missing_target}
        elif len(skipped) == 1 and skipped[0][1] == 'unsafe_navigation_replaced_by_ncx':
            member = skipped[0][0][:480]
            warning = f'Skipped unsafe EPUB navigation file {member}. Using the NCX table of contents.'
            key = 'script.upload.replaced-nav'
            values = {'member': member}
        else:
            members = ', '.join(omitted.values())[:480]
            warning = f'Skipped unsafe EPUB navigation files: {members}'
            key = 'script.upload.skipped-navigation'
            values = {'members': members}
        extracted.update(readaloud_warning=warning, readaloud_warning_key=key,
                         readaloud_warning_values=values)
    if encoding_notices:
        warning = ('The EPUB table of contents can be read in two encodings. '
                   'Check the chapter titles before recording.')
        logger.warning(warning)
        if include_navigation_only or include_report:
            if extracted is None:
                extracted = {}
            if extracted.get('readaloud_warning'):
                extracted['readaloud_warning'] += ' ' + warning
                extracted['ambiguous_navigation_encoding'] = True
            else:
                extracted.update(readaloud_warning=warning,
                                 readaloud_warning_key='script.upload.ambiguous-navigation',
                                 readaloud_warning_values={})
    if reader_warnings and (include_navigation_only or include_report):
        resource, warning = next(iter(reader_warnings.items()))
        if len(reader_warnings) > 1:
            warning += f' ({len(reader_warnings)} chapters)'
        if extracted is None:
            extracted = {}
        extracted['readaloud_warning'] = ' '.join(filter(None, [extracted.get('readaloud_warning'), warning]))
        # The page writes this sentence in its own language, after any other.
        extracted['html_reader_warning'] = {
            'count': len(reader_warnings), 'resource': resource[:480],
            'command': html5_reader.install_command}
    if include_navigation_only:
        return text, extracted, navigation_only
    if extracted is not None:
        return text, extracted
    return text


def _get_upload_hash(path: str) -> str:
    """Return an advisory SHA-256 hint from a bounded size/mtime cache."""
    stat = os.stat(path)
    version = (stat.st_size, stat.st_mtime_ns)
    with _upload_hash_lock:
        cached = _upload_hash_cache.get(path)
        if cached is not None and cached[0] == version:
            _upload_hash_cache.move_to_end(path)
            return cached[1]
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _upload_hash_lock:
        _upload_hash_cache[path] = (version, value)
        _upload_hash_cache.move_to_end(path)
        while len(_upload_hash_cache) > MAX_UPLOAD_HASH_CACHE_ENTRIES:
            _upload_hash_cache.popitem(last=False)
    return value


def _get_fresh_upload_hash(path: str) -> str:
    """Return a fresh bounded SHA-256 for a named upload, bypassing the cache.

    Pure read via the shared scope capture (streaming, single-link and
    descriptor/path identity checks, no whole-file buffering). The
    size/mtime cache above is advisory only: a same-size rewrite with a
    restored mtime keeps its cached digest, so destructive dedupe must
    confirm the candidate's current bytes here before reusing it. Raises
    FileNotFoundError, ValueError or OSError when the file is missing,
    changed while reading, oversized, or otherwise unverifiable. Callers
    skip invalid candidates and abort publication on storage faults.
    """
    absolute = os.path.abspath(path)
    proof, _raw = capture_scope_file(os.path.dirname(absolute),
                                     os.path.basename(absolute),
                                     limit=MAX_SCRIPT_UPLOAD_BYTES)
    if not proof.get('exists') or proof.get('sha256') is None:
        raise FileNotFoundError(path)
    return proof['sha256']


def _evict_disproven_upload_hash_hint(candidate_path: str, cached_entry) -> None:
    """Drop a stale advisory hint disproven by a fresh read.

    Cache invalidation only: the fresh authority already proved the current
    bytes differ from the advisory digest, so the cached (size, mtime)
    entry is stale. The entry is removed only when it is still the exact
    immutable tuple observed after the advisory lookup, so a newer or
    ABA replacement installed during the fresh read is never clobbered. A
    later advisory miss rehashes the current bytes. Failed or cancelled
    fresh reads never reach this helper.
    """
    if cached_entry is None:
        return
    with _upload_hash_lock:
        if _upload_hash_cache.get(candidate_path) is cached_entry:
            _upload_hash_cache.pop(candidate_path, None)


def _reraise_fresh_io_error(error):
    """Abort on storage faults while keeping legacy unreadable candidates skippable."""
    if isinstance(error, OSError) and error.errno not in (
            None, errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM):
        raise error


def _is_candidate_upload_hash_match(candidate_path: str, digest: str) -> bool:
    """Return True only when a candidate matches digest on both hashes.

    Shared candidate policy for TXT/MD and EPUB dedupe (Rule 15): the
    advisory size/mtime cache is a pre-filter only; a match also requires
    the bounded fresh read in _get_fresh_upload_hash. When the advisory
    digest matches but the fresh read succeeds with a different digest,
    just that disproven cached hint is evicted so later checks do not
    repeat the fresh scan. Missing, invalid or inaccessible candidates are
    conservative non-matches without eviction. Unexpected storage errors
    abort publication before a different candidate can be selected. Control-flow
    exceptions such as CancelledError (a BaseException, not
    ValueError/OSError) always propagate exactly.
    """
    try:
        if _get_upload_hash(candidate_path) != digest:
            return False
    except (ValueError, OSError) as error:
        _reraise_fresh_io_error(error)
        return False
    # Capture the exact advisory tuple that matched, then release the lock
    # before any fresh I/O. If the hint is absent or its digest differs
    # from the expected one, there is nothing to invalidate.
    with _upload_hash_lock:
        cached_entry = _upload_hash_cache.get(candidate_path)
        if cached_entry is not None and cached_entry[1] != digest:
            cached_entry = None
    try:
        fresh_digest = _get_fresh_upload_hash(candidate_path)
    except (ValueError, OSError) as error:
        _reraise_fresh_io_error(error)
        return False
    if fresh_digest == digest:
        return True
    _evict_disproven_upload_hash_hint(candidate_path, cached_entry)
    return False


def _reuse_duplicate_upload(path: str) -> tuple[str, bool]:
    """Remove path and return an existing identical text upload when present."""
    # Serialize the scan-and-remove decision. Without this, two identical
    # concurrent uploads can each select the other as canonical and remove
    # both files, or one scan can stat a path the other just removed.
    with _upload_dedupe_lock:
        owned = isinstance(path, OwnedSourceUploadStage)
        size = path.size if owned else os.path.getsize(path)
        if owned:
            # The sealed descriptor digest is the fresh authority.
            digest = path.sha256()
        else:
            # Legacy str incoming: a cached digest could be stale after a
            # same-size/restored-mtime rewrite, so it is never used here.
            # The fresh digest is computed lazily below, once a distinct
            # eligible candidate actually exists, so a unique input is not
            # read needlessly before the scan.
            digest = None
        for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name):
            try:
                # Windows DirEntry.stat can leave st_nlink at zero. Query the
                # actual named file before applying the single-link rule.
                facts = os.lstat(entry.path)
                if (not entry.is_file(follow_symlinks=False)
                        or facts.st_nlink != 1 or entry.path == path or
                        os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS or
                        facts.st_size != size):
                    continue
                if not owned and os.path.samefile(entry.path, path):
                    # The exact-string check above cannot see an equivalent
                    # spelling of the incoming file itself (absolute "./",
                    # relative, or Windows differing case). Exclude the
                    # same native file so it can never select and delete
                    # its own bytes.
                    continue
                if digest is None:
                    # First eligible distinct candidate: confirm the legacy
                    # incoming bytes freshly before any candidate is
                    # considered. Failure retains it.
                    try:
                        digest = _get_fresh_upload_hash(path)
                    except (ValueError, OSError) as error:
                        _reraise_fresh_io_error(error)
                        return path, False
                # Advisory cache pre-filter only: confirm current bytes
                # before the destructive removal below.
                if _is_candidate_upload_hash_match(entry.path, digest):
                    path.close() if owned else os.remove(path)
                    return entry.path, True
            except FileNotFoundError:
                continue
    return path, False


def _get_reusable_uploads() -> List[dict]:
    """List uploads with freshly captured SHA-256, or None when unverifiable."""
    uploads = []
    for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name.casefold()):
        try:
            facts = os.lstat(entry.path)
            if (not entry.is_file(follow_symlinks=False) or not stat.S_ISREG(facts.st_mode)
                    or facts.st_nlink != 1
                    or os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS):
                continue
            try:
                digest = _get_fresh_upload_hash(entry.path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                digest = None
            uploads.append({
                "filename": entry.name, "size": facts.st_size, "modified": facts.st_mtime,
                "sha256": digest,
            })
        except FileNotFoundError:
            continue
    return uploads


def _encode_epub_text(text):
    """Validate and encode potentially large extracted text off the event loop."""
    return text.encode('utf-8') if text.strip() else None


def _apply_upload_selection(path, before_publication=None):
    # Retain the kernel task barrier while slow metadata/book I/O runs, without
    # retaining the local task mutex on another ASGI handler's thread.
    with ensure_book_switch_allowed(hold_task_mutex=False):
        try:
            options = {'timeout': 0}
            from docx_publication import capture_docx_group
            capture_docx_group(path)
            if before_publication is not None:
                options['before_publication'] = before_publication
            return apply_book_input_selection(DATA_DIR, path,
                secure_filename(os.path.splitext(os.path.basename(path))[0]),
                saved_books_root=SCRIPTS_DIR, **options)
        except TimeoutError:
            raise HTTPException(status_code=409, detail=(
                'Book metadata is busy; retry the selection shortly.')) from None
        except ValueError as error:
            raise_book_record_fault(error)
            raise HTTPException(status_code=409, detail=(
                'Book metadata requires inspection; existing book files were preserved.')) from None


def _select_upload(filename: str, *, include_identity=False):
    safe_name = _require_safe_filename(filename, "Invalid upload filename")
    path = os.path.join(UPLOADS_DIR, safe_name)
    try:
        facts = os.lstat(path)
    except OSError:
        facts = None
    if (facts is None or not stat.S_ISREG(facts.st_mode) or facts.st_nlink != 1
            or os.path.splitext(path)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS):
        raise HTTPException(status_code=404, detail=f"Reusable upload '{filename}' not found.")
    token = _apply_upload_selection(path)
    return (path, token) if include_identity else path


def _is_single_link_regular_file(path):
    try:
        facts = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(facts.st_mode) and facts.st_nlink == 1


@router.get("/api/uploads")
async def list_reusable_uploads():
    return await asyncio.to_thread(_get_reusable_uploads)


class ExistingUploadRequest(BaseModel):
    filename: str


@router.post("/api/uploads/select")
async def select_existing_upload(request: ExistingUploadRequest):
    path, token = await asyncio.to_thread(_select_upload, request.filename, include_identity=True)
    return {"status": "selected", "stored_filename": os.path.basename(path), "path": path,
            "book_identity_token": token}


SINGLE_NARRATOR_PREVIEW_CHARS = 4000


def _get_single_narrator_source_preview(*, include_metrics=False, probe=False):
    """Bounded, book-bound source preview for the single-narrator guide (#1724).

    Read-only: takes no path input, reads only the active book's recorded
    source (state.json input_file_path), applies the existing ownership/size
    controls, and never writes. Returns a truncated excerpt plus the source
    digest and book token so the client can bind inspection to this source.

    The read is descriptor-confined via project_scope_files.capture_scope_file
    (both for DOCX groups and for plain TXT/MD sources): a realpath/lstat
    check followed by open() is not sufficient here because a swapped source
    parent (e.g. a junction substituted after the check) would otherwise
    feed outside bytes under the trusted pathname. capture_scope_file opens
    via os.open and freezes the file version before/after the read, so any
    swap mid-read fails instead of returning outside bytes.
    """
    from docx_publication import capture_docx_group
    from project_scope_files import capture_scope_file
    from source_encoding import get_decoded_source_text
    from script_selection_binding import is_script_selection_pending

    def load_book_state():
        # Bounded strict selection-state reader shared with script
        # generation (duplicate keys, nonfinite numbers, size and
        # descriptor confinement). Missing is distinct from corrupt or
        # unreadable: safe_load_json would fold both into {} and
        # misreport a corrupt book as "No input file selected".
        from script_selection_binding import _read_selection_state
        try:
            return _read_selection_state(DATA_DIR, required=False)
        except ValueError:
            raise HTTPException(status_code=409, detail=(
                "Active book state is corrupt; restore it before previewing the source."))
        except OSError:
            raise HTTPException(status_code=409, detail=(
                "Active book state is unreadable; restore it before previewing the source."))

    with ensure_book_state(DATA_DIR):
        state = load_book_state()
        source_path = state.get("input_file_path")
        if not isinstance(source_path, str) or not source_path:
            with mark_expected_probe_response(expected=probe and (source_path is None or source_path == '')):
                raise AppError(400, 'No input file selected for the active book.', key='error.upload.no_input_active')
        # Resolve exactly like the shared generation/source capture
        # resolver (_capture_raw_source): relative spellings resolve
        # against the process CWD, never silently against DATA_DIR, so
        # preview shows the exact source generation reads. Confine to
        # DATA_DIR by spelling (no trust yet); the descriptor capture
        # below re-checks containment and freezes file identity.
        root_abs = Path(os.path.abspath(DATA_DIR))
        source_abs = Path(os.path.abspath(source_path))
        try:
            relative = source_abs.relative_to(root_abs)
        except ValueError:
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.")
        if not relative.parts:
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.")
        # No dot-part check: both operands are abspath-normalized, so a
        # successful relative_to() can never yield '.'/'..'/'' parts (#1724 C082).
        resolved = os.path.realpath(source_abs)
        if not is_path_inside(resolved, os.path.realpath(DATA_DIR)):
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.")
        try:
            group = capture_docx_group(source_abs, owning_root=DATA_DIR)
        except ValueError:
            raise HTTPException(status_code=409, detail=(
                "Active source could not be verified; inspect it in Script instead."))
        except OSError:
            # A member deleted/made unreadable mid-capture is a clear refusal,
            # never an unhandled 500 (#1724 C028).
            raise HTTPException(status_code=409, detail=(
                "Active source could not be verified; inspect it in Script instead."))
        imported_source_name = None
        if group is not None:
            raw = group["text_bytes"]
            if not isinstance(raw, bytes):
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead."))
            # Reuse the capture proof digest instead of re-hashing (#1724 C065).
            source_sha256 = group["proofs"]["text"]["sha256"]
            # Verified imported identity from the DOCX receipt (DS3007):
            # the selected/imported document is distinct from the
            # retained extracted-text file the excerpt actually shows.
            imported_source_name = group.get("uploaded_filename")
        else:
            extension = os.path.splitext(str(source_abs))[1].lower()
            if extension in (".docx", ".epub"):
                # Raw zip bytes are never source text: only the retained
                # DOCX group's text or an EPUB-derived extracted file previews.
                raise HTTPException(status_code=409, detail=(
                    "Source preview is unavailable for this file format; inspect the "
                    "extracted text in Script instead."))
            # JSON is a retained annotated script, not original source
            # prose: refuse honestly with saved-script guidance instead of
            # relabelling JSON as the extracted source.
            if extension == ".json":
                # Saved-library books stay honestly unavailable: no
                # verified prose link survives as readable original text,
                # and the annotated JSON is not original prose. No
                # provenance read is attempted here (DS3077).
                with mark_expected_probe_response(expected=probe):
                    raise HTTPException(status_code=409, detail=(
                        "Source preview is unavailable for this saved book: no retained "
                        "original prose is linked to its saved script, and the annotated "
                        "JSON is not original prose. Inspect the saved script in Script "
                        "instead."))
            if extension not in SELECTABLE_SOURCE_EXTENSIONS:
                raise HTTPException(status_code=409, detail=(
                    "Source preview is unavailable for this file format; inspect the "
                    "extracted text in Script instead."))
            try:
                proof, raw = capture_scope_file(DATA_DIR, relative.as_posix(),
                    limit=MAX_SCRIPT_UPLOAD_BYTES + 1, include_bytes=True)
            except ValueError:
                # The shared capture helper conflates size/hardlink/type in
                # untyped messages: use a conservative integrity refusal
                # instead of fragile English-substring classification.
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead."))
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="Active source file not found.")
            except OSError:
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead."))
            if not proof.get('exists'):
                raise HTTPException(status_code=404, detail="Active source file not found.")
            if not isinstance(raw, bytes):
                raise HTTPException(status_code=404, detail="Active source file not found.")
            source_sha256 = proof["sha256"]
        # One size/empty/source_name policy for both branches (#1724 C062).
        if len(raw) > MAX_SCRIPT_UPLOAD_BYTES:
            raise AppError(400, 'Source exceeds the upload storage limit.', key='error.upload.source_too_large')
        if not raw:
            raise AppError(400, 'Active source is empty; import a non-empty book first.', key='error.upload.source_empty')
        source_name = Path(source_abs).name
        # Reuse the shared decoder policy; programmer errors (e.g. a
        # non-bytes raw from an internal defect) propagate instead of being
        # swallowed as a 409. Only UTF-16/32 BOM and NUL refuse; a UTF-8
        # BOM that the canonical decoder represents is ordinary text.
        if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
            raise HTTPException(status_code=409, detail=(
                "Active source text could not be decoded; inspect it in Script instead."))
        text, encoding = get_decoded_source_text(raw)
        if encoding == "utf-8/replace":
            # The decoder's last-resort replacement would show garbled text as
            # a confirmable excerpt; fail loud instead (#1724 C034).
            raise HTTPException(status_code=409, detail=(
                "Active source text could not be decoded; inspect it in Script instead."))
        if '\x00' in text:
            raise HTTPException(status_code=409, detail=(
                "Active source text could not be decoded; inspect it in Script instead."))
        # Zero-length check only (CR2068): do not strip-scan the whole
        # book. The bounded excerpt check below refuses empty, whitespace-
        # leading and whitespace-only previews honestly without certifying
        # whole-book emptiness; decoder/BOM/NUL/counts above are unchanged.
        if not text:
            raise AppError(400, 'Active source is empty; import a non-empty book first.', key='error.upload.source_empty')
        _excerpt = text[:SINGLE_NARRATOR_PREVIEW_CHARS]
        if not _excerpt.strip():
            raise HTTPException(status_code=400, detail=(
                "Source excerpt is empty or blank in the displayed excerpt; import a book whose beginning is readable before confirming."))
        # Zero-width/format-only excerpts (U+200B/U+2060/BOM-only) render
        # as nothing: refuse when the bounded excerpt has no readable,
        # non-format content. BOM followed by text stays valid; this
        # scans only the bounded excerpt, never the whole source.
        if not ''.join(char for char in _excerpt
                       if not char.isspace()
                       and unicodedata.category(char) not in ('Cf', 'Cc')):
            raise HTTPException(status_code=400, detail=(
                "Source excerpt is empty or blank in the displayed excerpt; import a book whose beginning is readable before confirming."))
        # Derive the operation token from the already-loaded state instead
        # of re-reading state.json for every token use. Token derivation
        # can raise ValueError (filesystem admission/alias race): map it
        # to an honest 409, never an unhandled 500. Narrow try only.
        try:
            book_token = get_book_operation_token(DATA_DIR, state=state)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading the preview.")) from exc
        # Re-read state identity after the read so a concurrent selection cannot
        # bind this excerpt to a different book than the one returned.
        state_after = load_book_state()
        if state_after.get("input_file_path") != source_path:
            raise AppError(409, 'Active book changed while reading the preview.', key='safety.book.changed_while_preview')
        try:
            token_after = get_book_operation_token(DATA_DIR, state=state_after)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading the preview.")) from exc
        if token_after != book_token:
            raise AppError(409, 'Active book changed while reading the preview.', key='safety.book.changed_while_preview')
        result = {"book_token": book_token, "source_name": source_name,
                "imported_source_name": imported_source_name,
                "source_sha256": source_sha256, "encoding": encoding,
                "total_chars": len(text), "truncated": len(text) > SINGLE_NARRATOR_PREVIEW_CHARS,
                "text_start": text[:SINGLE_NARRATOR_PREVIEW_CHARS]}
        if include_metrics:
            from project import get_chapter_heading_offsets
            words = sum(1 for _ in re.finditer(r'\S+', text))
            result.update(word_count=words, chapter_count=len(get_chapter_heading_offsets(text)),
                          estimated_minutes=round(words / 150, 1))
            result['selection_pending'] = is_script_selection_pending(state)
        return result


def _get_script_ingest_status(expected_book_token=None):
    """Saved facts only, bounded by the existing descriptor-confined source read.

    No completed stage is inferred from a filename. A matching script is a
    source comparison, not proof that any particular model task ran.
    """
    from three_pass_generate import get_cast_from_data
    source = _get_single_narrator_source_preview(include_metrics=True, probe=True)
    if expected_book_token is not None and source['book_token'] != expected_book_token:
        raise HTTPException(409, 'Selected book changed; refresh ingest status.')
    cast = {'status': 'not_built', 'count': 0}
    relative = f'cast_lists/{source["source_sha256"]}.json'
    try:
        proof, raw = capture_scope_file(DATA_DIR, relative, limit=4 * 1024 * 1024, include_bytes=True)
        if proof.get('exists'):
            document = loads_bounded(raw, max_depth=SCRIPT_MAX_JSON_DEPTH)
            get_cast_from_data(document['cast'])
            cast = {'status': 'available', 'count': len(document['cast'])}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError):
        cast = {'status': 'unavailable', 'count': 0}
    # Accepted source is usable for discovery before script publication. Never
    # inspect the previous book's saved script while this selection is pending.
    diff = {'status': 'not_built'} if source['selection_pending'] else _read_annotated_script_comparison(
        expected_source_sha256=source['source_sha256'])
    script = {'status': diff['status']}
    if diff.get('reason'):
        script['reason'] = diff['reason']
    # Include the source hash as well as selection identity: editing bytes
    # in place need not change the book operation token.
    after = _get_single_narrator_source_preview()
    if any(source[key] != after[key] for key in ('book_token', 'source_sha256')):
        raise HTTPException(409, 'Source changed while reading ingest facts; refresh.')
    return {'book_token': source['book_token'],
            'source': {key: value for key, value in source.items() if key not in {'text_start', 'selection_pending'}},
            'cast': cast, 'script': script}


@router.get('/api/script/ingest-status')
async def get_script_ingest_status(expected_book_token: Optional[str] = None):
    try:
        return await asyncio.to_thread(_get_script_ingest_status, expected_book_token)
    except TimeoutError:
        raise HTTPException(503, 'Book state is busy; retry ingest status.') from None
    except (ValueError, OSError) as error:
        raise HTTPException(409, 'Saved ingest facts could not be verified; refresh.') from error


@router.get("/api/single-narrator/source-preview")
async def get_single_narrator_source_preview():
    try:
        return await asyncio.to_thread(_get_single_narrator_source_preview)
    except TimeoutError:
        raise AppError(503, 'Book state is busy; retry the preview shortly.', key='error.book.busy_preview') from None
    except (ValueError, OSError) as exc:
        # Admission/recovery failures (root swap, invalid/legacy journal,
        # lock-file OSError) from ensure_book_state and token derivation
        # are honest 409 refusals, never unhandled 500. HTTPException is
        # not a ValueError/OSError, so inner 400/403/404 refusals pass through.
        raise HTTPException(status_code=409, detail=(
            "Active book could not be verified while reading the preview.")) from exc










def get_upload_storage_bytes():
    """Count named files and request-owned anonymous extents under the lease."""
    active_names, active_bytes = get_upload_stage_accounting(UPLOADS_DIR)
    named = 0
    with os.scandir(UPLOADS_DIR) as entries:
        for entry in entries:
            if entry.name in active_names:
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                named += entry.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                # Skip only a single vanished entry.  A missing,
                # inaccessible, or non-directory root after a successful
                # scandir open is a root failure, not free capacity:
                # re-open the root (O(1), failure-only) and let any
                # error propagate; success proves the root is present.
                with os.scandir(UPLOADS_DIR):
                    pass
                continue
    return named + active_bytes


from upload_operation import await_upload_operation

@router.get("/api/uploads/docx-retained")
def get_docx_retained_uploads():
    from docx_retention import get_retained_docx_inventory
    return get_retained_docx_inventory(UPLOADS_DIR, MAX_UPLOAD_STORAGE_BYTES)

@router.get("/api/uploads/epub-retained")
def get_epub_retained_uploads():
    from source_upload_publication import get_retained_epub_inventory
    return get_retained_epub_inventory(UPLOADS_DIR, MAX_UPLOAD_STORAGE_BYTES)

@router.post("/api/upload")
async def upload_file(file: UploadFile = File(...), select_active: bool = True, include_extraction_report: bool = False,
                      docx_preview: bool = False, docx_confirmed: bool = False,
                      docx_preview_digest: Optional[str] = None):
    safe_name = _require_safe_filename(file.filename or "", "Invalid or empty filename")
    is_docx = safe_name.lower().endswith('.docx')
    if os.path.splitext(safe_name)[1].lower() not in BATCH_SOURCE_EXTENSIONS | {'.docx'}:
        raise AppError(400, 'Supported source formats are TXT, Markdown, EPUB and confirmed single-book DOCX.', key='error.upload.unsupported_format')
    if is_docx:
        if select_active or (not docx_preview and (not docx_confirmed
                or not re.fullmatch('[0-9a-f]{64}', docx_preview_digest or ''))):
            raise HTTPException(status_code=400, detail='DOCX requires preview, explicit confirmation and select_active=false before separate selection.')
        if docx_preview and (docx_confirmed or docx_preview_digest is not None):
            raise HTTPException(status_code=400, detail='DOCX preview cannot also confirm an upload.')
    elif docx_preview or docx_confirmed or docx_preview_digest is not None:
        raise HTTPException(status_code=400, detail='DOCX confirmation options require a DOCX file.')
    if select_active:
        await asyncio.to_thread(ensure_active_book_usable)  # Before the file is stored, not after.
    await asyncio.to_thread(os.makedirs, UPLOADS_DIR, exist_ok=True)
    # The lease is outside uploads so it is neither listed nor quota-counted.
    # Acquire in a worker; waiting for another upload must not block the loop.
    storage_lock = file_lock(UPLOADS_DIR + ".quota")
    try:
        _, cancelled = await await_upload_operation(asyncio.to_thread(storage_lock.__enter__))
    except TimeoutError as error:
        raise AppError(503, 'Upload storage is busy; retry shortly.', key='error.upload.storage_busy') from error
    if cancelled is not None:
        storage_lock.__exit__(None, None, None)
        raise cancelled
    owned_stages = []
    stage_cleanup = contextlib.ExitStack()
    selection = {'publication_started': False}
    def retain_selected_source(path=None):
        # Worker handoff: after publication starts its outcome may be unknown.
        # Preserve valid uploaded files/provenance even if cancellation or an I/O
        # error arrives after a book-state rename. They remain quota-accounted.
        selection['publication_started'] = True
    publication = publication_update = publication_bytes = None
    extraction_report = None
    epub_retained_bytes = None
    retained_stage = None
    retained_epub_path = None
    retained_unknown_error = None
    pending_retained_attach = False
    request_error = None
    try:
        available = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
        if available <= 0:
            raise AppError(413, 'Source upload storage limit reached.', key='error.upload.storage_limit')
        capture_limit = min(MAX_SCRIPT_UPLOAD_BYTES, available, MAX_DOCX_ARCHIVE if is_docx else MAX_SCRIPT_UPLOAD_BYTES)
        file_path, cancelled = await await_upload_operation(
            asyncio.to_thread(create_source_upload_stage, UPLOADS_DIR,
                              limit=capture_limit))
        owned_stages.append(file_path)
        stage_cleanup.callback(file_path.close)
        if cancelled is not None:
            raise cancelled
        _, cancelled = await await_upload_operation(
            _save_upload_limited(file, file_path, capture_limit))
        if cancelled is not None:
            raise cancelled
        if is_docx:
            try:
                raw, cancelled = await await_upload_operation(asyncio.to_thread(file_path.read_bytes))
                if cancelled is not None:
                    raise cancelled
                preview, cancelled = await await_upload_operation(asyncio.to_thread(extract_docx_preview, raw))
                if cancelled is not None:
                    raise cancelled
            except ValueError as error:
                raise HTTPException(status_code=400, detail=redact_text(str(error))) from error
            except (OSError, MemoryError) as error:
                raise HTTPException(status_code=503, detail='DOCX processing is temporarily unavailable.') from error
            if len(preview['text'].encode('utf-8')) > MAX_SCRIPT_UPLOAD_BYTES:
                raise AppError(413, 'Extracted DOCX text exceeds source upload limits.', key='error.upload.docx_text_too_large')
            if docx_preview:
                return {'status': 'preview', **preview}
            if preview['preview_digest'] != docx_preview_digest:
                raise AppError(409, 'DOCX preview changed; preview and accept this exact file again.', key='safety.upload.docx_preview_changed')
            remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            try:
                result, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_docx_upload, file_path, preview, safe_name, remaining=remaining))
            except DocxStorageLimit as error:
                raise HTTPException(status_code=413, detail=str(error)) from error
            except UploadPublicationHeldError as error:
                raise HTTPException(status_code=503, detail=(
                    'DOCX upload could not be completed because the file appears '
                    'to be held by another program; the file may be held by '
                    'antivirus scanning or a sync tool. Try again shortly; any '
                    'already published recovery material remains retained. Check '
                    'existing uploads before retrying.')) from error
            except ValueError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            except (OSError, MemoryError) as error:
                raise HTTPException(status_code=503, detail='DOCX publication was not confirmed; any already published recovery material remains retained. Check existing uploads before retrying.') from error
            if cancelled is not None:
                raise cancelled
            path, names = result
            return {'filename': file.filename, 'stored_filename': os.path.basename(path),
                    'path': path, 'reused': False, 'book_identity_token': None,
                    'docx_source': names, 'preview_digest': preview['preview_digest']}
        if safe_name.lower().endswith('.epub'):
            try:
                archive_bytes, cancelled = await await_upload_operation(
                    asyncio.to_thread(file_path.read_bytes))
                if cancelled is not None:
                    raise cancelled
                extracted, cancelled = await await_upload_operation(asyncio.to_thread(
                    extract_epub_text, safe_name, archive_bytes=archive_bytes,
                    include_navigation_only=True, include_report=include_extraction_report))
                if cancelled is not None:
                    raise cancelled
                # The extractor's own spine classification: no second pass over
                # the same bytes on the refusal path.
                text, extraction_report, navigation_only = extracted
            except (*EPUB_CORRUPT_ARCHIVE_ERRORS, ET.ParseError) as error:
                raise AppError(400, 'Failed to process EPUB: the archive is corrupt.',
                               key='error.upload.epub_corrupt') from error
            except FileNotFoundError as error:
                # Captured archive bytes are the parser's only input. A
                # missing-path error here describes a malformed internal EPUB
                # reference, not unavailable server storage.
                raise HTTPException(status_code=400, detail=(
                    'Failed to process EPUB: ' + redact_text(str(error)))) from error
            except (MemoryError, OSError) as error:
                raise HTTPException(status_code=503, detail=(
                    'EPUB processing is temporarily unavailable: ' +
                    redact_text(str(error)))) from error
            except Exception as error:
                raise HTTPException(status_code=400, detail=f"Failed to process EPUB: {redact_text(str(error))}") from error
            try:
                text_bytes, cancelled = await await_upload_operation(
                    asyncio.to_thread(_encode_epub_text, text))
            except (MemoryError, OSError) as error:
                raise HTTPException(status_code=503, detail=(
                    'EPUB processing is temporarily unavailable: ' +
                    redact_text(str(error)))) from error
            if cancelled is not None:
                raise cancelled
            if text_bytes is None:
                if navigation_only:
                    raise AppError(400, 'The only text document in this EPUB is the navigation document (contents page), which was skipped because a table of contents is not story text.', key='error.upload.epub_navigation_only')
                raise AppError(400, 'No readable text content found in EPUB.', key='error.upload.epub_empty')
            # Archive bytes are retained for read-aloud (#1779). Windows admits
            # one rename guard per directory, so the capture stage is closed
            # here and a fresh retained stage is published later from memory
            # (already bounded by the capture limit) once the TXT is new.
            epub_retained_bytes = archive_bytes
            _, cancelled = await await_upload_operation(asyncio.to_thread(file_path.close))
            if cancelled is not None:
                raise cancelled
            file_path = None
            available = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            if len(text_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, available):
                raise AppError(413, 'Extracted EPUB text exceeds source upload storage limits.', key='error.upload.epub_text_too_large')
            def capture_publication():
                options = dict(filename=file.filename or safe_name,
                               text_sha256=hashlib.sha256(text_bytes).hexdigest())
                try:
                    return get_epub_publication_candidate(archive_bytes, **options)
                except (ValueError, KeyError, ET.ParseError, zipfile.BadZipFile, RuntimeError, ImportError) as error:
                    result = get_epub_publication_origin(archive_bytes, **options)
                    result['warnings'] = [
                        'Publication suggestions unavailable: ' + redact_text(str(error))[:2000]]
                    return result
            try:
                publication, cancelled = await await_upload_operation(
                    asyncio.to_thread(capture_publication))
            except ValueError as error:
                raise HTTPException(status_code=400, detail=(
                    'Invalid EPUB publication metadata: ' + redact_text(str(error)))) from error
            if cancelled is not None:
                raise cancelled
            safe_name = os.path.splitext(safe_name)[0] + '.txt'
            text_sha256 = hashlib.sha256(text_bytes).hexdigest()
            def find_duplicate_text():
                with _upload_dedupe_lock:
                    for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name):
                        try:
                            facts = os.lstat(entry.path)
                            if (not entry.is_file(follow_symlinks=False)
                                    or facts.st_nlink != 1
                                    or os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS
                                    or facts.st_size != len(text_bytes)):
                                continue
                            # Advisory cache pre-filter only: the retained
                            # EPUB fence checks original bytes, not this
                            # canonical TXT, so confirm its current bytes
                            # before selecting it.
                            if _is_candidate_upload_hash_match(entry.path, text_sha256):
                                return entry.path
                        except FileNotFoundError:
                            continue
                    return None
            canonical, cancelled = await await_upload_operation(asyncio.to_thread(find_duplicate_text))
            if cancelled is not None:
                raise cancelled
            if canonical is not None:
                file_path = canonical
                # Original-bytes authority (R5): a canonical TXT may only be
                # reused when an existing retained EPUB holds the identical
                # original bytes. A present retained file that differs
                # (different edition or tampered bytes) refuses before any
                # companion update; an untrusted/symlink/hardlink collision
                # also refuses without overwriting. A genuinely missing
                # retained file is attached below after quota reservation.
                from source_upload_publication import get_retained_epub_path
                canonical_retained = get_retained_epub_path(canonical)
                try:
                    retained_facts = os.lstat(canonical_retained)
                except FileNotFoundError:
                    pending_retained_attach = True
                except OSError as error:
                    raise HTTPException(status_code=409, detail=(
                        'Retained EPUB is unavailable; refusing to reuse the '
                        'canonical source. Inspect uploads via '
                        'GET /api/uploads/epub-retained before retrying.')) from error
                else:
                    if not stat.S_ISREG(retained_facts.st_mode) or retained_facts.st_nlink != 1:
                        raise HTTPException(status_code=409, detail=(
                            f"Retained EPUB '{os.path.basename(canonical_retained)}' "
                            'is not a regular single-link file; refusing to reuse foreign '
                            'or linked bytes. Remove the conflicting file manually via '
                            'GET /api/uploads/epub-retained before re-uploading.'))
                    if retained_facts.st_size > MAX_SCRIPT_UPLOAD_BYTES:
                        raise HTTPException(status_code=409, detail=(
                            f"Retained EPUB '{os.path.basename(canonical_retained)}' "
                            'exceeds the retained EPUB limit; refusing to reuse it. '
                            'Inspect uploads via GET /api/uploads/epub-retained.'))
                    try:
                        # Original-byte authority requires a fresh descriptor
                        # read with before/after identity checks. The dedupe
                        # cache's size/mtime key cannot prove retained bytes
                        # after a timestamp-preserving restore.
                        captured_retained, hash_cancelled = await await_upload_operation(
                            asyncio.to_thread(capture_scope_file, UPLOADS_DIR,
                                              os.path.basename(canonical_retained),
                                              limit=MAX_SCRIPT_UPLOAD_BYTES))
                        retained_identity, _raw = captured_retained
                        if not retained_identity['exists']:
                            raise ValueError('Retained EPUB disappeared during verification')
                        retained_sha = retained_identity['sha256']
                    except OSError as error:
                        raise HTTPException(status_code=409, detail=(
                            'Retained EPUB could not be verified; refusing to reuse '
                            'the canonical source.')) from error
                    except ValueError as error:
                        raise HTTPException(status_code=409, detail=(
                            'Retained EPUB identity changed during verification; '
                            'refusing to reuse the canonical source.')) from error
                    if hash_cancelled is not None:
                        raise hash_cancelled
                    new_sha = hashlib.sha256(epub_retained_bytes).hexdigest()
                    if retained_sha != new_sha:
                        raise HTTPException(status_code=409, detail=(
                            'Uploaded EPUB original differs from the retained EPUB '
                            'for this text; refusing to reuse the canonical source '
                            'or overwrite its provenance. Re-upload the exact '
                            'retained bytes, or remove the existing TXT / retained / '
                            'companion group via GET /api/uploads/epub-retained and '
                            'import this edition as a new book.'))
                    retained_epub_path = canonical_retained
            else:
                # One Windows guard at a time: publish retention first, then TXT.
                # Jointly select one stem for TXT + companion + retained so
                # collision numbering can never split the group (for example
                # retained book_2.source.epub alongside TXT book.txt).
                base, ext = os.path.splitext(safe_name)
                chosen_txt = chosen_retained = None
                for number in range(1, 1002):
                    candidate_txt = safe_name if number == 1 else f"{base}_{number}{ext}"
                    candidate_retained = get_retained_epub_name(candidate_txt)
                    if (os.path.lexists(os.path.join(UPLOADS_DIR, candidate_txt))
                            or os.path.lexists(os.path.join(UPLOADS_DIR, candidate_txt + '.publication.json'))
                            or os.path.lexists(os.path.join(UPLOADS_DIR, candidate_retained))):
                        continue
                    chosen_txt, chosen_retained = candidate_txt, candidate_retained
                    break
                if chosen_txt is None:
                    raise HTTPException(status_code=409, detail="Too many source upload filename collisions")
                safe_name, retained_name = chosen_txt, chosen_retained
                remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining):
                    raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
                # Reserve retained + TXT + companion together before any
                # publish so a companion-quota 413 leaves no orphan retained.
                companion_room = remaining - len(epub_retained_bytes) - len(text_bytes)
                if companion_room < 0:
                    raise HTTPException(status_code=413, detail="Retained EPUB and extracted text exceed source upload storage limits.")
                try:
                    _early_companion, early_cancelled = await await_upload_operation(asyncio.to_thread(
                        get_new_upload_publication_bytes, text_sha256, publication, companion_room))
                except PublicationSourceLimit as error:
                    raise HTTPException(status_code=413, detail=str(error)) from error
                except ValueError as error:
                    raise HTTPException(status_code=409, detail=str(error)) from error
                if early_cancelled is not None:
                    raise early_cancelled
                try:
                    retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                        create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                    if cancelled is not None:
                        raise cancelled
                    owned_stages.append(retained_stage)
                    stage_cleanup.callback(retained_stage.close)
                    _, cancelled = await await_upload_operation(asyncio.to_thread(
                        retained_stage.write, epub_retained_bytes))
                    if cancelled is not None:
                        raise cancelled
                    retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                        publish_retained_epub_upload, retained_stage, retained_name,
                        limit=MAX_SCRIPT_UPLOAD_BYTES,
                        on_visible=retain_selected_source, exact=True))
                except UploadPublicationHeldError as error:
                    raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
                except ValueError as error:
                    raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
                except OSError as error:
                    # Unknown commit outcome (writer-close / rename alias
                    # check): the retained file is already visible. Do not
                    # discard it or abort before the TXT publish so the
                    # source+provenance the caller must review still exists;
                    # the stored error is re-raised after the TXT publish.
                    stage = retained_stage
                    published = getattr(stage, 'published_path', None) if stage is not None else None
                    if stage is not None and getattr(stage, 'publication_started', False) and published is not None:
                        retained_unknown_error = error
                        retained_epub_path = published
                        # Release the Windows rename guard so the TXT stage
                        # can be created; the file stays published.
                        try:
                            stage.close()
                        except BaseException:
                            pass
                    else:
                        raise
                if cancelled is not None:
                    raise cancelled
                txt_path, cancelled = await await_upload_operation(
                    asyncio.to_thread(create_source_upload_stage, UPLOADS_DIR, limit=len(text_bytes)))
                owned_stages.append(txt_path)
                stage_cleanup.callback(txt_path.close)
                if cancelled is not None:
                    raise cancelled
                _, cancelled = await await_upload_operation(asyncio.to_thread(txt_path.write, text_bytes))
                if cancelled is not None:
                    raise cancelled
                file_path = txt_path
        if epub_retained_bytes is not None:
            # EPUB dedupe already decided above; skip the generic scan.
            reused = isinstance(file_path, str) and not hasattr(file_path, 'size')
        else:
            try:
                result, cancelled = await await_upload_operation(
                    asyncio.to_thread(_reuse_duplicate_upload, file_path))
            except ValueError as error:
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            file_path, reused = result
            if cancelled is not None:
                raise cancelled
        if publication is not None:
            try:
                remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                if reused:
                    # Reserve quota for the deferred retained attach so a
                    # companion+archive 413 leaves no new retained file.
                    _reserve = len(epub_retained_bytes) if pending_retained_attach else 0
                    publication_update, cancelled = await await_upload_operation(asyncio.to_thread(
                        get_upload_publication_update, file_path, publication,
                        remaining - _reserve, source_limit=MAX_SCRIPT_UPLOAD_BYTES))
                    if cancelled is not None:
                        raise cancelled
                    if pending_retained_attach:
                        # A missing retained file may only be attached for an
                        # edition already present in provenance (or when no
                        # provenance exists yet). Attaching a different
                        # edition while old origins have no retained bytes
                        # would leave partial provenance, so refuse before any
                        # retained publish.
                        if publication_update['old_bytes'] is not None:
                            from publication_source import get_publication_source_document
                            try:
                                old_doc = get_publication_source_document(publication_update['old_bytes'])
                            except ValueError as error:
                                raise HTTPException(status_code=409, detail=str(error)) from error
                            old_ids = {row['id'] for row in old_doc.get('candidates', [])}
                            if old_ids and publication['id'] not in old_ids:
                                raise HTTPException(status_code=409, detail=(
                                    'Retained EPUB is missing and this upload is a '
                                    'different edition than the stored provenance; '
                                    'refusing to attach it. Re-upload the exact '
                                    'retained edition, or remove the existing group via '
                                    'GET /api/uploads/epub-retained and import this edition '
                                    'as a new book.'))
                        # Exact retained name: a collision steps would split the
                        # TXT/retained group, so a foreign file here refuses
                        # instead of stepping to a numbered name.
                        from source_upload_publication import get_retained_epub_path
                        _att_name = os.path.basename(get_retained_epub_path(file_path))
                        remaining2 = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                        if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining2):
                            raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
                        try:
                            retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                                create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                            if cancelled is not None:
                                raise cancelled
                            owned_stages.append(retained_stage)
                            stage_cleanup.callback(retained_stage.close)
                            _, cancelled = await await_upload_operation(asyncio.to_thread(
                                retained_stage.write, epub_retained_bytes))
                            if cancelled is not None:
                                raise cancelled
                            retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                                publish_retained_epub_upload, retained_stage, _att_name,
                                limit=MAX_SCRIPT_UPLOAD_BYTES,
                                on_visible=retain_selected_source, exact=True))
                        except UploadPublicationHeldError as error:
                            raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
                        except ValueError as error:
                            raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
                        if cancelled is not None:
                            raise cancelled
                        pending_retained_attach = False
                    # This source is already library-owned. A reader may observe
                    # the atomic provenance update before this request returns.
                    retain_selected_source()
                    _, cancelled = await await_upload_operation(asyncio.to_thread(
                        apply_publication_source_update, publication_update))
                    if cancelled is not None:
                        raise cancelled
                else:
                    text_digest, cancelled = await await_upload_operation(asyncio.to_thread(file_path.sha256))
                    if cancelled is not None:
                        raise cancelled
                    publication_bytes, cancelled = await await_upload_operation(asyncio.to_thread(
                        get_new_upload_publication_bytes, text_digest, publication, remaining))
                    if cancelled is not None:
                        raise cancelled
            except PublicationSourceLimit as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=413, detail=(
                        f"{error}; retained EPUB '{os.path.basename(retained_epub_path)}' "
                        'remains as recovery material via GET /api/uploads/epub-retained.')) from error
                raise HTTPException(status_code=413, detail=str(error)) from error
            except ValueError as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=409, detail=(
                        f"{error}; retained EPUB '{os.path.basename(retained_epub_path)}' "
                        'remains as recovery material via GET /api/uploads/epub-retained.')) from error
                raise HTTPException(status_code=409, detail=str(error)) from error
            except OSError as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=500, detail=(
                        f"EPUB publication is temporarily unavailable; retained EPUB "
                        f"'{os.path.basename(retained_epub_path)}' remains as recovery material.")) from error
                raise
        if pending_retained_attach:
            # No companion to reserve (unreachable for EPUB uploads with
            # publication); publish the deferred attach now.
            from source_upload_publication import get_retained_epub_path
            _att_name = os.path.basename(get_retained_epub_path(file_path))
            remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining):
                raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
            try:
                retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                    create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                if cancelled is not None:
                    raise cancelled
                owned_stages.append(retained_stage)
                stage_cleanup.callback(retained_stage.close)
                _, cancelled = await await_upload_operation(asyncio.to_thread(
                    retained_stage.write, epub_retained_bytes))
                if cancelled is not None:
                    raise cancelled
                retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_retained_epub_upload, retained_stage, _att_name,
                    limit=MAX_SCRIPT_UPLOAD_BYTES,
                    on_visible=retain_selected_source, exact=True))
            except UploadPublicationHeldError as error:
                raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
            except ValueError as error:
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            if cancelled is not None:
                raise cancelled
            pending_retained_attach = False
        if not reused:
            try:
                file_path, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_completed_upload, file_path, safe_name, retain_selected_source,
                    limit=MAX_SCRIPT_UPLOAD_BYTES,
                    companion_bytes=publication_bytes))
            except UploadPublicationHeldError as error:
                # Known non-commit: the native rename exhausted its bounded
                # sharing-violation retry and did not publish. Files already
                # published (e.g. a retained EPUB) stay as recovery material
                # and are named in the message; nothing else was published.
                if retained_epub_path is not None:
                    name = os.path.basename(retained_epub_path)
                    raise HTTPException(status_code=503, detail=(
                        'The upload could not be completed because the file '
                        'appears to be held by another program; retained EPUB '
                        f"'{name}' remains as recovery material and counts "
                        'toward quota. Inspect it with '
                        'GET /api/uploads/epub-retained, then remove it '
                        'manually before retrying; no existing group was '
                        'overwritten. The file may be held by antivirus '
                        'scanning or a sync tool.')) from error
                raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
            except ValueError as error:
                # A confirmed retained EPUB is never unlinked after it became
                # visible (``on_visible`` fired). ``publication_started`` is
                # intentionally unknown-protecting: a failed TXT publish
                # cannot prove the retained file unobserved, so it stays as
                # quota-accounted recovery, visible via the inventory.
                if retained_epub_path is not None:
                    name = os.path.basename(retained_epub_path)
                    raise HTTPException(status_code=409, detail=(
                        f"TXT publication failed ({redact_text(str(error))}); "
                        f"retained EPUB '{name}' remains as recovery material "
                        'and counts toward quota. Remove it manually via '
                        'GET /api/uploads/epub-retained inventory before retrying; '
                        'no existing group was overwritten.')) from error
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            except OSError:
                # Preserve the unknown-commit type: plain-TXT and EPUB
                # writer-close failures must stay OSError for direct callers
                # (frozen visibility contract). Files already published stay
                # retained and quota-accounted; the HTTP 500 is the failure
                # signal and the inventory shows the recovery group.
                raise
            if cancelled is not None:
                raise cancelled
            if retained_unknown_error is not None:
                raise retained_unknown_error
        # Identical-bytes duplicate: the canonical retained EPUB already holds
        # these exact original bytes (verified above); no second file is
        # created and no duplicate quota is charged.
        selection_token = None
        if select_active:
            selection_token, cancelled = await await_upload_operation(asyncio.to_thread(
                _apply_upload_selection, file_path, retain_selected_source))
            if cancelled is not None:
                raise cancelled
        return {"filename": file.filename, "stored_filename": os.path.basename(file_path),
                "path": file_path, "reused": reused,
                "retained_epub": (os.path.basename(retained_epub_path)
                                 if retained_epub_path is not None else None),
                "book_identity_token": selection_token,
                "publication_status": publication['metadata_status'] if publication is not None else 'not_captured',
                "publication_warnings": publication['warnings'] if publication is not None else [],
                **{key: extraction_report[key] for key in (
                    'readaloud_warning', 'readaloud_warning_key', 'readaloud_warning_values',
                    'ambiguous_navigation_encoding', 'html_reader_warning')
                    if extraction_report and key in extraction_report},
                **({'extraction_report': extraction_report} if include_extraction_report else {})}
    except BaseException as error:
        request_error = error
        if any(stage.publication_started for stage in owned_stages):
            retain_selected_source()
        if publication_update is not None and not selection['publication_started']:
            try:
                await await_upload_operation(asyncio.to_thread(
                    restore_publication_source_update, publication_update))
            except BaseException as rollback_error:
                logger.warning('Publication rollback also failed: %s',
                               type(rollback_error).__name__)
        raise
    finally:
        try:
            try:
                _, cleanup_cancelled = await await_upload_operation(asyncio.to_thread(stage_cleanup.close))
            except Exception as error:
                if request_error is None:
                    raise
                logger.warning('Upload stage cleanup also failed: %s', type(error).__name__)
                cleanup_cancelled = None
            if cleanup_cancelled is not None and request_error is None:
                raise cleanup_cancelled
        finally:
            storage_lock.__exit__(None, None, None)

# --- Calibre OPDS import (thin wrapper; service lazy-singleton keyed by DATA_DIR,
# injectable in tests via ``_calibre_services``; no networking in construction) ---

from calibre_catalog import CatalogError as _CalibreCatalogError
from calibre_import import ImportRefused as _CalibreImportRefused
from fastapi import Query as _CalibreQuery

_calibre_services = {}
_calibre_services_lock = threading.Lock()


def _get_calibre_pair():
    with _calibre_services_lock:
        pair = _calibre_services.get(DATA_DIR)
        if pair is None:
            from calibre_catalog import CalibreCatalogService
            from calibre_import import CalibreImportService
            catalog = CalibreCatalogService(DATA_DIR)
            service = CalibreImportService(DATA_DIR, catalog=catalog,
                                           max_upload_bytes=MAX_SCRIPT_UPLOAD_BYTES)
            pair = (catalog, service)
            _calibre_services[DATA_DIR] = pair
        return pair


def _calibre_error(exc):
    raise HTTPException(status_code=exc.status, detail=str(exc)) from None


class CalibreConfigRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    root_url: Optional[str] = Field(default=None, max_length=2048)
    username: Optional[str] = Field(default=None, max_length=200)
    password: Optional[Any] = Field(default=None)


class CalibreTokenRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(pattern=r'^[0-9a-f]{32}$')


class CalibreImportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    confirmation_token: str = Field(pattern=r'^[0-9a-f]{32}$')
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


@router.get("/api/calibre/config")
async def get_calibre_config():
    catalog, _service = _get_calibre_pair()
    return await asyncio.to_thread(catalog.get_config)


@router.post("/api/calibre/config")
async def save_calibre_config(request: CalibreConfigRequest):
    catalog, service = _get_calibre_pair()
    if request.password is not None and not isinstance(request.password, str):
        raise HTTPException(status_code=400, detail='Password must be a string.')
    try:
        result = await asyncio.to_thread(
            catalog.save_config, request.root_url, request.username, request.password)
    except _CalibreCatalogError as exc:
        _calibre_error(exc)
    service.on_config_changed()
    return result


@router.post("/api/calibre/browse-root")
async def calibre_browse_root():
    catalog, _service = _get_calibre_pair()
    try:
        return await asyncio.to_thread(catalog.browse_root_page)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.post("/api/calibre/browse-next")
async def calibre_browse_next(request: CalibreTokenRequest):
    catalog, _service = _get_calibre_pair()
    try:
        return await asyncio.to_thread(catalog.browse_next_page, request.token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.get("/api/calibre/preview")
async def calibre_preview(preview_token: str = _CalibreQuery(pattern=r'^[0-9a-f]{32}$')):
    catalog, _service = _get_calibre_pair()
    try:
        # Pure server-held metadata only; explicit capture is the sole EPUB action.
        return await asyncio.to_thread(catalog.get_metadata_preview, preview_token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.post("/api/calibre/review/approve")
async def calibre_review_approve(request: CalibreTokenRequest):
    catalog, _service = _get_calibre_pair()
    try:
        return await asyncio.to_thread(catalog.approve_review, request.token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.post("/api/calibre/capture")
async def calibre_capture(request: CalibreTokenRequest):
    catalog, service = _get_calibre_pair()
    try:
        review = await asyncio.to_thread(catalog.request_capture_review, request.token)
        if review.get("review_required"):
            return review
        job_token = await asyncio.to_thread(service.start_capture, request.token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)
    return {"job_token": job_token, "status": "capturing"}


@router.get("/api/calibre/capture/status")
async def calibre_capture_status(job_token: str = _CalibreQuery(pattern=r'^[0-9a-f]{32}$')):
    _catalog, service = _get_calibre_pair()
    try:
        await asyncio.to_thread(service.purge_expired)
        return await asyncio.to_thread(service.get_capture_status, job_token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.post("/api/calibre/capture/cancel")
async def calibre_capture_cancel(request: CalibreTokenRequest):
    _catalog, service = _get_calibre_pair()
    try:
        return await asyncio.to_thread(service.cancel_capture, request.token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


@router.post("/api/calibre/capture/discard")
async def calibre_capture_discard(request: CalibreTokenRequest):
    _catalog, service = _get_calibre_pair()
    try:
        return await asyncio.to_thread(service.discard_capture, request.token)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


async def _calibre_upload_through_authority(raw_bytes, synthetic_name):
    """Handoff the verified immutable snapshot to the upload authority."""
    import io as _io
    handle = _io.BytesIO(raw_bytes)
    try:
        upload = UploadFile(file=handle, filename=synthetic_name)
        return await upload_file(file=upload, select_active=False,
                                 include_extraction_report=True,
                                 docx_preview=False, docx_confirmed=False,
                                 docx_preview_digest=None)
    finally:
        try:
            handle.close()
        except Exception:
            pass


@router.post("/api/calibre/import")
async def calibre_import(request: CalibreImportRequest):
    _catalog, service = _get_calibre_pair()
    def uploader(raw_bytes, synthetic_name):
        return asyncio.run(_calibre_upload_through_authority(raw_bytes, synthetic_name))
    try:
        return await asyncio.to_thread(service.import_confirmed, request.confirmation_token,
                                       request.sha256, uploader)
    except (_CalibreCatalogError, _CalibreImportRefused) as exc:
        _calibre_error(exc)


# A book's choice for whole-bracket paragraphs (#2808): one field per
# bracket_roles.BRACKET_SHAPES shape, each one of BRACKET_ROLES, so the model
# cannot drift from the module that applies it (Rule 15).
BracketRolesChoice = create_model(
    "BracketRolesChoice", __config__=ConfigDict(extra="forbid"),
    **{shape: (Literal[BRACKET_ROLES], "narration") for shape in BRACKET_SHAPES})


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

    The value travels with the book: Save As writes it to the saved book's
    .meta.json, loading a saved book restores it, and a new book starts at
    narration. All narration removes the key, so the default book state is
    the same as before the choice existed. A run already admitted keeps the
    value it started with, and so does its Retry.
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


class GenerateScriptRequest(BaseModel):
    strip_front_matter: bool = True
    literal_source_preserving: StrictBool = False
    first_person_narrator: Optional[str] = None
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
            state = process_state["script"]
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
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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



def get_active_reasoning_effort() -> Optional[str]:
    """The active LLM profile's reasoning_effort, or None."""
    return get_active_llm_config(load_app_config(CONFIG_PATH)).get("reasoning_effort") or None


# The cast list a single run started with, frozen so that editing the book's
# list after a failure cannot change the resume fingerprint (the cast hash is
# part of it) and silently send Retry back to chunk 1.
def get_run_cast_path() -> str:
    return os.path.join(DATA_DIR, "script_run_cast.json")


def get_file_sha256(path: str) -> Optional[str]:
    """sha256 of a file's bytes, or None when it does not exist."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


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
                                  model_system: bool = False) -> List[str]:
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


def get_script_recovery_manifest() -> Optional[dict]:
    """Return the active run's resumable manifest, if it is incomplete.

    A three-pass run checkpoints accepted work after each unit.  Restarting the
    same command resumes that checkpoint, but only a failed or diagnostic run
    is a recovery candidate.  A completed manifest must never surface a
    misleading Retry action.
    """
    return get_saved_script_recovery_manifest(DATA_DIR, three_pass_manifest_path(SCRIPT_PATH))


def get_recovery_admission():
    """The one book+checkpoint-locked admission decision for recovery readers.

    Use outside an existing critical section so every surface decides from the
    same snapshot, whether or not a manifest exists.
    """
    with ensure_book_state(DATA_DIR), file_lock(three_pass_checkpoint_path(SCRIPT_PATH)):
        fenced = get_fenced_recovery_status(DATA_DIR)
        return fenced, None if fenced is not None else _load_failed_checkpoint(locked=True)


def _refuse_cast_invalidated_recovery():
    """The one 409 for every admission point that refuses a fenced run."""
    raise AppError(
        409,
        'The approved cast changed since this run started, so it cannot resume; '
        'start a new run. The saved checkpoint was preserved.',
        key='script.recovery.cast-changed-detail',
    )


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


def get_current_generation_checkpoint(*, locked=False):
    """Read the committed checkpoint prefix, including durable indexed changes."""
    try:
        return load_generation_delta_checkpoint(three_pass_checkpoint_path(SCRIPT_PATH),
                                                locked=locked)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=409,
                            detail=f"Cannot read generation checkpoint: {redact_text(str(exc))}") from exc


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
    raise AppError(
        400,
        f'Saved {step} prompt preset "{preset}" has single curly braces ({{ and }}) '
        f"that are not a supported placeholder ({allowed}). Open Setup, double any JSON "
        f"example braces like {{{{ and }}}} (or switch back to Default), save Setup, and try again.",
        key="error.prompts.saved_unescaped_braces",
        values={"step": step, "preset": preset, "allowed": allowed},
    ) from cause


_PREFLIGHT_FORMAT_WIDTH_RE = re.compile(r"\d+")
_MAX_PREFLIGHT_FORMAT_WIDTH = 1000


class _ExcessiveFormatWidthError(ValueError):
    """Raised before str.format allocates memory on an excessive format width (#3957)."""


class _GuardedFormatTemplate(str):
    def format(self, *args, **kwargs):
        raise _ExcessiveFormatWidthError("Prompt template has an excessive format width")


def _has_excessive_format_width(text):
    from string import Formatter
    try:
        for _, name, spec, _ in Formatter().parse(text):
            if name is None:
                continue
            for match in _PREFLIGHT_FORMAT_WIDTH_RE.finditer(name):
                raw = match.group(0)
                digits = raw.lstrip("0")
                if len(raw) > 100 or len(digits) > 4 or (digits and int(digits) > _MAX_PREFLIGHT_FORMAT_WIDTH):
                    return True
            if not spec:
                continue
            if "{" in spec or "}" in spec:
                return True
            for match in _PREFLIGHT_FORMAT_WIDTH_RE.finditer(spec):
                raw = match.group(0)
                digits = raw.lstrip("0")
                if len(raw) > 100 or len(digits) > 4 or (digits and int(digits) > _MAX_PREFLIGHT_FORMAT_WIDTH):
                    return True
    except ValueError:
        return False
    return False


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
    """Rewrite a sizing str.format failure into the plain brace error, keeping other errors intact."""
    generation = config.get("generation") if isinstance(config, dict) else None
    mode = generation.get("three_pass_segmentation") if isinstance(generation, dict) else None
    if mode == "quotes":
        return
    if isinstance(exc, _ExcessiveFormatWidthError):
        _validate_saved_script_prompts(config, step1_uses_model=True)
        return
    from experimental_prompts import get_prompt_templates_to_check, is_active_step1_format_error
    step1_checks = [
        check for check in get_prompt_templates_to_check(config, mode="start", step1_uses_model=True)
        if check.step == "Step 1"
    ]
    if isinstance(exc, (KeyError, IndexError, AttributeError, TypeError)):
        for check in step1_checks:
            if _has_excessive_format_width(check.text):
                continue
            try:
                check.text.format(**{field: "SAMPLE" for field in check.allowed_fields})
            except (KeyError, IndexError, ValueError, AttributeError, TypeError) as probe_error:
                if type(probe_error) is type(exc) and probe_error.args == exc.args:
                    _validate_saved_script_prompts(config, step1_uses_model=True)
        return
    if any(_has_excessive_format_width(check.text) for check in step1_checks):
        return
    if is_active_step1_format_error(config, exc):
        _validate_saved_script_prompts(config, step1_uses_model=True)


def start_script_generation(background_tasks: BackgroundTasks, input_file: str,
                            request: Optional[GenerateScriptRequest],
                            require_recovery: bool = False, *, defer_start_over_cleanup=False):
    """Queue the one production generation command, optionally from a checkpoint."""
    require_whole_source_generation(safe_load_json(os.path.join(DATA_DIR, 'state.json'), {}))
    check_global_gpu_lock("script")
    try:
        options = {
            "strip_front_matter": request is None or request.strip_front_matter,
            "first_person_narrator": get_valid_narrator_name(
                request.first_person_narrator if request is not None else None),
        }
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
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if require_recovery and options["first_person_narrator"]:
        try:
            _read_and_validate_batch_script_source({
                "filename": os.path.basename(input_file), "input_path": input_file,
                "first_person_narrator": options["first_person_narrator"]})
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request is not None and getattr(request, "literal_source_preserving", False):
        options["literal_source_preserving"] = True
    if not require_recovery:
        quotes_only = settings["segmentation"] == "quotes"
        job = {"filename": os.path.basename(input_file), "input_path": input_file,
               "first_person_narrator": options["first_person_narrator"],
               **({MODEL_SYSTEM_KEY: True} if options.get(MODEL_SYSTEM_KEY) else {}),
               **({"bracket_roles": options["bracket_roles"]} if "bracket_roles" in options else {})}
        if quotes_only:
            job.update(options)

        def check_sizing(plan_settings):
            try:
                return three_pass_refusal([job], config=config, settings=plan_settings, admission=capacity)
            except (KeyError, IndexError) as exc:
                _validate_saved_script_prompts_for_format_error(config, exc)
                raise
            except OSError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except ValueError as exc:
                _validate_saved_script_prompts_for_format_error(config, exc)
                raise HTTPException(status_code=400, detail=str(exc)) from exc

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
                    **({"literal_source_preserving": True} if options.get("literal_source_preserving") else {}),
                    bracket_roles=options.get("bracket_roles"),
                    model_system=is_model_system_allowed(options),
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
            if not require_recovery:
                if resumes_checkpoint:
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
                        expected_source_sha256=(captured['source_sha256']
                                                if saved_receipt is not None else None))
                except (OSError, ValueError, UnicodeError):
                    raise AppError(409, 'The source could not be prepared for this run; saved progress was preserved.',
                                   key='safety.generation.recovery_source_preparation_failed')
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
                        except (OSError, ValueError, TypeError, KeyError):
                            raise AppError(409, 'Saved progress could not be verified against the source.',
                                           key='safety.generation.recovery_source_mismatch')
                    progress = (saved_manifest or {}).get('progress')
                    if (provenance != 'predecessor' and isinstance(progress, dict)
                            and isinstance(saved_segments, list)):
                        if progress.get('segmented_entries') != len(saved_segments):
                            raise AppError(409, 'Saved progress and its manifest disagree; the checkpoint was preserved.',
                                           key='safety.generation.recovery_manifest_mismatch')
                upgrade_legacy = saved_receipt is None and _can_upgrade_failed_legacy(
                    saved_checkpoint, saved_manifest, current_state)
                if upgrade_legacy:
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
                        native_identity=saved_checkpoint.get('fingerprint') if upgrade_legacy else None)
                except (OSError, ValueError) as error:
                    if saved_receipt is not None or upgrade_legacy:
                        _refuse_recovery_identity(error, field='run_spec')
                    raise
                if saved_receipt is not None:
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
                    legacy_identity = get_run_fingerprint_identity(saved_checkpoint['fingerprint'])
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


def ensure_script_recovery_response(include_detail=False, *, detail_only=False):
    """Read metadata and optional failed-unit detail under one book guard."""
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
        failed = None
        if (include_detail or detail_only or manifest is None or has_receipt_binding
                or isinstance(manifest.get('fingerprint'), dict) or 'progress' in manifest):
            evidence = _read_failure_admission(manifest, locked=True, allow_retry_only=True)
            if evidence is not None:
                checkpoint, retry_only, source_cut = evidence
                if source_cut is not None:
                    diagnostic = (build_recovery_detail(checkpoint)
                                  if detail_only and not retry_only else {})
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
        if detail_only:
            return ({"recoverable": True, **build_recovery_detail(failed)}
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
        if isinstance(state, dict) and state.get('script_generation_selection') is None:
            try:
                checkpoint = get_current_generation_checkpoint(locked=True)
            except HTTPException:
                # Metadata remains useful when the checkpoint is corrupt;
                # do not offer confirmation without a readable checkpoint.
                checkpoint = None
            if isinstance(checkpoint, dict):
                from book_state_transaction import get_book_operation_token
                response['legacy_confirmation'] = {
                    'checkpoint_token': get_script_recovery_token(checkpoint),
                    'book_token': get_book_operation_token(DATA_DIR),
                }
        if include_detail:
            response["detail"] = ({"recoverable": True, **build_recovery_detail(failed)}
                                  if failed is not None else None)
        return response


@router.get("/api/generate_script/recovery")
async def generate_script_recovery(include_detail: bool = False):
    """Return metadata by default; opt in to the validated failed-unit detail."""
    try:
        return await asyncio.to_thread(ensure_script_recovery_response, include_detail)
    except (OSError, ValueError, RecursionError) as error:
        _raise_script_book_fault(error)
        raise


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


def _read_failure_admission(manifest, *, locked=False, allow_retry_only=False):
    """Return a validated failure, its Retry-only flag and any source cut."""
    if manifest is None:
        state = safe_load_json(os.path.join(DATA_DIR, 'state.json'), {})
        if (not isinstance(state, dict)
                or not (_get_recovery_attempt_id(state) or _has_saved_receipt_identity(state))
                or state.get('script_generation_input_file') != state.get('input_file_path')
                or '_source_scope' in state):
            return None
        if (run_spec_receipt.STATE_DIGEST not in state
                and os.path.lexists(three_pass_manifest_path(SCRIPT_PATH))):
            return None
    checkpoint = get_current_generation_checkpoint(locked=locked)
    state = get_recovery_state()
    receipt = _load_recovery_receipt(state)
    if not isinstance(checkpoint, dict):
        _get_recovery_provenance(checkpoint, manifest, state, receipt)
        return None
    stage = checkpoint.get('stage')
    if not isinstance(stage, str) and stage is not None:
        _refuse_recovery_identity(field='checkpoint.stage')
    if manifest is None and receipt is None:
        _get_recovery_provenance(checkpoint, None, state, None)
        source_cut = _get_interrupted_legacy_cut(checkpoint, state)
        if source_cut:
            if not allow_retry_only:
                _refuse_source_cut()
            return checkpoint, True, source_cut
        return None
    if stage not in _FAILED_STAGE_PASSES:
        provenance = _get_recovery_provenance(checkpoint, manifest, state, receipt)
        if (allow_retry_only and receipt and checkpoint['chunks_done'] > 0
                and (manifest is not None or (provenance == 'pending'
                     and _can_retry_pending_checkpoint(checkpoint, state, receipt)))):
            prepared, verified = _get_verified_recovery_source(state, receipt)
            _ensure_current_recovery_selection(state)
            spec = verified['spec']
            records = _get_admitted_chunk_records(prepared, spec)
            return checkpoint, True, _get_verified_checkpoint_cut(checkpoint, records, spec)
        return None
    failed = checkpoint.get("failed")
    if not isinstance(failed, dict) or not (failed.get("source") or failed.get("entries")):
        _get_recovery_provenance(checkpoint, manifest, state, receipt)
        return None
    _ensure_failed_unit_shape(checkpoint)
    _, _, retry_only, _, source_cut, _ = ensure_recovery_identity_pair(
        checkpoint, manifest, state, allow_retry_only=allow_retry_only)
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


def build_recovery_detail(checkpoint):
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
    llm = get_active_llm_config(load_app_config(CONFIG_PATH))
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


# Every recovery refusal names what it checked (#2758). Users post these logs
# publicly: values appear only as get_identity_prefix shows them, never as paths.
_NOT_COMPARED = object()
# A member one side has and the other lacks; logged as "absent".
_ABSENT = object()
# The only names get_identity_difference descends through: LLMGenParams fields
# and the keys the receipt, book state, checkpoint and manifest define. A key
# taken from data (a name from the book) never becomes part of a field name.
_IDENTITY_KEYS = frozenset({field.name for field in dataclasses.fields(LLMGenParams)}) | frozenset({
    'attribute_batch_size', 'attribute_context_chars', 'attribute_prompt_texts',
    'attribute_prompt_variant', 'attribute_target_chars', 'attribution', 'auto_quote_parser',
    'base_url', 'book_token', 'cast_sha256', 'chunk_count', 'chunk_digests', 'chunk_size',
    'chunks_attempted', 'chunks_total', 'digest', 'failover_model', 'failover_used', 'fingerprint',
    'first_person_narrator', 'instruct_context_chars', 'instruct_system', 'instruct_target_chars',
    'instruct_user', 'keep_scope', 'literal_source_preserving', 'llm_profile', 'model_binding',
    'model_name', 'model_profile', 'native_cut_plan', 'options', 'overrides', 'params', 'pipeline',
    'prepared_text_sha256', 'primary_model', 'profile_context_length', 'profile_output_ceiling',
    'prompts', 'relocate_source_cuts', 'run_id', 'schema', 'secondary_endpoint', 'secondary_model',
    'segment_system', 'segment_user', 'settings', 'settings_sha256', 'sha256', 'source_path',
    'source_path_sha256', 'source_sha256', 'spec', 'strip_front_matter',
})
_IDENTITY_DIGEST = re.compile(r'[0-9a-f]{64}')


def get_identity_prefix(value):
    """A refused value as the logs show it.

    A SHA-256 digest shows its own first 12 characters, so it can be matched
    against other records. Any other text or structure shows the first 12
    characters of the SHA-256 of its canonical JSON, never the value itself.
    None, booleans and integers carry no path or book text and show as is.
    """
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, str) and _IDENTITY_DIGEST.fullmatch(value):
        return value[:12]
    try:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        payload = repr(value)
    return hashlib.sha256(payload.encode('utf-8', 'surrogatepass')).hexdigest()[:12]


# Members computed from other members are named last, so a changed setting is
# named instead of the chunk count it changes.
_DERIVED_IDENTITY_KEYS = frozenset({'chunk_count', 'chunk_digests'})


def get_identity_difference(field, expected, found):
    """Name the first differing member of two dicts or equal-length lists.

    Descends at most four levels, and only through _IDENTITY_KEYS, so a name
    from the book never becomes part of a field name.
    """
    for _depth in range(4):
        if isinstance(expected, dict) and isinstance(found, dict):
            key = next((key for key in sorted(set(expected) | set(found),
                                              key=lambda key: (key in _DERIVED_IDENTITY_KEYS, str(key)))
                        if expected.get(key, _ABSENT) != found.get(key, _ABSENT)), None)
            if key not in _IDENTITY_KEYS:
                break
            field, expected, found = (f'{field}.{key}', expected.get(key, _ABSENT),
                                      found.get(key, _ABSENT))
        elif (isinstance(expected, list) and isinstance(found, list)
              and len(expected) == len(found)):
            index = next((index for index, (left, right) in enumerate(zip(expected, found))
                          if left != right), None)
            if index is None:
                break
            field, expected, found = f'{field}.{index}', expected[index], found[index]
        else:
            break
    return field, expected, found


def _append_script_log_line(line):
    """Add one line to logs/api/script-latest.log unless it already ends with it."""
    path = _task_log_path('script')
    try:
        try:
            with open(path, 'rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
                tail = stream.read().decode('utf-8', 'replace')
        except FileNotFoundError:
            tail = ''
        if tail.rstrip('\n').rsplit('\n', 1)[-1] == line:
            return
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write(line + '\n')
    except OSError as error:
        record_failure('task_log_write_failed', error, task='script', resource=path)


def record_recovery_refusal(refusal, field, expected=_NOT_COMPARED, found=_NOT_COMPARED):
    """Write the recovery_refused record to the diagnostics log and the script log.

    `expected` is the value the saved run recorded and `found` the value read
    now. Recording never changes the refusal: a failure here is reported and
    the caller still raises.
    """
    try:
        fields = {'refusal': refusal, 'field': field or 'unspecified'}
        if expected is not _NOT_COMPARED or found is not _NOT_COMPARED:
            name, expected, found = get_identity_difference(
                fields['field'], None if expected is _NOT_COMPARED else expected,
                None if found is _NOT_COMPARED else found)
            fields.update(field=name,
                          expected='absent' if expected is _ABSENT else get_identity_prefix(expected),
                          found='absent' if found is _ABSENT else get_identity_prefix(found))
        record_run_event('recovery_refused', fields, report=_append_script_log_line, one_line=True)
    except Exception as error:
        report_diagnostic_sink_failure(error)


def _refuse_recovery_proof(cause=None, *, field=None, expected=_NOT_COMPARED, found=_NOT_COMPARED):
    record_recovery_refusal('proof', field, expected, found)
    raise AppError(409,
                   'The failed batch source could not be verified; the checkpoint was preserved. '
                   'Start a new run.',
                   key='safety.generation.recovery_proof_refusal') from cause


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


def _refuse_recovery_identity(cause=None, *, field=None, expected=_NOT_COMPARED,
                              found=_NOT_COMPARED):
    record_recovery_refusal('identity', field, expected, found)
    raise AppError(409,
                   'The recovery artifacts do not belong to the same saved run; '
                   'the checkpoint was preserved. Start a new run.',
                   key='safety.generation.recovery_identity_refusal') from cause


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
    saved = saved_spec.get('settings') if isinstance(saved_spec.get('settings'), dict) else {}
    current = current_spec.get('settings') if isinstance(current_spec.get('settings'), dict) else {}
    changes = [('model_name', 'llm-model', saved_spec.get('model_name'), current_spec.get('model_name'))]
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


def _strict_artifact(path, field):
    try:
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
            segment_chunk_counts=checkpoint.get('segment_chunk_counts')):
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


def _get_regular_file_sha256(path):
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        return get_file_sha256(path)
    except OSError:
        return None


def get_recovery_state():
    """Read current book state with the selection reader's strict JSON policy."""
    try:
        return _read_selection_state(DATA_DIR, required=True)
    except (OSError, ValueError, RecursionError, UnicodeError):
        _refuse_recovery_proof(field='state')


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


def resolve_authoritative_run_spec(prepared_text, input_file, options, captured, run_id, *,
                                   legacy_runtime=False, saved_receipt=None, verify_runtime=False, legacy_layout=False,
                                   native_plan=False, native_identity=None):
    """Rebuild the run identity from source + saved settings, not artifacts."""
    config = load_app_config(CONFIG_PATH)
    settings = resolve_three_pass_generation_settings(
        config, bracket_roles=options.get('bracket_roles'), model_system=is_model_system_allowed(options))
    llm = get_active_llm_config(config)
    reasoning_effort = get_active_reasoning_effort()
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
        cast = load_cast(get_run_cast_path()) if params.cast_aliases and cast_sha256 else {}
        identity_params = replace(
            params, literal_source_preserving=options.get('literal_source_preserving', False),
            cast_alias_groups=cast.get('alias_groups'))
        identity_params, identity_texts = get_attribution_prompt_params(
            identity_params, attribute_variant, attribute_texts, narrator)
        native_fingerprint = get_native_three_pass_fingerprint(
            prepared_text, llm.get('model_name'), settings['chunk_size'], identity_params, settings,
            **dict(fingerprint_controls, attribute_prompt_texts=identity_texts,
                   first_person_narrator=narrator, speaker_traits=is_speaker_traits_prompt(attribute_texts)))
        native_fingerprint.update(get_saved_plan_fields(plan, params=identity_params))
        native_fingerprint.update(get_output_estimate_fields(count_unspaced, prepared_text))
        native_fingerprint.update(get_quotation_style_fields(params))
        # The saved identity is the receipt's, or the native checkpoint's on upgrade.
        saved_identity = saved_receipt['fingerprint'] if saved_receipt is not None else native_identity
        if isinstance(saved_identity, dict):
            native_fingerprint.update(get_inert_parser_fields(saved_identity, plan, identity_params))
    else:
        native_fingerprint = three_pass_fingerprint(
            prepared_text, llm.get('model_name'), settings['chunk_size'], params,
            attribute_batch_size=settings['attribute_batch_size'],
            attribute_context_chars=settings['attribute_context_chars'],
            instruct_context_chars=settings['instruct_context_chars'],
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


def _load_recovery_receipt(state):
    """A receipt committed in book state remains required if its file is lost."""
    try:
        receipt = run_spec_receipt.load_receipt(DATA_DIR)
    except (OSError, ValueError) as error:
        _refuse_recovery_identity(error, field='receipt.read')
    if run_spec_receipt.STATE_DIGEST in state and (
            receipt is None or state[run_spec_receipt.STATE_DIGEST] != receipt['sha256']):
        _refuse_recovery_identity(field='receipt.sha256', expected=state[run_spec_receipt.STATE_DIGEST],
                                  found=receipt['sha256'] if receipt is not None else None)
    return receipt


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


def _get_interrupted_legacy_cut(checkpoint, state):
    """Identify a proved cut before a pre-receipt worker wrote its first manifest."""
    if (not isinstance(checkpoint, dict) or checkpoint.get('stage') not in ('segment', 'attribute', 'instruct')
            or not isinstance(checkpoint.get('fingerprint'), dict)
            or os.path.lexists(three_pass_manifest_path(SCRIPT_PATH))
            or not _get_recovery_attempt_id(state)
            or not isinstance(state.get('script_generation_selection'), dict)
            or not isinstance(state.get('script_generation_options'), dict)
            or state.get('script_generation_input_file') != state.get('input_file_path')
            or '_source_scope' in state):
        return None
    _strict_artifact(three_pass_checkpoint_path(SCRIPT_PATH), 'checkpoint.read')
    _ensure_checkpoint_admission_shape(checkpoint)
    _ensure_current_recovery_selection(state)
    prepared, verified = _get_verified_recovery_source(
        state, None, legacy_runtime=True, native_checkpoint=checkpoint)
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


def _get_recovery_provenance(checkpoint, manifest, state, receipt):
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
    if manifest is None and os.path.lexists(path):
        _refuse_recovery_identity(field='manifest.read')
    if manifest is not None:
        if _strict_artifact(path, 'manifest.read') != manifest:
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
        if (manifest is not None or pin is not None or receipt.get('manifest_at_start') is not None
                or os.path.lexists(checkpoint_path)
                or get_generation_checkpoint_artifacts(checkpoint_path)[1:]):
            _refuse_recovery_identity(field='checkpoint.missing')
        return 'pending'
    _strict_artifact(checkpoint_path, 'checkpoint.read')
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


def _ensure_current_recovery_selection(state):
    try:
        selection = capture_generation_selection(DATA_DIR, state['input_file_path'])
    except (OSError, ValueError) as error:
        _refuse_recovery_identity(error, field='selection.read')
    if selection != state.get('script_generation_selection'):
        _refuse_recovery_identity(field='selection', expected=state.get('script_generation_selection'),
                                  found=selection)


def _get_verified_recovery_source(state, receipt, *, legacy_runtime=False, native_checkpoint=None):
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
        prepared_text, _ = get_prepared_source(
            source_path, options.get('strip_front_matter'), owning_root=DATA_DIR,
            expected_source_sha256=source_sha256 if receipt is not None else None)
        recomputed = resolve_authoritative_run_spec(
            prepared_text, source_path, options, captured={
                'book_token': book_token, 'source_sha256': source_sha256},
            run_id=_get_recovery_attempt_id(state, receipt), saved_receipt=receipt,
            legacy_layout=legacy, native_plan=get_native_checkpoint_plan(native_checkpoint),
            native_identity=(native_checkpoint or {}).get('fingerprint'),
            legacy_runtime=(legacy_runtime if legacy
                            else receipt['spec'].get('legacy_runtime', False)))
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


def ensure_recovery_identity_pair(checkpoint, manifest, state, *, allow_retry_only=False):
    """Validate failure evidence and distinguish a pending manifest from manual recovery."""
    for name, value in (('checkpoint', checkpoint), ('manifest', manifest), ('state', state)):
        if _has_nonfinite(value):
            _refuse_recovery_identity(field=name + '.nonfinite')
    _strict_artifact(three_pass_checkpoint_path(SCRIPT_PATH), 'checkpoint.read')
    receipt = _load_recovery_receipt(state)
    provenance = _get_recovery_provenance(checkpoint, manifest, state, receipt)
    if receipt is None:
        if manifest is None:
            _refuse_recovery_identity(field='manifest.missing')
        if _strict_artifact(three_pass_manifest_path(SCRIPT_PATH), 'manifest.read') != manifest:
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
        native_checkpoint=checkpoint if legacy else None)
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
        _ensure_current_recovery_selection(state)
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
                unbound_cast = get_file_sha256(get_run_cast_path())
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
        live_cast = _get_regular_file_sha256(cast_path)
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
            prepared, _report = get_prepared_source(
                path, strip_front_matter, report=lambda message: None,
                owning_root=DATA_DIR,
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
    texts = None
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


def _recovery_boundary_guard(snapshot):
    """Read-only, idempotent publication guard over the admission snapshot."""
    def guard():
        if not isinstance(snapshot, dict):
            return
        state = get_recovery_state()
        receipt = _load_recovery_receipt(state)
        if snapshot.get('receipt_sha256') is None:
            if receipt is not None:
                _refuse_recovery_identity(field='receipt.sha256', expected=None, found=receipt.get('sha256'))
        elif receipt is None or receipt.get('sha256') != snapshot['receipt_sha256']:
            _refuse_recovery_identity(field='receipt.sha256', expected=snapshot['receipt_sha256'],
                                      found=receipt.get('sha256') if receipt is not None else None)
        if state.get('book_generation') != snapshot.get('book_generation'):
            _refuse_recovery_identity(field='book_generation', expected=snapshot.get('book_generation'),
                                      found=state.get('book_generation'))
        if state.get('script_generation_selection') != snapshot.get('selection'):
            _refuse_recovery_identity(field='state.selection', expected=snapshot.get('selection'),
                                      found=state.get('script_generation_selection'))
        source_path = state.get('input_file_path')
        if source_path != snapshot.get('source_path'):
            _refuse_recovery_identity(field='source_path', expected=snapshot.get('source_path'),
                                      found=source_path)
        if ('options' in snapshot
                and state.get('script_generation_options') != snapshot['options']):
            _refuse_recovery_identity(field='options', expected=snapshot['options'],
                                      found=state.get('script_generation_options'))
        if 'config_sha256' in snapshot:
            try:
                config_digest = hashlib.sha256(
                    Path(CONFIG_PATH).read_bytes()).hexdigest()
            except OSError:
                config_digest = None
            if config_digest != snapshot['config_sha256']:
                _refuse_recovery_identity(field='config', expected=snapshot['config_sha256'],
                                          found=config_digest)
        if 'source_sha256' in snapshot:
            live_source = _get_regular_file_sha256(source_path)
            if live_source != snapshot['source_sha256']:
                _refuse_recovery_identity(field='source_sha256', expected=snapshot['source_sha256'],
                                          found=live_source)
        if 'cast_sha256' in snapshot:
            live_cast = _get_regular_file_sha256(get_run_cast_path())
            if live_cast != snapshot['cast_sha256']:
                _refuse_recovery_identity(field='cast', expected=snapshot['cast_sha256'], found=live_cast)
        if 'task_running' in snapshot:
            running = is_task_running('script', process_state)
            if running != snapshot['task_running']:
                _refuse_recovery_identity(field='task_running', expected=snapshot['task_running'],
                                          found=running)
    return guard


_SKIP_ELISION = re.compile(r"(?:[OdDlLjnscmt]|qu)")
_SKIP_ENDING = re.compile(r"(?ai:s|t|re|ve|ll|d|m)")


def _is_skip_word_apostrophe(word, index):
    stem, tail = word[:index], word[index + 1:]
    # Check the base of the preceding letter without changing the saved text.
    left = len(stem) - 1
    while left >= 0 and unicodedata.category(stem[left]).startswith("M"):
        left -= 1
    if left < 0 or not tail:
        return False

    before, after = stem[left], tail[0]
    if any(not c.isalpha() or not unicodedata.name(c, "").startswith(("LATIN ", "GREEK ", "CYRILLIC "))
           for c in (before, after)):
        return False

    # A combining mark cannot end an ASCII suffix, but the complete
    # grapheme can still start an elided name such as O'Ṫoole.
    return bool((_SKIP_ENDING.fullmatch(tail) and unicodedata.name(before).startswith("LATIN "))
                or _SKIP_ELISION.fullmatch(stem))


# Skip may save unmarked text as one narration row (#3267). This is an allow
# list, not a list of quote look-alikes: any other character, in the source
# or its NFKC form, keeps the gate's refusal. Dashes and line separators
# other than LF can mark dialogue, so they are not on it.
_SKIP_ASCII_PUNCTUATION = frozenset(".,!?;:()")
_SKIP_PLAIN_PUNCTUATION = _SKIP_ASCII_PUNCTUATION | frozenset("\u2026")
# CJK and Devanagari sentence punctuation (#3398): allowed only in chunks
# containing prose of their own script family, so stray dandas (।, drawn
# like |) or ideographic commas (、) cannot wrap speech in Latin text.
_SKIP_CJK_PUNCTUATION = frozenset("\u3002\u3001\uff0c\uff01\uff1f\uff1b\uff1a\uff08\uff09\uff0e")
_SKIP_DEVANAGARI_PUNCTUATION = frozenset("\u0964\u0965")
# Marks that may directly follow another mark (\uff01\uff1f, \u3002\uff09, \u0964\u0964).
_SKIP_JOINING_MARKS = frozenset("\u3002\uff01\uff1f\uff0e\uff09") | _SKIP_DEVANAGARI_PUNCTUATION
# Marks that only continue a word (#3398): the iteration mark repeats an
# ideograph, the long vowel mark follows katakana. Neither can open a word,
# so a mark after anything else (a drawn dash, for example) still refuses.
_SKIP_WORD_CONTINUATIONS = {"\u3005": "CJK", "\u30fc": "KATAKANA"}
# The ideographic space indents Chinese and Japanese paragraphs.
_SKIP_IDEOGRAPHIC_SPACE = "\u3000"
_SKIP_INLINE_SPACES = frozenset(" \t" + _SKIP_IDEOGRAPHIC_SPACE)
_SKIP_ORDINALS = frozenset("\u00aa\u00ba")
_SKIP_ORDINAL_ABBREVS = frozenset((
    "n", "d", "m", "s", "sr", "sra", "dr", "dra", "prof",
    "exma", "exmo", "ilma", "ilmo", "srta", "num", "n\u00fam",
))
_SKIP_MICRO_SIGN = "\u00b5"
_SKIP_MICRO_UNITS = frozenset((
    "m", "g", "l", "L", "s", "V", "W", "F", "H", "J", "N", "C", "T", "B", "K", "M", "S",
    "Hz", "Sv", "Gy", "Bq", "Wb", "eV", "Ci", "mol", "ohm",
))
_SKIP_MICRO_DIGIT_UNITS = frozenset((
    "A", "Pa", "bar", "sec", "min", "rad", "rem", "kat", "cd", "lm", "lx", "sr", "eq",
))
_SKIP_PLAIN_WHITESPACE = frozenset(" \t\n\r")
_SKIP_APOSTROPHES = frozenset("'\u2019")
_SKIP_LETTERS = ("Lu", "Ll", "Lt", "Lo")
_SKIP_BICAMERAL_SCRIPTS = frozenset(("LATIN", "GREEK", "CYRILLIC"))
_SKIP_CJK_SCRIPTS = frozenset(("CJK", "HIRAGANA", "KATAKANA"))
# Letters drawn like quote marks or dashes inside a run of their own script
# that neither the script rule nor the general category/role rules below can
# see: the Latin saltillo pair and Canadian syllabics finals U+141E-U+142A.
# Bicameral Lo letters (such as U+01C0 click pipe), Indic headstrokes, and
# Duployan shorthand affixes are refused by category/role (#3397).
_SKIP_QUOTE_LIKE_LETTERS = frozenset(
    "\ua78b\ua78c" + "".join(chr(code) for code in range(0x141E, 0x142B)))


def _is_excluded_skip_letter(char, category, name):
    """Refuse same-script quote/dash look-alike letters by Unicode role (#3397)."""
    if char in _SKIP_QUOTE_LIKE_LETTERS:
        return True
    first_word = name.split(" ", 1)[0]
    if category == "Lo" and first_word in _SKIP_BICAMERAL_SCRIPTS:
        return True
    return "HEADSTROKE" in name or " AFFIX " in name


def _is_skip_ordinal_in_context(text, index):
    """Allow Spanish/Portuguese ordinals (1ª, 2º, 1.ª, n.º, nº, D.ª) without wrapping speech (#3398)."""
    if index == 0:
        return False
    if index + 1 < len(text) and unicodedata.category(text[index + 1]) in _SKIP_LETTERS:
        return False
    end = index - 1
    if text[end] == ".":
        if end == 0:
            return False
        end -= 1
    prev_cat = unicodedata.category(text[end])
    if text[end].isascii() and text[end].isdigit():
        return True
    if prev_cat not in ("Lu", "Ll", "Lt") or not unicodedata.name(text[end], "").startswith("LATIN "):
        return False
    start = end
    while start > 0:
        ch = text[start - 1]
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Mc") or (cat in ("Lu", "Ll", "Lt") and unicodedata.name(ch, "").startswith("LATIN ")):
            start -= 1
        else:
            break
    if start > 0 and unicodedata.category(text[start - 1]) in _SKIP_LETTERS:
        return False
    token = unicodedata.normalize("NFC", text[start:end + 1]).lower()
    return token in _SKIP_ORDINAL_ABBREVS


def _is_skip_micro_in_context(text, index):
    """Allow SI micro sign (µm, 5µm, 5 µA, µL, µmol, µSv) without wrapping prose speech (#3398)."""
    if index > 0 and unicodedata.category(text[index - 1]) in (*_SKIP_LETTERS, "Mn", "Mc"):
        return False
    if index + 1 >= len(text):
        return False
    first = text[index + 1]
    if unicodedata.category(first) not in _SKIP_LETTERS or _get_skip_letter_script(first) != "LATIN":
        return False
    end = index + 1
    while end < len(text):
        ch = text[end]
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Mc") or (cat in _SKIP_LETTERS and _get_skip_letter_script(ch) == "LATIN"):
            end += 1
        else:
            break
    unit = text[index + 1:end]
    if unit in _SKIP_MICRO_UNITS:
        return True
    if unit in _SKIP_MICRO_DIGIT_UNITS:
        left = index - 1
        while left >= 0 and text[left] in " \t":
            left -= 1
        return left >= 0 and text[left].isascii() and text[left].isdigit()
    return False


def _skip_punct_in_context(text, index, expected_script, kinds, marks, *, is_opener=False):
    """Require CJK/Devanagari punctuation to stay bound to its own script (#3398).

    `kinds` holds the answers for characters before `index`. A joining mark
    directly after an accepted mark of its own script (！？, 。）, ।।) or a
    mark after digits/parens following one (1984、1985。, 。），) needs no
    letter of its own.
    """
    if is_opener:
        if index > 0 and text[index - 1] == "\uff08":
            return kinds[index - 1] == "plain"
        right = index + 1
        while right < len(text) and (
            text[right] in _SKIP_INLINE_SPACES
            or text[right] in "\n\r"
            or text[right] in _SKIP_PLAIN_PUNCTUATION
            or (text[right] in marks and text[right] != "\uff09")
            or unicodedata.category(text[right]) == "Nd"
        ):
            right += 1
        if right < len(text) and unicodedata.category(text[right]) in _SKIP_LETTERS:
            return _get_skip_letter_script(text[right]) == expected_script
        if right >= len(text) or text[right] != "\uff09":
            return False
        if not any(unicodedata.category(ch) == "Nd" for ch in text[index + 1:right]):
            return False
        left = index - 1
        while left >= 0 and (
            text[left] in _SKIP_INLINE_SPACES
            or text[left] in _SKIP_WORD_CONTINUATIONS
            or text[left] in marks
            or unicodedata.category(text[left]).startswith("M")
        ):
            left -= 1
        if (
            left >= 0
            and unicodedata.category(text[left]) in _SKIP_LETTERS
            and _get_skip_letter_script(text[left]) == expected_script
        ):
            return True
        if left < 0 or text[left] in "\n\r":
            after = right + 1
            while after < len(text) and text[after] in _SKIP_INLINE_SPACES:
                after += 1
            return (
                after < len(text)
                and unicodedata.category(text[after]) in _SKIP_LETTERS
                and _get_skip_letter_script(text[after]) == expected_script
            )
        return False
    if index + 1 < len(text):
        after = text[index + 1]
        if unicodedata.category(after) in _SKIP_LETTERS and _get_skip_letter_script(after) != expected_script:
            return False
    if text[index] == "\uff09" and index > 0 and text[index - 1] == "\uff09":
        return kinds[index - 1] == "plain"
    left = index - 1
    while left >= 0 and (
        text[left] in _SKIP_INLINE_SPACES
        or text[left] in _SKIP_WORD_CONTINUATIONS
        or text[left] in _SKIP_PLAIN_PUNCTUATION
        or text[left] in "\uff08\uff09"
        or unicodedata.category(text[left]) == "Nd"
        or unicodedata.category(text[left]).startswith("M")
    ):
        left -= 1
    if (
        left >= 0
        and text[left] in marks
        and text[left + 1] not in _SKIP_INLINE_SPACES
        and (
            text[index] in _SKIP_JOINING_MARKS
            or any(ch == "\uff09" or unicodedata.category(ch) == "Nd" for ch in text[left + 1:index])
        )
    ):
        return kinds[left] == "plain"
    if (
        left >= 0
        and unicodedata.category(text[left]) in _SKIP_LETTERS
        and _get_skip_letter_script(text[left]) == expected_script
    ):
        return True
    if (
        (left < 0 or text[left] in "\n\r")
        and text[index] == "\uff09"
        and any(text[i] == "\uff08" and kinds[i] == "plain" for i in range(left + 1, index))
        and index + 1 < len(text)
    ):
        after = index + 1
        while after < len(text) and text[after] in _SKIP_INLINE_SPACES:
            after += 1
        return (
            after < len(text)
            and unicodedata.category(text[after]) in _SKIP_LETTERS
            and _get_skip_letter_script(text[after]) == expected_script
        )
    return False


def _is_skip_cjk_one_as_dash(text, index):
    """Detect U+4E00 ('一' or spaced '一一') used as a delimiter dash (#3397)."""
    start_run = index
    while start_run > 0 and text[start_run - 1] == "\u4e00":
        start_run -= 1
    end_run = index
    while end_run + 1 < len(text) and text[end_run + 1] == "\u4e00":
        end_run += 1
    left = start_run - 1
    while left >= 0 and text[left] in _SKIP_INLINE_SPACES:
        left -= 1
    right = end_run + 1
    while right < len(text) and text[right] in _SKIP_INLINE_SPACES:
        right += 1
    if (left >= 0 and text[left] in _SKIP_ASCII_PUNCTUATION) or (
            right < len(text) and text[right] in _SKIP_ASCII_PUNCTUATION):
        return True
    prev_is_letter = start_run > 0 and unicodedata.category(text[start_run - 1]) in _SKIP_LETTERS
    next_is_letter = end_run + 1 < len(text) and (
        text[end_run + 1] == "\u3005" or unicodedata.category(text[end_run + 1]) in _SKIP_LETTERS)
    return not prev_is_letter and not next_is_letter


def _get_skip_char_kinds(text, *, composed=False, script_families=frozenset()):
    """Classify each character for Skip: "plain", "apostrophe" or None.

    A combining mark is plain only on a letter. In the composed form it must
    also belong to its letter's script. A generic mark's name starts with
    COMBINING, never a script, so one that NFKC could not fold into the
    letter stays None."""
    kinds = []
    base = None
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if category in ("Mn", "Mc"):
            same_script = base and unicodedata.name(char, "").split(" ")[0] == base
            kinds.append("plain" if base and (not composed or same_script) else None)
            continue
        name = unicodedata.name(char, "") if category in _SKIP_LETTERS else ""
        if char in _SKIP_APOSTROPHES:
            kind = "apostrophe"
        elif char in _SKIP_ORDINALS:
            kind = "plain" if not composed and _is_skip_ordinal_in_context(text, index) else None
        elif char == _SKIP_MICRO_SIGN:
            kind = "plain" if not composed and _is_skip_micro_in_context(text, index) else None
        elif char == "\u4e00":
            if composed:
                kind = "plain"
            elif index > 0 and text[index - 1] == "\u4e00":
                kind = kinds[-1]
            else:
                kind = None if _is_skip_cjk_one_as_dash(text, index) else "plain"
        elif ((category in _SKIP_LETTERS and not _is_excluded_skip_letter(char, category, name))
              or category == "Nd" or char in _SKIP_PLAIN_WHITESPACE or char in _SKIP_PLAIN_PUNCTUATION):
            kind = "plain"
        elif char in _SKIP_CJK_PUNCTUATION and "CJK" in script_families:
            kind = "plain" if _skip_punct_in_context(
                text, index, "CJK", kinds, _SKIP_CJK_PUNCTUATION, is_opener=(char == "\uff08")) else None
        elif char in _SKIP_DEVANAGARI_PUNCTUATION and "DEVANAGARI" in script_families:
            kind = "plain" if _skip_punct_in_context(
                text, index, "DEVANAGARI", kinds, _SKIP_DEVANAGARI_PUNCTUATION) else None
        elif char == _SKIP_IDEOGRAPHIC_SPACE:
            kind = "plain" if "CJK" in script_families else None
        elif char in _SKIP_WORD_CONTINUATIONS:
            kinds.append("plain" if base == _SKIP_WORD_CONTINUATIONS[char] else None)
            continue
        elif char == "-":
            # Only a hyphen inside a word: a letter (with any marks) before it
            # and a letter after it.
            after = text[index + 1:index + 2]
            kind = "plain" if base and after and unicodedata.category(after) in _SKIP_LETTERS else None
        else:
            kind = None
        if kind and category in _SKIP_LETTERS and char not in _SKIP_ORDINALS and char != _SKIP_MICRO_SIGN:
            base = name.split(" ")[0]
        else:
            base = None
        kinds.append(kind)
    return kinds


def _is_unmarked_skip_source(source):
    if not source.strip():
        return False
    script_families = _get_consistent_skip_scripts(unicodedata.normalize("NFC", source))
    if script_families is None:
        return False
    for composed, text in ((False, source), (True, unicodedata.normalize("NFKC", source))):
        # Classify every character before any word evidence. Even two
        # apparent contractions can delimit speech across words.
        kinds = _get_skip_char_kinds(text, composed=composed, script_families=script_families)
        if None in kinds or kinds.count("apostrophe") > 1:
            return False
        start = 0
        mark = None
        for index, char in enumerate(text + " "):
            if index < len(text) and kinds[index] == "apostrophe":
                mark = index - start
                continue
            if char.isalnum() or unicodedata.category(char).startswith("M"):
                continue
            if mark is not None:
                if not _is_skip_word_apostrophe(text[start:index], mark):
                    return False
                mark = None
            start = index + 1
    return True


def _get_skip_letter_script(char):
    """Return a letter's script family, or None for non-prose scripts (jamo, shorthand)."""
    if char in _SKIP_ORDINALS or char == _SKIP_MICRO_SIGN:
        return "LATIN"
    if char in _SKIP_WORD_CONTINUATIONS:
        return "CJK"
    name = unicodedata.name(char, "")
    if name.startswith(("HANGUL ", "HALFWIDTH HANGUL ")) and not name.startswith("HANGUL SYLLABLE "):
        return None
    if name.startswith("DUPLOYAN "):
        return None
    first_word = name.split(" ", 1)[0]
    if first_word in _SKIP_CJK_SCRIPTS:
        return "CJK"
    return first_word


def _get_consistent_skip_scripts(text):
    """Return validated script families for text, or None if script rules fail.

    A letter of another script drawn like a quote mark or a dash (a Runic
    twig, CJK "one" in Latin text) stands alone or sticks to a word of the
    text's own script, or is doubled like a dash. Every script family in the
    text must therefore appear in a run of two or more different letters, and
    a run must not mix script families. Japanese prose shares one CJK/kana
    family; Korean prose uses syllables (Hangul jamo refuse); Duployan
    shorthand refuses. Combining marks stay in their run but are not counted."""
    has_word = {}
    run = []
    for char in text + " ":
        category = unicodedata.category(char)
        if category in _SKIP_LETTERS or char in _SKIP_WORD_CONTINUATIONS:
            letter_script = _get_skip_letter_script(char)
            if letter_script is None:
                return None
            run.append((letter_script, char))
        elif run and not category.startswith("M"):
            scripts = {letter_script for letter_script, _ in run}
            if len(scripts) > 1:
                return None
            has_word[run[0][0]] = has_word.get(run[0][0], False) or len({char for _, char in run}) > 1
            run = []
    return frozenset(has_word) if all(has_word.values()) else None


def _has_consistent_skip_scripts(text):
    """Check that each letter run is one script family and each family has a word."""
    return _get_consistent_skip_scripts(text) is not None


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
                speaker_aliases=evidence["speaker_aliases"])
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
                # Skip saves the marks' own split. A chunk the run entered
                # inside a quotation is read with that depth, as generation
                # reads it; any other chunk is read alone, as before (#2700).
                marks = (chunk_analysis if chunk_analysis and (
                            chunk_analysis["initial_depth"] or chunk_analysis.get("html_lines") or "marks" in chunk_analysis
                            or chunk_analysis.get("tagged_single_speech"))
                         else analyze_outer_quote_regions(failed["source"]))
                entries = [{"type": r["type"], "text": r["text"].strip()}
                           for r in get_settled_marks_regions(failed["source"], marks) if r.get("text", "").strip()]
                if "marks" in marks:
                    entries = respell_marks(entries, failed["source"])
                # Skip itself authorizes one intact row for unmarked text
                # (#3267). Never replace a split or a partially answered unit.
                if (not marks["regions"] and not marks["initial_depth"] and not failed.get("entries")
                        and (failed["chunk"] > 1 or not checkpoint.get("segmented"))
                        and not is_marks_split_unvouched(chunk_analysis or marks)
                        and _is_unmarked_skip_source(failed["source"])):
                    entries = [{"type": "NARRATOR", "text": failed["source"]}]
                    unmarked_skip = True
            else:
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
            rows = [{"type": e["type"], "text": e["text"]} for e in entries]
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


@router.post("/api/review_script")
async def review_script(background_tasks: BackgroundTasks, request: Optional[ReviewRequest] = None):
    """Review the current annotated script. Accepts empty POST or JSON body."""
    return await asyncio.to_thread(_with_review_startup, "review", _with_review_admission, _start_review_script, background_tasks, request)


def _get_review_startup_path(task_name):
    return os.path.join(os.path.dirname(_task_log_path(task_name)), task_name + '-startup.log')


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


def _require_published_selection():
    from script_selection_binding import require_published_selection
    try:
        require_published_selection(DATA_DIR)
    except (OSError, ValueError, RecursionError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _run_review_worker(command, task_name, trace):
    if trace is None:
        return _run_published_script_process(command, task_name)
    return trace.call('worker', _run_published_script_process, command, task_name)


def _run_published_script_process(command, task_name):
    # Recheck after task ownership is claimed to close the admission race.
    try:
        _require_published_script()
    except HTTPException as error:
        state = process_state[task_name]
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


def _get_visible_aliases():
    # The page saves the whole map back, so an unreadable one must not look empty.
    aliases = safe_load_json(CHARACTER_ALIASES_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH, default={}, raise_on_recursion=True)
    if not isinstance(aliases, dict):
        return {}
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
            except (OSError, ValueError, RecursionError) as error:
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
            atomic_json_write(cleaned, CHARACTER_ALIASES_PATH, allow_nonatomic_fallback=False)
    return {"status": "saved", "count": len(cleaned)}


class CastListBuildRequest(BaseModel):
    strip_front_matter: bool = True
    incremental: Optional[StrictBool] = None
    source_chars: Optional[int] = Field(default=None, ge=1, le=1200000, strict=True)
    max_tokens: Optional[int] = Field(default=None, gt=0, strict=True)


def resolve_cast_build_settings(request=None, config=None):
    from cast_list_settings import get_cast_list_settings
    config = load_app_config(CONFIG_PATH) if config is None else config
    return get_cast_list_settings(config, **{
        name: getattr(request, name, None) for name in ("incremental", "source_chars", "max_tokens")})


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


def get_current_cast_list():
    _, path = get_current_cast_list_target()
    document = safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, default=None, raise_on_recursion=True)
    if not isinstance(document, dict) or not isinstance(document.get("cast"), list):
        return {"cast": None}
    provenance = document.get("provenance") or {}
    result = {"cast": document["cast"], "count": len(document["cast"]),
              "written": provenance.get("edited") or provenance.get("written"),
              "edited": bool(provenance.get("edited"))}
    collisions = get_saved_cast_identity_collisions(document)
    if collisions:
        result["identity_collisions"] = collisions
    return result


@router.get("/api/cast_list")
async def get_cast_list():
    """Return the selected book's cast list, or {"cast": null} if absent.

    Includes identity_collisions when validation reports accent-fold conflicts.
    """
    with translate_book_storage_errors():
        return await asyncio.to_thread(get_current_cast_list)


def save_current_cast_list(update: CastListUpdate):
    from three_pass_generate import get_cast_alias_pairs
    _, path = get_current_cast_list_target()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        # Read the provenance being carried forward under the same lock as the
        # write, or a delete or build between them is overwritten by stale data.
        with file_lock(path):
            previous = safe_load_json(path, max_depth=SCRIPT_MAX_JSON_DEPTH, default={}, raise_on_recursion=True)
            provenance = dict((previous.get("provenance") or {}) if isinstance(previous, dict) else {})
            provenance["edited"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            collisions = save_cast_list(path, update.cast, provenance, lock=False, kept=get_cast_alias_pairs(previous))
    except (ValueError, RecursionError) as exc:
        raise HTTPException(status_code=400, detail=f"Cast list refused: {exc}") from exc
    result = {"status": "saved", "count": len(update.cast)}
    if collisions:
        result["identity_collisions"] = collisions
    return result


@router.post("/api/cast_list")
async def save_cast_list_endpoint(update: CastListUpdate):
    """Save a hand-edited cast list that passes generation validation.

    Includes identity_collisions when validation reports accent-fold conflicts.
    """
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
    pending = {
        "tasks": [{"name": name, "status": "pending"} for name in names],
        "current_task_idx": -1, "current_pass": None,
        "totals_fwd": _new_review_totals(), "totals_bwd": _new_review_totals(),
        "aliases_fwd": [], "aliases_bwd": [], "diff_pool": {"text": [], "speaker": []},
        "logs": [], "artifacts": [], "start_time": None, "run_id": None,
    }

    def _run():
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
            pass
        state = process_state["batch_review"]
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
            if dedupe:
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

        report_path = _write_batch_review_report(state, names, bidirectional, discover)
        if report_path:
            state["artifacts"].append({
                "artifact_path": report_path,
                "kind": "batch_review_report",
                "source_paths": source_paths,
                "config_path": CONFIG_PATH,
            })
            state["logs"].append(f"Wrote batch review report: {os.path.relpath(report_path, ROOT_DIR)}")

        state["running"] = False
        incomplete_count = sum(1 for task in state["tasks"] if task.get("status") == "incomplete")
        if incomplete_count:
            state["logs"].append(
                f"Batch review finished with {incomplete_count} incomplete "
                f"book(s); re-run those reviews to finish them.")
        else:
            state["logs"].append("Batch review finished.")

    destinations = [os.path.join(SCRIPTS_DIR, f"{secure_filename(name)}.json")
                    for name in names if secure_filename(name)]
    trace = REVIEW_STARTUP.get()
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
    process_state["batch_review"].update(pending, **effective_options)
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
    # generating it (#653). Off by default: one extra request per book.
    build_cast_lists: bool = False
    cast_list_settings: Optional[CastListBuildRequest] = None


def _get_versioned_script_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    counter = 2
    candidate = path
    while os.path.exists(candidate):
        candidate = f"{base}_{counter}{ext}"
        counter += 1
    return candidate


def _resolve_batch_output_path(output_path, policy, reserved_outputs):
    """Decide what happens to a batch job's output path given a collision.

    Returns (path, action) where action is one of:
      - "ok": no collision; use path as-is.
      - "skip": collision policy is "cancel"; caller should skip the job.
      - "version": path was suffixed to a versioned, non-colliding path.
      - "backup": path is unchanged but the existing on-disk file should be
        backed up before being overwritten.

    A collision with a *reserved* (in-batch) output is never resolved by
    "replace" -- replacing a file this same batch is about to produce is
    never what "replace" means, so it is versioned instead, exactly like
    the explicit "version" policy.
    """
    is_reserved = output_path in reserved_outputs
    exists_on_disk = os.path.lexists(output_path)
    if not is_reserved and not exists_on_disk:
        return output_path, "ok"
    if policy == "cancel":
        return output_path, "skip"
    if policy == "version" or is_reserved:
        candidate = output_path
        base, extension = os.path.splitext(output_path)
        counter = 2
        while candidate in reserved_outputs or os.path.lexists(candidate):
            candidate = f"{base}_{counter}{extension}"
            counter += 1
        return candidate, "version"
    # policy == "replace" and the collision is disk-only (not reserved)
    return output_path, "backup"


def get_batch_script_output(input_path, index, policy, reserved):
    stem = secure_filename(Path(input_path).stem) or f"batch_{index + 1}"
    base = os.path.join(SCRIPTS_DIR, stem + ".json")
    output, action = _resolve_batch_output_path(base, policy, reserved)
    if action != "skip":
        validate_generation_output_path(input_path, output)
    return {"output_path": output, "output_action": action, "safe_stem": Path(output).stem,
            "collision_policy": "version" if base in reserved else policy}


def get_batch_script_request_jobs(request, config):
    """Preview the same ordered output reservations the dispatcher will recheck."""
    cast_settings = resolve_cast_build_settings(request.cast_list_settings, config)
    reserved = set()
    jobs = []
    for index, task in enumerate(request.tasks):
        source = _resolve_batch_script_input(task.filename)
        output = get_batch_script_output(source, index, request.collision_policy, reserved)
        if output["output_action"] != "skip":
            reserved.add(output["output_path"])
        jobs.append({**output, "filename": task.filename, "input_path": source,
                     "first_person_narrator": get_valid_narrator_name(task.first_person_narrator),
                     **({MODEL_SYSTEM_KEY: True} if task.model_system else {}),
                     **({"bracket_roles": roles} if (roles := get_bracket_roles(
                         task.bracket_roles.model_dump() if task.bracket_roles is not None else None))
                        else {}),
                     "cast_list_settings": cast_settings, "strip_front_matter": request.strip_front_matter,
                     "literal_source_preserving": request.literal_source_preserving})
    return jobs


def _resolve_batch_script_input(filename: str) -> str:
    safe_filename = secure_filename(filename)
    if not safe_filename or safe_filename != filename:
        raise ValueError(f"Invalid filename: {filename}")
    if os.path.splitext(safe_filename)[1].lower() not in BATCH_SOURCE_EXTENSIONS:
        raise ValueError(f"Unsupported batch source format: {filename}")
    input_path = os.path.join(UPLOADS_DIR, safe_filename)
    if not os.path.exists(input_path) and os.path.splitext(safe_filename)[1].lower() == ".epub":
        input_path = os.path.join(UPLOADS_DIR, os.path.splitext(safe_filename)[0] + ".txt")
    if not _is_single_link_regular_file(input_path):
        raise ValueError(f"Source is not a regular file: {filename}")
    return input_path


def _batch_source_identity_from_proof(proof):
    """One proof -> batch identity tuple formula for producer + getter."""
    return (proof['sha256'], proof['size'], tuple(proof['file_version'] or ()))


def _capture_and_validate_batch_script_source(job):
    """Capture, decode and validate one batch source; return its proof.

    Returns (text, normalizations, identity) where identity is derived
    from THE SAME bounded captured bytes that were decoded, normalized
    and narrator-validated here — never a separate stat/hash read — so
    a cached text can never be bound under a different content identity
    (A/B/A fast-edit/revert). DOCX groups use the verified group
    capture; other sources use the confined raw capture. The decoded
    text is not mutated into the caller's job (Rule 17).
    """
    from docx_publication import capture_docx_group
    from script_selection_binding import _capture_raw_source
    from source_encoding import get_decoded_source_text, get_normalized_source_newlines
    from utils import get_unsafe_text_controls
    group = capture_docx_group(job['input_path'])
    if group is not None:
        proof = group['proofs']['text']
        raw = group['text_bytes']
    else:
        proof, raw = _capture_raw_source(job['input_path'], owning_root=None,
                                         include_bytes=True)
        if not proof.get('exists'):
            raise FileNotFoundError(str(job['input_path']))
    # ONE shared preparation policy after either capture: shared
    # decoder (UTF-8, then CP1252), universal-newline policy, then
    # mojibake. Identity stays on the original raw bytes / group
    # proof above, never on the decoded text.
    decoded, encoding = get_decoded_source_text(raw)
    if encoding == "utf-8/replace":
        # Lossy tier: bytes undecodable as UTF-8 or CP1252. Refuse
        # explicitly before preflight/dispatch can offer damaged text
        # as clean; the existing ValueError boundaries map this to a
        # clear 400 on both batch routes. Retained bytes are untouched.
        # Genuinely CP1252-decodable text remains supported by design
        # and cannot be assumed wrong (residual human-inspection limit).
        raise ValueError(
            f"{job['filename']}: source text could not be decoded as "
            "UTF-8 or CP1252; it contains undecodable bytes. Save the "
            "source as UTF-8 or CP1252 text and try again.")
    # Canonical unsafe-control gate (same shared helper the preflight
    # audit and canonical preparation use): e.g. UTF-16 BOM/NUL bytes
    # decode through the CP1252 fallback without hitting the replace
    # tier above, but NUL and other Cc/Cs/bidi controls are known
    # unsupported and canonical generation refuses them. Refuse here,
    # before preflight/dispatch can offer them; ordinary whitespace
    # stays valid. Valid UTF-8/CP1252 without unsafe controls passes.
    _unsafe_controls = get_unsafe_text_controls(decoded)
    if _unsafe_controls:
        raise ValueError(
            f"{job['filename']}: source text contains unsupported control "
            f"characters ({', '.join(_unsafe_controls)}); canonical "
            "generation refuses them. Save the source as UTF-8 or CP1252 "
            "text without control characters and try again.")
    text = get_normalized_source_newlines(decoded)
    if "strip_front_matter" in job:
        text, _, preprocessing = get_prepared_generation_text(text, job["strip_front_matter"])
        normalization_count = preprocessing["source_normalizations"]
    else:
        text, normalization_count = normalize_known_source_corruptions(fix_mojibake(text))
    narrator = job.get("first_person_narrator")
    if narrator and not is_narrator_attested(narrator, text):
        raise ValueError(
            f"{job['filename']}: first-person narrator must appear by name "
            "at least three times in the source")
    identity = _batch_source_identity_from_proof(proof)
    return text, normalization_count, identity


def _read_and_validate_batch_script_source(job):
    """Read one batch source and reject unattested narrator metadata."""
    text, normalization_count, _identity = _capture_and_validate_batch_script_source(job)
    return text, normalization_count


def get_batch_script_source_identity(path):
    """Content-authoritative identity for the prepared-source cache.

    The cached decoded text may be reused only while the exact source
    bytes are unchanged. A stat tuple alone cannot prove that: timestamp
    resolution is OS/filesystem dependent, and a same-sized rewrite can
    restore mtime (and on some filesystems leave the whole stat tuple
    unchanged) while the bytes change. Hash the raw bytes through the
    shared confined capture seam (plain-path, single-link regular-file
    and 512 MiB bounds, digest-only stream) and keep the file version
    alongside it, so a touch still misses conservatively. A missing
    source raises FileNotFoundError, matching the previous os.stat
    contract; an aliased/hardlinked source raises ValueError.
    """
    from script_selection_binding import _capture_raw_source
    proof, _raw = _capture_raw_source(path, owning_root=None, include_bytes=False)
    if not proof.get('exists'):
        raise FileNotFoundError(str(path))
    return _batch_source_identity_from_proof(proof)


def _get_validated_batch_source_capture(job):
    """Keep the raw content identity paired with the text it validated."""
    from docx_publication import get_docx_group_names
    cached = job.get("prepared_source")
    if (cached and get_docx_group_names(job['input_path']) is None
            and get_batch_script_source_identity(job["input_path"]) == cached["identity"]):
        return cached["text"], cached["normalizations"], cached["identity"]
    return _capture_and_validate_batch_script_source(job)


def get_validated_batch_script_source(job):
    """Reuse this request's validated source only while file identity matches."""
    text, normalizations, _ = _get_validated_batch_source_capture(job)
    return text, normalizations


def get_batch_script_sizing_identity(text, settings, context_windows, context_length=0):
    """Identify all request-shape inputs; server capacity is applied separately."""
    inputs = {"source": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "settings": settings,
              "context_windows": get_context_rescue_windows(context_windows),
              "prompts": [load_segment_prompts(), load_attribute_prompts(),
                          load_instruct_prompts()]}
    if settings.get("pass1_format") == "compact":
        from compact_pass1 import COMPACT_SYSTEM, COMPACT_USER_TEMPLATE
        inputs["compact_prompts"] = [COMPACT_SYSTEM, COMPACT_USER_TEMPLATE]
    if settings.get("delivery_direction", "off") != "off":
        inputs["delivery_prompts"] = load_instruct_prompts(settings["delivery_direction"])
    chunk_size = settings.get("chunk_size", 0)
    # Even a single target can split or lose a rescue when context becomes known.
    if (chunk_size or settings.get("reasoning_effort")
            or is_three_pass_context_required(
                chunk_size, settings.get("attribute_context_chars", 0),
                settings.get("attribute_target_chars", 0), settings.get("instruct_target_chars", 0),
                settings.get("instruct_context_chars", 0))):
        inputs["context_length"] = context_length
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def get_script_sizing_settings(config):
    """Size every pass with the prompts and reasoning profile the worker selects."""
    from three_pass_generate import _get_effective_reasoning_effort, resolve_attribute_prompt
    settings = resolve_three_pass_generation_settings(config)
    llm = get_active_llm_config(config)
    # The worker's own resolver picks Pass 1 and Pass 3 (preset or delivery prompt).
    params = get_three_pass_run_params(
        config, {}, reasoning_effort=llm.get("reasoning_effort") or None, generation_settings=settings)
    prompts = {field: getattr(params, field) for field in (
        'segment_system_prompt', 'segment_user_prompt_template',
        'instruct_system_prompt', 'instruct_user_prompt_template')}
    seg_tpl = prompts.get('segment_user_prompt_template')
    if isinstance(seg_tpl, str) and _has_excessive_format_width(seg_tpl):
        prompts['segment_user_prompt_template'] = _GuardedFormatTemplate(seg_tpl)
    variant, texts = resolve_attribute_prompt(config)
    reasoning_effort = _get_effective_reasoning_effort(params) or None
    return {**settings, **{field: value for field, value in prompts.items() if value},
            'attribute_prompt_variant': variant,
            **({'attribute_prompt_texts': texts} if texts else {}),
            **({'speaker_traits': True} if is_speaker_traits_prompt(texts) else {}),
            **({'reasoning_effort': reasoning_effort} if reasoning_effort else {})}


def get_cast_sizing_settings(settings, cast_path, cast_settings=None):
    """Bind discovery controls and known alias evidence to preflight identity."""
    if cast_settings is not None:
        settings = {key: value for key, value in settings.items() if key not in ("cast_aliases", "cast_discovery_settings")}
        if cast_settings["incremental"]:
            settings.update(cast_aliases=True, cast_discovery_settings=cast_settings)
    if not cast_path:
        if settings.get("cast_aliases"):
            raise ValueError("Alias-aware sizing requires a source-bound cast path")
        return settings
    if not os.path.isfile(cast_path):
        return settings  # Discovery has not happened yet; runtime sizes the actual roster.
    from three_pass_generate import load_cast
    cast = load_cast(cast_path)
    return {**settings, "cast": {key: cast[key] for key in ("names", "alias_groups", "alias_to_name", "sha256")}}


def get_batch_script_sizing(job, text, settings, context, context_windows, cast_path):
    """Return the report and the identity of the exact snapshot used to size it."""
    if job.get("literal_source_preserving"):
        settings = {**settings, "literal_source_preserving": True}
    if job.get("first_person_narrator"):
        settings = {**settings, "first_person_narrator": job["first_person_narrator"]}
    if is_model_system_allowed(job):
        settings = {**settings, MODEL_SYSTEM_KEY: True}
    if job.get("bracket_roles"):
        settings = {**settings, "bracket_roles": job["bracket_roles"]}
    settings = get_cast_sizing_settings(settings, cast_path, job.get("cast_list_settings"))
    checkpoint = None
    digest = None
    if job.get("output_path"):
        plan, checkpoint, digest = get_output_source_cut_plan(job["output_path"], text, True)
        settings = ({**settings, "relocate_source_cuts": plan} if checkpoint is None
                    else get_resume_sizing_settings(settings, None, checkpoint))

    def get_sizing_identity(length):
        key = get_batch_script_sizing_identity(text, settings, context_windows, length)
        return (key, job["output_path"], digest) if digest is not None else key

    identity = get_sizing_identity(context)
    receipt = (job.get("prepared_source") or {}).get("preflight")
    if receipt:
        report = receipt["report"]
        # One deterministic chunk has no model split or rescue to reconsider.
        # An unconstrained forecast stays valid if every later request fits.
        if receipt["identity"] == identity or (
                not report["context_length"] and report["chunk_count"] == 1
                and not report["segmentation"]["llm_chunks"]
                and report["worst_predicted_tokens"] <= (context or 0)
                and receipt["identity"] == get_sizing_identity(0)):
            return get_three_pass_preflight_capacity(report, context, 1), identity
    report = build_three_pass_request_preflight(
        text, settings, context, 1, context_windows=context_windows,
        **({"check_source_cuts": True, "interrupted_checkpoint": checkpoint} if job.get("output_path") else {}))
    return report, identity


def get_batch_script_source_preflight(job, text, settings, context, context_windows, cast_path):
    report, _ = get_batch_script_sizing(job, text, settings, context, context_windows, cast_path)
    return report


def build_batch_script_preflight(jobs, *, config=None):
    """Build the shared read-only sizing report used by the UI and dispatcher."""
    config = load_app_config(CONFIG_PATH) if config is None else config
    planned = get_planned_request_context(config)
    parallel, context = planned["parallel"], planned["context"]
    generation = config.get("generation") or {}
    settings = get_script_sizing_settings(config)
    context_windows = generation.get("context_rescue_windows")
    books = []
    for job in jobs:
        text, normalization_count, identity = _get_validated_batch_source_capture(job)
        report = get_batch_script_source_preflight(
            job, text, settings, context, context_windows, get_cast_list_path_for_digest(identity[0], DATA_DIR))
        unicode_report = audit_unicode_text(text)
        books.append({
            "filename": job["filename"],
            "chunk_count": report["chunk_count"],
            "worst_predicted_tokens": report["worst_predicted_tokens"],
            "p95_predicted_tokens": report["p95_predicted_tokens"],
            "average_predicted_tokens": report["average_predicted_tokens"],
            "scripts": unicode_report["scripts"],
            "is_nfc": unicode_report["is_nfc"],
            "known_normalizations": normalization_count,
            "largest_predicted_completion": report.get("largest_predicted_completion", 0),
            "output_ceiling": report.get("output_ceiling", 0),
            "exceeds_output_ceiling": bool(report.get("exceeds_output_ceiling")),
            "suggested_chunk_size": report.get("suggested_chunk_size"),
        })
    worst = max((book["worst_predicted_tokens"] for book in books), default=0)
    safe = min(parallel, len(jobs))
    while safe > 1 and worst * safe > context:
        safe -= 1
    safe = max(1, safe)
    per_slot = context // safe if context else 0
    for book in books:
        book["fits_selected_slot"] = bool(per_slot and book["worst_predicted_tokens"] <= per_slot)
    fallback = None
    if safe < min(parallel, len(jobs)):
        fallback = (f"Reduced concurrency from {min(parallel, len(jobs))} to {safe} because "
                    f"the largest predicted request needs {worst} tokens.")
    return {"book_count": len(books), "workers": safe, "loaded_parallel": parallel,
            "context_length": context, "per_slot_context": per_slot,
            "worst_request_tokens": worst, "fallback_reason": fallback, "books": books,
            "chunk_size": settings["chunk_size"]}


def get_three_pass_admission_context(config, settings):
    """One guarded capacity probe for a preparation/admission snapshot."""
    if not is_three_pass_context_required(
            settings["chunk_size"], settings["attribute_context_chars"],
            settings["attribute_target_chars"], settings["instruct_target_chars"],
            settings["instruct_context_chars"]):
        return 0, None
    try:
        planned = get_planned_request_context(config)
    except Exception as error:
        if settings["instruct_context_chars"] > LARGE_CONTEXT_CHARS:
            return 0, ("Could not determine model context for Step 3 extra text. "
                       "Check the endpoint or declare its context budget before retrying.")
        # Preserve legacy admission deferral for the preexisting controls.
        print(f"Context admission skipped; the run will check it: {type(error).__name__}: {error}")
        return 0, None
    if not planned["known"]:
        return 0, ("Larger requests require a known model context. Set Total context budget "
                   "(tokens) in Setup for the active LLM profile, or use a server exposing its loaded context.")
    return planned["context"], None


def three_pass_refusal(jobs, *, config=None, settings=None, admission=None):
    """-> the 400 message that stops a single or batch run before it starts,
    or None. One helper for both routes so they cannot drift (Rule 15):
    read runtime context for larger requests, then check output ceilings
    and quote coverage against the configured settings and source text."""
    config = load_app_config(CONFIG_PATH) if config is None else config
    settings = get_script_sizing_settings(config) if settings is None else settings
    context_windows = (config.get("generation") or {}).get("context_rescue_windows")
    context, refusal = (get_three_pass_admission_context(config, settings)
                        if admission is None else admission)
    if refusal:
        return refusal
    reports = []
    for job in jobs:
        text, _, identity = _get_validated_batch_source_capture(job)
        report = get_batch_script_source_preflight(
            job, text, settings, context, context_windows, get_cast_list_path_for_digest(identity[0], DATA_DIR))
        reports.append((job["filename"], report))
    return (output_ceiling_refusal(settings, reports)
            or unquoted_book_refusal(settings, reports))


def unquoted_book_refusal(settings, reports):
    """Dialogue detection "Quote marks only" on a book that does not use quote
    marks would silently narrate the whole book - the plausible-looking
    non-result Rule 21 warns about - so it is refused with the count."""
    if settings["segmentation"] != "quotes":
        return None
    for name, report in reports:
        seg = report["segmentation"]
        refusal = get_quote_coverage_refusal(seg.get("quote_coverage", seg), name)
        if refusal:
            return refusal
    return None


def output_ceiling_refusal(settings, reports):
    """-> the 400 message when some job's largest chunk cannot be re-emitted
    within the run's output ceiling, or None when every chunk fits. Pass 1
    returns the chunk verbatim, so a chunk that needs more output tokens than
    the model may ever be asked for fails on every retry; refusing before the
    run starts is the cheaper failure."""
    over = [(name, report) for name, report in reports if report["exceeds_output_ceiling"]]
    if not over:
        return None
    name, worst = max(over, key=lambda item: item[1]["largest_predicted_completion"])
    suggested = min(report["suggested_chunk_size"] for _, report in over)
    return (f"\"Step 1: text per request\" is set to {settings['chunk_size']} characters, which is "
            f"more than this model can write back in one reply: a piece of {name} would need "
            f"about {worst['largest_predicted_completion']} tokens and the most it can reply is "
            f"{worst['output_ceiling']} (the profile Output ceiling, else Baseline Response Tokens in Setup or 16384 if that is lower). "
            f"Set it to {suggested} or below, or raise the profile Output ceiling / Baseline Response Tokens.")


def _get_batch_script_workers(jobs, *, config=None):
    report = build_batch_script_preflight(jobs, config=config)
    return report["workers"], report["worst_request_tokens"], report["context_length"]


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
            return build_batch_script_preflight(active_jobs, config=config)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
            _validate_saved_script_prompts_for_format_error(config, exc)
            raise
    try:
        return await asyncio.to_thread(preflight)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    return identity[0], str(cast_snapshot) if cast_snapshot.is_file() else None, config_digest


@contextlib.contextmanager
def ensure_batch_dispatch_source(job, state):
    """Give the child a private copy of the very bytes sized for this output."""
    from script_selection_binding import _read_source_snapshot
    with tempfile.TemporaryDirectory(prefix="batch-source-") as created:
        # The temp root can be a user's alias. Hand the child the real path of
        # the directory created here, which its plain-path checks accept.
        directory = os.path.realpath(created)
        expected, cast, config_digest = ensure_batch_dispatch_sizing(job, state, directory)
        digest, raw = _read_source_snapshot(job["input_path"], include_bytes=True)
        if digest != expected:
            raise ValueError("Batch source changed after sizing. Run preflight again.")
        path = Path(directory, "source.txt")
        path.write_bytes(raw)
        del raw
        yield str(path), digest, cast, config_digest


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
    with ensure_batch_dispatch_source(job, state) as (source, digest, cast, config_digest):
        _run_batch_script_from_snapshot(job, state, log_path, env, source, digest, cast, config_digest)


def save_batch_bracket_choice(job):
    """Record a published batch book's admitted bracket choice in its .meta.json (#2987).

    Save As and the running snapshot write the same keys, and loading the book
    restores them. Replacements publish their own metadata in the child. A default
    choice on a book without metadata writes nothing. Damaged metadata raises
    ValueError (or RecursionError when nested too deeply) and is left as found.
    """
    path = _saved_book_meta_path(job["safe_stem"])
    roles = get_bracket_roles(job.get("bracket_roles"))
    model_system = is_model_system_allowed(job)
    with file_lock(path):
        try:
            meta = loads_bounded(Path(path).read_bytes(), max_depth=SCRIPT_MAX_JSON_DEPTH)
        except FileNotFoundError:
            meta = None
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("Saved book metadata is not an object")
        updated = {key: value for key, value in (meta or {}).items()
                   if key not in (BRACKET_ROLES_KEY, MODEL_SYSTEM_KEY)}
        if roles:
            updated[BRACKET_ROLES_KEY] = roles
        if model_system:
            updated[MODEL_SYSTEM_KEY] = True
        if updated != (meta if meta is not None else {}):
            atomic_json_write(updated, path, allow_nonatomic_fallback=False)


def _run_batch_script_from_snapshot(job, state, log_path, env, source, digest, cast, config_digest):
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
        current_digest, cast, config_digest = ensure_batch_dispatch_sizing(job, state, Path(source).parent)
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
        cast_aliases=(job.get("cast_list_settings") or {}).get("incremental"),
        **({"literal_source_preserving": True} if job.get("literal_source_preserving") else {}),
        bracket_roles=job.get("bracket_roles"),
        model_system=is_model_system_allowed(job),
    )
    command.extend(["--batch-source-snapshot", source, digest,
                    "--batch-config-sha256", config_digest])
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


def get_prepared_batch_script_jobs(request):
    """Validate source identities, narrator evidence and sizing off the event loop."""
    if not request.tasks:
        raise HTTPException(status_code=400, detail="No files provided.")
    try:
        config = load_app_config(CONFIG_PATH)
        _validate_saved_script_prompts(config)
        jobs = get_batch_script_request_jobs(request, config)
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
    except (KeyError, IndexError) as exc:
        _validate_saved_script_prompts_for_format_error(config, exc)
        raise
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        _validate_saved_script_prompts_for_format_error(config, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if refusal:
        raise HTTPException(status_code=400, detail=refusal)
    return prepared


def get_validated_batch_script_narrators(request):
    return [job["first_person_narrator"] for job in get_prepared_batch_script_jobs(request)]


@router.post("/api/generate_script/batch/start")
async def generate_script_batch_start(request: BatchScriptRequest, background_tasks: BackgroundTasks):
    """Process multiple text/EPUB files through three_pass_generate.py - the
    same command single-book generation runs (build_generate_script_command)."""
    check_global_gpu_lock("batch_script")
    prepared_jobs = await asyncio.to_thread(get_prepared_batch_script_jobs, request)
    await asyncio.to_thread(raise_if_saved_book_journal_invalid, SCRIPTS_DIR)

    def _run():
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
            pass
        state = process_state["batch_script"]
        _init_batch_state(state,
                          [f"Starting batch of {len(request.tasks)} file(s)..."],
                          [{"filename": t.filename, "status": "pending"} for t in request.tasks])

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


_MAX_ANNOTATED_SCRIPT_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH
_JSON_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_json_constant(token):
    raise ValueError(f"Invalid JSON constant: {token}")


def _parse_finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def _exceeds_json_depth(value, max_depth=_MAX_ANNOTATED_SCRIPT_JSON_DEPTH, *, reject_surrogates=False):
    """Iteratively reject deeply nested JSON (and optionally lone surrogates) (#4080, #4081)."""
    if is_json_depth_exceeded(value, max_depth):
        return True
    if not reject_surrogates:
        return False
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str) and _JSON_SURROGATE_RE.search(item):
            return True
    return False


def _raise_unreadable_annotated_script(exc=None):
    raise AppError(
        409,
        "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
        key="error.book.chunk_snapshot_unreadable",
    ) from exc


def _is_valid_annotated_script_entries(entries):
    return isinstance(entries, list) and all(
        isinstance(row, dict) and isinstance(row.get("text", ""), str) for row in entries
    )


def _read_annotated_script_document():
    """Read and explicitly UTF-8 decode annotated_script.json, or return (None, None) if missing (#4081)."""
    try:
        with open(SCRIPT_PATH, "rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_SCRIPT_BYTES:
                _raise_unreadable_annotated_script()
            script_bytes = stream.read(size + 1)
        if len(script_bytes) != size:
            _raise_unreadable_annotated_script()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise
        _raise_unreadable_annotated_script(exc)
    try:
        entries = loads_bounded(
            script_bytes, encoding="utf-8", max_depth=SCRIPT_MAX_JSON_DEPTH,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_json_float,
        )
        if _exceeds_json_depth(entries, reject_surrogates=True):
            raise ValueError("Annotated script nesting or Unicode structure invalid")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        _raise_unreadable_annotated_script(exc)
    return script_bytes, entries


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


def _read_annotated_script_comparison(*, expected_source_sha256=None):
    with ensure_book_state(DATA_DIR):
        _require_published_selection()
        script_bytes, entries = _read_annotated_script_document()
        if script_bytes is None:
            return {'status': 'not_built'}
        try:
            state = safe_load_json(os.path.join(DATA_DIR, "state.json"), {})
        except RecursionError:
            state = {}
        if not isinstance(entries, list):
            raise HTTPException(status_code=400, detail="Script is not a list of entries")
        if not _is_valid_annotated_script_entries(entries):
            _raise_unreadable_annotated_script()
        binding = {} if expected_source_sha256 is None else {'expected_source_sha256': expected_source_sha256}
        try:
            result = get_source_integrity(state, script_bytes, entries, comparison="annotated script",
                                          data_dir=DATA_DIR, **binding)
        except (ValueError, RecursionError) as exc:
            raise_book_record_fault(exc)
            _raise_unreadable_annotated_script(exc)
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
async def get_status(task_name: str, include_health: bool = False):
    if task_name not in process_state:
        raise HTTPException(status_code=404, detail="Task not found")
    def get_snapshot():
        import core
        with (core._gpu_lock if task_name == 'script' else contextlib.nullcontext()):
            status = dict(process_state[task_name])
            lifecycle = get_task_lifecycle(task_name, states={task_name: status})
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

    state = await asyncio.to_thread(get_snapshot) if task_name == 'script' else get_snapshot()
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
            reason = str(exc)
    return {**info, "snapshot": snapshot["token"], "retry_available": retry_available,
            "retry_refusal": reason, "rows": [
                {"entry": index, "speaker": snapshot["entries"][index - 1]["speaker"],
                 "text": snapshot["entries"][index - 1]["text"],
                 "instruct": snapshot["entries"][index - 1].get("instruct", "")}
                for index in info["entries"]]}


@router.get("/api/annotated_script/delivery_review")
async def get_delivery_review():
    try:
        return await asyncio.to_thread(ensure_delivery_review_response)
    except (OSError, ValueError) as exc:
        _raise_script_book_fault(exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc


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
        state = process_state["script"]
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
        raise HTTPException(status_code=409, detail=redact_text(str(exc))) from exc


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
        return {**lifecycle,
                "logs": list(process_state["script"].get("logs", []))[-20:] if matches else []}
