import os
import copy
import stat
from contextlib import contextmanager, ExitStack, nullcontext
from collections import Counter
import tempfile
import hashlib
import sys
import json
import shutil
import subprocess
import threading
import zipfile
import io
import re
import time
import logging
import gc
import math
import unicodedata
import uuid
from itertools import pairwise, takewhile
from review_startup import get_safe_error, get_safe_file_name
from pronunciation import (ensure_pronunciation_snapshot, ensure_occurrence_pronunciation_context,
                           get_occurrence_pronunciation_inputs, get_pronunciation_text_digest,
                           is_pronunciation_settings_dependent)
from speech_text import get_speech_normalization
from script_repair import EXPLICIT_SILENCE_MS
from speech_policy import (get_spoken_symbol, get_spoken_word_text,
                           get_spoken_text_spacing, get_inline_sign_text, get_divider_text,
                           has_scene_break, has_former_scene_break, is_read_as_in_3768, is_sentence_terminated,
                           STOP_MARKS, SIGNS_OF_3768, get_marks_end)
from verbalization import (SET_APART_HINT, classify,
                           extract_delivery_cues, is_pictographic_kana,
                           split_bracketed_spans)
from utils import (atomic_json_write, safe_load_json, is_oom_failure, is_path_inside,
                   get_app_config_path, is_nonverbal_text, secure_filename, file_lock)
from chunk_status_journal import (ChunkStatusJournal, get_chunk_status_journal_path,
                                   get_chunk_audio_key, capture_chunk_state_file,
                                   get_chunk_state_file_version, _decode_json,
                                   _ensure_supported_depth)
from json_depth import (JSONDepthError, SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH,
                        load_bounded, loads_bounded)
from adapter_publication import sync_adapter_directory
from pathlib import Path
from export_file_io import replace_export_output
from config_settings import load_app_config
from export_limits import ensure_legacy_pcm_allowed
from lora_evidence import get_tts_model_settings
from literal_policy import (ensure_literal_narration, bind_literal_chunks,
                            ensure_literal_chunk, ensure_literal_chunks, CHUNK_POLICY_KEY)
from audio_validation import publish_audio_output, remove_stale_audio, validate_generated_audio
from audio_generation_owner import (AUDIO_GENERATION_CANCELLED, AudioGenerationCancelled,
                                    ensure_audio_generation_active, ensure_audio_generation_publication,
                                    ensure_audio_generation_commit_active, ensure_audio_generation_claim_current,
                                    ensure_audio_generation_book, ensure_audio_generation_book_work, reuse_audio_generation_book,
                                    get_audio_generation_owner, is_audio_generation_cancelled,
                                    run_with_audio_generation_owner)
from synthesis_recovery_context import (RecoveryParent, RecoveryAdmissionError, get_recovery_claim_digest,
    ensure_synthesis_recovery_parent, ensure_synthesis_recovery_batch,
    ensure_synthesis_batch_outputs, get_registered_synthesis_batch_output, get_synthesis_batch_output_path)
from synthesis_recovery_identity import get_recovery_digest
from dialogue_continuity import get_dialogue_gap_suggestion
from speech_verification_settings import get_enabled_speech_verification_settings
from speech_retry import get_speech_retry_budget
from book_state_transaction import get_book_operation_token
from take_retention import (KEY as RETAINED_TAKE_KEY, POLICY as TAKE_HISTORY_POLICY, admit_take_history_edit,
    get_take_history_policy, preserve_retained_takes, make_retained_take,
    validate_retained_take, get_retained_audio_paths, get_retained_book_bytes)
from audio_take_history import AudioTakeHistory
from export_staging import (create_export_staging, reclaim_export_staging,
                            MARKER, OWNER_LOCK)
from tts import (
    TTSEngine,
    get_chunk_seed,
    get_pronunciation_render_context,
    get_reproducible_voice_config,
    ExportCancelled,
    ensure_audio_export_active,
    combine_audio_with_pauses,
    iter_timeline,
    get_trim_bounds_ms,
    get_pause_duration_ms,
    sanitize_filename,
    voice_category,
    VoiceAliasResolutionError,
    DEFAULT_PAUSE_MS,
    SAME_SPEAKER_PAUSE_MS,
                 voice_config_for_chunk, resolve_narrator_voice_config, get_resolved_speaker,
                 get_render_speaker, get_chunk_render_voice_selection, get_seeded_batch_voice_config, get_chunk_voice_inputs)
from pydub import AudioSegment
from render_failure_reason import get_render_failure_reason
from timeline_anchors import ambiguous_uids, build_uid_index, full_uid_index_context, resolve_timeline_anchors
from voice_config_store import read_voice_config
from audio_assembly import AudioSegmentBuilder
from audio_pcm_producer import PCMSourceStore, get_audio_duration_ms
from audio_streaming import (get_track_wav_plan, get_track_pcm_plan, write_track_wav, write_combined_wav,
                             get_streamable_layout, write_combined_pcm, iter_track_pieces,
                             get_combined_source_plan, save_trimmed_pcm_sources, get_pcm_shape)

MAX_CHUNK_CHARS = 500
# Measured seconds of speech per character relative to English, Qwen3-TTS,
# 20 public-domain sentences per language, two built-in voices (issue #1332).
# Korean (Hangul) was NOT measured, so it keeps MAX_CHUNK_CHARS.
CJK_SPEECH_RATE_FACTORS = {"ja": 2.09, "zh": 2.72}
CJK_IDEOGRAPH_NAME_PREFIXES = ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
KANA_NAME_PREFIXES = ("HIRAGANA", "KATAKANA")
CHAPTER_HEADING_RE = re.compile(
    r'^(chapter|part|book|volume|prologue|epilogue|introduction|conclusion|act|section)\b',
    re.IGNORECASE
)
NUMBERED_HEADING_SUFFIX_RE = re.compile(r'\s+(?:[0-9]+|[ivxlcdm]+)[.!?。！？]?$', re.IGNORECASE)
UNNUMBERED_CHAPTER_HEADINGS = frozenset({
    "prelude", "prologue", "epilogue", "introduction", "conclusion"})
CHAPTER_CONTEXT_PAIRS = {
    '(': ')', '[': ']', '{': '}', '<': '>',
    '“': '”', '‘': '’', '«': '»', '「': '」', '『': '』',
}
CHAPTER_CONTEXT_CLOSERS = frozenset(CHAPTER_CONTEXT_PAIRS.values())
CHAPTER_QUOTE_EDGE_RE = re.compile(r"(?<!\w)['‘]|['’](?!\w)")
NARRATOR_GENERATION_FIELDS = (
    "focus_speaker", "character_focus", "narrator_version", "chapter_narrator_version",
    "narrator_gender", "focus_gender", "narrator_age_group", "focus_age_group")
CHUNK_GENERATION_FIELDS = (
    "text", "speaker", "instruct", "take", *NARRATOR_GENERATION_FIELDS,
    "character_style", "default_style", "style_timeline", "voice_revision", CHUNK_POLICY_KEY)
GENERATION_INPUTS_CHANGED = "Chunk removed or generation inputs changed during generation"
CHAPTER_SELECTION_AUDIO_ERROR = (
    "Some chapter audio could not be decoded. Repair the affected clips before exporting selected chapters.")


def get_skipped_chapter_lines(chunks, first, last, pairs):
    """1-based line numbers of admitted rows a chapter's decoder dropped.

    ``_load_chunks_with_audio`` only returns a skipped count; the skipped rows
    are the chapter's chunks that did not survive into ``pairs``. Comparing the
    object identities is free (no second decode) and lets a refusal name lines
    without ever echoing a host path.
    """
    loaded = {id(chunk) for chunk, _ in pairs}
    return [str(position + 1)
            for position, chunk in enumerate(chunks[first:last + 1], start=first)
            if id(chunk) not in loaded]


class ChunkTargetMissingError(LookupError):
    """A captured publication target disappeared before its locked update."""


# 2: a row's "index" is its chapter's position in the whole book (#1921). Version 1
# rows counted only the chapters that had audio, so their indices mean something else.
CHAPTER_PLAN_VERSION = 2


def get_chapter_selection(chapters, available):
    """Validate zero-based book chapter numbers against the chapters that have audio.

    Chapters are numbered by the whole book, so a selection can name a chapter that
    exists but has no generated audio yet; that is refused by number rather than
    silently skipped."""
    if not chapters:
        raise ValueError("Select at least one chapter")
    if any(type(number) is not int or number < 0 for number in chapters):
        raise ValueError("Chapter numbers must be zero-based whole numbers (0 is the first chapter)")
    absent = sorted({number + 1 for number in chapters if number not in available})
    if absent:
        shown = ", ".join(str(number) for number in absent[:20]) + (", ..." if len(absent) > 20 else "")
        raise ValueError(f"No generated audio for chapter(s) {shown}. Generate them in Editor first, "
                         "or check the chapter numbers.")
    return sorted(set(chapters))


def get_current_chapter_rows(manifest):
    """{book chapter index: row} for a manifest of the current plan version, else {}."""
    if not isinstance(manifest, dict) or manifest.get("chapter_plan_version") != CHAPTER_PLAN_VERSION:
        return {}
    return {row["index"]: row for row in get_chapter_export_rows(manifest)}


def get_index_selection(indices, count):
    """Validate an explicit selection and return unique indices in source order."""
    if not indices:
        raise ValueError("Select at least one index")
    if any(type(index) is not int or index < 0 or index >= count for index in indices):
        raise ValueError(f"Selected indices must be integers between 0 and {count - 1}")
    return sorted(set(indices))


def get_chapter_output_digest(row):
    """Read consistent recorded byte evidence, including older mastered exports."""
    digests = [row["output_sha256"]] if "output_sha256" in row else []
    report = row.get("mastering_report")
    if isinstance(report, dict) and "sha256" in report:
        digests.append(report["sha256"])
    if not digests or any(not isinstance(value, str) or
                          not re.fullmatch(r"[0-9a-f]{64}", value) for value in digests):
        return None
    return digests[0] if len(set(digests)) == 1 else None


def get_chapter_reuse_duration(plan, old, wanted, changed_only, out_dir):
    """Return a metadata-valid reuse candidate; actual export verifies its bytes."""
    if not old:
        return None
    try:
        duration = (float(old["duration_ms"]) if "duration_ms" in old
                    else float(old["end_ms"]) - float(old["start_ms"]))
        filename = old["file"]
        if (not isinstance(filename, str) or not filename or
                filename != os.path.basename(filename) or "\\" in filename):
            return None
        path = os.path.join(out_dir, filename)
        if not is_path_inside(path, out_dir) or not os.path.isfile(path):
            return None
        if os.path.basename(out_dir) == CHAPTER_EXPORT_DIR:
            from project_scope_exports import is_scope_export_historical
            if is_scope_export_historical(os.path.dirname(out_dir), path):
                return None
        size = os.path.getsize(path)
    except (KeyError, TypeError, ValueError, OSError):
        return None
    if (not math.isfinite(duration) or duration < 0 or size <= 0 or
            ("output_bytes" in old and (type(old["output_bytes"]) is not int or
                                        old["output_bytes"] != size)) or
            get_chapter_output_digest(old) is None):
        return None
    if plan["index"] not in wanted or (changed_only and
            old.get("fingerprint") == plan["fingerprint"] and old.get("file") == plan["file"] and
            ('source_fingerprint' not in plan or
             old.get('source_fingerprint') == plan['source_fingerprint'])):
        return duration
    return None


def get_chunk_generation_inputs(chunk):
    """Fields whose changes make a captured render obsolete."""
    inputs = {field: chunk[field] for field in CHUNK_GENERATION_FIELDS if field in chunk}
    rules = get_occurrence_pronunciation_inputs(chunk.get("pronunciation_rules"))
    if rules:
        inputs["pronunciation_rules"] = rules
    return inputs


def get_occurrence_speech_projection(chunk, index, voices, model_settings, contextual_breaks=True):
    """Read canonical words and decisions without changing source or loading models."""
    context = get_pronunciation_render_context(voices, chunk, index, model_settings)
    with ensure_occurrence_pronunciation_context(chunk, context):
        preparation = get_speech_normalization(chunk.get("text", ""), contextual_breaks)
    return {**preparation, "context": context}


def get_narrator_generation_context(entry):
    """Copy the supported narrator-selection fields for chunk rebuilding."""
    return {field: copy.deepcopy(entry[field]) for field in NARRATOR_GENERATION_FIELDS
            if field in entry}


# What the dialogue map found about where an entry's text sits in the source.
# True of that text only: an edit to the text leaves none of it established.
SOURCE_FACT_FIELDS = ("spoken", "source_speaker", "source_span", "dialogue_ambiguity")


def is_same_chunk_context(first, second, *, coalesce_unlocated=True):
    """Whether two entries may share a chunk.

    Every reader of a chunk's `spoken` asks only "is this speech?", so an
    unlocated entry (no `spoken`) and located narration (`spoken: false`) do
    not split a run of narration; neither ever joins confirmed speech.
    """
    if not coalesce_unlocated:
        return first == second
    return ({**first, "spoken": first.get("spoken") is True}
            == {**second, "spoken": second.get("spoken") is True})


def get_chunk_context(entry):
    """Copy voice selection and explicit structural intent for chunk rebuilding."""
    context = get_narrator_generation_context(entry)
    if "spoken" in entry:
        context["spoken"] = copy.deepcopy(entry["spoken"])
    if "_chapter_start" in entry:
        context["_chapter_start"] = entry["_chapter_start"]
    return context


def get_chapter_text_digest(text):
    """Bind the source structural role to exact text, including reviewed surrogates."""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def get_chunk_chapter_start(chunk):
    """Return a source role only while its evidence matches the exact chunk text."""
    origin = chunk.get("chapter_origin")
    if (isinstance(origin, dict) and type(origin.get("is_heading")) is bool and
            origin.get("text_sha256") == get_chapter_text_digest(chunk.get("text", ""))):
        return origin["is_heading"]
    return None


def get_chunk_generation_requests(chunks, indices, admitted_requests=None):
    """Freeze each requested row once, retaining source indices for engine results."""
    if admitted_requests is not None:
        for index in indices:
            admitted = admitted_requests.get(index)
            if (not admitted or not 0 <= index < len(chunks)
                    or chunks[index].get("uid") != admitted.get("uid")
                    or get_chunk_generation_inputs(chunks[index]) != get_chunk_generation_inputs(admitted)):
                raise ValueError(GENERATION_INPUTS_CHANGED)
        return {index: copy.deepcopy(admitted_requests[index]) for index in indices}
    return {idx: copy.deepcopy(chunks[idx]) for idx in indices if 0 <= idx < len(chunks)}


def get_captured_chunk(chunks, index):
    """Read a captured request by index; legacy private callers may pass a list."""
    if isinstance(chunks, dict):
        return chunks.get(index)
    return chunks[index] if 0 <= index < len(chunks) else None


def _new_chunk_uid():
    """Stable per-chunk id for audio filenames.

    Unlike chunk['id'] (which is the list position and gets renumbered on every
    insert/delete), this is assigned once and never changes, so a chunk's audio
    filename can't collide with a neighbour's after the list shifts.
    """
    return uuid.uuid4().hex[:12]




def get_speaker(entry):
    """Get speaker from entry, checking both 'speaker' and 'type' fields."""
    return entry.get("speaker") or entry.get("type") or ""


_NUMBER_WORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
                r"fifty|sixty|seventy|eighty|ninety|hundred)")
# "Chapter 3: The Broken Lantern (2)", "Chapter Five - The Gate", "Prologue: Ash".
# Annotation often returns a heading as the first paragraph of the narration
# that follows it; the splitter only knew bare "Chapter 3", so a titled heading
# was never split out and the book lost every chapter boundary (#1921).
TITLED_CHAPTER_HEADING_RE = re.compile(
    r"^(?:(?:chapter|part|book|volume|act|section)\s+(?:[0-9]+|(?-i:[IVXLCDM]+)|"
    + _NUMBER_WORD + r"(?:-" + _NUMBER_WORD + r")?)"
    r"|prologue|epilogue|prelude|interlude|introduction|conclusion|afterword|foreword)"
    r"\s*[:\-\u2013\u2014]\s*(\S)", re.IGNORECASE)


def is_titled_chapter_heading(text):
    """A keyword-and-number heading followed by a title, short and not a
    sentence: "Chapter 3: The Gate". The caller requires its own paragraph."""
    label = text.strip()
    match = TITLED_CHAPTER_HEADING_RE.match(label)
    # A title starts with a capital, a digit, a quote or a letter without case
    # (CJK); prose after "Section 2:" or "Part 2 -" usually starts lowercase.
    if not match or len(label) > 120 or "\n" in label or match.group(1).islower():
        return False
    title = label[match.start(1):]
    # Not a sentence (the shared rule: . ! ? and CJK stops), not a cut-off line
    # ("... The Storm -"), and not a number range ("Chapter 3-5").
    return not (is_sentence_terminated(label) or is_heading_lookalike(label)
                or re.fullmatch(r"[\d\s,.\-\u2013\u2014]+", title))


def is_numbered_heading(text):
    heading = CHAPTER_HEADING_RE.match(text)
    return bool(heading and NUMBERED_HEADING_SUFFIX_RE.fullmatch(text[heading.end():]))


def get_chapter_heading_offsets(text, unnumbered_labels=UNNUMBERED_CHAPTER_HEADINGS):
    """Map eligible heading offsets to labels, keeping paragraph context intact."""
    lines = text.splitlines(keepends=True)
    offsets, offset = {}, 0
    for index, line in enumerate(lines):
        label = line.strip()
        standalone = (index == 0 or not lines[index - 1].strip()) and (
            index + 1 == len(lines) or not lines[index + 1].strip())
        if is_numbered_heading(label) or (standalone and (
                label.casefold() in unnumbered_labels or is_titled_chapter_heading(label))):
            offsets[offset] = label.casefold()
        offset += len(line)
    return offsets


def get_unnumbered_chapter_counts(text):
    """Count candidates using the same paragraph rules as actual heading splits."""
    return Counter(label for label in get_chapter_heading_offsets(text).values()
                   if label in UNNUMBERED_CHAPTER_HEADINGS)


def is_apostrophe(text, position, stack):
    """True for a ' or ’ that is an apostrophe, not a quote: an elision before a
    digit ("the '90s") or a word-final possessive ("James'", "dogs’") that has no
    open single quote to close."""
    char = text[position]
    if char not in "'’":
        return False
    before = text[position - 1] if position else ""
    after = text[position + 1] if position + 1 < len(text) else ""
    before_is_word = bool(before) and (before.isalnum() or before == "_")
    after_is_word = bool(after) and (after.isalnum() or after == "_")
    if after.isdigit() and not before_is_word:
        return True
    return before_is_word and not after_is_word and not (stack and stack[-1] == char)


def is_chapter_line_context_unambiguous(text, unnumbered_labels=()):
    """Defer rows with enclosed headings or unbalanced delimiter context."""
    stack = []
    offset = 0
    headings = get_chapter_heading_offsets(text, unnumbered_labels)
    for line in text.splitlines(keepends=True):
        if offset in headings and stack:
            return False
        for position, char in enumerate(line, offset):
            if is_apostrophe(text, position, stack):
                continue
            if char in "'‘’" and not CHAPTER_QUOTE_EDGE_RE.match(text, position):
                continue
            if char in ('"', "'"):
                if stack and stack[-1] == char:
                    stack.pop()
                else:
                    stack.append(char)
            elif char in CHAPTER_CONTEXT_PAIRS:
                stack.append(CHAPTER_CONTEXT_PAIRS[char])
            elif char in CHAPTER_CONTEXT_CLOSERS:
                if not stack or stack[-1] != char:
                    return False
                stack.pop()
        offset += len(line)
    return not stack


def _is_structural_text(text, max_length=80):
    """Check if text is a title, chapter heading, dedication, or other structural fragment."""
    stripped = text.strip()
    if not stripped:
        return True
    if is_numbered_heading(stripped):
        return True
    # Very short and not a full sentence (no sentence-ending punctuation)
    if (max_length is None or len(stripped) < max_length) and not is_sentence_terminated(stripped):
        return True
    return False


# A short unterminated line that still is not a heading: a sentence cut off
# with a dash, ellipsis or comma, or a bracketed system/status-window line.
CONTINUATION_END_RE = re.compile(r"(?:[,;:\-\u2013\u2014]|\.\.\.|\u2026)$")


# 第一章 / 第1話 / 第十二回 ...: the CJK counterpart of the English keyword list.
# 回 and 部 are also everyday counters, and prose continues with a particle or
# a counted noun ("第一回目の", "第一部隊が", "第一章は"), so a heading's counter
# must not be followed by one of those.
CJK_CHAPTER_HEADING_RE = re.compile(
    r"^第\s*[0-9\uff10-\uff19一二三四五六七八九十百千零〇两兩]+\s*[章話话節节回卷部幕]"
    r"(?![のはがをにでともへや目次隊队分門门])")
HEADING_BRACKETS = {"[": "]", "\u3010": "\u3011", "\u300c": "\u300d", "(": ")", "\uff08": "\uff09"}
HEADING_RULE_MARKS = "-~\u2013\u2014\u301c\u30fb"


def get_heading_core(text):
    """Text inside a matching bracket pair or between dashes on both ends."""
    core = text.strip()
    while len(core) > 2 and core[0] in HEADING_BRACKETS and core[-1] == HEADING_BRACKETS[core[0]]:
        core = core[1:-1].strip()
    framed = core.strip(HEADING_RULE_MARKS).strip()
    is_framed = core[:1] in HEADING_RULE_MARKS and core[-1:] in HEADING_RULE_MARKS
    return framed if is_framed and framed and "\n" not in framed else core


def is_keyword_chapter_heading(text):
    """A heading named by a chapter keyword (English or CJK), even when it is
    framed by a bracket pair or by dashes on both ends ("【第一章】", "- Chapter 1 -")."""
    core = get_heading_core(text)
    return bool(CHAPTER_HEADING_RE.match(core) or CJK_CHAPTER_HEADING_RE.match(core)
                or is_titled_chapter_heading(core))


def is_heading_lookalike(text):
    """Short, unterminated, yet not a chapter title (#1921): an interrupted
    sentence ("He was about to say -") or a status-window line ("[Status]")."""
    stripped = text.strip()
    return bool(CONTINUATION_END_RE.search(stripped) or (
        stripped[:1] in "[\u3010" and stripped[-1:] in "]\u3011"))


def is_smart_chapter_text(text):
    """Use the existing long keyword-title policy for source and export decisions.

    A keyword heading ("Chapter 3: ...") is always eligible; any other short
    unterminated line must not look like an interrupted sentence or a status line."""
    stripped = text.strip()
    if CHAPTER_HEADING_RE.match(stripped):
        return _is_structural_text(text, max_length=None)
    if is_keyword_chapter_heading(stripped):
        return _is_structural_text(text, max_length=80)
    return _is_structural_text(text, max_length=80) and not is_heading_lookalike(stripped)


def _make_chunk(speaker, text, instruct, pause_after=None, source_indices=None,
                narrator_context=None):
    """Build a chunk dict, omitting pause_after when None for clean JSON."""
    chunk = {"speaker": speaker, "text": text, "instruct": instruct}
    if pause_after is not None:
        chunk["pause_after"] = pause_after
    if source_indices is not None:
        chunk["source_entry_indices"] = list(source_indices)
    chunk.update(copy.deepcopy(narrator_context or {}))
    return chunk


def get_leading_heading(text):
    """(heading, rest) when text opens with a TITLED keyword heading paragraph
    ("Chapter 3: The Gate", then a blank line), else (None, text).

    Titled only: in a spoken entry a bare "Chapter 2" or "Prologue" is a phrase
    said aloud in the story and stays speech (test_spoken_heading_intent)."""
    lines = text.split("\n")
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return None, text
    label = lines[first].strip()
    standalone = first + 1 == len(lines) or not lines[first + 1].strip()
    if (standalone and not any(mark in label for mark in "\"\u201c\u201d")
            and is_titled_chapter_heading(label)):
        return label, "\n".join(lines[first + 1:])
    return None, text


def split_on_unspeakable(entry, scene_break_pause_ms, *, previous_part=None,
                         coalesce_scene_breaks=True, contextual_breaks=True):
    """Split one entry into speakable parts, handling each glyph by class.

    A scene break inside prose becomes a boundary carrying pause_after rather
    than a character the narrator reads aloud. Verbalized symbols become words.
    Delivery cues move into instruct. Anything unmapped is left in place and
    reported, so an unknown glyph stays visible instead of being silently voiced.

    Returns (parts, review_chars). A leading break can extend the pause on
    ``previous_part``, an already prepared copy owned by the caller. The source
    entry is never mutated. Saved chunk matching can opt into the old break
    behavior to keep the stored boundaries and audio: contextual_breaks=False
    reads every sign as a break, as before #3768, and SIGNS_OF_3768 leaves out
    the rules that came after it.
    """
    # A run of repeated emoji is a section divider, the same role as a row of
    # box-drawing characters, so it is folded to a scene-break glyph before
    # classification. Done first because each emoji is category So on its own
    # and would otherwise be reported for review one character at a time.
    original_text = str(entry.get("text") or "")
    if not coalesce_scene_breaks:
        previous_part = None
    elif contextual_breaks:
        original_text = get_inline_sign_text(original_text, contextual_breaks)
    if str(get_speaker(entry)).upper() == "NARRATOR" and entry.get("spoken") is True:
        # Annotation can return a chapter heading as the first paragraph of a
        # narrator entry it marked spoken because later paragraphs quote speech
        # (#1921). Headings are never split out of spoken entries, so the
        # chapter was lost. The leading heading alone is narration; the rest of
        # the entry keeps exactly what the annotator said.
        heading, rest = get_leading_heading(original_text)
        if heading:
            # The signs are read above. contextual_breaks=False reads none twice.
            whole_entry_facts = ("source_span", "source_speaker", "dialogue_ambiguity")
            first = {key: value for key, value in entry.items()
                     if key not in whole_entry_facts and (rest.strip() == "" or key != "pause_after")}
            first.update(text=heading, spoken=False)
            head_parts, head_review = split_on_unspeakable(
                first, scene_break_pause_ms, previous_part=previous_part,
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=False)
            if not rest.strip():
                return head_parts, head_review
            rest_parts, rest_review = split_on_unspeakable(
                dict(entry, text=rest), scene_break_pause_ms,
                previous_part=head_parts[-1] if head_parts else previous_part,
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=False)
            return head_parts + rest_parts, head_review + rest_review
    split_chapters = (str(get_speaker(entry)).upper() == "NARRATOR"
                      and entry.get("spoken") is not True
                      and is_chapter_line_context_unambiguous(original_text))
    text = get_divider_text(original_text)
    review = []
    for position, char in enumerate(text):
        neighbours = text[max(0, position - 2):position] + text[position + 1:position + 3]
        if classify(char) == "review" or is_pictographic_kana(char, neighbours):
            review.append(char)
    segments, current = [], []
    has_renderings = False
    for char in text:
        kind = classify(char)
        if kind == "scene_break":
            segments.append("".join(current))
            current = []
        elif kind == "verbalize":
            has_renderings = True
            current.append(get_spoken_word_text(get_spoken_symbol(char)))
        else:
            current.append(char)
    segments.append("".join(current))

    parts, plain_indices = [], set()
    for index, segment in enumerate(segments):
        segment_parts = []
        plain_segment_indices = []
        # A bracketed span is delivered differently from the prose around it,
        # so it becomes its own part rather than inheriting the entry's
        # instruct. These boundaries are NOT scene breaks and carry no pause.
        for fragment, set_apart in split_bracketed_spans(segment):
            cleaned, hints = extract_delivery_cues(fragment)
            if set_apart:
                hints = hints + [SET_APART_HINT]
            if not cleaned.strip():
                continue
            part = dict(entry)
            # Keep paragraph boundaries until original heading intent is checked.
            part.pop("pause_after", None)
            part["text"] = cleaned
            if hints:
                existing = str(part.get("instruct") or "").strip()
                part["instruct"] = " ".join(filter(None, [existing] + hints))
            segment_parts.append(part)
            if not set_apart:
                plain_segment_indices.append(len(parts) + len(segment_parts) - 1)

        if not segment_parts or (coalesce_scene_breaks and len(segments) > 1 and all(
                is_nonverbal_text(part["text"]) for part in segment_parts)):
            # Silent glyphs beside a scene break do not make a TTS part. A
            # break at an entry's leading edge belongs to the prior audible
            # part, just as it does when both are in one entry (#2521).
            anchor = parts[-1] if parts else previous_part
            if anchor is not None and (not coalesce_scene_breaks
                                       or index < len(segments) - 1):
                anchor["pause_after"] = max(
                    int(anchor.get("pause_after") or 0), scene_break_pause_ms)
            continue
        # The gap between segments is the scene break, so the pause goes on the
        # last part of every segment except the final one.
        if index < len(segments) - 1:
            segment_parts[-1]["pause_after"] = max(
                int(segment_parts[-1].get("pause_after") or 0),
                scene_break_pause_ms)
        parts.extend(segment_parts)
        plain_indices.update(plain_segment_indices)

    if parts and entry.get("pause_after") is not None:
        parts[-1]["pause_after"] = max(int(parts[-1].get("pause_after") or 0),
                                       int(entry["pause_after"]))
    allowed_labels = set()
    if split_chapters and is_chapter_line_context_unambiguous(
            original_text, UNNUMBERED_CHAPTER_HEADINGS):
        original_counts = get_unnumbered_chapter_counts(original_text)
        prepared_counts = Counter()
        for index, part in enumerate(parts):
            if index in plain_indices:
                prepared_counts.update(get_unnumbered_chapter_counts(part["text"]))
        # Current preparation preserves label letters, but removing a cue or
        # aside can create a new paragraph edge. Defer ambiguous repeated labels.
        allowed_labels = {label for label, count in original_counts.items()
                          if prepared_counts[label] == count}

    original_headings = Counter(get_chapter_heading_offsets(original_text).values())
    prepared_headings = Counter()
    for index, part in enumerate(parts):
        if index in plain_indices:
            prepared_headings.update(get_chapter_heading_offsets(part["text"]).values())
    source_headings = {label for label, count in original_headings.items()
                       if prepared_headings[label] == count and (
                           label not in UNNUMBERED_CHAPTER_HEADINGS or label in allowed_labels)}
    source_title = (split_chapters and len(parts) == 1 and
                    is_smart_chapter_text(original_text))
    prepared = []
    for index, part in enumerate(parts):
        text_parts = (get_chapter_text_parts(part["text"], allowed_labels)
                      if split_chapters and index in plain_indices else [part["text"]])
        for part_index, text_part in enumerate(text_parts):
            cleaned_part = " ".join(text_part.split()) if text_part.strip() else ""
            if has_renderings:
                cleaned_part, _ = get_spoken_text_spacing(cleaned_part)
            if not cleaned_part:
                continue
            child = dict(part)
            child["text"] = cleaned_part
            child["_chapter_start"] = bool(
                split_chapters and index in plain_indices and (
                    text_part.strip().casefold() in source_headings or
                    (source_title and len(text_parts) == 1 and
                     is_smart_chapter_text(cleaned_part))))
            if part_index < len(text_parts) - 1:
                child.pop("pause_after", None)
            prepared.append(child)
    return prepared, review


def log_review_characters(review):
    """Warn about glyphs no rule could classify, grouped by character.

    split_on_unspeakable leaves these in the text on purpose - guessing at an
    unknown symbol is worse than flagging it - but the report previously went
    nowhere, so "flagged" meant the narrator read it aloud with nobody told.
    """
    if not review:
        return
    counts = {}
    for item in review:
        counts.setdefault(item["character"], []).append(item["entry_index"])
    summary = ", ".join(
        f"{character!r} x{len(indexes)} (first at entry {min(indexes)})"
        for character, indexes in sorted(counts.items()))
    logger.warning(
        "Unmapped symbols left in TTS text and needing review: %s", summary)


def get_chapter_text_parts(text, unnumbered_labels=UNNUMBERED_CHAPTER_HEADINGS):
    """Keep prepared heading lines without isolating nonverbal-only pieces."""
    parts = []
    offset = start = 0
    headings = get_chapter_heading_offsets(text, unnumbered_labels)
    for line in text.splitlines(keepends=True):
        if offset in headings:
            if text[start:offset].strip():
                parts.append(text[start:offset])
            parts.append(line)
            start = offset + len(line)
        offset += len(line)
    if not parts:
        return [text]
    if text[start:].strip():
        parts.append(text[start:])
    joined = []
    for part in parts:
        if joined and (is_nonverbal_text(part) or is_nonverbal_text(joined[-1])):
            joined[-1] += part
        else:
            joined.append(part)
    return joined


def get_speakable_entries(script_entries, review_sink=None, *, coalesce_scene_breaks=True,
                          contextual_breaks=True):
    """Return copied TTS entries, converting nonverbal marks into a pause.

    Punctuation-only and block-glyph dialogue remains in annotated_script.json
    for fidelity, but sending it to TTS produces noise or failures. A nonverbal
    entry extends the preceding speakable entry's pause without mutating caller
    data. Leading nonverbal marks have no audio anchor and are omitted.
    """
    speakable = []
    for entry_index, source_entry in enumerate(script_entries):
        entry = dict(source_entry)
        if is_nonverbal_text(entry.get("text")):
            if not speakable:
                continue
            previous = speakable[-1]
            previous["pause_after"] = max(
                int(previous.get("pause_after") or 0), DEFAULT_PAUSE_MS)
        else:
            parts, review = split_on_unspeakable(
                entry, EXPLICIT_SILENCE_MS,
                previous_part=speakable[-1] if speakable else None,
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=contextual_breaks)
            if review_sink is not None:
                review_sink.extend({"entry_index": entry_index,
                                    "character": character}
                                   for character in review)
            speakable.extend(parts)
    return speakable


# A chunk that opens on a separator (", holding her hand…" after a closing
# quote) is read as a fresh sentence that begins mid-clause. On 2026-10-12 one
# such Alice chunk garbled at 2 of 5 seeds and opened with an invented "Heh" /
# "Ugh" at the other 3; without the comma, 5 of 5 rendered clean (#1121, #1122).
LEADING_SEPARATORS = re.compile(r"^[\s,;:]+")
JOINS_WITHOUT_SPACE = re.compile(r"^[,;:.!?]")
# The same separators anywhere in a chunk. Merging adds only a space and
# splitting only moves these characters to a later piece's start, so removing
# them leaves a key that every grouping profile reproduces (#2496).
CHUNK_CONTENT_SEPARATORS = re.compile(r"[\s,;:]")


def get_tts_chunk_text(text):
    """Return chunk text as sent to TTS: no leading separator punctuation.

    Text made only of separators is returned unchanged; nonverbal entries are
    already handled by get_speakable_entries."""
    stripped = LEADING_SEPARATORS.sub("", text)
    return stripped if stripped.strip() else text


def get_chunk_text_key(text):
    """Compare chunk text across the separator change: leading separators and
    the space the old joiner put before punctuation are ignored, so a
    chunks.json saved before #1121 still matches its regrouped script."""
    return re.sub(r"\s+(?=[,;:.!?])", "", get_tts_chunk_text(text or ""))


def is_han_or_kana_letter(ch):
    """True for Han, Hiragana and Katakana characters (issue #1332)."""
    name = unicodedata.name(ch, "")
    return name.startswith(CJK_IDEOGRAPH_NAME_PREFIXES + KANA_NAME_PREFIXES)


def is_kana_letter(ch):
    """True for Hiragana and Katakana characters (issue #1332)."""
    return unicodedata.name(ch, "").startswith(KANA_NAME_PREFIXES)


# How far past a candidate sentence end the boundary walk may read. It must
# cover a realistic closing-mark run and the next word the dotted-acronym rule
# inspects, but never the whole remaining suffix (#2476 F3).
SENTENCE_CUT_LOOKAHEAD = 256

# A sentence cut shorter than this is too small to be a useful voiceline on
# its own. The reproductions in #2476 F5 were "Yes. " (5 characters) and
# "fire. " (6). When the following sentence also has to be split, such a piece
# earns nothing and the existing bounded fallback applies; at 8 characters or
# more the whole short sentence is kept so the next sentence can stay intact.
MIN_SENTENCE_CHUNK_CHARS = 8

# "Vale Bros." is a company name, like "Vale Corp." (#2685). The aligner has to
# keep reading "Bros." as a plain word, or every Qwen-timed read-along would
# need a new alignment. So only the chunk cutter reads it as a suffix that the
# sentence splitter knows. Both spellings have four letters, so offsets stay.
COMPANY_BROTHERS_RE = re.compile(r"\b(?:Bros|BROS)(?=\.)")
AND_START_RE = re.compile(r"and\b", re.IGNORECASE)  # "&" is already spelled out here
I_START_RE = re.compile(r"[\W_]*I(?![^\W_])")
COMMA_END_RE = re.compile(r""",[”’»"'_]*\s*$""")

# "él—. Mañana": a dash right after a word closes a reporting tag, and its stop follows.
TAG_END_RE = re.compile(rf"(?:(?<=\S)[—–])?[{STOP_MARKS}]+\s*")


def get_chunk_quotations(text, limit):
    """Return the (start, end) range of each quotation in a chunk, marks included.

    These are the speech detectors of the script chunker (#611) and of pass 1.
    One chunk can be too short to show which marks its book uses for speech, so
    all of them count here: paired marks, dash lines, and an opening mark that
    never closes. A quotation longer than ``limit`` can be a told story, so the
    quotations inside it count too.
    """
    from dialogue_spans import HORIZONTAL_SPACE, get_other_speech_spans, spoken_spans

    def read(text):
        ranges = []
        for start, end in (*spoken_spans(text, "paired_quotes", strip_edges=False),
                           *get_other_speech_spans(text, "paired_quotes", by_shape=False)):
            start -= 1  # the opening mark, or the space after a dash
            while start > 0 and text[start] in HORIZONTAL_SPACE:
                start -= 1
            tag_end = TAG_END_RE.match(text, start)
            start = tag_end.end() if tag_end else start
            ranges.append((start, min(end + 1, len(text))))
        if "'" in text:
            from pass_quality import get_unambiguous_single_quoted_speech_spans
            ranges += [(opener, closer + 1) for opener, _, _, closer
                       in get_unambiguous_single_quoted_speech_spans(text)]
        return ranges

    ranges, done = read(text), 0
    for start, end in sorted(ranges):
        # A mark that never closes runs to the end of the text. Read that once.
        if end - start > limit and start >= done:
            ranges += [(start + 1 + first, start + 1 + last) for first, last in read(text[start + 1:end])]
            done = end
    return sorted(ranges)


def is_company_name_continued(before, after):
    """Does a name run on from one entry into the next: "Vale Bros." + "And Sons"?

    The sentence splitter decides (Rule 15): it never ends a sentence between a
    company suffix and "And" or "and" (#2546, #2685).
    """
    from qwen_align import split_sentences

    if not (before.endswith(".") and AND_START_RE.match(after)):
        return False
    before = before[-SENTENCE_CUT_LOOKAHEAD:]
    joined = COMPANY_BROTHERS_RE.sub("Corp", before + " " + after[:SENTENCE_CUT_LOOKAHEAD])
    return len(before) not in {end for _start, end in split_sentences(joined, accept_ambiguous_starts=True)}


def get_sentence_chunk_cut(text, limit, accept_terminal_abbreviations=True, quotations=()):
    """Return the last sentence boundary cut at or before ``limit``, or None.

    Reuses the aligner's abbreviation-aware splitter (Rule 15) so chunk
    boundaries land between sentences instead of at the last space (#2465).
    ``accept_terminal_abbreviations=False`` reproduces the #2465 policy for a
    saved layout, before terminal clock marks and company suffixes were
    accepted (#2495); new builds use the default. A sentence end inside one of
    the ``quotations`` does not count (#2491).
    Only a bounded window (``limit`` plus SENTENCE_CUT_LOOKAHEAD) is scanned,
    so chunking a long entry costs the entry's length once across its pieces
    instead of rescanning the shrinking suffix for every piece.

    The cut consumes the whitespace after the current sentence up to ``limit``.
    A sentence that ends before the cap is usable even when its separator run
    continues past it; the next piece then starts inside that run and the
    normal leading-separator normalization removes it. ``None`` means no
    sentence ends within the budget; the caller has to make a bounded word or
    hard cut, because a chunk cannot be unbounded.
    """
    from qwen_align import split_sentences

    cut = None
    for _start, end in split_sentences(
            text[:limit + SENTENCE_CUT_LOOKAHEAD],
            accept_ambiguous_starts=True,
            accept_terminal_abbreviations=accept_terminal_abbreviations):
        if end > limit:
            break
        boundary = end
        while boundary < limit and boundary < len(text) and text[boundary].isspace():
            boundary += 1
        if not any(start < boundary < stop for start, stop in quotations):
            cut = boundary
    return cut


def get_legacy_chunk_cut(text, limit):
    """Return the pre-#2465 chunk cut, for layouts saved before sentence cuts.

    This is the ONE implementation of the old boundary. It is used only by
    ``group_into_chunks(sentence_cuts=False)``, so delivery retry and scope
    changes can reconstruct an exact ``chunks.json`` written by an older build
    (Rule 15 / #2476 F2). New builds never take this path.
    """
    boundaries = list(re.finditer(r"\s+|[.!?。！？]", text[:limit]))
    cut = boundaries[-1].end() if boundaries else limit
    if cut < max(1, limit // 2):
        cut = limit
    return cut


def get_bounded_word_chunk_cut(text, limit):
    """Return a word-edge cut for one sentence that is longer than the budget.

    The existing minimum-size guard is part of the fallback: a word edge under
    half the limit becomes a hard cut. This is not the legacy layout: a stored
    chunk from before #2465 goes through ``get_legacy_chunk_cut`` so its
    punctuation boundaries are reproduced exactly.
    """
    boundaries = list(re.finditer(r"\s+", text[:limit]))
    cut = boundaries[-1].end() if boundaries else limit
    if cut < max(1, limit // 2):
        cut = limit
    return cut


def get_spoken_chunk_cut(text, limit, accept_terminal_abbreviations, quotations):
    """Return a cut that leaves no stop to the next take and no take without a letter.

    The voice model turns a lone "." or "—" into a stray sound. So the marks
    after the cut join the text before it. When they do not fit, or when only
    marks would be left, the cut moves back, so that the last words go with
    them. A run of marks as long as a take cannot be helped.
    """
    budget = limit
    while True:
        cut = get_chunk_cut(text, budget, accept_terminal_abbreviations, quotations)
        end = get_marks_end(text, cut)
        rest = text[end:end + limit]
        if end <= max(cut, limit) and not is_nonverbal_text(rest):
            return end
        end += len(rest) if is_nonverbal_text(rest) else 0
        # Up to the last letter before those marks. Spaces before a quotation can put the cut past the budget.
        budget = next((place for place in range(min(cut, budget) - 1, -1, -1) if text[place].isalnum()), 0)
        if end - budget > limit or is_nonverbal_text(text[:budget]):
            return cut


def is_next_quotation_run_on(text, quotations, edge):
    """Does the first quotation from ``edge`` on continue the sentence of the one before it?"""
    before = (0, 0)
    for start, end in quotations:
        if start >= edge:
            if next(filter(str.isalnum, text[start:end]), "").islower():
                return True
            # `"If I had asked," he said, "I would know."` "I" is always a capital, so the two commas decide.
            return bool(I_START_RE.match(text, start, end) and COMMA_END_RE.search(text[slice(*before)])
                        and COMMA_END_RE.search(text[before[1]:start]))
        before = start, end
    return False


def get_chunk_cut(text, limit, accept_terminal_abbreviations=True, quotations=None):
    """Return where to cut a text that is longer than ``limit``.

    A quotation that fits in one chunk stays whole (#2491): the cut goes to a
    sentence end outside it, or else right before or after it. The exception
    is a sentence that runs on in the next quotation (`"Go. Well," he said,
    "that is all. Go."`). A sentence end inside a quotation then sounds better
    than a cut in the middle of that sentence. ``quotations=None`` reproduces
    the cuts saved before those rules.
    """
    is_former = quotations is None
    quotations = quotations or ()
    near = takewhile(lambda item: item[0] < limit + SENTENCE_CUT_LOOKAHEAD, quotations)
    whole = [(start, end) for start, end in near if end - start <= limit]

    def get_sentence_cut(quotations):
        cut = get_sentence_chunk_cut(text, limit, accept_terminal_abbreviations, quotations)
        if cut is not None and not is_former and is_nonverbal_text(text[:cut]):
            return None
        if cut is not None and cut < MIN_SENTENCE_CHUNK_CHARS <= limit:
            # A tiny leading sentence earns its own chunk only when the next
            # sentence or quotation can then stay intact. If that one is itself
            # over the budget, the tiny piece buys nothing (#F5). At limits
            # this small a sentence cut is already the best available piece.
            if get_sentence_chunk_cut(text[cut:], limit, accept_terminal_abbreviations,
                                      get_later_quotations(quotations, cut)) is None:
                return None
        return cut

    cut = get_sentence_cut(whole)
    if cut is not None:
        return cut
    inner_cut = get_sentence_cut(()) if whole else None
    # When a single sentence exceeds the budget, keep the bounded word split as
    # the last resort; punctuation and clause separators are not boundaries.
    cut = inner_cut or get_bounded_word_chunk_cut(text, limit)
    for start, end in whole:
        if start < cut < end:
            edge = end if is_nonverbal_text(text[:start]) else start
            if edge > limit and text[:start].strip():
                break  # Only spaces before the quotation may pass the limit, because a take drops them.
            if not (inner_cut and is_next_quotation_run_on(text, quotations, edge)):
                return edge
    return cut


def get_later_quotations(quotations, cut):
    """Return the quotations, or the rest of one, in the text after ``cut``."""
    return [(max(0, start - cut), end - cut) for start, end in quotations if end > cut]


def get_chunk_grouping_profiles(script_entries=None):
    """Ordered grouping parameters, current rules first.

    A stored ``chunks.json`` is reconstructed by the first profile that matches
    it. Delivery retry and scope partition share this order, so both recognise
    a layout written before quotations and `Bros.` names were kept together
    (#2491, #2685), before #2465 (``sentence_cuts`` False), a #2465 sentence
    layout before terminal abbreviations were accepted (#2495), the CJK limits
    (#1353) or narration coalescing.

    Given ``script_entries``, profiles that cannot change this script's result
    are dropped. A reduced CJK limit needs a Han or kana letter. Coalescing
    cannot change grouping when the raw spoken flags are all missing or all
    booleans. Retain both coalescing profiles for other legacy flags (#2496).
    """
    cjk_limits_values = (True, False)
    coalesce_values = (True, False)
    if script_entries is not None:
        entries = [entry for entry in script_entries if isinstance(entry, dict)]
        if not any(isinstance(entry.get("text"), str)
                   and not entry["text"].isascii()
                   and any(not char.isascii() and is_han_or_kana_letter(char)
                           for char in entry["text"])
                   for entry in entries):
            cjk_limits_values = (True,)
        # Heading splits can turn True into False. Older non-boolean flags
        # need strict equality, including null versus an absent key.
        if (all("spoken" not in entry for entry in entries)
                or all(type(entry.get("spoken")) is bool for entry in entries)):
            coalesce_values = (True,)
    for sentence_cuts, terminal_abbreviations, keep_together in (
            (True, True, True), (True, True, False), (True, False, False), (False, True, False)):
        for cjk_limits in cjk_limits_values:
            for coalesce_unlocated in coalesce_values:
                yield {"cjk_limits": cjk_limits,
                       "coalesce_unlocated": coalesce_unlocated,
                       "sentence_cuts": sentence_cuts,
                       "terminal_abbreviations": terminal_abbreviations,
                       "keep_together": keep_together}


def get_saved_chunk_layouts(script_entries):
    """Grouping parameters for the layouts that a saved book often has, today's first.

    Publication and the Editor look for the layout of the saved rows among
    these: those of get_sign_readings, today's first, and the one before
    quotations were kept together (#2491). Every grouping takes seconds for a
    long novel, so a layout that cannot differ is left out, and older layouts
    are not tried.
    """
    yield from get_sign_readings([str(entry.get("text") or "") for entry in script_entries])
    yield {"contextual_breaks": False, "keep_together": False}


def get_sign_readings(texts):
    """Grouping parameters for each way to read the signs in ``texts``, today's first.

    The others are the one of #3768, before #3831 and the issues after it, and
    the one before #3768. One that cannot differ from the next is left out.
    """
    readings = [{}]
    if not all(map(is_read_as_in_3768, texts)):
        readings.append({"contextual_breaks": SIGNS_OF_3768})
    if any(map(has_former_scene_break, texts)):
        readings.append({"contextual_breaks": False})
    return readings


def get_chunk_content_key(rows):
    """Ordered chunk text with separators removed, or None if unmeasurable.

    A merge may add a space. A split piece may drop leading ``,;:`` and
    whitespace. These changes leave the same key for every chunk cut with
    the same speech preparation policy.
    """
    if not rows:
        return None
    parts = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return None
        parts.append(CHUNK_CONTENT_SEPARATORS.sub("", row["text"]))
    return "".join(parts)


def find_stored_chunk_grouping(script_entries, chunks, matches):
    """First distinct grouping profile that reconstructs ``chunks``, or None.

    ``matches(groups, chunks)`` applies the caller's authored fields. For each
    speech preparation policy, a different content key rules out all other
    ways of splitting or merging that prepared text (#2496). Layouts with
    scene breaks can still match under a previous preparation policy: before
    #3768, and before #2521.

    Returns ``(profile, groups)`` or ``(None, None)``.
    """
    texts = [str(entry.get("text") or "") for entry in script_entries]
    policies = readings = get_sign_readings(texts)
    if any(map(has_scene_break, texts)):
        policies = [*readings, {"coalesce_scene_breaks": False}]
    for policy in policies:
        # The content key is invariant across chunk cuts for each scene-break
        # policy. An older policy may leave standalone glyphs in the text.
        for index, profile in enumerate(get_chunk_grouping_profiles(script_entries)):
            if index and policy in readings[:-1]:
                break  # No book has older cuts together with a newer reading.
            profile = {**profile, **policy}
            groups = group_into_chunks(script_entries, include_source_indices=True,
                                       **profile)
            if matches(groups, chunks):
                return profile, groups
            if index == 0:
                stored_key = get_chunk_content_key(chunks)
                grouped_key = get_chunk_content_key(groups)
                if (stored_key is not None and grouped_key is not None
                        and stored_key != grouped_key):
                    break
    return None, None


def get_chunk_char_limit(text, base=MAX_CHUNK_CHARS):
    """Return the TTS chunk character limit, reduced for Chinese and Japanese.

    Chinese and Japanese characters take longer to speak than English ones
    (issue #1332), so their chunks must be shorter. Latin, Cyrillic, Hangul
    and letterless text keep the English base limit."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return base
    han_or_kana = sum(1 for ch in letters if is_han_or_kana_letter(ch))
    if han_or_kana * 2 < len(letters):
        return base
    language = "ja" if any(is_kana_letter(ch) for ch in letters) else "zh"
    return max(1, int(base / CJK_SPEECH_RATE_FACTORS[language]))


def group_into_chunks(script_entries, max_chars=MAX_CHUNK_CHARS,
                      review_sink=None, include_source_indices=False, cjk_limits=True,
                      coalesce_unlocated=True, sentence_cuts=True,
                      terminal_abbreviations=True, *, coalesce_scene_breaks=True,
                      keep_together=True, contextual_breaks=True):
    """Group consecutive entries by same speaker into chunks up to max_chars

    cjk_limits=False reproduces grouping from before the Chinese/Japanese
    limits (#1353), so chunks made then can still be recognised.
    coalesce_unlocated=False preserves the older missing/False spoken-context
    boundaries for delivery retry. sentence_cuts=False reproduces the bounded
    word/punctuation cut saved before #2465. terminal_abbreviations=False
    reproduces the #2465 sentence cuts saved before clock marks and company
    suffixes were accepted (#2495). coalesce_scene_breaks=False retains
    layouts saved before #2521. keep_together=False reproduces the cuts inside
    quotations and after `Bros.` saved before #2491 and #2685, and the chunks
    that start with a leftover stop or hold no letter. contextual_breaks=False
    reproduces the breaks at a drawn dash, a closing italic mark and a sign
    before a stop saved before #3768, and SIGNS_OF_3768 those saved before
    #3831. Rebuilds keep the current defaults (see get_chunk_grouping_profiles
    for the recognition order).
    """
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    literal_policy = ensure_literal_narration(script_entries)
    if include_source_indices:
        script_entries = [{**entry, "_source_entry_indices": [index]}
                          for index, entry in enumerate(script_entries)]
    script_entries = get_speakable_entries(script_entries,
                                           review_sink=review_sink,
                                           coalesce_scene_breaks=coalesce_scene_breaks,
                                           contextual_breaks=contextual_breaks)
    if not script_entries:
        return []

    chunks = []
    current_speaker = get_speaker(script_entries[0])
    current_text = script_entries[0].get("text", "")
    current_instruct = script_entries[0].get("instruct", "")
    current_pause_after = script_entries[0].get("pause_after")
    current_indices = script_entries[0].get("_source_entry_indices") if include_source_indices else None
    current_context = get_chunk_context(script_entries[0])

    for entry in script_entries[1:]:
        speaker = get_speaker(entry)
        text = entry.get("text", "")
        instruct = entry.get("instruct", "")
        narrator_context = get_chunk_context(entry)

        # Don't merge structural text (titles, chapter headings, dedications),
        # and never merge past a pending pause: pause_after belongs to the
        # boundary after current_text, so absorbing the next entry moves that
        # silence to the end of the combined text. A scene break inside a
        # paragraph then played its pause after both sentences instead of
        # between them, which is not audible as a break at all.
        if (speaker == current_speaker and instruct == current_instruct
                and is_same_chunk_context(narrator_context, current_context,
                                          coalesce_unlocated=coalesce_unlocated)
                and current_pause_after is None
                and not _is_structural_text(current_text)
                and not _is_structural_text(text)):
            combined = current_text + ("" if JOINS_WITHOUT_SPACE.match(text) else " ") + text
            if (len(combined) <= (get_chunk_char_limit(combined, max_chars) if cjk_limits else max_chars)
                    # The cut below then finds a sentence end outside the name.
                    or keep_together and is_company_name_continued(current_text, text)):
                current_text = combined
                if include_source_indices:
                    current_indices = sorted(set(current_indices + entry["_source_entry_indices"]))
                # Last merged entry's pause_after wins
                current_pause_after = entry.get("pause_after", current_pause_after)
            else:
                chunks.append(_make_chunk(current_speaker, current_text, current_instruct, current_pause_after, current_indices, current_context))
                current_text = text
                current_indices = entry["_source_entry_indices"] if include_source_indices else None
                current_instruct = instruct
                current_pause_after = entry.get("pause_after")
                current_context = narrator_context
        else:
            chunks.append(_make_chunk(current_speaker, current_text, current_instruct, current_pause_after, current_indices, current_context))
            current_speaker = speaker
            current_indices = entry["_source_entry_indices"] if include_source_indices else None
            current_text = text
            current_instruct = instruct
            current_pause_after = entry.get("pause_after")
            current_context = narrator_context

    # Don't forget the last chunk
    chunks.append(_make_chunk(current_speaker, current_text, current_instruct, current_pause_after, current_indices, current_context))

    bounded = []
    for chunk in chunks:
        remaining = chunk["text"]
        limit = get_chunk_char_limit(chunk["text"], max_chars) if cjk_limits else max_chars
        quotations, readable = None, remaining
        if sentence_cuts and keep_together and len(remaining) > limit:
            quotations = get_chunk_quotations(remaining, limit)
            readable = COMPANY_BROTHERS_RE.sub("Corp", remaining)
        while len(remaining) > limit:
            if quotations is not None:
                cut = get_spoken_chunk_cut(readable, limit, terminal_abbreviations, quotations)
            elif sentence_cuts:
                cut = get_chunk_cut(readable, limit, terminal_abbreviations)
            else:
                cut = get_legacy_chunk_cut(remaining, limit)
            piece = {**chunk, "text": remaining[:cut]}
            piece.pop("pause_after", None)
            bounded.append(piece)
            chunk = {**chunk, "_chapter_start": False}
            remaining, readable = remaining[cut:], readable[cut:]
            quotations = quotations and get_later_quotations(quotations, cut)
        bounded.append({**chunk, "text": remaining})
    normalized = []
    for chunk in bounded:
        chunk = {**chunk, "text": get_tts_chunk_text(chunk["text"])}
        chunk["chapter_origin"] = {"is_heading": chunk.pop("_chapter_start", False),
                                   "text_sha256": get_chapter_text_digest(chunk["text"])}
        normalized.append(chunk)
    return bind_literal_chunks(normalized, literal_policy)

logger = logging.getLogger(__name__)

# Explicit, because pydub/ffmpeg's unspecified default for 24 kHz mono is
# 32 kbps (measured with ffprobe on 2026-09-11): every voiceline and the merged
# audiobook were written at a rate that audibly degrades speech. 128 kbps is
# transparent for mono speech at this sample rate and what listeners expect.
MP3_BITRATE = "128k"


def _load_audio_segment(path, **kwargs):
    """Load audio with an explicitly owned input handle.

    pydub 0.25 leaves the handle it opens for WAV input open on an early
    return path; keeping ownership here makes the lifetime explicit.
    """
    with open(path, "rb") as source:
        return AudioSegment.from_file(source, **kwargs)


def _get_legacy_export_audio(segments, speakers, pause_ms, same_speaker_pause_ms,
                             pause_overrides, cancel_check):
    # Refuse an unmeasurable or oversized plan before copying trimmed sources
    # or assembling the whole book. Trimming can only reduce the frame count,
    # so the untrimmed plan is a safe upper bound; the exact plan is checked
    # again after trimming.
    upper = get_combined_source_plan(segments, speakers, pause_ms,
        same_speaker_pause_ms, pause_overrides, cancel_check)
    if upper is None:
        raise ValueError(
            'Legacy export contains a source with no independent PCM frame plan; '
            'convert it to ordinary PCM or split the export.')
    ensure_legacy_pcm_allowed(upper)
    trimmed = save_trimmed_pcm_sources(segments, cancel_check, None)
    pcm_plan = get_combined_source_plan(trimmed, speakers, pause_ms,
        same_speaker_pause_ms, pause_overrides, cancel_check)
    if pcm_plan is None:
        raise ValueError(
            'Legacy export contains a source with no independent PCM frame plan; '
            'convert it to ordinary PCM or split the export.')
    ensure_legacy_pcm_allowed(pcm_plan)
    audio = combine_audio_with_pauses(segments, speakers, pause_ms,
        same_speaker_pause_ms, pause_overrides, cancel_check=cancel_check)
    if (pcm_plan is None or get_pcm_shape(audio) != ((pcm_plan['channels'],
            pcm_plan['frame_rate'], pcm_plan['sample_width']), pcm_plan['frames'])):
        raise ValueError('Legacy assembled PCM disagrees with its source-frame plan.')
    return audio, pcm_plan


def _export_audio_segment(segment, path, format_name, cancel_check=None, workspace=None, **kwargs):
    """Export audio with an explicitly owned output handle."""
    from audio_export import export_audio_segment, is_easy_wav_export
    if workspace is not None:
        from audio_export import _RAW_EXPORT_AUDIO_SEGMENT
        from synthesis_workspace import SynthesisWorkspaceUnavailable
        if export_audio_segment is not _RAW_EXPORT_AUDIO_SEGMENT:
            raise SynthesisWorkspaceUnavailable('Encoding writer changed after workspace admission')
    if (workspace is not None or cancel_check is not None or kwargs.get("mastering") is not None
            or kwargs.get("quality_plan") is not None or not is_easy_wav_export(format_name, kwargs)):
        if workspace is not None:
            return export_audio_segment(segment, path, format_name, cancel_check, workspace=workspace, **kwargs)
        return export_audio_segment(segment, path, format_name, cancel_check, **kwargs)
    with open(path, "wb+") as target:
        segment.export(target, format=format_name, **kwargs)


def get_synthesis_added_silence_seconds(chunk, prepared_text_sha256):
    """Exact silence this chunk's own window join added, or zero for other text."""
    receipt = chunk.get("_synthesis_receipt") if isinstance(chunk, dict) else None
    if not isinstance(receipt, dict) or receipt.get("prepared_text_sha256") != prepared_text_sha256:
        return 0.0
    from synthesis_audio import get_added_silence_seconds
    return get_added_silence_seconds(receipt)


def _can_register_chunk_encoding(manager, *, exporter=None):
    from audio_export import export_audio_segment, _RAW_EXPORT_AUDIO_SEGMENT
    from audio_validation import publish_audio_output as current_publisher, _RAW_PUBLISH_AUDIO_OUTPUT
    from synthesis_workspace import encoding_checks_are_current
    return (type(manager) is ProjectManager
            and getattr(manager._export_chunk_audio if exporter is None else exporter,
                        '__func__', None) is _RAW_CHUNK_EXPORT
            and getattr(manager._update_chunk_fields_by_uid, '__func__', None) is _RAW_CHUNK_UPDATE
            and getattr(manager.get_chunk_audio_path, '__func__', None) is _RAW_CHUNK_PATH
            and validate_generated_audio is _RAW_CHUNK_VALIDATE
            and (_load_audio_segment, _export_audio_segment, publish_audio_output) == _RAW_CHUNK_CODEC_HELPERS
            and publish_audio_output is current_publisher is _RAW_PUBLISH_AUDIO_OUTPUT
            and encoding_checks_are_current()
            and export_audio_segment is _RAW_EXPORT_AUDIO_SEGMENT)
CHAPTER_EXPORT_DIR = "chapter_exports"


def _reclaim_export_staging(root_dir):
    """Reclaim abandoned export staging and surface removal failures."""
    result = reclaim_export_staging((root_dir, os.path.join(root_dir, CHAPTER_EXPORT_DIR),
                                     os.path.join(root_dir, 'voicelines')))
    for error in result['errors']:
        logging.getLogger('AlexandriaUI').warning('Export staging recovery failed (%s diagnostic chars)', len(error))
    return result
DEFAULT_CHAPTER_TEMPLATE = "{chapter_number} - {chapter_name}"
CHAPTER_TEMPLATE_FIELDS = ("chapter_number", "chapter_name", "book_name",
                           "series_name", "volume_number")


def get_playback_pause_plan(chunks, pause_ms=DEFAULT_PAUSE_MS,
                           same_speaker_pause_ms=SAME_SPEAKER_PAUSE_MS, has_audio=None):
    """Resolve each playable row's gap to the next playable row for preview.

    Uses the export pause helper, so overrides (including zero) and the
    same/different-speaker defaults cannot drift from the rendered timeline.
    Rows without audio are skipped as export skips them: `has_audio` is the
    Project's own check (missing path, escaping path or missing file), so the
    gap after a row is measured to the same next row export joins it to. A file
    that exists but cannot be decoded is only discovered during playback or
    export. The preview's trim plan excludes those rows and recomputes a gap
    from the last actually played row through `/api/chunks/playback_gap`; this
    plan supplies the no-skip fast path. The last planned row has no following
    gap. The plan is pause policy: the browser applies the trim plan's edge
    bounds, so the audible gap is between trimmed clips, but this remains
    timing parity rather than sample-accurate acoustic parity.
    """
    has_audio = has_audio or (lambda chunk: bool(chunk.get('audio_path')))
    playable = [index for index, chunk in enumerate(chunks)
                if type(chunk.get('id')) is int and has_audio(chunk)]
    plan = {}
    for position, index in enumerate(playable[:-1]):
        current = chunks[index]
        following = chunks[playable[position + 1]]
        plan[current['id']] = get_pause_duration_ms(
            current, following, pause_ms, same_speaker_pause_ms)
    return plan


def get_playback_trim_plan(chunks, audio_provider, has_audio=None):
    """Resolve each decodable playable row's canonical edge-trim bounds.

    The plan is computed once for a sequence; callers must not poll this from
    status endpoints. audio_provider is the Project's owned loader, so missing,
    escaping or undecodable files are excluded rather than guessed.
    """
    has_audio = has_audio or (lambda chunk: bool(chunk.get('audio_path')))
    trims = {}
    for chunk in chunks:
        chunk_id = chunk.get('id')
        if type(chunk_id) is not int or not has_audio(chunk):
            continue
        segment = audio_provider(chunk)
        if segment is None:
            continue
        start_ms, end_ms = get_trim_bounds_ms(segment)
        if end_ms > start_ms:
            trims[chunk_id] = (start_ms, end_ms)
        del segment
    return trims


def get_chapter_export_rows(manifest):
    """Return a usable whole chapter row set, or an empty set for old/corrupt data."""
    if not isinstance(manifest, dict):
        return []
    rows = manifest.get("chapters", [])
    if not isinstance(rows, list):
        return []
    indices = set()
    for row in rows:
        if not isinstance(row, dict):
            return []
        index = row.get("index")
        filename = row.get("file")
        if (type(index) is not int or index < 0 or index in indices
                or not isinstance(filename, str) or not filename):
            return []
        indices.add(index)
    return list(rows)


def build_chapter_filename(template, number, title, ext, padding=2, book_name="",
                           series_name="", volume_number=""):
    """One chapter's filename from a template such as
    "{chapter_number} - {chapter_name}". Unknown fields are left as text rather
    than raising, the number is zero-padded to `padding` digits, and the
    result goes through secure_filename so a chapter called "Part 1/2: ?!"
    cannot escape the export directory or fail on the filesystem. The
    extension is added here, never by the template."""
    if not isinstance(ext, str) or not re.fullmatch(r"[A-Za-z0-9]+", ext):
        raise ValueError("Invalid chapter filename extension")
    values = {"chapter_number": str(number).zfill(max(int(padding or 0), 0)),
              "chapter_name": (title or "").strip() or f"chapter {number}",
              "book_name": book_name or "", "series_name": series_name or "",
              "volume_number": str(volume_number or "")}
    name = template or DEFAULT_CHAPTER_TEMPLATE
    # Substitute in one pass over the template only. A later pass over the
    # accumulated string would re-expand tokens inside inserted titles/names
    # (e.g. a chapter called "The {book_name} War" becoming "The Dune War").
    # The callback keeps inserted values literal, including backslashes.
    token_pattern = r"\{(" + "|".join(re.escape(field) for field in values) + r")\}"
    name = re.sub(token_pattern, lambda match: values[match.group(1)], name)
    name = secure_filename(re.sub(r"\s+", " ", name).strip(" ._-")) or f"chapter_{number}"
    return f"{name}.{ext}"


def build_chapter_filenames(groups, template, ext, padding=2, book_name="",
                            series_name="", volume_number="", numbers=None):
    """Build one unique filename per chapter group with aligned chapter numbers.

    A custom template may omit ``{chapter_number}``, and chapter titles may
    repeat. Writing both groups to one path silently replaces the earlier
    chapter, so uniqueness is an export precondition rather than a best-effort
    cleanup after audio has already been rendered.
    """
    if numbers is None:
        numbers = range(1, len(groups) + 1)
    else:
        numbers = list(numbers)
        groups = list(groups)
        if len(numbers) != len(groups):
            raise ValueError("Chapter groups and numbers must have the same length.")
    filenames = [build_chapter_filename(
        template, number, title, ext, padding=padding,
        book_name=book_name, series_name=series_name,
        volume_number=volume_number)
        for number, (title, _, _) in zip(numbers, groups)]
    seen, duplicates = set(), set()
    for name in filenames:
        key = name.casefold()
        if key in seen:
            duplicates.add(name)
        seen.add(key)
    duplicates = sorted(duplicates)
    if duplicates:
        raise ValueError(
            "Chapter template produces duplicate filenames: "
            + ", ".join(duplicates)
            + ". Include {chapter_number} to make each chapter unique.")
    return filenames


def _loading_progress(progress_callback):
    """Adapt a message-taking progress callback to the loader's (done, total)."""
    if not progress_callback:
        return None
    return lambda done, total: progress_callback(f"Loading audio {done}/{total}")

class ProjectManager:
    def __init__(self, root_dir, *, create_audio_dir=True):
        self.root_dir = root_dir
        self.script_path = os.path.join(root_dir, "annotated_script.json")
        self.chunks_path = os.path.join(root_dir, "chunks.json")
        self.voicelines_dir = os.path.join(root_dir, "voicelines")
        self.voice_config_path = os.path.join(root_dir, "voice_config.json")
        # config.json placement must match app.py's get_app_config_path exactly:
        # legacy app/config.json when the data dir is the repo root, else
        # <data_dir>/config.json. root_dir here IS the data dir (ProjectManager is
        # constructed with DATA_DIR), so resolve against this file's own repo
        # root/app dir — NOT root_dir/app, which points at <data_dir>/app and
        # silently misses the config when ALEXANDRIA_DATA_DIR relocates data.
        _app_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_path = get_app_config_path(root_dir, os.path.dirname(_app_dir), _app_dir)

        # Ensure voicelines dir exists
        if create_audio_dir:
            os.makedirs(self.voicelines_dir, exist_ok=True)

        self.engine = None
        self._engine_lock = threading.Lock()
        self._chunks_lock = threading.Lock()  # Thread-safe chunks.json writes
        self._uids_backfilled = False  # see _read_chunks
        self._uids_file_version = None
        self._uids_content_sha256 = None
        self._status_journal = None
        self._active_journal_identity = None
        self._config_cache = None
        self._config_mtime = None
        self._config_lock = threading.Lock()
        self._literal_policy_lock = threading.Lock()
        self._literal_script_version = None
        self._literal_script_policy = None

    def invalidate_config_cache(self):
        """Force the next config read to reload config.json from disk."""
        with self._config_lock:
            self._config_cache = None
            self._config_mtime = None

    def reset_engine(self):
        """Invalidate settings and the cached engine after pending construction."""
        with self._engine_lock:
            self.invalidate_config_cache()
            if self.engine is not None:
                close = getattr(self.engine, "close_external", None)
                if callable(close):
                    close()
            self.engine = None

    def _read_config(self):
        """Load config.json, caching by mtime to avoid repeated disk reads/parses
        across hot-path calls (get_engine, _load_tts_config, ...)."""
        with self._config_lock:
            try:
                mtime = os.path.getmtime(self.config_path)
            except OSError:
                mtime = None
            if self._config_cache is None or mtime != self._config_mtime:
                self._config_cache = load_app_config(self.config_path)
                self._config_mtime = mtime
            return self._config_cache

    def get_model_residency(self):
        """Read only the retained engine; never construct it for diagnostics."""
        if not self._engine_lock.acquire(blocking=False):
            return {"state": "busy", "active_leases": None, "residents": None}
        try:
            if self.engine is None:
                return {"state": "not_initialized", "active_leases": 0, "residents": []}
            return {**self.engine.get_model_residency(), "mode": self.engine.mode,
                    "configured_device": self.engine._device}
        finally:
            self._engine_lock.release()

    def ensure_idle_local_models_released(self):
        """Release the current engine only while its identity is stable."""
        if not self._engine_lock.acquire(blocking=False):
            return False
        try:
            return self.engine is None or self.engine.ensure_idle_local_models_released()
        finally:
            self._engine_lock.release()

    def get_engine(self):
        with self._engine_lock:
            if self.engine:
                return self.engine

            config = self._read_config()

            try:
                self.engine = TTSEngine(config)
                print(f"TTS engine initialized (mode={self.engine.mode})")
                return self.engine
            except Exception as e:
                print(f"Failed to initialize TTS engine: {type(e).__name__}")
                return None

    def _load_tts_config(self):
        """Load TTS config section from config.json for pause defaults."""
        return self._read_config().get("tts", {})

    def load_chunks(self):
        """Load chunks from disk, regenerating if missing or corrupted.
        
        Uses _chunks_lock to prevent race conditions with concurrent saves.
        """
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            return self._read_chunks()

    def get_saved_chunks(self):
        """Read existing rows strictly; never regenerate, backfill or repair."""
        with self._chunks_lock, file_lock(self.chunks_path):
            return self._get_saved_chunks_locked()

    def read_saved_chunk_rows(self):
        """Read snapshot/journal rows verbatim; never regenerate, backfill or repair.

        Unlike get_saved_chunks this does not enforce Editor's identity
        validation, so legacy rows a loader would repair are still readable.
        Its contract is only to refuse an unreadable or torn saved book.
        """
        with self._chunks_lock, file_lock(self.chunks_path):
            return self._get_saved_chunk_rows_locked()

    def _get_saved_chunks_locked(self):
        """Caller holds the existing thread and kernel chunk locks."""
        chunks = self._get_saved_chunk_rows_locked()
        uids, ids = set(), set()
        for row in chunks:
            uid, number = row.get("uid"), row.get("id")
            if (not isinstance(uid, str) or not uid or len(uid) > 128 or uid in uids
                    or type(number) is not int or number < 0 or number in ids
                    or not isinstance(row.get("text", ""), str)
                    or not isinstance(row.get("speaker", "NARRATOR"), str)):
                raise ValueError("Saved chunk identity or text needs repair in Editor before preview")
            uids.add(uid)
            ids.add(number)
        return chunks

    def _get_saved_chunk_rows_locked(self):
        """Read snapshot/journal objects without requiring legacy UID migration.

        Both artifacts go through the shared confined, nonblocking seam, so a
        FIFO or alias is refused promptly without creating a lock or replacing
        the file. Only a genuinely absent pair may be initialized; a retained
        journal without its snapshot is an actionable conflict, not absence.
        """
        journal_path = get_chunk_status_journal_path(self.chunks_path)
        snapshot_bytes = capture_chunk_state_file(self.chunks_path, what="snapshot")
        journal_bytes = capture_chunk_state_file(journal_path, what="journal")
        if journal_bytes is not None:
            if snapshot_bytes is None:
                raise ValueError(
                    "Chunk status snapshot is missing while its journal is retained")
            chunks = self._get_status_journal_locked().get_rows_from_bytes(
                snapshot_bytes, journal_bytes)
        elif snapshot_bytes is None:
            raise FileNotFoundError(self.chunks_path)
        else:
            chunks = _decode_json(snapshot_bytes, "snapshot")
            _ensure_supported_depth(chunks, "snapshot")
        if not isinstance(chunks, list) or any(not isinstance(row, dict) for row in chunks):
            raise ValueError("Saved chunks must be an array of objects; open Editor to repair them")
        get_retained_book_bytes(chunks)
        return chunks

    def get_pronunciation_preview_settings(self):
        """Read active or configured settings without constructing a TTS engine."""
        with self._engine_lock:
            if self.engine is not None:
                read = getattr(self.engine, "get_model_settings", None)
                if callable(read):
                    return {"settings": read(), "source": "active"}
                return {"settings": {}, "source": "unknown"}
        return {"settings": get_tts_model_settings(self._read_config()), "source": "configured"}

    def _apply_pronunciation_settings_invalidation_locked(self, before, after):
        """Fence changed scoped words before publishing settings; retain audio files."""
        chunks = self._get_saved_chunks_locked()
        voices = resolve_timeline_anchors(self.get_voice_config_for_update(), chunks)
        updated, changed = list(chunks), []
        with ensure_pronunciation_snapshot():
            for index, chunk in enumerate(chunks):
                if not is_pronunciation_settings_dependent(chunk):
                    continue
                old = get_occurrence_speech_projection(chunk, index, voices, before)
                new = get_occurrence_speech_projection(chunk, index, voices, after)
                if old["text"] != new["text"]:
                    updated[index] = {**chunk, "status": "pending", "audio_path": None,
                                      "error": None, "drift": None, "outlier": None, "voice_revision": uuid.uuid4().hex}
                    changed.append(chunk["uid"])
        if changed:
            self._save_chunks_locked(updated, uids_backfilled=True)
        return changed

    def _get_chunks_file_version(self):
        """Identify the file whose rows have already received stable UIDs."""
        return get_chunk_state_file_version(self.chunks_path)

    def _save_chunks_locked(self, chunks, uids_backfilled=False, *, retained_update_uid=None,
                            before_replace=None):
        """Publish rows and retain UID validation only for known-valid writes.

        ``before_replace`` runs at the durable-commit boundary (after staging
        and fsync, before the snapshot rename) so a caller can refuse a write
        whose exact claim or cancellation changed while preparing it (R2/R5).
        """
        chunks = [ChunkStatusJournal.get_row_for_save(row) for row in chunks]
        if (os.path.lexists(os.path.join(self.root_dir, TAKE_HISTORY_POLICY))
                or any(row.get(RETAINED_TAKE_KEY) is not None for row in chunks)):
            previous = (self._get_saved_chunk_rows_locked()
                        if get_chunk_state_file_version(self.chunks_path) is not None else [])
            preserve_retained_takes(self.root_dir, previous, chunks, updated_uid=retained_update_uid)
        written_bytes = None
        def save_snapshot(rows):
            nonlocal written_bytes
            options = {'return_written_bytes': True} if uids_backfilled and sys.platform == 'win32' else {}
            written_bytes = atomic_json_write(rows, self.chunks_path, **options,
                allow_nonatomic_fallback=False, before_replace=before_replace)
        if get_chunk_state_file_version(get_chunk_status_journal_path(self.chunks_path)) is not None:
            self._get_status_journal_locked().save_compacted(chunks, save_snapshot=save_snapshot,
                                                            before_replace=before_replace)
            self._status_journal = None
        else:
            save_snapshot(chunks)
        try:
            version = self._get_chunks_file_version() if uids_backfilled else None
        except ValueError:
            # Publication succeeded. A failed cache probe only invalidates the cache.
            version = None
        self._uids_file_version = version
        self._uids_backfilled = version is not None
        # Bind only our validated staged bytes. A destination reread could
        # attest an external edit that arrived immediately after publication.
        self._uids_content_sha256 = hashlib.sha256(written_bytes).digest() if written_bytes is not None else None

    def _read_chunks_snapshot(self):
        """-> (bytes, (dev, ino)) of chunks.json read through one descriptor,
        or (None, None) when it is missing."""
        flags = (os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0)
                 | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
        try:
            descriptor = os.open(self.chunks_path, flags)
        except FileNotFoundError:
            if get_chunk_state_file_version(self.chunks_path) is None:
                return None, None
            raise ValueError("Saved chunks file disappeared while opening; saved progress was preserved")
        except OSError as error:
            raise ValueError("Saved chunks file is unreadable; it was preserved") from error
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Saved chunks file is not a regular file; it was preserved")
            with os.fdopen(os.dup(descriptor), 'rb') as stream:
                return stream.read(), (info.st_dev, info.st_ino)
        except OSError:
            raise ValueError("Saved chunks file is unreadable; it was preserved")
        finally:
            os.close(descriptor)

    @staticmethod
    def _parse_chunks_snapshot(raw):
        """safe_load_json's tolerance, on bytes already read: None when absent
        or corrupt."""
        if raw is None:
            return None
        try:
            value = loads_bounded(raw.decode('utf-8'), max_depth=SCRIPT_MAX_JSON_DEPTH)
        except (JSONDepthError, RecursionError) as error:
            # Decoder-time overflow is the same controlled conflict as the
            # post-decode depth guard, not corruption to back up or replace.
            raise JSONDepthError("Chunk status snapshot is too deeply nested") from error
        except (UnicodeDecodeError, ValueError) as error:
            logger.warning("Corrupted/unreadable JSON at %s, using default: %s", "chunks.json", error)
            return None
        # A well-formed but over-nested standalone snapshot is a controlled
        # conflict, not corruption: never back it up or regenerate over it.
        _ensure_supported_depth(value, "snapshot")
        return value

    def _read_chunks(self):
        """Read chunks.json, regenerating from script if missing or corrupted.

        Internal method - callers must hold _chunks_lock. Always returns a
        list (possibly empty), never None. A book switch's placeholder at
        either name (#1660) is refused rather than parsed, renamed aside as
        corrupt, or regenerated over: the switch owns that name.
        """
        from book_placeholder import (BookSwitchPlaceholderError, is_book_placeholder,
                                      is_book_placeholder_bytes)
        switching = "A book switch is in progress; chunks are not available yet"
        journal_path = get_chunk_status_journal_path(self.chunks_path)
        if get_chunk_state_file_version(journal_path) is not None:
            if is_book_placeholder(journal_path):
                raise BookSwitchPlaceholderError(switching)
            return self._get_status_journal_locked().get_rows()
        file_version = self._get_chunks_file_version()
        raw, read_identity = self._read_chunks_snapshot()
        if raw is not None and is_book_placeholder_bytes(raw):
            raise BookSwitchPlaceholderError(switching)
        if (raw is None) != (file_version is None):
            raise ValueError("Saved chunks changed while reading. Retry.")
        content_sha256 = hashlib.sha256(raw).digest() if raw is not None and sys.platform == 'win32' else None
        chunks = self._parse_chunks_snapshot(raw)
        if not isinstance(chunks, list) or not all(isinstance(c, dict) for c in chunks):
            chunks = None
        if chunks is not None:
            get_retained_book_bytes(chunks)
            # Retain the backfill cache across ordinary status writes, but
            # revalidate a replaced saved book or an externally edited file.
            if (not self._uids_backfilled
                    or file_version != self._uids_file_version
                    or content_sha256 != self._uids_content_sha256
                    or file_version != self._get_chunks_file_version()):
                changed = False
                for chunk in chunks:
                    if not chunk.get("uid"):
                        chunk["uid"] = _new_chunk_uid()
                        changed = True
                if changed:
                    self._save_chunks_locked(chunks, uids_backfilled=True)
                else:
                    after_version = self._get_chunks_file_version()
                    self._uids_backfilled = after_version is not None and file_version == after_version
                    self._uids_file_version = (after_version
                                               if self._uids_backfilled else None)
                    self._uids_content_sha256 = content_sha256 if self._uids_backfilled else None
            return chunks
        if raw is not None:
            # Back the corrupted file up rather than deleting it - regenerating
            # resets every chunk to pending/no-audio, so keep a copy in case the
            # user's generation progress can be salvaged from it. Decide from
            # the bytes actually read, not from a presence probe that would
            # hide a post-read stat failure as absence and regenerate silently.
            if is_book_placeholder(self.chunks_path):
                raise BookSwitchPlaceholderError(switching)
            current = get_chunk_state_file_version(self.chunks_path)
            if current is None or current[:2] != read_identity:
                raise ValueError("chunks.json changed while it was being read; "
                                 "nothing was renamed. Retry.")
            backup = self.chunks_path + ".corrupt"
            suffix = 0
            while True:
                try:
                    os.lstat(backup)
                except FileNotFoundError:
                    break
                suffix += 1
                backup = self.chunks_path + f".corrupt.{suffix}"
            logger.warning("chunks.json is corrupted; backing it up to %s and regenerating.", get_safe_file_name(backup))
            try:
                os.replace(self.chunks_path, backup)
            except OSError as error:
                raise OSError(
                    f"Cannot preserve corrupted chunks at {self.chunks_path} "
                    f"in {backup}; refusing regeneration. Preserve the original "
                    "file and resolve the backup failure before retrying."
                ) from error

        chunks = self._build_initial_chunks()
        if chunks is not None:
            self._save_chunks_locked(chunks, uids_backfilled=True)
        return chunks if chunks is not None else []

    def _build_initial_chunks(self):
        """Prepare initial rows without publishing them."""
        if os.path.exists(self.script_path):
            try:
                script = load_bounded(self.script_path, max_depth=SCRIPT_MAX_JSON_DEPTH, encoding="utf-8")
                if not isinstance(script, list) or not all(isinstance(entry, dict) for entry in script):
                    raise ValueError("expected an array of objects")
            except (JSONDepthError, RecursionError):
                raise
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"annotated_script.json is also corrupted ({e}). Starting with empty chunks.")
                return None

            review = []
            chunks = group_into_chunks(script, review_sink=review)
            log_review_characters(review)

            # Initialize chunk status
            for i, chunk in enumerate(chunks):
                chunk["id"] = i
                chunk["uid"] = _new_chunk_uid()
                chunk["status"] = "pending"  # pending, generating, done, error
                chunk["audio_path"] = None

            return chunks

        return None

    def _get_status_journal_locked(self):
        try:
            state = load_bounded(os.path.join(self.root_dir, "state.json"),
                                 max_depth=STATE_MAX_JSON_DEPTH, encoding="utf-8")
        except FileNotFoundError:
            state = {}
        if not isinstance(state, dict):
            raise ValueError("Invalid book identity for chunk status journal")
        identity = {key: state.get(key) for key in ("active_book_id", "book_generation")}
        if self._active_journal_identity is not None and identity != self._active_journal_identity:
            raise ValueError(GENERATION_INPUTS_CHANGED)
        if self._status_journal is None or self._status_journal.book_identity != identity:
            self._status_journal = ChunkStatusJournal(self.chunks_path, identity)
        return self._status_journal

    def _resolve_alias(self, speaker, voice_config):
        """Use the same alias dispatch as single and ensemble generation."""
        return get_resolved_speaker(speaker, voice_config)

    def get_chunk_voice_inputs(self, voices, chunk, index):
        """Read the effective TTS inputs, including aliases and ensemble members."""
        return get_chunk_voice_inputs(voices, chunk, index, resolve_alias=self._resolve_alias)

    def _apply_voice_timeline_audio_invalidation_locked(self, before, after, *,
                                                        chunks=None, uids_added=False):
        """Caller holds chunk locks through the subsequent voice-config write.

        Invalidate before publishing voices: an interrupted save can require
        extra regeneration, but cannot leave changed voices with current audio.
        """
        if chunks is None:
            if get_chunk_state_file_version(self.chunks_path) is None:
                return []
            chunks = self._read_chunks()
        uid_index = build_uid_index(chunks)
        before_resolved = resolve_timeline_anchors(before, uid_index=uid_index)
        after_resolved = resolve_timeline_anchors(after, uid_index=uid_index)
        changed = []
        for index, chunk in enumerate(chunks):
            proposed = self.get_chunk_voice_inputs(after_resolved, chunk, index)
            try:
                previous = self.get_chunk_voice_inputs(before_resolved, chunk, index)
            except VoiceAliasResolutionError:
                changed.append(index)
                continue
            if previous != proposed:
                changed.append(index)
        updated = copy.deepcopy(chunks)
        for index in changed:
            updated[index].update(status="pending", audio_path=None, error=None, drift=None, outlier=None,
                                  voice_revision=uuid.uuid4().hex)
        if changed or uids_added:
            for row in updated:
                if not row.get("uid"):
                    row["uid"] = _new_chunk_uid()
            self._save_chunks_locked(updated, uids_backfilled=True)
        return [updated[index]["uid"] for index in changed]

    def save_chunks(self, chunks, *, before_replace=None):
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            self._save_chunks_locked(chunks, before_replace=before_replace)

    def _modify_chunk(self, index, mutator):
        """Atomically apply `mutator(chunk)` to a single chunk (thread-safe read-modify-write).

        Unlike load_chunks() + modify + save_chunks(), this holds the lock for the
        entire read-modify-write cycle, preventing concurrent threads from
        overwriting each other's updates.
        """
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            chunks = self._read_chunks()
            if not (0 <= index < len(chunks)):
                return None
            chunk = chunks[index]
            mutator(chunk)
            self._save_chunks_locked(chunks, uids_backfilled=bool(chunk.get("uid")))
            return ChunkStatusJournal.get_row_for_save(chunk)

    def _get_structure_edit_rows_locked(self, index, expected_uid):
        try:
            chunks = self._get_saved_chunk_rows_locked()
        except FileNotFoundError:
            chunks = self._build_initial_chunks() if expected_uid is None else None
        chunks = chunks or []
        if expected_uid is not None and (
                not 0 <= index < len(chunks) or chunks[index].get("uid") != expected_uid):
            raise ValueError("Editor row changed; reload before saving")
        return chunks

    def insert_chunk(self, after_index, *, expected_uid=None):
        """Insert an empty chunk after the given index. Returns the new chunk list."""
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            chunks = self._get_structure_edit_rows_locked(after_index, expected_uid)
            if not (0 <= after_index < len(chunks)):
                return None
            voices = self.get_voice_config_for_update()
            before = chunks.copy()

            # Copy speaker from the row we're splitting from
            source = chunks[after_index]
            new_chunk = {
                "id": after_index + 1,
                "uid": _new_chunk_uid(),
                "speaker": source.get("speaker", "NARRATOR"),
                "text": "",
                "instruct": "",
                "status": "pending",
                "audio_path": None
            }
            chunks.insert(after_index + 1, new_chunk)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i
                if not chunk.get("uid"):
                    chunk["uid"] = _new_chunk_uid()

            self._invalidate_reindexed_audio_locked(before, chunks, voices)
            self._save_chunks_locked(chunks, uids_backfilled=True)
            return chunks

    def delete_chunk(self, index, *, expected_uid=None, include_before_revision=False):
        """Delete a chunk at the given index. Returns (deleted_chunk, updated_chunks) or None."""
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            chunks = self._get_structure_edit_rows_locked(index, expected_uid)
            if not (0 <= index < len(chunks)):
                return None
            if len(chunks) <= 1:
                return None  # don't allow deleting the last chunk
            saved_voices = self.get_voice_config_for_update()
            if include_before_revision:
                from editor_poll_snapshot import get_snapshot_digest
                before_revision = get_snapshot_digest(chunks)
            before = chunks.copy()

            voices = resolve_timeline_anchors(saved_voices, before)
            deleted = chunks.pop(index)
            if not deleted.get("uid"):
                deleted["uid"] = _new_chunk_uid()
            deleted["_deleted_voice_inputs"] = self.get_chunk_voice_inputs(voices, deleted, index)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i
                if not chunk.get("uid"):
                    chunk["uid"] = _new_chunk_uid()

            self._invalidate_reindexed_audio_locked(before, chunks, saved_voices)
            self._save_chunks_locked(chunks, uids_backfilled=True)
            if include_before_revision:
                return deleted, chunks, before_revision
            return deleted, chunks

    def restore_chunk(self, at_index, chunk_data):
        """Re-insert a chunk at a specific index. Returns the updated chunk list."""
        if not isinstance(chunk_data, dict):
            return None
        audio_path = chunk_data.get("audio_path")
        if audio_path and not self._is_project_audio_path(audio_path):
            return None
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            chunks = self._read_chunks()

            chunk_data = copy.deepcopy(chunk_data)
            uid = chunk_data.get("uid")
            if uid and any(chunk.get("uid") == uid for chunk in chunks):
                return None
            at_index = max(0, min(at_index, len(chunks)))
            if isinstance(chunk_data, dict):
                chunk_data.setdefault("uid", _new_chunk_uid())
            chunks.insert(at_index, chunk_data)
            old_voice_inputs = chunk_data.pop("_deleted_voice_inputs", None)
            saved_voices = self.get_voice_config_for_update()
            voices = resolve_timeline_anchors(saved_voices, chunks)
            if chunk_data.get("audio_path") and (
                    old_voice_inputs is None or
                    old_voice_inputs != self.get_chunk_voice_inputs(voices, chunk_data, at_index)):
                chunk_data.update(status="pending", audio_path=None, error=None, drift=None, outlier=None,
                                  voice_revision=uuid.uuid4().hex)

            # Re-number all IDs
            for i, chunk in enumerate(chunks):
                chunk["id"] = i

            self._invalidate_reindexed_audio_locked(
                [row for row in chunks if row is not chunk_data], chunks, saved_voices)
            self._save_chunks_locked(chunks, uids_backfilled=bool(chunk_data.get("uid")))
            return chunks

    def get_voice_config_for_update(self):
        """Read voice inputs without turning damaged state into empty inputs."""
        return read_voice_config(self.voice_config_path)

    def _invalidate_reindexed_audio_locked(self, before, after, voices):
        """Keep completed renders only when reindexing preserves their voice."""
        before_voices = resolve_timeline_anchors(voices, before)
        after_voices = resolve_timeline_anchors(voices, after)
        # Both lists hold the physical row objects from the same locked edit.
        # A duplicate UID cannot identify which copy survived an insertion/deletion.
        previous = {id(row): index for index, row in enumerate(before)}
        ambiguous = ambiguous_uids(before) | ambiguous_uids(after)
        for index, row in enumerate(after):
            old = previous.get(id(row))
            if old is not None and (
                    row.get("uid") in ambiguous
                    or self.get_chunk_voice_inputs(before_voices, row, old)
                    != self.get_chunk_voice_inputs(after_voices, row, index)):
                row.update(status="pending", audio_path=None, error=None, drift=None, outlier=None,
                           voice_revision=uuid.uuid4().hex)

    def _is_project_audio_path(self, path):
        """Whether a persisted chunk audio path remains inside this project."""
        return isinstance(path, str) and is_path_inside(
            os.path.join(self.root_dir, path), self.root_dir)

    def get_gap_suggestion(self, index):
        with self._chunks_lock, file_lock(self.chunks_path):
            return self._get_gap_suggestion_locked(self._read_chunks(), index)

    def _get_gap_suggestion_locked(self, chunks, index):
        for _, first, last in self._chapter_groups(chunks, False):
            if first <= index <= last:
                suggestion = get_dialogue_gap_suggestion(chunks[first:last + 1], index - first)
                suggestion['revision'] = get_recovery_digest({
                    'context': suggestion['revision'], 'chapter_bounds': [first, last]})
                return suggestion
        raise ValueError('Editor row changed; reload before suggesting a gap')

    def apply_gap_suggestion(self, index, expected_uid, expected_revision):
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            chunks = self._read_chunks()
            suggestion = self._get_gap_suggestion_locked(chunks, index)
            if chunks[index].get('uid') != expected_uid or suggestion['revision'] != expected_revision:
                raise ValueError('Gap context changed; request a new suggestion')
            if suggestion['pause_after'] is None:
                raise ValueError('No suggested gap; explicit pauses remain authoritative')
            chunks[index]['pause_after'] = suggestion['pause_after']
            self._save_chunks_locked(chunks, uids_backfilled=True)
            return chunks[index]

    def apply_outlier_results(self, snapshot, results, cancel_check):
        from book_state_transaction import ensure_book_state, get_book_snapshot
        from chunk_outlier_check import get_outlier_population_key, get_outlier_voice_config, OutlierCheckError
        from editor_poll_snapshot import get_snapshot_digest
        root = snapshot['root']
        with ensure_book_state(root), self._chunks_lock, file_lock(self.chunks_path):
            if os.path.realpath(self.root_dir) != root:
                raise OutlierCheckError('The selected project changed; refresh Editor and repeat the outlier check.')
            current = get_book_snapshot(root, include_voices=False)
            current['voices'] = get_outlier_voice_config(root)
            if current != snapshot['book']:
                raise OutlierCheckError('Book inputs changed; refresh Editor and repeat the outlier check.')
            chunks = self._read_chunks()
            population = get_outlier_population_key(chunks)
            if population != snapshot['population_key']:
                raise OutlierCheckError('Saved takes changed; refresh Editor and repeat the outlier check.')
            targets = [index for index, chunk in enumerate(chunks)
                       if chunk.get('status') == 'done' and chunk.get('audio_path')]
            if (len(results) != len(targets) or
                    any(result.get('index') != index or result.get('uid') != chunks[index].get('uid')
                        for index, result in zip(targets, results))):
                raise ValueError('Outlier results do not cover the captured population')
            updated = copy.deepcopy(chunks)
            voices_key = get_snapshot_digest(snapshot['book']['voices'])
            for index, result in zip(targets, results):
                updated[index]['outlier'] = {**result, 'population_key': population,
                                             'voices_key': voices_key}
            cancel_check()
            self._save_chunks_locked(updated, uids_backfilled=True)
            return len(results)

    def update_chunk(self, index, data):
        """Thread-safe chunk update. See _modify_chunk."""
        def mutator(chunk):
            render_changed = any(field in data and chunk.get(field, "") != data[field]
                                 for field in ("text", "instruct", "speaker"))
            if "text" in data and chunk.get("text", "") != data["text"]:
                # The source located the old text, not this one.
                for field in SOURCE_FACT_FIELDS:
                    chunk.pop(field, None)
            if "text" in data: chunk["text"] = data["text"]
            if "instruct" in data: chunk["instruct"] = data["instruct"]
            if "speaker" in data: chunk["speaker"] = data["speaker"]
            if "take" in data:
                take = max(0, int(data["take"]))
                if int(chunk.get("take") or 0) != take:
                    render_changed = True
                chunk["take"] = take

            # pause_after: set or clear (None removes the key)
            if "pause_after" in data:
                if data["pause_after"] is not None:
                    chunk["pause_after"] = max(0, int(data["pause_after"]))
                else:
                    chunk.pop("pause_after", None)

            # Detach the previous render when its inputs change; keep the file
            # on disk, but never export it under the edited text or speaker.
            if render_changed:
                chunk["status"] = "pending"
                chunk["audio_path"] = None
                chunk["error"] = None
                if "outlier" in chunk:
                    chunk["outlier"] = None
                if "drift" in chunk:
                    chunk["drift"] = None
                if "speech_retry_attempts" in chunk:
                    chunk["speech_retry_attempts"] = None

        return self._modify_chunk(index, mutator)

    def _update_chunk_fields(self, index, **kwargs):
        """Atomically set arbitrary fields on a chunk (status, audio_path, error, etc.).

        Unlike update_chunk, this applies the given fields directly with no
        special-casing or status side-effects. See _modify_chunk.
        """
        def mutator(chunk):
            chunk.update(kwargs)

        return self._modify_chunk(index, mutator)

    def _update_chunk_fields_by_uid(self, uid, expected_chunk=None, required_status=None,
                                    audio_source=None, expected_fields=None, expected_related_chunks=None,
                                    require_target=False, publication_audio=None, restore_speech_receipt=False,
                                    audio_source_authority=None, before_update=None,
                                    restore_interrupted=False, recovery_check=None, **kwargs):
        """Conditionally publish to the live UID under one lock, preserving other rows.

        Generation compares only captured render inputs. An owned converted temp
        file is promoted under this same guard, after conversion outside the lock.
        Existing non-generation callers retain the UID-only update contract.

        ``before_update`` is an optional raise-to-veto command run while both the
        chunk mutex and the file lock are held, immediately before a metadata
        write. Cleanup and speech recheck pass an exact-owner/claim validator
        here instead of checking before the lock is acquired, so a successor
        that installed its claim while this worker waited cannot be overwritten.
        Interrupted restoration checks the live row within that same write lock.
        """
        if not uid:
            return None
        if audio_source_authority is not None:
            from synthesis_workspace import RegisteredEncodingSource, SynthesisWorkspaceUnavailable
            if (type(audio_source_authority) is not RegisteredEncodingSource
                    or audio_source != audio_source_authority.path):
                raise SynthesisWorkspaceUnavailable('Invalid registered chunk publication source')
            if os.path.realpath(self.root_dir) != str(audio_source_authority.stage.directory.parent.parent):
                raise SynthesisWorkspaceUnavailable('Registered publication book changed')
        with self._chunks_lock, file_lock(self.chunks_path):
            use_journal = (self._active_journal_identity is not None
                           or get_chunk_state_file_version(
                               get_chunk_status_journal_path(self.chunks_path)) is not None)
            journal = self._get_status_journal_locked() if use_journal else None
            chunks = None if journal else self._read_chunks()
            chunk = (journal.get_row(uid) if journal
                     else next((item for item in chunks if item.get("uid") == uid), None))
            if chunk is None:
                if require_target:
                    raise ChunkTargetMissingError(uid)
                return None
            if expected_chunk is not None and (
                    get_chunk_generation_inputs(chunk) != get_chunk_generation_inputs(expected_chunk)):
                return None
            if required_status is not None and chunk.get("status") != required_status:
                return None
            if expected_fields is not None and any(chunk.get(key) != value for key, value in expected_fields.items()):
                return None
            for expected in expected_related_chunks or ():
                related = (journal.get_row(expected.get("uid")) if journal else
                           next((row for row in chunks if row.get("uid") == expected.get("uid")), None))
                if related is None or get_chunk_generation_inputs(related) != get_chunk_generation_inputs(expected):
                    return None
                if any(related.get(key) != expected.get(key) for key in ("status", "audio_path", "audio_revision")):
                    return None
            if audio_source is not None:
                if "speech_retry_attempts" in chunk:
                    kwargs.setdefault("speech_retry_attempts", None)
                publication_retry_budget = get_speech_retry_budget()
                if publication_retry_budget is not None:
                    publication_retry_budget.check_active()
                if get_take_history_policy(self.root_dir)['enabled'] and (chunk.get('audio_path') or chunk.get(RETAINED_TAKE_KEY)):
                    held = validate_retained_take(chunk)
                    if held is None or held['archive'] is None:
                        raise ValueError('Retain the prior take under book admission before publishing replacement audio.')
                if RETAINED_TAKE_KEY in chunk:
                    kwargs[RETAINED_TAKE_KEY] = None
                # Install only into an unreferenced slot. A failed metadata save
                # leaves the prior take intact, including after process death.
                # Reusing the inactive slot bounds abandoned audio to two files
                # per UID/format without a separate rollback journal.
                references = (None if journal else {
                    get_chunk_audio_key(self.chunks_path, path) for row in chunks
                    for path in (row.get("audio_path"), *get_retained_audio_paths(row))})
                label = re.sub(r"[^A-Za-z0-9_-]", "_", str(uid))[:64]
                digest = hashlib.sha256(str(uid).encode("utf-8")).hexdigest()[:16]
                extension = os.path.splitext(audio_source)[1]
                for slot in range(2):
                    candidate = f"voicelines/voiceline_{label}_{digest}.slot-{slot}{extension}"
                    referenced = (journal.is_audio_path_referenced(candidate) if journal else
                                  get_chunk_audio_key(self.chunks_path, candidate) in references)
                    if not referenced:
                        break
                else:
                    raise ValueError("Both chunk audio publication slots are referenced; preserve the shared takes before retrying")
                ensure_audio_generation_commit_active()
                kwargs["audio_path"] = candidate
                if audio_source_authority is not None:
                    published_path = str(audio_source_authority.stage.directory.parent.parent / candidate)
                    audio_source_authority.publish(published_path)
                else:
                    with open(audio_source, "rb+") as handle:
                        os.fsync(handle.fileno())
                    if publish_audio_output(audio_source, self.get_chunk_audio_path(candidate),
                            cancel_check=ensure_audio_generation_commit_active) is False:
                        raise AudioGenerationCancelled()
                sync_adapter_directory(self.voicelines_dir)
                final_path = (published_path if audio_source_authority is not None
                              else self.get_chunk_audio_path(candidate))
                publication_version = None
                if publication_audio is not None:
                    from take_publication import validate_published_take_audio
                    publication_version = validate_published_take_audio(self.root_dir,
                        final_path, publication_audio, ensure_audio_generation_active)
                receipt = kwargs.get('speech_verification')
                if restore_speech_receipt and (receipt is None or publication_audio is None):
                    raise ValueError('Saved speech evidence differs from the restored audio.')
                if receipt is not None:
                    expected_audio = ({key: publication_audio[key] for key in ('sha256', 'size')}
                                      if publication_audio is not None else receipt.get('audio'))
                    if publication_audio is not None and receipt.get('audio') != expected_audio:
                        raise ValueError('Speech evidence differs from the published audio.')
                    if publication_version is None:
                        from speech_verification_receipt import get_audio_file_version
                        audio = receipt.get('audio') or {}
                        if audio.get('sha256') is None:
                            if audio.get('size') != os.stat(final_path).st_size:
                                raise ValueError('Speech evidence differs from the published audio.')
                            publication_version = get_audio_file_version(final_path)
                        else:
                            from speech_verification_runtime import get_verifier_file_identity
                            from word_timing import MAX_AUDIO_BYTES
                            identity = get_verifier_file_identity(
                                final_path, MAX_AUDIO_BYTES, ensure_audio_generation_active)
                            if audio != {key: identity[key] for key in ('sha256', 'size')}:
                                raise ValueError('Speech evidence differs from the published audio.')
                            publication_version = identity['file_version']
                    kwargs['speech_verification'] = {**receipt,
                        'audio_file_version': list(publication_version[:5])}
            if kwargs:
                # Under both locks: an obsolete worker whose claim was
                # replaced while it waited for the chunk mutex must not write.
                # The same guard is threaded into the durable write below so a
                # cancellation during staging/serialization is also observed.
                if before_update is not None:
                    before_update()
                # A batch reserves twice. Only the first durable transition
                # knows which take it replaced. Cleanup checks that same UID.
                if restore_interrupted or (kwargs.get("status") == "generating"
                                           and chunk.get("status") != "generating"):
                    fields, recovery_check = ChunkStatusJournal.get_recovery_fields(self, chunk, chunks, journal)
                    kwargs.update(fields)
                if audio_source is not None and publication_retry_budget is not None:
                    publication_retry_budget.check_active()
                if audio_source_authority is not None:
                    if os.path.realpath(self.root_dir) != str(audio_source_authority.stage.directory.parent.parent):
                        raise SynthesisWorkspaceUnavailable('Registered publication book changed')
                    audio_source_authority.check()
                if journal and audio_source is None and RETAINED_TAKE_KEY not in kwargs:
                    changed = {**chunk, **kwargs}
                    preserve_retained_takes(self.root_dir, [chunk], [changed])
                    if changed.get(RETAINED_TAKE_KEY) != chunk.get(RETAINED_TAKE_KEY):
                        kwargs[RETAINED_TAKE_KEY] = changed.get(RETAINED_TAKE_KEY)

                def write(guard):
                    if journal:
                        return journal.apply_update(uid, kwargs, before_append=guard)
                    chunk.update(kwargs)
                    self._save_chunks_locked(chunks, uids_backfilled=bool(chunk.get("uid")),
                        retained_update_uid=uid if RETAINED_TAKE_KEY in kwargs else None,
                        before_replace=guard)
                    return chunk

                if recovery_check is None:
                    chunk = write(before_update)
                else:
                    def check_recovery():
                        recovery_check()
                        if before_update is not None:
                            before_update()
                    try:
                        chunk = write(check_recovery)
                    except ChunkStatusJournal.RecoveryChanged:
                        kwargs["status"] = "pending"
                        chunk = write(before_update)
            return ChunkStatusJournal.get_row_for_save(chunk)

    def _publish_generated_chunk_audio(self, chunk, temp_path, speaker, recovery_parent=None, publication_admission=None):
        """Convert privately, then attach/promote audio only to unchanged inputs."""
        ensure_audio_generation_active()
        from synthesis_workspace import get_registered_encoding_stage, SynthesisWorkspaceUnavailable
        workspace = get_registered_encoding_stage(temp_path)
        if workspace is not None and not _can_register_chunk_encoding(self):
            raise SynthesisWorkspaceUnavailable('Encoding writer changed after workspace admission')
        with ensure_occurrence_pronunciation_context(chunk, chunk.get("_pronunciation_context")):
            preparation = get_speech_normalization(chunk.get("text", ""))
            validator = _RAW_CHUNK_VALIDATE if workspace is not None else validate_generated_audio
            prepared_text_sha256 = get_pronunciation_text_digest(preparation["text"])
            validator(temp_path, "generated speech", expected_text=preparation["text"],
                      extra_audio_seconds=get_synthesis_added_silence_seconds(chunk, prepared_text_sha256))
        revision = uuid.uuid4().hex
        evidence = {}
        if preparation.get("pronunciation_decisions"):
            evidence["pronunciation_receipt"] = {
                "audio_revision": revision,
                "text_sha256": get_pronunciation_text_digest(chunk.get("text", "")),
                "prepared_sha256": preparation["pronunciation_prepared_sha256"],
                "speech_sha256": get_pronunciation_text_digest(preparation["text"]),
                "context": {key: value for key, value in
                            chunk.get("_pronunciation_context", {}).items()
                            if key != "voice_sha256_legacy"},
                "decisions": preparation["pronunciation_decisions"]}
        elif "pronunciation_receipt" in chunk:
            evidence["pronunciation_receipt"] = None
        synthesis_receipt = chunk.get("_synthesis_receipt")
        if synthesis_receipt is not None:
            if (not isinstance(synthesis_receipt, dict)
                    or synthesis_receipt.get("prepared_text_sha256") != prepared_text_sha256):
                raise ValueError("Internal synthesis receipt does not match the rendered speech")
            evidence["synthesis_receipt"] = {**copy.deepcopy(synthesis_receipt),
                                              "audio_revision": revision, "scope": "pre-encoding PCM"}
        elif "synthesis_receipt" in chunk:
            evidence["synthesis_receipt"] = None
        staged_path = None
        staging_scope = ExitStack()
        try:
            exporter = self._export_chunk_audio
            workspace = get_registered_encoding_stage(temp_path)
            if workspace is not None and not _can_register_chunk_encoding(self, exporter=exporter):
                raise SynthesisWorkspaceUnavailable('Encoding writer changed after workspace admission')
            staged_audio = exporter(temp_path, f".render-{uuid.uuid4().hex}")
            if workspace is not None and not _can_register_chunk_encoding(self):
                raise SynthesisWorkspaceUnavailable('Encoding writer changed after export')
            source_authority = None
            if workspace is not None:
                staged_path = workspace.completed_path(staged_audio)
                source_authority = staging_scope.enter_context(workspace.open_completed(staged_path))
            else:
                staged_path = self.get_chunk_audio_path(staged_audio)
            speech_receipt, staged_version = self._verify_generated_chunk_speech(
                chunk, temp_path, staged_path, preparation, revision)
            evidence.update(speech_verification=speech_receipt,speech_verification_failure=None,
                            speech_verification_recheck=None)
            retry_budget = get_speech_retry_budget()
            if retry_budget is not None:
                retry_budget.record("verified", speech_receipt, reason="verified")
                evidence["speech_retry_attempts"] = retry_budget.get_history()
            elif "speech_retry_attempts" in chunk:
                evidence["speech_retry_attempts"] = None
            from take_publication import (KEY as PUBLICATION_KEY, get_take_publication_receipt,
                                          get_take_publication_book_token)
            publication, publication_version = get_take_publication_receipt(
                publication_admission, get_chunk_generation_inputs(chunk), preparation,
                chunk.get('_speech_input'), evidence.get('synthesis_receipt'), temp_path,
                staged_path, revision, ensure_audio_generation_active)
            if publication is not None or PUBLICATION_KEY in chunk:
                evidence[PUBLICATION_KEY] = publication
            publication_book = get_take_publication_book_token(publication_admission)
            if retry_budget is not None:
                retry_budget.check_active()
            with self._ensure_automatic_predecessor(chunk), self._ensure_chunk_generation_publication(
                    chunk, publication_book=publication_book) as current_book:
                if not current_book:
                    raise ValueError(GENERATION_INPUTS_CHANGED)
                if retry_budget is not None:
                    retry_budget.check_deadline()
                if staged_version is not None and self._get_speech_staged_version(staged_path) != staged_version:
                    raise ValueError('Finished audio changed before speech evidence publication')
                if publication_version is not None and self._get_speech_staged_version(staged_path) != publication_version:
                    raise ValueError('Finished audio changed before take evidence publication')
                authority_options = {}
                if source_authority is not None:
                    if not _can_register_chunk_encoding(self):
                        raise SynthesisWorkspaceUnavailable('Publication writer changed after workspace admission')
                    source_authority.check()
                    authority_options['audio_source_authority'] = source_authority
                # Selecting the new take is a separate durable decision from
                # installing the slot. Revalidate the exact owner under both
                # locks so an acknowledged cancel after the slot rename but
                # before its directory sync cannot still select it (R2).
                updated = self._update_chunk_fields_by_uid(
                    chunk["uid"], expected_chunk=chunk, audio_source=staged_path,
                    before_update=ensure_audio_generation_commit_active,
                    publication_audio=publication['audio'] if publication is not None else None,
                    status="done", audio_revision=revision, error=None, drift=None, outlier=None, **authority_options, **evidence)
            if updated is None:
                raise ValueError(GENERATION_INPUTS_CHANGED)
            if recovery_parent is not None:
                from synthesis_recovery import retire_committed_synthesis_recovery
                retire_committed_synthesis_recovery(recovery_parent, synthesis_receipt)
            return updated["audio_path"]
        finally:
            staging_scope.close()
            from synthesis_workspace import defer_registered_encoding_cleanup
            if staged_path and not defer_registered_encoding_cleanup(temp_path):
                self._remove_temp_file(staged_path)

    @contextmanager
    def _ensure_automatic_predecessor(self, chunk, *, required=False):
        if not required and not get_take_history_policy(self.root_dir)['enabled']:
            yield {}
            return
        with ensure_audio_generation_book_work(self.root_dir):
            token = get_book_operation_token(self.root_dir)
            admission = chunk.get('_take_history_book_token')
            if admission is not None and admission != token:
                raise ValueError(GENERATION_INPUTS_CHANGED)
            chunk['_take_history_book_token'] = token
            with ensure_audio_generation_publication():
                current = self._update_chunk_fields_by_uid(chunk.get('uid'), expected_chunk=chunk)
                if current is None:
                    raise ValueError(GENERATION_INPUTS_CHANGED)
            receipt = validate_retained_take(current) or make_retained_take(
                self.root_dir, current, cancel_check=ensure_audio_generation_active)
            if receipt is None:
                yield {}
                return
            if receipt['book_token'] != token:
                raise ValueError('Prior take belongs to another book generation; inspect its retained metadata.')
            original = copy.deepcopy(current.get(RETAINED_TAKE_KEY))
            history = AudioTakeHistory(self.root_dir)
            history.enable_automatic_format(cancel_check=ensure_audio_generation_active)
            if receipt['archive'] is not None:
                archive = receipt['archive']
                verified = history.verify_retained(archive['version'], archive['sha256'], token, current['uid'],
                    receipt['captured'], cancel_check=ensure_audio_generation_active)
                if verified['path'] != archive['path']:
                    raise ValueError('Retained archive path differs from its verified manifest; inspect the receipt.')
            else:
                saved = history.capture(os.path.join(self.root_dir, receipt['path']), token, current['uid'],
                    receipt['captured'], expected_source_version=receipt['source_version'],
                    expected_source_sha256=receipt.get('source_sha256'),
                    cancel_check=ensure_audio_generation_active)
                receipt = {**receipt, 'archive': dict(version=saved['version'], sha256=saved['sha256'],
                    path=f"take_history/{saved['version']}{os.path.splitext(receipt['path'])[1].lower()}")}
            retained = {RETAINED_TAKE_KEY: receipt}
            # A committed hold precedes any slot installation, even direct calls
            # which did not enter generating before reaching this publisher.
            with ensure_audio_generation_publication():
                held = self._update_chunk_fields_by_uid(current['uid'], expected_chunk=chunk,
                    expected_fields={RETAINED_TAKE_KEY: original, 'audio_revision': current.get('audio_revision')},
                    **retained)
                if held is None:
                    raise ValueError(GENERATION_INPUTS_CHANGED)
            yield retained

    @contextmanager
    def _ensure_chunk_generation_publication(self, chunk, publication_book=None):
        admission = chunk.get('_speech_verification_admission')
        retained_book = chunk.get('_take_history_book_token')
        guard = (reuse_audio_generation_book(self.root_dir) if publication_book is not None or retained_book is not None or get_take_history_policy(self.root_dir)['enabled']
                 else ensure_audio_generation_book(self.root_dir) if admission is not None
                 else ensure_audio_generation_publication())
        with guard:
            token = get_book_operation_token(self.root_dir) if publication_book is not None or admission is not None or retained_book is not None else None
            yield ((admission is None or token == admission['book_token'])
                   and (retained_book is None or token == retained_book)
                   and (publication_book is None or token == publication_book))

    def _update_generation_fields(self, chunk, **fields):
        if fields.get('status') == 'error':
            fields.setdefault('speech_verification_failure',None)
        scope = self._ensure_automatic_predecessor(chunk) if fields.get('status') == 'generating' else nullcontext({})
        with scope as retained, self._ensure_chunk_generation_publication(chunk) as current_book:
            if not current_book:
                return None
            # Ordinary owned status writes (generating/error/done) must carry
            # the exact-claim guard into the durable write; genuinely unowned
            # callers keep the UID-only contract, and claim-only validation
            # still permits the same owner to record its own error (R5).
            guarded = (ensure_audio_generation_claim_current
                       if get_audio_generation_owner() is not None else None)
            return self._update_chunk_fields_by_uid(
                chunk.get("uid"), expected_chunk=chunk, before_update=guarded, **fields, **retained)

    def _capture_take_publication_admission(self, engine, parent, index, chunk, voice_config, speaker):
        if parent is None or not get_take_history_policy(self.root_dir)['enabled']:
            return None
        # Disposable ownership alone must not acquire optional proof admission.
        windows = getattr(engine, '_synthesis_windows', None)
        if type(windows) is not dict or windows.get('enabled') is not True:
            return None
        policy_reader = getattr(engine, 'get_synthesis_recovery_policy', None)
        recovery = policy_reader() if callable(policy_reader) else None
        if type(recovery) is not dict or recovery.get('enabled') is not True:
            return None
        from take_publication import capture_take_publication_admission
        with ensure_audio_generation_book_work(self.root_dir):
            token = get_book_operation_token(self.root_dir)
            if chunk.get('_take_history_book_token', token) != token:
                raise ValueError(GENERATION_INPUTS_CHANGED)
            return capture_take_publication_admission(engine, parent, token, chunk['uid'], index,
                get_chunk_generation_inputs(chunk), voice_config, speaker)

    def get_chunk_render_voice_config(self, voices, speaker, chunk, index, *, batch_seed=None,
                                      finalize=True):
        """Materialize the same voice selection for rendering and take comparison.

        ``finalize=False`` reproduces the historical v1/v2 materialization for
        legacy receipt comparison only; production dispatch is always final.
        """
        if finalize:
            _, resolved, _ = get_chunk_render_voice_selection(voices, speaker, chunk, index)
        else:
            resolved = resolve_narrator_voice_config(speaker, voices, chunk)
            resolved = voice_config_for_chunk(resolved, speaker, index)
        if batch_seed is not None:
            return get_seeded_batch_voice_config(resolved, batch_seed)
        if self._load_tts_config().get('reproducible_takes') is True:
            resolved = get_reproducible_voice_config(resolved,
                get_chunk_seed(chunk['text'], chunk.get('take', 0)), take=chunk.get('take', 0))
        return resolved

    def _capture_speech_verification_admission(self, engine):
        requested = get_enabled_speech_verification_settings(self._load_tts_config().get('speech_verification'))
        reader = getattr(engine,'get_speech_verification_policy',None)
        active = get_enabled_speech_verification_settings(reader()) if callable(reader) else None
        if requested is None and active is None:
            return None
        with ensure_audio_generation_book(self.root_dir):
            reason=None if active == requested else 'Execution settings differ from the active TTS engine.'
            if get_recovery_claim_digest() is None:
                reason=reason or 'Exact owned generation admission is unavailable for this render path.'
            return {'book_token':get_book_operation_token(self.root_dir),
                    'policy':copy.deepcopy(requested),
                    'reason':reason}

    @staticmethod
    def _get_speech_staged_version(path):
        from speech_verification_receipt import get_audio_file_version
        return tuple(get_audio_file_version(path))

    def _verify_generated_chunk_speech(self,chunk,temp_path,staged_path,preparation,revision):
        admission=chunk.get('_speech_verification_admission')
        from speech_retry import SpeechRetryAttemptError
        retry_budget=get_speech_retry_budget()
        if retry_budget is not None:
            ensure_audio_generation_active()
            retry_budget.check_active()
            if admission is None:
                unavailable_receipt={"version":1,"status":"unavailable","stage":"input_admission","reason":"Speech verification admission is unavailable for this render path."}
                raise SpeechRetryAttemptError("verifier_unavailable","Speech verification admission is unavailable for this render path.",receipt=unavailable_receipt)
        if admission is None:
            return None,None
        from speech_verification import verify_finished_speech
        from speech_verification_receipt import (get_validated_speech_input,
            get_pronunciation_ambiguity_regions,get_speech_verification_receipt,SpeechContentMismatchError)
        from speech_verification_runtime import get_verification_runtime,get_verifier_file_identity
        from speech_verification_compare import SpeechComparisonUnavailable
        from word_timing import MAX_AUDIO_BYTES
        ensure_audio_generation_active()
        speech_input=get_validated_speech_input(chunk.get('_speech_input'),temp_path,is_audio_generation_cancelled)
        staged_version=self._get_speech_staged_version(staged_path)
        reason=admission.get('reason')
        if admission.get('policy') is None:
            reason=reason or 'Speech verification is disabled in the saved execution settings.'
        if speech_input is None:
            reason=reason or 'Exact synthesis input is unavailable for this render path.'
        if speech_input is not None and speech_input['text'] != preparation['text']:
            raise ValueError('Actual synthesis input differs from the captured chunk preparation; regenerate the line.')
        if staged_version[2] > MAX_AUDIO_BYTES:
            reason='Finished audio exceeds the 64 MiB speech verification limit.'
        regions=[]
        if not reason:
            try:
                regions=get_pronunciation_ambiguity_regions(preparation,speech_input['text'])
            except SpeechComparisonUnavailable as error:
                reason='Speech comparison is unavailable: '+str(error)
        if reason:
            report={'version':1,'status':'unavailable','stage':'input_admission','reason':reason}
        else:
            runtime_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            report=verify_finished_speech(staged_path,speech_input['text'],speech_input['language'],
                get_verification_runtime(runtime_root),get_verification_runtime(runtime_root,confirmation=True),
                is_audio_generation_cancelled,
                source_text=chunk.get('text',''),transformations=preparation.get('transformations',()),
                ambiguous_expected_regions=regions)
        ensure_audio_generation_active()
        if retry_budget is not None:
            retry_budget.check_active()
        if staged_version[2] > MAX_AUDIO_BYTES:
            if self._get_speech_staged_version(staged_path) != staged_version:
                raise ValueError('Finished audio changed during speech verification admission')
            current={'file_version':staged_version}
            binding={'sha256':None,'size':staged_version[2]}
        else:
            current=get_verifier_file_identity(staged_path,MAX_AUDIO_BYTES,is_audio_generation_cancelled)
            binding={key:current[key] for key in ('sha256','size')}
        if report.get('audio') is not None and report['audio'] != binding:
            raise ValueError('Finished audio differs from the speech verification capture')
        report={**report,'audio':binding}
        receipt=get_speech_verification_receipt(report,chunk,admission['book_token'],revision,speech_input,
                                                preparation=preparation)
        if report['status']=='corroborated_content_difference' and report.get('stage')=='complete':
            raise SpeechContentMismatchError(receipt)
        if retry_budget is not None:
            report_status=report.get("status")
            report_stage=report.get("stage")
            if report_status=="unavailable":
                raise SpeechRetryAttemptError("verifier_unavailable",str(receipt.get("reason") or "Speech verification is unavailable."),receipt=receipt)
            if report_status in ("review","review_short_acoustic_unavailable"):
                raise SpeechRetryAttemptError("acoustic_suspicion",str(receipt.get("reason") or "Speech verification requires review."),receipt=receipt)
            if report_status != "no_content_candidate" or report_stage != "complete":
                raise SpeechRetryAttemptError("verifier_unavailable",str(receipt.get("reason") or "Speech verification is not complete."),receipt=receipt)
        receipt['audio_file_version']=list(current['file_version'][:5])
        return receipt,tuple(current['file_version'])

    def _capture_synthesis_recovery_parent(self, engine, index, chunk):
        """Capture owned parent admission for disposable spill and optional recovery."""
        # Disposable ownership is independent of optional window/cache policy.
        # Their consumers retain their own eligibility and disabled-path gates.
        claim_digest = get_recovery_claim_digest()
        if claim_digest is None or not chunk.get("uid"):
            return None
        owner = get_audio_generation_owner()
        captured = copy.deepcopy(chunk)
        with owner():
            with self._chunks_lock, file_lock(self.chunks_path):
                journal = self._get_status_journal_locked()
                book = copy.deepcopy(journal.book_identity)
                current = journal.get_row(captured["uid"])
                if current is None or get_chunk_generation_inputs(current) != get_chunk_generation_inputs(captured):
                    raise ValueError(GENERATION_INPUTS_CHANGED)
        if not isinstance(book.get("active_book_id"), str) or not book["active_book_id"]:
            return None

        @contextmanager
        def admit():
            # Use the captured owner, never a new ContextVar owner or serialized
            # claim. Kernel cache admission acquired inside this scope is try-only.
            with owner():
                with self._chunks_lock, ExitStack() as stack:
                    try:
                        stack.enter_context(file_lock(self.chunks_path))
                        journal = self._get_status_journal_locked()
                        current = journal.get_row(captured["uid"])
                    except OSError as error:
                        raise RecoveryAdmissionError('Recovery book authority is unavailable') from error
                    if (journal.book_identity != book or current is None
                            or get_chunk_generation_inputs(current) != get_chunk_generation_inputs(captured)):
                        raise ValueError(GENERATION_INPUTS_CHANGED)
                    yield

        return RecoveryParent(str(self.root_dir), get_recovery_digest(captured["uid"]),
                              get_recovery_digest(book), get_recovery_digest({
                                  "index": index, "inputs": get_chunk_generation_inputs(captured)}),
                              claim_digest, admit)

    def _restore_cancelled_generation(self, chunk, *, speech_retry_attempts=None):
        try:
            with ensure_audio_generation_publication(allow_cancelled=True):
                current = self._update_chunk_fields_by_uid(chunk.get("uid"), expected_chunk=chunk)
                if current is not None and current.get("status") == "generating":
                    retry_fields = {} if speech_retry_attempts is None else {"speech_retry_attempts": speech_retry_attempts}
                    status = chunk.get("status", "pending")
                    if status == "generating":
                        status = "pending"
                    # Revalidate the claim under the chunk mutex, immediately
                    # before the write: a successor may have installed its
                    # claim while this obsolete worker waited for that lock.
                    # The voice checks may save their scores beside a render.
                    # They do not make this a newer take.
                    expected = {key: value for key, value in current.items() if key not in ("drift", "outlier")}
                    return self._update_chunk_fields_by_uid(
                        chunk.get("uid"), expected_chunk=chunk, required_status="generating",
                        status=status, expected_fields=expected,
                        restore_interrupted=status == "done",
                        error=chunk.get("error"), before_update=ensure_audio_generation_claim_current,
                        **retry_fields)
                if current is not None:
                    # A read that finds an already-settled row is only
                    # countable for the successor's exact claim; otherwise the
                    # obsolete cleanup must report zero (R5).
                    ensure_audio_generation_claim_current()
                return current
        except AudioGenerationCancelled:
            # A replaced/released owner has no authority even for cleanup.
            return None

    def _reset_captured_generations(self, captured, indices, done_indices):
        """Reset generating owners; count unfinished requests and report stale inputs."""
        count, failed = 0, []
        for idx in indices:
            if idx in done_indices:
                continue
            chunk = get_captured_chunk(captured, idx)
            # Owned and direct workers both need the saved take check. A queued
            # worker may never have entered generating, in which case this only reads.
            current = self._restore_cancelled_generation(chunk) if chunk else None
            if current is None:
                failed.append((idx, GENERATION_INPUTS_CHANGED))
            else:
                count += 1
        return count, failed

    def generate_chunk_audio(self, index, admitted_chunk=None):
        chunks = self.load_chunks()
        if not (0 <= index < len(chunks)):
            return False, "Invalid chunk index"
        self.ensure_literal_render_inputs(chunks, [index])
        requests = get_chunk_generation_requests(
            chunks, [index], {index: admitted_chunk} if admitted_chunk is not None else None)
        with full_uid_index_context(build_uid_index(chunks)):
            return self._generate_captured_chunk_audio(index, requests[index])

    def ensure_literal_render_inputs(self, chunks, indices):
        def version():
            try:
                stat = os.stat(self.script_path)
                identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if sys.platform == 'win32':
                    # Windows ctime is creation time: same-size rewrites can
                    # retain the entire stat identity after restoring mtime.
                    with open(self.script_path, 'rb') as source:
                        digest = hashlib.sha256()
                        for block in iter(lambda: source.read(1024 * 1024), b''):
                            digest.update(block)
                    return identity + (digest.hexdigest(),)
                return identity
            except FileNotFoundError:
                return None
        with self._literal_policy_lock:
            current = version()
            if current != self._literal_script_version:
                script = safe_load_json(self.script_path, raise_on_recursion=True,
                                        max_depth=SCRIPT_MAX_JSON_DEPTH)
                policy = ensure_literal_narration(script) if isinstance(script, list) else None
                if current != version():
                    raise ValueError("Narration script changed during literal admission")
                self._literal_script_policy = policy
                self._literal_script_version = current
            policy = self._literal_script_policy
        selected = [chunks[index] for index in indices if 0 <= index < len(chunks)]
        if policy is None and any(CHUNK_POLICY_KEY in chunk for chunk in selected):
            raise ValueError("Literal chunks have no matching source-policy script")
        ensure_literal_chunks(selected, policy)

    def _get_speech_retry_policies(self, engine=None):
        from speech_retry import get_enabled_speech_retry_settings
        engine = self.engine if engine is None else engine
        saved_policy = get_enabled_speech_retry_settings(self._load_tts_config().get("speech_retry"))
        active_policy = None
        if engine is not None:
            reader = getattr(engine, "get_speech_retry_policy", None)
            active_value = reader() if callable(reader) else getattr(engine, "_speech_retry", None)
            active_policy = get_enabled_speech_retry_settings(active_value)
        return saved_policy, active_policy

    def _get_speech_retry_mismatch_reason(self, engine=None):
        engine = self.engine if engine is None else engine
        saved_policy, active_policy = self._get_speech_retry_policies(engine)
        saved_verification = get_enabled_speech_verification_settings(self._load_tts_config().get("speech_verification"))
        if engine is None:
            if saved_policy is not None and saved_verification is None:
                return "Speech retry requires speech verification to be enabled."
            return None
        if active_policy != saved_policy:
            return "Speech retry policy differs from the active TTS engine."
        if saved_policy is None:
            return None
        if saved_verification is None:
            return "Speech retry requires speech verification to be enabled."
        active_verification = None
        verification_reader = getattr(engine, "get_speech_verification_policy", None)
        if callable(verification_reader):
            try:
                active_verification = get_enabled_speech_verification_settings(verification_reader())
            except Exception:
                active_verification = None
        if active_verification != saved_verification:
            return "Speech verification policy differs from the active TTS engine."
        return None

    def _is_speech_retry_opted_in(self, engine=None):
        saved_policy, active_policy = self._get_speech_retry_policies(engine)
        return saved_policy is not None or active_policy is not None

    def _create_speech_retry_budget(self, chunk):
        from speech_retry import SpeechRetryBudget
        from speech_verification_receipt import get_speech_verification_chunk_digest
        with ensure_audio_generation_book(self.root_dir):
            book_token = get_book_operation_token(self.root_dir)
            chunk_uid = chunk.get("uid") if isinstance(chunk, dict) else None
            input_digest = get_speech_verification_chunk_digest(chunk)
            return SpeechRetryBudget(book_token=book_token, uid=chunk_uid, input_digest=input_digest)

    @staticmethod
    def _coerce_saved_seed(value):
        """Read integer or string seeds without inventing an invalid value."""
        if type(value) is int:
            return value
        if type(value) is str:
            try:
                return int(value.strip())
            except (TypeError, ValueError, OverflowError):
                return None
        return None

    def _speech_retry_requested_seed(self, chunk, chunk_voice_config, speaker, text):
        """Bind the materialized seed, leaving unsupported saved values unchanged."""
        from speech_retry import MAX_SEED
        raw_batch = chunk.get("_speech_retry_batch_seed")
        if raw_batch is not None:
            batch_seed = self._coerce_saved_seed(raw_batch)
            if batch_seed is None or batch_seed < -1:
                return None
        voice = chunk_voice_config.get(speaker) if isinstance(chunk_voice_config, dict) else None
        raw_seed = voice.get("seed") if isinstance(voice, dict) else None
        if raw_seed is not None:
            selected_seed = self._coerce_saved_seed(raw_seed)
            if selected_seed is None:
                return None
            requested = (get_chunk_seed(text, chunk.get("take", 0))
                         if selected_seed == -1 else selected_seed)
        else:
            requested = get_chunk_seed(text, chunk.get("take", 0))
        if type(requested) is not int or not 0 <= requested <= MAX_SEED:
            return None
        return requested

    def _generate_captured_chunk_audio_once(self, index, chunk):
        from speech_retry import MAX_SEED, SpeechRetryAttemptError, get_speech_retry_budget
        retry_budget = get_speech_retry_budget()
        if not chunk:
            return False, "Invalid chunk index"
        ensure_literal_chunk(chunk)
        temp_path = None
        registered_temp = False
        scratch = ExitStack()
        try:
            updated = self._update_generation_fields(chunk, status="generating", error=None)
            if updated is None:
                return False, GENERATION_INPUTS_CHANGED
            engine = self.get_engine()
            if not engine:
                message = "TTS engine not initialized"
                updated = self._update_generation_fields(
                    chunk, status="error", error=message)
                return False, message if updated is not None else GENERATION_INPUTS_CHANGED
            if retry_budget is not None:
                mismatch_reason = self._get_speech_retry_mismatch_reason(engine)
                if mismatch_reason is not None:
                    raise SpeechRetryAttemptError("admission_refusal", mismatch_reason)

            # atomic_json_write's write-temp+rename makes plain reads safe even
            # while app.py's voice_library endpoints hold file_lock(voice_config_path)
            # for a read-modify-write — no extra locking needed here.
            voice_config = safe_load_json(self.voice_config_path, default={}, raise_on_recursion=True)
            voice_config = resolve_timeline_anchors(voice_config)

            if chunk.get("pronunciation_rules"):
                settings = engine.get_model_settings() if callable(getattr(engine, "get_model_settings", None)) else {}
                chunk = {**chunk, "_pronunciation_context": get_pronunciation_render_context(
                    voice_config, chunk, index, settings)}

            speaker = chunk["speaker"]
            text = chunk["text"]
            instruct = chunk.get("instruct", "")

            print(f"Generating chunk {index}: speaker={speaker}, "
                  f"instruct={len(instruct or '')} chars, text={len(text)} chars")

            # Pass canonical speaker to the TTS engine so it uses the aliased config;
            # the identity anchor in force at this line (a character can change
            # from a point in the book - tts.active_character_style)
            batch_seed_value = chunk.get("_speech_retry_batch_seed")
            render_batch_seed = (batch_seed_value
                                 if type(batch_seed_value) is int and batch_seed_value >= 0 else None)
            chunk_voice_config = self.get_chunk_render_voice_config(
                voice_config, speaker, chunk, index, batch_seed=render_batch_seed)
            speaker_to_use = get_render_speaker(speaker, voice_config, chunk_voice_config)
            if speaker_to_use != speaker:
                print(f"Resolving alias: '{speaker}' -> '{speaker_to_use}'")
            if retry_budget is not None and retry_budget.requested_seed is None:
                retry_budget.requested_seed = self._speech_retry_requested_seed(
                    chunk, chunk_voice_config, speaker_to_use, text)
            if retry_budget is not None:
                requested_seed = retry_budget.requested_seed
                if requested_seed is not None:
                    if type(requested_seed) is not int or not 0 <= requested_seed <= MAX_SEED:
                        raise SpeechRetryAttemptError("admission_refusal", "Speech retry seed is not a bounded supported integer.")
                    if isinstance(chunk_voice_config, dict):
                        chunk_voice_config = {voice_name: ({**voice_value, "seed": requested_seed} if isinstance(voice_value, dict) else voice_value) for voice_name, voice_value in chunk_voice_config.items()}
            chunk={**chunk,'_speech_input':None,
                   '_speech_verification_admission':self._capture_speech_verification_admission(engine)}
            if retry_budget is not None:
                admission_value = chunk.get("_speech_verification_admission")
                admission_token = admission_value.get("book_token") if isinstance(admission_value, dict) else None
                if admission_token != retry_budget.book_token:
                    raise SpeechRetryAttemptError("admission_refusal", "Speech retry book token changed before rendering.")
                chunk = {**chunk, "_synthesis_receipt": None, "_speech_input": None}
            failure = None
            ensure_audio_generation_active()
            recovery_parent = self._capture_synthesis_recovery_parent(engine, index, chunk)
            publication_admission = self._capture_take_publication_admission(
                engine, recovery_parent, index, chunk, chunk_voice_config, speaker_to_use)
            from synthesis_workspace import get_synthesis_workspace_parent, ensure_synthesis_parent_output
            workspace_parent = get_synthesis_workspace_parent(
                engine, voice_category(chunk_voice_config.get(speaker_to_use, {})), recovery_parent)
            if workspace_parent is not None:
                temp_path = scratch.enter_context(ensure_synthesis_parent_output(
                    workspace_parent, encoding=_can_register_chunk_encoding(self)))
                registered_temp = True
            else:
                fd, temp_path = tempfile.mkstemp(prefix=f"chunk_{index}_", suffix=".wav", dir=self.root_dir)
                os.close(fd)
            generation_args = (text, instruct, speaker_to_use, chunk_voice_config, temp_path)
            if retry_budget is not None:
                retry_budget.check_active()
                ensure_audio_generation_active()
            with (ensure_synthesis_recovery_parent(recovery_parent),
                  ensure_occurrence_pronunciation_context(chunk, chunk.get("_pronunciation_context"))):
                if retry_budget is not None:
                    retry_budget.phase = "provider"
                if callable(getattr(engine, "generate_voice_result", None)):
                    result = engine.generate_voice_result(*generation_args,
                        **({'capture_input':True} if publication_admission is not None or retry_budget is not None else {}))
                    success, failure = result.success, result.failure
                    receipt = getattr(result, "synthesis_receipt", None)
                    if receipt is not None:
                        chunk = {**chunk, "_synthesis_receipt": copy.deepcopy(receipt)}
                    speech_input = getattr(result, "speech_input", None)
                    if speech_input is not None:
                        chunk = {**chunk, "_speech_input": copy.deepcopy(speech_input)}
                else:
                    success = engine.generate_voice(*generation_args)

            if retry_budget is not None:
                retry_budget.check_active()
            ensure_audio_generation_active()
            if success:
                validate_generated_audio(
                    temp_path, f"chunk {index} ({speaker_to_use})")

                print(f"Generated WAV size: {os.path.getsize(temp_path)} bytes")

                if retry_budget is not None:
                    retry_budget.phase = "verification"
                audio_path = self._publish_generated_chunk_audio(
                    chunk, temp_path, speaker_to_use,
                    **({'recovery_parent': recovery_parent}
                       if recovery_parent is not None and chunk.get('_synthesis_receipt') is not None else {}),
                    **({'publication_admission': publication_admission} if publication_admission is not None else {}))

                return True, audio_path
            else:
                message = failure.get_message() if failure else "Generation returned False"
                if retry_budget is not None:
                    raise SpeechRetryAttemptError("provider_failure", message)
                updated = self._update_generation_fields(
                    chunk, status="error", error=message)
                return False, message if updated is not None else GENERATION_INPUTS_CHANGED

        except Exception as e:
            if retry_budget is not None:
                raise
            if isinstance(e, AudioGenerationCancelled) or is_audio_generation_cancelled():
                self._restore_cancelled_generation(chunk)
                return False, AUDIO_GENERATION_CANCELLED
            try:
                from speech_verification_receipt import get_speech_verification_error_fields
                updated = self._update_generation_fields(
                    chunk, status="error", error=str(e),**get_speech_verification_error_fields(e))
                if updated is None:
                    return False, GENERATION_INPUTS_CHANGED
            except AudioGenerationCancelled:
                self._restore_cancelled_generation(chunk)
                return False, AUDIO_GENERATION_CANCELLED
            except Exception as update_err:
                print(f"Warning: Failed to update chunk {index} status to error: {type(update_err).__name__}")
            return False, str(e)
        finally:
            # Registered scratch retires only through its owner/identity proof;
            # a revoked owner or substituted directory must defer, never unlink.
            scratch.close()
            if temp_path and not registered_temp:
                self._remove_temp_file(temp_path)

    @ensure_pronunciation_snapshot()
    def _generate_captured_chunk_audio(self, index, chunk, retry_budget=None):
        from speech_retry import (SpeechRetryAttemptError,
            ensure_speech_retry_budget, get_speech_retry_decision)
        from speech_verification_receipt import SpeechContentMismatchError
        if not chunk:
            return False, "Invalid chunk index"
        if retry_budget is None and not self._is_speech_retry_opted_in():
            return self._generate_captured_chunk_audio_once(index, chunk)
        try:
            retry_budget = retry_budget if retry_budget is not None else self._create_speech_retry_budget(chunk)
        except AudioGenerationCancelled:
            self._restore_cancelled_generation(chunk)
            return False, AUDIO_GENERATION_CANCELLED
        working_chunk = {**chunk, "_speech_verification_admission": {"book_token": retry_budget.book_token}}
        while True:
            attempt_started = False
            try:
                ensure_audio_generation_active()
                with ensure_audio_generation_book(self.root_dir):
                    if get_book_operation_token(self.root_dir) != retry_budget.book_token:
                        return False, GENERATION_INPUTS_CHANGED
                    current = self._update_chunk_fields_by_uid(working_chunk.get("uid"), expected_chunk=working_chunk)
                    if current is None:
                        return False, GENERATION_INPUTS_CHANGED
                retry_budget.check_active()
                if not retry_budget.begin_attempt():
                    history = retry_budget.get_history()
                    last = history[-1] if history else None
                    detail = (f" Last attempt: {last.get('reason') or last.get('outcome')}."
                              if isinstance(last, dict) else "")
                    error = SpeechRetryAttemptError("admission_refusal",
                        "Speech retry attempts exhausted; the prior take was kept." + detail)
                    return self._finish_speech_retry_failure(working_chunk, retry_budget, error, record_attempt=False)
                attempt_started = True
                retry_budget.phase = "admission"
                with ensure_speech_retry_budget(retry_budget):
                    mismatch_reason = self._get_speech_retry_mismatch_reason()
                    if mismatch_reason is not None:
                        raise SpeechRetryAttemptError("admission_refusal", mismatch_reason)
                    success_result, result_message = self._generate_captured_chunk_audio_once(index, working_chunk)
                if success_result:
                    return True, result_message
                return self._finish_speech_retry_failure(working_chunk, retry_budget,
                    SpeechRetryAttemptError("admission_refusal", result_message))
            except SpeechContentMismatchError as mismatch_error:
                try:
                    ensure_audio_generation_active()
                    with ensure_audio_generation_book(self.root_dir):
                        current_token = get_book_operation_token(self.root_dir)
                        current_row = self._update_chunk_fields_by_uid(working_chunk.get("uid"), expected_chunk=working_chunk)
                    history = retry_budget.get_history()
                    attempted = [entry["requested_seed"] for entry in history if type(entry["requested_seed"]) is int]
                    decision = get_speech_retry_decision("corroborated_content_difference",
                        attempts_used=retry_budget.attempts_used, deadline=retry_budget.deadline,
                        now=time.monotonic(), seed=retry_budget.requested_seed, attempted_seeds=attempted,
                        cancelled=is_audio_generation_cancelled(),
                        inputs_current=current_token == retry_budget.book_token and current_row is not None)
                    retry_budget.record("corroborated_content_difference", mismatch_error.receipt, reason=decision["reason"])
                    if decision["eligible"]:
                        retry_budget.requested_seed = decision["proposed_seed"]
                        continue
                    return self._finish_speech_retry_failure(working_chunk, retry_budget, mismatch_error)
                except Exception as refusal:
                    if isinstance(refusal, AudioGenerationCancelled) or is_audio_generation_cancelled():
                        return self._finish_speech_retry_failure(working_chunk, retry_budget, refusal)
                    print(f"Warning: Could not evaluate speech-retry eligibility for "
                          f"{working_chunk.get('uid')}: {type(refusal).__name__}")
                    return self._finish_speech_retry_failure(working_chunk, retry_budget, mismatch_error)
            except Exception as error:
                return self._finish_speech_retry_failure(working_chunk, retry_budget, error, record_attempt=attempt_started)

    def _finish_speech_retry_failure(self, chunk, budget, error, *, record_attempt=True):
        from speech_retry import SpeechRetryAttemptError
        from speech_verification import SpeechVerificationCancelled
        from speech_verification_receipt import SpeechContentMismatchError, get_speech_verification_error_fields
        cancelled = isinstance(error, (AudioGenerationCancelled, SpeechVerificationCancelled)) or is_audio_generation_cancelled()
        outcome = ("cancellation" if cancelled else "corroborated_content_difference"
                   if isinstance(error, SpeechContentMismatchError) else error.outcome
                   if isinstance(error, SpeechRetryAttemptError) else "provider_failure"
                   if getattr(budget, "phase", "admission") == "provider" else "admission_refusal")
        receipt = getattr(error, "receipt", None)
        history = budget.get_history()
        if receipt is None and history and history[-1]["attempt_id"] == budget.pending_attempt_id:
            receipt = history[-1]["receipt"]
        reason = (history[-1]["reason"] if isinstance(error, SpeechContentMismatchError) and history
                  and history[-1]["attempt_id"] == budget.pending_attempt_id else str(error))
        if record_attempt:
            budget.record(outcome, receipt, reason=reason)
        history = budget.get_history()
        if cancelled:
            self._restore_and_release(chunk, history)
            return False, AUDIO_GENERATION_CANCELLED
        try:
            updated = self._update_generation_fields(chunk, status="error", error=str(error),
                speech_retry_attempts=history, **get_speech_verification_error_fields(error))
            return False, str(error) if updated is not None else GENERATION_INPUTS_CHANGED
        except AudioGenerationCancelled:
            self._restore_and_release(chunk, history)
            return False, AUDIO_GENERATION_CANCELLED
        except Exception as write_error:
            from review_startup import record_failure
            record_failure('speech_retry_persist_failed', write_error, task='audio', resource=chunk.get('uid'),
                           rate_limit_seconds=300)
            self._restore_and_release(chunk, history)
            return False, str(error)

    def _restore_and_release(self, chunk, history):
        """Best-effort restore; cleanup authority loss is never fatal."""
        try:
            self._restore_cancelled_generation(chunk, speech_retry_attempts=history)
        except Exception as restore_error:
            from review_startup import record_failure
            record_failure('speech_retry_restore_failed', restore_error, task='audio',
                           resource=chunk.get('uid') if isinstance(chunk, dict) else None, rate_limit_seconds=300)

    def _load_pause_defaults(self):
        """Return (pause_between_speakers_ms, pause_same_speaker_ms) from config."""
        tts_cfg = self._load_tts_config()
        return (
            tts_cfg.get("pause_between_speakers_ms", DEFAULT_PAUSE_MS),
            tts_cfg.get("pause_same_speaker_ms", SAME_SPEAKER_PAUSE_MS),
        )

    def get_chunk_audio_path(self, path):
        """Resolve persisted audio only within this project's data directory."""
        if not isinstance(path, str) or not path:
            raise ValueError("Invalid chunk audio path")
        full_path = os.path.realpath(os.path.join(self.root_dir, path))
        if not is_path_inside(full_path, self.root_dir):
            raise ValueError("Chunk audio path escapes the project directory")
        return full_path

    def get_existing_chunk_audio_path(self, chunk):
        """Full path of the chunk's existing admitted audio file, or None when absent.

        The one answer export and sequence preview use for "has audio". An
        invalid or escaping path raises ValueError, as get_chunk_audio_path does.
        """
        path = chunk.get("audio_path")
        if not path:
            return None
        full_path = self.get_chunk_audio_path(path)
        return full_path if os.path.isfile(full_path) else None

    def has_chunk_audio_file(self, chunk):
        try:
            return self.get_existing_chunk_audio_path(chunk) is not None
        except (TypeError, ValueError, OSError):
            return False

    def get_chunk_audio_segment(self, chunk):
        """Decode one admitted audio file, or report an unreadable chunk as absent."""
        path = chunk.get("audio_path")
        try:
            full_path = self.get_existing_chunk_audio_path(chunk)
            if full_path is None:
                return None
            extension = os.path.splitext(full_path)[1].lstrip(".").lower()
            load_kwargs = {}
            # OGG may contain several codecs; let its decoder inspect the file.
            if extension in ("mp3", "wav", "flac"):
                load_kwargs = {"format": extension}
                if extension != "wav":
                    load_kwargs["codec"] = extension
            return _load_audio_segment(full_path, **load_kwargs)
        except Exception as error:
            print(f"Error loading audio segment {get_safe_file_name(path)}: {type(error).__name__}")
            return None

    def _load_chunks_with_audio(self, cancel_check=None, progress_callback=None, chunks=None,
                                segment_transform=None, audio_provider=None):
        """Load chunks and pair each with its AudioSegment.

        Returns (result, skipped_count): result is the list of (chunk, segment)
        pairs that loaded successfully; skipped_count is how many chunks were
        dropped (missing audio_path, missing file, or a failed audio load) so
        callers can report a partial export instead of a silent blanket success.
        An optional transform returns an owned snapshot instead of retaining
        decoded PCM. Its errors propagate; they are not corrupt-input skips.
        """
        chunks = self.load_chunks() if chunks is None else chunks
        result = []
        skipped = 0
        for position, chunk in enumerate(chunks):
            if cancel_check and cancel_check():
                raise ExportCancelled()
            if progress_callback and position and position % 50 == 0:
                progress_callback(position, len(chunks))
            segment = (audio_provider or self.get_chunk_audio_segment)(chunk)
            if segment is not None:
                result.append((chunk, segment_transform(segment) if segment_transform else segment))
            else:
                skipped += 1
            del segment
        return result, skipped

    def merge_audio(self, cancel_check=None, progress_callback=None, chunks=None, mastering=None,
                    mastering_callback=None, export_quality=None, export_quality_callback=None):
        """Spool ordinary PCM instead of retaining every decoded source and the whole book."""
        from export_quality import (get_export_quality_options, get_pcm_export_encoding_plan,
            get_admitted_export_report, notify_completed_export, ensure_export_stage_current)
        quality_options = get_export_quality_options(export_quality)
        _reclaim_export_staging(self.root_dir)
        output_filename = "cloned_audiobook.mp3"
        output_path = os.path.join(self.root_dir, output_filename)
        staging = create_export_staging(self.root_dir, 'mp3')
        pending_output = str(staging.path / output_filename)
        try:
            from export_publication import ExportSourceSnapshot
            source_snapshot = ExportSourceSnapshot(self, chunks, cancel_check)
            chunks = source_snapshot.chunks
            with PCMSourceStore(self.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
                chunks_with_audio, skipped = self._load_chunks_with_audio(
                    cancel_check=cancel_check, progress_callback=_loading_progress(progress_callback),
                    chunks=chunks, segment_transform=sources.save_segment)
                if not chunks_with_audio:
                    return False, "No audio segments found"
                pause_ms, same_speaker_pause_ms = source_snapshot.pause_defaults
                decoded = ((chunk, sources.load_segment(segment)) for chunk, segment in chunks_with_audio)
                timeline = []
                for chunk, segment, start_ms in iter_timeline(
                        decoded, pause_ms, same_speaker_pause_ms, cancel_check=cancel_check):
                    timeline.append((chunk, sources.save_segment(segment), start_ms))
                    del segment
                audio_segments = [seg for _, seg, _ in timeline]
                speakers = [chunk["speaker"] for chunk, _, _ in timeline]
                pause_overrides = [chunk.get("pause_after") for chunk, _, _ in timeline]
                directory = staging.path
                raw = os.path.join(directory, 'combined.pcm')
                pcm_plans, quality_reports = [], []
                settings = (write_combined_pcm(audio_segments, speakers, raw, pause_ms,
                            same_speaker_pause_ms, pause_overrides, cancel_check, source_store=sources,
                            pcm_plan_callback=pcm_plans.append)
                            if os.path.basename(AudioSegment.converter).lower() in ('ffmpeg', 'ffmpeg.exe') else None)
                if settings is None:
                    print("  MP3: compatibility fallback (whole-buffer assembly)")
                    legacy_segments = [sources.load_segment(segment) for segment in audio_segments]
                    final_audio, pcm_plan = _get_legacy_export_audio(legacy_segments, speakers, pause_ms,
                        same_speaker_pause_ms, pause_overrides, cancel_check)
                    quality_plan = get_pcm_export_encoding_plan(pcm_plan, format_name='mp3', options=quality_options)
                    mastering_report = _export_audio_segment(final_audio, pending_output, "mp3", bitrate=MP3_BITRATE,
                        cancel_check=cancel_check, quality_plan=quality_plan, quality_callback=quality_reports.append,
                        **({"mastering": mastering} if mastering is not None else {}))
                else:
                    if len(pcm_plans) != 1:
                        raise ValueError('PCM assembler did not provide an independent source-frame plan.')
                    quality_plan = get_pcm_export_encoding_plan(pcm_plans[0], format_name='mp3', options=quality_options)
                    from audio_export import export_pcm_mp3
                    mastering_report = export_pcm_mp3(raw, pending_output, settings, cancel_check,
                        mastering=mastering, bitrate=MP3_BITRATE, quality_plan=quality_plan,
                        quality_callback=quality_reports.append)
                quality_report = get_admitted_export_report(pending_output, quality_plan,
                    quality_reports[-1] if quality_reports else None, cancel_check)
            ensure_audio_export_active(cancel_check)
            ensure_export_stage_current(pending_output, quality_report, cancel_check)
            source_snapshot.verify_sources()
            publication_outputs = {pending_output: quality_report}
            with source_snapshot.ensure_publication_transaction(publication_outputs) as admit:
                from project_scope_exports import publish_export_with_receipt

                def replace():
                    if replace_export_output(pending_output, output_path,
                            cancel_check=ensure_audio_generation_commit_active) is False:
                        raise AudioGenerationCancelled()
                    # The publisher verifies the installed file separately.
                    publication_outputs.pop(pending_output)

                publish_export_with_receipt(self.root_dir, pending_output, output_path,
                    quality_report.get('sha256'), replace,
                    expected_version=quality_report.get('file_version'), admit_replace=admit)
            quality_report = {**quality_report, 'skipped_chunks': skipped}
            notify_completed_export(output_path, output_filename, quality_report, export_quality_callback)
            if mastering_report and mastering_callback:
                try:
                    mastering_callback({**mastering_report, "file": output_filename})
                except Exception:
                    logging.getLogger('AlexandriaUI').warning(
                        'MP3 was published, but its mastering callback failed.')
        except ExportCancelled:
            return False, "Merge cancelled"
        finally:
            self._remove_temp_file(pending_output)
            try:
                staging.finish(remove=True)
            except OSError as error:
                logging.getLogger('AlexandriaUI').warning(
                    'MP3 export staging cleanup failed: %s', type(error).__name__)
        if skipped:
            return True, f"{output_filename} ({skipped} chunk(s) skipped — missing/corrupt audio)"
        return True, output_filename

    def export_audacity(self, progress_callback=None, cancel_check=None, export_quality_callback=None):
        """Export project as an Audacity-compatible zip with per-speaker WAV tracks,
        a LOF file for auto-import, and a labels file for chunk annotations."""
        from audacity_export_quality import validate_audacity_export
        from export_quality import ensure_export_stage_current, notify_completed_export
        from export_publication import ExportSourceSnapshot
        try:
            source_snapshot = ExportSourceSnapshot(self, cancel_check=cancel_check)
            with PCMSourceStore(self.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
                chunks_with_audio, skipped = self._load_chunks_with_audio(
                    cancel_check=cancel_check, chunks=source_snapshot.chunks,
                    progress_callback=_loading_progress(progress_callback),
                    segment_transform=sources.save_segment)
                if not chunks_with_audio:
                    return False, "No audio segments found"

                # Phase 1 — Compute timeline
                pause_ms, same_speaker_pause_ms = source_snapshot.pause_defaults
                decoded = ((chunk, sources.load_segment(segment)) for chunk, segment in chunks_with_audio)
                timeline = []
                for chunk, segment, start_ms in iter_timeline(
                        decoded, pause_ms, same_speaker_pause_ms, cancel_check=cancel_check):
                    timeline.append((chunk, sources.save_segment(segment), start_ms))
                    del segment

                if not timeline:
                    return False, "No audio segments found"

                # Total duration = last chunk's start + its length
                _, last_seg, last_start = timeline[-1]
                total_duration_ms = last_start + get_audio_duration_ms(last_seg)

                # Phase 2 — Group once, retaining only the already-loaded segments.
                speaker_chunks = {}
                for chunk, segment, start_ms in timeline:
                    speaker_chunks.setdefault(chunk["speaker"], []).append((segment, start_ms))
                speakers_ordered = list(speaker_chunks)

                # Phase 3 — Build LOF and labels content
                speaker_filenames = {}
                used_filenames = set()
                for speaker in speakers_ordered:
                    base_name = sanitize_filename(speaker)
                    safe_name = base_name
                    suffix = 2
                    while safe_name in used_filenames:
                        safe_name = f"{base_name}_{suffix}"
                        suffix += 1
                    speaker_filenames[speaker] = safe_name
                    used_filenames.add(safe_name)

                lof_lines = []
                for speaker in speakers_ordered:
                    lof_lines.append(f'file "{speaker_filenames[speaker]}.wav"')
                lof_content = "\n".join(lof_lines) + "\n"

                label_lines = []
                for chunk, segment, start_ms in timeline:
                    start_sec = start_ms / 1000.0
                    end_sec = (start_ms + get_audio_duration_ms(segment)) / 1000.0
                    text_preview = chunk.get("text", "")[:80]
                    label = f"[{chunk['speaker']}] {text_preview}"
                    # Audacity labels are tab-separated, one per line - a tab or newline
                    # inside the text would add a phantom column or split the row.
                    label = label.replace("\t", " ").replace("\r", " ").replace("\n", " ")
                    label_lines.append(f"{start_sec:.6f}\t{end_sec:.6f}\t{label}")
                labels_content = "\n".join(label_lines) + "\n"

                # Phase 4 — Zip everything to a temp path, then atomically replace, so a
                # failure mid-write can't leave a truncated zip the download route serves
                # as valid (or clobber a previous good export with garbage).
                zip_path = os.path.join(self.root_dir, "audacity_export.zip")
                staging = create_export_staging(self.root_dir, 'audacity')
                tmp_zip = os.fspath(staging.path / "audacity_export.zip")
                track_shapes = {}
                try:
                    ensure_audio_export_active(cancel_check)
                    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr("project.lof", lof_content)
                        zf.writestr("labels.txt", labels_content)

                        for speaker in speakers_ordered:
                            if progress_callback:
                                progress_callback(f"Writing track: {speaker}")
                            ensure_audio_export_active(cancel_check)
                            entries = speaker_chunks[speaker]
                            plan = get_track_wav_plan(entries, total_duration_ms, cancel_check)
                            filename = speaker_filenames[speaker] + '.wav'
                            shape = plan if plan is not None else get_track_pcm_plan(
                                entries, total_duration_ms, cancel_check, legacy=True)
                            if shape is None:
                                raise ValueError('Audacity track has no independent PCM frame plan.')
                            track_shapes[filename] = shape
                            if plan is not None:
                                layout, frames = plan
                                member = zipfile.ZipInfo(f"{speaker_filenames[speaker]}.wav", time.localtime()[:6])
                                member.compress_type = zf.compression
                                member._compresslevel = zf.compresslevel
                                member.file_size = 44 + frames * layout[0] * layout[2]
                                with zf.open(member, "w") as stream:
                                    if get_streamable_layout([segment for segment, _ in entries]) is None:
                                        write_track_wav(stream, entries, total_duration_ms, plan, cancel_check,
                                                        spool_directory=self.root_dir)
                                    else:
                                        write_track_wav(stream, entries, total_duration_ms, plan, cancel_check)
                                continue
                            track_builder = AudioSegmentBuilder(AudioSegment.empty())
                            for kind, value in iter_track_pieces(entries, total_duration_ms, cancel_check):
                                ensure_audio_export_active(cancel_check)
                                if kind == 'silence':
                                    track_builder.append(AudioSegment.silent(duration=value))
                                else:
                                    track_builder.append(sources.load_segment(value))

                            track = track_builder.finish()
                            del track_builder
                            if get_pcm_shape(track) != shape:
                                raise ValueError('Audacity track differs from its independent PCM frame plan.')
                            safe_name = speaker_filenames[speaker]
                            with io.BytesIO() as wav_buffer:
                                track.export(wav_buffer, format="wav")
                                ensure_audio_export_active(cancel_check)
                                zf.writestr(f"{safe_name}.wav", wav_buffer.getvalue())
                            del track
                    sources.close()
                    quality_report = validate_audacity_export(tmp_zip, track_shapes,
                        {'project.lof': lof_content.encode('utf-8'),
                         'labels.txt': labels_content.encode('utf-8')}, cancel_check, progress_callback)
                    ensure_export_stage_current(tmp_zip, quality_report, cancel_check)
                    source_snapshot.verify_sources()
                    with source_snapshot.ensure_publication(tmp_zip, quality_report):
                        from project_scope_exports import publish_export_with_receipt
                        publish_export_with_receipt(self.root_dir, tmp_zip, zip_path,
                            quality_report.get('sha256'),
                            lambda: os.replace(tmp_zip, zip_path),
                            expected_version=quality_report.get('file_version'))
                    notify_completed_export(zip_path, 'audacity_export.zip', quality_report,
                                            export_quality_callback)
                finally:
                    try:
                        staging.finish(remove=True)
                    except OSError as error:
                        logging.getLogger('AlexandriaUI').warning(
                            'Audacity export staging cleanup failed: %s', type(error).__name__)

                if skipped:
                    return True, f"{zip_path} ({skipped} chunk(s) skipped — missing/corrupt audio)"
                return True, zip_path
        except ExportCancelled:
            return False, "Export cancelled"

    def merge_m4b(self, per_chunk_chapters=False, metadata=None, cancel_check=None, progress_callback=None,
                  mastering=None, mastering_callback=None, export_quality=None, export_quality_callback=None,
                  source_cover=None, expected_book_token=None, *, expected_editor_revision=None):
        """Merge audio chunks into an M4B audiobook with chapter markers.

        Args:
            per_chunk_chapters: If True, each chunk is a chapter. If False,
                detect chapter headings and group chunks into sections.
            metadata: Optional dict with keys: title, author, narrator, year,
                description, cover_path (absolute path to cover image).

        Returns:
            tuple: (success: bool, message: str)
        """
        from export_quality import (get_export_quality_options, get_pcm_export_encoding_plan,
            get_admitted_export_report, ensure_export_stage_current, notify_completed_export)
        from export_publication import ExportSourceSnapshot
        quality_options = get_export_quality_options(export_quality)
        _reclaim_export_staging(self.root_dir)
        metadata = copy.deepcopy(metadata or {})
        from m4b_metadata import get_m4b_tags, get_m4b_source_chapters, get_m4b_metadata_text
        tags = get_m4b_tags(metadata)
        cleanup = []
        publication = ExitStack()
        staging = None
        try:
            staging = create_export_staging(self.root_dir, 'm4b')
            cover_path = metadata.get('cover_path') or ''
            from m4b_publication import ensure_m4b_publication
            resolved = publication.enter_context(ensure_m4b_publication(self.root_dir, cover_path,
                source_cover, expected_book_token, cancel_check))
            cover_path = resolved['cover_path']
            source_snapshot = ExportSourceSnapshot(self, cancel_check=cancel_check,
                additional_sources=([cover_path] if cover_path else []) + list(resolved['expected_sources']),
                expected_editor_revision=expected_editor_revision)
            captured_cover = source_snapshot.identities.get(cover_path) if cover_path else None
            if cover_path and captured_cover is None:
                raise ValueError('Selected M4B cover is missing before source capture')
            selected_digest = resolved.get('cover_sha256')
            if selected_digest is not None:
                if captured_cover is None or captured_cover['sha256'] != selected_digest:
                    raise ValueError('Selected source cover changed before M4B source capture')
            if any(path not in source_snapshot.identities or source_snapshot.identities[path] != identity
                   for path, identity in resolved['expected_sources'].items()):
                raise ValueError('Publication source changed before M4B source capture')
            with PCMSourceStore(self.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
                chunks_with_audio, skipped = self._load_chunks_with_audio(cancel_check=cancel_check,
                        progress_callback=_loading_progress(progress_callback),
                        segment_transform=sources.save_segment, chunks=source_snapshot.chunks)
                if not chunks_with_audio:
                    return False, "No audio segments found"

                # Phase 1 — Compute timeline
                pause_ms, same_speaker_pause_ms = source_snapshot.pause_defaults
                decoded = ((chunk, sources.load_segment(segment)) for chunk, segment in chunks_with_audio)
                timeline = []
                for chunk, segment, start_ms in iter_timeline(
                        decoded, pause_ms, same_speaker_pause_ms, cancel_check=cancel_check):
                    timeline.append((chunk, sources.save_segment(segment), start_ms))
                    del segment

                if not timeline:
                    return False, "No audio segments found"

                # Assemble using the exact post-trim source clock, including
                # incremental prefix resampling and fractional-ms pauses.
                audio_segments = [seg for _, seg, _ in timeline]
                speakers = [chunk["speaker"] for chunk, _, _ in timeline]
                pause_overrides = [chunk.get("pause_after") for chunk, _, _ in timeline]

                temp_wav = str(staging.path / 'output.wav')
                meta_path = str(staging.path / 'meta.txt')
                output_path = os.path.join(self.root_dir, "audiobook.m4b")
                pending_output = str(staging.path / 'audiobook.m4b')

                cleanup = [temp_wav, meta_path]

                pcm_plans = []
                duration_ms = write_combined_wav(audio_segments, speakers, temp_wav,
                    pause_ms, same_speaker_pause_ms, pause_overrides, cancel_check,
                    source_store=sources, pcm_plan_callback=pcm_plans.append)
                if duration_ms is None:
                    print("  M4B: compatibility fallback (whole-buffer assembly)")
                    legacy_segments = [sources.load_segment(segment) for segment in audio_segments]
                    final_audio, pcm_plan = _get_legacy_export_audio(legacy_segments, speakers,
                        pause_ms, same_speaker_pause_ms, pause_overrides, cancel_check)
                    _export_audio_segment(final_audio, temp_wav, "wav", cancel_check=cancel_check)
                else:
                    if len(pcm_plans) != 1:
                        raise ValueError('WAV assembler did not provide an independent source-frame plan.')
                    pcm_plan = pcm_plans[0]
                groups = self._chapter_groups([chunk for chunk, _, _ in timeline], per_chunk_chapters)
                chapters = get_m4b_source_chapters(pcm_plan, groups, len(timeline))
                quality_plan = get_pcm_export_encoding_plan(pcm_plan, format_name='m4b',
                    options=quality_options, chapters=chapters, chapter_time_base=1, expected_tags=tags)
                print(f"  M4B: {len(chapters)} chapters")
                sources.close()

            ensure_audio_export_active(cancel_check)
            # Phase 4 — Write FFmpeg metadata file with book metadata
            with open(meta_path, "w", encoding="utf-8") as f:
                f.write(get_m4b_metadata_text(tags, chapters, self._escape_ffmeta))

            # Phase 5 — FFmpeg: WAV + chapters → M4B (AAC)
            has_cover = captured_cover is not None

            cmd = ["ffmpeg", "-y", "-i", temp_wav]
            if has_cover:
                cmd += ["-i", cover_path]
            cmd += ["-i", meta_path, "-map_metadata", "2" if has_cover else "1"]
            # Map audio stream
            cmd += ["-map", "0:a"]
            if has_cover:
                # Map cover as attached picture
                cmd += ["-map", "1:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
            from m4b_encode import encode_m4b, get_m4b_encode_timeout
            export_duration = pcm_plan['frames'] / pcm_plan['frame_rate']
            export_timeout = get_m4b_encode_timeout(export_duration)
            mastering_before = None
            if mastering is not None:
                from audio_mastering import get_loudness_measurements, get_mastering_filter
                mastering_before = get_loudness_measurements(
                    ['-i', temp_wav], mastering, cancel_check, timeout=export_timeout)
                cmd += ['-af', get_mastering_filter(mastering, mastering_before)]
            cmd += ['-ar', str(quality_plan['sample_rate']), '-ac', str(quality_plan['channels'])]
            cmd += [
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                "-f", "mp4",
                pending_output
            ]
            result, stderr = encode_m4b(
                cmd, export_duration, cancel_check, progress_callback,
                timeout=export_timeout)
            if result != 0:
                if progress_callback:
                    progress_callback(f"FFmpeg failed (exit {result}, {len(stderr)} stderr chars)")
                print(f"FFmpeg failed (exit {result}, {len(stderr)} stderr chars)")
                return False, f"FFmpeg failed (exit {result})"
            mastering_report = None
            if mastering_before is not None:
                from audio_mastering import get_mastering_report
                mastering_report = get_mastering_report(
                    pending_output, mastering, mastering_before, stderr, cancel_check,
                    timeout=export_timeout)
            quality_report = get_admitted_export_report(pending_output, quality_plan,
                cancel_check=cancel_check, progress_callback=progress_callback)
            from m4b_cover import ensure_m4b_output_cover
            cover_identity = ensure_m4b_output_cover(pending_output,
                captured_cover['sha256'] if captured_cover is not None else None, cancel_check)
            if any(quality_report[key] != cover_identity[key]
                   for key in ('sha256', 'file_version', 'output_bytes')):
                raise ValueError('M4B changed after cover validation.')
            ensure_export_stage_current(pending_output, quality_report, cancel_check)
            source_snapshot.verify_sources()
            with source_snapshot.ensure_publication(pending_output, quality_report):
                from project_scope_exports import publish_export_with_receipt
                def replace():
                    if replace_export_output(pending_output, output_path,
                            cancel_check=ensure_audio_generation_commit_active) is False:
                        raise AudioGenerationCancelled()
                publish_export_with_receipt(self.root_dir, pending_output, output_path,
                    quality_report.get('sha256'), replace,
                    expected_version=quality_report.get('file_version'))
            quality_report = {**quality_report, 'skipped_chunks': skipped}
            notify_completed_export(output_path, 'audiobook.m4b', quality_report, export_quality_callback)
            if mastering_report and mastering_callback:
                try:
                    mastering_callback({**mastering_report, 'file': 'audiobook.m4b'})
                except Exception:
                    logging.getLogger('AlexandriaUI').warning(
                        'M4B was published, but its mastering callback failed.')

        except ExportCancelled:
            return False, "Export cancelled"

        finally:
            # Only the unpublished staging output is ever removed here; a prior
            # complete audiobook remains available when an encode fails.
            for tmp in cleanup:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
            try:
                if staging is not None:
                    try:
                        staging.finish(remove=True)
                    except OSError as error:
                        logging.getLogger('AlexandriaUI').warning(
                            'M4B export staging cleanup failed: %s', type(error).__name__)
            finally:
                try:
                    publication.close()
                except OSError:
                    logging.getLogger('AlexandriaUI').warning(
                        'M4B source-cover temporary files could not be removed.')

        if skipped:
            return True, f"audiobook.m4b ({skipped} chunk(s) skipped — missing/corrupt audio)"
        return True, "audiobook.m4b"

    @staticmethod
    def _escape_ffmeta(text):
        """Escape special characters for FFmpeg metadata format."""
        from m4b_metadata import escape_m4b_metadata
        return escape_m4b_metadata(text)

    def _chapter_groups(self, chunks, per_chunk_chapters):
        """Chapter boundaries from headings and narrator fragments: list of
        (title, first_index, last_index) over `chunks`. The one place chapter
        structure is decided, shared by the M4B export and the per-chapter
        export (and by filename previews, which have no audio to hand).
        """
        if per_chunk_chapters:
            return [(f"[{c['speaker']}] {c.get('text', '')[:80]}", i, i)
                    for i, c in enumerate(chunks)]

        # Smart grouping: detect chapter headings
        heading_indices = []
        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "").strip()
            source_start = get_chunk_chapter_start(chunk)
            # Preserve explicit headings and unquoted narrator titles, while
            # keeping short dialogue and complete sentences in their chapter.
            if (get_speaker(chunk).upper() == "NARRATOR" and text
                    and chunk.get("spoken") is not True
                    and source_start is not False
                    and '"' not in text
                    and (source_start is True or is_smart_chapter_text(text))
                    # A stored source flag can predate the look-alike rule;
                    # a keyword heading is never a look-alike.
                    and (is_keyword_chapter_heading(text) or not is_heading_lookalike(text))):
                heading_indices.append(i)
        # Adjacent untitled candidates are a status window, a list or a table of
        # contents, not consecutive chapter starts (#1921). Keyword headings stay.
        weak = {i for i in heading_indices
                if not is_keyword_chapter_heading(chunks[i].get("text", ""))}
        heading_indices = [i for i in heading_indices
                           if i not in weak or (i - 1 not in weak and i + 1 not in weak)]

        # No headings: the whole script is one chapter. One chapter per line is
        # still available on request through per_chunk_chapters (#1921).
        if not heading_indices:
            print("  Chapters: no chapter headings detected; the whole script is one chapter")
            return [("Chapter 1", 0, len(chunks) - 1)] if chunks else []

        groups = []
        # Pre-heading chunks → "Introduction"
        if heading_indices[0] > 0:
            groups.append(("Introduction", 0, heading_indices[0] - 1))
        # Each heading starts a chapter that runs until the next heading
        for idx, head_i in enumerate(heading_indices):
            title = chunks[head_i].get("text", "").strip()
            if len(title) > 120:
                title = title[:117] + "..."
            last = (heading_indices[idx + 1] - 1 if idx + 1 < len(heading_indices)
                    else len(chunks) - 1)
            groups.append((title, head_i, last))
        return groups

    def _build_m4b_chapters(self, timeline, per_chunk_chapters):
        """Build chapter list from timeline entries.

        Returns:
            list of (title, start_ms, end_ms) tuples
        """
        chunks = [chunk for chunk, _, _ in timeline]
        chapters = []
        for title, first, last in self._chapter_groups(chunks, per_chunk_chapters):
            start_ms = timeline[first][2]
            end_ms = timeline[last][2] + get_audio_duration_ms(timeline[last][1])
            chapters.append((title, start_ms, end_ms))
        return chapters

    def get_chapter_audio(self, pairs, pause_defaults, cancel_check=None):
        """Render one chapter using the same pauses for full and changed exports."""
        pause_ms, same_speaker_pause_ms = pause_defaults
        return combine_audio_with_pauses(
            [segment for _, segment in pairs],
            [chunk["speaker"] for chunk, _ in pairs],
            pause_ms, same_speaker_pause_ms,
            [chunk.get("pause_after") for chunk, _ in pairs],
            cancel_check=cancel_check)

    def _get_book_chapter_groups(self, book, chunks, per_chunk_chapters):
        """Chapters numbered by the whole book, mapped onto the rows being exported.

        `chunks` is the in-order subset of `book` that has audio, as the same row
        objects. Returns (book_index, title, first, last, missing) for each chapter
        holding at least one of those rows: first/last are positions in `chunks`,
        and missing counts the chapter's non-empty lines that are not among them.
        Numbering by the book keeps chapter 500 named 500 while chapters 1-499
        have no audio yet, and matches the Editor's chapter numbers (#1921).

        Rows are matched by identity: every caller passes rows taken from the one
        `book` list (ExportSourceSnapshot copies the chunks once; the decoders and
        iter_timeline pass those same dicts through). A reload or copy in between
        is refused rather than guessed at.
        """
        positions = {id(row): position for position, row in enumerate(book)}
        located = [positions.get(id(row)) for row in chunks]
        if None in located or any(b <= a for a, b in pairwise(located)):
            raise ValueError("Chapter rows changed during export. Retry the export.")
        present = set(located)
        groups, cursor = [], 0
        for book_index, (title, first, last) in enumerate(self._chapter_groups(book, per_chunk_chapters)):
            start = cursor
            while cursor < len(located) and located[cursor] <= last:
                cursor += 1
            if cursor == start:
                continue
            missing = sum(1 for position in range(first, last + 1)
                          if position not in present and book[position].get("text", "").strip())
            groups.append((book_index, title, start, cursor - 1, missing))
        return groups

    def _get_chapter_export_plans(self, chunks, options, pause_defaults,
                                  get_source_fingerprint=None, *, book):
        """Plan shared names, source ranges and fingerprints without publication.

        A plan's index and number are its chapter's place in `book`; its chunk
        range is a position range in `chunks`, the rows with audio."""
        groups = self._get_book_chapter_groups(book, chunks, options["per_chunk_chapters"])
        filenames = build_chapter_filenames(
            [(title, first, last) for _, title, first, last, _ in groups],
            options["template"], options["format"], padding=options["padding"],
            book_name=options["book_name"], series_name=options["series_name"],
            volume_number=options["volume_number"],
            numbers=[book_index + 1 for book_index, *_ in groups])
        plans = [{"index": book_index, "number": book_index + 1, "title": title,
                 "file": filenames[position], "chunks": [first, last],
                 "fingerprint": self._chapter_fingerprint(
                     chunks[first:last + 1], pause_defaults)}
                for position, (book_index, title, first, last, _) in enumerate(groups)]
        if get_source_fingerprint is not None:
            for plan in plans:
                first, last = plan['chunks']
                plan['source_fingerprint'] = get_source_fingerprint(chunks[first:last + 1])
        if options.get('mastering') is not None:
            for plan in plans:
                plan['fingerprint'] = hashlib.sha256(json.dumps(
                    [plan['fingerprint'], options['mastering']], sort_keys=True).encode()).hexdigest()[:16]
                plan['mastering_settings'] = options['mastering']
        return plans

    def _apply_chapter_export_plans(self, plans, chunks, options, pause_defaults,
                                    previous, chapters, changed_only, get_pairs,
                                    durations=None, progress_callback=None,
                                    cancel_check=None, source_check=None, *, source_snapshot,
                                    get_current_quality_plan=None):
        """Stage the selected set, then publish it with rollback on failure."""
        out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
        os.makedirs(out_dir, exist_ok=True)
        with file_lock(os.path.join(self.root_dir, ".chapter-export")):
            _reclaim_export_staging(self.root_dir)
            # Another export can replace the manifest between planning and this lock.
            manifest_path = os.path.join(out_dir, "manifest.json")
            if os.path.lexists(manifest_path):
                manifest = safe_load_json(manifest_path, None, raise_on_recursion=True)
                if chapters is not None:
                    rows = get_chapter_export_rows(manifest)
                    if (not isinstance(manifest, dict) or
                            not isinstance(manifest.get("chapters"), list) or
                            len(rows) != len(manifest["chapters"])):
                        return False, ("Chapter export manifest is invalid; export all chapters "
                                       "without a selection to rebuild it.")
                    if get_current_chapter_rows(manifest) != previous:
                        return False, "Chapter exports changed while preparing this selection. Retry the export."
            staging = create_export_staging(out_dir, 'chapter')
            staging_dir = str(staging.path)
            retain_backup = False
            try:
                publication_outputs = []
                result = self._stage_chapter_export_plans(
                    plans, chunks, options, pause_defaults, previous, chapters,
                    changed_only, get_pairs, durations, progress_callback,
                    cancel_check, staging_dir, publication_outputs, get_current_quality_plan)
                if not result or not result[0]:
                    return result
                from export_quality import get_export_file_identity, ensure_export_stage_current
                # Final byte proofs precede every publication lock. Retained
                # chapters participate in the same set admission as new files.
                for path, report in publication_outputs:
                    ensure_export_stage_current(path, report, cancel_check)
                manifest_path = os.path.join(staging_dir, 'manifest.json')
                publication_outputs.append((manifest_path,
                    get_export_file_identity(manifest_path, cancel_check)))
                outputs = dict(publication_outputs)
                if source_check is not None:
                    source_check()
                source_snapshot.verify_sources()
                ensure_audio_export_active(cancel_check)
                backup_dir = os.path.join(staging_dir, "old")
                os.mkdir(backup_dir)
                # Publish only admitted outputs. Nested encoder registries and
                # other staging metadata are not chapter deliverables.
                names = sorted(os.path.basename(path) for path in outputs
                               if os.path.dirname(path) == staging_dir
                               and path != manifest_path)
                sources = [os.path.join(staging_dir, name) for name in names] + [manifest_path]

                def publish(name):
                    source = os.path.join(staging_dir, name)
                    target = os.path.join(out_dir, name)
                    report = outputs.pop(source)
                    outputs[target] = publish_export_set_member(self.root_dir, members[name], report)

                from project_scope_exports import (
                    ExportCommitUncertain, ExportSetChanged, publish_export_set_member,
                    get_export_set_cleanup_pending_detail,
                    get_export_set_rollback_pending_detail, recover_failed_export_set,
                    preflight_export_publication_batch, read_publication_journal,
                    read_set_journal, record_export_publication,
                    write_set_journal)
                with source_snapshot.ensure_publication_transaction(outputs) as admit:
                    preflight_export_publication_batch(self.root_dir,
                        [os.path.join(out_dir, name) for name in names]
                        + [os.path.join(out_dir, 'manifest.json')])
                    _targets = ([os.path.join(out_dir, name) for name in names]
                                + [os.path.join(out_dir, 'manifest.json')])
                    _backups = ([os.path.join(backup_dir, name) for name in names]
                                + [os.path.join(backup_dir, 'manifest.json')])
                    if (read_publication_journal(self.root_dir) is not None
                            or read_set_journal(self.root_dir) is not None):
                        raise ValueError('An unresolved export set is pending; retry after recovery.')
                    write_set_journal(self.root_dir, _targets, _backups,
                        staged=[outputs[source] for source in sources], sources=sources)
                    members = {Path(member['target']).name: member
                               for member in read_set_journal(self.root_dir)['members']}
                    try:
                        with admit():
                            for name in names:
                                publish(name)
                        # No chunk lock is held during this predicate. Exact
                        # owner queries reuse this short transaction's lease.
                        ensure_audio_export_active(cancel_check)
                        with admit():
                            publish('manifest.json')
                        ensure_audio_generation_commit_active()
                        for target in _targets:
                            report = outputs.get(target, {})
                            digest = report.get('sha256')
                            if isinstance(digest, str):
                                record_export_publication(self.root_dir, target, digest,
                                    report.get('file_version'), export_set=True)
                        # The whole set is reversible until this durable commit;
                        # a cancel or replaced claim acknowledged during the
                        # member moves or receipt recording must refuse it.
                        ensure_audio_generation_commit_active()
                        retain_backup = not write_set_journal(
                            self.root_dir, _targets, _backups, committed=True,
                            commit_check=ensure_audio_generation_commit_active)
                    except ExportCommitUncertain:
                        retain_backup = True
                        raise
                    except BaseException as error:
                        try:
                            retain_backup = not recover_failed_export_set(self.root_dir, staging_dir)
                        except BaseException:
                            retain_backup = True
                            raise
                        if isinstance(error, (ExportCancelled, AudioGenerationCancelled)):
                            if not retain_backup:
                                return False, "Export cancelled"
                            # The undo did not finish; the intent journal and
                            # backups remain fenced. Report the phase-specific
                            # pending state, not an ordinary cancellation (F04).
                            return False, get_export_set_rollback_pending_detail(staging_dir)
                        if isinstance(error, ExportSetChanged):
                            return False, str(error)
                        raise
                if retain_backup:
                    return False, get_export_set_cleanup_pending_detail(staging_dir)
                return result
            except ExportCancelled:
                return False, "Export cancelled"
            finally:
                try:
                    staging.finish(remove=not retain_backup)
                except OSError as error:
                    logging.getLogger('AlexandriaUI').warning(
                        'Chapter export staging cleanup failed: %s', type(error).__name__)

    def _stage_chapter_export_plans(self, plans, chunks, options, pause_defaults,
                                    previous, chapters, changed_only, get_pairs,
                                    durations, progress_callback, cancel_check,
                                    staging_dir, publication_outputs, get_current_quality_plan=None):
        """Write selected plans and one manifest with shared absolute offsets."""
        from audio_mastering import get_audio_sha256
        from chapter_export_quality import (get_chapter_pcm_plan, get_chapter_quality_plan,
            ensure_chapter_piece_matches_plan, get_recorded_chapter_quality_plan, get_chapter_plan_duration_ms)
        from export_quality import get_admitted_export_report
        available = {plan["index"] for plan in plans}
        try:
            wanted = available if chapters is None else set(get_chapter_selection(chapters, available))
        except ValueError as exc:
            return False, str(exc)
        out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
        rows, written, reused, cursor = [], 0, 0, 0
        for position, plan in enumerate(plans):
            if cancel_check and cancel_check():
                return False, "Export cancelled"
            index = plan["index"]
            first, last = plan["chunks"]
            if position:
                previous_last = plans[position - 1]["chunks"][1]
                cursor += get_pause_duration_ms(
                    chunks[previous_last], chunks[first], *pause_defaults)
            old = previous.get(index)
            old_duration = get_chapter_reuse_duration(plan, old, wanted, changed_only, out_dir)
            if old_duration is not None:
                try:
                    path = os.path.join(out_dir, old["file"])
                    digest = get_audio_sha256(path, cancel_check)
                    output_bytes = os.path.getsize(path)
                    if digest != get_chapter_output_digest(old):
                        old_duration = None
                except OSError:
                    old_duration = None
            if old_duration is not None:
                quality_plan = get_recorded_chapter_quality_plan(old, options['export_quality'])
                if (quality_plan is None and get_current_quality_plan is not None
                        and get_chapter_reuse_duration(plan, old, {index}, True, out_dir) is not None):
                    quality_plan = get_current_quality_plan(first, last)
                if quality_plan is None:
                    old_duration = None
            if old_duration is not None:
                quality_report = get_admitted_export_report(path, quality_plan,
                    old.get('export_quality_report'), cancel_check, progress_callback)
                if quality_report['sha256'] != digest or quality_report['output_bytes'] != output_bytes:
                    raise ValueError('Retained chapter changed during quality admission. Retry the export.')
                row, duration = dict(old), old_duration
                duration = get_chapter_plan_duration_ms(quality_plan)
                row.update(output_sha256=digest, output_bytes=output_bytes,
                           export_quality_plan=quality_plan, export_quality_report=quality_report)
                publication_outputs.append((path, quality_report))
                if index in wanted:
                    reused += 1
            elif index in wanted:
                pairs, skipped = get_pairs(first, last)
                if skipped or not pairs:
                    lines = get_skipped_chapter_lines(chunks, first, last, pairs)
                    where = ""
                    if lines:
                        word = "lines" if len(lines) > 1 else "line"
                        shown = ", ".join(lines[:5]) + (", ..." if len(lines) > 5 else "")
                        where = f" ({word} {shown})"
                    return False, (f"Chapter {plan['number']} has missing or corrupt audio "
                                   f"that could not be decoded{where}; regenerate it before exporting.")
                try:
                    # get_chapter_audio always assembles the whole chapter, so
                    # the same finite ceiling applies before any trimmed copy
                    # is materialized. The untrimmed plan is a safe upper bound.
                    upper = get_combined_source_plan(
                        [segment for _, segment in pairs],
                        [chunk['speaker'] for chunk, _ in pairs],
                        *pause_defaults,
                        [chunk.get('pause_after') for chunk, _ in pairs],
                        cancel_check)
                    if upper is None:
                        raise ValueError(
                            'Chapter sources have no independent PCM frame plan; '
                            'convert them to ordinary PCM or split the chapter.')
                    ensure_legacy_pcm_allowed(upper)
                    pcm_plan = get_chapter_pcm_plan(pairs, pause_defaults, cancel_check)
                    if pcm_plan is not None:
                        ensure_legacy_pcm_allowed(pcm_plan)
                    quality_plan = get_chapter_quality_plan(pcm_plan, options['format'], options['export_quality'])
                    piece = self.get_chapter_audio(pairs, pause_defaults, cancel_check)
                    ensure_chapter_piece_matches_plan(piece, pcm_plan)
                    duration = get_chapter_plan_duration_ms(quality_plan)
                    if progress_callback:
                        progress_callback(
                            f"Writing chapter {plan['number']} ({position + 1}/{len(plans)})")
                    kwargs = {"bitrate": MP3_BITRATE} if options["format"] == "mp3" else {}
                    quality_reports = []
                    mastering_report = _export_audio_segment(
                        piece, os.path.join(staging_dir, plan["file"]), options["format"],
                        cancel_check=cancel_check, quality_plan=quality_plan, quality_callback=quality_reports.append, **kwargs,
                        **({"mastering": options["mastering"]} if options.get("mastering") is not None else {}))
                except ExportCancelled:
                    return False, "Export cancelled"
                del piece
                row = dict(plan)
                if mastering_report:
                    row["mastering_report"] = mastering_report
                path = os.path.join(staging_dir, plan["file"])
                quality_report = get_admitted_export_report(path, quality_plan,
                    quality_reports[-1] if quality_reports else None, cancel_check, progress_callback)
                row.update(output_sha256=quality_report['sha256'], output_bytes=quality_report['output_bytes'],
                           export_quality_plan=quality_plan, export_quality_report=quality_report)
                publication_outputs.append((path, quality_report))
                written += 1
            else:
                if old is not None:
                    return False, (f"Chapter {plan['number']} has an invalid or unverified retained output; "
                                   "select it for export or export all chapters to rebuild its independent frame proof.")
                if durations is None:
                    return False, (f"Chapter {plan['number']} has no retained export and no computed "
                                   "duration; export all chapters to rebuild the chapter manifest.")
                row, duration = None, durations[position]
            if row is not None:
                row["duration_ms"] = duration
                row["start_ms"], row["end_ms"] = cursor, cursor + duration
                rows.append(row)
            cursor += duration

        # Selected new filenames can collide with filenames retained from an
        # older plan even when the new plan itself has unique names.  Reject
        # before publishing anything, or a retained chapter would be replaced.
        filenames = [row["file"].casefold() for row in rows]
        if len(filenames) != len(set(filenames)):
            return False, "Chapter filenames collide with retained exports; export all chapters or choose a different filename template"
        atomic_json_write({**options, "chapters": rows},
                          os.path.join(staging_dir, "manifest.json"), allow_nonatomic_fallback=False)
        note = f"{written} chapter file(s) written"
        if reused:
            note += f", {reused} unchanged and kept"
        return True, note

    def _export_changed_chapters(self, chunks, options, chapters,
                                 progress_callback=None, cancel_check=None, *, source_snapshot):
        """Return None for incomplete/old exports, otherwise decode changed groups only."""
        if not chunks:
            return None
        for chunk in chunks:
            path = chunk.get("audio_path")
            try:
                full_path = self.get_chunk_audio_path(path) if path else ""
            except ValueError:
                return None
            if not path or not os.path.isfile(full_path):
                return None
        out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
        manifest = safe_load_json(os.path.join(out_dir, "manifest.json"), {}, raise_on_recursion=True)
        if manifest.get("chapter_plan_version") != options["chapter_plan_version"]:
            return None
        previous = get_current_chapter_rows(manifest)
        pause_defaults = source_snapshot.pause_defaults
        try:
            plans = self._get_chapter_export_plans(chunks, options, pause_defaults,
                                                   book=source_snapshot.chunks)
        except ValueError as exc:
            return False, str(exc)
        for plan in plans:
            old = previous.get(plan["index"])
            if not old or not os.path.isfile(os.path.join(out_dir, old["file"])):
                return None
            try:
                if int(old["start_ms"]) < 0 or int(old["end_ms"]) < int(old["start_ms"]):
                    return None
            except (KeyError, TypeError, ValueError):
                return None

        def get_pairs(first, last):
            return self._load_chunks_with_audio(
                cancel_check=cancel_check, chunks=chunks[first:last + 1])

        return self._apply_chapter_export_plans(
            plans, chunks, options, pause_defaults, previous, chapters, True,
            get_pairs, progress_callback=progress_callback, cancel_check=cancel_check,
            source_snapshot=source_snapshot)

    def export_chapters(self, *args, mastering=None, mastering_callback=None,
                        export_quality=None, export_quality_callback=None, **kwargs):
        from export_quality import notify_completed_export
        result = self._export_chapters(*args, **kwargs, mastering=mastering,
                                       export_quality=export_quality)
        if result and result[0] and (mastering_callback or export_quality_callback):
            manifest = safe_load_json(os.path.join(self.root_dir, CHAPTER_EXPORT_DIR, 'manifest.json'), {},
                                      raise_on_recursion=True)
            for row in get_chapter_export_rows(manifest):
                filename = CHAPTER_EXPORT_DIR + '/' + row['file']
                report = row.get('export_quality_report')
                if report and export_quality_callback:
                    notify_completed_export(os.path.join(self.root_dir, filename), filename,
                                            report, export_quality_callback)
                report = row.get('mastering_report')
                if report and mastering_callback:
                    try:
                        mastering_callback({**report, 'file': filename})
                    except Exception:
                        logger.warning('Chapters were published, but their mastering callback failed.')
        return result

    def _export_chapters(self, fmt="mp3", per_chunk_chapters=False,
                        template=DEFAULT_CHAPTER_TEMPLATE, padding=2,
                        book_name="", series_name="", volume_number="",
                        chapters=None, changed_only=False,
                        progress_callback=None, cancel_check=None, mastering=None,
                        export_quality=None, *, expected_editor_revision=None):
        """Write selected chapter files and shared source/timing metadata.

        Changed-only exports decode only changed groups when the prior manifest
        is complete and uses the current chapter render/offset plan.
        """
        if fmt not in ("mp3", "wav"):
            return False, f"Unsupported format: {fmt}"
        from export_quality import get_export_quality_options, ExportQualityError
        options = {"export_quality": get_export_quality_options(export_quality), "format": fmt, "template": template, "padding": padding,
                   "per_chunk_chapters": per_chunk_chapters, "book_name": book_name,
                   "series_name": series_name, "volume_number": volume_number,
                   "chapter_plan_version": CHAPTER_PLAN_VERSION}
        if mastering is not None:
            from audio_mastering import get_mastering_options
            options["mastering"] = get_mastering_options(mastering)
        with PCMSourceStore(self.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
            try:
                from export_publication import ExportSourceSnapshot
                source_snapshot = ExportSourceSnapshot(self, cancel_check=cancel_check,
                                                       expected_editor_revision=expected_editor_revision)
                captured_chunks = source_snapshot.chunks
                selected_sources = None
                # Number chapters by the whole book, as preview does, before a
                # decoder can remove rows. Keep order and multiplicity.
                available_rows = []
                for chunk in captured_chunks:
                    ensure_audio_export_active(cancel_check)
                    if self.is_chunk_audio_available(chunk):
                        available_rows.append(chunk)
                book_groups = self._get_book_chapter_groups(
                    captured_chunks, available_rows, per_chunk_chapters)
                if chapters is not None:
                    get_chapter_selection(chapters, {group[0] for group in book_groups})
                    selected_sources = available_rows
                incomplete = [group[0] + 1 for group in book_groups
                              if group[4] and (chapters is None or group[0] in chapters)]

                def finish(result):
                    """Name exported chapters that still have lines without audio."""
                    if not result or not result[0] or not incomplete:
                        return result
                    shown = ", ".join(str(number) for number in incomplete[:20])
                    shown += ", ..." if len(incomplete) > 20 else ""
                    return True, (result[1] + f" Chapter(s) {shown} still have lines with no "
                                  "generated audio; those lines are not in their files.")
                from chapter_timing_cache import ensure_chapter_timing_facts
                indexed = ensure_chapter_timing_facts(
                    self.root_dir, captured_chunks, self.get_chunk_audio_path,
                    self.get_chunk_audio_segment, sources.save_segment, cancel_check,
                    self._get_chapter_decoder_codes(),
                    _loading_progress(progress_callback))
                if indexed is not None:
                    if selected_sources is not None and [row for row, _ in indexed.pairs] != selected_sources:
                        return False, CHAPTER_SELECTION_AUDIO_ERROR
                    return finish(self._export_indexed_chapters(
                        indexed, sources, options, chapters, changed_only,
                        progress_callback, cancel_check, source_snapshot=source_snapshot))
                if changed_only and (selected_sources is None or captured_chunks == selected_sources):
                    incremental = self._export_changed_chapters(
                        captured_chunks, options, chapters, progress_callback, cancel_check,
                        source_snapshot=source_snapshot)
                    if incremental is not None:
                        return finish(incremental)
                pairs, skipped = self._load_chunks_with_audio(
                    cancel_check=cancel_check, chunks=captured_chunks,
                    progress_callback=_loading_progress(progress_callback),
                    segment_transform=sources.save_segment)
                if selected_sources is not None and [row for row, _ in pairs] != selected_sources:
                    return False, CHAPTER_SELECTION_AUDIO_ERROR
                if not pairs:
                    return False, "No audio segments found"
                pause_defaults = source_snapshot.pause_defaults
                decoded = ((chunk, sources.load_segment(segment)) for chunk, segment in pairs)
                timeline = []
                for chunk, segment, start in iter_timeline(
                        decoded, *pause_defaults, cancel_check=cancel_check):
                    timeline.append((chunk, sources.save_segment(segment), start))
                    del segment
                chunks = [chunk for chunk, _, _ in timeline]
                plans = self._get_chapter_export_plans(chunks, options, pause_defaults,
                                                       book=captured_chunks)
                from chapter_export_quality import get_chapter_durations_ms
                durations = get_chapter_durations_ms(plans,
                    [(row, segment) for row, segment, _ in timeline], pause_defaults, cancel_check)
            except ExportCancelled:
                return False, "Export cancelled"
            except (ExportQualityError, RecursionError):
                raise  # A JSONDepthError is a ValueError too, but it must stop the export.
            except ValueError as exc:
                return False, str(exc)
            out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
            os.makedirs(out_dir, exist_ok=True)
            manifest = safe_load_json(os.path.join(out_dir, "manifest.json"), {},
                                      raise_on_recursion=True)
            previous = get_current_chapter_rows(manifest)
            result = self._apply_chapter_export_plans(
                plans, chunks, options, pause_defaults, previous, chapters,
                changed_only and manifest.get("chapter_plan_version") == CHAPTER_PLAN_VERSION,
                lambda first, last: ([(chunk, sources.load_segment(segment))
                                      for chunk, segment in pairs[first:last + 1]], 0), durations,
                progress_callback, cancel_check, source_snapshot=source_snapshot)
            if result and result[0] and skipped:
                result = True, result[1] + f" ({skipped} chunk(s) skipped - missing/corrupt audio)"
            return finish(result)

    def _export_indexed_chapters(self, indexed, sources, options, chapters,
                                  changed_only, progress_callback, cancel_check, *, source_snapshot):
        """Use verified trimmed shapes for offsets, decoding selected groups only."""
        from chapter_timing_cache import read_source_identity
        if not indexed.pairs:
            return False, "No audio segments found"
        pause_defaults = source_snapshot.pause_defaults
        timeline = list(iter_timeline(indexed.pairs, *pause_defaults,
                                      cancel_check=cancel_check, already_trimmed=True))
        chunks = [chunk for chunk, _, _ in timeline]
        plans = self._get_chapter_export_plans(
            chunks, options, pause_defaults,
            lambda selected: indexed.get_source_fingerprint(selected, self.get_chunk_audio_path),
            book=source_snapshot.chunks)
        out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
        manifest = safe_load_json(os.path.join(out_dir, "manifest.json"), {}, raise_on_recursion=True)
        previous = get_current_chapter_rows(manifest)
        from chapter_export_quality import get_chapter_durations_ms
        durations = get_chapter_durations_ms(plans, indexed.pairs, pause_defaults, cancel_check)

        def get_audio(chunk):
            path = self.get_chunk_audio_path(chunk['audio_path'])
            if read_source_identity(path, cancel_check) != indexed.identities[path]:
                raise ValueError('Audio changed after chapter timing was indexed. Retry the export.')
            source = indexed.fresh_sources.get(path)
            return sources.load_segment(source) if source is not None else self.get_chunk_audio_segment(chunk)

        def get_pairs(first, last):
            return self._load_chunks_with_audio(
                cancel_check=cancel_check, chunks=chunks[first:last + 1], audio_provider=get_audio)

        def get_current_quality_plan(first, last):
            from chapter_export_quality import get_chapter_pcm_plan, get_chapter_quality_plan
            pcm_plan = get_chapter_pcm_plan(indexed.pairs[first:last + 1], pause_defaults,
                                            cancel_check, already_trimmed=True)
            return get_chapter_quality_plan(pcm_plan, options['format'], options['export_quality'])

        result = self._apply_chapter_export_plans(
            plans, chunks, options, pause_defaults, previous, chapters,
            changed_only and manifest.get('chapter_plan_version') == CHAPTER_PLAN_VERSION,
            get_pairs, durations, progress_callback, cancel_check,
            source_check=indexed.verify_sources, source_snapshot=source_snapshot,
            get_current_quality_plan=get_current_quality_plan)
        if result is None:
            return False, 'Selected chapter audio could not be decoded; retry the export.'
        if result[0] and indexed.skipped:
            return True, result[1] + f" ({indexed.skipped} chunk(s) skipped - missing/corrupt audio)"
        return result

    def _chapter_fingerprint(self, chunks, pause_defaults=None):
        """What a chapter's audio is made of: each chunk's audio file and its
        size/mtime, plus its pause defaults and overrides. Same fingerprint, same output,
        which is what changed-only export relies on."""
        if pause_defaults is None:
            pause_defaults = self._load_pause_defaults()
        parts = ["pcm-timeline-v2", json.dumps(pause_defaults)]
        for c in chunks:
            path = c.get("audio_path") or ""
            full = self.get_chunk_audio_path(path) if path else ""
            try:
                st = os.stat(full)
                parts.append(f"{path}|{st.st_size}|{st.st_mtime_ns}|{c.get('pause_after')}")
            except OSError:
                parts.append(f"{path}|missing|{c.get('pause_after')}")
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]

    def _get_chapter_decoder_codes(self):
        return (getattr(ProjectManager.get_chunk_audio_segment, '__code__', None),
                getattr(_load_audio_segment, '__code__', None))

    def is_chunk_audio_available(self, chunk):
        """Probe preview candidates without decoding or retaining their PCM.

        Export still decodes each input; a filename preview is not an audio
        integrity certificate. Use ffprobe for formats libsndfile cannot read.
        """
        path = chunk.get("audio_path")
        if not path:
            return False
        try:
            full_path = self.get_chunk_audio_path(path)
            if not os.path.isfile(full_path):
                return False
            import soundfile
            try:
                info = soundfile.info(full_path)
                return info.channels > 0 and info.samplerate > 0
            except (RuntimeError, OSError):
                from audio_channels import get_audio_channel_count
                return get_audio_channel_count(full_path) > 0
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError):
            return False

    def preview_chapter_filenames(self, fmt="mp3", per_chunk_chapters=False,
                                  template=DEFAULT_CHAPTER_TEMPLATE, padding=2,
                                  book_name="", series_name="", volume_number="",
                                  chapters=None, changed_only=False, mastering=None, rows=None):
        """Preview selected chapter files that export would write, excluding reuse.

        `rows` lets a request reuse the rows it already admitted under a
        non-recovering book lock, so a source switch between stages cannot make
        this reader regenerate rows for the new book.
        """
        book = rows if rows is not None else self.load_chunks()
        chunks = [chunk for chunk in book if self.is_chunk_audio_available(chunk)]
        options = {"format": fmt, "per_chunk_chapters": per_chunk_chapters,
                   "template": template, "padding": padding, "book_name": book_name,
                   "series_name": series_name, "volume_number": volume_number}
        if mastering is not None:
            from audio_mastering import get_mastering_options
            options["mastering"] = get_mastering_options(mastering)
        get_source_fingerprint = None
        if changed_only:
            from chapter_timing_cache import get_chapter_source_fingerprinter
            get_source_fingerprint = get_chapter_source_fingerprinter(
                chunks, self.get_chunk_audio_path, None, self._get_chapter_decoder_codes())
        plans = self._get_chapter_export_plans(
            chunks, options, self._load_pause_defaults(), get_source_fingerprint,
            book=book) if chunks else []
        available = {plan["index"] for plan in plans}
        wanted = available if chapters is None else set(get_chapter_selection(chapters, available))
        out_dir = os.path.join(self.root_dir, CHAPTER_EXPORT_DIR)
        manifest = safe_load_json(os.path.join(out_dir, "manifest.json"), {})
        previous = get_current_chapter_rows(manifest)
        changed_only = changed_only and manifest.get("chapter_plan_version") == CHAPTER_PLAN_VERSION
        return [{"number": plan["number"], "title": plan["title"], "file": plan["file"]}
                for plan in plans if plan["index"] in wanted and
                get_chapter_reuse_duration(plan, previous.get(plan["index"]),
                                           wanted, changed_only, out_dir) is None]

    def generate_chunks_parallel(self, indices, max_workers=2, progress_callback=None,
                                  cancel_check=None, admitted_requests=None):
        """Accumulate durable UID transitions, compact after every worker stops."""
        with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
            if self._active_journal_identity is not None:
                raise ValueError("Parallel chunk generation is already active")
            self._read_chunks()
            journal = self._get_status_journal_locked()
            self._active_journal_identity = copy.deepcopy(journal.book_identity)
        try:
            return self._generate_chunks_parallel_with_status_journal(
                indices, max_workers, progress_callback, cancel_check, admitted_requests)
        finally:
            with admit_take_history_edit(self.root_dir), self._chunks_lock, file_lock(self.chunks_path):
                try:
                    if get_chunk_state_file_version(
                            get_chunk_status_journal_path(self.chunks_path)) is not None:
                        self._save_chunks_locked(self._read_chunks(), uids_backfilled=True)
                finally:
                    self._active_journal_identity = None
                    self._status_journal = None

    def _generate_chunks_parallel_with_status_journal(self, indices, max_workers=2,
                                                     progress_callback=None, cancel_check=None,
                                                     admitted_requests=None):
        """Generate multiple chunks in parallel using ThreadPoolExecutor.

        Uses individual TTS API calls with per-speaker voice settings.

        Args:
            indices: List of chunk indices to generate
            max_workers: Number of concurrent TTS workers
            progress_callback: Optional callback(completed, failed, total) for progress updates
            cancel_check: Optional callable returning True when cancellation is requested

        Returns:
            dict with 'completed', 'failed', and 'cancelled' keys
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import gc

        results = {"completed": [], "failed": [], "cancelled": 0}
        indices = list(dict.fromkeys(indices))

        # Filter out empty-text chunks
        chunks = self.load_chunks()
        captured = get_chunk_generation_requests(chunks, indices, admitted_requests)
        if chunks:
            indices = [i for i in indices if 0 <= i < len(chunks) and chunks[i].get("text", "").strip()]

        self.ensure_literal_render_inputs(chunks, indices)
        captured = {index: captured[index] for index in indices if index in captured}
        total = len(indices)

        if total == 0:
            return results

        all_indices = list(indices)
        audio_owner = get_audio_generation_owner()
        uid_index = build_uid_index(chunks)
        speech_retry_budgets = {}
        if self._is_speech_retry_opted_in():
            speech_retry_budgets = {budget_index: None for budget_index in indices if captured.get(budget_index) is not None}

        def render_captured(index, *args):
            with full_uid_index_context(uid_index):
                return self._generate_captured_chunk_audio(index, captured.get(index), *args)

        def render_with_retry_budget(index):
            if cancel_check and cancel_check():
                return False, AUDIO_GENERATION_CANCELLED
            budget = speech_retry_budgets[index]
            if budget is None:
                try:
                    budget = self._create_speech_retry_budget(captured[index])
                except AudioGenerationCancelled:
                    return False, AUDIO_GENERATION_CANCELLED
                budget.cancel_check = cancel_check
                speech_retry_budgets[index] = budget
            return render_captured(index, budget)

        def _run_round(round_indices, workers):
            """One pass at `workers` concurrency.

            Returns (completed, oom_failed, hard_failed, cancelled). OOM failures
            are kept separate so the caller can step concurrency down and retry
            just those, while hard failures (bad text, missing engine) are final.
            """
            completed, oom_failed, hard_failed = [], [], []
            was_cancelled = False
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {}
                for idx in round_indices:
                    if idx in speech_retry_budgets:
                        futures[executor.submit(run_with_audio_generation_owner, audio_owner,
                                                render_with_retry_budget, idx)] = idx
                    else:
                        futures[executor.submit(run_with_audio_generation_owner, audio_owner,
                                                render_captured, idx)] = idx
                for future in as_completed(futures):
                    if (is_audio_generation_cancelled() or (cancel_check and cancel_check())) and not was_cancelled:
                        was_cancelled = True
                        print("[CANCEL] Cancellation requested — stopping parallel generation")
                        for pending_future in futures:
                            if pending_future is not future:
                                pending_future.cancel()
                    idx = futures[future]
                    if future.cancelled():
                        speech_retry_budgets.pop(idx, None)
                        continue
                    retryable_oom = False
                    try:
                        success, msg = future.result()
                        if success:
                            completed.append(idx)
                            print(f"Chunk {idx} completed: {get_safe_file_name(msg)}")
                        elif (audio_owner is not None or idx in speech_retry_budgets) and msg == AUDIO_GENERATION_CANCELLED:
                            was_cancelled = True
                        elif is_oom_failure(msg) and (speech_retry_budgets.get(idx) is None
                                or speech_retry_budgets[idx].allows_memory_stepdown()):
                            retryable_oom = workers > 1
                            oom_failed.append((idx, msg))
                            print(f"Chunk {idx} failed (VRAM)")
                        else:
                            hard_failed.append((idx, msg))
                            print(f"Chunk {idx} failed: {get_render_failure_reason(msg)}")
                    except Exception as e:
                        oom_failure = is_oom_failure(e) and (speech_retry_budgets.get(idx) is None
                            or speech_retry_budgets[idx].allows_memory_stepdown())
                        retryable_oom = oom_failure and workers > 1
                        (oom_failed if oom_failure else hard_failed).append((idx, str(e)))
                        print(f"Chunk {idx} error: {type(e).__name__}")
                    if not retryable_oom:
                        speech_retry_budgets.pop(idx, None)
                    if progress_callback:
                        # oom_failed chunks aren't final yet (they get retried
                        # next round at a lower worker count), but they ARE
                        # accounted for right now - count them alongside
                        # completed/hard_failed so the running total this
                        # round doesn't look like it's stalled or losing track
                        # of in-flight work.
                        progress_callback(len(results["completed"]) + len(completed),
                                          len(results["failed"]) + len(hard_failed) + len(oom_failed), total)
            return completed, oom_failed, hard_failed, was_cancelled

        # Start at the configured worker count and step down one at a time only
        # when a round hits VRAM OOM, retrying just the OOM-failed chunks, until
        # they succeed or we're down to a single worker.
        workers = max(1, max_workers)
        pending = list(all_indices)
        cancelled = False
        print(f"Starting parallel generation of {total} chunks with {workers} workers...")
        while pending:
            completed, oom_failed, hard_failed, was_cancelled = _run_round(pending, workers)
            results["completed"].extend(completed)
            results["failed"].extend(hard_failed)
            if was_cancelled:
                cancelled = True
                break
            if oom_failed and workers > 1:
                workers -= 1
                pending = [idx for idx, _ in oom_failed]
                print(f"[VRAM] Out-of-memory on {len(pending)} chunk(s) — stepping TTS "
                      f"workers down to {workers} and retrying.")
                gc.collect()
                continue
            # workers == 1 (or no OOM left): remaining OOM failures are now final.
            results["failed"].extend(oom_failed)
            break

        # Settle any remaining interrupted renders on cancel.
        if cancelled:
            done_indices = set(results["completed"]) | {idx for idx, _ in results["failed"]}
            reset_count, stale_failures = self._reset_captured_generations(
                captured, all_indices, done_indices)
            results["cancelled"] += reset_count
            results["failed"].extend(stale_failures)

        print(f"Parallel generation complete: {len(results['completed'])} succeeded, "
              f"{len(results['failed'])} failed, {results['cancelled']} cancelled")
        return results

    def _group_indices_by_voice_type(self, indices, chunks, voice_config):
        """Reorder indices so chunks with the same voice type are contiguous.

        Grouping key matches how tts.py routes batches:
        - "custom" for custom voices (all batched together)
        - "clone:{speaker}" for clone voices (batched per speaker)
        - "lora:{adapter}" for LoRA voices (batched per adapter)
        - "design" / "ensemble" for their sequential engine paths

        Within each group, original order is preserved.
        """
        from collections import OrderedDict
        groups = OrderedDict()

        for idx in indices:
            if not (0 <= idx < len(chunks)):
                groups.setdefault("custom", []).append(idx)
                continue
            speaker = chunks[idx].get("speaker", "")
            try:
                canonical, resolved, _ = get_chunk_render_voice_selection(voice_config, speaker, chunks[idx], idx)
            except VoiceAliasResolutionError:
                # Leave refusal and reservation settlement to per-row dispatch.
                groups.setdefault("invalid", []).append(idx)
                continue
            voice_data = resolved.get(canonical, {})
            category = voice_category(voice_data)

            if category == "clone":
                key = f"clone:{canonical}"
            elif category == "lora":
                adapter_id = voice_data.get("adapter_id", "")
                key = f"lora:{adapter_id}"
            else:
                key = category

            groups.setdefault(key, []).append(idx)

        reordered = []
        for key, group_indices in groups.items():
            print(f"  Voice group '{get_safe_file_name(key)}': {len(group_indices)} chunks")
            reordered.extend(group_indices)

        return reordered

    def _export_chunk_audio(self, temp_path, filename_base):
        """Convert a temp WAV to MP3, falling back to a copied WAV when ffmpeg
        lacks an MP3 encoder. Returns the relative audio_path (under voicelines/).
        Raises ValueError if the source audio has zero duration.
        """
        from synthesis_workspace import get_registered_encoding_stage, SynthesisWorkspaceUnavailable
        workspace = get_registered_encoding_stage(temp_path)
        if workspace is not None and not _can_register_chunk_encoding(self):
            raise SynthesisWorkspaceUnavailable('Encoding writer changed after workspace admission')
        if workspace is not None:
            workspace.require_fresh_encoding()
            with workspace.open_parent() as source:
                segment = AudioSegment.from_file(source)
        else:
            segment = _load_audio_segment(temp_path)
        if len(segment) == 0:
            raise ValueError("Audio has 0 duration")

        if workspace is not None:
            # This intermediate stays under its original registered parent until
            # final slot publication. It must never visit voicelines/.render-*.
            try:
                fd = workspace.create_file('encoded-parent.mp3')
            except OSError as error:
                raise SynthesisWorkspaceUnavailable('Encoded parent slot already exists or is unsafe') from error
            os.close(fd)
            try:
                path = str(workspace.directory / 'encoded-parent.mp3')
                _export_audio_segment(segment, path, 'mp3', workspace=workspace, bitrate=MP3_BITRATE)
                if not _can_register_chunk_encoding(self):
                    raise SynthesisWorkspaceUnavailable('Encoding writer changed during export')
                workspace.check_completed(path)
                if os.path.getsize(path) < 1024:
                    raise RuntimeError('MP3 export produced invalid file')
                _RAW_CHUNK_VALIDATE(path, 'MP3 chunk export')
                workspace.check_completed(path)
            except Exception as error:
                if isinstance(error, (AudioGenerationCancelled, SynthesisWorkspaceUnavailable)):
                    raise
                print(f'MP3 conversion failed: {type(error).__name__}')
                path = workspace.copy_wav()
            workspace.check_completed(path)
            return os.path.relpath(path, workspace.directory.parent.parent)

        try:
            mp3_filename = f"{filename_base}.mp3"
            mp3_filepath = os.path.join(self.voicelines_dir, mp3_filename)
            fd, staged_mp3 = tempfile.mkstemp(prefix=".chunk-", suffix=".mp3",
                                              dir=self.voicelines_dir)
            os.close(fd)
            try:
                _export_audio_segment(segment, staged_mp3, "mp3", bitrate=MP3_BITRATE)

                # Validate: conda ffmpeg often lacks libmp3lame, producing a tiny
                # (~428 byte) header-only file without raising an error.
                mp3_size = os.path.getsize(staged_mp3)
                if mp3_size < 1024:
                    print(f"MP3 export produced invalid file ({mp3_size} bytes) — ffmpeg likely "
                          f"lacks MP3 encoder (libmp3lame). Falling back to WAV.")
                    raise RuntimeError("MP3 export produced invalid file")
                validate_generated_audio(staged_mp3, "MP3 chunk export")
                if publish_audio_output(staged_mp3, mp3_filepath,
                        cancel_check=ensure_audio_generation_commit_active) is False:
                    raise AudioGenerationCancelled()
            finally:
                if os.path.exists(staged_mp3):
                    os.remove(staged_mp3)
            return f"voicelines/{mp3_filename}"

        except Exception as e:
            if isinstance(e, AudioGenerationCancelled):
                raise
            if "invalid file" not in str(e).lower():
                print(f"MP3 conversion failed: {type(e).__name__}")
            wav_filename = f"{filename_base}.wav"
            wav_filepath = os.path.join(self.voicelines_dir, wav_filename)
            fd, staged_wav = tempfile.mkstemp(prefix=".chunk-", suffix=".wav",
                                              dir=self.voicelines_dir)
            os.close(fd)
            try:
                shutil.copy2(temp_path, staged_wav)
                if publish_audio_output(staged_wav, wav_filepath,
                        cancel_check=ensure_audio_generation_commit_active) is False:
                    raise AudioGenerationCancelled()
            finally:
                if os.path.exists(staged_wav):
                    os.remove(staged_wav)
            return f"voicelines/{wav_filename}"

    def _remove_temp_file(self, temp_path):
        """Best-effort delete of a temp batch WAV, retrying briefly on transient locks."""
        if not os.path.exists(temp_path):
            return
        for attempt in range(3):
            try:
                os.remove(temp_path)
                return
            except OSError:
                if attempt < 2:
                    time.sleep(0.1 * (attempt + 1))
                else:
                    print(f"Warning: Could not delete temp file {get_safe_file_name(temp_path)}")

    def _remove_batch_temp_file(self, idx):
        # Registered paths, including deferred/substituted ones, belong only to
        # identity-based registry retirement. Never pass them to legacy unlink.
        if get_registered_synthesis_batch_output(self.root_dir, idx) is None:
            self._remove_temp_file(os.path.join(self.root_dir, f"temp_batch_{idx}.wav"))

    def _finalize_completed_chunk(self, idx, chunks, recovery_parent=None, publication_admission=None):
        """Finalize from a captured row, conditionally publishing to the live UID.

        Returns (outcome, original_index, audio_path_or_error); never mutates the
        input accumulator or saves a stale list over concurrent editor changes.
        """
        chunk = get_captured_chunk(chunks, idx)
        if chunk is None:
            return "failed", idx, "Index out of range in captured generation"
        temp_path = get_synthesis_batch_output_path(self.root_dir, idx)
        try:
            ensure_audio_generation_active()
            if not os.path.exists(temp_path):
                raise ValueError("Temp audio file not found")
            validate_generated_audio(temp_path, f"batch chunk {idx}")
            audio_path = self._publish_generated_chunk_audio(
                chunk, temp_path, chunk.get("speaker", "unknown"),
                **({'recovery_parent': recovery_parent}
                       if recovery_parent is not None and chunk.get('_synthesis_receipt') is not None else {}),
                **({'publication_admission': publication_admission} if publication_admission is not None else {}))
            print(f"Chunk {idx} completed: {get_safe_file_name(audio_path)}")
            return "completed", idx, audio_path
        except Exception as e:
            if isinstance(e, AudioGenerationCancelled) or is_audio_generation_cancelled():
                self._restore_cancelled_generation(chunk)
                return "cancelled", idx, AUDIO_GENERATION_CANCELLED
            print(f"Error processing chunk {idx}: {type(e).__name__}")
            try:
                from speech_verification_receipt import get_speech_verification_error_fields
                updated = self._update_generation_fields(chunk, status="error", error=str(e),
                    **get_speech_verification_error_fields(e))
            except AudioGenerationCancelled:
                self._restore_cancelled_generation(chunk)
                return "cancelled", idx, AUDIO_GENERATION_CANCELLED
            return "failed", idx, str(e) if updated is not None else GENERATION_INPUTS_CHANGED
        finally:
            self._remove_batch_temp_file(idx)

    def _record_batch_failures(self, batch_failed, chunks, current_batch_size):
        """Separate retryable OOM failures and conditionally mark live owners."""
        oom_failed, hard_failures = [], []
        for idx, error in batch_failed:
            if is_audio_generation_cancelled():
                break
            chunk = get_captured_chunk(chunks, idx)
            current = (self._update_chunk_fields_by_uid(chunk.get("uid"), expected_chunk=chunk)
                       if chunk else None)
            if current is None:
                hard_failures.append((idx, GENERATION_INPUTS_CHANGED))
                continue
            if is_oom_failure(error) and current_batch_size > 1:
                oom_failed.append(idx)
                continue
            try:
                updated = self._update_generation_fields(chunk, status="error", error=str(error))
            except AudioGenerationCancelled:
                break
            hard_failures.append((idx, error if updated is not None else GENERATION_INPUTS_CHANGED))
        return oom_failed, hard_failures

    @ensure_pronunciation_snapshot()
    def generate_chunks_batch(self, indices, batch_seed=-1, batch_size=4, progress_callback=None,
                               batch_group_by_type=False, cancel_check=None, admitted_requests=None):
        """Generate multiple chunks using batch TTS API with a single seed.

        Args:
            indices: List of chunk indices to generate
            batch_seed: Nonnegative override for all generations; -1 keeps saved voice seeds
            batch_size: Number of chunks per batch request
            progress_callback: Optional callback(completed, failed, total) for progress updates
            batch_group_by_type: Group indices by voice type before batching for
                GPU efficiency. When False, indices are batched in sequential order.
            cancel_check: Optional callable returning True when cancellation is requested

        Returns:
            dict with 'completed', 'failed', and 'cancelled' keys
        """
        results = {"completed": [], "failed": [], "cancelled": 0}
        indices = list(dict.fromkeys(indices))

        # Load chunks and voice config
        chunks = self.load_chunks()
        captured = get_chunk_generation_requests(chunks, indices, admitted_requests)

        # Filter out empty-text chunks
        if chunks:
            indices = [i for i in indices if 0 <= i < len(chunks) and chunks[i].get("text", "").strip()]

        self.ensure_literal_render_inputs(chunks, indices)
        captured = {index: captured[index] for index in indices if index in captured}
        total = len(indices)

        if total == 0:
            return results

        # atomic_json_write's write-temp+rename makes plain reads safe even
        # while app.py's voice_library endpoints hold file_lock(voice_config_path)
        # for a read-modify-write — no extra locking needed here.
        voice_config = safe_load_json(self.voice_config_path, default={}, raise_on_recursion=True)
        uid_index = build_uid_index(chunks)
        voice_config = resolve_timeline_anchors(voice_config, uid_index=uid_index)

        if is_audio_generation_cancelled():
            results["cancelled"] = total
            return results

        if get_take_history_policy(self.root_dir)['enabled']:
            try:
                for idx in indices:
                    chunk = captured.get(idx)
                    if chunk is not None:
                        with self._ensure_automatic_predecessor(chunk):
                            pass
            except AudioGenerationCancelled:
                results['cancelled'] = total
                return results
            except (ValueError, OSError) as error:
                results['failed'] = [(idx, str(error)) for idx in indices]
                return results

        if self._is_speech_retry_opted_in():
            print(f"Speech retry is enabled: rendering {total} chunks one line at a time "
                  f"(configured batch_size={batch_size} is not used)...")
            routed_indices = list(indices)
            if batch_group_by_type:
                routed_indices = self._group_indices_by_voice_type(routed_indices, chunks, voice_config)
            routed_requests = {routed_index: {**captured[routed_index], "_speech_retry_batch_seed": batch_seed} for routed_index in routed_indices if routed_index in captured}
            return self.generate_chunks_parallel(routed_indices, max_workers=1, progress_callback=progress_callback, cancel_check=cancel_check, admitted_requests=routed_requests)

        print(f"Starting batch generation of {total} chunks (batch_size={batch_size}, seed={batch_seed}, "
              f"group_by_type={batch_group_by_type})...")

        # Get TTS engine
        engine = self.get_engine()
        if not engine:
            for idx in indices:
                results["failed"].append((idx, "TTS engine not initialized"))
            return results

        speech_admission=self._capture_speech_verification_admission(engine)
        captured={index:{**row,'_speech_input':None,
                         '_speech_verification_admission':copy.deepcopy(speech_admission)}
                  for index,row in captured.items()}

        # Reserve each captured row conditionally; never save the old whole list.
        active_indices = []
        for idx in indices:
            chunk = captured.get(idx)
            try:
                updated = self._update_generation_fields(chunk, status="generating") if chunk else None
            except AudioGenerationCancelled:
                break
            except (ValueError, OSError) as error:
                self._reset_captured_generations(captured, active_indices, set())
                failed = {item[0] for item in results['failed']}
                results['failed'].extend((item, str(error)) for item in indices if item not in failed)
                return results
            if updated is None:
                results["failed"].append((idx, GENERATION_INPUTS_CHANGED))
            else:
                active_indices.append(idx)
        if is_audio_generation_cancelled():
            reset_count, stale = self._reset_captured_generations(captured, indices, set())
            results["cancelled"] += reset_count
            results["failed"].extend(stale)
            return results
        indices = active_indices

        # Optionally reorder indices so same voice-type chunks are contiguous.
        # This produces larger homogeneous batches (e.g. all custom voices
        # together) instead of fragmenting each batch across voice types.
        if batch_group_by_type:
            indices = self._group_indices_by_voice_type(indices, chunks, voice_config)

        # Process indices in batches, starting at the configured size and
        # stepping the size down only when a batch hits VRAM OOM (retrying just
        # the OOM-failed chunks at the smaller size), down to 1.
        pending = list(indices)
        current_batch_size = max(1, batch_size)
        batch_num = 0
        while pending:
            if is_audio_generation_cancelled() or (cancel_check and cancel_check()):
                print(f"[CANCEL] Cancellation requested before batch {batch_num + 1}")
                break

            batch_indices = pending[:current_batch_size]
            pending = pending[current_batch_size:]
            batch_num += 1
            print(f"Batch {batch_num} ({len(batch_indices)} chunks, size={current_batch_size}, {len(pending)} queued)")

            with ExitStack() as batch_stack:
                batch_stack.enter_context(ensure_synthesis_batch_outputs(self.root_dir, {}))
                # Build batch request data
                batch_chunks = []
                batch_selections = {}
                cleanup_failures = []
                for idx in batch_indices:
                    chunk = captured.get(idx)
                    if chunk:
                        try:
                            updated = self._update_generation_fields(chunk, status="generating")
                        except AudioGenerationCancelled:
                            break
                        except (ValueError, OSError) as error:
                            self._restore_cancelled_generation(chunk)
                            cleanup_failures.append((idx, str(error)))
                            continue
                        if updated is None:
                            cleanup_failures.append((idx, GENERATION_INPUTS_CHANGED))
                            continue
                        temp_path = os.path.join(
                            self.root_dir, f"temp_batch_{idx}.wav")
                        try:
                            remove_stale_audio(temp_path)
                        except OSError as exc:
                            message = f"Could not remove stale temp audio: {exc}"
                            cleanup_failures.append((idx, message))
                            continue
                        speaker = chunk.get("speaker", "")
                        try:
                            selected, materialized, _ = get_chunk_render_voice_selection(
                                voice_config, speaker, chunk, idx)
                            if chunk.get("pronunciation_rules"):
                                settings = engine.get_model_settings() if callable(getattr(engine, "get_model_settings", None)) else {}
                                chunk = {**chunk, "_pronunciation_context": get_pronunciation_render_context(
                                    voice_config, chunk, idx, settings)}
                                captured[idx] = chunk
                        except VoiceAliasResolutionError as error:
                            cleanup_failures.append((idx, str(error)))
                            continue
                        batch_selections[idx] = (selected, materialized)
                        batch_chunk = {
                            "index": idx,
                            "uid": chunk.get("uid"),
                            "text": chunk.get("text", ""),
                            "instruct": chunk.get("instruct", ""),
                            "speaker": speaker
                        }
                        if chunk.get("pronunciation_rules"):
                            batch_chunk.update(pronunciation_rules=copy.deepcopy(chunk["pronunciation_rules"]))
                        # Preserve narrator-selection metadata through the
                        # project boundary; the TTS engine uses these fields to
                        # resolve focus/chapter/gender strategies per chunk.
                        batch_chunk.update(get_narrator_generation_context(chunk))
                        batch_chunks.append(batch_chunk)

                # Freeze the admitted cleanup indexes before the engine is
                # handed the rows; the callee can mutate them before raising,
                # so failure cleanup must use this tuple, never row state.
                admitted_cleanup_indices = tuple(row["index"] for row in batch_chunks)

                # Call batch TTS with single seed. If stale-output cleanup rejected
                # every row, there is nothing safe to dispatch.
                try:
                    recovery_parents = {}
                    publication_admissions = {}
                    batch_outputs = {}
                    for row in batch_chunks:
                        parent = self._capture_synthesis_recovery_parent(engine, row["index"], captured[row["index"]])
                        if parent is not None:
                            recovery_parents[row["uid"]] = parent
                            selected_speaker, materialized = batch_selections[row['index']]
                            materialized = get_seeded_batch_voice_config(materialized, batch_seed)
                            admission = self._capture_take_publication_admission(engine, parent, row['index'],
                                captured[row['index']], materialized, selected_speaker)
                            if admission is not None:
                                publication_admissions[row['index']] = admission
                            from synthesis_workspace import get_synthesis_workspace_parent, ensure_synthesis_parent_output
                            category = voice_category(materialized.get(selected_speaker, {}))
                            registered = get_synthesis_workspace_parent(engine, category, parent, batch=True)
                            if registered is not None:
                                batch_outputs[row['index']] = os.path.abspath(batch_stack.enter_context(
                                    ensure_synthesis_parent_output(registered,
                                        encoding=_can_register_chunk_encoding(self))))
                    batch_stack.enter_context(ensure_synthesis_batch_outputs(self.root_dir, batch_outputs))
                    with ensure_synthesis_recovery_batch(recovery_parents), full_uid_index_context(uid_index):
                        batch_results = (engine.generate_batch(
                            batch_chunks, voice_config, self.root_dir, batch_seed,
                            **({'capture_input':True} if publication_admissions else {}))
                            if batch_chunks and not is_audio_generation_cancelled() else {"completed": [], "failed": []})
                except Exception:
                    try:
                        cancelled = is_audio_generation_cancelled()
                    except Exception as admission_error:
                        # Unknown admission authority: never infer success or
                        # cancellation, and never unlink or reset under failed
                        # admission. Stages stay deferred; the original error
                        # is re-raised below with a secondary warning.
                        logger.warning("Warning: audio generation admission failed during failed batch cleanup; deferring legacy temp retirement and state reset: %s", get_safe_error(admission_error))
                        cancelled = None
                    if cancelled:
                        for idx in batch_indices:
                            self._remove_batch_temp_file(idx)
                        break
                    if cancelled is None:
                        pass
                    else:
                        # Retire only this batch's admitted legacy stages. Rows
                        # refused during preparation never reached batch_chunks,
                        # so their temp slots are not ours to delete; registered
                        # outputs are skipped inside the helper. Cleanup is
                        # best-effort and must never mask the original exception.
                        for idx in admitted_cleanup_indices:
                            try:
                                self._remove_batch_temp_file(idx)
                            except Exception as cleanup_error:
                                logger.warning("Warning: could not retire failed batch temp file for chunk %s: %s", idx, get_safe_error(cleanup_error))
                                continue
                        try:
                            self._reset_captured_generations(captured, indices, set())
                        except Exception as reset_error:
                            logger.warning("Warning: could not reset generating state after failed batch: %s", get_safe_error(reset_error))
                    raise
                if is_audio_generation_cancelled():
                    for idx in batch_indices:
                        self._remove_batch_temp_file(idx)
                    break
                batch_results["failed"].extend(cleanup_failures)

                # Process completed chunks - convert to MP3 and update status
                for idx in batch_results["completed"]:
                    receipt = batch_results.get("synthesis_receipts", {}).get(idx)
                    if receipt is not None and idx in captured:
                        captured[idx] = {**captured[idx], "_synthesis_receipt": copy.deepcopy(receipt)}
                    speech_input = batch_results.get("speech_inputs", {}).get(idx)
                    if speech_input is not None and idx in captured:
                        captured[idx] = {**captured[idx], "_speech_input": copy.deepcopy(speech_input)}
                    recovery_parent = recovery_parents.get(captured[idx].get('uid')) if idx in captured else None
                    publication_admission = publication_admissions.get(idx)
                    outcome, out_idx, payload = self._finalize_completed_chunk(idx, captured,
                        **({'recovery_parent': recovery_parent}
                           if recovery_parent is not None and receipt is not None else {}),
                        **({'publication_admission': publication_admission} if publication_admission is not None else {}))
                    if outcome == "completed":
                        results["completed"].append(out_idx)
                    elif outcome != "cancelled":
                        results["failed"].append((out_idx, payload))

                oom_failed, hard_failures = self._record_batch_failures(
                    batch_results["failed"], captured, current_batch_size)
                # Preserve failures durably recorded before cancellation admission.
                results["failed"].extend(hard_failures)
                if is_audio_generation_cancelled():
                    for idx in batch_indices:
                        self._remove_batch_temp_file(idx)
                    break

                if oom_failed:
                    gc.collect()
                    current_batch_size = max(1, current_batch_size - 1)
                    pending = oom_failed + pending  # retry the OOM chunks first
                    print(f"[VRAM] Out-of-memory on {len(oom_failed)} chunk(s) — stepping TTS "
                          f"batch size down to {current_batch_size} and retrying.")

                if progress_callback:
                    progress_callback(len(results["completed"]), len(results["failed"]), total)

        # Settle any remaining interrupted renders on cancel or completion.
        done_indices = set(results["completed"]) | {idx for idx, _ in results["failed"]}
        reset_count, stale_failures = self._reset_captured_generations(
            captured, indices, done_indices)
        results["cancelled"] += reset_count
        results["failed"].extend(stale_failures)

        print(f"Batch generation complete: {len(results['completed'])} succeeded, "
              f"{len(results['failed'])} failed, {results['cancelled']} cancelled")
        return results


_RAW_CHUNK_EXPORT = ProjectManager._export_chunk_audio
_RAW_CHUNK_UPDATE = ProjectManager._update_chunk_fields_by_uid
_RAW_CHUNK_PATH = ProjectManager.get_chunk_audio_path
_RAW_CHUNK_VALIDATE = validate_generated_audio
_RAW_CHUNK_CODEC_HELPERS = (_load_audio_segment, _export_audio_segment, publish_audio_output)

from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
