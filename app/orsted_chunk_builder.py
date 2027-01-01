"""Build speech chunks and recover the grouping of saved scripts."""

import copy
from collections import Counter
import re
import unicodedata
from itertools import product, takewhile
from script_repair import EXPLICIT_SILENCE_MS
from speech_policy import (get_spoken_symbol, get_spoken_word_text, get_spoken_text_spacing,
                           get_inline_sign_text, get_divider_text, has_scene_break, has_former_scene_break,
                           has_number_range_tilde, is_read_as_in_3768, STOP_MARKS, SIGNS_OF_3768,
                           get_marks_end, strip_strikethrough)
from verbalization import (SET_APART_HINT, classify, extract_delivery_cues, is_pictographic_kana,
                           split_bracketed_spans)
from utils import is_nonverbal_text
from literal_policy import ensure_literal_narration, bind_literal_chunks
from tts import DEFAULT_PAUSE_MS
from orsted_chapter_headings import (
    UNNUMBERED_CHAPTER_HEADINGS, _is_structural_text, get_chapter_heading_offsets,
    get_chapter_text_digest, get_chapter_text_parts, get_leading_heading,
    get_unnumbered_chapter_counts, is_chapter_line_context_unambiguous, is_smart_chapter_text,
)

MAX_CHUNK_CHARS = 500
# Measured seconds of speech per character relative to English, Qwen3-TTS,
# 20 public-domain sentences per language, two built-in voices (issue #1332).
# Korean (Hangul) was NOT measured, so it keeps MAX_CHUNK_CHARS.
CJK_SPEECH_RATE_FACTORS = {"ja": 2.09, "zh": 2.72}
CJK_IDEOGRAPH_NAME_PREFIXES = ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
KANA_NAME_PREFIXES = ("HIRAGANA", "KATAKANA")

NARRATOR_GENERATION_FIELDS = (
    "focus_speaker", "character_focus", "narrator_version", "chapter_narrator_version",
    "narrator_gender", "focus_gender", "narrator_age_group", "focus_age_group")


def get_narrator_generation_context(entry):
    """Copy the supported narrator-selection fields for chunk rebuilding."""
    return {field: copy.deepcopy(entry[field]) for field in NARRATOR_GENERATION_FIELDS
            if field in entry}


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


def get_speaker(entry):
    """Get speaker from entry, checking both 'speaker' and 'type' fields."""
    return entry.get("speaker") or entry.get("type") or ""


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


def split_on_unspeakable(entry, scene_break_pause_ms, *, previous_part=None,
                         coalesce_scene_breaks=True, contextual_breaks=True,
                         strip_struck_text=True, keep_number_ranges=True):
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
    the rules that came after it. Matching saved chunks can also keep struck
    words and pre-#4441 merged tilde ranges as they were originally prepared.
    """
    # A run of repeated emoji is a section divider, the same role as a row of
    # box-drawing characters, so it is folded to a scene-break glyph before
    # classification. Done first because each emoji is category So on its own
    # and would otherwise be reported for review one character at a time.
    original_text = str(entry.get("text") or "")
    if strip_struck_text:
        original_text = strip_strikethrough(original_text)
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
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=False,
                strip_struck_text=False, keep_number_ranges=keep_number_ranges)
            if not rest.strip():
                return head_parts, head_review
            rest_parts, rest_review = split_on_unspeakable(
                dict(entry, text=rest), scene_break_pause_ms,
                previous_part=head_parts[-1] if head_parts else previous_part,
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=False,
                strip_struck_text=False, keep_number_ranges=keep_number_ranges)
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
            cleaned, hints = (
                extract_delivery_cues(fragment, strip_struck_text=False)
                if keep_number_ranges
                else extract_delivery_cues(fragment, strip_struck_text=False, keep_number_ranges=False)
            )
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


def get_speakable_entries(script_entries, review_sink=None, *, coalesce_scene_breaks=True,
                          contextual_breaks=True, strip_struck_text=True,
                          keep_number_ranges=True):
    """Return copied TTS entries, converting nonverbal marks into a pause.

    Punctuation-only and block-glyph dialogue remains in annotated_script.json
    for fidelity, but sending it to TTS produces noise or failures. A nonverbal
    entry extends the preceding speakable entry's pause without mutating caller
    data. Leading nonverbal marks have no audio anchor and are omitted.
    """
    speakable = []
    for entry_index, source_entry in enumerate(script_entries):
        entry = dict(source_entry)
        text = str(entry.get("text") or "")
        spoken_text = strip_strikethrough(text) if strip_struck_text else text
        if is_nonverbal_text(spoken_text):
            # Quotes or stops can be all that is left around struck words.
            if not speakable or (spoken_text != text and not spoken_text.strip()):
                continue
            previous = speakable[-1]
            previous["pause_after"] = max(
                int(previous.get("pause_after") or 0), DEFAULT_PAUSE_MS)
        else:
            parts, review = split_on_unspeakable(
                entry, EXPLICIT_SILENCE_MS,
                previous_part=speakable[-1] if speakable else None,
                coalesce_scene_breaks=coalesce_scene_breaks, contextual_breaks=contextual_breaks,
                strip_struck_text=strip_struck_text, keep_number_ranges=keep_number_ranges)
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
    texts = [str(entry.get("text") or "") for entry in script_entries]
    layouts = [*get_sign_readings(texts), {"contextual_breaks": False, "keep_together": False}]
    for markup, layout in product(_get_strikethrough_readings(texts), layouts):
        yield {**layout, **markup}


def _get_strikethrough_readings(texts):
    """Try old markup delivery only if stripping changes at least one entry."""
    yield {}
    if any(strip_strikethrough(text) != text for text in texts):
        yield {"strip_struck_text": False}


def _get_number_range_readings(texts):
    """Try old tilde-range merging only if a script contains a tilde range (#4654)."""
    yield {}
    if any(has_number_range_tilde(text) or has_number_range_tilde(strip_strikethrough(text))
           for text in texts):
        yield {"keep_number_ranges": False}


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
    for markup, ranges, policy in product(
            _get_strikethrough_readings(texts), _get_number_range_readings(texts), policies):
        # The content key is invariant across chunk cuts for each scene-break
        # policy. An older policy may leave standalone glyphs in the text.
        for index, profile in enumerate(get_chunk_grouping_profiles(script_entries)):
            if index and policy in readings[:-1]:
                break  # No book has older cuts together with a newer reading.
            profile = {**profile, **policy, **markup, **ranges}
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
                      keep_together=True, contextual_breaks=True, strip_struck_text=True,
                      keep_number_ranges=True):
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
    #3831. strip_struck_text=False keeps the original speech of saved
    strikethrough rows. keep_number_ranges=False reproduces pre-#4441 merged
    tilde ranges for saved chunk matching. Rebuilds keep the current defaults
    (see get_chunk_grouping_profiles for the recognition order).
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
                                           contextual_breaks=contextual_breaks,
                                           strip_struck_text=strip_struck_text,
                                           keep_number_ranges=keep_number_ranges)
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

from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
