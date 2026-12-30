"""Explicit, auditable normalization for known source-text corruption."""

from bisect import bisect_right
from functools import lru_cache
import re
import unicodedata

from orsted_chapter_headings import get_chapter_heading_offsets


KNOWN_SOURCE_CORRUPTIONS = {"саге": "care", "пар": "nap"}
_KNOWN_RE = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(value) for value in KNOWN_SOURCE_CORRUPTIONS) + r")(?!\w)", re.IGNORECASE)
# Two disjoint branches preserve exact parity with `\s+[^\n]{1,100}?\s*`
# without overlapping whitespace quantifiers: first a non-whitespace artist
# span (1..100 chars without newlines, starting and ending with `\S`), and
# only if that fails, pure whitespace of length >= 2 containing at least
# one non-newline whitespace character after the first character.
_ILLUSTRATION_CAPTION_RE = re.compile(
    r"Illustration from Volume\s+\d+\s*,\s*coloring by"
    r"(?:\s+\S(?:[^\n]{0,98}?\S)??\s*|\s\n*[^\S\n]\s*)"
    r"\(source\)\s*", re.IGNORECASE)

_WORD_RE = re.compile(r"[^\W_]+(?:[’'][^\W_]+)?", re.UNICODE)
EXTREME_PHRASE_REPEAT_MIN = 20
EXTREME_PHRASE_REPEAT_KEEP = 3
EXTREME_PHRASE_MAX_WORDS = 5

# A single line ending wraps text. U+2029 ends a paragraph on its own.
_NEWLINE = r"(?:\r\n|\r(?!\n)|[\n\u2028\u2029])"
_NEXT_LINE = rf"[^\S\r\n\u2028\u2029]*{_NEWLINE}"
# Quote walkers test each line in turn. Match only the first break there,
# or a run of empty lines costs a scan of every remaining suffix.
PARAGRAPH_BREAK = re.compile(rf"(?:{_NEWLINE}{_NEXT_LINE}|\u2029)")
_PARAGRAPH_RUN = re.compile(rf"{PARAGRAPH_BREAK.pattern}(?:{_NEXT_LINE})*")


def iter_source_paragraph_ranges(text):
    """Yield lossless paragraph spans, attaching separators to their preceding text.

    CRLF is atomic; a single line ending is a wrap, while U+2029 explicitly
    ends a paragraph. Blank lines may contain any Unicode whitespace.
    """
    start = 0
    for match in _PARAGRAPH_RUN.finditer(text):
        yield start, match.end()
        start = match.end()
    if start < len(text):
        yield start, len(text)


def get_located_source_changes(text, changes):
    """Return new evidence records using one newline index for this stage."""
    if not changes:
        return []
    starts = [0, *(match.end() for match in re.finditer("\n", text))]
    located = []
    for change in changes:
        offset = change['offset']
        line = bisect_right(starts, offset)
        located.append({**change, 'line': line, 'column': offset - starts[line - 1] + 1})
    return located

def normalize_known_source_corruptions(text):
    """Return normalized text and location evidence without mutating its source file."""
    changes = []
    repair_start = 0

    def replace(match):
        before = match.group(0)
        after = KNOWN_SOURCE_CORRUPTIONS[before.casefold()]
        if before[:1].isupper():
            after = after.capitalize()
        offset = repair_start + match.start()
        changes.append({"offset": offset, "before": before, "after": after})
        return after

    # Start replacement at the first match, preserving absolute evidence
    # offsets while avoiding a second scan of the preceding prefix.
    first = _KNOWN_RE.search(text) if type(text) is str else None
    needs_repair = type(text) is not str or first
    if needs_repair and is_predominantly_latin_source(text):
        repair_start = first.start() if first is not None else 0
        normalized = (text[:repair_start] + _KNOWN_RE.sub(replace, text[repair_start:])
                      if repair_start else _KNOWN_RE.sub(replace, text))
    else:
        normalized = text

    caption_changes = []

    def remove_caption(match):
        offset = match.start()
        caption_changes.append({"offset": offset,
                        "before": match.group(0), "after": "",
                        "rule": "illustration_caption"})
        return ""

    cleaned = _ILLUSTRATION_CAPTION_RE.sub(remove_caption, normalized)
    return cleaned, (get_located_source_changes(text, changes)
                     + get_located_source_changes(normalized, caption_changes))


def normalize_extreme_phrase_repetitions(text):
    """Collapse only measured token-loop traps, returning location evidence.

    Ordinary emphasis and stutters stay untouched. Corpus calibration found a
    legitimate maximum of 13 contiguous repeats, while runs of 25, 42 and 43
    made the generation model loop to its token ceiling. A repeated unit may
    contain one to five words, but separators must be whitespace so unrelated
    prose cannot be joined into a match.
    """
    tokens = list(_WORD_RE.finditer(text))
    words = [match.group(0).casefold() for match in tokens]
    whitespace = [text[tokens[index - 1].end():tokens[index].start()].isspace()
                  for index in range(1, len(tokens))]
    candidates = [None] * len(tokens)
    size = len(tokens)
    if EXTREME_PHRASE_MAX_WORDS >= 1:
        streak = 1
        for start in range(size - 1, -1, -1):
            if start + 1 < size and whitespace[start] and words[start] == words[start + 1]:
                streak += 1
            else:
                streak = 1
            if streak >= EXTREME_PHRASE_REPEAT_MIN:
                candidates[start] = (tokens[start].start(), tokens[start + streak - 1].end(), 1, streak)
    for width in range(2, EXTREME_PHRASE_MAX_WORDS + 1):
        runs = [1] * size
        for start in range(size - width, -1, -1):
            offset = start + width
            if (offset + width <= size and whitespace[offset - 1]
                    and words[start] == words[offset]
                    and words[start + 1:offset] == words[offset + 1:offset + width]):
                runs[start] += runs[offset]
            repeats = runs[start]
            if repeats < EXTREME_PHRASE_REPEAT_MIN:
                continue
            end_index = start + repeats * width - 1
            candidate = (tokens[start].start(), tokens[end_index].end(), width, repeats)
            previous = candidates[start]
            if previous is None or candidate[1] > previous[1]:
                candidates[start] = candidate

    selected = []
    for candidate in candidates:
        if candidate is None or (selected and candidate[0] < selected[-1][1]):
            continue
        selected.append(candidate)
    if not selected:
        return text, []

    changes = []
    pieces = []
    cursor = 0
    for start, end, width, repeats in selected:
        repeated = text[start:end]
        repeated_tokens = list(_WORD_RE.finditer(repeated))
        kept_end = repeated_tokens[width * EXTREME_PHRASE_REPEAT_KEEP - 1].end()
        replacement = repeated[:kept_end] + "…"
        pieces.extend((text[cursor:start], replacement))
        changes.append({
            "offset": start,
            "before": repeated,
            "after": replacement,
            "rule": "extreme_phrase_repetition",
            "phrase_words": width,
            "repetitions": repeats,
        })
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), get_located_source_changes(text, changes)


# Cyrillic letters visually identical to Latin ones in upright fonts, per the
# Unicode TR39 confusables data (https://www.unicode.org/Public/security/latest/
# confusables.txt), vendored as a small explicit dict rather than a dependency
# so every possible rewrite stays enumerable and auditable.
_HOMOGLYPH_MAP = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ѕ": "s", "ј": "j",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "Ѕ": "S", "І": "I",
    "Ј": "J",
    # Italic-form confusables observed in this corpus's actual corrupted
    # sources (KNOWN_SOURCE_CORRUPTIONS: "саге" -> "care", "пар" -> "nap").
    "г": "r", "п": "n",
}
_CYRILLIC_CHAR_RE = re.compile(r"[Ѐ-ӿ]")
# Anchor the leading `\w+` branch with `(?<!\w)` so non-Cyrillic words are
# scanned once instead of restarted at every offset, while the second branch
# preserves matches starting on a Cyrillic character (including the 8
# non-`\w` code points U+0482..U+0489 immediately following a `\w` char).
_CYRILLIC_WORD_RE = re.compile(r"(?<!\w)\w+[Ѐ-ӿ]\w*|[Ѐ-ӿ]\w*", re.UNICODE)
# A genuinely bilingual/Cyrillic text must never be rewritten; stray OCR
# corruption in a Latin book stays far below this share of letters.
MAX_HOMOGLYPH_CYRILLIC_RATIO = 0.005


def is_predominantly_latin_source(text):
    """Use the existing stray-corruption limit against actual Latin letters."""
    letters = 0
    non_latin = 0
    for char in text:
        if char.isalpha():
            letters += 1
            if not char.isascii() and not unicodedata.name(char, "").startswith("LATIN "):
                non_latin += 1
    return bool(letters and non_latin / letters < MAX_HOMOGLYPH_CYRILLIC_RATIO)


def normalize_homoglyph_words(text):
    """Map whole words of Cyrillic lookalike characters back to Latin,
    returning normalized text and location evidence without mutating the
    source file. Complements normalize_known_source_corruptions (which runs
    first and handles exact known words): a word is rewritten only when the
    document is overwhelmingly Latin and every Cyrillic character in the
    word has a homoglyph mapping - one unmappable character leaves the whole
    word untouched."""
    # The word matcher requires Cyrillic; plain text needs no language scan.
    # Keep the original path for subclasses, where re.sub returns a base str.
    if type(text) is str and not _CYRILLIC_CHAR_RE.search(text):
        return text, []
    if not is_predominantly_latin_source(text):
        return text, []

    changes = []

    def replace(match):
        word = match.group(0)
        if any(char not in _HOMOGLYPH_MAP
               for char in _CYRILLIC_CHAR_RE.findall(word)):
            return word
        after = "".join(_HOMOGLYPH_MAP.get(char, char) for char in word)
        offset = match.start()
        changes.append({"offset": offset, "before": word, "after": after, "rule": "homoglyph"})
        return after

    normalized = _CYRILLIC_WORD_RE.sub(replace, text)
    return normalized, get_located_source_changes(text, changes)


_FRONT_MATTER_ANCHOR = re.compile(
    r"Original (?:Web Novel|Light Novel) Chapter\s*[―—-]\s*(?:In)?[Cc]omplete\.(?:[^\S\n]*\n)+"
    r"Original Translation by [^\n]+\.(?:[^\S\n]*\n)+"
)


# Project Gutenberg prints these two lines around every book, in capitals and in
# English whatever the book's language. A long title can wrap over a few lines.
# language_prompt_packs matches a looser form, because it only skips a sample
# there. This form deletes text, so it asks for the full wording.
_GUTENBERG_MARKER = re.compile(
    r"^[^\S\n]*\*{3}[^\S\n]*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG\b[^\n]*"
    r"(?:\n(?=[^\n]*[^\s*])[^\n*]+){0,3}\*{3}[^\S\n]*$", re.MULTILINE)
_GUTENBERG_NAME = re.compile(r"project\s+gutenberg", re.IGNORECASE)
# The first line of the header: "The Project Gutenberg eBook of Emma". The licence
# has no paragraph that starts this way, so it also shows where the next file begins.
_GUTENBERG_TITLE = re.compile(
    r"\W*(?:the\s+)?project\s+gutenberg(?:['’]s|\s+e-?(?:book|text))\b", re.IGNORECASE)
# Older files also close with "End of Project Gutenberg's Emma, by Jane Austen".
_GUTENBERG_LAST_LINE = re.compile(
    r"^[^\S\n]*End of (?:the )?Project Gutenberg(?:[^\n]|\n(?!\s*\n))*\s*\Z", re.MULTILINE)
_MAX_GUTENBERG_LAST_LINE_CHARS = 600
# A licence is cut only between its own first and last words, so a story that
# follows it may name Project Gutenberg. Files from 2003 carry the "small print".
_GUTENBERG_LICENCE_START = re.compile(
    r"\W*(?:START: FULL LICENSE|THE FULL PROJECT GUTENBERG\W+LICENSE|START\W+THE SMALL PRINT)\b")
_GUTENBERG_LICENCE_END = re.compile(
    r"\s*This\s+web\s*site\s+includes\s+information\s+about\s+Project\s+Gutenberg"
    r"(?:-tm|™)?(?:\.|,[^.]*?\bnew\s+eBooks\.)"
    r"|\W*END\W+THE SMALL PRINT\b[^\r\n]*?\*END\*", re.IGNORECASE)
# Files from 2004 to 2006 go on after that sentence, up to a last line of their own.
_GUTENBERG_LICENCE_TAIL = re.compile(
    r"\s*EBooks\s+posted\s+prior\s+to\s+November\s+2003\b.{0,3000}?"
    r"\n\*{3} END: FULL LICENSE \*{3}", re.DOTALL)
# A story after the marker and no licence of its own is not searched to its end. Real
# notices never go more than 9 paragraphs without naming Project Gutenberg.
_MAX_UNNAMED_LICENCE_PARAGRAPHS = 12


class _GutenbergBook(str):
    """A book cut out at its Project Gutenberg markers, so all of it is its own text.

    strip_publisher_matter keeps it whole. The notices used to shield the first
    page: without them, a "Contents" heading would take the title and the
    epigraph above it away.
    """

    __slots__ = ()


def _get_gutenberg_notice_ranges(text):
    """-> [(start, end), ...] of each Project Gutenberg header and licence.

    The wording of a notice bounds it, not the ends of the file. People join
    files, so there can be a story before a header or after a licence.
    """
    markers = list(_GUTENBERG_MARKER.finditer(text))
    starts, previous = [], 0
    for marker in markers:
        start = marker.start()
        if marker.group(1) == "START":
            paragraphs = list(iter_source_paragraph_ranges(text[previous:start]))
            start = next((previous + first for first, _last in reversed(paragraphs)
                          if _GUTENBERG_TITLE.match(text, previous + first)), start)
        else:
            last_line = _GUTENBERG_LAST_LINE.search(
                text, max(previous, start - _MAX_GUTENBERG_LAST_LINE_CHARS), start)
            if last_line:
                start = last_line.start()
        starts.append(start)
        previous = marker.end()
    starts.append(len(text))
    ranges = []
    for index, marker in enumerate(markers):
        end = after = marker.end()
        if marker.group(1) == "END":
            limit, in_licence, unnamed = starts[index + 1], False, 0
            for first, last in iter_source_paragraph_ranges(text[after:limit]):
                first, last = after + first, after + last
                in_licence = in_licence or bool(_GUTENBERG_LICENCE_START.match(text, first, last))
                closing = in_licence and _GUTENBERG_LICENCE_END.match(text, first, last)
                if closing:
                    tail = _GUTENBERG_LICENCE_TAIL.match(text, closing.end(), limit)
                    end = (tail or closing).end()
                    break
                unnamed = 0 if _GUTENBERG_NAME.search(text, first, last) else unnamed + 1
                if unnamed > _MAX_UNNAMED_LICENCE_PARAGRAPHS:
                    break
        ranges.append((starts[index], end))
    return ranges


def _strip_gutenberg_notices(text):
    """-> (book, evidence), or (text, None) without a marker or without a book."""
    pieces, cursor = [], 0
    for start, end in _get_gutenberg_notice_ranges(text):
        pieces.append(text[cursor:start])
        cursor = end
    book = "".join(pieces) + text[cursor:]
    if not cursor or not book.strip():
        return text, None
    return _GutenbergBook(book), {"removed_chars": len(text) - len(book),
                                  "removed_lines": text.count("\n") - book.count("\n")}


def strip_known_front_matter(text):
    """Strip a known fan-compiler's non-narrative front matter (translator's
    note + table of contents) or the Project Gutenberg notices (#4659) when
    present, returning the story text and evidence of what was removed without
    mutating the source file.

    The first is scoped to one observed, stable compiler template (confirmed across 5
    "wn" uploads): a "Manifesto." translator's essay and chapter listing,
    ending right before the first "Original ... Chapter - Complete." /
    "Original Translation by ..." marker pair, which is always immediately
    followed by the real chapter 1 prose. This content isn't dialogue or
    narration and was measured live to break chunk generation (near-zero
    recall no matter how many times retried or split) since the annotation
    model has no idea how to handle it. Returns the text unchanged (and
    None) whenever the shape doesn't match, rather than guessing.
    """
    book, notices = _strip_gutenberg_notices(text)
    if notices:
        return book, notices
    if not text.lstrip("﻿ \t\r\n").startswith("Manifesto."):
        return text, None
    match = _FRONT_MATTER_ANCHOR.search(text)
    if not match:
        return text, None
    return text[match.end():], {"removed_chars": match.end(),
                                 "removed_lines": text.count("\n", 0, match.end())}


_REPLACEMENT = "�"


def neutralize_lossy_residue(text, substitute=None):
    """Use the canonical repair policy by default; explicit substitutes opt in.

    The default must not consume destroyed characters before the shared repair
    engine can inspect them. Ambiguous long runs remain visible, as they do in
    repair_source_encoding. The count records actual replacement characters
    removed, rather than asserting that all damaged sites were repaired.
    """
    if _REPLACEMENT not in text:
        return text, 0
    if substitute is not None:
        return text.replace(_REPLACEMENT, substitute), text.count(_REPLACEMENT)
    from repair_source_encoding import repair
    repaired, _, _ = repair(text)
    return repaired, text.count(_REPLACEMENT) - repaired.count(_REPLACEMENT)


# A story can open with "All rights reserved." too, so more text after those words counts
# only when it is the usual legal notice or another publisher line (#4658).
_ALL_RIGHTS_RESERVED = r"all rights reserved\b"
_COUNTRY_ABBREVIATION = r"U\.\s?[SK]\."
_STATUTE_TYPE = r"copyright\s+(?:act|law|conventions?)\b"
_COPYRIGHT_STATUTE = (
    rf"(?:the\s+)?(?:applicable\s+)?"
    rf"(?:(?:(?:{_COUNTRY_ABBREVIATION}|international)\s+)?{_STATUTE_TYPE}|"
    r"(?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+Copyright\s+Act)\b)")
# A comma after a period keeps the clause going. A country abbreviation can
# also end a sentence. Accept a capital after it within a reference introduced
# by a legal preposition, where the words name a statute or a rights agency.
_LEGAL_SENTENCE_CHAR = (
    rf"(?:\b(?:by|under)\s+(?:the\s+)?{_COUNTRY_ABBREVIATION}"
    rf"\s+(?-i:(?=[A-Z])){_STATUTE_TYPE}|"
    rf"\b(?:from|with)\s+the\s+{_COUNTRY_ABBREVIATION}"
    r"\s+(?-i:Copyright\s+(?:Office|Clearance\s+Center))(?=\Z|[.,!]|\s+(?:and|or)\b)|"
    rf"\b{_COUNTRY_ABBREVIATION}(?=\Z|\s+(?-i:[a-z])|,)|"
    r"\b(?:[a-z]\.){2,}(?=,)|\.(?=,)|[^.!?…;])")
_PROTECTED_WORK = r"(?:book|publication|work|e-?book)\b"
_REPRODUCTION_NOTICE = (
    rf"(?:no\s+(?:part|portion)\s+of\s+(?:this|the)|(?:this|the))\s+{_PROTECTED_WORK}"
    r"[^.!?…;]{0,80}?\bmay(?:\s+not)?"
    r"(?:\s*,\s*(?:with|without)\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?permission"
    r"(?:\s+(?:of|from)\s+[^,.!?…;]{1,60})?\s*,)?\s+be\s+"
    r"(?:[^.!?…;]{0,80}?\s)?(?:copied|reproduced|transmitted)\b")
# Require a legal opening and the end of the paragraph. A legal term in a
# story sentence, or a real notice followed by narration, does not prove a boundary.
_LEGAL_NOTICE = (
    rf"(?:\.\s+(?:{_REPRODUCTION_NOTICE}|"
    rf"(?:in accordance with|except as permitted (?:by|under)|under)\s+"
    rf"{_COPYRIGHT_STATUTE})"
    rf"|\s+under\s+{_COPYRIGHT_STATUTE}"
    r"|,\s+including\s+the\s+right\s+(?:to\s+reproduce|of\s+reproduction)\b)"
    rf"{_LEGAL_SENTENCE_CHAR}*[.!]?\Z")
# Match metadata-shaped lines, not publisher keywords mentioned in prose.
# Nothing but a rights page is made of these lines, so one of them also shows that
# the page goes on after an ordinary sentence (#4658).
_RIGHTS_LINES = (
    r"©|\(c\)\s*\d{4}|copyright(?:\s*$|\s+(?:©|\d{4}))|"
    rf"{_ALL_RIGHTS_RESERVED}(?:[. ]*$|{_LEGAL_NOTICE})|"
    r"first published in[ \t]+\d{4}[. ]*$|"
    r"english translation (?:rights|©|copyright)|"
    r"ISBN(?:-1[03])?\s*:?[ \t]+[0-9][0-9 -]{8,}"
    r"(?:\s*\((?:ebook|e-book|paperback|hardcover)\))?[. ]*$|"
    r"(?:yenpress\.com|j-novel\.club)\s*$|"
    r"(?:yen (?:on|press)|j-novel club|kadokawa|hayakawa|seven seas|vertical, inc)"
    r"(?:\s+(?:LLC|Corporation|Publishing|Entertainment))?[., ]*$|"
    r"library of congress(?: cataloging-in-publication(?: data)?)?[. ]*$|cataloging-in-publication|"
    r"(?:LCCN|LCGFT|CYAC|LCC\s+P)\b")
_RIGHTS_LINE = re.compile(rf"^\s*(?:{_RIGHTS_LINES})", re.IGNORECASE)
_PUBLISHER_SIGNATURES = re.compile(
    rf"^\s*(?:{_RIGHTS_LINES}|"
    rf"{_ALL_RIGHTS_RESERVED}(?!\s*[.,;:!?…—–])|first published in|"
    rf"{_ALL_RIGHTS_RESERVED}\.\s+(?:{_RIGHTS_LINES}|printed in the united states|"
    r"(?:(?:first|originally|original \w+ edition) )?published (?:in \d{4} )?(?:in|by) (?:the )?(?-i:[A-Z]))|"
    r"this book is a work of fiction|"
    r"scanning,? uploading,? and distribution|"
    r"ebook edition|"
    r"printed in the united states|"
    r"translation by |cover art by |illustration by |"
    r"(?:subjects|identifiers|classification|description|names|title)\s*:|"
    r"(?:table of )?contents\s*$|cover page\s*$|landmarks\s*$|"
    r"color illustrations\s*$|(?:front|back)\s*matter\s*$)",
    re.IGNORECASE)

# A colophon paragraph is short. Long prose that happens to mention a publisher
# is story, not front matter.
_MAX_COLOPHON_PARAGRAPH_CHARS = 400
# Colophon blocks sit at the very ends. Never strip from the middle of a book.
# A colophon runs 10-30 paragraphs regardless of book length, so the share
# alone is too tight on a short book and the floor alone too loose on a long
# one; the scan window is the larger of the two, capped at half the book so a
# head and tail scan can never meet.
_MAX_COLOPHON_SHARE = 0.10
_MIN_COLOPHON_WINDOW = 40


# An epub extractor flattens a table of contents into one long paragraph, so
# the length cap above would exclude it. Repeated chapter markers or bullets
# identify it regardless of length - narrative prose does not enumerate
# "Chapter 1 Chapter 2 Chapter 3".
_TOC_MARKERS = re.compile(r"chapter\s+[0-9IVXLC]+|•|\u25a0\s*\d", re.IGNORECASE)
_MIN_TOC_MARKERS = 3


def _is_navigation_paragraph(text):
    return len(_TOC_MARKERS.findall(text)) >= _MIN_TOC_MARKERS


def _is_colophon_paragraph(paragraph):
    text = paragraph.strip()
    if not text:
        return False
    if any(mark in text for mark in ('"', "“", "”", "「", "」")):
        return False
    if _is_navigation_paragraph(text):
        return True
    if len(text) > _MAX_COLOPHON_PARAGRAPH_CHARS:
        return False
    return bool(_PUBLISHER_SIGNATURES.search(text))


def _colophon_run(paragraphs, limit, reverse=False):
    """Length of the colophon run anchored at one end.

    Tolerates ordinary lines between signature lines - a colophon interleaves
    the publisher's address and the book's title with its legal text - but only
    while a signature line keeps appearing, so the run cannot creep into prose.

    A rights page also holds ordinary sentences ("The publisher is not responsible
    for websites."). After one, only a clear rights line continues the run. A chapter
    heading or a story that starts with a sentence ends it (#1147, #4658), even when no
    blank line parts the heading from a rights line. A contents list does not. "Volume 6"
    is part of the title on a rights page, so it ends the run only before a sentence.
    """
    order = range(len(paragraphs) - 1, -1, -1) if reverse else range(len(paragraphs))
    run, last_signature = 0, -1
    after_sentence = after_volume = False         # since the last signature line
    for step, index in enumerate(order):
        if step >= limit:
            break
        paragraph = paragraphs[index].strip()
        if not paragraph:
            # Blank paragraphs are neutral: an epub extractor leaves runs of
            # them inside a colophon, and counting them as evidence against
            # broke the run five blanks in.
            continue
        reserved = re.match(_ALL_RIGHTS_RESERVED, paragraph, re.IGNORECASE)
        # A blank line between the lines, because "Prologue" counts only on a line of its own.
        headings = get_chapter_heading_offsets("\n\n".join(paragraph.splitlines())).values()
        if any(not heading.startswith("volume") for heading in headings) and (
                reserved or not _is_navigation_paragraph(paragraph) or _PUBLISHER_SIGNATURES.search(paragraph)):
            break                      # the book itself starts here
        signature = _is_colophon_paragraph(paragraph)
        if signature and (not after_sentence or _RIGHTS_LINE.search(paragraph)):
            last_signature = step
            run = step + 1
            after_sentence = after_volume = False
            continue
        if (reserved and not signature or len(paragraph) > _MAX_COLOPHON_PARAGRAPH_CHARS
                or any(mark in paragraph for mark in ('"', "“", "”", "「", "」"))):
            break                      # real prose: stop here
        after_volume = after_volume or bool(headings)
        if paragraph.rstrip(
                '"\'”’»」』)）]】').endswith((".", "!", "?", "。", "！", "？")):
            after_sentence = True
        if after_sentence and (after_volume or last_signature < 0):
            break                      # the story has begun
        if step - last_signature > 4:
            break                      # drifted too far from the last signature
    return run if last_signature >= 0 else 0


def strip_publisher_matter(text):
    """Remove a publisher colophon from the head and tail of a book.

    Official epubs carry a copyright page, and often a closing colophon, that
    is not narration but was being read aloud: one book opened with 16 entries
    of copyright notice, translator credit and a New York street address,
    another closed with 12 including a URL and an ebook edition number.

    Distinct from strip_known_front_matter, which handles one fan-compiler's
    "Manifesto." template. This is the publisher pattern, and it appears at
    both ends rather than only the front.

    Only runs anchored at an end are removed, never a match in the middle, and
    the whole book is never stripped. Returns the text and what was removed.
    """
    # A marker is still there only when the front matter option is off: keep the notices.
    if isinstance(text, _GutenbergBook) or _GUTENBERG_MARKER.search(text):
        return str(text), {"front_paragraphs": 0, "back_paragraphs": 0}
    ranges = list(iter_source_paragraph_ranges(text))
    paragraphs = [text[start:end] for start, end in ranges]
    if len(paragraphs) < 8:
        return text, {"front_paragraphs": 0, "back_paragraphs": 0}
    limit = min(len(paragraphs) // 2,
                max(_MIN_COLOPHON_WINDOW,
                    int(len(paragraphs) * _MAX_COLOPHON_SHARE)))
    front = _colophon_run(paragraphs, limit)
    back = _colophon_run(paragraphs, limit, reverse=True)
    if front + back > len(paragraphs) * 0.8:
        # Nearly all of it looks like a colophon: a broken or truncated source,
        # not a book with front matter. Leave it for the caller's gate to
        # reject rather than silently emptying it.
        return text, {"front_paragraphs": 0, "back_paragraphs": 0}
    start = ranges[front][0]
    end = ranges[len(ranges) - back - 1][1]
    return text[start:end], {"front_paragraphs": front, "back_paragraphs": back}


_NORMALIZATION_STAGE_ORDER = {
    "stripped_apostrophe": 0,
    None: 1,
    "illustration_caption": 2,
    "homoglyph": 3,
    "extreme_phrase_repetition": 4,
}


@lru_cache(maxsize=256)
def _recorded_change_pattern(before_norm):
    """Exact whitespace-flexible pattern for a recorded change's ``before`` text."""
    parts = [re.escape(part) for part in before_norm.split(" ")]
    pattern = r"\s+".join(parts)
    if re.match(r"[^\W_]", before_norm[0], re.UNICODE):
        pattern = r"(?<![^\W_])" + pattern
    if re.match(r"[^\W_]", before_norm[-1], re.UNICODE):
        pattern = pattern + r"(?![^\W_])"
    return re.compile(pattern, re.UNICODE)


def _get_repetition_unit(before_norm, phrase_words=None):
    """The repeated token sequence of a recorded repetition run, or None.

    The record's own ``before`` text is authoritative; ``phrase_words`` only
    narrows the search. A run that is not a whole number of identical units is
    not a recorded repetition change and is refused.
    """
    tokens = before_norm.split(" ")
    if len(tokens) < 2:
        return None
    if type(phrase_words) is int:
        widths = (phrase_words,)
    else:
        widths = range(1, EXTREME_PHRASE_MAX_WORDS + 1)
    for width in widths:
        if width < 1 or width > EXTREME_PHRASE_MAX_WORDS:
            continue
        if len(tokens) % width or len(tokens) // width < EXTREME_PHRASE_REPEAT_MIN:
            continue
        if all(tokens[position].casefold() == tokens[position % width].casefold()
               for position in range(len(tokens))):
            return " ".join(tokens[:width])
    return None


@lru_cache(maxsize=256)
def _recorded_unit_neighbour_patterns(unit):
    """Patterns that find one more repetition of ``unit`` on either side.

    Case-insensitive because the repetition normalizer compares casefolded
    words: "hello Hello hello ..." is one run there, so it is one run here.
    """
    pattern = _recorded_change_pattern(unit).pattern
    return (re.compile(r"(?:" + pattern + r")\s*$", re.IGNORECASE | re.UNICODE),
            re.compile(r"\s+(?:" + pattern + r")", re.IGNORECASE | re.UNICODE))


def _is_whole_repetition_run(text, match, unit):
    """True when ``match`` covers a whole repetition run, not part of a longer one.

    A recorded 20-repetition change must not consume the first 20 of a 21-
    repetition run: the normalizer records each run's actual length, so a
    partial match is an unrecorded difference and must stay refused.
    """
    before_pattern, after_pattern = _recorded_unit_neighbour_patterns(unit)
    if before_pattern.search(text[:match.start()]):
        return False
    return after_pattern.match(text[match.end():]) is None


def _is_recorded_offset(value):
    """True for a recorded offset: an integer character index or None.

    ``bool`` is excluded even though it is an ``int`` subclass: no producer
    records it, and ``True == 1`` would silently share an identity with a real
    offset.
    """
    return value is None or type(value) is int


def get_valid_recorded_normalizations(changes):
    """Validate recorded source normalizations and return them in pipeline stage order.

    Returns ``[(original_index, normalized_before, normalized_after, unit), ...]``
    where ``unit`` is the repeated token sequence for an
    ``extreme_phrase_repetition`` record and None otherwise. Unrecognized
    rules, malformed shapes, forged entries that do not match their rule's
    contract, records whose ``rule`` or ``offset`` is not the recorded type,
    and exact duplicate records (same offset, rule, before and after) are
    rejected so an unrecorded mismatch is never admitted and one recorded
    change cannot authorize two occurrences.
    """
    if not isinstance(changes, (list, tuple)):
        return []
    ordered = []
    seen = set()
    for index, change in enumerate(changes):
        if not isinstance(change, dict):
            continue
        rule = change.get("rule")
        if not isinstance(rule, (str, type(None))) or rule not in _NORMALIZATION_STAGE_ORDER:
            continue
        before = change.get("before")
        after = change.get("after")
        if not isinstance(before, str) or not isinstance(after, str) or before == after:
            continue
        offset = change.get("offset")
        if not _is_recorded_offset(offset):
            # Checked before ``identity in seen``: a JSON list or object is
            # unhashable and would otherwise raise ``TypeError`` out of the
            # read-aloud build instead of failing closed like main.
            continue
        identity = (offset, rule, before, after)
        if identity in seen:
            continue
        seen.add(identity)
        before_norm = " ".join(before.split())
        if not before_norm:
            continue
        after_norm = " ".join(after.split()) if after else ""
        if before_norm == after_norm:
            continue
        unit = None
        if rule is None:
            expected = KNOWN_SOURCE_CORRUPTIONS.get(before_norm.casefold())
            if expected is None or after_norm.casefold() != expected:
                continue
        elif rule == "extreme_phrase_repetition":
            if (not after_norm.endswith("…") or len(after_norm) < 2
                    or not before_norm.startswith(after_norm[:-1])
                    or normalize_extreme_phrase_repetitions(before_norm)[0] != after_norm):
                continue
            unit = _get_repetition_unit(before_norm, change.get("phrase_words"))
            if unit is None:
                continue
        elif rule == "homoglyph":
            if "".join(_HOMOGLYPH_MAP.get(ch, ch) for ch in before_norm) != after_norm:
                continue
        elif rule == "illustration_caption":
            if after_norm != "" or _ILLUSTRATION_CAPTION_RE.fullmatch(before_norm) is None:
                continue
        elif rule == "stripped_apostrophe":
            if before_norm.count(" ") != 1 or before_norm.replace(" ", "'") != after_norm:
                continue
        ordered.append((_NORMALIZATION_STAGE_ORDER[rule], index, before_norm, after_norm, unit))
    # Longest first within a stage: a shorter recorded run must never win a
    # match that a longer recorded run owns (the whole-run check above also
    # refuses a partial match, so this is a deterministic tie-break).
    ordered.sort(key=lambda item: (item[0], -len(item[2].split(" ")), -len(item[2]), item[1]))
    return [(index, before_norm, after_norm, unit)
            for _stage, index, before_norm, after_norm, unit in ordered]


def map_recorded_source_normalizations(text, changes, *, consumed=()):
    """Map ``text`` through unconsumed recorded source normalizations.

    One shared mapping helper (Rule 15) for recorded preprocessing rewrites
    (``extreme_phrase_repetition``, ``homoglyph``, ``illustration_caption``,
    ``stripped_apostrophe``, and known source corruptions). ``consumed`` is
    input-only: each record whose index is already there is skipped, and the
    caller commits the returned ``used_indices`` only once the mapped span
    matches (Rule 17). Records are matched by their recorded text, not their
    ``offset``: offsets index the generation source at that preprocessing
    stage (an extracted ``.txt``), while this helper receives an EPUB spine
    segment, whose coordinates differ. ``offset`` is part of record identity
    only, so a byte-identical copy of a valid record with a changed or missing
    ``offset`` is not distinguished here; it still authorizes only a collapse
    the normalizer itself produces on that exact text.
    """
    if not isinstance(text, str) or not text or not changes:
        return text, ()
    used_already = set(consumed or ())
    current = text
    used = []
    for index, before_norm, after_norm, unit in get_valid_recorded_normalizations(changes):
        if index in used_already:
            continue
        match = None
        for candidate in _recorded_change_pattern(before_norm).finditer(current):
            if unit is None or _is_whole_repetition_run(current, candidate, unit):
                match = candidate
                break
        if match is None:
            continue
        current = current[:match.start()] + after_norm + current[match.end():]
        used.append(index)
    if used:
        current = " ".join(current.split())
    return current, tuple(used)
