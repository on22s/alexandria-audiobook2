"""Explicit, auditable normalization for known source-text corruption."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import re
import unicodedata

from orsted_chapter_headings import (
    get_chapter_heading_offsets, get_heading_core, is_heading_lookalike, is_keyword_chapter_heading,
    is_weak_chapter_heading)
from speech_policy import is_sentence_terminated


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
    # Each text has one reading here. "U.S.," had two, and fifty of them never finished.
    rf"\b{_COUNTRY_ABBREVIATION}(?=\Z|\s+(?-i:[a-z]))|\bU\.\s[SK]\.(?=,)|"
    r"\b(?:[a-z]\.){2,}(?=,)|\.(?=,)|[^.!?…;])")
_PROTECTED_WORK = r"(?:book|publication|work|e-?book)\b"
_REPRODUCTION_NOTICE = (
    rf"(?:no\s+(?:part|portion)\s+of\s+(?:this|the)|(?:this|the))\s+{_PROTECTED_WORK}"
    r"[^.!?…;]{0,80}?\bmay(?:\s+not)?"
    r"(?:\s*,\s*(?:with|without)\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?permission"
    r"(?:\s+(?:of|from)\s+[^,.!?…;]{1,60})?\s*,)?\s+be\s+"
    r"(?:[^.!?…;]{0,80}?\s)?(?:copied|reproduced|transmitted)\b")
# A notice can go on with where to ask for permission (#4688). Only names, numbers, web
# addresses and these words may follow "contact", so a story sentence never passes for it.
_WORD_END = r"(?=[\s,:]|[.!]?(?:\s|\Z))"
_PERMISSION_REQUEST = (
    r"(?:for\s+(?:(?:further|more|additional)\s+)?(?:information|permissions?)(?:\s+requests?)?"
    r"(?:\s[^.!?…;:,]{0,80}\b(?:permission|rights|reproduc\w+|cop(?:y|ies)|excerpts?)\b[^.!?…;:,]{0,60})?"
    r",?\s+(?:please\s+)?(?:contact|address|write|e-?mail|visit|see|call)"
    r"|(?:(?:all|any)\s+)?(?:requests|inquiries|enquiries)\b[^.!?…;:]{0,100}\sshould\s+be\s+"
    r"(?:addressed|directed|sent|submitted|made)"
    rf"|if\s+you\s+would\s+like\s+(?:permission\s+)?to\s+use\s+[^.!?…;]{{0,60}}\b(?:this|the)\s+{_PROTECTED_WORK}"
    r"[^.!?…;]{0,120}\b(?:permission\s+must\s+be\s+obtained|please\s+contact)"
    rf"|(?:reprinted|used)\s+(?:by|with)\s+permission){_WORD_END}")
_PERMISSION_THANKS = r"thank\s+you\s+for\s+your\s+support\s+of\s+the\s+author['’]s\s+rights"
_ADDRESS_WORD = (
    r"(?:\w[\w.+-]*@[\w.-]*\w|(?:https?://|www\.(?![\w.+-]*@))[^\s,:]*\w/?|"
    r"(?!www\.)[\w.-]+\.(?:com|net|org)(?:/[^\s,:]*\w)?|"
    # The period of "Inc." or "J." ends the sentence only when a new request follows it.
    r"(?:(?:[A-Z]\.)*[A-Z]|(?-i:St|Ave|Blvd|Rd|Inc|Ltd|Co|Corp|Dept|No))"
    rf"(?:\.(?!\s+(?:{_PERMISSION_REQUEST}|{_PERMISSION_THANKS}))|(?=\.\s))|"
    r"&|c/o|(?-i:[A-Z])[\w'’-]*|[(+#]*\d[\w()/-]*|"
    r"(?-i:an?|the|of|and|or|at|to|by|for|in|on|via|your|please|publishers?|authors?|press|permissions?|rights|requests?|"
    r"copyright|holders?|owners?|agent|address(?:ed)?|attention|department|division|imprint|member|group|"
    r"below|above|following|online|website|mail(?:ed)?|e-?mail(?:ing)?|writ(?:e|ing)|contact(?:ing)?|visit|call))"
    rf"{_WORD_END}")
# The lookahead keeps the first reading of the sentence. With every reading open, each request
# in a row at least doubled the time.
# AFTER-PY310: use an atomic group, (?>...), without the named group (3.11)
_PERMISSION_SENTENCE = (
    rf"(?=(?P<request>{_PERMISSION_REQUEST}(?:[\s,:]+{_ADDRESS_WORD})*[\s,:]*|{_PERMISSION_THANKS}))(?P=request)")
# Require a legal opening and the end of the paragraph. A legal term in a
# story sentence, or a real notice followed by narration, does not prove a boundary.
_LEGAL_NOTICE = (
    rf"(?:(?=\.\s)|"
    rf"(?:\.\s+(?:{_REPRODUCTION_NOTICE}|"
    rf"(?:in accordance with|except as permitted (?:by|under)|under)\s+"
    rf"{_COPYRIGHT_STATUTE})"
    rf"|\s+under\s+{_COPYRIGHT_STATUTE}"
    r"|,\s+including\s+the\s+right\s+(?:to\s+reproduce|of\s+reproduction)\b)"
    rf"{_LEGAL_SENTENCE_CHAR}*)(?:[.!]\s+{_PERMISSION_SENTENCE})*[.!]?\Z")
# Match metadata-shaped lines, not publisher keywords mentioned in prose.
# Nothing but a rights page is made of these lines, so one of them also shows that
# the page goes on after an ordinary sentence (#4658).
_CATALOG_SEPARATOR = r"(?:[ \t]{0,8}:[ \t]{0,8}|[ \t]{1,8})"
_CATALOG_BARE_NUMBER = (
    rf"(?:(?:LCCN|Library of Congress Control Number){_CATALOG_SEPARATOR}(?:[a-z]{{1,3}}[ \t]{{0,8}})?"
    r"(?:[0-9]{8}|[0-9]{10}|(?:[0-9]{2}|[0-9]{4})-[0-9]{1,6})|"
    rf"ISBN(?:-10)?{_CATALOG_SEPARATOR}(?:[0-9][ -]?){{9}}[0-9X]|"
    rf"ISBN(?:-13)?{_CATALOG_SEPARATOR}(?:[0-9][ -]?){{12}}[0-9]|"
    rf"ISSN{_CATALOG_SEPARATOR}[0-9]{{4}}-?[0-9]{{3}}[0-9X])")
_CATALOG_NUMBER = (
    rf"{_CATALOG_BARE_NUMBER}"
    r"(?:[ \t]{0,8}\((?:print|online|e-?book|paperback|hardcover|hardback)\))?")
_NOTED_NUMBER = rf"{_CATALOG_BARE_NUMBER}(?:[ \t]{{0,8}}\([^()\n]{{1,60}}\)){{0,2}}"
_CATALOG_FIELD = rf"(?:identifiers:[ \t]{{0,8}})?{_CATALOG_NUMBER}(?:[ \t]{{0,8}}\|[ \t]{{0,8}}{_CATALOG_NUMBER}){{0,7}}"
_RIGHTS_LINES = (
    r"©|\(c\)\s*\d{4}|copyright(?:\s*$|\s+(?:©|\d{4}))|"
    rf"{_ALL_RIGHTS_RESERVED}(?:[. ]*$|{_LEGAL_NOTICE})|"
    r"first published in[ \t]+\d{4}[. ]*$|"
    r"english translation (?:rights|©|copyright)|"
    rf"{_CATALOG_FIELD}[. ]*$|"
    r"(?:yenpress\.com|j-novel\.club)\s*$|"
    r"(?:yen (?:on|press)|j-novel club|kadokawa|hayakawa|seven seas|vertical, inc)"
    r"(?:\s+(?:LLC|Corporation|Publishing|Entertainment))?[., ]*$|"
    r"library of congress(?: cataloging-in-publication(?: data)?)?[. ]*$|cataloging-in-publication|"
    r"LCCN[. ]*$|(?:LCGFT|CYAC|LCC\s+P)\b")
_RIGHTS_LINE = re.compile(rf"^\s*(?:{_RIGHTS_LINES})", re.IGNORECASE)
_RIGHTS_NOTICE = re.compile(rf"\s*{_ALL_RIGHTS_RESERVED}{_LEGAL_NOTICE}", re.IGNORECASE)
# The one phrase that a notice quotes. Any other quote mark is speech.
_ATTENTION_LINE = re.compile(r"[“\"](Attention: [A-Z][\w ]{0,40},?)[”\"]")
_PUBLISHER_SIGNATURES = re.compile(
    rf"^\s*(?:(?:{_ALL_RIGHTS_RESERVED}\.\s+)?(?:{_RIGHTS_LINES})|"
    rf"{_ALL_RIGHTS_RESERVED}(?!\s*[.,;:!?…—–])|first published in|"
    rf"{_ALL_RIGHTS_RESERVED}\.\s+(?:printed in the united states|"
    r"(?:(?:first|originally|original \w+ edition) )?published (?:in \d{4} )?(?:in|by) (?:the )?(?-i:[A-Z]))|"
    r"this book is a work of fiction|this (?:e-?book |novel )?is a work of fiction(?:\.|[ \t]*$)|"
    r"scanning,? uploading,? and distribution|"
    r"ebook edition|"
    r"printed in the united states|"
    r"translation by |cover art by |illustration by |"
    # Libraries add free-form notes, such as "(v. 1 : pbk.)". Reject a sentence after the numbers, not the notes.
    rf"identifiers\s*:(?!\s*{_NOTED_NUMBER}(?:[ \t]{{0,8}}\|[ \t]{{0,8}}{_NOTED_NUMBER}){{0,40}}"
    r"(?:\s+(?-i:[a-z]{2})|[.,;!?][ \t]+\w))|"
    r"(?:subjects|classification|description|names|title)\s*:|"
    r"(?:table of )?contents\s*$|cover page\s*$|landmarks\s*$|"
    r"color illustrations\s*$|(?:front|back)\s*matter\s*$)",
    re.IGNORECASE)

# A colophon paragraph is short. Long prose that happens to mention a publisher
# is story, not front matter.
_MAX_COLOPHON_PARAGRAPH_CHARS = 400
# A notice that is legal text from its first word to its last can be longer (#4688).
_MAX_RIGHTS_NOTICE_CHARS = 1200
# Colophon blocks sit at the very ends. Never strip from the middle of a book.
# A colophon runs 10-30 paragraphs regardless of book length, so the share
# alone is too tight on a short book and the floor alone too loose on a long
# one; the scan window is the larger of the two, capped at half the book so a
# head and tail scan can never meet.
_MAX_COLOPHON_SHARE = 0.10
_MIN_COLOPHON_WINDOW = 40
_MAX_COLOPHON_GAP = 4


# A flattened contents page can hold hundreds of entries. A whole book with
# only single line breaks can have just as many markers in one paragraph.
_TOC_MARKERS = re.compile(r"chapter\s+[0-9IVXLC]+|•|\u25a0\s*\d", re.IGNORECASE)
_MIN_TOC_MARKERS = 3
_NAVIGATION_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


def _is_navigation_paragraph(text):
    # Bound each entry. The total length says little about a flattened list.
    start = count = 0
    for marker in _TOC_MARKERS.finditer(text):
        if not _is_navigation_entry(text, start, marker.start()):
            return False
        start = marker.end()
        count += 1
    return count >= _MIN_TOC_MARKERS and _is_navigation_entry(text, start, len(text))


def _is_navigation_entry(text, start, end):
    # Wrapped titles can be sentences. Two sentences together can be a short
    # chapter, even when its heading and prose share the same paragraph.
    return (end - start <= _MAX_COLOPHON_PARAGRAPH_CHARS
            and len(_NAVIGATION_SENTENCE_END.findall(text, start, end)) < 2)


def _is_colophon_paragraph(paragraph):
    text = paragraph.strip()
    if not text:
        return False
    if any(mark in text for mark in ('"', "“", "”", "「", "」")):
        return False
    if _is_navigation_paragraph(text):
        return True
    if len(text) > _MAX_RIGHTS_NOTICE_CHARS:
        return False
    if _RIGHTS_NOTICE.match(text):
        return True
    # A leading copyright alone is not enough when a short page mixes
    # contacts with prose. Check the whole page on either side of 400 chars.
    lines = [line.strip() for line in text.splitlines()]
    if len(lines) > 1 and any(_CONTACT_LINE.fullmatch(line) for line in lines):
        return _is_joined_contact_page(lines)
    if len(text) > _MAX_COLOPHON_PARAGRAPH_CHARS:
        return False
    if text.lower().startswith("copyright"):
        if not _is_complete_rights_line(lines[0]):
            return False
        if len(lines) == 1:
            return True
    return bool(_PUBLISHER_SIGNATURES.search(text))


def _has_joined_heading(lines, following):
    """True when a weak heading, such as "Part One" or "1", sits below a publisher line (#4686).

    With another publisher line after it, it is part of the title on the rights page. On a
    contents page it is an entry.
    """
    if (any(map(_CONTENTS_HEADING.fullmatch, lines)) or not any(map(is_weak_chapter_heading, lines))
            or any(map(_PUBLISHER_SIGNATURES.search, following))):
        return False
    last = max((index for index, line in enumerate(lines) if _PUBLISHER_SIGNATURES.search(line)), default=len(lines))
    return any(map(is_weak_chapter_heading, lines[last + 1:]))


# A contents page prints one line per chapter (#4694). A line is an entry only when the
# book prints it again further on, so the list is known by the book and not by its wording.
_CONTENTS_HEADING = re.compile(r"\W*(?:table\s+of\s+)?contents(?:\s+page)?\W*", re.IGNORECASE)
_CONTENTS_PAGE_NUMBER = re.compile(r"[\s.·…_]+(?:\d{1,4}|(?-i:[ivxl]+))\W*$", re.IGNORECASE)
# The one label that many publishers list last and print nowhere else.
_CONTENTS_LAST_LABEL = re.compile(r"(?:\w+\s+)?newsletters?", re.IGNORECASE)
_CONTENTS_NUMBER = re.compile(r"\d{1,3}|[ivxlc]+")
_CONTENTS_NUMBERED_TITLE = re.compile(r"(?:\d{1,3}|[IVXLC]+)(?:[.:)](?:\s|[\u2013\u2014-])|\s+[\u2013\u2014-]\s+)")
_CONTENTS_NUMBERED_LINE = re.compile(r"(?:\d{1,3}|[IVXLC]{2,})\s+\S")
_CONTENTS_HEADING_PREFIXES = ("chapter", "chap", "part", "book", "act", "section")
# A file can hold any number of contents headings. A book has one or two near its front.
_MAX_CONTENTS_HEADINGS = 3
_MIN_CONTENTS_ENTRIES = 2
# With only a few lines after it, a list cannot be told from the text itself.
_MIN_LINES_AFTER_CONTENTS = 20
_MAX_CONTENTS_LINE_CHARS = 160
# An entry can wrap, and a chapter can print its number and its title on two lines.
_MAX_CONTENTS_ENTRY_LINES = 3
# Labels such as "Cover", and entries that the book words another way, return nowhere.
_MAX_UNMATCHED_CONTENTS_LINES = 8
# Titles can be sentences, but more of them in a row are a story that the file holds twice.
_MAX_CONTENTS_SENTENCES = 3


def _is_numbered_title(line):
    return is_keyword_chapter_heading(line) or bool(_CONTENTS_NUMBERED_TITLE.match(line))


def _is_sentence_line(line):
    """True for a line that can be story text and no title: "Run!", "“Who?”" or "Dear Mara,"."""
    return not _is_numbered_title(line) and (
        is_sentence_terminated(line) or line[:1] in "\"“‘「『" or is_heading_lookalike(line))


def _get_contents_key(text):
    return "".join(filter(str.isalnum, text.casefold()))


def _get_list_length(entries, keys, places):
    """How many of the first entries belong to the list. The opening of the story can follow them.

    A verse, a name or a place before chapter 1 can come again too, in the order of the book.
    But an entry heads a text of its own. The book prints a second line of a verse, or a name
    below a chapter heading, only right below the line before it. So such lines at the end are
    no entries, unless the whole list has pairs like that. A single number is the first section
    of the story, because a list that has one number has more.
    """
    @lru_cache(maxsize=None)               # a list can repeat the same two entries thousands of times
    def comes_back_below(previous, key):
        """True when every later return of `key` is right below a return of `previous`."""
        above = bisect_left(places[previous], entries[-1][1])
        if above == len(places[previous]):
            return False
        returns = range(bisect_right(places[key], places[previous][above]), len(places[key]))
        return len(returns) > 0 and all(
            any("".join(keys[start:places[key][number]]) == previous
                for start in range(max(0, places[key][number] - _MAX_CONTENTS_ENTRY_LINES), places[key][number]))
            for number in returns)

    chains = [(0, 0)]                  # for each entry: where its chain of such lines starts, the longest chain before
    for number in range(1, len(entries)):
        first, longest = chains[-1]
        if not comes_back_below(entries[number - 1][2], entries[number][2]):
            first, longest = number, max(longest, number - first)
        chains.append((first, longest))
    numbers = [number for number, entry in enumerate(entries) if _CONTENTS_NUMBER.fullmatch(entry[2])]
    length = len(entries)
    while length:
        first, longest = chains[length - 1]
        if length - first > longest:
            # A line that is printed nowhere else parts the opening from the list. Without one the whole chain goes.
            length = next((number for number in range(first + 1, length)
                           if any(keys[entries[number - 1][1]:entries[number][0]])), first)
        elif numbers[:1] == [length - 1]:
            length -= 1
        else:
            break
    return length


def _get_contents_list(lines):
    """-> (how many lines after a contents heading are its list, the line where the book starts), or None.

    Entries must return later, in the same order. The list ends where its first entry comes
    again, because the book starts there. A story without a heading can start before that, and
    its short lines can return too. So a line that reads as a sentence is no last entry, and
    after such a line that is no entry, only a numbered title continues the list.
    """
    lines = [line[:_MAX_CONTENTS_LINE_CHARS + 1] for line in lines]      # one character more marks a long line
    keys = list(map(_get_contents_key, lines))
    places = defaultdict(list)
    for index in range(len(lines)):
        joined = ""
        for key in keys[index:index + _MAX_CONTENTS_ENTRY_LINES]:
            if not key:
                break
            joined += key
            places[joined].append(index)

    def get_readings(index):
        """(line count, key) for each way to read the entry that starts here."""
        readings = []
        seen_readings = set()
        for stop in range(index + 1, min(index + _MAX_CONTENTS_ENTRY_LINES, len(lines)) + 1):
            for candidate in (
                (stop - index, "".join(keys[index:stop])),
                (stop - index, "".join([*keys[index:stop - 1],
                                        _get_contents_key(_CONTENTS_PAGE_NUMBER.sub("", lines[stop - 1]))])),
            ):
                if candidate not in seen_readings:
                    seen_readings.add(candidate)
                    readings.append(candidate)
        if (_CONTENTS_NUMBERED_TITLE.match(lines[index])
                or _CONTENTS_NUMBER.fullmatch(keys[index])
                or _CONTENTS_NUMBERED_LINE.match(lines[index])):
            for count, base_key in list(readings):
                if not base_key or _CONTENTS_NUMBER.fullmatch(base_key):
                    continue
                for prefix in _CONTENTS_HEADING_PREFIXES:
                    candidate = (count, f"{prefix}{base_key}")
                    if candidate not in seen_readings:
                        seen_readings.add(candidate)
                        readings.append(candidate)
        return readings

    def returns_later(key, index):
        return key in places and places[key][-1] > index

    def select_reading(index, readings):
        found = next((reading for reading in readings if returns_later(reading[1], index)), None)
        if found is None:
            return 0, ""
        count, key = found
        # If an exact numbered TOC entry only repeats inside the TOC while a
        # heading-prefixed body form (e.g. "CHAPTER I.\nTHE GATE") appears
        # strictly after it, match the body form so all TOC occurrences align.
        if places[key][-1] > index:
            for alt_count, alt_key in readings:
                if (alt_key != key and alt_key.endswith(key) and returns_later(alt_key, index)
                        and places[alt_key][0] > places[key][-1]):
                    return alt_count, alt_key
        return count, key

    def is_immediately_below(previous, key, after_index):
        """True when a later occurrence of `previous` is immediately followed by `key`."""
        later_prev = places[previous][bisect_right(places[previous], after_index):]
        if not later_prev:
            return False
        key_places = places[key]
        for pos in later_prev:
            at = bisect_right(key_places, pos)
            if at < len(key_places) and key_places[at] - pos <= _MAX_CONTENTS_ENTRY_LINES:
                if any("".join(keys[pos:end]) == previous for end in range(pos + 1, key_places[at] + 1)):
                    return True
        return False

    def can_repeat_first(index, readings):
        """Allow repeating the first TOC title (e.g. Part Two restarting at Chapter 1)
        only when enough later copies exist for all listed copies and the next line
        continues the list rather than opening chapter prose or a repeated subheading."""
        first_key = entries[0][2]
        match = next(((count, key) for count, key in readings if key == first_key), None)
        if match is None:
            return False
        count, key = match
        if len(places[key]) - bisect_right(places[key], index) <= seen[key]:
            return False
        stop = index + count
        if stop >= len(lines) or _is_sentence_line(lines[stop]):
            return False
        next_readings = get_readings(stop)
        if any(next_key in seen for _c, next_key in next_readings):
            return True
        if _CONTENTS_LAST_LABEL.fullmatch(lines[stop]):
            return True
        if not (_is_numbered_title(lines[stop]) or is_weak_chapter_heading(lines[stop])):
            return False
        return any(
            returns_later(next_key, stop)
            and not any(is_immediately_below(prev_key, next_key, stop) for prev_key in seen)
            for _c, next_key in next_readings
        )

    entries, seen = [], Counter()
    index = unmatched = sentences = 0
    after_sentence = False
    while (index < len(lines) and unmatched <= _MAX_UNMATCHED_CONTENTS_LINES
           and len(lines[index]) <= _MAX_CONTENTS_LINE_CHARS):
        if not keys[index]:
            index += 1
            continue
        readings = get_readings(index)
        if entries and any(key == entries[0][2] for _count, key in readings):
            if not can_repeat_first(index, readings):
                break
        count, key = select_reading(index, readings)
        if not count and any(seen[key] for _count, key in readings):
            break                      # listed above and printed here for the last time: the book itself
        sentences = sentences + 1 if _is_sentence_line(lines[index]) else 0
        if sentences > _MAX_CONTENTS_SENTENCES:
            break
        if not count:
            unmatched, after_sentence = unmatched + 1, after_sentence or sentences > 0
            index += 1
            continue
        stop = index + count
        # A part that numbers its chapters from 1 again repeats an entry, and another entry follows.
        if seen[key] and not (
                (stop < len(lines) and _CONTENTS_LAST_LABEL.fullmatch(lines[stop]))
                or any(next_key in seen or returns_later(next_key, stop)
                       for _count, next_key in get_readings(stop))):
            break
        if after_sentence and not _is_numbered_title(lines[index]):
            break
        entries.append((index, stop, key))
        seen[key] += 1
        index, unmatched, after_sentence = stop, 0, False
    # The label that comes last in a list has only list lines above it.
    labels = [number for number, (start, stop, _key) in enumerate(entries, 1)
              if any(map(_CONTENTS_LAST_LABEL.fullmatch, lines[start:stop + 1]))]
    del entries[max([_get_list_length(entries, keys, places), *labels]):]
    while entries and _is_sentence_line(lines[entries[-1][0]]):
        entries.pop()
    if not entries:
        return None
    # The list ends with the first entry that completes the longest run in the order of the book.
    list_end, end, ordered, openings = entries[-1][1], 0, [], []
    for start, stop, key in entries:
        # A title can come more than once, so also try the place that makes the run longer.
        first = bisect_left(places[key], list_end)
        following = bisect_right(places[key], ordered[-1]) if ordered else first
        for place in sorted({*places[key][first:first + 1], *places[key][following:following + 1]}):
            rank = bisect_left(ordered, place)
            # A name in the opening comes again before the last chapters do. An entry does that only right below the others.
            if rank == len(ordered) and (
                    seen[key] > 1 or place == places[key][first] or not any(keys[end:start])):
                end = stop
            ordered[rank:rank + 1] = [place]
            if not _PUBLISHER_SIGNATURES.search(lines[start]):
                openings.append(place)
    if len(ordered) < _MIN_CONTENTS_ENTRIES or len(lines) - end < _MIN_LINES_AFTER_CONTENTS:
        return None
    if end < len(lines) and _CONTENTS_LAST_LABEL.fullmatch(lines[end]):
        end += 1
    return end, min(openings or ordered)


def _cut_contents_list(text, limit):
    """-> (text before the contents page, text after it, where the book starts in that), or None.

    Only a contents heading that starts before `limit` counts.
    """
    lines, offset = [], 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            lines.append((offset, offset + len(line.rstrip()), line.strip()))
        offset += len(line)
    headings = [index for index, (start, _stop, line) in enumerate(lines)
                if start < limit and _CONTENTS_HEADING.fullmatch(line)]
    for index in headings[:_MAX_CONTENTS_HEADINGS]:
        found = _get_contents_list([line for _start, _stop, line in lines[index + 1:]])
        if found:
            count, opening = found
            before, after = text[:lines[index][0]], text[lines[index + count][1]:]
            # Keep one paragraph break between the two sides.
            if not before.strip() or PARAGRAPH_BREAK.search(before[len(before.rstrip()):]):
                after = after.lstrip()
            else:
                before = before.rstrip()
            return before, after, lines[index + 1 + opening][1] - len(text) + len(after)
    return None


def _has_bulleted_headings(paragraph, index, get_openings):
    parts = [part.strip() for part in paragraph.split("•")]
    for part in parts:
        if part.rstrip(".:").isdecimal():
            continue
        if any(not heading.startswith("volume") for heading in get_chapter_heading_offsets(part).values()):
            return True
        if is_weak_chapter_heading(part):
            return True

    # A label-free list can use the chapter titles alone. Use the same evidence as
    # the multiline matcher: two distinct headings that recur in the order of the book.
    keys = dict.fromkeys(_get_contents_key(part) for part in parts
                         if 0 < len(part) <= _MAX_CONTENTS_LINE_CHARS and not part.rstrip(".:").isdecimal())
    keys.pop("", None)
    if len(keys) < 2:
        return False
    openings = get_openings()
    first = None
    for key in keys:
        places = openings.get(key, ())
        next_place = bisect_right(places, index)
        if next_place == len(places):
            continue
        if first is not None and places[-1] > first:
            return True
        if first is None or places[next_place] < first:
            first = places[next_place]
    return False


def _is_contents_page(paragraph, index, get_openings):
    """Check the front scan for an explicit title or evidence of chapter entries."""
    if any(map(_CONTENTS_HEADING.fullmatch, paragraph.splitlines())):
        return True
    if not _is_navigation_paragraph(paragraph):
        return False
    if "•" not in paragraph or _is_navigation_paragraph(paragraph.replace("•", " ")):
        return True
    return _has_bulleted_headings(paragraph, index, get_openings)


def _strip_rights_lines_before_contents(paragraph):
    """Remove rights lines joined directly to the retained contents heading."""
    offset = 0
    for line in paragraph.splitlines(keepends=True):
        if _CONTENTS_HEADING.fullmatch(line.strip()):
            return paragraph[offset:]
        if len(line) > _MAX_RIGHTS_NOTICE_CHARS or not _RIGHTS_LINE.match(line):
            break
        offset += len(line)
    return paragraph


# A contact line can bridge two parts of a rights page. It cannot establish
# the page or move its boundary into a letter at the start or end of the story.
_DOMAIN = r"(?:[\w-]{1,63}\.){1,10}[a-z]{2,24}"
_WEB_ADDRESS = rf"(?:https?://)?{_DOMAIN}(?:/[^\s\"“”]{{0,240}})?\.?"
_STREET_TYPE = (
    r"(?:street|st|avenue|ave|road|rd|lane|ln|boulevard|blvd|drive|dr|way|place|pl|"
    r"parkway|pkwy|plaza|square|sq|court|ct|circle|cir|terrace|ter)")
_CITY_LINE = r"[a-z][a-z .’'-]{0,60},? [a-z]{2},? \d{5}(?:-\d{4})?"
_CONTACT_LINE = re.compile(
    rf"(?:(?:visit|find) (?:us|our website) (?:at|on the web at|online:?) )?{_WEB_ADDRESS}|"
    rf"[\w.%+-]{{1,64}}@{_DOMAIN}|"
    rf"{_CITY_LINE}|"
    rf"p\.?o\.? box \d{{1,8}}(?:, {_CITY_LINE})?|"
    rf"\d{{1,6}} (?:[\w .’'-]{{1,70}} {_STREET_TYPE}\.?|broadway|{_STREET_TYPE} of [\w ’'-]{{1,60}})"
    r"(?:,? (?:(?:suite|ste\.?|unit|floor|#) ?[\w-]{1,10}|\d{1,3}(?:st|nd|rd|th) floor))?"
    rf"(?:, {_CITY_LINE})?", re.IGNORECASE)


# Read a closing advert from the link or button back to the invitation. A
# title, a link, or a thank-you alone says nothing about who wrote the page.
_NEWS_PITCH = r"(?:to )?get (?:the latest )?news (?:about|on|from) [\w ,’'&-]{1,180}"
_SIGN_UP = r"(?:sign up for|subscribe to|join) (?:our|the) (?:[\w'-]{1,24} ){0,4}(?:newsletter|mailing list)"
_NEWSLETTER_INVITATION = re.compile(
    rf"(?:{_NEWS_PITCH} )?{_SIGN_UP}"
    rf"(?: at {_WEB_ADDRESS}| (?:and (?:hear|get|receive)|for|to) [\w ,’'&-]{{1,160}})?(?: ?[.!]| -)?", re.IGNORECASE)
_NEWSLETTER_FOOTER = re.compile(
    rf"(?:(?:or )?visit us (?:at|online:?) |our shop is at )?{_WEB_ADDRESS}|"
    r"(?:or )?visit us online:|(?:sign up|join|subscribe)(?: now| here)?[.!]?", re.IGNORECASE)
_NEWSLETTER_INTRO = re.compile(
    rf"{_NEWS_PITCH}:?|thank you for buying this e-?book\b[\w ,’'&-]{{0,80}}[.!]?|"
    r"our (?:small )?press hopes [\w ,’'&-]{1,100}[.!]?", re.IGNORECASE)
_NEWSLETTER_TITLE = re.compile(r"(?:[^\W_][\w'’-]{0,23} ){0,4}(?:newsletter|letter)", re.IGNORECASE)
_NEWSLETTER_AUTHOR_SECTION = re.compile(
    r"(?:afterword|epilogue|author(?:['’]s|s['’]?)?\s+notes?)\b", re.IGNORECASE)
# Some EPUBs keep only link labels. The heading, invitation and last link
# must name the same publisher before we can drop the intervening text.
_NEWSLETTER_LINKS = re.compile(
    r"about (?P<press>[\w ’'&-]{1,60})\n"
    rf"{_SIGN_UP} at (?P=press) to [\w ’'-]{{1,100}}[.!]?\nnewsletter\n"
    r"(?=(?:(?:to|for|if) [\w ,()’'&-]{1,140}, |(?:and|or) )?"
    r"(?:you (?:can|may|might|will|could|should)|(?:please )?(?:read|find|see|browse|discover|check|visit))\b)"
    r"[\w ,()!.’'&-]{0,140}\b(?:books|series|chapters|titles)\b[\w ,()!.’'&-]{0,140}:\n"
    r"(?P=press)(?: [\w'-]{1,24})?", re.IGNORECASE)


def _get_newsletter_title(lines, has_intro):
    title = " ".join(" ".join(lines).split())
    if has_intro or " " in title:
        title = title.rstrip(".!?")
    if (_NEWSLETTER_TITLE.fullmatch(title) and (has_intro or title.lower().endswith("newsletter"))
            and not _is_newsletter_author_section(title)
            and not title[0].islower() and not any(word[0].islower() for word in title.split()[:-1])):
        return title
    return None


def _introduces_newsletter(paragraphs, title=""):
    # An advert candidate may already contain the last line of a wrapped title.
    lines = (line for paragraph in reversed(paragraphs) for line in reversed(paragraph.rstrip().splitlines()))
    for raw in lines:
        line = raw.rstrip()
        if line.endswith(":"):
            return True
        if line.endswith(("—", "–", " -")) and any(char.isalnum() for char in line):
            # A hyphen can also separate a sign-up button from its invitation.
            return not _NEWSLETTER_INVITATION.fullmatch(" ".join(line.split()))
        if not line or len(line) > _MAX_CONTENTS_LINE_CHARS:
            break
        # Discard the subtitle once so repeated labels cannot grow the next join.
        title = " ".join([*line.split(), title]).rstrip().partition(": ")[0]
        # A retained notice can use sentence case. Cutting a title requires stronger evidence.
        if not _NEWSLETTER_TITLE.fullmatch(title.rstrip(".!?")):
            break
    return False


def _get_newsletter_length(paragraphs, limit):
    """Count trailing advert paragraphs after checking the preceding text."""
    start = len(paragraphs) - limit
    run, has_page_cue, title = _get_newsletter_suffix(paragraphs[start:])
    if not run:
        return 0
    before = paragraphs[:-run]
    if _introduces_newsletter(before, title):
        return 0
    if not has_page_cue and _continues_closing_text(before):
        return 0
    return run


def _get_newsletter_suffix(paragraphs):
    """Return the length and whether the page cue, and the part of the title already consumed."""
    links = paragraphs[-5:]
    if len(links) == 5 and all(len(part) <= _MAX_COLOPHON_PARAGRAPH_CHARS for part in links):
        if _NEWSLETTER_LINKS.fullmatch("\n".join(part.strip() for part in links)):
            return len(links), True, ""
    invited = has_intro = has_kept_intro = False
    run = 0
    for step, paragraph in enumerate(reversed(paragraphs), 1):
        text = paragraph.strip()
        if len(text) > _MAX_COLOPHON_PARAGRAPH_CHARS:
            break
        lines = text.splitlines()
        for index in reversed(range(len(lines))):
            line = " ".join(lines[index].split())
            if not invited:
                # A hyphen can separate the invitation from its button. At
                # the very end it can also be a speaker breaking off.
                has_footer = step > 1 or index < len(lines) - 1
                if _NEWSLETTER_INVITATION.fullmatch(line) and (has_footer or not line.endswith("-")):
                    invited = True
                elif not _NEWSLETTER_FOOTER.fullmatch(line):
                    return 0, False, ""
            elif _NEWSLETTER_INTRO.fullmatch(line):
                has_intro = True
            elif title := _get_newsletter_title(lines[:index + 1], has_intro):
                # A multi-word title above the advert's own introduction is complete, so a preceding
                # signature is not joined to it; a single-word title may wrap from the line above (#4797).
                return step, True, "" if has_intro and " " in title else title
            else:
                return run, has_kept_intro, ""
        if invited:
            run = step
            has_kept_intro = has_intro
    return run, has_kept_intro, ""


def _is_newsletter_author_section(text):
    match = _NEWSLETTER_AUTHOR_SECTION.match(text)
    if not match:
        return False
    # As for chapter titles, allow capitals, digits, punctuation and letters without case.
    # A lowercase continuation without a separator looks like a sentence.
    title = text[match.end():].lstrip()
    return not title or not title[0].islower()


def _continues_closing_text(paragraphs):
    # An unlabelled invitation in an author's closing section can belong to the book.
    for paragraph in reversed(paragraphs):
        for line in reversed(paragraph.splitlines()):
            line = line.strip()
            if not line or len(line) > _MAX_CONTENTS_LINE_CHARS:
                continue
            if _is_newsletter_author_section(get_heading_core(line)):
                return True
            if not line.strip("-–—* ") or _is_complete_rights_line(line) or is_keyword_chapter_heading(line):
                return False
    return False


_PUBLICATION_LINE = re.compile(
    r"(?:first |originally )?(?:published|printed|distributed) (?:simultaneously )?"
    r"(?:in|as) (?:the )?(?-i:[A-Z])[\w &’'-]{0,79}"
    r"(?:,? (?:in \d{4}(?: by (?-i:[A-Z])[\w &’'-]{0,59}(?:, (?:Inc|LLC|Ltd|Corp))?)?|"
    r"by (?-i:[A-Z])[\w &’'-]{0,59}(?:, (?:Inc|LLC|Ltd|Corp))?))?\.?", re.IGNORECASE)
_PUBLISHER_CREDIT = re.compile(
    r"(?:(?:first |originally )?(?:published|printed|distributed) by|"
    r"(?:(?-i:[A-Z])[\w &’'-]{0,59} is )?(?:an imprint|a (?:division|subsidiary|member)) of) "
    r"(?:the )?(.{1,240})",
    re.IGNORECASE)
_IMPRINT_NAME = re.compile(r"[A-Z][\w’&-]{0,30}(?: [A-Z][\w’&-]{0,30}){0,2}")
_CREDIT_NAME = r"(?-i:[A-Z])[\w’'-]{0,30}\.?(?:(?: &| and)? (?-i:[A-Z])[\w’'-]{0,30}\.?){0,5}"
_COLOPHON_CREDIT = re.compile(
    rf"(?:printed on [\w -]{{0,60}}paper|"
    rf"(?:(?:cover |book |interior |jacket |text )?(?:design|art|illustration|photograph|image|lettering|typesetting)|"
    rf"art direction|maps?|edited|designed|illustrated|translated|typeset|translation|editing)"
    rf"(?: by|:) {_CREDIT_NAME}|"
    r"(?:the )?publisher (?:is not responsible for|does not "
    r"(?:have any control over|assume any responsibility for|endorse)) [^.!?\n]{1,200}|"
    r"if you purchased this (?:e-?)?book without a cover, [^.!?\n]{1,200}|"
    r"(?:names, )?characters, places,? and (?:events|incidents) [^.!?\n]{1,160}"
    r"\b(?:fictitious(?:ly)?|imagination)\b[^.!?\n]{0,80}"
    r"(?:\. any resemblance to actual (?:persons|people|events)[^.!?\n]{1,180})?|"
    r"any resemblance to actual (?:persons|people|events) [^.!?\n]{1,180}\bcoincidental|"
    rf"(?:the )?{_CREDIT_NAME} (?:names? and logos?|colophon|logo) (?:is a|are) "
    rf"(?:registered )?trademarks? of {_CREDIT_NAME}(?:, (?:Inc|LLC|Ltd|Corp))?(?:,? or its affiliates)?|"
    r"(?:[\w.'’-]{1,24} ){0,5}(?:edition|printing|version|e-?book)"
    r"(?:: [\w ,-]{0,50}\d{4}|,? (?:(?-i:[A-Z][a-z]{2,8} )?\d{4}))|"
    r"[\w'-]{1,24} (?:map|drawings|artist|edition)|"
    r"(?:the )?(?:author|artist|illustrator|translator) "
    r"(?:drew|designed|edited|illustrated|translated|wrote|prepared) the "
    r"(?:book|cover|maps|illustrations|artwork|translation|text|foreword|afterword|notes))\.?", re.IGNORECASE)


def _is_credit_gap(gap):
    """Allow a separate imprint name only alongside a publication line."""
    has_name = has_publication = False
    for paragraph in gap:
        sublines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        for line in sublines:
            if len(sublines) > 1 and _CONTACT_LINE.fullmatch(line):
                continue
            if credit := _PUBLISHER_CREDIT.fullmatch(line):
                if not _is_copyright_owner(credit[1]):
                    return False
                has_publication = True
            elif _PUBLICATION_LINE.fullmatch(line):
                has_publication = True
            elif _COLOPHON_CREDIT.fullmatch(line):
                continue
            elif not has_name and _IMPRINT_NAME.fullmatch(line) and not _is_newsletter_author_section(line):
                has_name = True
            else:
                return False
    return not has_name or has_publication


_COPYRIGHT_YEAR = r"[0-9]{4}(?: ?[-–—] ?[0-9]{4})?"
_COPYRIGHT_YEARS = rf"{_COPYRIGHT_YEAR}(?:, ?{_COPYRIGHT_YEAR}){{0,15}}"
_JOINED_COPYRIGHT = re.compile(
    r"(?:english translation )?(?:copyright(?: ?(?:©|\(c\)))?|©|\(c\)) ?"
    rf"(?:{_COPYRIGHT_YEARS}(?: (?:by )?(?P<owner>.{{1,240}}))?|"
    rf"(?P<first>.{{1,240}}) {_COPYRIGHT_YEARS})\.?", re.IGNORECASE)
_OWNER_WORD = re.compile(r"[^\W\d_][\w’'-]{0,30}|(?:[^\W\d_]\.){1,6}[^\W\d_]?|(?i:St)\.")


def _is_copyright_owner(owner):
    # Check each name independently. A sentence after a year or comma is not an owner.
    # Allow a final company suffix after a period, as in "Co. Ltd.", but no sentence.
    names = re.split(
        r", (?:an imprint of |a (?:division|subsidiary|member) of |(?:and|&) )?|"
        r" (?:and|&) |(?<=\.) (?=(?i:Co|Corp|Inc|Ltd)\.?$)", owner)
    return all(_OWNER_WORD.fullmatch(word) and not word[0].islower()
               for name in names for word in name.removesuffix(".").split(" "))


def _is_complete_rights_line(line):
    if _CONTACT_LINE.fullmatch(line):
        return False
    if _RIGHTS_LINE.fullmatch(line):
        return True
    match = _JOINED_COPYRIGHT.fullmatch(" ".join(line.split()))
    if not match:
        return False
    owner = match["owner"] or match["first"]
    return not owner or _is_copyright_owner(owner)


def _is_joined_contact_page(lines):
    """Recognize a whole rights page whose soft breaks keep it in one paragraph."""
    if not _is_complete_rights_line(lines[0]) or not _is_complete_rights_line(lines[-1]):
        return False
    gap = [line for line in lines[1:-1] if not _CONTACT_LINE.fullmatch(line) and not _is_complete_rights_line(line)]
    return _is_credit_gap(gap)


def _colophon_run(paragraphs, limit, reverse=False, *, keep_contents=False):
    """Length of the colophon run anchored at one end.

    Tolerates ordinary lines between signature lines - a colophon interleaves
    the publisher's address and the book's title with its legal text - but only
    while a signature line keeps appearing, so the run cannot creep into prose.

    A rights page also holds ordinary sentences ("The publisher is not responsible
    for websites."). After one, only a clear rights line continues the run. A chapter
    heading or a story that starts with a sentence ends it (#1147, #4658), even when no
    blank line parts the heading from a rights line. A contents list does not. "Volume 6"
    is part of the title on a rights page, so it ends the run only before a sentence.
    With `keep_contents`, a contents page ends the run too.
    """
    @lru_cache(maxsize=1)
    def get_openings():
        places = defaultdict(list)
        for position, paragraph in enumerate(paragraphs):
            lines = paragraph.splitlines()
            if lines and len(lines[0].strip()) <= _MAX_CONTENTS_LINE_CHARS:
                key = _get_contents_key(lines[0])
                places[key].append(position)
        return places

    order = range(len(paragraphs) - 1, -1, -1) if reverse else range(len(paragraphs))
    run = 0
    gap = []
    seen_rights = False
    has_contact = False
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
        if reserved:
            paragraph = _ATTENTION_LINE.sub(r"\1", paragraph)
        # A blank line between the lines, because "Prologue" counts only on a line of its own.
        lines = paragraph.splitlines()
        if keep_contents and _is_contents_page(paragraph, index, get_openings):
            break
        headings = get_chapter_heading_offsets("\n\n".join(lines)).values()
        if any(not heading.startswith("volume") for heading in headings) and (
                reserved or not _is_navigation_paragraph(paragraph) or _PUBLISHER_SIGNATURES.search(paragraph)):
            break                      # the book itself starts here
        if not _is_navigation_paragraph(paragraph) and _has_joined_heading(
                lines, [part.strip() for part in paragraphs[index + 1:index + 2]]):
            break
        contact = len(paragraph) <= _MAX_COLOPHON_PARAGRAPH_CHARS and all(
            _CONTACT_LINE.fullmatch(line.strip()) for line in lines)
        signature = not contact and _is_colophon_paragraph(paragraph)
        rights = signature and bool(_RIGHTS_LINE.match(paragraph))
        # Beyond the usual gap, require rights evidence on both sides of
        # the contacts. Neither ordinary prose nor a bare link can close it.
        near_signature = step - run <= _MAX_COLOPHON_GAP
        closes_short_gap = near_signature and (not has_contact or not gap) and (rights or not after_sentence)
        if signature and (closes_short_gap or rights and _is_credit_gap(gap)):
            seen_rights = seen_rights or rights
            gap.clear()
            run = step + 1
            after_sentence = after_volume = has_contact = False
            continue
        if (reserved and not signature or len(paragraph) > _MAX_COLOPHON_PARAGRAPH_CHARS
                or any(mark in paragraph for mark in ('"', "“", "”", "「", "」"))):
            break                      # real prose: stop here
        if seen_rights and contact:
            has_contact = True
            continue
        after_volume = after_volume or bool(headings)
        if paragraph.rstrip(
                '"\'”’»」』)）]】').endswith((".", "!", "?", "。", "！", "？")):
            after_sentence = True
        if after_sentence and (after_volume or not run):
            break                      # the story has begun
        gap.append(paragraph)
        # Past the usual gap, only publisher credits can lead to the next rights line.
        if len(gap) > 3 * _MAX_COLOPHON_GAP:
            break                      # drifted too far from the last signature
    return run


def strip_publisher_matter(text, strip_contents=True):
    """Remove a publisher colophon from the head and tail of a book.

    Official epubs carry a copyright page, and often a closing colophon, that
    is not narration but was being read aloud: one book opened with 16 entries
    of copyright notice, translator credit and a New York street address,
    another closed with 12 including a URL and an ebook edition number.

    Distinct from strip_known_front_matter, which handles one fan-compiler's
    "Manifesto." template. This is the publisher pattern, and it appears at
    both ends rather than only the front.

    Only runs anchored at an end are removed, never a match in the middle, and
    the whole book is never stripped. A contents page near the front also goes,
    because the book itself proves its entries (#4694). It counts as front matter.
    `strip_contents` is the user's front matter option, which names the contents page.
    Returns the text and what was removed.
    """
    nothing = {"front_paragraphs": 0, "back_paragraphs": 0}
    ranges = list(iter_source_paragraph_ranges(text))
    # A marker is still there only when the front matter option is off: keep the notices.
    if len(ranges) < 8 or _GUTENBERG_MARKER.search(text):
        return str(text), nothing
    limit = min(len(ranges) // 2, max(_MIN_COLOPHON_WINDOW, int(len(ranges) * _MAX_COLOPHON_SHARE)))
    page = _cut_contents_list(text, ranges[limit][0]) if strip_contents else None
    before, after, opening = page or ("", text, len(text))
    head = [before[start:end] for start, end in iter_source_paragraph_ranges(before)]
    tail = [after[start:end] for start, end in iter_source_paragraph_ranges(after)]
    # The heading stands for the page, so the rights page around it is still one run.
    contents = ["Contents"] if page else []
    paragraphs = [*head, *contents, *tail]
    front = back = 0
    if not isinstance(text, _GutenbergBook):
        opening = len(head) + sum(start <= opening for start, _end in iter_source_paragraph_ranges(after))
        front = _colophon_run(paragraphs, min(limit, opening), keep_contents=not strip_contents)
        back_limit = min(limit, len(tail))
        # A closing advert can sit on either side of the rights page.
        advert = _get_newsletter_length(tail, back_limit)
        back = _colophon_run(paragraphs[:-advert] if advert else paragraphs, back_limit - advert, reverse=True)
        if back and not advert:
            advert = _get_newsletter_length(tail[:-back], back_limit - back)
        back += advert
    if front + back > len(paragraphs) * 0.8:
        # Nearly all of it looks like a colophon: a broken or truncated source,
        # not a book with front matter. Leave it for the caller's gate to
        # reject rather than silently emptying it.
        return text, nothing
    kept = [*head[front:], *tail[max(0, front - len(head) - len(contents)):len(tail) - back]]
    # A page that shared its paragraph with other lines counts as one.
    front = max(len(contents), len(ranges) - len(kept) - back)
    if not strip_contents and front < limit and kept:
        first = _strip_rights_lines_before_contents(kept[0])
        if first != kept[0]:
            kept[0] = first
            front += 1
    return "".join(kept), {"front_paragraphs": front, "back_paragraphs": back}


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
