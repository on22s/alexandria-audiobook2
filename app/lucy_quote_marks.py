"""Quote mark tables, paragraph breaks and mark offsets for aisha_quote_conventions."""

from bisect import bisect_left, bisect_right
import re
import unicodedata

from lazy_regex import lazy_compile
from source_normalization import PARAGRAPH_BREAK as BLANK_LINE


PAIRED = [
    ('"', '"'),
    ("“", "”"),      # curly “ ” (English, Dutch, Turkish, ...)
    ("„", "“"),      # low-high „ “ (German, Czech, Slovak)
    ("„", "”"),      # low-high „ ” (Polish, Hungarian, Croatian, Baltics)
    ("「", "」"),      # 「 」
    ("『", "』"),      # 『 』
    ("＂", "＂"),      # full-width straight
    ("«", "»"),      # guillemets (French, Russian, Italian, ...)
    ("»", "«"),      # reversed guillemets (Danish)
]
# The whole-book convention, and with it the chunk cuts, counts dash lines with these spaces only.
_BOOK_DASH_SPACE = " \t\xa0\u202f"
# A chunk also knows the typographic spaces beside a dash: Russian Wikisource prints
# `—\u2007Не думаю,\u202f—\u2009ответил он.` The CJK indent U+3000 is not one of them.
HORIZONTAL_SPACE = (_BOOK_DASH_SPACE + "\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
                    "\u2007\u2008\u2009\u200a\u205f")
_DASH_SENTENCE_END = ".!?…。！？"

# Marks stripped before an entry's text is matched against the source: the
# delimiters this module pairs, so a line whose quotes the model dropped still
# locates. ‘ and ’ are absent on purpose - ’ is the apostrophe, and removing it
# breaks every contraction.
QUOTE_MARKS = '"“”„「」『』＂'
_QUOTE_MARKS_RE = lazy_compile(f"[{QUOTE_MARKS}]")
# Where a quote can START, for the one place that must recognise a mark without
# pairing it (a printed speaker name sits immediately before one). Derived from
# PAIRED so a newly paired convention cannot be forgotten here.
QUOTE_OPENERS = "".join(dict.fromkeys(opener for opener, _closer in PAIRED))

# A blank line however the source spells it: LF, CRLF or CR, with spaces or tabs
# on the empty line. `"\n\n"` alone was blind to every file whose blank lines
# carry a trailing space, which left the cross-paragraph refusal below silently
# optional on exactly those books.
#
# CRLF is ONE line break, not CR + LF: `\r(?!\n)` blocks the backtrack that
# read a single CRLF hard wrap as a blank line (#2507). A pattern string, the
# same reading as `pass_quality._LINE_BREAK`, so that module can share it.
LINE_BREAK = r"(?:\r\n|\r(?!\n)|\n)"
_LINE_BREAK_RE = lazy_compile(LINE_BREAK)
# One non-whitespace character. An unclosed opener whose paragraph body holds
# none of these is not speech: there are no words to speak.
_NON_WHITESPACE = lazy_compile(r"\S")
# French typography spaces a quote from its marks with these (`«\xa0Bonjour\xa0»`).
_NO_BREAK_SPACES = "\xa0\u202f"


def _paragraph_breaks(text):
    """-> [(blank-line offset, offset of the first non-space character after)].

    A paired quote legitimately runs across a paragraph break when the next
    paragraph re-opens it with the same mark - that is how a multi-paragraph
    speech prints. Anything else after the break is narration. Indexed once for
    the whole text and tested by bisect, because scanning every break inside
    every rejected candidate is what makes a chain of unclosed openers
    quadratic. Offsets only: a one-character slice per break copied the entire
    break list on a pathological text, which is a measured property here.
    """
    breaks, after = [], 0
    while found := BLANK_LINE.search(text, after):
        after = found.end()
        while after < len(text) and text[after].isspace():
            after += 1
        breaks.append((found.start(), after))
    return breaks


def _next_blank_line(text, start):
    """-> offset of the first blank line at or after `start`, or -1."""
    found = BLANK_LINE.search(text, start)
    return -1 if found is None else found.start()


def _is_unbroken(breaks, position, end):
    """Does no narration break sit strictly inside this candidate pair?"""
    index = bisect_right(breaks, position)
    return index == len(breaks) or breaks[index] >= end - 1


def _has_break_between(breaks, start, end):
    """Does an offset in sorted `breaks` fall after `start` and before `end`?"""
    index = bisect_right(breaks, start)
    return index < len(breaks) and breaks[index] < end


def _get_breaks_before(text, position, spaces=" \t\r\n"):
    """-> (offset where the whitespace before `position` starts, its line breaks)."""
    start = position
    while start > 0 and text[start - 1] in spaces:
        start -= 1
    return start, _LINE_BREAK_RE.findall(text, start, position)


def _get_offsets(find):
    """-> every offset `find(search_from)` returns, scanning forward from 0."""
    found, at = [], find(0)
    while at != -1:
        found.append(at)
        at = find(at + 1)
    return found


_CLOSERS_BY_OPENER = {}
for _pair_opener, _pair_closer in PAIRED:
    _CLOSERS_BY_OPENER.setdefault(_pair_opener, set()).add(_pair_closer)
# Every mark a convention pairs, so a measurement can end with a different
# quote character than the inch mark that opened it (`6" and 8”`, `6" and 8»`).
_PAIRED_MARKS = frozenset(mark for pair in PAIRED for mark in pair)
_PAIRED_MARK_RE = lazy_compile("[" + re.escape("".join(sorted(_PAIRED_MARKS))) + "]")


def _closer_marks(opener):
    """-> the mark characters that can close a span this opener began."""
    return _CLOSERS_BY_OPENER.get(opener, set())


_NUMBER_CATEGORIES = frozenset(("Nd", "No"))


def is_number_char(char):
    """Is `char` a digit for spellings like `6"`, `3½"` and `8²"`?

    Unicode `Nd` and `No` cover ASCII digits, `½`/`¼` and `²`; a CJK numeral
    such as `三` is a letter (`Lo`) and is not one.
    """
    return unicodedata.category(char) in _NUMBER_CATEGORIES


# A one-entry cache keyed by text identity. Two threads alternating texts
# evict each other, so each rescans (measured: 0.50 s for 4 threads against
# 0.30 s serial); the result stays correct, only the scan repeats. Threading a
# per-call index down would remove the rescan and these two module globals, but
# each predicate (`is_inch_mark`, `_paired_spans`, pass_quality's analyzer)
# would have to carry it; the single-entry cache is kept because it is inert
# correctness-wise and the cost is one paragraph scan per text (#2318 review).
_blank_line_cache = (None, ())


def _paragraph_break_offsets(text):
    """-> tuple of blank-line start offsets in `text`, cached by identity."""
    global _blank_line_cache
    cached_text, offsets = _blank_line_cache
    if cached_text is not text:
        # One scan per text, then bisect. Searching from each digit mark was
        # quadratic on a text with no blank line at all.
        offsets = tuple(match.start() for match in BLANK_LINE.finditer(text))
        _blank_line_cache = (text, offsets)
    return offsets


def _paragraph_end(text, position):
    """-> offset of the blank line that ends the paragraph holding `position`."""
    offsets = _paragraph_break_offsets(text)
    index = bisect_right(offsets, position)
    return offsets[index] if index < len(offsets) else len(text)


def _ends_paragraph(text, position):
    """Does the paragraph holding `position` end at or after it?"""
    tail = text[position + 1:]
    return not tail.strip() or bool(BLANK_LINE.match(tail))


def _paragraph_start(text, position):
    """-> offset where the paragraph holding `position` begins."""
    offsets = _paragraph_break_offsets(text)
    index = bisect_left(offsets, position)
    if not index:
        return 0
    match = BLANK_LINE.match(text, offsets[index - 1])
    return match.end() if match is not None else offsets[index - 1]


def _odd_earlier_marks(text, position, mark):
    """Does this paragraph hold an unmatched earlier `mark` before `position`?

    Counted over marks that are not number-preceded, since a number-preceded
    mark is never an opener and may itself be an inch mark.
    """
    start = _paragraph_start(text, position)
    count = 0
    found = text.find(mark, start, position)
    while found != -1:
        if found == 0 or not is_number_char(text[found - 1]):
            count += 1
        found = text.find(mark, found + 1, position)
    return count % 2 == 1


_mark_index_cache = (None, {})


def _mark_index(text, mark):
    """-> (all offsets, offsets not number-preceded) of `mark`, cached per text.

    Indexed once per text and tested by bisect. Searching forward from every
    digit mark was quadratic on a text whose paragraph holds no plain closer.
    One entry keyed by text identity, so threads alternating texts rescan
    rather than share; correct, and the rescan is one pass per text.
    """
    global _mark_index_cache
    cached_text, index = _mark_index_cache
    if cached_text is not text:
        index = {}
        _mark_index_cache = (text, index)
    entry = index.get(mark)
    if entry is None:
        every, plain = [], []
        found = text.find(mark)
        while found != -1:
            every.append(found)
            if found == 0 or not is_number_char(text[found - 1]):
                plain.append(found)
            found = text.find(mark, found + 1)
        entry = (tuple(every), tuple(plain))
        index[mark] = entry
    return entry


def _next_mark(text, mark, start, end, plain_only=False):
    """-> first `mark` offset in [start, end), optionally not number-preceded."""
    every, plain = _mark_index(text, mark)
    offsets = plain if plain_only else every
    index = bisect_left(offsets, start)
    return offsets[index] if index < len(offsets) and offsets[index] < end else -1


def _next_plain_mark(text, marks, start, end):
    """-> first occurrence of any of `marks` in [start, end) not number-preceded."""
    best = -1
    for mark in marks:
        found = _next_mark(text, mark, start, end, plain_only=True)
        if found != -1 and (best == -1 or found < best):
            best = found
    return best


def _next_any_mark(text, marks, start, end):
    """-> first occurrence of any of `marks` in [start, end), digit or not."""
    best = -1
    for mark in marks:
        found = _next_mark(text, mark, start, end)
        if found != -1 and (best == -1 or found < best):
            best = found
    return best
