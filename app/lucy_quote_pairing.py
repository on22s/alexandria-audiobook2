"""Checks that _paired_spans uses to match openers with closers."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import accumulate
import re

from lucy_quote_marks import (
    HORIZONTAL_SPACE, _LINE_BREAK_RE, _NO_BREAK_SPACES, _PAIRED_MARKS, _PAIRED_MARK_RE,
    _closer_marks, _get_breaks_before, _has_break_between, _paragraph_break_offsets,
)
from lucy_quote_shapes import _PARAGRAPH_BEGIN, _UNSPACED
from lucy_inch_marks import is_inch_mark


def _is_reopening(text, position, marks):
    """Does the opener at `position` re-open the quote the text before left open?

    A multi-paragraph speech re-opens its quote after a blank line. Quoted
    verse re-opens it at each line, and there the last quote mark before it
    is the same opener, past any nested quote of another mark that closes
    (`«Il m'a dit “va-t'en”\\n«Alors`). After any other mark on the line above
    (`«Hello” she said.\\n«Bye»`) the opener starts a new quote (#2507).
    `marks` holds the sorted offsets of every paired quote mark.
    """
    breaks = _get_breaks_before(text, position)[1]
    if len(breaks) != 1:
        return len(breaks) > 1
    index = bisect_left(marks, position)
    while (index > 1 and text[marks[index - 2]] != text[position]
           and text[marks[index - 1]] in _closer_marks(text[marks[index - 2]])):
        index -= 2
    return index > 0 and text[marks[index - 1]] == text[position]


def _has_only_reopenings(text, position, end):
    """Can the first speech reach its closer without nesting (#2721)?

    An earlier mark might pair with this opener. Otherwise, if the only
    marks inside are this same opener immediately after a line break,
    each reopens the speech. Count in place without building a mark list.
    """
    if _PAIRED_MARK_RE.search(text, 0, position):
        return False
    mark = text[position]
    start = position + 1
    line_starts = text.count("\n" + mark, start, end) + text.count("\r" + mark, start, end)
    return (text.count(mark, start, end) == line_starts
            and not any(text.count(other, start, end) for other in _PAIRED_MARKS if other != mark))


def _get_unclosed_openers(text, openers, closers, breaks, marks):
    """-> the openers left open when the marks are matched like brackets.

    A closer closes the latest open opener, and a narration break (`breaks`)
    ends every quote open before it. An opener that re-opens an open quote
    (`_is_reopening`) is not pushed. An opener followed by a space counts as a
    closer: no quote begins with a space, and OCR misreads closers that way.
    French guillemets also allow plain spaces inside the quote (`«\\xa0Hello`).
    An opener left open is one main can only pair with a nested quote's
    closer (`«Hello\\nThen she said «Bye»`, #2507).
    """
    unclosed, stack = set(), []
    events = sorted([(at, 0) for at in breaks] + [(at, 1) for at in openers]
                    + [(at, 2) for at in closers])
    for at, kind in events:
        if kind == 0:
            unclosed.update(stack)
            stack.clear()
        elif kind == 1 and not (at + 1 < len(text) and text[at + 1].isspace()
                                and text[at + 1] not in _NO_BREAK_SPACES
                                and not (text[at] == "«" and text[at + 1] in HORIZONTAL_SPACE)):
            if not (stack and _is_reopening(text, at, marks)):
                stack.append(at)
        elif stack:
            stack.pop()
    unclosed.update(stack)
    return unclosed


def _is_claimed_by_curly(text, position, marks, curly, closes):
    """Does an unpaired curly mark beside this straight mark own it (#2507)?

    OCR can print one end of a curly pair straight (`“Hi" she said.`,
    `"Hi” she said.`). The straight mark then belongs to the curly mark next
    to it in the same paragraph, if that curly mark has no partner of its
    own. `marks` holds the sorted offsets of every paired quote mark, `curly`
    those of every `“` and `”`, and `closes` the `“` offsets that close German
    `„`.
    """
    paragraphs = _paragraph_break_offsets(text)
    index = bisect_left(marks, position)
    before = marks[index - 1] if index else -1
    if (before != -1 and text[before] == "“" and before not in closes
            and not _has_break_between(paragraphs, before, position)):
        following = bisect_right(curly, before)
        if (following == len(curly) or text[curly[following]] == "“"
                or _has_break_between(paragraphs, before, curly[following])):
            return True
    after = marks[index + 1] if index + 1 < len(marks) else -1
    if (after != -1 and text[after] == "”"
            and not _has_break_between(paragraphs, position, after)):
        preceding = bisect_left(curly, after) - 1
        return (preceding < 0 or text[curly[preceding]] == "”"
                or _has_break_between(paragraphs, curly[preceding], after))
    return False


MIN_CONVENTION_PAIRS = 5


def _content_span(text, start, end):
    """Trim whitespace just inside a quote pair from `[start, end)` (#2470).

    `analyze_outer_quote_regions` emits speakable text without the whitespace
    that sits just inside a delimiter, so a span that kept it disagreed with
    the analyzer's region text for the same words. Trimming here keeps the
    span surface (`spoken_spans`) and the region surface aligned; offsets for
    every pair without edge whitespace are unchanged.
    """
    content = text[start:end]
    stripped = content.strip()
    if not stripped:
        return (start, start)
    leading = len(content) - len(content.lstrip())
    return (start + leading, start + leading + len(stripped))


def _get_convention_pairs(spans):
    """Count an outer speech once, even when it quotes another convention."""
    furthest = -1
    for start, end in sorted(spans):
        if end > furthest:
            yield start, end
            furthest = end


def _get_low_high_pairs(text, closes, inches):
    """Pair shared closers with the innermost opener in a balanced paragraph.

    The separate convention scans can both take the same title closer, or
    match a Polish opener to a later German speech (#2983). Leave damaged
    paragraphs and continuations to the existing recovery scans.
    """
    if "„" not in text or "”" not in text or "“" not in text:
        return {}
    pairs = {}
    marks = re.compile("[„“”]")
    start = 0
    for stop in (*_paragraph_break_offsets(text), len(text)):
        begin, start = start, stop
        if any(text.find(mark, begin, stop) < 0 for mark in "„“”"):
            continue
        stack, pending = [], {}
        for match in marks.finditer(text, begin, stop):
            pos = match.start()
            if pos in inches:
                continue
            if text[pos] == "„" or (text[pos] == "“" and pos not in closes):
                stack.append(pos)
            elif (not stack or stack[-1] + 1 == pos
                  or (pos in closes and text[stack[-1]] != "„")):
                break
            elif not is_inch_mark(text, pos, text[pos], True, opener=text[stack[-1]]):
                pending[stack.pop()] = pos
        else:
            # Only Polish pairs compete with English for a right double
            # quote. Keep the German OCR ranges used by preflight (#2518).
            if not stack and any(text[a] == "„" and text[b] == "”" for a, b in pending.items()):
                pairs.update(pending)
    return pairs


def _join_fixed_width_lines(text):
    """-> (`text` without its fixed-width line breaks, the offset of each character kept).

    A Chinese or Japanese file with lines of one width breaks them anywhere,
    also between a speech and its closing mark. Such a break says nothing about
    the mark behind it. The full lines of such a file end inside a sentence, on
    a letter; paragraphs that happen to be equally long do not. Every other text
    comes back whole.
    """
    breaks = [found.span() for found in _LINE_BREAK_RE.finditer(text)]
    starts = [0, *(after for _at, after in breaks)]
    # Editors count signs or columns; a straight mark or a Latin letter is half as wide as a sign.
    narrow = [0, *accumulate(char.isascii() for char in text)]
    lines, count = [], 0
    for half in (0, 1):
        widths = [at - start - half * ((narrow[at] - narrow[start]) // 2)
                  for (at, _after), start in zip(breaks, starts, strict=False)]
        inside = Counter(width for (at, _after), width in zip(breaks, widths, strict=True)
                         if width >= 8 and _UNSPACED.match(text[at - 1]))
        full = max(inside, key=inside.__getitem__, default=0)
        found = sum(inside[full + step] for step in (-1, 0, 1))
        if found > count:
            # To keep a stop or a mark off a line start, a line runs up to two signs over or short.
            lines, count = [abs(width - full) <= 2 for width in widths], found
    kept, start = [], 0
    if count >= 2 and 4 * count > sum(lines):
        for (at, after), is_full in zip(breaks, lines, strict=True):
            # A footnote mark ends a paragraph (`"走吧。"[4]⏎"好。"`).
            if is_full and text[at - 1] not in "0123456789]*†‡" and not _PARAGRAPH_BEGIN.match(text, after):
                kept.append(range(start, at))
                start = after
    kept.append(range(start, len(text)))
    return ("".join(text[part.start:part.stop] for part in kept),
            [offset for part in kept for offset in part])
