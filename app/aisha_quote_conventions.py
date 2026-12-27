"""Quote style detection, pairing, and line-level conventions for dialogue_spans."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
import re
import unicodedata

from lazy_regex import lazy_compile
from speaker_identity import get_speaker_identity_key, is_speaker_merge_allowed
from source_normalization import PARAGRAPH_BREAK as BLANK_LINE
from silent_word_characters import remove_silent_word_characters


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


_german_high_mark_cache = (None, None)


# The sentence-end characters. ONE constant for the whole rule: the guard and
# the closer walk ask the same sentence-end question, so they share the
# predicate below (rev7 Low 2, Rule 15).
_SENTENCE_ENDS = ".!?…"
# A comma, semicolon, colon or dash between the digit mark and the closer is a
# clause boundary, not part of one speech (`„Seite 6“ sagte er, Komm“`), so the
# guard abstains and keeps main's pairing (rev7 Low 1). A hyphen counts only
# with whitespace on one side of it, so a compound (`Brett-Form`) does not.
_CLAUSE_SEPARATORS = ",;:–—"


def _final_run_start(text, start, end):
    """-> index where the run of terminal punctuation and whitespace before `end` starts.

    When `end` is the closer that ends the speech, that run is the speech's
    own end (`„Ein 6“ Brett.“`, `„Es ist 6“ breit. “`): the closing period sits
    directly before its closer, so it is not a sentence break before the
    closer. The guard exempts it; the walk does not use this directly.
    """
    cut = end
    while cut > start and (text[cut - 1] in _SENTENCE_ENDS
                           or text[cut - 1].isspace()):
        cut -= 1
    return cut


def _sentence_end_outside_the_final_run(text, start, end):
    """Is a sentence end in `text[start:end]` other than the final run?

    The run of terminal punctuation and whitespace directly before the closer
    is the speech's own end (`„Ein 6“ Brett.“`, `„Es ist 6“ breit. “`), so it
    is exempt. Every other `.`, `!`, `?` or `…` in the slice means a sentence
    ended and more text followed before the closer: narration the source
    dropped an opener for, whatever character follows the punctuation. The
    r5 regex needed a word after it, so a dash, bracket, parenthesis or a
    second quote defeated the guard (rev6 Low 1).

    Bounded scans, no slice copy: `str.find` runs in C over `[start, cut)`,
    where `text[start:cut]` copied the gap per digit-adjacent `“` (rev7
    nit 7).
    """
    cut = _final_run_start(text, start, end)
    for char in _SENTENCE_ENDS:
        if text.find(char, start, cut) != -1:
            return True
    return False


def _clause_separator_outside_the_final_run(text, start, end):
    """Is a clause separator in `text[start:end]` other than the final run?

    `,`, `;`, `:` and the en and em dash put narration and a sentence boundary
    between the digit mark and the closer; a hyphen does the same when
    whitespace stands on one side of it. Either way the gap is not one
    speech, so the inch reading abstains and keeps main's pairing
    (`„Seite 6“ sagte er, Komm“`, rev7 Low 1). The final run is exempt exactly
    as for the sentence-end scan; the scan is bounded and copies nothing.
    """
    cut = _final_run_start(text, start, end)
    for char in _CLAUSE_SEPARATORS:
        if text.find(char, start, cut) != -1:
            return True
    hyphen = text.find("-", start, cut)
    while hyphen != -1:
        if ((hyphen > start and text[hyphen - 1].isspace())
                or (hyphen + 1 < end and text[hyphen + 1].isspace())):
            return True
        hyphen = text.find("-", hyphen + 1, cut)
    return False


# `\w`, the same class `_has_word_character` documents, compiled once.
_WORD_CHARACTER = lazy_compile(r"\w")


def _has_word_character(text, start, end):
    r"""Does `text[start:end]` hold a character a regex `\w` would match?

    A gap with no word character at all (`„Seite 6“:“`, `„Seite 6“,“`,
    `„Es ist 6““`) is not one speech holding a measurement, so the inch
    reading abstains and keeps main's pairing (rev7 Low 1). Scanned over the
    whole gap: the final run holds no word character, so the answer is the
    same with or without the exemption. A bounded regex search: no copy.
    """
    return _WORD_CHARACTER.search(text, start, end) is not None


def classify_german_high_marks(text):
    """-> (closes, opens, inches) for every `“` (U+201C) in a German low-high context.

    ONE shared decision for `_ambiguous_mark_roles`, `is_inch_mark` (including
    `_paired_spans.next_closer` / `next_opener`), and
    `pass_quality.analyze_outer_quote_regions` (Rule 15, #2357).

    `closes` and `opens` are `main`'s ordinary pairing, unchanged: a German
    speech still pairs across paragraph breaks, exactly as before. Only the
    inch-mark decision adds to that answer:

      * `inches`: a digit-adjacent `“` (number char immediately before) inside
        an open `„` when a later `“` in the SAME paragraph and same German
        segment (before any new `„`) can close the speech — a plain
        closer-shaped `“`, or a later digit-adjacent `“` when
        `is_measurement_continuation` confirms a measurement — and no
        sentence end at all lies between that `“` and the closer that would
        end the speech, apart from the terminal run directly before that
        closer. The end closer is the first later closer, unless that closer
        opens a quote which a later closer closes with no sentence end
        between them: then the speech really ends at the later closer
        (`„Seite 6“ sagte er.“ Komm“, sagte sie.`). Any `.`, `!`, `?` or `…`
        in between suppresses the inch reading, whatever follows it — a word,
        a dash, a bracket, a parenthesis or a second quote — so a dropped
        opener never certifies a merge (`„Seite 6“ sagte er. – Komm“`,
        `„Seite 6“ sagte er.)Komm“`, `„Seite 6“ sagte er. [Komm]“`). A period
        that ends the speech itself sits in the terminal run directly before
        its closer (`„Ein 6“ Brett.“ Dann …`) and is exempt, so a real inch
        mark is kept.

        A clause separator in the same gap (`,`, `;`, `:`, the en or em
        dash, or a hyphen with whitespace on one side) suppresses the inch
        reading too, as does a gap that holds no word character at all
        (`„Seite 6“ sagte er, Komm“`, `„Seite 6“:“`, `„Seite 6“,“`,
        `„Es ist 6““`): the gap is narration the source dropped an opener
        for, so `main`'s pairing is kept (rev7 Low 1). A real inch followed
        by a comma (`„Ein 6“ Brett, sagte er.“`) loses the inch exactly as
        `main` does; that is accepted and listed in the Limits.

        An UNPAIRED nested opener in the gap (`„Seite 6“ sagte er
        “Komm.“ …`) suppresses the inch reading for the same reason: the
        inch walk would swallow that renamed speech into SPOKEN. A nested
        quotation the source pairs with `”` before the closer
        (`„Ein 6“ Brett “Mahagoni” lang“`) is contained in the measured
        speech, so the inch is kept (rev8 Low 1).

        An empty gap before the next `”` (`„Es ist 6“”`) is the bare Polish
        `„…”` shape, so the mark is never an inch there either and `main`'s
        ordinary pairing decides (`„Es ist 6“” breit“ sagte er.`), matching
        `digit_ended_german_speech_closes`.

    The lookahead is paragraph-bounded, so a digit-adjacent `“` before a blank
    line never pairs across it; ordinary pairing is not paragraph-bounded
    (B1, #2463 r1). Every other convention is byte-identical to `main`.

    With no `„` in `text` there is no German low-high context, so the empty
    role sets are returned without scanning; `is_inch_mark` likewise keeps
    `main`'s answer for a `“` there.
    """
    if "„" not in text:
        # No shared mark: no `“` is in a German low-high context, and this scan
        # would otherwise cost ~41 ms on a 1.4 MB English book.
        return set(), set(), set()
    # ONE entry, last writer wins: strings are immutable, so holding the
    # previous text only keeps at most one chunk (~1 MB) alive and a later
    # call with a different object simply replaces it. See the cache tests.
    global _german_high_mark_cache
    cached_text, cached_result = _german_high_mark_cache
    if cached_text is text:
        return cached_result

    all_marks = [(m.start(), m.group()) for m in _QUOTE_MARKS_RE.finditer(text)]
    positions = [pos for pos, _ in all_marks]
    mark_at = dict(all_marks)
    quotes = [pos for pos, mark in all_marks if mark == "“"]
    de_openers = [pos for pos, mark in all_marks if mark == "„"]
    para_breaks = _paragraph_break_offsets(text)

    def para_of(pos):
        return bisect_right(para_breaks, pos)

    def next_english_mark(pos):
        """Next mark that can pair with `“`, skipping self-paired straight ones.

        In `„He said “it's "5" wide” to me.“` the `"` marks pair among
        themselves; letting them decide the next mark misreads the following
        `“` as a German closer and fragments the utterance.
        """
        index = bisect_right(positions, pos)
        while index < len(positions) and mark_at[positions[index]] in ('"', '＂'):
            index += 1
        return positions[index] if index < len(positions) else None

    def can_close_german(pos):
        """A `“` can close a pending `„`: no `”`, or only whitespace to it."""
        closer = next_english_mark(pos)
        if closer is None or mark_at[closer] != "”":
            return True
        for at in range(pos + 1, closer):
            if not text[at].isspace():
                return False
        return True

    def is_closer_shaped_german(pos):
        """False when `pos` is shaped like an English opener (` “Word` or `(“Word`)."""
        if is_opener_shaped(text, pos):
            # A padded German closer may precede the tag's comma (#2473).
            return text.startswith(",", pos + 1)
        if (pos > 0 and text[pos - 1] in "([{"
                and pos + 1 < len(text) and text[pos + 1].isalpha()):
            return False
        return True

    digit_before = {pos: (pos > 0 and is_number_char(text[pos - 1])) for pos in quotes}
    closer_candidate = {pos: can_close_german(pos) for pos in quotes}
    # The inch lookahead is bounded to the SAME paragraph and the SAME German
    # segment — a blank line or a new `„` starts a new one. This bound applies
    # only to the inch decision; `closes`/`opens` below stay main's.
    plain_closers_by_seg = defaultdict(list)
    digit_closers_by_seg = defaultdict(list)
    # A later digit-adjacent `“` is a closer only when it does not read as a
    # measurement (`8“ breit` is an inch mark, not the close of narration).
    measurement_continuation = {
        pos: is_measurement_continuation(text, pos)
        for pos in quotes if digit_before[pos]
    }
    any_closers_by_seg = defaultdict(list)
    for index, pos in enumerate(quotes):
        if closer_candidate[pos] and is_closer_shaped_german(pos):
            seg_key = (para_of(pos), bisect_right(de_openers, pos))
            if digit_before[pos]:
                digit_closers_by_seg[seg_key].append(index)
                if measurement_continuation[pos]:
                    continue
            else:
                plain_closers_by_seg[seg_key].append(index)
            any_closers_by_seg[seg_key].append(index)

    def first_later_in_seg(table, pos, after_index):
        candidates = table.get((para_of(pos), bisect_right(de_openers, pos)), ())
        found = bisect_left(candidates, after_index)
        return quotes[candidates[found]] if found < len(candidates) else None

    def last_later_in_seg(table, pos, after_index):
        candidates = table.get((para_of(pos), bisect_right(de_openers, pos)), ())
        return (quotes[candidates[-1]]
                if candidates and candidates[-1] >= after_index else None)

    # An UNPAIRED nested quote opened between the digit mark and the closer
    # (`… sagte er “Komm.“ …`) is not part of the measured speech: an inch
    # reading that spans it swallows that quote into SPOKEN (rev7: keep the
    # head/main reading there). A nested English quotation the source pairs
    # (`… “Mahagoni” …`) is contained in the speech, and the measured reading
    # may span it, so the inch mark is kept (rev8 Low 1).
    nested_openers = sorted(pos for pos in quotes if is_opener_shaped(text, pos))

    def holds_nested_opener(pos, end):
        """Is an unpaired opener-shaped `“` in `text[pos:end]`?

        `can_close_german` is the module's one pairing question (Rule 15): a
        nested `“` whose own `”` closes it before the closer cannot close the
        German speech, so it is an English quotation contained in the
        measured speech. Only an opener with no such partner before the
        closer is the dropped opener an inch reading must not swallow.
        """
        index = bisect_right(nested_openers, pos)
        while index < len(nested_openers) and nested_openers[index] < end:
            nested = nested_openers[index]
            index += 1
            partner = next_english_mark(nested)
            if (partner is not None and partner < end
                    and not can_close_german(nested)):
                continue
            return True
        return False

    def closer_ending_speech(pos, target):
        """-> the closer that ends the speech `pos`'s inch mark continues.

        A nearer closer that itself opens a quote a LATER closer closes with
        no sentence end between them is the next speech's dropped opening
        quote (`„Seite 6“ sagte er.“ Komm“, …`: the re-opened `Komm` closes
        later), so the speech's real end is that later closer. When a
        sentence ends after the nearer closer (`„Ein 6“ Brett.“ Dann sagte
        er. Komm“ …`, whatever separator follows the sentence) the later mark
        belongs to another sentence: the nearer closer ends this speech,
        exactly as on the rev4 head.

        The question is the guard's, asked with the same predicate: the range
        ends at `later + 1`, because the terminal run directly before a
        candidate closer is text between the two closers here, not the end of
        the speech the inch mark continues, and the final-run exemption must
        not hide it (rev7 Low 2).
        """
        after = bisect_right(quotes, target)
        # Fast path: every step below only asks whether a sentence end lies
        # before the next closer. With none before the LAST closer in the
        # segment, no step can stop, so the speech ends there. Without it a
        # paragraph with thousands of closers and no sentence end walks them
        # one by one for every digit mark (measured quadratic).
        last = last_later_in_seg(any_closers_by_seg, pos, after)
        if last is None:
            return target
        if not _sentence_end_outside_the_final_run(text, target + 1, last + 1):
            return last
        while True:
            later = first_later_in_seg(any_closers_by_seg, pos, after)
            if later is None:
                return target
            if _sentence_end_outside_the_final_run(text, target + 1, later + 1):
                return target
            target = later
            after = bisect_right(quotes, target)

    def inch_mark_close(pos, after):
        """-> the closer that makes `pos` an inch mark, or None.

        The inch reading is taken ONLY when there is no sentence end at all
        between `pos` and the closer that would end the speech, in the same
        paragraph, apart from the run of terminal punctuation and whitespace
        that sits directly before that closer. Whitespace, quote marks and the
        shape of that closer do not matter, and neither does what follows the
        sentence end (a dash, bracket, parenthesis or a second quote). No
        clause separator may lie in the gap either, no unpaired nested opener
        may lie before the closer, and the gap must hold at least one word
        character. Every other case abstains and keeps main's pairing.
        """
        target = first_later_in_seg(plain_closers_by_seg, pos, after)
        if target is None:
            digit_target = first_later_in_seg(digit_closers_by_seg, pos, after)
            if digit_target is not None and is_measurement_continuation(text, pos):
                target = digit_target
        if target is None:
            return None
        end = closer_ending_speech(pos, target)
        if (_sentence_end_outside_the_final_run(text, pos + 1, end)
                or _clause_separator_outside_the_final_run(text, pos + 1, end)
                or not _has_word_character(text, pos + 1, end)
                or holds_nested_opener(pos, end)):
            # A sentence ended, a clause separator followed, the gap holds no
            # word at all, or an unpaired nested opener lies before the
            # closer: this is not one measured speech. main closes here.
            return None
        return target

    # `main`'s ordinary pairing, unchanged: `“` closes `„…“`, opens `“…”`, and
    # a stray padded `„` is recognised exactly as before. Paragraph breaks do
    # NOT reset the pending `„`; only the inch lookahead above is bounded.
    closer_indices = defaultdict(list)
    segment = {pos: bisect_right(de_openers, pos) for pos in quotes}
    for index, pos in enumerate(quotes):
        if closer_candidate[pos]:
            closer_indices[segment[pos]].append(index)

    def later_closer_in_segment(pos, after_index):
        candidates = closer_indices.get(bisect_right(de_openers, pos), ())
        found = bisect_left(candidates, after_index)
        return found < len(candidates)

    closes, opens, inches = set(), set(), set()
    de_stack = []
    for pos, mark in all_marks:
        if mark == "„":
            de_stack.append(pos)
        elif mark == "“":
            after = bisect_right(quotes, pos)
            empty_gap = text.startswith("”", pos + 1)
            if (digit_before[pos] and de_stack
                    and not empty_gap and inch_mark_close(pos, after)):
                # An empty gap before the next `”` (`6“”`) is the bare Polish
                # `„…”` shape, so it abstains exactly as the analyzer's
                # `digit_ended_german_speech_closes` does; main's ordinary
                # pairing then keeps the text in the speech (#2463 r4 nit).
                inches.add(pos)
                continue
            closer = next_english_mark(pos)
            has_closer = closer is not None and mark_at[closer] == "”"
            if not closer_candidate[pos] and has_closer:
                # Real English content: nested only if a later `“` in this same
                # German segment can still close the pair. With no later `“`,
                # a real pending `„` (text directly after it) is closed here;
                # only a whitespace-padded `„` is a stray mark.
                stray = False
                if after == len(quotes):
                    if de_stack:
                        # A space before `“` means the pending `„` was a stray
                        # mark („ narration “Real speech.”); a real German
                        # closer follows the speech text directly (da.“).
                        stray = pos > 0 and text[pos - 1].isspace()
                        if not stray:
                            opener = de_stack[-1] + 1
                            stray = opener >= len(text) or text[opener].isspace()
                        # `„“Title” …”`: a `“` directly after the pending `„`
                        # with content before its `”`, and a later `”` to
                        # close the speech, opens an English title; it does
                        # not close an empty German speech (#2775).
                        opens_english = stray or (pos == de_stack[-1] + 1
                                                  and closer > pos + 1
                                                  and text.find("”", closer + 1) >= 0)
                    else:
                        opens_english = True
                elif (text[pos - 1].isalpha() and _is_closer_shaped(text, pos)
                      and (not later_closer_in_segment(pos, after)
                           or is_opener_shaped(text, quotes[after]))):
                    # A German title ends here even when the next speech
                    # opens with the same mark (#2982).
                    opens_english = False
                elif later_closer_in_segment(pos, after):
                    opens_english = True
                else:
                    # No later German closer in this segment. A padded gap
                    # (`” narration ”`) means this `“` closes German; an
                    # unpadded one is real English speech after a stray `„`.
                    stray = not (closer == pos + 1
                                 or text[pos + 1].isspace()
                                 or text[closer - 1].isspace())
                    opens_english = stray
            else:
                opens_english = False
                stray = False
            # A Polish title can leave a pending low mark. The next
            # English speech may itself start with another such title.
            if (closer is not None and mark_at[closer] == "„" and is_opener_shaped(text, pos)
                    and text[pos + 1].isalpha()):
                opens_english = True
            if opens_english or not de_stack:
                opens.add(pos)
                if stray and de_stack:
                    # The pending `„` was a stray mark, not a real opener.
                    de_stack.pop()
            else:
                closes.add(pos)
                de_stack.pop()

    result = (closes, opens, inches)
    _german_high_mark_cache = (text, result)
    return result


def _ambiguous_mark_roles(text):
    """-> (closer offsets, opener offsets) for marks shared between pairs.

    Delegates to `classify_german_high_marks` so closer, English-opener and
    inch-mark roles are decided in one place (Rule 15, #2357).
    """
    closes, opens, _inches = classify_german_high_marks(text)
    return closes, opens


# A `„` pair whose content holds the other convention's closer cannot say
# which mark closes it, so it casts no vote (`„6“”` and `„We leave at 6“.”`
# both read either way). The ambiguous shape is exactly the digit-ended speech
# the inch decision handles, so it must not settle the convention itself.
_CLEAR_GERMAN_LOW_HIGH = lazy_compile(r"„[^„“”\n]+“(?!”)")
_CLEAR_POLISH_LOW_HIGH = lazy_compile(r"„[^„“”\n]+”")
_low_high_convention_cache = (None, None)


def low_high_closes_with_polish_quote(text):
    """-> True when this text's low-high dialogue closes with `”` (Polish).

    `„` opens two conventions (`PAIRED`): German `„…“` and Polish `„…”`. The
    shared inch decision is defined only for the German closer, and rev1's
    scope decision requires every other convention to stay byte-identical to
    `main` (#2357, #2463 rev2 finding 1). Counted, not guessed: only a pair
    whose content holds neither closing mark votes, and the German reading
    wins a tie because `main`'s pairing is kept whenever this returns False.
    """
    if "„" not in text:
        return False
    global _low_high_convention_cache
    cached_text, cached_result = _low_high_convention_cache
    if cached_text is text:
        return cached_result
    german = len(_CLEAR_GERMAN_LOW_HIGH.findall(text))
    polish = len(_CLEAR_POLISH_LOW_HIGH.findall(text))
    result = polish > german
    _low_high_convention_cache = (text, result)
    return result


def digit_ended_german_speech_closes(text, position):
    """-> may a digit-adjacent `“` at `position` close a German low-high speech?

    Used by `pass_quality.analyze_outer_quote_regions` for the digit-ended
    speech followed directly by a stray `”` (`„We leave at 6“.”`). Three
    abstentions keep the remedy inside German low-high (#2463 rev2 finding 1,
    rev3 finding 1):

      * a text whose low-high dialogue closes with `”` is Polish, so that
        `”` is the pair's closer and `main`'s pairing is kept;
      * a number that begins the speech (`„6“”`) measures nothing before it,
        and `main`'s pairing is kept there too; and
      * an empty gap before the `”` (`„Na 6“”`, `„To ma 6“”.`) carries no
        punctuation separating the two closers, so it is also the bare Polish
        `„…”` shape; `main`'s pairing is kept rather than guessed.

    `classify_german_high_marks` abstains on the same empty gap, so the
    analyzer's inch set never disagrees with this predicate.

    Any uncertainty therefore falls back to `main`, which is always safe.
    """
    if text.startswith("”", position + 1):
        # Empty gap: `„…<digit>“”` is indistinguishable from a bare Polish
        # `„…”` pair, so the German-only reading must not split it.
        return False
    return (not low_high_closes_with_polish_quote(text)
            and _has_measured_word_before(text, position))


def _has_measured_word_before(text, position):
    """Is there a word between the `„` before `position` and the number there?"""
    opener = text.rfind("„", 0, position)
    return opener != -1 and any(
        char.isalpha() for char in text[opener + 1:position])


MIN_CONVENTION_PAIRS = 5

_CLOSE_FOLLOW = r"[\s,.;:!?…—–]"


def _count_guillemet_shapes(text, opener, closer):
    """-> how many marks are shaped like this direction's opener or closer.

    A padded pair votes together. A lone mid-line breadcrumb ("Menu »
    Next") casts no vote. Closing punctuation cannot start a speech.
    """
    # An ellipsis introducing a word (with optional space) or a lone ellipsis /
    # exclamation / question reply belongs to the opening speech (#3908). Keep
    # `closing_punct` strict for `closed` so a trailing ellipsis after a closer
    # (`» Oui «… Il`) still casts a closing vote.
    closing_punct = r"(?!…\w|\.\.\.\w)[.,;:!?…]"
    opening_block = (
        rf"(?!(?:…|\.\.\.)(?:[{HORIZONTAL_SPACE}]*(?:\w|[!?]+{closer})|{closer})"
        rf"|[!?]+{closer})[.,;:!?…]"
    )
    opened = re.findall(
        rf"(?m)(?:^[{HORIZONTAL_SPACE}]*{opener}|(?<!\S){opener}(?=\S))"
        rf"(?![{HORIZONTAL_SPACE}]*{opening_block})"
        rf"|(?:(?<!\S)|^[{HORIZONTAL_SPACE}]*(?:[—–][{HORIZONTAL_SPACE}]*)+)"
        rf"{opener}(?=[{HORIZONTAL_SPACE}]+(?:"
        rf"(?:(?:…|\.\.\.)[{HORIZONTAL_SPACE}]*)?(?:[^\s{opener}{closer}.,;:!?…]|[!?]+(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"|(?:…|\.\.\.)(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"[^{opener}{closer}\r\n]*[{HORIZONTAL_SPACE}]{closer}(?:{_CLOSE_FOLLOW}|$))",
        text,
    )
    closed = re.findall(
        rf"(?m)(?<=\S){closer}(?={_CLOSE_FOLLOW}|$)"
        rf"|{closer}(?={closing_punct}|[{HORIZONTAL_SPACE}]*$)", text)
    return len(opened) + len(closed)


def _chevron_direction(text, forward_open, forward_close):
    """-> (opener, closer) for one chevron pair in `text`, or (None, None)."""
    first_open = text.find(forward_open)
    first_close = text.find(forward_close)
    if first_open == -1 and first_close == -1:
        return None, None
    forward = _count_guillemet_shapes(text, forward_open, forward_close)
    reverse = _count_guillemet_shapes(text, forward_close, forward_open)
    if forward == reverse:
        forward_first = first_open != -1 and (
            first_close == -1 or first_open < first_close)
        return ((forward_open, forward_close) if forward_first
                else (forward_close, forward_open))
    return ((forward_open, forward_close) if forward > reverse
            else (forward_close, forward_open))


def get_guillemet_direction(text):
    """-> (opener, closer) for the text's guillemets, or (None, None).

    A text uses one direction: `«…»` (French, Russian, ...) or `»…«` (Danish,
    German chevrons). Pairing both directions independently makes every closer
    an opener too and labels the narration between speeches as spoken.

    Decided by how the marks sit against the text, not by which comes first:
    one stray mark before the first speech (a breadcrumb `Menu » Chapitre`)
    otherwise flipped the direction for the whole book and inverted every
    speech into narration. The first mark decides only a tie.
    Both modules ask this function for the direction.
    """
    return _chevron_direction(text, "«", "»")


def is_opener_shaped(text, position):
    """Is the mark at `position` followed by text and preceded by whitespace?

    A straight mark cannot say whether it opens or closes. One padded on both
    sides (`a " thing`) or glued to a word on its left is not where a speech
    begins.
    """
    before = text[position - 1] if position else "\n"
    after = text[position + 1] if position + 1 < len(text) else "\n"
    return before.isspace() and not after.isspace()


# A reply begins with a word. Marks may stand before it, but no stop or closing
# bracket, except an ellipsis. A reply can also be an ellipsis alone.
# The bound keeps a long run of marks linear: each mark looks 40 signs ahead.
_REPLY_START = lazy_compile(r"(?=\.\.\.|[^.,;:!?)\]}。，、；：！？）］｝」』】》〉»؟،۔·])(?:[^\w\s]|_){0,40}(?:[^\W_]|(?<=[.…])[\"＂])")
_UNSPACED = lazy_compile(r"(?:[^\w\s]|_){0,40}[\u3040-\u30ff\u3400-\u9fff]")
# A full-width sign is as good as a letter: `"OK！"Tom说` has no word spaces either.
_UNSPACED_BEFORE = lazy_compile(
    rf"(?:[\u3040-\u30ff\u3400-\u9fff]|[，。、；！？～）〉》」』】]|——|……)(?:[^\w\s]|_){{0,8}}[{HORIZONTAL_SPACE}]?\Z")
_INDENT = lazy_compile(r"[^\S\r\n]*")
_PARAGRAPH_BEGIN = lazy_compile(r"[\r\n]|\s\s")  # an empty or an indented line
_STRAIGHT_BESIDE_UNSPACED = lazy_compile(r"[\"＂][\u3040-\u30ff\u3400-\u9fff]")
_INNER_SPACE = HORIZONTAL_SPACE + "\u3000"
_LINE_BREAK_CHARS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_UNSPACED_WORD = lazy_compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_UNSPACED_TERM = lazy_compile(r"[^\W_](?:[^\n。！？!?；;：:]{0,18}[^\s。！？!?；;：:，,、])?")
_CLOSING_STOPS = frozenset(".,;:!?)]}。，、；：！？．）］｝」』】》〉»؟،؛۔·।॥")
_FOOTNOTE_MARK = lazy_compile(r"(?:\[(?:\d{1,4}|[A-Za-z])\]|\d{1,4}|[*†‡]{1,3})(?=[\s.,;:!?)\]—–-]|$)")
_SHAPE_OPEN = 1
_SHAPE_CLOSE = 2
_SHAPE_NEUTRAL = 0
_DEPTH_SKIP_COST = 2
_DEPTH_CONTRA_COST = 3


def _is_word_char(char):
    """Is `char` a letter, a digit or a vowel sign that ends a Hindi or Thai word?"""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _is_inner_space(char):
    """Is `char` horizontal whitespace that can pad the inside of straight quotes?"""
    return char.isspace() and char not in _LINE_BREAK_CHARS


def _get_quote_spacing(text, positions):
    """-> how many more straight quotes have a space inside than have none.

    Only a mark at the edge of a line counts: it opens at the start and closes
    at the end, in every language. Count spaced and unspaced edges apart so a
    hard-wrapped spaced-quote text only reads as unspaced when unspaced edges
    outnumber spaced ones by more than four to one (#3871). 0 when the edges
    don't tell.
    """
    spaced = unspaced = 0
    for at in positions:
        before, after = at, at + 1
        while before and text[before - 1].isspace() and text[before - 1] not in "\r\n":
            before -= 1
        while after < len(text) and text[after].isspace() and text[after] not in "\r\n":
            after += 1
        starts = not before or text[before - 1] in "\r\n"
        ends = after == len(text) or text[after] in "\r\n"
        if starts != ends:
            if after > at + 1 if starts else before < at:
                spaced += 1
            else:
                unspaced += 1
    if unspaced > 4 * spaced:
        return -(unspaced - spaced)
    return max(0, spaced - unspaced)


def _is_glued_opener_shaped(text, position):
    """Is the mark at `position` glued to the reply it starts, not a closer?

    A mark is closer-shaped when text precedes it and a word boundary
    follows. A speech that follows narration can start the same way, because
    the narration ends in punctuation instead of a space: after a dash,
    colon, bracket, slash, semicolon, ellipsis, symbol or a full stop without
    a space (`he said—"...no`, `:"…fine"`, `("...ok"`, `he said."...No."`).

    Shape, not a separator list: the mark opens when it is glued to what
    follows and that is a reply - a word, or an ellipsis, full stop or
    apostrophe run. A word after it needs no letter or digit before the mark
    (`he said"s` is narration, not a close); a punctuation-led reply may
    follow a letter too (`he said"...no`), because a closer glued straight to
    a word is not a word boundary and so was never closer-shaped anyway.
    """
    if position <= 0 or position + 1 >= len(text):
        return False
    before = text[position - 1]
    after = text[position + 1]
    if after.isspace():
        return False
    if after.isalpha():
        return not before.isalnum()
    return after in ".…'"


def is_speech_opener_shaped(text, position):
    """Can the straight mark at `position` open a speech?

    It can when whitespace or the start of the text precedes it
    (`is_opener_shaped`), or when it is glued to the reply it starts after a
    dash, bracket, colon, ellipsis or comma (`_is_glued_opener_shaped`:
    `Ma turned—"They`, `("They`, `said,"They`).
    """
    return is_opener_shaped(text, position) or _is_glued_opener_shaped(text, position)


_CLOSER_SENTENCE_END = frozenset(".!?。！？")
# Hiragana, Katakana (full/ext/halfwidth), CJK Ideographs (BMP/Ext A/Compat/Ext B-I),
# and Hangul Syllables, Jamo (NFD), and Compatibility Jamo (excludes invisible
# Hangul fillers U+115F, U+1160, U+3164, and U+FFA0).
_CJK_OR_HANGUL_FOLLOW = lazy_compile(
    r"[\u1100-\u115e\u1161-\u11ff\u3040-\u30ff\u3130-\u3163\u3165-\u318f"
    r"\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
    r"\uff65-\uff9f\U00020000-\U0003ffff]"
)


def is_glued_cjk_closer(text, position):
    """Does the straight mark at `position` close a sentence, with CJK or Hangul glued behind it (#3052)?

    `。"林` looks the same when the mark opens a speech after a sentence, so its
    place decides: the marks of its paragraph are paired, and this one is the
    second of a pair.
    """
    if position <= 0 or position >= len(text):
        return False
    mark = text[position]
    if (mark not in ('"', "＂") or text[position - 1] not in _CLOSER_SENTENCE_END
            or not _CJK_OR_HANGUL_FOLLOW.match(text, position + 1)):
        return False
    plain = _mark_index(text, mark)[1]
    first = bisect_left(plain, _paragraph_start(text, position))
    end = bisect_left(plain, _paragraph_end(text, position))
    return (end - first) % 2 == 0 and (bisect_left(plain, position, first, end) - first) % 2 == 1


def _is_closer_shaped(text, position):
    """Does `position` sit after text and before a word boundary?

    A self-paired mark (`"`, `＂`) cannot say whether it opens or closes;
    text before it and a word boundary after it mark a closer. Shared by
    both self-paired inside-speech branches in `is_inch_mark` (#2398).
    """
    following = position + 1
    return (position > 0 and not text[position - 1].isspace()
            and (following >= len(text) or not text[following].isalnum()))


def _skip_spaces(text, index):
    """-> offset of the first non-space at or after `index`."""
    while index < len(text) and text[index] in HORIZONTAL_SPACE:
        index += 1
    return index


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
# Words that join two measurements (`6" by 8"`) or name the unit after one.
_MEASURE_LINKS = frozenset(("by", "x", "and", "to"))
_MEASURE_UNITS = frozenset((
    "wide", "long", "tall", "high", "deep", "thick", "thin", "broad",
    "across", "square", "cubic", "diameter", "radius",
    "inch", "inches", "foot", "feet", "ft", "cm", "mm", "meter", "meters",
    "metre", "metres", "kilometer", "kilometre", "mile", "miles", "pound",
    "pounds", "lb", "lbs", "oz", "kg", "gram", "grams", "g", "litre",
    "liter", "litres", "liters", "gallon", "gallons"))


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
    return BLANK_LINE.match(text, offsets[index - 1]).end() if index else 0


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


def _number_ends_at(text, index):
    """-> offset just past the number starting at `index`, or -1 if none.

    A decimal separator is part of the number only when a digit follows it,
    so `8.5` and `8,5` are one number while `8, next` is not.
    """
    end = index
    while end < len(text):
        if is_number_char(text[end]):
            end += 1
        elif (text[end] in ",."
              and end + 1 < len(text) and is_number_char(text[end + 1])):
            end += 2
        else:
            break
    return end if end > index else -1


def _number_ends_at_a_mark(text, index):
    """Does a number starting at `index` end at a quote mark (`8"`)?

    The second half of a measurement: a linked number (`6" by 8"`, `6" and
    8”`) or one that follows a unit word (`6" wide, 8"`). Without the mark
    the number is narration (`5" and 3 of them nodded`).
    """
    number_end = _number_ends_at(text, index)
    return (number_end != -1 and number_end < len(text)
            and text[number_end] in _PAIRED_MARKS)


def _unit_word_ends_measurement(text, index):
    """Does the unit word at `index` finish the measurement inside its clause?

    The same requirement the link branch has: what follows must confirm the
    reading. Confirmed by the end of the text, a quote mark, or a comma, `×`
    or link word whose number a quote mark follows (`6" wide and 8"`). Any
    other word, or a sentence end with text after it, starts narration
    (`Room 12" deep in the cellar`, `Room 12" deep. The shelf was 8" deep.`),
    so the `12"` mark must close the speech (#2318).
    """
    index = _skip_spaces(text, index)
    if index >= len(text):
        return True
    if text[index] in _PAIRED_MARKS:
        return True
    if text[index] in ",×":
        return _number_ends_at_a_mark(text, _skip_spaces(text, index + 1))
    end = index
    while end < len(text) and text[end].isalpha():
        end += 1
    if text[index:end].casefold() in _MEASURE_LINKS:
        return _number_ends_at_a_mark(text, _skip_spaces(text, end))
    return False


def is_measurement_continuation(text, position, *, allow_unfinished=False):
    """Does the text after this number-preceded mark still read as a measurement?

    Consulted when no plain closer is left in the paragraph (every later one
    is number-preceded). Unambiguous evidence: a unit word that finishes the
    measurement in its own clause (`6" wide`, `6" wide and 8"`), or a second
    number linked by `by`/`x`/`×`/`and`/`,`/`to` that is itself followed by a
    quote mark (`6" by 8"`, and the mixed `6" and 8”`). A link word and a
    number in narration (`5" and 3 of them nodded`) are not evidence, because
    no quote mark follows the second number; that closes the speech (#2318).
    A unit word followed by narration (`Room 12" deep in the cellar`, `Room
    12" deep. The shelf was 8" deep.`) is not evidence either, and closes the
    speech. Anything else closes it (`12" she said`).
    """
    index = _skip_spaces(text, position + 1)
    if index >= len(text):
        return False
    if text[index] in ",×":
        return _number_ends_at_a_mark(text, _skip_spaces(text, index + 1))
    end = index
    while end < len(text) and text[end].isalpha():
        end += 1
    word = text[index:end].casefold()
    if word in _MEASURE_LINKS:
        return _number_ends_at_a_mark(text, _skip_spaces(text, end))
    if word in _MEASURE_UNITS:
        # For an unclosed speech a unit alone makes the close doubtful.
        # Only a complete measurement can establish a literal inch mark.
        return allow_unfinished or _unit_word_ends_measurement(text, end)
    return False


def is_inch_mark(text, position, mark, inside_speech=False, opener=None):
    """Is the number-preceded `mark` at `position` a measurement, not a delimiter?

    Outside speech a measurement is a measurement anywhere, including at the
    end of a line (`The board was 6"`). A paragraph-final mark is a reprise
    closer instead when the paragraph holds an odd number of earlier plain
    marks (`"Part two ends 5"`), which is how a continued speech prints.

    Inside open speech the number may instead be the end of the sentence, so
    the next mark decides:

      - the same mark (a self-paired `"`): an inch mark unless the next
        non-number-preceded same mark is closer-shaped (text before it, word
        boundary after it), because that one would then have to open;
      - a different opener (`“`, `„`, `«`, `「`, ...): an inch mark unless
        that opener's own non-number-preceded closer comes before any new
        opener of it.

    When every later closer is number-preceded, none of them can close the
    speech, and `is_measurement_continuation` decides from the text after the
    mark; otherwise this mark closes.

    A mark with no later closer before the next opener (or the paragraph end)
    can be the only way to close the speech, so it closes whatever word
    follows. A speech continued into the next paragraph is not distinguished:
    the next paragraph opens with the same mark whether it continues this
    speech or begins a new one, so a number-preceded mark with no later closer
    always closes (#2314).

    One predicate for `_paired_spans`, pass_quality's analyzer and
    `_has_quote_delimiter`, and the three-pass repair (#2314).
    """
    if position <= 0 or not is_number_char(text[position - 1]):
        return False
    # An ordinal item reference (`No. 3"`) is not an inch measurement when
    # outside speech (e.g. flipped-parity unclosed-paragraph reprise) and not
    # followed by an explicit measurement continuation.
    if not inside_speech:
        digit_start = position
        while digit_start > 0 and text[digit_start - 1].isdigit():
            digit_start -= 1
        if (digit_start < position
                and re.search(r"(?:^|\W)No\.[ \t]+$", text[max(0, digit_start - 10):digit_start])
                and not is_measurement_continuation(text, position, allow_unfinished=True)):
            return False
    if mark == "“":
        # German low-high (`„…“`) shares `“` with the English opener `“…”`:
        # delegate to the single shared classifier so `_ambiguous_mark_roles`,
        # `is_inch_mark` and `pass_quality.analyze_outer_quote_regions` can
        # never disagree (Rule 15, #2357). With no `„` in the text the
        # classifier returns no inch marks, so this is `main`'s answer.
        return position in classify_german_high_marks(text)[2]
    after = position + 1
    while after < len(text) and text[after].isspace():
        after += 1
    if not inside_speech and after < len(text) and text[after] == mark:
        # `12" "Next` and `12""Next`: the mark before the new quote is an
        # inch mark, not that quote's delimiter.
        return True
    if inside_speech and opener is not None and opener != mark:
        paragraph_end = _paragraph_end(text, position)
        closers = _closer_marks(opener)
        if opener in closers:
            # A self-paired opener (`"`, `＂`) cannot tell its own marks apart,
            # so any later plain one may be the closer.
            bound = paragraph_end
        else:
            # A closer after the next opener of this speech belongs to that
            # speech, so only marks before it can close this one.
            next_opener = _next_mark(text, opener, position + 1, paragraph_end)
            bound = paragraph_end if next_opener == -1 else next_opener
        next_closer = _next_plain_mark(
            text, closers, position + 1, bound)
        if next_closer != -1 and _is_glued_opener_shaped(text, next_closer):
            # A mark that opens the next speech cannot close this one, and
            # neither can anything after it (`“Room 5” he said. Later, ”no”
            # came back.`, #2318).
            next_closer = -1
        if next_closer == -1:
            later = _next_any_mark(text, closers, position + 1, bound)
            if later == -1:
                # Nothing else can close this speech, so this mark closes,
                # whatever word follows (`“It was 1945” long ago.`).
                return False
            # Only number-preceded marks are left; one of them must become
            # the closer, and the text after this one decides
            # (`6” by 8”` keeps it, `12” she said` closes).
            return is_measurement_continuation(text, position)
        if next_closer == position + 1 and text[next_closer] == mark:
            # `“12””`: the second same mark is the real closer and this one is
            # its decoration, as main reads it.
            return False
        if opener in closers:
            # A self-paired opener has no distinct closer character; judge the
            # later mark by shape, just like the same-mark branch below (#2398).
            return _is_closer_shaped(text, next_closer)
        return True
    if position + 1 >= len(text) or text[position + 1] in "\r\n":
        if inside_speech:
            return False
        if (_ends_paragraph(text, position)
                and _odd_earlier_marks(text, position, mark)):
            # A paragraph that re-opened the quote has no closer but this one,
            # so it still closes. With balanced earlier marks it cannot. The
            # parity caller cannot see depth at all; the analyzer reaches this
            # only outside speech, where the same imbalance is the only clue
            # that a CRLF paragraph re-opened its quote (#2314).
            return False
        return True
    if not inside_speech:
        return True
    paragraph_end = _paragraph_end(text, position)
    next_position = _next_plain_mark(text, (mark,), position + 1, paragraph_end)
    if next_position == -1:
        if _next_mark(text, mark, position + 1, paragraph_end) == -1:
            # This mark is the only thing that can close the speech, so it
            # does.
            return False
        return is_measurement_continuation(text, position)
    # Closer-shaped means text before the mark and a word boundary after it.
    # A mark glued to a reply that follows a dash, colon, bracket, slash,
    # semicolon, ellipsis, symbol or no-space full stop is an opener whatever
    # follows it (`—"...no`, `:"…fine"`, `("...ok"`, `he said."...No."`), so
    # it decides nothing here and this mark closes as always.
    if _is_glued_opener_shaped(text, next_position):
        return False
    return _is_closer_shaped(text, next_position)


def _has_non_inch_high_mark(text, start, end, inches):
    """Is there a `“` in `[start, end)` that is not a shared inch mark?

    `_paired_spans` asks this to decide whether a `”` belongs to a Polish
    low-high pair. It consults the shared classifier's `inches` set so an inch
    mark (measurement text) does not cancel the pair, while every delimiter
    still does exactly as on `main` (#2463 L6).
    """
    at = text.find("“", start, end)
    while at != -1:
        if at not in inches:
            return True
        at = text.find("“", at + 1, end)
    return False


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


# The only attributions the #3092 release trusts (Rule 15: one table). Each
# is a subject pronoun and a reporting verb that agree, written subject first
# Reply attribution shapes for mixed-mark reprise release (#3092, #3383, #3384).
_REPLY_ENGLISH_VERBS = ("said", "asked", "answered", "replied", "called", "shouted",
                        "whispered", "cried", "added", "murmured", "muttered")
_REPLY_FRENCH_VERBS = {
    # 3rd person singular takes il/elle; a vowel ending needs the -t- link.
    "singular": ("dit", "répondit", "reprit", "demanda-t", "cria-t", "ajouta-t",
                 "murmura-t", "répliqua-t"),
    "singular_plain": ("dit", "répondit", "reprit", "demanda", "cria", "ajouta",
                       "murmura", "répliqua"),
    "plural": ("dirent", "répondirent", "reprirent", "demandèrent", "crièrent",
               "ajoutèrent", "murmurèrent", "répliquèrent"),
}
_REPLY_OTHER_LANG_PAIRS = (
    # Spanish (number-agreed, both orders + sentence-initial capitalized subject)
    [f"{p} {v}" for p in ("él", "ella", "Él", "Ella")
     for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{v} {p}" for p in ("él", "ella")
       for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{p} {v}" for p in ("ellos", "ellas", "Ellos", "Ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    + [f"{v} {p}" for p in ("ellos", "ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    # German (number-agreed, both orders + inverted 1sg; capitalized Sie is plural-only)
    + [f"{p} {v}" for p in ("er", "sie", "Er")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{v} {p}" for p in ("er", "sie", "ich")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{p} {v}" for p in ("wir", "sie", "Wir", "Sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    + [f"{v} {p}" for p in ("wir", "sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    # Russian (gender/number-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("он", "Он")
       for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{v} он" for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{p} {v}" for p in ("она", "Она")
       for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{v} она" for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{p} {v}" for p in ("они", "Они")
       for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    + [f"{v} они" for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    # Italian (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("lui", "lei", "ella", "Lui", "Lei", "Ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    + [f"{v} {p}" for p in ("lui", "lei", "ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    # Portuguese (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("ele", "ela", "Ele", "Ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    + [f"{v} {p}" for p in ("ele", "ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    # Dutch (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("hij", "zij", "ze", "Hij", "Zij", "Ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    + [f"{v} {p}" for p in ("hij", "zij", "ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    # Polish (gender-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("on", "On")
       for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{v} on" for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{p} {v}" for p in ("ona", "Ona")
       for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
    + [f"{v} ona" for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
)
_REPLY_ATTRIBUTIONS = frozenset(
    [f"{pronoun} {verb}" for pronoun in ("he", "she", "they", "I", "we", "you",
                                         "He", "She", "They", "We", "You")
     for verb in _REPLY_ENGLISH_VERBS]
    # Exclude inverted `verb + you` because `you` is also an object pronoun (`called you.`).
    + [f"{verb} {pronoun}" for pronoun in ("he", "she", "they", "I", "we")
       for verb in _REPLY_ENGLISH_VERBS]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["singular"] for pronoun in ("il", "elle")]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["plural"] for pronoun in ("ils", "elles")]
    + [f"{pronoun} {verb}" for pronoun in ("il", "elle", "Il", "Elle") for verb in _REPLY_FRENCH_VERBS["singular_plain"]]
    + [f"{pronoun} {verb}" for pronoun in ("ils", "elles", "Ils", "Elles") for verb in _REPLY_FRENCH_VERBS["plural"]]
    + _REPLY_OTHER_LANG_PAIRS)
_LABEL_COMBINING_MARKS = "".join(
    chr(cp) for cp in range(0x0300, 0x10000)
    if unicodedata.category(chr(cp)) in ("Mn", "Mc")
)


def _fold_speaker_label_key(name):
    """Single NFC + case-fold key for speaker_labels and reply corroboration (Rule 15)."""
    from speaker_identity import get_case_folded
    collapsed = remove_silent_word_characters(" ".join(name.split()))
    return get_case_folded(unicodedata.normalize("NFC", collapsed))


_REPLY_HONORIFICS = frozenset((
    "Mr.", "Mrs.", "Ms.", "Miss", "Dr.", "Prof.", "Capt.", "Rev.",
    "Lt.", "Col.", "Insp.", "Det.", "Sen.", "Sir", "Lady", "Lord",
    "Msgr.", "Comdr.", "Fr.", "Mme.", "M.", "Sra.", "Sr.", "Hr.",
))
_REPLY_STACKED_HONORIFICS = frozenset((
    ("Rev.", "Dr."),
    ("Rev.", "Fr."),
    ("Rev.", "Mr."),
    ("Rev.", "Msgr."),
    ("Prof.", "Dr."),
    ("Lt.", "Col."),
    ("Lt.", "Comdr."),
    ("Det.", "Insp."),
))
# Owner Decision 1 default: role-noun replies (`said the foreman.`) require
# speaker_names corroboration. Populate this frozenset to re-enable stateless
# role nouns without touching any other code.
_REPLY_STATELESS_ROLE_NOUNS = frozenset()
_REPLY_PAIR_RE = lazy_compile(r"[^\W\d_]+(?: |-t-|-)[^\W\d_]+")
_REPLY_NAME_PART = rf"[^\W\d_](?:[^\W\d_]|[{_LABEL_COMBINING_MARKS}])*"
_REPLY_NAME_TOKEN = rf"{_REPLY_NAME_PART}(?:['’-]{_REPLY_NAME_PART})*"
_REPLY_ENGLISH_VERB_ALT = "|".join(_REPLY_ENGLISH_VERBS)
_REPLY_TITLED_SUBJECT_RE = lazy_compile(
    rf"((?:(?:[^\W\d_]{{1,5}}\.|Miss|Sir|Lady|Lord) ){{1,2}})"
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_BARE_NAME_RE = lazy_compile(
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_SUBJECT_RE = lazy_compile(
    rf"(the|a|an|The|A|An) ([a-z]+(?:[- ][a-z]+)?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_INVERTED_RE = lazy_compile(
    rf"({_REPLY_ENGLISH_VERB_ALT}) (the|a|an) ([a-z]+(?:[- ][a-z]+)?)\b"
)
_REPLY_TERMINAL_RE = lazy_compile(r"(?:[!?]+|\.(?!\.))")


def _is_capitalized_name(token):
    nfc = unicodedata.normalize("NFC", token)
    if not nfc or not nfc[0].isupper() or not any(ch.islower() for ch in nfc):
        return False
    # Marks left after NFC should not hide adjacent capitals or a plural suffix.
    letters = "".join(ch for ch in nfc if unicodedata.category(ch) not in ("Mn", "Mc"))
    for index, part in enumerate(re.split(r"['’ʼ-]", letters)):
        if not part or not part[0].isupper() or (index and not any(ch.islower() for ch in part)):
            return False
        if any(a.isupper() and b.isupper() for a, b in zip(part, part[1:], strict=False)):
            return False
        if len(part) >= 2 and part[-2].isupper() and part[-1] == "s":
            return False
    return True


def _get_corroborated_names(speaker_names):
    if not speaker_names:
        return frozenset()
    allowed = set()
    for name in speaker_names:
        if not isinstance(name, str) or not get_speaker_identity_key(name):
            continue
        if not is_speaker_merge_allowed(name, name):
            continue
        folded = _fold_speaker_label_key(name)
        bare = re.sub(r"^(?:the|a|an)[ -]", "", folded)
        if bare != folded and not is_speaker_merge_allowed(bare, bare):
            continue
        allowed.add(folded)
    return frozenset(allowed)


def _is_corroborated_reply_role(role, corroborated_names):
    if not is_speaker_merge_allowed(role, role):
        return False
    if _REPLY_STATELESS_ROLE_NOUNS and role in _REPLY_STATELESS_ROLE_NOUNS:
        return True
    if not corroborated_names:
        return False
    return (
        role in corroborated_names
        or f"the {role}" in corroborated_names
        or f"a {role}" in corroborated_names
        or f"an {role}" in corroborated_names
    )


def _match_reply_core(text, pos, limit, corroborated_names=None):
    """-> end offset of a closed-evidence attribution core at `pos`, or None."""
    pair = _REPLY_PAIR_RE.match(text, pos, limit)
    if pair is not None and pair.group() in _REPLY_ATTRIBUTIONS:
        return pair.end()
    role_inv = _REPLY_ROLE_INVERTED_RE.match(text, pos, limit)
    if role_inv is not None and _is_corroborated_reply_role(role_inv.group(3), corroborated_names):
        return role_inv.end()
    role_sub = _REPLY_ROLE_SUBJECT_RE.match(text, pos, limit)
    if role_sub is not None and _is_corroborated_reply_role(role_sub.group(2), corroborated_names):
        return role_sub.end()
    titled = _REPLY_TITLED_SUBJECT_RE.match(text, pos, limit)
    if titled is not None:
        titles = tuple(titled.group(1).split())
        name = titled.group(2)
        valid_titles = (
            (len(titles) == 1 and titles[0] in _REPLY_HONORIFICS)
            or titles in _REPLY_STACKED_HONORIFICS
        )
        if valid_titles and all(_is_capitalized_name(part) for part in name.split()):
            return titled.end()
    if corroborated_names:
        bare = _REPLY_BARE_NAME_RE.match(text, pos, limit)
        if bare is not None:
            name = bare.group(1)
            if (all(_is_capitalized_name(part) for part in name.split())
                    and _fold_speaker_label_key(name) in corroborated_names):
                return bare.end()
    return None


def _read_reply_attribution(text, start, limit, corroborated_names=None):
    """-> the end of a strict closed-pattern attribution starting at `start`, or None.

    Accepts closed-table pronoun/verb pairs (in English, French, Spanish, German,
    Russian, Italian, Portuguese, Dutch and Polish), titled English speakers,
    and speaker-corroborated bare names or role NPs, followed directly by
    terminal punctuation (single `.` or stacked `!`/`?`).
    """
    core_end = _match_reply_core(text, start, limit, corroborated_names)
    if core_end is None:
        return None
    term = _REPLY_TERMINAL_RE.match(text, core_end, limit)
    if term is None:
        return None
    stop = term.end()
    if stop < limit and not text[stop].isspace():
        return None
    return stop


def _is_turn_opener_char(char):
    """True when `char` can open an independent reply (uppercase or caseless letter)."""
    return char.isupper() or unicodedata.category(char) == "Lo"


def _is_independent_quote_turn(text, pairs, index, corroborated_names=None):
    """Check each adjacent reply through to its attribution or paragraph end."""
    limit = _paragraph_end(text, pairs[index][1])
    while True:
        start, end = pairs[index]
        body = text[start:end].strip()
        is_lone_ellipsis = body in ("…", "...")
        if not (is_speech_opener_shaped(text, start - 1)
                and (_is_turn_opener_char(text[start]) or is_lone_ellipsis)
                and _is_closer_shaped(text, end) and end < limit):
            return False
        punctuation = text[end - 1]
        if punctuation not in _DASH_SENTENCE_END + ",":
            return False
        after = end + 1
        while after < limit and text[after].isspace():
            after += 1
        # A comma needs a tag ("Go," he said). A terminal mark can also
        # stand alone or lead into another independently evidenced reply.
        if after == limit:
            return punctuation != ","
        if index + 1 < len(pairs) and after == pairs[index + 1][0] - 1:
            if punctuation == ",":
                return False
            index += 1
            continue
        # Release only an attribution the closed rules account for in full.
        stop = _read_reply_attribution(text, after, limit, corroborated_names)
        if stop is None:
            return False
        while stop < limit and text[stop].isspace():
            stop += 1
        if stop == limit or _is_turn_opener_char(text[stop]):
            # A verb cannot be an abbreviation, so its mark ends the sentence.
            return True
        if index + 1 == len(pairs) or stop != pairs[index + 1][0] - 1:
            return False
        index += 1


def _is_mixed_reprise_close(text, pairs, index, marks, paragraph_starts,
                            corroborated_names=None):
    """Can the straight close stand despite the stray curly opener (#3092, #3384)?

    The pair reopens at a paragraph break, has a stray mid-paragraph curly
    opener inside, then closes before a reporting tag and a separate turn.
    """
    if index + 1 == len(pairs):
        return False
    start, end = pairs[index]
    following, last = pairs[index + 1]
    if following - 1 not in paragraph_starts:
        return False
    at = bisect_left(marks, end)
    if at < 2 or marks[at + 1:at + 3] != [following - 1, last]:
        return False
    reopen, curly = marks[at - 2:at]
    if not (start - 1 < reopen < curly < end):
        return False
    # The report is one evidenced attribution after a single space (#3092, #3383).
    report = _read_reply_attribution(text, end + 2, following - 1, corroborated_names)
    return (text[reopen] == text[end] and reopen in paragraph_starts
            and text[curly] == "“" and curly not in paragraph_starts
            and _is_closer_shaped(text, end) and text[end + 1] == " "
            and report is not None and not text[report:following - 1].strip()
            and _is_independent_quote_turn(text, pairs, index + 1, corroborated_names))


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
        full = max(inside, key=inside.get, default=0)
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


def _paired_spans(text, *, release_mixed=True, speaker_names=None, by_shape=True):
    if by_shape and _STRAIGHT_BESIDE_UNSPACED.search(text):
        joined, offsets = _join_fixed_width_lines(text)
        if len(joined) < len(text):
            return [(offsets[start - 1] + 1, offsets[end]) for start, end in _paired_spans(
                joined, release_mixed=release_mixed, speaker_names=speaker_names)]
    corroborated_names = _get_corroborated_names(speaker_names) if release_mixed else frozenset()
    spans = []
    split_pairs = {}
    used_de = set()  # a `„` consumed by one closer convention is not reused
    guillemet_opener = get_guillemet_direction(text)[0]
    breaks = starts = marks = None
    masks = {}
    # `“` closes „…“, opens “…”, or acts as an inch mark. Resolve each
    # occurrence once through the shared classifier, then skip non-openers when
    # looking for openers and vice versa (#2357).
    closes, opens = _ambiguous_mark_roles(text)
    inches = classify_german_high_marks(text)[2]
    shared = _get_low_high_pairs(text, closes, inches)
    spans.extend((start + 1, end) for start, end in shared.items())
    used_de.update(start for start in shared if text[start] == "„")

    def prepare():
        """-> (breaks, offsets where a paragraph begins), built once per call.

        Lazy on purpose: a text whose openers never close completes no pair and
        so pays no paragraph scan at all, which the unclosed-opener cost test
        pins.
        """
        nonlocal breaks, starts
        if breaks is None:
            breaks = _paragraph_breaks(text)
            starts = {after for _at, after in breaks}
        return breaks, starts

    def get_marks():
        """-> sorted offsets of every paired quote mark, built once per call."""
        nonlocal marks
        if marks is None:
            marks = [found.start() for found in _PAIRED_MARK_RE.finditer(text)]
        return marks

    def narration_breaks(opener):
        """-> offsets of the breaks this opener does NOT re-open."""
        mask = masks.get(opener)
        if mask is None:
            mask = [at for at, after in prepare()[0]
                    if not text.startswith(opener, after)]
            masks[opener] = mask
        return mask

    for opener, closer in PAIRED:
        if opener in ("«", "»") and opener != guillemet_opener:
            continue
        if opener == closer:
            # Straight quotes cannot be told apart, so they can only be paired
            # by position - and in a book that mixes “ ” with " ", one
            # unmatched straight mark shifts every pair after it and the
            # "span" swallows the narration between two unrelated quotes. That
            # is not hypothetical: it marked `The kettle began to hiss.` as spoken in
            # seriesa18 and inflated the misattribution rate.
            #
            # So a straight pair answers the SAME question a distinct-mark pair
            # does: does a narration break sit between these two marks? A break
            # the next paragraph re-opens with this same mark is a continued
            # speech, not a close. The old blanket "no blank line in any
            # straight pair" answered a different question, and lost the first
            # paragraph of every continued speech with it.
            positions = []
            for match in re.finditer(re.escape(opener), text):
                position = match.start()
                # A mark immediately after a number can be an inch mark (5"
                # wide), outside a span or inside one; the predicate answers
                # from the mark's own context. Parity is all this pairing
                # has, so a paragraph-final mark stays a reprise closer while
                # the paragraph holds an unmatched earlier mark.
                if is_inch_mark(text, position, opener,
                                len(positions) % 2 == 1):
                    continue
                positions.append(position)
            if not positions:
                continue
            # A mark that begins a paragraph re-opens this quote, so it can
            # never be a closer, and only an opener-shaped mark may pair
            # across a paragraph break.
            blank_lines = [at for at, _after in prepare()[0]]
            runs = narration_breaks(opener)

            spacing = _get_quote_spacing(text, positions)
            lines = [0, *(found.end() for found in _LINE_BREAK_RE.finditer(text))]
            unspaced = _STRAIGHT_BESIDE_UNSPACED.search(text) is not None

            def can_be_stray(position, *, spacing=spacing, blank_lines=blank_lines, positions=positions):
                # A mark with a reply right behind it opens. With a space inside
                # every quotation, each mark has the shape of the other kind, so
                # shape proves nothing. Where the lines don't show the spacing,
                # a stray mark leaves an odd count of marks in its paragraph.
                if _REPLY_START.match(text, position + 1):
                    return False
                if spacing:
                    return spacing < 0
                paragraph = bisect_right(blank_lines, position)
                start = blank_lines[paragraph - 1] if paragraph else 0
                end = blank_lines[paragraph] if paragraph < len(blank_lines) else len(text)
                return (bisect_left(positions, end) - bisect_left(positions, start)) % 2 == 1

            def ends_speech(position):
                # A mark glued to a colon or a dash looks like a closer too.
                # So does one after a colon or an opening bracket.
                return (_is_closer_shaped(text, position) and not _is_glued_opener_shaped(text, position)
                        and text[position - 1] not in ":([{：（［｛")

            def begins_speech(position):
                # A mark before a stop or a closing bracket ends a speech, also after a space.
                return is_opener_shaped(text, position) and _REPLY_START.match(text, position + 1)

            def has_inner_spaces(start, end, opener=opener):
                # Chinese and Japanese put no space between words, so a space
                # after one mark and before the next lies inside the marks.
                # A hard wrap may place a single line break right beside either
                # mark or its inner space (#3871).
                left = start + 1
                if left < end and text[left] in "\r\n":
                    left += 2 if text.startswith("\r\n", left) else 1
                right = end - 1
                if right > left and text[right] in "\r\n":
                    right -= 2 if right >= 1 and text[right - 1:right + 1] == "\r\n" else 1
                if left >= right or not (_is_inner_space(text[left]) and _is_inner_space(text[right])):
                    return False
                after = end + 1
                if after < len(text) and text[after] in "\r\n":
                    after += 2 if text.startswith("\r\n", after) else 1
                if after < len(text) and _UNSPACED.match(text, after):
                    return True
                prev = start - 1
                min_prev = max(0, start - 4)
                while prev >= min_prev and text[prev] != opener and (
                        text[prev] in "\r\n" or (not text[prev].isalnum() and not text[prev].isspace())):
                    prev -= 1
                if prev >= 0 and _UNSPACED.match(text[prev]):
                    pos = left
                    while pos < right and (_is_inner_space(text[pos]) or text[pos] in "\r\n"):
                        pos += 1
                    return pos <= right and bool(_UNSPACED.match(text, pos))
                return False

            def is_spaced_punct_pair(start, end):
                # Spaced non-CJK quote such as `He said," Come here ".` or `Il dit :" Oui ".`
                if end - start <= 2 or not (_is_inner_space(text[start + 1]) and _is_inner_space(text[end - 1])):
                    return False
                left_ok = start == 0 or text[start - 1] in ":([{,*：（［｛" or text[start - 1].isspace()
                right_ok = (end + 1 == len(text) or text[end + 1] in _CLOSING_STOPS
                            or text[end + 1] in "—–*_[")
                return left_ok and right_ok

            def mark_shape(position, opener=opener):
                # Disjoint opener / closer / neutral shape for the depth solver.
                if position > 0 and position + 1 < len(text):
                    before_ch, after_ch = text[position - 1], text[position + 1]
                    if _UNSPACED.match(after_ch):
                        # Unspaced CJK has no word spaces around marks. A stop
                        # or a comma proves nothing: `"好吧，"李雷說` closes and
                        # `他走了。"你好` opens. A space after text can be a slip
                        # (`"走吧。 "他說`). Only a line start, a colon or a
                        # bracket proves an opener (`："那`).
                        if before_ch in HORIZONTAL_SPACE and position >= 2 and not text[position - 2].isspace():
                            return _SHAPE_NEUTRAL
                        if before_ch.isspace() or before_ch in ":([{：（［｛":
                            return _SHAPE_OPEN
                        return _SHAPE_NEUTRAL
                    if (not after_ch.isspace() and after_ch not in _CLOSING_STOPS
                            and _UNSPACED_BEFORE.search(text, max(0, position - 10), position)):
                        # In unspaced CJK, a mark glued between two signs or words
                        # can close (`"好吧，"——他`, `"倒了』"[4]向导`) or open
                        # (`他走了。"……好`, `他看。"4月"`).
                        return _SHAPE_NEUTRAL
                    if after_ch in "。！？!?" and _UNSPACED_BEFORE.search(text, max(0, position - 10), position):
                        after = position + 1
                        while after < len(text) and text[after] in "。！？!?…":
                            after += 1
                        if text.startswith(opener, after):
                            # `他喊："？！"她笑了。`: a reply that holds only signs.
                            return _SHAPE_OPEN if before_ch in ":：" else _SHAPE_NEUTRAL
                    if _UNSPACED.match(before_ch):
                        if after_ch in HORIZONTAL_SPACE + "\n" and _UNSPACED.match(text, position + 2):
                            # A slip (`指着" 甲"字`) or a hard wrap (`寫著是"⏎賈氏宗祠`).
                            return _SHAPE_NEUTRAL
                        after = position + 1
                        while after < len(text) and text[after] in _CLOSING_STOPS:
                            after += 1
                        if text.startswith(opener, after):
                            # `畫上了一個"？"，`: the marks hold only a sign.
                            return _SHAPE_NEUTRAL
                    if before_ch in "\r\n" and after_ch in HORIZONTAL_SPACE:
                        after = _skip_spaces(text, position + 1)
                        if _REPLY_START.match(text, after) and not text[after].islower():
                            # A slip (`" Never!"`), not a wrapped closer (`"Wait.⏎" she said.`).
                            return _SHAPE_OPEN
                    if before_ch in "\r\n" and after_ch in "—–-":
                        # `"—never"` and the wrapped closer in `"Wait.⏎"—she said.`
                        # look the same.
                        return _SHAPE_NEUTRAL
                    note = _FOOTNOTE_MARK.match(text, position + 1)
                    if not before_ch.isspace():
                        # Trailing ellipsis after closer (`"order"… That's`, `"good."… I`) unless
                        # glued to a reply word (`he said"...no`, `:"…fine"`).
                        if after_ch == "…" or text.startswith("...", position + 1):
                            after_ell = position + (2 if after_ch == "…" else 4)
                            if (after_ell >= len(text) or text[after_ell].isspace()
                                    or text[after_ell] in _CLOSING_STOPS
                                    or text[after_ell] in "—–-"):
                                return _SHAPE_CLOSE
                        # A dash or a footnote mark glued after a closing sign
                        # (`."—he`, `?"—"No"`, `""—`, `."30`, `)"[4]`, `."*`).
                        if (not before_ch.isalnum() and before_ch not in ":([{"
                                and (after_ch in "—–-" or note)):
                            return _SHAPE_CLOSE
                    elif (before_ch in HORIZONTAL_SPACE and note
                            and (not after_ch.isdigit() or text[note.end():note.end() + 1] in "\r\n")):
                        # A slip (`hurt? "[4]`). A number with words behind it opens (`"12 men`).
                        return _SHAPE_NEUTRAL
                    glued = position - 1 if before_ch == opener else position
                    if glued and text[glued - 1] in ".,?!" and after_ch.isalpha():
                        # `"Go home,"he said.` lost a space where the mark closes and
                        # `he said,"Go home."` where it opens. Both look the same.
                        return _SHAPE_NEUTRAL
                if _REPLY_START.match(text, position + 1) and (
                        is_opener_shaped(text, position)
                        or not _is_word_char(text[position - 1]) and text[position + 1] != opener):
                    return _SHAPE_OPEN
                if ends_speech(position):
                    return _SHAPE_CLOSE
                if position + 1 < len(text) and text[position + 1] in _CLOSING_STOPS:
                    after = position + 1
                    while after < len(text) and text[after] in ".?!？！":
                        after += 1
                    if after > position + 1 and is_opener_shaped(text, position) and (
                            text[after:after + 1].isalnum() or text.startswith(opener, after)):
                        # `a ".45 calibre"` or `a "?"`: a sign can begin the words.
                        return _SHAPE_OPEN
                    return _SHAPE_CLOSE
                return _SHAPE_NEUTRAL

            def ends_paragraph(position, opener=opener):
                after = _skip_spaces(text, position + 1)
                if after >= len(text):
                    return True
                if text[after] not in "\r\n":
                    return False
                rest = after
                while rest < len(text) and text[rest].isspace():
                    rest += 1
                return (rest >= len(text) or text[rest] == opener
                        or _paragraph_end(text, position) <= after)

            def is_introduced(position):
                # `he cried, "Come back!"`: the text before a quotation inside
                # a speech does not end a sentence.
                before = position - 1
                while before >= 0 and text[before].isspace():
                    before -= 1
                return before >= 0 and (text[before].isalnum() or text[before] in ",;:")

            def is_soft_wrapped(position, line_starts, paragraph_starts, blank_line_paras):
                # A single line break inside a paragraph wraps a nested quote
                # when the line above ends mid-sentence, or when this text
                # separates paragraphs by blank lines rather than single newlines.
                if not line_starts.get(position) or position in paragraph_starts:
                    return False
                return blank_line_paras or is_introduced(position)

            def pair_segment_by_depth(seg, reopens, stops, paragraph_starts, line_starts,
                                      continued_starts, line_reopens, blank_line_paras=False,
                                      spacing=spacing, blank_lines=blank_lines, opener=opener,
                                      unspaced=unspaced, keep_whole_lines=False):
                """Solve straight-quote nesting depth (0/1/2) on one unbroken segment.

                #3868 (missing closer) and #3870 (nested closer `""`) share one
                rule: track depth 0 (narration), 1 (outer speech) and 2 (nested
                quotation inside speech), starting and ending at depth 0, and
                pick the reading of minimum penalty. Skipping a stray/unclosed
                mark is allowed only at depth 0 (never inside open speech, so
                narration between speeches is not swallowed).
                """
                def continues_line_above(mark, speech_start):
                    # Where every paragraph is one line, a speech runs on only from
                    # a line that holds its first mark or opens with a mark itself.
                    # A stray mark (`起来" 她坐下。`) must not swallow the next line.
                    above = line_reopens.get(mark)
                    return above is not None and (speech_start in opening or not text[speech_start + 1].isspace()) and (
                        above <= speech_start or text[_INDENT.match(text, above).end()] == opener)

                def opens_term(i):
                    # `他說的"自由"，你信嗎`: no space or colon shows where a term inside
                    # a Chinese or Japanese speech opens, but words stand on both sides
                    # of its first mark. A comma before its second mark ends a tag, and
                    # so does a stop with no other sign behind that mark (not
                    # `他說"走吧！"，我說"好。"，`).
                    p = seg[i]
                    if i + 1 == len(seg) or not p or not _UNSPACED_WORD.match(text[p - 1]):
                        return False
                    end = seg[i + 1]
                    stop = text[end - 1] in "。！？!?" and text[end + 1:end + 2] in _CLOSING_STOPS
                    return bool(_UNSPACED_TERM.fullmatch(text, p + 1, end - stop))

                n = len(seg)
                if n < 2:
                    return []
                if (spacing == 0 and n % 2 == 0
                        and all(
                            _is_inner_space(text[seg[k] + 1]) and _is_inner_space(text[seg[k + 1] - 1])
                            and (is_spaced_punct_pair(seg[k], seg[k + 1])
                                 or (seg[k] > 0 and seg[k + 1] + 1 < len(text)
                                     and not (text[seg[k] - 1].isascii() and text[seg[k + 1] + 1].isascii())))
                            for k in range(0, n, 2)
                        )):
                    # Spaced-quote segment with no edge signal (e.g. Thai/CJK/French).
                    out = []
                    for k in range(0, n, 2):
                        a, b = seg[k], seg[k + 1]
                        if b - a > 1 and (is_opener_shaped(text, a) or _is_unbroken(stops, a, b)):
                            out.append((a + 1, b))
                    return out

                shapes = [mark_shape(p) for p in seg]
                # Marks at a line start, also the second one of a text that begins with two.
                begins_line = {p for p in seg if not p or line_starts.get(p) or p == 1 and text[0] == opener}
                # A speech runs on for free only from a mark that surely opens.
                opening = begins_line | {p for p, shape in zip(seg, shapes, strict=True) if shape == _SHAPE_OPEN}

                # Precompute boundary crossings between adjacent marks in O(n).
                crossed_stop = [False] * n
                crossed_blank = [False] * n
                crossed_nl = [False] * n
                si = bisect_right(stops, seg[0])
                bi = bisect_right(blank_lines, seg[0])
                n_stops, n_blanks = len(stops), len(blank_lines)
                for idx in range(1, n):
                    prev_p, cur_p = seg[idx - 1], seg[idx]
                    while si < n_stops and stops[si] <= prev_p:
                        si += 1
                    if si < n_stops and stops[si] < cur_p:
                        crossed_stop[idx] = True
                    while bi < n_blanks and blank_lines[bi] <= prev_p:
                        bi += 1
                    if bi < n_blanks and blank_lines[bi] < cur_p:
                        crossed_blank[idx] = True
                    if _LINE_BREAK_RE.search(text, prev_p + 1, cur_p):
                        crossed_nl[idx] = True

                # A Chinese or Japanese line with an even count of marks holds whole
                # speeches. A speech from the lines above that runs into it costs as
                # much as a dropped mark. Otherwise one slip could swap the roles in
                # all the lines below.
                enters_whole_line = [False] * n
                first = 0
                for idx in range(1, n + 1) if keep_whole_lines else ():
                    if idx == n or crossed_nl[idx]:
                        enters_whole_line[first] = (idx - first) % 2 == 0 and bool(
                            _STRAIGHT_BESIDE_UNSPACED.search(text, seg[first], seg[idx - 1] + 2))
                        first = idx

                # States:
                # 0=out
                # 1=d1(opener-shaped, clean), 2=d1(plain, clean)
                # 3=d2(opener-shaped), 4=d2(plain)
                # 5=d1(opener-shaped, nested), 6=d1(plain, nested)
                # 7=d1(opened by closer-shaped mark; cannot nest or cross stops)
                inf = 1 << 60
                # The small costs of all marks together stay below one stride.
                stride = 8 * n + 8
                costs = [[inf] * 8 for _ in range(n + 1)]
                opens = [[-1] * 8 for _ in range(n + 1)]
                back = [[None] * 8 for _ in range(n + 1)]
                costs[0][0] = 0

                def relax(dst_i, dst_s, cand_cost, open_pos, prev_i, prev_s, span):
                    if cand_cost < costs[dst_i][dst_s]:
                        costs[dst_i][dst_s] = cand_cost
                        opens[dst_i][dst_s] = open_pos
                        back[dst_i][dst_s] = (prev_i, prev_s, span)

                for i in range(n):
                    cur = costs[i]
                    cur_open = opens[i]
                    p = seg[i]
                    shape = shapes[i]
                    is_reopen = p in reopens
                    opener_ok = is_opener_shaped(text, p)

                    # Invalidate depth states that cannot cross the boundary before seg[i].
                    stop_cut = bool(i and crossed_stop[i])
                    blank_cut = bool(i and crossed_blank[i])
                    c0 = cur[0]
                    enter_cost = _DEPTH_SKIP_COST * stride if enters_whole_line[i] else 0
                    c1 = cur[1] + enter_cost
                    c2 = inf if stop_cut else cur[2] + enter_cost
                    c3 = inf if blank_cut else cur[3] + enter_cost
                    c4 = cur[4] + enter_cost
                    c5 = cur[5] + enter_cost
                    c6 = inf if stop_cut else cur[6] + enter_cost
                    c7 = inf if stop_cut else cur[7] + enter_cost

                    if c0 < inf:
                        # 1. Open outer speech (0 -> d1), tried before skip to break ties
                        # left-to-right. An unsure opener loses a tie against a sure one.
                        if shape == _SHAPE_CLOSE:
                            relax(i + 1, 7, c0 + _DEPTH_CONTRA_COST * stride, p, i, 0, None)
                        else:
                            dst = 1 if opener_ok or p in begins_line else 2
                            relax(i + 1, dst, c0 + (2 if shape == _SHAPE_NEUTRAL else 0), p, i, 0, None)
                            if shape == _SHAPE_OPEN and not opener_ok:
                                # `he cried—"put it down.` may run on into the next
                                # paragraph, but `"Go home,"he said.` only lost a
                                # space. With this cost, a stray mark before it
                                # is dearer than reading that mark as a closer.
                                relax(i + 1, 1, c0 + 5 * stride // 4, p, i, 0, None)
                        # 2. Inner-spaced CJK pair (i -> i + 2 at depth 0, cost 0).
                        if i + 1 < n and seg[i + 1] - p > 1 and has_inner_spaces(p, seg[i + 1]):
                            relax(i + 2, 0, c0, -1, i, 0, (p + 1, seg[i + 1]))
                        # 3. Skip stray / unclosed mark at depth 0. A doubled mark is one
                        # slip: where neither a space nor a word shows which of the two
                        # is right (`走吧。""他說`), dropping one costs half, and a little
                        # more than a speech that runs on (`"好。""走吧。⏎"快點。"`).
                        doubled = (shape == _SHAPE_NEUTRAL and i > 0 and p - seg[i - 1] == 1
                                   or i + 1 < n and seg[i + 1] - p == 1 and shapes[i + 1] == _SHAPE_NEUTRAL)
                        relax(i + 1, 0, c0 + (stride + 4 if doubled else _DEPTH_SKIP_COST * stride + 1), -1, i, 0, None)

                    for state, c_val, d2_state, nested_outer in (
                        (1, c1, 3, False),
                        (2, c2, 4, False),
                        (5, c5, 3, True),
                        (6, c6, 4, True),
                    ):
                        if c_val >= inf:
                            continue
                        op = cur_open[state]
                        soft_wrap = is_soft_wrapped(p, line_starts, paragraph_starts, blank_line_paras)
                        # 1. Reopen outer speech across paragraph / verse / CRLF line break.
                        # After a nested quote already closed inside this speech, only
                        # outer text before the break lets it run on, not a paragraph
                        # that ended on a closing quote (#3868). At a single line break
                        # a new speech is likelier, so there it costs half a skipped mark,
                        # and a hard wrap is no paragraph at all. A mark that reopens the
                        # speech explains why it runs into a whole line.
                        if shape != _SHAPE_CLOSE and (is_reopen or p in line_reopens) and (
                                not nested_outer or text[seg[i - 1] + 1:p].strip()):
                            if p in continued_starts or is_reopen and not nested_outer and op in opening:
                                relax(i + 1, state, c_val - enter_cost, op, i, state, None)
                            elif (is_reopen or not soft_wrap) and continues_line_above(p, op):
                                line_cost = 0 if is_reopen and op in opening else stride
                                relax(i + 1, state, c_val - enter_cost + line_cost, op, i, state, None)
                        # 2. Open nested quotation inside speech (d1 -> d2). A line-start
                        # opener can nest only when both its closer and the outer closer
                        # sit on the same line (not when a line break intervenes, which is
                        # a continuation or a new speaker turn, #3868).
                        if shape == _SHAPE_NEUTRAL and opens_term(i):
                            # Only a tie-breaker, dearer than one more plain pair. A cost
                            # in strides adds up over a page with many such terms, until
                            # it is cheaper to swap speech and narration from the first
                            # mark to the last one.
                            relax(i + 1, d2_state, c_val + 8, op, i, state, None)
                        if shape == _SHAPE_OPEN and (not is_reopen or soft_wrap):
                            line_nest_ok = (
                                not line_starts.get(p)
                                or (not nested_outer and i + 2 < n
                                    and not _LINE_BREAK_RE.search(text, p, seg[i + 2]))
                            )
                            if line_nest_ok and not is_reopen:
                                # Immediately adjacent `""Word` is usually a doubled
                                # opening mark rather than a nested quote starting on
                                # the first character; still cheaper than dropping both
                                # marks of a real `""Never!" he cried."` speech.
                                adj_cost = 5 * stride // 2 if p - op == 1 else 0
                                relax(i + 1, d2_state, c_val + adj_cost, op, i, state, None)
                            elif soft_wrap:
                                # A line that breaks inside a sentence is a hard
                                # wrap, so its first mark can open a quotation.
                                # Only the first one costs: two would cost more
                                # than dropping both marks of the outer speech.
                                wrap_cost = 0 if nested_outer else _DEPTH_CONTRA_COST * stride
                                relax(i + 1, d2_state, c_val + wrap_cost, op, i, state, None)
                        # 3. Close outer speech (d1 -> 0) when non-empty. A mark in `reopens`
                        # reopens a continued speech and can never close it; a speech that
                        # already nested depth 2 must close on a real closer.
                        if not is_reopen and p - op > 1:
                            if nested_outer:
                                if shape == _SHAPE_CLOSE:
                                    relax(i + 1, 0, c_val, -1, i, state, (op + 1, p))
                                elif shape == _SHAPE_NEUTRAL:
                                    # `"他说："走吧。"我就走了。"她说`: only when the
                                    # flat reading contradicts a mark's shape.
                                    relax(i + 1, 0, c_val + stride, -1, i, state, (op + 1, p))
                            else:
                                close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                                tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                                relax(i + 1, 0, c_val + close_pen * stride + tie_pen, -1, i, state, (op + 1, p))

                    if c7 < inf:
                        op = cur_open[7]
                        if not is_reopen and p - op > 1:
                            close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                            tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                            relax(i + 1, 0, c7 + close_pen * stride + tie_pen, -1, i, 7, (op + 1, p))

                    for state, c_val, d1_state in ((3, c3, 5), (4, c4, 6)):
                        if c_val >= inf:
                            continue
                        # Close nested quotation (d2 -> d1_nested); never close depth 2 on an opener.
                        if shape != _SHAPE_OPEN:
                            relax(i + 1, d1_state, c_val, cur_open[state], i, state, None)
                        # One mark can close both quotations at the end of a
                        # paragraph (`he cried, "Come back!"`), also after a full
                        # stop when the next paragraph opens with a mark.
                        if (shape == _SHAPE_CLOSE and ends_paragraph(p)
                                and (is_introduced(seg[i - 1])
                                     or (i + 1 < n and (seg[i + 1] in paragraph_starts
                                                        or continues_line_above(seg[i + 1], cur_open[state]))))):
                            # Dearer than half a skip pair, so a normal pair before
                            # `,"--narration` stays cheaper; cheaper than a lost opener.
                            relax(i + 1, 0, c_val + 3 * stride // 2, -1, i, state,
                                  (cur_open[state] + 1, p))

                if unspaced and not keep_whole_lines and costs[n][0] >= stride:
                    # Only a text with a slip needs that cost. Where every mark fits, a
                    # speech may close and another one open in a line (`走。⏎好，"他說，"你⏎留下。"`).
                    # There the cost would add up until it is cheaper to swap the whole page.
                    return pair_segment_by_depth(
                        seg, reopens, stops, paragraph_starts, line_starts, continued_starts,
                        line_reopens, blank_line_paras, keep_whole_lines=True)

                out = []
                idx, st_now = n, 0
                while idx > 0:
                    step = back[idx][st_now]
                    if step is None:
                        break
                    prev_i, prev_s, span = step
                    if span is not None:
                        out.append(span)
                    idx, st_now = prev_i, prev_s
                out.reverse()
                return out

            def pair(positions, reopens, stops, narration, paragraph_starts, line_starts,
                     continued_starts, line_reopens, spacing=spacing, blank_lines=blank_lines):
                """-> straight pairs, reading each mark in `reopens` as a reopening.

                Only an opener-shaped mark may pair across a break in `stops`,
                and no pair crosses a break in `narration`. Precompute the next
                non-reopening mark once; the old inner scan restarted at every
                opener and was quadratic on a straight-quote reprise chain.
                """
                if by_shape and spacing <= 0 and positions:
                    blank_line_paras = (bool(blank_lines)
                                        and len(blank_lines) >= sum(
                                            1 for pos, br in line_starts.items()
                                            if br and pos not in paragraph_starts))
                    pairs = []
                    seg_start = 0
                    ni = bisect_right(narration, positions[0])
                    n_narr = len(narration)
                    for idx in range(1, len(positions)):
                        prev_p, cur_p = positions[idx - 1], positions[idx]
                        while ni < n_narr and narration[ni] <= prev_p:
                            ni += 1
                        if ni < n_narr and narration[ni] < cur_p:
                            pairs.extend(pair_segment_by_depth(
                                positions[seg_start:idx], reopens, stops,
                                paragraph_starts, line_starts, continued_starts, line_reopens,
                                blank_line_paras))
                            seg_start = idx
                    pairs.extend(pair_segment_by_depth(
                        positions[seg_start:], reopens, stops,
                        paragraph_starts, line_starts, continued_starts, line_reopens,
                        blank_line_paras))
                    return pairs

                next_plain = [len(positions)] * len(positions)
                last = len(positions)
                for candidate_index in range(len(positions) - 1, -1, -1):
                    next_plain[candidate_index] = last
                    if positions[candidate_index] not in reopens:
                        last = candidate_index
                pairs, index, nested = [], 0, False
                while index + 1 < len(positions):
                    start = positions[index]
                    if (by_shape and not nested and index + 2 < len(positions) and ends_speech(start)
                            and begins_speech(positions[index + 1])
                            and not has_inner_spaces(start, positions[index + 1])
                            and ends_speech(positions[index + 2]) and can_be_stray(start)):
                        # A stray closing mark before a whole quotation. Pairing
                        # it would swap speech and narration from here on (#3691).
                        index += 1
                        continue
                    candidate_index = next_plain[index]
                    while candidate_index < len(positions) and positions[candidate_index] - start <= 1:
                        candidate_index = next_plain[candidate_index]
                    if candidate_index >= len(positions):
                        index += 1
                        continue
                    end = positions[candidate_index]
                    if not _is_unbroken(narration, start, end):
                        # Every later mark crosses that same break too.
                        index += 1
                        if (index + 1 < len(positions) and _is_closer_shaped(text, end)
                                and not (by_shape and _is_glued_opener_shaped(text, end))
                                and is_opener_shaped(text, positions[index + 1])
                                and text[end + 1:positions[index + 1]].strip()):
                            # This mark closes the speech and the next one opens
                            # another. The text between them is a reporting tag
                            # or narration, not a quotation (#3667).
                            index += 1
                        continue
                    if (not is_opener_shaped(text, start)
                            and not _is_unbroken(stops, start, end)):
                        # A reprise break looks the same after a real opener and
                        # after a stray mark in narration (`a " thing.\n\n"Go,"`).
                        # Only an opener-shaped mark may carry a pair across one;
                        # otherwise the narration up to the next speech is spoken.
                        index += 1
                        continue
                    pairs.append((start + 1, end))
                    # That mark may open a quotation inside this speech instead.
                    nested = is_speech_opener_shaped(text, end)
                    index = candidate_index + 1
                return pairs

            curly = [at for at in get_marks() if text[at] in "“”"]
            claimed = {position for position in positions if curly and _is_claimed_by_curly(
                text, position, get_marks(), curly, closes)}

            # Chinese and Japanese paragraphs begin with ideographic spaces.
            indents = " \t\r\n\u3000" if by_shape else " \t\r\n"
            line_starts = {at: _get_breaks_before(text, at, indents)[1] for at in positions}

            def count_failures(pairs, positions, unit, owned=claimed, line_starts=line_starts):
                """-> {unit: its marks the pairs fail}.

                A mark fails when no pair covers it, unless an unpaired curly
                mark owns it: dropping it is the repair. An owned mark fails
                when a pair covers it. A pair also fails when it closes on a mark
                that begins a reply at the start of a line.
                """
                opens = [start for start, _end in pairs]
                failed = Counter()
                for position in positions:
                    covering = bisect_right(opens, position + 1) - 1
                    covered = covering >= 0 and pairs[covering][1] >= position
                    if covered == (position in owned):
                        failed[unit(position)] += 1
                for _start, end in pairs:
                    if by_shape and line_starts.get(end) and mark_shape(end) == _SHAPE_OPEN:
                        failed[unit(end)] += 1
                return failed

            def get_unit(*readings, blank_lines=blank_lines):
                """-> (mark offset -> its group of paragraphs).

                Paragraphs that a pair of any reading joins form one group, so
                every reading's pairs lie wholly inside one group.
                """
                firsts, lasts = [], []
                for first, last in sorted(
                        (bisect_right(blank_lines, start - 1), bisect_right(blank_lines, end))
                        for reading in readings for start, end in reading):
                    if lasts and first <= lasts[-1]:
                        lasts[-1] = max(lasts[-1], last)
                    elif first < last:
                        firsts.append(first)
                        lasts.append(last)

                def get_group(mark_offset):
                    paragraph = bisect_right(blank_lines, mark_offset)
                    index = bisect_right(firsts, paragraph) - 1
                    return firsts[index] if index >= 0 and paragraph <= lasts[index] else paragraph
                return get_group

            def is_nested_line_term(index, crlf_wrap, positions=positions):
                # Both the term and its speech close on this line. In
                # damaged text require a later opener on the same line,
                # or unrelated lines can look like nesting (#2943, #2944).
                if not 0 < index < len(positions) - 2:
                    return False
                previous, at, inner, outer = positions[index - 1:index + 3]
                if not (is_opener_shaped(text, previous) and is_opener_shaped(text, at)
                        and _is_closer_shaped(text, inner) and _is_closer_shaped(text, outer)
                        and not _LINE_BREAK_RE.search(text, at, outer)):
                    return False
                return crlf_wrap or (index + 3 < len(positions)
                                     and is_opener_shaped(text, positions[index + 3])
                                     and not _LINE_BREAK_RE.search(text, outer, positions[index + 3]))

            paragraphs, paragraph_starts = prepare()
            reopens = paragraph_starts.copy()
            # Each later mark at the start of a line -> where the line above starts.
            line_reopens = {}
            verse = []
            for index, at in enumerate(positions):
                if line_starts[at] and at not in paragraph_starts:
                    crlf_wrap = "\r\n" in line_starts[at]
                    if is_nested_line_term(index, crlf_wrap):
                        verse.clear()
                        continue
                    line_reopens[at] = lines[bisect_right(lines, _get_breaks_before(text, at, indents)[0]) - 1]
                    if crlf_wrap:
                        reopens.add(at)
                    if is_opener_shaped(text, at):
                        verse.append(at)
                        continue
                # Consecutive line openers after an opener and before a
                # mid-line closer keep the middle lines spoken (#2947).
                first = index - len(verse) - 1
                if (len(verse) >= 2 and first >= 0 and _is_closer_shaped(text, at)
                        and (is_opener_shaped(text, positions[first])
                             or (by_shape and first >= 2 and is_opener_shaped(text, positions[first - 2])
                                 and not _LINE_BREAK_RE.search(text, positions[first - 2], positions[first])
                                 and bool(text[positions[first] + 1:verse[0]].strip())
                                 and not _LINE_BREAK_RE.search(
                                     text, positions[first] + 1,
                                     verse[0] - len(line_starts.get(verse[0], "")))))):
                    reopens.update(verse)
                verse.clear()
            crlf = [found.start() for found in re.finditer("\r\n", text)]
            reopened = re.compile("[ \t\r\n]*" + re.escape(opener))
            stops = sorted(blank_lines + crlf)
            pairs = pair(positions, reopens, stops,
                         sorted(runs + [at for at in crlf if not reopened.match(text, at)]),
                         paragraph_starts, line_starts, reopens, line_reopens)
            if release_mixed and claimed:
                for index, (start, end) in enumerate(pairs):
                    if end in claimed and _is_mixed_reprise_close(
                            text, pairs, index, get_marks(), paragraph_starts,
                            corroborated_names):
                        # Save the two turns. Let the normal repairs and the
                        # low-high vote see exactly the original pairs.
                        split_pairs[start, pairs[index + 1][1]] = pairs[index:index + 2]
            if count_failures(pairs, positions, lambda position: 0):
                # #2507 repairs only a paragraph whose marks main cannot all
                # pair, or where an unpaired curly mark owns a straight one.
                # Reopen at line starts outside nested terms and drop owned
                # marks unless they close an earlier speech. Repair only groups of
                # paragraphs where it leaves fewer marks failing, and never
                # where it re-reads a mark of paragraphs main pairs fully.
                kept = [position for position in positions if position not in claimed]
                again = reopens | line_reopens.keys()
                # A mismatched continuation still ends at its own closer
                # even without a nested term before the speech (#2945).
                if claimed:
                    plain = [at for at in positions if at not in paragraph_starts or at in claimed]
                    ends = [end for _start, end in pairs]
                    extra_closers, continued = set(), set()
                    for damaged in claimed:
                        paragraph = bisect_right(blank_lines, damaged)
                        index = bisect_left(plain, damaged)
                        if not paragraph or not index:
                            continue
                        boundary, after = paragraphs[paragraph - 1]
                        tail = plain[index - 1]
                        if (tail >= boundary or tail in claimed or not is_opener_shaped(text, tail)
                                or _has_break_between(runs, tail, boundary)):
                            continue
                        last = bisect_left(ends, tail) - 1
                        if last >= 0 and line_starts[ends[last]]:
                            continue
                        if damaged == after and not text.startswith("”", after + 1):
                            extra_closers.add(get_marks()[bisect_right(get_marks(), damaged)])
                        elif (text.startswith("“", after) and _is_closer_shaped(text, damaged)
                              and get_marks()[bisect_left(get_marks(), damaged) - 1] == after):
                            extra_closers.add(damaged)
                            continued.add(boundary)
                    if extra_closers:
                        kept = sorted(kept + list(extra_closers))
                        runs = [at for at in runs if at not in continued]
                repaired = pair(kept, again, stops, runs, paragraph_starts, line_starts, reopens, line_reopens)
                unit, own_unit = get_unit(pairs, repaired), get_unit(pairs)
                failing = count_failures(pairs, positions, unit)
                left = count_failures(repaired, kept, unit, owned=())
                own = count_failures(pairs, positions, own_unit)
                sound = {unit(at) for at in again - reopens if not own[own_unit(at)]}
                fixed = {group for group, count in failing.items()
                         if left[group] < count and group not in sound}
                pairs = sorted(
                    [found for found in pairs if unit(found[0] - 1) not in fixed]
                    + [found for found in repaired if unit(found[0] - 1) in fixed])
            spans.extend(pairs)
        else:
            # One rule for every pair, short or long: a blank line inside it
            # must be followed by the same mark and nothing else. A long speech
            # is fine (#1533, 9 of Dorian Gray's speeches run past 2,000
            # characters), and so is a speech whose paragraphs each re-open the
            # quotation. A break followed by narration is a separate speech, so
            # a pair reaching across it has swallowed narration - and its length
            # says nothing about that, which is why no pair is exempt. A
            # rejected pair advances to the next opener, as the old bounded
            # regex did.
            def next_any_opener(search_from, opener=opener):
                candidate = text.find(opener, search_from)
                while candidate != -1 and (
                        candidate in closes or candidate in inches):
                    candidate = text.find(opener, candidate + 1)
                return candidate

            def next_opener(search_from):
                candidate = next_any_opener(search_from)
                while candidate != -1 and (candidate in shared or candidate in used_de):
                    candidate = next_any_opener(candidate + 1)
                return candidate

            def next_closer(search_from, opener=opener, closer=closer):
                """-> the next closer offset that neither opens English nor is an inch mark, or -1.

                A mark the role classifier calls an English opener (`opens`,
                populated only for `“`) is skipped. Number-preceded inch marks
                are skipped via `is_inch_mark`, which shares
                `classify_german_high_marks` for German low-high (`„…“`, #2357).
                """
                candidate = text.find(closer, search_from)
                while candidate != -1 and (
                        candidate in opens
                        or is_inch_mark(text, candidate, closer, True,
                                        opener=opener)):
                    candidate = text.find(closer, candidate + 1)
                return candidate

            position = next_opener(0)
            end, bad_breaks, unclosed = 0, None, None
            while position != -1:
                # Rejected openers can share one distant closer. Cache that
                # forward search and inspect offsets without copying every
                # remaining interior substring.
                if end <= position:
                    end = next_closer(position + 1)
                if end == -1:
                    break
                if (opener == "„" and closer == "”"
                        and _has_non_inch_high_mark(text, position + 1, end,
                                                    inches)):
                    # A `“` that the shared classifier does not call an inch
                    # mark before this `”` means the mark belongs to English
                    # or German speech, not to a Polish low-high pair. An inch
                    # mark is measurement text and never a delimiter, so it
                    # does not cancel the pair (#2463 L6).
                    position = next_opener(position + 1)
                    continue
                if bad_breaks is None:
                    bad_breaks = narration_breaks(opener)
                if position + 1 < end and _is_unbroken(bad_breaks, position, end):
                    if unclosed is None and not _has_only_reopenings(text, position, end):
                        unclosed = _get_unclosed_openers(
                            text, _get_offsets(next_any_opener),
                            _get_offsets(next_closer), bad_breaks, get_marks())
                    # An unclosed opener here always has a later opener: with
                    # none, its closer lies past a narration break.
                    if unclosed and position in unclosed and _LINE_BREAK_RE.search(
                            text, position, next_any_opener(position + 1)):
                        # No closer of its own: main's pair would run across a
                        # line into the next quotation's closer (#2507).
                        position = next_opener(position + 1)
                        continue
                    spans.append((position + 1, end))
                    if opener == "„":
                        used_de.add(position)
                    position = next_opener(end + 1)
                else:
                    position = next_opener(position + 1)
    if used_de and len(spans) >= MIN_CONVENTION_PAIRS:
        votes = list(_get_convention_pairs(spans))
        low_high = [pair for pair in votes if pair[0] - 1 in used_de]
        count = len(low_high)
        others = len(votes) - count
        if len(votes) >= MIN_CONVENTION_PAIRS and count < others:
            # A lone low-high quote in a book whose dialogue uses another mark
            # is usually a sign, foreign term or title — not speech. Surface it
            # as other speech instead of giving it a character voice.
            # Drop its nested quotes with it. Keep the raw delimiters
            # inside other speeches for get_other_speech_spans.
            def is_excluded(pair):
                index = bisect_right(low_high, pair) - 1
                return index >= 0 and pair[1] <= low_high[index][1]

            spans = [pair for pair in spans if not is_excluded(pair)]
    if split_pairs:
        # Only split a range that actually swallowed this report (#3092).
        return [part for pair in spans for part in split_pairs.get(pair, (pair,))]
    return spans
