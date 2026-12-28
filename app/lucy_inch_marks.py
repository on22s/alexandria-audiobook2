"""Tell an inch mark from a quote mark, and pair the shared German high mark."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import re

from lazy_regex import lazy_compile
from lucy_quote_marks import (
    _PAIRED_MARKS, _QUOTE_MARKS_RE, _closer_marks, _ends_paragraph, _next_any_mark, _next_mark,
    _next_plain_mark, _odd_earlier_marks, _paragraph_break_offsets, _paragraph_end, is_number_char,
)
from lucy_quote_shapes import (
    _is_closer_shaped, _is_glued_opener_shaped, _skip_spaces, is_opener_shaped,
)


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


# Words that join two measurements (`6" by 8"`) or name the unit after one.
_MEASURE_LINKS = frozenset(("by", "x", "and", "to"))
_MEASURE_UNITS = frozenset((
    "wide", "long", "tall", "high", "deep", "thick", "thin", "broad",
    "across", "square", "cubic", "diameter", "radius",
    "inch", "inches", "foot", "feet", "ft", "cm", "mm", "meter", "meters",
    "metre", "metres", "kilometer", "kilometre", "mile", "miles", "pound",
    "pounds", "lb", "lbs", "oz", "kg", "gram", "grams", "g", "litre",
    "liter", "litres", "liters", "gallon", "gallons"))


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
