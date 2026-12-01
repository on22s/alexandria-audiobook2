"""Validators for the three-pass generation flow (segment / attribute /
instruct). Segment reuses recall_core for source-fidelity scoring; attribute and
instruct enforce a hard per-entry text freeze (they may only add fields)."""

import copy
import hashlib
import json
import math
import re
import unicodedata

from recall_core import tokens, ngrams, counter_recall
from qwen_align import CLOSERS, DOTTED_TITLE_PREFIXES, split_sentences
from review_script import normalize_text
from source_normalization import SOURCE_LINE_BREAK, SOURCE_PARAGRAPH_BREAK
from silent_word_characters import (SILENT_WORD_CHARACTERS,
                                    remove_silent_word_characters,
                                    remove_silent_word_characters_with_offsets)
# Import the fidelity thresholds and introduced-character check from the
# single-pass gate so pass 1 tracks any recalibration there automatically
# (e.g. the 0.84->0.82 near-miss floor history) instead of drifting.
from chunk_quality import (MIN_SOURCE_TOKEN_RECALL, MIN_ORDERED_TRIGRAM_RECALL,
                           MIN_OUTPUT_SOURCE_RATIO, MAX_OUTPUT_SOURCE_RATIO,
                           get_introduced_non_ascii_letters,
                           get_unsupported_cyrillic_characters, get_missing_source_runs)
from script_preflight import find_adjacent_duplicate_blocks, find_seam_duplicate_narration

_VALID_SEGMENT_TYPES = {"NARRATOR", "SPOKEN"}
# Derive every quote-mark set from dialogue_spans' single PAIRED table so the
# source-map and the generator's segmenter cannot drift apart.
from dialogue_spans import (PAIRED as _PAIRED, QUOTE_MARKS as _DS_QUOTE_MARKS,
                            classify_german_high_marks as _classify_german_high_marks,
                            dash_line_unverified_prefixes as _dash_prefixes,
                            dash_line_unverified_ranges as _dash_ranges,
                            digit_ended_german_speech_closes
                            as _digit_ended_german_speech_closes,
                            get_dash_mark as _get_dash_mark,
                            get_guillemet_direction as _get_guillemet_direction,
                            has_strong_dash_line as _has_strong_dash_line,
                            is_inch_mark as _is_inch_mark,
                            is_number_char as _is_number_char,
                            split_dash_line as _split_dash_line)

_QUOTE_CHARS = set(_DS_QUOTE_MARKS) | {'”'}
# The marks analyze_outer_quote_regions opens a spoken region on; "does this
# chunk contain any" is the question the quotes-only refusal asks.
QUOTE_MARKS = tuple(dict.fromkeys(opener for opener, _closer in _PAIRED))
_CURLY_AND_JAPANESE_OPEN = set(QUOTE_MARKS) - {'"', '＂', '«', '»'}
# A finished sentence before a second opening quote marks a run-on quote (#624).
_SENTENCE_END = set('.!?…。！？')
_CURLY_AND_JAPANESE_CLOSE = ({closer for _opener, closer in _PAIRED
                              if closer not in ('"', '＂', '«', '»')} | {'”'})
_SELF_PAIRED = {'"', '＂'}
# Bound all single-quote spans. Crossing a paragraph without a repeated opener
# also requires a closing attribution.
_SINGLE_QUOTE_MAX_SPAN = 500
_SINGLE_QUOTE_OPEN_CLOSE = {"\u2018": "\u2019", "'": "'"}
# A straight single quote also elides: 'tis, 'em, '90s open a word, not speech.
_STRAIGHT_SINGLE_ELISION = re.compile(
    r"(?:\d|tis|twas|twere|twill|em|cause|cos|round|bout|til|till|n)(?![A-Za-z])",
    re.IGNORECASE)
# The other-convention pairs a single-quoted speech can quote someone with.
# Derived from dialogue_spans' single PAIRED table (Rule 15) so guillemets and
# corner brackets cannot drift out of this set.
_DOUBLE_QUOTE_PAIRS = tuple(_PAIRED)


def _contains_paired_quote(text, start=0, end=None):
    """True when `text[start:end]` holds one of `_DOUBLE_QUOTE_PAIRS` as a pair.

    A number-preceded mark is an inch mark, not a delimiter, decided by the
    same `dialogue_spans.is_inch_mark` the analyzer and the gate use (Rule 15):
    `6" by 8"` is a measurement, not a nested quote (#2331 review 2). The
    range form keeps the absolute offsets that predicate needs.
    """
    stop = len(text) if end is None else end
    for opener, closer in _DOUBLE_QUOTE_PAIRS:
        position = text.find(opener, start, stop)
        while position != -1:
            if not _is_inch_mark(text, position, opener):
                candidate = text.find(closer, position + 1, stop)
                while (candidate != -1
                       and _is_inch_mark(text, candidate, closer)):
                    candidate = text.find(closer, candidate + 1, stop)
                if candidate != -1:
                    return True
                # No non-inch closer after this opener, so none can follow a
                # later opener either: one scan, not one per mark.
                break
            position = text.find(opener, position + 1, stop)
    return False


def _is_single_quote_opener(text, index):
    """True when the mark at `index` can open single-quoted speech.

    The caller has already looked the mark up in `_SINGLE_QUOTE_OPEN_CLOSE`.
    Curly and straight apostrophes are one character family: a mark after a
    word character writes a possessive or contraction (`Anna’s`, `the Joneses’`,
    `can't`) and a mark before `tis`/`em`/`90s` writes an elision. A `‘` after a
    word character is a wrong-direction closer (`‚Hallo‘`), not an opener.
    """
    char = text[index]
    previous = text[index - 1] if index else ""
    if previous and (previous.isalnum()
                     or previous in "\u2018\u2019'\u201a"):
        return False
    following = text[index + 1] if index + 1 < len(text) else ""
    if not following or following.isspace():
        return False
    if char == "'" and _STRAIGHT_SINGLE_ELISION.match(text, index + 1):
        return False
    return True


def _record_single_quote_closer(text, index, limit=None, opener=None,
                                ambiguous=None, memo=None):
    """True when the mark at `index` closes the span it opened.

    Records in `ambiguous` a mark whose two readings the possessive lookahead
    cannot settle (the `record` verb signals that side effect, Rule 16).
    `memo` is the per-scan cache `_find_single_quote_closer` fills (see there).

    A letter or digit after the mark makes it an apostrophe inside a word
    (`can't`, `Anna’s`), not the end of speech. The closer side also elides and
    forms possessives (`rock ’n’ roll`, `dogs’`, `boys'`); such a candidate is
    skipped only when the span keeps going to a later closer that follows a
    paired quote, which is the #2331 shape. `opener` is the offset of the mark
    that opened this span, so a possessive AFTER the nested quote is also
    skipped (`… “run”, and the dogs’ bones are here,’`, #2331 review 2).
    `‘He runs’ she said.` keeps its closer because no later nested quote and no
    later closer exist.

    `memo` caches this predicate per scan for a given `(index, limit, opener)`;
    `_find_single_quote_closer` passes `opener=None`, and the repeated suffix
    scans of a mixed input hit that entry (#2381 gate 3).
    """
    if memo is not None:
        key = ("closer", index, limit, opener)
        cached = memo.get(key)
        if cached is None:
            recorded = []
            result = _walk_single_quote_closer(
                text, index, limit, opener, recorded, memo)
            cached = (result, recorded[0] if recorded else None)
            memo[key] = cached
        if ambiguous is not None and cached[1] is not None:
            ambiguous.append(cached[1])
        return cached[0]
    return _walk_single_quote_closer(text, index, limit, opener, ambiguous,
                                     None)


def _text_has_paired_quote(text, memo):
    """Does `text` hold a paired quote anywhere? Cached in the scan's memo.

    A chunk with no paired quote cannot adopt a single span, so its ambiguity
    list is never consumed; this lets a possessive mark skip the lookahead.
    """
    cached = memo.get("has_paired_quote")
    if cached is None:
        cached = _contains_paired_quote(text)
        memo["has_paired_quote"] = cached
    return cached


def _walk_single_quote_closer(text, index, limit, opener, ambiguous, memo):
    """The uncached predicate behind `_record_single_quote_closer`."""
    following = text[index + 1] if index + 1 < len(text) else ""
    if following and following.isalnum():
        return False
    previous = text[index - 1] if index else ""
    if (previous.lower() == "n" and index >= 2
            and text[index - 2] in "\u2018\u2019'"):
        # `rock ’n’ roll`: this apostrophe closes the elision, not the speech.
        return False
    if (previous.lower() == "s" and following.isspace() and limit is not None
            and memo is not None and not _text_has_paired_quote(text, memo)):
        # No paired quote exists anywhere, so no span can be adopted and the
        # ambiguity list is never read. The possessive lookahead would fall
        # through both of its branches to `False`, so this mark is a closer;
        # the ~500-character lookahead chain on `‘a s’ ` repeated is skipped
        # (#2381 gate 3 finding 2, adversarial dense-possessive input).
        # This branch runs only on the memoised walk (`memo is not None`), so
        # on a pairless chunk the memoised scan can end with an empty
        # `ambiguous` list where the uncached walk records a lookahead mark.
        # That is the only internal difference between the two builds:
        # `_ambiguous_single_marks` is read only when a span was adopted, and
        # adoption needs a paired quote, while the failed-range uncertainty
        # needs a pair inside the range. Outputs are therefore identical;
        # neutralising this branch makes the two builds identical including
        # the list (rev6 differential, #2381).
        return True
    if (previous.lower() == "s" and following.isspace() and limit is not None
            and _record_possessive_continuation(
                text, index, opener, limit, ambiguous, memo)):
        # `The dogs’ “bones” are here,’`, `'The dogs' "bones",'` and
        # `… “run”, and the dogs’ bones are here,’`: the apostrophe is a plural
        # possessive, not the closer.
        return False
    return True


def _find_single_quote_closer(text, start, limit, closer, ambiguous=None,
                              memo=None):
    """-> the first mark at or after `start` that can really close a span.

    Records in `ambiguous` a mark whose two readings the closer predicate
    cannot settle (it forwards the list to `_record_single_quote_closer`).

    A letter after the mark makes it an apostrophe (`it’s`, `don’t`), and an
    elision apostrophe does too, so neither can be the `later` closer the
    possessive lookahead is looking for (#2331 review 4). Searching for the
    raw character stopped at the apostrophe inside a nested `“it’s loud”`.

    `memo` is the one scan's cache, keyed by `(start, limit, closer)`. The
    search never reads `ambiguous`, so a cached result is exact; on a hit it
    records one mark if that search recorded any, so the caller's uncertainty
    signal is unchanged. Without it, a possessive inside a nested pair
    re-entered the same suffix search from every spanning candidate and the
    mixed-input scan was exponential (#2381 gate 3).
    """
    if memo is None:
        memo = {}
    key = ("find", start, limit, closer)
    cached = memo.get(key)
    if cached is None:
        recorded = []
        result = -1
        position = text.find(closer, start, limit)
        while position != -1:
            if _record_single_quote_closer(
                    text, position, limit, None, recorded, memo):
                result = position
                break
            position = text.find(closer, position + 1, limit)
        # Only the first mark matters: the scan turns the list into a
        # truthiness test, and replaying every mark a hit recorded made the
        # list copy quadratic per hit (the exponential input was still 45 s at
        # 450 characters with the full list). One real recorded mark preserves
        # every consumer's result.
        cached = (result, recorded[0] if recorded else None)
        memo[key] = cached
    if ambiguous is not None and cached[1] is not None:
        ambiguous.append(cached[1])
    return cached[0]


def _record_single_quote_opener_between(text, start, end, ambiguous=None,
                                        limit=None, closer=None, memo=None):
    """Does a candidate SIBLING speech opener start in `text[start:end]`?

    Records the candidate in `ambiguous` when the nested and sibling readings
    both fit (the `record` verb signals that side effect, Rule 16).

    A candidate opener that has its own closer is a closed nested quotation,
    not a sibling: `‘The dogs’ “run” and ‘fort’ are here,’` keeps `dogs’` as a
    possessive because `‘fort’` has its own closer. Only an opener with no
    closer of its own starts a new speech (#2331 review 4). Since `end` is the
    earliest closer that could close the continuing span, the candidate's own
    closer is `end` when it uses the SAME single-quote character. When it uses
    the other convention (`'` inside `‘…’`, or the reverse) its closer lies
    before `end`, so it is a closed nested quotation, not a sibling.

    That case supports both readings: a nested quotation inside the continuing
    speech, or a sibling speech whose closer is the same mark. A sentence
    terminator between the mark and the candidate means the previous sentence
    ended, so it is the sibling reading (`‘Yes’ she said. ‘He said “run”,’`);
    without one it is the nested reading. When both readings remain plausible
    the mark is recorded in `ambiguous` and the sibling reading wins, so the
    chunk is never certified.

    Without a terminator, the nested reading still needs a later mark to close
    the continuing span. If `end` is the last mark that can close it, the nested
    reading cannot produce a span at all: the lookahead would lose both the
    outer and the inner speech. `‘Yes’ she said ‘He said “run”,’ he said.` is
    that chunk, so the sibling reading is forced there and both spans survive.
    The same shape is an unclosed speech whose candidate nests a pair (British
    multi-paragraph, a chunk-end cut, a closer past the 500-character bound), so
    the mark is recorded and the chunk is uncertain: `quotes` returns
    `quote_forced`, never `quote_presegmented` (#2331 review 5 / gate review 1).

    A candidate of the OTHER convention is a closed nested quotation whenever
    it has its own closer, so it never forces the sibling reading. It can still
    be read as a sibling whose closer is a later mark of the other convention,
    and with no later closer that sibling reading would close the continuing
    span early (`‘Yes’ she said, holding up 'Exhibit “A”' to the jurors’
    faces.`). The mark is recorded so the chunk is uncertain, but the nested
    reading wins and the span keeps going (#2381 gate 3 finding 1).
    `memo` caches the walk per scan; the result is read-only, and the walk's
    marks are replayed as one real mark on a hit (only the caller's truthiness
    test consumes them).
    """
    if memo is None:
        return _walk_single_quote_openers_between(
            text, start, end, ambiguous, limit, closer, None)
    key = ("open", start, end, limit, closer)
    cached = memo.get(key)
    if cached is None:
        recorded = []
        result = _walk_single_quote_openers_between(
            text, start, end, recorded, limit, closer, memo)
        cached = (result, recorded[0] if recorded else None)
        memo[key] = cached
    if ambiguous is not None and cached[1] is not None:
        ambiguous.append(cached[1])
    return cached[0]


def _single_quote_opener_positions(text, memo):
    """-> the positions in `text` that can open single-quoted speech.

    Cached in the one scan's `memo`; the possessive lookahead re-walks the same
    text many times (#2381 gate 3).
    """
    cached = memo.get("openers")
    if cached is None:
        cached = [index for index, char in enumerate(text)
                  if char in _SINGLE_QUOTE_OPEN_CLOSE
                  and _is_single_quote_opener(text, index)]
        memo["openers"] = cached
    return cached


def _sentence_end_prefix(text, memo):
    """-> `prefix[i]` = the number of sentence terminators in `text[:i]`."""
    cached = memo.get("sentence_prefix")
    if cached is None:
        cached = [0] * (len(text) + 1)
        total = 0
        for index, char in enumerate(text):
            if char in _SENTENCE_END:
                total += 1
            cached[index + 1] = total
        memo["sentence_prefix"] = cached
    return cached


def _contains_paired_quote_cached(text, start, end, memo):
    """`_contains_paired_quote`, memoised in the one scan's cache."""
    if memo is None:
        return _contains_paired_quote(text, start, end)
    key = ("paired", start, end)
    cached = memo.get(key)
    if cached is None:
        cached = _contains_paired_quote(text, start, end)
        memo[key] = cached
    return cached


def _walk_single_quote_openers_between(text, start, end, ambiguous, limit,
                                       closer, memo):
    """The uncached walk behind `_record_single_quote_opener_between`."""
    if memo is None:
        positions = range(start, end)
        sentence_end_prefix = None
    else:
        # Only real opener marks matter here, and the same text is walked by
        # hundreds of possessive lookaheads. One per-scan list instead of a
        # per-position predicate drops most of the walk's cost on quote-dense
        # input (#2381 gate 3 finding 2).
        from bisect import bisect_left
        all_openers = _single_quote_opener_positions(text, memo)
        positions = all_openers[bisect_left(all_openers, start):
                                bisect_left(all_openers, end)]
        sentence_end_prefix = _sentence_end_prefix(text, memo)
        start_prefix = sentence_end_prefix[start]
    sentence_end = False
    for position in positions:
        if sentence_end_prefix is not None:
            sentence_end = sentence_end_prefix[position] > start_prefix
        else:
            if position > start and text[position - 1] in _SENTENCE_END:
                # Running form of "is a sentence terminator between start and
                # position" for the uncached path (#2381 gate 3). Update it on
                # every position, before the opener filter skips one.
                sentence_end = True
            if (text[position] not in _SINGLE_QUOTE_OPEN_CLOSE
                    or not _is_single_quote_opener(text, position)):
                continue
        own = _find_single_quote_closer(
            text, position + 1, end + 1,
            _SINGLE_QUOTE_OPEN_CLOSE[text[position]], ambiguous, memo)
        if own == -1:
            return True  # an opener with no closer of its own: a sibling
        # `own == end` means the candidate is closed at the same mark that
        # could close the continuing span. A candidate of the other convention
        # closes before `end`, so it is a nested quotation and falls through
        # below. A sentence terminator before it selects the sibling reading;
        # otherwise it is a nested quotation.
        if sentence_end and ambiguous is not None:
            ambiguous.append(position)
        if sentence_end:
            return True
        if (limit is not None and closer is not None
                and _contains_paired_quote_cached(
                    text, position + 1, own, memo)
                # The later-closer lookahead deliberately takes no `ambiguous`.
                # Every mark it sees lies past `end`, so recording one would
                # only demote chunks for marks that belong to the next sentence.
                # Round 8 re-measured the omission after the item-1 recording:
                # restoring the argument changes 10,209 of 200,000 round-8 fuzz
                # chunks, all two-sentence `mixed_sib_after`, and one gate-fuzz
                # string, every one `quote_presegmented` -> `quote_forced`. The
                # two-sentence subtests pin it (#2381 gate 3 finding 3).
                and _find_single_quote_closer(
                    text, end + 1, limit, closer, None, memo) == -1):
            # No later mark can close the continuing span, so the nested
            # reading would drop it and the candidate's own speech with it.
            # Only the candidate is worth keeping when its own text nests the
            # paired quote; otherwise forcing the sibling would close a span
            # that holds no speech and certify the analysis it used to abstain
            # from (`‘The dogs’ “run” and ‘fort’ are here,`).
            # The forced reading is still one of two readings: an unclosed
            # speech whose candidate nests a pair (British multi-paragraph,
            # a chunk-end cut, a closer past the 500-character bound) looks
            # the same from here. Record the mark so the chunk is uncertain and
            # `quotes` returns `quote_forced` instead of certifying the split
            # (#2331 gate review 1).
            if ambiguous is not None:
                ambiguous.append(position)
            if own == end:
                # Same convention: the candidate can only close at the mark
                # that closes the continuing span, so the nested reading loses
                # its own speech. Force the sibling reading.
                return True
            # Other convention: its own closer is before `end`, so the nested
            # reading keeps the span. Recording the mark above is enough to
            # abstain; do not force the sibling (#2381 gate 3, item 1).
    return False


def _record_mixed_convention_sibling(text, start, end, closer, ambiguous, memo):
    """Record a complete other-convention candidate that nests a paired quote.

    The continuing single-quoted speech can hold a closed quotation in the other
    single-quote convention (`‘Yes’ she said, holding 'Exhibit “A”' …`). When
    the candidate's own closer lies before the next mark of the continuing
    convention, the candidate is either that nested quotation or a sibling
    speech. The possessive lookahead cannot settle it, so the candidate's opener
    is recorded and the chunk is never certified (#2446).

    The caller bounds `end` at the paragraph/span limit when no later closer
    exists, or at the later same-convention mark when it is itself
    possessive-shaped. Both shapes certified a wrong split before #2446 while
    the nested reading was the truthful one (`‘Yes’ she said …`).
    """
    if ambiguous is None:
        return
    key = ("mixed", start, end, closer)
    if memo is not None and key in memo:
        cached = memo[key]
    else:
        cached = None
        from bisect import bisect_left
        if memo is None:
            openers = [index for index, char in enumerate(text)
                       if char in _SINGLE_QUOTE_OPEN_CLOSE
                       and _is_single_quote_opener(text, index)]
        else:
            openers = _single_quote_opener_positions(text, memo)
        for position in openers[bisect_left(openers, start + 1):
                                bisect_left(openers, end)]:
            char = text[position]
            if char == closer:
                # The same convention's candidate is the later closer this
                # lookahead already walked; only the other one is a sibling.
                continue
            own = _find_single_quote_closer(
                text, position + 1, end,
                _SINGLE_QUOTE_OPEN_CLOSE[char], None, memo)
            if own != -1 and _contains_paired_quote_cached(
                    text, position + 1, own, memo):
                cached = position
                break
        if memo is not None:
            memo[key] = cached
    if cached is not None:
        ambiguous.append(cached)


def _is_possessive_shaped_closer(text, index):
    """Is the mark at `index` an `…s’`/`…s'` that can read as a closer?"""
    previous = text[index - 1] if index else ""
    following = text[index + 1] if index + 1 < len(text) else ""
    return previous.lower() == "s" and following.isspace()


def _record_possessive_continuation(text, index, opener, limit, ambiguous=None,
                                    memo=None):
    """Is the `…s’`/`…s'` mark at `index` a possessive with a later closer?

    Records in `ambiguous` a candidate the sibling lookahead cannot settle (the
    `record` verb signals that side effect, Rule 16).

    The span keeps going when a paired quote sits anywhere between the opener
    and the next closer, including a pair that straddles this mark
    (`“the dogs’ bones”`). With no later closer the mark is the end of the
    speech (`‘He runs’ she said.`). The closer is the first mark that passes
    `_record_single_quote_closer`, so an apostrophe inside the nested quote
    (`“it’s loud”`) is not mistaken for it (#2331 review 4).

    A candidate sibling speech opener before that later closer ends the
    lookahead: `‘Yes’ she said. ‘He said “run”,’ he said.` The `Yes’` mark ends
    its own sentence and the sibling `‘` opens a new speech, so this is a
    closer, not a possessive with a continuation (#2331 review 3). A closed
    nested quotation between the mark and the later closer is not a sibling
    (`‘The dogs’ “run” and ‘fort’ are here,’`), so it does not truncate the
    span. Without the sibling/closer distinction both spans were lost and
    main's inside-out split was certified.
    """
    if memo is not None:
        key = ("poss", index, opener, limit)
        cached = memo.get(key)
        if cached is None:
            recorded = []
            result = _walk_possessive_continuation(
                text, index, opener, limit, recorded, memo)
            cached = (result, recorded[0] if recorded else None)
            memo[key] = cached
        if ambiguous is not None and cached[1] is not None:
            ambiguous.append(cached[1])
        return cached[0]
    return _walk_possessive_continuation(
        text, index, opener, limit, ambiguous, None)


def _walk_possessive_continuation(text, index, opener, limit, ambiguous, memo):
    """The uncached walk behind `_record_possessive_continuation`."""
    closer = text[index]
    later = _find_single_quote_closer(
        text, index + 1, limit, closer, ambiguous, memo)
    if later == -1:
        # No later same-convention closer in the paragraph. A complete
        # other-convention quotation between here and the paragraph end is the
        # British multi-paragraph / chunk-end mixed shape: the mark can close
        # this speech or a longer speech can continue past the paragraph. The
        # paragraph bound is decided, so abstain instead of certifying the
        # sibling split (#2446).
        _record_mixed_convention_sibling(
            text, index, limit, closer, ambiguous, memo)
        return False
    if _is_possessive_shaped_closer(text, later):
        # The later mark is itself an `…s’`, so a complete other-convention
        # quotation before it has the same two readings. With no settled
        # closer the span stays as the marks say but is never certified
        # (#2446).
        _record_mixed_convention_sibling(
            text, index, later, closer, ambiguous, memo)
    if _record_single_quote_opener_between(
            text, index + 1, later, ambiguous, limit, closer, memo):
        return False
    if opener is not None:
        # A pair that straddles the mark also belongs to the quote the span
        # nests (`“the dogs’ bones”`): neither side alone contains the pair,
        # so checking only before or only after it truncated the span at the
        # possessive and certified main's inside-out split (#2331 review 5).
        return _contains_paired_quote_cached(text, opener + 1, later, memo)
    return _contains_paired_quote_cached(text, index + 1, later, memo)


def _single_quote_span_limit(text, index):
    """The end bound for a span opened at `index` (#2331)."""
    limit = min(index + _SINGLE_QUOTE_MAX_SPAN + 1, len(text))
    # Bound the paragraph search too: an unbounded search rescanned the rest
    # of a quote-heavy chunk for every opener (#2331 review 2).
    paragraph = SOURCE_PARAGRAPH_BREAK.search(text, index + 1, limit)
    return paragraph.start() if paragraph else limit


def _at_single_quote_span_cap(text, index, limit):
    return limit < len(text) and limit == index + _SINGLE_QUOTE_MAX_SPAN + 1


def _walk_single_quote_stack(text, opener, closer, limit, ambiguous, memo):
    """Return the closing offset or the innermost opener left on the stack."""
    stack = [(opener, closer)]
    for cursor in range(opener + 1, limit):
        if (text[cursor] == stack[-1][1]
                and _record_single_quote_closer(
                    text, cursor, limit, stack[-1][0], ambiguous, memo)):
            stack.pop()
            if not stack:
                return cursor, None
        elif text[cursor] in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, cursor):
            stack.append((cursor, _SINGLE_QUOTE_OPEN_CLOSE[text[cursor]]))
    return None, stack[-1][0]


def _get_unmarked_paragraph_close(text, opener, closer, boundary, memo):
    """Carry a single opener across paragraphs only through a proven close."""
    limit = min(opener + _SINGLE_QUOTE_MAX_SPAN + 1, len(text))
    if boundary >= limit or not _text_has_paired_quote(text, memo):
        return None
    for paragraph in SOURCE_PARAGRAPH_BREAK.finditer(text, boundary, limit):
        following = _LATER_HORIZONTAL_SPACE.match(text, paragraph.end(), limit)
        start = following.end() if following else paragraph.end()
        if start < limit and text[start] == text[opener] and _is_single_quote_opener(text, start):
            # The same opener at the paragraph start can introduce a new turn.
            limit = paragraph.start()
            break
    if boundary >= limit:
        return None
    end, _ = _walk_single_quote_stack(text, opener, closer, limit, None, memo)
    if (end is None or end <= boundary
            or not _contains_paired_quote_cached(text, opener + 1, end, memo)):
        return None
    return end if _has_outer_paragraph_close(text, opener, end) else None


def _has_outer_paragraph_close(text, opener, end):
    """Recognize a closer with an attribution or a complete sentence boundary."""
    tail_end = _single_quote_span_limit(text, end)
    tail = text[end + 1:tail_end]
    clipped = _at_single_quote_span_cap(text, end, tail_end)
    if _later_has_closing_attribution(tail, clipped):
        return True
    trailing = tail.lstrip()
    if (trailing[:1] in _SENTENCE_END
            and _later_reporting_clause_complete(tail, trailing, not clipped, _SENTENCE_END)):
        return True
    if text[opener + 1:end].rstrip()[-1:] not in _SENTENCE_END:
        return False
    if (not trailing and not clipped) or _is_independent_narration(tail):
        return True
    following = tail_end - len(trailing)
    closer = _SINGLE_QUOTE_OPEN_CLOSE.get(trailing[:1])
    if following == end + 1 or not closer or not _is_single_quote_opener(text, following):
        return False
    following_end, _ = _walk_single_quote_stack(
        text, following, closer, tail_end, None, {})
    return (following_end is not None
            and _later_has_closing_attribution(text[following_end + 1:tail_end], clipped))


def _scan_single_quoted_speech_spans(text):
    """-> (spans, failed_ranges, ambiguous_marks); the one scan (#2331)."""
    spans, failed_ranges, ambiguous, index, length = [], [], [], 0, len(text)
    memo = {}
    while index < length:
        closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[index])
        if closer is None or not _is_single_quote_opener(text, index):
            index += 1
            continue
        limit = _single_quote_span_limit(text, index)
        mark_count = len(ambiguous)
        end, unclosed = _walk_single_quote_stack(text, index, closer, limit, ambiguous, memo)
        if (limit < min(index + _SINGLE_QUOTE_MAX_SPAN + 1, length)
                and (end is None or (_is_possessive_shaped_closer(text, end)
                                     and not _later_has_closing_attribution(text[end + 1:limit], False)))):
            extended = _get_unmarked_paragraph_close(text, index, closer, limit, memo)
            if extended is not None:
                end = extended
                del ambiguous[mark_count:]
        if end is not None:
            if text[index + 1:end].strip():
                spans.append((index, index + 1, end, end))
            index = end + 1
        else:
            # The nesting could not be resolved: nothing inside this opener's
            # range can be adopted, or a span that was only "top level" because
            # the outer quote failed would be certified as speech.
            failed_ranges.append((index, limit))
            # An opener still on the stack started inside this failed range and
            # never closed either. Record its own range as well, so a pair it
            # contains still marks the chunk uncertain: resuming after the
            # range used to hide the inner failed range (#2331 review 4). It is
            # record-only; the spans found after the jump are still filtered.
            # Only the innermost open range is recorded: every earlier stack
            # range starts before it and the outer range already covers the
            # text up to `limit`, so the innermost bound is the only one that
            # can reach a pair past the outer bound. Recording the whole stack
            # made the uncertainty pass superlinear on the 75 KB all-opener
            # input.
            if unclosed != index:
                failed_ranges.append(
                    (unclosed, _single_quote_span_limit(text, unclosed)))
            # No span starting inside a failed range can be adopted (it is
            # dropped below), so resume after the range instead of scanning
            # every opener inside it. Without this an adversarial all-opener
            # input was O(n * 500): 75 KB took 2.5-3.6 s (#2331 review 3).
            index = limit
            continue
    return ([span for span in spans
             if not any(start < span[0] < end for start, end in failed_ranges)],
            failed_ranges, ambiguous)


def get_single_quoted_speech_spans(text):
    """-> [(opener, content_start, content_end, closer)] for single-quoted speech.

    ONE function decides what a single-quoted speech span is, so the quote
    decision and the segment gate cannot disagree (#2331). A span opens only on
    a real opener and must close within `_SINGLE_QUOTE_MAX_SPAN` characters.
    An unmarked paragraph continuation also needs evidence of the closing mark.

    A span may itself quote with single quotes (`‘He said “run” to ‘Bob’ then
    left,’`): an inner real opener raises the single-quote depth and its closer
    lowers it, so the outer span closes only at depth 0 (#2331 review 2). When
    the nesting cannot be resolved within the bound, no outer span is returned
    (abstain) instead of closing at the inner mark.
    """
    return _scan_single_quoted_speech_spans(text)[0]


def is_double_quote_inside_span(text, start, end):
    """Does the single-quoted speech between these offsets quote someone with a
    paired other-convention phrase?"""
    return _contains_paired_quote(text, start, end)


def _get_adopted_single_quote_spans(text, spans, failed_ranges=()):
    """The adopted spans for a scan result; see get_adopted_single_quote_spans."""
    adopted = [span for span in spans
               if is_double_quote_inside_span(text, span[1], span[2])]
    if not adopted:
        return []
    excluded = [(opener, closer + 1) for opener, _start, _end, closer in spans]
    # A pair inside a range whose single-quote nesting could not be resolved is
    # not the chunk's outer convention either: it may be the inner speech of a
    # second speech the scan could not pair. Adopting the spans that did close
    # and marking the chunk uncertain is the decided behaviour (#2331 review 4).
    excluded.extend(failed_ranges)
    if _has_paired_quote_outside(text, excluded):
        return []
    return adopted


def _get_failed_single_quote_evidence(text, spans, failed_ranges):
    """Allow an inner pair to straddle a paragraph in a failed outer quote."""
    from bisect import bisect_left

    openers = [span[0] for span in spans]
    evidence, paragraphs = [], []
    for start, end in failed_ranges:
        boundary = SOURCE_PARAGRAPH_BREAK.match(text, end)
        if boundary and _is_plausible_uncertain_opener(text, start):
            has_pair = _contains_paired_quote(text, start, end)
            if not has_pair:
                following = bisect_left(openers, boundary.end())
                # A later complete single quote has its own evidence.
                limit = min(start + _SINGLE_QUOTE_MAX_SPAN + 1,
                            openers[following] if following < len(openers) else len(text))
                has_pair = limit > boundary.end() and any(
                    left < end < right for left, right in _paired_quote_ranges(text, start, limit))
                if has_pair:
                    end = limit
            if has_pair:
                paragraphs.append((start, boundary))
        evidence.append((start, end))
    return evidence, paragraphs


def get_adopted_single_quote_spans(text):
    """-> the single-quoted spans this chunk adopts as its speech (#2331).

    Only a span that nests a paired other-convention quote is adopted, so a
    quoted title in narration (`Later ‘Hamlet’ was banned.`) stays narration.
    A chunk that also pairs double quotes outside every single span and every
    unresolved range is a double-quoted book whose narration quotes someone, so
    nothing is adopted and the chunk keeps main's analysis. The same list is
    the gate's only source of allowed nested marks, so decision and gate cannot
    disagree.
    """
    spans, failed_ranges, _ambiguous = _scan_single_quoted_speech_spans(text)
    evidence, _ = _get_failed_single_quote_evidence(text, spans, failed_ranges)
    return _get_adopted_single_quote_spans(text, spans, evidence)


def _is_plausible_uncertain_opener(text, index):
    """Can the opener at `index` be a speech opener the model should be asked
    about?

    A straight `'` immediately before `-`/`"` after sentence punctuation is a
    stray apostrophe in double-quoted prose (`composed?'"`, `applicants.'--`),
    not a speech opener. Main's split for such a chunk is usually right, so the
    uncertainty net must not fire there (#2331 review 4).
    """
    if not _is_single_quote_opener(text, index):
        return False
    if text[index] != "'":
        return True
    previous = text[index - 1] if index else ""
    following = text[index + 1] if index + 1 < len(text) else ""
    if previous in _SENTENCE_END and following in "-\u2010\u2011\u2012\u2013\u2014\u2015\"":
        return False
    return True


def _has_paired_quote_outside(text, excluded_ranges):
    """Is there a paired quote outside every range in `excluded_ranges`?"""
    cursor = 0
    for start, end in sorted(excluded_ranges):
        if start >= cursor and _contains_paired_quote(text, cursor, start):
            return True
        cursor = max(cursor, end)
    return _contains_paired_quote(text, cursor)


_REPORTING_VERBS = (
    r"(?:murmured|whispered|said|replied|answered|asked|cried|shouted|exclaimed)"
)
# English-only, and deliberately separate from
# `dialogue_spans._DASH_REPORTING_VERBS`: this one repairs a reporting verb
# beside PAIRED quotes (prefix/suffix inference, #1216), where the verb list
# must stay conservative and monolingual. The dash-tag decision has its own
# multilingual, closed table there (#2390 review 3 nit 10). Changing one does
# not change the other, by design.
_REPORTING_VERB_TAIL = re.compile(
    rf"\b{_REPORTING_VERBS},?\s+([^\n]{{1,120}})$", re.IGNORECASE)
_SOURCE_LABEL_TAIL = re.compile(r"(?:^|\n\n)([^\n]{1,60})$")
_METADATA_PARAGRAPH = re.compile(
    r"^(?:Light Novel Adaptation found in|Original Web Novel Chapter|"
    r"Original Translation by)\b", re.IGNORECASE)


def _is_metadata_paragraph(current):
    paragraph = "".join(current).rsplit("\n\n", 1)[-1].strip()
    return bool(_METADATA_PARAGRAPH.match(paragraph))


def _pop_source_label(current):
    value = "".join(current).rstrip()
    match = _SOURCE_LABEL_TAIL.search(value)
    if not match:
        return None
    candidate = remove_silent_word_characters(match.group(1).strip().rstrip(":"))
    words = candidate.split()
    if (not 1 <= len(words) <= 5 or
            not all(word == "???" or word[:1].isupper() for word in words) or
            (len(words) > 2 and candidate.isupper()) or
            any(char in candidate for char in ".!,;")):
        return None
    del current[match.start(1):]
    return candidate


def analyze_outer_quote_regions(text, initial_depth=0, allow_open_end=False):
    """Split source into narrator/spoken regions using outer quote boundaries.

    Curly quotes may be nested. Some source dialogue also uses an inner opening
    curly quote but shares the paragraph's only closing mark with the outer
    quote; in that case the inner mark is treated as decoration, not a new
    nesting level. Quote delimiters are intentionally omitted from speakable
    text; a straight mark after a number is an inch mark, not a delimiter, and
    stays in the region.
    """
    regions, current, pending_source_label = [], [], None
    depth, saw_quote, repairs = initial_depth, bool(initial_depth), []
    open_stack = []  # `“` closes „…“ but opens “…”; track which mark is open
    outer_opener = None  # the mark that opened depth 1, for the inch predicate
    german_inner = False  # inside an English quote nested in a German speech
    skip_until = -1  # consumed by a line-dash dialogue region
    unverified_dash = False  # dash line had interior break without tag evidence

    # One guillemet direction per text: an opposite-direction closer must not
    # be parsed as an opener (HIGH in the app-wide review). Decided by the
    # same function the source map uses, so the two cannot disagree.
    guillemet_open, guillemet_close = _get_guillemet_direction(text)
    openers = set(_CURLY_AND_JAPANESE_OPEN)
    closers = set(_CURLY_AND_JAPANESE_CLOSE)
    if guillemet_open:
        openers.add(guillemet_open)
        closers.add(guillemet_close)
    # A dash-only book uses line dashes for dialogue; a book with any quote
    # marks uses those and treats a stray dash as narration punctuation.
    # Only the strong `—`/`–` forms are certified here. A chunk holds no
    # whole-book convention, so the weak ASCII `--` form abstains exactly as
    # on main: whether `--` is this book's dialogue is settled once for the
    # whole book (`dialogue_spans._weak_dash_dialogue_established`) and never
    # from one chunk's shape (#2447 gate 2 blocker 2 / low 1).
    dash_is_dialogue = not any(mark in text for mark in QUOTE_MARKS)
    # One shared German low-high role classifier for closer, English opener,
    # and inch-mark `“` offsets (Rule 15, #2357). Empty when `„` is absent.
    german_closes, _german_opens, german_inches = _classify_german_high_marks(text)
    quote_positions = None

    def next_quote_after(index):
        """-> the offset of the next quote mark after `index`, or None.

        Built lazily: only a German or Polish low-high speech needs it, so an
        English or dash chunk pays no whole-text mark scan (same as `main`).
        """
        nonlocal quote_positions
        if quote_positions is None:
            quote_positions = [i for i, c in enumerate(text) if c in _QUOTE_CHARS]
        from bisect import bisect_right
        at = bisect_right(quote_positions, index)
        return quote_positions[at] if at < len(quote_positions) else None

    # Single-quoted speech that quotes someone in another convention (#2331).
    # Its outer convention is the single quote, so the other marks inside it
    # are nested speech, not the mark that opens this chunk's speech. Only
    # spans that nest such a quote are adopted, and nothing is adopted when
    # the chunk already pairs double quotes outside them (a double-quoted book
    # quoting in its narration), so a double-quoted book keeps its analysis
    # byte for byte.
    # The same scan supplies the failed ranges and the complete spans the
    # analysis did not adopt. A span-start scan is not repeated (#2331).
    _all_single_spans, _failed_single_ranges, _ambiguous_single_marks = (
        _scan_single_quoted_speech_spans(text))
    failed_evidence, unclosed_paragraphs = _get_failed_single_quote_evidence(
        text, _all_single_spans, _failed_single_ranges)
    adopted_single_spans = _get_adopted_single_quote_spans(
        text, _all_single_spans, failed_evidence)
    # A range whose single-quote nesting could not be resolved is uncertain
    # when a paired quote sits inside it and the chunk does not already pair
    # quotes outside it: the analysis cannot tell whether that pair is the
    # chunk's outer convention or inner speech, so nothing may be certified
    # (#2331 review 3). The outside check ignores the failed range and the
    # spans the analysis adopted, so a targeted chunk that also has an
    # unresolvable range is uncertain (`‘He said “run”,’ she said. ‘Then she
    # said “go”`), while a double-quoted book whose prose has a stray straight
    # apostrophe keeps main's analysis (#2331 review 4).
    uncertain_single = any(
        _is_plausible_uncertain_opener(text, start)
        and _contains_paired_quote(text, start, end)
        and not _has_paired_quote_outside(
            text, [(start, end)]
            + [(span[0], span[3] + 1) for span in adopted_single_spans])
        for start, end in failed_evidence)
    if adopted_single_spans and _ambiguous_single_marks:
        # The possessive lookahead could not choose between a nested quotation
        # and a sibling speech; the scan took the sibling reading so the spans
        # still split, but the chunk must not be certified (#2331 review 4).
        uncertain_single = True
    span_by_opener = {span[0]: span for span in adopted_single_spans}
    single_openers = {opener: closer
                      for opener, _content_start, _content_end, closer
                      in adopted_single_spans}
    nested_single = False
    open_single_close = None
    opened_single_spans = []  # only spans the analysis actually adopted

    def flush():
        nonlocal pending_source_label
        part = "".join(current).strip()
        if part:
            entry = {"type": "SPOKEN" if depth else "NARRATOR", "text": part}
            if depth and pending_source_label:
                entry["source_label"] = pending_source_label
                pending_source_label = None
            regions.append(entry)
        current.clear()

    for index, char in enumerate(text):
        if index < skip_until:
            continue
        if (dash_is_dialogue and not depth
                and _get_dash_mark(text, index)[1] == "strong"
                and not text[text.rfind("\n", 0, index) + 1:index].strip(" \t")):
            # Continental line-dash dialogue: split at evidenced tags via the
            # single shared rule in dialogue_spans (#2329).
            flush()
            line_end = text.find("\n", index)
            if line_end == -1:
                line_end = len(text)
            parts, ambiguous = _split_dash_line(text, index + 1, line_end)
            if ambiguous:
                unverified_dash = True
            for part_type, part_start, part_end in parts:
                part_text = text[part_start:part_end].strip()
                if part_text:
                    regions.append({"type": part_type, "text": part_text})
                    saw_quote = True
            skip_until = line_end
            continue
        if char == "\n" and text[index:index + 2] == "\n\n" and depth:
            flush()
            current.append(char)
            continue
        if not depth and open_stack:
            # Nothing is open outside speech. A generic close (`”` ending a
            # Polish `„…”`) leaves its opener here, and a stale `„` made the
            # next English “…” read as a nested German quote: its speech went
            # to NARRATOR, or the narration before it to SPOKEN.
            open_stack.clear()
        if index in single_openers and depth == 0:
            # The span is the book's speech here even though ‘ and ' are not
            # in PAIRED. Its outer delimiters are omitted like any others.
            flush()
            depth = 1
            outer_opener = char
            open_single_close = single_openers[index]
            opened_single_spans.append(span_by_opener[index])
            nested_single = True
            saw_quote = True
            continue
        if (open_single_close is not None and index == open_single_close
                and depth == 1):
            flush()
            depth = 0
            outer_opener = None
            open_single_close = None
            continue
        if char == "“" and index in german_inches:
            current.append(char)
            saw_quote = True
            continue
        if char == "“" and open_stack and open_stack[-1] == "„":
            # `“` closes German but also opens English. A following `”` with
            # real content between is an English quote nested inside the
            # German speech and is decoration. A digit-ended German speech
            # followed directly by a stray `”` (`„We leave at 6“.”`) closes
            # here instead: the shared classifier calls `6“` a German closer,
            # and an empty nested English quote is meaningless (#2357). The
            # digit-ended reading is German low-high only; a Polish `„…”`
            # document, a number that begins the speech, and an empty gap
            # before the `”` keep main's pairing, which is always safe
            # (#2463 rev2 finding 1, rev3 finding 1).
            after = next_quote_after(index)
            if after is not None and text[after] == "”":
                # A following `”` with real content between is an English
                # quote nested in the German speech; punctuation alone is
                # not content (`„We leave at 6“.” he said` closes at `6“`).
                if not (index in german_closes
                        and _is_number_char(text[index - 1])
                        and _digit_ended_german_speech_closes(text, index)
                        and not any(ch.isalnum()
                                    for ch in text[index + 1:after])):
                    german_inner = True
                    continue
            if depth == 1:
                flush()
            depth -= 1
            if depth == 0:
                outer_opener = None
            open_stack.pop()
            continue
        if char in openers or char in _SELF_PAIRED:
            paragraph_start = text.rfind("\n\n", 0, index)
            paragraph_start = paragraph_start + 2 if paragraph_start >= 0 else 0
        if char in openers:
            # Source credits sometimes quote a chapter title. It is metadata,
            # not unattributed dialogue, and must remain narrator material.
            if depth == 0 and _is_metadata_paragraph(current):
                saw_quote = True
                continue
            if depth == 0:
                # Printed-label attribution is a convention of “ ” / 「 」 /
                # 『 』 (and straight quotes). For low-high, full-width and
                # guillemets a preceding capital word is a reporting verb
                # ("Powiedział", "Nein"), not a speaker name.
                if char in ('"', '“', '「', '『'):
                    pending_source_label = _pop_source_label(current)
                flush()
                depth = 1
                outer_opener = char
                saw_quote = True
            elif outer_opener in _SINGLE_QUOTE_OPEN_CLOSE:
                # A double quote nested inside single-quoted speech is inner
                # speech, not a new top-level quote convention (#2331).
                depth += 1
            elif not text[paragraph_start:index].strip():
                # Publishers repeat an opening quote at the start of each
                # paragraph in one continuous, multi-paragraph speech.
                saw_quote = True
            elif char == '“':
                head = "".join(current).rstrip()
                if depth == 1 and head and head[-1] in _SENTENCE_END and text[index - 1].isspace():
                    # The source dropped a closing quote: a second opening
                    # quote after a finished sentence and a space starts a
                    # NEW speech (#624). Nesting it swallowed the narration
                    # up to the next closer as SPOKEN, rejecting the right
                    # labelling and accepting the wrong one.
                    flush()
                    repairs.append({"code": "inferred_missing_close_quote",
                                    "position": index})
                    pending_source_label = None
                    saw_quote = True
                    continue
                paragraph_tail = text[index + 1:].split("\n\n", 1)[0]
                if paragraph_tail.count('”') >= 2:
                    depth += 1
            else:
                depth += 1
            if char in ("„", "“") or char == guillemet_open:
                open_stack.append(char)
            continue
        if german_inner and char == '”':
            german_inner = False
            continue
        if char in closers and depth:
            # A closer-shaped mark after a number can be an inch mark instead;
            # the shared predicate settles it from the open speech's opener
            # (#2314). Inside single-quoted speech at depth 1 no nested quote
            # is open, so a digit-preceded mark is a measurement (#2331).
            if outer_opener in _SINGLE_QUOTE_OPEN_CLOSE and depth == 1:
                if _is_inch_mark(text, index, char):
                    current.append(char)
                    saw_quote = True
                    continue
            elif _is_inch_mark(text, index, char, True, opener=outer_opener):
                current.append(char)
                saw_quote = True
                continue
            if char == '”' and depth == 1 and not german_inner:
                paragraph_tail = text[index + 1:].split("\n\n", 1)[0]
                next_close = paragraph_tail.find('”')
                next_open = paragraph_tail.find('“')
                if (next_close >= 0 and (next_open < 0 or next_close < next_open)
                        and not _is_inch_mark(text, index + 1 + next_close, '”')):
                    # Stylized cries may use one opening mark and decorative
                    # closers between fragments: “Ha!”Haha!”Hahaha!” An inch
                    # mark later in the narration is not one of those closers,
                    # so the speech closes at this mark (6” falls in narration).
                    continue
            if char == '”' and open_stack and open_stack[-1] == '“':
                # Close the nested English pair before continuing.
                if depth == 1:
                    flush()
                depth -= 1
                if depth == 0:
                    outer_opener = None
                open_stack.pop()
                continue
            if char == guillemet_close and open_stack and open_stack[-1] == guillemet_open:
                if depth == 1:
                    flush()
                depth -= 1
                if depth == 0:
                    outer_opener = None
                open_stack.pop()
                continue
            if depth == 1:
                flush()
            depth -= 1
            if depth == 0:
                outer_opener = None
            continue
        if char == '”' and _is_inch_mark(text, index, char):
            # Outside speech a `”` after a number is an inch mark (`6” wide`);
            # it neither closes nor needs the unmatched-closer repair (#2314).
            current.append(char)
            saw_quote = True
            continue
        if char == '”':
            # Bounded recovery for a dropped opening delimiter in prose such as
            # "she murmured I see…”, keeping her eyes lowered". Only a short,
            # same-line phrase immediately following a reporting verb is safe
            # enough to infer; all other stray closers remain visible so the
            # quality gate fails closed.
            match = _REPORTING_VERB_TAIL.search("".join(current))
            if match:
                spoken = match.group(1).strip()
                del current[match.start(1):]
                flush()
                regions.append({"type": "SPOKEN", "text": spoken})
                repairs.append({"code": "inferred_missing_open_quote",
                                "offset": index, "text": spoken})
                saw_quote = True
                continue
            repairs.append({"code": "ignored_unmatched_close_quote",
                            "offset": index})
            saw_quote = True
            continue
        if char in _SELF_PAIRED:
            # A straight mark after a number can be an inch mark (6" wide),
            # not a delimiter; the shared predicate also settles the
            # inside-speech case. It is text, so it stays in the region
            # (#2314). Inside single-quoted speech at depth 1 no nested quote
            # is open, so a digit-preceded mark is a measurement (#2331).
            if outer_opener in _SINGLE_QUOTE_OPEN_CLOSE and depth == 1:
                if _is_inch_mark(text, index, char):
                    current.append(char)
                    saw_quote = True
                    continue
            elif _is_inch_mark(text, index, char, bool(depth),
                               opener=outer_opener):
                current.append(char)
                saw_quote = True
                continue
            if outer_opener in _SINGLE_QUOTE_OPEN_CLOSE:
                # A straight double-quote pair nested in single-quoted speech
                # opens and closes a nesting level instead of toggling the
                # outer speech (#2331).
                if open_stack and open_stack[-1] == char:
                    depth -= 1
                    open_stack.pop()
                else:
                    depth += 1
                    open_stack.append(char)
                continue
            if depth == 0 and _is_metadata_paragraph(current):
                saw_quote = True
                continue
            if depth and not text[paragraph_start:index].strip():
                saw_quote = True
                continue
            if depth == 0:
                pending_source_label = _pop_source_label(current)
            flush()
            if depth:
                depth = 0
                outer_opener = None
            else:
                depth = 1
                outer_opener = char
            saw_quote = True
            continue
        current.append(char)
    if depth and not allow_open_end:
        flush()
        repairs.append({"code": "inferred_missing_close_quote",
                        "offset": len(text)})
        depth = 0
        outer_opener = None
    else:
        flush()
    complete = depth == 0 or allow_open_end
    # Complete single-quoted spans this analysis did not adopt. Only a
    # targeted chunk reports them, and the gate accepts a SPOKEN row equal to
    # one of them, so a model that splits sibling speeches the analyzer could
    # not certify is not rejected (#2331 review 2). A non-targeted chunk keeps
    # its rejection (`Titles in narration`), as on main.
    unadopted_single_spans = []
    if opened_single_spans:
        opened = set(opened_single_spans)
        unadopted_single_spans = [span for span in _all_single_spans
                                  if span not in opened]
    open_paragraph_speech, unresolved_sibling = _resolve_sibling_paragraphs(
        text, opened_single_spans, _all_single_spans, _ambiguous_single_marks)
    unresolved_paragraph = False
    if uncertain_single and unclosed_paragraphs:
        spans_by_opener = {span[0]: span for span in _all_single_spans}
        for start, boundary in unclosed_paragraphs:
            if any(opener <= start < end for opener, end in open_paragraph_speech):
                continue
            continuation = _continued_speech_ranges(text, start, boundary, spans_by_opener)
            if continuation:
                open_paragraph_speech.extend(continuation)
            else:
                unresolved_paragraph = True
    result = {"regions": regions if saw_quote and complete else [],
              "repairs": repairs, "initial_depth": initial_depth,
              "final_depth": depth,
              # A chunk whose double-quoted speech is nested inside single-quoted
              # speech: the double quotes are not this chunk's outer convention,
              # so the quote decision must ask the model instead of trusting them
              # (#2331). Kept beside the regions because the same analysis is the
              # segment gate, which still needs the correct single-quote split.
              "nested_single_quoted_speech": nested_single,
              # A failed single-quote range that contains a paired quote. The
              # analysis cannot tell which convention governs, so neither
              # "auto"/"lexical" nor "quotes" may certify the split (#2331
              # review 3). The gate result stays main's: no span was adopted.
              "uncertain_single_quoted_speech": uncertain_single,
              # The spans the analysis adopted as single-quoted speech. The gate
              # allows nested quote marks only at positions inside these spans
              # (#2331); an empty list means the chunk is untouched.
              "adopted_single_quote_spans": opened_single_spans,
              "open_paragraph_speech": open_paragraph_speech,
              "uncertain_sibling_split": unresolved_sibling,
              # Complete single-quoted speeches the analysis did not adopt. The
              # gate accepts them as SPOKEN rows and "quotes" mode abstains from
              # certifying when any exist (#2331 review 2).
              "unadopted_single_quote_spans": unadopted_single_spans}
    if unresolved_paragraph:
        result["uncertain_unmarked_paragraph"] = True
    if unverified_dash:
        result["unverified_dash"] = True
        # The gate can still vouch for the opening speech of each unverified
        # line (#2329 finding 5); the rest of the line is unchecked.
        result["unverified_dash_prefixes"] = _dash_prefixes(text)
    return result


def split_outer_quote_regions(text):
    """Return only regions for callers that do not need repair telemetry."""
    return analyze_outer_quote_regions(text)["regions"]


_LEXICAL_LABEL = r"(?:word|term|title|grade|rank|concept|skill|spell)"
_REPORTING_SUBJECT = (
    r"(?:(?i:he|she|they|i|we|you)|"
    r"(?i:the)\s+(?:[\w’'-]+\s+){0,3}[\w’'-]+|"
    r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3})"
)
_DIALOGUE_QUOTE_PREFIX = re.compile(
    rf"\b{_REPORTING_VERBS}\b(?:\s+[\w’'-]+ly)?"
    rf"(?:\s+(?:the\s+)?{_LEXICAL_LABEL})?\s*[,;:]?\s*$", re.IGNORECASE)
_ACTIVE_CALLED_QUOTE_PREFIX = re.compile(
    r"\b(?:(?i:i|you|he|she|we|they)|"
    r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3})"
    r"(?:\s+[\w’'-]+ly)?\s+called\s*[,;:]?\s*$")
_CALLED_QUOTE_PREFIX = re.compile(r"\bcalled\s*[,;:]?\s*$", re.IGNORECASE)
_DIALOGUE_QUOTE_SUFFIX = re.compile(
    rf"^\s*[,;:]?\s*(?:{_REPORTING_SUBJECT}\s+"
    rf"(?:[\w’'-]+ly\s+)?(?i:{_REPORTING_VERBS})\b|"
    rf"(?i:{_REPORTING_VERBS})\s+{_REPORTING_SUBJECT}\b)")
_LEXICAL_RELATION_CONTEXT = re.compile(
    r"(?:\b(?:known|classified)\s+as|\breferred\s+to\s+as|"
    r"\b(?:rated|ranked)(?:\s+as)?|"
    r"\b(?:called|named)|\bmeans)"
    r"(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_LABEL_CONTEXT = re.compile(
    rf"\b(?:the\s+)?{_LEXICAL_LABEL}(?:\s+(?:is|was|of))?\s*$",
    re.IGNORECASE)
_LEXICAL_USAGE_CONTEXT = re.compile(
    r"(?:\b(?:his|her|their)|\b(?:use|uses|using))"
    r"\s*$", re.IGNORECASE)
_LEXICAL_QUOTE_SUFFIX = re.compile(
    r"^[ \t]+(?:magic|skill|spell|ability|technique|concept)\b")
_QUOTED_CLAUSE_END = re.compile(r"[.!?…。！？,;:，、]\s*$")


def _get_quote_role(prefix, quoted_text, suffix):
    """Return a role only when grammar strongly identifies a lexical quote."""
    if (_DIALOGUE_QUOTE_PREFIX.search(prefix) or
            _ACTIVE_CALLED_QUOTE_PREFIX.search(prefix) or
            (_CALLED_QUOTE_PREFIX.search(prefix) and
             _QUOTED_CLAUSE_END.search(quoted_text)) or
            _DIALOGUE_QUOTE_SUFFIX.search(suffix)):
        return None
    if (_LEXICAL_RELATION_CONTEXT.search(prefix) or
            _LEXICAL_LABEL_CONTEXT.search(prefix) or
            _LEXICAL_USAGE_CONTEXT.search(prefix)):
        return "LEXICAL_QUOTE"
    if (not _QUOTED_CLAUSE_END.search(quoted_text) and
            _LEXICAL_QUOTE_SUFFIX.search(suffix)):
        return "LEXICAL_QUOTE"
    return None


def classify_lexical_quote_regions(source_text, quote_analysis):
    """Classify only strongly signalled quoted reference terms as narration."""
    regions = []
    quoted = list(re.finditer(r'["“「『]([^"”」』\n]+)["”」』]', source_text))
    quote_cursor = 0
    for region in quote_analysis.get("regions", []):
        updated = dict(region)
        if region.get("type") == "SPOKEN":
            target = normalize_text(region.get("text") or "")
            for match in quoted:
                if match.start() < quote_cursor:
                    continue
                if normalize_text(match.group(1)) != target:
                    continue
                prefix = source_text[max(0, match.start() - 100):match.start()]
                suffix = source_text[match.end():match.end() + 100]
                quote_role = _get_quote_role(prefix, match.group(1), suffix)
                if quote_role:
                    updated["type"] = "NARRATOR"
                    updated["quote_role"] = quote_role
                quote_cursor = match.end()
                break
        regions.append(updated)
    return {**quote_analysis, "regions": regions}


def _split_quote_regions(source_text):
    """Return (analysis, outside, inside) for outer dialogue quotes."""
    analysis = analyze_outer_quote_regions(source_text)
    outside = [entry["text"] for entry in analysis["regions"]
               if entry["type"] == "NARRATOR"]
    inside = [entry["text"] for entry in analysis["regions"]
              if entry["type"] == "SPOKEN"]
    return analysis, outside, inside


def _number_mark_token(text, position):
    """-> the number and mark ending at `position`, e.g. `12"` or `8.5”`."""
    start = position
    while start > 0 and (_is_number_char(text[start - 1])
                         or text[start - 1] in ".,"):
        start -= 1
    return text[start:position + 1]


def _region_has_number_mark(region, token):
    """Does `region` hold `token` as a whole number and mark?

    A plain substring test matched `5"` inside `15"`, so an inch-mark row was
    treated as still present only because a longer measurement elsewhere
    contained the same digits, and the finding became crosses_quote_boundary
    instead of mixed_quote_region (#2318). The boundary is the one
    `_number_mark_token` uses to extend a number: another digit or `.`/`,`
    directly before the match makes it part of that longer number.
    """
    start = region.find(token)
    while start != -1:
        before = region[start - 1] if start else ""
        if not before or (before not in ".," and not _is_number_char(before)):
            return True
        start = region.find(token, start + 1)
    return False


def _get_allowed_nested_quote_positions(text, adopted_spans, source_text,
                                        extra_sources=()):
    """-> positions in `text` of quote marks that are content, not delimiters.

    A mark is allowed only where the row reproduces an adopted single-quoted
    span's content (#2331): the span content is located in the row by exact
    text, and each of that span's quote characters is allowed at the matching
    position. A row that keeps the outer delimiters, or merely repeats the same
    character elsewhere, is not covered, so `mixed_quote_region` still fires.

    `extra_sources` names narration readings that begin at an earlier `…s’`
    attribution (`she said, holding up 'Exhibit “A”' …`). A row must START with
    one of those readings to keep its quote marks: the source evidence is the
    attribution plus the narration that follows it (#2446). An absorbed
    attribution row that begins after the evidence (`holding up …`), or one
    that runs past it into a later speech, gets no positions from it.
    """
    allowed = set()
    for _opener, content_start, content_end, _closer in adopted_spans:
        content = source_text[content_start:content_end]
        leading = len(content) - len(content.lstrip())
        content = content.strip()
        if not content:
            continue
        base = content_start + leading
        offset = text.find(content)
        while offset != -1:
            for position in range(base, base + len(content)):
                if source_text[position] in _QUOTE_CHARS:
                    allowed.add(offset + position - base)
            offset = text.find(content, offset + 1)
        # A continued quotation can be returned as one row per paragraph.
        # An exact paragraph inside the adopted span carries its nested marks.
        if (text in content
                and any(paragraph.strip() == text
                        for paragraph in SOURCE_PARAGRAPH_BREAK.split(content))):
            allowed.update(position for position, char in enumerate(text) if char in _QUOTE_CHARS)
    for source in extra_sources:
        if not source.startswith(text):
            continue
        for position, char in enumerate(text):
            if char in _QUOTE_CHARS and source[position] in _QUOTE_CHARS:
                allowed.add(position)
    return allowed


# A sentence-final `…s’`/`…s'` followed by a reporting attribution: the truthful
# reading splits the mixed-convention span there (`‘Yes’ she said, holding
# 'Exhibit “A”' …`). Reuses the gate's own reporting-verb table (Rule 15).
_ATTRIBUTION_AFTER_CLOSER = re.compile(
    rf"^\s*(?:[\w’'-]+\s+){{0,3}}{_REPORTING_VERBS}\b", re.IGNORECASE)


def _sentence_end_after(text, start):
    """-> the offset just past the first sentence terminator at/after `start`."""
    for position in range(start, len(text)):
        if text[position] not in _SENTENCE_END:
            continue
        following = text[position + 1] if position + 1 < len(text) else ""
        if not following or following.isspace():
            return position + 1
    return len(text)


_LATER_ROLE_AMBIGUOUS = "AMBIGUOUS"
_LATER_ROLE_UNLOCATED = "UNLOCATED"
_LATER_ROLE_OMITTED = "OMITTED"
_LATER_QUOTE_SEPARATOR = re.compile(r"(?<=[’‘'”\"])[–—,，]|[–—](?=[’‘'“\"])")


def _later_tag_subject_is_person(prefix_tag, lead):
    """Whether a matched reporting tag's subject can be a person.

    A nominal subject is a person only when its head is in the bounded personal
    vocabulary. A pronoun or capitalised-name subject is a person unless it is
    the impersonal `it`.
    """
    nominal = prefix_tag.group("nominal_subject")
    if nominal:
        head = _LATER_NOMINAL_COMPLEMENT.split(nominal, maxsplit=1)[0]
        return bool(_LATER_PERSONAL_HEAD.search(head))
    rest = _LATER_TAG_OPENER.sub("", lead).strip()
    first = rest.split()[0] if rest else ""
    return first.casefold() not in _LATER_IMPERSONAL_PRONOUNS


def _normalize_reporting_names(text):
    """Match cased and uncased Unicode name initials in reporting clauses."""
    text = "".join("a" if unicodedata.category(char).startswith("M") else char
                   for char in unicodedata.normalize("NFC", text))
    return _LATER_NON_ASCII_INITIAL.sub(
        lambda match: "A" if match[0].isalpha() and not match[0].islower() else match[0],
        text)


def _later_reporting_leads(paragraph):
    """Return the last clause and the reporting lead after any fronted phrases."""
    starts = [0] + [match.end() for match in _LATER_TAG_CLAUSE_BREAK.finditer(paragraph)]
    lead = paragraph[starts[-1]:].strip()
    for start in reversed(starts):
        candidate = _normalize_reporting_names(
            paragraph[start:].strip().translate(_LATER_REPORTING_PUNCTUATION))
        adjunct = _LATER_REPORTING_ADJUNCT.match(candidate)
        if adjunct:
            remainder = candidate[adjunct.end():]
            if not _LATER_TAG_CLAUSE_BREAK.search(remainder):
                return lead, remainder
    return lead, _normalize_reporting_names(lead.translate(_LATER_REPORTING_PUNCTUATION))


def _later_single_quote_role(text, opener, closer):
    """Identify reporting tags and quoted references in prose.

    A later single quote can be speech, a reference, or ambiguous. The gate
    certifies neither role without evidence that distinguishes the two.
    """
    if text[opener] not in _SINGLE_QUOTE_OPEN_CLOSE:
        return None
    context = SOURCE_PARAGRAPH_BREAK.split(
        text[max(0, opener - _SINGLE_QUOTE_MAX_SPAN):opener])[-1]
    paragraph = _LATER_HORIZONTAL_SPACE.sub(" ", context[-160:])
    suffix_end = min(closer + 161, len(text))
    suffix = _LATER_HORIZONTAL_SPACE.sub(" ", text[closer + 1:suffix_end])
    paragraph_break = SOURCE_PARAGRAPH_BREAK.search(suffix)
    if paragraph_break:
        suffix = suffix[:paragraph_break.start()]
    paragraph = _LATER_REPORTING_WRAP.sub(" ", paragraph)
    lead, tag_lead = _later_reporting_leads(paragraph)
    content = text[opener + 1:closer].rstrip()
    prose = _LATER_REPORTING_WRAP.sub(
        " ", unicodedata.normalize("NFC", suffix.translate(_LATER_REPORTING_PUNCTUATION)))
    at_end = suffix_end == len(text) or paragraph_break is not None
    following = "" if at_end else text[suffix_end:suffix_end + 8]
    separator = prose.lstrip()[:1]
    attached = content.endswith((",", "?", "!", "，", "？", "！")) or separator == ","
    prefix_tag = _LATER_SPEECH_TAG_PREFIX.fullmatch(tag_lead)
    coordinated = _LATER_COORDINATED_TAG_PREFIX.fullmatch(_LATER_TAG_OPENER.sub("", tag_lead))
    if coordinated:
        tag_lead = f"{coordinated['subject']} {coordinated['report']}"
        prefix_tag = _LATER_SPEECH_TAG_PREFIX.fullmatch(tag_lead)
    verb = ((prefix_tag["verb"] or prefix_tag["inverted_verb"] or "")
            if prefix_tag else "")
    ambiguous = verb.casefold() in _LATER_AMBIGUOUS_TAG_VERBS
    suffix_tag = (_LATER_SPEECH_TAG_SUFFIX.match(_normalize_reporting_names(prose))
                  if attached or separator in ("–", "—") or not lead else None)
    parenthetical_tail = ""
    if suffix_tag:
        tail = prose[suffix_tag.end():]
        after_tag = _later_reporting_tail(tail)
        if not _later_reporting_clause_complete(tail, after_tag, at_end, _SENTENCE_END | _REPORTING_SEPARATORS):
            suffix_tag = None
        elif separator in (",", "–", "—") and after_tag.startswith(separator):
            parenthetical_tail = after_tag[1:]

    # A spoken object is licensed by its reporting verb. A bare label or
    # reference lead remains prose even beside a parenthetical reporting tag.
    if prefix_tag and prefix_tag["utterance"]:
        numbered = _LATER_NUMBERED_REFERENCE_LEAD.match(prose)
        direction = _LATER_NUMBERED_DIRECTION.match(prose, numbered.end()) if numbered else None
        if direction:
            utterance_tail = prose[direction.end():].lstrip()
            pause = _LATER_ELLIPSIS.match(utterance_tail)
            predicate_tail = utterance_tail[pause.end():].lstrip() if pause else utterance_tail
            numbered_predicate = _LATER_NUMBERED_PREDICATE.match(predicate_tail)
            trimmed_tail = predicate_tail.rstrip()
            if (_LATER_INCOMPLETE_NUMBERED_PREDICATE.fullmatch(trimmed_tail)
                    or (numbered_predicate
                        and (_LATER_DANGLING_NUMBERED_COMPLEMENT.search(trimmed_tail)
                             or _later_clause_has_clipped_auxiliary(trimmed_tail))
                        and split_sentences(trimmed_tail)[0][1] == len(trimmed_tail))):
                return _LATER_ROLE_AMBIGUOUS
        if _later_quoted_word_has_predicate(prose, at_end):
            return "NARRATOR"
        if numbered:
            if not direction:
                return _LATER_ROLE_AMBIGUOUS
            if not utterance_tail:
                # A chunk cut after the document can hide a following predicate.
                return _LATER_ROLE_AMBIGUOUS
            if (direction["document"] and numbered_predicate
                    and _later_reported_tail_question(predicate_tail, following) is False):
                return "NARRATOR"
            if pause:
                if (_later_tag_subject_is_person(prefix_tag, tag_lead)
                        and _later_closes_after_numbered_pause(predicate_tail, at_end)):
                    return "SPOKEN"
                return _LATER_ROLE_AMBIGUOUS
        else:
            utterance_tail = _later_reporting_tail(prose)
        if (_later_tag_subject_is_person(prefix_tag, tag_lead)
                and _later_reporting_clause_complete(prose, utterance_tail, at_end, _SENTENCE_END)):
            return "SPOKEN"
        # In "She said the word 'Stop' was banned", the quote is the
        # subject of a reported clause. The prefix alone cannot settle it.
        return _LATER_ROLE_AMBIGUOUS
    if _LATER_NAMED_WORK_LEAD.search(lead):
        return "NARRATOR"
    if not prefix_tag and (
            _LATER_CATALOG_TITLE_LEAD.search(lead)
            or _LATER_REFERENCE_PREPOSITION.search(lead)
            or (_LATER_CATALOG_ACTION.search(lead)
                and _LATER_CATALOG_LOCATION.match(parenthetical_tail))):
        return "NARRATOR"
    if ambiguous:
        # Destination evidence applies even with an intervening reporting
        # clause, as in "'The Odyssey', he said, to her reading list."
        destination = _LATER_READING_LIST_DESTINATION.match(parenthetical_tail or prose)
        if destination and (destination["punctuation"] or (
                suffix_end == len(text) and not paragraph_break)):
            return "NARRATOR"
    if suffix_tag:
        if parenthetical_tail.strip():
            if _LEXICAL_LABEL_CONTEXT.search(lead) or _LATER_NOMINAL_LEAD.fullmatch(lead):
                return "NARRATOR"
        # A tag after the quote does not settle an unrelated lead clause.
        # For example, "She labeled the folder 'Stop!', she said, before
        # filing it" can embed the reporting tag in surrounding prose.
        if ambiguous or (lead and not prefix_tag
                         and not _LATER_TAG_OPENER.fullmatch(lead + " ")):
            return _LATER_ROLE_AMBIGUOUS
        return "SPOKEN"
    if prefix_tag:
        subject_is_person = _later_tag_subject_is_person(prefix_tag, tag_lead)
        if coordinated:
            others = re.split(r",|[ \t]+and[ \t]+",
                              coordinated["others"] or "", flags=re.IGNORECASE)
            if not subject_is_person or any(
                    name.strip().casefold() in _LATER_IMPERSONAL_PRONOUNS for name in others):
                return _LATER_ROLE_AMBIGUOUS
        if ambiguous:
            nominal = prefix_tag["nominal_subject"]
            if nominal and _LATER_INANIMATE_HEAD.search(
                    _LATER_NOMINAL_COMPLEMENT.split(nominal, maxsplit=1)[0]):
                return "NARRATOR"
            # Adding or repeating something can describe speech or a quoted
            # reference. Punctuation and adverbs do not resolve that choice.
            return _LATER_ROLE_AMBIGUOUS
        # A finite predicate after the quote can make it the subject of
        # indirect speech, even when a title ends in an exclamation point.
        terminal_quote = bool(content) and content[-1] in _SENTENCE_END
        explicit_intro = prefix_tag["separator"] == ":"
        question = None
        if (explicit_intro and not prefix_tag["negative"]
                and _LATER_QUESTION_OPENER.match(prose)):
            question = _later_reported_tail_question(prose, following)
            if question:
                return "SPOKEN"
        if (subject_is_person and not prefix_tag["negative"]
                and (terminal_quote or prefix_tag["separator"])):
            action = prose.lstrip()
            if (_LATER_REPORTER_CONTINUATION.match(action)
                    and _later_reporting_clause_complete(prose, action, at_end, _SENTENCE_END)
                    and (explicit_intro or not _later_quote_was_named(context, content))):
                return "SPOKEN"
        reported_clause = _LATER_REPORTED_CLAUSE.match(prose)
        if _LATER_CLIPPED_SCHEDULE.match(prose):
            return _LATER_ROLE_AMBIGUOUS
        if (reported_clause and reported_clause["calendar_or_award"]
                and _later_reported_predicate_is_incomplete(prose, reported_clause)):
            return _LATER_ROLE_AMBIGUOUS
        if ((not reported_clause or not reported_clause["calendar_or_award"])
                and _LATER_CALENDAR_OR_AWARD.match(prose)):
            return _LATER_ROLE_AMBIGUOUS
        if reported_clause and (at_end or reported_clause.end() < len(prose)):
            if terminal_quote or explicit_intro:
                if question is None:
                    question = _later_reported_tail_question(prose, following)
                if question is None:
                    return _LATER_ROLE_AMBIGUOUS
                if question:
                    return "SPOKEN" if explicit_intro else _LATER_ROLE_AMBIGUOUS
            return "NARRATOR"
        if prefix_tag["negative"]:
            return _LATER_ROLE_AMBIGUOUS
        ends_sentence = terminal_quote and separator.isupper()
        if attached or ends_sentence or (subject_is_person and (
                _LATER_TAG_TRAILING_ADVERB.match(prose)
                or _LATER_TAG_TRAILING_MODIFIER.match(prose))):
            return "SPOKEN"
        if separator.isupper() or separator.isdigit():
            return "SPOKEN" if prefix_tag["separator"] else _LATER_ROLE_AMBIGUOUS
        return "NARRATOR" if _LATER_INLINE_PROSE.match(prose) else "SPOKEN"
    if _LATER_UNCERTAIN_UTTERANCE_LEAD.search(lead):
        return _LATER_ROLE_AMBIGUOUS
    continues_prose = _LATER_INLINE_PROSE.match(prose)
    if (_LATER_REFERENCE_PREPOSITION.search(lead)
            or _get_quote_role(paragraph, content, prose)
            or (lead and not _QUOTED_CLAUSE_END.search(content) and continues_prose)):
        return "NARRATOR"
    return _LATER_ROLE_AMBIGUOUS


def _later_quote_was_named(lead, content):
    """Whether a preceding naming expression identifies the quote as a name."""
    for match in _LATER_NAME_CONTEXT.finditer(lead):
        name = lead[match.end():].lstrip(" \t" + "".join(QUOTE_MARKS))
        if name[:len(content)].casefold() == content.casefold() and (
                len(name) == len(content) or not name[len(content)].isalnum()):
            return True
    return False


def _later_reported_tail_question(prose, following):
    """Return whether the tail asks a separate question, or None if clipped."""
    bounded = _LATER_NUMBERED_ADDRESS.sub(r"\1 ", prose)
    _, end = split_sentences(bounded)[0]
    sentence = prose[:end].rstrip().rstrip(CLOSERS)
    marks = _LATER_TERMINAL_MARKS.search(sentence)
    trailing = prose[end:]
    if following and not trailing.strip():
        next_character = (trailing or following.lstrip(CLOSERS))[:1]
        complete = marks and (next_character.isspace()
                              or (marks[0][0] in "。！？"
                                  and next_character
                                  and next_character not in _SENTENCE_END
                                  and next_character not in CLOSERS))
        if not complete:
            return None
    return bool(marks and ("?" in marks[0] or "？" in marks[0])
                and not _LATER_REPORTED_TAG_QUESTION.search(sentence)
                and not _LATER_EMBEDDED_PREDICATE_TAG.match(sentence))


def _later_reported_predicate_is_incomplete(prose, predicate):
    """Check the sentence containing the predicate, including any abbreviation."""
    for _, stop in split_sentences(prose):
        if stop >= predicate.end():
            sentence = prose[:stop].rstrip().rstrip(CLOSERS)
            body = sentence.rstrip(" .!?…。！？")
            return (_later_clause_has_clipped_auxiliary(sentence)
                    or (predicate["scheduled_open_close"] is not None
                        and _LATER_DANGLING_POSSESSIVE.search(body) is not None
                        and _LATER_TERMINAL_PRONOUN.search(body) is None)
                    or (_LATER_DANGLING_NUMBERED_COMPLEMENT.search(body) is not None
                        and _LATER_COMPLETED_VERB_PARTICLE.search(body) is None))
    return False


def _later_clause_has_clipped_auxiliary(clause):
    """Remove trailing adverb phrases once before checking the clause end."""
    end = len(clause)
    for modifier in reversed(list(_LATER_CLIPPED_CLAUSE_MODIFIER.finditer(clause))):
        if clause[modifier.end():end].strip():
            break
        end = modifier.start()
    return _LATER_CLIPPED_NUMBERED_CLAUSE.search(clause, 0, len(clause[:end].rstrip())) is not None


def _later_quoted_word_has_predicate(prose, at_end):
    """Find a reference predicate in the same sentence as the quoted word."""
    predicate = _LATER_QUOTED_WORD_PREDICATE.match(prose)
    if not predicate or (not at_end and predicate.end() == len(prose)):
        return False
    reference = predicate["from_reference"] or ""
    versioned_document = False
    for version in _LATER_REFERENCE_VERSION.finditer(reference):
        # A dotted number alone can also be a merged sentence boundary.
        # A named document after it establishes the source of the quote.
        label = _LATER_VERSION_DOCUMENT_LABEL.sub("", reference[version.end():].strip())
        versioned_document = version[0][0].casefold() == "v" and not version[0].endswith(".")
        if versioned_document:
            label = label.casefold()
        document = _LATER_REFERENCE_DOCUMENT.fullmatch(label)
        if not document or document["number"]:
            return False
    reference_end = predicate.end("from_reference")
    for period in _LATER_REFERENCE_PERIOD.finditer(prose, 0, predicate.end()):
        # A protected period does not prove that a source reference
        # continues. Require the remaining words before the predicate to
        # form a document descriptor, even if the next token is uncased.
        label = prose[period.end():reference_end].strip()
        word = prose[:period.end()].rsplit(maxsplit=1)[-1]
        if (_LATER_KNOWN_LONG_INITIALISM.fullmatch(word.casefold())
                or (period["ordinal"] and (not reference[:1].isdigit() or versioned_document))):
            label = label.casefold()
        if period["ordinal"] and label.isdecimal():
            continue
        continuation = _LATER_REFERENCE_DOCUMENT.fullmatch(label)
        if (period["ellipsis"] or not continuation
                or bool(period["ordinal"]) != bool(continuation["number"])):
            return False
    checked = _LATER_NUMBERED_DOCUMENT.sub(r"\1 ", prose[:predicate.end()]) + prose[predicate.end():]
    return predicate.end() <= split_sentences(checked)[0][1]


def _later_reporting_tail(tail):
    """Return the rest of a clause after supported reporting modifiers."""
    for index in range(2):
        # "Then left" is a continuation clause. A lone "then" can
        # still modify the reporting verb.
        if (_LATER_UTTERANCE_ACTION.match(tail.lstrip())
                or _LATER_REPORTER_CONTINUATION.match(tail.lstrip())):
            break
        join = _LATER_ADVERB_JOIN.match(tail) if index else None
        modifier = tail[join.end():] if join else tail
        adverb = _LATER_TAG_TRAILING_ADVERB.match(modifier)
        if not adverb:
            break
        tail = modifier[adverb.end():]
    direction = _LATER_UTTERANCE_DIRECTION.match(tail)
    if direction:
        tail = tail[direction.end():]
    return tail.lstrip()


def _later_reporting_clause_complete(tail, remainder, at_end, punctuation):
    """Check the boundary after a reporting phrase in the original tail."""
    action = _LATER_UTTERANCE_ACTION.match(remainder) or _LATER_REPORTER_CONTINUATION.match(remainder)
    if action:
        if _later_action_has_dangling_complement(action[0].rstrip()):
            return False
        remainder = remainder[action.end():].lstrip()
        if remainder.startswith(";"):
            return True
    if not remainder:
        return at_end
    if remainder[0] != ".":
        return remainder[0] in punctuation
    if remainder.startswith(".."):
        ellipsis = re.match(r"\.{3,}", remainder)
        return bool(ellipsis and (len(remainder) == ellipsis.end() and at_end
                                  or remainder[ellipsis.end():ellipsis.end() + 1].isspace()))
    # Sentence ranges use the original token around the period. A
    # period left over inside U.S. or v2.1 gives no boundary evidence.
    end = len(tail) - len(remainder) + 1
    while end < len(tail) and tail[end] in CLOSERS:
        end += 1
    return at_end if end == len(tail) else any(
        stop == end for _, stop in split_sentences(tail))


def _later_closes_after_numbered_pause(tail, at_end):
    """A numbered reference can end before a complete action or question."""
    if not tail:
        return False
    action = _LATER_UTTERANCE_ACTION.match(tail)
    if action and tail[action.end():].lstrip()[:1] in _SENTENCE_END:
        return _later_reporting_clause_complete(tail, tail, at_end, _SENTENCE_END)
    if not tail[0].isupper():
        return False
    end = split_sentences(tail)[0][1]
    if end == len(tail) and not at_end:
        return False
    sentence = tail[:end].rstrip()
    question = sentence.rstrip(CLOSERS)
    question_text = question.rstrip("?？").rstrip()
    return (_later_separate_action_complete(sentence)
            or (question.endswith(("?", "？"))
                and _later_pause_question_complete(question_text)))


def _later_separate_action_complete(sentence):
    return (_LATER_SEPARATE_ACTION.fullmatch(sentence) is not None
            and not _later_action_has_dangling_complement(sentence[:-1].rstrip()))


def _later_action_has_dangling_complement(action):
    return (_LATER_DANGLING_ACTION_COMPLEMENT.search(action) is not None
            and _LATER_COMPLETED_VERB_PARTICLE.search(action) is None)


def _later_pause_question_complete(question):
    if (_LATER_PAUSE_QUESTION.fullmatch(question) is None
            or _LATER_DANGLING_QUESTION_WORD.search(question)):
        return False
    preposition = _LATER_QUESTION_FINAL_PREPOSITION.search(question)
    if not preposition or _LATER_COMPLETED_VERB_PARTICLE.search(question):
        return True
    clause_start = 0
    for conjunction in _LATER_COORDINATED_WH_QUESTION.finditer(question, 0, preposition.start()):
        clause_start = conjunction.end()
    return (_LATER_QUESTION_OBJECT_GAP.match(question, clause_start) is not None
            and _LATER_QUESTION_DEPENDENT_CLAUSE.search(
                question, clause_start, preposition.start()) is None)


def _attribution_marks(source_text, adopted_spans, unadopted_spans):
    """-> the earlier `…s’`/`…s'` marks an attribution can follow (#2446).

    A mark inside an adopted span is offered only when it is a possessive-shaped
    closer outside every paired quote the span nests: an apostrophe inside
    `“the boss’ said no”` is quoted content, not a speech/narration boundary.
    A complete unadopted span can also be the earlier speech, with its own
    closer followed by the attribution (`‘Yes’ she said …`), which is how the
    alternate straight-possessive positions stay discoverable.
    """
    marks = set()
    for _opener, content_start, content_end, _closer in adopted_spans:
        nested = _paired_quote_ranges(source_text, content_start, content_end)
        for position in range(content_start, content_end):
            if (source_text[position] not in _SINGLE_QUOTE_OPEN_CLOSE.values()
                    or not _is_possessive_shaped_closer(source_text, position)):
                continue
            if any(start < position < end for start, end in nested):
                continue
            marks.add(position)
    for _opener, _content_start, _content_end, closer in unadopted_spans:
        if (source_text[closer] in _SINGLE_QUOTE_OPEN_CLOSE.values()
                and _is_possessive_shaped_closer(source_text, closer)):
            marks.add(closer)
    return marks


def _uncertain_narration_evidence(source_text, adopted_spans,
                                  unadopted_spans=()):
    """Return narration readings, attribution marks and later quote roles.

    An adopted span can hold an earlier `…s’` mark followed by a reporting
    attribution (`Yes’ she said, …`). The analysis cannot settle which mark
    closes the speech, so the narration reading from that mark stays open. It is
    bounded before the next later quote of any role: after an adopted span, the
    next span opener past its closer; after an unadopted earlier speech, the
    next speech-shaped unadopted span and any adopted span that starts after the
    mark's sentence. A later separately quoted speech is therefore never
    narration evidence, and a row that starts after the attribution
    (`holding up …`) is not either.

    The roles are three-way. A SPOKEN span is removed from the narration
    regions; a NARRATOR span stays in them (it is a quoted reference); an
    `_LATER_ROLE_AMBIGUOUS` span is returned separately so the caller can
    remove it from both allowances and certify neither reading.

    The caller removes later speeches from the narration regions and keeps
    quoted prose references out of the fallback for unadopted speech.
    """
    marks = sorted(_attribution_marks(
        source_text, adopted_spans, unadopted_spans))
    if not marks:
        return [], [], [], [], []
    # An attribution can precede or follow speech. Without one, an unadopted
    # span could be a quoted title in narration (`Later ‘Hamlet’ was banned.`).
    later_roles = [(span, _later_single_quote_role(source_text, span[0], span[3]))
                   for span in unadopted_spans if span[0] > marks[0]]
    unadopted_speech = [span for span, role in later_roles if role == "SPOKEN"]
    ambiguous = [span for span, role in later_roles
                 if role == _LATER_ROLE_AMBIGUOUS]
    adopted_openers = sorted(span[0] for span in adopted_spans)
    speech_openers = sorted(span[0] for span in unadopted_speech)
    ambiguous_openers = sorted(span[0] for span in ambiguous)
    suffixes, accepted = [], []
    for mark in marks:
        containing = [span for span in adopted_spans
                      if span[1] <= mark < span[3]]
        if containing:
            anchor = max(span[3] for span in containing)
            bounds = [opener for opener in adopted_openers if opener > anchor]
            bounds += [opener for opener in speech_openers if opener > anchor]
            bounds += [opener for opener in ambiguous_openers if opener > anchor]
        else:
            sentence_end = _sentence_end_after(source_text, mark + 1)
            bounds = [opener for opener in speech_openers if opener > mark]
            bounds += [opener for opener in ambiguous_openers if opener > mark]
            bounds += [opener for opener in adopted_openers
                       if opener >= sentence_end]
        bound = min(bounds) if bounds else len(source_text)
        suffix = source_text[mark + 1:bound].strip()
        if suffix and _ATTRIBUTION_AFTER_CLOSER.match(suffix):
            suffixes.append(suffix)
            accepted.append(mark)
    if not accepted:
        return [], [], [], [], []
    earliest = min(accepted)
    later_spans = [(span[0], span[3]) for span in unadopted_speech
                   if span[0] > earliest]
    prose_spans = [span for span, role in later_roles
                   if role == "NARRATOR" and span[0] > earliest]
    ambiguous_spans = [span for span, role in later_roles
                       if role == _LATER_ROLE_AMBIGUOUS
                       and span[0] > earliest]
    return suffixes, accepted, later_spans, prose_spans, ambiguous_spans


def _later_has_closing_attribution(tail, clipped):
    """A self-contained reporting clause can delimit a spoken paragraph."""
    tail = _LATER_REPORTING_WRAP.sub(" ", tail.translate(_LATER_REPORTING_PUNCTUATION))
    tail = _flatten_hyphenated_initials(_normalize_reporting_names(tail))
    tail = _flatten_continuation_dotted_title(tail)
    tag = _LATER_SPEECH_TAG_SUFFIX.match(tail)
    if not tag:
        return False
    remainder = tail[tag.end():]
    locative = _LATER_ATTRIBUTION_LOCATIVE.match(remainder)
    if locative:
        if _LATER_INCOMPLETE_ATTRIBUTION_OBJECT.search(locative[0]):
            return False
        remainder = remainder[locative.end():]
    punctuation = _SENTENCE_END | {",", ";"}
    return _later_reporting_clause_complete(
        remainder, _later_reporting_tail(remainder), not clipped, punctuation)


def _continued_speech_ranges(text, first_opener, boundary, spans_by_opener):
    """Require repeated openers through a final closer and attribution."""
    speech = [(first_opener, boundary.start())]
    while boundary:
        opener = boundary.end()
        while opener < len(text) and _LATER_HORIZONTAL_SPACE.fullmatch(text[opener]):
            opener += 1
        if opener >= len(text) or text[opener] != text[first_opener]:
            return []
        limit = _single_quote_span_limit(text, opener)
        span = spans_by_opener.get(opener)
        if span:
            closer = span[3]
            if _has_outer_paragraph_close(text, opener, closer):
                return speech + [(opener, closer)]
            if not _is_possessive_shaped_closer(text, closer):
                return []
        boundary = SOURCE_PARAGRAPH_BREAK.match(text, limit)
        speech.append((opener, limit))
    return []


def _is_independent_narration(tail):
    """Recognize an unjoined subject and a complete action sentence."""
    tail = tail.strip()
    if not tail or tail[:1] in _REPORTING_SEPARATORS:
        return False
    tail = tail.lstrip("([{").rstrip(CLOSERS).rstrip()
    if tail[-1:] not in _SENTENCE_END:
        return False
    flat = _flatten_hyphenated_initials(_normalize_reporting_names(tail))
    flat = _flatten_continuation_dotted_title(flat)
    action = _CONTINUATION_ACTION_BEAT.match(flat)
    if not action:
        return False
    subject = action["subject"]
    return (subject[:1].isupper()
            or subject.casefold() in _CONTINUATION_TAG_PRONOUNS
            or subject.casefold() in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            or _LATER_INDEFINITE_SUBJECT.fullmatch(subject) is not None)


def _flatten_hyphenated_initials(text):
    """Normalize the initials before a surname for the closing-clause tests."""
    def flatten(match):
        initials = match["initials"].translate(_HYPHENATED_INITIAL_PUNCTUATION)
        return "".join(initials.split()) + (match["article_prefix"] or "")

    return _HYPHENATED_DOTTED_INITIALS.sub(flatten, text)


def _joined_sibling_role(text, previous, sibling, prior, action):
    """Resolve a possible plural possessive before a quoted phrase."""
    possessor = _LATER_DETERMINED_PLURAL_POSSESSOR.search(prior)
    inner = text[sibling[1]:sibling[2]].lstrip()
    if not possessor:
        return "joined" if inner[:1].islower() else "uncertain"
    governing = prior[:possessor.start()]
    if _LATER_WORK_TRANSFER.search(governing):
        # The people named before the apostrophe can own the borrowed work.
        return "joined"
    addressed = _LATER_ADDRESSED_GROUP.search(governing)
    referred = _LATER_REFERENCED_WORK.search(governing)
    if _LATER_ADDRESS_COMMAND.match(inner):
        pairs = _paired_quote_ranges(text, sibling[1], sibling[2])
        if referred and not addressed:
            context = text[previous[1]:previous[2]]
            named = _later_names_exact_work(context, inner)
            if (_LATER_WEAK_WORK_REFERENCE.search(governing)
                    and _later_has_adjacent_command_context(context)):
                addressed = True
            elif named:
                return "uncertain" if inner.rstrip()[-1:] in _SENTENCE_END else "joined"
            elif _later_has_title_case(inner):
                return "uncertain" if _LATER_PERCEIVED_GROUP.search(governing) else "joined"
        # "Bring your ‘Best’" can be a title. In "Put your ‘new’ keys
        # away", the words after the inner pair complete the command.
        if pairs and not text[pairs[-1][1] + 1:sibling[2]].strip() and not addressed:
            return "uncertain"
        addressed = True
    elif _LATER_MOTION_COMMAND.fullmatch(normalize_text(inner)):
        addressed = addressed or not referred or _LATER_PERCEIVED_GROUP.search(governing)
    if addressed:
        return "separate" if _later_separate_action_complete(action) else "uncertain"
    if (inner[:1].islower() or referred
            or (_LATER_DOCUMENT_TITLE.match(inner) and (
                _LATER_REFERENCE_ASIDE.match(action) or _LATER_DOCUMENT_HANDLING.search(governing)))):
        return "joined"
    return "uncertain"


def _later_has_title_case(text):
    """Look for capitalized title words around the inner quotation."""
    words = [word for word in _LATER_TITLE_WORD.findall(text)
             if word.casefold() not in _LATER_TITLE_MINOR_WORDS]
    return len(words) > 1 and all(word[0].isupper() for word in words)


def _later_names_exact_work(prior, title):
    """Look for a complete naming sentence before the possessive."""
    expected = normalize_text(title)
    paragraph = SOURCE_PARAGRAPH_BREAK.split(prior, maxsplit=1)[0]
    paragraph = _LATER_REPORTING_WRAP.sub(" ", _LATER_HORIZONTAL_SPACE.sub(" ", paragraph))
    for start, end in split_sentences(paragraph):
        sentence = paragraph[start:end]
        name_lead = _LATER_NAMED_WORK_PREFIX.search(sentence)
        if not name_lead or not sentence.rstrip(CLOSERS).endswith((".", "!", "。", "！")):
            continue
        named = sentence[name_lead.end():]
        if not name_lead["designation"]:
            if normalize_text(named) == expected:
                return True
            continue
        if _later_title_tail_matches(named, expected):
            return True
        for prefix in (_LATER_NAMED_WORK_PROSPECTIVE, _LATER_NAMED_WORK_PASSIVE_LABEL):
            match = prefix.match(named)
            if match:
                named = named[match.end():]
                if _later_title_tail_matches(named, expected):
                    return True
    return False


def _later_title_tail_matches(named, expected):
    for _ in range(3):
        if normalize_text(named) == expected:
            return True
        modifier = _LATER_NAMED_WORK_MODIFIER.match(named)
        if not modifier:
            return False
        named = named[modifier.end():]
    return normalize_text(named) == expected


def _later_has_adjacent_command_context(prior):
    """Require an affirmative cue in the sentence before the current lead."""
    paragraph = SOURCE_PARAGRAPH_BREAK.split(prior)[-1]
    paragraph = _LATER_REPORTING_WRAP.sub(" ", _LATER_HORIZONTAL_SPACE.sub(" ", paragraph))
    bounds = split_sentences(paragraph)
    if len(bounds) < 2:
        return False
    start, stop = bounds[-2]
    sentence = paragraph[start:stop].strip()
    return (sentence.endswith((".", "!", "。", "！"))
            and _LATER_EXPLICIT_COMMAND_CONTEXT.fullmatch(normalize_text(sentence)) is not None)


def _resolve_sibling_paragraphs(text, opened, scanned, ambiguous_marks):
    """Use paragraph evidence only when the sibling lacks its own attribution."""
    if not ambiguous_marks:
        return [], False
    speech, unresolved = [], False
    ambiguous = set(ambiguous_marks)
    spans_by_opener = {span[0]: span for span in scanned}
    for previous, sibling in zip(opened, opened[1:]):
        if (sibling[0] not in ambiguous
                or not _is_possessive_shaped_closer(text, previous[3])
                or text[previous[3] + 1:sibling[0]].strip()):
            continue
        limit = _single_quote_span_limit(text, previous[0])
        tail = text[sibling[3] + 1:limit]
        if _later_has_closing_attribution(
                tail, _at_single_quote_span_cap(text, previous[0], limit)):
            continue
        terminal = text[sibling[1]:sibling[2]].rstrip()[-1:] in _SENTENCE_END
        tail = _LATER_REPORTING_WRAP.sub(" ", tail)
        joined = tail.lstrip()[:1] in _REPORTING_SEPARATORS
        if joined:
            # "Call us’ 'Walk ...'" contains two quotes. An object or
            # possessive pronoun cannot introduce a possessive with an apostrophe.
            prior = normalize_text(text[previous[1]:previous[2]])
            words = prior.split()
            action = tail.lstrip(" \t" + "".join(_REPORTING_SEPARATORS)).rstrip()
            if words and words[-1] in _LATER_NON_NOMINAL_POSSESSORS:
                tail = action
                joined = False
            else:
                role = _joined_sibling_role(text, previous, sibling, prior, action)
                if role == "separate":
                    continue
                if role == "uncertain":
                    unresolved = True
                    continue
        if not _LATER_REPORTED_CLAUSE.match(tail) and (terminal or (tail.strip() and not joined)):
            # A continuation may retain a dependent predicate such as "is
            # the order." An independent sentence belongs to a separate
            # reading. With competing terminal punctuation, leave both open.
            if not terminal and _is_independent_narration(tail):
                continue
            unresolved = True
            continue
        boundary = SOURCE_PARAGRAPH_BREAK.match(text, limit)
        continuation = (_continued_speech_ranges(text, previous[0], boundary, spans_by_opener)
                        if boundary and sibling[3] < limit else [])
        if continuation:
            speech.extend(continuation)
        else:
            unresolved = True
    return speech, unresolved


def _without_quoted_spans(text, source_text, spans):
    """Remove later quoted speech text from an analysed narration region."""
    start = source_text.find(text)
    if start >= 0 and source_text.find(text, start + 1) == -1:
        end = start + len(text)
        for opener, closer in sorted(spans, reverse=True):
            if start <= opener <= closer < end:
                text = text[:opener - start] + " " + text[closer + 1 - start:]
        return text
    # Some analysis regions have transformed delimiters. Without source
    # offsets, remove all matching copies rather than certifying the wrong one.
    for opener, closer in spans:
        quoted = source_text[opener:closer + 1]
        if quoted:
            text = text.replace(quoted, " ")
    return text


def _with_bounded_speech(source_text, regions, adopted_spans, marks):
    """End the gate's speech evidence for a span at the attribution mark.

    The analysis's SPOKEN region for an adopted span can absorb the `she said`
    attribution (`Yes’ she said, …`). The truthful speech is only the text
    before the mark, so a SPOKEN row that keeps the attribution is not
    contained in the speech evidence and is rejected (#2446). Regions are
    matched by normalized text because the analysis already omits the nested
    quote delimiters.
    """
    replacements = {}
    for _opener, content_start, content_end, _closer in adopted_spans:
        containing = [mark for mark in marks
                      if content_start <= mark < content_end]
        if not containing:
            continue
        speech = source_text[content_start:min(containing)].strip()
        if speech:
            replacements[normalize_text(
                source_text[content_start:content_end])] = speech
    if not replacements:
        return regions
    return [replacements.get(normalize_text(region), region)
            for region in regions]


def _has_quote_delimiter(text, region_texts, allowed_positions=frozenset()):
    """True unless every quote character in `text` is content, not a delimiter.

    An inch mark after a number (`6" wide`, `6” wide`) is speakable text, so
    a row carrying only those is not mixed (#2314). It counts as text only
    when the same number+mark appears in the analyzed region, which keeps
    measurements and drops delimiters: a row that kept a real closer after a
    digit has no such counterpart and stays mixed, as it was before #2314.

    `allowed_positions` names marks that are content because the row is
    reproducing an adopted single-quoted span that nests a quote (#2331). It
    is positional on purpose: the same character elsewhere in the row is still
    a delimiter.
    """
    for position, char in enumerate(text):
        if char not in _QUOTE_CHARS or position in allowed_positions:
            continue
        token = _number_mark_token(text, position)
        if (_is_inch_mark(text, position, char)
                and any(_region_has_number_mark(region, token)
                        for region in region_texts)):
            continue
        return True
    return False


def _region_contains_entry(regions, entry_text):
    needle = normalize_text(entry_text).split()
    if not needle:
        return True
    for region in regions:
        haystack = normalize_text(region).split()
        if any(haystack[i:i + len(needle)] == needle
               for i in range(len(haystack) - len(needle) + 1)):
            return True
    return False


def _paired_quote_ranges(text, start, end):
    """-> [(opener_position, closer_position)] for non-inch paired quotes.

    Rule 15: the same `_DOUBLE_QUOTE_PAIRS` and `is_inch_mark` predicate the
    analyzer uses, so the gate sees the nested pair the analyzer adopted.
    """
    ranges = []
    for opener, closer in _DOUBLE_QUOTE_PAIRS:
        position = text.find(opener, start, end)
        while position != -1:
            if not _is_inch_mark(text, position, opener):
                candidate = text.find(closer, position + 1, end)
                while (candidate != -1
                       and _is_inch_mark(text, candidate, closer)):
                    candidate = text.find(closer, candidate + 1, end)
                if candidate != -1:
                    ranges.append((position, candidate))
                    position = text.find(opener, candidate + 1, end)
                    continue
                break
            position = text.find(opener, position + 1, end)
    return sorted(ranges)


def _nested_pair_only_entries(entries, adopted_spans, source_text):
    """-> entry numbers whose SPOKEN text is only a nested pair, inside out.

    In a targeted chunk the single-quote delimiters are real delimiters even
    though `_QUOTE_CHARS` cannot see them. A row whose SPOKEN text is only the
    paired phrase inside an adopted span, while a NARRATOR row reproduces text
    from that span, is main's inside-out split: the nested phrase is not the
    speech (#2331 review 4 finding 3).
    """
    narrator_words = [normalize_text(str(entry.get("text") or "")).split()
                      for entry in entries
                      if isinstance(entry, dict)
                      and entry.get("type") == "NARRATOR"]
    flagged = set()
    for _opener, content_start, content_end, _closer in adopted_spans:
        for nested_start, nested_end in _paired_quote_ranges(
                source_text, content_start, content_end):
            nested = normalize_text(
                source_text[nested_start + 1:nested_end]).split()
            if not nested:
                continue
            inside_fragments = [
                words for words in (
                    normalize_text(source_text[content_start:nested_start]).split(),
                    normalize_text(source_text[nested_end + 1:content_end]).split())
                if words]
            if not inside_fragments:
                continue
            reproduced = any(
                any(narrator[i:i + len(fragment)] == fragment
                    for i in range(len(narrator) - len(fragment) + 1))
                for narrator in narrator_words
                for fragment in inside_fragments)
            if not reproduced:
                continue
            for number, entry in enumerate(entries, 1):
                if (isinstance(entry, dict)
                        and entry.get("type") == "SPOKEN"
                        and normalize_text(
                            str(entry.get("text") or "")).split() == nested):
                    flagged.add(number)
    return flagged


def _matches_unadopted_single_quote_span(text, spans, source_text):
    """Is this row one complete single-quoted speech span the analysis did not
    adopt?

    The analyzer certifies only spans that nest a paired quote, so sibling
    plain single-quoted speeches stay in its NARRATOR text; a model that splits
    them as SPOKEN is right about the source and was rejected
    `quote_region_misclassified` (#2331 review 2). Exact normalized equality
    keeps a partial row or a delimiter-keeping row out.
    """
    target = normalize_text(text)
    if not target:
        return False
    return any(normalize_text(source_text[start:end]) == target
               for _opener, start, end, _closer in spans)


def _later_quote_role_conflicts(source_text, entries, speech, references, ambiguous):
    """Check each row against the source occurrence it could represent."""
    protected = ([(opener + 1, closer, "SPOKEN") for opener, closer in speech]
                 + [(start, end, "NARRATOR") for _, start, end, _ in references]
                 + [(start, end, _LATER_ROLE_AMBIGUOUS)
                    for _, start, end, _ in ambiguous])
    if not protected:
        return {}
    # Keep offsets while separating punctuation at a quote edge. The model
    # may place it at the narration boundary without changing any words.
    separated_source = _LATER_QUOTE_SEPARATOR.sub(" ", source_text)
    source = [(word, match.start(), match.end())
              for match in re.finditer(r"\S+", separated_source)
              if (word := normalize_text(match.group()))]
    words = [word for word, _, _ in source]
    rows = [(number, entry.get("type"), part)
            for number, entry in enumerate(entries, 1) if isinstance(entry, dict)
            if (part := normalize_text(_LATER_QUOTE_SEPARATOR.sub(
                " ", str(entry.get("text") or ""))).split())]
    first_indexes = _earliest_ordered_row_starts(words, (part for _, _, part in rows))
    if first_indexes is None:
        # Two rows cannot borrow the same source occurrence. If the entire
        # sequence cannot be placed, no individual match can prove its role.
        return dict.fromkeys((number for number, _, _ in rows), _LATER_ROLE_UNLOCATED)
    last_indexes = _earliest_ordered_row_starts(
        words[::-1], (part[::-1] for _, _, part in reversed(rows)))
    last_starts = [len(words) - index - len(part) for index, (_, _, part)
                   in zip(reversed(last_indexes), rows)]
    conflicts = {}
    for (number, row_role, part), first, last in zip(rows, first_indexes, last_starts):
        width = len(part)
        # Every position between the two bounds can be preceded by the
        # earliest prefix and followed by the latest suffix of the response.
        for index in range(first, last + 1):
            if words[index] != part[0] or words[index:index + width] != part:
                continue
            row_start = source[index][1]
            row_end = source[index + width - 1][2]
            for start, end, role in protected:
                if row_start < end and start < row_end and role != row_role:
                    if number not in conflicts or role == _LATER_ROLE_AMBIGUOUS:
                        conflicts[number] = role
    if rows:
        # The earliest preceding row and latest following row bound the
        # largest possible gap. Only unprotected context may fall inside it.
        earliest_ends = [0] + [first + len(part) for first, (_, _, part)
                               in zip(first_indexes, rows)]
        for gap, (first, last) in enumerate(zip(earliest_ends, last_starts + [len(words)])):
            if first < last and any(
                    source[first][1] < end and start < source[last - 1][2]
                    for start, end, _ in protected):
                number = rows[min(gap, len(rows) - 1)][0]
                conflicts.setdefault(number, _LATER_ROLE_OMITTED)
    return conflicts


def _earliest_ordered_row_starts(words, parts):
    """Place each contiguous row after its predecessor, allowing source gaps."""
    starts = []
    cursor = 0
    for part in parts:
        width = len(part)
        while cursor + width <= len(words):
            if words[cursor] == part[0] and words[cursor:cursor + width] == part:
                break
            cursor += 1
        else:
            return None
        starts.append(cursor)
        cursor += width
    return starts


def _contiguous_spoken_groups(entries):
    """-> runs of consecutive SPOKEN entries as one text per run.

    A NARRATOR entry between two SPOKEN ones breaks the run: the model put
    narration there, so the words are no longer contiguous dialogue.
    """
    groups, current = [], []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("type") == "SPOKEN":
            current.append(str(entry.get("text") or ""))
        elif current:
            groups.append(" ".join(current))
            current = []
    if current:
        groups.append(" ".join(current))
    return groups


def _entry_in_unverified_tail(entry_text, source_text, ranges):
    """Is this entry inside text the segmenter could not vouch for?

    Only containment of the ENTRY inside the tail is left to the model: a
    model may sentence-split an unverified tail, and each piece is unchecked.
    A tail inside the entry is not skipped (#2390 review 4 finding 1): an
    entry that merges a confident line with an unverified tail still contains
    vouched text, so the quote-region gate must validate it, or a confident
    tag in the merged entry would escape validation. That is the same class as
    the rev3 chunk-wide downgrade, one entry narrower.
    """
    needle = normalize_text(entry_text)
    if not needle:
        return True
    for start, end in ranges:
        tail = normalize_text(source_text[start:end])
        if tail and needle in tail:
            return True
    return False


def _quote_region_findings(source_text, entries, quote_analysis=None,
                           quoted_must_be_spoken=True,
                           unquoted_must_be_narrator=True):
    """Return (findings, quote_gate) with telemetry local to this validation.

    NOT A FINDING - TELEMETRY. A narration-only chunk legitimately contains no
    quotes and must still pass, so the skip cannot block. It is recorded in the
    report as `quote_gate` instead, which is the difference between "checked
    and clean" and "did not check".

    THE EARLY RETURN USED TO BE SILENT. A source with no quote characters got
    `[]`, which every caller reads as "no problems found" - indistinguishable
    from a book that passed. This gate only understands paired quotes, but
    `dialogue_spans` knows two other conventions a novel can use (a leading
    em-dash, and a script-style `NAME:` label), and on such a book the gate
    would quietly check nothing at all.

    Measured 2026-08-20 over all 85 sources on this machine - the light
    novels, the saved library and PDNC - every one uses paired quotes, so this
    is latent rather than live. It is fixed anyway because a guard that
    disables itself without saying so is the shape that has already cost this
    project three separate measurements ([[Rule 8]]).
    """
    unverified_prefixes = None
    unverified_ranges = []
    if quote_analysis and quote_analysis.get("unverified_dash"):
        unverified_prefixes = (quote_analysis.get("unverified_dash_prefixes")
                               or _dash_prefixes(source_text))
        # The downgrade is per LINE, not per chunk: only the ambiguous line's
        # unverified tail is unchecked, and every confident line in the same
        # chunk keeps full region validation (#2390 review 3 finding 3).
        unverified_ranges = _dash_ranges(source_text)
    if quote_analysis and not quote_analysis.get("regions"):
        quote_analysis = None
    if not quote_analysis and unverified_prefixes is None and \
            not any(char in source_text for char in _QUOTE_CHARS):
        # A dash book with no evidenced split is unchecked, as before. An
        # unverified dash line is not: its opening speech is still checked.
        unverified_prefixes = _dash_prefixes(source_text) or None
        if unverified_prefixes is None:
            try:
                from dialogue_spans import detect_convention
                convention = detect_convention(source_text)
                if (convention == "dash_lines"
                        and not _has_strong_dash_line(source_text)):
                    # The gate only checks strong dashes. Preserve the
                    # no-convention result for weak ASCII `--` (#2447).
                    convention = None
                if (convention in (None, "paired_quotes")
                        and any(opener in source_text
                                for opener in _SINGLE_QUOTE_OPEN_CLOSE)):
                    # Nested guillemets can establish a paired-quote
                    # convention inside an outer single-quoted speech.
                    single_analysis = analyze_outer_quote_regions(source_text)
                    if (single_analysis.get("adopted_single_quote_spans")
                            or single_analysis.get("open_paragraph_speech")
                            or single_analysis.get("uncertain_unmarked_paragraph")):
                        quote_analysis = single_analysis
            except Exception as exc:                        # noqa: BLE001
                return [], "skipped:error:" + type(exc).__name__
            if not quote_analysis:
                return [], "skipped:" + (convention or "none_detected")
    findings = []
    if unverified_prefixes is not None:
        # Only the text before the first interior break is unambiguous; the
        # model owns the rest of an unverified line (#2329 finding 5). A model
        # may split that opening speech into consecutive SPOKEN entries, so the
        # prefix passes when its words lie in order across them (#2390 review 2).
        for prefix in unverified_prefixes:
            if not prefix or any(_region_contains_entry([group], prefix)
                                 for group in _contiguous_spoken_groups(entries)):
                continue
            entry_number = next(
                (number for number, entry in enumerate(entries, 1)
                 if isinstance(entry, dict)
                 and _region_contains_entry([str(entry.get("text") or "")],
                                            prefix)), 1)
            findings.append({
                "code": "quote_region_misclassified", "entry_number": entry_number,
                "message": "The opening speech of an unverified dash line must be SPOKEN; the rest of the line is unchecked."})
    if not quote_analysis:
        if unverified_prefixes is not None:
            return findings, "ran"
        source_analysis, outside, inside = _split_quote_regions(source_text)
        adopted_spans = None
    else:
        source_regions = quote_analysis["regions"]
        outside = [entry["text"] for entry in source_regions
                   if entry["type"] == "NARRATOR"]
        inside = [entry["text"] for entry in source_regions
                  if entry["type"] == "SPOKEN"]
        adopted_spans = quote_analysis.get("adopted_single_quote_spans")
        source_analysis = quote_analysis
    if adopted_spans is None:
        # The spans the analyzer actually adopted (Rule 15): a span it could
        # not open is not speech, so its marks are not content either.
        adopted_spans = source_analysis.get("adopted_single_quote_spans", [])
    if ((source_analysis.get("uncertain_sibling_split")
         or source_analysis.get("uncertain_unmarked_paragraph"))
            and quoted_must_be_spoken and unquoted_must_be_narrator):
        # Provisional sibling regions can put part of an open outer speech
        # in narration. Do not turn that split into a saved answer.
        return [{
            "code": "crosses_quote_boundary",
            "entry_number": 1,
            "message": "The source does not establish where the outer single-quoted speech ends.",
        }], "ran"
    # Complete single-quoted speeches the analysis did not adopt (#2331
    # review 2). Only a targeted chunk reports them.
    unadopted_spans = source_analysis.get("unadopted_single_quote_spans") or []
    ambiguous_quotes = []
    open_paragraph_speech = source_analysis.get("open_paragraph_speech", [])
    speech_spans = list(open_paragraph_speech)
    joined = []
    for opener, end in sorted(open_paragraph_speech):
        if joined and source_text[joined[-1][1]:opener].isspace():
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((opener, end))
    speech_spans.extend(span for span in joined if span not in open_paragraph_speech)
    inside = inside + [source_text[opener + 1:end].strip() for opener, end in speech_spans]
    nested_content_spans = list(adopted_spans) + [
        (opener, opener + 1, end, end) for opener, end in speech_spans]
    later_role_conflicts = _later_quote_role_conflicts(
        source_text, entries, open_paragraph_speech, (), ()) if open_paragraph_speech else {}
    if (source_analysis.get("uncertain_single_quoted_speech")
            and adopted_spans):
        # A mixed-convention span can hold an earlier `…s’` attribution
        # (`‘Yes’ she said, holding 'Exhibit “A”' …`). The analysis abstains,
        # so the gate accepts that narration reading too, bounded at the next
        # speech (#2446). The speech evidence ends at the attribution mark, and
        # a later speech is removed from the narration regions, so neither an
        # absorbed attribution nor a later speech can pass in the wrong role.
        (uncertain_suffixes, attribution_marks,
         later_speech_spans, quoted_prose_spans,
         ambiguous_spans) = _uncertain_narration_evidence(
            source_text, adopted_spans, unadopted_spans)
        if uncertain_suffixes:
            later_role_conflicts = _later_quote_role_conflicts(
                source_text, entries, open_paragraph_speech + later_speech_spans,
                quoted_prose_spans, ambiguous_spans)
            for _, start, end, _ in ambiguous_spans:
                quote = normalize_text(source_text[start:end])
                if quote:
                    ambiguous_quotes.append(quote)
            unadopted_spans = [span for span in unadopted_spans
                               if span not in quoted_prose_spans
                               and span not in ambiguous_spans]
            # A later speech and an ambiguous later quote are both removed
            # from the narration evidence. Neither may pass as NARRATOR, and
            # the ambiguous span is also dropped from the unadopted allowance
            # above, so its SPOKEN row cannot pass either.
            outside = [
                _without_quoted_spans(
                    region, source_text,
                    later_speech_spans
                    + [(span[0], span[3]) for span in ambiguous_spans])
                for region in outside]
            inside = _with_bounded_speech(
                source_text, inside, adopted_spans, attribution_marks)
            outside = outside + uncertain_suffixes
    else:
        uncertain_suffixes = []
    # In a targeted chunk the adopted span's single-quote delimiters are real
    # delimiters. A row that keeps only the nested pair as SPOKEN and puts the
    # span's own words in NARRATOR is inside out (#2331 review 4 finding 3).
    nested_pair_only = (_nested_pair_only_entries(
        entries, adopted_spans, source_text) if adopted_spans else set())
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            continue
        entry_type = entry.get("type")
        enforce_entry = (quoted_must_be_spoken if entry_type == "NARRATOR"
                         else unquoted_must_be_narrator)
        if not enforce_entry:
            continue
        text = str(entry.get("text") or "")
        if unverified_ranges and _entry_in_unverified_tail(
                text, source_text, unverified_ranges):
            continue
        if number in nested_pair_only:
            findings.append({"code": "quote_region_misclassified", "entry_number": number,
                             "message": "SPOKEN text is only the phrase quoted inside single-quoted speech; the surrounding words are the speech."})
            continue
        expected = inside if entry.get("type") == "SPOKEN" else outside
        other = outside if entry.get("type") == "SPOKEN" else inside
        ambiguity_message = None
        role_conflict = later_role_conflicts.get(number)
        if (role_conflict == _LATER_ROLE_AMBIGUOUS
                or any(_region_contains_entry([text], quote) for quote in ambiguous_quotes)):
            ambiguity_message = "The source does not establish whether the later quoted text is speech or narration."
        elif role_conflict == _LATER_ROLE_UNLOCATED:
            ambiguity_message = "The rows cannot be matched to distinct source occurrences in order."
        elif role_conflict == _LATER_ROLE_OMITTED:
            ambiguity_message = "The rows can leave part of a protected quotation out of the response."
        if _has_quote_delimiter(
                text, expected + other,
                _get_allowed_nested_quote_positions(
                    text, nested_content_spans, source_text,
                    extra_sources=(uncertain_suffixes
                                   if entry.get("type") == "NARRATOR" else ()))):
            findings.append({"code": "mixed_quote_region", "entry_number": number,
                             "message": ambiguity_message or "An entry combines quote delimiters with narration or dialogue; split at the quote boundary."})
            continue
        in_expected = _region_contains_entry(expected, text)
        if (not in_expected and entry.get("type") == "SPOKEN" and adopted_spans
                and _matches_unadopted_single_quote_span(
                    text, unadopted_spans, source_text)):
            # A targeted chunk also holds complete single-quoted speeches the
            # analyzer did not adopt. The model's split of them is right even
            # though they sit in the analyzer's NARRATOR text (#2331 review 2).
            in_expected = True
        if in_expected and role_conflict:
            findings.append({
                "code": "quote_region_misclassified", "entry_number": number,
                "message": (ambiguity_message or
                            "This occurrence of the quoted text has a different role in the source."),
            })
            continue
        if not in_expected and _region_contains_entry(other, text):
            findings.append({"code": "quote_region_misclassified", "entry_number": number,
                             "message": ambiguity_message or "SPOKEN text must originate inside quotes and NARRATOR text outside quotes."})
        elif not in_expected:
            findings.append({"code": "crosses_quote_boundary", "entry_number": number,
                             "message": ambiguity_message or "Entry text crosses a dialogue quote boundary; split narration and spoken text."})
    return findings, "ran"


def _introduced_character_findings(source_text, output_text, entries, quote_analysis=None,
                                   quoted_must_be_spoken=True,
                                   unquoted_must_be_narrator=True):
    """Mirror the single-pass gate's introduced-character + adjacent-duplicate
    checks so pass 1 has the same fidelity bar (unsupported_cyrillic,
    unsupported_unicode_character, source_unsupported_duplicate). Text-only, so
    it is shape-agnostic across {type,text} and {speaker,text,instruct}."""
    findings = []
    unsupported = get_unsupported_cyrillic_characters(source_text, output_text)
    if unsupported:
        findings.append({"code": "unsupported_cyrillic", "characters": unsupported,
                         "message": "Response introduced Cyrillic characters absent from the source."})
    introduced = get_introduced_non_ascii_letters(source_text, output_text)
    if introduced:
        findings.append({"code": "unsupported_unicode_character",
                         "characters": [{"character": char, "codepoint": f"U+{ord(char):04X}",
                                         "name": unicodedata.name(char, "UNKNOWN")}
                                        for char in introduced],
                         "message": "Response introduced non-ASCII letters absent from the source."})
    entry_texts = [" ".join(str(e.get("text") or "").split()).casefold()
                   if isinstance(e, dict) else "" for e in entries]
    for duplicate in find_adjacent_duplicate_blocks(entry_texts, source_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": "An adjacent repeated block is not repeated in the source."})
    # Role-specific accounting is only sound when both quote restrictions
    # force source and output roles to agree. Under a permissive policy a
    # quoted source occurrence can be emitted inside a narrator row, so use
    # compatible whole-source / whole-output counts instead.
    role_specific = quoted_must_be_spoken and unquoted_must_be_narrator
    source_narration_text = None
    if role_specific:
        if (quote_analysis or {}).get("unverified_dash"):
            quote_regions = []
        else:
            quote_regions = (quote_analysis or {}).get("regions")
            if not quote_regions:
                analyzed = analyze_outer_quote_regions(source_text)
                quote_regions = [] if analyzed.get("unverified_dash") else analyzed.get("regions", [])
        source_narration_text = " ".join(region["text"] for region in quote_regions
                                         if region.get("type") == "NARRATOR") or source_text
    for duplicate in find_seam_duplicate_narration(
            source_text, entries, quote_analysis=quote_analysis,
            role_specific=role_specific, source_narration_text=source_narration_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": duplicate["message"],
                             "details": duplicate["details"]})
    return findings


def validate_segment_quality(source_text, entries, quote_analysis=None, *,
                             quoted_must_be_spoken=True,
                             unquoted_must_be_narrator=True):
    """Fidelity gate for pass 1 output [{type, text}]. Same recall/trigram math
    as the single-pass gate, but validates the segment shape (type in
    {NARRATOR, SPOKEN}) rather than speaker/instruct."""
    findings = []
    if not isinstance(entries, list) or not entries:
        return _report(0, 0, 0.0, 0.0, 0.0,
                       [{"code": "missing_entries", "message": "Response contains no entries."}])
    output_parts = []
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            findings.append({"code": "invalid_entry", "entry_number": number,
                             "message": "Entry must be a JSON object."})
            continue
        missing = [k for k in ("type", "text") if k not in entry]
        if missing:
            findings.append({"code": "missing_fields", "entry_number": number,
                             "fields": missing, "message": "Entry is missing required fields."})
        if not isinstance(entry.get("type"), str) or entry["type"] not in _VALID_SEGMENT_TYPES:
            findings.append({"code": "invalid_type", "entry_number": number,
                             "value": entry.get("type"),
                             "message": "Each entry's type must be NARRATOR or SPOKEN."})
        text = str(entry.get("text") or "")
        if not text.strip():
            findings.append({"code": "empty_text", "entry_number": number,
                             "message": "Entry contains no speakable text."})
        output_parts.append(text)

    source_tokens = tokens(source_text)
    if any(isinstance(entry, dict) and entry.get("source_label") for entry in entries):
        source_regions = (quote_analysis or analyze_outer_quote_regions(source_text)).get("regions", [])
        if any(region.get("source_label") for region in source_regions):
            source_tokens = tokens(" ".join(region["text"] for region in source_regions))
    output_text = " ".join(output_parts)
    output_tokens = tokens(output_text)
    sc, oc = len(source_tokens), len(output_tokens)
    recall = counter_recall(source_tokens, output_tokens)
    trigram = counter_recall(ngrams(source_tokens, 3), ngrams(output_tokens, 3))
    ratio = oc / sc if sc else (1.0 if not oc else 0.0)
    if sc and recall < MIN_SOURCE_TOKEN_RECALL:
        findings.append({"code": "low_source_token_recall", "value": round(recall, 4),
                         "minimum": MIN_SOURCE_TOKEN_RECALL,
                         "message": "Too much source text is absent from the response."})
    if sc >= 3 and trigram < MIN_ORDERED_TRIGRAM_RECALL:
        findings.append({"code": "low_ordered_trigram_recall", "value": round(trigram, 4),
                         "minimum": MIN_ORDERED_TRIGRAM_RECALL,
                         "message": "Too many ordered source phrases are absent."})
    if sc and not MIN_OUTPUT_SOURCE_RATIO <= ratio <= MAX_OUTPUT_SOURCE_RATIO:
        findings.append({"code": "output_source_ratio", "value": round(ratio, 4),
                         "minimum": MIN_OUTPUT_SOURCE_RATIO, "maximum": MAX_OUTPUT_SOURCE_RATIO,
                         "message": "Output length is implausible for the source chunk."})
    # 90% recall still lets a whole clause disappear (#1921): report it so the
    # model is asked again with the missing words named.
    missing_runs = get_missing_source_runs(source_tokens, output_tokens) if sc else []
    if missing_runs:
        findings.append({"code": "missing_source_run",
                         "value": sum(span["token_count"] for span in missing_runs),
                         "message": "A run of source words is absent from the response."})
    quote_findings, quote_gate = _quote_region_findings(
        source_text, entries, quote_analysis,
        quoted_must_be_spoken=quoted_must_be_spoken,
        unquoted_must_be_narrator=unquoted_must_be_narrator)
    findings.extend(quote_findings)
    findings.extend(_introduced_character_findings(
        source_text, output_text, entries, quote_analysis=quote_analysis,
        quoted_must_be_spoken=quoted_must_be_spoken,
        unquoted_must_be_narrator=unquoted_must_be_narrator))
    report = _report(sc, oc, recall, trigram, ratio, findings,
                     quote_gate=quote_gate)
    report["missing_source_spans"] = missing_runs
    return report


def _report(source_count, output_count, recall, trigram, ratio, findings,
            quote_gate="ran"):
    return {
        "passed": not findings,
        # "ran" or "skipped:<convention>". A reader comparing two clean reports
        # can otherwise not tell which of them actually had its dialogue
        # checked, and the quote gate only understands paired quotes.
        "quote_gate": quote_gate,
        "metrics": {
            "source_tokens": source_count, "output_tokens": output_count,
            "source_token_recall": round(recall, 4),
            "ordered_trigram_recall": trigram,
            "output_source_ratio": round(ratio, 4),
        },
        "findings": findings,
    }


def get_alignment_counts(frozen_entries, response_entries):
    """Expected and returned row counts, recorded on an alignment finding so the
    retry policy can tell an overlong response from a truncated one."""
    return {"expected_entries": len(frozen_entries),
            "returned_entries": (len(response_entries)
                                 if isinstance(response_entries, list) else None)}


def coerce_index(value):
    """Return an unambiguous JSON index as int, matching model transport (#623).

    Integral floats and digit strings are accepted where an index is required;
    bools stay bool so callers can reject them explicitly.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdecimal():
            try:
                return int(stripped)
            except ValueError:
                return value
    return value


def index_head_check(frozen_entries, response_entries):
    """Return (ok, reason, ordered) for the immutable-index contract.

    Passes 2 and 3 provide a locally assigned integer ``n`` and accept exactly
    one response for every index. Text is never accepted back from the model.
    Older responses may still include ``head``; it is ignored because requiring
    the model to reproduce an anchor made otherwise-correct attribution fail on
    punctuation and repeated line openings."""
    k = len(frozen_entries)
    if not isinstance(response_entries, list) or len(response_entries) != k:
        got = len(response_entries) if isinstance(response_entries, list) else "non-list"
        return False, f"expected {k} entries, got {got}", None
    by_index = {}
    for item in response_entries:
        if not isinstance(item, dict):
            return False, "entry is not a JSON object", None
        n = coerce_index(item.get("n"))
        if isinstance(n, bool) or not isinstance(n, int) or not (0 <= n < k):
            return False, f"entry has a missing or out-of-range index n={n!r}", None
        if n in by_index:
            return False, f"duplicate index n={n}", None
        by_index[n] = item
    ordered = [by_index[i] for i in range(k)]
    return True, "", ordered


def get_attribution_shift_feedback_report(frozen_entries, response_entries, report):
    """Copy a failed native report, explaining a possible adjacent label shift.

    This is retry wording only. Neither the returned narration label nor an
    apparent speech tag establishes the quote's speaker; acceptance is unchanged.
    """
    result = copy.deepcopy(report)
    if report.get("passed") is not False:
        return result
    aligned, _, _ = index_head_check(frozen_entries, response_entries)
    if not aligned:
        return result
    failures = {(finding.get("code"), finding.get("entry_number"))
                for finding in report.get("findings", [])}
    for index in range(len(frozen_entries) - 1):
        if (frozen_entries[index].get("type") != "SPOKEN"
                or frozen_entries[index + 1].get("type") != "NARRATOR"
                or ("spoken_not_named", index + 1) not in failures
                or ("narrator_renamed", index + 2) not in failures):
            continue
        hint = (f"Possible adjacent-row label displacement: output n={index} labels "
                f"the spoken line; output n={index + 1} labels narration and must "
                f"stay NARRATOR. Re-evaluate who speaks n={index} from the passage "
                f"and put that answer on n={index}. Do not assume the previously "
                "proposed narration label is correct. Keep all other fields "
                "under the existing schema.")
        for finding in result["findings"]:
            if (finding.get("code") == "spoken_not_named"
                    and finding.get("entry_number") == index + 1
                    and hint not in finding["message"]):
                finding["message"] += " " + hint
    return result


_VALIDATION_EXPECTED = {
    "speaker_not_in_source": "an attested character name from the source text",
    "speaker_is_entry_type": "a character name, not the entry type",
    "spoken_not_named": "a character name, not NARRATOR or an empty value",
    "narrator_renamed": "NARRATOR",
    "missing_instruct": "a non-empty delivery instruction",
    "invalid_gap": "one of normal, beat, cut_off, trailing",
    "missing_action": "a non-empty playable verb",
    "missing_delivery": "a non-empty acoustic delivery note",
    "invalid_answers": "null or the index of an earlier entry in this request",
}

# Pass 3 delivery-direction modes (#1258); "off" is the shipped instruct-only contract.
DELIVERY_DIRECTIONS = ("off", "gaps", "directed", "action_only")
GAP_LABELS = ("normal", "beat", "cut_off", "trailing")


# Entry-type tokens the model must never return as a speaker name. NARRATOR is
# absent on purpose: it is both a type and a legitimate speaker.
ENTRY_TYPE_NAMES = frozenset({"SPOKEN", "NARRATION", "NARRATIVE", "DIALOGUE"})

# The roster line shows each character as "EMMA (also: EMMA WOODHOUSE, MISS
# WOODHOUSE)" (attribution_prompt_variants.roster_line). Rule 6 of that prompt
# says answer with the main form; a model that copies the whole entry instead
# hands back a string the prose never contains, is_attested_name rejects it,
# the batch burns its retries and the line ships as UNKNOWN. Measured
# 2026-09-20: the A3B IQ3_XXS adapter did it on 79 of 663 PDNC rows (12%),
# IQ1_M on 52. The head is a name WE wrote, so undoing the echo is exact.
_ROSTER_ALIAS_ECHO = re.compile(r"^(.*\S)\s*\(also:.*\)\s*$", re.DOTALL)


def strip_roster_alias_echo(speaker):
    """The speaker with a copied "(also: ...)" roster tail removed; unchanged
    otherwise. Pure: returns a new string, never rewrites the entry."""
    if not isinstance(speaker, str):
        return speaker
    match = _ROSTER_ALIAS_ECHO.match(speaker)
    return match.group(1) if match else speaker


MIN_NAME_ATTESTATIONS = 2
# Short sources may legitimately write a real name once; they must still
# supply that occurrence rather than admitting every proposed name.
MIN_SOURCE_FOR_ATTESTATION = 5000
NAME_ATTESTATION_ATTESTED = "attested"
NAME_ATTESTATION_UNATTESTED = "unattested"
NAME_ATTESTATION_UNVERIFIABLE = "unverifiable"
# Measured on public-domain Japanese (Aozora: Kokoro, Ningen Shikkaku, Rashomon)
# and Apache-2.0 Chinese (WP reconstructed): T=3 keeps 93.9% ZH / 96.2% JA
# (>=2-char) cast while cutting random 3-char substring hits 1.8x-3.8x vs T=2
# (Kokoro 28.4->15.7%, 1.81x; Ningen 23.9->12.1%, 1.97x; WP full 19.3->8.7%,
# 2.22x; WP 15k 7.6->2.0%, 3.8x; Rashomon 16.3->6.2%, 2.63x).
#
# Uncased names use max(T, min_attestations) at every source length: unlike
# cased names they do not drop to 1 on a short (< MIN_SOURCE_FOR_ATTESTATION)
# source, because one literal occurrence in an unspaced script cannot be told
# from any substring. Consequence: in a short CJK chapter a real name written
# once or twice is "unverifiable" - the output gate accepts it (no retry), but
# the roster never receives it, so a short book whose whole cast is mentioned
# only once or twice keeps an empty roster (same roster outcome as main, which
# admitted no uncased name at all).
UNCASED_MIN_NAME_ATTESTATIONS = 3
_UNSPACED_SCRIPT_RE = re.compile(
    r"[\u3005\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\uff65-\uff9f\U00020000-\U0002ffff"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f\u1780-\u17ff]"
)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05ff]")
_HANGUL_CHAR_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
# Unvocalized proclitic prefixes: Arabic (wa/fa + bi/li/ka) and Hebrew (ve/she + be/le/ke/me/ha).
_ARABIC_PREFIX_RE = re.compile(r"(?:[وف]?[بلك]|[وف])$")
_HEBREW_PREFIX_RE = re.compile(r"(?:[וש]?[בלכמה]|[וש])$")
# Korean honorifics and postpositional particles attached without a space.
_KOREAN_SUFFIX_RE = re.compile(
    r"(?:씨|님|군|양)?"
    r"(?:께서|에게서|에게|한테서|한테|으로부터|로부터|으로|부터|까지|보다|처럼|하고|이랑|마저|조차|라고|이라|라서|여서|이다|였다|[이가은는을를의에도만로와과랑야아께])?"
    r"[은는도만]?"
)
# The source-tag regex shares the dotted title vocabulary with sentence
# splitting. Other identity titles do not permit a period in a source tag.
_OTHER_TITLE_PREFIXES = frozenset({
    "miss", "doctor", "professor", "captain",
    "king", "queen", "prince", "princess", "lord", "lady", "sir", "dame",
    "duke", "duchess", "count", "countess", "baron", "baroness", "father",
    "mother", "brother", "sister", "officer", "sergeant", "general", "colonel",
    "major", "lieutenant", "reverend", "pastor", "bishop", "saint", "the", "his", "her",
})
NAME_TITLE_PREFIXES = DOTTED_TITLE_PREFIXES | _OTHER_TITLE_PREFIXES
# A married-woman title names the wife, not the man whose name follows it:
# "Mrs. John Vale" is Fanny, so the title-stripped "John Vale" must not become
# an identity key for John. These are the married-woman entries of the title
# data above; add a title here when it joins the same convention.
_MARRIED_WOMAN_TITLES = frozenset({"mrs"})
# Prediction words the tag does not carry that name a DIFFERENT person from the
# tag's plain name, so the prefix/suffix identity join must refuse them
# (#2388 gate 5, variant V6):
#   - generational words: junior/jr, senior/sr, ii/iii, elder, minor, young,
#     old, little distinguish a son, an elder or a child from the bare name
#     ("John Vale Junior" is not the father "John Vale"); "master" belongs here
#     too because it names a boy rather than the man;
#   - foreign address titles: frau, madame, mme, señora/senora, signora,
#     doña/dona, mademoiselle/mlle, fräulein/fraulein name a woman the tag's
#     plain name does not identify. Some mark a wife (frau, madame, mme,
#     señora, signora), doña is a respectful title of address, and
#     mademoiselle/fräulein name an unmarried woman; in every case the title is
#     not on the tag. Pre-#2388 refused any longer prediction whose extra word
#     the tag lacked, which is the parity this list restores, and it costs 0
#     measured PDNC rows. A bare tag resolves to the full roster label first,
#     so the common "MLLE ANNE" against "said Anne." shape is saved before
#     this check.
# Accented and unaccented spellings are both listed. The extra words reach
# this set as identity keys, and #2378's accent fold keys doña/dona (also
# fräulein/fraulein and señora/senora) to the plain spelling, so the accented
# entries are redundant here (they no longer name a distinct key) but kept.
# An extra title that only qualifies the SAME person is deliberately absent:
# "MARQIS DE GRIERS" against a "De Griers" tag is measured and must keep
# joining. Keys are compared through _get_title_key (casefold, trailing ".").
_DIFFERENT_PERSON_EXTRA_WORDS = frozenset({
    "junior", "senior", "young", "old", "little",
    "jr", "sr", "ii", "iii", "elder", "minor", "master",
    "frau", "madame", "mme", "señora", "senora", "signora",
    "doña", "dona", "mademoiselle", "mlle", "fräulein", "fraulein",
})


# These words are routinely capitalised by sentence position alone. They may
# still be character names, but need an occurrence outside that position or an
# explicit reporting clause. A supplied cast continues to bypass this gate.
_NON_PERSON_NAME_WORDS = frozenset({
    "a", "an", "the", "he", "she", "it", "they", "we", "you", "i",
    "this", "that", "these", "those",
})
_SENTENCE_OPENING_WORDS = frozenset({
    "and", "but", "or", "however", "still", "yet", "then",
    "therefore", "thus", "meanwhile", "nevertheless", "nonetheless", "otherwise",
})
_NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "hundred", "thousand",
})
_INTERJECTION_NAME = re.compile(r"(?:a+h+|o+h+|u+h+|h+m+|h+a+|w+o+w+)", re.IGNORECASE)


def is_weak_sentence_name(name):
    """Whether sentence-position capitals are ambiguous for this label."""
    words = re.findall(r"[^\W\d_]+|\d+", name.casefold())
    return (not words or
            (len(words) == 1 and
             (words[0] in _SENTENCE_OPENING_WORDS or
              bool(_INTERJECTION_NAME.fullmatch(words[0])))) or
            all(word in _NUMBER_WORDS or word.isdigit() for word in words))


def is_name_context(match, source_text):
    """Distinguish forced capitals from name use for an ambiguous label."""
    prefix = source_text[max(0, match.start() - 120):match.start()].rstrip(' \t\r')
    suffix = source_text[match.end():match.end() + 120]
    # Both 'Still said' and 'said Still' identify a reporting subject, including
    # a name at the start of a paragraph or after a closing dialogue quote.
    if (re.match(rf"\s+(?:[\w’'-]+ly\s+)?{_REPORTING_VERBS}\b", suffix,
                 re.IGNORECASE) or
            re.search(rf"\b{_REPORTING_VERBS}\s*$", prefix, re.IGNORECASE)):
        return True
    return bool(prefix and prefix[-1] not in _SENTENCE_END | _QUOTE_CHARS | {"\n"})


def get_name_attestation_threshold(source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Retain the long-source gate while requiring evidence in short sources."""
    return 1 if len(source_text) < MIN_SOURCE_FOR_ATTESTATION else min_attestations


def _is_word_char(ch):
    return ch.isalnum() or ch == "_" or unicodedata.category(ch) in ("Mn", "Mc")


def _has_cased_letter(text):
    return any(unicodedata.category(ch) in ("Lu", "Ll", "Lt") for ch in text)


def _is_uncased_letter_name(text):
    return (any(unicodedata.category(ch).startswith("L") for ch in text)
            and not _has_cased_letter(text))


def _is_single_letter_uncased_name(text):
    """One letter (combining marks ignored), all uncased: 的, 他, 민, ر."""
    return (_is_uncased_letter_name(text)
            and sum(1 for ch in text
                    if unicodedata.category(ch).startswith("L")) == 1)


def _count_uncased_occurrences(name, source_text, *, flexible_whitespace=False):
    """Count occurrences of an uncased name with the script heuristics.

    KNOWN RESIDUALS, pinned by tests.test_unattested_speakers so that changing
    these heuristics is deliberate:
      - A spaced-script word that begins with a proclitic and CONTAINS a
        candidate name counts as an occurrence: Arabic "مال" in "كمال",
        "تاب" in "كتاب"; Hebrew "בן" in "לבן" (white), "בד" in "כבד" (heavy).
      - The proclitic lookback is two characters, so a three-character chain
        misses a real prefix: "كتاب" in "بالكتاب" (bi-al-...) and "أحمد" in
        "بفأحمد" count 0.
      - The Korean suffix alternation covers common honorifics and particles,
        not every agglutinated ending: "민수" in "민수만의" and "민수라는"
        counts 0.
      - Vocalized Arabic/Hebrew (harakat/niqqud) is not normalised, so those
        spellings count 0.
    """
    pattern = (r"\s+".join(map(re.escape, name.split())) if flexible_whitespace
               else re.escape(name))
    matches = re.finditer(pattern, source_text)
    if _UNSPACED_SCRIPT_RE.search(name):
        return sum(1 for _ in matches)
    arabic = bool(_ARABIC_CHAR_RE.match(name))
    hebrew = bool(_HEBREW_CHAR_RE.match(name))
    hangul = bool(_HANGUL_CHAR_RE.search(name))
    count = 0
    for found in matches:
        start, end = found.start(), found.end()
        if start > 0 and _is_word_char(source_text[start - 1]):
            prefix_re = _ARABIC_PREFIX_RE if arabic else (_HEBREW_PREFIX_RE if hebrew else None)
            prefix = prefix_re.search(source_text[max(0, start - 2):start]) if prefix_re else None
            prefix_start = start - len(prefix.group()) if prefix else -1
            if not prefix or (prefix_start > 0 and _is_word_char(source_text[prefix_start - 1])):
                continue
        if end < len(source_text) and _is_word_char(source_text[end]):
            if not hangul:
                continue
            tail = _KOREAN_SUFFIX_RE.match(source_text, end)
            tail_end = tail.end() if tail else end
            if tail_end == end or (tail_end < len(source_text) and _is_word_char(source_text[tail_end])):
                continue
        count += 1
    return count


def get_uncased_name_attestation_verdict(name, source_text, min_attestations,
                                         *, flexible_whitespace=False):
    """Assess normalized uncased names, or return None for other names.

    Narrator admission allows runs of whitespace between name parts to match.
    This leaves the roster and Pass 2 matchers on literal spacing.
    """
    if not _is_uncased_letter_name(name):
        return None
    count = _count_uncased_occurrences(
        name, source_text, flexible_whitespace=flexible_whitespace)
    if not count:
        return NAME_ATTESTATION_UNATTESTED
    if _is_single_letter_uncased_name(name):
        return NAME_ATTESTATION_UNVERIFIABLE
    threshold = max(UNCASED_MIN_NAME_ATTESTATIONS, min_attestations)
    return (NAME_ATTESTATION_ATTESTED if count >= threshold
            else NAME_ATTESTATION_UNVERIFIABLE)


def get_name_attestation_verdict(name, source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Three-way attestation verdict: ``attested``, ``unattested``, or ``unverifiable``.

    Names containing any cased letter (including Latin+CJK mixed names) or no
    letters at all keep the capital-ratio rule and return only ``attested`` or
    ``unattested``. Names whose letters are all uncased (Japanese, Chinese,
    Korean, Arabic, Hebrew, Devanagari, ...) cannot be judged by case: 0 exact
    occurrences is ``unattested`` (rejected), >= threshold is ``attested``
    (accepted and roster-eligible), and in between is ``unverifiable`` (not
    rejected as invented by the output gate, not admitted to the roster).

    A one-letter uncased name is NEVER ``attested`` by occurrence count: it is
    ``unattested`` at 0 and ``unverifiable`` above that. Any plausible character
    recurs far past the threshold in a real book (79.9% of the distinct Han
    characters in a full Chinese novel reach 3, and 的/他 reached 196/113), so
    counting cannot separate a real one-character name from a particle. The
    output gate accepts ``unverifiable`` and the roster refuses it; a supplied
    cast bypasses both gates at the caller (``known_names`` / roster seed), so a
    cast one-character name still ships.

    The single implementation for both gates (output validation and roster
    admission) and for ``is_attested_name``.
    """
    if not source_text or not name:
        return NAME_ATTESTATION_ATTESTED
    # A soft hyphen or word joiner is invisible inside a word (#2316): the
    # model's "SONYA" and the book's "Son<SHY>ya" are the same attestation, and
    # a name that came back from the model carrying one is the same name.
    name = remove_silent_word_characters(name)
    source_text = remove_silent_word_characters(source_text)
    if not name:
        # A non-empty name made only of invisible characters cannot be attested
        # (#2316). Without this it skipped every check and could be stored as a
        # SPOKEN speaker that folded to "". An actually empty name stays a no-op.
        return NAME_ATTESTATION_UNATTESTED
    uncased_verdict = get_uncased_name_attestation_verdict(
        name, source_text, min_attestations)
    if uncased_verdict is not None:
        return uncased_verdict
    # Reporting verbs after a pronoun ("He said") are not personal-name
    # evidence. Explicit cast names are handled by the caller before this gate.
    if name.casefold().strip(".?!…") in _NON_PERSON_NAME_WORDS:
        return NAME_ATTESTATION_UNATTESTED
    min_attestations = get_name_attestation_threshold(source_text, min_attestations)
    # Match case-insensitively and judge by the first letter, because str.title()
    # capitalises after every non-letter: "BRI-CHAN".title() is "Bri-Chan" but
    # the book writes "Bri-chan". That spelling mismatch rejected three real
    # local_series_0103 characters - Bri-chan (55 mentions), Zodiac-kun, Barbara-sensei -
    # as inventions, which is every honorific-suffixed name in a translated work.
    occurrences = list(re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)",
                                   source_text, re.IGNORECASE))
    capitalized = sum(1 for found in occurrences if found.group()[:1].isupper())
    lowercase = len(occurrences) - capitalized
    if is_weak_sentence_name(name):
        capitalized = sum(1 for found in occurrences
                          if found.group()[:1].isupper() and
                          is_name_context(found, source_text))
        # Do not let the full-name fallback turn a countdown into a person.
        return (NAME_ATTESTATION_ATTESTED
                if capitalized >= min_attestations and capitalized > lowercase * 2
                else NAME_ATTESTATION_UNATTESTED)
    if capitalized >= min_attestations and capitalized > lowercase * 2:
        return NAME_ATTESTATION_ATTESTED
    # A full name the book writes once - "Ian Fairytale" at his introduction,
    # "Ian" on every later page - is that character, not an invention (#622:
    # IAN FAIRYTALE was rejected while IAN passed). The full form must be in
    # the text and the first personal component must clear the gate on its own;
    # a shared title or role cannot supply that evidence. An invented
    # pairing of a real first name (IAN HUMPHREY) or a common word (FUTURE ME)
    # still fails.
    words = name.split()
    if len(words) > 1 and capitalized >= 1:
        # One title-stripping helper (Rule 15), shared with the tag checks.
        words = _get_speaker_title_and_words(name)[1]
        if words and _has_cased_letter(words[0]):
            return get_name_attestation_verdict(words[0], source_text, min_attestations)
    return NAME_ATTESTATION_UNATTESTED


def is_attested_name(name, source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Whether a speaker name is written as a name in the source."""
    return (get_name_attestation_verdict(name, source_text, min_attestations)
            == NAME_ATTESTATION_ATTESTED)


_SILENT_IN_WORD = "".join(SILENT_WORD_CHARACTERS)
_TAG_WORD = r"[^\W\d_][\w’'" + _SILENT_IN_WORD + r"-]*"
# A period-terminated title is part of the name, not the whole name (#2386):
# _TAG_WORD cannot cross the period, so "said Mr. Vale." used to stop at
# "Mr" and the direct tag was rejected as a bare title. The alternation is
# derived from DOTTED_TITLE_PREFIXES, the same intentional vocabulary that
# NAME_TITLE_PREFIXES reads, so an out-of-vocabulary abbreviation keeps main's
# abstention instead of becoming evidence for a different character.
_TAG_DOTTED_TITLE = (r"(?:" + "|".join(sorted(DOTTED_TITLE_PREFIXES)) + r")\.")
_DOTTED_TITLE_START = re.compile(rf"^{_TAG_DOTTED_TITLE}[ \t]", re.IGNORECASE)
_TAG_NAME = (rf"(?:{_TAG_DOTTED_TITLE}[ \t]+)?"
            rf"{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,3}}?")
_TAG_ADVERB = r"(?-i:[a-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)"
_TAG_OBJECT_PRONOUNS = frozenset({
    "him", "her", "them", "me", "us", "you", "himself", "herself",
})
# One source for the object-pronoun alternation (Rule 15).
_TAG_OBJECT = (rf"(?:(?-i:{'|'.join(sorted(_TAG_OBJECT_PRONOUNS))})"
               rf"|{_TAG_NAME})")
# Dedicated verb list for the speech-tag check (#2332): do not widen
# _REPORTING_VERBS, which drives quote recovery, lexical quotes and weak-name
# attestation context.
_SOURCE_TAG_VERBS = (
    r"(?:murmured|murmurs|whispered|whispers|said|says|replied|replies|"
    r"answered|answers|asked|asks|cried|cries|shouted|shouts|exclaimed|exclaims|"
    r"called|calls|muttered|mutters|added|adds|continued|continues|"
    r"observed|observes|remarked|remarks|rejoined|rejoins|"
    r"returned|returns|retorted|retorts|repeated|repeats|resumed|resumes|"
    r"interrupted|interrupts|inquired|inquires|enquired|enquires|"
    r"protested|protests|declared|declares|insisted|insists|"
    r"demanded|demands|explained|explains|faltered|falters|"
    r"stammered|stammers|responded|responds|urged|urges|pleaded|pleads|begged|begs)"
)
_SOURCE_SPEECH_TAG = re.compile(
    rf"^[ \t]*(?:[,;][ \t]*)?(?:"
    rf"(?P<before>{_TAG_NAME})(?:[ \t]+(?P<adv_before>{_TAG_ADVERB}))?[ \t]+"
    rf"(?:{_SOURCE_TAG_VERBS}(?:[ \t]+(?P<adv_after>{_TAG_ADVERB}))?(?:[ \t]+to[ \t]+(?P<obj_b>{_TAG_OBJECT}))?|"
    rf"(?:told|tells)[ \t]+(?P<obj_t>{_TAG_OBJECT})(?:[ \t]+(?P<adv_after_t>{_TAG_ADVERB}))?)|"
    rf"{_SOURCE_TAG_VERBS}[ \t]+(?P<after>{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB})?(?:[ \t]+to[ \t]+(?P<obj_a>{_TAG_OBJECT}))?)"
    r"(?=[ \t]*[,.!?:;])", re.IGNORECASE)
_TAG_QUOTE_PAIRS = frozenset(_PAIRED)
# Openers the next-quote guard recognises after a subject-first tag. ‘ is not
# a PAIRED convention (’ is also the apostrophe), but Gutenberg texts use it
# for the next quotation.
_TAG_NEXT_QUOTE_OPENERS = frozenset(QUOTE_MARKS) | {"‘"}
# ONE reading of a line break for every guard that folds hard wraps: a single
# break is CRLF, a lone CR or LF, and CRLF is one break, not CR + LF. A
# paragraph break is two line breaks with only horizontal whitespace between.
# dialogue_spans.BLANK_LINE cannot express this: its alternation backtracks a
# CRLF into CR + LF, so it reads a bare hard wrap as a paragraph break. Its
# other callers (paragraph detection for quote spans) keep that reading, so the
# continuation guards use this shared definition instead (#2391 r7 BLOCKER 1,
# NIT 2). `\r(?!\n)` blocks the backtrack that would split CRLF.
_LINE_BREAK = r"(?:\r\n|\r(?!\n)|\n)"
_PARAGRAPH_BREAK = re.compile(rf"{_LINE_BREAK}[ \t]*{_LINE_BREAK}")
# Gutenberg texts are hard-wrapped, so the tag's comma and the next quotation
# can be separated by one line break or by one blank line (#2388 gate 3).
_TAG_NEXT_QUOTE_WRAP = re.compile(
    rf"[ \t]*(?:{_LINE_BREAK}[ \t]*){{1,2}}")


def _get_title_key(word):
    """One title-token normalizer, shared by tag-name rejection and stripping."""
    return word.casefold().rstrip(".")


def _is_valid_tag_name(value):
    return bool(
        value
        and value.casefold() not in _NON_PERSON_NAME_WORDS
        and _get_title_key(value) not in NAME_TITLE_PREFIXES
        and not any(word.casefold().endswith(("'s", "’s", "'", "’"))
                    for word in value.split())
        and all(word[:1].isupper() for word in value.split())
    )


def _resolve_alias_canonical(name, aliases, alias_index=None, known_names=()):
    """Follow speaker_aliases with the shared main-key-first resolution order.

    Every hop asks the one ordered index (`get_alias_resolution_index`) over the
    registry's sources AND targets plus every `known_names` label (cast
    canonicals and aliases, roster labels). Main's pre-#2378 key answers first;
    the folded key is a fallback only, so a name main's key finds anywhere in
    that set stops there (#2464 r6 B1/B2). A legacy chain main resolved to its
    last target (`{"JOSE": "JOSÉ", "JOSÉ": "BOB"}`) therefore still ends at
    `BOB`, while `{"JOSÉ": "ANNA"}` no longer pulls the cast canonical `JOSE`
    into `ANNA`. Cycle detection is main's: a main key that comes round again
    stops the walk, so the helper answers exactly as main even on a
    graph-refused registry (#2464 rev5 N3).
    """
    if not aliases or not name:
        return name
    from speaker_identity import (get_alias_resolution_index,
                                  get_main_speaker_identity_key)
    index = (get_alias_resolution_index(aliases, known_names)
             if alias_index is None else alias_index)
    current, seen = name, set()
    while current:
        key = get_main_speaker_identity_key(current)
        if not key or key in seen:
            break
        seen.add(key)
        matched = index.get_next_source(current)
        if matched is None:
            break
        current = aliases[matched]
    return current


def _get_speaker_title_and_words(label):
    """Split a label into its leading titles and the remaining words."""
    words = remove_silent_word_characters(str(label or "")).split()
    titles = []
    while words and _get_title_key(words[0]) in NAME_TITLE_PREFIXES:
        titles.append(_get_title_key(words[0]))
        words = words[1:]
    return titles, words


def _is_dotted_title_name(name):
    """True when a source tag name starts with a period-terminated title."""
    return bool(_DOTTED_TITLE_START.match(name or ""))


def _resolve_dotted_tag_speaker(name, labels, folded_titled_candidates, aliases, alias_index):
    """Resolve a dotted tag after the caller has checked its titled spelling.

    With the title removed, prefer the same spelling before trying the accent
    fold. A compatible folded titled match outranks a folded bare match.
    The tag's title must agree with any title on the canonical alias target.
    Title-stripped matches also check the original label's title and require
    the whole personal name. Source attestation alone cannot establish a
    dotted title (``Mr. Then``).
    """
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key)
    titles, words = _get_speaker_title_and_words(name)
    if not titles or not words:
        return None
    personal_name = " ".join(words)
    personal_key = get_main_speaker_identity_key(personal_name)
    if not personal_key:
        return None
    folded_key = get_speaker_identity_key(personal_name)
    exact_matches, folded_matches = set(), set()
    for label in labels:
        label_titles, label_words = _get_speaker_title_and_words(label)
        label_name = " ".join(label_words)
        if get_main_speaker_identity_key(label_name) == personal_key:
            matches = exact_matches
        elif get_speaker_identity_key(label_name) == folded_key:
            matches = folded_matches
        else:
            continue
        canonical = _resolve_alias_canonical(label, aliases, alias_index)
        canonical_titles, _ = _get_speaker_title_and_words(canonical)
        if any(candidate_titles and candidate_titles != titles
               for candidate_titles in (label_titles, canonical_titles)):
            continue
        # "Mrs. John Vale" names the wife; a titleless full name (JOHN VALE)
        # is the husband. Only a single bare surname may stand for the wife
        # when the roster does not hold a titled identity.
        if (_MARRIED_WOMAN_TITLES.intersection(titles)
                and len(words) > 1 and not label_titles):
            continue
        matches.add(canonical)
    candidates = exact_matches
    if not candidates:
        candidates = set()
        for canonical in folded_titled_candidates:
            canonical_titles, _ = _get_speaker_title_and_words(canonical)
            if not canonical_titles or canonical_titles == titles:
                candidates.add(canonical)
        candidates = candidates or folded_matches
    return next(iter(candidates)) if len(candidates) == 1 else None


def _is_same_tag_identity(speaker, expected, established_pool):
    """True when speaker and expected are compatible forms of the same character.

    Distinct established roster labels with different personal words (e.g.
    MARY MUSGROVE vs MRS MUSGROVE) and labels with conflicting titles (MR. vs
    MRS.) still contradict, as does a prediction whose extra word is a
    generational marker or a foreign address title (JOHN VALE JUNIOR, FRAU
    JOHN VALE) against the tag's plain name.

    A fold-only match does not override exact evidence: when the roster (with
    the alias targets) establishes BOTH labels as different characters, the
    source named one of them and the other is a contradiction, even though the
    accent fold would join their keys (#2464 A2). The fold remains a fallback
    for a spelling the roster does not establish, which is why both the
    single-label lookup and the per-word comparison ask the established pool
    before they can accept the pair.
    """
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key, resolve_speaker_label)
    resolved_speaker = resolve_speaker_label(speaker, established_pool)
    resolved_expected = resolve_speaker_label(expected, established_pool)
    distinct_established = (resolved_speaker is not None and resolved_expected is not None
                            and resolved_speaker != resolved_expected)
    if (distinct_established and get_speaker_identity_key(speaker)
            == get_speaker_identity_key(expected)):
        return False
    if resolve_speaker_label(speaker, [expected]):
        return True
    sp_titles, sp_raw_words = _get_speaker_title_and_words(speaker)
    exp_titles, exp_raw_words = _get_speaker_title_and_words(expected)
    sp_words = [key for key in (get_speaker_identity_key(word)
                                for word in sp_raw_words) if key]
    exp_words = [key for key in (get_speaker_identity_key(word)
                                 for word in exp_raw_words) if key]
    if not sp_words or not exp_words:
        return False
    if sp_titles and exp_titles and sp_titles != exp_titles:
        return False
    if sp_words == exp_words:
        if distinct_established:
            main_speaker_words = list(filter(None, map(get_main_speaker_identity_key,
                                                       sp_raw_words)))
            main_expected_words = list(filter(None, map(get_main_speaker_identity_key,
                                                         exp_raw_words)))
            if main_speaker_words != main_expected_words:
                return False
        # "Mrs. John Vale" is the wife, not the man named after the title. When
        # only one side carries a married-woman title, the same personal words
        # do not make the two labels the same character (#2388 gate 2).
        sp_married = bool(_MARRIED_WOMAN_TITLES.intersection(sp_titles))
        exp_married = bool(_MARRIED_WOMAN_TITLES.intersection(exp_titles))
        return sp_married == exp_married
    if resolved_expected is not None:
        return False
    if (exp_titles and len(exp_words) == 1 and not sp_titles
            and len(sp_words) == 1):
        # A title plus a bare surname cannot name a predicted bare first name:
        # the surname may belong to any character of that family. Abstain
        # rather than call the two different characters (#2388).
        return True
    if len(exp_words) > len(sp_words):
        # exp_words are the tag's personal words and sp_words the prediction's
        # (validate_attribution passes the predicted label first). A tag that
        # carries MORE name words than the prediction is a different or more
        # specific label - a wife's foreign title ("Frau John Vale"), a
        # generational word ("John Vale Junior", "Young John Vale") or a
        # first name plus surname against a bare first name - not the same
        # identity (#2388 gate 3). The shorter-tag join below still lets an
        # unestablished "Miss Vale" label join a predicted "LUCY VALE".
        return False
    extra_words = [word for word in sp_words
                   if word not in exp_words
                   # "Sister" is the spelled-out form of the prediction's
                   # "Sr." abbreviation, so a tag that strips it as a title
                   # still carries the word (#2406 L1). The check sees only
                   # the stripped title, so a capitalised sibling tag
                   # ("His Sister Mary") carries it too; current main joined
                   # that shape as well, so the carry changes nothing there.
                   and not (_get_title_key(word) == "sr"
                            and "sister" in exp_titles)]
    if any(_get_title_key(word) in _DIFFERENT_PERSON_EXTRA_WORDS
           for word in extra_words):
        # The prediction carries a word the tag's name does not. A generational
        # word ("JOHN VALE JUNIOR", "YOUNG JOHN VALE") or a foreign address
        # title ("FRAU JOHN VALE") names a different person from the tag's
        # plain name; the shorter-tag join below would otherwise accept it as
        # a suffix/prefix match (#2388 gate 5, variant V6). An extra honorific
        # ("MARQIS DE GRIERS" vs "De Griers") is not listed and keeps joining.
        return False
    short, full = ((exp_words, sp_words) if len(exp_words) <= len(sp_words)
                   else (sp_words, exp_words))
    return full[:len(short)] == short or full[-len(short):] == short


# Quotation continuations (#2333). A quotation that follows a bare speech tag
# in the same paragraph ("Go," Nita said. "Now.") inherits that tag's speaker
# only when the quotation carries no tag of its own. The continuation matcher
# is a BARE tag: one clause, anchored, with no object or second name. It is
# built from the same verb/adverb/name vocabulary as the direct speech-tag
# check (#2388), with the direct rule's `to <name>` / `told <name>` object form
# deliberately absent (a bare tag has no object). Only the evidence role
# differs.
_CONTINUATION_TAG_CORE = (
    rf"^[ \t]*(?:[,;][ \t]*)?(?:"
    rf"(?P<before>{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB}[ \t]+(?P<verb_a>{_SOURCE_TAG_VERBS})|"
    rf"[ \t]+(?P<verb_b>{_SOURCE_TAG_VERBS})(?:[ \t]+{_TAG_ADVERB})?)|"
    rf"(?P<verb_c>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>{_TAG_NAME})(?:[ \t]+{_TAG_ADVERB})?)"
)
_BARE_CONTINUATION_TAG = re.compile(
    _CONTINUATION_TAG_CORE + r"[ \t]*[,.!?:;][ \t]*$", re.IGNORECASE)
# Clause-shaped tags use reporting verbs the direct tag rule deliberately does
# not carry (began, went on, cut in, put in). This list is used ONLY to decide
# that a quotation carries its own tag and must abstain; it never creates
# evidence. The evidence verb list stays _SOURCE_TAG_VERBS (#2388, Rule 15).
# added/adds/continued/continues repeat that list on purpose: the direct rule's
# adverb slot accepts only a lowercase -ly adverb, so a non-ly adverb after one
# of them ("she added afterwards,") is not a direct tag and this clause form is
# what keeps the quotation from inheriting A's speaker.
_CONTINUATION_OWN_TAG_VERBS = (
    r"(?:began|begun|starts?|started|went on|goes on|going on|"
    r"cut in|cuts in|broke in|breaks in|broke off|breaks off|"
    r"carried on|carries on|added|adds|continued|continues|"
    r"put in|puts in)"
)
_CONTINUATION_TAG_PRONOUNS = frozenset({
    "he", "she", "they", "it", "we", "you", "i",
})
_CONTINUATION_TAG_PRONOUN_ALT = "|".join(sorted(_CONTINUATION_TAG_PRONOUNS))
# A clause subject is a named/articled subject: a capitalised name ("Kit") or
# a determiner/possessive plus up to three words ("the man", "his mother",
# "the old man"). _TAG_NAME already caps the subject at four words. A bare
# lowercase non-determiner ("somebody") does not count, so the guard is not
# simply "any subject".
_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS = frozenset({
    "the", "a", "an", "his", "her", "their", "my", "your", "our", "its",
})
# A bare reply after a question is very often the other speaker, so a
# continuation that follows a question abstains instead of inheriting.
_CONTINUATION_QUESTION_VERBS = frozenset({
    "asked", "asks", "inquired", "inquires", "enquired", "enquires",
    "demanded", "demands",
})
# The same four-word subject cap as _TAG_NAME, then a clause verb. The dash
# introducer belongs here: "No"-Kit began. is still the quotation's own tag.
# A comma- or dash-delimited interjection of up to twelve words may sit between
# subject and verb ("Kit, however, said.", "Kit — smiling — said.", "Kit, who
# had been silent for a long while now, said."), and a parenthetical may too
# ("Kit (smiling) said."); the verb there may be a clause verb or one the direct
# rule already carries.
_CONTINUATION_CLAUSE_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|{_CONTINUATION_OWN_TAG_VERBS})"
)
# An interjection is bracketed by a comma or a dash on each side.
_CONTINUATION_CLAUSE_BREAK = (
    r"[ \t]*(?:,[ \t]*|[\u2014\u2013][ \t]*|-[ \t]+)"
)
_CONTINUATION_OWN_TAG_CLAUSE = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:(?P<pronoun>{_CONTINUATION_TAG_PRONOUN_ALT})|(?P<subject>{_TAG_NAME}))"
    rf"(?:[ \t]+(?:{_CONTINUATION_OWN_TAG_VERBS})\b"
    rf"|{_CONTINUATION_CLAUSE_BREAK}(?P<interject>{_TAG_WORD}"
    rf"(?:[ \t]+{_TAG_WORD}){{0,11}}){_CONTINUATION_CLAUSE_BREAK}"
    rf"(?:{_CONTINUATION_CLAUSE_VERBS})\b"
    rf"|[ \t]*\([^)\n]{{1,40}}\)[ \t]*(?:{_CONTINUATION_CLAUSE_VERBS})\b)",
    re.IGNORECASE)
# Verb-first clause tags are the same own-tag shape inverted ("began Kit.",
# "put in Kit."). A direct reporting verb in that position is already the
# direct rule's verb-first form, so only the clause verbs are needed here.
_CONTINUATION_OWN_TAG_INVERTED = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:{_CONTINUATION_OWN_TAG_VERBS})[ \t]+(?P<subject>{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB})?(?=[ \t]*[,.!?:;])", re.IGNORECASE)
# A lowercase reporting verb the lists do not carry, followed immediately by
# a capitalised name, is the same inverted own-tag shape ("interposed Kit.",
# "came Kit's reply.", "was Kit's answer."). The first word must start
# lowercase and the next word must start uppercase, so a lowercase non-name
# clause ("somebody began.", "she added afterwards,") and a participle that
# names a character later ("fixing her eyes upon Elinor,") stay continuations.
_CONTINUATION_OWN_TAG_VERB_FIRST = re.compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    r"(?-i:[a-z])[^\W\d_]*[ \t]+"
    r"(?P<subject>(?-i:[A-Z])[\w’'-]*)"
    r"(?:[ \t]+[\w’'-]+(?:[ \t]+[\w’'-]+){0,2})?"
    r"(?=[ \t]*[,.!?:;])")
# A period inside a title abbreviation ("Mrs. Bennet said.", "Col. Brandon
# said.") is a character _TAG_WORD cannot cross, so the continuation guards
# would miss the quotation's own tag or beat. This is a shape, not a second
# title list (Rule 15): any capitalised word of up to six letters followed by
# a period and a word that can follow a title has the period dropped before
# matching. The coordinated form is included ("Mr. and Mrs. Bennet said."),
# where the word after the first title is lowercase "and" (or "&") rather than
# the next capitalised name (#2391 r6 BLOCKER 2: stripping only before a
# capitalised word was how r4 lost the gate-2 fix). The flattened text is only
# tested; it never becomes evidence, and the direct read does not use it.
# Out-of-vocabulary titles ("Col.", "M.", "Messrs.") therefore work without
# extending #2388's NAME_TITLE_PREFIXES. A coordinated title may spell its
# conjunction as "&" ("Mr. & Mrs. Bennet said."); the guard shapes read words,
# so "&" is normalised to "and" before matching (#2391 r7 LOW 2).
_CONTINUATION_AMPERSAND = re.compile(r"[ \t]+&[ \t]+")
_CONTINUATION_DOTTED_ABBREVIATION = re.compile(
    r"\b(?P<title>[A-Z][a-z]{0,5})\.(?=[ \t]+(?:[A-Z]|and\b))")
# A tag attached by a dash directly after the closing mark is the quotation's
# own tag for the continuation guard. It must NOT become direct-tag evidence:
# #2388 disclosed the em-dash gap and this PR leaves it in place.
_DASH_TAG_INTRODUCER = re.compile(r"^[ \t]*[\u2014\u2013-][ \t]*")
# Gutenberg prose is hard-wrapped: one line break inside a paragraph is only a
# space, and a paragraph break ends the paragraph. The continuation guards read
# a whole paragraph with its single line breaks folded, so a wrapped paragraph
# behaves exactly like the same text on one line (#2391 r5), however the source
# spells the break: CRLF, a lone CR or LF (#2391 r7 BLOCKER 1). When the next
# quotation starts its own line the line break is a new turn, not a
# continuation of the tag before it (#2391 r6 BLOCKER 1).
_CONTINUATION_LINE_WRAP = re.compile(rf"[ \t]*{_LINE_BREAK}[ \t]*")
_CONTINUATION_TRAILING_LINE_BREAK = re.compile(rf"{_LINE_BREAK}[ \t]*$")
# A beat's pre-subject adverb is sentence-initial, so its first letter may be
# uppercase ("Slowly, Kit shook his head."); _TAG_ADVERB is lowercase-only.
_CONTINUATION_BEAT_ADVERB = (
    r"(?-i:[A-Za-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)")
# A coordinated adverb phrase before the subject is still the beat's adverb
# slot, not its subject: "Slowly and carefully, Kit shook his head." and
# "Slowly, carefully, Kit shook his head." (#2391 r7 LOW 1).
_CONTINUATION_BEAT_ADVERB_PHRASE = (
    rf"{_CONTINUATION_BEAT_ADVERB}"
    rf"(?:[ \t]+and[ \t]+{_CONTINUATION_BEAT_ADVERB}"
    rf"|[ \t]*,[ \t]*{_CONTINUATION_BEAT_ADVERB})?")
# A sentence opener can repeat, and a repeat word can follow it: "Then again
# Kit laughed.", "And then Kit laughed.". Neither word is the beat's subject.
_CONTINUATION_BEAT_REPEAT_ALT = "again|once|twice|too|also"
# A determiner phrase longer than _TAG_NAME's four-word cap ("the stranger in
# the cloak", "the old man by the door") is still the quotation's own tag. This
# shape is abstain-only: it never becomes evidence and the direct read does not
# use it (NIT 1, #2391 r5). The word cap stays bounded so it cannot run on into
# the next sentence; it covers a subject of up to twelve words, beyond the eight
# the earlier r5 cap allowed (#2391 r6 LOW 3).
_CONTINUATION_SUBJECT_DETERMINER = (
    rf"(?:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})")
_CONTINUATION_LONG_SUBJECT = (
    rf"{_CONTINUATION_SUBJECT_DETERMINER}(?:[ \t]+{_TAG_WORD}){{1,11}}")
_CONTINUATION_OWN_TAG_LONG_SUBJECT = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?:"
    rf"(?P<subject>{_CONTINUATION_LONG_SUBJECT})[ \t]+{_SOURCE_TAG_VERBS}\b"
    rf"|{_SOURCE_TAG_VERBS}[ \t]+(?P<subject_after>{_CONTINUATION_LONG_SUBJECT}))"
    rf"(?=[ \t]*[,.!?:;])", re.IGNORECASE)

# The uncertain single-quote gate only needs evidence of a reporting clause.
# Extending this list cannot turn an action beat into a speaker identity tag.
_LATER_SPEECH_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|{_CONTINUATION_OWN_TAG_VERBS}|"
    r"say|laugh(?:ed|s)|sigh(?:ed|s)|snap(?:ped|s)|"
    r"yell(?:ed|s)|scream(?:ed|s)|hiss(?:ed|es)|growl(?:ed|s)|"
    r"agree[ds]|warn(?:ed|s)|suggest(?:ed|s)|"
    r"admit(?:ted|s)|mumble[ds]|breathe[ds]|announce[ds]|promise[ds]|"
    r"order(?:ed|s)|command(?:ed|s)|confess(?:ed|es)|note[ds]|comment(?:ed|s)|"
    r"quip(?:ped|s)|joke[ds]|tease[ds]|offer(?:ed|s)|wonder(?:ed|s)|muse[ds]|"
    r"reflect(?:ed|s)|recall(?:ed|s)|remember(?:ed|s)|decide[ds]|conclude[ds]|"
    r"lie[ds]|threaten(?:ed|s)|reassure[ds]|correct(?:ed|s)|persist(?:ed|s)|"
    r"press(?:ed|es)|quer(?:ied|ies)|snarl(?:ed|s)|chuckle[ds]|giggle[ds]|"
    r"sob(?:bed|s)|wept|weeps|groan(?:ed|s)|moan(?:ed|s)|grunt(?:ed|s)|"
    r"bark(?:ed|s)|disagree[ds])"
)
_LATER_AMBIGUOUS_TAG_VERBS = frozenset({
    "added", "adds", "continued", "continues", "returned", "returns",
    "resumed", "resumes", "began", "begun", "started", "starts",
    "repeated", "repeats", "recalled", "recalls", "remembered", "remembers",
})
_LATER_TAG_PERSON = (
    rf"(?:{_CONTINUATION_TAG_PRONOUN_ALT}|"
    rf"(?-i:(?=[A-ZÀ-ÖØ-Þ]){_TAG_WORD}(?:[ \t]+(?=[A-ZÀ-ÖØ-Þ]){_TAG_WORD}){{0,3}}))"
)
_LATER_TAG_SUBJECT = rf"(?:{_LATER_TAG_PERSON}|{_CONTINUATION_LONG_SUBJECT})"
_LATER_SUFFIX_SUBJECT = (
    rf"(?:{_LATER_TAG_SUBJECT}|(?:both|all|each)(?:[ \t]+{_TAG_WORD}){{1,5}})")
_LATER_HORIZONTAL_SPACE = re.compile(r"[^\S\r\n\u2028\u2029]")
_LATER_NON_ASCII_INITIAL = re.compile(r"(?<!\w)[^\W\d_a-zA-Z]")
_LATER_REPORTING_WRAP = re.compile(rf"[ \t]*{SOURCE_LINE_BREAK}[ \t]*")
_LATER_TAG_CLAUSE_BREAK = re.compile(r"[。！？][ \t]*|[.!?…][ \t]+")
_LATER_TERMINAL_MARKS = re.compile(r"[.!?…。！？]+\Z")
_REPORTING_SEPARATORS = frozenset(",;:–—")
_LATER_REPORTING_PUNCTUATION = str.maketrans("，：；", ",:;")
_LATER_NUMBERED_ADDRESS = re.compile(r"\b(apt|bldg|rm|ste)\.(?=[ \t]+\d)", re.IGNORECASE)
_LATER_NAME_CONTEXT = re.compile(
    r"\b(?:named(?:[ \t]+[\w’'-]+){1,4}?|painting|sculpture|robot|novel|film|play|book|flashed)"
    r"[ \t]+", re.IGNORECASE)
_LATER_QUESTION_OPENER = re.compile(
    r"^[ \t]*(?:(?:am|is|are|was|were|do|does|did|have|has|had|can|could|will|would|"
    r"shall|should|may|might|must)(?:n['’]t)?|why|who|whom|whose|what|which|when|where|how)\b",
    re.IGNORECASE)
_LATER_EMBEDDED_PREDICATE_TAG = re.compile(
    r"^[ \t]*(?:(?P<copula>is|was|were)[ \t]+"
    r"(?:the|an?|my|your|his|her|its|our|their)[ \t]+(?:[a-z]+[ \t]+){0,3}"
    r"(?:showing|title|play|film|name|password|hit)\b"
    r"(?:[ \t]+(?:at|in|on|during|for)[ \t]+[^,.!?;。！？]+)?"
    r"|will[ \t]+be[ \t]+[^,.!?;。！？]+),[ \t]+"
    r"(?(copula)(?P=copula)(?:n['’]t)?|(?:will|won['’]t))[ \t]+it(?:[ \t]+not)?[ \t]*[!?！？]+\Z",
    re.IGNORECASE)
_LATER_REPORTED_TAG_QUESTION = re.compile(
    r",[ \t]+(?:did|does|do)"
    r"(?:n['’]t)?[ \t]+(?:i|you|he|she|it|we|they)(?:[ \t]+not)?[ \t]*[!?！？]+\Z",
    re.IGNORECASE)
_LATER_CONJUNCTION = r"(?:and|but|or|then)\b"
_LATER_INDEFINITE_SUBJECT = re.compile(
    r"(?:some|any|no|every)(?:one|body)|(?:nothing|something|anything|everything)", re.IGNORECASE)
_LATER_NON_NOMINAL_POSSESSORS = frozenset({"us", "his", "hers", "its", "ours", "theirs", "yours"})
_LATER_DETERMINED_PLURAL_POSSESSOR = re.compile(
    r"\b(?:the|these|those|my|your|his|her|our|their|all|both|many|several|few|"
    r"two|three|four|five|six|seven|eight|nine|ten|\d+)[ ]+(?:\w+[ ]+){0,4}[^\W\d_]+s\Z")
# A completed call and a reference to somebody's work can end at the same
# mark. Use the governing verb before accepting the capitalized continuation.
_LATER_ADDRESSED_GROUP = re.compile(
    r"\b(?:call(?:ed|s)?(?: up)?|summon(?:ed|s)?|phon(?:ed|es?)|contact(?:ed|s)?) \Z")
_LATER_ADDRESS_COMMAND = re.compile(
    r"^(?:please[ \t]+)?(?:put|place|leave|bring|take|give|keep|hand|show|"
    r"hold|move|turn|close|open|drop|raise|lower)[ \t]+(?:your|the|this|that|those|these)\b",
    re.IGNORECASE)
_LATER_MOTION_COMMAND = re.compile(
    r"(?:please )?(?:walk|run|go|leave|come|stay|wait|stop|move)"
    r" (?:now|here|there|back|away|inside|outside|ahead|quietly)")
_LATER_PERCEIVED_GROUP = re.compile(r"\b(?:saw|see(?:s)?) \Z")
_LATER_WEAK_WORK_REFERENCE = re.compile(r"\b(?:saw|see(?:s)?|show(?:ed|s)?) \Z")
_LATER_EXPLICIT_COMMAND_CONTEXT = re.compile(
    r"(?:(?:i|we|she|he|they) (?:gave|issued|read) (?:them |the owners )?"
    r"(?:the following (?:order|command|instructions)|(?:an?|the) (?:order|command) aloud)(?: aloud)?"
    r"|(?:i|we|she|he|they) (?:wanted|needed) (?:them|the owners) to do exactly that"
    r"|(?:they|the owners) (?:were waiting for (?:my|the) instructions"
    r"|(?:have|had) never owned (?:a|the) copy))")
_LATER_WORK_TRANSFER = re.compile(
    r"\b(?:borrow(?:ed|s)?|lent|lend(?:s)?|rent(?:ed|s)?|bought|buy(?:s)?|"
    r"purchas(?:ed|es?)|acquir(?:ed|es?)) \Z")
_LATER_REFERENCED_WORK = re.compile(
    r"\b(?:(?:re)?read(?:s|ing)?|show(?:ed|s)?|saw|see(?:s)?|"
    r"return(?:ed|s)?|inspect(?:ed|s)?|review(?:ed|s)?) \Z")
_LATER_DOCUMENT_HANDLING = re.compile(
    r"\b(?:sign(?:ed|s)?|fil(?:ed|es?)|photocop(?:ied|ies)|cop(?:ied|ies)) \Z")
_LATER_REFERENCE_ASIDE = re.compile(
    r"^(?:it|this|that)[ \t]+(?:is|was|had[ \t]+been|has[ \t]+been)\b", re.IGNORECASE)
_LATER_DOCUMENT_TITLE = re.compile(
    r"^(?:Notice|Document|Letter|Order|Report|Manual|Handbook|Instructions|Form|Permit|Petition)\b")
_LATER_TITLE_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_LATER_TITLE_MINOR_WORDS = frozenset("a an and as at but by for in of on or the to with".split())
_LATER_NAME_ARTICLE_PREFIX = r"(?:in[ \t]+)?"
_LATER_NAME_ARTICLE_MARK = r"['’ʼʹ]"
_LATER_NAME_CAPITAL = r"[^\W\d_a-z]"
_LATER_SURNAME_PARTICLES = (
    r"(?:af|al|ap|ab|bat|ben|bin|bint|el|ferch|ibn|da|das|de|del|della|der|den|des|di|dos|du|"
    r"la|las|le|los|ten|ter|van|von|zu|und|"
    rf"{_LATER_NAME_ARTICLE_PREFIX}{_LATER_NAME_ARTICLE_MARK}t)")
_LATER_NAME_START = (
    rf"(?:{_LATER_SURNAME_PARTICLES}[ \t]+){{0,3}}"
    rf"(?:{_LATER_NAME_CAPITAL}|[a-z]{{1,3}}['’ʼʹ][^\W\d_]|(?:al|el)[-‐‑–]{_LATER_NAME_CAPITAL})")
_HYPHENATED_DOTTED_INITIALS = re.compile(
    rf"\b(?P<initials>(?:[A-Z]\.[ \t]*[-‐‑–—−][ \t]*){{1,4}}[A-Z]\.)"
    rf"(?=[ \t]+{_LATER_NAME_START})"
    rf"(?:(?P<article_prefix>[ \t]+{_LATER_NAME_ARTICLE_PREFIX})"
    rf"{_LATER_NAME_ARTICLE_MARK}(?=t[ \t]+))?")
_HYPHENATED_INITIAL_PUNCTUATION = str.maketrans("‐‑–—−", "-----", ".")
_LATER_ELLIPSIS = re.compile(r"(?:\.{3,}|…+)")
_LATER_INLINE_PROSE = re.compile(rf"^[ \t]+(?!{_LATER_CONJUNCTION})[^\W\d_]", re.IGNORECASE)
_LATER_QUOTED_VARIANTS = (
    r"and[ \t]+(?:its|their)[ \t]+(?:plural|variants?)[ \t]+"
    r"(?:are|were|appear|mean)\b")
_LATER_PREDICATE_ADVERB = (
    rf"(?:already|just|yet|still|ever|never|not|even|only|also|very|soon|later|now|tomorrow|again|today|tonight|"
    rf"at[ \t]+last|{_TAG_ADVERB})")
_LATER_MODAL_WORD = r"(?:will|would|may|might|can|could|must|should|shall)"
_LATER_MODAL_AUXILIARY = rf"(?:{_LATER_MODAL_WORD}(?:n['’]t)?|(?:ca|wo|sha)n['’]t)"
_LATER_OUGHT_TO = r"ought(?:n['’]t|[ \t]+not)?[ \t]+to"
_LATER_AUXILIARY_MODIFIERS = rf"[ \t]+(?:{_LATER_PREDICATE_ADVERB}[ \t]+){{0,3}}"
_LATER_MODAL = rf"(?:{_LATER_MODAL_AUXILIARY}|{_LATER_OUGHT_TO})"
_LATER_FINITE_HAVE = r"(?:had|has|have)(?:n['’]t)?"
_LATER_PERFECT_AUX = rf"(?:{_LATER_FINITE_HAVE}|{_LATER_MODAL}{_LATER_AUXILIARY_MODIFIERS}have)"
_LATER_PROSE_COPULA = (
    rf"(?:is|was|were|are|{_LATER_MODAL}{_LATER_AUXILIARY_MODIFIERS}be"
    rf"|{_LATER_PERFECT_AUX}{_LATER_AUXILIARY_MODIFIERS}been)")
_LATER_OPEN_CLOSE_PARTICIPLE = r"(?:opened|reopened|closed)"
_LATER_SCHEDULE_COPULA = rf"{_LATER_PROSE_COPULA}{_LATER_AUXILIARY_MODIFIERS}"
_LATER_SCHEDULE_BOOKING = r"(?:scheduled|slated|set|booked|pencill?ed[ \t]+in)"
_LATER_SCHEDULED_INFINITIVE = (
    rf"{_LATER_SCHEDULE_COPULA}(?:{_LATER_SCHEDULE_BOOKING}|due|expected|supposed|planning)[ \t]+to")
_LATER_SCHEDULED_OPEN_CLOSE = rf"{_LATER_SCHEDULED_INFINITIVE}{_LATER_AUXILIARY_MODIFIERS}(?:open|reopen|close)"
_LATER_OPEN_CLOSE_VERB = (
    r"(?:open(?:ed|s)|reopen(?:ed|s)|clos(?:ed|es)"
    r"|(?:(?:will|can|could|may|might|must|should|would|did|does)(?:[ \t]+not|n['’]t)?|won['’]t)"
    rf"[ \t]+(?:{_LATER_PREDICATE_ADVERB}[ \t]+){{0,3}}(?:open|reopen|close)"
    rf"|{_LATER_PROSE_COPULA}{_LATER_AUXILIARY_MODIFIERS}"
    rf"(?:(?:reopen|open|clos)ing|{_LATER_OPEN_CLOSE_PARTICIPLE})"
    rf"|{_LATER_PERFECT_AUX}{_LATER_AUXILIARY_MODIFIERS}{_LATER_OPEN_CLOSE_PARTICIPLE}"
    rf"|{_LATER_SCHEDULED_OPEN_CLOSE})")
_LATER_SCHEDULE_VERB = (
    rf"{_LATER_OPEN_CLOSE_VERB}(?:[ \t]+(?:its|their)[ \t]+doors)?(?:[ \t]+to[ \t]+the[ \t]+public)?")
_LATER_TIME_NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_LATER_TIME_OF_DAY = r"(?:noon|midnight|dawn|dusk|sunrise|sunset|daybreak)"
_LATER_WEEKDAY = (
    r"(?i:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:s|nesday)?|thu(?:rs?(?:day)?)?"
    r"|fri(?:day)?|sat(?:urday)?|sun(?:day)?)")
_LATER_AWARD_COUNT = (
    rf"(?:{_LATER_TIME_NUMBER}|(?:thir|four|fif|six|seven|eigh|nine)teen"
    r"|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ][a-z]+)?"
    r"|an?|the|both|no|any|several|another|(?:a|one)[ \t]+(?:pair|couple|handful)[ \t]+of"
    r"|(?:last|this)[ \t]+year['’]s)")
_LATER_MONTH = (
    r"(?i:january|february|march|april|may|june|july|august|september|october|november|december)")
_LATER_DATE_MONTH = rf"(?:{_LATER_MONTH}|(?i:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?)"
_LATER_DAY_OF_MONTH = r"(?:[012]?[1-9]|[12]0|3[01])(?:st|nd|rd|th)?"
_LATER_ORDINAL_DAY = (
    r"(?i:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|(?:thir|four|fif|six|seven|eigh|nine)teenth|twentieth|thirtieth|"
    r"twenty[- ](?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)|thirty[- ]first)")
_LATER_CALENDAR_DATE = (
    rf"(?:(?:{_LATER_WEEKDAY},?[ \t]+)?(?:{_LATER_DAY_OF_MONTH}[ \t]+{_LATER_DATE_MONTH}"
    rf"|the[ \t]+(?:{_LATER_DAY_OF_MONTH}|{_LATER_ORDINAL_DAY})[ \t]+of[ \t]+{_LATER_DATE_MONTH}"
    rf"|{_LATER_DATE_MONTH}[ \t]+{_LATER_DAY_OF_MONTH}(?:[-–]{_LATER_DAY_OF_MONTH})?"
    r"|\d{4}-\d{2}-\d{2}))")
_LATER_DURATION_COUNT = (
    rf"(?:an?|{_LATER_TIME_NUMBER}(?:[ \t]+and[ \t]+a[ \t]+half)?|half[ \t]+an?)")
_LATER_MISS_AWARD_TAIL = r"[ \t]+out[ \t]+on"
_LATER_AWARD_PARTICIPLE = rf"(?:won|received|lost|earned|garnered|missed{_LATER_MISS_AWARD_TAIL})"
_LATER_AWARD_VERB = (
    r"(?:wins?|receiv(?:ed|es?)|earn(?:ed|s)?|garner(?:ed|s)?"
    rf"|miss(?:ed|es)?{_LATER_MISS_AWARD_TAIL}"
    rf"|(?:(?:did|does)(?:n['’]t)?|{_LATER_MODAL})"
    rf"{_LATER_AUXILIARY_MODIFIERS}(?:win|receive|lose|earn|garner|miss{_LATER_MISS_AWARD_TAIL})"
    rf"|{_LATER_PERFECT_AUX}{_LATER_AUXILIARY_MODIFIERS}{_LATER_AWARD_PARTICIPLE}"
    rf"|{_LATER_PROSE_COPULA}{_LATER_AUXILIARY_MODIFIERS}"
    rf"(?:nominated[ \t]+for|winning|receiving|losing|earning|garnering|missing{_LATER_MISS_AWARD_TAIL}))")
_LATER_DOTTED_INITIAL = rf"{_LATER_NAME_CAPITAL}[\u0300-\u036f]*\."
_LATER_DOTTED_INITIALS = (
    rf"{_LATER_DOTTED_INITIAL}(?:[ \t]*[-‐‑–—]?[ \t]*{_LATER_DOTTED_INITIAL}){{0,3}}")
_LATER_NAME_WORD = rf"{_LATER_NAME_CAPITAL}[\w’'-]*"
_LATER_PERSON_NAME = rf"(?-i:{_LATER_NAME_WORD}(?:[ \t]+{_LATER_NAME_WORD}){{0,2}})"
_LATER_PARENTHETICAL_ABBREVIATION = (
    rf"\b(?:(?:(?i:{_TAG_DOTTED_TITLE})|(?:Prof|Sen|St|Capt|Maj|Lt|Col|Gen|Sgt|Adm|Rep|Rev|Cmdr|Cpl)\.)"
    rf"(?:[ \t]+{_LATER_DOTTED_INITIALS})?(?=[ \t]+(?:{_LATER_NAME_START}|\d))"
    rf"|(?:{_LATER_NAME_WORD}|(?i:per))[ \t]+{_LATER_DOTTED_INITIALS}(?=[ \t]+{_LATER_NAME_START})"
    r"|(?:Jr|Sr)\.(?=[ \t]*(?:,|\))|[ \t]+(?:and|or)\b)"
    rf"|(?i:{_TAG_DOTTED_TITLE}))")
_LATER_PREDICATE_MODIFIERS = (
    rf"(?:\((?=[^()]{{1,55}}\))(?:{_LATER_PARENTHETICAL_ABBREVIATION}|[^().!?])+\)[ \t]+)?"
    r"(?:(?:first|then|later|initially|eventually|previously|"
    r"usually|often|always|sometimes|[a-z]+ly)[ \t]+)?"
    r"(?:(?:in|at|on|under|after|before|during)[ \t]+"
    r"(?:(?:its|the|this|that)[ \t]+(?:[a-z'-]+[ \t]+){1,4}?|\d{4}[ \t]+))?")
_LATER_CALENDAR_OR_AWARD = re.compile(
    rf"^[ \t]+{_LATER_PREDICATE_MODIFIERS}(?:{_LATER_OPEN_CLOSE_VERB}|{_LATER_AWARD_VERB})\b")
_LATER_CLIPPED_SCHEDULE = re.compile(
    rf"^[ \t]+{_LATER_PREDICATE_MODIFIERS}"
    rf"(?:{_LATER_SCHEDULED_INFINITIVE}|{_LATER_SCHEDULE_COPULA}"
    rf"(?:planning[ \t]+on|{_LATER_SCHEDULE_BOOKING}[ \t]+for"
    r"(?:[ \t]+(?:this|next|last|the[ \t]+following))?))"
    rf"(?:[ \t]+{_LATER_PREDICATE_ADVERB}){{0,3}}[ \t]*[.!?…]?[ \t]*\Z")
# Keep the predicate lowercase. A capitalized opener after terminating
# punctuation can introduce a new sentence.
_LATER_REPORTED_CLAUSE = re.compile(
    rf"^[ \t]+(?:{_LATER_QUOTED_VARIANTS}|{_LATER_PREDICATE_MODIFIERS}"
    r"(?:(?P<calendar_or_award>(?:won|lost)(?=[ \t])"
    rf"|{_LATER_AWARD_VERB}"
    r"(?=[ \t]+(?:(?:[\w’'-]+[ \t]+){0,5}(?:awards?|prizes?)"
    rf"|(?:(?:exactly|about|only|at[ \t]+least|more[ \t]+than)[ \t]+)?"
    rf"{_LATER_AWARD_COUNT}[ \t]+(?:(?:more|additional|further|fewer|honorary)[ \t]+)?[A-Z][\w’'-]+)\b)"
    rf"|{_LATER_SCHEDULE_VERB}"
    r"[ \t]+(?:at[ \t]+(?:(?:about|approximately|exactly)[ \t]+)?|(?:around|before|after|until)[ \t]+)"
    r"(?:(?:half[ \t]+past|a[ \t]+quarter[ \t]+(?:past|to))[ \t]+)?"
    rf"(?:\d{{1,2}}:\d{{2}}|{_LATER_TIME_NUMBER}|{_LATER_TIME_OF_DAY}|breakfast|lunch|dinner)"
    rf"|{_LATER_SCHEDULE_VERB}[ \t]+"
    r"(?:(?:last|this|next)[ \t]+(?:morning|afternoon|evening|night|weekend|week|month|year|season)"
    r"|yesterday|today|tomorrow"
    rf"|(?:(?:on|from|until|till|before|after|by|as[ \t]+(?:early|late)[ \t]+as)[ \t]+)?"
    rf"{_LATER_CALENDAR_DATE}"
    rf"|(?:(?:on|from|until|till|before|after|by)[ \t]+)?"
    rf"(?:(?:last|this(?:[ \t]+coming)?|next|the[ \t]+following)[ \t]+)?{_LATER_WEEKDAY}"
    rf"|(?:this|next|last)[ \t]+{_LATER_MONTH}"
    r"|for[ \t]+(?:renovations?|repairs?|maintenance|refurbishment|good|the[ \t]+season)"
    r"|as[ \t]+soon[ \t]+as[ \t]+(?:rehearsals?|renovations?|repairs?)[ \t]+(?:end|finish|ends|finishes)"
    rf"|after[ \t]+an?[ \t]+{_LATER_TIME_NUMBER}[-‐‑](?:day|week|month)[ \t]+(?:preview|run)"
    rf"|in[ \t]+(?:{_LATER_DURATION_COUNT}[ \t]+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
    rf"|\d{{4}}|(?:(?:early|mid|late)[ \t]+)?{_LATER_MONTH}))"
    rf"|(?P<scheduled_open_close>{_LATER_SCHEDULED_OPEN_CLOSE}))"
    r"|(?:is|was|were)(?:n['’]t)?(?![ \t]+(?:i|you|he|she|it|we|they)\b)"
    r"|(?:will|would)(?:[ \t]+not|n['’]t)?[ \t]+be"
    r"|(?:had|has|have)(?:[ \t]+(?:not|never)|n['’]t)?[ \t]+been|became|becomes?"
    r"|remains?|remained|means?|meant|appears?|appeared|stood[ \t]+for)\b)")
# One closed-class preposition alternation shared by the reporting rules:
# a trailing modifier of a reporting tag (`She said 'Run' from the hall.`) and
# a reference lead (`She sighed across 'Hamlet'.`). Prepositions are a closed
# grammatical class, so this is a vocabulary of the class, not a tail list:
# every common locative/manipulative preposition reads the same way. Multi-word
# forms come first so the alternation cannot stop at their first word.
_LATER_PREPOSITION_ALT = (
    r"(?:out[ \t]+of|because[ \t]+of|instead[ \t]+of|in[ \t]+front[ \t]+of|"
    r"on[ \t]+top[ \t]+of|next[ \t]+to|"
    r"about|above|across|after|against|along|amid|among|around|as|at|"
    r"before|behind|below|beneath|beside|besides|between|beyond|by|despite|"
    r"down|during|except|for|from|in|inside|into|like|near|of|off|on|onto|"
    r"outside|over|past|per|since|through|throughout|till|to|toward|towards|"
    r"under|underneath|until|up|upon|with|within|without)"
)
# Degree modifiers can occur both before the subject and after the verb.
_LATER_DEGREE_ALT = (
    r"(?:very|rather|quite|too|so|most|almost|more|less|somewhat|"
    r"extremely|really|awfully|terribly|fairly|pretty)"
)
_LATER_ADJUNCT_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*[a-z]?"
_LATER_FIGURE_ID = r"[a-z]?\d+(?:[.:]\d+)*[a-z]?"
_LATER_ADJUNCT_LABEL = r"\([a-z\d]{1,3}(?:[-‐‑–—][a-z\d]{1,3})?\)"
_LATER_ADJUNCT_ENDPOINT = (
    rf"(?:{_LATER_ADJUNCT_NUMBER}|{_LATER_FIGURE_ID})(?:[ \t]*{_LATER_ADJUNCT_LABEL}){{0,2}}")
_LATER_ADJUNCT_UNIT_SUFFIX = (
    r"(?-i:uphill|downhill|further|farther|away|(?:north|south)(?:east|west)?|east|west|along|of)\b")
_LATER_ADJUNCT_WORD = (
    rf"(?:(?-i:(?:[A-Z]\.){{2,6}})|[ap]\.m\.|{_TAG_DOTTED_TITLE}"
    rf"|(?-i:[A-Z](?:[a-z]{{1,5}}|[A-Z]{{1,5}})\.(?=[ \t]+{_LATER_NAME_START}))"
    r"|(?:apt|bldg|rm|ste)\.(?=[ \t]+(?:no\.[ \t]+)?\d)"
    rf"|figs?\.(?=[ \t]+{_LATER_FIGURE_ID}\b)|(?:no|pp?|sec|refs?)\.(?=[ \t]+\d)|§(?=[ \t]+\d)"
    r"|(?:km|m|mi|ft|in|cm|mm|kg|lbs?|oz|min|sec|hr)\."
    rf"(?=[ \t]*,|[ \t]+{_LATER_ADJUNCT_UNIT_SUFFIX})"
    rf"|{_LATER_ADJUNCT_ENDPOINT}(?:[ \t]*[-‐‑–—][ \t]*(?:{_LATER_ADJUNCT_ENDPOINT}|{_LATER_ADJUNCT_LABEL}))?"
    r"|[\w’'-]+|\([^()]{1,48}\))")
_LATER_REPORTING_ADJUNCT = re.compile(
    r"^(?:(?:outside|inside|upstairs|downstairs|nearby|elsewhere|"
    r"(?:(?:(?:north|south)(?:east|west)?|east|west)[ \t]+of|away[ \t]+from|"
    rf"(?:long|shortly|soon|just|well)[ \t]+(?:before|after)|{_LATER_PREPOSITION_ALT})"
    rf"[ \t]+{_LATER_ADJUNCT_WORD}(?:,?[ \t]+{_LATER_ADJUNCT_WORD}){{0,11}}"
    rf"|(?:(?:{_LATER_DEGREE_ALT})[ \t]+){{0,2}}{_CONTINUATION_BEAT_ADVERB}"
    r"|once[ \t]+more|again|then|once|twice"
    r"|(?:a[ \t]+little|a[ \t]+while|much|somewhat)[ \t]+later"
    r"|(?:(?:a|one|two|three|a[ \t]+few)[ \t]+)?(?:moments?|seconds?|minutes?|hours?|days?)[ \t]+later"
    r"|(?:(?:early|late)[ \t]+)?(?:this|that|next)[ \t]+"
    r"(?:morning|afternoon|evening|night|day)),[ \t]+)+", re.IGNORECASE)
_LATER_REFERENCE_PREPOSITION = re.compile(
    rf"\b{_LATER_PREPOSITION_ALT}\Z", re.IGNORECASE)
_LATER_NOMINAL_LEAD = re.compile(_CONTINUATION_LONG_SUBJECT, re.IGNORECASE)
# A complement introduced by a preposition, an `-ing` participle or `who`.
# The participle is a shape, not a list, so "the man carrying a lantern" and
# "the woman holding a baby" read the same as "wearing".
_LATER_NOMINAL_COMPLEMENT = re.compile(
    r"[ \t]+(?:in|with|of|by|from|at|under|over|who|[^\W\d_]+ing)[ \t]+",
    re.IGNORECASE)
_LATER_PERSONAL_HEAD_ALT = (
    r"(?:man|men|woman|women|people|(?:person|girl|boy|child|mother|father|"
    r"speaker|narrator|doctor|teacher|officer|guard|stranger|actor)s?|children)")
_LATER_PERSONAL_HEAD = re.compile(rf"\b{_LATER_PERSONAL_HEAD_ALT}\Z", re.IGNORECASE)
# The deliberate title/reference fence this helper already protects. A nominal
# subject with one of these heads and an ambiguous verb is a quoted reference,
# not speech. Everything outside the personal list and this fence abstains: the
# helper cannot decide person from thing, and a wrong NARRATOR reading would
# certify a speech row as narration. Keeping the fence explicit is what lets
# the rest abstain instead of widening an open-ended noun list.
_LATER_INANIMATE_HEAD = re.compile(
    r"\b(?:list|lists|chapter|chapters|stage|stages|series|book|books|"
    r"play|plays|song|songs|portrait|portraits|photograph|photographs|"
    r"painting|paintings|statue|statues|image|images|story|stories)\Z",
    re.IGNORECASE)
_LATER_IMPERSONAL_PRONOUNS = frozenset({"it"})
# Up to two degree words before an `-ly` adverb covers degree stacks ("very
# very quietly", "rather too loudly") without listing every degree phrase. The
# degree class is closed, so an arbitrary clause word ("was quietly") does not
# become an adverb modifier. The remaining alternatives are the closed
# adverb/quantifier set a speech tag can take ("very often", "more than once",
# "so many times").
_LATER_GRADED_ADVERB = rf"(?:(?:{_LATER_DEGREE_ALT})[ \t]+){{0,2}}{_TAG_ADVERB}"
_LATER_MANNER_DEGREE = rf"(?:{_LATER_DEGREE_ALT}|{_TAG_ADVERB})"
_LATER_TAG_TRAILING_ADVERB = re.compile(
    rf"^[ \t]+(?:"
    rf"{_LATER_GRADED_ADVERB}"
    rf"|{_LATER_DEGREE_ALT}[ \t]+"
    r"(?:often|always|soon|later|again|once|twice|first|much|many)"
    r"|(?:more|less|so|too|as)[ \t]+(?:than[ \t]+)?"
    r"(?:once|twice|many|much|often|times|long)"
    r"|again|once|twice|first|soon|later|now|then|here|there|often|always"
    r"|together|as[ \t]+one"
    rf"|(?:(?:almost|nearly)[ \t]+)?(?:at[ \t]+(?:{_LATER_MANNER_DEGREE}[ \t]+){{0,2}}"
    r"the[ \t]+(?:very[ \t]+)?same[ \t]+time"
    rf"|in[ \t]+(?:(?:{_LATER_MANNER_DEGREE}[ \t]+){{0,2}}(?:{_TAG_WORD}[ \t]+)?"
    r"(?:unison|chorus|concert|harmony|sync)"
    rf"|(?:one|a[ \t]+single)[ \t]+(?:{_LATER_MANNER_DEGREE}[ \t]+){{0,2}}(?:{_TAG_WORD}[ \t]+)?voice))"
    r")\b", re.IGNORECASE)
_LATER_ADVERB_JOIN = re.compile(r"^[ \t]+and(?=[ \t])", re.IGNORECASE)
_LATER_READING_LIST_DESTINATION = re.compile(
    r"^[ \t]+(?:to|into|onto)[ \t]+(?:an?|the|my|your|his|her|its|our|their)"
    r"[ \t]+reading[ \t]+list[ \t]*(?:(?P<punctuation>[,.!?;:])|\Z)",
    re.IGNORECASE)
_LATER_TAG_TRAILING_MODIFIER = re.compile(
    rf"^[ \t]+{_LATER_PREPOSITION_ALT}\b", re.IGNORECASE)
_CONTINUATION_SENTENCE_OPENER_ALT = "|".join(sorted(_SENTENCE_OPENING_WORDS))
_LATER_TAG_OPENER = re.compile(
    rf"^(?:(?:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]+){{0,2}}",
    re.IGNORECASE)
_LATER_TAG_OBJECT = rf"(?:{_CONTINUATION_LONG_SUBJECT}|{_TAG_OBJECT})"
_LATER_TAG_RECIPIENT = rf"(?:[ \t]+to[ \t]+{_LATER_TAG_OBJECT})?"
_LATER_TOLD_TAG = rf"(?:told|tells?)[ \t]+{_LATER_TAG_OBJECT}"
_LATER_UTTERANCE_OBJECT = r"(?:words?|phrase|password|line|title)"
_LATER_UTTERANCE_TAG = (
    rf"(?:(?:(?:called|calls|cried|shouted|yelled)[ \t]+out|"
    rf"{_REPORTING_VERBS}|says|spoke|speaks|utter(?:ed|s)|"
    r"whispers|murmurs|shouts|yell(?:ed|s)|scream(?:ed|s)|exclaims|repeat(?:ed|s))"
    r"[ \t]+(?:(?:the|these|those|a)[ \t]+)?"
    r"(?:(?:final|exact|last|first|next|same|following|few|several|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|\d+)[ \t]+){0,2}"
    rf"{_LATER_UTTERANCE_OBJECT}"
    r"|(?:read|reads)[ \t]+(?:the|these|those)[ \t]+"
    r"(?:title|words?|phrase|line)[ \t]+aloud)")
_LATER_UNCERTAIN_UTTERANCE_LEAD = re.compile(
    rf"\b{_LATER_SPEECH_VERBS}\b(?:[ \t]+{_TAG_WORD}){{0,6}}"
    rf"[ \t]+{_LATER_UTTERANCE_OBJECT}[ \t]*[,;:\u2014\u2013-]?\Z",
    re.IGNORECASE)
_LATER_CATALOG_ACTION_ALT = r"(?:entered|recorded|listed|catalogu?ed|wrote|filed|transcribed)"
_LATER_CATALOG_ACTION = re.compile(rf"\b{_LATER_CATALOG_ACTION_ALT}\Z", re.IGNORECASE)
_LATER_CATALOG_TITLE_LEAD = re.compile(
    rf"\b{_LATER_CATALOG_ACTION_ALT}[ \t]+(?:the|a|an|its|his|her|their)[ \t]+"
    r"(?:book[ \t]+)?title(?:[ \t]+as)?(?:[ \t]*[,:])?\Z", re.IGNORECASE)
_LATER_NAMED_WORK_NOUN = (
    r"(?:books?|booklets?|novels?|stor(?:y|ies)|works?|plays?|poems?|films?|songs?|chapters?|"
    r"projects?|handbooks?|manuals?|guides?|documents?|reports?)")
_LATER_NAMED_WORK_PHRASE = (
    rf"(?:the|an?|my|your|his|her|its|our|their|this|that|{_LATER_TAG_PERSON}['’]s)[ \t]+"
    rf"(?:(?:{_TAG_WORD}|\d+)[ \t]+){{0,3}}{_LATER_NAMED_WORK_NOUN}")
_LATER_TITLE_DESIGNATION = r"(?:(?:full|official|working|formal|original|current|new|complete)[ \t]+)?(?:sub)?title"
_LATER_NAMED_WORK_MODIFIER = re.compile(
    rf"(?!(?:not|never)\b)(?:then|{_LATER_PREDICATE_ADVERB})[ \t]+", re.IGNORECASE)
_LATER_NAMED_WORK_MODIFIERS = rf"(?:{_LATER_NAMED_WORK_MODIFIER.pattern}){{0,3}}"
_LATER_NAMED_WORK_PROSPECTIVE = re.compile(
    rf"{_LATER_NAMED_WORK_MODIFIERS}"
    rf"(?:(?:about|going|due|scheduled|slated|set|expected|supposed|meant|ready|on[ \t]+track)"
    rf"[ \t]+{_LATER_NAMED_WORK_MODIFIERS})?"
    rf"to[ \t]+{_LATER_NAMED_WORK_MODIFIERS}be[ \t]+", re.IGNORECASE)
_LATER_WORK_LABEL = r"(?:called|named|titled|entitled)"
_LATER_NAMED_WORK_PASSIVE_LABEL = re.compile(
    rf"{_LATER_NAMED_WORK_MODIFIERS}{_LATER_WORK_LABEL}[ \t]+", re.IGNORECASE)
_LATER_WORK_NECESSITY_TAIL = rf"[ \t]+{_LATER_NAMED_WORK_MODIFIERS}to[ \t]+{_LATER_NAMED_WORK_MODIFIERS}be"
_LATER_NAMED_WORK_AUX = (
    r"[ \t]+(?:is|are|was|were"
    rf"|(?:{_LATER_MODAL_WORD}|ought[ \t]+to)[ \t]+{_LATER_NAMED_WORK_MODIFIERS}"
    rf"(?:be|have[ \t]+{_LATER_NAMED_WORK_MODIFIERS}been|(?:have|need){_LATER_WORK_NECESSITY_TAIL})"
    rf"|(?:has|have|had)(?:[ \t]+{_LATER_NAMED_WORK_MODIFIERS}been|{_LATER_WORK_NECESSITY_TAIL})"
    rf"|need(?:s|ed)?{_LATER_WORK_NECESSITY_TAIL})")
_LATER_NAMED_WORK_VERB = (
    rf"(?:[ \t]+{_TAG_ADVERB})?[ \t]+{_LATER_WORK_LABEL}"
    r"\b(?:[ \t]*[,:])?")
_LATER_NAMED_WORK_LEAD = re.compile(
    rf"\b{_LATER_NAMED_WORK_NOUN}(?:{_LATER_NAMED_WORK_AUX})?{_LATER_NAMED_WORK_VERB}\Z",
    re.IGNORECASE)
_LATER_NAMED_WORK_PREFIX = re.compile(
    rf"^(?:{_LATER_NAMED_WORK_PHRASE}{_LATER_NAMED_WORK_AUX}(?:[ \t]+both)?{_LATER_NAMED_WORK_VERB}"
    rf"|{_LATER_TAG_SUBJECT}[ \t]+(?:(?:has|have|had)[ \t]+)?"
    r"(?:(?:recently|just|already|previously|now|also|formally|officially)[ \t]+){0,2}"
    rf"(?:wrote|written|published|released|issued)[ \t]+{_LATER_NAMED_WORK_PHRASE}{_LATER_NAMED_WORK_VERB}"
    rf"|(?P<designation>the[ \t]+{_LATER_TITLE_DESIGNATION}[ \t]+of[ \t]+{_LATER_NAMED_WORK_PHRASE}"
    rf"|{_LATER_NAMED_WORK_PHRASE}(?:['’]s|(?<=s)['’])[ \t]+{_LATER_TITLE_DESIGNATION})"
    rf"{_LATER_NAMED_WORK_AUX})[ \t]+",
    re.IGNORECASE)
_LATER_CATALOG_LOCATION = re.compile(
    r"^[ \t]*(?:in|into|under)[ \t]+(?:the|a|an|his|her|their)[ \t]+"
    r"(?:catalog(?:ue)?|index)\b", re.IGNORECASE)
_LATER_COORDINATED_PEOPLE = (
    rf"(?:,[ \t]+{_LATER_TAG_PERSON}){{0,3}},?[ \t]+and[ \t]+{_LATER_TAG_PERSON}")
_LATER_COORDINATED_TAG_PREFIX = re.compile(
    rf"(?P<subject>{_CONTINUATION_SUBJECT_DETERMINER}"
    rf"(?:[ \t]+{_TAG_WORD}){{0,10}}?[ \t]+{_LATER_PERSONAL_HEAD_ALT}"
    rf"|{_CONTINUATION_LONG_SUBJECT}|{_LATER_TAG_PERSON})"
    rf"(?:[ \t]+(?:{_TAG_WORD},?[ \t]+){{1,8}}and[ \t]+"
    rf"|(?P<others>{_LATER_COORDINATED_PEOPLE})[ \t]+)"
    rf"(?P<report>(?:{_LATER_SPEECH_VERBS}|told|tells?)\b.*)",
    re.IGNORECASE)
_LATER_SPEECH_TAG_PREFIX = re.compile(
    rf"(?:(?:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]+){{0,2}}"
    rf"(?:(?:{_LATER_TAG_PERSON}"
    rf"|(?P<nominal_subject>{_CONTINUATION_LONG_SUBJECT}))"
    rf"(?:[ \t]+{_TAG_ADVERB})?[ \t]+"
    rf"(?:(?P<utterance>{_LATER_UTTERANCE_TAG})|"
    rf"(?:(?P<negative>(?:did|do|does)(?:n['’]t|[ \t]+not)|never)[ \t]+"
    rf"(?:{_TAG_ADVERB}[ \t]+)?)?"
    rf"(?:(?P<verb>{_LATER_SPEECH_VERBS}){_LATER_TAG_RECIPIENT}|{_LATER_TOLD_TAG}))|"
    rf"(?P<inverted_verb>{_LATER_SPEECH_VERBS})[ \t]+{_LATER_TAG_SUBJECT}|{_LATER_TOLD_TAG})"
    rf"(?:[ \t]+{_TAG_ADVERB})?[ \t]*(?P<separator>[,;:\u2014\u2013-])?", re.IGNORECASE)
_LATER_SPEECH_TAG_SUFFIX = re.compile(
    rf"^[ \t]*(?:[,;–—][ \t]*)?(?:"
    rf"(?:(?:at[ \t]+last|once[ \t]+more|again)[ \t]+)?"
    rf"(?:{_LATER_SUFFIX_SUBJECT}(?:,[ \t]+{_LATER_SUFFIX_SUBJECT}){{0,3}},?"
    rf"[ \t]+(?:and|or|as[ \t]+well[ \t]+as)[ \t]+{_LATER_SUFFIX_SUBJECT}"
    rf"(?:[ \t]+(?:both|all|each))?|{_LATER_SUFFIX_SUBJECT})"
    rf"(?:[ \t]+{_LATER_GRADED_ADVERB}"
    rf"(?:[ \t]+and[ \t]+{_LATER_GRADED_ADVERB})?)?[ \t]+"
    rf"(?:{_LATER_SPEECH_VERBS}\b|{_LATER_TOLD_TAG}\b)|"
    rf"{_LATER_SPEECH_VERBS}[ \t]+{_LATER_TAG_SUBJECT}\b)", re.IGNORECASE)
_LATER_ATTRIBUTION_LOCATIVE = re.compile(
    rf"^[ \t]+{_LATER_PREPOSITION_ALT}[ \t]+"
    rf"(?:the|an?|his|her|their)[ \t]+(?:{_TAG_WORD}[ \t]+){{0,2}}{_TAG_WORD}"
    rf"(?:[ \t]+(?:nearest|by|near|beside)[ \t]+the[ \t]+{_TAG_WORD})?"
    rf"(?=[ \t]*(?:[,.!?;。！？]|\Z))", re.IGNORECASE)
_LATER_INCOMPLETE_ATTRIBUTION_OBJECT = re.compile(r"\b(?:an?|the)[ \t]+(?:single|only|same)\Z", re.IGNORECASE)
# Directional speech complements may take a recipient, a destination, or
# an infinitive of purpose. A complete phrase must end at a clause boundary.
_LATER_UTTERANCE_DIRECTION = re.compile(
    r"^[ \t]+(?:(?:to|towards?|into|through|from)[ \t]+"
    r"(?:(?:the|a|an|my|your|his|her|our|their)[ \t]+"
    r"(?:(?:waiting|nearby|nearest|young|old|other|whole|entire|"
    r"assembled|silent|dark)[ \t]+){0,2}[\w'-]+\b"
    r"|me\b|you\b|him\b|her\b|them\b|us\b"
    r"|(?-i:[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2})\b)"
    r"|to[ \t]+(?:warn|tell|ask|stop|call)[ \t]+(?:me|you|him|her|them|us)\b"
    r"|to[ \t]+get[ \t]+(?:my|your|his|her|our|their)[ \t]+attention\b"
    r"|under[ \t]+(?:my|your|his|her|our|their)[ \t]+breath\b"
    r"|in[ \t]+a[ \t]+(?:rush|whisper|(?:low|soft|loud)[ \t]+voice)\b"
    r"|before[ \t]+putting[ \t]+(?:the|his|her|their)[ \t]+[\w'-]+[ \t]+away\b)",
    re.IGNORECASE)
_LATER_ACTION_OBJECT = (
    rf"(?:it|me|you|him|her|them|us|this|that|these|those|{_CONTINUATION_SUBJECT_DETERMINER}"
    rf"[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,3}}"
    rf"|(?-i:[A-Z][\w-]*['’ʼ]s)[ \t]+{_TAG_WORD})")
_LATER_COORDINATED_FINAL_LINK = r"(?:,[ \t]*|[ \t]+)(?:and|or)[ \t]+"
_LATER_PARTICLE_PERSON = rf"(?:me|you|him|her|them|us|{_LATER_PERSON_NAME})"
_LATER_PARTICLE_OBJECT = (
    rf"(?:{_LATER_ACTION_OBJECT}|(?:both|some|any|each|all|{_LATER_TIME_NUMBER})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,4}}|{_LATER_PARTICLE_PERSON}"
    rf"(?:(?:,[ \t]*{_LATER_PARTICLE_PERSON}){{0,2}}"
    rf"(?:{_LATER_COORDINATED_FINAL_LINK}{_LATER_PARTICLE_PERSON}){{1,3}})?)")
_LATER_INTRANSITIVE_ACTION = (
    r"(?:left|went|ran|fled|spoke|waited|nodded|smiled|paused|saluted|bowed|clapped|blinked|flinched|"
    r"gasped|froze|crouched|yawned|sighed|hesitated|stumbled|winced|shivered)")
_LATER_ACTION_PREDICATE = (
    rf"(?:{_LATER_GRADED_ADVERB}[ \t]+)?(?:{_LATER_INTRANSITIVE_ACTION}"
    r"|gasped[ \t]+for[ \t]+(?:air|breath|help|oxygen)|fell[ \t]+silent"
    r"|(?:stepped|walked|went|ran|moved|turned)[ \t]+"
    rf"(?:inside|outside|in|out|back|away|aside|forward)(?:[ \t]+{_LATER_ACTION_OBJECT})?"
    rf"|(?:turned|moved|walked)[ \t]+towards?[ \t]+{_LATER_ACTION_OBJECT}"
    rf"|reached[ \t]+(?:for|towards?)[ \t]+{_LATER_ACTION_OBJECT}"
    r"|began[ \t]+to[ \t]+(?:rain|snow)"
    rf"|(?:slammed|closed|opened|shut|locked|left|grabbed|picked[ \t]+up|pushed|pulled|took|heard|raised)"
    rf"(?:[ \t]+past)?[ \t]+{_LATER_ACTION_OBJECT}"
    rf"|put[ \t]+{_LATER_ACTION_OBJECT}[ \t]+(?:down|aside|away))"
    rf"(?:[ \t]+(?:near|by|beside|at|through|past|in|on)[ \t]+{_LATER_ACTION_OBJECT}"
    r"|[ \t]+in[ \t]+(?:surprise|alarm|shock|relief|disbelief|pain|fear|anger|dismay|embarrassment))?"
    rf"(?:[ \t]+to[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,5}})?"
    rf"(?:[ \t]+{_LATER_GRADED_ADVERB})?")
# A finite action can separate two readings. A phrase like "a forgery"
# can still complete "called" and gives no evidence of a separate turn.
_LATER_SEPARATE_ACTION = re.compile(
    rf"(?:(?:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]+)?"
    rf"(?:{_LATER_TAG_SUBJECT}|{_LATER_INDEFINITE_SUBJECT.pattern})"
    rf"[ \t]+{_LATER_ACTION_PREDICATE}"
    rf"(?:[ \t]+and[ \t]+(?:(?:then|{_TAG_ADVERB})[ \t]+)?{_LATER_INTRANSITIVE_ACTION})?[.!?…。！？]",
    re.IGNORECASE)
_LATER_DANGLING_ACTION_COMPLEMENT = re.compile(
    rf"\b(?!(?:inside|outside)\Z)(?:the|an?|{_LATER_CONJUNCTION}|{_LATER_PREPOSITION_ALT})\Z",
    re.IGNORECASE)
_LATER_WH_QUESTION = re.compile(r"(?:why|who|whom|whose|what|which|when|where|how)\b", re.IGNORECASE)
_LATER_QUESTION_AUXILIARY = (
    r"(?:am|is|are|was|were|do|does|did|have|has|had|can|could|will|would|shall|should|may|might|must)(?:n['’]t)?")
_LATER_READINESS_WORD = r"(?:ready|set|sure|done|finished|awake|clear|alright|okay)"
_LATER_INDEFINITE_QUESTION_SUBJECT = (
    rf"(?:{_LATER_INDEFINITE_SUBJECT.pattern}|(?:any|some|every|no)[ \t]+one)")
_LATER_PAUSE_QUESTION = re.compile(
    rf"(?:{_LATER_WH_QUESTION.pattern}).*"
    rf"|{_LATER_QUESTION_AUXILIARY}[ \t]+"
    rf"(?:{_LATER_TAG_SUBJECT}|{_LATER_INDEFINITE_SUBJECT.pattern}|this|that|these|those|there)(?:[ \t]+.+)?"
    rf"|{_CONTINUATION_BEAT_ADVERB}|{_LATER_TAG_SUBJECT}"
    rf"|{_LATER_INDEFINITE_QUESTION_SUBJECT}[ \t]+(?:(?:still|already)[ \t]+)?"
    rf"(?:there|here|home|awake|ready|wrong|missing|available"
    rf"|(?:else|left|waiting|standing|sitting)(?:[ \t]+{_TAG_WORD})*"
    rf"|(?:for|to)[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD})*)"
    rf"|any[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD})*"
    rf"|(?:all[ \t]+)?{_LATER_READINESS_WORD}"
    rf"(?:[ \t]+(?:to|for|about|with)[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD})*)?",
    re.IGNORECASE)
_LATER_DANGLING_QUESTION_WORD = re.compile(
    r"\b(?:the|an?|because|although|unless|even[ \t]+though|(?:and|or|but)(?:[ \t]+then)?)\Z",
    re.IGNORECASE)
_LATER_QUESTION_FINAL_PREPOSITION = re.compile(
    rf"\b(?!(?:inside|outside)\Z){_LATER_PREPOSITION_ALT}\Z", re.IGNORECASE)
_LATER_QUESTION_DEPENDENT_CLAUSE = re.compile(
    r"\b(?:while|when|before|after|because|although|though|unless|until|if)\b", re.IGNORECASE)
_LATER_WH_MODIFIERS = rf"(?:[ \t]+(?!(?:i|you|he|she|it|we|they)\b){_TAG_WORD}){{0,6}}"
_LATER_COORDINATED_WH_QUESTION = re.compile(
    rf"\b(?:and|or|but)[ \t]+(?={_LATER_WH_QUESTION.pattern}{_LATER_WH_MODIFIERS}[ \t]+"
    rf"{_LATER_QUESTION_AUXILIARY}[ \t]+{_LATER_TAG_SUBJECT}\b)", re.IGNORECASE)
# An object question can leave a preposition at the end of its clause.
_LATER_QUESTION_OBJECT_GAP = re.compile(
    rf"(?:(?:who|whom|where|when|what|which){_LATER_WH_MODIFIERS}[ \t]+{_LATER_QUESTION_AUXILIARY}\b"
    rf"|(?:{_LATER_QUESTION_AUXILIARY}[ \t]+there[ \t]+)?"
    rf"{_LATER_INDEFINITE_QUESTION_SUBJECT}[ \t]+to[ \t]+{_TAG_WORD}"
    rf"|{_LATER_INDEFINITE_QUESTION_SUBJECT}(?:[ \t]+else)?[ \t]+{_LATER_TAG_SUBJECT}"
    rf"[ \t]+{_LATER_QUESTION_AUXILIARY}\b"
    r"|what[ \t]+if\Z|any[ \t]+news[ \t]+since\Z)", re.IGNORECASE)
_LATER_COMPLETED_VERB_PARTICLE = re.compile(
    rf"\b(?:(?:turn|switch)(?:ed|s|ing)?(?:[ \t]+{_LATER_PARTICLE_OBJECT})?[ \t]+"
    r"(?:(?:right|back)[ \t]+)?(?:on|off)"
    r"|(?:give|stand|wake|get|look|line|queue)[ \t]+(?:(?:right|straight)[ \t]+)?up"
    rf"|pick(?:ed|s|ing)?[ \t]+{_LATER_PARTICLE_OBJECT}[ \t]+(?:right[ \t]+)?up"
    r"|(?:head|step|walk|move|scoot)[ \t]+(?:in|out|away|back)"
    rf"|mov(?:e[ds]?|ing)(?:[ \t]+{_LATER_PARTICLE_OBJECT})?[ \t]+(?:right[ \t]+)?(?:over|back)"
    r"|(?:scoot|shift)[ \t]+(?:right[ \t]+)?over"
    r"|(?:come|came|go|went|stepped|walked|ran)[ \t]+(?:right[ \t]+)?(?:in|out)"
    r"|(?:calm|sit|settle|look|duck)[ \t]+down"
    rf"|(?:let|bring|brought)[ \t]+{_LATER_PARTICLE_OBJECT}[ \t]+(?:in|out)"
    r"|(?:hold|hang|carry)[ \t]+on|(?:sign|check|log)[ \t]+in"
    rf"|put[ \t]+{_LATER_PARTICLE_OBJECT}[ \t]+(?:in|on|down|up|away))\Z", re.IGNORECASE)
_LATER_UTTERANCE_ACTION = re.compile(
    r"^(?:[,;:–—][ \t]*)?(?:then|and(?:[ \t]+then)?|but[ \t]+then)[ \t]+"
    rf"(?:(?:{_CONTINUATION_TAG_PRONOUN_ALT})[ \t]+)?{_LATER_ACTION_PREDICATE}"
    r"(?=[ \t]*(?:[,.!?…。！？;:]|\Z))", re.IGNORECASE)
_LATER_REPORTER_CONTINUATION = re.compile(
    r"^(?:[,;:–—][ \t]*)?(?:and[ \t]+)?then[ \t]+(?:[a-z]+ly[ \t]+)?remained[ \t]+(?:rooted[ \t]+to[ \t]+the[ \t]+spot|"
    r"alone|frozen|motionless|quiet|silent|seated|sitting|standing|still|there)"
    r"(?:[ \t]+(?:for|until)(?:[ \t]+[\w’'-]+)+)?"
    r"(?=[ \t]*(?:[.!?…。！？;:]|\Z))", re.IGNORECASE)
# Recognize short initialisms and attested longer organization names.
# Arbitrary runs of initials can join two sentences, as in U.S.U.K.
_LATER_LONG_INITIALISM = (
    r"(?:n\.a\.(?:s\.a\.|t\.o\.)"
    r"|u\.(?:n\.e\.s\.c\.o\.|n\.i\.c\.e\.f\.|s\.d\.a\.))")
_LATER_KNOWN_LONG_INITIALISM = re.compile(_LATER_LONG_INITIALISM)
_LATER_REFERENCE_INITIALISM = rf"(?:[A-Za-z]\.){{2,3}}|{_LATER_LONG_INITIALISM}"
_LATER_REFERENCE_NUMERIC = r"v?\d+(?:\.\d+)+\.?"
_LATER_NUMBERED_DOCUMENT_LABEL = r"(?:no|vol|rev|iss|ch|sec)"
_LATER_NUMBERED_DOCUMENT_PREFIX = rf"{_LATER_NUMBERED_DOCUMENT_LABEL}[.．]"
_LATER_REFERENCE_WORD = (
    rf"(?:{_LATER_NUMBERED_DOCUMENT_PREFIX}\d+|{_LATER_REFERENCE_INITIALISM}"
    rf"|{_LATER_REFERENCE_NUMERIC}|[\w'’-]+[.．]?)")
_LATER_REFERENCE_VERSION = re.compile(
    rf"(?<!\S){_LATER_REFERENCE_NUMERIC}(?=[ \t])", re.IGNORECASE)
_LATER_VERSION_DOCUMENT_LABEL = re.compile(
    rf"^(?:{_LATER_NUMBERED_DOCUMENT_PREFIX}[ \t]*\d+|\d+(?:st|nd|rd|th))[ \t]+",
    re.IGNORECASE)
_LATER_NUMBERED_REFERENCE_LEAD = re.compile(
    rf"^[ \t]+from[ \t]+(?:(?:{_TAG_WORD}|{_LATER_REFERENCE_NUMERIC})[ \t]+){{0,4}}?"
    rf"{_LATER_NUMBERED_DOCUMENT_PREFIX}(?:[ \t]*\d+|(?=[ \t]*\Z))", re.IGNORECASE)
_LATER_QUOTED_WORD_PREDICATE = re.compile(
    r"^[ \t]+(?:(?:(?:in[ \t]+(?:this|the)[ \t]+(?:sentence|context)"
    r"|(?:usually|often|always|sometimes))[ \t]+"
    r"(?:is|was|appears?|means?)\b)"
    rf"|{_LATER_QUOTED_VARIANTS}"
    rf"|from[ \t]+(?:(?:the|this|that|its)[ \t]+)?"
    rf"(?P<from_reference>(?:{_LATER_REFERENCE_WORD}[ \t]+){{1,9}})"
    r"(?:is|was|had[ \t]+been|no[ \t]+longer[ \t]+work(?:s|ed)?)\b)",
    re.IGNORECASE)
_LATER_REFERENCE_PERIOD = re.compile(
    rf"(?P<ellipsis>[.．]{{2,}})|(?P<ordinal>(?<!\S){_LATER_NUMBERED_DOCUMENT_LABEL})[.．](?=[ \t]*\d)"
    r"|[.．](?=[ \t])",
    re.IGNORECASE)
_LATER_NUMBERED_DOCUMENT = re.compile(
    rf"(?<!\S)({_LATER_NUMBERED_DOCUMENT_LABEL})[.．](?=[ \t]*\d)", re.IGNORECASE)
_LATER_DOCUMENT_LABEL = (
    r"(?:(?:campaign|deployment|edition|édition|field|owner['’]s|reference|"
    r"revised|service|software|technical|training|user(?:['’]s)?)[ \t]+){0,2}"
    r"(?:appendix|booklet|brochure|catalog(?:ue)?|chapter|dictionary|document|"
    r"edition|édition|guide|handbook|leaflet|manual|memo|notice|pamphlet|report|transcript|version"
    r"|(?:API|api)[ \t]+reference)")
_LATER_REFERENCE_DOCUMENT = re.compile(
    rf"(?:(?P<number>\d+)[ \t]+(?:of[ \t]+(?:the[ \t]+)?)?)?{_LATER_DOCUMENT_LABEL}")
_LATER_NUMBERED_DIRECTION = re.compile(
    rf"[ \t]+(?:(?P<document>{_LATER_DOCUMENT_LABEL})|(?:[a-z]+[ \t]+){{0,2}}"
    rf"(?:stage|bunker|spot|door|room|booth|seat|platform|entrance|exit)"
    rf"(?:[ \t]+{_LATER_PREPOSITION_ALT}[ \t]+the[ \t]+{_TAG_WORD})?)\b"
    r"(?:[ \t]+before[ \t]+(?:she|he|they|we)[ \t]+(?:left|departed))?",
    re.IGNORECASE)
_LATER_NUMBERED_PREDICATE = re.compile(
    r"^(?:\([^().!?]{1,55}\)[ \t]+)?(?:"
    r"(?:(?:is|was|were|(?:has|have|had)[ \t]+been"
    r"|(?:may|might|can|could|would|will|should|must)[ \t]+be)"
    r"(?=[ \t]+[^\W_]))"
    r"|(?:has|had|have)[ \t]+(?:changed|expired|ceased|failed)"
    r"|did(?:[ \t]+not|n['’]t)[ \t]+(?:work|help|match|apply|fit|last)"
    r"|no[ \t]+longer[ \t]+(?:works?|worked|applies|applied)"
    r"|changed|expired|ceased|failed)\b")
_LATER_INCOMPLETE_NUMBERED_PREDICATE = re.compile(
    r"(?:(?:is|was|were)(?:[ \t]+still)?|(?:has|have|had)[ \t]+been)"
    r"(?:[ \t]+(?:a|an|the))?")
_LATER_SUBORDINATE_LINK = r"(?:because|if|unless|although|though|while|when|where|since|until|after|before)"
_LATER_DANGLING_NUMBERED_COMPLEMENT = re.compile(
    rf"\b(?:{_LATER_PREPOSITION_ALT}|{_LATER_SUBORDINATE_LINK}"
    r"|(?:and|or|but|yet)(?:[ \t]+then)?|the|an?|either|neither)\Z",
    re.IGNORECASE)
_LATER_DANGLING_POSSESSIVE = re.compile(r"\b(?:my|your|his|her|its|our|their)\Z", re.IGNORECASE)
_LATER_TERMINAL_PRONOUN = re.compile(
    rf"\b(?:(?:{_LATER_PREPOSITION_ALT})[ \t]+(?:her|his)"
    rf"|(?:without|before|after|while|by)[ \t]+(?:first[ \t]+|{_TAG_ADVERB}[ \t]+)?"
    r"(?:telling|consulting|warning|asking|notifying|informing|calling|contacting|disturbing|waking)[ \t]+her)\Z",
    re.IGNORECASE)
_LATER_FINITE_AUXILIARY = (
    r"(?:(?:am|is|are|was|were|has|have|had|do|did|does|can|could|will|would|may|might|must|should)"
    r"(?:n['’]t|[ \t]+not|['’]ve)?|(?:ca|wo|sha)n['’]t)")
_LATER_CLIPPED_CLAUSE_SUBJECT = (
    rf"(?:{_LATER_TAG_SUBJECT}|{_LATER_INDEFINITE_QUESTION_SUBJECT}"
    rf"|(?:none|one|some|all)[ \t]+of[ \t]+(?:us|them|you|{_CONTINUATION_LONG_SUBJECT}))")
_LATER_CLIPPED_CLAUSE_AUX = rf"(?:[ \t]+{_LATER_FINITE_AUXILIARY}|['’](?:ll|d|s|m|re|ve))"
_LATER_DAY_PART = r"(?:morning|afternoon|evening|night)"
_LATER_TIME_EVENT = (
    r"(?:work|school|rehearsal|interview|meeting|match|practice|performance|show|concert|service|ceremony|"
    r"lesson|intermission|break|class)")
_LATER_TIME_EVENT_ALONE = (
    r"(?:starts?|begins?|ends?|finishes?|arrives?|arrived|leaves?|left|opens?|closes?|rings?|lands?|landed|eats?|ate)")
_LATER_TIME_EVENT_MOTION = r"(?:gets?|got|comes?|came|returns?|returned)"
_LATER_TIME_EVENT_VERB = rf"(?:{_LATER_TIME_EVENT_ALONE}|{_LATER_TIME_EVENT_MOTION}|{_LATER_FINITE_HAVE}|is)"
_LATER_TIME_EVENT_FINITE = (
    rf"(?:{_LATER_TIME_EVENT_ALONE}|is[ \t]+over|{_LATER_TIME_EVENT_MOTION}[ \t]+(?:home|back|there)"
    r"|(?:gets?|got)[ \t]+(?:dark|light|late|cold|warm|quiet)"
    rf"|{_LATER_FINITE_HAVE}{_LATER_AUXILIARY_MODIFIERS}"
    r"(?:started|begun|ended|finished|arrived|left|opened|closed|rung|landed|eaten"
    r"|(?:got(?:ten)?|come|returned)[ \t]+(?:home|back|there)))")
_LATER_TIME_DETERMINER = r"(?:the|my|our|his|her|their)"
_LATER_TIME_EVENT_SUBJECT = (
    rf"(?:{_LATER_TIME_DETERMINER}[ \t]+(?:{_TAG_WORD}[ \t]+){{0,2}})?{_LATER_TIME_EVENT}")
_LATER_TIME_CLAUSE_PERSON = (
    rf"(?:i|we|you|they|he|she|it|{_LATER_INDEFINITE_QUESTION_SUBJECT}"
    rf"|{_LATER_PERSON_NAME}"
    rf"|{_LATER_TIME_DETERMINER}(?:[ \t]+(?!{_LATER_TIME_EVENT_VERB}\b){_TAG_WORD}){{1,4}})")
_LATER_TIME_CLAUSE_SUBJECT = (
    rf"(?:{_LATER_TIME_EVENT}|{_LATER_TIME_CLAUSE_PERSON}"
    rf"(?:(?:,[ \t]*{_LATER_TIME_CLAUSE_PERSON}){{0,2}}"
    rf"{_LATER_COORDINATED_FINAL_LINK}{_LATER_TIME_CLAUSE_PERSON})?)")
_LATER_TIME_CLAUSE = rf"{_LATER_TIME_CLAUSE_SUBJECT}[ \t]+{_LATER_TIME_EVENT_FINITE}"
_LATER_TIME_CLAUSE_LINK = r"(?:before|after|once|when|until|by[ \t]+the[ \t]+time)[ \t]+"
_LATER_TIME_MEAL = r"(?:breakfast|lunch|dinner|supper)"
_LATER_CLOCK_TIME = (
    rf"(?:\d{{1,2}}:\d{{2}}|{_LATER_TIME_NUMBER}(?:[ \t]+(?:fifteen|thirty|forty[- \t]+five))?)")
_LATER_CLIPPED_CLAUSE_MODIFIER = re.compile(
    rf"(?<![^ \t])(?:right[ \t]+now|(?:tomorrow|today|yesterday)[ \t]+{_LATER_DAY_PART}"
    rf"|(?:next|last|this)[ \t]+(?:week|weekend|month|year|{_LATER_DAY_PART})"
    rf"|(?:by|on|before|after|until)[ \t]+(?:(?:next|last|this)[ \t]+)?{_LATER_WEEKDAY}"
    rf"(?:[ \t]+{_LATER_DAY_PART})?"
    rf"|(?:earlier|later)[ \t]+(?:that|this)[ \t]+{_LATER_DAY_PART}"
    rf"|in[ \t]+(?:the|that|this)[ \t]+{_LATER_DAY_PART}"
    rf"|(?:at|by|before|after|until)[ \t]+(?:{_LATER_TIME_OF_DAY}|{_LATER_TIME_MEAL}"
    rf"|{_LATER_CLOCK_TIME}(?:[ \t]+[ap]\.m\.)?)"
    rf"|in[ \t]+{_LATER_DURATION_COUNT}[ \t]+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
    rf"|(?:by|at|before|after|until)[ \t]+(?:the[ \t]+)?(?:end|start)[ \t]+of[ \t]+(?:the[ \t]+)?"
    rf"(?:day|week|month|year|{_LATER_DAY_PART})"
    rf"|{_LATER_TIME_CLAUSE_LINK}{_LATER_TIME_CLAUSE}"
    rf"(?:{_LATER_COORDINATED_FINAL_LINK}(?:{_LATER_TIME_CLAUSE_LINK})?{_LATER_TIME_CLAUSE}){{0,2}}"
    rf"|(?:before|after)[ \t]+(?:halftime|{_LATER_TIME_EVENT_SUBJECT})"
    rf"|{_LATER_PREDICATE_ADVERB})(?=[ \t]|\Z)", re.IGNORECASE)
_LATER_CLIPPED_NUMBERED_CLAUSE = re.compile(
    rf"\b(?:{_LATER_SUBORDINATE_LINK}[ \t]+{_LATER_CLIPPED_CLAUSE_SUBJECT}{_LATER_CLIPPED_CLAUSE_AUX}"
    rf"|(?:and|or|but|yet)(?:[ \t]+then)?[ \t]+(?:{_LATER_FINITE_AUXILIARY}"
    rf"|{_LATER_CLIPPED_CLAUSE_SUBJECT}(?:{_LATER_CLIPPED_CLAUSE_AUX})?))\Z",
    re.IGNORECASE)


def _fold_continuation_line_wraps(text):
    """Fold one paragraph's hard line wraps to spaces; a blank line ends it."""
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _CONTINUATION_LINE_WRAP.sub(" ", paragraph)


def _flatten_continuation_dotted_title(tail):
    """Drop the period of a title abbreviation so the guard shapes can match.

    "Mrs. Bennet said." becomes "Mrs Bennet said.", and the same happens
    anywhere in `tail` ("old Mr. Bennet said."), so a title outside the
    vocabulary ("Col.", "M.", "Messrs.") is covered by the same shape. A
    coordinated "&" is normalised to "and" first, so both spellings of the
    conjunction are covered. Only the period is removed; the whitespace after
    it stays. The result is only tested by the continuation guard and never
    becomes evidence.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    return _CONTINUATION_DOTTED_ABBREVIATION.sub(r"\g<title>", tail)


def _quote_ends_with_question(text):
    """Whether a quotation's own text ends in a question mark (incl. ?!)."""
    text = text.rstrip()
    return text.endswith("?") or text.endswith("?!")


def _get_continuation_tag_verb(match):
    """The speech verb a bare continuation tag carries, casefolded."""
    for group in ("verb_a", "verb_b", "verb_c"):
        value = match.group(group)
        if value:
            return value.casefold()
    return None


def _has_continuation_own_tag(tail):
    """Whether the text after a closing quote carries that quotation's tag.

    True when `tail` matches the direct-tag rule ("Kit said.", "Kit muttered.",
    "Kit said to Nita."), the same rule behind a dash introducer
    ("No"-Kit said.), a clause-shaped tag ("Kit began.", "Kit went on.",
    "Kit, however, said.", "Kit (smiling) said."), or that clause inverted
    ("began Kit.", "interposed Kit.", "came Kit's reply."). A subject longer
    than the direct rule's four-word cap ("the old man by the door said.")
    is still recognised, because a quotation with a tag of its own must never
    inherit the previous speaker. A title abbreviation's period ("Mrs. Bennet
    said.", "old Mr. Bennet said.", "Col. Brandon said.") is dropped first,
    because _TAG_WORD cannot cross it.
    Any hit means the quotation belongs to that tag, so it must not inherit
    the previous quotation's speaker; it also means the dash/clause form is
    not evidence.
    """
    tail = _flatten_continuation_dotted_title(tail)
    if _SOURCE_SPEECH_TAG.match(tail):
        return True
    dash = _DASH_TAG_INTRODUCER.match(tail)
    if dash and _SOURCE_SPEECH_TAG.match(tail[dash.end():]):
        return True
    clause = _CONTINUATION_OWN_TAG_CLAUSE.match(tail)
    if clause is not None:
        if clause.group("pronoun"):
            return True
        subject = clause.group("subject").split()
        if (subject[0][:1].isupper()
                or subject[0].casefold()
                in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS):
            return True
    return (_CONTINUATION_OWN_TAG_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_VERB_FIRST.match(tail) is not None
            or _CONTINUATION_OWN_TAG_LONG_SUBJECT.match(tail) is not None)


# An action beat that names another character is not evidence that the
# quotation continues the earlier tag: "No." Kit crossed his arms. Pronouns and
# determiner phrases ("She", "the man") are not names, so "No." She shook her
# head. keeps the inherited speaker; a beat naming A's own speaker adds
# nothing, so it keeps it too. A sentence-opening word ("Then Kit laughed."),
# optionally followed by a comma and/or one -ly adverb ("Then, Kit laughed.",
# "Then suddenly Kit laughed.", "Slowly, Kit shook his head."), a repeated opener
# and a repeat word ("Then again Kit laughed.") are skipped so the beat's real
# subject is still read. This guard only ever adds an abstention.
_CONTINUATION_ACTION_BEAT = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]*){{0,2}}"
    rf"(?:(?P<adverb>{_CONTINUATION_BEAT_ADVERB_PHRASE})[ \t]*,?[ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_BEAT_REPEAT_ALT})[ \t]+)?"
    rf"(?P<subject>{_TAG_WORD})"
    rf"(?=[ \t]+{_TAG_WORD}"
    rf"|,[ \t]*{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}[ \t]*,[ \t]*{_TAG_WORD})")


def _get_continuation_action_beat_subject(tail):
    """The character an action-beat clause after the quotation names, or None."""
    flat = _flatten_continuation_dotted_title(tail)
    match = _CONTINUATION_ACTION_BEAT.match(flat)
    if match is None:
        return None
    first = match.group("subject")
    key = first.casefold()
    if (not first[:1].isupper() or key in _CONTINUATION_TAG_PRONOUNS
            or key in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            or key in _SENTENCE_OPENING_WORDS):
        return None
    if _get_title_key(first) in NAME_TITLE_PREFIXES:
        # "Mrs Bennet crossed her arms." (the period was flattened above).
        rest = flat[match.end():].split()
        return f"{first} {rest[0]}" if rest else None
    return first


def get_attribution_source_digest(source_text):
    """Bind UTF-8 source, abstaining from repair for unencodable strings."""
    try:
        return hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    except UnicodeError:
        return None


def get_attribution_snapshot_digest(value):
    """A strict JSON snapshot identity, or None when repair cannot bind it."""
    active = set()
    remaining = 100000

    def is_json(item, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 64:
            return False
        kind = type(item)
        if item is None or kind in (bool, int, str):
            return True
        if kind is float:
            return math.isfinite(item)
        if kind not in (list, dict) or id(item) in active:
            return False
        active.add(id(item))
        try:
            if kind is dict:
                return all(type(key) is str and is_json(child, depth + 1)
                           for key, child in item.items())
            return all(is_json(child, depth + 1) for child in item)
        finally:
            active.remove(id(item))

    if not is_json(value):
        return None
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        return None
    return hashlib.sha256(raw).hexdigest()


def get_attribution_identity_digest(entry):
    return get_attribution_snapshot_digest({key: entry.get(key)
                                            for key in ("type", "text")})


def _get_silent_folded_source_spans(source_text, needle_text):
    """Raw source spans of every needle, folding only the silent characters.

    Comparison ignores U+00AD/U+2060 (#2316); the returned offsets still point
    into the untouched source, because attribution proofs bind a raw-source
    digest and exact-shift repairs write offsets that must index it.
    """
    from dialogue_spans import get_source_match_positions
    folded, offsets = remove_silent_word_characters_with_offsets(source_text)
    needle = remove_silent_word_characters(needle_text)
    if not needle:
        return []
    positions = get_source_match_positions(folded, [needle]).get(needle, [])
    return [(offsets[position], offsets[position + len(needle) - 1] + 1)
            for position in positions]


def get_attribution_tag_proofs(entries, source_text, established_names=(),
                               speaker_aliases=None):
    """Map batch indexes to uniquely resolved tags on the quotations they follow.

    Repeated text and incomplete quotation spans are deliberately uncheckable.
    Source matching is one shared traversal per batch, outside the retry loop.

    Returns ``(proofs, continuation_evidence)``. A continuation entry receives
    only the speaker name for a quotation that continues a paragraph's bare
    speech tag (``“Go,” Nita said. “Now.”``). Continuations never produce a
    full proof: they cannot feed the exact-shift repair, which needs
    reporting-tag/name offsets. Callers that need them pass both maps to
    get_attribution_tag_evidence_projection.
    """
    if not source_text:
        return {}, {}
    from dialogue_spans import get_source_match_positions, spoken_spans
    from speaker_identity import (get_alias_resolution_index,
                                  get_main_speaker_identity_key,
                                  get_speaker_identity_key,
                                  get_speaker_label_index)
    aliases = speaker_aliases or {}
    established_names = set(established_names)
    # One ordered index over the registry's sources and targets plus every
    # established/cast label. It is the same lookup every hop below makes, and a
    # target or cast label main's key finds stops the walk (#2464 r6 B1/B2).
    alias_index = get_alias_resolution_index(aliases, established_names)
    # Identity keys already owned by another label or alias target. A
    # title-stripped form is indexed only when it does not claim a different
    # character's key: "Lady John Vale" is John's wife, so indexing "JOHN VALE"
    # for her would make his own tag abstain (#2388 gate 1). The comparison is
    # by resolved identity, so another spelling of the same character is safe.
    claimed_keys = {}
    for other in sorted(set(established_names) | set(aliases)
                        | set(aliases.values()), key=str):
        other_key = get_speaker_identity_key(other)
        if other_key:
            claimed_keys.setdefault(
                other_key,
                get_speaker_identity_key(
                    _resolve_alias_canonical(other, aliases, alias_index)))
    identities = {}
    form_canonicals = []
    for label in set(established_names) | set(aliases):
        canonical = _resolve_alias_canonical(label, aliases, alias_index)
        canonical_key = get_speaker_identity_key(canonical)
        titles, words = _get_speaker_title_and_words(label)
        forms = [label]
        if words:
            forms.extend([words[0], words[-1]])
            if len(words) > 1 and not _MARRIED_WOMAN_TITLES.intersection(titles):
                stripped = " ".join(words)
                claimed = claimed_keys.get(get_speaker_identity_key(stripped))
                if claimed is None or claimed == canonical_key:
                    forms.append(stripped)
            # Keep the title with the first personal component (Lord Henry),
            # but never treat a title alone as a character identity.
            title_count = len(label.split()) - len(words)
            if title_count:
                forms.append(" ".join(label.split()[:title_count + 1]))
        form_canonicals.extend((form, canonical) for form in forms)
    # Build the canonical sets through the one ordered index, and key them by
    # the form that index resolves to, so the tag lookup below asks the same
    # question (main's key first, the folded key only when main's key names
    # nothing). A roster holding both `JOSÉ` and `JOSE` therefore answers the
    # tag `Jose` with main's `JOSE` instead of dropping the proof (#2464 F1).
    form_index = get_speaker_label_index(form for form, _ in form_canonicals)
    for form, canonical in form_canonicals:
        matched = form_index.resolve(form)
        if matched is not None:
            identities.setdefault(matched, set()).add(canonical)
    # The dotted-title fallback also considers established alias targets.
    identity_labels = sorted(set(established_names) | set(aliases)
                             | set(aliases.values()), key=str)
    spans = spoken_spans(source_text, "paired_quotes")
    quote_bounds = {}
    span_index = {}
    for span_pos, (start, end) in enumerate(spans):
        content = source_text[start:end]
        content_start = start + len(content) - len(content.lstrip(" \t"))
        content_end = end - len(content) + len(content.rstrip(" \t"))
        quote_bounds[remove_silent_word_characters(
            source_text[content_start:content_end])] = (content_start, content_end)
        span_index[(content_start, content_end)] = span_pos
    # One folded traversal for the whole batch (#2316), so repeated retries do
    # not rescan the source and an occurrence count still spans every entry.
    folded_source, source_offsets = remove_silent_word_characters_with_offsets(source_text)
    folded_needles = [remove_silent_word_characters(entry.get("text", "").strip())
                      for entry in entries if entry.get("type") == "SPOKEN"]
    positions = get_source_match_positions(
        folded_source, [needle for needle in folded_needles if needle])
    source_digest = get_attribution_source_digest(source_text)
    context_digest = get_attribution_snapshot_digest([sorted(established_names), aliases])

    def resolve_name_speaker(name):
        """Speaker a tag or beat name resolves to, or None when unsure."""
        name = remove_silent_word_characters(name)
        if not _is_valid_tag_name(name):
            return None
        matched_form = form_index.resolve(name)
        candidates = identities.get(matched_form, ())
        dotted_title = _is_dotted_title_name(name)
        if not dotted_title and len(candidates) == 1:
            return next(iter(candidates))
        exact_form = (
            matched_form is not None
            and get_main_speaker_identity_key(matched_form)
            == get_main_speaker_identity_key(name)
        )
        if dotted_title:
            # #2386 / F4: a dotted candidate must already be an established
            # identity. Source attestation can confirm a bare name but cannot
            # invent a titled one across the period ("Mr. Then").
            if exact_form:
                return next(iter(candidates)) if len(candidates) == 1 else None
            return _resolve_dotted_tag_speaker(
                name, identity_labels, candidates, aliases, alias_index)
        if not exact_form and is_attested_name(name, source_text):
            # An ambiguous accent fallback cannot erase proof for the spelling
            # the source actually uses. Ambiguity on that spelling still abstains.
            return name.upper()
        return None

    def resolve_tag_speaker(match):
        """Speaker named by a direct or continuation tag, or None when unsure."""
        return resolve_name_speaker(match.group("before") or match.group("after"))

    def get_following_tag_speaker(span_pos):
        """Speaker named by the tag immediately after a span, or None."""
        span_end = spans[span_pos][1]
        after_span = source_text[span_end:span_end + 160].lstrip(" \t")
        if not after_span:
            return None
        direct = _SOURCE_SPEECH_TAG.match(
            _fold_continuation_line_wraps(after_span[1:]))
        if not direct:
            return None
        if direct.group("adv_before") and (direct.group("adv_after")
                                           or direct.group("adv_after_t")):
            return None
        obj = (direct.group("obj_b") or direct.group("obj_a")
               or direct.group("obj_t"))
        if obj is not None:
            obj_clean = remove_silent_word_characters(obj)
            if (obj_clean not in _TAG_OBJECT_PRONOUNS
                    and not _is_valid_tag_name(obj_clean)):
                return None
        return resolve_tag_speaker(direct)

    evidence = {}
    continuation_evidence = {}
    for index, entry in enumerate(entries):
        if entry.get("type") != "SPOKEN":
            continue
        text = entry.get("text", "").strip()
        needle = remove_silent_word_characters(text)
        matches = positions.get(needle, [])
        if len(matches) != 1:
            continue
        start = source_offsets[matches[0]]
        end = source_offsets[matches[0] + len(needle) - 1] + 1
        if quote_bounds.get(needle) != (start, end):
            continue
        before = source_text[max(0, start - 8):start].rstrip(" \t")
        after = source_text[end:end + 160].lstrip(" \t")
        if not before or not after or (before[-1], after[0]) not in _TAG_QUOTE_PAIRS:
            continue
        # The direct tag read stays exactly as main reads it (line-local), so
        # direct evidence is byte-identical. The continuation guards below get
        # the whole paragraph with its single line wraps folded (#2391 r5).
        line_tail = after[1:].split("\n", 1)[0]
        tail = _fold_continuation_line_wraps(after[1:])
        tag = _SOURCE_SPEECH_TAG.match(line_tail)
        if tag:
            # At most one optional -ly adverb, before or after the verb.
            if tag.group("adv_before") and (tag.group("adv_after")
                                            or tag.group("adv_after_t")):
                continue
            if (text and text[-1] in _SENTENCE_END and tag.group("before")
                    and not line_tail.lstrip(" \t").startswith((",", ";"))):
                # Read past the tag from the source, not from the line-truncated
                # tail, so a single hard line wrap can be seen (#2388 gate 2).
                rest = after[1:][tag.end():].lstrip(" \t")
                after_punct = (rest[1:].lstrip(" \t")
                               if rest and rest[0] in (",", ":") else "")
                wrap = _TAG_NEXT_QUOTE_WRAP.match(after_punct)
                if wrap:
                    after_punct = after_punct[wrap.end():]
                if after_punct and after_punct[0] in _TAG_NEXT_QUOTE_OPENERS:
                    continue
            obj = tag.group("obj_b") or tag.group("obj_a") or tag.group("obj_t")
            if obj is not None:
                obj_clean = remove_silent_word_characters(obj)
                if (obj_clean not in _TAG_OBJECT_PRONOUNS
                        and not _is_valid_tag_name(obj_clean)):
                    continue
            speaker = resolve_tag_speaker(tag)
            if speaker is None:
                continue
            # Identity uses only fields the original evidence decision reads.
            # Opaque unrelated row metadata must not break the legacy projection.
            opener = max(0, start - 8) + len(before) - 1
            suffix = source_text[end:end + 160]
            close = end + len(suffix) - len(after)
            base = close + 1
            group = "before" if tag.group("before") else "after"
            evidence[index] = {
                "speaker": speaker, "source_sha256": source_digest,
                "entry_identity_sha256": get_attribution_identity_digest(entry),
                "quote_bounds": [start, end], "opener_offset": opener,
                "closing_offset": close,
                "reporting_tag_bounds": [base + tag.start(), base + tag.end()],
                "name_bounds": [base + tag.start(group), base + tag.end(group)],
                "resolver_context_sha256": context_digest,
            }
            # The quotation carries its own tag, even when its name did not
            # resolve: it must never inherit the previous quotation's speaker.
            continue
        # No direct tag after this quotation. A dash-attached tag or a
        # clause-shaped tag ("Kit began.", "Kit went on.") is still the
        # quotation's own tag, so it abstains instead of inheriting one.
        if _has_continuation_own_tag(tail):
            continue
        # Otherwise a bare tag between this quotation and the previous one in
        # the same paragraph (``"Go," Nita said. "Now."``) names this
        # continuation's speaker. This is validation-only name evidence: it
        # never produces a proof, so it cannot reach the exact-shift repair.
        span_pos = span_index.get((start, end))
        if span_pos is None or span_pos == 0:
            continue
        prev_start, prev_end = spans[span_pos - 1]
        cur_start = spans[span_pos][0]
        if (prev_start <= 0 or prev_end >= len(source_text) or cur_start <= 0
                or (source_text[prev_start - 1], source_text[prev_end])
                not in _TAG_QUOTE_PAIRS):
            continue
        between = source_text[prev_end + 1:cur_start - 1]
        # A paragraph break is two line breaks with only horizontal whitespace
        # between. So is a line break with only whitespace after it before this
        # quotation: the quotation starts its own line, so it is a new turn and
        # must not inherit the tag before it (#2391 r6 BLOCKER 1). A line break
        # with the tag text after it is only a space inside the paragraph
        # (#2391 r5). CRLF is one line break here, not CR + LF (#2391 r7).
        if _PARAGRAPH_BREAK.search(between):
            continue
        if _CONTINUATION_TRAILING_LINE_BREAK.search(between):
            continue
        cont_tag = _BARE_CONTINUATION_TAG.match(
            _CONTINUATION_LINE_WRAP.sub(" ", between))
        if not cont_tag:
            continue
        # A bare reply after a question is very often the other speaker. A
        # question quotation (including ?! and a closing mark that follows the
        # ?) or a question tag verb therefore abstains instead of inheriting.
        if _quote_ends_with_question(source_text[prev_start:prev_end]):
            continue
        if _get_continuation_tag_verb(cont_tag) in _CONTINUATION_QUESTION_VERBS:
            continue
        speaker = resolve_tag_speaker(cont_tag)
        if speaker is None:
            continue
        beat = _get_continuation_action_beat_subject(tail)
        if beat is not None and resolve_name_speaker(beat) != speaker:
            # The quotation is followed by a clause about another character, so
            # it is an action beat, not evidence that it continues the tag.
            continue
        # A paragraph that already carries two different tagged speakers is
        # the textbook unsure case: this quotation's bare tag may belong to
        # either of them. Abstain rather than guess the nearer one (LOW 3).
        paragraph_speakers = {speaker}
        earlier = span_pos - 1
        while earlier >= 0:
            gap = source_text[spans[earlier][1] + 1:spans[earlier + 1][0] - 1]
            if _PARAGRAPH_BREAK.search(gap):
                break
            tag_speaker = get_following_tag_speaker(earlier)
            if tag_speaker is not None:
                paragraph_speakers.add(tag_speaker)
            elif _has_continuation_own_tag(_fold_continuation_line_wraps(gap)):
                # A tag the direct read cannot resolve (a dotted title, a long
                # subject) still marks another speaker. The paragraph holds two
                # tagged speakers, so the nearer tag may be either: abstain
                # (#2391 r6 LOW 1).
                paragraph_speakers.add(None)
            earlier -= 1
        if len(paragraph_speakers) >= 2:
            continue
        continuation_evidence[index] = speaker
    return evidence, continuation_evidence


def get_attribution_tag_evidence_projection(proofs, continuation_evidence=None):
    """Legacy name evidence from proofs plus continuation-only speakers.

    Continuations deliberately carry no proof record, so their speakers can
    only be merged here. Keeping the merge in one place stops each caller from
    rebuilding it, and keeps a continuation out of the proof map the
    exact-shift repair consumes (Rule 15).
    """
    evidence = {index: proof["speaker"] for index, proof in proofs.items()}
    evidence.update(continuation_evidence or {})
    return evidence


def get_attribution_tag_evidence(entries, source_text, established_names=(),
                                 speaker_aliases=None):
    """Legacy name evidence, projected from the shared source proof."""
    proofs, continuations = get_attribution_tag_proofs(
        entries, source_text, established_names, speaker_aliases)
    return get_attribution_tag_evidence_projection(proofs, continuations)


_ATTRIBUTION_REPAIR_UNSAFE_FIELDS = frozenset({
    "gender", "age_group", "ageless", "speaker_gender", "speaker_age_group",
    "speaker_ageless", "traits", "speaker_traits", "reason", "reasoning",
    "explanation", "confidence", "evidence", "judge", "judgement", "why",
})


def get_exact_attribution_shift_repair(frozen_entries, response_entries, source_text,
                                      proofs, tag_evidence, snapshot_digest,
                                      known_names=(), established_names=(),
                                      speaker_aliases=None, speaker_traits=False):
    """Prepare copied exact adjacent shifts; acceptance still needs the full provider gate.

    The caller computes proofs/projection once per batch and retains the raw
    answer. No pending correction survives a failed whole native gate.
    """
    aliases = speaker_aliases or {}
    context = [frozen_entries, sorted(established_names), sorted(known_names), aliases]
    unchanged = {"entries": response_entries}
    if (speaker_traits or not source_text or snapshot_digest is None
            or get_attribution_snapshot_digest(context) != snapshot_digest):
        return unchanged
    ok, _reason, ordered = index_head_check(frozen_entries, response_entries)
    if not ok or get_attribution_snapshot_digest(response_entries) is None:
        return unchanged
    from speaker_identity import (get_alias_resolution_index,
                                  get_normalized_speaker_label,
                                  resolve_speaker_label)
    source_digest = get_attribution_source_digest(source_text)
    if source_digest is None:
        return unchanged
    alias_index = get_alias_resolution_index(
        aliases, set(established_names) | set(known_names))
    resolver_digest = get_attribution_snapshot_digest([
        sorted(set(established_names) | set(known_names)), aliases])
    proposed = copy.deepcopy(ordered)
    changes = []
    for index, proof in proofs.items():
        if (type(index) is not int or not 0 <= index < len(frozen_entries) - 1
                or frozen_entries[index].get("type") != "SPOKEN"
                or frozen_entries[index + 1].get("type") != "NARRATOR"):
            continue
        left, right = ordered[index:index + 2]
        if (left.get("speaker") != "NARRATOR"
                or not isinstance(right.get("speaker"), str)
                or (set(left) | set(right) | set(frozen_entries[index])
                    | set(frozen_entries[index + 1])) & _ATTRIBUTION_REPAIR_UNSAFE_FIELDS
                or proof.get("source_sha256") != source_digest
                or proof.get("entry_identity_sha256") != get_attribution_identity_digest(frozen_entries[index])
                or proof.get("resolver_context_sha256") != resolver_digest):
            continue
        name = get_normalized_speaker_label(right["speaker"]).upper()
        expected = _resolve_alias_canonical(proof["speaker"], aliases, alias_index)
        if (name in ("", "UNKNOWN", "NARRATOR")
                or not resolve_speaker_label(
                    _resolve_alias_canonical(name, aliases, alias_index), [expected])):
            continue
        text = frozen_entries[index + 1].get("text", "")
        if not isinstance(text, str) or not text or text != text.strip(" \t"):
            continue
        begin = proof["closing_offset"] + 1
        while begin < len(source_text) and source_text[begin] in " \t":
            begin += 1
        end = proof["reporting_tag_bounds"][1]
        while end < len(source_text) and source_text[end] in " \t":
            end += 1
        matches = _get_silent_folded_source_spans(source_text, text)
        if (end >= len(source_text) or source_text[end] not in ",.!?:;"
                or len(matches) != 1 or matches[0][0] != begin
                or matches[0][1] < end + 1):
            continue
        proposed[index]["speaker"] = expected
        proposed[index + 1]["speaker"] = "NARRATOR"
        changes.append({"code": "exact_adjacent_attribution_shift", "indexes": [index, index + 1],
                        "speaker": expected, "source_sha256": source_digest,
                        "snapshot_sha256": snapshot_digest, "quote_bounds": proof["quote_bounds"],
                        "reporting_tag_bounds": proof["reporting_tag_bounds"],
                        "closing_offset": proof["closing_offset"],
                        "resolver_context_sha256": proof["resolver_context_sha256"],
                        "name_bounds": proof["name_bounds"],
                        "narration_bounds": [begin, matches[0][1]]})
    if not changes:
        return unchanged
    quality = validate_attribution(frozen_entries, proposed, source_text,
        known_names=known_names, established_names=established_names,
        speaker_aliases=aliases, tag_evidence=tag_evidence)
    if not quality["passed"]:
        return unchanged
    return {"entries": proposed, "accepted_metadata": {
        "repairs": changes, "answer_sha256": get_attribution_snapshot_digest(proposed)}}


def validate_attribution(frozen_entries, response_entries, source_text=None,
                         known_names=None, tag_evidence=None, speaker_aliases=None,
                         established_names=None):
    """Pass 2 gate. Verifies the index+head alignment, then requires every SPOKEN
    span to have a non-empty speaker other than NARRATOR, and every NARRATOR span
    to stay NARRATOR. `known_names` (a supplied cast, upper-case) skips only the
    speaker_not_in_source check: a cast list may name a character the text never
    capitalises ("THE STRANGER") or names once ("SILAS DURGAN")."""
    known_names = known_names or frozenset()
    ok, reason, ordered = index_head_check(frozen_entries, response_entries)
    if not ok:
        return {"passed": False,
                "findings": [{"code": "alignment_violated", "message": reason,
                              **get_alignment_counts(frozen_entries, response_entries)}]}
    established_names = set(established_names or ()) | set(known_names)
    if tag_evidence is None:
        tag_evidence = get_attribution_tag_evidence(
            frozen_entries, source_text, established_names, speaker_aliases)
    aliases = speaker_aliases or {}
    alias_index = None
    established_pool = None
    from speaker_identity import get_normalized_speaker_label
    findings = []
    for i, (frozen, item) in enumerate(zip(frozen_entries, ordered), 1):
        source_line = frozen.get("text", "")
        raw_speaker = strip_roster_alias_echo(item.get("speaker"))
        speaker = (raw_speaker.strip()
                   if isinstance(raw_speaker, str) and get_normalized_speaker_label(raw_speaker)
                   else "")
        if frozen.get("type") == "SPOKEN":
            # The prompt shows each entry as {"n", "type", "text"}, so the model
            # sometimes echoes the type back as the speaker. "SPOKEN" is
            # non-empty and is not NARRATOR, so it satisfied the checks below
            # and shipped as a character name - 326 entries in one book, and
            # present in 8 of 9 books measured. UNKNOWN is deliberately not
            # rejected here: it is the placeholder stabilize_speaker_identities
            # assigns for genuinely unresolved speakers.
            if (source_text and speaker
                    and speaker.upper() not in ("UNKNOWN", "NARRATOR")
                    and speaker.upper() not in known_names
                    and get_name_attestation_verdict(speaker, source_text)
                    == NAME_ATTESTATION_UNATTESTED):
                # The roster gate filters what goes IN; nothing filtered what
                # came OUT. The model invented FUTURE_ME - the protagonist's
                # future self, a phrase the book never capitalises - and
                # shipped it on 250 entries, 13% of one book. With MAILMAN,
                # ARUMANFI and SWORD_GOD_GARU_FARION that was 279 entries,
                # 14.6% of the book, attributed to names not in the text.
                message = (
                    "The speaker does not appear in the source text."
                    if _is_uncased_letter_name(remove_silent_word_characters(speaker))
                    else ("The speaker does not appear as a name in the source text "
                          "(a name must be written capitalised at least "
                          f"{'once' if get_name_attestation_threshold(source_text) == 1 else 'twice'}, "
                          "or be a full name the text writes whose personal name is).")
                )
                findings.append({"code": "speaker_not_in_source",
                                 "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["speaker_not_in_source"],
                                 "message": message})
                continue
            if speaker.upper() in ENTRY_TYPE_NAMES:
                findings.append({"code": "speaker_is_entry_type",
                                 "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["speaker_is_entry_type"],
                                 "message": "The speaker repeats the entry type "
                                            "instead of naming a character."})
                continue
            expected_speaker = tag_evidence.get(i - 1)
            if expected_speaker and speaker.upper() not in ("UNKNOWN", "NARRATOR", ""):
                from speaker_identity import (get_alias_resolution_index,
                                              resolve_speaker_label)
                if alias_index is None:
                    alias_index = get_alias_resolution_index(
                        aliases, established_names)
                    established_pool = established_names | set(aliases.values())
                canonical = _resolve_alias_canonical(speaker.upper(), aliases, alias_index)
                expected_canonical = _resolve_alias_canonical(expected_speaker, aliases, alias_index)
                if (resolve_speaker_label(canonical, established_pool)
                        and not _is_same_tag_identity(canonical, expected_canonical, established_pool)):
                    findings.append({"code": "speaker_contradicts_source_tag",
                                     "entry_number": i, "value": speaker,
                                     "source_line": source_line,
                                     "expected": expected_speaker,
                                     "message": "The source speech tag "
                                                f"names {expected_speaker}, not {speaker}."})
            if not speaker or speaker.upper() == "NARRATOR":
                findings.append({"code": "spoken_not_named", "entry_number": i,
                                 "returned": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["spoken_not_named"],
                                 "message": "A spoken line was not assigned a character name."})
        else:  # NARRATOR (or any non-SPOKEN)
            if speaker.upper() != "NARRATOR":
                findings.append({"code": "narrator_renamed", "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["narrator_renamed"],
                                 "message": "A narrator line must keep the speaker NARRATOR."})
    return {"passed": not findings, "findings": findings}


def validate_instruct(prior_entries, response_entries, delivery_direction="off"):
    """Pass 3 gate. Verifies the index+head alignment (speaker/text are supplied
    by the frozen entry, not the model, so they cannot change), and requires a
    non-empty instruct on every entry. A delivery-direction mode (#1258) also
    requires its fields: a known gap, and in the directed modes an action, a
    delivery note (directed only; action_only discards it) and an `answers`
    that is null or an earlier entry of this request, in place of the instruct."""
    ok, reason, ordered = index_head_check(prior_entries, response_entries)
    if not ok:
        return {"passed": False,
                "findings": [{"code": "alignment_violated", "message": reason,
                              **get_alignment_counts(prior_entries, response_entries)}]}
    if delivery_direction not in DELIVERY_DIRECTIONS:
        raise ValueError(f"unknown delivery direction {delivery_direction!r}")
    directed = delivery_direction in ("directed", "action_only")
    findings = []

    def add(code, i, prior, message):
        findings.append({"code": code, "entry_number": i,
                         "source_line": prior.get("text", ""),
                         "expected": _VALIDATION_EXPECTED[code], "message": message})

    def is_text(value):
        return isinstance(value, str) and any(ch.isalnum() for ch in value)

    for i, (prior, item) in enumerate(zip(prior_entries, ordered), 1):
        if not directed and not is_text(item.get("instruct")):
            add("missing_instruct", i, prior, "Every entry needs a non-empty instruct.")
        if delivery_direction != "off" and item.get("gap") not in GAP_LABELS:
            add("invalid_gap", i, prior, "Every entry needs a gap from the allowed set.")
        if not directed:
            continue
        if not is_text(item.get("action")):
            add("missing_action", i, prior, "Every entry needs an action.")
        if delivery_direction == "directed" and not is_text(item.get("delivery")):
            add("missing_delivery", i, prior, "Every entry needs a delivery note.")
        if "answers" not in item:
            add("invalid_answers", i, prior,
                "Every directed entry needs an answers key (null when there is no reply).")
            continue
        answers = coerce_index(item.get("answers"))
        if answers is not None and (isinstance(answers, bool) or not isinstance(answers, int)
                                    or not 0 <= answers < i - 1):
            add("invalid_answers", i, prior,
                "answers must be null or the index of an earlier entry in this request.")
    return {"passed": not findings, "findings": findings}
