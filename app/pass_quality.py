"""Validators for the three-pass generation flow (segment / attribute /
instruct). Segment reuses recall_core for source-fidelity scoring; attribute and
instruct enforce a hard per-entry text freeze (they may only add fields)."""

import bisect
import copy
import hashlib
import itertools
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict, deque
from functools import lru_cache
from typing import NamedTuple

from english_noun_heads import (DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
                                HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
                                get_canonical_noun_head as _canonical_role_stem)
from recall_core import tokens, ngrams, counter_recall
from qwen_align import (CLOSERS as _SENTENCE_CLOSERS, DOTTED_TITLE_PREFIXES,
                        TERMINATORS as _SENTENCE_TERMINATORS, _SENTENCE_STARTERS, split_sentences)
from review_script import normalize_text
from silent_word_characters import (SILENT_WORD_CHARACTERS,
                                    remove_silent_word_characters,
                                    remove_silent_word_characters_with_offsets)
# Import the fidelity thresholds and introduced-character check from the
# single-pass gate so pass 1 tracks any recalibration there automatically
# (e.g. the 0.84->0.82 near-miss floor history) instead of drifting.
from chunk_quality import (MIN_SOURCE_TOKEN_RECALL, MIN_ORDERED_TRIGRAM_RECALL,
                           MIN_OUTPUT_SOURCE_RATIO, MAX_OUTPUT_SOURCE_RATIO,
                           get_introduced_non_ascii_letters,
                           get_unsupported_cyrillic_characters, get_missing_source_runs,
                           is_segment_near_miss)
from script_preflight import (_APOSTROPHE_FOLD, _APOSTROPHE_VARIANTS, find_adjacent_duplicate_blocks,
                              find_seam_duplicate_narration)

from bracket_roles import (SYSTEM_SPEAKER, is_bracket_system_row, is_model_system_allowed, is_model_system_row,
                           is_segment_type_allowed)
# Derive every quote-mark set from dialogue_spans' single PAIRED table so the
# source-map and the generator's segmenter cannot drift apart.
from dialogue_spans import (BLANK_LINE as _BLANK_LINE,
                            _DASH_HEADING_SHAPE,
                            _is_closer_shaped as _is_straight_closer_shaped,
                            HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
                            LINE_BREAK as _LINE_BREAK,
                            PAIRED as _PAIRED, QUOTE_MARKS as _DS_QUOTE_MARKS,
                            classify_german_high_marks as _classify_german_high_marks,
                            dash_line_opening_prefixes as _dash_openings,
                            dash_line_unverified_prefixes as _dash_prefixes,
                            dash_line_unverified_ranges as _dash_ranges,
                            digit_ended_german_speech_closes
                            as _digit_ended_german_speech_closes,
                            get_dash_mark as _get_dash_mark,
                            get_guillemet_direction as _get_guillemet_direction,
                            has_strong_dash_line as _has_strong_dash_line,
                            is_quote_reporting_tag as _is_quote_reporting_tag,
                            is_inch_mark as _is_inch_mark,
                            is_measurement_continuation as _is_measurement_continuation,
                            is_number_char as _is_number_char,
                            is_speech_opener_shaped
                            as _is_straight_opener_shaped,
                            iter_dash_lines as _iter_dash_lines,
                            split_dash_line as _split_dash_line)

_QUOTE_CHARS = set(_DS_QUOTE_MARKS) | {'”'}
# The marks analyze_outer_quote_regions opens a spoken region on; "does this
# chunk contain any" is the question the quotes-only refusal asks.
QUOTE_MARKS = tuple(dict.fromkeys(opener for opener, _closer in _PAIRED))
_CURLY_AND_JAPANESE_OPEN = set(QUOTE_MARKS) - {'"', '＂', '«', '»'}
# A finished sentence before a second opening quote marks a run-on quote (#624).
_SENTENCE_END = set('.!?…。！？')
# A Hangul syllable or jamo, as in the particle of `‘…했다.’라고` (#3054).
_KOREAN_GLUED_PARTICLE = re.compile("[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
_CURLY_AND_JAPANESE_CLOSE = ({closer for _opener, closer in _PAIRED
                              if closer not in ('"', '＂', '«', '»')} | {'”'})
_SELF_PAIRED = {'"', '＂'}
# Single-quoted speech normally closes in one paragraph and always within
# this many characters; an opener with no closer nearby is an apostrophe or a stray
# mark, not dialogue. The crystal-coding-time fork found an unbounded `‘` ran to
# the next stray apostrophe in a later paragraph.
_SINGLE_QUOTE_MAX_SPAN = 500
_SINGLE_QUOTE_OPEN_CLOSE = {"\u2018": "\u2019", "'": "'"}
# A straight single quote also elides: 'tis, 'em, '90s open a word, not speech.
_STRAIGHT_SINGLE_ELISION = re.compile(
    r"(?:\d|tis|twas|twere|twill|em|cause|cos|round|bout|til|till|n)(?![A-Za-z])",
    re.IGNORECASE)
# A curly mark whose own word shows an elision (#3322): `em` (them) or `n`
# (and) in lower case, straight after a word and one space, and followed by
# one space and a lower-case word (`give ‘em a hand`, `rock ‘n roll`), or `‘n’`.
# A hyphen, dash, comma, ellipsis or stop after the word may be a stammer or a
# hesitation that opens speech (`‘n-no`, `‘em… I`), and any other word, a
# capital, a digit or another lead may open speech (`‘Tis`, `‘Em,`, `‘20`), so
# main decides.
_LOCAL_ELISION = re.compile(r"(?<=[A-Za-z] )‘(?:(?:em|n)(?= [a-z])|n(?=’))")
# Words whose final apostrophe is a dialect elision as well as a closer: `an’`
# (and), `o’` (of), `ol’`, `wi’`, `th’`, and the dropped g of common verbs
# (`goin’`, `nothin’`). It is a closed list because no word shape separates a
# dropped g from an ordinary word in `-in`: `cabin’`, `train’`, `again’` and
# `Robin’` close their quotations (#2709 review 2). The dropped-g forms are not
# English words without their apostrophe. `an` and `o` are, as the article and
# the vocative (`O Lord`), so a term that ends `an’` or `O’` is read both ways.
_ELIDED_WORDS = frozenset("""
    an o ol wi th
    anythin askin beggin bein bleedin blessin breathin bringin burnin buyin
    callin carryin changin chasin climbin closin comin cookin courtin crawlin
    creepin cryin cursin cuttin dancin darlin doin dressin drinkin drivin dyin
    eatin evenin everythin fallin feelin fetchin fightin fishin fixin floatin
    flyin followin gamblin gatherin gettin goin grinnin growin hammerin hangin
    havin hearin helpin hidin hittin holdin hopin howlin huntin hurtin jumpin
    keepin kickin killin kissin knockin knowin laughin learnin leavin lettin
    listenin livin lookin losin lovin lyin makin meetin missin mornin movin
    mutterin nothin openin passin payin pickin playin puddin pullin pushin
    puttin ramblin readin ridin ringin risin rollin rovin runnin rushin sailin
    savin sayin screamin seein sellin sendin settin shakin shinin shootin
    shoutin showin shuttin singin sinkin sittin sleepin slippin smilin somethin
    speakin spendin standin startin stayin stealin stickin stoppin sufferin
    swimmin takin talkin teachin tellin thinkin throwin touchin travelin tryin
    turnin usin visitin waitin wakin walkin wantin watchin wearin whisperin
    whistlin winnin wishin wonderin workin writin yellin
""".split())
# The listed function words: `and`, `of`, `old`, `with`, `the`. Each needs a
# word after it, so a speech cannot end on one, and the elision search never
# takes one as the closer a speech left behind (`said “thanks” to the ol’ man`).
_MID_PHRASE_ELISIONS = frozenset(("an", "o", "ol", "wi", "th"))
_FINAL_WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]+$")
# The other-convention pairs a single-quoted speech can quote someone with.
# Derived from dialogue_spans' single PAIRED table (Rule 15) so guillemets and
# corner brackets cannot drift out of this set.
_DOUBLE_QUOTE_PAIRS = tuple(_PAIRED)
_DOUBLE_QUOTE_PAIR_SET = frozenset(_DOUBLE_QUOTE_PAIRS)
_PAIR_OPENERS = frozenset(opener for opener, _closer in _DOUBLE_QUOTE_PAIRS)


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


def _is_single_quote_opener(text, index, *, allow_padding=False):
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
    if not following or (not allow_padding and following.isspace()):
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
            cached = (result, tuple(dict.fromkeys(recorded)))
            memo[key] = cached
        if ambiguous is not None:
            ambiguous.extend(cached[1])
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
    previous = text[index - 1] if index else ""
    if following and following.isalnum() and not (
            (previous in _SENTENCE_END or previous in "⋯‥") and _KOREAN_GLUED_PARTICLE.match(following)):
        # Korean glues the quotative particle to the closer (`‘…했다.’라고`,
        # #3054). After sentence punctuation the mark still closes.
        return False
    if (previous.lower() == "n" and index >= 2
            and text[index - 2] in "\u2018\u2019'"):
        # `rock ’n’ roll`: this apostrophe closes the elision, not the speech.
        return False
    if (_is_possessive_shaped_mark(text, index) and limit is not None
            and memo is not None and not _text_has_paired_quote(text, memo)):
        # No paired quote exists anywhere, so no span can be adopted and the
        # ambiguity list is never read. The possessive lookahead would fall
        # through both of its branches to `False`, so this mark is a closer;
        # the ~500-character lookahead chain on `‘a s’ ` repeated is skipped
        # (#2381 gate 3 finding 2, adversarial dense-possessive input).
        # This branch runs only on the memoised walk (`memo is not None`), so
        # on a pairless chunk the memoised scan can end with an empty
        # `ambiguous` list where the uncached walk records a lookahead mark.
        # That is the only internal difference between the two builds. The
        # analysis reads `_ambiguous_single_marks` only when a span was adopted
        # or when a mark lies in a span that holds a paired quote (#2708), and
        # both need a paired quote, while the failed-range uncertainty needs a
        # pair inside the range. The analysis's outputs are therefore
        # identical; neutralising this branch makes the two builds identical
        # including the list (rev6 differential, #2381).
        return True
    if (_is_possessive_shaped_mark(text, index) and limit is not None
            and _record_possessive_continuation(
                text, index, opener, limit, ambiguous, memo)):
        # `The dogs’ “bones” are here,’`, `'The dogs' "bones",'` and
        # `… “run”, and the dogs’ bones are here,’`: the apostrophe is a plural
        # possessive, not the closer.
        return False
    return True


def _get_elided_word_before(text, index):
    """-> the listed elision, in lower case, that ends at `index`, or "".

    Only `_ELIDED_WORDS` are, in lower case or with a capital first letter
    (`Goin’ home`); a name or an ordinary word in `-in` is not.
    """
    match = _FINAL_WORD.search(text, max(0, index - 32), index)
    if match is None:
        return ""
    word = match.group()
    if (word.islower() or word.istitle()) and word.lower() in _ELIDED_WORDS:
        return word.lower()
    return ""


def _is_elided_word_before(text, index):
    """Does the word that ends at `index` read as a dialect elision (`goin’`)?"""
    return bool(_get_elided_word_before(text, index))


def _paired_quote_mark_positions(text, memo):
    """-> the positions of other-convention quote marks, cached per scan."""
    cached = memo.get("paired_marks")
    if cached is None:
        cached = [index for index, char in enumerate(text)
                  if char in _PAIRED_QUOTE_CHARS]
        memo["paired_marks"] = cached
    return cached


def _last_non_inch_mark(text, mark, memo):
    """-> the last position of `mark` in `text` that is no inch mark, or -1;
    cached per scan."""
    key = ("last_mark", mark)
    cached = memo.get(key)
    if cached is None:
        cached = text.rfind(mark)
        while cached != -1 and _is_inch_mark(text, cached, mark):
            cached = text.rfind(mark, 0, cached)
        memo[key] = cached
    return cached


def _is_nested_english_opener(text, index):
    """Does this `“` open an English quote inside `„` speech (#2775)?"""
    _closes, opens, _inches = _classify_german_high_marks(text)
    return index in opens


def _get_open_pairs_after_mark(text, mark_at, open_pairs):
    """-> `open_pairs` once the mark at `mark_at` is read, as a new mapping
    from each other-convention opener still open to its innermost open level.

    A level is a `(position, outer level)` tuple, so each opener kind keeps
    its own stack: a nested `“git”` inside `“Ma told me, ‘…“git”…’…”` closes
    only its own level, and the outer speech stays open. A mark closes only
    the most recently opened level among the openers it pairs with: the `”`
    of `“He read „Wojna”, then…”` closes the title, not the speech around it.
    A `“` that `dialogue_spans.classify_german_high_marks` reads as an English
    opener inside a `„` speech closes nothing (#2775). An inch mark changes
    nothing. A mark that closes nothing opens a level
    when it is an opener. A straight mark cannot say which way it faces, so
    one that closes a speech opened before the walk began (`tonight," he
    said`) opens a level only when `dialogue_spans.is_speech_opener_shaped`
    says so. A new level shares the levels under it, so a run of unclosed
    openers adds one tuple per mark.
    """
    mark = text[mark_at]
    if _is_inch_mark(text, mark_at, mark):
        return open_pairs
    closed = [opener for opener in open_pairs
              if (opener, mark) in _DOUBLE_QUOTE_PAIR_SET
              and not (mark == "“" and _is_nested_english_opener(text, mark_at))]
    if closed:
        opener = max(closed, key=lambda kind: open_pairs[kind][0])
        after = dict(open_pairs)
        outer = after[opener][1]
        if outer is None:
            del after[opener]
        else:
            after[opener] = outer
        return after
    if mark in _PAIR_OPENERS and (mark not in _SELF_PAIRED
                                  or _is_straight_opener_shaped(text, mark_at)):
        return {**open_pairs, mark: (mark_at, open_pairs.get(mark))}
    return open_pairs


def _get_pairs_open_at(text, index, memo):
    """-> the other-convention openers of `index`'s paragraph still open at
    `index`, as a mapping from opener to its innermost open level (see
    `_get_open_pairs_after_mark`).

    One walk over the paired marks fills the per-scan cache, so each call is a
    lookup. The walk starts afresh at each blank line: a speech that runs on
    into the next paragraph opens it again with its own mark. The walk also
    records, in `memo["pair_closes"]`, the position of each level that a mark
    closes in its own paragraph, mapped to the position of that mark.
    """
    from bisect import bisect_right
    marks = _paired_quote_mark_positions(text, memo)
    cached = memo.get("open_pair_states")
    if cached is None:
        paragraph_starts = [match.end() for match in _BLANK_LINE.finditer(text)]
        states, open_pairs, paragraph, closes = [], {}, 0, {}
        for mark_at in marks:
            while (paragraph < len(paragraph_starts)
                   and paragraph_starts[paragraph] <= mark_at):
                open_pairs = {}
                paragraph += 1
            after = _get_open_pairs_after_mark(text, mark_at, open_pairs)
            if after is not open_pairs:
                closes.update((level[0], mark_at) for opener, level in open_pairs.items()
                              if after.get(opener) is level[1])
            open_pairs = after
            states.append(open_pairs)
        cached = (states, paragraph_starts)
        memo["open_pair_states"] = cached
        memo["pair_closes"] = closes
    states, paragraph_starts = cached
    last = bisect_right(marks, index) - 1
    if last < 0 or (bisect_right(paragraph_starts, index)
                    > bisect_right(paragraph_starts, marks[last])):
        return {}
    return states[last]


def _find_orphan_single_closer(text, index, limit, memo, opener):
    """-> the later `text[index]` mark before `limit` where the elision
    reading of the closer at `index` closes the span instead, or -1.

    The mark must not start a word, and must follow punctuation or a paired
    closer (`’ome,’`). After a dialect elision (`an’`, `goin’`) it may also
    follow a letter (`’ome’ she said`), except an `s`, whose mark reads as a
    plural possessive (`the boys’ bikes`). A mark that is itself a dropped-g
    elision (`goin’ an’ singin’ “home”,’`) may be the closer too, so the search
    records it and goes on: the result is the last mark of the chain, which
    gives the longest span. A listed function word (`an’`, `o’`, `ol’`) needs a
    word after it, so it is never the closer and the search passes it. A real
    single-quote opener before it ends the search, because the later mark may
    then close that opener's quotation.

    Two pairs bound the reading. A mark inside an other-convention pair that
    opened after `index` and closes after the mark is skipped: the span would
    end inside a quotation it opened (`‘the courtin’. “I was goin’ to make
    tea.”`). And when a pair that was open at the span's `opener` closes
    in its paragraph, the result is -1: the span cannot run out of the speech
    that holds it (`“They call it ‘courtin’,” Ma said. “Fine,” said the ol’
    man.`), and a later closer inside that speech moves no speech boundary
    (`“Ma told me, ‘Your Pa said “git” an’ I got,’ an’ that was that,”`). A
    pair that opened inside the span does not bound it (`‘He said “I was
    goin’ home” an’ left,’`).
    """
    char = text[index]
    position = text.find(char, index + 1, limit)
    if position == -1:
        return -1
    from bisect import bisect_left, bisect_right
    openers = _single_quote_opener_positions(text, memo)
    at = bisect_left(openers, index + 1)
    if at < len(openers) and openers[at] < limit:
        limit = openers[at]
    marks = _paired_quote_mark_positions(text, memo)
    next_mark = bisect_right(marks, index)
    # A level open at `index` that opened before `opener` encloses the span.
    # Nothing reopens a closed level, and the walk starts afresh at a blank
    # line, so the level stayed open from `opener` to `index`. Levels that
    # opened inside the span sit above it in its kind's stack. When the
    # enclosing level closes in its paragraph, the span and every later mark
    # the elision reading could close on (all before `limit`, which ends at
    # the paragraph) lie inside that one speech, so neither reading moves a
    # speech boundary: the closer at `index` is settled. When a level that
    # opened inside the span stays open past the span (`“They call it ‘a
    # “real courtin’,” Ma said.`), it takes the speech's closer, the enclosing
    # level never closes, and the search runs on. The level is the walk's
    # reading of the marks, so it is recorded in `memo["settled_levels"]` as
    # `(opener, closer)` for the analysis to check against its own reading.
    open_at = _get_pairs_open_at(text, index, memo)
    closes = memo["pair_closes"]
    for level in open_at.values():
        while level is not None and level[0] > opener:
            level = level[1]
        if level is not None and level[0] in closes:
            # A nested English title can take the only closer of a Polish
            # speech. That pair cannot settle a term while the outer speech
            # is still missing its own closer (#2775).
            low = open_at.get("„")
            if (text[level[0]] == "“" and low is not None
                    and low[0] < level[0] and low[0] not in closes):
                continue
            memo.setdefault("settled_levels", []).append((level[0], closes[level[0]]))
            return -1
    open_marks = {}  # the openers after `index` still unclosed

    def is_inside_later_pair(position):
        nonlocal next_mark, open_marks
        while next_mark < len(marks) and marks[next_mark] < position:
            open_marks = _get_open_pairs_after_mark(text, marks[next_mark], open_marks)
            next_mark += 1
        return any(_last_non_inch_mark(text, closer, memo) > position
                   for pair in open_marks
                   for paired_opener, closer in _DOUBLE_QUOTE_PAIRS
                   if paired_opener == pair)

    elided = None
    found = -1
    while position != -1 and position < limit:
        following = text[position + 1] if position + 1 < len(text) else ""
        previous = text[position - 1]
        if not following.isalnum() and not is_inside_later_pair(position):
            if (previous in _SENTENCE_END or previous in ",;:—–-"
                    or previous in _PAIRED_CLOSERS):
                return position
            if previous.isalpha() and previous.lower() != "s":
                if elided is None:
                    elided = _is_elided_word_before(text, index)
                if elided:
                    word = _get_elided_word_before(text, position)
                    if not word:
                        return position
                    if word not in _MID_PHRASE_ELISIONS:
                        found = position
        position = text.find(char, position + 1, limit)
    return found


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
    replays every distinct mark that search recorded, so the caller sees the
    same marks as an uncached search. Without it, a possessive inside a nested
    pair re-entered the same suffix search from every spanning candidate and
    the mixed-input scan was exponential (#2381 gate 3).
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
        # Every distinct mark is kept. The analysis reads where the marks lie
        # (#2708), so replaying only the first one hid a later mark and
        # certified 16 of 200,000 fuzz chunks that the full list abstains on
        # (#2709 review). Duplicates are dropped, which keeps a hit's replay
        # bounded by the distinct marks in its range; an undeduplicated full
        # list was quadratic per hit (45 s at 450 characters on the
        # exponential input).
        cached = (result, tuple(dict.fromkeys(recorded)))
        memo[key] = cached
    if ambiguous is not None:
        ambiguous.extend(cached[1])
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
    distinct marks are all replayed on a hit, because the analysis reads where
    they lie (#2708).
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
        cached = (result, tuple(dict.fromkeys(recorded)))
        memo[key] = cached
    if ambiguous is not None:
        ambiguous.extend(cached[1])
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
        elif (own == end and ambiguous is not None
              and limit is not None and closer is not None
              and _contains_paired_quote_cached(text, position + 1, own, memo)
              and text[_find_single_quote_closer(
                  text, end + 1, limit, closer, None, memo) - 1].isalpha()):
            # A later mark closes the continuing span, but it is word-final
            # (`jurors’`) and also reads as a possessive. Then the mark before
            # the candidate can be the real closer and the candidate a quoted
            # title in narration: `‘Yes’ she said, holding up ‘Exhibit «Q»’ to
            # the jurors’ faces.` Both readings fit, so record the candidate and
            # keep the nested reading (#2709).
            ambiguous.append(position)
    return False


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
            cached = (result, tuple(dict.fromkeys(recorded)))
            memo[key] = cached
        if ambiguous is not None:
            ambiguous.extend(cached[1])
        return cached[0]
    return _walk_possessive_continuation(
        text, index, opener, limit, ambiguous, None)


def _walk_possessive_continuation(text, index, opener, limit, ambiguous, memo):
    """The uncached walk behind `_record_possessive_continuation`."""
    closer = text[index]
    later = _find_single_quote_closer(
        text, index + 1, limit, closer, ambiguous, memo)
    if later == -1:
        return False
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


def _iter_single_quote_paragraph_ends(text, start=0, stop=None):
    """Yield each break in `text[start:stop]` that ends a paragraph for single-quoted speech.

    A printed blank line ends one. A single paragraph separator (U+2029) does
    not: it may occur inside one closed speech (#2568, #2862). The scanner and
    the #3322 pause bounds share this one rule.
    """
    stop = len(text) if stop is None else stop
    # Bounded searches, one break at a time (#2331 review 2).
    while match := _BLANK_LINE.search(text, start, stop):
        if match.group() != "\u2029":
            yield match
        start = match.end()


def _single_quote_span_limit(text, index):
    """The end bound for a span opened at `index` (#2331)."""
    limit = min(index + _SINGLE_QUOTE_MAX_SPAN + 1, len(text))
    # Bound the paragraph search too: an unbounded search rescanned the rest
    # of a quote-heavy chunk for every opener (#2331 review 2).
    paragraph = next(_iter_single_quote_paragraph_ends(text, index + 1, limit), None)
    return paragraph.start() if paragraph else limit


def _is_single_quote_apostrophe(text, pos, start, end):
    """True when `text[pos]` is an intra-word apostrophe, `’n’` elision, or plural possessive."""
    following = text[pos + 1] if pos + 1 < end else ""
    previous = text[pos - 1] if pos > start else ""
    if following and following.isalnum():
        return True
    if previous.lower() == "n" and pos - 2 >= start and text[pos - 2] in "\u2018\u2019'":
        return True
    return previous.lower() == "s"


def _has_balanced_single_quotes_in_slice(text, start, end, memo=None):
    """True when single-quote glyphs inside `text[start:end]` are balanced."""
    stack = []
    for pos in range(start, end):
        char = text[pos]
        if (stack and char == stack[-1][1]
                and _record_single_quote_closer(
                    text, pos, end, stack[-1][0], None, memo)):
            stack.pop()
            continue
        inner_closer = _SINGLE_QUOTE_OPEN_CLOSE.get(char)
        if inner_closer is not None and _is_single_quote_opener(text, pos):
            stack.append((pos, inner_closer))
            continue
        if (not stack and char in ("\u2019", "'")
                and not _is_single_quote_apostrophe(text, pos, start, end)):
            return False
    return not stack


def _has_only_nested_single_quotes_in_paired(text, start, end, memo=None):
    """True when paired quotes balance and any inner single quotes stay balanced inside them."""
    intervals = _paired_quote_intervals(text, start, end)
    if intervals is None:
        return False

    def _gap_has_unscoped_single(gap_start, gap_end):
        for i in range(gap_start, gap_end):
            ch = text[i]
            if ch in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, i):
                return True
            if ch in ("\u2019", "'") and not _is_single_quote_apostrophe(text, i, start, end):
                return True
        return False

    cursor = start
    for q_open, q_close in intervals:
        if _gap_has_unscoped_single(cursor, q_open):
            return False
        if not _has_balanced_single_quotes_in_slice(text, q_open + 1, q_close, memo):
            return False
        cursor = q_close + 1
    return not _gap_has_unscoped_single(cursor, end)


def _get_scene_continuation_span(text, opener, boundary, spans, memo=None):
    """Join a failed opener to its own close before an independently closed sibling."""
    from bisect import bisect_left

    limit = min(len(text), opener + _SINGLE_QUOTE_MAX_SPAN + 1)
    marker = _SCENE_BREAK_RE.match(text, boundary, limit)
    if not marker:
        return None
    if not _has_only_nested_single_quotes_in_paired(text, opener + 1, boundary, memo):
        return None
    search_limit = limit
    para = _BLANK_LINE.search(text, marker.end(), search_limit)
    if para:
        search_limit = para.start()
    guillemet_open, guillemet_close = _get_guillemet_direction(
        text[marker.end():search_limit])
    # Paragraph-bound (`search_limit` stops at the next paragraph break), so
    # this double-quote stack cannot see the blank line `is_paragraph_final_closer`
    # requires (#2807). Revisit if a future change widens its window.
    pairs = {"“": "”", "「": "」", "『": "』"}
    if guillemet_open:
        pairs[guillemet_open] = guillemet_close
    closers = set(pairs.values())
    closer = _SINGLE_QUOTE_OPEN_CLOSE[text[opener]]
    has_paired = _contains_paired_quote_cached(text, opener + 1, search_limit, memo)
    dq_stack = []
    dq_open = -1
    end = -1
    sentence_end = -1
    for pos in range(marker.end(), search_limit):
        char = text[pos]
        depth = len(dq_stack)
        if char in _SELF_PAIRED:
            if not _is_inch_mark(text, pos, char):
                if dq_stack and dq_stack[-1] == char:
                    dq_stack.pop()
                else:
                    dq_stack.append(char)
        elif char == "„":
            dq_stack.append("„")
        elif char == "“":
            if _is_inch_mark(text, pos, char):
                continue
            if dq_stack and dq_stack[-1] == "„" and not _is_nested_english_opener(text, pos):
                dq_stack.pop()
            else:
                dq_stack.append("”")
        elif char == "”" and dq_stack and dq_stack[-1] == "„":
            dq_stack.pop()
        elif char in pairs:
            dq_stack.append(pairs[char])
        elif char in closers:
            if not dq_stack or dq_stack[-1] != char:
                return None
            dq_stack.pop()
        # Sentence punctuation may precede one or more balanced inner closes.
        if char in _SENTENCE_END or (len(dq_stack) < depth and sentence_end == pos - 1):
            sentence_end = pos
        if depth == 0 and dq_stack:
            dq_open = pos
            continue
        if depth and not dq_stack:
            if not _has_balanced_single_quotes_in_slice(text, dq_open + 1, pos, memo):
                return None
            dq_open = -1
            continue
        if dq_stack:
            continue
        if char == closer:
            following = text[pos + 1] if pos + 1 < len(text) else ""
            previous = text[pos - 1] if pos else ""
            is_apostrophe = (
                bool(following and following.isalnum())
                or (previous.lower() == "n" and pos >= 2
                    and text[pos - 2] in "\u2018\u2019'")
                or (_is_possessive_shaped_mark(text, pos) and has_paired)
            )
            if not is_apostrophe:
                end = pos
                break
        if char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, pos):
            return None
        if (char in ("\u2019", "'") and char != closer
                and not _is_single_quote_apostrophe(text, pos, marker.end(), search_limit)):
            return None
    if end <= marker.end() or dq_stack or sentence_end != end - 1:
        return None
    adjacent = _NEXT_SINGLE_MARK.match(text, end + 1)
    if not adjacent:
        return None
    sibling = adjacent.start(1)
    if text[sibling] == text[opener]:
        return None
    at = bisect_left(spans, (sibling,))
    if at == len(spans) or spans[at][0] != sibling:
        return None
    return opener, opener + 1, end, end


def _exclude_enclosed_spans(spans, ranges):
    """Filter ordered spans by strictly enclosing opener offsets in ordered ranges."""
    if not ranges:
        return spans
    result = []
    index = furthest_end = 0
    for span in spans:
        while index < len(ranges) and ranges[index][0] < span[0]:
            furthest_end = max(furthest_end, ranges[index][1])
            index += 1
        if span[0] >= furthest_end:
            result.append(span)
    return result


def _scan_single_quoted_speech_spans(text, *, mixed_siblings=True):
    """-> (spans, failed_ranges, ambiguous_marks, elision_spans,
    settled_levels); the one scan (#2331).

    `elision_spans` holds, for each top-level closer recorded as a possible
    dialect elision, the span the elision reading would give instead. They are
    never speech; they only let the analysis see a nested quote that reading
    would put inside the speech (#2709). `settled_levels` holds, for each
    word-final closer settled because an enclosing pair closes in its
    paragraph, that pair's `(opener, closer)` positions as the walk read them.
    """
    spans, failed_ranges, ambiguous, index, length = [], [], [], 0, len(text)
    elision_spans = []
    memo = {}
    while index < length:
        closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[index])
        if closer is None or not _is_single_quote_opener(text, index):
            index += 1
            continue
        limit = _single_quote_span_limit(text, index)
        stack = [(index, closer)]
        cursor = index + 1
        closed = False
        while cursor < limit:
            level_closer = stack[-1][1]
            if (text[cursor] == level_closer
                    and _record_single_quote_closer(text, cursor, limit,
                                                    stack[-1][0], ambiguous,
                                                    memo)):
                stack.pop()
                if not stack:
                    if text[index + 1:cursor].strip():
                        spans.append((index, index + 1, cursor, cursor))
                    orphan = (_find_orphan_single_closer(text, cursor, limit, memo, index)
                              if text[cursor - 1].isalpha() else -1)
                    if orphan != -1:
                        # A word-final elision (`an’`, `goin’`) also reads as
                        # the closer. When a later mark closes with no opener
                        # before it, the elision reading closes there instead:
                        # `‘He said “run” an’ went ’ome,’ she said.` Both
                        # readings fit, so record the mark and the span the
                        # elision reading gives, which may be the only one to
                        # hold the nested quote (`‘He was shoutin’ “Fire!” all
                        # night,’`, #2709).
                        ambiguous.append(cursor)
                        elision_spans.append((index, index + 1, orphan, orphan))
                    index = cursor + 1
                    closed = True
                    break
            else:
                inner_closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[cursor])
                if (inner_closer is not None
                        and _is_single_quote_opener(text, cursor)):
                    stack.append((cursor, inner_closer))
            cursor += 1
        if not closed:
            # The nesting could not be resolved: nothing inside this opener's
            # range can be adopted, or a span that was only "top level" because
            # the outer quote failed would be certified as speech.
            failed_ranges.append((index, limit))
            # An opener still on the stack started inside this failed range and
            # never closed either. Record its own range as well, so a pair it
            # contains still marks the chunk uncertain: resuming after the
            # range used to hide the inner failed range (#2331 review 4). It is
            # record-only; it can exclude spans found after the jump.
            # Only the innermost open range is recorded: every earlier stack
            # range starts before it and the outer range already covers the
            # text up to `limit`, so the innermost bound is the only one that
            # can reach a pair past the outer bound. Recording the whole stack
            # made the uncertainty pass superlinear on the 75 KB all-opener
            # input.
            if len(stack) > 1:
                nested_index = stack[-1][0]
                failed_ranges.append(
                    (nested_index, _single_quote_span_limit(text, nested_index)))
            # No span starting inside a failed range can be adopted,
            # so resume after the range instead of scanning
            # every opener inside it. Without this an adversarial all-opener
            # input was O(n * 500): 75 KB took 2.5-3.6 s (#2331 review 3).
            index = limit
            continue
    # Recovery needs the raw closed siblings before any enclosing failure is applied.
    if mixed_siblings and spans and failed_ranges:
        recovered = [span for start, end in failed_ranges
                     if (span := _get_scene_continuation_span(text, start, end, spans, memo))]
        if recovered:
            opened = {span[0] for span in recovered}
            failed_ranges = [(start, end) for start, end in failed_ranges if start not in opened]
            spans = _exclude_enclosed_spans(spans, [(r[0], r[2]) for r in recovered])
            spans = sorted(spans + recovered)
    return (_exclude_enclosed_spans(spans, failed_ranges), failed_ranges, ambiguous,
            elision_spans, memo.get("settled_levels", []))


def get_single_quoted_speech_spans(text, *, mixed_siblings=True):
    """-> [(opener, content_start, content_end, closer)] for single-quoted speech.

    ONE function decides what a single-quoted speech span is, so the quote
    decision and the segment gate cannot disagree (#2331). A span opens only on
    a real opener and normally closes in its paragraph. A standalone scene
    ornament may intervene before a sentence-final close and a closed sibling
    of the other convention. The same character limit applies to both.

    A span may itself quote with single quotes (`‘He said “run” to ‘Bob’ then
    left,’`): an inner real opener raises the single-quote depth and its closer
    lowers it, so the outer span closes only at depth 0 (#2331 review 2). When
    the nesting cannot be resolved within the bound, no outer span is returned
    (abstain) instead of closing at the inner mark.
    """
    return _scan_single_quoted_speech_spans(text, mixed_siblings=mixed_siblings)[0]


def get_unambiguous_single_quoted_speech_spans(text, *, paired_openers=()):
    """-> the `get_single_quoted_speech_spans` spans that cannot be apostrophes.

    The duplicate gate reads these spans as quotation bodies, and a body cut
    at an apostrophe would refuse every copy of a line that crosses it
    (#2887). A span is kept only when both of these hold:

    - It reads as a speech of its own (`is_speech_shaped_single_span`). An
      opener straight after a word is an elision (`that ‘ere`, `give ‘em`) or
      a title, and a closer straight after a letter can be a possessive or a
      dropped letter (`haddocks’ eyes`, `o’ their`).
    - No mark from its opener to its closer has two readings in the scan (a
      plural possessive or a dialect elision that could also close it), and a
      curly opener does not start an elision (`‘Tis`) that the scan already
      refuses for the straight mark.

    For an interrupted copy the scan may also find a later orphan
    closer. Use it only when the intervening mark is a possessive or
    elision and the next speech follows a reporting tag (#2912). The
    duplicate gate supplies the openers of its trusted paired quotes,
    so the next speech can use either convention.
    """
    spans, _failed, ambiguous, elisions, _settled = _scan_single_quoted_speech_spans(text)
    marks = sorted(ambiguous)
    bodies = [span for span in spans
              if bisect.bisect_left(marks, span[0]) == bisect.bisect_right(marks, span[3])
              and not _STRAIGHT_SINGLE_ELISION.match(text, span[1])
              and is_speech_shaped_single_span(text, span)]
    if not elisions or not (bodies or paired_openers):
        return bodies
    ends = {span[0]: span[3] for span in spans}
    starts = sorted([span[0] for span in bodies] + list(paired_openers))
    for span in elisions:
        opener, start, _end, closer = span
        mark = ends.get(opener)
        if mark is None:
            continue
        following = bisect.bisect_right(starts, closer)
        if following == len(starts) or starts[following] - closer > _ATTRIBUTION_WINDOW:
            continue
        next_opener = starts[following]
        gap = text[closer + 1:next_opener]
        if ((_is_possessive_shaped_mark(text, mark) or _is_elided_word_before(text, mark))
                and not _STRAIGHT_SINGLE_ELISION.match(text, start)
                and is_speech_shaped_single_span(text, span)
                and not _BLANK_LINE.search(gap) and _is_mixed_sibling_reporting_tag(gap)):
            bodies.append(span)
    return sorted(bodies)


def is_double_quote_inside_span(text, start, end):
    """Does the single-quoted speech between these offsets quote someone with a
    paired other-convention phrase?"""
    return _contains_paired_quote(text, start, end)


# The last mark of a speech's own words before its closer (#2568). An ASCII
# `--` is the plain-text dash and also ends one; a lone `-` does not, because
# before `’` it is usually an elision (`a-’owling`).
_SPEECH_SPAN_FINAL = frozenset(".!?…,—–")


def _ends_on_speech_punctuation(text, start, end):
    """Do the quoted words `text[start:end]` end on speech punctuation (#2568)?

    `Run!` and `Go --` do. A title (`Hamlet`) or a word before a nested
    quote's closer does not.
    """
    words = text[start:end].rstrip()
    if words[-1:] in _PAIRED_CLOSERS:
        last = start + len(words) - 1
        if any(close == last for _, close in _paired_quote_ranges(text, start, last + 1)):
            words = words[:-1].rstrip()
    return words[-1:] in _SPEECH_SPAN_FINAL or words.endswith("--")


def is_speech_shaped_single_span(text, span):
    """Is this closed single-quoted span a speech of its own (#2568)?

    In a chunk that also pairs double quotes, a single span that nests a pair
    can be speech (`‘I told him “go” before dawn.’ “Let me in,” Mara said.`)
    or a quotation in the narration of a double-quoted book (`He read ‘the
    sign said “closed”’ twice.`). Speech opens where a sentence or clause can
    start: at the start of the text or a paragraph, or after punctuation,
    never straight after a word. A single line break is a hard wrap, read as
    a space, so a quotation wrapped onto the next line after `He read` is
    still after a word. A colon requires an explicit speech tag because
    `read:` can introduce an inscription (#2690). Speech punctuation may
    sit just inside the final nested pair (#2860).

    The marks alone cannot tell a narration quotation that follows a comma, a
    dash or a bracket and ends on that punctuation (`His motto, ‘never say
    “never”,’ was gone.`) from speech, so such a quotation is adopted. No
    rule binds its role when the quotation sits in narration (#2861).
    """
    opener, start, end, _closer = span
    before = opener
    while before and text[before - 1].isspace():
        before -= 1
    if not _is_paragraph_continuation_opener(text, opener):
        if text[before - 1].isalnum():
            return False
        if text[before - 1] == ":":
            lead = _AUTO_REPORTING_CLAUSES[True][0].search(text, max(0, before - _AUTO_CONTEXT), before)
            if (not lead or _BLANK_LINE.search(lead[0])
                    or not _is_auto_reporting_subject(lead, attached=True)):
                return False
    return _ends_on_speech_punctuation(text, start, end)


def _get_adopted_single_quote_spans(text, spans, failed_ranges=(), confirmed=()):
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
        # The chunk pairs double quotes elsewhere, so a span is adopted only
        # when it reads as a speech of its own (#2568). A quotation inside the
        # narration of a double-quoted book stays unadopted unless the
        # predicate cannot tell it from speech (see its docstring).
        return [span for span in adopted if is_speech_shaped_single_span(text, span)]
    # A confirmed sibling also anchors a plain lead whose own closer was
    # recovered across a scene ornament. Adopt it as one partitionable region.
    confirmed = set(confirmed)
    scene_leads = [first for first, second in zip(spans, spans[1:])
                   if second in confirmed and _SCENE_BREAK_RE.search(text, first[1], first[2])]
    return sorted(set(adopted).union(confirmed, scene_leads))


def get_adopted_single_quote_spans(text):
    """-> the single-quoted spans this chunk adopts as its speech (#2331).

    A nested pair or a confirmed mixed-convention sibling establishes speech. A
    quoted title in narration (`Later ‘Hamlet’ was banned.`) stays narration.
    A chunk that also pairs double quotes outside every single span and every
    unresolved range may be a double-quoted book whose narration quotes
    someone. There only a span that `is_speech_shaped_single_span` accepts is
    adopted, and a confirmed sibling is not (#2568). The same list is
    the gate's only source of allowed nested marks, so decision and gate cannot
    disagree.
    """
    spans, failed_ranges, _ambiguous, _elision, _settled = _scan_single_quoted_speech_spans(text)
    _, confirmed = _get_mixed_sibling_evidence(text, spans)
    return _get_adopted_single_quote_spans(text, spans, failed_ranges, confirmed)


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


def _has_ambiguous_mark_in_paired_span(text, spans, marks):
    """Does a recorded mark lie inside, or at the closer of, a span that holds
    a paired quote? The marks are sorted once, so a chunk with many spans and
    many marks is not checked pair by pair."""
    if not marks:
        return False
    from bisect import bisect_right
    marks = sorted(marks)
    return any(bisect_right(marks, span[3]) > bisect_right(marks, span[0])
               and _contains_paired_quote(text, span[1], span[2])
               for span in spans)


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
_NEXT_LABEL_WORD = re.compile(r"\w")
_SOURCE_LABEL_TAIL = re.compile(r"[^\r\n\u2028\u2029]{1,60}")
_METADATA_PARAGRAPH = re.compile(
    r"^(?:Light Novel Adaptation found in|Original Web Novel Chapter|"
    r"Original Translation by)\b", re.IGNORECASE)


def _is_metadata_paragraph(current):
    paragraph = _BLANK_LINE.split("".join(current))[-1].strip()
    return bool(_METADATA_PARAGRAPH.match(paragraph))


def _get_source_label_candidate(prefix, mark):
    value = prefix.rstrip()
    tail = _BLANK_LINE.split(value)[-1]
    # A lone wrap after a previous quote is not a paragraph start. Strip
    # extra blank lines only after finding a real break.
    if len(tail) < len(value):
        tail = tail.lstrip()
    if not _SOURCE_LABEL_TAIL.fullmatch(tail):
        return None
    candidate = remove_silent_word_characters(tail.strip().rstrip(":："))
    words = candidate.split()
    if (not 1 <= len(words) <= 5 or
            not all(word == "???" or word[:1].isupper() for word in words) or
            (len(words) > 2 and candidate.isupper()) or
            any(char in candidate for char in ".!,;")):
        return None
    # A determiner can precede a term even when the term ends a sentence.
    # Explicit cues and corner brackets also allow pronouns and groups.
    word = candidate.casefold().rstrip("—–-")
    if (mark not in "「『" and not tail.endswith((":", "："))
            and (word.capitalize() in _SENTENCE_STARTERS or word in _SENTENCE_OPENING_WORDS
                 or re.fullmatch(_AUTO_REPORT_DET, word) or re.fullmatch(_AUTO_CLAUSE_PREPS, word))):
        return None
    return candidate, value[:-len(tail)].strip()


def _is_source_label(text, opener, close, name, raw, speech, previous_tail, next_head):
    """Check the actual outer quote before removing its printed cue (#2771)."""
    before = raw.rstrip()
    if previous_tail and opener == len(raw) and not _BLANK_LINE.search(before):
        # A cut can separate a reporting clause from its last name, even
        # after a period in a title such as "returned Mr. Vale:".
        prior = previous_tail.rstrip().rstrip(_SENTENCE_CLOSERS)
        if (prior and not _BLANK_LINE.search(previous_tail, len(previous_tail.rstrip()))
                and (prior[-1] not in _SENTENCE_END
                     or prior.endswith(".") and not _is_auto_sentence_dot(prior, len(prior) - 1))):
            return False
    if before.endswith((":", "：")):
        # A heading, introductory phrase or reporting clause is prose.
        first = name.split()[0].casefold()
        return (first not in _SENTENCE_OPENING_WORDS
                and not _DASH_HEADING_SHAPE.match(name)
                and first not in {"translation", "again", "privately", "seriously"}
                and not re.fullmatch(_AUTO_CLAUSE_PREPS, first)
                and not _SIBLING_TAG_VERB_RE.match(name))
    if _SINGLE_LINE_BREAK.search(raw, len(before)):
        return False
    if text[opener] in "「『":
        return True
    if (speech[:1].islower() or close >= len(text) or text[close].isspace()
            or not speech.endswith((".", "!", "?", "…", "—", "–", "--"))):
        return False
    word = _NEXT_LABEL_WORD.search(text, close + 1)
    if word:
        return not word[0].islower() or bool(_BLANK_LINE.search(text, close + 1, word.start()))
    if not next_head or _BLANK_LINE.search(text, close + 1):
        return True
    word = _NEXT_LABEL_WORD.search(next_head)
    return not word or not word[0].islower() or bool(_BLANK_LINE.search(next_head, 0, word.start()))


_PAIRED_CLOSERS = frozenset(closer for _opener, closer in _PAIRED)
_PAIRED_QUOTE_CHARS = frozenset(mark for pair in _PAIRED for mark in pair)
_NEXT_SINGLE_MARK = re.compile(r"[^\S\r\n\u2028\u2029]+(['‘])")


def _has_unclosed_nested_prefix(text, failed_ranges):
    # Before the second single mark arrives there is no sibling to inspect.
    # An inner mark in this lone unfinished speech cannot certify its own role.
    if failed_ranges != [(0, len(text))] or any(c in "'‘’" for c in text[1:]):
        return False
    return any(c in QUOTE_MARKS and not _is_inch_mark(text, pos, c)
               for pos, c in enumerate(text))


_SINGLE_LINE_BREAK = re.compile(r"(?:\r\n|[\r\n\u2028\u2029])[ \t]*")


def _is_possessive_shaped_mark(text, index):
    """Does the mark at `index` follow an `s` and precede whitespace (`dogs’ `)?

    The closer walkers (`_walk_single_quote_closer`,
    `_get_scene_continuation_span`) send this shape to the possessive reading:
    the mark can be a plural possessive or the end of a speech whose last word
    ends in `s`.
    """
    return (index > 0 and text[index - 1].lower() == "s"
            and index + 1 < len(text) and text[index + 1].isspace())


def _is_possessive_shaped_closer(text, index):
    """Can the closer at `index` be a plural possessive (`dogs’ `, `jurors’,`)?

    Any `s’` at the end of a word: a possessive can stand before punctuation
    (`up to the jurors’, and left`) as well as before its noun (#2901).
    """
    return (index > 0 and text[index - 1].lower() == "s"
            and (index + 1 == len(text) or not text[index + 1].isalnum()))


def _opens_sentence(text, index):
    """Does the mark at `index` open a sentence: at the start of the text or a
    paragraph, or after sentence-ending punctuation? (#2903)"""
    before = index
    while before and text[before - 1].isspace():
        before -= 1
    return (not before or _is_paragraph_continuation_opener(text, index)
            or text[before - 1] in _SENTENCE_END)


def _has_unsettled_possessive_closer(text, spans):
    """Does a span close on a possessive-shaped mark after skipping an earlier one?

    In `‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces.` both
    `Yes’` and `jurors’` can close the speech or be possessives. The scan reads
    the first as a possessive because a paired quote lies before the second,
    and the second as the closer because a later speech follows it. Either
    mark can close the span, so the marks do not settle where the speech ends
    (#2852). The closer may stand before punctuation (`jurors’,`, #2901).
    """
    for _opener, start, end, closer in spans:
        if not _is_possessive_shaped_closer(text, closer):
            continue
        mark = text[closer]
        position = text.find(mark, start, end)
        while position != -1:
            if _is_possessive_shaped_mark(text, position):
                return True
            position = text.find(mark, position + 1, end)
    return False


def _has_clipped_single_continuation(text, failed_ranges):
    """An unclosed speech, an inner quotation, then a line reopening the speech."""
    for start, _ in failed_ranges:
        limit = min(len(text), start + _SINGLE_QUOTE_MAX_SPAN + 1)
        first_break = _SINGLE_LINE_BREAK.search(text, start + 1, limit)
        if first_break is None:
            continue
        opener = text[start]
        for line in _SINGLE_LINE_BREAK.finditer(text, first_break.end(), limit):
            if text.startswith(opener, line.end()):
                if _contains_paired_quote(text, first_break.end(), line.start()):
                    return True
                break
    return False


def _is_paragraph_continuation_opener(text, index):
    """True when only whitespace holding a blank line, or the start of `text`, precedes `index`.

    A blank line is `dialogue_spans.BLANK_LINE`, so a whitespace-only line is
    one, as the single-quote walkers read it (#2709).
    """
    position = index
    while position > 0 and text[position - 1].isspace():
        position -= 1
    return position == 0 or _BLANK_LINE.search(text, position, index) is not None


_ATTRIBUTION_WINDOW = 160  # how far back the paragraph's last clause is read
_ATTRIBUTION_CLAUSE_BREAK = re.compile(r"[,!?…—–]")
_NESTED_CLAUSE_BREAK = re.compile(r"[.,!?…—–“”»]")


def _is_reopen_after_attribution(text, index, *, nested=False, at_boundary=False):
    """Does the paragraph before the reopening mark at `index` end on a reporting tag? (#2768)

    In `「Go on, Tom asked.\n\n「Then …` the first speech lost its closer
    before `Tom asked.`, so the next paragraph opens a new speech, not a
    continued one. The tag is the text after the paragraph's last clause
    break, holds no quote mark, ends a sentence and passes
    either the English or the shared dash reporting tag check.
    """
    position = index
    while position > 0 and text[position - 1].isspace():
        position -= 1
    window = _BLANK_LINE.split(text[max(0, position - _ATTRIBUTION_WINDOW):position])[-1]
    if not window or window[-1] not in _SENTENCE_END:
        return False
    # A nested closer can itself be the last boundary before the tag.
    breaks = list(_NESTED_CLAUSE_BREAK.finditer(window, 0, len(window) - 1)
                  if nested else _ATTRIBUTION_CLAUSE_BREAK.finditer(window))

    def is_tag(tail, before):
        # The dash tokenizer strips punctuation. Keep an inner quote's
        # closer from turning its own tag into an outer one (#3081).
        if tail.lstrip().startswith(("’", "'")) or any(char in _QUOTE_CHARS for char in tail):
            return False
        return (_is_mixed_sibling_reporting_tag(tail, before)
                or _is_quote_reporting_tag(tail, allow_bare=True))

    # A continued quote may have lost both the comma and the closer
    # before a short tag ("Go home he said."). Check only the final words.
    if at_boundary or _is_paragraph_continuation_opener(text, index):
        words = window.rsplit(None, 2)
        if len(words) == 3 and is_tag(" ".join(words[1:]), words[0]):
            lead = words[0]
            # A copular clause ("that's what he said") or a subject before an
            # object ("Er sagte es") belongs to the speech itself.
            if (re.search(r"\b(?:is|was|that['’]s)\s+what$", lead, re.I)
                    or words[-1].rstrip(".!?…").lower() == "es"
                    and re.search(r"\b(?:er|sie|ich|wir|du|ihr)$", lead, re.I)):
                return False
            # A closed inner line owns its following tag (#3081). A
            # dialect apostrophe or an earlier sentence does not.
            if not (any(lead.endswith(right) and left in lead[:-1] for left, right in _PAIRED)
                    or any(lead.endswith(right) and _is_single_quote_opener(lead, at)
                           for left, right in _SINGLE_QUOTE_OPEN_CLOSE.items()
                           for at, char in enumerate(lead[:-1]) if char == left)):
                return True
    if not breaks:
        return False
    tail = window[breaks[-1].end():]
    if "\n" in tail.strip():
        return False
    return is_tag(tail, window[:breaks[-1].start()])


def is_paragraph_final_closer(text, index):
    """Is the opening-shaped `“` at `index` a closing mark printed as an opener? (#2807)

    The caller has a `“` speech open. The mark directly follows sentence-ending
    punctuation and is the last non-space character of its paragraph, so it
    has nothing to open. A blank line must follow it: the end of `text` may be
    a chunk cut, which says nothing about what comes next. The next curly
    double mark after the paragraph must not be a closer: a `”` there would
    close a speech this mark opened.
    """
    if text[index] != "“" or not index or text[index - 1] not in _SENTENCE_END:
        return False
    # Only the whitespace after the mark is read, so a long paragraph costs
    # nothing per mark (#2787).
    following = index + 1
    while following < len(text) and text[following].isspace():
        following += 1
    if following == len(text) or _BLANK_LINE.search(text, index + 1, following) is None:
        return False
    for match in _CURLY_DOUBLE_MARK.finditer(text, following):
        if not _is_inch_mark(text, match.start(), match.group()):
            return match.group() == "“"
    return True


def is_paragraph_initial_opener(text, index):
    """Is the closing-shaped `”` at `index` an opening mark printed as a closer? (#2815)

    The mirror of `is_paragraph_final_closer`. The caller has no speech open.
    The mark is the first non-space character of its paragraph, and a blank
    line comes before it: the start of `text` may be a chunk cut, which says
    nothing about what came before. The next curly double mark in the same
    paragraph is a `”` that can close it.
    """
    if text[index] != "”":
        return False
    position = index
    while position > 0 and text[position - 1].isspace():
        position -= 1
    if not position or _BLANK_LINE.search(text, position, index) is None:
        return False
    paragraph = _BLANK_LINE.search(text, index + 1)
    end = len(text) if paragraph is None else paragraph.start()
    for match in _CURLY_DOUBLE_MARK.finditer(text, index + 1, end):
        if not _is_inch_mark(text, match.start(), match.group(), True, opener="“"):
            return match.group() == "”"
    return False


_CURLY_DOUBLE_MARK = re.compile("[“”]")


def _paired_quote_intervals(text, start, end, continuations=None, unpaired=None, *, content_marks=()):
    """Return top-level balanced paired-quote `(open, close)` offsets, or None if unbalanced.

    The stack is strict unless `continuations` is a list (#2735). Then a
    paragraph that opens with the open speech's own mark continues the speech,
    and the list receives that mark's offset. Once a speech reopens, every
    paragraph it runs into must open that way, or the text is unbalanced: a
    paragraph without the mark means the one before it lost its closer. A
    speech that never reopens is read as the strict stack reads it, so a
    quoted verse or letter keeps its blank lines. In this reading a `”` after
    a number is an inch mark where `analyze_outer_quote_regions` reads one:
    outside speech, or by the shared predicate inside it. A `“` that
    `dialogue_spans.classify_german_high_marks` reads as an English opener
    inside a `„` speech opens a title and does not close the speech (#2775).

    When `unpaired` is a list, an unbalanced text is not given up (#2815).
    The list receives `(begin, end)` for each stretch the walk cannot pair,
    and the walk restarts after it, so the pairs outside every stretch are
    still returned:

    - a closer with nothing to close: from the opener of the speech it broke,
      or else from the start of its paragraph, through the mark;
    - a reopened speech that a paragraph did not reopen: from its opener
      through the closer;
    - an opener that never closes: from it to the first closer after it,
      through that mark, or to just before the next opener.
    """
    reading = continuations is not None
    guillemet_open, guillemet_close = _get_guillemet_direction(text[start:end])
    pairs = {"“": "”", "「": "」", "『": "』"}
    if guillemet_open:
        pairs[guillemet_open] = guillemet_close
    closers = set(pairs.values())
    intervals = []
    begin = start
    while True:
        stack = []
        reopened = set()  # the continuation marks of the open top-level quote
        outer_open = -1
        floor = begin  # a stretch never starts before the walk that found it
        for pos in range(begin, end):
            if pos in content_marks:
                continue
            char = text[pos]
            was_empty = not stack
            broken = False
            if (reading and len(stack) == 1 and _get_reopened_closer(char, pairs) == stack[0]
                    and _is_paragraph_continuation_opener(text, pos)
                    and _is_reopen_after_attribution(text, pos)):
                # The paragraph before ends on a reporting tag, so the open
                # speech lost its closer there and this mark opens a new one
                # (#2768). The reading cannot pair the broken speech.
                if unpaired is None:
                    return None
                unpaired.append((outer_open, pos))
                stack.clear()
                outer_open = -1
                floor = pos
                was_empty = True
            if char in _SELF_PAIRED:
                if _is_inch_mark(text, pos, char):
                    # When locating unpaired stretches, let the continuation
                    # reading check a possible closer in its speech (#2314).
                    # Otherwise a real closer after a number exempts the
                    # speech and its tag from validation (#2815).
                    if (reading and unpaired is not None and len(stack) == 1
                            and not _is_inch_mark(text, pos, char, True, opener=text[outer_open])):
                        stack.pop()
                    else:
                        continue
                elif stack and stack[-1] == char:
                    if reading and stack == [char] and _is_paragraph_continuation_opener(text, pos):
                        reopened.add(pos)
                        continue
                    stack.pop()
                else:
                    stack.append(char)
            elif char == "„":
                if reading and stack == ["„"] and _is_paragraph_continuation_opener(text, pos):
                    reopened.add(pos)
                    continue
                stack.append("„")
            elif char == "“":
                if _is_inch_mark(text, pos, char):
                    continue
                if stack and stack[-1] == "„" and not _is_nested_english_opener(text, pos):
                    stack.pop()
                elif stack == ["”"] and is_paragraph_final_closer(text, pos):
                    stack.pop()
                elif reading and stack == ["”"] and _is_paragraph_continuation_opener(text, pos):
                    reopened.add(pos)
                    continue
                else:
                    stack.append("”")
            elif char == "”" and stack and stack[-1] == "„":
                stack.pop()
            elif char in pairs:
                if reading and stack == [pairs[char]] and _is_paragraph_continuation_opener(text, pos):
                    reopened.add(pos)
                    continue
                stack.append(pairs[char])
            elif char in closers:
                if (reading and char == "”" and stack in ([], ["”"])
                        and _is_inch_mark(text, pos, char, bool(stack), opener="“" if stack else None)):
                    continue
                if char == "”" and not stack and is_paragraph_initial_opener(text, pos):
                    stack.append("”")  # an opener printed as a closer (#2815)
                elif not stack or stack[-1] != char:
                    if unpaired is None:
                        return None
                    if stack:
                        unpaired.append((outer_open, pos + 1))
                    else:
                        paragraph = None
                        for paragraph in _BLANK_LINE.finditer(text, floor, pos):
                            pass
                        unpaired.append((floor if paragraph is None else paragraph.end(), pos + 1))
                    broken = True
                else:
                    stack.pop()
            if broken:
                stack.clear()
                outer_open = -1
                floor = pos + 1
                continue
            if was_empty and stack:
                outer_open = pos
                reopened.clear()
            elif not was_empty and not stack:
                if reopened:
                    for blank in _BLANK_LINE.finditer(text, outer_open, pos):
                        following = blank.end()
                        while text[following].isspace():
                            following += 1
                        if following not in reopened:
                            if unpaired is None:
                                return None
                            unpaired.append((outer_open, pos + 1))
                            broken = True
                            break
                    if broken:
                        outer_open = -1
                        floor = pos + 1
                        continue
                    continuations.extend(sorted(reopened))
                intervals.append((outer_open, pos))
                outer_open = -1
                floor = pos + 1
        if not stack:
            return intervals
        if unpaired is None:
            return None
        stop = _get_unpaired_opener_stop(text, outer_open, end, pairs)
        unpaired.append((outer_open, stop))
        begin = stop


def _get_reopened_closer(char, pairs):
    """-> the closer the open speech waits for when `char` reopens it, or None."""
    if char in _SELF_PAIRED or char == "„":
        return char
    if char == "“":
        return "”"
    return pairs.get(char)


def _get_unpaired_opener_stop(text, opener, end, pairs):
    """-> where the stretch of an opener that never closes ends (#2815).

    Through the first closing mark after it, or just before the next opening
    mark, whichever comes first; the end of the walk if neither does. A
    straight mark can open or close, so it ends the stretch before it.
    """
    for pos in range(opener + 1, end):
        char = text[pos]
        if char in _SELF_PAIRED or char in pairs or char == "„":
            if not _is_inch_mark(text, pos, char):
                return pos
        elif char == "”" or char in pairs.values():
            if not _is_inch_mark(text, pos, char):
                return pos + 1
    return end


def _has_balanced_inner_quotes(text, start, end):
    """True when every paired quote mark in `text[start:end]` is balanced."""
    return _paired_quote_intervals(text, start, end) is not None


def _get_mixed_sibling_evidence(text, spans):
    """Return uncertainty and the spans confirmed by their following clause."""
    confirmed = []
    for number, (opener, start, end, closer) in enumerate(spans):
        next_mark = _NEXT_SINGLE_MARK.match(text, closer + 1)
        if not next_mark or next_mark[1] == text[opener]:
            continue
        first_has_paired = _contains_paired_quote(text, start, end)
        second = next_mark.start(1)
        has_closed_second = (
            number + 1 < len(spans) and spans[number + 1][0] == second
        )
        second_has_paired = (
            has_closed_second
            and _contains_paired_quote(text, spans[number + 1][1], spans[number + 1][2])
        )
        is_possessive_boundary = text[end - 1].lower() == "s" and first_has_paired
        is_mixed_adopted_sibling = (
            has_closed_second and (first_has_paired or second_has_paired)
        )
        if not (is_possessive_boundary or is_mixed_adopted_sibling):
            continue
        if has_closed_second and _has_balanced_inner_quotes(text, start, end):
            second_start, second_end = spans[number + 1][1], spans[number + 1][2]
            second_text = text[second_start:second_end].rstrip()
            paragraph_end = _single_quote_span_limit(text, second)
            tail = text[second_end + 1:paragraph_end].strip()
            closer_char = re.escape(text[closer])
            if (second_text and tail and tail[-1] in _SENTENCE_END
                    and not re.search(rf"(?<!\w){closer_char}|{closer_char}(?!\w)", tail)
                    and _has_balanced_inner_quotes(text, second_start, second_end)):
                end_char = second_text[-1]
                if end_char in _PAIRED_CLOSERS and len(second_text) >= 2:
                    end_char = second_text[-2]
                ends_sentence = end_char in _SENTENCE_END
                prior_context = text[start:end]
                source_kind = _get_sibling_source_kind(prior_context, tail)
                if source_kind == "conflict":
                    return True, []
                if (not second_has_paired and _SIBLING_TAG_VERB_RE.search(tail)
                        and not _is_standalone_sibling_tag(tail, prior_context)):
                    return True, []
                if ((ends_sentence or end_char in {",", "，"})
                        and _is_mixed_sibling_reporting_tag(tail, prior_context)):
                    if source_kind in {"live", "cleared"} and not first_has_paired:
                        confirmed.append(spans[number])
                    confirmed.append(spans[number + 1])
                    continue
                if (ends_sentence and _is_evidence_upper_initial(tail)
                        and not _is_unverified_reporting_clause(tail, prior_context)):
                    confirmed.append(spans[number + 1])
                    continue
        return True, []
    return False, confirmed


def _is_title_shaped_single_span(text, span):
    """Does this single-quoted span sit where a title does, not a speech? (#2902)

    It follows a word on its line (`holding up 'Exhibit «Q»'`) and its own
    words do not end on speech punctuation. A speech after a lead-in ends on
    it (`she said ‘He said “run”,’`), and one that opens a sentence is not
    after a word.
    """
    opener, start, end, _closer = span
    before = opener
    while before and text[before - 1] in " \t":
        before -= 1
    # Read the span's own last character. The #2860 look-inside a final
    # nested pair is for speech adoption; here it would make `'Exhibit «Q.»'`
    # speech-shaped and let the gate accept it as speech.
    words = text[start:end].rstrip()
    return (before > 0 and text[before - 1].isalnum()
            and not (words[-1:] in _SPEECH_SPAN_FINAL or words.endswith("--")))


def _is_nested_straight_term(text, index, outer_opener):
    """Does the straight mark at `index` open a term quoted inside a speech? (#2770)

    In `“He called it "home" then,” Tom said.` the speech opened with `“`,
    so the straight pair quotes a word in it. The mark is opener-shaped, and
    the next straight mark in its paragraph is closer-shaped. A straight mark
    glued to the speech's words (`“Hello," she said`) closes the speech as
    before.
    """
    if outer_opener == text[index] or not _is_straight_opener_shaped(text, index):
        return False
    paragraph = _BLANK_LINE.search(text, index + 1)
    end = len(text) if paragraph is None else paragraph.start()
    return _get_straight_term_close(text, index, end) is not None


def _get_straight_term_close(text, index, end):
    mark = text[index]
    closer = text.find(mark, index + 1, end)
    if (closer > index + 1 and _is_straight_closer_shaped(text, closer)
            and not _is_inch_mark(text, closer, mark)):
        return closer
    return None


def _follows_sentence_end(text, start, mark):
    """A sentence in an earlier paragraph cannot introduce this turn."""
    before = text[start:mark].rstrip()
    return before[-1:] in _SENTENCE_END and not _BLANK_LINE.search(text, start + len(before), mark)


def _is_straight_utterance(text, close, end):
    return text[close - 1] in ",;:!?.…" or _is_quote_reporting_tag(text[close + 1:end])


def _get_same_mark_terms_end(text, index, end, *, stop_at_speech=False):
    """Return the end of the inner terms only if a separate speech closer follows (#3023)."""
    mark = text[index]
    while index >= 0 and _is_straight_opener_shaped(text, index) and not _is_straight_closer_shaped(text, index):
        close = _get_straight_term_close(text, index, end)
        if close is None or (stop_at_speech and _is_straight_utterance(text, close, end)):
            return None
        index = text.find(mark, close + 1, end)
        if index >= 0 and _is_straight_closer_shaped(text, index):
            return close + 1
    return None


# Until a closer settles the reading, plain paragraphs can be narration,
# even when the open quotation looks like a letter, verse or a footnote.
_DEFER_UNMARKED_QUOTE_PARAGRAPHS = True


def _is_quote_reopener(mark, outer_opener, openers):
    if outer_opener is not None:
        return mark == outer_opener
    return mark in openers or mark in _SELF_PAIRED


def analyze_outer_quote_regions(text, initial_depth=0, allow_open_end=False, *, mixed_siblings=True,
                                unverified_continuation=False, initial_outer_opener=None, unmarked_start=False,
                                auto_quote_roles=True, previous_tail="", next_head=""):
    """Split source into narrator/spoken regions using outer quote boundaries.

    Curly quotes may be nested. Some source dialogue also uses an inner opening
    curly quote but shares the paragraph's only closing mark with the outer
    quote; in that case the inner mark is treated as decoration, not a new
    nesting level. Quote delimiters are intentionally omitted from speakable
    text; a straight mark after a number is an inch mark, not a delimiter, and
    stays in the region.
    """
    context = dict(initial_depth=initial_depth, initial_outer_opener=initial_outer_opener,
                   allow_open_end=allow_open_end, unverified_continuation=unverified_continuation,
                   mixed_siblings=mixed_siblings, previous_tail=previous_tail, next_head=next_head,
                   unmarked_start=unmarked_start)
    regions, current, pending_source_label = [], [], None
    depth, saw_quote, repairs = initial_depth, bool(initial_depth), []
    carried_low = initial_depth == 1 and initial_outer_opener == "„"
    open_stack = ["„"] if carried_low else []
    outer_opener = None  # the mark that opened depth 1, for the inch predicate
    outer_open = None
    outer_continuations = []
    outer_pairs = []
    outer_closers = []
    carried_until = len(text) if initial_depth else 0

    def open_outer(at):
        nonlocal outer_open, outer_continuations, carried_until
        if initial_depth and carried_until == len(text):
            carried_until = at
        outer_open = at
        outer_continuations = []

    def close_outer(at):
        nonlocal outer_open, outer_continuations, carried_until
        if outer_open is not None:
            outer_pairs.append((outer_open, at, tuple(outer_continuations or ())))
        elif initial_depth and carried_until == len(text):
            carried_until = at
        outer_closers.append(at)
        outer_open = None
        outer_continuations = []
    skip_digit_close = -1
    skip_until = -1  # consumed by line-dash dialogue or a nested term
    doubtful_close = -1
    nested_straight = False
    inner_terms = []
    unverified_split = unverified_continuation or unmarked_start
    # A deferred split can still contain proven speech. Record only the
    # unmarked words whose role a reply or a paste may choose.
    uncertain_start = 0 if unmarked_start else None
    unresolved_cut = unmarked_start
    carried_ranges = []
    local_restart = None
    interrupted_turn = None
    mismatched_opener = False
    crossed_paragraph = False
    unverified_dash = False  # dash line had interior break without tag evidence
    unpaired_opener = False  # stray mid-paragraph opening quote ignored without a repair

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
    # A lone padded « title », followed by a tag on a strong dash line,
    # can belong inside the speech. Auto cannot certify that turn.
    dash_title_start = None
    if (guillemet_open == "«" and "»," in text
            and text.count("«") == text.count("»") == 1):
        for line in _iter_dash_lines(text, weak_dash=False):
            if re.search(rf"\S[{_HORIZONTAL_SPACE}]+«[{_HORIZONTAL_SPACE}]"
                         rf".*[{_HORIZONTAL_SPACE}]»,[{_HORIZONTAL_SPACE}]+\S", line.group(1)):
                dash_title_start = line.start()
                break
    dash_title = False
    split_dash = wrapped_dash = False
    dialogue_dashes = []
    # Give the shared classifier the same low mark as the walk. Keep
    # all offsets relative to the actual chunk.
    if carried_low:
        german_closes, german_opens, german_inches = (
            {at - 1 for at in offsets} for offsets in _classify_german_high_marks("„" + text))
    else:
        german_closes, german_opens, german_inches = _classify_german_high_marks(text)
    quote_positions = None
    balanced_guillemets = (guillemet_open and text.count(guillemet_open) == text.count(guillemet_close))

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

    # Two lookups below need the rest of the paragraph after a mark. Splitting
    # a copy of the whole remaining text at each mark made a long paragraph
    # quadratic (#2787), so the paragraph's end is searched once and reused
    # while the walk is inside it, and the closing marks are bisected.
    paragraph_span = [-1, -1]  # [searched from, paragraph end]
    close_positions = {}

    def paragraph_end_after(start):
        """-> the offset of the first blank line at or after `start`, or len(text).

        A search from an earlier offset that found its blank line at or after
        `start` gives the same answer: no blank line starts in between.
        """
        if not paragraph_span[0] <= start <= paragraph_span[1]:
            found = _BLANK_LINE.search(text, start)
            paragraph_span[:] = [start, len(text) if found is None else found.start()]
        return paragraph_span[1]

    def closers_after(index, count, closer="”"):
        """Return up to count matching offsets in this paragraph."""
        if closer not in close_positions:
            close_positions[closer] = [at for at, mark in enumerate(text) if mark == closer]
        positions = close_positions[closer]
        end = paragraph_end_after(index + 1)
        at = bisect.bisect_right(positions, index)
        return [pos for pos in positions[at:at + count] if pos < end]

    def is_settling_closer(index, mark):
        # Inside the chunk the walk already knows which marks only close.
        # At a cut, require the carried pair. Straight marks can also open
        # a new turn, and a high German mark can open an English title.
        if uncertain_start:
            return mark not in QUOTE_MARKS
        if mark in ("«", "»") and mark != initial_outer_opener:
            # Two » marks can tie the direction vote. A paragraph-initial
            # continuation and its matching end still belong to the same «.
            if initial_outer_opener == "«" and text.startswith("»") and mark == "»":
                return _is_straight_closer_shaped(text, index) or _is_paragraph_continuation_opener(text, index)
            # A stale carry cannot turn the next local opener into a close.
            # Even a contrary majority cannot close directly into a word.
            if (mark == guillemet_open or text[index + 1:index + 2].isalpha()
                    or text[index - 1] == ":"
                    or (text[index - 1].isspace() and text[index + 1:].lstrip()[:1].isalnum())):
                return False
        return (mark != initial_outer_opener and (initial_outer_opener, mark) in _PAIRED
                and (mark != "“" or index in german_closes))

    def has_local_speech_pair(index, mark, *, follow_reopenings=False):
        """Return None for a chain interrupted by an unmarked paragraph."""
        if mark in _SELF_PAIRED:
            end = paragraph_end_after(index + 1)
            return (_is_straight_opener_shaped(text, index)
                    and _get_straight_term_close(text, index, end) is not None
                    and not _get_same_mark_terms_end(text, index, end))
        while True:
            ends = sorted(at for left, right in _PAIRED if left == mark
                          for at in closers_after(index, 2, right))
            if not follow_reopenings:
                break
            # Only a paragraph-initial repetition can extend this speech.
            # Another opener in the prose makes the closer ambiguous.
            end = paragraph_end_after(index + 1)
            if text.find(mark, index + 1, ends[0] if ends else end) >= 0:
                return False
            if ends:
                break
            index = end
            while index < len(text) and text[index].isspace():
                index += 1
            if index == len(text):
                return False
            if text[index] != mark:
                # A later unmarked paragraph can still prove a new turn.
                return None
        return len(ends) == 1 or (len(ends) >= 2 and text.find(mark, ends[0] + 1, ends[1]) >= 0)

    def has_new_guillemet_turn(start, index):
        # A complete opposite-direction pair after a sentence or reporting
        # colon gives the lead-in a local reading. A bare mark cannot.
        lead = text[start:index].rstrip()
        return ((lead[-1:] in _SENTENCE_END or lead.endswith(":"))
                and not any(_iter_dash_lines(lead, weak_dash=False))
                and has_local_speech_pair(index, guillemet_open))

    def is_unverified_boundary(position):
        return crossed_paragraph or _is_reopen_after_attribution(text, position, at_boundary=True)

    def is_missing_close(index, mark):
        if depth != 1 or not current:
            return False
        last = next((part[-1] for part in reversed(current) if part and not part.isspace()), "")
        if mark == "“" and last in _SENTENCE_END and text[index - 1].isspace():
            return True  # English run-on speech (#624).
        if mark != outer_opener or mark not in "“「『«»":
            return False
        if mark == guillemet_open:
            # Do not take a nested title's closer in a hard-wrapped line.
            lines = _SINGLE_LINE_BREAK.split("".join(current))
            if (len(lines) < 2 or lines[-2].rstrip()[-1:] not in _SENTENCE_END
                    or (lines[-1].strip() and last not in ":：")):
                return False
            # An object clitic and auxiliary end the speaker's own clause
            # ("Il m'a dit."). The colon introduces a nested quotation.
            if lines[-1].strip() and re.search(r"\b[mt][’']a\s+dit[.!?]\s*$", lines[-2], re.I):
                return False
        elif last not in _SENTENCE_END or (mark == "“" and last not in "。！？"):
            return False
        return has_local_speech_pair(index, mark)

    # Single-quoted speech that quotes someone in another convention (#2331).
    # Its outer convention is the single quote, so the other marks inside it
    # are nested speech, not the mark that opens this chunk's speech. Only
    # spans that nest such a quote are adopted. When the chunk already pairs
    # double quotes outside them, only a speech-shaped span is adopted, so a
    # double-quoted book quoting in its narration keeps its analysis (#2568).
    # The same scan supplies the failed ranges and the complete spans the
    # analysis did not adopt. A span-start scan is not repeated (#2331).
    (_all_single_spans, _failed_single_ranges, _ambiguous_single_marks,
     _elision_single_spans, _settled_single_levels) = _scan_single_quoted_speech_spans(
        text, mixed_siblings=mixed_siblings)
    unresolved_sibling, confirmed = (False, [])
    if mixed_siblings and not initial_depth:
        unresolved_sibling, confirmed = _get_mixed_sibling_evidence(text, _all_single_spans)
    adopted_single_spans = _get_adopted_single_quote_spans(
        text, _all_single_spans, _failed_single_ranges, confirmed)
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
        for start, end in _failed_single_ranges)
    if adopted_single_spans and _ambiguous_single_marks:
        # The possessive lookahead could not choose between a nested quotation
        # and a sibling speech; the scan took the sibling reading so the spans
        # still split, but the chunk must not be certified (#2331 review 4).
        uncertain_single = True
    elif _has_ambiguous_mark_in_paired_span(
            text, _all_single_spans + _elision_single_spans,
            _ambiguous_single_marks):
        # The same unsettled reading inside a span that holds a paired quote,
        # or at its closer, in a chunk that also pairs quotes outside the
        # spans: that pair may be a quoted title's, not speech (`‘Yes’ she
        # said, holding up 'Exhibit «Q»' to the jurors’ faces. “Run!” Mara
        # yelled.`), so nothing may be certified (#2708). The span a dialect
        # elision's other reading gives counts too: in `‘He was shoutin’
        # “Fire!” all night,’ she said.` only that span holds the pair, which
        # would otherwise be certified as the only speech (#2709).
        uncertain_single = True
    plain_sibling = bool(adopted_single_spans) and any(
        not _contains_paired_quote(text, start, end) for _, start, end, _ in confirmed)
    confirmed_set = set(confirmed)
    scene_sibling = any(
        _SCENE_BREAK_RE.search(text, first[1], first[2])
        for first, second in zip(_all_single_spans, _all_single_spans[1:])
        if second in confirmed_set)
    exact_siblings = (bool(confirmed) and not _failed_single_ranges
                      and len(adopted_single_spans) == len(_all_single_spans))
    if plain_sibling or scene_sibling:
        uncertain_single = True  # Keep automatic certification withheld.
    span_by_opener = {span[0]: span for span in adopted_single_spans}
    single_openers = {opener: closer
                      for opener, _content_start, _content_end, closer
                      in adopted_single_spans}
    nested_single = False
    open_single_close = None
    opened_single_spans = []  # only spans the analysis actually adopted

    label_hints = set()

    def flush(*, opening=None):
        nonlocal pending_source_label
        raw = "".join(current)
        part = raw.strip()
        if part:
            entry = {"type": "SPOKEN" if depth else "NARRATOR", "text": part}
            if depth and pending_source_label:
                opener, name, prefix, lead = pending_source_label
                if _is_source_label(text, opener, index, name, lead, part, previous_tail, next_head):
                    entry["source_label"] = name
                    if prefix:
                        regions[-1]["text"] = prefix
                    else:
                        regions.pop()
                elif index < len(text):
                    label_hints.add(opener)
            regions.append(entry)
        pending_source_label = None
        # The text after a doubtful German close can still be part of
        # the speech. Never delete it as the next speaker's name (#3017).
        if (opening is not None and part
                and (doubtful_close < 0 or opening - len(raw) > doubtful_close + 1 or _BLANK_LINE.search(raw))):
            candidate = _get_source_label_candidate(raw, text[opening])
            if candidate:
                pending_source_label = (opening, *candidate, raw)
        current.clear()

    # The depth before each character, kept only when the scan settled a
    # term on a pair it read as enclosing (see below).
    depth_trace = [] if _settled_single_levels else None
    for index, char in enumerate(text):
        if depth_trace is not None:
            depth_trace.append(depth)
        if index < skip_until or index == skip_digit_close:
            continue
        if (uncertain_start is not None and char in _PAIRED_QUOTE_CHARS
                and not (index == 0 and (initial_outer_opener, char) in _PAIRED)
                and index not in german_inches
                and not _is_inch_mark(text, index, char, bool(depth), opener=outer_opener)):
            # Each interrupted turn adds a level. A title in another
            # style between turns does not close the interrupted speech.
            restart_depth = depth == 1 or interrupted_turn == (char, depth)
            if index > uncertain_start and not is_settling_closer(index, char):
                carried_ranges.append((uncertain_start, index))
                if (uncertain_start == 0 and depth == 1 and char == guillemet_open
                        and initial_outer_opener == guillemet_close
                        and has_new_guillemet_turn(0, index)):
                    local_restart = (0, 0)
                # A same-style « after a colon may be nested. Low quotes
                # and reversed guillemets can follow a reporting clause.
                low_or_reversed = char in ("„", "»")
                if (local_restart is None and restart_depth and char == (outer_opener or initial_outer_opener)
                        and (low_or_reversed or _follows_sentence_end(text, uncertain_start, index))):
                    paired = has_local_speech_pair(index, char, follow_reopenings=low_or_reversed or char == "«")
                    if paired:
                        local_restart = (index, len(regions))
                    elif paired is None and not _is_straight_closer_shaped(text, index):
                        interrupted_turn = (char, depth + 1)
            elif uncertain_start == 0 and text[:1] == "»" and initial_outer_opener == "«":
                # Retain the paragraph-initial continuation mark for the
                # gate, without exempting the words before the second ».
                carried_ranges.append((0, 1))
            uncertain_start = None
        if index == dash_title_start and not depth:
            dash_title = True
        if (dash_is_dialogue and not depth
                and _get_dash_mark(text, index)[1] == "strong"
                and not text[text.rfind("\n", 0, index) + 1:index].strip(_HORIZONTAL_SPACE)):
            # Continental line-dash dialogue: split at evidenced tags via the
            # single shared rule in dialogue_spans (#2329).
            flush()
            line_end = text.find("\n", index)
            if line_end == -1:
                line_end = len(text)
            parts, ambiguous = _split_dash_line(text, index + 1, line_end)
            # A new tag split must not certify a hard-wrapped speech as
            # narration on its second physical line, even in another turn.
            if len(parts) > 1:
                split_dash = True
            if parts and line_end < len(text):
                last = text[index:line_end].rstrip()[-1]
                following = line_end + 1
                while following < len(text) and text[following] in _HORIZONTAL_SPACE:
                    following += 1
                # In a chunk whose paragraphs are separated by blank lines, a
                # text line directly under a dash line is a wrap, whatever
                # punctuation ends the dash line.
                if ((last not in _SENTENCE_END or _BLANK_LINE.search(text))
                        and following < len(text) and not text[following].isspace()
                        and not _get_dash_mark(text, following)[0]):
                    wrapped_dash = True
                elif last in ",;:":
                    # A comma, semicolon or colon continues the speech past a
                    # blank line (verse, a letter, a list).
                    while following < len(text) and text[following].isspace():
                        following += 1
                    if following < len(text) and not _get_dash_mark(text, following)[0]:
                        wrapped_dash = True
            if ambiguous:
                unverified_dash = True
            # The model may label any part SYSTEM. Its exact text excludes
            # the dialogue separators, but keeps literal punctuation.
            gap_start = index
            for part_type, part_start, part_end in parts:
                for i in range(gap_start, part_start):
                    dialogue_dashes.extend(range(i, i + _get_dash_mark(text, i)[0]))
                gap_start = part_end
                part_text = text[part_start:part_end].strip()
                if part_text:
                    regions.append({"type": part_type, "text": part_text})
                    saw_quote = True
            skip_until = line_end
            continue
        if not depth:
            interrupted_turn = None
            unresolved_cut = False
            crossed_paragraph = False
            unverified_continuation = False
        # A completed single-quoted span may contain a paragraph
        # separator (#2568). Its known closer still bounds the speech.
        if (depth and open_single_close is None and char.isspace()
                and (blank := _BLANK_LINE.match(text, index))):
            flush()
            following = blank.end()
            while following < len(text) and text[following].isspace():
                following += 1
            if following < len(text):
                # The carried mark identifies a continuation. Only local
                # marks participate in the inch and nesting rules.
                if _is_quote_reopener(text[following], outer_opener or initial_outer_opener, openers):
                    unverified_continuation |= is_unverified_boundary(following)
                    unverified_split |= unverified_continuation
                else:
                    if depth == 1:
                        outer_continuations = None
                    crossed_paragraph = _DEFER_UNMARKED_QUOTE_PARAGRAPHS
                    if crossed_paragraph and uncertain_start is None:
                        uncertain_start = following
                    # A different opener can bring its own closer. Only
                    # a complete local pair can prove it was nested.
                    if crossed_paragraph and text[following] in QUOTE_MARKS:
                        mismatched_opener = True
            skip_until = following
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
            if exact_siblings:
                span = span_by_opener[index]
                regions.append({"type": "SPOKEN", "text": text[span[1]:span[2]].strip()})
                opened_single_spans.append(span)
                outer_pairs.append((span[0], span[3], ()))
                outer_closers.append(span[3])
                nested_single = saw_quote = True
                skip_until = span[3] + 1
                continue
            depth = 1
            outer_opener = char
            open_outer(index)
            open_single_close = single_openers[index]
            opened_single_spans.append(span_by_opener[index])
            nested_single = True
            saw_quote = True
            continue
        if (open_single_close is not None and index == open_single_close
                and depth == 1):
            flush()
            close_outer(index)
            depth = 0
            outer_opener = None
            open_single_close = None
            continue
        if char == "“" and index in german_inches:
            current.append(char)
            saw_quote = True
            continue
        if char == "“" and open_stack and open_stack[-1] == "„":
            # A nested English title gets its own level, just as in the
            # interval walk. Keep the #2463 repair for ambiguous digit tails
            # (`„6“”`, `„Na 6“.”`): the marks cannot prove a German close.
            nested = index in german_opens
            if skip_digit_close >= 0:
                # The classifier already consumed this opener at the
                # ambiguous digit. Its next high mark can still close it.
                skip_digit_close = -1
                nested = False
            if index and index in german_closes and _is_number_char(text[index - 1]):
                after = next_quote_after(index)
                if after is not None and text[after] == "”":
                    if not _digit_ended_german_speech_closes(text, index) or any(
                            ch.isalnum() for ch in text[index + 1:after]):
                        # This ambiguous pair is decoration. It consumes
                        # neither the speech's opener nor its real closer.
                        skip_digit_close = after
                        continue
            if nested:
                depth += 1
                open_stack.append(char)
                continue
            if (depth == 1 and index in german_closes and text[index + 1:index + 2].isalnum()
                    and _is_straight_opener_shaped(text, index)):
                # Two title openers share the speech's right quote (#3017).
                # Keep the apparent name with the speech, never across a
                # paragraph or a separate printed speaker cue.
                after = next_quote_after(index)
                if (after is not None and text[after] == "“" and _is_straight_opener_shaped(text, after)
                        and (close := next_quote_after(after)) is not None and text[close] == "”"
                        and close < paragraph_end_after(index + 1)
                        and not text[index + 1:after].rstrip().endswith((":", "："))
                        and _get_source_label_candidate(text[index + 1:after], text[after])):
                    skip_until = after + 1
                    inner_terms.append((index, skip_until))
                    current.append(text[index:skip_until])
                    continue
                doubtful_close = index
            if depth == 1:
                flush()
                close_outer(index)
            depth -= 1
            if depth == 0:
                outer_opener = None
            open_stack.pop()
            continue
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
                flush(opening=index if char in ('"', '“', '「', '『') else None)
                depth = 1
                outer_opener = char
                open_outer(index)
                saw_quote = True
            elif outer_opener in _SINGLE_QUOTE_OPEN_CLOSE:
                # A double quote nested inside single-quoted speech is inner
                # speech, not a new top-level quote convention (#2331).
                depth += 1
            elif _is_paragraph_continuation_opener(text, index):
                # Publishers repeat an opening quote at the start of each
                # paragraph in one continuous, multi-paragraph speech.
                if depth == 1 and outer_continuations is not None:
                    outer_continuations.append(index)
                saw_quote = True
            elif (char == '“' and balanced_guillemets and open_stack
                  and open_stack[-1] == guillemet_open and (title_close := closers_after(index, 1))
                  and text.find(guillemet_close, index + 1, title_close[0]) < 0):
                # Only a right double quote inside this speech can close
                # its title. A later speech needs its own closer (#2777).
                depth += 1
            elif (char == "“" and outer_opener in _SELF_PAIRED and (term := closers_after(index, 1))
                  and text.find(outer_opener, index + 1, term[0]) < 0
                  and (outer := closers_after(term[0], 1, outer_opener))
                  and _is_straight_closer_shaped(text, outer[0])):
                # The term and the straight speech each have a closer.
                depth += 1
            elif (char == "“" and depth == 1 and outer_opener == "“" and open_stack == ["“"]
                  and is_paragraph_final_closer(text, index)):
                flush()
                close_outer(index)
                depth = 0
                outer_opener = None
                open_stack.pop()
                continue
            elif is_missing_close(index, char):
                # The next opener begins a separate speech. Nesting it
                # would take the narration after its closer into speech.
                flush()
                open_outer(index)
                repairs.append({"code": "inferred_missing_close_quote", "position": index})
                unverified_split |= is_unverified_boundary(index)
                unresolved_cut = False
                crossed_paragraph = False
                unverified_continuation = False
                saw_quote = True
                continue
            elif char == '“':
                if len(closers_after(index, 2)) >= 2:
                    depth += 1
                else:
                    unpaired_opener = True
            else:
                depth += 1
            if char in ("„", "“") or char == guillemet_open:
                open_stack.append(char)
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
            if char == '”' and depth == 1:
                # The only possible closer can also be a measurement in
                # an unfinished speech. Require measurement evidence so
                # a name ending in a number keeps its role (#2791).
                if (_is_inch_mark(text, index, char)
                        and _is_measurement_continuation(text, index, allow_unfinished=True)):
                    doubtful_close = index
                next_close = closers_after(index, 1)
                if (next_close and text.find('“', index + 1, next_close[0]) < 0
                        and text.find('„', index + 1, next_close[0]) < 0
                        and not _is_inch_mark(text, next_close[0], '”')):
                    # Stylized cries may use one opening mark and decorative
                    # closers between fragments: “Ha!”Haha!”Hahaha!” An inch
                    # mark later in the narration is not one of those closers,
                    # so the speech closes at this mark (6” falls in narration).
                    continue
            if char == '”' and open_stack and open_stack[-1] in ('“', '„'):
                # Close the innermost English or Polish pair (#2473).
                if depth == 1:
                    flush()
                    close_outer(index)
                depth -= 1
                if depth == 0:
                    outer_opener = None
                open_stack.pop()
                continue
            if char == guillemet_close and open_stack and open_stack[-1] == guillemet_open:
                if depth == 1:
                    flush()
                    close_outer(index)
                depth -= 1
                if depth == 0:
                    outer_opener = None
                open_stack.pop()
                continue
            if depth == 1:
                flush()
                close_outer(index)
            depth -= 1
            if depth == 0:
                outer_opener = None
            continue
        if (char == guillemet_close and not depth and _is_straight_opener_shaped(text, index)
                and not _is_straight_closer_shaped(text, index)):
            # In one chunk the first paragraph starts with an orphan mark.
            # Its doubt stops before the next paragraph's lead-in.
            following = next((i for i in range(index + 1, len(text)) if text[i] in _PAIRED_QUOTE_CHARS), None)
            if (following is not None and text[following] == guillemet_open
                    and (boundary := _BLANK_LINE.search(text, index, following))
                    and has_new_guillemet_turn(boundary.end(), following)):
                carried_ranges.append((index, boundary.start()))
                unverified_split = True
        if char == '”' and _is_inch_mark(text, index, char):
            # Outside speech a `”` after a number is an inch mark (`6” wide`);
            # it neither closes nor needs the unmatched-closer repair (#2314).
            current.append(char)
            saw_quote = True
            continue
        if char == '”' and is_paragraph_initial_opener(text, index):
            # An opener printed as a closer opens the speech (#2815).
            flush(opening=index)
            depth = 1
            outer_opener = '“'
            open_outer(index)
            open_stack.append('“')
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
            if depth and _is_paragraph_continuation_opener(text, index):
                if depth == 1 and outer_continuations is not None:
                    outer_continuations.append(index)
                saw_quote = True
                continue
            if (depth == 1 and outer_opener == char
                    and (terms_end := _get_same_mark_terms_end(text, index, paragraph_end_after(index + 1)))):
                # Keep the term verbatim for a model reply, but do not
                # certify either reading of the straight marks (#3023).
                skip_until = terms_end
                inner_terms.append((index, skip_until))
                current.append(text[index:skip_until])
                nested_straight = True
                continue
            # The carried mark describes only the outer speech. At a
            # deeper cut the inner opener is unknown.
            speech_opener = outer_opener or (initial_outer_opener if initial_depth == 1 else None)
            if depth and speech_opener is not None and speech_opener not in _SELF_PAIRED and (
                    open_stack and open_stack[-1] == char
                    or _is_nested_straight_term(text, index, speech_opener)):
                # A straight pair inside a speech of another mark quotes a
                # term in it, as the pairing reads it (#2770).
                if open_stack and open_stack[-1] == char:
                    # The pair leaves the carried mark open for the next
                    # paragraph. The unmarked prefix itself stays doubtful.
                    if depth == 2 and not outer_opener:
                        unresolved_cut = False
                    depth -= 1
                    open_stack.pop()
                else:
                    depth += 1
                    open_stack.append(char)
                continue
            if (depth == 1 and outer_opener == "“" and _is_straight_opener_shaped(text, index)
                    and (possible := closers_after(index, 1, char))
                    and _is_inch_mark(text, possible[0], char)):
                unverified_split = True
            flush(opening=index if not depth else None)
            if depth:
                close_outer(index)
                depth = 0
                outer_opener = None
            else:
                depth = 1
                outer_opener = char
                open_outer(index)
            saw_quote = True
            continue
        current.append(char)
    index = len(text)  # No closing delimiter at the final flush.
    if depth:
        unverified_continuation |= is_unverified_boundary(index)
        unverified_split |= unverified_continuation
    if depth and not allow_open_end:
        flush()
        repairs.append({"code": "inferred_missing_close_quote",
                        "offset": len(text)})
        depth = 0
        outer_opener = None
    else:
        flush()
    complete = depth == 0 or allow_open_end
    leaves_speech = False
    if depth_trace is not None:
        # One sorted list of the narration characters answers each pair with
        # a bisect, so many settled terms cost no rescan of the text.
        # Whitespace is no narration: `so,"” Ma` and `so," ” Ma` read alike.
        from bisect import bisect_left
        narration = [at for at, level in enumerate(depth_trace)
                     if not level and not text[at].isspace()]
        for opener, closer in _settled_single_levels:
            at = bisect_left(narration, opener + 1)
            if at < len(narration) and narration[at] < closer:
                leaves_speech = True
                break
    if leaves_speech:
        # The scan settled a word-final closer because the walk read a pair
        # around it that closes in its paragraph. This analysis puts narration
        # somewhere strictly between that pair's marks, so it reads them
        # differently: a `»` carried in from the previous chunk, a padded
        # straight mark (`the " mark. "They…`), or an inch mark it takes as a
        # closer. The term may then straddle a speech boundary, so nothing is
        # certified. A speech the analysis closes on the mark just before the
        # walk's closer (`so,"” Ma said.`) still holds the whole term.
        uncertain_single = True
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
    result = {"regions": regions if saw_quote and complete else [], "chunk_quote_context": context,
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
              # Complete single-quoted speeches the analysis did not adopt. The
              # gate accepts them as SPOKEN rows and "quotes" mode abstains from
              # certifying when any exist (#2331 review 2).
              "unadopted_single_quote_spans": unadopted_single_spans}
    if exact_siblings:
        result["exact_sibling_regions"] = True
    if mixed_siblings and not initial_depth:
        display = _match_displayed_object(text)
        if display and display["regions"]:
            displayed = display["regions"]
            end = len(displayed[0]["text"]) + 1
            result.update(regions=displayed, exact_displayed_object=True,
                          uncertain_single_quoted_speech=True,
                          adopted_single_quote_spans=[(0, 1, end, end)],
                          unadopted_single_quote_spans=[])
            outer_pairs = [(0, end, ())]
            outer_closers = [end]
        elif (display or unresolved_sibling or _has_unclosed_nested_prefix(text, _failed_single_ranges)
              or _has_clipped_single_continuation(text, _failed_single_ranges)):
            result.update(unresolved_single_boundary=True,
                          uncertain_single_quoted_speech=True)
    if (not result.get("exact_displayed_object")
            and (_has_unsettled_possessive_closer(text, opened_single_spans)
                 or _has_unsettled_possessive_closer(text, [
                     span for span in _all_single_spans
                     if span not in opened_single_spans and _opens_sentence(text, span[0])
                     and _contains_paired_quote(text, span[1], span[2])]))):
        # The regions above take one of two readings the marks support equally,
        # so no reader may certify either (#2852). A span the analysis did not
        # adopt counts when it opens a sentence and holds a pair: the analysis
        # then reads that pair as the speech (#2903).
        result.update(unresolved_single_boundary=True,
                      uncertain_single_quoted_speech=True)
    if (not result.get("exact_displayed_object") and unadopted_single_spans
            and any(_is_title_shaped_single_span(text, span) for span in opened_single_spans)):
        # The adopted span can be a quoted title or exhibit (`holding up
        # 'Exhibit «Q»'`), while complete single-quoted spans the analysis did
        # not adopt can be the speech. The marks settle neither (#2902).
        result.update(unresolved_single_boundary=True,
                      uncertain_single_quoted_speech=True)
    if uncertain_start is not None:
        carried_ranges.append((uncertain_start, len(text)))
    if local_restart and repairs:
        # In one chunk the walk can take a new straight opener as the
        # old closer and repair the reporting tag as an unfinished speech.
        unverified_split = True
    if carried_ranges and unverified_split:
        result["unverified_carried_ranges"] = carried_ranges
        if local_restart:
            result["carried_speech_restart"] = local_restart
    if initial_depth and previous_tail:
        result["previous_quote_tail"] = previous_tail[-240:]
        result["unmarked_start"] = unmarked_start
    if carried_low and german_inches:
        result["carried_german_inches"] = sorted(german_inches)
    if initial_outer_opener:
        result["initial_outer_opener"] = initial_outer_opener
    if depth:
        result["final_outer_opener"] = outer_opener or initial_outer_opener
    if depth and (unverified_continuation or unresolved_cut):
        result["unverified_open_end"] = True
    if unverified_dash:
        # Skip cannot vouch for the speech or narration after an unresolved dash break (#3071).
        result["unverified_quote_split"] = True
        result["unverified_dash"] = True
        # The gate can still vouch for the opening speech of each unverified
        # line (#2329 finding 5); the rest of the line is unchecked.
        result["unverified_dash_prefixes"] = _dash_prefixes(text)
    if nested_straight:
        result["nested_straight"] = True
    if inner_terms:
        result["inner_quote_terms"] = inner_terms
    # Repairing an open guillemet or a title within it can carry the
    # reporting clause into the next speech (#3019 to #3022).
    if unverified_split or (split_dash and wrapped_dash) or doubtful_close >= 0 or (guillemet_open and repairs):
        result["unverified_quote_split"] = True
    if mismatched_opener and (initial_depth or depth):
        result["unverified_quote_split"] = True
    if (not initial_depth and not depth
            and (mismatched_opener or "„" in text or (guillemet_open and not balanced_guillemets))):
        # A damaged title can take its speech's only closer. Neither a
        # repaired split nor Skip can then vouch for the surrounding tags.
        paired = _paired_quote_intervals(text, 0, len(text), [])
        if repairs or paired is None or ("„" in text and _has_ambiguous_low_high_pair(text, paired, german_closes)):
            result["unverified_quote_split"] = True
    if label_hints and auto_quote_roles is True:
        # Auto still checks independent speech tags. Only a guessed role
        # at one of these openers becomes the model's choice.
        result["source_label_hints"] = sorted(label_hints)
    can_pair = (auto_quote_roles and not unverified_dash
                and not result.get("uncertain_single_quoted_speech") and not nested_single)
    balanced = not initial_depth and not depth and not repairs and not result.get("unverified_quote_split")
    if can_pair and (_all_single_spans or repairs or any(r["type"] == "SPOKEN" for r in regions)):
        if balanced:
            abstentions = []
            hint_options = {"label_hints": label_hints} if "source_label_hints" in result else {}
            if inner_terms:
                # Pair the outer speech for the reply gate. Its inner marks
                # are content, so they cannot split it into two speeches.
                hint_options["content_marks"] = {i for start, end in inner_terms for i in range(start, end)
                                                 if text[i] in _SELF_PAIRED or text[i] == "“"}
                result["auto_quote_unverified"] = True
            if '"' in text and any(row.get("source_label") for row in regions):
                # A printed cue is removed from the spoken row (#2981).
                # The positional Auto gate cannot consume it as narration.
                hint_options["straight_roles"] = False
            result.update(_get_auto_quote_reading(text, _all_single_spans, auto_quote_roles, previous_tail,
                                                  next_head, abstention_sink=abstentions,
                                                  **hint_options))
            if abstentions:
                # The quotes the parse gate left to the Step 1 model (#2625), with the reason.
                result["auto_quote_abstentions"] = abstentions
        elif repairs or unpaired_opener or _contains_paired_quote(text) or _all_single_spans:
            result["auto_quote_unverified"] = True
        if result.get("auto_quote_unverified") and not initial_depth and not depth:
            stretches = _get_unpaired_quote_stretches(text)
            if stretches:
                # The marks Auto cannot pair are left to the model (#2815).
                result["auto_quote_unpaired_ranges"] = stretches
    if dialogue_dashes:
        result["dialogue_dashes"] = dialogue_dashes
    if dash_title:
        # The title alone cannot vouch for the split in forced modes or
        # recovery either. Protect the opening speech even with analysis.
        result["unverified_quote_split"] = True
        result["unverified_dash"] = True
        result["unverified_dash_prefixes"] = _dash_openings(text)
        if auto_quote_roles:
            result["auto_quote_unverified"] = True
    if inner_terms:
        result["unverified_quote_split"] = True
    cont_by_pair = {(start_pos, end_pos): conts for start_pos, end_pos, conts in outer_pairs}
    single_outer = ([] if result.get("exact_displayed_object") else [
        span for span in _all_single_spans
        if (not initial_depth or span[0] > carried_until)
        and (outer_open is None or span[0] < outer_open)])
    merged_outer = _get_outer_quote_intervals(
        [(start_pos, end_pos) for start_pos, end_pos, _ in outer_pairs], single_outer, skip_crossings=True) or ()
    result["outer_quote_pairs"] = [(start_pos, end_pos, cont_by_pair.get((start_pos, end_pos), ()))
                                   for start_pos, end_pos in merged_outer]
    if outer_closers:
        result["outer_quote_closers"] = outer_closers
    if auto_quote_roles is True:
        complete = can_pair and balanced and _PAUSE_CANDIDATE.search(text)
        leading = previous_tail and _LEADING_PAUSE_HALF.match(text) and _TRAILING_PAUSE_HALF.search(previous_tail)
        trailing = next_head and _TRAILING_PAUSE_HALF.search(text) and _LEADING_PAUSE_HALF.match(next_head)
        if complete or leading or trailing:
            return _get_pause_analysis(text, result, _all_single_spans, complete, mixed_siblings,
                                       previous_tail, next_head)
    return result


def _get_unpaired_quote_stretches(text):
    """-> the `(begin, end)` stretches neither Auto pairing can pair (#2815).

    Empty when either pairing balances. Otherwise each stretch is where both
    readings fail: the strict pairing and the one that continues a speech
    into the next paragraph (`_paired_quote_intervals`).
    """
    strict, continued = [], []
    _paired_quote_intervals(text, 0, len(text), unpaired=strict)
    if not strict:
        return []
    _paired_quote_intervals(text, 0, len(text), [], continued)
    return [(max(low, other_low), min(high, other_high))
            for low, high in strict for other_low, other_high in continued
            if max(low, other_low) < min(high, other_high)]


def split_outer_quote_regions(text):
    """Return the outer split, including speech resolved only by Auto spans."""
    analysis = analyze_outer_quote_regions(text)
    regions = analysis["regions"]
    if not regions and not analysis.get("auto_quote_unverified"):
        spans, _ = _get_auto_quote_gate_spans(text, analysis, True)
        if spans and all(role == "SPOKEN" and 0 <= start < end < len(text) for start, end, role in spans):
            from three_pass_generate import get_forecast_quote_entries
            return get_forecast_quote_entries(text, spans)
    return regions


_LEXICAL_LABEL = r"(?:word|term|title|grade|rank|concept|skill|spell)"
_REPORTING_SUBJECT = (
    r"(?:(?i:he|she|they|i|we|you)|"
    r"(?i:the)\s+(?:[\w’'-]+\s+){0,3}[\w’'-]+|"
    r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3})"
)
_DIALOGUE_QUOTE_PREFIX = re.compile(
    rf"\b{_REPORTING_VERBS}\b(?:\s+[\w’'-]+ly)?"
    rf"(?:\s+(?:the\s+)?{_LEXICAL_LABEL})?\s*[,;:]?\s*$", re.IGNORECASE)
_PERSONAL_PRONOUN_SUBJECT = r"(?i:i|you|he|she|we|they)"
_PROPER_NAME_SUBJECT = r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3}"
_WRITTEN_MIMIC_PLURAL_NOUN = (
    r"(?:posters|signs|banners|headlines|placards|notices|"
    r"billboards|signboards|noticeboards|chalkboards|blackboards|whiteboards|"
    r"bulletin\s+boards|marquees|"
    r"leaflets|flyers|fliers|pamphlets|handbills|captions|labels|tags|plaques|"
    r"memos|bulletins|circulars|announcements|proclamations|edicts|decrees|"
    r"letters|notes|postcards|telegrams|scrolls|menus|brochures|catalogs|catalogues|"
    r"manuals|books|newspapers|magazines|journals|diaries|entries|"
    r"records|files|documents|reports|charts|maps|diagrams|"
    r"screens|displays|walls|cards|tickets|badges|stickers|articles|"
    r"inscriptions|engravings|murals|tombstones|gravestones|headstones|monuments|tablets|"
    r"(?:front|title|cover|book|printed|torn|yellowed)\s+pages)"
)
_WRITTEN_MIMIC_SINGULAR_NOUN = (
    r"(?:poster|sign|banner|headline|placard|notice|"
    r"billboard|signboard|noticeboard|chalkboard|blackboard|whiteboard|"
    r"bulletin\s+board|marquee|"
    r"leaflet|flyer|flier|pamphlet|handbill|caption|label|tag|plaque|"
    r"memo|bulletin|circular|announcement|proclamation|edict|decree|"
    r"letter|note|postcard|telegram|scroll|menu|brochure|catalog|catalogue|"
    r"manual|book|newspaper|magazine|journal|diary|entry|"
    r"record|file|document|report|chart|map|diagram|"
    r"(?:front|title|cover)\s+page|screen|display|"
    r"wall|card|ticket|badge|sticker|article|"
    r"inscription|engraving|mural|tombstone|gravestone|headstone|monument|tablet)"
)
_WRITTEN_MIMIC_DET = (
    r"(?i:the|a|an|this|that|these|those|each|every|its|their|our|one|another|"
    r"several|many|some|all|both|few|numerous|countless|various|other)"
)
_WRITTEN_MIMIC_ADJ = (
    r"(?:old|new|fresh|faded|fading|torn|weathered|peeling|yellowed|"
    r"crinkled|crumpled|folded|sealed|unopened|framed|laminated|glossy|"
    r"crisp|neat|bold|bright|dark|dim|dusty|dirty|clean|wet|damp|dry|"
    r"worn|ragged|tattered|stained|scratched|cracked|broken|"
    r"neon|glowing|flashing|blinking|lit|illuminated|hanging|"
    r"painted|printed|handwritten|typed|engraved|carved|etched|stenciled|"
    r"stamped|embossed|chalked|scrawled|"
    r"wooden|wood|brass|metal|iron|steel|tin|copper|gold|golden|silver|"
    r"stone|marble|granite|glass|paper|parchment|cardboard|plastic|"
    r"cloth|canvas|fabric|silk|linen|leather|brick|concrete|"
    r"large|small|big|little|tiny|huge|giant|enormous|massive|"
    r"tall|short|wide|narrow|long|broad|thin|thick|heavy|flat|square|round|"
    r"red|blue|green|yellow|white|black|gray|grey|brown|orange|purple|pink|"
    r"crimson|scarlet|pale|"
    r"front|back|title|cover|street|road|highway|wall|door|gate|window|"
    r"shop|store|storefront|hall|hallway|lobby|station|subway|platform|"
    r"alley|corner|fence|yard|warning|caution|danger|wanted|missing|"
    r"campaign|election|concert|theater|theatre|circus|advertising|promotional|"
    r"official|public|local|city|town|village|market|railway|airport|"
    r"hospital|museum|library|office|hotel|inn|tavern|pub|bar|cafe|restaurant)"
    r"\s+"
)
_WRITTEN_MIMIC_ABBREV_GUARD = (
    r"(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})"
    r"(?<!\b[A-Z][a-z]{3})(?<!\b[A-Z][a-z]{4})(?<!\b[A-Z][a-z]{5})"
)
_WRITTEN_MIMIC_SENT_BOUNDARY = (
    rf"(?:^|[!?\n]\s*|{_WRITTEN_MIMIC_ABBREV_GUARD}\.\s+)"
)
_WRITTEN_MIMIC_CLAUSE_BOUNDARY = r"(?:^|[.!?;,:\n])\s*"
_WRITTEN_PREP_PHRASE = (
    r"(?:\s+(?:along|on|by|in|at|over|near|above|across|around|outside|inside|beside|behind|beneath|under|from|of|for)"
    r"(?:\s+[a-z’'-]+){1,4})?"
)
_MIMICRY_VERB_PHRASE = (
    r"(?:\s+[\w’'-]+ly)?"
    r"\s+(?i:repeated|echoed|mimicked)(?:\s+[\w’'-]+ly)?"
    r"(?:\s+(?i:(?:the\s+)?(?:words?|term|phrase)))?\s*[,;:]?\s*$"
)
_MIMICRY_PRONOUN_PREFIX = re.compile(rf"\b{_PERSONAL_PRONOUN_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_MIMICRY_NAMED_PREFIX = re.compile(
    rf"(?:^|[.!?;,:\n])\s*(?!The\b|Each\b|Every\b|This\b|That\b|These\b|Those\b|His\b|Her\b|Their\b|Its\b|My\b|Our\b|Your\b|A\b|An\b)"
    rf"{_PROPER_NAME_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_WRITTEN_MIMIC_PREFIX = re.compile(
    rf"(?:"
    rf"{_WRITTEN_MIMIC_SENT_BOUNDARY}"
    rf"(?:(?i:{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"(?i:{_WRITTEN_MIMIC_ADJ})(?:{_WRITTEN_MIMIC_ADJ})?{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"[;,:]\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}{_WRITTEN_MIMIC_PLURAL_NOUN}|"
    rf"{_WRITTEN_MIMIC_CLAUSE_BOUNDARY}"
    rf"(?:(?i:each|every)\s+page|"
    rf"{_WRITTEN_MIMIC_DET}\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}"
    rf"(?:{_WRITTEN_MIMIC_PLURAL_NOUN}|{_WRITTEN_MIMIC_SINGULAR_NOUN}))"
    rf")\b{_WRITTEN_PREP_PHRASE}{_MIMICRY_VERB_PHRASE}",
)
_ACTIVE_CALLED_QUOTE_PREFIX = re.compile(
    rf"\b(?:{_PERSONAL_PRONOUN_SUBJECT}|{_PROPER_NAME_SUBJECT})"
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
_LEXICAL_TITLE_CONTEXT = re.compile(
    r"\b(?:renamed|(?:is|was)\s+titled)(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_LABEL_CONTEXT = re.compile(
    rf"\b(?:the\s+)?{_LEXICAL_LABEL}(?:\s+(?:is|was|of))?\s*$",
    re.IGNORECASE)
_LEXICAL_USAGE_CONTEXT = re.compile(
    r"(?:\b(?:his|her|their)|\b(?:use|uses|using))"
    r"\s*$", re.IGNORECASE)
_LEXICAL_QUOTE_SUFFIX = re.compile(
    r"^[ \t]+(?:magic|skill|spell|ability|technique|concept)\b")
_QUOTED_CLAUSE_END = re.compile(r"[.!?…。！？,;:，、]\s*$")
_TRAILING_QUOTE_PUNCT = re.compile(r"[.!?…。！？,;:，、\s]+$")
_INTERNAL_SPEECH_BREAK = re.compile(r"[;!?！？…]\s+\S|\b[a-z]{2,}\.\s+\S+\s+\S")


def _has_internal_clause_break(quoted_text):
    stripped = _TRAILING_QUOTE_PUNCT.sub("", quoted_text)
    return bool(_INTERNAL_SPEECH_BREAK.search(stripped))


def _get_quote_role(prefix, quoted_text, suffix, *, title_context=True, allow_ambiguous=False):
    """Return a role only when grammar strongly identifies a lexical quote."""
    if allow_ambiguous and _has_internal_clause_break(quoted_text):
        prefix = _BLANK_LINE.split(prefix)[-1]
    if (_DIALOGUE_QUOTE_PREFIX.search(prefix) or
            (allow_ambiguous and _MIMICRY_PRONOUN_PREFIX.search(prefix)) or
            _ACTIVE_CALLED_QUOTE_PREFIX.search(prefix) or
            (_CALLED_QUOTE_PREFIX.search(prefix) and
             _QUOTED_CLAUSE_END.search(quoted_text)) or
            _DIALOGUE_QUOTE_SUFFIX.search(suffix)):
        return None
    if allow_ambiguous and _WRITTEN_MIMIC_PREFIX.search(prefix):
        return "LEXICAL_QUOTE"
    if allow_ambiguous and _MIMICRY_NAMED_PREFIX.search(prefix) and re.search(r"[!?！？]", quoted_text):
        return "AMBIGUOUS"
    if (_LEXICAL_RELATION_CONTEXT.search(prefix) or (title_context and _LEXICAL_TITLE_CONTEXT.search(prefix)) or
            _LEXICAL_LABEL_CONTEXT.search(prefix)):
        return "LEXICAL_QUOTE"
    if _LEXICAL_USAGE_CONTEXT.search(prefix):
        if not allow_ambiguous or not _has_internal_clause_break(quoted_text):
            return "LEXICAL_QUOTE"
        return "AMBIGUOUS"
    if (not _QUOTED_CLAUSE_END.search(quoted_text) and
            _LEXICAL_QUOTE_SUFFIX.search(suffix)):
        return "LEXICAL_QUOTE"
    return None


def classify_lexical_quote_regions(source_text, quote_analysis, *, title_context=True):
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
                quote_role = _get_quote_role(prefix, match.group(1), suffix, title_context=title_context)
                if quote_role:
                    updated["type"] = "NARRATOR"
                    updated["quote_role"] = quote_role
                quote_cursor = match.end()
                break
        regions.append(updated)
    return {**quote_analysis, "regions": regions, "lexical_title_context": title_context}


# Auto only needs an alternative to its punctuation split when an outer mark
# can belong to narration, or another convention occurs in the narration.
# Keep the original offsets: two occurrences of a word can have different roles.
_AUTO_ARTICLE = re.compile(r"\b(?:the|an?|this|that|these|those)\s+$", re.I)
_AUTO_LABEL_RELATION = re.compile(r"\b(?:marked|labelled|labeled|(?:the|a|an) (?:label|inscription|motto))\s+$", re.I)
_AUTO_WRITTEN_SUFFIX = re.compile(
    r"^\s+(?:was|is|had been)\s+(?:printed|painted|engraved|inscribed|written)\b", re.I)
_AUTO_REFERENCE_LEAD = re.compile(r"\b(?:about|under|beside|beneath|on)\s+$", re.I)
_AUTO_WORDS = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")
_SYSTEM_WORDS = re.compile(r"\.{3}|" + _AUTO_WORDS.pattern)


LEGACY_AUTO_QUOTE_ROLES = "mixed_v1"
GROUNDED_AUTO_QUOTE_ROLES = "grounded_v1"
ATTACHED_AUTO_QUOTE_ROLES = "attached_v1"
GOVERNING_AUTO_QUOTE_ROLES = "governing_v1"
CLAUSE_AUTO_QUOTE_ROLES = "clause_v1"
READING_AUTO_QUOTE_ROLES = "reading_v1"
BOUND_AUTO_QUOTE_ROLES = "bound_v1"
READER_EVENT_AUTO_QUOTE_ROLES = "reader_event_v1"
ADJACENT_AUTO_QUOTE_ROLES = "adjacent_v1"
REFERENCE_AUTO_QUOTE_ROLES = "grounded_reference_v1"
DEVICE_AUTO_QUOTE_ROLES = "grounded_device_v1"
ASSERTION_AUTO_QUOTE_ROLES = "assertion_time_v1"
MATRIX_REPORT_AUTO_QUOTE_ROLES = "matrix_report_v1"
REPORT_SUBJECT_AUTO_QUOTE_ROLES = "report_subject_v1"
TIMED_QUALIFIER_AUTO_QUOTE_ROLES = "timed_qualifier_v1"
ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES = "attached_qualifier_v1"
QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES = "qualified_predicate_v1"
HOST_PREDICATE_AUTO_QUOTE_ROLES = "host_predicate_v1"
ORDERED_ASIDE_AUTO_QUOTE_ROLES = "ordered_aside_v1"
ASIDE_SPAN_AUTO_QUOTE_ROLES = "aside_span_v1"
MAIN_CLAUSE_AUTO_QUOTE_ROLES = "main_clause_v1"
TIME_AUTO_QUOTE_ROLES = "event_time_v1"
EVENT_AUTO_QUOTE_ROLES = "device_event_v1"
UTTERANCE_AUTO_QUOTE_ROLES = "utterance_source_v1"
CONTEXT_AUTO_QUOTE_ROLES = "context_reference_v1"
SCOPED_AUTO_QUOTE_ROLES = "scoped_reference_v1"
_AUTO_REPORT_SUBJECT_POLICIES = (True, REPORT_SUBJECT_AUTO_QUOTE_ROLES)
_AUTO_MATRIX_REPORT_POLICIES = (*_AUTO_REPORT_SUBJECT_POLICIES, MATRIX_REPORT_AUTO_QUOTE_ROLES)
_AUTO_TIMED_QUALIFIER_POLICIES = (*_AUTO_MATRIX_REPORT_POLICIES, TIMED_QUALIFIER_AUTO_QUOTE_ROLES)
_AUTO_QUALIFIER_POLICIES = (*_AUTO_TIMED_QUALIFIER_POLICIES, ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES)
_AUTO_SCOPED_POLICIES = (*_AUTO_QUALIFIER_POLICIES, QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES)
_AUTO_HOST_POLICIES = (*_AUTO_SCOPED_POLICIES, HOST_PREDICATE_AUTO_QUOTE_ROLES)
_AUTO_ORDERED_POLICIES = (*_AUTO_HOST_POLICIES, ORDERED_ASIDE_AUTO_QUOTE_ROLES)
_AUTO_ADJACENT_POLICIES = (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES, ADJACENT_AUTO_QUOTE_ROLES)
_AUTO_READER_EVENT_POLICIES = (*_AUTO_ADJACENT_POLICIES, READER_EVENT_AUTO_QUOTE_ROLES)
_AUTO_BOUND_POLICIES = (*_AUTO_READER_EVENT_POLICIES, BOUND_AUTO_QUOTE_ROLES)
_AUTO_READING_POLICIES = (*_AUTO_BOUND_POLICIES, READING_AUTO_QUOTE_ROLES)
_AUTO_CLAUSE_POLICIES = (*_AUTO_READING_POLICIES, CLAUSE_AUTO_QUOTE_ROLES)


def is_attached_auto_quote_policy(policy):
    return policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES, ATTACHED_AUTO_QUOTE_ROLES)


_AUTO_CONTEXT = 120
_AUTO_BOUND_CONTEXT = 240
_AUTO_NEIGHBOUR = re.compile(r"""["“「『«‘]|(?<!\w)'(?=\S)""")
_AUTO_DISPLAY_DETERMINER = r"(?:the|an?|this|that|my|your|his|her|our|their|[\w’'-]+[’']s)"
_AUTO_DISPLAY_SUBJECT = (
    rf"{_AUTO_DISPLAY_DETERMINER}\s+"
    r"(?:(?!(?:beside|on|in|at|near|under|behind|by|of|with|the|an?)\b)[\w’'-]+\s+){0,4}"
    r"(?P<head>[^\W\d_]+)"
    r"(?:\s+(?:on|at|in|by|near|beside|above|under)\s+(?:the|an?)\s+"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+)?")
_AUTO_DISPLAY_VERB = r"(?:reads?|bore|display(?:ed|s)|show(?:ed|s)|listed)"
_AUTO_DISPLAY_LEAD = re.compile(
    rf"(?:^|[.!?;,:])\s*{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}\s*[:,=]?\s*$", re.I)
_AUTO_DISPLAY_TAIL = re.compile(
    rf"^\s*[,]?\s*{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}(?=\s*[.!?;]|\s*$)", re.I)
_AUTO_BARE_READ = re.compile(r"\breads?\s*[:,]?\s*$", re.I)
_AUTO_NOUN_HEAD = re.compile(r"^[ \t]+(?:[a-z]|[A-Z]{2,}\b)")
_AUTO_TERM_PREDICATE = re.compile(r"^\s+(?:was|is|means|meant|needed|needs)\b", re.I)


# Keep the issuing grammar above for saved grounded_v1 jobs. In the fresh
# grammar the noun phrase ends before a manner adverb or location adjunct.
_AUTO_MODIFIER = r"(?i:[\w’'-]+ly|still|once|again|now|then|often|always|almost|also)"
_AUTO_ADVERBS = rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}"
_AUTO_LOCATION_PREP = r"(?:on|at|in|by|near|beside|above|over|under|behind|inside|outside|from)"
_AUTO_NP_WORD = rf"(?!(?i:{_AUTO_LOCATION_PREP}|of|with|through|across|towards?|and|the|an?)\b)[\w’'-]+"
_AUTO_NOMINAL = rf"(?:{_AUTO_NP_WORD}\s+){{0,3}}?{_AUTO_NP_WORD}"
# Period-terminated titles shared across tag attribution and auto letter leads (Rule 15).
_TAG_DOTTED_TITLE = (r"(?:" + "|".join(sorted(DOTTED_TITLE_PREFIXES)) + r")\.")
_TAG_ABBREVIATIONS = frozenset({
    "capt", "cmdr", "col", "gen", "lt", "maj", "sgt", "cpl", "pvt", "rev", "prof",
    "st", "fr", "sr", "m", "mme", "mlle", "messrs", "hon", "adm", "brig", "supt",
})
_TAG_OTHER_TITLE = rf"(?:{'|'.join(sorted(_TAG_ABBREVIATIONS))})\."
# A following personal subject can start its own clause ("of polished brass
# she read"). Consume the head and lower-case common words in its attachment.
_AUTO_COMMON_WORD = rf"(?!(?i:he|she|they|we|you|i|it|who|which|that)\b){_AUTO_NP_WORD}"
_AUTO_WRITTEN_DOCUMENT = (
    r"(?:letter|missive|epistle|dispatch|document|memo|diary|journal|manuscript|inventory)"
)
_AUTO_RECIPIENT_PRONOUN = r"(?:me|him|her|us|them|you)"
_AUTO_PROPER_NAME_WORD = r"(?-i:[A-Z][a-zà-öø-ÿ]*(?:[’'-][A-Z])?[a-zà-öø-ÿ]+)"
_AUTO_PROPER_HONORIFIC = rf"(?:{_TAG_DOTTED_TITLE}|{_TAG_OTHER_TITLE})"
_AUTO_HONORIFIC_NAME = rf"{_AUTO_PROPER_HONORIFIC}\s+{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD})?"
_AUTO_PROPER_RECIPIENT = (
    rf"(?:{_AUTO_PROPER_HONORIFIC}\s+)?{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD}){{0,2}}"
)
_AUTO_GROUNDED_SUBJECT = (
    rf"(?:(?:and|then|so)\s+)?(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_HONORIFIC_NAME})"
)
_AUTO_DETERMINED_NP = rf"{_AUTO_DISPLAY_DETERMINER}\s+(?:{_AUTO_COMMON_WORD}\s+){{0,1}}{_AUTO_COMMON_WORD}"
_AUTO_DOC_SUBJECT_PREFIX = (
    rf"(?:{_AUTO_DISPLAY_DETERMINER}|{_AUTO_PROPER_RECIPIENT}[’']s)"
)
_AUTO_DOC_PREP_PHRASE = (
    rf"(?:(?:from|to)\s+(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT})|"
    rf"of\s+(?:{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT}))"
)
_AUTO_DOC_MODIFIER = rf"(?![\w’'-]+(?:ing|ed)\b){_AUTO_COMMON_WORD}"
_AUTO_READ_DOC_NOUN = rf"(?:{_AUTO_WRITTEN_DOCUMENT}|decree|note|scroll|paper|message)"
_AUTO_READ_LEAD = re.compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+(?:{_AUTO_DOC_MODIFIER}\s+)?{_AUTO_READ_DOC_NOUN})\s+"
    rf"reads?(?:,?\s+(?:as\s+follows|thus))?",
    re.I,
)
_AUTO_READ_IN_DOC_LEAD = re.compile(
    rf"(?:(?:(?:and|then|so)\s+)?(?:this|that)\s+(?:is|was)\s+what\s+"
    rf"(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_PROPER_RECIPIENT})|{_AUTO_GROUNDED_SUBJECT})\s+"
    rf"read\s+in\s+{_AUTO_DOC_SUBJECT_PREFIX}\s+{_AUTO_WRITTEN_DOCUMENT}",
    re.I,
)
_AUTO_WROTE_LEAD = re.compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+[\w’'-]+,\s*[^.!?;:\n]{{1,40}},)\s+"
    rf"wrote\s+(?:to\s+)?(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_PROPER_RECIPIENT})",
    re.I,
)
_AUTO_LETTER_DOC_LEAD = re.compile(
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+"
    rf"(?:{_AUTO_DOC_MODIFIER}\s+){{0,1}}{_AUTO_WRITTEN_DOCUMENT}"
    rf"(?:\s+{_AUTO_DOC_PREP_PHRASE})?"
    rf"(?:\s+(?:ran\s+thus|stated|began|(?:is|was)\s+(?:this|as\s+follows))|"
    rf"\s+[^.!?;:,\n]{{1,40}},\s*and\s+(?:is|was)(?:,\s*word\s+for\s+word,)?\s+as\s+follows)",
    re.I,
)


def _get_last_auto_sentence(prefix):
    stripped = prefix.rstrip()
    if not stripped.endswith(":"):
        return ""
    return " ".join(_BLANK_LINE.split(stripped)[-1][:-1].split())


def _is_auto_letter_lead(prefix):
    sentence = _get_last_auto_sentence(prefix)
    if not sentence:
        return False
    return bool(
        _AUTO_READ_LEAD.fullmatch(sentence)
        or _AUTO_READ_IN_DOC_LEAD.fullmatch(sentence)
        or _AUTO_WROTE_LEAD.fullmatch(sentence)
        or _AUTO_LETTER_DOC_LEAD.fullmatch(sentence)
    )


def _get_auto_location_pattern(nominal, prepositions):
    return (rf"(?i:{prepositions})\s+(?:(?i:the|an?|his|her|their|our)\s+{nominal}|"
            r"(?i:above|below|outside|inside|upstairs|downstairs|behind|within))")


_AUTO_LOCATION = _get_auto_location_pattern(_AUTO_NOMINAL, _AUTO_LOCATION_PREP)
# #2759: a quoted term inside a noun phrase, as in "the infamous 'Hell' mode".
# These patterns are a cheap first filter. They never free a quote on their
# own: quote_role_parser.is_quoted_noun_modifier must also find the quote
# modifying the noun after it. An article and exactly one word lead to the
# quote. A second word can be a verb ("the girl screamed"), and a
# demonstrative can be a pronoun or start a clause ("that she", "the crowd
# that chanted"). A lower-case word follows the quote.
# A body with clause punctuation or a dash anywhere, or a final full stop
# before any nested closing mark or emphasis marker, is shaped like speech.
_AUTO_TERM_MODIFIER_LEAD = re.compile(r"\b(?:the|an?)\s+[^\W\d_][\w’'-]*\s+$", re.I)
_AUTO_TERM_MODIFIER_HEAD = re.compile(r"[ \t]+[a-z]")
# One set of clause marks for the #2759 term check and the #2791 hint shapes (Rule 15).
_AUTO_CLAUSE_MARKS = ",;:!?…。！？，、—–"
_AUTO_CLAUSE_SHAPED_BODY = re.compile(rf"[{_AUTO_CLAUSE_MARKS}]|--|\.[\"'’”»」』)\]_*]*\s*$")
_AUTO_COMMON_NOMINAL = rf"{_AUTO_COMMON_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_COMMON_WORD}){{0,3}}?"
_AUTO_PLACEMENT_PREP = rf"(?:{_AUTO_LOCATION_PREP}|beneath|below)"
_AUTO_QUALIFIED_LOCATION = (rf"(?:(?i:right|just|directly|immediately)\s+)?"
                            rf"{_get_auto_location_pattern(_AUTO_COMMON_NOMINAL, _AUTO_PLACEMENT_PREP)}")
_AUTO_OF_PHRASE = rf"(?i:of)\s+(?:(?i:the|an?)\s+)?{_AUTO_COMMON_NOMINAL}"
_AUTO_SUBJECT_ATTACHMENT = rf"(?:\s+{_AUTO_OF_PHRASE})?(?:\s+{_AUTO_QUALIFIED_LOCATION})?"


def _compile_auto_display_clauses(attachment):
    clause = (
        rf"{_AUTO_DISPLAY_DETERMINER}\s+(?P<noun>{_AUTO_NOMINAL})"
        rf"{attachment}{_AUTO_ADVERBS}"
        rf"(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?\s+(?P<verb>{_AUTO_DISPLAY_VERB})")
    return (re.compile(rf"(?:^|[.!?;,:])\s*{clause}\s*[:,=]?\s*$", re.I),
            re.compile(rf"^\s*,?\s*{clause}(?=\s*[.!?;]|\s*$)", re.I))


_AUTO_DISPLAY_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_DISPLAY_LEAD, _AUTO_DISPLAY_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(rf"(?:\s+{_AUTO_LOCATION})?"),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(_AUTO_SUBJECT_ATTACHMENT),
}
_AUTO_TERM_SUBJECT = re.compile(rf"\b(?:{_LEXICAL_LABEL}|phrase|expression|name|slogan|sentence)\s+$", re.I)
_AUTO_AUDIBLE_PREDICATE = re.compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)
_AUTO_BOUND_AUDIBLE_PREDICATE = re.compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in|around|round|along|"
    r"down|up|from|beyond|outside|inside|over|under|by|near|beside|past|off|into|to|against|between)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)
_AUTO_ORIGIN_PREDICATE = re.compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:came|comes?|emanat(?:ed|es?)|burst|bursts)\s+from\s+"
    rf"(?P<source>(?:(?:the|an?)\s+)?(?:{_AUTO_NP_WORD}\s+){{0,4}}{_AUTO_NP_WORD})", re.I)

_AUTO_VOCAL_SOURCES = frozenset({
    "mouth", "lips", "throat", "voice", "voices", "loudspeaker", "intercom", "radio", "recording",
})


def _get_auto_origin_role(match, policy):
    # Resolve the source NP itself. Words beyond its first preposition may
    # describe a different referent ("the notice beside her mouth").
    words = match["source"].split()
    head = words[-1].casefold()
    if (head in _AUTO_VOCAL_SOURCES
            or (policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES)
                and _matches_noun_set(head, _AUTO_VOCAL_SOURCES))
            or head in _IRREGULAR_HUMAN_PLURALS or _matches_noun_set(head, _HUMAN_ROLE_NOUNS)
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False)):
        return "SPOKEN"
    if head in _INANIMATE_WRITTEN_SOURCE_NOUNS:
        return "NARRATOR"
    return None


def _is_auto_written_quote(prefix, suffix, has_next, policy):
    lead, tail = _AUTO_DISPLAY_CLAUSES[policy]
    display = lead.search(prefix)
    if not display and not (has_next and lead.fullmatch(suffix.strip())):
        display = tail.match(suffix)
    if display:
        head = display["head"] if policy == GROUNDED_AUTO_QUOTE_ROLES else display["noun"].split()[-1]
        head = head.casefold()
        return (head in _INANIMATE_WRITTEN_SOURCE_NOUNS
                or (policy == GOVERNING_AUTO_QUOTE_ROLES and display["verb"].casefold().startswith("display")
                    and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))
    return False


def _is_auto_reporting_subject(match, *, attached):
    if name := match.groupdict().get("proper_name"):
        return _is_valid_proper_name_words(name.split())
    subject = match["subject"] or match["inverted"]
    words = subject.split()
    return ((attached and words[-1].casefold() in {"voice", "voices"}
             and not _NON_LIVE_MODIFIERS.intersection(w.casefold() for w in words[:-1]))
            or words[0].casefold() in {"who", "you", "we"}
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False))


_AUTO_ARTICLE_CLAUSE_SUFFIX = re.compile(r"^[ \t]+(?:which|that|being)\b", re.I)
_AUTO_SPEECH_STRUCTURE_BODY = re.compile(
    r"[!?！？]\s+\S"
    r"|,\s*(?:my\s+(?:love|dear|friend|darling)|sir|madam|ma[’']am|miss)\b",
    re.I,
)
_AUTO_TITLE_MINOR_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "by", "for", "and", "or", "but", "nor", "with", "from",
})


def _has_auto_speech_structure(body):
    if not _AUTO_SPEECH_STRUCTURE_BODY.search(body):
        return False
    # Title-case song/show titles ("Oh! Calcutta!", "Yes, Sir",
    # "Yes! We Have No Bananas") have no lowercase content words.
    return any(
        word[0].islower() and word not in _AUTO_TITLE_MINOR_WORDS
        for word in re.findall(r"(?<!\w)['’]n['’](?!\w)|[^\W\d_]+(?:['’][^\W\d_]+)*", body)
    )


def _get_grounded_auto_quote_role(prefix, body, suffix, has_next, policy, *, suffix_truncated=False):
    """Return a role only for a governing tag, a display, or a lexical use."""
    # A quotative particle supplies the speech tag even without punctuation.
    if policy is True:
        tail = suffix.lstrip()
        # Keep example leads within the same sentence as the time or condition.
        if tail.startswith(("と言う時", "と言うとき", "と言う場合", "と言ったら")):
            if re.search(r"(?:たとえば|例えば|仮に)[^。！？.!?\r\n]*$", prefix):
                return "AMBIGUOUS"
        # Preserve sentence punctuation and explicit voice reports even
        # where the particle could introduce a name or comparison.
        # In the older spellings, と云うと and と言うのです report
        # what someone said rather than introducing a name.
        elif (tail.startswith(("という", "といった", "として", "とする", "とせ", "とでも",
                               "と呼ばれ", "とよばれ", "と名付け", "と名づけ", "となづけ",
                               "と称し", "と称す", "と称さ", "と名乗", "と言った名前"))
              or re.match(r"と(?:言う|云う|いふ|云ふ)(?!と|の(?:だ|です))[\w、]", tail)
              # っていう names like という; っていうんだ and っていうのです report speech.
              or re.match(r"っていう(?!ん|と|の(?:だ|です))[\w、]", tail)
              # After って, look for a noun followed by a particle or
              # copula. A verb such as 言った or 叫んだ still reports speech.
              or re.match(r"って(?:いう)?(?:[おご]?[一-鿿々ァ-ヶー]+(?=[をはがにへでのもとだ。、]|$)|"
                          r"[ぁ-ん]+(?<![ただ])[をはが])", tail)
              or re.match(r"라고\s*(?:불(?:리|렸)|하는\s+[가-힣])", tail)):
            if (body.rstrip()[-1:] not in _SENTENCE_END
                    and not re.match(r"(?:と(?:いう|言う|云う|いふ|云ふ)|って(?:いう)?)声(?:です|だ|が|を|は|に|で|[。、]|$)", tail)):
                return "AMBIGUOUS"
        if tail.startswith(("と", "って", "라고")) or re.match(r"[^\S\r\n\u2028\u2029]*고(?=\s|$)", suffix):
            return "SPOKEN"
    attached = policy != GROUNDED_AUTO_QUOTE_ROLES
    clause_policy = policy in _AUTO_CLAUSE_POLICIES
    starts_sentence = policy in _AUTO_ADJACENT_POLICIES and body.rstrip()[-1:] in _SENTENCE_END and suffix.lstrip()[:1].isupper()
    if starts_sentence:
        lead = _AUTO_REPORTING_CLAUSES[policy][0].search(prefix)
        if lead and _is_auto_reporting_subject(lead, attached=True):
            return "SPOKEN"
    if (_PRINTED_LABEL.search(prefix.rstrip().removesuffix(",")) or _AUTO_WRITTEN_SUFFIX.match(suffix)
            or (not clause_policy and _is_auto_written_quote(prefix, suffix, has_next, policy))
            or _AUTO_LABEL_RELATION.search(prefix)
            or (_LEXICAL_LABEL_CONTEXT.search(prefix) and _AUTO_TERM_PREDICATE.match(suffix))):
        return "NARRATOR"
    reading = (_get_auto_reading_role(prefix, suffix, has_next, policy, body=body, starts_sentence=starts_sentence,
                                      suffix_truncated=suffix_truncated)
               if clause_policy else None)
    if (policy in _AUTO_READING_POLICIES and reading == "AMBIGUOUS" and _contains_paired_quote(body)
            and _get_auto_reading_role(prefix, suffix, has_next, CLAUSE_AUTO_QUOTE_ROLES) is None):
        # A newly recognized reader alone cannot collapse a nested quotation
        # that previously used the book's convention.
        reading = None
    if reading in {"SPOKEN", "NARRATOR"}:
        return reading
    # The tail of this clause may introduce the following quote instead. A
    # sentence-ending tag belongs to the preceding quote, a comma lead to the next.
    lead_re, tail_re = _AUTO_REPORTING_CLAUSES[policy]
    following_lead = has_next and lead_re.fullmatch(suffix.strip())
    lead = lead_re.search(prefix)
    tail = None if following_lead else tail_re.match(suffix)
    if attached:
        # A finite predicate immediately after the closing mark can belong
        # to the quoted subject of an indirect statement, e.g. said "X" would fit.
        if ((_AUTO_TERM_SUBJECT.search(prefix) or (lead and not prefix.rstrip().endswith((",", ":"))))
                and suffix.lstrip()[:1].islower()
                and (_AUTO_FINITE_PREDICATE.match(suffix) or _AUTO_TERM_PREDICATE.match(suffix))):
            return "NARRATOR"
        if clause_policy and _AUTO_ARTICLE.search(prefix):
            sound = _AUTO_SOUND_HEAD.match(suffix)
            if sound:
                role = _get_auto_sound_role(suffix[sound.end():], policy)
                if role:
                    return role
        audible_re = _AUTO_BOUND_AUDIBLE_PREDICATE if policy in _AUTO_BOUND_POLICIES else _AUTO_AUDIBLE_PREDICATE
        audible = audible_re.match(suffix)
        if audible:
            # In "the ‘Retreat!’ echoes faded", the next finite predicate
            # belongs to the sound noun. In "echoes in the hall" it does not.
            if (policy == GOVERNING_AUTO_QUOTE_ROLES and _AUTO_ARTICLE.search(prefix) and audible[0].strip().isalpha()
                    and not audible[0].casefold().endswith("ed")):
                rest = suffix[audible.end():]
                if _AUTO_NOUN_PREDICATE.match(rest):
                    return "NARRATOR"
                # An -ed word before a possible object ("echoes recorded
                # music") can also modify it. Neither attachment is certain.
                if _AUTO_FINITE_PREDICATE.match(rest):
                    return None
            return "SPOKEN"
        origin = _AUTO_ORIGIN_PREDICATE.match(suffix)
        if origin:
            return _get_auto_origin_role(origin, policy)
    if (lead and _is_auto_reporting_subject(lead, attached=attached)
            or tail and _is_auto_reporting_subject(tail, attached=attached)):
        return "SPOKEN"
    if reading == "AMBIGUOUS":
        return reading
    quote_role = _get_quote_role(prefix, body, suffix, allow_ambiguous=True)
    if quote_role == "AMBIGUOUS":
        if (attached and _LEXICAL_USAGE_CONTEXT.search(prefix) and _AUTO_NOUN_HEAD.match(suffix)
                and not _AUTO_FINITE_PREDICATE.match(suffix)
                and (_AUTO_MODIFIED_NOUN[policy].match(suffix) or _AUTO_POSSESSIVE_OBJECT.match(suffix))):
            return "NARRATOR"
        return "AMBIGUOUS"
    if quote_role:
        return "NARRATOR"
    following_speech_lead = bool(following_lead) and not _LEXICAL_RELATION_CONTEXT.search(suffix)
    article = _AUTO_ARTICLE.search(prefix)
    if (article and _AUTO_NOUN_HEAD.match(suffix)
            and not following_speech_lead
            and not (_AUTO_ARTICLE_CLAUSE_SUFFIX.match(suffix) and _has_auto_speech_structure(body))):
        if not attached or _AUTO_MODIFIED_NOUN[policy].match(suffix):
            return "NARRATOR"
        # In "she pressed the 'Urgent!' lever", the article already belongs
        # to an object and the noun after the quoted modifier ends its phrase.
        if (prefix[:article.start()].rstrip()[-1:].isalpha()
                and _AUTO_OBJECT_END.match(suffix) and not _AUTO_FINITE_PREDICATE.match(suffix)):
            return "NARRATOR"
    return None


def _get_legacy_auto_quote_role(prefix, body, suffix, single, has_next):
    return _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next)[0]


def _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next):
    """-> (role, is_default) from the rules every build before #2690 used.

    `is_default` is True when no rule fired, so `role` is only the quote mark's
    convention: SPOKEN for a double quote, NARRATOR for a single one (#2759).
    """
    role = "NARRATOR" if single else "SPOKEN"
    is_default = False
    marked = _PRINTED_LABEL.search(prefix.rstrip().removesuffix(","))
    # A tag introducing the next quotation does not also settle this one.
    following_tag = _AUTO_SPEECH_TAIL.match(suffix)
    introduces_next = has_next and _AUTO_REPORTED_LEAD.fullmatch(suffix.strip())
    tagged = _AUTO_SPEECH_LEAD.search(prefix) or (following_tag and not introduces_next)
    if marked:
        role = "NARRATOR"
    elif tagged or _AUTO_REPORTED_LEAD.search(prefix) or _DIALOGUE_QUOTE_PREFIX.search(prefix):
        role = "SPOKEN"
    elif (_AUTO_LABEL_RELATION.search(prefix) or _AUTO_WRITTEN_SUFFIX.match(suffix)
          or _get_quote_role(prefix, body, suffix, allow_ambiguous=True) == "LEXICAL_QUOTE"
          or (_AUTO_ARTICLE.search(prefix) and re.match(r"[ \t]+[a-z]", suffix)
              and not _QUOTED_CLAUSE_END.search(body))):
        role = "NARRATOR"
    elif ((_AUTO_ARTICLE.search(prefix) or _AUTO_REFERENCE_LEAD.search(prefix))
          and not _QUOTED_CLAUSE_END.search(body)):
        role = None
    elif single and (_QUOTED_CLAUSE_END.search(body)
                     or (not prefix.strip() or prefix.rstrip()[-1] in _SENTENCE_END)
                     and (not suffix.strip() or suffix.lstrip()[0].isupper())):
        role = None  # model chooses for this complete quotation only
    else:
        is_default = True
    return role, is_default


_AUTO_SENTENCE_START = re.compile(r"(?<=[.!?…])[\"”’»)\]]*\s+(?=\S)|\n\s*(?=\S)")


def _get_auto_event_prefix(context, limit, reach, *, whole_sentences=True, adjacent_clause=True):
    """Clip the context to whole sentences near its last ``limit`` characters.

    A clipped sentence loses its subject or a fronted time ("Yesterday the
    radio spoke"), which would make a past event look current. Keep that
    sentence whole when it starts within ``reach`` more characters; otherwise
    start at the next sentence so a partial event is never evidence.
    """
    cut = len(context) - limit
    if cut <= 0:
        return context
    floor = max(0, cut - reach)
    starts = [0] if floor == 0 else []
    seek = floor
    if whole_sentences:
        while seek and context[seek - 1].isspace():
            seek -= 1
        while seek and context[seek - 1] in '"”’»)]':
            seek -= 1
    for match in _AUTO_SENTENCE_START.finditer(context, seek):
        if match.end() < floor:
            continue
        word = re.search(r"([^\W\d_]+)\W*$", context[max(0, match.start() - 32):match.start()])
        if word and (word[1].casefold() in DOTTED_TITLE_PREFIXES or len(word[1]) == 1):
            continue  # "Mr. Vale", "J. Vale": not a sentence boundary
        if match.end() > cut:
            if not starts:
                return context[match.end():]
            break
        starts.append(match.end())
    if starts:
        return context[starts[-1]:]
    if whole_sentences and adjacent_clause:
        tail = context[cut:]
        if ";" not in tail:
            reading = _AUTO_READING_GRAMMARS[True].lead.search(tail)
            if reading and tail[reading.start()] in ",:":
                return tail[reading.start("subjects"):]
    if whole_sentences:
        # A semicolon can still introduce a complete reading clause.
        return context[cut:].partition(";")[2].lstrip()
    return context[cut:]


_INCH_OR_CLOSER_OPENERS = {"”": "“", '"': '"', "＂": "＂"}
_INCH_OR_CLOSER_MARK = re.compile('[”"＂]')


def _has_inch_or_reopen_mark(text):
    """Can a mark after a number close a speech or continue it? (#2769)

    In `“It was 8” long.\n\n“Then it broke,” Tom said.` the `8”` closes the
    speech opened in its paragraph, or it is an inch mark in a speech the
    next paragraph continues. `is_inch_mark` reads it as a closer, because a
    continued speech looks the same (#2314). The marks have two readings when
    the mark follows a number, an opener of its kind comes before it in the
    paragraph (an odd number of them for a straight mark), no quote mark
    follows it in the paragraph, and the next paragraph opens with that
    opener.
    """
    blanks = None
    for match in _INCH_OR_CLOSER_MARK.finditer(text):
        position, mark = match.start(), match.group()
        opener = _INCH_OR_CLOSER_OPENERS[mark]
        if not position or not _is_number_char(text[position - 1]):
            continue
        if blanks is None:
            blanks = [(match.start(), match.end()) for match in _BLANK_LINE.finditer(text)]
        at = bisect.bisect_right(blanks, (position, len(text)))
        start = blanks[at - 1][1] if at else 0
        if at == len(blanks):
            continue
        end, following = blanks[at]
        before = text[start:position].count(opener)
        if not before or (opener == mark and before % 2 == 0):
            continue
        # Only the first curly opener can isolate a number here (#2931).
        # A later one may nest inside speech. Straight marks have no
        # direction, so parity alone cannot settle that reading.
        left = text.rfind(opener, start, position)
        if (before == 1 and opener != mark
                and all(_is_number_char(char) for char in text[left + 1:position])
                and (position + 1 == end or text[position + 1] in ",.;:!?")):
            continue
        if any(char in _QUOTE_CHARS for char in text[position + 1:end]):
            continue
        while following < len(text) and text[following].isspace():
            following += 1
        if text.startswith(opener, following):
            return True
    return False


_LOW_HIGH_MARK = re.compile("[„“”]")


def _has_ambiguous_low_high_pair(text, paired, german_closes):
    """Does the low-high pairing close on a measurement or swallow a tag?"""
    for start, end in paired:
        if text[start] == "„":
            if end == start + 1:
                return True  # An empty German speech can be a lost title closer.
            if _is_number_char(text[end - 1]):
                tail = text[end + 1:end + 1 + _ATTRIBUTION_WINDOW]
                if not (_is_mixed_sibling_reporting_tag(tail)
                        or end in german_closes and _is_quote_reporting_tag(tail)):
                    return True
        # A missing closer can turn the next speech into a nested title
        # or continuation. Check its tag even after a nested closer (#2473).
        low = text[start] == "„"
        for match in _LOW_HIGH_MARK.finditer(text, start + 1, end):
            pos = match.start()
            low |= text[pos] == "„"
            if text[pos] == "”":
                if low and _is_number_char(text[pos - 1]):
                    return True
            elif _is_reopen_after_attribution(text, pos, nested=True):
                return True
    return False


# Cheap candidates only. Pairing and the whole body decide whether the
# marks belong to a pause. A cut can leave just one dot on either side.
_PAUSE_OPENER = "[‘'" + re.escape("".join(QUOTE_MARKS)) + "]"
_PAUSE_CANDIDATE = re.compile(_PAUSE_OPENER + r"\s*[—–―?!？！-]{0,2}\s*(?:[…⋯‥]|\.\s*\.|・・|。。)")
_PAUSE_HALF = r"[\s.…⋯‥・。—–―?!？！-]+"
_LEADING_PAUSE_HALF = re.compile(_PAUSE_HALF + "[’" + re.escape("".join(sorted(_PAIRED_CLOSERS))) + "]")
_TRAILING_PAUSE_HALF = re.compile(_PAUSE_OPENER + _PAUSE_HALF + r"\Z")


def _is_pause_opener(text, start):
    # Two adjacent single-curly pauses share a boundary. Do not extend
    # the apostrophe exception to words or to an unattested closer.
    if _is_single_quote_opener(text, start, allow_padding=True):
        return True
    if start and text[start - 1] == "’":
        previous = text.rfind("‘", 0, start - 1)
        return (previous >= 0 and _is_single_quote_opener(text, previous, allow_padding=True)
                and _PAUSE_BODY.fullmatch(text, previous + 1, start - 1) is not None)
    return False


def _get_auto_pause_singles(text, singles, opened=False, open_end=False):
    if "‘" not in text:
        return singles
    known = {a for a, _, _, _ in singles}
    added = [(m.start(), m.start(1), m.end(1), m.end() - 1)
             for m in re.finditer(r"‘([^‘’]*)’", text)
             if m.start() not in known and (m[1][:1].isspace() or (m.start() and text[m.start() - 1] == "’")
                                            or (m.start(), m.end() - 1) in _get_pause_elisions(text, opened, open_end))
             and _PAUSE_BODY.fullmatch(m[1]) and not _BLANK_LINE.search(m[1])
             and _is_pause_opener(text, m.start())]
    return singles + added


# A closing-kind mark typed straight against the next word after punctuation:
# a closer typo or an apostrophe (`'Hi.'She`, `left,'she`, `‘Hi,’she`).
_GLUED_SINGLE_CLOSER = re.compile(r"(?<=[^\w\s])['’](?=[^\W\d_])")
# Any single-quote mark, including the prime and reversed marks a scanner
# refuses as closers (#3322).
_SINGLE_QUOTE_MARK = re.compile("['‘’′‛]")


def _get_pause_bounds(before, text, after):
    """-> (opened, open_end): may speech run into the chunk's first paragraph, or on past its last one?

    `opened` when the previous chunk does not end with a paragraph end. `open_end` when the next chunk may close speech
    left open in the last paragraph (a single-quote mark anywhere in the next
    chunk's first paragraph, however far in, or no paragraph end in it at all:
    score8 R1) or, after a paragraph end, reopens it with a single opener. A
    lone U+2029 is no paragraph end here, as for the scanner.
    """
    before, after = before or "", after or ""
    opened = bool(before.strip()) and next(_iter_single_quote_paragraph_ends(before, len(before.rstrip())), None) is None
    if next(_iter_single_quote_paragraph_ends(text, len(text.rstrip())), None):
        open_end = after.lstrip()[:1] in _SINGLE_QUOTE_OPEN_CLOSE
    else:
        # With no paragraph end the speech may cross the whole next chunk and close past it.
        first = next(_iter_single_quote_paragraph_ends(after), None)
        open_end = (_SINGLE_QUOTE_MARK.search(after, 0, first.start()) is not None if first
                    else bool(after.strip()))
    return opened, open_end


@lru_cache(maxsize=64)
def _get_pause_elisions(text, opened=False, open_end=False):
    """-> the (opener, closer) of each curly single pause that an elided word (`give ‘em`) does not wrap (#3322).

    Only the elided word itself is evidence: `_LOCAL_ELISION`, read from the
    mark's own word and the characters before it. Nothing is inferred from a
    closer that is missing, later in the chunk or past it. One decision per
    chunk, cached per text. Every single pause in the chunk is masked, and
    each opener before a pause in its paragraph is paired once by
    `_scan_single_quoted_speech_spans` as a top-level quote. A paired opener
    is no elided word, and the scanner's reading stands. A pause is returned
    when its unpaired openers are all elided words and no pairing has another
    reading; otherwise main decides. Other readings:
    - another unpaired opener sits beside the elided word, so the pause may be
      in that speech (`‘Hi. Give ‘em ‘…?’`);
    - a closer of its kind between the mark and the pause is typed straight
      against the next word after punctuation, a closer typo or an apostrophe
      (`Give ‘em room,’she said. ‘…?’`).
    Speech that the elided-looking word may open could also go on past the
    pause (`‘em casa, …` in Portuguese is real speech), and speech held open
    from outside the window may hold the pause too. So main also decides
    when the pause's paragraph starts before the chunk (`opened`) or more
    than 500 characters back, when any single-quote mark follows the pause in
    its paragraph (a closer, also one the scanner refuses: straight, prime,
    a footnote digit; or a quote that crosses the pause), when the paragraph
    may run on into the next chunk (`open_end`), and when the next paragraph
    reopens with a single opener. A lone paragraph separator (U+2029) neither
    starts nor ends a paragraph here, as for the scanner.
    A pause whose closer the scanner would not close (`‘…?’s`) is no pause here.
    """
    pauses = sorted({(m.start(), m.start() + len(m[1]) + 1)
                     for pattern in (r"‘([^‘’]*)’", r"(?='([^']*)')") for m in re.finditer(pattern, text)
                     if _PAUSE_BODY.fullmatch(m[1]) and not _BLANK_LINE.search(m[1])
                     and _record_single_quote_closer(text, m.start() + len(m[1]) + 1)})
    if not pauses:
        return frozenset()
    pieces, cursor = [], 0
    for start, end in pauses:
        if end >= cursor:
            pieces += [text[cursor:max(cursor, start)], "…" * (end + 1 - max(cursor, start))]
            cursor = end + 1
    masked = "".join(pieces) + text[cursor:]
    limits, pairings, result = {}, {}, set()

    def scan_from(position, stop):
        # Scan `masked[position:stop]` behind one space: the scan needs only that piece.
        return _scan_single_quoted_speech_spans(" " + masked[position:stop])

    def get_limit(position):
        if position not in limits:
            limits[position] = _single_quote_span_limit(masked, position)
        return limits[position]

    def is_paired(position):
        if position not in pairings:
            _spans, failed, _ambiguous, _elisions, _settled = scan_from(position, get_limit(position) + 1)
            pairings[position] = dict(failed).get(1) is None
        return pairings[position]

    def is_flawed(position, start):
        # Is a closer of the candidate's kind before the pause glued to the next word?
        return any(masked[index] == "’" for index in glued[
            bisect.bisect_left(glued, position):bisect.bisect_left(glued, start)])

    openers = [m.start() for m in re.finditer("['‘]", masked) if _is_single_quote_opener(masked, m.start())]
    words = [position for position in openers if _LOCAL_ELISION.match(text, position)]
    glued = [m.start() for m in _GLUED_SINGLE_CLOSER.finditer(masked)]
    ends = list(_iter_single_quote_paragraph_ends(text))
    breaks = [m.end() for m in ends]
    for start, end in pauses:
        if text[start] != "‘":
            # A curly elided word cannot pair with a straight pause's closer.
            continue
        found = bisect.bisect_right(breaks, start)
        first = breaks[found - 1] if found else 0
        # The window is the pause's whole paragraph, which must start inside
        # the chunk and at most 500 characters back.
        if (not found and opened) or start - first > _SINGLE_QUOTE_MAX_SPAN:
            continue
        sure = words[bisect.bisect_left(words, first):bisect.bisect_left(words, start)]
        if not sure:
            continue
        ending = next((blank for blank in ends if blank.start() > end), None)
        if (_SINGLE_QUOTE_MARK.search(text, end + 1, ending.start() if ending else len(text))
                or (open_end if ending is None or not text[ending.end():].strip()
                    else text[ending.end():].lstrip()[:1] in _SINGLE_QUOTE_OPEN_CLOSE)):
            continue
        hoped = set(sure)
        others = [position for position in openers[bisect.bisect_left(openers, first):bisect.bisect_left(openers, start)]
                  if position not in hoped]
        elided = other = False
        # The elided words first: another unpaired opener matters only beside
        # one. Stop once another reading is found.
        for position in sure + others:
            if other or (position not in hoped and not elided):
                break
            if is_paired(position):
                continue
            if position not in hoped or is_flawed(position, start):
                other = True
            else:
                elided = True
        if elided and not other:
            result.add((start, end))
    return frozenset(result)


def _get_complete_pause_reading(text, ordinary, singles, before, after):
    paired = _paired_quote_intervals(text, 0, len(text), [])
    if paired is None:
        return {}
    bounds = _get_pause_bounds(before, text, after)
    outer = _get_outer_quote_intervals(paired, _get_auto_pause_singles(text, singles, *bounds)) or ()
    pauses = [(a, b, "SPOKEN") for a, b in outer
              if (pause := _PAUSE_BODY.fullmatch(text, a + 1, b))
              and (text[a] == "‘" or not pause["bare"] or not (before or after))]
    if not pauses:
        return {}
    reading = {}
    positions = {(a, b) for a, b, _ in pauses}
    spans = ordinary.get("auto_quote_spans")
    if spans:
        reading["auto_quote_spans"] = sorted(
            [span for span in spans if span[:2] not in positions] + pauses)
        defaults = ordinary.get("auto_quote_defaults", ())
        if defaults:
            reading["auto_quote_defaults"] = tuple(
                span for span in defaults if span[:2] not in positions
                or _AUTO_ELLIPSIS_BODY.fullmatch(text, span[0] + 1, span[1]))
    else:
        reading["auto_quote_pauses"] = pauses
        if any(text[a] in _SINGLE_QUOTE_OPEN_CLOSE for a, _, _ in pauses):
            # A positional reading may prove a stripped pause.
            # It never replaces the ordinary neighbour gate.
            reading["auto_quote_spans"] = [
                (a, b, "SPOKEN" if (a, b) in positions or text[a] not in _SINGLE_QUOTE_OPEN_CLOSE
                 else "NARRATOR") for a, b in outer]
    return reading


def _get_pause_analysis(text, ordinary, singles, complete, mixed_siblings, before, after):
    """Overlay only proven pauses on the ordinary Auto decision (#3305)."""
    reading = _get_complete_pause_reading(text, ordinary, singles, before, after) if complete else {}
    if before or after:
        split = _get_split_pause_reading(before, text, after, mixed_siblings, {**ordinary, **reading})
        if split.get("auto_quote_unverified") and not ordinary.get("auto_quote_unverified"):
            split["auto_quote_pause_unverified"] = True
        reading.update(split)
    if all(ordinary.get(key) == value for key, value in reading.items()):
        return ordinary
    # Save only the overridden fields. Later HTML and SYSTEM annotations
    # belong to both readings.
    return {**ordinary, **reading, "auto_quote_original": {key: ordinary.get(key) for key in reading}}


def _get_original_analysis(analysis):
    if not analysis or "auto_quote_original" not in analysis:
        return analysis
    result = dict(analysis)
    for key, value in result.pop("auto_quote_original").items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


def _get_pause_across_cut(left, right):
    """Return the two halves only when the closest marks enclose a pause."""
    # Fast path for a missing neighbour at either end of the book.
    if not left or not right:
        return "", ""
    for opener, closer in (*_PAIRED, ("‘", "’")):
        start = left.rfind(opener)
        if start < 0 or (opener == "‘" and not _is_pause_opener(left, start)):
            continue
        end = right.find(closer)
        if end < 0:
            continue
        first, second = left[start + 1:], right[:end]
        if first.strip() and second.strip() and _PAUSE_BODY.fullmatch(first + second):
            return left[start:], right[:end + 1]
    return "", ""


def _get_literal_pause_regions(regions, leading, trailing):
    """Separate just the two pause halves, preserving the literal reading."""
    result = list(regions)
    for first, half in ((True, leading), (False, trailing)):
        if not half:
            continue
        if not result:
            return None
        index = 0 if first else -1
        row = result[index]
        body = row["text"]
        if row["type"] == "SPOKEN":
            continue
        mark = half.strip()
        rest = body.removeprefix(mark) if first else body.removesuffix(mark)
        if rest == body or row.get("source_label"):
            return None
        result.pop(index)
        edge = {"type": "SPOKEN", "text": mark}
        remaining = [{**row, "text": rest.strip()}] if rest.strip() else []
        result = [edge, *remaining, *result] if first else [*result, *remaining, edge]
    return result


def _is_unsettled_pause_neighbor(text, start, end):
    """A mechanical default alone cannot certify a new delimiter omission."""
    body = text[start + 1:end]
    if not _QUOTED_CLAUSE_END.search(body) or not tokens(body):
        return False
    prefix = text[max(0, start - _AUTO_CONTEXT):start]
    suffix = text[end + 1:end + 1 + _AUTO_CONTEXT]
    if not tokens(prefix) or not tokens(suffix):
        return False
    if _LEXICAL_LABEL_CONTEXT.search(prefix):
        return False
    role, default = _get_legacy_auto_quote_choice(prefix, body, suffix, text[start] in _SINGLE_QUOTE_OPEN_CLOSE, False)
    return default or role != "SPOKEN"


def _get_split_pause_reading(before, text, after, mixed_siblings, analysis):
    """Restore delimiters to check pairing only. Keep this chunk's own roles (#3305)."""
    prefix, leading = _get_pause_across_cut(before, text)
    trailing, suffix = _get_pause_across_cut(text, after)
    if not prefix and not suffix:
        return {}
    whole = prefix + text + suffix
    # A punctuation-only opener can look like a closer, especially when
    # the next quote touches this one. The cut already gives us the pair.
    carried = len(prefix) + len(leading) if prefix.startswith(("«", "»")) else 0
    paired = _paired_quote_intervals(whole, carried, len(whole), [])
    if paired is None:
        return {}
    if carried:
        paired.insert(0, (0, carried - 1))
    singles = get_single_quoted_speech_spans(whole, mixed_siblings=mixed_siblings)
    bounds = _get_pause_bounds(before, whole, after)
    outer = _get_outer_quote_intervals(paired, _get_auto_pause_singles(whole, singles, *bounds))
    if not outer:
        return {}
    # The scanner can discard an apostrophe or nest a candidate in speech.
    # Require the exact pair, including the delimiter restored across the cut.
    if prefix and outer[0] != (0, len(prefix) + len(leading) - 1):
        return {}
    if suffix and outer[-1] != (len(prefix) + len(text) - len(trailing), len(whole) - 1):
        return {}
    edges = []
    reading = {}
    if prefix or trailing.startswith("‘"):
        # A carried opener or unfinished single may leave a pause in narration.
        reading["auto_quote_unverified"] = True
    if prefix:
        edges.append((-1, len(leading) - 1, "SPOKEN"))
    if suffix:
        edges.append((len(text) - len(trailing), len(text), "SPOKEN"))
    intervals = [(a - len(prefix), b - len(prefix)) for a, b in outer
                 if len(prefix) <= a and b < len(prefix) + len(text)]
    spans = analysis.get("auto_quote_spans") or []
    if (prefix.startswith("‘") or trailing.startswith("‘")) and any(
            _is_unsettled_pause_neighbor(text, a, b) for a, b in intervals):
        # A cut is not evidence for an embedded quote. Keep the original
        # partition and the original spelling requirement at this boundary.
        reading["auto_quote_literal_cut"] = True
        if spans:
            return {**reading, "auto_quote_pauses": edges}
        if regions := _get_literal_pause_regions(analysis["regions"], leading, trailing):
            reading.pop("auto_quote_unverified", None)
            reading["regions"] = regions
            # Presegmentation also compares straight quotes positionally.
            if defaults := analysis.get("auto_quote_straight_defaults"):
                reading["auto_quote_straight_defaults"] = sorted([*defaults, *edges])
    if (spans and not analysis.get("auto_quote_pauses")) or len(leading) + len(trailing) == len(text):
        # Extend an existing positional check only. An otherwise literal
        # chunk keeps the same neighbour gate on either side of a cut.
        reading["auto_quote_spans"] = sorted([*spans, *edges])
    else:
        # No Auto partition here. Leave the mechanical gate in charge of
        # every other quote, including labels and unverified ranges.
        # Carried depth can suppress the local scan. The restored pairs
        # also certify complete pauses on this side of the cut.
        local = {(a, b, "SPOKEN") for a, b in intervals
                 if _PAUSE_BODY.fullmatch(text, a + 1, b)}
        reading["auto_quote_pauses"] = sorted(local.union(analysis.get("auto_quote_pauses", ()), edges))
        # Reading the closer as an opener can swallow narration after
        # the pauses. Only offer a partition if every pair is a pause.
        if (leading and intervals and intervals[0][0] == len(leading)
                and len(local) == len(intervals) and not spans):
            reading["auto_quote_spans"] = reading["auto_quote_pauses"]
    return reading


def _is_false_strict_continuation_pairing(text, strict, paired, continuations):
    """True when `strict` only balanced by closing at a self-paired paragraph-continuation opener (#3260)."""
    if not strict or not continuations:
        return False
    paired_set = set(paired)
    conts = {pos for pos in continuations if text[pos] in _SELF_PAIRED and _is_straight_opener_shaped(text, pos)}
    if not conts:
        return False
    return (
        any(b in conts for _, b in strict)
        and all(
            (a, b) in paired_set
            or b in conts
            or (a in conts and any(pa < a and b == pb for pa, pb in paired))
            for a, b in strict
        )
    )


def _get_auto_quote_reading(text, single_spans, auto_quote_roles, before, after, *, abstention_sink=None,
                            label_hints=(), straight_roles=True, content_marks=()):
    """-> the analysis keys that carry Auto quote roles for `text` (#2735).

    The strict pairing is the one every build before #2735 used. The
    continuation reading also accepts a speech that runs over several
    paragraphs. It is used only where the strict pairing fails, and then
    `auto_quote_strict_unbalanced` says so, because a checkpoint saved before
    #2735 compared that chunk as plain text. Where both pairings balance and
    differ, the marks have two readings, and a missing closer looks exactly
    like a continued speech. Where neither balances, Auto cannot read the
    chunk. Either way the chunk is `auto_quote_unverified`, so Step 1 asks the
    model, and it keeps the strict pairing's spans for the Pass 1 gate.

    `auto_quote_defaults` lists the spans whose role no rule decided (#2759).
    Every other span's role, or its None, came from a rule.
    """
    strict = _paired_quote_intervals(text, 0, len(text), content_marks=content_marks)
    continuations = []
    paired = _paired_quote_intervals(text, 0, len(text), continuations, content_marks=content_marks)
    defaults = []
    strict_unbalanced = strict is None or (
        paired is not None and _is_false_strict_continuation_pairing(text, strict, paired, continuations)
    )
    if (paired is not None and (strict_unbalanced or (paired == strict and not continuations))
            and not _has_inch_or_reopen_mark(text)):
        spans = _get_auto_quote_spans(text, paired, single_spans, auto_quote_roles, before, after,
                                      abstention_sink=abstention_sink, default_sink=defaults,
                                      label_hints=label_hints, continuations=continuations)
        if spans is None:
            return {"auto_quote_unverified": True}
        if not spans:
            # Check an unambiguous literal split in Auto even when every
            # role was the ordinary paired-quote default (#2745).
            if auto_quote_roles is not True or not straight_roles or continuations or single_spans:
                return {}
            straight = [(a, b) for a, b in paired if text[a] == '"']
            if any(not (_is_straight_opener_shaped(text, a) and _is_straight_closer_shaped(text, b))
                   for a, b in straight):
                return {"auto_quote_unverified": True}
            if not straight or any(_contains_paired_quote(text, a + 1, b) for a, b in straight):
                return {}
            # Only the literal split checks these defaults. The model,
            # forecast and recovery keep the ordinary mechanical gate.
            return {"auto_quote_straight_defaults": [(a, b, "SPOKEN") for a, b in paired]}
        reading = {"auto_quote_spans": spans}
        if defaults:
            reading["auto_quote_defaults"] = tuple(defaults)
        if strict_unbalanced:
            reading["auto_quote_strict_unbalanced"] = True
        if continuations:
            reading["auto_quote_continuations"] = tuple(continuations)
        return reading
    spans = None if strict is None else _get_auto_quote_spans(
        text, strict, single_spans, auto_quote_roles, before, after, abstention_sink=abstention_sink,
        default_sink=defaults, label_hints=label_hints)
    return {"auto_quote_unverified": True, **({"auto_quote_spans": spans} if spans else {}),
            **({"auto_quote_defaults": tuple(defaults)} if spans and defaults else {})}


def _get_outer_quote_intervals(paired, single_spans, *, skip_crossings=False):
    # Work on outer siblings only. The single-quote scanner also sees inner
    # quotes in double-quoted dialogue, and conversely a single can nest a pair.
    intervals = sorted(paired + [(a, b) for a, _, _, b in single_spans])
    outer = []
    crossing_end = -1
    for start, end in intervals:
        if start <= crossing_end:
            crossing_end = max(crossing_end, end)
            continue
        if outer and start <= outer[-1][1]:
            if end > outer[-1][1]:
                if not skip_crossings:
                    return None  # Auto needs a complete reading.
                # A tag only needs its own quote. Discard the connected
                # crossing spans, including any quotes nested inside them.
                outer.pop()
                crossing_end = end
            continue
        outer.append((start, end))
    return outer


def _get_auto_quote_spans(text, paired, single_spans, auto_quote_roles, before, after, *, abstention_sink=None,
                          default_sink=None, label_hints=(), continuations=()):
    """-> one `(open, close, role)` per outer quote of `paired` and `single_spans`.

    The list is empty when all defaults bind and no rule changes the split.
    It is None when a single span and a paired one cross.
    `default_sink` receives `(open, close, role)`
    for each span whose role no rule decided: the quote mark's default, or
    None where Auto leaves a term-shaped guess to the model (#2759).
    """
    outer = _get_outer_quote_intervals(paired, single_spans)
    if outer is None:
        return None
    cont_set = set(continuations)
    result = []
    changed = False
    window = _AUTO_BOUND_CONTEXT if auto_quote_roles in _AUTO_BOUND_POLICIES else _AUTO_CONTEXT
    prefix_window = 2 * window if auto_quote_roles in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES) else window
    for i, (start, end) in enumerate(outer):
        prefix_floor = outer[i - 1][1] + 1 if i else 0
        suffix_ceil = outer[i + 1][0] if i + 1 < len(outer) else len(text)
        prefix = text[max(prefix_floor, start - prefix_window):start]
        if auto_quote_roles in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES):
            context = text[prefix_floor:start]
            if before and i == 0:
                context = before + " " + context
            prefix = _get_auto_event_prefix(context, prefix_window, window, whole_sentences=auto_quote_roles != TIME_AUTO_QUOTE_ROLES,
                                            adjacent_clause=auto_quote_roles in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES))
        suffix = text[end + 1:min(suffix_ceil, end + 1 + window)]
        suffix_truncated = end + 1 + window < suffix_ceil
        body = text[start + 1:end]
        single = text[start] in _SINGLE_QUOTE_OPEN_CLOSE
        if auto_quote_roles == LEGACY_AUTO_QUOTE_ROLES:
            role = _get_legacy_auto_quote_role(prefix, body, suffix, single, i + 1 < len(outer))
        else:
            if before and i == 0 and len(prefix) < prefix_window and auto_quote_roles not in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES):
                prefix = (before[-prefix_window:] + " " + prefix)[-prefix_window:]
            if after and i + 1 == len(outer) and len(suffix) < window:
                combined = suffix + " " + after[:window]
                suffix_truncated = len(combined) > window or len(after) > window
                suffix = combined[:window]
            # Stop at a neighbouring utterance, even when it belongs to another chunk.
            following = _AUTO_NEIGHBOUR.search(suffix)
            has_next = i + 1 < len(outer) or following is not None
            if following:
                suffix = suffix[:following.start()]
                suffix_truncated = False
            attached = auto_quote_roles != GROUNDED_AUTO_QUOTE_ROLES
            try:
                role = _get_grounded_auto_quote_role(
                    prefix, body, suffix, has_next, auto_quote_roles, suffix_truncated=suffix_truncated)
            except AutoQuoteRoleAbstention as abstention:
                # The rules and the parse chose different report verbs, or
                # there is no parse to check. Auto does not decide this quote.
                role = "AMBIGUOUS"
                if abstention_sink is not None:
                    abstention_sink.append({"start": start, "end": end, "reason": abstention.reason})
            if (role == "NARRATOR" and _is_auto_letter_lead(text[:start])
                    and _is_quoted_letter_span(text, start, end, cont_set, prefix=prefix)):
                role = None
            if role == "AMBIGUOUS":
                role = None
            elif role == "NARRATOR" or (attached and role == "SPOKEN" and _AUTO_ARTICLE.search(prefix)):
                # Literal regions may voice a display or absorb the article as a speaker label.
                changed = True
            elif (role is None and not (attached and (_AUTO_ARTICLE.search(prefix) or _AUTO_ORIGIN_PREDICATE.match(suffix)))
                  and not _is_quoted_letter_span(text, start, end, cont_set, prefix=prefix, allow_inline_read=True)):
                # Bare "read" can be silent or aloud. Nested quotes retain the
                # established convention and all other spans keep the older evidence.
                role, is_default = _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next)
                if is_default:
                    if start in label_hints:
                        role = None
                    elif (auto_quote_roles is True and role == "SPOKEN" and _AUTO_TERM_MODIFIER_LEAD.search(prefix)
                            and _AUTO_TERM_MODIFIER_HEAD.match(suffix) and not _AUTO_FINITE_PREDICATE.match(suffix)
                            and not _AUTO_CLAUSE_SHAPED_BODY.search(body)
                            and _is_auto_quoted_noun_modifier(text, start, end)):
                        # #2759: no rule says this quote is speech, and the
                        # parse reads it as a term that modifies a noun, as in
                        # "the infamous 'Hell' mode". The gate must not hold
                        # the model to the guess.
                        role = None
                    # Keep the whole partition even if every mark agrees with
                    # the literal split. A hint still needs a model decision.
                    if auto_quote_roles is True and _is_auto_quote_hint(text, start, end):
                        changed = True
                    if default_sink is not None:
                        default_sink.append((start, end, role))
        changed |= role != ("NARRATOR" if single else "SPOKEN")
        result.append((start, end, role))
    return result if changed else []


# #2759: the sentence the parse reads around a quote ends at a sentence mark
# or a paragraph break, and reaches at most this far on each side.
_AUTO_SENTENCE_REACH = 300
_AUTO_SENTENCE_BREAK = re.compile(rf"[.!?…;:]+[\"'’”»)\]_*]*(?=\s)|{_BLANK_LINE.pattern}")


def _is_auto_quoted_noun_modifier(text, start, end):
    """Whether the parse of its sentence reads the quote at text[start:end + 1]
    as a modifier of the noun after it (#2759). No parser means False."""
    first = max(0, start - _AUTO_SENTENCE_REACH)
    for brk in _AUTO_SENTENCE_BREAK.finditer(text, first, start):
        first = brk.end()
    first += len(text[first:start]) - len(text[first:start].lstrip())
    stop = min(len(text), end + 1 + _AUTO_SENTENCE_REACH)
    brk = _AUTO_SENTENCE_BREAK.search(text, end + 1, stop)
    if brk:
        stop = brk.end()
    import quote_role_parser
    return quote_role_parser.is_quoted_noun_modifier(text[first:stop], start - first, end - first)


def _is_unreadable_auto_row(row, model_system=False):
    """True for a row the Auto gate cannot read, so its row walk stops there:
    not a dict, no text, a source label, or a type outside this run's choices."""
    return (not isinstance(row, dict) or not isinstance(row.get("text"), str)
            or not row["text"].strip() or bool(row.get("source_label"))
            or not is_segment_type_allowed(row.get("type"), model_system=model_system))


def _get_auto_quote_rows_end(source, entries, spans, first, continuations=()):
    """Consume complete rows covering the source in order and return their end index.

    `continuations` are the offsets of the marks that reopen a continued speech
    (`auto_quote_continuations`). A row may drop them with the outer marks.
    """
    return _walk_auto_quote_rows(source, entries, spans, first, continuations)[0]


def _is_outer_system_quote(source, start, end, row_words, *, at_row_start, continuations=()):
    """Drop the pair around a whole message, even before the narrator's punctuation."""
    if at_row_start and end is not None and row_words and any(
            row_words == tokens(source[start + 1:stop]) for stop in continuations if start < stop < end):
        return True
    return at_row_start and end is not None and row_words == tokens(source[start + 1:end])


def _is_system_space_optional(previous, word):
    # Allow "HP +", spaced dashes and "Loading ...". A space after
    # the ellipsis or beside a quoted term still separates the words.
    return (word in ("…", "...") or any(unicodedata.category(c) in ("Pd", "Sm", "Sc", "Sk", "So")
                                      for c in (previous[-1:], word[:1]) if c))


def _is_format_piece(text):
    """Is this word piece only format characters, such as ZWSP, a bidi control or a variation selector?"""
    return not tokens(text) and all(unicodedata.category(c) == "Cf" or "\ufe00" <= c <= "\ufe0f" for c in text)


def _get_system_pieces(text):
    text = _fold_segment_text(text)
    pieces = []
    previous = ""
    for match in _SYSTEM_WORDS.finditer(text):
        word = match.group()
        space = bool(previous and text[match.start() - 1].isspace() and not _is_system_space_optional(previous, word))
        pieces.append((word, space))
        previous = word
    return pieces


def _walk_auto_quote_rows(source, entries, spans, first, continuations=(), *, model_system=False, hidden=(),
                          freed_speech=()):
    """-> (end, stop): `_get_auto_quote_rows_end`'s end index, and where the walk stopped (#2792).

    `stop` is None when the rows cover the source. Otherwise it is
    (row index, offset): the row the walk could not match, and the offset of
    the source word it was matching. The offset is None when that row runs
    past the end of the source.

    `hidden` holds the offsets of marks the SYSTEM mask hid
    (`_get_system_hidden_marks`). They quote nothing, so a quote that only
    they precede still starts its SYSTEM row (#3130 round 15).
    """
    words = _SYSTEM_WORDS if model_system else _AUTO_WORDS

    def current_is_system():
        return is_model_system_row(entries[current[2]], model_system)

    def output_words():
        for i in range(first, len(entries)):
            row = entries[i]
            if _is_unreadable_auto_row(row, model_system):
                yield "", None, i, False
                return
            text = row["text"]
            for match in words.finditer(text):
                space = match.start() > 0 and text[match.start() - 1].isspace()
                yield match.group(), row["type"], i, space

    output = output_words()
    current = next(output, None)
    previous_row = visible_row = None
    previous_end = 0
    failed_at = None

    def consume(start, end, role, skip=()):
        nonlocal current, previous_row, visible_row, previous_end, failed_at
        for match in words.finditer(source, start, end):
            if match.start() in skip:
                continue
            failed_at = match.start()
            # SYSTEM may replace either role, never the source token or its position.
            if current is None:
                return False
            if current_is_system():
                if _fold_segment_text(current[0]) != _fold_segment_text(match.group()):
                    return False
            elif current[0] != match.group() or current[1] != role:
                return False
            if current[2] == previous_row and not (
                    current_is_system() and _is_system_space_optional(source[previous_end - 1], match.group())):
                has_space = any(c.isspace() for c in source[previous_end:match.start()])
                if current[3] != has_space:
                    return False
            previous_row = current[2]
            if match.start() not in hidden:
                visible_row = current[2]
            previous_end = match.end()
            current = next(output, None)
        return True

    def stopped(offset):
        # Rows that run out stop at the last row; otherwise at the current one.
        row = current[2] if current is not None else len(entries) - 1 if previous_row is None else previous_row
        return None, (row, offset)

    pos = 0
    for start, end, role in spans:
        if not consume(pos, start, "NARRATOR"):
            return stopped(failed_at)
        if current is None:
            return stopped(start)
        # A saved bracket SYSTEM row is narration when model SYSTEM is off.
        # Only a speech guess freed by the gate could newly lose its marks (#3214).
        if ((start, end) in freed_speech and not model_system
                and is_bracket_system_row(entries[current[2]]) and current[0] != source[start]):
            return stopped(start)
        role = role or current[1]
        if role == "SPOKEN" and previous_row == current[2] and not current_is_system():
            return stopped(start)
        if (role == "SPOKEN" and 0 <= start < end < len(source) and current[0] == source[start] == "‘"
                and _PAUSE_BODY.fullmatch(source, start + 1, end)):
            # A complete single pause may retain its literal pair. Its
            # empty word list cannot tell the two spellings apart.
            keep_marks = True
        elif current_is_system() and ((start < 0 <= end < len(source) and source[end] == "’")
                                      or (0 <= start < end == len(source) and source[start] == "‘")):
            # A cut leaves one literal SYSTEM delimiter, never an outer pair.
            keep_marks = True
        elif current_is_system():
            keep_marks = (visible_row == current[2] or not _is_outer_system_quote(
                source, start, end, tokens(entries[current[2]]["text"]), at_row_start=True,
                continuations=continuations))
        elif role == "SPOKEN" and (start < 0 or end == len(source)):
            # A legacy row can keep the delimiter on its exact half.
            keep_marks = entries[current[2]]["text"] == source[max(0, start):end + 1]
        else:
            keep_marks = role == "NARRATOR" and current[:2] == (source[start], role)
        if not consume(start if keep_marks else start + 1, end + 1 if keep_marks else end, role,
                       () if keep_marks else continuations):
            return stopped(failed_at)
        pos = end + 1
    if not consume(pos, len(source), "NARRATOR"):
        return stopped(failed_at)
    if previous_row is None or (current and current[2] == previous_row):
        return stopped(None)
    return previous_row + 1, None


# #3076: the same evidence applies in every script. Explicit written
# frames can introduce a complete sentence, including its punctuation.
_AUTO_WRITTEN_LEAD = re.compile(
    r"\b(?:called(?:\s+(?:in\s+the\s+(?:printed\s+)?volume|the\s+(?:book|sermon|story)))?,?"
    r"|(?:the|these|those)\s+words(?:\s+appended,?)?|words\s+appended,?"
    r"|the\s+(?:signification|meaning)\s+of"
    r"|the\s+title(?:\s+of\s+the\s+book)?\s*(?:[,—–-]+\s*(?:it\s+)?)?(?:was|is))\s*$", re.I)
_AUTO_HINT_LETTER = re.compile(r"[A-Z][+\-−]{0,2}")
_AUTO_HINT_DASH_AFTER = re.compile(r"\s*[—–-]")
_AUTO_HINT_SENTENCE_END = '.!?…"”’»。！？」』'
_AUTO_ELLIPSIS_BODY = re.compile(r"(?=[\s.…]*(?:…|\.\s*\.))[\s.…]+|\s*(?:…[?!]|—…)\s*")

# Keep the older spaced dots (including two dots) for a lone ellipsis.
# With other punctuation require an ellipsis or three dots (#3292, #3305).
# #3320 adds `⋯`, `‥`, two or more `・` or `。`, a run of mixed dots,
# a spaced dash, the horizontal bar and two leading marks (`?!…`).
_PAUSE_BODY = re.compile(
    r"(?P<bare>(?=[\s.…⋯‥]*(?:[…⋯‥]|\.\s*\.))[\s.…⋯‥]+|\s*(?:・{2,}|。{2,})\s*)|"
    r"\s*(?:[—–―-]\s*|[?!？！]{1,2})?(?:[…⋯‥]|\.{3,}|・{2,}|。{2,})+(?:[?!？！]{1,2}|[—–―-])?\s*")
# These marks and a dash or bracket can introduce a continued utterance.
_AUTO_HINT_PHRASE_LEAD_MARKS = ",;:，；："
# The speech verbs of a reporting lead (`_AUTO_SPEECH_LEAD`). The hint
# shapes below build on the same list (Rule 15, #2893).
_AUTO_SPEECH_VERB = rf"(?:{_REPORTING_VERBS}|yelled|yells|muttered|stammered|retorted|rejoined)"
# A name right after one of these verbs may be what was said ("he went 'Mister Grey'").
# A reporting lead needs a subject and the past tense, but a name after any
# tense of an utterance verb stays bound, so those forms are added here.
_AUTO_HINT_SPEECH_VERB = re.compile(
    rf"\b(?:{_AUTO_SPEECH_VERB}|says|say|saying|mumbled|mumbles|mutters|whispers|shouts|"
    r"cries|called|calls|replies|answers|asks|murmurs|screamed|screams|uttered|utters|groaned|sighed|gasped|"
    r"added|repeated|went)[ \t]*[,:]?[ \t]*$", re.IGNORECASE)


def _is_auto_quote_hint(text, start, end):
    """Can the model choose the role of this otherwise undecided mention?"""
    line_end = text.find("\n", end + 1)
    before = text[text.rfind("\n", 0, start) + 1:start]
    after = text[end + 1:len(text) if line_end < 0 else line_end]
    body = text[start + 1:end].strip()
    if _AUTO_ELLIPSIS_BODY.fullmatch(body):
        return False
    if _AUTO_WRITTEN_LEAD.search(before):
        return True
    if (_AUTO_HINT_LETTER.fullmatch(body) and (before.strip() or after.strip())
            and not _AUTO_HINT_DASH_AFTER.match(after)):
        return True
    lead = before.rstrip()
    if not lead or lead[-1] in _AUTO_HINT_SENTENCE_END:
        return False
    # Keep clause endings, interruptions and continuations after a tag
    # bound. A bare word retains its existing exception after a speech verb.
    if not body or _AUTO_CLAUSE_SHAPED_BODY.search(body) or any(c in body for c in ".；：「」『』~*"):
        return False
    if len(body.split()) == 1 and "-" not in body:
        return True
    return (lead[-1] not in _AUTO_HINT_PHRASE_LEAD_MARKS
            and unicodedata.category(lead[-1]) not in ("Pd", "Ps", "Pe")
            and not _AUTO_HINT_SPEECH_VERB.search(before))


def get_auto_quote_reply_spans(text, analysis, auto_quote_roles):
    """-> Auto spans for routing and repair (#2791).

    The current policy leaves hint-shaped guesses open as None and keeps
    rule decisions and other guesses. Older policies keep every role.
    Step 1 validation and resume use `_get_auto_quote_gate_spans` instead.
    """
    spans = analysis.get("auto_quote_spans")
    if auto_quote_roles is not True or not spans:
        return spans
    hints = {(start, end) for start, end, _ in analysis.get("auto_quote_defaults", ())
             if _is_auto_quote_hint(text, start, end)}
    if not hints:
        return spans
    return [(start, end, None if (start, end) in hints else role) for start, end, role in spans]


def _get_auto_quote_gate_spans(text, analysis, auto_quote_roles):
    """-> Step 1 spans and the speech guesses freed only by this gate (#3214).

    The reply decides guesses except a character's pause (#2791, #3292).
    Rule decisions and older plans retain their roles. Track which
    spans changed so saved SYSTEM rows keep the original hint policy.
    """
    spans = get_auto_quote_reply_spans(text, analysis, auto_quote_roles)
    if auto_quote_roles is not True or not spans or not analysis.get("auto_quote_defaults"):
        return spans, ()
    defaults = {(start, end) for start, end, _ in analysis["auto_quote_defaults"]
                if not _AUTO_ELLIPSIS_BODY.fullmatch(text, start + 1, end)}
    freed = {(start, end) for start, end, role in spans if role == "SPOKEN" and (start, end) in defaults}
    return [(start, end, None if (start, end) in defaults else role) for start, end, role in spans], freed


def matches_auto_quote_roles(source, entries, spans, continuations=()):
    """Allow paired delimiters on mentions and one model-selected role per unresolved span."""
    return isinstance(entries, list) and _get_auto_quote_rows_end(
        source, entries, spans, 0, continuations) == len(entries)


def _split_quote_regions(source_text):
    """Return (analysis, outside, inside) for outer dialogue quotes."""
    # Without a supplied analysis the chunk may end mid-speech. Do not
    # infer a missing closer and exempt the speech as unpaired (#2815).
    analysis = analyze_outer_quote_regions(source_text, allow_open_end=True)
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


def _get_allowed_nested_quote_positions(text, content_ranges, source_text, row_start):
    """-> positions in `text` of quote marks that are content, not delimiters.

    Match adopted speech (#2331) or an inner term (#3023, #3017) in a
    row, including a split row within that content (#2862). Other marks
    still trigger `mixed_quote_region`.
    """
    allowed = set()
    for content_start, content_end in content_ranges:
        content = source_text[content_start:content_end]
        leading = len(content) - len(content.lstrip())
        content = content.strip()
        if not content:
            continue
        base = content_start + leading
        if 0 < len(text) < len(content) and text in content:
            # A fragment repeated outside the speech might carry real
            # delimiters. The fragment alone cannot identify that copy.
            if (row_start is not None and base <= row_start and row_start + len(text) <= base + len(content)
                    and source_text.startswith(text, row_start)):
                return {i for i, char in enumerate(text) if char in _QUOTE_CHARS}
        offset = text.find(content)
        while offset != -1:
            for position in range(base, base + len(content)):
                if source_text[position] in _QUOTE_CHARS:
                    allowed.add(offset + position - base)
            offset = text.find(content, offset + 1)
    return allowed


def _has_quote_delimiter(text, region_texts, allowed_positions=frozenset(), german_inches=()):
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
        # The row lacks the source's outer German delimiters, so its
        # classifier alone cannot recognize the measurement (#2984).
        if ((_is_inch_mark(text, position, char) or token in german_inches)
                and any(_region_has_number_mark(region, token)
                        for region in region_texts)):
            continue
        return True
    return False


_ROW_END_PUNCTUATION = _SENTENCE_END | set("—–")


def _region_contains_entry(regions, entry_text):
    needle = normalize_text(entry_text).split()
    if not needle:
        return True
    part = " ".join(entry_text.split())
    for region in regions:
        haystack = normalize_text(region).split()
        if any(haystack[i:i + len(needle)] == needle
               for i in range(len(haystack) - len(needle) + 1)):
            return True
        # A row can end at punctuation without a space (#2991). Require
        # its literal text within one region, allowing whitespace changes.
        source = " ".join(region.split())
        at = source.find(part)
        while at >= 0:
            end = at + len(part)
            if ((not at or source[at - 1] == " " or source[at - 1] in _ROW_END_PUNCTUATION)
                    and (end == len(source) or source[end] == " " or source[end - 1] in _ROW_END_PUNCTUATION)):
                return True
            at = source.find(part, at + 1)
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


def _contiguous_spoken_groups(entries, model_system=False):
    """-> runs of consecutive SPOKEN entries as one text per run.

    A NARRATOR entry between two SPOKEN ones breaks the run: the model put
    narration there, so the words are no longer contiguous dialogue.
    """
    groups, current = [], []
    for entry in entries:
        if isinstance(entry, dict) and (entry.get("type") == "SPOKEN"
                                       or is_model_system_row(entry, model_system)):
            current.append(str(entry.get("text") or ""))
        elif current:
            groups.append(" ".join(current))
            current = []
    if current:
        groups.append(" ".join(current))
    return groups


def _get_unverified_entry_numbers(source_text, entries, ranges, *, speech_starts=()):
    """-> the numbers of the entries that lie inside text the segmenter could not vouch for.

    Only containment of the ENTRY inside the tail is left to the model: a
    model may sentence-split an unverified tail, and each piece is unchecked.
    A tail inside the entry is not skipped (#2390 review 4 finding 1): an
    entry that merges a confident line with an unverified tail still contains
    vouched text, so the quote-region gate must validate it, or a confident
    tag in the merged entry would escape validation. That is the same class as
    the rev3 chunk-wide downgrade, one entry narrower.

    Each entry's words are placed in the source in reply order, each search
    starting after the previous entry's words, and the entry is inside a tail
    only when that position is (#2807). Matching its words anywhere in a tail
    exempted a row outside it whose words a tail also held, such as `No,`
    beside a tail that says "nothing". An entry with no words is exempt, as
    before.

    A word is a run of word characters, joined across an apostrophe of any
    form in `_APOSTROPHE_VARIANTS` or a hyphen. Its key is `normalize_text`
    after every apostrophe form becomes `'`: lowercased (not casefolded, so
    `STRASSE` is not `Straße`), with the apostrophes and hyphens dropped
    (`don‘t`, `donʼt` and `dont` are one word). Inside a row, the gap between
    two words must match the source's: glued by punctuation alone
    (`она.Пойдём`), or holding whitespace, since `normalize_text` joins the
    first kind into one word.
    """
    def words(text):
        found, previous = [], None
        for match in _ROW_PLACEMENT_WORDS.finditer(text):
            glued = previous is not None and not any(
                char.isspace() for char in text[previous:match.start()])
            found.append((match.start(), match.end(),
                          normalize_text(match.group().translate(_APOSTROPHE_FOLD)), glued))
            previous = match.end()
        return found

    source = words(source_text)
    starts = {}
    for index, (_start, _end, word, _glued) in enumerate(source):
        starts.setdefault(word, []).append(index)
    numbers = set()
    cursor = 0
    for number, entry in enumerate(entries, 1):
        row = [(word, glued) for _start, _end, word, glued in words(
            str(entry.get("text") or "") if isinstance(entry, dict) else "")]
        if not row:
            numbers.add(number)
            continue
        candidates = starts.get(row[0][0], [])
        for index in candidates[bisect.bisect_left(candidates, cursor):]:
            # The gap before the row's first word lies outside the row. The
            # words are compared one at a time, so a row that does not fit
            # stops at its first unequal word (#2825).
            if index + len(row) <= len(source) and all(
                    source[index + offset][2:] == row[offset] for offset in range(1, len(row))):
                cursor = index + len(row)
                begin, end = source[index][0], source[cursor - 1][1]
                # A missing final closer leaves the tag unsettled. Repeated
                # paragraph openers still establish the start of speech.
                if (entry.get("type") == "NARRATOR" and speech_starts
                        and any(begin <= at < end for at in speech_starts)):
                    break
                if any(low <= begin and end <= high for low, high in ranges):
                    numbers.add(number)
                break
    return numbers


# A word, joined across a hyphen or any apostrophe form `script_preflight`
# lists (Rule 15). `_get_unverified_entry_numbers` keys it by `normalize_text`.
_ROW_PLACEMENT_WORDS = re.compile(rf"\w+(?:[{re.escape(_APOSTROPHE_VARIANTS)}-]\w+)*")


def _matches_nested_narration_reading(text, entries, adopted):
    """A comma, dash or bracket can introduce a quotation in prose (#2861).

    Match by position so the inner phrase cannot trade roles with a separate
    speech, even if both have the same words. Keep explicit speech tags.
    """
    undecided = set()
    for opener, start, end, closer in adopted:
        lead = text[max(0, opener - _AUTO_CONTEXT):opener].rstrip()
        if (lead.endswith((",", "—", "–", "--", "(", "[", "{"))
                and not _is_paragraph_continuation_opener(text, opener)
                and not _AUTO_REPORTED_LEAD.search(lead)
                and not _AUTO_SPEECH_TAIL.match(text[closer + 1:closer + 1 + _AUTO_CONTEXT])
                and _ends_on_speech_punctuation(text, start, end)):
            undecided.add(opener)
    if not undecided:
        return False
    paired = _paired_quote_intervals(text, 0, len(text))
    outer = _get_outer_quote_intervals(paired, adopted) if paired else None
    if not outer:
        return False
    spans = [(start, end, None if start in undecided else "SPOKEN") for start, end in outer]
    if matches_auto_quote_roles(text, entries, spans):
        return True
    # The marks-only split also omits inner delimiters. Skip just those
    # positions, never the words inside them or a neighbouring speech.
    inner_marks = {pos for pair in set(paired).difference(outer) for pos in pair}
    return matches_auto_quote_roles(text, entries, spans, inner_marks)


def _get_carried_paragraph_reading(text, analysis, *, model_system=False):
    """Read a possible new speech at local depth for the reply gate only."""
    if analysis.get("carried_speech_restart"):
        mark, keep = analysis["carried_speech_restart"]
        local = analyze_outer_quote_regions(text[mark:], auto_quote_roles=False)
        local_pairs = [(mark + a, mark + b, tuple(mark + c for c in conts))
                       for a, b, conts in local.get("outer_quote_pairs", ())]
        local_closers = [mark + c for c in local.get("outer_quote_closers", ())]
        if mark == 0:
            # The new pair settled the direction for the whole chunk.
            return {**analysis, "regions": local["regions"],
                    "unverified_carried_ranges": local.get("unverified_carried_ranges", ()),
                    "auto_quote_unpaired_ranges": [],
                    "outer_quote_pairs": local_pairs, "outer_quote_closers": local_closers}
        # Auto may have treated the new closer as an unmatched opener.
        # Only stretches before this turn belong to the earlier reading.
        earlier = [(start, min(end, mark)) for start, end in analysis.get("auto_quote_unpaired_ranges", ())
                   if start < mark]
        earlier_pairs = [p for p in analysis.get("outer_quote_pairs", ()) if p[1] < mark]
        earlier_closers = [c for c in analysis.get("outer_quote_closers", ()) if c < mark]
        if model_system:
            # A SYSTEM notice can follow a settled restart. Only the local
            # reading can vouch for uncertainty beyond that restart.
            ranges = [(a, min(b, mark)) for a, b in analysis["unverified_carried_ranges"] if a < mark]
            ranges.extend((mark + a, mark + b) for a, b in local.get("unverified_carried_ranges", ()))
            analysis = {**analysis, "unverified_carried_ranges": ranges}
        return {**analysis, "regions": analysis["regions"][:keep] + local["regions"],
                "auto_quote_unpaired_ranges": earlier,
                "outer_quote_pairs": earlier_pairs + local_pairs,
                "outer_quote_closers": earlier_closers + local_closers}
    ranges = analysis.get("unverified_carried_ranges")
    if not ranges or ranges[0][0] != 0:
        return analysis
    mark = ranges[0][1]
    # A cut can leave just the closing mark before a reporting clause.
    # The mark itself is uncertain, but the tag is outside the speech.
    opener = analysis.get("initial_outer_opener")
    if (opener, text[:1]) in _PAIRED and len(text) > 1:
        if text[1].isspace() or text[1] in ",;:，、":
            local = analyze_outer_quote_regions(text[1:], auto_quote_roles=False)
            regions = local["regions"] or [{"type": "NARRATOR", "text": text[1:].strip()}]
            return {**analysis, "regions": regions, "unverified_carried_ranges": [(0, 1), *ranges[1:]]}
        if opener == "«" and mark == 1 and len(text) > 2:
            # A paragraph-initial » can mark continued speech. The next »
            # still separates the reporting clause from the doubtful words.
            local = analyze_outer_quote_regions(opener + text[1:], auto_quote_roles=False)
            return {**analysis, "regions": local["regions"]}
    if mark >= len(text) or text[mark] not in _SELF_PAIRED:
        return analysis
    boundary = _BLANK_LINE.search(text, mark)
    end = boundary.start() if boundary else len(text)

    def next_mark(start, *, skip_inches=False):
        return next((at for at in range(start, end) if text[at] in _PAIRED_QUOTE_CHARS
                     and not (skip_inches and _is_inch_mark(text, at, text[at], True, opener=text[mark]))), end)

    terms_end = None
    if _is_straight_opener_shaped(text, mark):
        close = _get_straight_term_close(text, mark, end)
        if close is None:
            return analysis
        # A term can follow a full stop inside continued speech. A later
        # closer without its own opener still belongs to that speech.
        terms_end = _get_same_mark_terms_end(text, mark, end, stop_at_speech=True)
        if ((_follows_sentence_end(text, 0, mark) and not terms_end)
                or _is_straight_utterance(text, close, end)):
            local = analyze_outer_quote_regions(text, auto_quote_roles=False)
            return {**analysis, "regions": local["regions"]}
        stop = next_mark(terms_end or close + 1, skip_inches=bool(terms_end))
    else:
        # A measurement can precede another dimension or quoted terms
        # inside the carried speech. Neither starts a new turn.
        stop = mark
        while (stop < end and text[stop] in _SELF_PAIRED and _is_number_char(text[stop - 1])
               and _is_measurement_continuation(text, stop, allow_unfinished=True)):
            stop = next_mark(stop + 1)
        if stop == mark:
            return analysis
        if stop < end and text[stop] in _SELF_PAIRED and _is_straight_opener_shaped(text, stop):
            terms_end = _get_same_mark_terms_end(text, stop, end, stop_at_speech=True)
            if terms_end:
                stop = next_mark(terms_end, skip_inches=True)
                # The walk can have closed at the inch mark. Read the
                # remaining clause inside the speech until its real closer.
                local = analyze_outer_quote_regions(text[terms_end:], initial_depth=1, auto_quote_roles=False)
                analysis = {**analysis, "regions": local["regions"]}
    if not terms_end and stop < end and _is_straight_opener_shaped(text, stop) and text[stop] in QUOTE_MARKS:
        # A second pair starts a new speech only without a separate outer closer.
        local = analyze_outer_quote_regions(text, auto_quote_roles=False)
        analysis = {**analysis, "regions": local["regions"]}
    return {**analysis, "unverified_carried_ranges": [(0, stop), *ranges[1:]]}


def _is_quoted_letter_span(source_text, start, end, cont_set, *, prefix=None, allow_inline_read=False):
    """True when paired quote `(start, end)` is a reopened or paragraph-read letter (#3482, Rule 15)."""
    has_cont = bool(cont_set) and any(start < offset < end for offset in cont_set)
    body = source_text[start + 1:end]
    stripped_body = (
        "".join(ch for offset, ch in enumerate(body, start + 1) if offset not in cont_set)
        if has_cont else body
    )
    if _contains_paired_quote(stripped_body):
        return False
    lead_prefix = source_text[:start] if prefix is None else prefix
    if has_cont:
        return bool(_AUTO_BARE_READ.search(lead_prefix) or _is_auto_letter_lead(source_text[:start]))
    if allow_inline_read:
        return bool(_AUTO_BARE_READ.search(lead_prefix))
    return bool(
        _BLANK_LINE.search(lead_prefix[len(lead_prefix.rstrip()):])
        and _AUTO_BARE_READ.search(lead_prefix)
    )


def _get_reopened_letter_ranges(source_text):
    """Return [(start, end + 1), ...] for quoted letters after a reading/writing lead (#3482)."""
    continuations = []
    paired = _paired_quote_intervals(source_text, 0, len(source_text), continuations)
    if not paired:
        return []
    cont_set = set(continuations)
    return [
        (start, end + 1)
        for start, end in paired
        if _is_quoted_letter_span(source_text, start, end, cont_set)
    ]


def _get_narrator_outside_with_letters(source_text, source_regions, letter_ranges):
    """Return narration runs merging `NARRATOR` regions with `SPOKEN` regions inside `letter_ranges`."""
    merged = []
    run = []
    cursor = 0
    for region in source_regions:
        text = str(region.get("text") or "")
        placed = _place_row(source_text, text, cursor)
        region_span = None
        if placed is not None:
            end = placed[1]
            if "\n" in text and end - placed[0] < len(text.strip()):
                for line in text.splitlines()[1:]:
                    line_text = line.strip()
                    line_placed = _place_row(source_text, line_text, end) if line_text else None
                    if line_placed is not None:
                        end = line_placed[1]
            cursor = end
            region_span = (placed[0], end)
        is_allowed = region.get("type") == "NARRATOR" or (
            region.get("type") == "SPOKEN"
            and region_span is not None
            and any(l_start <= region_span[0] and region_span[1] <= l_end for l_start, l_end in letter_ranges)
        )
        if is_allowed:
            if text:
                run.append(text)
        elif run:
            merged.append(" ".join(run))
            run = []
    if run:
        merged.append(" ".join(run))
    return merged


def _quote_region_findings(source_text, entries, quote_analysis=None,
                           quoted_must_be_spoken=True,
                           unquoted_must_be_narrator=True, *, model_system=False):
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
    # Keep the supplied depth and pairing evidence even when it has no regions.
    if quote_analysis and quote_analysis.get("unverified_carried_ranges"):
        quote_analysis = _get_carried_paragraph_reading(
            source_text, quote_analysis, model_system=model_system and any(is_model_system_row(r, True) for r in entries))
    range_analysis = quote_analysis
    if quote_analysis and not quote_analysis.get("regions"):
        quote_analysis = None
    if not quote_analysis and unverified_prefixes is None and \
            not any(char in source_text for char in _QUOTE_CHARS):
        # Without analysis, protect the opening speech even when a known
        # tag made the split confident. Leave the rest to the model.
        unverified_prefixes = _dash_openings(source_text) or None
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
                            or single_analysis.get("unresolved_single_boundary")
                            or (single_analysis.get("uncertain_single_quoted_speech")
                                and single_analysis.get("regions"))):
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
                                 for group in _contiguous_spoken_groups(entries, model_system)):
                continue
            entry_number = next(
                (number for number, entry in enumerate(entries, 1)
                 if isinstance(entry, dict)
                 and _region_contains_entry([str(entry.get("text") or "")],
                                            prefix)), 1)
            findings.append({
                "code": "quote_region_misclassified", "entry_number": entry_number,
                "rule": "unverified_dash_speech",
                "message": "The opening speech of a dash line must be SPOKEN."})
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
    enforce_both = quoted_must_be_spoken and unquoted_must_be_narrator
    if enforce_both and source_analysis.get("unresolved_single_boundary"):
        return [{"code": "mixed_quote_region", "entry_number": 1, "rule": "unresolved_single_boundary",
                 "message": "The source does not establish where the single-quoted speech ends."}], "ran"
    if source_analysis.get("exact_displayed_object"):
        if _matches_displayed_object_entries(source_text, entries, model_system=model_system):
            return [], "ran"
        if enforce_both:
            return [{"code": "quote_region_misclassified", "entry_number": 1, "rule": "displayed_object",
                     "message": "Keep the displayed quotation in the attribution following the speech."}], "ran"
    if source_analysis.get("exact_sibling_regions") and enforce_both:
        if _matches_region_partition(source_analysis["regions"], entries, model_system=model_system):
            return [], "ran"
        return [{"code": "quote_region_misclassified", "entry_number": 1, "rule": "sibling_regions",
                 "message": "Preserve the text and roles of the separate quoted speeches."}], "ran"
    if adopted_spans is None:
        # The spans the analyzer actually adopted (Rule 15): a span it could
        # not open is not speech, so its marks are not content either.
        adopted_spans = source_analysis.get("adopted_single_quote_spans", [])
    if (adopted_spans and enforce_both
            and _matches_nested_narration_reading(source_text, entries, adopted_spans)):
        return findings, "ran"
    # Complete single-quoted speeches the analysis did not adopt (#2331
    # review 2). Only a targeted chunk reports them.
    unadopted_spans = source_analysis.get("unadopted_single_quote_spans") or []
    # In a targeted chunk the adopted span's single-quote delimiters are real
    # delimiters. A row that keeps only the nested pair as SPOKEN and puts the
    # span's own words in NARRATOR is inside out (#2331 review 4 finding 3).
    nested_pair_only = (_nested_pair_only_entries(
        entries, adopted_spans, source_text) if adopted_spans else set())
    # Only the supplied analysis knows the run's Auto policy. The fallback
    # walk cannot grant Auto exemptions to a legacy paste (#2993).
    if range_analysis:
        unverified_ranges = [*unverified_ranges, *range_analysis.get("unverified_carried_ranges", ())]
    speech_starts = set()
    if range_analysis and range_analysis.get("auto_quote_unpaired_ranges"):
        stretches = range_analysis["auto_quote_unpaired_ranges"]
        unverified_ranges = [*unverified_ranges, *stretches]
        for (first, stop), (second, end) in zip(stretches, stretches[1:], strict=False):
            if (stop == second and source_text[first] == source_text[second] == "“"
                    and _is_paragraph_continuation_opener(source_text, second)):
                for start, limit in ((first, stop), (second, end)):
                    word = _ROW_PLACEMENT_WORDS.search(source_text, start, limit)
                    # A misprinted closer at the end of a paragraph cannot
                    # establish speech in the next plain paragraph (#2901).
                    if word and not _BLANK_LINE.search(source_text, start, word.start()):
                        speech_starts.add(word.start())
    letter_ranges = (
        _get_reopened_letter_ranges(source_text) if quoted_must_be_spoken else []
    )
    if letter_ranges:
        unverified_ranges = [*unverified_ranges, *letter_ranges]
    unverified_numbers = (_get_unverified_entry_numbers(source_text, entries, unverified_ranges,
                                                         speech_starts=speech_starts)
                          if unverified_ranges else set())
    german_inches = {_number_mark_token(source_text, at)
                     for at in source_analysis.get("carried_german_inches", _classify_german_high_marks(source_text)[2])}
    content_ranges = [(start, end) for _, start, end, _ in adopted_spans]
    for start in source_analysis.get("html_lines", ()):
        end = source_text.find("\n", start)
        content_ranges.append((start, len(source_text) if end < 0 else end))
    spoken_ranges = content_ranges
    narrator_ranges = [*content_ranges, *letter_ranges] if letter_ranges else content_ranges
    narrator_outside = (
        [*outside, *_get_narrator_outside_with_letters(source_text, source_analysis["regions"], letter_ranges)]
        if letter_ranges else outside
    )
    inner_terms = source_analysis.get("inner_quote_terms")
    if inner_terms and _matches_region_partition(source_analysis["regions"], entries, model_system=model_system):
        # An identical term elsewhere may carry real outer delimiters.
        # The partition vouches only for the marks, never for other roles.
        spoken_ranges = [*content_ranges, *inner_terms]
    cursor = 0
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "")
        placed = _place_row(source_text, text, cursor) if spoken_ranges else None
        if placed:
            cursor = placed[1]
        entry_type = entry.get("type")
        if is_model_system_row(entry, model_system):
            continue
        enforce_entry = (quoted_must_be_spoken if entry_type == "NARRATOR"
                         else unquoted_must_be_narrator)
        if not enforce_entry:
            continue
        if number in unverified_numbers:
            continue
        if number in nested_pair_only:
            findings.append({"code": "quote_region_misclassified", "entry_number": number,
                             "rule": "nested_pair_only",
                             "message": "SPOKEN text is only the phrase quoted inside single-quoted speech; the surrounding words are the speech."})
            continue
        expected = inside if entry.get("type") == "SPOKEN" else narrator_outside
        other = outside if entry.get("type") == "SPOKEN" else inside
        ranges = spoken_ranges if entry_type == "SPOKEN" else narrator_ranges
        if _has_quote_delimiter(text, expected + other,
                                _get_allowed_nested_quote_positions(text, ranges, source_text,
                                                                    placed[0] if placed else None), german_inches):
            findings.append({"code": "mixed_quote_region", "entry_number": number,
                             "message": "An entry combines quote delimiters with narration or dialogue; split at the quote boundary."})
            continue
        in_expected = _region_contains_entry(expected, text)
        if (not in_expected and entry.get("type") == "SPOKEN" and adopted_spans
                and _matches_unadopted_single_quote_span(
                    text, unadopted_spans, source_text)):
            # A targeted chunk also holds complete single-quoted speeches the
            # analyzer did not adopt. The model's split of them is right even
            # though they sit in the analyzer's NARRATOR text (#2331 review 2).
            in_expected = True
        if not in_expected and _region_contains_entry(other, text):
            findings.append({"code": "quote_region_misclassified", "entry_number": number,
                             "message": "SPOKEN text must originate inside quotes and NARRATOR text outside quotes."})
        elif not in_expected:
            findings.append({"code": "crosses_quote_boundary", "entry_number": number,
                             "message": "Entry text crosses a dialogue quote boundary; split narration and spoken text."})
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
            if not quote_regions and "system_masked_source" not in (quote_analysis or {}):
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


# Physical conditions and path nouns with strong evidence of a single phrase.
# Inflection alone cannot distinguish a modifier from a noun like “landing”.
_PATH_CONDITIONS = frozenset({"blocked", "collapsed", "cracked", "damaged", "flooded"})
_PATH_NOUNS = frozenset({"bridge", "corridor", "lane", "passage", "path", "road", "tunnel", "walkway"})
_DESTINATION_PREPOSITION = r"(?:across|along|by|into|over|past|through|to|towards?)"


_DESTINATION_TAIL = re.compile(
    rf"\b{_DESTINATION_PREPOSITION}\s+(?:(the|an?)\s+)?([A-Za-z]+)\.$")
_STATEMENT_START = r"""(?:^|[.!?]["”’'»]?)\s*"""
_POSSESSIVE = r"(?:my|your|his|her|their|our)"
_MARKING = r"(?:badge|label|card|plaque|plate|sign|nameplate|tablet|roster|inscription|placard|stone)"
_MARKED_SUBJECT = rf"(?:the|an?|{_POSSESSIVE})\s+(?:[\w'-]+\s+)?{_MARKING}"
_PRINTED_LABEL = re.compile(
    rf"{_STATEMENT_START}(?P<surface>{_MARKED_SUBJECT})\s+"
    r"(?:read|bore|displayed|proclaimed|listed|showed|said)\s*[:=]?\s*$", re.I)
_EXPLICIT_NAME = re.compile(
    rf"{_STATEMENT_START}(?:{_POSSESSIVE}\s+(?:full\s+)?name\s+(?:was|is)|"
    rf"{_MARKED_SUBJECT}(?:\s+on\s+{_MARKED_SUBJECT})?\s+(?:clearly\s+)?(?:gave|listed|recorded|identified|named)\s+"
    rf"(?:{_POSSESSIVE}\s+(?:full\s+)?name|him|her|them)\s+as)\s+$", re.I)
_QUOTED_ASSIGNMENT = re.compile(
    rf"{_STATEMENT_START}(?:they|she|he|we|I)\s+(?:called|addressed)\s+"
    r"(?:him|her|them|me|us|you)\s+(?:as\s+)?$", re.I)
_PRINTED_POST = re.compile(
    rf"{_STATEMENT_START}{_MARKED_SUBJECT}\s+listed (?:the bearer['’]s|the) post(?: of [^.!?]+)?\.\s*"
    rf"(?:it|{_MARKED_SUBJECT}) read\s*$", re.I)


# The naming clause can extend through a completed past event. An instruction
# with a prospective time clause ("March until I give the signal") stays open.
_PAST_NAME_DURATION = re.compile(
    r"\s+(?:until|(?:long\s+)?after)\s+(?:she|he|they|we|I)\s+"
    r"(?:had\s+(?:been|gone|left|[a-z]+ed)|left|was|were)\b", re.I)
_PRINTED_ROLE = re.compile(
    r"(?:personal|senior|consulting|research|field|relief)\s+"
    r"(?:physician|assistant|liaison)(?:\s+(?:temporarily\s+)?(?:assigned|reassigned))?\s+to", re.I)
# In a naming or inscription predicate the assertion itself must be true.
_TITLE_IDENTITY = re.compile(
    rf"\s+(?:appear(?:ed|s)\s+on\s+{_MARKED_SUBJECT}\b|"
    rf"(?:was|were|is)\s+(?:{_POSSESSIVE}\s+(?:full\s+)?name|"
    r"(?:the|an?)\s+(?:minister|doctor))\b)")

# An action independently identifies its subject even when it never happened.
# Keep the head case-sensitive: a following surname such as "Read" or "Rose"
# is not a predicate. Only ordinary manner/frequency modifiers license a head.
_ACTION_MODIFIER = (r"(?:quietly|silently|slowly|quickly|carefully|patiently|calmly|gently|"
                    r"promptly|usually|often|sometimes|always|rarely|never)")
# "Stood for" can describe what a name denotes. "Referred to" needs
# evidence of a person's act of reference, not merely a possible referent.
_STAND_COMPLEMENT = r"(?!\s+for\b)"
_PERSONAL_REFERENCE = (rf"(?=\s+to\s+{_POSSESSIVE}\s+(?:(?:earlier|previous|former|own)\s+)?"
                       r"(?:postings?|letters?|work|speech|remarks?)\b)")
# These heads also predicate an expression ("call to mind", "count among").
# License only the personal request or the transitive counting construction.
_ACTION_BASE = (rf"(?:answer|arrive|bring|call(?=\s+for\s+{_POSSESSIVE}\s+)|catch|close|come|"
                rf"count(?=\s+(?:the|an?|{_POSSESSIVE})\s+)|deliver|draw|drink|drive|eat|enter|find|get|"
                r"give|go|hear|hold|keep|lead|leave|look|make|meet|open|put|"
                rf"read|refer{_PERSONAL_REFERENCE}|rescue|return|rise|run|say|see|sign|sit|speak|stand{_STAND_COMPLEMENT}|"
                r"take|tell|wait|walk|work|write)")
# Keep inflections of known actions. An arbitrary -ed head can instead
# predicate denotation or existence of the expression itself.
_REGULAR_PAST = (r"(?:answered|arrived|bolted|carried|cleaned|closed|delivered|entered|fixed|looked|lowered|opened|polished|repaired|"
                 rf"referred{_PERSONAL_REFERENCE}|rescued|returned|signed|unlocked|waited|walked|welcomed|worked)")
_PARTICIPLE = (rf"(?:{_REGULAR_PAST}|brought|caught|come|found|gone|heard|held|kept|left|made|"
               rf"met|put|read|said|sat|seen|spoken|swept|stood{_STAND_COMPLEMENT}|taken|told|written)")
_TITLE_ACTION = re.compile(
    rf"\s+(?:{_ACTION_MODIFIER}\s+)*(?:(?:did|does|do)(?:\s+not|n['’]t)?\s+"
    rf"(?:{_ACTION_MODIFIER}\s+)*{_ACTION_BASE}|"
    rf"(?:was|were|is|are)(?:\s+not|n['’]t)?\s+(?:{_ACTION_MODIFIER}\s+)*"
    rf"(?:carrying|reading|writing|walking|working|waiting|sitting|standing{_STAND_COMPLEMENT}|speaking|looking|holding)|"
    rf"(?:has|had|have)(?:\s+not|n['’]t)?\s+(?:already\s+|{_ACTION_MODIFIER}\s+)*{_PARTICIPLE}|"
    rf"{_REGULAR_PAST}|signs|opens|walks|enters|waits|arrives|returns|"
    rf"led|leads|reads?|wrote|writes|went|goes|(?:stood|stands){_STAND_COMPLEMENT}|sat|sits|took|takes|"
    r"left|leaves|spoke|speaks|put|kept|rose|ran|came|brought|caught|swept|drew|drank|drove|"
    r"ate|found|gave|got|heard|held|made|met|said|saw|told)\b")

_MODAL = r"(?:may|might|would|could)"
# A finite action can take an object with a restrictive clause (including
# a zero relative), or a speaker can report a finite complement. Locate the
# subordinate subject and modal together. Leave outer qualifications intact.
_CLAUSE_SUBJECT = rf"(?:it|{_REPORTING_SUBJECT})"
_OBJECT_NOUN = (rf"(?:the|an?|{_POSSESSIVE})\s+"
                r"(?:(?!(?:and|or|but|if|that|which|who|whom)\b)[a-z]+\s+){1,4}")
_SUBORDINATE_MODAL = re.compile(
    rf"\s+{_OBJECT_NOUN}(?:(?:that|which|who|whom)\s+(?:{_CLAUSE_SUBJECT}\s+)?|"
    rf"{_CLAUSE_SUBJECT}\s+)(?P<modal>{_MODAL})\s+[a-z]+\b")
_REPORTED_MODAL = re.compile(
    rf"\s+(?:that\s+)?{_CLAUSE_SUBJECT}\s+(?P<modal>{_MODAL})\s+[a-z]+\b")

# A particle and a role complement can predicate adoption of the expression
# itself ("took off as a name"). Its grammatical subject need not be a person.
_LABEL_COMPLEMENT = re.compile(
    # Particles and predicative complements ("took hold", "looked promising")
    # can precede a subject role. A determiner starts a separate object.
    rf"\s+(?P<before_role>(?:(?!(?:an?|the|{_POSSESSIVE}|me|him|them|it|us|you|she|he|they|"
    r"we|and|or|but|if|as)\b)[a-z]+\s+){0,5})as\s+"
    r"(?:(?:an?|the|their|its)\s+)?(?:[a-z]+\s+){0,2}(?:nickname|name|label|title)"
    r"(?=$|[,;:]|\s+(?:for|of|in|among|at|on)\b)")
# In these transitive frames the proposed role belongs to the object.
# A direct quotation arrives as "quoted words". Keep "read well as a name"
# and "looked promising as a name" available as descriptions of the subject.
_LABELED_OBJECT = re.compile(
    r"(?:(?:write|writes|wrote|written|writing)(?: down)?|put (?:down|forward)|"
    r"(?:read|reads|reading) out) (?!(?:down|itself)\b)[a-z]+(?: [a-z]+)*|"
    r"(?:say|said|speak|speaks|spoke|spoken|speaking|read|reads|reading) "
    r"(?:(?:aloud|out) )?(?:quoted words|initials|names|labels|nicknames)"
    r"(?: (?:aloud|out loud|once|twice|again|softly|quietly|loudly|slowly|quickly|"
    r"calmly|gently|clearly|firmly|plainly|carefully|smoothly|distinctly|briefly)){0,2}")
# A bare "caught on", including a time or place adjunct, can describe
# adoption. A prepositional object and a second, physical result sharing the
# subject distinguish a person snagging on something.
_CAUGHT_ON = re.compile(r"\s+on\b")
_GARMENT = rf"{_POSSESSIVE}\s+(?:coat|sleeve|shirt|belt|jacket|dress|skirt|cloak)\b"
_RESCUER = rf"(?:{_REPORTING_SUBJECT}|(?:two|three|several|both)\s+[a-z]+)"
_ATTACHMENT_PARTICIPLE = (
    rf"(?:(?:tearing|ripping|snagging|rending)\s+{_GARMENT}|"
    rf"(?:dangling|hanging)\s+(?:there\s+)?(?:by|from)\s+{_POSSESSIVE}\s+[a-z]+)"
    rf"(?:\s+(?:as|while|when|before|until)\s+(?:{_REPORTING_SUBJECT}|it)\s+"
    r"(?:[a-z]+\s+){0,5}[a-z]+)?")
_ATTACHMENT_RESULT = re.compile(
    rf"\s+on\s+(?:the|an?|{_POSSESSIVE})\s+(?:"
    r"(?:[\w'-]+\s+){1,4}"
    r"and\s+(?:(?:dangled?|hang|hung|stay(?:ed)? suspended)\s+(?:there\s+)?"
    rf"(?:(?:by|from)\s+{_POSSESSIVE}\s+[a-z]+|"
    rf"until\s+{_RESCUER}\s+(?:(?:freed?|released?)\s+(?:him|her|them)|"
    r"pull(?:ed)?\s+(?:him|her|them)\s+(?:free|down)))|"
    rf"(?:(?:struggled?\s+to\s+)?free|tear|tore)\s+{_GARMENT}|"
    r"(?:freed? (?:himself|herself|themselves)|pull(?:ed)? (?:himself|herself|themselves) free))\b|"
    rf"(?:[\w'-]+\s+){{0,3}}[\w'-]+(?P<participle_aside>,\s+{_ATTACHMENT_PARTICIPLE})(?=$|[,;:—(]))")
_REFERENCE_CORRECTION = re.compile(r"(?:the|that|this) name (?:instead )?refer(?:red|s) to\b", re.I)

_UNASSERTED = re.compile(
    r"\b(?:if|unless|whether|perhaps|supposedly|reportedly|allegedly|apparently|"
    r"supposed|rumou?red|mistakenly|incorrectly|according to|or so|as though|"
    rf"was said to|{_MODAL})\b", re.I)
_FICTION = r"(?:imagined|fictional|fictitious|imaginary|hypothetical|purported|alleged|unconfirmed|unverified|made[- ]up|invented)"
_FICTIONAL_MARKING = re.compile(rf"\b{_FICTION}\b", re.I)
_FICTIONAL_FRAME = re.compile(
    rf"\b(?:in|within|from|during)\s+(?:(?:an?|the|{_POSSESSIVE})\s+)?"
    r"(?:(?!(?:to|of|about|by|the|an?|and|that|he|she|they|his|her)\b)[a-z]+\s+){0,3}"
    rf"(?:dreams?|imagination|mind|fantas(?:y|ies)|fiction|stor(?:y|ies)|novel|tale|{_FICTION})\b"
    rf"|\b{_FICTION}\s+(?:name|identity|character)\b", re.I)
_REPORT_AFTER_STOP = re.compile(
    r"(?i:(?:or so|according to|but only|as if)\b|"
    r"(?:this|that|it) (?:was|is) (?:a lie|untrue|false|only a dream)\b)|"
    rf"(?i:so\s+)?{_REPORTING_SUBJECT}\s+(?:[\w'-]+ly\s+)?"
    r"(?i:claimed|guessed|supposed|imagined|speculated|insisted)(?:\s+[\w'-]+ly)?\s*[.!?]")
# A retrospective qualification needs a referent. A different allegation,
# a different rehearsal event, or weather in a dream says nothing about the
# preceding assertion. Keep the evidence within the following sentence.
_NOMINAL_REPORT = re.compile(
    r"(?:this|that|it) (?:was|is) (?:(?:only|merely|just|simply) )?"
    rf"(?:(?:the |an? )?(?:[\w'-]+ ){{0,2}}[\w'-]+['’]s |{_POSSESSIVE} |the |an? )?"
    r"(?:(?:unverified|unconfirmed|unsupported) )?(?:claim|allegation|supposition|guess|invention)"
    rf"(?: (?:by|from) {_REPORTING_SUBJECT})?\s*[.!?]", re.I)
_LETTERING = r"(?:letters?|lettering|words?|name|inscription)"
_IMAGINED_WORDS = re.compile(
    rf"(?:those|these) (?:{_LETTERING} (?:existed|were) only (?:in|within) "
    rf"(?:{_POSSESSIVE}|the) (?:imagination|dream)\b|"
    rf"were (?:only |merely |just )?the {_LETTERING} "
    rf"(?:(?:that|which) )?{_REPORTING_SUBJECT} (?:had )?imagined"
    rf"(?: on {_MARKED_SUBJECT})?\s*[.!?])", re.I)
_REHEARSAL = r"(?:in|during) (?:(?:the|a) )?(?:dress )?rehearsal\b"
_REHEARSAL_FRAME = re.compile(_REHEARSAL, re.I)
_MARKING_PREDICATE = r"(?:bear|bore|read|show(?:ed)?|display(?:ed)?|spell(?:ed)?)"
_REFERENCED_MARK = rf"{_MARKING_PREDICATE}\s+(?:that|those|these|the|this)\s+{_LETTERING}\b"
_RESTRICTED_MARK = re.compile(
    rf"it\s+{_REFERENCED_MARK}\s+only\s+{_REHEARSAL}", re.I)
_FRAME_REFERENCE = re.compile(
    rf"\s*(?:[.!?]|,?\s*(?:(?:that|this)\s+(?:is|was)\b|"
    rf"(?:the\s+(?:{_MARKING}|{_LETTERING}))\b|"
    rf"it\s+{_REFERENCED_MARK}|"
    rf"(?:alone |only )?did\s+(?:the|a)\s+(?:[a-z]+\s+){{1,3}}{_REFERENCED_MARK}))", re.I)
# In an inverted "only in ... could she see" clause the restriction can
# qualify the observer's sight alone. Require the real counterpart to be
# blank and bind both surface mentions to the asserted inscription.
_SURFACE_REFERENCE = rf"(?:it|{_MARKED_SUBJECT})"
_CONTRAST_SEPARATOR = re.compile(
    r"(?:\s*[.!]\s+|(?:,\s*(?:and|but|yet)|;\s*(?:and|but|yet)?|\s+(?:and|but))\s+)", re.I)
_RESTRICTED_PERCEPTION = re.compile(
    rf"only\s+(?:{_FICTIONAL_FRAME.pattern}|{_REHEARSAL})"
    rf"\s*,?\s*(?:could|did)\s+{_REPORTING_SUBJECT}\s+(?:see|read)\s+"
    rf"(?:those|these|that|this)\s+{_LETTERING}\s+on\s+({_SURFACE_REFERENCE})\b", re.I)
_REAL_BLANK_SURFACE = re.compile(
    rf"in (?:waking life|real life|reality),?\s+({_SURFACE_REFERENCE})\s+"
    rf"(?:(?:was|is)\s+blank|(?:bore|bears|had|has)\s+no\s+{_LETTERING})\b", re.I)
# A real, earlier marking can explain why the same surface is blank now.
# Bind the patient of the change (or recollection), including its location.
_SPECIFIC_LETTERS = rf"(?:those|these|that|this|the)\s+(?:old\s+)?{_LETTERING}\b"
_RECALLED_LETTERS = (
    rf"{_SPECIFIC_LETTERS}(?:\s+(?:(?:that|which)\s+)?{_REPORTING_SUBJECT}\s+"
    r"(?:had\s+)?(?:remembered|recalled|seen|read))?")
_ERASURE = r"(?:erased|destroyed|removed|scraped|sanded|rubbed|wiped|painted over)"
_WEATHERING = (
    r"(?:had\s+(?:worn|faded|weathered|washed|flaked|peeled|rusted)|"
    r"wore|faded|weathered|washed|flaked|peeled|rusted)(?:\s+(?:away|off|out))?")
_MARK_HISTORY = re.compile(
    rf"(?:(?P<actor>{_REPORTING_SUBJECT}|(?i:someone))\s+(?:(?:himself|herself|had|already)\s+)*"
    rf"(?:{_ERASURE}(?:\s+(?:away|off|out))?|remembered|recalled)\s+{_SPECIFIC_LETTERS}|"
    rf"(?i:{_RECALLED_LETTERS})\s+(?:(?:had been|was|were)\s+{_ERASURE}(?:\s+(?:away|out))?|{_WEATHERING})|"
    rf"(?P<surface>(?i:{_SURFACE_REFERENCE}))\s+(?:had been|was) stripped of its {_LETTERING})\b")
_HISTORY_LOCATION = re.compile(rf"\s+(?:from|on|off)\s+({_SURFACE_REFERENCE})\b", re.I)
_HISTORY_CONTENT = re.compile(r"(?:\s+reading|,?\s+(?:which|that)\s+(?:read|said))\s+", re.I)
_INSCRIPTION_QUOTE_PAIRS = frozenset((*_DOUBLE_QUOTE_PAIRS, *_SINGLE_QUOTE_OPEN_CLOSE.items()))
_HISTORY_SITE = re.compile(
    r"\s+(?P<site>(?:at|in|by|near|beside|behind|outside|inside)\s+the\s+[\w'-]+)\b", re.I)
_HISTORY_PAST_VERB = (
    r"(?:[a-z]+ed|began|built|came|chose|fell|found|gave|got|grew|kept|"
    r"led|left|lost|made|met|put|ran|rose|said|saw|sent|set|sold|spent|stood|took|told|went|won|wrote)")
_HISTORY_SUBJECT = re.compile(
    rf"\s+{_REPORTING_SUBJECT}\s+(?:{_MODAL}|did|was|were|had|{_HISTORY_PAST_VERB})\b")
_HISTORY_TIME_CLAUSE = re.compile(r"\s+(?:(?:long|shortly)\s+)?(?:before|after|when|since|while)\b", re.I)
_HISTORY_TIME = re.compile(
    r"(?:\s*[.!]?$|\s+(?:during|yesterday|(?:the )?(?:last|previous|following)|"
    r"(?:(?:the|a|one) )?(?:day|week|month|year)s? (?:before|earlier|ago)|"
    rf"(?:from|in) {_POSSESSIVE} (?:youth|childhood)|"
    r"in (?:the )?(?:(?:winter|summer|autumn|spring|great|last|previous) )?"
    r"(?:storms?|fire|flood|rain|salt air|wind|weather|decades?|years?|winters?)|"
    r"over (?:the )?(?:years?|winters?|decades?|centuries|time)|"
    r"as (?:it|they) had|(?:he|she|they) (?:remembered|recalled) from)\b)", re.I)
_NEGATION = re.compile(r"\b(?:no|not|never|neither|nowhere|nobody|failed to)\b|n['’]t\b", re.I)

# Require a complete description of the physical marking. A preposition
# alone also introduces guesses, accounts and imaginary settings.
_SPATIAL_RELATION = r"(?:beneath|above|below|over|across|along|beside|behind|between|near)"
_PART_OF_SURFACE = r"(?:to the (?:left|right) of|at the (?:top|bottom|cent(?:er|re)) of)"
_LOCATION = rf"(?:{_PART_OF_SURFACE}|{_SPATIAL_RELATION}|in|on|at|under|by|with)"
_PLACE_OR_MEDIUM = (r"(?:ink|enamel|letter(?:s|ing)|handwriting|capitals|italics|type|script|print|leaf|paint|"
                    r"edge|margin|bottom|top|center|centre|side|corner|line|"
                    r"latch|handle|door(?:way)?|window|crest|seal|stamp|signature|date|heading)")
# An explicitly spatial relation takes an ordinary landmark. The more
# ambiguous "in", "under" and "with" also need a physical medium or surface.
_MODIFIER = r"(?!(?:about|of|from|that|as|who|he|she|they|was|were|is|are)\b)[a-z]+[ -]"
_MARKING_OBJECT = re.compile(rf"(?:{_MODIFIER})*{_PLACE_OR_MEDIUM}")
_LANDMARK = re.compile(rf"(?:the|an?|{_POSSESSIVE})\s+(?:{_MODIFIER}){{0,2}}[a-z]+")
_MANNER = r"(?:awkwardly|unevenly|evenly|neatly|faintly|crookedly|boldly|clearly|prominently|legibly)"
_DEGREE = r"(?:slightly|quite|rather|a little)"
_CORROBORATION = re.compile(
    r"as (?:the|an?|her|his|their) (?:original |surviving )?"
    r"(?:photograph|photo|rubbing|record|records|copy|inscription) "
    r"(?:confirm(?:ed|s)?|show(?:ed|s)?|prove(?:d|s)?)")
_NAME_JOINERS = "-‐‑'’"


def _is_physical_placement(text):
    if re.fullmatch(r"under\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", text):
        return True
    modifier, *phrases = re.split(rf"(?:\s+and\s+)?\b({_LOCATION})\s+", text)
    if not phrases:
        return bool(re.fullmatch(rf"(?:{_DEGREE}\s+)?{_MANNER}", modifier))
    if modifier and not re.fullmatch(
            rf"(?:just|right|directly|immediately|(?:{_DEGREE}\s+)?{_MANNER})\s+", modifier):
        return False
    for relation, obj in zip(phrases[::2], phrases[1::2]):
        obj = obj.strip()
        if re.fullmatch(_PART_OF_SURFACE, relation) and re.fullmatch(_MARKED_SUBJECT, obj):
            continue
        if _MARKING_OBJECT.fullmatch(obj):
            continue
        if not (re.fullmatch(_SPATIAL_RELATION, relation) and _LANDMARK.fullmatch(obj)):
            return False
    return True


def _starts_sentence_after_label(text):
    return text[:1].isupper() or text.startswith(('“', '"', '‘', "'", '«'))


def _has_real_mark_history(text, references, *, marking, inscription):
    history = _MARK_HISTORY.match(text)
    if not history:
        return False
    # A finite subject inside the apparent actor introduces a report, e.g.
    # "the clerk denied he had removed ...".
    if re.search(r"\s(?:he|she|they|we|I|that|to)\b", history["actor"] or "", re.I):
        return False
    end = history.end()
    content = _HISTORY_CONTENT.match(text, end)
    quoted_stop = False
    if content:
        # Match the full inscription, including any title abbreviation inside
        # the delimiters. The same plaque can carry different text over time.
        printed = re.match(
            rf"(.)(?i:{re.escape(inscription.rstrip('.!'))})([.!]?)(.)", text[content.end():])
        if not printed or (printed[1], printed[3]) not in _INSCRIPTION_QUOTE_PAIRS:
            return False
        end = content.end() + printed.end()
        quoted_stop = bool(printed[2])

    location = _HISTORY_LOCATION.match(text, end)
    surface = history["surface"]
    if location and not surface:
        surface = location[1]
        end = location.end()
    reference = " ".join(surface.casefold().split()) if surface else None
    if reference not in references:
        return False

    tail = re.match(r"[^.!?]*[.!?]?", text[end:])[0]
    if quoted_stop and _starts_sentence_after_label(text[end:].lstrip()):
        tail = ""
    if tail.endswith("?"):
        return False
    site = _HISTORY_SITE.match(tail) if surface else None
    _, description = marking["surface"].casefold().split(maxsplit=1)
    head = description.split()[-1]
    if reference == "the " + head and description != head:
        # Keep a sole surface as the antecedent of "the sign". With competing
        # signs, a site must identify the previously described one.
        context = marking.string[:marking.start()]
        qualifier = description[:-len(head)].strip()
        others = re.finditer(rf"\b(?:an?|the)\s+([\w'-]+)\s+{re.escape(head)}\b", context, re.I)
        if (re.search(rf"\b(?:two|both|several)\s+{re.escape(head)}s\b", context, re.I)
                or any(other[1].casefold() != qualifier for other in others)):
            if not site:
                return False
            binding = (rf"\b{re.escape(qualifier)}\s+(?:{re.escape(head)}|one)"
                       rf"(?:\s+(?:stood|was|lay))?\s+{re.escape(site['site'])}\b")
            if not re.search(binding, context, re.I):
                return False

    # Only a finite time clause owns its modal or negation. A final report
    # after a comma still qualifies the assertion of removal.
    adjunct = tail[site.end():] if site else tail
    timed = _HISTORY_TIME_CLAUSE.match(adjunct)
    qualification = tail
    if timed and _HISTORY_SUBJECT.match(adjunct, timed.end()):
        site_text = site[0] if site else ""
        trailing = re.split(r"[,;]", adjunct, maxsplit=1)
        qualification = site_text + (trailing[1] if len(trailing) == 2 else "")
    assertion = history[0] + qualification
    if (_UNASSERTED.search(assertion) or _NEGATION.search(assertion)
            or _FICTIONAL_FRAME.search(assertion) or _FICTIONAL_MARKING.search(assertion)):
        return False
    return bool(timed or _HISTORY_TIME.match(adjunct))


def _contrasts_same_inscription(following, marking, inscription):
    if not marking or marking.re is not _PRINTED_LABEL:
        return False
    first = _REAL_BLANK_SURFACE.match(following)
    if first:
        second_pattern = _RESTRICTED_PERCEPTION
    else:
        first = _RESTRICTED_PERCEPTION.match(following)
        second_pattern = _REAL_BLANK_SURFACE
    if not first:
        return False
    separator = _CONTRAST_SEPARATOR.match(following, first.end())
    if not separator:
        return False
    rest = following[separator.end():]
    second = second_pattern.match(rest)
    if not second:
        return False
    stop = re.match(r"\s*[.!]", rest[second.end():])
    if not stop:
        return False

    surface = " ".join(marking["surface"].casefold().split())
    named = {surface, "the " + surface.split(maxsplit=1)[1]}
    references = named | {"it"}
    if any(" ".join(m[1].casefold().split()) not in references for m in (first, second)):
        return False

    # A preceding sentence must locate its marking independently. After the
    # contrast, "those letters" already has an antecedent on the named surface.
    before = re.split(r"[.!?]", marking.string[:marking.start()])[-1].strip()
    before += marking.string[marking.start():marking.start("surface")].strip()
    after = rest[second.end() + stop.end():].lstrip()
    return not (_has_real_mark_history(before, named, marking=marking, inscription=inscription)
                or _has_real_mark_history(after, references | {None, "the " + surface.split()[-1]},
                                          marking=marking, inscription=inscription))


def _is_affirmative_title_clause(tail, *, action=None, label=False, marking=None, inscription=""):
    clause, *ending = re.split(r"([.!?]+)", tail, maxsplit=1)
    if ending:
        following = ending[1].lstrip()
        if ("?" in ending[0] or _REPORT_AFTER_STOP.match(following)
                or _NOMINAL_REPORT.match(following) or _IMAGINED_WORDS.match(following)
                or _RESTRICTED_MARK.match(following)):
            return False
        only = re.match(r"only\s+", following, re.I)
        start = only.end() if only else 0
        frame = _FICTIONAL_FRAME.match(following, start) or _REHEARSAL_FRAME.match(following, start)
        if ((frame and _FRAME_REFERENCE.match(following, frame.end()))
                or _contrasts_same_inscription(following, marking, inscription)):
            return False
    aside_clause = clause
    if action is not None:
        head = action[0].split()[-1]
        obj = clause[action.end():]
        role = _LABEL_COMPLEMENT.match(obj)
        if role and not _LABELED_OBJECT.fullmatch(" ".join([head, *role["before_role"].split()])):
            return False
        if head in {"caught", "catch"} and _CAUGHT_ON.match(obj):
            attachment = _ATTACHMENT_RESULT.match(obj)
            if not attachment:
                return False
            if attachment["participle_aside"] is not None:
                if _FICTIONAL_MARKING.search(attachment["participle_aside"]):
                    return False
                p_start, p_end = attachment.span("participle_aside")
                aside_clause = clause[:action.end() + p_start] + clause[action.end() + p_end:]
        if head in {"refer", "referred"} and ending and _REFERENCE_CORRECTION.match(ending[1].lstrip()):
            return False
        subordinate = _SUBORDINATE_MODAL.match(obj)
        if not subordinate and head in {"say", "said", "tell", "told"}:
            subordinate = _REPORTED_MODAL.match(obj)
        if subordinate:
            start, end = subordinate.span("modal")
            clause = clause[:action.end() + start] + clause[action.end() + end:]
    if _UNASSERTED.search(clause) or _FICTIONAL_FRAME.search(clause):
        return False
    if action is None and (_NEGATION.search(clause) or _FICTIONAL_MARKING.search(clause)):
        return False
    core, *asides = re.split(r"[,;:—(]", aside_clause)
    for aside in asides:
        aside = aside.strip().removesuffix(")").rstrip()
        if not (_is_physical_placement(aside) or _CORROBORATION.fullmatch(aside)):
            return False
    return not label or not core.strip() or _is_physical_placement(core.strip())


def _get_title_action_tail(text, start, quote_ranges):
    """Keep outer punctuation when the action has a quoted object."""
    parts = []
    for opener, closer in quote_ranges:
        if opener < start:
            continue
        narration = text[start:opener]
        if re.search(r"[.!?]", narration):
            break
        parts.extend((narration, "quoted words"))
        start = closer + 1
        if text[closer - 1] in ".!?" and text[start:].lstrip()[:1].isupper():
            parts.append(".")
            break
    parts.append(text[start:])
    return "".join(parts)


# Clause punctuation that can follow a clipped surname. Sealed plans pass the
# narrower set their planner used, so their layouts replay unchanged.
SEAM_PUNCTUATION = (*".,;:!?—…", "...")


def _get_clippable_destination(left):
    """-> (article, destination) when `left` ends where a cut can clip a destination, else None.

    `dashed past the Rev.` and `ran across the flooded.` can continue with a
    surname or a path noun. `ran to the door.` cannot. This is the half of
    `get_risky_destination_cut` that reads only the text before the cut.
    """
    tail = _DESTINATION_TAIL.search(left)
    if not tail:
        return None
    article, destination = tail.groups()
    if ((destination[0].isupper() and destination.lower() in DOTTED_TITLE_PREFIXES | {"rev"})
            or (article and destination in _PATH_CONDITIONS)):
        return article, destination
    return None


def get_risky_destination_cut(left, right, *, legacy_spelling=False, punctuation=SEAM_PUNCTUATION):
    """Return the phrase at a cut worth avoiding when the layout is still free."""
    tail = _get_clippable_destination(left)
    if not tail:
        return None
    pattern = r"([^\W\d_]+)" if legacy_spelling else r"([^\s.]+)"
    marks = re.escape("".join(punctuation))
    ending = rf"([{marks}])(?=\s|$)"
    attached = "".join(mark for mark in "—…" if mark in punctuation)
    if attached and not legacy_spelling:
        # A dash or ellipsis can touch the following word.
        pattern = rf"([^\s.{attached}]+)"
        ellipsis = r"\.{3}(?!\.)|" if "..." in punctuation else ""
        ending = rf"({ellipsis}[{attached}]|[{marks}](?=\s|$))"
    opener = re.match(pattern + ending, right)
    if not opener:
        return None
    word = opener[1]
    if not legacy_spelling:
        word = unicodedata.normalize('NFC', word)
        for part in re.split(f"[{re.escape(_NAME_JOINERS)}]", word):
            if not part or not part[0].isalpha() or not all(
                    c.isalpha() or unicodedata.category(c).startswith('M') for c in part):
                return None
    article, destination = tail
    if (destination[0].isupper() and destination.lower() in DOTTED_TITLE_PREFIXES | {"rev"}
            and word[0].isupper() and word not in _SENTENCE_STARTERS):
        return destination, word
    if opener[2] == "." and article and destination in _PATH_CONDITIONS and word in _PATH_NOUNS:
        return destination, word
    return None


def _get_attested_marking(prefix, label=""):
    if not label:
        frame = _EXPLICIT_NAME.search(prefix) or _PRINTED_LABEL.search(prefix)
    elif _PRINTED_ROLE.fullmatch(label):
        frame = _PRINTED_POST.search(prefix) or _PRINTED_LABEL.search(prefix)
    elif re.fullmatch(r"(?:escort|guard|deputy)(?: (?:assigned|reassigned))? to", label, re.I):
        frame = _PRINTED_POST.search(prefix)
    elif re.fullmatch(r"(?:(?:the|an?)\s+[\w'-]+\s+)?to", label, re.I):
        frame = _PRINTED_LABEL.search(prefix)
    else:
        return None
    if frame and not (_FICTIONAL_MARKING.search(frame[0]) or _UNASSERTED.search(frame[0])):
        return frame
    return None


def _has_attested_title(text, title, surname, *, mixed_siblings=True):
    """Require an independent use of this exact name before breaking receipt recovery."""
    text = unicodedata.normalize('NFC', text)
    # Normalize only the separators inside the name. An em dash is punctuation.
    separators = str.maketrans({"‐": "-", "‑": "-", "’": "'"})
    spelling = re.escape(surname.translate(separators)).replace(r"\-", "[-‐‑]").replace("'", "['’]")
    name = rf"\b(?:the\s+|an?\s+)?{re.escape(title)}\.\s+{spelling}(?!\w)"
    quote_ranges = None
    for match in re.finditer(name, text, re.I):
        suffix = text[match.end():]
        if suffix and (unicodedata.category(suffix[0]).startswith('M')
                       or (suffix[0] in _NAME_JOINERS and len(suffix) > 1 and suffix[1].isalpha())):
            continue
        if quote_ranges is None:
            quote_ranges = _paired_quote_ranges(text, 0, len(text))
            single = get_single_quoted_speech_spans(text, mixed_siblings=mixed_siblings)
            quote_ranges.extend((start, end) for start, _, _, end in single)
            quote_ranges.sort()
        enclosing = [(start, end) for start, end in quote_ranges
                     if start < match.start() and match.end() <= end]
        if not enclosing:
            prefix = text[:match.start()]
            marking = _get_attested_marking(prefix)
            if marking and _is_affirmative_title_clause(
                    suffix, label=True, marking=marking, inscription=match[0]):
                return True
            if (_QUOTED_ASSIGNMENT.search(prefix) and _PAST_NAME_DURATION.match(suffix)
                    and _is_affirmative_title_clause(suffix)):
                return True
            if (match[0].casefold().startswith(title.casefold())
                    and re.search(_STATEMENT_START + "$", prefix)):
                if _TITLE_IDENTITY.match(suffix) and _is_affirmative_title_clause(suffix):
                    return True
                action = _TITLE_ACTION.match(suffix)
                if action:
                    tail = _get_title_action_tail(text, match.end(), quote_ranges)
                    if _is_affirmative_title_clause(tail, action=action):
                        return True
            continue

        # A label inside reported speech has no independent narrative frame.
        if len(enclosing) != 1:
            continue
        opener, closer = enclosing[0]
        inside = text[match.end():closer]
        if inside not in ("", ".", "!"):
            continue
        after_quote = text[closer + 1:].lstrip()
        if inside and _starts_sentence_after_label(after_quote):
            after_quote = "." + after_quote
        label = text[opener + 1:match.start()].strip()
        prefix = text[:opener]
        marking = _get_attested_marking(prefix, label)
        if marking or (not label and _QUOTED_ASSIGNMENT.search(prefix)):
            if _is_affirmative_title_clause(
                    after_quote, label=True, marking=marking, inscription=text[opener + 1:closer]):
                return True
    return False


def is_attested_destination_cut(left, right, *, punctuation=SEAM_PUNCTUATION, evidence=None, mixed_siblings=True):
    """`evidence` returns the earlier text to search when it extends past `left`."""
    cut = get_risky_destination_cut(left, right, punctuation=punctuation)
    return bool(cut and (cut[0] in _PATH_CONDITIONS
                         or _has_attested_title(evidence() if evidence else left, *cut, mixed_siblings=mixed_siblings)))


# Every affirmative title reading needs a narrative marking/assignment or a
# sentence-initial title. Removing the terminal anchors also finds frames
# completed partway through a paragraph. A hit only requests the exact check.
_TITLE_FRAME_STARTS = tuple(re.compile(frame.pattern.removesuffix("$"), frame.flags)
                           for frame in (_EXPLICIT_NAME, _PRINTED_LABEL, _PRINTED_POST, _QUOTED_ASSIGNMENT))
_TITLE_AT_STATEMENT_START = re.compile(
    _STATEMENT_START + r"(?:" + "|".join(sorted(DOTTED_TITLE_PREFIXES | {"rev"})) + r")\.", re.I)


class ParagraphCutEvidence:
    """Reuse the current paragraph across sequential saved-cut checks."""
    def __init__(self, records):
        self.records = records
        self.start = 0
        self.ends = []
        self.text = ""

    def read_through(self, index):
        if not self.start <= index < self.start + len(self.ends):
            start = end = index
            while start and self._continues(start - 1):
                start -= 1
            while self._continues(end):
                end += 1
            parts = [record["text"] for record in self.records[start:end + 1]]
            text = " ".join(parts)
            paragraph = unicodedata.normalize("NFC", text)
            self.start = start
            self.ends = []
            size = -1
            for part in parts:
                size += len(part) + 1
                self.ends.append(size)
            self.text = (text if _TITLE_AT_STATEMENT_START.search(paragraph)
                         or any(frame.search(paragraph) for frame in _TITLE_FRAME_STARTS) else "")
        return self.text[:self.ends[index - self.start]]

    def _continues(self, index):
        return (index + 1 < len(self.records)
                and self.records[index].get('continues_paragraph_to_next') is True
                and self.records[index + 1].get('continues_paragraph_from_previous') is True)


def get_admitted_segment_cut(records, index, *, quoted_must_be_spoken,
                             unquoted_must_be_narrator, paragraph_evidence=None):
    """Refuse a strongly evidenced clipped destination in the same paragraph.

    The name can be attested anywhere earlier in that paragraph, so the
    verdict does not depend on which chunk the planner put the evidence in.
    """
    if not (quoted_must_be_spoken or unquoted_must_be_narrator) or index + 1 >= len(records):
        return None
    current, following = records[index:index + 2]
    if (current.get('continues_paragraph_to_next') is True
            and following.get('continues_paragraph_from_previous') is True):
        reader = paragraph_evidence or ParagraphCutEvidence(records)
        if is_attested_destination_cut(current['text'], following['text'], evidence=lambda: reader.read_through(index)):
            return {"code": "unresolved_source_cut",
                    "message": "The next chunk continues this destination. "
                               "Start a new run with a chunk size that keeps the phrase together."}
    return None


# Spoken rows drop every mark a PAIRED convention opens or closes with, so the
# saved-prefix comparison strips exactly those (#2730).
_CHECKPOINT_QUOTE_MARK = re.compile("[" + re.escape("".join(sorted(_PAIRED_QUOTE_CHARS))) + "]")
# A closer can end a spoken row right before the narrator's punctuation.
_CHECKPOINT_CLOSER_BEFORE_PUNCTUATION = re.compile(
    "[" + re.escape("".join(sorted(_PAIRED_CLOSERS))) + "](?=[.,!?;:])")


def get_checkpoint_source_words(text):
    return _CHECKPOINT_QUOTE_MARK.sub('', text).split()


def _get_spaced_checkpoint_words(text):
    return _CHECKPOINT_QUOTE_MARK.sub(' ', text).split()


def _iter_checkpoint_word_variants(source):
    """Yield (row words, source words) pairs a matching saved prefix may take."""
    yield get_checkpoint_source_words, get_checkpoint_source_words(source)
    yield get_checkpoint_source_words, get_checkpoint_source_words(
        _CHECKPOINT_CLOSER_BEFORE_PUNCTUATION.sub(' ', source))
    # A row cut at a mark with no space beside it, as in 「走れ」。, gains a word
    # boundary there. The rows and the source both take one at every mark (#2730).
    yield _get_spaced_checkpoint_words, _get_spaced_checkpoint_words(source)


def _get_system_checkpoint_end(rows, cursor, source, analysis):
    """Retry a mixed prefix with the same word and spacing rules as Step 1."""
    target = tokens(source)
    count = 0
    for pos in range(cursor, len(rows)):
        row = rows[pos]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return None
        count += len(tokens(row["text"]))
        if count >= len(target):
            prefix = rows[cursor:pos + 1]
            if (count == len(target) and any(is_model_system_row(r, True) for r in prefix)
                    and _get_model_system_mismatch(source, target, prefix, analysis) is None):
                return pos + 1
            break
    return None


def _get_ordinary_checkpoint_end(rows, cursor, source, *, system_analysis=None, check_labels=True):
    """Locate the existing exact-word boundary before a role-checked chunk."""
    end = _get_checkpoint_word_end(rows, cursor, source, system_analysis is not None)
    if end is None and system_analysis is not None:
        end = _get_system_checkpoint_end(rows, cursor, source, system_analysis)
    if (check_labels and end is not None
            and any(isinstance(row, dict) and row.get("source_label") for row in rows[cursor:end])):
        regions = (system_analysis or analyze_outer_quote_regions(source)).get("regions") or [
            {"type": "NARRATOR", "text": source}
        ]
        if _get_source_label_mismatch(rows[cursor:end], regions, model_system=system_analysis is not None)[0] is not None:
            return None
    return end


def _get_checkpoint_word_end(rows, cursor, source, model_system):
    if model_system:
        source = _fold_segment_text(source)
    for get_words, target in _iter_checkpoint_word_variants(source):
        consumed = 0
        for pos in range(cursor, len(rows)):
            if not isinstance(rows[pos], dict) or not isinstance(rows[pos].get("text"), str):
                return None
            text = rows[pos]["text"]
            words = get_words(_fold_segment_text(text) if model_system else text)
            if words != target[consumed:consumed + len(words)]:
                break
            consumed += len(words)
            if consumed == len(target):
                return pos + 1
    return None


def iter_chunk_quote_analyses(chunks, *, auto_quote_roles=True, mixed_siblings=True, bracket_roles=None,
                              initial_depth=0, initial_outer_opener=None, allow_open_end=False,
                              unverified_parent=False, previous_tail=""):
    """Carry quote evidence across admitted cuts and adaptive splits."""
    html = None
    if bracket_roles and bracket_roles.get("angle", "narration") != "narration":
        from bracket_html import get_html_lines
        html = get_html_lines(chunks)
    depth = initial_depth
    outer_opener = initial_outer_opener
    unverified = False
    for index, chunk in enumerate(chunks):
        context = dict(initial_depth=depth, initial_outer_opener=outer_opener,
                       allow_open_end=allow_open_end or index + 1 < len(chunks),
                       unverified_continuation=unverified_parent or unverified, mixed_siblings=mixed_siblings,
                       previous_tail=chunks[index - 1] if index else previous_tail,
                       next_head=chunks[index + 1] if index + 1 < len(chunks) else "")
        analysis = _analyze_chunk_quotes(chunk, context, auto_quote_roles, html[index] if html else None, bracket_roles)
        yield analysis
        depth = analysis["final_depth"]
        unverified = analysis.get("unverified_open_end", False)
        outer_opener = analysis.get("final_outer_opener")


def _analyze_chunk_quotes(chunk, context, auto_quote_roles, lines, bracket_roles):
    """Apply the same admitted cut and markup rules before and after a model reply."""
    context = dict(context)
    if context.get("previous_tail"):
        context["unmarked_start"] = bool(
            context["initial_depth"] and _DEFER_UNMARKED_QUOTE_PARAGRAPHS
            and not _is_quote_reopener(chunk.lstrip()[:1], context.get("initial_outer_opener"), QUOTE_MARKS))
    # Attribute delimiters are data. Preserve offsets and restore the
    # original spelling before any source, gate or checkpoint comparison.
    masked, restore = chunk, {}
    if lines and ('"' in chunk or "'" in chunk):
        from bracket_html import get_masked_attributes
        masked, restore = get_masked_attributes(chunk, lines)
    analysis = analyze_outer_quote_regions(masked, auto_quote_roles=auto_quote_roles, **context)
    if lines is not None and "<" in chunk:
        analysis["html_lines"] = lines
    if lines:
        from bracket_roles import get_html_hint_lines
        if restore:
            analysis["html_attributes"] = True
            analysis["regions"] = [{**r, "text": r["text"].translate(restore)} for r in analysis["regions"]]
        if not analysis["regions"] and not analysis.get("initial_depth") and not analysis.get("final_depth"):
            analysis["regions"] = [{"type": "NARRATOR", "text": chunk.strip()}]
        analysis["html_hints"] = get_html_hint_lines(chunk, analysis, bracket_roles)
        analysis["html_roles"] = bracket_roles
    return analysis


# What the worker records for a chunk its quote marks settled. Every other
# completed chunk went to the model, or to a hand recovery, and records
# something else. The worker returns these same labels
# (`three_pass_generate._decide_quote_regions`), so one definition names the set.
QUOTE_PRESEGMENTED = "quote_presegmented"
QUOTE_PRESEGMENTED_REPAIRED = "quote_presegmented_repaired"
QUOTE_PRESEGMENTED_CONTINUATION = "quote_presegmented_continuation"
QUOTE_FORCED = "quote_forced"
STEP1_QUOTE_MARK_RESOLUTIONS = frozenset({
    QUOTE_PRESEGMENTED, QUOTE_PRESEGMENTED_REPAIRED,
    QUOTE_PRESEGMENTED_CONTINUATION, QUOTE_FORCED,
})


def _is_resolution_consistent(resolution, expected_resolution):
    """True when a saved resolution agrees with the recomputed quote decision.

    `expected_resolution` is the label the quote marks settle this chunk with,
    or None when the model decides. Recovery only ever refuses on a
    disagreement: the label never picks a check, so editing it can make
    recovery stricter but never looser."""
    if not isinstance(resolution, str) or resolution == "fail":
        return False
    if expected_resolution is None:
        return resolution not in STEP1_QUOTE_MARK_RESOLUTIONS
    return resolution == expected_resolution


def _get_expected_resolutions(quote_resolutions, chunks_done):
    """-> one validated expected resolution per completed chunk, or None when no valid decision was given."""
    if (not isinstance(quote_resolutions, (list, tuple)) or len(quote_resolutions) < chunks_done
            or any(value is not None and (not isinstance(value, str)
                                           or value not in STEP1_QUOTE_MARK_RESOLUTIONS)
                   for value in quote_resolutions[:chunks_done])):
        return None
    return list(quote_resolutions[:chunks_done])


def _are_resolutions_consistent(resolutions, expected):
    """True when each saved resolution agrees with its expected quote decision.

    The gate path requires a complete list; a short, failed or disagreeing
    label refuses."""
    if not isinstance(resolutions, list) or len(resolutions) < len(expected):
        return False
    return all(_is_resolution_consistent(resolution, expected_resolution)
               for resolution, expected_resolution in zip(
                   resolutions[:len(expected)], expected, strict=True))


def is_segment_quality_accepted(quality, *, allow_near_miss=False):
    """Single acceptance decision for a Step-1 quality report across worker and recovery (Rule 15)."""
    if not isinstance(quality, dict):
        return False
    if quality.get("passed"):
        return True
    if allow_near_miss and is_segment_near_miss(quality):
        return True
    return False


def validate_segment_for_controls(
    source_text,
    entries,
    *,
    quote_analysis=None,
    auto_quote_roles=False,
    bracket_roles=None,
    model_system=False,
    quoted_must_be_spoken=True,
    unquoted_must_be_narrator=True,
    literal_source_preserving=False,
    source_cut=None,
):
    """Run Step 1's fidelity gate for explicit run controls (shared by worker and recovery, Rule 15).

    With the book's bracket choice set (#2808), the gate reads a view where a
    Speech paragraph's SPOKEN rows are narration, as the quote marks expect.
    """
    from bracket_roles import get_bracket_gate_rows, get_bracket_paragraphs

    gate_entries = entries
    if bracket_roles and isinstance(entries, list):
        if (bracket_roles.get("angle", "narration") != "narration" and "<" in source_text
                and "html_lines" not in (quote_analysis or {})
                and not (quote_analysis or {}).get("initial_depth")):
            quote_analysis = next(iter_chunk_quote_analyses(
                [source_text], auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles))
        elif quote_analysis is None:
            quote_analysis = analyze_outer_quote_regions(source_text, auto_quote_roles=auto_quote_roles)
        if model_system:
            quote_analysis = get_system_quote_analysis(
                source_text, entries, quote_analysis, auto_quote_roles=auto_quote_roles)
            views = get_system_mask_views(quote_analysis)
            if len(views) > 1:
                # Each smallest SYSTEM mask has its own bracket view (#3130).
                reports = [
                    validate_segment_for_controls(
                        source_text, entries, quote_analysis=view,
                        auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles,
                        model_system=model_system, quoted_must_be_spoken=quoted_must_be_spoken,
                        unquoted_must_be_narrator=unquoted_must_be_narrator,
                        literal_source_preserving=literal_source_preserving,
                        source_cut=source_cut)
                    for view in views
                ]
                return next((report for report in reports if not report["passed"]), reports[0])
        gate_entries = get_bracket_gate_rows(source_text, entries, get_bracket_paragraphs(
            source_text, quote_analysis, bracket_roles))
    quality = validate_segment_quality(
        source_text, gate_entries, quote_analysis=quote_analysis, auto_quote_roles=auto_quote_roles,
        model_system=model_system, quoted_must_be_spoken=quoted_must_be_spoken,
        unquoted_must_be_narrator=unquoted_must_be_narrator, source_cut=source_cut)
    if literal_source_preserving:
        from literal_fidelity import audit_literal_words
        literal = audit_literal_words(source_text, entries)
        quality["literal_source_fidelity"] = literal
        if not literal["passed"]:
            finding = {"code": "literal_source_word_mismatch",
                       "message": "Segmentation changed ordered source words.",
                       "details": literal}
            quality["findings"].append(finding)
            quality["rejection_evidence"] = [*quality.get("rejection_evidence", []),
                                             get_segment_finding_evidence(source_text, entries, finding)]
            quality["passed"] = False
    return quality


# Keep a run intact until its word position identifies the source turns.
# One ellipsis can itself contain spaced periods or several glyphs.
_REPLY_ELLIPSIS = re.compile(r"(?:[.．](?:\s*[.．])+|[…‥⋯]|[・･。｡]{3,})+")
_REPLY_PAUSE = re.compile(
    r"(?:[?!？！]{1,2}[\s—–―-]*|[—–―-]\s*)?(?P<dots>" + _REPLY_ELLIPSIS.pattern + r")(?:[\s—–-]*[?!？！]{1,2})?")
_SINGLE_PAUSE_DASH = re.compile(r"([—–-])\s*’")


def _get_pause_row_texts(rows, regions):
    # Count printed labels once, even when a save joins a name to the
    # first word. Only marks in the reply body can supply a pause.
    texts = [row["text"] if isinstance(row, dict) and isinstance(row.get("text"), str) else "" for row in rows]
    printed = [""] * len(rows)
    labels = {r["source_label"] for r in regions if r.get("source_label")}
    if labels:
        retained = {r["source_label"] + r["text"]: r for r in regions if r.get("source_label")}
        rewrite = _get_label_rewritten_source(rows, regions) is not None
        for i, row in enumerate(rows):
            if texts[i] in retained:
                region = retained[texts[i]]
                texts[i] = region["text"]
                printed[i] = region["source_label"]
            elif rewrite and isinstance(row, dict):
                label = row.get("source_label")
                if isinstance(label, str) and label in labels:
                    printed[i] = label

    return texts, _get_pause_word_counts(printed) if labels else [0] * len(rows)


def _get_pause_groups(match, window, tail, head):
    """Separate complete dot groups, keeping affixes on their original ends."""
    dots = match["dots"]
    groups = dots.split()
    if len(groups) < 2 or not all(set(group) <= {".", "．"} for group in groups):
        return [match.group()]
    # Two dots count as a group only when the source itself supplies that
    # spelling at this position. Four dots cannot stand for two “…” turns.
    if any(len(group) < 3 for group in groups):
        ordered = [body for body in (tail, *window, head) if body]
        if len(groups) != len(ordered) or any(
                len(group) < 2 or (len(group) == 2 and body.strip() != "..")
                for group, body in zip(groups, ordered, strict=True)):
            return [match.group()]
    groups[0] = match.string[match.start():match.start("dots")] + groups[0]
    groups[-1] += match.string[match.end("dots"):match.end()]
    return groups


_MARK_RUN = re.compile(r"[^\w\s]+(?:\s+[^\w\s]+)*")
_QUOTE_DELIMITERS = frozenset(QUOTE_MARKS) | _PAIRED_CLOSERS


def _get_compact_marks(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def _get_pause_word_counts(parts):
    """Tokenize a batch of independent gaps without joining words across gaps."""
    separator = "_"
    if any(separator in part for part in parts):
        # Even a printed underscore can be a word. Choose a token the
        # source cannot supply, after the gate's Unicode normalization.
        existing = set(tokens(" ".join(parts)))
        while separator in existing:
            separator += "_"
    counts = [0] if parts else []
    for word in tokens(f" {separator} ".join(parts)):
        if word == separator:
            counts.append(0)
        else:
            counts[-1] += 1
    return counts


def _get_pause_row_marks(texts, label_words, windows, heads, tails, adjacent, sequences):
    # Index literal runs once, including marks inside worded rows. Count
    # the gaps with the gate's tokenizer so CJK offsets stay in sync.
    offsets = [0]
    runs = defaultdict(list)
    marks = defaultdict(deque)
    gaps = []
    matches = []
    for index, text in enumerate(texts):
        pos = 0
        for run in _MARK_RUN.finditer(text):
            # Keep raw marks for the exact sequence. A silent character
            # or combining accent inside a word is not a word boundary.
            if (run.end() < len(text) and not text[run.end()].isspace()
                    and all(unicodedata.combining(c) for c in remove_silent_word_characters(run.group()))):
                continue
            gaps.append(text[pos:run.start()])
            matches.append((index, run))
            pos = run.end()
        gaps.append(text[pos:])
        matches.append((index, None))
    words = pos = 0
    early = set()
    partial = {}
    for (index, run), count in zip(matches, _get_pause_word_counts(gaps), strict=True):
        words += count
        if run is None:
            words += label_words[index]
            offsets.append(words)
            pos = 0
            continue
        offset = words + label_words[index]
        runs[offset].append((index, run.group()))
        text = run.string
        for match in _REPLY_PAUSE.finditer(text, run.start(), run.end()):
            gap = text[pos:match.start()]
            boundary = gap.rstrip().endswith((".", "．", "。", "!", "！", "?", "？"))
            # A terminal stop can be inside the matched run ("Wait. ...")
            # or its prefix ("Wait! …"). Keep the next mark's own suffix.
            stop = re.match(r"(?:[.．]\s+(?=[.．]{3})|[?!？！]{1,2}\s+)", match.group())
            if stop and gap and gap[-1].isalnum():
                separate = _REPLY_PAUSE.match(text, match.start() + stop.end())
                if separate:
                    boundary = True
                    match = separate
            groups = _get_pause_groups(match, windows.get(offset, ()), tails.get(offset), heads.get(offset))
            # A retained pair bounds this mark even inside a worded row.
            # The ordinary scanner leaves a trailing dash for the next turn.
            if gap.rstrip().endswith("‘") and (dash := _SINGLE_PAUSE_DASH.match(text, match.end())):
                groups[-1] += dash[1]
            for group in groups:
                marks[offset].append((index, group, boundary))
                boundary = False
            pos = match.end()
    for words, pieces in sequences.items():
        # Match the exact ordered source sequence first. Read each row's
        # literal marks at this word position, not its runs, so a dash or
        # stop at a run edge keeps its place. A row holds whole pieces.
        # Marks after the last pause's own belong to the next quote, and
        # the ordinary gate alone judges them (R40). An unmatched ellipsis
        # that could continue the pause's spelling keeps the full comparison.
        split, rest = deque(), deque(pieces)
        needed = max((i + 1 for i, (_, _, own) in enumerate(pieces) if own), default=0)
        for index, raw in runs[words]:
            literal, pos = " ".join(unicodedata.normalize("NFKC", raw).split()), 0
            while rest and pos < len(literal):
                piece, body, mine = rest[0]
                if literal[pos] == " ":
                    # A reply may add a space. It must keep the source's.
                    pos += 1
                    if piece == " ":
                        rest.popleft()
                    continue
                # A pause may also keep its own inner space (`— …`, #3320).
                forms = {piece, " ".join(unicodedata.normalize("NFKC", body).split())} if mine and body else {piece}
                spelled = "(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")"
                own = re.compile(spelled).match(literal, pos)
                # A single-curly pause may keep both of its own delimiters,
                # never just one of them.
                kept = mine == "‘" and re.compile("‘ ?" + spelled + " ?’").match(literal, pos)
                if mine == "‘" and not kept and (
                        literal[pos] == "‘" or own
                        and literal[own.end():].lstrip(" ").startswith("’")
                        and not (len(rest) > 1 and rest[1][0] == "’")):
                    partial.setdefault(words, index)
                    break
                if piece == " " or not (kept or own):
                    break
                rest.popleft()
                pos = (kept or own).end()
                if body:
                    split.append((index, body, False))
            if pos != len(literal):
                # Only a source mark after the pause can own a changed one.
                complete = needed < len(pieces) and len(pieces) - len(rest) >= needed
                break
            if rest and rest[0][0] == " ":
                # A row boundary also separates the two members.
                rest.popleft()
        else:
            complete = len(pieces) - len(rest) >= needed
        if complete and rest and needed:
            last = pieces[needed - 1][0]
            if any(body and text.startswith(last[-size:])
                   for text, body, _ in rest for size in range(1, len(last) + 1)):
                complete = False
            else:
                early.add(words)
        if complete and split:
            marks[words] = split
    for words, joins in adjacent.items():
        original = [body for body in (tails.get(words), *windows[words], heads.get(words)) if body]
        if len(original) != joins + 1 or len(marks[words]) >= len(original):
            continue
        # Removing adjacent delimiters may join any consecutive turns.
        # Consume the entire sequence once. A row boundary cannot cut a
        # source run, and a shorter spelling cannot prove a merged turn.
        split = deque()
        for index, mark, boundary in marks[words]:
            pos = 0
            while len(split) < len(original) and mark.startswith(original[len(split)], pos):
                body = original[len(split)]
                split.append((index, body, boundary))
                pos += len(body)
                boundary = False
            if pos != len(mark):
                break
        else:
            if len(split) == len(original):
                marks[words] = split
    return offsets, marks, early, partial


def _get_pause_word_roles(regions):
    """Index source word roles and the marks attached to worded speech."""
    roles = []
    heads, tails = {}, {}
    parts = [part for r in regions for part in (r.get("source_label") or "", r["text"])]
    sizes = iter(_get_pause_word_counts(parts))
    edges = []
    gaps = []
    for region in regions:
        roles.extend(["LABEL"] * next(sizes))
        start = len(roles)
        text = region["text"]
        roles.extend([region["type"]] * next(sizes))
        if region["type"] == "SPOKEN" and len(roles) > start:
            marks = list(_REPLY_PAUSE.finditer(text))
            if marks:
                gaps.extend((text[:marks[0].start()], text[marks[-1].end():]))
                edges.extend(((heads, start, marks[0]), (tails, len(roles), marks[-1])))
    for (side, offset, mark), count in zip(edges, _get_pause_word_counts(gaps) if gaps else (), strict=True):
        if not count:
            side[offset] = mark.group()
    narration = list(itertools.accumulate((role == "NARRATOR" for role in roles), initial=0))
    return narration, heads, tails


def _get_pause_windows(source, required, pos, heads):
    """Group ordered source marks by word offset. None denotes an optional mark.

    Also return the exact ordered source sequence at each offset.
    """
    windows = defaultdict(list)
    adjacent = Counter()
    spans = defaultdict(list)
    gaps = []
    first = pos
    for start, end in required:
        for match in _REPLY_ELLIPSIS.finditer(source, pos, start):
            gaps.append((source[pos:match.start()], None))
            pos = match.end()
        gaps.append((source[pos:max(0, start)], (start, end)))
        pos = end + 1
    words = index = 0
    for (_, span), count in zip(gaps, _get_pause_word_counts([gap for gap, _ in gaps]), strict=True):
        words += count
        if span is None:
            windows[words].append(None)
            continue
        start, end = span
        if start > 0 and source[start - 1] in _PAIRED_CLOSERS:
            adjacent[words] += 1
        # Count the far boundary too when the next turn starts with a
        # word-attached mark. Consecutive pauses count their join once.
        if (words in heads and end + 1 < len(source) and source[end + 1] in QUOTE_MARKS
                and (index + 1 == len(required) or required[index + 1][0] != end + 1)):
            adjacent[words] += 1
        body = source[start + 1:end]
        spans[words].append((start, end))
        windows[words].append(body)
        index += 1
    sequences = {}
    for words, found in spans.items():
        sequences[words] = _get_pause_sequence(source, found, first)
    return windows, adjacent, {words: pieces for words, pieces in sequences.items() if pieces}


def _get_pause_sequence(source, spans, first=0):
    """Label every source character at one word offset, in order.

    The sequence runs from the last word before the first pause to the first
    word after the last one. Quote delimiters are dropped and a space is
    kept as " ". Each piece is (compact marks, its mark or None, and the
    opening delimiter of the pause it belongs to, or False for any other
    piece). A consumed cut half before
    ``first`` is not part of it (R45).
    """
    lo, hi = max(0, spans[0][0]), min(len(source), spans[-1][1] + 1)
    while lo > first and not source[lo - 1].isalnum():
        lo -= 1
    while hi < len(source) and not source[hi].isalnum():
        hi += 1
    delimiters = {pos for span in spans for pos in span}
    own = {start for start, _ in spans}
    # Only a pair with both delimiters in this chunk can be half kept. The
    # cut check owns a trailing cut half, including its spelling (R48).
    cut = {start for start, end in spans if end >= len(source)}
    owners = {}
    for start, end in spans:
        owners.update(dict.fromkeys(range(start + 1, end), (start, source[start + 1:end])))
    # Any other ellipsis here is the worded turn's own mark or an optional
    # narration mark, as in the window.
    for match in _REPLY_ELLIPSIS.finditer(source, lo, hi):
        if not any(pos in owners for pos in range(*match.span())):
            owners.update(dict.fromkeys(range(*match.span()), (match.start(), match.group())))
    pieces, last = [], None
    for pos in range(lo, hi):
        char, owner = source[pos], owners.get(pos)
        if owner:
            # One piece per mark, so a row boundary cannot cut it.
            if owner == last:
                pieces[-1] = (pieces[-1][0] + char, owner[1], owner)
            else:
                pieces.append((char, owner[1], owner))
        elif char.isspace():
            if pieces and pieces[-1][0] != " ":
                pieces.append((" ", None, None))
        elif char not in _QUOTE_DELIMITERS and pos not in delimiters:
            pieces.append((char, None, None))
        last = owner
    while pieces and pieces[-1][0] == " ":
        pieces.pop()
    return [(_get_compact_marks(text) or text, name,
             bool(owner) and owner[0] in own and (owner[0] < 0 or owner[0] in cut or source[owner[0]]))
            for text, name, owner in pieces]


def _get_source_label_mismatch(rows, regions, *, model_system=False):
    """Return (mismatch_index, normalized_rows) for rows carrying `source_label` (#3367).

    Accepts a `source_label` only when the source `regions` carry a matching
    printed label at the same word offset (or as a continuation of an already
    matched labeled SYSTEM region). Returns `(None, rows)` when valid.
    """
    if not any(isinstance(row, dict) and row.get("source_label") for row in rows):
        return None, rows
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return index, rows

    from three_pass_generate import get_deterministic_named_entry
    from utils import is_nonverbal_text

    region_counts = _get_pause_word_counts([region["text"] for region in regions])
    labels_by_offset = {}
    offset = 0
    for region, count in zip(regions, region_counts, strict=True):
        if region.get("source_label"):
            labels_by_offset.setdefault(offset, []).append((offset + count, region))
        offset += count

    row_counts = _get_pause_word_counts([row["text"] for row in rows])
    normalized = list(rows)
    active_region = None
    row_offset = 0
    for index, (row, count) in enumerate(zip(rows, row_counts, strict=True)):
        label = row.get("source_label")
        if label:
            if not isinstance(label, str):
                return index, rows
            bucket = labels_by_offset.get(row_offset)
            if bucket:
                pick = 0
                if count == 0 and len(bucket) > 1:
                    for bi, (_, cand) in enumerate(bucket):
                        if cand["text"] == row["text"]:
                            pick = bi
                            break
                reg_end, region = bucket.pop(pick)
                active_region = (reg_end, region)
            elif (active_region is not None and is_model_system_row(row, model_system)
                  and row_offset < active_region[0]):
                region = active_region[1]
            else:
                return index, rows
            printed = region["source_label"]
            if label != printed:
                if not label.replace(":", "").replace("：", "").strip():
                    return index, rows
                # Compare both cues on the same printed speech. Nonverbal
                # attribution ignores the cue, so it cannot prove a match.
                text = region["text"]
                if (is_nonverbal_text(text)
                        or get_deterministic_named_entry(dict(text=text, source_label=label))
                        != get_deterministic_named_entry(dict(text=text, source_label=printed))):
                    return index, rows
                # Count the printed words without rewriting the saved row.
                normalized[index] = dict(row, source_label=printed)
        else:
            active_region = None
        row_offset += count
    return None, normalized


def _get_pause_mismatch(source, rows, pauses, model_system, regions):
    """Consume each reply mark once, in source order at its word position."""
    def folded(text):
        compact = "".join(_fold_segment_text(text).split())
        return _REPLY_ELLIPSIS.sub("…", unicodedata.normalize("NFKC", compact))

    def spoken(row):
        return row.get("type") == "SPOKEN" or is_model_system_row(row, model_system)

    def punctuation(text):
        return set(unicodedata.normalize("NFKC", text)) & {"?", "!"}

    cut = pauses[0][0] < 0 or pauses[-1][1] == len(source)
    if cut:
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                return index
    label_mismatch, rows = _get_source_label_mismatch(rows, regions, model_system=model_system)
    if label_mismatch is not None:
        return label_mismatch
    texts, label_words = _get_pause_row_texts(rows, regions)
    # A cut fixes the literal prefix or suffix. Keep its ellipsis in the
    # ordered walk, so it cannot double as a neighbour's mark. Consume
    # punctuation-only halves here, before inspecting the row's other marks.
    required = []
    first = 0
    for start, end, _ in pauses:
        if start >= 0 and end < len(source):
            required.append((start, end))
            continue
        leading = start < 0
        index = 0 if leading else len(rows) - 1
        if not rows or not isinstance(rows[index], dict) or not spoken(rows[index]):
            return max(index, 0)
        text = remove_silent_word_characters(texts[index]).strip()
        half = folded(source[start + 1:end])
        normalized = _REPLY_ELLIPSIS.sub("…", text)
        part = normalized[:len(half)] if leading else normalized[-len(half):]
        size = len(half)
        if folded(part) != half:
            # A cut inside `…...?` or `— ...` (#3320) leaves a half that
            # folds only as a whole (`….`, `— .`). Take the longest edge
            # of the row with the same folded spelling. Folding drops spaces,
            # so edges that fold alike differ only by spaces beside the half.
            # The longest also takes those spaces, which lets a retained
            # delimiter after them be removed below.
            size = next((k for k in range(len(text), 0, -1)
                         if folded(text[:k] if leading else text[-k:]) == half), 0)
            if not size:
                return index
        literal = source[max(0, start):end + 1].strip()
        if (text.startswith(literal) if leading else text.endswith(literal)):
            # A retained delimiter bounds this half even inside a joined
            # row. Consume its exact spelling, including any partial dots.
            texts[index] = text[len(literal):] if leading else text[:-len(literal)]
            if leading:
                first = end + 1
        elif "…" in half:
            required.append((start, end))
        else:
            texts[index] = text[size:] if leading else text[:-size]
            # A retained cut delimiter belongs to this half. Leave the
            # entire adjacent pair for the literal comparison below.
            if leading:
                texts[index] = texts[index].removeprefix(source[end])
                first = end + 1
            else:
                texts[index] = texts[index].removesuffix(source[start])
    if not required:
        return None

    narration, heads, tails = _get_pause_word_roles(regions)
    windows, adjacent, sequences = _get_pause_windows(source, required, first, heads)
    offsets, marks, early, partial = _get_pause_row_marks(texts, label_words, windows, heads, tails, adjacent, sequences)
    positions = iter(required)
    compact_rows = {}
    cursor = int(first and not texts[0].strip())
    for words, window in windows.items():
        if not any(window):
            continue
        if words in partial:
            return partial[words]
        candidates = marks[words]
        count = len(window) - window.count(None)
        # A neighbour's ellipsis is a separate source mark beside the
        # pauses. Without one, the attached mark is a pause's own (R45).
        # A reply that matched only through the pauses has none after them.
        pieces = sequences.get(words)
        if pieces:
            own = [i for i, (_, _, mine) in enumerate(pieces) if mine]
            beside = (any(body and not mine for _, body, mine in pieces[:own[0]]),
                      words not in early and any(body and not mine for _, body, mine in pieces[own[-1] + 1:]))
        else:
            beside = (True, True)
        # Reserve a neighbouring quote's own ellipsis. If a single mark
        # could still be part of that worded row, it cannot prove a pause.
        for before, attached in ((True, tails.get(words)), (False, heads.get(words))):
            if not attached or not candidates or not beside[not before]:
                continue
            if before and window[0] is None:
                window = window[1:]
            index, mark, boundary = candidates[0 if before else -1]
            if before and boundary:
                continue
            same_row = offsets[index] < words if before else offsets[index + 1] > words
            expected, actual = punctuation(attached), punctuation(mark)
            # Changing ? to ! cannot detach a tail from its words. Only
            # a boundary above or another mark can prove the next pause.
            reserved = same_row and (before or len(candidates) > count)
            if not reserved and expected and actual and expected.isdisjoint(actual):
                continue
            if spoken(rows[index]) and (same_row or len(candidates) > count):
                if before:
                    candidates.popleft()
                    cursor = index + 1
                else:
                    candidates.pop()

        for body in window:
            if body is None:
                # Optional narration can disappear. It cannot spend the
                # next speaker's mark or a previous pause a second time.
                if candidates and not spoken(rows[candidates[0][0]]):
                    index, _, _ = candidates.popleft()
                    cursor = index + 1
                continue
            if not candidates:
                index = max(cursor, bisect.bisect_left(offsets, words))
                if index < len(offsets) and offsets[index] > words:
                    index -= 1
                return max(0, min(len(rows) - 1, index))
            index, mark, _ = candidates.popleft()
            if not spoken(rows[index]):
                return index
            # Windows contain the required spans in source order, with
            # optional narration interleaved. Keep the single turn exact
            # even when a neighbour used the ordinary punctuation rules.
            left, right = next(positions)
            if 0 <= left and right < len(source) and source[left] == "‘":
                if offsets[index] == offsets[index + 1]:
                    # A retained pair bounds its entire body, including a
                    # trailing dash the mark regex leaves for the next turn.
                    if index not in compact_rows:
                        compact_rows[index] = _get_compact_marks(texts[index])
                    literal = compact_rows[index]
                    if literal == _get_compact_marks(source[left:right + 1]):
                        mark = body
                    elif count == 1:
                        mark = literal
                if _get_compact_marks(mark) != _get_compact_marks(body):
                    return index
            # A later quote with the same words cannot license this row.
            # Words after the pause belong to the next turn, which the
            # ordinary gate judges (R40).
            if rows[index].get("type") == "SPOKEN":
                start = offsets[index]
                if words > start and (words >= len(narration) or narration[words] != narration[start]):
                    return index
            cursor = index + 1
            expected, actual = punctuation(body), punctuation(mark)
            if expected and actual and expected.isdisjoint(actual):
                return index
            # A set cannot distinguish …！？ from ！？… at a cut.
            if cut and expected and actual and folded(body) != folded(mark):
                return index
            if expected - actual:
                for adjacent in (index - 1, index + 1):
                    if 0 <= adjacent < len(rows) and not spoken(rows[adjacent]):
                        other = folded(texts[adjacent])
                        if other and set(other) <= expected:
                            return adjacent
        if words != next(reversed(windows)) and window[-1] is not None and candidates:
            for extra, _, _ in candidates:
                if not spoken(rows[extra]) and not tokens(texts[extra]):
                    return extra
    return None


def _get_spoken_cut_end(rows, cursor, chunk, pauses, model_system):
    """Only speech may omit a curly single delimiter at a cut."""
    edges = []
    if pauses[0][0] < 0 and chunk[pauses[0][1]] == "’":
        edges.append((pauses[0][1], 0))
    if pauses[-1][1] == len(chunk) and chunk[pauses[-1][0]] == "‘":
        edges.append((pauses[-1][0], -1))
    # A middle chunk can retain either delimiter independently.
    for size in range(1, len(edges) + 1):
        for omitted in itertools.combinations(edges, size):
            variant = chunk
            for pos, _ in omitted:
                variant = variant[:pos] + " " + variant[pos + 1:]
            end = _get_checkpoint_word_end(rows, cursor, variant, model_system)
            if end is not None:
                saved = rows[cursor:end]
                if all(saved[index].get("type") == "SPOKEN" for _, index in omitted):
                    return end
    return None


def _matches_pause_route(rows, chunk, analysis, model_system):
    """Keep exact text when a pause alone displaced presegmentation (R23/R26)."""
    if model_system or not (analysis.get("auto_quote_pause_unverified") or (
            analysis.get("auto_quote_spans") and not analysis.get("auto_quote_literal_cut"))):
        return True
    from three_pass_generate import quote_regions_decision

    pauses = analysis["auto_quote_pauses"]
    original = _get_original_analysis(analysis)
    regions, resolution = quote_regions_decision("auto", chunk, original)
    if resolution is None:
        return True
    # The pause alone routed these literal rows to a model. Preserve
    # their printed cues and punctuation. The ordinary gate has already
    # checked the placement of nested quotation marks (#3305).
    delimiters = {pos for left, right, _ in pauses for pos in (left, right)
                  if 0 <= pos < len(chunk) and chunk[pos] in "‘’"}

    def inside(pos):
        return any(left < pos < right for left, right, _ in pauses)

    def parts(entries, *, literal=False):
        pos = 0
        for number, row in enumerate(entries):
            if row.get("source_label"):
                yield ("label", row["source_label"]), False, False, False, number
            text = row["text"]
            start = chunk.find(text, pos) if literal else -1
            # A stop after a word, directly or through other stops, ends
            # that word's sentence (R50). A closing stop may be spaced.
            end, after = 0, False
            for match in _AUTO_WORDS.finditer(text):
                token = match[0]
                adjacent = match.start() == end
                end = match.end()
                if _CHECKPOINT_QUOTE_MARK.fullmatch(token):
                    continue
                at = start + match.start()
                optional = start >= 0 and at in delimiters
                pause = start >= 0 and not token[0].isalnum() and inside(at)
                stop = after and (adjacent or unicodedata.normalize("NFKC", token) in ".,!?;:…。、") and not (
                    token[0].isalnum() or pause)
                after = token[0].isalnum() or stop
                yield token, optional, pause, stop, number
            if start >= 0:
                pos = start + len(text)

    reply = ((part, number) for part, _, _, _, number in parts(rows))
    current, row = next(reply, (None, None))
    previous = None
    expected = ""
    for part, optional, pause, stop, _ in itertools.chain(
            parts(regions, literal=True), ((None, False, False, False, None),)):
        if pause:
            expected += _get_compact_marks(part)
            continue
        if expected:
            # The pause itself was verified with the cut check's spelling
            # equivalence (R49). Neighbour text, stops and cues stay exact.
            spelled = ""
            while isinstance(current, str) and expected.startswith(spelled + _get_compact_marks(current)):
                spelled += _get_compact_marks(current)
                current, row = next(reply, (None, None))
                if spelled == expected:
                    break
            if spelled != expected:
                return False
            expected = ""
        if part is None:
            break
        if current == part:
            # The neighbour's stop stays in its last word's reply row.
            # The pause may share that row or follow in its own (R50).
            if stop and row != previous:
                return False
            previous = row
            current, row = next(reply, (None, None))
        elif not optional:
            return False
    return current is None


def _get_pause_checkpoint_end(rows, cursor, chunk, analysis, model_system):
    """The ordinary exact check failed. Try only a verified pause spelling."""
    pauses = analysis["auto_quote_pauses"]
    spans, freed = _get_auto_quote_gate_spans(analysis.get("system_masked_source", chunk), analysis, True)
    end = None
    if spans:
        # The literal cut must pass the existing positional check as well.
        end, _ = _walk_auto_quote_rows(
            chunk, rows, spans, cursor, analysis.get("auto_quote_continuations", ()),
            model_system=model_system, freed_speech=freed,
            hidden=_get_system_hidden_marks(chunk, analysis.get("system_masked_source", chunk)))
        if end is None and analysis.get("auto_quote_literal_cut"):
            return None
    if end is None and not analysis.get("auto_quote_literal_cut"):
        end = _get_spoken_cut_end(rows, cursor, chunk, pauses, model_system)
        if end is not None:
            # Omitting a single delimiter is a new admission. Check the
            # neighbouring words with the same role gate as live replies.
            findings, _ = _quote_region_findings(chunk, rows[cursor:end], analysis, model_system=model_system)
            if findings:
                return None
    if end is None:
        if pauses[0][0] < 0 or pauses[-1][1] == len(chunk):
            return None
        # A nested literal split can drop inner marks without adding a space.
        regions = analysis["regions"]
        saved = rows[cursor:cursor + len(regions)]
        if not regions or len(saved) != len(regions) or any(
                not isinstance(row, dict) or (row.get("type"), row.get("text")) != (region["type"], region["text"])
                or row.get("source_label") != region.get("source_label")
                for row, region in zip(saved, regions, strict=True)):
            return None
        end = cursor + len(regions)
    return end


def _get_checkpoint_regions(chunk, analysis, segmentation):
    if segmentation == "lexical":
        analysis = classify_lexical_quote_regions(chunk, analysis)
    regions = analysis["regions"] or [
        {"type": "SPOKEN" if analysis.get("initial_depth") else "NARRATOR", "text": chunk}]
    if analysis.get("final_depth") and len(regions) == 1 and chunk[:1] in _PAIR_OPENERS:
        return [dict(regions[0], cut_opener=chunk[0])]
    return regions


def _row_matches_slice_role(row, slice_roles):
    required = set(slice_roles) - {None}
    if len(required) != 1:
        return True
    return row.get("type") == next(iter(required))


def _get_range_checkpoint_regions(chunks, analyses):
    if not any(a.get("checkpoint_regions") for a in analyses):
        return None
    regions = []
    for chunk, analysis in zip(chunks, analyses, strict=True):
        chunk_regions = analysis.get("checkpoint_regions")
        if chunk_regions:
            regions.extend(chunk_regions)
        else:
            # A model chunk can drop delimiters without binding any role.
            regions.append({"type": None, "text": chunk})
    return regions


def _are_legacy_region_roles_matching(rows, source, regions, model_system):
    """Check each saved row's role after legacy word matching accepted the text."""
    def compact(text):
        if model_system:
            text = _fold_segment_text(text)
        return "".join(_CHECKPOINT_QUOTE_MARK.sub("", text).split())

    target = compact(source)
    roles = [None] * len(target)
    cut_openers = {}
    pos = 0
    for region in regions:
        label = region.get("source_label")
        if label:
            label_part = compact(label)
            if target.startswith(label_part, pos):
                pos += len(label_part)
        part = compact(region["text"])
        found = target.find(part, pos)
        if found < 0:
            return False
        roles[found:found + len(part)] = [region["type"]] * len(part)
        if region.get("cut_opener"):
            cut_openers[found, found + len(part)] = region["cut_opener"]
        pos = found + len(part)

    offset = 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return False
        saved = compact(row["text"])
        end = offset + len(saved)
        if target[offset:end] != saved:
            return False
        # #3320 allowed narration for a cut that kept its opener or a
        # single punctuation mark that kept its quotation marks.
        opener = cut_openers.get((offset, end))
        if row.get("type") == "NARRATOR" and opener:
            if not row["text"].lstrip().startswith(opener):
                return False
        elif not (len(saved) == 1 and unicodedata.category(saved).startswith("P")
                  and row.get("type") == "NARRATOR" and _CHECKPOINT_QUOTE_MARK.search(row["text"])):
            if not _row_matches_slice_role(row, roles[offset:end]):
                return False
        offset = end
    return offset == len(target)


def _get_region_checkpoint_match(rows, cursor, regions):
    """Compare the split before the legacy word check loses quote boundaries.

    A row may span successive chunks or split at a bracket paragraph. Compare
    each word in order. A retained delimiter or a row joining different roles
    is not the marks' split. Leave that spelling to the existing legacy gate.
    """
    words, roles = [], []
    for region in regions:
        parts = (get_checkpoint_source_words(region["text"]) if region["type"] is None
                 else region["text"].split())
        words.extend(parts)
        roles.extend([region["type"]] * len(parts))
    offset = 0
    matches = True
    for pos in range(cursor, len(rows)):
        row = rows[pos]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            break
        saved = (get_checkpoint_source_words(row["text"]) if offset < len(roles) and roles[offset] is None
                 else row["text"].split())
        end = offset + len(saved)
        if not saved or saved != words[offset:end]:
            break
        if not _row_matches_slice_role(row, roles[offset:end]):
            matches = False
        if end == len(words):
            return pos + 1, matches
        offset = end
    return None, False


def _get_exact_chunk_end(rows, cursor, chunk, analysis, *, auto_quote_roles=False, model_system=False,
                         segmentation=None):
    regions = None
    region_matched = False
    if segmentation and not analysis.get("auto_quote_spans"):
        regions = _get_checkpoint_regions(chunk, analysis, segmentation)
        end, matches = _get_region_checkpoint_match(rows, cursor, regions)
        if end is not None:
            if not matches:
                return None
            region_matched = True
            if not analysis.get("auto_quote_original"):
                return end if _get_source_label_mismatch(rows[cursor:end], regions)[0] is None else None
    end = _get_legacy_exact_chunk_end(rows, cursor, chunk, analysis, auto_quote_roles, model_system)
    if (end is not None and regions is not None and not region_matched
            and not _are_legacy_region_roles_matching(rows[cursor:end], chunk, regions, model_system)):
        return None
    return end


def _get_legacy_exact_chunk_end(rows, cursor, chunk, analysis, auto_quote_roles, model_system):
    options = dict(auto_quote_roles=auto_quote_roles, model_system=model_system)
    if model_system and auto_quote_roles is True:
        analysis = get_system_quote_analysis(chunk, rows, analysis, auto_quote_roles=True, first=cursor)
    original = _get_original_analysis(analysis) if auto_quote_roles is True else analysis
    end = _get_original_chunk_end(rows, cursor, chunk, original, **options)
    if original is analysis:
        return end
    pauses = analysis.get("auto_quote_pauses")
    if not pauses:
        # Only the pause roles or cut edges changed in this partition.
        return _get_original_chunk_end(rows, cursor, chunk, analysis, **options)
    if end is None:
        end = _get_pause_checkpoint_end(rows, cursor, chunk, analysis, model_system)
        if end is None:
            return None
    if _get_pause_mismatch(chunk, rows[cursor:end], pauses, model_system, analysis["regions"]) is not None:
        return None
    return end


def _get_original_chunk_end(rows, cursor, chunk, analysis, *, auto_quote_roles=False, model_system=False):
    """Locate the exact end row index for one deterministically matched chunk."""
    if model_system:
        analysis = get_system_quote_analysis(
            chunk, rows, analysis, auto_quote_roles=auto_quote_roles, first=cursor)
    spans, freed = (_get_auto_quote_gate_spans(analysis.get("system_masked_source", chunk), analysis, auto_quote_roles)
                    if auto_quote_roles or model_system else (None, ()))
    if spans:
        end, _ = _walk_auto_quote_rows(
            chunk, rows, spans, cursor, analysis.get("auto_quote_continuations", ()),
            model_system=model_system, freed_speech=freed,
            hidden=_get_system_hidden_marks(chunk, analysis.get("system_masked_source", chunk)))
        if end is not None:
            return end
        if not analysis.get("auto_quote_strict_unbalanced"):
            return None
    return _get_ordinary_checkpoint_end(
        rows, cursor, chunk, system_analysis=analysis if model_system else None)


def _get_saved_range_end(rows, cursor, source, final, *, check_labels=True):
    if not final:
        return _get_ordinary_checkpoint_end(rows, cursor, source, check_labels=check_labels)
    saved = " ".join(row.get("text", "") for row in rows[cursor:] if isinstance(row, dict))
    if any(words(saved) == target for words, target in _iter_checkpoint_word_variants(source)):
        return len(rows)
    return None


def _check_ordinary_range_labels(rows, cursor, end, chunks, analyses):
    """Validate `source_label` rows in `rows[cursor:end]` against per-chunk `analyses` (#3367)."""
    if end is None or not any(isinstance(row, dict) and row.get("source_label") for row in rows[cursor:end]):
        return end
    chunk_analyses = analyses if analyses else [analyze_outer_quote_regions(chunk) for chunk in chunks]
    chunk_regions = [
        region
        for chunk, analysis in zip(chunks, chunk_analyses, strict=True)
        for region in (analysis["regions"] or [{"type": "NARRATOR", "text": chunk}])
    ]
    if _get_source_label_mismatch(rows[cursor:end], chunk_regions)[0] is not None:
        return None
    return end


def _check_legacy_range(rows, cursor, end, chunks, analyses):
    end = _check_ordinary_range_labels(rows, cursor, end, chunks, analyses)
    if end is None:
        return None
    regions = _get_range_checkpoint_regions(chunks, analyses)
    if regions is not None and not _are_legacy_region_roles_matching(
            rows[cursor:end], " ".join(chunks), regions, False):
        return None
    return end


def _get_ordinary_range_end(rows, cursor, chunks, analyses, *, final=False):
    """Check complete pauses at their positions in the ordinary word comparison."""
    source = " ".join(chunks)
    regions = _get_range_checkpoint_regions(chunks, analyses)
    region_matched = False
    if regions is not None:
        split_end, matches = _get_region_checkpoint_match(rows, cursor, regions)
        if split_end is not None:
            if not matches or (final and split_end != len(rows)):
                return None
            region_matched = True
            if not any(a.get("auto_quote_pauses") for a in analyses):
                return _check_ordinary_range_labels(rows, cursor, split_end, chunks, analyses)
    saved_end = _get_saved_range_end(rows, cursor, source, final, check_labels=False)
    end = (_check_ordinary_range_labels(rows, cursor, saved_end, chunks, analyses) if region_matched
           else _check_legacy_range(rows, cursor, saved_end, chunks, analyses))
    if not any(a.get("auto_quote_pauses") for a in analyses):
        return end
    if end is None:
        # A stripped pause may need the positional reader. Retry on the
        # original rows, keeping every intervening ordinary range intact.
        start = 0
        for index, analysis in enumerate(analyses):
            if not analysis.get("auto_quote_pauses"):
                continue
            if start < index:
                next_cursor = _get_ordinary_checkpoint_end(
                    rows, cursor, " ".join(chunks[start:index]), check_labels=False
                )
                cursor = _check_legacy_range(
                    rows, cursor, next_cursor, chunks[start:index], analyses[start:index]
                )
                if cursor is None:
                    return None
            next_cursor = _get_exact_chunk_end(rows, cursor, chunks[index], analysis, auto_quote_roles=True)
            cursor = _check_legacy_range(rows, cursor, next_cursor, [chunks[index]], [analysis])
            if cursor is None:
                return None
            start = index + 1
        if start == len(chunks) and not final:
            return cursor
        tail_end = _get_saved_range_end(rows, cursor, " ".join(chunks[start:]), final, check_labels=False)
        return _check_legacy_range(rows, cursor, tail_end, chunks[start:], analyses[start:])

    pauses = []
    regions = []
    offset = 0
    for chunk, analysis in zip(chunks, analyses, strict=True):
        pauses.extend((offset + a, offset + b, role) for a, b, role in analysis.get("auto_quote_pauses", ()))
        regions.extend(analysis["regions"] or [{"type": "NARRATOR", "text": chunk}])
        offset += len(chunk) + 1
    if _get_pause_mismatch(source, rows[cursor:end], pauses, False, regions) is not None:
        return None
    return end


def _get_split_checkpoint_rows(rows, cursor, source):
    """Split one joined row where the source's words end (R51).

    A spanless chunk was compared as words across row boundaries. Its last
    word may end inside a row that the next chunk continues. Return a copy
    of the rows with that row split at the space, so each cut pause half
    is checked in its own chunk's rows."""
    for get_words, target in _iter_checkpoint_word_variants(source):
        consumed = 0
        for pos in range(cursor, len(rows)):
            if not isinstance(rows[pos], dict) or not isinstance(rows[pos].get("text"), str):
                return None
            text = rows[pos]["text"]
            words = get_words(text)
            need = target[consumed:]
            if words == need[:len(words)]:
                consumed += len(words)
                if consumed == len(target):
                    break
                continue
            if words[:len(need)] != need:
                break
            for space in re.finditer(r"\s+", text):
                if get_words(text[:space.start()]) == need:
                    split = list(rows)
                    split[pos:pos + 1] = [dict(rows[pos], text=text[:space.start()]),
                                          dict(rows[pos], text=text[space.end():])]
                    return split
            break
    return None


def _matches_exact_completed_prefix(segmented, admitted_chunks, chunks_done, *, auto_quote_roles=False,
                                    bracket_roles=None, model_system=False, expected=None, segmentation="auto"):
    cursor = 0
    ordinary_start = 0
    ordinary = []
    if auto_quote_roles or model_system or expected is None or any(expected):
        analyses = iter_chunk_quote_analyses(admitted_chunks, auto_quote_roles=auto_quote_roles,
                                             bracket_roles=bracket_roles)
        for index, (chunk, analysis) in enumerate(zip(admitted_chunks[:chunks_done], analyses)):
            start = cursor
            settled = expected is not None and expected[index] is not None
            if model_system and not settled:
                # A literal opener may hide every Auto span in the original
                # reading. Locate the saved rows before asking for spans.
                analysis = get_system_quote_analysis(
                    chunk, segmented, analysis, auto_quote_roles=auto_quote_roles, first=start)
            spans, freed = _get_auto_quote_gate_spans(
                analysis.get("system_masked_source", chunk), analysis, auto_quote_roles)
            pause_reading = auto_quote_roles is True and "auto_quote_original" in analysis
            if not model_system or settled:
                # A complete pause adds a role check, not a chunk boundary.
                # Cut halves still need the edges of their own chunks.
                pauses = analysis.get("auto_quote_pauses") if pause_reading else None
                if (not spans and not pause_reading) or (
                        pauses and pauses[0][0] >= 0 and pauses[-1][1] < len(chunk)
                        and not _get_original_analysis(analysis).get("auto_quote_spans")):
                    if settled:
                        regions = _get_checkpoint_regions(chunk, analysis, segmentation)
                        analysis = dict(analysis, checkpoint_regions=regions)
                    elif expected is None and not pause_reading and auto_quote_roles in (False, True):
                        regions = analysis["regions"]
                        if not regions and not auto_quote_roles and "‘" in chunk:
                            regions = split_outer_quote_regions(chunk)
                        if len(regions) > 1 and not analysis.get("auto_quote_unverified"):
                            analysis = dict(analysis, checkpoint_regions=regions)
                    ordinary.append(analysis)
                    continue
            # Main compared a spanless chunk as words across its edges, so an
            # older save may join rows there. Split such a row at the edge and
            # check each pause half in its own chunk's rows (R51).
            pauses = analysis.get("auto_quote_pauses") if pause_reading and not model_system else None
            spanless = bool(pauses) and not _get_original_analysis(analysis).get("auto_quote_spans")
            if not model_system and ordinary_start < index:
                start = _get_ordinary_range_end(segmented, cursor, admitted_chunks[ordinary_start:index], ordinary)
                if start is None and spanless:
                    split = _get_split_checkpoint_rows(
                        segmented, cursor, " ".join(admitted_chunks[ordinary_start:index]))
                    if split is not None:
                        segmented = split
                        start = _get_ordinary_range_end(
                            segmented, cursor, admitted_chunks[ordinary_start:index], ordinary)
                if start is None:
                    return False
            end = None
            if pause_reading:
                end = _get_exact_chunk_end(segmented, start, chunk, analysis,
                                           auto_quote_roles=True, model_system=model_system)
                if end is None and spanless:
                    split = _get_split_checkpoint_rows(segmented, start, chunk)
                    if split is not None:
                        segmented = split
                        end = _get_exact_chunk_end(segmented, start, chunk, analysis,
                                                   auto_quote_roles=True, model_system=model_system)
                if end is None:
                    return False
            elif spans:
                end, _ = _walk_auto_quote_rows(
                    chunk, segmented, spans, start, analysis.get("auto_quote_continuations", ()), model_system=model_system,
                    freed_speech=freed,
                    hidden=_get_system_hidden_marks(chunk, analysis.get("system_masked_source", chunk)))
                if end is None and not analysis.get("auto_quote_strict_unbalanced"):
                    return False
            if end is None:
                # Before #2735 this chunk had no spans and was compared as text.
                # A checkpoint saved then holds the rows it certified (#2735).
                # Comparing them as plain words is enough: the Pass 1 gate
                # already checked those rows before they were saved (#2773).
                if not model_system:
                    ordinary.append(analysis)
                    continue
                end = _get_ordinary_checkpoint_end(segmented, start, chunk, system_analysis=analysis)
                if end is None:
                    return False
            cursor = end
            ordinary_start = index + 1
            ordinary = []
    return _get_ordinary_range_end(
        segmented, cursor, admitted_chunks[ordinary_start:chunks_done], ordinary, final=True) is not None


def _get_control_value(controls, key, default):
    if isinstance(controls, dict):
        return controls.get(key, default)
    return getattr(controls, key, default)


def get_segment_chunk_quality(source_text, entries, quote_analysis, controls, *, source_cut=None):
    """One chunk's Step 1 gate from explicit run controls (Rule 15).

    Recovery and manual recovery both call this, reaching the same
    `validate_segment_for_controls` gate the Step 1 worker applies. Lexical
    mode classifies the quote analysis first; literal mode audits source words.
    """
    segmentation = _get_control_value(controls, "segmentation", "auto")
    if segmentation == "lexical":
        quote_analysis = classify_lexical_quote_regions(source_text, quote_analysis)
    return validate_segment_for_controls(
        source_text, entries, quote_analysis=quote_analysis,
        auto_quote_roles=_get_control_value(controls, "auto_quote_roles", False),
        bracket_roles=_get_control_value(controls, "bracket_roles", None),
        model_system=is_model_system_allowed(controls),
        quoted_must_be_spoken=_get_control_value(controls, "quoted_must_be_spoken", True),
        unquoted_must_be_narrator=_get_control_value(controls, "unquoted_must_be_narrator", True),
        literal_source_preserving=bool(_get_control_value(controls, "literal_source_preserving", False)),
        source_cut=source_cut)


def _matches_accepted_segment_chunk(chunk_rows, chunk, analysis, *, quote_settled,
                                    auto_quote_roles=False, bracket_roles=None, model_system=False,
                                    segmentation="auto", quoted_must_be_spoken=True,
                                    unquoted_must_be_narrator=True, literal_source_preserving=False):
    """One completed chunk's saved rows against its own source slice.

    A chunk the quote marks settled was never sent to the model: its rows must
    be the marks' rows, exactly and to the last row. Every other chunk must
    pass the Step 1 gate outright. The near-miss and missing-run allowances
    are not offered here: the worker grants them after retries it does not
    record, so nothing outside the checkpoint could vouch for them (#3250)."""
    if not chunk_rows:
        return False
    if quote_settled:
        return _get_exact_chunk_end(
            chunk_rows, 0, chunk, analysis,
            auto_quote_roles=auto_quote_roles, model_system=model_system, segmentation=segmentation) == len(chunk_rows)
    controls = {
        "segmentation": segmentation,
        "auto_quote_roles": auto_quote_roles,
        "bracket_roles": bracket_roles,
        "model_system": model_system,
        "quoted_must_be_spoken": quoted_must_be_spoken,
        "unquoted_must_be_narrator": unquoted_must_be_narrator,
        "literal_source_preserving": literal_source_preserving,
    }
    if bracket_roles and model_system:
        from bracket_roles import get_system_bracket_holders
        holders = get_system_bracket_holders(
            chunk, chunk_rows, analysis, bracket_roles, auto_quote_roles=auto_quote_roles)
    else:
        holders = ()
    # For an exact System paragraph the book choice and a model SYSTEM
    # label can produce identical saved rows. Gate once using the source's
    # NARRATOR type there. Merged rows retain their model type (#3250).
    rows = list(chunk_rows)
    for index in holders:
        row = rows[index]
        if row.get("type") != "NARRATOR":
            rows[index] = {**row, "type": "NARRATOR"}
    if not is_segment_quality_accepted(get_segment_chunk_quality(chunk, rows, analysis, controls)):
        return False
    # The exact prefix already admitted retained cut halves. A model
    # fallback must not use a newly accepted literal delimiter to waive
    # the text check in a different chunk.
    spans = analysis.get("auto_quote_spans")
    if (auto_quote_roles is True and spans and len(spans) == 1 and len(rows) == 1
            and spans[0][:2] in ((-1, len(chunk) - 1), (0, len(chunk))) and rows[0].get("text") == chunk):
        literal = _get_original_analysis(analysis)
        return is_segment_quality_accepted(get_segment_chunk_quality(chunk, rows, literal, controls))
    return True


def _get_gate_token_band(source_tokens):
    """-> (low, high): every row-token total the Step 1 gate's length ratio can accept.

    The gate refuses `output / source` outside [MIN_OUTPUT_SOURCE_RATIO,
    MAX_OUTPUT_SOURCE_RATIO] in `tokens`, and a row's tokens add up because rows
    are joined with spaces. One token of slack on each side keeps float
    rounding from excluding an end the gate would pass."""
    if not source_tokens:
        return 0, 0
    return (max(0, math.floor(MIN_OUTPUT_SOURCE_RATIO * source_tokens) - 1),
            math.ceil(MAX_OUTPUT_SOURCE_RATIO * source_tokens) + 1)


_ANCHOR_RUN_TOKENS = 6


def _get_row_chunk_anchors(row_tokens, chunk_tokens):
    """-> per saved row, the chunk its text comes from, or None.

    A run of `_ANCHOR_RUN_TOKENS` consecutive saved tokens, read across row
    breaks, anchors every row it touches when the run occurs exactly once in
    the whole source, lies inside one chunk, and occurs exactly once in the
    saved rows. The Step 1 gate lets a reply repeat a few words of another
    chunk (the length band allows 10% extra), but it refuses a chunk whose
    own reply drops such a run (`missing_source_run`). A copied run therefore
    appears twice in the saved rows, and neither copy anchors. A row touched
    by runs from two chunks is left unanchored."""
    size = _ANCHOR_RUN_TOKENS
    source = [token for chunk in chunk_tokens for token in chunk]
    starts = list(itertools.accumulate(map(len, chunk_tokens), initial=0))
    positions = {}
    for start in range(len(source) - size + 1):
        positions.setdefault(tuple(source[start:start + size]), []).append(start)
    stream = [token for row in row_tokens for token in row]
    owners = [index for index, row in enumerate(row_tokens) for _ in row]
    saved_runs = Counter(tuple(stream[start:start + size]) for start in range(len(stream) - size + 1))
    anchors = [None] * len(row_tokens)
    conflicted = set()
    for start in range(len(stream) - size + 1):
        run = tuple(stream[start:start + size])
        found = positions.get(run, ())
        if len(found) != 1 or saved_runs[run] != 1:
            continue
        chunk = bisect.bisect_right(starts, found[0]) - 1
        if found[0] + size > starts[chunk + 1]:
            continue
        for row in range(owners[start], owners[start + size - 1] + 1):
            if row in conflicted:
                continue
            if anchors[row] is None:
                anchors[row] = chunk
            elif anchors[row] != chunk:
                anchors[row] = None
                conflicted.add(row)
    return anchors


def _get_chunk_end_fences(anchors, chunk_count, row_count):
    """-> per chunk, (first, last) row index its end may take, or None when the anchors cross.

    Chunk i ends after every row anchored to chunk i or earlier, and no later
    than the first row anchored to a later chunk."""
    after = [0] * chunk_count
    before = [row_count] * chunk_count
    for index, chunk in enumerate(anchors):
        if chunk is not None:
            after[chunk] = max(after[chunk], index + 1)
            if chunk:
                before[chunk - 1] = min(before[chunk - 1], index)
    after = list(itertools.accumulate(after, max))
    before = list(itertools.accumulate(reversed(before), min))[::-1]
    fences = list(zip(after, before, strict=True))
    return None if any(first > last for first, last in fences) else fences


def _matches_accepted_completed_prefix(segmented, admitted_chunks, chunks_done, *,
                                       auto_quote_roles=False, bracket_roles=None,
                                       model_system=False, segment_controls=None,
                                       quote_resolutions=None, resolutions=None,
                                       segment_chunk_counts=None):
    if chunks_done < 0 or chunks_done > len(admitted_chunks):
        return False
    if chunks_done == 0:
        return not segmented
    if not segmented:
        return False
    # The checkpoint never chooses its own check: which chunks the quote marks
    # settled, and with which label, is recomputed from the source and the
    # run's saved controls (`three_pass_generate.get_step1_quote_resolutions`).
    expected = _get_expected_resolutions(quote_resolutions, chunks_done)
    if expected is None:
        return False
    settled = [value is not None for value in expected]
    # The worker records one resolution per completed chunk. A missing, short
    # or edited list cannot loosen anything; it refuses.
    if not isinstance(resolutions, list) or not _are_resolutions_consistent(resolutions, expected):
        return False

    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    quoted = bool(_get_control_value(segment_controls, "quoted_must_be_spoken", True))
    unquoted = bool(_get_control_value(segment_controls, "unquoted_must_be_narrator", True))
    literal = bool(_get_control_value(segment_controls, "literal_source_preserving", False))
    analyses = list(itertools.islice(iter_chunk_quote_analyses(
        admitted_chunks, auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles), chunks_done))

    def check_chunk(index, chunk_rows):
        return _matches_accepted_segment_chunk(
            chunk_rows, admitted_chunks[index], analyses[index],
            quote_settled=settled[index], auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, model_system=model_system,
            segmentation=segmentation, quoted_must_be_spoken=quoted,
            unquoted_must_be_narrator=unquoted, literal_source_preserving=literal)

    if segment_chunk_counts is not None:
        offset = 0
        for index, count in enumerate(segment_chunk_counts):
            if not check_chunk(index, segmented[offset:offset + count]):
                return False
            offset += count
        return offset == len(segmented)

    if chunks_done == 1:
        return check_chunk(0, segmented)

    # Checkpoints saved before `segment_chunk_counts` existed: find the chunk
    # boundaries. A quote-settled chunk has one exact end. A model chunk can
    # only end inside the gate's length band, after the rows that can only
    # belong to it and before the rows that can only belong to a later chunk.
    row_tokens = []
    for row in segmented:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return False
        row_tokens.append(tokens(row["text"]))
    cum_tokens = list(itertools.accumulate(map(len, row_tokens), initial=0))
    chunk_tokens = [tokens(chunk) for chunk in admitted_chunks[:chunks_done]]
    fences = _get_chunk_end_fences(_get_row_chunk_anchors(row_tokens, chunk_tokens), chunks_done, len(segmented))
    if fences is None:
        return False
    # A reply that drops printed speaker labels is measured against other
    # source text (`_get_label_rewritten_source`): no band, every end is tried.
    # Decided from the source, never a row's own `source_label` flag: a
    # tampered checkpoint must not turn the band off.
    labelled = {
        index for index, analysis in enumerate(analyses)
        if any(region.get("source_label") for region in analysis.get("regions") or ())
    }
    seen = {}

    def get_model_chunk_ends(index, cursor, max_end):
        low, high = ((0, math.inf) if index in labelled
                     else _get_gate_token_band(len(chunk_tokens[index])))
        first_end, last_end = fences[index]
        first = max(cursor + 1, first_end, bisect.bisect_left(cum_tokens, cum_tokens[cursor] + low))
        last = min(max_end, last_end, bisect.bisect_right(cum_tokens, cum_tokens[cursor] + high) - 1)
        target = cum_tokens[cursor] + len(chunk_tokens[index])
        return sorted(range(first, last + 1), key=lambda end: (abs(cum_tokens[end] - target), end))

    def match_from(index, cursor):
        key = (index, cursor)
        if key in seen:
            return seen[key]
        if index == chunks_done - 1:
            result = check_chunk(index, segmented[cursor:])
        else:
            max_end = len(segmented) - (chunks_done - index - 1)
            if settled[index]:
                end = _get_exact_chunk_end(
                    segmented, cursor, admitted_chunks[index], analyses[index],
                    auto_quote_roles=auto_quote_roles, model_system=model_system, segmentation=segmentation)
                result = bool(end is not None and cursor < end <= max_end and match_from(index + 1, end))
            else:
                # Descend before checking: the gate runs on a chunk only once
                # every later chunk has matched behind it, so a refusal costs
                # one gate call per cursor the last chunk can start from.
                result = any(match_from(index + 1, end) and check_chunk(index, segmented[cursor:end])
                             for end in get_model_chunk_ends(index, cursor, max_end))
        seen[key] = result
        return result

    return match_from(0, 0)


def is_completed_prefix_matching(segmented, admitted_chunks, chunks_done, *, auto_quote_roles=False,
                                 bracket_roles=None, model_system=False,
                                 segment_controls=None, quote_resolutions=None,
                                 resolutions=None, segment_chunk_counts=None):
    """A valid saved prefix covers exactly the committed chunks, no more.

    With `segment_controls`, a chunk the Step 1 gate accepted from the model
    may differ from its source as far as that gate allows (#3250).
    `quote_resolutions` gives, per chunk, the quote-mark resolution the source
    and saved controls settle it with, or None when the model decides; the
    caller recomputes it (`three_pass_generate.get_step1_quote_resolutions`)
    and never reads it from the checkpoint. On the gate path the checkpoint's
    own `resolutions` can only refuse: each must agree with that decision.
    Exact rows ignore saved resolution labels. Without run controls the
    split itself supplies the roles, subject to the legacy spelling rules."""
    if (not isinstance(segmented, list) or type(chunks_done) is not int
            or not 0 <= chunks_done <= len(admitted_chunks)):
        return False
    if segment_chunk_counts is not None:
        if (not isinstance(segment_chunk_counts, list)
                or len(segment_chunk_counts) != chunks_done
                or any(type(count) is not int or count < 1 for count in segment_chunk_counts)
                or sum(segment_chunk_counts) != len(segmented)):
            return False
    # A bracketed paragraph voiced by the book's choice (#2808) is narration
    # to the quote marks this walk compares against.
    from bracket_roles import BRACKET_ROLE_FIELD, get_source_typed_rows
    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str) or (
            (row.get(BRACKET_ROLE_FIELD) == "speech" and row.get("type") != "SPOKEN")
            or (is_bracket_system_row(row) and row.get("type") != "NARRATOR")) for row in segmented):
        return False
    segmented = get_source_typed_rows(segmented)
    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    if model_system and segmentation != "quotes":
        segmented = [{**row, "type": SYSTEM_SPEAKER} if is_bracket_system_row(row) else row for row in segmented]
    if _matches_exact_completed_prefix(
            segmented, admitted_chunks, chunks_done, auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, model_system=model_system,
            expected=_get_expected_resolutions(quote_resolutions, chunks_done) if segment_controls is not None else None,
            segmentation=segmentation):
        return True
    if segment_controls is None:
        return False
    return _matches_accepted_completed_prefix(
        segmented, admitted_chunks, chunks_done, auto_quote_roles=auto_quote_roles,
        bracket_roles=bracket_roles, model_system=model_system,
        segment_controls=segment_controls, quote_resolutions=quote_resolutions,
        resolutions=resolutions, segment_chunk_counts=segment_chunk_counts)


def get_checkpoint_segment_cut(records, chunks_done, stage, *, failed_quote_controls=None, **quote_controls):
    """Check accepted boundaries and the active unit of a failed segmentation."""
    evidence = ParagraphCutEvidence(records)
    for index in range(min(chunks_done, len(records) - 1)):
        cut = get_admitted_segment_cut(records, index, paragraph_evidence=evidence, **quote_controls)
        if cut is not None:
            return cut
    if stage == 'segment_failed':
        return get_admitted_segment_cut(records, chunks_done, paragraph_evidence=evidence,
                                        **(failed_quote_controls or quote_controls))
    return None


def get_auto_quote_gate_policy(segmentation, quoted_must_be_spoken, unquoted_must_be_narrator, policy):
    """-> the Auto quote-role policy a segment gate applies, or False (#2755).

    Auto quote roles apply only in Auto segmentation with both quote controls
    on. Every caller that asks whether a run uses them asks here (Rule 15).
    """
    return segmentation == "auto" and quoted_must_be_spoken and unquoted_must_be_narrator and policy


def _fold_segment_text(text):
    text = unicodedata.normalize("NFC", remove_silent_word_characters(text))
    return text.translate(_APOSTROPHE_FOLD).replace("…", "...")


def _get_folded_offset(raw, pos):
    """Map a raw quote-mark offset into the NFC text without silent characters.

    A quote mark is a starter that never composes, so the folded text
    before it is the fold of the raw text before it.
    """
    return len(_fold_word_text(raw[:pos]))


def _get_label_rewritten_source(entries, regions):
    """-> the region text a reply that drops printed speaker labels is read against, or None.

    Only a reply whose rows carry `source_label` drops the labels. A reply
    that keeps them, such as one SYSTEM row for `Quest 「Find the key」`, is
    read against the chunk as written.
    """
    if (any(isinstance(entry, dict) and entry.get("source_label") for entry in entries)
            and any(region.get("source_label") for region in regions)):
        return " ".join(region["text"] for region in regions)
    return None


def _get_model_system_mismatch(source, source_tokens, entries, analysis, outer_reading=None):
    """Return the first mismatched row number, or None for an ordered match.

    Align by the gate's normalized words. Only a SYSTEM row must also match
    case and punctuation. Read those from the source, since the analysis
    regions omit quotation marks even around terms inside a message.
    `outer_reading` is one of `_get_system_outer_pair_readings` for a reply
    that drops a label; the rows must match under each reading.
    """
    raw_source = source
    regions = analysis.get("regions") or ()
    gate_source = analysis.get("system_masked_source", source)
    label_source = _get_label_rewritten_source(entries, regions)
    label_rewritten = label_source is not None
    if label_rewritten:
        source = gate_source = label_source
    elif analysis.get("dialogue_dashes"):
        # Masking keeps every offset, so the analysis pairs still apply.
        source = _get_system_masked_source(source, set(analysis["dialogue_dashes"]))
    raw_gate = gate_source
    source = unicodedata.normalize("NFC", remove_silent_word_characters(source))
    gate_source = unicodedata.normalize("NFC", remove_silent_word_characters(gate_source))
    if tokens(source) != source_tokens:
        return 1
    if label_rewritten:
        # The compared text is the analysis's own region text, which holds
        # no outer marks, so only marks inside one region can pair.
        if outer_reading is None:
            readings = _get_system_outer_pair_readings(
                gate_source, mixed_siblings=(analysis.get("chunk_quote_context") or {}).get("mixed_siblings", True))
            if len(readings) > 1:
                return next((number for number in (
                    _get_model_system_mismatch(raw_source, source_tokens, entries, analysis, reading)
                    for reading in readings) if number is not None), None)
            outer_reading = readings[0]
        outer_pairs = [(left, right, ()) for left, right in outer_reading]
        outer_closers = ()
    else:
        # Read the pairs the admitted analysis adopted, at its carried depth.
        reading = analysis
        if "outer_quote_pairs" not in reading:
            # Every production analysis records its pairs. A hand-built one
            # is read once here, at its own admitted depth.
            context = analysis.get("chunk_quote_context") or dict(
                initial_depth=analysis.get("initial_depth", 0),
                initial_outer_opener=analysis.get("initial_outer_opener"))
            reading = {**analysis, **analyze_outer_quote_regions(raw_gate, auto_quote_roles=False, **context)}
        # The same local reading the region gate takes after a restart.
        reading = _get_carried_paragraph_reading(raw_gate, reading, model_system=True)
        def fold(pos):
            return pos if raw_gate == gate_source else _get_folded_offset(raw_gate, pos)
        outer_pairs = [(fold(left), fold(right), tuple(fold(c) for c in conts))
                       for left, right, conts in reading.get("outer_quote_pairs", ())]
        outer_closers = [fold(pos) for pos in reading.get("outer_quote_closers", ())]
    pairs = {}
    pair_conts = {}
    opened = {}
    closers = set(outer_closers)
    for start_pos, end_pos, conts in outer_pairs:
        pairs[start_pos] = end_pos
        closers.add(end_pos)
        if conts:
            pair_conts[start_pos] = set(conts)
            for p_open, next_open in zip((start_pos, *conts[:-1]), conts, strict=True):
                opened[p_open] = next_open
            pairs[conts[-1]] = end_pos
    closers = {pos for pos in closers if pos + 1 == len(source) or not source[pos + 1].isalnum()}
    pieces = list(_AUTO_WORDS.finditer(source))
    # A mark the SYSTEM mask hid quotes nothing, so the row's whole-message
    # pair is read past it, as past a format character (#3130 round 15).
    hidden = _get_system_hidden_marks(source, gate_source)
    cursor = consumed = 0
    for number, row in enumerate(entries, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return number
        reply = row["text"]
        words = tokens(reply)
        target = consumed + len(words)
        if words != source_tokens[consumed:target]:
            return number
        start = cursor
        while cursor < len(pieces) and consumed < target:
            consumed += len(tokens(pieces[cursor].group()))
            cursor += 1
        if consumed != target:
            return number
        left = pieces[start].start() if start < len(pieces) else len(source)
        # A format character before the row's first mark has no word. Read
        # the mark's pair past it, as tokens() reads the row.
        lead = start
        while lead + 1 < cursor and (_is_format_piece(pieces[lead].group()) or pieces[lead].start() in hidden):
            lead += 1
        first = pieces[lead].start() if lead < len(pieces) else len(source)
        close = pairs.get(first)
        outer = is_model_system_row(row, True) and _is_outer_system_quote(
            source, first, close, words, at_row_start=True)
        opened_row = (not outer and is_model_system_row(row, True) and _is_outer_system_quote(
            source, first, opened.get(first), words, at_row_start=True))
        # Keep attached punctuation and spaced closing marks with the row.
        while cursor < len(pieces) and not tokens(pieces[cursor].group()):
            gap = source[pieces[cursor - 1].end():pieces[cursor].start()] if cursor > start else ""
            if gap and pieces[cursor].start() not in closers and not (outer and pieces[cursor].start() < close):
                # A spaced trailing run of symbols or marks (HP +, Level up » ”)
                # still belongs to its line when no word follows on that line.
                if "\n" in gap:
                    break
                ahead = cursor + 1
                while (ahead < len(pieces)
                       and "\n" not in source[pieces[ahead - 1].end():pieces[ahead].start()]
                       and not tokens(pieces[ahead].group())):
                    ahead += 1
                if ahead < len(pieces) and "\n" not in source[pieces[ahead - 1].end():pieces[ahead].start()]:
                    break
                cursor = ahead
                continue
            cursor += 1
        if is_model_system_row(row, True):
            if cursor == start:
                return number
            right = pieces[cursor - 1].end()
            text = source[left:right]
            if outer and close < right:
                if first in pair_conts:
                    text = source[left:first] + "".join(" " if first + 1 + i in pair_conts[first] else ch
                                                        for i, ch in enumerate(source[first + 1:close])).strip()
                else:
                    text = source[left:first] + source[first + 1:close].strip()
                suffix = source[close + 1:right]
                # Speech may drop punctuation outside the pair. The message
                # can keep any prefix of it, never change the text inside.
                if suffix and all(unicodedata.category(c) in ("Po", "Pd") for c in suffix):
                    # Count punctuation pieces, independent of spaces in the
                    # message or the spelling of an ellipsis.
                    kept = len(_get_system_pieces(reply)) - len(_get_system_pieces(text))
                    marks = list(_SYSTEM_WORDS.finditer(suffix))
                    if not 0 <= kept <= len(marks):
                        return number
                    split = marks[kept].start() if kept < len(marks) else len(suffix)
                    text += suffix[:split]
                    # A following SYSTEM row checks its own punctuation too.
                    if (number < len(entries) and is_model_system_row(entries[number], True)
                            and split < len(suffix)
                            and str(entries[number].get("text") or "").lstrip().startswith(suffix[split:])):
                        while pieces[cursor - 1].start() > close + split:
                            cursor -= 1
                else:
                    text += suffix
            elif opened_row:
                text = source[left:first] + source[first + 1:right].strip()
            if _get_system_pieces(reply) != _get_system_pieces(text):
                return number
    return None if consumed == len(source_tokens) and cursor == len(pieces) else len(entries)


# Every mark a SYSTEM row can copy as a literal character.
_SYSTEM_DOUBLE_MARKS = set(QUOTE_MARKS) | _CURLY_AND_JAPANESE_CLOSE
_SYSTEM_PAIR_MARKS = _SYSTEM_DOUBLE_MARKS | {"‘", "’", "'"}
# The marks each double mark can pair with, in either role.
_SYSTEM_DOUBLE_PARTNERS = {mark: frozenset(b if a == mark else a for a, b in _PAIRED if mark in (a, b))
                           for mark in _SYSTEM_DOUBLE_MARKS}
_SYSTEM_DOUBLE_CLOSER_OPENERS = {
    closer: frozenset(opener for opener, close in _PAIRED if close == closer)
    for closer in {close for _, close in _PAIRED}
}
_SYSTEM_DOUBLE_OPENER_CLOSERS = {
    opener: frozenset(close for open_mark, close in _PAIRED if open_mark == opener)
    for opener in {open_mark for open_mark, _ in _PAIRED}
}


# The most characters the smallest-mask search may read for one SYSTEM window
# (#3130). Each consistency check reads the window once. Past this budget the
# row's literal marks are unverifiable and the gate refuses the reply with
# `system_marks_unverified` (fail closed). About 0.7 s of search on any row.
_SYSTEM_MASK_SEARCH_BUDGET = 1_000_000
# The most smallest masks one SYSTEM window, or one chunk, may have (#3130).
# Each smallest mask is an equally good reading of the row, so the gate runs
# once per mask and a reply must pass every run. Past this many the row's
# marks are unverifiable, as past the budget (fail closed).
_SYSTEM_MASK_TIE_LIMIT = 8


def _is_system_double_reading_consistent(text):
    """True when main's strict walk pairs every double mark, at every depth.

    `_paired_quote_intervals`, run again inside each pair it returns. An inch
    mark may stay unpaired. Without an `unpaired` list the walk returns None
    exactly where a list would receive a stretch, and stops there: the list's
    restarts cost O(n) each, quadratic on many unclosed `„`. Every double mark
    the walk reads is pushed, popped or makes it return None, so a counted mark
    outside every pair it returns cannot exist and needs no second sweep.
    """
    pairs = _paired_quote_intervals(text, 0, len(text))
    if pairs is None:
        return False
    return all(_is_system_double_reading_consistent(text[left + 1:right]) for left, right in pairs
               if any(char in _SYSTEM_DOUBLE_MARKS for char in text[left + 1:right]))


def _is_system_single_reading_consistent(text, mixed_siblings):
    """True when main's single scan reports no failed range.

    Uses `_scan_single_quoted_speech_spans` once on the whole text, with no
    re-scan of span content: main's stack already checks nesting inside each
    span, pushes and pops empty pairs (`''`, `‘’`) at every depth, and leaves
    a closer-shaped mark that closes no span neutral. Every opener that fails
    to close produces a failed range.
    """
    if not any(char in _SINGLE_QUOTE_OPEN_CLOSE for char in text):
        return True
    return not _scan_single_quoted_speech_spans(text, mixed_siblings=mixed_siblings)[1]


def is_system_reading_consistent(text, *, mixed_siblings=True):
    """True when main's walkers read every quote mark in `text` as part of a pair (#3130).

    Built only from main's walkers with their default arguments, so the
    reading a SYSTEM mask is judged by is the caller's own reading.
    """
    return (_is_system_double_reading_consistent(text)
            and _is_system_single_reading_consistent(text, mixed_siblings))


def _get_system_forced_marks(text, candidates):
    """-> the candidates every consistent mask holds, in offset order.

    Masking only turns marks into spaces, so a counted mark that no other
    mark could ever pair stays unpaired under every mask:

    - a double mark with none of its partners elsewhere in `text`, unless it
      is a mark main may read as an inch mark (`"`, `＂`, `“`), since masking
      can change that reading;
    - a `‘` or `'` that opens with no `’` or `'` after it, whose next character
      is no candidate (masking it would stop the opener). A `'` must also be
      followed by a letter or digit, so it cannot close an earlier `'`.
    """
    candidate_set = set(candidates)
    present = set(text)
    last_closer = max(text.rfind("’"), text.rfind("'"))
    forced = []
    for index in candidates:
        char = text[index]
        if char in _SYSTEM_DOUBLE_MARKS:
            # No mark here partners itself, so any partner is another mark.
            if char not in _SELF_PAIRED and char != "“" and _SYSTEM_DOUBLE_PARTNERS[char].isdisjoint(present):
                forced.append(index)
        elif (char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, index)
              and index + 1 not in candidate_set and last_closer <= index
              and (char == "‘" or text[index + 1].isalnum())):
            forced.append(index)
    return tuple(forced)


def get_system_stray_marks(text, candidates, *, mixed_siblings=True):
    """-> every smallest set of `candidates` whose masking makes `text` consistent, or None (#3130).

    Sizes are tried in increasing order. Each set is listed, lowest offsets
    first: the gate reads the chunk once per set (`_SYSTEM_MASK_TIE_LIMIT`).
    The marks every consistent set holds (`_get_system_forced_marks`) are
    masked before the search, so they cost no combinations. `[set()]` when
    no set of candidates fits: the inconsistency is not in these marks, so
    none is masked. None when the search would read more than
    `_SYSTEM_MASK_SEARCH_BUDGET` characters or find more than
    `_SYSTEM_MASK_TIE_LIMIT` sets: the marks are unverifiable.
    """
    candidates = tuple(sorted(candidates))
    spent = 0

    def is_consistent(positions):
        nonlocal spent
        spent += len(text)
        return is_system_reading_consistent(_get_system_masked_source(text, set(positions)),
                                            mixed_siblings=mixed_siblings)

    if is_consistent(()):
        return [set()]
    # The forced marks read the text once.
    spent += len(text)
    forced = _get_system_forced_marks(text, candidates)
    rest = tuple(index for index in candidates if index not in forced)
    found = []
    for size in range(0 if forced else 1, len(rest) + 1):
        for combo in itertools.combinations(rest, size):
            if spent + len(text) > _SYSTEM_MASK_SEARCH_BUDGET:
                return None
            if not is_consistent(forced + combo):
                continue
            found.append(set(forced + combo))
            if len(found) > _SYSTEM_MASK_TIE_LIMIT:
                return None
        if found:
            return found
    return [set()]


def _get_system_outer_pair_readings(source, *, mixed_siblings=True):
    """-> one tuple of outer quote intervals per smallest mask of `source`'s stray marks.

    Equal readings are listed once. The caller checks each (ties fail closed).
    """
    candidates = [index for index, char in enumerate(source) if char in _SYSTEM_PAIR_MARKS]
    # Past the budget the region text is read as written; the row's own
    # window refuses the reply (`get_system_quote_analysis`).
    readings = []
    for stray in get_system_stray_marks(source, candidates, mixed_siblings=mixed_siblings) or [set()]:
        clean = _get_system_masked_source(source, stray) if stray else source
        double_pairs = _paired_quote_intervals(clean, 0, len(clean), unpaired=[])
        single_spans = get_single_quoted_speech_spans(clean, mixed_siblings=mixed_siblings)
        reading = tuple(_get_outer_quote_intervals(double_pairs, single_spans, skip_crossings=True) or ())
        if reading not in readings:
            readings.append(reading)
    return tuple(readings)


def _fold_word_text(text):
    return unicodedata.normalize("NFC", remove_silent_word_characters(text))


def _get_folded_word_offsets(text):
    """Return the text as tokens() reads it, with each character's raw span."""
    kept, raw = remove_silent_word_characters_with_offsets(text)
    folded, starts, ends = [], [], []
    index = 0
    while index < len(kept):
        stop = index + 1
        while stop < len(kept) and unicodedata.combining(kept[stop]):
            stop += 1
        cluster = unicodedata.normalize("NFC", kept[index:stop])
        folded.append(cluster)
        starts.extend([raw[index]] * len(cluster))
        ends.extend([raw[stop - 1] + 1] * len(cluster))
        index = stop
    # tokens() composes the whole text. Composing per base character can
    # leave a pair such as conjoining jamo apart, but in the same word.
    return "".join(folded), starts, ends


def _get_system_outer_partner(source, position, low, high):
    """-> the offset main's double walk pairs with the mark at `position`, or None (#3130).

    The walk is `_paired_quote_intervals`, strict, over the paragraph that
    holds the SYSTEM window `low` to `high`, with the window's own marks left
    out: any of them may be a stray. It runs again inside the pair that holds
    `position`, so a nested pair counts too.
    """
    start = 0
    for blank in _BLANK_LINE.finditer(source, 0, low):
        start = blank.end()
    blank = _BLANK_LINE.search(source, high)
    end = len(source) if blank is None else blank.start()
    window = range(low, high)
    while True:
        for left, right in _paired_quote_intervals(source, start, end, unpaired=[], content_marks=window):
            if position in (left, right):
                return right if position == left else left
            if left < position < right:
                start, end = left + 1, right
                break
        else:
            return None


def _get_system_literal_marks(source, entries, *, first=None, mixed_siblings=True):
    """Locate marks the model copied into a SYSTEM row, before pairing quotes."""
    return _get_system_mark_reading(source, entries, first=first, mixed_siblings=mixed_siblings)[0]


def _get_system_mark_reading(source, entries, *, first=None, mixed_siblings=True):
    """-> ({offset: row} for the literal marks to mask, (row, ...) whose marks are
    unverifiable, ({offset: row}, ...) for each other smallest mask of the chunk).

    A row is unverifiable when its smallest-mask search passes
    `_SYSTEM_MASK_SEARCH_BUDGET` or `_SYSTEM_MASK_TIE_LIMIT`, or when the rows'
    smallest masks combine into more than `_SYSTEM_MASK_TIE_LIMIT` readings of
    the chunk. None of its marks is masked. The first mask takes each row's
    lowest set; the others are every other combination of the rows' sets.
    """
    marks = _SYSTEM_PAIR_MARKS
    # A checkpoint supplies all remaining rows. Stop at this chunk so
    # later messages cannot claim its last mark or cause a full rescan.
    limit = len(tokens(source)) if first is not None else None
    # Use the same word positions as the text check. A contraction is
    # one piece, and its apostrophe cannot claim a neighbouring quote.
    held = {}
    row_words = {}
    consumed = 0
    for number in range(first or 0, len(entries)):
        if limit is not None and consumed >= limit:
            break
        row = entries[number]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return {}, (), ()
        text = row["text"]
        if is_model_system_row(row, True) and any(c in text for c in marks):
            start = consumed
            for piece in _AUTO_WORDS.finditer(_fold_word_text(text)):
                char = piece.group()
                if char in marks:
                    held.setdefault((consumed, char), []).append((number, consumed == start))
                consumed += len(tokens(char))
            row_words[number] = (start, consumed)
        else:
            consumed += len(tokens(text))
    if not held:
        return {}, (), ()
    candidates = {}
    words = []
    inner = []
    consumed = 0
    # Count words as tokens() does, so a soft hyphen or a decomposed
    # accent earlier in the chunk cannot shift a mark to another word.
    scan, starts, ends = _get_folded_word_offsets(source)
    for piece in _AUTO_WORDS.finditer(scan):
        char = piece.group()
        span = (starts[piece.start()], ends[piece.end() - 1])
        if (consumed, char) in held:
            candidates.setdefault((consumed, char), []).append(span[0])
        elif len(char) > 1:
            # A mark inside a word (`Rock'n'`) is still a quote mark to main's walkers.
            inner.extend((consumed, starts[piece.start() + k]) for k, mark in enumerate(char) if mark in marks)
        count = len(tokens(char))
        words.extend([span] * count)
        consumed += count
    # Two identical marks can share a word position across a row cut.
    # A leading mark goes with the words on its right, a trailing
    # one with the words on its left. Never claim both for one mark.
    literal = {}
    for key, offsets in candidates.items():
        for number, leading in held[key]:
            if offsets:
                literal[offsets.pop(-1 if leading else 0)] = number
    owners = set(literal.values())
    for position, offset in inner:
        for number in owners:
            start, end = row_words[number]
            if start <= position < end and offset not in literal:
                literal[offset] = number
    # A stray mark in another message cannot break a pair in this one.
    # Include the words around the marks for context-sensitive single quotes.
    by_row = {}
    unverified = []
    readings = {}
    for offset, number in literal.items():
        by_row.setdefault(number, []).append(offset)
    for number, offsets in by_row.items():
        start, end = row_words[number]
        first_mark, last_mark = min(offsets), max(offsets) + 1
        low, high = first_mark, last_mark
        if start < end <= len(words):
            low = min(low, words[start][0])
            high = max(high, words[end - 1][1])
            # Keep the row's pair test inside the paragraphs holding its marks,
            # so text merged from an adjacent paragraph cannot supply a blank line.
            for blank in _BLANK_LINE.finditer(source, low, first_mark):
                low = blank.end()
            if blank := _BLANK_LINE.search(source, last_mark, high):
                high = blank.start()
            # Include attached outer punctuation even when the reply
            # dropped it. Two adjacent quotations are not one outer pair.
            left_before, right_before = low, high
            while low and not source[low - 1].isspace() and not source[low - 1].isalnum():
                low -= 1
            while high < len(source) and not source[high].isspace() and not source[high].isalnum():
                high += 1
            # A run of marks or symbols with no word beside it on its line
            # belongs to the row, and main reads the row's marks against it:
            # a `«` that ends the text reads as a closer, one before `…` not.
            line_start = source.rfind("\n", 0, low) + 1
            line_end = source.find("\n", high)
            line_end = len(source) if line_end < 0 else line_end
            if not any(char.isalnum() for char in source[line_start:low]):
                low = line_end - len(source[line_start:line_end].lstrip())
            if not any(char.isalnum() for char in source[high:line_end]):
                high = line_start + len(source[line_start:line_end].rstrip())
            # An inline whole-quoted row may put a space after its opener
            # (`« „Quest „Old Mill“ done»`, `『 „Skill ...』`) or before its
            # closer. When one edge took a dropped outer mark, cross spaces on
            # the same line to a mark that pairs with it, unless main's double
            # walk pairs that mark with one further out: it then belongs to
            # another quotation (`" Run! " „Skill …`). A partner past the far
            # edge encloses the row, and the mark the edge took is nearer
            # (#3130 rounds 17, 18).
            left_added = source[low:left_before]
            right_added = source[right_before:high]
            openers = {o for c in right_added for o in _SYSTEM_DOUBLE_CLOSER_OPENERS.get(c, ())}
            if openers and low > line_start and source[low - 1].isspace():
                probe = low
                while probe > line_start and source[probe - 1].isspace():
                    probe -= 1
                if probe > line_start and source[probe - 1] in openers:
                    partner = _get_system_outer_partner(source, probe - 1, low, high)
                    if partner is None or partner >= high:
                        low = probe - 1
            closers = {c for o in left_added for c in _SYSTEM_DOUBLE_OPENER_CLOSERS.get(o, ())}
            if closers and high < line_end and source[high].isspace():
                probe = high
                while probe < line_end and source[probe].isspace():
                    probe += 1
                if probe < line_end and source[probe] in closers:
                    partner = _get_system_outer_partner(source, probe, low, high)
                    if partner is None or partner < low:
                        high = probe + 1
        window = source[low:high]
        # Only this row's own marks may be masked: the smallest set that makes
        # main's reading of the window consistent.
        candidates = [offset - low for offset in offsets]
        strays = get_system_stray_marks(window, candidates, mixed_siblings=mixed_siblings)
        if strays is None:
            unverified.append(number)
            strays = [set()]
        readings[number] = [{offset for offset in offsets if offset - low in stray and literal.get(offset) == number}
                            for stray in strays]
    tied = [number for number, sets in readings.items() if len(sets) > 1]
    if math.prod(len(readings[number]) for number in tied) > _SYSTEM_MASK_TIE_LIMIT:
        unverified.extend(tied)
        readings.update((number, [set()]) for number in tied)
    masks = [{offset: number for number, offsets in zip(readings, combo, strict=True) for offset in offsets}
             for combo in itertools.product(*readings.values())]
    return masks[0], tuple(sorted(unverified)), tuple(masks[1:])


def _get_system_hidden_marks(source, masked):
    """-> the offsets of the SYSTEM marks `masked` hides in `source`; none when their lengths differ."""
    if source == masked or len(source) != len(masked):
        return frozenset()
    return frozenset(pos for pos, (raw, seen) in enumerate(zip(source, masked, strict=True)) if raw != seen)


def _get_system_masked_source(source, positions):
    return "".join(" " if i in positions else char for i, char in enumerate(source))


def get_system_quote_analysis(source, entries, analysis, *, auto_quote_roles=False, first=None):
    """Read the chunk with literal SYSTEM marks hidden, at the admitted depth.

    When the rows' marks have more than one smallest mask, the result reads
    the first and lists a reading per other mask under
    `system_mask_alternatives`. The gate reads each (`get_system_mask_views`).
    """
    if "system_masked_source" in analysis:
        return analysis
    context = analysis.get("chunk_quote_context") or dict(
        initial_depth=analysis.get("initial_depth", 0), initial_outer_opener=analysis.get("initial_outer_opener"))
    positions, unverified, alternatives = _get_system_mark_reading(
        source, entries, first=first, mixed_siblings=context.get("mixed_siblings", True))
    if not positions:
        return {**analysis, "system_unverified_rows": unverified} if unverified else analysis
    result = _get_system_masked_analysis(source, positions, analysis, context, auto_quote_roles, unverified)
    if alternatives:
        result["system_mask_alternatives"] = tuple(
            _get_system_masked_analysis(source, other, analysis, context, auto_quote_roles, unverified)
            for other in alternatives)
    return result


def _get_system_masked_analysis(source, positions, analysis, context, auto_quote_roles, unverified):
    """-> the chunk's quote analysis with the marks at `positions` hidden."""
    masked = _get_system_masked_source(source, positions)
    result = _analyze_chunk_quotes(masked, context, auto_quote_roles, analysis.get("html_lines"),
                                   analysis.get("html_roles"))
    if "lexical_title_context" in analysis:
        result = classify_lexical_quote_regions(masked, result, title_context=analysis["lexical_title_context"])
    # The gate and bracket mapper need the original spelling. Locate
    # repeated regions in order before restoring the hidden characters.
    cursor = 0
    for region in result["regions"]:
        text = region["text"]
        left = masked.find(text, cursor)
        if left < 0:
            continue
        cursor = left + len(text)
        region["text"] = source[left:cursor]
    result["system_masked_source"] = masked
    if unverified:
        result["system_unverified_rows"] = unverified
    return result


def get_system_mask_views(analysis):
    """-> each reading of `analysis` the gate must pass: the analysis, then one per other smallest mask.

    Ties fail closed (#3130): every smallest mask is an equally good reading
    of the SYSTEM rows' marks, so a reply passes only when it passes under
    each of them.
    """
    alternatives = (analysis or {}).get("system_mask_alternatives")
    if not alternatives:
        return (analysis,)
    return ({key: value for key, value in analysis.items() if key != "system_mask_alternatives"}, *alternatives)


def validate_segment_quality(source_text, entries, quote_analysis=None, *,
                             quoted_must_be_spoken=True,
                             unquoted_must_be_narrator=True, source_cut=None, auto_quote_roles=False,
                             model_system=False):
    """Keep the ordinary Step 1 verdict except for a proven pause (#3305)."""
    options = dict(quoted_must_be_spoken=quoted_must_be_spoken,
                   unquoted_must_be_narrator=unquoted_must_be_narrator,
                   source_cut=source_cut, auto_quote_roles=auto_quote_roles, model_system=model_system)
    analysis = quote_analysis
    if (get_auto_quote_gate_policy("auto", quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles) is True
            and isinstance(entries, list) and entries):
        analysis = analysis or analyze_outer_quote_regions(source_text)
        if model_system and any(is_model_system_row(row, True) for row in entries):
            analysis = get_system_quote_analysis(source_text, entries, analysis, auto_quote_roles=True)
            views = get_system_mask_views(analysis)
            if len(views) > 1:
                reports = [validate_segment_quality(source_text, entries, view, **options) for view in views]
                return next((report for report in reports if not report["passed"]), reports[0])
    else:
        return _validate_segment_quality(source_text, entries, analysis, **options)

    original = _get_original_analysis(analysis)
    report = _validate_segment_quality(source_text, entries, original, **options)
    if original is analysis:
        return report
    pauses = analysis.get("auto_quote_pauses")
    if not pauses:
        # The original partition already checks each neighbour. Apply the
        # same gate with just the pause roles and cut edges bound.
        return _validate_segment_quality(source_text, entries, analysis, **options)
    source = analysis.get("system_masked_source", source_text)
    if (not report["passed"] and analysis.get("auto_quote_spans")
            and all(f["code"] in _ROW_QUOTE_CODES or f["code"] == "segment_text_mismatch"
                    for f in report["findings"])):
        # A positional match may establish the spoken pause that the
        # original split left in narration. All other gates still apply.
        positional = _validate_segment_quality(source_text, entries, analysis, **options)
        if positional["passed"]:
            report = positional
    if any(finding["code"] not in (*_COVERAGE_CODES, "segment_text_mismatch", "invalid_type")
           for finding in report["findings"]):
        return report
    mismatch = _get_pause_mismatch(source, entries, pauses, model_system, analysis["regions"])
    if mismatch is not None:
        finding = {"code": "quote_region_misclassified", "entry_number": mismatch + 1,
                   "message": "Preserve the source text and order, keeping spoken quotations separate from narration."}
    elif report["passed"] and not _matches_pause_route(entries, source, analysis, model_system):
        finding = {"code": "segment_text_mismatch", "message": "Keep the exact source text in order."}
    else:
        return report
    findings = [*report["findings"], finding]
    return {**report, "passed": False, "quote_gate": "ran", "findings": findings,
            "rejection_evidence": get_segment_rejection_evidence(
                source_text, entries, findings, quote_analysis=analysis)}


def _validate_segment_quality(source_text, entries, quote_analysis=None, *,
                              quoted_must_be_spoken=True,
                              unquoted_must_be_narrator=True, source_cut=None, auto_quote_roles=False,
                              model_system=False):
    """Fidelity gate for pass 1 output [{type, text}]. Same recall/trigram math
    as the single-pass gate. The book can opt in to SYSTEM as a third type."""
    findings = []
    if not isinstance(entries, list) or not entries:
        report = _report(0, 0, 0.0, 0.0, 0.0,
                         [{"code": "missing_entries", "message": "Response contains no entries."}])
        report["rejection_evidence"] = get_segment_rejection_evidence(source_text, [], report["findings"])
        return report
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
        if not is_segment_type_allowed(entry.get("type"), model_system=model_system):
            findings.append({"code": "invalid_type", "entry_number": number,
                             "value": entry.get("type"),
                             "message": ("Each entry's type must be NARRATOR, SPOKEN or SYSTEM." if model_system
                                         else "Each entry's type must be NARRATOR or SPOKEN.")})
        text = str(entry.get("text") or "")
        if not text.strip():
            findings.append({"code": "empty_text", "entry_number": number,
                             "message": "Entry contains no speakable text."})
        output_parts.append(text)

    system_rows = model_system and any(is_model_system_row(row, True) for row in entries)
    gate_source = source_text
    if system_rows:
        analysis = quote_analysis or analyze_outer_quote_regions(source_text, auto_quote_roles=auto_quote_roles)
        quote_analysis = get_system_quote_analysis(source_text, entries, analysis, auto_quote_roles=auto_quote_roles)
        views = get_system_mask_views(quote_analysis)
        if len(views) > 1:
            reports = [validate_segment_quality(
                source_text, entries, view, quoted_must_be_spoken=quoted_must_be_spoken,
                unquoted_must_be_narrator=unquoted_must_be_narrator, source_cut=source_cut,
                auto_quote_roles=auto_quote_roles, model_system=model_system) for view in views]
            return next((report for report in reports if not report["passed"]), reports[0])
        gate_source = quote_analysis.get("system_masked_source", source_text)
        # Fail closed: a row whose stray marks cannot be found is never read
        # with its marks as written (#3130).
        findings.extend({"code": "system_marks_unverified", "entry_number": number + 1,
                         "message": "This SYSTEM row has too many unpaired quote marks to check."}
                        for number in quote_analysis.get("system_unverified_rows", ()))
    source_tokens = tokens(source_text)
    label_regions = None
    if any(isinstance(entry, dict) and entry.get("source_label") for entry in entries):
        label_regions = (quote_analysis or analyze_outer_quote_regions(source_text)).get("regions", [])
        label_source = _get_label_rewritten_source(entries, label_regions)
        if label_source is not None:
            source_tokens = tokens(label_source)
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
    # `auto_quote_roles` is the policy of an Auto run's segment gate: only Auto
    # segmentation passes one.
    analysis = quote_analysis
    if get_auto_quote_gate_policy("auto", quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles):
        analysis = quote_analysis or analyze_outer_quote_regions(source_text, auto_quote_roles=auto_quote_roles)
        spans, freed = _get_auto_quote_gate_spans(gate_source, analysis, auto_quote_roles)
        if is_attached_auto_quote_policy(auto_quote_roles):
            quote_analysis = analysis
    else:
        spans = None
    known_evidence = ()
    if spans:
        quote_gate = "ran"
        continuations = analysis.get("auto_quote_continuations", ())
        quote_findings = []
        end, stop = _walk_auto_quote_rows(source_text, entries, spans, 0, continuations, model_system=model_system,
                                          freed_speech=freed,
                                          hidden=_get_system_hidden_marks(source_text, gate_source))
        if end != len(entries):
            # #2759: number the row the rejection evidence (#2758) names, so the
            # warning, the retry and the log name one row. The record is kept
            # for the log. Entry 1 remains when the evidence names no row.
            message = "Preserve the source text and order, keeping spoken quotations separate from narration."
            auto_quote_evidence = get_segment_finding_evidence(
                source_text, entries, {"code": "quote_region_misclassified", "message": message},
                auto_quote_spans=spans, auto_quote_continuations=continuations,
                auto_stop=(stop or (end, None)) if model_system else None)
            quote_findings = [{"code": "quote_region_misclassified",
                               "entry_number": auto_quote_evidence["entry_number"] or 1, "message": message}]
            known_evidence = ((quote_findings[0], auto_quote_evidence),)
        if not quote_findings:
            # Exact positional matching established the roles of all source
            # occurrences, including repeated terms and model-resolved spans.
            quote_analysis = {**(quote_analysis or {}), "regions": entries}
    else:
        if system_rows:
            mismatch = _get_model_system_mismatch(source_text, source_tokens, entries, quote_analysis)
            if mismatch is not None:
                findings.append({"code": "segment_text_mismatch", "entry_number": mismatch,
                                 "message": "Keep the exact source text in order."})
        quote_findings, quote_gate = _quote_region_findings(
            gate_source, entries, quote_analysis, model_system=model_system,
            quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator)
    findings.extend(quote_findings)
    if label_regions is not None and not any(f["code"] == "quote_region_misclassified" for f in findings):
        label_mismatch, _ = _get_source_label_mismatch(entries, label_regions, model_system=model_system)
        if label_mismatch is not None:
            findings.append({
                "code": "quote_region_misclassified",
                "entry_number": label_mismatch + 1,
                "message": "Preserve the source text and order, keeping spoken quotations separate from narration.",
            })
    if source_cut is not None:
        findings.append(source_cut)
    findings.extend(_introduced_character_findings(
        gate_source, output_text, entries, quote_analysis=quote_analysis,
        quoted_must_be_spoken=quoted_must_be_spoken,
        unquoted_must_be_narrator=unquoted_must_be_narrator))
    report = _report(sc, oc, recall, trigram, ratio, findings,
                     quote_gate=quote_gate)
    report["missing_source_spans"] = missing_runs
    if findings:
        report["rejection_evidence"] = get_segment_rejection_evidence(
            source_text, entries, findings, auto_quote_spans=spans,
            auto_quote_continuations=analysis.get("auto_quote_continuations", ()) if spans else (),
            quote_analysis=quote_analysis, missing_source_spans=missing_runs, known_evidence=known_evidence)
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


# Step 1 rejection evidence (#2758). The log names the rule, the row and the
# source text behind each rejection. No gate reads it: it only describes a
# decision validate_segment_quality already made. The Auto quote finding takes
# its entry number from it (#2759), so that number also reaches the retry.
SEGMENT_EVIDENCE_SPAN_CHARS = 80
# Per-row quote findings enforce the control that applies to the row's type
# (see enforce_entry in _quote_region_findings).
_ROW_QUOTE_CODES = frozenset({"quote_region_misclassified", "mixed_quote_region",
                              "crosses_quote_boundary"})
# Whole-chunk quote checks that report entry 1 whatever row broke them.
_CHUNK_QUOTE_RULES = frozenset({"unresolved_single_boundary", "displayed_object",
                                "sibling_regions"})
_COVERAGE_CODES = frozenset({"low_source_token_recall", "low_ordered_trigram_recall",
                             "output_source_ratio", "missing_source_run"})


def get_segment_rejection_evidence(source_text, entries, findings, *, auto_quote_spans=None,
                                   auto_quote_continuations=(), quote_analysis=None,
                                   missing_source_spans=None, known_evidence=()):
    """-> one evidence record per finding, in finding order.

    `known_evidence` holds `(finding, record)` pairs already computed for some
    of `findings` (the Auto quote finding, #2759). Those records are reused.
    """
    return [next((record for known, record in known_evidence if known is finding), None)
            or get_segment_finding_evidence(
                source_text, entries, finding, auto_quote_spans=auto_quote_spans,
                auto_quote_continuations=auto_quote_continuations,
                quote_analysis=quote_analysis, missing_source_spans=missing_source_spans)
            for finding in findings]


def get_segment_finding_evidence(source_text, entries, finding, *, auto_quote_spans=None,
                                 auto_quote_continuations=(), quote_analysis=None,
                                 missing_source_spans=None, auto_stop=None):
    """-> {rule, check, entry_number, entry_type, span, offset} for one finding.

    `rule` is the quote control a row broke (quoted_must_be_spoken,
    unquoted_must_be_narrator), else the check's own name. `span` is at most
    SEGMENT_EVIDENCE_SPAN_CHARS characters and `offset` is its character offset
    in the chunk; either is None when the finding has no place in the source.
    """
    source_text = source_text if isinstance(source_text, str) else ""
    entries = entries if isinstance(entries, list) else []
    code = finding.get("code")
    rule = finding.get("rule")
    number = finding.get("entry_number")
    span = offset = None
    counted = {}
    walked = False
    if code == "quote_region_misclassified" and auto_quote_spans and rule is None:
        # The Auto gate compares every row at once. Its finding's entry number
        # comes from this walk (#2759).
        rule = "auto_quote_roles"
        walked = True
        if auto_stop is not None:
            # The ordinary diagnostic walk would blame the first SYSTEM row.
            number, offset = auto_stop[0] + 1, auto_stop[1]
        else:
            number, offset = _get_first_role_divergence(
                entries, _get_auto_span_words(source_text, auto_quote_spans, auto_quote_continuations))
        if number is None:
            # The word walk does not model row spacing, and it passes over rows
            # that hold no words. The gate's own row walk names the row where
            # it stopped (#2792).
            end, stop = _walk_auto_quote_rows(source_text, entries, auto_quote_spans, 0, auto_quote_continuations)
            if stop is not None:
                number, offset = stop[0] + 1, stop[1]
            elif end is not None and end < len(entries):
                number = end + 1
    elif rule in _CHUNK_QUOTE_RULES:
        walked = True
        regions = (quote_analysis or analyze_outer_quote_regions(source_text)).get("regions") or []
        number, offset = _get_first_role_divergence(entries, _get_region_words(source_text, regions))
    elif code == "output_source_ratio" and _is_above(finding.get("value"), finding.get("maximum")):
        # Extra text, not missing text: name the row that adds the most unsourced words.
        number = _get_unsourced_entry_number(source_text, entries)
    elif code in _COVERAGE_CODES:
        number = None
        offset = _get_missing_run_offset(source_text, missing_source_spans)
    elif code == "unresolved_source_cut":
        offset = max(0, len(source_text) - SEGMENT_EVIDENCE_SPAN_CHARS)
    elif code == "source_unsupported_duplicate":
        number = (finding.get("entry_numbers") or [None])[-1]
        details = finding.get("details") or {}
        if "phrase" in details:
            # #2807: the log names what was counted, not only the row, and
            # spells the phrase as the message does.
            counted = {"phrase": details.get("display_phrase", details["phrase"]),
                       **{key: details.get(key) for key in ("source_occurrences", "output_occurrences")}}
    elif code in ("unsupported_cyrillic", "unsupported_unicode_character"):
        characters = [item["character"] if isinstance(item, dict) else item
                      for item in finding.get("characters") or []]
        number = next((index for index, entry in enumerate(entries, 1)
                       if isinstance(entry, dict)
                       and any(char in str(entry.get("text") or "") for char in characters)), None)
        span = "".join(characters)[:SEGMENT_EVIDENCE_SPAN_CHARS] or None
    elif code == "literal_source_word_mismatch":
        expected = (finding.get("details") or {}).get("expected")
        span = expected[:SEGMENT_EVIDENCE_SPAN_CHARS] if isinstance(expected, str) else None
    entry = (entries[number - 1] if type(number) is int and 0 < number <= len(entries)
             else None)
    entry_type = entry.get("type") if isinstance(entry, dict) else None
    if rule is None:
        rule = (("quoted_must_be_spoken" if entry_type == "NARRATOR"
                 else "unquoted_must_be_narrator")
                if code in _ROW_QUOTE_CODES and entry is not None else code)
    entry_text = str(entry.get("text") or "") if isinstance(entry, dict) else None
    if span is None and offset is not None and offset < len(source_text):
        span = source_text[offset:offset + SEGMENT_EVIDENCE_SPAN_CHARS]
    elif span is None and entry_text is not None:
        span = entry_text[:SEGMENT_EVIDENCE_SPAN_CHARS]
        if offset is None and not walked:
            # A row walk that names no offset found the row past the source's
            # end. Any other row is placed after the rows before it (#2782),
            # else at its first copy: a repeated row points at the text it repeats.
            offset = _find_row_offset(source_text, entry_text, _get_placed_rows_end(source_text, entries[:number - 1]))
            if offset is None:
                offset = _find_row_offset(source_text, entry_text)
    return {"rule": rule, "check": code,
            "entry_number": number if entry is not None else None,
            "entry_type": entry_type if isinstance(entry_type, str) else None,
            "span": span, "offset": offset, **counted}


def _find_row_offset(source_text, text, start=0):
    """First offset of a row's text in the chunk at or after `start`, with or without its quote marks.

    A row that is not verbatim in the chunk is placed at its first source
    word: the longest run of its opening words (two to six) found in order.
    One word alone is not evidence: a row the source does not hold can open
    with a word the chunk happens to contain.
    """
    placed = _place_row(source_text, text, start)
    return placed[0] if placed else None


def _place_row(source_text, text, start=0):
    """-> (offset, end) of `_find_row_offset`'s placement, or None."""
    for candidate in (text.strip(), text.strip().strip("".join(_QUOTE_CHARS)).strip()):
        if candidate:
            offset = source_text.find(candidate, start)
            if offset != -1:
                return offset, offset + len(candidate)
    words = _ROW_WORDS.findall(text)[:6]
    for count in range(len(words), 1, -1):
        match = re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, words[:count]))).search(source_text, start)
        if match:
            return match.start(), match.end()
    return None


def _get_placed_rows_end(source_text, entries):
    """-> where the last of `entries` that `_place_row` places in order ends, or 0 (#2782).

    A row that cannot be placed leaves the position where it was.
    """
    end = 0
    for entry in entries:
        placed = _place_row(source_text, str(entry.get("text") or "") if isinstance(entry, dict) else "", end)
        if placed:
            end = placed[1]
    return end


_ROW_WORDS = re.compile(r"\w+(?:['’-]\w+)*")


def _is_above(value, maximum):
    return (isinstance(value, (int, float)) and isinstance(maximum, (int, float))
            and value > maximum)


def _get_unsourced_entry_number(source_text, entries):
    """-> the number of the row with the most words the source cannot supply, or None.

    Source words are used up in row order, so a repeated row counts as unsourced.
    """
    available = Counter(tokens(source_text))
    best, best_count = None, 0
    for number, entry in enumerate(entries, 1):
        extra = 0
        for token in tokens(str(entry.get("text") or "") if isinstance(entry, dict) else ""):
            if available[token] > 0:
                available[token] -= 1
            else:
                extra += 1
        if extra > best_count:
            best, best_count = number, extra
    return best


def _get_auto_span_words(source_text, spans, continuations=()):
    """Source words with the role the Auto gate requires:
    (word, role, offset, optional, opens_speech).

    A span's own delimiters are optional because a SPOKEN row drops them and a
    NARRATOR mention keeps them. So are the marks that reopen a continued speech
    (`auto_quote_continuations`), which the gate also skips. A None role accepts
    either type. A spoken span must open a new row, so its first word carries
    opens_speech.
    """
    words, position = [], 0
    for start, end, role in spans:
        words.extend((match.group(), "NARRATOR", match.start(), False, False)
                     for match in _AUTO_WORDS.finditer(source_text, position, start))
        inner = [match for match in _AUTO_WORDS.finditer(source_text, start, end + 1)]
        first = next((match.start() for match in inner if match.start() not in (start, end)), None)
        words.extend((match.group(), role, match.start(),
                      match.start() in (start, end) or match.start() in continuations,
                      match.start() == first) for match in inner)
        position = end + 1
    words.extend((match.group(), "NARRATOR", match.start(), False, False)
                 for match in _AUTO_WORDS.finditer(source_text, position))
    return words


def _get_region_words(source_text, regions):
    """Source words with the role of the analysis region holding them.

    Text between regions (the quote marks) is optional. Words after a region
    that cannot be located in order are left out.
    """
    words, position = [], 0
    for region in regions:
        text = str(region.get("text") or "") if isinstance(region, dict) else ""
        start = source_text.find(text, position) if text else -1
        if start == -1:
            break
        words.extend((match.group(), None, match.start(), True, False)
                     for match in _AUTO_WORDS.finditer(source_text, position, start))
        words.extend((match.group(), region.get("type"), match.start(), False, False)
                     for match in _AUTO_WORDS.finditer(source_text, start, start + len(text)))
        position = start + len(text)
    return words


def _get_first_role_divergence(entries, expected):
    """-> (entry_number, offset) where the rows first leave the expected words or roles.

    The offset is None when a row runs past the end of the source (#2782).
    (None, None) when the words and roles agree throughout: the gate then
    refused something this walk does not model, such as row spacing.
    """
    output = [(match.group(), entry.get("type"), number)
              for number, entry in enumerate(entries, 1) if isinstance(entry, dict)
              for match in _AUTO_WORDS.finditer(str(entry.get("text") or ""))]
    cursor = 0
    for word, role, offset, optional, opens_speech in expected:
        if (opens_speech and 0 < cursor < len(output) and output[cursor][1] == "SPOKEN"
                and output[cursor][2] == output[cursor - 1][2]):
            return output[cursor][2], offset
        if (cursor < len(output) and output[cursor][0] == word
                and (role is None or output[cursor][1] == role)):
            cursor += 1
        elif not optional:
            return (output[cursor][2] if cursor < len(output) else len(entries) or None), offset
    if cursor < len(output):
        return output[cursor][2], None
    return None, None


def _get_missing_run_offset(source_text, missing_source_spans):
    """Offset of the largest missing run's first words, matched case-insensitively."""
    preview = ((missing_source_spans or [{}])[0].get("preview") or "").split()[:6]
    if not preview:
        return None
    match = re.search(r"\W*".join(map(re.escape, preview)), source_text, re.IGNORECASE)
    return match.start() if match else None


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
            from validation_reporting import get_log_safe_value
            # A model index is never a speaker label, even if it looks like one.
            shown = get_log_safe_value(n, allow_label=False)
            return False, f"entry has a missing or out-of-range index n={shown}", None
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
    r"(?:(?:이시다|이셨다|이셔서|이시며|이시고|이시라|이신|이시|인)|"
    r"(?:께서|에게서|에게|한테서|한테|으로부터|로부터|으로|부터|까지|보다|처럼|하고|이랑|마저|조차|라고|이라|라서|여서|이다|였다|[이가은는을를의에도만로와과랑야아께])?"
    r"[은는도만]?)"
)
# A consonant-final given name can insert 이 before a particle.
# Keep this distinct from the subject particle 이 and the honorifics above.
_KOREAN_EPENTHETIC_SUFFIX_RE = re.compile(
    r"이(?:께서|에게서|에게|한테서|한테|로부터|부터|까지|보다|처럼|하고|마저|조차|라고|라서|여서|였다|[가를의에로와랑야께])[은는도만]?"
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
# Compare titles only during attribution. These are not speaker aliases or
# additional sentence-splitting abbreviations.
_ALIAS_TITLES = {"doctor": "dr", "mister": "mr", "missus": "mrs", "saint": "st"}
_COMPARABLE_TAG_TITLES = DOTTED_TITLE_PREFIXES.union(_ALIAS_TITLES.values())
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

    Narrator admission sets flexible_whitespace to accept any nonempty
    whitespace run between parts. Roster and Pass 2 keep literal spacing.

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
    # A single syllable plus 이 can be an ordinary noun such as 길이.
    batchim = bool(len(name) >= 2 and "가" <= name[-2] <= "힣" and "가" <= name[-1] <= "힣"
                   and (ord(name[-1]) - ord("가")) % 28)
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
            tail = (batchim and _KOREAN_EPENTHETIC_SUFFIX_RE.match(source_text, end)
                    or _KOREAN_SUFFIX_RE.match(source_text, end))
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


# Nominative ending -> independent inflections and forms needing corroboration.
# Александра, Александру and Александре can all refer to Александра.
# Keep the direct Мария -> Марию match for -ия names (#3072).
_RUSSIAN_CASE_ENDINGS = {
    "ия": (("ии", "ию", "ией", "иею"), ()),
    "ий": (("ием",), ("ия", "ии", "ию")),
    "а": (("ы", "ой", "ою"), ("и", "у", "е")),
    "я": (("и", "е", "ю", "ей", "ею", "ёй", "ёю"), ()),
    "й": (("ем",), ("я", "ю", "е")),
    "ь": (("ем", "ью"), ("я", "ю", "е", "и")),
    "": (("ом",), ("а", "у", "е")),
}


def _get_name_attestation_pattern(name):
    """Match whole forms in the original text so case and offsets survive."""
    if re.fullmatch("[а-яё]{3,}", name, re.IGNORECASE):
        lower = name.lower()
        ending = lower[-2:] if lower.endswith(("ия", "ий")) else lower[-1]
        if ending in "бвгджзклмнпрстфхцчшщ":
            ending = ""
        if ending in _RUSSIAN_CASE_ENDINGS:
            stem = lower.removesuffix(ending)
            cases, shared = _RUSSIAN_CASE_ENDINGS[ending]
            forms = [ending, "(?P<inflected>" + "|".join(cases) + ")"]
            if shared:
                forms.append("(?P<shared>" + "|".join(shared) + ")")
            return stem + "(?:" + "|".join(forms) + ")"
    # re.IGNORECASE cannot expand a single sharp s to two letters.
    return re.sub("ss|ß", "(?:ss|ß)", re.escape(name), flags=re.IGNORECASE)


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
    # seriesb03 characters - Bri-chan (55 mentions), Zodiac-kun, Barbara-sensei -
    # as inventions, which is every honorific-suffixed name in a translated work.
    occurrences = list(re.finditer(r"(?<!\w)" + _get_name_attestation_pattern(name) + r"(?!\w)",
                                   source_text, re.IGNORECASE))
    # Inflections add positive evidence only. Lowercase uses of the literal
    # name still count against it. Shared forms need another capitalized form.
    capitalized = lowercase = shared = 0
    for found in occurrences:
        if found.group()[:1].isupper():
            capitalized += 1
            if found.lastgroup == "shared":
                shared += 1
        elif found.lastgroup is None:
            lowercase += 1
    if shared and shared == capitalized:
        return NAME_ATTESTATION_UNATTESTED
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


def _build_combining_mark_class():
    """Return a regex character-class body for Unicode combining marks (Mn/Mc/Me) (#3417)."""
    ranges = []
    start = end = None
    for lo, hi in ((0x0300, 0x20000), (0xE0100, 0xE01F0)):
        for cp in range(lo, hi):
            if unicodedata.category(chr(cp)) in ("Mn", "Mc", "Me"):
                if start is None:
                    start = end = cp
                elif cp == end + 1:
                    end = cp
                else:
                    ranges.append((start, end))
                    start = end = cp
    if start is not None:
        ranges.append((start, end))
    return "".join(chr(a) if a == b else f"{chr(a)}-{chr(b)}" for a, b in ranges)


_SILENT_IN_WORD = "".join(SILENT_WORD_CHARACTERS)
_COMBINING_MARK_CHARS = _build_combining_mark_class()
_TAG_WORD = r"[^\W\d_][\w’'" + _SILENT_IN_WORD + _COMBINING_MARK_CHARS + r"-]*"
# _TAG_DOTTED_TITLE is defined above from DOTTED_TITLE_PREFIXES (#2386, Rule 15).
# St. may also introduce a direct tag, but only with a titled match.
_TAG_ALIAS_TITLE = r"st\."
_DOTTED_TITLE_START = re.compile(rf"^(?:{_TAG_DOTTED_TITLE}|{_TAG_ALIAS_TITLE})[ \t]", re.IGNORECASE)
# A name is never a bare known dotted title. When the words after "Mr. Vale"
# do not complete a tag ("says Mr. Vale with the air of a man,"), the matcher
# used to back off to the bare title and read "Mr" as the whole name, with
# the title's period as the tag's full stop. A period after any other word
# ("says Kit. Vale left.") still ends the sentence. A later word may still
# end at a title's period: "Mr. and Mrs" names two people, does not resolve,
# and so keeps the quotation's own-tag abstention.
# After a title, St. belongs to the name. Do not stop at "Mr. St".
_TAG_ST_NAME = (rf"(?:{_TAG_DOTTED_TITLE}|{'|'.join(sorted(_ALIAS_TITLES))})[ \t]+"
                rf"{_TAG_ALIAS_TITLE}[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}?")
# Read through the initials before trying the shorter "Mrs. J".
_TAG_INITIALS = rf"(?:{_TAG_DOTTED_TITLE}|missus)[ \t]+(?:(?-i:[A-Z])\.[ \t]+)+{_TAG_WORD}"
_TAG_NAME = (rf"(?:{_TAG_ST_NAME}|{_TAG_INITIALS}|(?:{_TAG_DOTTED_TITLE}[ \t]+)?(?!{_TAG_DOTTED_TITLE}[ \t])"
             rf"{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,3}}?)")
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
# The subject and reporting verb must belong to this quotation; a tag in a
# preceding sentence or beside a neighbouring quote cannot lend its role.
_AUTO_SPEECH_LEAD = re.compile(
    rf"\b{_REPORTING_SUBJECT}\s+(?i:{_AUTO_SPEECH_VERB})\b\s*[,:]?\s*$")
_AUTO_REPORTING_VERB = rf"(?:{_SOURCE_TAG_VERBS}|yelled|yells)"
_AUTO_REPORTED_LEAD = re.compile(
    rf"\b{_REPORTING_SUBJECT}\s+(?i:{_AUTO_REPORTING_VERB})\s*[,:]\s*$")
_AUTO_SPEECH_TAIL = re.compile(
    rf"^\s*[,;:]?\s*(?:{_REPORTING_SUBJECT}\s+(?i:{_AUTO_REPORTING_VERB})"
    rf"|(?i:{_AUTO_REPORTING_VERB})\s+{_REPORTING_SUBJECT})(?=\s*[,.;:!?]|\s*$)")
# Unicode words and explicit nominal subjects share the same bounded tag
# grammar on both sides of the quote. Require the verb at the clause edge.
_AUTO_TAG_SUBJECT = r"(?:(?i:the|an?)\s+(?:[\w’'-]+\s+){0,3}[\w’'-]+|[^\W\d_][\w’'-]*)"
_AUTO_TAG_ADVERB = r"(?:\s+[\w’'-]+ly)?"
_AUTO_READING = (r"reads?\s+(?:(?:the|an?|his|her|their)\s+(?:[\w’'-]+\s+){1,3})?"
                 r"(?:aloud|out\s+loud)(?:\s+from\s+(?:the|an?)\s+[\w’'-]+)?")
_AUTO_TAG_VERB = rf"(?i:{_AUTO_REPORTING_VERB}|{_AUTO_READING})"
_AUTO_SUBJECT_VERB = rf"(?P<subject>{_AUTO_TAG_SUBJECT}){_AUTO_TAG_ADVERB}\s+{_AUTO_TAG_VERB}{_AUTO_TAG_ADVERB}"
_AUTO_GROUNDED_LEAD = re.compile(rf"\b{_AUTO_SUBJECT_VERB}\s*[:,]?\s*$")
_AUTO_GROUNDED_TAIL = re.compile(
    rf"^\s*[,;:]?\s*(?:{_AUTO_SUBJECT_VERB}|{_AUTO_TAG_VERB}\s+(?P<inverted>{_AUTO_TAG_SUBJECT}){_AUTO_TAG_ADVERB})"
    rf"(?=\s*[,.;:!?]|\s*$)")
# A modifier has a following noun, which can itself govern a finite verb.
# A finite predicate directly after the closing mark instead has a quoted subject.
_AUTO_AUXILIARY = rf"(?:{_MODAL}|will|shall|can|must|is|are|was|were|had|has)"
_AUTO_FINITE_VERB = rf"(?:{_HISTORY_PAST_VERB}|{_AUTO_AUXILIARY}|stuck|rang|broke|shut|hung|lay)"
_AUTO_FINITE_PREDICATE = re.compile(rf"^\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}{_AUTO_FINITE_VERB}\b", re.I)


def _compile_auto_modified_noun(location):
    return re.compile(
        rf"^\s+{_AUTO_NOMINAL}(?:\s+{location})?\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
        rf"(?:{_AUTO_FINITE_VERB}|(?!as\b|across\b)[\w'-]+s)\b", re.I)


_AUTO_MODIFIED_NOUN = {
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_QUALIFIED_LOCATION),
}
_AUTO_MODIFIED_NOUN[True] = _AUTO_MODIFIED_NOUN[GOVERNING_AUTO_QUOTE_ROLES]
_AUTO_MODIFIED_NOUN[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[BOUND_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIME_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[READING_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_OBJECT_PHRASE = rf"^\s+{_AUTO_NOMINAL}(?:\s+{_AUTO_LOCATION})?"
_AUTO_OBJECT_END = re.compile(rf"{_AUTO_OBJECT_PHRASE}(?=\s*[,.;!?]|\s*$)", re.I)
_AUTO_POSSESSIVE_OBJECT = re.compile(
    rf"{_AUTO_OBJECT_PHRASE}(?=\s*(?:[,.;!?]|\b(?:and|or)\b)|\s*$)",
    re.I,
)
_AUTO_ATTACHED_SUBJECT = rf"(?:(?i:the|an?)\s+{_AUTO_NOMINAL}|[^\W\d_][\w’'-]*)"
# A second predicate needs a clause boundary or a complement. Otherwise a
# participle inside the location ("in the newly painted hall") looks finite.
_AUTO_NOUN_PREDICATE = re.compile(
    rf"(?:\s+{_AUTO_QUALIFIED_LOCATION})?\s+(?:(?:{_AUTO_MODIFIER}|never)\s+){{0,2}}"
    rf"(?:{_AUTO_AUXILIARY}\b|(?:{_AUTO_FINITE_VERB}|fades?|die[sd]?|stops?)\b"
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_LOCATION_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our)\b))", re.I)


# Match the subject's own qualifiers before asking which predicate follows.
# A relative or reduced relative can locate both a sign and a sound noun.
_AUTO_CLAUSE_WORD = rf"(?!(?i:where|when)\b){_AUTO_COMMON_WORD}"
_AUTO_CLAUSE_NOMINAL = rf"{_AUTO_CLAUSE_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_CLAUSE_WORD}){{0,3}}?"
_AUTO_DETERMINER = r"(?:the|an?|this|that|my|your|his|her|our|their|[\w’'-]+[’']s)"


class _AutoReadingGrammar(NamedTuple):
    lead: re.Pattern
    tail: re.Pattern
    subject: re.Pattern
    sound: re.Pattern
    inverted: re.Pattern | None
    audible_location: re.Pattern | None


_AUTO_DISTINCT_READER = r"(?:another|(?:an?|the)\s+(?:second|different|other)|other)"
_AUTO_PERSONAL_READER = r"(?:he|she|they|we|you|I)"
_AUTO_CONJUNCTION = re.compile(r"\s+and\s+", re.I)


_AUTO_COMPOUND_SPATIAL_PREPS = (
    r"in\s+front\s+of|on\s+top\s+of|next\s+to|close\s+to|near\s+to|out\s+of|off\s+of|"
    r"across\s+from|away\s+from|far\s+from|outside\s+of|inside\s+of|ahead\s+of|back\s+of"
)
_AUTO_CLAUSE_PREPS = rf"(?:{_AUTO_PLACEMENT_PREP}|through|across|into|to)"
_AUTO_READING_PREPS = rf"(?:{_AUTO_CLAUSE_PREPS}|beyond|opposite|alongside|underneath|within|past|against)"
_AUTO_BOUND_SINGLE_PREPS = (
    rf"{_AUTO_READING_PREPS}|around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down|with|without"
)
_AUTO_BOUND_PREPS = rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_BOUND_SINGLE_PREPS})"
_AUTO_SPATIAL_MODIFIER = (
    r"(?:right|just|directly|immediately|midway|halfway|partway|high|low|deep|far|"
    r"close|near|straight|squarely|flat|flush|back|out|over|down|up|away|well|clear)"
)
_AUTO_IRREGULAR_PARTICIPLE = (
    r"begun|bent|blown|borne|bound|broken|brought|built|burnt|cast|caught|chosen|clad|"
    r"clung|cut|dealt|done|drawn|driven|fallen|felt|flung|found|frozen|given|gone|grown|"
    r"held|hewn|hidden|hit|hung|kept|knelt|known|laid|lain|led|left|lent|let|lit|lost|"
    r"made|meant|met|paid|put|ridden|risen|rung|run|said|seen|sent|set|sewn|shaken|"
    r"shown|shrunk|shut|slept|slung|sown|spoken|spent|split|spread|stood|stricken|strung|"
    r"stuck|sung|sunk|swept|swung|taken|taught|thrown|thrust|told|torn|wept|worn|woven|"
    r"wound|written|wrung"
)
_AUTO_HISTORY_PAST_IRREGULAR = (
    r"began|built|came|chose|fell|found|gave|got|grew|kept|led|left|lost|made|met|put|"
    r"ran|rose|said|saw|sent|set|sold|spent|stood|took|told|went|won|wrote"
)
_AUTO_BOUND_PAST_IRREGULAR = (
    rf"{_AUTO_HISTORY_PAST_IRREGULAR}|woke|shook|struck|held|drew|blew|flew|knew|threw|"
    r"heard|felt|meant|brought|caught|taught|thought|fought|sought|spread|split|swept|"
    r"crept|leapt|sank|shrank|stung|swung|clung|flung|wore|tore|bore|rode|stole|froze|"
    r"spoke|drove|slew|rang|broke|shut|hung|lay|stuck|"
    r"seemed|appeared|remained|sounded|proved|became|persisted|lasted|lingered|continued|"
    r"failed|ceased|stopped|faded|died|subsided|diminished|reverberated|resounded"
)
_AUTO_BOUND_SOUND_PRESENT = (
    r"fade|die|stop|reverberate|resound|reach|wake|carry|keep|trouble|bother|disturb|"
    r"startle|frighten|unsettle|shake|linger|grow|seem|remain|continue|fail|drift|bounce|travel"
)
_AUTO_BOUND_PREDICATE_LOOKAHEAD = (
    rf"(?=\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    r"away|out|off|down|up|back|far|long|and|but|or|until|before|after|while|as|when|where|"
    r"that|this|these|those|the|an?|my|your|his|her|its|their|our|us|them|me|him|it|"
    r"each|every|everyone|everybody|someone|somebody|anyone|anybody|no\s+one|nobody|nothing|"
    r"all|both|many|few|some|most|none|himself|herself|themselves|itself|ourselves)\b))"
)
_AUTO_READING_HEAD = (
    r"(?:words?|warning|notice|message|line|lines|order|rule|phrase|text|slogan|motto|"
    r"inscription|decree|command|instructions?|announcement|posting|sign|placard|plaque|"
    r"board|card|page|passage)"
)
_AUTO_READING_CONTENT = (
    r"(?:(?:the|this|that|those|these|each|every)\s+"
    r"(?:(?!(?:other|another|next|earlier|previous|later|different|second|closing)\b)[a-z]+\s+)?"
    rf"{_AUTO_READING_HEAD}|it|them)"
)
_AUTO_READING_COUNT = rf"(?:[1-9]\d*|{'|'.join(sorted(_NUMBER_WORDS - {'zero'}))})"
_AUTO_COUNTED_REFERENCE = re.compile(
    rf"\b(?P<lead>(?:these|those|that|this)\s+(?:[a-z]+\s+)?){_AUTO_READING_COUNT}\s+"
    rf"(?=(?:[a-z]+\s+)?{_AUTO_READING_HEAD}\b)", re.I)


def _compile_auto_reading_grammar(prepositions, manner, finite_predicate, *, current=False, bound=False,
                                  reader_event=False, adjacent=False):
    nominal = _AUTO_CLAUSE_NOMINAL
    determiner = rf"(?:{_AUTO_DISTINCT_READER}|one|{_AUTO_DETERMINER})" if adjacent else _AUTO_DETERMINER
    subject_start = rf"{determiner}\s+[\w’'\s-]+?"
    participle = rf"(?:{_AUTO_FINITE_VERB}|[\w'-]+ing)"
    if bound:
        excluded = (
            rf"{_AUTO_BOUND_SINGLE_PREPS}|between|but|as|while|though|because|for|or|"
            r"until|before|after|since|when|where|that|which|who"
        )
        word = rf"(?!(?i:{excluded})\b){_AUTO_CLAUSE_WORD}"
        nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
        if reader_event:
            nominal = rf"{word}(?:\s+(?:(?:and|or)\s+)?(?=(?-i:[a-z])){word}){{0,4}}?"
        subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
        participle_verb = rf"(?:[a-z]+ed|{_AUTO_IRREGULAR_PARTICIPLE}|[\w'-]+ing)"
        participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle_verb}(?:\s+{_AUTO_MODIFIER})?"
        loc_det = r"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)"
        loc_name = r"(?-i:[A-Z])[\w’'-]*(?:\s+(?-i:[A-Z])[\w’'-]*)?"
        loc_of = rf"(?:\s+of\s+(?:{loc_det}\s+)?{nominal})?"
        endpoint = rf"(?:{loc_det}\s+{nominal}{loc_of}|{loc_name}|him|her|them|it|us|me)"
        place = (
            rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|"
            rf"(?i:{prepositions})\s+(?:{endpoint}|above|below|outside|inside|upstairs|downstairs|behind|within)|"
            r"above|below|outside|inside|overhead|nearby)"
        )
        location = rf"(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}{place}"
        rel_verb = rf"(?:{_AUTO_AUXILIARY}|did|does|do)\s+(?:not\s+)?[a-z]+|{_AUTO_BOUND_PAST_IRREGULAR}|[a-z]+ed"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{rel_verb})"
            rf"(?:\s+(?:{location}|{endpoint}))?"
        )
        loc_step = rf"(?:{participle}\s+)?{location}"
        placement = rf"(?:{loc_step}(?:\s+{loc_step}){{0,2}}(?:\s+{relative})?|{relative})"
    else:
        if current:
            word = rf"(?!(?:but|as|while|though|because|for|or)\b){_AUTO_CLAUSE_WORD}"
            nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
            subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
            participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle}"
        place = _get_auto_location_pattern(nominal, prepositions)
        if current:
            # "between the sign and the gate" is one location. Only an "and"
            # outside that location can introduce a second reading subject.
            endpoint = rf"(?:(?:the|an?|his|her|their|our)\s+{nominal}|him|her|them|it|us|me)"
            place = (rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|{place}|"
                     rf"{prepositions}\s+(?:him|her|them|it|us|me)|above|below|outside|inside|overhead|nearby)")
        location = rf"(?:(?:right|just|directly|immediately)\s+)?{place}"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{_AUTO_AUXILIARY}\s+)?{_AUTO_FINITE_VERB}"
            rf"(?:\s+(?:{location}|(?:the|an?)\s+{_AUTO_CLAUSE_NOMINAL}))?")
        placement = (
            rf"(?:(?:{participle}\s+)?{location}"
            rf"(?:\s+{location})?(?:\s+{relative})?|{relative})")
    qualifier = rf"(?:\s+{placement}|\s*,\s*{placement}\s*,)"
    head = rf"(?:{_AUTO_COMMON_NOMINAL}|{_AUTO_PERSONAL_READER})" if current else _AUTO_COMMON_NOMINAL
    reader = rf"(?:\s+(?P<reader>{_AUTO_PERSONAL_READER}))?" if current else ""
    subject = re.compile(
        rf"(?:{determiner}\s+)?(?P<noun>{head})"
        rf"(?:\s+(?P<complement>{_AUTO_OF_PHRASE}))?(?P<qualifier>{qualifier})?{reader}"
        rf"(?={_AUTO_CONJUNCTION.pattern}|$)", re.I)
    manner_part = (
        rf"(?:\s+(?:{_AUTO_READING_CONTENT}\s+)?(?P<manner>{manner}))?"
        if bound else rf"(?:\s+(?P<manner>{manner}))?"
    )
    statement = (
        rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)"
        rf"(?:\s+both)?(?P<adverbs>{_AUTO_ADVERBS})(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?"
        rf"\s+(?P<verb>{_AUTO_DISPLAY_VERB}){manner_part}")
    lead = re.compile(rf"(?:^|[.!?;,:])\s*{statement}\s*[:,=]?\s*$", re.I)
    tail = re.compile(rf"^\s*,?\s*{statement}(?=\s*[.!?;]|\s*$)", re.I)
    sound_adv = (
        rf"(?:{_AUTO_MODIFIER}|never|soon|seldom|already|no\s+longer|just|only|even)"
        if bound else rf"(?:{_AUTO_MODIFIER}|never|soon)"
    )
    sound = re.compile(
        rf"^(?P<placement>{qualifier})?\s+(?:{sound_adv}\s+){{0,2}}"
        rf"(?P<verb>{finite_predicate})\b", re.I)
    inverted = audible_location = None
    if reader_event:
        audible_location = re.compile(
            rf"^\s+{location}(?:\s+{location}){{0,2}}(?=\s*(?:[.!?;,]|$)|"
            r"\s+(?:but|and|until|as|while|when|before|after|where|though|because)\b)", re.I)
        inverted = re.compile(
            rf"^\s*,?\s*(?P<verb>reads?){manner_part}\s+"
            rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)(?=\s*[.!?;]|\s*$)", re.I)
    return _AutoReadingGrammar(lead, tail, subject, sound, inverted, audible_location)


_AUTO_VOICED_MANNER = r"aloud|out\s+loud|(?:into|over|through)\s+(?:the|a)\s+microphone"
_AUTO_SOUND_FINITE = rf"{_AUTO_FINITE_VERB}|fade|die|stop|reverberate|resound"
_AUTO_SILENT_MANNER = r"silently|in\s+silence|to\s+(?:themselves|himself|herself)"
_AUTO_BOUND_SILENT_MANNER = rf"{_AUTO_SILENT_MANNER}|to\s+(?:myself|yourself|ourselves|itself)"
_AUTO_SOUND_AUXILIARY = (
    rf"{_AUTO_AUXILIARY}|cannot|did|does|do|have|should|need|"
    r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t"
)
_AUTO_NEGATED_PREDICATE = r"(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)"
_AUTO_BOUND_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|"
    rf"{_AUTO_NEGATED_PREDICATE}|[a-z]+ed{_AUTO_BOUND_PREDICATE_LOOKAHEAD}"
)
_AUTO_SOUND_LEXICAL_VERB = rf"(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|make|[a-z]+ed)"
_AUTO_LEXICAL_SOUND_COMPLEMENT = (
    rf"(?:(?!\s+(?:and|or)\b){_AUTO_BOUND_PREDICATE_LOOKAHEAD}|"
    rf"(?=\s+{_AUTO_SPATIAL_MODIFIER}\s+(?:before|after|as)\b))"
)
# In "faded and died away" both verbs govern a clause. In "lost and
# found counter" the second word still needs its noun head.
_AUTO_COORDINATED_SOUND_PREDICATE = (
    rf"(?=\s+(?:and|or)\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:{_AUTO_SOUND_AUXILIARY}\b|{_AUTO_SOUND_LEXICAL_VERB}\b{_AUTO_LEXICAL_SOUND_COMPLEMENT}))"
)
_AUTO_READER_EVENT_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_NEGATED_PREDICATE}|"
    rf"{_AUTO_SOUND_LEXICAL_VERB}(?:{_AUTO_LEXICAL_SOUND_COMPLEMENT}|{_AUTO_COORDINATED_SOUND_PREDICATE})"
)
# Require a predicate and its complement at the end of the sound clause.
# A bare verb-shaped modifier still needs a noun ("the old rose garden").
_AUTO_SOUND_CLAUSE_END = (
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_BOUND_SINGLE_PREPS}|for|as|until|while|when|before|after|and|but|"
    r"that\s+(?:day|night|morning|afternoon|evening))\b)"
)
_AUTO_SOUND_DEGREE = r"(?:(?:very|too|so|much|more|less|rather|quite|almost|[a-z]+ly)\s+){0,2}"
_AUTO_SOUND_STATE = (
    r"(?:silent|quiet|still|faint|dim|weak|strong|loud|soft|clear|distant|flat|hollow|"
    r"dead|cold|harsh|low|high|[a-z]+(?:er|est|ible|able|less|ful|ous|ish))"
)
_AUTO_SOUND_FREQUENCY = rf"(?:once|twice|thrice|(?:\d+|{'|'.join(sorted(_NUMBER_WORDS))}|several|many)\s+times)"


def _get_auto_frequency_predicate(frequency_verb):
    return (
        rf"{_AUTO_READER_EVENT_FINITE}|"
        # These finite forms cannot be attributive participles before a place head.
        r"went|became|grew|seemed|"
        rf"(?:fell|fall|go|grow|become|seem|appear(?:ed)?|remain(?:ed)?|"
        rf"sound(?:ed)?|turn(?:ed)?|stay(?:ed)?)\s+{_AUTO_SOUND_DEGREE}{_AUTO_SOUND_STATE}{_AUTO_SOUND_CLAUSE_END}|"
        rf"{frequency_verb}\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}"
    )


_AUTO_ADJACENT_FINITE = _get_auto_frequency_predicate(_AUTO_SOUND_LEXICAL_VERB)
_AUTO_GROUNDED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT})|{_AUTO_SOUND_LEXICAL_VERB})")
# A matrix sound verb can govern a frequency even after a landmark.
# Instrument and agent phrases can instead attach to a participle on that landmark.
_AUTO_SOUND_PAST = r"(?:bounced|drifted|travelled|traveled|carried|echoed|ricocheted|ricochetted|floated|rolled)"
_AUTO_SCOPED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|{_AUTO_SOUND_PAST})|{_AUTO_SOUND_LEXICAL_VERB})")
_AUTO_LANDMARK_PARTICIPLE = re.compile(
    rf"^(?!(?:{_AUTO_SOUND_PAST}|{_AUTO_BOUND_PAST_IRREGULAR})\b)[a-z]+ed\s+(?:by|with)\s+(?:[\w'-]+\s+){{1,5}}{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
# Sound and manner complements support a matrix predicate. A passive
# landmark such as "the screen carried by a porter" licenses a local agent.
_AUTO_SOUND_ADJUNCT = re.compile(
    rf"^(?:swelled|pulsed|throbbed|vibrated|reverberated|resounded|faded|rumbled)\s+"
    rf"(?:by\s+(?:degrees|stages)|with\s+(?:[\w'-]+\s+){{0,4}}"
    rf"(?:rumble|throb|beat|roar|hum|rhythm|pulse|force|intensity|volume|strength|speed))"
    rf"\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_CARRIED_LANDMARK = re.compile(
    rf"^carried\s+by\s+(?:an?|the)\s+(?:[\w'-]+\s+){{0,2}}"
    rf"(?:caretaker|porter|guard|worker|bearer|watchman)\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_READING_GRAMMARS = {
    CLAUSE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_CLAUSE_PREPS, _AUTO_VOICED_MANNER, _AUTO_SOUND_FINITE),
    READING_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_READING_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_SILENT_MANNER}",
        rf"{_AUTO_SOUND_FINITE}|(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)|"
        r"cannot|did|does|do|have|should|need|"
        r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t", current=True),
    # A word in a location can look exactly like a past or present verb.
    # Require a right complement for lexical predicates, including irregulars.
    READER_EVENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_READER_EVENT_FINITE, current=True, bound=True, reader_event=True),
    ADJACENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_ADJACENT_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    REFERENCE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_GROUNDED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    True: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_SCOPED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    BOUND_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_BOUND_FINITE, current=True, bound=True),
}
_AUTO_READING_GRAMMARS[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIME_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[EVENT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[True]

_AUTO_COLLECTIVE_HEADS = frozenset({"board", "court", "panel", "press"})
_AUTO_MATERIALS = frozenset({"brass", "bronze", "copper", "iron", "metal", "steel", "stone", "wood", "wooden"})
_AUTO_VOICE_SUBJECT = re.compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:crackl(?:e|ed)|echo(?:ed)?|rang|resound(?:ed)?|reverberat(?:e|ed))\b", re.I)


_AUTO_DISPLAY_MATERIALS = _AUTO_MATERIALS | frozenset({
    "aluminum", "aluminium", "birch", "cardboard", "cedar", "chalk", "cherry", "cork", "glass",
    "mahogany", "maple", "marble", "oak", "pine", "plastic", "plywood", "slate", "teak", "walnut",
})
_AUTO_DISPLAY_MODIFIERS = {"notice", "bulletin", "message", "display", "information", "sign", "score"}
_AUTO_BOUND_DISPLAY_MODIFIERS = _AUTO_DISPLAY_MODIFIERS | frozenset({
    "warning", "announcement", "directory", "schedule", "timetable", "menu", "posting",
})
_AUTO_READER_NOUNS = _HUMAN_ROLE_NOUNS | {"reader", "member", "examiner", "governor", "director", "trustee", "delegate"}
_AUTO_GROUP_READERS = _AUTO_COLLECTIVE_HEADS | {"assembly", "committee", "council", "jury", "team", "choir", "they", "we"}
_AUTO_BOUND_READER_NOUNS = _AUTO_READER_NOUNS | frozenset({
    "actor", "actress", "alderman", "auditor", "author", "candidate", "captain", "chair",
    "chairman", "chairwoman", "councillor", "councilor", "dancer", "dean", "elder", "envoy",
    "fellow", "guide", "herald", "host", "jurist", "leader", "listener", "marshal", "master",
    "messenger", "minister", "moderator", "monitor", "narrator", "observer", "official",
    "onlooker", "panelist", "participant", "performer", "player", "poet", "preacher",
    "president", "proctor", "rector", "referee", "representative", "reviewer", "secretary",
    "senator", "sentinel", "speaker", "supervisor", "traveler", "traveller", "umpire",
    "viewer", "volunteer", "voter", "writer", "youth",
})
_AUTO_BOUND_GROUP_READERS = _AUTO_GROUP_READERS | frozenset({
    "audience", "band", "cast", "chorus", "class", "clergy", "club", "company", "congregation",
    "couple", "crew", "crowd", "ensemble", "everybody", "everyone", "faculty", "family",
    "fellowship", "group", "guild", "orchestra", "others", "pair", "party", "quartet", "quorum",
    "senate", "squad", "staff", "synod", "trio", "troupe", "troop", "union", "vestry", "voices",
    "them", "their", "us", "our",
})
_AUTO_BOUND_ALL_READER_WORDS = _AUTO_BOUND_READER_NOUNS | _AUTO_BOUND_GROUP_READERS
_AUTO_VOICE_CONFIRMATION = re.compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_MODIFIER}\s+)?audible|(?:could|can)\s+(?:{_AUTO_MODIFIER}\s+)?be\s+heard|"
    r"carr(?:y|ied)|travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))"
    rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}(?=\s*(?:[.!?;]|$)|\s+(?:{_AUTO_CLAUSE_PREPS}|beyond)\b)", re.I)
_AUTO_SEPARATE_TIME = re.compile(r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|the next (?:day|morning|evening))\b", re.I)
_AUTO_BOUND_SEPARATE_TIME = re.compile(
    r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|"
    r"(?:the\s+(?:next|following)|that|all)\s+(?:day|morning|afternoon|evening|night|week)|"
    r"(?:in\s+the\s+(?:morning|afternoon|evening)|at\s+(?:dawn|dusk|noon|midnight|night|vespers|matins)))\b", re.I)
_AUTO_SILENCE_CONFIRMATION = re.compile(
    r"^\s*(?:they|(?:each|every)\s+(?:member|reader)|(?:all|the)\s+members)\s+"
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:entirely\s+)?silent|"
    rf"read\s+(?:{_AUTO_SILENT_MANNER})|(?:did\s+not|didn['’]t)\s+(?:speak|utter\s+a\s+word))"
    r"(?=\s*(?:$|,)|\s+(?:during|throughout|while|as)\b)", re.I)

_AUTO_POS_VOICE_ADV = r"(?!(?:not|never|only|later|earlier|previously|eventually|subsequently|afterwards?|then)\b)[\w’'-]+ly"
_AUTO_VOICE_ACTION = (
    rf"(?:{_AUTO_POS_VOICE_ADV}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible|"
    rf"(?:could|can)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?be\s+heard|"
    rf"carr(?:y|ied)(?:\s+{_AUTO_READING_CONTENT})?|"
    r"travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))\b"
)
_AUTO_SILENCE_ACTION = (
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:(?:entirely|completely|totally|strictly|utterly|wholly|perfectly|absolutely)\s+)?silent|"
    rf"read(?:\s+{_AUTO_READING_CONTENT})?\s+(?:{_AUTO_BOUND_SILENT_MANNER})|"
    r"(?:did\s+not|didn['’]t)\s+(?:speak|say\s+a\s+word|utter\s+a\s+word|make\s+a\s+sound)|"
    r"made\s+no\s+sound|said\s+nothing|uttered\s+(?:nothing|no\s+word|not\s+a\s+word))\b"
)
_AUTO_NEG_SILENCE_ACTION = (
    r"(?:spoke|uttered\s+a\s+word|said\s+a\s+word|made\s+a\s+sound)\b"
)
_AUTO_BOUND_VOICE_CONFIRM = re.compile(
    rf"^\s*(?:(?P<pron>their)\s+(?:own\s+)?voices|"
    rf"(?:(?:all|the)\s+)?(?P<num>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:(?:all\s+)?the\s+)?(?:(?P<owner_head>[\w’'-]+)\s+of\s+(?:the\s+)?)?"
    rf"(?P<owner_noun>[\w’'-]+?)(?:[’']s|[’'])\s+(?:own\s+)?voices|"
    rf"(?:the\s+)?voices\s+of\s+(?:(?:all\s+)?the\s+)?(?P<owner_of>[\w’'-]+))\s+"
    + _AUTO_VOICE_ACTION, re.I)
_AUTO_BOUND_SILENCE_CONFIRM = re.compile(
    r"^\s*(?:(?P<pron>they)|"
    r"(?:each|every|all)\s+of\s+(?:the\s+)?(?P<owner_part>[\w’'-]+)|"
    r"(?:each|every)\s+(?:single\s+)?(?P<owner_each>[\w’'-]+)(?:\s+(?:member|reader))?|"
    r"(?:all\s+(?:the\s+)?|the\s+)(?P<owner_group>[\w’'-]+)(?:\s+themselves)?)\s+"
    + _AUTO_SILENCE_ACTION, re.I)
_AUTO_BOUND_NEG_SILENCE_CONFIRM = re.compile(
    r"^\s*(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner_of>[\w’'-]+))|"
    r"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<owner_no>[\w’'-]+))\s+"
    + _AUTO_NEG_SILENCE_ACTION, re.I)
_AUTO_EVENT_OR_TIME_NOUNS = frozenset({
    "hymn", "song", "anthem", "psalm", "carol", "ballad", "aria", "melody", "tune", "verse",
    "chant", "liturgy", "prayer", "sermon", "homily", "service", "mass", "vespers", "matins",
    "rehearsal", "practice", "performance", "concert", "recital", "ceremony", "funeral",
    "wedding", "meeting", "session", "hearing", "trial", "debate", "argument", "discussion",
    "conversation", "talk", "speech", "address", "lecture", "toast", "dinner", "supper",
    "breakfast", "lunch", "banquet", "feast", "meal", "party", "reception", "gathering",
    "walk", "ride", "journey", "trip", "march", "procession", "morning", "afternoon",
    "evening", "night", "dawn", "dusk", "noon", "midnight", "day", "week", "hour", "minute",
    "moment", "laughter", "applause", "singing", "chanting", "cheering", "shouting", "music",
    "play", "act", "scene", "show", "game", "match", "race", "break", "intermission", "pause",
    "recess", "chorus", "closing",
})
_AUTO_CONFIRM_ADV = re.compile(
    rf"^(?:{_AUTO_POS_VOICE_ADV}|together|in\s+(?:unison|chorus|silence)|without\s+a\s+sound)\b", re.I)
_AUTO_CONFIRM_LOC_PREPS = (
    rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_READING_PREPS}|"
    r"around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down)"
)
_AUTO_CONFIRM_LOC_WORD = rf"(?!(?i:{_AUTO_CONFIRM_LOC_PREPS}|between|while|when|as|during|throughout|and|but|or|for|before|after|until|about)\b){_AUTO_CLAUSE_WORD}"
_AUTO_CONFIRM_LOC_NP = rf"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_CONFIRM_LOC_WORD}){{0,3}}"


def _compile_auto_confirmation_location(nominal):
    return re.compile(
        rf"^(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}"
        rf"(?:between\s+{nominal}\s+and\s+{nominal}|"
        rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:{nominal}(?:\s+of\s+{nominal})?|"
        r"him|her|them|it|us|me|above|below|outside|inside|upstairs|downstairs|behind|within)|"
        r"above|below|outside|inside|overhead|nearby)\b", re.I)


_AUTO_CONFIRM_LOCATION = _compile_auto_confirmation_location(_AUTO_CONFIRM_LOC_NP)
# "the winding corridor" has a nominal head; "the foyer counting coins"
# can introduce a different act after that head.
_AUTO_READING_LOC_WORD = rf"(?!(?:[a-z]{{3,}}ing|later|earlier|then|afterwards?)\b){_AUTO_CONFIRM_LOC_WORD}"
_AUTO_READING_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}}")
# An -ing compound can follow prenominal adjectives. Once a noun head
# intervenes, leave a trailing participial event for the remainder check.
_AUTO_LOCATION_ADJECTIVE = (
    r"(?:big|small|large|little|long|short|tall|low|high|wide|narrow|deep|shallow|"
    r"new|old|ancient|empty|open|closed|wooden|metal|stone|main|upper|lower|"
    r"north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?|first|last|red|green|blue|black|white|gray|grey|painted|polished|[a-z]+ly)"
)
_AUTO_ADJACENT_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+(?:(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{1,3}}[a-z]+ing\s+{_AUTO_READING_LOC_WORD}|"
    rf"{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}})")
_AUTO_CONFIRM_READING_PP = re.compile(
    r"^(?:during|throughout)\s+(?:the|this|that)\s+(?:reading|announcement|warning|notice|passage)\b", re.I)

def _compile_auto_reading_subordinate(subject):
    return re.compile(
        r"^(?:,\s*)?(?:while|as|when)\s+"
        rf"(?:(?P<sub_subj>{subject})\s+reads?|reading)"
        rf"(?:\s+(?:through|over|out))?(?:\s+{_AUTO_READING_CONTENT})?"
        r"(?:\s+(?:together|aloud|silently|in\s+unison|in\s+silence|slowly|carefully|quietly|softly|clearly))?\b", re.I)


_AUTO_CONFIRM_READING_SUB = _compile_auto_reading_subordinate(r"they|(?:the\s+)?[\w’'-]+")
_AUTO_CONFIRM_FOLLOWUP = re.compile(
    r"(?:^|\s+)and\s+(?:then\s+)?(?:fell\s+silent|stopped|faded(?:\s+away)?|died\s+away|"
    r"(?:marked|signed|noted|initialed|initialled|folded|lowered|closed|filed|passed|returned|checked)\b[^;!?]*)$", re.I)
_AUTO_COORDINATED_PAIR = re.compile(
    r"\b(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<a>[\w’'-]+)\s+and\s+"
    r"(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<b>[\w’'-]+)\b", re.I)
_AUTO_OTHER_RIVAL = re.compile(r"\bother\s+(?P<word>[\w’'-]+)\b", re.I)


# Keep the complete owner apart from the predicate. Both possessive orders and
# silence clauses bind against the same qualified reader descriptions.
_AUTO_READER_WORD = r"[\w’-]+"
_AUTO_OWNER_NP = rf"{_AUTO_READER_WORD}(?:\s+{_AUTO_READER_WORD}){{0,3}}?"
_AUTO_READER_PLACE = rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:the\s+|an?\s+)?{_AUTO_OWNER_NP}"
_AUTO_OWNER = rf"{_AUTO_OWNER_NP}(?:\s+of\s+(?:the\s+)?{_AUTO_OWNER_NP})?(?:\s+{_AUTO_READER_PLACE})?"
_AUTO_OWNER_READING_SUB = _compile_auto_reading_subordinate(rf"(?:the\s+)?{_AUTO_OWNER}")
_AUTO_OWNER_VOICE = re.compile(
    rf"^(?:(?P<pron>his|her|their|our|my|your)\s+(?:own\s+)?voices?|"
    rf"(?:(?:all|the)\s+)?(?P<number>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:the\s+)?(?P<possessor>{_AUTO_OWNER})(?:['’]s|['’])\s+(?:own\s+)?voices?|"
    rf"(?:the\s+)?voices?\s+of\s+(?:the\s+)?(?P<owner>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_VOICE_ACTION})", re.I)
_AUTO_OWNER_SILENCE = re.compile(
    rf"^(?:(?P<pron>he|she|they|we|you|I)|(?:(?:each|all|every)\s+of\s+(?:the\s+)?|"
    rf"(?:each|every)\s+(?:single\s+)?|all\s+(?:the\s+)?|the\s+)?"
    rf"(?P<owner>{_AUTO_OWNER})(?:\s+(?:member|reader|themselves))?)\s+"
    rf"(?P<action>{_AUTO_SILENCE_ACTION})", re.I)
_AUTO_OWNER_NEG_SILENCE = re.compile(
    rf"^(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner>{_AUTO_OWNER}))|"
    rf"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<member>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_NEG_SILENCE_ACTION})", re.I)
_AUTO_AUDIBLE_CONTENT = re.compile(
    rf"^{_AUTO_READING_CONTENT}\s+(?:were|was|are|is)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible\b", re.I)
_AUTO_SAME_READING_PP = re.compile(
    rf"{_AUTO_CONFIRM_READING_PP.pattern}(?:\s+of\s+{_AUTO_READING_CONTENT})?", re.I)
_AUTO_READING_TIME = re.compile(
    r"^(?:that\s+(?:day|morning|afternoon|evening|night)|in\s+the\s+(?:morning|afternoon|evening)|"
    r"at\s+(?:dawn|dusk|noon|midnight|night))\b", re.I)
_AUTO_READING_REFERENCE = re.compile(rf"\b{_AUTO_READING_CONTENT}\b", re.I)


def _is_auto_reading_reference(phrase, grounded):
    for match in _AUTO_READING_REFERENCE.finditer(phrase):
        words = match[0].casefold().split()
        if grounded and words[0] in {"this", "these", "that", "those"}:
            if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and any(word in {"separate", "distinct", "alternative", "alternate", "unrelated", "subsequent"}
                                        for word in words[1:-1]):
                return False
            continue
        if len(words) == 3 and words[1] not in {
                "printed", "written", "quoted", "displayed", "spoken", "same", "very", "exact"}:
            return False
    return True


_AUTO_REFERENCE_OBJECT = re.compile(rf"\b{_AUTO_READING_CONTENT}$", re.I)
_AUTO_AMBIENT_CLAUSE = re.compile(
    r"^(?:as|while)\s+(?:the\s+)?(?:music|bells?|thunder)\s+(?:played|rang|sounded|continued|echoed)$", re.I)
_AUTO_READER_MODIFIERS = re.compile(
    rf"\b(?:the|an?|these|those|other)\s+((?:(?!{_AUTO_BOUND_PREPS}\b|the\b|and\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})$", re.I)
_AUTO_READER_QUALIFIER = re.compile(rf"^\s*({_AUTO_READER_PLACE})(?=\s*$|\s*[,;.!?]|\s+(?:"
                                     rf"{_AUTO_BOUND_FINITE}|sat|sang|{_AUTO_BOUND_PREPS})\b)", re.I)
_AUTO_OWNER_PARTS = re.compile(rf"(?P<noun>{_AUTO_OWNER_NP})(?:\s+(?P<place>{_AUTO_READER_PLACE}))?", re.I)


_AUTO_READER_PRONOUNS = {
    "she": "she", "her": "she", "he": "he", "his": "he", "they": "they", "them": "they", "their": "they",
    "we": "we", "our": "we", "i": "i", "my": "i", "you": "you", "your": "you",
}


class _AutoReader(NamedTuple):
    head: str
    modifiers: tuple[str, ...]
    place: str


def _get_auto_reader(noun, qualifier=""):
    description = _AUTO_OWNER_PARTS.fullmatch(noun)
    if description and description["place"]:
        noun, qualifier = description["noun"], description["place"]
    words = noun.casefold().replace(" of the ", " of ").split()
    placement = _AUTO_READER_QUALIFIER.match(qualifier)
    return _AutoReader(_auto_bound_stem(words[-1]), tuple(words[:-1]),
                       " ".join(placement[1].casefold().split()) if placement else "")


def _matches_auto_reader(reference, actor):
    return (reference.head == actor.head
            and (not reference.modifiers or reference.modifiers == actor.modifiers)
            and (not reference.place or reference.place == actor.place))


_AUTO_DISTINCT_READER_PREFIX = re.compile(
    rf"\b{_AUTO_DISTINCT_READER}\s+(?P<modifiers>(?:(?!(?:the|an?|and|of|{_AUTO_BOUND_PREPS})\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})(?P<group>of\s+(?:the\s+)?)?$", re.I)


def _get_auto_reader_rivals(text, readers, plural, *, voices_carry_reading, distinct_readers=None):
    rivals = set()
    for clause in re.split(r"[.!?;]", text):
        # A preceding quote's reporting tag identifies that utterance's speaker.
        if _AUTO_REPORTING_CLAUSES[True][0].fullmatch(clause.strip()):
            continue
        pair = _AUTO_COORDINATED_PAIR.search(clause)
        coordinated = pair and all(_is_auto_human_or_name_token(pair[k]) for k in ("a", "b"))
        for token in re.finditer(r"[\w’'-]+", clause):
            word = token[0]
            if not (_is_auto_bound_reader_group(word.casefold())
                    or ((not plural or coordinated) and _is_auto_human_or_name_token(word))):
                continue
            if distinct_readers is not None and word.casefold() in {"another", "one", "other"}:
                continue
            if word.casefold() in {"the", "a", "an"}:
                continue
            left, right = clause[:token.start()], clause[token.end():]
            desc = _AUTO_READER_MODIFIERS.search(left)
            introduced = distinct_readers is not None and _AUTO_DISTINCT_READER_PREFIX.search(left)
            modifiers = desc[1] if desc else ""
            if introduced:
                modifiers = introduced["modifiers"] if not introduced["group"] else ""
            elif desc and desc[0].casefold().startswith("other "):
                modifiers = "other " + modifiers
            actor = _get_auto_reader(modifiers + word, right)
            if actor in readers and not (introduced or (distinct_readers and actor in distinct_readers)):
                continue
            if voices_carry_reading and not introduced:
                posture = re.match(r"\s+(?:sat|stood|waited)\s+silently\s+", right, re.I)
                if posture and _AUTO_READING_LOCATION.fullmatch(right[posture.end():].strip()):
                    continue
            rivals.add(actor)
    return rivals


_AUTO_PHYSICAL_ATTACHMENT = re.compile(
    rf"^(?:{_AUTO_MODIFIER}\s+)?(?:mounted|bolted|nailed|riveted|screwed|glued|welded|affixed|fastened|propped)\b", re.I)


def _is_auto_display_subject(subject, verb, policy):
    if subject.groupdict().get("reader"):
        return False  # A fronted object like "the notice she read" belongs to this reader.
    noun = subject["noun"].casefold().split()
    head = noun[-1]
    displayed = verb.startswith("display")
    collective = (_canonical_role_stem(head, _AUTO_COLLECTIVE_HEADS)
                  if policy in _AUTO_READING_POLICIES else head)
    if collective in _AUTO_COLLECTIVE_HEADS:
        if (policy in _AUTO_READER_EVENT_POLICIES and collective in {"panel", "board"}
                and _AUTO_PHYSICAL_ATTACHMENT.match((subject["qualifier"] or "").strip(" ,"))):
            return True
        complement = (subject["complement"] or "").casefold().split()
        if policy in _AUTO_BOUND_POLICIES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or _AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                        or _AUTO_BOUND_DISPLAY_MODIFIERS.intersection(noun[:-1]))
        elif policy == READING_AUTO_QUOTE_ROLES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or (not complement and (_AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                                                or _AUTO_DISPLAY_MODIFIERS.intersection(noun[:-1]))))
        else:
            physical = _AUTO_MATERIALS.intersection(noun[:-1]) or _AUTO_MATERIALS.intersection(complement[-1:])
        return bool(physical or (collective == "panel" and not complement and displayed))
    if policy in _AUTO_BOUND_POLICIES and head.endswith(("board", "boards")):
        prefix = head.removesuffix("s").removesuffix("board").rstrip("-")
        if prefix in (_AUTO_DISPLAY_MATERIALS | _AUTO_BOUND_DISPLAY_MODIFIERS | {"black", "white"}):
            return True
    return (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or (displayed and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))


def _is_auto_reader_group(head):
    return (_matches_noun_set(head, _AUTO_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_READER_NOUNS)))


def _is_auto_bound_reader_group(head):
    return (_matches_noun_set(head, _AUTO_BOUND_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_BOUND_READER_NOUNS)))


def _auto_bound_stem(word):
    cleaned = word.strip(".,;:!?\"'’()").casefold()
    if not cleaned:
        return ""
    stem = _canonical_role_stem(cleaned, _AUTO_BOUND_ALL_READER_WORDS)
    if stem:
        return stem
    if cleaned.endswith("ies") and len(cleaned) > 3:
        return cleaned[:-3] + "y"
    if cleaned.endswith("s") and len(cleaned) > 3:
        return cleaned[:-1]
    return cleaned


def _is_auto_human_or_name_token(word):
    cleaned = word.strip(".,;:!?\"'’()")
    if not cleaned:
        return False
    if _matches_noun_set(cleaned.casefold(), _AUTO_BOUND_READER_NOUNS):
        return True
    return (_is_valid_proper_name_words([cleaned])
            and cleaned.casefold() not in _INANIMATE_WRITTEN_SOURCE_NOUNS
            and cleaned.casefold() not in _LOCAL_OBJECT_ANCHOR_NOUNS)


def _find_competing_groups(text, subject_stems):
    """Return (has_competing_group, same_stem_rivals) from qualifier or prior text."""
    has_rival = False
    same_stem_rivals = set()
    if not text:
        return has_rival, same_stem_rivals
    for match in _AUTO_OTHER_RIVAL.finditer(text):
        stem = _auto_bound_stem(match["word"])
        if stem in subject_stems:
            has_rival = True
            same_stem_rivals.add(stem)
    for raw in re.findall(r"[\w’'-]+", text):
        token = raw.casefold()
        if not _is_auto_bound_reader_group(token):
            continue
        stem = _auto_bound_stem(token)
        if stem not in subject_stems:
            has_rival = True
    for pair in _AUTO_COORDINATED_PAIR.finditer(text):
        if _is_auto_human_or_name_token(pair["a"]) and _is_auto_human_or_name_token(pair["b"]):
            stems = {_auto_bound_stem(pair["a"]), _auto_bound_stem(pair["b"])}
            if not stems.issubset(subject_stems):
                has_rival = True
    return has_rival, same_stem_rivals


def _is_bound_confirmation_remainder(remainder, subject_stems, *, binds_owner=None, same_reading=False, adjacent=False, grounded=False):
    """Verify the entire rest of the confirmation sentence binds to this reading."""
    if not remainder:
        return True
    followup = _AUTO_CONFIRM_FOLLOWUP.search(remainder)
    if followup:
        tail_words = {w.casefold() for w in re.findall(r"[a-z]+", followup[0], re.I)}
        if tail_words & (_AUTO_EVENT_OR_TIME_NOUNS | {"when", "while", "during", "throughout", "later", "earlier"}):
            return False
        remainder = remainder[:followup.start()].strip()
    if not remainder:
        return True
    if binds_owner is None and _AUTO_BOUND_SEPARATE_TIME.search(remainder):
        return False
    pos = 0
    length = len(remainder)
    for _ in range(5):
        while pos < length and remainder[pos].isspace():
            pos += 1
        if pos >= length:
            return True
        chunk = remainder[pos:]
        matched = _AUTO_CONFIRM_ADV.match(chunk)
        if matched:
            pos += matched.end()
            continue
        if binds_owner and same_reading and _AUTO_READING_TIME.fullmatch(chunk):
            return True
        if binds_owner and _AUTO_AMBIENT_CLAUSE.fullmatch(chunk):
            return True
        matched = (_AUTO_SAME_READING_PP if binds_owner else _AUTO_CONFIRM_READING_PP).match(chunk)
        if matched:
            if adjacent and not _is_auto_reading_reference(matched[0], grounded):
                return False
            same_reading = True
            pos += matched.end()
            continue
        matched = (_AUTO_OWNER_READING_SUB if binds_owner else _AUTO_CONFIRM_READING_SUB).match(chunk)
        if matched:
            sub_subj = matched["sub_subj"]
            predicate = matched[0][matched.end("sub_subj"):] if sub_subj else matched[0]
            if adjacent and not _is_auto_reading_reference(predicate, grounded):
                return False
            same_reading = True
            if sub_subj and binds_owner:
                if not binds_owner(sub_subj):
                    return False
            elif sub_subj and sub_subj.casefold() != "they":
                subj_word = sub_subj.split()[-1]
                if _auto_bound_stem(subj_word) not in subject_stems:
                    return False
            pos += matched.end()
            continue
        location = _AUTO_READING_LOCATION if binds_owner else _AUTO_CONFIRM_LOCATION
        matched = (_AUTO_ADJACENT_LOCATION if adjacent else location).match(chunk)
        if matched:
            words = {w.casefold() for w in re.findall(r"[a-z]+", matched[0], re.I)}
            if words & _AUTO_EVENT_OR_TIME_NOUNS:
                return False
            pos += matched.end()
            continue
        return False
    return pos >= length


_AUTO_SMALL_COUNTS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_AUTO_ONLY_WORDS = re.compile(
    rf"(?:^|[.!?])\s*only\s+(?P<count>{_AUTO_READING_COUNT})\s+words\s+"
    r"(?:(?:were|are)\s+(?:printed|written|displayed)|appeared)\s+on\s+"
    r"the\s+(?:only|sole)\s+[\w-]+\s*$", re.I)
_AUTO_ONLY_CONTENT = re.compile(
    rf"(?:^|[.!?])\s*there\s+(?:was|is)\s+(?:just|only)\s+one\s+"
    rf"(?P<head>{_AUTO_READING_HEAD})\s+to\s+read\s*$", re.I)


_AUTO_COMPETING_UTTERANCE_v1 = re.compile(
    r"\b(?:recording|radio|loudspeaker|broadcast|voice)\s+"
    r"(?:repeated|announced|recited|played|called|uttered|spoke|was playing)\b", re.I)
_AUTO_SILENT_SOURCE_v1 = re.compile(r"\b(?:muted|inaudible|silenced|switched off|turned off)\b", re.I)
_AUTO_SOURCE_PLACE_v1 = re.compile(r"\b(?:in|inside)\s+(?:the|a)\s+(?:soundproof\s+)?([\w-]+)", re.I)


def _has_competing_auto_utterance_v1(prior, confirmation):
    heard = _AUTO_SOURCE_PLACE_v1.search(confirmation)
    for event in re.split(r"[.!?;]", prior):
        if not _AUTO_COMPETING_UTTERANCE_v1.search(event) or _AUTO_SILENT_SOURCE_v1.search(event):
            continue
        place = _AUTO_SOURCE_PLACE_v1.search(event)
        if (heard and place and heard[1].casefold() != place[1].casefold()
                and "soundproof" in event.casefold()):
            continue
        return True
    return False


_AUTO_SOURCE = r"(?:recording|radio|loudspeaker|speaker|broadcast|voice)"
_AUTO_EMISSION_VERB = r"(?:repeated|announced|recited|played|called|uttered|spoke|(?:is|was) (?:still )?playing)"
_AUTO_COMPETING_UTTERANCE = re.compile(
    rf"\b(?P<owner>{_AUTO_SOURCE})\s+"
    rf"{_AUTO_EMISSION_VERB}\b", re.I)
_AUTO_SILENT_STATE = r"(?:muted|inaudible|silent|silenced|gone|absent|switched off|turned off)"
_AUTO_SILENT_SOURCE = re.compile(
    rf"\b(?:(?:{_AUTO_SILENT_STATE}|no)\s+(?P<modified>{_AUTO_SOURCE})|"
    rf"(?P<subject>{_AUTO_SOURCE})\s+(?:is|was|remained|stayed|had been)\s+{_AUTO_SILENT_STATE})\b", re.I)
# A past day dates an emitter event and the silence evidence alike.
_AUTO_PAST_DAY = re.compile(
    r"\b(?:yesterday|last\s+(?:night|evening|week)|the\s+day\s+before|"
    r"the\s+(?:previous|prior)\s+(?:day|night|evening|morning|week))\b", re.I)
_AUTO_FRESH_PAST_DAY = re.compile(
    rf"{_AUTO_PAST_DAY.pattern}|\b(?:a\s+fortnight\s+(?:earlier|ago|before)|last\s+fortnight)\b", re.I)
# Silence stated inside a complement, a condition or a report is not asserted
# by the narration ("The log denied that no radio was audible").
_AUTO_UNASSERTED = re.compile(
    r"\b(?:whether|if|unless|lest|den(?:y|ies|ied)|doubt(?:s|ed)?|disput(?:e|es|ed)|"
    r"question(?:s|ed)?|wonder(?:s|ed)?|ask(?:s|ed)?|claim(?:s|ed)?|suppos(?:e|es|ed)|"
    r"imagin(?:e|es|ed)|pretend(?:s|ed)?|hop(?:e|es|ed)|fear(?:s|ed)?|wish(?:es|ed)?|"
    r"guess(?:es|ed)?|assum(?:e|es|ed)|believ(?:e|es|ed)|thinks?|thought|says?|said|"
    r"insist(?:s|ed)?|alleg(?:e|es|ed)|rumou?red|argu(?:e|es|ed)|suggest(?:s|ed)?)\b", re.I)
_AUTO_COMPLEMENT_THAT = re.compile(
    r"\bthat\s+(?=(?:no|not|the|a|an|its|his|her|their|our|my|your|this|these|those|"
    r"every|each|some|any|none|nothing|there|it|he|she|they|we|i)\b)", re.I)
# A factive report keeps its complement asserted unless it is itself negated.
_AUTO_FACTIVE_THAT = re.compile(
    r"\b(?:confirm(?:s|ed)?|show(?:s|ed)?|shown|prov(?:e|es|ed)|proven|establish(?:es|ed)?|"
    r"verif(?:y|ies|ied)|not(?:es|ed)|record(?:s|ed)?|found|knew|knows?)\s+$", re.I)
_AUTO_NEGATION = re.compile(r"\b(?:not|never|no\s+longer|nobody|no\s+one)\b|n[’']t\b", re.I)


def _is_auto_asserted_state(clause, start, end, terminator, *, qualifier_policy=False, source=None):
    """Return whether the narration itself asserts the silence at clause[start:end]."""
    if terminator == "?":
        return False
    before, after = clause[:start], clause[end:]
    if qualifier_policy:
        # Locate comma boundaries on the masked clause, but classify a report
        # with its original nested complement. Both strings use source offsets.
        source = source if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and source is not None else clause
        fronted, _, local_before = before.rpartition(",")
        if _AUTO_UNASSERTED.search(local_before):
            return False
        matrix_parts = []
        for match in re.finditer(r"[^,]+", fronted):
            seg = match[0]
            stripped = seg.strip(" \t\r\n,.;:!?")
            if not stripped:
                continue
            if _AUTO_QUALIFIER_FRONTED_ADJUNCT.match(stripped):
                report = source[match.start():match.end()].strip(" \t\r\n,.;:!?")
                if _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                    return False
                continue
            # "Mara figures just then, the radio was turned off": a fronted
            # comment clause needs no lead, and the word list below misses
            # unlisted verbs. The fresh policy asks the gate too (#2625).
            if qualifier_policy is True and _is_auto_predicate_qualifier(
                    source[match.start():match.end()].strip(" \t\r\n,.;:!?"), qualifier_policy=True):
                return False
            if _AUTO_UNASSERTED.search(seg):
                return False
            matrix_parts.append(seg)
        matrix_parts.append(local_before)
        for match in re.finditer(r",([^,]+)", after):
            report = source[end + match.start(1):end + match.end(1)].strip(" \t\r\n,.;:!?")
            if report and _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                return False
        that_scope = ",".join(matrix_parts)
    else:
        if _AUTO_UNASSERTED.search(before) or re.search(r",[^,]*" + _AUTO_UNASSERTED.pattern, after, re.I):
            return False
        that_scope = before
    for that in _AUTO_COMPLEMENT_THAT.finditer(that_scope):
        matrix = that_scope[:that.start()]
        if not _AUTO_FACTIVE_THAT.search(matrix) or _AUTO_NEGATION.search(matrix):
            return False
    return True


_AUTO_TIME_TRANSITION = re.compile(
    r"\b(?:the (?:following|next) (?:day|morning|evening)|(?:days|weeks|months|years) later)\b", re.I)
# End the place at its nominal head. Adjacent heads form names such as
# "gallery annex". An unrecognized room gives no evidence of separation.
_AUTO_ROOM_HEAD = r"(?:booth|annex|room|hall|hallway|gallery|corridor|studio|chamber|office|theatre|theater)"
_AUTO_SOURCE_PLACE = re.compile(
    r"\b(?:in|inside)\s+(?:the|a)\s+(?P<isolated>soundproof\s+)?"
    rf"(?P<room>(?:(?!(?:a|an|the|{_AUTO_ROOM_HEAD})\b)[\w-]+\s+){{0,5}}"
    rf"{_AUTO_ROOM_HEAD}\b(?:\s+{_AUTO_ROOM_HEAD}\b)*)", re.I)
_AUTO_DEVICE_MODIFIERS = re.compile(
    r"\b(?P<article>the|a|an)\s+(?P<modifiers>(?:(?!(?:the|a|an)\b)[\w-]+\s+)*)$", re.I)


def _get_auto_device_identity(prefix, noun, *, definite=False):
    phrase = _AUTO_DEVICE_MODIFIERS.search(prefix)
    if phrase is None or (definite and phrase["article"].casefold() != "the"):
        return None
    return (*phrase["modifiers"].casefold().split(), noun.casefold())


_AUTO_EVENT_ASIDE = re.compile(
    r"\([^()]*\)|\[[^\[\]]*\]|—[^—]*—|,\s*(?:which|who)\b[^,;.!?]*,", re.I)
# A relative inside a fronted time adjunct belongs to that adjunct. Retain
# its opening words and closing comma for the assertion and date checks.
_AUTO_ADJUNCT_RELATIVE = re.compile(
    r"(\b(?:during|at|before|after)\s+(?:the|a|an)\s+[^,;.!?]*?)\s+"
    r"(?:that|which)\b[^,;.!?]*(?=,)", re.I)
_AUTO_DATE_COMPLEMENT = re.compile(
    r"\b(?:which|that\s+(?:the|a|an|they|we|he|she)|about|despite)\b", re.I)


def _has_past_auto_event_date(clause, mention, past_day):
    before = clause[:mention.start()]
    after = clause[mention.end():]
    # A relative modifying the object or an incidental topic has its own date.
    after = _AUTO_DATE_COMPLEMENT.split(after, maxsplit=1)[0]
    # A closed relative before the subject has already finished.
    before = re.sub(r"\bwhich\b[^,]*,", "", before, flags=re.I)
    return bool(past_day.search(before) or past_day.search(after))


def _reject_auto_qualified_event_date(clause, mention, source):
    """Abstain when a date that makes an emission past belongs to a qualifier.

    "The radio played a warning, as the clerk said yesterday" dates the
    report, not the emission, and dropping the emission as past would force
    speech. A bare date ("Yesterday, the radio played") or one inside the
    emission's own words dates the emission. The fresh policy reads every
    other segment that carries the date with the gate (#2625 round 33).
    """
    subject = _AUTO_DEVICE_MODIFIERS.search(clause[:mention.start()])
    head = subject.start() if subject else mention.start()
    # The same dates _has_past_auto_event_date reads, at their clause offsets.
    before = re.sub(r"\bwhich\b[^,]*,", lambda relative: " " * len(relative[0]), clause[:head], flags=re.I)
    after = " " * mention.end() + _AUTO_DATE_COMPLEMENT.split(clause[mention.end():], maxsplit=1)[0]
    for following, text in ((False, before), (True, after)):
        for day in _AUTO_FRESH_PAST_DAY.finditer(text):
            start = text.rfind(",", 0, day.start()) + 1
            end = text.find(",", day.end())
            end = len(text) if end < 0 else end
            # Possessives date a noun. Comparisons and object relatives
            # can date another event, even without a relative pronoun.
            prefix = text[start:day.start()].strip()
            if (re.match(r"['’]s\b", text[day.end():], re.I)
                    or re.search(r"\b(?:than|as\s+[\w-]+\s+as)$", prefix, re.I)):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            if following and start <= mention.end():
                # In the emission's own segment, only a clause opened by a
                # qualifier or adjunct lead can carry another predicate's date.
                lead = _AUTO_QUALIFIER_SEGMENT_LEAD.search(text, mention.end(), day.start())
                if lead is None:
                    if _AUTO_REPORT_OBJECT_RELATIVE.match(prefix):
                        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                    continue
                start = lead.start()
            segment = source[start:end].strip(" \t\r\n,.;:!?")
            # A factive clause dates its own report too ("as the clerk had
            # noted the day before"), so it is a frame here (#2692, option B).
            if not _AUTO_FRESH_PAST_DAY.fullmatch(segment) and _is_auto_predicate_qualifier(
                    segment, qualifier_policy=True, factive_qualifies=True):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)


_AUTO_ASIDE_CLOSERS = {"(": ")", "[": "]"}
# A dash aside must close inside its own sentence. Saved grammars recognise em
# dashes only. The fresh policy reads every plain-text dash spelling: a run of
# two or more hyphens ("--", the TeX "---"), and an en dash or horizontal bar
# with a letter or a space beside it, spaced or not ("radio–as if–played",
# "in 1914–1918–played"). A single hyphen ("well-known") and a dash between
# digits ("1914–1918") are not dashes (#2625 rounds 34-35), nor is a bar
# printed as a minus sign before a digit ("at –5 degrees", #2692).
_AUTO_DASH_ASIDE = re.compile(r"—[^—.!?;\n]*—")
_AUTO_HYPHEN_DASH = r"(?<!-)-{2,}(?!-)"
_AUTO_DASH_SIDE = r"[^\W\d_]|\s"
_AUTO_ASIDE_BARS = "–―‒⸺⸻"
_AUTO_FRESH_DASH_ASIDE = re.compile("|".join(
    # The lazy body ends the aside at the first closing dash of the same spelling.
    rf"{dash}[^.!?;\n]*?{dash}" for dash in (
        "—", _AUTO_HYPHEN_DASH,
        *(rf"(?:(?<={_AUTO_DASH_SIDE}){bar}(?!\d)|{bar}(?={_AUTO_DASH_SIDE}))" for bar in _AUTO_ASIDE_BARS))))
_AUTO_COMMA_RELATIVE = re.compile(r",\s*(?:which|who)\b[^,;.!?]*,", re.I)
_AUTO_RELATIVE_ASIDE = re.compile(r"\s*(?:which|who|whom|whose|that|where|when)\b", re.I)


def _is_auto_sentence_dot(text, index):
    """Return whether the period at ``index`` could end a sentence.

    It cannot when a word character or ",;:" follows it at once ("p.m.,",
    "U.S", "3.5"), when the next word starts in lowercase or with a digit
    ("Jr. claimed", "No. 3"), or when it closes a title in
    ``DOTTED_TITLE_PREFIXES`` ("Mr. Somers"). Any other abbreviation before a
    capitalised word ("5 p.m. Somewhere", "Brown Inc. Mara") may end one.
    """
    pos = index + 1
    while pos < len(text) and text[pos] in _SENTENCE_CLOSERS:
        pos += 1
    if pos < len(text) and not text[pos].isspace():
        return False
    following = text[pos:].lstrip()
    if following and (following[0].islower() or following[0].isdigit()):
        return False
    start = index
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    return text[start:index].casefold() not in DOTTED_TITLE_PREFIXES


def _mask_auto_abbreviation_dots(text, *, spans=False):
    """Replace non-sentence-ending abbreviation periods with a same-length marker.

    ``qwen_align.split_sentences`` (with ``accept_ambiguous_starts=True``)
    names the real sentence stops. That splitter is the TTS chunk policy, and
    it keeps "5 p.m. Somewhere" together because a missed split costs nothing
    there. A merged clause here lets a date in one sentence date an emission
    in the next, so by default only periods that cannot end a sentence
    (``_is_auto_sentence_dot``) are masked (#2625 round 35).

    ``spans=True`` is for a span closed by its own delimiters: a dash pair,
    or the commas between a device and its verb. No sentence ends inside
    one, so every period the splitter keeps is masked ("near St. Jude").
    """
    if "." not in text:
        return text
    boundary_dots = set()
    for _start, end in split_sentences(text, accept_ambiguous_starts=True):
        pos = end - 1
        while pos >= 0 and text[pos] in _SENTENCE_CLOSERS:
            pos -= 1
        while pos >= 0 and text[pos] in _SENTENCE_TERMINATORS:
            if text[pos] == ".":
                boundary_dots.add(pos)
            pos -= 1
    chars = list(text)
    changed = False
    for idx, ch in enumerate(chars):
        if ch != "." or idx in boundary_dots:
            continue
        next_ch = text[idx + 1] if idx + 1 < len(text) else ""
        if (next_ch and next_ch.isalpha()
                and not (idx >= 1 and text[idx - 1].isalpha()
                         and (idx < 2 or not text[idx - 2].isalpha()))):
            continue
        if not spans and _is_auto_sentence_dot(text, idx):
            continue
        chars[idx] = "\x00"
        changed = True
    return "".join(chars) if changed else text


_AUTO_SOURCE_WORD = re.compile(rf"\b{_AUTO_SOURCE}\b", re.I)


def _mask_auto_relative_dots(text):
    """Mask the periods a comma relative may run past.

    A dash pair closes its own span, but a relative's closing comma may sit in
    the next sentence ("Yesterday we thanked Hale, who left at 5 p.m.
    Somewhere a radio played a warning, and ..."). The relative's host dates
    the events inside it, so it runs past a period that could end a sentence
    only when no device is named between that period and the next comma
    ("which Capt. Hale owned,") (#2625 round 35).
    """
    clause = _mask_auto_abbreviation_dots(text)
    spans = _mask_auto_abbreviation_dots(text, spans=True)
    if clause == spans:
        return clause
    chars = list(clause)
    for index, (kept, masked) in enumerate(zip(clause, spans)):
        if kept != masked:
            stop = text.find(",", index)
            if not _AUTO_SOURCE_WORD.search(text, index, len(text) if stop < 0 else stop):
                chars[index] = masked
    return "".join(chars)


def _get_auto_aside_inner(text, start, stop):
    """Strip the matched delimiter pair from one closed aside span."""
    span = text[start:stop]
    if span.startswith("--") and span.endswith("--") and len(span) >= 4:
        return span.strip("-")
    return span[1:-1]


def _get_auto_closed_asides(text, *, fresh=False):
    """Return the outermost complete asides in ``text`` as (start, end) spans.

    Brackets must balance and match; an unclosed or mismatched one closes
    nothing, so its words stay in the host clause.
    """
    spans, stack = [], []
    for index, char in enumerate(text):
        if char in _AUTO_ASIDE_CLOSERS:
            stack.append((char, index))
        elif char in ")]":
            if not stack or _AUTO_ASIDE_CLOSERS[stack[-1][0]] != char:
                stack = []
            elif len(stack) == 1:
                spans.append((stack.pop()[1], index + 1))
            else:
                stack.pop()
    if fresh:
        scans = ((_AUTO_FRESH_DASH_ASIDE, _mask_auto_abbreviation_dots(text, spans=True)),
                 (_AUTO_COMMA_RELATIVE, _mask_auto_relative_dots(text)))
    else:
        scans = ((_AUTO_DASH_ASIDE, text), (_AUTO_COMMA_RELATIVE, text))
    for pattern, masked in scans:
        host = _blank_auto_spans(masked, spans)
        spans += [match.span() for match in pattern.finditer(host)]
    return sorted(spans)


def _blank_auto_spans(text, spans):
    # Same-length blanks keep every offset valid in the original text.
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


# Masked asides leave whitespace between the words of a host predicate.
_AUTO_HOST_EMISSION = re.compile(_AUTO_COMPETING_UTTERANCE.pattern.replace(" ", r"\s+"), re.I)
_AUTO_HOST_SILENCE = re.compile(_AUTO_SILENT_SOURCE.pattern.replace(" ", r"\s+"), re.I)
_AUTO_FRESH_SOURCE = rf"(?:{_AUTO_SOURCE}|intercom)"
_AUTO_FRESH_EMISSION_VERB = (
    rf"(?:{_AUTO_EMISSION_VERB}|sounded|blared|began to play|had been playing)".replace(" ", r"\s+"))
_AUTO_FRESH_EMISSION = re.compile(rf"\b(?P<owner>{_AUTO_FRESH_SOURCE})\s+{_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_FRESH_SILENCE = re.compile(_AUTO_HOST_SILENCE.pattern.replace(_AUTO_SOURCE, _AUTO_FRESH_SOURCE), re.I)
# Only a direct device subject binds a date to its emission. In a passive
# "played by the radio" can also mean "played beside the radio". Leave
# that attachment, an intervening owner or a damaged aside undecided (#2925).
_AUTO_UNCERTAIN_EMISSION = re.compile(
    rf"\b(?:{_AUTO_FRESH_EMISSION_VERB}\s+(?:by|over)|came\s+over)\s+"
    rf"(?:[\w-]+\s+){{0,4}}{_AUTO_FRESH_SOURCE}s?\b|"
    rf"\b{_AUTO_FRESH_SOURCE}s\s+{_AUTO_FRESH_EMISSION_VERB}\b|"
    rf"\b{_AUTO_FRESH_SOURCE}s?\b(?:\s+(?:then|[\w-]+ly)\s+|"
    rf"\s+(?:of|in|near|on|at|by|from|under|behind)\s+(?:[\w’'-]+\x00?\s+){{1,5}}|"
    rf"\s*(?:[\[(—{_AUTO_ASIDE_BARS}]|{_AUTO_HYPHEN_DASH})[^.;!?\n]*?\b){_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_COMMA_INTERRUPTED_EMISSION = re.compile(
    rf"\b{_AUTO_FRESH_SOURCE},(?:[^,.;:!?]*,)+\s+{_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_DEVICE_ABSENCE_TAIL = re.compile(r"\s+(?:was|is)\s+audible\b", re.I)


def _get_auto_device_patterns(joined, fresh):
    if fresh:
        return _AUTO_FRESH_EMISSION, _AUTO_FRESH_SILENCE
    if joined:
        return _AUTO_HOST_EMISSION, _AUTO_HOST_SILENCE
    return _AUTO_COMPETING_UTTERANCE, _AUTO_SILENT_SOURCE


def _get_auto_device_mentions(clause, start=0, stop=None, *, joined=False, fresh=False):
    """Index each predicate by its completion offset in the masked host."""
    stop = len(clause) if stop is None else stop
    emission, silence = _get_auto_device_patterns(joined, fresh)
    states = list(silence.finditer(clause, start, stop))
    muted = {state.start("modified") for state in states if state["modified"]}
    mentions = [(event.end(), "emission", event) for event in emission.finditer(clause, start, stop)
                if event.start("owner") not in muted]
    for state in states:
        end = state.end()
        kind = "silence"
        if state["modified"] and state[0].lower().startswith("no" if joined else "no "):
            audible = (_AUTO_DEVICE_ABSENCE_TAIL.match(clause, end) if joined else
                       re.match(r"\s+(?:was|is) audible\b", clause[end:], re.I))
            if audible:
                kind = "absence"
                if joined:
                    end = audible.end()
        mentions.append((end, kind, state))
    if joined:
        mentions.sort(key=lambda item: item[0])
    return mentions


# A negative determiner governs its nominal, up to the next determiner or
# clause boundary. An intervening balanced modifier is already blank here.
_AUTO_NEGATIVE_DEVICE = re.compile(
    r"\b(?:no|(?:neither|nor)(?:\s+the)?|not\s+(?:one|a\s+single))\s+"
    r"(?:(?!(?:a|an|the|this|that|its|their|my|our|his|her)\b)[\w-]+\s+)*$", re.I)
_AUTO_REPORT_CONTENT = re.compile(
    r"\b(?:quoted|cited|repeated|relayed)\s+(?:an?|the)\s+(?:[\w-]+\s+){0,3}"
    r"(?:rumou?r|allegation|claim|guess|supposition)\s*$", re.I)
_AUTO_DEVICE_CONDITION = re.compile(r"\b(?:if|unless|whether)\b", re.I)


def _get_auto_fronted_report_span(clause, predicate_start):
    """Locate a comma-delimited report directly before the device subject."""
    comma = clause.rfind(",", 0, predicate_start)
    if comma < 0:
        return None
    subject = clause[comma + 1:predicate_start].lstrip()
    if subject and not _AUTO_DEVICE_MODIFIERS.fullmatch(subject):
        return None
    start = clause.rfind(",", 0, comma) + 1
    opener = clause[start:comma].strip()
    # The shorter list in every policy, so saved grammars replay unchanged.
    # The fresh policy never lets this span force speech (#2625 round 32).
    if re.match(r"as\s+", opener, re.I) and _AUTO_QUALIFIER_VERB.search(opener):
        return start, comma
    return None


def _is_auto_unasserted_emission(clause, event, *, source, qualifier_policy):
    if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES:
        front = _get_auto_fronted_report_span(clause, event.start())
        if front and _is_auto_predicate_qualifier(source[front[0]:front[1]], qualifier_policy=qualifier_policy):
            if qualifier_policy is True:
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            return True
    # A fronted adjunct can itself name a real event ("if during the trial
    # which the radio announced, ..."). The condition governs its main predicate.
    before = clause[:event.start()].rsplit(",", 1)[-1]
    if _AUTO_DEVICE_CONDITION.search(before):
        for relative in _AUTO_ADJUNCT_RELATIVE.finditer(clause + ","):
            if relative.end(1) <= event.start() < relative.end():
                before = clause[relative.end(1):event.start()]
                break
    # A following clause may ask its own question. Only an attached condition
    # (including one introduced directly after a comma) governs this event.
    tail = _AUTO_DATE_COMPLEMENT.split(clause[event.end():], 1)[0]
    continuation, comma, following = tail.partition(",")
    conditional = bool(_AUTO_DEVICE_CONDITION.search(before) or (comma and re.match(r"\s*had\s+", before, re.I))
                       or re.search(r"\b(?:if|unless)\b", continuation, re.I)
                       or re.match(r"\s*(?:only\s+)?(?:if|unless)\b", following, re.I))
    if conditional and qualifier_policy is True:
        # "as if on cue", "even if nobody listened", ", if the log is right" and
        # a real condition share these words. None denies the emission, so the
        # fresh policy never lets one force speech (#2625 round 33).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    return bool(_AUTO_NEGATIVE_DEVICE.search(before) or conditional)


_AUTO_QUALIFIER_OPENER = re.compile(
    r"(?:according\s+to|or\s+so|(?:only\s+)?(?:if|unless)|as\s+(?:if|though))\b", re.I)
_AUTO_QUALIFIER_AS_FAR_AS = re.compile(r"as\s+far\s+as\b", re.I)
_AUTO_QUALIFIER_AS_FAR_EPISTEMIC = re.compile(
    r"\b(?:know[ns]?|knew|tell|remember(?:s|ed)?|recall(?:s|ed)?|believ(?:e|es|ed)|"
    r"suspect(?:s|ed)?|understand(?:s)?|understood|see[ns]?|saw|hear[ds]?|aware)\b", re.I)
# Equative "as <adj/adv> as" introduces timing or manner rather than a report.
_AUTO_QUALIFIER_EQUATIVE_AS = re.compile(
    r"as\s+(?!far\s+as\b|the\b|an?\b|this\b|that\b|these\b|those\b|"
    r"my\b|your\b|his\b|her\b|its\b|our\b|their\b|"
    r"was\b|were\b|is\b|are\b|had\b|has\b|have\b)[\w'-]+\s+as\b", re.I)
# "as Tom as well as Harrow believed", "as Tom as well believed": the second
# "as" opens "as well" or "as much" rather than the standard of a comparison,
# so "Tom" is (part of) a subject, not an equative head.
_AUTO_QUALIFIER_AS_COORDINATOR = re.compile(r"\s+(?:well|much)\b", re.I)
_AUTO_QUALIFIER_STRANDED_PREP = re.compile(r"\s+(?:at|to|of|on|upon|about|for|against|with|over|by)\b", re.I)
# "as for", "as to" and "as against" set a topic or a contrast. The source
# group can name where the host claim came from, as "according to" does
# ("as per the report", "as in the clerk's account", "as of today's report",
# "as with the clerk's other claims"), so its lead cannot decide alone (#2625).
_AUTO_QUALIFIER_PREP_AS = re.compile(r"as\s+(?:(?P<source>per|in|of|at|with)|for|to|against)\b", re.I)
_AUTO_QUALIFIER_NON_COMMENT_LEAD = re.compile(
    r"(?:which|who|whom|whose|that|where|when|whenever|wherever|while|whilst|"
    r"after|before|until|till|since|once|because|although|though|whereas|even)\b", re.I)
_AUTO_QUALIFIER_FRONTED_ADJUNCT = re.compile(
    r"(?:as|when|whenever|while|whilst|after|before|until|till|since|once|"
    r"because|although|though|even)\b", re.I)
_AUTO_QUALIFIER_SEGMENT_LEAD = re.compile(
    rf"\b(?:{_AUTO_QUALIFIER_OPENER.pattern}|{_AUTO_QUALIFIER_FRONTED_ADJUNCT.pattern})", re.I)
_AUTO_QUALIFIER_HEAD_SUBORDINATOR = re.compile(
    r"\b(?:when|whenever|while|whilst|before|after|until|till|since|because|"
    r"although|though|if|unless|whether|whereas)\b", re.I)
_AUTO_QUALIFIER_NOUN_PREFIX = re.compile(
    r"(?:^|\s)(?:the|an?|this|that|these|those|my|your|his|her|its|our|their|"
    r"some|any|each|every|no|such|[\w’'-]+[’']s)\s+$", re.I)
_AUTO_QUALIFIER_CLAUSE_NEG = re.compile(
    r"\b(?:not|never|no\s+longer|nobody|no\s+one|none|neither|nor|no(?!\s+doubt\b)|"
    r"hardly|scarcely|(?:fail(?:s|ed)?|refus(?:e|es|ed)|unable)\s+to)\b|n[’']t\b", re.I)
_AUTO_QUALIFIER_EPISTEMIC_ADV = re.compile(
    r"\b(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"allegedly|reportedly|purportedly|ostensibly|mistakenly|wrongly|falsely|incorrectly)\b", re.I)
_AUTO_QUALIFIER_BARE_UNCERTAIN = re.compile(
    r"(?:(?:not|never)\s+(?:confirmed|verified|proved|proven|established|certain|sure)|"
    r"unconfirmed|unverified|uncertain|unclear|doubtful|questionable|"
    r"purportedly|ostensibly|rumou?red|alleged|supposed|suspected)", re.I)
_AUTO_QUALIFIER_VERB = re.compile(
    r"\b(?:"
    r"(?P<report>claim(?:s|ed)?|suppos(?:e|es|ed)|imagin(?:e|es|ed)|pretend(?:s|ed)?|"
    r"guess(?:es|ed)?|assum(?:e|es|ed)|believ(?:e|es|ed)|thinks?|thought|says?|said|"
    r"insist(?:s|ed)?|alleg(?:e|es|ed)|rumou?r(?:s|ed)?|argu(?:e|es|ed)|"
    r"suggest(?:s|ed)?|suspect(?:s|ed)?|speculat(?:e|es|ed)|surmis(?:e|es|ed)|"
    r"presum(?:e|es|ed)|reckon(?:s|ed)?|report(?:s|ed)?|seem(?:s|ed)?|appear(?:s|ed)?|"
    r"theori[sz](?:e|es|ed)|conjectur(?:e|es|ed)|hypothesi[sz](?:e|es|ed))|"
    r"(?P<challenge>den(?:y|ies|ied)|doubt(?:s|ed)?|disput(?:e|es|ed)|question(?:s|ed)?|"
    r"contest(?:s|ed)?|challeng(?:e|es|ed)|contradict(?:s|ed)?|refut(?:e|es|ed)|reject(?:s|ed)?)|"
    r"(?P<factive>confirm(?:s|ed)?|verif(?:y|ies|ied)|prov(?:e|es|ed)|proven|"
    r"show(?:s|ed)?|shown|establish(?:es|ed)?|record(?:s|ed)?|not(?:es|ed)|"
    r"certif(?:y|ies|ied)|demonstrat(?:e|es|ed)|attest(?:s|ed)?)|"
    r"(?P<uncertain_adj>unconfirmed|unverified|uncertain|unclear|doubtful|questionable)"
    r")\b", re.I)
# The fresh policy's report list (#2625): the reporting verbs above plus the
# public verbs of Biber (1988), as listed in Nini's Multidimensional Analysis
# Tagger, that report a statement without presupposing it and take no person
# object. Factive (admit, disclose), commissive (promise, vow), predictive
# (predict, forecast), person-object (warn, tell) and multi-sense (add,
# repeat, reply, write) verbs are left out: the Step 1 model decides them.
# Saved grammars keep _AUTO_QUALIFIER_VERB, so archived runs replay unchanged.
_AUTO_PUBLIC_REPORT_VERB = (
    r"affirm(?:s|ed)?|announc(?:e|es|ed)|assert(?:s|ed)?|boast(?:s|ed)?|comment(?:s|ed)?|"
    r"complain(?:s|ed)?|contend(?:s|ed)?|declar(?:e|es|ed)|explain(?:s|ed)?|hint(?:s|ed)?|"
    r"maintain(?:s|ed)?|mention(?:s|ed)?|proclaim(?:s|ed)?|protest(?:s|ed)?|remark(?:s|ed)?|"
    r"stat(?:e|es|ed)|swear(?:s)?|swore|sworn|testif(?:y|ies|ied)")
_AUTO_FRESH_QUALIFIER_VERB = re.compile(_AUTO_QUALIFIER_VERB.pattern.replace(
    "(?P<report>", f"(?P<report>{_AUTO_PUBLIC_REPORT_VERB}|", 1), re.I)
_AUTO_QUALIFIER_ADJUNCT_PIECE = (
    r"(?:"
    r"(?:earlier|later|then|now|once|still|already|recently|yesterday|today|tonight|"
    r"beforehand|afterwards?|here|there|too|also|indeed|widely|openly|privately|"
    r"quietly|briefly|wrongly|falsely|mistakenly|incorrectly|apparently|supposedly|"
    r"allegedly|reportedly|perhaps|so\s+far|"
    r"at\s+(?:first|all|least|once|noon|midnight|dawn|dusk)|"
    r"at\s+(?:the|that)\s+(?:time|moment|point|hour|meeting|hearing|trial|reading)|"
    r"on\s+(?:that|the)\s+(?:day|morning|evening|night|occasion)|"
    r"for\s+(?:a\s+(?:while|moment|time)|days|hours|minutes|weeks|years|some\s+time)|"
    r"by\s+(?:then|noon|midnight|now))|"
    r"(?:by|to)\s+(?:(?:the|an?|this|that|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}(?:no\s+one|[\w’'-]+)|"
    r"(?:in|during|before|after|since|from|until|till|over|throughout|within)\s+"
    r"(?:(?:the|an?|this|that|these|those|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+"
    r")"
)
_POSTDET_QUANTIFIERS = frozenset({"each", "every", "few", "many", "several", "some"})
_TIME_QUANTITY = "|".join(sorted(_NUMBER_WORDS | _POSTDET_QUANTIFIERS))
_TIME_UNIT = r"(?:moment|second|minute|hour|day|week|month|year)s?"
_DURATION = (
    rf"(?:(?:an?\s+)?(?:{_TIME_QUANTITY}|\d+)\s+"
    r"|(?:(?:half|a\s+quarter\s+of)\s+)?an?\s+)?"
    rf"{_TIME_UNIT}"
)

# A measure needs a temporal head: "a second earlier" leaves the report's
# object open, whereas "a second code earlier" supplies that object.
_AUTO_REPORT_TIME = (
    rf"(?:(?:(?:only|just|about|nearly|almost)\s+)?{_DURATION}\s+"
    r"(?:ago|before|after|earlier|later|previously|afterwards?)|"
    r"(?:just|right|only|even)\s+(?:then|now|today|yesterday|tonight)|"
    r"(?:shortly|immediately|long|much|slightly|a\s+little)\s+(?:before|after|earlier|later)|"
    r"(?:last|this|that|the\s+(?:previous|following))\s+(?:very\s+)?"
    r"(?:morning|afternoon|evening|night|week|month|year))"
)


# Fresh policy builds its past-day tails from _AUTO_FRESH_PAST_DAY (single source,
# Rule 15) so a past date can never both date an emission and look like the
# report verb's overt object (#2625 round 34). Saved grammars keep _AUTO_REPORT_TIME.
# A short adjunct may come before the past day: a preposition and up to two
# words ("at 5 p.m. yesterday", "at six last night") or an -ly adverb ("loudly
# yesterday"). A clock time or an adverb then cannot make the past day look
# like part of the verb's object, while "said the code the day before" keeps
# its object (#2691).
_AUTO_PAST_DAY_ADJUNCT = rf"(?:(?:{_AUTO_BOUND_SINGLE_PREPS})\s+(?:[\w.’'-]+\s+){{0,2}}|[\w’'-]+ly\s+)"
_AUTO_FRESH_REPORT_TIME = rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_PAST_DAY_ADJUNCT}?(?:{_AUTO_FRESH_PAST_DAY.pattern}))"


def _compile_auto_qualifier_tail(adjunct):
    return re.compile(
        rf"^(?:\s+to\s+(?:have\s+)?(?:know[ns]?|verif(?:y|ied)|confirm(?:ed)?|prov(?:e|ed|en)|"
        rf"believ(?:e|ed)|suspect(?:ed)?|remember(?:ed)?|recall(?:ed)?|seen|heard|witnessed))?"
        rf"(?:\s+{adjunct}){{0,2}}\s*$", re.I)


_AUTO_TIMED_QUALIFIER_TAIL = _compile_auto_qualifier_tail(rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_QUALIFIER_ADJUNCT_PIECE})")
_AUTO_QUALIFIER_TAILS = {
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES: _compile_auto_qualifier_tail(_AUTO_QUALIFIER_ADJUNCT_PIECE),
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    MATRIX_REPORT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    True: _compile_auto_qualifier_tail(
        rf"(?:{_AUTO_FRESH_REPORT_TIME}|(?:in|during|from)\s+\d+\s*–\s*\d+|{_AUTO_QUALIFIER_ADJUNCT_PIECE})"),
}

# Read the finite matrix predicate from the left. Once its subject and verb
# are accounted for, the existing tail grammar decides whether its object
# is open. The spelling or length of an embedded subject is immaterial.
_AUTO_REPORT_GOVERNOR = re.compile(rf"\b(?:{_AUTO_QUALIFIER_VERB.pattern}|{_HISTORY_PAST_VERB})\b", re.I)
# A restrictive relative in the matrix subject has its own finite head.
# Once its predicate and object are complete, the matrix report can follow.
_AUTO_REPORT_RELATIVE_HEAD = re.compile(
    rf"\b(?:(?i:who|whom|that)(?:\s+{_CLAUSE_SUBJECT})?|"
    rf"(?i:which|whose)(?:\s+{_AUTO_CLAUSE_NOMINAL})?)"
    rf"(?:\s+(?i:{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}))*\s+$")
_AUTO_REPORT_NOMINAL_LEAD = re.compile(
    rf"{_AUTO_DETERMINER}\s+(?:{_AUTO_MODIFIER}\s+)*$", re.I)

# Protect a prenominal participle only with a nominal head still to come.
# A complete subject followed by a manner adverb can already take a verb.
_AUTO_REPORT_DET = rf"(?:{_AUTO_DETERMINER}|these|those|each|every|some|any|both|several|many|no)"
_AUTO_REPORT_ADVERB = rf"(?:{_AUTO_MODIFIER}|very|too|so|much|more|less|most|least|rather|quite|well|all|never)"
_AUTO_REPORT_PARTICIPLE = rf"(?:[\w’'-]+ed|{_AUTO_IRREGULAR_PARTICIPLE})"
_AUTO_REPORT_NOUN = (
    rf"(?!(?:{_AUTO_REPORT_DET}|{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    rf"who|whom|whose|which|and|but|or|of|that|just|earlier|later|yesterday|today|tonight|"
    rf"tomorrow|last|next|all|{_HISTORY_PAST_VERB}|thought)\b){_AUTO_COMMON_WORD}")
_AUTO_REPORT_PREMODIFIERS = re.compile(
    rf"^(?:{_AUTO_REPORT_DET}\s+)?(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{0,3}}"
    rf"(?:(?:{_AUTO_REPORT_ADVERB}\s+){{0,4}}{_AUTO_REPORT_PARTICIPLE}\s+){{1,3}}"
    rf"(?=(?P<head>(?-i:(?=[a-z])){_AUTO_REPORT_NOUN}\b))", re.I)
# Two adjacent subjects can introduce an object relative without "whom".
# A preposition between them instead attaches a noun to the matrix subject.
_AUTO_REPORT_NP = rf"(?:{_AUTO_REPORT_DET}\s+)?{_AUTO_REPORT_NOUN}(?:\s+{_AUTO_REPORT_NOUN}){{0,3}}?"
_AUTO_REPORT_PERSON = rf"(?:{_AUTO_PERSONAL_READER}|it)"
_AUTO_REPORT_NAME = r"(?-i:[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,2})"
_AUTO_REPORT_REL_SUBJECT = (
    rf"(?:{_AUTO_REPORT_PERSON}|{_AUTO_REPORT_NAME}|{_AUTO_REPORT_DET}\s+{_AUTO_REPORT_NOUN}"
    rf"(?:\s+{_AUTO_REPORT_NOUN}){{0,2}}?|(?=[a-z]+s\b){_AUTO_REPORT_NOUN})")
_AUTO_REPORT_REL_PREDICATE = (
    rf"(?:{_AUTO_REPORT_ADVERB}\s+){{0,2}}(?:"
    rf"(?:{_AUTO_AUXILIARY}|did|does|do|have)\s+(?:(?:not|been|{_AUTO_MODIFIER})\s+){{0,3}}[\w’'-]+|"
    rf"{_HISTORY_PAST_VERB}|{_AUTO_QUALIFIER_VERB.pattern}|[a-z]+s)")
_AUTO_REPORT_OBJECT_RELATIVE = re.compile(
    rf"{_AUTO_REPORT_NP}(?:\s+(?:of|{_AUTO_BOUND_SINGLE_PREPS})\s+{_AUTO_REPORT_NP}){{0,2}}?"
    rf"\s+(?:(?P<marker>whom|which|that)\s+)?(?P<actor>{_AUTO_REPORT_REL_SUBJECT})"
    rf"\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
_AUTO_REPORT_EMBEDDED_CLAUSE = re.compile(
    rf"\s+(?:that\s+)?{_AUTO_REPORT_REL_SUBJECT}\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
# "after the hearing" can date the relative, or "after the clerk guessed" can
# be a clause that leaves no matrix verb. Neither reading is chosen.
_AUTO_REPORT_RELATIVE_SUBORDINATE = re.compile(rf"\s+{_AUTO_QUALIFIER_HEAD_SUBORDINATOR.pattern}", re.I)


def _get_auto_report_subject_span(clause):
    """Return (relative_start, end) for subject material that cannot predicate this clause.

    clause[relative_start:end] is a relative inside the subject. Its negation
    does not apply to the matrix report. An unclear subject keeps the
    shorter span instead of guessing a longer one.
    """
    nominal = base = 0
    modifiers = _AUTO_REPORT_PREMODIFIERS.match(clause)
    # A participle modifies the next noun only if that subject still has a
    # verb ("the much disputed account suggested", not "reported yesterday").
    if modifiers and _AUTO_REPORT_GOVERNOR.search(clause, modifiers.end("head")):
        nominal, base = modifiers.end(), modifiers.end("head")
    relative = _AUTO_REPORT_OBJECT_RELATIVE.match(clause, nominal)
    if not relative:
        return base, base
    # A finite verb between the purported subjects instead introduces a
    # complement ("the guide says the clerk thinks ...").
    for verb in _AUTO_REPORT_GOVERNOR.finditer(clause, nominal, relative.start("actor")):
        prefix = clause[nominal:verb.start()]
        if prefix.strip() and not _AUTO_QUALIFIER_NOUN_PREFIX.search(prefix):
            return base, base
    end = relative.end()
    # The relative can itself contain a finite complement. Leave room for
    # the matrix verb after it ("the guide we thought Nola had seen said").
    while embedded := _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end):
        if not _AUTO_REPORT_GOVERNOR.search(clause, embedded.end()):
            break
        end = embedded.end()
    # A name can also complete the original subject ("the guide Inez",
    # "Lena Torres"). Without a separate matrix verb, keep that reading.
    if (not relative["marker"] and not re.fullmatch(_AUTO_REPORT_PERSON, relative["actor"], re.I)
            and re.fullmatch(_AUTO_REPORT_NAME, relative["actor"])
            and (not _AUTO_REPORT_GOVERNOR.search(clause, end)
                 or _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end))):
        return base, base
    if _AUTO_REPORT_RELATIVE_SUBORDINATE.match(clause, end):
        return base, base
    return relative.start("marker" if relative["marker"] else "actor"), end


_AUTO_QUALIFIER_BARE_PASSIVE = frozenset({"rumored", "rumoured", "alleged", "supposed", "suspected"})


def _get_auto_matrix_report_end(clause, allowed_tail, start):
    """Find the last offset that can supply the host report predicate."""
    for predicate in _AUTO_REPORT_GOVERNOR.finditer(clause, start):
        before = clause[:predicate.start()]
        if (not before.strip() or _AUTO_QUALIFIER_NOUN_PREFIX.search(before)
                or _AUTO_REPORT_NOMINAL_LEAD.fullmatch(before)
                or _AUTO_REPORT_RELATIVE_HEAD.search(before)):
            continue
        tail = clause[predicate.end():]
        # A generic past participle can modify a subject ("well trained
        # inspector"). Require an overt clause before treating it as a
        # matrix verb outside the report vocabulary.
        if not predicate.lastgroup and not (_AUTO_RELATIVE_ASIDE.match(tail) or _HISTORY_SUBJECT.match(tail)):
            continue
        conjunction = re.search(r"\s+(?:and|or|but)\s+", tail, re.I)
        if conjunction and allowed_tail.fullmatch(tail[:conjunction.start()]):
            continue
        # A nominal report may itself be the subject of the next verb.
        # With no intervening subject, leave that predicate in scope.
        next_word = re.match(r"\s+([\w’'-]+)\b", tail)
        if next_word and (re.fullmatch(_AUTO_AUXILIARY, next_word[1], re.I)
                          or _AUTO_QUALIFIER_VERB.fullmatch(next_word[1])):
            continue
        return predicate.end()
    return len(clause)


class AutoQuoteRoleAbstention(Exception):
    """Auto's rules and the dependency parse did not confirm the same report verb (#2625).

    Raised while one quote's role is being decided. The quote is then left
    to the Step 1 model, exactly as an ambiguous reading is.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# Recorded when a qualifier, aside or fronted clause would mark a device's own
# emission unasserted. The fresh policy never lets that force speech: a
# temporal or manner reading ("as the sun appeared", "as if in reply")
# asserts the emission, and neither the rules nor the parse can tell (#2625).
EMISSION_FRAME_QUALIFIER = "emission_frame_qualifier"


def _is_auto_predicate_qualifier(inner, *, qualifier_policy=False, factive_qualifies=False):
    """Whether this aside qualifies the host claim rather than describing its subject.

    The fresh policy (True) is report_subject_v1's grammar with the longer
    report list, accepted only when a dependency parse picks the same matrix
    report verb. Otherwise it raises AutoQuoteRoleAbstention.
    factive_qualifies (fresh policy only) counts an asserted factive report
    as a qualifier too; saved grammars never see it.
    """
    if qualifier_policy is not True:
        return _get_auto_predicate_qualifier_reading(inner, qualifier_policy=qualifier_policy)[0]
    result, verb = _get_auto_predicate_qualifier_reading(
        inner, qualifier_policy=True, report_verbs=_AUTO_FRESH_QUALIFIER_VERB,
        factive_qualifies=factive_qualifies)
    if verb is not None:
        import quote_role_parser
        reason = quote_role_parser.get_report_verb_disagreement(
            *verb, report_verb_pattern=_AUTO_FRESH_QUALIFIER_VERB)
        if reason:
            raise AutoQuoteRoleAbstention(reason)
    return result


def _get_auto_predicate_qualifier_reading(inner, *, qualifier_policy=False, report_verbs=_AUTO_QUALIFIER_VERB,
                                          factive_qualifies=False):
    """Return (qualifies, verb) under one saved grammar.

    verb is (clause, start, end) for the matrix report verb the grammar chose,
    or None when no report verb could decide the answer. report_verbs is the
    report list the clause is read with; saved grammars keep the default.
    factive_qualifies makes a factive report qualify even when not negated.
    """
    nested = _get_auto_closed_asides(inner, fresh=qualifier_policy is True)
    blanked = _blank_auto_spans(inner, nested)
    lead_trim = len(blanked) - len(blanked.lstrip())
    body = blanked.strip()
    if not qualifier_policy:
        if re.match(r"(?:according\s+to|or\s+so|if|unless|as\s+(?:if|though))\b", body, re.I):
            return True, None
        if re.match(r"as\s+", body, re.I):
            return bool(_AUTO_UNASSERTED.search(body) or _AUTO_NEGATION.search(body)
                        or re.search(r"\bsuspect(?:s|ed)?\b", body, re.I)), None
        # A complete comment clause ("the clerk guessed") can qualify the
        # interrupted predicate. A relative with its own complement cannot.
        report = _AUTO_UNASSERTED.search(body)
        return bool((report and report.end() == len(body) and not _AUTO_RELATIVE_ASIDE.match(body))
                    or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body) or _UNASSERTED.fullmatch(body)), None
    if not body:
        return False, None
    if _AUTO_QUALIFIER_OPENER.match(body):
        return True, None
    if far := _AUTO_QUALIFIER_AS_FAR_AS.match(body):
        if _AUTO_QUALIFIER_AS_FAR_EPISTEMIC.search(body):
            return True, None
        # "as far as the gate" and "as far as the clerk could judge" differ
        # only by a verb the list lacks, so the rules name no verb (#2625).
        return False, (body[far.end():].lstrip(), None, None)
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body)
            or _UNASSERTED.fullmatch(body)
            or _AUTO_QUALIFIER_BARE_UNCERTAIN.fullmatch(body)):
        return True, None
    # A lead that can also attribute the host names no verb, so the saved
    # grammars' False stands for them while the fresh policy abstains (#2625).
    if equative := _AUTO_QUALIFIER_EQUATIVE_AS.match(body):
        if _AUTO_QUALIFIER_AS_COORDINATOR.match(body, equative.end()):
            return False, (body[2:].lstrip(), None, None)
        return False, None
    if prep := _AUTO_QUALIFIER_PREP_AS.match(body):
        return False, ((body[prep.end():].lstrip(), None, None) if prep["source"] else None)
    lead = re.match(r"(?P<kind>as|so)\s+", body, re.I)
    if lead:
        has_as = lead["kind"].casefold() == "as"
        clause_offset = lead.end()
        clause = body[clause_offset:]
    else:
        if _AUTO_QUALIFIER_NON_COMMENT_LEAD.match(body):
            # "even though" and "even if" are settled by their subordinator;
            # "even as the clerk suspected" and "even the clerk claimed" can
            # attribute the host, so the rules name no verb for them.
            even = re.match(r"even\s+", body, re.I)
            if even and not _AUTO_QUALIFIER_HEAD_SUBORDINATOR.match(body, even.end()):
                return False, (body[even.end():], None, None)
            return False, None
        has_as = False
        clause_offset = 0
        clause = body
    # An evidential/comment clause qualifies the host only when its verb takes
    # a gap complement (the host claim) rather than an overt object or nested clause.
    allowed_tail = _AUTO_QUALIFIER_TAILS[qualifier_policy]
    relative_start, subject_end = _get_auto_report_subject_span(clause) if qualifier_policy in _AUTO_REPORT_SUBJECT_POLICIES else (0, 0)
    stop = (_get_auto_matrix_report_end(clause, allowed_tail, subject_end)
            if qualifier_policy in _AUTO_MATRIX_REPORT_POLICIES else len(clause))
    examined = None
    stranded = False
    for match in report_verbs.finditer(clause, subject_end, stop):
        head = clause[:match.start()]
        tail = clause[match.end():]
        if _AUTO_QUALIFIER_HEAD_SUBORDINATOR.search(head) or _AUTO_QUALIFIER_NOUN_PREFIX.search(head):
            continue
        examined = verb = (clause, match.start(), match.end())
        if not allowed_tail.fullmatch(tail):
            # An overt clausal complement can contain another report verb.
            # That embedded verb cannot supply the matrix report's missing object.
            if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and _AUTO_COMPLEMENT_THAT.match(tail.lstrip()):
                return False, verb
            # "as the clerk hinted at": a stranded preposition leaves its
            # object, which can be the host claim, unsaid rather than overt.
            prep = _AUTO_QUALIFIER_STRANDED_PREP.match(tail)
            stranded = stranded or bool(prep and allowed_tail.fullmatch(tail[prep.end():]))
            continue
        verb_end = lead_trim + clause_offset + match.end()
        if any(start >= verb_end and not allowed_tail.fullmatch(" " + _get_auto_aside_inner(inner, start, stop).strip())
               for start, stop in nested):
            continue
        # A relative inside the subject does not negate the matrix verb.
        scope = clause[:relative_start] + clause[subject_end:match.start()]
        negated = bool(_AUTO_QUALIFIER_CLAUSE_NEG.search(scope) or _AUTO_QUALIFIER_CLAUSE_NEG.search(tail))
        if not has_as and not lead and not head.strip():
            # Bare single-word forms without a subject only qualify as passive
            # uncertainty/report participles or negated verifications.
            if not (match["uncertain_adj"] or match[0].casefold() in _AUTO_QUALIFIER_BARE_PASSIVE
                    or (match["factive"] and negated)):
                continue
        if _AUTO_QUALIFIER_EPISTEMIC_ADV.search(head) or _AUTO_QUALIFIER_EPISTEMIC_ADV.search(tail):
            return True, verb
        if match["report"]:
            return True, verb
        if match["challenge"] or match["uncertain_adj"]:
            return not negated, verb
        if match["factive"]:
            return negated or factive_qualifies, verb
    if stranded:
        # The rules cannot tell that gap from an object, so they name no verb.
        return False, (clause, None, None)
    # Every report verb took an overt object, or a non-report governor bounded
    # the search before any report verb was examined. That governor has an
    # overt clause after it, so it answers False whether or not it reports;
    # the parse must confirm it is the matrix verb.
    if stop < len(clause):
        bound = re.search(r"\S+$", clause[:stop])
        if examined is not None or (
                report_verbs.search(clause)
                and not report_verbs.fullmatch(bound[0])):
            return False, (clause, bound.start(), stop)
    if examined is None:
        # The rules named no listed matrix verb: a head subordinator or noun
        # prefix hid one, or the verb ("announced") is not on the list. No
        # token can be compared, so the clause is left to the Step 1 model (#2625).
        return False, (clause, None, None)
    return False, examined


def _iter_auto_evidence_clauses(prior, boundary, host=None, *, ordered=False, joined=False, scoped=False,
                                qualifier_policy=False, past_day=_AUTO_PAST_DAY):
    """Yield ordered device evidence with its enclosing clause and dating context.

    A complete aside is blanked from its host clause, so an attached modifier
    never dates the host's event, and is then evaluated as its own span. Its
    silence also needs an asserted host, and a past host dates that silence
    and any event in a relative aside that gives no date of its own. A
    fronted relative ends at its comma only when nothing between them is an
    emitter or a silence; otherwise that comma may close the main clause, and
    a date before that evidence may belong to the relative, so it dates no
    event.
    """
    fresh = qualifier_policy is True
    asides = _get_auto_closed_asides(prior, fresh=fresh)
    if ordered:
        outer = []
        for span in asides:
            if not outer or span[0] >= outer[-1][1]:
                outer.append(span)
        asides = outer
    text = _blank_auto_spans(prior, asides)
    unclear = []
    unasserted_starts = set()
    emission, silence = _get_auto_device_patterns(joined, fresh)
    if fresh and _AUTO_UNCERTAIN_EMISSION.search(_mask_auto_abbreviation_dots(text, spans=True)):
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    scan = _mask_auto_abbreviation_dots(text) if fresh else text
    for match in _AUTO_ADJUNCT_RELATIVE.finditer(scan):
        relative = text[match.end(1):match.end()]
        evidence = emission.search(relative) or silence.search(relative)
        suffix = text[match.end() + 1:].lstrip()
        state = silence.search(suffix) if ordered and evidence else None
        direct_state = state and state["subject"] and _AUTO_DEVICE_MODIFIERS.fullmatch(suffix[:state.start()])
        absence = (joined and state and state.start() == 0 and state[0].lower().startswith("no")
                   and _AUTO_DEVICE_ABSENCE_TAIL.match(suffix, state.end()))
        if direct_state or absence:
            if joined:
                # Splitting the two predicates must retain the governing matrix
                # ("claimed that during ...", "if during ...") of the second.
                lead_parts = re.split(boundary, scan[:match.start()], flags=re.I)
                lead = text[match.start() - len(lead_parts[-1]):match.start()]
                matrix = lead + suffix[:state.end()]
                if not _is_auto_asserted_state(matrix, len(matrix), len(matrix), "", qualifier_policy=qualifier_policy):
                    unasserted_starts.add(match.end() + 1)
            text = text[:match.end()] + ";" + text[match.end() + 1:]
            scan = scan[:match.end()] + ";" + scan[match.end() + 1:]
        if evidence:
            unclear += [day.span() for day in past_day.finditer(text, match.end(1), match.end(1) + evidence.start())]
        else:
            text = _blank_auto_spans(text, [(match.end(1), match.end())])
            scan = _blank_auto_spans(scan, [(match.end(1), match.end())])
    dating = _blank_auto_spans(text, unclear)
    offset = 0
    parts = re.split(f"({boundary})", scan, flags=re.I)
    for part, terminator in zip(parts[::2], [*parts[1::2], ""]):
        clause = text[offset:offset + len(part)]
        source = prior[offset:offset + len(part)]
        clause_host = host
        if offset in unasserted_starts:
            clause_host = (False, bool(host and host[1]), bool(host and host[2]))
        dates = dating[offset:offset + len(clause)]
        children = [(start - offset, end - offset) for start, end in asides
                    if offset <= start < offset + len(clause)]
        if not ordered:
            yield clause, source, terminator, host, dates, host is None, _get_auto_device_mentions(clause)
        cursor = 0
        if joined:
            # Scan the complete host once. A predicate interrupted by a child
            # takes effect when its final word appears, after that child.
            events = _get_auto_device_mentions(clause, joined=True, fresh=fresh)
            if scoped and events:
                # Children still contribute their own events in source order.
                # Only a qualifier interrupting this predicate governs its assertion.
                qualifiers = [start for start, stop in children
                              if _is_auto_predicate_qualifier(
                                  _get_auto_aside_inner(prior, offset + start, offset + stop),
                                  qualifier_policy=qualifier_policy)]
                if qualifier_policy is True and any(match.start() < start < end for end, kind, match in events
                                                    if kind == "emission" for start in qualifiers):
                    raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                events = [(end, kind, match) for end, kind, match in events
                          if not any(match.start() < start < end for start in qualifiers)
                          and not (kind == "emission" and _is_auto_unasserted_emission(
                              clause, match, source=source, qualifier_policy=qualifier_policy))]
            pending = iter(events)
            mention = next(pending, None)
        for local, end in [*children, (len(clause), len(clause))]:
            if ordered:
                if joined:
                    mentions = []
                    while mention is not None and mention[0] <= local:
                        mentions.append(mention)
                        mention = next(pending, None)
                else:
                    mentions = _get_auto_device_mentions(clause, cursor, local)
                yield clause, source, terminator, clause_host, dates, host is None and cursor == 0, mentions
            if local == len(clause):
                break
            inner = _get_auto_aside_inner(prior, offset + local, offset + end)
            asserted = (clause_host is None or clause_host[0]) and _is_auto_asserted_state(
                clause, local, local, terminator, qualifier_policy=qualifier_policy, source=source)
            if scoped and _AUTO_REPORT_CONTENT.search(clause[:local]):
                # A child supplying the contents of a report inherits its uncertainty.
                asserted = False
            past = (host is not None and host[1]) or bool(past_day.search(clause))
            yield from _iter_auto_evidence_clauses(
                inner, boundary, (asserted, past, bool(_AUTO_RELATIVE_ASIDE.match(inner))),
                ordered=ordered, joined=joined, scoped=scoped, qualifier_policy=qualifier_policy, past_day=past_day)
            cursor = end
        offset += len(clause) + len(terminator)


def _has_competing_auto_utterance(prior, confirmation, *, bind_events=True, bind_states=False, local_dates=False, main_clause=False, aside_spans=False, ordered=False, joined=False, scoped=False, qualifier_policy=False):
    """Return whether another emitter may have produced the confirmed sound.

    ``bind_events`` (device_event_v1) separates concessions and clears matching
    emitters on a same-device mute or an absence. ``bind_states`` (the current
    policy) additionally dates that silence and requires the narration to
    assert it: past silence clears only past events, and an embedded,
    reported, conditional or questioned silence clears nothing.
    ``aside_spans`` (the current policy) evaluates each complete aside in its
    own span; ``main_clause`` (main_clause_v1) deleted asides instead.
    """
    if qualifier_policy is True and _AUTO_COMMA_INTERRUPTED_EMISSION.search(
            _mask_auto_abbreviation_dots(prior, spans=True)):
        # "The radio, as the sun rose, played": the aside hides the emission
        # from the patterns below, which would force speech (#2625 round 32).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    heard = _AUTO_SOURCE_PLACE.search(confirmation)
    active = set()
    # Keep a timing subordinator on its own clause so a report inside
    # "while ..., the radio ..." cannot qualify the main device predicate.
    while_boundary = r"(?=\bwhile\b)" if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES else r"\bwhile\b"
    boundary = rf"[.!?;]|{while_boundary}|\b(?:but|whereas|and(?: then)?)\b"
    if bind_events:
        # Separate a fronted concession from its main event. An ordinary
        # date adjunct ("Yesterday, the radio spoke") belongs to that event.
        if qualifier_policy is True:
            masked = _mask_auto_abbreviation_dots(prior)
            chars = list(prior)
            for match in re.finditer(r"\balthough\b([^,.!?;]*),", masked, flags=re.I):
                chars[match.end() - 1] = ";"
            prior = "".join(chars)
        else:
            prior = re.sub(r"\balthough\b([^,.!?;]*),", r"although\1;", prior, flags=re.I)
        boundary += r"|\balthough\b"
    past_day = _AUTO_PAST_DAY if bind_states else re.compile(r"\byesterday\b", re.I)
    if qualifier_policy is True:
        past_day = _AUTO_FRESH_PAST_DAY
    if main_clause:
        prior = _AUTO_EVENT_ASIDE.sub(" ", prior)
        prior = _AUTO_ADJUNCT_RELATIVE.sub(r"\1", prior)
    if aside_spans:
        spans = _iter_auto_evidence_clauses(
            prior, boundary, ordered=ordered, joined=joined, scoped=scoped,
            qualifier_policy=qualifier_policy, past_day=past_day)
    else:
        parts = re.split(f"({boundary})", prior, flags=re.I)
        spans = ((clause, clause, terminator, None, clause, True, _get_auto_device_mentions(clause)) for clause, terminator in zip(parts[::2], [*parts[1::2], ""]))
    for clause, source, terminator, host, dating, first, mentions in spans:
        past = bool(past_day.search(clause))
        # An aside's own time words neither reset nor clear its host's events.
        dated = re.search(r"\btoday\b", clause, re.I)
        if first and _AUTO_TIME_TRANSITION.search(clause):
            active.clear()
        if first and dated:
            active = {item for item in active if not item[1]}
        for _, kind, mention in mentions:
            if kind == "emission":
                event = mention
                place = _AUTO_SOURCE_PLACE.search(clause)
                if (place and heard and (place["isolated"] or heard["isolated"])
                        and place["room"].casefold() != heard["room"].casefold()):
                    continue
                if local_dates:
                    past = _has_past_auto_event_date(dating, event, past_day)
                    if past and qualifier_policy is True:
                        _reject_auto_qualified_event_date(dating, event, source)
                    past = past or bool(host and host[2] and host[1] and not dated)
                active.add((_get_auto_device_identity(clause[:event.start()], event["owner"]), past))
                continue
            state = mention
            if bind_states:
                # The subject's determiner phrase belongs to the silence clause.
                phrase = _AUTO_DEVICE_MODIFIERS.search(clause[:state.start()]) if state["subject"] else None
                if not _is_auto_asserted_state(clause, phrase.start() if phrase else state.start(),
                                               state.end(), terminator, qualifier_policy=qualifier_policy, source=source) or (host and not host[0]):
                    continue
            if local_dates:
                past = _has_past_auto_event_date(clause, state, past_day) or bool(host and host[1] and not dated)
            # Silence dated to a past day says nothing about a later event.
            silenced = (lambda item: item[1]) if bind_states and past else (lambda item: True)
            if bind_events and kind == "absence":
                noun = state["modified"].casefold()
                active = {item for item in active if item[0] is None or item[0][-1] != noun or not silenced(item)}
            if not state["subject"]:
                continue
            device = _get_auto_device_identity(clause[:state.start()], state["subject"], definite=True)
            if bind_events and device and device[0] == "same":
                matches = {key for key, _ in active if key and key[-1] == device[-1]}
                if len(matches) == 1 and len(device) == 2:
                    device = matches.pop()
            if device is None:
                continue
            active = {item for item in active if item[0] != device or not silenced(item)}
    if re.search(r"\btoday\b", confirmation, re.I):
        active = {item for item in active if not item[1]}
    return bool(active)


def _get_unique_reading_head(prior, body):
    content = _AUTO_ONLY_CONTENT.search(prior)
    if content:
        return content["head"].casefold()
    words = _AUTO_ONLY_WORDS.search(prior)
    if words:
        count = words["count"].casefold()
        size = len(body.split())
        if count == str(size) or (size < len(_AUTO_SMALL_COUNTS) and count == _AUTO_SMALL_COUNTS[size]):
            return "words"
    return None


def _get_auto_reader_confirmation(subjects, prior, confirmation, *, adjacent, grounded, body):
    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None
    if grounded:
        # Quantity can flank a modifier without changing the referenced words.
        sentence = _AUTO_COUNTED_REFERENCE.sub(r"\g<lead>", sentence)
    if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES) and re.search(r"\bdistinct\b", sentence, re.I):
        head = _get_unique_reading_head(prior, body)
        if head:
            sentence = re.sub(rf"\b(this|that|these|those)\s+distinct\s+(?={head}\b)",
                              r"\1 ", sentence, flags=re.I)
    content = _AUTO_AUDIBLE_CONTENT.match(sentence)
    if (content and (not adjacent or _is_auto_reading_reference(content[0], grounded))
            and _is_bound_confirmation_remainder(sentence[content.end():].strip(), (),
                                                 binds_owner=lambda _: False, same_reading=True, adjacent=adjacent, grounded=grounded)):
        if grounded == UTTERANCE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance_v1(prior, sentence):
            return None
        if grounded == DEVICE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence, bind_events=False):
            return None
        if grounded == EVENT_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence):
            return None
        if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES) and _has_competing_auto_utterance(
                prior, sentence, bind_states=True, local_dates=grounded != TIME_AUTO_QUOTE_ROLES,
                main_clause=grounded == MAIN_CLAUSE_AUTO_QUOTE_ROLES, aside_spans=grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES),
                ordered=grounded in _AUTO_ORDERED_POLICIES, joined=grounded in _AUTO_HOST_POLICIES,
                scoped=grounded in _AUTO_SCOPED_POLICIES,
                qualifier_policy=grounded if grounded in _AUTO_QUALIFIER_POLICIES else False):
            return None
        return "SPOKEN"
    for pattern, role in ((_AUTO_OWNER_VOICE, "SPOKEN"), (_AUTO_OWNER_SILENCE, "NARRATOR"),
                          (_AUTO_OWNER_NEG_SILENCE, "NARRATOR")):
        match = pattern.match(sentence)
        if match:
            break
    else:
        return None

    readers = set()
    distinct_readers = set() if adjacent else None
    numbers = set()
    reader_pronouns = set()
    # The prior paragraph only. A blank line is dialogue_spans.BLANK_LINE, so
    # one holding spaces or tabs ends a paragraph here too (#2773).
    context = [_BLANK_LINE.split(prior)[-1]]
    plural = len(subjects) > 1
    for subject in subjects:
        noun = subject["reader"] or subject["noun"]
        qualifier = subject["qualifier"] or ""
        head = noun.split()[-1]
        group = _is_auto_bound_reader_group(head.casefold())
        if not (group or head.casefold() in _AUTO_READER_PRONOUNS
                or _is_auto_human_or_name_token(head)):
            return None
        if head.casefold() in _AUTO_READER_PRONOUNS:
            reader_pronouns.add(_AUTO_READER_PRONOUNS[head.casefold()])
        plural |= group
        if grounded and not subject["reader"]:
            descriptor = subject[0][:subject.start("noun") - subject.start()].lower().split()
            if descriptor and descriptor[-1] in {"second", "other", "different"}:
                noun = descriptor[-1] + " " + noun
        actor = _get_auto_reader(noun, qualifier)
        readers.add(actor)
        distinct = adjacent and re.match(rf"{_AUTO_DISTINCT_READER}\b", subject[0], re.I)
        if distinct:
            distinct_readers.add(actor)
        context.append(qualifier)
        numbers.update(noun.casefold().split())
        comp = (subject["complement"] or "").casefold().removeprefix("of ").removeprefix("the ")
        if comp:
            if group and _matches_noun_set(comp.split()[-1], _AUTO_BOUND_ALL_READER_WORDS):
                readers.add(_get_auto_reader(comp, qualifier))
                readers.add(_get_auto_reader(noun + " of " + comp, qualifier))
                if distinct:
                    distinct_readers.add(_get_auto_reader(comp, qualifier))
                numbers.update(comp.split())
            else:
                context.append(comp)

    if adjacent and not _is_auto_reading_reference(match["action"], grounded):
        return None
    same_reading = bool(_AUTO_REFERENCE_OBJECT.search(match["action"]))
    rivals = _get_auto_reader_rivals(". ".join(context), readers, plural,
                                     voices_carry_reading=role == "SPOKEN" and same_reading,
                                     distinct_readers=distinct_readers)

    def binds_owner(owner):
        owner = owner.casefold().removeprefix("the ")
        if owner in _AUTO_READER_PRONOUNS and reader_pronouns and len(subjects) == 1:
            return not rivals and _AUTO_READER_PRONOUNS[owner] in reader_pronouns
        if owner in {"i", "my", "we", "our", "you", "your"}:
            return False
        if owner in {"they", "them", "their", "reader", "readers", "member", "members"}:
            return plural and not rivals
        if owner in {"he", "she", "his", "her"}:
            return not plural and not rivals
        if owner in _NUMBER_WORDS:
            return plural and owner in numbers and not rivals
        ref = _get_auto_reader(owner)
        return (any(_matches_auto_reader(ref, actor) for actor in readers)
                and not any(_matches_auto_reader(ref, actor) for actor in rivals))

    owner = next(value for key, value in match.groupdict().items() if key != "action" and value)
    if (len(subjects) > 1 and role == "NARRATOR" and owner.casefold() not in
            {"they", "them", "we", "member", "members", "reader", "readers"}):
        return None
    if not binds_owner(owner):
        return None
    if _is_bound_confirmation_remainder(sentence[match.end():].strip(), (), binds_owner=binds_owner,
                                        same_reading=same_reading, adjacent=adjacent, grounded=grounded):
        return role
    return None


def _get_auto_bound_confirmation(subjects, prior, confirmation, *, suffix_truncated=False):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_bound_reader_group(heads[0]):
        return None
    if not confirmation or not confirmation.strip():
        return None
    if suffix_truncated and not re.search(r"[.!?;]", confirmation):
        return None
    subject_stems = set()
    subject_numbers = set()
    for subject in subjects:
        noun_words = subject["noun"].casefold().split()
        subject_stems.add(_auto_bound_stem(noun_words[-1]))
        subject_numbers.update(w for w in noun_words if w in _NUMBER_WORDS)
        comp = (subject["complement"] or "").casefold().split()
        if comp:
            subject_numbers.update(w for w in comp if w in _NUMBER_WORDS)
            if _matches_noun_set(comp[-1], _AUTO_BOUND_ALL_READER_WORDS):
                subject_stems.add(_auto_bound_stem(comp[-1]))
    prior_paragraph = _BLANK_LINE.split(prior or "")[-1]
    has_rival, same_stem_rivals = _find_competing_groups(prior_paragraph, subject_stems)
    for subject in subjects:
        q_rival, q_same = _find_competing_groups(subject["qualifier"] or "", subject_stems)
        has_rival |= q_rival
        same_stem_rivals |= q_same

    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None

    def owner_binds(*, pron=None, number=None, noun=None):
        if pron:
            return not has_rival
        if number:
            return (number.casefold() in subject_numbers) and not has_rival
        if noun:
            stem = _auto_bound_stem(noun)
            if stem in subject_stems and stem not in same_stem_rivals:
                return True
            if noun.casefold() in {"member", "members", "reader", "readers"}:
                return not has_rival
        return False

    for pattern, role in ((_AUTO_BOUND_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_NEG_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_VOICE_CONFIRM, "SPOKEN")):
        matched = pattern.match(sentence)
        if not matched:
            continue
        groups = matched.groupdict()
        noun = (groups.get("owner_noun") or groups.get("owner_of") or groups.get("owner_part")
                or groups.get("owner_each") or groups.get("owner_group") or groups.get("owner_no"))
        if not owner_binds(pron=groups.get("pron"), number=groups.get("num"), noun=noun):
            return None
        remainder = sentence[matched.end():].strip()
        if _is_bound_confirmation_remainder(remainder, subject_stems):
            return role
        return None
    return None


def _get_auto_collective_confirmation(subjects, confirmation):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_reader_group(heads[0]):
        return None
    # An intervening group in a location can also own "their voices".
    for subject in subjects:
        location = (subject["qualifier"] or "").strip(" ,").casefold().split()
        if any(_is_auto_reader_group(word) for word in location):
            return None
    # A later action can resolve neither the reading nor its contemporaneous
    # confirmation ("kept silent and then marked the page").
    sentence = re.split(r"[.!?;,]|\s+and\s+", confirmation, maxsplit=1, flags=re.I)[0]
    if _AUTO_SEPARATE_TIME.search(sentence):
        return None
    if _AUTO_SILENCE_CONFIRMATION.match(sentence):
        return "NARRATOR"
    voice = _AUTO_VOICE_CONFIRMATION.match(sentence)
    if voice:
        owner = voice["owner"].casefold()
        if owner == "their" or any(owner in (s["complement"] or s["noun"]).casefold().split() for s in subjects):
            return "SPOKEN"
    return None


def _get_auto_reading_manner(manner):
    return "NARRATOR" if re.fullmatch(_AUTO_BOUND_SILENT_MANNER, manner, re.I) else "SPOKEN"


def _get_auto_reading_role(prefix, suffix, has_next, policy, *, body="", starts_sentence=False, suffix_truncated=False):
    grammar = _AUTO_READING_GRAMMARS[policy]
    clause = grammar.lead.search(prefix)
    confirmation = suffix if clause else ""
    prior = prefix[:clause.start()] if clause else prefix
    if not clause:
        if has_next and grammar.lead.fullmatch(suffix.strip()):
            return None
        clause = grammar.tail.match(suffix)
        if not clause and grammar.inverted and not starts_sentence:
            clause = grammar.inverted.match(suffix)
        if clause and policy in _AUTO_READING_POLICIES:
            confirmation = suffix[clause.end():].lstrip().removeprefix(".")
    if not clause:
        return None
    subjects = []
    verb = clause["verb"].casefold()
    position = 0
    phrase = clause["subjects"]
    while position < len(phrase):
        subject = grammar.subject.match(phrase, position)
        if not subject:
            return None
        subjects.append(subject)
        conjunction = _AUTO_CONJUNCTION.match(phrase, subject.end())
        position = conjunction.end() if conjunction else subject.end()
    displays = [_is_auto_display_subject(subject, verb, policy) for subject in subjects]
    if all(displays):
        return "NARRATOR"
    if verb in {"read", "reads"}:
        if any(displays):
            return "AMBIGUOUS"
        if clause["manner"]:
            return _get_auto_reading_manner(clause["manner"])
        adverbs = (clause.groupdict().get("adverbs") or "").casefold().split()
        if policy in _AUTO_READING_POLICIES and "silently" in adverbs:
            return "NARRATOR"
        if policy in _AUTO_READER_EVENT_POLICIES:
            if suffix_truncated and not re.search(r"[.!?;]", confirmation):
                return "AMBIGUOUS"
            return _get_auto_reader_confirmation(subjects, prior, confirmation, body=body, adjacent=policy in _AUTO_ADJACENT_POLICIES, grounded=policy if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES) else False) or "AMBIGUOUS"
        if policy == BOUND_AUTO_QUOTE_ROLES:
            return _get_auto_bound_confirmation(
                subjects, prior, confirmation, suffix_truncated=suffix_truncated) or "AMBIGUOUS"
        if policy == READING_AUTO_QUOTE_ROLES:
            return _get_auto_collective_confirmation(subjects, confirmation) or "AMBIGUOUS"
        voice = _AUTO_VOICE_SUBJECT.match(confirmation)
        if voice and (voice["owner"].casefold() == "their"
                      or voice["owner"].casefold() in clause["subjects"].casefold().split()):
            return "SPOKEN"
        return "AMBIGUOUS"
    return None


_AUTO_SOUND_HEAD = re.compile(r"^\s+(?:echoes|rings)\b", re.I)
_AUTO_PREDICATE_COMPLEMENT = re.compile(
    rf"^\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_PLACEMENT_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our|us|them|me|him|each|every)\b)", re.I)


# Terrain names supply scale evidence against human carriage. A portable
# landmark leaves the ordinary passive attachment available.
_AUTO_TERRAIN_HEAD = re.compile(
    r"\b(?:mountain|cliff|ridge|valley|canyon|ravine|plateau|glacier|volcano|summit)\s*$", re.I)
_AUTO_DRIVEN_PULSE = re.compile(r"^pulsed\s+with\s+(?:an?\s+)?(?:calibration|test|drive|electrical)\s+pulse\b", re.I)


def _get_auto_sound_role(tail, policy):
    # The sound noun may be followed by a location or relative and then
    # a matrix predicate. A transitive echo verb may instead take a noun
    # modified by a participle ("echoes recorded music").
    predicate = _AUTO_READING_GRAMMARS[policy].sound.match(tail)
    if predicate:
        if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and predicate["placement"]:
            phrase = tail[predicate.start("verb"):]
            local = _AUTO_LANDMARK_PARTICIPLE.match(phrase)
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES):
                local = _AUTO_CARRIED_LANDMARK.match(phrase) or (local and not _AUTO_SOUND_ADJUNCT.match(phrase))
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES):
                placement = predicate["placement"]
                if (local and phrase.lower().startswith("carried ")
                        and _AUTO_TERRAIN_HEAD.search(placement)
                        and (policy == UTTERANCE_AUTO_QUOTE_ROLES or not re.search(r"\b(?:miniature|model|toy|cardboard|prop|replica|papier-mâché)\b",
                                          placement, re.I))):
                    return "NARRATOR"
                if _AUTO_DRIVEN_PULSE.match(phrase):
                    return "AMBIGUOUS"
            if local:
                return "SPOKEN"
        if policy in _AUTO_BOUND_POLICIES:
            return "NARRATOR"
        if (not predicate["verb"].lower().endswith("ed")
                or _AUTO_PREDICATE_COMPLEMENT.match(tail[predicate.end():])):
            return "NARRATOR"
        if _AUTO_FINITE_PREDICATE.match(tail):
            return "AMBIGUOUS"
    elif policy in _AUTO_BOUND_POLICIES and _AUTO_FINITE_PREDICATE.match(tail):
        return "AMBIGUOUS"
    if policy in _AUTO_READER_EVENT_POLICIES and _AUTO_READING_GRAMMARS[policy].audible_location.match(tail):
        return "SPOKEN"
    return None


def _compile_auto_reporting_clauses(subject, attachment, location, *, inverted=None):
    subject_verb = rf"(?P<subject>{subject}){attachment}{_AUTO_ADVERBS}\s+{_AUTO_TAG_VERB}"
    lead = rf"\b{subject_verb}{_AUTO_ADVERBS}(?:\s+{location})?\s*[:,]?\s*$"
    tail = (rf"^\s*[,;:]?\s*(?:{subject_verb}{_AUTO_ADVERBS}|"
            rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}{_AUTO_TAG_VERB}\s+(?P<inverted>{inverted or subject}){_AUTO_ADVERBS})"
            rf"(?:\s+{location})?(?=\s*[,.;:!?]|\s*$)")
    return re.compile(lead), re.compile(tail)


_AUTO_TITLE = rf"(?i:{_TAG_DOTTED_TITLE}|{'|'.join(sorted(NAME_TITLE_PREFIXES - {'the', 'his', 'her'}))})"
_AUTO_NAMED_SUBJECT = rf"(?:{_AUTO_TITLE}\s+{_TAG_WORD}(?:\s+{_TAG_WORD}){{0,2}}?|{_AUTO_ATTACHED_SUBJECT})"
_AUTO_REPORTING_ADJUNCT = rf"(?:{_AUTO_QUALIFIED_LOCATION}|(?i:in (?:unison|chorus)))"
_AUTO_REPORTING_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_GROUNDED_LEAD, _AUTO_GROUNDED_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_ATTACHED_SUBJECT, rf"(?:\s+{_AUTO_LOCATION})?", _AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_QUALIFIED_LOCATION),
    True: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_REPORTING_ADJUNCT,
        inverted=rf"(?:{_AUTO_NAMED_SUBJECT}|(?P<proper_name>{_TAG_WORD}(?:\s+{_TAG_WORD}){{1,2}}?))"),
}
_AUTO_REPORTING_CLAUSES[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[BOUND_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIME_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[READING_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
# _TAG_ABBREVIATIONS and _TAG_OTHER_TITLE are defined above (Rule 15).
_TAG_OTHER_TITLE_START = re.compile(_TAG_OTHER_TITLE, re.I)
_TAG_PERIOD = re.compile(r"[ \t]*\.")
_SOURCE_SPEECH_TAG = re.compile(
    rf"^[ \t]*(?:[,;][ \t]*)?(?:"
    rf"(?P<before>(?:{_TAG_ALIAS_TITLE}[ \t]+)?{_TAG_NAME})(?:[ \t]+(?P<adv_before>{_TAG_ADVERB}))?[ \t]+"
    rf"(?:{_SOURCE_TAG_VERBS}(?:[ \t]+(?P<adv_after>{_TAG_ADVERB}))?(?:[ \t]+to[ \t]+(?P<obj_b>{_TAG_OBJECT}))?|"
    rf"(?:told|tells)[ \t]+(?P<obj_t>{_TAG_OBJECT})(?:[ \t]+(?P<adv_after_t>{_TAG_ADVERB}))?)|"
    rf"{_SOURCE_TAG_VERBS}[ \t]+(?P<after>(?:{_TAG_OTHER_TITLE}[ \t]+)?{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB})?(?:[ \t]+to[ \t]+(?P<obj_a>{_TAG_OBJECT}))?)"
    r"(?=[ \t]*[,.!?:;])", re.IGNORECASE)
_TAG_QUOTE_PAIRS = frozenset(_PAIRED).union(_SINGLE_QUOTE_OPEN_CLOSE.items())
# Openers the next-quote guard recognises after a subject-first tag. ‘ is not
# a PAIRED convention (’ is also the apostrophe), but Gutenberg texts use it
# for the next quotation.
_TAG_NEXT_QUOTE_OPENERS = frozenset(QUOTE_MARKS).union(_SINGLE_QUOTE_OPEN_CLOSE)
# Continuation guards use the same paragraph boundary as quote pairing.
_PARAGRAPH_BREAK = _BLANK_LINE
# Gutenberg texts are hard-wrapped, so the tag's comma and the next quotation
# can be separated by one line break or by one blank line (#2388 gate 3).
_TAG_NEXT_QUOTE_WRAP = re.compile(
    rf"[ \t]*(?:{_LINE_BREAK}[ \t]*){{1,2}}")


def _get_title_key(word, *, compare_aliases=False):
    """One title-token normalizer, shared by tag-name rejection and stripping."""
    key = word.casefold().rstrip(".")
    return _ALIAS_TITLES.get(key, key) if compare_aliases else key


def _is_valid_tag_name(value):
    return bool(
        value
        and value.casefold() not in _NON_PERSON_NAME_WORDS
        and _get_title_key(value) not in NAME_TITLE_PREFIXES
        and not any(word.casefold().endswith(("'s", "’s", "'", "’"))
                    for word in value.split())
        and all(word[:1].isupper() for word in value.split())
    )


def _resolve_alias_canonical(name, aliases, alias_index=None, known_names=(), *, tag_titles=()):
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
    graph-refused registry (#2464 rev5 N3). For a title-stripped lookup,
    stop with no match if any alias hop contradicts the source title.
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
        if tag_titles:
            titles, _ = _get_speaker_title_and_words(current, compare_aliases=True)
            if titles and titles != tag_titles:
                return None
    return current


def _get_speaker_title_and_words(label, *, compare_aliases=False):
    """Split a label into its leading titles and the remaining words."""
    words = remove_silent_word_characters(str(label or "")).split()
    titles = []
    while words:
        title = _get_title_key(words[0], compare_aliases=compare_aliases)
        if titles and title == "st":
            break
        if title not in NAME_TITLE_PREFIXES and not (compare_aliases and title == "st"):
            break
        titles.append(title)
        words = words[1:]
    return titles, words


def _is_dotted_title_name(name):
    """True when a source tag name starts with a period-terminated title."""
    return bool(_DOTTED_TITLE_START.match(name or ""))


def _uses_title_lookup(name):
    """A dotted title and its spelled-out form need the same roster evidence."""
    words = name.split(None, 1)
    return _is_dotted_title_name(name) or (len(words) == 2 and words[0].casefold() in _ALIAS_TITLES)


def _get_st_surname_words(titles, words):
    """Return the name after St. or Saint, alone or following another title."""
    if titles == ["st"]:
        return words
    if (titles and "st" not in titles and len(words) > 1
            and _get_title_key(words[0], compare_aliases=True) == "st"):
        return words[1:]
    return []


def _resolve_dotted_tag_speaker(name, labels, folded_titled_candidates, aliases, alias_index):
    """Resolve a dotted or spelled-out title after checking its exact form.

    With the title removed, prefer the same spelling before trying the accent
    fold. A compatible folded titled match outranks a folded bare match.
    The tag's title must agree with any title on the canonical alias target.
    Title-stripped matches also check the original label's title and require
    the whole personal name. Source attestation alone cannot establish a
    dotted title (``Mr. Then``).
    """
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key)
    titles, words = _get_speaker_title_and_words(name, compare_aliases=True)
    if not titles or not words:
        return None
    personal_name = " ".join(words)
    personal_key = get_main_speaker_identity_key(personal_name)
    if not personal_key:
        return None
    folded_key = get_speaker_identity_key(personal_name)
    surname = get_main_speaker_identity_key(" ".join(_get_st_surname_words(titles, words)))
    exact_matches, folded_matches = set(), set()
    for label in labels:
        label_titles, label_words = _get_speaker_title_and_words(label, compare_aliases=True)
        label_name = " ".join(label_words)
        if get_main_speaker_identity_key(label_name) == personal_key:
            matches = exact_matches
        elif (surname and titles == label_titles
              and surname == get_main_speaker_identity_key(" ".join(
                  _get_st_surname_words(label_titles, label_words)))):
            # Only a matching outer title licenses the other spelling.
            matches = exact_matches
        elif get_speaker_identity_key(label_name) == folded_key:
            matches = folded_matches
        else:
            continue
        canonical = _resolve_alias_canonical(label, aliases, alias_index, tag_titles=titles)
        if canonical is None:
            continue
        canonical_titles, canonical_words = _get_speaker_title_and_words(canonical, compare_aliases=True)
        # St. alone can be an abbreviation. Require a titled identity
        # before using a bare alias across its period (#2953).
        if "st" in titles and not (label_titles or canonical_titles):
            continue
        if any(candidate_titles and candidate_titles != titles
               for candidate_titles in (label_titles, canonical_titles)):
            continue
        # Neither "Mrs. John Vale" nor "Mrs. Vale" with VALE pointing to
        # JOHN VALE establishes the wife through an untitled full name.
        if (_MARRIED_WOMAN_TITLES.intersection(titles) and not label_titles
                and (len(words) > 1 or (not canonical_titles and len(canonical_words) > 1))):
            continue
        matches.add(canonical)
    candidates = exact_matches
    if not candidates:
        candidates = set()
        for canonical in folded_titled_candidates:
            canonical_titles, _ = _get_speaker_title_and_words(canonical, compare_aliases=True)
            if canonical_titles == titles or (not canonical_titles and "st" not in titles):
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
    sp_titles, sp_raw_words = _get_speaker_title_and_words(speaker, compare_aliases=True)
    exp_titles, exp_raw_words = _get_speaker_title_and_words(expected, compare_aliases=True)
    sp_surname = _get_st_surname_words(sp_titles, sp_raw_words)
    exp_surname = _get_st_surname_words(exp_titles, exp_raw_words)
    if sp_surname and exp_surname:
        # Compare the same surname as the proof. Keep outer titles and
        # original accents for the distinct-roster checks below.
        sp_raw_words, exp_raw_words = ["st", *sp_surname], ["st", *exp_surname]
        if sp_titles == ["st"]:
            sp_titles = []
        if exp_titles == ["st"]:
            exp_titles = []
    sp_words = [key for key in (get_speaker_identity_key(word)
                                for word in sp_raw_words) if key]
    exp_words = [key for key in (get_speaker_identity_key(word)
                                 for word in exp_raw_words) if key]
    if not sp_words or not exp_words:
        return False
    if sp_titles and exp_titles and sp_titles != exp_titles:
        return False
    if ("st" in sp_titles) != ("st" in exp_titles):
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
    extra_words = [word for position, word in enumerate(sp_words)
                   if word not in exp_words
                   # "Sister" is the spelled-out form of the prediction's
                   # "Sr." abbreviation, so a tag that strips it as a title
                   # still carries the word (#2406 L1). The check sees only
                   # the stripped title, so a capitalised sibling tag
                   # ("His Sister Mary") carries it too; current main joined
                   # that shape as well, so the carry changes nothing there.
                   # Only the title position carries: a trailing "Sr" is the
                   # Senior suffix ("MARY VALE SR"), a different person from
                   # the tag's plain name (#2466).
                   and not (position == 0 and _get_title_key(word) == "sr"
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
# The same inverted shape with an unnamed determiner subject: "came the
# reply.", "was her answer." (#2454). The verb is only the linking "came" or
# "was" these replies use, and the subject is the determiner and at most two
# words. Any other word there is too often a preposition or a participle
# ("with a sudden inspiration.", "turning her head,"), which is an action of
# the same speaker, so the quotation still continues.
_CONTINUATION_OWN_TAG_DETERMINER_INVERTED = re.compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    r"(?-i:came|comes|was|is)[ \t]+"
    rf"(?-i:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,2}}"
    r"(?=[ \t]*[,.!?:;])")
# A named subject and a direct reporting verb followed by words the direct
# rule cannot read ("Kit said it flatly.") is the quotation's own tag too
# (#2454). The subject must be a capitalised name: a pronoun or a determiner
# phrase there ("She said this after a pause.") may be the speaker the
# quotation continues, so it keeps the continuation.
_CONTINUATION_OWN_TAG_NAMED_CLAUSE = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?P<subject>{_TAG_NAME})[ \t]+"
    rf"{_SOURCE_TAG_VERBS}\b", re.IGNORECASE)
# A direct reporting verb followed by a capitalised word is the quotation's
# own inverted tag, however many words follow the name ("says Mr. Ben with
# the air of a tired man,"). The verb-first shape above reads at most three
# words before punctuation, so a longer tail used to let the quotation inherit
# the earlier speaker (#2387 F1). Up to five words are read, so the word after
# the name shows whether the subject is coordinated ("Kit and Ben").
_CONTINUATION_OWN_TAG_INVERTED_NAMED = re.compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"{_SOURCE_TAG_VERBS}[ \t]+"
    rf"(?P<title>{_TAG_DOTTED_TITLE}[ \t]+)?"
    rf"(?P<words>{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,4}})", re.IGNORECASE)
_CONTINUATION_COORDINATORS = frozenset({"and", "or"})
# A colon may introduce the tag ("No": Kit said it flatly.), and a tag may sit
# in parentheses ("No" (Kit said).) (#2454). A parenthesis holds a tag only
# when it is subject-first: a stage direction there ("(apostrophising Adèle)",
# "(with a faltering voice)") is the same speaker's action.
_CONTINUATION_COLON_INTRODUCER = re.compile(r"^[ \t]*:")
_CONTINUATION_PARENTHESISED_TAG = re.compile(r"^[ \t]*\((?P<tag>[^()]{1,80})\)")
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
# so "&" is normalised to "and" before matching (#2391 r7 LOW 2), with or
# without spaces around it ("Mr.&Mrs. Bennet said.", #2454).
_CONTINUATION_AMPERSAND = re.compile(r"[ \t]*&[ \t]*")
_CONTINUATION_DOTTED_ABBREVIATION = re.compile(
    r"\b(?P<title>[A-Z][a-z]{0,5})\.(?=[ \t]+(?:[A-Z]|and\b))")
# A tag attached by a dash directly after the closing mark is the quotation's
# own tag for the continuation guard. It must NOT become direct-tag evidence:
# #2388 disclosed the em-dash gap and this PR leaves it in place.
_DASH_TAG_INTRODUCER = re.compile(r"^[ \t]*[\u2014\u2013-][ \t]*")

# Referent-bound attribution evidence for mixed single-quoted siblings and
# displayed-object clauses (#2446 / #2534): link the exact quote interval to
# its governing attribution mention, then resolve explicit print, depiction,
# label, live-person, and addressee evidence on that actual referent.
_INANIMATE_WRITTEN_SOURCE_NOUNS = frozenset({
    "article", "banner", "bill", "billboard", "board", "book", "booklet",
    "brochure", "bulletin", "caption", "card", "chapter", "chronicle",
    "clause", "code", "column", "comic", "court", "decision", "decree",
    "dispatch", "display", "document", "edition", "editorial", "essay",
    "exhibit", "file", "film", "gazette", "handbook", "headline",
    "inscription", "issue", "journal", "judgment", "label", "law", "letter",
    "log", "magazine", "manual", "marquee", "memo", "menu", "message",
    "monitor", "movie", "news", "newspaper", "note", "notice", "novel",
    "opinion", "order", "page", "pamphlet", "paper", "pass", "placard",
    "plaque", "play", "poem", "post", "poster", "press", "radio", "record",
    "recording", "report", "review", "rule", "ruling", "screen", "section",
    "series", "show", "sign", "song", "source", "stamp", "statute", "story",
    "tag", "tape", "text", "times", "title", "transcript", "tribune",
    "verdict", "volume", "warning",
})
_POLYSEMOUS_SOURCE_NOUNS = frozenset({
    "guide", "herald", "messenger", "observer", "sentinel", "speaker",
})
_WRITTEN_SOURCE_NOUNS = _INANIMATE_WRITTEN_SOURCE_NOUNS | _POLYSEMOUS_SOURCE_NOUNS
_INANIMATE_RECIPIENT_NOUNS = frozenset({
    "audience", "court", "media", "press", "public", "record",
})
_MEDIATED_HUMAN_RECIPIENTS = frozenset({
    "listener", "reader", "viewer",
})
_PERSONAL_PRONOUNS = frozenset({"he", "she", "i", "we", "you"})
_POSSESSIVE_PRONOUNS = frozenset({"my", "our", "your", "his", "her", "their"})
_DISPLAYED_DETERMINERS = frozenset({
    "a", "an", "her", "his", "my", "our", "that", "the", "their",
    "these", "this", "those", "your",
})
_NON_LIVE_MODIFIERS = frozenset({
    "animated", "audio", "bronze", "cardboard", "cartoon", "carved", "ceramic",
    "clay", "comic", "depicted", "digital", "drawn", "electronic", "engraved",
    "etched", "fictional", "folded", "holographic", "illustrated", "inscribed",
    "iron", "marble", "mechanical", "muted", "online", "painted", "pictured",
    "plaster", "plastic", "porcelain", "printed", "projected", "recorded",
    "rendered", "sculpted", "silent", "sketched", "stone", "tin", "toy",
    "virtual", "wax", "wood", "wooden", "written",
})
# Spatial/posture co-presence modifiers (excludes age/trait words like young or
# elderly and polysemous domain words like museum or local).
_CO_PRESENCE_MODIFIERS = frozenset({
    "attending", "closest", "in-person", "kneeling", "leaning", "live",
    "living", "nearby", "nearest", "present", "real", "seated", "sitting",
    "standing", "visiting", "waiting",
})
_LIVE_HUMAN_MODIFIERS = _CO_PRESENCE_MODIFIERS | frozenset({"human", "tour"})
_PREDET_QUANTIFIERS = frozenset({"all", "both"})
_PLURAL_QUANTIFIERS = _PREDET_QUANTIFIERS | (_POSTDET_QUANTIFIERS - {"each", "every"})
_IRREGULAR_HUMAN_PLURALS = frozenset({"children", "men", "people", "women"})
_LOCAL_OBJECT_ANCHOR_NOUNS = (
    _INANIMATE_WRITTEN_SOURCE_NOUNS | _INANIMATE_RECIPIENT_NOUNS | frozenset({
        "clue", "device", "diagram", "emblem", "figure", "glyph", "icon",
        "image", "legend", "machine", "mark", "marker", "mural", "object",
        "panel", "pattern", "plate", "puzzle", "rune", "statue", "strip",
        "symbol", "tablet", "token", "word",
    })
)
_POLYSEMOUS_NON_LIVE_PREFIXES = (
    _NON_LIVE_MODIFIERS | _INANIMATE_WRITTEN_SOURCE_NOUNS
    | _INANIMATE_RECIPIENT_NOUNS
    | frozenset({"field", "pocket", "reference", "study", "travel", "user"})
)
_DISPLAYED_ATTENTIVE_TITLES = frozenset({
    "attendant", "attorney", "bailiff", "butler", "clerk", "doorman",
    "juror", "lawyer", "magistrate", "nurse", "porter", "prosecutor",
    "steward", "usher", "waiter", "waitress", "warden", "witness",
})
_PHYSICAL_BODY_TARGETS = frozenset({
    "chest", "ear", "ears", "eye", "eyes", "face", "faces", "hand", "hands",
})
_PHYSICAL_FIXTURE_TARGETS = frozenset({
    "camera", "lamp", "lens", "light", "sun", "window",
})
_NON_SUBJECT_TAG_WORDS = (
    _NON_PERSON_NAME_WORDS | _DISPLAYED_DETERMINERS | _SENTENCE_OPENING_WORDS
    | _NUMBER_WORDS | frozenset({
        "about", "after", "again", "all", "almost", "already", "also",
        "always", "am", "anything", "are", "as", "at", "be", "because",
        "been", "before", "being", "by", "can", "could", "did", "do", "does",
        "even", "ever", "everything", "for", "from", "had", "has", "have",
        "here", "how", "if", "in", "into", "is", "just", "may", "might",
        "must", "nearly", "never", "no", "nor", "not", "nothing", "now",
        "of", "often", "on", "once", "only", "onto", "over", "really",
        "seldom", "shall", "should", "so", "something", "than", "there",
        "through", "to", "too", "under", "very", "was", "were", "what",
        "when", "where", "which", "while", "who", "whom", "whose", "why",
        "will", "with", "without", "would",
    })
)
_EVIDENCE_WORD_PAT = r"[^\W\d_](?:[\w'-]*\w)?"
_SENTENCE_SPLIT_RE = re.compile(r"[.!?…。！？\r\n\u2028\u2029]+")
_CONTRAST_CLAUSE_SPLIT_RE = re.compile(r"\b(?:while|whereas|but)\b", re.IGNORECASE)
_CLAUSE_TOKEN_RE = re.compile(r"(?:\d+|[^\W\d_](?:[\w’'-]*\w)?(?:['’]s|['’])?)")
_NP_BOUNDARY_WORDS = _NON_SUBJECT_TAG_WORDS | frozenset({
    "and", "beside", "between", "he", "her", "him", "it", "its", "me", "near",
    "or", "she", "them", "they", "us", "we", "you",
})
_RENDERING_SURFACE_PAT = (
    r"(?:margin|page|wall|board|screen|panel|sign|placard|frame|border|"
    r"header|footer|column|sheet|card|label|poster|strip|plate|plaque|"
    r"stone|cover|line|row|grid|diagram|chart|map|legend|canvas|wood|glass|"
    r"mural|rail|banner)"
)
_VISUAL_SPEECH_CARRIER_PAT = (
    r"(?:speech\s+bubble|word\s+balloon|thought\s+bubble|dialogue\s+bubble|"
    r"caption|balloon|comic(?:\s+panel|\s+strip)?|cartoon|illustration|"
    r"drawing|portrait|picture|sketch|figurine|statue|carving|mural)"
)
_EXTERNAL_DEPICTION_CARRIER_PAT = (
    r"(?:portrait|picture|statue|figurine|carving|drawing|sketch|painting|mural)"
)
_LABEL_CODE_TOKEN_RE = re.compile(
    r"(?:\d[^\W_]*(?:[-'.][^\W_]+)*|"
    r"[^\W\d_][^\W_]{0,2}(?:-[^\W_]{1,3})*(?:\.[^\W_]{1,4})+)"
)
_LABEL_TERM_START_PAT = rf"(?:{_LABEL_CODE_TOKEN_RE.pattern}|{_EVIDENCE_WORD_PAT})"
_DEVICE_LABEL_NOUN_PAT = r"(?:nickname|(?:(?:official|registered|formal)\s+)?name|label|call\s*sign|title|tag|code|mark|inscription|stamp)"
_CURRENT_LABEL_MOD_PAT = (
    r"(?:full|complete|official|formal|current|present|new|actual|real|true|"
    r"proper|given|short|only|sole|usual|common|regular|registered|assigned|"
    r"designated|active|primary|main)"
)
_DEVICE_NAMING_VERB_PAT = (
    r"(?:called|labelled|labeled|named|nicknamed|dubbed|termed|titled|marked|inscribed|"
    r"stamped|known\s+as|referred\s+to\s+as)"
)
_DEVICE_MARK_VERB_PAT = r"(?:labelled|labeled|marked|inscribed|stamped|tagged)"
_CAUSATIVE_VERB_PAT = r"(?:have|had|get|got|gotten)"
_LOCAL_LABELED_OBJECT_RE = re.compile(
    rf"\b(?P<kind>{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:(?:on|in|by|beside|near|at|along)\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    r"(?:(?P<aux>is|was|are|were|being)\s+(?:(?P<now>now|still)\s+)?)?"
    rf"(?P<naming>{_DEVICE_NAMING_VERB_PAT})\s+"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_POSSESSIVE_LABELED_OBJECT_RE = re.compile(
    rf"\b(?P<kind>{_EVIDENCE_WORD_PAT})(?:'s|’s)\s+"
    rf"(?:(?P<surf>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?P<aux2>is|was)\s+(?:(?:(?P<now2>now|still)|also)\s+)?(?P<naming>{_DEVICE_MARK_VERB_PAT})\s+"
    rf"|(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+"
    r"(?P<aux>is|was)\s+(?:(?P<now>now|still)\s+)?)"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_COPULAR_LABELED_OBJECT_RE = re.compile(
    rf"[“\"«「『'‘](?P<term>{_LABEL_TERM_START_PAT}(?:\s+{_LABEL_TERM_START_PAT}){{0,4}})[”\"»」』'’]\s+"
    r"(?P<aux>is|was)\s+(?:(?P<now>now|still)\s+)?(?:(?:a|an|the)\s+)?"
    rf"(?:(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+(?:of|for|on)\s+(?:(?:a|an|the|this|that)\s+)?(?P<kind2>{_EVIDENCE_WORD_PAT})"
    rf"|(?P<kind>{_EVIDENCE_WORD_PAT})(?:(?:'s|’s)\s+(?:(?P<mod2>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot2>{_DEVICE_LABEL_NOUN_PAT}))?)\b",
    re.IGNORECASE,
)
_LOCAL_DEICTIC_LABELED_OBJECT_RE = re.compile(
    rf"\b(?:it\s+(?P<aux>is|was)\s+(?:(?:(?P<now>now|still)|also)\s+)?(?P<naming>{_DEVICE_NAMING_VERB_PAT})"
    rf"|{_CAUSATIVE_VERB_PAT}\s+(?P<causative_obj>it)\s+(?P<naming2>{_DEVICE_NAMING_VERB_PAT})"
    rf"|its\s+(?P<surf>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?P<aux3>is|was)\s+(?:(?:(?P<now3>now|still)|also)\s+)?(?P<naming3>{_DEVICE_MARK_VERB_PAT})"
    rf"|its\s+(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+(?P<aux2>is|was)(?:\s+(?P<now2>now|still))?)"
    rf"\s+(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_GLOSSED_OBJECT_RE = re.compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT})\s*"
    r"(?:,?\s*which\s+(?:means|denotes|signifies|translates\s+(?:as|to))\s+|"
    r"\s+(?:means|denotes|signifies|translates\s+(?:as|to))\s+|"
    rf"\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}|"
    rf",\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}|"
    rf"\(\s*(?:(?:a|an|the)\s+)?(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}})"
    rf"[“\"«「『'‘]?(?P<gloss>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_LOCAL_META_WORD_RE = re.compile(
    r"\b(?:the\s+)?(?:word|term|letters|characters|glyphs)\s+"
    rf"(?:for\s+(?:(?:a|an|the)\s+)?{_EVIDENCE_WORD_PAT}\s+(?:is|was)\s+)?"
    rf"[“\"«「『'‘]?(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
# Passive surface inscription ONLY: requires explicit `be` auxiliary or a
# preceding text-carrier noun (`the word/letters X printed/painted on ...`).
_LOCAL_PASSIVE_BE_SURFACE_RE = re.compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT})\s+(?:is|was|are|were)\s+"
    r"(?:printed|written|inscribed|carved|engraved|etched|drawn|painted|"
    r"stamped|chalked|scrawled|embossed)\s+"
    rf"(?:on|in|into|onto|along|across|upon)\s+(?:a|an|the)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_RENDERING_SURFACE_PAT}\b",
    re.IGNORECASE,
)
_LOCAL_HEAD_INSCRIBED_SURFACE_RE = re.compile(
    r"\b(?:word|term|letters|name|text|label|sign|inscription|characters|"
    rf"glyphs|mark|symbol)\s+[“\"«「『'‘]?(?P<term>{_EVIDENCE_WORD_PAT})[”\"»」』'’]?\s+"
    r"(?:printed|written|inscribed|carved|engraved|etched|drawn|painted|"
    r"stamped|chalked|scrawled|embossed)\s+"
    r"(?:on|in|into|onto|along|across|upon)\b",
    re.IGNORECASE,
)
_LOCAL_INSCRIBED_OBJECT_RE = re.compile(
    r"\b(?:printed|written|carved|painted|drawn|etched|engraved|inscribed|"
    r"stamped|chalked|scrawled|typed|blinking|glowing|flashing|illuminated|"
    rf"embossed|raised)\s+(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_LOCAL_DET_NON_ASCII_RE = re.compile(
    r"\b(?:a|an|the|this|that|these|those|each|every|some|several|"
    r"two|three|four|five|six|seven|eight|nine|ten)\s+"
    rf"(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_EPONYM_CLAUSE_STRIP_RE = re.compile(
    r"\b(?:called|labelled|labeled|named|termed|titled|marked|inscribed)\s+"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?{_EVIDENCE_WORD_PAT}[”\"»」』'’]?"
    r"[ \t]*(?:,[ \t]*)?(?:after|in[ \t]+honou?r[ \t]+of|for)\b.*",
    re.IGNORECASE,
)
_DISTANT_PERSON_RE = re.compile(
    r"\b(?:miles\s+away|far\s+away|lives?\s+abroad|abroad|absent|at\s+home|"
    r"from\s+home|in\s+another\s+(?:room|city|town|building)|across\s+town|"
    r"remotely|online|dead|deceased|long\s+gone)\b",
    re.IGNORECASE,
)
_LOCAL_HUMAN_REFLEXIVE_RE = re.compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s+(?:himself|herself)\b",
    re.IGNORECASE,
)
_STRICT_NON_LIVE_PREDICATE_PAT = (
    r"(?:muted|printed|illustrated|drawn|carved|sculpted|recorded|projected|"
    r"engraved|etched|bound|published|laminated|on\s+page\b)"
)
_SURFACE_DEPICTION_PREDICATE_RE = re.compile(
    r"^(?:is|was|are|were)\s+(?:painted|sketched|framed|displayed|shown)\s+"
    rf"(?:(?:on|onto|into|upon|across|along)\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_RENDERING_SURFACE_PAT}\b|"
    rf"with\s+(?:a|an)\s+{_VISUAL_SPEECH_CARRIER_PAT}\b|"
    r"as\s+(?:a|an)\s+(?:portrait|figure|mural|cartoon|comic|character|illustration|drawing|sketch)\b)",
    re.IGNORECASE,
)
_COPULAR_PRINT_PREDICATE_RE = re.compile(
    r"^(?:(?:is|was|are|were)\s+(?:(?:only|just|merely|simply)\s+)?|"
    r",\s+(?:(?:only|just|merely|simply)\s+)?|"
    r";\s*it\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?)"
    rf"(?:a|an|the)\s+(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})\b",
    re.IGNORECASE,
)
_DEPICTION_MEDIUM = (
    r"(?:comic|cartoon|panel|poster|picture|portrait|drawing|painting|"
    r"illustration|mural|strip|canvas|board|sketch|print|etching|book)"
)
_DEPICTION_LOCATION_MEDIUM = (
    rf"(?:{_DEPICTION_MEDIUM}|(?:(?:speech|word|thought|dialogue)\s+)?(?:bubble|balloon)|caption)"
)
_DEPICTION_ART_NP = (
    rf"(?:a|an|the|this|that)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_DEPICTION_LOCATION_MEDIUM}\b"
)
_DEPICTION_LANDMARK_WORD = (
    rf"(?!(?:to|for|of|about|with|from|toward|towards|into|onto|against|"
    rf"and|or|but|while|whereas|not|never)\b){_EVIDENCE_WORD_PAT}"
)
_LANDMARK_NOMINAL = rf"(?:{_DEPICTION_LANDMARK_WORD}\s+){{0,2}}{_DEPICTION_LANDMARK_WORD}"
_DEPICTION_LANDMARK_NP = rf"(?:a|an|the|this|that|his|her|their|its)\s+{_LANDMARK_NOMINAL}"
_DEPICTION_LOCATION_PP_PAT = rf"(?:from\s+)?(?:in|inside|within)\s+{_DEPICTION_ART_NP}"
_DEPICTION_SPEECH_ORIGIN_PREFIX = (
    rf"(?P<prep>from(?:\s+(?:behind|beneath|under|beside|by|near|above|over|on|at))?"
    rf"|at|in|inside|within|behind|beneath|under|on)\s+"
    rf"{_DEPICTION_LANDMARK_NP}\s+(?:in|inside|within)\s+"
)
_DEPICTION_SPEECH_ORIGIN_PP_PAT = _DEPICTION_SPEECH_ORIGIN_PREFIX + _DEPICTION_ART_NP
_DEPICTION_CONTAINED_LANDMARK_PP_PAT = (
    rf"(?:in|inside|within)\s+{_DEPICTION_LANDMARK_NP}\s+(?:in|inside|within)\s+{_DEPICTION_ART_NP}"
)
_DEPICTION_LOCATION_RE = re.compile(
    rf"^(?:(?:then|now|meanwhile|still)\s*,?\s*)?"
    rf"(?:{_DEPICTION_LOCATION_PP_PAT}|{_DEPICTION_SPEECH_ORIGIN_PP_PAT}),?\s+",
    re.IGNORECASE,
)
_DEPICTION_POST_SUBJECT_LOC_RE = re.compile(
    rf"^(?:(?:still|right)\s+)?(?:{_DEPICTION_LOCATION_PP_PAT}|{_DEPICTION_CONTAINED_LANDMARK_PP_PAT})",
    re.IGNORECASE,
)
_DEPICTION_LOCATION_SEARCH_RE = re.compile(
    rf"\b{_DEPICTION_LOCATION_PP_PAT}",
    re.IGNORECASE,
)
# An unfamiliar medium can be identified by its own depiction predicate.
_DEPICTION_ORIGIN_ART_NP = rf"(?:{_DEPICTION_ART_NP}|(?:the|this|that)\s+(?P<medium>{_EVIDENCE_WORD_PAT}))"
_DEPICTING_SUBJECT_RE = re.compile(
    rf"^(?:the|this|that|a|an)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?(?P<head>{_EVIDENCE_WORD_PAT})"
    r"(?:\s+(?:marked|labelled|labeled|titled)\s+(?:“[^”]+”|\"[^\"]+\"))?"
    r"\s+(?:depicts?|portrays?|illustrates?)\s+",
    re.I,
)
_DEPICTION_SPEECH_ORIGIN_SEARCH_RE = re.compile(
    rf"\b{_DEPICTION_SPEECH_ORIGIN_PREFIX}{_DEPICTION_ORIGIN_ART_NP}",
    re.IGNORECASE,
)
_DEPICTION_LOC_NEGATED_RE = re.compile(
    r"\b(?:not|never|rather\s+than|instead\s+of)\s*$",
    re.IGNORECASE,
)
_DEPICTION_VERB_TRIGGER_RE = re.compile(
    rf"\b{_DEPICTION_MEDIUM}\s+"
    r"(?:(?:beside|by|near|above|below|under|behind|opposite|"
    r"labelled|labeled|marked|titled|captioned|inscribed)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}(?:“[^”\n]+”|\"[^\"\n]+\"|{_EVIDENCE_WORD_PAT})\s+)?"
    r"(?:depicts?|illustrates?|portrays?|shows?|draws?|sketches?|paints?|features?)\s+",
    re.IGNORECASE,
)
_CARRIER_PREP_TRIGGER_RE = re.compile(
    rf"\b(?P<carrier>{_VISUAL_SPEECH_CARRIER_PAT})\s+"
    r"(?:for|of|above|beside|under|below|from)\s+",
    re.IGNORECASE,
)
_POSSESSIVE_CARRIER_RE = re.compile(
    rf"\b(?P<role>{_EVIDENCE_WORD_PAT})(?:'s|’s)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+)?{_VISUAL_SPEECH_CARRIER_PAT}\b",
    re.IGNORECASE,
)
_POLYSEMOUS_READ_VERB_RE = re.compile(
    r"\b(?:read|reads|reading|open|opens|"
    r"flip\s+through)\s+(?:a|an|the|this|that|our|my|his|her|their)\s+"
    rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
    re.IGNORECASE,
)
_POLYSEMOUS_LISTEN_VERB_RE = re.compile(
    r"\b(?:listen\s+to|speak\s+(?:to|with)|talk\s+(?:to|with)|ask)\s+"
    r"(?:a|an|the|our|my|his|her|their)\s+"
    rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
    re.IGNORECASE,
)
_EMBODIED_LIVE_VERBS_PAT = (
    r"(?:asks?|asked|blinked|breathed|brought|came|caught|checked|checks|"
    r"comes?|coughed|frowned|glanced|grinned|held|holds?|interrupts?|interrupted|"
    r"knelt|laughed|leans?|leaned|looks?|looked|nods?|nodded|points?|pointed|"
    r"sat|shook|shrugged|sighed|sits?|smiles?|smiled|speaks?|spoke|stands?|"
    r"steps?|stepped|stood|turns?|turned|waits?|waited|walks?|walked|wants\s+to\s+ask)"
)
_DEPICTION_COORD_VERB_SPLIT_RE = re.compile(
    rf"\b(?:and|to)\s+(?=(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|speak|speaks|spoke|"
    r"say|says|said|pose|poses|posed|utter|utters|uttered|voice|voices|voiced)\b)",
    re.IGNORECASE,
)
_DEPICTION_EMBODIED_PRED_RE = re.compile(
    rf"^(?:is|was|are|were|{_EMBODIED_LIVE_VERBS_PAT})"
    r"(?:\s+(?:forward|closer|back|near|out|up|down|still|quietly|softly|slowly|then|now|again|"
    r"(?:to|toward|towards)\s+(?:me|us|him|her|them)))*$",
    re.IGNORECASE,
)
_DEPICTION_STATIC_POSTURE_PRED_RE = re.compile(
    r"^(?:is|was|are|were|stands?|stood|sits?|sat|knelt|kneels?|waits?|waited|stays?|stayed|remains?|remained)"
    r"(?:\s+(?:still|quietly|softly|then|now|again))*$",
    re.IGNORECASE,
)
_DEPICTION_SPEECH_PRED_RE = re.compile(
    r"^(?:(?:will|shall|would|can)\s+)?"
    rf"(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|speak|speaks|spoke|say|says|said|pose|poses|posed|utter|utters|uttered|voice|voices|voiced)"
    r"(?:\s+out)?"
    r"(?:\s+(?:(?:to|toward|towards)\s+)?(?:me|us|him|her|them))?"
    r"(?:\s+(?:(?:a|an|the|this|that|his|her|their|my|our)\s+"
    r"(?:(?:next|following|upcoming|own|first|second|same|recorded|printed|written|spoken|new)\s+){0,2}"
    r"(?:words?|lines?|questions?|prompts?|remarks?|utterances?|sentences?|messages?|statements?)"
    r"|something|it))?"
    r"(?:,?\s*(?:aloud|loudly|softly|quietly|again|still|right|directly|there|here|"
    r"herself|himself|themselves|in\s+person|personally|face[- ]to[- ]face))*$",
    re.IGNORECASE,
)
_DEPICTION_SPEECH_RESET_RE = re.compile(
    r"(?:^(?:asks?|asked|speaks?|spoke|says?|said|poses?|posed)\b|"
    r"\b(?:and\s+(?:asks?|asked|speaks?|spoke|says?|said|poses?|posed)|"
    r"to\s+(?:ask|speak|say|pose))\b)",
    re.IGNORECASE,
)
_ROLE_FRONTED_SUBORDINATE_RE = re.compile(
    r"^(?:although|though|even\s+though|while|whereas)\s+(?P<sub_body>[^,;]+),\s+(?P<main>.+)$",
    re.IGNORECASE,
)
_ROLE_CLAUSE_SPLIT_RE = re.compile(
    r";(?!\s*it\s+(?:is|was)\b)|,\s*\b(?:but|yet|however|while|whereas)\b|\b(?:but|yet|however|while|whereas)\b|,\s+and\b",
    re.IGNORECASE,
)
_POSTURE_VERBS_PAT = (
    r"(?:knelt|leaned|looked|nodded|pointed|sat|stepped|stood|turned|waited)"
)
_CO_PRESENCE_PHRASE_RE = re.compile(
    r"\b(?:(?:beside|next\s+to|in\s+front\s+of|before|across\s+from|facing|near)\s+"
    r"(?:her|him|them|me|us|the\s+(?:guide|clerk|curator|nurse|usher|messenger|speaker))\b|"
    r"at\s+(?:her|his|their|my|our)\s+side\b|"
    r"in\s+the\s+same\s+room\b|"
    r"under\s+(?:his|her|their)\s+nose\b)",
    re.IGNORECASE,
)
_IDIOMATIC_STOOD_TO_RE = re.compile(r"\bstood\s+to\s+[^\W\d_]+\b", re.IGNORECASE)
_DISPLAYED_OBJECT = re.compile(
    rf"(?P<open>['‘])(?P<speech>[^\s'‘’\"“”«»「」『』.,;:!?…]+,?)(?P<close>['’]) "
    rf"(?P<report>(?P<head>[^,\r\n]{{1,60}}?) (?i:{_REPORTING_VERBS}), "
    r"(?P<action>holding(?: up)?) "
    r"(?P<object_open>['‘])(?P<object_body>[^'‘’\r\n]{2,80})(?P<object_close>['’])"
    r" to (?P<target>[^.\r\n]{2,120})\."
    r"(?P<trailing>(?:[ \t]+[^\r\n\u2028\u2029]+)?))")
_SIBLING_TAG_LEADING_PUNCT = re.compile(r"^[ \t]*[,;:][ \t]*")
_SIBLING_TAG_VERB_RE = re.compile(rf"\b(?P<verb>{_SOURCE_TAG_VERBS})\b", re.IGNORECASE)
_SIBLING_TAG_VERB_FIRST_RE = re.compile(
    rf"^(?P<verb>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>.+)", re.IGNORECASE)
_TAG_ADVERBIAL_PHRASE = (
    r"(?:at[ \t]+(?:last|once|length)|in[ \t]+turn|"
    r"once[ \t]+(?:more|again)|then|again|now|still|just|almost|also|never|always)"
)
_SIBLING_TAG_ADVERBIAL_TAIL = re.compile(rf"(?:[ \t]+{_TAG_ADVERBIAL_PHRASE})+$", re.I)
_SIBLING_TAG_INTERJECTION_TAIL = re.compile(
    rf"(?:{_CONTINUATION_CLAUSE_BREAK}(?:{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,5}})"
    rf"{_CONTINUATION_CLAUSE_BREAK}|[ \t]*\([^)\n]{{1,40}}\)[ \t]*)$")
_SIBLING_TAG_INV_SUBJECT_SPLIT = re.compile(
    r"[,;:(.!?…。！？]|[ \t]+(?:in|with|from|at|on|under|as|while|aloud|out[ \t]+loud)\b",
    re.IGNORECASE,
)
_PHYSICAL_VOCAL_VERBS = frozenset({
    "answered", "answers", "begged", "begs", "cried", "cries",
    "exclaimed", "exclaims", "faltered", "falters", "interrupted",
    "interrupts", "murmured", "murmurs", "muttered", "mutters",
    "pleaded", "pleads", "protested", "protests", "rejoined", "rejoins",
    "replied", "replies", "responded", "responds", "retorted", "retorts",
    "shouted", "shouts", "stammered", "stammers", "whispered", "whispers",
})
_HUMAN_VOICE_MANNER_RE = re.compile(
    r"(?:\b(?:aloud|out[ \t]+loud)\b|"
    r"\bin[ \t]+(?:(?:a|an|the|his|her|their|my|our|your)[ \t]+)?"
    r"(?:[^\W\d_][\w’'-]*[ \t]+){0,2}(?:voice|whisper|tone|murmur)\b|"
    r"\bunder[ \t]+(?:his|her|their|my|our|your)[ \t]+breath\b)",
    re.IGNORECASE,
)
_PRINTED_MEDIUM_PHRASE_RE = re.compile(
    r"(?:\bin[ \t]+(?:[^\W\d_][\w’'-]*[ \t]+){0,2}"
    r"(?:ink|paint|chalk|print|type|typeface|font|letters?|capitals?|bold|italics?|neon|pencil|crayon|marker|charcoal)\b|"
    r"\bon[ \t]+(?:page[ \t]+\w+|the[ \t]+(?:front|back|next|title|cover|first|second|third|last)[ \t]+page)\b|"
    r"^[ \t]*(?:,[ \t]*)?in[ \t]+the[ \t]+(?:margin|footnote|caption|header|footer|headline|heading|column|program|manual|handbook|notice|sign|paper|edition)\b)",
    re.IGNORECASE,
)
_PRINTED_REPORTING_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|"
    r"read|reads|stated|states|warned|warns|announced|announces|"
    r"noted|notes|proclaimed|proclaims)"
)
_PRINTED_CLAUSE_VERB_RE = re.compile(
    rf"\b(?P<verb>{_PRINTED_REPORTING_VERBS}|held|holds|showed|shows|bore|bears)\b",
    re.IGNORECASE,
)
_PRINTED_NON_ACTION_VERB_RE = re.compile(rf"^{_PRINTED_REPORTING_VERBS}$", re.IGNORECASE)
_SIBLING_TAG_AFTER_WORDS = frozenset({
    "across", "after", "again", "aloud", "and", "as", "at", "away", "back",
    "before", "behind", "beside", "down", "from", "in", "into", "now", "off",
    "on", "once", "onto", "out", "over", "still", "then", "through", "to",
    "toward", "towards", "under", "up", "while", "with", "without",
})
_SIBLING_TAG_NEXT_TOKEN_RE = re.compile(r"^[ \t]+([^\s.,;:!?…—–\-\(\[\)\]]+)")
_SIBLING_TAG_NOT_PARTICIPLE = frozenset({
    "anything", "everything", "nothing", "something", "thing",
})


def _normalize_evidence_text(text):
    """Normalize text to NFC for evidence comparison without mutating source text."""
    return unicodedata.normalize("NFC", text)


def _is_evidence_letter(char):
    return unicodedata.category(char).startswith("L")


def _is_evidence_upper_initial(text):
    nfc = _normalize_evidence_text(text)
    return bool(nfc) and unicodedata.category(nfc[0]) in ("Lu", "Lt")


def _is_evidence_lower_word(word):
    nfc = _normalize_evidence_text(word)
    has_lower = False
    for char in nfc:
        category = unicodedata.category(char)
        if category in ("Lu", "Lt"):
            return False
        if category == "Ll":
            has_lower = True
    return has_lower


def _has_non_ascii_letter(word):
    nfc = _normalize_evidence_text(word)
    return any(ord(char) > 127 and unicodedata.category(char).startswith("L")
               for char in nfc)


def _strip_possessive(word):
    """Return the noun/name stem of a possessive token, or None if not possessive."""
    if len(word) > 2 and word[-2:] in ("'s", "’s"):
        return word[:-2]
    if len(word) >= 2 and word[-1] in ("'", "’") and word[-2].casefold() == "s":
        return word[:-1]
    return None


def _is_evidence_word(word, *, allow_period=True, allow_possessive=False):
    """True when `word` is a Unicode word token (combining marks preserved)."""
    nfc = _normalize_evidence_text(word)
    if not nfc:
        return False
    if allow_period and nfc.endswith("."):
        nfc = nfc[:-1]
        if not nfc:
            return False
    if allow_possessive:
        stem = _strip_possessive(nfc)
        if stem is not None:
            nfc = stem
    if not nfc or not _is_evidence_letter(nfc[0]):
        return False
    for index, char in enumerate(nfc):
        if _is_word_char(char) or char == "-":
            continue
        if char in ("'", "’"):
            if (0 < index < len(nfc) - 1
                    and _is_word_char(nfc[index - 1])
                    and _is_word_char(nfc[index + 1])):
                continue
            return False
        return False
    return True


def _matches_noun_set(word, noun_set):
    return _canonical_role_stem(word, noun_set) is not None


def _is_plural_human_form(word_cf):
    return (word_cf.endswith("s")
            or word_cf.endswith("men")
            or word_cf in _IRREGULAR_HUMAN_PLURALS)


def _is_valid_np_words(words):
    if not words:
        return False
    for word in words:
        nfc = _normalize_evidence_text(word)
        if not _is_evidence_word(nfc, allow_period=True, allow_possessive=True):
            return False
        if nfc.endswith(".") and nfc[:-1].casefold() not in DOTTED_TITLE_PREFIXES:
            return False
    return True


def _is_valid_device_label_words(words):
    """True when `words` can form an established quoted or unquoted device label."""
    if not 1 <= len(words) <= 5:
        return False
    for word in words:
        nfc = _normalize_evidence_text(word)
        if _LABEL_CODE_TOKEN_RE.fullmatch(nfc):
            continue
        if not _is_evidence_word(nfc, allow_period=True, allow_possessive=True):
            return False
        if nfc.endswith(".") and nfc[:-1].casefold() not in DOTTED_TITLE_PREFIXES:
            return False
    return True


def _is_valid_proper_name_words(words):
    if not 1 <= len(words) <= 3:
        return False
    norm_words = [_normalize_evidence_text(w) for w in words]
    first_cf = norm_words[0].casefold().rstrip(".")
    if first_cf in _DISPLAYED_DETERMINERS or first_cf in _NON_PERSON_NAME_WORDS:
        return False
    for word in norm_words:
        if not _is_evidence_word(word, allow_period=True) or not _is_evidence_upper_initial(word):
            return False
        if word.casefold().endswith(("'s", "’s", "'", "’")):
            return False
        bare = word.rstrip(".")
        bare_cf = bare.casefold()
        if word.endswith(".") and bare_cf not in DOTTED_TITLE_PREFIXES:
            return False
        if (_matches_noun_set(bare_cf, _WRITTEN_SOURCE_NOUNS)
                or bare_cf in _NUMBER_WORDS
                or (len(bare) == 1 and len(norm_words) > 1 and not word.endswith("."))):
            return False
    return True


def _parse_subject_np(words, *, allow_capitalized_det=True):
    """Parse a reporting subject into a structured mention before entity resolution."""
    if not 1 <= len(words) <= 6:
        return None
    norm = [_normalize_evidence_text(w) for w in words]
    if len(norm) == 1 and norm[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
        return {"kind": "pronoun"}

    # Determined / quantified NP: [all|both (of)] [det] [num|quant] [mods*] head
    first = norm[0]
    cap_ok = (allow_capitalized_det or _is_evidence_lower_word(first)
              or first.isascii() and first.isdigit())
    if cap_ok and len(norm) >= 2:
        idx = 0
        predet = det = quant = None
        num_val = None
        if norm[idx].casefold() in _PREDET_QUANTIFIERS:
            predet = norm[idx].casefold()
            idx += 1
            if (idx + 1 < len(norm) and norm[idx].casefold() == "of"
                    and norm[idx + 1].casefold() in _DISPLAYED_DETERMINERS):
                idx += 1
        if idx < len(norm) and norm[idx].casefold() in _DISPLAYED_DETERMINERS:
            det = norm[idx].casefold()
            idx += 1
        if idx < len(norm):
            tok = norm[idx]
            tok_cf = tok.casefold()
            if tok.isascii() and tok.isdigit():
                num_val = int(tok)
                idx += 1
            elif tok_cf in _NUMBER_WORDS:
                num_val = 0 if tok_cf == "zero" else (1 if tok_cf == "one" else 2)
                idx += 1
            elif predet is None and tok_cf in _POSTDET_QUANTIFIERS:
                quant = tok_cf
                idx += 1
        if (predet or det or num_val is not None or quant) and idx < len(norm):
            rest = norm[idx:]
            if all(_is_evidence_word(w, allow_period=False)
                   and _is_evidence_lower_word(w)
                   and not w.casefold().endswith(("'s", "’s", "'", "’"))
                   for w in rest):
                if num_val == 0:
                    return {"kind": "inanimate"}
                modifiers = tuple(w.casefold() for w in rest[:-1])
                head = rest[-1].casefold()
                if any(m in _NON_SUBJECT_TAG_WORDS for m in modifiers):
                    return {"kind": "inanimate"}
                needs_plural = (
                    predet in _PLURAL_QUANTIFIERS
                    or (num_val is not None and num_val >= 2)
                    or quant in _PLURAL_QUANTIFIERS
                )
                if needs_plural and not _is_plural_human_form(head):
                    return {"kind": "unclassified_np"}
                return {
                    "kind": "np",
                    "modifiers": modifiers,
                    "head": head,
                    "det": det,
                    "predet": predet,
                    "num_val": num_val,
                }
            if det is not None and predet is None and num_val is None and quant is None:
                role_toks, name_toks = _split_appositive_role_name(rest)
                if (role_toks is not None
                        and all(_is_evidence_word(w, allow_period=False)
                                and _is_evidence_lower_word(w)
                                and not w.casefold().endswith(("'s", "’s", "'", "’"))
                                for w in role_toks)):
                    modifiers = tuple(w.casefold() for w in role_toks[:-1])
                    head = role_toks[-1].casefold()
                    if any(m in _NON_SUBJECT_TAG_WORDS for m in modifiers):
                        return {"kind": "inanimate"}
                    if not _is_plural_human_form(head):
                        return {
                            "kind": "role_name_np",
                            "modifiers": modifiers,
                            "head": head,
                            "det": det,
                            "name_tokens": name_toks,
                        }

    if _is_valid_proper_name_words(norm):
        if (len(norm) == 2 and not norm[0].endswith(".")
                and norm[0].casefold() in _DISPLAYED_ATTENTIVE_TITLES
                and norm[1].casefold() not in _DISPLAYED_ATTENTIVE_TITLES):
            return {"kind": "office_title_name", "tokens": tuple(norm)}
        return {"kind": "proper_name", "tokens": tuple(norm)}

    if (1 <= len(norm) <= 3
            and all(_is_evidence_word(w, allow_period=False)
                    and _is_evidence_lower_word(w)
                    and not w.casefold().endswith(("'s", "’s", "'", "’"))
                    for w in norm)):
        if any(w.casefold() in _NON_SUBJECT_TAG_WORDS
               or _matches_noun_set(w, _INANIMATE_WRITTEN_SOURCE_NOUNS)
               or _matches_noun_set(w, _INANIMATE_RECIPIENT_NOUNS)
               for w in norm):
            return {"kind": "inanimate"}
        if len(norm) == 1:
            word_cf = norm[0].casefold()
            human_stem = _canonical_role_stem(word_cf, _HUMAN_ROLE_NOUNS)
            if human_stem is not None and _is_plural_human_form(word_cf):
                return {"kind": "bare_role", "head": human_stem}
            if _matches_noun_set(word_cf, _POLYSEMOUS_SOURCE_NOUNS):
                return {"kind": "unclassified_bare"}
        if (not any(_matches_noun_set(w, _WRITTEN_SOURCE_NOUNS) for w in norm)
                and any(_has_non_ascii_letter(w) for w in norm)):
            return {"kind": "lowercase_unicode_name",
                    "tokens": tuple(w.casefold() for w in norm)}
        return {"kind": "unclassified_bare"}
    return None


# Referent-scoped source and playback productions for the immediately preceding
# quotation span. Avoid paragraph-wide matching: only inspect the final clause
# (or the immediately preceding sentence when the final sentence is a pure
# listener action with no speech or override predicate).
_MEDIA_DEVICE_ANCHORS = (
    _LOCAL_OBJECT_ANCHOR_NOUNS | frozenset({
        "booth", "box", "broadcast", "cassette", "catalog", "catalogue",
        "channel", "clip", "console", "dictaphone", "disc", "disk",
        "earpiece", "feed", "flyer", "gramophone", "handout", "headset",
        "intercom", "jukebox", "kiosk", "leaflet", "loudspeaker", "megaphone",
        "microphone", "pa", "phone", "phonograph", "playback", "player",
        "projector", "receiver", "recorder", "reel", "sheet", "stream",
        "system", "telephone", "television", "terminal", "track",
        "transceiver", "transmitter", "tv", "unit",
    })
)
_USAGE_DEVICE_HEAD_PAT = "(?:" + "|".join(sorted(_MEDIA_DEVICE_ANCHORS)) + r")(?:es|s)?"
_LOCAL_ACTIVE_USAGE_RE = re.compile(
    rf"(?:(?P<caller>(?:(?:the|our|their|his|her|my|this|that|another|an?)\s+(?:(?:very\s+)?same\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?{_EVIDENCE_WORD_PAT})\s+"
    r"(?P<use>(?:still|now|no longer)\s+calls?|stopped\s+calling)|(?P<universal>nobody|no one)\s+calls?)\s+"
    rf"(?:(?:the|an?|another|this|that)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<kind>it|{_USAGE_DEVICE_HEAD_PAT})\s+[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.I,
)
_NP_POST_MODIFIER_STOPS = frozenset({
    "about", "above", "across", "after", "against", "along", "and", "are",
    "around", "as", "at", "before", "behind", "below", "beneath", "beside",
    "between", "beyond", "but", "by", "called", "fixed", "for", "from",
    "hanging", "in", "inscribed", "inside", "into", "is", "labeled",
    "labelled", "leaning", "marked", "mounted", "named", "near", "next",
    "of", "off", "on", "onto", "opposite", "or", "outside", "over", "past",
    "placed", "playing", "running", "set", "sitting", "stamped", "standing",
    "that", "through", "titled", "to", "toward", "towards", "under", "was",
    "were", "when", "where", "whereas", "which", "while", "who", "whom",
    "whose", "will", "with", "without",
})
_DEVICE_LOCATION_MODIFIERS = frozenset({
    "booth", "ceiling", "corner", "corridor", "desk", "door", "hallway",
    "mounted", "overhead", "portable", "wall",
})
_UPCOMING_QUOTE_HEAD = (
    r"(?:words?|lines?|questions?|prompts?|remarks?|utterances?|"
    r"sentences?|messages?|statements?)"
)
_UPCOMING_QUOTE_HEAD_RE = re.compile(rf"\b{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_UPCOMING_QUOTE_MOD = (
    r"(?:(?:recorded|taped|pre-?recorded|stored|broadcast|automated|"
    r"printed|written|displayed|projected|spoken)\s+)"
)
_UPCOMING_ORDINAL_PAT = (
    r"(?:next|following|upcoming|forthcoming|subsequent|"
    r"second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|final)"
)
_QUOTE_CONTENT_NP = (
    rf"(?:(?:the|this)\s+{_UPCOMING_ORDINAL_PAT}\s+"
    rf"{_UPCOMING_QUOTE_MOD}?{_UPCOMING_QUOTE_HEAD}"
    rf"|(?:a|the|this)\s+(?:recorded|taped|pre-?recorded|stored|"
    rf"broadcast|automated|playback)\s+{_UPCOMING_QUOTE_HEAD}"
    rf"|what\s+follows)"
)
_ELLIPTIC_ORDINAL_NP = rf"(?:(?:the|this)\s+{_UPCOMING_ORDINAL_PAT}(?:\s+one)?)"
_ELLIPTIC_ORDINAL_NP_RE = re.compile(rf"\b{_ELLIPTIC_ORDINAL_NP}\b", re.IGNORECASE)
_PLAYBACK_QUOTE_NP = (
    rf"(?:{_QUOTE_CONTENT_NP}"
    rf"|(?:the|this|that)\s+(?:(?:very|same)\s+)?{_UPCOMING_QUOTE_HEAD}"
    rf"|its\s+{_UPCOMING_QUOTE_HEAD})"
)
_SOURCE_NP_WORD = rf"(?!(?:and|or|but|who|that|to|will|not|never)\b){_EVIDENCE_WORD_PAT}"
_SOURCE_ARGUMENT = rf"(?:(?:the|a|an|this|that)\s+)?{_SOURCE_NP_WORD}(?:\s+{_SOURCE_NP_WORD}){{0,4}}"
# Manner and degree modifiers stay inside the phrase they qualify.
_LY_MODIFIER = r"[^\W\d_]+ly"
_PRED_ADVERB_PAT = (
    rf"(?:(?!(?:not|never|hardly|barely|scarcely|rarely|seldom)\b)"
    rf"(?:now|then|still|also|again|instead|finally|actually|really|"
    rf"just|only|even|already|soon|later|immediately|directly|currently|"
    rf"{_LY_MODIFIER})\s+){{0,2}}"
)
_ORIGIN_VERB_CLAUSE_PAT = (
    rf"{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    rf"(?:comes?|came|come|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}coming|"
    r"issues?|issued|originates?|originated|"
    rf"plays?|played|play|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}playing|"
    rf"replays?|replayed|replay|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}replaying|"
    rf"streams?|streamed|stream|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}streaming|"
    rf"broadcasts?|broadcast|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}broadcasting|"
    rf"sounds?|sounded|sound|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}sounding|"
    r"emerges?|emerged|emerge|arrives?|arrived|arrive)"
    r"\s+(?:from|over|through)\s+(?P<source>.+)$"
)
_MEDIA_ORIGIN_RE = re.compile(
    rf"(?:\b{_QUOTE_CONTENT_NP}|^(?:the|this)\s+{_UPCOMING_QUOTE_HEAD}(?=\s+comes?\s+from\b))"
    rf"\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_ELLIPTIC_MEDIA_ORIGIN_RE = re.compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_MEDIA_SURFACE_RE = re.compile(
    rf"\b{_QUOTE_CONTENT_NP}\s+{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    r"(?:appears?|appeared|appear|flashes?|flashed|flash|scrolls?|scrolled|scroll|"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be)\s+{_PRED_ADVERB_PAT}(?:shown|displayed|projected|printed|written))"
    r"\s+(?:on|from|by|over|through|across|in)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_PLAYBACK_MODAL_PAT = (
    rf"(?:\b(?:will|shall|would|can|could|may|might|must|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to|"
    r"begins?\s+to|began\s+to|starts?\s+to|started\s+to|is|was|to)"
    rf"\s+{_PRED_ADVERB_PAT})?"
)
_PLAY_VERB_PAT = r"(?:plays?|played|playing)"
_OTHER_PLAYBACK_VERB_PAT = (
    r"(?:replays?|replayed|replaying|"
    r"broadcasts?|broadcast|broadcasting|"
    r"transmits?|transmitted|transmitting|"
    r"relays?|relayed|relaying|"
    r"emits?|emitted|emitting|"
    r"outputs?|output|outputting|"
    r"projects?|projected|projecting|"
    r"displays?|displayed|displaying|"
    r"flashes?|flashed|flashing|"
    r"scrolls?|scrolled|scrolling|"
    r"prints?|printed|printing|"
    r"loops?|looped|looping)"
)
_STRICT_PLAYBACK_VERB_PAT = rf"(?:{_PLAY_VERB_PAT}(?:\s+back)?|{_OTHER_PLAYBACK_VERB_PAT})"
_STRICT_PLAYBACK_PARTICIPLE_PAT = (
    r"(?:played(?:\s+back)?|replayed|broadcast|transmitted|relayed|"
    r"emitted|output|projected|displayed|flashed|scrolled|printed|looped)"
)
_PASSIVE_AUX_PAT = (
    rf"(?:(?:will|shall|would|can|could|may|might|must)\s+{_PRED_ADVERB_PAT}be|"
    rf"(?:is|was|are|were)(?:\s+{_PRED_ADVERB_PAT}being)?|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to\s+{_PRED_ADVERB_PAT}be|"
    r"gets?|got)"
)
_DELIVERY_PASSIVE_PARTICIPLE_PAT = (
    r"(?:delivered|announced|presented|shown|read(?:\s+(?:out|aloud))?|"
    r"spoken|asked|posed|issued|heard|voiced|uttered|"
    rf"{_STRICT_PLAYBACK_PARTICIPLE_PAT})"
)
_DELIVERY_PASSIVE_SOURCE_RE = re.compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE = re.compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_EMBEDDED_INTERROGATIVE_RE = re.compile(
    r"\b(?:whether|"
    r"(?:wonders?|wondered|wondering|asks?|asked|asking|doubts?|doubted|doubting|"
    r"questions?|questioned|questioning|checks?|checked|checking|"
    r"guesses?|guessed|guessing|supposes?|supposed|speculates?|speculated|"
    r"suspects?|suspected|hopes?|hoped|fears?|feared|imagines?|imagined|"
    r"unsure|uncertain|not\s+(?:sure|certain)|"
    r"(?:can(?:not|['’]t)|could(?:n['’]t|\s+not))\s+(?:tell|know|confirm|say|be\s+sure)|"
    r"(?:does|did|do)(?:n['’]t|\s+not)\s+(?:know|confirm|say)|"
    r"(?:has|have|had)(?:n['’]t|\s+not)\s+confirmed)\s+(?:whether|if|that)|"
    r"if(?=\s+(?:the|this|that|a|an|he|she|they|it|someone|somebody)\b))\b",
    re.IGNORECASE,
)
_EPISTEMIC_UNCERTAINTY_ADVERB_RE = re.compile(
    r"\b(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably)\b",
    re.IGNORECASE,
)
_EPISTEMIC_POSSIBILITY_MODAL_RE = re.compile(
    r"\b(?:may|might|could(?!['’]t\b|\s+(?:not|never)\b))\b",
    re.IGNORECASE,
)
_RELATIVE_SOURCE_CLAUSE_RE = re.compile(
    r"(?P<before>.+?)(?:,\s*|\s+)"
    r"(?P<prep>from|by|over|through|on|in)\s+(?P<rel>which|whom)\s+"
    r"(?P<body>.+)$",
    re.IGNORECASE,
)
_RELATIVE_SOURCE_BODY_RE = re.compile(
    rf"^(?:{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}{_DELIVERY_PASSIVE_PARTICIPLE_PAT}|"
    r"(?:(?:will|shall|would|can|could|may|might|is\s+about\s+to|is\s+going\s+to)\s+)?"
    r"(?:comes?|came|come|(?:is|was|are|were)\s+coming|"
    r"plays?|played|play|(?:is|was|are|were)\s+playing|"
    r"replays?|replayed|replay|streams?|streamed|stream|"
    r"broadcasts?|broadcast|sounds?|sounded|sound|"
    r"issues?|issued|originates?|originated|appears?|appeared|appear|"
    r"flashes?|flashed|scrolls?|scrolled))"
    rf"|(?:we|you|they|he|she|i|everyone|everybody|the\s+{_EVIDENCE_WORD_PAT})\s+"
    r"(?:(?:will|shall|can|could|may|might)\s+)?(?:hear|hears|heard|listen\s+to|read|reads|see|sees)\s+"
    rf"{_PLAYBACK_QUOTE_NP})\b",
    re.IGNORECASE,
)
_RELATIVE_SUBJECT_PREFIX_RE = re.compile(
    r"^(?P<before>.+?)(?:,\s*|\s+)(?P<rel>which|who|that)(?P<after_rel>.*)$",
    re.IGNORECASE,
)
_PLAYBACK_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|neither|nor|without|instead\s+of|"
    r"won't|won’t|wouldn't|wouldn’t|can't|can’t|cannot|couldn't|couldn’t|"
    r"doesn't|doesn’t|don't|don’t|didn't|didn’t|isn't|isn’t|wasn't|wasn’t|"
    r"stops?|stopped|stopping|prevents?|prevented|preventing|"
    r"fails?|failed|failing|refuses?|refused|refusing|"
    r"ceases?|ceased|ceasing|mutes?|muted|muting|"
    r"shuts?\s+off|shutting\s+off|turns?\s+off|turned\s+off|turning\s+off|"
    r"switches?\s+off|switched\s+off|switching\s+off)\b",
    re.IGNORECASE,
)
_PLAYBACK_ACTIVE_RE = re.compile(
    rf"(?P<verb_phrase>{_PLAYBACK_MODAL_PAT}\b"
    rf"(?:{_PLAY_VERB_PAT}\s+back|(?P<play>{_PLAY_VERB_PAT})|{_OTHER_PLAYBACK_VERB_PAT}))\s+"
    rf"(?:{_PLAYBACK_QUOTE_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_QUOTE_NP})"
    rf"(?(play)(?:(?:\s+{_LY_MODIFIER})*\s+back(?:\s+{_LY_MODIFIER})*)?)"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|and\s+also)\b)",
    re.IGNORECASE,
)
_PLAYBACK_PASSIVE_RE = re.compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be|is\s+{_PRED_ADVERB_PAT}being|was\s+{_PRED_ADVERB_PAT}being|gets|got)\s+"
    rf"{_PRED_ADVERB_PAT}{_STRICT_PLAYBACK_PARTICIPLE_PAT}\b",
    re.IGNORECASE,
)
_PLAYBACK_RELATIVE_RE = re.compile(
    r"\b(?:wait(?:s|ed|ing)?\s+for|listen(?:s|ed|ing)?\s+to|hears?|heard|hearing|"
    r"expect(?:s|ed|ing)?|await(?:s|ed|ing)?|watch(?:es|ed|ing)?|read(?:s|ing)?)\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+(?:(?:that|which)\s+)?"
    rf"(?:(?P<actor>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_MODAL_PAT}\b{_STRICT_PLAYBACK_VERB_PAT}\b"
    rf"|{_STRICT_PLAYBACK_PARTICIPLE_PAT}\s+(?:by|from|on|over|through)\b)",
    re.IGNORECASE,
)
_FINITE_CUT_IN_PAT = (
    r"(?:(?:cuts?|breaks?|broke|chimes?|chimed|jumps?|jumped|steps?|stepped)\s+in|"
    r"(?:pipes?|piped)\s+up|interrupt(?:s|ed)?|interject(?:s|ed)?)"
)
_CUT_IN_DELIVERY_VERB_PAT = (
    rf"(?:{_FINITE_CUT_IN_PAT}|(?:cutting|breaking|chiming|jumping|stepping)\s+in|"
    r"piping\s+up|interrupting|interjecting)\s+with"
)
_INANIMATE_DELIVERY_VERB_PAT = (
    r"(?:shows?|showed|showing|presents?|presented|presenting|"
    r"delivers?|delivered|delivering|announces?|announced|announcing|"
    r"reads?(?:\s+(?:out|aloud))?|reading(?:\s+(?:out|aloud))?|"
    r"speaks?|spoke|speaking|asks?|asked|asking|"
    r"poses?|posed|posing|issues?|issued|issuing|"
    r"voices?|voiced|voicing|utters?|uttered|uttering|"
    r"starts?|started|starting|begins?|began|beginning|"
    rf"{_CUT_IN_DELIVERY_VERB_PAT})"
)
_ACTIVE_DELIVERY_PREDICATE = (
    rf"(?:\b(?:did|does|do|had|has)\s+|{_PLAYBACK_MODAL_PAT}(?:\bhave\s+)?)\b{_INANIMATE_DELIVERY_VERB_PAT}"
)
_INANIMATE_DELIVERY_ACTIVE_RE = re.compile(
    rf"(?P<verb_phrase>{_ACTIVE_DELIVERY_PREDICATE})\s+"
    rf"(?:{_PLAYBACK_QUOTE_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_QUOTE_NP})"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|herself|himself|themselves|personally|aloud|directly|instead|again|now|then|first|and\s+also)\b)",
    re.IGNORECASE,
)
_ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE = re.compile(
    rf"(?P<verb_phrase>{_ACTIVE_DELIVERY_PREDICATE})\s+"
    rf"(?:{_ELLIPTIC_ORDINAL_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_ELLIPTIC_ORDINAL_NP})"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|herself|himself|themselves|personally|aloud|directly|instead|again|now|then|first|and\s+also)\b)",
    re.IGNORECASE,
)
_ELLIPTIC_PLAYBACK_ACTIVE_RE = re.compile(
    rf"(?P<verb_phrase>{_PLAYBACK_MODAL_PAT}\b"
    rf"(?:{_PLAY_VERB_PAT}\s+back|(?P<play>{_PLAY_VERB_PAT})|{_OTHER_PLAYBACK_VERB_PAT}))\s+"
    rf"(?:{_ELLIPTIC_ORDINAL_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_ELLIPTIC_ORDINAL_NP})"
    rf"(?(play)(?:(?:\s+{_LY_MODIFIER})*\s+back(?:\s+{_LY_MODIFIER})*)?)"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|and\s+also)\b)",
    re.IGNORECASE,
)
_PICTURED_QUOTE = re.compile(
    r"(?:\bit|\b(?:the|this|that|a|an)\s+(?:comic|cartoon|panel|poster|picture|"
    r"portrait|drawing|painting|illustration|mural|strip|page|board|sign|screen|"
    r"display|card))\s+"
    rf"(?:depicts?|portrays?|illustrates?|shows?)\s+{_SOURCE_ARGUMENT}\s+with\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+in\s+(?:a|the)\s+"
    r"(?:(?:speech|word|dialogue)\s+)?(?:bubble|balloon|caption)\b",
    re.IGNORECASE,
)
_HEARER_FOR_ADJUNCT_RE = re.compile(
    rf",?\s+for\s+{_SOURCE_ARGUMENT}\s+to\s+(?:hear|listen(?:\s+to)?|read|see|watch)$",
    re.IGNORECASE,
)
_LIVE_SPEECH_OR_OVERRIDE_RE = re.compile(
    rf"\b(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|asking|say|says|said|saying|"
    r"speak|speaks|spoke|speaking|tell|tells|told|telling|"
    r"pose|poses|posed|utter|utters|uttered|voice|voices|voiced|"
    r"interject|interjects|interjected|chime\s+in|cut\s+in|break\s+in|pipe\s+up|"
    r"offer|offers|offered|read\s+aloud|reads\s+aloud|read\s+out|reads\s+out|"
    r"instead|first|own\s+question|switches?\s+off|turns?\s+off|shuts?\s+off|"
    r"mutes?|(?:stops?|stopped)(?!\s+to\s+(?:listen|hear|watch|read)\b)|cancels?|overrides?|replaces?|ignores?)\b",
    re.IGNORECASE,
)
_LISTENER_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|neither|nor|"
    r"won't|won’t|wouldn't|wouldn’t|can't|can’t|cannot|couldn't|couldn’t|"
    r"doesn't|doesn’t|don't|don’t|didn't|didn’t|isn't|isn’t|wasn't|wasn’t|"
    r"aren't|aren’t|weren't|weren’t|refuses?|refused|refusing|"
    r"fails?|failed|failing|ceases?|ceased|ceasing)\b",
    re.IGNORECASE,
)
_LISTENER_DIRECT_VP_PAT = (
    r"(?:(?:is|was|are|were|will|would|can|could|may|might|must|"
    r"continues?\s+to|continued\s+to|keeps?\s+on|kept\s+on)\s+)?"
    r"(?:listens?|listened|listening|hears?|heard|hearing|"
    r"waits?|waited|waiting|watches?|watched|watching|attends?|attended|attending|"
    r"reads?|reading|keeps?\s+(?:quiet|still|silent)|stays?\s+(?:quiet|still|silent)|"
    r"remains?\s+(?:quiet|still|silent)|holds?\s+(?:still|silent|quiet))\b"
)
_LISTENER_POSTURE_VP_PAT = (
    r"(?:leans?|leaned|leaning|steps?|stepped|stepping|moves?|moved|moving|"
    r"turns?|turned|turning|bends?|bent|bending|tilts?|tilted|tilting|"
    r"sits?|sat|sitting|stands?|stood|standing|kneels?|knelt|kneeling|"
    r"comes?|came|coming|pauses?|paused|pausing|stops?|stopped|stopping|"
    r"stays?|stayed|staying|remains?|remained|remaining|draws?|drew|drawing|"
    r"edges?|edged|edging|settles?|settled|settling)\b"
    r"[^,.;:!?]{0,60}"
    r"\b(?:to\s+(?:listen|hear|watch|read|wait|catch|follow|pay\s+attention)|"
    r"and\s+(?:listens?|listened|waits?|waited|watches?|watched|hears?|heard|"
    r"keeps?\s+(?:quiet|still|silent)|stays?\s+(?:quiet|still|silent)|"
    r"remains?\s+(?:quiet|still|silent))|"
    r"listening|waiting|watching)\b"
)
_LISTENER_VP_RE = re.compile(
    rf"^(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"(?:{_LISTENER_DIRECT_VP_PAT}|{_LISTENER_POSTURE_VP_PAT})",
    re.IGNORECASE,
)
_LISTENER_PARTICIPLE_TAIL_RE = re.compile(
    r"^,\s*(?:listening|waiting|watching|keeping\s+(?:quiet|still|silent)|"
    r"staying\s+(?:quiet|still|silent)|remaining\s+(?:quiet|still|silent)|"
    r"holding\s+(?:still|silent|quiet))\b",
    re.IGNORECASE,
)
_LISTENER_TAIL_FORBIDDEN_RE = re.compile(
    rf"[,;]|\bto\s+(?:{_STRICT_PLAYBACK_VERB_PAT}|{_INANIMATE_DELIVERY_VERB_PAT})\b|"
    r"\b(?:but|however|whereas|yet|so|while|although|though|because|since|"
    r"when|whenever|if|unless|until|before|after|that|which|who|whom|whose|then|"
    r"and|or|as(?!\s+well\b)|"
    r"is|was|are|were|will|shall|would|can|could|may|might|must|"
    r"has|have|had|does|do|did|comes?|came|goes?|went|leaves?|left|"
    r"steps?|stepped|turns?|turned|opens?|opened|takes?|took|"
    r"becomes?|became|gets?|got|interrupts?|interrupted)\b",
    re.IGNORECASE,
)
_LISTENER_CLAUSE_SPLIT_RE = re.compile(
    r",?\s*\b(?:while|whereas|although|though|even\s+though|but|yet|however)\b\s*"
    r"|,\s*\b(?:and|as|so)\b\s*",
    re.IGNORECASE,
)
_PURE_LISTENER_ACTION_RE = re.compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"(?:{_LISTENER_DIRECT_VP_PAT}|{_LISTENER_POSTURE_VP_PAT})",
    re.IGNORECASE,
)
_OBSERVER_NEG_AUX_PAT = (
    r"(?:(?:does|did|do|will|would|can|could)\s+not|"
    r"doesn['’]t|didn['’]t|don['’]t|won['’]t|wouldn['’]t|"
    r"can['’]t|cannot|couldn['’]t|never)"
)
_OBSERVER_INACTION_VERB_PAT = (
    r"(?:looks?(?:\s+(?:up|down|away|over|back|around))?|"
    r"glances?(?:\s+(?:up|down|away|over|back|around))?|"
    r"turns?(?:\s+(?:away|around|back|over))?|"
    r"moves?|stirs?|budges?|blinks?|flinch(?:es)?|nods?|shifts?|rises?|stands?\s+up|"
    r"reaches?|reacts?|speaks?|talks?|"
    r"says?\s+(?:anything|a\s+word)|utters?\s+(?:anything|a\s+word)|"
    r"makes?\s+a\s+sound|repl(?:y|ies)|answers?|responds?|interrupts?|interjects?)"
)
_OBSERVER_NEGATED_INACTION_VP_RE = re.compile(
    rf"^(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"{_OBSERVER_NEG_AUX_PAT}\s+"
    rf"(?:(?:{_LY_MODIFIER}|even|so\s+much\s+as)\s+)?"
    rf"{_OBSERVER_INACTION_VERB_PAT}\b",
    re.IGNORECASE,
)
_OBSERVER_NEGATED_INACTION_RE = re.compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"{_OBSERVER_NEG_AUX_PAT}\s+"
    rf"(?:(?:{_LY_MODIFIER}|even|so\s+much\s+as)\s+)?"
    rf"{_OBSERVER_INACTION_VERB_PAT}\b",
    re.IGNORECASE,
)
_EMPHATIC_REFLEXIVES = frozenset({
    "herself", "himself", "myself", "ourselves", "themselves", "yourself", "yourselves",
})


def _strip_emphatic_reflexive(tokens):
    """Drop a trailing emphatic human reflexive (`the keeper Ari herself` -> `the keeper Ari`)."""
    if len(tokens) >= 2 and tokens[-1].casefold() in _EMPHATIC_REFLEXIVES:
        return tokens[:-1]
    return tokens


_QUOTED_NAME_OPERAND = re.compile(r"“([^“”]+)”")
_QUOTED_NAME_REFERENCE = re.compile(r"“#([0-9]{1,18})”")
_SOURCE_TERM_RE = re.compile(rf"{_QUOTED_NAME_REFERENCE.pattern}|{_CLAUSE_TOKEN_RE.pattern}")


def _get_source_operand_text(phrase, context):
    """Restore quoted names only while reading the noun phrase of a parsed predicate."""
    if not context or "“#" not in phrase:
        return phrase

    def restore(reference):
        operand = _QUOTED_NAME_OPERAND.match(context, int(reference[1]))
        return operand[0] if operand else reference[0]

    return _QUOTED_NAME_REFERENCE.sub(restore, phrase)


def _extract_governing_np(phrase, context=""):
    """Parse the leading governing NP before any post-modifying PP/relative/clause."""
    phrase = _get_source_operand_text(phrase, context)
    operand = _QUOTED_NAME_OPERAND.match(phrase.strip())
    if operand:
        return {"det": None, "tokens": tuple(operand[1].split()), "quoted_name": True}
    head_clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", phrase.strip(), 1)[0]
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    if not raw_tokens:
        return None
    idx = 0
    det = None
    first_cf = raw_tokens[0].casefold()
    if first_cf in _DISPLAYED_DETERMINERS or first_cf == "its":
        det = first_cf
        idx = 1
    words = []
    for tok in raw_tokens[idx:idx + 8]:
        if tok.casefold() in _NP_POST_MODIFIER_STOPS:
            break
        words.append(tok)
    if not words:
        return None
    words = list(_strip_emphatic_reflexive(tuple(words)))
    return {"det": det, "tokens": tuple(words)}


def _extract_trailing_np(phrase):
    """Extract the rightmost NP antecedent before a relative pronoun (`beside the intercom`)."""
    cleaned = phrase.strip()
    if not cleaned:
        return ""
    postposed = re.search(
        rf"\b(?P<name>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s*,\s*"
        r"(?:the|a|an|this|that|our|my|his|her|their)\s+[^,.;:!?]+$",
        cleaned,
        re.IGNORECASE,
    )
    if postposed:
        name_toks = _CLAUSE_TOKEN_RE.findall(postposed.group("name"))
        if _is_valid_proper_name_words(name_toks):
            return postposed.group(0).strip()
    seg = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", cleaned)[-1].strip()
    toks = [match[0] for match in _SOURCE_TERM_RE.finditer(seg)]
    if not toks:
        return ""
    collected = []
    found_det = False
    for tok in reversed(toks[-6:]):
        tok_cf = tok.casefold()
        if tok_cf in _DISPLAYED_DETERMINERS or tok_cf == "its":
            collected.append(tok)
            found_det = True
            break
        if (tok_cf in _SOURCE_PREP_STOPS
                or tok_cf in _NP_POST_MODIFIER_STOPS
                or (collected and _CLAUSE_VERB_STOP_RE.match(tok))):
            break
        if collected and re.fullmatch(
            r"(?:stands?|stood|sits?|sat|waits?|waited|watches?|watched|"
            r"listens?|listened|looks?|looked|sees?|saw|faces?|faced|"
            r"holds?|held|points?|pointed|turns?|turned|steps?|stepped)",
            tok_cf,
        ):
            break
        collected.append(tok)
    if not collected:
        return ""
    result = list(reversed(collected))
    if not found_det:
        # Without a determiner, keep only trailing uppercase proper-name words if present.
        trailing_upper = []
        for tok in reversed(result):
            if _is_evidence_upper_initial(tok) or _QUOTED_NAME_REFERENCE.fullmatch(tok):
                trailing_upper.append(tok)
            else:
                break
        if trailing_upper:
            result = list(reversed(trailing_upper))
    return " ".join(result)


def _split_appositive_role_name(toks):
    """Split `[mod*] <role> <ProperName>` into `(role_tokens, name_tokens)`, or `(None, None)`."""
    if len(toks) < 2:
        return None, None
    for i, tok in enumerate(toks):
        if _is_evidence_upper_initial(tok):
            if i == 0:
                return None, None
            role_toks = tuple(toks[:i])
            name_toks = tuple(toks[i:])
            if (all(_is_evidence_lower_word(w) for w in role_toks)
                    and _is_valid_proper_name_words(list(name_toks))):
                return role_toks, name_toks
            return None, None
    return None, None


def _is_non_human_role_word(word, context=""):
    """True when `word` is an inanimate, polysemous, unresolved, or non-noun token."""
    word_cf = word.casefold()
    return (
        _matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
        or _matches_noun_set(word, _NON_LIVE_MODIFIERS)
        or _matches_noun_set(word, _POLYSEMOUS_SOURCE_NOUNS)
        or _matches_noun_set(word, _DEPICTION_OBJECT_NOUNS)
        or word_cf in _UNRESOLVED_SOURCE_HEADS
        or word_cf in _UNRESOLVED_SOURCE_MODS
        or word_cf in _NON_SUBJECT_TAG_WORDS
        or (bool(context) and _context_labels_noun_as_object(context, word_cf))
    )


def _is_context_attested_human_role(role_word, full_context):
    """True when `full_context` attests `role_word` in a live human subject mention."""
    if not full_context or not role_word or _is_non_human_role_word(role_word, full_context):
        return False
    role_cf = role_word.casefold()
    role_pat = re.escape(role_cf)
    mention_re = re.compile(
        r"\b(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{role_pat}s?)\b",
        re.IGNORECASE,
    )
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b", full_context, flags=re.I):
        sent = _EPONYM_CLAUSE_STRIP_RE.sub("", clause.strip())
        if not sent:
            continue
        for match in mention_re.finditer(sent):
            mod_toks = _CLAUSE_TOKEN_RE.findall(match.group("mods") or "")
            if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                   or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS) for m in mod_toks):
                continue
            prefix = sent[:match.start()].rstrip()
            if prefix and prefix.casefold() not in {"now", "then"}:
                continue
            predicate = sent[match.end():]
            # Step past up to 3 trailing proper-name words (`The watchmaker Ari is here`).
            for _ in range(3):
                next_name = re.match(rf"\s+({_EVIDENCE_WORD_PAT})(?![\w'-])", predicate)
                if next_name and _is_evidence_upper_initial(next_name.group(1)):
                    predicate = predicate[next_name.end():]
                else:
                    break
            if _DISTANT_PERSON_RE.search(predicate):
                continue
            if re.match(
                rf"\s+(?:(?:herself|himself|themselves)\s+)?"
                rf"(?:is\s+here|are\s+here|was\s+here|were\s+here|entered|"
                rf"{_EMBODIED_LIVE_VERBS_PAT}|{_LISTENER_DIRECT_VP_PAT}|"
                rf"(?:will|shall|can)\s+(?:ask|deliver|speak|read|pose))\b",
                predicate,
                re.IGNORECASE,
            ):
                explicit_print, depicted, _live = _resolve_role_referent_evidence(
                    full_context, role_cf, (), is_polysemous=False, is_trailing=False,
                )
                if not explicit_print and not depicted:
                    return True
    return False


def _classify_role_tokens(role_toks, full_context, *, det=None):
    """Classify a lowercase role phrase as `'media'`, `'live'`, or `'unresolved'`."""
    if not role_toks:
        return "unresolved"
    head = role_toks[-1]
    head_cf = head.casefold()
    mods = tuple(t.casefold() for t in role_toks[:-1])
    if any(_matches_noun_set(tok, _NON_LIVE_MODIFIERS) for tok in role_toks):
        return "media"
    if (_matches_noun_set(head, _MEDIA_DEVICE_ANCHORS)
            or _matches_noun_set(head, _DEPICTION_OBJECT_NOUNS)
            or _context_labels_noun_as_object(full_context, head_cf)):
        return "media"
    if head_cf in _UNRESOLVED_SOURCE_HEADS or any(m in _UNRESOLVED_SOURCE_MODS for m in mods):
        return "unresolved"
    if _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS):
        return "live"
    if _matches_noun_set(head_cf, _POLYSEMOUS_SOURCE_NOUNS):
        if (any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES)
                or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS)
                or _matches_noun_set(m, _DEPICTION_OBJECT_NOUNS)
                or _context_labels_noun_as_object(full_context, m) for m in mods)
                or (head_cf == "speaker" and any(m in _DEVICE_LOCATION_MODIFIERS for m in mods))):
            return "media"
        words = ([det] if det else ["the"]) + list(role_toks)
        if _classify_speaker_subject(words, full_context, allow_capitalized_det=True, is_trailing=False) == "human_role_np":
            return "live"
        return "unresolved"
    if _is_context_attested_human_role(head, full_context):
        return "live"
    return "unresolved"


def _context_labels_noun_as_object(context, noun_cf):
    """True when `context` explicitly labels/marks `noun_cf` as an object."""
    for match in _LOCAL_LABELED_OBJECT_RE.finditer(context):
        if (match["naming"].casefold() in {"named", "called", "known as"}
                and _matches_noun_set(match["kind"], _HUMAN_ROLE_NOUNS)):
            continue
        if _canonical_role_stem(match.group("kind"), {noun_cf}) is not None:
            return True
    return False


def _is_inanimate_governing_np(np_info, context):
    """True when the governing NP names an inanimate/media source, not a live person."""
    if not np_info or not np_info["tokens"]:
        return False
    toks = _strip_emphatic_reflexive(np_info["tokens"])
    if np_info.get("quoted_name") and _has_named_inanimate_evidence(context, toks):
        return True
    role_toks, _name_toks = _split_appositive_role_name(toks)
    if role_toks is not None:
        role_kind = _classify_role_tokens(role_toks, context, det=np_info.get("det"))
        return role_kind == "media"
    if len(toks) >= 2 and _is_evidence_upper_initial(toks[-1]):
        name_start = len(toks) - 1
        while name_start > 1 and _is_evidence_upper_initial(toks[name_start - 1]):
            if (_matches_noun_set(toks[name_start - 1], _MEDIA_DEVICE_ANCHORS)
                    or _matches_noun_set(toks[name_start - 1], _DEPICTION_OBJECT_NOUNS)
                    or _matches_noun_set(toks[name_start - 1], _HUMAN_ROLE_NOUNS)):
                break
            name_start -= 1
        prefix_toks = toks[:name_start]
        if prefix_toks and _classify_role_tokens(prefix_toks, context, det=np_info.get("det")) == "media":
            return True
    for tok in toks[:-1]:
        owner = _strip_possessive(tok)
        if owner is not None:
            owner_cf = owner.casefold()
            if (_matches_noun_set(owner_cf, _MEDIA_DEVICE_ANCHORS)
                    or _context_labels_noun_as_object(context, owner_cf)):
                return True
            if _matches_noun_set(owner_cf, _HUMAN_ROLE_NOUNS):
                return False
    head_cf = toks[-1].casefold()
    mods = tuple(t.casefold() for t in toks[:-1])
    if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS) for m in mods):
        return True
    if _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS):
        return False
    if head_cf in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they", "someone", "somebody"}):
        return False
    if _matches_noun_set(head_cf, _MEDIA_DEVICE_ANCHORS) or _matches_noun_set(head_cf, _DEPICTION_OBJECT_NOUNS):
        return True
    if _matches_noun_set(head_cf, _POLYSEMOUS_SOURCE_NOUNS):
        if (any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES) for m in mods)
                or (head_cf == "speaker" and any(m in _DEVICE_LOCATION_MODIFIERS for m in mods))
                or _context_labels_noun_as_object(context, head_cf)):
            return True
        return False
    if _context_labels_noun_as_object(context, head_cf):
        return True
    if _is_valid_proper_name_words(list(toks)):
        return _resolve_named_term_evidence(context, toks) == "inanimate"
    if _is_valid_device_label_words(list(toks)) and _has_named_inanimate_evidence(context, toks):
        return True
    return False


def _is_valid_listener_tail(tail):
    """True when `tail` contains only adverbial/PP/participial listener modifiers."""
    rest = tail.strip()
    while rest:
        part = _LISTENER_PARTICIPLE_TAIL_RE.match(rest)
        if part:
            rest = rest[part.end():].strip()
            continue
        return not _LISTENER_TAIL_FORBIDDEN_RE.search(rest)
    return True


def _is_observer_negated_inaction_clause(cleaned, full_context=""):
    """True when a single negated clause expresses only passive human observer inaction."""
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    if _is_inanimate_clause_subject(cleaned, full_context):
        return False
    match = _OBSERVER_NEGATED_INACTION_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_observer_negated_inaction_vp(cleaned):
    """True when a subjectless negated VP expresses only passive observer inaction."""
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    match = _OBSERVER_NEGATED_INACTION_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_single_pure_listener_clause(clause, full_context=""):
    """True when a single clause expresses only listening/waiting/attention."""
    cleaned = clause.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 140:
        return False
    if _is_observer_negated_inaction_clause(cleaned, full_context):
        return True
    if _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned) or _LISTENER_NEGATION_RE.search(cleaned):
        return False
    match = _PURE_LISTENER_ACTION_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_pure_listener_vp(vp):
    """True when a subjectless coordinated VP expresses only listening/waiting/attention."""
    cleaned = vp.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 120:
        return False
    if _is_observer_negated_inaction_vp(cleaned):
        return True
    if _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned) or _LISTENER_NEGATION_RE.search(cleaned):
        return False
    match = _LISTENER_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_pure_listener_clause(clause, full_context=""):
    """True when `clause` (single or coordinated) expresses only listening/waiting/attention."""
    cleaned = clause.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 260:
        return False
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    fronted = _FRONTED_SUBORDINATE_RE.match(cleaned)
    if fronted:
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        if conj_cf not in {"while", "as", "whereas", "although", "though", "even though"}:
            return False
        return (_is_pure_listener_clause(fronted.group("sub_body"), full_context)
                and _is_pure_listener_clause(fronted.group("main"), full_context))
    parts = [p.strip() for p in _LISTENER_CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) >= 2:
        if not _is_pure_listener_clause(parts[0], full_context):
            return False
        return all(_is_pure_listener_clause(p, full_context) or _is_pure_listener_vp(p) for p in parts[1:])
    if _is_single_pure_listener_clause(cleaned, full_context):
        return True
    for sep in re.finditer(r"\s+and\s+", cleaned, re.IGNORECASE):
        left = cleaned[:sep.start()].strip()
        right = cleaned[sep.end():].strip()
        if (_is_single_pure_listener_clause(left, full_context)
                and (_is_pure_listener_clause(right, full_context) or _is_pure_listener_vp(right))):
            return True
    return False


# Temporal heads take either adverbial degree or a measure of time.
_DEGREE_MODIFIER = rf"(?:{_LY_MODIFIER}|very|quite|rather|almost|just|right)"
_FRONTED_SUBORDINATE_RE = re.compile(
    rf"^(?:(?:{_DEGREE_MODIFIER}\s+)*(?:{_DURATION}\s+)?(?=before\b|after\b))?"
    r"(?P<conj>although|though|even\s+though|even\s+if|while|whereas|"
    r"because|since|if|unless|when|whenever|after|before|as|despite|in\s+spite\s+of)\s+"
    r"(?P<sub_body>[^,;]+),\s+(?P<main>.+)$",
    re.IGNORECASE,
)
_FACTUAL_SUBORDINATE_CONJS = frozenset({
    "although", "though", "even though", "while", "whereas",
    "because", "since", "when", "as",
})
_PLAYBACK_CANCEL_RE = re.compile(
    r"\b(?:instead|own\s+question|switches?\s+off|turns?\s+off|shuts?\s+off|"
    r"mutes?|(?:stops?|stopped)(?!\s+to\s+(?:listen|hear|watch|read)\b)|"
    r"cancels?|overrides?|replaces?|ignores?|fails?\s+to|refuses?\s+to|ceases?\s+to)\b",
    re.IGNORECASE,
)
_SUBJECT_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)
_DEVICE_CANCEL_ACTION_RE = re.compile(
    r"\b(?:cancels?|cancelled|canceled|overrides?|overrode|replaces?|replaced|ignores?|ignored|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to|ceases?\s+to|ceased\s+to)\b",
    re.IGNORECASE,
)
_SHUTDOWN_VERB = r"(?:silence[sd]?|mute[sd]?|unplug(?:s|ged)?|disconnect(?:s|ed)?|stop(?:s|ped)?)"
_POWER_VERB = r"(?:switch(?:es|ed)?|turn(?:s|ed)?|shut[s]?|power(?:s|ed)?)"
# Asserting adverbs only: a hedge ("apparently") or an approximation
# ("nearly", "hardly") does not complete the shutdown.
_SHUTDOWN_MANNER = (
    r"(?:(?:actually|already|also|again|accidentally|abruptly|certainly|clearly|completely|conclusively|"
    r"definitely|definitively|deliberately|eventually|finally|firmly|fully|immediately|intentionally|just|manually|now|"
    r"permanently|positively|promptly|quickly|quietly|since|slowly|successfully|suddenly|temporarily|then|"
    r"unambiguously|undoubtedly|unequivocally)\s+)*"
)
_SHUTDOWN_PASSIVE = re.compile(
    rf"(?P<target>.+?)(?:\s+(?:is|was|got|(?:has|had)\s+{_SHUTDOWN_MANNER}been)|['’]s\s+(?:{_SHUTDOWN_MANNER}been)?)\s*"
    rf"{_SHUTDOWN_MANNER}(?:silenced|muted|unplugged|disconnected|stopped|(?:switched|turned|shut|powered)\s+off)", re.I,
)
_SHUTDOWN_ACTIVE = re.compile(
    rf"(?P<actor>.+?)\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:{_SHUTDOWN_VERB}\s+(?P<object>.+)"
    rf"|{_POWER_VERB}\s+(?:off\s+(?P<after>.+)|(?P<before>.+)\s+off))", re.I,
)
_DEVICE_STOPPED = re.compile(
    rf"(?P<target>.+?)\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:stopped|stops)(?:\s+playing)?", re.I,
)
_SPEAKING_STEP = re.compile(r"(?P<actor>.+?)\s+(?:stepped|steps?)\s+forward\s+to\s+speak", re.I)
# A room modifier can distinguish devices with the same head noun.
_DEVICE_ROOMS = frozenset({"attic", "cellar", "corridor", "foyer", "gallery", "kitchen", "library", "lobby"})
_DEVICE_PLACE = rf"{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}}"
_DEVICE_IN_PLACE = re.compile(rf"(?P<device>.+?)\s+in\s+the\s+(?P<place>{_DEVICE_PLACE})", re.I)
# Prefer the shortest complete origin before the directional phrase.
# "back into" starts the direction, whereas "back room into" finishes the room.
_DEVICE_ORIGIN = _DEVICE_PLACE + "?"
_DEVICE_TRANSPORT = r"(?:moved|carried|wheeled|rolled|transported|transferred|relocated|brought)"
_DEVICE_MOVE = re.compile(
    rf"(?:(?P<subject>.+?)\s+(?:is|was|has\s+been|had\s+been)\s+(?:{_DEVICE_TRANSPORT}|taken)|"
    rf"(?P<agent>.+?)\s+(?:{_DEVICE_TRANSPORT}|moves?|carr(?:y|ies)|wheels?|rolls?|transports?|"
    rf"transfers?|relocates?|brings?|takes?|took)\s+(?P<object>.+?))"
    rf"\s+(?:from\s+the\s+(?P<origin>{_DEVICE_ORIGIN})\s+)?(?:back\s+)?(?:into|to)\s+the\s+(?P<place>{_DEVICE_PLACE})",
    re.I,
)
# The same device starting again restores its binding after a shutdown.
_RESTART_AUXILIARY = (
    r"(?:(?P<modal>may|might|could|would|will|can|should)\s+"
    r"(?:(?P<modal_negative>not|never)\s+)?(?:(?P<perfect>have)\s+)?|"
    r"(?P<negative>never|(?:did|does|has|had)\s+not|(?:did|does|has|had|could|would|should)n['’]t|"
    r"cannot|can['’]t|won['’]t)\s+(?:have\s+)?|(?P<asserted_aux>does|did|has|had)\s+)?"
)
_DEVICE_RESUMED = re.compile(
    rf"(?P<target>.+?)\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}"
    r"(?:(?:resume[sd]?|start(?:s|ed)?|began|begins?|begun)\s+"
    r"(?:(?:playing|to\s+play)(?:\s+again)?|again)|(?:came|comes?)\s+back\s+on|"
    r"(?:was|is|(?P<nonfinite>be|been))\s+(?:(?P<passive_negative>not|never)\s+)?"
    r"(?:unmuted|restarted|brought\s+back\s+online(?:\s+when\s+it\s+was\s+(?:switched|turned)\s+back\s+on)?|"
    r"(?:switched|turned)\s+on\s+again|switched\s+back\s+on|turned\s+back\s+on))", re.I,
)
_DEVICE_RESTART_ACTIVE = re.compile(
    rf"(?P<actor>.+?)\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}(?:(?:unmute[sd]?|restart(?:ed|s)?)\s+(?P<object>.+)"
    r"|(?:switch(?:ed|es)?|turn(?:ed|s)?)\s+(?:(?P<before>.+?)\s+back\s+on|back\s+on\s+(?P<after>.+)))", re.I,
)
# A stated intention to speak is only prospective. Its actor can still
# withdraw it: silence, a negated speech act or a change of mind.
_SPEECH_WITHDRAWAL_RE = re.compile(
    r"\b(?:(?:decided|decides|chose|chooses|resolved|preferred|opted|elected)\s+(?:to\s+)?)?(?:"
    r"(?:stay(?:ed|s)?|remain(?:ed|s)?|kept|keeps?|fell|falls?|went|goes|sat|sits?|stood|stands?|was|is)\s+"
    r"(?:silent|quiet|mute|wordless|speechless)|"
    r"(?:chose|chooses|preferred|prefers)\s+silence|(?:said|says|asked|asks)\s+nothing|"
    r"(?:held|holds?)\s+(?:her|his|their)\s+tongue|"
    r"(?:changed|changes)\s+(?:her|his|their)\s+mind|(?:thought|thinks)\s+better\s+of\s+it|"
    r"withdrew|withdraws|stepped\s+back|steps\s+back|sat\s+(?:back\s+)?down|"
    r"(?:did\s+not|didn['’]t|does\s+not|doesn['’]t|never|would\s+not|wouldn['’]t)\s+(?:speak|ask|say|talk|pose)|"
    r"not\s+to\s+(?:speak|ask)|against\s+(?:speaking|asking|it)"
    r")\b", re.I,
)
# Restart wording the transition parser could not attach to a device.
_RESTART_WORDING_RE = re.compile(
    r"\b(?:resum(?:ed|es)|restart(?:ed|s)|unmut(?:ed|es)|(?:came|comes)\s+back\s+on|"
    r"(?:switched|switches|turned|turns|put|puts)\s+(?:[\w'’-]+\s+){0,3}back\s+on\b|"
    r"(?:started|starts|began|begins)\s+(?:playing|again|to\s+play))", re.I,
)
_RESUMED_PERSONAL_ACTIVITY_RE = re.compile(
    r"(?P<actor>.+?) (?:resumed|resumes) (?:his|her|their) (?:shift|work|duties|rounds|break|meal|knitting|sewing)", re.I,
)
# A fronted time adverbial does not change the clause's subject.
_FRONTED_TIME_RE = re.compile(
    r"^(?:(?:a|one)\s+(?:moment|second|minute|while)\s+later|moments?\s+later|seconds?\s+later|"
    r"later|then|soon|afterwards?|suddenly|finally|again|at\s+once|immediately|eventually)\s*,?\s+", re.I,
)
_WITHDRAWAL_SUBJECT_SPLIT_RE = re.compile(r"[,;]|\b(?:and|but|then|yet|so|however)\b", re.I)
# A finite speech predicate must govern the replacement, including in an
# elliptical conjunct. Merely planning or mentioning one's own question
# does not interrupt the current source.
_OWN_UTTERANCE_PAT = (
    r"(?:(?:his|her|their|my|our)\s+own\s+(?:question|words?|line|remark|prompt)|"
    r"(?:a\s+)?(?:question|words?|line|remark|prompt)\s+of\s+(?:his|her|their|my|our)\s+own|"
    r"(?:a\s+different|another)\s+(?:question|prompt|line|remark))"
)
_HANDOFF_VERB_RE = re.compile(r"\b(?:(?:takes?|took|taking|taken)\s+over|interrupt(?:s|ed|ing)?)\b", re.I)
# A named object or predecessor belongs to the handoff only when the following
# delivery identifies the utterance, e.g. "interrupted the host to ask the next question".
_HANDOFF_BEFORE_DELIVERY_RE = re.compile(
    rf"(?:(?:(?:did|does|do)\s+)?{_SHUTDOWN_MANNER}(?:(?:takes?|took)\s+over|interrupt(?:s|ed)?)|"
    rf"(?:has|have|had)\s+{_SHUTDOWN_MANNER}(?:taken\s+over|interrupted))"
    rf"(?:\s+(?:from\s+)?{_SOURCE_ARGUMENT})?", re.I,
)
_COMPLETED_DELIVERY_LEAD_RE = re.compile(
    rf"(?:(?:has|have|had)\s+)?{_SHUTDOWN_MANNER}(?:managed|manages?|proceeded|proceeds?|went on|goes on)", re.I,
)
_LIVE_TAKEOVER_RE = re.compile(
    rf"\b(?:(?:has|have|had|did|does|do)\s+)?{_SHUTDOWN_MANNER}(?:"
    r"(?:interrupt(?:s|ed)?|(?:takes?|took)\s+over)(?:\s+(?:it|the (?:playback|broadcast|recording)))?"
    r"(?=$|,?\s+(?:and|but)\b|\s+to\s+(?:ask|speak|pose|say)\b)|"
    rf"{_FINITE_CUT_IN_PAT}\s+with\s+{_OWN_UTTERANCE_PAT}\b|"
    r"(?:(?:steps?|stepped|cuts?|breaks?|broke|chimes?|chimed)\s+in\s+to\s+)?"
    r"(?:asks?|asked|poses?|posed|voices?|voiced|delivers?|delivered|reads?)\s+"
    rf"(?:(?:me|him|her|them|us)\s+)?(?:{_OWN_UTTERANCE_PAT}|"
    r"(?:it|this)\s+(?:live|herself|himself|themselves|personally|in\s+person|aloud|instead|first))\b|"
    r"(?:speaks?|spoke|asks?|asked|talks?|talked|(?:steps?|stepped|cuts?|breaks?|broke|chimes?|chimed)\s+in|"
    r"voices?|voiced|reads?|delivers?|delivered)(?:\s+up)?\s+(?:instead|first)\b)", re.I,
)
_NO_UPCOMING_QUOTE_RE = re.compile(rf"\bno\s+{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_PLAYBACK_QUOTE_NP_RE = re.compile(rf"\b{_PLAYBACK_QUOTE_NP}\b", re.IGNORECASE)
_SCENE_LINE_BREAK = rf"(?:{_LINE_BREAK}|[\u2028\u2029])"
_SCENE_BREAK_RE = re.compile(
    rf"(?:{_SCENE_LINE_BREAK}[ \t]*)+(?:\*[ \t]*\*[ \t]*\*|-{{3,}}|={{3,}}|#{{3,}}|~[ \t]*~[ \t]*~)"
    rf"[ \t]*(?:{_SCENE_LINE_BREAK}[ \t]*)+"
)
_SUBJECT_PRONOUNS = frozenset({
    "i", "you", "he", "she", "it", "we", "they",
    "someone", "somebody", "everyone", "everybody",
})


_LOCAL_NEG_IN_CLAUSE_RE = re.compile(
    r"\b(?:not|never|without|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"avoids?|avoided|avoiding|refrains?\s+from|refrained\s+from|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)


def _has_asserted_cancel_action(clause):
    match = _DEVICE_CANCEL_ACTION_RE.search(clause)
    if not match or re.search(r"\b(?:if|unless|whether)\b", clause, re.I):
        return False
    lead = clause[:match.start()].strip()
    if not lead:
        return True
    actor = _extract_clause_subject_np(clause, clause)
    if not actor:
        return False
    words = ([actor["det"]] if actor["det"] else []) + list(actor["tokens"])
    subject = " ".join(words).casefold()
    lead = lead.casefold()
    if lead == subject:
        return True
    return lead.startswith(subject + " ") and bool(re.fullmatch(
        rf"(?:(?:has|had|did) )?{_SHUTDOWN_MANNER}", lead[len(subject) + 1:] + " "))


def _clause_negates_upcoming_source(clause, *, allow_elliptic=False):
    """True when `clause` explicitly negates an upcoming-utterance source binding."""
    if _NO_UPCOMING_QUOTE_RE.search(clause):
        return True
    has_target = bool(_PLAYBACK_QUOTE_NP_RE.search(clause)) or (
        allow_elliptic and bool(_ELLIPTIC_ORDINAL_NP_RE.search(clause))
    )
    return has_target and bool(_PLAYBACK_NEGATION_RE.search(clause))


def _clause_cancels_playback(clause, *, allow_elliptic=False):
    """True when `clause` cancels or negates device playback without being negated itself."""
    # A denied human delivery leaves its competing playback source intact.
    handoff = _HANDOFF_VERB_RE.search(clause)
    if handoff or _PLAYBACK_NEGATION_RE.search(clause):
        delivery = _INANIMATE_DELIVERY_ACTIVE_RE.search(clause) or (
            allow_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.search(clause))
        if delivery:
            lead = clause[:delivery.start()]
            if ((handoff and handoff.end() <= delivery.start())
                    or (_PLAYBACK_NEGATION_RE.search(lead) and not _is_inanimate_clause_subject(lead, clause))):
                return False
    return (_clause_negates_upcoming_source(clause, allow_elliptic=allow_elliptic)
            or _has_asserted_cancel_action(clause))


def _get_playback_transition(clause, context):
    """Read a complete asserted predicate, keeping its actor or affected device."""
    kind = "shutdown"
    clause = _FRONTED_TIME_RE.sub("", clause)
    move = _DEVICE_MOVE.fullmatch(clause) if re.search(r"\b(?:into|to)\s+the\b", clause, re.I) else None
    if move:
        agent = move["agent"]
        if agent and not (_is_positive_mixed_sibling_speaker(
                agent.split(), context, is_physical_vocal_verb=False, has_human_voice_manner=False)
                or agent.casefold().removeprefix("the ") in _HUMAN_AGENT_SUBJECT_WORDS):
            return None
        return _get_device_event_target("moved", move["object"] or move["subject"], clause, context,
                                        origin=" ".join(move["origin"].casefold().split()) if move["origin"] else None,
                                        destination=" ".join(move["place"].casefold().split()))
    stopped_device = _SHUTDOWN_PASSIVE.fullmatch(clause) or _DEVICE_STOPPED.fullmatch(clause)
    resumed_device = _DEVICE_RESUMED.fullmatch(clause)
    if resumed_device and resumed_device["nonfinite"] and not (
            resumed_device["modal"] or resumed_device["negative"] or resumed_device["asserted_aux"] in {"has", "had"}):
        return None
    if stopped_device or resumed_device:
        target = (stopped_device or resumed_device)["target"]
        kind = "shutdown" if stopped_device else "resumed"
    else:
        step = _SPEAKING_STEP.fullmatch(clause)
        restart = _DEVICE_RESTART_ACTIVE.fullmatch(clause)
        action = step or restart or _SHUTDOWN_ACTIVE.fullmatch(clause)
        if not action:
            return None
        actor = action["actor"]
        if not _is_positive_mixed_sibling_speaker(
                actor.split(), context, is_physical_vocal_verb=False, has_human_voice_manner=False):
            return None
        if step:
            return {"kind": "live", "np": _extract_governing_np(actor, context), "prospective": True}
        kind = "resumed" if restart else "shutdown"
        target = action["object"] or action["before"] or action["after"]
    scope = {}
    if kind == "resumed":
        predicate = resumed_device or restart
        if predicate["modal"] and predicate["perfect"]:
            scope["possible_completion"] = True
        elif (predicate["negative"] or predicate["modal_negative"]
              or (resumed_device and resumed_device["passive_negative"])):
            scope["denied"] = True
        elif predicate["modal"]:
            scope["prospective_restart"] = True
    return _get_device_event_target(kind, target, clause, context, **scope)


def _get_device_event_target(kind, target, clause, context, **details):
    located = _DEVICE_IN_PLACE.fullmatch(target)
    if located:
        target = located["device"]
        details["location"] = " ".join(located["place"].casefold().split())
    if target.casefold() in {"it", "playback", "the playback", "the recording"}:
        return {"kind": kind, "np": None, "clause": clause, **details}
    np = _extract_governing_np(target, context)
    if not np or not (_is_inanimate_governing_np(np, context) or
                      (details.get("denied") and np["tokens"][-1].casefold() in _POLYSEMOUS_SOURCE_NOUNS)):
        return None
    words = ([np["det"]] if np["det"] else []) + list(np["tokens"])
    if (words[0].casefold() == "another"
            or (np["det"] in {"a", "an"} and np["tokens"][0].casefold() in _DISTINCT_DEVICE_WORDS)):
        return {"kind": kind, "np": np, "distinct": True, **details}
    definite = np["det"] in {"the", "this", "that"} or _strip_possessive(words[0])
    if not definite and not (kind == "resumed" and np["det"] in {"a", "an"}):
        return None
    if target.casefold().split() != [word.casefold() for word in words]:
        return None
    return {"kind": kind, "np": np, "clause": clause, **details}


def _is_same_playback_device(source, target, context):
    source_words = tuple(w.casefold() for w in source["tokens"])
    target_words = tuple(w.casefold() for w in target["tokens"])
    head = source_words[-1]
    if target_words[-1] != head:
        return False
    # A shortened definite description can refer back to the hall console,
    # provided there is only one compatible console in the asserted context.
    if head not in _MEDIA_DEVICE_ANCHORS:
        return source_words == target_words
    owners = []
    for mention in re.finditer(rf"(?<![\w-]){re.escape(head)}(?![\w-])", context, re.I):
        owner = _get_device_owner(context, mention.start(), head, 0, owners, (None, True))
        if owner not in owners:
            owners.append(owner)
    sources = [owner for owner in owners if not source_words[:-1] or owner[1] == source_words[:-1]]
    targets = [owner for owner in owners if not target_words[:-1] or owner[1] == target_words[:-1]]
    return len(sources) == 1 and sources == targets


def _split_device_room(modifiers, *places):
    """Separate a known location suffix from stable device descriptors."""
    for place in sorted((place for place in places if place), key=len, reverse=True):
        words = tuple(place.split())
        if modifiers[-len(words):] == words:
            return modifiers[:-len(words)], place
    if modifiers and modifiers[-1] in _DEVICE_ROOMS:
        return modifiers[:-1], modifiers[-1]
    return modifiers, None


# "A second radio" makes the device already bound to the utterance the first.
_DEVICE_ORDINALS = frozenset({"first", "second", "third"})


def _get_device_description(np, *places):
    """Return the stable descriptors, named room and ordinal of a device noun phrase."""
    words = tuple(w.casefold() for w in np["tokens"][:-1] if w.casefold() not in _DEVICE_IDENTITY_INTENSIFIERS)
    ordinal = words[0] if words and words[0] in _DEVICE_ORDINALS else None
    mods, room = _split_device_room(words[1:] if ordinal else words, *places)
    return mods, room, ordinal


def _get_descriptor_match(src_mods, dst_mods, rivals):
    """Decide by stable descriptors alone: True for the bound device, False for another, None if open."""
    if not dst_mods or not src_mods:
        return None
    if dst_mods != src_mods:
        return False
    return None if any(not mods or mods == dst_mods for _, mods, _ in rivals) else True


class _DeviceReferent(NamedTuple):
    bound: bool | None
    rivals: tuple[int, ...] = ()  # Indices in other_devices, stable across moves.


def _get_device_referent(previous, event, context, adjacent):
    """Resolve a reference against the bound source and each known rival."""
    source = previous["np"]
    src = tuple(word.casefold() for word in source["tokens"])
    move_origin = event.get("origin")
    room = event.get("location") or move_origin
    origin = previous.get("origin")
    src_mods, source_modifier = _split_device_room(src[:-1], origin, room)
    src_room = None if previous.get("unlocated") else previous.get("location") or source_modifier
    rivals = previous.get("other_devices", ())
    target = event["np"]
    if target is None or event.get("demonstrative"):
        candidates = adjacent.rivals if adjacent.bound is not None or adjacent.rivals else range(len(rivals))
        located = tuple(i for i in candidates if not room or rivals[i][0] in {None, room})
        if (adjacent.bound and room and src_room and room != src_room) or (
                adjacent.bound is False and adjacent.rivals and not located):
            return _DeviceReferent(None, adjacent.rivals)
        return _DeviceReferent(adjacent.bound, located)
    if event.get("distinct"):
        return _DeviceReferent(False)
    dst = tuple(word.casefold() for word in target["tokens"])
    generic = dst[-1] in {"device", "unit"} and not set(dst[:-1]) - _DEVICE_IDENTITY_INTENSIFIERS
    if src[-1] != dst[-1] and not (generic and adjacent.bound):
        return _DeviceReferent(None if generic and event["kind"] != "moved" else False)

    mods, named_room, ordinal = _get_device_description(target, src_room, origin, room, *(r[0] for r in rivals))
    identities = tuple(i for i, (_, known, rank) in enumerate(rivals)
                       if (not ordinal or ordinal == rank) and (not mods or not known or mods == known))
    if (room and named_room and named_room != room) or (move_origin and move_origin != room):
        return _DeviceReferent(None, identities)
    room = room or named_room
    candidates = tuple(i for i in identities if not room or rivals[i][0] in {None, room})
    designated = any(rank for _, _, rank in rivals)
    bound_identity = (not ordinal or (ordinal == "first" and designated)) and (not mods or mods == src_mods)
    if (ordinal or mods) and rivals:
        # Keep an explicit contradiction unresolved, including for a restart.
        if room and (bound_identity or identities) and not candidates and not (
                bound_identity and src_room in {None, room}):
            return _DeviceReferent(None, identities)
        if ordinal and mods and not (bound_identity or identities):
            return _DeviceReferent(None)
    if ordinal:
        if identities:
            return _DeviceReferent(False, candidates)
        return _DeviceReferent(True if bound_identity and ordinal == "first" else None)
    if room and previous.get("unlocated"):
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if room:
        shared = any(place == room for place, *_ in rivals)
        if src_room and room != src_room:
            if event["kind"] == "mention" and room not in {origin, source_modifier} and not shared:
                return _DeviceReferent(None, candidates)
            if previous.get("location") or room in _DEVICE_ROOMS or shared:
                return _DeviceReferent(False, candidates)
            return _DeviceReferent(None, candidates)
        if not src_room and not (adjacent.bound and (generic or "same" in dst[:-1])):
            return _DeviceReferent(None, candidates)
        if mods and mods != src_mods:
            return _DeviceReferent(False, candidates)
        if candidates or target["det"] in {"a", "an"}:
            return _DeviceReferent(None, candidates)
        return _DeviceReferent(True)
    if target["det"] in {"a", "an"}:
        return _DeviceReferent(None, candidates)
    if not mods:
        if adjacent.bound:
            return _DeviceReferent(True)
        if rivals:
            return _DeviceReferent(None, candidates)
    elif src_mods and (rivals or source_modifier):
        # A stable descriptor survives a change of subject. If a rival
        # shares it, the shortened reference alone cannot select either one.
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if _strip_possessive(src[0]) and _strip_possessive(dst[0]):
        return _DeviceReferent(src == dst, candidates)
    return _DeviceReferent(_is_same_playback_device(source, target, context), candidates)


_PLAYBACK_TRANSITIONS = frozenset({"shutdown", "resumed", "moved"})


def _apply_playback_transition(previous, event, context, *, referent=None):
    """Apply a move or playback change to the device already bound to the utterance."""
    kind = event["kind"]
    if kind not in _PLAYBACK_TRANSITIONS or not previous:
        return event
    if (event.get("denied") or event.get("prospective_restart")
            or previous["kind"] not in {"media", "cancelled"} or not previous.get("np")):
        return previous
    if ((kind == "shutdown" and previous["kind"] == "cancelled" and not previous.get("possible_completion"))
            or (kind == "resumed" and previous["kind"] == "media")):
        return previous
    if referent is None:
        referent = _get_device_referent(previous, event, context, _DeviceReferent(True))
    if kind == "moved" and referent.bound is not True:
        return _get_moved_rival_state(previous, event, referent)
    if event.get("possible_completion") and referent.bound is not False:
        return dict(previous, possible_completion=True)
    if referent.bound:
        if kind == "moved":
            moved = {key: value for key, value in previous.items() if key != "unlocated"}
            return dict(moved, location=event["destination"],
                        origin=previous.get("origin", previous.get("location") or event.get("origin") or event.get("location")))
        return dict(previous, kind="cancelled" if kind == "shutdown" else "media", possible_completion=False)
    if referent.bound is None and kind == "resumed":
        return {"kind": "unresolved"}
    return previous


def _get_moved_rival_state(previous, event, referent):
    """Keep known rivals at stable indices even when their rooms become uncertain."""
    rivals = list(previous.get("other_devices", ()))
    target = event["np"]
    if target and target["tokens"][-1].casefold() != previous["np"]["tokens"][-1].casefold():
        return previous
    if target and referent.bound is False and not referent.rivals:
        if event.get("distinct"):
            words = tuple(word.casefold() for word in target["tokens"][:-1])
            mods = tuple(word for word in words if word not in _DISTINCT_DEVICE_WORDS)
            rank = "second" if "second" in words else None
        else:
            mods, _, rank = _get_device_description(target, event.get("location"), event.get("origin"))
        rivals.append((event["destination"], mods, rank))
    else:
        destination = event["destination"] if referent.bound is False and len(referent.rivals) == 1 else None
        for index in referent.rivals:
            _, mods, rank = rivals[index]
            rivals[index] = (destination, mods, rank)
    state = dict(previous, other_devices=tuple(rivals))
    if referent.bound is None:
        state.update(location=None, unlocated=True)
    return state


def _is_speech_withdrawn(text, actor_np, context):
    """True when `text` asserts that this prospective speaker, or possibly them, stays silent."""
    for match in _SPEECH_WITHDRAWAL_RE.finditer(text):
        local = _WITHDRAWAL_SUBJECT_SPLIT_RE.split(text[:match.start()])[-1]
        if _LOCAL_NEG_IN_CLAUSE_RE.search(local):
            continue
        words = [w for w in local.split() if not re.fullmatch(
            rf"{_CONJUNCT_ADVERB}|[a-z]+ly|instead|finally|eventually|ultimately", w, re.I)]
        subject = _extract_clause_subject_np(" ".join(words), context) if words else None
        # Only a different, explicitly named subject keeps the intention open.
        if (not subject or not subject["tokens"]
                or subject["tokens"][-1].casefold() in _SUBJECT_PRONOUNS
                or _quote_source_matches_tag(actor_np, words, context)):
            return True
    return False


def _mentions_competing_device(sentence, source_np, context):
    """True when `sentence` introduces an inanimate referent other than the bound device."""
    words = re.findall(r"[\w'’-]+", sentence)
    for index, word in enumerate(words):
        if (word.casefold() in {"playback", "recording"}
                or not (_matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
                        or _matches_noun_set(word, _DEPICTION_OBJECT_NOUNS))):
            # "The playback" and "the recording" name the bound utterance itself.
            continue
        start = index
        while start > 0 and index - start < 3 and words[start - 1].casefold() not in _DISPLAYED_DETERMINERS:
            start -= 1
        mention = {"det": None, "tokens": words[start:index + 1]}
        if not (source_np and _is_same_playback_device(source_np, mention, context)):
            return True
    subject = _extract_clause_subject_np(sentence, context)
    return bool(subject and subject["tokens"] and _is_inanimate_governing_np(subject, context)
                and not (source_np and _is_same_playback_device(source_np, subject, context)))


# A lone intransitive activity gives the following pronoun a single subject.
# Restrict the predicate so an object, relative clause or location suffix
# cannot silently become part of that subject.
_DEVICE_ACTIVITY = re.compile(
    rf"(?P<target>.+?)\s+{_SHUTDOWN_MANNER}(?:[a-z]+ed|hums?|crackles?|"
    r"flickers?|buzz(?:es)?|rattles?|hiss(?:es)?|blinks?|"
    r"beeps?|clicks?|rang|fell silent|went quiet)(?:\s+again)?", re.I)
_DISTINCT_DEVICE_WORDS = frozenset({"another", "different", "second", "new", "separate"})
_OTHER_DEVICE_MENTION = re.compile(r"(?:another|a (?:second|different|separate|new))\s+", re.I)
_DEVICE_STATIONARY_PLACE = re.compile(
    rf"(?:(?:stood|stayed|remained|was|sat)\s+)?in the (?P<place>{_DEVICE_PLACE})", re.I)


def _get_other_device_description(sentence, previous):
    """Read the descriptors and room of an explicitly introduced same-kind device."""
    intro = _OTHER_DEVICE_MENTION.match(sentence)
    if not intro:
        return None
    rank = "second" if intro.group().split()[-1].casefold() == "second" else None
    head = re.escape(previous["np"]["tokens"][-1])
    mention = re.match(rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}?){head}\b", sentence[intro.end():], re.I)
    if not mention:
        return None
    description = sentence[intro.end() + mention.end():].strip()
    activity = _DEVICE_ACTIVITY.fullmatch(description)
    place = _DEVICE_STATIONARY_PLACE.fullmatch(activity["target"] if activity else description)
    room = " ".join(place["place"].casefold().split()) if place else None
    mods, room_modifier = _split_device_room(tuple(mention["mods"].casefold().split()), previous.get("location"))
    return room or room_modifier, mods, rank


def _is_bare_demonstrative(np):
    """True for "that radio" or "this same radio": a demonstrative with no descriptor."""
    return np["det"] in {"this", "that"} and all(
        word.casefold() in _DEVICE_IDENTITY_INTENSIFIERS for word in np["tokens"][:-1])


def _get_activity_device(clause, context):
    """Read the device subject of an activity immediately before a transition."""
    clause = re.sub(r"(?:,?\s+(?:and|then))+$", "", clause.strip(), flags=re.I).strip(" ,.")
    activity = _DEVICE_ACTIVITY.fullmatch(clause)
    return activity and _get_device_event_target("mention", activity["target"], clause, context)


def _get_device_adjacency(clause, previous, context, adjacent):
    """Keep the identity of the device mentioned by a lone activity."""
    if not previous or not previous.get("np"):
        return _DeviceReferent(None)
    if previous.get("location") or previous.get("other_devices"):
        target = _get_activity_device(clause, context)
        if target and target["np"]:
            return _get_device_referent(previous, target, context, adjacent)
    if clause and _mentions_competing_device(clause, previous["np"], context):
        return _DeviceReferent(None)
    return adjacent


def _clause_has_live_override(clause, full_context):
    """True when a human-subject clause explicitly interrupts or overrides playback with live speech."""
    return _get_live_override_actor(clause, full_context) is not None


_CONJUNCT_ADVERB = (
    r"(?:also|then|still|even|soon|later|now|again|just|only|"
    r"immediately|quickly|quietly|softly|loudly|repeatedly)"
)
_LEADING_CONJUNCT_ADVERB_RE = re.compile(rf"^(?:{_CONJUNCT_ADVERB}\s+)+", re.I)
_EXPLICIT_CLAUSE_SUBJECT_START_RE = re.compile(
    r"^(?:the|a|an|this|that|these|those|my|your|his|her|its|our|their|"
    r"he|she|they|i|we|it|someone|somebody|nobody|everyone|everybody|"
    r"both|all|each|either|neither|\d+)\b",
    re.IGNORECASE,
)
_QUOTE_CONTENT_NP_START_RE = re.compile(rf"^{_QUOTE_CONTENT_NP}\b", re.IGNORECASE)
_TRAILING_CONCESSION_RE = re.compile(
    r",?\s+\b(?P<conj>although|though|even\s+though)\b\s+(?P<tail>.+)$",
    re.IGNORECASE,
)
_TRAILING_COORD_RE = re.compile(
    r"(?:,?\s+\b(?P<conj>while|as|and)\b|,\s*then)\s+(?P<tail>.+)$",
    re.IGNORECASE,
)
_SUBJECT_MODAL_RE = re.compile(
    r"^(?P<modal>will|shall|would|can|could|may|might|must|"
    r"is\s+(?:about|going|set|ready)\s+to|was\s+(?:about|going|set|ready)\s+to|"
    r"begins?\s+to|began\s+to|starts?\s+to|started\s+to|is|was)\b",
    re.IGNORECASE,
)


def _has_explicit_clause_subject(text):
    """True when `text` begins with an explicit subject NP rather than a bare VP."""
    stripped = text.strip()
    if _QUOTED_NAME_REFERENCE.match(stripped):
        return True
    if not stripped:
        return False
    if _EXPLICIT_CLAUSE_SUBJECT_START_RE.match(stripped):
        return True
    first = _CLAUSE_TOKEN_RE.match(stripped)
    if not first:
        return False
    tok = first.group(0)
    if _is_evidence_upper_initial(tok):
        return True
    return _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)


_CLAUSE_VERB_STOP_RE = re.compile(
    rf"^(?:{_STRICT_PLAYBACK_VERB_PAT}|{_INANIMATE_DELIVERY_VERB_PAT}|"
    rf"{_SOURCE_TAG_VERBS}|{_EMBODIED_LIVE_VERBS_PAT})$",
    re.IGNORECASE,
)


def _is_known_subject_head_noun(word, context):
    return (
        _matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
        or _matches_noun_set(word, _HUMAN_ROLE_NOUNS)
        or _matches_noun_set(word, _POLYSEMOUS_SOURCE_NOUNS)
        or _context_labels_noun_as_object(context, word.casefold())
    )


def _extract_clause_subject_np(clause, full_context):
    """Extract the leading grammatical subject NP from a full clause (stopping before its verb)."""
    head_clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", clause.strip(), 1)[0]
    for pattern in (_PLAYBACK_ACTIVE_RE, _INANIMATE_DELIVERY_ACTIVE_RE):
        match = pattern.search(head_clause)
        if match and match.start() > 0:
            head_clause = head_clause[:match.start()].strip()
            break
    if _QUOTED_NAME_REFERENCE.match(head_clause):
        return _extract_governing_np(head_clause, full_context)
    head_clause = _get_source_operand_text(head_clause, full_context)
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    if not raw_tokens:
        return None
    idx = 0
    det = None
    first_cf = raw_tokens[0].casefold()
    if first_cf in _DISPLAYED_DETERMINERS or first_cf == "its":
        det = first_cf
        idx = 1
    words = []
    limit = min(len(raw_tokens), idx + 8)
    for pos in range(idx, limit):
        tok = raw_tokens[pos]
        tok_cf = tok.casefold()
        if not words and det is None and tok_cf in _SUBJECT_PRONOUNS:
            words.append(tok)
            break
        if tok_cf in _NP_POST_MODIFIER_STOPS:
            break
        if words and _CLAUSE_VERB_STOP_RE.match(tok):
            break
        if words and (tok_cf in _DISPLAYED_DETERMINERS
                      or tok_cf in {"its", "it", "her", "him", "them", "me", "us"}):
            if len(words) >= 2 and not _is_known_subject_head_noun(words[-1], full_context):
                words.pop()
            break
        if words and _is_evidence_upper_initial(words[-1]) and not _is_evidence_upper_initial(tok):
            break
        words.append(tok)
        if _is_known_subject_head_noun(tok, full_context):
            next_tok = raw_tokens[pos + 1] if pos + 1 < limit else None
            if next_tok is None:
                break
            next_is_appos_name = (
                _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)
                and _is_evidence_upper_initial(next_tok)
            )
            if (not next_is_appos_name
                    and (bool(_CLAUSE_VERB_STOP_RE.match(next_tok))
                         or not _is_known_subject_head_noun(next_tok, full_context))):
                break
    if not words:
        return None
    return {"det": det, "tokens": tuple(words)}


def _is_inanimate_clause_subject(clause, full_context):
    """True when the grammatical subject of `clause` is an inanimate device or quote NP."""
    stripped = clause.strip()
    if not stripped:
        return False
    if re.match(r"^it\b", stripped, re.IGNORECASE) or _QUOTE_CONTENT_NP_START_RE.match(stripped):
        return True
    return _is_inanimate_governing_np(_extract_clause_subject_np(stripped, full_context), full_context)


def _extract_subject_and_modal(head_clause, full_context):
    """Return `<subject NP>[ <modal>]` from `head_clause` for VP reconstruction."""
    np_info = _extract_clause_subject_np(head_clause, full_context)
    if not np_info or not np_info["tokens"]:
        return None
    parts = ([np_info["det"]] if np_info["det"] else []) + list(np_info["tokens"])
    match = _QUOTED_NAME_REFERENCE.match(head_clause.strip())
    if match:
        subj = match[0]
    else:
        subj = " ".join(parts)
        pattern = r"\s+".join(re.escape(w) for w in parts)
        match = re.match(rf"^{pattern}\b", head_clause.strip(), re.IGNORECASE)
    if not match:
        return subj
    rest = head_clause.strip()[match.end():].lstrip()
    modal = _SUBJECT_MODAL_RE.match(rest)
    if modal:
        return f"{subj} {modal.group('modal')}"
    return subj


_UNRESOLVED_SOURCE_HEADS = frozenset({
    "above", "anybody", "anyone", "anywhere", "audio", "away", "back",
    "behind", "below", "corner", "direction", "elsewhere", "front",
    "gallery", "hall", "inside", "nearby", "nobody", "nowhere",
    "offstage", "origin", "outside", "place", "room", "side",
    "somebody", "someone", "somewhere", "sound", "source", "voice",
    "whichever", "whoever",
})
_UNRESOLVED_SOURCE_MODS = frozenset({
    "another", "any", "distant", "either", "far", "hidden", "offstage",
    "other", "some", "uncertain", "unidentified", "unknown", "unnamed",
    "unseen", "unspecified",
})
_SOURCE_PREP_STOPS = frozenset({
    "about", "above", "across", "after", "against", "along", "around",
    "at", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "by", "for", "from", "in", "inside", "into", "near",
    "next", "of", "off", "on", "onto", "opposite", "outside", "over",
    "past", "through", "to", "toward", "towards", "under", "with",
    "without",
})
_SENTENCE_WITH_DELIM_RE = re.compile(r"([.!?…。！？;\r\n\u2028\u2029]+)")


def _split_evidence_sentences_with_spans(nfc):
    """Split `nfc` into `(start, sentence, is_question)` tuples without splitting dotted titles."""
    # Keep the full operand, including an internal dot, at its original offsets.
    masked = _QUOTED_NAME_OPERAND.sub(lambda m: " " * len(m[0]), nfc)
    masked = _LABEL_CODE_TOKEN_RE.sub(lambda m: m[0].replace(".", " "), masked)
    parts = _SENTENCE_WITH_DELIM_RE.split(masked)
    sentences = []
    buf = ""
    buf_start = None
    cursor = 0
    for i in range(0, len(parts), 2):
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        chunk_start = cursor
        chunk = nfc[cursor:cursor + len(parts[i])]
        cursor += len(chunk) + len(delim)
        if buf_start is None:
            buf_start = chunk_start
        if (delim == "." and i + 2 < len(parts)
                and parts[i + 2].startswith((" ", "\t"))):
            last_tok = _CLAUSE_TOKEN_RE.findall(chunk)
            if last_tok and last_tok[-1].casefold() in DOTTED_TITLE_PREFIXES:
                buf += chunk + delim
                continue
        raw = buf + chunk
        stripped = raw.strip()
        if stripped:
            lead_ws = len(raw) - len(raw.lstrip())
            sentences.append((buf_start + lead_ws, stripped, "?" in delim or "？" in delim))
        buf = ""
        buf_start = None
    if buf.strip():
        lead_ws = len(buf) - len(buf.lstrip())
        sentences.append((buf_start + lead_ws, buf.strip(), False))
    return sentences


def _split_evidence_sentences_with_flags(nfc):
    """Split `nfc` into `(sentence, is_question)` pairs without splitting dotted titles."""
    return [(sent, is_q) for _, sent, is_q in _split_evidence_sentences_with_spans(nfc)]


_UNQUOTED_LABEL_TAIL_STOPS = frozenset({
    "afterward", "afterwards", "again", "alone", "already", "also", "although",
    "always", "and", "anyhow", "anymore", "anyway", "anywhere", "are", "as",
    "away", "because", "beforehand", "but", "can", "could", "did", "do",
    "does", "earlier", "either", "elsewhere", "even", "ever", "everywhere",
    "forever", "furthermore", "had", "has", "have", "hence", "here", "however",
    "if", "indeed", "indoors", "inside", "instead", "is", "just", "later",
    "may", "maybe", "meanwhile", "might", "moreover", "must", "nearby",
    "neither", "never", "nor", "not", "now", "nowadays", "nowhere", "often",
    "once", "only", "or", "otherwise", "outdoors", "outside", "perhaps",
    "seldom", "shall", "should", "since", "so", "somewhere", "soon", "still",
    "than", "that", "then", "there", "therefore", "though", "thus", "today",
    "tomorrow", "tonight", "too", "twice", "unless", "until", "was", "were",
    "when", "where", "whereas", "which", "while", "who", "whom", "whose",
    "will", "would", "yesterday", "yet",
})
# Bare compounds are open vocabulary. End one only at an attested adjunct
# or an adverb with a productive adjective-forming suffix (care-ful-ly).
_NAMING_ADVERB_RE = re.compile(
    rf"{_CONJUNCT_ADVERB}|(?:brief|casual|clear|direct|exact|final|formal|official|"
    r"immediate|independent|local|open|plain|private|prompt|public|quiet|recent|"
    r"slow|swift|temporary|wide)ly|[a-z]+(?:ably|ibly|ately|ently|antly|"
    r"ously|ively|ically|fully|lessly|arily|ionally)"
)
_UNQUOTED_LABEL_NEXT_TOKEN_RE = re.compile(
    rf"[ \t]+(?P<tok>{_LABEL_CODE_TOKEN_RE.pattern}|{_EVIDENCE_WORD_PAT})"
)
_HYPOTHETICAL_LABEL_LEAD_RE = re.compile(
    r"(?:^|,\s*|\b(?:and|but|or)\s+)"
    r"(?:(?:even\s+)?if|unless|whether|in\s+case|suppos(?:e|ing)|"
    r"imagin(?:e|ing)|assum(?:e|ing)|pretend(?:ing)?|hypothetically|"
    r"were(?=\s+(?:the|this|that|a|an|it)\b)|"
    r"should(?=\s+(?:the|this|that|a|an|it)\b))\b"
    r"|\b(?:even\s+)?if\s+(?:the|this|that|a|an|it|[“\"«「『'‘]|\w+\s+(?:is|was|were))\b"
    r"|\b(?:unless|in\s+case|suppose\s+that|supposing\s+that|imagine\s+that|assuming\s+that)\b"
    r"|\b(?:hypothetically|supposedly|allegedly|rumou?red\s+to\s+be)\b"
    r"|(?:\b(?:not|never)|n['’]t)\s+(?:have|had|get|got)\s+(?:(?:the|a|an|this|that)\s+)?$"
    r"|\b(?:no|not|never|neither)\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
_INTENTION_VERB_PAT = (
    r"(?:plan(?:ned|s|ning)?|intend(?:ed|s|ing)?|hop(?:e|es|ed|ing)|"
    r"want(?:ed|s|ing)?|expect(?:ed|s|ing)?|aim(?:ed|s|ing)?|"
    r"propos(?:e|es|ed|ing)|promis(?:e|es|ed|ing)|decid(?:e|es|ed)|wish(?:ed|es|ing)?)"
)
_MODAL_FUTURE_PAT = (
    r"(?:will|shall|would|may|might|can|could|must|should|(?:'ll|’ll)|"
    r"(?:am|is|are|was|were)\s+(?:going|about|set|meant|supposed|scheduled|expected|due)\s+to)"
)
_SCHEDULED_DELIVERY_RE = re.compile(rf"(?:{_MODAL_FUTURE_PAT}|to)\b", re.I)
_NAMING_CLAUSE_BREAK_RE = re.compile(
    r"(?:[,;]|\b(?:but|yet|though|although|while|whereas)\b)",
    re.IGNORECASE,
)
_NAMING_CONTRAST_BREAK_RE = re.compile(
    r"(?:;|\b(?:but|yet|though|although|while|whereas)\b)",
    re.IGNORECASE,
)
_NONCOMPLETION_VERB_PAT = rf"(?:{_INTENTION_VERB_PAT}|fail(?:ed|s|ing)?)"
_INTENT_INFINITIVE_PAT = rf"(?:\s+(?:not|never|{_NAMING_ADVERB_RE.pattern})){{0,3}}\s+to"
_DIRECT_NONASSERTED_CAUSATIVE_RE = re.compile(
    rf"(?:\b{_NONCOMPLETION_VERB_PAT}{_INTENT_INFINITIVE_PAT}|\b{_MODAL_FUTURE_PAT}|\b(?:not|never)|n['’]t)"
    rf"(?:\s+(?:not|never|already|soon|later|eventually|probably|likely|still|also|now|then|"
    rf"officially|formally|have|had))*\s+{_CAUSATIVE_VERB_PAT}\s*$", re.I,
)
_COORD_NONASSERTED_CAUSATIVE_RE = re.compile(
    rf"(?:\b{_INTENTION_VERB_PAT}{_INTENT_INFINITIVE_PAT}\b.*\b(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?(?:to\s+)?(?:have|get)"
    rf"|\b{_MODAL_FUTURE_PAT}\b.*\b(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?(?:have|get))"
    r"\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
_COMMA_COORD_INFINITIVE_CAUSATIVE_RE = re.compile(
    rf"\b{_INTENTION_VERB_PAT}{_INTENT_INFINITIVE_PAT}\b[^;]*,\s*(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?to\s+(?:have|get)"
    r"\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
# Only a paired, prepositional aside between the governor and its infinitive
# is transparent. A finite conjunct can assert a separate completed event.
_NAMING_INTENT_ASIDE_RE = re.compile(
    rf"\b({_INTENTION_VERB_PAT}),\s*(?:(?:even )?(?:after|before|despite|during|with|without) "
    rf"(?:{_EVIDENCE_WORD_PAT} ){{0,4}}{_EVIDENCE_WORD_PAT}),\s*(?=to\b)", re.I,
)
_INTENDED_WAIT_RE = re.compile(
    rf"(?:\b{_NONCOMPLETION_VERB_PAT}{_INTENT_INFINITIVE_PAT}|\b{_MODAL_FUTURE_PAT}|\bnever|\bnot|n['’]t)\s+wait\s+until\s+"
    rf"(?:(?!(?:and|or|but|after|before|then)\b){_EVIDENCE_WORD_PAT}\s+)+{_CAUSATIVE_VERB_PAT}\s*$",
    re.I,
)
_SAFE_RETRACTION_TAIL_RE = re.compile(
    r"^(?:(?:by\s+(?:anyone|anybody)|at\s+all|any\s*more|now|today|here|locally|"
    r"nowadays|officially|formally|either)(?:\s+|$))*$",
    re.IGNORECASE,
)


def _is_unquoted_label_tail_stop(tok, text=None, pos=None):
    """True when `tok` starts a sentence adjunct or predicate rather than a label word."""
    word = tok.casefold()
    if (word in _UNQUOTED_LABEL_TAIL_STOPS
            or _CLAUSE_VERB_STOP_RE.fullmatch(word)
            or (word in _SOURCE_PREP_STOPS and word != "of")):
        return True
    if not _NAMING_ADVERB_RE.fullmatch(tok):
        return False
    if text is None or pos is None:
        return True
    nxt = _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, pos)
    if not nxt:
        return True
    after = nxt["tok"]
    after_word = after.casefold()
    return bool(
        after_word in _UNQUOTED_LABEL_TAIL_STOPS
        or _CLAUSE_VERB_STOP_RE.fullmatch(after_word)
        or after_word in _SOURCE_PREP_STOPS
        or _NAMING_ADVERB_RE.fullmatch(after)
    )


def _has_nonasserted_naming_lead(lead):
    """True when a modal or intention directly governs the local naming predicate."""
    lead = _NAMING_INTENT_ASIDE_RE.sub(r"\1 ", lead)
    local = _NAMING_CLAUSE_BREAK_RE.split(lead)[-1]
    if (_DIRECT_NONASSERTED_CAUSATIVE_RE.search(local) or _COORD_NONASSERTED_CAUSATIVE_RE.search(local)
            or _INTENDED_WAIT_RE.search(local)):
        return True
    contrast_local = _NAMING_CONTRAST_BREAK_RE.split(lead)[-1]
    return bool(_COMMA_COORD_INFINITIVE_CAUSATIVE_RE.search(contrast_local))


def _is_hypothetical_or_nonasserted_label(sentence, match_start):
    """True when a label/naming clause is conditional, hypothetical, epistemic, or negated."""
    lead = _QUOTED_NAME_OPERAND.sub("“”", sentence[:match_start])
    if not lead.strip():
        return False
    return bool(
        _has_epistemic_uncertainty(lead)
        or _HYPOTHETICAL_LABEL_LEAD_RE.search(lead)
        or _has_nonasserted_naming_lead(lead)
    )


def _get_device_label_operand(match):
    """Read the whole operand independently of the name being looked up."""
    text = match.string
    start = match.start("term")
    if start and text[start - 1] == "“":
        quoted = _QUOTED_NAME_OPERAND.match(text, start - 1)
        if not quoted:
            return (), start
        return tuple(quoted[1].casefold().split()), quoted.end()
    if start and (text[start - 1] in QUOTE_MARKS or text[start - 1] in _SINGLE_QUOTE_OPEN_CLOSE):
        return (), start
    words = [match["term"].casefold()]
    end = match.end("term")
    while nxt := _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, end):
        if _is_unquoted_label_tail_stop(nxt["tok"], text, nxt.end()):
            break
        words.append(nxt["tok"].casefold())
        if len(words) > 5:
            return (), start
        end = nxt.end()
    return tuple(words), end


_SOURCE_PREP_BOUNDARY_RE = re.compile(r"\b(?:" + "|".join(sorted(_SOURCE_PREP_STOPS)) + r")\b", re.I)
_DEVICE_OWNER_MODIFIERS_RE = re.compile(
    rf"\b(?P<det>the|an?|this|that|another|some|one)\s+(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})$",
    re.I,
)
_DEVICE_IDENTITY_INTENSIFIERS = frozenset({"very", "same", "exact"})
_DEVICE_OWNER_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
_HUMAN_AGENT_SUBJECT_WORDS = frozenset({
    "i", "you", "he", "she", "we", "they", "crew", "team", "staff", "group",
    "board", "committee", "family", "people", "everyone", "everybody",
    "someone", "somebody", "anyone", "anybody",
})
_CAUSATIVE_DEVICE_OBJ_RE = re.compile(
    rf"\b(?P<verb>{_CAUSATIVE_VERB_PAT})\s+(?:(?:the|an?|this|that|another|some|one)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<kind>{_EVIDENCE_WORD_PAT})\s+{_DEVICE_NAMING_VERB_PAT}\b",
    re.I,
)
_DEVICE_NAME_RETRACTION_RE = re.compile(
    rf"^(?:(?:the|this|that|an?|another|some|one)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<owner>{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:(?:is|was)\s+no\s+longer\s+(?:known\s+by\s+that\s+name(?P<known_tail>.*)|"
    rf"(?P<naming>{_DEVICE_NAMING_VERB_PAT})\s+“?(?P<term>{_LABEL_TERM_START_PAT}))"
    rf"|no\s+longer\s+(?:uses|answers\s+to|goes\s+by)\s+that\s+name(?P<known_tail2>.*))",
    re.I,
)
_OLD_DESIGNATION_REMOVAL_RE = re.compile(
    r"^(?:the\s+)?(?:old|previous|earlier|former|original|prior)\s+"
    r"(?P<slot>name|nickname|label|call\s*sign|title|tag|code|mark|inscription|stamp|designation)"
    r"(?:\s+(?P<on_surface>on\s+.+?))?\s+"
    r"(?:is|was|has\s+been)\s+"
    r"(?:removed|retired|erased|deleted|cleared|dropped|replaced|overwritten|"
    r"revoked|withdrawn|discontinued|scraped\s+off|painted\s+over|stripped\s+off|"
    r"obliterated|wiped\s+off)"
    r"(?:\s+(?:now|today|already|completely|entirely|permanently))?$",
    re.I,
)


def _get_device_owner(text, start, word, offset, owners, antecedent):
    """Resolve this noun phrase to an introduced device, or give it its own location."""
    head = _canonical_role_stem(_strip_possessive(word) or word, _MEDIA_DEVICE_ANCHORS)
    if not head:
        return None
    phrase = _DEVICE_OWNER_MODIFIERS_RE.search(text[:start])
    det = phrase["det"].casefold() if phrase else ""
    words = phrase["mods"].casefold().split() if phrase else []
    if _NP_BOUNDARY_WORDS.intersection(words) - _DEVICE_IDENTITY_INTENSIFIERS:
        words = []
    mods = tuple(w for w in words if w not in _DEVICE_IDENTITY_INTENSIFIERS)
    introduced = (head, mods, offset + start)
    if det in {"one", "a", "an", "some", "another"}:
        return introduced

    previous, uncertain = antecedent
    if (previous and not uncertain and previous[0] == head
            and (det in {"this", "that"} or "same" in words)
            and (not mods or previous[1] == mods)):
        return previous
    matches = [owner for owner in owners if owner[0] == head and (not mods or owner[1] == mods)]
    if len(matches) == 1:
        return matches[0]
    if len(mods) == 1 and mods[0] in _DEVICE_OWNER_ORDINALS:
        same_head = [owner for owner in owners if owner[0] == head]
        idx = _DEVICE_OWNER_ORDINALS[mods[0]]
        if 0 <= idx < len(same_head):
            return same_head[idx]
    # Even when identity is unclear, this occurrence denotes a device. It can
    # establish a label, but it cannot retire a binding on another occurrence.
    return introduced


def _is_noncompeting_human_subject(subject):
    if not subject or not subject["tokens"]:
        return False
    tokens = subject["tokens"]
    last = tokens[-1]
    last_cf = last.casefold()
    if last_cf in _HUMAN_AGENT_SUBJECT_WORDS or _matches_noun_set(last, _HUMAN_ROLE_NOUNS):
        return True
    return len(tokens) == 1 and not subject["det"] and _is_evidence_upper_initial(last)


def _get_device_antecedent(statement, offset, owners, preceding):
    """Resolve a device subject. A direct object can compete with another antecedent."""
    if _DEVICE_SCENE_STATE_RE.fullmatch(statement) or _DEVICE_CURRENT_DAY_RE.fullmatch(statement):
        return preceding
    # The general subject parser can read sentence-initial "One" or "Another"
    # as a proper name. Normalize the determiner for parsing only, then resolve
    # the noun against its original determiner and source position.
    subject_text = re.sub(r"^(?:one|another|some)\s+", "the ", statement, flags=re.I)
    subject = _extract_clause_subject_np(subject_text, "")
    if subject:
        for tok in subject["tokens"]:
            owner = _get_device_owner(statement, statement.find(tok), tok, offset, owners, preceding)
            if owner:
                return owner, False
    causative_owners = []
    for cm in _CAUSATIVE_DEVICE_OBJ_RE.finditer(statement):
        owner = _get_device_owner(statement, cm.start("kind"), cm["kind"], offset, owners, preceding)
        if owner and owner not in causative_owners:
            causative_owners.append(owner)
    if len(causative_owners) == 1:
        return causative_owners[0], not _is_noncompeting_human_subject(subject)
    # An oblique phrase or purpose infinitive does not introduce the
    # subject of the following naming clause.
    matrix = _SOURCE_PREP_BOUNDARY_RE.split(statement, 1)[0].rstrip()
    obj = re.search(r"\s+(?:the|an?|this|that|another)\s+(\w+)$", matrix, re.I)
    return (_get_device_owner(matrix, obj.start(1), obj[1], offset, owners, preceding) if obj else None), True


_DEVICE_SLOT_BY_VERB = {
    "nicknamed": "nickname", "titled": "title", "labelled": "label", "labeled": "label",
    "stamped": "stamp", "inscribed": "inscription", "marked": "mark", "tagged": "tag",
}
_DEVICE_MARK_SLOTS = frozenset({"mark", "label", "stamp", "inscription", "tag"})
_DEVICE_NAME_FAMILY_SLOTS = frozenset({"name", "registeredname", "officialname", "formalname"})


def _get_naming_slot(verb=None, noun=None, mod=None):
    if verb:
        return _DEVICE_SLOT_BY_VERB.get(verb.casefold(), "name")
    if noun:
        norm = re.sub(r"\s+", "", noun.casefold())
        if norm == "name" and mod and mod.casefold() in {"official", "registered", "formal"}:
            return f"{mod.casefold()}name"
        return norm
    return "name"


def _slot_matches_removal(binding_slot, rem_slot):
    if binding_slot == rem_slot or rem_slot == "designation":
        return True
    if rem_slot == "name":
        return binding_slot in _DEVICE_NAME_FAMILY_SLOTS
    if rem_slot == "mark":
        return binding_slot in _DEVICE_MARK_SLOTS
    return False


_SURFACE_NON_HEAD_WORDS = (
    _UNQUOTED_LABEL_TAIL_STOPS
    | _SOURCE_PREP_STOPS
    | frozenset({
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mondays", "tuesdays", "wednesdays", "thursdays", "fridays", "saturdays", "sundays",
        "day", "days", "night", "nights", "morning", "afternoon", "evening",
        "week", "weeks", "weekend", "month", "year", "shift", "shifts",
        "drill", "drills", "inspection", "rehearsal", "audit", "exercise", "test",
        "duty", "watch", "air", "time", "record", "paper", "file", "list",
        "manual", "log", "logbook", "registry", "schedule", "roster", "notice",
        "same", "original", "other", "different", "separate", "additional",
    })
)
_DEVICE_SURFACE_LEAD_RE = re.compile(r"^on\s+(?P<det>the|its|an?|another|that|this)\s+", re.I)
_SURFACE_WORD_RE = re.compile(rf"(?P<tok>{_EVIDENCE_WORD_PAT})")


def _resolve_mark_surface(det, mods, head, prior, position, *, owner_head=None):
    head_cf = head.casefold()
    if (head_cf in _SURFACE_NON_HEAD_WORDS
            or (owner_head and head_cf == owner_head)
            or _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS)):
        return None
    det_cf = det.casefold()
    mods_cf = [m.casefold() for m in mods]
    descriptor = tuple(m for m in mods_cf if m not in {"same", "original"})
    introduced = (head_cf, descriptor, position)
    if det_cf in {"a", "an", "another"} or {"different", "separate", "additional", "other"}.intersection(mods_cf):
        return introduced
    matches = [sf for sf in prior if sf[0] == head_cf and (not descriptor or sf[1] == descriptor)]
    if matches:
        if "original" in mods_cf:
            return matches[0]
        if len(set(matches)) == 1 or "same" in mods_cf or det_cf in {"this", "that"}:
            return matches[-1]
    return introduced


def _extract_leading_surface(tail, prior, position, *, owner_head=None):
    """Parse a leading `on <det> <surface NP>` phrase and return `(surface, rest)`."""
    lead = _DEVICE_SURFACE_LEAD_RE.match(tail)
    if not lead:
        return None, tail
    pos = lead.end()
    words = []
    while len(words) < 3:
        m = _SURFACE_WORD_RE.match(tail, pos)
        if not m:
            break
        tok = m["tok"]
        if words and _is_unquoted_label_tail_stop(tok, tail, m.end()):
            break
        if not words and (tok.casefold() in _UNQUOTED_LABEL_TAIL_STOPS
                          or tok.casefold() in _SOURCE_PREP_STOPS
                          or _CLAUSE_VERB_STOP_RE.fullmatch(tok)):
            break
        words.append(tok)
        pos = m.end()
        if pos < len(tail) and tail[pos] in " \t":
            while pos < len(tail) and tail[pos] in " \t":
                pos += 1
        else:
            break
    if not words:
        return None, tail
    surface = _resolve_mark_surface(
        lead["det"], words[:-1], words[-1], prior, position, owner_head=owner_head,
    )
    if surface is None:
        return None, tail
    return surface, tail[pos:].strip()


_WEEKDAY_PAT = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_DEVICE_SCENE_STATE_RE = re.compile(
    rf"^(?:the|this|our) (?P<event>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT})??) "
    r"(?:(?P<active>is (?:in progress|underway|under way|active|ongoing|happening(?: now)?|"
    r"still (?:going(?: on)?|underway|in progress))|has (?:started|begun))|"
    r"is (?:over|finished|done|ended|complete|completed|closed|"
    r"(?:not|no longer) (?:in progress|underway|under way|active|ongoing))|"
    r"has (?:ended|finished|concluded|closed|(?:not|never) (?:started|begun))|"
    r"hasn['’]t (?:started|begun)|"
    r"(?:ended|finished|concluded)(?: (?:at \w+|(?:an?|one|two|three|several) (?:hours?|minutes?|days?) ago))?)$",
    re.I,
)
_DEVICE_CURRENT_DAY_RE = re.compile(
    rf"^(?:it is|today is|it['’]s|now it is)\s+(?P<day>{_WEEKDAY_PAT})(?:\s+(?:now|today))?$",
    re.I,
)
_DEVICE_DURING_RE = re.compile(
    r"^(?:(?P<only>only)\s+)?during\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?"
    r"(?P<event>[\w-]+(?: [\w-]+)?)(?:\s+(?P<post_only>only))?$",
    re.I,
)
_DEVICE_FOR_ONLY_RE = re.compile(
    r"^(?:only\s+for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<e1>[\w-]+(?: [\w-]+)?)|"
    r"for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<e2>[\w-]+(?: [\w-]+)?)\s+only)$",
    re.I,
)
_DEVICE_UNTIL_RE = re.compile(
    r"^until\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<event>[\w-]+(?: [\w-]+)?)\s+"
    r"(?:ends|is over|finishes|concludes)$",
    re.I,
)
_DEVICE_WEEKDAY_SCOPE_RE = re.compile(
    rf"^(?:(?P<only>only)\s+)?on\s+(?P<day>{_WEEKDAY_PAT})s?(?:\s+(?P<post_only>only))?$",
    re.I,
)
_DEVICE_FRONTED_SCOPE_RE = re.compile(
    rf"^(?P<scope>(?:only\s+)?during\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??"
    rf"|(?:only\s+)?on\s+{_WEEKDAY_PAT}s?(?:\s+only)?"
    rf"|only\s+for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??"
    rf"|for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??\s+only"
    rf"|until\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??\s+(?:ends|is over|finishes|concludes))"
    r"(?:,\s*|\s+(?=(?:the|this|that|one|an?|it|its|was|were|is|are)\b))",
    re.I,
)
_DEVICE_GLOBAL_TAIL_RE = re.compile(
    r"^,?\s*(?:(?:everywhere|here|locally|now|currently|today|officially|formally|publicly|"
    r"independently|openly|widely|promptly|immediately|finally|eventually|at last|already|"
    r"permanently|for good|henceforth|hereafter|going forward|from now on|"
    r"effective (?:immediately|now|today)|as of (?:now|today)|"
    r"by (?:anyone|anybody|everyone|everybody)|in the registry)"
    r"(?:,\s*|\s+|$))*$",
    re.I,
)
_DEVICE_OVERWRITE_TAIL_RE = re.compile(
    r"^,?\s*(?:in place of|instead of|replacing)\s+(?:the\s+)?"
    r"(?:old|previous|earlier|former|original|prior)\s+"
    r"(?P<slot>name|nickname|label|call\s*sign|title|tag|code|mark|inscription|stamp|designation)$",
    re.I,
)


def _lookup_scene_event(event, scene):
    key = event.casefold()
    if key in scene:
        return scene[key]
    return scene.get(key.removesuffix("s"))


def _get_device_naming_scope(lead, tail, scene, *, replaces=False, is_present_state=False):
    """Return True for an applicable change, False for an expired one, None if ungrounded."""
    ungrounded = False
    for qualifier in (lead.strip(), tail.strip()):
        if not qualifier:
            continue
        if scope := _DEVICE_DURING_RE.fullmatch(qualifier):
            restricts = bool(scope["only"] or scope["post_only"] or replaces or is_present_state)
            if not restricts:
                # Bare "during <event>" on a past naming event records when naming happened.
                continue
            applicable = _lookup_scene_event(scope["event"], scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_FOR_ONLY_RE.fullmatch(qualifier):
            event = scope["e1"] or scope["e2"]
            applicable = _lookup_scene_event(event, scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_UNTIL_RE.fullmatch(qualifier):
            applicable = _lookup_scene_event(scope["event"], scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_WEEKDAY_SCOPE_RE.fullmatch(qualifier):
            restricts = bool(scope["only"] or scope["post_only"] or replaces or is_present_state)
            if not restricts:
                continue
            current_day = scene.get("__day__")
            if current_day is None:
                ungrounded = True
            elif current_day != scope["day"].casefold():
                return False
        elif not _DEVICE_GLOBAL_TAIL_RE.fullmatch(qualifier):
            ungrounded = True
    return None if ungrounded else True


def _get_device_namings(sent, start, in_quotes, preceding, owners, surfaces, scene, last_naming, fronted):
    events = {}
    clause_start = fronted.end() if fronted else 0
    causatives = {m.start("kind"): m for m in _CAUSATIVE_DEVICE_OBJ_RE.finditer(sent)}
    for pattern in (_LOCAL_POSSESSIVE_LABELED_OBJECT_RE, _LOCAL_DEICTIC_LABELED_OBJECT_RE,
                    _LOCAL_COPULAR_LABELED_OBJECT_RE, _LOCAL_ACTIVE_USAGE_RE, _LOCAL_LABELED_OBJECT_RE):
        for match in pattern.finditer(sent):
            usage = pattern is _LOCAL_ACTIVE_USAGE_RE
            # A possessive surface and its head share one label operand.
            if match.start("term") in events or (usage and match.start() != clause_start):
                continue
            pred = match.start()
            uncertain = False
            groups = match.groupdict()
            if pattern is _LOCAL_DEICTIC_LABELED_OBJECT_RE or (usage and match["kind"].casefold() == "it"):
                owner, uncertain = preceding
            else:
                field = "kind" if match["kind"] else "kind2"
                pred = match.start(field)
                owner = _get_device_owner(sent, pred, match[field], start, owners, preceding)
            # Both object forms use the same governor, including a modified noun phrase.
            obj_pos = match.start("causative_obj") if groups.get("causative_obj") else pred
            causative = causatives.get(obj_pos)
            check_pos = causative.end("verb") + 1 if causative else match.start()
            if (not owner or in_quotes(start + pred)
                    or _is_hypothetical_or_nonasserted_label(sent, check_pos)
                    or match["term"].casefold() in {"after", "for"}):
                continue
            label, end = _get_device_label_operand(match)
            if not label:
                continue
            noun = groups.get("slot") or groups.get("slot2")
            mod = groups.get("mod") or groups.get("mod2") or ""
            naming_verb = groups.get("naming") or groups.get("naming2") or groups.get("naming3")
            slot = "usage" if usage else _get_naming_slot(verb=naming_verb, noun=noun, mod=mod)
            now = groups.get("now") or groups.get("now2") or groups.get("now3") or ""
            aux = groups.get("aux") or groups.get("aux2") or groups.get("aux3") or ""
            replaces = now.casefold() == "now" or mod.casefold() in {"new", "only", "sole"}
            is_present_state = aux.casefold() in {"is", "are"}
            tail = sent[max(end, match.end()):].strip()
            if causative and re.match(r"^,?\s*(?:if|unless|provided that|on condition that)\b", tail, re.I):
                continue
            surface = None
            if usage:
                caller = groups["caller"]
                if caller:
                    surface = re.sub(r"^(?:the|this|that)\s+(?:(?:very\s+)?same\s+)?", "", caller.casefold())
                    if surface == "they" and last_naming and last_naming[0][:2] == (owner, "usage"):
                        surface = last_naming[0][2]
                    elif re.match(r"^(?:a|an|another) ", surface):
                        surface = (surface, start + pred)
                replaces = (groups["use"] or "").casefold().startswith("now ")
            elif groups.get("surf"):
                surf_words = groups["surf"].split()
                surface = _resolve_mark_surface(
                    "its", surf_words[:-1], surf_words[-1], surfaces.get(owner, ()), start + pred,
                    owner_head=owner[0],
                )
                if surface is None:
                    continue
            elif slot in _DEVICE_MARK_SLOTS:
                surface, tail = _extract_leading_surface(
                    tail, surfaces.get(owner, ()), start + pred, owner_head=owner[0],
                )
            overwrites_slot = None
            if overwrite := _DEVICE_OVERWRITE_TAIL_RE.fullmatch(tail):
                overwrites_slot = _get_naming_slot(noun=overwrite["slot"])
                tail = ""
            # Check both sides of the asserted change. The device noun itself
            # may follow a temporal adjunct without an intervening comma.
            prefix = sent[:match.start()]
            if fronted:
                lead = fronted["scope"]
            else:
                # Only the owner phrase is consumed by the naming assertion.
                # A remaining adjunct, even without a comma, needs local evidence.
                owner_phrase = _DEVICE_OWNER_MODIFIERS_RE.search(prefix)
                lead = prefix[:owner_phrase.start()] if owner_phrase else prefix
                lead = lead.strip().rstrip(",")
            cessation = usage and (not caller or groups["use"].casefold().startswith(("no longer", "stopped")))
            if cessation and _SAFE_RETRACTION_TAIL_RE.fullmatch(tail):
                tail = ""
            scope = _get_device_naming_scope(
                lead, tail, scene, replaces=replaces, is_present_state=is_present_state or usage,
            )
            if scope is False or (cessation and (uncertain or scope is not True)):
                continue
            action = "replace" if replaces and scope is True else "add"
            events[match.start("term")] = (match.start(), (owner, slot, surface), label, uncertain,
                                           "retract" if cessation else action, overwrites_slot)
    return sorted(events.values(), key=lambda event: event[0])


def _matches_named_evidence(match, name_at, *, check_lower_tail=False):
    text = match.string
    start = match.start("term")
    found = name_at.match(text, start)
    if not found:
        return False
    # A quoted label has an exact end. Its first word cannot establish
    # that a person sharing that word is the device.
    opener = text[start - 1] if start else ""
    if opener in QUOTE_MARKS or opener in _SINGLE_QUOTE_OPEN_CLOSE:
        tail = text[found.end():].lstrip()
        if opener in _SINGLE_QUOTE_OPEN_CLOSE:
            return tail.startswith(_SINGLE_QUOTE_OPEN_CLOSE[opener])
        return any(tail.startswith(close) for mark, close in _DOUBLE_QUOTE_PAIRS if mark == opener)
    # An unquoted label also extends across trailing name/number tokens
    # (`nicknamed Enid Vale`, `nicknamed Enid 3`, `labeled section 3`).
    nxt = _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, found.end())
    if nxt:
        tok = nxt.group("tok")
        if tok[0].isdigit() or _is_evidence_upper_initial(tok):
            return False
        if check_lower_tail and all(_is_evidence_lower_word(w) or w[0].isdigit()
                                    for w in found.group(0).split()):
            if not _is_unquoted_label_tail_stop(tok, text, nxt.end()):
                return False
    return True


def _has_named_inanimate_evidence(nfc, term_tokens, *, _quote_spans=None, include_uncertain=False):
    """True when `nfc` contains explicit inanimate/label/object evidence for `term_tokens`."""
    name = r"\s+".join(re.escape(word) for word in term_tokens)
    name_at = re.compile(rf"{name}(?![\w'-])", re.IGNORECASE)

    if _quote_spans is None:
        scan_text, quote_spans = _project_quote_evidence(_split_nested_quote_segments(nfc))
    else:
        scan_text, quote_spans = nfc, _quote_spans

    def in_quotes(abs_pos):
        return any(qs <= abs_pos < qe for qs, qe in quote_spans)

    target = tuple(word.casefold() for word in term_tokens)
    # “That name” refers to the preceding naming event. A different device
    # or a different property cannot retire the asserted binding.
    active = {}  # (device, designation class, surface or caller) -> certain
    last_naming = None

    def retire(owner, slot, location, *, all_locations=False, old=False):
        for binding in tuple(active):
            matches_slot = _slot_matches_removal(binding[1], slot) if old else binding[1] == slot
            if binding[0] == owner and matches_slot and (all_locations or binding[2] == location):
                del active[binding]

    preceding = (None, False)
    owners = []
    surfaces = {}

    def record_owner(owner):
        if owner and owner not in owners:
            owners.append(owner)

    sentences = _split_evidence_sentences_with_spans(scan_text)
    scene = {}
    current_days = set()
    for start, statement, question in sentences:
        if question or in_quotes(start):
            continue
        if state := _DEVICE_SCENE_STATE_RE.fullmatch(statement):
            scene[state["event"].casefold()] = bool(state["active"])
        elif day_match := _DEVICE_CURRENT_DAY_RE.fullmatch(statement):
            current_days.add(day_match["day"].casefold())
    if len(current_days) == 1:
        scene["__day__"] = next(iter(current_days))

    for sent_start, sent, is_q in sentences:
        namings = []
        revoked = None
        removed_old = None
        if not is_q:
            fronted = _DEVICE_FRONTED_SCOPE_RE.match(sent)
            offset = fronted.end() if fronted else 0
            statement = sent[offset:]
            namings = _get_device_namings(
                sent, sent_start, in_quotes, preceding, owners, surfaces, scene, last_naming, fronted)
            for _, binding, label, uncertain, action, overwrites_slot in namings:
                owner, slot, surface = binding
                if surface is not None and slot in _DEVICE_MARK_SLOTS and not uncertain:
                    surfaces.setdefault(owner, []).append(surface)
                last_naming = None if uncertain or action == "retract" else (binding, label, action)
                if action == "retract":
                    if label == target:
                        retire(owner, slot, surface, all_locations=surface is None)
                elif label == target:
                    active[binding] = not uncertain or active.get(binding, False)
                elif action == "replace" and not uncertain:
                    active.pop(binding, None)
                    if overwrites_slot:
                        retire(owner, overwrites_slot, surface, old=True)
            applicable = not fronted or _get_device_naming_scope(
                fronted["scope"], "", scene, is_present_state=True) is True
            revoked = _DEVICE_NAME_RETRACTION_RE.match(statement) if applicable else None
            if revoked and not in_quotes(sent_start + offset):
                if revoked["owner"].casefold() == "it":
                    owner, uncertain = preceding
                else:
                    owner = _get_device_owner(statement, revoked.start("owner"), revoked["owner"],
                                              sent_start + offset, owners, preceding)
                    uncertain = False
                if not uncertain and owner:
                    if revoked["term"]:
                        label, end = _get_device_label_operand(revoked)
                        rem_tail = statement[end:].strip()
                        slot = _get_naming_slot(verb=revoked["naming"])
                        revoked_surface = None
                        if slot in _DEVICE_MARK_SLOTS:
                            revoked_surface, rem_tail = _extract_leading_surface(
                                rem_tail, surfaces.get(owner, ()), sent_start, owner_head=owner[0],
                            )
                        if label == target and _SAFE_RETRACTION_TAIL_RE.fullmatch(rem_tail):
                            retire(owner, slot, revoked_surface, all_locations=revoked_surface is None)
                    else:
                        known_tail = (revoked["known_tail"] or revoked["known_tail2"] or "").strip()
                        if last_naming and _SAFE_RETRACTION_TAIL_RE.fullmatch(known_tail):
                            binding, label, _ = last_naming
                            if binding[0] == owner and label == target:
                                active.pop(binding, None)
            removed_old = _OLD_DESIGNATION_REMOVAL_RE.fullmatch(statement) if applicable else None
            if (removed_old and not in_quotes(sent_start)
                    and last_naming and last_naming[2] == "replace" and last_naming[1] != target
                    and preceding == (last_naming[0][0], False)):
                rep_owner, rep_slot, rep_surface = last_naming[0]
                rem_slot = _get_naming_slot(noun=removed_old["slot"])
                rem_surface = None
                valid_surface = True
                if removed_old["on_surface"]:
                    rem_surface, rem_rest = _extract_leading_surface(
                        removed_old["on_surface"], surfaces.get(rep_owner, ()), sent_start,
                        owner_head=rep_owner[0],
                    )
                    valid_surface = rem_surface is not None and not rem_rest
                elif rem_slot in _DEVICE_MARK_SLOTS and rep_surface is not None:
                    rem_surface = rep_surface
                if valid_surface:
                    if rem_slot == "name" and rep_slot in _DEVICE_NAME_FAMILY_SLOTS:
                        rem_slot = rep_slot
                    retire(rep_owner, rem_slot, rem_surface, old=True)
            for match in _LOCAL_GLOSSED_OBJECT_RE.finditer(sent):
                if (not in_quotes(sent_start + match.start("gloss"))
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _matches_noun_set(match.group("gloss"), _MEDIA_DEVICE_ANCHORS)
                        and _matches_named_evidence(match, name_at)):
                    return True
            for match in _LOCAL_META_WORD_RE.finditer(sent):
                if (not in_quotes(sent_start + match.start())
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _matches_named_evidence(match, name_at, check_lower_tail=True)):
                    return True
            for pattern in (_LOCAL_PASSIVE_BE_SURFACE_RE, _LOCAL_HEAD_INSCRIBED_SURFACE_RE,
                            _LOCAL_INSCRIBED_OBJECT_RE):
                for match in pattern.finditer(sent):
                    term = match.group("term")
                    if (not in_quotes(sent_start + match.start())
                            and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                            and _is_evidence_lower_word(term)
                            and _matches_named_evidence(match, name_at)):
                        return True
            for match in _LOCAL_DET_NON_ASCII_RE.finditer(sent):
                term = match.group("term")
                if (not in_quotes(sent_start + match.start())
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _is_evidence_lower_word(term) and _has_non_ascii_letter(term)
                        and not _matches_noun_set(term, _POLYSEMOUS_SOURCE_NOUNS)
                        and _matches_named_evidence(match, name_at)):
                    return True
        if is_q:
            preceding = (None, False)
            last_naming = None
        else:
            if namings and (namings[-1][1][1] == "usage"
                            or _LOCAL_DEICTIC_LABELED_OBJECT_RE.match(sent, namings[-1][0])
                            or _LOCAL_COPULAR_LABELED_OBJECT_RE.match(sent, namings[-1][0])):
                _, binding, _, uncertain, _, _ = namings[-1]
                preceding = (binding[0], uncertain)
            elif not (removed_old or (revoked and revoked["owner"].casefold() == "it")):
                masked = _QUOTED_NAME_OPERAND.sub(lambda m: " " * len(m[0]), statement)
                preceding = _get_device_antecedent(masked, sent_start + offset, owners, preceding)
            if last_naming and preceding != (last_naming[0][0], False):
                last_naming = None
            record_owner(preceding[0])
            for _, binding, _, _, _, _ in namings:
                record_owner(binding[0])
    return bool(active) if include_uncertain else any(active.values())


def _extract_postposed_appositive_np(comma_rest, full_context):
    """Return the appositive NP after `Name, ` when `comma_rest` starts with a pure NP appositive."""
    appos_seg = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", comma_rest.strip(), 1)[0].strip()
    if not appos_seg:
        return None
    if not re.match(r"^(?:the|a|an|this|that|our|my|his|her|their)\b", appos_seg, re.I):
        return None
    if (_is_pure_listener_clause(appos_seg, full_context)
            or _LIVE_SPEECH_OR_OVERRIDE_RE.search(appos_seg)):
        return None
    appos_np = _extract_governing_np(appos_seg, full_context)
    if not appos_np or not appos_np["tokens"]:
        return None
    if any(tok.casefold() in _DISPLAYED_DETERMINERS
           or tok.casefold() in _NON_SUBJECT_TAG_WORDS
           or _CLAUSE_VERB_STOP_RE.match(tok)
           for tok in appos_np["tokens"]):
        return None
    np_words = ([appos_np["det"]] if appos_np["det"] else []) + list(appos_np["tokens"])
    np_pat = r"\s+".join(re.escape(w) for w in np_words)
    matched = re.match(rf"^{np_pat}\b", appos_seg, re.I)
    if not matched:
        return None
    tail = appos_seg[matched.end():].strip()
    if tail:
        first_tail = _CLAUSE_TOKEN_RE.match(tail)
        if not first_tail or first_tail.group(0).casefold() not in _SOURCE_PREP_STOPS:
            return None
        if _CLAUSE_VERB_STOP_RE.search(tail) or _LISTENER_TAIL_FORBIDDEN_RE.search(tail):
            return None
    return appos_np


def _classify_explicit_quote_source_arg(source_phrase, full_context):
    """Classify the explicit `<source>` argument of an upcoming-quote origin/surface clause."""
    # Strip trailing negated contrast (`, not the display`) so only the affirmed source stays.
    affirmed = re.split(r",\s*not\b", source_phrase.strip(), maxsplit=1, flags=re.I)[0].strip()
    clause_body = re.split(r"[.;:!?()\[\]—–\r\n\u2028\u2029]", affirmed, 1)[0].strip()
    head_clause = clause_body.split(",", 1)[0].strip()
    if not head_clause:
        return {"kind": "unresolved"}
    if re.match(r"^(?:either|neither|both)\b", head_clause, re.I):
        return {"kind": "unresolved"}
    if re.search(r"\bor\b", head_clause, re.I):
        return {"kind": "unresolved"}
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    before_prep = []
    for tok in raw_tokens:
        if tok.casefold() in _SOURCE_PREP_STOPS:
            break
        before_prep.append(tok)
    if any(tok.casefold() == "and" for tok in before_prep):
        return {"kind": "unresolved"}

    np_info = _extract_governing_np(head_clause, full_context)
    if not np_info or not np_info["tokens"]:
        return {"kind": "unresolved"}
    toks = np_info["tokens"]

    # Check postposed appositive (`Ari, the docent` / `Ari, the display` / `Ari, the intercom`)
    # before falling back to bare-name disambiguation.
    if "," in clause_body and _is_valid_proper_name_words(list(toks)):
        comma_rest = clause_body.split(",", 1)[1]
        appos_np = _extract_postposed_appositive_np(comma_rest, full_context)
        if appos_np is not None:
            if _is_inanimate_governing_np(appos_np, full_context):
                return {"kind": "media", "np": np_info}
            appos_kind = _classify_role_tokens(
                appos_np["tokens"], full_context, det=appos_np.get("det"),
            )
            if appos_kind == "media":
                return {"kind": "media", "np": np_info}
            if appos_kind == "live":
                return {
                    "kind": "live",
                    "np": {**np_info, "appos_role": appos_np["tokens"]},
                }
            return {"kind": "unresolved"}

    if _is_inanimate_governing_np(np_info, full_context):
        located = _DEVICE_IN_PLACE.fullmatch(head_clause)
        if located:
            return {"kind": "media", "np": np_info, "location": " ".join(located["place"].casefold().split())}
        return {"kind": "media", "np": np_info}

    head_cf = toks[-1].casefold()
    mods = tuple(t.casefold() for t in toks[:-1])
    if head_cf in _UNRESOLVED_SOURCE_HEADS or any(m in _UNRESOLVED_SOURCE_MODS for m in mods):
        return {"kind": "unresolved"}
    role_toks, _name_toks = _split_appositive_role_name(toks)
    if role_toks is not None:
        role_kind = _classify_role_tokens(role_toks, full_context, det=np_info.get("det"))
        if role_kind == "media":
            return {"kind": "media", "np": np_info}
        if role_kind == "live":
            return {"kind": "live", "np": np_info}
        return {"kind": "unresolved"}
    if head_cf in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they"}):
        return {"kind": "live", "np": np_info}
    if all(_is_evidence_lower_word(w) for w in toks):
        role_kind = _classify_role_tokens(toks, full_context, det=np_info.get("det"))
        if role_kind == "media":
            return {"kind": "media", "np": np_info}
        if role_kind == "live":
            return {"kind": "live", "np": np_info}
        return {"kind": "unresolved"}
    if _is_valid_proper_name_words(list(toks)):
        # A bare name shared by an inanimate object in context is ambiguous as a quote source.
        if _has_named_inanimate_evidence(full_context, toks, include_uncertain=True):
            return {"kind": "unresolved"}
        return {"kind": "live", "np": np_info}
    return {"kind": "unresolved"}


_COMMA_ADJUNCT_RE = re.compile(r"(?:,\s*[^,]+\s*)+,")
_ASSERTIVE_THAT_CLAUSE_RE = re.compile(r"\bthat\b", re.IGNORECASE)
_LEADING_EPISTEMIC_ADV_COMMA_RE = re.compile(
    r"^\s*(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably)\s*,",
    re.IGNORECASE,
)
_TRAILING_INTERROGATIVE_INTRO_RE = re.compile(
    r"\b(?:whether|if|perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"wonders?|wondered|wondering|asks?|asked|asking|doubts?|doubted|doubting|"
    r"questions?|questioned|questioning|checks?|checked|checking|"
    r"unsure|uncertain|not\s+(?:sure|certain)|"
    r"tried\s+to\s+(?:establish|determine|tell|see|find\s+out|know|confirm))\s*$",
    re.IGNORECASE,
)


def _collapse_lead_in_adjuncts(lead_in):
    """Collapse comma-delimited parenthetical adjuncts without crossing a new assertive clause."""
    work = lead_in
    for _ in range(4):
        match = _COMMA_ADJUNCT_RE.search(work)
        if not match:
            break
        before = work[:match.start()].rstrip()
        after = work[match.end():].lstrip()
        if (after and _ASSERTIVE_THAT_CLAUSE_RE.search(after)
                and not _TRAILING_INTERROGATIVE_INTRO_RE.search(before)):
            break
        work = f"{before} {after}".strip() if after else f"{before} "
    return work


def _has_epistemic_uncertainty(lead_in, predicate_span=""):
    """True when an embedded interrogative, epistemic adverb, or possibility modal hedges a source."""
    collapsed = _collapse_lead_in_adjuncts(lead_in)
    if _LEADING_EPISTEMIC_ADV_COMMA_RE.match(collapsed):
        return True
    local_lead = collapsed.rsplit(",", 1)[-1]
    if _EMBEDDED_INTERROGATIVE_RE.search(local_lead):
        return True
    if predicate_span and re.search(r"\bif\s*$", local_lead, re.IGNORECASE):
        if _EMBEDDED_INTERROGATIVE_RE.search(f"{local_lead.rstrip()} {predicate_span.lstrip()}"):
            return True
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(local_lead)
            or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(predicate_span)):
        return True
    return bool(_EPISTEMIC_POSSIBILITY_MODAL_RE.search(predicate_span))


def _get_handoff_delivery_source(governor, full_context):
    """Resolve the handoff that governs a dependent delivery before dropping its predicate."""
    actor = _get_live_override_actor(governor, full_context, before_delivery=True)
    return {"kind": "live", "np": actor} if actor else None


def _evaluate_single_clause_quote_source(work, full_context, *, allow_elliptic_ordinal=False):
    """Evaluate a single governing clause for explicit quote-source evidence."""
    work = work.strip()
    if not work:
        return None
    transition = _get_playback_transition(work, full_context)
    if transition:
        return transition
    rel_pp = _RELATIVE_SOURCE_CLAUSE_RE.search(work)
    if rel_pp:
        body = rel_pp.group("body").strip()
        if _RELATIVE_SOURCE_BODY_RE.match(body):
            if _has_epistemic_uncertainty(rel_pp.group("before"), body):
                return {"kind": "unresolved"}
            if _PLAYBACK_NEGATION_RE.search(body):
                return None
            antecedent = _extract_trailing_np(rel_pp.group("before"))
            if antecedent:
                return _classify_explicit_quote_source_arg(antecedent, full_context)
    origin_patterns = [_MEDIA_ORIGIN_RE, _MEDIA_SURFACE_RE, _DELIVERY_PASSIVE_SOURCE_RE]
    if allow_elliptic_ordinal:
        origin_patterns.extend([_ELLIPTIC_MEDIA_ORIGIN_RE, _ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE])
    for pattern in origin_patterns:
        match = pattern.search(work)
        if match:
            lead_in = work[:match.start()]
            predicate_span = work[match.start():match.start("source")]
            if _has_epistemic_uncertainty(lead_in, predicate_span):
                return {"kind": "unresolved"}
            if _PLAYBACK_NEGATION_RE.search(work[:match.start("source")]):
                return None
            return _classify_explicit_quote_source_arg(match.group("source"), full_context)
    for pattern in (_PLAYBACK_PASSIVE_RE, _PLAYBACK_RELATIVE_RE):
        match = pattern.search(work)
        if match:
            if _has_epistemic_uncertainty(work[:match.start()], match.group(0)):
                return {"kind": "unresolved"}
            if not _PLAYBACK_NEGATION_RE.search(work[:match.start()]):
                if pattern is _PLAYBACK_PASSIVE_RE or not match["actor"]:
                    return {"kind": "media"}
                if _is_inanimate_governing_np(_extract_governing_np(match["actor"], full_context), full_context):
                    return {"kind": "media"}
                return None
    active_patterns = [
        (_PLAYBACK_ACTIVE_RE, True),
        (_INANIMATE_DELIVERY_ACTIVE_RE, False),
    ]
    if allow_elliptic_ordinal:
        active_patterns.extend([
            (_ELLIPTIC_PLAYBACK_ACTIVE_RE, True),
            (_ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE, False),
        ])
    for pattern, is_playback_pattern in active_patterns:
        match = pattern.search(work)
        if match:
            prefix = work[:match.start()].strip()
            if _has_epistemic_uncertainty(prefix, match["verb_phrase"]):
                return {"kind": "unresolved"}
            rel_subj = _RELATIVE_SUBJECT_PREFIX_RE.match(prefix)
            if rel_subj:
                rel_word = rel_subj.group("rel").casefold()
                after_rel = rel_subj.group("after_rel").strip()
                after_rel_clean = (
                    re.sub(r"^(?:,\s*[^,]+\s*)+,\s*", "", after_rel).strip()
                    if rel_word == "that" else after_rel
                )
                if rel_word == "that" and _has_explicit_clause_subject(after_rel_clean):
                    if re.search(r"\b(?:denies|denied|deny|dreamed|dreamt|imagined|pretended)\s*$",
                                 rel_subj["before"], re.I):
                        return None
                    if _PLAYBACK_NEGATION_RE.search(rel_subj["before"]):
                        return {"kind": "unresolved"}
                    if _PLAYBACK_NEGATION_RE.search(after_rel_clean):
                        return None
                    prefix = after_rel_clean
                else:
                    if _PLAYBACK_NEGATION_RE.search(after_rel):
                        return None
                    prefix = _extract_trailing_np(rel_subj.group("before"))
            elif _PLAYBACK_NEGATION_RE.search(prefix):
                return None
            if is_playback_pattern:
                origin = re.match(r"\s+from\s+", work[match.end():], re.I)
                if origin:
                    medium = _extract_governing_np(work[match.end() + origin.end():], full_context)
                    if _is_inanimate_governing_np(medium, full_context):
                        return {"kind": "media", "np": medium}
            is_infinitival = match["verb_phrase"].split(maxsplit=1)[0].casefold() == "to"
            # In an infinitival complement with explicit `for <subject>`, use that subject.
            has_for_subj = False
            if is_infinitival and re.search(r"\bfor\s+", prefix, re.I):
                prefix = re.split(r"\bfor\s+", prefix, flags=re.I)[-1]
                has_for_subj = True
            # Strip any fronted adjunct/clause before a comma unless `prefix` is a postposed appositive.
            subj_text = prefix.rstrip(" ,")
            if "," in subj_text:
                head_before_comma, rest_after_comma = subj_text.split(",", 1)
                head_np_check = _extract_governing_np(head_before_comma, full_context)
                is_postposed_subj = (
                    head_np_check is not None
                    and _is_valid_proper_name_words(list(head_np_check["tokens"]))
                    and _extract_postposed_appositive_np(rest_after_comma, full_context) is not None
                )
                if not is_postposed_subj:
                    subj_text = subj_text.rsplit(",", 1)[-1].strip()
            subj_text = re.sub(
                r"^(?:(?:then|now|meanwhile|actually|instead|finally|next|still|also|again|soon|later)\s+)+",
                "", subj_text, flags=re.I,
            ).strip()
            subj_text = re.sub(
                rf"(?:\s+(?:{_LY_MODIFIER}|then|now|still|also|again|just|only|even|"
                r"rather|very|quite|almost|soon|later|personally))+$",
                "", subj_text, flags=re.I,
            ).strip()
            if not is_playback_pattern:
                # The same bounded adjunct parsed by the role report cannot
                # become part of a live delivery subject in the playback path.
                subj_text = _ROLE_REPORT_ADJUNCT_RE.sub("", subj_text).rstrip()
            if not subj_text or not _has_explicit_clause_subject(subj_text):
                return None
            if re.match(r"^either\b", subj_text, re.I) or re.search(r"\bor\b", subj_text, re.I):
                return {"kind": "unresolved"}
            if re.search(r"\band\b", subj_text, re.I):
                conjuncts = [p.strip() for p in re.split(r"\band\b", subj_text, flags=re.I) if p.strip()]
                if any(_is_inanimate_governing_np(_extract_governing_np(part, full_context), full_context)
                       for part in conjuncts):
                    return {"kind": "unresolved"}
            if is_infinitival and not has_for_subj:
                subj_np = _extract_clause_subject_np(subj_text, full_context)
                if subj_np and subj_np["tokens"]:
                    subj_text = " ".join(([subj_np["det"]] if subj_np["det"] else []) + list(subj_np["tokens"]))
            else:
                subj_np = _extract_governing_np(subj_text, full_context)
            if _is_inanimate_governing_np(subj_np, full_context):
                return {"kind": "media", "np": subj_np}
            if not is_playback_pattern and subj_text:
                if is_infinitival:
                    # A for-subject belongs to the purpose, even when the
                    # matrix subject has actually interrupted the playback.
                    if has_for_subj:
                        return None
                    return _get_handoff_delivery_source(prefix, full_context)
                classified = _classify_explicit_quote_source_arg(subj_text, full_context)
                # Preserve open-class definite/bare role subjects (e.g. `the watchmaker asked
                # me the following question`) for downstream role-report & tag-match checks,
                # while keeping explicit unresolved/eponym subjects unresolved.
                if (classified["kind"] == "unresolved" and subj_np and subj_np["tokens"]
                        and all(_is_evidence_lower_word(w) for w in subj_np["tokens"])
                        and not _is_non_human_role_word(subj_np["tokens"][-1], full_context)
                        and not any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                                    or m.casefold() in _UNRESOLVED_SOURCE_MODS
                                    for m in subj_np["tokens"][:-1])):
                    classified = {"kind": "live", "np": subj_np}
                if classified["kind"] == "live" and _SCHEDULED_DELIVERY_RE.match(match["verb_phrase"]):
                    return dict(classified, scheduled=True)
                return classified
            return None
    if _PICTURED_QUOTE.search(work):
        return {"kind": "media"}
    return None


def _is_bare_coordinated_source_np(head_part, tail_part):
    """True when `and <tail_part>` coordinates a second source NP inside `comes from X and Y`."""
    if not (_MEDIA_ORIGIN_RE.search(head_part) or _MEDIA_SURFACE_RE.search(head_part)):
        return False
    cleaned = re.sub(r"^(?:from|on|by|over|through|across|in)\s+", "", tail_part.strip(), flags=re.I)
    if not cleaned or _is_pure_listener_clause(cleaned) or _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned):
        return False
    lead = re.split(r"\b(?:that|which|who|whom|whose)\b|[,;]", cleaned, maxsplit=1, flags=re.I)[0].strip()
    if not lead or _CLAUSE_VERB_STOP_RE.search(lead) or _LISTENER_TAIL_FORBIDDEN_RE.search(lead):
        return False
    return _extract_governing_np(lead) is not None


def _get_coordinated_delivery_subject(head_clause, delivery, context):
    """Carry the matrix subject only when the delivery is asserted in its own right."""
    subject = _extract_clause_subject_np(head_clause, context)
    if not subject:
        return None
    words = ([subject["det"]] if subject["det"] else []) + list(subject["tokens"])
    start = re.match(r"\s+".join(map(re.escape, words)) + r"\s+", head_clause, re.I)
    if not start:
        return None
    predicate = head_clause[start.end():]
    # A complement or adjunct with another finite subject cannot supply the
    # matrix actor to an elliptical delivery. Neither can a joint denial.
    if re.search(r"\b(?:who|which|when|if|whether|unless|neither|nor)\b", predicate, re.I):
        return None
    report = re.search(
        rf"\b(?:{_REPORTING_VERBS}|report(?:ed|s)?|thought|thinks?|suspect(?:ed|s)?|"
        r"believ(?:ed?|es)|dream(?:ed|s|t)?|imagin(?:ed?|es)|den(?:y|ies|ied)|kn(?:ew|ows?))\s+"
        r"(?:that\s+)?", predicate, re.I)
    if report and _has_explicit_clause_subject(predicate[report.end():]):
        return None
    if _EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(head_clause):
        return None
    first = delivery.casefold().split()[0]
    if _SCHEDULED_DELIVERY_RE.match(delivery) or first.endswith("ing"):
        return None
    scoped = (_SUBJECT_NEGATION_RE.search(predicate) or _SUBJECT_MODAL_RE.match(predicate)
              or re.search(rf"\b(?:{_INTENTION_VERB_PAT}|to)\b", predicate, re.I))
    if scoped:
        # 'did not leave and asked' has two finite predicates. Bare 'ask'
        # can share the denial. A participle can share 'would have' as well.
        finite = first.endswith(("ed", "s")) or first in {"did", "had", "have", "do", "spoke", "broke", "began"}
        if first in {"do", "have"} and (_SUBJECT_MODAL_RE.match(predicate) or re.search(r"\bto\b", predicate, re.I)):
            return None
        if not finite or (first.endswith("ed") and re.search(
                r"\b(?:have|has|had|been)\s+(?!(?:the|an?|this|that|my|your|his|her|our|their)\b)", predicate, re.I)):
            return None
    elif _HANDOFF_VERB_RE.search(predicate) and not _get_handoff_delivery_source(head_clause, context):
        return None
    return " ".join(words)


def _evaluate_clause_quote_source(clause, full_context, *, allow_elliptic_ordinal=False):
    """Return structured explicit quote-source evidence for `clause`, or None."""
    work = clause.strip()
    if not work:
        return None
    fronted = _FRONTED_SUBORDINATE_RE.match(work)
    if fronted:
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        sub_body = fronted.group("sub_body").strip()
        main = fronted.group("main").strip()
        main_elliptic = allow_elliptic_ordinal or bool(_UPCOMING_QUOTE_HEAD_RE.search(sub_body))
        main_res = _evaluate_clause_quote_source(
            main, full_context, allow_elliptic_ordinal=main_elliptic,
        )
        if main_res is not None:
            if conj_cf in {"if", "unless", "even if"}:
                return {"kind": "unresolved"}
            return main_res
        if conj_cf in _FACTUAL_SUBORDINATE_CONJS and _is_pure_listener_clause(main, full_context):
            return _evaluate_clause_quote_source(
                sub_body, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        return None
    work = re.sub(
        r"^(?:from|beside|near|under|above|by|at|on|in|despite|in\s+spite\s+of|without)\s+[^,;]+,\s*",
        "", work, flags=re.I,
    )
    # A parenthetical relative/concessive modifies the subject, outside its main predicate.
    work = re.sub(
        r",\s*(?:which|who|although|though|even\s+though|while)\b[^,;]+,\s*",
        " ", work, flags=re.I,
    )
    work = _HEARER_FOR_ADJUNCT_RE.sub("", work).strip()

    # Check trailing concession (`..., although ...`) before `while`/`as`/`and` so
    # an unrelated concessive clause (device or off-topic human speech) does not
    # veto main-clause playback, while an explicit live override (`..., although
    # the usher interrupts and asks her own question`) does.
    conc = _TRAILING_CONCESSION_RE.search(work)
    if conc:
        head_part = work[:conc.start()].strip()
        tail_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", conc.group("tail").strip())
        if _has_explicit_clause_subject(tail_core):
            if (not _is_inanimate_clause_subject(tail_core, full_context)
                    and not _is_pure_listener_clause(tail_core, full_context)
                    and (_clause_cancels_playback(tail_core)
                         or _clause_has_live_override(tail_core, full_context))):
                return None
        elif not _is_inanimate_clause_subject(head_part, full_context):
            if (_clause_cancels_playback(tail_core)
                    or _clause_has_live_override(tail_core, full_context)):
                return None
        work = head_part

    sub = _TRAILING_COORD_RE.search(work)
    if sub:
        conjunction = (sub.group("conj") or "then").casefold()
        head_part = work[:sub.start()].strip()
        tail_part = sub.group("tail").strip()
        if conjunction == "and" and _is_bare_coordinated_source_np(head_part, tail_part):
            return _evaluate_single_clause_quote_source(
                work, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        if _is_pure_listener_clause(tail_part, full_context):
            return _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        tail_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", tail_part)
        tail_elliptic = allow_elliptic_ordinal or bool(_UPCOMING_QUOTE_HEAD_RE.search(head_part))
        tail_res = _evaluate_clause_quote_source(
            tail_core, full_context, allow_elliptic_ordinal=tail_elliptic,
        )
        if tail_res is not None:
            if tail_res["kind"] in _PLAYBACK_TRANSITIONS:
                head = _evaluate_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal)
                return _apply_playback_transition(head, tail_res, full_context)
            return tail_res
        if _has_explicit_clause_subject(tail_core):
            if _QUOTE_CONTENT_NP_START_RE.match(tail_core):
                return None
            if _is_inanimate_clause_subject(tail_core, full_context):
                if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
                    return None
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
                )
            if _is_pure_listener_clause(tail_core, full_context):
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
                )
            if (_clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic)
                    or _clause_has_live_override(tail_core, full_context)):
                return None
            return _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        # Subjectless VP conjunct shares `head_part`'s grammatical subject.
        if _is_inanimate_clause_subject(head_part, full_context):
            if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
                return None
            head_res = _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
            if head_res is not None:
                return head_res
            if not _PLAYBACK_NEGATION_RE.search(head_part):
                subj_prefix = _extract_subject_and_modal(head_part, full_context)
                if subj_prefix:
                    return _evaluate_clause_quote_source(
                        f"{subj_prefix} {tail_core}", full_context,
                        allow_elliptic_ordinal=tail_elliptic,
                    )
            return None
        takeover = _LIVE_TAKEOVER_RE.match(tail_core)
        if conjunction in {"and", "then"}:
            delivery = _INANIMATE_DELIVERY_ACTIVE_RE.match(tail_core) or (
                tail_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.match(tail_core))
            own_delivery = takeover and re.search(_OWN_UTTERANCE_PAT, takeover[0], re.I)
            if delivery or own_delivery:
                verb = delivery["verb_phrase"] if delivery else takeover[0]
                subject = _get_coordinated_delivery_subject(head_part, verb, full_context)
                if subject:
                    clause = f"{subject} {tail_core}"
                    if delivery:
                        return _evaluate_single_clause_quote_source(
                            clause, full_context, allow_elliptic_ordinal=tail_elliptic)
                    actor = _get_live_override_actor(clause, full_context)
                    if actor:
                        return {"kind": "live", "np": actor}
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal)
        if takeover and _clause_has_live_override(work, full_context):
            return None
        if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
            return None
        if conjunction == "and" and not _SUBJECT_NEGATION_RE.search(head_part):
            subj_prefix = _extract_subject_and_modal(head_part, full_context)
            if subj_prefix:
                recon = _evaluate_clause_quote_source(
                    f"{subj_prefix} {tail_core}", full_context,
                    allow_elliptic_ordinal=tail_elliptic,
                )
                if recon is not None:
                    return recon
        return _evaluate_single_clause_quote_source(
            head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
        )
    return _evaluate_single_clause_quote_source(
        work, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
    )


def _clause_has_explicit_media_source(clause, full_context):
    """True when `clause` directly binds the upcoming quotation to a media/unresolved source."""
    res = _evaluate_clause_quote_source(clause, full_context)
    return bool(res and res["kind"] in {"media", "unresolved"})


def _extract_mixed_sibling_tag_subject(tail):
    """Extract the reporting subject word list from a mixed-sibling tag, or None."""
    rest = _SIBLING_TAG_LEADING_PUNCT.sub("", _normalize_evidence_text(tail))
    dash = _DASH_TAG_INTRODUCER.match(rest)
    if dash:
        rest = rest[dash.end():]
    if not rest:
        return None
    inv = _SIBLING_TAG_VERB_FIRST_RE.match(rest)
    if inv:
        after = inv.group("after")
        if not _PRINTED_MEDIUM_PHRASE_RE.search(after):
            clause = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(after, 1)[0].strip()
            words = _strip_leading_tag_adverb(clause).split()
            if words:
                return words
    verb = _SIBLING_TAG_VERB_RE.search(rest)
    if not verb or verb.start() == 0:
        return None
    after_verb = rest[verb.end():]
    if not _is_valid_tag_post_verb(after_verb):
        return None
    before = rest[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END for c in before):
        return None
    before = _SIBLING_TAG_INTERJECTION_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    before = _SIBLING_TAG_ADVERBIAL_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    words = before.split()
    return words or None


def _context_links_role_and_name(nfc, role_tokens, name_tokens):
    """True when `nfc` pairs `role_tokens` and `name_tokens` in an appositive expression."""
    role_pat = r"\s+".join(re.escape(w) for w in role_tokens)
    name_pat = r"\s+".join(re.escape(w) for w in name_tokens)
    return bool(
        re.search(rf"\b{role_pat}\s+{name_pat}(?![\w'-])", nfc, re.I)
        or re.search(rf"\b{name_pat}\s*,\s*(?:the|a|an)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{role_pat}(?![\w'-])", nfc, re.I)
    )


def _role_phrases_compatible(role_a_cf, role_b_cf):
    """True when two lowercase role token tuples share the same role head and compatible modifiers."""
    if not role_a_cf or not role_b_cf:
        return False
    head_a = _canonical_role_stem(role_a_cf[-1], _HUMAN_ROLE_NOUNS) or role_a_cf[-1].rstrip("s")
    head_b = _canonical_role_stem(role_b_cf[-1], _HUMAN_ROLE_NOUNS) or role_b_cf[-1].rstrip("s")
    return head_a == head_b and _role_modifiers_match(role_a_cf[:-1], role_b_cf[:-1])


# An adjacent subject pronoun can continue a named person's intransitive
# action. An object or coordinated subject would introduce another candidate.
_PRONOUN_ANTECEDENT_RE = re.compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:{_POSTURE_VERBS_PAT}|[a-z]+ed|spoke|(?:is|was) (?:here|there))"
    r"(?: (?:away|back|forward|aside|up|down))?"
    rf"(?: (?:at|in|on|by) the (?P<place>{_EVIDENCE_WORD_PAT}))?(?: to (?:speak|listen))?$",
    re.I,
)


_PERSONAL_GESTURE_RE = re.compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+"
    r"(?:raised|lifted|lowered|nodded|shook|bowed|tipped)\s+"
    r"(?P<possessive>her|his|their)\s+(?:hands?|arms?|head|cap|hat)$", re.I,
)


# A gendered predicate noun says which third-person pronoun fits its subject.
_GENDER_PREDICATE_RE = re.compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+(?:is|was)\s+"
    r"(?:the\s+only|the|an?|one)\s+(?:[a-z]+\s+)?(?P<noun>woman|girl|lady|man|boy|gentleman)\b(?![\'’-]).*$", re.I,
)
_GENDER_NOUN_PRONOUNS = {"woman": "she", "girl": "she", "lady": "she", "man": "he", "boy": "he", "gentleman": "he"}


_PERSONAL_ACTION_OBJECT_RE = re.compile(
    rf"(?:he|she|they) (?:greeted|thanked|addressed|met|called|"
    rf"(?:nodded|waved|gestured|pointed|smiled|spoke|bowed) (?:to|at)) "
    rf"(?P<object>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,4}}?)"
    rf"(?: (?:at|by|near|in) the {_EVIDENCE_WORD_PAT})?", re.I,
)


def _is_only_other_participant(prior, subject, subject_form):
    """Resolve an implicit recipient only inside a bounded two-person introduction."""
    people = set()
    unique_actor = None
    last = None
    for _, sentence, question in prior:
        unique = _UNIQUE_PERSON_RE.fullmatch(sentence)
        action = unique or _PRONOUN_ANTECEDENT_RE.fullmatch(sentence)
        if not action or question:
            return False
        if not unique and action["place"] and _matches_noun_set(action["place"], _HUMAN_ROLE_NOUNS):
            return False
        person = action["subject"].casefold()
        if person in _SUBJECT_PRONOUNS:
            if not last or len(people) != 1 or (unique and person != subject_form):
                return False
            person = last
        elif not _is_valid_proper_name_words(action["subject"].split()):
            return False
        people.add(person)
        if unique and _GENDER_NOUN_PRONOUNS[unique["noun"].casefold()] == subject_form:
            unique_actor = person
        last = person
    return unique_actor is not None and people == {unique_actor} and subject.casefold() != unique_actor


def _get_pronoun_links(context):
    """Named people tied to a third-person pronoun, in source order.

    Each link carries the subject, pronoun and optional following clause. A gesture
    or gendered predicate is direct; an adjacent continuation is only salience.
    """
    links = []
    sentences = _split_evidence_sentences_with_spans(context)
    for i, (start, sent, question) in enumerate(sentences):
        if question:
            continue
        gesture = _PERSONAL_GESTURE_RE.fullmatch(sent)
        gender = _GENDER_PREDICATE_RE.fullmatch(sent)
        continuation = None
        if gesture:
            subject = gesture["subject"]
            pronoun = {"her": "she", "his": "he", "their": "they"}[gesture["possessive"].casefold()]
        elif gender:
            subject = gender["subject"]
            pronoun = _GENDER_NOUN_PRONOUNS[gender["noun"].casefold()]
        else:
            action = _PRONOUN_ANTECEDENT_RE.fullmatch(sent)
            if not action or i + 1 == len(sentences):
                continue
            next_start, following, next_question = sentences[i + 1]
            boundary = context[start + len(sent):next_start]
            if any(mark in boundary for mark in ("\n", "\r", "\u2028", "\u2029")):
                continue
            pronoun = following.split()[0].casefold()
            if next_question or pronoun not in {"he", "she", "they"}:
                continue
            place = action["place"]
            if place and (not _is_evidence_lower_word(place) or _matches_noun_set(place, _HUMAN_ROLE_NOUNS)):
                continue
            subject = action["subject"]
            continuation = following
            directed = _PERSONAL_ACTION_OBJECT_RE.fullmatch(following)
            recipient = directed["object"].casefold() if directed else ""
            object_form = {"her": "she", "him": "he", "them": "they"}.get(recipient)
            if object_form and object_form != pronoun:
                # In a two-person introduction the unique subject leaves the
                # other participant as the recipient. Extra participants break
                # that inference. Direct object-referent evidence takes priority.
                previous = {tuple(word.casefold() for word in words)
                            for words, form, _ in links if form == object_form}
                if tuple(subject.casefold().split()) in previous:
                    continue
                if not previous and _is_only_other_participant(sentences[:i], subject, pronoun):
                    pronoun, continuation = object_form, None
        words = subject.split()
        core = words[1:] if words[0].casefold() in _DISPLAYED_DETERMINERS else words
        role, name = _split_appositive_role_name(core)
        if ((_is_valid_proper_name_words(core)
             or (name and words[0].casefold() in _DISPLAYED_DETERMINERS
                 and _classify_role_tokens(role, context) == "live"))
                and core[0].casefold() not in _SUBJECT_PRONOUNS):
            links.append((words, pronoun, continuation))
    return links


def _is_pronoun_for_source(source_np, pronoun, context):
    """Check the source's own pronoun evidence and competing antecedents."""
    own, others = set(), set()
    previous_subjects = {}
    contested = False
    for words, linked, continuation in _get_pronoun_links(context):
        subject = " ".join(words).casefold()
        rivals = previous_subjects.setdefault(linked, set()) - {subject}
        if not _quote_source_matches_tag(source_np, words, context):
            others.add(linked)
        elif continuation and rivals:
            # In "He nodded to Nils", Nils is the object and cannot also
            # be this clause's subject. A bare "He nodded" cannot decide.
            action = _PERSONAL_ACTION_OBJECT_RE.fullmatch(continuation)
            recipient = action["object"].casefold() if action else ""
            if rivals == {recipient}:
                own.add(linked)
            else:
                contested = True
        else:
            own.add(linked)
        previous_subjects[linked].add(subject)
    if own:
        return own == {pronoun}
    return not contested and pronoun not in others


def _quote_source_matches_tag(source_np, tag_words, nfc):
    """True when an explicit live human quote-source NP is compatible with `tag_words`."""
    if not source_np or not source_np["tokens"] or not tag_words:
        return True
    src_toks = list(_strip_emphatic_reflexive(source_np["tokens"]))
    tag_toks = list(tag_words)
    if tag_toks[0].casefold() in _DISPLAYED_DETERMINERS:
        tag_det = tag_toks[0].casefold()
        tag_core = tag_toks[1:]
    else:
        tag_det = None
        tag_core = tag_toks
    if not tag_core:
        return True
    if len(src_toks) == 1 and src_toks[0].casefold() in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they"}):
        if len(tag_core) == 1 and tag_core[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
            subject = src_toks[0].casefold()
            forms = {"him": "he", "himself": "he", "her": "she", "herself": "she",
                     "them": "they", "me": "i", "us": "we"}
            return forms.get(subject, subject) == tag_core[0].casefold()
        return True
    if len(tag_core) == 1 and tag_core[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
        pronoun = tag_core[0].casefold()
        return pronoun not in {"he", "she", "they"} or _is_pronoun_for_source(source_np, pronoun, nfc)
    src_cf = tuple(w.casefold() for w in src_toks)
    tag_cf = tuple(w.casefold() for w in tag_core)
    if src_cf == tag_cf:
        return True

    # Direct appositive role+name (including premodified and postposed forms).
    raw_src_role, raw_src_name = _split_appositive_role_name(src_toks)
    raw_tag_role, raw_tag_name = _split_appositive_role_name(tag_core)
    src_role = tuple(w.casefold() for w in raw_src_role) if raw_src_role else None
    src_name = tuple(w.casefold() for w in raw_src_name) if raw_src_name else None
    tag_role = tuple(w.casefold() for w in raw_tag_role) if raw_tag_role else None
    tag_name = tuple(w.casefold() for w in raw_tag_name) if raw_tag_name else None
    if source_np.get("appos_role") and not src_role and _is_valid_proper_name_words(src_toks):
        src_role = tuple(w.casefold() for w in source_np["appos_role"])
        src_name = src_cf

    if src_name and not tag_role and tag_cf == src_name:
        return True
    if src_role and not tag_name and all(_is_evidence_lower_word(w) for w in tag_core):
        if _role_phrases_compatible(tag_cf, src_role):
            return True
    if tag_name and not src_role and src_cf == tag_name:
        return True
    if tag_role and not src_name and all(_is_evidence_lower_word(w) for w in src_toks):
        if _role_phrases_compatible(src_cf, tag_role):
            return True
    if src_name and tag_name:
        if src_name == tag_name and _role_phrases_compatible(src_role, tag_role):
            return True
        # Keep both halves of an appositive intact so an unrelated bare role
        # equation cannot collapse two explicitly distinct same-name people.
        left_role = "the " + " ".join(src_role)
        right_role = "the " + " ".join(tag_role)
        left_name = " ".join(src_name)
        right_name = " ".join(tag_name)
        left_full = f"{left_role} {left_name}"
        right_full = f"{right_role} {right_name}"
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        if src_name == tag_name:
            positive_pairs = [
                (left_full, right_full),
                (left_full, right_role),
                (left_role, right_full),
            ]
            denial_pairs = [*positive_pairs, (left_role, right_role)]
        else:
            positive_pairs = [(left_full, right_full)]
            if _role_phrases_compatible(src_role, tag_role):
                positive_pairs.append((left_name, right_name))
            denial_pairs = [
                *positive_pairs,
                (left_full, right_name),
                (left_name, right_full),
                (left_name, right_name),
            ]
        return _has_role_identity_pairs(statements, positive_pairs, denial_pairs)

    # Context appositive linking a role NP and proper name (e.g. `The nurse Inès` -> `the nurse` / `Inès`).
    src_is_name = _is_valid_proper_name_words(src_toks) and not src_role
    tag_is_name = _is_valid_proper_name_words(tag_core) and not tag_role
    src_is_role = not src_is_name and not src_name and all(_is_evidence_lower_word(w) for w in src_toks)
    tag_is_role = not tag_is_name and not tag_name and all(_is_evidence_lower_word(w) for w in tag_core)

    if (src_name and tag_is_name) or (tag_name and src_is_name):
        rn_role, rn_name = (src_role, src_name) if src_name else (tag_role, tag_name)
        bare_name = " ".join(tag_cf if src_name else src_cf)
        rn_full = f"the {' '.join(rn_role)} {' '.join(rn_name)}"
        rn_name_str = " ".join(rn_name)
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        positive_pairs = [(rn_full, bare_name), (rn_name_str, bare_name)]
        role_bare_re = re.compile(
            rf"\bthe\s+(?P<role>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s+"
            rf"{re.escape(bare_name)}(?![\w'-])",
            re.IGNORECASE,
        )
        seen_aliases = {bare_name}
        for sent in statements:
            for m in role_bare_re.finditer(sent):
                cand_role = tuple(w.casefold() for w in m.group("role").split())
                if (_matches_noun_set(cand_role[-1], _HUMAN_ROLE_NOUNS)
                        and all(_is_evidence_lower_word(w) for w in m.group("role").split())):
                    cand = f"the {' '.join(cand_role)} {bare_name}"
                    if cand not in seen_aliases:
                        seen_aliases.add(cand)
                        positive_pairs.append((rn_full, cand))
        return _has_role_identity_pairs(statements, positive_pairs, positive_pairs)

    if src_is_name and tag_is_name:
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        pair = [(" ".join(src_cf), " ".join(tag_cf))]
        return _has_role_identity_pairs(statements, pair, pair)

    if (src_name and tag_is_role and tag_det == "the") or (tag_name and src_is_role and source_np["det"] == "the"):
        rn_role, rn_name = (src_role, src_name) if src_name else (tag_role, tag_name)
        other_role = "the " + " ".join(tag_cf if src_name else src_cf)
        rn_role_str = "the " + " ".join(rn_role)
        rn_full = f"{rn_role_str} {' '.join(rn_name)}"
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        return _has_role_identity_pairs(
            statements,
            [(rn_full, other_role)],
            [(rn_full, other_role), (rn_role_str, other_role)],
        )

    if src_is_role and tag_is_name:
        if _context_links_role_and_name(nfc, src_toks, tag_core):
            return True
        if source_np["det"] == "the":
            statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                          if not question]
            pair = [(f"the {' '.join(src_cf)}", " ".join(tag_cf))]
            return _has_role_identity_pairs(statements, pair, pair)
        return False
    if tag_is_role and src_is_name:
        if _context_links_role_and_name(nfc, tag_core, src_toks):
            return True
        if tag_det == "the":
            statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                          if not question]
            pair = [(f"the {' '.join(tag_cf)}", " ".join(src_cf))]
            return _has_role_identity_pairs(statements, pair, pair)
        return False

    # Role vs role: check head/modifier compatibility and context role-identity aliases.
    if src_is_role and tag_is_role:
        if _role_phrases_compatible(tag_cf, src_cf):
            return True
        if source_np["det"] == "the" and tag_det == "the":
            local_context = re.split(r"[?？]|" + _BLANK_LINE.pattern, nfc)[-1]
            local_statements = [s.strip() for s in _SENTENCE_SPLIT_RE.split(local_context) if s.strip()]
            return _has_role_identity(
                local_statements,
                f"the {' '.join(src_cf)}",
                f"the {' '.join(tag_cf)}",
            )
    return False


def _get_live_override_actor(sentence, full_context, *, before_delivery=False):
    """Return the human subject NP of the last live-override clause in `sentence`, if explicit."""
    if not before_delivery and not _LIVE_TAKEOVER_RE.search(sentence):
        return None
    if re.search(r"\b(?:if|unless|whether)\b", sentence, re.I):
        return None
    # For an infinitive or shared-subject conjunct, only its governor can bind the actor.
    actor = last_override = None
    handoff_only = False
    for part in re.split(r",?\s*\b(?:but|however|whereas|yet|while|although|though|and)\b\s*|,\s+so\s+",
                         sentence, flags=re.I):
        clause = re.sub(r"^(?:instead|then|now|meanwhile|actually|finally)\s*,?\s+", "", part.strip(), flags=re.I)
        clause = _LEADING_CONJUNCT_ADVERB_RE.sub("", clause)
        predicate = clause
        if before_delivery:
            last_override = None
        if handoff_only and (_INANIMATE_DELIVERY_ACTIVE_RE.search(clause) or _LIVE_TAKEOVER_RE.search(clause)):
            # The later delivery must speak for itself, even after a bare
            # "interrupted" that would suffice at the end of a sentence.
            last_override = None
            handoff_only = False
        if _has_explicit_clause_subject(clause):
            actor = _extract_clause_subject_np(clause, full_context)
            if not actor:
                continue
            words = ([actor["det"]] if actor["det"] else []) + list(actor["tokens"])
            prefix = re.match(r"\s+".join(map(re.escape, words)) + r"\s+", clause, re.I)
            if (not prefix
                    or not _is_positive_mixed_sibling_speaker(
                        words, full_context, is_physical_vocal_verb=False, has_human_voice_manner=False)):
                actor = None
                continue
            predicate = clause[prefix.end():].strip()
        if before_delivery:
            last_override = actor if (_HANDOFF_BEFORE_DELIVERY_RE.fullmatch(predicate)
                                      or _COMPLETED_DELIVERY_LEAD_RE.fullmatch(predicate)) else None
        elif actor and _LIVE_TAKEOVER_RE.match(predicate):
            last_override = actor
            handoff_only = bool(_HANDOFF_BEFORE_DELIVERY_RE.fullmatch(predicate))
        # A bare conjunct may share an intention or modal as well as its subject.
        if (_SUBJECT_MODAL_RE.match(predicate) or _LOCAL_NEG_IN_CLAUSE_RE.search(predicate)
                or re.search(rf"\b{_MODAL_FUTURE_PAT}\b", predicate, re.I)
                or (re.search(r"\b(?:to|that)\b", predicate) and not _SPEAKING_STEP.fullmatch(clause))):
            actor = None
    return last_override


_SOURCE_CONTRAST_RE = re.compile(r",?\s*\b(?:but|however|whereas|yet)\b\s*|,\s+\bso\b\s+", re.I)
_DREAM_SETTING_RE = re.compile(r"\bin\s+(?:a|the|my|your|his|her|our|their)\s+(?:dreams?|nightmares?)\b", re.I)


def _is_dream_framed_delivery(clause):
    """A dream can frame the clause or modify the delivery directly."""
    clause = clause.strip()
    frame = _DREAM_SETTING_RE.search(clause)
    if not frame:
        return False
    if frame.start() == 0:
        rest = clause[frame.end():].lstrip()
        return rest.startswith(",") or _has_explicit_clause_subject(rest)
    if frame.end() != len(clause):
        return False
    before = clause[:frame.start()].rstrip(" ,")
    for pattern in (_INANIMATE_DELIVERY_ACTIVE_RE, _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE, _LIVE_TAKEOVER_RE):
        for delivery in pattern.finditer(before):
            if re.fullmatch(r"(?:\s+(?:aloud|live|personally|in person))*", before[delivery.end():], re.I):
                return True
    return False


def _evaluate_sentence_quote_source(sentence, full_context, *, is_question=False, prev_sentence=""):
    """Evaluate a single sentence (handling additive pairs and contrast splits) for quote-source evidence."""
    # Keep the first conjunct of an additive pair as affirmative playback.
    work = re.sub(r"\bnot\s+only\s+([^;.!?]+?)\s*,?\s+but\s+also\b", r"\1 and also",
                  sentence, flags=re.I)
    contrast_parts = [
        p.strip()
        for p in _SOURCE_CONTRAST_RE.split(work)
        if p.strip()
    ]
    if not contrast_parts:
        return None
    prev_has_quote_head = bool(prev_sentence and _UPCOMING_QUOTE_HEAD_RE.search(prev_sentence))

    def _elliptic_allowed(idx):
        return prev_has_quote_head or (idx > 0 and bool(_UPCOMING_QUOTE_HEAD_RE.search(contrast_parts[idx - 1])))

    c_idx = len(contrast_parts) - 1
    active = contrast_parts[c_idx]
    allow_elliptic = _elliptic_allowed(c_idx)
    res = _evaluate_clause_quote_source(
        active, full_context, allow_elliptic_ordinal=allow_elliptic,
    )
    if res is None and c_idx > 0:
        prev = contrast_parts[c_idx - 1]
        active_no_adv = _LEADING_CONJUNCT_ADVERB_RE.sub("", active)
        prep = re.match(r"^(?:from|on|by|over|through|across|in)\s+(?P<source>.+)$", active_no_adv, re.I)
        if (prep and _PLAYBACK_NEGATION_RE.search(prev)
                and re.search(rf"\b{_QUOTE_CONTENT_NP}\b", prev, re.I)):
            res = _classify_explicit_quote_source_arg(prep.group("source"), full_context)
    if res is None and c_idx > 0:
        active_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", active)
        if not _has_explicit_clause_subject(active_core):
            lead = contrast_parts[c_idx - 1]
            delivery = _INANIMATE_DELIVERY_ACTIVE_RE.match(active_core) or (
                allow_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.match(active_core))
            if delivery and not _is_inanimate_clause_subject(lead, full_context):
                subj_prefix = _get_coordinated_delivery_subject(lead, delivery["verb_phrase"], full_context)
            else:
                subj_prefix = _extract_subject_and_modal(lead, full_context)
            if subj_prefix:
                res = _evaluate_clause_quote_source(
                    f"{subj_prefix} {active_core}", full_context,
                    allow_elliptic_ordinal=allow_elliptic,
                )
    while res and res["kind"] in _PLAYBACK_TRANSITIONS and c_idx > 0:
        c_idx -= 1
        head = _evaluate_clause_quote_source(
            contrast_parts[c_idx], full_context, allow_elliptic_ordinal=_elliptic_allowed(c_idx))
        res = _apply_playback_transition(head, res, full_context)
    while (res is None and c_idx > 0
           and not _clause_cancels_playback(active, allow_elliptic=allow_elliptic)
           and not _clause_has_live_override(active, full_context)):
        c_idx -= 1
        active = contrast_parts[c_idx]
        allow_elliptic = _elliptic_allowed(c_idx)
        res = _evaluate_clause_quote_source(
            active, full_context, allow_elliptic_ordinal=allow_elliptic,
        )
    if is_question:
        if (res is not None
                or re.search(rf"\b{_QUOTE_CONTENT_NP}\b", active, re.I)
                or (allow_elliptic and _ELLIPTIC_ORDINAL_NP_RE.search(active))):
            return {"kind": "unresolved"}
        return None
    return res


def _split_nested_quote_segments(text):
    """Split `text` into unquoted chunks and top-level balanced quoted spans."""
    guillemet_open, guillemet_close = _get_guillemet_direction(text)
    pairs = {"“": "”", "「": "」", "『": "』"}
    if guillemet_open:
        pairs[guillemet_open] = guillemet_close
    closers = set(pairs.values())
    length = len(text)
    segments = []
    plain = []
    pos = 0
    while pos < length:
        char = text[pos]
        paired_open = None
        if char in _SELF_PAIRED and not _is_inch_mark(text, pos, char):
            paired_open = char
        elif char == "„":
            paired_open = "„"
        elif char in pairs and not (char == "“" and _is_inch_mark(text, pos, char)):
            paired_open = pairs[char]
        close_pos = -1
        if paired_open is not None:
            stack = [paired_open]
            cursor = pos + 1
            while cursor < length:
                c = text[cursor]
                if c in _SELF_PAIRED:
                    if not _is_inch_mark(text, cursor, c):
                        if stack[-1] == c:
                            stack.pop()
                        else:
                            stack.append(c)
                elif c == "„":
                    stack.append("„")
                elif c == "“":
                    if _is_inch_mark(text, cursor, c):
                        cursor += 1
                        continue
                    if stack[-1] == "„" and not _is_nested_english_opener(text, cursor):
                        stack.pop()
                    else:
                        stack.append("”")
                elif c == "”" and stack[-1] == "„":
                    stack.pop()
                elif c in pairs:
                    stack.append(pairs[c])
                elif c in closers:
                    if stack[-1] != c:
                        break
                    stack.pop()
                if not stack:
                    close_pos = cursor
                    break
                cursor += 1
        elif char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, pos):
            single_closer = _SINGLE_QUOTE_OPEN_CLOSE[char]
            limit = _single_quote_span_limit(text, pos)
            stack = [(pos, single_closer)]
            cursor = pos + 1
            while cursor < limit:
                level_closer = stack[-1][1]
                if (text[cursor] == level_closer
                        and _record_single_quote_closer(
                            text, cursor, limit, stack[-1][0])):
                    stack.pop()
                    if not stack:
                        close_pos = cursor
                        break
                else:
                    inner_closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[cursor])
                    if inner_closer is not None and _is_single_quote_opener(text, cursor):
                        stack.append((cursor, inner_closer))
                cursor += 1
        if close_pos != -1:
            if plain:
                segments.append(("plain", "".join(plain)))
                plain = []
            inner = text[pos + 1:close_pos].strip()
            nxt = close_pos + 1
            while nxt < length and text[nxt].isspace():
                nxt += 1
            ends_sentence = bool(inner and inner[-1] in _SENTENCE_END)
            starts_new = nxt >= length or _is_evidence_upper_initial(text[nxt])
            mask_token = "“”." if ends_sentence and starts_new else "“”"
            segments.append(("quote", inner, mask_token))
            pos = close_pos + 1
            continue
        plain.append(char)
        pos += 1
    if plain:
        segments.append(("plain", "".join(plain)))
    return segments


def _project_quote_evidence(segments):
    """Build an outer-clause scan string keeping candidate name/label spans and their offsets."""
    out = []
    quote_spans = []
    offset = 0
    for seg in segments:
        if seg[0] == "plain":
            chunk = seg[1]
            out.append(chunk)
            offset += len(chunk)
            continue
        _, inner, mask_token = seg
        words = inner.split()
        if _is_valid_proper_name_words(words) or _is_valid_device_label_words(words):
            quoted = f"“{inner}”"
            quote_spans.append((offset, offset + len(quoted)))
            out.append(quoted)
            offset += len(quoted)
        else:
            out.append(mask_token)
            offset += len(mask_token)
    return "".join(out), quote_spans


def _mask_nested_quote_spans(text, *, keep_names=False):
    """Mask balanced nested quotations so quoted claims cannot act as asserted source rebinds."""
    segments = _split_nested_quote_segments(text)
    if not keep_names:
        return "".join(seg[1] if seg[0] == "plain" else seg[2] for seg in segments)
    # Project the whole outer context first so a valid later device label
    # definition establishes an earlier quoted lowercase or numeric operand,
    # while keeping quoted predicate claims opaque.
    evidence_text, quote_spans = _project_quote_evidence(segments)
    out = []
    for seg in segments:
        if seg[0] == "plain":
            out.append(seg[1])
            continue
        _, inner, mask_token = seg
        words = inner.split()
        if _is_valid_proper_name_words(words) or (
            _is_valid_device_label_words(words)
            and _has_named_inanimate_evidence(evidence_text, words, _quote_spans=quote_spans)
        ):
            out.append(f"“{inner}”")
        else:
            out.append(mask_token)
    return "".join(out)


_EVENT_RETRACTION_RE = re.compile(
    r"(?:none of (?:it|that|this) (?:really |actually )?happened|"
    r"(?:it|that|this) (?:never (?:really |actually )?happened|did(?: not|n['’]t) (?:really |actually )?happen)|"
    r"(?:it|that|this) was (?:all |only |just )*(?:a dream|imagined))", re.I,
)
_DEVICE_LABEL_DESCRIPTION = re.compile(
    rf"its {_DEVICE_LABEL_NOUN_PAT} (?:reads|is|was) {_QUOTED_NAME_REFERENCE.pattern}", re.I,
)


def _split_coordinated_device_moves(sentences, context):
    """Fold a move and its coordinated action in source order, including after a shutdown."""
    clauses = []
    for idx, (sent, question) in enumerate(sentences):
        coord = _TRAILING_COORD_RE.search(sent)
        if not question and coord and (coord["conj"] or "then").casefold() in {"and", "then"}:
            left = sent[:coord.start()].strip()
            right = _LEADING_CONJUNCT_ADVERB_RE.sub("", coord["tail"].strip())
            # Keep a retracted scene together for the sentence-level retraction.
            following = sentences[idx + 1] if idx + 1 < len(sentences) else ("", False)
            if (_has_explicit_clause_subject(right) and not _EVENT_RETRACTION_RE.fullmatch(following[0])
                    and (_DEVICE_MOVE.fullmatch(left) or _DEVICE_MOVE.fullmatch(right))):
                first = _get_playback_transition(left, context)
                second = _get_playback_transition(right, context)
                if first and second and "moved" in {first["kind"], second["kind"]}:
                    clauses.extend(((left, False), (right, False)))
                    continue
        clauses.append((sent, question))
    return clauses


def _get_sibling_source_kind(context, tail):
    """Resolve the governing utterance and its compatibility with the following tag."""
    # Preserve terminal interrogative punctuation (`?`/`？`) before splitting sentences.
    nfc = _normalize_evidence_text(context).rstrip(".!:; \t\r\n")
    # This context is a single quoted span. An ornament separates its scenes
    # but supplies no new speaker. A separately closed speech has its own context.
    nfc = _SCENE_BREAK_RE.sub("\n", nfc)
    # Mask nested quotations so quoted claims inside a notice or sign cannot
    # override or cancel an asserted source outside those quotation marks.
    nfc = _mask_nested_quote_spans(nfc, keep_names=True)
    # Predicates and negations can only come from the outer clause. Preserve
    # a reference to each nominal operand so its words are available at the
    # NP boundary, even when a name or a printed title looks like a verb.
    clauses = _QUOTED_NAME_OPERAND.sub(lambda m: f"“#{m.start()}”", nfc)
    sentences = _split_coordinated_device_moves(_split_evidence_sentences_with_flags(clauses), nfc)
    if not sentences:
        return None
    # Within the adopted span, the governing upcoming-utterance source or
    # unresolved interrogative persists across unrelated listener, guest, or
    # ambient actions until explicit reassignment, playback cancellation, or
    # a genuine live speech override.
    res = None
    # The antecedent of the next pronoun can be the bound device, an
    # explicitly separate device, or unresolved among several objects.
    adjacent = _DeviceReferent(None)
    for idx, (sent, is_q) in enumerate(sentences):
        # An explicit retraction of the preceding scene denies its events.
        # Ignore the retracted sentence before it can replace the bound source.
        if res and idx + 1 < len(sentences):
            following, question = sentences[idx + 1]
            if not question and _EVENT_RETRACTION_RE.fullmatch(following):
                continue
        if _DREAM_SETTING_RE.search(sent):
            # Preserve an independently asserted contrast outside the dream.
            parts = _SOURCE_CONTRAST_RE.split(sent)
            sent = " but ".join(part for part in parts if not _is_dream_framed_delivery(part))
            if not sent:
                continue
        prev_sent = sentences[idx - 1][0] if idx > 0 else ""
        allow_elliptic = bool(prev_sent and _UPCOMING_QUOTE_HEAD_RE.search(prev_sent))
        if res and res.get("prospective") and not is_q and _is_speech_withdrawn(sent, res["np"], nfc):
            res = {"kind": "unresolved"}
        event = _evaluate_sentence_quote_source(sent, nfc, is_question=is_q, prev_sentence=prev_sent)
        if event and event.get("scheduled") and res and res["kind"] == "media":
            continue
        if event and event.get("prospective"):
            step = re.search(r"\bforward\s+to\s+speak\b", sent, re.I)
            if _is_speech_withdrawn(sent[step.end():] if step else sent, event["np"], nfc):
                event = {"kind": "unresolved"}
        if event and event["kind"] not in _PLAYBACK_TRANSITIONS:
            res = event
            adjacent = _DeviceReferent(None)
            if (event["kind"] in {"media", "cancelled"} and event.get("np")
                    and not _mentions_competing_device(sent, event["np"], nfc)):
                adjacent = _DeviceReferent(True)
            continue
        # A transition acts on the existing source. An ambiguous or unrelated
        # action cannot make a previously competing device disappear.
        if event:
            # A pronoun in the transition may follow a second device in the
            # same sentence ("the television flickered and Vera muted it").
            if event["np"] is None:
                lead, found, _ = sent.rpartition(event["clause"])
                adjacent = _get_device_adjacency(lead if found else sent, res, nfc, adjacent)
            elif res and res.get("np") and not event.get("location") and _is_bare_demonstrative(event["np"]):
                # "That radio" takes the same antecedent as "it" when the
                # clause just before it names a device of that kind.
                lead, found, _ = sent.rpartition(event["clause"])
                has_lead = found and lead.strip() and not _FRONTED_TIME_RE.fullmatch(lead.lstrip())
                activity = _get_activity_device(lead if has_lead else prev_sent, nfc)
                if activity and activity["np"] and (
                        activity["np"]["tokens"][-1].casefold() == event["np"]["tokens"][-1].casefold()):
                    if has_lead:
                        adjacent = _get_device_referent(res, activity, nfc, adjacent)
                    event = dict(event, demonstrative=True)
            before = res
            referent = None
            if res and res["kind"] in {"media", "cancelled"} and res.get("np"):
                referent = _get_device_referent(res, event, nfc, adjacent)
            res = _apply_playback_transition(res, event, nfc, referent=referent)
            if res is not before:
                adjacent = _DeviceReferent(None)
                if referent and res["kind"] in {"media", "cancelled"}:
                    adjacent = referent
                    if len(res.get("other_devices", ())) > len(before.get("other_devices", ())):
                        adjacent = _DeviceReferent(False, (len(res["other_devices"]) - 1,))
            elif referent and _mentions_competing_device(sent, res["np"], nfc):
                adjacent = referent
            continue
        if (res and res["kind"] in {"media", "cancelled"} and res.get("np")
                and not _DEVICE_LABEL_DESCRIPTION.fullmatch(sent)):
            rival = _get_other_device_description(sent, res) if not is_q else None
            if rival:
                res = dict(res, other_devices=res.get("other_devices", ()) + (rival,))
            adjacent = _get_device_adjacency(sent, res, nfc, adjacent) if not is_q else _DeviceReferent(None)
        if not is_q and (actor := _get_live_override_actor(sent, nfc)):
            # A completed live takeover binds its named actor; the tag is checked
            # against that actor below. A bare pronoun actor stays unbound.
            res = None
            if actor["tokens"][-1].casefold() not in _SUBJECT_PRONOUNS | _TAG_OBJECT_PRONOUNS:
                res = {"kind": "live", "np": actor}
            elif tail and (tag_words := _extract_mixed_sibling_tag_subject(tail)):
                if not _quote_source_matches_tag(actor, tag_words, nfc):
                    res = {"kind": "unresolved"}
            adjacent = _DeviceReferent(None)
        elif not is_q and _clause_cancels_playback(sent, allow_elliptic=allow_elliptic):
            res = None
            adjacent = _DeviceReferent(None)
        elif res and res["kind"] == "cancelled" and _RESTART_WORDING_RE.search(sent):
            activity = _RESUMED_PERSONAL_ACTIVITY_RE.fullmatch(_FRONTED_TIME_RE.sub("", sent))
            if not (activity and _is_positive_mixed_sibling_speaker(
                    activity["actor"].split(), nfc, is_physical_vocal_verb=False, has_human_voice_manner=False)):
                res = {"kind": "unresolved"}
                adjacent = _DeviceReferent(None)
    if res is None:
        return None
    if res["kind"] in {"media", "unresolved"}:
        return "conflict"
    if res["kind"] == "cancelled":
        # A verified shutdown leaves no competing source for the next tag.
        return "conflict" if res.get("possible_completion") else "cleared"
    if res["kind"] == "live" and tail:
        tag_words = _extract_mixed_sibling_tag_subject(tail)
        if tag_words and not _quote_source_matches_tag(res["np"], tag_words, nfc):
            return "conflict"
        return "live"
    return None


def _resolve_named_term_evidence(context, term_tokens):
    """Bind label and person evidence to the complete reporting name."""
    nfc = _normalize_evidence_text(context)
    name = r"\s+".join(re.escape(word) for word in term_tokens)
    name_at = re.compile(rf"{name}(?![\w'-])", re.IGNORECASE)

    if not _has_named_inanimate_evidence(nfc, term_tokens):
        return "live"

    # This relative clause explicitly assigns the upcoming question to its
    # carrier. A directive with no such link can describe unrelated reading.
    carrier = re.search(r"\bread the (?P<head>\w+),? whose next "
                        r"(?:line|words?) (?:is|are) (?:a |the )?question[.! ]*$",
                        nfc, re.I)
    if carrier and _matches_noun_set(carrier["head"], _LOCAL_OBJECT_ANCHOR_NOUNS):
        return "inanimate"

    name_pre_appos_re = re.compile(
        r"\b(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{_EVIDENCE_WORD_PAT})\s+(?P<term>{name})(?![\w'-])",
        re.IGNORECASE,
    )
    name_post_appos_re = re.compile(
        rf"\b(?P<term>{name}),\s*"
        r"(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{_EVIDENCE_WORD_PAT})\s*,",
        re.IGNORECASE,
    )
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b",
                           _mask_nested_quote_spans(nfc), flags=re.I):
        sent = clause.strip()
        named_subject = name_at.match(sent)
        if named_subject:
            predicate = sent[named_subject.end():].strip()
            override = re.fullmatch(
                r"(?:switch(?:es|ed)?|turn(?:s|ed)?|shut[s]?)\s+"
                r"(?:off\s+(?P<before>.+?)|(?P<after>.+?)\s+off)\s+and\s+"
                r"(?:ask(?:s|ed)?|pos(?:e|es|ed)|voic(?:e|es|ed))\s+"
                r"(?:his|her|their)\s+own\s+question(?:\s+instead)?", predicate, re.I)
            if override:
                obj = override["before"] or override["after"]
                if obj.casefold() == "it" or _is_inanimate_governing_np(
                        _extract_governing_np(obj), ""):
                    return "live"
        cleaned = _EPONYM_CLAUSE_STRIP_RE.sub("", sent)
        for pattern in (name_pre_appos_re, name_post_appos_re,
                        _LOCAL_HUMAN_REFLEXIVE_RE):
            for match in pattern.finditer(cleaned):
                if not _matches_named_evidence(match, name_at):
                    continue
                if "role" in match.groupdict():
                    role_word = match["role"]
                    mod_toks = _CLAUSE_TOKEN_RE.findall(match.group("mods") or "")
                    if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                           or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS) for m in mod_toks):
                        continue
                    if (not _matches_noun_set(role_word, _HUMAN_ROLE_NOUNS)
                            and _is_non_human_role_word(role_word, nfc)):
                        continue
                pred_start = (match.end() if pattern is name_post_appos_re
                              else name_at.match(cleaned, match.start("term")).end())
                predicate = cleaned[pred_start:]
                prefix = cleaned[:match.start()].rstrip()
                invited = re.search(r"\b(?:listen to|look for|speak (?:with|to))$", prefix, re.I)
                # A reporting name inside a depiction is not the grammatical
                # subject of an independent assertion of presence.
                subject = not prefix or prefix.casefold() in {"now", "then"}
                active = re.match(
                    rf"\s+(?:(?:herself|himself)\s+)?(?:is here|entered|{_EMBODIED_LIVE_VERBS_PAT})\b",
                    predicate, re.I)
                if (invited or (subject and active)) and not _DISTANT_PERSON_RE.search(predicate):
                    return "live"
    return "inanimate"


def _role_modifiers_match(target_mods, mention_mods):
    """True when `mention_mods` is compatible with the complete `target_mods` phrase.

    Compares the full trailing modifier sequence closest to the head noun so
    roles sharing a trailing modifier (`day shift porter` vs `night shift
    porter`, `west wing guard` vs `east wing guard`) stay distinct, while a
    bare mention or an extra leading descriptive adjective (`tall night shift
    porter` vs `night shift porter`) remains conservatively compatible.
    """
    if not target_mods or not mention_mods:
        return True
    shared = min(len(target_mods), len(mention_mods))
    return tuple(target_mods[-shared:]) == tuple(mention_mods[-shared:])


def _preceding_modifiers_at(text, pos, limit=6):
    """Collect up to `limit` non-boundary modifier tokens immediately before `pos`."""
    prefix = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", text[:pos])[-1]
    toks = _CLAUSE_TOKEN_RE.findall(prefix)
    mods = []
    for tok in reversed(toks):
        tok_cf = tok.casefold()
        if tok_cf in _NP_BOUNDARY_WORDS or _strip_possessive(tok) is not None:
            break
        if (tok.isascii() and tok.isdigit()) or tok_cf in _NUMBER_WORDS:
            continue
        mods.append(tok_cf)
        if len(mods) >= limit:
            break
    return tuple(reversed(mods))


def _matches_depicted_role(text, start_pos, target_stem, distinct_mods):
    """Match the depicted NP against the independently attested reporting role."""
    tail = text[start_pos:]
    # Stop at the first clause punctuation delimiter.
    clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", tail, 1)[0]
    tokens = _CLAUSE_TOKEN_RE.findall(clause)
    if not tokens:
        return False
    idx = 0
    if tokens[idx].casefold() in _PREDET_QUANTIFIERS:
        idx += 1
        if idx + 1 < len(tokens) and tokens[idx].casefold() == "of":
            idx += 1
    if idx < len(tokens) and tokens[idx].casefold() in (_DISPLAYED_DETERMINERS | _POSTDET_QUANTIFIERS):
        idx += 1
    # Walk up to 10 numerals/modifiers/nouns within the NP before a boundary or verb.
    np_words = []
    for tok in tokens[idx:idx + 10]:
        tok_cf = tok.casefold()
        if _strip_possessive(tok) is not None:
            break
        if (tok.isascii() and tok.isdigit()) or tok_cf in _NUMBER_WORDS:
            continue
        if tok_cf in _NP_BOUNDARY_WORDS:
            break
        if _canonical_role_stem(tok_cf, {target_stem}) is not None:
            return _role_modifiers_match(distinct_mods, np_words)
        np_words.append(tok_cf)
    return False


def _role_mentions_in_clause(clause, target_stem):
    """Yield `(mods, after_text)` for each mention of `target_stem` in `clause`."""
    for match in _CLAUSE_TOKEN_RE.finditer(clause):
        if _canonical_role_stem(match.group(), {target_stem}) is not None:
            yield _preceding_modifiers_at(clause, match.start()), clause[match.end():]


def _split_evidence_clauses(sentence):
    """Split `sentence` into left-to-right clauses for referent-scoped evidence."""
    fronted = _ROLE_FRONTED_SUBORDINATE_RE.match(sentence.strip())
    seeds = (
        [fronted.group("sub_body").strip(), fronted.group("main").strip()]
        if fronted else [sentence.strip()]
    )
    clauses = []
    for seed in seeds:
        for part in _ROLE_CLAUSE_SPLIT_RE.split(seed):
            cleaned = part.strip(" ,")
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _has_depiction_location_for_mention(clause, after_stripped, target_stem, distinct_mods, media):
    """True when a depiction-location PP binds this role or its reporting predicate to artwork."""
    location = _DEPICTION_LOCATION_RE.match(clause)
    if location and _matches_depicted_role(clause, location.end(), target_stem, distinct_mods):
        return True
    if _DEPICTION_POST_SUBJECT_LOC_RE.match(after_stripped):
        return True
    for loc_match in _DEPICTION_LOCATION_SEARCH_RE.finditer(after_stripped):
        before_loc = after_stripped[:loc_match.start()]
        if _DEPICTION_LOC_NEGATED_RE.search(before_loc):
            continue
        local_pred = _DEPICTION_COORD_VERB_SPLIT_RE.split(before_loc)[-1].strip(" ,")
        if local_pred and (
            _DEPICTION_EMBODIED_PRED_RE.match(local_pred)
            or _DEPICTION_SPEECH_PRED_RE.match(local_pred)
        ):
            return True
    for loc_match in _DEPICTION_SPEECH_ORIGIN_SEARCH_RE.finditer(after_stripped):
        medium = loc_match["medium"]
        if medium and medium.casefold() not in media:
            continue
        before_loc = after_stripped[:loc_match.start()]
        if _DEPICTION_LOC_NEGATED_RE.search(before_loc):
            continue
        local_pred = _DEPICTION_COORD_VERB_SPLIT_RE.split(before_loc)[-1].strip(" ,")
        if not local_pred:
            continue
        if _DEPICTION_SPEECH_PRED_RE.match(local_pred):
            return True
        if (loc_match.group("prep").casefold() in {"in", "inside", "within"}
                and _DEPICTION_STATIC_POSTURE_PRED_RE.match(local_pred)):
            return True
    return False


def _resolve_role_referent_evidence(context, target_stem, target_mods, *,
                                    is_polysemous, is_trailing=False):
    """Resolve referent-bound `(explicit_print, depicted, live)` for `(target_stem, target_mods)`."""
    if not context:
        return False, False, False
    nfc = _normalize_evidence_text(context)
    non_live_mod_set = _POLYSEMOUS_NON_LIVE_PREFIXES if is_polysemous else _NON_LIVE_MODIFIERS
    target_has_live_mod = any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in target_mods)

    explicit_print = False
    depicted_direct = False
    depicted_external_object = False
    live_evidence = False
    separate_live_subject = False
    seen_target_in_prev_sent = False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(nfc) if s.strip()]
    # Only distinguish modified roles when a separate non-depiction clause puts
    # the complete reporting mention in subject position with a live predicate.
    # Location evidence only uses media introduced by a depiction predicate.
    media = {m["head"].casefold() for sentence in sentences
             if (m := _DEPICTING_SUBJECT_RE.match(sentence))}
    distinct_mods = ()
    if target_mods:
        for sentence in sentences:
            for clause in _split_evidence_clauses(sentence):
                if (_DEPICTION_VERB_TRIGGER_RE.search(clause)
                        or _DEPICTION_LOCATION_RE.match(clause.strip())
                        or _CARRIER_PREP_TRIGGER_RE.search(clause)
                        or _DISTANT_PERSON_RE.search(clause)
                        or _IDIOMATIC_STOOD_TO_RE.search(clause)):
                    continue
                for mods, after in _role_mentions_in_clause(clause, target_stem):
                    if (len(mods) >= len(target_mods)
                            and mods[-len(target_mods):] == target_mods
                            and not any(_matches_noun_set(m, non_live_mod_set) for m in mods)):
                        after_s = after.lstrip()
                        if _has_depiction_location_for_mention(clause, after_s, target_stem, (), media):
                            continue
                        if re.match(
                                rf"^(?:(?:himself|herself|themselves)\s+)?"
                                rf"(?:{_EMBODIED_LIVE_VERBS_PAT}|is\s+here|was\s+here|shut|closed)\b",
                                after_s, re.IGNORECASE):
                            distinct_mods = target_mods
                            break
                if distinct_mods:
                    break
            if distinct_mods:
                break
    for sent in sentences:
        sent_mentions_target = False
        sent_has_depiction = False
        sent_has_print = False

        # Check separate-sentence human pronoun coreference (`Listen to the museum guide. She has...`)
        if seen_target_in_prev_sent and re.match(r"^(?:She|He)\b", sent):
            live_evidence = True

        if seen_target_in_prev_sent and re.match(
                r"^It\s+(?:is|was)\s+(?:a|an)\s+(?:\w+\s+){0,2}"
                r"(?:leaflet|brochure|flyer|sheet|handout|booklet)\b", sent, re.I):
            explicit_print = True

        # Split contrastive/coordinated clauses and evaluate depiction/print/live
        # evidence per governing clause so a first-conjunct depiction does not
        # suppress a physical speaker stepping past it in the next conjunct.
        clauses = _split_evidence_clauses(sent)
        clause_has_non_live_mod = []
        clause_has_live_mod = []
        for clause in clauses:
            clause_has_depiction = False
            clause_has_print = False
            c_non_live = False
            c_live = False

            # Check depiction verb triggers (`The comic depicts the three tall young apprentices...`)
            subject = _DEPICTING_SUBJECT_RE.match(clause)
            if subject and _matches_depicted_role(clause, subject.end(), target_stem, distinct_mods):
                depicted_direct = True
                clause_has_depiction = True
            for m in _DEPICTION_VERB_TRIGGER_RE.finditer(clause):
                if _matches_depicted_role(clause, m.end(), target_stem, distinct_mods):
                    depicted_direct = True
                    clause_has_depiction = True

            # Check visual speech carrier triggers (`speech bubble for ...`, `portrait of the nurse`)
            for m in _CARRIER_PREP_TRIGGER_RE.finditer(clause):
                if _matches_depicted_role(clause, m.end(), target_stem, distinct_mods):
                    if re.fullmatch(_EXTERNAL_DEPICTION_CARRIER_PAT, m.group("carrier"), re.IGNORECASE):
                        depicted_external_object = True
                    else:
                        depicted_direct = True
                    clause_has_depiction = True

            # Check possessive speech carrier (`the nurse's speech bubble`,
            # `the night shift porter's speech bubble`)
            for m in _POSSESSIVE_CARRIER_RE.finditer(clause):
                if _canonical_role_stem(m.group("role"), {target_stem}) is not None:
                    poss_mods = _preceding_modifiers_at(clause, m.start("role"))
                    if _role_modifiers_match(distinct_mods, poss_mods):
                        depicted_direct = True
                        clause_has_depiction = True

            # Check polysemous read vs listen verbs (`Read the museum guide`, `Listen to the museum guide`)
            if is_polysemous:
                for m in _POLYSEMOUS_READ_VERB_RE.finditer(clause):
                    np_toks = m.group("np").split()
                    if np_toks and _canonical_role_stem(np_toks[-1], {target_stem}) is not None:
                        if _role_modifiers_match(distinct_mods, tuple(w.casefold() for w in np_toks[:-1])):
                            explicit_print = True
                            clause_has_print = True
                for m in _POLYSEMOUS_LISTEN_VERB_RE.finditer(clause):
                    np_toks = m.group("np").split()
                    if np_toks and _canonical_role_stem(np_toks[-1], {target_stem}) is not None:
                        np_mods = tuple(w.casefold() for w in np_toks[:-1])
                        if (_role_modifiers_match(target_mods, np_mods)
                                and not any(_matches_noun_set(w, non_live_mod_set) for w in np_mods)):
                            live_evidence = True
                            sent_mentions_target = True

            for mods, after in _role_mentions_in_clause(clause, target_stem):
                compatible_target = _role_modifiers_match(target_mods, mods)
                compatible_distinct = _role_modifiers_match(distinct_mods, mods)
                if compatible_target:
                    sent_mentions_target = True
                after_stripped = after.lstrip()
                has_nl_mod = any(_matches_noun_set(m, non_live_mod_set) for m in mods)
                has_lv_mod = any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in mods)

                # Copular or appositive print identification (`The guide was only a booklet`,
                # `the museum guide, a printed booklet`, `Consult the museum guide; it is a folded brochure`)
                cop = _COPULAR_PRINT_PREDICATE_RE.match(after_stripped)
                if cop:
                    cop_words = cop.group("np").split()
                    head = re.split(r"\s+(?:who|which|whose|that|and|with|beside|listing)\b",
                                    " ".join(cop_words), flags=re.I)[0].split()[-1]
                    if compatible_target and (_matches_noun_set(head, _HUMAN_ROLE_NOUNS)
                                              or "who" in cop_words):
                        live_evidence = True
                    if compatible_distinct and (
                            _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS) or head in {
                                "leaflet", "handout", "sheet", "flyer"}):
                        if not target_has_live_mod or not has_nl_mod:
                            explicit_print = True
                            clause_has_print = True

                # Strict passive non-live predicate (`The audio guide is muted`, `... is printed`)
                if compatible_distinct and re.match(
                        rf"^(?:is|was|are|were)\s+{_STRICT_NON_LIVE_PREDICATE_PAT}",
                        after_stripped, re.IGNORECASE):
                    if not target_has_live_mod or not has_nl_mod:
                        explicit_print = True
                        clause_has_print = True

                # Surface/depiction passive (`was painted onto a board with a speech bubble`),
                # NOT body paint (`was painted blue for the parade`).
                if compatible_distinct and _SURFACE_DEPICTION_PREDICATE_RE.match(after_stripped):
                    depicted_direct = True
                    clause_has_depiction = True

                if compatible_distinct and has_nl_mod:
                    c_non_live = True
                if compatible_target and has_lv_mod and not has_nl_mod:
                    c_live = True

                # Depiction location bound to this role or its reporting predicate
                if compatible_distinct and _has_depiction_location_for_mention(
                        clause, after_stripped, target_stem, distinct_mods, media):
                    depicted_direct = True
                    clause_has_depiction = True

                # Independent active/embodied clause with this role as subject
                if (compatible_target and not has_nl_mod
                        and not clause_has_depiction and not clause_has_print
                        and not _DISTANT_PERSON_RE.search(clause)
                        and not _IDIOMATIC_STOOD_TO_RE.search(clause)):
                    if re.match(rf"^(?:{_EMBODIED_LIVE_VERBS_PAT}|shut|closed)\b", after_stripped, re.IGNORECASE):
                        if _DEPICTION_SPEECH_RESET_RE.search(after_stripped):
                            depicted_direct = False
                        live_evidence = True
                        separate_live_subject = True
                    elif re.match(r"^(?:is|was)\s+here\b", after_stripped, re.IGNORECASE):
                        live_evidence = True
                        separate_live_subject = True
            sent_has_depiction = sent_has_depiction or clause_has_depiction
            sent_has_print = sent_has_print or clause_has_print
            clause_has_non_live_mod.append(c_non_live)
            clause_has_live_mod.append(c_live)

        # Contrastive entity disambiguation: a non-live modified NP in one clause
        # contrasted via while/whereas/but against a live-modified NP in another
        # clause (`The printed guide ... while our tour guide held the pass`)
        # refers to a separate object, not the live speaker.
        any_nl = any(clause_has_non_live_mod)
        any_lv = any(clause_has_live_mod)
        if any_nl and not (len(clauses) > 1 and any_lv):
            if not target_has_live_mod:
                explicit_print = True
                sent_has_print = True
        if any_lv and not sent_has_print:
            live_evidence = True

        sent_has_competing_human = any(
            _canonical_role_stem(tok, _HUMAN_ROLE_NOUNS) not in (None, target_stem)
            for tok in _CLAUSE_TOKEN_RE.findall(sent)
        )
        seen_target_in_prev_sent = (
            sent_mentions_target and not sent_has_print
            and not sent_has_depiction and not sent_has_competing_human
        )

    # Trailing neuter copular print contradiction for polysemous speaker (`It was only a booklet.`)
    if is_trailing and is_polysemous and not live_evidence:
        for sent in sentences[:1]:
            m = re.match(
                r"^It\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?(?:a|an|the)\s+"
                rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
                sent, re.IGNORECASE,
            )
            if m and any(_matches_noun_set(w, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                         or _matches_noun_set(w, _NON_LIVE_MODIFIERS)
                         for w in m.group("np").split()):
                explicit_print = True

    # Depiction resolution: an external depiction (`portrait of the nurse`,
    # `statue of the guard`) does not poison a separate live sentence where
    # the live person acts (`The nurse caught it...`, `The guard walked past it...`).
    depicted = depicted_direct or (depicted_external_object and not separate_live_subject)
    if target_has_live_mod and live_evidence and not explicit_print:
        depicted = False
    return explicit_print, depicted, live_evidence


def _resolve_addressee_presence(trailing, recipient_stem, recipient_mods, *, physical=False):
    present = physical or any(m in _CO_PRESENCE_MODIFIERS for m in recipient_mods)
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b",
                           _normalize_evidence_text(trailing or ""), flags=re.I):
        for mods, after in _role_mentions_in_clause(clause, recipient_stem):
            if mods and (not recipient_mods or mods != recipient_mods):
                continue
            predicate = re.split(r"\band (?:an?|the|another)\b", after, maxsplit=1, flags=re.I)[0]
            if _DISTANT_PERSON_RE.search(predicate):
                return False
            if (not _IDIOMATIC_STOOD_TO_RE.search(predicate)
                    and re.match(rf"^\s*{_POSTURE_VERBS_PAT}\b", predicate, re.I)
                    and _CO_PRESENCE_PHRASE_RE.search(predicate)):
                present = True
    return present


_ROLE_REPORT_LEAD_ADV_RE = re.compile(
    r"^(?:(?:then|now|instead|next|finally|meanwhile)\s*,?\s*)+",
    re.IGNORECASE,
)
_ROLE_REPORT_COMPETING_SPEECH_RE = re.compile(
    rf"\b(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|asking|say|says|said|saying|"
    r"speak|speaks|spoke|speaking|tell|tells|told|telling|"
    r"pose|poses|posed|utter|utters|uttered|voice|voices|voiced|"
    r"interject|interjects|interjected|chime\s+in|cut\s+in|break\s+in|pipe\s+up|"
    r"read\s+aloud|reads\s+aloud|read\s+out|reads\s+out)\b",
    re.IGNORECASE,
)
_ROLE_REPORT_QUOTE_NP = (
    rf"(?:(?:the|this)\s+(?:(?:next|following|upcoming)\s+)?(?:spoken\s+)?{_UPCOMING_QUOTE_HEAD}"
    rf"|(?:his|her|their)\s+own\s+{_UPCOMING_QUOTE_HEAD}"
    rf"|what\s+follows|it)"
)
_ROLE_REPORT_PERSONAL_PAT = (
    r"(?:(?:live\s+)?(?:in\s+person|face[- ]to[- ]face)|herself|himself|themselves|personally)"
)
_ROLE_REPORT_SUBJECT = (
    rf"(?P<subject>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,7}}?)"
    rf"(?:\s+(?:in|inside|within)\s+(?P<location>{_DEPICTION_LANDMARK_NP}))?"
)
_ROLE_REPORT_SPEAKER_RE = re.compile(
    rf"{_ROLE_REPORT_SUBJECT}"
    rf"(?:\s+(?P<outside>(?:outside|beside|near|in\s+front\s+of|across\s+from)\s+{_DEPICTION_LANDMARK_NP}))?",
    re.I,
)
_ROLE_PREDICATE_MODIFIER_RE = re.compile(
    rf"(?<!\S)(?:for\s+{_DURATION}|{_TAG_ADVERBIAL_PHRASE}|{_CONJUNCT_ADVERB}|{_DEGREE_MODIFIER})\Z", re.I,
)
_ROLE_EVENT_NP = rf"(?:the|this|that)\s+{_EVIDENCE_WORD_PAT}"
_ROLE_REPORT_ADJUNCT = (
    rf"(?:during\s+{_ROLE_EVENT_NP}|without\s+(?:pausing|hesitation)"
    r"|with\s+(?:(?:great|obvious)\s+)?(?:care|delight))"
)
_ROLE_REPORT_ADJUNCT_RE = re.compile(rf"(?<!\S){_ROLE_REPORT_ADJUNCT}\Z", re.I)
_ROLE_REPORT_PREDICATE_RE = re.compile(
    r"(?<!\S)"
    r"(?:(?P<pre_personal>herself|himself|themselves)\s+)?"
    r"(?:(?P<modal>will|shall)\s+)?"
    r"(?:(?P<mid_personal>personally)\s+)?"
    r"(?:asks?|asked|poses?|posed|says?|said|speaks?|spoke|voices?|voiced)\s+"
    rf"(?:(?P<addressee>me|us|him|her|them)\s+)?{_ROLE_REPORT_QUOTE_NP}"
    r"(?:\s+to\s+(?:me|us|him|her|them))?"
    rf"(?:(?:,?\s+)(?P<personal>{_ROLE_REPORT_PERSONAL_PAT})"
    rf"(?:\s+{_ROLE_REPORT_PERSONAL_PAT})?)?"
    rf"(?:\s+(?P<adjunct>{_ROLE_REPORT_ADJUNCT}))?\Z",
    re.IGNORECASE,
)


_ROLE_REPORT_ACTIVITY_RE = re.compile(
    rf"(?:{_DEGREE_MODIFIER}\s+)*"
    rf"(?:(?:pointing|looking|gesturing|nodding|waving)\s+(?:at|to|towards?)|[^\W\d_]+ing)\s+"
    rf"{_DEPICTION_LANDMARK_NP}"
    rf"(?:\s+(?:at|beside|behind|in|inside|within|under|on|near)\s+{_DEPICTION_LANDMARK_NP}){{0,3}}"
    rf"(?:\s+{_LY_MODIFIER})*",
    re.I,
)


# A directed gesture takes a landmark as its object. Location modifiers
# inside that object do not locate the subject of a coordinated report.
_ROLE_DIRECTED_GESTURE_RE = re.compile(
    rf"{_ROLE_REPORT_SUBJECT}\s+(?:point(?:s|ed)?|gestur(?:e|es|ed)|"
    rf"look(?:s|ed)?|nod(?:s|ded)?|wav(?:e|es|ed))\s+(?:at|to|towards?)\s+"
    rf"{_DEPICTION_LANDMARK_NP}(?:\s+(?:in|inside|within|on)\s+{_DEPICTION_LANDMARK_NP})*",
    re.I,
)
# Adverbs can flank an explicit negation. Keep its copula and complement
# together so that a denial involving a third person cannot cancel this pair.
_ROLE_IDENTITY_ADVERB = rf"(?=(?:{_LY_MODIFIER}|{_CONJUNCT_ADVERB}) ){_EVIDENCE_WORD_PAT}"
_ROLE_NEGATION = rf"(?: (?:{_ROLE_IDENTITY_ADVERB} )*(?:not|never|no longer)|n['’]t) (?:{_ROLE_IDENTITY_ADVERB} )*"
_ROLE_ASSERTED_PAIR_ADV_PAT = (
    r"(?:(?:in fact|in reality|actually|really|indeed|clearly|plainly|simply|still|now) )*"
)
_ROLE_PAIR_CORRECTION_RE = re.compile(
    rf"(?:are|were)(?:{_ROLE_NEGATION}(?:one and )?the same person"
    rf"| {_ROLE_ASSERTED_PAIR_ADV_PAT}(?:two )?(?:different|distinct|separate) (?:people|persons))(?=\s|$)"
)
_ROLE_CORRECTION_LEAD_RE = re.compile(r"^(?:in fact|actually|in reality)\s*,?\s+", re.I)
_ROLE_PLACE_ADJUNCT_RE = re.compile(
    rf"^(?:at|on|in|inside|outside|near|by|under|beside|between|before|after|during|as of)\s+"
    rf"(?P<landmark>(?:{'|'.join(sorted(_DISPLAYED_DETERMINERS | {'its'}))})\s+"
    rf"{_LANDMARK_NOMINAL}),?\s+(?=the\s|an?\s|both\s)", re.I,
)
# A reporting subject can follow a free adverb, but an identity assertion
# cannot discard its modality ("hypothetically, A was B"). Admit only a
# bounded temporal complement before the subject of an identity claim.
_ROLE_IDENTITY_TIME_RE = re.compile(
    rf"^(?:at|by|before|after|during|on|as of)\s+"
    rf"{_EVIDENCE_WORD_PAT},?\s+", re.I,
)
# Calendar names form a closed class. Keep the entire qualifier attached
# unless it supplies a time for the matrix assertion.
_WEEKDAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_CALENDAR_TIME = rf"{_WEEKDAY}(?: (?:morning|afternoon|evening|night))?"
_ROLE_ASSERTION_TIME_RE = re.compile(
    rf"^(?:(?:{_DURATION}\s+)?(?:before|after)\s+{_ROLE_EVENT_NP},"
    rf"|(?:during|as of)\s+{_ROLE_EVENT_NP},"
    rf"|following\s+(?:the|this|that)\s+{_EVIDENCE_WORD_PAT}ing,"
    rf"|in the presence of both\s+{_EVIDENCE_WORD_PAT},"
    rf"|(?:on|by|before|after|as of)\s+{_CALENDAR_TIME},?"
    r"|(?:at|by|before|after|as of)\s+"
    r"(?:dawn|daybreak|sunrise|noon|midday|sunset|dusk|nightfall|midnight),?)\s+", re.I,
)
_ROLE_FREQUENCY_ADVERBS = frozenset({"always", "frequently", "often", "rarely", "regularly", "seldom", "usually"})

_ROLE_SUBJECT_ADJUNCT_RE = re.compile(
    rf"^(?:(?:at|on|in|before|after|by|during|as of)\s+{_EVIDENCE_WORD_PAT}(?:(?:\s+{_EVIDENCE_WORD_PAT})*,)?"
    rf"|(?:together|{_CONJUNCT_ADVERB}|{_LY_MODIFIER}),?)\s+", re.I,
)


_MEASURED_TEMPORAL_BOUNDARY_RE = re.compile(
    rf"\b{_TIME_UNIT}\s+(?=before\b|after\b)",
    re.I,
)


def _get_role_report_fronted_clause(statement):
    fronted = _FRONTED_SUBORDINATE_RE.match(statement)
    if fronted:
        return fronted
    # A measured time phrase can be arbitrarily compound. Anchor at its
    # right edge inside the introductory clause, then parse the same boundary.
    intro, comma, _ = statement.partition(",")
    if comma and (edge := _MEASURED_TEMPORAL_BOUNDARY_RE.search(intro)):
        return _FRONTED_SUBORDINATE_RE.match(statement[edge.end():])
    return None


_ROLE_SUBJECT_HEADS = _HUMAN_ROLE_NOUNS | (_OTHER_TITLE_PREFIXES - _NP_BOUNDARY_WORDS)


def _get_quantified_subject_words(words):
    if len(words) >= 4 and [w.casefold() for w in words[:3]] == ["a", "pair", "of"]:
        return ["both", *words[3:]] if _is_plural_human_form(words[-1].casefold()) else None
    return words


_ROLE_OBJECT_START = (_DISPLAYED_DETERMINERS | _PREDET_QUANTIFIERS | _POSTDET_QUANTIFIERS
                      | _TAG_OBJECT_PRONOUNS | _NUMBER_WORDS | {"it"})


def _is_bare_verb_complement(words, start):
    """Can the remaining phrase be the object or location of the preceding verb?"""
    if len(words) - start > 5:
        return False
    tail = [word.casefold() for word in words[start:]]
    # An adverb and participle can jointly modify the object head. Keep
    # that constituent together when looking for an independent finite verb.
    if len(tail) >= 3 and re.fullmatch(_LY_MODIFIER, tail[0]) and tail[1].endswith(("ed", "en")):
        tail = tail[2:]
    if any(word.endswith("ed") or _CLAUSE_VERB_STOP_RE.fullmatch(word)
           or _SUBJECT_MODAL_RE.match(word) or word in {"are", "were"} for word in tail):
        return False
    if tail[0] in _NP_POST_MODIFIER_STOPS:
        return True
    if (len(tail) >= 3 and _has_plural_object_ending(tail[0])
            and tail[1] in {"by", "near", "beneath", "beside"}
            and _parse_subject_np(tail[2:])):
        return True
    # The existing quantified-NP parser checks the whole bare plural object
    # ("old doors") before the candidate verb is excluded from the subject.
    if not _is_plural_human_form(tail[-1]):
        return False
    obj = _parse_subject_np(["both", *words[start:]])
    return bool(obj and obj["kind"] == "np")


_ROLE_SUBJECT_STOPS = (
    _NP_POST_MODIFIER_STOPS | _NON_SUBJECT_TAG_WORDS | _PREDET_QUANTIFIERS
    | _POSTDET_QUANTIFIERS | {"sometimes"}
)
_FLOATED_QUANTIFIERS = _PREDET_QUANTIFIERS | {"each"}


def _has_plural_object_ending(word):
    # English base verbs can end in -ss or -us (pass, focus). Their final
    # letter alone does not mark a plural nominal.
    return _is_plural_human_form(word) and not word.endswith(("ss", "us", "is"))


def _starts_role_object(words):
    if not words:
        return False
    first = words[0].casefold()
    if first in _FLOATED_QUANTIFIERS:
        # A standalone quantifier and its partitive ("both of them") are
        # pronominal objects. A determined object can also precede a PP.
        if len(words) == 1 or words[1].casefold() == "of":
            return True
        # The quantified NP ends before a relative, PP or participial
        # postmodifier. Confirm the nominal head on that boundary; an
        # -ing word can also precede the head ("both loading ramps").
        for end in range(2, min(len(words), 6) + 1):
            if end < len(words):
                following = words[end].casefold()
                # A reduced passive relative needs a nominal head on its
                # left and a complement on its right ("doors reserved for residents").
                passive = False
                agent_phrase = (end + 2 < len(words) and words[end + 1].casefold() == "by"
                                and _has_plural_object_ending(words[end - 1].casefold()))
                if ((following.endswith(("ed", "en")) or agent_phrase) and end + 2 < len(words)
                        and words[end + 1].casefold() in {"by", "for", "to", "at", "in", "on", "from", "with"}):
                    complement = _parse_subject_np(words[end + 2:])
                    passive = (bool(complement and complement["kind"] in {"np", "proper_name", "pronoun", "bare_role"})
                               or _is_bare_verb_complement(words, end + 2))
                if following not in _NP_POST_MODIFIER_STOPS and not following.endswith("ing") and not passive:
                    continue
            obj = _parse_subject_np(words[:end])
            if (obj and obj["kind"] == "np"
                    and (first != "each" or not _is_plural_human_form(obj["head"]))
                    and (first != "both" or _has_plural_object_ending(obj["head"]))
                    and obj["head"] not in _NP_BOUNDARY_WORDS
                    and not obj["head"].endswith("ed")
                    and not _CLAUSE_VERB_STOP_RE.fullmatch(obj["head"])):
                return True
        return False
    return first in _ROLE_OBJECT_START or first.isdecimal()


def _get_leading_person_np(words):
    """Keep the complete person phrase up to its coordination or predicate."""
    best = (0, False)
    for end in range(1, min(len(words) - 1, 6) + 1):
        word = words[end - 1]
        following = words[end].casefold()
        if best[0] and (word.casefold() in _ROLE_SUBJECT_STOPS
                        or _CLAUSE_VERB_STOP_RE.fullmatch(word)):
            break
        np = _parse_subject_np(_get_quantified_subject_words(words[:end]) or ())
        if not np:
            continue
        if np["kind"] in {"proper_name", "office_title_name"}:
            if words[0].casefold() in _PREDET_QUANTIFIERS or _is_evidence_upper_initial(words[end]):
                continue
            return end, False
        if np["kind"] == "bare_role":
            return end, True
        if np["kind"] == "np":
            plural = _is_plural_human_form(np["head"])
            # A transitive predicate followed by its object delimits even
            # an unlisted subject head. The coordination also delimits its left NP.
            takes_object = (following not in _ROLE_SUBJECT_STOPS
                            and not re.fullmatch(_LY_MODIFIER, following)
                            and _starts_role_object(words[end + 1:]))
            # A floated quantifier introduces the predicate even when the
            # preceding NP ends in a title absent from the role vocabulary.
            if (following == "and" or following in _FLOATED_QUANTIFIERS or takes_object
                    or (following in _ROLE_FREQUENCY_ADVERBS and end + 2 < len(words)
                        and (_starts_role_object(words[end + 2:])
                             or _is_bare_verb_complement(words, end + 2)))):
                return end, plural
            quantified = plural and (np["num_val"] or np["predet"])
            if quantified or _matches_noun_set(np["head"], _ROLE_SUBJECT_HEADS):
                if best[0] and _is_bare_verb_complement(words, end):
                    break
                best = end, plural
    return best


def _get_role_statement_body(statement, *, identity_claim=False):
    place = _ROLE_PLACE_ADJUNCT_RE.match(statement)
    if not place and not identity_claim:
        # A nested landmark can precede the coordinated subject. Strip the
        # whole PP only when an explicit subject follows its complement.
        place = re.match(rf"^(?:beside|near|behind|beneath)\s+(?P<landmark>{_DEPICTION_LANDMARK_NP})"
                         rf"\s+(?:to|of)\s+{_DEPICTION_LANDMARK_NP}\s+(?=the\s)", statement, re.I)
    if place and not _NP_BOUNDARY_WORDS.intersection(place["landmark"].casefold().split()[1:]):
        return statement[place.end():]
    if identity_claim:
        return _ROLE_IDENTITY_TIME_RE.sub("", statement)
    adjunct = _ROLE_SUBJECT_ADJUNCT_RE.match(statement)
    if adjunct and _has_explicit_clause_subject(statement[adjunct.end():]):
        return statement[adjunct.end():]
    return statement


def _get_plural_role_subject(statement, disputed_pair=frozenset()):
    words = _get_role_statement_body(statement).split()
    end, plural = _get_leading_person_np(words)
    if end and words[end].casefold() == "and":
        second, _ = _get_leading_person_np(words[end + 1:])
        if second:
            stop = end + 1 + second
            members = (" ".join(words[:end]).casefold(), " ".join(words[end + 1:stop]).casefold())
            # "nurse both guard dogs" admits two bindings: nurse can close
            # a title before "both guard", or govern "both guard dogs".
            # If a distinction could refer to the asserted pair, preserve
            # that reading for the correction. This cannot establish identity.
            if stop + 2 < len(words) and words[stop + 1].casefold() in _FLOATED_QUANTIFIERS:
                verb = words[stop + 2].casefold()
                bare_predicate = stop + 3 == len(words) and not _is_plural_human_form(verb)
                takes_complement = stop + 3 < len(words) and _is_bare_verb_complement(words, stop + 3)
                if (verb not in _ROLE_SUBJECT_STOPS and not _has_plural_object_ending(verb)
                        and (bare_predicate or takes_complement)):
                    extended = (members[0], " ".join(words[end + 1:stop + 1]).casefold())
                    if set(extended) == disputed_pair:
                        members, stop = extended, stop + 1
            # A past-tense predicate can also premodify a bare object:
            # "guard polished tools". Keep either exact title in focus for
            # a subsequent distinction when both complete readings fit.
            if members[0] in disputed_pair and members[1] not in disputed_pair:
                for role in disputed_pair - {members[0]}:
                    title = role.split()
                    other = end + 1 + len(title)
                    shorter, longer = sorted((stop, other))
                    if (longer == shorter + 1 and len(title) >= 2
                            and [w.casefold() for w in words[end + 1:other]] == title
                            and longer + 1 < len(words)
                            and words[longer].casefold().endswith(("ed", "en"))
                            and _is_plural_human_form(words[-1].casefold())
                            and _is_bare_verb_complement(words, longer + 1)):
                        obj = _parse_subject_np(["both", *words[longer:]])
                        if obj and obj["kind"] == "np":
                            members, stop = (members[0], role), other
            return members, " ".join(words[stop:]).casefold()
    if plural:
        return (" ".join(words[:end]).casefold(),), " ".join(words[end:]).casefold()
    return None


def _is_role_pair_description(description, pair):
    """Resolve a definite pair description against the heads and modifiers of both members."""
    words = description.split()
    if words[:2] not in (["the", "two"], ["the", "2"]) and words[0] != "both":
        return False
    parsed = _parse_subject_np(words)
    if not parsed or parsed["kind"] != "np":
        return False
    head = _canonical_role_stem(parsed["head"], _ROLE_SUBJECT_HEADS)
    suffix = [*parsed["modifiers"], head]
    return all(role.split()[-len(suffix):] == suffix for role in pair)


_ROLE_DENIAL_LOCAL_LEAD_RE = re.compile(
    r"^(?:here|today|now|locally|tonight|nowadays|"
    r"this\s+(?:morning|afternoon|evening|week|shift|time)|"
    rf"(?:on|in)\s+this\s+{_EVIDENCE_WORD_PAT}),?\s+",
    re.IGNORECASE,
)
_ROLE_NAMED_TEAM_PAT = rf"the (?:{_EVIDENCE_WORD_PAT} ){{1,3}}team"
_ROLE_TEAM_PAT = rf"(?P<team>(?:this|our|that) team|{_ROLE_NAMED_TEAM_PAT})"
_ROLE_TEAM_PREP_PAT = r"(?:on|in|for(?: (?:members|players|staff|personnel|people) of)?|among)"
_ROLE_CURRENT_TEAM_RE = re.compile(
    r"^(?:(?:here|today|now|right now|currently),?\s+)?"
    r"(?:(?:we(?:'re|’re| are)|i(?:'m|’m| am)) (?:(?:on|in|with|part of|a member of|members? of) )?"
    r"|(?:we|i) (?:(?:now|currently) )?(?:play (?:for|on)|belong to|represent|serve (?:on|in)|work (?:on|for|in)) "
    rf"|(?:this|our team) is )(?P<team>{_ROLE_NAMED_TEAM_PAT})"
    r"(?:\s+(?:today|now|right now|currently|here))?$",
    re.I,
)
_ROLE_ATTACHED_TEAM_RE = re.compile(rf" (?P<only>only )?{_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT}$", re.I)
_ROLE_FRONTED_TEAM_RE = re.compile(rf"^(?P<only>only )?{_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT},? ", re.I)
_ROLE_SCOPE_PREDICATE = r"(?:true|valid|accurate|correct|so|the case)"
_ROLE_DEICTIC_SCOPE_RE = re.compile(
    r"^(?:that|this) (?:"
    rf"(?P<only>(?:is|was) (?:only {_ROLE_SCOPE_PREDICATE}|(?:{_ROLE_SCOPE_PREDICATE} )?only)"
    r"|(?:applies|applied|holds|held) only|only (?:applies|applied|holds|held))"
    rf"|(?P<postposed>(?:applies|applied|holds|held|(?:is|was) {_ROLE_SCOPE_PREDICATE})(?= .* only$))"
    r"|(?P<denied>(?:is|was) (?:not (?:true|valid|accurate|correct|so|the case)|false|wrong|incorrect|untrue)"
    r"|(?:does|did)(?:n['’]t| not) (?:apply|hold)))"
    rf"\b(?: {_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT}\b| (?P<here>here|locally)\b)?(?P<tail>.*)$", re.I,
)
_GENERIC_PAIR_ANAPHOR_NOUNS = frozenset({
    "characters", "figures", "men", "people", "persons", "roles", "women",
})


def _is_current_role_team(team, current_team):
    return team in {"this team", "our team"} or bool(team and team == current_team)


def _is_role_scope_retracted(statement, current_team):
    scope = _ROLE_DEICTIC_SCOPE_RE.fullmatch(statement)
    if not scope:
        return False
    team = scope["team"]
    local = scope["here"] or _is_current_role_team(team, current_team)
    if scope["postposed"]:
        return bool(team and scope["tail"].strip() == "only" and not local)
    if scope["only"]:
        # A further condition may narrow even a local assertion.
        return not local or scope["tail"].strip() not in {"", "today", "now", "currently"}
    return bool(local or not team)


def _has_new_plural_object(clause, active_pair=()):
    words = clause.split()
    end, _ = _get_leading_person_np(words)
    if not end:
        return False
    # A transitive verb followed by a quantified plural NP introduces
    # a competing group even when the grammatical subject is singular.
    obj = " ".join(words[end + 1:]).casefold()
    if obj.startswith("a pair of "):
        obj = "two " + obj[len("a pair of "):]
    core = _SOURCE_PREP_BOUNDARY_RE.split(obj, 1)[0].split()
    if len(core) < 2:
        return False
    quant = core[0]
    if quant == "both":
        return (
            _is_plural_human_form(core[-1])
            and core[-1] not in _GENERIC_PAIR_ANAPHOR_NOUNS
            and not _is_role_pair_description(" ".join(core), active_pair)
        )
    return ((quant in (_NUMBER_WORDS - {"one", "zero"}) or quant in {"several", "many"}
             or (quant.isdecimal() and quant not in {"0", "1"}))
            and _is_plural_human_form(core[-1]))


_UNIQUE_PERSON_RE = re.compile(
    rf"(?P<subject>(?:the )?{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,4}}?) (?:is|was) the only "
    rf"(?P<noun>{'|'.join(_GENDER_NOUN_PRONOUNS)})(?: (?:here|there|present|awake|in the room))?", re.I,
)


def _get_role_naming_subject(owner, previous):
    """Ground a pronoun naming subject only after a unique local person was identified."""
    if owner in {"he", "she", "they"}:
        unique = _UNIQUE_PERSON_RE.fullmatch(previous)
        if not unique or _GENDER_NOUN_PRONOUNS[unique["noun"].casefold()] != owner:
            return None
        words = unique["subject"].split()
        if words[0].casefold() in _SUBJECT_PRONOUNS:
            return None
        if not (_is_valid_proper_name_words(words) or (
                words[0].casefold() == "the" and _matches_noun_set(words[-1], _HUMAN_ROLE_NOUNS)
                and not _NP_BOUNDARY_WORDS.intersection(w.casefold() for w in words[1:]))):
            return None
        owner = unique["subject"].casefold()
    return owner.removeprefix("“").removesuffix("”")


def _get_asserted_role_equation(assertion):
    """Read the two operands of a supported affirmative identity statement."""
    for pattern in (
        r"(.+?) (?:was|is) (?:also )?called (.+)",
        r"(.+?) and (.+?) (?:are|were) one and the same person",
        r"(.+?),\s*(?:also )?known as (.+?),\s*\w.*",
        r"(.+?)\s*\(\s*(?:also )?known as (.+?)\s*\)\s*\w.*",
        r"(.+?) (?:was|is) (?:(?:also|otherwise|now|again) )?known as (.+)",
        r"(.+?) (?:was|is) (?:(?:also|again|once (?:more|again)) )?(.+)",
    ):
        match = re.fullmatch(pattern, assertion)
        if match:
            return tuple(term.removeprefix("“").removesuffix("”") for term in match.groups())
    return ()


def _has_role_identity_pairs(statements, positive_pairs, denial_pairs=None, *, resolved_namings=None,
                             possible_owner=False):
    pos_pairs = [(a.casefold(), b.casefold()) for a, b in positive_pairs]
    neg_pairs = [(a.casefold(), b.casefold()) for a, b in (denial_pairs or positive_pairs)]
    equated = False
    just_equated = False
    named_owner = None
    name_candidates = {}
    namings = {} if resolved_namings is None else resolved_namings
    current_team = next((m["team"].casefold() for sent in reversed(statements)
                         if (m := _ROLE_CURRENT_TEAM_RE.fullmatch(sent))), None)
    active_pair = set()
    focus = set()

    def _qb(text):
        esc = re.escape(text)
        return rf"(?:{esc}|“{esc}”)"

    for index, statement in enumerate(statements):
        original = _ROLE_CORRECTION_LEAD_RE.sub("", statement)
        # A location or attributed account can qualify a denial. Only an
        # asserted matrix clause can establish (or restore) an equation.
        asserted_body = _ROLE_ASSERTION_TIME_RE.sub("", original)
        scope = _ROLE_FRONTED_TEAM_RE.match(asserted_body)
        if scope:
            asserted_body = asserted_body[scope.end():]
        else:
            scope = (None if _ROLE_DEICTIC_SCOPE_RE.fullmatch(asserted_body)
                     else _ROLE_ATTACHED_TEAM_RE.search(asserted_body))
            if scope:
                asserted_body = asserted_body[:scope.start()]
        foreign = scope and not _is_current_role_team(scope["team"].casefold(), current_team)
        if foreign and not scope["only"]:
            just_equated = False
            continue
        assertion = asserted_body.casefold().removesuffix(" after all")
        denial_body = _ROLE_DENIAL_LOCAL_LEAD_RE.sub(
            "", _get_role_statement_body(asserted_body, identity_claim=True),
        )
        denial_stmt = denial_body.casefold().removesuffix(" after all")
        denial_stmt = re.sub(r",\s*however,\s*", " ", denial_stmt).removesuffix(" too")

        naming = re.fullmatch(
            r"(?P<owner>.+?) (?:was|is|got|became) (?:(?:now|then|later|afterwards|subsequently|eventually|"
            r"thereafter|by then|by now) )*(?:(?P<additional>also named)|(?:re)?named) (?P<name>.+?)"
            r"(?: instead| thereafter| afterwards| from then on| from now on)?", assertion)
        equation = () if naming else _get_asserted_role_equation(assertion)
        owners = set()
        name = None
        if naming or equation:
            if naming:
                owner, name = naming["owner"], naming["name"]
            else:
                owner, name = equation
                if name.startswith("the ") and not owner.startswith("the "):
                    owner, name = name, owner
            subject = _get_role_naming_subject(owner, statements[index - 1] if index else "")
            name = name.removeprefix("“").removesuffix("”")
            if resolved_namings is None:
                # Only a name needs alias resolution. The explicit role in
                # "the juror was renamed" already identifies its owner.
                candidates = name_candidates.get(subject, ()) if subject and not subject.startswith("the ") else ()
                owners = {person for person in candidates if _has_role_identity_pairs(
                    statements[:index], [(person, subject)], resolved_namings=namings, possible_owner=True)}
                if not owners:
                    owners = {subject} if subject else None
                namings[index] = owners
                if not foreign and owners:
                    name_candidates.setdefault(name, set()).update(owners)
            else:
                owners = namings.get(index)
            if naming and not foreign and named_owner and not naming["additional"] and (
                    owners is None or named_owner in owners and subject in active_pair):
                equated = just_equated = False
                named_owner = None
        matched_positive = False
        for first, second in pos_pairs:
            for left, right in ((first, second), (second, first)):
                if (equation == (left, right) or (
                        owners and left in owners and (possible_owner or len(owners) == 1) and name == right)):
                    equated = not foreign
                    named_owner = left
                    just_equated = equated
                    active_pair = {first, second}
                    focus = active_pair
                    matched_positive = True
                    break
            if matched_positive:
                break
        if matched_positive or foreign:
            continue

        matched_denial = False
        for first, second in neg_pairs:
            for left, right in ((first, second), (second, first)):
                qa, qb = _qb(left), _qb(right)
                relation = re.fullmatch(
                    rf"{qa} (?:was|is) {qb}['’]s (?P<role>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,2}})",
                    denial_stmt,
                )
                if ((relation and _matches_noun_set(relation["role"].split()[-1], _HUMAN_ROLE_NOUNS))
                        or re.fullmatch(
                            rf"{qa} (?:was|is)(?: by (?:then|now))?{_ROLE_NEGATION}(?:(?:also )?(?:known as|called|named) )?{qb}",
                            denial_stmt)
                        or re.fullmatch(
                            rf"{qa} (?:is|was) (?:a (?:different|distinct|separate) person (?:from|to)|distinct from) {qb}",
                            denial_stmt)
                        or re.fullmatch(rf"{qa} (?:no longer (?:goes|went) by|(?:was|is) formerly known as) {qb}", denial_stmt)
                        or re.fullmatch(rf"{qa} (?:never used|did(?:n['’]t| not) use) the name {qb}", denial_stmt)
                        or re.fullmatch(rf"{qa} and {qb} {_ROLE_PAIR_CORRECTION_RE.pattern}", denial_stmt)):
                    equated = False
                    just_equated = False
                    matched_denial = True
                    break
            if matched_denial:
                break
        if matched_denial:
            continue

        if equated:
            if just_equated and _is_role_scope_retracted(denial_stmt, current_team):
                equated = False
                just_equated = False
                continue
            just_equated = False
            clause, _, continuation = original.partition(":")
            antecedent = _get_plural_role_subject(clause, active_pair)
            predicate = ""
            if antecedent:
                members, predicate = antecedent
                if len(members) == 2:
                    focus = set(members)
                elif len(focus) != 2 or not _is_role_pair_description(members[0], focus):
                    focus = active_pair if _is_role_pair_description(members[0], active_pair) else set(members)
            elif not continuation and _has_new_plural_object(clause, active_pair):
                focus = set()
            if focus == active_pair:
                # A pronoun can open either side of a colon. Preserve the
                # correction even when an explanation follows its predicate.
                pronoun_clause = next(
                    (part for part in (
                        _ROLE_DENIAL_LOCAL_LEAD_RE.sub("", _get_role_statement_body(clause)),
                        continuation,
                    ) if part.strip().casefold().startswith("they ")),
                    "",
                )
                if (_ROLE_PAIR_CORRECTION_RE.match(pronoun_clause.strip().casefold()[5:])
                        or _ROLE_PAIR_CORRECTION_RE.match(predicate)):
                    equated = False
    return equated


def _has_role_identity(statements, subject, tag):
    return _has_role_identity_pairs(statements, [(subject, tag)], [(subject, tag)])


_ROLE_OBJECT_LOCATION_RE = re.compile(rf"\b(?:in|inside|within)\s+(?P<landmark>{_DEPICTION_LANDMARK_NP})$", re.I)


def _is_role_artwork_landmark(landmark, prior_sentences):
    medium = landmark.split()[-1].casefold()
    return bool(re.search(rf"{_DEPICTION_ART_NP}$", landmark, re.I)) or any(
        m["head"].casefold() == medium for sentence in prior_sentences
        if (m := _DEPICTING_SUBJECT_RE.match(sentence)))


def _get_governing_role_report(context):
    """Return the subject, location and personal evidence of the upcoming report."""
    nfc = _normalize_evidence_text(context or "").strip()
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(nfc) if part.strip()]
    if not sentences:
        return None
    simultaneous = []
    temporal_bodies = []
    main = sentences[-1]
    while fronted := _get_role_report_fronted_clause(main):
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        sub_body = fronted.group("sub_body").strip()
        if conj_cf in {"if", "unless", "even if"}:
            return None
        if conj_cf in {"before", "after"}:
            temporal_bodies.append(sub_body)
        if conj_cf in {"while", "whereas", "as"}:
            simultaneous.append(sub_body)
        main = fronted.group("main").strip()
    # A simultaneous observer can precede or follow the report. A competing
    # speech or playback action in that clause leaves attribution unresolved.
    main, *concurrent = re.split(r",?\s*\b(?:while|whereas)\s+", main, maxsplit=1, flags=re.I)
    if concurrent:
        simultaneous.append(concurrent[0].strip())
    for sub in simultaneous:
        if (_ROLE_REPORT_COMPETING_SPEECH_RE.search(sub)
                or _clause_has_explicit_media_source(sub, nfc)):
            return None
    clauses = _split_evidence_clauses(main)
    if not clauses:
        return None
    statement = _ROLE_REPORT_LEAD_ADV_RE.sub(
        "", re.sub(r"\s+", " ", clauses[-1]).strip().casefold()
    )
    report, *temporal = re.split(r",?\s+(?:before|after)\s+", statement, maxsplit=1)
    shared_subject_activity = bool(concurrent and _ROLE_REPORT_ACTIVITY_RE.fullmatch(concurrent[0]))
    if temporal:
        adjunct = temporal[0]
        if (_clause_has_explicit_media_source(adjunct, nfc)
                or _ROLE_REPORT_COMPETING_SPEECH_RE.search(adjunct)):
            return None
        shared_subject_activity = bool(_ROLE_REPORT_ACTIVITY_RE.fullmatch(adjunct))
        if not shared_subject_activity and not _is_pure_listener_clause(adjunct):
            return None
    first, conjunction, second = report.rpartition(" and ")
    gesture = _ROLE_DIRECTED_GESTURE_RE.fullmatch(first) if conjunction else None
    if gesture:
        if _NP_BOUNDARY_WORDS.intersection(gesture["subject"].split()[1:]):
            return None
        report = _ROLE_REPORT_LEAD_ADV_RE.sub("", second)
    # Locate the predicate first so its modifiers cannot become landmark words.
    match = _ROLE_REPORT_PREDICATE_RE.search(report)
    if not match:
        return None
    # A complete observer clause can locate its object in the artwork.
    # A separately named speaker addressing the listener in person then
    # supplies independent evidence, unless the speaker is also located there.
    observer_clause = first if gesture else ""
    if not observer_clause and len(clauses) >= 2:
        boundary = main[:main.rfind(clauses[-1])].rstrip()
        if re.search(r"\band$", boundary, re.I):
            observer_clause = _ROLE_ASSERTION_TIME_RE.sub("", clauses[-2])
    observer = gesture or _ROLE_DIRECTED_GESTURE_RE.fullmatch(observer_clause)
    personal_observer = bool(
        match["addressee"] and not match["modal"] and observer and not observer["location"]
        and not _NP_BOUNDARY_WORDS.intersection(observer["subject"].casefold().split()[1:]))
    obj = (_ROLE_OBJECT_LOCATION_RE.search(observer_clause, observer.end("subject"))
           if personal_observer else None)
    external_observer = bool(obj and _is_role_artwork_landmark(obj["landmark"], sentences[:-1]))
    # Walk back from the actual verb phrase across modifying words. The
    # remaining source span contains only the speaker and its location.
    subject_end = max(0, match.start() - 1)
    # Only detach an event phrase immediately before the asserted verb.
    # Walking past another modifier can lose a denial or a qualification.
    event = None
    if personal_observer:
        # Consume only a recognized manner of delivery after the event. A
        # modal, negation or evidential adverb still qualifies the report.
        delivery = re.search(rf"\s+{_CONJUNCT_ADVERB}$", report[:subject_end])
        edge = delivery.start() if delivery else subject_end
        event = _ROLE_REPORT_ADJUNCT_RE.search(report, 0, edge)
    if event:
        subject_end = max(0, event.start() - 1)
    while subject_end and not event:
        # The longest duration is "for a quarter of an hour". Limit
        # lookbehind to avoid rescanning the clause once per modifier.
        start = subject_end
        for _ in range(7):
            start = report.rfind(" ", 0, start)
            if start < 0:
                break
        modifier = _ROLE_PREDICATE_MODIFIER_RE.search(report, start + 1, subject_end)
        if not modifier:
            break
        if personal_observer and (modifier[0] == "never" or (
                modifier[0].endswith("ly")
                and not re.fullmatch(rf"{_CONJUNCT_ADVERB}|patiently", modifier[0], re.I))):
            break
        subject_end = max(0, modifier.start() - 1)
    speaker = _ROLE_REPORT_SPEAKER_RE.fullmatch(report, 0, subject_end)
    shared_subject = gesture and (
        subject_end == 0 or (speaker and speaker["subject"] in {"she", "he", "they"})
    )
    if not shared_subject and not speaker:
        return None
    subject = gesture["subject"] if shared_subject else speaker["subject"]
    location = speaker["location"] if speaker else None
    if not location and shared_subject:
        location = gesture["location"]
    outside = speaker["outside"] if speaker else None
    depicted_subject = False
    if outside or location:
        landmark = location or outside
        artwork = _is_role_artwork_landmark(landmark, sentences[:-1])
        if outside and not artwork:
            return None
        if location and not artwork:
            # A trailing PP may modify the speaker, landmark or report.
            # Each attachment still locates this speaker inside the artwork.
            nominal = re.split(r"\s+(?:without|during)\s+", location, maxsplit=1)[0]
            artwork = nominal != location and _is_role_artwork_landmark(nominal, sentences[:-1])
        depicted_subject = bool(location and artwork)
    # Only the matrix subject can supply the line addressed to the listener.
    # Questions and paragraph breaks end the scope of an identity assertion.
    local_context = re.split(r"[?？\r\n\u2028\u2029]", nfc)[-1]
    local_statements = [s.strip() for s in _SENTENCE_SPLIT_RE.split(local_context) if s.strip()]
    directed_report = bool(temporal_bodies and match["addressee"])
    return {
        **match.groupdict(),
        "subject": subject,
        "location": location,
        "outside": outside,
        "depicted_subject": depicted_subject,
        "preceding_statements": local_statements[:-1],
        "external_report": bool(outside or (external_observer and not location
                                    and (match["personal"] or match["adjunct"]
                                         or event or re.match(r"during\s+", main, re.I)))
                                or (shared_subject and match["personal"])),
        "personal_evidence": (directed_report or shared_subject_activity or external_observer or match["personal"]
                              or match["pre_personal"] or match["mid_personal"]),
    }


def _classify_speaker_subject(words, context="", *, allow_capitalized_det=True,
                              is_trailing=False):
    """Classify a reporting subject using structured NP parsing and referent-bound evidence."""
    if 3 <= len(words) <= 8 and "and" in words:
        split = words.index("and")
        parts = (words[:split], words[split + 1:])
        if all(_classify_speaker_subject(part, context, allow_capitalized_det=allow_capitalized_det,
                                         is_trailing=is_trailing) in {"human_role_np", "human_role_bare"}
               for part in parts):
            return "human_role_np"
        return "inanimate"
    words = _get_quantified_subject_words(words)
    if words is None:
        return "inanimate"
    parsed = _parse_subject_np(words, allow_capitalized_det=allow_capitalized_det)
    if not parsed:
        return None
    kind = parsed["kind"]
    if kind in {"pronoun", "inanimate", "unclassified_np", "unclassified_bare"}:
        return kind
    if kind in {"proper_name", "office_title_name"}:
        if _resolve_named_term_evidence(context, parsed["tokens"]) == "inanimate":
            return "inanimate"
        return kind
    if kind == "lowercase_unicode_name":
        if _resolve_named_term_evidence(context, parsed["tokens"]) == "inanimate":
            return "inanimate"
        return "lowercase_unicode_name"
    if kind == "bare_role":
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, parsed["head"], (), is_polysemous=False, is_trailing=is_trailing)
        return "inanimate" if (explicit_print or depicted) else "human_role_bare"
    if kind == "role_name_np":
        modifiers, head = parsed["modifiers"], parsed["head"]
        if (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                or _matches_noun_set(head, _INANIMATE_RECIPIENT_NOUNS)
                or _matches_noun_set(head, _MEDIA_DEVICE_ANCHORS)
                or _matches_noun_set(head, _DEPICTION_OBJECT_NOUNS)
                or head in _NUMBER_WORDS
                or any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                       or _matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                       or _matches_noun_set(m, _INANIMATE_RECIPIENT_NOUNS)
                       or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS)
                       or m == "zero"
                       for m in modifiers)):
            return "inanimate"
        human_stem = _canonical_role_stem(head, _HUMAN_ROLE_NOUNS)
        if human_stem is None:
            return "unclassified_np"
        report = None if is_trailing else _get_governing_role_report(context)
        if report and report["depicted_subject"]:
            return "inanimate"
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, human_stem, modifiers, is_polysemous=False, is_trailing=is_trailing)
        if depicted and not explicit_print and report and report["external_report"]:
            depicted = False
        if explicit_print or depicted:
            return "inanimate"
        if _resolve_named_term_evidence(context, parsed["name_tokens"]) == "inanimate":
            return "inanimate"
        return "human_role_np"

    # kind == "np"
    modifiers, head = parsed["modifiers"], parsed["head"]
    if (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or _matches_noun_set(head, _INANIMATE_RECIPIENT_NOUNS)
            or head in _NUMBER_WORDS):
        return "inanimate"

    report = None if is_trailing else _get_governing_role_report(context)
    if report and report["depicted_subject"]:
        return "inanimate"
    tag = " ".join(words).casefold()
    same_person = False
    if report and report["subject"] != tag:
        subject = report["subject"]
        other = subject.split()
        if (other[0] == parsed["det"] == "the" and len(other) >= 2
                and not _NP_BOUNDARY_WORDS.intersection(other[1:])):
            if _has_role_identity(report["preceding_statements"], subject, tag):
                same_person = _classify_speaker_subject(other, context) == "human_role_np"
                if not same_person:
                    return "inanimate"
            elif other[-1] != head or not _role_modifiers_match(modifiers, other[1:-1]):
                return "inanimate"
        if not same_person:
            report = None

    human_stem = _canonical_role_stem(head, _HUMAN_ROLE_NOUNS)
    if human_stem is not None:
        if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS) or m == "zero" for m in modifiers):
            return "inanimate"
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, human_stem, modifiers, is_polysemous=False, is_trailing=is_trailing)
        if depicted and not explicit_print and report and report["external_report"]:
            depicted = False
        if explicit_print or depicted:
            return "inanimate"
        return "human_role_np"

    poly_stem = _canonical_role_stem(head, _POLYSEMOUS_SOURCE_NOUNS)
    if poly_stem is not None:
        if any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES) or m == "zero"
               for m in modifiers):
            return "inanimate"
        explicit_print, depicted, live = _resolve_role_referent_evidence(
            context, poly_stem, modifiers, is_polysemous=True, is_trailing=is_trailing)
        # Explicit print/booklet evidence always outweighs weak modifiers.
        if explicit_print or depicted:
            return "inanimate"
        if any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in modifiers) or live or same_person:
            return "human_role_np"
        return "polysemous_role"

    if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS)
           or _matches_noun_set(m, _INANIMATE_RECIPIENT_NOUNS)
           or _matches_noun_set(m, _NON_LIVE_MODIFIERS)
           or m in _NUMBER_WORDS
           for m in modifiers):
        return "inanimate"
    if not is_trailing:
        if report and report["personal_evidence"] and not _is_inanimate_governing_np(
                {"tokens": (*modifiers, head)}, context):
            printed, depicted, _ = _resolve_role_referent_evidence(
                context, head, modifiers, is_polysemous=False)
            if depicted and not printed and report["external_report"]:
                depicted = False
            if not printed and not depicted:
                return "human_role_np"
    return "unclassified_np"


def _classify_displayed_subject(words, trailing=""):
    kind = _classify_speaker_subject(
        words, trailing, allow_capitalized_det=False, is_trailing=True)
    if kind in {"pronoun", "human_role_np", "office_title_name"}:
        return "strict"
    if kind == "polysemous_role":
        return "polysemous_role"
    if kind == "proper_name":
        return "physical_only"
    return None


def _is_live_possessor(prefix, trailing="", *, allow_mediated_human=False):
    if not prefix or not _is_valid_np_words(prefix):
        return False
    norm_prefix = [_normalize_evidence_text(w) for w in prefix]
    if len(norm_prefix) == 1 and norm_prefix[0].casefold() in _POSSESSIVE_PRONOUNS:
        return True
    stem = _strip_possessive(norm_prefix[-1])
    if not stem:
        return False
    if (_matches_noun_set(stem, _INANIMATE_RECIPIENT_NOUNS)
            or _matches_noun_set(stem, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or stem.casefold() in _NUMBER_WORDS):
        return False
    if len(norm_prefix) >= 2 and norm_prefix[0].casefold() in _DISPLAYED_DETERMINERS:
        if len(norm_prefix) > 4:
            return False
        modifiers = tuple(w.casefold() for w in norm_prefix[1:-1])
        if not (all(_is_evidence_lower_word(w)
                    and not _matches_noun_set(w, _NON_LIVE_MODIFIERS)
                    for w in norm_prefix[1:-1])
                and _is_evidence_lower_word(stem)):
            return False
        human_stem = _canonical_role_stem(stem, _HUMAN_ROLE_NOUNS)
        if human_stem is not None:
            explicit_print, depicted, _live = _resolve_role_referent_evidence(
                trailing, human_stem, modifiers, is_polysemous=False, is_trailing=True)
            return not (explicit_print or depicted)
        mediated_stem = _canonical_role_stem(stem, _MEDIATED_HUMAN_RECIPIENTS)
        if mediated_stem is not None:
            if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS) for m in modifiers):
                return False
            return _resolve_addressee_presence(trailing, mediated_stem, modifiers,
                                               physical=allow_mediated_human)
        poly_stem = _canonical_role_stem(stem, _POLYSEMOUS_SOURCE_NOUNS)
        if allow_mediated_human and poly_stem is not None:
            if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS) for m in modifiers):
                return False
            explicit_print, depicted, _live = _resolve_role_referent_evidence(
                trailing, poly_stem, modifiers, is_polysemous=True, is_trailing=True)
            return not (explicit_print or depicted)
        return False
    if not allow_mediated_human and _matches_noun_set(stem, _MEDIATED_HUMAN_RECIPIENTS):
        return False
    name_words = [*norm_prefix[:-1], stem]
    if not _is_valid_proper_name_words(name_words):
        return False
    return _resolve_named_term_evidence(trailing, name_words) != "inanimate"


def _classify_displayed_target(target_text, trailing=""):
    norm_target = _normalize_evidence_text(target_text)
    primary, *rest = norm_target.split(" and ", 1)
    if rest:
        coord = rest[0].split()
        if (not 2 <= len(coord) <= 5 or not _is_valid_np_words(coord)
                or (coord[0].casefold() not in _DISPLAYED_DETERMINERS
                    and _strip_possessive(coord[0]) is None)):
            return None
    words = primary.split()
    if not 2 <= len(words) <= 5 or not _is_valid_np_words(words):
        return None
    head = words[-1]
    if not _is_evidence_lower_word(head):
        return None
    prefix = words[:-1]
    if head in _PHYSICAL_FIXTURE_TARGETS:
        if len(prefix) == 1 and prefix[0].casefold() in {"a", "an", "that", "the", "this"}:
            return "physical"
        return None
    if head in _PHYSICAL_BODY_TARGETS:
        return "physical" if _is_live_possessor(prefix, trailing, allow_mediated_human=True) else None
    if head == "attention":
        return "attentive" if _is_live_possessor(prefix, trailing, allow_mediated_human=False) else None
    return "unknown"


def _is_quote_free_trailing_narration(trailing):
    if not trailing:
        return True
    for index, char in enumerate(trailing):
        if char in "\"“”«»「」『』„‘":
            return False
        if char in ("'", "’"):
            if index == 0 or not _is_word_char(trailing[index - 1]):
                return False
            next_ok = (
                (index + 1 < len(trailing) and _is_word_char(trailing[index + 1]))
                or (trailing[index - 1].casefold() == "s"
                    and index + 1 < len(trailing)
                    and trailing[index + 1].isspace())
            )
            if not next_ok:
                return False
    return True


_DISPLAY_TITLE = re.compile(r'(?P<open>["“])(?P<body>[^"“”\r\n]{1,120})(?P<close>["”])')


def _is_display_lead_in_tag(prefix):
    """Is `prefix` a sentence that is only a speaker and a speech verb (`Mara yelled`)?

    The speaker needs the positive evidence a closing sibling tag needs
    (`_is_standalone_sibling_tag`), and the sentence starts at the tag, so a
    verb inside a longer clause (`The clerk saw that Mara yelled`) does not
    introduce the quotation.
    """
    match = _AUTO_GROUNDED_LEAD.search(prefix)
    if match is None:
        return False
    before = prefix[:match.start()].rstrip()
    if before and before[-1] not in _SENTENCE_END:
        return False
    return _is_positive_mixed_sibling_speaker(
        match["subject"].split(), before, is_physical_vocal_verb=False,
        has_human_voice_manner=False)


def _get_display_continuation(match):
    """Keep lexical titles in the report and a separately tagged speech in its own region."""
    trailing = match["trailing"] or ""
    if _is_quote_free_trailing_narration(trailing):
        return trailing, [], len(trailing), []
    spans, failed, ambiguous, _elision, _settled = _scan_single_quoted_speech_spans(trailing)
    if failed or ambiguous or len(spans) > 1:
        return None
    report_end = len(trailing)
    dialogue = []
    if spans:
        opener, start, end, closer = spans[0]
        tag = trailing[closer + 1:].strip()
        prefix = trailing[:opener].rstrip()
        lead_in = bool(prefix) and prefix[-1] not in _SENTENCE_END
        if (trailing[opener] != match["open"] or (lead_in and not _is_display_lead_in_tag(prefix))
                or not tag or tag[-1] not in _SENTENCE_END
                or not _has_balanced_inner_quotes(trailing, start, end)
                or not _is_quote_free_trailing_narration(tag)):
            return None
        report_end = len(prefix)
        if _get_clippable_destination(tag):
            # The tail ends where the planner may have cut a destination
            # (`dashed past the Rev.`), whether the next chunk or the end of
            # the book follows (#2571). The display stands, but the later
            # speech is not settled, so every reading is refused.
            is_speech = False
        elif lead_in:
            # After a lead-in (`Mara said ‘…’`) the quoted words can be a speech
            # or a title, and a title can end on speech punctuation too (`Mara
            # said ‘Who Goes There?’ was sold out`, `‘Hamlet,’`). The marks
            # cannot tell them apart, so the display settles nothing and every
            # reading is refused (owner decision, 2026-12-11, #2852).
            is_speech = False
        else:
            is_speech = (_is_standalone_sibling_tag(tag, prefix)
                         and _get_sibling_source_kind(prefix, tag) != "conflict")
        dialogue = ([{"type": "SPOKEN", "text": trailing[start:end]}, {"type": "NARRATOR", "text": tag}]
                    if is_speech else None)

    report = trailing[:report_end]
    titles = list(_DISPLAY_TITLE.finditer(report))
    protected = []
    evidence = []
    cursor = 0
    for index, title in enumerate(titles):
        before = report[cursor:title.start()]
        next_start = titles[index + 1].start() if index + 1 < len(titles) else report_end
        after = report[title.end():next_start]
        if (title["close"] != ('”' if title["open"] == '“' else '"')
                or not _is_quote_free_trailing_narration(before)
                or not _is_quote_free_trailing_narration(title["body"])
                or _get_quote_role(before, title["body"], after) != "LEXICAL_QUOTE"):
            return None
        protected.append(title.span())
        evidence.append(before)
        cursor = title.end()
    if not _is_quote_free_trailing_narration(report[cursor:]):
        return None
    evidence.append(report[cursor:])
    return " ".join(evidence), protected, report_end, dialogue


def _match_displayed_object(text):
    """Return structured span info for a verified displayed-object attribution, or None."""
    match = _DISPLAYED_OBJECT.fullmatch(text)
    if not (match and match["open"] != match["object_open"]
            and _SINGLE_QUOTE_OPEN_CLOSE[match["open"]] == match["close"]
            and _SINGLE_QUOTE_OPEN_CLOSE[match["object_open"]] == match["object_close"]
            and _is_evidence_word(match["speech"].removesuffix(","), allow_period=False)):
        return None
    object_body = match["object_body"]
    if (any(c in _SENTENCE_END for c in object_body)
            or not all(_is_word_char(c) or c in " -" or c in _PAIRED_QUOTE_CHARS
                       for c in object_body)
            or not _contains_paired_quote(object_body)
            or not _has_balanced_inner_quotes(object_body, 0, len(object_body))):
        return None
    continuation = _get_display_continuation(match)
    if continuation is None:
        return None
    trailing, titles, report_end, dialogue = continuation
    head_words = _normalize_evidence_text(match["head"]).split()
    if (len(head_words) >= 2 and _is_evidence_lower_word(head_words[-1])
            and head_words[-1].endswith("ly")):
        head_words = head_words[:-1]
    subject_kind = _classify_displayed_subject(head_words, trailing)
    if not subject_kind:
        return None
    target_kind = _classify_displayed_target(match["target"], trailing)
    has_holding_up = match["action"].lower() == "holding up"
    # A later tagged speech can settle an unknown target (`to the wall`)
    # only for a strict subject (#2902). It cannot rescue a rejected
    # target. After a lead-in the continuation gives no dialogue (#2852).
    if (target_kind == "physical"
            or (target_kind == "unknown" and subject_kind == "strict" and dialogue)
            or (target_kind == "attentive"
                and (subject_kind == "strict"
                     or (subject_kind == "polysemous_role" and has_holding_up)))):
        if dialogue is None:
            # The display is established, but its reply has no verified speaker.
            # Falling back to ordinary double quotes would turn the titles into speech.
            return {"regions": [], "protected": []}
        report_start = match.start("report")
        protected = [(match.start("object_open") - report_start,
                      match.end("object_close") - report_start)]
        offset = match.start("trailing") - report_start
        protected.extend((offset + start, offset + end) for start, end in titles)
        report = text[report_start:match.start("trailing") + report_end]
        return {
            "regions": [{"type": "SPOKEN", "text": match["speech"]},
                        {"type": "NARRATOR", "text": report}, *dialogue],
            "protected": protected,
        }
    return None


def _matches_region_partition(regions, entries, *, protected_report=(), model_system=False):
    """Match successive rows to exact source slices without splitting protected quotes."""
    index = 0
    for region_index, region in enumerate(regions):
        source = region["text"]
        cursor = 0
        while cursor < len(source):
            if index == len(entries):
                return False
            row = entries[index]
            if not isinstance(row, dict) or (row.get("type") != region["type"]
                                             and not is_model_system_row(row, model_system)):
                return False
            text = row.get("text")
            if not isinstance(text, str) or not text or not source.startswith(text, cursor):
                return False
            end = cursor + len(text)
            if end < len(source) and not source[end].isspace():
                return False
            if region_index == 1 and any(start < end < stop for start, stop in protected_report):
                return False
            cursor = end
            while cursor < len(source) and source[cursor].isspace():
                cursor += 1
            index += 1
    return index == len(entries)


def _matches_displayed_object_entries(source_text, entries, *, model_system=False):
    """The display report may be split at whitespace outside its quoted material."""
    info = _match_displayed_object(source_text)
    if not info or not entries:
        return False
    return _matches_region_partition(info["regions"], entries, protected_report=info["protected"],
                                     model_system=model_system)


def is_displayed_object_narrator_row(source_text, entry_text):
    """True when `entry_text` is a valid narrator slice containing the displayed object."""
    info = _match_displayed_object(source_text)
    if not info or not info["regions"] or not entry_text:
        return False
    report = info["regions"][1]["text"]
    pos = report.find(entry_text)
    while pos != -1:
        end = pos + len(entry_text)
        if ((pos == 0 or report[pos - 1].isspace())
                and (end == len(report) or report[end].isspace())
                and any(pos <= start and end >= stop for start, stop in info["protected"])):
            return True
        pos = report.find(entry_text, pos + 1)
    return False


def _is_positive_mixed_sibling_speaker(words, prior_context, *,
                                       is_physical_vocal_verb,
                                       has_human_voice_manner):
    subject_kind = _classify_speaker_subject(
        words, prior_context, allow_capitalized_det=True, is_trailing=False)
    if subject_kind in {
        "pronoun", "human_role_np", "human_role_bare",
        "office_title_name", "proper_name", "lowercase_unicode_name",
    }:
        return True
    if subject_kind == "polysemous_role":
        return is_physical_vocal_verb or has_human_voice_manner
    return False


def _strip_leading_tag_adverb(before):
    words = before.split()
    if len(words) >= 2 and _is_evidence_lower_word(words[-1]) and words[-1].endswith("ly"):
        return " ".join(words[:-1])
    return before


def _is_valid_tag_post_verb(after_verb):
    if _PRINTED_MEDIUM_PHRASE_RE.search(after_verb):
        return False
    stripped = after_verb.lstrip(" \t")
    if not stripped or stripped[0] in ".,;:!?…—–-([":
        return True
    word_match = _SIBLING_TAG_NEXT_TOKEN_RE.match(after_verb)
    if not word_match:
        return False
    word = word_match.group(1)
    if not _is_evidence_word(word, allow_period=False):
        return False
    word_cf = word.casefold()
    return (word_cf in _SIBLING_TAG_AFTER_WORDS
            or (_is_evidence_lower_word(word)
                and word_cf not in _SIBLING_TAG_NOT_PARTICIPLE
                and word_cf.endswith(("ly", "ing"))))


def _is_standalone_sibling_tag(tail, context):
    """An independently asserted subject and speech verb ending the sentence."""
    verb = _SIBLING_TAG_VERB_RE.search(tail)
    if not verb or tail[verb.end():].strip() not in _SENTENCE_END:
        return False
    words = tail[:verb.start()].split()
    return bool(words and _is_positive_mixed_sibling_speaker(
        words, context, is_physical_vocal_verb=verb["verb"].casefold() in _PHYSICAL_VOCAL_VERBS,
        has_human_voice_manner=False))


def _is_mixed_sibling_reporting_tag(tail, prior_context=""):
    """True when `tail` opens with a positively evidenced human speech tag."""
    rest = _SIBLING_TAG_LEADING_PUNCT.sub("", _normalize_evidence_text(tail))
    dash = _DASH_TAG_INTRODUCER.match(rest)
    if dash:
        rest = rest[dash.end():]
    if not rest:
        return False
    inv = _SIBLING_TAG_VERB_FIRST_RE.match(rest)
    if inv:
        after = inv.group("after")
        if _PRINTED_MEDIUM_PHRASE_RE.search(after):
            return False
        clause = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(after, 1)[0].strip()
        words = _strip_leading_tag_adverb(clause).split()
        is_physical_vocal_verb = inv.group("verb").casefold() in _PHYSICAL_VOCAL_VERBS
        has_human_voice_manner = bool(_HUMAN_VOICE_MANNER_RE.search(after))
        if _is_positive_mixed_sibling_speaker(
                words, prior_context,
                is_physical_vocal_verb=is_physical_vocal_verb,
                has_human_voice_manner=has_human_voice_manner):
            return True
    verb = _SIBLING_TAG_VERB_RE.search(rest)
    if not verb or verb.start() == 0:
        return False
    after_verb = rest[verb.end():]
    if not _is_valid_tag_post_verb(after_verb):
        return False
    before = rest[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END for c in before):
        return False
    before = _SIBLING_TAG_INTERJECTION_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    before = _SIBLING_TAG_ADVERBIAL_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    is_physical_vocal_verb = verb.group("verb").casefold() in _PHYSICAL_VOCAL_VERBS
    has_human_voice_manner = bool(_HUMAN_VOICE_MANNER_RE.search(after_verb))
    return _is_positive_mixed_sibling_speaker(
        before.split(), prior_context,
        is_physical_vocal_verb=is_physical_vocal_verb,
        has_human_voice_manner=has_human_voice_manner)


def _is_unverified_reporting_clause(tail, prior_context=""):
    """True when a capitalized tail is a printed or unverified reporting clause."""
    tail_nfc = _normalize_evidence_text(tail)
    verb = _PRINTED_CLAUSE_VERB_RE.search(tail_nfc)
    if not verb or verb.start() == 0:
        return False
    before = tail_nfc[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END | {",", ";", ":"} for c in before):
        return False
    words = before.split()
    if not 1 <= len(words) <= 6:
        return False
    after = tail_nfc[verb.end():]
    if _PRINTED_MEDIUM_PHRASE_RE.search(after):
        return True
    subject_kind = _classify_speaker_subject(
        words, prior_context, allow_capitalized_det=True, is_trailing=False)
    if subject_kind == "inanimate":
        return True
    first_cf = words[0].casefold()
    is_det_or_quant = (
        first_cf in (_DISPLAYED_DETERMINERS | {"its"} | _PREDET_QUANTIFIERS | _POSTDET_QUANTIFIERS)
        or first_cf in _NUMBER_WORDS
        or (words[0].isascii() and words[0].isdigit())
    )
    if len(words) >= 2 and is_det_or_quant:
        if (_PRINTED_NON_ACTION_VERB_RE.fullmatch(verb.group("verb"))
                and subject_kind != "human_role_np"
                and _is_valid_tag_post_verb(after)):
            return True
    if all(_is_evidence_upper_initial(w) for w in words):
        if any(_matches_noun_set(w, _WRITTEN_SOURCE_NOUNS)
               or w.casefold().rstrip(".") in _NUMBER_WORDS
               for w in words):
            return True
    return False
# Gutenberg prose is hard-wrapped: one line break inside a paragraph is only a
# space, and a paragraph break ends the paragraph. The continuation guards read
# a whole paragraph with its single line breaks folded, so a wrapped paragraph
# behaves exactly like the same text on one line (#2391 r5), however the source
# spells the break: CRLF, a lone CR or LF (#2391 r7 BLOCKER 1). When the next
# quotation starts its own line the line break is a new turn, not a
# continuation of the tag before it (#2391 r6 BLOCKER 1).
_CONTINUATION_LINE_WRAP = re.compile(rf"[ \t]*{_LINE_BREAK}[ \t]*")
_CONTINUATION_TRAILING_LINE_BREAK = re.compile(rf"{_LINE_BREAK}[ \t]*$")
_DIRECT_TAG_LINE_BREAK = re.compile(_LINE_BREAK)
# A beat's pre-subject adverb is sentence-initial, so its first letter may be
# uppercase ("Slowly, Kit shook his head."); _TAG_ADVERB is lowercase-only.
_CONTINUATION_BEAT_ADVERB = (
    r"(?-i:[A-Za-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)")
# A coordinated adverb phrase before the subject is still the beat's adverb
# slot, not its subject: "Slowly and carefully, Kit shook his head." and
# "Slowly, carefully, Kit shook his head." (#2391 r7 LOW 1). A list runs to
# four adverbs joined by "and" or a comma, and a later adverb may carry one
# lowercase word before it: a degree word ("Slowly and somewhat reluctantly,
# Kit…") or the "and" of a ", and" list ("Slowly, carefully, and quietly,
# Kit…"). "Slowly, carefully and quietly, Kit…" is covered too (#2454).
_CONTINUATION_BEAT_ADVERB_LINK = r"(?:[ \t]*,[ \t]*|[ \t]+and[ \t]+)"
_CONTINUATION_BEAT_ADVERB_PHRASE = (
    rf"{_CONTINUATION_BEAT_ADVERB}"
    rf"(?:{_CONTINUATION_BEAT_ADVERB_LINK}"
    rf"(?:(?-i:[a-z]+)[ \t]+)?{_CONTINUATION_BEAT_ADVERB}){{0,3}}")
# A sentence opener can repeat, and a repeat word can follow it: "Then again
# Kit laughed.", "And then Kit laughed.". Neither word is the beat's subject.
_CONTINUATION_BEAT_REPEAT_ALT = "again|once|twice|too|also"
# A determiner phrase longer than _TAG_NAME's four-word cap ("the stranger in
# the cloak", "the old man by the door") is still the quotation's own tag. This
# shape is abstain-only: it never becomes evidence and the direct read does not
# use it (NIT 1, #2391 r5). The word cap stays bounded so it cannot run on into
# the next sentence; it covers a subject of up to twelve words, beyond the eight
# the earlier r5 cap allowed (#2391 r6 LOW 3).
_CONTINUATION_LONG_SUBJECT = (
    rf"(?:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,11}}")
_CONTINUATION_OWN_TAG_LONG_SUBJECT = re.compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?:"
    rf"(?P<subject>{_CONTINUATION_LONG_SUBJECT})[ \t]+{_SOURCE_TAG_VERBS}\b"
    rf"|{_SOURCE_TAG_VERBS}[ \t]+(?P<subject_after>{_CONTINUATION_LONG_SUBJECT}))"
    rf"(?=[ \t]*[,.!?:;])", re.IGNORECASE)


def _fold_continuation_line_wraps(text):
    """Fold one paragraph's hard line wraps to spaces; a paragraph break ends it.

    Only physical line wraps (CRLF, CR or LF) need folding here.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _CONTINUATION_LINE_WRAP.sub(" ", paragraph)


def _get_direct_speech_tag(tail, roster_keys):
    """Leave a lowercase tail after an inverted name to the own-tag check."""
    tag = _SOURCE_SPEECH_TAG.match(tail)
    if tag and tag["after"]:
        name = tag["after"]
        if title := _TAG_OTHER_TITLE_START.match(tail, tag.start("after")):
            # The tag pattern can back off to the rank before a long
            # modifier. Read the following name from the source tail.
            subject = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(tail[title.end():].strip(), 1)[0]
            if _is_valid_tag_name(subject):
                # A complete titled name needs its own roster match. The
                # title alone cannot prove the speaker (#2953).
                return tag if tag.end("after") > title.end() else None
            # "said Gen. Vale left." ends at the roster name. Match again
            # up to its period so both proof offsets end there too.
            if title[0][:-1].casefold() in roster_keys:
                return _SOURCE_SPEECH_TAG.match(tail, 0, title.end())
            return tag
        words = name.split()
        # A capital after a particle may still belong to the name
        # ("Vale de Vere"). Keep that unresolved direct tag.
        if words[0][:1].isupper() and words[-1][:1].islower():
            return None
    return tag


def _get_direct_tag_tail(text):
    """One paragraph of `text` with each single line break as same-length spaces.

    The direct speech-tag read uses this, so a tag split across one hard wrap
    matches (#2387) while every offset into the result is still the offset
    into `text`. `_SOURCE_SPEECH_TAG` separates words with `[ \t]+`, so a CRLF
    read as two spaces is the same gap. A paragraph break ends the tail, the
    same reading `_fold_continuation_line_wraps` uses.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _DIRECT_TAG_LINE_BREAK.sub(
        lambda match: " " * len(match.group(0)), paragraph)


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


def _get_continuation_named_clause_subject(tail):
    """The name that opens `tail` before a direct speech verb, or None.

    "Kit said it flatly." is the quotation's own tag even though the direct
    rule cannot read the words after the verb (#2454), and its subject is
    "Kit". A pronoun, a determiner or a sentence opener as the first word is
    not a name, so those return None.
    """
    named = _CONTINUATION_OWN_TAG_NAMED_CLAUSE.match(tail)
    if named is None:
        return None
    subject = named.group("subject")
    first = subject.split()[0]
    key = first.casefold()
    if (first[:1].isupper() and key not in _CONTINUATION_TAG_PRONOUNS
            and key not in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            and key not in _SENTENCE_OPENING_WORDS):
        return subject
    return None


def _is_continuation_named_clause(tail):
    """Whether `tail` opens with a capitalised name and a direct speech verb."""
    return _get_continuation_named_clause_subject(tail) is not None


def _get_continuation_inverted_named_tag(tail):
    """The inverted tag with a capitalised subject that opens `tail`, or None.

    `tail` is the text after the closing quote, with or without the guard's
    flattened titles. "says Mr. Ben with the air of a tired man," and "said
    Kit and Ben," match. "said he with a smile," does not, because its
    subject is lowercase.
    """
    match = _CONTINUATION_OWN_TAG_INVERTED_NAMED.match(tail)
    if match is None:
        return None
    # A dotted title in any case marks the quotation's own tag (#2387 L1).
    return match if match.group("title") or match.group("words")[:1].isupper() else None


def _get_continuation_inverted_tag_subject(tail):
    """The one name an inverted tag at the start of `tail` gives, or None.

    `tail` is the folded text after the closing quote; a tag behind a colon
    introducer gives no subject, so its quotation abstains. The subject is the
    dotted title, if any, and the capitalised words after the verb ("Mr. Ben"
    in "says Mr. Ben with the air of a tired man,"). The title keeps its
    period, because the resolver reads "Mr. Ben" as a title and "Mr Ben" as
    an unknown two-word name. It is None when the subject is coordinated
    ("Kit and Ben", "Mr. and Mrs. Vale"), because the tag names two people. A
    possessive ("Kit's mother") and a capitalised pronoun, determiner or
    sentence opener ("said I", "said The man") are left to the resolver,
    which names nobody for them.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    match = _get_continuation_inverted_named_tag(tail)
    if match is None:
        return None
    # A failed direct read must not recover an initial or title as an
    # alias when checking earlier speakers in the paragraph.
    words = match.group("words").split()
    if not match["title"] and len(words) == 1 and _TAG_PERIOD.match(tail, match.end("words")):
        return None
    count = 0
    while count < len(words) and words[count][:1].isupper():
        count += 1
    if count < len(words) and words[count].casefold() in _CONTINUATION_COORDINATORS:
        return None
    return ((match.group("title") or "") + " ".join(words[:count])).strip()


def _get_continuation_guard_text(tail):
    """`tail` as the own-tag shapes read it: no colon introducer, flat titles."""
    return _flatten_continuation_dotted_title(
        _CONTINUATION_COLON_INTRODUCER.sub(" ", tail, count=1))


def _has_continuation_own_tag(tail):
    """Whether the text after a closing quote carries that quotation's tag.

    True when `tail` matches the direct-tag rule ("Kit said.", "Kit muttered.",
    "Kit said to Nita."), the same rule behind a dash introducer
    ("No"-Kit said.), a clause-shaped tag ("Kit began.", "Kit went on.",
    "Kit, however, said.", "Kit (smiling) said."), or that clause inverted
    ("began Kit.", "interposed Kit.", "came Kit's reply.", "came the
    reply."), behind a colon or in parentheses ("(Kit said)."), or with
    words the direct rule cannot read after its verb ("Kit said it
    flatly.", "says Mr. Ben with the air of a tired man,"). A subject longer
    than the direct rule's four-word cap ("the old man by the door said.")
    is still recognised, because a quotation with a tag of its own must never
    inherit the previous speaker. A title abbreviation's period ("Mrs. Bennet
    said.", "old Mr. Bennet said.", "Col. Brandon said.") is dropped first,
    because _TAG_WORD cannot cross it.
    Any hit means the quotation belongs to that tag, so it must not inherit
    the previous quotation's speaker; it also means the dash/clause form is
    not evidence.
    """
    parenthesised = _CONTINUATION_PARENTHESISED_TAG.match(tail)
    if parenthesised:
        inner = _flatten_continuation_dotted_title(parenthesised.group("tag") + ".")
        if (_SOURCE_SPEECH_TAG.match(inner)
                or _is_continuation_named_clause(inner)):
            return True
    tail = _get_continuation_guard_text(tail)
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
    if (_is_continuation_named_clause(tail)
            or _get_continuation_inverted_named_tag(tail) is not None):
        return True
    return (_CONTINUATION_OWN_TAG_DETERMINER_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_INVERTED.match(tail) is not None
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
_CONTINUATION_SENTENCE_OPENER_ALT = "|".join(sorted(_SENTENCE_OPENING_WORDS))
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


def _get_attribution_name_resolution(established_names, aliases, alias_index):
    """Build the form/identity index shared by tag and answer lookup.

    Each established label and alias source contributes its own form and
    the short forms that can safely identify the same speaker.
    `form_index` answers with main's pre-#2378 key first, so a roster holding
    both `JOSÉ` and `JOSE` resolves `Jose` to main's `JOSE` (#2464 F1).

    `established_forms` keeps only the forms a directly established label (a
    cast canonical or roster label, not an alias source) supplies. An undotted
    tag whose spelling only folds onto an alias's bare form must keep the
    source-attested spelling rather than taking the alias target (#2509); a
    fold onto a directly established spelling still resolves that speaker
    (the #2464 unique fallback).
    """
    from speaker_identity import (get_speaker_identity_key,
                                  get_speaker_label_index)
    aliases = aliases or {}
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
    alias_sources = set(aliases)
    form_canonicals = []
    established_form_canonicals = []
    for label in set(established_names) | alias_sources:
        canonical = _resolve_alias_canonical(label, aliases, alias_index)
        canonical_key = get_speaker_identity_key(canonical)
        titles, words = _get_speaker_title_and_words(label, compare_aliases=True)
        forms = [label]
        if words:
            forms.append(words[-1])
            # "John" in "Mrs. John Vale" can name her husband. Block
            # other short forms and source attestation unless an explicit
            # alias already resolves the name to this same person.
            if (len(words) > 1 and _MARRIED_WOMAN_TITLES.intersection(titles)
                    and claimed_keys.get(get_speaker_identity_key(words[0])) != canonical_key):
                form_canonicals.append((words[0], None))
            # Neither "John" nor "John Vale" establishes Mrs. John Vale
            # or St. John Vale. Keep the titled first name below.
            if (len(words) > 1 and "st" not in titles
                    and not _MARRIED_WOMAN_TITLES.intersection(titles)):
                forms.append(words[0])
                stripped = " ".join(words)
                claimed = claimed_keys.get(get_speaker_identity_key(stripped))
                if claimed is None or claimed == canonical_key:
                    forms.append(stripped)
            # Keep the title with the first personal component (Lord Henry),
            # but never treat a title alone as a character identity.
            title_count = len(label.split()) - len(words)
            if title_count:
                first = 2 if _get_title_key(words[0], compare_aliases=True) == "st" else 1
                forms.append(" ".join(label.split()[:title_count + first]))
        form_canonicals.extend((form, canonical) for form in forms)
        if label in established_names and label not in alias_sources:
            established_form_canonicals.extend((form, canonical) for form in forms)
    # Build the canonical sets through the one ordered index, and key them by
    # the form that index resolves to, so the tag lookup below asks the same
    # question (main's key first, the folded key only when main's key names
    # nothing).
    form_index = get_speaker_label_index(form for form, _ in form_canonicals)
    identities = {}
    for form, canonical in form_canonicals:
        matched = form_index.resolve(form)
        if matched is not None:
            identities.setdefault(matched, set()).add(canonical)
    established_forms = {form_index.resolve(form)
                         for form, _ in established_form_canonicals}
    established_forms.discard(None)
    # The title fallback also considers established alias targets.
    identity_labels = sorted(set(established_names) | set(aliases)
                             | set(aliases.values()), key=str)
    return form_index, identities, established_forms, identity_labels


def _resolve_attribution_answer(name, aliases, alias_index, established_names):
    """Resolve an answer label through the tag's exact personal-name evidence.

    The alias graph alone follows a fold-only edge such as `MR. JOSÉ -> ANNA`
    for the answer `MR. JOSE`, while the source tag `Mr. Jose` keeps the exact
    personal name JOSE (#2509). Dotted and spelled-out titles use the same
    personal lookup as the tag before the fold-only alias hop. Exact
    whole-form aliases keep their saved targets.
    """
    from speaker_identity import get_main_speaker_identity_key
    resolved = _resolve_alias_canonical(name, aliases, alias_index)
    if not _uses_title_lookup(name):
        return resolved
    form_index, identities, _established_forms, identity_labels = (
        _get_attribution_name_resolution(established_names, aliases, alias_index))
    matched_form = form_index.resolve(name)
    if (matched_form is not None
            and get_main_speaker_identity_key(matched_form)
            == get_main_speaker_identity_key(name)):
        return resolved
    candidates = identities.get(matched_form, ())
    personal = _resolve_dotted_tag_speaker(
        name, identity_labels, candidates, aliases, alias_index)
    return resolved if personal is None else personal


@lru_cache(maxsize=1)
def _get_tag_attestation_memo(source_digest):
    """-> the tag-name attestation verdicts for one source; callers fill it.

    Every attribution batch of a book passes the whole book as its source, and
    a book repeats few tag names, so each name is scanned once per source, not
    once per tag (#2511). The memo is keyed by the source digest, so another
    source never reads a stale verdict, and only the latest source is kept.
    """
    return {}


@lru_cache(maxsize=1)
def _get_tag_source_index(source_text):
    """Reuse one book's quote positions. Names and occurrence counts depend on the batch."""
    from dialogue_spans import spoken_spans
    spans = spoken_spans(source_text, "paired_quotes", strip_edges=False)
    if "‘" in source_text or "'" in source_text:
        paired = [(start - 1, end) for start, end in spans]
        singles = get_unambiguous_single_quoted_speech_spans(
            source_text, paired_openers=[start for start, _ in paired])
        if singles:
            outer = _get_outer_quote_intervals(paired, singles, skip_crossings=True)
            spans = [(start + 1, end) for start, end in outer]
    span_index = {}
    for span_pos, (start, end) in enumerate(spans):
        content = source_text[start:end]
        content_start = start + len(content) - len(content.lstrip(_HORIZONTAL_SPACE))
        content_end = end - len(content) + len(content.rstrip(_HORIZONTAL_SPACE))
        span_index[content_end] = (content_start, span_pos)
    if any(char in source_text for char in SILENT_WORD_CHARACTERS):
        from array import array
        folded, offsets = remove_silent_word_characters_with_offsets(source_text)
        # Avoid retaining a Python integer for every character of the book.
        offsets = array("Q", offsets)
    else:
        folded, offsets = source_text, range(len(source_text))
    # Scan whole words once per book. A prefix of a longer word cannot
    # establish an undotted name. A lone letter can also name the letter
    # itself, so an initial always needs a roster match (#2918).
    undotted = {unicodedata.normalize("NFC", word[0]).casefold() for word in re.finditer(rf"\b{_TAG_WORD}", folded)
                if sum(1 for ch in word[0] if unicodedata.category(ch) not in ("Mn", "Mc", "Me")) > 1
                and word[0][0].isupper()
                and not _TAG_PERIOD.match(folded, word.end())}
    return spans, span_index, folded, offsets, undotted


class _AttributionTags(dict):
    """Keep unresolved titles out of speaker proofs and exact-shift repairs."""

    def __init__(self, *args, unresolved_titles=None):
        super().__init__(*args)
        self.unresolved_titles = unresolved_titles or {}


def get_attribution_tag_proofs(entries, source_text, established_names=(),
                               speaker_aliases=None):
    """Map batch indexes to uniquely resolved tags on the quotations they follow.

    A unique final fragment can carry a direct tag if the preceding spoken
    row supplies the rest of the quote.
    Repeated text stays uncheckable.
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
    from dialogue_spans import get_source_match_positions
    from speaker_identity import (get_alias_resolution_index,
                                  get_main_speaker_identity_key)
    aliases = speaker_aliases or {}
    established_names = set(established_names)
    # One ordered index over the registry's sources and targets plus every
    # established/cast label. It is the same lookup every hop below makes, and a
    # target or cast label main's key finds stops the walk (#2464 r6 B1/B2).
    alias_index = get_alias_resolution_index(aliases, established_names)
    # The tag and answer paths share one form/identity index (#2509, Rule 15).
    form_index, identities, established_forms, identity_labels = (
        _get_attribution_name_resolution(established_names, aliases, alias_index))
    roster_keys = {
        unicodedata.normalize("NFC", remove_silent_word_characters(label)).casefold()
        for label in established_names
    }
    spans, span_index, folded_source, source_offsets, undotted = _get_tag_source_index(
        source_text)
    # One folded traversal for the whole batch (#2316), so repeated retries do
    # not rescan the source and an occurrence count still spans every entry.
    folded_needles = [remove_silent_word_characters(entry.get("text", "").strip())
                      for entry in entries if entry.get("type") == "SPOKEN"]
    positions = get_source_match_positions(
        folded_source, [needle for needle in folded_needles if needle])
    source_digest = get_attribution_source_digest(source_text)
    context_digest = get_attribution_snapshot_digest([sorted(established_names), aliases])
    # An unencodable source has no digest, so it gets a memo of its own.
    attestation_memo = ({} if source_digest is None
                        else _get_tag_attestation_memo(source_digest))

    def resolve_name_speaker(name):
        """Speaker a tag or beat name resolves to, or None when unsure."""
        name = remove_silent_word_characters(name)
        if not _is_valid_tag_name(name):
            return None
        matched_form = form_index.resolve(name)
        candidates = identities.get(matched_form, ())
        titled = _uses_title_lookup(name)
        if None in candidates:
            return None
        exact_form = (
            matched_form is not None
            and get_main_speaker_identity_key(matched_form)
            == get_main_speaker_identity_key(name)
        )
        if not titled and len(candidates) == 1:
            if exact_form or matched_form in established_forms:
                return next(iter(candidates))
            # A fold-only match must not take its evidence from an alias's
            # bare form when main's key finds no spelling of the tag itself.
            # Fall through to the source-attested spelling (#2509).
        if titled:
            # #2386 / F4: source attestation cannot invent a titled identity.
            if exact_form:
                return next(iter(candidates)) if len(candidates) == 1 else None
            return _resolve_dotted_tag_speaker(
                name, identity_labels, candidates, aliases, alias_index)
        if not exact_form:
            attested = attestation_memo.get(name)
            if attested is None:
                attested = attestation_memo[name] = is_attested_name(name, source_text)
            if attested:
                # An ambiguous accent fallback cannot erase proof for the spelling
                # the source actually uses. Ambiguity on that spelling still abstains.
                return name.upper()
        return None

    def resolve_tag_speaker(match):
        """Speaker named by a direct or continuation tag, or None when unsure."""
        name = match["before"] or match["after"]
        if match["after"] and _TAG_OTHER_TITLE_START.match(name) and not _is_dotted_title_name(name):
            # A complete roster label such as MLLE ANNE still identifies
            # the speaker. Never infer a new identity across this period.
            label = " ".join(name.replace(".", "", 1).split())
            if form_index.resolve(label) is None:
                return None
            return resolve_name_speaker(label)
        if (match["after"] and len(name.split()) == 1
                and _TAG_PERIOD.match(match.string, match.end("after"))):
            # Source attestation alone would let "said J. P. Huddle."
            # prove J. Neither a partial roster name nor an alias suffices.
            key = unicodedata.normalize("NFC", remove_silent_word_characters(name)).casefold()
            # Keep the title guard when the matcher backed off a longer
            # subject ("Capt. Ben with the air of a tired man").
            if key not in roster_keys and (key not in undotted or key in _TAG_ABBREVIATIONS):
                return None
        return resolve_name_speaker(name)

    established_pool = established_names | set(aliases.values())

    def is_own_tag_subject(subject, speaker):
        """Whether a quotation's own tag subject names the continuation speaker.

        The resolved subject must join `speaker` the way validation joins an
        answer to tag evidence (`_is_same_tag_identity`), so the continuation
        never contradicts an answer that names the own tag's subject (#2387
        F1). A dotted title the cast does not establish ("Mr. Vholes" with
        no cast) does not resolve, so it is compared as written.
        """
        label = resolve_name_speaker(subject)
        if label is None and _uses_title_lookup(subject):
            label = remove_silent_word_characters(subject).upper()
        return label is not None and _is_same_tag_identity(
            label, speaker, established_pool)

    def get_following_tag_speaker(span_pos):
        """Speaker named by the tag immediately after a span, or None."""
        span_end = spans[span_pos][1]
        # Raw pair bounds already include the padding inside the closer.
        after_span = source_text[span_end:span_end + 160]
        if not after_span:
            return None
        direct = _get_direct_speech_tag(
            _fold_continuation_line_wraps(after_span[1:]), roster_keys)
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

    evidence = _AttributionTags()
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
        if end not in span_index:
            continue
        content_start, span_pos = span_index[end]
        raw_start, close = spans[span_pos]
        opener = raw_start - 1
        if start != content_start:
            # Whole-book validation sees both sides of a split. A suffix
            # alone does not prove the split, even if its words are unique.
            if (start < content_start or not source_text[start - 1].isspace()
                    or not index or entries[index - 1].get("type") != "SPOKEN"
                    or remove_silent_word_characters(source_text[content_start:start].rstrip())
                    != remove_silent_word_characters(entries[index - 1].get("text", "").strip())):
                continue
        after = source_text[close:close + 160]
        if not after or (source_text[opener], after[0]) not in _TAG_QUOTE_PAIRS:
            continue
        # The direct tag reads the paragraph with each single hard line wrap
        # as spaces of the same length, so a tag split by a wrap ("said Anna
        # / Vale.") is read and its offsets stay raw-source offsets for the
        # exact-shift repair (#2387). A paragraph break still ends it. The
        # continuation guards below get the same paragraph folded to single
        # spaces (#2391 r5).
        line_tail = _get_direct_tag_tail(after[1:])
        tail = _fold_continuation_line_wraps(after[1:])
        tag = _get_direct_speech_tag(line_tail, roster_keys)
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
                subject = remove_silent_word_characters(tag["before"] or tag["after"])
                if _is_valid_tag_name(subject) and _uses_title_lookup(subject):
                    evidence.unresolved_titles[index] = subject
                continue
            # Identity uses only fields the original evidence decision reads.
            # Opaque unrelated row metadata must not break the legacy projection.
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
        # An inverted tag that names one person ("says Mr. Ben with the air
        # of a tired man,") is kept, and the quotation inherits only when that
        # person is the continuation's speaker (#2387 F1).
        own_subject = None
        if _has_continuation_own_tag(tail):
            own_subject = _get_continuation_inverted_tag_subject(tail)
            if own_subject is None:
                continue
        # Otherwise a bare tag between this quotation and the previous one in
        # the same paragraph (``"Go," Nita said. "Now."``) names this
        # continuation's speaker. This is validation-only name evidence: it
        # never produces a proof, so it cannot reach the exact-shift repair.
        if (span_pos == 0 or start != content_start
                or source_text[opener] in _SINGLE_QUOTE_OPEN_CLOSE):
            continue
        prev_start, prev_end = spans[span_pos - 1]
        cur_start = spans[span_pos][0]
        if (prev_start <= 0 or prev_end >= len(source_text) or cur_start <= 0
                or (source_text[prev_start - 1], source_text[prev_end])
                not in _PAIRED):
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
        if own_subject is not None and not is_own_tag_subject(own_subject, speaker):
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
                # (#2391 r6 LOW 1). A named clause ("Kit asked herself.")
                # names its speaker, so its subject is resolved first. It
                # abstains only when it names someone else or cannot be
                # resolved (#2454). An inverted tag that names one person
                # ("says Mr. Ben with the air of a tired man,") is read the
                # same way (#2387 F1).
                gap_tail = _fold_continuation_line_wraps(gap)
                subject = (_get_continuation_named_clause_subject(
                    _get_continuation_guard_text(gap_tail))
                           or _get_continuation_inverted_tag_subject(gap_tail))
                paragraph_speakers.add(
                    speaker if subject is not None
                    and is_own_tag_subject(subject, speaker) else None)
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
    evidence = _AttributionTags(
        {index: proof["speaker"] for index, proof in proofs.items()},
        unresolved_titles=getattr(proofs, "unresolved_titles", None))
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
    answer_established = set(established_names) | set(known_names)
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
                    _resolve_attribution_answer(
                        name, aliases, alias_index, answer_established), [expected])):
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


def _has_conflicting_tag_title(subject, speaker, established_names):
    """An unresolved title can rule out an answer without naming a speaker."""
    from speaker_identity import get_main_speaker_identity_key, get_speaker_identity_key
    titles, words = _get_speaker_title_and_words(subject, compare_aliases=True)
    answer_titles, answer_words = _get_speaker_title_and_words(speaker, compare_aliases=True)
    titles = [title for title in titles if title in _COMPARABLE_TAG_TITLES]
    answer_titles = [title for title in answer_titles if title in _COMPARABLE_TAG_TITLES]
    if not titles or not words:
        return False
    # An extra word in St. John Rivers leaves St. John possible. A different
    # word in the same position (St. Clare) excludes it.
    surname = _get_st_surname_words(titles, words)
    answer_surname = _get_st_surname_words(answer_titles, answer_words)
    # The reader can stop at the J in St. J. Rivers. An initial on either
    # side leaves the surname uncertain, but outer titles can still conflict.
    if not any(len(get_speaker_identity_key(parts[0])) == 1
               for parts in (surname, answer_surname) if parts):
        if any(get_speaker_identity_key(a) != get_speaker_identity_key(b)
               for a, b in zip(surname, answer_surname, strict=False)):
            return True
    # A titled Saint John can fit St. John without proving they are the same person.
    if _is_dotted_title_name(subject) and titles == ["st"] and answer_surname:
        return False
    if answer_titles and not (answer_titles == ["st"] and surname):
        return answer_titles != titles
    # Mrs. Ada Vale may be Ada Vale herself. Only separate roster labels
    # for the same full name distinguish the two people here.
    if not (_MARRIED_WOMAN_TITLES.intersection(titles) and len(words) > 1):
        return False
    personal_key = get_main_speaker_identity_key(" ".join(words))
    if get_main_speaker_identity_key(speaker) != personal_key:
        return False
    if not any(get_main_speaker_identity_key(label) == personal_key for label in established_names):
        return False
    for label in established_names:
        label_titles, label_words = _get_speaker_title_and_words(label, compare_aliases=True)
        if (_MARRIED_WOMAN_TITLES.intersection(label_titles)
                and get_main_speaker_identity_key(" ".join(label_words)) == personal_key):
            return True
    return False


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
            subject = getattr(tag_evidence, "unresolved_titles", {}).get(i - 1)
            named = speaker.upper() not in ("UNKNOWN", "NARRATOR", "")
            if (subject and named
                    and _has_conflicting_tag_title(subject, speaker, established_names)):
                findings.append({"code": "speaker_contradicts_source_tag",
                                 "entry_number": i, "value": speaker,
                                 "source_line": source_line,
                                 "message": f"The title in {subject} conflicts with {speaker}."})
            if expected_speaker and named:
                from speaker_identity import (get_alias_resolution_index,
                                              resolve_speaker_label)
                if alias_index is None:
                    alias_index = get_alias_resolution_index(
                        aliases, established_names)
                    established_pool = established_names | set(aliases.values())
                canonical = _resolve_attribution_answer(
                    speaker.upper(), aliases, alias_index, established_names)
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
