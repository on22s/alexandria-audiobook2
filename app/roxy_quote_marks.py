"""Quote-mark classification helpers: opener, closer, apostrophe, and inch mark."""

from functools import lru_cache
from lazy_regex import lazy_compile
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    classify_german_high_marks as _classify_german_high_marks,
    is_inch_mark as _is_inch_mark,
    is_speech_opener_shaped as _is_straight_opener_shaped,
)

from roxy_quote_vocabulary import (
    _DOUBLE_QUOTE_PAIRS,
    _MID_PHRASE_ELISIONS,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
)

# A Hangul syllable or jamo, as in the particle of `‘…했다.’라고` (#3054).
_KOREAN_GLUED_PARTICLE = lazy_compile("[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
# A curly mark whose own word shows an elision (#3322): `em` (them) or `n`
# (and) in lower case, straight after a word and one space, and followed by
# one space and a lower-case word (`give ‘em a hand`, `rock ‘n roll`), or `‘n’`.
# A hyphen, dash, comma, ellipsis or stop after the word may be a stammer or a
# hesitation that opens speech (`‘n-no`, `‘em… I`), and any other word, a
# capital, a digit or another lead may open speech (`‘Tis`, `‘Em,`, `‘20`), so
# main decides.
# A curly mark whose own word shows an elision (#3322) — imported from
# dialogue_spans.LOCAL_ELISION_RE (Rule 15).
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
_FINAL_WORD = lazy_compile(r"(?<![^\W\d_])[^\W\d_]+$")
_DOUBLE_QUOTE_PAIR_SET = frozenset(_DOUBLE_QUOTE_PAIRS)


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


@lru_cache(maxsize=4)
def _get_nested_english_openers(text):
    """-> each `“` that opens an English quote inside `„` speech.

    `dialogue_spans` keeps only its last text. The reporting tag checks ask about
    other texts between two marks of a chunk, so the chunk was read again for each mark (#3926).
    """
    return frozenset(_classify_german_high_marks(text)[1])


def _is_nested_english_opener(text, index):
    """Does this `“` open an English quote inside `„` speech (#2775)?"""
    return index in _get_nested_english_openers(text)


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


def _is_possessive_shaped_mark(text, index):
    """Does the mark at `index` follow an `s` and precede whitespace (`dogs’ `)?

    The closer walkers (`_walk_single_quote_closer`,
    `_get_scene_continuation_span`) send this shape to the possessive reading:
    the mark can be a plural possessive or the end of a speech whose last word
    ends in `s`.
    """
    return (index > 0 and text[index - 1].lower() == "s"
            and index + 1 < len(text) and text[index + 1].isspace())
