"""Split a text into single-quoted speeches and find where each one can end.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import itertools
import re
from lazy_regex import lazy_compile
from recall_core import tokens
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    LOCAL_ELISION_RE as _LOCAL_ELISION,
    is_quote_reporting_tag as _is_quote_reporting_tag,
)

from roxy_quote_vocabulary import (
    _AUTO_GROUNDED_TAIL,
    _CHUNK_EDGE,
    _FULL_STOP,
    _LEADING_PAUSE_HALF,
    _MID_PHRASE_ELISIONS,
    _PADDED_SINGLE_OPENER,
    _PAIRED_QUOTE_CHARS,
    _SENTENCE_END,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
    _TRAILING_PAUSE_HALF,
)
from roxy_quote_marks import (
    _get_elided_word_before,
    _is_elided_word_before,
    _is_single_quote_opener,
    _iter_single_quote_paragraph_ends,
    _record_single_quote_closer,
)
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from lara_single_quote_marks import (
    DashSpeech,
    OpenSpeech,
    ReplyRange,
    _ATTRIBUTION_WINDOW,
    _GLUED_APOSTROPHE,
    _NESTED_CLAUSE_BREAK,
    _is_apostrophe_before_word,
    _is_apostrophe_shaped_opener,
    _is_paragraph_continuation_opener,
    _is_possessive_shaped_closer,
    _is_reopen_after_attribution,
    _is_reporting_tag_after,
)
from lara_paired_quotes import _paired_quote_intervals
from lara_single_quote_scan import get_single_quoted_speech_spans
from lara_pause_readings import (
    _CLAUSE_PUNCT,
    _PAUSE_CANDIDATE,
    _PLAIN_ELISION,
    _QUOTED_PAUSE,
    _WORDED_SINGLE_MARK,
    _get_double_quoted_ranges,
    _get_pause_across_cut,
    _get_pause_analysis,
    _get_single_turn_source,
    _is_cut_clause,
    _is_open_worded_cut_tail,
)


def _get_single_turn_ends(text, marks, start, stop, runs_on):
    """-> (ends, sure): the marks from `start` to `stop` that can end the single-quoted speech that `start` opens or reopens.

    With `sure` the speech goes no further than the last of them: that mark stands behind punctuation, and no quotation
    can be open inside the speech there.
    """
    ends, depth, most, doubt = [], 1, 1, False
    for at, kind in marks[bisect.bisect_left(marks, (start + 1,)):bisect.bisect_left(marks, (stop + 1,))]:
        if kind in ("close", "letter"):
            # An opener inside can be an apostrophe, as in `_find_single_turn_end`.
            if depth == 1 or doubt and kind == "close":
                ends.append(at)
            if kind == "close" and most == 1:
                return tuple(ends), True
            depth, most = max(depth - 1, 1), most - (kind == "close")
        elif kind == "open":
            depth, most = depth + 1, most + 1
            doubt = doubt or _is_apostrophe_shaped_opener(text, at)
    if runs_on and _is_paragraph_continuation_opener(text, start):
        # The missing closer has a reason, and so has an apostrophe. The speech goes on.
        ends = [at for at in ends if not _is_apostrophe_before_word(text, at, stop)]
    return tuple(ends), False


def _get_single_speeches(text, turns, is_cut, next_head=""):
    """-> (closed, speeches, open_ranges): what the marks prove about the single-quoted speeches of `turns` (#3784).

    `closed` maps each opener to the one closer in its paragraph. `speeches` holds `(start, end, reopened)` for each
    speech over several paragraphs, or into the next chunk. The marks at `reopened` open its later paragraphs, and `end`
    is its closer, or the end of its last paragraph if that has none. `open_ranges` holds
    `(start, stop, ends, runs_on, first)` for each paragraph whose end stays open, see `OpenSpeech`. The speech itself
    starts at `first`. The closer can be lost where the range goes on behind the last of `ends` without `runs_on`.
    With `is_cut`, more text follows this one. `next_head` is that text, or "" when it is not known.
    """
    source = _get_single_turn_source([text], True)
    quoted = _get_double_quoted_ranges(source)[0]  # As the search reads them: a quoted pause can stand inside one.
    marks = {opener: _get_single_turn_marks(source, opener, (), quoted, True)[0] for opener in {text[turn[0]] for turn in turns}}
    closed, speeches, open_ranges, paragraphs, reach = {}, [], [], {}, 0
    doubtful = {opener for opener, first, last, sure in turns
                if not sure and first == last and _is_opener_in_doubt(text, marks[text[opener]], opener, first)}
    for opener, first, last, sure in turns:
        if opener < reach:
            continue  # It opens inside a paragraph whose end is open.
        start, end = opener, first if sure else last
        for paragraph in (*_iter_single_quote_paragraph_ends(text, start + 1, end), None):
            stop = paragraph.start() if paragraph else end
            runs_on = paragraph is not None or is_cut and not sure and end >= len(text)
            if sure:
                ends, has_sure_end = () if paragraph else (end,), True
            else:
                ends, has_sure_end = _get_single_turn_ends(text, marks[text[start]], start, stop, runs_on)
                if first is None and start == opener and ends and _is_opener_in_doubt(text, marks[text[start]], start, ends[0]):
                    doubtful.add(start)
                # A term stands right behind a word (`the ‘Tern’ and`), and it never goes on in the next paragraph.
                runs_on = runs_on and not (ends and _is_single_opener_behind_word(text, start))
            tag = _find_tag_behind_lost_closer(text, marks[text[start]], start, ends[-1]) if ends and (paragraph or not runs_on) else None
            if tag is not None and ends:
                # The speech has lost its closer there, or it goes on up to the last mark.
                stop, ends, runs_on = stop if paragraph else ends[-1] + 1, tuple(at for at in ends if at < tag), False
            elif ends and not runs_on:
                stop = ends[-1] + 1
                if not sure and _is_paragraph_continuation_opener(text, start):
                    rest = next(_iter_single_quote_paragraph_ends(text, stop), None)
                    after = _get_text_start(source, rest.end()) if rest else -1
                    rest = rest.start() if rest else len(text)
                    if (after, "reopen") in marks[text[start]] and not has_sure_end:
                        # The next paragraph explains a missing closer.
                        stop, ends, runs_on = rest, _get_single_turn_ends(text, marks[text[start]], start, rest, True)[0], True
                    # Every mark can be an apostrophe here, so the closer can be lost (`‘Is that James’ hat? asked Mara.`).
                    # One of them can also end a term (`‘Fivers’ melted`), but not where a speech goes on.
                    elif all(_is_apostrophe_before_word(text, at, rest) for at in ends):
                        stop, ends = rest, ends if start == opener else ()
            if sure or start not in paragraphs:
                paragraphs[start] = stop, ends, runs_on
            if tag is not None or (paragraph or runs_on) and (_has_speech_inside(marks[text[start]], start, stop)
                                           or start == opener and _is_unclosed_opener_in_doubt(text, marks[text[start]], start, stop)
                                           or not ends and _find_unquoted_tag(text, start, stop) is not None
                                           or not paragraph and next_head and not _is_speech_running_into(next_head, text[start])):
                # The speech goes on around it, or it has lost its closer before it (`‘It rained. ‘Go,’ said Mara.`).
                doubtful.add(start)
            if len(ends) > 1 or ends and runs_on or start in doubtful or not sure and stop > end + 1:
                reach = stop
            if paragraph:
                start = _get_text_start(source, paragraph.end())  # Behind a quoted pause (`‘…’ ‘Go.’`), as the search reads it.
    first, reopened, end = None, [], 0
    for start, (stop, ends, runs_on) in sorted(paragraphs.items()):
        if first is not None and text[end:start].strip():
            speeches.append((first, end, tuple(reopened)))
            first = None
        if first is None:
            first, reopened = start, []
        else:
            reopened.append(start)
        if runs_on and not ends and start not in doubtful:
            end = stop
            continue
        if len(ends) == 1 and not runs_on and stop == ends[0] + 1 and start not in doubtful:
            closed[start] = ends[0]
            if reopened:
                speeches.append((first, ends[0], tuple(reopened)))
        else:
            open_ranges.append((start, stop, ends, runs_on, first))
            if reopened:
                speeches.append((first, end, tuple(reopened[:-1])))
        first = None
    if first is not None:
        speeches.append((first, end, tuple(reopened)))
    return closed, speeches, open_ranges


def _find_unquoted_tag(text, start, stop):
    """-> the place of the first punctuation mark in `text[start + 1:stop]` with a reporting tag right behind it, or None."""
    return next((mark.start() for mark in _TAG_LEAD_PUNCTUATION.finditer(text, start + 1, stop)
                 if _AUTO_GROUNDED_TAIL.match(text[mark.end():min(mark.end() + _ATTRIBUTION_WINDOW, stop)])
                 or _is_reporting_tag_after(text, mark.start(), stop)
                 # A tag that runs into the opener leads into that speech (`She asked ‘…?’`).
                 or _TAG_LEAD_PUNCTUATION.search(text, mark.end(), stop) is not None
                 and _is_quote_reporting_tag(text[mark.end():min(mark.end() + _ATTRIBUTION_WINDOW, stop)])), None)


def _find_tag_behind_lost_closer(text, marks, start, end):
    """-> the place of `_find_unquoted_tag` before the opener of a second speech, or None if each opener from `start` to
    `end` has its closer (`'Thank you, sir, said Mara. 'I am well.'` has lost one)."""
    inside = marks[bisect.bisect_left(marks, (start + 1,)):bisect.bisect_left(marks, (end,))]
    openers = [at for at, kind in inside if kind == "open"]
    if len(openers) <= sum(kind == "close" or kind == "letter" and not _is_apostrophe_before_word(text, at, end) for at, kind in inside):
        return None
    tags = (_find_unquoted_tag(text, before, at) for before, at in itertools.pairwise((start, *openers)))
    return next((tag for tag in tags if tag is not None), None)


def _has_speech_inside(marks, start, stop):
    """True when another quotation that ends behind punctuation opens from `start` to `stop`."""
    kinds = [kind for _, kind in marks[bisect.bisect_left(marks, (start + 1,)):bisect.bisect_left(marks, (stop,))]]
    return "open" in kinds and "close" in kinds[kinds.index("open"):]


def _is_speech_running_into(text, opener):
    """True when `text` can go on with a speech that `opener` has left open before it: it reopens the speech, or a mark can close it."""
    start = _get_text_start(text, 0)
    return (text[start:start + 1] == opener and _is_single_quote_opener(text, start, allow_padding=True)
            or _get_single_turns([text], opener=opener, scanned={})[0][1] is not None)


def _get_text_start(text, at):
    """-> the place of the first character from `at` on that is no space."""
    while text[at:at + 1].isspace():
        at += 1
    return at


def _is_single_opener_behind_word(text, start):
    """True when the text before the mark at `start` ends on a word in the same paragraph."""
    before = start
    while before and text[before - 1].isspace():
        before -= 1
    return text[before - 1:before].isalnum() and not _is_paragraph_continuation_opener(text, start)


# `‘You said that?’9`: a closer can stand between the punctuation of a speech and the number of a footnote.
_FOOTNOTE_LEAD = _SENTENCE_END | {","}
_TAG_LEAD_PUNCTUATION = lazy_compile(r"[,.!?…](?=\s)")
# These signs show that the mark before them closes (`'He said "run"', said Mara.`). Dots can begin a speech.
_NOT_BEHIND_OPENER = lazy_compile(rf"[,;:!?)\]]|{_FULL_STOP}")
# A mark that no opener of its kind asks for can still be the closer of a speech (`‘We left.' He nodded.`).
_WRONG_CLOSER = lazy_compile(r"(?<=[^\w\s‘'])['’′‛](?!\w)")
# Automatic quote conversion turns the apostrophe of a dropped letter the wrong way (`and ‘twas good`).
# A capital starts a speech there (`He said, ‘Till then we wait.`).
_TURNED_ELISION = lazy_compile(rf"(?:(?<=[^\W_] )|(?<=[^\W_][,;] ))‘(?={_STRAIGHT_SINGLE_ELISION.pattern})")
# A closer can lack the space behind it (`‘Hi,’she said`). An apostrophe can stand there too (`‘Well,’ow is he?’`).
_GLUED_CLOSER = lazy_compile(rf"(?<=[,.!?…;:—–])['’](?=[^\W\d_])(?!{_STRAIGHT_SINGLE_ELISION.pattern})", re.IGNORECASE)
# Its opener can stand in an earlier chunk. No English speech starts with these signs. It can start with a pause (`‘... and`).
_GERMAN_CLOSER = lazy_compile(r"(?<=\S)‘(?=[,;:)\]])|(?<=[.!?…])‘(?=[.!?](?!\s?\.))")


def _get_single_turn_marks(source, opener, breaks, quoted, padded=False):
    """-> (marks, stops) for one kind of single quote in the joined `source`.

    `marks` holds `(offset, kind)`. An "open" mark opens a quotation, a "reopen" or "edge" mark does so at the
    start of a paragraph or a chunk, and a "word" mark stands before an elided word that may also be speech
    (`'round`). A "close" mark follows punctuation. A "letter" mark follows a letter or a digit, so it closes a
    quotation or is an apostrophe. Marks inside the double-quoted speech of `quoted` belong to it.
    `stops` holds the offsets no turn passes: a paragraph end that the next paragraph does not reopen after, a
    reopening after a reporting tag, and the end of the text.
    """
    closer = _SINGLE_QUOTE_OPEN_CLOSE[opener]
    marks, stops, reopened = [], [len(source)], set()
    pair = 0
    for match in re.finditer(f"[{opener}{closer}]", source):
        at, char = match.start(), match.group()
        while pair < len(quoted) and quoted[pair][1] < at:
            pair += 1
        if pair < len(quoted) and quoted[pair][0] < at:
            continue
        before = source[at - 1] if at else " "
        is_open = bool(marks) and marks[-1][1] in ("open", "reopen", "edge")
        glued = (padded and char == closer and _GLUED_CLOSER.match(source, at) is not None
                 and (char == "’" or (source[at + 1].islower() or is_open) and (
                     before not in "—–" or is_open and _is_reporting_tag_after(source, at, len(source)))))
        # `‘Go.’‘Run!’` holds two speeches without a space between them.
        opens = (char == opener and not glued and not _LOCAL_ELISION.match(source, at)
                 and not (padded and (_GLUED_APOSTROPHE.match(source, at) or _TURNED_ELISION.match(source, at)
                                  or _GERMAN_CLOSER.match(source, at)))
                 and (_is_single_quote_opener(source, at)
                      or char == "‘" and before == "’" and not source[at + 1:at + 2].isspace()
                      or padded and _PADDED_SINGLE_OPENER.match(source, at)))
        closes = char == closer and (_record_single_quote_closer(source, at) or glued
                                     or padded and source[at + 1:at + 2].isdigit() and (
                                         before in _FOOTNOTE_LEAD or before.isalpha()
                                         or before.isspace() and source[at - 2:at - 1] == "”"))
        # A closer can be typed the wrong way round (`‘We left.‘, said Mara.`).
        closes = closes or padded and is_open and char == "‘" and _GERMAN_CLOSER.match(source, at) is not None
        if opens and closes:
            # A straight mark between punctuation marks opens only where a quotation can start, or right before italics (`—'_Go_`).
            opens = ((before.isspace() or before in "([{«»“”„\"") and _NOT_BEHIND_OPENER.match(source, at + 1) is None
                     or padded and re.match(r"[_*]{1,2}[^\W_]", source[at + 1:at + 4]) is not None)
        if opens:
            lead = at
            while lead and source[lead - 1].isspace():
                lead -= 1
            kind = ("reopen" if not lead or _BLANK_LINE.search(source, lead, at)
                    else "edge" if _CHUNK_EDGE in source[lead:at] else "open")
            if kind != "open" and lead:
                if _is_reopen_after_attribution(source, at, at_boundary=True):
                    kind = "open"
                    stops.append(lead)
                else:
                    reopened.add(lead)
        elif closes:
            if glued:
                kind = "letter"
            elif not before.isalnum():
                kind = "close"
            elif _get_elided_word_before(source, at) in _MID_PHRASE_ELISIONS:
                continue
            else:
                kind = "letter"
        elif (char == "'" and not (before.isalnum() or before in "‘’'‚")
              and _STRAIGHT_SINGLE_ELISION.match(source, at + 1) and not _PLAIN_ELISION.match(source, at)
              or padded and _TURNED_ELISION.match(source, at)):
            kind = "word"
        else:
            continue
        marks.append((at, kind))
    for found in breaks:
        lead = found.start()
        while lead and source[lead - 1].isspace():
            lead -= 1
        if lead not in reopened:
            stops.append(lead)
    return marks, sorted(stops)


def _get_marks_without_elisions(marks, stops):
    """-> `marks` without the "word" marks of each paragraph where every closer has an opener without them.

    The mark of `‘em` is an apostrophe there, as in `’em`, so it puts no end of a speech in doubt (#4250). Where a closer is
    left over, the mark can be the opener that it asks for (`He said ‘round the corner.’`), and then it stays.
    """
    result = []
    reopened = itertools.accumulate(kind in ("reopen", "edge") for _, kind in marks)
    for _, found in itertools.groupby(zip(marks, reopened, strict=True),
                                      key=lambda pair: (bisect.bisect_right(stops, pair[0][0]), pair[1])):
        paragraph, closers = [mark for mark, _ in found], 0
        for _, kind in reversed(paragraph):
            closers = closers + 1 if kind == "close" else max(closers - (kind in ("open", "reopen", "edge")), 0)
        result += paragraph if closers else [mark for mark in paragraph if mark[1] != "word"]
    return result


def _get_single_closer_level(source, at, stop):
    """-> how the text after a mark speaks for an end there.

    3 end of paragraph, 2 sentence mark, 1 clause mark or a pause of its own, 0 none.
    """
    after, edge = at + 1, False
    while after < stop and source[after].isspace() and source[after] not in "\r\n":
        edge = edge or source[after] == _CHUNK_EDGE
        after += 1
    if after >= stop:
        return 3
    if source[after] in _SENTENCE_END:
        return 2
    if source[after] in _CLAUSE_PUNCT or _QUOTED_PAUSE.match(source, after):
        return 1
    return 3 if edge and not source[after].islower() else 0


def _choose_single_turn_end(source, marks, ends, stop, following, padded=False):
    """-> (first, last, sure) for a turn that can end at each mark of `ends`, or None to read on.

    `following` is the kind of the opening mark that comes next. It is "" at the end of the paragraph, and
    "cut" where the text ends before the turn does.
    """
    letters = [mark for mark in ends if marks[mark][1] == "letter"]
    if not letters:
        return marks[ends[0]][0], marks[ends[0]][0], True
    levels = {mark: _get_single_closer_level(source, marks[mark][0], stop) for mark in letters}
    best = next((mark for mark in letters if _is_reporting_tag_after(source, marks[mark][0], stop)), None)
    if best is not None:
        sure = all(levels.get(mark, 3) < 2 for mark in ends if mark < best)
    elif len(letters) < len(ends) or following in ("reopen", "edge"):
        sure = False
    else:
        # Only the punctuation after the marks is left to decide. A later mark wins only at the paragraph's end.
        best = max(letters, key=levels.__getitem__)
        sure = (levels[best] > max((levels[mark] for mark in letters if mark != best), default=0)
                and (levels[best] == 3 or not any(levels[mark] for mark in letters if mark < best))
                and (levels[best] == 3 or following != "cut")
                # Nothing explains an earlier mark behind an ordinary word but an end (`the ‘sacking’ went on`).
                and not (padded and any(not _is_possessive_shaped_closer(source, marks[mark][0])
                                        and not _is_elided_word_before(source, marks[mark][0])
                                        for mark in letters if mark < best)))
    if sure:
        return marks[best][0], marks[best][0], True
    first, last = marks[ends[0]][0], marks[ends[-1]][0]
    if (following in ("open", "reopen", "edge") and ends[-1] in levels
            and (following != "open" or not levels[ends[-1]])
            and (_is_possessive_shaped_closer(source, last) or _get_elided_word_before(source, last)
                 or source[last - 1].isdigit())):
        return None
    return first, last, False


def _find_single_turn_end(source, marks, orphans, index, stop, complete, reopens=False, padded=False, even_ends=()):
    """-> (first, last, sure): where the turn that is open before `marks[index]` ends.

    `low` and `high` are the fewest and the most quotations that can be open, the turn included. The turn can end
    at a closing mark while `low` is 1, and must end at a "close" mark when `high` is 1. An end that leaves a
    later "close" mark without an opener (`orphans`) loses to one that explains it. With `reopens`, each paragraph
    that starts with the mark can go on with the turn. Without it, only the next one can.
    With `padded`, an apostrophe before the next word ends no paragraph that starts with the turn's mark, when the next
    paragraph reopens the turn or the text ends first (#3784). The paragraph has no other end then.
    `even_ends` comes from `_get_even_ends`.
    """
    low = high = 1
    typed = 0  # The marks that can open a term inside the turn or be an apostrophe. The mark of `'em` ("word") opens none.
    ends = []
    turn = index - 1
    asked = settled = reopened = has_term = can_elide = False
    checked = 0  # Each possible end before a run of elisions needs checking only once.
    # The place in `ends` where the paragraph starts, or None when something else than the mark starts it.
    earlier = 0 if padded and index and _is_paragraph_continuation_opener(source, marks[index - 1][0]) else None

    def get_proved_ends(at):
        return ends[:earlier] + [mark for mark in ends[earlier:] if not _is_apostrophe_before_word(source, marks[mark][0], at)]

    while index < len(marks) and marks[index][0] < stop:
        at, kind = marks[index]
        if kind == "letter" and typed:
            typed -= 1
            high -= 1  # A speech ends behind punctuation, so this one ends a term inside (`'You'd think 'dear' was'`).
            has_term = True
        elif kind in ("close", "letter"):
            typed -= kind == "close" and typed > 0
            if low == 1:
                ends.append(index)
                if kind == "close" and high == 1 and not (has_term and orphans[index]):
                    settled = True
                    break
            low = max(low - 1, 1)
            high = max(high - (kind == "close"), 1)
        else:
            if padded and kind == "reopen":
                if reopened and not reopens:
                    # An earlier turn has read the paragraphs behind this one.
                    stop = at
                    while source[stop - 1].isspace():
                        stop -= 1
                    break
                reopened = True
                ends = ends if earlier is None else get_proved_ends(at)
                earlier = len(ends)
            if ends and low == 1 and kind != "word":
                # After "the boys’ boat" a reopened paragraph can contain an unlisted
                # elision ("find ‘im"). Let the usual inner-quote scan try both readings
                # until the paragraph has a closer of its own (#4447).
                if asked and not (reopens and kind == "reopen"):
                    if not (can_elide and kind == "open" and source[at + 1:at + 2].islower()
                            and all(_is_apostrophe_before_word(source, marks[mark][0], at) for mark in ends[checked:])):
                        break
                if not asked and not orphans[ends[-1]]:
                    asked = True
                    if padded and kind == "open" and _is_apostrophe_shaped_opener(source, at) and turn >= 0 and not _is_reporting_tag_after(
                            source, marks[ends[-1]][0], stop):
                        even = even_ends[turn + 1]
                        if even is not None and even < stop:
                            return marks[ends[0]][0], even, False
                    chosen = _choose_single_turn_end(source, marks, ends, stop, kind, padded)
                    if chosen:
                        return chosen
                    can_elide = (padded and kind == "reopen" and turn >= 0
                                 and not _is_single_opener_behind_word(source, marks[turn][0])
                                 and _is_apostrophe_before_word(source, marks[ends[-1]][0], at))
                checked = len(ends)
            # A mark can open a quotation inside the turn or be an apostrophe (`'Oh! go 'long!'`).
            if padded and kind == "open" and _is_apostrophe_shaped_opener(source, at):
                typed += 1
            else:
                low += kind == "open"
            high += kind != "reopen"
        index += 1
    is_cut = not complete and stop == len(source)
    if earlier is not None and is_cut and not settled:
        ends = get_proved_ends(stop)
    if not ends:
        return None, stop, False
    fewest = min(orphans[mark] for mark in ends)
    best = [mark for mark in ends if orphans[mark] == fewest]
    for mark in ends:
        # A closer that nothing opens speaks against the tag, but not from another chunk.
        if orphans[mark] > fewest and marks[mark][1] == "letter" and _is_reporting_tag_after(source, marks[mark][0], stop):
            first, last = marks[mark][0], marks[best[0]][0]
            return (first, first, True) if _CHUNK_EDGE in source[first:last] else (first, last, False)
    if settled:
        return marks[best[0]][0], marks[index][0], len(best) == 1
    first, last, sure = _choose_single_turn_end(
        source, marks, best, stop, "cut" if is_cut else "", padded)
    if asked and len(best) > 1:
        first, sure = marks[best[0]][0], False
    return first, stop if is_cut and not sure else last, sure


def _get_even_ends(marks):
    """-> for each place in `marks`, the mark that closes a turn opened right before it when each opener has a closer.

    It is None where that never comes out even in the paragraph. The marks of `'em` ("word") and `goin'` (a "letter"
    without a term around it) are no quote marks here. One pass from the last mark back finds all of them.
    """
    turns, terms = [None] * (len(marks) + 1), [None] * (len(marks) + 1)
    for index in range(len(marks) - 1, -1, -1):
        at, kind = marks[index]
        if kind == "word":
            turns[index], terms[index] = turns[index + 1], terms[index + 1]
        elif kind == "open":
            behind = terms[index + 1]
            if behind is not None:
                turns[index], terms[index] = turns[behind + 1], terms[behind + 1]
        elif kind in ("close", "letter"):
            turns[index], terms[index] = at if kind == "close" else turns[index + 1], index
    return turns


def _is_opener_in_doubt(source, marks, start, end):
    """True when the mark at `start`, in the middle of a paragraph, can be an apostrophe: more marks open than close up to `end`.

    One of the openers is an apostrophe then, and the first one can be it too (`'ere she spoke. 'Go,' he said`).
    """
    index = bisect.bisect_left(marks, (start,))
    if marks[index][1] != "open" or not _is_apostrophe_shaped_opener(source, start):
        return False
    kinds = [kind for _, kind in marks[index:bisect.bisect_right(marks, (end, "~"))] if kind != "word"]
    return 2 * sum(kind in ("close", "letter") for kind in kinds) < len(kinds)


def _is_unclosed_opener_in_doubt(source, marks, start, stop):
    """True when the mark at `start` can be an apostrophe: none up to `stop`, the end of its paragraph, can close it.

    The end of a later paragraph proves nothing here. A mark that starts a paragraph is a quotation mark, except before a
    listed elision (`‘Twas late.`).
    """
    index = bisect.bisect_left(marks, (start,))
    return _is_apostrophe_shaped_opener(source, start) and (
        marks[index][1] == "open" or _STRAIGHT_SINGLE_ELISION.match(source, start + 1) is not None) and not any(
        kind == "close" or kind == "letter" and not _is_apostrophe_before_word(source, at, stop)
        for at, kind in marks[index:bisect.bisect_left(marks, (stop,))])


def _find_missing_closer(source, marks, index, first):
    """-> the first place where the turn that is open before `marks[index]` can have lost its closer, or None.

    A paragraph that starts with the turn's own mark goes on with it. After a chunk edge the text can be narration,
    except for the rest of a clause, and then the mark opens another turn.
    """
    at = marks[index - 1][0] if index else 0
    while index < len(marks) and marks[index][0] < first:
        after, kind = marks[index]
        edge = source.find(_CHUNK_EDGE, at, after) if kind in ("open", "reopen", "edge") else -1
        if edge >= 0 and not _is_cut_clause(source, edge, after):
            found = _NESTED_CLAUSE_BREAK.search(source, at + 1, edge)
            return found.start() if found else edge
        at = after
        index += 1
    return None


def _get_single_turns(chunks, *, before="", opener=None, complete=True, scanned=None):
    """-> [(start, first, last, sure)] for the single-quoted turns of the joined chunks, in order (#3368).

    The one place that decides where a single-quoted turn ends. The turn that opens at `start` ends at `first`
    when `sure`. Otherwise the marks have more than one reading, and it ends somewhere from `first` to `last`.
    `first` is None when no mark can close it. With `opener`, a turn is already open where the chunks start, and
    its `start` is -1. `before` is the text before the chunks, and more text follows them unless `complete`.
    Offsets count from the first chunk, and one edge separates two chunks. Each mark is read a fixed number of
    times, so the search is linear and needs no length limit.
    `scanned` holds the ends that the scan found, by opener. After a turn that is not `sure`, the search goes on from
    that end, because the turn must not hide the speeches behind it. Then turns can overlap, and the search also knows
    a padded opener (#3784).
    """
    padded = scanned is not None
    source = _get_single_turn_source([before, *chunks] if before else chunks, padded)
    shift = len(before) + 1 if before else 0
    if opener and before:
        # The turn is already open. Of the text before the chunks, only a pause that their edge cuts in two counts.
        half = _get_pause_across_cut(before, chunks[0])[1]
        source, shift = " " * len(half) + source[shift + len(half):], 0
    breaks = list(_iter_single_quote_paragraph_ends(source))
    quoted, unclosed = _get_double_quoted_ranges(source)
    kinds = []
    for mark in _SINGLE_QUOTE_OPEN_CLOSE:
        marks, stops = _get_single_turn_marks(source, mark, breaks, quoted, padded)
        if padded:
            marks = _get_marks_without_elisions(marks, stops)
        even_ends = _get_even_ends(marks) if padded else ()
        orphans, count, stop = [0] * len(marks), 0, len(stops) - 1
        for index in range(len(marks) - 1, -1, -1):
            at, kind = marks[index]
            while stop and stops[stop - 1] > at:
                stop -= 1
                count = 0
            orphans[index] = count
            count = count + 1 if kind == "close" else count if kind == "letter" else max(count - 1, 0)
        kinds.append((mark, marks, stops, orphans, even_ends))
    turns = []
    at = reach = 0

    def find_end(marks, orphans, even_ends, index, stop, reopens=False):
        first, last, sure = _find_single_turn_end(
            source, marks, orphans, index, stop, complete, reopens, padded, even_ends)
        lost = None if first is None else _find_missing_closer(source, marks, index, first)
        return (first, last, sure) if lost is None else (lost, last, False)

    if opener:
        _, marks, stops, orphans, even_ends = next(kind for kind in kinds if kind[0] == opener)
        turns.append((-1, *find_end(marks, orphans, even_ends, 0, stops[0])))
        at = turns[0][2] + 1
    cursors = [0] * len(kinds)
    while True:
        starts = []
        for number, (_, marks, _, orphans, _) in enumerate(kinds):
            index = cursors[number]
            while index < len(marks) and (marks[index][0] < at or marks[index][1] in ("close", "letter")
                                          or marks[index][1] == "word" and not orphans[index]):
                index += 1
            cursors[number] = index
            if index < len(marks):
                starts.append((marks[index][0], number))
        if not starts:
            break
        start, number = min(starts)
        _, marks, stops, orphans, even_ends = kinds[number]
        index = cursors[number]
        # A turn that is not sure has read the paragraphs up to `reach`. A second look at them all would not be linear.
        first, last, sure = find_end(marks, orphans, even_ends, index + 1, stops[bisect.bisect_right(stops, start)],
                                     reopens=padded and start >= reach)
        if marks[index][1] == "word" and not sure:
            at = start + 1
            continue
        sure = sure and not (padded and _is_opener_in_doubt(source, marks, start, first))
        turns.append((start, first, last, sure))
        at = last + 1
        if padded and not sure and first != last:
            at, reach = scanned.get(start, last) + 1, max(reach, last)
    found = []
    pair = 0
    for start, first, last, sure in turns:
        # A double mark without a closer can be a stray one, or its speech holds the mark that ends the turn.
        while sure and pair < len(unclosed) and unclosed[pair][1] < first:
            pair += 1
        sure = sure and not (pair < len(unclosed) and unclosed[pair][0] < first)
        found.append((start - shift, first if first is None else first - shift, last - shift, sure))
    return found


def is_turn_after_pause(analysis):
    """True when the chunk holds a single-quoted turn that a cut pause leads into. A split of the chunk needs to know."""
    from sieg_chunk_analysis import as_chunk_analysis
    return bool((as_chunk_analysis(analysis).chunk_quote_context or {}).get("single_turns"))


def _get_chunk_turns(turns, offset, size):
    """-> the turns that touch the chunk at `offset`, counted from its start."""
    found = []
    for number in range(bisect.bisect_left(turns, offset, key=lambda turn: turn[2]), len(turns)):
        start, first, last, sure = turns[number]
        if start >= offset + size:
            break
        found.append((start - offset, first if first is None else first - offset, last - offset, sure))
    return tuple(found)


def _get_reopened_turn_start(text, turns):
    """-> where the single-quoted turn opens that a later paragraph of the chunk reopens and a later chunk can end."""
    return next((start for start, first, last, _ in turns
                 if first is not None and last >= len(text) and _BLANK_LINE.search(text, start)), None)


def _is_pause_leading_into_turn(text, leading, turns):
    """Does the cut pause that ends with `leading` belong to the single-quoted turn that runs out of `text`? (#3803)

    The turn surrounds the pause, starts right after it, or is the one that a later paragraph reopens.
    """
    start = next((start for start, _, last, _ in turns if last >= len(text)), None)
    return start is not None and (start < 0 or not text[len(leading):start].strip()
                                  or start == _get_reopened_turn_start(text, turns))


def _agrees_with_open_turn(regions, enclosing):
    """False when a turn is `enclosing` the cut pause, and a misread closer gives its next words to the narrator."""
    return not enclosing or next((region["type"] == "SPOKEN" for region in regions if tokens(region["text"])), True)


def _get_loose_turn_ranges(text, turns, known):
    """-> the stretches of the single-quoted turns that open in the chunk and are not at an opener of `known`.

    The marks alone do not tell a speech from a title there. The gate leaves these rows to the model.
    """
    return [(start, min(last + 1, len(text))) for start, _, last, _ in turns if start >= 0 and start not in known]


def _get_role_regions(text, start, spans):
    """Split `text[start:]` where Auto's `spans` settle a speech. -> (regions, terms, open_ranges)

    A quotation that Auto calls narration stays in its sentence, and so does one that Auto leaves to the reply.
    `terms` lists the paired ones, whose marks are then part of the sentence. No row inside `open_ranges` is checked.
    """
    regions, terms, open_ranges = [], [], []
    for first, last, role in (*spans, (len(text), len(text), "SPOKEN")):
        if isinstance(role, DashSpeech):
            narration = text[start:first].strip()
            if narration:
                regions.append({"type": "NARRATOR", "text": narration})
            speech = text[role.body_start:last + 1].strip()
            if speech:
                regions.append({"type": "SPOKEN", "text": speech})
            start = last + 1
            continue
        single = text[first:first + 1] in _SINGLE_QUOTE_OPEN_CLOSE
        if role != "SPOKEN":
            if not single:
                terms.append((first, last + 1))
            if role is None or isinstance(role, (OpenSpeech, ReplyRange)):
                open_ranges.append((first, last + 1))
            continue
        narration = text[start:first].strip()
        if narration:
            regions.append({"type": "NARRATOR", "text": narration})
        speech = text[first:last + 1] if single else text[first + 1:last]
        for part in _BLANK_LINE.split(speech):
            part = part.strip() if single else part.strip().removeprefix(text[first:first + 1])
            if part:
                regions.append({"type": "SPOKEN", "text": part})
        start = last + 1
    return regions, terms, open_ranges


def _is_tagged_speech(regions, number):
    """True for a quotation that ends as speech does and has a reporting tag after it. No title reads like that."""
    return (regions[number]["text"][-1] in {",", *_SENTENCE_END} and number + 1 < len(regions)
            and regions[number + 1]["type"] == "NARRATOR"
            and _is_mixed_sibling_reporting_tag(regions[number + 1]["text"]))


def _get_unsettled_regions(regions, carried, runs_on):
    """-> the numbers of the regions that hold a quotation of their own, speech or title.

    Where a turn crosses an edge of the chunk, Auto does not read the chunk. The marks then settle only the speech
    that runs into it (`carried`), the one that `runs_on` at its end, and any with a reporting tag.
    """
    narration = [number for number, region in enumerate(regions) if region["type"] == "NARRATOR"]
    first, last = (narration[0], narration[-1]) if narration else (len(regions), -1)
    return [number for number, region in enumerate(regions)
            if not (carried and number < first or runs_on and number > last) and tokens(region["text"])
            and (not _is_tagged_speech(regions, number) if region["type"] == "SPOKEN"
                 else any(_is_single_quote_opener(region["text"], mark.start())
                          for mark in _WORDED_SINGLE_MARK.finditer(region["text"])))]


def _has_cut_single_turn(analysis):
    """True when a single-quoted turn runs into the chunk or out of it."""
    return not _SINGLE_QUOTE_OPEN_CLOSE.keys().isdisjoint(
        (analysis.initial_outer_opener, analysis.final_outer_opener))


def _get_cut_word_regions(text, analysis):
    """-> the regions that a resume compares `by_word` with the saved rows. Words whose role the reply settled have none.

    Those are the words of `unsettled_regions`, and beside a single-quoted turn also the unverified stretches.
    """
    from sieg_chunk_analysis import as_chunk_analysis
    analysis = as_chunk_analysis(analysis)
    unsettled = analysis.unsettled_regions
    ranges = (sorted(analysis.unverified_carried_ranges)
              if analysis.check_cut_word_roles and _has_cut_single_turn(analysis) else ())
    found, at = [], 0
    for number, region in enumerate(analysis.regions):
        start = text.find(region["text"], at)
        if number in unsettled or (ranges and start < 0):
            found.append(dict(region, type=None))
            continue
        at = start + len(region["text"])
        for first, last in ranges:
            if start < last and first < at:
                found.extend(({**region, "text": text[start:max(start, first)]}, {"type": None, "text": text[max(start, first):last]}))
                start = last
        found.append({**region, "text": text[start:at]} if ranges else region)
    return [dict(region, by_word=True) for region in found]


def _get_cut_pause_analysis(text, result, singles, complete, context, open_turn):
    """Overlay the pauses of the chunk, and those its edges cut in two, on `result`."""
    before, after = context["previous_tail"], context["next_head"]
    complete = complete and _PAUSE_CANDIDATE.search(text)
    leading = before and _LEADING_PAUSE_HALF.match(text) and _TRAILING_PAUSE_HALF.search(before)
    trailing = after and _TRAILING_PAUSE_HALF.search(text) and _LEADING_PAUSE_HALF.match(after)
    if not (complete or leading or trailing):
        return result
    if singles is None:
        singles = get_single_quoted_speech_spans(text, mixed_siblings=context["mixed_siblings"])
    return _get_pause_analysis(text, result, singles, complete, context["mixed_siblings"], before, after,
                               open_turn=open_turn)


def _has_worded_paired_quote(text):
    """True when `text` contains a paired quote with words, closed or left open at the end."""
    if not any(char in _PAIRED_QUOTE_CHARS for char in text):
        return False
    unpaired = []
    paired = _paired_quote_intervals(text, 0, len(text), [], unpaired, keep_open_turn=True)
    if any(tokens(text[a + 1:b]) for a, b in paired):
        return True
    return (len(unpaired) == 1 and unpaired[0][1] == len(text)
            and _is_open_worded_cut_tail(text, unpaired[0][0]))
