"""Pair the quotation marks of a text and find what stands outside the pairs.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import re
from lazy_regex import lazy_compile
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    LINE_BREAK as _LINE_BREAK,
    _PAIRED_MARK_RE,
    _is_closer_shaped as _is_straight_closer_shaped,
    get_dash_mark as _get_dash_mark,
    get_guillemet_direction as _get_guillemet_direction,
    get_masked_inner_quotes as _get_masked_inner_quotes,
    is_inch_mark as _is_inch_mark,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_speech_opener_shaped as _is_straight_opener_shaped,
)

from roxy_quote_vocabulary import (
    _DOUBLE_QUOTE_PAIRS,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SIBLING_TAG_VERB_RE,
    _SINGLE_QUOTE_MARKS,
)
from roxy_quote_marks import (
    _contains_paired_quote,
    _is_nested_english_opener,
    _single_quote_span_limit,
)
from roxy_speaker_phrases import _is_evidence_upper_initial
from roxy_quote_source_evidence import (
    _get_sibling_source_kind,
    _is_mixed_sibling_reporting_tag,
    _is_standalone_sibling_tag,
    _is_unverified_reporting_clause,
)
from lara_single_quote_marks import (
    _NEXT_SINGLE_MARK,
    _SPEECH_SPAN_FINAL,
    _is_paragraph_continuation_opener,
    _is_reopen_after_attribution,
    is_paragraph_final_closer,
    is_paragraph_initial_opener,
)


def _paired_quote_intervals(text, start, end, continuations=None, unpaired=None, *,
                            content_marks=(), keep_open_turn=False, close_digit_self_pair=False):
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
    marks = {*_SELF_PAIRED, "„", *pairs, *closers}
    intervals = []
    # What a walk that failed already read, so the next walk does not read the
    # rest of the text again (#3926). Below the top level, the walk looks only at
    # the closer that the innermost level waits for. At the top level it also
    # looks at the kind of the outer opener.
    lost = set()  # (mark, closer): from this mark on, an inner level never finds this closer
    open_states = {}  # (mark, outer opener) -> (paragraphs reopened from there on, is only one level open at the end)
    blank_lines = None
    begin = start
    while True:
        stack = []
        inner = []  # for each open level under the top one, its `lost` rows if the walk fails
        seen = []  # (mark, paragraphs reopened before it) at the top level of the open quote
        later = None  # the `open_states` row that settles the rest of this walk
        reopened = set()  # the continuation marks of the open top-level quote
        outer_open = -1
        floor = begin  # a stretch never starts before the walk that found it
        pos = begin - 1
        while (pos := pos + 1) < end:
            char = text[pos]
            if char not in marks or pos in content_marks:
                continue
            depth = len(stack)
            if depth == 1 and unpaired is not None:
                later = open_states.get((pos, text[outer_open]))
                if later is not None:
                    break
                seen.append((pos, len(reopened)))
            elif depth > 1:
                if (pos, stack[-1]) in lost:
                    break
                inner[-1].append((pos, stack[-1]))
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
                    # When an outer speech or inner straight quotation is already open,
                    # a digit-preceded closing mark (`"1984"`) closes that quote rather
                    # than acting as an inch mark (#2314, #2815, #4776).
                    if (close_digit_self_pair and stack and stack[-1] == char
                            and not _is_inch_mark(text, pos, char, True, opener=char)):
                        stack.pop()
                    elif (reading and unpaired is not None and len(stack) == 1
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
            if depth and len(stack) > depth:
                inner.append([])
            elif depth > 1 and len(stack) < depth:
                inner.pop()
            if broken:
                inner.clear()
                stack.clear()
                outer_open = -1
                floor = pos + 1
                continue
            if was_empty and stack:
                outer_open = pos
                reopened.clear()
                seen.clear()
            elif not was_empty and not stack:
                if reopened:
                    following = -1
                    for blank in _BLANK_LINE.finditer(text, outer_open, pos):
                        if blank.end() <= following:
                            continue  # the same run of blank lines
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
        lost.update(*inner)
        reopened_count, only_level = later or (0, len(stack) == 1)
        reopened_count += len(reopened)
        open_states.update(((at, text[outer_open]), (reopened_count - before, only_level)) for at, before in seen)
        # For a cut pause the next chunk can finish this turn. Keep the
        # paragraph openers together only if every paragraph reopened it.
        if keep_open_turn and only_level and reopened_count:
            if blank_lines is None:
                blank_lines = [blank.start() for blank in _BLANK_LINE.finditer(text, start, end)]
            if reopened_count == len(blank_lines) - bisect.bisect_left(blank_lines, outer_open):
                unpaired.append((outer_open, end))
                return intervals
        stop = _get_unpaired_opener_stop(text, outer_open, end, pairs)
        unpaired.append((outer_open, stop))
        begin = stop


# A closer that was printed as an opener (`“Go on,“ he said.`). A quotation behind the space makes it an opener (`—“ ‘No.’`).
_OPENER_AS_CLOSER = lazy_compile(r"(?<=[^\s(\[{])[“»](?:\s*\Z|\s+[^\s" + re.escape("".join(sorted(
    _PAIR_OPENERS | _SINGLE_QUOTE_MARKS))) + r"]|[,;:!?)\]}—–-]|\.(?!\.))")


def find_speech_closer(texts, opener, *, is_lead_in=False):
    """-> (text number, offset) of the mark that closes a speech, or None when it lost its closer (#3244).

    `texts` start at the first paragraph that the open speech runs into without a mark. An inner quotation closes in
    its own paragraph. A paragraph that opens with a quotation is the next turn: a speech that repeats its opener does so in
    every paragraph (`_paired_quote_intervals`), and this one did not. Such a speech, like one that no mark ends,
    stops with the paragraph it was opened in, and so does one with an inner quotation that is open where a text ends.
    A straight mark that can open or close settles nothing, so it counts as the closer.
    A closing mark of another kind also ends the speech (`“Go on," he said.`), unless its own opener stands before it.
    With `is_lead_in` that paragraph was only the start (`“Dear Ann,`), and the next quotation ends the speech.

    `_get_unclosed_openers` can't answer this: it reports a quoted letter that closes, and it reads no straight marks.
    """
    closers = {closer for left, closer in _DOUBLE_QUOTE_PAIRS if left == opener}
    level = 1
    for number, text in enumerate(texts):
        inner_end = len(text)  # where the paragraph of the open inner quotation ends
        others, others_end = [], 0  # the open quotations of another kind, and where their paragraph ends
        for match in _PAIRED_MARK_RE.finditer(text):
            mark, at = match[0], match.start()
            if _is_inch_mark(text, at, mark, True, opener=opener):
                continue
            if at > inner_end:
                return None
            if at < others_end and others and (others[-1], mark) in _DOUBLE_QUOTE_PAIRS:
                others.pop()
                continue
            if mark == "”" and is_paragraph_initial_opener(text, at):
                mark = "“"
            if mark not in _SELF_PAIRED:
                is_opener = mark in _PAIR_OPENERS and mark not in closers and not _OPENER_AS_CLOSER.match(text, at)
            else:
                is_opener = _is_straight_opener_shaped(text, at)
                if is_opener == _is_straight_closer_shaped(text, at):
                    return number, at
            if not is_opener:
                level -= 1
                if not level:
                    return number, at
                if level == 1:
                    inner_end = len(text)
                continue
            if mark == opener and _is_paragraph_continuation_opener(text, at):
                return (number, at) if is_lead_in else None
            blank = _BLANK_LINE.search(text, at)
            end = blank.start() if blank else len(text)
            if mark == opener:
                inner_end = end
                level += 1
            else:
                others = [*others, mark] if at < others_end else [mark]
                others_end = end
        if level > 1:
            return None
    return None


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
    # Look for the paragraph's end only up to the next mark, not to the end of a long paragraph (#3926).
    closer = text.find(text[index], index + 1)
    return (closer >= 0 and _BLANK_LINE.search(text, index + 1, closer) is None
            and _get_straight_term_close(text, index, closer + 1) is not None)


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
        if close is None:
            return None
        index = text.find(mark, close + 1, end)
        if stop_at_speech and _is_straight_utterance(text, close, end if index < 0 else index):
            return None
        if index >= 0 and _is_straight_closer_shaped(text, index):
            return close + 1
    return None


def _is_quote_reopener(mark, outer_opener, openers):
    if outer_opener is not None:
        return mark == outer_opener
    return mark in openers or mark in _SELF_PAIRED


def _has_guillemet_interruption(body):
    """A new turn or a two-sided remark can interrupt one printed speech."""
    if "—" not in body and "–" not in body:
        return False
    masked, _ = _get_masked_inner_quotes(body)
    if re.search(rf"{_LINE_BREAK}[{_HORIZONTAL_SPACE}]*[—–]", masked):
        return True
    # Start at the first candidate only. Retrying a scan of the remaining
    # speech at every punctuation mark can make a long paragraph quadratic.
    first = re.search(r"[,!?….]\s*[—–]", masked)
    return bool(first and re.match(r"\s*\S.*[—–]\s*\S", masked[first.end():], re.S))


def _get_wrapped_quote(text, start, end, find_close, open_end=False):
    """-> (opener, closer) of a quotation that opens on this dash line and closes below it, or None.

    With `open_end` a quotation that begins the turn can go on in the next
    chunk. The closer is then the end of the text.
    """
    pos = start
    while pos < end:
        close = find_close(pos) if text[pos] in _PAIRED_QUOTE_CHARS else None
        if (open_end and close == -1 and not text[start:pos].strip(_HORIZONTAL_SPACE)
                and not re.search("[—–]", text[pos:end])):
            return pos, len(text)
        if close is None or close < end:
            pos = close + 1 if close is not None and close > pos else pos + 1
            continue
        line = text.rfind("\n", 0, close) + 1
        while text[line] in _HORIZONTAL_SPACE:
            line += 1
        # A straight mark in another paragraph can be a new opener. A closer
        # in another dash turn leaves both turns to the reply.
        if (_get_dash_mark(text, line)[1] == "strong"
                or text[pos] in _SELF_PAIRED and _BLANK_LINE.search(text, end, close)):
            return None
        return pos, close
    return None


def _get_wrapped_line_start(text, at):
    """-> where a row that a line break splits before this dash can begin.

    The row can start after the last quotation mark, dash line or blank line.
    """
    start = at
    while start and text[start - 1] not in _PAIRED_QUOTE_CHARS:
        if text[start - 1] == "\n":
            above = text[text.rfind("\n", 0, start - 1) + 1:start - 1].strip(_HORIZONTAL_SPACE + "\r")
            if not above or _get_dash_mark(above, 0)[0]:
                break
        start -= 1
    return start


def _get_unpaired_quote_stretches(text, *, content_marks=()):
    """-> the `(begin, end)` stretches neither Auto pairing can pair (#2815).

    Empty when either pairing balances. Otherwise each stretch is where both
    readings fail: the strict pairing and the one that continues a speech
    into the next paragraph (`_paired_quote_intervals`).
    """
    strict, continued = [], []
    _paired_quote_intervals(text, 0, len(text), unpaired=strict, content_marks=content_marks)
    if not strict:
        return []
    _paired_quote_intervals(text, 0, len(text), [], continued, content_marks=content_marks)
    # Both lists are in text order and their stretches do not overlap, so one
    # pass over the two finds every overlap (#3926).
    shared, first = [], 0
    for low, high in strict:
        while first < len(continued) and continued[first][1] <= low:
            first += 1
        for at in range(first, len(continued)):
            other_low, other_high = continued[at]
            if other_low >= high:
                break
            if max(low, other_low) < min(high, other_high):
                shared.append((max(low, other_low), min(high, other_high)))
    return shared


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
