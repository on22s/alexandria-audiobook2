"""Scan a text for single-quoted speech and decide which spans to adopt.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import itertools
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    get_guillemet_direction as _get_guillemet_direction,
    is_inch_mark as _is_inch_mark,
)

from roxy_quote_vocabulary import (
    _AUTO_CONTEXT,
    _PAIRED_CLOSERS,
    _SCENE_BREAK_RE,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
)
from roxy_quote_marks import (
    _contains_paired_quote,
    _contains_paired_quote_cached,
    _find_orphan_single_closer,
    _has_balanced_single_quotes_in_slice,
    _is_elided_word_before,
    _is_nested_english_opener,
    _is_possessive_shaped_mark,
    _is_single_quote_apostrophe,
    _is_single_quote_opener,
    _record_single_quote_closer,
    _single_quote_span_limit,
)
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_auto_quote_roles import _AUTO_REPORTING_CLAUSES, _is_auto_reporting_subject
from lara_single_quote_marks import (
    _ATTRIBUTION_WINDOW,
    _GLUED_APOSTROPHE,
    _NEXT_SINGLE_MARK,
    _SPEECH_SPAN_FINAL,
    _is_paragraph_continuation_opener,
    _is_reporting_tag_after,
)
from lara_paired_quotes import (
    _get_mixed_sibling_evidence,
    _paired_quote_intervals,
    _paired_quote_ranges,
)
from silent_word_characters import remove_silent_word_characters


def _has_reporting_tag_behind(text, at, stop):
    """Does a reporting tag follow the mark at `at`, also when a silent character splits its verb (#3245)?"""
    tail = remove_silent_word_characters(text[at:min(at + 1 + _ATTRIBUTION_WINDOW, stop)])
    return _is_reporting_tag_after(tail, 0, len(tail))


def _has_only_nested_single_quotes_in_paired(text, start, end, memo=None):
    """True when paired quotes balance and any inner single quotes stay balanced inside them."""
    intervals = _paired_quote_intervals(text, start, end, close_digit_self_pair=True)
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


def _get_scene_continuation_span(text, opener, boundary, spans, memo=None, *, outside_pair=False):
    """Look for the missing closer in the next paragraph, within the original span limit."""
    from bisect import bisect_left

    limit = min(len(text), opener + _SINGLE_QUOTE_MAX_SPAN + 1)
    scene = _SCENE_BREAK_RE.match(text, boundary, limit)
    marker = scene
    if not scene and outside_pair:
        # A separate double-quoted turn can make an inner quote look like
        # the first speech. Check the same outer reading as for U+2029
        # (#3191). Without that competing pair the failed range already
        # defers, and the paragraph boundary stands (#2331).
        marker = _BLANK_LINE.match(text, boundary, limit)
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
            in_self = bool(dq_stack and dq_stack[-1] == char)
            if not _is_inch_mark(text, pos, char, inside_speech=in_self, opener=char if in_self else None):
                if in_self:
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
                or (_is_possessive_shaped_mark(text, pos) and has_paired
                    and (scene or not _has_reporting_tag_behind(text, pos, search_limit)))
            )
            if not is_apostrophe:
                end = pos
                break
        if char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, pos):
            return None
        if (char in ("\u2019", "'") and char != closer
                and not _is_single_quote_apostrophe(text, pos, marker.end(), search_limit)):
            return None
    if end <= marker.end() or dq_stack:
        return None
    if not scene:
        span = opener, opener + 1, end, end
        # The mark that closes `“in 1984”` is no inch mark, so ask the reader that pairs the marks.
        # A two-paragraph single-quoted speech without inner double quotes also joins when closed by a reporting tag (#4776).
        if is_speech_shaped_single_span(text, span) and (
                _paired_quote_intervals(text, opener + 1, end, close_digit_self_pair=True)
                or _has_reporting_tag_behind(text, end, len(text))):
            return span
        return None
    if sentence_end != end - 1:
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


def _scan_single_quoted_speech_spans(text, *, mixed_siblings=True, pieces=None, joins_paragraphs=False, follows_pair=False):
    """-> (spans, failed_ranges, ambiguous_marks, elision_spans,
    settled_levels); the one scan (#2331).

    `elision_spans` holds, for each top-level closer recorded as a possible
    dialect elision, the span the elision reading would give instead. They are
    never speech; they only let the analysis see a nested quote that reading
    would put inside the speech (#2709). `settled_levels` holds, for each
    word-final closer settled because an enclosing pair closes in its
    paragraph, that pair's `(opener, closer)` positions as the walk read them.
    `pieces` maps an opener to `(end, closes)`, as `_get_single_speeches`
    reads it, and its end stands (#3784). With `pieces`, a mark right behind
    a word opens nothing here either, and no other quotation reaches into a piece.
    With `joins_paragraphs`, a speech that quotes someone can go on behind a blank
    line (#3191). Step 1, speaker tags and the dialogue map share that reading.
    Cuts and saved rows need the scan that they were made with.
    With `follows_pair`, `text` is the rest of a chunk behind a double-quoted speech.
    """
    spans, failed_ranges, ambiguous, index, length = [], [], [], 0, len(text)
    elision_spans = []
    # Rule 17: the walkers share this scan's private cache. They fill it
    # in place and replay the same ambiguity marks on a hit (#2445).
    memo = {}
    starts = sorted(pieces or ())

    def is_opener(at):
        return _is_single_quote_opener(text, at) and (pieces is None or not _GLUED_APOSTROPHE.match(text, at))

    while index < length:
        closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[index])
        piece = pieces.get(index) if pieces else None
        if closer is None or not (piece or is_opener(index)):
            index += 1
            continue
        if piece:
            end, closes = piece
            if closes:
                spans.append((index, index + 1, end, end))
            else:
                failed_ranges.append((index, end))
            index = max(end + closes, index + 1)  # Always forward, or a wrong piece would keep the scan here for good.
            continue
        limit = _single_quote_span_limit(text, index)
        if pieces:
            limit = min([limit, *starts[bisect.bisect_left(starts, index):][:1]])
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
                if inner_closer is not None and is_opener(cursor):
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
    if mixed_siblings and failed_ranges:
        outside_pair = joins_paragraphs and (follows_pair or _has_paired_quote_outside(
            text, [*failed_ranges, *((span[0], span[3] + 1) for span in spans)]))
        recovered = [span for start, end in failed_ranges
                     if (span := _get_scene_continuation_span(
                         text, start, end, spans, memo, outside_pair=outside_pair))]
        if recovered:
            opened = {span[0] for span in recovered}
            failed_ranges = [(start, end) for start, end in failed_ranges if start not in opened]
            spans = _exclude_enclosed_spans(spans, [(r[0], r[2]) for r in recovered])
            spans = sorted(spans + recovered)
    return (_exclude_enclosed_spans(spans, failed_ranges), failed_ranges, ambiguous,
            elision_spans, memo.get("settled_levels", []))


def get_single_quoted_speech_spans(text, *, mixed_siblings=True, joins_paragraphs=False):
    """-> [(opener, content_start, content_end, closer)] for single-quoted speech.

    ONE function decides what a single-quoted speech span is, so the quote
    decision and the segment gate cannot disagree (#2331). A span opens only on
    a real opener and normally closes in its paragraph. With `joins_paragraphs`,
    a speech that quotes someone can go on in the next paragraph, beside an
    independent paired quotation (#3191). A standalone scene ornament may
    intervene before a sentence-final close and a closed sibling of the other
    convention. The same character limit applies.

    A span may itself quote with single quotes (`‘He said “run” to ‘Bob’ then
    left,’`): an inner real opener raises the single-quote depth and its closer
    lowers it, so the outer span closes only at depth 0 (#2331 review 2). When
    the nesting cannot be resolved within the bound, no outer span is returned
    (abstain) instead of closing at the inner mark.
    """
    return _scan_single_quoted_speech_spans(
        text, mixed_siblings=mixed_siblings, joins_paragraphs=joins_paragraphs)[0]


def get_unambiguous_single_quoted_speech_spans(text, *, paired_openers=(), joins_paragraphs=False, follows_pair=False):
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
    spans, _failed, ambiguous, elisions, _settled = _scan_single_quoted_speech_spans(
        text, joins_paragraphs=joins_paragraphs, follows_pair=follows_pair)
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
    For a speech over a printed blank line, a reporting tag after the closer
    can stand in for the final comma (#3191).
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
    return (_ends_on_speech_punctuation(text, start, end)
            or (_BLANK_LINE.search(text, start, end) is not None
                and _has_reporting_tag_behind(text, end, len(text))))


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
    scene_leads = [first for first, second in itertools.pairwise(spans)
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
    disagree. Only the current reading of a chunk adds a speech over a blank line
    (#3191).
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
