"""Single-quote pairing, dash-turn handling, and pause-reading helpers."""

import bisect
import itertools
import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple
from lazy_regex import lazy_compile
from recall_core import tokens
from linia_sentence_boundaries import _SENTENCE_STARTERS
from qwen_align import CLOSERS as _SENTENCE_CLOSERS, DOTTED_TITLE_PREFIXES
from silent_word_characters import remove_silent_word_characters
from zenith_text_normalization import _APOSTROPHE_FOLD
from bracket_roles import is_bracket_system_row, is_model_system_row, is_segment_type_allowed
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    LINE_BREAK as _LINE_BREAK,
    LOCAL_ELISION_RE as _LOCAL_ELISION,
    PAIRED as _PAIRED,
    _CJK_OR_HANGUL_FOLLOW,
    _DASH_ATTRIBUTION_PARTICLES,
    _DASH_ENGLISH_FORMS,
    _DASH_HEADING_SHAPE,
    _DASH_TAG_FORMS,
    _is_closer_shaped as _is_straight_closer_shaped,
    get_dash_line_reading as _get_dash_line_reading,
    get_dash_mark as _get_dash_mark,
    get_guillemet_direction as _get_guillemet_direction,
    get_inner_stop as _get_inner_stop,
    get_masked_inner_quotes as _get_masked_inner_quotes,
    get_nested_quote_matcher as _get_nested_quote_matcher,
    is_dash_attribution as _is_dash_attribution,
    is_glued_cjk_closer as _is_glued_cjk_closer,
    is_inch_mark as _is_inch_mark,
    is_number_char as _is_number_char,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_speech_opener_shaped as _is_straight_opener_shaped,
    is_stopped_reporting_quote as _is_stopped_reporting_quote,
)

from roxy_quote_vocabulary import (
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    QUOTE_MARKS,
    TIME_AUTO_QUOTE_ROLES,
    _AUTO_ARTICLE,
    _AUTO_BOUND_CONTEXT,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_PREPS,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_CONTEXT,
    _AUTO_FINITE_PREDICATE,
    _AUTO_GROUNDED_LEAD,
    _AUTO_GROUNDED_TAIL,
    _AUTO_HINT_LATER_SPEECH_VERB,
    _AUTO_LEAD_WINDOW,
    _AUTO_NEIGHBOUR,
    _AUTO_ORDERED_POLICIES,
    _AUTO_ORIGIN_PREDICATE,
    _AUTO_REPORTED_LEAD,
    _AUTO_REPORT_DET,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SENTENCE_REACH,
    _AUTO_SPEECH_TAIL,
    _AUTO_SPEECH_VERB,
    _AUTO_WORDS,
    _AUTO_WRITTEN_VETO,
    _BEFORE_OPENER,
    _CHUNK_EDGE,
    _CJK_LETTER,
    _DOUBLE_QUOTE_PAIRS,
    _FULL_STOP,
    _LEADING_PAUSE_HALF,
    _LETTER_PAIR,
    _LEXICAL_LABEL_CONTEXT,
    _MID_PHRASE_ELISIONS,
    _PADDED_SINGLE_OPENER,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _PATH_CONDITIONS,
    _PAUSE_HALF,
    _PAUSE_OPENER,
    _PERSONAL_PRONOUN_SUBJECT,
    _QUOTED_CLAUSE_END,
    _QUOTE_CHARS,
    _REPORTING_SUBJECT,
    _REPORTING_VERBS,
    _SCENE_BREAK_RE,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _SIBLING_TAG_VERB_RE,
    _SIGN_BEHIND_CLOSER,
    _SILENT_RANGE_SIGNS,
    _SINGLE_LINE_BREAK,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
    _SYSTEM_WORDS,
    _TRAILING_PAUSE_HALF,
)
from roxy_quote_marks import (
    _contains_paired_quote,
    _contains_paired_quote_cached,
    _find_orphan_single_closer,
    _get_elided_word_before,
    _get_open_pairs_after_mark,
    _has_balanced_single_quotes_in_slice,
    _is_elided_word_before,
    _is_nested_english_opener,
    _is_possessive_shaped_mark,
    _is_single_quote_apostrophe,
    _is_single_quote_opener,
    _iter_single_quote_paragraph_ends,
    _paired_quote_mark_positions,
    _record_single_quote_closer,
    _single_quote_span_limit,
)
from roxy_alias_identity import _is_word_char
from roxy_speaker_phrases import (
    _is_evidence_lower_word,
    _is_evidence_upper_initial,
    _is_evidence_word,
    _normalize_evidence_text,
)
from roxy_quote_source_evidence import (
    _classify_displayed_subject,
    _classify_displayed_target,
    _get_sibling_source_kind,
    _is_mixed_sibling_reporting_tag,
    _is_positive_mixed_sibling_speaker,
    _is_standalone_sibling_tag,
    _is_unverified_reporting_clause,
)
from roxy_auto_quote_roles import (
    AutoQuoteRoleAbstention,
    _AUTO_REPORTING_CLAUSES,
    _get_auto_event_prefix,
    _get_grounded_auto_quote_role,
    _get_legacy_auto_quote_choice,
    _get_legacy_auto_quote_role,
    _get_quote_role,
    _is_auto_letter_lead,
    _is_auto_plain_speaker_subject,
    _is_auto_quoted_noun_modifier,
    _is_auto_reporting_subject,
    _is_auto_sentence_dot,
    _mask_auto_abbreviation_dots,
)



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


def _scan_single_quoted_speech_spans(text, *, mixed_siblings=True, pieces=None):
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
    """
    spans, failed_ranges, ambiguous, index, length = [], [], [], 0, len(text)
    elision_spans = []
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


def get_range_reach(ranges):
    """-> a function that gives the furthest end of the `(start, end)` ranges that start before a position, or -1."""
    ranges = sorted(ranges)
    reach = [-1, *itertools.accumulate((end for _, end in ranges), max)]
    return lambda position: reach[bisect.bisect_left(ranges, (position,))]


class ReplyRange(NamedTuple):
    """The role of a range that the reply splits by itself (#3067, #3069).

    It is a dash turn that its marks do not settle, or a quotation in guillemets that a remark can interrupt. With
    `speech_first` the first word is speech.
    """

    speech_first: bool


class DashSpeech(NamedTuple):
    """The role of a proven dash-dialogue speech `[start, end + 1)` whose words start at `body_start` (#3067).

    Characters in `[start, body_start)` are the optional leading dialogue dash. Unlike a quoted span, there is no
    closing delimiter at `end` to skip.
    """

    body_start: int


class OpenSpeech(NamedTuple):
    """The role of a range where a single-quoted speech opens and the marks do not prove its end (#3784).

    The reply decides, but only between the readings that the marks allow. The speech ends at one of the marks of
    `ends`, which the reply then drops, and the rest of the range is narration around the quotations of `inner`. With
    `runs_on` the speech can also go on to the end of the range. A mark that stays in a spoken row is an apostrophe and
    ends nothing. `is_lost` is True where the closer can be missing, and then the speech can end behind any punctuation
    mark too. `may_narrate` is True where the opener can belong to a term, to a letter or to no quotation, so the range
    can be narration as a whole.
    """

    ends: tuple
    runs_on: bool
    is_lost: bool = False
    may_narrate: bool = False
    inner: tuple = ()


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
            if tag is not None:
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
# English-only, and deliberately separate from
# `dialogue_spans._DASH_REPORTING_VERBS`: this one repairs a reporting verb
# beside PAIRED quotes (prefix/suffix inference, #1216), where the verb list
# must stay conservative and monolingual. The dash-tag decision has its own
# multilingual, closed table there (#2390 review 3 nit 10). Changing one does
# not change the other, by design.
_REPORTING_VERB_TAIL = lazy_compile(
    rf"\b{_REPORTING_VERBS},?\s+([^\n]{{1,120}})$", re.IGNORECASE)


def _get_reporting_verb_tail(text):
    """-> the match of `_REPORTING_VERB_TAIL` in `text`, or None.

    Each stray closer asks about all the narration before it, so the search
    starts at the first place where a match can start (#3926). The phrase has at
    most 120 characters and a line break after it. Before it are spaces, then a
    comma or the verb. The longest verb has 9 letters.
    """
    before = text[:max(0, len(text) - 121)].rstrip()
    return _REPORTING_VERB_TAIL.search(text, max(0, len(before) - 10))


_NEXT_LABEL_WORD = lazy_compile(r"\w")
_SOURCE_LABEL_TAIL = lazy_compile(r"[^\r\n\u2028\u2029]{1,60}")
_METADATA_PARAGRAPH = lazy_compile(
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
            or not speech.endswith((".", "!", "?", "…", "—", "–", "--"))
            or not any(char.isalnum() for char in speech)):
        return False
    word = _NEXT_LABEL_WORD.search(text, close + 1)
    if word:
        return not word[0].islower() or bool(_BLANK_LINE.search(text, close + 1, word.start()))
    if not next_head or _BLANK_LINE.search(text, close + 1):
        return True
    word = _NEXT_LABEL_WORD.search(next_head)
    return not word or not word[0].islower() or bool(_BLANK_LINE.search(next_head, 0, word.start()))
_NEXT_SINGLE_MARK = lazy_compile(r"[^\S\r\n\u2028\u2029]+(['‘])")


def _has_unclosed_nested_prefix(text, failed_ranges):
    # Before the second single mark arrives there is no sibling to inspect.
    # An inner mark in this lone unfinished speech cannot certify its own role.
    if failed_ranges != [(0, len(text))] or any(c in "'‘’" for c in text[1:]):
        return False
    return any(c in QUOTE_MARKS and not _is_inch_mark(text, pos, c)
               for pos, c in enumerate(text))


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
_ATTRIBUTION_CLAUSE_BREAK = lazy_compile(r"[,!?…—–]")
_NESTED_CLAUSE_BREAK = lazy_compile(r"[.,!?…—–“”»]")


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
                or _is_quote_reporting_tag(tail, allow_bare=True, inside_speech=True))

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


_CURLY_DOUBLE_MARK = lazy_compile("[“”]")


def _paired_quote_intervals(text, start, end, continuations=None, unpaired=None, *, content_marks=(), keep_open_turn=False):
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


# The words before a title that name it as a source (`— Excerpt from “War and Peace.”`), and before its author.
_CREDIT_LEAD = lazy_compile(
    r"(?:(?:excerpt |extract |passage |taken |adapted |quoted |abridged )?from|quoted in|"
    r"(?:introduction|preface|foreword|epigraph) to|"
    r"(?:отрывок |фрагмент |цитата |выдержка )?из|(?:указатель|предисловие|примечания) к|(?:auszug |zitat )?aus|"
    r"(?:extrait |fragmento |extracto |trecho )?(?:de|du|des|del|do|da)|(?:brano |tratto )?dal(?:la)?|(?:brano |tratto )da|"
    r"(?:fragment |cytat |wyjątek )?z|fragment|uit)"
    r"(?P<work>(?: [^\W\d_]+){0,2})",  # `from the poem`, `из романа`
    re.I)
_CREDIT_AUTHOR_LEAD = lazy_compile(
    r"^(?:(?:(?:translated |edited )?(?:from the [^\W\d_]+ )?by|(?:trans|tr|ed|trad|übers)\.|von|van|par|por|di|de) |d’)",
    re.I)
_CREDIT_LOCATOR = lazy_compile(
    r"(?:[#§] ?|\d{1,2}\.? )?(?:[^\W\d_]+\.? )?(?:[\d:.–-]+|[IVXLCDM]+(?:\. ?[ivxlcdm\d]+)?\.?)")  # `1869`, `Scene 1`, `III. i`
# A part of a work by its name, in either case (`act III`, `scene i`, `chapter four`, `erster Teil`, `том первый`).
_CREDIT_PLACE = lazy_compile(
    r"\b(?:acts?|scenes?|cantos?|books?|chapters?|parts?|vols?|volumes?|sections?|stanzas?|verses?|lines?|pages?|pp?|"
    r"letters?|epilogue|prologue|preface|edition|acte|scène|livre|chapitre|tome|partie|strophe|chant|"
    r"acto|escena|libro|capítulo|parte|tomo|estrofa|atto|scena|capitolo|ato|cena|livro|"
    r"akt|szene|aufzug|auftritt|teil|buch|kapitel|band|gesang|tom|rozdział|część|księga|pieśń|"
    r"глава|часть|том|книга|акт|действие|сцена|явление|песнь|песня|строфа|эпилог|hoofdstuk|deel|boek|bedrijf)\b", re.I)
_CREDIT_WORK = r"(?:novel|poem|play|story|tale|essay|song|letter|book|speech|sonnet|ballad|hymn)"
_CREDIT_COLLECTION = lazy_compile(r"(?:in|from) (?=[A-Z])")  # `“The Awful German Language” in A Tramp Abroad`
_CREDIT_TITLE_JOIN = lazy_compile(
    rf"[{_HORIZONTAL_SPACE},;]*(?:(?:and|&|und|et|y|e|i|и|in|from)[{_HORIZONTAL_SPACE},;]*)?", re.I)
_CREDIT_PUBLISHER_JOIN = lazy_compile(rf",[{_HORIZONTAL_SPACE}]+(?:издательство|издательский дом)[{_HORIZONTAL_SPACE}]+", re.I)
_CREDIT_ALIAS_JOIN = lazy_compile(rf",[{_HORIZONTAL_SPACE}]+он[аои]? же[{_HORIZONTAL_SPACE}]+", re.I)
_CREDIT_PSEUDONYM_LEAD = lazy_compile(
    rf"(?:(?:его|е[её]|их|перв\w+|втор\w+|последн\w+|все|всё|ранн\w+|поздн\w+"
    rf"|[^\W\d_]+(?:ые|ие|ый|ий|ой|ая|яя|ое|ее))[{_HORIZONTAL_SPACE}]+){{0,3}}"
    rf"(?:стихи|стихотворени[ея]|рассказы|романы|очерки|переводы|пьес[аы]|роман|повест[ьи]|поэм[аы]"
    rf"|сказк[аи]|дневник[и]?|мемуары|эссе"
    rf"|сборник(?:[{_HORIZONTAL_SPACE}]+(?:рассказов|стихов|стихотворений|повестей|очерков|пьес|переводов|сказок|произведений))?"
    rf"|рассказ|книга|книги|произведени[ея])"
    rf"(?:[{_HORIZONTAL_SPACE}]+(?:вышел|вышла|вышло|вышли(?:[{_HORIZONTAL_SPACE}]+из[{_HORIZONTAL_SPACE}]+печати)?"
    rf"|печатались|печатался|печаталась|публиковались|публиковался|публиковалась"
    rf"|издавались|издавался|издавалась"
    rf"|(?:(?:был[аои]?|будет|будут)[{_HORIZONTAL_SPACE}]+)?(?:написан|опубликован|напечатан|издан)[аоы]?)"
    rf"|,[{_HORIZONTAL_SPACE}]+(?:опубликованн|напечатанн|изданн|написанн)[^\W\d_]+)?"
    rf"[{_HORIZONTAL_SPACE}]+под[{_HORIZONTAL_SPACE}]+(?:этим[{_HORIZONTAL_SPACE}]+)?псевдонимом", re.I)
# The speaker's or the listener's own work is speech. Books print `моё` as `мое`,
# and `твой`, `свой`, and `мной` end like `большой`.
_SPOKEN_RU_LEAD = lazy_compile(
    r"(?<![^\W_])(?:(?:мо|тво|сво)[йяиеё]|твоих|[нв]аш[аеи]?|я|ты|[мв]ы"
    r"|мне|меня|мной|мною|тебе|тебя|тобой|тобою|собой|собою"
    r"|[нв]ас|[нв]ам|[нв]ами|как(?:ой|ая|ое|ие))(?![^\W_])", re.I)
_RUSSIAN_DIALOGUE_VERB = lazy_compile(
    r"(?<![^\W_])(?:"
    r"пиш(?:у|ешь|ет|ем|ете|ут|и|ите)|писал[аи]?|написал[аи]?|"
    r"чита(?:ю|ешь|ет|ем|ете|ют|л[аи]?|й|йте)|прочитал[аи]?|"
    r"работа(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|печата(?:юсь|ется|ются|л[аи]?)|"
    r"выступа(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|"
    r"бер(?:у|ёшь|ёт|ём|ёте|ут|и|ите)|взял[аи]?|"
    r"игра(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|"
    r"(?:о)?публику(?:ю|ешь|ет|ем|ете|ют|й|йте)|"
    r"куп(?:ил[аи]?|лю|ит|ят)|"
    r"говор(?:ю|ишь|ит|им|ите|ят|ил[аи]?)|сказал[аи]?|скаж(?:у|и|ите)|"
    r"подписыва(?:юсь|ется|лся|лась)|называ(?:юсь|ется|ют)|зна(?:ю|ешь|ет|ем|ете|ют)"
    r")(?![^\W_])", re.I)
_CREDIT_TITLE_LEAD = lazy_compile(r"(?<=\w), (?:in|from|dans|en|em|aus|из|в|w|da)$", re.I)
# `the opening of`, `The first line of`, `Opening line of`, `From a letter in`
_CREDIT_PHRASE_LEAD = lazy_compile(
    rf"(?:(?:from )?(?:the|a|an) (?:[^\W\d_]+ ){{1,3}}|[^\W\d_]+ (?:{_CREDIT_PLACE.pattern} )?)(?:of|from|in)$", re.I)
_CREDIT_ANON_WORDS = frozenset((
    "anonymous", "anon", "anon.", "unknown",
    "anonym", "anonyme", "anónimo", "anónima", "anônimo", "anônima",
    "anonimo", "anonima", "аноним", "анонимный", "anonim",
))
_CREDIT_ELIDED_PARTICLE = lazy_compile(r"^(?:d|l)[’'](?=\w)")
_CREDIT_MAX_NAME_WORDS = 8
# A pronoun or a helper verb outside the title shows a clause (`— Paul, “The Gate,” is it yours?`). No list of the parts
# of a credit is complete, so a line shaped like a credit without one of these words is left to the reply. A word that is
# a preposition or a name elsewhere shows nothing (`do` and `am` in `Motto do „Lalki”`, `am Ende`, `come` in Italian, `Don`).
_CREDIT_CLAUSE_WORDS = (
    r"you|he|she|it|we|they|is|are|was|were|has|have|had|does|did|let|please|go|don(?=[’']t)|isn|didn|j(?=[’'])|"
    r"come(?= (?:and|here|back|with|to|see)(?![^\W_]))|"
    r"je|tu|il(?= (?:a|avait|est|était|ne|n[’']|m[’']|l[’']|lit|dit|va|peut|veut|doit|faut|fait|fut)(?![^\W_]))|"
    r"elle|nous|vous|ils|elles|est|sont|était|ich|wir|ist|sind|yo|tú|él|ella|está|"
    r"io|lui|lei|noi|è|sono|ho|eu|você|ele|ela|é|ja|jest|są|я|ты|(?:он[аи]?)(?! же(?![^\W_]))|мы|вы|это|был|была|было")
_CREDIT_CLAUSE_WORD = lazy_compile(
    rf"^\W*(?i:(?:{_CREDIT_CLAUSE_WORDS}|come)(?![^\W_])|"
    rf"(?:read|say|leí|lee|li|lis|lisez|lies|leggo|czytam|czytałem|czytałam|"
    rf"przeczytałem|przeczytałam|читал|читала|прочти)(?![^\W_]|,))"  # but `Lee, “The Recess,”` is an author
    rf"|(?<![^\W_])(?:I(?=[’'] ?\w| (?!(?:of|in|from|to|at|on|by|for|with|as)(?![^\W_]))[^\W\d_]*[a-zà-ÿ]{{2}})|"
    rf"{_CREDIT_CLAUSE_WORDS}|me|him|us|them|will|would|can|could|should|must|мне|тебе)(?![^\W_])")
_CREDIT_ABBREVIATION = lazy_compile(r"[^\W\d_]{1,4}\.")
_CREDIT_CONJUNCTION = lazy_compile(
    r"\W*(?:and|but|or|so|then|mais|aber|pero|ma|mas|ale|maar|а|но"
    r"|en(?![^\W_]* (?:\d|(?:la|el|los|las|une?|una|cette)(?![^\W_])|l[’']|[a-zà-ÿ]+\.?$))"  # `en 1885`, `en la edición`
    r"|(?:et|und|y|e|i|и)(?! (?:notes?|notas|anmerkungen|przypisy|примечания|an[oóô]nim\w*|anonym\w*)(?![^\W_]))"
    r")(?![^\W_]|\.)", re.I)  # not `А. П. Чехов`
# `“The Raven,” as it was first printed`, `„Die Lorelei“, was jeder kennt`: the verb belongs to the words about the title.
_CREDIT_RELATIVE = lazy_compile(r"\W*(?:as|where|which|who|when|was|wie|où|que|donde|dove|onde|gdzie|где|как) ")
_CREDIT_MAX_LEAD_WORDS = 9
# An opening word of 4-5 letters with a stop followed by more words can be a short title (`Prof. Smith,`, `Chap. III,`).
_CREDIT_SHORT_OPENING = lazy_compile(r"\W*[^\W\d_]{4,5}\. ")
# The words that join a source to the title after it. Such a lead needs no comma after the title (`Opening of “Emma” in 1815.`).
_CREDIT_LINK = r"(?:of|from|in|to|von|aus|zu|de|du|di|da|do|van|uit|из|к|z)"
_CREDIT_LINKED_LEAD = lazy_compile(rf"(?:.* )?{_CREDIT_LINK}", re.I)
_CREDIT_LINKED_TAIL = lazy_compile(r"(?:in|from|as|im|aus|nach|dans|en|em|nel|da|w|z|в|из|по|к|ко|uit) ")
# A year or an edition behind such a word shows the credit without a joining word in the lead (`Начало «Обломова» по изданию 1862 года.`).
_CREDIT_EDITION = lazy_compile(
    r"(?<![^\W_])(?:1[4-9]\d\d|editions?|printing|ausgabe|fassung|édition|edición|edizione|edição|wydaniu|uitgave|издани\w+)(?![^\W_])", re.I)
# At the start of the turn, "No." can be a complete reply. Inside a longer lead it can stand for "number".
_STANDALONE_NO = lazy_compile(rf"[{_HORIZONTAL_SPACE}—–]*No\.[{_HORIZONTAL_SPACE}]*", re.I)
_STOPPED_DASH_LEAD = lazy_compile(
    r"(?<![^\W_])(?:(?!(?:mr|mrs|ms|dr|st|jr|sr|vs|cf|ed|tr|no|ch|chap|fr|prof|capt|gen|col|rev|sgt|vol|pp|introd|pref|гл|ср|см)\.)[^\W\d_]{2,}"
    r"|\d+(?:-[^\W\d_]+|st|nd|rd|th|er|re|e|[ºª])?)\.$", re.I)
# The words behind a quotation, up to the end of the line, without a mark inside them.
_QUOTE_FIRST_TAG = lazy_compile(
    rf"[{_HORIZONTAL_SPACE},;:.!?…]*([^\s,;:.!?…—–\"“”„«»][^\r\n,;:.!?…—–\"“”„«»]*[.!?…]*)[{_HORIZONTAL_SPACE}\r]*")
_POSSESSIVE_CONTRACTION_STEMS = frozenset((
    "he", "she", "it", "that", "what", "who", "there", "here", "let",
    "where", "when", "how", "why", "everyone", "someone", "nobody",
    "everything", "something", "nothing",
))


def _is_credit_name(text):
    """Is `text` shaped like an author name in a credit (allowing `d’Annunzio` and long Spanish names)?"""
    if _is_dash_attribution(text):
        return True
    if not text or text[-1] in ".!?…。！？":
        return False
    words = text.split()
    if not 1 <= len(words) <= _CREDIT_MAX_NAME_WORDS:
        return False
    named = False
    for word in words:
        stripped = _CREDIT_ELIDED_PARTICLE.sub("", word)
        if stripped in _DASH_ATTRIBUTION_PARTICLES:
            continue
        if not stripped[0].isupper():
            return False
        named = True
    return named


def _is_credit_part(part):
    """Is this part of a credit an author (`Leo Tolstoy`), a year or a place in the work (`Act III`, `scene i`)?"""
    return (part.lower() in _CREDIT_ANON_WORDS or _CREDIT_LOCATOR.fullmatch(part) is not None
            or _is_credit_name(part)
            or len(part.split()) <= 4 and _CREDIT_PLACE.search(part) is not None)


def _has_clause_word(text):
    """Does a pronoun or a helper verb in `text` show a sentence? The `I` of `book I` and `act I scene i` is a number."""
    for match in _CREDIT_CLAUSE_WORD.finditer(text):
        if match.group() != "I":
            return True
        gap = match.start() - 1  # Read the one word before it, not the whole line again for each number.
        before = text[text.rfind(" ", 0, max(gap, 0)) + 1:max(gap, 0)]
        if not (_CREDIT_ABBREVIATION.fullmatch(before) or _CREDIT_PLACE.fullmatch(before.lstrip("(,;"))):
            return True
    return False


def _is_credit_lead(name, lead, has_tail, sentence_goes_on):
    """Do the words before a title name its author (`Old song, `), its source (`From`) or a part of it (`Chapter 3 of`)?

    Each language names the part in its own words (`Vorwort zu`, `Wstęp do`, `Начало повести`). So with a tail, any words
    can, unless a conjunction carries the sentence on (`— Crié « Au feu », et parti.`).
    """
    if _CREDIT_TITLE_LEAD.search(name):
        return False  # `Mary Jane, in “The Gate,” found a key.`
    source = _CREDIT_LEAD.match(name)  # `From`, `Из поэмы А. С. Пушкина`, but not `de Gaulle` or `Dear Paul`
    work = name[source.start("work"):] if source else "-"
    return (bool(name) and has_tail and lead.rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))
            or not work or work[0] == " " and work[1:2].islower()
            or name.endswith((" of", " from", " in", " to"))
            or bool(name) and has_tail and not sentence_goes_on)


def _is_credit_line(text, start, end, nested, *, allow_open_end=False):
    """Can this dash line be a credit (`— Leo Tolstoy, “Anna Karenina”`) or a list item (`— a copy of “The Times”`)?

    Speech ends with a stop. A credit has none, or it ends with a title after a comma.
    """
    (first, _), (last, close) = nested[0], nested[-1]
    if re.search(r"[!?…]", text[start:first]):
        return False  # More than one sentence.
    # So can a stop show, but it can also end a short form (`Prof. Smith,`, `See Chap. II of`, `Sir Thos. Browne`).
    short_opening = _CREDIT_SHORT_OPENING.match(text, start, first)
    lead_from = (short_opening.end()
                 if short_opening and re.search(r"\w", text[short_opening.end():first]) else start)
    stopped = re.search(r"[^\W\d_]{4}\.", text[lead_from:first]) is not None
    tail = text[close:end].lstrip(_HORIZONTAL_SPACE + "\r—–.")
    if tail.rstrip(_HORIZONTAL_SPACE + "\r—–").endswith(("?", "!")):
        return False
    if (not stopped and not re.search(r"\w", text[close:end])
            and text[start:last].rstrip(_HORIZONTAL_SPACE).endswith(",")):
        return True
    name = text[start:first].strip(_HORIZONTAL_SPACE + ",:(")
    # What follows the title must be shaped like a credit: an author, a year or a place in the work. A sentence
    # is not (`— I bought “The Gate” in New York.`, `— Leo Tolstoy, in “War and Peace,” wrote about Russia.`),
    # and neither is a question (`— Extrait de « Germinal » d’Émile Zola ?`).
    after, author_lead = _CREDIT_AUTHOR_LEAD.subn("", tail.strip(_HORIZONTAL_SPACE + "\r—–.,()"))
    parts = [part for part in map(str.strip, re.split("[,;()]+", after)) if part]
    # Without a comma, a bracket, a dash or `by`, the name after the title can be the person spoken to.
    delimited = (not parts or author_lead or tail.startswith((",", ";", "("))
                 or text[close:end].lstrip(_HORIZONTAL_SPACE)[:1] in ("—", "–")
                 or _get_inner_stop(text, last, close) in (",", ";"))
    title = text[first + 1:close].lstrip(_HORIZONTAL_SPACE + "’'‘¡¿(")
    named_title = title[:1].isalnum() and not title[0].islower()
    joined = all(_CREDIT_TITLE_JOIN.fullmatch(text[end_at:start_at])
                 for (_, end_at), (start_at, _) in zip(nested, nested[1:], strict=False))
    # A full name, a comma and then the title is a credit whatever place in the work follows. No word list has them all.
    if (not stopped and joined and (delimited or _CREDIT_COLLECTION.match(tail)) and " " in name and _is_credit_name(name)
            and text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))):
        return True  # `— William Shakespeare, “Hamlet,” act III, scene i.`
    if not stopped and all(_is_credit_part(_CREDIT_AUTHOR_LEAD.sub("", part)) for part in parts):
        author_name = _CREDIT_TITLE_LEAD.sub("", name)
        author_delimited = delimited or text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))
        if (joined and author_delimited and (" " in author_name or author_name != name)
                and _is_credit_name(author_name)):
            return True  # `— Leo Tolstoy, “Anna Karenina,” Part One.`, `— William Shakespeare, “Henry V.” Act IV.`
        # `— Excerpt from “War and Peace,” Leo Tolstoy.`, `— Из романа «Война и мир» Л. Н. Толстого.`
        lead = _CREDIT_LEAD.fullmatch(name)
        if joined and lead and (not lead["work"] or named_title and lead["work"].split()[0].islower()):
            return True
        # `— Shakespeare, “Hamlet,” Act III.`: the author and a comma, then the title and a place in the work.
        if (joined and delimited and _is_credit_name(name)
                and text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))):
            return True
        if first == last and (
            delimited
            or _CREDIT_PHRASE_LEAD.fullmatch(name) and all(
                part.lower() in _CREDIT_ANON_WORDS or _CREDIT_LOCATOR.fullmatch(part) is not None
                for part in parts)
        ):
            # `— “War and Peace,” Leo Tolstoy.`, `— The opening of “Emma” 1815.`, `— From a letter in “Beowulf” (anonymous).`
            if (parts and (not name or _CREDIT_PHRASE_LEAD.fullmatch(name))
                    and (" " in parts[0] and _is_credit_name(parts[0])
                         or parts[0].lower() in _CREDIT_ANON_WORDS
                         or _CREDIT_LOCATOR.fullmatch(parts[0]) is not None)):
                return True
            # `— Tolstoy’s “War and Peace.”`, `— From Jane Austen’s novel “Emma.”`
            possessive = re.fullmatch(rf"(?:[Ff]rom )?(.+?)(?:[’']s|[’'])(?: {_CREDIT_WORK})?", name)
            if (possessive and named_title
                    and possessive.group(1).lower() not in _POSSESSIVE_CONTRACTION_STEMS
                    and _is_credit_name(possessive.group(1))):
                return True
    stop = text.find("\n", end + 1)
    below = text[end + 1:stop if stop >= 0 else len(text)].strip(_HORIZONTAL_SPACE + "\r")
    if below and below[0].islower() and text[start:end].rstrip(_HORIZONTAL_SPACE + "\r")[-1:] != ".":
        return False  # The sentence goes on below.
    # A name right after the title can be the person spoken to (`— The opening of “The Gate” Aunt May.`),
    # and a verb after it is a spoken sentence (`— Aus „Berlin“ kam niemand.`, `— Из «Москвы» приехал брат.`).
    linked = _CREDIT_LINKED_TAIL.match(tail) is not None and (
        _CREDIT_LINKED_LEAD.fullmatch(name) is not None or _CREDIT_EDITION.search(tail) is not None
        or text[start:first].rstrip(_HORIZONTAL_SPACE).endswith(","))
    # Preserve a trailing comma after a one-word surname (`Lee,`, `Li,`, `Read,`, `Lis,`, `Say,`).
    clause_lead = f"{name}," if text[start:first].rstrip(_HORIZONTAL_SPACE).endswith(",") else name
    if (joined and (delimited or linked) and named_title and len(name.split()) <= _CREDIT_MAX_LEAD_WORDS
            and _is_credit_lead(name, text[start:first], bool(parts), _CREDIT_CONJUNCTION.match(tail) is not None)
            and not _has_clause_word(clause_lead if _CREDIT_RELATIVE.match(tail) else f"{clause_lead} {tail}")):
        return True  # `— Shakespeare, “Hamlet,” III. i.`, `— From “The Raven,” a poem by Edgar Allan Poe.`
    if stopped:
        return False
    if end == len(text) and (allow_open_end or start <= 1):
        # A standalone one-line turn or an open chunk end may continue unless
        # preceding lines already establish a list (`He carried:\n— a\n— b`).
        above_end = text.rfind("\n", 0, start)
        if above_end < 0:
            return False
        prev_start = text.rfind("\n", 0, above_end) + 1
        prev = text[prev_start:above_end].strip(_HORIZONTAL_SPACE + "\r")
        if not prev or not _get_dash_mark(prev, 0)[0] or prev[-1] in ".!?…:":
            return False
    trimmed_end = start + len(text[start:end].rstrip(_HORIZONTAL_SPACE + "\r—–"))
    return _get_inner_stop(text, start, trimmed_end) not in tuple(".!?…:")


def _is_wrapped_narration_dash(text, at, end):
    """Can this dash line continue a wrapped narration sentence (`She took her hat\\n—her mother’s hat—...`)?"""
    line_start = text.rfind("\n", 0, at)
    if line_start < 0:
        return False
    prev_start = text.rfind("\n", 0, line_start) + 1
    above = text[prev_start:line_start].strip(_HORIZONTAL_SPACE + "\r")
    if not above or _get_dash_mark(above, 0)[0] or above[-1] in ".!?…:":
        return False
    dash_len, _ = _get_dash_mark(text, at)
    after = text[at + dash_len:end].lstrip(_HORIZONTAL_SPACE)
    return bool(after and after[0].islower())


def _is_quote_first_speech(text, start, end):
    """Does this dash turn begin with a quotation that holds a stop (`— “Go,” he said, “now.”`)?"""
    dash_len, _ = _get_dash_mark(text, start)
    at = start + dash_len
    while at < end and text[at] in _HORIZONTAL_SPACE + "—–":  # `——“Go!” Tom said.`
        at += 1
    if (not dash_len or at >= end
            or (text[at] not in _PAIRED_QUOTE_CHARS and text[at] not in _SINGLE_QUOTE_OPEN_CLOSE)):
        return False
    closer = _get_nested_quote_matcher(text[at:end], secondary=True)(0)
    return (bool(closer and closer > 0)
            and _get_inner_stop(text, at, at + closer + 1) in tuple(".,!?…")
            and _is_stopped_reporting_quote(text, at, at + closer + 1))


def _get_older_quote_first_dash_parts(text, start, end, parts, nested):
    """The older quote reader kept the opening and reporting separators with the narrator."""
    if not nested or len(nested) != 1 or len(parts) != 2:
        return None
    (speech, speech_start, speech_end), (tag, tag_start, tag_end) = parts
    opener, closer = nested[0]
    dash = text[start:opener].rstrip(_HORIZONTAL_SPACE)
    closing = text[closer:end].strip()
    body = text[opener + 1:closer - 1].strip()
    if (speech != "SPOKEN" or tag != "NARRATOR" or not body
            or not speech_start <= opener + 1 or opener >= closer or closer > speech_end + 1
            or not dash or dash.strip(_HORIZONTAL_SPACE + "—–")
            or closing.lstrip(_HORIZONTAL_SPACE + "—–") != text[tag_start:tag_end].strip()):
        return None
    return ([{"type": "NARRATOR", "text": dash}, {"type": "SPOKEN", "text": body},
             {"type": "NARRATOR", "text": closing}], (opener, closer - 1, "SPOKEN"))


def _is_explicit_russian_credit(text, start, end, nested):
    """Check the publisher or alias qualifier that joins two quoted names."""
    if not nested or len(nested) != 2:
        return False
    (first, first_close), (last, close) = nested
    lead = text[start:first].strip(_HORIZONTAL_SPACE + "—–")
    if not lead or re.search(r"[!?…]|[^\W\d_]{2,}\.[ \t]+", lead):
        return False
    tail = text[close:end].strip(_HORIZONTAL_SPACE + ".,;")
    if tail and not _is_credit_part(tail):
        return False
    gap = text[first_close:last]
    # Nominal alias credits allow passive `был`/`были` (`Роман был опубликован под псевдонимом`).
    if (_CREDIT_ALIAS_JOIN.fullmatch(gap) and _CREDIT_PSEUDONYM_LEAD.fullmatch(lead)
            and not _SPOKEN_RU_LEAD.search(lead)):
        return True
    if _has_clause_word(lead):
        return False
    return bool(
        _CREDIT_PUBLISHER_JOIN.fullmatch(gap) and lead.endswith(",")
        and not _RUSSIAN_DIALOGUE_VERB.match(lead)
        and _is_credit_name(lead[:-1].rstrip(_HORIZONTAL_SPACE)))


def _has_stopped_dash_lead(text, start, end):
    """Check the suffix before the quote without retrying each dot in the lead."""
    while end > start and text[end - 1] in _HORIZONTAL_SPACE:
        end -= 1
    if end == start:
        return False
    last = text[end - 1]
    if last != ".":
        return last in "!?…"
    previous = end - 1
    while previous > start and text[previous - 1] in _HORIZONTAL_SPACE:
        previous -= 1
    if previous > start:
        mark = text[previous - 1]
        if mark == "." or (previous == end - 1 and mark in "!?…"):
            return True
    return _STOPPED_DASH_LEAD.search(text, start, end) is not None


def _get_dash_turns(text, dash_lines, wrapped, *, allow_open_end=False, single_spans=()):
    """-> ({dash: reading}, {dash: range the reply decides}, {dash: [range behind a clause]}) for the dialogue turns.

    A chunk that also has quotation marks outside its dash lines can be a book
    in quotation marks. There, a line dash also begins a credit (`— Leo
    Tolstoy, “Anna Karenina”`), a list item or a wrapped line of narration. Then
    only a reporting clause outside the nested quotes proves dash dialogue.
    A chunk with a credit needs the same proof, and each line must prove itself.
    A line that continues the narration above it is left to the reply and proves nothing.
    """
    readings = {}
    undecided = []
    stopped = set()
    reporting_starts = {}
    clauses = {}
    explicit_credits = set()
    for at, end in dash_lines.items():
        reading = _get_dash_line_reading(text, at + 1, end)
        nested = reading[4]
        if nested is None and reading[2] is None:
            # Remask from the same opening as the dash reader, past any extra opening dashes.
            body_start = reading[0][0][1]
            _, spans = _get_masked_inner_quotes(text[body_start:end])
            nested = [(body_start + start, body_start + stop) for start, stop in spans or ()]
        if _is_explicit_russian_credit(text, at, end, nested):
            reading = ([("NARRATOR", at, end)], False, None, [], nested)
            explicit_credits.add(at)
        if nested:
            opener, closer = nested[0]
            tail = text[closer:end]
            if ((_has_stopped_dash_lead(text, at + 1, opener)
                 or _STANDALONE_NO.fullmatch(text, at + 1, opener))
                    and (_is_quote_reporting_tag(
                            tail, quote_stopped=_is_stopped_reporting_quote(text, opener, closer))
                         or _get_inner_stop(text, opener, closer) == "," and _is_dash_attribution(tail.strip(" .")))
                    and not any(role == "NARRATOR" and stop <= opener for role, _, stop in reading[0])
                    and not _is_wrapped_narration_dash(text, at, end)):
                stopped.add(at)
        readings[at] = reading
        if reading[4] is None and reading[2] is None and nested:
            undecided.append(at)
            parts = reading[0]
            if (len(parts) == 2 and parts[1][0] == "NARRATOR"
                    and parts[1][1] >= nested[-1][1]
                    and _is_quote_reporting_tag(
                        text[parts[1][1]:end],
                        quote_stopped=_is_stopped_reporting_quote(text, *nested[-1]))):
                # The lead can belong to quoted dialogue or the surrounding
                # narration. A separate reporting tag belongs to neither reading's speech.
                reporting_starts[at] = parts[1][1]
            elif len(parts) > 2 and parts[1][0] == "NARRATOR" and parts[1][2] <= nested[0][0]:
                # `—Eso es raro —dijo Ana—, y leí...`: no reply can speak the clause before the quotation.
                clauses[at] = parts[1][1:]
            elif len(parts) == 1 and len(nested) == 1 and not text[at:nested[0][0]].strip(_HORIZONTAL_SPACE + "—–"):
                # `—“Go!” Tom said.`: the clause must reach the end of the line. Behind a comma, speech can go on.
                tag = _QUOTE_FIRST_TAG.fullmatch(text, nested[0][1], end)
                if tag and _is_quote_reporting_tag(
                        tag[1], quote_stopped=_is_stopped_reporting_quote(text, *nested[0])):
                    reporting_starts[at] = tag.start(1)

    def is_quote_alone(at):
        parts, _, _, _, nested = readings[at]
        return bool(nested) and text[parts[0][1]:parts[0][2]].rstrip(",;:.!?…") == text[slice(*nested[0])]

    def is_tagged(at):
        # `—and “never,” she said`: the clause can report the quotation alone.
        parts, _, _, _, nested = readings[at]
        own = {end for start, end in nested or () if _get_inner_stop(text, start, end) in tuple(".,!?…")}
        return nested is not None and not is_quote_alone(at) and any(
            role == "SPOKEN" and following == "NARRATOR"
            and (end not in own or re.search("[—–]", text[end:start]))
            for (role, _, end), (following, start, _) in zip(parts, parts[1:], strict=False))

    wrapped_narr = {at for at, end in dash_lines.items()
                    if readings[at][4] and not is_quote_alone(at)
                    and _is_wrapped_narration_dash(text, at, end)}
    if stopped and not any(is_tagged(at) for at in dash_lines.keys() - stopped - wrapped_narr):
        # The ordinary quote reader owns a new sentence with its own marked speech (`— Wait here. “Go,” Paul.`).
        # Beside a turn with a tag, the dash speaks its first sentence too, so the reply decides.
        dash_lines = {at: end for at, end in dash_lines.items() if at not in stopped}
        undecided = [at for at in undecided if at not in stopped]
    credits = [at for at, end in dash_lines.items()
               if (readings[at][4] and len(readings[at][0]) == 1
                   and readings[at][0][0][0] == "SPOKEN" and not is_quote_alone(at))
               and at not in wrapped_narr
               and _is_credit_line(text, at + 1, end, readings[at][4], allow_open_end=allow_open_end)]
    outside = cursor = single_idx = 0
    for start, end in [*sorted([*dash_lines.items(), *wrapped]), (len(text), len(text))]:
        outside = outside or any(mark in text[cursor:start] for mark in QUOTE_MARKS)
        while single_idx < len(single_spans) and single_spans[single_idx][3] <= cursor:
            single_idx += 1
        if single_idx < len(single_spans) and cursor <= single_spans[single_idx][0] < start:
            outside = True
        cursor = max(cursor, end)
    quoted = [at for at, end in dash_lines.items()
              if readings[at][4] or (readings[at][4] is None and readings[at][2] is not None)
              or any(mark in _PAIRED_QUOTE_CHARS for mark in text[at:end])]
    proven = {at for at in dash_lines if at not in wrapped_narr and is_tagged(at)}
    if (outside or credits or wrapped_narr) and not (quoted and proven):
        # The quotation marks decide (#3130). Where a nested quote
        # contradicts them, the reply does.
        undecided = ([] if all(is_quote_alone(at) for at in quoted)
                     else [at for at in dash_lines if not is_quote_alone(at)])
        readings = {at: readings[at] for at in explicit_credits}
        undecided = [at for at in undecided if at not in explicit_credits]
    elif outside:
        # Only a line with its own reporting clause outside nested quotes
        # is proven dialogue. Credits or untagged lines beside it defer.
        undecided = sorted({*undecided, *wrapped_narr,
                            *(at for at in dash_lines if at not in proven and at not in explicit_credits
                              and not is_quote_alone(at))})
        readings = {at: reading for at, reading in readings.items() if at in proven or at in explicit_credits}
    else:
        undecided = sorted({*undecided, *credits, *wrapped_narr})
    ranges = {}
    resumed = {}
    previous = (0, -2)
    for at in undecided:
        readings.pop(at, None)
        # A narrated row can cover adjacent lines.
        start = previous[0] if previous[1] + 1 == at else _get_wrapped_line_start(text, at)
        ranges[at] = previous = (start, reporting_starts.get(at, dash_lines[at]))
        if at in clauses:
            ranges[at] = start, clauses[at][0]
            resumed[at] = [(clauses[at][1], dash_lines[at], False)]
    return readings, ranges, resumed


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


LEGACY_AUTO_QUOTE_ROLES = "mixed_v1"
_AUTO_BARE_READ = lazy_compile(r"\breads?\s*(?:[:,]\s*)?$", re.I)
# #2759: a quoted term inside a noun phrase, as in "the infamous 'Hell' mode".
# These patterns are a cheap first filter. They never free a quote on their
# own: quote_role_parser.is_quoted_noun_modifier must also find the quote
# modifying the noun after it. An article and exactly one word lead to the
# quote. A second word can be a verb ("the girl screamed"), and a
# demonstrative can be a pronoun or start a clause ("that she", "the crowd
# that chanted"). A lower-case word follows the quote.
# A body with clause punctuation or a dash anywhere, or a final full stop
# before any nested closing mark or emphasis marker, is shaped like speech.
_AUTO_TERM_MODIFIER_LEAD = lazy_compile(r"\b(?:the|an?)\s+[^\W\d_][\w’'-]*\s+$", re.I)
_AUTO_TERM_MODIFIER_HEAD = lazy_compile(r"[ \t]+[a-z]")


_INCH_OR_CLOSER_OPENERS = {"”": "“", '"': '"', "＂": "＂"}
_INCH_OR_CLOSER_MARK = lazy_compile('[”"＂]')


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


_LOW_HIGH_MARK = lazy_compile("[„“”]")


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
_PAUSE_CANDIDATE = lazy_compile(_PAUSE_OPENER + r"\s*(?:[—–―?!？！-]{1,2}\s*)?(?:[…⋯‥]|\.\s*\.|・・|。。)")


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
_GLUED_SINGLE_CLOSER = lazy_compile(r"(?<=[^\w\s])['’](?=[^\W\d_])")
# Any single-quote mark, including the prime and reversed marks a scanner
# refuses as closers (#3322).
_SINGLE_QUOTE_MARK = lazy_compile("['‘’′‛]")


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


def _join_pause_spans(text, spans, pauses):
    """-> the spans and the pauses in order. Behind the speech of an open range, a pause is one of its quotations (#3784)."""
    joined, pauses, places = list(pauses), sorted(pauses), {pause[:2] for pause in pauses}
    for start, end, role in spans:
        if (start, end) in places:
            continue
        if isinstance(role, OpenSpeech):
            inside = [pause for pause in pauses[bisect.bisect_left(pauses, (start,)):bisect.bisect_left(pauses, (end + 1,))]
                      if pause[1] <= end]
            joined = [pause for pause in joined if pause not in inside]
            inner = {span[:2]: span for span in (*role.inner, *inside)}
            role = role._replace(inner=tuple(inner[key] for key in sorted(inner)))
        joined.append((start, end, role))
    return sorted(joined, key=lambda span: span[:2])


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
        reading["auto_quote_spans"] = _join_pause_spans(text, spans, pauses)
        defaults = ordinary.get("auto_quote_defaults", ())
        if defaults:
            reading["auto_quote_defaults"] = tuple(
                span for span in defaults if span[:2] not in positions
                or _AUTO_ELLIPSIS_BODY.fullmatch(text, span[0] + 1, span[1]))
    else:
        reading["auto_quote_pauses"] = pauses
        if not ordinary.get("initial_depth") and any(text[a] in _SINGLE_QUOTE_OPEN_CLOSE for a, _, _ in pauses):
            # A positional reading may prove a stripped pause.
            # It never replaces the ordinary neighbour gate.
            reading["auto_quote_spans"] = [
                (a, b, "SPOKEN" if (a, b) in positions or text[a] not in _SINGLE_QUOTE_OPEN_CLOSE
                 else "NARRATOR") for a, b in outer]
    return reading


def _get_pause_analysis(text, ordinary, singles, complete, mixed_siblings, before, after, *, open_turn=False):
    """Overlay only proven pauses on the ordinary Auto decision (#3305)."""
    reading = _get_complete_pause_reading(text, ordinary, singles, before, after) if complete else {}
    if before or after:
        split = _get_split_pause_reading(before, text, after, mixed_siblings, {**ordinary, **reading},
                                         open_turn=open_turn)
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
# A lower-case word that `_STRAIGHT_SINGLE_ELISION` lists is no speech right after another word (`hold 'em!`).
_PLAIN_ELISION = lazy_compile(r"(?<=[A-Za-z] )'[a-z\d]")
_SINGLE_PAUSE = lazy_compile(rf"‘{_PAUSE_HALF}’|{_BEFORE_OPENER}'{_PAUSE_HALF}'")
_CLAUSE_PUNCT = frozenset(",;:—–-)]}、，；：）］」』")
_QUOTED_PAUSE = lazy_compile(_PAUSE_OPENER + _LEADING_PAUSE_HALF.pattern)
_WORDED_SINGLE_MARK = lazy_compile(r"[‘'](?=[^\w‘’']*\w)")


def _get_single_turn_source(chunks, padded=False):
    """Join `chunks` at `_CHUNK_EDGE` without the marks of each single-quoted pause, also one a chunk edge cuts in two.

    With `padded`, a closer and the next opener with nothing but space between them are no pause (`"No."'`, then `'Go.'`).
    """
    return _SINGLE_PAUSE.sub(
        lambda match: f" {match[0][1:-1]} " if not padded or _is_padded_pause(match) else match[0], _CHUNK_EDGE.join(chunks))


def _iter_single_pauses(text):
    """Yield the `(start, end)` of each single-quoted pause of `text`, as `_get_single_turn_source` reads them with `padded`.

    A closer right before a letter (`‘…?’s`) closes none.
    """
    return ((match.start(), match.end() - 1) for match in _SINGLE_PAUSE.finditer(text)
            if _is_padded_pause(match) and not text[match.end():match.end() + 1].isalpha())


def _is_padded_pause(match):
    """True when the `match` of `_SINGLE_PAUSE` is a pause also where an opener can stand apart from its speech."""
    return bool(match[0][1:-1].strip()) and not _PADDED_SINGLE_OPENER.match(match.string, match.start())


def _get_double_quoted_ranges(text):
    """-> (ranges, open_ranges): the `(start, end)` of each outermost double-quoted speech.

    One that has no closer in its paragraph is in `open_ranges`, up to the paragraph's end.
    """
    marks = _paired_quote_mark_positions(text, {})
    ranges, open_ranges, at = [], [], 0
    for end in [*(found.start() for found in _BLANK_LINE.finditer(text)), len(text)]:
        open_pairs, start = {}, None
        while at < len(marks) and marks[at] < end:
            after = _get_open_pairs_after_mark(text, marks[at], open_pairs)
            if after and not open_pairs:
                start = marks[at]
            elif open_pairs and not after:
                ranges.append((start, marks[at]))
            open_pairs = after
            at += 1
        if open_pairs:
            open_ranges.append((start, end))
    return ranges, open_ranges


def _is_cut_clause(text, at, end):
    """True when `text[at:end]` is just the rest of a clause that the chunk edge at `at` cuts in two."""
    clause = text[at:end].strip()
    return text[at - 1].isalnum() and (not clause or clause[0].islower() and _CHUNK_EDGE not in clause
                                       and not _NESTED_CLAUSE_BREAK.search(clause[:-1]))


def _has_certain_double_end(text, at, ranges, open_ranges):
    """True when the marks show where the double-quoted speech ends that runs over the chunk edge at `at`.

    `ranges` and `open_ranges` are those of `_get_double_quoted_ranges(text)`. Without a closer in its paragraph,
    narration can follow anywhere after the edge, except in the rest of a clause.
    """
    def find_end(pairs):
        number = bisect.bisect_left(pairs, at, key=lambda pair: pair[1])
        return pairs[number][1] if number < len(pairs) and pairs[number][0] < at else None

    end = find_end(ranges)
    if end is not None:
        return text[end] not in _SELF_PAIRED or not _is_straight_opener_shaped(text, end)
    end = find_end(open_ranges)
    return end is not None and _is_cut_clause(text, at, end)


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
# What goes on with a sentence behind a term in Japanese, Chinese or Korean: a particle, `という`, `是` or a comma.
_CJK_TERM_TAIL = lazy_compile(r"[はがをのにもで、，的是不就也便和之則则了麼吗嗎已雖虽“”‘’\"']|とい[うっ]|[은는이가을를의에도와과로]")
# No word holds an apostrophe there, and no space has to follow a closer (`‘我们走吧。’她说`, `‘가자’고 말했다`).
_CLOSER_BEFORE_CJK = lazy_compile(rf"(?:’|(?<=\S)')(?={_CJK_LETTER.pattern})")
# Such a closer can also stand before a comma or before a line that goes on (`‘走吧’，她说`). Before an empty line any mark closes.
_CLOSER_BEHIND_CJK = lazy_compile(
    r"(?<=[\u3001-\u30ff\u3400-\u9fff\uff01-\uff60])['’](?=[，、；：]|[^\S\n]*\n[^\S\n]*[^\s'‘’])")
# A typed mark right behind a word opens nothing, also when italics marks, the dot of a short form or the dash of a hidden
# name stand between them (`_Tern_'s crew`, `Smith & Co.'s`, `Mr. B—'s`). The same goes for the Dutch words `'t` and `'s`
# (`'t Regende.`) if no mark behind punctuation follows in the paragraph.
_GLUED_APOSTROPHE = lazy_compile(
    r"(?<=\S)[‘'](?=s\b)|(?<=[^\W_][_*])'|(?<=[^\W_][_*]{2})'|(?<=\w\.)'(?=[a-z])"
    r"|[‘'](?=[st]\s)(?!(?:[^\n]|\n(?![^\S\n]*\n)){0,500}?[^\w\s]['’])")


def _is_mostly_cjk(text):
    """Are most letters of this text Chinese, Japanese or Korean?"""
    return 2 * len(_CJK_LETTER.findall(text)) > sum(map(str.isalnum, text))


def _is_mostly_cjk_letters(text):
    """Are most alphabetic letters of this text Chinese, Japanese or Korean?"""
    cjk = len(_CJK_LETTER.findall(text))
    return bool(cjk) and 2 * cjk > sum(1 for char in text if char.isalpha() or _CJK_LETTER.match(char))


def _has_lower_case_word(text):
    """Does a separate word outside Chinese, Japanese or Korean begin with a small letter?"""
    # A name attached to a verb or particle is part of the CJK clause even
    # when it starts with a small letter, as in `iPhone说` or `alice는`.
    return any(word[0].islower() and not _CJK_LETTER.search(word)
               for word in re.findall(r"[^\W\d_]+", text))


def _has_explicit_dash_tag(text, start, end):
    """Does a dash outside nested quotes introduce a proven reporting tag?"""
    parts, ambiguous, _, _, nested = _get_dash_line_reading(text, start, end)
    return bool(nested) and not ambiguous and any(
        role == "SPOKEN" and following == "NARRATOR"
        and _get_dash_mark(text[speech_end:tag_start].strip(_HORIZONTAL_SPACE), 0)[0]
        for (role, _, speech_end), (following, tag_start, _) in zip(parts, parts[1:], strict=False))
_CJK_TRAILING_STOP = lazy_compile(rf"{_CJK_LETTER.pattern}[。！？][{_HORIZONTAL_SPACE}\u3000]*$")
_HANGUL_PARTICLE_AT_END = lazy_compile(r"\b(?:[가-힣]{2,}|[씨님군양])(?:[은는이가을를]|에[게서])$")
_LATIN_LABEL_CHARS = r"A-Za-zÀ-ÖØ-öø-ɏ0-9"
_LATIN_WORD = rf"[{_LATIN_LABEL_CHARS}]+(?:[-'’][{_LATIN_LABEL_CHARS}]+)*"
_CJK_WORDS = rf"{_CJK_LETTER.pattern}+(?:[{_HORIZONTAL_SPACE}\u3000]+{_CJK_LETTER.pattern}+)*"
_CJK_MIXED_LABEL = lazy_compile(  # `제목 e-mail note:`, `app store 제목:`, `标题 help desk:`
    rf"(?:{_CJK_WORDS}(?:[{_HORIZONTAL_SPACE}\u3000]+{_LATIN_WORD})+"
    rf"|(?P<latin>{_LATIN_WORD}(?:[{_HORIZONTAL_SPACE}\u3000]+{_LATIN_WORD})*)"
    rf"[{_HORIZONTAL_SPACE}\u3000]+{_CJK_WORDS})"
    rf"[{_HORIZONTAL_SPACE}\u3000]*[:：]")
_CJK_SAYING_AT_END = lazy_compile(r"[说說道问問喊叫答曰][，：,:]?\s*$")
# `——de Gaulle说“走吧。”`: Chinese, Japanese and Korean set a foreign word or a quotation mark beside
# their own letters. A Western sentence sets a foreign word off with spaces (`— The kanji 山 means “hill”`).
_CJK_TOUCHES_WORD = lazy_compile(rf"{_CJK_LETTER.pattern}[A-Za-zÀ-ɏ]|[A-Za-zÀ-ɏ]{_CJK_LETTER.pattern}")
_CJK_TOUCHES_QUOTE = lazy_compile(
    rf"{_CJK_LETTER.pattern}[“‘「『]|[”’」』]{_CJK_LETTER.pattern}|[”」』][^\W\d_]")


def _is_cjk_pause_dash_line(line_body, outside_line, chunk_is_cjk):
    """True when a dash line with CJK letters outside nested quotes belongs to CJK prose."""
    # Count runs, not letters: a long place name is one foreign word.
    cjk_runs = len(re.findall(f"{_CJK_LETTER.pattern}+", outside_line))
    other_words = len(re.findall(r"[^\W\d_]+", _CJK_LETTER.sub(" ", outside_line)))
    return (chunk_is_cjk or cjk_runs >= other_words
            or _CJK_TOUCHES_WORD.search(outside_line) is not None
            or _CJK_TOUCHES_QUOTE.search(line_body) is not None)


def _is_quotation_framed_by_cjk(line_body, chunk_is_cjk, has_western_line=False):
    """Are the words on both sides of each quotation Chinese, Japanese or Korean (`— e-mail 제목은 “안녕.”`)?

    Korean sets a space before a quotation, so touching letters alone do not show the script. A Western
    sentence can also end a clause on a foreign word (`— I love 서울 “a lot.”`), so the quotation or the chunk must agree.
    In a Western chunk the quotation can be a reading (`— It is written 東京 “とうきょう.”`), so it does not count there.
    """
    spans = _get_masked_inner_quotes(line_body)[1]
    if not spans:
        return False
    inside = [_CJK_LETTER.search(line_body[start:end]) is not None for start, end in spans]
    if chunk_is_cjk and all(inside):
        return True  # `— 제목 e-mail: “안녕.”`
    lead = line_body[:spans[0][0]].strip(_HORIZONTAL_SPACE + "\u3000—–")
    # A CJK label with a borrowed word or phrase can lead into a quote in any script (with an optional continuation).
    after_quote = line_body[spans[0][1]:]
    if (len(spans) == 1 and (label := _CJK_MIXED_LABEL.fullmatch(lead))
            and (not label["latin"] or not _has_clause_word(label["latin"]))
            and (not any(map(str.isalpha, after_quote))
                 or _get_inner_stop(line_body, *spans[0]) in tuple(".!?…。！？")
                 or _is_quote_reporting_tag(after_quote.lstrip()))):
        return True
    if ((chunk_is_cjk or all(inside) and not has_western_line) and lead.endswith((":", "："))
            and _CJK_LETTER.match(lead)):
        return True  # `밤이 왔다.\n— 제목 e-mail: “Hello.”`
    trailing_stop = _CJK_TRAILING_STOP.search(line_body) is not None
    if trailing_stop and not any(map(str.isalpha, lead)):
        return True  # The quotation opens the turn and a CJK clause closes it.
    framed = False
    edges = [0, *(edge for span in spans for edge in span), len(line_body)]
    for index in range(0, len(edges), 2):
        words = re.findall(r"[^\W\d_]+", line_body[edges[index]:edges[index + 1]])
        beside = ([words[0]] if words and index else []) + ([words[-1]] if words and index + 2 < len(edges) else [])
        if not all(map(_CJK_LETTER.search, beside)):
            return False
        framed = framed or bool(beside)
    if not framed:
        return False
    if chunk_is_cjk or trailing_stop or lead.endswith(("。", "！", "？", "：", "，")):
        return True
    # A Korean particle can introduce a foreign quote even in a one-line chunk.
    # A preceding Western clause can instead end in a Korean name (`I called 박성은 “my friend.”`).
    particle = _HANGUL_PARTICLE_AT_END.search(lead)
    if particle is not None:
        # 은, 이 and 을 follow a syllable with a final consonant. 는, 가 and 를 follow an open syllable.
        has_final_consonant = (ord(lead[-2]) - ord("가")) % 28 != 0
        if lead[-1] not in "게서" and has_final_consonant != (lead[-1] in "은이을"):
            return False
        prefix = lead[:particle.start()].rstrip(_HORIZONTAL_SPACE)
        if (not any(map(str.isupper, prefix)) or _is_dash_attribution(prefix)
                or not _has_clause_word(prefix)
                or all(inside) and not has_western_line):
            return True
    if all(inside) and not has_western_line and _CJK_SAYING_AT_END.search(lead):
        return True  # `——de Gaulle 说 “走吧。”`
    # A Western clause can give a reading in the source script even in a one-line chunk.
    prefix = _CJK_LETTER.split(lead, maxsplit=1)[0]
    return (any(inside) and not has_western_line
            and (not re.search(_LETTER_PAIR, prefix) or _is_dash_attribution(prefix)))


def _text_outside_nested_quotes(text):
    """-> `text` with balanced nested quotes (or an unclosed trailing quote) removed."""
    _masked, spans = _get_masked_inner_quotes(text)
    if spans is None:
        # An inner elision or stray single mark (`“Tell ‘Em hello，”他说。`)
        # can unbalance the secondary walk while outer paired marks balance.
        find_close = _get_nested_quote_matcher(text)
        parts, pos = [], 0
        while pos < len(text):
            close = find_close(pos)
            if close is None:
                parts.append(text[pos])
                pos += 1
            elif close < 0:
                break
            else:
                pos = close + 1
        return "".join(parts)
    if not spans:
        return text
    parts, pos = [], 0
    for start, end in spans:
        parts.append(text[pos:start])
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _has_unspaced_closer(text):
    """True when a single quotation mark closes beside a Chinese, Japanese or Korean letter, as such a text prints it."""
    return _CLOSER_BEFORE_CJK.search(text) is not None or (
        _CLOSER_BEHIND_CJK.search(text) is not None and _is_mostly_cjk(text))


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


def _is_reporting_tag_after(source, at, stop):
    """True when a reporting tag follows the mark, and a possessive cannot govern its first word.

    `the guards’ Idris said` ends a quotation. `the guards’ captain said` may still be inside it.
    """
    tail = source[at + 1:min(at + 1 + _ATTRIBUTION_WINDOW, stop)].lstrip()
    if not _is_mixed_sibling_reporting_tag(tail):
        return False
    lead = re.match(r"\w+", tail)
    return lead is None or not lead[0][0].islower() or re.fullmatch(
        rf"{_PERSONAL_PRONOUN_SUBJECT}|the|an?|my|your|his|her|our|their|{_REPORTING_VERBS}", lead[0]) is not None


def is_apostrophe_shaped(source, at):
    """True when the mark at `at` can be the apostrophe of a possessive or of a dropped letter at the end of a word."""
    return _is_possessive_shaped_closer(source, at) or _is_elided_word_before(source, at)


def _is_apostrophe_before_word(source, at, stop):
    """True when the mark ends a possessive or a dropped letter, and the clause just goes on (`the boys’ boat`, `goin’ home`).

    A reporting tag behind the mark speaks for the end of a speech, and a finite verb for a term (`‘Mons’ is a name`).
    """
    tail = source[at + 1:min(at + 1 + _ATTRIBUTION_WINDOW, stop)]
    return (tail[:1].isspace() and tail.lstrip()[:1].islower()
            and (_is_elided_word_before(source, at)
                 or _is_possessive_shaped_closer(source, at) and not _AUTO_FINITE_PREDICATE.match(tail))
            and not _is_reporting_tag_after(source, at, stop))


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
        best = max(letters, key=levels.get)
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
    asked = settled = reopened = has_term = False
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
                if asked and not (reopens and kind == "reopen"):
                    # The speech after the mark has ended, and the next one shows nothing new.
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


def _is_apostrophe_shaped_opener(source, start):
    """True when the opener at `start` can be an apostrophe: a typed mark (`on the 'phone`), or `‘` before a lower-case word.

    Automatic quote conversion turns the apostrophe at the start of a word the wrong way (`on the ‘phone`, `‘Tis`).
    """
    return (source[start] == "'" or source[start + 1:start + 2].islower()
            or _STRAIGHT_SINGLE_ELISION.match(source, start + 1) is not None)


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
    return bool((analysis.get("chunk_quote_context") or {}).get("single_turns"))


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
        (analysis.get("initial_outer_opener"), analysis.get("final_outer_opener")))


def _get_cut_word_regions(text, analysis):
    """-> the regions that a resume compares `by_word` with the saved rows. Words whose role the reply settled have none.

    Those are the words of `unsettled_regions`, and beside a single-quoted turn also the unverified stretches.
    """
    unsettled = analysis.get("unsettled_regions", ())
    ranges = (sorted(analysis.get("unverified_carried_ranges", ()))
              if analysis.get("check_cut_word_roles") and _has_cut_single_turn(analysis) else ())
    found, at = [], 0
    for number, region in enumerate(analysis["regions"]):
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


def _is_open_worded_cut_tail(whole, open_start):
    """True when `whole[open_start:]` opens a single worded turn left open at the cut."""
    opener = whole[open_start]
    if opener in _SELF_PAIRED:
        return _is_straight_opener_shaped(whole, open_start) and bool(tokens(whole[open_start + 1:]))
    return opener in _PAIR_OPENERS and bool(tokens(whole[open_start + 1:]))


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


def _get_split_pause_reading(before, text, after, mixed_siblings, analysis, *, open_turn=False):
    """Restore delimiters to check pairing only. Keep this chunk's own roles (#3305)."""
    prefix, leading = _get_pause_across_cut(before, text)
    trailing, suffix = _get_pause_across_cut(text, after)
    if not prefix and not suffix:
        return {}
    whole = prefix + text + suffix
    # A punctuation-only opener can look like a closer, especially when
    # the next quote touches this one. The cut already gives us the pair.
    carried = len(prefix) + len(leading) if prefix.startswith(("«", "»")) else 0
    unpaired = []
    paired = _paired_quote_intervals(whole, carried, len(whole), [], unpaired, keep_open_turn=True)
    trailing_open = None
    if unpaired:
        if not suffix and after and len(unpaired) == 1 and unpaired[0][1] == len(whole):
            open_start = unpaired[0][0]
            if open_start >= len(prefix) + len(leading) and _is_open_worded_cut_tail(whole, open_start):
                trailing_open = open_start
        if trailing_open is None:
            return {}
    if carried:
        paired.insert(0, (0, carried - 1))
    limit = trailing_open if trailing_open is not None else len(whole)
    singles = get_single_quoted_speech_spans(whole[:limit], mixed_siblings=mixed_siblings)
    bounds = _get_pause_bounds(before, whole[:limit], whole[limit:] + after)
    outer = _get_outer_quote_intervals(paired, _get_auto_pause_singles(whole[:limit], singles, *bounds))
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
    if (prefix and trailing_open is not None
            and (analysis.get("initial_depth") or open_turn and not analysis.get("check_cut_word_roles"))):
        reading["open_turn_after_pause"] = True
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
        reading["auto_quote_spans"] = _join_pause_spans(text, spans, edges)
    else:
        # No Auto partition here. Leave the mechanical gate in charge of
        # every other quote, including labels and unverified ranges.
        # Carried depth can suppress the local scan. The restored pairs
        # also certify complete pauses on this side of the cut.
        local = {(a, b, "SPOKEN") for a, b in intervals
                 if _PAUSE_BODY.fullmatch(text, a + 1, b)}
        reading["auto_quote_pauses"] = sorted(local.union(analysis.get("auto_quote_pauses", ()), edges))
        # Reading the closer as an opener can swallow narration after
        # the pauses. Only offer a partition if every pair is a pause
        # and no other speech runs into, out of or through the chunk.
        # A pause inside a longer word (`‘…’s odd`) stays with the reply.
        if (leading and intervals and intervals[0][0] == len(leading)
                and len(local) == len(intervals) and not spans
                and not open_turn and trailing_open is None
                and all(text[b] not in _SINGLE_QUOTE_OPEN_CLOSE.values() or _record_single_quote_closer(text, b)
                        for _, b in intervals)):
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


_COPY_MARK = lazy_compile(r"[“”]|\n[^\S\n]*\n\s*(?:[_*]*(“))?")


def _get_copy_speeches(text, continuations):
    """-> the speeches of a copy in the American style, or None if one has no end. There `“` and `”` are outer marks only.

    One that is open where the text ends has its end there. `continuations` gets the marks that open a later paragraph of
    a speech.
    """
    speeches, start = [], None
    for match in _COPY_MARK.finditer(text):
        if match.group() == "”" and start is not None:
            speeches.append((start, match.start()))
            start = None
        elif match.group() == "“" and start is None:
            start = match.start()
        elif match[1] and start is None:
            start = match.start(1)
        elif match[1]:
            continuations.append(match.start(1))
        elif match.group() in "“”" or start is not None and match.end() < len(text):
            return None
    # Behind an opener at the end of the text no word is left that somebody could say.
    return speeches if start is None or not text[start + 1:].strip() else [*speeches, (start, len(text))]


def _get_auto_quote_reading(text, single_spans, auto_quote_roles, before, after, *, abstention_sink=None,
                            label_hints=(), straight_roles=True, content_marks=(), soft_marks=True, speeches=(),
                            open_ranges=(), adopted=(), is_copy=False):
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
    `auto_quote_marks_agree` says that only a hint of #2928 sends the chunk to the model. The marks settled such a
    chunk before, so their split still stands when the model fails.

    `speeches` and `open_ranges` come from `_get_single_speeches` and are spans too (#3784). `adopted` are the
    single-quoted speeches that hold a paired quotation. Neither is a term, so no guess makes them narration.
    """
    soft_hints = [] if soft_marks and auto_quote_roles is True and straight_roles else None
    single_options = {}
    if speeches or open_ranges or adopted:
        # A quotation inside a sure speech is content.
        content_marks = {*content_marks, *(at for start, end, _ in speeches for at in range(start, end)
                                           if text[at] in _PAIRED_QUOTE_CHARS)}
        known = {at for start, _, reopened in speeches for at in (start, *reopened)} | {start for start, *_ in open_ranges}
        single_spans = [*(span for span in single_spans if span[0] not in known),
                        *((start, start + 1, end, end) for start, end, _ in speeches)]
        # Behind narration, the only quotation, cut by the chunk edge, can be a passage that the narrator quotes, as a closed one can.
        cut = {start for start, end, reopened in speeches if len(single_spans) == 1 and end >= len(text) and not reopened
               and not _is_paragraph_continuation_opener(text, start)}
        single_options = dict(open_ranges=_get_open_speech_roles(text, open_ranges, single_spans, after),
                              spoken_openers=known.difference(cut).union(_get_settled_nested_openers(text, adopted)))
    reopened_marks = [at for *_, reopened in speeches for at in reopened]
    continuations = []
    if is_copy:
        strict = paired = _get_copy_speeches(text, continuations)
    else:
        strict = _paired_quote_intervals(text, 0, len(text), content_marks=content_marks)
        paired = _paired_quote_intervals(text, 0, len(text), continuations, content_marks=content_marks)
    defaults = []
    strict_unbalanced = strict is None or (
        paired is not None and _is_false_strict_continuation_pairing(text, strict, paired, continuations)
    )
    if (paired is not None and (is_copy or strict_unbalanced or (paired == strict and not continuations))
            and not _has_inch_or_reopen_mark(text)):
        continuations.extend(reopened_marks)
        spans = _get_auto_quote_spans(text, paired, single_spans, auto_quote_roles, before, after,
                                      abstention_sink=abstention_sink, default_sink=defaults,
                                      label_hints=label_hints, continuations=continuations,
                                      soft_hint_sink=soft_hints, keeps_defaults=is_copy, is_copy=is_copy,
                                      earlier_reading=not soft_marks, **single_options)
        if spans is None:
            return {"auto_quote_unverified": True}
        if not spans or soft_hints:
            literal = _get_literal_quote_reading(
                text, paired, auto_quote_roles is True and straight_roles and not continuations and not single_spans,
                reads_glued_cjk=soft_marks)
            if not spans or literal.get("auto_quote_unverified"):
                return literal
        reading = {"auto_quote_spans": spans}
        if soft_hints:
            reading["auto_quote_marks_agree"] = True
        if defaults:
            reading["auto_quote_defaults"] = tuple(defaults)
        if strict_unbalanced:
            reading["auto_quote_strict_unbalanced"] = True
        if continuations:
            reading["auto_quote_continuations"] = tuple(continuations)
        return reading
    spans = None if strict is None else _get_auto_quote_spans(
        text, strict, single_spans, auto_quote_roles, before, after, abstention_sink=abstention_sink,
        default_sink=defaults, label_hints=label_hints, continuations=reopened_marks,
        earlier_reading=not soft_marks, **single_options)
    return {"auto_quote_unverified": True, **({"auto_quote_spans": spans} if spans else {}),
            **({"auto_quote_continuations": tuple(reopened_marks)} if spans and reopened_marks else {}),
            **({"auto_quote_defaults": tuple(defaults)} if spans and defaults else {})}


def _get_literal_quote_reading(text, paired, checks_straight, *, reads_glued_cjk):
    """-> the analysis keys of a chunk where every quote keeps the ordinary role of its mark.

    `reads_glued_cjk` is off for the earlier reading, so a saved cut and a saved row keep theirs (#3052).
    """
    # Check an unambiguous literal split in Auto even when every
    # role was the ordinary paired-quote default (#2745).
    if not checks_straight:
        return {}
    straight = [(a, b) for a, b in paired if text[a] == '"']
    if any(not (_is_straight_opener_shaped(text, a) and (
               _is_straight_closer_shaped(text, b) or (reads_glued_cjk and _is_glued_cjk_closer(text, b))))
           for a, b in straight):
        return {"auto_quote_unverified": True}
    if not straight or any(_contains_paired_quote(text, a + 1, b) for a, b in straight):
        return {}
    # Only the literal split checks these defaults. The model,
    # forecast and recovery keep the ordinary mechanical gate.
    return {"auto_quote_straight_defaults": [(a, b, "SPOKEN") for a, b in paired]}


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


# In `In the comic "Wham!" Nora gave the`, the first quote is a title inside the sentence.
# In `In the hall Nora shouted "Wait!"`, it is speech that ends the sentence.
_AUTO_FRONTED_QUOTE = lazy_compile(
    r"(?:^|[.!?…][\"”’')\]]*\s+)(?:above|at|below|beneath|beside|in|inside|near|on|under|upon)\s"
    r"(?P<phrase>[^.!?…,;:\"“”]*)$", re.I)
_AUTO_FRONTED_REPORT = lazy_compile(
    # The last subject speaks: "at the foot of the hill Nora shouted".
    rf"(?s:.*)\s(?P<subject>{_REPORTING_SUBJECT}|(?i:an?|my|his|her|our|their|your)\s+[\w’'-]+|(?i:someone|somebody|everyone|everybody))"
    rf"(?:\s+(?i:[a-z]+ly))?\s+"
    rf"(?i:{_REPORTING_VERBS}|(?P<names>called)|gasped|muttered|roared|screamed|yelled)(?:\s+out)?"
    r"(?:\s+(?i:[a-z]+ly))?\s*$")
_AUTO_FRONTED_RELATIVE = lazy_compile(r"\s(?:that|which|who|whom|whose)\b", re.I)


def _get_auto_quoted_lead(text, spans, index):
    """Return the lead to a quote, with each earlier quote cut to its closing punctuation.

    `The sign said "Danger" in red, but he ignored the` names the sign. The words of the earlier quotation do not.
    """
    pos, parts = spans[index][0], []
    floor = pos - _AUTO_LEAD_WINDOW
    for previous in range(index - 1, -1, -1):
        start, end = spans[previous]
        if end < floor:
            break
        parts.append(text[end + 1:pos])
        closes = text[end - 1:end] in _SENTENCE_END
        if closes and (fronted := _AUTO_FRONTED_QUOTE.search(text[max(floor, 0):start])):
            phrase = fronted["phrase"]
            closes = (not _AUTO_FRONTED_RELATIVE.search(phrase.lstrip())
                      and (report := _AUTO_FRONTED_REPORT.match(" " + phrase)) is not None
                      # "In the comic Nora called" names the comic. "In the hall Nora called" is speech.
                      and not (report["names"] and _AUTO_WRITTEN_VETO.search(phrase))
                      and (_is_auto_plain_speaker_subject(report["subject"])
                           or report["subject"].casefold() in {"someone", "somebody", "everyone", "everybody"}))
        parts.append(text[end - 1:end] if closes else " ")
        pos = start
    return (text[max(floor, 0):max(pos, 0)] + "".join(reversed(parts)))[-_AUTO_LEAD_WINDOW:]


def _get_auto_quote_spans(text, paired, single_spans, auto_quote_roles, before, after, *, abstention_sink=None,
                          default_sink=None, label_hints=(), continuations=(), soft_hint_sink=None, open_ranges=(),
                          spoken_openers=(), keeps_defaults=False, is_copy=False, earlier_reading=False):
    """-> one `(open, close, role)` per outer quote of `paired` and `single_spans`.

    Each `(start, stop, role)` of `open_ranges` is one span too, with that role for its rows. A quotation that opens at
    one of `spoken_openers` is no term. Without a rule it is speech, but a letter that somebody reads stays open, and
    so does a text that a colon in the paragraph before announces without a speech verb.

    The list is empty when all defaults bind and no rule changes the split, unless `keeps_defaults`. `soft_hint_sink`
    receives the hints of #2928 when nothing else keeps the list.
    It is None when a single span and a paired one cross.
    `default_sink` receives `(open, close, role)`
    for each span whose role no rule decided: the quote mark's default, or
    None where Auto leaves a term-shaped guess to the model (#2759).
    In a copy it also receives what a rule calls narration, because the reply may still voice that.
    """
    outer = _get_outer_quote_intervals(paired + [(start, stop - 1) for start, stop, _ in open_ranges], single_spans)
    if outer is None:
        return None
    cont_set, open_roles = set(continuations), {start: role for start, _, role in open_ranges}
    result, soft_hints = [], []
    changed = False
    window = _AUTO_BOUND_CONTEXT if auto_quote_roles in _AUTO_BOUND_POLICIES else _AUTO_CONTEXT
    prefix_window = 2 * window if auto_quote_roles in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES) else window
    for i, (start, end) in enumerate(outer):
        if start in open_roles:
            changed = True
            result.append((start, end, open_roles[start]))
            continue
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
                    prefix, body, suffix, has_next, auto_quote_roles, suffix_truncated=suffix_truncated,
                    earlier_reading=earlier_reading,
                    quoted_lead=_get_auto_quoted_lead(text, outer, i)
                    if i and auto_quote_roles is True and not earlier_reading else None)
            except AutoQuoteRoleAbstention as abstention:
                # The rules and the parse chose different report verbs, or
                # there is no parse to check. Auto does not decide this quote.
                role = "AMBIGUOUS"
                if abstention_sink is not None:
                    abstention_sink.append({"start": start, "end": end, "reason": abstention.reason})
            if (role == "NARRATOR" and _is_auto_letter_lead(text[:start])
                    and _is_quoted_letter_span(text, start, end, cont_set, prefix=prefix)):
                role = None
            if role == "AMBIGUOUS" or role == "NARRATOR" and start in spoken_openers:
                role = None
            elif role == "NARRATOR" or (attached and role == "SPOKEN" and _AUTO_ARTICLE.search(prefix)):
                # Literal regions may voice a display or absorb the article as a speaker label.
                changed = True
            elif (role is None and not (attached and (_AUTO_ARTICLE.search(prefix) or _AUTO_ORIGIN_PREDICATE.match(suffix)))
                  and not _is_quoted_letter_span(text, start, end, cont_set, prefix=prefix, allow_inline_read=True)):
                # Bare "read" can be silent or aloud. Nested quotes retain the
                # established convention and all other spans keep the older evidence.
                role, is_default = _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next)
                if start in spoken_openers and (is_default or role is None) and not (
                        prefix.rstrip().endswith(":") and _is_paragraph_continuation_opener(text, start)):
                    role, is_default = "SPOKEN", False
                if is_default:
                    if start in label_hints or is_copy and (
                            prefix.rstrip().endswith(":") and _is_paragraph_continuation_opener(text, start)
                            or end < len(text) and body.rstrip("_* \n")[-1:].isalnum() and not _AUTO_GROUNDED_TAIL.match(suffix)
                            and (_is_mid_sentence(text, start) or (
                                _CJK_TERM_TAIL.match(text, end + 1) if _CJK_LETTER.match(body.rstrip("_* \n")[-1:])
                                else text[end + 1:end + 2] not in tuple(",.!?;:…")))):
                        # Somebody can speak this passage, or it is a letter, a title or a term in the narration. The
                        # sign at the end of a speech stands inside the marks, and in some languages behind them. A
                        # Chinese or Japanese speech often has none, so there the sentence must go on around the term.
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
                    if auto_quote_roles is True:
                        if _is_auto_quote_hint(text, start, end, soft_marks=False):
                            changed = True
                        elif soft_hint_sink is not None and _is_auto_quote_hint(text, start, end):
                            soft_hints.append((start, end))
                    if default_sink is not None:
                        default_sink.append((start, end, role))
        if is_copy and role == "NARRATOR":
            role = None  # Main left it to the reply, and it can be right: a letter that somebody reads aloud.
            if default_sink is not None:
                default_sink.append((start, end, "NARRATOR"))
        changed |= role != ("NARRATOR" if single else "SPOKEN")
        result.append((start, end, role))
    if soft_hints and not changed:
        soft_hint_sink.extend(soft_hints)
        changed = True
    return result if changed or keeps_defaults else []


def _can_open_nothing(text, start, closers):
    """True when the mark at `start`, in the middle of a paragraph that never closes it, can be an apostrophe.

    A mark behind a word can (`on the 'phone.`), and one before a listed elision. Any other mark behind punctuation can as
    long as no speech has ended in its paragraph. After one it opens the next speech (`'No,' he said. 'It rained.`).
    `closers` are the places where speeches end.
    """
    if not _is_apostrophe_shaped_opener(text, start):
        return False
    if _is_paragraph_continuation_opener(text, start):
        return _STRAIGHT_SINGLE_ELISION.match(text, start + 1) is not None
    number = bisect.bisect_left(closers, start)
    return (_is_single_opener_behind_word(text, start) or _STRAIGHT_SINGLE_ELISION.match(text, start + 1) is not None
            or not number or _BLANK_LINE.search(text, closers[number - 1], start) is not None)


def _get_nearest_single_pairs(text):
    """-> [(start, end)]: each closing single mark behind punctuation with the nearest opening mark before it."""
    source, pairs = _get_single_turn_source([text], True), []
    for opener in _SINGLE_QUOTE_OPEN_CLOSE:
        start = None
        for at, kind in _get_single_turn_marks(source, opener, (), (), True)[0]:
            if kind == "close":
                pairs += [] if start is None else [(start, at)]
                start = None
            elif kind != "letter":
                start = at
    return sorted(pairs)


def _get_open_speech_roles(text, open_ranges, single_spans, next_head):
    """-> [(start, stop, OpenSpeech)] for the `open_ranges` of `_get_single_speeches`, beside the closed `single_spans`.

    The quotations inside a range count behind the speech. A rule can settle that one is speech. All other ones are
    left to the reply.
    """
    if not open_ranges:
        return []
    starts = [start for start, *_ in open_ranges]
    closers = sorted(end for *_, end in single_spans if not text[end - 1].isalnum())

    def is_inside(start, end):
        number = bisect.bisect_left(starts, start) - 1
        return number >= 0 and end < open_ranges[number][1]

    def get_settled_speeches(paired, singles):
        guesses = []
        spans = _get_auto_quote_spans(text, paired, singles, True, "", "", default_sink=guesses, keeps_defaults=True) or ()
        return {span[:2] for span in spans if span[2] == "SPOKEN"}.difference(span[:2] for span in guesses)

    paired = [pair for pair in _paired_quote_intervals(text, 0, len(text), []) or () if is_inside(*pair)]
    singles = []
    for begin, stop in ((start + 1, stop) for start, stop, *_ in open_ranges):
        turns = [(first, end) for first, end, last, _ in _get_single_turns([text[begin:stop]], scanned={}) if end == last]
        singles += [(begin + first, begin + first + 1, begin + end, begin + end)
                    for first, end in turns or _get_nearest_single_pairs(text[begin:stop])]
    singles += [(first, first + 1, end, end) for first, end in _iter_single_pauses(text) if is_inside(first, end)]
    outer = _get_outer_quote_intervals(paired, singles, skip_crossings=True)
    settled = get_settled_speeches(paired, singles)
    nearest = get_settled_speeches([], [(start, start + 1, end, end) for start, stop, ends, *_ in open_ranges
                                        for end in (ends[0] if ends else stop,)])
    result, number = [], 0
    for start, stop, ends, runs_on, first in open_ranges:
        inner = []
        while number < len(outer) and outer[number][0] < stop:
            inner.append((*outer[number], "SPOKEN" if outer[number] in settled else None))
            number += 1
        # The next chunk can show that no speech runs into it.
        goes_on = runs_on and (stop < len(text) or not next_head or _is_speech_running_into(next_head, text[start]))
        may_narrate = first == start and (
            (start, ends[0]) not in nearest or any(end == ends[0] for _, end, _ in inner) if ends else
            not goes_on or _can_open_nothing(text, start, closers) and (
                (start, stop) not in nearest or _STRAIGHT_SINGLE_ELISION.match(text, start + 1) is not None)) or bool(
            _AUTO_BARE_READ.search(text, max(0, first - _AUTO_CONTEXT), first) or _is_auto_letter_lead(text[:first]))
        is_lost = not ends or stop > ends[-1] + 1 and not runs_on
        if not ends:
            # A closer of the wrong kind (`‘We left.' He nodded.`).
            get_inner_reach = get_range_reach(span[:2] for span in inner)
            ends = tuple(match.start() for match in _WRONG_CLOSER.finditer(text, start + 1, stop)
                         if match[0] != text[start] and get_inner_reach(match.start() + 1) < match.start())
        result.append((start, stop, OpenSpeech(ends, runs_on, is_lost, may_narrate, tuple(inner))))
    return result


def _get_settled_nested_openers(text, adopted):
    """-> the openers of the `adopted` single-quoted speeches whose place in the sentence is no quotation in prose (#2861)."""
    return {span[0] for span in adopted}.difference(_get_undecided_nested_openers(text, adopted))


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
# Dashes and dots that begin what is told behind a quotation. A dash right before a number can be a minus.
_SILENT_TAIL = lazy_compile(r"((?:(?<!\S)[.…⋯‥]+|(?<![—–―‒-])[—–―‒-]+)\s*)$")
_SILENT_LEAD = lazy_compile(r"\s*(?=[—–―‒…⋯‥-]|\.\s?\.)(?![\s.…⋯‥—–―‒-]*\d)([\s.…⋯‥—–―‒-]+)")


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
            elif current[0] != match.group() or role is not None and role != current[1]:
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

    def is_left_out(at):
        return current is None or current[2] != previous_row and (current[0] != source[at] or current[1] == "SPOKEN")

    def consume_narration(pos, stop, is_before_quotation=False):
        # Nobody hears a dash beside a quotation, or dots of their own there (`‘Go.’—‘No.’`, `‘Go!’ … said Mara`, #3784),
        # nor a comma or a full stop that stands behind its closing mark (`„Geh“, sagte er.`).
        for silent in (_SIGN_BEHIND_CLOSER, _SILENT_LEAD):
            lead = silent.match(source, pos, stop) if pos > 0 else None
            if lead and is_left_out(lead.start(1)):
                pos = lead.end()
        tail = _SILENT_TAIL.search(source, pos, stop) if is_before_quotation else None
        if not consume(pos, tail.start(1) if tail else stop, "NARRATOR"):
            return False
        return tail is None or is_left_out(tail.start(1)) or consume(tail.start(1), stop, "NARRATOR")

    def consume_reply_range(start, stop, speech_first):
        """Read a range whose rows can have either role, see `ReplyRange`. -> as `consume_quotations`."""
        for match in words.finditer(source, start, stop):
            sign = match.group()
            if not re.match(r"\w", sign) and (current is None or current[0] != sign) and (
                    sign in _SILENT_RANGE_SIGNS or current is None or current[2] != previous_row):
                continue  # The reply can leave out a mark, a dash, or a sign at the edge of a row.
            if current is None:
                return stopped(match.start())
            if speech_first and re.match(r"\w", sign):
                if current[1] == "NARRATOR" and not current_is_system():
                    return stopped(match.start())
                speech_first = False
            if not consume(match.start(), match.end(), current[1]):
                return stopped(failed_at)
        return None

    def consume_dash_speech(start, stop, body_start, open_end):
        """Read a proven dash-dialogue speech `[body_start, stop)` with optional leading dash in `[start, body_start)`."""
        prefix_pos = start
        for match in words.finditer(source, start, body_start):
            if (current is not None and current[2] == previous_row and current[0] == match.group()
                    and (current_is_system() or current[1] == "NARRATOR")):
                if not consume(match.start(), match.end(), "NARRATOR"):
                    return stopped(failed_at)
                prefix_pos = match.end()
            else:
                break
        if current is None:
            return stopped(start)
        if (previous_row == current[2] and not current_is_system()
                and (open_end is None or source[open_end:start].strip())):
            return stopped(start)
        for match in words.finditer(source, prefix_pos, body_start):
            if current is not None and current[0] == match.group() and (
                    current_is_system() or current[1] == "SPOKEN"):
                if not consume(match.start(), match.end(), "SPOKEN"):
                    return stopped(failed_at)
        if not consume(body_start, stop, "SPOKEN"):
            return stopped(failed_at)
        return None

    def consume_quotations(pos, stop, quotations):
        """Read the narration of `source[pos:stop]` and the quotations in it. -> where the walk stopped, or None."""
        open_end = None
        for start, end, role in quotations:
            if not consume_narration(pos, start, True):
                return stopped(failed_at)
            if start < 0 and role is None:
                # An unmarked prefix before a verified restart has no
                # delimiters to drop. Its words still have to match.
                failure = None if consume(0, end + 1, None) else stopped(failed_at)
            elif isinstance(role, OpenSpeech):
                failure = consume_open_speech(start, end + 1, role)
                open_end = end + 1
            elif isinstance(role, ReplyRange):
                failure = consume_reply_range(start, end + 1, role.speech_first)
            elif isinstance(role, DashSpeech):
                failure = consume_dash_speech(start, end + 1, role.body_start, open_end)
            else:
                failure = consume_quotation(start, end, role, open_end)
            if failure:
                return failure
            pos = end + 1
        return None if consume_narration(pos, stop) else stopped(failed_at)

    def consume_open_speech(start, stop, speech):
        """Read a range of `_get_single_speeches` as the reply does, see `OpenSpeech`. -> as `consume_quotations`."""
        def consume_rest(pos):
            return consume_quotations(pos, stop, [span for span in speech.inner if span[0] >= pos])

        if current is None:
            return stopped(start)
        if current[1] == "NARRATOR" and not current_is_system():
            return consume_rest(start) if speech.may_narrate else stopped(start)
        pos = start if current_is_system() and current[0] == source[start] else start + 1
        if speech.is_lost:
            openers = {span[0] for span in speech.inner}
            for match in words.finditer(source, pos, stop):
                if current is not None and not current_is_system() and (
                        current[1] == "NARRATOR" or match.start() in openers and current[0] != source[match.start()]):
                    if match.start() in speech.ends and current[0] != source[match.start()]:
                        return consume_rest(match.end())
                    before = match.start() - 1
                    while source[before].isspace():
                        before -= 1
                    if source[before].isalnum() or source[before] in "'’" and is_apostrophe_shaped(source, before):
                        return stopped(match.start())
                    return consume_rest(match.start())
                if match.start() in speech.ends and is_left_out(match.start()):
                    return consume_rest(match.end())  # No row, or the next speech, follows a closer of the wrong kind.
                if not consume(match.start(), match.end(), "SPOKEN"):
                    return stopped(failed_at)
            return None
        for end in speech.ends:
            if not consume(pos, end, "SPOKEN"):
                return stopped(failed_at)
            pos = end + 1
            # The mark of the next word (`boys ’em`) is not this one.
            if (current is None or current[0] != source[end] or current[2] != previous_row
                    or not consume(end, pos, "SPOKEN")):
                return consume_rest(pos)
        return None if consume(pos, stop, "SPOKEN") else stopped(failed_at)

    def consume_quotation(start, end, role, open_end):
        """Read one quotation, whose rows all have the same role. -> as `consume_quotations`."""
        if current is None:
            return stopped(start)
        # A saved bracket SYSTEM row is narration when model SYSTEM is off.
        # Only a speech guess freed by the gate could newly lose its marks (#3214).
        if ((start, end) in freed_speech and not model_system
                and is_bracket_system_row(entries[current[2]]) and current[0] != source[start]):
            return stopped(start)
        role = role or current[1]
        if (role == "SPOKEN" and previous_row == current[2] and not current_is_system()
                and (open_end is None or source[open_end:start].strip())):
            # Only a speech whose paragraph before is left open can go on in the same row (#3784).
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
        return None

    failure = consume_quotations(0, len(source), spans)
    if failure:
        return failure
    if previous_row is None or (current and current[2] == previous_row):
        return stopped(None)
    return previous_row + 1, None


# #3076: the same evidence applies in every script. Explicit written
# frames can introduce a complete sentence, including its punctuation.
_AUTO_WRITTEN_LEAD = lazy_compile(
    r"\b(?:called(?:\s+(?:in\s+the\s+(?:printed\s+)?volume|the\s+(?:book|sermon|story)))?,?"
    r"|(?:the|these|those)\s+words(?:\s+appended,?)?|words\s+appended,?"
    r"|the\s+(?:signification|meaning)\s+of"
    r"|the\s+title(?:\s+of\s+the\s+book)?\s*(?:[,—–-]+\s*(?:it\s+)?)?(?:was|is))\s*$", re.I)
_AUTO_HINT_LETTER = lazy_compile(r"[A-Z][+\-−]{0,2}")
_AUTO_HINT_DASH_AFTER = lazy_compile(r"\s*[—–-]")
_AUTO_HINT_SENTENCE_END = '.!?…"”’»。！？」』'
_AUTO_ELLIPSIS_BODY = lazy_compile(r"(?=[\s.…]*(?:…|\.\s*\.))[\s.…]+|\s*(?:…[?!]|—…)\s*")

# Keep the older spaced dots (including two dots) for a lone ellipsis.
# With other punctuation require an ellipsis or three dots (#3292, #3305).
# #3320 adds `⋯`, `‥`, two or more `・` or `。`, a run of mixed dots,
# a spaced dash, the horizontal bar and two leading marks (`?!…`).
# Take each row of dots whole. There are many ways to split one: each four dots more took almost five times longer (#3926).
# AFTER-PY310: use possessive repeats, `\.{3,}+` instead of `\.{3,}(?!\.)`, the same for `・` and `。` (3.11)
_PAUSE_BODY = lazy_compile(
    r"(?P<bare>(?=[\s.…⋯‥]*(?:[…⋯‥]|\.\s*\.))[\s.…⋯‥]+|\s*(?:・{2,}|。{2,})\s*)|"
    r"\s*(?:[—–―-]\s*|[?!？！]{1,2})?(?:[…⋯‥]|\.{3,}(?!\.)|・{2,}(?!・)|。{2,}(?!。))+(?:[?!？！]{1,2}|[—–―-])?\s*")
# These marks and a dash or bracket can introduce a continued utterance.
_AUTO_HINT_PHRASE_LEAD_MARKS = ",;:，；："
# #2928: a comma right before the quote, and a comma or a full stop in it, leave a guess to the model.
_AUTO_HINT_LEAD_COMMAS = ",，"
_AUTO_HINT_SOFT_MARKS = lazy_compile(rf"[,，、。]|{_FULL_STOP}|\.(?=\d)")
# The marks that close a quote in one language or another.
_AUTO_HINT_CLOSERS = "”\"’'»」』“‘«›‹"
# `“You said,” he went on, “that …”`: the comma beside the mark before shows that this quote goes on with its sentence.
# The comma can stand behind the mark too (`»Ja«, sagte sie, »das ist er.«`).
_AUTO_HINT_INTERRUPTED = lazy_compile(
    rf"(?:[,，][{_AUTO_HINT_CLOSERS}]|[{_AUTO_HINT_CLOSERS}][,，])"
    r"(?:[^“”\"„«»‘’'「」『』.!?…。！？]|(?<=\w)['’])*[,，]\s*$")
# A name right after one of these verbs may be what was said ("he went 'Mister Grey'").
# A reporting lead needs a subject and the past tense, but a name after any
# tense of an utterance verb stays bound, so those forms are added here.
_AUTO_HINT_ANY_SPEECH_VERB = lazy_compile(
    rf"\b(?:{_AUTO_SPEECH_VERB}|says|say|saying|mumbled|mumbles|mutters|whispers|shouts|"
    r"cries|called|calls|replies|answers|asks|murmurs|screamed|screams|uttered|utters|groaned|sighed|gasped|"
    r"added|repeated|went)\b", re.IGNORECASE)
_AUTO_HINT_SPEECH_VERB = lazy_compile(rf"{_AUTO_HINT_ANY_SPEECH_VERB.pattern}[ \t]*(?:[,:][ \t]*)?$", re.IGNORECASE)
# The same evidence in other languages, before the quote or behind it (`Elle dit, « … »`, `„…“, sagte er`, `她说，“…”`).
# A word too many here only keeps the older reading. `fit` is an English word too.
_AUTO_HINT_FOREIGN_SPEECH_VERB = lazy_compile(
    rf"\b(?:{'|'.join(form for form in _DASH_TAG_FORMS if form not in _DASH_ENGLISH_FORMS and form != 'fit')}"
    r"|sagt|sagen|sprach|sprachen|schrie|schrien|versetzte|bemerkte|wiederholte|dachte|zei|zeiden|vroeg|riep|antwoordde)\b"
    r"|[说說道问問答喊叫嚷曰]|言[っいう]|話し|尋ね|聞い|呟|囁|말하|말했|말한|물었|묻|대답|외쳤|외치|소리쳤|소리치|속삭|중얼", re.IGNORECASE)
# Without a comma only a verb right before the quote counts, as in English.
_AUTO_HINT_FOREIGN_SPEECH_LEAD = lazy_compile(rf"(?:{_AUTO_HINT_FOREIGN_SPEECH_VERB.pattern})\w*[\s,，、]*$", re.IGNORECASE)
_AUTO_HINT_INITIAL = lazy_compile(r"\b([A-Z])\.(?=\s+[A-Z])")  # `replied M. Morrel, “…”`
_AUTO_HINT_TAIL_CLAUSE = lazy_compile(r"(?:[^.!?…。！？\n]|\n(?!\s*\n)){0,40}")


def _is_auto_quote_hint(text, start, end, *, soft_marks=True):
    """Can the model choose the role of this otherwise undecided mention?

    Without `soft_marks`, a comma or a full stop still binds, as before #2928.
    """
    line_end = text.find("\n", end + 1)
    before = text[text.rfind("\n", 0, start) + 1:start]
    after = text[end + 1:len(text) if line_end < 0 else line_end]
    body = text[start + 1:end].strip()
    if _AUTO_ELLIPSIS_BODY.fullmatch(body):
        return False
    if _AUTO_WRITTEN_LEAD.search(before[-_AUTO_SENTENCE_REACH:]):
        return True
    if (_AUTO_HINT_LETTER.fullmatch(body) and (before.strip() or after.strip())
            and not _AUTO_HINT_DASH_AFTER.match(after)):
        return True
    lead = before.rstrip()
    if not lead or lead[-1] in _AUTO_HINT_SENTENCE_END:
        return False
    # Keep clause endings, interruptions and continuations after a tag
    # bound. A bare word retains its existing exception after a speech verb.
    # A byte order mark or an emphasis mark alone ("*“Run.”*") is no lead.
    words = _AUTO_HINT_SOFT_MARKS.sub("", body) if soft_marks and any(map(str.isalnum, lead)) else body
    if not words or _AUTO_CLAUSE_SHAPED_BODY.search(words) or any(c in words for c in ".；：「」『』~*"):
        return False
    if words == body and len(body.split()) == 1 and "-" not in body:
        return True
    if words != body and lead[-1] in _AUTO_HINT_CLOSERS and not lead[-2:-1].isalnum():
        # Behind another quote a speech answers it, as behind the marks of `_AUTO_HINT_SENTENCE_END` (`»Zu?« »Ja, fest.«`).
        return False
    has_comma = soft_marks and lead[-1] in _AUTO_HINT_LEAD_COMMAS
    if has_comma or words != body:
        # Only #2928 opens these. A speech verb anywhere in the sentence before the comma ("She said to him, “…”",
        # "“…,” said Mr. Hale, “…”") still shows a speech. A line break can stand in the sentence.
        sentence = _AUTO_HINT_INITIAL.sub(r"\1", text[max(0, start - _AUTO_SENTENCE_REACH):start])
        sentence = _AUTO_SENTENCE_BREAK.split(_mask_auto_abbreviation_dots(sentence))[-1]
        if (has_comma and (_AUTO_HINT_ANY_SPEECH_VERB.search(sentence) or _AUTO_HINT_INTERRUPTED.search(sentence)
                           or _AUTO_HINT_LATER_SPEECH_VERB.search(sentence) or _AUTO_HINT_FOREIGN_SPEECH_VERB.search(sentence))
                or _AUTO_HINT_FOREIGN_SPEECH_LEAD.search(sentence)
                or _AUTO_HINT_FOREIGN_SPEECH_VERB.search(_AUTO_HINT_TAIL_CLAUSE.match(text, end + 1)[0])):
            return False
    return (has_comma or lead[-1] not in _AUTO_HINT_PHRASE_LEAD_MARKS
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
    soft_marks = bool(analysis.get("later_quote_reading"))
    hints = {(start, end) for start, end, _ in analysis.get("auto_quote_defaults", ())
             if _is_auto_quote_hint(text, start, end, soft_marks=soft_marks)}
    if not hints:
        return spans
    return [(start, end, None if (start, end) in hints else role) for start, end, role in spans]


def _merge_dash_speeches(text, spans, speeches):
    """-> the quote spans and the dash turns in source order, with one span for each stretch.

    A single-quoted span can lie inside a dash turn. The turn holds the whole
    speech, unless that quotation is all that it says (`—‘Go home.’`).
    """
    merged = []
    span_index = 0
    span_count = len(spans)
    for start, end, role in speeches:
        is_dash = isinstance(role, DashSpeech)
        body_start = role.body_start if is_dash else start + 1
        stop = end + 1 if is_dash else end
        while span_index < span_count and spans[span_index][0] < start:
            merged.append(spans[span_index])
            span_index += 1
        first = span_index
        new_end = end
        while span_index < span_count and spans[span_index][0] < stop:
            if spans[span_index][1] > new_end:
                new_end = spans[span_index][1]
                stop = new_end + 1 if is_dash else new_end
            span_index += 1
        if (span_index == first + 1 and spans[first][1] <= new_end
                and not re.search(r"\w", text[body_start:spans[first][0]] + text[spans[first][1] + 1:stop])):
            merged.append(spans[first])
        else:
            merged.append((start, new_end, role))
    merged.extend(spans[span_index:])
    return merged


def _merge_reply_ranges(spans, ranges):
    """-> the spans in source order, with one `ReplyRange` instead of the spans inside each range."""
    merged = []
    span_index = 0
    span_count = len(spans)
    for start, stop, speech_first in sorted(ranges):
        if stop <= start:
            continue
        while span_index < span_count and spans[span_index][1] < start:
            merged.append(spans[span_index])
            span_index += 1
        if merged and merged[-1][1] >= start:
            if isinstance(merged[-1][2], ReplyRange) and stop - 1 > merged[-1][1]:
                new_stop = stop
                while span_index < span_count and spans[span_index][0] < new_stop:
                    new_stop = max(new_stop, spans[span_index][1] + 1)
                    span_index += 1
                merged[-1] = (merged[-1][0], new_stop - 1, merged[-1][2])
            continue  # An enclosing quotation or reply range has one role.
        if span_index < span_count and spans[span_index][0] < start:
            merged.append(spans[span_index])
            span_index += 1
            continue
        new_stop = stop
        while span_index < span_count and spans[span_index][0] < new_stop:
            new_stop = max(new_stop, spans[span_index][1] + 1)
            span_index += 1
        merged.append((start, new_stop - 1, ReplyRange(speech_first)))
    merged.extend(spans[span_index:])
    return merged


def _get_auto_quote_gate_spans(text, analysis, auto_quote_roles):
    """-> Step 1 spans and the speech guesses freed only by this gate (#3214).

    The reply decides guesses except a character's pause (#2791, #3292).
    Rule decisions and older plans retain their roles. Track which
    spans changed so saved SYSTEM rows keep the original hint policy.
    Where only a hint of #2928 sends the chunk to the model, and in an
    American copy, the marks still settle its other speeches.
    """
    spans = get_auto_quote_reply_spans(text, analysis, auto_quote_roles)
    if spans and analysis.get("dash_speeches"):
        # The positional walk calls every gap narration. A separate title
        # on another line must not put an entire dash turn in such a gap.
        spans = _merge_dash_speeches(text, spans, analysis["dash_speeches"])
    if spans and auto_quote_roles is True and analysis.get("reply_ranges"):
        # The marks around these ranges still have their roles.
        spans = _merge_reply_ranges(spans, analysis["reply_ranges"])
    if auto_quote_roles is not True or not spans or not analysis.get("auto_quote_defaults"):
        return spans, ()
    # A hint after a cut does not free another, ordinary speech next to it.
    marks_agree = (analysis.get("auto_quote_marks_agree") or analysis.get("chunk_quote_context", {}).get("is_copy")
                   or "post_carry_start" in analysis)
    defaults = {(start, end) for start, end, role in analysis["auto_quote_defaults"]
                if not (marks_agree and role == "SPOKEN") and not _AUTO_ELLIPSIS_BODY.fullmatch(text, start + 1, end)}
    freed = {(start, end) for start, end, role in spans if role == "SPOKEN" and (start, end) in defaults}
    return [(start, end, None if (start, end) in defaults and not isinstance(role, (ReplyRange, DashSpeech)) else role)
            for start, end, role in spans], freed


def matches_auto_quote_roles(source, entries, spans, continuations=()):
    """Allow paired delimiters on mentions and one model-selected role per unresolved span."""
    return isinstance(entries, list) and _get_auto_quote_rows_end(
        source, entries, spans, 0, continuations) == len(entries)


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


def _get_undecided_nested_openers(text, adopted):
    """-> the openers of the `adopted` speeches behind a comma, dash or bracket, which can introduce a quotation in prose (#2861)."""
    undecided = set()
    for opener, start, end, closer in adopted:
        lead = text[max(0, opener - _AUTO_CONTEXT):opener].rstrip()
        if (lead.endswith((",", "—", "–", "--", "(", "[", "{"))
                and not _is_paragraph_continuation_opener(text, opener)
                and not _AUTO_REPORTED_LEAD.search(lead)
                and not _AUTO_SPEECH_TAIL.match(text[closer + 1:closer + 1 + _AUTO_CONTEXT])
                and _ends_on_speech_punctuation(text, start, end)):
            undecided.add(opener)
    return undecided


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
_DESTINATION_PREPOSITION = r"(?:across|along|by|into|over|past|through|to|towards?)"


_DESTINATION_TAIL = lazy_compile(
    rf"\b{_DESTINATION_PREPOSITION}\s+(?:(the|an?)\s+)?([A-Za-z]+)\.$")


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


# Latin text never uses these, so they end a row between two Latin names too.
_CJK_ONLY_STOPS = frozenset("。！？，；：、")
_CJK_SPLIT_PUNCT = _CJK_ONLY_STOPS | frozenset("…—–―")
_CJK_ROW_STOPS = _CJK_SPLIT_PUNCT | frozenset(".!?")
_CJK_ATTACHED_CLOSE = frozenset(_SENTENCE_CLOSERS + "＂】〕〉》］｝〗〙〛›")


def _is_cjk_row_boundary(text, end):
    """An unspaced row can end after punctuation and its closing marks (#3049)."""
    if not 0 < end < len(text) or text[end] in _CJK_ATTACHED_CLOSE or text[end] in _CJK_ROW_STOPS:
        return False
    stop = end
    while stop and text[stop - 1] in _CJK_ATTACHED_CLOSE:
        stop -= 1
    if not stop or text[stop - 1] not in _CJK_ROW_STOPS:
        return False
    # Keep a punctuation run together. Dr.Smith stays intact even in a Chinese sentence.
    while stop and text[stop - 1] in _CJK_ROW_STOPS:
        if text[stop - 1] in _CJK_ONLY_STOPS:
            return True
        stop -= 1
    return any(text[index].isalpha()
               and (_CJK_OR_HANGUL_FOLLOW.match(text, index) or text[index] == "々")
               for index in (stop - 1, end) if index >= 0)


def _is_mid_sentence(text, at):
    """True when a sentence of the narration leads into the mark at `at`. What it encloses can be a term or a title."""
    before = text[max(at - 40, 0):at].rstrip(" \t\u00a0\u202f")
    before = before[:-1] if before.endswith("\n") else before  # A line can end in a sentence, a paragraph can not.
    return before != "" and not before[-1].isspace() and (before[-1] not in _SENTENCE_END or before.endswith(("...", "…")))


def _fold_segment_text(text):
    text = unicodedata.normalize("NFC", remove_silent_word_characters(text))
    return text.translate(_APOSTROPHE_FOLD).replace("…", "...")
_DISPLAYED_OBJECT = lazy_compile(
    rf"(?P<open>['‘])(?P<speech>[^\s'‘’\"“”«»「」『』.,;:!?…]+,?)(?P<close>['’]) "
    rf"(?P<report>(?P<head>[^,\r\n]{{1,60}}?) (?i:{_REPORTING_VERBS}), "
    r"(?P<action>holding(?: up)?) "
    r"(?P<object_open>['‘])(?P<object_body>[^'‘’\r\n]{2,80})(?P<object_close>['’])"
    r" to (?P<target>[^.\r\n]{2,120})\."
    r"(?P<trailing>(?:[ \t][^\r\n\u2028\u2029]+)?))")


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


_DISPLAY_TITLE = lazy_compile(r'(?P<open>["“])(?P<body>[^"“”\r\n]{1,120})(?P<close>["”])')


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
    # _match_displayed_object supplies the protected spans in source order.
    protected = iter(protected_report)
    span = next(protected, None)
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
            if end < len(source) and not source[end].isspace() and not _is_cjk_row_boundary(source, end):
                return False
            if region_index == 1:
                while span and span[1] <= end:
                    span = next(protected, None)
                if span and span[0] < end:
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
