"""Game and system-message quote analysis helpers."""

import itertools
import math
import re
import unicodedata
from typing import NamedTuple, cast
from collections.abc import Iterator, Sequence
from dataclasses import replace
from sieg_chunk_analysis import ChunkAnalysis, as_chunk_analysis
from lazy_regex import lazy_compile
from recall_core import tokens
from quotation_style import (
    _CJK,
    _MARKS,
    BookMarks,
    Doubt,
    get_book_style,
    get_plain_copy,
    _get_reply_reading_with_breaks,
    has_style_opener,
    is_apostrophe_style,
)
from silent_word_characters import (
    remove_silent_word_characters,
    remove_silent_word_characters_with_offsets,
)
from chunk_quality import is_segment_near_miss
from source_normalization import iter_source_paragraph_ranges
from bracket_roles import is_model_system_row
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    PAIRED as _PAIRED,
    _PAIRED_MARK_RE,
    has_strong_dash_line,
    is_inch_mark as _is_inch_mark,
    is_measurement_continuation as _is_measurement_continuation,
    is_number_char as _is_number_char,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_speech_opener_shaped as _is_straight_opener_shaped,
    iter_dash_lines as _iter_dash_lines,
    split_dash_line as _split_dash_line,
)

from lucy_inch_marks import _MEASURE_UNITS
from lucy_quote_marks import _closer_marks
from lucy_quote_shapes import _is_closer_shaped
from roxy_quote_vocabulary import (
    QUOTE_MARKS,
    STEP1_QUOTE_MARK_RESOLUTIONS,
    _AUTO_WORDS,
    _CHUNK_EDGE,
    _CJK_LETTER,
    _CURLY_AND_JAPANESE_CLOSE,
    _DEFER_UNMARKED_QUOTE_PARAGRAPHS,
    _LEADING_PAUSE_HALF,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _QUOTED_CLAUSE_END,
    _SCENE_BREAK_RE,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SINGLE_QUOTE_MARKS,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
    _SYSTEM_WORDS,
    _TRAILING_PAUSE_HALF,
)
from roxy_quote_marks import _is_single_quote_opener, _iter_single_quote_paragraph_ends
from lara_single_quote_marks import OpenSpeech
from lara_single_turns import _is_speech_running_into
from roxy_auto_quote_roles import classify_lexical_quote_regions
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from lara_dash_credits import (
    _CREDIT_AUTHOR_LEAD,
    _CREDIT_LEAD,
    _get_masked_inner_quotes,
    _has_clause_word,
    _is_credit_line,
    _is_credit_part,
    _is_wrapped_narration_dash,
)
from lara_quoted_labels import (
    _CJK_TOUCHES_QUOTE,
    _CJK_TOUCHES_WORD,
    _is_mostly_cjk_letters,
    _text_outside_nested_quotes,
)
from roxy_single_quote_spans import (
    LEGACY_AUTO_QUOTE_ROLES,
    _AUTO_HINT_SPEECH_VERB,
    _follows_sentence_end,
    _get_chunk_turns,
    _get_double_quoted_ranges,
    _get_open_speech_roles,
    _get_outer_quote_intervals,
    _get_pause_across_cut,
    _get_same_mark_terms_end,
    _get_single_speeches,
    _get_single_turns,
    _get_straight_term_close,
    _get_system_pieces,
    _has_certain_double_end,
    _is_format_piece,
    _is_mid_sentence,
    _is_outer_system_quote,
    _is_paragraph_continuation_opener,
    _is_pause_leading_into_turn,
    _is_quote_reopener,
    _is_straight_utterance,
    _paired_quote_intervals,
    _scan_single_quoted_speech_spans,
    find_speech_closer,
    get_auto_quote_reply_spans,
    get_copy_apostrophes,
    get_range_reach,
    get_single_quoted_speech_spans,
    get_unambiguous_single_quoted_speech_spans,
    matches_auto_quote_roles,
)
from roxy_quote_vocabulary import (
    BEFORE_SETTLED_MARKS,
    normalize_iter_reading_policy,
)
from roxy_quote_regions import (
    BEFORE_DAMAGED_MARKS,
    BEFORE_LABEL_DOUBTS,
    BEFORE_LATER_MARKS,
    _analyze_quote_remainder,
    _crosses_joined_speech,
    _get_joined_paragraphs,
    _get_joined_speech_breaks,
    _get_line_layout,
    _get_text_without_marks,
    _is_enclosing_cut_speech,
    analyze_outer_quote_regions,
    get_joined_single_quote_paragraphs,
)



def _get_carried_paragraph_reading(text, analysis, *, model_system=False):
    """Read a possible new speech at local depth for the reply gate only."""
    analysis = as_chunk_analysis(analysis)
    # The rest of a chunk has the same speeches as the chunk (#3191).
    options = dict(auto_quote_roles=False, joins_paragraphs="before_paragraph_join" not in analysis.chunk_quote_context)
    if analysis.carried_speech_restart:
        mark, keep = analysis.carried_speech_restart
        # A run on an older Auto policy, and a saved row, keep the reading that they had.
        local = (_analyze_quote_remainder(text, mark, analysis, bool(analysis.later_quote_reading))
                 if analysis.reads_post_carry else analyze_outer_quote_regions(text[mark:], **options))
        local_pairs = [(mark + a, mark + b, tuple(mark + c for c in conts))
                       for a, b, conts in local.outer_quote_pairs]
        local_closers = [mark + c for c in local.outer_quote_closers]
        if mark == 0:
            # The new pair settled the direction for the whole chunk.
            return replace(analysis, regions=local.regions,
                    unverified_carried_ranges=local.unverified_carried_ranges,
                    auto_quote_unpaired_ranges=[],
                    outer_quote_pairs=local_pairs, outer_quote_closers=local_closers)
        # Auto may have treated the new closer as an unmatched opener.
        # Only stretches before this turn belong to the earlier reading.
        earlier = [(start, min(end, mark)) for start, end in analysis.auto_quote_unpaired_ranges
                   if start < mark]
        earlier_pairs = [p for p in analysis.outer_quote_pairs if p[1] < mark]
        earlier_closers = [c for c in analysis.outer_quote_closers if c < mark]
        if model_system:
            # A SYSTEM notice can follow a settled restart. Only the local
            # reading can vouch for uncertainty beyond that restart.
            ranges = [(a, min(b, mark)) for a, b in analysis.unverified_carried_ranges if a < mark]
            ranges.extend((mark + a, mark + b) for a, b in local.unverified_carried_ranges)
            analysis = replace(analysis, unverified_carried_ranges=ranges)
        return replace(analysis, regions=[*analysis.regions[:keep], *local.regions],
                auto_quote_unpaired_ranges=earlier,
                outer_quote_pairs=earlier_pairs + local_pairs,
                outer_quote_closers=earlier_closers + local_closers)
    ranges = analysis.unverified_carried_ranges
    if not ranges or ranges[0][0] != 0:
        return analysis
    mark = ranges[0][1]
    # A cut can leave just the closing mark before a reporting clause.
    # The mark itself is uncertain, but the tag is outside the speech.
    opener = analysis.initial_outer_opener
    if (opener, text[:1]) in _PAIRED and len(text) > 1:
        if text[1].isspace() or text[1] in ",;:，、":
            local = analyze_outer_quote_regions(text[1:], **options)
            regions = local.regions or [{"type": "NARRATOR", "text": text[1:].strip()}]
            return replace(analysis, regions=regions, unverified_carried_ranges=[(0, 1), *ranges[1:]])
        if opener == "«" and mark == 1 and len(text) > 2:
            # A paragraph-initial » can mark continued speech. The next »
            # still separates the reporting clause from the doubtful words.
            local = analyze_outer_quote_regions(opener + text[1:], **options)
            return replace(analysis, regions=local.regions)
    if mark >= len(text) or text[mark] not in _SELF_PAIRED:
        return analysis
    # The readings below do not know that a second straight closer starts no speech (#4597).
    text = _get_text_without_marks(text, [at for at in analysis.doubled_quote_closers if text[at] in _SELF_PAIRED])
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
        if not terms_end and any(start == mark for start, _ in analysis.inner_quote_terms):
            # The pair looks like speech, but a later closer without an opener ends the speech around it (#3199).
            return analysis
        if ((_follows_sentence_end(text, 0, mark) and not terms_end)
                or _is_straight_utterance(text, close, end)):
            local = analyze_outer_quote_regions(text, **options)
            return replace(analysis, regions=local.regions)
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
                local = analyze_outer_quote_regions(text[terms_end:], initial_depth=1, **options)
                analysis = replace(analysis, regions=local.regions)
    if not terms_end and stop < end and _is_straight_opener_shaped(text, stop) and text[stop] in QUOTE_MARKS:
        # A second pair starts a new speech only without a separate outer closer.
        local = analyze_outer_quote_regions(text, **options)
        analysis = replace(analysis, regions=local.regions)
    return replace(analysis, unverified_carried_ranges=[(0, stop), *ranges[1:]])


_TYPED_APOSTROPHE = lazy_compile(r"[^']?(?:[^\W_]|(?<=\w)[_*]|\.)'[^\W\d_]")  # `boy's`, `_Tern_'s`, `Co.'s`


_COPY_OUTER_MARK = lazy_compile("[“”]")


def _read_single_marks(text, is_cut, next_head, *, joins_paragraphs=True):
    """-> the `BookMarks` of a chunk whose outer marks are `‘…’` or `'…'`."""
    scanned = _scan_single_quoted_speech_spans(
        text, joins_paragraphs=joins_paragraphs, follows_pair=joins_paragraphs)[0]
    found = {span[0]: span[3] for span in scanned}
    closed, speeches, open_ranges = _get_single_speeches(
        text, _get_single_turns([text], complete=not is_cut, scanned=found), is_cut, next_head)
    joined = _get_joined_paragraphs(text, scanned) if joins_paragraphs else {}
    joined_breaks = []
    if joined:
        for opener, parts in joined.items():
            closed[opener] = found[opener]
            joined_breaks.extend(end for _, end in parts[:-1])
        open_ranges = [item for item in open_ranges if item[0] not in joined]
        speeches = [item for item in speeches if item[0] not in joined]
    copy, inside = list(text), []
    for start, end in closed.items():
        copy[start], copy[end] = "“", "”"
        inside.append((start, end))
    for start, end, reopened in speeches:
        for at in (start, *reopened):
            copy[at] = "“"
        if end < len(text) and text[end] in _SINGLE_QUOTE_MARKS and end in closed.values():
            copy[end] = "”"
        inside.append((start, end))
    spans = [(start, start + 1, end, end) for start, end in closed.items()]
    doubts = []
    if not closed and not open_ranges and len(speeches) == 1:
        (start, end, reopened), = speeches
        if end >= len(text) and not reopened and not _is_paragraph_continuation_opener(text, start):
            # Behind narration, the only quotation, cut by the chunk edge, can be a passage that the narrator quotes.
            doubts.append(Doubt(start, end, (), True, False, True, ()))
    # The saved rows of a book are read in its copy, so the copy cannot change (#3245).
    for start, stop, role in _get_open_speech_roles(text, open_ranges, spans, next_head, before_paragraph_join=True):
        copy[start] = "“"
        if role.ends and not role.runs_on:
            copy[role.ends[-1]] = "”"
        inside.append((start, stop))
        doubts.append(Doubt(start, stop, role.ends, role.runs_on, role.is_lost, role.may_narrate or _is_mid_sentence(text, start),
                            tuple((first, last) for first, last, _ in role.inner)))
    get_reach, is_open = get_range_reach(inside), False
    for at, mark in enumerate(text):
        if mark in "“”„\"" and at < get_reach(at):
            copy[at] = "’" if mark == "”" or mark == '"' and is_open else "‘"
            is_open = copy[at] == "‘"
        elif copy[at] == "'" and _TYPED_APOSTROPHE.match(text, max(at - 2, 0)):
            copy[at] = "’"  # Inside a word it opens nothing.
    for at in get_copy_apostrophes("".join(copy)):
        copy[at] = "’"
    return BookMarks(text, "".join(copy), tuple(doubts), text, tuple(sorted(joined_breaks)))


_TURNED_APOSTROPHE = lazy_compile(r"‘(?=em\b)")  # Word processors turn the first mark of `’em` over.
_CARRIED_LEAD = "So, "  # What stands for the start of a speech that a chunk before left open.


def _is_left_open(text):
    """True when a double-quoted speech in the last paragraph of `text` has no closer, so it can go on in the next chunk."""
    unclosed = _get_double_quoted_ranges(text)[1]
    return bool(unclosed) and next(_iter_single_quote_paragraph_ends(text, unclosed[-1][0], len(text.rstrip())), None) is None


def _is_new_speech_first(copy):
    """True when the first outer mark of a chunk opens a speech, so the speech of the chunk before is over.

    A later paragraph that starts with an opener can also be a part of the speech that was open.
    """
    first = _COPY_OUTER_MARK.search(copy)
    return first is not None and first.group() == "“" and (
        not first.start() or not _is_paragraph_continuation_opener(copy, first.start()))


def _get_chunk_marks(chunk, style, is_open, is_cut, next_head, before="", *, joins_paragraphs=True):
    """-> the `BookMarks` of a chunk whose outer marks are `style`. With `is_open` it starts inside a speech."""
    # A line of a Japanese book can have more English letters than its own. An English line has almost none of the others.
    if not is_apostrophe_style(style) or 5 * len(_CJK_LETTER.findall(chunk)) > sum(map(str.isalnum, chunk)):
        return BookMarks(chunk, get_plain_copy(chunk, style, is_open, before.rstrip()[-1:].isalnum()))
    if is_open and not chunk.startswith(style[0]):
        # The speech ends in this chunk when a certain closer is the first mark (#3197). Without any mark of the book the
        # speech goes on, and what it cites keeps its inner marks.
        lead = style[0] + _CARRIED_LEAD
        whole = _get_chunk_marks(lead + chunk, style, False, is_cut, next_head, joins_paragraphs=joins_paragraphs)
        first = _COPY_OUTER_MARK.search(whole.copy, len(lead))
        if ((not first or first.group() == "”") and not any(doubt.start == 0 for doubt in whole.doubts)
                and not has_style_opener(_TURNED_APOSTROPHE.sub(
                    "’", whole.text[len(lead):first.start() if first else None]), style, counts_elisions=False)):
            return whole.get_part(len(lead), len(whole.text))
    if style == "’’":
        text = chunk.replace("’", "'")
    else:
        text = chunk if style[0] in _SINGLE_QUOTE_OPEN_CLOSE else chunk.replace(style[0], "‘")
    found = _read_single_marks(text, is_cut, next_head, joins_paragraphs=joins_paragraphs)
    copy = "".join(old if old == "’" and mark == new else mark for mark, new, old in zip(found.copy, text, chunk, strict=True))
    last = len(chunk.rstrip()) - 1
    if (is_cut and chunk[last] == style[0] and chunk[last - 1:last].isspace() and not _is_left_open(copy[:last])
            and not any(doubt.stop > last for doubt in found.doubts)):
        copy = copy[:last] + "“" + copy[last + 1:]  # Behind a space, a mark can only open the speech of the next chunk.
    return found._replace(text=chunk, copy=copy)


def get_book_marks(chunks, style, is_cut=False, *, joins_paragraphs=True):
    """-> the `BookMarks` of each chunk of a book in `style`, or None for a chunk that has other marks."""
    result, is_open = [], False
    for index, chunk in enumerate(chunks):
        found = _get_chunk_marks(
            chunk, style, is_open, is_cut or index + 1 < len(chunks), "".join(chunks[index + 1:index + 2]),
            chunks[index - 1] if index else "", joins_paragraphs=joins_paragraphs) if is_open or has_style_opener(chunk, style) else None
        # A long speech can fill a whole chunk, and then the chunk has none of its marks.
        is_open = found is not None and (
            _is_left_open(found.copy) or is_open and not _COPY_OUTER_MARK.search(found.copy) and "\n\n" not in found.copy)
        result.append(found)
    return result


# Any mark of a quotation style but the apostrophe inside a word. Chinese or Japanese text needs no space beside a mark.
# The planned cuts depend on these marks, so another list can move the cuts of a saved book.
_LOOSE_MARK = lazy_compile(rf"(?!(?<=\w)(?<!{_CJK.pattern})['’](?!{_CJK.pattern})\w)[{''.join(sorted(_MARKS))}]")


class AdmittedSpeechStart(str):
    """The first piece of a speech and the remaining pieces the planner proved belong to it.

    The worker and recovery both project records to strings. Only the planner
    has the source gaps. JSON keeps the original text and drops this evidence,
    so a saved reply cannot supply it.
    """

    following: tuple[str, ...] = ()
    before_label_doubts: bool = False


# The `marks` of a live reading. Each check of saved rows passes the `marks` of the run, which can be None.
_NEW_ROWS = object()


def iter_chunk_quote_analyses(chunks, *, auto_quote_roles=True, mixed_siblings=True, bracket_roles=None,
                              initial_depth=0, initial_outer_opener=None, initial_unverified=False, allow_open_end=False,
                              unverified_parent=False, previous_tail="", after_pause=False, earlier_reading=False,
                              style=None, marks=_NEW_ROWS, before_paragraph_join=False, before_label_doubts=False,
                              reading_policy=None) -> Iterator[ChunkAnalysis]:
    """Carry quote evidence across admitted cuts and adaptive splits.

    `style` is the quotation style of the book (`get_book_style`), or "" for a book without one and for a run that was saved
    without one. If it is None, the chunks are the book. A chunk that the reader reads through an American copy has that
    copy in `marks`.

    `initial_unverified` travels with the initial open speech until it closes.
    `unverified_parent` applies to every child of an unverified adaptive split.

    `after_pause` says that a pause cut by a chunk edge leads into the quotation that is open where the chunks start.
    Only such a single-quoted turn is searched across the chunks. Every other one is carried as it was before, also
    one that opens later in the chunk where the pause ends (#3368, #3803).

    `earlier_reading` can also name one of the two older readings of `analyze_outer_quote_regions`, or `BEFORE_SETTLED_MARKS`.
    `before_paragraph_join` gives the reading from before #3191, #3245 and #4525. Only a check of saved rows asks for it.
    No build had the rules since `BEFORE_SETTLED_MARKS` without those three, so this reading is without them too.
    `BEFORE_LABEL_DOUBTS` behind any of these names gives that reading with `before_label_doubts`. The cut planner asks for it
    separately, to keep the same request sizes and source cuts as older runs.
    `reading_policy` supplies an explicit immutable `QuoteReadingPolicy` without ambient state (#4785).
    """
    is_saved = marks is not _NEW_ROWS
    marks = cast(Sequence[BookMarks | None] | None, marks) if is_saved else None
    policy = normalize_iter_reading_policy(
        reading_policy=reading_policy,
        earlier_reading=earlier_reading,
        before_paragraph_join=before_paragraph_join,
        before_label_doubts=before_label_doubts,
    )
    earlier_reading = policy.earlier_reading
    before_paragraph_join = policy.before_paragraph_join
    before_label_doubts = policy.before_label_doubts
    before_post_carry = policy.before_post_carry
    before_asked_her = policy.before_asked_her
    is_unsettled = policy.before_settled_marks and not earlier_reading
    asked_reading, earlier_reading = not is_unsettled and earlier_reading, earlier_reading is True
    if auto_quote_roles is True and marks is None and not (earlier_reading or initial_depth or previous_tail):
        chunks = list(chunks)
        style = get_book_style("\n\n".join(chunks)) if style is None else style
        if style:
            marks = get_book_marks(
                chunks, style, allow_open_end,
                joins_paragraphs=not (before_paragraph_join or earlier_reading or before_post_carry or before_asked_her))
    if marks:
        chunks = [found.copy if found else chunk for chunk, found in zip(chunks, marks, strict=True)]
    html = None
    if bracket_roles and bracket_roles.get("angle", "narration") != "narration":
        from bracket_html import get_html_lines
        html = get_html_lines(chunks)
    depth = initial_depth
    outer_opener = initial_outer_opener
    unverified = initial_unverified
    offset = 0
    turns = None  # every single-quoted turn of the plan, searched once and only for a chunk that needs it
    doubles = None  # the same for its double-quoted speeches
    prev_depth, prev_opener, prev_turns = 0, None, ()
    carry_cut_roles = False
    unclosed = (initial_depth, initial_outer_opener), (-1, 0)  # what `_get_unclosed_reading` carries
    unsettled = None  # the same state for `BEFORE_SETTLED_MARKS`, where it differs: (depth, opener, unverified), unclosed
    older = None  # the same state before #3091 and #3200, where it differs from that one
    last = None  # what `BEFORE_DAMAGED_MARKS` carries, where it differs from that one
    speech_end = -1

    def get_carry(analysis):
        return analysis.final_depth, analysis.final_outer_opener, analysis.unverified_open_end

    def get_context_before(context, index, carry):
        """-> the context of a chunk in a reading that carried another state into it."""
        depth, opener, unverified = carry
        return {**context, "initial_depth": depth, "initial_outer_opener": opener,
                "unverified_continuation": unverified_parent or unverified,
                "straight_close_ahead": (opener in _SELF_PAIRED and opener in chunks[index]
                                         and _has_straight_closer_ahead(chunks, index + 1, opener))}

    for index, chunk in enumerate(chunks):
        before = chunks[index - 1] if index else previous_tail
        if (auto_quote_roles is True and isinstance(chunk, AdmittedSpeechStart)
                and (before_label_doubts or not chunk.before_label_doubts)
                and not depth and not unverified_parent
                and tuple(chunks[index + 1:index + 1 + len(chunk.following)]) == chunk.following):
            speech_end = index + len(chunk.following)
        chunk_marks = marks[index] if marks else None
        if depth and chunk_marks and _is_new_speech_first(chunk):
            depth, outer_opener, unverified = 0, None, False
        enclosing, chunk_turns, cut_prefix, closes_later = False, (), "", True
        if auto_quote_roles is True:
            if before and _LEADING_PAUSE_HALF.match(chunk) and _TRAILING_PAUSE_HALF.search(before):
                cut_prefix, cut_leading = _get_pause_across_cut(before, chunk)
            after_pause = bool(cut_prefix or after_pause and depth == 1 and outer_opener in _SINGLE_QUOTE_OPEN_CLOSE)
            if after_pause:
                if turns is None:
                    turns = _get_single_turns(
                        chunks, before=previous_tail, complete=not allow_open_end,
                        opener=initial_outer_opener if initial_depth == 1
                        and initial_outer_opener in _SINGLE_QUOTE_OPEN_CLOSE else None)
                chunk_turns = _get_chunk_turns(turns, offset, len(chunk))
            if cut_prefix:
                enclosing = _is_enclosing_cut_speech(before, cut_prefix, chunk_turns, prev_depth, prev_opener, prev_turns)
                after_pause = earlier_reading or _is_pause_leading_into_turn(chunk, cut_leading, chunk_turns)
            if (index + 1 < len(chunks) and (cut_prefix or carry_cut_roles)
                    and not any(last >= len(chunk) for _, _, last, _ in chunk_turns)):
                if doubles is None:
                    joined = _CHUNK_EDGE.join(chunks)
                    doubles = joined, *_get_double_quoted_ranges(joined)
                closes_later = _has_certain_double_end(doubles[0], offset + len(chunk), *doubles[1:])
        context = dict(initial_depth=depth, initial_outer_opener=outer_opener,
                       allow_open_end=allow_open_end or index + 1 < len(chunks),
                       unverified_continuation=unverified_parent or unverified, mixed_siblings=mixed_siblings,
                       previous_tail=before,
                       next_head=chunks[index + 1] if index + 1 < len(chunks) else "",
                       enclosing_speech=enclosing,
                       carried_cut_word_roles=carry_cut_roles, single_turns=chunk_turns,
                       closes_later=closes_later, earlier_reading=asked_reading, is_copy=bool(chunk_marks),
                       before_label_doubts=before_label_doubts,
                       straight_close_ahead=(outer_opener in _SELF_PAIRED and outer_opener in chunk
                                             and _has_straight_closer_ahead(chunks, index + 1, outer_opener)))
        if is_unsettled:
            context[BEFORE_SETTLED_MARKS] = True
        if before_paragraph_join:
            context["before_paragraph_join"] = True
        if before_post_carry:
            context["before_post_carry"] = True
        if before_asked_her:
            context["before_asked_her"] = True
        if chunk_marks and chunk_marks.joined_breaks:
            context["joined_breaks"] = chunk_marks.joined_breaks
        analysis = None
        if unverified_parent and not unverified and auto_quote_roles is True and not earlier_reading:
            # The model decides each part of a split chunk, but single-quoted speech still needs the check of every
            # word. The region gate reads a quotation in a speech without a closer as the speech (#3784).
            own = _analyze_chunk_quotes(chunk, {**context, "unverified_continuation": False}, auto_quote_roles,
                                        html[index] if html else None, bracket_roles)
            if own.auto_quote_spans and (own.single_speeches or own.open_single_ranges
                                                or own.adopted_single_quote_spans):
                analysis = replace(own, auto_quote_unverified=True, unverified_quote_split=True)
        analysis = analysis or _analyze_chunk_quotes(
            chunk, context, auto_quote_roles, html[index] if html else None, bracket_roles,
            index <= speech_end and depth == 1)
        if chunk_marks:
            analysis = replace(analysis, marks=chunk_marks)
            if chunk_marks.doubts:
                analysis = replace(analysis, auto_quote_unverified=True)
        unsettled_carry, unsettled_unclosed = unsettled or ((depth, outer_opener, unverified), unclosed)
        older_carry, older_unclosed = older or (unsettled_carry, unsettled_unclosed)
        differs, is_settled = _is_read_differently(analysis), analysis.reads_settled_marks
        if auto_quote_roles is False and not earlier_reading:
            regions = None
            if html is None:
                regions, part_differs, is_part_settled, *unclosed = _get_unclosed_reading(chunks, index, analysis, *unclosed)
                differs, is_settled = differs or part_differs, is_settled or is_part_settled
            analysis = analysis.with_unclosed(regions)
        unsettled_analysis = None
        if unsettled or is_settled:
            # Rows that were saved right before these rules, in this chunk and in those behind it.
            unsettled_analysis = _get_analysis_before(BEFORE_SETTLED_MARKS, chunk, replace(
                analysis, chunk_quote_context=get_context_before(context, index, unsettled_carry)), auto_quote_roles)
            differs = _is_read_differently(unsettled_analysis)
            if UNCLOSED_REGIONS_KEY in analysis:
                regions = None
                if html is None:
                    regions, part_differs, _, *unsettled_unclosed = _get_unclosed_reading(
                        chunks, index, unsettled_analysis, *unsettled_unclosed)
                    differs = differs or part_differs
                unsettled_analysis = unsettled_analysis.with_unclosed(regions)
                if regions and not analysis.unclosed_quote_regions:
                    # The check of a saved quotes chunk asks a reading from before #3244 only where this key has a split.
                    analysis = analysis.with_unclosed(_get_marks_rows(chunk, analysis))
            unsettled = get_carry(unsettled_analysis), unsettled_unclosed
            if unsettled == (get_carry(analysis), unclosed):
                unsettled = None
        last_analysis = None
        if auto_quote_roles is False and not asked_reading and (
                last or (unsettled_analysis or analysis).reads_damaged_marks):
            # A lexical run that asked about one chunk checks a save chunk by chunk, so each needs the last reading too.
            last_analysis = _analyze_chunk_quotes(
                chunk, {**get_context_before(context, index, last or unsettled_carry), "earlier_reading": BEFORE_DAMAGED_MARKS},
                False, html[index] if html else None, bracket_roles)
            last_analysis = last_analysis.with_unclosed(None)  # it asks what a lexical run asks
            analysis = replace(analysis, last_quote_analysis=last_analysis)
            last = get_carry(last_analysis) if get_carry(last_analysis) != get_carry(unsettled_analysis or analysis) else None
        if older or differs:
            # Rows that were saved before still have to match the reading that accepted them, also in the chunks behind.
            older_analysis = _get_analysis_before("before_post_carry", chunk, replace(
                analysis, chunk_quote_context=get_context_before(context, index, older_carry)), auto_quote_roles)
            if last_analysis:
                older_analysis = replace(older_analysis, last_quote_analysis=last_analysis)
            if UNCLOSED_REGIONS_KEY in analysis:
                regions = None
                if html is None:
                    regions, _, _, *older_unclosed = _get_unclosed_reading(chunks, index, older_analysis, *older_unclosed)
                    if nested := regions and older_analysis.unclosed_quote_regions:
                        older_analysis = replace(older_analysis, older_nested_regions=nested)  # what a run from before #3244 saved
                older_analysis = older_analysis.with_unclosed(regions or older_analysis.unclosed_quote_regions)
                if html is None:
                    older_analysis = _get_later_split(chunk, older_analysis)
            analysis = replace(analysis, older_quote_analysis=older_analysis)
            older = get_carry(older_analysis), older_unclosed
            if older == (unsettled or (get_carry(analysis), unclosed)):
                older = None
        if unsettled_analysis:
            # This is the whole analysis of the release right before these rules, with the older readings that it had.
            unsettled_analysis = replace(unsettled_analysis, older_quote_analysis=analysis.older_quote_analysis,
                                         last_quote_analysis=analysis.last_quote_analysis)
            analysis = replace(analysis, unsettled_quote_analysis=unsettled_analysis)
            if auto_quote_roles is False and (before := _get_pre_carry_analysis(chunk, unsettled_analysis, False)):
                analysis = replace(analysis, last_quote_analysis=before)  # The check of a lexical chunk has one more place for a reading.
            if auto_quote_roles is False:
                from roxy_checkpoint_prefix import _has_settled_single_quote_roles
                if _has_settled_single_quote_roles(analysis) and (
                        is_saved or not _has_settled_single_quote_roles(unsettled_analysis)):
                    # Where a tag settles a single-quoted speech, the check of saved LLM-only rows asks no older reading.
                    # So these roles have another name there. They also have it where no tag settled one before these
                    # rules, because a run that stopped then has to start again without that check.
                    analysis = replace(
                        analysis, settled_single_roles=analysis.single_quote_roles, single_quote_roles=(),
                        tagged_single_regions=analysis.regions if analysis.tagged_single_speech else analysis.tagged_single_regions,
                        tagged_single_speech=False, _explicit=analysis._explicit | {SETTLED_SINGLE_ROLES_KEY})
        if analysis.unverified_quote_split or analysis.auto_quote_unverified or analysis.repairs:
            speech_end = -1
        yield analysis
        prev_depth, prev_opener, prev_turns = depth, outer_opener, chunk_turns
        depth, outer_opener, unverified = get_carry(analysis)
        carry_cut_roles = bool(analysis.carry_cut_word_roles)
        offset += len(chunk) + 1


def iter_saved_quote_analyses(chunks, older_chunks, *, older_names=frozenset(), read_analyses=None, earlier_reading=False,
                              **options) -> Iterator[ChunkAnalysis]:
    """-> as `iter_chunk_quote_analyses`, with the reading from before #3191, #3245 and #4525 for the indexes in `older_chunks`,
    and with the speaker names from before #4693 and #4696 for those in `older_names`.

    The build that saved those chunks read the whole book that way, and a later build reads all of it anew. So each
    reading carries its own state from chunk to chunk. `read_analyses` can stand in for `iter_chunk_quote_analyses`.
    """
    read_analyses = read_analyses or iter_chunk_quote_analyses

    def read(is_older, has_older_names):
        reading = dict(earlier_reading=earlier_reading)
        if has_older_names:
            reading = (dict(earlier_reading=True, before_label_doubts=True) if earlier_reading is True
                       else dict(earlier_reading=(earlier_reading or "") + BEFORE_LABEL_DOUBTS))
        return read_analyses(chunks, before_paragraph_join=is_older, **reading, **options)

    builds = [(index in older_chunks, index in older_names) for index in range(len(chunks))]
    plans = {build: read(*build) for build in dict.fromkeys(builds)}
    if len(plans) <= 1:
        return next(iter(plans.values()), iter(()))
    return (dict(zip(plans, found, strict=True))[build] for build, found in zip(builds, zip(*plans.values(), strict=True), strict=True))


# The single-quoted roles of a reading that the check of saved LLM-only rows has to compare with `UNSETTLED_READING_KEY` too.
SETTLED_SINGLE_ROLES_KEY = "settled_single_roles"
# The split of a run without a model where a speech lost its closer, or None. Only a reading of #3244 or later has this key.
UNCLOSED_REGIONS_KEY = "unclosed_quote_regions"
# The options of `analyze_outer_quote_regions` for the readings from before `BEFORE_SETTLED_MARKS`. So each of them is without its rules too.
_OLDER_READINGS = ("earlier_reading", "before_post_carry", "before_asked_her", "before_paragraph_join")
_CJK_WORD = lazy_compile(rf"{_CJK_LETTER.pattern}+")
_CJK_SIGN = lazy_compile(r"[\u3000-\u3004\u3006-\u303f\uff01-\uff60]")  # their brackets, stops and full-width signs
_LATIN_WORD_BEFORE_QUOTE = lazy_compile(r"[^“‘«\"]*(?<![^\W_])[a-zß-öø-ÿ][^\W\d_]+ (?=[“‘«\"])")
_UTTERANCE_END = _SENTENCE_END | {","}
_SINGLE_MARK_AT_WORD_EDGE = lazy_compile(r"(?<![^\W_])[‘’']|[‘’'](?![^\W_])")
# In the Auto reading that judges the reply to a lexical question.
LEXICAL_QUESTION_KEY = "is_lexical_question"
# The reading `BEFORE_SETTLED_MARKS` of a chunk, where it can differ.
UNSETTLED_READING_KEY = "unsettled_quote_analysis"
# The reading of a chunk of a quotes or lexical run from right before #3194, #4413, #4597 and #4603, where it can differ.
LAST_READING_KEY = "last_quote_analysis"


def get_unasked_analysis(analysis):
    """-> the reading of a chunk of a quotes or lexical run from before #3244, so also from before #3091 and #3200."""
    analysis = as_chunk_analysis(analysis)
    before = analysis.older_quote_analysis or analysis.unsettled_quote_analysis or analysis
    # Only a quotes run reads this field, and it saved that split (#4608).
    return replace(before, unclosed_quote_regions=before.older_nested_regions or None, older_nested_regions=(),
                   _explicit=before._explicit - {UNCLOSED_REGIONS_KEY})


def _is_read_differently(analysis):
    """Can a saved row have another role, because a mark (#3091, #3200, #4603) or a tag beside a nested turn (#4536) reads anew?

    A speech over a blank line (#3191) does not count here. `iter_saved_quote_analyses` has its older reading.
    """
    return bool(analysis.reads_later_marks or analysis.reads_damaged_marks or analysis.closes_carried_speech
                or analysis.nested_single_quoted_speech and analysis.tagged_single_speech and analysis.reads_post_carry)


def _get_marks_rows(text, reading):
    """-> the rows that the marks give `text` in a run without a model."""
    return reading.region_rows() or [dict(row) for row in reading.tagged_single_regions] or [
        {"type": "SPOKEN" if reading.initial_depth else "NARRATOR", "text": text.strip()}]


def _get_unclosed_reading(chunks, index, analysis, carried, closer_at):
    """-> (regions, differs, is_settled, carried, closer_at): the split of a chunk where each speech that lost its closer
    ends at its paragraph (#3244).

    `regions` is None where the split of the marks stands. The analysis goes on with the open speech, because the cuts
    and the saved rows were made with it. `differs` says that a part of the split `_is_read_differently`, and `is_settled`
    that `BEFORE_SETTLED_MARKS` can read a paragraph otherwise. `carried` is the (depth, opener) that this reading takes
    into the chunk, and `closer_at` the (chunk, offset) of the mark that closes the open speech.

    It reads one paragraph at a time, so a chunk with many lost closers is not read again to its end for each of them.
    A reading holds the text around it, so only one is kept.
    """
    chunk, context, differs, settled = chunks[index], analysis.chunk_quote_context, False, []
    settled_lines = ((), ()) if is_before_settled_marks(analysis) else _get_settled_lines(chunk, False)
    copy = (_get_settled_text(chunk, *settled_lines) or (chunk,))[0]  # Here the marks of a credit close no speech.

    def read(start, stop, depth, opener, **options):
        opts = {
            **context, "initial_depth": depth, "initial_outer_opener": opener, "unverified_continuation": False,
            "previous_tail": chunk[:start] or context["previous_tail"], "next_head": chunk[stop:] or context["next_head"],
            "allow_open_end": stop < len(chunk) or context["allow_open_end"], "line_width": line_width,
            "settled_lines": [[(first - start, last - start) for first, last in ranges if start <= first and last <= stop]
                              for ranges in settled_lines], **options,
        }
        reading = _analyze_chunk_quotes(chunk[start:stop], opts, False, None, None)
        settled.append(reading.reads_settled_marks)
        return reading

    def get_regions(reading, start, stop, depth, opener):
        if reading.older_nested_regions:
            return [dict(row) for row in reading.older_nested_regions]
        if context.get("before_post_carry") and not reading.nested_single_quoted_speech:
            # #3244 came after #3215, so a run that ended the speech here also voiced the tagged turns of this part.
            # It came before #3091, so the marks of this part have the reading of that time.
            reading = read(start, stop, depth, opener, before_post_carry=False, earlier_reading=BEFORE_LATER_MARKS)
        return _get_marks_rows(chunk[start:stop], reading)

    def get_open_speech(reading):
        return (reading.final_depth, reading.final_outer_opener) if reading.final_depth else (0, None)

    agrees = carried == (analysis.initial_depth, analysis.initial_outer_opener)
    if agrees and not analysis.unverified_carried_ranges:
        return None, False, False, get_open_speech(analysis), closer_at
    line_width = context.get("line_width")
    if line_width is None:
        line_width = _get_line_layout(chunk)[1]
    regions, first, before = [], 0, carried  # `first` starts a part of the split, and the speech `before` runs into it
    for start, stop in iter_source_paragraph_ranges(chunk):
        reading = read(start, stop, *carried)
        if reading.unverified_carried_ranges and carried[1] in _PAIR_OPENERS and closer_at < (index, start):
            following = (copy[start:] if number == index else chunks[number] for number in range(index, len(chunks)))
            opened = (chunk[:start].strip() or context["previous_tail"]).rstrip(" \n_*")
            closer = find_speech_closer(following, carried[1], is_lead_in=opened.endswith((",", ":", "—", "–")))
            if closer is None:
                if first < start:
                    part = read(first, start, *before)
                    differs = differs or _is_read_differently(part)
                    regions += get_regions(part, first, start, *before)
                first, before = start, (0, None)
                carried, agrees = before, False
                reading = read(start, stop, *carried)
            else:
                closer_at = index + closer[0], closer[1] + (0 if closer[0] else start)
        carried = get_open_speech(reading)
        if not carried[0] or any(region["type"] != "SPOKEN" for region in (
                reading.older_nested_regions or reading.regions)):
            closer_at = -1, 0  # that speech is over
    if agrees:
        return None, False, any(settled), get_open_speech(analysis), closer_at
    reading = read(first, len(chunk), *before)
    regions += get_regions(reading, first, len(chunk), *before)
    return regions, differs or _is_read_differently(reading), any(settled), get_open_speech(reading), closer_at


def _get_later_split(chunk, older_analysis):
    """Let the check of one saved chunk also accept its split from between #3215 and #3091 (#4608).

    `older_analysis` is from before #3215. A book that stopped in between has rows that only this split explains. That
    check reads the roles of the first split whose words the rows have, so the words have to tell the two apart.
    """
    def get_words(regions):
        return [word for region in regions or () for word in region["text"].split()]

    split = _analyze_chunk_quotes(
        chunk, {**older_analysis.chunk_quote_context, "before_post_carry": False, "earlier_reading": BEFORE_LATER_MARKS},
        False, None, None).regions
    if split and get_words(split) not in (
            get_words(older_analysis.regions), get_words(older_analysis.unclosed_quote_regions)):
        return replace(older_analysis, older_quote_first_dash_regions=split)
    return older_analysis


def _has_straight_closer_ahead(chunks, start, opener):
    """Can the first marked chunk close the pause before a paragraph break?"""
    for index in range(start, len(chunks)):
        chunk = chunks[index]
        blank = _BLANK_LINE.search(chunk)
        end = blank.start() if blank else len(chunk)
        first = _PAIRED_MARK_RE.search(chunk, 0, end)
        if first:
            if first[0] != opener:
                return False
            if _get_straight_term_close(opener + chunk, 0, end + 1) is not None:
                return True
            if _is_straight_opener_shaped(chunk, first.start()):
                # A quoted term needs its own pair and a separate outer closer.
                inner = _get_same_mark_terms_end(chunk, first.start(), end, stop_at_speech=True)
                return inner is not None and _get_straight_term_close(chunk, inner - 1, end) is not None
            before = chunk[:first.start()].rstrip()
            following = _PAIRED_MARK_RE.search(chunk, first.end(), end)
            tail = chunk[first.end():following.start() if following else end].lstrip()
            # A padded opener after a reporting lead can start with words
            # that look like a tag when the rest of the speech is cut away.
            if (tail.rstrip()[-1:] not in _SENTENCE_END and before.endswith((",", ":"))
                    and _AUTO_HINT_SPEECH_VERB.search(before)):
                return False
            # A complete tag before a new turn settles the earlier end,
            # even when both turns share the same chunk.
            if ((first.start() or tail[:1].islower()) and _is_quote_reporting_tag(tail)
                    and (following is None or (
                        following[0] == opener and _is_straight_opener_shaped(chunk, following.start())
                        and _QUOTED_CLAUSE_END.search(tail)
                        and _get_straight_term_close(chunk, following.start(), end) is not None))):
                return True
            if following or blank or index + 1 < len(chunks):
                return False
            before = before or chunks[index - 1]
            return _QUOTED_CLAUSE_END.search(before) is not None
        if blank:
            break
    return False


def _analyze_chunk_quotes(chunk, context, auto_quote_roles, lines, bracket_roles, same_speech=False, *, settles_singles=True) -> ChunkAnalysis:
    """Apply the same admitted cut and markup rules before and after a model reply.

    `settles_singles` is for Auto only: the question of a lexical run has no `_get_settled_single_reading`, because the
    check of a saved lexical chunk has no place for the reading without it. A part or a copy of a chunk has the
    `settled_lines` of the chunk in its `context`, because only the whole chunk shows them.
    """
    context = dict(context)
    settled_lines = context.pop("settled_lines", None)
    # A saved row can have the reading without the rules since #3073, #4275, #4292 and #4605. Each older reading and each
    # older Auto policy is without them.
    is_older = context.pop(BEFORE_SETTLED_MARKS, False) or any(
        context.get(key) for key in _OLDER_READINGS)
    is_settling = not is_older and auto_quote_roles in (True, False)
    if context.get("previous_tail"):
        context["unmarked_start"] = bool(
            context["initial_depth"] and _DEFER_UNMARKED_QUOTE_PARAGRAPHS and not same_speech
            and not _is_quote_reopener(chunk.lstrip()[:1], context.get("initial_outer_opener"), QUOTE_MARKS))
    # Attribute delimiters are data. Preserve offsets and restore the
    # original spelling before any source, gate or checkpoint comparison.
    masked, restore = chunk, {}
    if lines and ('"' in chunk or "'" in chunk):
        from bracket_html import get_masked_attributes
        masked, restore = get_masked_attributes(chunk, lines)
    settled = _get_settled_text(
        masked, *(settled_lines or _get_settled_lines(masked, auto_quote_roles))) if is_settling else None
    if settled:
        masked, letters, credit_marks = settled
    analysis = analyze_outer_quote_regions(masked, auto_quote_roles=auto_quote_roles, **context)
    if is_settling:
        analysis = _get_mended_reading(masked, analysis, auto_quote_roles, context)
        if auto_quote_roles is True and settles_singles:
            analysis = _get_settled_single_reading(masked, analysis, context)
    if settled:
        analysis = as_chunk_analysis({
            key: value if key == "chunk_quote_context" else _restore_text(value, letters)
            for key, value in analysis.items()})
        if credit_marks:
            analysis = replace(analysis, dash_quote_marks=sorted({*analysis.dash_quote_marks, *credit_marks}))
        analysis = replace(analysis, reads_settled_marks=True)
    if is_older:
        analysis = replace(analysis, chunk_quote_context={**analysis.chunk_quote_context, BEFORE_SETTLED_MARKS: True})
    if lines is not None and "<" in chunk:
        analysis = replace(analysis, html_lines=lines)
    if lines:
        from bracket_roles import get_html_hint_lines
        if restore:
            analysis = replace(analysis, html_attributes=True)
            def restored(rows):
                return [{**r, "text": r["text"].translate(restore)} for r in rows]

            analysis = replace(analysis, regions=restored(analysis.regions))
            if analysis.checkpoint_regions:
                analysis = replace(analysis, checkpoint_regions=restored(analysis.checkpoint_regions))
        if not analysis.regions and not analysis.initial_depth and not analysis.final_depth:
            analysis = replace(analysis, regions=[{"type": "NARRATOR", "text": chunk.strip()}])
        analysis = replace(analysis, html_hints=get_html_hint_lines(chunk, analysis, bracket_roles))
        analysis = replace(analysis, html_roles=bracket_roles)
    return analysis


def _restore_text(value, letters):
    """-> `value`, a part of an analysis, with the signs of the source again in each text."""
    if isinstance(value, str):
        return value.translate(letters)
    if type(value) in (list, tuple):
        return type(value)(_restore_text(part, letters) for part in value)
    return {key: _restore_text(part, letters) for key, part in value.items()} if isinstance(value, dict) else value


def _get_western_line_names(chunk):
    """-> the (start, end) of each Chinese, Japanese or Korean word in a Western dash line that has few other words (#4292).

    The marks reader counts the words of both scripts, so it takes `— 渋谷 was “big.”` for a pause in Chinese or Japanese
    prose. A clause word, or a word right before the quotation, shows a Western sentence. In prose of those scripts the
    signs touch a foreign word or a quotation mark, they have stops of their own, or the lines around it have no other letters.
    """
    if not _CJK_LETTER.search(chunk):
        return []
    names, rest, done = [], [], 0
    for line in _iter_dash_lines(chunk):
        start, end = line.span(1)
        body = chunk[start:end]
        outside = _text_outside_nested_quotes(body)
        words = re.findall(r"[^\W\d_]+", _CJK_LETTER.sub(" ", outside))
        runs = _CJK_WORD.findall(outside)
        if (not runs or not words or len(runs) < len(words) and not _is_mostly_cjk_letters(outside)
                or _CJK_SIGN.search(body) or _CJK_TOUCHES_WORD.search(outside) or _CJK_TOUCHES_QUOTE.search(body)):
            continue
        lead = _LATIN_WORD_BEFORE_QUOTE.match(body)
        if _has_clause_word(" ".join(words)) or lead and not _CJK_LETTER.search(body, lead.end()):
            names += [(start + name.start(), start + name.end()) for name in _CJK_WORD.finditer(body)]
            rest.append(chunk[done:start])
            done = end
    return [] if _is_mostly_cjk_letters("".join((*rest, chunk[done:]))) else names


def _iter_unused_signs(text, first, last, is_kind=bool):
    """-> the signs of the range that `text` does not hold and that every normal form keeps."""
    used = set(text)
    return (sign for sign in map(chr, range(first, last)) if is_kind(sign) and sign not in used
            and unicodedata.normalize("NFKC", sign) == sign)


def _is_reporting_clause(tail):
    return _is_mixed_sibling_reporting_tag(tail) or _is_quote_reporting_tag(tail)


_UNIT_WORD = lazy_compile(r"\s+(?P<end>(?P<unit>[^\W\d_]+)[.,!?…]*)\s+")


class _DamagedSpeech(NamedTuple):
    """A speech in which a mark lost its partner (#3073): `text[opener + 1:closer]`, and the narration on both sides of it."""

    start: int  # of the words before it
    opener: int
    closer: int  # the place behind the unit of a measurement, if the speech lost its closer
    end: int  # of the words behind it
    inside: list  # its other marks, which are content
    inch: int | None  # the inch mark that else looks like the lost closer


def _get_damaged_speeches(text, start, end):
    """-> a `_DamagedSpeech` for each speech of one paragraph in which a mark lost its partner (#3073).

    The paragraph is `text[start:end]`. The list is empty if every speech has its marks. It is None if the marks do not
    show where one of them ends. A damaged speech ends at the first mark that can only close it, if its reporting clause is
    behind that mark. It can also have lost that mark. Then it ends behind a measurement (`6” wide`), if its reporting
    clause is there.
    """
    marks = [found.start() for found in _PAIRED_MARK_RE.finditer(text, start, end)]
    speeches, number = [], 0
    while number < len(marks):
        opener, closer, inside, inches = marks[number], None, [], []
        closers = _closer_marks(text[opener])
        if not closers or not _is_straight_opener_shaped(text, opener):
            return None
        number += 1
        while number < len(marks) and closer is None:
            mark = marks[number]
            closes = _is_closer_shaped(text, mark)
            if not closes and not _is_straight_opener_shaped(text, mark):
                return None
            if text[mark] == text[opener] and not closes:
                break  # the next speech
            if closes and _is_number_char(text[mark - 1]):
                inches.append(mark)
            elif closes and text[mark] in closers:
                closer = mark
            inside.append(mark)
            number += 1
        behind = marks[number] if number < len(marks) else end
        if closer is None:
            unit = _UNIT_WORD.match(text, inches[-1] + 1, behind) if inches and inches[-1] == inside[-1] else None
            if not unit or unit["unit"].casefold() not in _MEASURE_UNITS or not _is_reporting_clause(text[unit.end():behind]):
                return None
            speeches.append(_DamagedSpeech(start, opener, unit.end("end"), behind, inside, inches[-1]))
            start = unit.end("end")
            continue
        inside.pop()
        if behind < end and _is_closer_shaped(text, behind):
            return None  # Which of the two marks ends the speech is not certain.
        opened = []
        for mark in inside:
            if mark in inches:
                continue
            if opened and text[mark] in _closer_marks(text[opened[-1]]) and _is_closer_shaped(text, mark):
                opened.pop()
            else:
                opened.append(mark)
        if opened:
            if not _is_reporting_clause(text[closer + 1:behind]):
                return None
            speeches.append(_DamagedSpeech(start, opener, closer, behind, inside, None))
        start = closer + 1
    return speeches


def _get_damaged_speech_regions(text, speeches):
    """-> the regions of `text` that the exact rows of a saved chunk have to match, although the model split the chunk.

    They are its damaged speeches and the narration beside them. All other words have the type None, also beside a single
    quote mark or a dash, which can show another speech there.
    """
    regions, done = [], 0
    for speech in speeches:
        for role, first, last in ((None, done, speech.start), ("NARRATOR", max(done, speech.start), speech.opener),
                                  ("SPOKEN", speech.opener + 1, speech.closer), ("NARRATOR", speech.closer + 1, speech.end)):
            part = text[first:last]
            is_plain = role == "SPOKEN" or not (_SINGLE_MARK_AT_WORD_EDGE.search(part) or re.search("[—–]", part))
            regions.append({"type": role if is_plain else None, "text": part})
        done = speech.end
    return [*regions, {"type": None, "text": text[done:]}]


def _get_mended_reading(text, analysis, auto_quote_roles, context):
    """-> `analysis`, or for a chunk with damaged speeches the reading that takes their inner marks as content (#3073).

    A mark that lost its partner can take the closer of the speech around it, and then the split voices a reporting clause.
    Where the marks of a paragraph and the clause show the ends of its speeches, the regions follow them. The model still
    splits the chunk. With text behind the chunk, such a speech seems to run out of it, and would hide those of the next one.
    """
    if not (analysis.unverified_quote_split or analysis.initial_depth or analysis.final_depth):
        return analysis
    speeches = [speech for start, end in iter_source_paragraph_ranges(text)
                for speech in _get_damaged_speeches(text, start, end) or ()]
    if not speeches:
        return analysis
    signs, letters, unused = list(text), {}, _iter_unused_signs(text, 0xE000, 0xF900)
    moved = {}
    for _, opener, closer, _, inside, inch in speeches:
        for at in inside:
            signs[at] = next(unused)
            letters[ord(signs[at])] = text[at]
        if inch is not None:
            # The mark that is missing takes a place that the inch mark frees, so that the marks behind it keep theirs.
            signs[inch:closer] = [*signs[inch + 1:closer], next(mark for first, mark in _PAIRED if first == text[opener])]
            moved[closer - 1] = opener, closer
    cursor, copy = 0, "".join(signs)
    mended = analyze_outer_quote_regions(copy, auto_quote_roles=auto_quote_roles, **context)
    # A paragraph can go on with the speech of the one before it, which can also begin before the chunk.
    openers = {end: (start, *conts) for start, end, conts in mended.outer_quote_pairs}
    ends = {speech.closer - (speech.inch is not None): speech.opener for speech in speeches}
    closers = mended.outer_quote_closers
    if not all(end in closers and opener in openers.get(end, (opener,)) for end, opener in ends.items()):
        return analysis
    regions = mended.region_rows()
    for region in regions:
        if (at := copy.find(region["text"], cursor)) >= 0:
            cursor = at + len(region["text"])
        opener, closer = moved.get(cursor, (None, None))
        region["text"] = text[opener + 1:closer].strip() if closer else _restore_text(region["text"], letters)
    return as_chunk_analysis({**{key: value for key, value in mended.items() if not key.startswith(("auto_quote_", "post_carry_start"))},
            "regions": regions,
            "outer_quote_pairs": [(start, moved.get(end, (0, end))[1], conts) for start, end, conts in mended.outer_quote_pairs],
            "outer_quote_closers": [moved.get(at, (0, at))[1] for at in mended.outer_quote_closers],
            "inner_quote_terms": sorted((at, at + 1) for speech in speeches for at in speech.inside),
            "checkpoint_regions": _get_damaged_speech_regions(text, speeches),
            "unverified_quote_split": True, "reads_settled_marks": True,
            **({"auto_quote_unverified": True} if any(reading.auto_quote_unverified for reading in (analysis, mended)) else {})})


def is_finished_dash_sentence(text, at, end):
    """Is this dash line a sentence of its own, and not a credit, a heading or a wrapped line (#4311)?"""
    body = text[at:end].strip(_HORIZONTAL_SPACE + "\r—–")
    name = body.rstrip(".")
    parts = [part for part in map(str.strip, re.split("[,;()]+", name)) if part]  # `—Alexander Pope, 1815.`
    is_credit = _is_credit_part(name) or parts and all(
        _is_credit_part(_CREDIT_AUTHOR_LEAD.sub("", part)) for part in parts)
    return bool(body[-1:] in _SENTENCE_END and not body[0].islower() and not is_credit
                and not _is_wrapped_narration_dash(text, at, end, any_case=True))


def is_certain_dash_turn(text, start, body_start, end):
    """Is this dash line a speech with a reporting clause, or a finished sentence that no credit or wrapped line can be (#4311)?"""
    return (any(role == "NARRATOR" for role, _, _ in _split_dash_line(text, body_start, end)[0])
            or is_finished_dash_sentence(text, start, end))


def get_settled_credit_lines(text, *, reads_single_quotes=False):
    """-> [(dash, end)] of the dash lines that can only name the source of the words above them, or [] (#4605).

    A turn of dialogue can hold the same words (`— From “Emma”.`), so three things have to agree. The line calls itself a
    quotation (`Excerpt from`) and says nothing behind the title. Quotation marks outside it show how the book marks its
    speech. And the chunk has no other dash line, which could be a turn. Only Auto (`reads_single_quotes`) gives each
    single-quoted speech a role, so only there a curly single mark is enough. No apostrophe has its opening form.
    """
    lines, rest, done = [], [], 0
    for line in _iter_dash_lines(text):
        body, end = line.span(1)
        nested = [(body + first, body + last) for first, last in _get_masked_inner_quotes(text[body:end])[1] or ()]
        if not nested:
            return []
        lead = _CREDIT_LEAD.fullmatch(text[body:nested[0][0]].strip(_HORIZONTAL_SPACE + "—–"))
        if (not lead or " " not in lead.string[:lead.start("work")] or re.search(r"\w", text[nested[-1][1]:end])
                or not _is_credit_line(text, body, end, nested)):
            return []
        start = line.end() - len(line.group().lstrip(_HORIZONTAL_SPACE))
        lines.append((start, end))
        rest.append(text[done:start])
        done = end
    outside = "".join((*rest, text[done:]))
    return lines if not _PAIRED_QUOTE_CHARS.isdisjoint(outside) or reads_single_quotes and "\u2018" in outside else []


def _get_settled_lines(chunk, is_auto):
    """-> (the credits of `chunk`, the names in its Western dash lines), each as [(start, end)]."""
    if "—" not in chunk and "–" not in chunk:
        return (), ()
    return get_settled_credit_lines(chunk, reads_single_quotes=is_auto), _get_western_line_names(chunk)


def _get_settled_text(chunk, credit_lines, names):
    """-> (`chunk` with other signs where the marks reader takes a dash line for what it cannot be, {sign: its source},
    the offsets of the quotation marks of its credits), or None without such a line.

    Every sign keeps its place. A credit (#4605) loses its dash and its marks there, so it is narration. A name in Chinese,
    Japanese or Korean letters in a Western line (#4292) has Latin letters there.
    """
    marks = [at for start, end in credit_lines for at in range(start, end)
             if chunk[at] in _PAIRED_QUOTE_CHARS or chunk[at] in _SINGLE_QUOTE_MARKS or chunk[at] in "—–"]
    if not marks and not names:
        return None
    signs, copies = list(chunk), {}
    for places, unused in ((marks, _iter_unused_signs(chunk, 0xE000, 0xF900)),
                           ((start for start, _ in names), _iter_unused_signs(chunk, 0x100, 0x250, str.isupper)),
                           ((at for start, end in names for at in range(start + 1, end)),
                            _iter_unused_signs(chunk, 0x100, 0x250, str.islower))):
        found = {}
        for at in places:
            if chunk[at] not in found:
                found[chunk[at]] = next(unused, None)
            if found[chunk[at]] is None:
                return None
            signs[at] = found[chunk[at]]
            copies[ord(signs[at])] = chunk[at]
    return "".join(signs), copies, [at for at in marks if chunk[at] in _PAIRED_QUOTE_CHARS]


def _get_settled_single_reading(text, analysis, context):
    """-> an Auto `analysis` that also knows the single-quoted speeches that a cut hides from it (#4605).

    A chunk edge can cut a double-quoted speech, and then Auto gives no quotation a role. The tag of a single-quoted
    speech between two such edges still shows a speech, as it does outside Auto. A single-quoted speech can also run out
    of the chunk itself, behind another one in the same marks.
    """
    single = [text[start] for start, _, _ in analysis.outer_quote_pairs if text[start] in _SINGLE_QUOTE_OPEN_CLOSE]
    if not single:
        return analysis
    spans = analysis.auto_quote_spans
    if not spans:
        # The start and the end of a book are edges too: a speech that they cut has a repair. No tag settles the doubt that
        # other marks leave, unless `_get_mended_reading` has settled them.
        is_cut = analysis.initial_depth or analysis.final_depth or analysis.repairs
        if not analysis.auto_quote_unverified or not (is_cut or analysis.reads_settled_marks):
            return analysis
        plain = _get_mended_reading(text, analyze_outer_quote_regions(text, auto_quote_roles=False, **context), False, context)
        if not plain.tagged_single_speech:
            return analysis
        return replace(analysis, regions=plain.regions, tagged_single_speech=True, reads_settled_marks=True)
    last = spans[-1]
    start = len(text) - len(_BLANK_LINE.split(text)[-1].lstrip())
    stop = len(text.rstrip())
    is_known = isinstance(last[2], OpenSpeech) and last[0] == start
    if (text[start:start + 1] not in {text[first] for first, _, role in spans if role == "SPOKEN" and first >= 0}.intersection(single)
            or not _is_single_quote_opener(text, start) or _STRAIGHT_SINGLE_ELISION.match(text, start + 1)
            or not is_known and last[1] > start
            or _PAIRED_MARK_RE.search(text, start) or _SINGLE_MARK_AT_WORD_EDGE.search(text, start + 1)
            or _AUTO_HINT_SPEECH_VERB.search(text, start)
            or context.get("next_head") and not _is_speech_running_into(context["next_head"], text[start])):
        return analysis
    role = last[2]._replace(may_narrate=False) if is_known else OpenSpeech((), bool(context.get("next_head")), is_lost=True)
    if is_known and role == last[2]:
        return analysis
    return replace(analysis, auto_quote_spans=[*(spans[:-1] if is_known else spans), (start, stop - 1, role)],
            reads_settled_marks=True)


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


def _has_model_owned_marks(analysis):
    """Did #3067 or #3069 change how the quote marks of this chunk are read, or do single quotes have `SETTLED_SINGLE_ROLES_KEY`?"""
    return bool(analysis.dash_quote_marks or analysis.unverified_quote_ranges
                or analysis.reply_ranges or SETTLED_SINGLE_ROLES_KEY in analysis)


def _get_expected_resolutions(quote_resolutions, chunks_done):
    """-> one validated expected resolution per completed chunk, or None when no valid decision was given."""
    if (not isinstance(quote_resolutions, (list, tuple)) or len(quote_resolutions) < chunks_done
            or any(value is not None and (not isinstance(value, str)
                                           or value not in STEP1_QUOTE_MARK_RESOLUTIONS)
                   for value in quote_resolutions[:chunks_done])):
        return None
    return list(quote_resolutions[:chunks_done])


def is_same_quote_reading(chunk, earlier, now):
    """Do the Auto reading from before #2928, #3784 and #3803 and the current one agree on this chunk?"""
    def read(analysis):
        return {key: value for key, value in analysis.items()
                if key not in ("chunk_quote_context", "later_quote_reading")}

    return read(earlier) == read(now) and (
        get_auto_quote_reply_spans(chunk, earlier, True) == get_auto_quote_reply_spans(chunk, now, True))


def get_earlier_quote_analysis(chunk, analysis):
    """-> the Auto reading from before #2928, #3784 and #3803 of one chunk, in the context of its current `analysis`."""
    analysis = as_chunk_analysis(analysis)
    return _analyze_chunk_quotes(chunk, {**analysis.chunk_quote_context, "earlier_reading": True}, True,
                                 analysis.html_lines, analysis.html_roles)


def get_auto_role_question(chunk, analysis, policy):
    """-> (spans, reason): the roles that Auto gives the quotations of a chunk, and why the model still has to split it.

    `reason` is None where the marks and these roles agree.
    """
    analysis = as_chunk_analysis(analysis)
    if analysis.auto_quote_unverified:
        # #2735: Auto could not pair this chunk's quote marks, or could pair them
        # only by a reading it cannot confirm. Ask the model rather than certify
        # the pre-#2690 split.
        return None, "auto_quote_unverified"
    spans = get_auto_quote_reply_spans(chunk, analysis, policy)
    if policy is True and not spans:
        spans = analysis.auto_quote_straight_defaults
    if spans:
        if policy == LEGACY_AUTO_QUOTE_ROLES:
            return spans, "auto_quote_roles_legacy"
        if any(role not in ("SPOKEN", "NARRATOR") for _, _, role in spans):
            return spans, "auto_quote_role_undecided"
        if not matches_auto_quote_roles(chunk, analysis.region_rows(), spans,
                                        analysis.auto_quote_continuations):
            return spans, "auto_quote_roles_disagree"
    if policy is True and (analysis.source_label_hints or analysis.dash_title_hint):
        return spans, "auto_quote_role_undecided"
    return spans, None


def _get_letter_roles(chunk, regions):
    """-> {offset: role} of the letters and digits that `regions` hold."""
    roles, letters = {}, ((at, char) for at, char in enumerate(chunk) if char.isalnum())
    for region in regions or ():
        for char in filter(str.isalnum, region["text"]):
            if (at := next((at for at, found in letters if found == char), None)) is not None:
                roles[at] = region["type"]
    return roles


def _get_shared_question(chunk, last, older):
    """-> the question for a saved reply that either of two earlier readings can have accepted.

    The check of one saved chunk has a single place for both, so the reply decides the words that they read differently.
    """
    questions = [question for reading in (last, older) if (question := get_lexical_question(chunk, reading))]
    if len(questions) < 2:
        return questions[0] if questions else None
    reading, spans, reason = questions[0]
    roles, older_roles = (_get_letter_roles(chunk, question[0].regions) for question in questions)
    stretches = [list(group) for same, group in itertools.groupby(roles, lambda at: older_roles.get(at) == roles[at]) if not same]
    ranges = [*reading.unverified_carried_ranges, *((stretch[0], stretch[-1] + 1) for stretch in stretches)]
    return replace(reading, unverified_carried_ranges=ranges), spans, reason


def get_lexical_question(chunk, analysis):
    """-> (reading, spans, reason) of a chunk where Auto would ask the model, or None (#3244).

    Lexical knows few quoted terms, and it called every other one speech. So it asks what Auto asks: `reading` is Auto's
    analysis for the prompt and the gate, and the rest is the answer of `get_auto_role_question`. A term that lexical
    narrates is no question, and a reading from before #3244 asks nothing. A chunk that no double quote mark splits went
    to the model before too, and it keeps the prompt and the gate that it had.

    A chunk with a certain dash turn asks nothing. Auto's gate also takes a reply that narrates such a turn beside a
    quoted term, and lexical does not. A chunk with any other dash line asks only about terms (#4605), because beside
    quoted speech that gate can refuse the reply that voices the line. Beside a closer that nothing opened, the gate
    refuses the right reply too. The marks pair without such a closer, so `reading` is then of the text without it, which
    it holds as `paired_text`.
    """
    analysis = as_chunk_analysis(analysis)
    if (last := analysis.last_quote_analysis) and analysis.chunk_quote_context.get("before_post_carry"):
        if UNCLOSED_REGIONS_KEY not in analysis:
            return None
        return _get_shared_question(chunk, last, replace(analysis, last_quote_analysis=None))
    is_older = is_before_settled_marks(analysis)
    has_dash_line = has_strong_dash_line(chunk) and (is_older or not get_settled_credit_lines(chunk))
    if UNCLOSED_REGIONS_KEY not in analysis or not analysis.regions or has_dash_line and (
            is_older or any(is_certain_dash_turn(chunk, line.end() - len(line.group().lstrip(_HORIZONTAL_SPACE)), *line.span(1))
                            for line in _iter_dash_lines(chunk))):
        return None
    reading = _analyze_chunk_quotes(chunk, analysis.chunk_quote_context, True,
                                    analysis.html_lines, analysis.html_roles, settles_singles=False)
    spans, reason = get_auto_role_question(chunk, reading, True)
    if has_dash_line and not (spans and all(is_narrated_term(chunk[start:end], role) for start, end, role in spans)):
        return None
    if paired := _get_paired_text(chunk, analysis):
        rest = _analyze_chunk_quotes(paired, {**analysis.chunk_quote_context, "initial_depth": 0, "initial_outer_opener": None},
                                     True, analysis.html_lines, analysis.html_roles, settles_singles=False)
        roles, doubt = get_auto_role_question(paired, rest, True)
        if not doubt or (roles and not rest.source_label_hints and not rest.dash_title_hint
                         and all(role == "SPOKEN" or paired[first] in _SINGLE_QUOTE_OPEN_CLOSE for first, _, role in roles)):
            return None
        if paired != chunk:
            reading, spans, reason = replace(rest, paired_text=paired), roles, doubt
    # The spans come from the text without the extra one of two closers, so compare them with that text (#4541).
    if not reason or _is_narrated_by_lexical_rules(
            _get_text_without_marks(chunk, analysis.doubled_quote_closers), analysis, reading, spans):
        return None
    return replace(reading, is_lexical_question=True), spans, reason


def is_narrated_term(quote, role):
    """An undecided quotation can be speech if it is a sentence (`The “Go home!” was loud.`) or in single quotes."""
    return quote[0] not in _SINGLE_QUOTE_OPEN_CLOSE and (
        role == "NARRATOR" or role is None and "," not in quote and _SENTENCE_END.isdisjoint(quote))


def is_before_settled_marks(analysis):
    """Is this a reading without the rules since `BEFORE_SETTLED_MARKS`: a saved one, or one of an older Auto policy?"""
    analysis = as_chunk_analysis(analysis)
    is_auto = "auto_quote_spans" in analysis or "auto_quote_unverified" in analysis
    return bool((analysis.chunk_quote_context or {}).get(BEFORE_SETTLED_MARKS)
                or is_auto and "later_quote_reading" not in analysis)


def is_utterance_shaped(text, start, end):
    """Has the quotation from `start` to `end` a stop or a comma at its end, or an introduction with a comma or a colon?"""
    return text[start + 1:end].rstrip()[-1:] in _UTTERANCE_END or text[:start].rstrip()[-1:] in (",", ":")


def _is_narrated_by_lexical_rules(chunk, analysis, reading, spans):
    """Do the lexical rules narrate each quotation that Auto narrates or asks about, and keep every speech?

    They narrated `asked her “Ready?”` before #4305 and voice it now. Both are an answer of these rules, so nothing is left to ask.
    No rule of theirs is about an utterance in single quotes beside double marks. It can be a thought, so they ask (#4275).
    """
    if not spans or reading.source_label_hints or reading.dash_title_hint:
        return False
    if not is_before_settled_marks(analysis) and any(
            role is None and chunk[start] in _SINGLE_QUOTE_OPEN_CLOSE and is_utterance_shaped(chunk, start, end)
            for start, end, role in spans):
        return False
    roles = [(start, end, role or "NARRATOR") for start, end, role in spans]
    return (all(role in ("SPOKEN", "NARRATOR") for _, _, role in roles)
            and matches_auto_quote_roles(chunk, classify_lexical_quote_regions(chunk, analysis, earlier_reading=True).region_rows(), roles,
                                         reading.auto_quote_continuations))


def _get_paired_text(chunk, analysis):
    """-> a chunk whose marks pair as they stand, or None for a chunk that Auto reads alike or where one lost its partner.

    They pair without the closers that nothing opened and without the first of two closers (#4541), so a space takes the
    place of each. They also pair in a chunk that repeats the opener of the speech that runs into it.
    """
    repairs, doubled = analysis.repairs, analysis.doubled_quote_closers
    if repairs or (doubled and not analysis.initial_depth):
        if analysis.initial_depth or any(repair["code"] != "ignored_unmatched_close_quote" for repair in repairs):
            return None
        return _get_text_without_marks(chunk, {*doubled, *(repair["offset"] for repair in repairs)})
    return chunk if chunk.lstrip()[:1] == analysis.initial_outer_opener else None


def _get_pre_carry_analysis(chunk, analysis, auto_quote_roles):
    """-> the reading of one chunk from before #3787 and #3215, or None where this chunk still has it.

    Where that one settles the chunk as today and the last reading does not, that is the last one. A chunk that
    `BEFORE_SETTLED_MARKS` reads otherwise has that reading, which most of the saved books have.
    """
    analysis = as_chunk_analysis(analysis)
    if unsettled := analysis.unsettled_quote_analysis:
        return unsettled
    if analysis.joined_single_quote_paragraphs:
        # Check this speech in the whole older reading, which has its own split and resolution.
        return None
    older, last = analysis.older_quote_analysis, analysis.last_quote_analysis
    if last and (not older or older.initial_depth == analysis.initial_depth and older.regions == analysis.regions):
        return last
    if older:
        return older
    return _get_analysis_before("before_post_carry", chunk, analysis, auto_quote_roles) if analysis.reads_post_carry else None


def _get_analysis_before(change, chunk, analysis, auto_quote_roles):
    """-> the reading of one chunk with the option `change` of `analyze_outer_quote_regions`, in its current context.

    An older reading did not carry what `BEFORE_SETTLED_MARKS` carries otherwise, so it has the context of that one.
    """
    context = (analysis.unsettled_quote_analysis or analysis).chunk_quote_context
    before = _analyze_chunk_quotes(chunk, {**context, change: True}, auto_quote_roles,
                                   analysis.html_lines, analysis.html_roles)
    if analysis.marks:
        before = replace(before, marks=analysis.marks)
        if analysis.marks.doubts:
            before = replace(before, auto_quote_unverified=True)
    if before.older_nested_regions:
        before = replace(before, unclosed_quote_regions=before.older_nested_regions, older_nested_regions=())
    return before


def _get_earlier_analyses(chunks, analyses, *, bracket_roles=None, older_names=frozenset(), read_analyses=None):
    """-> per chunk of `analyses`, its Auto reading from before #2928, #3784 and #3803, or None where the two agree.

    A book that stopped half way keeps the rows that were accepted with the earlier reading. Each of its chunks is
    then checked with the reading that accepted it. Where they agree with a reading `BEFORE_SETTLED_MARKS`, the one that
    `_get_pre_carry_analysis` has from before that takes the place.
    """
    earlier = iter_saved_quote_analyses(chunks, (), older_names=older_names, read_analyses=read_analyses, auto_quote_roles=True,
                                        bracket_roles=bracket_roles, style="", marks=None, earlier_reading=True)
    return [_get_pre_carry_analysis(chunk, now, True) if is_same_quote_reading(
                chunk, before, replace(now, older_quote_analysis=None)) else before
            for chunk, now, before in zip(chunks, map(as_chunk_analysis, analyses), earlier, strict=False)]


def _iter_resume_readings(chunks, chunks_done, *, auto_quote_roles, bracket_roles, segmentation, marks=None,
                          older_chunks=frozenset(), older_names=frozenset(), read_analyses=None):
    """Yield the options of each reading that can have accepted the completed chunks, and only one that differs.

    Rows saved before #3787 and #3215 have to match the reading that accepted them. So do rows from before #2928, #3784
    and #3803, and from the two times after #3215 that `analyze_outer_quote_regions` can name.
    """
    yield {}
    analyses = list(itertools.islice(iter_saved_quote_analyses(
        chunks, older_chunks, older_names=older_names, read_analyses=read_analyses, auto_quote_roles=auto_quote_roles,
        bracket_roles=bracket_roles, style="", marks=marks), chunks_done))
    before_settled_marks = {}
    if any(UNSETTLED_READING_KEY in analysis for analysis in analyses):
        yield (before_settled_marks := {"earlier_reading": BEFORE_SETTLED_MARKS})
        analyses = [analysis.unsettled_quote_analysis or analysis for analysis in analyses]
    pre_carry = [_get_pre_carry_analysis(chunk, analysis, auto_quote_roles)
                 for chunk, analysis in zip(chunks, analyses, strict=False)]
    if any(pre_carry):
        yield {**before_settled_marks, "before_post_carry": True}
    if any("older_quote_analysis" in analysis for analysis in analyses):
        yield {"earlier_reading": BEFORE_DAMAGED_MARKS}
        yield {"earlier_reading": BEFORE_LATER_MARKS}
    if segmentation == "quotes" and any(
            (before or now).unclosed_quote_regions for now, before in zip(analyses, pre_carry, strict=True)):
        # Before #3244 a speech that lost its closer ran on, also behind a mark that #3091 or #3200 reads differently now.
        yield {"earlier_reading": True}
    if auto_quote_roles is True and segmentation == "auto" and marks is None and any(
            before is not None for before in _get_earlier_analyses(
                chunks, [before or now for now, before in zip(analyses, pre_carry, strict=True)],
                bracket_roles=bracket_roles, older_names=older_names, read_analyses=read_analyses)):
        yield {"earlier_reading": True}


def is_segment_quality_accepted(quality, *, allow_near_miss=False):
    """Single acceptance decision for a Step-1 quality report across worker and recovery (Rule 15)."""
    if not isinstance(quality, dict):
        return False
    if quality.get("passed"):
        return True
    if allow_near_miss and is_segment_near_miss(quality):
        return True
    return False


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
    analysis = as_chunk_analysis(analysis)
    raw_source = source
    regions = analysis.regions
    gate_source = (analysis.system_masked_source or source)
    label_source = _get_label_rewritten_source(entries, regions)
    label_rewritten = label_source is not None
    if label_rewritten:
        source = gate_source = label_source
    elif analysis.dialogue_dashes:
        # Masking keeps every offset, so the analysis pairs still apply.
        source = _get_system_masked_source(source, set(analysis.dialogue_dashes))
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
                gate_source, mixed_siblings=(analysis.chunk_quote_context or {}).get("mixed_siblings", True))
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
            context = dict(analysis.chunk_quote_context) or dict(
                initial_depth=analysis.initial_depth,
                initial_outer_opener=analysis.initial_outer_opener)
            reading = as_chunk_analysis({**analysis, **_analyze_chunk_quotes(raw_gate, context, False, None, None)})
        # The same local reading the region gate takes after a restart.
        reading = _get_carried_paragraph_reading(raw_gate, reading, model_system=True)
        def fold(pos):
            return pos if raw_gate == gate_source else _get_folded_offset(raw_gate, pos)
        outer_pairs = [(fold(left), fold(right), tuple(fold(c) for c in conts))
                       for left, right, conts in reading.outer_quote_pairs]
        outer_closers = [fold(pos) for pos in reading.outer_quote_closers]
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
    joined_speeches = get_joined_single_quote_paragraphs(source)
    joined_ranges = [(opener, parts[-1][1] + 1) for opener, parts in joined_speeches.items()]
    copy_breaks = analysis.chunk_quote_context.get("joined_breaks")
    if not label_rewritten and isinstance(copy_breaks, (tuple, list)) and copy_breaks:
        folded_breaks = tuple(fold(at) for at in copy_breaks)
        joined_ranges.extend(
            (start_pos, end_pos + 1) for start_pos, end_pos, _ in outer_pairs
            if any(start_pos < at < end_pos for at in folded_breaks)
        )
    breaks = _get_joined_speech_breaks(source)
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
            if (not words and close is not None and cursor > start
                    and pieces[cursor - 1].start() == close and pieces[cursor].start() in pairs):
                break
            gap = source[pieces[cursor - 1].end():pieces[cursor].start()] if cursor > start else ""
            if gap and pieces[cursor].start() not in closers and not (outer and close is not None and pieces[cursor].start() < close):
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
            if _crosses_joined_speech(breaks, left, right) or any(
                    left < speech_end and speech_start < right for speech_start, speech_end in joined_ranges):
                return number
            text = source[left:right]
            if outer and close is not None and close < right:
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
    reading a SYSTEM mask is judged by is the caller's own reading. A speech
    that #3191 joins over a blank line is read in its two parts here.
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


def _get_system_mark_reading(source, entries, *, first=None, mixed_siblings=True, protected_marks=()):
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
    wordless_rows = {}
    has_wordless_system_marks = False
    row_words = {}
    consumed = 0
    for number in range(first or 0, len(entries)):
        if limit is not None and consumed >= limit:
            break
        row = entries[number]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return {}, (), ()
        text = row["text"]
        is_sys = is_model_system_row(row, True)
        if is_sys and any(c in text for c in marks):
            start = consumed
            row_marks = []
            for piece in _AUTO_WORDS.finditer(_fold_word_text(text)):
                char = piece.group()
                if char in marks:
                    row_marks.append((consumed, char))
                consumed += len(tokens(char))
            row_words[number] = (start, consumed)
            if start == consumed:
                wordless_rows.setdefault(start, []).append((number, text, True))
                has_wordless_system_marks = True
            else:
                for pos, char in row_marks:
                    held.setdefault((pos, char), []).append((number, pos == start))
        else:
            count = len(tokens(text))
            if count == 0:
                wordless_rows.setdefault(consumed, []).append((number, text, False))
            consumed += count
    if not held and not has_wordless_system_marks:
        return {}, (), ()
    candidates = {}
    words = []
    scan_words = []
    inner = []
    consumed = 0
    # Count words as tokens() does, so a soft hyphen or a decomposed
    # accent earlier in the chunk cannot shift a mark to another word.
    scan, starts, ends = _get_folded_word_offsets(source)
    for piece in _AUTO_WORDS.finditer(scan):
        char = piece.group()
        span = (starts[piece.start()], ends[piece.end() - 1])
        if (consumed, char) in held or has_wordless_system_marks and char in marks:
            candidates.setdefault((consumed, char), []).append(span[0])
        elif len(char) > 1:
            # A mark inside a word (`Rock'n'`) is still a quote mark to main's walkers.
            inner.extend((consumed, starts[piece.start() + k]) for k, mark in enumerate(char) if mark in marks)
        count = len(tokens(char))
        words.extend([span] * count)
        scan_words.extend([(piece.start(), piece.end())] * count)
        consumed += count
    # Locate wordless SYSTEM rows in source order within their inter-word gap
    # so a marked SYSTEM pause never steals the opener of the next quoted turn (#4777).
    literal = {}
    if has_wordless_system_marks:
        for pos, gap_rows in wordless_rows.items():
            if not any(is_sys for _, _, is_sys in gap_rows):
                continue
            gap_start = scan_words[pos - 1][1] if 0 < pos <= len(scan_words) else (scan_words[-1][1] if pos and scan_words else 0)
            gap_end = scan_words[pos][0] if pos < len(scan_words) else len(scan)
            gap_cursor = gap_start
            for number, txt, is_sys in gap_rows:
                folded = _fold_word_text(txt)
                chars = [c for c in folded if not c.isspace()]
                if not chars:
                    continue
                matched = re.compile(r"\s*".join(map(re.escape, chars))).search(scan, gap_cursor, gap_end)
                if matched is not None:
                    if is_sys:
                        for k in range(matched.start(), matched.end()):
                            ch = scan[k]
                            if ch in marks:
                                raw_off = starts[k]
                                literal[raw_off] = number
                                offs = candidates.get((pos, ch))
                                if offs and raw_off in offs:
                                    offs.remove(raw_off)
                    gap_cursor = matched.end()
                    if not is_sys and gap_cursor < gap_end and scan[gap_cursor] in marks:
                        gap_cursor += 1
                elif is_sys:
                    for piece in _AUTO_WORDS.finditer(folded):
                        ch = piece.group()
                        offs = candidates.get((pos, ch))
                        if ch in marks and offs:
                            literal[offs.pop(0)] = number
    # Two identical marks can share a word position across a row cut.
    # A leading mark goes with the words on its right, a trailing
    # one with the words on its left. Never claim both for one mark.
    for key, offsets in candidates.items():
        for number, leading in held.get(key, ()):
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
    protected_joined = set(protected_marks)
    if any(mark in source for mark in _SINGLE_QUOTE_OPEN_CLOSE) and _BLANK_LINE.search(source):
        for opener, start, end, closer in get_unambiguous_single_quoted_speech_spans(source, joins_paragraphs=True):
            if _BLANK_LINE.search(source, start, end) and not _SCENE_BREAK_RE.search(source, start, end):
                protected_joined.update((opener, closer))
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
        # main's reading of the window consistent. Outer marks of a proven
        # multi-paragraph joined single-quoted speech are never stray (#4776).
        candidates = [offset - low for offset in offsets if offset not in protected_joined]
        strays = get_system_stray_marks(window, candidates, mixed_siblings=mixed_siblings) if candidates else [set()]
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
    analysis = as_chunk_analysis(analysis)
    if "system_masked_source" in analysis or "system_unverified_rows" in analysis:
        # These rows were read before. Marks that no search can settle cost the whole search budget each time.
        return analysis
    context = dict(analysis.chunk_quote_context) or dict(
        initial_depth=analysis.initial_depth, initial_outer_opener=analysis.initial_outer_opener)
    protected_marks = set()
    if isinstance(joined_breaks := context.get("joined_breaks"), (tuple, list)):
        for start, end, _ in analysis.outer_quote_pairs:
            if any(start < at < end for at in joined_breaks):
                protected_marks.update((start, end))
    positions, unverified, alternatives = _get_system_mark_reading(
        source, entries, first=first, mixed_siblings=context.get("mixed_siblings", True),
        protected_marks=protected_marks)
    if not positions:
        return replace(analysis, system_unverified_rows=unverified) if unverified else analysis
    result = _get_system_masked_analysis(source, positions, analysis, context, auto_quote_roles, unverified)
    if alternatives:
        result = replace(result, system_mask_alternatives=tuple(
            _get_system_masked_analysis(source, other, analysis, context, auto_quote_roles, unverified)
            for other in alternatives))
    return result


def _get_system_masked_analysis(source, positions, analysis, context, auto_quote_roles, unverified):
    """-> the chunk's quote analysis with the marks at `positions` hidden."""
    masked = _get_system_masked_source(source, positions)
    # A hidden mark can move the end of a single-quoted turn. Search the masked text again.
    result = _analyze_chunk_quotes(masked, {**context, "single_turns": None if context.get("single_turns") else ()}, auto_quote_roles,
                                   analysis.html_lines, analysis.html_roles)
    if "lexical_title_context" in analysis:
        result = classify_lexical_quote_regions(masked, result, title_context=analysis.lexical_title_context)
    # The gate and bracket mapper need the original spelling. Locate
    # repeated regions in order before restoring the hidden characters.
    cursor = 0
    regions = result.region_rows()
    for region in regions:
        text = region["text"]
        left = masked.find(text, cursor)
        if left < 0:
            continue
        cursor = left + len(text)
        region["text"] = source[left:cursor]
    return replace(result, regions=regions, system_masked_source=masked,
                   system_unverified_rows=unverified if unverified else ())


def get_system_mask_views(analysis):
    """-> each reading of `analysis` the gate must pass: the analysis, then one per other smallest mask.

    Ties fail closed (#3130): every smallest mask is an equally good reading
    of the SYSTEM rows' marks, so a reply passes only when it passes under
    each of them.
    """
    if analysis is None:
        return (None,)
    analysis = as_chunk_analysis(analysis)
    alternatives = analysis.system_mask_alternatives
    if not alternatives:
        return (analysis,)
    return (replace(analysis, system_mask_alternatives=()), *alternatives)


def _get_saved_reading(source, entries, analysis):
    """-> the reading of a saved chunk from before its `BEFORE_SETTLED_MARKS` one, `analysis`, where the rows fit it.

    Otherwise -> `analysis`. The check of the chunk has one place for the two.
    """
    context = analysis.chunk_quote_context if analysis else {}
    if (not context.get(BEFORE_SETTLED_MARKS) or any(context.get(key) for key in _OLDER_READINGS)
            or "lexical_title_context" in analysis or LEXICAL_QUESTION_KEY in analysis or not isinstance(entries, list)):
        return analysis
    from roxy_checkpoint_prefix import _has_settled_single_quote_roles
    from roxy_segment_quality import validate_segment_quality
    is_auto = "auto_quote_spans" in analysis or "auto_quote_unverified" in analysis
    if not is_auto and _has_settled_single_quote_roles(analysis):
        return analysis  # Where a tag settles a single-quoted speech, the check of an LLM-only chunk asks no older reading.
    before = _get_pre_carry_analysis(source, analysis, is_auto)
    if before and validate_segment_quality(source, entries, before, auto_quote_roles=is_auto, check_added_runs=False,
                                           model_system=any(is_model_system_row(row, True) for row in entries))["passed"]:
        return before
    return analysis


def get_marks_reading(source, entries, analysis):
    """-> (source, entries, analysis) in the American style, where the analysis has a copy of the chunk in it."""
    if analysis is None and (style := get_book_style(source)):
        analysis = next(iter_chunk_quote_analyses([source], style=style))
    if analysis is not None:
        analysis = _get_saved_reading(source, entries, as_chunk_analysis(analysis))
    marks = analysis.marks if analysis else None
    if marks is None:
        return source, entries, analysis
    copy, entries, wrong, joined_breaks = _get_reply_reading_with_breaks(marks, entries)
    if marks.doubts:
        context = analysis.chunk_quote_context
        if joined_breaks:
            context = {**context, "joined_breaks": joined_breaks}
        analysis = _analyze_chunk_quotes(copy, context, True,
                                         analysis.html_lines, analysis.html_roles)
    analysis = replace(analysis, marks=None)
    if wrong is not None:
        analysis = replace(analysis, wrong_speech_end=wrong + 1)
    return copy, entries, analysis
