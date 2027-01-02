"""Outer quote-region analysis and its mutually recursive loop partners."""

import bisect
import re
from dataclasses import replace
from sieg_chunk_analysis import ChunkAnalysis, ListSnapshot, as_chunk_analysis
from lazy_regex import lazy_compile
from recall_core import tokens
from qwen_align import split_sentences
from aisha_dash_dialogue import get_dash_comma_tails
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    PAIRED as _PAIRED,
    _NON_WHITESPACE,
    _PAIRED_MARK_RE,
    _is_closer_shaped as _is_straight_closer_shaped,
    classify_german_high_marks as _classify_german_high_marks,
    dash_line_opening_prefixes as _dash_openings,
    dash_line_unverified_prefixes as _dash_prefixes,
    digit_ended_german_speech_closes as _digit_ended_german_speech_closes,
    get_dash_line_reading as _get_dash_line_reading,
    get_dash_mark as _get_dash_mark,
    get_guillemet_direction as _get_guillemet_direction,
    get_inner_stop as _get_inner_stop,
    get_nested_quote_matcher as _get_nested_quote_matcher,
    is_glued_cjk_closer as _is_glued_cjk_closer,
    is_inch_mark as _is_inch_mark,
    is_measurement_continuation as _is_measurement_continuation,
    is_number_char as _is_number_char,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_speech_opener_shaped as _is_straight_opener_shaped,
    iter_dash_lines as _iter_dash_lines,
)

from roxy_quote_vocabulary import (
    BEFORE_DAMAGED_MARKS as _BEFORE_DAMAGED_MARKS,
    BEFORE_LABEL_DOUBTS as _BEFORE_LABEL_DOUBTS,
    BEFORE_LATER_MARKS,
    QUOTE_MARKS,
    coerce_quote_reading_policy,
    _AUTO_BOUND_CONTEXT,
    _AUTO_CONTEXT,
    _AUTO_HINT_LATER_SPEECH_VERB,
    _AUTO_NEIGHBOUR,
    _AUTO_WRITTEN_VETO,
    _CJK_LETTER,
    _CURLY_AND_JAPANESE_CLOSE,
    _DEFER_UNMARKED_QUOTE_PARAGRAPHS,
    _LEADING_PAUSE_HALF,
    _LETTER_PAIR,
    _PADDED_SINGLE_OPENER,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _PERSONAL_PRONOUN_SUBJECT,
    _PROPER_NAME_SUBJECT,
    _QUOTED_CLAUSE_END,
    _QUOTE_CHARS,
    _ROW_PLACEMENT_WORDS,
    _SCENE_BREAK_RE,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SIGN_BEHIND_CLOSER,
    _SINGLE_LINE_BREAK,
    _SINGLE_QUOTE_MARKS,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
    _TRAILING_PAUSE_HALF,
)
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_quote_marks import _contains_paired_quote, _is_single_quote_opener, _iter_single_quote_paragraph_ends
from roxy_auto_quote_roles import (
    AutoQuoteRoleAbstention,
    _AUTO_CLAUSE_STOP,
    _AUTO_REPORTING_CLAUSES,
    _get_grounded_auto_quote_role,
    _is_auto_reporting_subject,
    _is_modified_plain_speaker_tail,
)
from roxy_single_quote_spans import (
    DashSpeech,
    OpenSpeech,
    _agrees_with_open_turn,
    _ends_on_speech_punctuation,
    _follows_sentence_end,
    _get_adopted_single_quote_spans,
    _get_auto_quote_gate_spans,
    _get_auto_quote_reading,
    _get_auto_quote_spans,
    _get_chunk_turns,
    _get_cut_pause_analysis,
    _get_dash_turns,
    _get_double_quoted_ranges,
    _get_loose_turn_ranges,
    _get_mixed_sibling_evidence,
    _get_older_quote_first_dash_parts,
    _get_original_analysis,
    _get_outer_quote_intervals,
    _get_pause_across_cut,
    _get_reopened_turn_start,
    _get_reporting_verb_tail,
    _get_role_regions,
    _get_same_mark_terms_end,
    _get_single_speeches,
    _get_single_turns,
    _get_source_label_candidate,
    _get_straight_term_close,
    _get_unpaired_quote_stretches,
    _get_unsettled_regions,
    _get_wrapped_quote,
    _has_ambiguous_low_high_pair,
    _has_ambiguous_mark_in_paired_span,
    _has_clipped_single_continuation,
    _has_explicit_dash_tag,
    _has_guillemet_interruption,
    _has_inch_or_reopen_mark,
    _has_lower_case_word,
    _has_paired_quote_outside,
    _has_unclosed_nested_prefix,
    _has_unsettled_possessive_closer,
    _has_unspaced_closer,
    _has_worded_paired_quote,
    _is_auto_quote_hint,
    _is_cjk_pause_dash_line,
    _is_doubted_open_label,
    _is_false_strict_continuation_pairing,
    _is_metadata_paragraph,
    _is_mostly_cjk_letters,
    _is_nested_straight_term,
    _is_paragraph_continuation_opener,
    _is_plausible_uncertain_opener,
    _is_quotation_framed_by_cjk,
    _is_quote_first_speech,
    _is_quote_reopener,
    _is_reopen_after_attribution,
    _is_source_label,
    _is_title_shaped_single_span,
    _iter_single_pauses,
    _match_displayed_object,
    _opens_sentence,
    _paired_quote_intervals,
    _scan_single_quoted_speech_spans,
    _text_outside_nested_quotes,
    get_auto_quote_reply_spans,
    matches_auto_quote_roles,
    get_range_reach,
    get_unambiguous_single_quoted_speech_spans,
    is_paragraph_final_closer,
    is_paragraph_initial_opener,
    is_speech_shaped_single_span,
)

_CURLY_AND_JAPANESE_OPEN = set(QUOTE_MARKS) - {'"', '＂', '«', '»'}
_WORD = lazy_compile(r"\S+")
_SPACED_ELLIPSIS = lazy_compile(rf"\.[{_HORIZONTAL_SPACE}]+\.[{_HORIZONTAL_SPACE}]+\.")


def _get_line_layout(text):
    """-> ({first word of a line: (length, indent) of the line above it in its paragraph}, longest line that a wrap ended)."""
    at, length, indent, above, width = 0, 0, 0, {}, 0
    for line in text.splitlines(keepends=True):
        words = line.lstrip()
        if length and words:
            above[at + len(line) - len(words)] = length, indent
            if words[0] not in _SELF_PAIRED:
                width = max(width, length)
        length, indent = len(line.rstrip()), len(line) - len(words)
        at += len(line)
    return above, width


def _is_reporting_clause(clause):
    return _is_quote_reporting_tag(clause) or _is_mixed_sibling_reporting_tag(clause)


def _get_text_without_marks(text, marks):
    """-> the text with a space in the place of each of these marks, so every other position stays."""
    if not marks:
        return text
    positions = marks if isinstance(marks, (set, frozenset)) else set(marks)
    return "".join(" " if at in positions else char for at, char in enumerate(text))


def _get_joined_paragraphs(text, spans):
    """-> {opener: the ranges of its paragraphs} for each of `spans` that goes on behind a blank line (#3191, #4776)."""
    joined = {}
    for opener, start, end, _ in spans:
        gaps = [gap.span() for gap in _BLANK_LINE.finditer(text, start, end)]
        if gaps and not _SCENE_BREAK_RE.search(text, start, end):
            joined[opener] = list(zip([start, *(stop for _, stop in gaps)], [*(first for first, _ in gaps), end], strict=True))
    return joined


def get_joined_single_quote_paragraphs(text):
    """Find complete, unambiguous joined speeches in the original text before masking any SYSTEM marks."""
    if not any(mark in text for mark in _SINGLE_QUOTE_OPEN_CLOSE) or not _BLANK_LINE.search(text):
        return {}
    return _get_joined_paragraphs(text, get_unambiguous_single_quoted_speech_spans(text, joins_paragraphs=True))


def _get_joined_speech_breaks(text):
    return sorted(end for parts in get_joined_single_quote_paragraphs(text).values() for _, end in parts[:-1])


def _crosses_joined_speech(breaks, start, stop):
    """A SYSTEM row cannot take both paragraphs of one speech, even if it keeps the outer marks."""
    at = bisect.bisect_left(breaks, start)
    return at < len(breaks) and breaks[at] < stop


BEFORE_DAMAGED_MARKS = _BEFORE_DAMAGED_MARKS
BEFORE_LABEL_DOUBTS = _BEFORE_LABEL_DOUBTS
_UNSET_READING = object()


def analyze_outer_quote_regions(text, initial_depth=0, allow_open_end=False, *, mixed_siblings=True,
                                unverified_continuation=False, initial_outer_opener=None, unmarked_start=False,
                                auto_quote_roles=True, previous_tail="", next_head="", enclosing_speech=None,
                                carried_cut_word_roles=False, single_turns=None, closes_later=True,
                                earlier_reading=_UNSET_READING, is_copy=False, before_post_carry=False,
                                before_asked_her=False, before_label_doubts=False, straight_close_ahead=False,
                                lexical_dash_singles=None, line_width=None, before_paragraph_join=False,
                                joins_paragraphs=False, follows_pair=False, reading_policy=None,
                                joined_breaks=()) -> ChunkAnalysis:
    """Split source into narrator/spoken regions using outer quote boundaries.

    Curly quotes may be nested. Some source dialogue also uses an inner opening
    curly quote but shares the paragraph's only closing mark with the outer
    quote; in that case the inner mark is treated as decoration, not a new
    nesting level. Quote delimiters are intentionally omitted from speakable
    text; a straight mark after a number is an inch mark, not a delimiter, and
    stays in the region.

    `earlier_reading` gives the reading from before #2928, #3784 and #3803. Only the Step 1 gate asks for the later
    one. Every other reader of the marks, a saved cut and a saved row keep the earlier one. `before_post_carry` gives
    the later reading as it was before #3787 and #3215, and `before_asked_her` as it was before #4305 and #4289.
    `before_paragraph_join` gives the reading from before #3191, #3245 and #4525. `before_label_doubts` gives any of these
    readings, or the current one, with the speaker names from before #4693 and #4696. Only a saved row asks for them, and for
    the two readings that `earlier_reading` can name instead (`BEFORE_LATER_MARKS`, `BEFORE_DAMAGED_MARKS`).
    With `joins_paragraphs` an earlier reading joins the speeches of #3191 too, for a part of a chunk that is read so.
    With `follows_pair` a double-quoted speech stands in front of that part.
    `line_width` is the wrap width of the whole chunk, for a caller that reads one part of it.
    `reading_policy` supplies an explicit immutable `QuoteReadingPolicy` without ambient state (#4785).
    """
    if reading_policy is not None:
        policy = coerce_quote_reading_policy(reading_policy)
        if earlier_reading is _UNSET_READING:
            earlier_reading = policy.earlier_reading
        before_post_carry = bool(before_post_carry or policy.before_post_carry)
        before_asked_her = bool(before_asked_her or policy.before_asked_her)
        before_label_doubts = bool(before_label_doubts or policy.before_label_doubts)
        before_paragraph_join = bool(before_paragraph_join or policy.before_paragraph_join)
        joins_paragraphs = bool(joins_paragraphs or policy.joins_paragraphs)
    elif earlier_reading is _UNSET_READING:
        earlier_reading = True
    context = dict(initial_depth=initial_depth, initial_outer_opener=initial_outer_opener,
                   allow_open_end=allow_open_end, unverified_continuation=unverified_continuation,
                   mixed_siblings=mixed_siblings, previous_tail=previous_tail, next_head=next_head,
                   unmarked_start=unmarked_start, enclosing_speech=bool(enclosing_speech),
                   carried_cut_word_roles=carried_cut_word_roles, single_turns=single_turns,
                   closes_later=closes_later, earlier_reading=earlier_reading, is_copy=is_copy,
                   straight_close_ahead=straight_close_ahead)
    if before_post_carry:
        context["before_post_carry"] = True
    if before_asked_her:
        context["before_asked_her"] = True
    if before_label_doubts:
        context["before_label_doubts"] = True
    if joined_breaks:
        context["joined_breaks"] = tuple(joined_breaks)
    is_current = joins_paragraphs or not (before_paragraph_join
                                          or earlier_reading or before_post_carry or before_asked_her)
    if not is_current:
        context["before_paragraph_join"] = True  # each older reading is from before it too
    if line_width is not None:
        context["line_width"] = line_width
    older_marks = earlier_reading if isinstance(earlier_reading, str) else None
    earlier_reading = bool(earlier_reading) and older_marks is None
    cut_prefix = cut_leading = ""
    pause_at_cut = (not initial_depth and previous_tail
                    and _LEADING_PAUSE_HALF.match(text) and _TRAILING_PAUSE_HALF.search(previous_tail))
    if auto_quote_roles is True:
        if pause_at_cut:
            cut_prefix, cut_leading = _get_pause_across_cut(previous_tail, text)
        carries_single = initial_depth == 1 and initial_outer_opener in _SINGLE_QUOTE_OPEN_CLOSE
        if single_turns is None and (cut_prefix or carries_single):
            # A caller without the whole plan. The iterator passes its own answer.
            single_turns = _get_chunk_turns(_get_single_turns(
                [text, next_head], before=previous_tail,
                opener=initial_outer_opener if carries_single else None, complete=not allow_open_end), 0, len(text))
        # A first turn that opens later in the chunk is another one (#3803). Then the search knows of none that runs in.
        if (carries_single and single_turns and single_turns[0][1] is not None
                and (earlier_reading or single_turns[0][0] <= 0)):
            return _get_single_turn_analysis(text, single_turns, context)
    single_turns = single_turns or ()
    if cut_prefix and enclosing_speech is None:
        enclosing_speech = _is_enclosing_cut_speech(previous_tail, cut_prefix, single_turns)
        context["enclosing_speech"] = enclosing_speech
    cut_closer = -1
    if cut_prefix.startswith(("«", "»")) and not enclosing_speech:
        opens = _get_reopened_turn_start(text, single_turns)
        if opens is not None:
            return _get_single_turn_analysis(text, single_turns, context, opens, len(cut_leading))
        if _has_worded_paired_quote(text[len(cut_leading):]):
            cut_closer = len(cut_leading) - 1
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
    carried_reopenings = ()

    def open_outer(at):
        nonlocal outer_open, outer_continuations, carried_until
        if initial_depth and carried_until == len(text):
            carried_until = at
        outer_open = at
        outer_continuations = []

    def close_outer(at):
        nonlocal outer_open, outer_continuations, carried_until, carried_reopenings
        if outer_open is not None:
            outer_pairs.append((outer_open, at, tuple(outer_continuations or ())))
        elif initial_depth and carried_until == len(text):
            carried_until = at
            carried_reopenings = tuple(outer_continuations or ())
        outer_closers.append(at)
        outer_open = None
        outer_continuations = []
    skip_digit_close = -1
    skip_until = -1  # consumed by line-dash dialogue or a nested term
    doubtful_close = -1
    nested_straight = False
    inner_terms = []
    unverified_split = unverified_continuation or unmarked_start
    carried_roles = auto_quote_roles is True and carried_cut_word_roles and initial_depth == 1
    # A deferred split can still contain proven speech. Record only the
    # unmarked words whose role a reply or a paste may choose.
    uncertain_start = 0 if unmarked_start and not carried_roles else None
    unresolved_cut = unmarked_start and not carried_roles
    carried_ranges = []
    local_restart = None
    interrupted_turn = None
    mismatched_opener = False
    crossed_paragraph = False
    unverified_dash = False  # dash line had interior break without tag evidence
    unpaired_opener = False  # stray mid-paragraph opening quote ignored without a repair
    reads_post_carry = not earlier_reading and not before_post_carry
    # Chinese and Japanese put no space between words, so a space or a line start beside a straight mark says nothing there.
    reads_line_marks = reads_post_carry and older_marks != BEFORE_LATER_MARKS
    reads_spacing = reads_line_marks and not _is_mostly_cjk_letters(text)
    reads_later_marks = False  # a rule of #3091, #3199 or #3200 read a mark, so a saved row needs the older reading
    reads_damage = reads_spacing and older_marks is None
    reads_damaged_marks = False  # the same for a rule of #3194, #4413, #4597 or #4603
    closes_carried = False  # a mark at the start of a paragraph ends the carried speech, as it does since #4329
    extra_closers = []  # each straight mark right behind the closer of a speech that starts no other one (`"Ready?""`)
    doubled_closers = set()  # each closer right in front of the one that ends its speech (`“Ready?””`)
    line_continuations = []  # each mark that a line of an open speech repeats
    reopened_at = -1  # the last mark that repeats the one of the open speech at the start of a paragraph
    unmarked_lead = -1  # the first mark behind a paragraph that starts without the mark of the open speech

    # One guillemet direction per text: an opposite-direction closer must not
    # be parsed as an opener (HIGH in the app-wide review). Decided by the
    # same function the source map uses, so the two cannot disagree.
    guillemet_open, guillemet_close = _get_guillemet_direction(text[cut_closer + 1:])
    if (carried_roles or enclosing_speech) and initial_outer_opener in ("«", "»"):
        # The turn that runs in settles it.
        guillemet_open, guillemet_close = ("«", "»") if initial_outer_opener == "«" else ("»", "«")
    openers = set(_CURLY_AND_JAPANESE_OPEN)
    closers = set(_CURLY_AND_JAPANESE_CLOSE)
    if guillemet_open:
        openers.add(guillemet_open)
        closers.add(guillemet_close)
    # A strong line dash can open a turn that contains quotes.
    # Weak -- still needs evidence from the whole book (#2447).
    dash_lines = {}
    dash_quote_marks = []
    dash_speeches = []
    dash_credit_ranges = []
    older_quote_first_dash_parts = []
    older_quote_first_dash_spans = {}
    dash_title_hint = False
    broken_dash_quote = False
    unverified_quote_ranges = []
    reply_ranges = []  # the same turns from their dash or mark on, without the narration above them
    # A lone padded « title », followed by a tag on a strong dash line,
    # can belong inside the speech. Auto cannot certify that turn.
    dash_title_start = None
    lone_title = guillemet_open == "«" and "»," in text and text.count("«") == text.count("»") == 1
    has_marks = any(mark in text for mark in QUOTE_MARKS)
    has_single = any(mark in text for mark in _SINGLE_QUOTE_OPEN_CLOSE)
    find_close = None
    wrapped_to = wrapped_at = -1
    wrapped_ranges = []  # each dash turn whose quotation closes on a later line, or that has a tag after a lone title
    doubtful_turns = {}  # dash -> the range that the reply decides, if the walk gets there outside a quotation
    cjk_quote_first_turns = {}
    extra_doubtful_ranges = {}  # dash -> [(start, end, speech_first), ...] for resumed clauses past a lone-title tag
    lines = list(_iter_dash_lines(text, weak_dash=False))
    # An apostrophe or a term (`— '97년에 태어났어.`, `— 어제 '기생충'을 봤어.`) shows no quoted speech for the dashes to pause beside.
    has_cjk = bool(lines) and (has_marks or has_single) and re.search(f"{_CJK_LETTER.pattern}|[「」『』]", text) is not None
    chunk_is_cjk = has_western_line = None
    cjk_single_spans = []
    if has_cjk and not has_marks:
        cjk_single_spans = _scan_single_quoted_speech_spans(text, mixed_siblings=mixed_siblings)[0]
        has_cjk = bool(cjk_single_spans) or _CJK_SINGLE_SPEECH.search(text) is not None
    cjk_single_index = 0
    paused = {}  # dash -> line end, for the lines that only single marks turn into a pause
    asks = False
    for line in lines:
        # A pause split at a chunk boundary can end here with a dash
        # followed by its closer. The dash belongs to the previous turn.
        if line.start() == 0 and pause_at_cut:
            continue
        dash_at = line.end() - len(line.group().lstrip(_HORIZONTAL_SPACE))
        if has_cjk:
            line_body = line.group(1)
            outside_line = _text_outside_nested_quotes(line_body)
            is_name_only = not _has_lower_case_word(outside_line)
            is_cjk_line = (_is_mostly_cjk_letters(outside_line)
                           or _CJK_STOP_BESIDE_QUOTE.search(line_body) is not None)
            if not is_cjk_line:
                # A Latin name does not make the line Western (`——Tom说：“走吧。”`, `——iPhone说“走吧。”`).
                # A Western sentence has separate lower-case words, and CJK prose keeps its
                # script punctuation, adjacency, brackets, or CJK-run density.
                has_cjk_letters = _CJK_LETTER.search(line_body) is not None
                has_cjk_frame = _CJK_LETTER.search(outside_line) is not None
                if has_cjk_letters and (is_name_only or _CJK_PADDED_NAME_TAG.fullmatch(outside_line)):
                    is_cjk_line = True
                elif is_name_only or has_cjk_frame:
                    if chunk_is_cjk is None:
                        chunk_is_cjk = (_is_mostly_cjk_letters(_text_outside_nested_quotes(text))
                                        or _is_mostly_cjk_letters(text))
                        has_western_line = _WESTERN_LINE.search(text) is not None
                    if has_cjk_frame:
                        is_cjk_line = (
                            _is_cjk_pause_dash_line(line_body, outside_line, chunk_is_cjk and is_name_only)
                            or _is_quotation_framed_by_cjk(line_body, chunk_is_cjk, has_western_line))
                    else:
                        is_cjk_line = chunk_is_cjk or (
                            not any(map(str.isalpha, outside_line))
                            and ("「" in line_body or "『" in line_body))
            if is_cjk_line and not is_name_only and _has_explicit_dash_tag(text, dash_at + 1, line.end()):
                is_cjk_line = False
            if is_cjk_line and not has_marks and _SINGLE_OPENER_ON_LINE.search(line_body):
                # Do not hand a dash line to unadopted single marks closed before non-CJK text (`——‘走吧。’Tom说。`).
                while cjk_single_index < len(cjk_single_spans) and cjk_single_spans[cjk_single_index][0] < dash_at:
                    cjk_single_index += 1
                adopted_on_line = (cjk_single_index < len(cjk_single_spans)
                                   and cjk_single_spans[cjk_single_index][3] <= line.end())
                if not adopted_on_line:
                    if not _has_unspaced_closer(line_body):
                        is_cjk_line = False
                    else:
                        first = line_body.lstrip(_HORIZONTAL_SPACE + "\u3000")
                        match = _CJK_SINGLE_SPEECH.match(first)
                        # A glued reporting tag can leave the quote unpaired in the scan. Let the reply
                        # locate the tag while keeping the first words spoken, including in saved turns.
                        if (match and match["tagged_close"]
                                and match["tagged_close"] == _SINGLE_QUOTE_OPEN_CLOSE.get(first[0])
                                and _CJK_LETTER.match(first, match.end())
                                and not _CJK_NAMING_TAG.match(first, match.end())):
                            doubtful_turns[dash_at] = (dash_at, line.end())
                            opener = line.end() - len(first)
                            closer = opener + match.start("tagged_close")
                            cjk_quote_first_turns[dash_at] = (opener, opener + 1, closer, closer)
            if is_cjk_line:
                # Chinese, Japanese and Korean mark speech with quotation marks.
                # A line dash there is a pause (`——他说：“走吧。”`), so the marks decide.
                if not has_marks:
                    paused[dash_at] = line.end()
                    asks = asks or (_SINGLE_OPENER_ON_LINE.search(line_body) is None
                                    and line_body.rstrip().endswith(("?", "!", "？", "！")))
                continue
        if dash_at < wrapped_to:
            # This dash is inside a quotation from an earlier dash line.
            doubtful_turns[wrapped_at] = wrapped_ranges[-1]
            continue
        if has_marks and any(mark in _PAIRED_QUOTE_CHARS for mark in line.group()):
            find_close = find_close or _get_nested_quote_matcher(text)
            wrapped = _get_wrapped_quote(text, dash_at + 1, line.end(), find_close,
                                         open_end=allow_open_end and line is lines[-1])
            if wrapped:
                # The quote walk keeps a quotation that closes on a later
                # line whole. Its marks settle the turn only when it is the
                # first thing said.
                opener, wrapped_to = wrapped
                wrapped_at = dash_at
                stop = text.find("\n", wrapped_to)
                wrapped_ranges.append((dash_at, len(text) if stop < 0 else stop))
                if (text[dash_at + 1:opener].strip(_HORIZONTAL_SPACE)
                        or wrapped_to == len(text) and _BLANK_LINE.search(text, line.end())):
                    doubtful_turns[dash_at] = wrapped_ranges[-1]
                continue
        if lone_title and re.search(rf"\S[{_HORIZONTAL_SPACE}]+«[{_HORIZONTAL_SPACE}]"
                                    rf".*[{_HORIZONTAL_SPACE}]»,[{_HORIZONTAL_SPACE}]+\S", line.group(1)):
            dash_title_start = dash_at
            parts = _get_dash_line_reading(text, dash_at + 1, line.end())[0]
            if len(parts) >= 2 and parts[0][0] == "SPOKEN" and parts[1][0] == "NARRATOR":
                # The tag after the title proves a dialogue turn. The padded
                # marks do not certify its split, so the reply decides the
                # words before the tag (and any resumed speech clause after it),
                # leaving the reporting tag itself as narration.
                # A credit has no tag and stays narration.
                wrapped_ranges.append((dash_at, line.end()))
                doubtful_turns[dash_at] = (dash_at, parts[1][1])
                if len(parts) > 2:
                    extra_doubtful_ranges[dash_at] = [
                        (parts[i - 1][2], part_end, False)
                        for i, (role, _part_start, part_end) in enumerate(parts[2:], 2)
                        if role == "SPOKEN"
                    ]
        else:
            dash_lines[dash_at] = line.end()
    if paused and (dash_lines or asks):
        # Dash dialogue quotes words in single marks too (`— 엄마가 '빨리 와'라고 했어.`). One dialogue turn or a question
        # without marks shows that the dashes open speech, so none of them is a pause.
        for dash_at in paused:
            doubtful_turns.pop(dash_at, None)
            cjk_quote_first_turns.pop(dash_at, None)
        dash_lines, paused = dict(sorted({**dash_lines, **paused}.items())), {}
    elif len(paused) > 1:
        # Multiple dash lines without double marks or a question may still be dash dialogue;
        # do not promote one line's glued quote into a chunk-wide single-quote region.
        for dash_at in paused:
            doubtful_turns.pop(dash_at, None)
            cjk_quote_first_turns.pop(dash_at, None)
    dash_readings = {}
    tagged = {}
    dash_speeches_by_opener = {span[0]: span for span in (lexical_dash_singles or {}).values() if span}
    dash_turns = len(dash_lines) + len(paused)
    if dash_lines and (has_marks or has_single):
        # A dash inside an enclosing quote cannot establish the convention
        # for a line outside it.
        pairs = _paired_quote_intervals(text, 0, len(text), unpaired=[]) if has_marks else []
        single_spans = (
            _scan_single_quoted_speech_spans(
                text, mixed_siblings=mixed_siblings, joins_paragraphs=is_current, follows_pair=follows_pair)[0]
            if has_single else ())
        if single_spans:
            pairs = sorted([*pairs, *((span[0], span[3]) for span in single_spans)])
        if pairs:
            reach = -1
            pair_index = 0
            kept = {}
            for at, end in dash_lines.items():
                while pair_index < len(pairs) and pairs[pair_index][0] < at:
                    reach = max(reach, pairs[pair_index][1])
                    pair_index += 1
                if at < reach:
                    continue
                kept[at] = end
            dash_lines = kept
        if dash_lines and single_spans:
            # A single-quoted speech that opens on a dash line and closes on a
            # later line stays whole, like `_get_wrapped_quote` for paired marks.
            span_index = 0
            span_count = len(single_spans)
            wrapped_to_s = wrapped_at_s = -1
            kept = {}
            for at, end in dash_lines.items():
                if at < wrapped_to_s:
                    doubtful_turns[wrapped_at_s] = wrapped_ranges[-1]
                    continue
                while span_index < span_count and single_spans[span_index][0] <= at:
                    span_index += 1
                wrapped_single = None
                probe = span_index
                while probe < span_count and single_spans[probe][0] < end:
                    if single_spans[probe][3] >= end:
                        wrapped_single = (single_spans[probe][0], single_spans[probe][3])
                        break
                    probe += 1
                if wrapped_single is not None:
                    opener, wrapped_to_s = wrapped_single
                    wrapped_at_s = at
                    stop = text.find("\n", wrapped_to_s)
                    wrapped_ranges.append((at, len(text) if stop < 0 else stop))
                    if text[at + 1:opener].strip(_HORIZONTAL_SPACE):
                        doubtful_turns[at] = wrapped_ranges[-1]
                    continue
                kept[at] = end
            dash_lines = kept
        if dash_lines and (has_marks or single_spans):
            check_singles = auto_quote_roles is False and not lexical_dash_singles
            singles = get_unambiguous_single_quoted_speech_spans(text) if single_spans and check_singles else ()
            dash_readings, undecided, resumed, tagged = _get_dash_turns(
                text, dash_lines, wrapped_ranges, allow_open_end=allow_open_end, single_spans=single_spans,
                single_speeches=singles, lexical_singles=lexical_dash_singles or (),
                defer_unsettled_singles=check_singles)
            doubtful_turns.update(undecided)
            extra_doubtful_ranges.update(resumed)
            dash_lines = {at: end for at, end in dash_lines.items() if at in dash_readings}
    # The marks settled these turns before single quotation marks counted beside a dash (#3067).
    released_dash_turns = not has_marks and len(dash_lines) < dash_turns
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
    first_blank_line = _BLANK_LINE.search(text)  # each dash line asks (#3926)
    paragraph_span = [-1, -1, -1, ""]  # [searched from, paragraph end, rstripped end, next nonspace char]
    close_positions = {}

    def paragraph_end_after(start):
        """-> the offset of the first blank line at or after `start`, or len(text).

        A search from an earlier offset that found its blank line at or after
        `start` gives the same answer: no blank line starts in between.
        """
        if not paragraph_span[0] <= start <= paragraph_span[1]:
            found = _BLANK_LINE.search(text, start)
            end = len(text) if found is None else found.start()
            trim = end
            while trim > start and text[trim - 1].isspace():
                trim -= 1
            after = _NON_WHITESPACE.search(text, end) if end < len(text) else _NON_WHITESPACE.search(next_head)
            paragraph_span[:] = [start, end, trim, "" if after is None else after[0]]
        return paragraph_span[1]

    def mark_positions(closer):
        if closer not in close_positions:
            close_positions[closer] = [at for at, mark in enumerate(text) if mark == closer]
        return close_positions[closer]

    def closers_after(index, count, closer="”"):
        """Return up to count matching offsets in this paragraph."""
        positions = mark_positions(closer)
        end = paragraph_end_after(index + 1)
        at = bisect.bisect_right(positions, index)
        return [pos for pos in positions[at:at + count] if pos < end]

    deferred_reopening = False

    def defer_paragraph_role(index, end, *, keep_open=False):
        nonlocal deferred_reopening
        # Only the unmarked words can take either role. An independent
        # turn or its tag must still pass the ordinary quote checks.
        if single_openers and any(at in single_openers for at in range(index + 1, end)):
            return False
        for found in _PAIRED_MARK_RE.finditer(text, index + 1, end):
            if not _is_inch_mark(text, found.start(), found[0]):
                return False
            # At depth one the walk would consume the inch mark as a closer.
            keep_open = False
        if not keep_open:
            # A saved run could have kept this paragraph in the carried
            # speech. Only the checkpoint reader asks for that older split.
            deferred_reopening = True
            if before_post_carry:
                return True
        unverified_quote_ranges.append((index + 1, end))
        reply_ranges.append((index + 1, end, False))
        return keep_open

    def check_straight_reopening(index, mark):
        nonlocal reads_damaged_marks
        if not _is_paragraph_continuation_opener(text, index):
            return False
        if outer_opener is not None or initial_outer_opener not in (None, mark):
            return True
        if not reads_post_carry and not _is_straight_opener_shaped(text, index):
            return True  # Before #4329 each mark at the start of a paragraph repeated the one of the open speech.
        # A cut can put the carried closer at the start of the chunk (#4329).
        after_mark = text[index + 1:index + 3]
        if (after_mark[:1] in (",", ".")
                and (len(after_mark) == 1 or after_mark[1].isspace())):
            if _SPACED_ELLIPSIS.match(text, index + 1) is None:
                return False
            end = paragraph_end_after(index + 1)
            if _get_straight_term_close(text, index, end) is not None:
                return True
            # A later opener cannot prove that this paragraph is speech.
            if end == len(text) and not allow_open_end:
                return False
            # Keep the depth for a closer beyond a cut. With another
            # opener, only the fallback for an unfinished clause stays open.
            if end == len(text):
                tail = mark + next_head
                blank = _BLANK_LINE.search(tail)
                if (straight_close_ahead
                        or _get_straight_term_close(tail, 0, blank.start() if blank else len(tail)) is not None):
                    return defer_paragraph_role(index, end, keep_open=True)
                following = _NON_WHITESPACE.search(next_head)
            else:
                following = _NON_WHITESPACE.search(text, end)
            reopen = following is not None and following[0] == mark and not _QUOTED_CLAUSE_END.search(previous_tail)
            return defer_paragraph_role(index, end, keep_open=reopen)
        if _is_straight_opener_shaped(text, index):
            return True
        end = paragraph_end_after(index + 1)
        body = text[index + 1:end].strip()
        if body[:1] in _SINGLE_QUOTE_MARKS:
            # A hair space can join closing marks too. A third opening mark or
            # the inner double closer needs the ordinary paired-mark checks.
            if (after_mark == "\u200a" + body[0]
                    and (body[0] != "’" or body[1:2].isalnum())
                    and mark + "\u200a’" not in body
                    and mark + "\u200a'" not in body):
                if not body.startswith("\u200a" + mark, 1):
                    return True
                # The third mark can start a turn in the nested one. The next paragraph shows that the speech goes on
                # if the marks behind the first one pair (#4413).
                third = index + len(after_mark) + 2
                if (reads_damage and is_opener(third) and text.count(mark, third, end) % 2 == 0
                        and paragraph_span[3] == mark):
                    reads_damaged_marks = True
                    return True
            # Only a settled turn at the very start can be the nested speech.
            # A leading apostrophe or a quoted label can follow a real closer.
            turns, runs_on = [], False
            if body[0] in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(body, 0):
                turns = _get_single_turns([body])
                # A turn without a closer shows that the paragraph goes on behind the cut (#4413).
                runs_on = reads_damage and end == len(text) and allow_open_end and bool(turns) and turns[-1][1] is None
                if runs_on and len(turns) == 1:
                    body += " " + next_head
                    turns = _get_single_turns([body])
            if turns and turns[0][0] == 0 and turns[0][1] is not None:
                _, close, _, sure = turns[0]
                if sure and _get_straight_term_close(text, index, end) is not None:
                    return True
                # A new turn can follow a label, even a punctuated one.
                # Only the clause beside the quotation describes it.
                tail = body[close + 1:close + 1 + _AUTO_BOUND_CONTEXT]
                clause = _AUTO_CLAUSE_STOP.split(tail, maxsplit=1)[0]
                speech = is_speech_shaped_single_span(body, (0, 1, close, close)) or _is_quote_reporting_tag(tail)
                if sure and speech and not _AUTO_WRITTEN_VETO.search(clause):
                    after = _NON_WHITESPACE.search(text, end) if end < len(text) else _NON_WHITESPACE.search(next_head)
                    if (after and after[0] == mark) or (end == len(text) and straight_close_ahead):
                        return True
                    if runs_on:
                        reads_damaged_marks = True
                        return True
        # In a spaced pair like " Bonjour " the next mark has inner padding
        # too. Leave later pairs intact if they already balance without this mark.
        following = [at for at in range(index + 1, end) if text[at] == mark and not _is_inch_mark(text, at, mark)]
        said = text[index + 1:following[0] if following else end]
        if reads_damage and body and get_term_close_across_cut(index, mark, end) and not _is_quote_reporting_tag(said):
            # The next mark can only close, so this one has to open, also with a space behind it (#4413).
            reads_damaged_marks = True
            return True
        if not following and body:
            # A padded dialogue can reopen in consecutive paragraphs before
            # its final closer. Require a padded opener on both sides.
            left = previous_tail.lstrip()[:2]
            right = (text[end:] if end < len(text) else next_head).lstrip()[:2]
            if right.startswith(mark) and right[1:].isspace():
                if left.startswith(mark) and left[1:].isspace():
                    return not (body[0].islower() and _QUOTED_CLAUSE_END.search(previous_tail)
                                and _is_quote_reporting_tag(body, inside_speech=True))
                if (at := previous_tail.rfind(mark)) >= 0 and previous_tail[at + 1:at + 2].isspace():
                    return defer_paragraph_role(index, end)
        if len(following) % 2 == 0 or not text[following[0] - 1].isspace():
            return False
        after = following[0] + 1
        return after == len(text) or not text[after].isalnum() or _CJK_LETTER.match(text, after) is not None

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

    def line_start(at):
        while at and text[at - 1] in _HORIZONTAL_SPACE + "\u3000":
            at -= 1
        return at

    line_layout = []  # [_get_line_layout(text)], read once

    def breaks_line_on_purpose(start, index):
        """Does this line start because the speech goes on, and not because a wrap put the mark there?

        A hard wrap fills a line, so the first word of the next one did not fit there. A verse line ends early, and a
        signature can move in. A reporting tag before the break means that the open speech lost its closer.
        """
        if not line_layout:
            line_layout.append(_get_line_layout(text))
        above, width = line_layout[0]
        if line_width is not None:
            width = line_width
        length, indent = above.get(index, (width, 0))
        if (width and (word := _WORD.match(text, index)) and length + 1 + len(word[0]) > width
                and index - line_start(index) <= indent):
            return False
        clauses = (text[stop.end():index] for stop in _AUTO_CLAUSE_STOP.finditer(
            text, max(start + 1, index - _AUTO_BOUND_CONTEXT), index))
        return not any(map(_is_reporting_clause, clauses))

    line_reopenings = set()
    wrapped_terms = {}  # the mark that starts a line and can open a term inside the speech -> the end of that term

    def check_line_reopening(index, mark):
        """Does this mark repeat the one of the open speech on another line, as the dialogue map reads it (#2947)?

        A pair of marks that can also be a term goes into `wrapped_terms`.
        """
        def is_line_opener(at):
            line = line_start(at)
            return line > 0 and text[line - 1] in "\r\n" and is_opener(at)

        if index in line_reopenings:
            return True
        start = max(reopened_at, -1 if outer_open is None else outer_open)
        # The speech has to show its mark earlier in this paragraph. A paragraph without it can be narration (#3200).
        if (start < 0 or index >= paragraph_end_after(start + 1) or not is_opener(start)
                or not is_line_opener(index) or not breaks_line_on_purpose(start, index)):
            return False
        end = paragraph_end_after(index + 1)
        lines, at = [index], text.find(mark, index + 1, end)
        while at >= 0 and is_line_opener(at):
            lines.append(at)
            at = text.find(mark, at + 1, end)
        if len(lines) == 1 and at >= 0:
            # A hard wrap can also put a quoted term at the start of one line. The speech around a term goes on behind it.
            # A tag that the list does not know looks the same, so the model decides.
            if not _is_straight_closer_shaped(text, at):
                return False
            positions = mark_positions(mark)
            end_at = bisect.bisect_left(positions, end)
            if paragraph_span[3] == mark:
                after = text.find(mark, at + 1, end)
                tail = text[at + 1:end if after < 0 else after]
                if tail.strip() and not _is_quote_reporting_tag(tail) and positions[end_at - 1] + 1 < paragraph_span[2]:
                    if after < 0:
                        wrapped_terms[index] = at + 1
                    return False
            elif (end_at - bisect.bisect_right(positions, at)) % 2:
                return False  # a mark would stay without a partner, so a speech inside this speech starts the line
        line_reopenings.update(lines)
        return True

    def is_opener(at):
        return _is_straight_opener_shaped(text, at) and not _is_straight_closer_shaped(text, at)

    def get_term_close_across_cut(index, mark, end):
        """-> whether the next mark up to `end`, also behind a cut, can only close, and has no opener of another kind (`»Ja,"`)."""
        head, close = text, _get_straight_term_close(text, index, end)
        if end == len(text) and text.find(mark, index + 1, end) < 0:
            head = text[index:end] + " " + next_head
            blank = _BLANK_LINE.search(head, end - index - 1)
            index, close = 0, _get_straight_term_close(head, 0, blank.start() if blank else len(head))
        return close is not None and not any(char in QUOTE_MARKS for char in head[index + 1:close])

    def is_extra_closer(index, mark):
        """Is this straight mark a second closer of the speech that ends right in front of it (#4597)?"""
        if (not reads_damage or not (index - 1 in outer_closers[-1:] or index - 1 in extra_closers[-1:])
                or _is_straight_opener_shaped(text, index)):
            return False
        end, after = paragraph_end_after(index + 1), _NON_WHITESPACE.search(text, index + 1)
        if after and after.start() > end:
            # At the end of its paragraph the mark can be the lost opener of the next one.
            end = paragraph_end_after(after.start())
        return not get_term_close_across_cut(index, mark, end)

    def get_cited_end(index, mark, is_carried):
        """-> the end of a quotation in a speech that its paragraph leaves open, or None (#4603).

        The next paragraph repeats the mark. So the speech goes on there around the quotation, or it lost its closer in
        front of it. The quotation is speech in both readings, and the reply decides about the words beside it.
        """
        start = max(reopened_at, -1 if outer_open is None else outer_open)
        if not reads_damage or (start < 0 and not is_carried) or not is_opener(index):
            return None
        end = paragraph_end_after(start + 1)
        # A repeated outer mark followed by a hair-spaced single opener also
        # identifies a nested paragraph. Its paired inner double marks do not
        # end the outer speech when there is no following paragraph to check.
        nested_paragraph = reopened_at >= 0 and text.startswith(mark + "\u200a‘", reopened_at)
        close = (_get_straight_term_close(text, index, end)
                 if index < end and (paragraph_span[3] == mark or nested_paragraph) else None)
        positions = mark_positions(mark)
        if close is None or not (bisect.bisect_left(positions, end) - bisect.bisect_right(positions, index)) % 2:
            return None
        clauses = [stop.end() for stop in _AUTO_CLAUSE_STOP.finditer(text, max(start + 1, index - _AUTO_BOUND_CONTEXT), index)]
        tag = next((at for at in clauses if _is_reporting_clause(text[at:index])), None)
        if tag is None:
            tag = next((at for at in reversed(clauses) if text[at - 1] in _SENTENCE_END and text[at:index].strip()), index)
        after = text.find(mark, close + 1, end)
        carried_ranges.extend(found for found in ((tag, index), (close + 1, end if after < 0 else after))
                              if any(map(str.isalnum, text[found[0]:found[1]])))
        return close + 1

    def is_unverified_boundary(position):
        return crossed_paragraph or _is_reopen_after_attribution(text, position, at_boundary=True)

    def is_missing_close(index, mark):
        nonlocal reads_damaged_marks
        if depth != 1 or not current:
            return False
        last = next((part[-1] for part in reversed(current) if part and not part.isspace()), "")
        if mark == "“" and last in _SENTENCE_END and text[index - 1].isspace():
            return True  # English run-on speech (#624).
        # Auto can't check a single-quoted turn beside a closer that is only inferred, so a carried speech stays open there.
        carried_mark = initial_outer_opener if reads_damage and mark == "“" and not _all_single_spans else None
        speech_mark = outer_opener or carried_mark
        if mark != speech_mark or mark not in "“「『«»":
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
        elif last not in _SENTENCE_END or (mark == "“" and last not in "。！？" and not reads_damage):
            return False
        starts_speech = has_local_speech_pair(index, mark)
        reads_damaged_marks |= starts_speech and mark == "“" and last not in "。！？"
        return starts_speech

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
        text, mixed_siblings=mixed_siblings, joins_paragraphs=is_current, follows_pair=follows_pair)
    closed, single_speeches, open_ranges = {}, [], []
    # The half of a pause at the chunk's edge (`He said ‘…`) is no speech. Where it holds the only single quotation mark
    # that opens anything, `_get_cut_pause_analysis` reads it.
    half = len(_get_pause_across_cut(text, next_head)[0]) if allow_open_end and not _all_single_spans else 0
    if (auto_quote_roles is True and not is_copy and not initial_depth and not earlier_reading
            and (_all_single_spans or _failed_single_ranges or _PADDED_SINGLE_OPENER.search(text))
            # The search would take such a closer for an apostrophe or for an opener.
            and not _has_unspaced_closer(text) and not _GERMAN_SINGLE_QUOTE.search(text)
            and not (half and [start for start, _ in _failed_single_ranges] == [len(text) - half])):
        found = {span[0]: span[3] for span in _all_single_spans}
        closed, single_speeches, open_ranges = _get_single_speeches(
            text, _get_single_turns([text], complete=not allow_open_end, scanned=found), allow_open_end, next_head)
        pieces = {start: (end, True) for start, end in closed.items()}
        for start, end, reopened in single_speeches:
            for at in (start, *reopened):
                if at not in closed:
                    stop = next(_iter_single_quote_paragraph_ends(text, at + 1, end), None)
                    pieces[at] = stop.start() if stop else end, False
        pieces.update({start: (stop, False) for start, stop, *_ in open_ranges if found.get(start, stop) >= stop})
        if pieces:
            # The search reads around the quoted pauses, so the scan has to know them.
            pieces = {**{start: (end, True) for start, end in _iter_single_pauses(text)}, **pieces}
        (_all_single_spans, _failed_single_ranges, _ambiguous_single_marks,
         _elision_single_spans, _settled_single_levels) = _scan_single_quoted_speech_spans(
            text, mixed_siblings=mixed_siblings, pieces=pieces, joins_paragraphs=is_current, follows_pair=follows_pair)
        # The search has read every mark in these speeches, so the scan's doubt about one of them is settled.
        get_read_reach = get_range_reach([*closed.items(), *((start, end) for start, end, *_ in (*single_speeches, *open_ranges))])
        _ambiguous_single_marks = [mark for mark in _ambiguous_single_marks if mark > get_read_reach(mark + 1)]
        if is_current:
            # The scan has found the closer of these speeches behind a blank line (#3191), so no part of them is open.
            joined = _get_joined_paragraphs(text, _all_single_spans)
            open_ranges = [found for found in open_ranges if found[0] not in joined]
    unresolved_sibling, confirmed = (False, [])
    if mixed_siblings and not initial_depth:
        unresolved_sibling, confirmed = _get_mixed_sibling_evidence(text, _all_single_spans)
    adopted_single_spans = _get_adopted_single_quote_spans(
        text, _all_single_spans, _failed_single_ranges, confirmed)
    if cjk_quote_first_turns:
        adopted_single_spans = sorted([*adopted_single_spans, *cjk_quote_first_turns.values()])
    single_ranges = [*((start, end) for start, end, _ in single_speeches), *((start, stop) for start, stop, *_ in open_ranges),
                     *((span[0], span[3] + 1) for span in _all_single_spans)]
    if (single_speeches or open_ranges) and _has_paired_quote_outside(text, single_ranges):
        # Double quotes outside single-quoted speech can be the speech marks of this chunk. A speech without a closer is
        # none then. Beside a quoted word (`[Skill “Dash” acquired.]`) a paragraph without a quotation is left to the reply.
        get_single_reach = get_range_reach(single_ranges)
        double_ranges, unclosed_doubles = _get_double_quoted_ranges(text)
        if any(start >= get_single_reach(start) for start, end in [
                *unclosed_doubles, *(found for found in double_ranges if _QUOTED_CLAUSE_END.search(text, *found))]):
            open_ranges = []
        open_ranges = [found for found in open_ranges
                       if not found[3] and not _contains_paired_quote(text, found[0] + 1, found[1])]
        single_speeches = [speech for speech in single_speeches if (speech[2] or speech[:1])[-1] in closed]
    # A range whose single-quote nesting could not be resolved is uncertain
    # when a paired quote sits inside it and the chunk does not already pair
    # quotes outside it: the analysis cannot tell whether that pair is the
    # chunk's outer convention or inner speech, so nothing may be certified
    # (#2331 review 3). The outside check ignores the failed range and the
    # spans the analysis adopted, so a targeted chunk that also has an
    # unresolvable range is uncertain (`‘He said “run”,’ she said. ‘Then she
    # said “go”`), while a double-quoted book whose prose has a stray straight
    # apostrophe keeps main's analysis (#2331 review 4).
    uncertain_starts = [
        start for start, end in _failed_single_ranges
        if _is_plausible_uncertain_opener(text, start)
        and _contains_paired_quote(text, start, end)
        and not _has_paired_quote_outside(
            text, [(start, end)]
            + [(span[0], span[3] + 1) for span in adopted_single_spans])]
    # The check of every word can leave an open range to the reply, and the rest of the chunk is certain (#3784).
    get_open_reach = get_range_reach([(start, stop) for start, stop, *_ in (*single_speeches, *open_ranges)])
    only_open = bool(uncertain_starts) and all(start < get_open_reach(start + 1) for start in uncertain_starts)
    uncertain_single = bool(uncertain_starts) and not only_open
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

    label_hints, once_names = set(), {}  # opener: did the name take a region of its own away?

    def flush(*, opening=None):
        nonlocal pending_source_label
        raw = "".join(current)
        part = raw.strip()
        if part:
            entry = {"type": "SPOKEN" if depth else "NARRATOR", "text": part}
            if depth and outer_open in dash_speeches_by_opener:
                entry["dash_single"] = True
            if depth and pending_source_label:
                opener, name, prefix, lead = pending_source_label
                cue = text, opener, index, name, lead, part, previous_tail, next_head
                if _is_source_label(*cue, before_label_doubts=before_label_doubts):
                    entry["source_label"] = name
                    if prefix:
                        regions[-1]["text"] = prefix
                    else:
                        regions.pop()
                elif earlier_reading and _is_source_label(*cue, before_label_doubts=True):
                    # The cuts have the earlier reading. It took such words for a name, so the marks still settle them there.
                    once_names[opener] = not prefix
                elif (index < len(text) or not earlier_reading and not before_label_doubts
                      and _is_doubted_open_label(name, lead, opener, previous_tail, text[opener])):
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

    def open_after_missing_close(index):
        nonlocal unverified_split, unresolved_cut, crossed_paragraph, unverified_continuation, saw_quote
        flush()
        open_outer(index)
        repairs.append({"code": "inferred_missing_close_quote", "position": index})
        unverified_split |= is_unverified_boundary(index)
        unresolved_cut = False
        crossed_paragraph = False
        unverified_continuation = False
        saw_quote = True

    # The depth before each character, kept only when the scan settled a
    # term on a pair it read as enclosing (see below).
    depth_trace = [] if _settled_single_levels else None
    for index, char in enumerate(text):
        if depth_trace is not None:
            depth_trace.append(depth)
        if index < skip_until or index == skip_digit_close:
            continue
        if index == cut_closer:
            current.append(char)
            continue
        if (uncertain_start is not None and char in _PAIRED_QUOTE_CHARS
                and not (index == 0 and (initial_outer_opener, char) in _PAIRED)
                and index not in german_inches
                and not _is_inch_mark(text, index, char, bool(depth), opener=outer_opener)):
            # Each interrupted turn adds a level. A title in another
            # style between turns does not close the interrupted speech.
            restart_depth = depth == 1 or interrupted_turn == (char, depth)
            if index > uncertain_start:
                unmarked_lead = index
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
        if not depth and index in doubtful_turns:
            unverified_quote_ranges.append(doubtful_turns[index])
            reply_ranges.append((index, doubtful_turns[index][1],
                                 index == dash_title_start
                                 or index in cjk_quote_first_turns
                                 or _is_quote_first_speech(text, index, doubtful_turns[index][1])))
            for extra_start, extra_end, extra_first in extra_doubtful_ranges.get(index, ()):
                unverified_quote_ranges.append((extra_start, extra_end))
                reply_ranges.append((extra_start, extra_end, extra_first))
        if not depth and index in dash_lines:
            flush()
            line_end = dash_lines[index]
            parts, ambiguous, _, tails, nested = (
                dash_readings.get(index) or _get_dash_line_reading(text, index + 1, line_end))
            # A narrator row can join the tag and its action. Only the
            # continuation can be spoken. Keep both limits for saved rows.
            comma_tags = {}
            for tag_start, tail_start, tail_end in get_dash_comma_tails(text, parts, nested):
                unverified_quote_ranges.append((tag_start, tail_end))
                reply_ranges.append((tail_start, tail_end, False))
                comma_tags[tail_start] = tag_start
            if nested is None:
                tail, end = tails[0]
                word = _ROW_PLACEMENT_WORDS.search(text, index + 1, end)
                low = max(tail, word.end()) if word else tail
                if low < end:
                    unverified_quote_ranges.append((low, end))
                else:
                    broken_dash_quote = True
                reply_ranges.append((index, end, True))
            if nested:
                # A credit, or a title in the narrator's clause (`— Go, — said Jo, reading “Emma.”`).
                # A later ambiguous dash leaves earlier narrator marks intact.
                credit_end = (line_end if auto_quote_roles is True or not ambiguous
                              else min((start for start, _ in tails), default=index))
                nested_idx = 0
                nested_count = len(nested)
                for role, p_start, p_end in parts:
                    while nested_idx < nested_count and nested[nested_idx][0] < p_start:
                        nested_idx += 1
                    stop = min(p_end, credit_end)
                    if nested_idx < nested_count and nested[nested_idx][1] <= stop:
                        # A deferred action can contain a title even though the speaker map keeps it spoken.
                        if role == "NARRATOR":
                            dash_credit_ranges.append((p_start, stop))
                        elif p_start in comma_tags:
                            dash_credit_ranges.append((comma_tags[p_start], stop))
            if nested is None or nested:
                dash_quote_marks.extend(at for at in range(index, line_end) if text[at] in _PAIRED_QUOTE_CHARS)
            # A new tag split must not certify a hard-wrapped speech as
            # narration on its second physical line, even in another turn.
            if len(parts) > 1 or nested:
                split_dash = True
            # A credit seldom has a final stop. It is narration, so the line below it is no wrapped speech.
            if parts and line_end < len(text) and parts != [("NARRATOR", index, line_end)]:
                last = text[index:line_end].rstrip()[-1]
                if (nested and last in _PAIRED_CLOSERS
                        and parts[-1] == ("SPOKEN", *nested[-1])):
                    # A closed quotation ending in a sentence stop finishes its speech on this line.
                    inner_last = _get_inner_stop(text, *nested[-1])
                    if inner_last in _SENTENCE_END:
                        last = inner_last
                following = line_end + 1
                while following < len(text) and text[following] in _HORIZONTAL_SPACE:
                    following += 1
                # In a chunk whose paragraphs are separated by blank lines, a
                # text line directly under a dash line is a wrap, whatever
                # punctuation ends the dash line.
                if ((last not in _SENTENCE_END or first_blank_line)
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
            if ambiguous and nested is not None:
                unverified_dash = True
            if older := _get_older_quote_first_dash_parts(text, index, line_end, parts, nested):
                older_parts, older_span = older
                older_quote_first_dash_parts.append((len(regions), older_parts))
                older_quote_first_dash_spans[len(dash_speeches)] = older_span
            # The model may label any part SYSTEM. Its exact text excludes
            # the dialogue separators, but keeps literal punctuation.
            gap_start = index
            for part_type, part_start, part_end in parts:
                for i in range(gap_start, part_start):
                    dialogue_dashes.extend(range(i, i + _get_dash_mark(text, i)[0]))
                if part_type == "SPOKEN" and part_end > part_start:
                    # Keep the exact half-open body `[body_start, part_end)` and
                    # any leading dialogue dash run before it, without borrowing a
                    # preceding comma or the character at `part_end`.
                    body_start = part_start
                    while body_start < part_end and text[body_start] in "—–":
                        dialogue_dashes.append(body_start)
                        body_start += 1
                    dash_start = dialogue_dashes[-1] if dialogue_dashes and dialogue_dashes[-1] >= gap_start else body_start
                    while dash_start > gap_start and text[dash_start - 1] in "—–":
                        dash_start -= 1
                    if body_start < part_end:
                        dash_speeches.append((dash_start, part_end - 1, DashSpeech(body_start)))
                gap_start = part_end
                part_text = text[part_start:part_end].strip()
                if part_text:
                    regions.append({"type": part_type, "text": part_text})
                    saw_quote = True
            # A lone title without a dash separating the reporting clause
            # keeps its Auto hint (#3076). The marks still belong to this
            # turn, so a reply cannot invert it around the title.
            if (auto_quote_roles is True and nested and len(nested) == 1
                    and dialogue_dashes and index <= dialogue_dashes[-1] < nested[0][0]
                    and text[nested[0][0]] == "«"):
                a, b = nested[0]
                if ((parts[0][1] == a and text[b - 2] == " "
                     and _get_inner_stop(text, a, b) in ("!", "?")
                     and len(parts) > 1
                     and _AUTO_HINT_LATER_SPEECH_VERB.search(text[parts[1][1]:parts[1][2]]) is not None)
                        or _is_auto_quote_hint(text, a, b - 1, soft_marks=not earlier_reading)):
                    dash_title_hint = True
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
            if joined_breaks and index in joined_breaks:
                current.append(blank.group())
                skip_until = blank.end()
                continue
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
        if not depth and (index in single_openers or index in dash_speeches_by_opener):
            # A dash tag can identify speech the single-quote walker already
            # adopted. Keep its nested marks and evidence for the reply gate.
            flush()
            span = span_by_opener.get(index)
            if span:
                opened_single_spans.append(span)
                nested_single = True
            saw_quote = True
            if not span or exact_siblings:
                span = span or dash_speeches_by_opener[index]
                entry = {"type": "SPOKEN", "text": text[span[1]:span[2]].strip()}
                if index in dash_speeches_by_opener:
                    entry["dash_single"] = True
                regions.append(entry)
                outer_pairs.append((span[0], span[3], ()))
                outer_closers.append(span[3])
                skip_until = span[3] + 1
                continue
            depth = 1
            outer_opener = char
            open_outer(index)
            open_single_close = single_openers[index]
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
                open_after_missing_close(index)
                continue
            elif char == '“':
                if len(closers_after(index, 2)) >= 2:
                    depth += 1
                else:
                    unpaired_opener = True
                if (reads_damage and text[index + 1:index + 2].isalnum()
                        and (text[index - 1:index].isalnum() or text[index - 1:index] in (*_SENTENCE_END, *",;:"))):
                    # The mark can be the only thing between two words (#3194).
                    reads_damaged_marks = True
                    current.append(" ")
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
                    if reads_line_marks and not text[index + 1:next_close[0]].strip():
                        doubled_closers.add(index)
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
            # "she murmured Of course…”, folding the map again". Only a short,
            # same-line phrase immediately following a reporting verb is safe
            # enough to infer; all other stray closers remain visible so the
            # quality gate fails closed.
            match = _get_reporting_verb_tail("".join(current))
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
            if not depth and is_extra_closer(index, char):
                extra_closers.append(index)
                continue
            if depth == 0 and _is_metadata_paragraph(current):
                saw_quote = True
                continue
            if depth and check_straight_reopening(index, char):
                if depth == 1:
                    reopened_at = index
                    if outer_continuations is not None:
                        outer_continuations.append(index)
                saw_quote = True
                continue
            closes_carried |= bool(depth) and _is_paragraph_continuation_opener(text, index)
            # A speech that runs into the chunk has no opener here. Its terms and its paragraphs read alike (#3199, #3200).
            carries_mark = reads_spacing and depth == initial_depth == 1 and outer_opener is None and initial_outer_opener == char
            terms_limit = paragraph_end_after(index + 1)
            if carries_mark and (term_close := text.find(char, index + 1, terms_limit)) >= 0:
                # Other speeches can follow in this chunk, so only the first mark behind the term can end the carried speech.
                terms_limit = max(term_close, text.find(char, term_close + 1, terms_limit)) + 1
            in_speech = depth == 1 and (outer_opener == char or carries_mark)
            terms_end = in_speech and _get_same_mark_terms_end(text, index, terms_limit)
            reopens_line = reads_spacing and in_speech and not terms_end and check_line_reopening(index, char)
            if index in wrapped_terms:
                terms_end = wrapped_terms[index]
                reads_later_marks = unverified_split = True
                carried_ranges.append((terms_end, paragraph_end_after(terms_end)))  # speech or a tag
            if in_speech and not (terms_end or reopens_line) and (terms_end := get_cited_end(index, char, carries_mark)):
                reads_damaged_marks = unverified_split = True
                carries_mark = False
            if terms_end:
                # Keep the term verbatim for a model reply, but do not
                # certify either reading of the straight marks (#3023).
                reads_later_marks |= carries_mark
                skip_until = terms_end
                inner_terms.append((index, skip_until))
                current.append(text[index:skip_until])
                nested_straight = True
                continue
            if reopens_line:
                # Each line of a verse can repeat the mark. Only the last line closes the speech (#3091).
                reads_later_marks = True
                line_continuations.append(index)
                if outer_continuations is not None:
                    outer_continuations.append(index)
                saw_quote = True
                continue
            if (reads_spacing and in_speech and index == unmarked_lead
                    and is_opener(index) and text[index - 1].isspace()
                    and _get_straight_term_close(text, index, paragraph_end_after(index + 1)) is None):
                # The paragraph began without the mark, and this one opens. So the speech before it lost its closer (#3200).
                reads_later_marks = True
                open_after_missing_close(index)
                outer_opener = char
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
    result = ChunkAnalysis(
        regions=ListSnapshot(regions if saw_quote and complete else ()), chunk_quote_context=context,
        repairs=ListSnapshot(repairs), initial_depth=initial_depth,
        final_depth=depth, released_dash_turns=bool(released_dash_turns), dash_title_hint=bool(dash_title_hint),
        dash_quote_marks=ListSnapshot(dash_quote_marks) if dash_quote_marks else (),
        dash_credit_ranges=ListSnapshot(dash_credit_ranges) if dash_credit_ranges else (),
        # A chunk whose double-quoted speech is nested inside single-quoted
        # speech: the double quotes are not this chunk's outer convention,
        # so the quote decision must ask the model instead of trusting them
        # (#2331). Kept beside the regions because the same analysis is the
        # segment gate, which still needs the correct single-quote split.
        nested_single_quoted_speech=nested_single,
        # A failed single-quote range that contains a paired quote. The
        # analysis cannot tell which convention governs, so neither
        # "auto"/"lexical" nor "quotes" may certify the split (#2331
        # review 3). The gate result stays main's: no span was adopted.
        uncertain_single_quoted_speech=uncertain_single,
        # The spans the analysis adopted as single-quoted speech. The gate
        # allows nested quote marks only at positions inside these spans
        # (#2331); an empty list means the chunk is untouched.
        adopted_single_quote_spans=ListSnapshot(opened_single_spans),
        # Complete single-quoted speeches the analysis did not adopt. The
        # gate accepts them as SPOKEN rows and "quotes" mode abstains from
        # certifying when any exist (#2331 review 2).
        unadopted_single_quote_spans=ListSnapshot(unadopted_single_spans))
    original_regions = result.regions if saw_quote and complete else None
    joined = is_current and _get_joined_paragraphs(text, opened_single_spans)
    if joined:
        # A row can put a space between these paragraphs and still keep the marks inside them. Skip saves this split too.
        result = replace(result, joined_single_quote_paragraphs=True,
                      quoted_term_ranges=[part for parts in joined.values() for part in parts], tagged_single_speech=True)
    elif joined_breaks and is_copy:
        copy_joined = _get_joined_paragraphs(
            text, [(start, start + 1, end, end) for start, end, _ in outer_pairs
                   if any(start < at < end for at in joined_breaks)])
        if copy_joined:
            result = replace(result, joined_single_quote_paragraphs=True,
                          quoted_term_ranges=[part for parts in copy_joined.values() for part in parts])
    if exact_siblings:
        result = replace(result, exact_sibling_regions=True)
    reply_decides = {start for start, *_ in open_ranges}
    if mixed_siblings and not initial_depth:
        display = _match_displayed_object(text)
        if display and display["regions"]:
            displayed = display["regions"]
            end = len(displayed[0]["text"]) + 1
            result = replace(result, regions=displayed, exact_displayed_object=True,
                          uncertain_single_quoted_speech=True,
                          adopted_single_quote_spans=[(0, 1, end, end)],
                          unadopted_single_quote_spans=[])
            outer_pairs = [(0, end, ())]
            outer_closers = [end]
        elif (display or unresolved_sibling
              or not only_open and _has_unclosed_nested_prefix(text, _failed_single_ranges)
              or _has_clipped_single_continuation(
                  text, [span for span in _failed_single_ranges if span[0] not in reply_decides])):
            result = replace(result, unresolved_single_boundary=True,
                          uncertain_single_quoted_speech=True)
    if (not result.exact_displayed_object
            and _has_unsettled_possessive_closer(text, [
                span for span in [*opened_single_spans, *_all_single_spans]
                if span[0] not in reply_decides and (span in opened_single_spans or _opens_sentence(text, span[0])
                                                     and _contains_paired_quote(text, span[1], span[2]))])):
        # The regions above take one of two readings the marks support equally,
        # so no reader may certify either (#2852). A span the analysis did not
        # adopt counts when it opens a sentence and holds a pair: the analysis
        # then reads that pair as the speech (#2903). Where the reply decides
        # the end, no reader certifies one (#3784).
        result = replace(result, unresolved_single_boundary=True,
                      uncertain_single_quoted_speech=True)
    if (not result.exact_displayed_object and unadopted_single_spans
            and any(_is_title_shaped_single_span(text, span) for span in opened_single_spans if span[0] not in closed)):
        # The adopted span can be a quoted title or exhibit (`holding up
        # 'Exhibit «Q»'`), while complete single-quoted spans the analysis did
        # not adopt can be the speech. The marks settle neither (#2902).
        # Where the search has found the end of the span, its role is a question for the model (#3784).
        result = replace(result, unresolved_single_boundary=True,
                      uncertain_single_quoted_speech=True)
    if uncertain_start is not None:
        carried_ranges.append((uncertain_start, len(text)))
    if local_restart and repairs:
        # In one chunk the walk can take a new straight opener as the
        # old closer and repair the reporting tag as an unfinished speech.
        unverified_split = True
    if carried_ranges and unverified_split:
        result = replace(result, unverified_carried_ranges=carried_ranges, carried_speech_restart=local_restart or None)
    if initial_depth and previous_tail:
        result = replace(result, previous_quote_tail=previous_tail[-240:], unmarked_start=unmarked_start)
    if carried_low and german_inches:
        result = replace(result, carried_german_inches=sorted(german_inches))
    if initial_outer_opener:
        result = replace(result, initial_outer_opener=initial_outer_opener)
    if depth:
        result = replace(result, final_outer_opener=outer_opener or initial_outer_opener)
    # Regions cannot settle the roles after a repair at depth 0, which no range marks as unverified.
    turn_runs_in = initial_depth == 1 or single_turns and single_turns[0][0] < 0
    if (result.regions and (enclosing_speech and turn_runs_in or carried_roles
                               or (cut_prefix and carried_cut_word_roles) or (depth == 1 and cut_closer >= 0))
            and (initial_depth or not repairs)
            and _agrees_with_open_turn(result.regions, enclosing_speech)):
        result = replace(result, check_cut_word_roles=True, unsettled_regions=_get_unsettled_regions(
            result.regions, initial_depth, depth and closes_later))
    if depth and (unverified_continuation or unresolved_cut):
        result = replace(result, unverified_open_end=True)
    if (depth == 1 and closes_later and (cut_closer >= 0 or carried_roles)
            and not result.unverified_open_end
            and not carried_ranges):
        result = replace(result, carry_cut_word_roles=True)
    for start, stop, _ in outer_pairs:
        if text[start] == "«" and text[stop] == "»" and _has_guillemet_interruption(text[start + 1:stop]):
            unverified_quote_ranges.append((start, stop + 1))
            sign = _SIGN_BEHIND_CLOSER.match(text, stop + 1)
            reply_ranges.append((start, sign.end() if sign else stop + 1, True))
    if (depth == 1 and outer_open is not None and text[outer_open] == "«"
            and _has_guillemet_interruption(text[outer_open + 1:])):
        unverified_quote_ranges.append((outer_open, len(text)))
        reply_ranges.append((outer_open, len(text), True))
    if (initial_depth == 1 and initial_outer_opener == "«" and carried_until > 0
            and _has_guillemet_interruption(text[:carried_until])):
        end_at = carried_until + (1 if carried_until < len(text) and text[carried_until] == "»" else 0)
        sign = _SIGN_BEHIND_CLOSER.match(text, end_at)
        unverified_quote_ranges.append((0, end_at))
        reply_ranges.append((0, sign.end() if sign else end_at, True))
    if unverified_quote_ranges or broken_dash_quote:
        if unverified_quote_ranges:
            result = replace(result, unverified_quote_ranges=unverified_quote_ranges)
        if reply_ranges:
            result = replace(result, reply_ranges=sorted(reply_ranges))
        if auto_quote_roles:
            result = replace(result, auto_quote_unverified=True)
    if unverified_dash:
        # Skip cannot vouch for the speech or narration after an unresolved dash break (#3071).
        result = replace(result, unverified_quote_split=True, unverified_dash=True)
        # The gate can still vouch for the opening speech of each unverified
        # line (#2329 finding 5); the rest of the line is unchecked.
        result = replace(result, unverified_dash_prefixes=_dash_prefixes(text))
    if nested_straight:
        result = replace(result, nested_straight=True)
    if inner_terms:
        result = replace(result, inner_quote_terms=inner_terms)
    # Repairing an open guillemet or a title within it can carry the
    # reporting clause into the next speech (#3019 to #3022).
    if unverified_split or (split_dash and wrapped_dash) or doubtful_close >= 0 or (guillemet_open and repairs):
        result = replace(result, unverified_quote_split=True)
    if mismatched_opener and (initial_depth or depth):
        result = replace(result, unverified_quote_split=True)
    if (not initial_depth and not depth
            and (mismatched_opener or "„" in text or (guillemet_open and not balanced_guillemets))):
        # A damaged title can take its speech's only closer. Neither a
        # repaired split nor Skip can then vouch for the surrounding tags.
        paired = _paired_quote_intervals(text, 0, len(text), [])
        if repairs or paired is None or ("„" in text and _has_ambiguous_low_high_pair(text, paired, german_closes)):
            result = replace(result, unverified_quote_split=True)
    if len(regions) - sum(once_names.values()) == 1 and not depth:
        label_hints.update(once_names)  # a name and its speech were one region, and Auto asks about a chunk with only one
    if label_hints and auto_quote_roles is True:
        # Auto still checks independent speech tags. Only a guessed role
        # at one of these openers becomes the model's choice.
        result = replace(result, source_label_hints=sorted(label_hints))
    later_reading = auto_quote_roles is True and not earlier_reading
    can_pair = (auto_quote_roles and not unverified_dash
                and not result.uncertain_single_quoted_speech and (not nested_single or later_reading))
    balanced = not initial_depth and not depth and not repairs and not result.unverified_quote_split
    if unverified_quote_ranges or broken_dash_quote:
        # The marks outside these ranges still pair, so Auto keeps the role
        # of a title elsewhere in the chunk.
        result = replace(result, unverified_quote_split=True)
    if can_pair and (_all_single_spans or single_speeches or open_ranges or repairs
                     or any(r["type"] == "SPOKEN" for r in regions)):
        if balanced or (is_copy and not initial_depth and not repairs
                        and (unverified_quote_ranges or broken_dash_quote or not result.unverified_quote_split)):
            abstentions = []
            hint_options: dict = {"label_hints": label_hints} if result.source_label_hints else {}
            if inner_terms:
                # Pair the outer speech for the reply gate. Its inner marks
                # are content, so they cannot split it into two speeches.
                hint_options["content_marks"] = {i for start, end in inner_terms for i in range(start, end)
                                                 if text[i] in _SELF_PAIRED or text[i] == "“"}
                result = replace(result, auto_quote_unverified=True)
            if dash_quote_marks:
                hint_options.setdefault("content_marks", set()).update(dash_quote_marks)
            if '"' in text and (once_names or any(row.get("source_label") for row in regions)):
                # A printed cue is removed from the spoken row (#2981).
                # The positional Auto gate cannot consume it as narration.
                hint_options["straight_roles"] = False
            hint_options["soft_marks"] = later_reading
            if later_reading:
                hint_options.update(speeches=single_speeches, open_ranges=open_ranges, adopted=opened_single_spans,
                                    is_copy=is_copy, before_asked_her="before_asked_her" in context)
            if joined_breaks:
                hint_options["joined_breaks"] = joined_breaks
            pairing_text = text
            if later_reading:
                # Without these marks the others pair, so each quotation keeps its role (#4541, #3091, #4597).
                pairing_text = _get_text_without_marks(
                    text, doubled_closers.union(line_continuations, (at - 1 for at in extra_closers)))
            reading = _get_auto_quote_reading(pairing_text, _all_single_spans, auto_quote_roles, previous_tail,
                                              next_head, abstention_sink=abstentions,
                                              before_paragraph_join=not is_current, **hint_options)
            if reading:
                result = replace(result, **reading)
            if joined:
                # A save from before #2735 has the split of an older reading, so its rule does not hold here.
                result = replace(result, auto_quote_strict_unbalanced=False)
            if (doubled_closers or extra_closers) and later_reading:
                result = replace(result, auto_quote_unverified=True)  # the model still splits
            if line_continuations:
                result = replace(result, auto_quote_continuations=tuple(sorted({*line_continuations, *reading.get("auto_quote_continuations", ())})))
            if dash_speeches and reading.get("auto_quote_spans"):
                result = replace(result, dash_speeches=dash_speeches)
            if abstentions:
                # The quotes the parse gate left to the Step 1 model (#2625), with the reason.
                result = replace(result, auto_quote_abstentions=abstentions)
        elif repairs or unpaired_opener or _contains_paired_quote(text) or _all_single_spans:
            result = replace(result, auto_quote_unverified=True)
        if result.auto_quote_unverified and not initial_depth and not depth:
            stretches = _get_unpaired_quote_stretches(text, content_marks={*dash_quote_marks, *extra_closers})
            if stretches:
                # The marks Auto cannot pair are left to the model (#2815).
                result = replace(result, auto_quote_unpaired_ranges=stretches)
    if only_open and not result.auto_quote_spans:
        result = replace(result, uncertain_single_quoted_speech=True)
    if single_speeches or open_ranges:
        # Where a single-quoted speech opens or reopens, and where the marks leave its end to the reply (#3784).
        result = replace(result, single_speeches=single_speeches)
        result = replace(result, open_single_ranges=open_ranges)
    if dialogue_dashes:
        result = replace(result, dialogue_dashes=dialogue_dashes)
    if dash_title:
        # The title alone cannot vouch for the split in forced modes or
        # recovery either. Protect the opening speech even with analysis.
        result = replace(result, unverified_quote_split=True, unverified_dash=True)
        result = replace(result, unverified_dash_prefixes=_dash_openings(text))
        if auto_quote_roles:
            result = replace(result, auto_quote_unverified=True)
    if inner_terms:
        result = replace(result, unverified_quote_split=True)
    cont_by_pair = {(start_pos, end_pos): conts for start_pos, end_pos, conts in outer_pairs}
    single_outer = ([] if result.exact_displayed_object else [
        span for span in _all_single_spans
        if (not initial_depth or span[0] > carried_until)
        and (outer_open is None or span[0] < outer_open)])
    merged_outer = _get_outer_quote_intervals(
        [(start_pos, end_pos) for start_pos, end_pos, _ in outer_pairs], single_outer, skip_crossings=True) or ()
    result = replace(result, outer_quote_pairs=[(start_pos, end_pos, cont_by_pair.get((start_pos, end_pos), ()))
                                   for start_pos, end_pos in merged_outer])
    if outer_closers:
        result = replace(result, outer_quote_closers=outer_closers)
    if doubled_closers or extra_closers:
        result = replace(result, doubled_quote_closers=sorted(doubled_closers.union(extra_closers)))
    if doubled_closers or reads_later_marks:
        result = replace(result, reads_later_marks=True, reads_post_carry=True)
    if extra_closers or reads_damaged_marks:
        result = replace(result, reads_damaged_marks=True, reads_post_carry=True)
    if closes_carried and reads_post_carry:
        result = replace(result, closes_carried_speech=True, reads_post_carry=True)
    if deferred_reopening:
        if before_post_carry:
            # Compare the saved roles too, including any later turn and tag.
            result = replace(result, check_cut_word_roles=True)
        elif reads_post_carry:
            result = replace(result, reads_post_carry=True)
    # In a book with single marks only, the tag cannot decide a different, untagged single turn.
    # Inch marks (`6"`, `6”`) set `has_marks` without opening any non-single quotation.
    if tagged and len(tagged) != len(single_outer):
        has_non_single_quote = (
            initial_depth
            or (outer_open is not None and text[outer_open] not in _SINGLE_QUOTE_OPEN_CLOSE)
            or any(repair["code"] == "inferred_missing_open_quote" for repair in repairs)
            or any(text[start] not in _SINGLE_QUOTE_OPEN_CLOSE for start, _, _ in outer_pairs)
        )
        if not has_non_single_quote:
            tagged = {}
    if tagged and not before_post_carry:
        # Only Lexical takes this reading. Resume can still check the original split.
        result = replace(result, lexical_dash_singles=tagged, reads_post_carry=True)
    if (reads_post_carry or (before_post_carry and (tagged or nested_single))) and auto_quote_roles is False:
        if result.carried_speech_restart is not None:
            result = replace(result, reads_post_carry=True)
        if (single_outer and not (uncertain_single or result.exact_sibling_regions)
                and not (nested_single and older_marks == BEFORE_LATER_MARKS)):
            reading = _get_tagged_single_reading(text, result, single_outer, joins_paragraphs=is_current)
            if before_post_carry and nested_single:
                # Before #4536 a turn that holds a quotation took the tag from the other turns. Quotes mode saved that split.
                # A reply of the model cannot narrate a tagged turn.
                if reading.get("tagged_single_speech"):
                    result = replace(result, older_nested_regions=result.regions, regions=reading["regions"], tagged_single_speech=True)
            elif before_post_carry and reading.get("tagged_single_speech"):
                # A save made after #3215 but before #4466 speaks the other tagged singles.
                result = replace(result, older_tagged_single_regions=reading["regions"])
            elif not before_post_carry:
                result = replace(result, **reading)
                if (is_current and not result.joined_single_quote_paragraphs
                        and (reading.get("tagged_single_speech") or reading.get("tagged_single_regions"))):
                    joined_all = _get_joined_paragraphs(text, _all_single_spans)
                    if joined_all:
                        result = replace(result, joined_single_quote_paragraphs=True)
                        result = replace(result, quoted_term_ranges=[
                            *result.quoted_term_ranges,
                            *(part for parts in joined_all.values() for part in parts),
                        ])
    if auto_quote_roles is True:
        if later_reading:
            result = replace(result, later_quote_reading=True)
            if (reads_post_carry and initial_depth == 1
                    and not (context["unverified_continuation"] or unverified_dash or inner_terms or depth)):
                carried = _get_post_carry_reading(text, result, carried_until, carried_reopenings, auto_quote_roles)
                if carried is not result:
                    result = replace(carried, reads_post_carry=True)
        known = {at for start, _, reopened in single_speeches for at in (start, *reopened)}
        result = _get_cut_pause_analysis(text, result, [
            *(span for span in _all_single_spans if span[0] not in known),
            *((start, start + 1, end, end) for start, end, _ in single_speeches)], can_pair and balanced, context,
                                         enclosing_speech or single_turns)
    if older_quote_first_dash_parts and result.regions is original_regions:
        older_regions = []
        start = 0
        for at, older_parts in older_quote_first_dash_parts:
            older_regions.extend(regions[start:at])
            older_regions.extend(older_parts)
            start = at + 2
        older_regions.extend(regions[start:])
        result = replace(result, older_quote_first_dash_regions=older_regions)
        if result.dash_speeches:
            result = replace(result, older_quote_first_dash_speeches=[
                older_quote_first_dash_spans.get(index, span) for index, span in enumerate(dash_speeches)])
    return result


def _get_tagged_single_reading(text, analysis, single_outer, *, joins_paragraphs=False):
    """-> the fields for single quotes outside Auto that a reporting tag makes speech, or a phrase makes a term (#3215).

    Where other marks split the chunk, single quotes are a second convention: a tagged one is speech and any other one
    stays narration. Where they are the chunk's only marks, they can be the book's own marks for speech, and most of its
    speeches have no tag. Then only a tag or a narrated term settles a quotation, and the model decides the others.
    """
    def iter_regions(regions):
        if _iter_single_quote_regions is _default_iter_single_quote_regions:
            return _iter_single_quote_regions_impl(text, regions, joins_paragraphs=joins_paragraphs)
        return _iter_single_quote_regions(text, regions)

    if analysis.regions:
        parts = [part for _, part in iter_regions(analysis.regions)]
        if tuple(parts) == analysis.regions:
            return {}
        # The unmarked sentence before a verified restart may be
        # narration. Use that reading when quotes mode must choose.
        restart = analysis.carried_speech_restart
        if restart and restart[1] == 0 and parts[0]["text"] == text[:restart[0]].strip():
            parts[0] = dict(parts[0], type="NARRATOR")
        reading = {"tagged_single_speech": True, "reads_post_carry": True, "regions": parts}
        if any(
            part["type"] == "SPOKEN" and part not in analysis.regions
            and _BLANK_LINE.search(part["text"])
            and not _ends_on_speech_punctuation(part["text"], 0, len(part["text"]))
            for part in parts
        ):
            reading["uncertain_single_quoted_speech"] = True
        if len(analysis.regions) == 1 and not (analysis.initial_depth or analysis.final_depth) and any(
                repair["code"] == "ignored_unmatched_close_quote" for repair in analysis.repairs):
            # Only the tags split this chunk. Its stray closer can still have left speech in narration (#2700).
            reading["unverified_quote_split"] = True
        return reading
    if analysis.initial_depth or analysis.final_depth:
        return {}
    source = [{"type": "NARRATOR", "text": text.strip()}]
    parts = [part for _, part in iter_regions(source)]
    roles, at = [], 0
    for part in parts:
        at = text.index(part["text"], at)
        if part["type"] == "SPOKEN":
            roles.append((at, at + len(part["text"]), "SPOKEN"))
        at += len(part["text"])
    for idx, (opener, start, end, closer) in enumerate(single_outer):
        prefix, suffix, has_neighbor, suffix_truncated = _get_single_quote_context(
            text, opener, closer, has_next=idx + 1 < len(single_outer), body=text[start:end])
        try:
            role = _get_grounded_auto_quote_role(
                prefix, text[start:end], suffix, has_neighbor, True, suffix_truncated=suffix_truncated)
        except AutoQuoteRoleAbstention:
            continue
        # Dialect can pair two elisions of one speech (`that ‘ere dog! It bites. He’d ha’`), so a term holds one sentence.
        if role == "NARRATOR" and not re.search(r"[!?]\s|(?<!\b[A-Z])\.\s", text[start:end]) and not any(
                first < end and start < last for first, last, _ in roles):
            roles.append((start, end, role))
    if not roles:
        return {}
    reading = {"single_quote_roles": sorted(roles), "reads_post_carry": True}
    if parts != source:
        reading["tagged_single_regions"] = parts
    return reading


def _analyze_quote_remainder(text, boundary, analysis, auto_quote_roles):
    """Read the rest of a cut chunk without letting the carried words supply a speech tag."""
    context = as_chunk_analysis(analysis).chunk_quote_context
    options = {key: context[key] for key in ("allow_open_end", "mixed_siblings", "next_head", "earlier_reading",
                                              "is_copy", "before_asked_her", "before_paragraph_join", "before_label_doubts",
                                              "line_width") if key in context}
    if boundary and "line_width" not in options:
        options["line_width"] = _get_line_layout(text)[1]
    return analyze_outer_quote_regions(text[boundary:], auto_quote_roles=auto_quote_roles,
                                       follows_pair=_contains_paired_quote(text, 0, boundary), **options)


def _get_post_carry_reading(text, analysis, carried_until, reopenings, auto_quote_roles):
    """Put the local Auto roles back in chunk coordinates.

    Certifies a carried-depth chunk when the carried speech closes cleanly, the
    split is otherwise verified, and every remaining quote pairs and agrees
    with the marks' split (#2772). Never certifies a cut from a hint or an
    unverified start.
    """
    restart = analysis.carried_speech_restart
    prefix = []
    opener = analysis.initial_outer_opener
    if restart:
        boundary, keep = restart
        if boundary:
            # Only the unmarked words before the verified restart are free.
            if analysis.unverified_carried_ranges != ((0, boundary),) or any(
                    row.get("source_label") or row["type"] != "SPOKEN" for row in analysis.regions[:keep]):
                return analysis
            prefix = [(-1, boundary - 1, None)]
    else:
        boundary = carried_until + 1
        while boundary in analysis.doubled_quote_closers:
            boundary += 1  # another closer of the same speech (#4597)
        if (boundary >= len(text) or analysis.repairs or not analysis.outer_quote_closers
                or analysis.outer_quote_closers[0] != carried_until):
            return analysis
        if analysis.unverified_carried_ranges and not (
                opener in _SELF_PAIRED and text[carried_until] == opener
                and _is_straight_closer_shaped(text, carried_until)
                and analysis.unverified_carried_ranges == ((0, carried_until),)):
            return analysis
        # -1 is the existing cut opener. A paragraph that repeats the
        # opening mark has a real opener in this chunk instead (#3215).
        start = len(text) - len(text.lstrip())
        bare_closer = start == carried_until and opener in _SELF_PAIRED and text[start] == opener
        if not (start < carried_until and text[start] == opener):
            start = -1
        if not bare_closer and not any(char.isalnum() for char in text[start + 1:carried_until]):
            # Keep a pause's own reading. A bare closer ends the previous
            # chunk's speech without a pause or a spoken row here (#4329).
            return analysis
        prefix = [(start, boundary - 1, "SPOKEN")]
    if not restart and not any(a >= boundary for a, _, _ in analysis.outer_quote_pairs):
        return analysis
    local = _analyze_quote_remainder(text, boundary, analysis, auto_quote_roles)
    if (local.repairs or local.final_depth or local.unverified_quote_split
            or any(row.get("source_label") for row in local.regions)):
        return analysis

    def shift(span):
        a, b, role = span
        if isinstance(role, OpenSpeech):
            role = role._replace(ends=tuple(boundary + end for end in role.ends),
                                 inner=tuple(map(shift, role.inner)))
        return boundary + a, boundary + b, role

    carried_paired = False
    if not restart and not bare_closer and (opener, text[carried_until]) in _PAIRED:
        carry_text = text[start:carried_until + 1] if start >= 0 else opener + text[:carried_until + 1]
        full_text = text[start:] if start >= 0 else opener + text
        carry_conts = []
        carry_spans = _paired_quote_intervals(carry_text, 0, len(carry_text), carry_conts)
        if carry_spans == [(0, len(carry_text) - 1)] and not _has_inch_or_reopen_mark(full_text):
            if carry_conts and opener in _SELF_PAIRED:
                carry_strict = _paired_quote_intervals(carry_text, 0, len(carry_text))
                carried_paired = carry_strict is None or _is_false_strict_continuation_pairing(
                    carry_text, carry_strict, carry_spans, carry_conts)
            else:
                carried_paired = True
        if carried_paired and opener == "„":
            carried_paired = not _has_ambiguous_low_high_pair(
                full_text, carry_spans, _classify_german_high_marks(full_text)[0])
        if carried_paired and opener in _SELF_PAIRED:
            carried_paired = (
                (start < 0 or _is_straight_opener_shaped(full_text, 0))
                and (_is_straight_closer_shaped(full_text, len(carry_text) - 1)
                     or _is_glued_cjk_closer(full_text, len(carry_text) - 1))
                and all(_is_straight_opener_shaped(full_text, at) for at in carry_conts)
            )
        if carried_paired and auto_quote_roles is True:
            next_local = (local.outer_quote_pairs[0][0]
                          if local.outer_quote_pairs else len(text) - boundary)
            carry_stop = len(carry_text) + next_local
            ctx = analysis.chunk_quote_context
            carry_abst, carry_soft, carry_defs = [], [], []
            carry_roles = _get_auto_quote_spans(
                full_text[:carry_stop], carry_spans, (), auto_quote_roles, "", full_text[carry_stop:],
                abstention_sink=carry_abst, default_sink=carry_defs, continuations=carry_conts,
                soft_hint_sink=carry_soft, is_copy=bool(ctx.get("is_copy")),
                before_asked_her=bool(ctx.get("before_asked_her")),
                before_paragraph_join=bool(ctx.get("before_paragraph_join")))
            carried_paired = (
                carry_roles is not None
                and not carry_abst
                and not carry_soft
                and (not carry_roles or carry_roles[0][2] == "SPOKEN")
                and not any(_is_auto_quote_hint(full_text[:carry_stop], a, b) for a, b, _ in carry_defs)
            )

    can_certify = (
        carried_paired
        and not analysis.unverified_quote_split
        and not analysis.unverified_carried_ranges
        and not analysis.doubled_quote_closers
        and not analysis.unverified_quote_ranges
        and not analysis.nested_single_quoted_speech
        and not analysis.uncertain_single_quoted_speech
        and not analysis.source_label_hints
        and not analysis.dash_title_hint
        and not any(row.get("source_label") for row in analysis.regions)
        and not local.auto_quote_unverified
        and not local.nested_single_quoted_speech
        and not local.uncertain_single_quoted_speech
        and not local.source_label_hints
        and not local.dash_title_hint
        and not local.auto_quote_abstentions
        and not local.auto_quote_unpaired_ranges
    )
    if can_certify:
        certified = replace(analysis, auto_quote_unverified=False)
        if spans := local.auto_quote_spans:
            certified = replace(certified, auto_quote_spans=[*prefix, *map(shift, spans)])
            certified = replace(certified, post_carry_start=boundary)
        if defaults := local.auto_quote_defaults:
            certified = replace(certified, auto_quote_defaults=tuple(map(shift, defaults)))
        if straight := local.auto_quote_straight_defaults:
            certified = replace(certified, auto_quote_straight_defaults=[*prefix, *map(shift, straight)])
        continuations = tuple(boundary + i for i in local.auto_quote_continuations)
        if prefix:
            continuations = tuple(i for i in reopenings if i > prefix[0][0]) + continuations
        if continuations:
            certified = replace(certified, auto_quote_continuations=continuations)
        reply_spans = (
            get_auto_quote_reply_spans(text, certified, auto_quote_roles)
            or certified.auto_quote_straight_defaults
        )
        if not reply_spans or (
            all(role in ("SPOKEN", "NARRATOR") for _, _, role in reply_spans)
            and matches_auto_quote_roles(text, analysis.region_rows(), reply_spans, continuations)
        ):
            return certified

    if not (local.auto_quote_spans or local.auto_quote_defaults or local.auto_quote_straight_defaults
            or local.auto_quote_abstentions or local.auto_quote_unpaired_ranges):
        return analysis

    reading = replace(analysis, auto_quote_unverified=True)
    if spans := local.auto_quote_spans:
        reading = replace(reading, auto_quote_spans=[*prefix, *map(shift, spans)])
        reading = replace(reading, post_carry_start=boundary)
    if defaults := local.auto_quote_defaults:
        reading = replace(reading, auto_quote_defaults=tuple(map(shift, defaults)))
    if straight := local.auto_quote_straight_defaults:
        reading = replace(reading, auto_quote_straight_defaults=list(map(shift, straight)))
    continuations = tuple(boundary + i for i in local.auto_quote_continuations)
    if not restart and prefix:
        continuations = tuple(i for i in reopenings if i > prefix[0][0]) + continuations
    if continuations:
        reading = replace(reading, auto_quote_continuations=continuations)
    if abstentions := local.auto_quote_abstentions:
        reading = replace(reading, auto_quote_abstentions=[
            {**item, "start": boundary + item["start"], "end": boundary + item["end"]} for item in abstentions])
    if ranges := local.auto_quote_unpaired_ranges:
        reading = replace(reading, auto_quote_unpaired_ranges=[(boundary + a, boundary + b) for a, b in ranges])
    return reading


def split_outer_quote_regions(text):
    """Return the outer split, including speech resolved only by Auto spans."""
    analysis = as_chunk_analysis(analyze_outer_quote_regions(text))
    regions = analysis.region_rows()
    if not regions and not analysis.auto_quote_unverified:
        spans, _ = _get_auto_quote_gate_spans(text, analysis, True)
        if spans and all(role == "SPOKEN" and 0 <= start < end < len(text) for start, end, role in spans):
            from three_pass_generate import get_forecast_quote_entries
            return get_forecast_quote_entries(text, spans)
    return regions
# German closes with the sign that opens an English speech (`‚Komm!‘, sagte er.`, `‚Aber ich –‘, sagte er.`).
_GERMAN_SINGLE_QUOTE = lazy_compile("‚[^‚‘]*‘")


# A single mark that is no apostrophe inside or behind a Latin word. `——风很大。` beside `‘走吧。’他说。` has none.
_SINGLE_OPENER_ON_LINE = lazy_compile(rf"‘|(?:(?<![^\W_])|(?<={_CJK_LETTER.pattern}))'")
# Single marks around speech beside Chinese, Japanese or Korean: the words follow a colon or a word of saying, end on a
# stop or have a word of saying after them (`‘Hello world’라고`, `‘走吧’她说`). A title has none of these.
_CJK_SINGLE_SPEECH = lazy_compile(
    rf"(?:(?P<lead>[:：][{_HORIZONTAL_SPACE}\u3000]*|[说說问問喊答曰])|(?<![A-Za-z\d]))(?:‘|'(?!(?i:{_STRAIGHT_SINGLE_ELISION.pattern})))"
    r"(?:[^‘’'\n]|\n(?![^\S\n]*\n)|(?<=[A-Za-z])['’](?=[A-Za-z]))+"
    r"(?(lead)['’]|(?:(?<=[,.!?…。！？，、；;—–-])['’]"
    r"|(?P<tagged_close>['’])(?=\s*(?:이?라[고며]|하[고며]|고 (?:말|물|대답|외|소리)"
    r"|と(?!い[うっ])[^\W\d_、，。]{0,4}[言云思叫答聞呟尋]|[^\W\d_、，。]{0,4}[说說道问問喊叫答]))))"
)
# Naming, writing and reference uses (`이라고 부른다`, `と言う名前`, `说的是`) share a quotative marker
# with speech tags, so they keep the line deferred instead of splitting out a quoted name as spoken.
_CJK_NAMING_TAG = lazy_compile(
    r"\s*(?:이?라[고며]\s*(?:부르|부른|불러|불리|불린|적혀|적힌|적은|쓰|쓴|쓰여|쓰인|표기|지칭|칭하)"
    r"|と言[うわ]|[^\W\d_、，。]{0,4}[说說]的是)")
# Touching punctuation shows the script. A corner bracket can also touch a name directly.
_CJK_STOP_BESIDE_QUOTE = lazy_compile(r"[。！？：，][“‘「『]|[”’」』][。！？：，]|[^\W\d_][「『]")
_CJK_PADDED_NAME_TAG = lazy_compile(rf"[{_HORIZONTAL_SPACE}\u3000—–]*[^\W\d_]+[：，][{_HORIZONTAL_SPACE}\u3000]+")
_WESTERN_LINE = lazy_compile(rf"^(?!.*{_CJK_LETTER.pattern}).*{_LETTER_PAIR}", re.M)


def _is_enclosing_cut_speech(before, prefix, turns, depth=0, opener=None, before_turns=()):
    """True when a quotation is still open around the cut pause that `prefix` starts at the end of `before`.

    `turns` and `before_turns` are the single-quoted turns of the chunk after the cut and of `before`.
    """
    if turns and turns[0][0] < 0:
        return True
    if opener in _SINGLE_QUOTE_OPEN_CLOSE:
        # The single-quoted turn that ran into `before` has ended there. Read what follows it.
        ended = next((last + 1 for start, _, last, _ in before_turns if start < 0), 0)
        before, depth, opener = before[ended:], 0, None
    head = before[:-len(prefix)]
    if not head:
        return bool(depth)
    return bool(analyze_outer_quote_regions(head, initial_depth=depth, initial_outer_opener=opener,
                                            allow_open_end=True, auto_quote_roles=False).final_depth)


def _get_single_turn_analysis(text, turns, context, opens=None, cut=0):
    """Read a chunk that a single-quoted turn runs into, or one that a turn runs out of from `opens` on (#3368).

    The words of the turn are speech. The rest is read as a chunk of its own, without the `cut` characters that end
    a pause of the chunk before. Where the turn has no certain end, the whole chunk is read as if no turn ran into
    it, and no row up to the last possible end is checked. As after a cut in double-quoted speech, the model still
    decides the split, and the regions only check its reply.
    """
    carry = None
    if opens is None:
        _, first, last, sure = turns[0]
        if not sure and first < 0 and last >= len(text):
            # The turn can have ended before this chunk, or go on after it. Main reads the chunk on its own.
            alone = analyze_outer_quote_regions(text, auto_quote_roles=True, **dict(
                context, initial_depth=0, initial_outer_opener=None, unmarked_start=False,
                carried_cut_word_roles=False, single_turns=()))
            return alone if alone.final_depth else replace(
                alone, final_depth=1, final_outer_opener=context["initial_outer_opener"])
        start, end = 0, min(last + 1, len(text))
        # The filler keeps the offsets and holds no mark, except for the closer before the rest.
        read = "x" * (end - 1) + text[end - 1:] if sure else text
        options = {key: context[key] for key in ("allow_open_end", "mixed_siblings", "next_head", "earlier_reading",
                                                  "before_asked_her", "before_paragraph_join",
                                                  "before_label_doubts") if key in context}
        half = len(_get_pause_across_cut(read, context["next_head"])[0]) if sure else 0
        if half:
            # Auto cannot pair a pause that the chunk's end cuts. Main still carries its opener into the next chunk.
            carry = analyze_outer_quote_regions(read, auto_quote_roles=False, **options)
            read = read[:-half] + " " * half
    else:
        first = next(first for start, first, _, _ in turns if start == opens)
        start, end, last, sure = opens, len(text), len(text), True
        read = " " * cut + text[cut:opens]
        options = {key: context[key] for key in ("mixed_siblings", "earlier_reading", "before_asked_her",
                                                 "before_paragraph_join", "before_label_doubts") if key in context}
    result = _get_original_analysis(analyze_outer_quote_regions(read, auto_quote_roles=True, **options))
    if carry is not None:
        result = replace(result, final_depth=carry.final_depth,
                         final_outer_opener=carry.final_outer_opener or result.final_outer_opener)
    regions, adopted = result.region_rows(), result.adopted_single_quote_spans
    known, ranges = {opens, *(span[0] for span in adopted)}, []
    # The search for turns ends one at a blank line. Only the scan knows where a joined speech ends (#3191).
    joined = _get_joined_paragraphs(read, adopted)
    spans, _ = _get_auto_quote_gate_spans(read, result, True)
    # What main grants only to a chunk that starts outside a quotation.
    result = replace(result, auto_quote_spans=(), auto_quote_defaults=(), auto_quote_strict_unbalanced=False,
                     auto_quote_continuations=(), auto_quote_straight_defaults=(), auto_quote_abstentions=(),
                     auto_quote_unpaired_ranges=())
    if spans and not any(region.get("source_label") for region in regions):
        ends = {start: closer for start, _, closer, certain in turns if certain}
        spans = [span for span in spans
                 if text[span[0]] not in _SINGLE_QUOTE_OPEN_CLOSE or ends.get(span[0]) == span[1] or span[0] in joined]
        known.update(span[0] for span in spans)
        # As the words of a dash turn, those of a joined speech stay one region.
        regions, terms, ranges = _get_role_regions(read, 0, [
            (*span[:2], DashSpeech(span[0])) if span[0] in joined and span[2] == "SPOKEN" else span for span in spans])
        result = replace(result, quoted_term_ranges=terms)
    ranges.extend(_get_loose_turn_ranges(text, turns, known))
    if opens is not None and first < len(text):
        # The turn can end here already.
        ranges.append((first + 1, len(text)))
    if sure:
        rest = read[end if opens is None else 0:].strip()
        if not regions:
            regions = [{"type": "NARRATOR", "text": rest}]
        elif opens is None:
            regions[0]["text"] = regions[0]["text"][end:].strip()
        regions = [region for region in regions if region["text"]]
        speech = [{"type": "SPOKEN", "text": part.strip()} for part in _BLANK_LINE.split(text[start:end]) if part.strip()]
        if result.auto_quote_unverified:
            # Auto cannot pair every mark of the rest, so a quoted title counts as speech. A resume takes either role.
            result = replace(result, unsettled_regions=[
                number for number, region in enumerate(regions, len(speech) if opens is None else 0)
                if region["type"] == "SPOKEN" and region["text"][0] not in _SINGLE_QUOTE_OPEN_CLOSE
                and tokens(region["text"])])
        regions = [*speech, *regions] if opens is None else [*regions, *speech]
        adopted = [(start, start, min(last, end), end - 1), *adopted]
        result = replace(result, outer_quote_closers=[*([last] if last < end else ()), *result.outer_quote_closers])
    else:
        ranges.insert(0, (0, end if regions else len(text)))
    result = replace(result, regions=regions, chunk_quote_context=context, initial_depth=context["initial_depth"],
                  adopted_single_quote_spans=adopted, unverified_quote_split=True)
    if opens is None:
        result = replace(result, initial_outer_opener=context["initial_outer_opener"])
        if context["previous_tail"]:
            result = replace(result, previous_quote_tail=context["previous_tail"][-240:], unmarked_start=context["unmarked_start"])
    if last >= len(text):
        result = replace(result, final_depth=1, final_outer_opener=context["initial_outer_opener"] if opens is None else text[opens])
    if ranges:
        result = replace(result, unverified_carried_ranges=[*ranges, *result.unverified_carried_ranges])
    if sure and regions and not context["unverified_continuation"]:
        result = replace(result, check_cut_word_roles=True)
        # The check goes on with the turn, or to the second half of a pause that the chunk's end cuts.
        if last >= len(text) or _get_pause_across_cut(text, context["next_head"])[0]:
            result = replace(result, carry_cut_word_roles=True)
    if _contains_paired_quote(text) or result.repairs or len(turns) > 1:
        result = replace(result, auto_quote_unverified=True)
    return _get_cut_pause_analysis(text, result, None, opens is None, context, True)


_ROW_QUOTED_THOUGHT_TAG = lazy_compile(
    rf"^\s*(?:{_PERSONAL_PRONOUN_SUBJECT}|{_PROPER_NAME_SUBJECT})\s+(?i:thought)\s*[.!?]"
)


_ROW_TAG_ADJUNCT = lazy_compile(
    r"\s+(?:at\s+last|with\s+a\s+(?:(?:small|faint|quiet)\s+)?(?:smile|sigh|shrug))(?=\s*[.!?])",
    re.IGNORECASE,
)


def _get_single_quote_context(raw, opener, closer, *, cursor=0, has_next=False, next_continues=False, body=None):
    """Return `(prefix, suffix, has_neighbor, suffix_truncated)` for one single-quoted span."""
    if body is None:
        body = raw[opener + 1:closer]
    # An introduction belongs to the next quote even if that quote
    # lacks final punctuation or starts in the following paragraph.
    following = _AUTO_NEIGHBOUR.search(raw, closer + 1)
    stop = following.start() if following else len(raw)
    paragraph_end = _BLANK_LINE.search(raw, closer + 1, stop)
    if paragraph_end:
        stop = paragraph_end.start()
    limit = closer + 1 + _AUTO_BOUND_CONTEXT
    suffix = raw[closer + 1:min(stop, limit)]
    prefix = _BLANK_LINE.split(raw[max(cursor, opener - _AUTO_CONTEXT):opener])[-1]
    has_neighbor = has_next or following is not None
    suffix_truncated = stop > limit
    gap_end = suffix.rstrip()[-1:]
    if has_neighbor and not suffix_truncated and gap_end in {",", ":"}:
        # A complete first clause can still report the preceding quote.
        # Otherwise the unfinished clause leads into the next quote. A
        # lowercase continuation after two commas is an interrupted turn.
        sentences = split_sentences(suffix, accept_ambiguous_starts=True)
        if len(sentences) > 1:
            suffix = suffix[:sentences[0][1]]
        else:
            continues = (raw[following.end():].lstrip()[:1].islower()
                         if following is not None else next_continues)
            if gap_end == "," and body.rstrip().endswith(",") and continues and paragraph_end is None:
                has_neighbor = False
            else:
                suffix = ""
    return prefix, suffix, has_neighbor, suffix_truncated


def _iter_tagged_single_regions(region, in_speech, *, has_next, next_continues=False,
                                joins_paragraphs=False, has_paired_outside=False):
    """Assign independently tagged single quotes their own speech spans."""
    raw = region["text"]
    if not any(mark in raw for mark in _SINGLE_QUOTE_OPEN_CLOSE):
        yield region
        return
    cursor = 0
    for opener, start, end, closer in get_unambiguous_single_quoted_speech_spans(
            raw, joins_paragraphs=joins_paragraphs, follows_pair=joins_paragraphs and has_paired_outside):
        body = raw[start:end]
        prefix, suffix, has_neighbor, suffix_truncated = _get_single_quote_context(
            raw, opener, closer, cursor=cursor, has_next=has_next, next_continues=next_continues, body=body)
        try:
            role = _get_grounded_auto_quote_role(
                prefix, body, suffix, has_neighbor, True, suffix_truncated=suffix_truncated)
        except AutoQuoteRoleAbstention:
            # Without a reliable tag the original narration region stands.
            continue
        if role is None:
            if _ROW_QUOTED_THOUGHT_TAG.match(suffix):
                role = "SPOKEN"
            elif adjunct := _ROW_TAG_ADJUNCT.search(suffix):
                tag = _AUTO_REPORTING_CLAUSES[True][1].fullmatch(suffix[:adjunct.start()])
                if tag and (_is_auto_reporting_subject(tag, attached=True)
                            or _is_modified_plain_speaker_tail(tag, suffix)):
                    role = "SPOKEN"
        if role != "SPOKEN":
            continue
        # The legacy row matcher only locates repeated words. Step 1
        # already has the whole source and the tag proves this speech.
        if in_speech is not None and not in_speech(body):
            continue
        if prefix_text := raw[cursor:opener].strip():
            yield {"type": "NARRATOR", "text": prefix_text}
        yield {"type": "SPOKEN", "text": body}
        cursor = closer + 1
    if cursor == 0:
        yield region
    elif tail := raw[cursor:].strip():
        yield {"type": "NARRATOR", "text": tail}


def _iter_single_quote_regions_impl(source_text, source_regions, in_speech=None, *, joins_paragraphs=False):
    """Yield the original region index and each part split at a tagged single quotation."""
    source_cursor = 0
    has_single_openers = any(mark in source_text for mark in _SINGLE_QUOTE_OPEN_CLOSE)
    has_paired_outside = any(region["type"] == "SPOKEN" for region in source_regions)
    for idx, region in enumerate(source_regions):
        raw = region["text"]
        source_at = source_text.find(raw, source_cursor) if has_single_openers else -1
        if source_at != -1:
            source_cursor = source_at + len(raw)
        if region["type"] == "NARRATOR":
            next_is_spoken = idx + 1 < len(source_regions) and source_regions[idx + 1]["type"] == "SPOKEN"
            next_continues = False
            if source_at != -1 and next_is_spoken and raw.endswith(","):
                after = source_cursor
                while after < len(source_text) and source_text[after].isspace():
                    after += 1
                next_body = source_regions[idx + 1]["text"]
                next_continues = (next_body[:1].islower()
                                  and source_text[after:after + 1] in _PAIR_OPENERS
                                  and source_text.startswith(next_body, after + 1)
                                  and not _BLANK_LINE.search(source_text, source_cursor, after))
            parts = _iter_tagged_single_regions(
                region, in_speech, has_next=next_is_spoken,
                next_continues=next_continues,
                joins_paragraphs=joins_paragraphs,
                has_paired_outside=has_paired_outside)
            for part in parts:
                yield idx, part
        else:
            yield idx, region


def _iter_single_quote_regions(source_text, source_regions, in_speech=None):
    """Yield the original region index and each part split at a tagged single quotation."""
    return _iter_single_quote_regions_impl(source_text, source_regions, in_speech)


_default_iter_single_quote_regions = _iter_single_quote_regions
