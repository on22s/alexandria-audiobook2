"""Read single marks: labels, possessives, apostrophes, reopened speeches and range roles.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import itertools
import re
from typing import NamedTuple
from lazy_regex import lazy_compile
from linia_sentence_boundaries import _SENTENCE_STARTERS
from qwen_align import CLOSERS as _SENTENCE_CLOSERS
from silent_word_characters import remove_silent_word_characters
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    LOCAL_ELISION_RE as _LOCAL_ELISION,
    PAIRED as _PAIRED,
    _DASH_HEADING_SHAPE,
    is_inch_mark as _is_inch_mark,
    is_quote_reporting_tag as _is_quote_reporting_tag,
)

from roxy_quote_vocabulary import (
    QUOTE_MARKS,
    _AUTO_CLAUSE_PREPS,
    _AUTO_FINITE_PREDICATE,
    _AUTO_REPORT_DET,
    _PERSONAL_PRONOUN_SUBJECT,
    _QUOTE_CHARS,
    _REPORTING_VERBS,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _SIBLING_TAG_VERB_RE,
    _SINGLE_LINE_BREAK,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
    _TIME_UNIT,
)
from roxy_quote_marks import (
    _contains_paired_quote,
    _is_elided_word_before,
    _is_possessive_shaped_mark,
    _is_single_quote_opener,
)
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_auto_quote_roles import (
    _AUTO_EVENT_OR_TIME_NOUNS,
    _is_auto_sentence_dot,
    _is_auto_speaker_word,
    _is_title_case_phrase,
)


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


# The last mark of a speech's own words before its closer (#2568). An ASCII
# `--` is the plain-text dash and also ends one; a lone `-` does not, because
# before `’` it is usually an elision (`a-’owling`).
_SPEECH_SPAN_FINAL = frozenset(".!?…,—–")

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


def _is_cue_name(name):
    """Can these words before a colon name a speaker? A heading, an introductory phrase or a reporting clause is prose."""
    first = name.split()[0].casefold()
    return (first not in _SENTENCE_OPENING_WORDS
            and not _DASH_HEADING_SHAPE.match(name)
            and first not in {"translation", "again", "privately", "seriously"}
            and not re.fullmatch(_AUTO_CLAUSE_PREPS, first)
            and not _SIBLING_TAG_VERB_RE.match(name))


def _is_quoth_clause(name):
    """Is it `Quoth Tomas:`? "Quoth" is the one reporting verb that always stands before its speaker."""
    return name.split()[0].casefold() == "quoth"


def _is_lead_in_word(name):
    """Is the whole cue a word that starts a sentence (`So:`)? A pronoun can name a speaker."""
    word = name.strip()
    return word.capitalize() in _SENTENCE_STARTERS and not re.fullmatch(_PERSONAL_PRONOUN_SUBJECT, word)


# Common English lead-ins outside the shared sentence opener lists.
_LINKING_ADVERBS = frozenset({
    "accordingly", "additionally", "admittedly", "basically", "besides", "consequently", "conversely", "eventually",
    "finally", "furthermore", "hence", "incidentally", "indeed", "instead", "likewise", "moreover", "namely",
    "similarly", "specifically", "subsequently", "ultimately",
})
_SECOND_LABEL = lazy_compile(r"[:：]\s+\S")


def _is_no_single_name(name):
    """Is it a linking word (`Moreover—`), or a label with a second one behind its colon (`Q: Tomas:`)? (#4696)

    A colon without a space can stand inside a name (`Re:Tomas:`).
    """
    return name.split()[0].casefold().rstrip("—–―-") in _LINKING_ADVERBS or bool(_SECOND_LABEL.search(name))


_CORNER_BRACKET_SPEAKER_WORDS = frozenset({"all", "both", "everyone", "everybody", "it"})
_CORNER_BRACKET_THOUGHTS = frozenset({
    "ah", "eh", "hey", "hm", "hmm", "huh", "oh", "oops", "really", "seriously",
    "ugh", "uh", "um", "wait", "well", "whoa", "woah", "wow",
})


def _is_corner_bracket_thought_or_opener(name):
    """True when a bare cue before corner brackets is a thought lead-in or sentence opener (#4778).

    Genuine character cues with trailing `?` or `…` (`Girl?`, `Tomas…`, `Mara…`) and group/pronoun cues
    (`Both`, `All`, `It`, `She`) stay preserved.
    """
    words = name.split()
    first = words[0].casefold()
    stem = first.rstrip("?？…—–―-")
    is_opener = (
        stem not in _CORNER_BRACKET_SPEAKER_WORDS
        and re.fullmatch(_PERSONAL_PRONOUN_SUBJECT, stem) is None
        and (stem.capitalize() in _SENTENCE_STARTERS or stem in _SENTENCE_OPENING_WORDS
             or stem in _LINKING_ADVERBS
             or re.fullmatch(_AUTO_REPORT_DET, stem) is not None
             or re.fullmatch(_AUTO_CLAUSE_PREPS, stem) is not None)
    )
    if len(words) == 1 and is_opener:
        return True
    return _holds_printed_thought(name) and (is_opener or stem in _CORNER_BRACKET_THOUGHTS)


def _holds_printed_thought(name):
    """A script can print the unknown-speaker mark alone or after a name (`Girl???`)."""
    return any(set("?？…") & set(word.removesuffix("???")) for word in name.split())


_CUE_LINE_REACH = 160  # how much of the line behind a quotation is read
_CUE_TURN_REACH = 600  # how far away the cue of another turn can stand
_SCRIPT_TURN_REACH = 4096  # a name on its own line can head a long interview turn
_CUE_CLOSES = dict(_PAIRED)
_CUE_LINE_WORD = lazy_compile(r"[^\s,;:—–-]")
_CUE_LINE_END = lazy_compile(r'["“”「」『』\r\n]')
_STAGE_DIRECTION = lazy_compile(r"\([^()]+\)|\[[^\[\]]+\]")
_PRINTED_CUE = lazy_compile(
    r"^[^\S\r\n]*([^\s:：\"“”「」『』][^\r\n:：\"“”「」『』]{0,59}[:：])\s{0,8}([\"“「『])([^\"“”「」『』\r\n]{1,80})", re.MULTILINE)


def _has_neighbouring_cue(text, opener, close, *, reach=_CUE_TURN_REACH, allow_stage_direction=False):
    """Is the line of another turn printed near the quotation, as in a script?

    Only the text of the chunk counts, so a resume that reads the chunk alone gets the same answer. A list of
    contents repeats its labels too, but its quotations are titles. A long speech can reach into the text that is read
    here, and then its cue stands further back.
    """
    mark, start = text[opener], max(0, opener - reach)
    before = text.rfind(mark, 0, start)
    before_close = (text.find(_CUE_CLOSES.get(mark, mark), before + 1, opener)
                    if before >= 0 and not text[max(0, before - 1):before].strip() else -1)
    if before_close >= start:
        start = before
    end = close + reach

    def ends_speech(cue):
        cue_opener = cue.start(2)
        if cue_opener < start or opener <= cue_opener <= close:
            return False
        if cue.end(3) == len(text):
            return True  # This admitted chunk ends inside the neighbouring cue's quotation.
        closer = _CUE_CLOSES[cue[2]]
        cue_close = (before_close if cue_opener == before and before_close >= cue.end(3) else
                     text.find(closer, cue.end(3), min(end, cue_opener + reach)))
        # A turn can start nearby and run past the window. Beyond it, follow only this line.
        if cue_close < 0:
            stop = _CUE_LINE_END.search(text, cue.end(3))
            if not stop or stop[0] != closer:
                return False
            cue_close = stop.start()
        return (_ends_spoken_cue_line(text, cue_close, text[cue_opener + 1:cue_close])
                or allow_stage_direction and _is_stage_direction_tail(text, cue_close))

    return any(
        not _is_title_case_phrase(cue[3])
        and (found := _get_source_label_candidate("\n\n" + cue[1], cue[2]))
        and _is_cue_name(found[0]) and not _is_lead_in_word(found[0]) and not _is_quoth_clause(found[0])
        and not _is_no_single_name(found[0]) and ends_speech(cue)
        for cue in _PRINTED_CUE.finditer(text, max(0, start - _CUE_LINE_REACH), end))


def _is_stage_direction_tail(text, close):
    tail = _SINGLE_LINE_BREAK.split(text[close + 1:close + 1 + _CUE_LINE_REACH], maxsplit=1)[0].strip()
    return bool(_STAGE_DIRECTION.fullmatch(tail))


def _ends_spoken_cue_line(text, close, speech):
    """Check whether the sentence ends at the quotation or continues after it."""
    rest = text[close + 1:close + 1 + _CUE_LINE_REACH]
    word = _CUE_LINE_WORD.search(rest)
    if word and word[0].islower() and not _BLANK_LINE.search(rest, 0, word.start()):
        return False
    line = _SINGLE_LINE_BREAK.split(rest, maxsplit=1)[0]
    behind, next_line = line.strip(), rest[len(line):].lstrip()

    def is_whole(words):
        return words.rstrip(_SENTENCE_CLOSERS)[-1:] in _SENTENCE_END | set("—–-")

    return not (behind and not is_whole(speech) and behind[0] not in _SENTENCE_END and not is_whole(behind)
                and len(line) < _CUE_LINE_REACH and not next_line[:1].islower())


def _is_spoken_cue_line(text, opener, close, name, speech, *, own_line):
    """Check for a whole spoken line and seek another cue when the format is ambiguous (#4696)."""
    words = name.split()
    first_cf, head_cf = words[0].casefold(), words[-1].casefold()
    is_det = len(words) >= 2 and re.fullmatch(_AUTO_REPORT_DET, first_cf) is not None
    if is_det and (head_cf in _AUTO_EVENT_OR_TIME_NOUNS
                   or (re.fullmatch(_TIME_UNIT, head_cf) is not None
                       and not (len(words) == 2 and first_cf == "the" and head_cf == "second"))
                   or _DASH_HEADING_SHAPE.match(head_cf) is not None):
        return False
    doubtful = _is_title_case_phrase(speech) or _is_lead_in_word(name)
    script = own_line and name != name.upper() and not (is_det and _is_auto_speaker_word(head_cf))
    if not _ends_spoken_cue_line(text, close, speech):
        # A tag or stage direction can follow a turn in a script. Stage directions can
        # support another non-doubtful turn, but neither can make a title into a name.
        tail = _SINGLE_LINE_BREAK.split(text[close + 1:close + 1 + _CUE_LINE_REACH], maxsplit=1)[0].strip()
        return (not doubtful and bool(_STAGE_DIRECTION.fullmatch(tail) or _is_quote_reporting_tag(tail, inside_speech=True))
                and _has_neighbouring_cue(text, opener, close, allow_stage_direction=True))
    if doubtful:
        return _has_neighbouring_cue(text, opener, close)
    return not script or _has_neighbouring_cue(text, opener, close, reach=_SCRIPT_TURN_REACH, allow_stage_direction=True)


def _continues_previous_sentence(previous_tail, opener, raw, before):
    """True when a chunk cut left a reporting clause open right before this candidate cue."""
    if not (previous_tail and opener == len(raw) and not _BLANK_LINE.search(before)):
        return False
    # A cut can separate a reporting clause from its last name, even
    # after a period in a title such as "returned Mr. Vale:".
    prior = previous_tail.rstrip().rstrip(_SENTENCE_CLOSERS)
    return bool(prior and not _BLANK_LINE.search(previous_tail, len(previous_tail.rstrip()))
                and (prior[-1] not in _SENTENCE_END
                     or prior.endswith(".") and not _is_auto_sentence_dot(prior, len(prior) - 1)))


def _is_doubted_open_label(name, raw, opener, previous_tail, mark=""):
    """True when #4693, #4696 or #4778 doubted an unclosed cue that did not merely wait for a closer."""
    before = raw.rstrip()
    if _continues_previous_sentence(previous_tail, opener, raw, before):
        return False
    if before.endswith((":", "：")):
        return _is_cue_name(name)
    if _SINGLE_LINE_BREAK.search(raw, len(before)):
        return False
    if mark in ("「", "『"):
        return _is_no_single_name(name) or _is_corner_bracket_thought_or_opener(name)
    return _is_no_single_name(name) or _holds_printed_thought(name)


def _is_source_label(text, opener, close, name, raw, speech, previous_tail, next_head, *, before_label_doubts=False):
    """Check the actual outer quote before removing its printed cue (#2771).

    `before_label_doubts` gives the answer from before #4693 and #4696, which saved rows can have.
    """
    before = raw.rstrip()
    if _continues_previous_sentence(previous_tail, opener, raw, before):
        return False
    if not before_label_doubts and _is_no_single_name(name):
        return False
    if before.endswith((":", "：")):
        return _is_cue_name(name) and (before_label_doubts or not _is_quoth_clause(name) and _is_spoken_cue_line(
            text, opener, close, name, speech, own_line=bool(_SINGLE_LINE_BREAK.search(raw, len(before)))))
    if _SINGLE_LINE_BREAK.search(raw, len(before)):
        return False
    if text[opener] in "「『":
        return before_label_doubts or not _is_corner_bracket_thought_or_opener(name)
    if not before_label_doubts and _holds_printed_thought(name):
        return False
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

# A typed mark right behind a word opens nothing, also when italics marks, the dot of a short form or the dash of a hidden
# name stand between them (`_Tern_'s crew`, `Smith & Co.'s`, `Mr. B—'s`). The same goes for the Dutch words `'t` and `'s`
# (`'t Regende.`) if no mark behind punctuation follows in the paragraph.
_GLUED_APOSTROPHE = lazy_compile(
    r"(?<=\S)[‘'](?=s\b)|(?<=[^\W_][_*])'|(?<=[^\W_][_*]{2})'|(?<=\w\.)'(?=[a-z])"
    r"|[‘'](?=[st]\s)(?!(?:[^\n]|\n(?![^\S\n]*\n)){0,500}?[^\w\s]['’])")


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


def _is_apostrophe_shaped_opener(source, start):
    """True when the opener at `start` can be an apostrophe: a typed mark (`on the 'phone`), or `‘` before a lower-case word.

    Automatic quote conversion turns the apostrophe at the start of a word the wrong way (`on the ‘phone`, `‘Tis`).
    """
    return (source[start] == "'" or source[start + 1:start + 2].islower()
            or _STRAIGHT_SINGLE_ELISION.match(source, start + 1) is not None)


def get_copy_apostrophes(copy):
    """-> the places of the marks in `copy` that look like the opener of a quotation and are apostrophes (#4250).

    `copy` is a text whose speeches stand in `“…”`. No quotation inside a speech, or in the narration beside it, goes on
    behind the next of these marks. So `‘em` opens nothing in `“Give ‘em all,” he said. “The boys’ boat …”`.
    """
    found, has_closer = [], False
    for at in range(len(copy) - 1, -1, -1):
        if copy[at] in "“”":
            has_closer = False
        elif copy[at] in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(copy, at):
            if not has_closer and _is_apostrophe_shaped_opener(copy, at) or _LOCAL_ELISION.match(copy, at):
                found.append(at)
        elif copy[at] in "’'" and not copy[at + 1:at + 2].isalnum():
            has_closer = True
    return found


_AUTO_ELLIPSIS_BODY = lazy_compile(r"(?=[\s.…]*(?:…|\.\s*\.))[\s.…]+|\s*(?:…[?!]|—…)\s*")

# Keep the older spaced dots (including two dots) for a lone ellipsis.
# With other punctuation require an ellipsis or three dots (#3292, #3305).
# #3320 adds `⋯`, `‥`, two or more `・` or `。`, a run of mixed dots,
# a spaced dash, the horizontal bar and two leading marks (`?!…`).
# Take each row of dots whole. There are many ways to split one: each four dots more took almost five times longer (#3926).
# AFTER-PY310: use possessive repeats, `\.{3,}+` instead of `\.{3,}(?!\.)`, the same for `・` and `。` (3.11)
_PAUSE_BODY = lazy_compile(
    r"(?P<bare>(?=[\s.．…⋯‥]*(?:[…⋯‥]|[.．]\s*[.．]))[\s.．…⋯‥]+|\s*(?:・{2,}|。{2,})\s*)|"
    r"\s*(?:[—–―-]\s*|[?!？！]+)?(?:[…⋯‥]|[.．]{3,}(?![.．])|・{2,}(?!・)|。{2,}(?!。))+(?:[?!？！]+|[—–―-])?\s*")
