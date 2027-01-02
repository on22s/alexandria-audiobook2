"""Find the quoted spans that the reply may give a role, and the hints for them.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import re
import unicodedata
from lazy_regex import lazy_compile
from silent_word_characters import remove_silent_word_characters
from dialogue_spans import BLANK_LINE as _BLANK_LINE, _DASH_ENGLISH_FORMS, _DASH_TAG_FORMS

from roxy_quote_vocabulary import (
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    _AUTO_ARTICLE,
    _AUTO_BOUND_CONTEXT,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_CONTEXT,
    _AUTO_FINITE_PREDICATE,
    _AUTO_GROUNDED_TAIL,
    _AUTO_HINT_LATER_SPEECH_VERB,
    _AUTO_LEAD_WINDOW,
    _AUTO_NEIGHBOUR,
    _AUTO_ORDERED_POLICIES,
    _AUTO_ORIGIN_PREDICATE,
    _AUTO_REPORTED_LEAD,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SENTENCE_REACH,
    _AUTO_SPEECH_TAIL,
    _AUTO_SPEECH_VERB,
    _AUTO_WRITTEN_VETO,
    _CJK_LETTER,
    _FULL_STOP,
    _REPORTING_SUBJECT,
    _REPORTING_VERBS,
    _SENTENCE_END,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STRAIGHT_SINGLE_ELISION,
)
from roxy_quote_marks import _contains_paired_quote
from roxy_auto_quote_roles import (
    AutoQuoteRoleAbstention,
    _get_auto_event_prefix,
    _get_grounded_auto_quote_role,
    _get_legacy_auto_quote_choice,
    _get_legacy_auto_quote_role,
    _is_auto_letter_lead,
    _is_auto_plain_speaker_subject,
    _is_auto_quoted_noun_modifier,
    _mask_auto_abbreviation_dots,
)
from lara_single_quote_marks import (
    DashSpeech,
    OpenSpeech,
    ReplyRange,
    _AUTO_ELLIPSIS_BODY,
    _is_apostrophe_shaped_opener,
    _is_paragraph_continuation_opener,
    get_range_reach,
)
from lara_paired_quotes import _get_outer_quote_intervals, _paired_quote_intervals
from lara_single_quote_scan import _ends_on_speech_punctuation
from lara_pause_readings import _get_single_turn_source, _iter_single_pauses
from lara_single_turns import (
    _WRONG_CLOSER,
    _get_single_turn_marks,
    _get_single_turns,
    _is_single_opener_behind_word,
    _is_speech_running_into,
)
from lara_quoted_labels import _CJK_TERM_TAIL, _is_mid_sentence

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
                          spoken_openers=(), keeps_defaults=False, is_copy=False, earlier_reading=False,
                          before_asked_her=False, before_paragraph_join=False):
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
            # Match the tag as one word, but keep all span offsets in the
            # original text. Saved readings predate this check (#3245). In the
            # American copy of a book, its single marks are double ones.
            if (single or is_copy) and auto_quote_roles is True and not (earlier_reading or before_paragraph_join):
                prefix = remove_silent_word_characters(prefix)
                suffix = remove_silent_word_characters(suffix)
            attached = auto_quote_roles != GROUNDED_AUTO_QUOTE_ROLES
            try:
                role = _get_grounded_auto_quote_role(
                    prefix, body, suffix, has_next, auto_quote_roles, suffix_truncated=suffix_truncated,
                    earlier_reading=earlier_reading, before_asked_her=before_asked_her,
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
        assert soft_hint_sink is not None  # Only its branch collects hints.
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


def _get_open_speech_roles(text, open_ranges, single_spans, next_head, *, before_paragraph_join=False):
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
        spans = _get_auto_quote_spans(
            text, paired, singles, True, "", "", default_sink=guesses, keeps_defaults=True,
            before_paragraph_join=before_paragraph_join,
        ) or ()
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
                or (tail := _AUTO_HINT_TAIL_CLAUSE.match(text, end + 1)) and _AUTO_HINT_FOREIGN_SPEECH_VERB.search(tail[0])):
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
    from sieg_chunk_analysis import as_chunk_analysis
    analysis = as_chunk_analysis(analysis)
    spans = list(analysis.auto_quote_spans) if analysis.auto_quote_spans else None
    if auto_quote_roles is not True or not spans:
        return spans
    soft_marks = bool(analysis.later_quote_reading)
    hints = {(start, end) for start, end, _ in analysis.auto_quote_defaults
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
    from sieg_chunk_analysis import as_chunk_analysis
    analysis = as_chunk_analysis(analysis)
    spans = get_auto_quote_reply_spans(text, analysis, auto_quote_roles)
    if spans and analysis.dash_speeches:
        # The positional walk calls every gap narration. A separate title
        # on another line must not put an entire dash turn in such a gap.
        spans = _merge_dash_speeches(text, spans, analysis.dash_speeches)
    if spans and auto_quote_roles is True and analysis.reply_ranges:
        # The marks around these ranges still have their roles.
        spans = _merge_reply_ranges(spans, analysis.reply_ranges)
    if auto_quote_roles is not True or not spans or not analysis.auto_quote_defaults:
        return spans, ()
    # A hint after a cut does not free another, ordinary speech next to it.
    marks_agree = (analysis.auto_quote_marks_agree or analysis.chunk_quote_context.get("is_copy")
                   or "post_carry_start" in analysis)
    defaults = {(start, end) for start, end, role in analysis.auto_quote_defaults
                if not (marks_agree and role == "SPOKEN") and not _AUTO_ELLIPSIS_BODY.fullmatch(text, start + 1, end)}
    freed = {(start, end) for start, end, role in spans if role == "SPOKEN" and (start, end) in defaults}
    return [(start, end, None if (start, end) in defaults and not isinstance(role, (ReplyRange, DashSpeech)) else role)
            for start, end, role in spans], freed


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
