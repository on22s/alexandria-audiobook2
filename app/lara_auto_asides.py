"""Find asides, dates and sounding devices beside a quotation.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from lazy_regex import lazy_compile
from qwen_align import (
    CLOSERS as _SENTENCE_CLOSERS,
    DOTTED_TITLE_PREFIXES,
    TERMINATORS as _SENTENCE_TERMINATORS,
    split_sentences,
)

_AUTO_COMPETING_UTTERANCE_v1 = lazy_compile(
    r"\b(?:recording|radio|loudspeaker|broadcast|voice)\s+"
    r"(?:repeated|announced|recited|played|called|uttered|spoke|was playing)\b", re.I)
_AUTO_SILENT_SOURCE_v1 = lazy_compile(r"\b(?:muted|inaudible|silenced|switched off|turned off)\b", re.I)
_AUTO_SOURCE_PLACE_v1 = lazy_compile(r"\b(?:in|inside)\s+(?:the|a)\s+(?:soundproof\s+)?([\w-]+)", re.I)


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
_AUTO_COMPETING_UTTERANCE = lazy_compile(
    rf"\b(?P<owner>{_AUTO_SOURCE})\s+"
    rf"{_AUTO_EMISSION_VERB}\b", re.I)
_AUTO_SILENT_STATE = r"(?:muted|inaudible|silent|silenced|gone|absent|switched off|turned off)"
_AUTO_SILENT_SOURCE = lazy_compile(
    rf"\b(?:(?:{_AUTO_SILENT_STATE}|no)\s+(?P<modified>{_AUTO_SOURCE})|"
    rf"(?P<subject>{_AUTO_SOURCE})\s+(?:is|was|remained|stayed|had been)\s+{_AUTO_SILENT_STATE})\b", re.I)
# A past day dates an emitter event and the silence evidence alike.
_AUTO_PAST_DAY = lazy_compile(
    r"\b(?:yesterday|last\s+(?:night|evening|week)|the\s+day\s+before|"
    r"the\s+(?:previous|prior)\s+(?:day|night|evening|morning|week))\b", re.I)
_AUTO_FRESH_PAST_DAY = lazy_compile(
    rf"{_AUTO_PAST_DAY.pattern}|\b(?:a\s+fortnight\s+(?:earlier|ago|before)|last\s+fortnight)\b", re.I)
# Silence stated inside a complement, a condition or a report is not asserted
# by the narration ("The log denied that no radio was audible").
_AUTO_UNASSERTED = lazy_compile(
    r"\b(?:whether|if|unless|lest|den(?:y|ies|ied)|doubt(?:s|ed)?|disput(?:e|es|ed)|"
    r"question(?:s|ed)?|wonder(?:s|ed)?|ask(?:s|ed)?|claim(?:s|ed)?|suppos(?:e|es|ed)|"
    r"imagin(?:e|es|ed)|pretend(?:s|ed)?|hop(?:e|es|ed)|fear(?:s|ed)?|wish(?:es|ed)?|"
    r"guess(?:es|ed)?|assum(?:e|es|ed)|believ(?:e|es|ed)|thinks?|thought|says?|said|"
    r"insist(?:s|ed)?|alleg(?:e|es|ed)|rumou?red|argu(?:e|es|ed)|suggest(?:s|ed)?)\b", re.I)
_AUTO_COMPLEMENT_THAT = lazy_compile(
    r"\bthat\s+(?=(?:no|not|the|a|an|its|his|her|their|our|my|your|this|these|those|"
    r"every|each|some|any|none|nothing|there|it|he|she|they|we|i)\b)", re.I)
# A factive report keeps its complement asserted unless it is itself negated.
_AUTO_FACTIVE_THAT = lazy_compile(
    r"\b(?:confirm(?:s|ed)?|show(?:s|ed)?|shown|prov(?:e|es|ed)|proven|establish(?:es|ed)?|"
    r"verif(?:y|ies|ied)|not(?:es|ed)|record(?:s|ed)?|found|knew|knows?)\s+$", re.I)
_AUTO_NEGATION = lazy_compile(r"\b(?:not|never|no\s+longer|nobody|no\s+one)\b|n[’']t\b", re.I)


_AUTO_TIME_TRANSITION = lazy_compile(
    r"\b(?:the (?:following|next) (?:day|morning|evening)|(?:days|weeks|months|years) later)\b", re.I)
# End the place at its nominal head. Adjacent heads form names such as
# "gallery annex". An unrecognized room gives no evidence of separation.
_AUTO_ROOM_HEAD = r"(?:booth|annex|room|hall|hallway|gallery|corridor|studio|chamber|office|theatre|theater)"
_AUTO_SOURCE_PLACE = lazy_compile(
    r"\b(?:in|inside)\s+(?:the|a)\s+(?P<isolated>soundproof\s+)?"
    rf"(?P<room>(?:(?!(?:a|an|the|{_AUTO_ROOM_HEAD})\b)[\w-]+\s+){{0,5}}"
    rf"{_AUTO_ROOM_HEAD}\b(?:\s+{_AUTO_ROOM_HEAD}\b)*)", re.I)
_AUTO_DEVICE_MODIFIERS = lazy_compile(
    r"\b(?P<article>the|a|an)\s+(?P<modifiers>(?:(?!(?:the|a|an)\b)[\w-]+\s+)*)$", re.I)


def _get_auto_device_identity(prefix, noun, *, definite=False):
    phrase = _AUTO_DEVICE_MODIFIERS.search(prefix)
    if phrase is None or (definite and phrase["article"].casefold() != "the"):
        return None
    return (*phrase["modifiers"].casefold().split(), noun.casefold())


_AUTO_EVENT_ASIDE = lazy_compile(
    r"\([^()]*\)|\[[^\[\]]*\]|—[^—]*—|,\s*(?:which|who)\b[^,;.!?]*,", re.I)
# A relative inside a fronted time adjunct belongs to that adjunct. Retain
# its opening words and closing comma for the assertion and date checks.
_AUTO_ADJUNCT_RELATIVE = lazy_compile(
    r"(\b(?:during|at|before|after)\s+(?:the|a|an)\s+[^,;.!?]*?)\s+"
    r"(?:that|which)\b[^,;.!?]*(?=,)", re.I)
_AUTO_DATE_COMPLEMENT = lazy_compile(
    r"\b(?:which|that\s+(?:the|a|an|they|we|he|she)|about|despite)\b", re.I)


def _has_past_auto_event_date(clause, mention, past_day):
    before = clause[:mention.start()]
    after = clause[mention.end():]
    # A relative modifying the object or an incidental topic has its own date.
    after = _AUTO_DATE_COMPLEMENT.split(after, maxsplit=1)[0]
    # A closed relative before the subject has already finished.
    before = re.sub(r"\bwhich\b[^,]*,", "", before, flags=re.I)
    return bool(past_day.search(before) or past_day.search(after))


_AUTO_ASIDE_CLOSERS = {"(": ")", "[": "]"}
# A dash aside must close inside its own sentence. Saved grammars recognise em
# dashes only. The fresh policy reads every plain-text dash spelling: a run of
# two or more hyphens ("--", the TeX "---"), and an en dash or horizontal bar
# with a letter or a space beside it, spaced or not ("radio–as if–played",
# "in 1914–1918–played"). A single hyphen ("well-known") and a dash between
# digits ("1914–1918") are not dashes (#2625 rounds 34-35), nor is a bar
# printed as a minus sign before a digit ("at –5 degrees", #2692).
_AUTO_DASH_ASIDE = lazy_compile(r"—[^—.!?;\n]*—")
_AUTO_HYPHEN_DASH = r"(?<!-)-{2,}(?!-)"
_AUTO_DASH_SIDE = r"[^\W\d_]|\s"
_AUTO_ASIDE_BARS = "–―‒⸺⸻"
_AUTO_FRESH_DASH_ASIDE = lazy_compile("|".join(
    # The lazy body ends the aside at the first closing dash of the same spelling.
    rf"{dash}[^.!?;\n]*?{dash}" for dash in (
        "—", _AUTO_HYPHEN_DASH,
        *(rf"(?:(?<={_AUTO_DASH_SIDE}){bar}(?!\d)|{bar}(?={_AUTO_DASH_SIDE}))" for bar in _AUTO_ASIDE_BARS))))
_AUTO_COMMA_RELATIVE = lazy_compile(r",\s*(?:which|who)\b[^,;.!?]*,", re.I)
_AUTO_RELATIVE_ASIDE = lazy_compile(r"\s*(?:which|who|whom|whose|that|where|when)\b", re.I)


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


_AUTO_SOURCE_WORD = lazy_compile(rf"\b{_AUTO_SOURCE}\b", re.I)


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
_AUTO_HOST_EMISSION = lazy_compile(_AUTO_COMPETING_UTTERANCE.pattern.replace(" ", r"\s+"), re.I)
_AUTO_HOST_SILENCE = lazy_compile(_AUTO_SILENT_SOURCE.pattern.replace(" ", r"\s+"), re.I)
_AUTO_FRESH_SOURCE = rf"(?:{_AUTO_SOURCE}|intercom)"
_AUTO_FRESH_EMISSION_VERB = (
    rf"(?:{_AUTO_EMISSION_VERB}|sounded|blared|began to play|had been playing)".replace(" ", r"\s+"))
_AUTO_FRESH_EMISSION = lazy_compile(rf"\b(?P<owner>{_AUTO_FRESH_SOURCE})\s+{_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_FRESH_SILENCE = lazy_compile(_AUTO_HOST_SILENCE.pattern.replace(_AUTO_SOURCE, _AUTO_FRESH_SOURCE), re.I)
# Only a direct device subject binds a date to its emission. In a passive
# "played by the radio" can also mean "played beside the radio". Leave
# that attachment, an intervening owner or a damaged aside undecided (#2925).
_AUTO_UNCERTAIN_EMISSION = lazy_compile(
    rf"\b(?:{_AUTO_FRESH_EMISSION_VERB}\s+(?:by|over)|came\s+over)\s+"
    rf"(?:[\w-]+\s+){{0,4}}{_AUTO_FRESH_SOURCE}s?\b|"
    rf"\b{_AUTO_FRESH_SOURCE}s\s+{_AUTO_FRESH_EMISSION_VERB}\b|"
    rf"\b{_AUTO_FRESH_SOURCE}s?\b(?:\s+(?:then|[\w-]+ly)\s+|"
    rf"\s+(?:of|in|near|on|at|by|from|under|behind)\s+(?:[\w’'-]+\x00?\s+){{1,5}}|"
    rf"\s*(?:[\[(—{_AUTO_ASIDE_BARS}]|{_AUTO_HYPHEN_DASH})[^.;!?\n]*?\b){_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_COMMA_INTERRUPTED_EMISSION = lazy_compile(
    rf"\b{_AUTO_FRESH_SOURCE},(?:[^,.;:!?]*,)+\s+{_AUTO_FRESH_EMISSION_VERB}\b", re.I)
_AUTO_DEVICE_ABSENCE_TAIL = lazy_compile(r"\s+(?:was|is)\s+audible\b", re.I)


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
_AUTO_NEGATIVE_DEVICE = lazy_compile(
    r"\b(?:no|(?:neither|nor)(?:\s+the)?|not\s+(?:one|a\s+single))\s+"
    r"(?:(?!(?:a|an|the|this|that|its|their|my|our|his|her)\b)[\w-]+\s+)*$", re.I)
_AUTO_REPORT_CONTENT = lazy_compile(
    r"\b(?:quoted|cited|repeated|relayed)\s+(?:an?|the)\s+(?:[\w-]+\s+){0,3}"
    r"(?:rumou?r|allegation|claim|guess|supposition)\s*$", re.I)
_AUTO_DEVICE_CONDITION = lazy_compile(r"\b(?:if|unless|whether)\b", re.I)
