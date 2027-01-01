"""Read single marks beside an ellipsis, where a speech can pause.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import re
from functools import lru_cache
from lazy_regex import lazy_compile
from recall_core import tokens
from aisha_dash_dialogue import _DASH_ENGLISH_FORMS
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    LOCAL_ELISION_RE as _LOCAL_ELISION,
    PAIRED as _PAIRED,
    is_speech_opener_shaped as _is_straight_opener_shaped,
)

from roxy_quote_vocabulary import (
    _AUTO_ARTICLE,
    _AUTO_AUXILIARY,
    _AUTO_CONTEXT,
    _AUTO_DETERMINER,
    _AUTO_FINITE_VERB,
    _AUTO_MODIFIER,
    _AUTO_PLACEMENT_PREP,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SPEECH_VERB,
    _AUTO_WRITTEN_MEDIA_WORDS,
    _AUTO_WRITTEN_VERB_WORDS,
    _BEFORE_OPENER,
    _CHUNK_EDGE,
    _DISPLAYED_DETERMINERS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _LEADING_PAUSE_HALF,
    _LEXICAL_LABEL_CONTEXT,
    _LISTENER_NEGATION_RE,
    _PADDED_SINGLE_OPENER,
    _PAIR_OPENERS,
    _PAUSE_HALF,
    _PAUSE_OPENER,
    _PERSONAL_PRONOUN_SUBJECT,
    _QUOTED_CLAUSE_END,
    _SELF_PAIRED,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SOURCE_PREP_STOPS,
)
from roxy_quote_marks import (
    _get_open_pairs_after_mark,
    _is_single_quote_opener,
    _iter_single_quote_paragraph_ends,
    _paired_quote_mark_positions,
    _record_single_quote_closer,
    _single_quote_span_limit,
)
from roxy_auto_quote_roles import (
    _AUTO_AUDIBLE_PREDICATE,
    _AUTO_CLAUSE_INTRODUCER,
    _AUTO_NEGATION,
    _AUTO_ORIGIN_PREDICATE,
    _AUTO_PLAIN_NAME_ADJS,
    _AUTO_QUALIFIER_FRONTED_ADJUNCT,
    _AUTO_READING_HEAD,
    _AUTO_REPORT_ADVERB,
    _AUTO_VOCAL_NOUNS,
    _get_legacy_auto_quote_choice,
    _is_auto_plain_speaker_subject,
    _is_auto_speaker_word,
    _mask_auto_abbreviation_dots,
    _singular_auto_noun,
)
from lara_single_quote_marks import (
    OpenSpeech,
    _AUTO_ELLIPSIS_BODY,
    _NESTED_CLAUSE_BREAK,
    _PAUSE_BODY,
)
from roxy_speaker_phrases import _DEVICE_NAMING_VERB_PAT
from lara_paired_quotes import _get_outer_quote_intervals, _paired_quote_intervals
from lara_single_quote_scan import _scan_single_quoted_speech_spans, get_single_quoted_speech_spans

_PAUSE_CANDIDATE = lazy_compile(_PAUSE_OPENER + r"\s*(?:(?:[—–―-]|[?!？！]+)\s*)?(?:[…⋯‥]|[.．]\s*[.．]|・・|。。)")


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


def _get_writing_verb_pattern():
    """-> `write` and the regular verbs of `_AUTO_WRITTEN_VERB_WORDS` in every form (`copied`, `copy`, `copies`, `copying`).

    `noted` can mean "noticed", so it says nothing about the words behind it. The stem gets its silent `e` back or loses its
    doubled consonant, because `eras`, `taps` and `past` are no forms of `erased`, `taped` and `pasted`.
    """
    non_writing = frozenset({"bolded", "faded", "glued", "mounted", "nailed", "noted", "peeled", "pictured"})
    silent_e = re.compile(r"(?:[aeiouy][bcdfgjklmnpqrstvz]|ast|rv|dg|bl|u|\[sz\])$")
    no_silent_e = re.compile(r"(?:(?<![aeiou])[aeiou]{2}[bcdfgjklmnpqrstvz]|er|edit)$")
    forms = [r"(?:re)?w(?:rites?|rote|riting|ritten)"]
    for verb in _AUTO_WRITTEN_VERB_WORDS.split("|"):
        if not verb.endswith("ed") or verb in non_writing:
            continue
        stem = verb[:-2]
        if verb.endswith("ied"):
            forms.append(rf"{verb[:-3]}(?:y|ies|ied|ying)")
        elif re.search(r"(?:ch|sh|x|ss)$", stem):
            forms.append(rf"{stem}(?:ed|es|ing)?")
        elif stem[-1] == stem[-2]:
            forms.append(rf"{stem}(?:ed|ing)|{stem[:-1]}s?")
        elif silent_e.search(stem) and not no_silent_e.search(stem):
            forms.append(rf"{stem}(?:ed|ing|es?)")
        else:
            forms.append(rf"{stem}(?:ed|ing|s)?")
    return rf"(?:{'|'.join(forms)})(?![\w’'-])"


def _get_uttering_verb_pattern():
    """-> the verbs of `_AUTO_SPEECH_VERB` in every form (`cried`, `cry`, `cries`, `crying`), but only `said` of `say`."""
    return "(?:said|" + "|".join(
        rf"{verb[:-3]}(?:y|ies|ied|ying)" if verb.endswith("ied") else rf"{verb[:-2]}(?:ed|ing|s)?"
        for verb in dict.fromkeys(re.findall(r"[a-z]+ed", _AUTO_SPEECH_VERB))) + r")(?![\w’'-])"


_WRITING_VERB = _get_writing_verb_pattern()
_HEARING_VERB = r"(?:(?:over)?hear(?:s|d|ing)?|listen(?:s|ed|ing)?\s+(?:to|for))(?![\w’'-])"
_UTTERING_VERB = _get_uttering_verb_pattern()
_MEDIUM_VERB = rf"(?<![\w’'-])(?P<verb>(?P<spoken>{_HEARING_VERB}|(?P<uttered>{_UTTERING_VERB}))|{_WRITING_VERB})"
# `she's`, `that's` and `who's` hold a verb, so they are no possessive.
_OBJECT_DETERMINER = (rf"(?:(?!(?:{_PERSONAL_PRONOUN_SUBJECT}|it|that|there|here|what|who|where|when|how|why)[’']s)"
                      rf"{_AUTO_DETERMINER}|these|those|its)")
_OBJECT_WORD = (rf"(?!(?:{'|'.join(sorted(_AUTO_CLAUSE_INTRODUCER))}|about|{_PERSONAL_PRONOUN_SUBJECT}|{_OBJECT_DETERMINER})"
                rf"(?![\w’'-]))\w+(?:[’'-]\w+)*")
# The verb nearest to a quotation (`.*` is greedy), and its own object right before it: `copied down the notice on the wall`.
# `caught the “…”` and `made out the “…”` can mean eyes or ears (`perceived`).
_GOVERNING_VERB = lazy_compile(
    rf"^(?P<before>.*)(?:{_MEDIUM_VERB}|(?<![\w’'-])(?P<perceived>caught|catch(?:es|ing)?|ma(?:de|k(?:es?|ing))(?=\s+out\b))"
    rf"(?![\w’'-]))(?:\s+(?:down|out|up|over))?(?:\s+{_AUTO_MODIFIER})?\s+"
    rf"(?P<det>{_OBJECT_DETERMINER})(?P<noun>(?:\s+{_OBJECT_WORD}){{0,3}})"
    rf"(?P<place>(?:\s+{_AUTO_PLACEMENT_PREP}\s+{_OBJECT_DETERMINER}(?:\s+{_OBJECT_WORD}){{1,3}}){{0,2}})\s*$", re.I | re.S)
# Another verb with the same object: `heard and copied the notice`.
_SHARED_OBJECT_VERB = lazy_compile(rf"{_MEDIUM_VERB}\s+(?:and|or|but)\s+(?:\w+(?:[’']\w+)?\s+){{0,3}}$", re.I)
_BARE_WRITING_LEAD = lazy_compile(rf"(?<![\w’'-])(?P<verb>{_WRITING_VERB})\s*:?\s*$", re.I)
_CLAUSE_EDGE = lazy_compile(
    r"[,;:—–()]|\b(?:and|or|but|then|so|yet|while|when|as|after|before|because|until|that|which|who)\b", re.I)
_NEGATION = rf"(?:{_AUTO_NEGATION.pattern}|{_LISTENER_NEGATION_RE.pattern}|\bwithout\b)"
# `had not yet heard`, `no one had, until that day, heard`: the negated verb is still to come, so none of these words ends
# the clause. In `not until she heard the “…”` one of them has its own subject and does.
_ADVERBS_BEHIND_NEGATION = lazy_compile(
    rf"(?P<negation>{_NEGATION})(?:,?\s+(?:(?:until|before)\s+(?:that|this)(?:\s+\w+)?"
    rf"|{_AUTO_REPORT_ADVERB}|{_AUTO_AUXILIARY}|have|ever|even|as|yet|until|before)(?![\w’'-]))+,?"
    rf"(?!\s+(?:(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_DETERMINER})(?![\w’'-])|(?-i:[A-Z])))", re.I)

# `past`, `letters`, `cries` or `hearing` can also be no verb. Only the words before one of these forms can prove that it is,
# and without a proof the quotation has no role here. Forms that no noun shares need none.
_VERB_FORM = lazy_compile(r"(?:re)?wr|(?:over)?hear|listen|[\w-]+ed$|(?:said|caught|made)$", re.I)
_PREPOSITIONS = "|".join(sorted(_SOURCE_PREP_STOPS | _AUTO_CLAUSE_INTRODUCER))
_CLAUSE_START = r"(?:^|[,;:—–(\"”’»]|\b(?i:and|or|but|as|when|while|if|because)\b)\s*"
_LEAD_ADVERBS = rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}\s+$"
_CLAUSE_SUBJECT = (rf"{_CLAUSE_START}(?P<subject>(?i:{_AUTO_DETERMINER})(?:\s+(?!(?i:{_PREPOSITIONS})\b)[\w’'-]+){{1,3}}%s"
                   r"%s)(?:\s+(?:that|who|which))?")
# `the guard that shouts the order`, `Nela copies the notice`. A subject in `-s` takes no `-s` form: `the boy's cries`.
_THIRD_PERSON_LEAD = lazy_compile(
    r"(?:\b(?i:he|she|who|which)|"
    + _CLAUSE_SUBJECT % (r"(?<!s)", rf"|(?!(?i:{_PREPOSITIONS}|{_AUTO_DETERMINER})\b)[A-Z][\w’'-]*"
                                    r"(?:\s+[A-Z][\w’'-]*){0,2}(?<!s)")
    + ")" + _LEAD_ADVERBS)
# `hear the guard shout the word`, `heard a voice shouting this name`: the second verb has its subject right before it.
_HEARD_SUBJECT = rf"\b(?i:{_HEARING_VERB}\s+(?:{_AUTO_DETERMINER})(?:\s+[\w’'-]+){{1,2}})"
_BASE_FORM_LEAD = lazy_compile(
    rf"(?:\b(?i:i|you|we|they|who|which|to|(?:do|does|did|{_AUTO_AUXILIARY})(?:\s+{_PERSONAL_PRONOUN_SUBJECT})?|not)"
    rf"|{_HEARD_SUBJECT}|" + _CLAUSE_SUBJECT % (r"(?<=s)", "") + ")" + _LEAD_ADVERBS)
# `hearing the order, he ran`, `by copying the notice`, `she sat typing the words`. A noun in `-ing` has an article or an
# adjective before it and takes no object of its own: `at the public hearing`.
_ING_LEAD = lazy_compile(
    rf"(?:{_CLAUSE_START}|(?:\b(?i:{_PREPOSITIONS}|not|be|been|being|{_AUTO_AUXILIARY}|{_PERSONAL_PRONOUN_SUBJECT}\s+\w+)"
    rf"|{_HEARD_SUBJECT})(?:\s+{_AUTO_MODIFIER}){{0,2}}\s+)$")
# `in print the words “…”`, `painted in white letters the words “…”`: what the words are written with.
_WRITTEN_IN_LEAD = lazy_compile(r"\bin(?P<kind>\s+[\w’'-]+)?\s+$", re.I)

# Only a noun for a text can have the quotation as its words: `copied the notice “…”`, `wrote a story called “…”`, but not
# `pinned the guard “…”` or `as she typed the radio crackled “…”`. A colon can also follow a finished act (`He copied the
# file: “Done!”`), so there the noun must name the words themselves, not what carries them.
_TEXT_OBJECT = lazy_compile(
    rf"(?:^|\s)(?:{_AUTO_READING_HEAD}|{_AUTO_WRITTEN_MEDIA_WORDS}|{'|'.join(sorted(_INANIMATE_WRITTEN_SOURCE_NOUNS))})"
    rf"(?P<named>\s+(?:{_DEVICE_NAMING_VERB_PAT}|entitled|headed))?$", re.I)
_WORDS_OBJECT = lazy_compile(rf"(?:^|\s)(?!(?:sign|placard|plaque|board|card|page)$){_AUTO_READING_HEAD}$", re.I)
# What somebody can hear without a colon before the words: an utterance (`heard a voice say “…”`), or just what it was like
# (`heard a muffled “…”`). Physical written carriers (`sign`, `plaque`, `board`, `notice`) are no utterances.
_UTTERANCE_OBJECT = lazy_compile(
    rf"(?:^|\s)(?:(?!(?:sign|placard|plaque|board|card|page|passage|inscription|notice|posting|text)$)"
    rf"{_AUTO_READING_HEAD}|{_UTTERING_VERB}|say(?:ing)?|tell(?:ing)?)$", re.I)
_MODIFIER_OBJECT = lazy_compile(rf"\s*(?:{_AUTO_REPORT_ADVERB}\s+)?[\w’'-]+$", re.I)
_LAST_ADVERB = lazy_compile(rf"\s+{_AUTO_MODIFIER}$")
# `heard the man read “…”`: the quotation belongs to the second verb. In `heard a loudly shouted “…”` there is no second one.
_VERB_END = lazy_compile(
    rf"(?:\w(?<!ly)\s+{_AUTO_FINITE_VERB}|(?:^|\s)(?:{_WRITING_VERB}|reads?)(?:\s+(?:aloud|down|out|over))?)$", re.I)
# `“…,” said the man`: a tag of the speech before it.
_TAG_LEAD = lazy_compile(r"""(?:^|["”'’»」』])\s*$""")
# `“…!” she gasped.`, `“…!” one of the old guards shouted at her.`, `“…!” came the reply.`: a speech with its own tag. A later
# clause is none (`“…” twice and shouted`), and neither is a new sentence (`“…!” He shouted for her.`).
_VOCAL_TAG_VERB = "(?:" + "|".join(
    rf"{v[:-1]}(?:ed|es?|ing)" if v.endswith("e") else rf"{v}(?:{v[-1]}?(?:ed|ing)|e?s)?"
    for v in sorted(_AUTO_VOCAL_NOUNS)) + ")"
_OWN_TAG_WORD = (rf"(?:(?:{_PREPOSITIONS})\s+(?={_PERSONAL_PRONOUN_SUBJECT}\b|{_AUTO_DETERMINER}\s|[A-Z])"
                 rf"|(?!(?:{_PREPOSITIONS})\b)(?:[A-Z][\w’'-]*\.|[\w’'-]+)\s+)")
_OWN_TAG = lazy_compile(
    rf"\s*(?!(?i:{_PREPOSITIONS})\b|(?=[A-HJ-Z])(?i:{_PERSONAL_PRONOUN_SUBJECT}|the|an?)\b)"
    rf"(?:{_OWN_TAG_WORD}{{0,8}}?(?:{_UTTERING_VERB}|{_VOCAL_TAG_VERB}|{'|'.join(sorted(_DASH_ENGLISH_FORMS))})\b"
    rf"|(?:I|he|she|we|they|(?:some|every)(?:one|body)|{_AUTO_DETERMINER}\s+[\w’'-]+)\s+"
    rf"\w+(?:\s+{_AUTO_MODIFIER})?\s*(?:[^\w\s]|$))")
# A relative clause behind the quote can name the other medium: `heard the “…” that was printed on the sign`.
_WRITTEN_RELATIVE = lazy_compile(
    rf"\s*,?\s*(?:which|that)\s+(?:(?:{_AUTO_AUXILIARY}|been|being)\s+)+(?:{_AUTO_MODIFIER}\s+)?{_WRITING_VERB}", re.I)
_SPOKEN_RELATIVE = lazy_compile(rf"\s*,?\s*(?:which|that)\s+(?:\w+\s+){{0,4}}?(?:{_HEARING_VERB}|{_AUTO_SPEECH_VERB}\b)", re.I)
# `But when he copied the notice “…” fell off the wall`: the quote is the subject of the next clause. In `he had left before
# she copied the notice “…”` that clause came first, and `“…” printed on the card` can also describe the quote.
_FRONTED_CLAUSE = lazy_compile(
    rf"(?:(?!(?:{_AUTO_FINITE_VERB}|{_PERSONAL_PRONOUN_SUBJECT})\b)[\w’'-]+\s+){{0,6}}?"
    rf"(?:{_AUTO_QUALIFIER_FRONTED_ADJUNCT.pattern}|(?:if|unless)\b)", re.I)
_FRONTED_GERUND = lazy_compile(rf"(?:{_PREPOSITIONS})\s+(?:{_AUTO_MODIFIER}\s+)*$", re.I)
_MAIN_FINITE_TAIL = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?!{_WRITING_VERB}){_AUTO_FINITE_VERB}\b", re.I)
_LETTERING_OBJECT = lazy_compile(r"(?:^|\s)(?:words?|lines?|inscription|text|phrase|motto|slogan)$", re.I)


def _is_verb_use(verb, before, *, noun=""):
    """True when `verb` is certainly a verb behind the words `before`, or names what words are written with."""
    verb = verb.casefold()
    last = "".join(before.casefold().split()[-1:])
    if last in _DISPLAYED_DETERMINERS - {"that"} or last == "its":
        return False
    if verb.endswith("ing"):
        return _ING_LEAD.search(before) is not None
    if _VERB_FORM.match(verb):
        return True
    is_plural = verb.endswith("s") and not verb.endswith("ss")
    if medium := _WRITTEN_IN_LEAD.search(before):
        return (verb in ("chalk", "ink", "paint", "pencil")
                or (verb == "print" and not medium["kind"])
                or (verb == "letters" and bool(medium["kind"]) and _LETTERING_OBJECT.search(noun) is not None))
    lead = (_THIRD_PERSON_LEAD if is_plural else _BASE_FORM_LEAD).search(before)
    if lead is None:
        return False
    subject = lead.groupdict().get("subject")
    if subject is None:
        return True
    subject = subject.strip()
    # `Old posts the order`: the adjective is no name.
    return subject.casefold() not in _AUTO_PLAIN_NAME_ADJS and _is_auto_plain_speaker_subject(subject)


def _is_utterance_object(verb, det, noun):
    """True when `det noun` behind `verb` names something that somebody says: `the order`, `a voice cry`, `a muffled`."""
    noun = _LAST_ADVERB.sub("", noun)
    last = noun.split()[-1:]
    if not last or _UTTERANCE_OBJECT.search(noun) or _singular_auto_noun(last[0]):
        return True
    # `heard her recite “…”` has a verb there, `heard the boy “…”` a name, and `heard the song “…”` a title. Behind
    # `listened to the wind “…”` stands what makes the sound.
    return (det.casefold() != "her" and not verb.casefold().startswith("listen")
            and _MODIFIER_OBJECT.match(noun) is not None and not _TEXT_OBJECT.search(noun)
            and not _is_auto_speaker_word(last[0].casefold()))


def _has_bare_writing_lead(text, start):
    """True for `she wrote “…”`, but not for `behind the post “…”`."""
    prefix = text[max(0, start - _AUTO_CONTEXT):start]
    lead = _BARE_WRITING_LEAD.search(prefix)
    return lead is not None and _is_verb_use(lead["verb"], prefix[:lead.start()])


def _get_governing_verb_role(text, start, end):
    """-> the role that the quote `text[start:end + 1]` has as the object of its own verb, or None without a clear one.

    Heard words are speech and copied ones are narration. Only the nearest verb counts, and only for a quote in its own
    object: `I heard the bell and copied the notice “…”` copies, and `I copied the card, but I heard the “…”` hears.
    Words that somebody caught or made out can be seen or heard. Only a noun for a cry makes them speech: `caught the cry
    “…”`, unless the text behind the quote says that somebody painted or never spoke it. A relative clause about a sound, a
    speaker, an origin or a text is "AMBIGUOUS", and the reply decides. Words can echo off a wall or in a mind, and somebody
    can shout or write them, so no such clause proves that anybody spoke (#3354).
    """
    # A comma closes the clause before a speech (`she said, pinning the notice, “Go!”`). A colon introduces the words.
    prefix, colon = re.subn(r"\s*:\s*$", "", text[max(0, start - _AUTO_CONTEXT):start])
    suffix = text[end + 1:end + 1 + _AUTO_CONTEXT]
    clause = _GOVERNING_VERB.search(_AUTO_SENTENCE_BREAK.split(_mask_auto_abbreviation_dots(prefix))[-1])
    if not clause:
        return None
    verb = clause["verb"] or clause["perceived"]
    if not _is_verb_use(verb, clause["before"], noun=clause["noun"]):
        return None
    before, noun, is_heard = clause["before"], clause["noun"], bool(clause["spoken"] or clause["perceived"])
    follower = "".join(re.findall(r"^\s*([^\W\d_]+)", suffix)).casefold()
    if not noun and follower and follower not in _AUTO_CLAUSE_INTRODUCER:
        return None  # `heard the “Stop!” sign fall`: the quote belongs to the noun behind it.
    if clause["det"].casefold() == "that" and not _WORDS_OBJECT.search(noun) and (
            noun or not is_heard or follower not in ("that", "which")):
        return None  # `heard that neither “…”` and `wrote that “…”`, but not `heard that “…” which rang out`
    if clause["uttered"] and _TAG_LEAD.search(before):
        return None  # `“Go,” said the old “Captain”` names the speaker.
    shared = _SHARED_OBJECT_VERB.search(before)
    if shared and bool(shared["spoken"]) != is_heard:
        return None
    own = _ADVERBS_BEHIND_NEGATION.sub(r"\g<negation>", before[:shared.start()] if shared else before)
    if re.search(_NEGATION, _CLAUSE_EDGE.split(own)[-1], re.I):
        return None
    clause_lead = re.split(r"[,;:—–()]", before)[-1].lstrip()
    verb_low = verb.casefold()
    ambiguous_clause_verb = (not _VERB_FORM.match(verb_low) and not verb_low.endswith("ing")
                             and not _WRITTEN_IN_LEAD.search(before)
                             and not re.search(r"\b(?:that|who|which|to)\s+$", before, re.I))
    if _MAIN_FINITE_TAIL.match(suffix) and (_FRONTED_CLAUSE.match(clause_lead) or ambiguous_clause_verb
                                            or verb_low.endswith("ing") and _FRONTED_GERUND.match(clause_lead)):
        return None
    if is_heard:
        if clause["place"] or _VERB_END.search(noun) or not (colon or _is_utterance_object(verb, clause["det"], noun)):
            return None
        written = _WRITTEN_RELATIVE.match(suffix)
        if not clause["perceived"]:
            return None if written else "SPOKEN"
        # `that rang out. Nobody moved.`: only the clause itself can deny the words.
        sentence = _AUTO_SENTENCE_BREAK.split(_mask_auto_abbreviation_dots(suffix), maxsplit=1)[0]
        marker = re.match(r"^\s*,?\s*(which|that)\b", sentence, re.I)
        leading_aside = r"^\s*,[^,]+,"
        relative = sentence
        if marker:
            # A paired comma immediately after the marker introduces an aside, not the end of the relative clause.
            relative = re.sub(leading_aside, " ", sentence[marker.end():], count=1)
            sentence = f"{marker[1]}{relative}"
            written = _WRITTEN_RELATIVE.match(sentence)
        if _singular_auto_noun("".join(noun.split()[-1:])) in _AUTO_VOCAL_NOUNS:
            # A reduced passive can describe the words. A later action can take them as its object. `“…!” Printed orders lay
            # on the desk.` starts a new sentence, because the quote holds the mark that ends the one before it.
            reduced_written = (rf"(?!\s*(?-i:[A-Z][a-z]))\s*,?\s*(?!then\b)(?:{_AUTO_MODIFIER}\s+)?"
                               rf"(?=[\w-]+ed\b|(?:re)?written\b){_WRITING_VERB}(?!\s+(?:it|them)\b)")
            if written or re.match(reduced_written, sentence, re.I):
                return "AMBIGUOUS"
            cry_edge = rf"{_CLAUSE_EDGE.pattern}|\b(?:if\b|even\s+if\b|(?!even\b){_AUTO_QUALIFIER_FRONTED_ADJUNCT.pattern})"
            own = re.split(cry_edge, relative, maxsplit=1, flags=re.I)[0] if marker else ""
            negation = _AUTO_NEGATION.search(own)
            if negation:
                # The negation must govern the vocal act itself.
                remainder = re.sub(leading_aside, " ", relative[negation.end():], count=1)
                clause = re.split(cry_edge, remainder, maxsplit=1, flags=re.I)[0]
                auxiliary = rf"^\s*(?:(?:{_AUTO_AUXILIARY}|{_AUTO_REPORT_ADVERB}|do|does|did|be|been|being|ever|even)\s+)*"
                predicate = re.sub(auxiliary, "", clause, count=1, flags=re.I)
                voice = (rf"^(?!(?:answer|repl|rejoin|retort)\w*\b)(?:{_HEARING_VERB}|{_UTTERING_VERB}|"
                         r"speak(?:s|ing)?|spoke|spoken|utter(?:s|ed|ing)?|voic(?:e[ds]?|ing))\b")
                if re.match(voice, predicate, re.I) or _AUTO_AUDIBLE_PREDICATE.match(predicate):
                    return "AMBIGUOUS"
            return "SPOKEN"
        own = _CLAUSE_EDGE.split(relative, maxsplit=1)[0] if marker else ""
        is_open = (written or re.search(_NEGATION, own, re.I) or _SPOKEN_RELATIVE.match(sentence)
                   or _AUTO_AUDIBLE_PREDICATE.match(relative) or _AUTO_ORIGIN_PREDICATE.match(relative))
        return "AMBIGUOUS" if is_open else None
    if noun:
        text_object = (_WORDS_OBJECT if colon else _TEXT_OBJECT).search(noun)
        # `as she typed the radio called “…”`: the object of the first verb can be the subject of the next one.
        if not text_object or text_object.groupdict().get("named") and _FRONTED_CLAUSE.match(clause_lead):
            return None
    if (_OWN_TAG.match(suffix) or _SPOKEN_RELATIVE.match(suffix) or _AUTO_AUDIBLE_PREDICATE.match(suffix)
            or _AUTO_ORIGIN_PREDICATE.match(suffix)
            or _AUTO_VOCAL_NOUNS.intersection(clause["place"].casefold().split())):
        return None
    return "NARRATOR"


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


def _is_open_worded_cut_tail(whole, open_start):
    """True when `whole[open_start:]` opens a single worded turn left open at the cut."""
    opener = whole[open_start]
    if opener in _SELF_PAIRED:
        return _is_straight_opener_shaped(whole, open_start) and bool(tokens(whole[open_start + 1:]))
    return opener in _PAIR_OPENERS and bool(tokens(whole[open_start + 1:]))


def _get_uncut_reading(text, before, after, leading, trailing, trailing_open, analysis):
    """-> the analysis of the chunk without what its edges cut, with the offsets of `text`.

    The halves of a cut pause say nothing about the quotes between them, and a speech that runs into or out of the chunk
    is no quote of the rest. An edge that nothing cuts keeps its neighbour.
    """
    from roxy_quote_regions import analyze_outer_quote_regions  # That module imports this one.
    context = analysis.get("chunk_quote_context", {})
    # `before_asked_her` comes with #4305. Until then no context has it.
    options = {key: context[key]
               for key in ("mixed_siblings", "earlier_reading", "is_copy", "before_post_carry", "before_asked_her",
                           "before_paragraph_join", "before_label_doubts")
               if key in context}
    start, end = len(leading), len(text) - len(trailing)
    if not leading:
        if analysis.get("initial_depth") and analysis.get("outer_quote_closers"):
            start = analysis["outer_quote_closers"][0] + 1
        else:
            options["previous_tail"] = before
    if trailing_open is not None:
        end, options["next_head"] = trailing_open, text[trailing_open:] + after
    elif not trailing:
        options.update(next_head=after, allow_open_end=context.get("allow_open_end", False))
    uncut = " " * start + text[start:end] + " " * (len(text) - end)
    return analyze_outer_quote_regions(uncut, auto_quote_roles=True, **options)


def _get_positional_spans(text, intervals, governed, uncut, edges):
    """-> a role for each quote: its verb's, else the one of the `uncut` reading. Where that has none, the marks decide."""
    spans = [(a, b, governed.get((a, b), role)) for a, b, role in uncut.get("auto_quote_spans") or ()]
    # `‘He met the girls’` in an open speech is no quote of a reading that knows its quotes.
    for a, b in governed if spans else intervals:
        if all(b < start or a > end for start, end, _ in spans):
            role = governed.get((a, b), "NARRATOR" if text[a] in _SINGLE_QUOTE_OPEN_CLOSE else "SPOKEN")
            spans.append((a, b, "SPOKEN" if _PAUSE_BODY.fullmatch(text, a + 1, b) else role))
    return _join_pause_spans(text, sorted(spans, key=lambda span: span[:2]), edges)


def _get_split_pause_reading(before, text, after, mixed_siblings, analysis, *, open_turn=False):
    """Restore delimiters to check pairing only. Keep this chunk's own roles (#3305)."""
    prefix, leading = _get_pause_across_cut(before, text)
    trailing, suffix = _get_pause_across_cut(text, after)
    if not prefix and not suffix:
        return {}
    # Up to its closer, a carried double-quoted speech has no narration for a verb to govern. Without one that is all of
    # the chunk.
    carry_end = 0
    if analysis.get("initial_depth"):
        carry_end = next(iter(analysis.get("outer_quote_closers") or ()), len(text)) + 1
    whole = prefix + text + suffix
    # A punctuation-only opener can look like a closer, especially when
    # the next quote touches this one. The cut already gives us the pair.
    # Its guillemets can also run against those of the rest (#3355).
    carried = len(prefix) + len(leading) if prefix.startswith(("«", "»")) else 0
    stop = len(prefix) + len(text) - len(trailing) if trailing.startswith(("«", "»")) else len(whole)
    unpaired = []
    paired = _paired_quote_intervals(whole, carried, stop, [], unpaired, keep_open_turn=True)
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
    if stop < len(whole):
        paired.append((stop, len(whole) - 1))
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
    unsettled = [(a, b) for a, b in intervals if a >= carry_end and _is_unsettled_pause_neighbor(text, a, b)]
    governed = {(a, b): role for a, b in unsettled if (role := _get_governing_verb_role(text, a, b))}
    if governed:
        # The verb decides, so the role is no guess that a reply can override. Every other quote reads as it does in a
        # chunk that no pause crosses, and its guesses stay guesses. An ambiguous quote has no role here.
        governed = {pair: None if role == "AMBIGUOUS" else role for pair, role in governed.items()}
        opens_at = None if trailing_open is None else trailing_open - len(prefix)
        uncut = _get_uncut_reading(text, before, after, leading, trailing, opens_at, analysis)
        positional = _get_positional_spans(
            text, intervals, governed, uncut, edges if opens_at is None else [*edges, (opens_at, len(text), "SPOKEN")])
        reading["auto_quote_defaults"] = tuple(
            span for span in uncut.get("auto_quote_defaults", ()) if span[:2] not in governed)
        spans = uncut.get("auto_quote_spans")
        roles = {span[:2]: span[2] for span in positional}
        if spans or any(roles.get(pair) != ("NARRATOR" if text[pair[0]] in _SINGLE_QUOTE_OPEN_CLOSE else "SPOKEN")
                        for pair in intervals):
            # The marks alone would voice a copied `“…”` and narrate a heard
            # `‘…’`. Bind every quote of the chunk by position, so a live and a
            # saved reply get one answer.
            return {**reading, "auto_quote_spans": positional, "auto_quote_pauses": None}
        # The words of a heard quote are speech on resume as well.
        reading["check_cut_word_roles"] = True
    if (prefix.startswith("‘") or trailing.startswith("‘")) and unsettled:
        if spans:
            if any(_AUTO_ARTICLE.search(text[max(0, a - _AUTO_CONTEXT):a]) for a, _ in unsettled):
                # A cut is not evidence for an embedded quote. Keep the original
                # partition and the original spelling requirement at this boundary.
                return {**reading, "auto_quote_literal_cut": True, "auto_quote_pauses": edges}
        elif regions := _get_literal_pause_regions(analysis["regions"], leading, trailing):
            reading.pop("auto_quote_unverified", None)
            reading["regions"] = regions
            if any(_has_bare_writing_lead(text, a) for a, _ in unsettled):
                # The marks voice `she wrote “…”`, and no object proves it. A
                # resume keeps the original spelling requirement there.
                reading["auto_quote_literal_cut"] = True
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
        elif governed:
            # The words prove the heard quote, so its retained delimiters pass as well.
            reading["auto_quote_spans"] = positional
    return reading
