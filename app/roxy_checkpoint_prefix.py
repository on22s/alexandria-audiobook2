"""Checkpoint prefix validity checks under current segmentation rules."""

import bisect
import itertools
import math
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from sieg_chunk_analysis import ChunkAnalysis
from lazy_regex import lazy_compile
from lara_quoted_labels import _matches_region_partition
from recall_core import tokens
from quotation_style import QUOTATION_STYLE_KEY
from linia_sentence_boundaries import _SENTENCE_STARTERS
from qwen_align import DOTTED_TITLE_PREFIXES
from chunk_quality import MAX_OUTPUT_SOURCE_RATIO, MIN_OUTPUT_SOURCE_RATIO
from bracket_roles import (
    SYSTEM_SPEAKER,
    is_bracket_system_row,
    is_model_system_allowed,
)

from roxy_quote_vocabulary import (
    _CHECKPOINT_QUOTE_MARK,
    STEP1_READING_POLICIES,
    STEP1_READING_CURRENT,
    _CLAUSE_SUBJECT,
    _DOUBLE_QUOTE_PAIRS,
    _HISTORY_SUBJECT,
    _MARKED_SUBJECT,
    _MARKING,
    _MODAL,
    _PAIRED_CLOSERS,
    _PAIR_OPENERS,
    _PATH_CONDITIONS,
    _POSSESSIVE,
    _PRINTED_LABEL,
    _REPORTING_SUBJECT,
    _SINGLE_QUOTE_MARKS,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _STATEMENT_START,
    _UNASSERTED,
    normalize_step1_reading,
    resolve_quote_reading_policy,
)
from roxy_auto_quote_roles import classify_lexical_quote_regions
from roxy_single_quote_spans import (
    _get_clippable_destination,
    _paired_quote_ranges,
    get_single_quoted_speech_spans,
)
from roxy_quote_regions import analyze_outer_quote_regions
from roxy_system_quotes import (
    _get_expected_resolutions,
    _is_resolution_consistent,
    get_lexical_question,
    get_marks_reading,
    get_system_mask_views,
    get_system_quote_analysis,
    is_segment_quality_accepted,
    iter_chunk_quote_analyses,
)
from roxy_divider_rows import get_divider_reconciled_rows
from roxy_segment_quality import (
    get_segment_finding_evidence,
    validate_segment_quality,
)

_PATH_NOUNS = frozenset({"bridge", "corridor", "lane", "passage", "path", "road", "tunnel", "walkway"})
_EXPLICIT_NAME = lazy_compile(
    rf"{_STATEMENT_START}(?:{_POSSESSIVE}\s+(?:full\s+)?name\s+(?:was|is)|"
    rf"{_MARKED_SUBJECT}(?:\s+on\s+{_MARKED_SUBJECT})?\s+(?:clearly\s+)?(?:gave|listed|recorded|identified|named)\s+"
    rf"(?:{_POSSESSIVE}\s+(?:full\s+)?name|him|her|them)\s+as)\s+$", re.I)
_QUOTED_ASSIGNMENT = lazy_compile(
    rf"{_STATEMENT_START}(?:they|she|he|we|I)\s+(?:called|addressed)\s+"
    r"(?:him|her|them|me|us|you)\s+(?:as\s+)?$", re.I)
_PRINTED_POST = lazy_compile(
    rf"{_STATEMENT_START}{_MARKED_SUBJECT}\s+listed (?:the bearer['’]s|the) post(?: of [^.!?]+)?\.\s*"
    rf"(?:it|{_MARKED_SUBJECT}) read\s*$", re.I)


# The naming clause can extend through a completed past event. An instruction
# with a prospective time clause ("March until I give the signal") stays open.
_PAST_NAME_DURATION = lazy_compile(
    r"\s+(?:until|(?:long\s+)?after)\s+(?:she|he|they|we|I)\s+"
    r"(?:had\s+(?:been|gone|left|[a-z]+ed)|left|was|were)\b", re.I)
_PRINTED_ROLE = lazy_compile(
    r"(?:personal|senior|consulting|research|field|relief)\s+"
    r"(?:physician|assistant|liaison)(?:\s+(?:temporarily\s+)?(?:assigned|reassigned))?\s+to", re.I)
# In a naming or inscription predicate the assertion itself must be true.
_TITLE_IDENTITY = lazy_compile(
    rf"\s+(?:appear(?:ed|s)\s+on\s+{_MARKED_SUBJECT}\b|"
    rf"(?:was|were|is)\s+(?:{_POSSESSIVE}\s+(?:full\s+)?name|"
    r"(?:the|an?)\s+(?:minister|doctor))\b)")

# An action independently identifies its subject even when it never happened.
# Keep the head case-sensitive: a following surname such as "Read" or "Rose"
# is not a predicate. Only ordinary manner/frequency modifiers license a head.
_ACTION_MODIFIER = (r"(?:quietly|silently|slowly|quickly|carefully|patiently|calmly|gently|"
                    r"promptly|usually|often|sometimes|always|rarely|never)")
# "Stood for" can describe what a name denotes. "Referred to" needs
# evidence of a person's act of reference, not merely a possible referent.
_STAND_COMPLEMENT = r"(?!\s+for\b)"
_PERSONAL_REFERENCE = (rf"(?=\s+to\s+{_POSSESSIVE}\s+(?:(?:earlier|previous|former|own)\s+)?"
                       r"(?:postings?|letters?|work|speech|remarks?)\b)")
# These heads also predicate an expression ("call to mind", "count among").
# License only the personal request or the transitive counting construction.
_ACTION_BASE = (rf"(?:answer|arrive|bring|call(?=\s+for\s+{_POSSESSIVE}\s+)|catch|close|come|"
                rf"count(?=\s+(?:the|an?|{_POSSESSIVE})\s+)|deliver|draw|drink|drive|eat|enter|find|get|"
                r"give|go|hear|hold|keep|lead|leave|look|make|meet|open|put|"
                rf"read|refer{_PERSONAL_REFERENCE}|rescue|return|rise|run|say|see|sign|sit|speak|stand{_STAND_COMPLEMENT}|"
                r"take|tell|wait|walk|work|write)")
# Keep inflections of known actions. An arbitrary -ed head can instead
# predicate denotation or existence of the expression itself.
_REGULAR_PAST = (r"(?:answered|arrived|bolted|carried|cleaned|closed|delivered|entered|fixed|looked|lowered|opened|polished|repaired|"
                 rf"referred{_PERSONAL_REFERENCE}|rescued|returned|signed|unlocked|waited|walked|welcomed|worked)")
_PARTICIPLE = (rf"(?:{_REGULAR_PAST}|brought|caught|come|found|gone|heard|held|kept|left|made|"
               rf"met|put|read|said|sat|seen|spoken|swept|stood{_STAND_COMPLEMENT}|taken|told|written)")
_TITLE_ACTION = lazy_compile(
    rf"\s+(?:{_ACTION_MODIFIER}\s+)*(?:(?:did|does|do)(?:\s+not|n['’]t)?\s+"
    rf"(?:{_ACTION_MODIFIER}\s+)*{_ACTION_BASE}|"
    rf"(?:was|were|is|are)(?:\s+not|n['’]t)?\s+(?:{_ACTION_MODIFIER}\s+)*"
    rf"(?:carrying|reading|writing|walking|working|waiting|sitting|standing{_STAND_COMPLEMENT}|speaking|looking|holding)|"
    rf"(?:has|had|have)(?:\s+not|n['’]t)?\s+(?:already\s+|{_ACTION_MODIFIER}\s+)*{_PARTICIPLE}|"
    rf"{_REGULAR_PAST}|signs|opens|walks|enters|waits|arrives|returns|"
    rf"led|leads|reads?|wrote|writes|went|goes|(?:stood|stands){_STAND_COMPLEMENT}|sat|sits|took|takes|"
    r"left|leaves|spoke|speaks|put|kept|rose|ran|came|brought|caught|swept|drew|drank|drove|"
    r"ate|found|gave|got|heard|held|made|met|said|saw|told)\b")
_OBJECT_NOUN = (rf"(?:the|an?|{_POSSESSIVE})\s+"
                r"(?:(?!(?:and|or|but|if|that|which|who|whom)\b)[a-z]+\s+){1,4}")
_SUBORDINATE_MODAL = lazy_compile(
    rf"\s+{_OBJECT_NOUN}(?:(?:that|which|who|whom)\s+(?:{_CLAUSE_SUBJECT}\s+)?|"
    rf"{_CLAUSE_SUBJECT}\s+)(?P<modal>{_MODAL})\s+[a-z]+\b")
_REPORTED_MODAL = lazy_compile(
    rf"\s+(?:that\s+)?{_CLAUSE_SUBJECT}\s+(?P<modal>{_MODAL})\s+[a-z]+\b")

# A particle and a role complement can predicate adoption of the expression
# itself ("took off as a name"). Its grammatical subject need not be a person.
_LABEL_COMPLEMENT = lazy_compile(
    # Particles and predicative complements ("took hold", "looked promising")
    # can precede a subject role. A determiner starts a separate object.
    rf"\s+(?P<before_role>(?:(?!(?:an?|the|{_POSSESSIVE}|me|him|them|it|us|you|she|he|they|"
    r"we|and|or|but|if|as)\b)[a-z]+\s+){0,5})as\s+"
    r"(?:(?:an?|the|their|its)\s+)?(?:[a-z]+\s+){0,2}(?:nickname|name|label|title)"
    r"(?=$|[,;:]|\s+(?:for|of|in|among|at|on)\b)")
# In these transitive frames the proposed role belongs to the object.
# A direct quotation arrives as "quoted words". Keep "read well as a name"
# and "looked promising as a name" available as descriptions of the subject.
_LABELED_OBJECT = lazy_compile(
    r"(?:(?:write|writes|wrote|written|writing)(?: down)?|put (?:down|forward)|"
    r"(?:read|reads|reading) out) (?!(?:down|itself)\b)[a-z]+(?: [a-z]+)*|"
    r"(?:say|said|speak|speaks|spoke|spoken|speaking|read|reads|reading) "
    r"(?:(?:aloud|out) )?(?:quoted words|initials|names|labels|nicknames)"
    r"(?: (?:aloud|out loud|once|twice|again|softly|quietly|loudly|slowly|quickly|"
    r"calmly|gently|clearly|firmly|plainly|carefully|smoothly|distinctly|briefly)){0,2}")
# A bare "caught on", including a time or place adjunct, can describe
# adoption. A prepositional object and a second, physical result sharing the
# subject distinguish a person snagging on something.
_CAUGHT_ON = lazy_compile(r"\s+on\b")
_GARMENT = rf"{_POSSESSIVE}\s+(?:coat|sleeve|shirt|belt|jacket|dress|skirt|cloak)\b"
_RESCUER = rf"(?:{_REPORTING_SUBJECT}|(?:two|three|several|both)\s+[a-z]+)"
_ATTACHMENT_PARTICIPLE = (
    rf"(?:(?:tearing|ripping|snagging|rending)\s+{_GARMENT}|"
    rf"(?:dangling|hanging)\s+(?:there\s+)?(?:by|from)\s+{_POSSESSIVE}\s+[a-z]+)"
    rf"(?:\s+(?:as|while|when|before|until)\s+(?:{_REPORTING_SUBJECT}|it)\s+"
    r"(?:[a-z]+\s+){0,5}[a-z]+)?")
_ATTACHMENT_RESULT = lazy_compile(
    rf"\s+on\s+(?:the|an?|{_POSSESSIVE})\s+(?:"
    r"(?:[\w'-]+\s+){1,4}"
    r"and\s+(?:(?:dangled?|hang|hung|stay(?:ed)? suspended)\s+(?:there\s+)?"
    rf"(?:(?:by|from)\s+{_POSSESSIVE}\s+[a-z]+|"
    rf"until\s+{_RESCUER}\s+(?:(?:freed?|released?)\s+(?:him|her|them)|"
    r"pull(?:ed)?\s+(?:him|her|them)\s+(?:free|down)))|"
    rf"(?:(?:struggled?\s+to\s+)?free|tear|tore)\s+{_GARMENT}|"
    r"(?:freed? (?:himself|herself|themselves)|pull(?:ed)? (?:himself|herself|themselves) free))\b|"
    rf"(?:[\w'-]+\s+){{0,3}}[\w'-]+(?P<participle_aside>,\s+{_ATTACHMENT_PARTICIPLE})(?=$|[,;:—(]))")
_REFERENCE_CORRECTION = lazy_compile(r"(?:the|that|this) name (?:instead )?refer(?:red|s) to\b", re.I)
_FICTION = r"(?:imagined|fictional|fictitious|imaginary|hypothetical|purported|alleged|unconfirmed|unverified|made[- ]up|invented)"
_FICTIONAL_MARKING = lazy_compile(rf"\b{_FICTION}\b", re.I)
_FICTIONAL_FRAME = lazy_compile(
    rf"\b(?:in|within|from|during)\s+(?:(?:an?|the|{_POSSESSIVE})\s+)?"
    r"(?:(?!(?:to|of|about|by|the|an?|and|that|he|she|they|his|her)\b)[a-z]+\s+){0,3}"
    rf"(?:dreams?|imagination|mind|fantas(?:y|ies)|fiction|stor(?:y|ies)|novel|tale|{_FICTION})\b"
    rf"|\b{_FICTION}\s+(?:name|identity|character)\b", re.I)
_REPORT_AFTER_STOP = lazy_compile(
    r"(?i:(?:or so|according to|but only|as if)\b|"
    r"(?:this|that|it) (?:was|is) (?:a lie|untrue|false|only a dream)\b)|"
    rf"(?i:so\s+)?{_REPORTING_SUBJECT}\s+(?:[\w'-]+ly\s+)?"
    r"(?i:claimed|guessed|supposed|imagined|speculated|insisted)(?:\s+[\w'-]+ly)?\s*[.!?]")
# A retrospective qualification needs a referent. A different allegation,
# a different rehearsal event, or weather in a dream says nothing about the
# preceding assertion. Keep the evidence within the following sentence.
_NOMINAL_REPORT = lazy_compile(
    r"(?:this|that|it) (?:was|is) (?:(?:only|merely|just|simply) )?"
    rf"(?:(?:the |an? )?(?:[\w'-]+ ){{0,2}}[\w'-]+['’]s |{_POSSESSIVE} |the |an? )?"
    r"(?:(?:unverified|unconfirmed|unsupported) )?(?:claim|allegation|supposition|guess|invention)"
    rf"(?: (?:by|from) {_REPORTING_SUBJECT})?\s*[.!?]", re.I)
_LETTERING = r"(?:letters?|lettering|words?|name|inscription)"
_IMAGINED_WORDS = lazy_compile(
    rf"(?:those|these) (?:{_LETTERING} (?:existed|were) only (?:in|within) "
    rf"(?:{_POSSESSIVE}|the) (?:imagination|dream)\b|"
    rf"were (?:only |merely |just )?the {_LETTERING} "
    rf"(?:(?:that|which) )?{_REPORTING_SUBJECT} (?:had )?imagined"
    rf"(?: on {_MARKED_SUBJECT})?\s*[.!?])", re.I)
_REHEARSAL = r"(?:in|during) (?:(?:the|a) )?(?:dress )?rehearsal\b"
_REHEARSAL_FRAME = lazy_compile(_REHEARSAL, re.I)
_MARKING_PREDICATE = r"(?:bear|bore|read|show(?:ed)?|display(?:ed)?|spell(?:ed)?)"
_REFERENCED_MARK = rf"{_MARKING_PREDICATE}\s+(?:that|those|these|the|this)\s+{_LETTERING}\b"
_RESTRICTED_MARK = lazy_compile(
    rf"it\s+{_REFERENCED_MARK}\s+only\s+{_REHEARSAL}", re.I)
_FRAME_REFERENCE = lazy_compile(
    rf"\s*(?:[.!?]|,?\s*(?:(?:that|this)\s+(?:is|was)\b|"
    rf"(?:the\s+(?:{_MARKING}|{_LETTERING}))\b|"
    rf"it\s+{_REFERENCED_MARK}|"
    rf"(?:alone |only )?did\s+(?:the|a)\s+(?:[a-z]+\s+){{1,3}}{_REFERENCED_MARK}))", re.I)
# In an inverted "only in ... could she see" clause the restriction can
# qualify the observer's sight alone. Require the real counterpart to be
# blank and bind both surface mentions to the asserted inscription.
_SURFACE_REFERENCE = rf"(?:it|{_MARKED_SUBJECT})"
_CONTRAST_SEPARATOR = lazy_compile(
    r"(?:\s*[.!]\s+|(?:,\s*(?:and|but|yet)|;\s*(?:and|but|yet)?|\s+(?:and|but))\s+)", re.I)
_RESTRICTED_PERCEPTION = lazy_compile(
    rf"only\s+(?:{_FICTIONAL_FRAME.pattern}|{_REHEARSAL})"
    rf"\s*,?\s*(?:could|did)\s+{_REPORTING_SUBJECT}\s+(?:see|read)\s+"
    rf"(?:those|these|that|this)\s+{_LETTERING}\s+on\s+({_SURFACE_REFERENCE})\b", re.I)
_REAL_BLANK_SURFACE = lazy_compile(
    rf"in (?:waking life|real life|reality),?\s+({_SURFACE_REFERENCE})\s+"
    rf"(?:(?:was|is)\s+blank|(?:bore|bears|had|has)\s+no\s+{_LETTERING})\b", re.I)
# A real, earlier marking can explain why the same surface is blank now.
# Bind the patient of the change (or recollection), including its location.
_SPECIFIC_LETTERS = rf"(?:those|these|that|this|the)\s+(?:old\s+)?{_LETTERING}\b"
_RECALLED_LETTERS = (
    rf"{_SPECIFIC_LETTERS}(?:\s+(?:(?:that|which)\s+)?{_REPORTING_SUBJECT}\s+"
    r"(?:had\s+)?(?:remembered|recalled|seen|read))?")
_ERASURE = r"(?:erased|destroyed|removed|scraped|sanded|rubbed|wiped|painted over)"
_WEATHERING = (
    r"(?:had\s+(?:worn|faded|weathered|washed|flaked|peeled|rusted)|"
    r"wore|faded|weathered|washed|flaked|peeled|rusted)(?:\s+(?:away|off|out))?")
_MARK_HISTORY = lazy_compile(
    rf"(?:(?P<actor>{_REPORTING_SUBJECT}|(?i:someone))\s+(?:(?:himself|herself|had|already)\s+)*"
    rf"(?:{_ERASURE}(?:\s+(?:away|off|out))?|remembered|recalled)\s+{_SPECIFIC_LETTERS}|"
    rf"(?i:{_RECALLED_LETTERS})\s+(?:(?:had been|was|were)\s+{_ERASURE}(?:\s+(?:away|out))?|{_WEATHERING})|"
    rf"(?P<surface>(?i:{_SURFACE_REFERENCE}))\s+(?:had been|was) stripped of its {_LETTERING})\b")
_HISTORY_LOCATION = lazy_compile(rf"\s+(?:from|on|off)\s+({_SURFACE_REFERENCE})\b", re.I)
_HISTORY_CONTENT = lazy_compile(r"(?:\s+reading|,?\s+(?:which|that)\s+(?:read|said))\s+", re.I)
_INSCRIPTION_QUOTE_PAIRS = frozenset((*_DOUBLE_QUOTE_PAIRS, *_SINGLE_QUOTE_OPEN_CLOSE.items()))
_HISTORY_SITE = lazy_compile(
    r"\s+(?P<site>(?:at|in|by|near|beside|behind|outside|inside)\s+the\s+[\w'-]+)\b", re.I)
_HISTORY_TIME_CLAUSE = lazy_compile(r"\s+(?:(?:long|shortly)\s+)?(?:before|after|when|since|while)\b", re.I)
_HISTORY_TIME = lazy_compile(
    r"(?:\s*[.!]?$|\s+(?:during|yesterday|(?:the )?(?:last|previous|following)|"
    r"(?:(?:the|a|one) )?(?:day|week|month|year)s? (?:before|earlier|ago)|"
    rf"(?:from|in) {_POSSESSIVE} (?:youth|childhood)|"
    r"in (?:the )?(?:(?:winter|summer|autumn|spring|great|last|previous) )?"
    r"(?:storms?|fire|flood|rain|salt air|wind|weather|decades?|years?|winters?)|"
    r"over (?:the )?(?:years?|winters?|decades?|centuries|time)|"
    r"as (?:it|they) had|(?:he|she|they) (?:remembered|recalled) from)\b)", re.I)
_NEGATION = lazy_compile(r"\b(?:no|not|never|neither|nowhere|nobody|failed to)\b|n['’]t\b", re.I)

# Require a complete description of the physical marking. A preposition
# alone also introduces guesses, accounts and imaginary settings.
_SPATIAL_RELATION = r"(?:beneath|above|below|over|across|along|beside|behind|between|near)"
_PART_OF_SURFACE = r"(?:to the (?:left|right) of|at the (?:top|bottom|cent(?:er|re)) of)"
_LOCATION = rf"(?:{_PART_OF_SURFACE}|{_SPATIAL_RELATION}|in|on|at|under|by|with)"
_PLACE_OR_MEDIUM = (r"(?:ink|enamel|letter(?:s|ing)|handwriting|capitals|italics|type|script|print|leaf|paint|"
                    r"edge|margin|bottom|top|center|centre|side|corner|line|"
                    r"latch|handle|door(?:way)?|window|crest|seal|stamp|signature|date|heading)")
# An explicitly spatial relation takes an ordinary landmark. The more
# ambiguous "in", "under" and "with" also need a physical medium or surface.
_MODIFIER = r"(?!(?:about|of|from|that|as|who|he|she|they|was|were|is|are)\b)[a-z]+[ -]"
_MARKING_OBJECT = lazy_compile(rf"(?:{_MODIFIER})*{_PLACE_OR_MEDIUM}")
_LANDMARK = lazy_compile(rf"(?:the|an?|{_POSSESSIVE})\s+(?:{_MODIFIER}){{0,2}}[a-z]+")
_MANNER = r"(?:awkwardly|unevenly|evenly|neatly|faintly|crookedly|boldly|clearly|prominently|legibly)"
_DEGREE = r"(?:slightly|quite|rather|a little)"
_CORROBORATION = lazy_compile(
    r"as (?:the|an?|her|his|their) (?:original |surviving )?"
    r"(?:photograph|photo|rubbing|record|records|copy|inscription) "
    r"(?:confirm(?:ed|s)?|show(?:ed|s)?|prove(?:d|s)?)")
_NAME_JOINERS = "-‐‑'’"


def _is_physical_placement(text):
    if re.fullmatch(r"under\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", text):
        return True
    modifier, *phrases = re.split(rf"(?:\s+and\s+)?\b({_LOCATION})\s+", text)
    if not phrases:
        return bool(re.fullmatch(rf"(?:{_DEGREE}\s+)?{_MANNER}", modifier))
    if modifier and not re.fullmatch(
            rf"(?:just|right|directly|immediately|(?:{_DEGREE}\s+)?{_MANNER})\s+", modifier):
        return False
    for relation, obj in zip(phrases[::2], phrases[1::2]):
        obj = obj.strip()
        if re.fullmatch(_PART_OF_SURFACE, relation) and re.fullmatch(_MARKED_SUBJECT, obj):
            continue
        if _MARKING_OBJECT.fullmatch(obj):
            continue
        if not (re.fullmatch(_SPATIAL_RELATION, relation) and _LANDMARK.fullmatch(obj)):
            return False
    return True


def _starts_sentence_after_label(text):
    return text[:1].isupper() or text.startswith(('“', '"', '‘', "'", '«'))


def _has_real_mark_history(text, references, *, marking, inscription):
    history = _MARK_HISTORY.match(text)
    if not history:
        return False
    # A finite subject inside the apparent actor introduces a report, e.g.
    # "the clerk denied he had removed ...".
    if re.search(r"\s(?:he|she|they|we|I|that|to)\b", history["actor"] or "", re.I):
        return False
    end = history.end()
    content = _HISTORY_CONTENT.match(text, end)
    quoted_stop = False
    if content:
        # Match the full inscription, including any title abbreviation inside
        # the delimiters. The same plaque can carry different text over time.
        printed = re.match(
            rf"(.)(?i:{re.escape(inscription.rstrip('.!'))})([.!]?)(.)", text[content.end():])
        if not printed or (printed[1], printed[3]) not in _INSCRIPTION_QUOTE_PAIRS:
            return False
        end = content.end() + printed.end()
        quoted_stop = bool(printed[2])

    location = _HISTORY_LOCATION.match(text, end)
    surface = history["surface"]
    if location and not surface:
        surface = location[1]
        end = location.end()
    reference = " ".join(surface.casefold().split()) if surface else None
    if reference not in references:
        return False

    sentence = re.match(r"[^.!?]*[.!?]?", text[end:])
    assert sentence is not None  # Both parts of the pattern allow an empty match.
    tail = sentence[0]
    if quoted_stop and _starts_sentence_after_label(text[end:].lstrip()):
        tail = ""
    if tail.endswith("?"):
        return False
    site = _HISTORY_SITE.match(tail) if surface else None
    _, description = marking["surface"].casefold().split(maxsplit=1)
    head = description.split()[-1]
    if reference == "the " + head and description != head:
        # Keep a sole surface as the antecedent of "the sign". With competing
        # signs, a site must identify the previously described one.
        context = marking.string[:marking.start()]
        qualifier = description[:-len(head)].strip()
        others = re.finditer(rf"\b(?:an?|the)\s+([\w'-]+)\s+{re.escape(head)}\b", context, re.I)
        if (re.search(rf"\b(?:two|both|several)\s+{re.escape(head)}s\b", context, re.I)
                or any(other[1].casefold() != qualifier for other in others)):
            if not site:
                return False
            binding = (rf"\b{re.escape(qualifier)}\s+(?:{re.escape(head)}|one)"
                       rf"(?:\s+(?:stood|was|lay))?\s+{re.escape(site['site'])}\b")
            if not re.search(binding, context, re.I):
                return False

    # Only a finite time clause owns its modal or negation. A final report
    # after a comma still qualifies the assertion of removal.
    adjunct = tail[site.end():] if site else tail
    timed = _HISTORY_TIME_CLAUSE.match(adjunct)
    qualification = tail
    if timed and _HISTORY_SUBJECT.match(adjunct, timed.end()):
        site_text = site[0] if site else ""
        trailing = re.split(r"[,;]", adjunct, maxsplit=1)
        qualification = site_text + (trailing[1] if len(trailing) == 2 else "")
    assertion = history[0] + qualification
    if (_UNASSERTED.search(assertion) or _NEGATION.search(assertion)
            or _FICTIONAL_FRAME.search(assertion) or _FICTIONAL_MARKING.search(assertion)):
        return False
    return bool(timed or _HISTORY_TIME.match(adjunct))


def _contrasts_same_inscription(following, marking, inscription):
    if (not marking or marking.re.pattern != _PRINTED_LABEL.pattern
            or marking.re.flags != _PRINTED_LABEL.flags):
        return False
    first = _REAL_BLANK_SURFACE.match(following)
    if first:
        second_pattern = _RESTRICTED_PERCEPTION
    else:
        first = _RESTRICTED_PERCEPTION.match(following)
        second_pattern = _REAL_BLANK_SURFACE
    if not first:
        return False
    separator = _CONTRAST_SEPARATOR.match(following, first.end())
    if not separator:
        return False
    rest = following[separator.end():]
    second = second_pattern.match(rest)
    if not second:
        return False
    stop = re.match(r"\s*[.!]", rest[second.end():])
    if not stop:
        return False

    surface = " ".join(marking["surface"].casefold().split())
    named = {surface, "the " + surface.split(maxsplit=1)[1]}
    references = named | {"it"}
    if any(" ".join(m[1].casefold().split()) not in references for m in (first, second)):
        return False

    # A preceding sentence must locate its marking independently. After the
    # contrast, "those letters" already has an antecedent on the named surface.
    before = re.split(r"[.!?]", marking.string[:marking.start()])[-1].strip()
    before += marking.string[marking.start():marking.start("surface")].strip()
    after = rest[second.end() + stop.end():].lstrip()
    return not (_has_real_mark_history(before, named, marking=marking, inscription=inscription)
                or _has_real_mark_history(after, references | {None, "the " + surface.split()[-1]},
                                          marking=marking, inscription=inscription))


def _is_affirmative_title_clause(tail, *, action=None, label=False, marking=None, inscription=""):
    clause, *ending = re.split(r"([.!?]+)", tail, maxsplit=1)
    if ending:
        following = ending[1].lstrip()
        if ("?" in ending[0] or _REPORT_AFTER_STOP.match(following)
                or _NOMINAL_REPORT.match(following) or _IMAGINED_WORDS.match(following)
                or _RESTRICTED_MARK.match(following)):
            return False
        only = re.match(r"only\s+", following, re.I)
        start = only.end() if only else 0
        frame = _FICTIONAL_FRAME.match(following, start) or _REHEARSAL_FRAME.match(following, start)
        if ((frame and _FRAME_REFERENCE.match(following, frame.end()))
                or _contrasts_same_inscription(following, marking, inscription)):
            return False
    aside_clause = clause
    if action is not None:
        head = action[0].split()[-1]
        obj = clause[action.end():]
        role = _LABEL_COMPLEMENT.match(obj)
        if role and not _LABELED_OBJECT.fullmatch(" ".join([head, *role["before_role"].split()])):
            return False
        if head in {"caught", "catch"} and _CAUGHT_ON.match(obj):
            attachment = _ATTACHMENT_RESULT.match(obj)
            if not attachment:
                return False
            if attachment["participle_aside"] is not None:
                if _FICTIONAL_MARKING.search(attachment["participle_aside"]):
                    return False
                p_start, p_end = attachment.span("participle_aside")
                aside_clause = clause[:action.end() + p_start] + clause[action.end() + p_end:]
        if head in {"refer", "referred"} and ending and _REFERENCE_CORRECTION.match(ending[1].lstrip()):
            return False
        subordinate = _SUBORDINATE_MODAL.match(obj)
        if not subordinate and head in {"say", "said", "tell", "told"}:
            subordinate = _REPORTED_MODAL.match(obj)
        if subordinate:
            start, end = subordinate.span("modal")
            clause = clause[:action.end() + start] + clause[action.end() + end:]
    if _UNASSERTED.search(clause) or _FICTIONAL_FRAME.search(clause):
        return False
    if action is None and (_NEGATION.search(clause) or _FICTIONAL_MARKING.search(clause)):
        return False
    core, *asides = re.split(r"[,;:—(]", aside_clause)
    for aside in asides:
        aside = aside.strip().removesuffix(")").rstrip()
        if not (_is_physical_placement(aside) or _CORROBORATION.fullmatch(aside)):
            return False
    return not label or not core.strip() or _is_physical_placement(core.strip())


def _get_title_action_tail(text, start, quote_ranges):
    """Keep outer punctuation when the action has a quoted object."""
    parts = []
    for opener, closer in quote_ranges:
        if opener < start:
            continue
        narration = text[start:opener]
        if re.search(r"[.!?]", narration):
            break
        parts.extend((narration, "quoted words"))
        start = closer + 1
        if text[closer - 1] in ".!?" and text[start:].lstrip()[:1].isupper():
            parts.append(".")
            break
    parts.append(text[start:])
    return "".join(parts)


# Clause punctuation that can follow a clipped surname. Sealed plans pass the
# narrower set their planner used, so their layouts replay unchanged.
SEAM_PUNCTUATION = (*".,;:!?—…", "...")


def get_risky_destination_cut(left, right, *, legacy_spelling=False, punctuation=SEAM_PUNCTUATION):
    """Return the phrase at a cut worth avoiding when the layout is still free."""
    tail = _get_clippable_destination(left)
    if not tail:
        return None
    pattern = r"([^\W\d_]+)" if legacy_spelling else r"([^\s.]+)"
    marks = re.escape("".join(punctuation))
    ending = rf"([{marks}])(?=\s|$)"
    attached = "".join(mark for mark in "—…" if mark in punctuation)
    if attached and not legacy_spelling:
        # A dash or ellipsis can touch the following word.
        pattern = rf"([^\s.{attached}]+)"
        ellipsis = r"\.{3}(?!\.)|" if "..." in punctuation else ""
        ending = rf"({ellipsis}[{attached}]|[{marks}](?=\s|$))"
    opener = re.match(pattern + ending, right)
    if not opener:
        return None
    word = opener[1]
    if not legacy_spelling:
        word = unicodedata.normalize('NFC', word)
        for part in re.split(f"[{re.escape(_NAME_JOINERS)}]", word):
            if not part or not part[0].isalpha() or not all(
                    c.isalpha() or unicodedata.category(c).startswith('M') for c in part):
                return None
    article, destination = tail
    if (destination[0].isupper() and destination.lower() in DOTTED_TITLE_PREFIXES | {"rev"}
            and word[0].isupper() and word not in _SENTENCE_STARTERS):
        return destination, word
    if opener[2] == "." and article and destination in _PATH_CONDITIONS and word in _PATH_NOUNS:
        return destination, word
    return None


def _get_attested_marking(prefix, label=""):
    if not label:
        frame = _EXPLICIT_NAME.search(prefix) or _PRINTED_LABEL.search(prefix)
    elif _PRINTED_ROLE.fullmatch(label):
        frame = _PRINTED_POST.search(prefix) or _PRINTED_LABEL.search(prefix)
    elif re.fullmatch(r"(?:escort|guard|deputy)(?: (?:assigned|reassigned))? to", label, re.I):
        frame = _PRINTED_POST.search(prefix)
    elif re.fullmatch(r"(?:(?:the|an?)\s+[\w'-]+\s+)?to", label, re.I):
        frame = _PRINTED_LABEL.search(prefix)
    else:
        return None
    if frame and not (_FICTIONAL_MARKING.search(frame[0]) or _UNASSERTED.search(frame[0])):
        return frame
    return None


def _has_attested_title(text, title, surname, *, mixed_siblings=True):
    """Require an independent use of this exact name before breaking receipt recovery."""
    text = unicodedata.normalize('NFC', text)
    # Normalize only the separators inside the name. An em dash is punctuation.
    separators = str.maketrans({"‐": "-", "‑": "-", "’": "'"})
    spelling = re.escape(surname.translate(separators)).replace(r"\-", "[-‐‑]").replace("'", "['’]")
    name = rf"\b(?:the\s+|an?\s+)?{re.escape(title)}\.\s+{spelling}(?!\w)"
    quote_ranges = None
    for match in re.finditer(name, text, re.I):
        suffix = text[match.end():]
        if suffix and (unicodedata.category(suffix[0]).startswith('M')
                       or (suffix[0] in _NAME_JOINERS and len(suffix) > 1 and suffix[1].isalpha())):
            continue
        if quote_ranges is None:
            quote_ranges = _paired_quote_ranges(text, 0, len(text))
            single = get_single_quoted_speech_spans(text, mixed_siblings=mixed_siblings)
            quote_ranges.extend((start, end) for start, _, _, end in single)
            quote_ranges.sort()
        enclosing = [(start, end) for start, end in quote_ranges
                     if start < match.start() and match.end() <= end]
        if not enclosing:
            prefix = text[:match.start()]
            marking = _get_attested_marking(prefix)
            if marking and _is_affirmative_title_clause(
                    suffix, label=True, marking=marking, inscription=match[0]):
                return True
            if (_QUOTED_ASSIGNMENT.search(prefix) and _PAST_NAME_DURATION.match(suffix)
                    and _is_affirmative_title_clause(suffix)):
                return True
            if (match[0].casefold().startswith(title.casefold())
                    and re.search(_STATEMENT_START + "$", prefix)):
                if _TITLE_IDENTITY.match(suffix) and _is_affirmative_title_clause(suffix):
                    return True
                action = _TITLE_ACTION.match(suffix)
                if action:
                    tail = _get_title_action_tail(text, match.end(), quote_ranges)
                    if _is_affirmative_title_clause(tail, action=action):
                        return True
            continue

        # A label inside reported speech has no independent narrative frame.
        if len(enclosing) != 1:
            continue
        opener, closer = enclosing[0]
        inside = text[match.end():closer]
        if inside not in ("", ".", "!"):
            continue
        after_quote = text[closer + 1:].lstrip()
        if inside and _starts_sentence_after_label(after_quote):
            after_quote = "." + after_quote
        label = text[opener + 1:match.start()].strip()
        prefix = text[:opener]
        marking = _get_attested_marking(prefix, label)
        if marking or (not label and _QUOTED_ASSIGNMENT.search(prefix)):
            if _is_affirmative_title_clause(
                    after_quote, label=True, marking=marking, inscription=text[opener + 1:closer]):
                return True
    return False


def is_attested_destination_cut(left, right, *, punctuation=SEAM_PUNCTUATION, evidence=None, mixed_siblings=True):
    """`evidence` returns the earlier text to search when it extends past `left`."""
    cut = get_risky_destination_cut(left, right, punctuation=punctuation)
    return bool(cut and (cut[0] in _PATH_CONDITIONS
                         or _has_attested_title(evidence() if evidence else left, *cut, mixed_siblings=mixed_siblings)))


# Every affirmative title reading needs a narrative marking/assignment or a
# sentence-initial title. Removing the terminal anchors also finds frames
# completed partway through a paragraph. A hit only requests the exact check.
# Keep re.I explicit here so reading frame.flags never forces eager compile at
# import time; test_lazy_regex checks these flags stay in sync with the frames.
_TITLE_FRAME_STARTS = tuple(lazy_compile(frame.pattern.removesuffix("$"), re.I)
                           for frame in (_EXPLICIT_NAME, _PRINTED_LABEL, _PRINTED_POST, _QUOTED_ASSIGNMENT))
_TITLE_AT_STATEMENT_START = lazy_compile(
    _STATEMENT_START + r"(?:" + "|".join(sorted(DOTTED_TITLE_PREFIXES | {"rev"})) + r")\.", re.I)


class ParagraphCutEvidence:
    """Reuse the current paragraph across sequential saved-cut checks."""
    def __init__(self, records):
        self.records = records
        self.start = 0
        self.ends = []
        self.text = ""

    def read_through(self, index):
        if not self.start <= index < self.start + len(self.ends):
            start = end = index
            while start and self._continues(start - 1):
                start -= 1
            while self._continues(end):
                end += 1
            parts = [record["text"] for record in self.records[start:end + 1]]
            text = " ".join(parts)
            paragraph = unicodedata.normalize("NFC", text)
            self.start = start
            self.ends = []
            size = -1
            for part in parts:
                size += len(part) + 1
                self.ends.append(size)
            self.text = (text if _TITLE_AT_STATEMENT_START.search(paragraph)
                         or any(frame.search(paragraph) for frame in _TITLE_FRAME_STARTS) else "")
        return self.text[:self.ends[index - self.start]]

    def _continues(self, index):
        return (index + 1 < len(self.records)
                and self.records[index].get('continues_paragraph_to_next') is True
                and self.records[index + 1].get('continues_paragraph_from_previous') is True)


def get_admitted_segment_cut(records, index, *, quoted_must_be_spoken,
                             unquoted_must_be_narrator, paragraph_evidence=None):
    """Refuse a strongly evidenced clipped destination in the same paragraph.

    The name can be attested anywhere earlier in that paragraph, so the
    verdict does not depend on which chunk the planner put the evidence in.
    """
    if not (quoted_must_be_spoken or unquoted_must_be_narrator) or index + 1 >= len(records):
        return None
    current, following = records[index:index + 2]
    if (current.get('continues_paragraph_to_next') is True
            and following.get('continues_paragraph_from_previous') is True):
        reader = paragraph_evidence or ParagraphCutEvidence(records)
        if is_attested_destination_cut(current['text'], following['text'], evidence=lambda: reader.read_through(index)):
            return {"code": "unresolved_source_cut",
                    "message": "The next chunk continues this destination. "
                               "Start a new run with a chunk size that keeps the phrase together."}
    return None


def _join_dash_narration(analysis: ChunkAnalysis) -> ChunkAnalysis:
    """A dash tag and the narration below it may share a model row."""
    regions = []
    for region in analysis.region_rows():
        if (regions and region["type"] == regions[-1]["type"] == "NARRATOR"
                and len(region) == len(regions[-1]) == 2):
            regions[-1]["text"] += " " + region["text"]
        else:
            regions.append(region)
    return replace(analysis, regions=regions) if len(regions) != len(analysis.regions) else analysis


def validate_segment_for_controls(
    source_text,
    entries,
    *,
    quote_analysis=None,
    auto_quote_roles=False,
    bracket_roles=None,
    model_system=False,
    quoted_must_be_spoken=True,
    unquoted_must_be_narrator=True,
    literal_source_preserving=False,
    source_cut=None,
    check_added_runs=True,
    reading_policy=None,
    _quality_check=None,
):
    """Run Step 1's fidelity gate for explicit run controls (shared by worker and recovery, Rule 15).

    With the book's bracket choice set (#2808), the gate reads a view where a
    Speech paragraph's SPOKEN rows are narration, as the quote marks expect.
    """
    from bracket_roles import get_bracket_gate_rows, get_bracket_paragraphs

    source_text, entries, quote_analysis = get_marks_reading(source_text, entries, quote_analysis)
    policy = resolve_quote_reading_policy(reading_policy, quote_analysis)
    if (quote_analysis is None and auto_quote_roles is False and not model_system
            and any(c in source_text for c in _SINGLE_QUOTE_OPEN_CLOSE)):
        quote_analysis = analyze_outer_quote_regions(source_text, auto_quote_roles=False, reading_policy=policy)
    gate_entries = entries
    base_analysis = quote_analysis
    if bracket_roles and isinstance(entries, list):
        if (bracket_roles.get("angle", "narration") != "narration" and "<" in source_text
                and (not quote_analysis or quote_analysis.html_lines is None and not quote_analysis.initial_depth)):
            quote_analysis = next(iter_chunk_quote_analyses(
                [source_text], auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles,
                style="", reading_policy=policy))
        elif quote_analysis is None:
            quote_analysis = analyze_outer_quote_regions(
                source_text, auto_quote_roles=auto_quote_roles, reading_policy=policy)
        base_analysis = quote_analysis
        if model_system:
            quote_analysis = get_system_quote_analysis(
                source_text, entries, quote_analysis, auto_quote_roles=auto_quote_roles)
            views = get_system_mask_views(quote_analysis)
            if len(views) > 1:
                # Each smallest SYSTEM mask has its own bracket view (#3130).
                reports = [
                    validate_segment_for_controls(
                        source_text, entries, quote_analysis=view,
                        auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles,
                        model_system=model_system, quoted_must_be_spoken=quoted_must_be_spoken,
                        unquoted_must_be_narrator=unquoted_must_be_narrator,
                        literal_source_preserving=literal_source_preserving,
                        source_cut=source_cut, check_added_runs=check_added_runs,
                        reading_policy=policy)
                    for view in views
                ]
                return next((report for report in reports if not report["passed"]), reports[0])
        gate_entries = get_bracket_gate_rows(source_text, entries, get_bracket_paragraphs(
            source_text, quote_analysis, bracket_roles))
    options = dict(auto_quote_roles=auto_quote_roles, model_system=model_system,
                   quoted_must_be_spoken=quoted_must_be_spoken,
                   unquoted_must_be_narrator=unquoted_must_be_narrator, source_cut=source_cut,
                   check_added_runs=check_added_runs, reading_policy=policy)
    if (_quality_check is None and not model_system and quote_analysis
            and quote_analysis.dash_quote_marks and not quote_analysis.unsettled_regions):
        quote_analysis = _join_dash_narration(quote_analysis)
    check = _quality_check or validate_segment_quality
    quality = check(source_text, gate_entries, quote_analysis=quote_analysis, **options)
    if not quality["passed"] and bracket_roles and model_system and isinstance(entries, list):
        # A rewritten or dropped divider before a SYSTEM row shifts token
        # positions seen by get_system_quote_analysis above (#3271).
        reconciled = get_divider_reconciled_rows(
            source_text, entries, base_analysis,
            unquoted_must_be_narrator=unquoted_must_be_narrator)
        if reconciled is not entries:
            reconciled_quality = validate_segment_for_controls(
                source_text, reconciled, quote_analysis=base_analysis,
                auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles,
                model_system=model_system, quoted_must_be_spoken=quoted_must_be_spoken,
                unquoted_must_be_narrator=unquoted_must_be_narrator,
                literal_source_preserving=False, source_cut=source_cut, check_added_runs=check_added_runs,
                reading_policy=policy)
            if reconciled_quality["passed"]:
                quality = reconciled_quality
    if literal_source_preserving:
        from literal_fidelity import audit_literal_words
        literal = audit_literal_words(source_text, entries)
        quality["literal_source_fidelity"] = literal
        if not literal["passed"]:
            finding = {"code": "literal_source_word_mismatch",
                       "message": "Segmentation changed ordered source words.",
                       "details": literal}
            quality["findings"].append(finding)
            quality["rejection_evidence"] = [*quality.get("rejection_evidence", []),
                                             get_segment_finding_evidence(source_text, entries, finding)]
            quality["passed"] = False
    return quality


def _has_settled_single_quote_roles(analysis):
    return bool(analysis.single_quote_roles or (analysis.tagged_single_speech
                and not (analysis.initial_depth or analysis.final_depth)))


def _has_quote_controls(controls):
    return bool(_get_control_value(controls, "quoted_must_be_spoken", True)
                and _get_control_value(controls, "unquoted_must_be_narrator", True))


def _build_run_params(controls, segment_controls=None):
    from sylphiette_segment_step import LLMGenParams
    saved = {}
    if segment_controls is not None:
        saved.update(segment_controls if isinstance(segment_controls, dict) else vars(segment_controls))
    if controls is not None:
        saved.update(controls if isinstance(controls, dict) else vars(controls))
    return LLMGenParams(**{name: saved[name] for name in LLMGenParams.__dataclass_fields__ if name in saved})


def _get_overflow_split(chunk, analysis, controls):
    """-> the split that a run with these saved `controls` falls back on for a chunk too long for one request, or []."""
    from sylphiette_segment_step import _get_unasked_marks_split
    return _get_unasked_marks_split(chunk, analysis, _build_run_params(controls))


def _get_current_fallback_split(chunk, analysis: ChunkAnalysis, controls, segment_controls):
    """Return the live worker's deterministic `quote_continuation_fallback` split, or []."""
    from sylphiette_segment_step import _does_segment_request_fit, _get_marks_split, _get_unasked_marks_split
    if controls["model_system"]:
        return []
    params = _build_run_params(controls, segment_controls)
    copy_chunk = analysis.marks.copy if analysis.marks else chunk
    if controls["segmentation"] in ("lexical", "auto"):
        split = _get_unasked_marks_split(copy_chunk, analysis, params)
        if split:
            return split
    if (controls["segmentation"] == "auto" and analysis.auto_quote_marks_agree
            and _does_segment_request_fit(copy_chunk, analysis, params)):
        return _get_marks_split(copy_chunk, analysis, params)
    return []


def _matches_verbatim_prefix(chunks, rows):
    def words(parts):
        return _CHECKPOINT_QUOTE_MARK.sub("", " ".join(parts)).split()

    return words(chunks) == words(row["text"] for row in rows)


def _strip_retained_cut_delimiters(rows, analysis):
    """Strip a single retained outer cut-edge delimiter from pure SPOKEN edge rows (#4781)."""
    if not rows or not (analysis.initial_depth or analysis.final_depth):
        return rows
    stripped = list(rows)
    changed = False
    if analysis.final_depth and stripped[-1].get("type") == "SPOKEN":
        lead = stripped[-1].get("text", "").lstrip()
        final_opener = analysis.final_outer_opener
        openers = (final_opener,) if final_opener else (*_PAIR_OPENERS, *_SINGLE_QUOTE_OPEN_CLOSE)
        if len(lead) > 1 and lead[0] in openers:
            body = lead[1:].lstrip()
            if any(map(str.isalnum, body)):
                stripped[-1] = {**stripped[-1], "text": body}
                changed = True
    if analysis.initial_depth:
        closers = _PAIRED_CLOSERS | set(_SINGLE_QUOTE_MARKS)
        for index, row in enumerate(stripped):
            if row.get("type") != "SPOKEN":
                break
            tail = row.get("text", "").rstrip()
            if len(tail) > 1 and tail[-1] in closers:
                body = tail[:-1].rstrip()
                if any(map(str.isalnum, body)):
                    stripped[index] = {**row, "text": body}
                    changed = True
                break
    return stripped if changed else rows


def _get_control_value(controls, key, default):
    if isinstance(controls, dict):
        return controls.get(key, default)
    return getattr(controls, key, default)


def _get_gate_controls(controls, *, auto_quote_roles, bracket_roles, model_system):
    """-> the controls of the Step 1 gate for a run with these saved `controls`."""
    return {
        "segmentation": _get_control_value(controls, "segmentation", "auto"), "auto_quote_roles": auto_quote_roles,
        "bracket_roles": bracket_roles, "model_system": model_system,
        **{key: bool(_get_control_value(controls, key, default)) for key, default in (
            ("quoted_must_be_spoken", True), ("unquoted_must_be_narrator", True), ("literal_source_preserving", False))}}


def get_segment_chunk_quality(source_text, entries, quote_analysis, controls, *, source_cut=None,
                              check_added_runs=True, reading_policy=None,
                              _quality_check=None, _classify=None):
    """Run the worker's Step 1 gate with explicit controls for recovery and manual recovery."""
    segmentation = _get_control_value(controls, "segmentation", "auto")
    auto_quote_roles = (
        _get_control_value(controls, "auto_quote_roles", False)
        if segmentation == "auto" else False
    )
    policy = resolve_quote_reading_policy(reading_policy, quote_analysis)
    if segmentation == "lexical":
        if _has_quote_controls(controls) and (asked := get_lexical_question(source_text, quote_analysis)):
            quote_analysis, auto_quote_roles = asked[0], True
        else:
            quote_analysis = (_classify or classify_lexical_quote_regions)(source_text, quote_analysis)
    return validate_segment_for_controls(
        source_text, entries, quote_analysis=quote_analysis,
        auto_quote_roles=auto_quote_roles,
        bracket_roles=_get_control_value(controls, "bracket_roles", None),
        model_system=is_model_system_allowed(controls),
        quoted_must_be_spoken=_get_control_value(controls, "quoted_must_be_spoken", True),
        unquoted_must_be_narrator=_get_control_value(controls, "unquoted_must_be_narrator", True),
        literal_source_preserving=bool(_get_control_value(controls, "literal_source_preserving", False)),
        source_cut=source_cut, check_added_runs=check_added_runs, reading_policy=policy,
        _quality_check=_quality_check)


def _get_plain_rows(rows):
    """Compare splits up to spacing, including any printed speaker label."""
    return [(row.get("type"), " ".join(row["text"].split()), row.get("source_label"))
            if isinstance(row, dict) and isinstance(row.get("text"), str) else None for row in rows]


def _get_text_to_last_letter(text):
    return text[:next((i for i in range(len(text), 0, -1) if text[i - 1].isalnum()), 0)]


def _get_unit_end(saved, at, regions, printed):
    """-> where a unit with these regions ends in the (character, row) pairs `saved`, or None if the rows differ."""
    from bracket_roles import BRACKET_ROLE_FIELD

    expected = [(char, region["type"]) for region in regions for char in _get_text_to_last_letter(region["text"])
                if char.isalnum() or char in printed]
    missing = sum(char.isalnum() for char, _ in expected)
    found = []
    while missing and at < len(saved):
        if saved[at][0].isalnum() or saved[at][0] in printed:
            found.append(saved[at])
            missing -= saved[at][0].isalnum()
        at += 1
    # The marks before the first letter can belong to the unit before this one.
    found = found[len(found) - len(expected):]
    if [char for char, _ in found] != [char for char, _ in expected]:
        return None
    roles = {(role, row["type"]) for (_, role), (_, row) in zip(expected, found, strict=True)
             if not row.get(BRACKET_ROLE_FIELD)}
    labels = {label for _, label in roles}
    # A unit that mixes speech and narration keeps its own roles unless the label is SYSTEM.
    if labels == {SYSTEM_SPEAKER} or len({region["type"] for region in regions}) < 2:
        return at if len(labels) < 2 else None
    return at if all(role == label for role, label in roles) else None


def _contradicts_compact_units(chunk, rows, analysis, *, unit_readings=None):
    """Do these rows hold a role that no compact reply could give a unit, or other words than the units have?

    The marks of a unit fix its roles where it mixes speech and narration. A unit without marks has one label. The
    regions of the chunk do not show a speech such as `Va,` in `Il sourit. — Va, dit-il.` (#4424). Only narration
    can run on into the next unit. The book's own bracket choice can give a row any role.
    """
    from bracket_roles import BRACKET_ROLE_FIELD
    from compact_pass1 import get_compact_units

    saved = [(char, row) for row in rows for char in _get_text_to_last_letter(row["text"])]
    at = 0
    units, tags = get_compact_units(chunk, analysis)
    for unit in units:
        # A tag line has one label whatever marks it holds.
        if unit in tags:
            readings = [((), "")]
        elif unit_readings:
            readings = unit_readings(unit)
        else:
            readings = [(analyze_outer_quote_regions(unit).region_rows(), "")]
        ends = (_get_unit_end(saved, at, regions or [{"type": "NARRATOR", "text": unit}], printed)
                for regions, printed in readings)
        at = next((end for end in ends if end is not None), None)
        if at is None:
            return True
        if 0 < at < len(saved):
            row = saved[at][1]
            if row is saved[at - 1][1] and row["type"] == "SPOKEN" and not row.get(BRACKET_ROLE_FIELD):
                return True
    return at != len(saved)


def _get_gate_token_band(source_tokens):
    """-> (low, high): every row-token total the Step 1 gate's length ratio can accept.

    The gate refuses `output / source` outside [MIN_OUTPUT_SOURCE_RATIO,
    MAX_OUTPUT_SOURCE_RATIO] in `tokens`, and a row's tokens add up because rows
    are joined with spaces. One token of slack on each side keeps float
    rounding from excluding an end the gate would pass."""
    if not source_tokens:
        return 0, 0
    return (max(0, math.floor(MIN_OUTPUT_SOURCE_RATIO * source_tokens) - 1),
            math.ceil(MAX_OUTPUT_SOURCE_RATIO * source_tokens) + 1)


_ANCHOR_RUN_TOKENS = 6


def _get_row_chunk_anchors(row_tokens, chunk_tokens):
    """-> per saved row, the chunk its text comes from, or None.

    A run of `_ANCHOR_RUN_TOKENS` consecutive saved tokens, read across row
    breaks, anchors every row it touches when the run occurs exactly once in
    the whole source, lies inside one chunk, and occurs exactly once in the
    saved rows. The Step 1 gate lets a reply repeat a few words of another
    chunk (the length band allows 10% extra), but it refuses a chunk whose
    own reply drops such a run (`missing_source_run`). A copied run therefore
    appears twice in the saved rows, and neither copy anchors. A row touched
    by runs from two chunks is left unanchored."""
    size = _ANCHOR_RUN_TOKENS
    source = [token for chunk in chunk_tokens for token in chunk]
    starts = list(itertools.accumulate(map(len, chunk_tokens), initial=0))
    positions = {}
    for start in range(len(source) - size + 1):
        positions.setdefault(tuple(source[start:start + size]), []).append(start)
    stream = [token for row in row_tokens for token in row]
    owners = [index for index, row in enumerate(row_tokens) for _ in row]
    saved_runs = Counter(tuple(stream[start:start + size]) for start in range(len(stream) - size + 1))
    anchors = [None] * len(row_tokens)
    conflicted = set()
    for start in range(len(stream) - size + 1):
        run = tuple(stream[start:start + size])
        found = positions.get(run, ())
        if len(found) != 1 or saved_runs[run] != 1:
            continue
        chunk = bisect.bisect_right(starts, found[0]) - 1
        if found[0] + size > starts[chunk + 1]:
            continue
        for row in range(owners[start], owners[start + size - 1] + 1):
            if row in conflicted:
                continue
            if anchors[row] is None:
                anchors[row] = chunk
            elif anchors[row] != chunk:
                anchors[row] = None
                conflicted.add(row)
    return anchors


def _get_chunk_end_fences(anchors, chunk_count, row_count):
    """-> per chunk, (first, last) row index its end may take, or None when the anchors cross.

    Chunk i ends after every row anchored to chunk i or earlier, and no later
    than the first row anchored to a later chunk."""
    after: list[int] = [0] * chunk_count
    before: list[int] = [row_count] * chunk_count
    for index, chunk in enumerate(anchors):
        if chunk is not None:
            after[chunk] = max(after[chunk], index + 1)
            if chunk:
                before[chunk - 1] = min(before[chunk - 1], index)
    after = list(itertools.accumulate(after, max))
    before = list(itertools.accumulate(reversed(before), min))[::-1]
    fences: list[tuple[int, int]] = list(zip(after, before, strict=True))
    return None if any(first > last for first, last in fences) else fences


def _match_chunk_rows(segmented, admitted_chunks, chunks_done, segment_chunk_counts, check_chunk, match_from):
    """Check the saved cuts or search for a consistent partition without recursion."""
    if segment_chunk_counts is not None:
        offset = 0
        for index, count in enumerate(segment_chunk_counts):
            if not check_chunk(index, segmented[offset:offset + count]):
                return False
            offset += count
        return offset == len(segmented)

    if chunks_done == 1:
        return check_chunk(0, segmented)

    # Checkpoints saved before `segment_chunk_counts` existed: find the chunk
    # boundaries. A quote-settled chunk has one exact end. A model chunk can
    # only end inside the gate's length band, after the rows that can only
    # belong to it and before the rows that can only belong to a later chunk.
    row_tokens = []
    for row in segmented:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return False
        row_tokens.append(tokens(row["text"]))
    cum_tokens = list(itertools.accumulate(map(len, row_tokens), initial=0))
    chunk_tokens = [tokens(chunk) for chunk in admitted_chunks[:chunks_done]]
    fences = _get_chunk_end_fences(_get_row_chunk_anchors(row_tokens, chunk_tokens), chunks_done, len(segmented))
    if fences is None:
        return False
    seen = {}

    def get_model_chunk_ends(index, cursor, max_end, labelled):
        low, high = ((0, math.inf) if index in labelled
                     else _get_gate_token_band(len(chunk_tokens[index])))
        first_end, last_end = fences[index]
        first = max(cursor + 1, first_end, bisect.bisect_left(cum_tokens, cum_tokens[cursor] + low))
        last = min(max_end, last_end, bisect.bisect_right(cum_tokens, cum_tokens[cursor] + high) - 1)
        target = cum_tokens[cursor] + len(chunk_tokens[index])
        return sorted(range(first, last + 1), key=lambda end: (abs(cum_tokens[end] - target), end))

    # Keep the suspended candidate iterators off Python's call stack. A long
    # book without row counts can need one frame per completed chunk.
    stack = [((0, 0, 0), match_from(0, 0, 0, seen, get_model_chunk_ends))]
    while stack:
        key, candidates = stack[-1]
        try:
            child = next(candidates)
        except StopIteration as done:
            seen[key] = done.value
            stack.pop()
        else:
            stack.append((child, match_from(*child, seen, get_model_chunk_ends)))
    return seen[0, 0, 0]


def _matches_single_decided_row(actual, expected):
    if actual == expected:
        return True
    kind, text, label = actual
    return (kind == "SPOKEN" and len(text) >= 2 and (text[0], text[-1]) in _DOUBLE_QUOTE_PAIRS
            and (kind, text[1:-1].strip(), label) == expected)


def _matches_decided_rows(saved, decided):
    """Preserve the worker's text, roles and labels across sentence splits and retained pairs."""
    plain_saved = _get_plain_rows(saved)
    plain_decided = _get_plain_rows(decided)
    if len(saved) == len(decided):
        return all(_matches_single_decided_row(actual, expected)
                   for actual, expected in zip(plain_saved, plain_decided, strict=True))
    if not any(row.get("source_label") for row in itertools.chain(saved, decided)):
        return _matches_region_partition(decided, saved)
    cursor = 0
    for region, expected in zip(decided, plain_decided, strict=True):
        if cursor >= len(saved):
            return False
        if _matches_single_decided_row(plain_saved[cursor], expected):
            cursor += 1
            continue
        if region.get("source_label"):
            return False
        # Find the partition once, even for a long run of unspaced sentences.
        # Only the shared matcher decides which boundaries are legal.
        remaining = sum(len(word) for word in region["text"].split())
        start = cursor
        while remaining > 0 and cursor < len(saved):
            if saved[cursor].get("source_label"):
                return False
            remaining -= sum(len(word) for word in saved[cursor]["text"].split())
            cursor += 1
        if remaining or not _matches_region_partition([region], saved[start:cursor]):
            return False
    return cursor == len(saved)


def _matches_current_chunk(chunk, rows, analysis: ChunkAnalysis, controls, expected, resolution, *,
                           compact, allow_saved_near_miss, segment_controls=None):
    """Replay one worker decision. A saved label cannot choose a more permissive reading."""
    from bracket_roles import get_system_bracket_holders, has_unsplit_system_paragraph
    from sylphiette_segment_step import quote_regions_decision

    mode = controls["segmentation"]
    roles = controls["bracket_roles"]
    auto = controls["auto_quote_roles"]
    if not rows or has_unsplit_system_paragraph(chunk, rows, analysis, roles, auto_quote_roles=auto):
        return False
    if roles and controls["model_system"]:
        holders = get_system_bracket_holders(chunk, rows, analysis, roles, auto_quote_roles=auto)
        if holders:
            rows = [dict(row, type="NARRATOR") if i in holders else row for i, row in enumerate(rows)]

    def read_saved():
        if not analysis.marks:
            return rows, True
        _, converted, read_analysis = get_marks_reading(chunk, rows, analysis)
        return converted, not read_analysis.wrong_speech_end

    if expected is not None or mode == "quotes":
        decided, _ = quote_regions_decision(
            mode, chunk, analysis, controls["quoted_must_be_spoken"], controls["unquoted_must_be_narrator"],
            auto_quote_roles=auto, model_system=controls["model_system"])
        if decided:
            # Decisions use the worker's copy. Compare restored book marks in that same copy.
            saved, marks_ok = read_saved()
            if not marks_ok:
                return False
            if _matches_decided_rows(saved, decided):
                return True
            return (mode == "auto" and bool(analysis.initial_depth or analysis.final_depth)
                    and _matches_decided_rows(_strip_retained_cut_delimiters(saved, analysis), decided))
    if resolution == "quote_continuation_fallback":
        split = _get_current_fallback_split(chunk, analysis, controls, segment_controls)
        if split:
            saved, marks_ok = read_saved()
            if not marks_ok:
                return False
            if _matches_decided_rows(saved, split):
                return True
    if compact:
        from compact_pass1 import validate_compact_entries
        from sylphiette_segment_step import LLMGenParams, get_question_params
        params, reading = get_question_params(chunk, LLMGenParams(**controls), analysis)
        return (not _contradicts_compact_units(chunk, rows, reading)
                and validate_compact_entries(chunk, rows, params, reading)["passed"])
    report = get_segment_chunk_quality(chunk, rows, analysis, controls)
    if is_segment_quality_accepted(report, allow_near_miss=allow_saved_near_miss and resolution in (
            "near_miss", "recombination_near_miss", "context_rescue_near_miss")):
        return True
    # Auto can retain the outer delimiter on a speech cut by the chunk boundary.
    if (mode != "auto" or not report.get("findings")
            or any(item["code"] != "mixed_quote_region" for item in report["findings"])):
        return False
    stripped = _strip_retained_cut_delimiters(rows, analysis)
    return stripped is not rows and get_segment_chunk_quality(chunk, stripped, analysis, controls)["passed"]


def _match_current_rows(index, cursor, reading, seen, get_model_chunk_ends, *,
                        chunks_done, segmented, labelled, check_chunk):
    """Try the possible ends for one marked chunk in an uncounted save."""
    if index == chunks_done - 1:
        return check_chunk(index, segmented[cursor:])
    last = len(segmented) - (chunks_done - index - 1)
    for end in get_model_chunk_ends(index, cursor, last, labelled):
        child = (index + 1, end, reading)
        if child not in seen:
            yield child
        if seen[child] and check_chunk(index, segmented[cursor:end]):
            return True
    return False


def _matches_current_prefix(segmented, admitted_chunks, chunks_done, *, auto_quote_roles, bracket_roles,
                            model_system, segment_controls, quote_resolutions, resolutions,
                            segment_chunk_counts, allow_saved_near_miss, only=None):
    """Read the entire plan once so a cut carries the same quote context as the worker.

    With `only`, check the rows of those chunks. Their place needs `segment_chunk_counts`."""
    from bracket_roles import get_source_typed_rows

    controls = _get_gate_controls(
        segment_controls, auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system)
    expected = _get_expected_resolutions(quote_resolutions, chunks_done)
    if quote_resolutions is not None and expected is None:
        return False
    if resolutions is not None and not isinstance(resolutions, list):
        return False
    labels = resolutions or []
    if any(not isinstance(label, str) or label == "fail" for label in labels[:chunks_done]):
        return False
    # Exact copies can have stale or missing labels. Any change to the text
    # requires a consistent worker decision for every chunk (#3250).
    if expected is not None and (len(labels) < chunks_done or any(
            label != "narrated_as_is" and not _is_resolution_consistent(label, value)
            for index, (label, value) in enumerate(zip(labels, expected, strict=False))
            if only is None or index in only)):
        if not _matches_verbatim_prefix(admitted_chunks[:chunks_done], segmented):
            return False
    style = _get_control_value(segment_controls, QUOTATION_STYLE_KEY, None)
    reader = iter_chunk_quote_analyses(
        admitted_chunks, auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles,
        style=style or "", reading_policy=STEP1_READING_POLICIES[STEP1_READING_CURRENT])
    analyses = list(itertools.islice(reader, chunks_done))
    compact = _get_control_value(segment_controls, "pass1_format", "ordinary") == "compact"
    segmented = get_source_typed_rows(segmented)
    if model_system and controls["segmentation"] != "quotes":
        segmented = [dict(row, type=SYSTEM_SPEAKER) if is_bracket_system_row(row) else row for row in segmented]

    def check_chunk(index, rows):
        if only is not None and index not in only:
            return True
        label = labels[index] if index < len(labels) else None
        return _matches_current_chunk(
            admitted_chunks[index], rows, analyses[index], controls, expected[index] if expected else None, label,
            compact=compact and label == "compact", allow_saved_near_miss=allow_saved_near_miss,
            segment_controls=segment_controls)

    labelled = {i for i, analysis in enumerate(analyses)
                if any(region.get("source_label") for region in analysis.regions)}

    def match_from(index, cursor, reading, seen, get_model_chunk_ends):
        return _match_current_rows(
            index, cursor, reading, seen, get_model_chunk_ends, chunks_done=chunks_done,
            segmented=segmented, labelled=labelled, check_chunk=check_chunk)

    return _match_chunk_rows(segmented, admitted_chunks, chunks_done, segment_chunk_counts, check_chunk, match_from)


def is_completed_prefix_matching(segmented, admitted_chunks, chunks_done, *, auto_quote_roles=False,
                                 bracket_roles=None, model_system=False,
                                 segment_controls=None, quote_resolutions=None,
                                 resolutions=None, segment_chunk_counts=None,
                                 allow_saved_near_miss=False, step1_reading=None, reuse_unmarked=False):
    """Validate the envelope before dispatch. Only absent markers permit historical readings.

    `reuse_unmarked` is for a restart at a clean cut, which has always kept the rows saved before the marker (#4424).
    The marked chunks of such a save still have to pass the live gate."""
    if (not isinstance(segmented, list) or type(chunks_done) is not int
            or not 0 <= chunks_done <= len(admitted_chunks)):
        return False
    valid_reading, chunk_readings = normalize_step1_reading(step1_reading, chunks_done)
    if not valid_reading or any(tag not in (None, STEP1_READING_CURRENT) for tag in chunk_readings or ()):
        return False
    if segment_chunk_counts is not None:
        if (not isinstance(segment_chunk_counts, list)
                or len(segment_chunk_counts) != chunks_done
                or any(type(count) is not int or count < 1 for count in segment_chunk_counts)
                or sum(segment_chunk_counts) != len(segmented)):
            return False
    # A bracketed paragraph voiced by the book's choice (#2808) is narration
    # to the quote marks this walk compares against.
    from bracket_roles import BRACKET_ROLE_FIELD
    # The words of a verbatim chunk of the model do not check its types. Auto has its own rule for a SYSTEM row (#3214).
    types = ("SPOKEN", "NARRATOR", *((SYSTEM_SPEAKER,) if model_system or auto_quote_roles else ()))
    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str) or row.get("type") not in types or (
            (row.get(BRACKET_ROLE_FIELD) == "speech" and row.get("type") != "SPOKEN")
            or (is_bracket_system_row(row) and row.get("type") != "NARRATOR")) for row in segmented):
        return False
    if not chunks_done:
        return not segmented
    options = dict(
        auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system,
        segment_controls=segment_controls, quote_resolutions=quote_resolutions, resolutions=resolutions,
        allow_saved_near_miss=allow_saved_near_miss)
    if chunk_readings is not None and None not in chunk_readings:
        return _matches_current_prefix(
            segmented, admitted_chunks, chunks_done, segment_chunk_counts=segment_chunk_counts, **options)
    from roxy_checkpoint_legacy import _get_compact_chunk_counts, matches_legacy_prefix
    marked = frozenset(index for index, tag in enumerate(chunk_readings or ()) if tag is not None)
    if not marked:
        return matches_legacy_prefix(segmented, admitted_chunks, chunks_done, segment_chunk_counts=segment_chunk_counts, **options)

    def are_marked_chunks_current():
        counts = segment_chunk_counts or _get_compact_chunk_counts(segmented, admitted_chunks[:chunks_done])
        return counts is not None and _matches_current_prefix(
            segmented, admitted_chunks, chunks_done, only=marked, segment_chunk_counts=counts, **options)

    if reuse_unmarked and are_marked_chunks_current():
        return True
    # The per-chunk check refuses some older rows that the whole-prefix check of an unmarked save takes. One later
    # chunk with a marker must not lose them, so that check still reads them once the live gate took the marked rows.
    if matches_legacy_prefix(segmented, admitted_chunks, chunks_done, chunk_readings=chunk_readings,
                             segment_chunk_counts=segment_chunk_counts, **options):
        return True
    return are_marked_chunks_current() and matches_legacy_prefix(
        segmented, admitted_chunks, chunks_done, segment_chunk_counts=segment_chunk_counts, **options)


def get_checkpoint_segment_cut(records, chunks_done, stage, *, failed_quote_controls=None, **quote_controls):
    """Check accepted boundaries and the active unit of a failed segmentation."""
    evidence = ParagraphCutEvidence(records)
    for index in range(min(chunks_done, len(records) - 1)):
        cut = get_admitted_segment_cut(records, index, paragraph_evidence=evidence, **quote_controls)
        if cut is not None:
            return cut
    if stage == 'segment_failed':
        return get_admitted_segment_cut(records, chunks_done, paragraph_evidence=evidence,
                                        **(failed_quote_controls or quote_controls))
    return None
