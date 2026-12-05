"""Qwen3-ForcedAligner pure core (#1844) — bounded, fail-closed alignment helpers.

Pure standard library only; no torch/qwen_asr import here. Sentence
splitting and token mapping are adapted from ReadAloudMaker
(https://github.com/REFLEXGAMING007/ReadAloudMaker, MIT License, pinned
commit 8ba70a83383e8a5bddd8b859016ffbbcefccba18, Copyright (c) 2026
ReadAloudMaker contributors): the sentence boundary logic,
punctuation-free token mapping and window planner were re-derived over
AA2's own normalization. Two deliberate divergences from the donor:

* Times are never clamped, stretched or repaired. A non-monotonic,
  overlapping, saturating, out-of-bounds or text-mismatched aligner
  result raises instead of being made plausible (AA2's 1 ms SMIL
  quantum rule has the same shape in epub_readaloud). A zero-length
  word [t, t] is kept as the point in time the model reported (a known
  upstream defect, see get_validated_aligner_tokens); a sentence whose
  words give it no duration still raises.
* Casefold expansions are tracked per normalized character instead of
  being truncated to the first character.

Nothing here proves acoustic accuracy or that a worker's reported
intervals were produced by the claimed model: token times are model
estimates, and parent validation is structural consistency (bounds,
text scopes, frame offsets, cursor continuity) plus preserved
provenance. Actual-model inference on known PCM is separate bounded
evidence; no all-language or device accuracy is claimed. The callers
validate exact normalized text correspondence, ordering and bounds
before any time is used as a clip.
"""
import math
import re
import unicodedata
from fractions import Fraction
from functools import partial

from english_noun_heads import DEPICTION_OBJECT_NOUNS, HUMAN_ROLE_NOUNS, get_canonical_noun_head
from silent_word_characters import remove_silent_word_characters

MAX_ALIGN_SECONDS = 180.0
# Proven sequential scheduling (parent diagnostics v4/v6): an estimated
# 20-second text target with a 3-second audio tail, grown in 3-second
# steps by the worker against the measured previous-end cursor. These
# values only *schedule* inference; clips come from actual model tokens.
DEFAULT_WINDOW_TARGET_SECONDS = 20.0
WINDOW_TAIL_SECONDS = 3.0
WINDOW_GROWTH_SECONDS = 3.0
MAX_SEQUENTIAL_CALLS_PER_WINDOW = 64
MAX_TOKENS_PER_SLICE = 20000
MAX_TEXT_CHARS = 20000

# The forced aligner covers 11 languages (HF model card); the ASR models
# support more, but only these are valid for forced alignment here.
SUPPORTED_ALIGNER_LANGUAGES = (
    "Chinese", "English", "Cantonese", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
)

_LANGUAGE_NAMES = {
    "en": "English", "eng": "English",
    "de": "German", "deu": "German", "ger": "German",
    "fr": "French", "fra": "French", "fre": "French",
    "es": "Spanish", "spa": "Spanish",
    "it": "Italian", "ita": "Italian",
    "pt": "Portuguese", "por": "Portuguese",
    "ru": "Russian", "rus": "Russian",
    "zh": "Chinese", "zho": "Chinese", "chi": "Chinese",
    "ja": "Japanese", "jpn": "Japanese",
    "ko": "Korean", "kor": "Korean",
    "yue": "Cantonese", "cantonese": "Cantonese",
}

TERMINATORS = ".!?…。！？"
CLOSERS = "\"'”’)]}）」』»"

DOTTED_TITLE_PREFIXES = frozenset({"mr", "mrs", "ms", "dr"})
_ABBREVIATIONS = DOTTED_TITLE_PREFIXES | frozenset(
    ("prof", "sr", "jr", "st", "vs", "etc",
     "fig", "no", "vol", "ch", "chap", "ed", "al", "inc", "ltd", "co",
     "corp", "dept", "univ", "approx", "est", "min", "max", "sec", "hr",
     "mt", "ft", "ave", "blvd", "rd", "gen", "col", "capt", "lt", "sgt")
)

# The aligner treats these as abbreviations because a missed split there only
# coarsens highlighting. A TTS chunk boundary is different: missing one cuts
# the audio mid-sentence (#2465). A caller may therefore accept "no." and
# "etc." as sentence ends when a high-confidence opener follows, while every
# other abbreviation stays protected (St. John, No. 3, Dr. Vale, decimals and
# dotted acronyms never qualify).
_TTS_AMBIGUOUS_ABBREVIATIONS = frozenset({"no", "etc"})

# #2495: these abbreviations can also end a sentence, but only in one narrow
# position. A clock mark has to follow a numeral ("5 p.m."), so a lowercase
# inline use or an unclocked mark gains no new TTS promotion. A company suffix
# has to follow another token and be followed by a high-confidence opener;
# "Vale Co. supplies" and "Vale Co. Ltd." both stay together, and a suffix at
# the start of a bounded continuation is not promoted. Titles, numbers and
# dotted acronyms are deliberately absent and retain their existing
# protections.
_TTS_TIME_ABBREVIATIONS = frozenset({"a.m", "p.m"})
_TTS_COMPANY_SUFFIXES = frozenset({"co", "inc", "ltd", "corp"})
# The #2495 company rule as PR #2543 shipped it, without the #2546 guards.
# Only grouping profiles use it, to reconstruct chunk layouts saved with it.
TTS_UNGUARDED_COMPANY_SUFFIXES = "unguarded_company_suffixes"

# Float rounding guard only: the aligner rounds times to milliseconds, so
# a token ending exactly at the slice end is valid to within 5 ms.
_TIME_TOLERANCE_SECONDS = 0.005


def get_aligner_language_name(value, available_languages=None):
    """Map an EPUB language tag or name to an aligner language name."""
    if isinstance(value, str) and value.strip():
        cleaned = value.strip().replace("_", "-").split("-")[0].lower()
        canonical = None
        for name in SUPPORTED_ALIGNER_LANGUAGES:
            if cleaned == name.lower():
                canonical = name
                break
        if canonical is None:
            canonical = _LANGUAGE_NAMES.get(cleaned)
        if canonical is not None:
            if available_languages is not None and (
                    not isinstance(available_languages, (list, tuple))
                    or canonical not in available_languages):
                raise ValueError("The selected Qwen model does not list support for %s." % canonical)
            return canonical
    reported = value[:128] + "..." if isinstance(value, str) and len(value) > 128 else value
    raise ValueError(
        "Qwen3-ForcedAligner does not support language %r. Supported: %s"
        % (reported, ", ".join(SUPPORTED_ALIGNER_LANGUAGES)))


def is_aligner_language_supported(value):
    try:
        get_aligner_language_name(value)
        return True
    except ValueError:
        return False


def split_sentences(text, *, accept_ambiguous_starts=False,
                    accept_terminal_abbreviations=True, additional_abbreviations=(),
                    rank_boundary_policy=None):
    """Return sentence ranges as (start, end) over ``text``.

    Ranges do not overlap but may not cover whitespace between sentences;
    use :func:`cover_ranges` when every character must belong to one.

    ``accept_ambiguous_starts`` is the TTS policy (#2465). It is off by
    default, so alignment keeps the aligner's abbreviation list unchanged. With
    it on, ``no.`` and ``etc.`` end a sentence when a high-confidence opener
    (``_SENTENCE_STARTERS``) follows, while honorifics, proper-name forms
    (``St. John``), numbered forms (``No. 3``), decimals and dotted acronyms
    keep their existing reading.

    ``accept_terminal_abbreviations`` extends that TTS policy to the narrow
    terminal uses in ``_TTS_TIME_ABBREVIATIONS`` and
    ``_TTS_COMPANY_SUFFIXES`` (#2495). It has no effect unless
    ``accept_ambiguous_starts`` is on, and ``False`` reproduces the #2465
    policy for saved chunk layouts. ``TTS_UNGUARDED_COMPANY_SUFFIXES``
    reproduces the company-suffix rule saved before #2546.

    A versioned chunk planner can protect additional abbreviated titles
    without changing earlier layouts or alignment. When a rank boundary
    policy is selected, a configured title can end a sentence given that
    policy's evidence of a rank and a separate sentence starter.
    """
    if (type(accept_terminal_abbreviations) is not bool
            and accept_terminal_abbreviations != TTS_UNGUARDED_COMPANY_SUFFIXES):
        raise ValueError("Unknown TTS terminal abbreviation policy: %r"
                         % (accept_terminal_abbreviations,))
    length = len(text)
    if not text.strip():
        return []

    bounds = []
    index = 0
    while index < length:
        char = text[index]
        if char not in TERMINATORS:
            index += 1
            continue
        if (char == "." and 0 < index < length - 1
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()):
            index += 1
            continue
        end = index + 1
        explicit_stop = False
        while end < length and text[end] in TERMINATORS:
            if text[end] in "!?！？":
                explicit_stop = True
            end += 1
        while end < length and text[end] in CLOSERS:
            end += 1
        if char == "." and _is_abbreviation(text, index, additional_abbreviations,
                                            rank_boundary_policy) \
                and not _is_terminal_acronym(text, index, end) \
                and not (accept_ambiguous_starts
                         and _is_confident_tts_sentence_start(
                             text, index, end,
                             accept_terminal_abbreviations, explicit_stop)):
            index = end
            continue
        if end >= length or text[end].isspace() or char in "。！？":
            bounds.append(end)
        index = end

    ranges = []
    start = 0
    for boundary in bounds:
        if boundary > start:
            ranges.append((start, boundary))
            start = boundary
    if start < length:
        ranges.append((start, length))
    return [item for item in ranges if text[item[0]:item[1]].strip()]


def cover_ranges(text, ranges):
    """Extend sentence ranges so they cover every character exactly once."""
    ranges = [item for item in ranges if text[item[0]:item[1]].strip()]
    if not ranges:
        return []

    covered = []
    for index, (start, end) in enumerate(ranges):
        if index == 0:
            start = 0
        covered.append([start, end])
    for index in range(len(covered) - 1):
        covered[index][1] = covered[index + 1][0]
    covered[-1][1] = len(text)
    return [(start, end) for start, end in covered if end > start]


# Words that, capitalized, open a new sentence far more often than they
# continue a name (#1872). A dotted acronym ("U.S.") followed by one of
# them ends its sentence: "in the U.S. He works" splits, while "the U.S.
# Army" or "U.S. Senator" stays one sentence. Closed and conservative on
# purpose: a missed split only coarsens highlighting, a wrong one would
# cut a sentence in two.
_SENTENCE_STARTERS = frozenset((
    "I", "He", "She", "It", "We", "They", "You", "His", "Her", "Its", "Our",
    "Their", "My", "Your", "The", "A", "An", "This", "That", "These",
    "Those", "There", "Here", "But", "And", "So", "Then", "When", "While",
    "After", "Before", "Later", "Now", "Yet", "Still", "However", "Meanwhile",
    "If", "As", "In", "On", "At", "What", "Why", "How", "Who", "Where",
    "No", "Yes", "Not"))


_NEXT_WORD = re.compile(r"\s+([A-Za-z]+)\b")
# Replay the rank rule used by the first terminal-rank receipts.
_LEGACY_RANK_COMPLEMENT = re.compile(
    r"\b(?:(?i:rank\s+(?:of|was|is)|as\s+a)|"
    r"(?i:promoted)(?:\s+(?:[A-Z][^\W\d_]*|him|her|them|me|us)){0,3}\s+to)\s+\Z")
# "Identified herself as a Cmdr. He" can name an officer. The current
# policy looks for the role of the rank in a statement or appointment.
_RANK_APPOINTEE = (
    r"(?:(?:\s+(?:[A-Z][^\W\d_]*|him|her|them|me|us)){0,3}"
    r"|(?i:\s+(?:the|a|an)(?:\s+[^\W\d_]+){1,3}))")
_RANK_COMPLEMENT_PREFIX = (
    rf"\b(?:(?i:rank\s+(?:of|was|is)|(?:retired|served)\s+as\s+a)|"
    rf"(?i:promoted){_RANK_APPOINTEE}\s+(?i:to)")
_RANK_COMPLEMENTS = {
    "legacy": _LEGACY_RANK_COMPLEMENT,
    "contextual": re.compile(_RANK_COMPLEMENT_PREFIX + r")\s+\Z"),
    "appointment": re.compile(
        _RANK_COMPLEMENT_PREFIX
        + rf"|(?i:commissioned|appointed){_RANK_APPOINTEE}\s+(?i:as\s+a))\s+\Z"),
}
# An appointment can also name a bare plural group ("appointed reserve
# officers as a Cmdr."). Retain the narrower complement for sealed plans.
_PLURAL_RANK_APPOINTMENT = re.compile(
    r"\b(?i:appointed|commissioned)\s+(?:[a-z]+\s+){0,2}[a-z]+s\s+(?i:as\s+a)\s+\Z")
_RANK_PRONOUNS = frozenset(("I", "He", "She", "It", "We", "They", "You"))
_RANK_PRONOUN_CONTRACTION = re.compile(r"['’](?:d|ll|m|re|ve)(?=\s)", re.IGNORECASE)

# A personal pronoun can also be the officer's surname. Require a predicate
# after it, looking past a comma-delimited aside but never across a sentence.
# Replays the first clause-rank receipts (clause_rank_bounded_splits).
_RANK_PREDICATE_V1 = re.compile(
    r"(?:,[^,;.!?\n]+,)?\s+(?:[a-z]+ly\s+)?"
    r"(?:[a-z]+ed|(?!(?:across|towards|besides|versus)\b)[a-z]+s|"
    r"am|are|was|were|have|had|do|did|will|would|can|could|shall|should|may|might|must|"
    r"went|came|left|ran|saw|said|took|stood|sat|wrote|spoke|slept|felt|kept|read|knew)\b")
# The current rule also needs the clause to be independent: "thanks to" and
# words like "towards" are not verbs, common irregular past forms are, and
# "He’s" is a clause only when "is" or "has" can be read ("He’s now checking"),
# never as a possessive ("He’s deputy").
_RANK_ADVERB = (r"(?:[a-z]+ly|now|then|still|also|always|never|just|soon|often|already|once|"
                r"later|again|even|only|not)")
# In "workers went to the docks", the past form differs from the participle
# ("gone"). Forms shared with a participle ("sent") need syntactic context.
_RANK_DISTINCT_PAST = (
    "went|came|ran|saw|took|wrote|spoke|knew|began|became|bit|blew|bore|broke|chose|drew|drank|"
    "drove|ate|fell|flew|forgot|forgave|froze|gave|grew|hid|lay|rode|rang|rose|shook|sang|sank|"
    "sprang|stole|strode|swore|swam|tore|threw|woke|wore"
)
_RANK_SHARED_PAST = (
    "left|said|stood|sat|slept|felt|kept|read|set|put|cut|let|hit|shut|bet|cast|cost|hurt|quit|"
    "spread|bent|bled|brought|built|burnt|bought|caught|clung|crept|dealt|dug|fed|fought|found|"
    "fled|flung|got|hung|heard|held|knelt|laid|led|leapt|lent|lit|lost|made|meant|met|paid|sought|"
    "sold|sent|shone|shot|slid|spent|spun|stuck|struck|swept|swung|taught|told|thought|understood|"
    "wept|won|wound"
)
_RANK_IRREGULAR_PAST = _RANK_DISTINCT_PAST + "|" + _RANK_SHARED_PAST
_RANK_NON_VERB_S = (r"(?:across|towards|besides|versus|afterwards|upwards|downwards|backwards|"
                    r"forwards|onwards|sideways|always|perhaps|whereas|unless|alongside|regardless)\b")
_RANK_PREDICATE = re.compile(
    rf"(?:,[^,;.!?\n]+,)?\s+(?:{_RANK_ADVERB}\s+)?"
    rf"(?:[a-z]+ed|(?!thanks\s+to\b|{_RANK_NON_VERB_S})[a-z]+s|"
    r"am|are|was|were|have|had|do|did|will|would|can|could|shall|should|may|might|must|"
    rf"{_RANK_IRREGULAR_PAST})\b")
_RANK_IS_CONTRACTION = re.compile(
    rf"['’]s\s+(?:{_RANK_ADVERB}\s+)?(?:[a-z]+ing|been|got|gone|a|an|the|not|never)\b")


# A participle can modify a possessed noun ("He’s missing adjutant").
# A determiner introducing its object, an oblique complement, or the end of
# the clause supports a progressive reading without guessing from -ing alone.
_RANK_PROGRESSIVE_COMPLEMENT = re.compile(
    r"(?=\s*(?:[.,;:!?)]|$)|\s+(?:a|an|the|my|your|his|her|its|our|their|this|that|"
    r"these|those|me|him|us|them|at|in|on|by|to|for|from|with|through|over|under|before|after)\b)")
# rank_name_bounded_splits recognized any s-final word immediately before a stop.
_RANK_PLURAL_OBJECT_V1 = re.compile(r"\s+[a-z]+s(?=\s*(?:[.!?)]|$))")


# In "She's briefing delegates at the gate", a bare plural takes the object
# position. In "He’s visiting relatives at the gate arrived", the verb after
# the adjunct belongs to the relatives. Keep the possessive reading available.
_RANK_PLURAL_HEAD = r"(?:[a-z]+(?<!s)s|children|people|men|women|feet|teeth|mice|geese|oxen)\b"
_RANK_PLURAL_OBJECT = re.compile(rf"\s+{_RANK_PLURAL_HEAD}")
_RANK_ADJUNCT = re.compile(
    rf"\s+(?:{_RANK_ADVERB}|(?:before|after|at|by|during|for|from|in|inside|near|on|outside|"
    r"over|past|through|under|until|with|without)\s+(?:(?:a|an|the|his|her|their)\s+)?"
    r"(?:(?:first|last|next)\s+)?[a-z]+|(?:each|every|this|last|next)\s+[a-z]+)\b")
_RANK_OBJECT_END = re.compile(
    rf"\s*(?:[.!?)]|$)|\s+and\s+(?:[a-z]+(?:ed|ing)|{_RANK_IRREGULAR_PAST})\b")


# A statement verifying a rank can use "the rank of" to introduce its value.
# Otherwise "rank of" also takes an officer's name or a possessed noun phrase.
_RANK_OF = re.compile(r"\brank\s+of\s+\Z", re.I)
_VERIFIED_RANK_OF = re.compile(
    r"\b(?:confirmed|verified|established)\s+(?:the|his|her|their)\s+rank\s+of\s+\Z", re.I)
_RANK_DETERMINER = r"(?:a|an|the|my|your|his|her|its|our|their|this|that|these|those)"
_RANK_MODIFIER = (r"(?:[a-z]+(?:ed|en|ing|ern|ous|ful|less|ical)|torn|worn|old|new|young|"
                  r"small|large|empty|first|last|next|north|south|east|west)")
_RANK_PREPOSITION = (r"(?:at|by|on|in|to|near|beside|beyond|across|along|during|for|from|inside|outside|over|past|"
                     r"through|under|until|with|without|before|after)")
_RANK_MODIFIED_PLURAL = re.compile(
    rf"(?:\s+{_RANK_MODIFIER}){{0,2}}" + _RANK_PLURAL_OBJECT.pattern)
# A modifier can itself be the head ("the shed"). A coordinator,
# preposition or auxiliary after it starts a new constituent.
_RANK_NOUN_HEAD = (rf"(?!(?:and|or|{_RANK_PREPOSITION}|{_RANK_DETERMINER}|"
                   r"had|have|has|was|were|is|are|did|will|would|can|could)\b)[a-z]+\b")
_RANK_NOUN = rf"(?:{_RANK_MODIFIER}\s+){{0,2}}{_RANK_NOUN_HEAD}"
_RANK_TIME_SPECIFIER = r"(?:each|every|this|last|next)"
_RANK_CLAUSE_ADJUNCT = re.compile(
    rf"\s+(?:{_RANK_ADVERB}|{_RANK_PREPOSITION}\s+(?:{_RANK_DETERMINER}\s+)?{_RANK_NOUN}"
    rf"|{_RANK_TIME_SPECIFIER}\s+{_RANK_NOUN})\b")
_RANK_COORDINATOR = re.compile(r",?\s+(?:and|or)\b")
_RANK_COORDINATE_VERB = re.compile(rf"\s+(?:[a-z]+(?:ed|ing)|{_RANK_IRREGULAR_PAST})\b")
_RANK_COORDINATE_OBJECT = re.compile(
    rf"\s+(?:{_RANK_DETERMINER}\s+)?{_RANK_NOUN}(?:\s+\d+\b)?")
_RANK_CLAUSE_STOP = re.compile(r"\s*(?:[.!?;:)]|$)")
_RANK_FINAL_SUBCLAUSE = re.compile(r",\s*(?:when|while|because|although)\s+[^,;:.!?\n]+(?=[.!?)]|$)")


_RANK_QUANTIFIED_PRONOUN = r"(?:all|both|each|either|neither|some|any|many|(?:a\s+)?(?:few|little)|several|most|two|three)"
_RANK_QUANTIFIER = rf"(?:{_RANK_QUANTIFIED_PRONOUN}|every|no)"
_RANK_SPECIFIER = rf"(?:{_RANK_QUANTIFIER}(?:\s+(?:of\s+)?{_RANK_DETERMINER})?|{_RANK_DETERMINER})"
# Productive adjective forms and compounds can modify a head even without
# an article. Keep coordinators and finite auxiliaries for the clause parser.
_RANK_ATTRIBUTE = (rf"(?:{_RANK_MODIFIER}|[a-z]+(?:al|ary|ent|ant|ive|able|ible|ish|iar)"
                   r"|[a-z]+(?:[-‐‑][a-z]+)+)")
_RANK_HEAD = (rf"(?!(?:{_RANK_QUANTIFIER}|of|because|while|when|although|then|"
              rf"should|may|might|must|shall|do|does|am|be|been)\b){_RANK_NOUN_HEAD}")
# A regular past needs a stem with a vowel. In "the new shed", "sh" is
# not such a stem. Irregular forms have their own evidence.
_RANK_FINITE_PAST = rf"(?:[a-z]*[aeiouy][a-z]*ed|{_RANK_IRREGULAR_PAST})\b"
# An adjective or participle can also be the last noun in a subject. A
# following finite verb cannot establish another noun head.
_RANK_NOMINAL = rf"(?:{_RANK_ATTRIBUTE}\s+(?!{_RANK_FINITE_PAST})){{0,2}}{_RANK_HEAD}"
_RANK_SPECIFIED_NOUN = rf"{_RANK_SPECIFIER}\s+{_RANK_NOMINAL}"
_RANK_PLURAL_NOUN = rf"(?={_RANK_HEAD}){_RANK_PLURAL_HEAD}"
_RANK_MEMBER = re.compile(
    rf"\s+(?:{_RANK_SPECIFIED_NOUN}|(?:{_RANK_ATTRIBUTE}\s+){{0,2}}{_RANK_PLURAL_NOUN})")
# An overt determiner after a coordinated verb licenses an unmarked modifier
# ("reviewing the blue chart"). Without that verb, an extra word can instead
# be the finite predicate of the possessed subject. Leave it for the caller.
_RANK_OBJECT_MODIFIER = (rf"(?:(?:[a-z]+ly\s+)?{_RANK_ATTRIBUTE}\s+|(?!{_RANK_PLURAL_HEAD})"
                         rf"{_RANK_HEAD}\s+(?!{_RANK_FINITE_PAST}))")
# A plural or a derived noun also supplies head evidence for an unmarked
# compound object ("railway equipment") after a coordinated verb.
_RANK_DERIVED_HEAD = rf"(?:{_RANK_PLURAL_NOUN}|[a-z]+(?:ment|ness|tion|ship|ity)\b)"
_RANK_VERB_OBJECT = re.compile(
    rf"\s+(?:{_RANK_SPECIFIER}\s+{_RANK_OBJECT_MODIFIER}{{0,2}}{_RANK_HEAD}"
    rf"|{_RANK_HEAD}\s+{_RANK_DERIVED_HEAD}|{_RANK_NOMINAL}|{_RANK_QUANTIFIED_PRONOUN}\b)(?:\s+\d+\b)?")
# A suffix alone also matches primary verbs. In subject position these can
# supply the finite predicate ("the crews rely on ...").
_RANK_CLAUSE_ADVERB = (rf"(?!(?:[a-z]ly|rely|apply|comply|imply|multiply|reply|supply|"
                       rf"bully|dally|rally|tally)\b){_RANK_ADVERB}")
_RANK_PHRASE_ADJUNCT = re.compile(
    rf"\s+(?:{_RANK_CLAUSE_ADVERB}|{_RANK_PREPOSITION}\s+(?:{_RANK_SPECIFIER}\s+)?{_RANK_NOMINAL}"
    rf"|{_RANK_TIME_SPECIFIER}\s+{_RANK_NOMINAL})\b")


# Only the recipient may intervene between a conferring verb and the rank.
# In "gave a description of the rank of", the intervening phrase is an object.
_RANK_PERSONAL_OBJECT = r"(?:him|her|them|me|us|you)"
_RANK_PERSON_NAME = r"[A-Z][^\W\d_]*(?:\s+[A-Z][^\W\d_]*){0,2}"
_RANK_RECIPIENT = rf"(?:{_RANK_PERSONAL_OBJECT}|{_RANK_PERSON_NAME}|{_RANK_SPECIFIED_NOUN})"
_CONFERRED_RANK_OF = re.compile(
    r"\b(?:(?i:rose|risen|advanced)\s+to"
    rf"|(?i:promoted|elevated|raised)(?:\s+{_RANK_RECIPIENT})?\s+to"
    rf"|(?P<transfer>(?i:gave|given|granted|awarded|assigned))(?:\s+(?P<recipient>{_RANK_RECIPIENT}))?"
    r"|(?i:attained|achieved|earned|reached|received|held|gained|conferred))"
    r"\s+(?i:the\s+rank\s+of)\s+\Z")


# The subject of a passive award already receives the rank. A fronted
# recipient can also precede the subject of an active transfer.
_RANK_PASSIVE = re.compile(
    rf"\b(?:am|is|are|was|were|be|been|being)(?:\s+{_RANK_ADVERB}){{0,2}}\s+\Z", re.I)
_RANK_FRONTED_RECIPIENT = re.compile(
    rf"\s*(?i:to)\s+{_RANK_RECIPIENT},?\s+(?:I|[Hh]e|[Ss]he|[Ww]e|[Tt]hey|[Yy]ou|"
    rf"{_RANK_RECIPIENT})(?:\s+(?:had|have|has))?\s+\Z")
# A bare "to" can introduce an infinitive ("to prepare") or a destination
# ("to sea"). Require a nominal complement before attaching it to the award.
_RANK_TO_RECIPIENT = re.compile(rf"\s+to(?:{_RANK_MEMBER.pattern}|\s+{_RANK_PERSONAL_OBJECT}\b)")
_RANK_SPECIFIED_OBJECT = re.compile(rf"\s+{_RANK_SPECIFIER}\b")
# goal_rank_bounded_splits: a fronted recipient can follow an introductory
# adjunct ("At dawn, to the cadet, they ..."), and adverbs can precede the
# verb ("the board unanimously awarded"). A "to" inside another phrase
# ("on the way to the capital,") is not fronted.
_RANK_AWARD_SUBJECT = (
    rf"(?:I|[Hh]e|[Ss]he|[Ww]e|[Tt]hey|[Yy]ou|{_RANK_RECIPIENT})(?:\s+(?:had|have|has))?")
_RANK_FRONTED_TO_SUBJECT = rf"(?:^|,)\s*(?i:to)\s+(?P<recipient>{_RANK_RECIPIENT}),?\s+{_RANK_AWARD_SUBJECT}"
_RANK_FRONTED_RECIPIENT_AFTER_ADJUNCT = re.compile(
    _RANK_FRONTED_TO_SUBJECT + rf"(?:\s+{_RANK_ADVERB}){{0,2}}\s+\Z")
# Most verbs that take an object and a "to" phrase use it as a destination
# or a recipient of their own ("steering barges to the harbor", "returning
# aides to them"). A "to" phrase fills the award's recipient only after a
# role participle that takes no such phrase: in "He’s visiting officers to a
# new hire", "visiting officers" can only be the possessed role.
_RANK_ROLE_PARTICIPLE = re.compile(
    r"(?:visiting|acting|presiding|attending|consulting|supervising|examining|investigating|"
    r"arresting|ranking|reigning|ruling|sitting|officiating|governing|outgoing|incoming|"
    r"remaining|surviving)")


# The issued role-clause policy rejects these modifiers before a bare human object.
# "Surviving" can ("surviving rivals"), but that reading licenses no recipient.
_RANK_OBLIQUE_ROLE = frozenset(("acting", "incoming", "officiating", "outgoing", "presiding",
                                "reigning", "remaining", "sitting"))
_RANK_AS_ROLE = re.compile(rf"\s+as{_RANK_VERB_OBJECT.pattern}")
_RANK_PREDICATIVE_STATE = re.compile(r"\s+(?:alert|asleep|awake|calm|faithful|loyal|quiet|ready|silent|still|true)\b")
_RANK_MANNER = re.compile(rf"\s+{_RANK_CLAUSE_ADVERB}\b")


# An instructional predicate selects an action after its object ("coaching
# officers to brief recruits"). A nominal recipient instead can complete an
# open award, provided the intervening bare noun can itself hold a rank.
_RANK_INSTRUCTION = frozenset(("advising", "coaching", "commanding", "educating", "instructing",
                              "mentoring", "teaching", "training", "tutoring"))
_RANK_OFFICE = (
    r"(?:officer|commander|captain|cadet|recruit|pilot|soldier|sailor|troop|guard|chief|"
    r"clerk|aide|judge|pupil|student|apprentice|hire|successor|replacement|applicant|delegate|"
    r"member|colleague|admiral|general|lieutenant|sergeant|major|colonel)s?|deput(?:y|ies)|children|people")
_RANK_PERSON_HEAD = rf"(?:{_RANK_OFFICE}|[a-z]+(?:ee|eer|ist|ician)s?)"
_RANK_PERSON = (rf"(?:{_RANK_PERSONAL_OBJECT}|{_RANK_PERSON_NAME}|(?:{_RANK_SPECIFIER}\s+)?"
                rf"(?:{_RANK_ATTRIBUTE}\s+){{0,2}}{_RANK_PERSON_HEAD})")
_RANK_TO_PERSON = re.compile(rf"\s+to\s+{_RANK_PERSON}")
# Causative "sit" can specify a position, arrangement or companion. With
# at/in/on, the head distinguishes a placement from a time or purpose adjunct.
_RANK_TIME_START = re.compile(rf"(?<!\s)\s+{_RANK_TIME_SPECIFIER}\b")
# In "last disrupted traffic", the adverb leaves a finite predicate. Require
# an event or time unit after bounded modifiers; a past form alone supplies
# no adjective evidence. Scheduled/planned events also have nominal readings.
_RANK_TIME_MODIFIER = (
    rf"(?:(?!{_RANK_TIME_SPECIFIER}\b|{_RANK_FINITE_PAST}){_RANK_ATTRIBUTE}|academic|clinic|dress|"
    r"early|evening|late|long|monthly|morning|other|planned|quiet|regular|scheduled|weekday|weekly)")
_RANK_TIME_HEAD = (
    r"(?:afternoon|appointment|assembly|audit|autumn|banquet|break|ceremony|class|concert|conference|"
    r"day|dinner|drill|evening|exercise|fall|festival|game|hearing|hour|inspection|interview|lesson|"
    r"match|meeting|minute|month|morning|night|period|performance|practice|recital|rehearsal|round|"
    r"scrimmage|season|service|session|shift|spring|summer|term|test|time|week|weekend|winter|"
    r"workshop|year|(?:mon|tues|wednes|thurs|fri|satur|sun)day)")


# A schedule modifier and an event nominalization also witness a time phrase
# ("next scheduled briefing"). A demonstrative can introduce a participial
# modifier ("this postponed rehearsal"); "last" could instead modify a verb.
def _compile_rank_seating_cue(modifier, head, scheduled_head):
    return re.compile(
        rf"\s+(?:next\s+door|this\s+way|last\s+(?:used|reserved|intended|designated)(?=\s+for\b)"
        rf"|{_RANK_TIME_SPECIFIER}\s+(?:{modifier}\s+){{0,2}}{head}"
        rf"|{_RANK_TIME_SPECIFIER}\s+(?:scheduled|planned)\s+{scheduled_head}"
        rf"|(?:this|each|every)\s+(?:{_RANK_ATTRIBUTE}\s+){{1,2}}{head})\b", re.I)


# The issued temporal_head policy identified a scheduled event by suffix.
_RANK_SEATING_CUE_ADJUNCT = _compile_rank_seating_cue(
    _RANK_TIME_MODIFIER, _RANK_TIME_HEAD, r"[a-z]+(?:tion|sion|ment|ing)")
# Match a compound event as a unit. Neither "open" nor "house" alone
# establishes that reading. With "scheduled" or "planned" the issued
# nominalization rule still applies, but an indefinite pronoun is an object.
_RANK_EVENT_HEAD = (
    rf"(?:open\s+house|town\s+hall|(?:book|career|science|trade)\s+fair|costume\s+fitting|"
    rf"{_RANK_TIME_HEAD}|auction|audition|briefing|demonstration|"
    r"fair|fitting|induction|orientation|screening|training)")
_RANK_EVENT_CUE_ADJUNCT = _compile_rank_seating_cue(
    rf"(?:{_RANK_TIME_MODIFIER}|autumn|daily|fall|quarterly|spring|summer|winter|yearly)", _RANK_EVENT_HEAD,
    r"(?!(?:any|every|no|some)thing\b)[a-z]+(?:tion|sion|ment|ing)")
_RANK_SEATING_PARTICLE = re.compile(r"\s+down\b")
_RANK_SEATING_PLACEMENT = re.compile(
    rf"\s+(?:(?:alongside|beside|opposite|next to|across from|in front of)\s+(?:{_RANK_SPECIFIER}\s+)?{_RANK_NOMINAL}"
    rf"|with\s+(?:{_RANK_PERSON}\b|{_RANK_SPECIFIER}\s+(?:families|family|parents?))"
    r"|in (?:alphabetical|descending|ascending|numerical|reverse) order"
    rf"|(?:around|at|behind|between|by|in|near|on|under)\s+(?:{_RANK_SPECIFIER}\s+)?"
    rf"(?:(?:{_RANK_ATTRIBUTE}|back|front|middle|separate)\s+){{0,2}}"
    r"(?:aisles?|armchairs?|beds?|bench(?:es)?|booths?|chairs?|circles?|couch(?:es)?|counters?|cushions?|"
    r"desks?|doors?|floors?|ground|groups?|lines?|pairs?|pews?|pillars?|places?|platforms?|ranks?|rows?|"
    r"seats?|sofas?|stations?|stools?|tables?|tiers?|walls?|windows?))\b")
# After "and", a transfer verb with bare goods also fits the plural noun
# grammar. Require evidence for its object before preferring the verb;
# "collecting societies" and "issuing authorities" can be coordinated subjects.
_RANK_TRANSFER_OF_GOODS = re.compile(
    rf"\s+(?:collecting|delivering|dispensing|distributing|handing|issuing|mailing|selling|serving)\s+"
    rf"(?:{_RANK_ATTRIBUTE}\s+)?(?:badges|ballots|books|cards|certificates|documents|drinks|forms|"
    r"leaflets|letters|meals|medals|parcels|passes|programs|programmes|rations|supplies|tickets|tokens)")
_RANK_AWARD_ADVERBS = rf"(?:\s+(?:almost|quite|very|{_RANK_ADVERB})){{0,4}}\s+\Z"
_RANK_FRONTED_TO = re.compile(_RANK_FRONTED_TO_SUBJECT + _RANK_AWARD_ADVERBS)
# A fronted dative must name someone who can receive the rank. A possessive
# determiner alone ("to their credit") supplies no evidence for that role.
_RANK_FRONTED_HOLDER = (
    rf"(?:{_RANK_OFFICE}|(?:superintendent|supervisor|candidate|trainee|trustee|appointee|"
    r"nominee|employee|nephew|niece|sibling|[a-z]+(?:eer|ician))s?)")
_RANK_FRONTED_PERSON = re.compile(
    rf"(?:{_RANK_PERSONAL_OBJECT}|{_RANK_PERSON_NAME}|{_RANK_SPECIFIER}\s+"
    rf"(?:{_RANK_ATTRIBUTE}\s+){{0,2}}{_RANK_FRONTED_HOLDER})")
# In a fronted dative, modifiers belong to the head before its first
# preposition. "The relief of the specialist" names a reaction. "The senior
# specialist from the clinic" names a person. A personal relative ("who")
# supplies independent evidence even for an unfamiliar occupation.
_RANK_KIN = (r"(?:(?:great[- ]|grand|step|half[- ]){0,2}(?:mother|father|parent|son|daughter|sister|brother)"
             r"(?:-in-law)?|cousin|aunt|uncle|husband|wife|spouse|grandchild)")
_RANK_DATIVE_HEAD = rf"(?:{_RANK_FRONTED_HOLDER}|{_RANK_KIN}s?|corporals?|[a-z]+ists?)"
_RANK_DATIVE_WORD = rf"(?!(?:of|who|that)\b){_RANK_HEAD}(?:[-‐‑][a-z]+)*"
_RANK_AFFILIATION = r"(?:from|in|at|of)"
_RANK_DATIVE_NOUN = (
    rf"{_RANK_SPECIFIER}\s+(?:{_RANK_DATIVE_WORD}\s+){{0,3}}"
    rf"(?:{_RANK_DATIVE_HEAD}(?:\s+{_RANK_AFFILIATION}\s+{_RANK_SPECIFIED_NOUN})?"
    rf"|{_RANK_DATIVE_WORD}\s+who\s+(?:[\w’'-]+\s+){{0,6}}[\w’'-]+)")
_RANK_DATIVE = rf"(?:{_RANK_PERSONAL_OBJECT}|{_RANK_PERSON_NAME}|{_RANK_DATIVE_NOUN})"
_RANK_FRONTED_DATIVE = re.compile(
    rf"(?:^|,)\s*(?i:to)\s+{_RANK_DATIVE}(?:\s+and\s+{_RANK_DATIVE})?,?\s+"
    + _RANK_AWARD_SUBJECT + _RANK_AWARD_ADVERBS)
# headed_dative_rank_bounded_splits: find the head before reading any
# complement. "As" and the remaining prepositions end the modifiers, so "to
# his credit as chief" is headed by "credit" and names no recipient. After a
# personal head, a complement of up to six words stays with that person ("to
# their chief as acting deputy", "to her pilot with the broken wrist").
_RANK_DATIVE_LINK = (r"(?:as|of|among|amongst|amid|amidst|like|unlike|than|about|against|toward|towards|upon|"
                     r"into|onto|within|between|behind|below|above|around|despite|beneath|besides|except|"
                     r"via|per|since|throughout|underneath|alongside|opposite|regarding|concerning)")
_RANK_QUALIFIER_WORD_LIMIT = 6
_RANK_HEADED_WORD = rf"(?!(?:{_RANK_DATIVE_LINK}|whom|whose|which)\b){_RANK_DATIVE_WORD}"


def _get_rank_qualifier_pattern(complement_word, relief_phrase=None):
    words = rf"(?:\s+{complement_word}){{1,{_RANK_QUALIFIER_WORD_LIMIT}}}"
    if relief_phrase:
        # Give the direct complement of "relief" its own noun phrase budget.
        words = rf"(?:(?:\s+{complement_word}){{0,5}}\s+relief{relief_phrase}|{words})"
    return rf"\s+(?:{_RANK_DATIVE_LINK}|{_RANK_PREPOSITION}){words}"


def _compile_headed_dative(qualifier, *, capture_recipients=False):
    modifiers = rf"{_RANK_SPECIFIER}\s+(?:{_RANK_HEADED_WORD}\s+){{0,3}}"
    head = rf"(?:{_RANK_PERSONAL_OBJECT}|{_RANK_PERSON_NAME}|{modifiers}{_RANK_DATIVE_HEAD})"
    coordinator = r"\s+and\s+"
    if capture_recipients:
        head = f"({head})"
        coordinator = f"({coordinator})"
    relative = rf"{modifiers}{_RANK_HEADED_WORD}\s+who\s+(?:[\w’'-]+\s+){{0,6}}[\w’'-]+"
    headed = rf"(?:{head}({qualifier})?|{relative})"
    return re.compile(
        rf"(?:^|,)\s*(?i:to)\s+{headed}(?:{coordinator}{headed})?,?\s+"
        + _RANK_AWARD_SUBJECT + _RANK_AWARD_ADVERBS)


_RANK_HEADED_DATIVE = _compile_headed_dative(_get_rank_qualifier_pattern(r"[\w’'-]+"))
_RANK_COMPOUND_DATIVE = _compile_headed_dative(_get_rank_qualifier_pattern(r"[\w’'‐‑-]+"))
_RANK_RELIEF_PHRASE = (
    rf"\s+(?:in|of)\s+(?:{_RANK_DETERMINER}\s+)?(?:{_RANK_HEADED_WORD}\s+){{0,3}}{_RANK_HEADED_WORD}")
_RANK_DIRECT_RELIEF_OBJECT = re.compile(
    _RANK_RELIEF_PHRASE + rf"(?=\Z|\s+(?:and|{_RANK_DATIVE_LINK}|{_RANK_PREPOSITION})\b)")
_RANK_RELIEF_QUALIFIER = re.compile(_get_rank_qualifier_pattern(r"[\w’'‐‑-]+", _RANK_RELIEF_PHRASE))
_RANK_RELIEF_DATIVE = _compile_headed_dative(_RANK_RELIEF_QUALIFIER.pattern)
# Keep the attachment plan's original reaction heads for saved receipts.
_RANK_REACTION_HEAD = (
    r"relief|joy|delight|surprise|dismay|horror|sorrow|regret|chagrin|disbelief|"
    r"disgust|distress|amazement|astonishment|bewilderment|embarrassment|consternation|"
    r"disappointment|satisfaction|amusement")
_RANK_REACTION = re.compile(
    rf"(?:my|your|his|her|its|our|their)\s+(?:[a-z]+\s+){{0,2}}(?:{_RANK_REACTION_HEAD})")
# In "the captain of the unit’s dismay", the whole qualified person can own
# the reaction. In "the pilot from the unit’s relief station", the possessed
# head is "station". An apostrophe alone cannot decide the attachment.
# Trace the possessor through nominal qualifiers. A relative clause or a
# separate adjunct ("despite the crew’s dismay") owns its own object.
_RANK_POSSESSOR_LINK = rf"(?:{_RANK_AFFILIATION}|as|with|by|near|beside|behind|among|between|under)"
_RANK_POSSESSOR_WORD = (
    rf"(?!(?:{_RANK_DATIVE_LINK}|{_RANK_PREPOSITION}|who|whom|whose|which|that|and|or)\b)[\w’'‐‑-]+")
_RANK_OWNER_TERM = rf"(?:{_RANK_POSSESSOR_WORD}|{_RANK_POSSESSOR_LINK})"
_RANK_OWNED_MODIFIERS = (
    rf"\s+(?P<owner>{_RANK_POSSESSOR_WORD})(?:['’]s|(?<=s)['’])\s+"
    rf"(?P<modifiers>(?:{_RANK_HEADED_WORD}\s+){{0,3}})")
_RANK_OWNED_REACTION_HEAD = rf"(?:{_RANK_REACTION_HEAD}|shock|credit|shame|annoyance)"
_RANK_ARTWORK_REACTIONS = frozenset(("pride", "excitement", "enthusiasm", "unease", "interest"))
_RANK_POSSESSED_REACTION = re.compile(
    rf"\s+{_RANK_POSSESSOR_LINK}(?:\s+{_RANK_OWNER_TERM}){{0,4}}{_RANK_OWNED_MODIFIERS}"
    rf"(?P<head>{_RANK_OWNED_REACTION_HEAD})"
    rf"(?=\Z|\s+(?:{_RANK_DATIVE_LINK}|{_RANK_PREPOSITION})\b)")
# Read the first possessed head with a complement. In "the archive’s pride
# at Delft’s relief", the later possessor belongs to the object of "at".
_RANK_POSSESSED_COMPLEMENT = re.compile(
    rf"\s+{_RANK_POSSESSOR_LINK}(?:\s+{_RANK_OWNER_TERM}){{0,4}}?{_RANK_OWNED_MODIFIERS}"
    rf"(?P<head>{_RANK_HEADED_WORD})"
    rf"(?:\s+(?P<link>{_RANK_DATIVE_LINK}|{_RANK_PREPOSITION})\b|\Z)")
_RANK_ARTWORK_QUALIFIER_HEADS = HUMAN_ROLE_NOUNS | DEPICTION_OBJECT_NOUNS | frozenset(
    ("staff", "guide", "display", "exhibit", "copy", "model", "replica", "photograph", "photo", "rubbing"))
# Read the outer landmark before the dependent artwork. Both noun phrases
# have their own bounded modifiers ("by the guild’s wooden fence around the relief in grey slate").
_RANK_LOCATION = (r"(?:above|across|along|alongside|around|at|behind|below|beneath|beside|between|beyond|"
                  r"by|inside|near|opposite|outside|over|past|through|under|within)")
_RANK_OWNER = rf"{_RANK_POSSESSOR_WORD}(?:['’]s|(?<=s)['’])"


def _get_located_artwork_pattern(landmark_head):
    return (rf"\s+{_RANK_LOCATION}\s+(?:{_RANK_DETERMINER}\s+)?{_RANK_OWNER}\s+"
            rf"(?:{_RANK_HEADED_WORD}\s+){{0,3}}{landmark_head}\s+(?:to|{_RANK_LOCATION})\s+"
            rf"(?:(?:{_RANK_DETERMINER}|{_RANK_OWNER})\s+)?relief{_RANK_RELIEF_PHRASE}")


_RANK_LOCATED_ARTWORK = re.compile(_get_located_artwork_pattern(rf"(?P<landmark>{_RANK_HEADED_WORD})"))
_RANK_LANDMARK_HEADS = frozenset(
    "aisle arch archway balustrade barrier bridge corridor doorway enclosure entrance fence footbridge gallery gate "
    "gateway hall hallway ladder landing lane parapet passage passageway path pathway platform ramp rail railing road "
    "stair staircase stairway step terrace trail tunnel vestibule walkway wall".split())
_RANK_SOLE_RECIPIENT = r"the (?:sole|only) (?:award recipient|recipient of the award)"
_RANK_DECLARED_PERSON = r"[\w’'‐‑-]+(?:[ \t]+[\w’'‐‑-]+){0,4}"
_RANK_RECIPIENT_DECLARATION = re.compile(
    rf"(?:\A|(?<=[.!?]))[ \t]*(?:{_RANK_SOLE_RECIPIENT} was (?P<value>{_RANK_DECLARED_PERSON})|"
    rf"(?P<subject>{_RANK_DECLARED_PERSON}) was {_RANK_SOLE_RECIPIENT})\.\Z", re.I)
_RANK_SEPARATE_DUTY = re.compile(
    rf"(?<=\.)[ \t]+(?P<action>[a-zA-Z]+ing)\s+(?:the\s+)?(?:{_RANK_HEADED_WORD}\s+){{0,3}}"
    rf"(?P<object>{_RANK_HEADED_WORD})(?P<destination>\s+to\s+{_RANK_PERSON_NAME}) was a separate duty"
    rf"(?: assigned to {_RANK_DECLARED_PERSON})?\.\Z")
_RANK_SPATIAL_DATIVE = _compile_headed_dative(
    rf"(?:{_RANK_RELIEF_QUALIFIER.pattern}|{_get_located_artwork_pattern(_RANK_HEADED_WORD)})", capture_recipients=True)
_TIMED_SEATING_POLICIES = ("timed_placement", "temporal_head", "event_phrase")
_RANK_DATIVE_BY_POLICY = {
    "directional": _RANK_FRONTED_DATIVE,
    "headed_dative": _RANK_HEADED_DATIVE,
    "compound_dative": _RANK_COMPOUND_DATIVE,
    "possessive_dative": _RANK_COMPOUND_DATIVE,
    "sculptural_relief": _RANK_COMPOUND_DATIVE,
    "relief_complement": _RANK_RELIEF_DATIVE,
    "attached_artwork": _RANK_RELIEF_DATIVE,
    "spatial_recipient": _RANK_SPATIAL_DATIVE,
    "role_clause": _RANK_SPATIAL_DATIVE,
    "placement": _RANK_SPATIAL_DATIVE,
    "complete_placement": _RANK_SPATIAL_DATIVE,
    "timed_placement": _RANK_SPATIAL_DATIVE,
    "temporal_head": _RANK_SPATIAL_DATIVE,
    "event_phrase": _RANK_SPATIAL_DATIVE,
}
_RANK_RELIEF_MATERIAL = frozenset(
    "alabaster basalt brass bronze ceramic clay copper gold granite gypsum iron ivory jade limestone marble pewter plaster "
    "porcelain sandstone slate silver stone terracotta terra-cotta wax wood wooden".split())
_RANK_RELIEF_TECHNIQUE = re.compile(
    r"(?:[a-z]+[-‐‑])?(?:carved|cast|chiseled|chiselled|embossed|engraved|etched|gilded|molded|moulded|sculpted|sculptured)|bas")
# A collection can own a depiction of an animal. A shelter can instead
# provide relief to one. Require both the collection and the pictured subject.
_RANK_COLLECTION = frozenset("archive collection gallery museum studio".split())
_RANK_PICTURED_FIGURE = frozenset("bird dove dragon eagle falcon griffin hawk horse lion stag".split())
_RANK_TO_EXTENT = re.compile(r"\s+to the (?:north|south|east|west|end)\b")
# Compass points compose ("southwest", "north-northeast"). A bearing
# may have a reference point ("to her left", "to the west of the clinic").
_RANK_COMPASS = r"(?:(?:north|south)(?:[-‐‑ ]?(?:east|west))?|east|west)"
_RANK_BEARING = rf"(?:{_RANK_COMPASS}(?:[-‐‑](?:north|south)(?:east|west))?|left|right)"
_RANK_BEARING_MODIFIER = (rf"(?!(?:{_RANK_DATIVE_HEAD})\b)(?:{_RANK_ATTRIBUTE}|[a-z]+(?:er|est)"
                          r"|far|immediate|extreme|due)")
_RANK_DIRECTION = re.compile(
    rf"\s+to\s+(?:the|my|your|his|her|its|our|their)\s+"
    rf"(?:(?:very|quite|more|most|{_RANK_CLAUSE_ADVERB})\s+)?(?:{_RANK_BEARING_MODIFIER}\s+)?"
    rf"(?:{_RANK_BEARING}(?:\s+and\s+(?:the\s+)?{_RANK_BEARING})?|end)\b"
    rf"(?:\s+of\s+(?:{_RANK_SPECIFIED_NOUN}|{_RANK_PERSON_NAME}|{_RANK_PERSONAL_OBJECT}\b|{_RANK_NOMINAL}))?")
_RANK_TO_NAME = re.compile(rf"\s+to\s+{_RANK_PERSON_NAME}")
_RANK_TO_NOMINAL = re.compile(rf"{_RANK_TO_RECIPIENT.pattern}|{_RANK_TO_NAME.pattern}")
# Consume a purpose or directive as a unit ("to brief the recruits"). The
# noun after the infinitive belongs to the action, not to the left award.
_RANK_ATTACHED_ADJUNCT = re.compile(
    rf"\s+to\s+{_RANK_HEAD}\s+{_RANK_SPECIFIED_NOUN}|{_RANK_TO_NOMINAL.pattern}|{_RANK_PHRASE_ADJUNCT.pattern}")


_DIRECTIONAL_POLICIES = tuple(_RANK_DATIVE_BY_POLICY)
_ATTACHMENT_POLICIES = ("attachment", "fronted_person", *_DIRECTIONAL_POLICIES)


def is_scene_quote_policy(rank_boundary_policy):
    """Select the quote grammar used when this rank policy issued its layout."""
    return rank_boundary_policy in ("fronted_person", *_DIRECTIONAL_POLICIES)


def _has_possessed_rank_reaction(qualifier, policy):
    reaction = _RANK_POSSESSED_REACTION.match(qualifier)
    if not reaction:
        return False
    if policy == "possessive_dative" or reaction["head"] != "relief":
        return True
    # Read the possessed noun, excluding the possessor ("the bronze foundry’s
    # profound relief"). A medium can also follow the head ("relief in clay").
    if any(word in _RANK_RELIEF_MATERIAL or _RANK_RELIEF_TECHNIQUE.fullmatch(word)
           for word in reaction["modifiers"].split()):
        return False
    suffix = qualifier[reaction.end():]
    if policy == "sculptural_relief":
        medium = suffix.split()
        return not (len(medium) == 2 and medium[0] in ("in", "of") and medium[1] in _RANK_RELIEF_MATERIAL)
    phrase = _RANK_DIRECT_RELIEF_OBJECT.match(suffix)
    if not phrase:
        return True
    link, *modifiers, head = phrase[0].split()
    if head in _RANK_RELIEF_MATERIAL:
        # "In finding gold" describes an action. Gold is its object.
        appearance = ("gleaming", "glinting", "glittering", "shimmering", "sparkling")
        return any(word.endswith("ing") and word not in appearance for word in modifiers)
    if link != "of":
        return True
    if head in ("motif", "emblem", "scene", "portrait") or "stylized" in modifiers or "stylised" in modifiers:
        return False
    # A heraldic figure supplies depiction evidence even without a collection.
    return not (head in _RANK_PICTURED_FIGURE
                and (reaction["owner"] in _RANK_COLLECTION or "heraldic" in modifiers)
                and all(word in ("a", "an", "the", "heraldic", "winged", "rampant") for word in modifiers))


def _is_supported_rank_qualifier(qualifier, policy):
    if policy not in ("possessive_dative", "sculptural_relief", "relief_complement", "attached_artwork"):
        return True
    if policy == "attached_artwork":
        owned = _RANK_POSSESSED_COMPLEMENT.match(qualifier)
        if owned:
            head = owned["head"]
            if head in _RANK_ARTWORK_REACTIONS:
                return False
            # The expanded matcher grants extra words only for "relief in/of …".
            # Charge them to the possessed head. A work mentioned inside a
            # different noun's complement cannot by itself establish a recipient.
            # A separate location or a personal/exhibit head licenses that
            # nested qualifier independently ("the archive’s aide at the relief").
            if (len(qualifier.split()) > 1 + _RANK_QUALIFIER_WORD_LIMIT and head != "relief"
                    and owned["link"] not in ("beside", "near", "behind", "under", "alongside", "opposite")
                    and not re.fullmatch(_RANK_DATIVE_HEAD, head)
                    and get_canonical_noun_head(head, _RANK_ARTWORK_QUALIFIER_HEADS) is None):
                return False
    return not _has_possessed_rank_reaction(qualifier, policy)


def _get_declared_rank_recipient(text, clause_start, participle, noun):
    # Look back at most two sentences within a fixed window. Cross an
    # intervening duty statement only if it describes the right-hand action,
    # its object and its destination independently of the award.
    start = max(0, clause_start - 256)
    duty = _RANK_SEPARATE_DUTY.search(text, start, clause_start)
    if duty:
        destination = _RANK_TO_NAME.match(text, noun.end())
        if (duty["action"].casefold() != participle or duty["object"] != noun[0].split()[-1]
                or not destination or not _RANK_CLAUSE_STOP.match(text, destination.end())
                or duty["destination"].split() != destination[0].split()):
            return None
        clause_start = duty.start()
    declaration = _RANK_RECIPIENT_DECLARATION.search(text, start, clause_start)
    if declaration:
        return (declaration["subject"] or declaration["value"]).casefold().split()
    return None


def _has_fronted_rank_recipient(fronted, policy, text, clause_start, participle, noun):
    if policy not in ("spatial_recipient", "role_clause", "placement", "complete_placement",
                      *_TIMED_SEATING_POLICIES):
        return all(_is_supported_rank_qualifier(q, policy) for q in fronted.groups() if q)
    first, first_qualifier, coordinator, second, second_qualifier = fronted.groups()
    for person, qualifier in ((first, first_qualifier), (second, second_qualifier)):
        if not qualifier or (_RANK_RELIEF_QUALIFIER.fullmatch(qualifier)
                             and _is_supported_rank_qualifier(qualifier, "attached_artwork")):
            continue
        located = _RANK_LOCATED_ARTWORK.fullmatch(qualifier)
        if not located:
            return False
        landmark = located["landmark"]
        if landmark in _RANK_ARTWORK_REACTIONS or re.fullmatch(_RANK_OWNED_REACTION_HEAD, landmark):
            return False
        if (get_canonical_noun_head(landmark, _RANK_LANDMARK_HEADS)
                and not _RANK_ROLE_PARTICIPLE.fullmatch(participle)):
            continue
        # A bare role ("visiting officers") or an unfamiliar landmark leaves
        # two attachments. Accept a complete declaration naming this person
        # in the source. A sole recipient cannot license a pair.
        if coordinator or fronted.start() > 256 or re.search(r"""[!?;:\n"”»’]""", fronted.string[:fronted.start()]):
            return False
        if person.casefold().split() != _get_declared_rank_recipient(text, clause_start, participle, noun):
            return False
    return True


def _get_rank_recipient_pattern(text, end, noun, policy, conferral, clause_start, participle):
    """Which postposed nominal, if any, could complete the left-hand award?"""
    if (policy not in ("recipient", "goal", *_ATTACHMENT_POLICIES) or not conferral or not conferral["transfer"]
            or conferral["recipient"] or _RANK_SPECIFIED_OBJECT.match(text, end)
            or _RANK_PASSIVE.search(text, clause_start, conferral.start())):
        return None
    role = _RANK_ROLE_PARTICIPLE.fullmatch(participle)
    if policy in _ATTACHMENT_POLICIES:
        prefix = text[clause_start:conferral.start()]
        dative = _RANK_DATIVE_BY_POLICY.get(policy)
        fronted = dative.search(prefix) if dative is not None else None
        if fronted and _has_fronted_rank_recipient(fronted, policy, text, clause_start, participle, noun):
            return None
        if role:
            target = _RANK_TO_NOMINAL
        elif participle in _RANK_INSTRUCTION and re.fullmatch(_RANK_PERSON, noun[0].strip()):
            target = _RANK_TO_PERSON
        else:
            # "Returning aides to Ada" has two possible recipients. Keep
            # the issued attachment reading where neither predicate decides.
            target = _RANK_TO_NAME
            policy = "attachment"
        front = _RANK_FRONTED_TO.search(prefix)
        if front:
            recipient = front["recipient"]
            if policy in ("fronted_person", *_DIRECTIONAL_POLICIES):
                if _RANK_FRONTED_PERSON.fullmatch(recipient):
                    return None
            elif not _RANK_REACTION.fullmatch(recipient):
                return None
        return target
    if _RANK_FRONTED_RECIPIENT.match(text, clause_start, conferral.start()):
        return None
    if policy == "recipient":
        return _RANK_TO_RECIPIENT
    if _RANK_FRONTED_RECIPIENT_AFTER_ADJUNCT.search(text[clause_start:conferral.start()]):
        return None
    return _RANK_TO_RECIPIENT if role else None


def _match_rank_seating_adjunct(text, start, *, pattern, cue):
    if _RANK_TIME_START.match(text, start):
        return cue.match(text, start) or _RANK_SEATING_PLACEMENT.match(text, start)
    return pattern.match(text, start)


def _get_rank_phrase_before_time(text, phrase, match_adjunct):
    # A compound ("bed spring") can end just before "next scheduled practice".
    # Check only within the matched phrase. Keep a location that already has
    # a valid continuation, such as "at the table next" followed by "to us".
    for cue in _RANK_TIME_START.finditer(text, phrase.start() + 1, phrase.end()):
        time = match_adjunct(text, cue.start())
        if time and time.end() > phrase.end() and not match_adjunct(text, phrase.end()):
            location = phrase.re.fullmatch(text, phrase.start(), cue.start())
            if location:
                return location
    return phrase


# These participles can describe a location. A by-phrase naming a person
# distinguishes "last inspected by the caretaker" from "last inspected the hall".
_RANK_PLACE_PREPOSITION = re.compile(rf"\s+(?:{_RANK_LOCATION}|in|on|next to)\b")
_RANK_PLACE_PASSIVE = re.compile(
    r"\s+(?:last|next)\s+(?:booked|cleaned|closed|constructed|decorated|inspected|locked|maintained|"
    r"occupied|(?:re)?(?:built|designed|opened|painted|sealed)|renovated|repaired|reserved|restored|"
    r"swept|unlocked|used)\s+by\b")
_RANK_BY_PRONOUN = re.compile(rf"\s+{_RANK_PERSONAL_OBJECT}\b")
_RANK_AGENT_NAME = re.compile(rf"\s+{_RANK_PERSON_NAME}\b")
_RANK_ROLE_ATTRIBUTE = (
    rf"(?:(?!{_RANK_TIME_SPECIFIER}\b|{_RANK_FINITE_PAST}){_RANK_ATTRIBUTE}|chief|day|experienced|"
    r"head|junior|night|retired|senior)")
_RANK_BY_ROLE = re.compile(
    rf"\s+(?:{_RANK_SPECIFIER}\s+)?(?:{_RANK_OWNER}\s+)?(?:{_RANK_ROLE_ATTRIBUTE}\s+){{0,2}}"
    rf"(?P<head>{_RANK_HEADED_WORD})", re.I)


def _get_rank_place_modifier_end(text, phrase):
    end = phrase.end()
    if not _RANK_PLACE_PREPOSITION.match(text, phrase.start(), end):
        return end
    # Some compound location matches already include "last" as a noun.
    start = end
    for cue in _RANK_TIME_START.finditer(text, phrase.start() + 1, end):
        if cue.end() == end and phrase.re.fullmatch(text, phrase.start(), cue.start()):
            start = cue.start()
    passive = _RANK_PLACE_PASSIVE.match(text, start)
    if passive:
        role = _RANK_BY_ROLE.match(text, passive.end())
        if role and (get_canonical_noun_head(role["head"], HUMAN_ROLE_NOUNS)
                     or re.fullmatch(_RANK_PERSON_HEAD, role["head"], re.I)):
            # A role can license its name ("Inspector Vale"). Capitalization
            # alone also occurs in deadlines such as "closed by Memorial Day".
            name = _RANK_AGENT_NAME.match(text, role.end())
            return name.end() if name else role.end()
        pronoun = _RANK_BY_PRONOUN.match(text, passive.end())
        if pronoun:
            return pronoun.end()
    return end


def _has_grounded_rank_progressive(text, end, rank_start, policy):
    """Consume the object and its dependents before deciding who owns a predicate."""
    clause_start = text.rfind(".", 0, rank_start) + 1
    use_phrase_grammar = policy in ("conferred", "recipient", "goal", *_ATTACHMENT_POLICIES)
    conferral = None
    if _RANK_OF.search(text, clause_start, rank_start):
        if use_phrase_grammar:
            conferral = _CONFERRED_RANK_OF.search(text, clause_start, rank_start)
        use_phrase_grammar = conferral is not None
        # "Confirmed the rank of" supports the older bare-object reading, but
        # can also introduce a name. Never expand that reading in this frame.
        if not conferral and (not _VERIFIED_RANK_OF.search(text, clause_start, rank_start)
                              or not _has_sealed_rank_plural_object(text, end)):
            return False
    member = _RANK_MEMBER if use_phrase_grammar else _RANK_MODIFIED_PLURAL
    phrase_adjunct = _RANK_PHRASE_ADJUNCT if use_phrase_grammar else _RANK_CLAUSE_ADJUNCT
    verb_object = _RANK_VERB_OBJECT if use_phrase_grammar else _RANK_COORDINATE_OBJECT
    participle = text[max(0, end - 64):end].split()[-1].casefold()
    seating = (participle == "sitting" and policy in
               ("placement", "complete_placement", *_TIMED_SEATING_POLICIES))
    particle = _RANK_SEATING_PARTICLE.match(text, end) if seating else None
    noun = member.match(text, particle.end() if particle else end)
    needs_placement = False
    complement = None
    bare_role = (policy in ("role_clause", "placement", "complete_placement", *_TIMED_SEATING_POLICIES)
                 and (participle in _RANK_OBLIQUE_ROLE or participle == "surviving"))
    if bare_role:
        # A manner adjunct, an explicit role complement, or a state after
        # "remain" can ground the progressive without a direct object.
        complement = _RANK_MANNER.match(text, end) or _RANK_AS_ROLE.match(text, end)
        if not complement and not noun and participle == "remaining":
            complement = _RANK_PREDICATIVE_STATE.match(text, end)
    if complement:
        noun = complement
        recipient = None
    elif noun:
        # Evaluate the possible object independently of any award witness.
        # A bare human role cannot be the object of "presiding" or "remaining".
        # Even a transitive reading of "surviving rivals" cannot take a recipient.
        bare_role = bare_role and not _RANK_SPECIFIED_OBJECT.match(text, end)
        if bare_role and participle in _RANK_OBLIQUE_ROLE:
            head = noun[0].split()[-1]
            if re.fullmatch(_RANK_PERSON_HEAD, head) or get_canonical_noun_head(head, HUMAN_ROLE_NOUNS):
                if not seating:
                    return False
                needs_placement = particle is None
        recipient = _get_rank_recipient_pattern(text, end, noun, policy, conferral, clause_start, participle)
        if bare_role and recipient is None:
            recipient = _RANK_TO_PERSON
    else:
        return False
    if policy in _ATTACHMENT_POLICIES and use_phrase_grammar:
        phrase_adjunct = _RANK_ATTACHED_ADJUNCT
    # A bare role can own the finite verb in "councillors at the table last
    # voted at noon". Require an overt object marker before reattaching time.
    timed_seating = (seating and policy in _TIMED_SEATING_POLICIES
                    and (particle is not None or _RANK_SPECIFIED_OBJECT.match(text, end) is not None))
    match_adjunct = phrase_adjunct.match
    if timed_seating and policy != "timed_placement":
        cue = _RANK_EVENT_CUE_ADJUNCT if policy == "event_phrase" else _RANK_SEATING_CUE_ADJUNCT
        match_adjunct = partial(_match_rank_seating_adjunct, pattern=phrase_adjunct, cue=cue)
    place_modifier = timed_seating and policy == "event_phrase"
    has_transfer_recipient = False
    end = noun.end()
    while True:
        # Check placement at the object boundary. A place inside a later
        # purpose adjunct ("for the briefing on the benches") belongs to it.
        if seating:
            placement = _RANK_SEATING_PARTICLE.match(text, end) or _RANK_SEATING_PLACEMENT.match(text, end)
            if placement and policy != "placement" and not needs_placement:
                adjunct = match_adjunct(text, end)
                if adjunct and adjunct.end() > placement.end():
                    placement = None  # Let the adjunct loop consume the full compound.
                elif timed_seating:
                    placement = _get_rank_phrase_before_time(text, placement, match_adjunct)
            if placement:
                needs_placement = False
                end = _get_rank_place_modifier_end(text, placement) if place_modifier else placement.end()
        object_end = end
        while True:
            adjunct = match_adjunct(text, end)
            if policy in _DIRECTIONAL_POLICIES and use_phrase_grammar:
                direction = _RANK_DIRECTION.match(text, end)
                # A bearing cannot consume just the modifier of a longer
                # nominal ("the north wing" or "the west coast recruits").
                if direction and (not adjunct or direction.end() >= adjunct.end()):
                    end = direction.end()
                    continue
            if not adjunct:
                break
            if seating and timed_seating:
                adjunct = _get_rank_phrase_before_time(text, adjunct, match_adjunct)
            if needs_placement and adjunct[0].split()[0] in ("for", "to", "without"):
                # A coordinated gerund can belong to this purpose phrase.
                return False
            if recipient and recipient.fullmatch(text, end, adjunct.end()):
                if policy not in _ATTACHMENT_POLICIES or not _RANK_TO_EXTENT.fullmatch(text, end, adjunct.end()):
                    has_transfer_recipient = True
            end = _get_rank_place_modifier_end(text, adjunct) if place_modifier else adjunct.end()
        coord = _RANK_COORDINATOR.match(text, end)
        if not coord:
            return not needs_placement and not has_transfer_recipient and bool(
                _RANK_CLAUSE_STOP.match(text, end) or _RANK_FINAL_SUBCLAUSE.match(text, end))

        # Try noun coordination first. In "and retired officers had arrived",
        # the officers are part of the subject and "had" remains unconsumed.
        verb = _RANK_COORDINATE_VERB.match(text, coord.end())
        noun = member.match(text, coord.end())
        if recipient and verb and verb[0].endswith("ing") and not (has_transfer_recipient and noun):
            # A second progressive can own a destination. After an already
            # attached recipient, a coordinated nominal can still name another.
            recipient = None
            has_transfer_recipient = False
        if noun and not (needs_placement and _RANK_TRANSFER_OF_GOODS.fullmatch(noun[0])):
            if needs_placement and end != object_end:
                return False
            end = noun.end()
            continue
        if not verb:
            return False
        recipient = None
        obj = verb_object.match(text, verb.end())
        seating = False
        place_modifier = False
        match_adjunct = phrase_adjunct.match
        if needs_placement:
            # A coordinated progressive with its own object supplies the
            # verbal reading. A second role noun left it open above.
            if not verb[0].endswith("ing") or not obj:
                return False
            needs_placement = False
        end = obj.end() if obj else verb.end()


def _has_sealed_rank_plural_object(text, end):
    plural = _RANK_PLURAL_OBJECT.match(text, end)
    if not plural:
        return False
    end = plural.end()
    while adjunct := _RANK_ADJUNCT.match(text, end):
        end = adjunct.end()
    return _RANK_OBJECT_END.match(text, end) is not None


def _has_rank_progressive_complement(text, end, policy, rank_start):
    if _RANK_PROGRESSIVE_COMPLEMENT.match(text, end):
        return True
    if policy == "rank_name":
        return _RANK_PLURAL_OBJECT_V1.match(text, end) is not None
    if policy == "progressive":
        return _has_sealed_rank_plural_object(text, end)
    return _has_grounded_rank_progressive(text, end, rank_start, policy)


def _get_sentence_starter(text, end):
    match = _NEXT_WORD.match(text, end)
    return match if match and match[1] in _SENTENCE_STARTERS else None


def _is_confident_tts_sentence_start(text, dot_index, end,
                                     accept_terminal_abbreviations, explicit_stop):
    """True when an ambiguous abbreviation reliably ends a TTS sentence (#2465).

    The explicit words in ``_TTS_AMBIGUOUS_ABBREVIATIONS`` always qualify before
    a capitalised word in ``_SENTENCE_STARTERS``. With
    ``accept_terminal_abbreviations`` the same opener rule applies to company
    suffixes (#2495) that follow a token, and to a clock mark only when a
    numeral precedes it. ``p.m.`` in ``5 p.m.`` is terminal, while an unclocked
    or lowercase inline ``p.m.`` gains no new TTS promotion. A suffix left at
    the start of a bounded continuation, or after an opening quote or bracket,
    is not promoted, nor is one before a name continuation (#2546). ``St. John``,
    ``No. 3``, ``Dr. Vale``, ``3.50`` and ``the U.S. Army`` all fail the word or
    opener test and keep the aligner's single-sentence read. A lowercase opener
    and every other abbreviation stay with the fallback bounded cut, which
    never exceeds the limit.
    """
    start = dot_index - 1
    while start >= 0 and (text[start].isalnum() or text[start] in ".-"):
        start -= 1
    word = text[start + 1:dot_index].strip(".").casefold()
    if word in _TTS_COMPANY_SUFFIXES and accept_terminal_abbreviations:
        if accept_terminal_abbreviations is True and explicit_stop:
            return _is_terminal_company_stop(text, start, end)
        starter = _get_sentence_starter(text, end)
        return starter is not None and _is_terminal_company_suffix(
            text, start, starter, accept_terminal_abbreviations)
    if word not in _TTS_AMBIGUOUS_ABBREVIATIONS:
        if not (accept_terminal_abbreviations and word in _TTS_TIME_ABBREVIATIONS
                and _follows_clock_value(text, start)):
            return False
    return _get_sentence_starter(text, end) is not None


# For a proper or counted subject after "And", look for a predicate on both
# sides. In "Vale Co. And May quietly accepted", the verb can belong to the
# whole company name. In "they hired Vale Co.", the name already has a role.
_COMPANY_FINITE = (rf"(?:{_RANK_FINITE_PAST}|(?:out|over|under|with)(?:{_RANK_IRREGULAR_PAST})\b"
                   r"|(?:is|are|was|were)\b)")
_COMPANY_NAME_WORD = r"[A-Z][^\W_]*(?:[-’'][^\W_]+)*"
_COMPANY_GOVERNOR = rf"\b{_COMPANY_FINITE}(?:\s+(?:at|by|for|from|on|to|with))?"
_COMPANY_AS_OBJECT = re.compile(rf"{_COMPANY_GOVERNOR}(?:\s+{_COMPANY_NAME_WORD})+\Z")
# After a determiner, a bare -ly ending can also be the subject ("the family
# formed ..."). Require an adjective stem for an -ly participle modifier.
_COMPANY_MODIFIER_ADVERB = rf"(?:{_RANK_ATTRIBUTE}ly|(?![a-z]+ly\b){_RANK_ADVERB})"
_COMPANY_MODIFIER_START = re.compile(
    rf"\b{_RANK_DETERMINER}(?:\s+{_COMPANY_MODIFIER_ADVERB}){{0,2}}\s+\Z", re.I)
_COMPANY_FRONTED_MODIFIER = re.compile(
    rf"(?:^|[,;:!?—–]|\b{_RANK_PREPOSITION}\b)\s*(?P<adverb>{_RANK_CLAUSE_ADVERB})\s+\Z", re.I)
_COMPANY_BEFORE_MODIFIER = re.compile(rf"{_COMPANY_GOVERNOR}\s+\Z")
_COMPANY_LABEL_OPEN = re.compile(rf"([^\w\s])\s*(?:{_COMPANY_NAME_WORD}\s+){{0,4}}\Z")
_COMPANY_LABEL_DETERMINER = re.compile(rf"\b{_RANK_DETERMINER}\s+\Z", re.I)
_COMPANY_AUX_STEM = (r"(?:has|have|had|am|is|are|was|were|do|does|did|will|would|can|could|"
                     r"shall|should|may|might|must)")
_COMPANY_AUXILIARY = rf"(?:{_COMPANY_AUX_STEM}|(?:{_COMPANY_AUX_STEM}|ca|wo|sha)n['’]t)\b"
_COMPANY_COMMON_SUBJECT = rf"(?:{_RANK_SPECIFIED_NOUN}|[a-z]+|I)"
_COMPANY_COMMON_CLAUSE = re.compile(
    rf"\s+{_COMPANY_COMMON_SUBJECT}\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?(?:{_COMPANY_FINITE}|{_COMPANY_AUX_STEM}\b)")
# A head followed by a past form and a prepositional phrase also admits
# a reduced relative ("employees hired by the city"). An auxiliary, direct
# object, or a predicate after the qualifier supplies independent evidence.
_COMPANY_COUNT_MODIFIER = rf"(?:{_RANK_ATTRIBUTE}|(?!{_RANK_PLURAL_NOUN}){_RANK_HEAD})"
_COMPANY_COUNTED_HEAD = rf"(?:{_COMPANY_COUNT_MODIFIER}\s+){{0,2}}{_RANK_PLURAL_NOUN}"
_COMPANY_PARTITIVE = (rf"(?:{_RANK_PLURAL_NOUN}|{_RANK_QUANTIFIED_PRONOUN})\s+of\s+"
                      rf"(?:{_RANK_DETERMINER}\s+)?{_COMPANY_COUNTED_HEAD}")
_COMPANY_NOUN_SUBJECT = rf"{_RANK_DETERMINER}\s+(?:{_RANK_HEAD}\s+)?{_RANK_HEAD}"
_COMPANY_PREPOSITION = rf"(?:{_RANK_PREPOSITION}|{_RANK_DATIVE_LINK})"
_COMPANY_OBLIQUE = rf"\s+{_COMPANY_PREPOSITION}\b"
_COMPANY_NOUN_WORD = rf"(?:{_RANK_HEAD}|{_COMPANY_NAME_WORD})"
_COMPANY_ADVERB = rf"(?:{_RANK_CLAUSE_ADVERB}\s+)?"
_COMPANY_AFTER_VERB = rf"(?:\s+{_RANK_CLAUSE_ADVERB})?"
_COMPANY_QUALIFIER = (rf"{_COMPANY_OBLIQUE}\s+(?:{_RANK_DETERMINER}\s+)?{_COMPANY_ADVERB}"
                      rf"(?:{_COMPANY_NOUN_WORD}\s+){{0,2}}(?!{_RANK_CLAUSE_ADVERB}\b){_COMPANY_NOUN_WORD}")
# In the head + past + PP construction, light, sound and motion verbs can
# predicate the subject directly ("lamps glimmered in the hall"). The PP
# alone cannot distinguish that from "lamps installed in the hall". A verb
# outside this list ("lamps winked in the hall") keeps the ambiguous reading
# and refuses the cut: telling it from a passive participle needs a verb
# lexicon, and a refusal only shortens the chunk.
_COMPANY_INTRANSITIVE_PAST = (r"(?:flickered|glimmered|glistened|glittered|glowed|shimmered|sparkled|"
                             r"chimed|chirped|creaked|sputtered|"
                             r"arrived|emerged|hesitated|laughed|lingered|shivered|trembled|vanished)")
_COMPANY_FINITE_ONLY = (rf"(?:{_COMPANY_AUXILIARY}|(?:out|over|under|with)?(?:{_RANK_DISTINCT_PAST})\b|"
                        rf"{_COMPANY_INTRANSITIVE_PAST}(?={_COMPANY_AFTER_VERB}(?!\s+by\b){_COMPANY_OBLIQUE}))")
# "Returned to the hangar" and "refused to sign" retain the active reading.
_COMPANY_MAIN_VERB = (rf"(?:{_COMPANY_FINITE_ONLY}|{_COMPANY_FINITE}"
                      rf"(?:(?!{_COMPANY_AFTER_VERB}{_COMPANY_OBLIQUE})|(?={_COMPANY_AFTER_VERB}\s+to\b)))")
# A second participle can still belong to the agent ("by the newly appointed
# harbor master"). Look for a finite form, an overt object or a clause end.
_COMPANY_RESUMED_VERB = (rf"(?:{_COMPANY_FINITE_ONLY}|{_COMPANY_FINITE}"
                         rf"(?={_RANK_CLAUSE_STOP.pattern}|\s+(?:{_RANK_SPECIFIER}|{_RANK_PERSONAL_OBJECT}|{_RANK_TIME_SPECIFIER})\b))")
_COMPANY_NOMINAL_PREDICATE = (
    rf"{_COMPANY_ADVERB}(?:{_COMPANY_MAIN_VERB}|{_COMPANY_FINITE}{_COMPANY_AFTER_VERB}"
    rf"(?:{_COMPANY_QUALIFIER}){{1,2}}\s+{_COMPANY_ADVERB}{_COMPANY_RESUMED_VERB})")
# In "the clerk's signed the appeal", the determiner starts the object
# of "signed". In "the clerk's signed appeal", the participle modifies it.
_COMPANY_CONTRACTED_PREDICATE = (
    rf"['’]s\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?(?:{_RANK_FINITE_PAST}|[a-z]+(?:en|ing)\b)"
    + _RANK_PROGRESSIVE_COMPLEMENT.pattern)
# For an unmodified subject an oblique can follow the finite verb directly
# ("the guard walked by the school"). Keep its established ambiguous reading.
_COMPANY_SIMPLE_SUBJECT = rf"(?:{_RANK_DETERMINER}\s+{_RANK_HEAD}|[a-z]+|I)"
_COMPANY_AGENT_HEAD = rf"(?:{_RANK_PERSON_HEAD}|[a-z]+(?:er|or)s?)\b"
# An agent noun can perform an action at a place or time. A following
# by-phrase still admits the passive reading ("workers hired by the city").
_COMPANY_AGENT_CLAUSE = (rf"(?:{_COMPANY_COUNT_MODIFIER}\s+){{0,2}}"
                         rf"{_COMPANY_AGENT_HEAD}\s+{_COMPANY_ADVERB}{_COMPANY_FINITE}"
                         rf"{_COMPANY_AFTER_VERB}(?!\s+by\b){_COMPANY_OBLIQUE}")
_COMPANY_ASIDE_CLAUSE = re.compile(
    rf"\s+(?:{_RANK_DETERMINER}\s+{_COMPANY_AGENT_CLAUSE}|"
    rf"{_COMPANY_SIMPLE_SUBJECT}\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?{_COMPANY_FINITE}{_COMPANY_OBLIQUE}|"
    rf"(?:{_COMPANY_PARTITIVE}|{_COMPANY_NOUN_SUBJECT}|{_COMPANY_COMMON_SUBJECT})"
    rf"(?:\s+{_COMPANY_NOMINAL_PREDICATE}|{_COMPANY_CONTRACTED_PREDICATE}))")
_COMPANY_PROPER_SUBJECT = rf"{_COMPANY_NAME_WORD}(?:\s+{_COMPANY_NAME_WORD}){{0,3}}"
_COMPANY_PROPER_PREDICATE = (rf"(?<!['’]s)\s+(?:{_RANK_CLAUSE_ADVERB}\s+{_COMPANY_FINITE}|"
                             rf"(?:{_RANK_CLAUSE_ADVERB}\s+)?{_COMPANY_AUXILIARY})")
_COMPANY_AND_SUBJECT = re.compile(
    rf"\s+(?:{_COMPANY_PROPER_SUBJECT}(?:{_COMPANY_PROPER_PREDICATE}|{_COMPANY_CONTRACTED_PREDICATE})|"
    rf"\d+\s+(?:{_COMPANY_AGENT_CLAUSE}|{_COMPANY_COUNTED_HEAD}\s+{_COMPANY_NOMINAL_PREDICATE}))")
_COMPANY_AND_ASIDE = re.compile(r"\s*(?:,[^,;.!?。！？…\n]+,|([—–])[^—–;.!?。！？…\n]+\1)")
# A comma after an interruption can resume a subject ("the directors,
# after lunch, finally approved"). A fronted prepositional phrase has no
# such subject ("at the meeting, after lunch, newly formed Alder Co.").
_COMPANY_ASIDE_OPEN = re.compile(r"(?P<delimiter>[,—–])[^,;:.!?。！？…—–\n]+\Z")
_COMPANY_CLAUSE_BREAK = re.compile(r"[,;:.!?。！？…—–\n]")
_COMPANY_CLAUSE_COORDINATOR = re.compile(r"(?:and|but|or)\b\s*", re.I)
_COMPANY_SUBJECT_START = re.compile(
    rf"\b(?:[A-Z]|(?i:and|but|or|{_RANK_SPECIFIER}|{_COMPANY_PREPOSITION}|he|she|we|they|you)\b|{_RANK_PLURAL_NOUN}|{_COMPANY_FINITE})")
# An introductory PP must finish its own noun phrase before the subject.
# "During the morning Mara voted" supplies two heads, "during early May"
# supplies one. A verb or another preposition cannot finish the first phrase.
_COMPANY_PERSONAL_SUBJECT = r"(?:(?i:he|she|we|they|you)|I)"
_COMPANY_SUBJECT_NOUN = rf"(?!{_COMPANY_FINITE}|{_COMPANY_PREPOSITION}\b){_RANK_HEAD}"
_COMPANY_SUBJECT_NOMINAL = (rf"(?:{_COMPANY_ADVERB}{_RANK_ATTRIBUTE}\s+){{0,2}}"
                            rf"(?:{_COMPANY_SUBJECT_NOUN}\s+){{0,2}}{_COMPANY_SUBJECT_NOUN}")
_COMPANY_FRONTED_PP = re.compile(
    rf"(?i:{_COMPANY_PREPOSITION})\s+(?:(?:{_RANK_DETERMINER}\s+)?"
    rf"(?:(?:{_COMPANY_SUBJECT_NOUN}|{_COMPANY_NAME_WORD})\s+){{1,3}}"
    rf"(?=(?i:{_RANK_SPECIFIER})\b|{_COMPANY_PERSONAL_SUBJECT}\b)|"
    rf"(?:{_RANK_DETERMINER}\s+{_COMPANY_SUBJECT_NOMINAL}|(?i:{_RANK_TIME_HEAD}|dawn|dusk|noon|midnight))\s+"
    rf"(?={_COMPANY_NAME_WORD}))")
_COMPANY_FRONTED_ADVERB = re.compile(rf"(?i:{_RANK_CLAUSE_ADVERB}|yesterday|today|tomorrow|earlier)\s+")
_COMPANY_SUBJECT_OWNER = rf"(?:['’]s|(?<=s)['’])\s+{_COMPANY_SUBJECT_NOMINAL}"
# One singular bare word before a preposition can be the first half of a
# complex preposition ("Thanks to", "Instead of", "Courtesy of"), so only a
# fuller noun phrase, a bare plural subject ("Officials from the bank"), or a
# possessive keeps its qualifier.
_COMPANY_BARE_WORD = rf"(?:(?!(?i:{_COMPANY_PREPOSITION})\b){_COMPANY_NAME_WORD}|{_RANK_PLURAL_NOUN})"
_COMPANY_PLURAL_SUBJECT = (
    rf"(?!(?i:{_COMPANY_PREPOSITION}|{_COMPANY_AUX_STEM}|{_RANK_DETERMINER}|"
    rf"{_RANK_NON_VERB_S}|thanks|plus|minus|indoors|outdoors|upstairs|downstairs|"
    rf"overseas|sometimes|nowadays)\b)(?i:{_RANK_PLURAL_HEAD})"
)
_COMPANY_INTERRUPTED_MEMBER = re.compile(
    rf"(?:(?:(?i:{_RANK_SPECIFIER})\s+{_COMPANY_SUBJECT_NOMINAL}|{_COMPANY_PERSONAL_SUBJECT}|"
    rf"{_COMPANY_PLURAL_SUBJECT}|"
    rf"(?!(?i:{_COMPANY_PREPOSITION})\b){_COMPANY_NAME_WORD}(?:\s+{_COMPANY_NAME_WORD}){{1,3}})"
    rf"(?:{_COMPANY_SUBJECT_OWNER})?|{_COMPANY_BARE_WORD}{_COMPANY_SUBJECT_OWNER})"
    rf"(?:{_COMPANY_QUALIFIER}){{0,2}}|{_COMPANY_BARE_WORD}")
# "Near the clerk, the trustee and the mayor" continues the object of the
# fronted preposition, even after an earlier adverb or clause ("Later, near …",
# "…, and near …") or a two-word complex preposition ("Right next to …",
# "In front of …"). Fronted time/event phrases ("In June, the chair and the
# secretary") are exempted unless the coordinated items are themselves times.
_COMPANY_LIST_NON_LEAD = rf"(?i:{_RANK_SPECIFIER}|{_COMPANY_PERSONAL_SUBJECT}|it)\b"
_COMPANY_LIST_WORD = (
    rf"(?!(?i:{_COMPANY_FINITE}|{_COMPANY_AUXILIARY}|(?!thanks\b){_RANK_PLURAL_HEAD}))"
)
_COMPANY_LIST_OPENING = re.compile(
    rf"\b(?:(?i:and|but|or|yet|so)\s+)?(?:{_COMPANY_FRONTED_ADVERB.pattern})?"
    rf"(?:(?i:{_COMPANY_PREPOSITION})\s+(?:(?:[a-z]+\s+)?(?i:{_COMPANY_PREPOSITION})\s+)?"
    rf"|(?!{_COMPANY_LIST_NON_LEAD}){_COMPANY_LIST_WORD}[^\W\d_]+\s+"
    rf"(?i:{_COMPANY_PREPOSITION})\s+(?:(?:[a-z]+\s+)?(?i:{_COMPANY_PREPOSITION})\s+)?"
    rf"|(?!{_COMPANY_LIST_NON_LEAD})[^\W\d_]+\s+{_COMPANY_LIST_WORD}[a-z]+\s+(?i:{_COMPANY_PREPOSITION})\s+)")
_COMPANY_MONTH = (r"(?:january|february|march|april|may|june|july|august|"
                  r"september|october|november|december)")
_COMPANY_TIME_HEAD = (rf"(?:{_RANK_EVENT_HEAD}|{_COMPANY_MONTH}|"
                      r"dawn|dusk|noon|midnight|breakfast|lunch|supper|vote|election|merger|trial|sale)")
_COMPANY_TIME_MEMBER = re.compile(
    rf"(?:(?:(?i:{_RANK_SPECIFIER})\s+)?(?:{_COMPANY_ADVERB}{_RANK_ATTRIBUTE}\s+){{0,2}}"
    rf"(?:(?i:early|late|mid|last|next|this|first|final)\s+)?)?"
    rf"(?i:{_COMPANY_TIME_HEAD})s?(?:{_COMPANY_QUALIFIER}){{0,2}}")
_COMPANY_SHARED_DETERMINER = re.compile(rf"(?i:{_RANK_DETERMINER})\s+")
_COMPANY_BARE_MEMBER = re.compile(_COMPANY_SUBJECT_NOMINAL)
_COMPANY_SUBJECT_JOIN = re.compile(r"\s+(?:and|or)\s+")
_COMPANY_BOTH = re.compile(r"^(?i:both)\s+")
# After "both … Co. And", an independent clause start (optional adverbials,
# comma/dash asides, or fronted PP/subordinate clause, followed by a nominative
# pronoun or expletive there/here/it/that/you with a verb or contraction) cannot
# be the second object. Nominal heads with relative clauses ("everything we
# owned") still can.
_COMPANY_CLAUSE_ADVERB = (
    rf"(?!(?:family|ally|belly|jelly|folly|lily|assembly|anomaly|monopoly|homily)\b)"
    rf"(?:{_RANK_CLAUSE_ADVERB}|so|yet|thus|hence|however|meanwhile|instead|besides|"
    r"nonetheless|nevertheless|furthermore|moreover|indeed|perhaps|maybe|"
    r"today|tonight|tomorrow|yesterday|earlier|beforehand|first|next|here|"
    r"indoors|outdoors|inside|outside|upstairs|downstairs|nearby|overseas|abroad|"
    r"(?:after|back|down|for|home|in|on|out|up|east|west|north|south|side)wards?|"
    r"(?:other|like)wise|elsewhere|nowhere|everywhere|"
    r"(?:there|here|where)(?:after|before|by|fore|in|of|on|to|upon|with))\b"
)
_COMPANY_PAIRED_SUBORDINATOR = (
    r"(?:when|while|if|unless|although|though|because|since|once|whereas|whenever|wherever|as)\b"
)
_COMPANY_PAIRED_ASIDE = (
    r"(?:,\s*(?:[^,;.!?。！？…\n]{1,80},\s*){0,2}"
    r"|\s*([—–])[^—–;.!?。！？…\n]{1,80}\1\s+)"
)
_COMPANY_PAIRED_PREAMBLE = (
    rf"(?:{_COMPANY_CLAUSE_ADVERB}(?:\s+{_COMPANY_CLAUSE_ADVERB})?"
    rf"(?:{_COMPANY_PAIRED_ASIDE}(?:{_COMPANY_CLAUSE_ADVERB}\s+){{0,2}}|\s+)"
    rf"|(?:{_COMPANY_CLAUSE_ADVERB}\s+)?(?:{_COMPANY_PREPOSITION}\b|{_COMPANY_PAIRED_SUBORDINATOR})"
    rf"(?:\s+[^,;.!?。！？…\n]{{1,80}})?,\s*(?:[^,;.!?。！？…\n]{{1,80}},\s*)?"
    rf"(?:{_COMPANY_CLAUSE_ADVERB}\s+){{0,2}})?"
)
_COMPANY_PAIRED_SUBJECT = (
    rf"(?:(?:I|he|she|we|they)\b"
    rf"|(?:there|here)(?:['’](?:s|d|ll|re|ve)\b|\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?"
    rf"(?:{_COMPANY_AUXILIARY}|{_COMPANY_FINITE}|(?!{_RANK_NON_VERB_S})[a-z]+(?<!s)s\b))"
    rf"|(?:it|that)(?:['’](?:s|d|ll)\b|\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?{_COMPANY_AUXILIARY})"
    rf"|you(?:['’](?:d|ll|re|ve)\b|\s+(?:{_RANK_CLAUSE_ADVERB}\s+)?(?:{_COMPANY_AUXILIARY}|{_COMPANY_FINITE})))"
)
_COMPANY_PAIRED_CLAUSE = re.compile(rf"\s+{_COMPANY_PAIRED_PREAMBLE}{_COMPANY_PAIRED_SUBJECT}")
# "Sold both [name] And [noun]" leaves an object slot open across the aside.
# In "both sold [name]" and "sold both sets to [name]" it does not.
_COMPANY_OBJECT_ATTRIBUTES = rf"(?:{_COMPANY_ADVERB}{_RANK_ATTRIBUTE}\s+){{0,2}}"
# A present-tense verb after a singular subject ("the trust owns") governs
# like a past form. After a plural head ("the clerks both", "my two sons both",
# "the twin sisters both") "both" floats.
_COMPANY_SINGULAR_DETERMINER = r"(?:a|an|the|my|your|his|her|its|our|their|this|that)"
_COMPANY_NON_SINGULAR_HEAD = (
    rf"(?:{_RANK_ATTRIBUTE}|{_RANK_QUANTIFIER}|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|other|twin)\b"
)
_COMPANY_PRESENT_GOVERNOR = (
    rf"(?:(?i:he|she|it|this|that)(?:\s+{_RANK_CLAUSE_ADVERB})?\s+(?!{_RANK_NON_VERB_S})[a-z]+(?<!s)s|"
    rf"(?i:{_COMPANY_SINGULAR_DETERMINER})\s+(?!{_COMPANY_NON_SINGULAR_HEAD})[a-z]+(?<!s)"
    rf"(?:\s+{_RANK_CLAUSE_ADVERB})?\s+(?P<present_verb>(?!{_RANK_NON_VERB_S})[a-z]+(?<!s)s))"
)
_COMPANY_ROLE_VERB_AMBIGUOUS = frozenset({"guard", "judge", "hire", "recruit"})
_COMPANY_PLURAL_ROLE_NOUN = re.compile(
    rf"(?:{_RANK_FRONTED_HOLDER}|{_RANK_KIN}s|(?:partner|director|manager|adviser|advisor|"
    r"founder|owner|auditor|official|executive|secretary|investor|creditor|heir|twin)s)",
    re.I,
)
_COMPANY_PAIRED_OBJECT = re.compile(
    rf"\b(?:(?!(?i:{_RANK_PERSONAL_OBJECT})\b)[A-Za-z]+\s+both\s+"
    rf"(?:(?i:{_RANK_DETERMINER})\s+{_COMPANY_OBJECT_ATTRIBUTES})?|"
    # Without an article, "both newly registered" can be the predicate of a
    # plural subject. Only consume the participle when a lexical verb governs it.
    rf"(?:(?!(?i:{_COMPANY_AUX_STEM})\b){_COMPANY_GOVERNOR}|{_COMPANY_PRESENT_GOVERNOR})"
    rf"\s+both\s+{_COMPANY_OBJECT_ATTRIBUTES})"
    rf"(?:{_COMPANY_NAME_WORD}\s+(?:of\s+(?:the\s+)?)?)*{_COMPANY_NAME_WORD}\Z")


def _has_paired_company_object(text, left, end):
    match = _COMPANY_PAIRED_OBJECT.search(text, left, end)
    if not match:
        return False
    verb = match.group("present_verb")
    if not verb:
        return True
    role = get_canonical_noun_head(verb, HUMAN_ROLE_NOUNS)
    if role and role not in _COMPANY_ROLE_VERB_AMBIGUOUS:
        return False
    if _COMPANY_PLURAL_ROLE_NOUN.fullmatch(verb) and verb[:-1].casefold() not in _COMPANY_ROLE_VERB_AMBIGUOUS:
        return False
    return True


def _has_interrupted_company_subject(text, left, close):
    """Read the subject before the paired delimiters from its clause onset."""
    opening = _COMPANY_ASIDE_OPEN.search(text, left, close)
    if not opening or opening["delimiter"] != text[close]:
        return False
    clause = left
    for boundary in _COMPANY_CLAUSE_BREAK.finditer(text, left, opening.start()):
        left = boundary.end()
        if boundary[0] != ",":
            clause = left
    end = opening.start()
    # Keep the original string so a partial word at the scan limit cannot
    # become a preposition (e.g. the last two letters of "grain").
    start = _COMPANY_SUBJECT_START.search(text, left, end)
    if not start:
        return False
    coordinator = _COMPANY_CLAUSE_COORDINATOR.match(text, start.start(), end)
    onset = coordinator.end() if coordinator else start.start()
    adverb = _COMPANY_FRONTED_ADVERB.match(text, onset, end)
    if adverb:
        onset = adverb.end()
    preamble = _COMPANY_FRONTED_PP.match(text, onset, end)
    if preamble:
        onset = preamble.end()
    subject = text[onset:end].strip()
    members = _COMPANY_SUBJECT_JOIN.split(subject)
    if len(members) > 1:
        members[0] = _COMPANY_BOTH.sub("", members[0], count=1)
    if not _COMPANY_INTERRUPTED_MEMBER.fullmatch(members[0]):
        return False
    shared = _COMPANY_SHARED_DETERMINER.match(members[0])
    if not all(_COMPANY_INTERRUPTED_MEMBER.fullmatch(member)
               or (shared and _COMPANY_BARE_MEMBER.fullmatch(member)) for member in members[1:]):
        return False
    if left == clause or (len(members) == 1 and not coordinator):
        return True
    # Earlier comma segments can open a list that this subject completes.
    # Walk backwards in place so a preposition phrase anywhere before the list
    # is caught while a word cut at the scan limit cannot become a preposition.
    pos = clause
    segments = []
    for raw in text[clause:left - 1].split(","):
        seg_start = pos + len(raw) - len(raw.lstrip())
        seg_end = pos + len(raw.rstrip())
        segments.append((seg_start, seg_end))
        pos += len(raw) + 1
    time_list = all(_COMPANY_TIME_MEMBER.fullmatch(member) for member in members)
    for seg_start, seg_end in reversed(segments):
        if seg_start >= seg_end:
            break
        opening_pp = _COMPANY_LIST_OPENING.match(text, seg_start, seg_end)
        if opening_pp:
            first_member = text[opening_pp.end():seg_end].strip()
            if _COMPANY_INTERRUPTED_MEMBER.fullmatch(first_member):
                if not time_list and _COMPANY_TIME_MEMBER.fullmatch(first_member):
                    return True
                return False
        segment = text[seg_start:seg_end]
        if not _COMPANY_INTERRUPTED_MEMBER.fullmatch(segment):
            break
        time_list = time_list and bool(_COMPANY_TIME_MEMBER.fullmatch(segment))
    return True


def _is_company_opening_mark(char):
    return char in ("'", '"') or unicodedata.category(char) in ("Ps", "Pi")


def _is_terminal_company_stop(text, start, end):
    """A question mark in a closed label can belong to an inline modifier."""
    if text[end - 1] not in CLOSERS:
        return True
    limit = end + 256
    following = _NEXT_WORD.match(text, end, limit)
    if not following or not following[1].islower():
        return True
    left = max(0, start - 256)
    label = _COMPANY_LABEL_OPEN.search(text, left, start + 1)
    if not label or not _is_company_opening_mark(label[1]):
        return True
    # "the ‘Co.?’ labels had arrived" still needs the noun after the
    # label. Without the article, "labels had arrived" can stand alone.
    return (_COMPANY_LABEL_DETERMINER.search(text, left, label.start()) is None
            and _COMPANY_COMMON_CLAUSE.match(text, end, limit) is not None)


def _is_terminal_company_suffix(text, start, starter, policy):
    """Recognize a suffix following a name and preceding a new TTS sentence."""
    while start >= 0 and text[start].isspace():
        start -= 1
    if start < 0:
        return False
    if policy == TTS_UNGUARDED_COMPANY_SUFFIXES:
        return True
    if _is_company_opening_mark(text[start]):
        return False
    if starter[1] != "And":
        return True
    end = starter.end()
    limit = end + 256
    left = max(0, start - 256)
    # Anything after "And" other than a clause opener can complete the pair.
    paired = _has_paired_company_object(text, left, start + 1)
    aside = _COMPANY_AND_ASIDE.match(text, end, limit)
    if aside:
        # The aside can modify either coordinated object. Look for the
        # subject and its predicate after the matching delimiter.
        end = aside.end()
        if _COMPANY_PAIRED_CLAUSE.match(text, end, limit):
            return True
        if not paired and _COMPANY_ASIDE_CLAUSE.match(text, end, limit):
            return True
    else:
        next_word = _NEXT_WORD.match(text, end)
        if _COMPANY_PAIRED_CLAUSE.match(text, end, limit) or (
                not paired and next_word and next_word[1].islower()):
            return True
    # In "sold both newly registered Vale Co." the participle would pass for
    # the governor below, but "And Partners" can still complete the pair.
    if paired or not _COMPANY_AND_SUBJECT.match(text, end, limit):
        return False
    governor = _COMPANY_AS_OBJECT.search(text, left, start + 1)
    if not governor:
        return False
    # In "the newly formed Vale Co." the participle belongs to the name.
    # Only an earlier governor ("bought the newly formed ...") makes it an object.
    modifier = _COMPANY_MODIFIER_START.search(text, left, governor.start())
    if modifier:
        return _COMPANY_BEFORE_MODIFIER.search(text, left, modifier.start()) is not None
    fronted = _COMPANY_FRONTED_MODIFIER.search(text, left, governor.start())
    if not fronted or _COMPANY_BEFORE_MODIFIER.search(text, left, fronted.start("adverb")):
        return True
    if text[fronted.start()] in ",—–":
        return _has_interrupted_company_subject(text, left, fronted.start())
    return False


def _follows_clock_value(text, start):
    """True when only whitespace separates a clock mark from a numeral."""
    index = start
    while index >= 0 and text[index].isspace():
        index -= 1
    return index >= 0 and text[index].isdigit()


def _is_terminal_acronym(text, dot_index, end):
    """True when a dotted acronym (U.S., U.K.) ends its sentence (#1872).

    Only capital dotted acronyms of two or more letters qualify; single
    initials ("J. Smith"), lowercase forms ("e.g.") and listed
    abbreviations ("Dr. Who") never end a sentence here.
    """
    start = dot_index - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    if not re.fullmatch(r"(?:[A-Z]\.){2,}", text[start + 1:dot_index + 1]):
        return False
    return _get_sentence_starter(text, end) is not None


RANK_NAME_POLICIES = ("rank_name", "progressive", "grounded", "conferred", "recipient", "goal", *_ATTACHMENT_POLICIES)


def is_rank_name_join(text, dot_index, ranks, rank_boundary_policy="event_phrase"):
    return _is_abbreviation(text, dot_index, ranks, rank_boundary_policy)


def _is_abbreviation(text, dot_index, additional_abbreviations, rank_boundary_policy):
    start = dot_index - 1
    while start >= 0 and (text[start].isalnum() or text[start] in ".-"):
        start -= 1
    raw = text[start + 1:dot_index].strip(".")
    word = raw.lower()
    if not word:
        return False
    if word in _ABBREVIATIONS:
        return True
    if word in additional_abbreviations:
        if rank_boundary_policy is not None:
            if dot_index + 1 < len(text) and text[dot_index + 1] in "!?":
                return False
            starter = _get_sentence_starter(text, dot_index + 1)
            if starter:
                # A compound surname such as He-Chen is not a starter.
                adjacent = starter.end()
                separate = adjacent == len(text) or text[adjacent].isspace()
                contraction = (rank_boundary_policy != "legacy" and starter[1] in _RANK_PRONOUNS
                               and _RANK_PRONOUN_CONTRACTION.match(text, adjacent))
                name_rule = rank_boundary_policy in RANK_NAME_POLICIES
                clause_rule = name_rule or rank_boundary_policy in ("clause", "clause_v1")
                if clause_rule and starter[1] in _RANK_PRONOUNS:
                    if rank_boundary_policy == "clause_v1":
                        separate = _RANK_PREDICATE_V1.match(text, adjacent) is not None
                    else:
                        predicate = _RANK_PREDICATE.match(text, adjacent)
                        separate = predicate is not None
                        is_clause = _RANK_IS_CONTRACTION.match(text, adjacent)
                        if name_rule:
                            if separate and predicate[0].split()[-1] == "as":
                                separate = False
                            if is_clause and is_clause[0].endswith("ing"):
                                is_clause = _has_rank_progressive_complement(
                                    text, is_clause.end(), rank_boundary_policy, start + 1)
                        contraction = contraction or is_clause
                if separate or contraction:
                    complement = _RANK_COMPLEMENTS["appointment" if clause_rule
                                                   else rank_boundary_policy]
                    clause_start = text.rfind(".", 0, start + 1) + 1
                    if (complement.search(text, clause_start, start + 1)
                            or (name_rule
                                and _PLURAL_RANK_APPOINTMENT.search(text, clause_start, start + 1))):
                        return False
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", raw):
        return True
    if len(raw) == 1 and raw.isalpha() and raw.isupper():
        return True
    return False


# The upstream Qwen3-ForcedAligner processor (qwen-asr 0.0.6,
# Qwen3ForceAlignProcessor.clean_token) keeps ONLY letters (L*), numbers (N*)
# and the ASCII apostrophe, so "one’s" (curly) reaches us as "ones" while
# "one's" (ASCII) stays "one's" (#1844). The script text and the EPUB text
# may use different apostrophe styles, so apostrophes of every kind are
# left out of BOTH the expected stream and the token key: letters and
# digits must still match exactly, only "it's" vs "its" become equal.
# The underscore is a word character to the regex but not a letter or
# number to the aligner ("Dark_Knight" reaches us as "DarkKnight"), so it
# is left out the same way.
_AA2_WORDS_RE = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_STREAM_DROPPED = str.maketrans("", "", "'_")


def get_stream_chars(word):
    """A normalized word as it appears in the aligner stream."""
    return word.translate(_STREAM_DROPPED)


def count_units(text):
    """Count AA2 word tokens, roughly matching an aligner's tokens.

    Delete U+00AD/U+2060 first (#2316). They are not spoken, and the word
    regex would otherwise count "won<SHY>derful" as two words, inflating the
    window plan that uses this count.
    """
    folded = unicodedata.normalize(
        "NFKC", remove_silent_word_characters(text or "")).casefold()
    folded = folded.replace("’", "'").replace("‘", "'")
    return len(_AA2_WORDS_RE.findall(folded))


def _is_hangul_l(code):
    return (0x1100 <= code <= 0x115F) or (0xA960 <= code <= 0xA97F)


def _is_hangul_v(code):
    return (0x1161 <= code <= 0x11A7) or (0xD7B0 <= code <= 0xD7C6)


def _is_hangul_t(code):
    return (0x11A8 <= code <= 0x11FF) or (0xD7FB <= code <= 0xD7FF)


def _normalized_clusters(text):
    """Original (start, end) clusters that NFKC must compose together.

    Boundaries are decided on NFKD decomposition scalars (UAX #15):
    a compatibility decomposition can introduce a non-starter or a
    Hangul Jamo that canonically composes across original scalars
    (e.g. halfwidth voiced marks, compatibility Hangul Jamo), even
    when the raw original scalar looked like a starter. Merging is
    conservative — only non-starter-led and Hangul L/V/LV-T boundaries
    fuse — so ordinary text stays in minimal clusters while the
    concatenation of cluster NFKCs equals whole-text NFKC.
    """
    text = text or ""
    length = len(text)
    if not length:
        return []
    decompositions = [unicodedata.normalize("NFKD", char) for char in text]
    clusters = []
    index = 0
    while index < length:
        stop = index + 1
        while stop < length:
            first = decompositions[stop][0] if decompositions[stop] else text[stop]
            code = ord(first)
            if unicodedata.combining(first) or unicodedata.category(first).startswith("M"):
                stop += 1
                continue
            prev_decomp = decompositions[stop - 1]
            prev_last = prev_decomp[-1] if prev_decomp else text[stop - 1]
            prev_code = ord(prev_last)
            if _is_hangul_v(code) and _is_hangul_l(prev_code):
                stop += 1
                continue
            if _is_hangul_t(code) and (
                    _is_hangul_v(prev_code)
                    or (0xAC00 <= prev_code <= 0xD7A3 and (prev_code - 0xAC00) % 28 == 0)):
                stop += 1
                continue
            break
        clusters.append((index, stop))
        index = stop
    return clusters


def _get_normalized_stream_detailed(text):
    """Canonical AA2 stream plus original (start, end) per char.

    One canonical rule shared by stream and token key: keep the
    full folded text (including ignored punctuation/marks) with
    per-char original provenance, then retain exactly the spans of
    the AA2 word regex in folded coordinates and project them back
    to original indices. Punctuation, whitespace and combining
    marks therefore break word adjacency in folded coordinates
    (they are real string positions), while NFKC compositions,
    casefold expansions, Hangul and Japanese provenance survive.
    """
    folded_chars = []
    starts = []
    ends = []
    for start, stop in _normalized_clusters(text or ""):
        folded = unicodedata.normalize("NFKC", text[start:stop])
        folded = folded.casefold().replace("’", "'").replace("‘", "'")
        for char in folded:
            folded_chars.append(char)
            starts.append(start)
            ends.append(stop)
    folded = "".join(folded_chars)
    out_chars, out_starts, out_ends = [], [], []
    for match in _AA2_WORDS_RE.finditer(folded):
        for pos in range(match.start(), match.end()):
            if not get_stream_chars(folded[pos]):
                continue
            out_chars.append(folded[pos])
            out_starts.append(starts[pos])
            out_ends.append(ends[pos])
    return "".join(out_chars), out_starts, out_ends


def get_normalized_stream(text):
    """Build a letters/digits/apostrophe stream plus original indices.

    Mirrors the upstream forced-aligner processor's keep rule (letters,
    numbers, apostrophe) over NFKC + casefolded text, matching
    AA2's get_normalized_words vocabulary via epub_readaloud. Indices
    refer to the original text (start of the composing cluster), so
    casefold expansions (ß->ss) and contractions (combining marks,
    Hangul jamo) map back without going out of bounds.
    """
    normalized, starts, _ends = _get_normalized_stream_detailed(text or "")
    return normalized, starts


def get_token_key(token_text):
    """Normalize an aligner token the same way as expected text."""
    if not isinstance(token_text, str):
        return ""
    folded = unicodedata.normalize("NFKC", token_text)
    folded = folded.casefold().replace("’", "'").replace("‘", "'")
    return get_stream_chars("".join(_AA2_WORDS_RE.findall(folded)))


def _map_tokens_internal(text, tokens):
    normalized, starts, ends = _get_normalized_stream_detailed(text)
    spans = []
    unmatched = []
    cursor = 0
    for token in tokens:
        key = get_token_key(token.get("text") if isinstance(token, dict) else "")
        if not key:
            unmatched.append(token)
            continue
        position = normalized.find(key, cursor)
        if position < 0:
            unmatched.append(token)
            continue
        start = starts[position]
        end = ends[position + len(key) - 1]
        spans.append((token, start, end))
        cursor = position + len(key)
    return spans, unmatched, normalized


def map_tokens_to_text(text, tokens):
    """Locate aligner tokens inside ``text`` in normalized space.

    Returns (spans, unmatched): spans are (token, start_char, end_char)
    where the offsets refer to the original ``text``. Matching is
    monotonic forwards only; callers must still require full coverage
    (see :func:`require_exact_coverage`), because this locator alone
    would let a repeated word match an earlier occurrence.
    """
    spans, unmatched, _normalized = _map_tokens_internal(text, tokens)
    return spans, unmatched


def require_exact_coverage(text, tokens):
    """Require aligner tokens to correspond exactly to ``text``.

    Exact means: no unmatched tokens, and the matched characters cover
    the whole normalized text stream. Partial coverage or fabricated
    extra tokens fail closed. Returns the matched spans.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Alignment text is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("Alignment text exceeds its size limit.")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("Alignment returned no tokens.")
    if len(tokens) > MAX_TOKENS_PER_SLICE:
        raise ValueError("Alignment returned too many tokens.")

    spans, unmatched, normalized = _map_tokens_internal(text, tokens)
    if unmatched:
        raise ValueError(
            "Alignment tokens do not correspond to the spoken text: "
            "%d unmatched token(s), first: %r"
            % (len(unmatched), unmatched[0].get("text") if isinstance(unmatched[0], dict) else unmatched[0]))
    matched = sum(len(get_token_key(token.get("text"))) for token, _s, _e in spans)
    if matched != len(normalized):
        raise ValueError(
            "Alignment covers %d of %d normalized characters; "
            "refusing to treat a partial result as aligned."
            % (matched, len(normalized)))
    # Normalized cursor search already enforces order (echoed tokens are
    # unmatched). Original ranges may legitimately overlap only when
    # consecutive tokens split one expanding original cluster (fi/ss):
    # reject a move backwards to an earlier cluster start, allow
    # sharing the same start.
    previous_start = 0
    for _token, start, _end in spans:
        if start < previous_start:
            raise ValueError("Alignment token order does not follow the text.")
        previous_start = start
    return spans


def get_absolute_token_time(start_frame, sample_rate, relative_time):
    """Add a frame offset to a reported decimal time, rounding only once.

    Model timestamps are decimal seconds (80 ms bins). Intermediate
    binary multiplication/addition can put a touching boundary one ulp
    past the next frame cursor. Exact rational addition preserves those
    reported times without clamping or relaxing the overlap check.
    """
    return float(Fraction(start_frame, sample_rate) + Fraction(str(relative_time)))


def get_validated_aligner_tokens(tokens, duration_sec, *, enforce_slice_limit=True):
    """Validate aligner tokens against bounds. Never repaired.

    The shared core rules are: finite positive duration, non-empty
    bounded token list, every token positive/monotonic/non-overlapping
    and within ``duration_sec``. With ``enforce_slice_limit`` (the
    default) ``duration_sec`` must also be a single real inference
    slice within MAX_ALIGN_SECONDS. Whole-row validation passes
    ``enforce_slice_limit=False``: a row assembled from bounded
    sequential slices may legitimately exceed 180 seconds, and must
    not be misclassified as one inference call. Per-slice callers keep
    the default and stay capped.
    """
    if (not isinstance(duration_sec, (int, float))
            or isinstance(duration_sec, bool)
            or not math.isfinite(duration_sec)
            or duration_sec <= 0):
        raise ValueError("Alignment slice duration is invalid.")
    if enforce_slice_limit:
        require_slice_within_limit(duration_sec)
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("Alignment returned no tokens.")
    if len(tokens) > MAX_TOKENS_PER_SLICE:
        raise ValueError("Alignment returned too many tokens.")

    validated = []
    previous_end = 0.0
    previous_start = 0.0
    seen = set()
    for position, token in enumerate(tokens):
        if not isinstance(token, dict):
            raise ValueError("Alignment token %d is malformed." % position)
        label = token.get("text")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Alignment token %d has no text." % position)
        start, end = token.get("start_time"), token.get("end_time")
        if (any(type(v) not in (int, float) or isinstance(v, bool)
                for v in (start, end))
                or not math.isfinite(start) or not math.isfinite(end)):
            raise ValueError("Alignment token %d has invalid times." % position)
        start, end = float(start), float(end)
        # start == end is accepted as a point in time, never stretched:
        # qwen-asr 0.0.6 reports [t, t] for real, audible words in about a
        # third of clips (QwenLM/Qwen3-ASR#197, open; worse for Japanese
        # and Korean), and refusing them failed whole books. Sentence clips
        # still take their bounds from real token times and refuse when
        # they have no duration (derive_fragment_times and the read-aloud
        # sentence path).
        if not 0.0 <= start <= end <= duration_sec + _TIME_TOLERANCE_SECONDS:
            raise ValueError(
                "Alignment token %d is reversed or out of bounds." % position)
        if position and start < previous_start:
            raise ValueError("Alignment tokens are not monotonic; refusing to repair them.")
        if position and start < previous_end:
            raise ValueError("Alignment tokens overlap; refusing to repair them.")
        # Saturation means two words reported over the same real span: a
        # failed instrument. Several zero-length points at one instant
        # (#197, and #55 for Chinese characters) are the known defect above.
        key = (start, end)
        if end > start:
            if key in seen:
                raise ValueError("Alignment timestamps saturate; refusing to treat them as measured.")
            seen.add(key)
        previous_start, previous_end = start, end
        validated.append({"text": label, "start_time": start, "end_time": end})
    return validated


def require_slice_within_limit(duration_sec):
    if (not isinstance(duration_sec, (int, float))
            or isinstance(duration_sec, bool)
            or not math.isfinite(duration_sec)
            or duration_sec > MAX_ALIGN_SECONDS):
        raise ValueError(
            "Alignment slice of %r seconds exceeds the %d-second aligner limit."
            % (duration_sec, MAX_ALIGN_SECONDS))


def derive_fragment_times(fragments, spans):
    """Attach (start, end) times to fragments from matched token spans.

    Each fragment needs at least one token; fragments with no token
    (e.g. punctuation-only) raise instead of borrowing a neighbour's
    time. Returned clips are monotonic because tokens are validated
    monotonic; a violation anywhere raises.
    """
    if not fragments:
        raise ValueError("No fragments to time.")
    times = []
    previous_end = 0.0
    span_index = 0
    span_count = len(spans)
    for start, end in fragments:
        while span_index < span_count and spans[span_index][2] <= start:
            span_index += 1
        inside = []
        probe = span_index
        while probe < span_count and spans[probe][1] < end:
            if spans[probe][2] > start:
                inside.append(spans[probe])
            probe += 1
        if not inside:
            raise ValueError(
                "Fragment (%d, %d) has no aligned tokens; refusing to invent timing."
                % (start, end))
        mark = min(t["start_time"] for t, _s, _e in inside)
        stop = max(t["end_time"] for t, _s, _e in inside)
        if stop <= mark:
            raise ValueError("Aligned fragment has no positive duration.")
        if mark < previous_end - _TIME_TOLERANCE_SECONDS:
            raise ValueError("Aligned fragment times go backwards; refusing to repair them.")
        times.append((mark, stop))
        previous_end = stop
    return times


def _partition_long_sentence(text, sentence, rate):
    """Split one over-limit sentence at whitespace word boundaries.

    Returns contiguous {start, end, words} pieces covering the original
    sentence exactly once. Pieces aim at DEFAULT_WINDOW_TARGET_SECONDS
    of estimated narration; a single word needing more than
    MAX_ALIGN_SECONDS is refused (it cannot be partitioned further).
    """
    start, end = sentence["start"], sentence["end"]
    matches = list(re.finditer(r"\S+", text[start:end]))
    if not matches:
        raise ValueError(
            "One sentence needs more than the %d-second aligner limit "
            "and has no word boundary to partition at; split the "
            "editor row first." % MAX_ALIGN_SECONDS)
    unit_prefix = [0]
    for match in matches:
        unit_prefix.append(unit_prefix[-1] + count_units(match.group()))
    pieces = []
    piece_start = start
    index = 0
    while index < len(matches):
        stop = index
        while stop < len(matches):
            if stop > index and unit_prefix[stop] > unit_prefix[index] \
                    and unit_prefix[stop + 1] > unit_prefix[stop] \
                    and (unit_prefix[stop + 1] - unit_prefix[index]) * rate \
                    > DEFAULT_WINDOW_TARGET_SECONDS:
                break
            stop += 1
        if stop == index:
            stop = index + 1
        if stop < len(matches):
            piece_end = start + matches[stop].start()
        else:
            piece_end = end
        piece_words = unit_prefix[stop] - unit_prefix[index]
        if piece_words * rate > MAX_ALIGN_SECONDS:
            raise ValueError(
                "One sentence needs %.1fs of narration, more than the "
                "%d-second aligner limit; split the editor row first."
                % (piece_words * rate, MAX_ALIGN_SECONDS))
        pieces.append({"start": piece_start, "end": piece_end,
                       "words": piece_words})
        index = stop
        piece_start = piece_end
    return pieces


def get_aligner_windows(row_duration_sec, sentences, text=None):
    """Plan alignment windows for one editor row.

    ``sentences`` are {start, end, words} char ranges covering the row
    text exactly once (see cover_ranges). Word-rate estimation only
    *schedules* windows; produced clips must come from actual aligner
    tokens verified by require_exact_coverage. Every window's audio
    stays within MAX_ALIGN_SECONDS; the final window of a short row is
    the whole row.

    A single sentence is never refused merely for exceeding the
    20-second target: up to the 180-second cap it gets its own window.
    A sentence needing more than the cap is partitioned at word
    boundaries when ``text`` is supplied (final sentence envelopes are
    derived by the exporter from validated tokens and PCM frames;
    derive_fragment_times is the seconds-domain reference helper);
    without text the old explicit refusal is kept.

    ``first_sentence``/``last_sentence`` index the *expanded* sentence
    list after any partition (identical to the input list when no
    partition was needed).
    """
    if (not isinstance(row_duration_sec, (int, float))
            or isinstance(row_duration_sec, bool)
            or not math.isfinite(row_duration_sec)
            or row_duration_sec <= 0):
        raise ValueError("Row duration is invalid.")
    if not isinstance(sentences, list) or not sentences:
        raise ValueError("No sentences to align.")
    for sentence in sentences:
        if (not isinstance(sentence, dict)
                or type(sentence.get("start")) is not int
                or type(sentence.get("end")) is not int
                or type(sentence.get("words")) is not int
                or sentence["start"] < 0
                or sentence["end"] <= sentence["start"]
                or sentence["words"] < 0):
            raise ValueError("Alignment sentence is malformed.")

    # Punctuation-only sentences carry no alignable words: fold
    # their char ranges into the adjacent spoken sentence so every
    # character is covered exactly once without planning a
    # zero-length window or an empty-token sentence clip. An
    # all-punctuation row still refuses (no alignable words).
    from bisect import bisect_left
    sentences = [dict(s) for s in sentences]
    spoken = [i for i, s in enumerate(sentences) if s["words"] > 0]
    if not spoken:
        raise ValueError("Row text has no alignable words.")
    for i, sentence in enumerate(sentences):
        if sentence["words"] > 0:
            continue
        spoken_position = bisect_left(spoken, i)
        target = spoken[spoken_position - 1] if spoken_position else spoken[0]
        if target < i:
            sentences[target]["end"] = max(sentences[target]["end"], sentence["end"])
        else:
            sentences[target]["start"] = min(sentences[target]["start"], sentence["start"])
    sentences = [s for s in sentences if s["words"] > 0]
    total_words = sum(s["words"] for s in sentences)
    if total_words <= 0:
        raise ValueError("Row text has no alignable words.")
    rate = float(row_duration_sec) / float(total_words)

    expanded = []
    for sentence in sentences:
        if sentence["words"] * rate > MAX_ALIGN_SECONDS:
            if not isinstance(text, str) or not text:
                raise ValueError(
                    "One sentence needs %.1fs of narration, more than the "
                    "%d-second aligner limit; split the editor row first."
                    % (sentence["words"] * rate, MAX_ALIGN_SECONDS))
            expanded.extend(_partition_long_sentence(text, sentence, rate))
        else:
            expanded.append(sentence)
    sentences = expanded
    total_words = sum(s["words"] for s in sentences)
    prefix_words = [0]
    for sentence in sentences:
        prefix_words.append(prefix_words[-1] + sentence["words"])

    windows = []
    index = 0
    while index < len(sentences):
        if (total_words - prefix_words[index]) * rate <= DEFAULT_WINDOW_TARGET_SECONDS \
                and windows == []:
            stop = len(sentences)
        else:
            stop = index
            words = 0
            while stop < len(sentences):
                if words and (words + sentences[stop]["words"]) * rate > DEFAULT_WINDOW_TARGET_SECONDS:
                    break
                words += sentences[stop]["words"]
                stop += 1
            if stop == index:
                stop = index + 1
        if not windows:
            start = 0.0
            est_start = 0.0
        else:
            est_start = prefix_words[index] * rate
            start = est_start
        est_end = prefix_words[stop] * rate
        if est_end - est_start > MAX_ALIGN_SECONDS:
            raise ValueError(
                "One sentence needs %.1fs of narration, more than the "
                "%d-second aligner limit; split the editor row first."
                % (est_end - est_start, MAX_ALIGN_SECONDS))
        window_end = min(float(row_duration_sec), est_end + WINDOW_TAIL_SECONDS)
        # Round an estimated endpoint inward if floating addition
        # makes its duration exceed the strict per-call cap.
        # Actual PCM slices and model timestamps remain unchanged.
        window_end = min(window_end, start + MAX_ALIGN_SECONDS)
        if window_end - start > MAX_ALIGN_SECONDS:
            window_end = math.nextafter(window_end, start)
        windows.append({
            "start_sec": start,
            "end_sec": window_end,
            "char_start": sentences[index]["start"],
            "char_end": sentences[stop - 1]["end"],
            "first_sentence": index,
            "last_sentence": stop,
        })
        if len(windows) > 10000:
            raise ValueError("Alignment window planning did not converge.")
        index = stop
    return windows


def validate_sequential_windows(text, planned_windows, windows, merged_tokens,
                                *, sample_rate, total_frames, row_duration_sec):
    """Independently validate worker-reported sequential windows.

    The parent never trusts worker-declared success: this re-derives
    every bound from the immutable row PCM geometry (``total_frames`` /
    ``sample_rate``) and the planned text scopes, re-runs the strict
    token + exact-coverage guards per window and on the merged row,
    and requires the worker's merged tokens to equal the offset
    concatenation of its own windows. Returns validated row tokens.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("Alignment sample rate is invalid.")
    if type(total_frames) is not int or total_frames <= 0:
        raise ValueError("Alignment row frame count is invalid.")
    if not isinstance(planned_windows, list) or not planned_windows:
        raise ValueError("Alignment window plan is malformed.")
    if not isinstance(windows, list) or len(windows) != len(planned_windows):
        raise ValueError(
            "Alignment worker reported %r windows for %d planned windows."
            % (len(windows) if isinstance(windows, list) else None,
               len(planned_windows)))
    if len(windows) > 10000:
        raise ValueError("Alignment worker reported too many windows.")
    if not isinstance(merged_tokens, list) or not merged_tokens:
        raise ValueError("Alignment worker returned no merged tokens.")

    frame_seconds = 1.0 / float(sample_rate)
    max_slice_frames = int(round(MAX_ALIGN_SECONDS * sample_rate))
    rebuilt = []
    previous_cursor_sec = 0.0
    total_calls = 0
    for position, (plan, window) in enumerate(zip(planned_windows, windows)):
        if not isinstance(window, dict):
            raise ValueError("Alignment window %d is malformed." % position)
        if window.get("char_start") != plan["char_start"] \
                or window.get("char_end") != plan["char_end"]:
            raise ValueError(
                "Alignment window %d text scope does not match the plan." % position)
        start_frame, end_frame = window.get("start_frame"), window.get("end_frame")
        if type(start_frame) is not int or type(end_frame) is not int \
                or not 0 <= start_frame < end_frame <= total_frames:
            raise ValueError("Alignment window %d frame bounds are invalid." % position)
        if end_frame - start_frame > max_slice_frames + 1:
            raise ValueError("Alignment window %d exceeds the aligner limit." % position)
        offset = start_frame / float(sample_rate)
        slice_duration = (end_frame - start_frame) / float(sample_rate)
        for key, expected in (("offset_sec", offset),
                              ("slice_duration_sec", slice_duration)):
            value = window.get(key)
            if (type(value) not in (int, float) or isinstance(value, bool)
                    or not math.isfinite(value)
                    or abs(float(value) - expected) > 1e-6):
                raise ValueError("Alignment window %d %s is inconsistent." % (position, key))
        calls = window.get("calls")
        if type(calls) is not int or not 1 <= calls <= MAX_SEQUENTIAL_CALLS_PER_WINDOW:
            raise ValueError("Alignment window %d call count is out of bounds." % position)
        total_calls += calls
        if position == 0 and start_frame != 0:
            raise ValueError("Alignment windows do not start at the row start.")
        if position and abs(offset - previous_cursor_sec) > 2 * frame_seconds + 0.002:
            raise ValueError(
                "Alignment window %d does not start at the measured "
                "previous-end cursor." % position)
        piece = text[plan["char_start"]:plan["char_end"]]
        validated = get_validated_aligner_tokens(window.get("tokens"), slice_duration)
        require_exact_coverage(piece, validated)
        for token in validated:
            rebuilt.append({
                "text": token["text"],
                "start_time": get_absolute_token_time(start_frame, sample_rate, token["start_time"]),
                "end_time": get_absolute_token_time(start_frame, sample_rate, token["end_time"]),
            })
        previous_cursor_sec = rebuilt[-1]["end_time"]
    if total_calls > len(planned_windows) * MAX_SEQUENTIAL_CALLS_PER_WINDOW:
        raise ValueError("Alignment worker exceeded its sequential call bound.")
    if len(rebuilt) != len(merged_tokens):
        raise ValueError("Alignment merged tokens do not match its windows.")
    for mine, theirs in zip(rebuilt, merged_tokens):
        if not isinstance(theirs, dict) or theirs.get("text") != mine["text"] \
                or type(theirs.get("start_time")) not in (int, float) \
                or type(theirs.get("end_time")) not in (int, float) \
                or not math.isfinite(theirs["start_time"]) \
                or not math.isfinite(theirs["end_time"]) \
                or abs(float(theirs["start_time"]) - mine["start_time"]) > 1e-6 \
                or abs(float(theirs["end_time"]) - mine["end_time"]) > 1e-6:
            raise ValueError("Alignment merged tokens do not match its windows.")
    row_tokens = get_validated_aligner_tokens(
        rebuilt, row_duration_sec, enforce_slice_limit=False)
    require_exact_coverage(text, row_tokens)
    return row_tokens
