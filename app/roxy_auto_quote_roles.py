"""Automatic quote-role classification: speech, title, term, or sign."""

import re
from typing import NamedTuple
from english_noun_heads import (
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile
from qwen_align import (
    CLOSERS as _SENTENCE_CLOSERS,
    DOTTED_TITLE_PREFIXES,
    TERMINATORS as _SENTENCE_TERMINATORS,
    split_sentences,
)
from review_script import normalize_text
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    ADJACENT_AUTO_QUOTE_ROLES,
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    NAME_TITLE_PREFIXES,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    READER_EVENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _AUTO_ADJACENT_POLICIES,
    _AUTO_ARTICLE,
    _AUTO_AUXILIARY,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_PREPS,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_DETERMINER,
    _AUTO_FINITE_PREDICATE,
    _AUTO_FINITE_VERB,
    _AUTO_GROUNDED_LEAD,
    _AUTO_GROUNDED_TAIL,
    _AUTO_HOST_POLICIES,
    _AUTO_LEAD_WINDOW,
    _AUTO_LOCATION_PREP,
    _AUTO_MATRIX_REPORT_POLICIES,
    _AUTO_MODIFIER,
    _AUTO_NP_WORD,
    _AUTO_ORDERED_POLICIES,
    _AUTO_ORIGIN_PREDICATE,
    _AUTO_PLACEMENT_PREP,
    _AUTO_QUALIFIER_POLICIES,
    _AUTO_READER_EVENT_POLICIES,
    _AUTO_REPORTED_LEAD,
    _AUTO_REPORT_DET,
    _AUTO_REPORT_SUBJECT_POLICIES,
    _AUTO_SCOPED_POLICIES,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SENTENCE_REACH,
    _AUTO_SPEECH_TAIL,
    _AUTO_SPEECH_VERB,
    _AUTO_TAG_VERB,
    _AUTO_TEXT_PART_WORDS,
    _AUTO_TIMED_QUALIFIER_POLICIES,
    _AUTO_WRITTEN_MEDIA_WORDS,
    _AUTO_WRITTEN_VERB_WORDS,
    _AUTO_WRITTEN_VETO,
    _CLAUSE_SUBJECT,
    _DURATION,
    _EPISTEMIC_UNCERTAINTY_ADVERB_RE,
    _HISTORY_PAST_VERB,
    _HISTORY_SUBJECT,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _IRREGULAR_HUMAN_PLURALS,
    _LEXICAL_LABEL,
    _LEXICAL_LABEL_CONTEXT,
    _LOCAL_OBJECT_ANCHOR_NOUNS,
    _NON_LIVE_MODIFIERS,
    _NUMBER_WORDS,
    _PERSONAL_PRONOUN_SUBJECT,
    _POSSESSIVE,
    _PRINTED_LABEL,
    _PROPER_NAME_SUBJECT,
    _QUOTED_CLAUSE_END,
    _REPORTING_SUBJECT,
    _REPORTING_VERBS,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _TAG_ABBREVIATIONS,
    _TAG_DOTTED_TITLE,
    _TAG_OTHER_TITLE,
    _UNASSERTED,
)
from roxy_quote_marks import _contains_paired_quote
from roxy_alias_identity import _TAG_WORD
from roxy_speaker_phrases import (
    _is_plural_human_form,
    _is_valid_proper_name_words,
    _matches_noun_set,
)
from roxy_quote_source_evidence import _is_positive_mixed_sibling_speaker

_DIALOGUE_QUOTE_PREFIX = lazy_compile(
    rf"\b{_REPORTING_VERBS}\b(?:\s+[\w’'-]+ly)?"
    rf"(?:\s+(?:the\s+)?{_LEXICAL_LABEL})?\s*(?:[,;:]\s*)?$", re.IGNORECASE)
_WRITTEN_MIMIC_PLURAL_NOUN = (
    r"(?:posters|signs|banners|headlines|placards|notices|"
    r"billboards|signboards|noticeboards|chalkboards|blackboards|whiteboards|"
    r"bulletin\s+boards|marquees|"
    r"leaflets|flyers|fliers|pamphlets|handbills|captions|labels|tags|plaques|"
    r"memos|bulletins|circulars|announcements|proclamations|edicts|decrees|"
    r"letters|notes|postcards|telegrams|scrolls|menus|brochures|catalogs|catalogues|"
    r"manuals|books|newspapers|magazines|journals|diaries|entries|"
    r"records|files|documents|reports|charts|maps|diagrams|"
    r"screens|displays|walls|cards|tickets|badges|stickers|articles|"
    r"inscriptions|engravings|murals|tombstones|gravestones|headstones|monuments|tablets|"
    r"(?:front|title|cover|book|printed|torn|yellowed)\s+pages)"
)
_WRITTEN_MIMIC_SINGULAR_NOUN = (
    r"(?:poster|sign|banner|headline|placard|notice|"
    r"billboard|signboard|noticeboard|chalkboard|blackboard|whiteboard|"
    r"bulletin\s+board|marquee|"
    r"leaflet|flyer|flier|pamphlet|handbill|caption|label|tag|plaque|"
    r"memo|bulletin|circular|announcement|proclamation|edict|decree|"
    r"letter|note|postcard|telegram|scroll|menu|brochure|catalog|catalogue|"
    r"manual|book|newspaper|magazine|journal|diary|entry|"
    r"record|file|document|report|chart|map|diagram|"
    r"(?:front|title|cover)\s+page|screen|display|"
    r"wall|card|ticket|badge|sticker|article|"
    r"inscription|engraving|mural|tombstone|gravestone|headstone|monument|tablet)"
)
_WRITTEN_MIMIC_DET = (
    r"(?i:the|a|an|this|that|these|those|each|every|its|their|our|one|another|"
    r"several|many|some|all|both|few|numerous|countless|various|other)"
)
_WRITTEN_MIMIC_ADJ = (
    r"(?:old|new|fresh|faded|fading|torn|weathered|peeling|yellowed|"
    r"crinkled|crumpled|folded|sealed|unopened|framed|laminated|glossy|"
    r"crisp|neat|bold|bright|dark|dim|dusty|dirty|clean|wet|damp|dry|"
    r"worn|ragged|tattered|stained|scratched|cracked|broken|"
    r"neon|glowing|flashing|blinking|lit|illuminated|hanging|"
    r"painted|printed|handwritten|typed|engraved|carved|etched|stenciled|"
    r"stamped|embossed|chalked|scrawled|"
    r"wooden|wood|brass|metal|iron|steel|tin|copper|gold|golden|silver|"
    r"stone|marble|granite|glass|paper|parchment|cardboard|plastic|"
    r"cloth|canvas|fabric|silk|linen|leather|brick|concrete|"
    r"large|small|big|little|tiny|huge|giant|enormous|massive|"
    r"tall|short|wide|narrow|long|broad|thin|thick|heavy|flat|square|round|"
    r"red|blue|green|yellow|white|black|gray|grey|brown|orange|purple|pink|"
    r"crimson|scarlet|pale|"
    r"front|back|title|cover|street|road|highway|wall|door|gate|window|"
    r"shop|store|storefront|hall|hallway|lobby|station|subway|platform|"
    r"alley|corner|fence|yard|warning|caution|danger|wanted|missing|"
    r"campaign|election|concert|theater|theatre|circus|advertising|promotional|"
    r"official|public|local|city|town|village|market|railway|airport|"
    r"hospital|museum|library|office|hotel|inn|tavern|pub|bar|cafe|restaurant)"
    r"\s+"
)
_WRITTEN_MIMIC_ABBREV_GUARD = (
    r"(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})"
    r"(?<!\b[A-Z][a-z]{3})(?<!\b[A-Z][a-z]{4})(?<!\b[A-Z][a-z]{5})"
)
# A line break, read from the first space of its run: each break of a long run would
# read the rest of the run again (#3926). The callers ask only if there is a match.
_SPACES_WITH_BREAK = r"(?<!\s)[^\S\n]*\n"
_WRITTEN_MIMIC_SENT_BOUNDARY = (
    rf"(?:^|(?:[!?]|{_SPACES_WITH_BREAK})\s*|{_WRITTEN_MIMIC_ABBREV_GUARD}\.\s+)"
)
_WRITTEN_MIMIC_CLAUSE_BOUNDARY = rf"(?:^|[.!?;,:]|{_SPACES_WITH_BREAK})\s*"
_WRITTEN_PREP_PHRASE = (
    r"(?:\s+(?:along|on|by|in|at|over|near|above|across|around|outside|inside|beside|behind|beneath|under|from|of|for)"
    r"(?:\s+[a-z’'-]+){1,4})?"
)
_MIMICRY_VERB_PHRASE = (
    r"(?:\s+[\w’'-]+ly)?"
    r"\s+(?i:repeated|echoed|mimicked)(?:\s+[\w’'-]+ly)?"
    r"(?:\s+(?i:(?:the\s+)?(?:words?|term|phrase)))?\s*(?:[,;:]\s*)?$"
)
_MIMICRY_PRONOUN_PREFIX = lazy_compile(rf"\b{_PERSONAL_PRONOUN_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_MIMICRY_NAMED_PREFIX = lazy_compile(
    rf"{_WRITTEN_MIMIC_CLAUSE_BOUNDARY}(?!The\b|Each\b|Every\b|This\b|That\b|These\b|Those\b|His\b|Her\b|Their\b|Its\b|My\b|Our\b|Your\b|A\b|An\b)"
    rf"{_PROPER_NAME_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_WRITTEN_MIMIC_PREFIX = lazy_compile(
    rf"(?:"
    rf"{_WRITTEN_MIMIC_SENT_BOUNDARY}"
    rf"(?:(?i:{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"(?i:{_WRITTEN_MIMIC_ADJ})(?:{_WRITTEN_MIMIC_ADJ})?{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"[;,:]\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}{_WRITTEN_MIMIC_PLURAL_NOUN}|"
    rf"{_WRITTEN_MIMIC_CLAUSE_BOUNDARY}"
    rf"(?:(?i:each|every)\s+page|"
    rf"{_WRITTEN_MIMIC_DET}\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}"
    rf"(?:{_WRITTEN_MIMIC_PLURAL_NOUN}|{_WRITTEN_MIMIC_SINGULAR_NOUN}))"
    rf")\b{_WRITTEN_PREP_PHRASE}{_MIMICRY_VERB_PHRASE}",
)
_ACTIVE_CALLED_QUOTE_PREFIX = lazy_compile(
    rf"\b(?:{_PERSONAL_PRONOUN_SUBJECT}|{_PROPER_NAME_SUBJECT})"
    r"(?:\s+[\w’'-]+ly)?\s+called\s*(?:[,;:]\s*)?$")
_CALLED_QUOTE_PREFIX = lazy_compile(r"\bcalled\s*(?:[,;:]\s*)?$", re.IGNORECASE)
_DIALOGUE_QUOTE_SUFFIX = lazy_compile(
    rf"^\s*(?:[,;:]\s*)?(?:{_REPORTING_SUBJECT}\s+"
    rf"(?:[\w’'-]+ly\s+)?(?i:{_REPORTING_VERBS})\b|"
    rf"(?i:{_REPORTING_VERBS})\s+{_REPORTING_SUBJECT}\b)")
_LEXICAL_RELATION_CONTEXT = lazy_compile(
    r"(?:\b(?:known|classified)\s+as|\breferred\s+to\s+as|"
    r"\b(?:rated|ranked)(?:\s+as)?|"
    r"\b(?:called|named)|\bmeans)"
    r"(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_TITLE_CONTEXT = lazy_compile(
    r"\b(?:renamed|(?:is|was)\s+titled)(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_USAGE_CONTEXT = lazy_compile(
    r"(?:\b(?:his|her|their)|\b(?:use|uses|using))"
    r"\s*$", re.IGNORECASE)
_LEXICAL_QUOTE_SUFFIX = lazy_compile(
    r"^[ \t]+(?:magic|skill|spell|ability|technique|concept)\b")
_TRAILING_QUOTE_PUNCT = lazy_compile(r"(?<![.!?…。！？,;:，、\s])[.!?…。！？,;:，、\s]+$")
_INTERNAL_SPEECH_BREAK = lazy_compile(r"[;!?！？…]\s+\S|\b[a-z]{2,}\.\s+\S+\s+\S")


def _has_internal_clause_break(quoted_text):
    stripped = _TRAILING_QUOTE_PUNCT.sub("", quoted_text)
    return bool(_INTERNAL_SPEECH_BREAK.search(stripped))


def _get_quote_role(prefix, quoted_text, suffix, *, title_context=True, allow_ambiguous=False):
    """Return a role only when grammar strongly identifies a lexical quote."""
    if allow_ambiguous and _has_internal_clause_break(quoted_text):
        prefix = _BLANK_LINE.split(prefix)[-1]
    if (_DIALOGUE_QUOTE_PREFIX.search(prefix) or
            (allow_ambiguous and _MIMICRY_PRONOUN_PREFIX.search(prefix)) or
            _ACTIVE_CALLED_QUOTE_PREFIX.search(prefix) or
            (_CALLED_QUOTE_PREFIX.search(prefix) and
             _QUOTED_CLAUSE_END.search(quoted_text)) or
            _DIALOGUE_QUOTE_SUFFIX.search(suffix)):
        return None
    if allow_ambiguous and _WRITTEN_MIMIC_PREFIX.search(prefix):
        return "LEXICAL_QUOTE"
    if allow_ambiguous and _MIMICRY_NAMED_PREFIX.search(prefix) and re.search(r"[!?！？]", quoted_text):
        return "AMBIGUOUS"
    if (_LEXICAL_RELATION_CONTEXT.search(prefix) or (title_context and _LEXICAL_TITLE_CONTEXT.search(prefix)) or
            _LEXICAL_LABEL_CONTEXT.search(prefix)):
        return "LEXICAL_QUOTE"
    if _LEXICAL_USAGE_CONTEXT.search(prefix):
        if not allow_ambiguous or not _has_internal_clause_break(quoted_text):
            return "LEXICAL_QUOTE"
        return "AMBIGUOUS"
    if (not _QUOTED_CLAUSE_END.search(quoted_text) and
            _LEXICAL_QUOTE_SUFFIX.search(suffix)):
        return "LEXICAL_QUOTE"
    return None


def classify_lexical_quote_regions(source_text, quote_analysis, *, title_context=True):
    """Classify only strongly signalled quoted reference terms as narration."""
    regions = []
    # An opener without a closer is read once, to the end of its line. Each opener after it on that line has none either (#3926).
    quoted = [match for match in re.finditer(r'["“「『]([^"”」』\n]+)(["”」』])?', source_text) if match[2]]
    waiting = {}  # the words of a quote -> its places not yet passed, the first one last
    for match in reversed(quoted):
        waiting.setdefault(normalize_text(match.group(1)), []).append(match)
    quote_cursor = 0
    for region in quote_analysis.get("regions", []):
        updated = dict(region)
        if region.get("type") == "SPOKEN":
            target = normalize_text(region.get("text") or "")
            places = waiting.get(target, [])
            while places and places[-1].start() < quote_cursor:
                places.pop()
            if places:
                match = places.pop()
                prefix = source_text[max(0, match.start() - 100):match.start()]
                suffix = source_text[match.end():match.end() + 100]
                quote_role = _get_quote_role(prefix, match.group(1), suffix, title_context=title_context)
                if quote_role:
                    updated["type"] = "NARRATOR"
                    updated["quote_role"] = quote_role
                quote_cursor = match.end()
        regions.append(updated)
    return {**quote_analysis, "regions": regions, "lexical_title_context": title_context}
_AUTO_LABEL_RELATION = lazy_compile(r"\b(?:marked|labelled|labeled|(?:the|a|an) (?:label|inscription|motto))\s+$", re.I)
_AUTO_WRITTEN_SUFFIX = lazy_compile(
    r"^\s+(?:was|is|had been)\s+(?:printed|painted|engraved|inscribed|written)\b", re.I)
_AUTO_REFERENCE_LEAD = lazy_compile(r"\b(?:about|under|beside|beneath|on)\s+$", re.I)
ATTACHED_AUTO_QUOTE_ROLES = "attached_v1"
GOVERNING_AUTO_QUOTE_ROLES = "governing_v1"
CLAUSE_AUTO_QUOTE_ROLES = "clause_v1"
READING_AUTO_QUOTE_ROLES = "reading_v1"
_AUTO_READING_POLICIES = (*_AUTO_BOUND_POLICIES, READING_AUTO_QUOTE_ROLES)
_AUTO_CLAUSE_POLICIES = (*_AUTO_READING_POLICIES, CLAUSE_AUTO_QUOTE_ROLES)


def is_attached_auto_quote_policy(policy):
    return policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES, ATTACHED_AUTO_QUOTE_ROLES)
_AUTO_DISPLAY_DETERMINER = r"(?:the|an?|this|that|my|your|his|her|our|their|[\w’'-]+[’']s)"
_AUTO_DISPLAY_SUBJECT = (
    rf"{_AUTO_DISPLAY_DETERMINER}\s+"
    r"(?:(?!(?:beside|on|in|at|near|under|behind|by|of|with|the|an?)\b)[\w’'-]+\s+){0,4}"
    r"(?P<head>[^\W\d_]+)"
    r"(?:\s+(?:on|at|in|by|near|beside|above|under)\s+(?:the|an?)\s+"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+)?")
_AUTO_DISPLAY_VERB = r"(?:reads?|bore|display(?:ed|s)|show(?:ed|s)|listed)"
_AUTO_DISPLAY_LEAD = lazy_compile(
    rf"(?:^|[.!?;,:])\s*{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}\s*(?:[:,=]\s*)?$", re.I)
_AUTO_DISPLAY_TAIL = lazy_compile(
    rf"^\s*(?:,\s*)?{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}(?=\s*[.!?;]|\s*$)", re.I)
_AUTO_NOUN_HEAD = lazy_compile(r"^[ \t]+(?:[a-z]|[A-Z]{2,}\b)")
_AUTO_TERM_PREDICATE = lazy_compile(r"^\s+(?:was|is|means|meant|needed|needs)\b", re.I)
_AUTO_ADVERBS = rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}"
_AUTO_NOMINAL = rf"(?:{_AUTO_NP_WORD}\s+){{0,3}}?{_AUTO_NP_WORD}"
# A following personal subject can start its own clause ("of polished brass
# she read"). Consume the head and lower-case common words in its attachment.
_AUTO_COMMON_WORD = rf"(?!(?i:he|she|they|we|you|i|it|who|which|that)\b){_AUTO_NP_WORD}"
_AUTO_WRITTEN_DOCUMENT = (
    r"(?:letter|missive|epistle|dispatch|document|memo|diary|journal|manuscript|inventory)"
)
_AUTO_RECIPIENT_PRONOUN = r"(?:me|him|her|us|them|you)"
_AUTO_PROPER_NAME_WORD = r"(?-i:[A-Z][a-zà-öø-ÿ]*(?:[’'-][A-Z])?[a-zà-öø-ÿ]+)"
_AUTO_PROPER_HONORIFIC = rf"(?:{_TAG_DOTTED_TITLE}|{_TAG_OTHER_TITLE})"
_AUTO_HONORIFIC_NAME = rf"{_AUTO_PROPER_HONORIFIC}\s+{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD})?"
_AUTO_PROPER_RECIPIENT = (
    rf"(?:{_AUTO_PROPER_HONORIFIC}\s+)?{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD}){{0,2}}"
)
_AUTO_GROUNDED_SUBJECT = (
    rf"(?:(?:and|then|so)\s+)?(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_HONORIFIC_NAME})"
)
_AUTO_DETERMINED_NP = rf"{_AUTO_DISPLAY_DETERMINER}\s+(?:{_AUTO_COMMON_WORD}\s+){{0,1}}{_AUTO_COMMON_WORD}"
_AUTO_DOC_SUBJECT_PREFIX = (
    rf"(?:{_AUTO_DISPLAY_DETERMINER}|{_AUTO_PROPER_RECIPIENT}[’']s)"
)
_AUTO_DOC_PREP_PHRASE = (
    rf"(?:(?:from|to)\s+(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT})|"
    rf"of\s+(?:{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT}))"
)
_AUTO_DOC_MODIFIER = rf"(?![\w’'-]+(?:ing|ed)\b){_AUTO_COMMON_WORD}"
_AUTO_READ_DOC_NOUN = rf"(?:{_AUTO_WRITTEN_DOCUMENT}|decree|note|scroll|paper|message)"
_AUTO_READ_LEAD = lazy_compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+(?:{_AUTO_DOC_MODIFIER}\s+)?{_AUTO_READ_DOC_NOUN})\s+"
    rf"reads?(?:,?\s+(?:as\s+follows|thus))?",
    re.I,
)
_AUTO_READ_IN_DOC_LEAD = lazy_compile(
    rf"(?:(?:(?:and|then|so)\s+)?(?:this|that)\s+(?:is|was)\s+what\s+"
    rf"(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_PROPER_RECIPIENT})|{_AUTO_GROUNDED_SUBJECT})\s+"
    rf"read\s+in\s+{_AUTO_DOC_SUBJECT_PREFIX}\s+{_AUTO_WRITTEN_DOCUMENT}",
    re.I,
)
_AUTO_WROTE_LEAD = lazy_compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+[\w’'-]+,\s*[^.!?;:\n]{{1,40}},)\s+"
    rf"wrote\s+(?:to\s+)?(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_PROPER_RECIPIENT})",
    re.I,
)
_AUTO_LETTER_DOC_LEAD = lazy_compile(
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+"
    rf"(?:{_AUTO_DOC_MODIFIER}\s+){{0,1}}{_AUTO_WRITTEN_DOCUMENT}"
    rf"(?:\s+{_AUTO_DOC_PREP_PHRASE})?"
    rf"(?:\s+(?:ran\s+thus|stated|began|(?:is|was)\s+(?:this|as\s+follows))|"
    rf"\s+[^.!?;:,\n]{{1,40}},\s*and\s+(?:is|was)(?:,\s*word\s+for\s+word,)?\s+as\s+follows)",
    re.I,
)


def _get_last_auto_sentence(prefix):
    stripped = prefix.rstrip()
    if not stripped.endswith(":"):
        return ""
    return " ".join(_BLANK_LINE.split(stripped)[-1][:-1].split())


def _is_auto_letter_lead(prefix):
    sentence = _get_last_auto_sentence(prefix)
    if not sentence:
        return False
    return bool(
        _AUTO_READ_LEAD.fullmatch(sentence)
        or _AUTO_READ_IN_DOC_LEAD.fullmatch(sentence)
        or _AUTO_WROTE_LEAD.fullmatch(sentence)
        or _AUTO_LETTER_DOC_LEAD.fullmatch(sentence)
    )


def _get_auto_location_pattern(nominal, prepositions):
    return (rf"(?i:{prepositions})\s+(?:(?i:the|an?|his|her|their|our)\s+{nominal}|"
            r"(?i:above|below|outside|inside|upstairs|downstairs|behind|within))")


_AUTO_LOCATION = _get_auto_location_pattern(_AUTO_NOMINAL, _AUTO_LOCATION_PREP)
_AUTO_COMMON_NOMINAL = rf"{_AUTO_COMMON_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_COMMON_WORD}){{0,3}}?"
_AUTO_QUALIFIED_LOCATION = (rf"(?:(?i:right|just|directly|immediately)\s+)?"
                            rf"{_get_auto_location_pattern(_AUTO_COMMON_NOMINAL, _AUTO_PLACEMENT_PREP)}")
_AUTO_OF_PHRASE = rf"(?i:of)\s+(?:(?i:the|an?)\s+)?{_AUTO_COMMON_NOMINAL}"
_AUTO_SUBJECT_ATTACHMENT = rf"(?:\s+{_AUTO_OF_PHRASE})?(?:\s+{_AUTO_QUALIFIED_LOCATION})?"


def _compile_auto_display_clauses(attachment):
    clause = (
        rf"{_AUTO_DISPLAY_DETERMINER}\s+(?P<noun>{_AUTO_NOMINAL})"
        rf"{attachment}{_AUTO_ADVERBS}"
        rf"(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?\s+(?P<verb>{_AUTO_DISPLAY_VERB})")
    return (lazy_compile(rf"(?:^|[.!?;,:])\s*{clause}\s*(?:[:,=]\s*)?$", re.I),
            lazy_compile(rf"^\s*(?:,\s*)?{clause}(?=\s*[.!?;]|\s*$)", re.I))


_AUTO_DISPLAY_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_DISPLAY_LEAD, _AUTO_DISPLAY_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(rf"(?:\s+{_AUTO_LOCATION})?"),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(_AUTO_SUBJECT_ATTACHMENT),
}
_AUTO_TERM_SUBJECT = lazy_compile(rf"\b(?:{_LEXICAL_LABEL}|phrase|expression|name|slogan|sentence)\s+$", re.I)
_AUTO_AUDIBLE_PREDICATE = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)
_AUTO_BOUND_AUDIBLE_PREDICATE = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in|around|round|along|"
    r"down|up|from|beyond|outside|inside|over|under|by|near|beside|past|off|into|to|against|between)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)

_AUTO_VOCAL_SOURCES = frozenset({
    "mouth", "lips", "throat", "voice", "voices", "loudspeaker", "intercom", "radio", "recording",
})


def _get_auto_origin_role(match, policy):
    # Resolve the source NP itself. Words beyond its first preposition may
    # describe a different referent ("the notice beside her mouth").
    words = match["source"].split()
    head = words[-1].casefold()
    if (head in _AUTO_VOCAL_SOURCES
            or (policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES)
                and _matches_noun_set(head, _AUTO_VOCAL_SOURCES))
            or head in _IRREGULAR_HUMAN_PLURALS or _matches_noun_set(head, _HUMAN_ROLE_NOUNS)
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False)):
        return "SPOKEN"
    if head in _INANIMATE_WRITTEN_SOURCE_NOUNS:
        return "NARRATOR"
    return None


def _is_auto_written_quote(prefix, suffix, has_next, policy):
    lead, tail = _AUTO_DISPLAY_CLAUSES[policy]
    display = lead.search(prefix)
    if not display and not (has_next and lead.fullmatch(suffix.strip())):
        display = tail.match(suffix)
    if display:
        head = display["head"] if policy == GROUNDED_AUTO_QUOTE_ROLES else display["noun"].split()[-1]
        head = head.casefold()
        return (head in _INANIMATE_WRITTEN_SOURCE_NOUNS
                or (policy == GOVERNING_AUTO_QUOTE_ROLES and display["verb"].casefold().startswith("display")
                    and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))
    return False


def _is_auto_reporting_subject(match, *, attached):
    if name := match.groupdict().get("proper_name"):
        return _is_valid_proper_name_words(name.split())
    subject = match["subject"] or match["inverted"]
    words = subject.split()
    return ((attached and words[-1].casefold() in {"voice", "voices"}
             and not _NON_LIVE_MODIFIERS.intersection(w.casefold() for w in words[:-1]))
            or words[0].casefold() in {"who", "you", "we"}
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False))


_AUTO_ARTICLE_CLAUSE_SUFFIX = lazy_compile(r"^[ \t]+(?:which|that|being)\b", re.I)
_AUTO_SPEECH_STRUCTURE_BODY = lazy_compile(
    r"[!?！？]\s+\S"
    r"|,\s*(?:my\s+(?:love|dear|friend|darling)|sir|madam|ma[’']am|miss)\b",
    re.I,
)
_AUTO_TITLE_MINOR_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "by", "for", "and", "or", "but", "nor", "with", "from",
})


def _has_auto_speech_structure(body):
    if not _AUTO_SPEECH_STRUCTURE_BODY.search(body):
        return False
    # Title-case song/show titles ("Oh! Calcutta!", "Yes, Sir",
    # "Yes! We Have No Bananas") have no lowercase content words.
    return any(
        word[0].islower() and word not in _AUTO_TITLE_MINOR_WORDS
        for word in re.findall(r"(?<!\w)['’]n['’](?!\w)|[^\W\d_]+(?:['’][^\W\d_]+)*", body)
    )


def _get_grounded_auto_quote_role(prefix, body, suffix, has_next, policy, *, suffix_truncated=False,
                                  earlier_reading=False, quoted_lead=None):
    """Return a role only for a governing tag, a display, or a lexical use."""
    # A quotative particle supplies the speech tag even without punctuation.
    if policy is True:
        tail = suffix.lstrip()
        # Keep example leads within the same sentence as the time or condition.
        if tail.startswith(("と言う時", "と言うとき", "と言う場合", "と言ったら")):
            if re.search(r"(?:たとえば|例えば|仮に)[^。！？.!?\r\n]*$", prefix):
                return "AMBIGUOUS"
        # Preserve sentence punctuation and explicit voice reports even
        # where the particle could introduce a name or comparison.
        # In the older spellings, と云うと and と言うのです report
        # what someone said rather than introducing a name.
        elif (tail.startswith(("という", "といった", "として", "とする", "とせ", "とでも",
                               "と呼ばれ", "とよばれ", "と名付け", "と名づけ", "となづけ",
                               "と称し", "と称す", "と称さ", "と名乗", "と言った名前"))
              or re.match(r"と(?:言う|云う|いふ|云ふ)(?!と|の(?:だ|です))[\w、]", tail)
              # っていう names like という; っていうんだ and っていうのです report speech.
              or re.match(r"っていう(?!ん|と|の(?:だ|です))[\w、]", tail)
              # After って, look for a noun followed by a particle or
              # copula. A verb such as 言った or 叫んだ still reports speech.
              or re.match(r"って(?:いう)?(?:[おご]?[一-鿿々ァ-ヶー]+(?=[をはがにへでのもとだ。、]|$)|"
                          r"[ぁ-ん]+(?<![ただ])[をはが])", tail)
              or re.match(r"라고\s*(?:불(?:리|렸)|하는\s+[가-힣])", tail)):
            if (body.rstrip()[-1:] not in _SENTENCE_END
                    and not re.match(r"(?:と(?:いう|言う|云う|いふ|云ふ)|って(?:いう)?)声(?:です|だ|が|を|は|に|で|[。、]|$)", tail)):
                return "AMBIGUOUS"
        if tail.startswith(("と", "って", "라고")) or re.match(r"[^\S\r\n\u2028\u2029]*고(?=\s|$)", suffix):
            return "SPOKEN"
    attached = policy != GROUNDED_AUTO_QUOTE_ROLES
    clause_policy = policy in _AUTO_CLAUSE_POLICIES
    starts_sentence = policy in _AUTO_ADJACENT_POLICIES and body.rstrip()[-1:] in _SENTENCE_END and suffix.lstrip()[:1].isupper()
    if starts_sentence:
        lead = _AUTO_REPORTING_CLAUSES[policy][0].search(prefix)
        if lead and _is_auto_reporting_subject(lead, attached=True):
            return "SPOKEN"
    if (_PRINTED_LABEL.search(prefix.rstrip().removesuffix(",")) or _AUTO_WRITTEN_SUFFIX.match(suffix)
            or (not clause_policy and _is_auto_written_quote(prefix, suffix, has_next, policy))
            or _AUTO_LABEL_RELATION.search(prefix)
            or (_LEXICAL_LABEL_CONTEXT.search(prefix) and _AUTO_TERM_PREDICATE.match(suffix))):
        return "NARRATOR"
    reading = (_get_auto_reading_role(prefix, suffix, has_next, policy, body=body, starts_sentence=starts_sentence,
                                      suffix_truncated=suffix_truncated)
               if clause_policy else None)
    if (policy in _AUTO_READING_POLICIES and reading == "AMBIGUOUS" and _contains_paired_quote(body)
            and _get_auto_reading_role(prefix, suffix, has_next, CLAUSE_AUTO_QUOTE_ROLES) is None):
        # A newly recognized reader alone cannot collapse a nested quotation
        # that previously used the book's convention.
        reading = None
    if reading in {"SPOKEN", "NARRATOR"}:
        return reading
    # The tail of this clause may introduce the following quote instead. A
    # sentence-ending tag belongs to the preceding quote, a comma lead to the next.
    lead_re, tail_re = _AUTO_REPORTING_CLAUSES[policy]
    following_lead = has_next and lead_re.fullmatch(suffix.strip())
    lead = lead_re.search(prefix)
    tail = None if following_lead else tail_re.match(suffix)
    if attached:
        # A finite predicate immediately after the closing mark can belong
        # to the quoted subject of an indirect statement, e.g. said "X" would fit.
        if ((_AUTO_TERM_SUBJECT.search(prefix) or (lead and not prefix.rstrip().endswith((",", ":"))))
                and suffix.lstrip()[:1].islower()
                and (_AUTO_FINITE_PREDICATE.match(suffix) or _AUTO_TERM_PREDICATE.match(suffix))):
            return "NARRATOR"
        if clause_policy and _AUTO_ARTICLE.search(prefix):
            sound = _AUTO_SOUND_HEAD.match(suffix)
            if sound:
                role = _get_auto_sound_role(suffix[sound.end():], policy)
                if role:
                    return role
        audible_re = _AUTO_BOUND_AUDIBLE_PREDICATE if policy in _AUTO_BOUND_POLICIES else _AUTO_AUDIBLE_PREDICATE
        audible = audible_re.match(suffix)
        if audible:
            # In "the ‘Retreat!’ echoes faded", the next finite predicate
            # belongs to the sound noun. In "echoes in the hall" it does not.
            if (policy == GOVERNING_AUTO_QUOTE_ROLES and _AUTO_ARTICLE.search(prefix) and audible[0].strip().isalpha()
                    and not audible[0].casefold().endswith("ed")):
                rest = suffix[audible.end():]
                if _AUTO_NOUN_PREDICATE.match(rest):
                    return "NARRATOR"
                # An -ed word before a possible object ("echoes recorded
                # music") can also modify it. Neither attachment is certain.
                if _AUTO_FINITE_PREDICATE.match(rest):
                    return None
            return "SPOKEN"
        origin = _AUTO_ORIGIN_PREDICATE.match(suffix)
        if origin:
            return _get_auto_origin_role(origin, policy)
    if (lead and _is_auto_reporting_subject(lead, attached=attached)
            or tail and _is_auto_reporting_subject(tail, attached=attached)):
        return "SPOKEN"
    if reading == "AMBIGUOUS":
        return reading
    quote_role = _get_quote_role(prefix, body, suffix, allow_ambiguous=True)
    if quote_role == "AMBIGUOUS":
        if (attached and _LEXICAL_USAGE_CONTEXT.search(prefix) and _AUTO_NOUN_HEAD.match(suffix)
                and not _AUTO_FINITE_PREDICATE.match(suffix)
                and (_AUTO_MODIFIED_NOUN[policy].match(suffix) or _AUTO_POSSESSIVE_OBJECT.match(suffix))):
            return "NARRATOR"
        return "AMBIGUOUS"
    if quote_role:
        return "NARRATOR"
    following_speech_lead = bool(following_lead) and not _LEXICAL_RELATION_CONTEXT.search(suffix)
    article = _AUTO_ARTICLE.search(prefix)
    if (article and _AUTO_NOUN_HEAD.match(suffix)
            and not following_speech_lead
            and not (_AUTO_ARTICLE_CLAUSE_SUFFIX.match(suffix) and _has_auto_speech_structure(body))):
        if policy is True and not earlier_reading:
            if _is_auto_utterance_noun(
                    prefix, body, suffix, article_start=article.start(), quoted_lead=quoted_lead,
                    suffix_truncated=suffix_truncated,
            ):
                return None
            # The relative describes the object even when its verb falls outside
            # the nominal grammar. Retain the old reading for saved rows.
            if _AUTO_LABEL_RELATIVE.match(suffix):
                return "NARRATOR"
        if not attached or _AUTO_MODIFIED_NOUN[policy].match(suffix):
            return "NARRATOR"
        # In "she pressed the 'Urgent!' lever", the article already belongs
        # to an object and the noun after the quoted modifier ends its phrase.
        if (prefix[:article.start()].rstrip()[-1:].isalpha()
                and _AUTO_OBJECT_END.match(suffix) and not _AUTO_FINITE_PREDICATE.match(suffix)):
            return "NARRATOR"
    return None


def _get_legacy_auto_quote_role(prefix, body, suffix, single, has_next):
    return _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next)[0]


def _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next):
    """-> (role, is_default) from the rules every build before #2690 used.

    `is_default` is True when no rule fired, so `role` is only the quote mark's
    convention: SPOKEN for a double quote, NARRATOR for a single one (#2759).
    """
    role = "NARRATOR" if single else "SPOKEN"
    is_default = False
    marked = _PRINTED_LABEL.search(prefix.rstrip().removesuffix(","))
    # A tag introducing the next quotation does not also settle this one.
    following_tag = _AUTO_SPEECH_TAIL.match(suffix)
    introduces_next = has_next and _AUTO_REPORTED_LEAD.fullmatch(suffix.strip())
    tagged = _AUTO_SPEECH_LEAD.search(prefix) or (following_tag and not introduces_next)
    if marked:
        role = "NARRATOR"
    elif tagged or _AUTO_REPORTED_LEAD.search(prefix) or _DIALOGUE_QUOTE_PREFIX.search(prefix):
        role = "SPOKEN"
    elif (_AUTO_LABEL_RELATION.search(prefix) or _AUTO_WRITTEN_SUFFIX.match(suffix)
          or _get_quote_role(prefix, body, suffix, allow_ambiguous=True) == "LEXICAL_QUOTE"
          or (_AUTO_ARTICLE.search(prefix) and re.match(r"[ \t]+[a-z]", suffix)
              and not _QUOTED_CLAUSE_END.search(body))):
        role = "NARRATOR"
    elif ((_AUTO_ARTICLE.search(prefix) or _AUTO_REFERENCE_LEAD.search(prefix))
          and not _QUOTED_CLAUSE_END.search(body)):
        role = None
    elif single and (_QUOTED_CLAUSE_END.search(body)
                     or (not prefix.strip() or prefix.rstrip()[-1] in _SENTENCE_END)
                     and (not suffix.strip() or suffix.lstrip()[0].isupper())):
        role = None  # model chooses for this complete quotation only
    else:
        is_default = True
    return role, is_default


_AUTO_SENTENCE_START = lazy_compile(r"(?<=[.!?…])[\"”’»)\]]*\s+(?=\S)|\n\s*(?=\S)")


def _get_auto_event_prefix(context, limit, reach, *, whole_sentences=True, adjacent_clause=True):
    """Clip the context to whole sentences near its last ``limit`` characters.

    A clipped sentence loses its subject or a fronted time ("Yesterday the
    radio spoke"), which would make a past event look current. Keep that
    sentence whole when it starts within ``reach`` more characters; otherwise
    start at the next sentence so a partial event is never evidence.
    """
    cut = len(context) - limit
    if cut <= 0:
        return context
    floor = max(0, cut - reach)
    starts = [0] if floor == 0 else []
    seek = floor
    if whole_sentences:
        while seek and context[seek - 1].isspace():
            seek -= 1
        while seek and context[seek - 1] in '"”’»)]':
            seek -= 1
    # Stop at the last word: no sentence starts in the spaces after it (#3926).
    for match in _AUTO_SENTENCE_START.finditer(context, seek, len(context.rstrip())):
        if match.end() < floor:
            continue
        word = re.search(r"([^\W\d_]+)\W*$", context[max(0, match.start() - 32):match.start()])
        if word and (word[1].casefold() in DOTTED_TITLE_PREFIXES or len(word[1]) == 1):
            continue  # "Mr. Vale", "J. Vale": not a sentence boundary
        if match.end() > cut:
            if not starts:
                return context[match.end():]
            break
        starts.append(match.end())
    if starts:
        return context[starts[-1]:]
    if whole_sentences and adjacent_clause:
        tail = context[cut:]
        if ";" not in tail:
            reading = _AUTO_READING_GRAMMARS[True].lead.search(tail)
            if reading and tail[reading.start()] in ",:":
                return tail[reading.start("subjects"):]
    if whole_sentences:
        # A semicolon can still introduce a complete reading clause.
        return context[cut:].partition(";")[2].lstrip()
    return context[cut:]


def _is_auto_quoted_noun_modifier(text, start, end):
    """Whether the parse of its sentence reads the quote at text[start:end + 1]
    as a modifier of the noun after it (#2759). No parser means False."""
    first = max(0, start - _AUTO_SENTENCE_REACH)
    for brk in _AUTO_SENTENCE_BREAK.finditer(text, first, start):
        first = brk.end()
    first += len(text[first:start]) - len(text[first:start].lstrip())
    stop = min(len(text), end + 1 + _AUTO_SENTENCE_REACH)
    brk = _AUTO_SENTENCE_BREAK.search(text, end + 1, stop)
    if brk:
        stop = brk.end()
    import quote_role_parser
    return quote_role_parser.is_quoted_noun_modifier(text[first:stop], start - first, end - first)
# The subject and reporting verb must belong to this quotation; a tag in a
# preceding sentence or beside a neighbouring quote cannot lend its role.
_AUTO_SPEECH_LEAD = lazy_compile(
    rf"\b{_REPORTING_SUBJECT}\s+(?i:{_AUTO_SPEECH_VERB})\b\s*(?:[,:]\s*)?$")
_AUTO_VOCAL_NOUNS = frozenset({
    "bark", "bawl", "bellow", "chant", "cheer", "croak", "cry", "curse", "exclamation", "gasp", "groan",
    "growl", "grumble", "grunt", "hiss", "holler", "howl", "jeer", "laugh", "moan", "murmur", "mutter", "oath",
    "outburst", "roar", "scream", "screech", "shout", "shriek", "sigh", "snarl", "sob", "squeak", "squeal",
    "utterance", "wail", "whimper", "whisper", "whoop", "yell", "yelp",
})
_AUTO_DUAL_USE_NOUNS = frozenset({
    "accusation", "announcement", "answer", "apology", "appeal", "boast", "call", "challenge", "command", "comment",
    "complaint", "confession", "demand", "denial", "farewell", "greeting", "insult", "interjection", "objection",
    "order", "plea", "prayer", "promise", "protest", "query", "question", "remark", "reply", "request", "response",
    "retort", "suggestion", "taunt", "threat", "warning",
})
_AUTO_MENTAL_NOUNS = frozenset({"fear", "feeling", "idea", "thought", "worry"})
# No "sound" here: `a "Bang!" sound` is a noise, and nobody says it.
_AUTO_MEDIA_NOUNS = frozenset({"voice"})
_AUTO_UTTERANCE_HEAD = lazy_compile(
    r"^[ \t]+(?:(?:battle|war|rallying|desperate|distress)[ \t]+)?(?P<head>[a-z]+)(?![\w’'-])", re.I)
# Retain the relative-clause label rule for native Auto while older policies
# keep their saved reading via earlier_reading=True.
_AUTO_LABEL_RELATIVE = lazy_compile(
    r"\s+(?:[a-z]+\s+)?(?:(?:button|lever|mode|sign|label|icon|field|experiment)s?|box(?:es)?)"
    r"\s+(?:that|which)\b", re.I)

_AUTO_CLAUSE_INTRODUCER = frozenset({
    "after", "against", "along", "although", "among", "and", "around", "as", "at", "because", "before", "behind",
    "below", "beneath", "beside", "between", "beyond", "but", "by", "despite", "during", "except", "for", "from",
    "if", "in", "inside", "into", "near", "nor", "of", "off", "on", "onto", "or", "outside", "over", "past",
    "since", "so", "than", "that", "then", "though", "through", "throughout", "till", "to", "toward", "towards",
    "under", "unless", "until", "upon", "via", "when", "where", "whereas", "which", "while", "who", "whom",
    "whose", "with", "within", "without", "yet",
})
_AUTO_PERSONAL_PRONOUNS = frozenset({"i", "you", "he", "she", "we", "they"})
_AUTO_PLAIN_DETERMINERS = frozenset({"the", "a", "an", "his", "her", "my", "our", "their", "your"})
_AUTO_HONORIFICS = frozenset({
    "mr", "mrs", "ms", "miss", "dr", "prof", "capt", "captain", "col", "colonel", "gen", "general", "lt",
    "lieutenant", "sgt", "sergeant", "maj", "major", "rev", "sir", "lady", "lord", "king", "queen", "prince",
    "princess", "judge", "insp", "inspector", "admiral", "commander", "chief", "boss", "coach", "father", "mother",
    "brother", "sister", "aunt", "uncle", "corporal", "officer", "warden", "sheriff", "constable",
})
_AUTO_PLAIN_NAME_ADJS = frozenset({
    "old", "young", "little", "big", "poor", "good", "tall", "small", "quiet", "pale", "blind", "elderly",
    "tired", "stern", "calm", "angry", "brave",
})
_AUTO_EXTRA_SPEAKER_NOUNS = frozenset(
    "actor admiral announcer assistant auctioneer audience bandit bosun boss cadet captain chief choir chorus "
    "coach colonel commander conductor constable corporal crier crowd demon doctor dragon driver dwarf elf enemy "
    "emperor empress ensemble ghost giant goalie goblin guide gunner headmaster headmistress helmsman herald "
    "hunter king knight lady leader lieutenant lifeguard lookout lord major marshal messenger mob officer orc "
    "parrot pilot player postman prince princess queen ranger recruit referee rider scout sentinel sentry sheriff "
    "signalman singer skipper spirit stationmaster stranger thief troll twin umpire veteran volunteer warden "
    "wizard witch".split())
_AUTO_SPEAKER_NOUNS = _HUMAN_ROLE_NOUNS | _AUTO_VOCAL_SOURCES | _AUTO_EXTRA_SPEAKER_NOUNS
_AUTO_FIGURATIVE_VETO = lazy_compile(
    r"\b(?:ages|centuries|dreams?|ears?|fictional|generations?|heads?|hearts?|imaginary|imaginations?|memor(?:y|ies)|minds?|"
    r"nightmares?|skulls?|souls?|thoughts?|years|childhood|the\s+past)\b",
    re.I,
)
_AUTO_UNCERTAIN_ADVERBS = (
    "allegedly apparently arguably evidently hypothetically maybe perhaps possibly probably presumably purportedly "
    "reportedly seemingly supposedly")
_AUTO_NON_NAME_WORDS = _SENTENCE_OPENING_WORDS | _AUTO_CLAUSE_INTRODUCER | frozenset(_AUTO_UNCERTAIN_ADVERBS.split()) | frozenset(
    "all another any anything both each either every everything few first second third fourth fifth sixth seventh "
    "eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
    "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth one two three four five "
    "six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
    "thirty forty fifty sixty seventy eighty ninety hundred thousand zero half here inside many more most much "
    "neither nobody none nothing now other others out outside overhead several some something such there today "
    "tomorrow tonight upstairs downstairs yesterday it this that these those what which whose words "
    "red blue green yellow black white grey gray brown orange pink purple main front back top bottom upper lower "
    "east west north south central grand last next final closing opening previous earlier "
    "warning order command call cry alarm bell beacon siren plinth street road lane avenue square hall house park "
    "bridge gate tower room school church station tribune times standard gazette chronicle courier post star sun "
    "mirror observer guardian bulletin press news daily weekly monthly evening morning night day noon dawn dusk "
    "afternoon winter spring summer autumn monday tuesday wednesday thursday friday saturday sunday "
    "christmas easter genesis exodus hamlet macbeth othello iliad odyssey bible "
    "windows facebook twitter google instagram reddit wikipedia youtube "
    "leviticus deuteronomy numbers chronicles ecclesiastes corinthians galatians ephesians philippians "
    "colossians thessalonians hebrews revelation proverbs romans lamentations "
    "amendment badges lights option panel plan standing "
    "did do does had has have is are was were could should would might must shall "
    "guess pity surely suppose supposing "
    "imagine assuming provided providing pretend wish lest whether nearly almost hardly scarcely barely rarely "
    "seldom never can cannot assume conceivably purportedly theoretically ideally let likely say seemingly "
    "arguably doubtful doubtless evidently granted hopefully potentially reputedly "
    "once whenever wherever "
    "android chrome excel firefox linux outlook safari slack reuters variety vogue punch".split())
_AUTO_WRITTEN_WORD_RE = lazy_compile(
    rf"(?:{_AUTO_WRITTEN_MEDIA_WORDS}|{_AUTO_TEXT_PART_WORDS}|{_AUTO_WRITTEN_VERB_WORDS}|"
    r"wood|wooden|stone|paper|metal|brass|plastic|glass|will)",
    re.I,
)
_AUTO_ROMAN_NUMERAL_RE = lazy_compile(r"(?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|[IVXLC]{2,})")

_AUTO_THREE_DOTS = lazy_compile(r"(?:\.[^\S\n]*){2,}\.")
_AUTO_DOT_FOOTNOTE = lazy_compile(
    r"(?P<stop>[.!?…])(?P<closers>[\"”’')]*)"
    r"(?:[^\S\n]*(?:[*§¶†‡‖ªº¹²³⁰ⁱ⁴-⁹ᵃ-ᶻ]|\[(?:\d+|[*§¶†‡]|[a-z])\]))+(?=\s|[^\Wa-z\d_])")
_AUTO_EXTRA_ABBREVS = _TAG_ABBREVIATIONS | frozenset({
    "mr", "mrs", "ms", "dr", "rev", "messrs", "insp", "sra", "srta", "mme", "ltd",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_AUTO_TITLE_DOT = lazy_compile(r"(?<![\w’'-])(?P<word>[^\W\d_]{1,6})\.(?=\s+(?P<next>[^\W\d_]+))")
_AUTO_SENTENCE_SPLIT = lazy_compile(r"[.!?…][\"”’')\]]*\s+(?=\W*[^\Wa-z\d_]|$)|\n[^\S\n]*\n")

_AUTO_HEARD_LEAD = lazy_compile(
    r"^(?P<subject>.+?)\s+(?:(?:barely|faintly|suddenly|clearly|just|only)\s+)?"
    r"(?:hears?|heard|overhears?|overheard)(?:\s+(?:barely|faintly|suddenly|clearly|just|only))?\s+$",
    re.I,
)
# "Nearly", "rarely", and "silently" also end in -ly, but nobody hears that order.
_AUTO_DELIVERY_ADVERB = (
    r"again|also|angrily|anxiously|bitterly|boldly|breathlessly|briskly|brusquely|calmly|cheerfully|clearly|coldly|"
    r"coolly|crossly|curtly|desperately|eagerly|excitedly|faintly|fiercely|finally|firmly|frantically|furiously|gently|"
    r"gravely|grimly|gruffly|harshly|hastily|hoarsely|hurriedly|immediately|impatiently|instantly|just|loudly|"
    r"nervously|only|politely|promptly|proudly|quickly|quietly|roughly|sadly|sharply|shrilly|slowly|softly|solemnly|"
    r"sternly|stiffly|suddenly|then|urgently|warmly|weakly|wearily|wildly")
_AUTO_ISSUING_VERB = lazy_compile(
    rf"^(?P<subject>.+?)\s+(?:(?:{_AUTO_DELIVERY_ADVERB})\s+)?"
    r"(?:(?P<unspecified>gave|gives|issued|issues)|"
    r"barked|barks|bawled|bellowed|bellows|called(?:\s+out)?|calls(?:\s+out)?|cried|cries|"
    r"growled|grumbled|grunted|hissed|hollered|howled|let\s+out|lets\s+out|murmured|muttered|"
    r"roared|screamed|screeched|shouted|shouts|shrieked|snapped|snarled|sobbed|squeaked|squealed|uttered|utters|"
    r"wailed|whispered|whispers|whooped|yelled|yells|yelped)\s+$",
    re.I,
)
_AUTO_OPEN_PLACE_WORD = frozenset(
    "air alley alleyway attic balcony camp canyon cave cellar corridor courtyard darkness deck distance doorway "
    "entrance entry field fog forest garden gate hall hallway hill hills indoors kitchen mist outside porch "
    "road roof room shadows ship square stair stairs stairway street tent tower tunnel upstairs downstairs "
    "valley well woods yard".split())
_AUTO_NOISE_WORD = frozenset("din noise rain silence stillness storm surf wind".split())
# "Heard ... from the window" is a voice. "The 'Sold out!' order came from the window" can be a card in it.
_AUTO_HEARD_PLACE_WORD = frozenset(
    "barn beach bridge cabin castle cliff crossroads dark dock door farm fort harbor harbour house island jungle "
    "lake lane market night pew pier platform quay river rocks shed shore sky station trees trench village wharf "
    "window".split())
_AUTO_SPOKEN_CHANNEL = frozenset({"intercom", "loudspeaker", "megaphone", "mic", "microphone", "pa", "phone", "radio", "speaker", "telephone"})
_AUTO_HEARD_RELATIVE = lazy_compile(
    r"\s+(?:that|which)\s+(?:burst|came|drifted|echoed|rang|rose|sounded|floated|carried|boomed|pierced|cut|"
    r"shattered|followed|woke|startled|made|stopped|reached|hit|struck)\b",
    re.I,
)
# What may follow the noun is closed: the clause ends, or each phrase up to its
# end names an open place, a channel, a speaker, or a listener. "At the gate"
# is open; "in the third panel" and "at the foot of the decree" are not.
_AUTO_PLACE_PREP = (
    r"(?:above|across|around|at|behind|below|down|from|in|inside|into|near|off|out\s+of|outside|over|through|to|towards?|up)")
# "As he ran" and "as the roof fell" are clauses. "As three flashes of light" says how the order looked.
_AUTO_PHRASE_STOP = (
    r"\s*(?:[,.;:!?…]|--|[—–]|$)|\s+(?:and|before|but|until|when|while)\b|"
    r"\s+(?:just\s+)?as\s+(?:(?:he|i|she|they|we|you)|"
    rf"(?:(?:the|his|her|my|our|their|your)\s+[\w’'-]+|(?-i:[A-Z])[\w’'-]*)\s+{_HISTORY_PAST_VERB})\b")
_AUTO_NOD_DELIVERY = lazy_compile(r"(?:\s*,\s*|\s+)with\s+a\s+nod\b", re.I)
_AUTO_PLACE_STEP = lazy_compile(
    rf"\s+(?P<prep>{_AUTO_PLACE_PREP})\s+(?:(?:behind|beyond|inside|near|outside)\s+)?"
    rf"(?:(?:the|an?|his|her|my|our|their|your)\s+)?(?:(?!no\b)[a-z][\w’'-]*\s+){{0,2}}?(?P<head>[^\W\d_][\w’'-]*)"
    rf"(?=\s+{_AUTO_PLACE_PREP}\s|{_AUTO_NOD_DELIVERY.pattern}|{_AUTO_PHRASE_STOP})",
    re.I,
)
_AUTO_PHRASE_END = lazy_compile(_AUTO_PHRASE_STOP, re.I)
_AUTO_SILENT_DELIVERY = lazy_compile(
    r"\b(?:hand\s+signals?|sign\s+language|silent\s+gestures?|raised\s+hand|"
    r"without\s+(?:speaking|saying\s+(?:a|one)\s+word)|before\s+(?:anyone|anybody)\s+spoke)\b",
    re.I,
)
_AUTO_SILENT_DELIVERY_START = lazy_compile(
    r"\s*(?:[,;:—–]\s*)?(?:in\s+(?:(?:complete|total)\s+)?silence|silently|wordlessly|saying\s+nothing(?!\s+(?:else|more)\b)|"
    r"without\s+(?:a\s+(?:murmur|sound|whisper|word)(?!\s+(?:from|of)\b)|"
    r"(?:making|saying|uttering)\s+(?:anything|a\s+(?:single\s+)?(?:noise|sound|thing|word)))|"
    rf"(?:without|never)\s+(?:(?:even|ever)\s+)?(?:opening|moving)\s+{_POSSESSIVE}\s+(?:lips|mouth)|"
    rf"(?:and\s+)?{_POSSESSIVE}\s+(?:lips|mouth)\s+never\s+(?:moved|moving|opened|opening)|"
    rf"(?:but\s+)?not\s+(?:in|with)\s+{_POSSESSIVE}\s+voice(?=\s*[.!?…]?\s*$)|"
    r"mouthing\s+(?:it|the\s+words)|using\s+gestures?|"
    r"by\s+(?:blinking|flashing\s+a\s+light|(?:raising|holding\s+up)\s+(?:a|one|two|three|four|five)\s+fingers?|"
    rf"shaking\s+{_POSSESSIVE}\s+head))\b",
    re.I,
)
_AUTO_TAIL_ADVERB = (
    r"(?:\s+(?:again|once\s+more|twice|loud\s+and\s+clear|clearly|faintly|loudly|sharply|softly|suddenly|for\s+miles)(?![\w’'-]))?")
_AUTO_BARE_VOCAL_PREDICATE = lazy_compile(r"\s+(?:rang|echoed|sounded)\s*(?:[.!?…]|$)", re.I)
# The rest of the clause is closed as well. "Rose from the crowd" is a voice,
# "rose from forty percent" is a poll, and "was shouted down" is no quotation.
_AUTO_SUBJECT_AUDIBLE_TAIL = lazy_compile(
    r"^\s+(?:"
    r"(?:burst(?:s|ed|ing)?|rang|ring(?:s|ing)?|rose|boomed|drifted|floated|wafted|sounded)"
    rf"(?=\s+{_AUTO_PLACE_PREP}\s)|"
    r"burst(?:s|ed|ing)?\s+(?:forth|out)|(?:rang|ring(?:s|ing)?|boomed|drifted|floated)\s+out(?:\s+in\s+(?:complete|total)\s+silence)?|"
    r"sounded\s+(?:close|faint|loud|near|sharp)|"
    r"(?:pierced|cut\s+through)\s+the\s+(?:air|dark|darkness|fog|mist|night|noise|quiet|silence|stillness)|"
    r"(?:broke|shattered)\s+the\s+(?:quiet|silence|stillness)|"
    r"filled\s+the\s+(?:air|alley|courtyard|hall|hallway|room|street|yard)|"
    r"(?:was|were)\s+(?:barked|bellowed|cried|heard|hollered|howled|murmured|muttered|roared|screamed|shouted|shrieked|whispered|yelled)"
    rf"){_AUTO_TAIL_ADVERB}(?![\w’'-])",
    re.I,
)
_AUTO_MOVED_VERB = lazy_compile(
    rf"\s+(?:came|echo(?:es|ed|ing)?)(?:\s+(?:back|down|out|up)(?=\s+from\b))?"
    rf"(?P<out>\s+out(?={_AUTO_PHRASE_STOP}))?(?!\s+(?:at|to|towards?|into)\b)",
    re.I,
)
_AUTO_THOUGHT_TAIL = lazy_compile(
    r"^\s+(?:suddenly\s+)?(?:"
    r"(?:buzzed|burned|came|crept|crossed|darted|echoed|entered|flashed|gnawed|hit|leapt|lingered|passed|popped|"
    r"raced|ran|rang|settled|shot|spun|stayed|stole|struck|stuck|tugged|weighed)\s+"
    r"(?:across|in|inside|into|through|to)\s+(?:his|her|my|our|their|your|(?-i:[A-Z])[\w’'-]*[’']s)\s+"
    r"(?:brains?|chests?|heads?|hearts?|minds?|thoughts?)\b|"
    r"(?:crossed|crosses|entered|enters)\s+(?:his|her|my|our|their|your|(?-i:[A-Z])[\w’'-]*[’']s)\s+minds?\b|"
    r"(?:kept|would\s+not\s+stop|couldn[’']t\s+stop)\s+(?:echoing|playing|repeating|ringing|running)\s+"
    r"(?:in|through)\s+(?:his|her|my|our|their|your)\s+(?:heads?|minds?|thoughts?)\b|"
    r"(?:struck|hit|(?:came|occurred)\s+to)\s+(?:her|him|me|them|us)\b|"
    r"(?:never\s+left|would\s+not\s+leave)\s+(?:his|her|my|our|their|your)\s+(?:heads?|minds?)\b|"
    r"was\s+(?:all\s+(?:he|she|they|i|we)\s+could\s+think|unspoken|silent)\b"
    r")",
    re.I,
)
# "Too faint to read aloud" and "impossible to read aloud" say that nobody read it.
_AUTO_ALOUD_TAIL = lazy_compile(
    r"^\s+(?:"
    rf"(?P<done>(?:is|was|were|are)\s+(?:(?:{_AUTO_DELIVERY_ADVERB})\s+)?read"
    rf"(?:\s+(?:{_AUTO_DELIVERY_ADVERB}))?|"
    r"(?:he|she|they|we|i|you|(?-i:[A-Z])[\w’'-]*)\s+managed\s+to\s+read(?:\s+(?:it|them))?)|"
    r"(?:(?:is|was|were|are|proved|remained|seemed|looked)\s+)?(?:(?:so|very|quite|fairly|rather)\s+){0,2}"
    r"(?:hard|harder|easy|easier|difficult|tough|tougher)\s+"
    r"(?:for\s+[\w’'-]+(?:\s+[\w’'-]+){0,3}\s+)?to\s+read"
    r")\s+"
    r"(?:out\s+loud|aloud|"
    r"out\s+(?:tonight|today|tomorrow|yesterday|again|later|now|quietly|softly|slowly|clearly|twice|once|"
    r"in\s+public|to\s+(?:me|him|her|us|them|the\s+(?:boys|children|class|council|court|crew|crowd|girls|group|"
    r"guards?|hall|jury|men|others|room|troops)|(?-i:[A-Z])[\w’'-]*)))\b",
    re.I,
)
# "Read aloud by nobody" and "hard to read aloud, so she skipped it" take the reading back.
_AUTO_ALOUD_PHRASE = lazy_compile(
    r"(?:\s+(?:(?:just|only)(?:\s+(?:once|twice)\b|(?=\s+(?:at|by|in|to)\b))|"
    r"(?!(?:0|and|as|because|but|few|if|neither|never|no|nobody|none|nor|not|nowhere|only|or|so|than|that|though|unless|until|"
    r"when|which|while|without|yet|zero)\b)[\w’'-]+)){0,8}(?:\s*(?P<stop>[.!?…]|$))?", re.I)
_AUTO_HEDGE_ADVERB = "|".join(_AUTO_UNCERTAIN_ADVERBS.split())
_AUTO_HEDGE_ASIDE_VERB = (
    r"(?:appears?|appeared|believes?|believed|claims?|claimed|guess(?:ed|es)?|hope[ds]?|"
    r"imagine[ds]?|seems?|seemed|suppose[ds]?|thinks?|thought)"
)
_AUTO_UNCONFIRMED_READ = lazy_compile(
    rf"\b(?:{_AUTO_HEDGE_ADVERB}|but\b(?!\s+only\s+(?:once|twice)\b)|"
    r"if|in\s+(?:principle|theory)|or\s+(?:so|(?:was|were|is|are)\s+(?:it|they))|"
    rf"only\s+in\b(?!\s+(?:(?:the|an?|his|her|our|their)\s+(?:[\w’'-]+\s+)?)?"
    rf"(?:public|private|{'|'.join(sorted(_AUTO_OPEN_PLACE_WORD | _AUTO_HEARD_PLACE_WORD))})\b)|"
    r"so\s+(?:nobody|no\s+one)|unless|(?:was|were|is|are)n[’']t\s+(?:it|they)|"
    r"(?:i|we)\s+(?:guess|suppose|think)(?=\s*[.!?…]?\s*$))\b|"
    # "Read aloud, I believe" and "read aloud, he claimed" take it back.
    r",\s*(?:he|i|it|she|they|we)\s+[\w’'-]+\s*[.!?…]?\s*$", re.I)
# A comment right after the clause can take it back: "or did it?", "it seemed", "unless it was the wind".
# "Or rather" and "if only faintly" keep it.
_AUTO_UNCERTAIN_ASIDE = lazy_compile(
    rf"\s*(?:or\b(?!\s+(?:even|rather)\b)|if\b(?!\s+(?:only|you)\b)|unless\b|not\s+that\b|"
    r"though\s+(?:no\s+(?:sound|voice|word)|(?:nobody|no\s+one)\s+(?:had\s+)?(?:called|cried|made|said|spoke|spoken))\b|"
    r"(?:is|are|was|were|do|does|did|has|had|would|could)(?:n[’']t)?\s+(?:he|i|it|she|that|there|they|we|you)\b|"
    rf"(?:(?:then\s+again\s*,\s*)?(?:{_AUTO_HEDGE_ADVERB})|"
    rf"(?:he|i|it|she|they|we|you)\s+{_AUTO_HEDGE_ASIDE_VERB})(?=\s*[,!.?…]|\s*$))", re.I)
# "As if she meant it", "even if nobody heard", and "once or twice" doubt nothing.
_AUTO_QUALIFIER_BOUNDARY = lazy_compile(
    r"[,;:—–…]|--|\b(?=(?:and|but|only|then)\b)|(?<!\bas\s)(?<!\beven\s)\b(?=if\b)|"
    r"\b(?=or\s+(?:not|so|thought|imagined|is|are|was|were|do|does|did|has|had|would|could)\b)", re.I)
_AUTO_NEXT_CLAUSE = lazy_compile(r"\s(?:and|as|before|but|until|when|while)\b", re.I)
_AUTO_FURTHER_CLAUSE = lazy_compile(r"\s*(?:and|but|then)\b", re.I)
_AUTO_JOINED_MANNER = lazy_compile(r"\s*(?:and|but)\s+", re.I)
_AUTO_CLAUSE_STOP = lazy_compile(r"\s*(?:[,.;:!?…—–]|$)")
_AUTO_SAME_DELIVERY = lazy_compile(
    r"\s*(?:(?:and|but)\s+)?(?:(?:he|i|she|they|we|you)\s+)?(?:do|does|did)\s+(?:it|so)\s+",
    re.I,
)
_AUTO_IMAGINED_PLACE = rf"(?:an?|the|{_POSSESSIVE})\s+(?:dreams?|head|imagination|mind)"
_AUTO_IMAGINED_DELIVERY = lazy_compile(
    r"\s*(?:(?:and|but)\s+)?(?:(?:it|that)\s+(?:is|was)\s+)?"
    rf"(?:only\s+(?:to\s+(?:herself|himself|myself|ourselves|themselves|yourself|yourselves)\s*,\s*)?"
    rf"(?:in|inside)\s+{_AUTO_IMAGINED_PLACE}\b"
    rf"(?!\s+that\b)|(?:which|that)\s+never\s+(?:left|leaves)\s+{_AUTO_IMAGINED_PLACE}\b|"
    rf"(?:it|the\s+words)\s+(?:never\s+left|did\s+not\s+leave)\s+{_POSSESSIVE}\s+(?:lips|mouth)\b)",
    re.I)
_AUTO_SPOKEN_PARTICIPLE = (
    r"adding|barking|calling|crying|declaring|hissing|murmuring|saying(?!\s+(?:not|nothing)\b)|shouting|speaking|warning|whispering|yelling"
)
_AUTO_EXCLUSIVE_METHOD = lazy_compile(r"\s*(?:(?:,|--|[—–…])\s*)?(?:(?:and|but)\s+)?only\s+by\s+", re.I)
_AUTO_SPOKEN_CHANNEL_PATTERN = "|".join(sorted(_AUTO_SPOKEN_CHANNEL))
_AUTO_SPOKEN_METHOD = lazy_compile(
    rf"(?:{_AUTO_SPOKEN_PARTICIPLE}|(?:the\s+)?(?:{_AUTO_SPOKEN_CHANNEL_PATTERN}))\b", re.I)
_AUTO_ASIDE_START = r"\s*(?:,|--|[—–…])\s*"
_AUTO_ASIDE_ADVERBS = lazy_compile(
    rf"{_AUTO_ASIDE_START}(?!only\b)(?:{_AUTO_DELIVERY_ADVERB})\b"
    rf"(?:\s+(?:(?:and|but)\s+)?(?:{_AUTO_DELIVERY_ADVERB}|[a-z]+ly)\b)*", re.I)
_AUTO_ASIDE_METHOD = lazy_compile(
    rf"\s+(?:(?P<spoken>{_AUTO_SPOKEN_PARTICIPLE})\b|(?P<by>by)\s+|(?:an?|with|[\w’'-]+ing)\b)", re.I)
# "Gave the order" does not say that anybody spoke. After a comma or dash, a new clause or a voice keeps it spoken.
# "With a curt nod", "by lamp", and "signed and sealed" do not.
_AUTO_SPOKEN_ASIDE = lazy_compile(
    rf"{_AUTO_ASIDE_START}(?:(?![\w\s])|(?!only\b)"
    r"(?:and|as|because|but|for|however|loud|so|then|until|when|which|while|who|"
    rf"(?:{_AUTO_SPOKEN_PARTICIPLE})|"
    r"not\s+(?:he|her|him|i|me|she|them|they|us|we|you)|saying\s+nothing\s+(?:else|more)|without\s+a\s+(?:sound|word)\s+(?:from|of)|"
    rf"(?:by|over|through)\s+(?:the\s+)?(?:{_AUTO_SPOKEN_CHANNEL_PATTERN})|"
    r"(?:[\w’'-]+\s+){0,2}(?:his|her|my|our|their|your)\s+voices?|(?:in|with)\s+(?:an?|his|her)\s+(?:[\w’'-]+\s+){0,2}(?:roar|shout|tone|voice|whisper))\b|"
    rf"(?:he|i|she|they|we|you|the\s+[\w’'-]+|(?-i:[A-Z])[\w’'-]*)\s+{_HISTORY_PAST_VERB}\b)", re.I)
_AUTO_VOCATIVE_CLAUSE = lazy_compile(
    r"ah|attention|aye|easy|fire|good(?:bye|\s+(?:day|evening|god|heavens|lord|morning|night))|"
    r"hello|help|hey|hi|hold\s+your\s+fire|hurry|no|now|oh|please|quick|quiet|sorry|take\s+cover|"
    r"thanks|thank\s+you|well|yes|are\s+you\s+there|(?:what|why)\s+now|(?:is|was)\s+(?:it|that|this)\s+you|"
    r"(?:come|get|go|halt|listen|look|move|run|sit|stand|step|stop|wait|wake)"
    r"(?:\s+(?:away|back|down|here|now|out|over|there|up|for\s+me))?",
    re.I,
)
# "It's Captain Vane!" needs the title. "It's Always Sunny!" has none.
_AUTO_TITLE_ADDRESS = lazy_compile(
    rf"(?:here|it|that|there|what|where|who)[’']s\s+(?P<name>(?:{'|'.join(sorted(_AUTO_HONORIFICS))})\b[^!?]*)[!?]",
    re.I,
)
_AUTO_TITLE_CASE_MINOR_WORDS = _AUTO_TITLE_MINOR_WORDS | frozenset({
    "as", "into", "over", "per", "so", "up", "upon", "via", "yet",
})


def _is_title_case_phrase(body):
    """Recognize phrases such as 'I, Robot' and 'A Walk in Winter!'."""
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", body)
    min_words = 2 if "," in body and body.rstrip()[-1:].isalnum() else 3
    if len(words) < min_words or body.isupper():
        return False
    return (words[0][0].isupper() and words[-1][0].isupper()
            and all(word[0].isupper() or word in _AUTO_TITLE_CASE_MINOR_WORDS for word in words[1:-1]))


def _singular_auto_noun(word):
    low = word.casefold()
    if low in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS | _AUTO_MEDIA_NOUNS:
        return low
    if low.endswith("ies") and (low[:-3] + "y") in (_AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS):
        return low[:-3] + "y"
    if low.endswith("s") and low[:-1] in (_AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS | _AUTO_MEDIA_NOUNS):
        return low[:-1]
    return ""


def _is_auto_speaker_word(word):
    return word in _AUTO_SPEAKER_NOUNS or _matches_noun_set(word, _AUTO_SPEAKER_NOUNS) or word in _IRREGULAR_HUMAN_PLURALS


def _split_auto_sentences(text):
    """-> the sentences of `text`, keeping abbreviations and single line wraps intact."""
    text = _AUTO_THREE_DOTS.sub("…", text.replace("_", ""))
    text = _AUTO_DOT_FOOTNOTE.sub(lambda m: (m["stop"] if m["stop"] in ".!?" else ".") + m["closers"] + " ", text)
    text = _AUTO_TITLE_DOT.sub(
        lambda m: m["word"] if m["word"].casefold() in _AUTO_EXTRA_ABBREVS and m["next"][0].isupper() else m[0],
        text,
    )
    return _AUTO_SENTENCE_SPLIT.split(text)


def _is_auto_plain_speaker_subject(raw_subject):
    """True only for a short, unpunctuated pronoun, plain name, or animate noun phrase."""
    subject = raw_subject.strip()
    if not subject or re.search(r"[,;:()\[\]—–―\"“”\d\n]|--|[’']s\b|s[’']\b", subject):
        return False
    words = subject.split()
    if not 1 <= len(words) <= 4:
        return False
    if any(w.casefold() in _AUTO_CLAUSE_INTRODUCER for w in words):
        return False
    if len(words) == 1 and words[0].casefold() in _AUTO_PERSONAL_PRONOUNS:
        return True
    first_cf = words[0].casefold()
    if first_cf in _AUTO_PLAIN_DETERMINERS and len(words) >= 2:
        head = words[-1]
        return (
            all(re.fullmatch(r"[a-z][a-z’'-]*", w) and not _AUTO_WRITTEN_WORD_RE.fullmatch(w) for w in words[1:-1])
            and bool(re.fullmatch(r"[a-z][a-z'-]*", head))
            and not _AUTO_WRITTEN_WORD_RE.fullmatch(head)
            and _is_auto_speaker_word(head)
        )
    rest = words[1:] if len(words) >= 2 and (first_cf.rstrip(".") in _AUTO_HONORIFICS or first_cf in _AUTO_PLAIN_NAME_ADJS) else words
    if not 1 <= len(rest) <= 2:
        return False
    # "Plan B" and "General Orders" are not people. An initial needs a title: "Mr. K".
    return all(
        w[0].isupper()
        and (len(w) > 1 or len(rest) < len(words))
        and not _singular_auto_noun(w)
        and bool(re.fullmatch(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", w))
        and not _AUTO_ROMAN_NUMERAL_RE.fullmatch(w)
        and w.casefold() not in _AUTO_NON_NAME_WORDS
        and not re.search(r"n[’']t$", w)
        and not _AUTO_WRITTEN_WORD_RE.fullmatch(w)
        for w in rest
    )


def _is_auto_open_delivery(tail, *, named=True, audible=False):
    """True when the clause ends after the noun, or names only open places, channels, speakers, and listeners."""
    pos = re.match(_AUTO_TAIL_ADVERB, tail, re.I).end()
    while True:
        if _AUTO_SILENT_DELIVERY_START.match(tail, pos):
            return False
        if not audible and (method := _AUTO_EXCLUSIVE_METHOD.match(tail, pos)):
            return bool(_AUTO_SPOKEN_METHOD.match(tail, method.end()))
        if nod := _AUTO_NOD_DELIVERY.match(tail, pos):
            if not audible:
                return False
            pos = nod.end()
            continue
        if _AUTO_PHRASE_END.match(tail, pos):
            if (comma_place := re.match(r"\s*,", tail[pos:])) and (
                    step := _AUTO_PLACE_STEP.match(tail, pos + comma_place.end())):
                if step["head"].casefold() in _AUTO_OPEN_PLACE_WORD:
                    pos = step.end()
                    continue
            if audible or not re.match(_AUTO_ASIDE_START, tail[pos:]) or _AUTO_SPOKEN_ASIDE.match(tail, pos):
                return True
            if adverbs := _AUTO_ASIDE_ADVERBS.match(tail, pos):
                # The adverbs can describe the gesture rather than the voice.
                method = _AUTO_ASIDE_METHOD.match(tail, adverbs.end())
                if method and method["by"]:
                    return bool(_AUTO_SPOKEN_METHOD.match(tail, method.end()))
                return method is None or bool(method["spoken"])
            return False
        step = _AUTO_PLACE_STEP.match(tail, pos)
        if not step:
            return False
        head = step["head"].casefold()
        if not (head in _AUTO_OPEN_PLACE_WORD or head in _AUTO_SPOKEN_CHANNEL or _is_auto_speaker_word(head)
                or named and (head in _AUTO_HEARD_PLACE_WORD or head in _AUTO_NOISE_WORD)
                or named and head in {"everybody", "everyone", "her", "him", "me", "them", "us", "you"}
                and step["prep"].casefold() not in {"in", "inside", "into"}
                or named and step["prep"].casefold() in {"at", "from", "to", "toward", "towards"}
                and _is_auto_plain_speaker_subject(step["head"])):
            return False
        pos = step.end()


def _is_auto_utterance_noun(prefix, body, suffix, *, article_start=0, quoted_lead=None, suffix_truncated=False):
    """True only when a quote before an utterance or thought noun matches a high-precision allowlist."""
    noun_match = _AUTO_UTTERANCE_HEAD.match(suffix)
    if not noun_match:
        return False
    noun = _singular_auto_noun(noun_match["head"])
    if not noun:
        return False
    # The next sentence says nothing about this quote: "The 'Halt!' cry rang out. He dropped his book."
    tail, *following = _split_auto_sentences(suffix[noun_match.end():])
    # A clipped buffer cannot establish that the sentence has ended.
    if suffix_truncated and not following:
        return False
    # `Help! Help! Help!` is several short sentences and no title.
    if _is_title_case_phrase(body) and not re.search(r"[!?…]\s+\w", body):
        vocative = body.strip()
        title_address = _AUTO_TITLE_ADDRESS.fullmatch(vocative)
        left, comma, right = vocative[:-1].partition(",")
        if not (title_address and _is_auto_plain_speaker_subject(title_address["name"])
                or vocative[-1:] in {"!", "?"} and comma and (
                    _AUTO_VOCATIVE_CLAUSE.fullmatch(left.strip()) and _is_auto_plain_speaker_subject(right)
                    or _AUTO_VOCATIVE_CLAUSE.fullmatch(right.strip()) and _is_auto_plain_speaker_subject(left))):
            return False
    # 'The "right" answer' quotes a word. Speech has a capital or clause punctuation.
    first = re.search(r"\w", body)
    if not (first and first[0].isupper() or _AUTO_CLAUSE_SHAPED_BODY.search(body)):
        return False
    article_width = len(prefix) - article_start
    named_lead = quoted_lead[:-article_width] if quoted_lead is not None else prefix[:article_start]
    sentence = _split_auto_sentences(named_lead[-_AUTO_LEAD_WINDOW:])[-1]
    if _AUTO_WRITTEN_VETO.search(sentence) or _AUTO_SILENT_DELIVERY.search(tail):
        return False
    # A location or nod may come before a qualification. Stop at a later
    # action before its silence or uncertainty can change this event.
    # "Nora gave the order as she always did, without a word": Nora is silent.
    # "Nora heard the cry as he ran, without a sound": the cry is not.
    heard = _AUTO_HEARD_LEAD.match(sentence)
    issued = _AUTO_ISSUING_VERB.match(sentence)
    for boundary in _AUTO_QUALIFIER_BOUNDARY.finditer(tail):
        pos = boundary.end()
        in_next_clause = _AUTO_NEXT_CLAUSE.search(tail[:boundary.start()])
        # "As she wondered if she should go" doubts the going.
        if (boundary[0] or not in_next_clause) and _AUTO_UNCERTAIN_ASIDE.match(tail, pos):
            return False
        if noun not in _AUTO_MENTAL_NOUNS:
            same_delivery = _AUTO_SAME_DELIVERY.match(tail, pos)
            manner = same_delivery.end() if same_delivery else pos
            silent = (same_delivery or not (heard and in_next_clause)) and (
                _AUTO_SILENT_DELIVERY_START.match(tail, manner)
                # "But silently" ends the giving. "And silently they stopped" is about the others.
                or issued and (joined := _AUTO_JOINED_MANNER.match(tail, pos))
                and (manner2 := _AUTO_SILENT_DELIVERY_START.match(tail, joined.end()))
                and _AUTO_CLAUSE_STOP.match(tail, manner2.end()))
            if silent or _AUTO_IMAGINED_DELIVERY.match(tail, manner):
                return False
        if _AUTO_FURTHER_CLAUSE.match(tail, pos):
            break
    if noun in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS:
        aloud = _AUTO_ALOUD_TAIL.match(tail)
        if aloud and not sentence.strip():
            remainder = tail[aloud.end():]
            phrase = _AUTO_ALOUD_PHRASE.match(remainder)
            if ((phrase["stop"] is not None
                 or aloud["done"] and re.match(r"\s*[,;:—–]|\s+(?:and|as|but|so|when|while)\b", remainder[phrase.end():]))
                    and not _AUTO_WRITTEN_VETO.search(remainder)
                    and not _AUTO_FIGURATIVE_VETO.search(phrase[0])
                    and not _AUTO_SILENT_DELIVERY_START.match(remainder, phrase.end())
                    and not _AUTO_UNCONFIRMED_READ.search(remainder)):
                return True
    if _AUTO_WRITTEN_VETO.search(tail) or _AUTO_FIGURATIVE_VETO.search(sentence):
        return False
    if noun in _AUTO_MENTAL_NOUNS:
        # `The "New Deal" idea` names a plan. `The "I'm doomed" thought` is a thought.
        is_label = (noun == "idea" and not _AUTO_CLAUSE_SHAPED_BODY.search(body)
                    or re.fullmatch(r"\s*(?:[^\Wa-z_]\w*(?:\s+|$))+", body))
        return not is_label and not sentence.strip() and bool(_AUTO_THOUGHT_TAIL.match(tail))
    if noun == "voice" and not _AUTO_CLAUSE_SHAPED_BODY.search(body):
        return False
    # Rule 1a: heard lead with a clean audible tail.
    if (heard and _is_auto_plain_speaker_subject(heard["subject"])
            and not _AUTO_FIGURATIVE_VETO.search(tail)
            and (_AUTO_HEARD_RELATIVE.match(tail) or _is_auto_open_delivery(tail, audible=True))):
        return True
    # Rule 1b: subject-position utterance noun with an unmistakable audible predicate.
    if not sentence.strip() and not _AUTO_FIGURATIVE_VETO.search(tail):
        audible = _AUTO_SUBJECT_AUDIBLE_TAIL.match(tail)
        # "Shouted by the captain" names the source, as "from the captain" does.
        if (audible and _is_auto_open_delivery(
                    re.sub(r"^\s+by\b", " from", tail[audible.end():], flags=re.I), audible=True)
                or noun in _AUTO_VOCAL_NOUNS and _AUTO_BARE_VOCAL_PREDICATE.match(tail)):
            return True
        moved = _AUTO_MOVED_VERB.match(tail)
        if moved:
            # A cry comes out of a mouth. An order also comes out in print.
            return (noun in _AUTO_VOCAL_NOUNS if moved["out"]
                    else bool(_AUTO_PLACE_STEP.match(tail, moved.end())) and _is_auto_open_delivery(
                        tail[moved.end():], named=False, audible=noun not in _AUTO_DUAL_USE_NOUNS))
    # Rule 2: plain immediate animate/human subject + vocal/issuing verb.
    if noun in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS:
        if (issued and _is_auto_plain_speaker_subject(issued["subject"])
                and _is_auto_open_delivery(tail, audible=noun not in _AUTO_DUAL_USE_NOUNS or issued["unspecified"] is None)):
            return True
    return False


def _compile_auto_modified_noun(location):
    return lazy_compile(
        rf"^\s+{_AUTO_NOMINAL}(?:\s+{location})?\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
        rf"(?:{_AUTO_FINITE_VERB}|(?!as\b|across\b)[\w'-]+s)\b", re.I)


_AUTO_MODIFIED_NOUN = {
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_QUALIFIED_LOCATION),
}
_AUTO_MODIFIED_NOUN[True] = _AUTO_MODIFIED_NOUN[GOVERNING_AUTO_QUOTE_ROLES]
_AUTO_MODIFIED_NOUN[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[BOUND_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIME_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[READING_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_OBJECT_PHRASE = rf"^\s+{_AUTO_NOMINAL}(?:\s+{_AUTO_LOCATION})?"
_AUTO_OBJECT_END = lazy_compile(rf"{_AUTO_OBJECT_PHRASE}(?=\s*[,.;!?]|\s*$)", re.I)
_AUTO_POSSESSIVE_OBJECT = lazy_compile(
    rf"{_AUTO_OBJECT_PHRASE}(?=\s*(?:[,.;!?]|\b(?:and|or)\b)|\s*$)",
    re.I,
)
_AUTO_ATTACHED_SUBJECT = rf"(?:(?i:the|an?)\s+{_AUTO_NOMINAL}|[^\W\d_][\w’'-]*)"
# A second predicate needs a clause boundary or a complement. Otherwise a
# participle inside the location ("in the newly painted hall") looks finite.
_AUTO_NOUN_PREDICATE = lazy_compile(
    rf"(?:\s+{_AUTO_QUALIFIED_LOCATION})?\s+(?:(?:{_AUTO_MODIFIER}|never)\s+){{0,2}}"
    rf"(?:{_AUTO_AUXILIARY}\b|(?:{_AUTO_FINITE_VERB}|fades?|die[sd]?|stops?)\b"
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_LOCATION_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our)\b))", re.I)


# Match the subject's own qualifiers before asking which predicate follows.
# A relative or reduced relative can locate both a sign and a sound noun.
_AUTO_CLAUSE_WORD = rf"(?!(?i:where|when)\b){_AUTO_COMMON_WORD}"
_AUTO_CLAUSE_NOMINAL = rf"{_AUTO_CLAUSE_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_CLAUSE_WORD}){{0,3}}?"


class _AutoReadingGrammar(NamedTuple):
    lead: re.Pattern
    tail: re.Pattern
    subject: re.Pattern
    sound: re.Pattern
    inverted: re.Pattern | None
    audible_location: re.Pattern | None


_AUTO_DISTINCT_READER = r"(?:another|(?:an?|the)\s+(?:second|different|other)|other)"
_AUTO_PERSONAL_READER = r"(?:he|she|they|we|you|I)"
_AUTO_CONJUNCTION = lazy_compile(r"\s+and\s+", re.I)


_AUTO_COMPOUND_SPATIAL_PREPS = (
    r"in\s+front\s+of|on\s+top\s+of|next\s+to|close\s+to|near\s+to|out\s+of|off\s+of|"
    r"across\s+from|away\s+from|far\s+from|outside\s+of|inside\s+of|ahead\s+of|back\s+of"
)
_AUTO_READING_PREPS = rf"(?:{_AUTO_CLAUSE_PREPS}|beyond|opposite|alongside|underneath|within|past|against)"
_AUTO_BOUND_SINGLE_PREPS = (
    rf"{_AUTO_READING_PREPS}|around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down|with|without"
)
_AUTO_BOUND_PREPS = rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_BOUND_SINGLE_PREPS})"
_AUTO_SPATIAL_MODIFIER = (
    r"(?:right|just|directly|immediately|midway|halfway|partway|high|low|deep|far|"
    r"close|near|straight|squarely|flat|flush|back|out|over|down|up|away|well|clear)"
)
_AUTO_IRREGULAR_PARTICIPLE = (
    r"begun|bent|blown|borne|bound|broken|brought|built|burnt|cast|caught|chosen|clad|"
    r"clung|cut|dealt|done|drawn|driven|fallen|felt|flung|found|frozen|given|gone|grown|"
    r"held|hewn|hidden|hit|hung|kept|knelt|known|laid|lain|led|left|lent|let|lit|lost|"
    r"made|meant|met|paid|put|ridden|risen|rung|run|said|seen|sent|set|sewn|shaken|"
    r"shown|shrunk|shut|slept|slung|sown|spoken|spent|split|spread|stood|stricken|strung|"
    r"stuck|sung|sunk|swept|swung|taken|taught|thrown|thrust|told|torn|wept|worn|woven|"
    r"wound|written|wrung"
)
_AUTO_HISTORY_PAST_IRREGULAR = (
    r"began|built|came|chose|fell|found|gave|got|grew|kept|led|left|lost|made|met|put|"
    r"ran|rose|said|saw|sent|set|sold|spent|stood|took|told|went|won|wrote"
)
_AUTO_BOUND_PAST_IRREGULAR = (
    rf"{_AUTO_HISTORY_PAST_IRREGULAR}|woke|shook|struck|held|drew|blew|flew|knew|threw|"
    r"heard|felt|meant|brought|caught|taught|thought|fought|sought|spread|split|swept|"
    r"crept|leapt|sank|shrank|stung|swung|clung|flung|wore|tore|bore|rode|stole|froze|"
    r"spoke|drove|slew|rang|broke|shut|hung|lay|stuck|"
    r"seemed|appeared|remained|sounded|proved|became|persisted|lasted|lingered|continued|"
    r"failed|ceased|stopped|faded|died|subsided|diminished|reverberated|resounded"
)
_AUTO_BOUND_SOUND_PRESENT = (
    r"fade|die|stop|reverberate|resound|reach|wake|carry|keep|trouble|bother|disturb|"
    r"startle|frighten|unsettle|shake|linger|grow|seem|remain|continue|fail|drift|bounce|travel"
)
_AUTO_BOUND_PREDICATE_LOOKAHEAD = (
    rf"(?=\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    r"away|out|off|down|up|back|far|long|and|but|or|until|before|after|while|as|when|where|"
    r"that|this|these|those|the|an?|my|your|his|her|its|their|our|us|them|me|him|it|"
    r"each|every|everyone|everybody|someone|somebody|anyone|anybody|no\s+one|nobody|nothing|"
    r"all|both|many|few|some|most|none|himself|herself|themselves|itself|ourselves)\b))"
)
_AUTO_READING_HEAD = (
    r"(?:words?|warning|notice|message|line|lines|order|rule|phrase|text|slogan|motto|"
    r"inscription|decree|command|instructions?|announcement|posting|sign|placard|plaque|"
    r"board|card|page|passage)"
)
_AUTO_READING_CONTENT = (
    r"(?:(?:the|this|that|those|these|each|every)\s+"
    r"(?:(?!(?:other|another|next|earlier|previous|later|different|second|closing)\b)[a-z]+\s+)?"
    rf"{_AUTO_READING_HEAD}|it|them)"
)
_AUTO_READING_COUNT = rf"(?:[1-9]\d*|{'|'.join(sorted(_NUMBER_WORDS - {'zero'}))})"
_AUTO_COUNTED_REFERENCE = lazy_compile(
    rf"\b(?P<lead>(?:these|those|that|this)\s+(?:[a-z]+\s+)?){_AUTO_READING_COUNT}\s+"
    rf"(?=(?:[a-z]+\s+)?{_AUTO_READING_HEAD}\b)", re.I)


def _compile_auto_reading_grammar(prepositions, manner, finite_predicate, *, current=False, bound=False,
                                  reader_event=False, adjacent=False):
    nominal = _AUTO_CLAUSE_NOMINAL
    determiner = rf"(?:{_AUTO_DISTINCT_READER}|one|{_AUTO_DETERMINER})" if adjacent else _AUTO_DETERMINER
    subject_start = rf"{determiner}\s+(?:(?!\s)[\w’'\s-]+?|\s)"
    participle = rf"(?:{_AUTO_FINITE_VERB}|[\w'-]+ing)"
    if bound:
        excluded = (
            rf"{_AUTO_BOUND_SINGLE_PREPS}|between|but|as|while|though|because|for|or|"
            r"until|before|after|since|when|where|that|which|who"
        )
        word = rf"(?!(?i:{excluded})\b){_AUTO_CLAUSE_WORD}"
        nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
        if reader_event:
            nominal = rf"{word}(?:\s+(?:(?:and|or)\s+)?(?=(?-i:[a-z])){word}){{0,4}}?"
        subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
        participle_verb = rf"(?:[a-z]+ed|{_AUTO_IRREGULAR_PARTICIPLE}|[\w'-]+ing)"
        participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle_verb}(?:\s+{_AUTO_MODIFIER})?"
        loc_det = r"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)"
        loc_name = r"(?-i:[A-Z])[\w’'-]*(?:\s+(?-i:[A-Z])[\w’'-]*)?"
        loc_of = rf"(?:\s+of\s+(?:{loc_det}\s+)?{nominal})?"
        endpoint = rf"(?:{loc_det}\s+{nominal}{loc_of}|{loc_name}|him|her|them|it|us|me)"
        place = (
            rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|"
            rf"(?i:{prepositions})\s+(?:{endpoint}|above|below|outside|inside|upstairs|downstairs|behind|within)|"
            r"above|below|outside|inside|overhead|nearby)"
        )
        location = rf"(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}{place}"
        rel_verb = rf"(?:{_AUTO_AUXILIARY}|did|does|do)\s+(?:not\s+)?[a-z]+|{_AUTO_BOUND_PAST_IRREGULAR}|[a-z]+ed"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{rel_verb})"
            rf"(?:\s+(?:{location}|{endpoint}))?"
        )
        loc_step = rf"(?:{participle}\s+)?{location}"
        placement = rf"(?:{loc_step}(?:\s+{loc_step}){{0,2}}(?:\s+{relative})?|{relative})"
    else:
        if current:
            word = rf"(?!(?:but|as|while|though|because|for|or)\b){_AUTO_CLAUSE_WORD}"
            nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
            subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
            participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle}"
        place = _get_auto_location_pattern(nominal, prepositions)
        if current:
            # "between the sign and the gate" is one location. Only an "and"
            # outside that location can introduce a second reading subject.
            endpoint = rf"(?:(?:the|an?|his|her|their|our)\s+{nominal}|him|her|them|it|us|me)"
            place = (rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|{place}|"
                     rf"{prepositions}\s+(?:him|her|them|it|us|me)|above|below|outside|inside|overhead|nearby)")
        location = rf"(?:(?:right|just|directly|immediately)\s+)?{place}"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{_AUTO_AUXILIARY}\s+)?{_AUTO_FINITE_VERB}"
            rf"(?:\s+(?:{location}|(?:the|an?)\s+{_AUTO_CLAUSE_NOMINAL}))?")
        placement = (
            rf"(?:(?:{participle}\s+)?{location}"
            rf"(?:\s+{location})?(?:\s+{relative})?|{relative})")
    qualifier = rf"(?:\s+{placement}|\s*,\s*{placement}\s*,)"
    head = rf"(?:{_AUTO_COMMON_NOMINAL}|{_AUTO_PERSONAL_READER})" if current else _AUTO_COMMON_NOMINAL
    reader = rf"(?:\s+(?P<reader>{_AUTO_PERSONAL_READER}))?" if current else ""
    subject = lazy_compile(
        rf"(?:{determiner}\s+)?(?P<noun>{head})"
        rf"(?:\s+(?P<complement>{_AUTO_OF_PHRASE}))?(?P<qualifier>{qualifier})?{reader}"
        rf"(?={_AUTO_CONJUNCTION.pattern}|$)", re.I)
    manner_part = (
        rf"(?:\s+(?:{_AUTO_READING_CONTENT}\s+)?(?P<manner>{manner}))?"
        if bound else rf"(?:\s+(?P<manner>{manner}))?"
    )
    statement = (
        # The subject can hold spaces, but inside a run of them the verb was already tried (#3926).
        rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)(?:(?<!\s)|(?=\s\S))"
        rf"(?:\s+both)?(?P<adverbs>{_AUTO_ADVERBS})(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?"
        rf"\s+(?P<verb>{_AUTO_DISPLAY_VERB}){manner_part}")
    lead = lazy_compile(rf"(?:^|[.!?;,:])\s*{statement}\s*(?:[:,=]\s*)?$", re.I)
    tail = lazy_compile(rf"^\s*(?:,\s*)?{statement}(?=\s*[.!?;]|\s*$)", re.I)
    sound_adv = (
        rf"(?:{_AUTO_MODIFIER}|never|soon|seldom|already|no\s+longer|just|only|even)"
        if bound else rf"(?:{_AUTO_MODIFIER}|never|soon)"
    )
    sound = lazy_compile(
        rf"^(?P<placement>{qualifier})?\s+(?:{sound_adv}\s+){{0,2}}"
        rf"(?P<verb>{finite_predicate})\b", re.I)
    inverted = audible_location = None
    if reader_event:
        audible_location = lazy_compile(
            rf"^\s+{location}(?:\s+{location}){{0,2}}(?=\s*(?:[.!?;,]|$)|"
            r"\s+(?:but|and|until|as|while|when|before|after|where|though|because)\b)", re.I)
        inverted = lazy_compile(
            rf"^\s*(?:,\s*)?(?P<verb>reads?){manner_part}\s+"
            rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)(?:(?<!\s)|(?!\s))(?=\s*[.!?;]|\s*$)", re.I)
    return _AutoReadingGrammar(lead, tail, subject, sound, inverted, audible_location)


_AUTO_VOICED_MANNER = r"aloud|out\s+loud|(?:into|over|through)\s+(?:the|a)\s+microphone"
_AUTO_SOUND_FINITE = rf"{_AUTO_FINITE_VERB}|fade|die|stop|reverberate|resound"
_AUTO_SILENT_MANNER = r"silently|in\s+silence|to\s+(?:themselves|himself|herself)"
_AUTO_BOUND_SILENT_MANNER = rf"{_AUTO_SILENT_MANNER}|to\s+(?:myself|yourself|ourselves|itself)"
_AUTO_SOUND_AUXILIARY = (
    rf"{_AUTO_AUXILIARY}|cannot|did|does|do|have|should|need|"
    r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t"
)
_AUTO_NEGATED_PREDICATE = r"(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)"
_AUTO_BOUND_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|"
    rf"{_AUTO_NEGATED_PREDICATE}|[a-z]+ed{_AUTO_BOUND_PREDICATE_LOOKAHEAD}"
)
_AUTO_SOUND_LEXICAL_VERB = rf"(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|make|[a-z]+ed)"
_AUTO_LEXICAL_SOUND_COMPLEMENT = (
    rf"(?:(?!\s+(?:and|or)\b){_AUTO_BOUND_PREDICATE_LOOKAHEAD}|"
    rf"(?=\s+{_AUTO_SPATIAL_MODIFIER}\s+(?:before|after|as)\b))"
)
# In "faded and died away" both verbs govern a clause. In "lost and
# found counter" the second word still needs its noun head.
_AUTO_COORDINATED_SOUND_PREDICATE = (
    rf"(?=\s+(?:and|or)\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:{_AUTO_SOUND_AUXILIARY}\b|{_AUTO_SOUND_LEXICAL_VERB}\b{_AUTO_LEXICAL_SOUND_COMPLEMENT}))"
)
_AUTO_READER_EVENT_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_NEGATED_PREDICATE}|"
    rf"{_AUTO_SOUND_LEXICAL_VERB}(?:{_AUTO_LEXICAL_SOUND_COMPLEMENT}|{_AUTO_COORDINATED_SOUND_PREDICATE})"
)
# Require a predicate and its complement at the end of the sound clause.
# A bare verb-shaped modifier still needs a noun ("the old rose garden").
_AUTO_SOUND_CLAUSE_END = (
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_BOUND_SINGLE_PREPS}|for|as|until|while|when|before|after|and|but|"
    r"that\s+(?:day|night|morning|afternoon|evening))\b)"
)
_AUTO_SOUND_DEGREE = r"(?:(?:very|too|so|much|more|less|rather|quite|almost|[a-z]+ly)\s+){0,2}"
_AUTO_SOUND_STATE = (
    r"(?:silent|quiet|still|faint|dim|weak|strong|loud|soft|clear|distant|flat|hollow|"
    r"dead|cold|harsh|low|high|[a-z]+(?:er|est|ible|able|less|ful|ous|ish))"
)
_AUTO_SOUND_FREQUENCY = rf"(?:once|twice|thrice|(?:\d+|{'|'.join(sorted(_NUMBER_WORDS))}|several|many)\s+times)"


def _get_auto_frequency_predicate(frequency_verb):
    return (
        rf"{_AUTO_READER_EVENT_FINITE}|"
        # These finite forms cannot be attributive participles before a place head.
        r"went|became|grew|seemed|"
        rf"(?:fell|fall|go|grow|become|seem|appear(?:ed)?|remain(?:ed)?|"
        rf"sound(?:ed)?|turn(?:ed)?|stay(?:ed)?)\s+{_AUTO_SOUND_DEGREE}{_AUTO_SOUND_STATE}{_AUTO_SOUND_CLAUSE_END}|"
        rf"{frequency_verb}\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}"
    )


_AUTO_ADJACENT_FINITE = _get_auto_frequency_predicate(_AUTO_SOUND_LEXICAL_VERB)
_AUTO_GROUNDED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT})|{_AUTO_SOUND_LEXICAL_VERB})")
# A matrix sound verb can govern a frequency even after a landmark.
# Instrument and agent phrases can instead attach to a participle on that landmark.
_AUTO_SOUND_PAST = r"(?:bounced|drifted|travelled|traveled|carried|echoed|ricocheted|ricochetted|floated|rolled)"
_AUTO_SCOPED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|{_AUTO_SOUND_PAST})|{_AUTO_SOUND_LEXICAL_VERB})")
_AUTO_LANDMARK_PARTICIPLE = lazy_compile(
    rf"^(?!(?:{_AUTO_SOUND_PAST}|{_AUTO_BOUND_PAST_IRREGULAR})\b)[a-z]+ed\s+(?:by|with)\s+(?:[\w'-]+\s+){{1,5}}{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
# Sound and manner complements support a matrix predicate. A passive
# landmark such as "the screen carried by a porter" licenses a local agent.
_AUTO_SOUND_ADJUNCT = lazy_compile(
    rf"^(?:swelled|pulsed|throbbed|vibrated|reverberated|resounded|faded|rumbled)\s+"
    rf"(?:by\s+(?:degrees|stages)|with\s+(?:[\w'-]+\s+){{0,4}}"
    rf"(?:rumble|throb|beat|roar|hum|rhythm|pulse|force|intensity|volume|strength|speed))"
    rf"\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_CARRIED_LANDMARK = lazy_compile(
    rf"^carried\s+by\s+(?:an?|the)\s+(?:[\w'-]+\s+){{0,2}}"
    rf"(?:caretaker|porter|guard|worker|bearer|watchman)\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_READING_GRAMMARS = {
    CLAUSE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_CLAUSE_PREPS, _AUTO_VOICED_MANNER, _AUTO_SOUND_FINITE),
    READING_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_READING_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_SILENT_MANNER}",
        rf"{_AUTO_SOUND_FINITE}|(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)|"
        r"cannot|did|does|do|have|should|need|"
        r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t", current=True),
    # A word in a location can look exactly like a past or present verb.
    # Require a right complement for lexical predicates, including irregulars.
    READER_EVENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_READER_EVENT_FINITE, current=True, bound=True, reader_event=True),
    ADJACENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_ADJACENT_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    REFERENCE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_GROUNDED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    True: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_SCOPED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    BOUND_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_BOUND_FINITE, current=True, bound=True),
}
_AUTO_READING_GRAMMARS[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIME_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[EVENT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[True]

_AUTO_COLLECTIVE_HEADS = frozenset({"board", "court", "panel", "press"})
_AUTO_MATERIALS = frozenset({"brass", "bronze", "copper", "iron", "metal", "steel", "stone", "wood", "wooden"})
_AUTO_VOICE_SUBJECT = lazy_compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:crackl(?:e|ed)|echo(?:ed)?|rang|resound(?:ed)?|reverberat(?:e|ed))\b", re.I)


_AUTO_DISPLAY_MATERIALS = _AUTO_MATERIALS | frozenset({
    "aluminum", "aluminium", "birch", "cardboard", "cedar", "chalk", "cherry", "cork", "glass",
    "mahogany", "maple", "marble", "oak", "pine", "plastic", "plywood", "slate", "teak", "walnut",
})
_AUTO_DISPLAY_MODIFIERS = {"notice", "bulletin", "message", "display", "information", "sign", "score"}
_AUTO_BOUND_DISPLAY_MODIFIERS = _AUTO_DISPLAY_MODIFIERS | frozenset({
    "warning", "announcement", "directory", "schedule", "timetable", "menu", "posting",
})
_AUTO_READER_NOUNS = _HUMAN_ROLE_NOUNS | {"reader", "member", "examiner", "governor", "director", "trustee", "delegate"}
_AUTO_GROUP_READERS = _AUTO_COLLECTIVE_HEADS | {"assembly", "committee", "council", "jury", "team", "choir", "they", "we"}
_AUTO_BOUND_READER_NOUNS = _AUTO_READER_NOUNS | frozenset({
    "actor", "actress", "alderman", "auditor", "author", "candidate", "captain", "chair",
    "chairman", "chairwoman", "councillor", "councilor", "dancer", "dean", "elder", "envoy",
    "fellow", "guide", "herald", "host", "jurist", "leader", "listener", "marshal", "master",
    "messenger", "minister", "moderator", "monitor", "narrator", "observer", "official",
    "onlooker", "panelist", "participant", "performer", "player", "poet", "preacher",
    "president", "proctor", "rector", "referee", "representative", "reviewer", "secretary",
    "senator", "sentinel", "speaker", "supervisor", "traveler", "traveller", "umpire",
    "viewer", "volunteer", "voter", "writer", "youth",
})
_AUTO_BOUND_GROUP_READERS = _AUTO_GROUP_READERS | frozenset({
    "audience", "band", "cast", "chorus", "class", "clergy", "club", "company", "congregation",
    "couple", "crew", "crowd", "ensemble", "everybody", "everyone", "faculty", "family",
    "fellowship", "group", "guild", "orchestra", "others", "pair", "party", "quartet", "quorum",
    "senate", "squad", "staff", "synod", "trio", "troupe", "troop", "union", "vestry", "voices",
    "them", "their", "us", "our",
})
_AUTO_BOUND_ALL_READER_WORDS = _AUTO_BOUND_READER_NOUNS | _AUTO_BOUND_GROUP_READERS
_AUTO_VOICE_CONFIRMATION = lazy_compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_MODIFIER}\s+)?audible|(?:could|can)\s+(?:{_AUTO_MODIFIER}\s+)?be\s+heard|"
    r"carr(?:y|ied)|travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))"
    rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}(?=\s*(?:[.!?;]|$)|\s+(?:{_AUTO_CLAUSE_PREPS}|beyond)\b)", re.I)
_AUTO_SEPARATE_TIME = lazy_compile(r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|the next (?:day|morning|evening))\b", re.I)
_AUTO_BOUND_SEPARATE_TIME = lazy_compile(
    r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|"
    r"(?:the\s+(?:next|following)|that|all)\s+(?:day|morning|afternoon|evening|night|week)|"
    r"(?:in\s+the\s+(?:morning|afternoon|evening)|at\s+(?:dawn|dusk|noon|midnight|night|vespers|matins)))\b", re.I)
_AUTO_SILENCE_CONFIRMATION = lazy_compile(
    r"^\s*(?:they|(?:each|every)\s+(?:member|reader)|(?:all|the)\s+members)\s+"
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:entirely\s+)?silent|"
    rf"read\s+(?:{_AUTO_SILENT_MANNER})|(?:did\s+not|didn['’]t)\s+(?:speak|utter\s+a\s+word))"
    r"(?=\s*(?:$|,)|\s+(?:during|throughout|while|as)\b)", re.I)

_AUTO_POS_VOICE_ADV = r"(?!(?:not|never|only|later|earlier|previously|eventually|subsequently|afterwards?|then)\b)[\w’'-]+ly"
_AUTO_VOICE_ACTION = (
    rf"(?:{_AUTO_POS_VOICE_ADV}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible|"
    rf"(?:could|can)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?be\s+heard|"
    rf"carr(?:y|ied)(?:\s+{_AUTO_READING_CONTENT})?|"
    r"travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))\b"
)
_AUTO_SILENCE_ACTION = (
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:(?:entirely|completely|totally|strictly|utterly|wholly|perfectly|absolutely)\s+)?silent|"
    rf"read(?:\s+{_AUTO_READING_CONTENT})?\s+(?:{_AUTO_BOUND_SILENT_MANNER})|"
    r"(?:did\s+not|didn['’]t)\s+(?:speak|say\s+a\s+word|utter\s+a\s+word|make\s+a\s+sound)|"
    r"made\s+no\s+sound|said\s+nothing|uttered\s+(?:nothing|no\s+word|not\s+a\s+word))\b"
)
_AUTO_NEG_SILENCE_ACTION = (
    r"(?:spoke|uttered\s+a\s+word|said\s+a\s+word|made\s+a\s+sound)\b"
)
_AUTO_BOUND_VOICE_CONFIRM = lazy_compile(
    rf"^\s*(?:(?P<pron>their)\s+(?:own\s+)?voices|"
    rf"(?:(?:all|the)\s+)?(?P<num>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:(?:all\s+)?the\s+)?(?:(?P<owner_head>[\w’'-]+)\s+of\s+(?:the\s+)?)?"
    rf"(?P<owner_noun>[\w’'-]+?)(?:[’']s|[’'])\s+(?:own\s+)?voices|"
    rf"(?:the\s+)?voices\s+of\s+(?:(?:all\s+)?the\s+)?(?P<owner_of>[\w’'-]+))\s+"
    + _AUTO_VOICE_ACTION, re.I)
_AUTO_BOUND_SILENCE_CONFIRM = lazy_compile(
    r"^\s*(?:(?P<pron>they)|"
    r"(?:each|every|all)\s+of\s+(?:the\s+)?(?P<owner_part>[\w’'-]+)|"
    r"(?:each|every)\s+(?:single\s+)?(?P<owner_each>[\w’'-]+)(?:\s+(?:member|reader))?|"
    r"(?:all\s+(?:the\s+)?|the\s+)(?P<owner_group>[\w’'-]+)(?:\s+themselves)?)\s+"
    + _AUTO_SILENCE_ACTION, re.I)
_AUTO_BOUND_NEG_SILENCE_CONFIRM = lazy_compile(
    r"^\s*(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner_of>[\w’'-]+))|"
    r"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<owner_no>[\w’'-]+))\s+"
    + _AUTO_NEG_SILENCE_ACTION, re.I)
_AUTO_EVENT_OR_TIME_NOUNS = frozenset({
    "hymn", "song", "anthem", "psalm", "carol", "ballad", "aria", "melody", "tune", "verse",
    "chant", "liturgy", "prayer", "sermon", "homily", "service", "mass", "vespers", "matins",
    "rehearsal", "practice", "performance", "concert", "recital", "ceremony", "funeral",
    "wedding", "meeting", "session", "hearing", "trial", "debate", "argument", "discussion",
    "conversation", "talk", "speech", "address", "lecture", "toast", "dinner", "supper",
    "breakfast", "lunch", "banquet", "feast", "meal", "party", "reception", "gathering",
    "walk", "ride", "journey", "trip", "march", "procession", "morning", "afternoon",
    "evening", "night", "dawn", "dusk", "noon", "midnight", "day", "week", "hour", "minute",
    "moment", "laughter", "applause", "singing", "chanting", "cheering", "shouting", "music",
    "play", "act", "scene", "show", "game", "match", "race", "break", "intermission", "pause",
    "recess", "chorus", "closing",
})
_AUTO_CONFIRM_ADV = lazy_compile(
    rf"^(?:{_AUTO_POS_VOICE_ADV}|together|in\s+(?:unison|chorus|silence)|without\s+a\s+sound)\b", re.I)
_AUTO_CONFIRM_LOC_PREPS = (
    rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_READING_PREPS}|"
    r"around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down)"
)
_AUTO_CONFIRM_LOC_WORD = rf"(?!(?i:{_AUTO_CONFIRM_LOC_PREPS}|between|while|when|as|during|throughout|and|but|or|for|before|after|until|about)\b){_AUTO_CLAUSE_WORD}"
_AUTO_CONFIRM_LOC_NP = rf"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_CONFIRM_LOC_WORD}){{0,3}}"


def _compile_auto_confirmation_location(nominal):
    return lazy_compile(
        rf"^(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}"
        rf"(?:between\s+{nominal}\s+and\s+{nominal}|"
        rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:{nominal}(?:\s+of\s+{nominal})?|"
        r"him|her|them|it|us|me|above|below|outside|inside|upstairs|downstairs|behind|within)|"
        r"above|below|outside|inside|overhead|nearby)\b", re.I)


_AUTO_CONFIRM_LOCATION = _compile_auto_confirmation_location(_AUTO_CONFIRM_LOC_NP)
# "the winding corridor" has a nominal head; "the foyer counting coins"
# can introduce a different act after that head.
_AUTO_READING_LOC_WORD = rf"(?!(?:[a-z]{{3,}}ing|later|earlier|then|afterwards?)\b){_AUTO_CONFIRM_LOC_WORD}"
_AUTO_READING_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}}")
# An -ing compound can follow prenominal adjectives. Once a noun head
# intervenes, leave a trailing participial event for the remainder check.
_AUTO_LOCATION_ADJECTIVE = (
    r"(?:big|small|large|little|long|short|tall|low|high|wide|narrow|deep|shallow|"
    r"new|old|ancient|empty|open|closed|wooden|metal|stone|main|upper|lower|"
    r"north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?|first|last|red|green|blue|black|white|gray|grey|painted|polished|[a-z]+ly)"
)
_AUTO_ADJACENT_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+(?:(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{1,3}}[a-z]+ing\s+{_AUTO_READING_LOC_WORD}|"
    rf"{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}})")
_AUTO_CONFIRM_READING_PP = lazy_compile(
    r"^(?:during|throughout)\s+(?:the|this|that)\s+(?:reading|announcement|warning|notice|passage)\b", re.I)

def _compile_auto_reading_subordinate(subject):
    return lazy_compile(
        r"^(?:,\s*)?(?:while|as|when)\s+"
        rf"(?:(?P<sub_subj>{subject})\s+reads?|reading)"
        rf"(?:\s+(?:through|over|out))?(?:\s+{_AUTO_READING_CONTENT})?"
        r"(?:\s+(?:together|aloud|silently|in\s+unison|in\s+silence|slowly|carefully|quietly|softly|clearly))?\b", re.I)


_AUTO_CONFIRM_READING_SUB = _compile_auto_reading_subordinate(r"they|(?:the\s+)?[\w’'-]+")
_AUTO_CONFIRM_FOLLOWUP = lazy_compile(
    r"(?:^|\s+)and\s+(?:then\s+)?(?:fell\s+silent|stopped|faded(?:\s+away)?|died\s+away|"
    r"(?:marked|signed|noted|initialed|initialled|folded|lowered|closed|filed|passed|returned|checked)\b[^;!?]*)$", re.I)
_AUTO_COORDINATED_PAIR = lazy_compile(
    r"\b(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<a>[\w’'-]+)\s+and\s+"
    r"(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<b>[\w’'-]+)\b", re.I)
_AUTO_OTHER_RIVAL = lazy_compile(r"\bother\s+(?P<word>[\w’'-]+)\b", re.I)


# Keep the complete owner apart from the predicate. Both possessive orders and
# silence clauses bind against the same qualified reader descriptions.
_AUTO_READER_WORD = r"[\w’-]+"
_AUTO_OWNER_NP = rf"{_AUTO_READER_WORD}(?:\s+{_AUTO_READER_WORD}){{0,3}}?"
_AUTO_READER_PLACE = rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:the\s+|an?\s+)?{_AUTO_OWNER_NP}"
_AUTO_OWNER = rf"{_AUTO_OWNER_NP}(?:\s+of\s+(?:the\s+)?{_AUTO_OWNER_NP})?(?:\s+{_AUTO_READER_PLACE})?"
_AUTO_OWNER_READING_SUB = _compile_auto_reading_subordinate(rf"(?:the\s+)?{_AUTO_OWNER}")
_AUTO_OWNER_VOICE = lazy_compile(
    rf"^(?:(?P<pron>his|her|their|our|my|your)\s+(?:own\s+)?voices?|"
    rf"(?:(?:all|the)\s+)?(?P<number>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:the\s+)?(?P<possessor>{_AUTO_OWNER})(?:['’]s|['’])\s+(?:own\s+)?voices?|"
    rf"(?:the\s+)?voices?\s+of\s+(?:the\s+)?(?P<owner>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_VOICE_ACTION})", re.I)
_AUTO_OWNER_SILENCE = lazy_compile(
    rf"^(?:(?P<pron>he|she|they|we|you|I)|(?:(?:each|all|every)\s+of\s+(?:the\s+)?|"
    rf"(?:each|every)\s+(?:single\s+)?|all\s+(?:the\s+)?|the\s+)?"
    rf"(?P<owner>{_AUTO_OWNER})(?:\s+(?:member|reader|themselves))?)\s+"
    rf"(?P<action>{_AUTO_SILENCE_ACTION})", re.I)
_AUTO_OWNER_NEG_SILENCE = lazy_compile(
    rf"^(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner>{_AUTO_OWNER}))|"
    rf"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<member>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_NEG_SILENCE_ACTION})", re.I)
_AUTO_AUDIBLE_CONTENT = lazy_compile(
    rf"^{_AUTO_READING_CONTENT}\s+(?:were|was|are|is)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible\b", re.I)
_AUTO_SAME_READING_PP = lazy_compile(
    rf"{_AUTO_CONFIRM_READING_PP.pattern}(?:\s+of\s+{_AUTO_READING_CONTENT})?", re.I)
_AUTO_READING_TIME = lazy_compile(
    r"^(?:that\s+(?:day|morning|afternoon|evening|night)|in\s+the\s+(?:morning|afternoon|evening)|"
    r"at\s+(?:dawn|dusk|noon|midnight|night))\b", re.I)
_AUTO_READING_REFERENCE = lazy_compile(rf"\b{_AUTO_READING_CONTENT}\b", re.I)


def _is_auto_reading_reference(phrase, grounded):
    for match in _AUTO_READING_REFERENCE.finditer(phrase):
        words = match[0].casefold().split()
        if grounded and words[0] in {"this", "these", "that", "those"}:
            if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and any(word in {"separate", "distinct", "alternative", "alternate", "unrelated", "subsequent"}
                                        for word in words[1:-1]):
                return False
            continue
        if len(words) == 3 and words[1] not in {
                "printed", "written", "quoted", "displayed", "spoken", "same", "very", "exact"}:
            return False
    return True


_AUTO_REFERENCE_OBJECT = lazy_compile(rf"\b{_AUTO_READING_CONTENT}$", re.I)
_AUTO_AMBIENT_CLAUSE = lazy_compile(
    r"^(?:as|while)\s+(?:the\s+)?(?:music|bells?|thunder)\s+(?:played|rang|sounded|continued|echoed)$", re.I)
_AUTO_READER_MODIFIERS = lazy_compile(
    rf"\b(?:the|an?|these|those|other)\s+((?:(?!{_AUTO_BOUND_PREPS}\b|the\b|and\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})$", re.I)
_AUTO_READER_QUALIFIER = lazy_compile(rf"^\s*({_AUTO_READER_PLACE})(?=\s*$|\s*[,;.!?]|\s+(?:"
                                     rf"{_AUTO_BOUND_FINITE}|sat|sang|{_AUTO_BOUND_PREPS})\b)", re.I)
_AUTO_OWNER_PARTS = lazy_compile(rf"(?P<noun>{_AUTO_OWNER_NP})(?:\s+(?P<place>{_AUTO_READER_PLACE}))?", re.I)


_AUTO_READER_PRONOUNS = {
    "she": "she", "her": "she", "he": "he", "his": "he", "they": "they", "them": "they", "their": "they",
    "we": "we", "our": "we", "i": "i", "my": "i", "you": "you", "your": "you",
}


class _AutoReader(NamedTuple):
    head: str
    modifiers: tuple[str, ...]
    place: str


def _get_auto_reader(noun, qualifier=""):
    description = _AUTO_OWNER_PARTS.fullmatch(noun)
    if description and description["place"]:
        noun, qualifier = description["noun"], description["place"]
    words = noun.casefold().replace(" of the ", " of ").split()
    placement = _AUTO_READER_QUALIFIER.match(qualifier)
    return _AutoReader(_auto_bound_stem(words[-1]), tuple(words[:-1]),
                       " ".join(placement[1].casefold().split()) if placement else "")


def _matches_auto_reader(reference, actor):
    return (reference.head == actor.head
            and (not reference.modifiers or reference.modifiers == actor.modifiers)
            and (not reference.place or reference.place == actor.place))


_AUTO_DISTINCT_READER_PREFIX = lazy_compile(
    rf"\b{_AUTO_DISTINCT_READER}\s+(?P<modifiers>(?:(?!(?:the|an?|and|of|{_AUTO_BOUND_PREPS})\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})(?P<group>of\s+(?:the\s+)?)?$", re.I)


def _get_auto_reader_rivals(text, readers, plural, *, voices_carry_reading, distinct_readers=None):
    rivals = set()
    for clause in re.split(r"[.!?;]", text):
        # A preceding quote's reporting tag identifies that utterance's speaker.
        if _AUTO_REPORTING_CLAUSES[True][0].fullmatch(clause.strip()):
            continue
        pair = _AUTO_COORDINATED_PAIR.search(clause)
        coordinated = pair and all(_is_auto_human_or_name_token(pair[k]) for k in ("a", "b"))
        for token in re.finditer(r"[\w’'-]+", clause):
            word = token[0]
            if not (_is_auto_bound_reader_group(word.casefold())
                    or ((not plural or coordinated) and _is_auto_human_or_name_token(word))):
                continue
            if distinct_readers is not None and word.casefold() in {"another", "one", "other"}:
                continue
            if word.casefold() in {"the", "a", "an"}:
                continue
            left, right = clause[:token.start()], clause[token.end():]
            desc = _AUTO_READER_MODIFIERS.search(left)
            introduced = distinct_readers is not None and _AUTO_DISTINCT_READER_PREFIX.search(left)
            modifiers = desc[1] if desc else ""
            if introduced:
                modifiers = introduced["modifiers"] if not introduced["group"] else ""
            elif desc and desc[0].casefold().startswith("other "):
                modifiers = "other " + modifiers
            actor = _get_auto_reader(modifiers + word, right)
            if actor in readers and not (introduced or (distinct_readers and actor in distinct_readers)):
                continue
            if voices_carry_reading and not introduced:
                posture = re.match(r"\s+(?:sat|stood|waited)\s+silently\s+", right, re.I)
                if posture and _AUTO_READING_LOCATION.fullmatch(right[posture.end():].strip()):
                    continue
            rivals.add(actor)
    return rivals


_AUTO_PHYSICAL_ATTACHMENT = lazy_compile(
    rf"^(?:{_AUTO_MODIFIER}\s+)?(?:mounted|bolted|nailed|riveted|screwed|glued|welded|affixed|fastened|propped)\b", re.I)


def _is_auto_display_subject(subject, verb, policy):
    if subject.groupdict().get("reader"):
        return False  # A fronted object like "the notice she read" belongs to this reader.
    noun = subject["noun"].casefold().split()
    head = noun[-1]
    displayed = verb.startswith("display")
    collective = (_canonical_role_stem(head, _AUTO_COLLECTIVE_HEADS)
                  if policy in _AUTO_READING_POLICIES else head)
    if collective in _AUTO_COLLECTIVE_HEADS:
        if (policy in _AUTO_READER_EVENT_POLICIES and collective in {"panel", "board"}
                and _AUTO_PHYSICAL_ATTACHMENT.match((subject["qualifier"] or "").strip(" ,"))):
            return True
        complement = (subject["complement"] or "").casefold().split()
        if policy in _AUTO_BOUND_POLICIES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or _AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                        or _AUTO_BOUND_DISPLAY_MODIFIERS.intersection(noun[:-1]))
        elif policy == READING_AUTO_QUOTE_ROLES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or (not complement and (_AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                                                or _AUTO_DISPLAY_MODIFIERS.intersection(noun[:-1]))))
        else:
            physical = _AUTO_MATERIALS.intersection(noun[:-1]) or _AUTO_MATERIALS.intersection(complement[-1:])
        return bool(physical or (collective == "panel" and not complement and displayed))
    if policy in _AUTO_BOUND_POLICIES and head.endswith(("board", "boards")):
        prefix = head.removesuffix("s").removesuffix("board").rstrip("-")
        if prefix in (_AUTO_DISPLAY_MATERIALS | _AUTO_BOUND_DISPLAY_MODIFIERS | {"black", "white"}):
            return True
    return (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or (displayed and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))


def _is_auto_reader_group(head):
    return (_matches_noun_set(head, _AUTO_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_READER_NOUNS)))


def _is_auto_bound_reader_group(head):
    return (_matches_noun_set(head, _AUTO_BOUND_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_BOUND_READER_NOUNS)))


def _auto_bound_stem(word):
    cleaned = word.strip(".,;:!?\"'’()").casefold()
    if not cleaned:
        return ""
    stem = _canonical_role_stem(cleaned, _AUTO_BOUND_ALL_READER_WORDS)
    if stem:
        return stem
    if cleaned.endswith("ies") and len(cleaned) > 3:
        return cleaned[:-3] + "y"
    if cleaned.endswith("s") and len(cleaned) > 3:
        return cleaned[:-1]
    return cleaned


def _is_auto_human_or_name_token(word):
    cleaned = word.strip(".,;:!?\"'’()")
    if not cleaned:
        return False
    if _matches_noun_set(cleaned.casefold(), _AUTO_BOUND_READER_NOUNS):
        return True
    return (_is_valid_proper_name_words([cleaned])
            and cleaned.casefold() not in _INANIMATE_WRITTEN_SOURCE_NOUNS
            and cleaned.casefold() not in _LOCAL_OBJECT_ANCHOR_NOUNS)


def _find_competing_groups(text, subject_stems):
    """Return (has_competing_group, same_stem_rivals) from qualifier or prior text."""
    has_rival = False
    same_stem_rivals = set()
    if not text:
        return has_rival, same_stem_rivals
    for match in _AUTO_OTHER_RIVAL.finditer(text):
        stem = _auto_bound_stem(match["word"])
        if stem in subject_stems:
            has_rival = True
            same_stem_rivals.add(stem)
    for raw in re.findall(r"[\w’'-]+", text):
        token = raw.casefold()
        if not _is_auto_bound_reader_group(token):
            continue
        stem = _auto_bound_stem(token)
        if stem not in subject_stems:
            has_rival = True
    for pair in _AUTO_COORDINATED_PAIR.finditer(text):
        if _is_auto_human_or_name_token(pair["a"]) and _is_auto_human_or_name_token(pair["b"]):
            stems = {_auto_bound_stem(pair["a"]), _auto_bound_stem(pair["b"])}
            if not stems.issubset(subject_stems):
                has_rival = True
    return has_rival, same_stem_rivals


def _is_bound_confirmation_remainder(remainder, subject_stems, *, binds_owner=None, same_reading=False, adjacent=False, grounded=False):
    """Verify the entire rest of the confirmation sentence binds to this reading."""
    if not remainder:
        return True
    followup = _AUTO_CONFIRM_FOLLOWUP.search(remainder)
    if followup:
        tail_words = {w.casefold() for w in re.findall(r"[a-z]+", followup[0], re.I)}
        if tail_words & (_AUTO_EVENT_OR_TIME_NOUNS | {"when", "while", "during", "throughout", "later", "earlier"}):
            return False
        remainder = remainder[:followup.start()].strip()
    if not remainder:
        return True
    if binds_owner is None and _AUTO_BOUND_SEPARATE_TIME.search(remainder):
        return False
    pos = 0
    length = len(remainder)
    for _ in range(5):
        while pos < length and remainder[pos].isspace():
            pos += 1
        if pos >= length:
            return True
        chunk = remainder[pos:]
        matched = _AUTO_CONFIRM_ADV.match(chunk)
        if matched:
            pos += matched.end()
            continue
        if binds_owner and same_reading and _AUTO_READING_TIME.fullmatch(chunk):
            return True
        if binds_owner and _AUTO_AMBIENT_CLAUSE.fullmatch(chunk):
            return True
        matched = (_AUTO_SAME_READING_PP if binds_owner else _AUTO_CONFIRM_READING_PP).match(chunk)
        if matched:
            if adjacent and not _is_auto_reading_reference(matched[0], grounded):
                return False
            same_reading = True
            pos += matched.end()
            continue
        matched = (_AUTO_OWNER_READING_SUB if binds_owner else _AUTO_CONFIRM_READING_SUB).match(chunk)
        if matched:
            sub_subj = matched["sub_subj"]
            predicate = matched[0][matched.end("sub_subj"):] if sub_subj else matched[0]
            if adjacent and not _is_auto_reading_reference(predicate, grounded):
                return False
            same_reading = True
            if sub_subj and binds_owner:
                if not binds_owner(sub_subj):
                    return False
            elif sub_subj and sub_subj.casefold() != "they":
                subj_word = sub_subj.split()[-1]
                if _auto_bound_stem(subj_word) not in subject_stems:
                    return False
            pos += matched.end()
            continue
        location = _AUTO_READING_LOCATION if binds_owner else _AUTO_CONFIRM_LOCATION
        matched = (_AUTO_ADJACENT_LOCATION if adjacent else location).match(chunk)
        if matched:
            words = {w.casefold() for w in re.findall(r"[a-z]+", matched[0], re.I)}
            if words & _AUTO_EVENT_OR_TIME_NOUNS:
                return False
            pos += matched.end()
            continue
        return False
    return pos >= length


_AUTO_SMALL_COUNTS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_AUTO_ONLY_WORDS = lazy_compile(
    rf"(?:^|[.!?])\s*only\s+(?P<count>{_AUTO_READING_COUNT})\s+words\s+"
    r"(?:(?:were|are)\s+(?:printed|written|displayed)|appeared)\s+on\s+"
    r"the\s+(?:only|sole)\s+[\w-]+\s*$", re.I)
_AUTO_ONLY_CONTENT = lazy_compile(
    rf"(?:^|[.!?])\s*there\s+(?:was|is)\s+(?:just|only)\s+one\s+"
    rf"(?P<head>{_AUTO_READING_HEAD})\s+to\s+read\s*$", re.I)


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


def _is_auto_asserted_state(clause, start, end, terminator, *, qualifier_policy=False, source=None):
    """Return whether the narration itself asserts the silence at clause[start:end]."""
    if terminator == "?":
        return False
    before, after = clause[:start], clause[end:]
    if qualifier_policy:
        # Locate comma boundaries on the masked clause, but classify a report
        # with its original nested complement. Both strings use source offsets.
        source = source if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and source is not None else clause
        fronted, _, local_before = before.rpartition(",")
        if _AUTO_UNASSERTED.search(local_before):
            return False
        matrix_parts = []
        for match in re.finditer(r"[^,]+", fronted):
            seg = match[0]
            stripped = seg.strip(" \t\r\n,.;:!?")
            if not stripped:
                continue
            if _AUTO_QUALIFIER_FRONTED_ADJUNCT.match(stripped):
                report = source[match.start():match.end()].strip(" \t\r\n,.;:!?")
                if _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                    return False
                continue
            # "Mara figures just then, the radio was turned off": a fronted
            # comment clause needs no lead, and the word list below misses
            # unlisted verbs. The fresh policy asks the gate too (#2625).
            if qualifier_policy is True and _is_auto_predicate_qualifier(
                    source[match.start():match.end()].strip(" \t\r\n,.;:!?"), qualifier_policy=True):
                return False
            if _AUTO_UNASSERTED.search(seg):
                return False
            matrix_parts.append(seg)
        matrix_parts.append(local_before)
        for match in re.finditer(r",([^,]+)", after):
            report = source[end + match.start(1):end + match.end(1)].strip(" \t\r\n,.;:!?")
            if report and _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                return False
        that_scope = ",".join(matrix_parts)
    else:
        if _AUTO_UNASSERTED.search(before) or re.search(r",[^,]*" + _AUTO_UNASSERTED.pattern, after, re.I):
            return False
        that_scope = before
    for that in _AUTO_COMPLEMENT_THAT.finditer(that_scope):
        matrix = that_scope[:that.start()]
        if not _AUTO_FACTIVE_THAT.search(matrix) or _AUTO_NEGATION.search(matrix):
            return False
    return True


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


def _reject_auto_qualified_event_date(clause, mention, source):
    """Abstain when a date that makes an emission past belongs to a qualifier.

    "The radio played a warning, as the clerk said yesterday" dates the
    report, not the emission, and dropping the emission as past would force
    speech. A bare date ("Yesterday, the radio played") or one inside the
    emission's own words dates the emission. The fresh policy reads every
    other segment that carries the date with the gate (#2625 round 33).
    """
    subject = _AUTO_DEVICE_MODIFIERS.search(clause[:mention.start()])
    head = subject.start() if subject else mention.start()
    # The same dates _has_past_auto_event_date reads, at their clause offsets.
    before = re.sub(r"\bwhich\b[^,]*,", lambda relative: " " * len(relative[0]), clause[:head], flags=re.I)
    after = " " * mention.end() + _AUTO_DATE_COMPLEMENT.split(clause[mention.end():], maxsplit=1)[0]
    for following, text in ((False, before), (True, after)):
        for day in _AUTO_FRESH_PAST_DAY.finditer(text):
            start = text.rfind(",", 0, day.start()) + 1
            end = text.find(",", day.end())
            end = len(text) if end < 0 else end
            # Possessives date a noun. Comparisons and object relatives
            # can date another event, even without a relative pronoun.
            prefix = text[start:day.start()].strip()
            if (re.match(r"['’]s\b", text[day.end():], re.I)
                    or re.search(r"\b(?:than|as\s+[\w-]+\s+as)$", prefix, re.I)):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            if following and start <= mention.end():
                # In the emission's own segment, only a clause opened by a
                # qualifier or adjunct lead can carry another predicate's date.
                lead = _AUTO_QUALIFIER_SEGMENT_LEAD.search(text, mention.end(), day.start())
                if lead is None:
                    if _AUTO_REPORT_OBJECT_RELATIVE.match(prefix):
                        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                    continue
                start = lead.start()
            segment = source[start:end].strip(" \t\r\n,.;:!?")
            # A factive clause dates its own report too ("as the clerk had
            # noted the day before"), so it is a frame here (#2692, option B).
            if not _AUTO_FRESH_PAST_DAY.fullmatch(segment) and _is_auto_predicate_qualifier(
                    segment, qualifier_policy=True, factive_qualifies=True):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)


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


def _get_auto_fronted_report_span(clause, predicate_start):
    """Locate a comma-delimited report directly before the device subject."""
    comma = clause.rfind(",", 0, predicate_start)
    if comma < 0:
        return None
    subject = clause[comma + 1:predicate_start].lstrip()
    if subject and not _AUTO_DEVICE_MODIFIERS.fullmatch(subject):
        return None
    start = clause.rfind(",", 0, comma) + 1
    opener = clause[start:comma].strip()
    # The shorter list in every policy, so saved grammars replay unchanged.
    # The fresh policy never lets this span force speech (#2625 round 32).
    if re.match(r"as\s+", opener, re.I) and _AUTO_QUALIFIER_VERB.search(opener):
        return start, comma
    return None


def _is_auto_unasserted_emission(clause, event, *, source, qualifier_policy):
    if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES:
        front = _get_auto_fronted_report_span(clause, event.start())
        if front and _is_auto_predicate_qualifier(source[front[0]:front[1]], qualifier_policy=qualifier_policy):
            if qualifier_policy is True:
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            return True
    # A fronted adjunct can itself name a real event ("if during the trial
    # which the radio announced, ..."). The condition governs its main predicate.
    before = clause[:event.start()].rsplit(",", 1)[-1]
    if _AUTO_DEVICE_CONDITION.search(before):
        for relative in _AUTO_ADJUNCT_RELATIVE.finditer(clause + ","):
            if relative.end(1) <= event.start() < relative.end():
                before = clause[relative.end(1):event.start()]
                break
    # A following clause may ask its own question. Only an attached condition
    # (including one introduced directly after a comma) governs this event.
    tail = _AUTO_DATE_COMPLEMENT.split(clause[event.end():], 1)[0]
    continuation, comma, following = tail.partition(",")
    conditional = bool(_AUTO_DEVICE_CONDITION.search(before) or (comma and re.match(r"\s*had\s+", before, re.I))
                       or re.search(r"\b(?:if|unless)\b", continuation, re.I)
                       or re.match(r"\s*(?:only\s+)?(?:if|unless)\b", following, re.I))
    if conditional and qualifier_policy is True:
        # "as if on cue", "even if nobody listened", ", if the log is right" and
        # a real condition share these words. None denies the emission, so the
        # fresh policy never lets one force speech (#2625 round 33).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    return bool(_AUTO_NEGATIVE_DEVICE.search(before) or conditional)


_AUTO_QUALIFIER_OPENER = lazy_compile(
    r"(?:according\s+to|or\s+so|(?:only\s+)?(?:if|unless)|as\s+(?:if|though))\b", re.I)
_AUTO_QUALIFIER_AS_FAR_AS = lazy_compile(r"as\s+far\s+as\b", re.I)
_AUTO_QUALIFIER_AS_FAR_EPISTEMIC = lazy_compile(
    r"\b(?:know[ns]?|knew|tell|remember(?:s|ed)?|recall(?:s|ed)?|believ(?:e|es|ed)|"
    r"suspect(?:s|ed)?|understand(?:s)?|understood|see[ns]?|saw|hear[ds]?|aware)\b", re.I)
# Equative "as <adj/adv> as" introduces timing or manner rather than a report.
_AUTO_QUALIFIER_EQUATIVE_AS = lazy_compile(
    r"as\s+(?!far\s+as\b|the\b|an?\b|this\b|that\b|these\b|those\b|"
    r"my\b|your\b|his\b|her\b|its\b|our\b|their\b|"
    r"was\b|were\b|is\b|are\b|had\b|has\b|have\b)[\w'-]+\s+as\b", re.I)
# "as Tom as well as Harrow believed", "as Tom as well believed": the second
# "as" opens "as well" or "as much" rather than the standard of a comparison,
# so "Tom" is (part of) a subject, not an equative head.
_AUTO_QUALIFIER_AS_COORDINATOR = lazy_compile(r"\s+(?:well|much)\b", re.I)
_AUTO_QUALIFIER_STRANDED_PREP = lazy_compile(r"\s+(?:at|to|of|on|upon|about|for|against|with|over|by)\b", re.I)
# "as for", "as to" and "as against" set a topic or a contrast. The source
# group can name where the host claim came from, as "according to" does
# ("as per the report", "as in the clerk's account", "as of today's report",
# "as with the clerk's other claims"), so its lead cannot decide alone (#2625).
_AUTO_QUALIFIER_PREP_AS = lazy_compile(r"as\s+(?:(?P<source>per|in|of|at|with)|for|to|against)\b", re.I)
_AUTO_QUALIFIER_NON_COMMENT_LEAD = lazy_compile(
    r"(?:which|who|whom|whose|that|where|when|whenever|wherever|while|whilst|"
    r"after|before|until|till|since|once|because|although|though|whereas|even)\b", re.I)
_AUTO_QUALIFIER_FRONTED_ADJUNCT = lazy_compile(
    r"(?:as|when|whenever|while|whilst|after|before|until|till|since|once|"
    r"because|although|though|even)\b", re.I)
_AUTO_QUALIFIER_SEGMENT_LEAD = lazy_compile(
    rf"\b(?:{_AUTO_QUALIFIER_OPENER.pattern}|{_AUTO_QUALIFIER_FRONTED_ADJUNCT.pattern})", re.I)
_AUTO_QUALIFIER_HEAD_SUBORDINATOR = lazy_compile(
    r"\b(?:when|whenever|while|whilst|before|after|until|till|since|because|"
    r"although|though|if|unless|whether|whereas)\b", re.I)
_AUTO_QUALIFIER_NOUN_PREFIX = lazy_compile(
    r"(?:^|\s)(?:the|an?|this|that|these|those|my|your|his|her|its|our|their|"
    r"some|any|each|every|no|such|[\w’'-]+[’']s)\s+$", re.I)
_AUTO_QUALIFIER_CLAUSE_NEG = lazy_compile(
    r"\b(?:not|never|no\s+longer|nobody|no\s+one|none|neither|nor|no(?!\s+doubt\b)|"
    r"hardly|scarcely|(?:fail(?:s|ed)?|refus(?:e|es|ed)|unable)\s+to)\b|n[’']t\b", re.I)
_AUTO_QUALIFIER_EPISTEMIC_ADV = lazy_compile(
    r"\b(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"allegedly|reportedly|purportedly|ostensibly|mistakenly|wrongly|falsely|incorrectly)\b", re.I)
_AUTO_QUALIFIER_BARE_UNCERTAIN = lazy_compile(
    r"(?:(?:not|never)\s+(?:confirmed|verified|proved|proven|established|certain|sure)|"
    r"unconfirmed|unverified|uncertain|unclear|doubtful|questionable|"
    r"purportedly|ostensibly|rumou?red|alleged|supposed|suspected)", re.I)
_AUTO_QUALIFIER_VERB = lazy_compile(
    r"\b(?:"
    r"(?P<report>claim(?:s|ed)?|suppos(?:e|es|ed)|imagin(?:e|es|ed)|pretend(?:s|ed)?|"
    r"guess(?:es|ed)?|assum(?:e|es|ed)|believ(?:e|es|ed)|thinks?|thought|says?|said|"
    r"insist(?:s|ed)?|alleg(?:e|es|ed)|rumou?r(?:s|ed)?|argu(?:e|es|ed)|"
    r"suggest(?:s|ed)?|suspect(?:s|ed)?|speculat(?:e|es|ed)|surmis(?:e|es|ed)|"
    r"presum(?:e|es|ed)|reckon(?:s|ed)?|report(?:s|ed)?|seem(?:s|ed)?|appear(?:s|ed)?|"
    r"theori[sz](?:e|es|ed)|conjectur(?:e|es|ed)|hypothesi[sz](?:e|es|ed))|"
    r"(?P<challenge>den(?:y|ies|ied)|doubt(?:s|ed)?|disput(?:e|es|ed)|question(?:s|ed)?|"
    r"contest(?:s|ed)?|challeng(?:e|es|ed)|contradict(?:s|ed)?|refut(?:e|es|ed)|reject(?:s|ed)?)|"
    r"(?P<factive>confirm(?:s|ed)?|verif(?:y|ies|ied)|prov(?:e|es|ed)|proven|"
    r"show(?:s|ed)?|shown|establish(?:es|ed)?|record(?:s|ed)?|not(?:es|ed)|"
    r"certif(?:y|ies|ied)|demonstrat(?:e|es|ed)|attest(?:s|ed)?)|"
    r"(?P<uncertain_adj>unconfirmed|unverified|uncertain|unclear|doubtful|questionable)"
    r")\b", re.I)
# The fresh policy's report list (#2625): the reporting verbs above plus the
# public verbs of Biber (1988), as listed in Nini's Multidimensional Analysis
# Tagger, that report a statement without presupposing it and take no person
# object. Factive (admit, disclose), commissive (promise, vow), predictive
# (predict, forecast), person-object (warn, tell) and multi-sense (add,
# repeat, reply, write) verbs are left out: the Step 1 model decides them.
# Saved grammars keep _AUTO_QUALIFIER_VERB, so archived runs replay unchanged.
_AUTO_PUBLIC_REPORT_VERB = (
    r"affirm(?:s|ed)?|announc(?:e|es|ed)|assert(?:s|ed)?|boast(?:s|ed)?|comment(?:s|ed)?|"
    r"complain(?:s|ed)?|contend(?:s|ed)?|declar(?:e|es|ed)|explain(?:s|ed)?|hint(?:s|ed)?|"
    r"maintain(?:s|ed)?|mention(?:s|ed)?|proclaim(?:s|ed)?|protest(?:s|ed)?|remark(?:s|ed)?|"
    r"stat(?:e|es|ed)|swear(?:s)?|swore|sworn|testif(?:y|ies|ied)")
_AUTO_FRESH_QUALIFIER_VERB = lazy_compile(_AUTO_QUALIFIER_VERB.pattern.replace(
    "(?P<report>", f"(?P<report>{_AUTO_PUBLIC_REPORT_VERB}|", 1), re.I)
_AUTO_QUALIFIER_ADJUNCT_PIECE = (
    r"(?:"
    r"(?:earlier|later|then|now|once|still|already|recently|yesterday|today|tonight|"
    r"beforehand|afterwards?|here|there|too|also|indeed|widely|openly|privately|"
    r"quietly|briefly|wrongly|falsely|mistakenly|incorrectly|apparently|supposedly|"
    r"allegedly|reportedly|perhaps|so\s+far|"
    r"at\s+(?:first|all|least|once|noon|midnight|dawn|dusk)|"
    r"at\s+(?:the|that)\s+(?:time|moment|point|hour|meeting|hearing|trial|reading)|"
    r"on\s+(?:that|the)\s+(?:day|morning|evening|night|occasion)|"
    r"for\s+(?:a\s+(?:while|moment|time)|days|hours|minutes|weeks|years|some\s+time)|"
    r"by\s+(?:then|noon|midnight|now))|"
    r"(?:by|to)\s+(?:(?:the|an?|this|that|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}(?:no\s+one|[\w’'-]+)|"
    r"(?:in|during|before|after|since|from|until|till|over|throughout|within)\s+"
    r"(?:(?:the|an?|this|that|these|those|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+"
    r")"
)

# A measure needs a temporal head: "a second earlier" leaves the report's
# object open, whereas "a second code earlier" supplies that object.
_AUTO_REPORT_TIME = (
    rf"(?:(?:(?:only|just|about|nearly|almost)\s+)?{_DURATION}\s+"
    r"(?:ago|before|after|earlier|later|previously|afterwards?)|"
    r"(?:just|right|only|even)\s+(?:then|now|today|yesterday|tonight)|"
    r"(?:shortly|immediately|long|much|slightly|a\s+little)\s+(?:before|after|earlier|later)|"
    r"(?:last|this|that|the\s+(?:previous|following))\s+(?:very\s+)?"
    r"(?:morning|afternoon|evening|night|week|month|year))"
)


# Fresh policy builds its past-day tails from _AUTO_FRESH_PAST_DAY (single source,
# Rule 15) so a past date can never both date an emission and look like the
# report verb's overt object (#2625 round 34). Saved grammars keep _AUTO_REPORT_TIME.
# A short adjunct may come before the past day: a preposition and up to two
# words ("at 5 p.m. yesterday", "at six last night") or an -ly adverb ("loudly
# yesterday"). A clock time or an adverb then cannot make the past day look
# like part of the verb's object, while "said the code the day before" keeps
# its object (#2691).
_AUTO_PAST_DAY_ADJUNCT = rf"(?:(?:{_AUTO_BOUND_SINGLE_PREPS})\s+(?:[\w.’'-]+\s+){{0,2}}|[\w’'-]+ly\s+)"
_AUTO_FRESH_REPORT_TIME = rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_PAST_DAY_ADJUNCT}?(?:{_AUTO_FRESH_PAST_DAY.pattern}))"


def _compile_auto_qualifier_tail(adjunct):
    return lazy_compile(
        rf"^(?:\s+to\s+(?:have\s+)?(?:know[ns]?|verif(?:y|ied)|confirm(?:ed)?|prov(?:e|ed|en)|"
        rf"believ(?:e|ed)|suspect(?:ed)?|remember(?:ed)?|recall(?:ed)?|seen|heard|witnessed))?"
        rf"(?:\s+{adjunct}){{0,2}}\s*$", re.I)


_AUTO_TIMED_QUALIFIER_TAIL = _compile_auto_qualifier_tail(rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_QUALIFIER_ADJUNCT_PIECE})")
_AUTO_QUALIFIER_TAILS = {
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES: _compile_auto_qualifier_tail(_AUTO_QUALIFIER_ADJUNCT_PIECE),
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    MATRIX_REPORT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    True: _compile_auto_qualifier_tail(
        rf"(?:{_AUTO_FRESH_REPORT_TIME}|(?:in|during|from)\s+\d+\s*–\s*\d+|{_AUTO_QUALIFIER_ADJUNCT_PIECE})"),
}

# Read the finite matrix predicate from the left. Once its subject and verb
# are accounted for, the existing tail grammar decides whether its object
# is open. The spelling or length of an embedded subject is immaterial.
_AUTO_REPORT_GOVERNOR = lazy_compile(rf"\b(?:{_AUTO_QUALIFIER_VERB.pattern}|{_HISTORY_PAST_VERB})\b", re.I)
# A restrictive relative in the matrix subject has its own finite head.
# Once its predicate and object are complete, the matrix report can follow.
_AUTO_REPORT_RELATIVE_HEAD = lazy_compile(
    rf"\b(?:(?i:who|whom|that)(?:\s+{_CLAUSE_SUBJECT})?|"
    rf"(?i:which|whose)(?:\s+{_AUTO_CLAUSE_NOMINAL})?)"
    rf"(?:\s+(?i:{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}))*\s+$")
_AUTO_REPORT_NOMINAL_LEAD = lazy_compile(
    rf"{_AUTO_DETERMINER}\s+(?:{_AUTO_MODIFIER}\s+)*$", re.I)
_AUTO_REPORT_ADVERB = rf"(?:{_AUTO_MODIFIER}|very|too|so|much|more|less|most|least|rather|quite|well|all|never)"
_AUTO_REPORT_PARTICIPLE = rf"(?:[\w’'-]+ed|{_AUTO_IRREGULAR_PARTICIPLE})"
_AUTO_REPORT_NOUN = (
    rf"(?!(?:{_AUTO_REPORT_DET}|{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    rf"who|whom|whose|which|and|but|or|of|that|just|earlier|later|yesterday|today|tonight|"
    rf"tomorrow|last|next|all|{_HISTORY_PAST_VERB}|thought)\b){_AUTO_COMMON_WORD}")
_AUTO_REPORT_PREMODIFIERS = lazy_compile(
    rf"^(?:{_AUTO_REPORT_DET}\s+)?(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{0,3}}"
    rf"(?:(?:{_AUTO_REPORT_ADVERB}\s+){{0,4}}{_AUTO_REPORT_PARTICIPLE}\s+){{1,3}}"
    rf"(?=(?P<head>(?-i:(?=[a-z])){_AUTO_REPORT_NOUN}\b))", re.I)
# Two adjacent subjects can introduce an object relative without "whom".
# A preposition between them instead attaches a noun to the matrix subject.
_AUTO_REPORT_NP = rf"(?:{_AUTO_REPORT_DET}\s+)?{_AUTO_REPORT_NOUN}(?:\s+{_AUTO_REPORT_NOUN}){{0,3}}?"
_AUTO_REPORT_PERSON = rf"(?:{_AUTO_PERSONAL_READER}|it)"
_AUTO_REPORT_NAME = r"(?-i:[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,2})"
_AUTO_REPORT_REL_SUBJECT = (
    rf"(?:{_AUTO_REPORT_PERSON}|{_AUTO_REPORT_NAME}|{_AUTO_REPORT_DET}\s+{_AUTO_REPORT_NOUN}"
    rf"(?:\s+{_AUTO_REPORT_NOUN}){{0,2}}?|(?=[a-z]+s\b){_AUTO_REPORT_NOUN})")
_AUTO_REPORT_REL_PREDICATE = (
    rf"(?:{_AUTO_REPORT_ADVERB}\s+){{0,2}}(?:"
    rf"(?:{_AUTO_AUXILIARY}|did|does|do|have)\s+(?:(?:not|been|{_AUTO_MODIFIER})\s+){{0,3}}[\w’'-]+|"
    rf"{_HISTORY_PAST_VERB}|{_AUTO_QUALIFIER_VERB.pattern}|[a-z]+s)")
_AUTO_REPORT_OBJECT_RELATIVE = lazy_compile(
    rf"{_AUTO_REPORT_NP}(?:\s+(?:of|{_AUTO_BOUND_SINGLE_PREPS})\s+{_AUTO_REPORT_NP}){{0,2}}?"
    rf"\s+(?:(?P<marker>whom|which|that)\s+)?(?P<actor>{_AUTO_REPORT_REL_SUBJECT})"
    rf"\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
_AUTO_REPORT_EMBEDDED_CLAUSE = lazy_compile(
    rf"\s+(?:that\s+)?{_AUTO_REPORT_REL_SUBJECT}\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
# "after the hearing" can date the relative, or "after the clerk guessed" can
# be a clause that leaves no matrix verb. Neither reading is chosen.
_AUTO_REPORT_RELATIVE_SUBORDINATE = lazy_compile(rf"\s+{_AUTO_QUALIFIER_HEAD_SUBORDINATOR.pattern}", re.I)


def _get_auto_report_subject_span(clause):
    """Return (relative_start, end) for subject material that cannot predicate this clause.

    clause[relative_start:end] is a relative inside the subject. Its negation
    does not apply to the matrix report. An unclear subject keeps the
    shorter span instead of guessing a longer one.
    """
    nominal = base = 0
    modifiers = _AUTO_REPORT_PREMODIFIERS.match(clause)
    # A participle modifies the next noun only if that subject still has a
    # verb ("the much disputed account suggested", not "reported yesterday").
    if modifiers and _AUTO_REPORT_GOVERNOR.search(clause, modifiers.end("head")):
        nominal, base = modifiers.end(), modifiers.end("head")
    relative = _AUTO_REPORT_OBJECT_RELATIVE.match(clause, nominal)
    if not relative:
        return base, base
    # A finite verb between the purported subjects instead introduces a
    # complement ("the guide says the clerk thinks ...").
    for verb in _AUTO_REPORT_GOVERNOR.finditer(clause, nominal, relative.start("actor")):
        prefix = clause[nominal:verb.start()]
        if prefix.strip() and not _AUTO_QUALIFIER_NOUN_PREFIX.search(prefix):
            return base, base
    end = relative.end()
    # The relative can itself contain a finite complement. Leave room for
    # the matrix verb after it ("the guide we thought Nola had seen said").
    while embedded := _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end):
        if not _AUTO_REPORT_GOVERNOR.search(clause, embedded.end()):
            break
        end = embedded.end()
    # A name can also complete the original subject ("the guide Inez",
    # "Lena Torres"). Without a separate matrix verb, keep that reading.
    if (not relative["marker"] and not re.fullmatch(_AUTO_REPORT_PERSON, relative["actor"], re.I)
            and re.fullmatch(_AUTO_REPORT_NAME, relative["actor"])
            and (not _AUTO_REPORT_GOVERNOR.search(clause, end)
                 or _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end))):
        return base, base
    if _AUTO_REPORT_RELATIVE_SUBORDINATE.match(clause, end):
        return base, base
    return relative.start("marker" if relative["marker"] else "actor"), end


_AUTO_QUALIFIER_BARE_PASSIVE = frozenset({"rumored", "rumoured", "alleged", "supposed", "suspected"})


def _get_auto_matrix_report_end(clause, allowed_tail, start):
    """Find the last offset that can supply the host report predicate."""
    for predicate in _AUTO_REPORT_GOVERNOR.finditer(clause, start):
        before = clause[:predicate.start()]
        if (not before.strip() or _AUTO_QUALIFIER_NOUN_PREFIX.search(before)
                or _AUTO_REPORT_NOMINAL_LEAD.fullmatch(before)
                or _AUTO_REPORT_RELATIVE_HEAD.search(before)):
            continue
        tail = clause[predicate.end():]
        # A generic past participle can modify a subject ("well trained
        # inspector"). Require an overt clause before treating it as a
        # matrix verb outside the report vocabulary.
        if not predicate.lastgroup and not (_AUTO_RELATIVE_ASIDE.match(tail) or _HISTORY_SUBJECT.match(tail)):
            continue
        conjunction = re.search(r"\s+(?:and|or|but)\s+", tail, re.I)
        if conjunction and allowed_tail.fullmatch(tail[:conjunction.start()]):
            continue
        # A nominal report may itself be the subject of the next verb.
        # With no intervening subject, leave that predicate in scope.
        next_word = re.match(r"\s+([\w’'-]+)\b", tail)
        if next_word and (re.fullmatch(_AUTO_AUXILIARY, next_word[1], re.I)
                          or _AUTO_QUALIFIER_VERB.fullmatch(next_word[1])):
            continue
        return predicate.end()
    return len(clause)


class AutoQuoteRoleAbstention(Exception):
    """Auto's rules and the dependency parse did not confirm the same report verb (#2625).

    Raised while one quote's role is being decided. The quote is then left
    to the Step 1 model, exactly as an ambiguous reading is.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# Recorded when a qualifier, aside or fronted clause would mark a device's own
# emission unasserted. The fresh policy never lets that force speech: a
# temporal or manner reading ("as the sun appeared", "as if in reply")
# asserts the emission, and neither the rules nor the parse can tell (#2625).
EMISSION_FRAME_QUALIFIER = "emission_frame_qualifier"


def _is_auto_predicate_qualifier(inner, *, qualifier_policy=False, factive_qualifies=False):
    """Whether this aside qualifies the host claim rather than describing its subject.

    The fresh policy (True) is report_subject_v1's grammar with the longer
    report list, accepted only when a dependency parse picks the same matrix
    report verb. Otherwise it raises AutoQuoteRoleAbstention.
    factive_qualifies (fresh policy only) counts an asserted factive report
    as a qualifier too; saved grammars never see it.
    """
    if qualifier_policy is not True:
        return _get_auto_predicate_qualifier_reading(inner, qualifier_policy=qualifier_policy)[0]
    result, verb = _get_auto_predicate_qualifier_reading(
        inner, qualifier_policy=True, report_verbs=_AUTO_FRESH_QUALIFIER_VERB,
        factive_qualifies=factive_qualifies)
    if verb is not None:
        import quote_role_parser
        reason = quote_role_parser.get_report_verb_disagreement(
            *verb, report_verb_pattern=_AUTO_FRESH_QUALIFIER_VERB)
        if reason:
            raise AutoQuoteRoleAbstention(reason)
    return result


def _get_auto_predicate_qualifier_reading(inner, *, qualifier_policy=False, report_verbs=_AUTO_QUALIFIER_VERB,
                                          factive_qualifies=False):
    """Return (qualifies, verb) under one saved grammar.

    verb is (clause, start, end) for the matrix report verb the grammar chose,
    or None when no report verb could decide the answer. report_verbs is the
    report list the clause is read with; saved grammars keep the default.
    factive_qualifies makes a factive report qualify even when not negated.
    """
    nested = _get_auto_closed_asides(inner, fresh=qualifier_policy is True)
    blanked = _blank_auto_spans(inner, nested)
    lead_trim = len(blanked) - len(blanked.lstrip())
    body = blanked.strip()
    if not qualifier_policy:
        if re.match(r"(?:according\s+to|or\s+so|if|unless|as\s+(?:if|though))\b", body, re.I):
            return True, None
        if re.match(r"as\s+", body, re.I):
            return bool(_AUTO_UNASSERTED.search(body) or _AUTO_NEGATION.search(body)
                        or re.search(r"\bsuspect(?:s|ed)?\b", body, re.I)), None
        # A complete comment clause ("the clerk guessed") can qualify the
        # interrupted predicate. A relative with its own complement cannot.
        report = _AUTO_UNASSERTED.search(body)
        return bool((report and report.end() == len(body) and not _AUTO_RELATIVE_ASIDE.match(body))
                    or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body) or _UNASSERTED.fullmatch(body)), None
    if not body:
        return False, None
    if _AUTO_QUALIFIER_OPENER.match(body):
        return True, None
    if far := _AUTO_QUALIFIER_AS_FAR_AS.match(body):
        if _AUTO_QUALIFIER_AS_FAR_EPISTEMIC.search(body):
            return True, None
        # "as far as the gate" and "as far as the clerk could judge" differ
        # only by a verb the list lacks, so the rules name no verb (#2625).
        return False, (body[far.end():].lstrip(), None, None)
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body)
            or _UNASSERTED.fullmatch(body)
            or _AUTO_QUALIFIER_BARE_UNCERTAIN.fullmatch(body)):
        return True, None
    # A lead that can also attribute the host names no verb, so the saved
    # grammars' False stands for them while the fresh policy abstains (#2625).
    if equative := _AUTO_QUALIFIER_EQUATIVE_AS.match(body):
        if _AUTO_QUALIFIER_AS_COORDINATOR.match(body, equative.end()):
            return False, (body[2:].lstrip(), None, None)
        return False, None
    if prep := _AUTO_QUALIFIER_PREP_AS.match(body):
        return False, ((body[prep.end():].lstrip(), None, None) if prep["source"] else None)
    lead = re.match(r"(?P<kind>as|so)\s+", body, re.I)
    if lead:
        has_as = lead["kind"].casefold() == "as"
        clause_offset = lead.end()
        clause = body[clause_offset:]
    else:
        if _AUTO_QUALIFIER_NON_COMMENT_LEAD.match(body):
            # "even though" and "even if" are settled by their subordinator;
            # "even as the clerk suspected" and "even the clerk claimed" can
            # attribute the host, so the rules name no verb for them.
            even = re.match(r"even\s+", body, re.I)
            if even and not _AUTO_QUALIFIER_HEAD_SUBORDINATOR.match(body, even.end()):
                return False, (body[even.end():], None, None)
            return False, None
        has_as = False
        clause_offset = 0
        clause = body
    # An evidential/comment clause qualifies the host only when its verb takes
    # a gap complement (the host claim) rather than an overt object or nested clause.
    allowed_tail = _AUTO_QUALIFIER_TAILS[qualifier_policy]
    relative_start, subject_end = _get_auto_report_subject_span(clause) if qualifier_policy in _AUTO_REPORT_SUBJECT_POLICIES else (0, 0)
    stop = (_get_auto_matrix_report_end(clause, allowed_tail, subject_end)
            if qualifier_policy in _AUTO_MATRIX_REPORT_POLICIES else len(clause))
    examined = None
    stranded = False
    for match in report_verbs.finditer(clause, subject_end, stop):
        head = clause[:match.start()]
        tail = clause[match.end():]
        if _AUTO_QUALIFIER_HEAD_SUBORDINATOR.search(head) or _AUTO_QUALIFIER_NOUN_PREFIX.search(head):
            continue
        examined = verb = (clause, match.start(), match.end())
        if not allowed_tail.fullmatch(tail):
            # An overt clausal complement can contain another report verb.
            # That embedded verb cannot supply the matrix report's missing object.
            if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and _AUTO_COMPLEMENT_THAT.match(tail.lstrip()):
                return False, verb
            # "as the clerk hinted at": a stranded preposition leaves its
            # object, which can be the host claim, unsaid rather than overt.
            prep = _AUTO_QUALIFIER_STRANDED_PREP.match(tail)
            stranded = stranded or bool(prep and allowed_tail.fullmatch(tail[prep.end():]))
            continue
        verb_end = lead_trim + clause_offset + match.end()
        if any(start >= verb_end and not allowed_tail.fullmatch(" " + _get_auto_aside_inner(inner, start, stop).strip())
               for start, stop in nested):
            continue
        # A relative inside the subject does not negate the matrix verb.
        scope = clause[:relative_start] + clause[subject_end:match.start()]
        negated = bool(_AUTO_QUALIFIER_CLAUSE_NEG.search(scope) or _AUTO_QUALIFIER_CLAUSE_NEG.search(tail))
        if not has_as and not lead and not head.strip():
            # Bare single-word forms without a subject only qualify as passive
            # uncertainty/report participles or negated verifications.
            if not (match["uncertain_adj"] or match[0].casefold() in _AUTO_QUALIFIER_BARE_PASSIVE
                    or (match["factive"] and negated)):
                continue
        if _AUTO_QUALIFIER_EPISTEMIC_ADV.search(head) or _AUTO_QUALIFIER_EPISTEMIC_ADV.search(tail):
            return True, verb
        if match["report"]:
            return True, verb
        if match["challenge"] or match["uncertain_adj"]:
            return not negated, verb
        if match["factive"]:
            return negated or factive_qualifies, verb
    if stranded:
        # The rules cannot tell that gap from an object, so they name no verb.
        return False, (clause, None, None)
    # Every report verb took an overt object, or a non-report governor bounded
    # the search before any report verb was examined. That governor has an
    # overt clause after it, so it answers False whether or not it reports;
    # the parse must confirm it is the matrix verb.
    if stop < len(clause):
        bound = re.search(r"\S+$", clause[:stop])
        if examined is not None or (
                report_verbs.search(clause)
                and not report_verbs.fullmatch(bound[0])):
            return False, (clause, bound.start(), stop)
    if examined is None:
        # The rules named no listed matrix verb: a head subordinator or noun
        # prefix hid one, or the verb ("announced") is not on the list. No
        # token can be compared, so the clause is left to the Step 1 model (#2625).
        return False, (clause, None, None)
    return False, examined


def _iter_auto_evidence_clauses(prior, boundary, host=None, *, ordered=False, joined=False, scoped=False,
                                qualifier_policy=False, past_day=_AUTO_PAST_DAY):
    """Yield ordered device evidence with its enclosing clause and dating context.

    A complete aside is blanked from its host clause, so an attached modifier
    never dates the host's event, and is then evaluated as its own span. Its
    silence also needs an asserted host, and a past host dates that silence
    and any event in a relative aside that gives no date of its own. A
    fronted relative ends at its comma only when nothing between them is an
    emitter or a silence; otherwise that comma may close the main clause, and
    a date before that evidence may belong to the relative, so it dates no
    event.
    """
    fresh = qualifier_policy is True
    asides = _get_auto_closed_asides(prior, fresh=fresh)
    if ordered:
        outer = []
        for span in asides:
            if not outer or span[0] >= outer[-1][1]:
                outer.append(span)
        asides = outer
    text = _blank_auto_spans(prior, asides)
    unclear = []
    unasserted_starts = set()
    emission, silence = _get_auto_device_patterns(joined, fresh)
    if fresh and _AUTO_UNCERTAIN_EMISSION.search(_mask_auto_abbreviation_dots(text, spans=True)):
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    scan = _mask_auto_abbreviation_dots(text) if fresh else text
    for match in _AUTO_ADJUNCT_RELATIVE.finditer(scan):
        relative = text[match.end(1):match.end()]
        evidence = emission.search(relative) or silence.search(relative)
        suffix = text[match.end() + 1:].lstrip()
        state = silence.search(suffix) if ordered and evidence else None
        direct_state = state and state["subject"] and _AUTO_DEVICE_MODIFIERS.fullmatch(suffix[:state.start()])
        absence = (joined and state and state.start() == 0 and state[0].lower().startswith("no")
                   and _AUTO_DEVICE_ABSENCE_TAIL.match(suffix, state.end()))
        if direct_state or absence:
            if joined:
                # Splitting the two predicates must retain the governing matrix
                # ("claimed that during ...", "if during ...") of the second.
                lead_parts = re.split(boundary, scan[:match.start()], flags=re.I)
                lead = text[match.start() - len(lead_parts[-1]):match.start()]
                matrix = lead + suffix[:state.end()]
                if not _is_auto_asserted_state(matrix, len(matrix), len(matrix), "", qualifier_policy=qualifier_policy):
                    unasserted_starts.add(match.end() + 1)
            text = text[:match.end()] + ";" + text[match.end() + 1:]
            scan = scan[:match.end()] + ";" + scan[match.end() + 1:]
        if evidence:
            unclear += [day.span() for day in past_day.finditer(text, match.end(1), match.end(1) + evidence.start())]
        else:
            text = _blank_auto_spans(text, [(match.end(1), match.end())])
            scan = _blank_auto_spans(scan, [(match.end(1), match.end())])
    dating = _blank_auto_spans(text, unclear)
    offset = 0
    parts = re.split(f"({boundary})", scan, flags=re.I)
    for part, terminator in zip(parts[::2], [*parts[1::2], ""]):
        clause = text[offset:offset + len(part)]
        source = prior[offset:offset + len(part)]
        clause_host = host
        if offset in unasserted_starts:
            clause_host = (False, bool(host and host[1]), bool(host and host[2]))
        dates = dating[offset:offset + len(clause)]
        children = [(start - offset, end - offset) for start, end in asides
                    if offset <= start < offset + len(clause)]
        if not ordered:
            yield clause, source, terminator, host, dates, host is None, _get_auto_device_mentions(clause)
        cursor = 0
        if joined:
            # Scan the complete host once. A predicate interrupted by a child
            # takes effect when its final word appears, after that child.
            events = _get_auto_device_mentions(clause, joined=True, fresh=fresh)
            if scoped and events:
                # Children still contribute their own events in source order.
                # Only a qualifier interrupting this predicate governs its assertion.
                qualifiers = [start for start, stop in children
                              if _is_auto_predicate_qualifier(
                                  _get_auto_aside_inner(prior, offset + start, offset + stop),
                                  qualifier_policy=qualifier_policy)]
                if qualifier_policy is True and any(match.start() < start < end for end, kind, match in events
                                                    if kind == "emission" for start in qualifiers):
                    raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                events = [(end, kind, match) for end, kind, match in events
                          if not any(match.start() < start < end for start in qualifiers)
                          and not (kind == "emission" and _is_auto_unasserted_emission(
                              clause, match, source=source, qualifier_policy=qualifier_policy))]
            pending = iter(events)
            mention = next(pending, None)
        for local, end in [*children, (len(clause), len(clause))]:
            if ordered:
                if joined:
                    mentions = []
                    while mention is not None and mention[0] <= local:
                        mentions.append(mention)
                        mention = next(pending, None)
                else:
                    mentions = _get_auto_device_mentions(clause, cursor, local)
                yield clause, source, terminator, clause_host, dates, host is None and cursor == 0, mentions
            if local == len(clause):
                break
            inner = _get_auto_aside_inner(prior, offset + local, offset + end)
            asserted = (clause_host is None or clause_host[0]) and _is_auto_asserted_state(
                clause, local, local, terminator, qualifier_policy=qualifier_policy, source=source)
            if scoped and _AUTO_REPORT_CONTENT.search(clause[:local]):
                # A child supplying the contents of a report inherits its uncertainty.
                asserted = False
            past = (host is not None and host[1]) or bool(past_day.search(clause))
            yield from _iter_auto_evidence_clauses(
                inner, boundary, (asserted, past, bool(_AUTO_RELATIVE_ASIDE.match(inner))),
                ordered=ordered, joined=joined, scoped=scoped, qualifier_policy=qualifier_policy, past_day=past_day)
            cursor = end
        offset += len(clause) + len(terminator)


def _has_competing_auto_utterance(prior, confirmation, *, bind_events=True, bind_states=False, local_dates=False, main_clause=False, aside_spans=False, ordered=False, joined=False, scoped=False, qualifier_policy=False):
    """Return whether another emitter may have produced the confirmed sound.

    ``bind_events`` (device_event_v1) separates concessions and clears matching
    emitters on a same-device mute or an absence. ``bind_states`` (the current
    policy) additionally dates that silence and requires the narration to
    assert it: past silence clears only past events, and an embedded,
    reported, conditional or questioned silence clears nothing.
    ``aside_spans`` (the current policy) evaluates each complete aside in its
    own span; ``main_clause`` (main_clause_v1) deleted asides instead.
    """
    if qualifier_policy is True and _AUTO_COMMA_INTERRUPTED_EMISSION.search(
            _mask_auto_abbreviation_dots(prior, spans=True)):
        # "The radio, as the sun rose, played": the aside hides the emission
        # from the patterns below, which would force speech (#2625 round 32).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    heard = _AUTO_SOURCE_PLACE.search(confirmation)
    active = set()
    # Keep a timing subordinator on its own clause so a report inside
    # "while ..., the radio ..." cannot qualify the main device predicate.
    while_boundary = r"(?=\bwhile\b)" if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES else r"\bwhile\b"
    boundary = rf"[.!?;]|{while_boundary}|\b(?:but|whereas|and(?: then)?)\b"
    if bind_events:
        # Separate a fronted concession from its main event. An ordinary
        # date adjunct ("Yesterday, the radio spoke") belongs to that event.
        if qualifier_policy is True:
            masked = _mask_auto_abbreviation_dots(prior)
            chars = list(prior)
            for match in re.finditer(r"\balthough\b([^,.!?;]*),", masked, flags=re.I):
                chars[match.end() - 1] = ";"
            prior = "".join(chars)
        else:
            prior = re.sub(r"\balthough\b([^,.!?;]*),", r"although\1;", prior, flags=re.I)
        boundary += r"|\balthough\b"
    past_day = _AUTO_PAST_DAY if bind_states else re.compile(r"\byesterday\b", re.I)
    if qualifier_policy is True:
        past_day = _AUTO_FRESH_PAST_DAY
    if main_clause:
        prior = _AUTO_EVENT_ASIDE.sub(" ", prior)
        prior = _AUTO_ADJUNCT_RELATIVE.sub(r"\1", prior)
    if aside_spans:
        spans = _iter_auto_evidence_clauses(
            prior, boundary, ordered=ordered, joined=joined, scoped=scoped,
            qualifier_policy=qualifier_policy, past_day=past_day)
    else:
        parts = re.split(f"({boundary})", prior, flags=re.I)
        spans = ((clause, clause, terminator, None, clause, True, _get_auto_device_mentions(clause)) for clause, terminator in zip(parts[::2], [*parts[1::2], ""]))
    for clause, source, terminator, host, dating, first, mentions in spans:
        past = bool(past_day.search(clause))
        # An aside's own time words neither reset nor clear its host's events.
        dated = re.search(r"\btoday\b", clause, re.I)
        if first and _AUTO_TIME_TRANSITION.search(clause):
            active.clear()
        if first and dated:
            active = {item for item in active if not item[1]}
        for _, kind, mention in mentions:
            if kind == "emission":
                event = mention
                place = _AUTO_SOURCE_PLACE.search(clause)
                if (place and heard and (place["isolated"] or heard["isolated"])
                        and place["room"].casefold() != heard["room"].casefold()):
                    continue
                if local_dates:
                    past = _has_past_auto_event_date(dating, event, past_day)
                    if past and qualifier_policy is True:
                        _reject_auto_qualified_event_date(dating, event, source)
                    past = past or bool(host and host[2] and host[1] and not dated)
                active.add((_get_auto_device_identity(clause[:event.start()], event["owner"]), past))
                continue
            state = mention
            if bind_states:
                # The subject's determiner phrase belongs to the silence clause.
                phrase = _AUTO_DEVICE_MODIFIERS.search(clause[:state.start()]) if state["subject"] else None
                if not _is_auto_asserted_state(clause, phrase.start() if phrase else state.start(),
                                               state.end(), terminator, qualifier_policy=qualifier_policy, source=source) or (host and not host[0]):
                    continue
            if local_dates:
                past = _has_past_auto_event_date(clause, state, past_day) or bool(host and host[1] and not dated)
            # Silence dated to a past day says nothing about a later event.
            silenced = (lambda item: item[1]) if bind_states and past else (lambda item: True)
            if bind_events and kind == "absence":
                noun = state["modified"].casefold()
                active = {item for item in active if item[0] is None or item[0][-1] != noun or not silenced(item)}
            if not state["subject"]:
                continue
            device = _get_auto_device_identity(clause[:state.start()], state["subject"], definite=True)
            if bind_events and device and device[0] == "same":
                matches = {key for key, _ in active if key and key[-1] == device[-1]}
                if len(matches) == 1 and len(device) == 2:
                    device = matches.pop()
            if device is None:
                continue
            active = {item for item in active if item[0] != device or not silenced(item)}
    if re.search(r"\btoday\b", confirmation, re.I):
        active = {item for item in active if not item[1]}
    return bool(active)


def _get_unique_reading_head(prior, body):
    content = _AUTO_ONLY_CONTENT.search(prior)
    if content:
        return content["head"].casefold()
    words = _AUTO_ONLY_WORDS.search(prior)
    if words:
        count = words["count"].casefold()
        size = len(body.split())
        if count == str(size) or (size < len(_AUTO_SMALL_COUNTS) and count == _AUTO_SMALL_COUNTS[size]):
            return "words"
    return None


def _get_auto_reader_confirmation(subjects, prior, confirmation, *, adjacent, grounded, body):
    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None
    if grounded:
        # Quantity can flank a modifier without changing the referenced words.
        sentence = _AUTO_COUNTED_REFERENCE.sub(r"\g<lead>", sentence)
    if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES) and re.search(r"\bdistinct\b", sentence, re.I):
        head = _get_unique_reading_head(prior, body)
        if head:
            sentence = re.sub(rf"\b(this|that|these|those)\s+distinct\s+(?={head}\b)",
                              r"\1 ", sentence, flags=re.I)
    content = _AUTO_AUDIBLE_CONTENT.match(sentence)
    if (content and (not adjacent or _is_auto_reading_reference(content[0], grounded))
            and _is_bound_confirmation_remainder(sentence[content.end():].strip(), (),
                                                 binds_owner=lambda _: False, same_reading=True, adjacent=adjacent, grounded=grounded)):
        if grounded == UTTERANCE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance_v1(prior, sentence):
            return None
        if grounded == DEVICE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence, bind_events=False):
            return None
        if grounded == EVENT_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence):
            return None
        if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES) and _has_competing_auto_utterance(
                prior, sentence, bind_states=True, local_dates=grounded != TIME_AUTO_QUOTE_ROLES,
                main_clause=grounded == MAIN_CLAUSE_AUTO_QUOTE_ROLES, aside_spans=grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES),
                ordered=grounded in _AUTO_ORDERED_POLICIES, joined=grounded in _AUTO_HOST_POLICIES,
                scoped=grounded in _AUTO_SCOPED_POLICIES,
                qualifier_policy=grounded if grounded in _AUTO_QUALIFIER_POLICIES else False):
            return None
        return "SPOKEN"
    for pattern, role in ((_AUTO_OWNER_VOICE, "SPOKEN"), (_AUTO_OWNER_SILENCE, "NARRATOR"),
                          (_AUTO_OWNER_NEG_SILENCE, "NARRATOR")):
        match = pattern.match(sentence)
        if match:
            break
    else:
        return None

    readers = set()
    distinct_readers = set() if adjacent else None
    numbers = set()
    reader_pronouns = set()
    # The prior paragraph only. A blank line is dialogue_spans.BLANK_LINE, so
    # one holding spaces or tabs ends a paragraph here too (#2773).
    context = [_BLANK_LINE.split(prior)[-1]]
    plural = len(subjects) > 1
    for subject in subjects:
        noun = subject["reader"] or subject["noun"]
        qualifier = subject["qualifier"] or ""
        head = noun.split()[-1]
        group = _is_auto_bound_reader_group(head.casefold())
        if not (group or head.casefold() in _AUTO_READER_PRONOUNS
                or _is_auto_human_or_name_token(head)):
            return None
        if head.casefold() in _AUTO_READER_PRONOUNS:
            reader_pronouns.add(_AUTO_READER_PRONOUNS[head.casefold()])
        plural |= group
        if grounded and not subject["reader"]:
            descriptor = subject[0][:subject.start("noun") - subject.start()].lower().split()
            if descriptor and descriptor[-1] in {"second", "other", "different"}:
                noun = descriptor[-1] + " " + noun
        actor = _get_auto_reader(noun, qualifier)
        readers.add(actor)
        distinct = adjacent and re.match(rf"{_AUTO_DISTINCT_READER}\b", subject[0], re.I)
        if distinct:
            distinct_readers.add(actor)
        context.append(qualifier)
        numbers.update(noun.casefold().split())
        comp = (subject["complement"] or "").casefold().removeprefix("of ").removeprefix("the ")
        if comp:
            if group and _matches_noun_set(comp.split()[-1], _AUTO_BOUND_ALL_READER_WORDS):
                readers.add(_get_auto_reader(comp, qualifier))
                readers.add(_get_auto_reader(noun + " of " + comp, qualifier))
                if distinct:
                    distinct_readers.add(_get_auto_reader(comp, qualifier))
                numbers.update(comp.split())
            else:
                context.append(comp)

    if adjacent and not _is_auto_reading_reference(match["action"], grounded):
        return None
    same_reading = bool(_AUTO_REFERENCE_OBJECT.search(match["action"]))
    rivals = _get_auto_reader_rivals(". ".join(context), readers, plural,
                                     voices_carry_reading=role == "SPOKEN" and same_reading,
                                     distinct_readers=distinct_readers)

    def binds_owner(owner):
        owner = owner.casefold().removeprefix("the ")
        if owner in _AUTO_READER_PRONOUNS and reader_pronouns and len(subjects) == 1:
            return not rivals and _AUTO_READER_PRONOUNS[owner] in reader_pronouns
        if owner in {"i", "my", "we", "our", "you", "your"}:
            return False
        if owner in {"they", "them", "their", "reader", "readers", "member", "members"}:
            return plural and not rivals
        if owner in {"he", "she", "his", "her"}:
            return not plural and not rivals
        if owner in _NUMBER_WORDS:
            return plural and owner in numbers and not rivals
        ref = _get_auto_reader(owner)
        return (any(_matches_auto_reader(ref, actor) for actor in readers)
                and not any(_matches_auto_reader(ref, actor) for actor in rivals))

    owner = next(value for key, value in match.groupdict().items() if key != "action" and value)
    if (len(subjects) > 1 and role == "NARRATOR" and owner.casefold() not in
            {"they", "them", "we", "member", "members", "reader", "readers"}):
        return None
    if not binds_owner(owner):
        return None
    if _is_bound_confirmation_remainder(sentence[match.end():].strip(), (), binds_owner=binds_owner,
                                        same_reading=same_reading, adjacent=adjacent, grounded=grounded):
        return role
    return None


def _get_auto_bound_confirmation(subjects, prior, confirmation, *, suffix_truncated=False):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_bound_reader_group(heads[0]):
        return None
    if not confirmation or not confirmation.strip():
        return None
    if suffix_truncated and not re.search(r"[.!?;]", confirmation):
        return None
    subject_stems = set()
    subject_numbers = set()
    for subject in subjects:
        noun_words = subject["noun"].casefold().split()
        subject_stems.add(_auto_bound_stem(noun_words[-1]))
        subject_numbers.update(w for w in noun_words if w in _NUMBER_WORDS)
        comp = (subject["complement"] or "").casefold().split()
        if comp:
            subject_numbers.update(w for w in comp if w in _NUMBER_WORDS)
            if _matches_noun_set(comp[-1], _AUTO_BOUND_ALL_READER_WORDS):
                subject_stems.add(_auto_bound_stem(comp[-1]))
    prior_paragraph = _BLANK_LINE.split(prior or "")[-1]
    has_rival, same_stem_rivals = _find_competing_groups(prior_paragraph, subject_stems)
    for subject in subjects:
        q_rival, q_same = _find_competing_groups(subject["qualifier"] or "", subject_stems)
        has_rival |= q_rival
        same_stem_rivals |= q_same

    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None

    def owner_binds(*, pron=None, number=None, noun=None):
        if pron:
            return not has_rival
        if number:
            return (number.casefold() in subject_numbers) and not has_rival
        if noun:
            stem = _auto_bound_stem(noun)
            if stem in subject_stems and stem not in same_stem_rivals:
                return True
            if noun.casefold() in {"member", "members", "reader", "readers"}:
                return not has_rival
        return False

    for pattern, role in ((_AUTO_BOUND_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_NEG_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_VOICE_CONFIRM, "SPOKEN")):
        matched = pattern.match(sentence)
        if not matched:
            continue
        groups = matched.groupdict()
        noun = (groups.get("owner_noun") or groups.get("owner_of") or groups.get("owner_part")
                or groups.get("owner_each") or groups.get("owner_group") or groups.get("owner_no"))
        if not owner_binds(pron=groups.get("pron"), number=groups.get("num"), noun=noun):
            return None
        remainder = sentence[matched.end():].strip()
        if _is_bound_confirmation_remainder(remainder, subject_stems):
            return role
        return None
    return None


def _get_auto_collective_confirmation(subjects, confirmation):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_reader_group(heads[0]):
        return None
    # An intervening group in a location can also own "their voices".
    for subject in subjects:
        location = (subject["qualifier"] or "").strip(" ,").casefold().split()
        if any(_is_auto_reader_group(word) for word in location):
            return None
    # A later action can resolve neither the reading nor its contemporaneous
    # confirmation ("kept silent and then marked the page").
    sentence = re.split(r"[.!?;,]|\s+and\s+", confirmation, maxsplit=1, flags=re.I)[0]
    if _AUTO_SEPARATE_TIME.search(sentence):
        return None
    if _AUTO_SILENCE_CONFIRMATION.match(sentence):
        return "NARRATOR"
    voice = _AUTO_VOICE_CONFIRMATION.match(sentence)
    if voice:
        owner = voice["owner"].casefold()
        if owner == "their" or any(owner in (s["complement"] or s["noun"]).casefold().split() for s in subjects):
            return "SPOKEN"
    return None


def _get_auto_reading_manner(manner):
    return "NARRATOR" if re.fullmatch(_AUTO_BOUND_SILENT_MANNER, manner, re.I) else "SPOKEN"


def _get_auto_reading_role(prefix, suffix, has_next, policy, *, body="", starts_sentence=False, suffix_truncated=False):
    grammar = _AUTO_READING_GRAMMARS[policy]
    clause = grammar.lead.search(prefix)
    confirmation = suffix if clause else ""
    prior = prefix[:clause.start()] if clause else prefix
    if not clause:
        if has_next and grammar.lead.fullmatch(suffix.strip()):
            return None
        clause = grammar.tail.match(suffix)
        if not clause and grammar.inverted and not starts_sentence:
            clause = grammar.inverted.match(suffix)
        if clause and policy in _AUTO_READING_POLICIES:
            confirmation = suffix[clause.end():].lstrip().removeprefix(".")
    if not clause:
        return None
    subjects = []
    verb = clause["verb"].casefold()
    position = 0
    phrase = clause["subjects"]
    while position < len(phrase):
        subject = grammar.subject.match(phrase, position)
        if not subject:
            return None
        subjects.append(subject)
        conjunction = _AUTO_CONJUNCTION.match(phrase, subject.end())
        position = conjunction.end() if conjunction else subject.end()
    displays = [_is_auto_display_subject(subject, verb, policy) for subject in subjects]
    if all(displays):
        return "NARRATOR"
    if verb in {"read", "reads"}:
        if any(displays):
            return "AMBIGUOUS"
        if clause["manner"]:
            return _get_auto_reading_manner(clause["manner"])
        adverbs = (clause.groupdict().get("adverbs") or "").casefold().split()
        if policy in _AUTO_READING_POLICIES and "silently" in adverbs:
            return "NARRATOR"
        if policy in _AUTO_READER_EVENT_POLICIES:
            if suffix_truncated and not re.search(r"[.!?;]", confirmation):
                return "AMBIGUOUS"
            return _get_auto_reader_confirmation(subjects, prior, confirmation, body=body, adjacent=policy in _AUTO_ADJACENT_POLICIES, grounded=policy if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES) else False) or "AMBIGUOUS"
        if policy == BOUND_AUTO_QUOTE_ROLES:
            return _get_auto_bound_confirmation(
                subjects, prior, confirmation, suffix_truncated=suffix_truncated) or "AMBIGUOUS"
        if policy == READING_AUTO_QUOTE_ROLES:
            return _get_auto_collective_confirmation(subjects, confirmation) or "AMBIGUOUS"
        voice = _AUTO_VOICE_SUBJECT.match(confirmation)
        if voice and (voice["owner"].casefold() == "their"
                      or voice["owner"].casefold() in clause["subjects"].casefold().split()):
            return "SPOKEN"
        return "AMBIGUOUS"
    return None


_AUTO_SOUND_HEAD = lazy_compile(r"^\s+(?:echoes|rings)\b", re.I)
_AUTO_PREDICATE_COMPLEMENT = lazy_compile(
    rf"^\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_PLACEMENT_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our|us|them|me|him|each|every)\b)", re.I)


# Terrain names supply scale evidence against human carriage. A portable
# landmark leaves the ordinary passive attachment available.
_AUTO_TERRAIN_HEAD = lazy_compile(
    r"\b(?:mountain|cliff|ridge|valley|canyon|ravine|plateau|glacier|volcano|summit)\s*$", re.I)
_AUTO_DRIVEN_PULSE = lazy_compile(r"^pulsed\s+with\s+(?:an?\s+)?(?:calibration|test|drive|electrical)\s+pulse\b", re.I)


def _get_auto_sound_role(tail, policy):
    # The sound noun may be followed by a location or relative and then
    # a matrix predicate. A transitive echo verb may instead take a noun
    # modified by a participle ("echoes recorded music").
    predicate = _AUTO_READING_GRAMMARS[policy].sound.match(tail)
    if predicate:
        if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and predicate["placement"]:
            phrase = tail[predicate.start("verb"):]
            local = _AUTO_LANDMARK_PARTICIPLE.match(phrase)
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES):
                local = _AUTO_CARRIED_LANDMARK.match(phrase) or (local and not _AUTO_SOUND_ADJUNCT.match(phrase))
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES):
                placement = predicate["placement"]
                if (local and phrase.lower().startswith("carried ")
                        and _AUTO_TERRAIN_HEAD.search(placement)
                        and (policy == UTTERANCE_AUTO_QUOTE_ROLES or not re.search(r"\b(?:miniature|model|toy|cardboard|prop|replica|papier-mâché)\b",
                                          placement, re.I))):
                    return "NARRATOR"
                if _AUTO_DRIVEN_PULSE.match(phrase):
                    return "AMBIGUOUS"
            if local:
                return "SPOKEN"
        if policy in _AUTO_BOUND_POLICIES:
            return "NARRATOR"
        if (not predicate["verb"].lower().endswith("ed")
                or _AUTO_PREDICATE_COMPLEMENT.match(tail[predicate.end():])):
            return "NARRATOR"
        if _AUTO_FINITE_PREDICATE.match(tail):
            return "AMBIGUOUS"
    elif policy in _AUTO_BOUND_POLICIES and _AUTO_FINITE_PREDICATE.match(tail):
        return "AMBIGUOUS"
    if policy in _AUTO_READER_EVENT_POLICIES and _AUTO_READING_GRAMMARS[policy].audible_location.match(tail):
        return "SPOKEN"
    return None


def _compile_auto_reporting_clauses(subject, attachment, location, *, inverted=None):
    subject_verb = rf"(?P<subject>{subject}){attachment}{_AUTO_ADVERBS}\s+{_AUTO_TAG_VERB}"
    lead = rf"\b{subject_verb}{_AUTO_ADVERBS}(?:\s+{location})?\s*(?:[:,]\s*)?$"
    tail = (rf"^\s*(?:[,;:]\s*)?(?:{subject_verb}{_AUTO_ADVERBS}|"
            rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}{_AUTO_TAG_VERB}\s+(?P<inverted>{inverted or subject}){_AUTO_ADVERBS})"
            rf"(?:\s+{location})?(?=\s*[,.;:!?]|\s*$)")
    return lazy_compile(lead), lazy_compile(tail)


_AUTO_TITLE = rf"(?i:{_TAG_DOTTED_TITLE}|{'|'.join(sorted(NAME_TITLE_PREFIXES - {'the', 'his', 'her'}))})"
_AUTO_NAMED_SUBJECT = rf"(?:{_AUTO_TITLE}\s+{_TAG_WORD}(?:\s+{_TAG_WORD}){{0,2}}?|{_AUTO_ATTACHED_SUBJECT})"
_AUTO_REPORTING_ADJUNCT = rf"(?:{_AUTO_QUALIFIED_LOCATION}|(?i:in (?:unison|chorus)))"
_AUTO_REPORTING_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_GROUNDED_LEAD, _AUTO_GROUNDED_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_ATTACHED_SUBJECT, rf"(?:\s+{_AUTO_LOCATION})?", _AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_QUALIFIED_LOCATION),
    True: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_REPORTING_ADJUNCT,
        inverted=rf"(?:{_AUTO_NAMED_SUBJECT}|(?P<proper_name>{_TAG_WORD}(?:\s+{_TAG_WORD}){{1,2}}?))"),
}
_AUTO_REPORTING_CLAUSES[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[BOUND_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIME_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[READING_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
