"""Noun-phrase, role, clause, and subject extraction helpers for quote attribution."""

import re
import unicodedata
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile
from qwen_align import DOTTED_TITLE_PREFIXES
from dialogue_spans import (
    LINE_BREAK as _LINE_BREAK,
    get_nested_quote_matcher as _get_nested_quote_matcher,
)

from roxy_quote_vocabulary import (
    NAME_TITLE_PREFIXES,
    QUOTE_MARKS,
    _CLAUSE_TOKEN_RE,
    _CLAUSE_VERB_STOP_RE,
    _COMMA_ADJUNCT_RE,
    _CONJUNCT_ADVERB,
    _CONTINUATION_LINE_WRAP,
    _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS,
    _CONTINUATION_TAG_PRONOUNS,
    _CO_PRESENCE_MODIFIERS,
    _DASH_TAG_INTRODUCER,
    _DEPICTION_LANDMARK_NP,
    _DEVICE_IDENTITY_INTENSIFIERS,
    _DEVICE_LABEL_NOUN_PAT,
    _DISPLAYED_DETERMINERS,
    _DISTANT_PERSON_RE,
    _DOUBLE_QUOTE_PAIRS,
    _DREAM_SETTING_RE,
    _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE,
    _ELLIPTIC_ORDINAL_NP_RE,
    _EMBODIED_LIVE_VERBS_PAT,
    _EPISTEMIC_UNCERTAINTY_ADVERB_RE,
    _EPONYM_CLAUSE_STRIP_RE,
    _EVIDENCE_WORD_PAT,
    _FRONTED_SUBORDINATE_RE,
    _GENDER_NOUN_PRONOUNS,
    _HUMAN_AGENT_SUBJECT_WORDS,
    _INANIMATE_DELIVERY_ACTIVE_RE,
    _INANIMATE_RECIPIENT_NOUNS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _INTENTION_VERB_PAT,
    _IRREGULAR_HUMAN_PLURALS,
    _LANDMARK_NOMINAL,
    _LISTENER_DIRECT_VP_PAT,
    _LISTENER_NEGATION_RE,
    _LISTENER_POSTURE_VP_PAT,
    _LISTENER_TAIL_FORBIDDEN_RE,
    _LIVE_HUMAN_MODIFIERS,
    _LIVE_SPEECH_OR_OVERRIDE_RE,
    _LIVE_TAKEOVER_RE,
    _LOCAL_OBJECT_ANCHOR_NOUNS,
    _LY_MODIFIER,
    _MEDIA_DEVICE_ANCHORS,
    _MODAL_FUTURE_PAT,
    _NON_LIVE_MODIFIERS,
    _NON_PERSON_NAME_WORDS,
    _NON_SUBJECT_TAG_WORDS,
    _NP_BOUNDARY_WORDS,
    _NUMBER_WORDS,
    _OBSERVER_INACTION_VERB_PAT,
    _OBSERVER_NEG_AUX_PAT,
    _OTHER_TITLE_PREFIXES,
    _PARAGRAPH_BREAK,
    _PERSONAL_PRONOUNS,
    _PLAYBACK_ACTIVE_RE,
    _PLAYBACK_CANCEL_RE,
    _PLAYBACK_NEGATION_RE,
    _PLAYBACK_QUOTE_NP,
    _POLYSEMOUS_NON_LIVE_PREFIXES,
    _POLYSEMOUS_SOURCE_NOUNS,
    _POSTDET_QUANTIFIERS,
    _POSTURE_VERBS_PAT,
    _PREDET_QUANTIFIERS,
    _PRINTED_MEDIUM_PHRASE_RE,
    _PRONOUN_ANTECEDENT_RE,
    _QUOTED_NAME_OPERAND,
    _QUOTED_NAME_REFERENCE,
    _ROLE_ASSERTION_TIME_RE,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _SENTENCE_SPLIT_RE,
    _SHUTDOWN_MANNER,
    _SIBLING_TAG_ADVERBIAL_TAIL,
    _SIBLING_TAG_INV_SUBJECT_SPLIT,
    _SIBLING_TAG_LEADING_PUNCT,
    _SIBLING_TAG_VERB_FIRST_RE,
    _SIBLING_TAG_VERB_RE,
    _SILENT_IN_WORD,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SOURCE_PREP_STOPS,
    _SOURCE_TAG_VERBS,
    _SUBJECT_MODAL_RE,
    _SUBJECT_PRONOUNS,
    _TAG_ADVERB,
    _TAG_ALIAS_TITLE,
    _TAG_DOTTED_TITLE,
    _TAG_OBJECT_PRONOUNS,
    _TAG_OTHER_TITLE,
    _TAG_OTHER_TITLE_START,
    _TAG_PERIOD,
    _TIME_UNIT,
    _UNRESOLVED_SOURCE_HEADS,
    _UNRESOLVED_SOURCE_MODS,
    _UPCOMING_QUOTE_HEAD,
    _WRITTEN_SOURCE_NOUNS,
)
from roxy_quote_marks import (
    _is_single_quote_opener,
    _record_single_quote_closer,
    _single_quote_span_limit,
)
from roxy_alias_identity import (
    _COMBINING_MARK_CHARS,
    _CONTINUATION_OWN_TAG_CLAUSE,
    _CONTINUATION_OWN_TAG_DETERMINER_INVERTED,
    _CONTINUATION_OWN_TAG_INVERTED,
    _CONTINUATION_OWN_TAG_INVERTED_NAMED,
    _CONTINUATION_OWN_TAG_NAMED_CLAUSE,
    _SIBLING_TAG_INTERJECTION_TAIL,
    _TAG_NAME,
    _TAG_WORD,
    _get_title_key,
    _is_valid_tag_name,
    _is_word_char,
)

# One source for the object-pronoun alternation (Rule 15).
_TAG_OBJECT = (rf"(?:(?-i:{'|'.join(sorted(_TAG_OBJECT_PRONOUNS))})"
               rf"|{_TAG_NAME})")


def _compile_speech_tag(before, after):
    """Keep the reporting clause and its raw capture bounds the same for both name reads."""
    return lazy_compile(
        rf"^[ \t]*(?:[,;][ \t]*)?(?:"
        rf"(?P<before>{before})(?:[ \t]+(?P<adv_before>{_TAG_ADVERB}))?[ \t]+"
        rf"(?:(?P<verb_before>{_SOURCE_TAG_VERBS})(?:[ \t]+(?P<adv_after>{_TAG_ADVERB}))?(?:[ \t]+to[ \t]+(?P<obj_b>{_TAG_OBJECT}))?|"
        rf"(?P<verb_told>told|tells)[ \t]+(?P<obj_t>{_TAG_OBJECT})(?:[ \t]+(?P<adv_after_t>{_TAG_ADVERB}))?)|"
        rf"(?P<verb_after>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>{after})"
        rf"(?:[ \t]+{_TAG_ADVERB})?(?:[ \t]+to[ \t]+(?P<obj_a>{_TAG_OBJECT}))?)"
        r"(?=[ \t]*(?:[,.!?:;。]|…(?!\w)))", re.IGNORECASE)


_SOURCE_SPEECH_TAG = _compile_speech_tag(
    rf"(?:{_TAG_ALIAS_TITLE}[ \t]+)?{_TAG_NAME}", rf"(?:{_TAG_OTHER_TITLE}[ \t]+)?{_TAG_NAME}")
# A second read can cross a period only inside a complete cast label. Keep
# the ordinary name grammar for objects, titles and continuation guards.
_TAG_INITIAL = rf"[^\W\d_][{_COMBINING_MARK_CHARS}{_SILENT_IN_WORD}]*\."
_DOTTED_SUBJECT = (rf"(?:{_TAG_DOTTED_TITLE}[ \t]+)?(?:{_TAG_WORD}[ \t]+){{0,2}}"
                   rf"{_TAG_WORD}\.[ \t]+(?:{_TAG_INITIAL}[ \t]+){{0,2}}"
                   rf"(?:{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}?|\d+)")
_DOTTED_SPEECH_TAG = _compile_speech_tag(_DOTTED_SUBJECT, _DOTTED_SUBJECT)
# A lowercase reporting verb the lists do not carry, followed immediately by
# a capitalised name, is the same inverted own-tag shape ("interposed Kit.",
# "came Kit's reply.", "was Kit's answer."). The first word must start
# lowercase and the next word must start uppercase, so a lowercase non-name
# clause ("somebody began.", "she added afterwards,") and a participle that
# names a character later ("fixing her eyes upon Elinor,") stay continuations.
_CONTINUATION_OWN_TAG_VERB_FIRST = lazy_compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    r"(?-i:[a-z])[^\W\d_]*[ \t]+"
    r"(?P<subject>(?-i:[A-Z])[\w’'-]*)"
    r"(?:[ \t]+[\w’'-]+(?:[ \t]+[\w’'-]+){0,2})?"
    r"(?=[ \t]*[,.!?:;])")
_CONTINUATION_COORDINATORS = frozenset({"and", "or"})
# A colon may introduce the tag ("No": Kit said it flatly.), and a tag may sit
# in parentheses ("No" (Kit said).) (#2454). A parenthesis holds a tag only
# when it is subject-first: a stage direction there ("(apostrophising Adèle)",
# "(with a faltering voice)") is the same speaker's action.
_CONTINUATION_COLON_INTRODUCER = lazy_compile(r"^[ \t]*:")
_CONTINUATION_PARENTHESISED_TAG = lazy_compile(r"^[ \t]*\((?P<tag>[^()]{1,80})\)")
# A period inside a title abbreviation ("Mrs. Bennet said.", "Col. Brandon
# said.") is a character _TAG_WORD cannot cross, so the continuation guards
# would miss the quotation's own tag or beat. This is a shape, not a second
# title list (Rule 15): any capitalised word of up to six letters followed by
# a period and a word that can follow a title has the period dropped before
# matching. The coordinated form is included ("Mr. and Mrs. Bennet said."),
# where the word after the first title is lowercase "and" (or "&") rather than
# the next capitalised name (#2391 r6 BLOCKER 2: stripping only before a
# capitalised word was how r4 lost the gate-2 fix). The flattened text is only
# tested; it never becomes evidence, and the direct read does not use it.
# Out-of-vocabulary titles ("Col.", "M.", "Messrs.") therefore work without
# extending #2388's NAME_TITLE_PREFIXES. A coordinated title may spell its
# conjunction as "&" ("Mr. & Mrs. Bennet said."); the guard shapes read words,
# so "&" is normalised to "and" before matching (#2391 r7 LOW 2), with or
# without spaces around it ("Mr.&Mrs. Bennet said.", #2454).
_CONTINUATION_AMPERSAND = lazy_compile(r"[ \t]*&[ \t]*")
_CONTINUATION_DOTTED_ABBREVIATION = lazy_compile(
    r"\b(?P<title>[A-Z][a-z]{0,5})\.(?=[ \t]+(?:[A-Z]|and\b))")
_PLURAL_QUANTIFIERS = _PREDET_QUANTIFIERS | (_POSTDET_QUANTIFIERS - {"each", "every"})
_DISPLAYED_ATTENTIVE_TITLES = frozenset({
    "attendant", "attorney", "bailiff", "butler", "clerk", "doorman",
    "juror", "lawyer", "magistrate", "nurse", "porter", "prosecutor",
    "steward", "usher", "waiter", "waitress", "warden", "witness",
})
_RENDERING_SURFACE_PAT = (
    r"(?:margin|page|wall|board|screen|panel|sign|placard|frame|border|"
    r"header|footer|column|sheet|card|label|poster|strip|plate|plaque|"
    r"stone|cover|line|row|grid|diagram|chart|map|legend|canvas|wood|glass|"
    r"mural|rail|banner)"
)
_VISUAL_SPEECH_CARRIER_PAT = (
    r"(?:speech\s+bubble|word\s+balloon|thought\s+bubble|dialogue\s+bubble|"
    r"caption|balloon|comic(?:\s+panel|\s+strip)?|cartoon|illustration|"
    r"drawing|portrait|picture|sketch|figurine|statue|carving|mural)"
)
_EXTERNAL_DEPICTION_CARRIER_PAT = (
    r"(?:portrait|picture|statue|figurine|carving|drawing|sketch|painting|mural)"
)
_LABEL_CODE_TOKEN_RE = lazy_compile(
    r"(?:\d[^\W_]*(?:[-'.][^\W_]+)*|"
    r"[^\W\d_][^\W_]{0,2}(?:-[^\W_]{1,3})*(?:\.[^\W_]{1,4})+)"
)
_LABEL_TERM_START_PAT = rf"(?:{_LABEL_CODE_TOKEN_RE.pattern}|{_EVIDENCE_WORD_PAT})"
_CURRENT_LABEL_MOD_PAT = (
    r"(?:full|complete|official|formal|current|present|new|actual|real|true|"
    r"proper|given|short|only|sole|usual|common|regular|registered|assigned|"
    r"designated|active|primary|main)"
)
_DEVICE_NAMING_VERB_PAT = (
    r"(?:called|labelled|labeled|named|nicknamed|dubbed|termed|titled|marked|inscribed|"
    r"stamped|known\s+as|referred\s+to\s+as)"
)
_DEVICE_MARK_VERB_PAT = r"(?:labelled|labeled|marked|inscribed|stamped|tagged)"
_CAUSATIVE_VERB_PAT = r"(?:have|had|get|got|gotten)"
_LOCAL_LABELED_OBJECT_RE = lazy_compile(
    rf"\b(?P<kind>{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:(?:on|in|by|beside|near|at|along)\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    r"(?:(?P<aux>is|was|are|were|being)\s+(?:(?P<now>now|still)\s+)?)?"
    rf"(?P<naming>{_DEVICE_NAMING_VERB_PAT})\s+"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_POSSESSIVE_LABELED_OBJECT_RE = lazy_compile(
    rf"\b(?P<kind>{_EVIDENCE_WORD_PAT})(?:'s|’s)\s+"
    rf"(?:(?P<surf>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?P<aux2>is|was)\s+(?:(?:(?P<now2>now|still)|also)\s+)?(?P<naming>{_DEVICE_MARK_VERB_PAT})\s+"
    rf"|(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+"
    r"(?P<aux>is|was)\s+(?:(?P<now>now|still)\s+)?)"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_COPULAR_LABELED_OBJECT_RE = lazy_compile(
    rf"[“\"«「『'‘](?P<term>{_LABEL_TERM_START_PAT}(?:\s+{_LABEL_TERM_START_PAT}){{0,4}})[”\"»」』'’]\s+"
    r"(?P<aux>is|was)\s+(?:(?P<now>now|still)\s+)?(?:(?:a|an|the)\s+)?"
    rf"(?:(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+(?:of|for|on)\s+(?:(?:a|an|the|this|that)\s+)?(?P<kind2>{_EVIDENCE_WORD_PAT})"
    rf"|(?P<kind>{_EVIDENCE_WORD_PAT})(?:(?:'s|’s)\s+(?:(?P<mod2>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot2>{_DEVICE_LABEL_NOUN_PAT}))?)\b",
    re.IGNORECASE,
)
_LOCAL_DEICTIC_LABELED_OBJECT_RE = lazy_compile(
    rf"\b(?:it\s+(?P<aux>is|was)\s+(?:(?:(?P<now>now|still)|also)\s+)?(?P<naming>{_DEVICE_NAMING_VERB_PAT})"
    rf"|{_CAUSATIVE_VERB_PAT}\s+(?P<causative_obj>it)\s+(?P<naming2>{_DEVICE_NAMING_VERB_PAT})"
    rf"|its\s+(?P<surf>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?P<aux3>is|was)\s+(?:(?:(?P<now3>now|still)|also)\s+)?(?P<naming3>{_DEVICE_MARK_VERB_PAT})"
    rf"|its\s+(?:(?P<mod>{_CURRENT_LABEL_MOD_PAT})\s+)?(?P<slot>{_DEVICE_LABEL_NOUN_PAT})\s+(?P<aux2>is|was)(?:\s+(?P<now2>now|still))?)"
    rf"\s+(?:(?:a|an|the)\s+)?[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.IGNORECASE,
)
_LOCAL_GLOSSED_OBJECT_RE = lazy_compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT})"
    r"(?:\s*(?:,\s*)?which\s+(?:means|denotes|signifies|translates\s+(?:as|to))\s+|"
    r"\s+(?:means|denotes|signifies|translates\s+(?:as|to))\s+|"
    rf"\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}|"
    rf"\s*,\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}|"
    rf"\s*\(\s*(?:(?:a|an|the)\s+)?(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}})"
    rf"[“\"«「『'‘]?(?P<gloss>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_LOCAL_META_WORD_RE = lazy_compile(
    r"\b(?:the\s+)?(?:word|term|letters|characters|glyphs)\s+"
    rf"(?:for\s+(?:(?:a|an|the)\s+)?{_EVIDENCE_WORD_PAT}\s+(?:is|was)\s+)?"
    rf"[“\"«「『'‘]?(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
# Passive surface inscription ONLY: requires explicit `be` auxiliary or a
# preceding text-carrier noun (`the word/letters X printed/painted on ...`).
_LOCAL_PASSIVE_BE_SURFACE_RE = lazy_compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT})\s+(?:is|was|are|were)\s+"
    r"(?:printed|written|inscribed|carved|engraved|etched|drawn|painted|"
    r"stamped|chalked|scrawled|embossed)\s+"
    rf"(?:on|in|into|onto|along|across|upon)\s+(?:a|an|the)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_RENDERING_SURFACE_PAT}\b",
    re.IGNORECASE,
)
_LOCAL_HEAD_INSCRIBED_SURFACE_RE = lazy_compile(
    r"\b(?:word|term|letters|name|text|label|sign|inscription|characters|"
    rf"glyphs|mark|symbol)\s+[“\"«「『'‘]?(?P<term>{_EVIDENCE_WORD_PAT})[”\"»」』'’]?\s+"
    r"(?:printed|written|inscribed|carved|engraved|etched|drawn|painted|"
    r"stamped|chalked|scrawled|embossed)\s+"
    r"(?:on|in|into|onto|along|across|upon)\b",
    re.IGNORECASE,
)
_LOCAL_INSCRIBED_OBJECT_RE = lazy_compile(
    r"\b(?:printed|written|carved|painted|drawn|etched|engraved|inscribed|"
    r"stamped|chalked|scrawled|typed|blinking|glowing|flashing|illuminated|"
    rf"embossed|raised)\s+(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_LOCAL_DET_NON_ASCII_RE = lazy_compile(
    r"\b(?:a|an|the|this|that|these|those|each|every|some|several|"
    r"two|three|four|five|six|seven|eight|nine|ten)\s+"
    rf"(?P<term>{_EVIDENCE_WORD_PAT})",
    re.IGNORECASE,
)
_STRICT_NON_LIVE_PREDICATE_PAT = (
    r"(?:muted|printed|illustrated|drawn|carved|sculpted|recorded|projected|"
    r"engraved|etched|bound|published|laminated|on\s+page\b)"
)
_SURFACE_DEPICTION_PREDICATE_RE = lazy_compile(
    r"^(?:is|was|are|were)\s+(?:painted|sketched|framed|displayed|shown)\s+"
    rf"(?:(?:on|onto|into|upon|across|along)\s+(?:a|an|the)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_RENDERING_SURFACE_PAT}\b|"
    rf"with\s+(?:a|an)\s+{_VISUAL_SPEECH_CARRIER_PAT}\b|"
    r"as\s+(?:a|an)\s+(?:portrait|figure|mural|cartoon|comic|character|illustration|drawing|sketch)\b)",
    re.IGNORECASE,
)
_COPULAR_PRINT_PREDICATE_RE = lazy_compile(
    r"^(?:(?:is|was|are|were)\s+(?:(?:only|just|merely|simply)\s+)?|"
    r",\s+(?:(?:only|just|merely|simply)\s+)?|"
    r";\s*it\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?)"
    rf"(?:a|an|the)\s+(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})\b",
    re.IGNORECASE,
)
_DEPICTION_MEDIUM = (
    r"(?:comic|cartoon|panel|poster|picture|portrait|drawing|painting|"
    r"illustration|mural|strip|canvas|board|sketch|print|etching|book)"
)
_DEPICTION_LOCATION_MEDIUM = (
    rf"(?:{_DEPICTION_MEDIUM}|(?:(?:speech|word|thought|dialogue)\s+)?(?:bubble|balloon)|caption)"
)
_DEPICTION_ART_NP = (
    rf"(?:a|an|the|this|that)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{_DEPICTION_LOCATION_MEDIUM}\b"
)
_DEPICTION_LOCATION_PP_PAT = rf"(?:from\s+)?(?:in|inside|within)\s+{_DEPICTION_ART_NP}"
_DEPICTION_SPEECH_ORIGIN_PREFIX = (
    rf"(?P<prep>from(?:\s+(?:behind|beneath|under|beside|by|near|above|over|on|at))?"
    rf"|at|in|inside|within|behind|beneath|under|on)\s+"
    rf"{_DEPICTION_LANDMARK_NP}\s+(?:in|inside|within)\s+"
)
_DEPICTION_SPEECH_ORIGIN_PP_PAT = _DEPICTION_SPEECH_ORIGIN_PREFIX + _DEPICTION_ART_NP
_DEPICTION_CONTAINED_LANDMARK_PP_PAT = (
    rf"(?:in|inside|within)\s+{_DEPICTION_LANDMARK_NP}\s+(?:in|inside|within)\s+{_DEPICTION_ART_NP}"
)
_DEPICTION_LOCATION_RE = lazy_compile(
    rf"^(?:(?:then|now|meanwhile|still)\s*,?\s*)?"
    rf"(?:{_DEPICTION_LOCATION_PP_PAT}|{_DEPICTION_SPEECH_ORIGIN_PP_PAT}),?\s+",
    re.IGNORECASE,
)
_DEPICTION_POST_SUBJECT_LOC_RE = lazy_compile(
    rf"^(?:(?:still|right)\s+)?(?:{_DEPICTION_LOCATION_PP_PAT}|{_DEPICTION_CONTAINED_LANDMARK_PP_PAT})",
    re.IGNORECASE,
)
_DEPICTION_LOCATION_SEARCH_RE = lazy_compile(
    rf"\b{_DEPICTION_LOCATION_PP_PAT}",
    re.IGNORECASE,
)
# An unfamiliar medium can be identified by its own depiction predicate.
_DEPICTION_ORIGIN_ART_NP = rf"(?:{_DEPICTION_ART_NP}|(?:the|this|that)\s+(?P<medium>{_EVIDENCE_WORD_PAT}))"
_DEPICTING_SUBJECT_RE = lazy_compile(
    rf"^(?:the|this|that|a|an)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?(?P<head>{_EVIDENCE_WORD_PAT})"
    r"(?:\s+(?:marked|labelled|labeled|titled)\s+(?:“[^”]+”|\"[^\"]+\"))?"
    r"\s+(?:depicts?|portrays?|illustrates?)\s+",
    re.I,
)
_DEPICTION_SPEECH_ORIGIN_SEARCH_RE = lazy_compile(
    rf"\b{_DEPICTION_SPEECH_ORIGIN_PREFIX}{_DEPICTION_ORIGIN_ART_NP}",
    re.IGNORECASE,
)
_DEPICTION_LOC_NEGATED_RE = lazy_compile(
    r"\b(?:not|never|rather\s+than|instead\s+of)\s*$",
    re.IGNORECASE,
)
_DEPICTION_VERB_TRIGGER_RE = lazy_compile(
    rf"\b{_DEPICTION_MEDIUM}\s+"
    r"(?:(?:beside|by|near|above|below|under|behind|opposite|"
    r"labelled|labeled|marked|titled|captioned|inscribed)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}(?:“[^”\n]+”|\"[^\"\n]+\"|{_EVIDENCE_WORD_PAT})\s+)?"
    r"(?:depicts?|illustrates?|portrays?|shows?|draws?|sketches?|paints?|features?)\s+",
    re.IGNORECASE,
)
_CARRIER_PREP_TRIGGER_RE = lazy_compile(
    rf"\b(?P<carrier>{_VISUAL_SPEECH_CARRIER_PAT})\s+"
    r"(?:for|of|above|beside|under|below|from)\s+",
    re.IGNORECASE,
)
_POSSESSIVE_CARRIER_RE = lazy_compile(
    rf"\b(?P<role>{_EVIDENCE_WORD_PAT})(?:'s|’s)\s+"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+)?{_VISUAL_SPEECH_CARRIER_PAT}\b",
    re.IGNORECASE,
)
_POLYSEMOUS_READ_VERB_RE = lazy_compile(
    r"\b(?:read|reads|reading|open|opens|"
    r"flip\s+through)\s+(?:a|an|the|this|that|our|my|his|her|their)\s+"
    rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
    re.IGNORECASE,
)
_POLYSEMOUS_LISTEN_VERB_RE = lazy_compile(
    r"\b(?:listen\s+to|speak\s+(?:to|with)|talk\s+(?:to|with)|ask)\s+"
    r"(?:a|an|the|our|my|his|her|their)\s+"
    rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
    re.IGNORECASE,
)
_DEPICTION_COORD_VERB_SPLIT_RE = lazy_compile(
    rf"\b(?:and|to)\s+(?=(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|speak|speaks|spoke|"
    r"say|says|said|pose|poses|posed|utter|utters|uttered|voice|voices|voiced)\b)",
    re.IGNORECASE,
)
_DEPICTION_EMBODIED_PRED_RE = lazy_compile(
    rf"^(?:is|was|are|were|{_EMBODIED_LIVE_VERBS_PAT})"
    r"(?:\s+(?:forward|closer|back|near|out|up|down|still|quietly|softly|slowly|then|now|again|"
    r"(?:to|toward|towards)\s+(?:me|us|him|her|them)))*$",
    re.IGNORECASE,
)
_DEPICTION_STATIC_POSTURE_PRED_RE = lazy_compile(
    r"^(?:is|was|are|were|stands?|stood|sits?|sat|knelt|kneels?|waits?|waited|stays?|stayed|remains?|remained)"
    r"(?:\s+(?:still|quietly|softly|then|now|again))*$",
    re.IGNORECASE,
)
_DEPICTION_SPEECH_PRED_RE = lazy_compile(
    r"^(?:(?:will|shall|would|can)\s+)?"
    rf"(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|speak|speaks|spoke|say|says|said|pose|poses|posed|utter|utters|uttered|voice|voices|voiced)"
    r"(?:\s+out)?"
    r"(?:\s+(?:(?:to|toward|towards)\s+)?(?:me|us|him|her|them))?"
    r"(?:\s+(?:(?:a|an|the|this|that|his|her|their|my|our)\s+"
    r"(?:(?:next|following|upcoming|own|first|second|same|recorded|printed|written|spoken|new)\s+){0,2}"
    r"(?:words?|lines?|questions?|prompts?|remarks?|utterances?|sentences?|messages?|statements?)"
    r"|something|it))?"
    r"(?:,?\s*(?:aloud|loudly|softly|quietly|again|still|right|directly|there|here|"
    r"herself|himself|themselves|in\s+person|personally|face[- ]to[- ]face))*$",
    re.IGNORECASE,
)
_DEPICTION_SPEECH_RESET_RE = lazy_compile(
    r"(?:^(?:asks?|asked|speaks?|spoke|says?|said|poses?|posed)\b|"
    r"\b(?:and\s+(?:asks?|asked|speaks?|spoke|says?|said|poses?|posed)|"
    r"to\s+(?:ask|speak|say|pose))\b)",
    re.IGNORECASE,
)
_ROLE_FRONTED_SUBORDINATE_RE = lazy_compile(
    r"^(?:although|though|even\s+though|while|whereas)\s+(?P<sub_body>[^,;]+),\s+(?P<main>.+)$",
    re.IGNORECASE,
)
_ROLE_CLAUSE_SPLIT_RE = lazy_compile(
    r";(?!\s*it\s+(?:is|was)\b)|,\s*\b(?:but|yet|however|while|whereas)\b|\b(?:but|yet|however|while|whereas)\b|,\s+and\b",
    re.IGNORECASE,
)
_CO_PRESENCE_PHRASE_RE = lazy_compile(
    r"\b(?:(?:beside|next\s+to|in\s+front\s+of|before|across\s+from|facing|near)\s+"
    r"(?:her|him|them|me|us|the\s+(?:guide|clerk|curator|nurse|usher|messenger|speaker))\b|"
    r"at\s+(?:her|his|their|my|our)\s+side\b|"
    r"in\s+the\s+same\s+room\b|"
    r"under\s+(?:his|her|their)\s+nose\b)",
    re.IGNORECASE,
)
_IDIOMATIC_STOOD_TO_RE = lazy_compile(r"\bstood\s+to\s+[^\W\d_]+\b", re.IGNORECASE)
_SIBLING_TAG_AFTER_WORDS = frozenset({
    "across", "after", "again", "aloud", "and", "as", "at", "away", "back",
    "before", "behind", "beside", "down", "from", "in", "into", "now", "off",
    "on", "once", "onto", "out", "over", "still", "then", "through", "to",
    "toward", "towards", "under", "up", "while", "with", "without",
})
_SIBLING_TAG_NEXT_TOKEN_RE = lazy_compile(r"^[ \t]+([^\s.,;:!?…—–\-\(\[\)\]]+)")
_SIBLING_TAG_NOT_PARTICIPLE = frozenset({
    "anything", "everything", "nothing", "something", "thing",
})


def _normalize_evidence_text(text):
    """Normalize text to NFC for evidence comparison without mutating source text."""
    return unicodedata.normalize("NFC", text)


def _is_evidence_letter(char):
    return unicodedata.category(char).startswith("L")


def _is_evidence_upper_initial(text):
    nfc = _normalize_evidence_text(text)
    return bool(nfc) and unicodedata.category(nfc[0]) in ("Lu", "Lt")


def _is_evidence_lower_word(word):
    nfc = _normalize_evidence_text(word)
    has_lower = False
    for char in nfc:
        category = unicodedata.category(char)
        if category in ("Lu", "Lt"):
            return False
        if category == "Ll":
            has_lower = True
    return has_lower


def _has_non_ascii_letter(word):
    nfc = _normalize_evidence_text(word)
    return any(ord(char) > 127 and unicodedata.category(char).startswith("L")
               for char in nfc)


def _strip_possessive(word):
    """Return the noun/name stem of a possessive token, or None if not possessive."""
    if len(word) > 2 and word[-2:] in ("'s", "’s"):
        return word[:-2]
    if len(word) >= 2 and word[-1] in ("'", "’") and word[-2].casefold() == "s":
        return word[:-1]
    return None


def _is_evidence_word(word, *, allow_period=True, allow_possessive=False):
    """True when `word` is a Unicode word token (combining marks preserved)."""
    nfc = _normalize_evidence_text(word)
    if not nfc:
        return False
    if allow_period and nfc.endswith("."):
        nfc = nfc[:-1]
        if not nfc:
            return False
    if allow_possessive:
        stem = _strip_possessive(nfc)
        if stem is not None:
            nfc = stem
    if not nfc or not _is_evidence_letter(nfc[0]):
        return False
    for index, char in enumerate(nfc):
        if _is_word_char(char) or char == "-":
            continue
        if char in ("'", "’"):
            if (0 < index < len(nfc) - 1
                    and _is_word_char(nfc[index - 1])
                    and _is_word_char(nfc[index + 1])):
                continue
            return False
        return False
    return True


def _matches_noun_set(word, noun_set):
    return _canonical_role_stem(word, noun_set) is not None


def _is_plural_human_form(word_cf):
    return (word_cf.endswith("s")
            or word_cf.endswith("men")
            or word_cf in _IRREGULAR_HUMAN_PLURALS)


def _is_valid_np_words(words):
    if not words:
        return False
    for word in words:
        nfc = _normalize_evidence_text(word)
        if not _is_evidence_word(nfc, allow_period=True, allow_possessive=True):
            return False
        if nfc.endswith(".") and nfc[:-1].casefold() not in DOTTED_TITLE_PREFIXES:
            return False
    return True


def _is_valid_device_label_words(words):
    """True when `words` can form an established quoted or unquoted device label."""
    if not 1 <= len(words) <= 5:
        return False
    for word in words:
        nfc = _normalize_evidence_text(word)
        if _LABEL_CODE_TOKEN_RE.fullmatch(nfc):
            continue
        if not _is_evidence_word(nfc, allow_period=True, allow_possessive=True):
            return False
        if nfc.endswith(".") and nfc[:-1].casefold() not in DOTTED_TITLE_PREFIXES:
            return False
    return True


def _is_valid_proper_name_words(words):
    if not 1 <= len(words) <= 3:
        return False
    norm_words = [_normalize_evidence_text(w) for w in words]
    first_cf = norm_words[0].casefold().rstrip(".")
    if first_cf in _DISPLAYED_DETERMINERS or first_cf in _NON_PERSON_NAME_WORDS:
        return False
    for word in norm_words:
        if not _is_evidence_word(word, allow_period=True) or not _is_evidence_upper_initial(word):
            return False
        if word.casefold().endswith(("'s", "’s", "'", "’")):
            return False
        bare = word.rstrip(".")
        bare_cf = bare.casefold()
        if word.endswith(".") and bare_cf not in DOTTED_TITLE_PREFIXES:
            return False
        if (_matches_noun_set(bare_cf, _WRITTEN_SOURCE_NOUNS)
                or bare_cf in _NUMBER_WORDS
                or (len(bare) == 1 and len(norm_words) > 1 and not word.endswith("."))):
            return False
    return True


def _parse_subject_np(words, *, allow_capitalized_det=True):
    """Parse a reporting subject into a structured mention before entity resolution."""
    if not 1 <= len(words) <= 6:
        return None
    norm = [_normalize_evidence_text(w) for w in words]
    if len(norm) == 1 and norm[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
        return {"kind": "pronoun"}

    # Determined / quantified NP: [all|both (of)] [det] [num|quant] [mods*] head
    first = norm[0]
    cap_ok = (allow_capitalized_det or _is_evidence_lower_word(first)
              or first.isascii() and first.isdigit())
    if cap_ok and len(norm) >= 2:
        idx = 0
        predet = det = quant = None
        num_val = None
        if norm[idx].casefold() in _PREDET_QUANTIFIERS:
            predet = norm[idx].casefold()
            idx += 1
            if (idx + 1 < len(norm) and norm[idx].casefold() == "of"
                    and norm[idx + 1].casefold() in _DISPLAYED_DETERMINERS):
                idx += 1
        if idx < len(norm) and norm[idx].casefold() in _DISPLAYED_DETERMINERS:
            det = norm[idx].casefold()
            idx += 1
        if idx < len(norm):
            tok = norm[idx]
            tok_cf = tok.casefold()
            if tok.isascii() and tok.isdigit():
                num_val = int(tok)
                idx += 1
            elif tok_cf in _NUMBER_WORDS:
                num_val = 0 if tok_cf == "zero" else (1 if tok_cf == "one" else 2)
                idx += 1
            elif predet is None and tok_cf in _POSTDET_QUANTIFIERS:
                quant = tok_cf
                idx += 1
        if (predet or det or num_val is not None or quant) and idx < len(norm):
            rest = norm[idx:]
            if all(_is_evidence_word(w, allow_period=False)
                   and _is_evidence_lower_word(w)
                   and not w.casefold().endswith(("'s", "’s", "'", "’"))
                   for w in rest):
                if num_val == 0:
                    return {"kind": "inanimate"}
                modifiers = tuple(w.casefold() for w in rest[:-1])
                head = rest[-1].casefold()
                if any(m in _NON_SUBJECT_TAG_WORDS for m in modifiers):
                    return {"kind": "inanimate"}
                needs_plural = (
                    predet in _PLURAL_QUANTIFIERS
                    or (num_val is not None and num_val >= 2)
                    or quant in _PLURAL_QUANTIFIERS
                )
                if needs_plural and not _is_plural_human_form(head):
                    return {"kind": "unclassified_np"}
                return {
                    "kind": "np",
                    "modifiers": modifiers,
                    "head": head,
                    "det": det,
                    "predet": predet,
                    "num_val": num_val,
                }
            if det is not None and predet is None and num_val is None and quant is None:
                role_toks, name_toks = _split_appositive_role_name(rest)
                if (role_toks is not None
                        and all(_is_evidence_word(w, allow_period=False)
                                and _is_evidence_lower_word(w)
                                and not w.casefold().endswith(("'s", "’s", "'", "’"))
                                for w in role_toks)):
                    modifiers = tuple(w.casefold() for w in role_toks[:-1])
                    head = role_toks[-1].casefold()
                    if any(m in _NON_SUBJECT_TAG_WORDS for m in modifiers):
                        return {"kind": "inanimate"}
                    if not _is_plural_human_form(head):
                        return {
                            "kind": "role_name_np",
                            "modifiers": modifiers,
                            "head": head,
                            "det": det,
                            "name_tokens": name_toks,
                        }

    if _is_valid_proper_name_words(norm):
        if (len(norm) == 2 and not norm[0].endswith(".")
                and norm[0].casefold() in _DISPLAYED_ATTENTIVE_TITLES
                and norm[1].casefold() not in _DISPLAYED_ATTENTIVE_TITLES):
            return {"kind": "office_title_name", "tokens": tuple(norm)}
        return {"kind": "proper_name", "tokens": tuple(norm)}

    if (1 <= len(norm) <= 3
            and all(_is_evidence_word(w, allow_period=False)
                    and _is_evidence_lower_word(w)
                    and not w.casefold().endswith(("'s", "’s", "'", "’"))
                    for w in norm)):
        if any(w.casefold() in _NON_SUBJECT_TAG_WORDS
               or _matches_noun_set(w, _INANIMATE_WRITTEN_SOURCE_NOUNS)
               or _matches_noun_set(w, _INANIMATE_RECIPIENT_NOUNS)
               for w in norm):
            return {"kind": "inanimate"}
        if len(norm) == 1:
            word_cf = norm[0].casefold()
            human_stem = _canonical_role_stem(word_cf, _HUMAN_ROLE_NOUNS)
            if human_stem is not None and _is_plural_human_form(word_cf):
                return {"kind": "bare_role", "head": human_stem}
            if _matches_noun_set(word_cf, _POLYSEMOUS_SOURCE_NOUNS):
                return {"kind": "unclassified_bare"}
        if (not any(_matches_noun_set(w, _WRITTEN_SOURCE_NOUNS) for w in norm)
                and any(_has_non_ascii_letter(w) for w in norm)):
            return {"kind": "lowercase_unicode_name",
                    "tokens": tuple(w.casefold() for w in norm)}
        return {"kind": "unclassified_bare"}
    return None
_USAGE_DEVICE_HEAD_PAT = "(?:" + "|".join(sorted(_MEDIA_DEVICE_ANCHORS)) + r")(?:es|s)?"
_LOCAL_ACTIVE_USAGE_RE = lazy_compile(
    rf"(?:(?P<caller>(?:(?:the|our|their|his|her|my|this|that|another|an?)\s+(?:(?:very\s+)?same\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?{_EVIDENCE_WORD_PAT})\s+"
    r"(?P<use>(?:still|now|no longer)\s+calls?|stopped\s+calling)|(?P<universal>nobody|no one)\s+calls?)\s+"
    rf"(?:(?:the|an?|another|this|that)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<kind>it|{_USAGE_DEVICE_HEAD_PAT})\s+[“\"«「『'‘]?(?P<term>{_LABEL_TERM_START_PAT})",
    re.I,
)
_NP_POST_MODIFIER_STOPS = frozenset({
    "about", "above", "across", "after", "against", "along", "and", "are",
    "around", "as", "at", "before", "behind", "below", "beneath", "beside",
    "between", "beyond", "but", "by", "called", "fixed", "for", "from",
    "hanging", "in", "inscribed", "inside", "into", "is", "labeled",
    "labelled", "leaning", "marked", "mounted", "named", "near", "next",
    "of", "off", "on", "onto", "opposite", "or", "outside", "over", "past",
    "placed", "playing", "running", "set", "sitting", "stamped", "standing",
    "that", "through", "titled", "to", "toward", "towards", "under", "was",
    "were", "when", "where", "whereas", "which", "while", "who", "whom",
    "whose", "will", "with", "without",
})
_EMBEDDED_INTERROGATIVE_RE = lazy_compile(
    r"\b(?:whether|"
    r"(?:wonders?|wondered|wondering|asks?|asked|asking|doubts?|doubted|doubting|"
    r"questions?|questioned|questioning|checks?|checked|checking|"
    r"guesses?|guessed|guessing|supposes?|supposed|speculates?|speculated|"
    r"suspects?|suspected|hopes?|hoped|fears?|feared|imagines?|imagined|"
    r"unsure|uncertain|not\s+(?:sure|certain)|"
    r"(?:can(?:not|['’]t)|could(?:n['’]t|\s+not))\s+(?:tell|know|confirm|say|be\s+sure)|"
    r"(?:does|did|do)(?:n['’]t|\s+not)\s+(?:know|confirm|say)|"
    r"(?:has|have|had)(?:n['’]t|\s+not)\s+confirmed)\s+(?:whether|if|that)|"
    r"if(?=\s+(?:the|this|that|a|an|he|she|they|it|someone|somebody)\b))\b",
    re.IGNORECASE,
)
_EPISTEMIC_POSSIBILITY_MODAL_RE = lazy_compile(
    r"\b(?:may|might|could(?!['’]t\b|\s+(?:not|never)\b))\b",
    re.IGNORECASE,
)
_LISTENER_VP_RE = lazy_compile(
    rf"^(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"(?:{_LISTENER_DIRECT_VP_PAT}|{_LISTENER_POSTURE_VP_PAT})",
    re.IGNORECASE,
)
_LISTENER_PARTICIPLE_TAIL_RE = lazy_compile(
    r"^,\s*(?:listening|waiting|watching|keeping\s+(?:quiet|still|silent)|"
    r"staying\s+(?:quiet|still|silent)|remaining\s+(?:quiet|still|silent)|"
    r"holding\s+(?:still|silent|quiet))\b",
    re.IGNORECASE,
)
_OBSERVER_NEGATED_INACTION_VP_RE = lazy_compile(
    rf"^(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"{_OBSERVER_NEG_AUX_PAT}\s+"
    rf"(?:(?:{_LY_MODIFIER}|even|so\s+much\s+as)\s+)?"
    rf"{_OBSERVER_INACTION_VERB_PAT}\b",
    re.IGNORECASE,
)
_EMPHATIC_REFLEXIVES = frozenset({
    "herself", "himself", "myself", "ourselves", "themselves", "yourself", "yourselves",
})


def _strip_emphatic_reflexive(tokens):
    """Drop a trailing emphatic human reflexive (`the keeper Ari herself` -> `the keeper Ari`)."""
    if len(tokens) >= 2 and tokens[-1].casefold() in _EMPHATIC_REFLEXIVES:
        return tokens[:-1]
    return tokens
_SOURCE_TERM_RE = lazy_compile(rf"{_QUOTED_NAME_REFERENCE.pattern}|{_CLAUSE_TOKEN_RE.pattern}")


def _get_source_operand_text(phrase, context):
    """Restore quoted names only while reading the noun phrase of a parsed predicate."""
    if not context or "“#" not in phrase:
        return phrase

    def restore(reference):
        operand = _QUOTED_NAME_OPERAND.match(context, int(reference[1]))
        return operand[0] if operand else reference[0]

    return _QUOTED_NAME_REFERENCE.sub(restore, phrase)


def _extract_governing_np(phrase, context=""):
    """Parse the leading governing NP before any post-modifying PP/relative/clause."""
    phrase = _get_source_operand_text(phrase, context)
    operand = _QUOTED_NAME_OPERAND.match(phrase.strip())
    if operand:
        return {"det": None, "tokens": tuple(operand[1].split()), "quoted_name": True}
    head_clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", phrase.strip(), maxsplit=1)[0]
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    if not raw_tokens:
        return None
    idx = 0
    det = None
    first_cf = raw_tokens[0].casefold()
    if first_cf in _DISPLAYED_DETERMINERS or first_cf == "its":
        det = first_cf
        idx = 1
    words = []
    for tok in raw_tokens[idx:idx + 8]:
        if tok.casefold() in _NP_POST_MODIFIER_STOPS:
            break
        words.append(tok)
    if not words:
        return None
    words = list(_strip_emphatic_reflexive(tuple(words)))
    return {"det": det, "tokens": tuple(words)}


def _extract_trailing_np(phrase):
    """Extract the rightmost NP antecedent before a relative pronoun (`beside the intercom`)."""
    cleaned = phrase.strip()
    if not cleaned:
        return ""
    postposed = re.search(
        rf"\b(?P<name>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s*,\s*"
        r"(?:the|a|an|this|that|our|my|his|her|their)\s+[^,.;:!?]+$",
        cleaned,
        re.IGNORECASE,
    )
    if postposed:
        name_toks = _CLAUSE_TOKEN_RE.findall(postposed.group("name"))
        if _is_valid_proper_name_words(name_toks):
            return postposed.group(0).strip()
    seg = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", cleaned)[-1].strip()
    toks = [match[0] for match in _SOURCE_TERM_RE.finditer(seg)]
    if not toks:
        return ""
    collected = []
    found_det = False
    for tok in reversed(toks[-6:]):
        tok_cf = tok.casefold()
        if tok_cf in _DISPLAYED_DETERMINERS or tok_cf == "its":
            collected.append(tok)
            found_det = True
            break
        if (tok_cf in _SOURCE_PREP_STOPS
                or tok_cf in _NP_POST_MODIFIER_STOPS
                or (collected and _CLAUSE_VERB_STOP_RE.match(tok))):
            break
        if collected and re.fullmatch(
            r"(?:stands?|stood|sits?|sat|waits?|waited|watches?|watched|"
            r"listens?|listened|looks?|looked|sees?|saw|faces?|faced|"
            r"holds?|held|points?|pointed|turns?|turned|steps?|stepped)",
            tok_cf,
        ):
            break
        collected.append(tok)
    if not collected:
        return ""
    result = list(reversed(collected))
    if not found_det:
        # Without a determiner, keep only trailing uppercase proper-name words if present.
        trailing_upper = []
        for tok in reversed(result):
            if _is_evidence_upper_initial(tok) or _QUOTED_NAME_REFERENCE.fullmatch(tok):
                trailing_upper.append(tok)
            else:
                break
        if trailing_upper:
            result = list(reversed(trailing_upper))
    return " ".join(result)


def _split_appositive_role_name(toks):
    """Split `[mod*] <role> <ProperName>` into `(role_tokens, name_tokens)`, or `(None, None)`."""
    if len(toks) < 2:
        return None, None
    for i, tok in enumerate(toks):
        if _is_evidence_upper_initial(tok):
            if i == 0:
                return None, None
            role_toks = tuple(toks[:i])
            name_toks = tuple(toks[i:])
            if (all(_is_evidence_lower_word(w) for w in role_toks)
                    and _is_valid_proper_name_words(list(name_toks))):
                return role_toks, name_toks
            return None, None
    return None, None


def _is_non_human_role_word(word, context=""):
    """True when `word` is an inanimate, polysemous, unresolved, or non-noun token."""
    word_cf = word.casefold()
    return (
        _matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
        or _matches_noun_set(word, _NON_LIVE_MODIFIERS)
        or _matches_noun_set(word, _POLYSEMOUS_SOURCE_NOUNS)
        or _matches_noun_set(word, _DEPICTION_OBJECT_NOUNS)
        or word_cf in _UNRESOLVED_SOURCE_HEADS
        or word_cf in _UNRESOLVED_SOURCE_MODS
        or word_cf in _NON_SUBJECT_TAG_WORDS
        or (bool(context) and _context_labels_noun_as_object(context, word_cf))
    )


def _is_context_attested_human_role(role_word, full_context):
    """True when `full_context` attests `role_word` in a live human subject mention."""
    if not full_context or not role_word or _is_non_human_role_word(role_word, full_context):
        return False
    role_cf = role_word.casefold()
    role_pat = re.escape(role_cf)
    mention_re = re.compile(
        r"\b(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{role_pat}s?)\b",
        re.IGNORECASE,
    )
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b", full_context, flags=re.I):
        sent = _EPONYM_CLAUSE_STRIP_RE.sub("", clause.strip())
        if not sent:
            continue
        for match in mention_re.finditer(sent):
            mod_toks = _CLAUSE_TOKEN_RE.findall(match.group("mods") or "")
            if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                   or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS) for m in mod_toks):
                continue
            prefix = sent[:match.start()].rstrip()
            if prefix and prefix.casefold() not in {"now", "then"}:
                continue
            predicate = sent[match.end():]
            # Step past up to 3 trailing proper-name words (`The watchmaker Ari is here`).
            for _ in range(3):
                next_name = re.match(rf"\s+({_EVIDENCE_WORD_PAT})(?![\w'-])", predicate)
                if next_name and _is_evidence_upper_initial(next_name.group(1)):
                    predicate = predicate[next_name.end():]
                else:
                    break
            if _DISTANT_PERSON_RE.search(predicate):
                continue
            if re.match(
                rf"\s+(?:(?:herself|himself|themselves)\s+)?"
                rf"(?:is\s+here|are\s+here|was\s+here|were\s+here|entered|"
                rf"{_EMBODIED_LIVE_VERBS_PAT}|{_LISTENER_DIRECT_VP_PAT}|"
                rf"(?:will|shall|can)\s+(?:ask|deliver|speak|read|pose))\b",
                predicate,
                re.IGNORECASE,
            ):
                explicit_print, depicted, _live = _resolve_role_referent_evidence(
                    full_context, role_cf, (), is_polysemous=False, is_trailing=False,
                )
                if not explicit_print and not depicted:
                    return True
    return False


def _context_labels_noun_as_object(context, noun_cf):
    """True when `context` explicitly labels/marks `noun_cf` as an object."""
    for match in _LOCAL_LABELED_OBJECT_RE.finditer(context):
        if (match["naming"].casefold() in {"named", "called", "known as"}
                and _matches_noun_set(match["kind"], _HUMAN_ROLE_NOUNS)):
            continue
        if _canonical_role_stem(match.group("kind"), {noun_cf}) is not None:
            return True
    return False


def _is_valid_listener_tail(tail):
    """True when `tail` contains only adverbial/PP/participial listener modifiers."""
    rest = tail.strip()
    while rest:
        part = _LISTENER_PARTICIPLE_TAIL_RE.match(rest)
        if part:
            rest = rest[part.end():].strip()
            continue
        return not _LISTENER_TAIL_FORBIDDEN_RE.search(rest)
    return True


def _is_observer_negated_inaction_vp(cleaned):
    """True when a subjectless negated VP expresses only passive observer inaction."""
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    match = _OBSERVER_NEGATED_INACTION_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_pure_listener_vp(vp):
    """True when a subjectless coordinated VP expresses only listening/waiting/attention."""
    cleaned = vp.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 120:
        return False
    if _is_observer_negated_inaction_vp(cleaned):
        return True
    if _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned) or _LISTENER_NEGATION_RE.search(cleaned):
        return False
    match = _LISTENER_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])
_DEVICE_CANCEL_ACTION_RE = lazy_compile(
    r"\b(?:cancels?|cancelled|canceled|overrides?|overrode|replaces?|replaced|ignores?|ignored|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to|ceases?\s+to|ceased\s+to)\b",
    re.IGNORECASE,
)
_NO_UPCOMING_QUOTE_RE = lazy_compile(rf"\bno\s+{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_PLAYBACK_QUOTE_NP_RE = lazy_compile(rf"\b{_PLAYBACK_QUOTE_NP}\b", re.IGNORECASE)


def _has_asserted_cancel_action(clause):
    match = _DEVICE_CANCEL_ACTION_RE.search(clause)
    if not match or re.search(r"\b(?:if|unless|whether)\b", clause, re.I):
        return False
    lead = clause[:match.start()].strip()
    if not lead:
        return True
    actor = _extract_clause_subject_np(clause, clause)
    if not actor:
        return False
    words = ([actor["det"]] if actor["det"] else []) + list(actor["tokens"])
    subject = " ".join(words).casefold()
    lead = lead.casefold()
    if lead == subject:
        return True
    return lead.startswith(subject + " ") and bool(re.fullmatch(
        rf"(?:(?:has|had|did) )?{_SHUTDOWN_MANNER}", lead[len(subject) + 1:] + " "))


def _clause_negates_upcoming_source(clause, *, allow_elliptic=False):
    """True when `clause` explicitly negates an upcoming-utterance source binding."""
    if _NO_UPCOMING_QUOTE_RE.search(clause):
        return True
    has_target = bool(_PLAYBACK_QUOTE_NP_RE.search(clause)) or (
        allow_elliptic and bool(_ELLIPTIC_ORDINAL_NP_RE.search(clause))
    )
    return has_target and bool(_PLAYBACK_NEGATION_RE.search(clause))
_EXPLICIT_CLAUSE_SUBJECT_START_RE = lazy_compile(
    r"^(?:the|a|an|this|that|these|those|my|your|his|her|its|our|their|"
    r"he|she|they|i|we|it|someone|somebody|nobody|everyone|everybody|"
    r"both|all|each|either|neither|\d+)\b",
    re.IGNORECASE,
)


def _has_explicit_clause_subject(text):
    """True when `text` begins with an explicit subject NP rather than a bare VP."""
    stripped = text.strip()
    if _QUOTED_NAME_REFERENCE.match(stripped):
        return True
    if not stripped:
        return False
    if _EXPLICIT_CLAUSE_SUBJECT_START_RE.match(stripped):
        return True
    first = _CLAUSE_TOKEN_RE.match(stripped)
    if not first:
        return False
    tok = first.group(0)
    if _is_evidence_upper_initial(tok):
        return True
    return _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)


def _is_known_subject_head_noun(word, context):
    return (
        _matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
        or _matches_noun_set(word, _HUMAN_ROLE_NOUNS)
        or _matches_noun_set(word, _POLYSEMOUS_SOURCE_NOUNS)
        or _context_labels_noun_as_object(context, word.casefold())
    )


def _extract_clause_subject_np(clause, full_context):
    """Extract the leading grammatical subject NP from a full clause (stopping before its verb)."""
    head_clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", clause.strip(), maxsplit=1)[0]
    for pattern in (_PLAYBACK_ACTIVE_RE, _INANIMATE_DELIVERY_ACTIVE_RE):
        match = pattern.search(head_clause)
        if match and match.start() > 0:
            head_clause = head_clause[:match.start()].strip()
            break
    if _QUOTED_NAME_REFERENCE.match(head_clause):
        return _extract_governing_np(head_clause, full_context)
    head_clause = _get_source_operand_text(head_clause, full_context)
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    if not raw_tokens:
        return None
    idx = 0
    det = None
    first_cf = raw_tokens[0].casefold()
    if first_cf in _DISPLAYED_DETERMINERS or first_cf == "its":
        det = first_cf
        idx = 1
    words = []
    limit = min(len(raw_tokens), idx + 8)
    for pos in range(idx, limit):
        tok = raw_tokens[pos]
        tok_cf = tok.casefold()
        if not words and det is None and tok_cf in _SUBJECT_PRONOUNS:
            words.append(tok)
            break
        if tok_cf in _NP_POST_MODIFIER_STOPS:
            break
        if words and _CLAUSE_VERB_STOP_RE.match(tok):
            break
        if words and (tok_cf in _DISPLAYED_DETERMINERS
                      or tok_cf in {"its", "it", "her", "him", "them", "me", "us"}):
            if len(words) >= 2 and not _is_known_subject_head_noun(words[-1], full_context):
                words.pop()
            break
        if words and _is_evidence_upper_initial(words[-1]) and not _is_evidence_upper_initial(tok):
            break
        words.append(tok)
        if _is_known_subject_head_noun(tok, full_context):
            next_tok = raw_tokens[pos + 1] if pos + 1 < limit else None
            if next_tok is None:
                break
            next_is_appos_name = (
                _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)
                and _is_evidence_upper_initial(next_tok)
            )
            if (not next_is_appos_name
                    and (bool(_CLAUSE_VERB_STOP_RE.match(next_tok))
                         or not _is_known_subject_head_noun(next_tok, full_context))):
                break
    if not words:
        return None
    return {"det": det, "tokens": tuple(words)}
_SENTENCE_WITH_DELIM_RE = lazy_compile(r"([.!?…。！？;\r\n\u2028\u2029]+)")


def _split_evidence_sentences_with_spans(nfc):
    """Split `nfc` into `(start, sentence, is_question)` tuples without splitting dotted titles."""
    # Keep the full operand, including an internal dot, at its original offsets.
    masked = _QUOTED_NAME_OPERAND.sub(lambda m: " " * len(m[0]), nfc)
    masked = _LABEL_CODE_TOKEN_RE.sub(lambda m: m[0].replace(".", " "), masked)
    parts = _SENTENCE_WITH_DELIM_RE.split(masked)
    sentences = []
    buf = ""
    buf_start = None
    cursor = 0
    for i in range(0, len(parts), 2):
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        chunk_start = cursor
        chunk = nfc[cursor:cursor + len(parts[i])]
        cursor += len(chunk) + len(delim)
        if buf_start is None:
            buf_start = chunk_start
        if (delim == "." and i + 2 < len(parts)
                and parts[i + 2].startswith((" ", "\t"))):
            last_tok = _CLAUSE_TOKEN_RE.findall(chunk)
            if last_tok and last_tok[-1].casefold() in DOTTED_TITLE_PREFIXES:
                buf += chunk + delim
                continue
        raw = buf + chunk
        stripped = raw.strip()
        if stripped:
            lead_ws = len(raw) - len(raw.lstrip())
            sentences.append((buf_start + lead_ws, stripped, "?" in delim or "？" in delim))
        buf = ""
        buf_start = None
    if buf.strip():
        lead_ws = len(buf) - len(buf.lstrip())
        sentences.append((buf_start + lead_ws, buf.strip(), False))
    return sentences


_UNQUOTED_LABEL_TAIL_STOPS = frozenset({
    "afterward", "afterwards", "again", "alone", "already", "also", "although",
    "always", "and", "anyhow", "anymore", "anyway", "anywhere", "are", "as",
    "away", "because", "beforehand", "but", "can", "could", "did", "do",
    "does", "earlier", "either", "elsewhere", "even", "ever", "everywhere",
    "forever", "furthermore", "had", "has", "have", "hence", "here", "however",
    "if", "indeed", "indoors", "inside", "instead", "is", "just", "later",
    "may", "maybe", "meanwhile", "might", "moreover", "must", "nearby",
    "neither", "never", "nor", "not", "now", "nowadays", "nowhere", "often",
    "once", "only", "or", "otherwise", "outdoors", "outside", "perhaps",
    "seldom", "shall", "should", "since", "so", "somewhere", "soon", "still",
    "than", "that", "then", "there", "therefore", "though", "thus", "today",
    "tomorrow", "tonight", "too", "twice", "unless", "until", "was", "were",
    "when", "where", "whereas", "which", "while", "who", "whom", "whose",
    "will", "would", "yesterday", "yet",
})
# Bare compounds are open vocabulary. End one only at an attested adjunct
# or an adverb with a productive adjective-forming suffix (care-ful-ly).
_NAMING_ADVERB_RE = lazy_compile(
    rf"{_CONJUNCT_ADVERB}|(?:brief|casual|clear|direct|exact|final|formal|official|"
    r"immediate|independent|local|open|plain|private|prompt|public|quiet|recent|"
    r"slow|swift|temporary|wide)ly|[a-z]+(?:ably|ibly|ately|ently|antly|"
    r"ously|ively|ically|fully|lessly|arily|ionally)"
)
_UNQUOTED_LABEL_NEXT_TOKEN_RE = lazy_compile(
    rf"[ \t]+(?P<tok>{_LABEL_CODE_TOKEN_RE.pattern}|{_EVIDENCE_WORD_PAT})"
)
_HYPOTHETICAL_LABEL_LEAD_RE = lazy_compile(
    r"(?:^|,\s*|\b(?:and|but|or)\s+)"
    r"(?:(?:even\s+)?if|unless|whether|in\s+case|suppos(?:e|ing)|"
    r"imagin(?:e|ing)|assum(?:e|ing)|pretend(?:ing)?|hypothetically|"
    r"were(?=\s+(?:the|this|that|a|an|it)\b)|"
    r"should(?=\s+(?:the|this|that|a|an|it)\b))\b"
    r"|\b(?:even\s+)?if\s+(?:the|this|that|a|an|it|[“\"«「『'‘]|\w+\s+(?:is|was|were))\b"
    r"|\b(?:unless|in\s+case|suppose\s+that|supposing\s+that|imagine\s+that|assuming\s+that)\b"
    r"|\b(?:hypothetically|supposedly|allegedly|rumou?red\s+to\s+be)\b"
    r"|(?:\b(?:not|never)|n['’]t)\s+(?:have|had|get|got)\s+(?:(?:the|a|an|this|that)\s+)?$"
    r"|\b(?:no|not|never|neither)\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
_NAMING_CLAUSE_BREAK_RE = lazy_compile(
    r"(?:[,;]|\b(?:but|yet|though|although|while|whereas)\b)",
    re.IGNORECASE,
)
_NAMING_CONTRAST_BREAK_RE = lazy_compile(
    r"(?:;|\b(?:but|yet|though|although|while|whereas)\b)",
    re.IGNORECASE,
)
_NONCOMPLETION_VERB_PAT = rf"(?:{_INTENTION_VERB_PAT}|fail(?:ed|s|ing)?)"
_INTENT_INFINITIVE_PAT = rf"(?:\s+(?:not|never|{_NAMING_ADVERB_RE.pattern})){{0,3}}\s+to"
_DIRECT_NONASSERTED_CAUSATIVE_RE = lazy_compile(
    rf"(?:\b{_NONCOMPLETION_VERB_PAT}{_INTENT_INFINITIVE_PAT}|\b{_MODAL_FUTURE_PAT}|\b(?:not|never)|n['’]t)"
    rf"(?:\s+(?:not|never|already|soon|later|eventually|probably|likely|still|also|now|then|"
    rf"officially|formally|have|had))*\s+{_CAUSATIVE_VERB_PAT}\s*$", re.I,
)
_COORD_NONASSERTED_CAUSATIVE_RE = lazy_compile(
    rf"(?:\b{_INTENTION_VERB_PAT}{_INTENT_INFINITIVE_PAT}\b.*\b(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?(?:to\s+)?(?:have|get)"
    rf"|\b{_MODAL_FUTURE_PAT}\b.*\b(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?(?:have|get))"
    r"\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
_COMMA_COORD_INFINITIVE_CAUSATIVE_RE = lazy_compile(
    rf"\b{_INTENTION_VERB_PAT}{_INTENT_INFINITIVE_PAT}\b[^;]*,\s*(?:and|or)\s+(?:(?:also|still|then|soon|later)\s+)?to\s+(?:have|get)"
    r"\s+(?:(?:the|a|an|this|that)\s+)?$",
    re.IGNORECASE,
)
# Only a paired, prepositional aside between the governor and its infinitive
# is transparent. A finite conjunct can assert a separate completed event.
_NAMING_INTENT_ASIDE_RE = lazy_compile(
    rf"\b({_INTENTION_VERB_PAT}),\s*(?:(?:even )?(?:after|before|despite|during|with|without) "
    rf"(?:{_EVIDENCE_WORD_PAT} ){{0,4}}{_EVIDENCE_WORD_PAT}),\s*(?=to\b)", re.I,
)
_INTENDED_WAIT_RE = lazy_compile(
    rf"(?:\b{_NONCOMPLETION_VERB_PAT}{_INTENT_INFINITIVE_PAT}|\b{_MODAL_FUTURE_PAT}|\bnever|\bnot|n['’]t)\s+wait\s+until\s+"
    rf"(?:(?!(?:and|or|but|after|before|then)\b){_EVIDENCE_WORD_PAT}\s+)+{_CAUSATIVE_VERB_PAT}\s*$",
    re.I,
)
_SAFE_RETRACTION_TAIL_RE = lazy_compile(
    r"^(?:(?:by\s+(?:anyone|anybody)|at\s+all|any\s*more|now|today|here|locally|"
    r"nowadays|officially|formally|either)(?:\s+|$))*$",
    re.IGNORECASE,
)


def _is_unquoted_label_tail_stop(tok, text=None, pos=None):
    """True when `tok` starts a sentence adjunct or predicate rather than a label word."""
    word = tok.casefold()
    if (word in _UNQUOTED_LABEL_TAIL_STOPS
            or _CLAUSE_VERB_STOP_RE.fullmatch(word)
            or (word in _SOURCE_PREP_STOPS and word != "of")):
        return True
    if not _NAMING_ADVERB_RE.fullmatch(tok):
        return False
    if text is None or pos is None:
        return True
    nxt = _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, pos)
    if not nxt:
        return True
    after = nxt["tok"]
    after_word = after.casefold()
    return bool(
        after_word in _UNQUOTED_LABEL_TAIL_STOPS
        or _CLAUSE_VERB_STOP_RE.fullmatch(after_word)
        or after_word in _SOURCE_PREP_STOPS
        or _NAMING_ADVERB_RE.fullmatch(after)
    )


def _has_nonasserted_naming_lead(lead):
    """True when a modal or intention directly governs the local naming predicate."""
    lead = _NAMING_INTENT_ASIDE_RE.sub(r"\1 ", lead)
    local = _NAMING_CLAUSE_BREAK_RE.split(lead)[-1]
    if (_DIRECT_NONASSERTED_CAUSATIVE_RE.search(local) or _COORD_NONASSERTED_CAUSATIVE_RE.search(local)
            or _INTENDED_WAIT_RE.search(local)):
        return True
    contrast_local = _NAMING_CONTRAST_BREAK_RE.split(lead)[-1]
    return bool(_COMMA_COORD_INFINITIVE_CAUSATIVE_RE.search(contrast_local))


def _is_hypothetical_or_nonasserted_label(sentence, match_start):
    """True when a label/naming clause is conditional, hypothetical, epistemic, or negated."""
    lead = _QUOTED_NAME_OPERAND.sub("“”", sentence[:match_start])
    if not lead.strip():
        return False
    return bool(
        _has_epistemic_uncertainty(lead)
        or _HYPOTHETICAL_LABEL_LEAD_RE.search(lead)
        or _has_nonasserted_naming_lead(lead)
    )


def _get_device_label_operand(match):
    """Read the whole operand independently of the name being looked up."""
    text = match.string
    start = match.start("term")
    if start and text[start - 1] == "“":
        quoted = _QUOTED_NAME_OPERAND.match(text, start - 1)
        if not quoted:
            return (), start
        return tuple(quoted[1].casefold().split()), quoted.end()
    if start and (text[start - 1] in QUOTE_MARKS or text[start - 1] in _SINGLE_QUOTE_OPEN_CLOSE):
        return (), start
    words = [match["term"].casefold()]
    end = match.end("term")
    while nxt := _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, end):
        if _is_unquoted_label_tail_stop(nxt["tok"], text, nxt.end()):
            break
        words.append(nxt["tok"].casefold())
        if len(words) > 5:
            return (), start
        end = nxt.end()
    return tuple(words), end


_SOURCE_PREP_BOUNDARY_RE = lazy_compile(r"\b(?:" + "|".join(sorted(_SOURCE_PREP_STOPS)) + r")\b", re.I)
_DEVICE_OWNER_MODIFIERS_RE = lazy_compile(
    rf"\b(?P<det>the|an?|this|that|another|some|one)\s+(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})$",
    re.I,
)
_DEVICE_OWNER_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
_CAUSATIVE_DEVICE_OBJ_RE = lazy_compile(
    rf"\b(?P<verb>{_CAUSATIVE_VERB_PAT})\s+(?:(?:the|an?|this|that|another|some|one)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<kind>{_EVIDENCE_WORD_PAT})\s+{_DEVICE_NAMING_VERB_PAT}\b",
    re.I,
)
_DEVICE_NAME_RETRACTION_RE = lazy_compile(
    rf"^(?:(?:the|this|that|an?|another|some|one)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}})?"
    rf"(?P<owner>{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:(?:is|was)\s+no\s+longer\s+(?:known\s+by\s+that\s+name(?P<known_tail>.*)|"
    rf"(?P<naming>{_DEVICE_NAMING_VERB_PAT})\s+“?(?P<term>{_LABEL_TERM_START_PAT}))"
    rf"|no\s+longer\s+(?:uses|answers\s+to|goes\s+by)\s+that\s+name(?P<known_tail2>.*))",
    re.I,
)
_OLD_DESIGNATION_REMOVAL_RE = lazy_compile(
    r"^(?:the\s+)?(?:old|previous|earlier|former|original|prior)\s+"
    r"(?P<slot>name|nickname|label|call\s*sign|title|tag|code|mark|inscription|stamp|designation)"
    r"(?:\s+(?P<on_surface>on\s+.+?))?\s+"
    r"(?:is|was|has\s+been)\s+"
    r"(?:removed|retired|erased|deleted|cleared|dropped|replaced|overwritten|"
    r"revoked|withdrawn|discontinued|scraped\s+off|painted\s+over|stripped\s+off|"
    r"obliterated|wiped\s+off)"
    r"(?:\s+(?:now|today|already|completely|entirely|permanently))?$",
    re.I,
)


def _get_device_owner(text, start, word, offset, owners, antecedent):
    """Resolve this noun phrase to an introduced device, or give it its own location."""
    head = _canonical_role_stem(_strip_possessive(word) or word, _MEDIA_DEVICE_ANCHORS)
    if not head:
        return None
    phrase = _DEVICE_OWNER_MODIFIERS_RE.search(text[:start])
    det = phrase["det"].casefold() if phrase else ""
    words = phrase["mods"].casefold().split() if phrase else []
    if _NP_BOUNDARY_WORDS.intersection(words) - _DEVICE_IDENTITY_INTENSIFIERS:
        words = []
    mods = tuple(w for w in words if w not in _DEVICE_IDENTITY_INTENSIFIERS)
    introduced = (head, mods, offset + start)
    if det in {"one", "a", "an", "some", "another"}:
        return introduced

    previous, uncertain = antecedent
    if (previous and not uncertain and previous[0] == head
            and (det in {"this", "that"} or "same" in words)
            and (not mods or previous[1] == mods)):
        return previous
    matches = [owner for owner in owners if owner[0] == head and (not mods or owner[1] == mods)]
    if len(matches) == 1:
        return matches[0]
    if len(mods) == 1 and mods[0] in _DEVICE_OWNER_ORDINALS:
        same_head = [owner for owner in owners if owner[0] == head]
        idx = _DEVICE_OWNER_ORDINALS[mods[0]]
        if 0 <= idx < len(same_head):
            return same_head[idx]
    # Even when identity is unclear, this occurrence denotes a device. It can
    # establish a label, but it cannot retire a binding on another occurrence.
    return introduced


def _is_noncompeting_human_subject(subject):
    if not subject or not subject["tokens"]:
        return False
    tokens = subject["tokens"]
    last = tokens[-1]
    last_cf = last.casefold()
    if last_cf in _HUMAN_AGENT_SUBJECT_WORDS or _matches_noun_set(last, _HUMAN_ROLE_NOUNS):
        return True
    return len(tokens) == 1 and not subject["det"] and _is_evidence_upper_initial(last)


def _get_device_antecedent(statement, offset, owners, preceding):
    """Resolve a device subject. A direct object can compete with another antecedent."""
    if _DEVICE_SCENE_STATE_RE.fullmatch(statement) or _DEVICE_CURRENT_DAY_RE.fullmatch(statement):
        return preceding
    # The general subject parser can read sentence-initial "One" or "Another"
    # as a proper name. Normalize the determiner for parsing only, then resolve
    # the noun against its original determiner and source position.
    subject_text = re.sub(r"^(?:one|another|some)\s+", "the ", statement, flags=re.I)
    subject = _extract_clause_subject_np(subject_text, "")
    if subject:
        for tok in subject["tokens"]:
            owner = _get_device_owner(statement, statement.find(tok), tok, offset, owners, preceding)
            if owner:
                return owner, False
    causative_owners = []
    for cm in _CAUSATIVE_DEVICE_OBJ_RE.finditer(statement):
        owner = _get_device_owner(statement, cm.start("kind"), cm["kind"], offset, owners, preceding)
        if owner and owner not in causative_owners:
            causative_owners.append(owner)
    if len(causative_owners) == 1:
        return causative_owners[0], not _is_noncompeting_human_subject(subject)
    # An oblique phrase or purpose infinitive does not introduce the
    # subject of the following naming clause.
    matrix = _SOURCE_PREP_BOUNDARY_RE.split(statement, 1)[0].rstrip()
    obj = re.search(r"(?<!\s)\s+(?:the|an?|this|that|another)\s+(\w+)$", matrix, re.I)
    return (_get_device_owner(matrix, obj.start(1), obj[1], offset, owners, preceding) if obj else None), True


_DEVICE_SLOT_BY_VERB = {
    "nicknamed": "nickname", "titled": "title", "labelled": "label", "labeled": "label",
    "stamped": "stamp", "inscribed": "inscription", "marked": "mark", "tagged": "tag",
}
_DEVICE_MARK_SLOTS = frozenset({"mark", "label", "stamp", "inscription", "tag"})
_DEVICE_NAME_FAMILY_SLOTS = frozenset({"name", "registeredname", "officialname", "formalname"})


def _get_naming_slot(verb=None, noun=None, mod=None):
    if verb:
        return _DEVICE_SLOT_BY_VERB.get(verb.casefold(), "name")
    if noun:
        norm = re.sub(r"\s+", "", noun.casefold())
        if norm == "name" and mod and mod.casefold() in {"official", "registered", "formal"}:
            return f"{mod.casefold()}name"
        return norm
    return "name"


def _slot_matches_removal(binding_slot, rem_slot):
    if binding_slot == rem_slot or rem_slot == "designation":
        return True
    if rem_slot == "name":
        return binding_slot in _DEVICE_NAME_FAMILY_SLOTS
    if rem_slot == "mark":
        return binding_slot in _DEVICE_MARK_SLOTS
    return False


_SURFACE_NON_HEAD_WORDS = (
    _UNQUOTED_LABEL_TAIL_STOPS
    | _SOURCE_PREP_STOPS
    | frozenset({
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mondays", "tuesdays", "wednesdays", "thursdays", "fridays", "saturdays", "sundays",
        "day", "days", "night", "nights", "morning", "afternoon", "evening",
        "week", "weeks", "weekend", "month", "year", "shift", "shifts",
        "drill", "drills", "inspection", "rehearsal", "audit", "exercise", "test",
        "duty", "watch", "air", "time", "record", "paper", "file", "list",
        "manual", "log", "logbook", "registry", "schedule", "roster", "notice",
        "same", "original", "other", "different", "separate", "additional",
    })
)
_DEVICE_SURFACE_LEAD_RE = lazy_compile(r"^on\s+(?P<det>the|its|an?|another|that|this)\s+", re.I)
_SURFACE_WORD_RE = lazy_compile(rf"(?P<tok>{_EVIDENCE_WORD_PAT})")


def _resolve_mark_surface(det, mods, head, prior, position, *, owner_head=None):
    head_cf = head.casefold()
    if (head_cf in _SURFACE_NON_HEAD_WORDS
            or (owner_head and head_cf == owner_head)
            or _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS)):
        return None
    det_cf = det.casefold()
    mods_cf = [m.casefold() for m in mods]
    descriptor = tuple(m for m in mods_cf if m not in {"same", "original"})
    introduced = (head_cf, descriptor, position)
    if det_cf in {"a", "an", "another"} or {"different", "separate", "additional", "other"}.intersection(mods_cf):
        return introduced
    matches = [sf for sf in prior if sf[0] == head_cf and (not descriptor or sf[1] == descriptor)]
    if matches:
        if "original" in mods_cf:
            return matches[0]
        if len(set(matches)) == 1 or "same" in mods_cf or det_cf in {"this", "that"}:
            return matches[-1]
    return introduced


def _extract_leading_surface(tail, prior, position, *, owner_head=None):
    """Parse a leading `on <det> <surface NP>` phrase and return `(surface, rest)`."""
    lead = _DEVICE_SURFACE_LEAD_RE.match(tail)
    if not lead:
        return None, tail
    pos = lead.end()
    words = []
    while len(words) < 3:
        m = _SURFACE_WORD_RE.match(tail, pos)
        if not m:
            break
        tok = m["tok"]
        if words and _is_unquoted_label_tail_stop(tok, tail, m.end()):
            break
        if not words and (tok.casefold() in _UNQUOTED_LABEL_TAIL_STOPS
                          or tok.casefold() in _SOURCE_PREP_STOPS
                          or _CLAUSE_VERB_STOP_RE.fullmatch(tok)):
            break
        words.append(tok)
        pos = m.end()
        if pos < len(tail) and tail[pos] in " \t":
            while pos < len(tail) and tail[pos] in " \t":
                pos += 1
        else:
            break
    if not words:
        return None, tail
    surface = _resolve_mark_surface(
        lead["det"], words[:-1], words[-1], prior, position, owner_head=owner_head,
    )
    if surface is None:
        return None, tail
    return surface, tail[pos:].strip()


_WEEKDAY_PAT = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_DEVICE_SCENE_STATE_RE = lazy_compile(
    rf"^(?:the|this|our) (?P<event>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT})??) "
    r"(?:(?P<active>is (?:in progress|underway|under way|active|ongoing|happening(?: now)?|"
    r"still (?:going(?: on)?|underway|in progress))|has (?:started|begun))|"
    r"is (?:over|finished|done|ended|complete|completed|closed|"
    r"(?:not|no longer) (?:in progress|underway|under way|active|ongoing))|"
    r"has (?:ended|finished|concluded|closed|(?:not|never) (?:started|begun))|"
    r"hasn['’]t (?:started|begun)|"
    r"(?:ended|finished|concluded)(?: (?:at \w+|(?:an?|one|two|three|several) (?:hours?|minutes?|days?) ago))?)$",
    re.I,
)
_DEVICE_CURRENT_DAY_RE = lazy_compile(
    rf"^(?:it is|today is|it['’]s|now it is)\s+(?P<day>{_WEEKDAY_PAT})(?:\s+(?:now|today))?$",
    re.I,
)
_DEVICE_DURING_RE = lazy_compile(
    r"^(?:(?P<only>only)\s+)?during\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?"
    r"(?P<event>[\w-]+(?: [\w-]+)?)(?:\s+(?P<post_only>only))?$",
    re.I,
)
_DEVICE_FOR_ONLY_RE = lazy_compile(
    r"^(?:only\s+for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<e1>[\w-]+(?: [\w-]+)?)|"
    r"for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<e2>[\w-]+(?: [\w-]+)?)\s+only)$",
    re.I,
)
_DEVICE_UNTIL_RE = lazy_compile(
    r"^until\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?(?P<event>[\w-]+(?: [\w-]+)?)\s+"
    r"(?:ends|is over|finishes|concludes)$",
    re.I,
)
_DEVICE_WEEKDAY_SCOPE_RE = lazy_compile(
    rf"^(?:(?P<only>only)\s+)?on\s+(?P<day>{_WEEKDAY_PAT})s?(?:\s+(?P<post_only>only))?$",
    re.I,
)
_DEVICE_FRONTED_SCOPE_RE = lazy_compile(
    rf"^(?P<scope>(?:only\s+)?during\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??"
    rf"|(?:only\s+)?on\s+{_WEEKDAY_PAT}s?(?:\s+only)?"
    rf"|only\s+for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??"
    rf"|for\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??\s+only"
    rf"|until\s+(?:the\s+|this\s+|a\s+|an\s+|our\s+)?[\w-]+(?: [\w-]+)??\s+(?:ends|is over|finishes|concludes))"
    r"(?:,\s*|\s+(?=(?:the|this|that|one|an?|it|its|was|were|is|are)\b))",
    re.I,
)
_DEVICE_GLOBAL_TAIL_RE = lazy_compile(
    r"^,?\s*(?:(?:everywhere|here|locally|now|currently|today|officially|formally|publicly|"
    r"independently|openly|widely|promptly|immediately|finally|eventually|at last|already|"
    r"permanently|for good|henceforth|hereafter|going forward|from now on|"
    r"effective (?:immediately|now|today)|as of (?:now|today)|"
    r"by (?:anyone|anybody|everyone|everybody)|in the registry)"
    r"(?:,\s*|\s+|$))*$",
    re.I,
)
_DEVICE_OVERWRITE_TAIL_RE = lazy_compile(
    r"^,?\s*(?:in place of|instead of|replacing)\s+(?:the\s+)?"
    r"(?:old|previous|earlier|former|original|prior)\s+"
    r"(?P<slot>name|nickname|label|call\s*sign|title|tag|code|mark|inscription|stamp|designation)$",
    re.I,
)


def _lookup_scene_event(event, scene):
    key = event.casefold()
    if key in scene:
        return scene[key]
    return scene.get(key.removesuffix("s"))


def _get_device_naming_scope(lead, tail, scene, *, replaces=False, is_present_state=False):
    """Return True for an applicable change, False for an expired one, None if ungrounded."""
    ungrounded = False
    for qualifier in (lead.strip(), tail.strip()):
        if not qualifier:
            continue
        if scope := _DEVICE_DURING_RE.fullmatch(qualifier):
            restricts = bool(scope["only"] or scope["post_only"] or replaces or is_present_state)
            if not restricts:
                # Bare "during <event>" on a past naming event records when naming happened.
                continue
            applicable = _lookup_scene_event(scope["event"], scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_FOR_ONLY_RE.fullmatch(qualifier):
            event = scope["e1"] or scope["e2"]
            applicable = _lookup_scene_event(event, scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_UNTIL_RE.fullmatch(qualifier):
            applicable = _lookup_scene_event(scope["event"], scene)
            if applicable is False:
                return False
            if applicable is not True:
                ungrounded = True
        elif scope := _DEVICE_WEEKDAY_SCOPE_RE.fullmatch(qualifier):
            restricts = bool(scope["only"] or scope["post_only"] or replaces or is_present_state)
            if not restricts:
                continue
            current_day = scene.get("__day__")
            if current_day is None:
                ungrounded = True
            elif current_day != scope["day"].casefold():
                return False
        elif not _DEVICE_GLOBAL_TAIL_RE.fullmatch(qualifier):
            ungrounded = True
    return None if ungrounded else True


def _get_device_namings(sent, start, in_quotes, preceding, owners, surfaces, scene, last_naming, fronted):
    events = {}
    clause_start = fronted.end() if fronted else 0
    causatives = {m.start("kind"): m for m in _CAUSATIVE_DEVICE_OBJ_RE.finditer(sent)}
    for pattern in (_LOCAL_POSSESSIVE_LABELED_OBJECT_RE, _LOCAL_DEICTIC_LABELED_OBJECT_RE,
                    _LOCAL_COPULAR_LABELED_OBJECT_RE, _LOCAL_ACTIVE_USAGE_RE, _LOCAL_LABELED_OBJECT_RE):
        for match in pattern.finditer(sent):
            usage = pattern is _LOCAL_ACTIVE_USAGE_RE
            # A possessive surface and its head share one label operand.
            if match.start("term") in events or (usage and match.start() != clause_start):
                continue
            pred = match.start()
            uncertain = False
            groups = match.groupdict()
            if pattern is _LOCAL_DEICTIC_LABELED_OBJECT_RE or (usage and match["kind"].casefold() == "it"):
                owner, uncertain = preceding
            else:
                field = "kind" if match["kind"] else "kind2"
                pred = match.start(field)
                owner = _get_device_owner(sent, pred, match[field], start, owners, preceding)
            # Both object forms use the same governor, including a modified noun phrase.
            obj_pos = match.start("causative_obj") if groups.get("causative_obj") else pred
            causative = causatives.get(obj_pos)
            check_pos = causative.end("verb") + 1 if causative else match.start()
            if (not owner or in_quotes(start + pred)
                    or _is_hypothetical_or_nonasserted_label(sent, check_pos)
                    or match["term"].casefold() in {"after", "for"}):
                continue
            label, end = _get_device_label_operand(match)
            if not label:
                continue
            noun = groups.get("slot") or groups.get("slot2")
            mod = groups.get("mod") or groups.get("mod2") or ""
            naming_verb = groups.get("naming") or groups.get("naming2") or groups.get("naming3")
            slot = "usage" if usage else _get_naming_slot(verb=naming_verb, noun=noun, mod=mod)
            now = groups.get("now") or groups.get("now2") or groups.get("now3") or ""
            aux = groups.get("aux") or groups.get("aux2") or groups.get("aux3") or ""
            replaces = now.casefold() == "now" or mod.casefold() in {"new", "only", "sole"}
            is_present_state = aux.casefold() in {"is", "are"}
            tail = sent[max(end, match.end()):].strip()
            if causative and re.match(r"^,?\s*(?:if|unless|provided that|on condition that)\b", tail, re.I):
                continue
            surface = None
            if usage:
                caller = groups["caller"]
                if caller:
                    surface = re.sub(r"^(?:the|this|that)\s+(?:(?:very\s+)?same\s+)?", "", caller.casefold())
                    if surface == "they" and last_naming and last_naming[0][:2] == (owner, "usage"):
                        surface = last_naming[0][2]
                    elif re.match(r"^(?:a|an|another) ", surface):
                        surface = (surface, start + pred)
                replaces = (groups["use"] or "").casefold().startswith("now ")
            elif groups.get("surf"):
                surf_words = groups["surf"].split()
                surface = _resolve_mark_surface(
                    "its", surf_words[:-1], surf_words[-1], surfaces.get(owner, ()), start + pred,
                    owner_head=owner[0],
                )
                if surface is None:
                    continue
            elif slot in _DEVICE_MARK_SLOTS:
                surface, tail = _extract_leading_surface(
                    tail, surfaces.get(owner, ()), start + pred, owner_head=owner[0],
                )
            overwrites_slot = None
            if overwrite := _DEVICE_OVERWRITE_TAIL_RE.fullmatch(tail):
                overwrites_slot = _get_naming_slot(noun=overwrite["slot"])
                tail = ""
            # Check both sides of the asserted change. The device noun itself
            # may follow a temporal adjunct without an intervening comma.
            prefix = sent[:match.start()]
            if fronted:
                lead = fronted["scope"]
            else:
                # Only the owner phrase is consumed by the naming assertion.
                # A remaining adjunct, even without a comma, needs local evidence.
                owner_phrase = _DEVICE_OWNER_MODIFIERS_RE.search(prefix)
                lead = prefix[:owner_phrase.start()] if owner_phrase else prefix
                lead = lead.strip().rstrip(",")
            cessation = usage and (not caller or groups["use"].casefold().startswith(("no longer", "stopped")))
            if cessation and _SAFE_RETRACTION_TAIL_RE.fullmatch(tail):
                tail = ""
            scope = _get_device_naming_scope(
                lead, tail, scene, replaces=replaces, is_present_state=is_present_state or usage,
            )
            if scope is False or (cessation and (uncertain or scope is not True)):
                continue
            action = "replace" if replaces and scope is True else "add"
            events[match.start("term")] = (match.start(), (owner, slot, surface), label, uncertain,
                                           "retract" if cessation else action, overwrites_slot)
    return sorted(events.values(), key=lambda event: event[0])


def _matches_named_evidence(match, name_at, *, check_lower_tail=False):
    text = match.string
    start = match.start("term")
    found = name_at.match(text, start)
    if not found:
        return False
    # A quoted label has an exact end. Its first word cannot establish
    # that a person sharing that word is the device.
    opener = text[start - 1] if start else ""
    if opener in QUOTE_MARKS or opener in _SINGLE_QUOTE_OPEN_CLOSE:
        tail = text[found.end():].lstrip()
        if opener in _SINGLE_QUOTE_OPEN_CLOSE:
            return tail.startswith(_SINGLE_QUOTE_OPEN_CLOSE[opener])
        return any(tail.startswith(close) for mark, close in _DOUBLE_QUOTE_PAIRS if mark == opener)
    # An unquoted label also extends across trailing name/number tokens
    # (`nicknamed Enid Vale`, `nicknamed Enid 3`, `labeled section 3`).
    nxt = _UNQUOTED_LABEL_NEXT_TOKEN_RE.match(text, found.end())
    if nxt:
        tok = nxt.group("tok")
        if tok[0].isdigit() or _is_evidence_upper_initial(tok):
            return False
        if check_lower_tail and all(_is_evidence_lower_word(w) or w[0].isdigit()
                                    for w in found.group(0).split()):
            if not _is_unquoted_label_tail_stop(tok, text, nxt.end()):
                return False
    return True


def _has_named_inanimate_evidence(nfc, term_tokens, *, _quote_spans=None, include_uncertain=False):
    """True when `nfc` contains explicit inanimate/label/object evidence for `term_tokens`."""
    name = r"\s+".join(re.escape(word) for word in term_tokens)
    name_at = re.compile(rf"{name}(?![\w'-])", re.IGNORECASE)

    if _quote_spans is None:
        scan_text, quote_spans = _project_quote_evidence(_split_nested_quote_segments(nfc))
    else:
        scan_text, quote_spans = nfc, _quote_spans

    def in_quotes(abs_pos):
        return any(qs <= abs_pos < qe for qs, qe in quote_spans)

    target = tuple(word.casefold() for word in term_tokens)
    # “That name” refers to the preceding naming event. A different device
    # or a different property cannot retire the asserted binding.
    active = {}  # (device, designation class, surface or caller) -> certain
    last_naming = None

    def retire(owner, slot, location, *, all_locations=False, old=False):
        for binding in tuple(active):
            matches_slot = _slot_matches_removal(binding[1], slot) if old else binding[1] == slot
            if binding[0] == owner and matches_slot and (all_locations or binding[2] == location):
                del active[binding]

    preceding = (None, False)
    owners = []
    surfaces = {}

    def record_owner(owner):
        if owner and owner not in owners:
            owners.append(owner)

    sentences = _split_evidence_sentences_with_spans(scan_text)
    scene = {}
    current_days = set()
    for start, statement, question in sentences:
        if question or in_quotes(start):
            continue
        if state := _DEVICE_SCENE_STATE_RE.fullmatch(statement):
            scene[state["event"].casefold()] = bool(state["active"])
        elif day_match := _DEVICE_CURRENT_DAY_RE.fullmatch(statement):
            current_days.add(day_match["day"].casefold())
    if len(current_days) == 1:
        scene["__day__"] = next(iter(current_days))

    for sent_start, sent, is_q in sentences:
        namings = []
        revoked = None
        removed_old = None
        if not is_q:
            fronted = _DEVICE_FRONTED_SCOPE_RE.match(sent)
            offset = fronted.end() if fronted else 0
            statement = sent[offset:]
            namings = _get_device_namings(
                sent, sent_start, in_quotes, preceding, owners, surfaces, scene, last_naming, fronted)
            for _, binding, label, uncertain, action, overwrites_slot in namings:
                owner, slot, surface = binding
                if surface is not None and slot in _DEVICE_MARK_SLOTS and not uncertain:
                    surfaces.setdefault(owner, []).append(surface)
                last_naming = None if uncertain or action == "retract" else (binding, label, action)
                if action == "retract":
                    if label == target:
                        retire(owner, slot, surface, all_locations=surface is None)
                elif label == target:
                    active[binding] = not uncertain or active.get(binding, False)
                elif action == "replace" and not uncertain:
                    active.pop(binding, None)
                    if overwrites_slot:
                        retire(owner, overwrites_slot, surface, old=True)
            applicable = not fronted or _get_device_naming_scope(
                fronted["scope"], "", scene, is_present_state=True) is True
            revoked = _DEVICE_NAME_RETRACTION_RE.match(statement) if applicable else None
            if revoked and not in_quotes(sent_start + offset):
                if revoked["owner"].casefold() == "it":
                    owner, uncertain = preceding
                else:
                    owner = _get_device_owner(statement, revoked.start("owner"), revoked["owner"],
                                              sent_start + offset, owners, preceding)
                    uncertain = False
                if not uncertain and owner:
                    if revoked["term"]:
                        label, end = _get_device_label_operand(revoked)
                        rem_tail = statement[end:].strip()
                        slot = _get_naming_slot(verb=revoked["naming"])
                        revoked_surface = None
                        if slot in _DEVICE_MARK_SLOTS:
                            revoked_surface, rem_tail = _extract_leading_surface(
                                rem_tail, surfaces.get(owner, ()), sent_start, owner_head=owner[0],
                            )
                        if label == target and _SAFE_RETRACTION_TAIL_RE.fullmatch(rem_tail):
                            retire(owner, slot, revoked_surface, all_locations=revoked_surface is None)
                    else:
                        known_tail = (revoked["known_tail"] or revoked["known_tail2"] or "").strip()
                        if last_naming and _SAFE_RETRACTION_TAIL_RE.fullmatch(known_tail):
                            binding, label, _ = last_naming
                            if binding[0] == owner and label == target:
                                active.pop(binding, None)
            removed_old = _OLD_DESIGNATION_REMOVAL_RE.fullmatch(statement) if applicable else None
            if (removed_old and not in_quotes(sent_start)
                    and last_naming and last_naming[2] == "replace" and last_naming[1] != target
                    and preceding == (last_naming[0][0], False)):
                rep_owner, rep_slot, rep_surface = last_naming[0]
                rem_slot = _get_naming_slot(noun=removed_old["slot"])
                rem_surface = None
                valid_surface = True
                if removed_old["on_surface"]:
                    rem_surface, rem_rest = _extract_leading_surface(
                        removed_old["on_surface"], surfaces.get(rep_owner, ()), sent_start,
                        owner_head=rep_owner[0],
                    )
                    valid_surface = rem_surface is not None and not rem_rest
                elif rem_slot in _DEVICE_MARK_SLOTS and rep_surface is not None:
                    rem_surface = rep_surface
                if valid_surface:
                    if rem_slot == "name" and rep_slot in _DEVICE_NAME_FAMILY_SLOTS:
                        rem_slot = rep_slot
                    retire(rep_owner, rem_slot, rem_surface, old=True)
            for match in _LOCAL_GLOSSED_OBJECT_RE.finditer(sent):
                if (not in_quotes(sent_start + match.start("gloss"))
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _matches_noun_set(match.group("gloss"), _MEDIA_DEVICE_ANCHORS)
                        and _matches_named_evidence(match, name_at)):
                    return True
            for match in _LOCAL_META_WORD_RE.finditer(sent):
                if (not in_quotes(sent_start + match.start())
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _matches_named_evidence(match, name_at, check_lower_tail=True)):
                    return True
            for pattern in (_LOCAL_PASSIVE_BE_SURFACE_RE, _LOCAL_HEAD_INSCRIBED_SURFACE_RE,
                            _LOCAL_INSCRIBED_OBJECT_RE):
                for match in pattern.finditer(sent):
                    term = match.group("term")
                    if (not in_quotes(sent_start + match.start())
                            and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                            and _is_evidence_lower_word(term)
                            and _matches_named_evidence(match, name_at)):
                        return True
            for match in _LOCAL_DET_NON_ASCII_RE.finditer(sent):
                term = match.group("term")
                if (not in_quotes(sent_start + match.start())
                        and not _is_hypothetical_or_nonasserted_label(sent, match.start())
                        and _is_evidence_lower_word(term) and _has_non_ascii_letter(term)
                        and not _matches_noun_set(term, _POLYSEMOUS_SOURCE_NOUNS)
                        and _matches_named_evidence(match, name_at)):
                    return True
        if is_q:
            preceding = (None, False)
            last_naming = None
        else:
            if namings and (namings[-1][1][1] == "usage"
                            or _LOCAL_DEICTIC_LABELED_OBJECT_RE.match(sent, namings[-1][0])
                            or _LOCAL_COPULAR_LABELED_OBJECT_RE.match(sent, namings[-1][0])):
                _, binding, _, uncertain, _, _ = namings[-1]
                preceding = (binding[0], uncertain)
            elif not (removed_old or (revoked and revoked["owner"].casefold() == "it")):
                masked = _QUOTED_NAME_OPERAND.sub(lambda m: " " * len(m[0]), statement)
                preceding = _get_device_antecedent(masked, sent_start + offset, owners, preceding)
            if last_naming and preceding != (last_naming[0][0], False):
                last_naming = None
            record_owner(preceding[0])
            for _, binding, _, _, _, _ in namings:
                record_owner(binding[0])
    return bool(active) if include_uncertain else any(active.values())
_ASSERTIVE_THAT_CLAUSE_RE = lazy_compile(r"\bthat\b", re.IGNORECASE)
_LEADING_EPISTEMIC_ADV_COMMA_RE = lazy_compile(
    r"^\s*(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably)\s*,",
    re.IGNORECASE,
)
_TRAILING_INTERROGATIVE_INTRO_RE = lazy_compile(
    r"\b(?:whether|if|perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"wonders?|wondered|wondering|asks?|asked|asking|doubts?|doubted|doubting|"
    r"questions?|questioned|questioning|checks?|checked|checking|"
    r"unsure|uncertain|not\s+(?:sure|certain)|"
    r"tried\s+to\s+(?:establish|determine|tell|see|find\s+out|know|confirm))\s*$",
    re.IGNORECASE,
)


def _collapse_lead_in_adjuncts(lead_in):
    """Collapse comma-delimited parenthetical adjuncts without crossing a new assertive clause."""
    work = lead_in
    for _ in range(4):
        match = _COMMA_ADJUNCT_RE.search(work)
        if not match:
            break
        before = work[:match.start()].rstrip()
        after = work[match.end():].lstrip()
        if (after and _ASSERTIVE_THAT_CLAUSE_RE.search(after)
                and not _TRAILING_INTERROGATIVE_INTRO_RE.search(before)):
            break
        work = f"{before} {after}".strip() if after else f"{before} "
    return work


def _has_epistemic_uncertainty(lead_in, predicate_span=""):
    """True when an embedded interrogative, epistemic adverb, or possibility modal hedges a source."""
    collapsed = _collapse_lead_in_adjuncts(lead_in)
    if _LEADING_EPISTEMIC_ADV_COMMA_RE.match(collapsed):
        return True
    local_lead = collapsed.rsplit(",", 1)[-1]
    if _EMBEDDED_INTERROGATIVE_RE.search(local_lead):
        return True
    if predicate_span and re.search(r"\bif\s*$", local_lead, re.IGNORECASE):
        if _EMBEDDED_INTERROGATIVE_RE.search(f"{local_lead.rstrip()} {predicate_span.lstrip()}"):
            return True
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(local_lead)
            or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(predicate_span)):
        return True
    return bool(_EPISTEMIC_POSSIBILITY_MODAL_RE.search(predicate_span))


def _extract_mixed_sibling_tag_subject(tail):
    """Extract the reporting subject word list from a mixed-sibling tag, or None."""
    rest = _SIBLING_TAG_LEADING_PUNCT.sub("", _normalize_evidence_text(tail))
    dash = _DASH_TAG_INTRODUCER.match(rest)
    if dash:
        rest = rest[dash.end():]
    if not rest:
        return None
    inv = _SIBLING_TAG_VERB_FIRST_RE.match(rest)
    if inv:
        after = inv.group("after")
        if not _PRINTED_MEDIUM_PHRASE_RE.search(after):
            clause = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(after, 1)[0].strip()
            words = _strip_leading_tag_adverb(clause).split()
            if words:
                return words
    verb = _SIBLING_TAG_VERB_RE.search(rest)
    if not verb or verb.start() == 0:
        return None
    after_verb = rest[verb.end():]
    if not _is_valid_tag_post_verb(after_verb):
        return None
    before = rest[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END for c in before):
        return None
    before = _SIBLING_TAG_INTERJECTION_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    before = _SIBLING_TAG_ADVERBIAL_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    words = before.split()
    return words or None


def _context_links_role_and_name(nfc, role_tokens, name_tokens):
    """True when `nfc` pairs `role_tokens` and `name_tokens` in an appositive expression."""
    role_pat = r"\s+".join(re.escape(w) for w in role_tokens)
    name_pat = r"\s+".join(re.escape(w) for w in name_tokens)
    return bool(
        re.search(rf"\b{role_pat}\s+{name_pat}(?![\w'-])", nfc, re.I)
        or re.search(rf"\b{name_pat}\s*,\s*(?:the|a|an)\s+(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}{role_pat}(?![\w'-])", nfc, re.I)
    )


def _role_phrases_compatible(role_a_cf, role_b_cf):
    """True when two lowercase role token tuples share the same role head and compatible modifiers."""
    if not role_a_cf or not role_b_cf:
        return False
    head_a = _canonical_role_stem(role_a_cf[-1], _HUMAN_ROLE_NOUNS) or role_a_cf[-1].rstrip("s")
    head_b = _canonical_role_stem(role_b_cf[-1], _HUMAN_ROLE_NOUNS) or role_b_cf[-1].rstrip("s")
    return head_a == head_b and _role_modifiers_match(role_a_cf[:-1], role_b_cf[:-1])


def _is_only_other_participant(prior, subject, subject_form):
    """Resolve an implicit recipient only inside a bounded two-person introduction."""
    people = set()
    unique_actor = None
    last = None
    for _, sentence, question in prior:
        unique = _UNIQUE_PERSON_RE.fullmatch(sentence)
        action = unique or _PRONOUN_ANTECEDENT_RE.fullmatch(sentence)
        if not action or question:
            return False
        if not unique and action["place"] and _matches_noun_set(action["place"], _HUMAN_ROLE_NOUNS):
            return False
        person = action["subject"].casefold()
        if person in _SUBJECT_PRONOUNS:
            if not last or len(people) != 1 or (unique and person != subject_form):
                return False
            person = last
        elif not _is_valid_proper_name_words(action["subject"].split()):
            return False
        people.add(person)
        if unique and _GENDER_NOUN_PRONOUNS[unique["noun"].casefold()] == subject_form:
            unique_actor = person
        last = person
    return unique_actor is not None and people == {unique_actor} and subject.casefold() != unique_actor


def _is_dream_framed_delivery(clause):
    """A dream can frame the clause or modify the delivery directly."""
    clause = clause.strip()
    frame = _DREAM_SETTING_RE.search(clause)
    if not frame:
        return False
    if frame.start() == 0:
        rest = clause[frame.end():].lstrip()
        return rest.startswith(",") or _has_explicit_clause_subject(rest)
    if frame.end() != len(clause):
        return False
    before = clause[:frame.start()].rstrip(" ,")
    for pattern in (_INANIMATE_DELIVERY_ACTIVE_RE, _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE, _LIVE_TAKEOVER_RE):
        for delivery in pattern.finditer(before):
            if re.fullmatch(r"(?:\s+(?:aloud|live|personally|in person))*", before[delivery.end():], re.I):
                return True
    return False


def _split_nested_quote_segments(text):
    """Split `text` into unquoted chunks and top-level balanced quoted spans."""
    find_close = _get_nested_quote_matcher(text)
    length = len(text)
    segments = []
    plain = []
    memo = {}  # the single-quote checks look ahead, and share what they find
    pos = 0
    while pos < length:
        char = text[pos]
        close_pos = find_close(pos)
        if close_pos is None:
            close_pos = -1
        if char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, pos):
            single_closer = _SINGLE_QUOTE_OPEN_CLOSE[char]
            limit = _single_quote_span_limit(text, pos)
            stack = [(pos, single_closer)]
            cursor = pos + 1
            while cursor < limit:
                level_closer = stack[-1][1]
                if (text[cursor] == level_closer
                        and _record_single_quote_closer(
                            text, cursor, limit, stack[-1][0], memo=memo)):
                    stack.pop()
                    if not stack:
                        close_pos = cursor
                        break
                else:
                    inner_closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[cursor])
                    if inner_closer is not None and _is_single_quote_opener(text, cursor):
                        stack.append((cursor, inner_closer))
                cursor += 1
        if close_pos != -1:
            if plain:
                segments.append(("plain", "".join(plain)))
                plain = []
            inner = text[pos + 1:close_pos].strip()
            nxt = close_pos + 1
            while nxt < length and text[nxt].isspace():
                nxt += 1
            ends_sentence = bool(inner and inner[-1] in _SENTENCE_END)
            starts_new = nxt >= length or _is_evidence_upper_initial(text[nxt])
            mask_token = "“”." if ends_sentence and starts_new else "“”"
            segments.append(("quote", inner, mask_token))
            pos = close_pos + 1
            continue
        plain.append(char)
        pos += 1
    if plain:
        segments.append(("plain", "".join(plain)))
    return segments


def _project_quote_evidence(segments):
    """Build an outer-clause scan string keeping candidate name/label spans and their offsets."""
    out = []
    quote_spans = []
    offset = 0
    for seg in segments:
        if seg[0] == "plain":
            chunk = seg[1]
            out.append(chunk)
            offset += len(chunk)
            continue
        _, inner, mask_token = seg
        words = inner.split()
        if _is_valid_proper_name_words(words) or _is_valid_device_label_words(words):
            quoted = f"“{inner}”"
            quote_spans.append((offset, offset + len(quoted)))
            out.append(quoted)
            offset += len(quoted)
        else:
            out.append(mask_token)
            offset += len(mask_token)
    return "".join(out), quote_spans


def _mask_nested_quote_spans(text, *, keep_names=False):
    """Mask balanced nested quotations so quoted claims cannot act as asserted source rebinds."""
    segments = _split_nested_quote_segments(text)
    if not keep_names:
        return "".join(seg[1] if seg[0] == "plain" else seg[2] for seg in segments)
    # Project the whole outer context first so a valid later device label
    # definition establishes an earlier quoted lowercase or numeric operand,
    # while keeping quoted predicate claims opaque.
    evidence_text, quote_spans = _project_quote_evidence(segments)
    out = []
    for seg in segments:
        if seg[0] == "plain":
            out.append(seg[1])
            continue
        _, inner, mask_token = seg
        words = inner.split()
        if _is_valid_proper_name_words(words) or (
            _is_valid_device_label_words(words)
            and _has_named_inanimate_evidence(evidence_text, words, _quote_spans=quote_spans)
        ):
            out.append(f"“{inner}”")
        else:
            out.append(mask_token)
    return "".join(out)


def _role_modifiers_match(target_mods, mention_mods):
    """True when `mention_mods` is compatible with the complete `target_mods` phrase.

    Compares the full trailing modifier sequence closest to the head noun so
    roles sharing a trailing modifier (`day shift porter` vs `night shift
    porter`, `west wing guard` vs `east wing guard`) stay distinct, while a
    bare mention or an extra leading descriptive adjective (`tall night shift
    porter` vs `night shift porter`) remains conservatively compatible.
    """
    if not target_mods or not mention_mods:
        return True
    shared = min(len(target_mods), len(mention_mods))
    return tuple(target_mods[-shared:]) == tuple(mention_mods[-shared:])


def _preceding_modifiers_at(text, pos, limit=6):
    """Collect up to `limit` non-boundary modifier tokens immediately before `pos`."""
    prefix = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", text[:pos])[-1]
    toks = _CLAUSE_TOKEN_RE.findall(prefix)
    mods = []
    for tok in reversed(toks):
        tok_cf = tok.casefold()
        if tok_cf in _NP_BOUNDARY_WORDS or _strip_possessive(tok) is not None:
            break
        if (tok.isascii() and tok.isdigit()) or tok_cf in _NUMBER_WORDS:
            continue
        mods.append(tok_cf)
        if len(mods) >= limit:
            break
    return tuple(reversed(mods))


def _matches_depicted_role(text, start_pos, target_stem, distinct_mods):
    """Match the depicted NP against the independently attested reporting role."""
    tail = text[start_pos:]
    # Stop at the first clause punctuation delimiter.
    clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", tail, maxsplit=1)[0]
    tokens = _CLAUSE_TOKEN_RE.findall(clause)
    if not tokens:
        return False
    idx = 0
    if tokens[idx].casefold() in _PREDET_QUANTIFIERS:
        idx += 1
        if idx + 1 < len(tokens) and tokens[idx].casefold() == "of":
            idx += 1
    if idx < len(tokens) and tokens[idx].casefold() in (_DISPLAYED_DETERMINERS | _POSTDET_QUANTIFIERS):
        idx += 1
    # Walk up to 10 numerals/modifiers/nouns within the NP before a boundary or verb.
    np_words = []
    for tok in tokens[idx:idx + 10]:
        tok_cf = tok.casefold()
        if _strip_possessive(tok) is not None:
            break
        if (tok.isascii() and tok.isdigit()) or tok_cf in _NUMBER_WORDS:
            continue
        if tok_cf in _NP_BOUNDARY_WORDS:
            break
        if _canonical_role_stem(tok_cf, {target_stem}) is not None:
            return _role_modifiers_match(distinct_mods, np_words)
        np_words.append(tok_cf)
    return False


def _role_mentions_in_clause(clause, target_stem):
    """Yield `(mods, after_text)` for each mention of `target_stem` in `clause`."""
    for match in _CLAUSE_TOKEN_RE.finditer(clause):
        if _canonical_role_stem(match.group(), {target_stem}) is not None:
            yield _preceding_modifiers_at(clause, match.start()), clause[match.end():]


def _split_evidence_clauses(sentence):
    """Split `sentence` into left-to-right clauses for referent-scoped evidence."""
    fronted = _ROLE_FRONTED_SUBORDINATE_RE.match(sentence.strip())
    seeds = (
        [fronted.group("sub_body").strip(), fronted.group("main").strip()]
        if fronted else [sentence.strip()]
    )
    clauses = []
    for seed in seeds:
        for part in _ROLE_CLAUSE_SPLIT_RE.split(seed):
            cleaned = part.strip(" ,")
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _has_depiction_location_for_mention(clause, after_stripped, target_stem, distinct_mods, media):
    """True when a depiction-location PP binds this role or its reporting predicate to artwork."""
    location = _DEPICTION_LOCATION_RE.match(clause)
    if location and _matches_depicted_role(clause, location.end(), target_stem, distinct_mods):
        return True
    if _DEPICTION_POST_SUBJECT_LOC_RE.match(after_stripped):
        return True
    for loc_match in _DEPICTION_LOCATION_SEARCH_RE.finditer(after_stripped):
        before_loc = after_stripped[:loc_match.start()]
        if _DEPICTION_LOC_NEGATED_RE.search(before_loc):
            continue
        local_pred = _DEPICTION_COORD_VERB_SPLIT_RE.split(before_loc)[-1].strip(" ,")
        if local_pred and (
            _DEPICTION_EMBODIED_PRED_RE.match(local_pred)
            or _DEPICTION_SPEECH_PRED_RE.match(local_pred)
        ):
            return True
    for loc_match in _DEPICTION_SPEECH_ORIGIN_SEARCH_RE.finditer(after_stripped):
        medium = loc_match["medium"]
        if medium and medium.casefold() not in media:
            continue
        before_loc = after_stripped[:loc_match.start()]
        if _DEPICTION_LOC_NEGATED_RE.search(before_loc):
            continue
        local_pred = _DEPICTION_COORD_VERB_SPLIT_RE.split(before_loc)[-1].strip(" ,")
        if not local_pred:
            continue
        if _DEPICTION_SPEECH_PRED_RE.match(local_pred):
            return True
        if (loc_match.group("prep").casefold() in {"in", "inside", "within"}
                and _DEPICTION_STATIC_POSTURE_PRED_RE.match(local_pred)):
            return True
    return False


def _resolve_role_referent_evidence(context, target_stem, target_mods, *,
                                    is_polysemous, is_trailing=False):
    """Resolve referent-bound `(explicit_print, depicted, live)` for `(target_stem, target_mods)`."""
    if not context:
        return False, False, False
    nfc = _normalize_evidence_text(context)
    non_live_mod_set = _POLYSEMOUS_NON_LIVE_PREFIXES if is_polysemous else _NON_LIVE_MODIFIERS
    target_has_live_mod = any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in target_mods)

    explicit_print = False
    depicted_direct = False
    depicted_external_object = False
    live_evidence = False
    separate_live_subject = False
    seen_target_in_prev_sent = False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(nfc) if s.strip()]
    # Only distinguish modified roles when a separate non-depiction clause puts
    # the complete reporting mention in subject position with a live predicate.
    # Location evidence only uses media introduced by a depiction predicate.
    media = {m["head"].casefold() for sentence in sentences
             if (m := _DEPICTING_SUBJECT_RE.match(sentence))}
    distinct_mods = ()
    if target_mods:
        for sentence in sentences:
            for clause in _split_evidence_clauses(sentence):
                if (_DEPICTION_VERB_TRIGGER_RE.search(clause)
                        or _DEPICTION_LOCATION_RE.match(clause.strip())
                        or _CARRIER_PREP_TRIGGER_RE.search(clause)
                        or _DISTANT_PERSON_RE.search(clause)
                        or _IDIOMATIC_STOOD_TO_RE.search(clause)):
                    continue
                for mods, after in _role_mentions_in_clause(clause, target_stem):
                    if (len(mods) >= len(target_mods)
                            and mods[-len(target_mods):] == target_mods
                            and not any(_matches_noun_set(m, non_live_mod_set) for m in mods)):
                        after_s = after.lstrip()
                        if _has_depiction_location_for_mention(clause, after_s, target_stem, (), media):
                            continue
                        if re.match(
                                rf"^(?:(?:himself|herself|themselves)\s+)?"
                                rf"(?:{_EMBODIED_LIVE_VERBS_PAT}|is\s+here|was\s+here|shut|closed)\b",
                                after_s, re.IGNORECASE):
                            distinct_mods = target_mods
                            break
                if distinct_mods:
                    break
            if distinct_mods:
                break
    for sent in sentences:
        sent_mentions_target = False
        sent_has_depiction = False
        sent_has_print = False

        # Check separate-sentence human pronoun coreference (`Listen to the museum guide. She has...`)
        if seen_target_in_prev_sent and re.match(r"^(?:She|He)\b", sent):
            live_evidence = True

        if seen_target_in_prev_sent and re.match(
                r"^It\s+(?:is|was)\s+(?:a|an)\s+(?:\w+\s+){0,2}"
                r"(?:leaflet|brochure|flyer|sheet|handout|booklet)\b", sent, re.I):
            explicit_print = True

        # Split contrastive/coordinated clauses and evaluate depiction/print/live
        # evidence per governing clause so a first-conjunct depiction does not
        # suppress a physical speaker stepping past it in the next conjunct.
        clauses = _split_evidence_clauses(sent)
        clause_has_non_live_mod = []
        clause_has_live_mod = []
        for clause in clauses:
            clause_has_depiction = False
            clause_has_print = False
            c_non_live = False
            c_live = False

            # Check depiction verb triggers (`The comic depicts the three tall young apprentices...`)
            subject = _DEPICTING_SUBJECT_RE.match(clause)
            if subject and _matches_depicted_role(clause, subject.end(), target_stem, distinct_mods):
                depicted_direct = True
                clause_has_depiction = True
            for m in _DEPICTION_VERB_TRIGGER_RE.finditer(clause):
                if _matches_depicted_role(clause, m.end(), target_stem, distinct_mods):
                    depicted_direct = True
                    clause_has_depiction = True

            # Check visual speech carrier triggers (`speech bubble for ...`, `portrait of the nurse`)
            for m in _CARRIER_PREP_TRIGGER_RE.finditer(clause):
                if _matches_depicted_role(clause, m.end(), target_stem, distinct_mods):
                    if re.fullmatch(_EXTERNAL_DEPICTION_CARRIER_PAT, m.group("carrier"), re.IGNORECASE):
                        depicted_external_object = True
                    else:
                        depicted_direct = True
                    clause_has_depiction = True

            # Check possessive speech carrier (`the nurse's speech bubble`,
            # `the night shift porter's speech bubble`)
            for m in _POSSESSIVE_CARRIER_RE.finditer(clause):
                if _canonical_role_stem(m.group("role"), {target_stem}) is not None:
                    poss_mods = _preceding_modifiers_at(clause, m.start("role"))
                    if _role_modifiers_match(distinct_mods, poss_mods):
                        depicted_direct = True
                        clause_has_depiction = True

            # Check polysemous read vs listen verbs (`Read the museum guide`, `Listen to the museum guide`)
            if is_polysemous:
                for m in _POLYSEMOUS_READ_VERB_RE.finditer(clause):
                    np_toks = m.group("np").split()
                    if np_toks and _canonical_role_stem(np_toks[-1], {target_stem}) is not None:
                        if _role_modifiers_match(distinct_mods, tuple(w.casefold() for w in np_toks[:-1])):
                            explicit_print = True
                            clause_has_print = True
                for m in _POLYSEMOUS_LISTEN_VERB_RE.finditer(clause):
                    np_toks = m.group("np").split()
                    if np_toks and _canonical_role_stem(np_toks[-1], {target_stem}) is not None:
                        np_mods = tuple(w.casefold() for w in np_toks[:-1])
                        if (_role_modifiers_match(target_mods, np_mods)
                                and not any(_matches_noun_set(w, non_live_mod_set) for w in np_mods)):
                            live_evidence = True
                            sent_mentions_target = True

            for mods, after in _role_mentions_in_clause(clause, target_stem):
                compatible_target = _role_modifiers_match(target_mods, mods)
                compatible_distinct = _role_modifiers_match(distinct_mods, mods)
                if compatible_target:
                    sent_mentions_target = True
                after_stripped = after.lstrip()
                has_nl_mod = any(_matches_noun_set(m, non_live_mod_set) for m in mods)
                has_lv_mod = any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in mods)

                # Copular or appositive print identification (`The guide was only a booklet`,
                # `the museum guide, a printed booklet`, `Consult the museum guide; it is a folded brochure`)
                cop = _COPULAR_PRINT_PREDICATE_RE.match(after_stripped)
                if cop:
                    cop_words = cop.group("np").split()
                    head = re.split(r"\s+(?:who|which|whose|that|and|with|beside|listing)\b",
                                    " ".join(cop_words), flags=re.I)[0].split()[-1]
                    if compatible_target and (_matches_noun_set(head, _HUMAN_ROLE_NOUNS)
                                              or "who" in cop_words):
                        live_evidence = True
                    if compatible_distinct and (
                            _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS) or head in {
                                "leaflet", "handout", "sheet", "flyer"}):
                        if not target_has_live_mod or not has_nl_mod:
                            explicit_print = True
                            clause_has_print = True

                # Strict passive non-live predicate (`The audio guide is muted`, `... is printed`)
                if compatible_distinct and re.match(
                        rf"^(?:is|was|are|were)\s+{_STRICT_NON_LIVE_PREDICATE_PAT}",
                        after_stripped, re.IGNORECASE):
                    if not target_has_live_mod or not has_nl_mod:
                        explicit_print = True
                        clause_has_print = True

                # Surface/depiction passive (`was painted onto a board with a speech bubble`),
                # NOT body paint (`was painted blue for the parade`).
                if compatible_distinct and _SURFACE_DEPICTION_PREDICATE_RE.match(after_stripped):
                    depicted_direct = True
                    clause_has_depiction = True

                if compatible_distinct and has_nl_mod:
                    c_non_live = True
                if compatible_target and has_lv_mod and not has_nl_mod:
                    c_live = True

                # Depiction location bound to this role or its reporting predicate
                if compatible_distinct and _has_depiction_location_for_mention(
                        clause, after_stripped, target_stem, distinct_mods, media):
                    depicted_direct = True
                    clause_has_depiction = True

                # Independent active/embodied clause with this role as subject
                if (compatible_target and not has_nl_mod
                        and not clause_has_depiction and not clause_has_print
                        and not _DISTANT_PERSON_RE.search(clause)
                        and not _IDIOMATIC_STOOD_TO_RE.search(clause)):
                    if re.match(rf"^(?:{_EMBODIED_LIVE_VERBS_PAT}|shut|closed)\b", after_stripped, re.IGNORECASE):
                        if _DEPICTION_SPEECH_RESET_RE.search(after_stripped):
                            depicted_direct = False
                        live_evidence = True
                        separate_live_subject = True
                    elif re.match(r"^(?:is|was)\s+here\b", after_stripped, re.IGNORECASE):
                        live_evidence = True
                        separate_live_subject = True
            sent_has_depiction = sent_has_depiction or clause_has_depiction
            sent_has_print = sent_has_print or clause_has_print
            clause_has_non_live_mod.append(c_non_live)
            clause_has_live_mod.append(c_live)

        # Contrastive entity disambiguation: a non-live modified NP in one clause
        # contrasted via while/whereas/but against a live-modified NP in another
        # clause (`The printed guide ... while our tour guide held the pass`)
        # refers to a separate object, not the live speaker.
        any_nl = any(clause_has_non_live_mod)
        any_lv = any(clause_has_live_mod)
        if any_nl and not (len(clauses) > 1 and any_lv):
            if not target_has_live_mod:
                explicit_print = True
                sent_has_print = True
        if any_lv and not sent_has_print:
            live_evidence = True

        sent_has_competing_human = any(
            _canonical_role_stem(tok, _HUMAN_ROLE_NOUNS) not in (None, target_stem)
            for tok in _CLAUSE_TOKEN_RE.findall(sent)
        )
        seen_target_in_prev_sent = (
            sent_mentions_target and not sent_has_print
            and not sent_has_depiction and not sent_has_competing_human
        )

    # Trailing neuter copular print contradiction for polysemous speaker (`It was only a booklet.`)
    if is_trailing and is_polysemous and not live_evidence:
        for sent in sentences[:1]:
            m = re.match(
                r"^It\s+(?:is|was)\s+(?:(?:only|just|merely|simply)\s+)?(?:a|an|the)\s+"
                rf"(?P<np>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\b",
                sent, re.IGNORECASE,
            )
            if m and any(_matches_noun_set(w, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                         or _matches_noun_set(w, _NON_LIVE_MODIFIERS)
                         for w in m.group("np").split()):
                explicit_print = True

    # Depiction resolution: an external depiction (`portrait of the nurse`,
    # `statue of the guard`) does not poison a separate live sentence where
    # the live person acts (`The nurse caught it...`, `The guard walked past it...`).
    depicted = depicted_direct or (depicted_external_object and not separate_live_subject)
    if target_has_live_mod and live_evidence and not explicit_print:
        depicted = False
    return explicit_print, depicted, live_evidence


def _resolve_addressee_presence(trailing, recipient_stem, recipient_mods, *, physical=False):
    present = physical or any(m in _CO_PRESENCE_MODIFIERS for m in recipient_mods)
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b",
                           _normalize_evidence_text(trailing or ""), flags=re.I):
        for mods, after in _role_mentions_in_clause(clause, recipient_stem):
            if mods and (not recipient_mods or mods != recipient_mods):
                continue
            predicate = re.split(r"\band (?:an?|the|another)\b", after, maxsplit=1, flags=re.I)[0]
            if _DISTANT_PERSON_RE.search(predicate):
                return False
            if (not _IDIOMATIC_STOOD_TO_RE.search(predicate)
                    and re.match(rf"^\s*{_POSTURE_VERBS_PAT}\b", predicate, re.I)
                    and _CO_PRESENCE_PHRASE_RE.search(predicate)):
                present = True
    return present
# Adverbs can flank an explicit negation. Keep its copula and complement
# together so that a denial involving a third person cannot cancel this pair.
_ROLE_IDENTITY_ADVERB = rf"(?=(?:{_LY_MODIFIER}|{_CONJUNCT_ADVERB}) ){_EVIDENCE_WORD_PAT}"
_ROLE_NEGATION = rf"(?: (?:{_ROLE_IDENTITY_ADVERB} )*(?:not|never|no longer)|n['’]t) (?:{_ROLE_IDENTITY_ADVERB} )*"
_ROLE_ASSERTED_PAIR_ADV_PAT = (
    r"(?:(?:in fact|in reality|actually|really|indeed|clearly|plainly|simply|still|now) )*"
)
_ROLE_PAIR_CORRECTION_RE = lazy_compile(
    rf"(?:are|were)(?:{_ROLE_NEGATION}(?:one and )?the same person"
    rf"| {_ROLE_ASSERTED_PAIR_ADV_PAT}(?:two )?(?:different|distinct|separate) (?:people|persons))(?=\s|$)"
)
_ROLE_CORRECTION_LEAD_RE = lazy_compile(r"^(?:in fact|actually|in reality)\s*,?\s+", re.I)
_ROLE_PLACE_ADJUNCT_RE = lazy_compile(
    rf"^(?:at|on|in|inside|outside|near|by|under|beside|between|before|after|during|as of)\s+"
    rf"(?P<landmark>(?:{'|'.join(sorted(_DISPLAYED_DETERMINERS | {'its'}))})\s+"
    rf"{_LANDMARK_NOMINAL}),?\s+(?=the\s|an?\s|both\s)", re.I,
)
# A reporting subject can follow a free adverb, but an identity assertion
# cannot discard its modality ("hypothetically, A was B"). Admit only a
# bounded temporal complement before the subject of an identity claim.
_ROLE_IDENTITY_TIME_RE = lazy_compile(
    rf"^(?:at|by|before|after|during|on|as of)\s+"
    rf"{_EVIDENCE_WORD_PAT},?\s+", re.I,
)
_ROLE_FREQUENCY_ADVERBS = frozenset({"always", "frequently", "often", "rarely", "regularly", "seldom", "usually"})

_ROLE_SUBJECT_ADJUNCT_RE = lazy_compile(
    rf"^(?:(?:at|on|in|before|after|by|during|as of)\s+{_EVIDENCE_WORD_PAT}(?:(?:\s+{_EVIDENCE_WORD_PAT})*,)?"
    rf"|(?:together|{_CONJUNCT_ADVERB}|{_LY_MODIFIER}),?)\s+", re.I,
)


_MEASURED_TEMPORAL_BOUNDARY_RE = lazy_compile(
    rf"\b{_TIME_UNIT}\s+(?=before\b|after\b)",
    re.I,
)


def _get_role_report_fronted_clause(statement):
    fronted = _FRONTED_SUBORDINATE_RE.match(statement)
    if fronted:
        return fronted
    # A measured time phrase can be arbitrarily compound. Anchor at its
    # right edge inside the introductory clause, then parse the same boundary.
    intro, comma, _ = statement.partition(",")
    if comma and (edge := _MEASURED_TEMPORAL_BOUNDARY_RE.search(intro)):
        return _FRONTED_SUBORDINATE_RE.match(statement[edge.end():])
    return None


_ROLE_SUBJECT_HEADS = _HUMAN_ROLE_NOUNS | (_OTHER_TITLE_PREFIXES - _NP_BOUNDARY_WORDS)


def _get_quantified_subject_words(words):
    if len(words) >= 4 and [w.casefold() for w in words[:3]] == ["a", "pair", "of"]:
        return ["both", *words[3:]] if _is_plural_human_form(words[-1].casefold()) else None
    return words


_ROLE_OBJECT_START = (_DISPLAYED_DETERMINERS | _PREDET_QUANTIFIERS | _POSTDET_QUANTIFIERS
                      | _TAG_OBJECT_PRONOUNS | _NUMBER_WORDS | {"it"})


def _is_bare_verb_complement(words, start):
    """Can the remaining phrase be the object or location of the preceding verb?"""
    if len(words) - start > 5:
        return False
    tail = [word.casefold() for word in words[start:]]
    # An adverb and participle can jointly modify the object head. Keep
    # that constituent together when looking for an independent finite verb.
    if len(tail) >= 3 and re.fullmatch(_LY_MODIFIER, tail[0]) and tail[1].endswith(("ed", "en")):
        tail = tail[2:]
    if any(word.endswith("ed") or _CLAUSE_VERB_STOP_RE.fullmatch(word)
           or _SUBJECT_MODAL_RE.match(word) or word in {"are", "were"} for word in tail):
        return False
    if tail[0] in _NP_POST_MODIFIER_STOPS:
        return True
    if (len(tail) >= 3 and _has_plural_object_ending(tail[0])
            and tail[1] in {"by", "near", "beneath", "beside"}
            and _parse_subject_np(tail[2:])):
        return True
    # The existing quantified-NP parser checks the whole bare plural object
    # ("old doors") before the candidate verb is excluded from the subject.
    if not _is_plural_human_form(tail[-1]):
        return False
    obj = _parse_subject_np(["both", *words[start:]])
    return bool(obj and obj["kind"] == "np")


_ROLE_SUBJECT_STOPS = (
    _NP_POST_MODIFIER_STOPS | _NON_SUBJECT_TAG_WORDS | _PREDET_QUANTIFIERS
    | _POSTDET_QUANTIFIERS | {"sometimes"}
)
_FLOATED_QUANTIFIERS = _PREDET_QUANTIFIERS | {"each"}


def _has_plural_object_ending(word):
    # English base verbs can end in -ss or -us (pass, focus). Their final
    # letter alone does not mark a plural nominal.
    return _is_plural_human_form(word) and not word.endswith(("ss", "us", "is"))


def _starts_role_object(words):
    if not words:
        return False
    first = words[0].casefold()
    if first in _FLOATED_QUANTIFIERS:
        # A standalone quantifier and its partitive ("both of them") are
        # pronominal objects. A determined object can also precede a PP.
        if len(words) == 1 or words[1].casefold() == "of":
            return True
        # The quantified NP ends before a relative, PP or participial
        # postmodifier. Confirm the nominal head on that boundary; an
        # -ing word can also precede the head ("both loading ramps").
        for end in range(2, min(len(words), 6) + 1):
            if end < len(words):
                following = words[end].casefold()
                # A reduced passive relative needs a nominal head on its
                # left and a complement on its right ("doors reserved for residents").
                passive = False
                agent_phrase = (end + 2 < len(words) and words[end + 1].casefold() == "by"
                                and _has_plural_object_ending(words[end - 1].casefold()))
                if ((following.endswith(("ed", "en")) or agent_phrase) and end + 2 < len(words)
                        and words[end + 1].casefold() in {"by", "for", "to", "at", "in", "on", "from", "with"}):
                    complement = _parse_subject_np(words[end + 2:])
                    passive = (bool(complement and complement["kind"] in {"np", "proper_name", "pronoun", "bare_role"})
                               or _is_bare_verb_complement(words, end + 2))
                if following not in _NP_POST_MODIFIER_STOPS and not following.endswith("ing") and not passive:
                    continue
            obj = _parse_subject_np(words[:end])
            if (obj and obj["kind"] == "np"
                    and (first != "each" or not _is_plural_human_form(obj["head"]))
                    and (first != "both" or _has_plural_object_ending(obj["head"]))
                    and obj["head"] not in _NP_BOUNDARY_WORDS
                    and not obj["head"].endswith("ed")
                    and not _CLAUSE_VERB_STOP_RE.fullmatch(obj["head"])):
                return True
        return False
    return first in _ROLE_OBJECT_START or first.isdecimal()


def _get_leading_person_np(words):
    """Keep the complete person phrase up to its coordination or predicate."""
    best = (0, False)
    for end in range(1, min(len(words) - 1, 6) + 1):
        word = words[end - 1]
        following = words[end].casefold()
        if best[0] and (word.casefold() in _ROLE_SUBJECT_STOPS
                        or _CLAUSE_VERB_STOP_RE.fullmatch(word)):
            break
        np = _parse_subject_np(_get_quantified_subject_words(words[:end]) or ())
        if not np:
            continue
        if np["kind"] in {"proper_name", "office_title_name"}:
            if words[0].casefold() in _PREDET_QUANTIFIERS or _is_evidence_upper_initial(words[end]):
                continue
            return end, False
        if np["kind"] == "bare_role":
            return end, True
        if np["kind"] == "np":
            plural = _is_plural_human_form(np["head"])
            # A transitive predicate followed by its object delimits even
            # an unlisted subject head. The coordination also delimits its left NP.
            takes_object = (following not in _ROLE_SUBJECT_STOPS
                            and not re.fullmatch(_LY_MODIFIER, following)
                            and _starts_role_object(words[end + 1:]))
            # A floated quantifier introduces the predicate even when the
            # preceding NP ends in a title absent from the role vocabulary.
            if (following == "and" or following in _FLOATED_QUANTIFIERS or takes_object
                    or (following in _ROLE_FREQUENCY_ADVERBS and end + 2 < len(words)
                        and (_starts_role_object(words[end + 2:])
                             or _is_bare_verb_complement(words, end + 2)))):
                return end, plural
            quantified = plural and (np["num_val"] or np["predet"])
            if quantified or _matches_noun_set(np["head"], _ROLE_SUBJECT_HEADS):
                if best[0] and _is_bare_verb_complement(words, end):
                    break
                best = end, plural
    return best


def _get_role_statement_body(statement, *, identity_claim=False):
    place = _ROLE_PLACE_ADJUNCT_RE.match(statement)
    if not place and not identity_claim:
        # A nested landmark can precede the coordinated subject. Strip the
        # whole PP only when an explicit subject follows its complement.
        place = re.match(rf"^(?:beside|near|behind|beneath)\s+(?P<landmark>{_DEPICTION_LANDMARK_NP})"
                         rf"\s+(?:to|of)\s+{_DEPICTION_LANDMARK_NP}\s+(?=the\s)", statement, re.I)
    if place and not _NP_BOUNDARY_WORDS.intersection(place["landmark"].casefold().split()[1:]):
        return statement[place.end():]
    if identity_claim:
        return _ROLE_IDENTITY_TIME_RE.sub("", statement)
    adjunct = _ROLE_SUBJECT_ADJUNCT_RE.match(statement)
    if adjunct and _has_explicit_clause_subject(statement[adjunct.end():]):
        return statement[adjunct.end():]
    return statement


def _get_plural_role_subject(statement, disputed_pair=frozenset()):
    words = _get_role_statement_body(statement).split()
    end, plural = _get_leading_person_np(words)
    if end and words[end].casefold() == "and":
        second, _ = _get_leading_person_np(words[end + 1:])
        if second:
            stop = end + 1 + second
            members = (" ".join(words[:end]).casefold(), " ".join(words[end + 1:stop]).casefold())
            # "nurse both guard dogs" admits two bindings: nurse can close
            # a title before "both guard", or govern "both guard dogs".
            # If a distinction could refer to the asserted pair, preserve
            # that reading for the correction. This cannot establish identity.
            if stop + 2 < len(words) and words[stop + 1].casefold() in _FLOATED_QUANTIFIERS:
                verb = words[stop + 2].casefold()
                bare_predicate = stop + 3 == len(words) and not _is_plural_human_form(verb)
                takes_complement = stop + 3 < len(words) and _is_bare_verb_complement(words, stop + 3)
                if (verb not in _ROLE_SUBJECT_STOPS and not _has_plural_object_ending(verb)
                        and (bare_predicate or takes_complement)):
                    extended = (members[0], " ".join(words[end + 1:stop + 1]).casefold())
                    if set(extended) == disputed_pair:
                        members, stop = extended, stop + 1
            # A past-tense predicate can also premodify a bare object:
            # "guard polished tools". Keep either exact title in focus for
            # a subsequent distinction when both complete readings fit.
            if members[0] in disputed_pair and members[1] not in disputed_pair:
                for role in disputed_pair - {members[0]}:
                    title = role.split()
                    other = end + 1 + len(title)
                    shorter, longer = sorted((stop, other))
                    if (longer == shorter + 1 and len(title) >= 2
                            and [w.casefold() for w in words[end + 1:other]] == title
                            and longer + 1 < len(words)
                            and words[longer].casefold().endswith(("ed", "en"))
                            and _is_plural_human_form(words[-1].casefold())
                            and _is_bare_verb_complement(words, longer + 1)):
                        obj = _parse_subject_np(["both", *words[longer:]])
                        if obj and obj["kind"] == "np":
                            members, stop = (members[0], role), other
            return members, " ".join(words[stop:]).casefold()
    if plural:
        return (" ".join(words[:end]).casefold(),), " ".join(words[end:]).casefold()
    return None


def _is_role_pair_description(description, pair):
    """Resolve a definite pair description against the heads and modifiers of both members."""
    words = description.split()
    if words[:2] not in (["the", "two"], ["the", "2"]) and words[0] != "both":
        return False
    parsed = _parse_subject_np(words)
    if not parsed or parsed["kind"] != "np":
        return False
    head = _canonical_role_stem(parsed["head"], _ROLE_SUBJECT_HEADS)
    suffix = [*parsed["modifiers"], head]
    return all(role.split()[-len(suffix):] == suffix for role in pair)


_ROLE_DENIAL_LOCAL_LEAD_RE = lazy_compile(
    r"^(?:here|today|now|locally|tonight|nowadays|"
    r"this\s+(?:morning|afternoon|evening|week|shift|time)|"
    rf"(?:on|in)\s+this\s+{_EVIDENCE_WORD_PAT}),?\s+",
    re.IGNORECASE,
)
_ROLE_NAMED_TEAM_PAT = rf"the (?:{_EVIDENCE_WORD_PAT} ){{1,3}}team"
_ROLE_TEAM_PAT = rf"(?P<team>(?:this|our|that) team|{_ROLE_NAMED_TEAM_PAT})"
_ROLE_TEAM_PREP_PAT = r"(?:on|in|for(?: (?:members|players|staff|personnel|people) of)?|among)"
_ROLE_CURRENT_TEAM_RE = lazy_compile(
    r"^(?:(?:here|today|now|right now|currently),?\s+)?"
    r"(?:(?:we(?:'re|’re| are)|i(?:'m|’m| am)) (?:(?:on|in|with|part of|a member of|members? of) )?"
    r"|(?:we|i) (?:(?:now|currently) )?(?:play (?:for|on)|belong to|represent|serve (?:on|in)|work (?:on|for|in)) "
    rf"|(?:this|our team) is )(?P<team>{_ROLE_NAMED_TEAM_PAT})"
    r"(?:\s+(?:today|now|right now|currently|here))?$",
    re.I,
)
_ROLE_ATTACHED_TEAM_RE = lazy_compile(rf" (?P<only>only )?{_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT}$", re.I)
_ROLE_FRONTED_TEAM_RE = lazy_compile(rf"^(?P<only>only )?{_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT},? ", re.I)
_ROLE_SCOPE_PREDICATE = r"(?:true|valid|accurate|correct|so|the case)"
_ROLE_DEICTIC_SCOPE_RE = lazy_compile(
    r"^(?:that|this) (?:"
    rf"(?P<only>(?:is|was) (?:only {_ROLE_SCOPE_PREDICATE}|(?:{_ROLE_SCOPE_PREDICATE} )?only)"
    r"|(?:applies|applied|holds|held) only|only (?:applies|applied|holds|held))"
    rf"|(?P<postposed>(?:applies|applied|holds|held|(?:is|was) {_ROLE_SCOPE_PREDICATE})(?= .* only$))"
    r"|(?P<denied>(?:is|was) (?:not (?:true|valid|accurate|correct|so|the case)|false|wrong|incorrect|untrue)"
    r"|(?:does|did)(?:n['’]t| not) (?:apply|hold)))"
    rf"\b(?: {_ROLE_TEAM_PREP_PAT} {_ROLE_TEAM_PAT}\b| (?P<here>here|locally)\b)?(?P<tail>.*)$", re.I,
)
_GENERIC_PAIR_ANAPHOR_NOUNS = frozenset({
    "characters", "figures", "men", "people", "persons", "roles", "women",
})


def _is_current_role_team(team, current_team):
    return team in {"this team", "our team"} or bool(team and team == current_team)


def _is_role_scope_retracted(statement, current_team):
    scope = _ROLE_DEICTIC_SCOPE_RE.fullmatch(statement)
    if not scope:
        return False
    team = scope["team"]
    local = scope["here"] or _is_current_role_team(team, current_team)
    if scope["postposed"]:
        return bool(team and scope["tail"].strip() == "only" and not local)
    if scope["only"]:
        # A further condition may narrow even a local assertion.
        return not local or scope["tail"].strip() not in {"", "today", "now", "currently"}
    return bool(local or not team)


def _has_new_plural_object(clause, active_pair=()):
    words = clause.split()
    end, _ = _get_leading_person_np(words)
    if not end:
        return False
    # A transitive verb followed by a quantified plural NP introduces
    # a competing group even when the grammatical subject is singular.
    obj = " ".join(words[end + 1:]).casefold()
    if obj.startswith("a pair of "):
        obj = "two " + obj[len("a pair of "):]
    core = _SOURCE_PREP_BOUNDARY_RE.split(obj, 1)[0].split()
    if len(core) < 2:
        return False
    quant = core[0]
    if quant == "both":
        return (
            _is_plural_human_form(core[-1])
            and core[-1] not in _GENERIC_PAIR_ANAPHOR_NOUNS
            and not _is_role_pair_description(" ".join(core), active_pair)
        )
    return ((quant in (_NUMBER_WORDS - {"one", "zero"}) or quant in {"several", "many"}
             or (quant.isdecimal() and quant not in {"0", "1"}))
            and _is_plural_human_form(core[-1]))


_UNIQUE_PERSON_RE = lazy_compile(
    rf"(?P<subject>(?:the )?{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,4}}?) (?:is|was) the only "
    rf"(?P<noun>{'|'.join(_GENDER_NOUN_PRONOUNS)})(?: (?:here|there|present|awake|in the room))?", re.I,
)


def _get_role_naming_subject(owner, previous):
    """Ground a pronoun naming subject only after a unique local person was identified."""
    if owner in {"he", "she", "they"}:
        unique = _UNIQUE_PERSON_RE.fullmatch(previous)
        if not unique or _GENDER_NOUN_PRONOUNS[unique["noun"].casefold()] != owner:
            return None
        words = unique["subject"].split()
        if words[0].casefold() in _SUBJECT_PRONOUNS:
            return None
        if not (_is_valid_proper_name_words(words) or (
                words[0].casefold() == "the" and _matches_noun_set(words[-1], _HUMAN_ROLE_NOUNS)
                and not _NP_BOUNDARY_WORDS.intersection(w.casefold() for w in words[1:]))):
            return None
        owner = unique["subject"].casefold()
    return owner.removeprefix("“").removesuffix("”")


def _get_asserted_role_equation(assertion):
    """Read the two operands of a supported affirmative identity statement."""
    for pattern in (
        r"(.+?) (?:was|is) (?:also )?called (.+)",
        r"(.+?) and (.+?) (?:are|were) one and the same person",
        r"(.+?),\s*(?:also )?known as (.+?),\s*\w.*",
        r"(.+?)\s*\(\s*(?:also )?known as (.+?)\s*\)\s*\w.*",
        r"(.+?) (?:was|is) (?:(?:also|otherwise|now|again) )?known as (.+)",
        r"(.+?) (?:was|is) (?:(?:also|again|once (?:more|again)) )?(.+)",
    ):
        match = re.fullmatch(pattern, assertion)
        if match:
            return tuple(term.removeprefix("“").removesuffix("”") for term in match.groups())
    return ()


def _has_role_identity_pairs(statements, positive_pairs, denial_pairs=None, *, resolved_namings=None,
                             possible_owner=False):
    pos_pairs = [(a.casefold(), b.casefold()) for a, b in positive_pairs]
    neg_pairs = [(a.casefold(), b.casefold()) for a, b in (denial_pairs or positive_pairs)]
    equated = False
    just_equated = False
    named_owner = None
    name_candidates = {}
    namings = {} if resolved_namings is None else resolved_namings
    current_team = next((m["team"].casefold() for sent in reversed(statements)
                         if (m := _ROLE_CURRENT_TEAM_RE.fullmatch(sent))), None)
    active_pair = set()
    focus = set()

    def _qb(text):
        esc = re.escape(text)
        return rf"(?:{esc}|“{esc}”)"

    for index, statement in enumerate(statements):
        original = _ROLE_CORRECTION_LEAD_RE.sub("", statement)
        # A location or attributed account can qualify a denial. Only an
        # asserted matrix clause can establish (or restore) an equation.
        asserted_body = _ROLE_ASSERTION_TIME_RE.sub("", original)
        scope = _ROLE_FRONTED_TEAM_RE.match(asserted_body)
        if scope:
            asserted_body = asserted_body[scope.end():]
        else:
            scope = (None if _ROLE_DEICTIC_SCOPE_RE.fullmatch(asserted_body)
                     else _ROLE_ATTACHED_TEAM_RE.search(asserted_body))
            if scope:
                asserted_body = asserted_body[:scope.start()]
        foreign = scope and not _is_current_role_team(scope["team"].casefold(), current_team)
        if foreign and not scope["only"]:
            just_equated = False
            continue
        assertion = asserted_body.casefold().removesuffix(" after all")
        denial_body = _ROLE_DENIAL_LOCAL_LEAD_RE.sub(
            "", _get_role_statement_body(asserted_body, identity_claim=True),
        )
        denial_stmt = denial_body.casefold().removesuffix(" after all")
        denial_stmt = re.sub(r",\s*however,\s*", " ", denial_stmt).removesuffix(" too")

        naming = re.fullmatch(
            r"(?P<owner>.+?) (?:was|is|got|became) (?:(?:now|then|later|afterwards|subsequently|eventually|"
            r"thereafter|by then|by now) )*(?:(?P<additional>also named)|(?:re)?named) (?P<name>.+?)"
            r"(?: instead| thereafter| afterwards| from then on| from now on)?", assertion)
        equation = () if naming else _get_asserted_role_equation(assertion)
        owners = set()
        name = None
        if naming or equation:
            if naming:
                owner, name = naming["owner"], naming["name"]
            else:
                owner, name = equation
                if name.startswith("the ") and not owner.startswith("the "):
                    owner, name = name, owner
            subject = _get_role_naming_subject(owner, statements[index - 1] if index else "")
            name = name.removeprefix("“").removesuffix("”")
            if resolved_namings is None:
                # Only a name needs alias resolution. The explicit role in
                # "the juror was renamed" already identifies its owner.
                candidates = name_candidates.get(subject, ()) if subject and not subject.startswith("the ") else ()
                owners = {person for person in candidates if _has_role_identity_pairs(
                    statements[:index], [(person, subject)], resolved_namings=namings, possible_owner=True)}
                if not owners:
                    owners = {subject} if subject else None
                namings[index] = owners
                if not foreign and owners:
                    name_candidates.setdefault(name, set()).update(owners)
            else:
                owners = namings.get(index)
            if naming and not foreign and named_owner and not naming["additional"] and (
                    owners is None or named_owner in owners and subject in active_pair):
                equated = just_equated = False
                named_owner = None
        matched_positive = False
        for first, second in pos_pairs:
            for left, right in ((first, second), (second, first)):
                if (equation == (left, right) or (
                        owners and left in owners and (possible_owner or len(owners) == 1) and name == right)):
                    equated = not foreign
                    named_owner = left
                    just_equated = equated
                    active_pair = {first, second}
                    focus = active_pair
                    matched_positive = True
                    break
            if matched_positive:
                break
        if matched_positive or foreign:
            continue

        matched_denial = False
        for first, second in neg_pairs:
            for left, right in ((first, second), (second, first)):
                qa, qb = _qb(left), _qb(right)
                relation = re.fullmatch(
                    rf"{qa} (?:was|is) {qb}['’]s (?P<role>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,2}})",
                    denial_stmt,
                )
                if ((relation and _matches_noun_set(relation["role"].split()[-1], _HUMAN_ROLE_NOUNS))
                        or re.fullmatch(
                            rf"{qa} (?:was|is)(?: by (?:then|now))?{_ROLE_NEGATION}(?:(?:also )?(?:known as|called|named) )?{qb}",
                            denial_stmt)
                        or re.fullmatch(
                            rf"{qa} (?:is|was) (?:a (?:different|distinct|separate) person (?:from|to)|distinct from) {qb}",
                            denial_stmt)
                        or re.fullmatch(rf"{qa} (?:no longer (?:goes|went) by|(?:was|is) formerly known as) {qb}", denial_stmt)
                        or re.fullmatch(rf"{qa} (?:never used|did(?:n['’]t| not) use) the name {qb}", denial_stmt)
                        or re.fullmatch(rf"{qa} and {qb} {_ROLE_PAIR_CORRECTION_RE.pattern}", denial_stmt)):
                    equated = False
                    just_equated = False
                    matched_denial = True
                    break
            if matched_denial:
                break
        if matched_denial:
            continue

        if equated:
            if just_equated and _is_role_scope_retracted(denial_stmt, current_team):
                equated = False
                just_equated = False
                continue
            just_equated = False
            clause, _, continuation = original.partition(":")
            antecedent = _get_plural_role_subject(clause, active_pair)
            predicate = ""
            if antecedent:
                members, predicate = antecedent
                if len(members) == 2:
                    focus = set(members)
                elif len(focus) != 2 or not _is_role_pair_description(members[0], focus):
                    focus = active_pair if _is_role_pair_description(members[0], active_pair) else set(members)
            elif not continuation and _has_new_plural_object(clause, active_pair):
                focus = set()
            if focus == active_pair:
                # A pronoun can open either side of a colon. Preserve the
                # correction even when an explanation follows its predicate.
                pronoun_clause = next(
                    (part for part in (
                        _ROLE_DENIAL_LOCAL_LEAD_RE.sub("", _get_role_statement_body(clause)),
                        continuation,
                    ) if part.strip().casefold().startswith("they ")),
                    "",
                )
                if (_ROLE_PAIR_CORRECTION_RE.match(pronoun_clause.strip().casefold()[5:])
                        or _ROLE_PAIR_CORRECTION_RE.match(predicate)):
                    equated = False
    return equated


def _has_role_identity(statements, subject, tag):
    return _has_role_identity_pairs(statements, [(subject, tag)], [(subject, tag)])


def _is_role_artwork_landmark(landmark, prior_sentences):
    medium = landmark.split()[-1].casefold()
    return bool(re.search(rf"{_DEPICTION_ART_NP}$", landmark, re.I)) or any(
        m["head"].casefold() == medium for sentence in prior_sentences
        if (m := _DEPICTING_SUBJECT_RE.match(sentence)))


def _strip_leading_tag_adverb(before):
    words = before.split()
    if len(words) >= 2 and _is_evidence_lower_word(words[-1]) and words[-1].endswith("ly"):
        return " ".join(words[:-1])
    return before


def _is_valid_tag_post_verb(after_verb):
    if _PRINTED_MEDIUM_PHRASE_RE.search(after_verb):
        return False
    stripped = after_verb.lstrip(" \t")
    if not stripped or stripped[0] in ".,;:!?…—–-([":
        return True
    word_match = _SIBLING_TAG_NEXT_TOKEN_RE.match(after_verb)
    if not word_match:
        return False
    word = word_match.group(1)
    if not _is_evidence_word(word, allow_period=False):
        return False
    word_cf = word.casefold()
    return (word_cf in _SIBLING_TAG_AFTER_WORDS
            or (_is_evidence_lower_word(word)
                and word_cf not in _SIBLING_TAG_NOT_PARTICIPLE
                and word_cf.endswith(("ly", "ing"))))
_DIRECT_TAG_LINE_BREAK = lazy_compile(_LINE_BREAK)
# A beat's pre-subject adverb is sentence-initial, so its first letter may be
# uppercase ("Slowly, Kit shook his head."); _TAG_ADVERB is lowercase-only.
_CONTINUATION_BEAT_ADVERB = (
    r"(?-i:[A-Za-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)")
# A coordinated adverb phrase before the subject is still the beat's adverb
# slot, not its subject: "Slowly and carefully, Kit shook his head." and
# "Slowly, carefully, Kit shook his head." (#2391 r7 LOW 1). A list runs to
# four adverbs joined by "and" or a comma, and a later adverb may carry one
# lowercase word before it: a degree word ("Slowly and somewhat reluctantly,
# Kit…") or the "and" of a ", and" list ("Slowly, carefully, and quietly,
# Kit…"). "Slowly, carefully and quietly, Kit…" is covered too (#2454).
_CONTINUATION_BEAT_ADVERB_LINK = r"(?:[ \t]*,[ \t]*|[ \t]+and[ \t]+)"
_CONTINUATION_BEAT_ADVERB_PHRASE = (
    rf"{_CONTINUATION_BEAT_ADVERB}"
    rf"(?:{_CONTINUATION_BEAT_ADVERB_LINK}"
    rf"(?:(?-i:[a-z]+)[ \t]+)?{_CONTINUATION_BEAT_ADVERB}){{0,3}}")
# A sentence opener can repeat, and a repeat word can follow it: "Then again
# Kit laughed.", "And then Kit laughed.". Neither word is the beat's subject.
_CONTINUATION_BEAT_REPEAT_ALT = "again|once|twice|too|also"
# A determiner phrase longer than _TAG_NAME's four-word cap ("the stranger in
# the cloak", "the old man by the door") is still the quotation's own tag. This
# shape is abstain-only: it never becomes evidence and the direct read does not
# use it (NIT 1, #2391 r5). The word cap stays bounded so it cannot run on into
# the next sentence; it covers a subject of up to twelve words, beyond the eight
# the earlier r5 cap allowed (#2391 r6 LOW 3).
_CONTINUATION_LONG_SUBJECT = (
    rf"(?:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,11}}")
_CONTINUATION_OWN_TAG_LONG_SUBJECT = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?:"
    rf"(?P<subject>{_CONTINUATION_LONG_SUBJECT})[ \t]+{_SOURCE_TAG_VERBS}\b"
    rf"|{_SOURCE_TAG_VERBS}[ \t]+(?P<subject_after>{_CONTINUATION_LONG_SUBJECT}))"
    rf"(?=[ \t]*[,.!?:;])", re.IGNORECASE)


def _fold_continuation_line_wraps(text):
    """Fold one paragraph's hard line wraps to spaces; a paragraph break ends it.

    Only physical line wraps (CRLF, CR or LF) need folding here.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _CONTINUATION_LINE_WRAP.sub(" ", paragraph)


def _get_direct_speech_tag(tail, roster_keys):
    """Leave a lowercase tail after an inverted name to the own-tag check."""
    tag = _SOURCE_SPEECH_TAG.match(tail)
    if tag and tag["after"]:
        name = tag["after"]
        if title := _TAG_OTHER_TITLE_START.match(tail, tag.start("after")):
            # The tag pattern can back off to the rank before a long
            # modifier. Read the following name from the source tail.
            subject = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(tail[title.end():].strip(), 1)[0]
            if _is_valid_tag_name(subject):
                # A complete titled name needs its own roster match. The
                # title alone cannot prove the speaker (#2953).
                return tag if tag.end("after") > title.end() else None
            # "said Gen. Vale left." ends at the roster name. Match again
            # up to its period so both proof offsets end there too.
            if title[0][:-1].casefold() in roster_keys:
                return _SOURCE_SPEECH_TAG.match(tail, 0, title.end())
            return tag
        words = name.split()
        # A capital after a particle may still belong to the name
        # ("Vale de Vere"). Keep that unresolved direct tag.
        if words[0][:1].isupper() and words[-1][:1].islower():
            return None
    return tag


def _get_direct_tag_tail(text):
    """One paragraph of `text` with each single line break as same-length spaces.

    The direct speech-tag read uses this, so a tag split across one hard wrap
    matches (#2387) while every offset into the result is still the offset
    into `text`. `_SOURCE_SPEECH_TAG` separates words with `[ \t]+`, so a CRLF
    read as two spaces is the same gap. A paragraph break ends the tail, the
    same reading `_fold_continuation_line_wraps` uses.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _DIRECT_TAG_LINE_BREAK.sub(
        lambda match: " " * len(match.group(0)), paragraph)


def _flatten_continuation_dotted_title(tail):
    """Drop the period of a title abbreviation so the guard shapes can match.

    "Mrs. Bennet said." becomes "Mrs Bennet said.", and the same happens
    anywhere in `tail` ("old Mr. Bennet said."), so a title outside the
    vocabulary ("Col.", "M.", "Messrs.") is covered by the same shape. A
    coordinated "&" is normalised to "and" first, so both spellings of the
    conjunction are covered. Only the period is removed; the whitespace after
    it stays. The result is only tested by the continuation guard and never
    becomes evidence.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    return _CONTINUATION_DOTTED_ABBREVIATION.sub(r"\g<title>", tail)


def _quote_ends_with_question(text):
    """Whether a quotation's own text ends in a question mark (incl. ?!)."""
    text = text.rstrip()
    return text.endswith("?") or text.endswith("?!")


def _get_continuation_tag_verb(match):
    """The speech verb a bare continuation tag carries, casefolded."""
    for group in ("verb_a", "verb_b", "verb_c"):
        value = match.group(group)
        if value:
            return value.casefold()
    return None


def _get_continuation_named_clause_subject(tail):
    """The name that opens `tail` before a direct speech verb, or None.

    "Kit said it flatly." is the quotation's own tag even though the direct
    rule cannot read the words after the verb (#2454), and its subject is
    "Kit". A pronoun, a determiner or a sentence opener as the first word is
    not a name, so those return None.
    """
    named = _CONTINUATION_OWN_TAG_NAMED_CLAUSE.match(tail)
    if named is None:
        return None
    subject = named.group("subject")
    first = subject.split()[0]
    key = first.casefold()
    if (first[:1].isupper() and key not in _CONTINUATION_TAG_PRONOUNS
            and key not in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            and key not in _SENTENCE_OPENING_WORDS):
        return subject
    return None


def _is_continuation_named_clause(tail):
    """Whether `tail` opens with a capitalised name and a direct speech verb."""
    return _get_continuation_named_clause_subject(tail) is not None


def _get_continuation_inverted_named_tag(tail):
    """The inverted tag with a capitalised subject that opens `tail`, or None.

    `tail` is the text after the closing quote, with or without the guard's
    flattened titles. "says Mr. Ben with the air of a tired man," and "said
    Kit and Ben," match. "said he with a smile," does not, because its
    subject is lowercase.
    """
    match = _CONTINUATION_OWN_TAG_INVERTED_NAMED.match(tail)
    if match is None:
        return None
    # A dotted title in any case marks the quotation's own tag (#2387 L1).
    return match if match.group("title") or match.group("words")[:1].isupper() else None


def _get_continuation_inverted_tag_subject(tail):
    """The one name an inverted tag at the start of `tail` gives, or None.

    `tail` is the folded text after the closing quote; a tag behind a colon
    introducer gives no subject, so its quotation abstains. The subject is the
    dotted title, if any, and the capitalised words after the verb ("Mr. Ben"
    in "says Mr. Ben with the air of a tired man,"). The title keeps its
    period, because the resolver reads "Mr. Ben" as a title and "Mr Ben" as
    an unknown two-word name. It is None when the subject is coordinated
    ("Kit and Ben", "Mr. and Mrs. Vale"), because the tag names two people. A
    possessive ("Kit's mother") and a capitalised pronoun, determiner or
    sentence opener ("said I", "said The man") are left to the resolver,
    which names nobody for them.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    match = _get_continuation_inverted_named_tag(tail)
    if match is None:
        return None
    # A failed direct read must not recover an initial or title as an
    # alias when checking earlier speakers in the paragraph.
    words = match.group("words").split()
    if not match["title"] and len(words) == 1 and _TAG_PERIOD.match(tail, match.end("words")):
        return None
    count = 0
    while count < len(words) and words[count][:1].isupper():
        count += 1
    if count < len(words) and words[count].casefold() in _CONTINUATION_COORDINATORS:
        return None
    return ((match.group("title") or "") + " ".join(words[:count])).strip()


def _get_continuation_guard_text(tail):
    """`tail` as the own-tag shapes read it: no colon introducer, flat titles."""
    return _flatten_continuation_dotted_title(
        _CONTINUATION_COLON_INTRODUCER.sub(" ", tail, count=1))


def _has_continuation_own_tag(tail):
    """Whether the text after a closing quote carries that quotation's tag.

    True when `tail` matches the direct-tag rule ("Kit said.", "Kit muttered.",
    "Kit said to Nita."), the same rule behind a dash introducer
    ("No"-Kit said.), a clause-shaped tag ("Kit began.", "Kit went on.",
    "Kit, however, said.", "Kit (smiling) said."), or that clause inverted
    ("began Kit.", "interposed Kit.", "came Kit's reply.", "came the
    reply."), behind a colon or in parentheses ("(Kit said)."), or with
    words the direct rule cannot read after its verb ("Kit said it
    flatly.", "says Mr. Ben with the air of a tired man,"). A subject longer
    than the direct rule's four-word cap ("the old man by the door said.")
    is still recognised, because a quotation with a tag of its own must never
    inherit the previous speaker. A title abbreviation's period ("Mrs. Bennet
    said.", "old Mr. Bennet said.", "Col. Brandon said.") is dropped first,
    because _TAG_WORD cannot cross it.
    Any hit means the quotation belongs to that tag, so it must not inherit
    the previous quotation's speaker; it also means the dash/clause form is
    not evidence.
    """
    parenthesised = _CONTINUATION_PARENTHESISED_TAG.match(tail)
    if parenthesised:
        inner = _flatten_continuation_dotted_title(parenthesised.group("tag") + ".")
        if (_SOURCE_SPEECH_TAG.match(inner)
                or _is_continuation_named_clause(inner)):
            return True
    tail = _get_continuation_guard_text(tail)
    if _SOURCE_SPEECH_TAG.match(tail):
        return True
    dash = _DASH_TAG_INTRODUCER.match(tail)
    if dash and _SOURCE_SPEECH_TAG.match(tail[dash.end():]):
        return True
    clause = _CONTINUATION_OWN_TAG_CLAUSE.match(tail)
    if clause is not None:
        if clause.group("pronoun"):
            return True
        subject = clause.group("subject").split()
        if (subject[0][:1].isupper()
                or subject[0].casefold()
                in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS):
            return True
    if (_is_continuation_named_clause(tail)
            or _get_continuation_inverted_named_tag(tail) is not None):
        return True
    return (_CONTINUATION_OWN_TAG_DETERMINER_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_VERB_FIRST.match(tail) is not None
            or _CONTINUATION_OWN_TAG_LONG_SUBJECT.match(tail) is not None)


# An action beat that names another character is not evidence that the
# quotation continues the earlier tag: "No." Kit crossed his arms. Pronouns and
# determiner phrases ("She", "the man") are not names, so "No." She shook her
# head. keeps the inherited speaker; a beat naming A's own speaker adds
# nothing, so it keeps it too. A sentence-opening word ("Then Kit laughed."),
# optionally followed by a comma and/or one -ly adverb ("Then, Kit laughed.",
# "Then suddenly Kit laughed.", "Slowly, Kit shook his head."), a repeated opener
# and a repeat word ("Then again Kit laughed.") are skipped so the beat's real
# subject is still read. This guard only ever adds an abstention.
_CONTINUATION_SENTENCE_OPENER_ALT = "|".join(sorted(_SENTENCE_OPENING_WORDS))
_CONTINUATION_ACTION_BEAT = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]*){{0,2}}"
    rf"(?:(?P<adverb>{_CONTINUATION_BEAT_ADVERB_PHRASE})[ \t]*,?[ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_BEAT_REPEAT_ALT})[ \t]+)?"
    rf"(?P<subject>{_TAG_WORD})"
    rf"(?=[ \t]+{_TAG_WORD}"
    rf"|,[ \t]*{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}[ \t]*,[ \t]*{_TAG_WORD})")


def _get_continuation_action_beat_subject(tail):
    """The character an action-beat clause after the quotation names, or None."""
    flat = _flatten_continuation_dotted_title(tail)
    match = _CONTINUATION_ACTION_BEAT.match(flat)
    if match is None:
        return None
    first = match.group("subject")
    key = first.casefold()
    if (not first[:1].isupper() or key in _CONTINUATION_TAG_PRONOUNS
            or key in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            or key in _SENTENCE_OPENING_WORDS):
        return None
    if _get_title_key(first) in NAME_TITLE_PREFIXES:
        # "Mrs Bennet crossed her arms." (the period was flattened above).
        rest = flat[match.end():].split()
        return f"{first} {rest[0]}" if rest else None
    return first
