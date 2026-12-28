"""Quote-source evidence evaluation (person, device, sign, or playback)."""

import re
from typing import NamedTuple
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    _CLAUSE_TOKEN_RE,
    _CLAUSE_VERB_STOP_RE,
    _COMMA_ADJUNCT_RE,
    _CONJUNCT_ADVERB,
    _DASH_TAG_INTRODUCER,
    _DEGREE_MODIFIER,
    _DEPICTION_LANDMARK_NP,
    _DEVICE_IDENTITY_INTENSIFIERS,
    _DEVICE_LABEL_NOUN_PAT,
    _DISPLAYED_DETERMINERS,
    _DISTANT_PERSON_RE,
    _DREAM_SETTING_RE,
    _DURATION,
    _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE,
    _ELLIPTIC_ORDINAL_NP,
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
    _NON_SUBJECT_TAG_WORDS,
    _NP_BOUNDARY_WORDS,
    _NUMBER_WORDS,
    _OBSERVER_INACTION_VERB_PAT,
    _OBSERVER_NEG_AUX_PAT,
    _OTHER_PLAYBACK_VERB_PAT,
    _OWN_UTTERANCE_PAT,
    _PERSONAL_PRONOUNS,
    _PLAYBACK_ACTIVE_RE,
    _PLAYBACK_CANCEL_RE,
    _PLAYBACK_MODAL_PAT,
    _PLAYBACK_NEGATION_RE,
    _PLAYBACK_QUOTE_NP,
    _PLAY_VERB_PAT,
    _POLYSEMOUS_NON_LIVE_PREFIXES,
    _POLYSEMOUS_SOURCE_NOUNS,
    _POSTDET_QUANTIFIERS,
    _PREDET_QUANTIFIERS,
    _PRED_ADVERB_PAT,
    _PRINTED_MEDIUM_PHRASE_RE,
    _PRONOUN_ANTECEDENT_RE,
    _QUOTED_NAME_OPERAND,
    _QUOTED_NAME_REFERENCE,
    _QUOTE_CONTENT_NP,
    _REPORTING_VERBS,
    _ROLE_ASSERTION_TIME_RE,
    _ROLE_EVENT_NP,
    _SCENE_BREAK_RE,
    _SENTENCE_END,
    _SENTENCE_SPLIT_RE,
    _SHUTDOWN_MANNER,
    _SIBLING_TAG_ADVERBIAL_TAIL,
    _SIBLING_TAG_INV_SUBJECT_SPLIT,
    _SIBLING_TAG_LEADING_PUNCT,
    _SIBLING_TAG_VERB_FIRST_RE,
    _SIBLING_TAG_VERB_RE,
    _SOURCE_ARGUMENT,
    _SOURCE_PREP_STOPS,
    _SOURCE_TAG_VERBS,
    _STRICT_PLAYBACK_VERB_PAT,
    _SUBJECT_MODAL_RE,
    _SUBJECT_PRONOUNS,
    _TAG_ADVERBIAL_PHRASE,
    _TAG_OBJECT_PRONOUNS,
    _UNRESOLVED_SOURCE_HEADS,
    _UNRESOLVED_SOURCE_MODS,
    _UPCOMING_QUOTE_HEAD,
    _WRITTEN_SOURCE_NOUNS,
)
from roxy_alias_identity import _SIBLING_TAG_INTERJECTION_TAIL
from roxy_speaker_phrases import (
    _clause_negates_upcoming_source,
    _context_labels_noun_as_object,
    _context_links_role_and_name,
    _extract_clause_subject_np,
    _extract_governing_np,
    _extract_mixed_sibling_tag_subject,
    _extract_trailing_np,
    _get_device_owner,
    _get_quantified_subject_words,
    _get_role_report_fronted_clause,
    _has_asserted_cancel_action,
    _has_epistemic_uncertainty,
    _has_explicit_clause_subject,
    _has_named_inanimate_evidence,
    _has_role_identity,
    _has_role_identity_pairs,
    _is_context_attested_human_role,
    _is_dream_framed_delivery,
    _is_evidence_lower_word,
    _is_evidence_upper_initial,
    _is_non_human_role_word,
    _is_only_other_participant,
    _is_pure_listener_vp,
    _is_role_artwork_landmark,
    _is_valid_device_label_words,
    _is_valid_listener_tail,
    _is_valid_np_words,
    _is_valid_proper_name_words,
    _is_valid_tag_post_verb,
    _mask_nested_quote_spans,
    _matches_named_evidence,
    _matches_noun_set,
    _normalize_evidence_text,
    _parse_subject_np,
    _resolve_addressee_presence,
    _resolve_role_referent_evidence,
    _role_modifiers_match,
    _role_phrases_compatible,
    _split_appositive_role_name,
    _split_evidence_clauses,
    _split_evidence_sentences_with_spans,
    _strip_emphatic_reflexive,
    _strip_leading_tag_adverb,
    _strip_possessive,
)

_MEDIATED_HUMAN_RECIPIENTS = frozenset({
    "listener", "reader", "viewer",
})
_POSSESSIVE_PRONOUNS = frozenset({"my", "our", "your", "his", "her", "their"})
_PHYSICAL_BODY_TARGETS = frozenset({
    "chest", "ear", "ears", "eye", "eyes", "face", "faces", "hand", "hands",
})
_PHYSICAL_FIXTURE_TARGETS = frozenset({
    "camera", "lamp", "lens", "light", "sun", "window",
})
_LOCAL_HUMAN_REFLEXIVE_RE = lazy_compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s+(?:himself|herself)\b",
    re.IGNORECASE,
)
_PHYSICAL_VOCAL_VERBS = frozenset({
    "answered", "answers", "begged", "begs", "cried", "cries",
    "exclaimed", "exclaims", "faltered", "falters", "interrupted",
    "interrupts", "murmured", "murmurs", "muttered", "mutters",
    "pleaded", "pleads", "protested", "protests", "rejoined", "rejoins",
    "replied", "replies", "responded", "responds", "retorted", "retorts",
    "shouted", "shouts", "stammered", "stammers", "whispered", "whispers",
})
_HUMAN_VOICE_MANNER_RE = lazy_compile(
    r"(?:\b(?:aloud|out[ \t]+loud)\b|"
    r"\bin[ \t]+(?:(?:a|an|the|his|her|their|my|our|your)[ \t]+)?"
    r"(?:[^\W\d_][\w’'-]*[ \t]+){0,2}(?:voice|whisper|tone|murmur)\b|"
    r"\bunder[ \t]+(?:his|her|their|my|our|your)[ \t]+breath\b)",
    re.IGNORECASE,
)
_PRINTED_REPORTING_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|"
    r"read|reads|stated|states|warned|warns|announced|announces|"
    r"noted|notes|proclaimed|proclaims)"
)
_PRINTED_CLAUSE_VERB_RE = lazy_compile(
    rf"\b(?P<verb>{_PRINTED_REPORTING_VERBS}|held|holds|showed|shows|bore|bears)\b",
    re.IGNORECASE,
)
_PRINTED_NON_ACTION_VERB_RE = lazy_compile(rf"^{_PRINTED_REPORTING_VERBS}$", re.IGNORECASE)
_DEVICE_LOCATION_MODIFIERS = frozenset({
    "booth", "ceiling", "corner", "corridor", "desk", "door", "hallway",
    "mounted", "overhead", "portable", "wall",
})
_UPCOMING_QUOTE_HEAD_RE = lazy_compile(rf"\b{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_ORIGIN_VERB_CLAUSE_PAT = (
    rf"{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    rf"(?:comes?|came|come|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}coming|"
    r"issues?|issued|originates?|originated|"
    rf"plays?|played|play|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}playing|"
    rf"replays?|replayed|replay|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}replaying|"
    rf"streams?|streamed|stream|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}streaming|"
    rf"broadcasts?|broadcast|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}broadcasting|"
    rf"sounds?|sounded|sound|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}sounding|"
    r"emerges?|emerged|emerge|arrives?|arrived|arrive)"
    r"\s+(?:from|over|through)\s+(?P<source>.+)$"
)
_MEDIA_ORIGIN_RE = lazy_compile(
    rf"(?:\b{_QUOTE_CONTENT_NP}|^(?:the|this)\s+{_UPCOMING_QUOTE_HEAD}(?=\s+comes?\s+from\b))"
    rf"\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_ELLIPTIC_MEDIA_ORIGIN_RE = lazy_compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_MEDIA_SURFACE_RE = lazy_compile(
    rf"\b{_QUOTE_CONTENT_NP}\s+{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    r"(?:appears?|appeared|appear|flashes?|flashed|flash|scrolls?|scrolled|scroll|"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be)\s+{_PRED_ADVERB_PAT}(?:shown|displayed|projected|printed|written))"
    r"\s+(?:on|from|by|over|through|across|in)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_STRICT_PLAYBACK_PARTICIPLE_PAT = (
    r"(?:played(?:\s+back)?|replayed|broadcast|transmitted|relayed|"
    r"emitted|output|projected|displayed|flashed|scrolled|printed|looped)"
)
_PASSIVE_AUX_PAT = (
    rf"(?:(?:will|shall|would|can|could|may|might|must)\s+{_PRED_ADVERB_PAT}be|"
    rf"(?:is|was|are|were)(?:\s+{_PRED_ADVERB_PAT}being)?|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to\s+{_PRED_ADVERB_PAT}be|"
    r"gets?|got)"
)
_DELIVERY_PASSIVE_PARTICIPLE_PAT = (
    r"(?:delivered|announced|presented|shown|read(?:\s+(?:out|aloud))?|"
    r"spoken|asked|posed|issued|heard|voiced|uttered|"
    rf"{_STRICT_PLAYBACK_PARTICIPLE_PAT})"
)
_DELIVERY_PASSIVE_SOURCE_RE = lazy_compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE = lazy_compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
# `.+` after `\s+`: it starts at the first word of the line, not at each space of a
# long run. A run at the end of the text leaves its last space (#3807).
_REST_OF_LINE = r"(?:\S.*|.)"
# A line has one place where `before` can start, and a run of spaces has one place where
# `before` can end. The text never starts with a space: the caller strips it (#3807).
_RELATIVE_SOURCE_CLAUSE_RE = lazy_compile(
    r"(?m:^)(?P<before>.+?)(?:,\s*|(?<!\s)\s+)"
    r"(?P<prep>from|by|over|through|on|in)\s+(?P<rel>which|whom)\s+"
    rf"(?P<body>{_REST_OF_LINE})$",
    re.IGNORECASE,
)
_RELATIVE_SOURCE_BODY_RE = lazy_compile(
    rf"^(?:{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}{_DELIVERY_PASSIVE_PARTICIPLE_PAT}|"
    r"(?:(?:will|shall|would|can|could|may|might|is\s+about\s+to|is\s+going\s+to)\s+)?"
    r"(?:comes?|came|come|(?:is|was|are|were)\s+coming|"
    r"plays?|played|play|(?:is|was|are|were)\s+playing|"
    r"replays?|replayed|replay|streams?|streamed|stream|"
    r"broadcasts?|broadcast|sounds?|sounded|sound|"
    r"issues?|issued|originates?|originated|appears?|appeared|appear|"
    r"flashes?|flashed|scrolls?|scrolled))"
    rf"|(?:we|you|they|he|she|i|everyone|everybody|the\s+{_EVIDENCE_WORD_PAT})\s+"
    r"(?:(?:will|shall|can|could|may|might)\s+)?(?:hear|hears|heard|listen\s+to|read|reads|see|sees)\s+"
    rf"{_PLAYBACK_QUOTE_NP})\b",
    re.IGNORECASE,
)
_RELATIVE_SUBJECT_PREFIX_RE = lazy_compile(
    r"^(?P<before>.+?)(?:,\s*|\s+)(?P<rel>which|who|that)(?P<after_rel>.*)$",
    re.IGNORECASE,
)
_PLAYBACK_PASSIVE_RE = lazy_compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be|is\s+{_PRED_ADVERB_PAT}being|was\s+{_PRED_ADVERB_PAT}being|gets|got)\s+"
    rf"{_PRED_ADVERB_PAT}{_STRICT_PLAYBACK_PARTICIPLE_PAT}\b",
    re.IGNORECASE,
)
_PLAYBACK_RELATIVE_RE = lazy_compile(
    r"\b(?:wait(?:s|ed|ing)?\s+for|listen(?:s|ed|ing)?\s+to|hears?|heard|hearing|"
    r"expect(?:s|ed|ing)?|await(?:s|ed|ing)?|watch(?:es|ed|ing)?|read(?:s|ing)?)\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+(?:(?:that|which)\s+)?"
    rf"(?:(?P<actor>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_MODAL_PAT}\b{_STRICT_PLAYBACK_VERB_PAT}\b"
    rf"|{_STRICT_PLAYBACK_PARTICIPLE_PAT}\s+(?:by|from|on|over|through)\b)",
    re.IGNORECASE,
)
_ELLIPTIC_PLAYBACK_ACTIVE_RE = lazy_compile(
    rf"(?P<verb_phrase>{_PLAYBACK_MODAL_PAT}\b"
    rf"(?:{_PLAY_VERB_PAT}\s+back|(?P<play>{_PLAY_VERB_PAT})|{_OTHER_PLAYBACK_VERB_PAT}))\s+"
    rf"(?:{_ELLIPTIC_ORDINAL_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_ELLIPTIC_ORDINAL_NP})"
    rf"(?(play)(?:(?:\s+{_LY_MODIFIER})*\s+back(?:\s+{_LY_MODIFIER})*)?)"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|and\s+also)\b)",
    re.IGNORECASE,
)
_PICTURED_QUOTE = lazy_compile(
    r"(?:\bit|\b(?:the|this|that|a|an)\s+(?:comic|cartoon|panel|poster|picture|"
    r"portrait|drawing|painting|illustration|mural|strip|page|board|sign|screen|"
    r"display|card))\s+"
    rf"(?:depicts?|portrays?|illustrates?|shows?)\s+{_SOURCE_ARGUMENT}\s+with\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+in\s+(?:a|the)\s+"
    r"(?:(?:speech|word|dialogue)\s+)?(?:bubble|balloon|caption)\b",
    re.IGNORECASE,
)
_HEARER_FOR_ADJUNCT_RE = lazy_compile(
    rf"(?:,|(?<!\s))\s+for\s+{_SOURCE_ARGUMENT}\s+to\s+(?:hear|listen(?:\s+to)?|read|see|watch)$",
    re.IGNORECASE,
)
_LISTENER_CLAUSE_SPLIT_RE = lazy_compile(
    r",?\s*\b(?:while|whereas|although|though|even\s+though|but|yet|however)\b\s*"
    r"|,\s*\b(?:and|as|so)\b\s*",
    re.IGNORECASE,
)
_PURE_LISTENER_ACTION_RE = lazy_compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"(?:{_LISTENER_DIRECT_VP_PAT}|{_LISTENER_POSTURE_VP_PAT})",
    re.IGNORECASE,
)
_OBSERVER_NEGATED_INACTION_RE = lazy_compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"{_OBSERVER_NEG_AUX_PAT}\s+"
    rf"(?:(?:{_LY_MODIFIER}|even|so\s+much\s+as)\s+)?"
    rf"{_OBSERVER_INACTION_VERB_PAT}\b",
    re.IGNORECASE,
)


def _classify_role_tokens(role_toks, full_context, *, det=None):
    """Classify a lowercase role phrase as `'media'`, `'live'`, or `'unresolved'`."""
    if not role_toks:
        return "unresolved"
    head = role_toks[-1]
    head_cf = head.casefold()
    mods = tuple(t.casefold() for t in role_toks[:-1])
    if any(_matches_noun_set(tok, _NON_LIVE_MODIFIERS) for tok in role_toks):
        return "media"
    if (_matches_noun_set(head, _MEDIA_DEVICE_ANCHORS)
            or _matches_noun_set(head, _DEPICTION_OBJECT_NOUNS)
            or _context_labels_noun_as_object(full_context, head_cf)):
        return "media"
    if head_cf in _UNRESOLVED_SOURCE_HEADS or any(m in _UNRESOLVED_SOURCE_MODS for m in mods):
        return "unresolved"
    if _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS):
        return "live"
    if _matches_noun_set(head_cf, _POLYSEMOUS_SOURCE_NOUNS):
        if (any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES)
                or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS)
                or _matches_noun_set(m, _DEPICTION_OBJECT_NOUNS)
                or _context_labels_noun_as_object(full_context, m) for m in mods)
                or (head_cf == "speaker" and any(m in _DEVICE_LOCATION_MODIFIERS for m in mods))):
            return "media"
        words = ([det] if det else ["the"]) + list(role_toks)
        if _classify_speaker_subject(words, full_context, allow_capitalized_det=True, is_trailing=False) == "human_role_np":
            return "live"
        return "unresolved"
    if _is_context_attested_human_role(head, full_context):
        return "live"
    return "unresolved"


def _is_inanimate_governing_np(np_info, context):
    """True when the governing NP names an inanimate/media source, not a live person."""
    if not np_info or not np_info["tokens"]:
        return False
    toks = _strip_emphatic_reflexive(np_info["tokens"])
    if np_info.get("quoted_name") and _has_named_inanimate_evidence(context, toks):
        return True
    role_toks, _name_toks = _split_appositive_role_name(toks)
    if role_toks is not None:
        role_kind = _classify_role_tokens(role_toks, context, det=np_info.get("det"))
        return role_kind == "media"
    if len(toks) >= 2 and _is_evidence_upper_initial(toks[-1]):
        name_start = len(toks) - 1
        while name_start > 1 and _is_evidence_upper_initial(toks[name_start - 1]):
            if (_matches_noun_set(toks[name_start - 1], _MEDIA_DEVICE_ANCHORS)
                    or _matches_noun_set(toks[name_start - 1], _DEPICTION_OBJECT_NOUNS)
                    or _matches_noun_set(toks[name_start - 1], _HUMAN_ROLE_NOUNS)):
                break
            name_start -= 1
        prefix_toks = toks[:name_start]
        if prefix_toks and _classify_role_tokens(prefix_toks, context, det=np_info.get("det")) == "media":
            return True
    for tok in toks[:-1]:
        owner = _strip_possessive(tok)
        if owner is not None:
            owner_cf = owner.casefold()
            if (_matches_noun_set(owner_cf, _MEDIA_DEVICE_ANCHORS)
                    or _context_labels_noun_as_object(context, owner_cf)):
                return True
            if _matches_noun_set(owner_cf, _HUMAN_ROLE_NOUNS):
                return False
    head_cf = toks[-1].casefold()
    mods = tuple(t.casefold() for t in toks[:-1])
    if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS) for m in mods):
        return True
    if _matches_noun_set(head_cf, _HUMAN_ROLE_NOUNS):
        return False
    if head_cf in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they", "someone", "somebody"}):
        return False
    if _matches_noun_set(head_cf, _MEDIA_DEVICE_ANCHORS) or _matches_noun_set(head_cf, _DEPICTION_OBJECT_NOUNS):
        return True
    if _matches_noun_set(head_cf, _POLYSEMOUS_SOURCE_NOUNS):
        if (any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES) for m in mods)
                or (head_cf == "speaker" and any(m in _DEVICE_LOCATION_MODIFIERS for m in mods))
                or _context_labels_noun_as_object(context, head_cf)):
            return True
        return False
    if _context_labels_noun_as_object(context, head_cf):
        return True
    if _is_valid_proper_name_words(list(toks)):
        return _resolve_named_term_evidence(context, toks) == "inanimate"
    if _is_valid_device_label_words(list(toks)) and _has_named_inanimate_evidence(context, toks):
        return True
    return False


def _is_observer_negated_inaction_clause(cleaned, full_context=""):
    """True when a single negated clause expresses only passive human observer inaction."""
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    if _is_inanimate_clause_subject(cleaned, full_context):
        return False
    match = _OBSERVER_NEGATED_INACTION_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_single_pure_listener_clause(clause, full_context=""):
    """True when a single clause expresses only listening/waiting/attention."""
    cleaned = clause.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 140:
        return False
    if _is_observer_negated_inaction_clause(cleaned, full_context):
        return True
    if _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned) or _LISTENER_NEGATION_RE.search(cleaned):
        return False
    match = _PURE_LISTENER_ACTION_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_pure_listener_clause(clause, full_context=""):
    """True when `clause` (single or coordinated) expresses only listening/waiting/attention."""
    cleaned = clause.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 260:
        return False
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    fronted = _FRONTED_SUBORDINATE_RE.match(cleaned)
    if fronted:
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        if conj_cf not in {"while", "as", "whereas", "although", "though", "even though"}:
            return False
        return (_is_pure_listener_clause(fronted.group("sub_body"), full_context)
                and _is_pure_listener_clause(fronted.group("main"), full_context))
    parts = [p.strip() for p in _LISTENER_CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) >= 2:
        if not _is_pure_listener_clause(parts[0], full_context):
            return False
        return all(_is_pure_listener_clause(p, full_context) or _is_pure_listener_vp(p) for p in parts[1:])
    if _is_single_pure_listener_clause(cleaned, full_context):
        return True
    for sep in re.finditer(r"\s+and\s+", cleaned, re.IGNORECASE):
        left = cleaned[:sep.start()].strip()
        right = cleaned[sep.end():].strip()
        if (_is_single_pure_listener_clause(left, full_context)
                and (_is_pure_listener_clause(right, full_context) or _is_pure_listener_vp(right))):
            return True
    return False
_FACTUAL_SUBORDINATE_CONJS = frozenset({
    "although", "though", "even though", "while", "whereas",
    "because", "since", "when", "as",
})
_SUBJECT_NEGATION_RE = lazy_compile(
    r"\b(?:not|never|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)
_SHUTDOWN_VERB = r"(?:silence[sd]?|mute[sd]?|unplug(?:s|ged)?|disconnect(?:s|ed)?|stop(?:s|ped)?)"
_POWER_VERB = r"(?:switch(?:es|ed)?|turn(?:s|ed)?|shut[s]?|power(?:s|ed)?)"
# Long runs of spaces in the patterns below (#3926). `.+?` before a gap can stop at each
# space of a run, but the first one settles what follows the run. After `\s+`, an operand
# starts at the first word: only a run with no word after it leaves a space for the operand.
# Use these patterns with `fullmatch` only: a search can start inside a run and then finds less.
_TO_GAP = r"(?:(?<!\s)|(?<=\A.))"
_WORDS_TO_GAP = r"(?:\S.*?(?<!\s)|[^\S\n](?=\n*\s\S))"
_SHUTDOWN_PASSIVE = lazy_compile(
    rf"(?P<target>.+?)(?:{_TO_GAP}\s+(?:is|was|got|(?:has|had)\s+{_SHUTDOWN_MANNER}been)\s*|['’]s\s+(?:{_SHUTDOWN_MANNER}been\s*)?)"
    rf"{_SHUTDOWN_MANNER}(?:silenced|muted|unplugged|disconnected|stopped|(?:switched|turned|shut|powered)\s+off)", re.I,
)
_SHUTDOWN_ACTIVE = lazy_compile(
    rf"(?P<actor>.+?){_TO_GAP}\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:{_SHUTDOWN_VERB}\s+(?P<object>{_REST_OF_LINE})"
    rf"|{_POWER_VERB}\s+(?:off\s+(?P<after>{_REST_OF_LINE})|(?P<before>\S.*|[^\S\n](?=\n*\s\S))(?:\n\s*|\s)off))", re.I,
)
_DEVICE_STOPPED = lazy_compile(
    rf"(?P<target>.+?){_TO_GAP}\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:stopped|stops)(?:\s+playing)?", re.I,
)
_SPEAKING_STEP = lazy_compile(rf"(?P<actor>.+?){_TO_GAP}\s+(?:stepped|steps?)\s+forward\s+to\s+speak", re.I)
# A room modifier can distinguish devices with the same head noun.
_DEVICE_ROOMS = frozenset({"attic", "cellar", "corridor", "foyer", "gallery", "kitchen", "library", "lobby"})
_DEVICE_PLACE = rf"{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}}"
_DEVICE_IN_PLACE = lazy_compile(rf"(?P<device>.+?){_TO_GAP}\s+in\s+the\s+(?P<place>{_DEVICE_PLACE})", re.I)
# Prefer the shortest complete origin before the directional phrase.
# "back into" starts the direction, whereas "back room into" finishes the room.
_DEVICE_ORIGIN = _DEVICE_PLACE + "?"
_DEVICE_TRANSPORT = r"(?:moved|carried|wheeled|rolled|transported|transferred|relocated|brought)"
_DEVICE_MOVE = lazy_compile(
    rf"(?:(?P<subject>.+?){_TO_GAP}\s+(?:is|was|has\s+been|had\s+been)\s+(?:{_DEVICE_TRANSPORT}|taken)|"
    rf"(?P<agent>.+?){_TO_GAP}\s+(?:{_DEVICE_TRANSPORT}|moves?|carr(?:y|ies)|wheels?|rolls?|transports?|"
    rf"transfers?|relocates?|brings?|takes?|took)\s+(?P<object>{_WORDS_TO_GAP}))"
    rf"\s+(?:from\s+the\s+(?P<origin>{_DEVICE_ORIGIN})\s+)?(?:back\s+)?(?:into|to)\s+the\s+(?P<place>{_DEVICE_PLACE})",
    re.I,
)
# The same device starting again restores its binding after a shutdown.
_RESTART_AUXILIARY = (
    r"(?:(?P<modal>may|might|could|would|will|can|should)\s+"
    r"(?:(?P<modal_negative>not|never)\s+)?(?:(?P<perfect>have)\s+)?|"
    r"(?P<negative>never|(?:did|does|has|had)\s+not|(?:did|does|has|had|could|would|should)n['’]t|"
    r"cannot|can['’]t|won['’]t)\s+(?:have\s+)?|(?P<asserted_aux>does|did|has|had)\s+)?"
)
_DEVICE_RESUMED = lazy_compile(
    rf"(?P<target>.+?){_TO_GAP}\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}"
    r"(?:(?:resume[sd]?|start(?:s|ed)?|began|begins?|begun)\s+"
    r"(?:(?:playing|to\s+play)(?:\s+again)?|again)|(?:came|comes?)\s+back\s+on|"
    r"(?:was|is|(?P<nonfinite>be|been))\s+(?:(?P<passive_negative>not|never)\s+)?"
    r"(?:unmuted|restarted|brought\s+back\s+online(?:\s+when\s+it\s+was\s+(?:switched|turned)\s+back\s+on)?|"
    r"(?:switched|turned)\s+on\s+again|switched\s+back\s+on|turned\s+back\s+on))", re.I,
)
_DEVICE_RESTART_ACTIVE = lazy_compile(
    rf"(?P<actor>.+?){_TO_GAP}\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}(?:(?:unmute[sd]?|restart(?:ed|s)?)\s+(?P<object>{_REST_OF_LINE})"
    rf"|(?:switch(?:ed|es)?|turn(?:ed|s)?)\s+(?:(?P<before>{_WORDS_TO_GAP})\s+back\s+on|back\s+on\s+(?P<after>{_REST_OF_LINE})))", re.I,
)
# A stated intention to speak is only prospective. Its actor can still
# withdraw it: silence, a negated speech act or a change of mind.
_SPEECH_WITHDRAWAL_RE = lazy_compile(
    r"\b(?:(?:decided|decides|chose|chooses|resolved|preferred|opted|elected)\s+(?:to\s+)?)?(?:"
    r"(?:stay(?:ed|s)?|remain(?:ed|s)?|kept|keeps?|fell|falls?|went|goes|sat|sits?|stood|stands?|was|is)\s+"
    r"(?:silent|quiet|mute|wordless|speechless)|"
    r"(?:chose|chooses|preferred|prefers)\s+silence|(?:said|says|asked|asks)\s+nothing|"
    r"(?:held|holds?)\s+(?:her|his|their)\s+tongue|"
    r"(?:changed|changes)\s+(?:her|his|their)\s+mind|(?:thought|thinks)\s+better\s+of\s+it|"
    r"withdrew|withdraws|stepped\s+back|steps\s+back|sat\s+(?:back\s+)?down|"
    r"(?:did\s+not|didn['’]t|does\s+not|doesn['’]t|never|would\s+not|wouldn['’]t)\s+(?:speak|ask|say|talk|pose)|"
    r"not\s+to\s+(?:speak|ask)|against\s+(?:speaking|asking|it)"
    r")\b", re.I,
)
# Restart wording the transition parser could not attach to a device.
_RESTART_WORDING_RE = lazy_compile(
    r"\b(?:resum(?:ed|es)|restart(?:ed|s)|unmut(?:ed|es)|(?:came|comes)\s+back\s+on|"
    r"(?:switched|switches|turned|turns|put|puts)\s+(?:[\w'’-]+\s+){0,3}back\s+on\b|"
    r"(?:started|starts|began|begins)\s+(?:playing|again|to\s+play))", re.I,
)
_RESUMED_PERSONAL_ACTIVITY_RE = lazy_compile(
    r"(?P<actor>.+?) (?:resumed|resumes) (?:his|her|their) (?:shift|work|duties|rounds|break|meal|knitting|sewing)", re.I,
)
# A fronted time adverbial does not change the clause's subject.
_FRONTED_TIME_RE = lazy_compile(
    r"^(?:(?:a|one)\s+(?:moment|second|minute|while)\s+later|moments?\s+later|seconds?\s+later|"
    r"later|then|soon|afterwards?|suddenly|finally|again|at\s+once|immediately|eventually)\s*,?\s+", re.I,
)
_WITHDRAWAL_SUBJECT_SPLIT_RE = lazy_compile(r"[,;]|\b(?:and|but|then|yet|so|however)\b", re.I)
_HANDOFF_VERB_RE = lazy_compile(r"\b(?:(?:takes?|took|taking|taken)\s+over|interrupt(?:s|ed|ing)?)\b", re.I)
# A named object or predecessor belongs to the handoff only when the following
# delivery identifies the utterance, e.g. "interrupted the host to ask the next question".
_HANDOFF_BEFORE_DELIVERY_RE = lazy_compile(
    rf"(?:(?:(?:did|does|do)\s+)?{_SHUTDOWN_MANNER}(?:(?:takes?|took)\s+over|interrupt(?:s|ed)?)|"
    rf"(?:has|have|had)\s+{_SHUTDOWN_MANNER}(?:taken\s+over|interrupted))"
    rf"(?:\s+(?:from\s+)?{_SOURCE_ARGUMENT})?", re.I,
)
_COMPLETED_DELIVERY_LEAD_RE = lazy_compile(
    rf"(?:(?:has|have|had)\s+)?{_SHUTDOWN_MANNER}(?:managed|manages?|proceeded|proceeds?|went on|goes on)", re.I,
)


_LOCAL_NEG_IN_CLAUSE_RE = lazy_compile(
    r"\b(?:not|never|without|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"avoids?|avoided|avoiding|refrains?\s+from|refrained\s+from|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)


def _clause_cancels_playback(clause, *, allow_elliptic=False):
    """True when `clause` cancels or negates device playback without being negated itself."""
    # A denied human delivery leaves its competing playback source intact.
    handoff = _HANDOFF_VERB_RE.search(clause)
    if handoff or _PLAYBACK_NEGATION_RE.search(clause):
        delivery = _INANIMATE_DELIVERY_ACTIVE_RE.search(clause) or (
            allow_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.search(clause))
        if delivery:
            lead = clause[:delivery.start()]
            if ((handoff and handoff.end() <= delivery.start())
                    or (_PLAYBACK_NEGATION_RE.search(lead) and not _is_inanimate_clause_subject(lead, clause))):
                return False
    return (_clause_negates_upcoming_source(clause, allow_elliptic=allow_elliptic)
            or _has_asserted_cancel_action(clause))


def _get_playback_transition(clause, context):
    """Read a complete asserted predicate, keeping its actor or affected device."""
    kind = "shutdown"
    clause = _FRONTED_TIME_RE.sub("", clause)
    move = _DEVICE_MOVE.fullmatch(clause) if re.search(r"\b(?:into|to)\s+the\b", clause, re.I) else None
    if move:
        agent = move["agent"]
        if agent and not (_is_positive_mixed_sibling_speaker(
                agent.split(), context, is_physical_vocal_verb=False, has_human_voice_manner=False)
                or agent.casefold().removeprefix("the ") in _HUMAN_AGENT_SUBJECT_WORDS):
            return None
        return _get_device_event_target("moved", move["object"] or move["subject"], clause, context,
                                        origin=" ".join(move["origin"].casefold().split()) if move["origin"] else None,
                                        destination=" ".join(move["place"].casefold().split()))
    stopped_device = _SHUTDOWN_PASSIVE.fullmatch(clause) or _DEVICE_STOPPED.fullmatch(clause)
    resumed_device = _DEVICE_RESUMED.fullmatch(clause)
    if resumed_device and resumed_device["nonfinite"] and not (
            resumed_device["modal"] or resumed_device["negative"] or resumed_device["asserted_aux"] in {"has", "had"}):
        return None
    if stopped_device or resumed_device:
        target = (stopped_device or resumed_device)["target"]
        kind = "shutdown" if stopped_device else "resumed"
    else:
        step = _SPEAKING_STEP.fullmatch(clause)
        restart = _DEVICE_RESTART_ACTIVE.fullmatch(clause)
        action = step or restart or _SHUTDOWN_ACTIVE.fullmatch(clause)
        if not action:
            return None
        actor = action["actor"]
        if not _is_positive_mixed_sibling_speaker(
                actor.split(), context, is_physical_vocal_verb=False, has_human_voice_manner=False):
            return None
        if step:
            return {"kind": "live", "np": _extract_governing_np(actor, context), "prospective": True}
        kind = "resumed" if restart else "shutdown"
        target = action["object"] or action["before"] or action["after"]
    scope = {}
    if kind == "resumed":
        predicate = resumed_device or restart
        if predicate["modal"] and predicate["perfect"]:
            scope["possible_completion"] = True
        elif (predicate["negative"] or predicate["modal_negative"]
              or (resumed_device and resumed_device["passive_negative"])):
            scope["denied"] = True
        elif predicate["modal"]:
            scope["prospective_restart"] = True
    return _get_device_event_target(kind, target, clause, context, **scope)


def _get_device_event_target(kind, target, clause, context, **details):
    located = _DEVICE_IN_PLACE.fullmatch(target)
    if located:
        target = located["device"]
        details["location"] = " ".join(located["place"].casefold().split())
    if target.casefold() in {"it", "playback", "the playback", "the recording"}:
        return {"kind": kind, "np": None, "clause": clause, **details}
    np = _extract_governing_np(target, context)
    if not np or not (_is_inanimate_governing_np(np, context) or
                      (details.get("denied") and np["tokens"][-1].casefold() in _POLYSEMOUS_SOURCE_NOUNS)):
        return None
    words = ([np["det"]] if np["det"] else []) + list(np["tokens"])
    if (words[0].casefold() == "another"
            or (np["det"] in {"a", "an"} and np["tokens"][0].casefold() in _DISTINCT_DEVICE_WORDS)):
        return {"kind": kind, "np": np, "distinct": True, **details}
    definite = np["det"] in {"the", "this", "that"} or _strip_possessive(words[0])
    if not definite and not (kind == "resumed" and np["det"] in {"a", "an"}):
        return None
    if target.casefold().split() != [word.casefold() for word in words]:
        return None
    return {"kind": kind, "np": np, "clause": clause, **details}


def _is_same_playback_device(source, target, context):
    source_words = tuple(w.casefold() for w in source["tokens"])
    target_words = tuple(w.casefold() for w in target["tokens"])
    head = source_words[-1]
    if target_words[-1] != head:
        return False
    # A shortened definite description can refer back to the hall console,
    # provided there is only one compatible console in the asserted context.
    if head not in _MEDIA_DEVICE_ANCHORS:
        return source_words == target_words
    owners = []
    for mention in re.finditer(rf"(?<![\w-]){re.escape(head)}(?![\w-])", context, re.I):
        owner = _get_device_owner(context, mention.start(), head, 0, owners, (None, True))
        if owner not in owners:
            owners.append(owner)
    sources = [owner for owner in owners if not source_words[:-1] or owner[1] == source_words[:-1]]
    targets = [owner for owner in owners if not target_words[:-1] or owner[1] == target_words[:-1]]
    return len(sources) == 1 and sources == targets


def _split_device_room(modifiers, *places):
    """Separate a known location suffix from stable device descriptors."""
    for place in sorted((place for place in places if place), key=len, reverse=True):
        words = tuple(place.split())
        if modifiers[-len(words):] == words:
            return modifiers[:-len(words)], place
    if modifiers and modifiers[-1] in _DEVICE_ROOMS:
        return modifiers[:-1], modifiers[-1]
    return modifiers, None


# "A second radio" makes the device already bound to the utterance the first.
_DEVICE_ORDINALS = frozenset({"first", "second", "third"})


def _get_device_description(np, *places):
    """Return the stable descriptors, named room and ordinal of a device noun phrase."""
    words = tuple(w.casefold() for w in np["tokens"][:-1] if w.casefold() not in _DEVICE_IDENTITY_INTENSIFIERS)
    ordinal = words[0] if words and words[0] in _DEVICE_ORDINALS else None
    mods, room = _split_device_room(words[1:] if ordinal else words, *places)
    return mods, room, ordinal


def _get_descriptor_match(src_mods, dst_mods, rivals):
    """Decide by stable descriptors alone: True for the bound device, False for another, None if open."""
    if not dst_mods or not src_mods:
        return None
    if dst_mods != src_mods:
        return False
    return None if any(not mods or mods == dst_mods for _, mods, _ in rivals) else True


class _DeviceReferent(NamedTuple):
    bound: bool | None
    rivals: tuple[int, ...] = ()  # Indices in other_devices, stable across moves.


def _get_device_referent(previous, event, context, adjacent):
    """Resolve a reference against the bound source and each known rival."""
    source = previous["np"]
    src = tuple(word.casefold() for word in source["tokens"])
    move_origin = event.get("origin")
    room = event.get("location") or move_origin
    origin = previous.get("origin")
    src_mods, source_modifier = _split_device_room(src[:-1], origin, room)
    src_room = None if previous.get("unlocated") else previous.get("location") or source_modifier
    rivals = previous.get("other_devices", ())
    target = event["np"]
    if target is None or event.get("demonstrative"):
        candidates = adjacent.rivals if adjacent.bound is not None or adjacent.rivals else range(len(rivals))
        located = tuple(i for i in candidates if not room or rivals[i][0] in {None, room})
        if (adjacent.bound and room and src_room and room != src_room) or (
                adjacent.bound is False and adjacent.rivals and not located):
            return _DeviceReferent(None, adjacent.rivals)
        return _DeviceReferent(adjacent.bound, located)
    if event.get("distinct"):
        return _DeviceReferent(False)
    dst = tuple(word.casefold() for word in target["tokens"])
    generic = dst[-1] in {"device", "unit"} and not set(dst[:-1]) - _DEVICE_IDENTITY_INTENSIFIERS
    if src[-1] != dst[-1] and not (generic and adjacent.bound):
        return _DeviceReferent(None if generic and event["kind"] != "moved" else False)

    mods, named_room, ordinal = _get_device_description(target, src_room, origin, room, *(r[0] for r in rivals))
    identities = tuple(i for i, (_, known, rank) in enumerate(rivals)
                       if (not ordinal or ordinal == rank) and (not mods or not known or mods == known))
    if (room and named_room and named_room != room) or (move_origin and move_origin != room):
        return _DeviceReferent(None, identities)
    room = room or named_room
    candidates = tuple(i for i in identities if not room or rivals[i][0] in {None, room})
    designated = any(rank for _, _, rank in rivals)
    bound_identity = (not ordinal or (ordinal == "first" and designated)) and (not mods or mods == src_mods)
    if (ordinal or mods) and rivals:
        # Keep an explicit contradiction unresolved, including for a restart.
        if room and (bound_identity or identities) and not candidates and not (
                bound_identity and src_room in {None, room}):
            return _DeviceReferent(None, identities)
        if ordinal and mods and not (bound_identity or identities):
            return _DeviceReferent(None)
    if ordinal:
        if identities:
            return _DeviceReferent(False, candidates)
        return _DeviceReferent(True if bound_identity and ordinal == "first" else None)
    if room and previous.get("unlocated"):
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if room:
        shared = any(place == room for place, *_ in rivals)
        if src_room and room != src_room:
            if event["kind"] == "mention" and room not in {origin, source_modifier} and not shared:
                return _DeviceReferent(None, candidates)
            if previous.get("location") or room in _DEVICE_ROOMS or shared:
                return _DeviceReferent(False, candidates)
            return _DeviceReferent(None, candidates)
        if not src_room and not (adjacent.bound and (generic or "same" in dst[:-1])):
            return _DeviceReferent(None, candidates)
        if mods and mods != src_mods:
            return _DeviceReferent(False, candidates)
        if candidates or target["det"] in {"a", "an"}:
            return _DeviceReferent(None, candidates)
        return _DeviceReferent(True)
    if target["det"] in {"a", "an"}:
        return _DeviceReferent(None, candidates)
    if not mods:
        if adjacent.bound:
            return _DeviceReferent(True)
        if rivals:
            return _DeviceReferent(None, candidates)
    elif src_mods and (rivals or source_modifier):
        # A stable descriptor survives a change of subject. If a rival
        # shares it, the shortened reference alone cannot select either one.
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if _strip_possessive(src[0]) and _strip_possessive(dst[0]):
        return _DeviceReferent(src == dst, candidates)
    return _DeviceReferent(_is_same_playback_device(source, target, context), candidates)


_PLAYBACK_TRANSITIONS = frozenset({"shutdown", "resumed", "moved"})


def _apply_playback_transition(previous, event, context, *, referent=None):
    """Apply a move or playback change to the device already bound to the utterance."""
    kind = event["kind"]
    if kind not in _PLAYBACK_TRANSITIONS or not previous:
        return event
    if (event.get("denied") or event.get("prospective_restart")
            or previous["kind"] not in {"media", "cancelled"} or not previous.get("np")):
        return previous
    if ((kind == "shutdown" and previous["kind"] == "cancelled" and not previous.get("possible_completion"))
            or (kind == "resumed" and previous["kind"] == "media")):
        return previous
    if referent is None:
        referent = _get_device_referent(previous, event, context, _DeviceReferent(True))
    if kind == "moved" and referent.bound is not True:
        return _get_moved_rival_state(previous, event, referent)
    if event.get("possible_completion") and referent.bound is not False:
        return dict(previous, possible_completion=True)
    if referent.bound:
        if kind == "moved":
            moved = {key: value for key, value in previous.items() if key != "unlocated"}
            return dict(moved, location=event["destination"],
                        origin=previous.get("origin", previous.get("location") or event.get("origin") or event.get("location")))
        return dict(previous, kind="cancelled" if kind == "shutdown" else "media", possible_completion=False)
    if referent.bound is None and kind == "resumed":
        return {"kind": "unresolved"}
    return previous


def _get_moved_rival_state(previous, event, referent):
    """Keep known rivals at stable indices even when their rooms become uncertain."""
    rivals = list(previous.get("other_devices", ()))
    target = event["np"]
    if target and target["tokens"][-1].casefold() != previous["np"]["tokens"][-1].casefold():
        return previous
    if target and referent.bound is False and not referent.rivals:
        if event.get("distinct"):
            words = tuple(word.casefold() for word in target["tokens"][:-1])
            mods = tuple(word for word in words if word not in _DISTINCT_DEVICE_WORDS)
            rank = "second" if "second" in words else None
        else:
            mods, _, rank = _get_device_description(target, event.get("location"), event.get("origin"))
        rivals.append((event["destination"], mods, rank))
    else:
        destination = event["destination"] if referent.bound is False and len(referent.rivals) == 1 else None
        for index in referent.rivals:
            _, mods, rank = rivals[index]
            rivals[index] = (destination, mods, rank)
    state = dict(previous, other_devices=tuple(rivals))
    if referent.bound is None:
        state.update(location=None, unlocated=True)
    return state


def _is_speech_withdrawn(text, actor_np, context):
    """True when `text` asserts that this prospective speaker, or possibly them, stays silent."""
    for match in _SPEECH_WITHDRAWAL_RE.finditer(text):
        local = _WITHDRAWAL_SUBJECT_SPLIT_RE.split(text[:match.start()])[-1]
        if _LOCAL_NEG_IN_CLAUSE_RE.search(local):
            continue
        words = [w for w in local.split() if not re.fullmatch(
            rf"{_CONJUNCT_ADVERB}|[a-z]+ly|instead|finally|eventually|ultimately", w, re.I)]
        subject = _extract_clause_subject_np(" ".join(words), context) if words else None
        # Only a different, explicitly named subject keeps the intention open.
        if (not subject or not subject["tokens"]
                or subject["tokens"][-1].casefold() in _SUBJECT_PRONOUNS
                or _quote_source_matches_tag(actor_np, words, context)):
            return True
    return False


def _mentions_competing_device(sentence, source_np, context):
    """True when `sentence` introduces an inanimate referent other than the bound device."""
    words = re.findall(r"[\w'’-]+", sentence)
    for index, word in enumerate(words):
        if (word.casefold() in {"playback", "recording"}
                or not (_matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
                        or _matches_noun_set(word, _DEPICTION_OBJECT_NOUNS))):
            # "The playback" and "the recording" name the bound utterance itself.
            continue
        start = index
        while start > 0 and index - start < 3 and words[start - 1].casefold() not in _DISPLAYED_DETERMINERS:
            start -= 1
        mention = {"det": None, "tokens": words[start:index + 1]}
        if not (source_np and _is_same_playback_device(source_np, mention, context)):
            return True
    subject = _extract_clause_subject_np(sentence, context)
    return bool(subject and subject["tokens"] and _is_inanimate_governing_np(subject, context)
                and not (source_np and _is_same_playback_device(source_np, subject, context)))


# A lone intransitive activity gives the following pronoun a single subject.
# Restrict the predicate so an object, relative clause or location suffix
# cannot silently become part of that subject.
_DEVICE_ACTIVITY = lazy_compile(
    rf"(?P<target>.+?)\s+{_SHUTDOWN_MANNER}(?:[a-z]+ed|hums?|crackles?|"
    r"flickers?|buzz(?:es)?|rattles?|hiss(?:es)?|blinks?|"
    r"beeps?|clicks?|rang|fell silent|went quiet)(?:\s+again)?", re.I)
_DISTINCT_DEVICE_WORDS = frozenset({"another", "different", "second", "new", "separate"})
_OTHER_DEVICE_MENTION = lazy_compile(r"(?:another|a (?:second|different|separate|new))\s+", re.I)
_DEVICE_STATIONARY_PLACE = lazy_compile(
    rf"(?:(?:stood|stayed|remained|was|sat)\s+)?in the (?P<place>{_DEVICE_PLACE})", re.I)


def _get_other_device_description(sentence, previous):
    """Read the descriptors and room of an explicitly introduced same-kind device."""
    intro = _OTHER_DEVICE_MENTION.match(sentence)
    if not intro:
        return None
    rank = "second" if intro.group().split()[-1].casefold() == "second" else None
    head = re.escape(previous["np"]["tokens"][-1])
    mention = re.match(rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}?){head}\b", sentence[intro.end():], re.I)
    if not mention:
        return None
    description = sentence[intro.end() + mention.end():].strip()
    activity = _DEVICE_ACTIVITY.fullmatch(description)
    place = _DEVICE_STATIONARY_PLACE.fullmatch(activity["target"] if activity else description)
    room = " ".join(place["place"].casefold().split()) if place else None
    mods, room_modifier = _split_device_room(tuple(mention["mods"].casefold().split()), previous.get("location"))
    return room or room_modifier, mods, rank


def _is_bare_demonstrative(np):
    """True for "that radio" or "this same radio": a demonstrative with no descriptor."""
    return np["det"] in {"this", "that"} and all(
        word.casefold() in _DEVICE_IDENTITY_INTENSIFIERS for word in np["tokens"][:-1])


def _get_activity_device(clause, context):
    """Read the device subject of an activity immediately before a transition."""
    clause = re.sub(r"(?:,?\s+(?:and|then))+$", "", clause.strip(), flags=re.I).strip(" ,.")
    activity = _DEVICE_ACTIVITY.fullmatch(clause)
    return activity and _get_device_event_target("mention", activity["target"], clause, context)


def _get_device_adjacency(clause, previous, context, adjacent):
    """Keep the identity of the device mentioned by a lone activity."""
    if not previous or not previous.get("np"):
        return _DeviceReferent(None)
    if previous.get("location") or previous.get("other_devices"):
        target = _get_activity_device(clause, context)
        if target and target["np"]:
            return _get_device_referent(previous, target, context, adjacent)
    if clause and _mentions_competing_device(clause, previous["np"], context):
        return _DeviceReferent(None)
    return adjacent


def _clause_has_live_override(clause, full_context):
    """True when a human-subject clause explicitly interrupts or overrides playback with live speech."""
    return _get_live_override_actor(clause, full_context) is not None
_LEADING_CONJUNCT_ADVERB_RE = lazy_compile(rf"^(?:{_CONJUNCT_ADVERB}\s+)+", re.I)
_QUOTE_CONTENT_NP_START_RE = lazy_compile(rf"^{_QUOTE_CONTENT_NP}\b", re.IGNORECASE)
_TRAILING_CONCESSION_RE = lazy_compile(
    rf"(?:,|(?<!\s))\s+\b(?P<conj>although|though|even\s+though)\b\s+(?P<tail>{_REST_OF_LINE})$",
    re.IGNORECASE,
)
_TRAILING_COORD_RE = lazy_compile(
    rf"(?:(?:,|(?<!\s))\s+\b(?P<conj>while|as|and)\b|,\s*then)\s+(?P<tail>{_REST_OF_LINE})$",
    re.IGNORECASE,
)


def _is_inanimate_clause_subject(clause, full_context):
    """True when the grammatical subject of `clause` is an inanimate device or quote NP."""
    stripped = clause.strip()
    if not stripped:
        return False
    if re.match(r"^it\b", stripped, re.IGNORECASE) or _QUOTE_CONTENT_NP_START_RE.match(stripped):
        return True
    return _is_inanimate_governing_np(_extract_clause_subject_np(stripped, full_context), full_context)


def _extract_subject_and_modal(head_clause, full_context):
    """Return `<subject NP>[ <modal>]` from `head_clause` for VP reconstruction."""
    np_info = _extract_clause_subject_np(head_clause, full_context)
    if not np_info or not np_info["tokens"]:
        return None
    parts = ([np_info["det"]] if np_info["det"] else []) + list(np_info["tokens"])
    match = _QUOTED_NAME_REFERENCE.match(head_clause.strip())
    if match:
        subj = match[0]
    else:
        subj = " ".join(parts)
        pattern = r"\s+".join(re.escape(w) for w in parts)
        match = re.match(rf"^{pattern}\b", head_clause.strip(), re.IGNORECASE)
    if not match:
        return subj
    rest = head_clause.strip()[match.end():].lstrip()
    modal = _SUBJECT_MODAL_RE.match(rest)
    if modal:
        return f"{subj} {modal.group('modal')}"
    return subj


def _split_evidence_sentences_with_flags(nfc):
    """Split `nfc` into `(sentence, is_question)` pairs without splitting dotted titles."""
    return [(sent, is_q) for _, sent, is_q in _split_evidence_sentences_with_spans(nfc)]
_SCHEDULED_DELIVERY_RE = lazy_compile(rf"(?:{_MODAL_FUTURE_PAT}|to)\b", re.I)


def _extract_postposed_appositive_np(comma_rest, full_context):
    """Return the appositive NP after `Name, ` when `comma_rest` starts with a pure NP appositive."""
    appos_seg = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", comma_rest.strip(), maxsplit=1)[0].strip()
    if not appos_seg:
        return None
    if not re.match(r"^(?:the|a|an|this|that|our|my|his|her|their)\b", appos_seg, re.I):
        return None
    if (_is_pure_listener_clause(appos_seg, full_context)
            or _LIVE_SPEECH_OR_OVERRIDE_RE.search(appos_seg)):
        return None
    appos_np = _extract_governing_np(appos_seg, full_context)
    if not appos_np or not appos_np["tokens"]:
        return None
    if any(tok.casefold() in _DISPLAYED_DETERMINERS
           or tok.casefold() in _NON_SUBJECT_TAG_WORDS
           or _CLAUSE_VERB_STOP_RE.match(tok)
           for tok in appos_np["tokens"]):
        return None
    np_words = ([appos_np["det"]] if appos_np["det"] else []) + list(appos_np["tokens"])
    np_pat = r"\s+".join(re.escape(w) for w in np_words)
    matched = re.match(rf"^{np_pat}\b", appos_seg, re.I)
    if not matched:
        return None
    tail = appos_seg[matched.end():].strip()
    if tail:
        first_tail = _CLAUSE_TOKEN_RE.match(tail)
        if not first_tail or first_tail.group(0).casefold() not in _SOURCE_PREP_STOPS:
            return None
        if _CLAUSE_VERB_STOP_RE.search(tail) or _LISTENER_TAIL_FORBIDDEN_RE.search(tail):
            return None
    return appos_np


def _classify_explicit_quote_source_arg(source_phrase, full_context):
    """Classify the explicit `<source>` argument of an upcoming-quote origin/surface clause."""
    # Strip trailing negated contrast (`, not the display`) so only the affirmed source stays.
    affirmed = re.split(r",\s*not\b", source_phrase.strip(), maxsplit=1, flags=re.I)[0].strip()
    clause_body = re.split(r"[.;:!?()\[\]—–\r\n\u2028\u2029]", affirmed, maxsplit=1)[0].strip()
    head_clause = clause_body.split(",", 1)[0].strip()
    if not head_clause:
        return {"kind": "unresolved"}
    if re.match(r"^(?:either|neither|both)\b", head_clause, re.I):
        return {"kind": "unresolved"}
    if re.search(r"\bor\b", head_clause, re.I):
        return {"kind": "unresolved"}
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    before_prep = []
    for tok in raw_tokens:
        if tok.casefold() in _SOURCE_PREP_STOPS:
            break
        before_prep.append(tok)
    if any(tok.casefold() == "and" for tok in before_prep):
        return {"kind": "unresolved"}

    np_info = _extract_governing_np(head_clause, full_context)
    if not np_info or not np_info["tokens"]:
        return {"kind": "unresolved"}
    toks = np_info["tokens"]

    # Check postposed appositive (`Ari, the docent` / `Ari, the display` / `Ari, the intercom`)
    # before falling back to bare-name disambiguation.
    if "," in clause_body and _is_valid_proper_name_words(list(toks)):
        comma_rest = clause_body.split(",", 1)[1]
        appos_np = _extract_postposed_appositive_np(comma_rest, full_context)
        if appos_np is not None:
            if _is_inanimate_governing_np(appos_np, full_context):
                return {"kind": "media", "np": np_info}
            appos_kind = _classify_role_tokens(
                appos_np["tokens"], full_context, det=appos_np.get("det"),
            )
            if appos_kind == "media":
                return {"kind": "media", "np": np_info}
            if appos_kind == "live":
                return {
                    "kind": "live",
                    "np": {**np_info, "appos_role": appos_np["tokens"]},
                }
            return {"kind": "unresolved"}

    if _is_inanimate_governing_np(np_info, full_context):
        located = _DEVICE_IN_PLACE.fullmatch(head_clause)
        if located:
            return {"kind": "media", "np": np_info, "location": " ".join(located["place"].casefold().split())}
        return {"kind": "media", "np": np_info}

    head_cf = toks[-1].casefold()
    mods = tuple(t.casefold() for t in toks[:-1])
    if head_cf in _UNRESOLVED_SOURCE_HEADS or any(m in _UNRESOLVED_SOURCE_MODS for m in mods):
        return {"kind": "unresolved"}
    role_toks, _name_toks = _split_appositive_role_name(toks)
    if role_toks is not None:
        role_kind = _classify_role_tokens(role_toks, full_context, det=np_info.get("det"))
        if role_kind == "media":
            return {"kind": "media", "np": np_info}
        if role_kind == "live":
            return {"kind": "live", "np": np_info}
        return {"kind": "unresolved"}
    if head_cf in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they"}):
        return {"kind": "live", "np": np_info}
    if all(_is_evidence_lower_word(w) for w in toks):
        role_kind = _classify_role_tokens(toks, full_context, det=np_info.get("det"))
        if role_kind == "media":
            return {"kind": "media", "np": np_info}
        if role_kind == "live":
            return {"kind": "live", "np": np_info}
        return {"kind": "unresolved"}
    if _is_valid_proper_name_words(list(toks)):
        # A bare name shared by an inanimate object in context is ambiguous as a quote source.
        if _has_named_inanimate_evidence(full_context, toks, include_uncertain=True):
            return {"kind": "unresolved"}
        return {"kind": "live", "np": np_info}
    return {"kind": "unresolved"}
_LEADING_COMMA_ADJUNCT_RE = lazy_compile(rf"^{_COMMA_ADJUNCT_RE.pattern}\s*")


def _get_handoff_delivery_source(governor, full_context):
    """Resolve the handoff that governs a dependent delivery before dropping its predicate."""
    actor = _get_live_override_actor(governor, full_context, before_delivery=True)
    return {"kind": "live", "np": actor} if actor else None


def _evaluate_single_clause_quote_source(work, full_context, *, allow_elliptic_ordinal=False):
    """Evaluate a single governing clause for explicit quote-source evidence."""
    work = work.strip()
    if not work:
        return None
    transition = _get_playback_transition(work, full_context)
    if transition:
        return transition
    rel_pp = _RELATIVE_SOURCE_CLAUSE_RE.search(work)
    if rel_pp:
        body = rel_pp.group("body").strip()
        if _RELATIVE_SOURCE_BODY_RE.match(body):
            if _has_epistemic_uncertainty(rel_pp.group("before"), body):
                return {"kind": "unresolved"}
            if _PLAYBACK_NEGATION_RE.search(body):
                return None
            antecedent = _extract_trailing_np(rel_pp.group("before"))
            if antecedent:
                return _classify_explicit_quote_source_arg(antecedent, full_context)
    origin_patterns = [_MEDIA_ORIGIN_RE, _MEDIA_SURFACE_RE, _DELIVERY_PASSIVE_SOURCE_RE]
    if allow_elliptic_ordinal:
        origin_patterns.extend([_ELLIPTIC_MEDIA_ORIGIN_RE, _ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE])
    for pattern in origin_patterns:
        match = pattern.search(work)
        if match:
            lead_in = work[:match.start()]
            predicate_span = work[match.start():match.start("source")]
            if _has_epistemic_uncertainty(lead_in, predicate_span):
                return {"kind": "unresolved"}
            if _PLAYBACK_NEGATION_RE.search(work[:match.start("source")]):
                return None
            return _classify_explicit_quote_source_arg(match.group("source"), full_context)
    for pattern in (_PLAYBACK_PASSIVE_RE, _PLAYBACK_RELATIVE_RE):
        match = pattern.search(work)
        if match:
            if _has_epistemic_uncertainty(work[:match.start()], match.group(0)):
                return {"kind": "unresolved"}
            if not _PLAYBACK_NEGATION_RE.search(work[:match.start()]):
                if pattern is _PLAYBACK_PASSIVE_RE or not match["actor"]:
                    return {"kind": "media"}
                if _is_inanimate_governing_np(_extract_governing_np(match["actor"], full_context), full_context):
                    return {"kind": "media"}
                return None
    active_patterns = [
        (_PLAYBACK_ACTIVE_RE, True),
        (_INANIMATE_DELIVERY_ACTIVE_RE, False),
    ]
    if allow_elliptic_ordinal:
        active_patterns.extend([
            (_ELLIPTIC_PLAYBACK_ACTIVE_RE, True),
            (_ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE, False),
        ])
    for pattern, is_playback_pattern in active_patterns:
        match = pattern.search(work)
        if match:
            prefix = work[:match.start()].strip()
            if _has_epistemic_uncertainty(prefix, match["verb_phrase"]):
                return {"kind": "unresolved"}
            rel_subj = _RELATIVE_SUBJECT_PREFIX_RE.match(prefix)
            if rel_subj:
                rel_word = rel_subj.group("rel").casefold()
                after_rel = rel_subj.group("after_rel").strip()
                after_rel_clean = (
                    _LEADING_COMMA_ADJUNCT_RE.sub("", after_rel).strip()
                    if rel_word == "that" else after_rel
                )
                if rel_word == "that" and _has_explicit_clause_subject(after_rel_clean):
                    if re.search(r"\b(?:denies|denied|deny|dreamed|dreamt|imagined|pretended)\s*$",
                                 rel_subj["before"], re.I):
                        return None
                    if _PLAYBACK_NEGATION_RE.search(rel_subj["before"]):
                        return {"kind": "unresolved"}
                    if _PLAYBACK_NEGATION_RE.search(after_rel_clean):
                        return None
                    prefix = after_rel_clean
                else:
                    if _PLAYBACK_NEGATION_RE.search(after_rel):
                        return None
                    prefix = _extract_trailing_np(rel_subj.group("before"))
            elif _PLAYBACK_NEGATION_RE.search(prefix):
                return None
            if is_playback_pattern:
                origin = re.match(r"\s+from\s+", work[match.end():], re.I)
                if origin:
                    medium = _extract_governing_np(work[match.end() + origin.end():], full_context)
                    if _is_inanimate_governing_np(medium, full_context):
                        return {"kind": "media", "np": medium}
            is_infinitival = match["verb_phrase"].split(maxsplit=1)[0].casefold() == "to"
            # In an infinitival complement with explicit `for <subject>`, use that subject.
            has_for_subj = False
            if is_infinitival and re.search(r"\bfor\s+", prefix, re.I):
                prefix = re.split(r"\bfor\s+", prefix, flags=re.I)[-1]
                has_for_subj = True
            # Strip any fronted adjunct/clause before a comma unless `prefix` is a postposed appositive.
            subj_text = prefix.rstrip(" ,")
            if "," in subj_text:
                head_before_comma, rest_after_comma = subj_text.split(",", 1)
                head_np_check = _extract_governing_np(head_before_comma, full_context)
                is_postposed_subj = (
                    head_np_check is not None
                    and _is_valid_proper_name_words(list(head_np_check["tokens"]))
                    and _extract_postposed_appositive_np(rest_after_comma, full_context) is not None
                )
                if not is_postposed_subj:
                    subj_text = subj_text.rsplit(",", 1)[-1].strip()
            subj_text = re.sub(
                r"^(?:(?:then|now|meanwhile|actually|instead|finally|next|still|also|again|soon|later)\s+)+",
                "", subj_text, flags=re.I,
            ).strip()
            subj_text = re.sub(
                rf"(?:\s+(?:{_LY_MODIFIER}|then|now|still|also|again|just|only|even|"
                r"rather|very|quite|almost|soon|later|personally))+$",
                "", subj_text, flags=re.I,
            ).strip()
            if not is_playback_pattern:
                # The same bounded adjunct parsed by the role report cannot
                # become part of a live delivery subject in the playback path.
                subj_text = _ROLE_REPORT_ADJUNCT_RE.sub("", subj_text).rstrip()
            if not subj_text or not _has_explicit_clause_subject(subj_text):
                return None
            if re.match(r"^either\b", subj_text, re.I) or re.search(r"\bor\b", subj_text, re.I):
                return {"kind": "unresolved"}
            if re.search(r"\band\b", subj_text, re.I):
                conjuncts = [p.strip() for p in re.split(r"\band\b", subj_text, flags=re.I) if p.strip()]
                if any(_is_inanimate_governing_np(_extract_governing_np(part, full_context), full_context)
                       for part in conjuncts):
                    return {"kind": "unresolved"}
            if is_infinitival and not has_for_subj:
                subj_np = _extract_clause_subject_np(subj_text, full_context)
                if subj_np and subj_np["tokens"]:
                    subj_text = " ".join(([subj_np["det"]] if subj_np["det"] else []) + list(subj_np["tokens"]))
            else:
                subj_np = _extract_governing_np(subj_text, full_context)
            if _is_inanimate_governing_np(subj_np, full_context):
                return {"kind": "media", "np": subj_np}
            if not is_playback_pattern and subj_text:
                if is_infinitival:
                    # A for-subject belongs to the purpose, even when the
                    # matrix subject has actually interrupted the playback.
                    if has_for_subj:
                        return None
                    return _get_handoff_delivery_source(prefix, full_context)
                classified = _classify_explicit_quote_source_arg(subj_text, full_context)
                # Preserve open-class definite/bare role subjects (e.g. `the watchmaker asked
                # me the following question`) for downstream role-report & tag-match checks,
                # while keeping explicit unresolved/eponym subjects unresolved.
                if (classified["kind"] == "unresolved" and subj_np and subj_np["tokens"]
                        and all(_is_evidence_lower_word(w) for w in subj_np["tokens"])
                        and not _is_non_human_role_word(subj_np["tokens"][-1], full_context)
                        and not any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                                    or m.casefold() in _UNRESOLVED_SOURCE_MODS
                                    for m in subj_np["tokens"][:-1])):
                    classified = {"kind": "live", "np": subj_np}
                if classified["kind"] == "live" and _SCHEDULED_DELIVERY_RE.match(match["verb_phrase"]):
                    return dict(classified, scheduled=True)
                return classified
            return None
    if _PICTURED_QUOTE.search(work):
        return {"kind": "media"}
    return None


def _is_bare_coordinated_source_np(head_part, tail_part):
    """True when `and <tail_part>` coordinates a second source NP inside `comes from X and Y`."""
    if not (_MEDIA_ORIGIN_RE.search(head_part) or _MEDIA_SURFACE_RE.search(head_part)):
        return False
    cleaned = re.sub(r"^(?:from|on|by|over|through|across|in)\s+", "", tail_part.strip(), flags=re.I)
    if not cleaned or _is_pure_listener_clause(cleaned) or _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned):
        return False
    lead = re.split(r"\b(?:that|which|who|whom|whose)\b|[,;]", cleaned, maxsplit=1, flags=re.I)[0].strip()
    if not lead or _CLAUSE_VERB_STOP_RE.search(lead) or _LISTENER_TAIL_FORBIDDEN_RE.search(lead):
        return False
    return _extract_governing_np(lead) is not None


def _get_coordinated_delivery_subject(head_clause, delivery, context):
    """Carry the matrix subject only when the delivery is asserted in its own right."""
    subject = _extract_clause_subject_np(head_clause, context)
    if not subject:
        return None
    words = ([subject["det"]] if subject["det"] else []) + list(subject["tokens"])
    start = re.match(r"\s+".join(map(re.escape, words)) + r"\s+", head_clause, re.I)
    if not start:
        return None
    predicate = head_clause[start.end():]
    # A complement or adjunct with another finite subject cannot supply the
    # matrix actor to an elliptical delivery. Neither can a joint denial.
    if re.search(r"\b(?:who|which|when|if|whether|unless|neither|nor)\b", predicate, re.I):
        return None
    report = re.search(
        rf"\b(?:{_REPORTING_VERBS}|report(?:ed|s)?|thought|thinks?|suspect(?:ed|s)?|"
        r"believ(?:ed?|es)|dream(?:ed|s|t)?|imagin(?:ed?|es)|den(?:y|ies|ied)|kn(?:ew|ows?))\s+"
        r"(?:that\s+)?", predicate, re.I)
    if report and _has_explicit_clause_subject(predicate[report.end():]):
        return None
    if _EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(head_clause):
        return None
    first = delivery.casefold().split()[0]
    if _SCHEDULED_DELIVERY_RE.match(delivery) or first.endswith("ing"):
        return None
    scoped = (_SUBJECT_NEGATION_RE.search(predicate) or _SUBJECT_MODAL_RE.match(predicate)
              or re.search(rf"\b(?:{_INTENTION_VERB_PAT}|to)\b", predicate, re.I))
    if scoped:
        # 'did not leave and asked' has two finite predicates. Bare 'ask'
        # can share the denial. A participle can share 'would have' as well.
        finite = first.endswith(("ed", "s")) or first in {"did", "had", "have", "do", "spoke", "broke", "began"}
        if first in {"do", "have"} and (_SUBJECT_MODAL_RE.match(predicate) or re.search(r"\bto\b", predicate, re.I)):
            return None
        if not finite or (first.endswith("ed") and re.search(
                r"\b(?:have|has|had|been)\s+(?!(?:the|an?|this|that|my|your|his|her|our|their)\b)", predicate, re.I)):
            return None
    elif _HANDOFF_VERB_RE.search(predicate) and not _get_handoff_delivery_source(head_clause, context):
        return None
    return " ".join(words)


def _evaluate_clause_quote_source(clause, full_context, *, allow_elliptic_ordinal=False):
    """Return structured explicit quote-source evidence for `clause`, or None."""
    work = clause.strip()
    if not work:
        return None
    fronted = _FRONTED_SUBORDINATE_RE.match(work)
    if fronted:
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        sub_body = fronted.group("sub_body").strip()
        main = fronted.group("main").strip()
        main_elliptic = allow_elliptic_ordinal or bool(_UPCOMING_QUOTE_HEAD_RE.search(sub_body))
        main_res = _evaluate_clause_quote_source(
            main, full_context, allow_elliptic_ordinal=main_elliptic,
        )
        if main_res is not None:
            if conj_cf in {"if", "unless", "even if"}:
                return {"kind": "unresolved"}
            return main_res
        if conj_cf in _FACTUAL_SUBORDINATE_CONJS and _is_pure_listener_clause(main, full_context):
            return _evaluate_clause_quote_source(
                sub_body, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        return None
    work = re.sub(
        r"^(?:from|beside|near|under|above|by|at|on|in|despite|in\s+spite\s+of|without)\s+[^,;]+,\s*",
        "", work, flags=re.I,
    )
    # A parenthetical relative/concessive modifies the subject, outside its main predicate.
    work = re.sub(
        r",\s*(?:which|who|although|though|even\s+though|while)\b[^,;]+,\s*",
        " ", work, flags=re.I,
    )
    work = _HEARER_FOR_ADJUNCT_RE.sub("", work).strip()

    # Check trailing concession (`..., although ...`) before `while`/`as`/`and` so
    # an unrelated concessive clause (device or off-topic human speech) does not
    # veto main-clause playback, while an explicit live override (`..., although
    # the usher interrupts and asks her own question`) does.
    conc = _TRAILING_CONCESSION_RE.search(work)
    if conc:
        head_part = work[:conc.start()].strip()
        tail_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", conc.group("tail").strip())
        if _has_explicit_clause_subject(tail_core):
            if (not _is_inanimate_clause_subject(tail_core, full_context)
                    and not _is_pure_listener_clause(tail_core, full_context)
                    and (_clause_cancels_playback(tail_core)
                         or _clause_has_live_override(tail_core, full_context))):
                return None
        elif not _is_inanimate_clause_subject(head_part, full_context):
            if (_clause_cancels_playback(tail_core)
                    or _clause_has_live_override(tail_core, full_context)):
                return None
        work = head_part

    sub = _TRAILING_COORD_RE.search(work)
    if sub:
        conjunction = (sub.group("conj") or "then").casefold()
        head_part = work[:sub.start()].strip()
        tail_part = sub.group("tail").strip()
        if conjunction == "and" and _is_bare_coordinated_source_np(head_part, tail_part):
            return _evaluate_single_clause_quote_source(
                work, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        if _is_pure_listener_clause(tail_part, full_context):
            return _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        tail_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", tail_part)
        tail_elliptic = allow_elliptic_ordinal or bool(_UPCOMING_QUOTE_HEAD_RE.search(head_part))
        tail_res = _evaluate_clause_quote_source(
            tail_core, full_context, allow_elliptic_ordinal=tail_elliptic,
        )
        if tail_res is not None:
            if tail_res["kind"] in _PLAYBACK_TRANSITIONS:
                head = _evaluate_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal)
                return _apply_playback_transition(head, tail_res, full_context)
            return tail_res
        if _has_explicit_clause_subject(tail_core):
            if _QUOTE_CONTENT_NP_START_RE.match(tail_core):
                return None
            if _is_inanimate_clause_subject(tail_core, full_context):
                if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
                    return None
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
                )
            if _is_pure_listener_clause(tail_core, full_context):
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
                )
            if (_clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic)
                    or _clause_has_live_override(tail_core, full_context)):
                return None
            return _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
        # Subjectless VP conjunct shares `head_part`'s grammatical subject.
        if _is_inanimate_clause_subject(head_part, full_context):
            if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
                return None
            head_res = _evaluate_single_clause_quote_source(
                head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
            )
            if head_res is not None:
                return head_res
            if not _PLAYBACK_NEGATION_RE.search(head_part):
                subj_prefix = _extract_subject_and_modal(head_part, full_context)
                if subj_prefix:
                    return _evaluate_clause_quote_source(
                        f"{subj_prefix} {tail_core}", full_context,
                        allow_elliptic_ordinal=tail_elliptic,
                    )
            return None
        takeover = _LIVE_TAKEOVER_RE.match(tail_core)
        if conjunction in {"and", "then"}:
            delivery = _INANIMATE_DELIVERY_ACTIVE_RE.match(tail_core) or (
                tail_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.match(tail_core))
            own_delivery = takeover and re.search(_OWN_UTTERANCE_PAT, takeover[0], re.I)
            if delivery or own_delivery:
                verb = delivery["verb_phrase"] if delivery else takeover[0]
                subject = _get_coordinated_delivery_subject(head_part, verb, full_context)
                if subject:
                    clause = f"{subject} {tail_core}"
                    if delivery:
                        return _evaluate_single_clause_quote_source(
                            clause, full_context, allow_elliptic_ordinal=tail_elliptic)
                    actor = _get_live_override_actor(clause, full_context)
                    if actor:
                        return {"kind": "live", "np": actor}
                return _evaluate_single_clause_quote_source(
                    head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal)
        if takeover and _clause_has_live_override(work, full_context):
            return None
        if _clause_cancels_playback(tail_core, allow_elliptic=tail_elliptic):
            return None
        if conjunction == "and" and not _SUBJECT_NEGATION_RE.search(head_part):
            subj_prefix = _extract_subject_and_modal(head_part, full_context)
            if subj_prefix:
                recon = _evaluate_clause_quote_source(
                    f"{subj_prefix} {tail_core}", full_context,
                    allow_elliptic_ordinal=tail_elliptic,
                )
                if recon is not None:
                    return recon
        return _evaluate_single_clause_quote_source(
            head_part, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
        )
    return _evaluate_single_clause_quote_source(
        work, full_context, allow_elliptic_ordinal=allow_elliptic_ordinal,
    )


def _clause_has_explicit_media_source(clause, full_context):
    """True when `clause` directly binds the upcoming quotation to a media/unresolved source."""
    res = _evaluate_clause_quote_source(clause, full_context)
    return bool(res and res["kind"] in {"media", "unresolved"})


_PERSONAL_GESTURE_RE = lazy_compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+"
    r"(?:raised|lifted|lowered|nodded|shook|bowed|tipped)\s+"
    r"(?P<possessive>her|his|their)\s+(?:hands?|arms?|head|cap|hat)$", re.I,
)


# A gendered predicate noun says which third-person pronoun fits its subject.
_GENDER_PREDICATE_RE = lazy_compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+(?:is|was)\s+"
    r"(?:the\s+only|the|an?|one)\s+(?:[a-z]+\s+)?(?P<noun>woman|girl|lady|man|boy|gentleman)\b(?![\'’-]).*$", re.I,
)


_PERSONAL_ACTION_OBJECT_RE = lazy_compile(
    rf"(?:he|she|they) (?:greeted|thanked|addressed|met|called|"
    rf"(?:nodded|waved|gestured|pointed|smiled|spoke|bowed) (?:to|at)) "
    rf"(?P<object>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,4}}?)"
    rf"(?: (?:at|by|near|in) the {_EVIDENCE_WORD_PAT})?", re.I,
)


def _get_pronoun_links(context):
    """Named people tied to a third-person pronoun, in source order.

    Each link carries the subject, pronoun and optional following clause. A gesture
    or gendered predicate is direct; an adjacent continuation is only salience.
    """
    links = []
    sentences = _split_evidence_sentences_with_spans(context)
    for i, (start, sent, question) in enumerate(sentences):
        if question:
            continue
        gesture = _PERSONAL_GESTURE_RE.fullmatch(sent)
        gender = _GENDER_PREDICATE_RE.fullmatch(sent)
        continuation = None
        if gesture:
            subject = gesture["subject"]
            pronoun = {"her": "she", "his": "he", "their": "they"}[gesture["possessive"].casefold()]
        elif gender:
            subject = gender["subject"]
            pronoun = _GENDER_NOUN_PRONOUNS[gender["noun"].casefold()]
        else:
            action = _PRONOUN_ANTECEDENT_RE.fullmatch(sent)
            if not action or i + 1 == len(sentences):
                continue
            next_start, following, next_question = sentences[i + 1]
            boundary = context[start + len(sent):next_start]
            if any(mark in boundary for mark in ("\n", "\r", "\u2028", "\u2029")):
                continue
            pronoun = following.split()[0].casefold()
            if next_question or pronoun not in {"he", "she", "they"}:
                continue
            place = action["place"]
            if place and (not _is_evidence_lower_word(place) or _matches_noun_set(place, _HUMAN_ROLE_NOUNS)):
                continue
            subject = action["subject"]
            continuation = following
            directed = _PERSONAL_ACTION_OBJECT_RE.fullmatch(following)
            recipient = directed["object"].casefold() if directed else ""
            object_form = {"her": "she", "him": "he", "them": "they"}.get(recipient)
            if object_form and object_form != pronoun:
                # In a two-person introduction the unique subject leaves the
                # other participant as the recipient. Extra participants break
                # that inference. Direct object-referent evidence takes priority.
                previous = {tuple(word.casefold() for word in words)
                            for words, form, _ in links if form == object_form}
                if tuple(subject.casefold().split()) in previous:
                    continue
                if not previous and _is_only_other_participant(sentences[:i], subject, pronoun):
                    pronoun, continuation = object_form, None
        words = subject.split()
        core = words[1:] if words[0].casefold() in _DISPLAYED_DETERMINERS else words
        role, name = _split_appositive_role_name(core)
        if ((_is_valid_proper_name_words(core)
             or (name and words[0].casefold() in _DISPLAYED_DETERMINERS
                 and _classify_role_tokens(role, context) == "live"))
                and core[0].casefold() not in _SUBJECT_PRONOUNS):
            links.append((words, pronoun, continuation))
    return links


def _is_pronoun_for_source(source_np, pronoun, context):
    """Check the source's own pronoun evidence and competing antecedents."""
    own, others = set(), set()
    previous_subjects = {}
    contested = False
    for words, linked, continuation in _get_pronoun_links(context):
        subject = " ".join(words).casefold()
        rivals = previous_subjects.setdefault(linked, set()) - {subject}
        if not _quote_source_matches_tag(source_np, words, context):
            others.add(linked)
        elif continuation and rivals:
            # In "He nodded to Nils", Nils is the object and cannot also
            # be this clause's subject. A bare "He nodded" cannot decide.
            action = _PERSONAL_ACTION_OBJECT_RE.fullmatch(continuation)
            recipient = action["object"].casefold() if action else ""
            if rivals == {recipient}:
                own.add(linked)
            else:
                contested = True
        else:
            own.add(linked)
        previous_subjects[linked].add(subject)
    if own:
        return own == {pronoun}
    return not contested and pronoun not in others


def _quote_source_matches_tag(source_np, tag_words, nfc):
    """True when an explicit live human quote-source NP is compatible with `tag_words`."""
    if not source_np or not source_np["tokens"] or not tag_words:
        return True
    src_toks = list(_strip_emphatic_reflexive(source_np["tokens"]))
    tag_toks = list(tag_words)
    if tag_toks[0].casefold() in _DISPLAYED_DETERMINERS:
        tag_det = tag_toks[0].casefold()
        tag_core = tag_toks[1:]
    else:
        tag_det = None
        tag_core = tag_toks
    if not tag_core:
        return True
    if len(src_toks) == 1 and src_toks[0].casefold() in (_PERSONAL_PRONOUNS | _TAG_OBJECT_PRONOUNS | {"they"}):
        if len(tag_core) == 1 and tag_core[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
            subject = src_toks[0].casefold()
            forms = {"him": "he", "himself": "he", "her": "she", "herself": "she",
                     "them": "they", "me": "i", "us": "we"}
            return forms.get(subject, subject) == tag_core[0].casefold()
        return True
    if len(tag_core) == 1 and tag_core[0].casefold() in (_PERSONAL_PRONOUNS | {"they"}):
        pronoun = tag_core[0].casefold()
        return pronoun not in {"he", "she", "they"} or _is_pronoun_for_source(source_np, pronoun, nfc)
    src_cf = tuple(w.casefold() for w in src_toks)
    tag_cf = tuple(w.casefold() for w in tag_core)
    if src_cf == tag_cf:
        return True

    # Direct appositive role+name (including premodified and postposed forms).
    raw_src_role, raw_src_name = _split_appositive_role_name(src_toks)
    raw_tag_role, raw_tag_name = _split_appositive_role_name(tag_core)
    src_role = tuple(w.casefold() for w in raw_src_role) if raw_src_role else None
    src_name = tuple(w.casefold() for w in raw_src_name) if raw_src_name else None
    tag_role = tuple(w.casefold() for w in raw_tag_role) if raw_tag_role else None
    tag_name = tuple(w.casefold() for w in raw_tag_name) if raw_tag_name else None
    if source_np.get("appos_role") and not src_role and _is_valid_proper_name_words(src_toks):
        src_role = tuple(w.casefold() for w in source_np["appos_role"])
        src_name = src_cf

    if src_name and not tag_role and tag_cf == src_name:
        return True
    if src_role and not tag_name and all(_is_evidence_lower_word(w) for w in tag_core):
        if _role_phrases_compatible(tag_cf, src_role):
            return True
    if tag_name and not src_role and src_cf == tag_name:
        return True
    if tag_role and not src_name and all(_is_evidence_lower_word(w) for w in src_toks):
        if _role_phrases_compatible(src_cf, tag_role):
            return True
    if src_name and tag_name:
        if src_name == tag_name and _role_phrases_compatible(src_role, tag_role):
            return True
        # Keep both halves of an appositive intact so an unrelated bare role
        # equation cannot collapse two explicitly distinct same-name people.
        left_role = "the " + " ".join(src_role)
        right_role = "the " + " ".join(tag_role)
        left_name = " ".join(src_name)
        right_name = " ".join(tag_name)
        left_full = f"{left_role} {left_name}"
        right_full = f"{right_role} {right_name}"
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        if src_name == tag_name:
            positive_pairs = [
                (left_full, right_full),
                (left_full, right_role),
                (left_role, right_full),
            ]
            denial_pairs = [*positive_pairs, (left_role, right_role)]
        else:
            positive_pairs = [(left_full, right_full)]
            if _role_phrases_compatible(src_role, tag_role):
                positive_pairs.append((left_name, right_name))
            denial_pairs = [
                *positive_pairs,
                (left_full, right_name),
                (left_name, right_full),
                (left_name, right_name),
            ]
        return _has_role_identity_pairs(statements, positive_pairs, denial_pairs)

    # Context appositive linking a role NP and proper name (e.g. `The nurse Inès` -> `the nurse` / `Inès`).
    src_is_name = _is_valid_proper_name_words(src_toks) and not src_role
    tag_is_name = _is_valid_proper_name_words(tag_core) and not tag_role
    src_is_role = not src_is_name and not src_name and all(_is_evidence_lower_word(w) for w in src_toks)
    tag_is_role = not tag_is_name and not tag_name and all(_is_evidence_lower_word(w) for w in tag_core)

    if (src_name and tag_is_name) or (tag_name and src_is_name):
        rn_role, rn_name = (src_role, src_name) if src_name else (tag_role, tag_name)
        bare_name = " ".join(tag_cf if src_name else src_cf)
        rn_full = f"the {' '.join(rn_role)} {' '.join(rn_name)}"
        rn_name_str = " ".join(rn_name)
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        positive_pairs = [(rn_full, bare_name), (rn_name_str, bare_name)]
        role_bare_re = re.compile(
            rf"\bthe\s+(?P<role>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s+"
            rf"{re.escape(bare_name)}(?![\w'-])",
            re.IGNORECASE,
        )
        seen_aliases = {bare_name}
        for sent in statements:
            for m in role_bare_re.finditer(sent):
                cand_role = tuple(w.casefold() for w in m.group("role").split())
                if (_matches_noun_set(cand_role[-1], _HUMAN_ROLE_NOUNS)
                        and all(_is_evidence_lower_word(w) for w in m.group("role").split())):
                    cand = f"the {' '.join(cand_role)} {bare_name}"
                    if cand not in seen_aliases:
                        seen_aliases.add(cand)
                        positive_pairs.append((rn_full, cand))
        return _has_role_identity_pairs(statements, positive_pairs, positive_pairs)

    if src_is_name and tag_is_name:
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        pair = [(" ".join(src_cf), " ".join(tag_cf))]
        return _has_role_identity_pairs(statements, pair, pair)

    if (src_name and tag_is_role and tag_det == "the") or (tag_name and src_is_role and source_np["det"] == "the"):
        rn_role, rn_name = (src_role, src_name) if src_name else (tag_role, tag_name)
        other_role = "the " + " ".join(tag_cf if src_name else src_cf)
        rn_role_str = "the " + " ".join(rn_role)
        rn_full = f"{rn_role_str} {' '.join(rn_name)}"
        statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                      if not question]
        return _has_role_identity_pairs(
            statements,
            [(rn_full, other_role)],
            [(rn_full, other_role), (rn_role_str, other_role)],
        )

    if src_is_role and tag_is_name:
        if _context_links_role_and_name(nfc, src_toks, tag_core):
            return True
        if source_np["det"] == "the":
            statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                          if not question]
            pair = [(f"the {' '.join(src_cf)}", " ".join(tag_cf))]
            return _has_role_identity_pairs(statements, pair, pair)
        return False
    if tag_is_role and src_is_name:
        if _context_links_role_and_name(nfc, tag_core, src_toks):
            return True
        if tag_det == "the":
            statements = [sent for sent, question in _split_evidence_sentences_with_flags(nfc)
                          if not question]
            pair = [(f"the {' '.join(tag_cf)}", " ".join(src_cf))]
            return _has_role_identity_pairs(statements, pair, pair)
        return False

    # Role vs role: check head/modifier compatibility and context role-identity aliases.
    if src_is_role and tag_is_role:
        if _role_phrases_compatible(tag_cf, src_cf):
            return True
        if source_np["det"] == "the" and tag_det == "the":
            local_context = re.split(r"[?？]|" + _BLANK_LINE.pattern, nfc)[-1]
            local_statements = [s.strip() for s in _SENTENCE_SPLIT_RE.split(local_context) if s.strip()]
            return _has_role_identity(
                local_statements,
                f"the {' '.join(src_cf)}",
                f"the {' '.join(tag_cf)}",
            )
    return False


def _get_live_override_actor(sentence, full_context, *, before_delivery=False):
    """Return the human subject NP of the last live-override clause in `sentence`, if explicit."""
    if not before_delivery and not _LIVE_TAKEOVER_RE.search(sentence):
        return None
    if re.search(r"\b(?:if|unless|whether)\b", sentence, re.I):
        return None
    # For an infinitive or shared-subject conjunct, only its governor can bind the actor.
    actor = last_override = None
    handoff_only = False
    for part in re.split(r",?\s*\b(?:but|however|whereas|yet|while|although|though|and)\b\s*|,\s+so\s+",
                         sentence, flags=re.I):
        clause = re.sub(r"^(?:instead|then|now|meanwhile|actually|finally)\s*,?\s+", "", part.strip(), flags=re.I)
        clause = _LEADING_CONJUNCT_ADVERB_RE.sub("", clause)
        predicate = clause
        if before_delivery:
            last_override = None
        if handoff_only and (_INANIMATE_DELIVERY_ACTIVE_RE.search(clause) or _LIVE_TAKEOVER_RE.search(clause)):
            # The later delivery must speak for itself, even after a bare
            # "interrupted" that would suffice at the end of a sentence.
            last_override = None
            handoff_only = False
        if _has_explicit_clause_subject(clause):
            actor = _extract_clause_subject_np(clause, full_context)
            if not actor:
                continue
            words = ([actor["det"]] if actor["det"] else []) + list(actor["tokens"])
            prefix = re.match(r"\s+".join(map(re.escape, words)) + r"\s+", clause, re.I)
            if (not prefix
                    or not _is_positive_mixed_sibling_speaker(
                        words, full_context, is_physical_vocal_verb=False, has_human_voice_manner=False)):
                actor = None
                continue
            predicate = clause[prefix.end():].strip()
        if before_delivery:
            last_override = actor if (_HANDOFF_BEFORE_DELIVERY_RE.fullmatch(predicate)
                                      or _COMPLETED_DELIVERY_LEAD_RE.fullmatch(predicate)) else None
        elif actor and _LIVE_TAKEOVER_RE.match(predicate):
            last_override = actor
            handoff_only = bool(_HANDOFF_BEFORE_DELIVERY_RE.fullmatch(predicate))
        # A bare conjunct may share an intention or modal as well as its subject.
        if (_SUBJECT_MODAL_RE.match(predicate) or _LOCAL_NEG_IN_CLAUSE_RE.search(predicate)
                or re.search(rf"\b{_MODAL_FUTURE_PAT}\b", predicate, re.I)
                or (re.search(r"\b(?:to|that)\b", predicate) and not _SPEAKING_STEP.fullmatch(clause))):
            actor = None
    return last_override


_SOURCE_CONTRAST_RE = lazy_compile(r"(?:,\s*|(?<!\s)\s+|)\b(?:but|however|whereas|yet)\b\s*|,\s+\bso\b\s+", re.I)


def _evaluate_sentence_quote_source(sentence, full_context, *, is_question=False, prev_sentence=""):
    """Evaluate a single sentence (handling additive pairs and contrast splits) for quote-source evidence."""
    # Keep the first conjunct of an additive pair as affirmative playback.
    work = re.sub(r"\bnot\s+only\s+([^;.!?]+?)\s*,?\s+but\s+also\b", r"\1 and also",
                  sentence, flags=re.I)
    contrast_parts = [
        p.strip()
        for p in _SOURCE_CONTRAST_RE.split(work)
        if p.strip()
    ]
    if not contrast_parts:
        return None
    prev_has_quote_head = bool(prev_sentence and _UPCOMING_QUOTE_HEAD_RE.search(prev_sentence))

    def _elliptic_allowed(idx):
        return prev_has_quote_head or (idx > 0 and bool(_UPCOMING_QUOTE_HEAD_RE.search(contrast_parts[idx - 1])))

    c_idx = len(contrast_parts) - 1
    active = contrast_parts[c_idx]
    allow_elliptic = _elliptic_allowed(c_idx)
    res = _evaluate_clause_quote_source(
        active, full_context, allow_elliptic_ordinal=allow_elliptic,
    )
    if res is None and c_idx > 0:
        prev = contrast_parts[c_idx - 1]
        active_no_adv = _LEADING_CONJUNCT_ADVERB_RE.sub("", active)
        prep = re.match(r"^(?:from|on|by|over|through|across|in)\s+(?P<source>.+)$", active_no_adv, re.I)
        if (prep and _PLAYBACK_NEGATION_RE.search(prev)
                and re.search(rf"\b{_QUOTE_CONTENT_NP}\b", prev, re.I)):
            res = _classify_explicit_quote_source_arg(prep.group("source"), full_context)
    if res is None and c_idx > 0:
        active_core = _LEADING_CONJUNCT_ADVERB_RE.sub("", active)
        if not _has_explicit_clause_subject(active_core):
            lead = contrast_parts[c_idx - 1]
            delivery = _INANIMATE_DELIVERY_ACTIVE_RE.match(active_core) or (
                allow_elliptic and _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE.match(active_core))
            if delivery and not _is_inanimate_clause_subject(lead, full_context):
                subj_prefix = _get_coordinated_delivery_subject(lead, delivery["verb_phrase"], full_context)
            else:
                subj_prefix = _extract_subject_and_modal(lead, full_context)
            if subj_prefix:
                res = _evaluate_clause_quote_source(
                    f"{subj_prefix} {active_core}", full_context,
                    allow_elliptic_ordinal=allow_elliptic,
                )
    while res and res["kind"] in _PLAYBACK_TRANSITIONS and c_idx > 0:
        c_idx -= 1
        head = _evaluate_clause_quote_source(
            contrast_parts[c_idx], full_context, allow_elliptic_ordinal=_elliptic_allowed(c_idx))
        res = _apply_playback_transition(head, res, full_context)
    while (res is None and c_idx > 0
           and not _clause_cancels_playback(active, allow_elliptic=allow_elliptic)
           and not _clause_has_live_override(active, full_context)):
        c_idx -= 1
        active = contrast_parts[c_idx]
        allow_elliptic = _elliptic_allowed(c_idx)
        res = _evaluate_clause_quote_source(
            active, full_context, allow_elliptic_ordinal=allow_elliptic,
        )
    if is_question:
        if (res is not None
                or re.search(rf"\b{_QUOTE_CONTENT_NP}\b", active, re.I)
                or (allow_elliptic and _ELLIPTIC_ORDINAL_NP_RE.search(active))):
            return {"kind": "unresolved"}
        return None
    return res


_EVENT_RETRACTION_RE = lazy_compile(
    r"(?:none of (?:it|that|this) (?:really |actually )?happened|"
    r"(?:it|that|this) (?:never (?:really |actually )?happened|did(?: not|n['’]t) (?:really |actually )?happen)|"
    r"(?:it|that|this) was (?:all |only |just )*(?:a dream|imagined))", re.I,
)
_DEVICE_LABEL_DESCRIPTION = lazy_compile(
    rf"its {_DEVICE_LABEL_NOUN_PAT} (?:reads|is|was) {_QUOTED_NAME_REFERENCE.pattern}", re.I,
)


def _split_coordinated_device_moves(sentences, context):
    """Fold a move and its coordinated action in source order, including after a shutdown."""
    clauses = []
    for idx, (sent, question) in enumerate(sentences):
        coord = _TRAILING_COORD_RE.search(sent)
        if not question and coord and (coord["conj"] or "then").casefold() in {"and", "then"}:
            left = sent[:coord.start()].strip()
            right = _LEADING_CONJUNCT_ADVERB_RE.sub("", coord["tail"].strip())
            # Keep a retracted scene together for the sentence-level retraction.
            following = sentences[idx + 1] if idx + 1 < len(sentences) else ("", False)
            if (_has_explicit_clause_subject(right) and not _EVENT_RETRACTION_RE.fullmatch(following[0])
                    and (_DEVICE_MOVE.fullmatch(left) or _DEVICE_MOVE.fullmatch(right))):
                first = _get_playback_transition(left, context)
                second = _get_playback_transition(right, context)
                if first and second and "moved" in {first["kind"], second["kind"]}:
                    clauses.extend(((left, False), (right, False)))
                    continue
        clauses.append((sent, question))
    return clauses


def _get_sibling_source_kind(context, tail):
    """Resolve the governing utterance and its compatibility with the following tag."""
    # Preserve terminal interrogative punctuation (`?`/`？`) before splitting sentences.
    nfc = _normalize_evidence_text(context).rstrip(".!:; \t\r\n")
    # This context is a single quoted span. An ornament separates its scenes
    # but supplies no new speaker. A separately closed speech has its own context.
    nfc = _SCENE_BREAK_RE.sub("\n", nfc)
    # Mask nested quotations so quoted claims inside a notice or sign cannot
    # override or cancel an asserted source outside those quotation marks.
    nfc = _mask_nested_quote_spans(nfc, keep_names=True)
    # Predicates and negations can only come from the outer clause. Preserve
    # a reference to each nominal operand so its words are available at the
    # NP boundary, even when a name or a printed title looks like a verb.
    clauses = _QUOTED_NAME_OPERAND.sub(lambda m: f"“#{m.start()}”", nfc)
    sentences = _split_coordinated_device_moves(_split_evidence_sentences_with_flags(clauses), nfc)
    if not sentences:
        return None
    # Within the adopted span, the governing upcoming-utterance source or
    # unresolved interrogative persists across unrelated listener, guest, or
    # ambient actions until explicit reassignment, playback cancellation, or
    # a genuine live speech override.
    res = None
    # The antecedent of the next pronoun can be the bound device, an
    # explicitly separate device, or unresolved among several objects.
    adjacent = _DeviceReferent(None)
    for idx, (sent, is_q) in enumerate(sentences):
        # An explicit retraction of the preceding scene denies its events.
        # Ignore the retracted sentence before it can replace the bound source.
        if res and idx + 1 < len(sentences):
            following, question = sentences[idx + 1]
            if not question and _EVENT_RETRACTION_RE.fullmatch(following):
                continue
        if _DREAM_SETTING_RE.search(sent):
            # Preserve an independently asserted contrast outside the dream.
            parts = _SOURCE_CONTRAST_RE.split(sent)
            sent = " but ".join(part for part in parts if not _is_dream_framed_delivery(part))
            if not sent:
                continue
        prev_sent = sentences[idx - 1][0] if idx > 0 else ""
        allow_elliptic = bool(prev_sent and _UPCOMING_QUOTE_HEAD_RE.search(prev_sent))
        if res and res.get("prospective") and not is_q and _is_speech_withdrawn(sent, res["np"], nfc):
            res = {"kind": "unresolved"}
        event = _evaluate_sentence_quote_source(sent, nfc, is_question=is_q, prev_sentence=prev_sent)
        if event and event.get("scheduled") and res and res["kind"] == "media":
            continue
        if event and event.get("prospective"):
            step = re.search(r"\bforward\s+to\s+speak\b", sent, re.I)
            if _is_speech_withdrawn(sent[step.end():] if step else sent, event["np"], nfc):
                event = {"kind": "unresolved"}
        if event and event["kind"] not in _PLAYBACK_TRANSITIONS:
            res = event
            adjacent = _DeviceReferent(None)
            if (event["kind"] in {"media", "cancelled"} and event.get("np")
                    and not _mentions_competing_device(sent, event["np"], nfc)):
                adjacent = _DeviceReferent(True)
            continue
        # A transition acts on the existing source. An ambiguous or unrelated
        # action cannot make a previously competing device disappear.
        if event:
            # A pronoun in the transition may follow a second device in the
            # same sentence ("the television flickered and Vera muted it").
            if event["np"] is None:
                lead, found, _ = sent.rpartition(event["clause"])
                adjacent = _get_device_adjacency(lead if found else sent, res, nfc, adjacent)
            elif res and res.get("np") and not event.get("location") and _is_bare_demonstrative(event["np"]):
                # "That radio" takes the same antecedent as "it" when the
                # clause just before it names a device of that kind.
                lead, found, _ = sent.rpartition(event["clause"])
                has_lead = found and lead.strip() and not _FRONTED_TIME_RE.fullmatch(lead.lstrip())
                activity = _get_activity_device(lead if has_lead else prev_sent, nfc)
                if activity and activity["np"] and (
                        activity["np"]["tokens"][-1].casefold() == event["np"]["tokens"][-1].casefold()):
                    if has_lead:
                        adjacent = _get_device_referent(res, activity, nfc, adjacent)
                    event = dict(event, demonstrative=True)
            before = res
            referent = None
            if res and res["kind"] in {"media", "cancelled"} and res.get("np"):
                referent = _get_device_referent(res, event, nfc, adjacent)
            res = _apply_playback_transition(res, event, nfc, referent=referent)
            if res is not before:
                adjacent = _DeviceReferent(None)
                if referent and res["kind"] in {"media", "cancelled"}:
                    adjacent = referent
                    if len(res.get("other_devices", ())) > len(before.get("other_devices", ())):
                        adjacent = _DeviceReferent(False, (len(res["other_devices"]) - 1,))
            elif referent and _mentions_competing_device(sent, res["np"], nfc):
                adjacent = referent
            continue
        if (res and res["kind"] in {"media", "cancelled"} and res.get("np")
                and not _DEVICE_LABEL_DESCRIPTION.fullmatch(sent)):
            rival = _get_other_device_description(sent, res) if not is_q else None
            if rival:
                res = dict(res, other_devices=res.get("other_devices", ()) + (rival,))
            adjacent = _get_device_adjacency(sent, res, nfc, adjacent) if not is_q else _DeviceReferent(None)
        if not is_q and (actor := _get_live_override_actor(sent, nfc)):
            # A completed live takeover binds its named actor; the tag is checked
            # against that actor below. A bare pronoun actor stays unbound.
            res = None
            if actor["tokens"][-1].casefold() not in _SUBJECT_PRONOUNS | _TAG_OBJECT_PRONOUNS:
                res = {"kind": "live", "np": actor}
            elif tail and (tag_words := _extract_mixed_sibling_tag_subject(tail)):
                if not _quote_source_matches_tag(actor, tag_words, nfc):
                    res = {"kind": "unresolved"}
            adjacent = _DeviceReferent(None)
        elif not is_q and _clause_cancels_playback(sent, allow_elliptic=allow_elliptic):
            res = None
            adjacent = _DeviceReferent(None)
        elif res and res["kind"] == "cancelled" and _RESTART_WORDING_RE.search(sent):
            activity = _RESUMED_PERSONAL_ACTIVITY_RE.fullmatch(_FRONTED_TIME_RE.sub("", sent))
            if not (activity and _is_positive_mixed_sibling_speaker(
                    activity["actor"].split(), nfc, is_physical_vocal_verb=False, has_human_voice_manner=False)):
                res = {"kind": "unresolved"}
                adjacent = _DeviceReferent(None)
    if res is None:
        return None
    if res["kind"] in {"media", "unresolved"}:
        return "conflict"
    if res["kind"] == "cancelled":
        # A verified shutdown leaves no competing source for the next tag.
        return "conflict" if res.get("possible_completion") else "cleared"
    if res["kind"] == "live" and tail:
        tag_words = _extract_mixed_sibling_tag_subject(tail)
        if tag_words and not _quote_source_matches_tag(res["np"], tag_words, nfc):
            return "conflict"
        return "live"
    return None


def _resolve_named_term_evidence(context, term_tokens):
    """Bind label and person evidence to the complete reporting name."""
    nfc = _normalize_evidence_text(context)
    name = r"\s+".join(re.escape(word) for word in term_tokens)
    name_at = re.compile(rf"{name}(?![\w'-])", re.IGNORECASE)

    if not _has_named_inanimate_evidence(nfc, term_tokens):
        return "live"

    # This relative clause explicitly assigns the upcoming question to its
    # carrier. A directive with no such link can describe unrelated reading.
    carrier = re.search(r"\bread the (?P<head>\w+),? whose next "
                        r"(?:line|words?) (?:is|are) (?:a |the )?question[.! ]*$",
                        nfc, re.I)
    if carrier and _matches_noun_set(carrier["head"], _LOCAL_OBJECT_ANCHOR_NOUNS):
        return "inanimate"

    name_pre_appos_re = re.compile(
        r"\b(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{_EVIDENCE_WORD_PAT})\s+(?P<term>{name})(?![\w'-])",
        re.IGNORECASE,
    )
    name_post_appos_re = re.compile(
        rf"\b(?P<term>{name}),\s*"
        r"(?:a|an|the|our|my|his|her|their)\s+"
        rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,2}}?)"
        rf"(?P<role>{_EVIDENCE_WORD_PAT})\s*,",
        re.IGNORECASE,
    )
    for clause in re.split(r"[.!?;]|\b(?:while|whereas|but)\b",
                           _mask_nested_quote_spans(nfc), flags=re.I):
        sent = clause.strip()
        named_subject = name_at.match(sent)
        if named_subject:
            predicate = sent[named_subject.end():].strip()
            override = re.fullmatch(
                r"(?:switch(?:es|ed)?|turn(?:s|ed)?|shut[s]?)\s+"
                r"(?:off\s+(?P<before>.+?)|(?P<after>.+?)\s+off)\s+and\s+"
                r"(?:ask(?:s|ed)?|pos(?:e|es|ed)|voic(?:e|es|ed))\s+"
                r"(?:his|her|their)\s+own\s+question(?:\s+instead)?", predicate, re.I)
            if override:
                obj = override["before"] or override["after"]
                if obj.casefold() == "it" or _is_inanimate_governing_np(
                        _extract_governing_np(obj), ""):
                    return "live"
        cleaned = _EPONYM_CLAUSE_STRIP_RE.sub("", sent)
        for pattern in (name_pre_appos_re, name_post_appos_re,
                        _LOCAL_HUMAN_REFLEXIVE_RE):
            for match in pattern.finditer(cleaned):
                if not _matches_named_evidence(match, name_at):
                    continue
                if "role" in match.groupdict():
                    role_word = match["role"]
                    mod_toks = _CLAUSE_TOKEN_RE.findall(match.group("mods") or "")
                    if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                           or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS) for m in mod_toks):
                        continue
                    if (not _matches_noun_set(role_word, _HUMAN_ROLE_NOUNS)
                            and _is_non_human_role_word(role_word, nfc)):
                        continue
                pred_start = (match.end() if pattern is name_post_appos_re
                              else name_at.match(cleaned, match.start("term")).end())
                predicate = cleaned[pred_start:]
                prefix = cleaned[:match.start()].rstrip()
                invited = re.search(r"\b(?:listen to|look for|speak (?:with|to))$", prefix, re.I)
                # A reporting name inside a depiction is not the grammatical
                # subject of an independent assertion of presence.
                subject = not prefix or prefix.casefold() in {"now", "then"}
                active = re.match(
                    rf"\s+(?:(?:herself|himself)\s+)?(?:is here|entered|{_EMBODIED_LIVE_VERBS_PAT})\b",
                    predicate, re.I)
                if (invited or (subject and active)) and not _DISTANT_PERSON_RE.search(predicate):
                    return "live"
    return "inanimate"


_ROLE_REPORT_LEAD_ADV_RE = lazy_compile(
    r"^(?:(?:then|now|instead|next|finally|meanwhile)\s*,?\s*)+",
    re.IGNORECASE,
)
_ROLE_REPORT_COMPETING_SPEECH_RE = lazy_compile(
    rf"\b(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|asking|say|says|said|saying|"
    r"speak|speaks|spoke|speaking|tell|tells|told|telling|"
    r"pose|poses|posed|utter|utters|uttered|voice|voices|voiced|"
    r"interject|interjects|interjected|chime\s+in|cut\s+in|break\s+in|pipe\s+up|"
    r"read\s+aloud|reads\s+aloud|read\s+out|reads\s+out)\b",
    re.IGNORECASE,
)
_ROLE_REPORT_QUOTE_NP = (
    rf"(?:(?:the|this)\s+(?:(?:next|following|upcoming)\s+)?(?:spoken\s+)?{_UPCOMING_QUOTE_HEAD}"
    rf"|(?:his|her|their)\s+own\s+{_UPCOMING_QUOTE_HEAD}"
    rf"|what\s+follows|it)"
)
_ROLE_REPORT_PERSONAL_PAT = (
    r"(?:(?:live\s+)?(?:in\s+person|face[- ]to[- ]face)|herself|himself|themselves|personally)"
)
_ROLE_REPORT_SUBJECT = (
    rf"(?P<subject>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,7}}?)"
    rf"(?:\s+(?:in|inside|within)\s+(?P<location>{_DEPICTION_LANDMARK_NP}))?"
)
_ROLE_REPORT_SPEAKER_RE = lazy_compile(
    rf"{_ROLE_REPORT_SUBJECT}"
    rf"(?:\s+(?P<outside>(?:outside|beside|near|in\s+front\s+of|across\s+from)\s+{_DEPICTION_LANDMARK_NP}))?",
    re.I,
)
_ROLE_PREDICATE_MODIFIER_RE = lazy_compile(
    rf"(?<!\S)(?:for\s+{_DURATION}|{_TAG_ADVERBIAL_PHRASE}|{_CONJUNCT_ADVERB}|{_DEGREE_MODIFIER})\Z", re.I,
)
_ROLE_REPORT_ADJUNCT = (
    rf"(?:during\s+{_ROLE_EVENT_NP}|without\s+(?:pausing|hesitation)"
    r"|with\s+(?:(?:great|obvious)\s+)?(?:care|delight))"
)
_ROLE_REPORT_ADJUNCT_RE = lazy_compile(rf"(?<!\S){_ROLE_REPORT_ADJUNCT}\Z", re.I)
_ROLE_REPORT_PREDICATE_RE = lazy_compile(
    r"(?<!\S)"
    r"(?:(?P<pre_personal>herself|himself|themselves)\s+)?"
    r"(?:(?P<modal>will|shall)\s+)?"
    r"(?:(?P<mid_personal>personally)\s+)?"
    r"(?:asks?|asked|poses?|posed|says?|said|speaks?|spoke|voices?|voiced)\s+"
    rf"(?:(?P<addressee>me|us|him|her|them)\s+)?{_ROLE_REPORT_QUOTE_NP}"
    r"(?:\s+to\s+(?:me|us|him|her|them))?"
    rf"(?:(?:,?\s+)(?P<personal>{_ROLE_REPORT_PERSONAL_PAT})"
    rf"(?:\s+{_ROLE_REPORT_PERSONAL_PAT})?)?"
    rf"(?:\s+(?P<adjunct>{_ROLE_REPORT_ADJUNCT}))?\Z",
    re.IGNORECASE,
)


_ROLE_REPORT_ACTIVITY_RE = lazy_compile(
    rf"(?:{_DEGREE_MODIFIER}\s+)*"
    rf"(?:(?:pointing|looking|gesturing|nodding|waving)\s+(?:at|to|towards?)|[^\W\d_]+ing)\s+"
    rf"{_DEPICTION_LANDMARK_NP}"
    rf"(?:\s+(?:at|beside|behind|in|inside|within|under|on|near)\s+{_DEPICTION_LANDMARK_NP}){{0,3}}"
    rf"(?:\s+{_LY_MODIFIER})*",
    re.I,
)


# A directed gesture takes a landmark as its object. Location modifiers
# inside that object do not locate the subject of a coordinated report.
_ROLE_DIRECTED_GESTURE_RE = lazy_compile(
    rf"{_ROLE_REPORT_SUBJECT}\s+(?:point(?:s|ed)?|gestur(?:e|es|ed)|"
    rf"look(?:s|ed)?|nod(?:s|ded)?|wav(?:e|es|ed))\s+(?:at|to|towards?)\s+"
    rf"{_DEPICTION_LANDMARK_NP}(?:\s+(?:in|inside|within|on)\s+{_DEPICTION_LANDMARK_NP})*",
    re.I,
)


_ROLE_OBJECT_LOCATION_RE = lazy_compile(rf"\b(?:in|inside|within)\s+(?P<landmark>{_DEPICTION_LANDMARK_NP})$", re.I)


def _get_governing_role_report(context):
    """Return the subject, location and personal evidence of the upcoming report."""
    nfc = _normalize_evidence_text(context or "").strip()
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(nfc) if part.strip()]
    if not sentences:
        return None
    simultaneous = []
    temporal_bodies = []
    main = sentences[-1]
    while fronted := _get_role_report_fronted_clause(main):
        conj_cf = re.sub(r"\s+", " ", fronted.group("conj").casefold())
        sub_body = fronted.group("sub_body").strip()
        if conj_cf in {"if", "unless", "even if"}:
            return None
        if conj_cf in {"before", "after"}:
            temporal_bodies.append(sub_body)
        if conj_cf in {"while", "whereas", "as"}:
            simultaneous.append(sub_body)
        main = fronted.group("main").strip()
    # A simultaneous observer can precede or follow the report. A competing
    # speech or playback action in that clause leaves attribution unresolved.
    main, *concurrent = re.split(r",?\s*\b(?:while|whereas)\s+", main, maxsplit=1, flags=re.I)
    if concurrent:
        simultaneous.append(concurrent[0].strip())
    for sub in simultaneous:
        if (_ROLE_REPORT_COMPETING_SPEECH_RE.search(sub)
                or _clause_has_explicit_media_source(sub, nfc)):
            return None
    clauses = _split_evidence_clauses(main)
    if not clauses:
        return None
    statement = _ROLE_REPORT_LEAD_ADV_RE.sub(
        "", re.sub(r"\s+", " ", clauses[-1]).strip().casefold()
    )
    report, *temporal = re.split(r",?\s+(?:before|after)\s+", statement, maxsplit=1)
    shared_subject_activity = bool(concurrent and _ROLE_REPORT_ACTIVITY_RE.fullmatch(concurrent[0]))
    if temporal:
        adjunct = temporal[0]
        if (_clause_has_explicit_media_source(adjunct, nfc)
                or _ROLE_REPORT_COMPETING_SPEECH_RE.search(adjunct)):
            return None
        shared_subject_activity = bool(_ROLE_REPORT_ACTIVITY_RE.fullmatch(adjunct))
        if not shared_subject_activity and not _is_pure_listener_clause(adjunct):
            return None
    first, conjunction, second = report.rpartition(" and ")
    gesture = _ROLE_DIRECTED_GESTURE_RE.fullmatch(first) if conjunction else None
    if gesture:
        if _NP_BOUNDARY_WORDS.intersection(gesture["subject"].split()[1:]):
            return None
        report = _ROLE_REPORT_LEAD_ADV_RE.sub("", second)
    # Locate the predicate first so its modifiers cannot become landmark words.
    match = _ROLE_REPORT_PREDICATE_RE.search(report)
    if not match:
        return None
    # A complete observer clause can locate its object in the artwork.
    # A separately named speaker addressing the listener in person then
    # supplies independent evidence, unless the speaker is also located there.
    observer_clause = first if gesture else ""
    if not observer_clause and len(clauses) >= 2:
        boundary = main[:main.rfind(clauses[-1])].rstrip()
        if re.search(r"\band$", boundary, re.I):
            observer_clause = _ROLE_ASSERTION_TIME_RE.sub("", clauses[-2])
    observer = gesture or _ROLE_DIRECTED_GESTURE_RE.fullmatch(observer_clause)
    personal_observer = bool(
        match["addressee"] and not match["modal"] and observer and not observer["location"]
        and not _NP_BOUNDARY_WORDS.intersection(observer["subject"].casefold().split()[1:]))
    obj = (_ROLE_OBJECT_LOCATION_RE.search(observer_clause, observer.end("subject"))
           if personal_observer else None)
    external_observer = bool(obj and _is_role_artwork_landmark(obj["landmark"], sentences[:-1]))
    # Walk back from the actual verb phrase across modifying words. The
    # remaining source span contains only the speaker and its location.
    subject_end = max(0, match.start() - 1)
    # Only detach an event phrase immediately before the asserted verb.
    # Walking past another modifier can lose a denial or a qualification.
    event = None
    if personal_observer:
        # Consume only a recognized manner of delivery after the event. A
        # modal, negation or evidential adverb still qualifies the report.
        delivery = re.search(rf"\s+{_CONJUNCT_ADVERB}$", report[:subject_end])
        edge = delivery.start() if delivery else subject_end
        event = _ROLE_REPORT_ADJUNCT_RE.search(report, 0, edge)
    if event:
        subject_end = max(0, event.start() - 1)
    while subject_end and not event:
        # The longest duration is "for a quarter of an hour". Limit
        # lookbehind to avoid rescanning the clause once per modifier.
        start = subject_end
        for _ in range(7):
            start = report.rfind(" ", 0, start)
            if start < 0:
                break
        modifier = _ROLE_PREDICATE_MODIFIER_RE.search(report, start + 1, subject_end)
        if not modifier:
            break
        if personal_observer and (modifier[0] == "never" or (
                modifier[0].endswith("ly")
                and not re.fullmatch(rf"{_CONJUNCT_ADVERB}|patiently", modifier[0], re.I))):
            break
        subject_end = max(0, modifier.start() - 1)
    speaker = _ROLE_REPORT_SPEAKER_RE.fullmatch(report, 0, subject_end)
    shared_subject = gesture and (
        subject_end == 0 or (speaker and speaker["subject"] in {"she", "he", "they"})
    )
    if not shared_subject and not speaker:
        return None
    subject = gesture["subject"] if shared_subject else speaker["subject"]
    location = speaker["location"] if speaker else None
    if not location and shared_subject:
        location = gesture["location"]
    outside = speaker["outside"] if speaker else None
    depicted_subject = False
    if outside or location:
        landmark = location or outside
        artwork = _is_role_artwork_landmark(landmark, sentences[:-1])
        if outside and not artwork:
            return None
        if location and not artwork:
            # A trailing PP may modify the speaker, landmark or report.
            # Each attachment still locates this speaker inside the artwork.
            nominal = re.split(r"\s+(?:without|during)\s+", location, maxsplit=1)[0]
            artwork = nominal != location and _is_role_artwork_landmark(nominal, sentences[:-1])
        depicted_subject = bool(location and artwork)
    # Only the matrix subject can supply the line addressed to the listener.
    # Questions and paragraph breaks end the scope of an identity assertion.
    local_context = re.split(r"[?？\r\n\u2028\u2029]", nfc)[-1]
    local_statements = [s.strip() for s in _SENTENCE_SPLIT_RE.split(local_context) if s.strip()]
    directed_report = bool(temporal_bodies and match["addressee"])
    return {
        **match.groupdict(),
        "subject": subject,
        "location": location,
        "outside": outside,
        "depicted_subject": depicted_subject,
        "preceding_statements": local_statements[:-1],
        "external_report": bool(outside or (external_observer and not location
                                    and (match["personal"] or match["adjunct"]
                                         or event or re.match(r"during\s+", main, re.I)))
                                or (shared_subject and match["personal"])),
        "personal_evidence": (directed_report or shared_subject_activity or external_observer or match["personal"]
                              or match["pre_personal"] or match["mid_personal"]),
    }


def _classify_speaker_subject(words, context="", *, allow_capitalized_det=True,
                              is_trailing=False):
    """Classify a reporting subject using structured NP parsing and referent-bound evidence."""
    if 3 <= len(words) <= 8 and "and" in words:
        split = words.index("and")
        parts = (words[:split], words[split + 1:])
        if all(_classify_speaker_subject(part, context, allow_capitalized_det=allow_capitalized_det,
                                         is_trailing=is_trailing) in {"human_role_np", "human_role_bare"}
               for part in parts):
            return "human_role_np"
        return "inanimate"
    words = _get_quantified_subject_words(words)
    if words is None:
        return "inanimate"
    parsed = _parse_subject_np(words, allow_capitalized_det=allow_capitalized_det)
    if not parsed:
        return None
    kind = parsed["kind"]
    if kind in {"pronoun", "inanimate", "unclassified_np", "unclassified_bare"}:
        return kind
    if kind in {"proper_name", "office_title_name"}:
        if _resolve_named_term_evidence(context, parsed["tokens"]) == "inanimate":
            return "inanimate"
        return kind
    if kind == "lowercase_unicode_name":
        if _resolve_named_term_evidence(context, parsed["tokens"]) == "inanimate":
            return "inanimate"
        return "lowercase_unicode_name"
    if kind == "bare_role":
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, parsed["head"], (), is_polysemous=False, is_trailing=is_trailing)
        return "inanimate" if (explicit_print or depicted) else "human_role_bare"
    if kind == "role_name_np":
        modifiers, head = parsed["modifiers"], parsed["head"]
        if (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                or _matches_noun_set(head, _INANIMATE_RECIPIENT_NOUNS)
                or _matches_noun_set(head, _MEDIA_DEVICE_ANCHORS)
                or _matches_noun_set(head, _DEPICTION_OBJECT_NOUNS)
                or head in _NUMBER_WORDS
                or any(_matches_noun_set(m, _NON_LIVE_MODIFIERS)
                       or _matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS)
                       or _matches_noun_set(m, _INANIMATE_RECIPIENT_NOUNS)
                       or _matches_noun_set(m, _MEDIA_DEVICE_ANCHORS)
                       or m == "zero"
                       for m in modifiers)):
            return "inanimate"
        human_stem = _canonical_role_stem(head, _HUMAN_ROLE_NOUNS)
        if human_stem is None:
            return "unclassified_np"
        report = None if is_trailing else _get_governing_role_report(context)
        if report and report["depicted_subject"]:
            return "inanimate"
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, human_stem, modifiers, is_polysemous=False, is_trailing=is_trailing)
        if depicted and not explicit_print and report and report["external_report"]:
            depicted = False
        if explicit_print or depicted:
            return "inanimate"
        if _resolve_named_term_evidence(context, parsed["name_tokens"]) == "inanimate":
            return "inanimate"
        return "human_role_np"

    # kind == "np"
    modifiers, head = parsed["modifiers"], parsed["head"]
    if (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or _matches_noun_set(head, _INANIMATE_RECIPIENT_NOUNS)
            or head in _NUMBER_WORDS):
        return "inanimate"

    report = None if is_trailing else _get_governing_role_report(context)
    if report and report["depicted_subject"]:
        return "inanimate"
    tag = " ".join(words).casefold()
    same_person = False
    if report and report["subject"] != tag:
        subject = report["subject"]
        other = subject.split()
        if (other[0] == parsed["det"] == "the" and len(other) >= 2
                and not _NP_BOUNDARY_WORDS.intersection(other[1:])):
            if _has_role_identity(report["preceding_statements"], subject, tag):
                same_person = _classify_speaker_subject(other, context) == "human_role_np"
                if not same_person:
                    return "inanimate"
            elif other[-1] != head or not _role_modifiers_match(modifiers, other[1:-1]):
                return "inanimate"
        if not same_person:
            report = None

    human_stem = _canonical_role_stem(head, _HUMAN_ROLE_NOUNS)
    if human_stem is not None:
        if any(_matches_noun_set(m, _NON_LIVE_MODIFIERS) or m == "zero" for m in modifiers):
            return "inanimate"
        explicit_print, depicted, _live = _resolve_role_referent_evidence(
            context, human_stem, modifiers, is_polysemous=False, is_trailing=is_trailing)
        if depicted and not explicit_print and report and report["external_report"]:
            depicted = False
        if explicit_print or depicted:
            return "inanimate"
        return "human_role_np"

    poly_stem = _canonical_role_stem(head, _POLYSEMOUS_SOURCE_NOUNS)
    if poly_stem is not None:
        if any(_matches_noun_set(m, _POLYSEMOUS_NON_LIVE_PREFIXES) or m == "zero"
               for m in modifiers):
            return "inanimate"
        explicit_print, depicted, live = _resolve_role_referent_evidence(
            context, poly_stem, modifiers, is_polysemous=True, is_trailing=is_trailing)
        # Explicit print/booklet evidence always outweighs weak modifiers.
        if explicit_print or depicted:
            return "inanimate"
        if any(_matches_noun_set(m, _LIVE_HUMAN_MODIFIERS) for m in modifiers) or live or same_person:
            return "human_role_np"
        return "polysemous_role"

    if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS)
           or _matches_noun_set(m, _INANIMATE_RECIPIENT_NOUNS)
           or _matches_noun_set(m, _NON_LIVE_MODIFIERS)
           or m in _NUMBER_WORDS
           for m in modifiers):
        return "inanimate"
    if not is_trailing:
        if report and report["personal_evidence"] and not _is_inanimate_governing_np(
                {"tokens": (*modifiers, head)}, context):
            printed, depicted, _ = _resolve_role_referent_evidence(
                context, head, modifiers, is_polysemous=False)
            if depicted and not printed and report["external_report"]:
                depicted = False
            if not printed and not depicted:
                return "human_role_np"
    return "unclassified_np"


def _classify_displayed_subject(words, trailing=""):
    kind = _classify_speaker_subject(
        words, trailing, allow_capitalized_det=False, is_trailing=True)
    if kind in {"pronoun", "human_role_np", "office_title_name"}:
        return "strict"
    if kind == "polysemous_role":
        return "polysemous_role"
    if kind == "proper_name":
        return "physical_only"
    return None


def _is_live_possessor(prefix, trailing="", *, allow_mediated_human=False):
    if not prefix or not _is_valid_np_words(prefix):
        return False
    norm_prefix = [_normalize_evidence_text(w) for w in prefix]
    if len(norm_prefix) == 1 and norm_prefix[0].casefold() in _POSSESSIVE_PRONOUNS:
        return True
    stem = _strip_possessive(norm_prefix[-1])
    if not stem:
        return False
    if (_matches_noun_set(stem, _INANIMATE_RECIPIENT_NOUNS)
            or _matches_noun_set(stem, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or stem.casefold() in _NUMBER_WORDS):
        return False
    if len(norm_prefix) >= 2 and norm_prefix[0].casefold() in _DISPLAYED_DETERMINERS:
        if len(norm_prefix) > 4:
            return False
        modifiers = tuple(w.casefold() for w in norm_prefix[1:-1])
        if not (all(_is_evidence_lower_word(w)
                    and not _matches_noun_set(w, _NON_LIVE_MODIFIERS)
                    for w in norm_prefix[1:-1])
                and _is_evidence_lower_word(stem)):
            return False
        human_stem = _canonical_role_stem(stem, _HUMAN_ROLE_NOUNS)
        if human_stem is not None:
            explicit_print, depicted, _live = _resolve_role_referent_evidence(
                trailing, human_stem, modifiers, is_polysemous=False, is_trailing=True)
            return not (explicit_print or depicted)
        mediated_stem = _canonical_role_stem(stem, _MEDIATED_HUMAN_RECIPIENTS)
        if mediated_stem is not None:
            if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS) for m in modifiers):
                return False
            return _resolve_addressee_presence(trailing, mediated_stem, modifiers,
                                               physical=allow_mediated_human)
        poly_stem = _canonical_role_stem(stem, _POLYSEMOUS_SOURCE_NOUNS)
        if allow_mediated_human and poly_stem is not None:
            if any(_matches_noun_set(m, _INANIMATE_WRITTEN_SOURCE_NOUNS) for m in modifiers):
                return False
            explicit_print, depicted, _live = _resolve_role_referent_evidence(
                trailing, poly_stem, modifiers, is_polysemous=True, is_trailing=True)
            return not (explicit_print or depicted)
        return False
    if not allow_mediated_human and _matches_noun_set(stem, _MEDIATED_HUMAN_RECIPIENTS):
        return False
    name_words = [*norm_prefix[:-1], stem]
    if not _is_valid_proper_name_words(name_words):
        return False
    return _resolve_named_term_evidence(trailing, name_words) != "inanimate"


def _classify_displayed_target(target_text, trailing=""):
    norm_target = _normalize_evidence_text(target_text)
    primary, *rest = norm_target.split(" and ", 1)
    if rest:
        coord = rest[0].split()
        if (not 2 <= len(coord) <= 5 or not _is_valid_np_words(coord)
                or (coord[0].casefold() not in _DISPLAYED_DETERMINERS
                    and _strip_possessive(coord[0]) is None)):
            return None
    words = primary.split()
    if not 2 <= len(words) <= 5 or not _is_valid_np_words(words):
        return None
    head = words[-1]
    if not _is_evidence_lower_word(head):
        return None
    prefix = words[:-1]
    if head in _PHYSICAL_FIXTURE_TARGETS:
        if len(prefix) == 1 and prefix[0].casefold() in {"a", "an", "that", "the", "this"}:
            return "physical"
        return None
    if head in _PHYSICAL_BODY_TARGETS:
        return "physical" if _is_live_possessor(prefix, trailing, allow_mediated_human=True) else None
    if head == "attention":
        return "attentive" if _is_live_possessor(prefix, trailing, allow_mediated_human=False) else None
    return "unknown"


def _is_positive_mixed_sibling_speaker(words, prior_context, *,
                                       is_physical_vocal_verb,
                                       has_human_voice_manner):
    subject_kind = _classify_speaker_subject(
        words, prior_context, allow_capitalized_det=True, is_trailing=False)
    if subject_kind in {
        "pronoun", "human_role_np", "human_role_bare",
        "office_title_name", "proper_name", "lowercase_unicode_name",
    }:
        return True
    if subject_kind == "polysemous_role":
        return is_physical_vocal_verb or has_human_voice_manner
    return False


def _is_standalone_sibling_tag(tail, context):
    """An independently asserted subject and speech verb ending the sentence."""
    verb = _SIBLING_TAG_VERB_RE.search(tail)
    if not verb or tail[verb.end():].strip() not in _SENTENCE_END:
        return False
    words = tail[:verb.start()].split()
    return bool(words and _is_positive_mixed_sibling_speaker(
        words, context, is_physical_vocal_verb=verb["verb"].casefold() in _PHYSICAL_VOCAL_VERBS,
        has_human_voice_manner=False))


def _is_mixed_sibling_reporting_tag(tail, prior_context=""):
    """True when `tail` opens with a positively evidenced human speech tag."""
    rest = _SIBLING_TAG_LEADING_PUNCT.sub("", _normalize_evidence_text(tail))
    dash = _DASH_TAG_INTRODUCER.match(rest)
    if dash:
        rest = rest[dash.end():]
    if not rest:
        return False
    inv = _SIBLING_TAG_VERB_FIRST_RE.match(rest)
    if inv:
        after = inv.group("after")
        if _PRINTED_MEDIUM_PHRASE_RE.search(after):
            return False
        clause = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(after, 1)[0].strip()
        words = _strip_leading_tag_adverb(clause).split()
        is_physical_vocal_verb = inv.group("verb").casefold() in _PHYSICAL_VOCAL_VERBS
        has_human_voice_manner = bool(_HUMAN_VOICE_MANNER_RE.search(after))
        if _is_positive_mixed_sibling_speaker(
                words, prior_context,
                is_physical_vocal_verb=is_physical_vocal_verb,
                has_human_voice_manner=has_human_voice_manner):
            return True
    verb = _SIBLING_TAG_VERB_RE.search(rest)
    if not verb or verb.start() == 0:
        return False
    after_verb = rest[verb.end():]
    if not _is_valid_tag_post_verb(after_verb):
        return False
    before = rest[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END for c in before):
        return False
    before = _SIBLING_TAG_INTERJECTION_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    before = _SIBLING_TAG_ADVERBIAL_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    is_physical_vocal_verb = verb.group("verb").casefold() in _PHYSICAL_VOCAL_VERBS
    has_human_voice_manner = bool(_HUMAN_VOICE_MANNER_RE.search(after_verb))
    return _is_positive_mixed_sibling_speaker(
        before.split(), prior_context,
        is_physical_vocal_verb=is_physical_vocal_verb,
        has_human_voice_manner=has_human_voice_manner)


def _is_unverified_reporting_clause(tail, prior_context=""):
    """True when a capitalized tail is a printed or unverified reporting clause."""
    tail_nfc = _normalize_evidence_text(tail)
    verb = _PRINTED_CLAUSE_VERB_RE.search(tail_nfc)
    if not verb or verb.start() == 0:
        return False
    before = tail_nfc[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END | {",", ";", ":"} for c in before):
        return False
    words = before.split()
    if not 1 <= len(words) <= 6:
        return False
    after = tail_nfc[verb.end():]
    if _PRINTED_MEDIUM_PHRASE_RE.search(after):
        return True
    subject_kind = _classify_speaker_subject(
        words, prior_context, allow_capitalized_det=True, is_trailing=False)
    if subject_kind == "inanimate":
        return True
    first_cf = words[0].casefold()
    is_det_or_quant = (
        first_cf in (_DISPLAYED_DETERMINERS | {"its"} | _PREDET_QUANTIFIERS | _POSTDET_QUANTIFIERS)
        or first_cf in _NUMBER_WORDS
        or (words[0].isascii() and words[0].isdigit())
    )
    if len(words) >= 2 and is_det_or_quant:
        if (_PRINTED_NON_ACTION_VERB_RE.fullmatch(verb.group("verb"))
                and subject_kind != "human_role_np"
                and _is_valid_tag_post_verb(after)):
            return True
    if all(_is_evidence_upper_initial(w) for w in words):
        if any(_matches_noun_set(w, _WRITTEN_SOURCE_NOUNS)
               or w.casefold().rstrip(".") in _NUMBER_WORDS
               for w in words):
            return True
    return False
