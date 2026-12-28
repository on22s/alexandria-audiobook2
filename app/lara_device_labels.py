"""Tell a name written on a device, sign or surface from the name of a speaker.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
from english_noun_heads import (
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    QUOTE_MARKS,
    _CLAUSE_VERB_STOP_RE,
    _CONJUNCT_ADVERB,
    _DEVICE_IDENTITY_INTENSIFIERS,
    _DOUBLE_QUOTE_PAIRS,
    _EVIDENCE_WORD_PAT,
    _HUMAN_AGENT_SUBJECT_WORDS,
    _INTENTION_VERB_PAT,
    _MEDIA_DEVICE_ANCHORS,
    _MODAL_FUTURE_PAT,
    _NP_BOUNDARY_WORDS,
    _POLYSEMOUS_SOURCE_NOUNS,
    _QUOTED_NAME_OPERAND,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SOURCE_PREP_STOPS,
)
from lara_noun_phrases import (
    _CAUSATIVE_VERB_PAT,
    _DEVICE_NAMING_VERB_PAT,
    _LABEL_CODE_TOKEN_RE,
    _LABEL_TERM_START_PAT,
    _LOCAL_ACTIVE_USAGE_RE,
    _LOCAL_COPULAR_LABELED_OBJECT_RE,
    _LOCAL_DEICTIC_LABELED_OBJECT_RE,
    _LOCAL_DET_NON_ASCII_RE,
    _LOCAL_GLOSSED_OBJECT_RE,
    _LOCAL_HEAD_INSCRIBED_SURFACE_RE,
    _LOCAL_INSCRIBED_OBJECT_RE,
    _LOCAL_LABELED_OBJECT_RE,
    _LOCAL_META_WORD_RE,
    _LOCAL_PASSIVE_BE_SURFACE_RE,
    _LOCAL_POSSESSIVE_LABELED_OBJECT_RE,
    _has_non_ascii_letter,
    _is_evidence_lower_word,
    _is_evidence_upper_initial,
    _is_valid_device_label_words,
    _is_valid_proper_name_words,
    _matches_noun_set,
    _strip_possessive,
)
from lara_evidence_clauses import (
    _extract_clause_subject_np,
    _has_epistemic_uncertainty,
    _project_quote_evidence,
    _split_evidence_sentences_with_spans,
    _split_nested_quote_segments,
)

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
