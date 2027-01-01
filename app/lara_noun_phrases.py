"""Read words, names and noun phrases in the text around a quotation.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
import unicodedata
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile
from qwen_align import DOTTED_TITLE_PREFIXES

from roxy_quote_vocabulary import (
    _CLAUSE_TOKEN_RE,
    _CLAUSE_VERB_STOP_RE,
    _DEVICE_LABEL_NOUN_PAT,
    _DISPLAYED_DETERMINERS,
    _EVIDENCE_WORD_PAT,
    _INANIMATE_RECIPIENT_NOUNS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _IRREGULAR_HUMAN_PLURALS,
    _LISTENER_DIRECT_VP_PAT,
    _LISTENER_POSTURE_VP_PAT,
    _LY_MODIFIER,
    _MEDIA_DEVICE_ANCHORS,
    _NON_LIVE_MODIFIERS,
    _NON_PERSON_NAME_WORDS,
    _NON_SUBJECT_TAG_WORDS,
    _NUMBER_WORDS,
    _OBSERVER_INACTION_VERB_PAT,
    _OBSERVER_NEG_AUX_PAT,
    _PERSONAL_PRONOUNS,
    _POLYSEMOUS_SOURCE_NOUNS,
    _POSTDET_QUANTIFIERS,
    _PREDET_QUANTIFIERS,
    _QUOTED_NAME_OPERAND,
    _QUOTED_NAME_REFERENCE,
    _SOURCE_PREP_STOPS,
    _TAG_ABBREVIATIONS,
    _UNRESOLVED_SOURCE_HEADS,
    _UNRESOLVED_SOURCE_MODS,
    _WRITTEN_SOURCE_NOUNS,
)
from roxy_alias_identity import _is_word_char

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


_DOTTED_SPEAKER_TITLES = DOTTED_TITLE_PREFIXES | _TAG_ABBREVIATIONS


def _is_valid_np_words(words):
    if not words:
        return False
    for word in words:
        nfc = _normalize_evidence_text(word)
        if not _is_evidence_word(nfc, allow_period=True, allow_possessive=True):
            return False
        if nfc.endswith(".") and nfc[:-1].casefold() not in _DOTTED_SPEAKER_TITLES:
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
        if word.endswith(".") and bare_cf not in _DOTTED_SPEAKER_TITLES:
            return False
        if (_matches_noun_set(bare_cf, _WRITTEN_SOURCE_NOUNS)
                or bare_cf in _NUMBER_WORDS
                or (len(bare) == 1 and len(norm_words) > 1 and not word.endswith("."))):
            return False
    return not all(word.endswith(".") for word in norm_words)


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


def _context_labels_noun_as_object(context, noun_cf):
    """True when `context` explicitly labels/marks `noun_cf` as an object."""
    for match in _LOCAL_LABELED_OBJECT_RE.finditer(context):
        if (match["naming"].casefold() in {"named", "called", "known as"}
                and _matches_noun_set(match["kind"], _HUMAN_ROLE_NOUNS)):
            continue
        if _canonical_role_stem(match.group("kind"), {noun_cf}) is not None:
            return True
    return False
