"""Tell a person in a picture, a text or a recording from a person in the scene.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
from english_noun_heads import (
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    _CLAUSE_TOKEN_RE,
    _CO_PRESENCE_MODIFIERS,
    _DEPICTION_LANDMARK_NP,
    _DISPLAYED_DETERMINERS,
    _DISTANT_PERSON_RE,
    _EMBODIED_LIVE_VERBS_PAT,
    _EPONYM_CLAUSE_STRIP_RE,
    _EVIDENCE_WORD_PAT,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _LISTENER_DIRECT_VP_PAT,
    _LIVE_HUMAN_MODIFIERS,
    _LOCAL_OBJECT_ANCHOR_NOUNS,
    _MEDIA_DEVICE_ANCHORS,
    _NON_LIVE_MODIFIERS,
    _NP_BOUNDARY_WORDS,
    _NUMBER_WORDS,
    _POLYSEMOUS_NON_LIVE_PREFIXES,
    _POSTDET_QUANTIFIERS,
    _POSTURE_VERBS_PAT,
    _PREDET_QUANTIFIERS,
    _SENTENCE_SPLIT_RE,
    _SOURCE_TAG_VERBS,
)
from lara_noun_phrases import (
    _RENDERING_SURFACE_PAT,
    _is_evidence_upper_initial,
    _is_non_human_role_word,
    _matches_noun_set,
    _normalize_evidence_text,
    _strip_possessive,
)

_VISUAL_SPEECH_CARRIER_PAT = (
    r"(?:speech\s+bubble|word\s+balloon|thought\s+bubble|dialogue\s+bubble|"
    r"caption|balloon|comic(?:\s+panel|\s+strip)?|cartoon|illustration|"
    r"drawing|portrait|picture|sketch|figurine|statue|carving|mural)"
)
_EXTERNAL_DEPICTION_CARRIER_PAT = (
    r"(?:portrait|picture|statue|figurine|carving|drawing|sketch|painting|mural)"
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
