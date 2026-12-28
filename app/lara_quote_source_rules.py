"""Decide whether a clause gives a quotation a live speaker or an inanimate source.

These functions call each other in a cycle, so they stay in one module.
Part of the roxy_quote_source_evidence split (#4403).
"""

import re
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)

from roxy_quote_vocabulary import (
    _CLAUSE_TOKEN_RE,
    _CLAUSE_VERB_STOP_RE,
    _CONJUNCT_ADVERB,
    _DISPLAYED_DETERMINERS,
    _DISTANT_PERSON_RE,
    _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE,
    _EMBODIED_LIVE_VERBS_PAT,
    _EPISTEMIC_UNCERTAINTY_ADVERB_RE,
    _EPONYM_CLAUSE_STRIP_RE,
    _EVIDENCE_WORD_PAT,
    _FRONTED_SUBORDINATE_RE,
    _HUMAN_AGENT_SUBJECT_WORDS,
    _INANIMATE_DELIVERY_ACTIVE_RE,
    _INANIMATE_RECIPIENT_NOUNS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _INTENTION_VERB_PAT,
    _LISTENER_NEGATION_RE,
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
    _OWN_UTTERANCE_PAT,
    _PERSONAL_PRONOUNS,
    _PLAYBACK_ACTIVE_RE,
    _PLAYBACK_CANCEL_RE,
    _PLAYBACK_NEGATION_RE,
    _POLYSEMOUS_NON_LIVE_PREFIXES,
    _POLYSEMOUS_SOURCE_NOUNS,
    _QUOTED_NAME_REFERENCE,
    _REPORTING_VERBS,
    _ROLE_ASSERTION_TIME_RE,
    _SENTENCE_SPLIT_RE,
    _SOURCE_PREP_STOPS,
    _SUBJECT_MODAL_RE,
    _TAG_OBJECT_PRONOUNS,
    _UNRESOLVED_SOURCE_HEADS,
    _UNRESOLVED_SOURCE_MODS,
)
from roxy_speaker_phrases import (
    _clause_negates_upcoming_source,
    _context_labels_noun_as_object,
    _extract_clause_subject_np,
    _extract_governing_np,
    _extract_trailing_np,
    _get_quantified_subject_words,
    _get_role_report_fronted_clause,
    _has_asserted_cancel_action,
    _has_epistemic_uncertainty,
    _has_explicit_clause_subject,
    _has_named_inanimate_evidence,
    _has_role_identity,
    _is_context_attested_human_role,
    _is_evidence_lower_word,
    _is_evidence_upper_initial,
    _is_non_human_role_word,
    _is_pure_listener_vp,
    _is_role_artwork_landmark,
    _is_valid_device_label_words,
    _is_valid_listener_tail,
    _is_valid_proper_name_words,
    _mask_nested_quote_spans,
    _matches_named_evidence,
    _matches_noun_set,
    _normalize_evidence_text,
    _parse_subject_np,
    _resolve_role_referent_evidence,
    _role_modifiers_match,
    _split_appositive_role_name,
    _split_evidence_clauses,
    _split_evidence_sentences_with_spans,
    _strip_emphatic_reflexive,
    _strip_possessive,
)
from lara_quote_source_patterns import (
    _COMPLETED_DELIVERY_LEAD_RE,
    _DELIVERY_PASSIVE_SOURCE_RE,
    _DEVICE_IN_PLACE,
    _DEVICE_LOCATION_MODIFIERS,
    _DEVICE_MOVE,
    _DEVICE_RESTART_ACTIVE,
    _DEVICE_RESUMED,
    _DEVICE_STOPPED,
    _DISTINCT_DEVICE_WORDS,
    _ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE,
    _ELLIPTIC_MEDIA_ORIGIN_RE,
    _ELLIPTIC_PLAYBACK_ACTIVE_RE,
    _FACTUAL_SUBORDINATE_CONJS,
    _FRONTED_TIME_RE,
    _HANDOFF_BEFORE_DELIVERY_RE,
    _HANDOFF_VERB_RE,
    _HEARER_FOR_ADJUNCT_RE,
    _LEADING_COMMA_ADJUNCT_RE,
    _LEADING_CONJUNCT_ADVERB_RE,
    _LISTENER_CLAUSE_SPLIT_RE,
    _LOCAL_HUMAN_REFLEXIVE_RE,
    _LOCAL_NEG_IN_CLAUSE_RE,
    _MEDIA_ORIGIN_RE,
    _MEDIA_SURFACE_RE,
    _OBSERVER_NEGATED_INACTION_RE,
    _PICTURED_QUOTE,
    _PLAYBACK_PASSIVE_RE,
    _PLAYBACK_RELATIVE_RE,
    _PURE_LISTENER_ACTION_RE,
    _QUOTE_CONTENT_NP_START_RE,
    _RELATIVE_SOURCE_BODY_RE,
    _RELATIVE_SOURCE_CLAUSE_RE,
    _RELATIVE_SUBJECT_PREFIX_RE,
    _ROLE_DIRECTED_GESTURE_RE,
    _ROLE_OBJECT_LOCATION_RE,
    _ROLE_PREDICATE_MODIFIER_RE,
    _ROLE_REPORT_ACTIVITY_RE,
    _ROLE_REPORT_ADJUNCT_RE,
    _ROLE_REPORT_COMPETING_SPEECH_RE,
    _ROLE_REPORT_LEAD_ADV_RE,
    _ROLE_REPORT_PREDICATE_RE,
    _ROLE_REPORT_SPEAKER_RE,
    _SCHEDULED_DELIVERY_RE,
    _SHUTDOWN_ACTIVE,
    _SHUTDOWN_PASSIVE,
    _SPEAKING_STEP,
    _SUBJECT_NEGATION_RE,
    _TRAILING_CONCESSION_RE,
    _TRAILING_COORD_RE,
    _UPCOMING_QUOTE_HEAD_RE,
)
from lara_playback_devices import _PLAYBACK_TRANSITIONS, _apply_playback_transition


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


def _clause_has_live_override(clause, full_context):
    """True when a human-subject clause explicitly interrupts or overrides playback with live speech."""
    return _get_live_override_actor(clause, full_context) is not None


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
