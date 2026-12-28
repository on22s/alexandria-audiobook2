"""Decide whether a tag beside one quotation also names the source of the next one.

Part of the roxy_quote_source_evidence split (#4403).
"""

import re
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    _CONJUNCT_ADVERB,
    _DASH_TAG_INTRODUCER,
    _DISPLAYED_DETERMINERS,
    _DREAM_SETTING_RE,
    _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE,
    _ELLIPTIC_ORDINAL_NP_RE,
    _EVIDENCE_WORD_PAT,
    _GENDER_NOUN_PRONOUNS,
    _INANIMATE_DELIVERY_ACTIVE_RE,
    _INANIMATE_RECIPIENT_NOUNS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _MEDIA_DEVICE_ANCHORS,
    _NON_LIVE_MODIFIERS,
    _NUMBER_WORDS,
    _PERSONAL_PRONOUNS,
    _PLAYBACK_NEGATION_RE,
    _POLYSEMOUS_SOURCE_NOUNS,
    _POSTDET_QUANTIFIERS,
    _PREDET_QUANTIFIERS,
    _PRINTED_MEDIUM_PHRASE_RE,
    _PRONOUN_ANTECEDENT_RE,
    _QUOTED_NAME_OPERAND,
    _QUOTE_CONTENT_NP,
    _SCENE_BREAK_RE,
    _SENTENCE_END,
    _SENTENCE_SPLIT_RE,
    _SIBLING_TAG_ADVERBIAL_TAIL,
    _SIBLING_TAG_INV_SUBJECT_SPLIT,
    _SIBLING_TAG_LEADING_PUNCT,
    _SIBLING_TAG_VERB_FIRST_RE,
    _SIBLING_TAG_VERB_RE,
    _SUBJECT_PRONOUNS,
    _TAG_OBJECT_PRONOUNS,
    _WRITTEN_SOURCE_NOUNS,
)
from roxy_alias_identity import _SIBLING_TAG_INTERJECTION_TAIL
from roxy_speaker_phrases import (
    _context_links_role_and_name,
    _extract_clause_subject_np,
    _extract_mixed_sibling_tag_subject,
    _has_explicit_clause_subject,
    _has_role_identity,
    _has_role_identity_pairs,
    _is_dream_framed_delivery,
    _is_evidence_lower_word,
    _is_evidence_upper_initial,
    _is_only_other_participant,
    _is_valid_np_words,
    _is_valid_proper_name_words,
    _is_valid_tag_post_verb,
    _mask_nested_quote_spans,
    _matches_noun_set,
    _normalize_evidence_text,
    _resolve_addressee_presence,
    _resolve_role_referent_evidence,
    _role_phrases_compatible,
    _split_appositive_role_name,
    _split_evidence_sentences_with_spans,
    _strip_emphatic_reflexive,
    _strip_leading_tag_adverb,
    _strip_possessive,
)
from lara_quote_source_patterns import (
    _DEVICE_ACTIVITY,
    _DEVICE_LABEL_DESCRIPTION,
    _DEVICE_MOVE,
    _EVENT_RETRACTION_RE,
    _FRONTED_TIME_RE,
    _GENDER_PREDICATE_RE,
    _HUMAN_VOICE_MANNER_RE,
    _LEADING_CONJUNCT_ADVERB_RE,
    _LOCAL_NEG_IN_CLAUSE_RE,
    _MEDIATED_HUMAN_RECIPIENTS,
    _PERSONAL_ACTION_OBJECT_RE,
    _PERSONAL_GESTURE_RE,
    _PHYSICAL_BODY_TARGETS,
    _PHYSICAL_FIXTURE_TARGETS,
    _PHYSICAL_VOCAL_VERBS,
    _POSSESSIVE_PRONOUNS,
    _PRINTED_CLAUSE_VERB_RE,
    _PRINTED_NON_ACTION_VERB_RE,
    _RESTART_WORDING_RE,
    _RESUMED_PERSONAL_ACTIVITY_RE,
    _SOURCE_CONTRAST_RE,
    _SPEECH_WITHDRAWAL_RE,
    _TRAILING_COORD_RE,
    _UPCOMING_QUOTE_HEAD_RE,
    _WITHDRAWAL_SUBJECT_SPLIT_RE,
)
from lara_playback_devices import (
    _DeviceReferent,
    _PLAYBACK_TRANSITIONS,
    _apply_playback_transition,
    _get_device_referent,
    _get_other_device_description,
    _is_bare_demonstrative,
    _is_same_playback_device,
)
from lara_quote_source_rules import (
    _classify_explicit_quote_source_arg,
    _classify_role_tokens,
    _classify_speaker_subject,
    _clause_cancels_playback,
    _clause_has_live_override,
    _evaluate_clause_quote_source,
    _extract_subject_and_modal,
    _get_coordinated_delivery_subject,
    _get_device_event_target,
    _get_live_override_actor,
    _get_playback_transition,
    _is_inanimate_clause_subject,
    _is_inanimate_governing_np,
    _is_positive_mixed_sibling_speaker,
    _resolve_named_term_evidence,
    _split_evidence_sentences_with_flags,
)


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
