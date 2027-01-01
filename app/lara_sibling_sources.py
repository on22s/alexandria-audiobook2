"""Decide whether a tag beside one quotation also names the source of the next one.

Part of the roxy_quote_source_evidence split (#4403).
"""

import re
from typing import NamedTuple
from english_noun_heads import (
    DEPICTION_OBJECT_NOUNS as _DEPICTION_OBJECT_NOUNS,
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from dialogue_spans import BLANK_LINE as _BLANK_LINE
from lara_auto_asides import _is_auto_sentence_dot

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
    _TAG_ABBREVIATIONS,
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
    _PassageIdentityState,
    _UNIQUE_PERSON_RE,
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
    _DISTINCT_DEVICE_WORDS,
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
    _split_device_room,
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


class _PronounEvidence(NamedTuple):
    """One third-person pronoun link recorded during the ordered passage scan (#2622)."""

    words: tuple[str, ...]
    pronoun: str
    continuation: str | None
    direct: bool
    prior_bystanders: frozenset[str] = frozenset()


class _PassageAttributionRecord:
    """Unified passage-level attribution state across playback, pronouns, and names (#2622)."""

    __slots__ = (
        "nfc",
        "statements",
        "identity_state",
        "pronoun_links",
        "mentioned_people",
        "direct_pronouns_by_person",
        "source",
        "adjacent",
    )

    def __init__(self, nfc, statements, identity_state, pronoun_links, mentioned_people,
                 direct_pronouns_by_person, source, adjacent):
        self.nfc = nfc
        self.statements = statements
        self.identity_state = identity_state
        self.pronoun_links = pronoun_links
        self.mentioned_people = mentioned_people
        self.direct_pronouns_by_person = direct_pronouns_by_person
        self.source = source
        self.adjacent = adjacent


def _extract_valid_person_words(subject_text, context):
    words = subject_text.split()
    if not words:
        return None
    core = words[1:] if words[0].casefold() in _DISPLAYED_DETERMINERS else words
    if not core or core[0].casefold() in _SUBJECT_PRONOUNS:
        return None
    role, name = _split_appositive_role_name(core)
    if (_is_valid_proper_name_words(core)
            or (name and words[0].casefold() in _DISPLAYED_DETERMINERS
                and _classify_role_tokens(role, context) == "live")):
        return words
    return None


def _is_speech_withdrawn(text, actor_np, context, *, passage_record=None):
    """True when `text` asserts that this prospective speaker, or possibly them, stays silent."""
    for match in _SPEECH_WITHDRAWAL_RE.finditer(text):
        local = _WITHDRAWAL_SUBJECT_SPLIT_RE.split(text[:match.start()])[-1]
        if _LOCAL_NEG_IN_CLAUSE_RE.search(local):
            continue
        words = [w for w in local.split() if not re.fullmatch(
            rf"{_CONJUNCT_ADVERB}|[a-z]+ly|instead|finally|eventually|ultimately", w, re.I)]
        subject = _extract_clause_subject_np(" ".join(words), context) if words else None
        if not subject or not subject["tokens"]:
            return True
        if subject["tokens"][-1].casefold() in _SUBJECT_PRONOUNS:
            withdraw_pronoun = subject["tokens"][-1].casefold()
            if (passage_record is not None and withdraw_pronoun in {"he", "she", "they"}
                    and actor_np and actor_np.get("tokens")):
                actor_direct = set()
                other_direct_for_pronoun = False
                for link in passage_record.pronoun_links:
                    if not link.direct:
                        continue
                    if _quote_source_matches_tag(actor_np, list(link.words), context,
                                                 passage_record=passage_record):
                        actor_direct.add(link.pronoun)
                    elif link.pronoun == withdraw_pronoun:
                        other_direct_for_pronoun = True
                for pron in ("he", "she", "they"):
                    for owner_label in passage_record.identity_state.get_direct_pronoun_owners(pron):
                        owner_words = owner_label.split()
                        if not owner_words:
                            continue
                        if _quote_source_matches_tag(actor_np, owner_words, context,
                                                     passage_record=passage_record):
                            actor_direct.add(pron)
                        elif pron == withdraw_pronoun:
                            other_direct_for_pronoun = True
                if actor_direct and withdraw_pronoun not in actor_direct and other_direct_for_pronoun:
                    continue
            return True
        if _quote_source_matches_tag(actor_np, words, context, passage_record=passage_record):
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


def _mentions_bound_device(sentence, source_np, context):
    """True when `sentence` also names or refers back to the bound playback device."""
    if not source_np or not source_np.get("tokens"):
        return False
    if re.search(
        r"\b(?:beside|near|by|behind|opposite|against|facing|above|below|under|beneath|"
        r"next\s+to|across\s+from|in\s+front\s+of|close\s+to|alongside|"
        r"on\s+top\s+of|(?:wired|connected|attached|linked)\s+to|plugged\s+into)\s+it\b",
        sentence,
        re.I,
    ):
        return True
    src_words = tuple(w.casefold() for w in source_np["tokens"])
    src_head = src_words[-1]
    src_poss_owner = _strip_possessive(src_words[0]) if len(src_words) >= 2 else None
    src_det = (source_np.get("det") or "").casefold()
    src_is_possessive = bool(src_poss_owner) or src_det in _POSSESSIVE_PRONOUNS
    _, src_room = _split_device_room(src_words[1:-1] if src_poss_owner else src_words[:-1])
    words = re.findall(r"[\w'’-]+", sentence)
    for index, word in enumerate(words):
        if (word.casefold() in {"playback", "recording"}
                or not (_matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
                        or _matches_noun_set(word, _DEPICTION_OBJECT_NOUNS))):
            continue
        start = index
        while (
            start > 0
            and index - start < 4
            and words[start - 1].casefold() not in _DISPLAYED_DETERMINERS
            and not _matches_noun_set(words[start - 1], _MEDIA_DEVICE_ANCHORS)
            and not _matches_noun_set(words[start - 1], _DEPICTION_OBJECT_NOUNS)
        ):
            start -= 1
            if _strip_possessive(words[start].casefold()):
                break
        det = (
            words[start - 1].casefold()
            if start > 0 and words[start - 1].casefold() in _DISPLAYED_DETERMINERS
            else None
        )
        if det in {"a", "an", "another"} or (
            start < index and words[start].casefold() in _DISTINCT_DEVICE_WORDS
        ):
            continue
        for cut in range(start, index + 1):
            mention_words = tuple(w.casefold() for w in words[cut:index + 1])
            mention_owner = _strip_possessive(mention_words[0]) if len(mention_words) >= 2 else None
            if src_poss_owner and mention_owner:
                if mention_owner == src_poss_owner and mention_words[-1] == src_head:
                    poss_mods = mention_words[1:-1]
                    _, poss_room = _split_device_room(poss_mods)
                    if not (poss_room and src_room and poss_room != src_room) and not (
                        set(poss_mods) & _DISTINCT_DEVICE_WORDS
                    ):
                        return True
                continue
            mention = {"det": det, "tokens": words[cut:index + 1]}
            if _is_same_playback_device(source_np, mention, context):
                return True
        if word.casefold() == src_head:
            mods = tuple(w.casefold() for w in words[start:index])
            if det in {"the", "that", "this", "its"}:
                _, mention_room = _split_device_room(mods)
                if not (mention_room and src_room and mention_room != src_room) and not (
                    set(mods) & _DISTINCT_DEVICE_WORDS
                ):
                    return True
            elif src_is_possessive and det in _POSSESSIVE_PRONOUNS and not (
                set(mods) & _DISTINCT_DEVICE_WORDS
            ):
                return True
    return False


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


def _collect_pronoun_evidence_step(i, sentences, context, links, mentioned_people, known_pronouns,
                                   identity_state=None):
    """Advance pronoun and bystander tracking for sentence ``i`` in one ordered pass."""
    start, sent, question = sentences[i]
    if question:
        return
    gesture = _PERSONAL_GESTURE_RE.fullmatch(sent)
    gender = _GENDER_PREDICATE_RE.fullmatch(sent)
    continuation = None
    direct = False
    prior_bystanders = frozenset()
    if gesture:
        subject = gesture["subject"]
        pronoun = {"her": "she", "his": "he", "their": "they"}[gesture["possessive"].casefold()]
        direct = True
    elif gender:
        subject = gender["subject"]
        pronoun = _GENDER_NOUN_PRONOUNS[gender["noun"].casefold()]
        direct = True
    else:
        action = _PRONOUN_ANTECEDENT_RE.fullmatch(sent)
        if not action:
            unique = _UNIQUE_PERSON_RE.fullmatch(sent)
            if unique:
                u_words = _extract_valid_person_words(unique["subject"], context)
                if u_words:
                    key = " ".join(u_words).casefold()
                    pron = _GENDER_NOUN_PRONOUNS[unique["noun"].casefold()]
                    mentioned_people[key] = tuple(u_words)
                    known_pronouns.setdefault(key, set()).add(pron)
                    if identity_state is not None:
                        identity_state.record_direct_pronoun(key, pron)
            return
        subject = action["subject"]
        place = action["place"]
        valid_place = not place or (_is_evidence_lower_word(place) and not _matches_noun_set(place, _HUMAN_ROLE_NOUNS))
        subj_words = _extract_valid_person_words(subject, context) if valid_place else None
        subj_key = " ".join(subj_words).casefold() if subj_words else None
        if subj_key is not None:
            # Record bystander presence even when no pronoun follows this sentence.
            prior_snapshot = dict(mentioned_people)
            mentioned_people[subj_key] = tuple(subj_words)
        else:
            return
        if i + 1 == len(sentences):
            return
        next_start, following, next_question = sentences[i + 1]
        if next_start < start + len(sent):
            return
        boundary = context[start + len(sent):next_start]
        if (any(mark in boundary for mark in ("\n", "\r", "\u2028", "\u2029"))
                or any(ch.isalnum() for ch in boundary)):
            return
        pronoun = following.split()[0].casefold()
        if next_question or pronoun not in {"he", "she", "they"}:
            return
        continuation = following
        directed = _PERSONAL_ACTION_OBJECT_RE.fullmatch(following)
        recipient = directed["object"].casefold() if directed else ""
        object_form = {"her": "she", "him": "he", "them": "they"}.get(recipient)
        if object_form and object_form != pronoun:
            # In a two-person introduction the unique subject leaves the
            # other participant as the recipient. Extra participants break
            # that inference. Direct object-referent evidence takes priority.
            previous = {tuple(word.casefold() for word in link.words)
                        for link in links if link.pronoun == object_form}
            if tuple(subject.casefold().split()) in previous:
                return
            if not previous and _is_only_other_participant(sentences[:i], subject, pronoun):
                pronoun, continuation, direct = object_form, None, True
        if not direct:
            compatible_bystanders = set()
            for other_key in prior_snapshot:
                if other_key == subj_key:
                    continue
                other_prons = known_pronouns.get(other_key)
                if not other_prons or pronoun in other_prons:
                    compatible_bystanders.add(other_key)
            prior_bystanders = frozenset(compatible_bystanders)
    words = _extract_valid_person_words(subject, context)
    if not words:
        return
    subj_key = " ".join(words).casefold()
    mentioned_people[subj_key] = tuple(words)
    if direct:
        known_pronouns.setdefault(subj_key, set()).add(pronoun)
        if identity_state is not None:
            identity_state.record_direct_pronoun(subj_key, pronoun)
    elif not prior_bystanders:
        known_pronouns.setdefault(subj_key, set()).add(pronoun)
    else:
        action = _PERSONAL_ACTION_OBJECT_RE.fullmatch(continuation) if continuation else None
        recipient = action["object"].casefold() if action else ""
        if recipient and prior_bystanders == {recipient}:
            known_pronouns.setdefault(subj_key, set()).add(pronoun)
    links.append(_PronounEvidence(tuple(words), pronoun, continuation, direct, prior_bystanders))


def _get_pronoun_links(context):
    """Named people tied to a third-person pronoun, in source order.

    Each link carries the subject, pronoun and optional following clause. A gesture
    or gendered predicate is direct; an adjacent continuation is only salience.
    """
    links = []
    mentioned_people = {}
    known_pronouns = {}
    sentences = _split_evidence_sentences_with_spans(context)
    for i in range(len(sentences)):
        _collect_pronoun_evidence_step(i, sentences, context, links, mentioned_people, known_pronouns)
    return [(list(item.words), item.pronoun, item.continuation) for item in links]


def _is_pronoun_for_source(source_np, pronoun, context, *, passage_record=None):
    """Check the source's own pronoun evidence and competing antecedents."""
    if passage_record is not None:
        evidence = passage_record.pronoun_links
    else:
        evidence = []
        mentioned_people = {}
        known_pronouns = {}
        sentences = _split_evidence_sentences_with_spans(context)
        for i in range(len(sentences)):
            _collect_pronoun_evidence_step(i, sentences, context, evidence, mentioned_people, known_pronouns)
    own_direct, own_prox, others = set(), set(), set()
    previous_subjects = {}
    contested = False
    for link in evidence:
        words = list(link.words)
        linked = link.pronoun
        continuation = link.continuation
        subject = " ".join(words).casefold()
        rivals = (previous_subjects.setdefault(linked, set()) | set(link.prior_bystanders)) - {subject}
        if not _quote_source_matches_tag(source_np, words, context, passage_record=passage_record):
            others.add(linked)
        elif link.direct:
            own_direct.add(linked)
        elif continuation and rivals:
            # In "He nodded to Nils", Nils is the object and cannot also
            # be this clause's subject. A bare "He nodded" cannot decide
            # while another compatible bystander is present.
            action = _PERSONAL_ACTION_OBJECT_RE.fullmatch(continuation)
            recipient = action["object"].casefold() if action else ""
            if recipient and rivals == {recipient}:
                own_prox.add(linked)
            else:
                contested = True
        else:
            own_prox.add(linked)
        previous_subjects[linked].add(subject)
    if own_direct:
        return own_direct == {pronoun}
    if own_prox:
        return own_prox == {pronoun}
    return not contested and pronoun not in others


def _quote_source_matches_tag(source_np, tag_words, nfc, *, passage_record=None):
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
        return pronoun not in {"he", "she", "they"} or _is_pronoun_for_source(
            source_np, pronoun, nfc, passage_record=passage_record,
        )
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

    identity_state = passage_record.identity_state if passage_record is not None else None

    def _statements():
        if passage_record is not None:
            return passage_record.statements
        return [sent for sent, question in _split_evidence_sentences_with_flags(nfc) if not question]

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
        statements = _statements()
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
        return _has_role_identity_pairs(statements, positive_pairs, denial_pairs, passage_state=identity_state)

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
        statements = _statements()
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
        return _has_role_identity_pairs(statements, positive_pairs, positive_pairs, passage_state=identity_state)

    if src_is_name and tag_is_name:
        statements = _statements()
        pair = [(" ".join(src_cf), " ".join(tag_cf))]
        return _has_role_identity_pairs(statements, pair, pair, passage_state=identity_state)

    if (src_name and tag_is_role and tag_det == "the") or (tag_name and src_is_role and source_np["det"] == "the"):
        rn_role, rn_name = (src_role, src_name) if src_name else (tag_role, tag_name)
        other_role = "the " + " ".join(tag_cf if src_name else src_cf)
        rn_role_str = "the " + " ".join(rn_role)
        rn_full = f"{rn_role_str} {' '.join(rn_name)}"
        statements = _statements()
        return _has_role_identity_pairs(
            statements,
            [(rn_full, other_role)],
            [(rn_full, other_role), (rn_role_str, other_role)],
            passage_state=identity_state,
        )

    if src_is_role and tag_is_name:
        if _context_links_role_and_name(nfc, src_toks, tag_core):
            return True
        if source_np["det"] == "the":
            statements = _statements()
            pair = [(f"the {' '.join(src_cf)}", " ".join(tag_cf))]
            return _has_role_identity_pairs(statements, pair, pair, passage_state=identity_state)
        return False
    if tag_is_role and src_is_name:
        if _context_links_role_and_name(nfc, tag_core, src_toks):
            return True
        if tag_det == "the":
            statements = _statements()
            pair = [(f"the {' '.join(tag_cf)}", " ".join(src_cf))]
            return _has_role_identity_pairs(statements, pair, pair, passage_state=identity_state)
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


def _build_passage_attribution_record(context, *, tail=""):
    """Build one ordered passage-level attribution record across playback, pronouns, and names (#2622)."""
    # Preserve terminal interrogative punctuation (`?`/`？`) before splitting sentences.
    nfc = _normalize_evidence_text(context).rstrip(".!:; \t\r\n")
    # This context is a single quoted span. An ornament separates its scenes
    # but supplies no new speaker. A separately closed speech has its own context.
    nfc = _SCENE_BREAK_RE.sub("\n", nfc)
    # Mask nested quotations so quoted claims inside a notice or sign cannot
    # override or cancel an asserted source outside those quotation marks.
    nfc = _mask_nested_quote_spans(nfc, keep_names=True)
    raw_sentences = _split_evidence_sentences_with_spans(nfc)
    # Predicates and negations can only come from the outer clause. Preserve
    # a reference to each nominal operand so its words are available at the
    # NP boundary, even when a name or a printed title looks like a verb.
    clauses = _QUOTED_NAME_OPERAND.sub(lambda m: f"“#{m.start()}”", nfc)
    clause_sentences = _split_evidence_sentences_with_flags(clauses)
    if not clause_sentences:
        return _PassageAttributionRecord(
            nfc, [], _PassageIdentityState(), [], {}, {}, None, _DeviceReferent(None),
        )

    # Filter retracted sentences uniformly before updating identity, pronoun, or playback state.
    filtered_raw = []
    filtered_clause = []
    aligned = len(raw_sentences) == len(clause_sentences)
    for idx, (clause_sent, is_q) in enumerate(clause_sentences):
        if idx + 1 < len(clause_sentences):
            following, next_q = clause_sentences[idx + 1]
            if not next_q and _EVENT_RETRACTION_RE.fullmatch(following):
                continue
        raw_start = raw_sentences[idx][0] if aligned else 0
        raw_sent = raw_sentences[idx][1] if aligned else clause_sent
        if _DREAM_SETTING_RE.search(clause_sent):
            parts = _SOURCE_CONTRAST_RE.split(clause_sent)
            clause_sent = " but ".join(part for part in parts if not _is_dream_framed_delivery(part))
            if not clause_sent:
                continue
        if _DREAM_SETTING_RE.search(raw_sent):
            raw_parts = _SOURCE_CONTRAST_RE.split(raw_sent)
            raw_sent = " but ".join(part for part in raw_parts if not _is_dream_framed_delivery(part))
            if not raw_sent:
                continue
        filtered_raw.append((raw_start, raw_sent, is_q))
        filtered_clause.append((clause_sent, is_q))

    identity_state = _PassageIdentityState()
    asserted_raw_statements = [sent for _, sent, is_q in filtered_raw if not is_q]
    identity_state._prescan_statements(asserted_raw_statements)
    pronoun_links = []
    mentioned_people = {}
    known_pronouns = {}
    record = _PassageAttributionRecord(
        nfc, identity_state.statements, identity_state, pronoun_links, mentioned_people,
        known_pronouns, None, _DeviceReferent(None),
    )

    res = None
    adjacent = _DeviceReferent(None)
    prev_clause_sent = ""
    for idx, ((_, raw_sent, is_q), (clause_sent, _)) in enumerate(
        zip(filtered_raw, filtered_clause, strict=True)
    ):
        # 1. Update pronoun, bystander, and identity/rename state in source order.
        if not is_q:
            identity_state.advance(raw_sent)
            _collect_pronoun_evidence_step(
                idx, filtered_raw, nfc, pronoun_links, mentioned_people, known_pronouns,
                identity_state=identity_state,
            )

        # 2. Update playback, prospective/confirmed live speaker, and withdrawal state.
        sub_clauses = _split_coordinated_device_moves([(clause_sent, is_q)], nfc)
        for sent, sub_q in sub_clauses:
            allow_elliptic = bool(prev_clause_sent and _UPCOMING_QUOTE_HEAD_RE.search(prev_clause_sent))
            if res and res.get("prospective") and not sub_q and _is_speech_withdrawn(
                    sent, res["np"], nfc, passage_record=record):
                res = {"kind": "unresolved"}
            event = _evaluate_sentence_quote_source(sent, nfc, is_question=sub_q, prev_sentence=prev_clause_sent)
            if event and event.get("scheduled") and res and res["kind"] == "media":
                prev_clause_sent = sent
                continue
            if event and event.get("prospective"):
                step = re.search(r"\bforward\s+to\s+speak\b", sent, re.I)
                if _is_speech_withdrawn(
                        sent[step.end():] if step else sent, event["np"], nfc, passage_record=record):
                    event = {"kind": "unresolved"}
            if event and event["kind"] not in _PLAYBACK_TRANSITIONS:
                res = event
                adjacent = _DeviceReferent(None)
                if (event["kind"] in {"media", "cancelled"} and event.get("np")
                        and not _mentions_competing_device(sent, event["np"], nfc)):
                    adjacent = _DeviceReferent(True)
                prev_clause_sent = sent
                continue
            if event:
                if event["np"] is None:
                    lead, found, _ = sent.rpartition(event["clause"])
                    adjacent = _get_device_adjacency(lead if found else sent, res, nfc, adjacent)
                elif res and res.get("np") and not event.get("location") and _is_bare_demonstrative(event["np"]):
                    lead, found, _ = sent.rpartition(event["clause"])
                    has_lead = found and lead.strip() and not _FRONTED_TIME_RE.fullmatch(lead.lstrip())
                    activity = _get_activity_device(lead if has_lead else prev_clause_sent, nfc)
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
                prev_clause_sent = sent
                continue
            if (res and res["kind"] in {"media", "cancelled"} and res.get("np")
                    and not _DEVICE_LABEL_DESCRIPTION.fullmatch(sent)):
                rival = _get_other_device_description(sent, res) if not sub_q else None
                if rival:
                    rival_index = len(res.get("other_devices", ()))
                    res = dict(res, other_devices=res.get("other_devices", ()) + (rival,))
                    adjacent = (
                        _DeviceReferent(None)
                        if _mentions_bound_device(sent, res["np"], nfc)
                        else _DeviceReferent(False, (rival_index,))
                    )
                else:
                    adjacent = _get_device_adjacency(sent, res, nfc, adjacent) if not sub_q else _DeviceReferent(None)
            if not sub_q and (actor := _get_live_override_actor(sent, nfc)):
                res = None
                if actor["tokens"][-1].casefold() not in _SUBJECT_PRONOUNS | _TAG_OBJECT_PRONOUNS:
                    res = {"kind": "live", "np": actor}
                elif tail and (tag_words := _extract_mixed_sibling_tag_subject(tail)):
                    if not _quote_source_matches_tag(actor, tag_words, nfc, passage_record=record):
                        res = {"kind": "unresolved"}
                adjacent = _DeviceReferent(None)
            elif not sub_q and _clause_cancels_playback(sent, allow_elliptic=allow_elliptic):
                res = None
                adjacent = _DeviceReferent(None)
            elif res and res["kind"] == "cancelled" and _RESTART_WORDING_RE.search(sent):
                activity = _RESUMED_PERSONAL_ACTIVITY_RE.fullmatch(_FRONTED_TIME_RE.sub("", sent))
                if not (activity and _is_positive_mixed_sibling_speaker(
                        activity["actor"].split(), nfc, is_physical_vocal_verb=False, has_human_voice_manner=False)):
                    res = {"kind": "unresolved"}
                    adjacent = _DeviceReferent(None)
            prev_clause_sent = sent

    record.source = res
    record.adjacent = adjacent
    return record


def _get_sibling_source_kind(context, tail):
    """Resolve the governing utterance and its compatibility with the following tag."""
    record = _build_passage_attribution_record(context, tail=tail)
    res = record.source
    if res is None:
        return None
    if res["kind"] in {"media", "unresolved"}:
        return "conflict"
    if res["kind"] == "cancelled":
        # A verified shutdown leaves no competing source for the next tag.
        return "conflict" if res.get("possible_completion") else "cleared"
    if res["kind"] == "live" and tail:
        tag_words = _extract_mixed_sibling_tag_subject(tail)
        if tag_words and not _quote_source_matches_tag(res["np"], tag_words, record.nfc, passage_record=record):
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


def _is_dotted_title_at(text, index):
    """True when the period at `index` closes a dotted title prefix (e.g. `Mr.`, `Rev.`)."""
    start = index
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    if start > 0 and text[start - 1] == ".":
        return False
    return text[start:index].casefold() in _TAG_ABBREVIATIONS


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
    if not before or any(
            c in _SENTENCE_END and (c != "." or _is_auto_sentence_dot(before, i) and not _is_dotted_title_at(before, i))
            for i, c in enumerate(before)):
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
