"""Find statements that two roles or names are, or are not, the same people.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
from english_noun_heads import (
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    _CLAUSE_VERB_STOP_RE,
    _CONJUNCT_ADVERB,
    _DEPICTION_LANDMARK_NP,
    _DISPLAYED_DETERMINERS,
    _EVIDENCE_WORD_PAT,
    _FRONTED_SUBORDINATE_RE,
    _GENDER_NOUN_PRONOUNS,
    _LANDMARK_NOMINAL,
    _LY_MODIFIER,
    _NON_SUBJECT_TAG_WORDS,
    _NP_BOUNDARY_WORDS,
    _NUMBER_WORDS,
    _OTHER_TITLE_PREFIXES,
    _POSTDET_QUANTIFIERS,
    _PREDET_QUANTIFIERS,
    _PRONOUN_ANTECEDENT_RE,
    _ROLE_ASSERTION_TIME_RE,
    _SUBJECT_MODAL_RE,
    _SUBJECT_PRONOUNS,
    _TAG_OBJECT_PRONOUNS,
    _TIME_UNIT,
)
from lara_noun_phrases import (
    _NP_POST_MODIFIER_STOPS,
    _is_evidence_upper_initial,
    _is_plural_human_form,
    _is_valid_proper_name_words,
    _matches_noun_set,
    _parse_subject_np,
)
from lara_evidence_clauses import _has_explicit_clause_subject
from lara_device_labels import _SOURCE_PREP_BOUNDARY_RE
from lara_depicted_roles import _DEPICTING_SUBJECT_RE, _DEPICTION_ART_NP, _role_modifiers_match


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
