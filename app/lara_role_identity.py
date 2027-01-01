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


_ROLE_NAMING_RE = lazy_compile(
    r"(?P<owner>.+?) (?:was|is|got|became) (?:(?:now|then|later|afterwards|subsequently|eventually|"
    r"thereafter|by then|by now) )*(?:(?P<additional>also named)|(?P<replace>renamed)|named) (?P<name>.+?)"
    r"(?P<instead> instead)?(?: thereafter| afterwards| from then on| from now on)?$",
)
_ROLE_EQUATION_ALIAS_RE = lazy_compile(
    r"(?:was|is) (?:(?:also|otherwise|now|again) )?(?:known as|called) ",
)
_ROLE_EXPLICIT_DENIAL_PATTERNS = (
    lazy_compile(rf"(?P<a>.+?) (?:was|is)(?: by (?:then|now))?{_ROLE_NEGATION}(?:(?:also )?(?:known as|called|named) )?(?P<b>.+)$"),
    lazy_compile(r"(?P<a>.+?) (?:is|was) (?:a (?:different|distinct|separate) person (?:from|to)|distinct from) (?P<b>.+)$"),
    lazy_compile(r"(?P<a>.+?) (?:no longer (?:goes|went) by|(?:was|is) formerly known as) (?P<b>.+)$"),
    lazy_compile(r"(?P<a>.+?) (?:never used|did(?:n['’]t| not) use) the name (?P<b>.+)$"),
    lazy_compile(rf"(?P<a>[^:,]+?) and (?P<b>(?![^:,]*\bthey\b)[^:,]+?) {_ROLE_PAIR_CORRECTION_RE.pattern}$"),
)


class _PassageIdentityState:
    """Ordered passage-level identity, alias, rename, and pronoun-owner record (#2622)."""

    _RELATION_DENIAL_RE = lazy_compile(
        rf"(?P<a>.+?) (?:was|is) (?P<b>.+?)['’]s (?P<role>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,2}})$",
    )
    __slots__ = (
        "statements",
        "current_team",
        "parsed",
        "namings",
        "naming_groups",
        "appositive_roles_by_name",
        "_direct_pronouns",
        "_groups",
        "_label_to_groups",
        "_assigned_to_groups",
        "_core_edges",
        "_direct_core_edges",
        "_alias_edge_support",
        "_just_group_op",
        "_plural_focus",
    )

    def __init__(self, statements=(), *, current_team=None, direct_pronoun_history=None):
        self.statements = []
        self.current_team = current_team
        self.parsed = []
        self.namings = {}
        self.naming_groups = {}
        self.appositive_roles_by_name = {}
        self._direct_pronouns = {"he": set(), "she": set(), "they": set()}
        self._groups = []
        self._label_to_groups = {}
        self._assigned_to_groups = {}
        self._core_edges = set()
        self._direct_core_edges = set()
        self._alias_edge_support = {}
        self._just_group_op = None
        self._plural_focus = set()
        if statements:
            self._prescan_statements(statements)
            for idx, stmt in enumerate(statements):
                extra = direct_pronoun_history[idx] if direct_pronoun_history and idx < len(direct_pronoun_history) else None
                self.advance(stmt, prior_direct_pronouns=extra)

    def _prescan_statements(self, statements):
        if self.current_team is None:
            self.current_team = next(
                (m["team"].casefold() for sent in reversed(statements)
                 if (m := _ROLE_CURRENT_TEAM_RE.fullmatch(sent))),
                None,
            )
        for sent in statements:
            self._record_appositives(sent)

    def _record_appositives(self, statement):
        tokens = re.findall(r"[^\W_][\w'’-]*", statement)
        for idx, tok in enumerate(tokens):
            if tok.casefold() != "the":
                continue
            for role_len in range(1, 4):
                role_end = idx + 1 + role_len
                if role_end >= len(tokens):
                    break
                role_words = tokens[idx + 1:role_end]
                if not (all(w.islower() for w in role_words)
                        and _matches_noun_set(role_words[-1], _HUMAN_ROLE_NOUNS)):
                    continue
                name_words = []
                cursor = role_end
                while cursor < len(tokens) and len(name_words) < 2 and _is_evidence_upper_initial(tokens[cursor]):
                    name_words.append(tokens[cursor])
                    cursor += 1
                if name_words and _is_valid_proper_name_words(name_words):
                    name_key = " ".join(w.casefold() for w in name_words)
                    full_key = f"the {' '.join(w.casefold() for w in role_words)} {name_key}"
                    self.appositive_roles_by_name.setdefault(name_key, set()).add(full_key)
                    break

    def _unique_appositive_alias(self, label):
        if label.startswith("the "):
            words = label.split()[1:]
            for cut in range(1, len(words)):
                name_key = " ".join(words[cut:])
                holders = self.appositive_roles_by_name.get(name_key, ())
                if len(holders) == 1 and label in holders:
                    return name_key
            return None
        holders = self.appositive_roles_by_name.get(label, ())
        return next(iter(holders)) if len(holders) == 1 else None

    def _new_group(self, labels):
        gid = len(self._groups)
        group = {"core": set(), "assigned": set(), "assigned_by": {}, "retired": set(), "retired_by": {}}
        self._groups.append(group)
        for label in labels:
            self._add_core_label(gid, label)
        return gid

    def _resolve_group_label(self, gid, label, *, include_retired=False):
        group = self._groups[gid]
        if (
            label in group["core"]
            or label in group["assigned"]
            or (include_retired and label in group["retired_by"])
        ):
            return label
        alias = self._unique_appositive_alias(label)
        if alias and (
            alias in group["core"]
            or alias in group["assigned"]
            or (include_retired and alias in group["retired_by"])
        ):
            return alias
        return label

    def _add_core_label(self, gid, label):
        if not label:
            return
        group = self._groups[gid]
        group["core"].add(label)
        self._label_to_groups.setdefault(label, set()).add(gid)
        if label in group["assigned"]:
            group["assigned"].discard(label)
            group["assigned_by"].pop(label, None)
            holders = self._assigned_to_groups.get(label)
            if holders is not None:
                holders.discard(gid)
        group["retired"].discard(label)
        group["retired_by"].pop(label, None)

    def _add_assigned_name(self, gid, name, owner_label=None):
        if not name:
            return
        group = self._groups[gid]
        if name in group["core"]:
            return
        group["retired"].discard(name)
        group["retired_by"].pop(name, None)
        group["assigned"].add(name)
        self._assigned_to_groups.setdefault(name, set()).add(gid)
        owners = group["assigned_by"].setdefault(name, set())
        if owner_label:
            owner_key = self._resolve_group_label(gid, owner_label)
            if owner_key in group["core"]:
                owners.add(owner_key)
            elif owner_key in group["assigned_by"]:
                owners.update(group["assigned_by"][owner_key] & group["core"])

    def _retire_assigned_names(self, gid):
        group = self._groups[gid]
        for old_name in list(group["assigned"]):
            group["assigned"].discard(old_name)
            old_owners = group["assigned_by"].pop(old_name, set())
            group["retired"].add(old_name)
            if old_owners:
                group["retired_by"].setdefault(old_name, set()).update(old_owners)
            holders = self._assigned_to_groups.get(old_name)
            if holders is not None:
                holders.discard(gid)

    def _add_core_edge(self, left, right, *, direct=True, via_aliases=()):
        if not left or not right or left == right:
            return None
        edge = frozenset((left, right))
        self._core_edges.add(edge)
        if direct:
            self._direct_core_edges.add(edge)
        elif via_aliases:
            self._alias_edge_support.setdefault(edge, set()).add(frozenset(via_aliases))
        return edge

    def _discard_core_edge(self, edge):
        self._core_edges.discard(edge)
        self._direct_core_edges.discard(edge)
        self._alias_edge_support.pop(edge, None)

    def _direct_core_component(self, core_nodes, seeds):
        adj = {node: set() for node in core_nodes}
        for edge in self._direct_core_edges:
            if len(edge) == 2:
                u, v = tuple(edge)
                if u in core_nodes and v in core_nodes:
                    adj[u].add(v)
                    adj[v].add(u)
        comp = set()
        stack = [node for node in seeds if node in core_nodes]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            stack.extend(adj[cur] - comp)
        return comp

    def _find_groups_for_retired(self, label):
        if not label:
            return set()
        found = {gid for gid, group in enumerate(self._groups) if label in group["retired_by"]}
        if not found:
            alias = self._unique_appositive_alias(label)
            if alias:
                found = {gid for gid, group in enumerate(self._groups) if alias in group["retired_by"]}
        return found

    def _core_components(self, core_nodes):
        adj = {node: set() for node in core_nodes}
        for edge in self._core_edges:
            if len(edge) == 2:
                u, v = tuple(edge)
                if u in core_nodes and v in core_nodes:
                    adj[u].add(v)
                    adj[v].add(u)
        components = []
        seen_nodes = set()
        for node in sorted(core_nodes):
            if node in seen_nodes:
                continue
            comp = set()
            stack = [node]
            while stack:
                cur = stack.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                seen_nodes.add(cur)
                stack.extend(adj[cur] - comp)
            components.append(comp)
        return components, adj

    @staticmethod
    def _bfs_distances(adj, seeds, *, direct_edges=None):
        dist = {node: 0 for node in seeds}
        cur_layer = sorted(seeds)
        next_layer = []
        while cur_layer or next_layer:
            if not cur_layer:
                cur_layer, next_layer = next_layer, []
            cur = cur_layer.pop()
            cur_dist = dist[cur]
            for nxt in sorted(adj[cur]):
                weight = 0 if (direct_edges is not None and frozenset((cur, nxt)) in direct_edges) else 1
                next_dist = cur_dist + weight
                if next_dist < dist.get(nxt, next_dist + 1):
                    dist[nxt] = next_dist
                    if weight == 0:
                        cur_layer.append(nxt)
                    else:
                        next_layer.append(nxt)
        return dist

    def _rebuild_group_components(self, gid, components):
        group = self._groups[gid]
        severed_labels = set(self._group_active_labels(gid))
        old_assigned = list(group["assigned"])
        old_assigned_by = {k: set(v) for k, v in group["assigned_by"].items()}
        old_retired = set(group["retired"])
        old_retired_by = {k: set(v) for k, v in group["retired_by"].items()}
        for label in list(group["core"]):
            self._label_to_groups.get(label, set()).discard(gid)
        for name in old_assigned:
            self._assigned_to_groups.get(name, set()).discard(gid)
        group["core"].clear()
        group["assigned"].clear()
        group["assigned_by"].clear()
        group["retired"].clear()
        group["retired_by"].clear()
        comp_gids = [(comp, self._new_group(comp)) for comp in components if comp]
        for name in old_assigned:
            direct_owners = old_assigned_by.get(name, set())
            for comp, cgid in comp_gids:
                owners_in_comp = direct_owners & comp
                if owners_in_comp:
                    for owner in owners_in_comp:
                        self._add_assigned_name(cgid, name, owner_label=owner)
        for name in old_retired:
            retired_owners = old_retired_by.get(name, set())
            for comp, cgid in comp_gids:
                owners_in_comp = retired_owners & comp
                if owners_in_comp:
                    self._groups[cgid]["retired"].add(name)
                    self._groups[cgid]["retired_by"].setdefault(name, set()).update(owners_in_comp)
        return severed_labels

    def _prune_alias_supported_edges(self, gid, alias_labels, owner_nodes):
        group = self._groups[gid]
        core_nodes = set(group["core"])
        dropped = False
        for edge in list(self._core_edges):
            if edge in self._direct_core_edges or len(edge) != 2:
                continue
            u, v = tuple(edge)
            if u not in core_nodes or v not in core_nodes or not (owner_nodes & edge):
                continue
            supports = self._alias_edge_support.get(edge)
            if not supports:
                continue
            remaining = {s for s in supports if not (s & alias_labels)}
            if remaining:
                self._alias_edge_support[edge] = remaining
            else:
                self._discard_core_edge(edge)
                dropped = True
        return dropped

    def _drop_alias_supported_edges(self, gid, alias_labels, owner_nodes):
        if not self._prune_alias_supported_edges(gid, alias_labels, owner_nodes):
            return set()
        components, _ = self._core_components(set(self._groups[gid]["core"]))
        if len(components) <= 1:
            return set()
        return self._rebuild_group_components(gid, components)

    def _split_core_sets(self, gid, left_set, right_set):
        left_set = set(left_set)
        right_set = set(right_set) - left_set
        if not left_set or not right_set:
            return set()
        group = self._groups[gid]
        for u in left_set:
            for v in right_set:
                self._discard_core_edge(frozenset((u, v)))
        core_nodes = set(group["core"])
        components, adj = self._core_components(core_nodes)
        if any((comp & left_set) and (comp & right_set) for comp in components):
            for comp in components:
                comp_left = comp & left_set
                comp_right = comp & right_set
                if not (comp_left and comp_right):
                    continue
                limit = len(comp) + 1
                dist_left = self._bfs_distances(adj, comp_left, direct_edges=self._direct_core_edges)
                if any(dist_left.get(node, limit) == 0 for node in comp_right):
                    dist_left = self._bfs_distances(adj, comp_left)
                    dist_right = self._bfs_distances(adj, comp_right)
                else:
                    dist_right = self._bfs_distances(adj, comp_right, direct_edges=self._direct_core_edges)
                left_side = {
                    node for node in comp
                    if dist_left.get(node, limit) <= dist_right.get(node, limit)
                }
                right_side = comp - left_side
                for u in left_side:
                    for v in right_side:
                        self._discard_core_edge(frozenset((u, v)))
            components, _ = self._core_components(core_nodes)
        return self._rebuild_group_components(gid, components)

    def _sever_pair(self, left, right):
        """Remove an explicitly denied alias/role equivalence from shared person groups."""
        left = left.removeprefix("“").removesuffix("”")
        right = right.removeprefix("“").removesuffix("”")
        if not left or not right or left == right:
            return frozenset()
        left_active = self._find_groups_for_label(left)
        right_active = self._find_groups_for_label(right)
        shared = left_active & right_active
        retired_shared = (
            (left_active | self._find_groups_for_retired(left))
            & (right_active | self._find_groups_for_retired(right))
        ) - shared
        severed_labels = set()
        for gid in shared:
            group = self._groups[gid]
            g_left = self._resolve_group_label(gid, left)
            g_right = self._resolve_group_label(gid, right)
            if g_left == g_right:
                continue
            if g_left in group["core"] and g_right in group["core"]:
                severed_labels.update(self._split_core_sets(gid, {g_left}, {g_right}))
            elif (g_right in group["assigned"] and g_left in group["core"]) or (
                g_left in group["assigned"] and g_right in group["core"]
            ):
                core_label, alias_label = (g_left, g_right) if g_left in group["core"] else (g_right, g_left)
                alias_owners = group["assigned_by"].get(alias_label, set()) & group["core"]
                core_comp = self._direct_core_component(group["core"], {core_label})
                other_owners = alias_owners - core_comp
                if other_owners:
                    if core_comp & alias_owners:
                        group["assigned_by"][alias_label] = set(other_owners)
                        self._prune_alias_supported_edges(gid, {alias_label}, core_comp)
                    severed_labels.update(self._split_core_sets(gid, {core_label}, other_owners))
                    continue
                severed_labels.update(self._group_active_labels(gid))
                group["assigned"].discard(alias_label)
                group["assigned_by"].pop(alias_label, None)
                self._assigned_to_groups.get(alias_label, set()).discard(gid)
                severed_labels.update(self._drop_alias_supported_edges(gid, {alias_label}, core_comp))
            elif g_right in group["assigned"] and g_left in group["assigned"]:
                left_owners = group["assigned_by"].get(g_left, set()) & group["core"]
                right_owners = group["assigned_by"].get(g_right, set()) & group["core"]
                shared_owners = left_owners & right_owners
                if left_owners and right_owners and not shared_owners:
                    severed_labels.update(self._split_core_sets(gid, left_owners, right_owners))
                else:
                    shared_comp = (
                        self._direct_core_component(group["core"], shared_owners)
                        if shared_owners
                        else set(group["core"])
                    )
                    left_only = left_owners - shared_comp
                    right_only = right_owners - shared_comp
                    if right_only:
                        group["assigned_by"][g_right] = set(right_only)
                        self._prune_alias_supported_edges(gid, {g_right}, shared_comp)
                        severed_labels.update(self._split_core_sets(gid, shared_owners | left_only, right_only))
                    elif left_only:
                        group["assigned_by"][g_left] = set(left_only)
                        self._prune_alias_supported_edges(gid, {g_left}, shared_comp)
                        severed_labels.update(self._split_core_sets(gid, left_only, shared_owners))
                    else:
                        severed_labels.update(self._group_active_labels(gid))
                        group["assigned"].discard(g_right)
                        group["assigned_by"].pop(g_right, None)
                        self._assigned_to_groups.get(g_right, set()).discard(gid)
                        severed_labels.update(self._drop_alias_supported_edges(gid, {g_left, g_right}, shared_comp))
        for gid in retired_shared:
            group = self._groups[gid]
            g_left = self._resolve_group_label(gid, left, include_retired=True)
            g_right = self._resolve_group_label(gid, right, include_retired=True)
            if g_left == g_right:
                continue
            if (g_right in group["retired_by"] and g_left in group["core"]) or (
                g_left in group["retired_by"] and g_right in group["core"]
            ):
                core_label, alias_label = (g_left, g_right) if g_left in group["core"] else (g_right, g_left)
                alias_owners = group["retired_by"].get(alias_label, set()) & group["core"]
                core_comp = self._direct_core_component(group["core"], {core_label})
                other_owners = alias_owners - core_comp
                if other_owners:
                    if core_comp & alias_owners:
                        group["retired_by"][alias_label] = set(other_owners)
                        self._prune_alias_supported_edges(gid, {alias_label}, core_comp)
                    severed_labels.update(self._split_core_sets(gid, {core_label}, other_owners))
                else:
                    severed_labels.update(self._drop_alias_supported_edges(gid, {alias_label}, core_comp))
            else:
                left_owners = (group["assigned_by"].get(g_left, set()) | group["retired_by"].get(g_left, set())) & group["core"]
                right_owners = (group["assigned_by"].get(g_right, set()) | group["retired_by"].get(g_right, set())) & group["core"]
                shared_owners = left_owners & right_owners
                if left_owners and right_owners and not shared_owners:
                    severed_labels.update(self._split_core_sets(gid, left_owners, right_owners))
                elif shared_owners:
                    shared_comp = self._direct_core_component(group["core"], shared_owners)
                    left_only = left_owners - shared_comp
                    right_only = right_owners - shared_comp
                    if right_only:
                        for key in ("assigned_by", "retired_by"):
                            if g_right in group[key]:
                                group[key][g_right] = group[key][g_right] - shared_comp
                        self._prune_alias_supported_edges(gid, {g_right}, shared_comp)
                        severed_labels.update(self._split_core_sets(gid, shared_owners | left_only, right_only))
                    elif left_only:
                        for key in ("assigned_by", "retired_by"):
                            if g_left in group[key]:
                                group[key][g_left] = group[key][g_left] - shared_comp
                        self._prune_alias_supported_edges(gid, {g_left}, shared_comp)
                        severed_labels.update(self._split_core_sets(gid, left_only, shared_owners))
                    else:
                        retired_aliases = {lbl for lbl in (g_left, g_right) if lbl in group["retired_by"]}
                        if retired_aliases:
                            severed_labels.update(self._drop_alias_supported_edges(gid, retired_aliases, shared_comp))
        return frozenset(severed_labels)

    def _merge_groups(self, gids):
        ordered = sorted(set(gids))
        keep = ordered[0]
        for other in ordered[1:]:
            if other == keep:
                continue
            src = self._groups[other]
            for label in list(src["core"]):
                self._add_core_label(keep, label)
                self._label_to_groups.get(label, set()).discard(other)
            for name in list(src["assigned"]):
                if name not in self._groups[keep]["core"]:
                    self._add_assigned_name(keep, name)
                    if name in src["assigned_by"]:
                        self._groups[keep]["assigned_by"].setdefault(name, set()).update(src["assigned_by"][name])
                self._assigned_to_groups.get(name, set()).discard(other)
            for name in src["retired"]:
                if name not in self._groups[keep]["core"] and name not in self._groups[keep]["assigned"]:
                    self._groups[keep]["retired"].add(name)
            for name, owners in src["retired_by"].items():
                if name not in self._groups[keep]["core"] and name not in self._groups[keep]["assigned"]:
                    self._groups[keep]["retired_by"].setdefault(name, set()).update(owners)
            src["core"].clear()
            src["assigned"].clear()
            src["assigned_by"].clear()
            src["retired"].clear()
            src["retired_by"].clear()
        return keep

    def _find_groups_for_label(self, label):
        if not label:
            return set()
        found = set(self._label_to_groups.get(label, ())) | set(self._assigned_to_groups.get(label, ()))
        if not found:
            alias = self._unique_appositive_alias(label)
            if alias:
                found = set(self._label_to_groups.get(alias, ())) | set(self._assigned_to_groups.get(alias, ()))
        return found

    def _group_active_labels(self, gid):
        group = self._groups[gid]
        labels = set(group["core"]) | set(group["assigned"])
        for label in list(group["core"]):
            alias = self._unique_appositive_alias(label)
            if alias:
                labels.add(alias)
        return labels

    def _make_post_sever(self, severed_labels):
        if not severed_labels:
            return None
        return (
            severed_labels,
            tuple(
                frozenset(self._group_active_labels(g))
                for g in range(len(self._groups))
                if self._groups[g]["core"] or self._groups[g]["assigned"]
            ),
        )

    def _match_plural_focus_pair(self, description):
        for group in self._groups:
            cores = sorted(group["core"])
            if len(cores) < 2:
                continue
            for idx_a in range(len(cores)):
                for idx_b in range(idx_a + 1, len(cores)):
                    pair = {cores[idx_a], cores[idx_b]}
                    if _is_role_pair_description(description, pair):
                        return pair
        return None

    def record_direct_pronoun(self, subject_label, pronoun):
        """Register directly supported pronoun ownership (gesture or gendered predicate)."""
        if pronoun in self._direct_pronouns and subject_label:
            self._direct_pronouns[pronoun].add(subject_label.casefold())

    def get_direct_pronoun_owners(self, pronoun):
        """Return directly supported person labels for ``pronoun``."""
        return frozenset(self._direct_pronouns.get(pronoun, ()))

    def _resolve_pronoun_owner(self, pronoun, previous, prior_pronouns):
        direct_prev = _get_role_naming_subject(pronoun, previous)
        if direct_prev is not None:
            return direct_prev
        owners = set(self._direct_pronouns.get(pronoun, ()))
        if prior_pronouns:
            owners.update(prior_pronouns.get(pronoun, ()))
        if not owners:
            return None
        # Collapse aliases known to belong to the same canonical person.
        buckets = {}
        for label in owners:
            gids = self._find_groups_for_label(label)
            if len(gids) == 1:
                key = ("g", next(iter(gids)))
            else:
                alias = self._unique_appositive_alias(label)
                key = ("a", min(label, alias)) if alias else ("l", label)
            buckets.setdefault(key, []).append(label)
        if len(buckets) != 1:
            return None
        chosen = sorted(next(iter(buckets.values())), key=lambda item: (item.startswith("the "), len(item), item))
        return chosen[0]

    def advance(self, statement, *, prior_direct_pronouns=None):
        """Process one asserted statement in source order and update shared identity state."""
        index = len(self.statements)
        previous = self.statements[-1] if index else ""
        self.statements.append(statement)
        self._record_appositives(statement)
        if team_match := _ROLE_CURRENT_TEAM_RE.fullmatch(statement):
            self.current_team = team_match["team"].casefold()

        original = _ROLE_CORRECTION_LEAD_RE.sub("", statement)
        asserted_body = _ROLE_ASSERTION_TIME_RE.sub("", original)
        scope = _ROLE_FRONTED_TEAM_RE.match(asserted_body)
        if scope:
            asserted_body = asserted_body[scope.end():]
        else:
            scope = (None if _ROLE_DEICTIC_SCOPE_RE.fullmatch(asserted_body)
                     else _ROLE_ATTACHED_TEAM_RE.search(asserted_body))
            if scope:
                asserted_body = asserted_body[:scope.start()]
        foreign = bool(scope and not _is_current_role_team(scope["team"].casefold(), self.current_team))
        scope_only = bool(scope and scope["only"])
        assertion = asserted_body.casefold().removesuffix(" after all")
        denial_body = _ROLE_DENIAL_LOCAL_LEAD_RE.sub(
            "", _get_role_statement_body(asserted_body, identity_claim=True),
        )
        denial_stmt = denial_body.casefold().removesuffix(" after all")
        denial_stmt = re.sub(r",\s*however,\s*", " ", denial_stmt).removesuffix(" too")

        # Record unique-person gendered predicates for downstream pronoun renames.
        unique_person = _UNIQUE_PERSON_RE.fullmatch(statement)
        if unique_person:
            u_words = unique_person["subject"].split()
            u_pron = _GENDER_NOUN_PRONOUNS[unique_person["noun"].casefold()]
            if u_words[0].casefold() not in _SUBJECT_PRONOUNS and (
                _is_valid_proper_name_words(u_words)
                or (u_words[0].casefold() == "the" and _matches_noun_set(u_words[-1], _HUMAN_ROLE_NOUNS)
                    and not _NP_BOUNDARY_WORDS.intersection(w.casefold() for w in u_words[1:]))
            ):
                self.record_direct_pronoun(unique_person["subject"].casefold(), u_pron)

        if prior_direct_pronouns:
            for pron, labels in prior_direct_pronouns.items():
                for label in labels:
                    self.record_direct_pronoun(label, pron)

        explicit_denial = None
        relation_denial = None
        if not foreign:
            for denial_re in _ROLE_EXPLICIT_DENIAL_PATTERNS:
                d_match = denial_re.fullmatch(denial_stmt)
                if d_match:
                    explicit_denial = (d_match.group("a"), d_match.group("b"))
                    break
            if explicit_denial is None:
                rel_match = self._RELATION_DENIAL_RE.fullmatch(denial_stmt)
                if rel_match and _matches_noun_set(rel_match["role"].split()[-1], _HUMAN_ROLE_NOUNS):
                    rel_a = rel_match.group("a").removeprefix("“").removesuffix("”")
                    rel_b = rel_match.group("b").removeprefix("“").removesuffix("”")
                    if (
                        (self._find_groups_for_label(rel_a) | self._find_groups_for_retired(rel_a))
                        & (self._find_groups_for_label(rel_b) | self._find_groups_for_retired(rel_b))
                    ):
                        relation_denial = (rel_a, rel_b)
        retracted_scope = (
            not foreign
            and self._just_group_op is not None
            and _is_role_scope_retracted(denial_stmt, self.current_team)
        )
        naming = (
            None if explicit_denial or retracted_scope or (foreign and not scope_only)
            else _ROLE_NAMING_RE.fullmatch(assertion)
        )
        equation = (
            () if explicit_denial or retracted_scope or naming or (foreign and not scope_only)
            else _get_asserted_role_equation(assertion)
        )
        owners = None
        group_ids = set()
        subject = None
        name = None
        is_replace_naming = False
        is_additional = False
        post_sever = None
        if relation_denial is not None:
            severed_labels = self._sever_pair(*relation_denial)
            post_sever = self._make_post_sever(severed_labels)
        if naming or equation:
            if naming:
                owner, name = naming["owner"], naming["name"]
                is_additional = bool(naming["additional"])
                is_replace_naming = bool(naming["replace"] or naming["instead"])
            else:
                assert equation
                owner, name = equation
                if name.startswith("the ") and not owner.startswith("the "):
                    owner, name = name, owner
            owner_clean = owner.removeprefix("“").removesuffix("”")
            if owner_clean in {"he", "she", "they"}:
                subject = self._resolve_pronoun_owner(owner_clean, previous, prior_direct_pronouns)
            else:
                subject = _get_role_naming_subject(owner, previous)
            name = name.removeprefix("“").removesuffix("”")
            if subject:
                gids = self._find_groups_for_label(subject)
                if not gids and not foreign:
                    alias = self._unique_appositive_alias(subject)
                    seed = [subject, alias] if alias and alias != subject else [subject]
                    gid = self._new_group(seed)
                    if len(seed) == 2:
                        self._add_core_edge(subject, alias, direct=True)
                    gids = {gid}
                if len(gids) == 1:
                    gid = next(iter(gids))
                    owners = {
                        lbl for lbl in self._group_active_labels(gid)
                        if lbl in self._groups[gid]["core"] or len(self._find_groups_for_label(lbl)) <= 1
                    } | {subject}
                    group_ids = {gid}
                    if not foreign:
                        if naming:
                            subj_key = self._resolve_group_label(gid, subject)
                            inherited_owners = set()
                            if subj_key in self._groups[gid]["core"]:
                                inherited_owners.add(subj_key)
                            elif subj_key in self._groups[gid]["assigned_by"]:
                                inherited_owners.update(
                                    self._groups[gid]["assigned_by"][subj_key] & self._groups[gid]["core"]
                                )
                            if not is_additional:
                                self._retire_assigned_names(gid)
                            prev_owners = (
                                frozenset(self._groups[gid]["assigned_by"].get(name, ()))
                                if name in self._groups[gid]["assigned"]
                                else frozenset()
                            )
                            self._add_assigned_name(gid, name, owner_label=subject)
                            if inherited_owners and name in self._groups[gid]["assigned"]:
                                self._groups[gid]["assigned_by"].setdefault(name, set()).update(inherited_owners)
                            remaining_owners = prev_owners - inherited_owners
                            self._just_group_op = ("naming", gid, name, (), (), remaining_owners)
                            self._plural_focus = set()
                        else:
                            # Role/identity equations merge core labels; "known as / called <bare>" adds an alias.
                            target_gids = self._find_groups_for_label(name)
                            if _ROLE_EQUATION_ALIAS_RE.search(assertion) and not name.startswith("the "):
                                subj_key = self._resolve_group_label(gid, subject)
                                alias_added = (
                                    {subj_key}
                                    if subj_key in self._groups[gid]["core"]
                                    else (self._groups[gid]["assigned_by"].get(subj_key, set()) & self._groups[gid]["core"])
                                )
                                prev_owners = (
                                    frozenset(self._groups[gid]["assigned_by"].get(name, ()))
                                    if name in self._groups[gid]["assigned"]
                                    else frozenset()
                                )
                                self._add_assigned_name(gid, name, owner_label=subject)
                                remaining_owners = prev_owners - alias_added
                                self._just_group_op = ("alias", gid, name, (), (), remaining_owners)
                                self._plural_focus = set()
                            else:
                                subj_key = self._resolve_group_label(gid, subject)
                                anchors = set()
                                subject_assigned_only = False
                                if subj_key in self._groups[gid]["core"]:
                                    anchors.add(subj_key)
                                elif subj_key in self._groups[gid]["assigned_by"]:
                                    anchors.update(
                                        self._groups[gid]["assigned_by"][subj_key] & self._groups[gid]["core"]
                                    )
                                    subject_assigned_only = bool(anchors)
                                alias_name = self._unique_appositive_alias(name)
                                assigned_only_target = bool(
                                    target_gids
                                    and all(
                                        name not in self._groups[tgid]["core"]
                                        and (not alias_name or alias_name not in self._groups[tgid]["core"])
                                        for tgid in target_gids
                                    )
                                )
                                target_anchor_keys = []
                                for tgid in target_gids:
                                    tgrp = self._groups[tgid]
                                    if name in tgrp["core"] or (alias_name and alias_name in tgrp["core"]):
                                        continue
                                    tkey = self._resolve_group_label(tgid, name)
                                    if tkey in tgrp["assigned_by"]:
                                        target_anchor_keys.extend(
                                            (t_anchor, tkey)
                                            for t_anchor in tgrp["assigned_by"][tkey] & tgrp["core"]
                                        )
                                target_anchors = {t_anchor for t_anchor, _ in target_anchor_keys}
                                if assigned_only_target and len(target_gids) > 1:
                                    # Competing owners share this assigned alias; keep unrelated groups separate.
                                    self._just_group_op = None
                                    self._plural_focus = set()
                                else:
                                    if assigned_only_target:
                                        assigned_only_target = bool(target_anchors)
                                    if target_gids - {gid}:
                                        gid = self._merge_groups(target_gids | {gid})
                                        group_ids = {gid}
                                    added_edges = []
                                    if assigned_only_target:
                                        for anchor in anchors:
                                            for t_anchor, tkey in target_anchor_keys:
                                                via = ({subj_key} if subject_assigned_only else set()) | {tkey}
                                                edge = self._add_core_edge(anchor, t_anchor, direct=False, via_aliases=via)
                                                if edge is not None:
                                                    added_edges.append(edge)
                                        op_target = sorted((target_anchors - anchors) or target_anchors)[0]
                                    else:
                                        self._add_core_label(gid, name)
                                        for anchor in anchors:
                                            via = {subj_key} if subject_assigned_only else ()
                                            edge = self._add_core_edge(
                                                anchor, name, direct=not subject_assigned_only, via_aliases=via,
                                            )
                                            if edge is not None:
                                                added_edges.append(edge)
                                        for t_anchor, tkey in target_anchor_keys:
                                            edge = self._add_core_edge(t_anchor, name, direct=False, via_aliases={tkey})
                                            if edge is not None:
                                                added_edges.append(edge)
                                        if (
                                            alias_name
                                            and alias_name != name
                                            and not (self._label_to_groups.get(alias_name, set()) - {gid})
                                        ):
                                            self._add_core_label(gid, alias_name)
                                            self._add_core_edge(name, alias_name, direct=True)
                                        op_target = (
                                            sorted(target_anchors - anchors)[0]
                                            if name in anchors and (target_anchors - anchors)
                                            else name
                                        )
                                    op_anchors = tuple(sorted((anchors - {op_target}) or anchors))
                                    self._just_group_op = ("core", gid, op_target, tuple(added_edges), op_anchors, frozenset())
                                    self._plural_focus = {subject, name} if subject != name else set()
                elif len(gids) > 1:
                    # Competing owners share this alias; keep each candidate separate so len(owners) > 1.
                    owners = {
                        next(iter(sorted(self._groups[g]["core"]))) if self._groups[g]["core"] else subject
                        for g in gids
                    }
                    group_ids = set(gids)
                    self._just_group_op = None
                else:
                    owners = {subject}
                    self._just_group_op = None
            else:
                self._just_group_op = None
            self.namings[index] = owners
            self.naming_groups[index] = frozenset(group_ids)
        else:
            if self._just_group_op is not None and _is_role_scope_retracted(denial_stmt, self.current_team):
                op_kind, op_gid, op_name, op_edges, op_anchors, op_keep_owners = self._just_group_op
                if op_kind in {"naming", "alias"}:
                    severed_labels = frozenset(self._group_active_labels(op_gid))
                    if op_keep_owners and op_name in self._groups[op_gid]["assigned"]:
                        self._groups[op_gid]["assigned_by"][op_name] = set(op_keep_owners)
                    else:
                        self._groups[op_gid]["assigned"].discard(op_name)
                        self._groups[op_gid]["assigned_by"].pop(op_name, None)
                        holders = self._assigned_to_groups.get(op_name)
                        if holders is not None:
                            holders.discard(op_gid)
                    post_sever = self._make_post_sever(severed_labels)
                elif op_kind == "core":
                    for edge in op_edges:
                        self._discard_core_edge(edge)
                    if op_anchors:
                        severed_labels = self._sever_pair(op_anchors[0], op_name)
                    else:
                        severed_labels = frozenset(self._group_active_labels(op_gid))
                        self._groups[op_gid]["core"].discard(op_name)
                        for edge in list(self._core_edges):
                            if op_name in edge:
                                self._discard_core_edge(edge)
                        holders = self._label_to_groups.get(op_name)
                        if holders is not None:
                            holders.discard(op_gid)
                    post_sever = self._make_post_sever(severed_labels)
            elif explicit_denial is not None:
                severed_labels = self._sever_pair(*explicit_denial)
                post_sever = self._make_post_sever(severed_labels)
            elif not foreign:
                clause, _, continuation = original.partition(":")
                antecedent = _get_plural_role_subject(clause, self._plural_focus)
                predicate = ""
                if antecedent:
                    members, predicate = antecedent
                    if len(members) == 2:
                        self._plural_focus = set(members)
                    else:
                        matched_pair = self._match_plural_focus_pair(members[0])
                        if matched_pair is not None:
                            self._plural_focus = matched_pair
                        elif len(self._plural_focus) != 2 or not _is_role_pair_description(members[0], self._plural_focus):
                            self._plural_focus = set(members)
                elif not continuation and _has_new_plural_object(clause, self._plural_focus):
                    self._plural_focus = set()
                if len(self._plural_focus) == 2:
                    pronoun_clause = next(
                        (part for part in (
                            _ROLE_DENIAL_LOCAL_LEAD_RE.sub("", _get_role_statement_body(clause)),
                            continuation,
                        ) if part.strip().casefold().startswith("they ")),
                        "",
                    )
                    if (_ROLE_PAIR_CORRECTION_RE.match(pronoun_clause.strip().casefold()[5:])
                            or _ROLE_PAIR_CORRECTION_RE.match(predicate)):
                        left_f, right_f = sorted(self._plural_focus)
                        severed_labels = self._sever_pair(left_f, right_f)
                        post_sever = self._make_post_sever(severed_labels)
            self._just_group_op = None

        self.parsed.append({
            "index": index,
            "original": original,
            "foreign": foreign,
            "scope_only": scope_only,
            "denial_stmt": denial_stmt,
            "naming": naming,
            "is_additional": is_additional,
            "is_replace_naming": is_replace_naming,
            "equation": equation,
            "subject": subject,
            "name": name,
            "post_sever": post_sever,
        })

    def has_identity_pairs(self, positive_pairs, denial_pairs=None, *, possible_owner=False):
        """Evaluate whether ``positive_pairs`` remain equated after denials and renames."""
        pos_pairs = [(a.casefold(), b.casefold()) for a, b in positive_pairs]
        neg_pairs = [(a.casefold(), b.casefold()) for a, b in (denial_pairs or positive_pairs)]
        equated = False
        equated_by_naming = False
        just_equated = False
        named_owner = None
        named_owner_groups = frozenset()
        active_pair = set()
        focus = set()
        equated_source = frozenset()

        def _qb(text):
            esc = re.escape(text)
            return rf"(?:{esc}|“{esc}”)"

        def _canon_source(label):
            alias = self._unique_appositive_alias(label)
            return alias if alias and alias.startswith("the ") else label

        for entry in self.parsed:
            index = entry["index"]
            original = entry["original"]
            foreign = entry["foreign"]
            scope_only = entry["scope_only"]
            if foreign and not scope_only:
                just_equated = False
                continue
            denial_stmt = entry["denial_stmt"]
            naming = entry["naming"]
            equation = entry["equation"]
            subject = entry["subject"]
            name = entry["name"]
            owners = self.namings.get(index) if (naming or equation) else None
            group_ids = self.naming_groups.get(index, frozenset()) if (naming or equation) else frozenset()

            if naming and not foreign and named_owner and not entry["is_additional"]:
                same_entity = (
                    owners is None
                    or bool(named_owner_groups & group_ids)
                    or (named_owner in owners and (subject in active_pair or equated_by_naming))
                )
                retires_pair = equated_by_naming or (
                    same_entity and (subject in active_pair or entry["is_replace_naming"])
                    and any(not item.startswith("the ") for item in active_pair)
                )
                if same_entity and retires_pair:
                    equated = just_equated = equated_by_naming = False
                    named_owner = None
                    named_owner_groups = frozenset()
                    equated_source = frozenset()

            stmt_pair = (
                frozenset((_canon_source(subject), _canon_source(name)))
                if (naming or equation) and subject and name
                else frozenset()
            )
            direct_match = None
            indirect_match = None
            for first, second in pos_pairs:
                for left, right in ((first, second), (second, first)):
                    if equation == (left, right) or ((naming or equation) and subject == left and name == right):
                        direct_match = (first, second, left)
                        break
                    if indirect_match is None and (
                        owners and left in owners
                        and (possible_owner or len(group_ids) <= 1)
                        and name == right
                    ):
                        indirect_match = (first, second, left)
                if direct_match is not None:
                    break

            matched_positive = False
            if direct_match is not None:
                first, second, left = direct_match
                equated = not foreign
                equated_by_naming = bool(naming) and equated
                named_owner = left
                named_owner_groups = group_ids
                just_equated = equated
                active_pair = {first, second}
                focus = active_pair
                equated_source = stmt_pair if equated else frozenset()
                matched_positive = True
            elif indirect_match is not None:
                first, second, left = indirect_match
                if equated and not (stmt_pair and stmt_pair == equated_source):
                    if not foreign:
                        named_owner_groups = group_ids
                        if naming:
                            equated_by_naming = True
                    just_equated = False
                    matched_positive = True
                else:
                    prev_by_naming = equated_by_naming if equated else False
                    equated = not foreign
                    equated_by_naming = (prev_by_naming or bool(naming)) and equated
                    named_owner = left
                    named_owner_groups = group_ids
                    just_equated = equated
                    active_pair = {first, second}
                    focus = active_pair
                    equated_source = stmt_pair if equated else frozenset()
                    matched_positive = True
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
                        equated_by_naming = False
                        just_equated = False
                        equated_source = frozenset()
                        matched_denial = True
                        break
                if matched_denial:
                    break
            if matched_denial:
                continue

            post_sever = entry.get("post_sever")
            if equated and post_sever is not None:
                severed_labels, live_groups = post_sever
                if (active_pair & severed_labels) and not any(active_pair <= grp for grp in live_groups):
                    equated = False
                    equated_by_naming = False
                    just_equated = False
                    named_owner = None
                    named_owner_groups = frozenset()
                    equated_source = frozenset()
                    continue

            if equated:
                if just_equated and _is_role_scope_retracted(denial_stmt, self.current_team):
                    equated = False
                    equated_by_naming = False
                    just_equated = False
                    equated_source = frozenset()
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
                        equated_by_naming = False
                        equated_source = frozenset()
        return equated


def _build_passage_identity_state(statements, *, direct_pronoun_history=None):
    """Build a single-pass identity/naming record for ``statements`` (#2622)."""
    return _PassageIdentityState(statements, direct_pronoun_history=direct_pronoun_history)


def _has_role_identity_pairs(statements, positive_pairs, denial_pairs=None, *, resolved_namings=None,
                             possible_owner=False, passage_state=None):
    if passage_state is None:
        passage_state = _build_passage_identity_state(statements)
    return passage_state.has_identity_pairs(
        positive_pairs, denial_pairs, possible_owner=possible_owner,
    )


def _has_role_identity(statements, subject, tag):
    return _has_role_identity_pairs(statements, [(subject, tag)], [(subject, tag)])


def _is_role_artwork_landmark(landmark, prior_sentences):
    medium = landmark.split()[-1].casefold()
    return bool(re.search(rf"{_DEPICTION_ART_NP}$", landmark, re.I)) or any(
        m["head"].casefold() == medium for sentence in prior_sentences
        if (m := _DEPICTING_SUBJECT_RE.match(sentence)))
