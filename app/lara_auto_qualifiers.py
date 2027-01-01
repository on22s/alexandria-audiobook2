"""Decide whether a report, doubt or condition governs the clause of a quotation.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    _AUTO_AUXILIARY,
    _AUTO_DETERMINER,
    _AUTO_MATRIX_REPORT_POLICIES,
    _AUTO_MODIFIER,
    _AUTO_REPORT_DET,
    _AUTO_REPORT_SUBJECT_POLICIES,
    _AUTO_TIMED_QUALIFIER_POLICIES,
    _CLAUSE_SUBJECT,
    _DURATION,
    _EPISTEMIC_UNCERTAINTY_ADVERB_RE,
    _HISTORY_PAST_VERB,
    _HISTORY_SUBJECT,
    _UNASSERTED,
)
from lara_written_quote_roles import _AUTO_COMMON_WORD
from lara_auto_reading_grammar import (
    _AUTO_BOUND_SINGLE_PREPS,
    _AUTO_CLAUSE_NOMINAL,
    _AUTO_IRREGULAR_PARTICIPLE,
    _AUTO_PERSONAL_READER,
)
from lara_auto_readers import _AUTO_LOCATION_ADJECTIVE
from lara_auto_asides import (
    _AUTO_COMPLEMENT_THAT,
    _AUTO_FRESH_PAST_DAY,
    _AUTO_NEGATION,
    _AUTO_RELATIVE_ASIDE,
    _AUTO_UNASSERTED,
    _blank_auto_spans,
    _get_auto_aside_inner,
    _get_auto_closed_asides,
)

_AUTO_QUALIFIER_OPENER = lazy_compile(
    r"(?:according\s+to|or\s+so|(?:only\s+)?(?:if|unless)|as\s+(?:if|though))\b", re.I)
_AUTO_QUALIFIER_AS_FAR_AS = lazy_compile(r"as\s+far\s+as\b", re.I)
_AUTO_QUALIFIER_AS_FAR_EPISTEMIC = lazy_compile(
    r"\b(?:know[ns]?|knew|tell|remember(?:s|ed)?|recall(?:s|ed)?|believ(?:e|es|ed)|"
    r"suspect(?:s|ed)?|understand(?:s)?|understood|see[ns]?|saw|hear[ds]?|aware)\b", re.I)
# Equative "as <adj/adv> as" introduces timing or manner rather than a report.
_AUTO_QUALIFIER_EQUATIVE_AS = lazy_compile(
    r"as\s+(?!far\s+as\b|the\b|an?\b|this\b|that\b|these\b|those\b|"
    r"my\b|your\b|his\b|her\b|its\b|our\b|their\b|"
    r"was\b|were\b|is\b|are\b|had\b|has\b|have\b)[\w'-]+\s+as\b", re.I)
# "as Tom as well as Harrow believed", "as Tom as well believed": the second
# "as" opens "as well" or "as much" rather than the standard of a comparison,
# so "Tom" is (part of) a subject, not an equative head.
_AUTO_QUALIFIER_AS_COORDINATOR = lazy_compile(r"\s+(?:well|much)\b", re.I)
_AUTO_QUALIFIER_STRANDED_PREP = lazy_compile(r"\s+(?:at|to|of|on|upon|about|for|against|with|over|by)\b", re.I)
# "as for", "as to" and "as against" set a topic or a contrast. The source
# group can name where the host claim came from, as "according to" does
# ("as per the report", "as in the clerk's account", "as of today's report",
# "as with the clerk's other claims"), so its lead cannot decide alone (#2625).
_AUTO_QUALIFIER_PREP_AS = lazy_compile(r"as\s+(?:(?P<source>per|in|of|at|with)|for|to|against)\b", re.I)
_AUTO_QUALIFIER_NON_COMMENT_LEAD = lazy_compile(
    r"(?:which|who|whom|whose|that|where|when|whenever|wherever|while|whilst|"
    r"after|before|until|till|since|once|because|although|though|whereas|even)\b", re.I)
_AUTO_QUALIFIER_FRONTED_ADJUNCT = lazy_compile(
    r"(?:as|when|whenever|while|whilst|after|before|until|till|since|once|"
    r"because|although|though|even)\b", re.I)
_AUTO_QUALIFIER_SEGMENT_LEAD = lazy_compile(
    rf"\b(?:{_AUTO_QUALIFIER_OPENER.pattern}|{_AUTO_QUALIFIER_FRONTED_ADJUNCT.pattern})", re.I)
_AUTO_QUALIFIER_HEAD_SUBORDINATOR = lazy_compile(
    r"\b(?:when|whenever|while|whilst|before|after|until|till|since|because|"
    r"although|though|if|unless|whether|whereas)\b", re.I)
_AUTO_QUALIFIER_NOUN_PREFIX = lazy_compile(
    r"(?:^|\s)(?:the|an?|this|that|these|those|my|your|his|her|its|our|their|"
    r"some|any|each|every|no|such|[\w’'-]+[’']s)\s+$", re.I)
_AUTO_QUALIFIER_CLAUSE_NEG = lazy_compile(
    r"\b(?:not|never|no\s+longer|nobody|no\s+one|none|neither|nor|no(?!\s+doubt\b)|"
    r"hardly|scarcely|(?:fail(?:s|ed)?|refus(?:e|es|ed)|unable)\s+to)\b|n[’']t\b", re.I)
_AUTO_QUALIFIER_EPISTEMIC_ADV = lazy_compile(
    r"\b(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"allegedly|reportedly|purportedly|ostensibly|mistakenly|wrongly|falsely|incorrectly)\b", re.I)
_AUTO_QUALIFIER_BARE_UNCERTAIN = lazy_compile(
    r"(?:(?:not|never)\s+(?:confirmed|verified|proved|proven|established|certain|sure)|"
    r"unconfirmed|unverified|uncertain|unclear|doubtful|questionable|"
    r"purportedly|ostensibly|rumou?red|alleged|supposed|suspected)", re.I)
_AUTO_QUALIFIER_VERB = lazy_compile(
    r"\b(?:"
    r"(?P<report>claim(?:s|ed)?|suppos(?:e|es|ed)|imagin(?:e|es|ed)|pretend(?:s|ed)?|"
    r"guess(?:es|ed)?|assum(?:e|es|ed)|believ(?:e|es|ed)|thinks?|thought|says?|said|"
    r"insist(?:s|ed)?|alleg(?:e|es|ed)|rumou?r(?:s|ed)?|argu(?:e|es|ed)|"
    r"suggest(?:s|ed)?|suspect(?:s|ed)?|speculat(?:e|es|ed)|surmis(?:e|es|ed)|"
    r"presum(?:e|es|ed)|reckon(?:s|ed)?|report(?:s|ed)?|seem(?:s|ed)?|appear(?:s|ed)?|"
    r"theori[sz](?:e|es|ed)|conjectur(?:e|es|ed)|hypothesi[sz](?:e|es|ed))|"
    r"(?P<challenge>den(?:y|ies|ied)|doubt(?:s|ed)?|disput(?:e|es|ed)|question(?:s|ed)?|"
    r"contest(?:s|ed)?|challeng(?:e|es|ed)|contradict(?:s|ed)?|refut(?:e|es|ed)|reject(?:s|ed)?)|"
    r"(?P<factive>confirm(?:s|ed)?|verif(?:y|ies|ied)|prov(?:e|es|ed)|proven|"
    r"show(?:s|ed)?|shown|establish(?:es|ed)?|record(?:s|ed)?|not(?:es|ed)|"
    r"certif(?:y|ies|ied)|demonstrat(?:e|es|ed)|attest(?:s|ed)?)|"
    r"(?P<uncertain_adj>unconfirmed|unverified|uncertain|unclear|doubtful|questionable)"
    r")\b", re.I)
# The fresh policy's report list (#2625): the reporting verbs above plus the
# public verbs of Biber (1988), as listed in Nini's Multidimensional Analysis
# Tagger, that report a statement without presupposing it and take no person
# object. Factive (admit, disclose), commissive (promise, vow), predictive
# (predict, forecast), person-object (warn, tell) and multi-sense (add,
# repeat, reply, write) verbs are left out: the Step 1 model decides them.
# Saved grammars keep _AUTO_QUALIFIER_VERB, so archived runs replay unchanged.
_AUTO_PUBLIC_REPORT_VERB = (
    r"affirm(?:s|ed)?|announc(?:e|es|ed)|assert(?:s|ed)?|boast(?:s|ed)?|comment(?:s|ed)?|"
    r"complain(?:s|ed)?|contend(?:s|ed)?|declar(?:e|es|ed)|explain(?:s|ed)?|hint(?:s|ed)?|"
    r"maintain(?:s|ed)?|mention(?:s|ed)?|proclaim(?:s|ed)?|protest(?:s|ed)?|remark(?:s|ed)?|"
    r"stat(?:e|es|ed)|swear(?:s)?|swore|sworn|testif(?:y|ies|ied)")
_AUTO_FRESH_QUALIFIER_VERB = lazy_compile(_AUTO_QUALIFIER_VERB.pattern.replace(
    "(?P<report>", f"(?P<report>{_AUTO_PUBLIC_REPORT_VERB}|", 1), re.I)
_AUTO_QUALIFIER_ADJUNCT_PIECE = (
    r"(?:"
    r"(?:earlier|later|then|now|once|still|already|recently|yesterday|today|tonight|"
    r"beforehand|afterwards?|here|there|too|also|indeed|widely|openly|privately|"
    r"quietly|briefly|wrongly|falsely|mistakenly|incorrectly|apparently|supposedly|"
    r"allegedly|reportedly|perhaps|so\s+far|"
    r"at\s+(?:first|all|least|once|noon|midnight|dawn|dusk)|"
    r"at\s+(?:the|that)\s+(?:time|moment|point|hour|meeting|hearing|trial|reading)|"
    r"on\s+(?:that|the)\s+(?:day|morning|evening|night|occasion)|"
    r"for\s+(?:a\s+(?:while|moment|time)|days|hours|minutes|weeks|years|some\s+time)|"
    r"by\s+(?:then|noon|midnight|now))|"
    r"(?:by|to)\s+(?:(?:the|an?|this|that|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}(?:no\s+one|[\w’'-]+)|"
    r"(?:in|during|before|after|since|from|until|till|over|throughout|within)\s+"
    r"(?:(?:the|an?|this|that|these|those|his|her|their|our|my|your|each|every|some|any|no)\s+)?"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+"
    r")"
)

# A measure needs a temporal head: "a second earlier" leaves the report's
# object open, whereas "a second code earlier" supplies that object.
_AUTO_REPORT_TIME = (
    rf"(?:(?:(?:only|just|about|nearly|almost)\s+)?{_DURATION}\s+"
    r"(?:ago|before|after|earlier|later|previously|afterwards?)|"
    r"(?:just|right|only|even)\s+(?:then|now|today|yesterday|tonight)|"
    r"(?:shortly|immediately|long|much|slightly|a\s+little)\s+(?:before|after|earlier|later)|"
    r"(?:last|this|that|the\s+(?:previous|following))\s+(?:very\s+)?"
    r"(?:morning|afternoon|evening|night|week|month|year))"
)


# Fresh policy builds its past-day tails from _AUTO_FRESH_PAST_DAY (single source,
# Rule 15) so a past date can never both date an emission and look like the
# report verb's overt object (#2625 round 34). Saved grammars keep _AUTO_REPORT_TIME.
# A short adjunct may come before the past day: a preposition and up to two
# words ("at 5 p.m. yesterday", "at six last night") or an -ly adverb ("loudly
# yesterday"). A clock time or an adverb then cannot make the past day look
# like part of the verb's object, while "said the code the day before" keeps
# its object (#2691).
_AUTO_PAST_DAY_ADJUNCT = rf"(?:(?:{_AUTO_BOUND_SINGLE_PREPS})\s+(?:[\w.’'-]+\s+){{0,2}}|[\w’'-]+ly\s+)"
_AUTO_FRESH_REPORT_TIME = rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_PAST_DAY_ADJUNCT}?(?:{_AUTO_FRESH_PAST_DAY.pattern}))"


def _compile_auto_qualifier_tail(adjunct):
    return lazy_compile(
        rf"^(?:\s+to\s+(?:have\s+)?(?:know[ns]?|verif(?:y|ied)|confirm(?:ed)?|prov(?:e|ed|en)|"
        rf"believ(?:e|ed)|suspect(?:ed)?|remember(?:ed)?|recall(?:ed)?|seen|heard|witnessed))?"
        rf"(?:\s+{adjunct}){{0,2}}\s*$", re.I)


_AUTO_TIMED_QUALIFIER_TAIL = _compile_auto_qualifier_tail(rf"(?:{_AUTO_REPORT_TIME}|{_AUTO_QUALIFIER_ADJUNCT_PIECE})")
_AUTO_QUALIFIER_TAILS = {
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES: _compile_auto_qualifier_tail(_AUTO_QUALIFIER_ADJUNCT_PIECE),
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    MATRIX_REPORT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES: _AUTO_TIMED_QUALIFIER_TAIL,
    True: _compile_auto_qualifier_tail(
        rf"(?:{_AUTO_FRESH_REPORT_TIME}|(?:in|during|from)\s+\d+\s*–\s*\d+|{_AUTO_QUALIFIER_ADJUNCT_PIECE})"),
}

# Read the finite matrix predicate from the left. Once its subject and verb
# are accounted for, the existing tail grammar decides whether its object
# is open. The spelling or length of an embedded subject is immaterial.
_AUTO_REPORT_GOVERNOR = lazy_compile(rf"\b(?:{_AUTO_QUALIFIER_VERB.pattern}|{_HISTORY_PAST_VERB})\b", re.I)
# A restrictive relative in the matrix subject has its own finite head.
# Once its predicate and object are complete, the matrix report can follow.
_AUTO_REPORT_RELATIVE_HEAD = lazy_compile(
    rf"\b(?:(?i:who|whom|that)(?:\s+{_CLAUSE_SUBJECT})?|"
    rf"(?i:which|whose)(?:\s+{_AUTO_CLAUSE_NOMINAL})?)"
    rf"(?:\s+(?i:{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}))*\s+$")
_AUTO_REPORT_NOMINAL_LEAD = lazy_compile(
    rf"{_AUTO_DETERMINER}\s+(?:{_AUTO_MODIFIER}\s+)*$", re.I)
_AUTO_REPORT_ADVERB = rf"(?:{_AUTO_MODIFIER}|very|too|so|much|more|less|most|least|rather|quite|well|all|never)"
_AUTO_REPORT_PARTICIPLE = rf"(?:[\w’'-]+ed|{_AUTO_IRREGULAR_PARTICIPLE})"
_AUTO_REPORT_NOUN = (
    rf"(?!(?:{_AUTO_REPORT_DET}|{_AUTO_AUXILIARY}|{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    rf"who|whom|whose|which|and|but|or|of|that|just|earlier|later|yesterday|today|tonight|"
    rf"tomorrow|last|next|all|{_HISTORY_PAST_VERB}|thought)\b){_AUTO_COMMON_WORD}")
_AUTO_REPORT_PREMODIFIERS = lazy_compile(
    rf"^(?:{_AUTO_REPORT_DET}\s+)?(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{0,3}}"
    rf"(?:(?:{_AUTO_REPORT_ADVERB}\s+){{0,4}}{_AUTO_REPORT_PARTICIPLE}\s+){{1,3}}"
    rf"(?=(?P<head>(?-i:(?=[a-z])){_AUTO_REPORT_NOUN}\b))", re.I)
# Two adjacent subjects can introduce an object relative without "whom".
# A preposition between them instead attaches a noun to the matrix subject.
_AUTO_REPORT_NP = rf"(?:{_AUTO_REPORT_DET}\s+)?{_AUTO_REPORT_NOUN}(?:\s+{_AUTO_REPORT_NOUN}){{0,3}}?"
_AUTO_REPORT_PERSON = rf"(?:{_AUTO_PERSONAL_READER}|it)"
_AUTO_REPORT_NAME = r"(?-i:[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,2})"
_AUTO_REPORT_REL_SUBJECT = (
    rf"(?:{_AUTO_REPORT_PERSON}|{_AUTO_REPORT_NAME}|{_AUTO_REPORT_DET}\s+{_AUTO_REPORT_NOUN}"
    rf"(?:\s+{_AUTO_REPORT_NOUN}){{0,2}}?|(?=[a-z]+s\b){_AUTO_REPORT_NOUN})")
_AUTO_REPORT_REL_PREDICATE = (
    rf"(?:{_AUTO_REPORT_ADVERB}\s+){{0,2}}(?:"
    rf"(?:{_AUTO_AUXILIARY}|did|does|do|have)\s+(?:(?:not|been|{_AUTO_MODIFIER})\s+){{0,3}}[\w’'-]+|"
    rf"{_HISTORY_PAST_VERB}|{_AUTO_QUALIFIER_VERB.pattern}|[a-z]+s)")
_AUTO_REPORT_OBJECT_RELATIVE = lazy_compile(
    rf"{_AUTO_REPORT_NP}(?:\s+(?:of|{_AUTO_BOUND_SINGLE_PREPS})\s+{_AUTO_REPORT_NP}){{0,2}}?"
    rf"\s+(?:(?P<marker>whom|which|that)\s+)?(?P<actor>{_AUTO_REPORT_REL_SUBJECT})"
    rf"\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
_AUTO_REPORT_EMBEDDED_CLAUSE = lazy_compile(
    rf"\s+(?:that\s+)?{_AUTO_REPORT_REL_SUBJECT}\s+{_AUTO_REPORT_REL_PREDICATE}\b", re.I)
# "after the hearing" can date the relative, or "after the clerk guessed" can
# be a clause that leaves no matrix verb. Neither reading is chosen.
_AUTO_REPORT_RELATIVE_SUBORDINATE = lazy_compile(rf"\s+{_AUTO_QUALIFIER_HEAD_SUBORDINATOR.pattern}", re.I)


def _get_auto_report_subject_span(clause):
    """Return (relative_start, end) for subject material that cannot predicate this clause.

    clause[relative_start:end] is a relative inside the subject. Its negation
    does not apply to the matrix report. An unclear subject keeps the
    shorter span instead of guessing a longer one.
    """
    nominal = base = 0
    modifiers = _AUTO_REPORT_PREMODIFIERS.match(clause)
    # A participle modifies the next noun only if that subject still has a
    # verb ("the much disputed account suggested", not "reported yesterday").
    if modifiers and _AUTO_REPORT_GOVERNOR.search(clause, modifiers.end("head")):
        nominal, base = modifiers.end(), modifiers.end("head")
    relative = _AUTO_REPORT_OBJECT_RELATIVE.match(clause, nominal)
    if not relative:
        return base, base
    # A finite verb between the purported subjects instead introduces a
    # complement ("the guide says the clerk thinks ...").
    for verb in _AUTO_REPORT_GOVERNOR.finditer(clause, nominal, relative.start("actor")):
        prefix = clause[nominal:verb.start()]
        if prefix.strip() and not _AUTO_QUALIFIER_NOUN_PREFIX.search(prefix):
            return base, base
    end = relative.end()
    # The relative can itself contain a finite complement. Leave room for
    # the matrix verb after it ("the guide we thought Nola had seen said").
    while embedded := _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end):
        if not _AUTO_REPORT_GOVERNOR.search(clause, embedded.end()):
            break
        end = embedded.end()
    # A name can also complete the original subject ("the guide Inez",
    # "Lena Torres"). Without a separate matrix verb, keep that reading.
    if (not relative["marker"] and not re.fullmatch(_AUTO_REPORT_PERSON, relative["actor"], re.I)
            and re.fullmatch(_AUTO_REPORT_NAME, relative["actor"])
            and (not _AUTO_REPORT_GOVERNOR.search(clause, end)
                 or _AUTO_REPORT_EMBEDDED_CLAUSE.match(clause, end))):
        return base, base
    if _AUTO_REPORT_RELATIVE_SUBORDINATE.match(clause, end):
        return base, base
    return relative.start("marker" if relative["marker"] else "actor"), end


_AUTO_QUALIFIER_BARE_PASSIVE = frozenset({"rumored", "rumoured", "alleged", "supposed", "suspected"})


def _get_auto_matrix_report_end(clause, allowed_tail, start):
    """Find the last offset that can supply the host report predicate."""
    for predicate in _AUTO_REPORT_GOVERNOR.finditer(clause, start):
        before = clause[:predicate.start()]
        if (not before.strip() or _AUTO_QUALIFIER_NOUN_PREFIX.search(before)
                or _AUTO_REPORT_NOMINAL_LEAD.fullmatch(before)
                or _AUTO_REPORT_RELATIVE_HEAD.search(before)):
            continue
        tail = clause[predicate.end():]
        # A generic past participle can modify a subject ("well trained
        # inspector"). Require an overt clause before treating it as a
        # matrix verb outside the report vocabulary.
        if not predicate.lastgroup and not (_AUTO_RELATIVE_ASIDE.match(tail) or _HISTORY_SUBJECT.match(tail)):
            continue
        conjunction = re.search(r"\s+(?:and|or|but)\s+", tail, re.I)
        if conjunction and allowed_tail.fullmatch(tail[:conjunction.start()]):
            continue
        # A nominal report may itself be the subject of the next verb.
        # With no intervening subject, leave that predicate in scope.
        next_word = re.match(r"\s+([\w’'-]+)\b", tail)
        if next_word and (re.fullmatch(_AUTO_AUXILIARY, next_word[1], re.I)
                          or _AUTO_QUALIFIER_VERB.fullmatch(next_word[1])):
            continue
        return predicate.end()
    return len(clause)


class AutoQuoteRoleAbstention(Exception):
    """Auto's rules and the dependency parse did not confirm the same report verb (#2625).

    Raised while one quote's role is being decided. The quote is then left
    to the Step 1 model, exactly as an ambiguous reading is.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# Recorded when a qualifier, aside or fronted clause would mark a device's own
# emission unasserted. The fresh policy never lets that force speech: a
# temporal or manner reading ("as the sun appeared", "as if in reply")
# asserts the emission, and neither the rules nor the parse can tell (#2625).
EMISSION_FRAME_QUALIFIER = "emission_frame_qualifier"


def _is_auto_predicate_qualifier(inner, *, qualifier_policy=False, factive_qualifies=False):
    """Whether this aside qualifies the host claim rather than describing its subject.

    The fresh policy (True) is report_subject_v1's grammar with the longer
    report list, accepted only when a dependency parse picks the same matrix
    report verb. Otherwise it raises AutoQuoteRoleAbstention.
    factive_qualifies (fresh policy only) counts an asserted factive report
    as a qualifier too; saved grammars never see it.
    """
    if qualifier_policy is not True:
        return _get_auto_predicate_qualifier_reading(inner, qualifier_policy=qualifier_policy)[0]
    result, verb = _get_auto_predicate_qualifier_reading(
        inner, qualifier_policy=True, report_verbs=_AUTO_FRESH_QUALIFIER_VERB,
        factive_qualifies=factive_qualifies)
    if verb is not None:
        import quote_role_parser
        reason = quote_role_parser.get_report_verb_disagreement(
            *verb, report_verb_pattern=_AUTO_FRESH_QUALIFIER_VERB)
        if reason:
            raise AutoQuoteRoleAbstention(reason)
    return result


def _get_auto_predicate_qualifier_reading(inner, *, qualifier_policy=False, report_verbs=_AUTO_QUALIFIER_VERB,
                                          factive_qualifies=False):
    """Return (qualifies, verb) under one saved grammar.

    verb is (clause, start, end) for the matrix report verb the grammar chose,
    or None when no report verb could decide the answer. report_verbs is the
    report list the clause is read with; saved grammars keep the default.
    factive_qualifies makes a factive report qualify even when not negated.
    """
    nested = _get_auto_closed_asides(inner, fresh=qualifier_policy is True)
    blanked = _blank_auto_spans(inner, nested)
    lead_trim = len(blanked) - len(blanked.lstrip())
    body = blanked.strip()
    if not qualifier_policy:
        if re.match(r"(?:according\s+to|or\s+so|if|unless|as\s+(?:if|though))\b", body, re.I):
            return True, None
        if re.match(r"as\s+", body, re.I):
            return bool(_AUTO_UNASSERTED.search(body) or _AUTO_NEGATION.search(body)
                        or re.search(r"\bsuspect(?:s|ed)?\b", body, re.I)), None
        # A complete comment clause ("the clerk guessed") can qualify the
        # interrupted predicate. A relative with its own complement cannot.
        report = _AUTO_UNASSERTED.search(body)
        return bool((report and report.end() == len(body) and not _AUTO_RELATIVE_ASIDE.match(body))
                    or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body) or _UNASSERTED.fullmatch(body)), None
    if not body:
        return False, None
    if _AUTO_QUALIFIER_OPENER.match(body):
        return True, None
    if far := _AUTO_QUALIFIER_AS_FAR_AS.match(body):
        if _AUTO_QUALIFIER_AS_FAR_EPISTEMIC.search(body):
            return True, None
        # "as far as the gate" and "as far as the clerk could judge" differ
        # only by a verb the list lacks, so the rules name no verb (#2625).
        return False, (body[far.end():].lstrip(), None, None)
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.fullmatch(body)
            or _UNASSERTED.fullmatch(body)
            or _AUTO_QUALIFIER_BARE_UNCERTAIN.fullmatch(body)):
        return True, None
    # A lead that can also attribute the host names no verb, so the saved
    # grammars' False stands for them while the fresh policy abstains (#2625).
    if equative := _AUTO_QUALIFIER_EQUATIVE_AS.match(body):
        if _AUTO_QUALIFIER_AS_COORDINATOR.match(body, equative.end()):
            return False, (body[2:].lstrip(), None, None)
        return False, None
    if prep := _AUTO_QUALIFIER_PREP_AS.match(body):
        return False, ((body[prep.end():].lstrip(), None, None) if prep["source"] else None)
    lead = re.match(r"(?P<kind>as|so)\s+", body, re.I)
    if lead:
        has_as = lead["kind"].casefold() == "as"
        clause_offset = lead.end()
        clause = body[clause_offset:]
    else:
        if _AUTO_QUALIFIER_NON_COMMENT_LEAD.match(body):
            # "even though" and "even if" are settled by their subordinator;
            # "even as the clerk suspected" and "even the clerk claimed" can
            # attribute the host, so the rules name no verb for them.
            even = re.match(r"even\s+", body, re.I)
            if even and not _AUTO_QUALIFIER_HEAD_SUBORDINATOR.match(body, even.end()):
                return False, (body[even.end():], None, None)
            return False, None
        has_as = False
        clause_offset = 0
        clause = body
    # An evidential/comment clause qualifies the host only when its verb takes
    # a gap complement (the host claim) rather than an overt object or nested clause.
    allowed_tail = _AUTO_QUALIFIER_TAILS[qualifier_policy]
    relative_start, subject_end = _get_auto_report_subject_span(clause) if qualifier_policy in _AUTO_REPORT_SUBJECT_POLICIES else (0, 0)
    stop = (_get_auto_matrix_report_end(clause, allowed_tail, subject_end)
            if qualifier_policy in _AUTO_MATRIX_REPORT_POLICIES else len(clause))
    examined = None
    stranded = False
    for match in report_verbs.finditer(clause, subject_end, stop):
        head = clause[:match.start()]
        tail = clause[match.end():]
        if _AUTO_QUALIFIER_HEAD_SUBORDINATOR.search(head) or _AUTO_QUALIFIER_NOUN_PREFIX.search(head):
            continue
        examined = verb = (clause, match.start(), match.end())
        if not allowed_tail.fullmatch(tail):
            # An overt clausal complement can contain another report verb.
            # That embedded verb cannot supply the matrix report's missing object.
            if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and _AUTO_COMPLEMENT_THAT.match(tail.lstrip()):
                return False, verb
            # "as the clerk hinted at": a stranded preposition leaves its
            # object, which can be the host claim, unsaid rather than overt.
            prep = _AUTO_QUALIFIER_STRANDED_PREP.match(tail)
            stranded = stranded or bool(prep and allowed_tail.fullmatch(tail[prep.end():]))
            continue
        verb_end = lead_trim + clause_offset + match.end()
        if any(start >= verb_end and not allowed_tail.fullmatch(" " + _get_auto_aside_inner(inner, start, stop).strip())
               for start, stop in nested):
            continue
        # A relative inside the subject does not negate the matrix verb.
        scope = clause[:relative_start] + clause[subject_end:match.start()]
        negated = bool(_AUTO_QUALIFIER_CLAUSE_NEG.search(scope) or _AUTO_QUALIFIER_CLAUSE_NEG.search(tail))
        if not has_as and not lead and not head.strip():
            # Bare single-word forms without a subject only qualify as passive
            # uncertainty/report participles or negated verifications.
            if not (match["uncertain_adj"] or match[0].casefold() in _AUTO_QUALIFIER_BARE_PASSIVE
                    or (match["factive"] and negated)):
                continue
        if _AUTO_QUALIFIER_EPISTEMIC_ADV.search(head) or _AUTO_QUALIFIER_EPISTEMIC_ADV.search(tail):
            return True, verb
        if match["report"]:
            return True, verb
        if match["challenge"] or match["uncertain_adj"]:
            return not negated, verb
        if match["factive"]:
            return negated or factive_qualifies, verb
    if stranded:
        # The rules cannot tell that gap from an object, so they name no verb.
        return False, (clause, None, None)
    # Every report verb took an overt object, or a non-report governor bounded
    # the search before any report verb was examined. That governor has an
    # overt clause after it, so it answers False whether or not it reports;
    # the parse must confirm it is the matrix verb.
    if stop < len(clause):
        bound = re.search(r"\S+$", clause[:stop])
        if bound is not None and (examined is not None or (
                report_verbs.search(clause)
                and not report_verbs.fullmatch(bound[0]))):
            return False, (clause, bound.start(), stop)
    if examined is None:
        # The rules named no listed matrix verb: a head subordinator or noun
        # prefix hid one, or the verb ("announced") is not on the list. No
        # token can be compared, so the clause is left to the Step 1 model (#2625).
        return False, (clause, None, None)
    return False, examined
