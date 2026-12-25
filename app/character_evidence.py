"""Estimate gender from narration for offline casting experiments.

A nearby pronoun may describe another person. In the synthetic example
"S01 watched S02 raise her hand", the possessive belongs to S02. Supply
a roster so the matcher can reject an intervening name. Without a roster,
proximity alone can mislead the matcher.

Use reflexives and body-part possessives only when the evidence exceeds
the count and majority thresholds. The heuristic can abstain and does
not resolve every subordinate clause. The voice routes do not call it.
"""
import re

from speaker_identity import get_case_folded

BODY_PARTS = ("head|face|eyes|eye|hand|hands|shoulder|shoulders|arm|arms|"
              "chest|mouth|lips|hair|body|voice|feet|foot|back|finger|fingers|"
              "neck|throat|cheek|cheeks|brow|fist|fists|knees|legs|leg")

# Window sizes differ because the constructions do. A reflexive can sit further
# from the name ("Vunaro, still shaking, pulled himself up"); a body-part
# possessive is usually adjacent, and a wide window there starts catching other
# people's hands.
REFLEXIVE_WINDOW = 60
POSSESSIVE_WINDOW = 40

MIN_EVIDENCE = 3
MAJORITY = 0.8


def _spans(narration, name, window, tail):
    """Text between `name` and a following construction, for each occurrence."""
    pattern = rf"\b{re.escape(name)}\b([^.!?]{{0,{window}}}?)\b(?:{tail})\b"
    return [m.group(1) for m in re.finditer(pattern, narration, re.I)]


# Capitalised words that are not people. Kept deliberately short: this list
# exists to stop the commonest false blocks, not to enumerate English. A word
# wrongly treated as a name costs one abstention; a name wrongly treated as a
# word costs a wrong gender, which is the failure that shipped.
_NOT_NAMES = frozenset("""
a an and as at but by for from he her here his i if in into is it its my no not
of on or she so that the their them then there they this to too was we what
when where which who with you your mr mrs ms dr sir lady lord miss master
monday tuesday wednesday thursday friday saturday sunday january february
march april may june july august september october november december god
""".split())

_CAP_TOKEN = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")


def _has_unknown_name(span, name):
    """Is there a name-like token in this span other than the target?

    WHY THIS EXISTS SEPARATELY FROM `others`. The intervening-name rule needed
    a roster, and an external review pointed out the obvious consequence: with
    no roster the original false attribution simply returns. "Vunaro watched
    Nelora raise her hand" scores FEMININE for Vunaro again, because nothing
    knows Nelora is a person. A rule that only works when the caller supplies
    the answer is not much of a rule.

    So a capitalised, non-sentence-initial token that is not the target and not
    a common capitalised non-name is treated as an intervening character. That
    is a guess, and it will sometimes be a place or a fictional noun - but the
    guess is asymmetric on purpose. Blocking wrongly costs one piece of
    evidence out of hundreds; not blocking costs a character the wrong voice.

    Sentence-initial words are exempt because every sentence starts capitalised
    and treating those as names would block essentially everything.
    """
    target = {get_case_folded(p) for p in str(name).split()}
    for match in _CAP_TOKEN.finditer(span):
        token = match.group(1)
        low = get_case_folded(token)
        if low in target or low in _NOT_NAMES:
            continue
        return True
    return False


def _count(narration, name, others=(), window_reflexive=REFLEXIVE_WINDOW,
           window_possessive=POSSESSIVE_WINDOW):
    """Count constructions that plausibly bind to `name`.

    THE INTERVENING-NAME RULE IS WHAT MAKES THIS MORE THAN PROXIMITY, and its
    absence was a real defect: "Vunaro watched Nelora raise her hand" matched
    `Vunaro ... her hand` and scored FEMININE for Vunaro. An external review
    reproduced exactly that. A match is now discarded when another known
    character is named between the target and the construction, because the
    nearer name is the likelier subject.

    This is still not parsing. It is a heuristic that abstains more often, and
    it does not claim to resolve subordinate clauses or coordination - those
    are left to `others` catching the second name, and to the majority
    threshold when it does not.
    """
    folded_name = get_case_folded(str(name))
    others_re = "|".join(re.escape(o) for o in others if o and
                         get_case_folded(str(o)) != folded_name)
    blocked = re.compile(rf"\b(?:{others_re})\b", re.I) if others_re else None

    def tally(window, tail):
        hits = 0
        for span in _spans(narration, name, window, tail):
            if blocked and blocked.search(span):
                continue
            if _has_unknown_name(span, name):
                continue
            hits += 1
        return hits

    masc = tally(window_reflexive, "himself")
    masc += tally(window_possessive, rf"his (?:{BODY_PARTS})")
    fem = tally(window_reflexive, "herself")
    fem += tally(window_possessive, rf"her (?:{BODY_PARTS})")
    return masc, fem


def gender_from_narration(narration, name, min_evidence=MIN_EVIDENCE,
                          majority=MAJORITY, aliases=None, roster=None):
    """-> (gender, confidence, evidence dict).

    gender is "male", "female" or "unknown". Confidence is "high" when the
    evidence is plentiful and one-sided, "medium" when it is thinner, and
    "unknown" when the answer is unknown - so a caller can tell a firm reading
    from a marginal one without re-deriving it.
    """
    if not narration or not name:
        return "unknown", "unknown", {"masculine": 0, "feminine": 0}
    # Narration uses whatever the author uses. 'VENTARI VUNARO' reads 0/0
    # because the prose says "Vunaro"; without folding aliases the character
    # with the richest evidence in the book looks like the one with none.
    names = {name} | set(aliases_for(name, aliases))
    # Every OTHER known character blocks a match that would have to reach past
    # them. Without a roster this degrades to the old proximity behaviour, so
    # callers should pass one.
    folded_names = {get_case_folded(str(n)) for n in names}
    others = [o for o in (roster or []) if o and get_case_folded(str(o)) not in folded_names]
    masc = fem = 0
    for candidate in names:
        m, f = _count(narration, candidate, others)
        masc += m
        fem += f
    total = masc + fem
    evidence = {"masculine": masc, "feminine": fem, "total": total}
    if total < min_evidence:
        return "unknown", "unknown", evidence
    share = max(masc, fem) / total
    if share < majority:
        # Genuinely mixed. For an androgynous or non-human character this is
        # the right answer, not a failure to reach one.
        return "unknown", "unknown", evidence
    gender = "male" if masc > fem else "female"
    confidence = "high" if total >= 10 and share >= 0.85 else "medium"
    return gender, confidence, evidence


def aliases_for(name, aliases):
    """Every spelling that resolves to the same character.

    character_aliases.json is {"ALIAS": "CANONICAL"} with inconsistent casing,
    so it is folded and searched in both directions - a canonical name needs
    its aliases, and an alias needs its siblings.
    """
    if not aliases:
        return set()
    # Normalise the WHOLE mapping once. Probing the original dict with three
    # spellings of the query missed any stored key whose casing matched none of
    # them: aliases_for('VUNARO', {'Vunaro': 'VENTARI VUNARO'}) returned an
    # empty set, so a character's evidence was not pooled across spellings.
    folded = {}
    for k, v in aliases.items():
        key = get_case_folded(str(k))
        # An edge that folds onto itself (`KILIÇ` -> `Kılıç` since #2706)
        # names one spelling twice. Skip it, so it never overwrites the edge
        # that leaves the name, or `Kılıç` -> `Hero` is lost (#2717). The
        # name and its target are found without it.
        if get_case_folded(str(v)) == key:
            continue
        folded[key] = str(v)
    folded_name = get_case_folded(str(name))
    target = get_case_folded(folded.get(folded_name, str(name)))
    out = {target}
    for alias, canonical in folded.items():
        if get_case_folded(canonical) == target:
            out.add(alias)
    # Return the ORIGINAL spellings, since they are what the narration uses.
    originals = {str(k) for k in aliases} | {str(v) for v in aliases.values()}
    return {o for o in originals
            if get_case_folded(o) in out and get_case_folded(o) != folded_name}


def narration_text(entries, narrator_names=("NARRATOR",)):
    """Join the narration from an annotated script or chunk list.

    Dialogue is excluded on purpose - it is the source that produced the
    inverted readings this module exists to replace.
    """
    upper = {n.upper() for n in narrator_names}
    return " ".join(
        e["text"] for e in entries
        if isinstance(e, dict) and e.get("text")
        and str(e.get("speaker") or "").upper() in upper)
