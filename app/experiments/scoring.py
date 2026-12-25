"""Compare speaker labels consistently across attribution experiments.

Normalize punctuation and use the fixture's declared aliases. Keep spelling
variants in a separate metric because spelling affects voice assignment.
Require explicit phonetic groups for that metric.
"""
import re

# ASCII-ONLY ALLOW-LISTS DELETE ENTIRE WRITING SYSTEMS. The previous pattern
# was `[^A-Z0-9 ]`, which kept latin letters, digits and space and dropped
# everything else AS PUNCTUATION - so every CJK name normalised to the empty
# string, `same_speaker` hit its `if not b: return False` guard, and every
# Chinese row scored wrong. Measured on the WP2021 arm: 0 of 380 correct,
# with `expected` and `predicted` byte-identical on the rows it refused.
# The real figure is 260 of 380.
#
# Now a DENY-list of punctuation, so any script's letters survive: hanzi,
# kana, hangul, cyrillic, and accented latin (JOSÉ kept its É rather than
# becoming JOS). `_` is removed explicitly because \w keeps it.
#
# This can only make normalize MORE discriminating, never less, so the
# docstring's promise - that it must not merge distinct characters - is
# strengthened rather than weakened. Verified behaviour-identical on English:
# re-scoring the stored RiQuA and PDNC arms gives exactly the same totals.
_PUNCT = re.compile(r"[^\w\s]|_")


def normalize(name):
    """Upper-case, strip punctuation, collapse whitespace.

    Punctuation only: this must not merge distinct characters, and the honorific
    cases it exists for (MR. TERN, MS. SHORT HAIR) differ from every other
    roster entry by more than a full stop.
    """
    return " ".join(_PUNCT.sub("", (name or "").upper()).split())


def alias_groups(*sources):
    """Collect alias groups from any number of fixture-shaped dicts or lists."""
    groups = []
    for source in sources:
        if not source:
            continue
        raw = source.get("aliases", []) if isinstance(source, dict) else source
        for group in raw or []:
            members = {normalize(n) for n in group if n}
            if len(members) > 1:
                groups.append(members)
    return groups


def same_speaker(expected, actual, groups=(), phonetic=False, phonetic_groups=()):
    """Is `actual` the speaker `expected` names?

    `phonetic=True` accepts explicitly declared `phonetic_groups`. Leave it False
    for the headline number and call it twice if you want both - see the module
    docstring for why the two are not the same question.
    """
    a, b = normalize(expected), normalize(actual)
    if not b:
        return False
    if a == b:
        return True
    for group in groups:
        if a in group and b in group:
            return True
    if phonetic:
        # Imported lazily: this module is used by offline analyses that have no
        # reason to pull in the accuracy module's dependencies.
        from attribution_accuracy import same_person_phonetic
        normalized_groups = [{normalize(name) for name in group}
                             for group in phonetic_groups]
        return same_person_phonetic(a, b, (), normalized_groups)
    return False


def roster_membership_names(roster, groups=()):
    """-> every name the shown roster lines stand for, for `in_candidates`.

    WHAT THIS IS FOR. `ExperimentRecord.add` tests candidate membership by
    EXACT match, deliberately, and its own note says what a caller owes it:
    "Pass the names the roster line stands for (canonical and aliases) so
    `in_candidates` means what it says". Two evaluators did not. They passed
    the display roster while scoring `correct` through `same_speaker`, which IS
    alias-aware - so the two fields disagreed by construction, and the
    availability figure was the one that lied.

    ONLY CHARACTERS ACTUALLY ON THE ROSTER ARE EXPANDED. An alias group whose
    members are all absent contributes nothing: the question is what the shown
    lines stand for, not who exists in the book. Widening it to every declared
    name would make `in_candidates` unfalsifiable, which is worse than the bug.
    """
    shown = {normalize(name) for name in roster if name}
    names = set(shown)
    for group in groups:
        if group & shown:
            names |= group
    return sorted(names)
