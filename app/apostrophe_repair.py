"""Restore apostrophes that a source lost to spaces.

WHY THIS EXISTS. 9 of PDNC's 28 novels ship a novel_text.txt with ZERO
apostrophes of either kind - the character was replaced by a SPACE, so the text
reads "don t", "Miller s", "I m". Measured 2026-09-03; the same novels'
quotation_info.csv still has its apostrophes, so the loss is upstream in PDNC's
plain-text extraction, not in anything this repo does.

WHY IT MATTERS MORE THAN IT LOOKS. generate_script cannot pass its quality gate
on such a book EVER: the model is told to preserve the author's text, writes
"don't" where the source says "don t", and validate_chunk_quality scores the
correction as missing content. DaisyMiller burned 129 rejections, three
adaptive splits and a permanent chunk failure before the run gave up. Every
retry reproduces the same "error", so the loop is unwinnable by construction.

CONSERVATIVE BY DESIGN. The transform runs only on a document that shows the
exact damage signature - almost no apostrophes AND a broken contraction (or, in
older prose without contractions, broken possessives). A healthy book is
returned untouched, so this cannot corrupt the 19 novels that are fine or any
normal user input. repair_source_encoding shares the damage test and the two
patterns below, so both repairs agree on what is damaged (#4657).
"""
import re

# Stems that take "'t". `X t` -> `X't` gives don't, isn't, can't, won't.
_STEMS = ("don", "isn", "didn", "doesn", "wasn", "weren", "hasn", "haven",
          "hadn", "couldn", "wouldn", "shouldn", "mustn", "needn", "aren",
          "can", "won", "ain", "shan", "mightn", "daren", "oughtn", "mayn")

# Clitics that follow a word: he s, I m, we re, they ve, you ll, I d.
#
# THE HYPHEN LOOKAHEAD IS LOAD-BEARING. Without it "once re-entered" matches as
# "once" + "re", because \b is satisfied by the hyphen, and the repair emits
# "once're-entered". Measured on 18 novels with ground truth, that single case
# was two thirds of all false insertions - more than every other cause put
# together. CLITIC_END refuses any clitic that is really the head of a hyphenated
# word, or of an elided one: "can t'ink", "Elle s'irrita". Two hyphens are a dash,
# so "he s--gone" is a clitic. "The d--d fool" and "the S-- family" hide a word.
CLITIC_END = r"(?!-(?!-)|(?-i:(?<= [A-Zd]))-|[\u2010\u2011\w]|['\u2019]\w)"
_CLITIC_RE = re.compile(r"\b([A-Za-z]+) (s|re|ve|ll|m|d)" + CLITIC_END, re.IGNORECASE)

# "don t" and "DON T". A capital T after a small letter is an initial: "Don T. Corrin".
BROKEN_NEGATION_RE = re.compile(
    r"\b((?i:%s)) (t|(?<=[A-Z] )T)" % "|".join(_STEMS) + CLITIC_END)

# Older prose can lose every apostrophe and still show no "don t": stripped copies
# of The Scarlet Letter and Ivanhoe hold only "Hester s letter", hundreds of times.
_BROKEN_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,} s(?=\s+[a-z])")
_MIN_BROKEN_NAMES = 3


def looks_damaged(text):
    """-> True only for the upstream signature, never for healthy text.

    PROPORTION, NOT PRESENCE. An earlier version returned False the moment it
    saw a single apostrophe, and that excluded the WORST-damaged novel in the
    corpus: HowardsEnd carries exactly one apostrophe - inside a quoted verse -
    against 763 broken contractions. A healthy book has thousands of
    apostrophes and no broken contractions, so the two populations are orders
    of magnitude apart and a ratio separates them with room to spare.
    """
    if not text:
        return False
    broken = len(BROKEN_NEGATION_RE.findall(text))
    if not broken:
        broken = len(_BROKEN_NAME_RE.findall(text))
        # "Petr s Janou" is sound Czech ("s" means "with"), and so are its
        # relatives. English prose says "the" far more often than it owns a name.
        if (broken < _MIN_BROKEN_NAMES
                or len(re.findall(r"\bthe\b", text)) <= broken):
            return False
    # NO MINIMUM COUNT for "don t". An earlier floor of five excluded short inputs that are
    # genuinely damaged - a pasted excerpt with two "don t" needs the repair as
    # much as a whole novel does. The RATIO below is what keeps healthy text
    # safe: a book with 2,374 apostrophes and one stray "don t" fails it, while
    # a damaged one has hundreds of breaks against at most a handful.
    apostrophes = text.count("'") + text.count("\u2019")
    return apostrophes <= max(2, broken * 0.05)


def restore_stripped_apostrophes(text):
    """Return (repaired, changes). Healthy text is returned unchanged."""
    if not looks_damaged(text):
        return text, []
    changes = []

    def note(match, after):
        offset = match.start()
        line = text.count("\n", 0, offset) + 1
        changes.append({"offset": offset, "line": line,
                        "before": match.group(0), "after": after,
                        "rule": "stripped_apostrophe"})
        return after

    repaired = BROKEN_NEGATION_RE.sub(
        lambda m: note(m, "%s'%s" % (m.group(1), m.group(2))), text)
    repaired = _CLITIC_RE.sub(
        lambda m: note(m, "%s'%s" % (m.group(1), m.group(2))), repaired)
    return repaired, changes
