"""#2331: speech in another quote convention nested inside single-quoted speech.

In a book whose dialogue uses single curly quotes, a chunk that contains a
nested double-quoted phrase was segmented inside out: the nested phrase became
the only speech and the real dialogue became narration. The quote decision
accepted that inverted split and the segment gate rejected the correct one with
mixed_quote_region.

A full single-quote pairing model is out of scope. This fix abstains: when a
double-quoted phrase sits inside matched single-quoted speech, the double quotes
are inner speech, not the chunk's outer convention, so the model is asked. The
same analysis is the gate, so the correct split still has to pass.

The narrow decision is deliberate (rev1 review):
  - only a single-quoted span that nests a paired quote is adopted; a quoted
    title in narration stays narration;
  - nothing is adopted when the chunk already pairs double quotes outside every
    single span, so a double-quoted book keeps main's analysis byte for byte;
  - the gate allows a nested quote mark by POSITION inside an adopted span, not
    by character, so a row that keeps the real outer delimiters still fails.

The rev2 review narrowed it further:
  - in a targeted chunk the gate also accepts a SPOKEN row equal to a complete
    single-quoted span the analysis did not adopt, so the model's correct split
    of sibling speeches passes; "quotes" then abstains from certifying the
    analysis split (`quote_forced`) because it has no model to ask;
  - a possessive after the nested quote (`… the dogs’ bones are here,’`) is not
    the closer;
  - a single-quoted quotation nested inside the speech (`… to ‘Bob’ then …`)
    does not end the outer span; unresolved nesting abstains from adoption;
  - inch marks are measurements, not nested quotes, in both directions;
  - the paragraph search is bounded, and the straight elision guard is tested
    without a second outside double pair.

The rev3 review closed the issue's own `…s’` case and bounded the scan:
  - the possessive lookahead stops at a candidate sibling speech opener, so
    `‘Yes’ she said. ‘He said “run”,’ he said.` finds both spans, abstains, and
    the truthful four-entry split passes the gate on both paths;
  - a failed range that nests a paired quote marks the chunk uncertain:
    `auto`/`lexical` abstain and `quotes` returns `quote_forced`, never
    `quote_presegmented` (the dropped-closer repro, and the British
    multi-paragraph limit);
  - an adversarial all-opener input resumes after a failed range instead of
    rescanning every opener inside it;
  - the three guards that a single removal left green now have their own
    decision/predicate cases without an outside double pair.

The rev4 review repaired the span model itself:
  - a candidate opener that is itself a closed nested quotation is not a
    sibling speech, so `dogs’ “run” and ‘fort’` keeps one span; a candidate
    closed exactly at the later closer where a sentence terminator precedes it
    supports both readings, so the sibling reading is taken and the chunk is
    uncertain;
  - the possessive lookahead skips marks that fail the closer predicate, so
    `dogs’ “it’s loud”` and the straight versions keep one span;
  - in a targeted chunk the gate rejects main's inside-out row whose SPOKEN
    text is only the nested pair while NARRATOR reproduces the span's words
    (32 chunks × 2 gate paths);
  - the uncertainty net ignores a stray straight `'` after sentence
    punctuation and before `-`/`"`, so the three PDNC fixture strings return to
    main's behaviour;
  - the innermost opener of a failed range is recorded as a failed range too,
    so a pair past the outer 500-character bound still abstains;
  - a targeted chunk can also be uncertain, and then the gate is the adopted
    span's, not main's.

The rev5 review closed the possessive INSIDE the nested pair:
  - `“the dogs’ bones”` straddles the `…s’` mark, so the pair was wholly in
    neither half; the lookahead now sees it across the mark and keeps the span,
    so the truthful row passes both gate paths and main's inside-out row does
    not;
  - the no-terminator sibling keeps both spans and stays `quote_forced`: the
    nested reading has no later mark to close the outer span, so the sibling
    reading is forced; `quotes` returns the r3 sibling output (three entries,
    narrating `Yes`), not main's inside-out split, and the truthful four-row
    split passes the gate;
  - the `own == -1` sibling branch is pinned by a mixed-convention chunk.

The gate review of rev5 found the forced reading also matches an UNCLOSED
speech whose candidate nests a pair:
  - British multi-paragraph speech, a chunk-end cut, and a real closer past the
    500-character bound looked the same, so `quotes` certified a wrong split;
    the forced mark is now recorded and the chunk is uncertain: `auto`/`lexical`
    abstain and `quotes` returns `quote_forced`, never `quote_presegmented`;
  - the "no later closer" condition that keeps a CLOSED sibling on one span
    (`… the dogs’ ‘walk “now”’ is the order,’ she said.`) is pinned: one span,
    `quote_presegmented`, truthful row passes, the split-at-the-possessive row
    rejected;
  - the helpers that record ambiguity are named `_record_…` (Rule 16).

The gate review of rev6 added the cross-convention case:
  - the forced branch also fired when the candidate used the OTHER single-quote
    convention, because its own closer is not `end`; `own == end` now keeps that
    mark a possessive and `quotes` certifies the truthful split again;
  - the later-closer lookahead deliberately records nothing;
  - the second M30 chunk (same convention, closed at the later closer) is
    pinned, and `_record_possessive_continuation` is the Rule 16 rename.

The gate review of rev7 found that `own == end` certified wrong splits on
realistic mixed-convention text:
  - `‘Yes’ she said, holding up 'Exhibit “A”' to the jurors’ faces.`: the other
    convention's candidate is also a plausible sibling whose closer lies later,
    so with no later closer the mark must be recorded even though the nested
    reading keeps the span. `quote_forced` replaces the wrong certification;
  - the truthful `mixed_sib_after` one-sentence row still passes both gate
    paths, while its chunk becomes uncertain. The two-sentence family has a
    later closer and stays certified;
  - the scan is memoised per chunk: `_find_single_quote_closer`,
    `_record_single_quote_closer`, `_record_possessive_continuation` and the
    opener walk share one cache, and opener positions/paired-quote checks are
    precomputed. The mixed-input scan is linear and 75 KB completes in under a
    second instead of never finishing.

The rev9 review added no behaviour change:
  - the mixed sub-shape with a later same-convention mark after the closed
    candidate (`… to the jurors’ faces and the boys’ toys.`) still certifies a
    wrong wider span; it is pre-existing and pinned as a known limit;
  - each `limit` component of the memo key now has a discriminating call pair,
    so dropping one fails the key test;
  - the pairless fast path is documented as the only internal difference from
    the uncached walk: the `ambiguous` mark it skips is never read there.
"""
import hashlib
import io
import json
import os
import time
import unittest
from unittest import mock

from pass_quality import (analyze_outer_quote_regions, validate_segment_quality)
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
try:  # Importable on the pre-fix tree, so the differential digest can be checked there.
    from pass_quality import get_single_quoted_speech_spans
except ImportError:  # pragma: no cover - only on origin/main before #2331
    get_single_quoted_speech_spans = None
import pass_quality as pq
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from dialogue_spans import PAIRED
import three_pass_generate as tp


FIRST = "\u2018She told me \u201crun\u201d and I ran,\u2019 said Anna. Ben left."
FIRST_CORRECT = [
    {"type": "SPOKEN", "text": "She told me \u201crun\u201d and I ran,"},
    {"type": "NARRATOR", "text": "said Anna. Ben left."},
]
FIRST_INVERTED = [
    {"type": "NARRATOR", "text": "\u2018She told me "},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": " and I ran,\u2019 said Anna. Ben left."},
]

SECOND = ("\u2018She told me \u201crun\u201d and I ran, and then I hid by the river "
          "until the morning came,\u2019 said Anna.\n\n"
          "\u2018Were you afraid?\u2019 asked Ben.\n\n"
          "\u2018A little,\u2019 said Anna. She looked at the door.")
# Only one span nests a double quote, so only it is adopted; the later plain
# single-quoted speeches stay in the analyzer's narration, but the gate accepts
# the model's correct split of them (rev2 finding 1).
SECOND_NARROW = [
    {"type": "SPOKEN",
     "text": "She told me run and I ran, and then I hid by the river until the morning came,"},
    {"type": "NARRATOR",
     "text": ("said Anna.\n\n"
              "\u2018Were you afraid?\u2019 asked Ben.\n\n"
              "\u2018A little,\u2019 said Anna. She looked at the door.")},
]
SECOND_CORRECT = [
    {"type": "SPOKEN",
     "text": ("She told me \u201crun\u201d and I ran, and then I hid by the river "
              "until the morning came,")},
    {"type": "NARRATOR", "text": "said Anna."},
    {"type": "SPOKEN", "text": "Were you afraid?"},
    {"type": "NARRATOR", "text": "asked Ben."},
    {"type": "SPOKEN", "text": "A little,"},
    {"type": "NARRATOR", "text": "said Anna. She looked at the door."},
]

# rev3 finding 1: an s-final closer before a targeted sibling speech. The
# lookahead used to see the nested pair before the sibling's closer and treat
# `Yes’` as a possessive, then lose both spans, so main's inside-out split was
# certified.
SIBLING_AFTER_S = "\u2018Yes\u2019 she said. \u2018He said \u201crun\u201d,\u2019 he said."
SIBLING_AFTER_S_STRAIGHT = "'Yes' she said. 'He said \"run\",' he said."
SIBLING_AFTER_S_TRUTHFUL = [
    {"type": "SPOKEN", "text": "Yes"},
    {"type": "NARRATOR", "text": "she said."},
    {"type": "SPOKEN", "text": "He said \u201crun\u201d,"},
    {"type": "NARRATOR", "text": "he said."},
]
SIBLING_AFTER_S_STRAIGHT_TRUTHFUL = [
    {"type": "SPOKEN", "text": "Yes"},
    {"type": "NARRATOR", "text": "she said."},
    {"type": "SPOKEN", "text": "He said \"run\","},
    {"type": "NARRATOR", "text": "he said."},
]
SIBLING_AFTER_S_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018Yes\u2019 she said."},
    {"type": "SPOKEN", "text": "He said run,"},
    {"type": "NARRATOR", "text": "he said."},
]
SIBLING_AFTER_S_INVERTED = [
    {"type": "NARRATOR", "text": "\u2018Yes\u2019 she said. \u2018He said"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": ",\u2019 he said."},
]
SIBLING_AFTER_S_STRAIGHT_INVERTED = [
    {"type": "NARRATOR", "text": "'Yes' she said. 'He said \""},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": "\",' he said."},
]

# rev3 finding 1(b): a dropped closer before a targeted sibling leaves an
# unresolvable range that nests a paired quote. Nothing is adopted, so the gate
# stays main's, but the chunk must no longer be certified as presegmented.
DROPPED_CLOSER = "\u2018Hello, she said. \u2018He said \u201crun\u201d,\u2019 he said."
DROPPED_CLOSER_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018Hello, she said. \u2018He said"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": ",\u2019 he said."},
]

# rev3 finding 3: a narration quotation whose only double quotes are nested
# inside it is treated as speech by the decided heuristic. Both the head split
# and main's split are wrong for narration; the truthful whole-NARRATOR row is
# still rejected. Kept, pinned, and listed in Limits.
NARRATION_ONLY_NESTED = "He read \u2018the sign said \u201cclosed\u201d\u2019 twice."
NARRATION_ONLY_NESTED_REGIONS = [
    {"type": "NARRATOR", "text": "He read"},
    {"type": "SPOKEN", "text": "the sign said closed"},
    {"type": "NARRATOR", "text": "twice."},
]
# What origin/main produces for the same chunk (documented in Limits, not
# asserted: the split is wrong too).
MAIN_NARRATION_ONLY_NESTED_REGIONS = [
    {"type": "NARRATOR", "text": "He read \u2018the sign said"},
    {"type": "SPOKEN", "text": "closed"},
    {"type": "NARRATOR", "text": "\u2019 twice."},
]

# rev3 finding 2: guards whose earlier cases were masked by a second outside
# double pair. Each case is a decision difference from its single mutant.
APOSTROPHE_OPENER_GUARD = "He said Anna's \u201cbook\u201d was here, and James' too."
TRAILING_SPACE_OPENER_GUARD = "He said \u2018 \u201crun\u201d and left,\u2019 she said."
INCH_OPENER_PROBE = '6" x"'

STRAIGHT = "'She told me \"run\" and I ran,' said Anna. Ben left."
STRAIGHT_CORRECT = [
    {"type": "SPOKEN", "text": "She told me \"run\" and I ran,"},
    {"type": "NARRATOR", "text": "said Anna. Ben left."},
]
STRAIGHT_INVERTED = [
    {"type": "NARRATOR", "text": "'She told me "},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": " and I ran,' said Anna. Ben left."},
]

CONTROL = "\u2018She told me and I ran,\u2019 said Anna. Ben left."
CONTROL_CORRECT = [
    {"type": "SPOKEN", "text": "She told me and I ran,"},
    {"type": "NARRATOR", "text": "said Anna. Ben left."},
]

DOUBLE_BOOK = "\u201cShe said \u2018run\u2019 and left,\u201d said Anna. Ben left."

# rev1 finding 1: the single span sits inside double-quoted speech, so the
# decision never adopts it. The gate must not whitelist its marks either.
A_CHUNK = "\u201cHe asked \u2018did she say \u201cyes\u201d?\u2019 loudly,\u201d she said."
A_REGIONS = [
    {"type": "SPOKEN", "text": "He asked \u2018did she say yes?\u2019 loudly,"},
    {"type": "NARRATOR", "text": "she said."},
]
A_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "He asked \u2018did she say \u201cyes\u201d?\u2019 loudly,"},
    {"type": "NARRATOR", "text": "she said."},
]
A_KEEPS_OUTER = [
    {"type": "SPOKEN",
     "text": "\u201cHe asked \u2018did she say \u201cyes\u201d?\u2019 loudly,\u201d"},
    {"type": "NARRATOR", "text": "she said."},
]

# rev1 finding 2: a quoted title in narration is not speech.
TITLE = "\u2018He said \u201crun\u201d and left,\u2019 she said. Later \u2018Hamlet\u2019 was banned."
TITLE_REGIONS = [
    {"type": "SPOKEN", "text": "He said run and left,"},
    {"type": "NARRATOR", "text": "she said. Later \u2018Hamlet\u2019 was banned."},
]
TITLE_TRUTHFUL = [
    {"type": "SPOKEN", "text": "He said \u201crun\u201d and left,"},
    {"type": "NARRATOR", "text": "she said. Later \u2018Hamlet\u2019 was banned."},
]

# rev1 finding 3: a possessive or elision before the real closer.
POSSESSIVE_CURLY = "\u2018The dogs\u2019 \u201cbones\u201d are here,\u2019 she said."
POSSESSIVE_STRAIGHT = "'The dogs' \"bones\" are here,' she said."
ELISION = "\u2018We played rock \u2019n\u2019 roll and \u201crock\u201d music,\u2019 he said."
CLOSER_CASES = {
    "possessive curly": (POSSESSIVE_CURLY,
                         "The dogs\u2019 \u201cbones\u201d are here,",
                         "The dogs\u2019 bones are here,",
                         "she said."),
    "possessive straight": (POSSESSIVE_STRAIGHT,
                            "The dogs' \"bones\" are here,",
                            "The dogs' bones are here,",
                            "she said."),
    "elision": (ELISION,
                "We played rock \u2019n\u2019 roll and \u201crock\u201d music,",
                "We played rock \u2019n\u2019 roll and rock music,",
                "he said."),
}

# rev1 finding 4: the single span is a quotation in a double-quoted book's
# narration. The chunk already has depth-0 double speech, so nothing changes.
NARRATION_IN_DOUBLE_BOOK = ("He read \u2018the sign said \u201cclosed\u201d\u2019 twice. "
                            "\u201cLet me in,\u201d said Anna.")
NARRATION_IN_DOUBLE_BOOK_REGIONS = [
    {"type": "NARRATOR", "text": "He read \u2018the sign said"},
    {"type": "SPOKEN", "text": "closed"},
    {"type": "NARRATOR", "text": "\u2019 twice."},
    {"type": "SPOKEN", "text": "Let me in,"},
    {"type": "NARRATOR", "text": "said Anna."},
]

# rev1 finding 5: an inch mark inside an adopted span must stay content and
# must not swallow the attribution.
INCH = "\u2018He is 6\" wide and said \u201chi\u201d,\u2019 she said."
INCH_REGIONS = [
    {"type": "SPOKEN", "text": "He is 6\" wide and said hi,"},
    {"type": "NARRATOR", "text": "she said."},
]
INCH_TRUTHFUL = [
    {"type": "SPOKEN", "text": "He is 6\" wide and said \u201chi\u201d,"},
    {"type": "NARRATOR", "text": "she said."},
]

# rev2 finding 2: a possessive AFTER the nested quote is not the closer.
POSSESSIVE_AFTER = "\u2018He said \u201crun\u201d, and the dogs\u2019 bones are here,\u2019 she said."
POSSESSIVE_AFTER_STRAIGHT = "'He said \"run\", and the dogs' bones are here,' she said."
POSSESSIVE_AFTER_CASES = {
    "curly": (POSSESSIVE_AFTER,
              "He said \u201crun\u201d, and the dogs\u2019 bones are here,",
              "He said run, and the dogs\u2019 bones are here,",
              "He said run, and the dogs",
              "bones are here,\u2019 she said."),
    "straight": (POSSESSIVE_AFTER_STRAIGHT,
                 "He said \"run\", and the dogs' bones are here,",
                 "He said run, and the dogs' bones are here,",
                 "He said run, and the dogs",
                 "bones are here,' she said."),
}

# rev2 finding 3: a single-quoted quotation nested inside the speech.
NESTED_SINGLE_A = "\u2018He said \u201crun\u201d to \u2018Bob\u2019 then left,\u2019 she said."
NESTED_SINGLE_A_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "He said \u201crun\u201d to \u2018Bob\u2019 then left,"},
    {"type": "NARRATOR", "text": "she said."},
]
NESTED_SINGLE_B = "\u2018The word \u2018run\u2019 means \u201cmove fast\u201d,\u2019 she said."
NESTED_SINGLE_B_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "The word \u2018run\u2019 means \u201cmove fast\u201d,"},
    {"type": "NARRATOR", "text": "she said."},
]
# One inner opener, so the depth cannot be resolved; no adoption (abstain).
NESTED_SINGLE_AMBIGUOUS = "\u2018He said \u201crun\u201d to \u2018Bob then left,\u2019 she said."
AMBIGUOUS_CASES = {
    "inner speech": (
        NESTED_SINGLE_AMBIGUOUS,
        [{"type": "NARRATOR", "text": "\u2018He said"},
         {"type": "SPOKEN", "text": "run"},
         {"type": "NARRATOR", "text": "to \u2018Bob then left,\u2019 she said."}]),
    # An inner span that DOES nest a double quote must not be promoted to
    # top-level speech just because the outer opener never closed.
    "inner nesting a double quote": (
        "\u2018He said \u2018did she say \u201cyes\u201d\u2019 then left, she said.",
        [{"type": "NARRATOR", "text": "\u2018He said \u2018did she say"},
         {"type": "SPOKEN", "text": "yes"},
         {"type": "NARRATOR", "text": "\u2019 then left, she said."}]),
}

# rev2 finding 4: an inch mark is a measurement, not a nested quote.
INCH_OUTSIDE = ("\u2018She said \u201crun\u201d,\u2019 Anna said. "
                "The sign is 6\" wide and the post 8\" tall.")
INCH_OUTSIDE_REGIONS = [
    {"type": "SPOKEN", "text": "She said run,"},
    {"type": "NARRATOR",
     "text": "Anna said. The sign is 6\" wide and the post 8\" tall."},
]
INCH_ONLY = "He noted \u20186\" by 8\"\u2019 on the card."
INCH_ONLY_REGIONS = [{"type": "NARRATOR", "text": INCH_ONLY}]

# rev2 finding 6: a straight elision with no second outside double pair.
# Without the guard `'tis` opens a span that closes at a later apostrophe-shaped
# mark either way; with it, both keep main's split.
STRAIGHT_ELISION_ALONE_CASES = {
    "word before closer": (
        "He said 'tis \u201clate\u201d now, and James' book came.",
        [{"type": "NARRATOR", "text": "He said 'tis"},
         {"type": "SPOKEN", "text": "late"},
         {"type": "NARRATOR", "text": "now, and James' book came."}]),
    "review sentence": (
        "He said 'tis \u201clate\u201d now, and 'Hello,' she said.",
        [{"type": "NARRATOR", "text": "He said 'tis"},
         {"type": "SPOKEN", "text": "late"},
         {"type": "NARRATOR", "text": "now, and 'Hello,' she said."}]),
}

# rev2 finding 7: `'Tis`/`'Twas` are ambiguous with the elision apostrophe, so
# main's behaviour is kept (Limits).
STRAIGHT_TIS_REGIONS = [
    {"type": "NARRATOR", "text": "'Tis"},
    {"type": "SPOKEN", "text": "fine"},
    {"type": "NARRATOR", "text": ",' she said."},
]

# rev1 finding 6: paragraph-bounded single quotes are a decided limitation.
BRITISH = ("\u2018She told me \u201crun\u201d and I ran,\n\n"
           "and I kept running,\u2019 said Anna. Ben left.")
BRITISH_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018She told me"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR",
     "text": "and I ran,\n\nand I kept running,\u2019 said Anna. Ben left."},
]
SPLIT_HEAD = "\u2018She told me \u201crun\u201d and I ran,"
SPLIT_HEAD_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018She told me"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": "and I ran,"},
]
SPLIT_TAIL = " and I kept running,\u2019 said Anna."
SPLIT_TAIL_REGIONS = []

# rev1 finding 7: conventions derived from PAIRED.
GUILLEMETS = "\u2018He said \u00abbonjour\u00bb twice,\u2019 she said."
CORNER_BRACKETS = "\u2018He said \u300c\u3053\u3093\u306b\u3061\u306f\u300d twice,\u2019 she said."

# rev4 finding 1: a nested single-quoted quotation is not a sibling speech.
# The sibling-opener bound used to cut the span at `dogs’`, so head certified
# the inverted split. Curly quotes only: straight quotes are accidentally
# immune because the opener and closer are the same character.
POSSESSIVE_NESTED = "\u2018The dogs\u2019 \u201crun\u201d and \u2018fort\u2019 are here,\u2019 she said."
POSSESSIVE_NESTED_TRUTHFUL = [
    {"type": "SPOKEN", "text": "The dogs\u2019 \u201crun\u201d and \u2018fort\u2019 are here,"},
    {"type": "NARRATOR", "text": "she said."},
]
POSSESSIVE_NESTED_INVERTED = [
    {"type": "NARRATOR", "text": "\u2018The dogs\u2019"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": "and \u2018fort\u2019 are here,\u2019 she said."},
]
POSSESSIVE_AFTER_NESTED = ("\u2018He said \u201crun\u201d, and the dogs\u2019 \u2018fort\u2019 "
                           "is here,\u2019 she said.")
POSSESSIVE_AFTER_NESTED_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "He said \u201crun\u201d, and the dogs\u2019 \u2018fort\u2019 is here,"},
    {"type": "NARRATOR", "text": "she said."},
]
POSSESSIVE_AFTER_NESTED_INVERTED = [
    {"type": "SPOKEN", "text": "He said run, and the dogs"},
    {"type": "NARRATOR", "text": "\u2018fort\u2019 is here,\u2019 she said."},
]

# rev4 finding 2: a possessive before a nested quote that contains an
# apostrophe. `later` used to stop at the apostrophe in `it’s`, so the span
# closed at `dogs’` and the inverted split was certified.
def _nested_apostrophe_case(quote_open, quote_close, phrase):
    """`…s’` before a DOUBLE-quoted phrase that itself holds an apostrophe."""
    chunk = ("%sThe dogs%s \"%s\" are here,%s she said."
             % (quote_open, quote_close, phrase, quote_close))
    truthful = ("The dogs%s \"%s\" are here," % (quote_close, phrase))
    analysed = "The dogs%s %s are here," % (quote_close, phrase)
    inverted = [
        {"type": "NARRATOR", "text": "%sThe dogs%s" % (quote_open, quote_close)},
        {"type": "SPOKEN", "text": phrase},
        {"type": "NARRATOR",
         "text": "are here,%s she said." % quote_close},
    ]
    return chunk, truthful, analysed, inverted


NESTED_APOSTROPHE_CASES = {}
for _name, _phrase in (("it's", "it\u2019s loud"),
                       ("don't", "don\u2019t run"),
                       ("I'm", "I\u2019m fine")):
    NESTED_APOSTROPHE_CASES[_name] = _nested_apostrophe_case(
        "\u2018", "\u2019", _phrase)
for _name, _phrase in (("straight it's", "it's loud"),
                       ("straight don't", "don't run"),
                       ("straight I'm", "I'm fine")):
    NESTED_APOSTROPHE_CASES[_name] = _nested_apostrophe_case("'", "'", _phrase)

# rev4 finding 3: the speech's opening words recur in the attribution, so the
# gate's role check found them in the narrator text and accepted main's
# inside-out row. A targeted chunk now treats the adopted span's own text as
# the speech, so the nested pair cannot be the only spoken row.
REPEATED_ATTRIBUTION_PRONOUNS = ("he", "she")
REPEATED_ATTRIBUTION_VERBS = ("said", "asked", "replied", "whispered")
REPEATED_ATTRIBUTION_OBJECTS = ("run", "go", "wait", "hurry")

# rev4 finding 6: resuming at the failed-range end hid a nested failed range.
# Outer opener fails at 501; the inner opener at 499 and its range contain the
# pair `“y”`, so the chunk must be uncertain.
NESTED_FAILED_RANGE = ("\u2018" + "a " * 249
                       + "\u2018x \u201cy\u201d more words and then it ended here ok.")

# rev4 finding 10: one adopted span plus one unresolved range that nests a
# pair. The analysis is targeted (not main's) and uncertain at the same time.
NESTED_AND_UNCERTAIN = ("\u2018He said \u201crun\u201d,\u2019 she said. "
                        "\u2018Then she said \u201cgo\u201d")
NESTED_AND_UNCERTAIN_INVERTED = [
    {"type": "NARRATOR", "text": "\u2018He said"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": ",\u2019 she said. \u2018Then she said \u201cgo\u201d"},
]

# rev5 finding 1: a plural possessive INSIDE the nested pair straddles the
# `…s’` mark, so neither `opener+1..mark` nor `mark+1..later` contained the
# pair. The span closed at the possessive, `auto`/`quotes` certified main's
# inside-out split, and the truthful row failed both gate paths.
POSSESSIVE_INSIDE_WORDS = (("dogs", "bones"), ("boys", "toys"),
                           ("girls", "books"), ("Joneses", "house"),
                           ("soldiers", "rifles"), ("players", "names"),
                           ("guards", "orders"))


def _inside_out_row(chunk, open_mark, close_mark):
    """-> main's inverted split: SPOKEN is only the nested pair."""
    start = chunk.index(open_mark)
    end = chunk.index(close_mark, start + 1)
    return [
        {"type": "NARRATOR", "text": chunk[:start]},
        {"type": "SPOKEN", "text": chunk[start + 1:end]},
        {"type": "NARRATOR", "text": chunk[end + 1:]},
    ]


def _possessive_inside_case(word, noun, outer=("\u2018", "\u2019"),
                            nested=("\u201c", "\u201d"), possessive="\u2019"):
    """-> (chunk, truthful row, main's inside-out row) for `… “the dogs’ …”`."""
    chunk = ("%sHe read %sthe %s%s %s%s aloud,%s she said."
             % (outer[0], nested[0], word, possessive, noun, nested[1],
                outer[1]))
    truthful = [{
        "type": "SPOKEN",
        "text": "He read %sthe %s%s %s%s aloud,"
                % (nested[0], word, possessive, noun, nested[1])},
        {"type": "NARRATOR", "text": "she said."}]
    return chunk, truthful, _inside_out_row(chunk, nested[0], nested[1])


POSSESSIVE_INSIDE_CASES = {}
for _word, _noun in POSSESSIVE_INSIDE_WORDS:
    POSSESSIVE_INSIDE_CASES[_word] = _possessive_inside_case(_word, _noun)
# The straight convention: the possessive and the outer marks are both `'`.
POSSESSIVE_INSIDE_CASES["straight"] = _possessive_inside_case(
    "dogs", "bones", ("'", "'"), ('"', '"'), "'")
POSSESSIVE_INSIDE_CASES["guillemets"] = _possessive_inside_case(
    "dogs", "bones", nested=("\u00ab", "\u00bb"))
POSSESSIVE_INSIDE_CASES["corner brackets"] = _possessive_inside_case(
    "dogs", "bones", nested=("\u300c", "\u300d"))

# rev5 finding 1, with a sibling single quotation beside the nested pair.
SIBLING_POSSESSIVE_INSIDE = ("\u2018He said \u201cthe dogs\u2019 bones\u201d to "
                             "\u2018Bob\u2019,\u2019 she said.")
SIBLING_POSSESSIVE_INSIDE_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "He said \u201cthe dogs\u2019 bones\u201d to \u2018Bob\u2019,"},
    {"type": "NARRATOR", "text": "she said."},
]

# rev5 finding 2: a sibling speech opened after `…s’` with no sentence
# punctuation between. The nested reading has no later mark to close the outer
# span, so it cannot produce a span at all; the lookahead forces the sibling
# reading, and both spans (the `Yes` speech and the `He said “run”,` speech)
# survive. `quotes` returns the r3 sibling output (three entries: it narrates
# `Yes`), not main's inside-out split, and does not certify it.
NO_TERMINATOR_SIBLING = "\u2018Yes\u2019 she said \u2018He said \u201crun\u201d,\u2019 he said."
NO_TERMINATOR_SIBLING_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018Yes\u2019 she said"},
    {"type": "SPOKEN", "text": "He said run,"},
    {"type": "NARRATOR", "text": "he said."},
]

# gate review 1: the forced sibling reading also matches an UNCLOSED speech
# whose candidate nests a pair -- British multi-paragraph speech, a chunk-end
# cut, and a real closer past the 500-character span bound. The mark is now
# recorded, so the chunk is uncertain: `quotes` returns `quote_forced` instead
# of certifying the forced split as `quote_presegmented`.
FORCED_SIBLING_UNCLOSED_CASES = {
    "british multi-paragraph": (
        "\u2018He told \u201cgo\u201d to the dogs\u2019 \u2018walk \u201cnow\u201d\u2019"
        " is the order\n\n\u2018and he said \u201cstop\u201d,\u2019 she said."),
    "chunk-end cut": (
        "\u2018Mum said \u201cfeed the dogs\u201d and the dogs\u2019 \u2018friend "
        "\u201cRex\u201d\u2019 too, and then we"),
    "closer past the 500-character bound": (
        "\u2018He told \u201cgo\u201d to the dogs\u2019 \u2018walk \u201cnow\u201d\u2019"
        " is the order" + " and the night went on" * 22
        + " until night,\u2019 she said."),
}

# gate review 2 (mutation M30): with a later closer the forced branch must NOT
# fire. One span, the truthful row passes both gate paths, and `quotes`
# certifies that split -- removing the "no later closer" condition splits at
# `dogs’` and returns a different (wrong) split.
CLOSED_SIBLING_WITH_LATER_CLOSER = (
    "\u2018He told \u201cgo\u201d to the dogs\u2019 \u2018walk \u201cnow\u201d\u2019"
    " is the order,\u2019 she said.")
CLOSED_SIBLING_WITH_LATER_CLOSER_REGIONS = [
    {"type": "SPOKEN",
     "text": "He told go to the dogs\u2019 \u2018walk now\u2019 is the order,"},
    {"type": "NARRATOR", "text": "she said."},
]
CLOSED_SIBLING_WITH_LATER_CLOSER_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "He told \u201cgo\u201d to the dogs\u2019 \u2018walk \u201cnow\u201d\u2019"
             " is the order,"},
    {"type": "NARRATOR", "text": "she said."},
]
CLOSED_SIBLING_WITH_LATER_CLOSER_WRONG_SPLIT = [
    {"type": "SPOKEN", "text": "He told \u201cgo\u201d to the dogs\u2019"},
    {"type": "SPOKEN", "text": "\u2018walk \u201cnow\u201d\u2019"},
    {"type": "NARRATOR", "text": "is the order,\u2019 she said."},
]

# gate review 1's second M30 chunk: the candidate uses the SAME single-quote
# convention and is closed exactly at the later closer, so `own == end` holds.
# One span; `quotes` certifies the truthful split.
SAME_CONVENTION_CLOSED_SIBLING = (
    "\u2018The dogs\u2019 \u2018game \u201cfetch\u201d\u2019 is fun,\u2019 she said.")
SAME_CONVENTION_CLOSED_SIBLING_TRUTHFUL = [
    {"type": "SPOKEN",
     "text": "The dogs\u2019 \u2018game \u201cfetch\u201d\u2019 is fun,"},
    {"type": "NARRATOR", "text": "she said."},
]

# gate review 2 finding 1 / round 7 item 1: a `…s’` mark before a candidate that
# uses the OTHER single-quote convention and closes BEFORE the speech's real
# closer is a plural possessive, not a sibling. The forced branch assumed the
# candidate's own closer was `end`, which is false across conventions, so it
# split at `dogs’`. With `own == end` the span continues and `quotes` certifies
# the truthful split, as r5 did (the two-sentence form already did on r6's
# dropped-argument change).
MIXED_SIB_AFTER_CASES = {
    # outer and candidate use different conventions, one sentence
    "curly outer, straight candidate": (
        "\u2018The dogs\u2019 'game \u201cfetch\u201d' was fun,\u2019 Anna said.",
        [{"type": "SPOKEN",
          "text": "The dogs\u2019 'game \u201cfetch\u201d' was fun,"},
         {"type": "NARRATOR", "text": "Anna said."}],
        [(0, 1, 34, 34)]),
    "straight outer, curly candidate": (
        "'The dogs' \u2018game \u201cfetch\u201d\u2019 was fun,' Anna said.",
        [{"type": "SPOKEN",
          "text": "The dogs' \u2018game \u201cfetch\u201d\u2019 was fun,"},
         {"type": "NARRATOR", "text": "Anna said."}],
        [(0, 1, 34, 34)]),
    # the gate's two-sentence family (mixed_sib_after), both conventions
    "curly outer, two sentences": (
        "\u2018The dogs\u2019 'game \u201cfetch\u201d' was fun,\u2019 Anna said. "
        "The boys\u2019 toys broke. \u2018He said \u201cstop\u201d,\u2019 Ben said.",
        [{"type": "SPOKEN",
          "text": "The dogs\u2019 'game \u201cfetch\u201d' was fun,"},
         {"type": "NARRATOR",
          "text": "Anna said. The boys\u2019 toys broke."},
         {"type": "SPOKEN", "text": "He said \u201cstop\u201d,"},
         {"type": "NARRATOR", "text": "Ben said."}],
        [(0, 1, 34, 34), (69, 70, 85, 85)]),
    "straight outer, two sentences": (
        "'The dogs' \u2018game \u201cfetch\u201d\u2019 was fun,' Anna said. "
        "The boys' toys broke. 'He said \u201cstop\u201d,' Ben said.",
        [{"type": "SPOKEN",
          "text": "The dogs' \u2018game \u201cfetch\u201d\u2019 was fun,"},
         {"type": "NARRATOR",
          "text": "Anna said. The boys' toys broke."},
         {"type": "SPOKEN", "text": "He said \u201cstop\u201d,"},
         {"type": "NARRATOR", "text": "Ben said."}],
        [(0, 1, 34, 34), (69, 70, 85, 85)]),
}

# rev5 nit 3: a mixed-convention sibling whose straight opener has no closer of
# its own. The `own == -1` branch makes it a sibling, so `Yes’` closes and the
# `Yes` span exists. Removing the branch drops that span (the decisions stay
# the same), so the span list is what pins the branch.
MIXED_CONVENTION_SIBLING = "\u2018Yes\u2019 she said. 'He said \u201crun\u201d,\u2019 he said."
MIXED_CONVENTION_SIBLING_REGIONS = [
    {"type": "NARRATOR", "text": "\u2018Yes\u2019 she said. 'He said"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": ",\u2019 he said."},
]

# rev4 finding 4: the three fixture strings where a stray straight apostrophe
# after sentence punctuation and before `-`/`"` opened a failed range.
# The last two also cross into plain narration before a final repair (#3055).
STRAY_APOSTROPHE_FIXTURES = (
    ("attribution_gold_pdnc_theawakening.json", 404, "prev_context", False),
    ("attribution_gold_pdnc_theawakening.json", 405, "prev_context", True),
    ("attribution_gold_pdnc_emma.json", 1485, "prev_context", True),
)
STRAY_APOSTROPHE_WORDS = ("applicants.", "composed?", "guests.", "visitors?",
                          "readers.", "friends?")
STRAY_APOSTROPHE_TAILS = ("--", "\"")
STRAY_APOSTROPHE_PROSE = ("Bad enough as it is.",
                          "Quite new, in fact, as it happened.")


def _stray_apostrophe_chunks():
    # 6 words x 2 tails x 2 sentences = the review's 24 variants.
    chunks = []
    for prose in STRAY_APOSTROPHE_PROSE:
        for word in STRAY_APOSTROPHE_WORDS:
            for tail in STRAY_APOSTROPHE_TAILS:
                chunks.append(
                    "%s'%s%s \"run,\" said Anna. Ben left."
                    % (word, tail, prose))
    return chunks


# Quote shapes the repository already exercises: #624 run-on quotes, #2314 and
# #2318 inch marks, German low-high, Polish, guillemets, Japanese, full-width,
# straight, multi-paragraph speech, and nested single quotes in a double-quoted
# book. Every one is a double-quoted chunk, so #2331 must not move any of them.
DOUBLE_QUOTED_FIXTURES = (
    "Alice stood. \"Hello.\" Alice waited. \"Goodbye.\" Alice left.",
    "\u201cHello,\u201d she said. \u201cGoodbye.\u201d",
    "\u201cI can't go,\u201d she said. \u201cI won't.\u201d",
    "\u201cFirst,\u201d she said.\n\n\u201cSecond,\u201d he said.",
    "\u201cShe said \u2018run\u2019 and left,\u201d said Anna. Ben left.",
    "\u201cShe said \u2018it is Anna\u2019s book\u2019 and left,\u201d said Ben.",
    "\u201eGuten Tag,\u201c sagte er. \u201eWie geht es?\u201c",
    "\u201eDzie\u0144 dobry,\u201d powiedzia\u0142.",
    "\u00abBonjour,\u00bb dit-elle. \u00ab\u00c7a va?\u00bb",
    "\u300c\u304a\u306f\u3088\u3046\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002\u300c\u5143\u6c17\uff1f\u300d",
    "\uff02Hello\uff02 she said. \uff02Goodbye.\uff02",
    "He is 6\" wide and said \u201cHello.\u201d",
    "He is 6\u201d wide and said \u201cHello.\u201d",
    "\u201cWait!\u201dHaha!\u201dHahaha!\u201d she cried.",
    "\u201cHello.\u201dHaha!\u201d she cried.",
    "She murmured Of course\u2026\u201d, folding the map again. \u201cThen she left.\u201d",
    "\u201c\u2018Nested single quotes\u2019 are decoration here,\u201d he said.",
)


def _decision_and_gate(chunk, auto_quote_roles=True):
    """The user-visible results #2331 must not move for double-quoted chunks.

    Auto quote roles are on, as in the product. Pass False for the reading of
    the pinned e71775d33 baseline, which predates them.
    """
    analysis = analyze_outer_quote_regions(chunk, auto_quote_roles=auto_quote_roles)
    decisions = []
    for mode in ("auto", "quotes", "lexical"):
        entries, resolution = tp.quote_regions_decision(
            mode, chunk, analysis, auto_quote_roles=auto_quote_roles)
        decisions.append({"mode": mode, "entries": entries, "resolution": resolution})
    report = validate_segment_quality(chunk, analysis["regions"],
                                      quote_analysis=analysis)
    decisions.append({"gate": {"passed": report["passed"],
                               "findings": report["findings"]}})
    # The gate recomputes the analysis when no quote_analysis is passed; that
    # path must agree with the analysis-backed one (#2331 review).
    analysis_free = validate_segment_quality(chunk, analysis["regions"])
    decisions.append({"gate_without_analysis": {
        "passed": analysis_free["passed"],
        "findings": analysis_free["findings"],
        "quote_gate": analysis_free["quote_gate"]}})
    return decisions


def _differential_corpus():
    """Chunks outside #2331's targeted shape; every result must match main.

    The targeted shape (a single-quoted span that nests a paired quote in a
    chunk with no other paired speech) is covered by the behaviour tests above,
    not here.
    """
    corpus = list(DOUBLE_QUOTED_FIXTURES)
    names = ("Anna", "Ben", "Cara", "Dan", "Eve", "Finn", "Gus", "Hana")
    verbs = ("said", "asked", "replied", "whispered")
    lines = ("Hello.", "Where did you go?", "I ran to the river.", "Don't wait.")
    replies = ("I stayed.", "A little.", "Not yet.", "Come back.")
    titles = ("Hamlet", "the sign", "the rule")
    possessives = ("bones", "books", "words")
    guillemet_pairs = ("\u00abbonjour\u00bb", "\u300c\u3053\u3093\u306b\u3061\u306f\u300d",
                       "\u300e\u304a\u306f\u3088\u3046\u300f")
    templates = (
        # double-quoted speech with nested single quotes (single-in-double)
        "\u201c{first} \u2018{title}\u2019 {reply}\u201d {verb} {name}.",
        "\u201c{first}\u201d {verb} {name}. The book \u2018{title}\u2019 was banned.",
        # possessives and inch marks inside double-quoted speech
        "\u201cThe dogs\u2019 {noun} are here,\u201d {verb} {name}.",
        "\u201cIt is {number}\" wide,\u201d {verb} {name}.",
        # guillemets and corner brackets inside double-quoted speech
        "\u201cHe said {pair} twice,\u201d {verb} {name}.",
        # run-on quotes and multi-paragraph double speech
        "\u201c{first}\u201d {verb} {name}.\n\n\u201c{reply}\u201d {verb} {other}.",
        "\u201cWait!\u201dHaha!\u201d {verb} {name}.",
        # single-quoted speech with no nested pair (unchanged, not targeted)
        "\u2018{first}\u2019 {verb} {name}. {other} left.",
        "\u2018The dogs\u2019 {noun} are here,\u2019 {verb} {name}.",
        "\u2018It is {number}\" wide,\u2019 {verb} {name}.",
        "\u2018Anna\u2019s {noun} are here,\u2019 {verb} {name}.",
        # a quotation in the narration of a double-quoted book (finding 4)
        "He read \u2018the sign said \u201cclosed\u201d\u2019 twice. \u201c{first}\u201d {verb} {name}.",
        # single span inside double speech (finding 1)
        "\u201cHe asked \u2018did she say \u201cyes\u201d?\u2019 loudly,\u201d {verb} {name}.",
    )
    index = 0
    while len(corpus) < 260:
        first = lines[index % len(lines)]
        reply = replies[(index // len(lines)) % len(replies)]
        verb = verbs[index % len(verbs)]
        name = names[(index // 2) % len(names)]
        other = names[(index // 3 + 1) % len(names)]
        template = templates[index % len(templates)]
        corpus.append(template.format(
            first=first, reply=reply, verb=verb, name=name, other=other,
            title=titles[index % len(titles)],
            noun=possessives[index % len(possessives)],
            number=index % 13 + 2,
            pair=guillemet_pairs[index % len(guillemet_pairs)]))
        index += 1
    # British multi-paragraph single quotes and a head split at the paragraph
    # bound are NOT here: their unresolvable range nests a paired quote, so the
    # rev3 safety net deliberately abstains on them (pinned in
    # test_british_multiparagraph_and_split_chunks_are_pinned_limits). The two
    # shapes below stay byte-identical to main.
    corpus.extend([SPLIT_TAIL, NARRATION_IN_DOUBLE_BOOK])
    return corpus


def _expected_auto_deferral_reason(chunk):
    """Expected Auto deferral reason for chunks in the differential corpus (#3107).

    The run-on closers (`“Wait!”Haha!”`) and the stray closer after `I see…`
    have no strict pairing, so Auto defers them as `auto_quote_unverified`.
    #3076 defers the two templates that mention a title or quote a sign as
    `auto_quote_role_undecided`.
    """
    if chunk in DOUBLE_QUOTED_FIXTURES[13:16] or chunk.startswith("\u201cWait!\u201dHaha!\u201d"):
        return "auto_quote_unverified"
    if "The book ‘" in chunk or chunk.startswith("He read ‘the sign said “closed”’ twice."):
        return "auto_quote_role_undecided"
    return None


def _is_auto_deferred_chunk(chunk):
    """The chunks whose marks Auto quote roles leave to the model (#2690/#2735)."""
    return _expected_auto_deferral_reason(chunk) is not None


def _differential_digest():
    """-> (digest of every result, (chunk, reason) pairs whose Auto decision deferred).

    Every result comes from the product's reading, Auto quote roles on. Where
    that defers Auto, the deferral and its reason are reported (#3107) and the
    hashed Auto entry is the e71775d33 reading, so the digest stays that
    baseline's (#2773).
    """
    payload, deferred = [], []
    for chunk in _differential_corpus():
        results = _decision_and_gate(chunk)
        baseline = _decision_and_gate(chunk, auto_quote_roles=False)[0]
        if (results[0] != baseline
                and results[0] == {"mode": "auto", "entries": None, "resolution": None}):
            analysis = analyze_outer_quote_regions(chunk, auto_quote_roles=True)
            _, _, reason = tp.quote_regions_decision(
                "auto", chunk, analysis, auto_quote_roles=True, with_reason=True)
            deferred.append((chunk, reason))
            results[0] = baseline
        payload.append(results)
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest, deferred


class SingleQuotedSpeechTests(unittest.TestCase):
    def assertions_for_issue_chunk(self, chunk, correct, inverted,
                                   expected_regions=None):
        analysis = analyze_outer_quote_regions(chunk)
        # Behaviour first: on origin/main these decisions are the inverted
        # presegmentation, so the test fails on the behaviour rather than on a
        # missing analysis key (#2331 review 3).
        for mode in ("auto", "lexical"):
            with self.subTest(mode=mode):
                entries, resolution = tp.quote_regions_decision(mode, chunk, analysis)
                self.assertIsNone(entries)
                self.assertIsNone(resolution)
        report = validate_segment_quality(chunk, correct, quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])
        self.assertNotIn("mixed_quote_region",
                         {finding["code"] for finding in report["findings"]})
        bad = validate_segment_quality(chunk, inverted, quote_analysis=analysis)
        self.assertFalse(bad["passed"])
        self.assertIn("quote_region_misclassified",
                      {finding["code"] for finding in bad["findings"]})
        quote_entries, quote_resolution = tp.quote_regions_decision(
            "quotes", chunk, analysis)
        self.assertEqual("quote_presegmented", quote_resolution)
        # "quotes" has no model to ask: it keeps the correct single-quote
        # split, never the inverted one.
        self.assertNotEqual([entry["type"] for entry in inverted],
                            [entry["type"] for entry in quote_entries])
        self.assertEqual(analysis["regions"], quote_entries)
        self.assertEqual("SPOKEN", quote_entries[0]["type"])
        self.assertEqual("NARRATOR", quote_entries[-1]["type"])
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertEqual(len(analysis.get("adopted_single_quote_spans") or ()), 1)
        if expected_regions is not None:
            self.assertEqual(expected_regions, analysis["regions"])

    def test_first_issue_example_is_not_presegmented_inside_out(self):
        self.assertions_for_issue_chunk(
            FIRST, FIRST_CORRECT, FIRST_INVERTED,
            [{"type": "SPOKEN", "text": "She told me run and I ran,"},
             {"type": "NARRATOR", "text": "said Anna. Ben left."}])

    def test_second_issue_example_is_not_presegmented_inside_out(self):
        # Rev2 finding 1: only the span that nests a double quote is adopted,
        # so the analyzer's own split is narrow. The issue's correct three-
        # speech split must pass the gate, and "quotes" must not certify the
        # narrow split as quote_presegmented.
        analysis = analyze_outer_quote_regions(SECOND)
        # Behaviour before the new analysis keys (#2331 review 3).
        for mode in ("auto", "lexical"):
            self.assertEqual((None, None),
                             tp.quote_regions_decision(mode, SECOND, analysis))
        quote_entries, quote_resolution = tp.quote_regions_decision(
            "quotes", SECOND, analysis)
        self.assertEqual("quote_forced", quote_resolution)
        # The correct split passes both gate paths. Before the rev2 fix the
        # two sibling speeches failed quote_region_misclassified.
        for label, kwargs in (
                ("analysis-backed", {"quote_analysis": analysis}),
                ("analysis-free", {})):
            with self.subTest(gate=label):
                report = validate_segment_quality(SECOND, SECOND_CORRECT, **kwargs)
                self.assertTrue(report["passed"], report["findings"])
        # The analyzer's narrow split is incomplete, not wrong, and still
        # passes; "quotes" merely refuses to vouch for it now.
        report = validate_segment_quality(SECOND, SECOND_NARROW,
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertEqual(SECOND_NARROW, analysis["regions"])
        self.assertEqual(
            ["Were you afraid?", "A little,"],
            [SECOND[start:end]
             for _opener, start, end, _closer in
             analysis.get("unadopted_single_quote_spans") or ()])
        self.assertEqual(analysis["regions"], quote_entries)

    def test_a_sibling_speech_after_an_s_final_closer(self):
        # Rev3 finding 1(a): `Yes’` before `‘He said “run”,’` is the closer, not
        # a possessive: the possessive lookahead must stop at the sibling
        # opener. Before the fix both spans were lost and the inverted split
        # was certified. Behaviour is asserted before the new keys (#2331
        # review 3).
        for label, chunk, truthful, inverted in (
                ("curly", SIBLING_AFTER_S, SIBLING_AFTER_S_TRUTHFUL,
                 SIBLING_AFTER_S_INVERTED),
                ("straight", SIBLING_AFTER_S_STRAIGHT,
                 SIBLING_AFTER_S_STRAIGHT_TRUTHFUL,
                 SIBLING_AFTER_S_STRAIGHT_INVERTED)):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                self.assertFalse(
                    validate_segment_quality(chunk, inverted,
                                             quote_analysis=analysis)["passed"])
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(gate=gate_label):
                        report = validate_segment_quality(chunk, truthful, **kwargs)
                        self.assertTrue(report["passed"], report["findings"])
                entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_forced", resolution)
                self.assertEqual(analysis["regions"], entries)
                # Now the analysis keys: both spans exist, only the one that
                # nests the double quote is adopted, the sibling is unadopted.
                spans = get_single_quoted_speech_spans(chunk)
                self.assertEqual(2, len(spans))
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                adopted = analysis.get("adopted_single_quote_spans") or ()
                self.assertEqual(1, len(adopted))
                self.assertEqual(spans[1], adopted[0])
                self.assertEqual(1, len(analysis.get("unadopted_single_quote_spans")))
                self.assertEqual(spans[0],
                                 (analysis.get("unadopted_single_quote_spans")
                                  or ())[0])
                self.assertEqual("Yes", chunk[spans[0][1]:spans[0][2]])

    def test_a_dropped_closer_with_a_nested_quote_is_uncertain(self):
        # Rev3 finding 1(b): the unresolvable range contains a paired double
        # quote, so the chunk is uncertain. Nothing is adopted and the gate
        # stays main's, but auto/lexical abstain and quotes never certifies it.
        analysis = analyze_outer_quote_regions(DROPPED_CLOSER)
        for mode in ("auto", "lexical"):
            self.assertEqual((None, None),
                             tp.quote_regions_decision(mode, DROPPED_CLOSER,
                                                       analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", DROPPED_CLOSER, analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertNotEqual("quote_presegmented", resolution)
        self.assertEqual(DROPPED_CLOSER_REGIONS, entries)
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        # The gate result is main's: the analysis split still passes, and the
        # unresolved chunk is not made gate-uncertain.
        self.assertTrue(validate_segment_quality(
            DROPPED_CLOSER, DROPPED_CLOSER_REGIONS,
            quote_analysis=analysis)["passed"])

    def test_a_narration_quotation_with_only_nested_quotes_is_a_limit(self):
        # Rev3 finding 3: kept deliberately. The single span nests a paired
        # quote, so the decided heuristic calls it speech. Head's split is
        # NARRATOR / SPOKEN / NARRATOR (main's is NARRATOR / SPOKEN / NARRATOR
        # with the inverted middle); both are wrong for a narration quotation,
        # and the truthful whole-NARRATOR row is still rejected.
        analysis = analyze_outer_quote_regions(NARRATION_ONLY_NESTED)
        self.assertEqual(NARRATION_ONLY_NESTED_REGIONS, analysis["regions"])
        self.assertNotEqual(MAIN_NARRATION_ONLY_NESTED_REGIONS,
                            analysis["regions"])
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, NARRATION_ONLY_NESTED,
                                          analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", NARRATION_ONLY_NESTED, analysis)
        self.assertEqual("quote_presegmented", resolution)
        self.assertEqual(NARRATION_ONLY_NESTED_REGIONS, entries)
        whole_narration = [{"type": "NARRATOR",
                            "text": NARRATION_ONLY_NESTED}]
        for gate_label, kwargs in (
                ("analysis-backed", {"quote_analysis": analysis}),
                ("analysis-free", {})):
            with self.subTest(gate=gate_label):
                report = validate_segment_quality(
                    NARRATION_ONLY_NESTED, whole_narration, **kwargs)
                self.assertFalse(report["passed"])
                self.assertIn(
                    "crosses_quote_boundary",
                    {finding["code"] for finding in report["findings"]})
        self.assertTrue(analysis.get("nested_single_quoted_speech"))

    def test_the_masked_opener_guards_are_discriminated(self):
        # Rev3 finding 2: each of these cases has no outside double pair, so a
        # single guard removal changes the decision or the predicate.
        for chunk in (APOSTROPHE_OPENER_GUARD, TRAILING_SPACE_OPENER_GUARD):
            with self.subTest(chunk):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertEqual([], get_single_quoted_speech_spans(chunk))
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                self.assertEqual(
                    (analysis["regions"], "quote_presegmented"),
                    tp.quote_regions_decision("auto", chunk, analysis, auto_quote_roles=False))
                # The paired word remains a mention, not a nested speech.
                self.assertEqual(
                    (None, None, "auto_quote_role_undecided"),
                    tp.quote_regions_decision("auto", chunk, analysis, with_reason=True))

        # Opener-side inch check only: the closer-side check would mask its
        # removal on `6" by 8"`, so probe a pair the closer cannot settle.
        self.assertFalse(pq._contains_paired_quote(INCH_OPENER_PROBE))

    def test_openers_inside_a_failed_range_are_skipped(self):
        # Rev3 finding 4: after a failed range the scan resumes past it instead
        # of testing every opener inside it (O(n * 500) on all-opener input).
        # Count the paragraph search, which only an outer opener performs:
        # skipping yields one per failed range, not one per opener.
        searched = []

        class Spy:
            def __init__(self, pattern):
                self.pattern = pattern

            def search(self, text, pos=0, endpos=None):
                searched.append(pos)
                if endpos is None:
                    return self.pattern.search(text, pos)
                return self.pattern.search(text, pos, endpos)

        with patch_family(PASS_QUALITY_FAMILY, "_BLANK_LINE", Spy(pq._BLANK_LINE)):
            spans = get_single_quoted_speech_spans("\u2018a " * 2000)
        self.assertEqual([], spans)
        self.assertLess(len(searched), 50,
                        "every opener inside a failed range was rescanned")

    def test_quotes_forced_keeps_the_gate_log_line(self):
        # Rev3 finding 9: the early return skipped the gate and its telemetry.
        # The resolution and regions stay `quote_forced`, but a gate that does
        # not pass must still print the same warning the fall-through prints.
        analysis = analyze_outer_quote_regions(SECOND)
        failed = {"passed": False,
                  "findings": [{"code": "mixed_quote_region"}]}
        with patch_family(THREE_PASS_FAMILY, "validate_segment_quality",
                               return_value=failed):
            output = io.StringIO()
            with mock.patch("sys.stdout", output):
                entries, resolution = tp.quote_regions_decision(
                    "quotes", SECOND, analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertEqual(SECOND_NARROW, entries)
        self.assertIn("segment gate not met", output.getvalue())
        self.assertIn("mixed_quote_region", output.getvalue())

    def test_possessive_after_the_nested_quote_does_not_close_the_span(self):
        # Rev2 finding 2: the possessive guard must also look back at the
        # nested quote, not only forward to a later one.
        for label, (chunk, speech, analysis_speech,
                    wrong_speech, wrong_narration) in POSSESSIVE_AFTER_CASES.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                # Behaviour first (#2331 review 3).
                report = validate_segment_quality(
                    chunk, [{"type": "SPOKEN", "text": speech},
                            {"type": "NARRATOR", "text": "she said."}],
                    quote_analysis=analysis)
                self.assertTrue(report["passed"], report["findings"])
                # The old split at the possessive close is now wrong.
                wrong = [
                    {"type": "SPOKEN", "text": wrong_speech},
                    {"type": "NARRATOR", "text": wrong_narration},
                ]
                bad = validate_segment_quality(chunk, wrong,
                                               quote_analysis=analysis)
                self.assertFalse(bad["passed"], "certifies a truncated span")
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
                self.assertEqual(
                    [{"type": "SPOKEN", "text": analysis_speech},
                     {"type": "NARRATOR", "text": "she said."}],
                    analysis["regions"])

    def test_nested_single_quoted_span_inside_the_adopted_span(self):
        # Rev2 finding 3: `‘…‘…’…’` must adopt the OUTER span, not stop at the
        # inner closer.
        for label, chunk, truthful, analysis_speech in (
                ("nested speech", NESTED_SINGLE_A, NESTED_SINGLE_A_TRUTHFUL,
                 "He said run to \u2018Bob\u2019 then left,"),
                ("quoted word", NESTED_SINGLE_B, NESTED_SINGLE_B_TRUTHFUL,
                 "The word \u2018run\u2019 means move fast,")):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                # Behaviour first (#2331 review 3).
                report = validate_segment_quality(chunk, truthful,
                                                  quote_analysis=analysis)
                self.assertTrue(report["passed"], report["findings"])
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
                self.assertEqual(
                    [{"type": "SPOKEN", "text": analysis_speech},
                     {"type": "NARRATOR", "text": "she said."}],
                    analysis["regions"])

    def test_unresolved_nested_single_quote_abstains_from_adoption(self):
        # Rev2 finding 3: one inner opener and no outer closer after it cannot
        # be resolved, so nothing is adopted and the chunk keeps main's split.
        # Rev3: the failed range nests a paired double quote in both cases, so
        # the chunk is uncertain and quotes no longer certifies it.
        for label, (chunk, regions) in AMBIGUOUS_CASES.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([], analysis.get("adopted_single_quote_spans"))
                self.assertEqual([], analysis.get("unadopted_single_quote_spans") or [])
                self.assertEqual(regions, analysis["regions"])
                for mode in ("auto", "lexical"):
                    self.assertEqual((None, None),
                                     tp.quote_regions_decision(mode, chunk,
                                                               analysis))
                self.assertEqual(
                    (regions, "quote_forced"),
                    tp.quote_regions_decision("quotes", chunk, analysis))
                self.assertTrue(analysis.get("uncertain_single_quoted_speech"))

    def test_inch_marks_are_measurements_not_nested_quotes(self):
        # Rev2 finding 4, both directions: the inch rule decides a pair.
        self.assertFalse(pq._contains_paired_quote('6" by 8"'))
        self.assertTrue(pq._contains_paired_quote('6" wide and said \u201chi\u201d'))
        # (a) outside the span: two inch marks must not disable the fix.
        analysis = analyze_outer_quote_regions(INCH_OUTSIDE)
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
        self.assertEqual(INCH_OUTSIDE_REGIONS, analysis["regions"])
        report = validate_segment_quality(
            INCH_OUTSIDE,
            [{"type": "SPOKEN", "text": "She said \u201crun\u201d,"},
             {"type": "NARRATOR",
              "text": "Anna said. The sign is 6\" wide and the post 8\" tall."}],
            quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual(
            (INCH_OUTSIDE_REGIONS, "quote_presegmented"),
            tp.quote_regions_decision("quotes", INCH_OUTSIDE, analysis))
        # (b) inside the span: inch marks alone are not a nested quote, so a
        # narration-only chunk is not adopted as speech.
        analysis = analyze_outer_quote_regions(INCH_ONLY)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertEqual(INCH_ONLY_REGIONS, analysis["regions"])
        entries, resolution = tp.quote_regions_decision("quotes", INCH_ONLY,
                                                        analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertEqual(INCH_ONLY_REGIONS, entries)
        report = validate_segment_quality(INCH_ONLY, INCH_ONLY_REGIONS,
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_the_paragraph_search_is_bounded(self):
        # Rev2 finding 5: each opener's paragraph search must stop at the
        # 500-character span bound instead of rescanning the rest of the chunk
        # (0.97 s for a 100 KB quote-heavy chunk before the bound).
        chunk = "\u2018Hello,\u2019 she said. " * 400
        bounded = []

        class Spy:
            def __init__(self, pattern):
                self.pattern = pattern

            def search(self, text, pos=0, endpos=None):
                bounded.append((pos, endpos))
                if endpos is None:
                    return self.pattern.search(text, pos)
                return self.pattern.search(text, pos, endpos)

        with patch_family(PASS_QUALITY_FAMILY, "_BLANK_LINE", Spy(pq._BLANK_LINE)):
            spans = get_single_quoted_speech_spans(chunk)
        self.assertTrue(spans)
        self.assertTrue(bounded)
        for pos, endpos in bounded:
            self.assertIsNotNone(endpos, "unbounded paragraph search")
            self.assertLessEqual(endpos, pos + pq._SINGLE_QUOTE_MAX_SPAN)

    def test_the_per_scan_memo_key_discriminates(self):
        from roxy_quote_marks import _contains_paired_quote_cached

        # The same start can reach the opening mark alone or the whole pair (#2445).
        text = "‘“go” players’"
        memo = {}
        self.assertFalse(_contains_paired_quote_cached(text, 1, 4, memo))
        self.assertTrue(_contains_paired_quote_cached(text, 1, 5, memo))
        self.assertFalse(_contains_paired_quote_cached(text, 2, 5, memo))

        # Gate review 3 finding 2: the memo must key on every input that can
        # change the result. Each pair below returns different results for the
        # same scan but a different `closer`, `limit` or `start`; if the key
        # drops that component the second call reuses the first result and the
        # assertion fails (mutation check for the memo key).
        text = "\u2018a\u2019 'b' rest"
        memo = {}
        self.assertNotEqual(
            pq._find_single_quote_closer(text, 0, len(text), "\u2019", None,
                                         memo),
            pq._find_single_quote_closer(text, 0, len(text), "'", None, memo))
        memo = {}
        self.assertNotEqual(
            pq._find_single_quote_closer(text, 1, 2, "\u2019", None, memo),
            pq._find_single_quote_closer(text, 1, len(text), "\u2019", None,
                                         memo))
        memo = {}
        self.assertNotEqual(
            pq._find_single_quote_closer(text, 0, len(text), "\u2019", None,
                                         memo),
            pq._find_single_quote_closer(text, 5, len(text), "'", None, memo))
        # The closer cache is opener-sensitive: the same mark is a closer for
        # the scan but a possessive for a span opened at 0 (`(index, limit,
        # opener)` is the key). The pair `“run”` lies between opener + 1 and
        # the mark, so the later pair `…here,’` makes it a possessive there.
        chunk = ("\u2018He said \u201crun\u201d and the dogs\u2019 bones are "
                 "here,\u2019 she said.")
        index = chunk.index("dogs") + len("dogs")
        memo = {}
        self.assertFalse(
            pq._record_single_quote_closer(chunk, index, len(chunk), 0, None,
                                           memo))
        self.assertTrue(
            pq._record_single_quote_closer(chunk, index, len(chunk), None,
                                           None, memo))
        # Review 6 nit 4: `limit` is load-bearing in the closer key too. With
        # no later closer inside the bound the `…s’` mark is a closer; with
        # the full bound the pair before `here,’` makes it a possessive.
        memo = {}
        self.assertTrue(
            pq._record_single_quote_closer(chunk, index, index + 1, 0, None,
                                           memo))
        self.assertFalse(
            pq._record_single_quote_closer(chunk, index, len(chunk), 0, None,
                                           memo))
        # The opener cache is limit-sensitive: `tail’` is a later closer inside
        # the full bound, but not inside `end + 1`, so the forced-sibling
        # reading changes.
        chunk = "dogs\u2019 \u2018go \u201cx\u201d\u2019 tail\u2019"
        start = chunk.index("\u2018go")
        end = chunk.index("\u201d") + 1
        memo = {}
        self.assertTrue(
            pq._record_single_quote_opener_between(
                chunk, start, end, None, end + 1, "\u2019", memo))
        self.assertFalse(
            pq._record_single_quote_opener_between(
                chunk, start, end, None, len(chunk), "\u2019", memo))
        # Moving either boundary past the candidate changes the sibling answer.
        self.assertFalse(pq._record_single_quote_opener_between(
            chunk, start + 1, end, None, end + 1, "’", memo))
        self.assertTrue(pq._record_single_quote_opener_between(
            chunk, start, end - 1, None, len(chunk), "’", memo))
        # Only the curly mark has a later closer in this text.
        self.assertTrue(pq._record_single_quote_opener_between(
            chunk, start, end, None, len(chunk), "'", memo))
        # The possessive cache is limit-sensitive in the same way.
        memo = {}
        mark = chunk.index("dogs") + len("dogs")
        self.assertFalse(
            pq._record_possessive_continuation(
                chunk, mark, 0, mark + 1, None, memo))
        self.assertTrue(
            pq._record_possessive_continuation(
                chunk, mark, 0, len(chunk), None, memo))

    def test_the_mixed_convention_scan_is_linear_and_bounded(self):
        # Gate review 3 finding 2: `‘a dogs’ 'b “c”' ` repeated was exponential
        # (300 characters took 6.3 s and 75 KB never finished). The per-scan
        # memo must keep it near-linear. Measured here (#2787): 300 characters
        # ~1.2 ms, 15,000 characters ~0.155 s, 75 KB ~0.69 s, so 75 KB takes
        # ~4.4x the 15,000-character time. The 300-character bound fails a
        # return to exponential behaviour. The larger inputs are bounded by
        # the 15,000-character time from this same run, not by seconds, so a
        # slow or loaded CI host scales both sides (a fixed 2.0 s bound failed
        # CI at 2.43 s, #2787).
        unit = "\u2018a dogs\u2019 'b \u201cc\u201d' "
        short = (unit * 200)[:300]
        mid = (unit * 1600)[:15000]
        long = (unit * 8000)[:75000]

        def best(text, rounds=3):
            times = []
            for _ in range(rounds):
                started = time.perf_counter()
                analyze_outer_quote_regions(text)
                times.append(time.perf_counter() - started)
            return min(times)

        # Checked before the larger inputs run: without the memo, one
        # 300-character call took 73 s (#2787).
        self.assertLess(best(short, 1), 0.5)
        mid_time = best(mid)
        long_time = best(long, 2)
        self.assertLess(long_time, mid_time * 15)
        # No paired quote anywhere, so the possessive lookahead is pointless
        # and the scan can close at every `s’` immediately. Without that fast
        # path this input took 4.8 s at 75 KB (the ~500-character lookahead
        # chain); with it, ~0.16 s, about the 15,000-character mixed time.
        dense = ("\u2018a s\u2019 " * 10000)[:75000]
        self.assertLess(best(dense, 2), mid_time * 4)
        # Plain double-quoted prose in one long paragraph. Each closer once
        # split a copy of the rest of the text at the next blank line, which
        # made 5x the characters cost ~16x the time (#2787); linear is ~5x.
        speech = "\u201cHello world\u201d said Bob. "
        speech_mid = best((speech * 2000)[:30000])
        speech_long = best((speech * 8000)[:150000], 2)
        self.assertLess(speech_long, speech_mid * 10)
        # Each inner opener also looks ahead for two closers (#2788).
        # End both samples on a whole sentence so neither scan bails out early.
        nested = "“He said “run” and went” she said. "
        nested_mid = best(nested * 800)
        nested_long = best(nested * 4000, 2)
        self.assertLess(nested_long, nested_mid * 10)

    def test_straight_elision_guard_without_an_outside_pair(self):
        # Rev2 finding 6: the earlier straight-elision cases all had a second
        # outside double pair, which masked the elision regex.
        for label, (chunk, regions) in STRAIGHT_ELISION_ALONE_CASES.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([], analysis.get("adopted_single_quote_spans"))
                self.assertEqual(regions, analysis["regions"])

    def test_tis_and_twas_straight_openers_keep_main_behaviour(self):
        # Rev2 finding 7: a straight `'Tis`/`'Twas` is indistinguishable from
        # the elision apostrophe, so main's behaviour is pinned (Limits).
        for label, chunk, narration in (
                ("tis", "'Tis \"fine\",' she said.", "'Tis"),
                ("twas", "'Twas \"fine\",' she said.", "'Twas")):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([], analysis.get("adopted_single_quote_spans"))
                self.assertEqual(
                    [{"type": "NARRATOR", "text": narration},
                     {"type": "SPOKEN", "text": "fine"},
                     {"type": "NARRATOR", "text": ",' she said."}],
                    analysis["regions"])

    def test_straight_quote_version_is_not_presegmented_inside_out(self):
        self.assertions_for_issue_chunk(
            STRAIGHT, STRAIGHT_CORRECT, STRAIGHT_INVERTED,
            [{"type": "SPOKEN", "text": "She told me run and I ran,"},
             {"type": "NARRATOR", "text": "said Anna. Ben left."}])

    def test_the_same_text_without_nested_quotes_is_unchanged(self):
        analysis = analyze_outer_quote_regions(CONTROL)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis["regions"])
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        for mode in ("auto", "lexical"):
            self.assertEqual((None, None),
                             tp.quote_regions_decision(mode, CONTROL, analysis))
        report = validate_segment_quality(CONTROL, CONTROL_CORRECT,
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_a_double_quoted_book_with_nested_single_quotes_is_unchanged(self):
        analysis = analyze_outer_quote_regions(DOUBLE_BOOK)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertEqual(
            [{"type": "SPOKEN", "text": "She said \u2018run\u2019 and left,"},
             {"type": "NARRATOR", "text": "said Anna. Ben left."}],
            analysis["regions"])
        entries, resolution = tp.quote_regions_decision("auto", DOUBLE_BOOK, analysis)
        self.assertEqual("quote_presegmented", resolution)
        self.assertEqual(analysis["regions"], entries)
        report = validate_segment_quality(DOUBLE_BOOK, analysis["regions"],
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_unanadopted_span_does_not_whitelist_a_double_quoted_chunk(self):
        # Finding 1, repro A: the span is inside the double speech, so the
        # decision never adopts it and its marks are not content for the gate.
        analysis = analyze_outer_quote_regions(A_CHUNK)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertEqual(A_REGIONS, analysis["regions"])
        entries, resolution = tp.quote_regions_decision("auto", A_CHUNK, analysis)
        self.assertEqual("quote_presegmented", resolution)
        self.assertEqual(A_REGIONS, entries)
        for label, row in (("truthful", A_TRUTHFUL), ("keeps outer", A_KEEPS_OUTER)):
            with self.subTest(label=label):
                report = validate_segment_quality(A_CHUNK, row, quote_analysis=analysis)
                self.assertFalse(report["passed"], "main rejects this row")
                self.assertIn("mixed_quote_region",
                              {finding["code"] for finding in report["findings"]})

    def test_a_quoted_title_in_narration_is_not_adopted_as_speech(self):
        # Finding 2: only the span that nests the double quote is speech.
        analysis = analyze_outer_quote_regions(TITLE)
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        spans = analysis.get("adopted_single_quote_spans")
        self.assertEqual(1, len(spans))
        self.assertEqual((0, 1), (spans[0][0], spans[0][1]))
        self.assertEqual("He said \u201crun\u201d and left,",
                         TITLE[spans[0][1]:spans[0][2]])
        self.assertEqual(TITLE_REGIONS, analysis["regions"])
        self.assertNotIn("Hamlet",
                         " ".join(region["text"] for region in analysis["regions"]
                                  if region["type"] == "SPOKEN"))
        for mode in ("auto", "lexical"):
            self.assertEqual((None, None),
                             tp.quote_regions_decision(mode, TITLE, analysis))
        report = validate_segment_quality(TITLE, TITLE_TRUTHFUL,
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_a_title_in_a_non_targeted_chunk_stays_rejection_safe(self):
        # Rev2 finding 1's boundary: the unadopted-span gate allowance applies
        # only to a targeted chunk. Here the single-quoted title is narration
        # in a double-quoted book (no single span is adopted), so a model row
        # that calls it SPOKEN is still rejected.
        chunk = "He said \u201crun.\u201d Later \u2018Hamlet\u2019 was banned."
        analysis = analyze_outer_quote_regions(chunk)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertEqual([], analysis.get("unadopted_single_quote_spans") or [])
        for label, entries in (
                ("split around the title",
                 [{"type": "NARRATOR", "text": "He said run. Later"},
                  {"type": "SPOKEN", "text": "Hamlet"},
                  {"type": "NARRATOR", "text": "was banned."}]),
                ("title merged into speech",
                 [{"type": "SPOKEN", "text": "Hamlet"},
                  {"type": "NARRATOR", "text": "He said run. Later was banned."}])):
            with self.subTest(label=label):
                report = validate_segment_quality(chunk, entries,
                                                  quote_analysis=analysis)
                self.assertFalse(report["passed"])
                self.assertIn("quote_region_misclassified",
                              {finding["code"] for finding in report["findings"]})

    def test_gate_allows_nested_marks_by_position_not_by_character(self):
        analysis = analyze_outer_quote_regions(FIRST)
        # The correct split reproduces the adopted span's content verbatim.
        good = validate_segment_quality(FIRST, FIRST_CORRECT, quote_analysis=analysis)
        self.assertTrue(good["passed"], good["findings"])
        # The same characters, but the outer delimiters are still there: the
        # two outermost marks are outside the adopted span, so this is mixed.
        keeps_outer = [
            {"type": "SPOKEN",
             "text": "\u201cShe told me \u201crun\u201d and I ran,\u201d"},
            {"type": "NARRATOR", "text": "said Anna. Ben left."},
        ]
        report = validate_segment_quality(FIRST, keeps_outer,
                                          quote_analysis=analysis)
        self.assertFalse(report["passed"])
        self.assertIn("mixed_quote_region",
                      {finding["code"] for finding in report["findings"]})
        # An extra double-quoted phrase after the adopted content is not part
        # of the span either, even though the characters are allowed in it.
        extra = [
            {"type": "SPOKEN",
             "text": "She told me \u201crun\u201d and I ran, \u201cextra\u201d"},
            {"type": "NARRATOR", "text": "said Anna. Ben left."},
        ]
        report = validate_segment_quality(FIRST, extra, quote_analysis=analysis)
        self.assertFalse(report["passed"])
        self.assertIn("mixed_quote_region",
                      {finding["code"] for finding in report["findings"]})

    def test_possessive_and_elision_before_the_real_closer(self):
        # Finding 3: `dogs’`, `boys'` and `rock ’n’ roll` must not truncate the
        # span before the nested double quote.
        for label, (chunk, speech, analysis_speech, narration) in CLOSER_CASES.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([{"type": "SPOKEN", "text": analysis_speech},
                                  {"type": "NARRATOR", "text": narration}],
                                 analysis["regions"])
                # The truthful split keeps the nested quote marks.
                report = validate_segment_quality(
                    chunk, [{"type": "SPOKEN", "text": speech},
                            {"type": "NARRATOR", "text": narration}],
                    quote_analysis=analysis)
                self.assertTrue(report["passed"], report["findings"])

    def test_narration_quotation_in_a_double_quoted_book_is_unchanged(self):
        # Finding 4: the chunk already has depth-0 double speech, so no single
        # span is adopted. Auto leaves the quoted sign to the model (#3076).
        analysis = analyze_outer_quote_regions(NARRATION_IN_DOUBLE_BOOK)
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertEqual(NARRATION_IN_DOUBLE_BOOK_REGIONS, analysis["regions"])
        self.assertEqual((None, None), tp.quote_regions_decision("auto", NARRATION_IN_DOUBLE_BOOK, analysis))
        truthful = [{"type": "NARRATOR", "text": "He read ‘the sign said “closed”’ twice."},
                    {"type": "SPOKEN", "text": "Let me in,"}, {"type": "NARRATOR", "text": "said Anna."}]
        self.assertTrue(validate_segment_quality(
            NARRATION_IN_DOUBLE_BOOK, truthful, quote_analysis=analysis, auto_quote_roles=True)["passed"])
        for mode in ("quotes", "lexical"):
            entries, resolution = tp.quote_regions_decision(
                mode, NARRATION_IN_DOUBLE_BOOK, analysis)
            self.assertEqual("quote_presegmented", resolution)
            self.assertEqual(NARRATION_IN_DOUBLE_BOOK_REGIONS, entries)
        report = validate_segment_quality(
            NARRATION_IN_DOUBLE_BOOK, NARRATION_IN_DOUBLE_BOOK_REGIONS,
            quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_an_inch_mark_inside_an_adopted_span_stays_content(self):
        # Finding 5: `6"` is not a nested opener, so it must not add depth and
        # swallow the attribution.
        analysis = analyze_outer_quote_regions(INCH)
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertEqual([], analysis["repairs"])
        self.assertEqual(INCH_REGIONS, analysis["regions"])
        report = validate_segment_quality(INCH, INCH_TRUTHFUL,
                                          quote_analysis=analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_guillemets_and_corner_brackets_nested_in_single_quotes(self):
        # Finding 7: `_DOUBLE_QUOTE_PAIRS` is PAIRED, not a hand copy.
        self.assertEqual(tuple(PAIRED), pq._DOUBLE_QUOTE_PAIRS)
        for label, chunk, truthful, analysis_text in (
                ("guillemets", GUILLEMETS,
                 "He said \u00abbonjour\u00bb twice,",
                 "He said bonjour twice,"),
                ("corner brackets", CORNER_BRACKETS,
                 "He said \u300c\u3053\u3093\u306b\u3061\u306f\u300d twice,",
                 "He said \u3053\u3093\u306b\u3061\u306f twice,")):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([{"type": "SPOKEN", "text": analysis_text},
                                  {"type": "NARRATOR", "text": "she said."}],
                                 analysis["regions"])
                report = validate_segment_quality(
                    chunk, [{"type": "SPOKEN", "text": truthful},
                            {"type": "NARRATOR", "text": "she said."}],
                    quote_analysis=analysis)
                self.assertTrue(report["passed"], report["findings"])

    def test_british_multiparagraph_and_split_chunks_are_pinned_limits(self):
        # Finding 6: both are standard typography this decided fix does not
        # reach. Pin the behaviour so a future change is deliberate. Since rev3
        # the paragraph-bound failure records an uncertain range when a paired
        # quote nests inside it, so auto/lexical abstain and quotes returns the
        # analysis regions as quote_forced: main's inverted split is no longer
        # certified. The analysis regions themselves stay main's.
        for chunk, regions in ((BRITISH, BRITISH_REGIONS),
                               (SPLIT_HEAD, SPLIT_HEAD_REGIONS),
                               (SPLIT_TAIL, SPLIT_TAIL_REGIONS)):
            with self.subTest(chunk=chunk[:20]):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                self.assertEqual([], analysis.get("adopted_single_quote_spans"))
                self.assertEqual(regions, analysis["regions"])
                if chunk in (BRITISH, SPLIT_HEAD):
                    self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
                    for mode in ("auto", "lexical"):
                        self.assertEqual(
                            (None, None),
                            tp.quote_regions_decision(mode, chunk, analysis))
                    self.assertEqual(
                        (regions, "quote_forced"),
                        tp.quote_regions_decision("quotes", chunk, analysis))
                else:
                    self.assertFalse(analysis.get("uncertain_single_quoted_speech"))

    def test_apostrophes_elisions_and_wrong_direction_do_not_open_speech(self):
        cases = {
            # Curly ’ is the apostrophe, so it can never open: elisions and
            # possessives are here for the straight-quote versions too.
            "curly elision": "He said \u2019tis \u201clate\u201d now.",
            "curly em": "He said \u2019em \u201clate\u201d now.",
            "curly nineties": "The \u201990s \u201cmusic\u201d was loud.",
            "straight elision": "He said 'tis \u201clate\u201d now and James' \u201cbook\u201d came.",
            "straight em": "He said 'em \u201clate\u201d now and James' \u201cbook\u201d came.",
            "straight nineties": "The '90s \u201cmusic\u201d was loud and James' \u201cbook\u201d came.",
            "possessive": "Anna's \u201cbook\u201d and James' \u201cpen\u201d came.",
            "plural possessive": "The Joneses\u2019 \u201cbook\u201d and James' \u201cpen\u201d came.",
            # A straight possessive must not open a span that then adopts the
            # double-quoted phrase (the opener guard is what stops it).
            "straight possessive before quote": "James' \u201cbook\u201d is here, and 'Hello,' she said.",
            # A contraction apostrophe must not open a span either.
            "straight contraction before quote": "He can't say \u201cno\u201d, and 'Hello,' she said.",
            # A ‘ used as the closer of a low-high ‚…‘ pair is not an opener.
            "wrong direction": "\u201aHallo\u2018 \u201cbook\u201d and James\u2019 \u201cpen\u201d came.",
        }
        for label, chunk in cases.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("nested_single_quoted_speech"))
                # The double quotes stay the only convention, as on main.
                self.assertGreater(len(analysis["regions"]), 1)

    def test_an_unclosed_opener_does_not_run_past_its_paragraph_or_500_chars(self):
        # A closer-shaped apostrophe (followed by a space) waits beyond both
        # bounds; only an unbounded search would pair with it.
        past_paragraph = "\u2018He said \u201crun\u201d\n\nand James\u2019 book came."
        past_limit = ("\u2018He said \u201crun\u201d" + (" word" * 120)
                      + " James\u2019 book came.")
        for label, chunk in (("paragraph", past_paragraph), ("length", past_limit)):
            with self.subTest(label=label):
                if get_single_quoted_speech_spans is None:
                    self.fail("get_single_quoted_speech_spans is missing on this tree")
                spans = get_single_quoted_speech_spans(chunk)
                self.assertEqual([], spans)
                self.assertFalse(analyze_outer_quote_regions(chunk).get(
                    "nested_single_quoted_speech"))

    def test_a_nested_single_quoted_quotation_is_not_a_sibling_bound(self):
        # Rev4 finding 1: a candidate opener with its own closer is a closed
        # nested quotation, not a new sibling speech, so it must not end the
        # possessive lookahead. The two repros are curly only: the straight
        # version is accidentally immune because opener and closer coincide.
        for label, chunk, truthful, inverted in (
                ("possessive before", POSSESSIVE_NESTED,
                 POSSESSIVE_NESTED_TRUTHFUL, POSSESSIVE_NESTED_INVERTED),
                ("possessive after", POSSESSIVE_AFTER_NESTED,
                 POSSESSIVE_AFTER_NESTED_TRUTHFUL,
                 POSSESSIVE_AFTER_NESTED_INVERTED)):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
                # The nested quotation is not a sentence: the nested reading is
                # unambiguous, so the chunk is not made uncertain.
                self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_presegmented", resolution)
                self.assertEqual(analysis["regions"], entries)
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(gate=gate_label):
                        report = validate_segment_quality(
                            chunk, truthful, **kwargs)
                        self.assertTrue(report["passed"], report["findings"])
                        bad = validate_segment_quality(chunk, inverted, **kwargs)
                        self.assertFalse(bad["passed"], "certifies the inverted split")

    def test_a_sibling_reading_that_disagrees_is_uncertain(self):
        # Rev4 finding 1's fallback: when the candidate opener is closed exactly
        # at the later closer and a sentence terminator precedes it, the nested
        # (possessive) and sibling readings both fit. The scan keeps the sibling
        # reading so the spans still split, but the chunk is never certified.
        analysis = analyze_outer_quote_regions(SIBLING_AFTER_S)
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        # Without a sentence terminator the nested reading is unambiguous and
        # POSSESSIVE_NESTED stays out of the uncertainty net (covered above).

    def test_a_possessive_before_a_nested_quote_with_an_apostrophe(self):
        # Rev4 finding 2: `later` skips marks that fail the closer predicate,
        # so the apostrophe in `it’s`/`don’t`/`I’m` no longer ends the span.
        for label, (chunk, speech, analysed, inverted) in (
                NESTED_APOSTROPHE_CASES.items()):
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
                self.assertEqual(
                    [{"type": "SPOKEN", "text": analysed},
                     {"type": "NARRATOR", "text": "she said."}],
                    analysis["regions"])
                truthful = [{"type": "SPOKEN", "text": speech},
                            {"type": "NARRATOR", "text": "she said."}]
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(gate=gate_label):
                        report = validate_segment_quality(
                            chunk, truthful, **kwargs)
                        self.assertTrue(report["passed"], report["findings"])
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(inverted_gate=gate_label):
                        self.assertFalse(
                            validate_segment_quality(
                                chunk, inverted, **kwargs)["passed"],
                            "certifies the inverted split")

    def test_a_plural_possessive_inside_the_nested_quote_keeps_the_span(self):
        # Rev5 finding 1: the pair straddles the `…s’` mark, so the lookahead
        # checks the whole `opener+1..later` range. Every case adopts one span,
        # auto/lexical abstain, "quotes" certifies the truthful split, the
        # truthful row passes both gate paths, and main's inside-out row does
        # not. The analysis-free path used to skip the guillemets case because
        # `_QUOTE_CHARS` omits `«»`; it now asks the analysis for an adopted
        # single-quoted span first (#2407).
        cases = dict(POSSESSIVE_INSIDE_CASES)
        cases["sibling quotation"] = (
            SIBLING_POSSESSIVE_INSIDE, SIBLING_POSSESSIVE_INSIDE_TRUTHFUL,
            _inside_out_row(SIBLING_POSSESSIVE_INSIDE, "\u201c", "\u201d"))
        for label, (chunk, truthful, inverted) in cases.items():
            with self.subTest(label=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
                self.assertEqual(
                    1, len(analysis.get("adopted_single_quote_spans")))
                if get_single_quoted_speech_spans is not None:
                    self.assertEqual(
                        1, len(get_single_quoted_speech_spans(chunk)))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_presegmented", resolution)
                self.assertEqual(
                    [{"type": entry["type"], "text": entry["text"]}
                     for entry in analysis["regions"]], entries)
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(gate=gate_label):
                        report = validate_segment_quality(
                            chunk, truthful, **kwargs)
                        self.assertTrue(report["passed"], report["findings"])
                        bad = validate_segment_quality(chunk, inverted, **kwargs)
                        if (gate_label == "analysis-free"
                                and label == "guillemets"):
                            # The inversion rests on guillemets `_QUOTE_CHARS`
                            # omits; the analysis-free gate must still run and
                            # reject it instead of reporting a skip (#2407).
                            self.assertEqual("ran", bad["quote_gate"])
                        self.assertFalse(
                            bad["passed"],
                            "certifies main's inside-out split")

    def test_a_no_terminator_sibling_keeps_both_spans_and_is_quote_forced(self):
        # Rev5 finding 2 / gate review 1: with no sentence punctuation the
        # candidate's own closer is the last mark, so the nested reading cannot
        # close the outer span. The sibling reading is forced: both spans
        # survive, only the `He said “run”,` span is adopted, auto/lexical
        # abstain, and "quotes" returns the r3 sibling output as quote_forced
        # (the reviewed r3 head's output, not main's inside-out split). It is
        # not the truthful split -- the output has three entries and narrates
        # `Yes` -- so the forced reading also marks the chunk uncertain; the
        # truthful four-row split is what passes the gate.
        analysis = analyze_outer_quote_regions(NO_TERMINATOR_SIBLING)
        self.assertEqual([(15, 16, 30, 30)],
                         analysis.get("adopted_single_quote_spans"))
        self.assertEqual([(0, 1, 4, 4)],
                         analysis.get("unadopted_single_quote_spans"))
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        if get_single_quoted_speech_spans is not None:
            self.assertEqual([(0, 1, 4, 4), (15, 16, 30, 30)],
                             get_single_quoted_speech_spans(
                                 NO_TERMINATOR_SIBLING))
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, NO_TERMINATOR_SIBLING,
                                          analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", NO_TERMINATOR_SIBLING, analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertEqual(NO_TERMINATOR_SIBLING_REGIONS, entries)
        truthful = [
            {"type": "SPOKEN", "text": "Yes"},
            {"type": "NARRATOR", "text": "she said"},
            {"type": "SPOKEN", "text": "He said \u201crun\u201d,"},
            {"type": "NARRATOR", "text": "he said."},
        ]
        for gate_label, rows, kwargs in (
                ("analysis-backed", NO_TERMINATOR_SIBLING_REGIONS,
                 {"quote_analysis": analysis}),
                ("analysis-free", NO_TERMINATOR_SIBLING_REGIONS, {}),
                ("truthful-backed", truthful, {"quote_analysis": analysis}),
                ("truthful-free", truthful, {})):
            with self.subTest(gate=gate_label):
                report = validate_segment_quality(
                    NO_TERMINATOR_SIBLING, rows, **kwargs)
                self.assertTrue(report["passed"], report["findings"])
        # The same forced reading keeps the inner speech when the candidate's
        # closer is the chunk's last mark. This shape used to drop both spans
        # and return main's inside-out split.
        unclosed_inner = ("\u2018Yes\u2019 she said \u2018He said "
                          "\u201crun\u201d\u2019")
        inner_analysis = analyze_outer_quote_regions(unclosed_inner)
        self.assertEqual([(15, 16, 29, 29)],
                         inner_analysis.get("adopted_single_quote_spans"))
        inner_entries, inner_resolution = tp.quote_regions_decision(
            "quotes", unclosed_inner, inner_analysis)
        self.assertEqual("quote_forced", inner_resolution)
        self.assertEqual(
            [{"type": "NARRATOR", "text": "\u2018Yes\u2019 she said"},
             {"type": "SPOKEN", "text": "He said run"}], inner_entries)

    def test_an_unclosed_forced_sibling_is_uncertain_not_certified(self):
        # Gate review 1: British multi-paragraph speech, a chunk-end cut and a
        # real closer past the 500-character bound look exactly like the forced
        # no-terminator sibling. They must not be certified: the mark is
        # recorded, the chunk is uncertain, auto/lexical abstain, and "quotes"
        # returns the analysis split as quote_forced, never quote_presegmented.
        expected_spans = {
            "british multi-paragraph": [(0, 1, 25, 25), (27, 28, 38, 38),
                                        (54, 55, 74, 74)],
            "chunk-end cut": [(0, 1, 38, 38), (40, 41, 53, 53)],
            "closer past the 500-character bound": [(0, 1, 25, 25),
                                                    (27, 28, 38, 38)],
        }
        long_label = "closer past the 500-character bound"
        self.assertGreater(len(FORCED_SIBLING_UNCLOSED_CASES[long_label]), 501)
        for label, chunk in FORCED_SIBLING_UNCLOSED_CASES.items():
            with self.subTest(case=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertEqual(expected_spans[label],
                                 analysis.get("adopted_single_quote_spans"))
                self.assertEqual(
                    [], analysis.get("unadopted_single_quote_spans"))
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                self.assertTrue(
                    analysis.get("uncertain_single_quoted_speech"))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_forced", resolution)
                self.assertEqual(analysis["regions"], entries)

    def test_a_closed_sibling_with_a_later_closer_is_not_forced(self):
        # Gate review 2 (mutation M30): the forced branch requires that no later
        # mark can close the continuing span. This chunk has one (`order,’`), so
        # the possessive continues and one span covers the inner `‘walk “now”’`
        # quotation. Splitting at the possessive certifies a wrong split.
        chunk = CLOSED_SIBLING_WITH_LATER_CLOSER
        analysis = analyze_outer_quote_regions(chunk)
        self.assertEqual([(0, 1, 53, 53)],
                         analysis.get("adopted_single_quote_spans"))
        self.assertEqual([], analysis.get("unadopted_single_quote_spans"))
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, chunk, analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", chunk, analysis)
        self.assertEqual("quote_presegmented", resolution)
        self.assertEqual(CLOSED_SIBLING_WITH_LATER_CLOSER_REGIONS, entries)
        for gate_label, kwargs in (
                ("analysis-backed", {"quote_analysis": analysis}),
                ("analysis-free", {})):
            with self.subTest(gate=gate_label):
                self.assertTrue(
                    validate_segment_quality(
                        chunk, CLOSED_SIBLING_WITH_LATER_CLOSER_TRUTHFUL,
                        **kwargs)["passed"])
                self.assertFalse(
                    validate_segment_quality(
                        chunk, CLOSED_SIBLING_WITH_LATER_CLOSER_WRONG_SPLIT,
                        **kwargs)["passed"],
                    "certifies the split at the possessive")
        # Gate review 1's second M30 chunk. Same convention, so the candidate's
        # own closer is exactly the later closer: one span covering the inner
        # quotation, and `quotes` certifies the truthful split.
        chunk = SAME_CONVENTION_CLOSED_SIBLING
        analysis = analyze_outer_quote_regions(chunk)
        self.assertEqual([(0, 1, 33, 33)],
                         analysis.get("adopted_single_quote_spans"))
        self.assertEqual([], analysis.get("unadopted_single_quote_spans"))
        self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
        entries, resolution = tp.quote_regions_decision(
            "quotes", chunk, analysis)
        self.assertEqual("quote_presegmented", resolution)
        self.assertEqual(
            [{"type": "SPOKEN", "text": "The dogs\u2019 \u2018game fetch\u2019 is fun,"},
             {"type": "NARRATOR", "text": "she said."}], entries)
        for gate_label, kwargs in (
                ("analysis-backed", {"quote_analysis": analysis}),
                ("analysis-free", {})):
            with self.subTest(gate=gate_label):
                report = validate_segment_quality(
                    chunk, SAME_CONVENTION_CLOSED_SIBLING_TRUTHFUL, **kwargs)
                self.assertTrue(report["passed"], report["findings"])

    def test_a_mixed_convention_closed_candidate_is_not_a_sibling(self):
        # Gate review 2 finding 1 / round 7 item 1: a candidate of the other
        # convention is a CLOSED nested quotation (`… 'game “fetch”' …`), so
        # `dogs’` is a plural possessive and the span continues to the real
        # closer. Gate review 3 finding 1: when no later mark can close the
        # continuing span, the same closed candidate also fits the sibling
        # reading, so the walk records it and the chunk is uncertain. The
        # one-sentence family therefore splits into one span but is
        # `quote_forced`; the truthful row still passes both gate paths. The
        # two-sentence family has a later closer, so it stays certified, and
        # that `quote_presegmented` assertion is the discriminating pin for
        # the later-closer lookahead's dropped `ambiguous` argument: restoring
        # it demotes both two-sentence subcases to `quote_forced` (gate review
        # 3 finding 3, re-measured in round 8).
        one_sentence = {
            "curly outer, straight candidate",
            "straight outer, curly candidate",
        }
        for label, (chunk, truthful, spans) in \
                MIXED_SIB_AFTER_CASES.items():
            with self.subTest(case=label):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertEqual(spans,
                                 analysis.get("adopted_single_quote_spans"))
                self.assertEqual([], analysis.get("unadopted_single_quote_spans"))
                self.assertTrue(analysis.get("nested_single_quoted_speech"))
                uncertain = label in one_sentence
                self.assertEqual(
                    uncertain,
                    analysis.get("uncertain_single_quoted_speech"))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual(
                    "quote_forced" if uncertain else "quote_presegmented",
                    resolution)
                self.assertEqual(analysis["regions"], entries)
                for gate_label, kwargs in (
                        ("analysis-backed", {"quote_analysis": analysis}),
                        ("analysis-free", {})):
                    with self.subTest(gate=gate_label):
                        report = validate_segment_quality(
                            chunk, truthful, **kwargs)
                        self.assertTrue(report["passed"], report["findings"])

    def test_realistic_mixed_convention_closer_still_abstains(self):
        # Gate review 3 finding 1: `Yes’`/`is’`/`us’` before a closed
        # other-convention quotation and a later plural possessive are real
        # sentence-final closers, not possessives. Before the record-and-
        # continue branch, `quotes` certified a wrong wider span
        # (`S: Yes’ she said … jurors / N: faces.`); now the mark is recorded,
        # `auto`/`lexical` abstain and `quotes` returns `quote_forced`. The
        # same-convention forms are the disclosed wider-span residual and are
        # pinned separately by the paragraph above them.
        for chunk in (
                "\u2018Yes\u2019 she said, holding up 'Exhibit \u201cA\u201d' "
                "to the jurors\u2019 faces.",
                "\u2018I know what it is\u2019 Anna said, reading "
                "'The Dog \u201cRex\u201d' to the cats\u2019 owner.",
                "\u2018This is\u2019 he said, pointing at 'Exhibit \u201cA\u201d' "
                "near the dogs\u2019 bowls.",
                "\u2018Give it to us\u2019 she said with 'the look "
                "\u201cplease\u201d' at the boys\u2019 door.",
                "'It is what it is' she said, humming \u2018the tune "
                "\u201cla\u201d\u2019 for the girls' party.",
                "'Give it to us' she said with \u2018the look "
                "\u201cplease\u201d\u2019 at the boys' door."):
            with self.subTest(chunk=chunk):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertTrue(
                    analysis.get("uncertain_single_quoted_speech"))
                self.assertTrue(analysis.get("adopted_single_quote_spans"))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                _entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_forced", resolution)

    def test_mixed_exhibit_stays_in_the_report(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            report = f"she said, holding {inner}Exhibit “A”{end} to the jurors{close} faces and the boys{close} toys."
            chunk = f"{outer}Yes{close} {report}"
            correct = [{"type": "SPOKEN", "text": "Yes"},
                       {"type": "NARRATOR", "text": report}]
            analysis = analyze_outer_quote_regions(chunk)
            self.assertEqual((correct, "quote_forced"), tp.quote_regions_decision("quotes", chunk, analysis))
            for kwargs in ({}, {"quote_analysis": analysis}):
                self.assertTrue(validate_segment_quality(chunk, correct, **kwargs)["passed"])
                self.assertFalse(validate_segment_quality(chunk, list(reversed(correct)), **kwargs)["passed"])

    def test_unresolved_mixed_sibling_refuses_its_own_split(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            prefix = f"{outer}He told “go” to the dogs{close} {inner}"
            tail = f"walk “now”{end} is the order\n\n{outer}and he said “stop”,{close} she said."
            source = prefix + tail
            lengths = [*range(source.index("“") + 1, source.index(close, 1) + 1),
                       *range(len(prefix), len(source) + 1)]
            for length in lengths:
                chunk = source[:length]
                analysis = analyze_outer_quote_regions(chunk)
                rows, marker = tp.quote_regions_decision("quotes", chunk, analysis)
                with self.subTest(chunk=chunk):
                    self.assertEqual("quote_forced", marker)
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertFalse(validate_segment_quality(chunk, rows, **kwargs)["passed"])

    def test_mixed_sibling_and_clipped_paragraph_admission(self):
        def spoken(text):
            return {"type": "SPOKEN", "text": text}

        def narration(text):
            return {"type": "NARRATOR", "text": text}

        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            first, second, tag = "The bell says “wait”, so listen", "Bring it!", "She opened the gate."
            source = f"{outer}{first}{close} {inner}{second}{end} {tag}"
            analysis = analyze_outer_quote_regions(source)
            for rows, allowed in (
                ([spoken(first), spoken(second), narration(tag)], True),
                ([spoken("The bell says “wait”,"), spoken("so listen"), spoken(second), narration(tag)], True),
                ([spoken(first), narration(f"{inner}{second}{end} {tag}")], False),
                ([spoken(first.replace("“wait”", "wait")), spoken(second), narration(tag)], False),
            ):
                for supplied in (None, analysis):
                    with self.subTest(source=source, rows=rows, supplied=bool(supplied)):
                        self.assertEqual(allowed, validate_segment_quality(source, rows, supplied)["passed"])
            for tag in ("the juror never said.", "the juror allegedly said.",
                        "the juror asked. The juror was only a booklet."):
                qualified = f"{outer}{first}{close} {inner}{second}{end} {tag}"
                self.assertFalse(validate_segment_quality(
                    qualified, [spoken(first), spoken(second), narration(tag)])["passed"])
            for sep in ("\u2029", "\u2028", "\n\n", "\r\n\r\n"):
                clipped = f"{outer}We waited.{sep}She read «ici» again.{sep}{outer}Go now,{close} she said."
                analysis = analyze_outer_quote_regions(clipped)
                self.assertTrue(analysis.get("unresolved_single_boundary"), clipped)
                for supplied in (None, analysis):
                    self.assertFalse(validate_segment_quality(clipped, analysis["regions"], supplied)["passed"])

    def test_embedded_scene_requires_a_closed_span_and_a_bound_speaker(self):
        prior = "The intercom is nicknamed “Élodie”. The night usher Élodie stood beside it. "
        media = "The next question comes from the intercom."
        live = "The next question comes from the night usher Élodie."
        listener = "The visitor waited. The night usher Élodie stepped forward."
        reply = "Où est 「Malo」?"
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for before, separator, after, outer_end, allowed in (
                (media, "\n\n* * *\n\n", live, close, True),
                (media, "\r\n\r\n---\r\n\r\n", live, close, True),
                (live, "\n\n* * *\n\n", media, close, False),
                (media, "\n\n* * *\n\n", listener, close, False),
                (media, "\n\n* * *\n\n", live, "", False),
                (media, "\n\n*\n*\n*\n\n", live, close, False),
                (media, "\n\n", live, close, False),
            ):
                lead = prior + before + separator + after
                tail = "Élodie asked."
                source = f"{outer}{lead}{outer_end} {inner}{reply}{end} {tail}"
                rows = [{"type": "SPOKEN", "text": lead},
                        {"type": "SPOKEN", "text": reply},
                        {"type": "NARRATOR", "text": tail}]
                analysis = analyze_outer_quote_regions(source)
                with self.subTest(source=source):
                    if allowed:
                        self.assertEqual(rows, analysis["regions"])
                        self.assertEqual((rows, "quote_forced"), tp.quote_regions_decision("quotes", source, analysis))
                    for supplied in (None, analysis):
                        self.assertEqual(allowed, validate_segment_quality(source, rows, supplied)["passed"])
                        masked = [rows[0], {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                        self.assertFalse(validate_segment_quality(source, masked, supplied)["passed"])
                        stripped = [dict(rows[0], text=lead.replace("“", "").replace("”", "")), *rows[1:]]
                        self.assertFalse(validate_segment_quality(source, stripped, supplied)["passed"])

    def test_embedded_scene_nested_quotes_possessives_and_role_name_tags(self):
        base = "The receiver is nicknamed “Sana”. The nurse Sana waited to listen. "
        media = "The receiver will voice the next question."
        live = "The nurse Sana will voice the next question."
        live_stmt = "The next question comes from the nurse Sana."
        media_stmt = "The next question comes from the receiver."
        listener = "The visitor waited. The nurse Sana stepped forward."
        question = "Who moved 『the 「red」 key』?"

        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            cases = [
                # Priority blocker: nested-quote scope for source claims, overrides, cancels, and decoys.
                (base + media, "\n\n* * *\n\n",
                 f'The clerk pointed to a false notice: “Incorrect. {live_stmt} Ignore that.” {listener}',
                 close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 f'The clerk pointed to a false notice: «Incorrect. {live_stmt} Ignore that.» {listener}',
                 close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 f'The notice claimed “The nurse Sana switched off the receiver and asked her own question instead.” {listener}',
                 close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 f'The memo read “The receiver was unplugged and muted.” {listener}',
                 close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 f'The clerk read “the next question comes from the nurse Sana” aloud. {listener}',
                 close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 f'The clerk pointed to a false notice: “Incorrect. {media_stmt}” {live_stmt}',
                 close, "Sana asked.", True),
                (base + live, "\n\n* * *\n\n",
                 f'The clerk pointed to a false notice: “Incorrect. {media_stmt} Ignore that.” {listener}',
                 close, "Sana asked.", True),
                (base + live, "\n\n* * *\n\n",
                 f'The poster asked “Who comes next?” {listener}',
                 close, "Sana asked.", True),
                (base + live, "\n\n* * *\n\n", media_stmt, close, "Sana asked.", False),
                (base + media, "\n\n* * *\n\n",
                 "The nurse Sana turned off the receiver and asked her own question instead.",
                 close, "Sana asked.", True),
                # Balanced single glyphs inside balanced double quotes on either/both sides of ornament.
                (base.replace("“Sana”", f"“{inner}Sana{end}”") + media, "\n\n===\n\n",
                 live_stmt, close, "Sana asked.", True),
                (base + media, "\n\n===\n\n",
                 f"Sana heard “{inner}wait{end}” nearby. {live_stmt}", close, "Sana asked.", True),
                (base.replace("“Sana”", f"“{outer}Sana{close}”") + media, "\n\n===\n\n",
                 f"Sana heard “{outer}wait{close}” nearby. {live_stmt}", close, "Sana asked.", True),
                (base.replace("“Sana”", f"“{inner}Sana”") + media, "\n\n===\n\n",
                 live_stmt, close, "Sana asked.", False),
                (base + media, "\n\n===\n\n",
                 f"Sana heard “{inner}wait” nearby. {live_stmt}", close, "Sana asked.", False),
                (base + media, "\n\n===\n\n",
                 f"{inner}wait{end} {live_stmt}", close, "Sana asked.", False),
                # Plural possessive before true sentence-final close vs singular and clipped controls.
                (base + media, "\n\n===\n\n",
                 f"{live_stmt} It was the ushers{close} turn.", close, "Sana asked.", True),
                (base + media, "\n\n===\n\n",
                 f"{live_stmt} It was the usher{close}s turn.", close, "Sana asked.", True),
                (base + media, "\n\n===\n\n",
                 f"{live_stmt} It was the ushers{close} turn.", "", "Sana asked.", False),
                (base + media, "\n\n===\n\n",
                 f"{live_stmt} It was the ushers{close} turn. {outer}Wait.", close, "Sana asked.", False),
                # Explicit human role + given name tags vs conflicting/inanimate tags.
                (base + media, "\n\n* * *\n\n", live_stmt, close, "The nurse Sana asked.", True),
                (base + media, "\n\n* * *\n\n", live_stmt, close, "asked the nurse Sana.", True),
                (base + media, "\n\n* * *\n\n", live_stmt, close, "The nurse Lina asked.", False),
                (base + media, "\n\n* * *\n\n", live_stmt, close, "The receiver Sana asked.", False),
                (base + media, "\n\n* * *\n\n", live_stmt, close, "The printed nurse Sana asked.", False),
                (base + media, "\n\n* * *\n\n", listener, close, "The nurse Sana asked.", False),
            ]
            for first, sep, second, outer_end, tail, allowed in cases:
                lead = first + sep + second
                source = f"{outer}{lead}{outer_end} {inner}{question}{end} {tail}"
                exact = [{"type": "SPOKEN", "text": lead},
                         {"type": "SPOKEN", "text": question},
                         {"type": "NARRATOR", "text": tail}]
                split = [{"type": "SPOKEN", "text": first},
                         {"type": "SPOKEN", "text": sep.strip()},
                         {"type": "SPOKEN", "text": second},
                         *exact[1:]]
                masked = [exact[0], {"type": "NARRATOR", "text": f"{inner}{question}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(source)
                with self.subTest(source=source, allowed=allowed):
                    for rows in (exact, split):
                        for supplied in (None, analysis):
                            self.assertEqual(
                                allowed,
                                validate_segment_quality(source, rows, supplied)["passed"])
                    self.assertFalse(validate_segment_quality(source, masked, analysis)["passed"])
                    if allowed:
                        dropped = [exact[0],
                                   {"type": "SPOKEN", "text": question.replace("「", "").replace("」", "")},
                                   exact[2]]
                        self.assertFalse(validate_segment_quality(source, dropped, analysis)["passed"])

    def test_named_source_arguments_and_role_identity(self):
        media = "The next question comes from the radio."
        person = "The next question comes from the guard Inez."
        people = "The guard Inez met the nurse Inez at noon."
        nickname = "The radio is nicknamed “Inez”. The guard Inez is here."
        tag = "The guard Inez asked."
        question = "Who took 「the blue key」?"
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            cases = [
                (people, person, tag, True),
                (people, person, "The nurse Inez asked.", False),
                ("The guard Inez is also the nurse.", person, "The nurse Inez asked.", True),
                ("The guard Inez, also known as the nurse Dana, is here.", person,
                 "The nurse Dana asked.", True),
                ("The sign read “The guard Inez is also the nurse.”", person,
                 "The nurse Inez asked.", False),
                (nickname + " " + person, "“Inez” will broadcast the next question.", tag, False),
                (nickname + " " + person, "The note said “Inez will voice the next question.”",
                 tag, True),
                (people + " " + media, person + f" It was the guards{close} turn.", tag, True),
                (media, "Inez read the heading “Dara Interrupted” aloud.", tag, False),
                (media, "Inez read the heading “Dara Interrupted” aloud and asked her own question instead.",
                 tag, True),
                (media, "The next question comes from «Will».", "Will asked.", True),
                ("The radio is nicknamed «the Blue Bell». " + person,
                 "『the Blue Bell』 will broadcast the next question.", tag, False),
                ("The radio is nicknamed «Inez Vale». The guard Inez is here. " + media,
                 "The next question comes from 『Inez』.", tag, True),
                ("The radio is nicknamed «élodie». " + person,
                 "The note says 『élodie will voice the next question.』", tag, True),
            ]
            for op, cl in (("“", "”"), ('"', '"'), ("«", "»"), ("「", "」"), ("„", "“")):
                cases.extend([
                    (media, f"The next question comes from {op}Dara{cl}.", "Dara asked.", True),
                    (media, f"The next question comes from {op}Dara{cl}.", tag, False),
                    (media, f"The note said {op}The next question comes from Dara.{cl}",
                     "Dara asked.", False),
                ])
            for first, second, tail, allowed in cases:
                lead = first + "\n\n***\n\n" + second
                source = f"{outer}{lead}{close} {sibling}{question}{end} {tail}"
                ending = [{"type": "SPOKEN", "text": question}, {"type": "NARRATOR", "text": tail}]
                analysis = analyze_outer_quote_regions(source)
                for pieces in ([lead], [first, "***", second]):
                    rows = [{"type": "SPOKEN", "text": piece} for piece in pieces] + ending
                    for supplied in (None, analysis):
                        with self.subTest(source=source, pieces=pieces, supplied=supplied is not None):
                            self.assertEqual(
                                allowed,
                                validate_segment_quality(source, rows, quote_analysis=supplied)["passed"],
                            )

    def test_device_label_scope_and_alias_ownership_controls(self):
        media = "The next question comes from the radio."
        live = "The next question comes from the porter Enid."
        actor = "The porter Enid stood beside the stairs. "
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            cases = [
                # Finding 1: numeric/alphanumeric device labels vs quoted claims
                ("The radio is labeled “section 3”. " + actor + live,
                 "“section 3” will voice the next question. Enid stepped forward to listen.",
                 "Enid asked.", False),
                ("The radio is labeled “section 3”. " + actor + live,
                 "The poster reads “section 3 will voice the next question.” Enid stepped forward to listen.",
                 "Enid asked.", True),
                ("The radio is labeled “404”. " + actor + live,
                 "“404” will voice the next question. Enid stepped forward to listen.",
                 "Enid asked.", False),
                ("The radio is labeled “3B”. " + actor + live,
                 "“3B” will voice the next question. The porter Enid switched off the radio and asked her own question instead.",
                 "Enid asked.", True),
                # Finding 2: foreign team role equation & deictic scope limits
                ("The porter is also the curator. That is true only on the other team. "
                 "Here the porter Enid and the curator Enid are different people. " + media,
                 live, "The curator Enid asked.", False),
                ("The porter is also the curator. That is true only on the other team. "
                 "Here the porter Enid and the curator Enid are different people. " + media,
                 live, "The porter Enid asked.", True),
                ("The porter Enid is the curator Enid. That is true only on the other team. " + media,
                 live, "The curator Enid asked.", False),
                ("The porter Enid is the curator Enid. That is true here as well. " + media,
                 live, "The curator Enid asked.", True),
                ("The porter Enid is also a curator. The other curator is also named Enid. " + media,
                 live, "The curator Enid asked.", False),
                # Finding 3: lowercase/numeric device labels defined after first use
                (actor + live,
                 "“north bay” will voice the next question. The radio is nicknamed “north bay”. Enid stepped forward to listen.",
                 "Enid asked.", False),
                (actor + live,
                 "The poster reads “north bay will voice the next question.” The radio is nicknamed “north bay”. Enid stepped forward to listen.",
                 "Enid asked.", True),
                (actor + live,
                 "“north bay” will voice the next question. The radio sat by the door. It is nicknamed “north bay”. Enid stepped forward to listen.",
                 "Enid asked.", False),
                (actor + live,
                 "“north bay” will voice the next question. The radio's nickname is “north bay”. Enid stepped forward to listen.",
                 "Enid asked.", False),
                # Finding 4: unquoted multiword device label boundaries
                ("The radio is nicknamed Enid Vale. " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                ("The radio is nicknamed Enid Vale. " + actor + media,
                 "The next question comes from Enid.", "Enid asked.", True),
                ("The radio is nicknamed Enid Vale. " + actor + live,
                 "“Enid Vale” will voice the next question. Enid stepped forward to listen.",
                 "Enid asked.", False),
                ("The radio is nicknamed Enid 3. " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                # Finding 5: hypothetical, interrogative, negated, and quoted device labels
                ("If the radio were nicknamed “Enid”, the board would list it here. " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                ("If the radio is nicknamed “Enid”, the board will list it here. The radio has no nickname. " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                ("The poster reads “The radio is nicknamed «Enid».” " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                ("Is the radio nicknamed “Enid”? " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", True),
                ("Although the hall is dim, the radio is nicknamed “Enid”. " + actor + media,
                 "The next question comes from “Enid”.", "Enid asked.", False),
                # Finding 6: copular and bare-name aliases (quoted and unquoted)
                ("The porter Enid is also known as the curator Wren. " + media,
                 live, "The curator Wren asked.", True),
                ("The porter Enid is also known as the curator Wren. "
                 "Actually, the porter Enid is not the curator Wren. " + media,
                 live, "The curator Wren asked.", False),
                ("The poster reads “The porter Enid is also known as the curator Wren.” " + media,
                 live, "The curator Wren asked.", False),
                ("The porter Enid is also known as Wren. " + media,
                 live, "Wren asked.", True),
                ("The porter Enid is also known as “Wren”. " + media,
                 live, "Wren asked.", True),
                ("The porter Enid met the curator Enid. The curator Enid is also known as Wren. " + media,
                 live, "Wren asked.", False),
            ]
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_current_device_names_and_scoped_identity(self):
        actor = "The porter Vera waited. "
        media = "The next question comes from the radio."
        live = "The next question comes from the porter Vera."
        named = "The next question comes from “Vera”."
        role = "The porter Vera is the curator Vera. "
        alias = "The porter Vera is also known as Finch. "
        crew_name = "The dock crew still calls the radio “Vera”. "
        people = ("The guard Ira waited in the hall. He was there to listen. "
                  "The porter Vera stood at the door. She watched the sign saying “west”.")
        cases = [
            ("The guard Ira stood by the door. She watched the sign saying “west”. Vera raised her hand.",
             live, "she asked.", True),
            ("Vera waited by the door. He watched the sign saying “west”.", live, "she asked.", False),
            ("The sign reads “west”.", "The question comes from him.", "she asked.", False),
            ("The porter is also the curator. " + media,
             "The next question comes from the porter.", "The curator asked.", True),
            (people, live, "she asked.", True),
            (people, live, "he asked.", False),
            (people, "The next question comes from the guard Ira.", "he asked.", True),
            (alias + "The porter Vera no longer goes by Finch.", live, "Finch asked.", False),
            (alias + "The porter Del no longer goes by Finch.", live, "Finch asked.", True),
            (alias + "The porter Vera was formerly known as Finch.", live, "Finch asked.", False),
        ]
        for action, allowed in (
            ("Vera stepped forward to speak.", True),
            ("Vera stepped forward to listen.", False),
            ("The guard Ira stepped forward to speak.", False),
            ("Vera silenced the console.", False),
            ("If Vera silences the radio, a light will blink.", False),
            ("If a light blinks, Vera silences the radio.", False),
            ("The radio’s been silenced.", True),
            ("The radio stopped.", True),
            ("The console stopped.", False),
            ("Vera quietly silenced the radio.", True),
            ("The radio could have been silenced.", False),
            ("Vera gestured for silence so the radio could be heard.", False),
            ("Vera silenced the visitors.", False),
            ("Vera intended to silence the radio.", False),
            ("Vera silenced the radio.", True),
            ("Vera did not silence the radio.", False),
        ):
            cases.append(("The radio repeats “wait”. " + actor, media + " " + action, "Vera asked.", allowed))
        for separation, allowed in (("from Finch", False), ("from Wren", True)):
            first = alias + "The porter Vera is a different person " + separation + ". " + media
            cases.append((first, live, "Finch asked.", allowed))
        for scope, allowed in (
            ("That only applies on the home team.", False),
            ("That applies only on the home team this season.", False),
            ("That is not true here anymore.", False),
            ("That applies only on the visiting team.", True),
            ("That is only true on the visiting team.", True),
            ("That is true only on this team.", True),
            ("The guide met three visitors. They are different people.", True),
            ("The guide met three visitors. The curator Vera and the porter Vera are different people.", False),
        ):
            first = "We are on the visiting team. " + role + scope + " " + media
            cases.append((first, live, "The curator Vera asked.", allowed))
        for naming, allowed in (
            ("They hoped never to get the radio named “Vera”.", True),
            ("They hoped quietly to get the radio named “Vera”.", True),
            ("They hoped never to polish it or get the radio named “Vera”.", True),
            ("They hoped never to polish it but got the radio named “Vera”.", False),
            (crew_name + "The dock crew stopped calling the radio “Vera”.", True),
            (crew_name + "The night crew stopped calling the radio “Vera”.", False),
            ("They planned to have the radio nicknamed “Vera”.", True),
            ("They had the radio nicknamed “Vera”.", False),
            ("They did not have the radio nicknamed “Vera”.", True),
            ("The radio is named “Vera”. It is no longer called “Vera”.", True),
            ("The radio is named “Vera”. It is no longer called “Birch”.", False),
            ("The radio is named “Vera”. It is no longer known by that name.", True),
            ("The radio is named “Vera”. The recorder is no longer known by that name.", False),
            ("The radio’s nickname is Vera of Salem.", True),
            ("The radio is nicknamed Vera station.", True),
            ("The radio is nicknamed Vera.", False),
            ("The radio is named Vera. The radio is now marked red.", False),
            ("The radio is named Vera. The recorder is named Birch. The radio is no longer known by that name.", False),
            ("The guide led a puppy to see the radio. It is called “Vera” and is six weeks old.", True),
            ("The radio crackled. It is called “Vera” and has six presets.", False),
        ):
            cases.append((f"{naming} {actor}{media}", named, "Vera asked.", allowed))
        first = f"The radio is named “deck 6.4”. {actor}{live}"
        for claim, allowed in (
            ("“deck 6.4” will voice the next question.", False),
            ("The notice reads “deck 6.4 will voice the next question.”", True),
        ):
            cases.append((first, claim + " Vera stepped forward to listen.", "Vera asked.", allowed))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_withdrawn_intent_competing_pronouns_and_device_antecedents(self):
        # #2620: an intention to speak can be withdrawn; a nearby pronoun cannot
        # rebind against an explicit antecedent; a human-only action keeps a
        # device antecedent while another device breaks it; a restart restores.
        actor = "The radio repeats “wait”. The porter Vera waited. "
        media = "The next question comes from the radio."
        cases = []
        for action, allowed in (
            ("Vera stepped forward to speak.", True),
            ("Vera stepped forward to speak. The crowd fell silent.", True),
            ("Vera stayed silent at first. Vera stepped forward to speak.", True),
            ("Vera stepped forward to speak. Vera asked her own question.", True),
            ("Vera stepped forward to speak and asked her own question.", True),
            ("Vera stepped forward to speak. Vera changed her mind and remained silent.", False),
            ("Vera stepped forward to speak but then decided to stay silent.", False),
            ("Vera stepped forward to speak. She said nothing.", False),
            ("Vera stepped forward to speak, then held her tongue.", False),
            ("Vera looked away. The porter muted it.", True),
            ("Vera nodded. Ira coughed. Vera switched it off.", True),
            ("The television flickered. Vera muted it.", False),
            ("The television flickered and Vera muted it.", False),
            ("Vera muted the radio. The radio resumed playing.", False),
            ("Vera muted the radio. A moment later it came back on.", False),
            ("Vera muted the radio. Ira switched it back on.", False),
            ("The radio’s finally been silenced.", True),
            ("The radio had quietly been switched off.", True),
            ("The radio was nearly silenced.", False),
            ("The radio hasn’t been silenced.", False),
        ):
            cases.append((actor, media + " " + action, "Vera asked.", allowed))
        live = "The next question comes from Vera."
        for first, second, tail, allowed in (
            ("Ira stood by the door. He was the only man in the room.",
             "Vera entered. He greeted her at the door. " + live, "she asked.", True),
            ("Ira stood by the door. He was the only man in the room.",
             "Vera entered. He greeted her at the door. " + live, "he asked.", False),
            ("Ira stood by the door. He was the only man in the room.",
             "Vera entered. She greeted him at the door. " + live, "he asked.", False),
            ("Ira stood by the door. He stamped his feet.",
             "Vera was the only woman in the room. " + live, "he asked.", False),
            ("Ira stood by the door. He stamped his feet.",
             "Vera was the only woman in the room. " + live, "she asked.", True),
        ):
            cases.append((first, second, tail, allowed))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_playback_transitions_keep_their_source_and_pronoun_evidence(self):
        media = "The porter Vera waited. The next question comes from the intercom."
        cases = [
            (media, "The intercom was presumably muted.", "Vera asked.", False),
            (media, "The intercom was deliberately muted.", "Vera asked.", True),
            (media, "The radio crackled. Vera muted it. Vera unplugged it.", "Vera asked.", False),
            (media, "The radio crackled. Vera muted it. Vera unplugged the intercom.", "Vera asked.", True),
            (media, "Vera muted the intercom. A radio started playing.", "Vera asked.", True),
            (media, "Vera muted the intercom. The intercom started playing.", "Vera asked.", False),
            (media, "Vera muted the intercom. Vera resumed her shift.", "Vera asked.", True),
            (media, "Vera stepped forward to speak. Vera chose silence.", "Vera asked.", False),
            (media, "Vera stepped forward to speak. Ira chose silence.", "Vera asked.", True),
            ("The next question was broadcast.", "Vera waited.", "Vera asked.", False),
            ("The next question was broadcast.", "Vera asked her own question.", "Vera asked.", True),
        ]
        for binding in ("The next question was broadcast.", media):
            for event, allowed in (
                ("Vera might ask her own question instead.", False),
                ("Vera had asked her own question instead.", True),
                ("Vera considered her own question.", False),
                ("Vera hoped to interrupt.", False),
                ("Vera interrupted her knitting.", False),
                ("Vera interrupted the playback.", True),
                ("Vera intended to take over from the announcer to ask the question live.", False),
                ("Vera might take over from the announcer to ask the question live.", False),
                ("Vera never took over from the announcer to ask the question live.", False),
                ("Vera took over from the announcer to ask the question live.", True),
                ("Vera wanted to take over and ask the question live.", False),
                ("Vera cut in with a question of her own.", True),
                ("Vera cut in and asked a question of her own.", True),
                ("Vera considered cutting in with a question of her own.", False),
                ("Vera cut in with a basket of her own.", False),
                ("Vera took over the microphone to ask the next question.", True),
                ("Vera hesitated to take over and ask the question live.", False),
                ("Vera interrupted the presenter to ask the next question.", True),
            ):
                cases.append((binding, event, "Vera asked.", allowed))
            cases.append((binding, "Vera cut in with a question of her own.", "Ira asked.", False))
        for event, allowed in (
            ("The intercom was conclusively silenced.", True),
            ("The intercom was ostensibly silenced.", False),
            ("The intercom was not definitively muted.", False),
            ("Vera muted the intercom. The radio might have resumed playing.", True),
            ("Vera muted the intercom. The intercom might have resumed playing.", False),
            ("Vera muted the intercom. The intercom never resumed playing.", True),
        ):
            cases.append((media, event, "Vera asked.", allowed))
        for history, allowed in (
            ("Ira waited. He waved. Nils raised her hand. Vera sat. He greeted her.", False),
            ("Ira waited. He waved. Vera raised her hand. Vera sat. He greeted her.", True),
            ("Vera was the only woman present. Vera sat. He greeted her.", True),
            ("Nils was the only woman present. Vera sat. He greeted her.", False),
            ("Ira was the only man present. Nils entered. Vera sat. He greeted her.", False),
        ):
            cases.append((history, "The next question comes from Vera.", "she asked.", allowed))
        for action, agrees in (("He nodded to Nils.", True), ("He nodded.", False)):
            prior = "Nils stood. He waved. Soren sat. " + action
            source = "The next question comes from Soren."
            cases.extend(((prior, source, "he asked.", agrees), (prior, source, "she asked.", False)))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_playback_handoff_requires_asserted_delivery_by_the_tagged_actor(self):
        cases = []
        for binding in ("The next question was replayed.", "The next question comes from the gallery loudspeaker."):
            for delivery, speaker in (
                ("Tess interrupted the usher for Bram to ask the next question live.", None),
                ("Tess took over from the usher for Bram to ask the next question live.", None),
                ("Tess interrupted the usher to ask the next question live.", "Tess"),
                ("Tess interrupted the usher, and Bram asked the next question live.", "Bram"),
                ("Tess interrupted the usher, then asked the next question live.", "Tess"),
                ("Tess interrupted and will ask the next question live.", None),
                ("Tess interrupted and Bram will ask the next question live.", None),
                ("Tess meant to ask the next question live.", None),
                ("Tess managed to ask the next question live.", "Tess"),
                ("Bram reported that Tess intended to interject with the next question.", None),
                ("Bram reported that Tess interjected with the next question.", "Tess"),
                ("Tess interrupted to ask the next question in a dream. None of it happened.", None),
                ("Tess chimed in with her own question in a dream. She woke without speaking.", None),
                ("In his dream, Bram interrupted the usher, but Tess asked the next question live.", "Tess"),
                ("Tess abruptly chimed in with her own question.", "Tess"),
                ("Tess considered chiming in with her own question.", None),
            ):
                for tag in ("Tess", "Bram"):
                    cases.append((binding, delivery, f"{tag} asked.", tag == speaker))
        binding = "The next question comes from the gallery loudspeaker."
        delivery = "Tess interrupted the usher, and Aldo did ask the next question live."
        cases.extend(((binding, delivery, "Aldo asked.", True), (binding, delivery, "Al asked.", False)))
        delivery = "Tess interrupted the usher, and Aldo asked the next question live."
        cases.extend(((binding, delivery, "Aldo asked.", True), (binding, delivery, "Al asked.", False)))
        shutdown = "Tess failed to ask the next question. The gallery loudspeaker was muted."
        for restart, allowed in (
            ("", True),
            (" The loudspeaker in the gallery resumed playing.", False),
            (" The loudspeaker in the lobby resumed playing.", True),
        ):
            cases.append((binding, shutdown + restart, "Tess asked.", allowed))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_playback_follows_the_device_across_asserted_moves(self):
        binding = "The next question comes from the gallery radio."
        cases = []
        for scene, allowed in (
            ("The crew carried that same radio into the lobby. The radio in the lobby resumed playing.", False),
            ("The crew carried that same radio into the lobby. The radio in the lobby never resumed playing.", True),
            ("The crew carried that same radio into the lobby. The gallery radio resumed playing.", True),
            ("The crew moved another radio to the lobby. The radio in the lobby resumed playing.", True),
            ("The crew did not move the gallery radio to the lobby. The radio in the lobby resumed playing.", True),
            ("The gallery radio remained in the gallery. The radio in the gallery resumed playing.", False),
            ("They carried that very device to the lobby. The lobby radio resumed playing.", False),
            ("The crew carries that same radio into the lobby. The lobby radio resumes playing.", False),
            ("They moved another device into the lobby. The lobby radio resumed playing.", True),
            ("The crew moved it to the machine shop. The machine shop radio resumed playing.", False),
            ("That same radio was carried to the cellar, and the cellar radio resumed playing.", False),
            ("The crew moved it to the foyer. They carried it to the library. The library radio resumed playing.", False),
            ("They moved it to the foyer. The foyer radio resumed playing. It was muted.", True),
            ("They moved it to the foyer. The foyer radio resumed playing. The gallery radio was muted.", False),
        ):
            cases.append((binding, "The gallery radio was muted. " + scene, "Tess asked.", allowed))
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_moved_device_origin_and_pronoun_ownership(self):
        source = "The next question comes from the gallery loudspeaker."
        moved = "The crew carried that same loudspeaker from the gallery into the vestibule. "
        rival = "A second loudspeaker stayed in the gallery. "
        stopped = "The gallery loudspeaker was muted. "
        cases = []
        for prefix, action, allowed in (
            (moved + rival, "The loudspeaker in the gallery was muted.", False),
            (moved + rival, "The loudspeaker in the vestibule was muted.", True),
            (moved + rival, "The loudspeaker in the vestibule crackled, and Iona muted it.", True),
            (moved + rival, "The loudspeaker in the gallery crackled, and Iona muted it.", False),
            (stopped + moved + rival, "The loudspeaker in the gallery resumed playing.", True),
            (stopped + moved + rival, "The loudspeaker in the vestibule resumed playing.", False),
            (moved + "A second loudspeaker arrived. ", "Iona muted it.", False),
            (moved + "A second loudspeaker stayed in the vestibule. ",
             "The loudspeaker in the vestibule hummed, and Iona muted it.", False),
            (stopped + moved + "A second loudspeaker stayed in the vestibule. ",
             "The loudspeaker crackled, and Iona restarted it.", False),
            ("The crew carried that same loudspeaker from the attic into the vestibule. ",
             "The loudspeaker in the vestibule was muted.", False),
        ):
            cases.append((source, prefix + action, "Iona asked.", allowed))
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_moved_rivals_and_immediate_demonstratives(self):
        source = "The next question comes from the red gallery loudspeaker."
        stopped = "The red gallery loudspeaker was muted. "
        moved = "The crew carried that same red loudspeaker from the gallery into the vestibule. "
        rival = "A second blue loudspeaker stayed in the gallery. "
        rival_moved = "The crew carried the blue loudspeaker from the gallery into the vestibule. "
        rival_here = "A second blue loudspeaker stayed in the vestibule. "
        unattributed = "The crew carried the loudspeaker from the gallery into the vestibule. "
        cases = []
        for prefix, action, allowed in (
            # A rival moved by its own description shares the new room in either order.
            (moved + rival + rival_moved, "The loudspeaker in the vestibule was muted.", False),
            (rival + rival_moved + moved, "The loudspeaker in the vestibule was muted.", False),
            (moved + rival + rival_moved, "The red loudspeaker in the vestibule was muted.", True),
            (moved + rival + rival_moved, "The blue loudspeaker in the vestibule was muted.", False),
            (moved + rival, "The loudspeaker in the vestibule was muted.", True),
            (rival + rival_moved, "The loudspeaker in the gallery was muted.", True),
            (rival + rival_moved, "The loudspeaker in the vestibule was muted.", False),
            # Moving back returns that device, and only that device, to its room.
            (moved + rival + rival_moved
             + "The crew carried the blue loudspeaker from the vestibule back into the gallery. ",
             "The loudspeaker in the vestibule was muted.", True),
            (moved + rival + rival_moved
             + "The crew carried the red loudspeaker from the vestibule back into the gallery. ",
             "The loudspeaker in the vestibule was muted.", False),
            # "A second" designates the rival; the bound device is the first.
            (moved + "A second red loudspeaker stayed in the vestibule. "
             + "The first loudspeaker was carried into the attic. ", "The loudspeaker in the attic was muted.", True),
            (moved + "A second red loudspeaker stayed in the vestibule. "
             + "The second loudspeaker was carried into the attic. ", "The loudspeaker in the attic was muted.", False),
            # A move that does not say which device moved leaves both rooms unknown.
            (rival + unattributed, "The loudspeaker in the gallery was muted.", False),
            (rival + unattributed, "The loudspeaker in the vestibule was muted.", False),
            (rival + unattributed, "The red loudspeaker was muted.", True),
            # "That loudspeaker" right after a mention takes the antecedent "it" would.
            (stopped + moved + rival_here,
             "The blue loudspeaker in the vestibule crackled. That loudspeaker resumed playing.", True),
            (stopped + moved + rival_here,
             "The red loudspeaker in the vestibule crackled. That loudspeaker resumed playing.", False),
            (stopped + moved + rival_here,
             "The blue loudspeaker in the vestibule crackled. That red loudspeaker resumed playing.", False),
            (stopped + moved + rival_here, "Iona waited. That loudspeaker resumed playing.", False),
            (stopped + moved + rival_here,
             "The vestibule television flickered. That loudspeaker resumed playing.", False),
            (stopped + moved, "The vestibule television flickered. That television resumed playing.", True),
            (stopped + moved + rival + rival_moved, "The loudspeaker in the vestibule started playing again.", False),
            (stopped + rival + rival_moved, "The loudspeaker in the vestibule started playing again.", True),
        ):
            cases.append((source, prefix + action, "Iona asked.", allowed))
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_playback_references_keep_qualifiers_locations_and_restart_scope(self):
        source = "The next question comes from the copper gallery radio."
        moved = "The crew moved the copper radio from the gallery into the foyer. "
        stopped = "The copper gallery radio was muted. "
        rival = "A second ivory radio stayed in the gallery. "
        activity = "The ivory radio in the gallery hummed. "
        shared = "The crew carried the ivory radio from the gallery into the foyer. "
        cases = []

        def check(prefix, action, allowed):
            cases.append((source, prefix + action, "Mira asked.", allowed))

        for target, allowed in (
            ("That radio", True), ("That radio in the gallery", True), ("That foyer radio", False),
            ("That radio in the foyer", False), ("That copper radio in the gallery", False),
            ("That second radio in the foyer", False),
        ):
            check(stopped + moved + rival + activity, target + " resumed playing.", allowed)

        into_back = "The crew moved the copper radio into the upstairs back room. "
        for move in ("The radio was wheeled from the upstairs back room back into the foyer. ",
                     "The crew carried the copper radio from the upstairs back room into the foyer. "):
            check(into_back + move, "The radio in the foyer was muted.", True)
            check(into_back + move, "The radio in the upstairs back room was muted.", False)

        for action, allowed in (
            ("It might resume playing.", True), ("It did resume playing.", False),
            ("Mira could switch it back on.", True), ("Mira did switch it back on.", False),
            ("It might not have resumed playing.", False), ("It never resumed playing.", True),
            ("It might have resumed playing. It was muted.", True),
            ("It resumed playing. It might resume playing.", False),
            ("It might resume playing. It resumed playing.", False),
        ):
            check(stopped + moved + rival, "The copper radio hummed. " + action, allowed)

        # A shortened reference retains the same stable descriptor even
        # before a move or the introduction of another device.
        for action, allowed in (("The copper radio began to play again.", False),
                                ("The copper radio might start playing again.", True),
                                ("The copper radio might have started playing again.", False)):
            check(stopped, action, allowed)

        for intervening in ("The television flickered. ", "A second copper radio stayed in the library. "):
            check(stopped + intervening, "That copper radio resumed playing.", False)
            check(stopped + intervening, "That ivory radio resumed playing.", True)

        for order in (moved + rival + shared, rival + shared + moved):
            for subject, allowed in (("ivory", True), ("copper", False), ("foyer", False)):
                check(order, f"The {subject} radio hummed. The crew took it into the library. "
                      "The radio in the foyer was muted.", allowed)
        for subject, allowed in (("ivory", True), ("green", False)):
            check(moved + rival + shared + "Another green radio stayed in the library. ",
                  f"The {subject} radio buzzed. It was moved into the cellar. "
                  "The radio in the foyer was muted.", allowed)
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_delivery_with_an_independent_or_shared_auxiliary(self):
        cases = []
        for predicate, allowed in (
            ("could turn the latch but did ask", True),
            ("could turn the latch but did not ask", False),
            ("had not turned the latch and had asked", True),
            ("had not turned the latch and asked", False),
            ("could turn the latch but have asked", False),
            ("had not turned the latch and Rhea had asked", True),
            ("could turn the latch or ask", False),
            ("will have asked", False),
        ):
            scene = f"Mara interrupted the usher. Rhea {predicate} the next question aloud."
            for actor in ("Rhea", "Mara"):
                cases.append(("The next question was replayed.", scene, actor + " asked.", allowed and actor == "Rhea"))
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_shared_subject_delivery_scopes_its_own_auxiliary(self):
        cases = []
        for binding in ("The next question was replayed.", "The next question comes from the gallery radio."):
            for clause, speaker in (
                ("Iona did not shut the door and asked the next question aloud.", "Iona"),
                ("Iona did not shut the door and ask the next question aloud.", None),
                ("Iona shut the door and did not ask the next question aloud.", None),
                ("Iona did not ask the next question aloud and shut the door.", None),
                ("Iona did not interrupt the usher and did ask the next question aloud.", "Iona"),
                ("Iona planned to unlock the door and ask the next question aloud.", None),
                ("Iona planned to unlock the door and asked the next question aloud.", "Iona"),
                ("Iona might have shut the door and asked the next question aloud.", None),
                ("Iona could not shut the door and voiced the next question aloud.", "Iona"),
                ("Iona did not leave the room and asked her own question.", "Iona"),
                ("Iona did not leave the room and ask her own question.", None),
                ("Iona might have left the room and asked her own question.", None),
                ("Iona did not call Bram and voiced the next question aloud.", "Iona"),
                ("Iona denied that Bram shut the door and asked the next question aloud.", None),
            ):
                for tag in ("Iona", "Bram"):
                    cases.append((binding, "Bram interrupted the usher. " + clause, tag + " asked.", tag == speaker))
        for convention in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, *convention)

    def test_naming_predicate_scope_device_owners_slots_adjuncts_and_team_membership(self):
        actor = "The porter Vera waited. "
        media = "The next question comes from the radio."
        live = "The next question comes from the porter Vera."
        named = "The next question comes from “Vera”."
        role = "The porter Vera is the curator Vera. "
        alias = "The porter Vera is also known as Finch. "
        cases = []
        # Rule 1: modal/intention scope tied to the actual naming predicate
        for lead_clause, allowed in (
            ("They hoped to leave early but had the radio named “Vera” before they left.", False),
            ("They hoped to leave early and to have the radio named “Vera” after their return.", True),
            ("They hoped to leave early, and to have the radio named “Vera” after their return.", True),
            ("They planned not to have the radio named “Vera”.", True),
            ("Tomorrow they will have the radio named “Vera”. Until then its only name is Birch.", True),
            ("Yesterday they had the radio named “Vera”.", False),
            ("Tomorrow they will hear the radio named “Vera”.", False),
            # Rule 2: explicitly different devices must not revoke earlier bindings
            ("The radio was named “Vera”. Another radio is now named “Birch”.", False),
            ("The radio was named “Vera”. The other radio is now named “Birch”.", False),
            ("The radio was named “Vera”. A second radio is now named “Birch”.", False),
            ("The radio was named “Vera”. A radio is now named “Birch”.", False),
            ("The radio was named “Vera”. This radio is now named “Birch”.", True),
            ("The radio was named “Vera”. The same radio is now named “Birch”.", True),
            ("The radio was named “Vera”. That very radio is now named “Birch”.", True),
            # Rule 3: alias changes vs persistent physical marks independent of noun vs pronoun
            ("The radio crackled. It is marked “Vera”. The radio is now named “Birch”.", False),
            ("The radio crackled. It is marked “Vera”. It is now named “Birch”.", False),
            ("The radio crackled. Its mark is “Vera”. The radio is now named “Birch”.", False),
            ("The radio crackled. It is named “Vera”. The radio is now named “Birch”.", True),
            ("The radio crackled. It is named “Vera”. It is now named “Birch”.", True),
            ("The radio crackled. It is marked “Vera”. It is now marked “Birch”.", True),
            ("The radio was named “Vera”. Its name is now “Birch”.", True),
            # Rule 4: stop label operands before sentence adjuncts; preserve multiword/coded/possessive/retractions
            ("They had the radio named Vera officially.", False),
            ("They had the radio named Vera already.", False),
            ("They had the radio named Vera Kelly yesterday.", True),
            ("They had the radio named Vera channel officially.", True),
            ("The radio's full name is “Vera”.", False),
            ("The radio's full name is “Vera at Dawn”.", True),
            ("The radio was named “Vera”. The radio is no longer called “Vera” by anyone.", True),
            ("The radio was named “Vera”. The recorder is no longer called “Vera” by anyone.", False),
            ("The radio was named “Vera”. The radio is no longer called “Vera” on the home team.", False),
        ):
            cases.append((f"{lead_clause} {actor}{media}", named, "Vera asked.", allowed))
        # Unique device code controls (coordination, different device, deictic mark, trailing adverb, dotted alpha)
        for code, lead_clause in (
            ("17-C", "They hoped to leave early but had the radio named “17-C” before they left."),
            ("17-C", "The radio is named “17-C”. Another radio is now named “Birch”."),
            ("17-C", "The radio crackled. It is marked “17-C”. The radio is now named “Birch”."),
            ("17-C", "They had the radio named 17-C officially."),
            ("Unit A.B", "The radio is named “Unit A.B”."),
            ("Unit C.9", "They had the radio named Unit C.9 officially."),
        ):
            first = f"{lead_clause} {actor}{live}"
            for claim, allowed in (
                (f"“{code}” will voice the next question.", False),
                (f"The notice reads “{code} will voice the next question.”", True),
            ):
                cases.append((first, claim + " Vera stepped forward to listen.", "Vera asked.", allowed))
        # Rule 5: explicit current-team membership, team scope prepositions, pair denial adverbials, both <plural>
        for team_setup, allowed in (
            ("We play for the visiting team. " + role + "That only applies on the visiting team.", True),
            ("We play for the home team. " + role + "That only applies on the visiting team.", False),
            ("We are on the visiting team. Tomorrow we play for the home team. " + role + "That only applies on the visiting team.", True),
            ("We are on the home team. Tomorrow we play for the visiting team. " + role + "That only applies on the visiting team.", False),
            ("We are on the visiting team. " + role + "That holds only for members of the visiting team.", True),
            ("We are on the visiting team. " + role + "That holds only for members of the home team.", False),
            ("We belong to the visiting team. " + role + "That only applies on the visiting team.", True),
            ("We belong to the home team. " + role + "That only applies on the visiting team.", False),
            (role + "The guide welcomed both visitors. They are different people.", True),
            (role + "The guide welcomed both visitors. The porter Vera and the curator Vera are different people.", False),
            (role + "The guide welcomed both women. They are different people.", False),
        ):
            cases.append((team_setup + " " + media, live, "The curator Vera asked.", allowed))
        for other, allowed in (("Finch", False), ("Wren", True)):
            cases.append((
                alias + f"The porter Vera and {other} are in fact two different people. " + media,
                live, "Finch asked.", allowed,
            ))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_device_designation_replacement_requires_matching_owner_scope_and_surface(self):
        old_name = "One radio was named “84-K”. "
        stamp = "The radio was stamped “84-K” on the front plate. "
        listener = " Vera stepped forward to listen."
        cases = []
        for naming, allowed in (
            (old_name + "That very radio is now named “Linden”.", True),
            (old_name + "Another radio clicked. That very radio is now named “Linden”.", False),
            (old_name + "A radio clicked. It is now named “Linden”.", False),
            (old_name + "That radio clicked. It is now named “Linden”.", True),
            (old_name + "Its name is now “Linden” only during drills. The drill is over.", False),
            (old_name + "Its name is now “Linden” only during drills. The drill is underway.", True),
            (old_name + "During the drill the radio is now named “Linden”. The drill is over.", False),
            (old_name + "Only on Sundays the radio is now named “Linden”. It is Tuesday.", False),
            (old_name + "Here its name is now “Linden”.", True),
            ("The radio’s registered name is “84-K”. Its new nickname is “Linden”.", False),
            ("The radio’s registered name is “84-K”. Its new registered name is “Linden”.", True),
            (stamp + "It is now stamped “Linden” on the rear plate.", False),
            (stamp + "It is now stamped “Linden” on the front plate.", True),
            (stamp + "It is now labeled “Linden” on the front plate.", False),
            ("The radio was marked “84-K” on a plate. It is now marked “Linden” on that same plate.", True),
            ("They intended to wait until they got the radio named “84-K”.", True),
            ("They waited until they got the radio named “84-K”.", False),
            ("They intended, despite the delay, to have the radio named “84-K”.", True),
            ("They intended to leave, but had the radio named “84-K”.", False),
            ("They had the radio named 84-K promptly.", False),
            ("They had the radio named 84-K firefly.", True),
        ):
            first = naming + " The porter Vera waited. The next question comes from the porter Vera."
            claim = "“84-K” will voice the next question."
            cases.append((first, claim + listener, "Vera asked.", allowed))
        cases.append((stamp + "It is now stamped “Linden” on the rear plate. "
                      "The porter Vera waited. The next question comes from the porter Vera.",
                      "The notice reads “84-K will voice the next question.”" + listener, "Vera asked.", True))
        for membership, allowed in (
            ("We now play for the North Harbor team.", True),
            ("We now play for the South Harbor team.", False),
            ("I am a member of the North Harbor team.", True),
            ("I am a member of the South Harbor team.", False),
        ):
            first = (membership + " The porter Vera is the curator Vera. "
                     "That holds for staff of the North Harbor team only. The next question comes from the radio.")
            cases.append((first, "The next question comes from the porter Vera.", "The curator Vera asked.", allowed))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

    def test_device_binding_validity_use_classes_surfaces_and_adjuncts(self):
        old_name = "The radio was named “47-R”. "
        stamp = "The radio was stamped “47-R” on the front plate. "
        listener = " Vera stepped forward to listen."
        cases = []
        for naming, allowed in (
            ("The radio was named “47-R” during the audit. The audit has ended. It still uses that name.", False),
            ("The radio was named “47-R” only during the audit. The audit has ended. It no longer uses that name.", True),
            ("During the audit the radio was named “47-R”. The audit is finished. It still uses that name.", False),
            ("Only during the audit was the radio named “47-R”. The audit is finished.", True),
            ("The radio was named “47-R” only during the morning shift. The morning shift has started.", False),
            ("The radio was named “47-R” only during the morning shift. The morning shift has finished.", True),
            ("The radio’s name is “47-R”. Its new registered name is “Alder”. The crew still calls it “47-R”.", False),
            ("The radio’s registered name is “47-R”. Its new registered name is “Alder”. The old name is retired.", True),
            ("The radio’s official name is “47-R”. Its new official name is “Alder”. The crew still calls it “47-R”.", False),
            ("The radio’s official name is “47-R”. Its new official name is “Alder”.", True),
            ("They did not intend to wait until they had the radio named “47-R”. They went ahead and had it named “47-R” immediately.", False),
            ("They intended to wait until they had the radio named “47-R”. The naming was canceled.", True),
            ("The crew waited until Ruth had the radio named “47-R”.", False),
            ("The crew intended to wait until Ruth had the radio named “47-R”. The plan fell through.", True),
            (stamp + "The radio is no longer stamped “Alder”.", False),
            (stamp + "The radio is no longer stamped “47-R”.", True),
            (stamp + "It is also stamped “47-R” on the rear plate. It is no longer stamped “47-R” on the rear plate.", False),
            (stamp + "It is no longer stamped “47-R” on the front plate.", True),
            (stamp + "It is now labeled “Alder” on the front plate.", False),
            (stamp + "It is now marked “Alder” on the front plate. The old stamp was removed.", True),
            ("The radio was stamped “47-R” on the battery door. It is now stamped “Alder” on the speaker grille. The stamp on the battery door remains.", False),
            ("The radio was stamped “47-R” on the battery door. It is now stamped “Alder” on the same door. The old stamp was removed.", True),
            ("The radio was stamped “47-R” on the battery door. Its rear panel is now stamped “Alder”. The door stamp remains.", False),
            ("The radio was stamped “47-R” on the battery door. Its battery door is now stamped “Alder” in place of the old stamp.", True),
            (old_name + "It is now named “Alder” only on Wednesdays. Today is Thursday.", False),
            (old_name + "It is now named “Alder” only on Wednesdays. Today is Wednesday.", True),
            (old_name + "It is now called “Alder” only during the evening shift. The evening shift has finished.", False),
            (old_name + "It is now called “Alder” only during the evening shift. The evening shift has started.", True),
            (old_name + "It is now named “Alder” for the exercise only. The exercise is over.", False),
            (old_name + "It is now named “Alder” for the exercise only. The exercise is underway.", True),
            (old_name + "It is now named “Alder” until the test ends. The test has ended.", False),
            (old_name + "It is now named “Alder” until the test ends. The test has begun.", True),
            ("They had the radio named 47-R publicly.", False),
            ("They had the radio named 47-R bluebell.", True),
            ("They had the radio named 47-R independently.", False),
            ("They had the radio named 47-R family.", True),
            ("They had the radio named 47-R openly at noon.", False),
            ("They had the radio named 47-R sparkly star.", True),
            ("They had the radio named 47-R privately.", False),
            ("They had the radio named “47-R privately”.", True),
            (old_name + "The radio is now named 47-R2 temporarily.", False),
            (old_name + "The radio is now named 47-R2 finally.", True),
            (old_name + "It is now named “Alder” in the manual only. The crew still calls it “47-R”.", False),
            (old_name + "The radio is now named “Alder”, effective immediately.", True),
        ):
            first = naming + " The porter Vera waited. The next question comes from the porter Vera."
            claim = "“47-R” will voice the next question."
            cases.append((first, claim + listener, "Vera asked.", allowed))
        for naming, allowed in (
            ("They had the radio named Unit B.4 publicly.", False),
            ("They had the radio named Unit B.4 family.", True),
        ):
            first = naming + " The porter Vera waited. The next question comes from the porter Vera."
            claim = "“Unit B.4” will voice the next question."
            cases.append((first, claim + listener, "Vera asked.", allowed))
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            self._check_device_and_role_readings(cases, outer, close, sibling, end)

        # Exercise actual ASGI recovery on representative paired findings in both layouts and quote conventions.
        recovery_pairs = (
            ("event_time_retains",
             "The radio was named “47-R” during the audit. The audit has ended. It still uses that name.", False),
            ("only_during_expires",
             "The radio was named “47-R” only during the audit. The audit has ended. It no longer uses that name.", True),
            ("crew_vs_registered",
             "The radio’s name is “47-R”. Its new registered name is “Alder”. The crew still calls it “47-R”.", False),
            ("stamp_retracted",
             stamp + "The radio is no longer stamped “47-R”.", True),
            ("pronominal_causative",
             "They did not intend to wait until they had the radio named “47-R”. They went ahead and had it named “47-R” immediately.", False),
            ("active_weekday_replaces",
             old_name + "It is now named “Alder” only on Wednesdays. Today is Wednesday.", True),
        )
        self._check_device_binding_recovery(recovery_pairs)

    def test_device_retractions_and_causatives_require_local_evidence(self):
        stamp = "The radio was stamped “47-R” on the front plate. Its front plate is now marked “Alder”. "
        use = "The night crew still calls the radio “47-R”. "
        scene = "During the fire drill, the radio was known as “47-R”. The fire drill is over. "
        pairs = [
            ("other_owner", stamp + "Another radio was labeled “Maple”. The old stamp was removed.", False),
            ("same_owner", stamp + "The old stamp was removed.", True),
            ("other_surface", stamp + "The old stamp on the rear plate was removed.", False),
            ("same_surface", stamp + "The old stamp on the front plate was removed.", True),
            ("other_caller", use + "The day crew no longer calls it “47-R”.", False),
            ("same_caller", use + "The night crew no longer calls it “47-R”.", True),
            ("two_callers", use + "The day crew still calls it “47-R”. They no longer call it “47-R”.", False),
            ("all_callers", use + "The day crew still calls it “47-R”. Nobody calls it “47-R” anymore.", True),
            ("other_referent", scene + "Another radio flashed. It no longer goes by that name.", False),
            ("same_referent", scene + "It no longer goes by that name.", True),
            ("adjunct", "They had the radio named 47-R separately.", False),
            ("compound", "They had the radio named 47-R potbelly.", True),
        ]
        for obj in ("it", "the portable radio"):
            lead = "Ruth had the portable radio labeled “Fern”. "
            for verb, allowed in (
                ("She had already had", False), ("She could have had", True),
                ("She managed to get", False), ("She failed to get", True),
                ("She waited until the deputy chief engineer had", False),
                ("She planned to wait until the deputy chief engineer had", True),
            ):
                pairs.append((verb, f"{lead}{verb} {obj} named “47-R”.", allowed))
        self._check_device_binding_recovery(pairs)

    def _check_device_binding_recovery(self, recovery_pairs):
        from pathlib import Path
        from tests import test_recovery_validation_matrix as rvm

        question = "Who put 「the silver compass」 under the stairs?"
        listener = " Vera stepped forward to listen."
        for outer, close, sibling, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for label, naming, allowed in recovery_pairs:
                first = naming + " The porter Vera waited. The next question comes from the porter Vera."
                second = "“47-R” will voice the next question." + listener
                lead = f"{first}\n\n***\n\n{second}"
                source = f"{outer}{lead}{close} {sibling}{question}{end} Vera asked."
                exact = [{"type": "SPOKEN", "text": lead},
                         {"type": "SPOKEN", "text": question},
                         {"type": "NARRATOR", "text": "Vera asked."}]
                split = [{"type": "SPOKEN", "text": first},
                         {"type": "SPOKEN", "text": "***"},
                         {"type": "SPOKEN", "text": second},
                         *exact[1:]]
                for row_kind, rows in (("exact", exact), ("split", split)):
                    with self.subTest(mode=outer, label=label, row_kind=row_kind):
                        harness = rvm._Harness(
                            {}, config=rvm._config(force_segment_llm=True), source_text=source)
                        try:
                            harness.script_path.write_text(
                                json.dumps([{"type": "NARRATOR", "text": "Prior draft."}]),
                                encoding="utf-8",
                            )
                            command, *_ = harness.admit()
                            self.assertTrue(
                                harness.worker(
                                    command, rvm._factory(rvm._payloads(), fail=("segment",)),
                                    policy="fail"))
                            paths = {k: Path(v) for k, v in harness.artifact_paths().items()}
                            before = {k: p.read_bytes() for k, p in paths.items()}
                            checkpoint = json.loads(before["checkpoint"])
                            token = rvm.script.get_script_recovery_token(checkpoint)
                            resp = harness.api(
                                "post", "/api/generate_script/inject",
                                {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
                            after = {k: p.read_bytes() for k, p in paths.items()}
                            after_cp = json.loads(after["checkpoint"])
                            after_token = rvm.script.get_script_recovery_token(after_cp)
                            if allowed:
                                self.assertEqual(200, resp.status_code)
                                self.assertEqual(rows, after_cp["segmented"])
                                self.assertNotEqual(token, after_token)
                                self.assertEqual(
                                    ["checkpoint", "manifest"],
                                    sorted(k for k in after if after[k] != before[k]),
                                )
                            else:
                                self.assertEqual(422, resp.status_code)
                                self.assertEqual(before, after)
                                self.assertEqual(token, after_token)
                        finally:
                            harness.close()

    def _check_device_and_role_readings(self, cases, outer, close, sibling, end):
        question = "Who put 「the silver compass」 under the stairs?"
        for first, second, tail, allowed in cases:
            lead = first + "\n\n***\n\n" + second
            source = f"{outer}{lead}{close} {sibling}{question}{end} {tail}"
            ending = [{"type": "SPOKEN", "text": question}, {"type": "NARRATOR", "text": tail}]
            analysis = analyze_outer_quote_regions(source)
            for pieces in ([lead], [first, "***", second]):
                rows = [{"type": "SPOKEN", "text": piece} for piece in pieces] + ending
                for supplied in (None, analysis):
                    with self.subTest(source=source, pieces=pieces, supplied=supplied is not None):
                        self.assertEqual(
                            allowed,
                            validate_segment_quality(source, rows, quote_analysis=supplied)["passed"],
                        )

    def test_embedded_scene_production_recovery_preserves_bytes_and_tokens(self):
        from pathlib import Path
        from tests import test_recovery_validation_matrix as rvm

        base = "The receiver is nicknamed “Sana”. The nurse Sana waited to listen. "
        media = "The receiver will voice the next question."
        live_stmt = "The next question comes from the nurse Sana."
        listener = "The visitor waited. The nurse Sana stepped forward."
        question = "Do you mean 「the red key」?"

        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            scenarios = [
                (
                    "false_notice_refuses",
                    base + media,
                    f"The clerk pointed to a false notice: “Incorrect. {live_stmt} Ignore that.” {listener}",
                    "Sana asked.",
                    False,
                ),
                (
                    "nested_single_after_ornament",
                    base + media,
                    f"Sana heard “{inner}wait{end}” nearby. {live_stmt}",
                    "Sana asked.",
                    True,
                ),
                (
                    "plural_possessive_after_ornament",
                    base + media,
                    f"{live_stmt} It was the ushers{close} turn.",
                    "Sana asked.",
                    True,
                ),
                (
                    "role_name_tag_matches",
                    base + media,
                    live_stmt,
                    "The nurse Sana asked.",
                    True,
                ),
                (
                    "role_name_tag_conflicts",
                    base + media,
                    live_stmt,
                    "The nurse Lina asked.",
                    False,
                ),
            ]
            scenarios.extend([
                ("shared_name_conflicting_role", "The guard Sana met the nurse Sana. " + media,
                 live_stmt, "The guard Sana asked.", False),
                ("quoted_person_source", base + media, "The next question comes from «Lina».",
                 "Lina asked.", True),
                ("quoted_device_source", base + live_stmt, "『Sana』 will voice the next question.",
                 "Sana asked.", False),
                ("plain_recovered_lead", media, live_stmt, "The nurse Sana asked.", True),
                ("digit_device_label_refuses",
                 "The receiver is labeled “section 3”. The nurse Sana waited. " + live_stmt,
                 "“section 3” will voice the next question. Sana stepped forward to listen.",
                 "Sana asked.", False),
                ("foreign_role_equation_refuses",
                 "The nurse is also the guard. That is true only on the other team. "
                 "Here the nurse Sana and the guard Sana are different people. " + media,
                 live_stmt, "The guard Sana asked.", False),
                ("later_lowercase_label_refuses",
                 "The nurse Sana waited. " + live_stmt,
                 "“north bay” will voice the next question. The receiver is nicknamed “north bay”. Sana stepped forward to listen.",
                 "Sana asked.", False),
                ("bare_label_boundary_saves",
                 "The receiver is nicknamed Sana Vale. The nurse Sana waited. " + media,
                 "The next question comes from “Sana”.", "Sana asked.", True),
                ("hypothetical_label_saves",
                 "If the receiver were nicknamed “Sana”, the board would list it. The nurse Sana waited. " + media,
                 "The next question comes from “Sana”.", "Sana asked.", True),
                ("copular_alias_saves",
                 "The nurse Sana is also known as the guard Lina. " + media,
                 live_stmt, "The guard Lina asked.", True),
            ])
            for label, first, second, tail, allowed in scenarios:
                lead = f"{first}\n\n* * *\n\n{second}"
                source = f"{outer}{lead}{close} {inner}{question}{end} {tail}"
                exact = [{"type": "SPOKEN", "text": lead},
                         {"type": "SPOKEN", "text": question},
                         {"type": "NARRATOR", "text": tail}]
                split = [{"type": "SPOKEN", "text": first},
                         {"type": "SPOKEN", "text": "* * *"},
                         {"type": "SPOKEN", "text": second},
                         *exact[1:]]
                masked = [exact[0], {"type": "NARRATOR", "text": f"{inner}{question}{end} {tail}"}]
                for row_kind, rows in (("exact", exact), ("split", split)):
                    with self.subTest(mode=outer, label=label, row_kind=row_kind):
                        harness = rvm._Harness(
                            {}, config=rvm._config(force_segment_llm=True), source_text=source)
                        try:
                            harness.script_path.write_text(
                                json.dumps([{"type": "NARRATOR", "text": "Prior draft."}]),
                                encoding="utf-8",
                            )
                            command, *_ = harness.admit()
                            self.assertTrue(
                                harness.worker(
                                    command, rvm._factory(rvm._payloads(), fail=("segment",)),
                                    policy="fail"))
                            paths = {k: Path(v) for k, v in harness.artifact_paths().items()}
                            before = {k: p.read_bytes() for k, p in paths.items()}
                            checkpoint = json.loads(before["checkpoint"])
                            token = rvm.script.get_script_recovery_token(checkpoint)
                            self.assertTrue(token)
                            self.assertEqual(source, checkpoint["failed"]["source"])
                            # Masked reading always refuses without mutating bytes or token.
                            bad_resp = harness.api(
                                "post", "/api/generate_script/inject",
                                {"chunk": checkpoint["failed"]["chunk"], "entries": masked})
                            self.assertEqual(422, bad_resp.status_code)
                            after_bad = {k: p.read_bytes() for k, p in paths.items()}
                            self.assertEqual(before, after_bad)
                            self.assertEqual(
                                token,
                                rvm.script.get_script_recovery_token(json.loads(after_bad["checkpoint"])))
                            # Target reading either saves exact rows & rotates token or refuses cleanly.
                            resp = harness.api(
                                "post", "/api/generate_script/inject",
                                {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
                            after = {k: p.read_bytes() for k, p in paths.items()}
                            current = json.loads(after["checkpoint"])
                            after_token = rvm.script.get_script_recovery_token(current)
                            if allowed:
                                self.assertEqual(200, resp.status_code, resp.text)
                                self.assertEqual(
                                    {"checkpoint", "manifest"},
                                    {k for k in after if after[k] != before[k]})
                                self.assertEqual("segment", current["stage"])
                                self.assertEqual(rows, current["segmented"])
                                self.assertTrue(after_token)
                                self.assertNotEqual(token, after_token)
                            else:
                                self.assertEqual(422, resp.status_code)
                                self.assertEqual(before, after)
                                self.assertEqual(token, after_token)
                        finally:
                            harness.close()

    def test_display_continuation_keeps_title_and_speech_in_their_source_roles(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            report = f"the clerk said, holding up {inner}Card «É»{end} to the juror{close}s face."
            opening = f"{outer}Yes{close} {report} "
            title = "The exhibit was called “Été bleu”."
            reply = f"{outer}Put it down!{close} the juror said."
            yes = {"type": "SPOKEN", "text": "Yes"}
            narrator = {"type": "NARRATOR", "text": report}
            catalogue = "The catalogue was titled “Copper Wings”."
            second = {"type": "SPOKEN", "text": "Put it down!"}
            tag = {"type": "NARRATOR", "text": "the juror said."}
            titles = title + " " + catalogue
            for subject, correction, allowed, *speaker in (
                ("juror", "", True), ("loudspeaker", "", False),
                ("juror", "The juror is not named “Wren”. ", False),
                ("juror", "The juror is now named “Finch”. ", False),
                ("juror", "The clerk is now named “Finch”. ", True),
                ("juror", "The juror was then named “Finch” instead. ", False),
                ("juror", "The juror was then named “Finch” instead. ", True, "Finch"),
                ("juror", "The juror was later renamed “Finch”. ", True, "Finch"),
                ("juror", "The bailiff was then named “Finch” instead. ", True),
                ("juror", "We play for the home team. The juror was named “Wren” only on the visiting team. ", False),
                ("juror", "We play for the home team. The juror was named “Wren” only on the home team. ", True),
                ("juror", "Wren was then renamed “Finch”. ", False),
                ("juror", "Wren was then renamed “Finch”. ", True, "Finch"),
                ("juror", "The bailiff was also named “Wren”. Wren was renamed “Finch”. ", False, "Finch"),
                ("juror", "The bailiff was also called “Wren”. Wren was renamed “Finch”. ", False, "Finch"),
                ("juror", "The bailiff was also known as “Wren”. Wren was renamed “Finch”. ", False, "Finch"),
                ("juror", "The bailiff was also called “Lark”. Wren was renamed “Finch”. ", True, "Finch"),
                ("juror", "Wren was also called “Lark”. Lark was renamed “Finch”. ", True, "Finch"),
                ("juror", "Wren was also called “Lark”. The bailiff was known as “Lark”. "
                 "Lark was renamed “Finch”. ", False, "Finch"),
                ("juror", "The juror is not named “Wren”. Wren was renamed “Finch”. ", False, "Finch"),
                ("juror", "The bailiff was the only woman present. She was renamed “Finch”. ", True),
                ("juror", "The juror was the only woman present. She was renamed “Finch”. ", True, "Finch"),
                ("juror", "She was then named “Finch”. ", False),
            ):
                name = speaker[0] if speaker else "Wren"
                interlude = f"The {subject} was named “Wren”. {correction}The next question comes from the {subject}."
                ending = f"{outer}Put it down!{close} {name} asked."
                source = f"{opening}{titles} {interlude} {ending}"
                merged = [{"type": "NARRATOR", "text": f"{report} {titles} {interlude}"}]
                split = [narrator, {"type": "NARRATOR", "text": titles},
                         {"type": "NARRATOR", "text": interlude}]
                for layout in (merged, split):
                    rows = [yes, *layout, second, {"type": "NARRATOR", "text": f"{name} asked."}]
                    self.assertEqual(allowed, validate_segment_quality(source, rows)["passed"])
                if not allowed:
                    self.assertTrue(analyze_outer_quote_regions(source)["unresolved_single_boundary"])
            for tail, rows, allowed in (
                (titles, [yes, narrator, {"type": "NARRATOR", "text": titles}], True),
                (titles + " " + reply, [yes, narrator, {"type": "NARRATOR", "text": title},
                                        {"type": "NARRATOR", "text": catalogue}, second, tag], True),
                (titles + " " + reply, [yes, narrator, {"type": "NARRATOR", "text": title},
                                        {"type": "NARRATOR", "text": 'The catalogue was titled “Copper'},
                                        {"type": "NARRATOR", "text": 'Wings”.'}, second, tag], False),
                (title, [yes, narrator, {"type": "NARRATOR", "text": title}], True),
                (title, [yes, {"type": "NARRATOR", "text": report + " " + title}], True),
                (title, [yes, narrator, {"type": "NARRATOR", "text": title.replace("Été", "Ete")}], False),
                (reply, [yes, narrator, {"type": "SPOKEN", "text": "Put it down!"},
                         {"type": "NARRATOR", "text": "the juror said."}], True),
                (reply, [yes, {"type": "NARRATOR", "text": report + " " + reply}], False),
            ):
                source = opening + tail
                for supplied in (None, analyze_outer_quote_regions(source)):
                    with self.subTest(source=source, rows=rows, supplied=bool(supplied)):
                        self.assertEqual(allowed, validate_segment_quality(source, rows, supplied)["passed"])

    def test_displayed_object_referent_addressee_and_adjacent_narrator_rows(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for speech, report, expected in (
                # Booklet/inanimate speaker cannot be rescued by nearby or remote reader standing
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The guide was only a booklet. The reader stood to benefit from its diagram.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The guide was only a booklet. The reader stood at home to study its diagram.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the seated reader{close}s attention. The guide was only a booklet. The reader sat at home and followed its diagram.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the young reader{close}s attention. The guide was only a booklet. The reader followed its diagram from home.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The guide was merely a pamphlet. The reader stood right beside the table.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The reader stood to gain from every diagram.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the seated reader{close}s attention. The reader sat in another room studying the chart.", False),
                ("Yes", f"the brochure said, holding up {inner}Pass «B»{end} to the seated reader{close}s attention.", False),
                ("Yes", f"the handbook said, holding up {inner}Pass «B»{end} to the seated reader{close}s face.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the viewer{close}s attention.", False),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the seated sculpture{close}s attention.", False),
                ("Yes", f"the 2 brochures said, holding up {inner}Pass «B»{end} to the apprentice{close}s face.", False),
                # Truthful displayed-object speakers and in-person addressees
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The reader stood right beside her, so she put the paper under his nose.", True),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the reader{close}s attention. The reader knelt beside her as she pointed to the page.", True),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the juror{close}s face. The printed guide remained on the table while our tour guide held the pass.", True),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the seated reader{close}s face. The book was called Museum Hours.", True),
                ("Yes", f"the guide said, holding up {inner}Pass «B»{end} to the seated reader{close}s attention.", True),
                ("Yes", f"the newspaper clerk said, holding up {inner}Pass «B»{end} to the juror{close}s attention.", True),
                ("Yes", f"the 2 clerks said, holding up {inner}Pass «B»{end} to the apprentice{close}s face.", True),
                ("Yes", f"both the clerks said, holding up {inner}Pass «B»{end} to the apprentice{close}s face.", True),
            ):
                chunk = f"{outer}{speech}{close} {report}"
                spoken = [{"type": "SPOKEN", "text": speech}, {"type": "NARRATOR", "text": report}]
                narrator = [{"type": "NARRATOR", "text": chunk}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(expected, bool(analysis.get("exact_displayed_object")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])

            # Equivalent adjacent NARRATOR rows pass without forced merge; splitting
            # inside the displayed object or mutating source glyphs fails closed.
            for mark in ("«B»", "“B”"):
                report = f"the guide said, holding up {inner}Pass {mark}{end} to the seated reader{close}s face."
                trailing = "The room went quiet."
                chunk = f"{outer}Yes{close} {report} {trailing}"
                merged = [{"type": "SPOKEN", "text": "Yes"}, {"type": "NARRATOR", "text": f"{report} {trailing}"}]
                separate = [
                    {"type": "SPOKEN", "text": "Yes"},
                    {"type": "NARRATOR", "text": report},
                    {"type": "NARRATOR", "text": trailing},
                ]
                split_inside = [
                    {"type": "SPOKEN", "text": "Yes"},
                    {"type": "NARRATOR", "text": f"the guide said, holding up {inner}Pass"},
                    {"type": "NARRATOR", "text": f"{mark}{end} to the seated reader{close}s face. {trailing}"},
                ]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk, mark=mark):
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertTrue(validate_segment_quality(chunk, merged, **kwargs)["passed"])
                        self.assertTrue(validate_segment_quality(chunk, separate, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, split_inside, **kwargs)["passed"])

    def test_referent_bound_sibling_speaker_evidence(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                ("The screen is named “Élodie”. The nurse Élodie herself is here to listen. The next words come from the screen",
                 "When 「exactly」?", "Élodie asked.", False),
                ("The screen is named “Élodie”. The nurse Élodie herself is here to speak. The next words come from the nurse",
                 "When 「exactly」?", "Élodie asked.", True),
                ("Beside “wait”, a recording in the catalogue played the following question for the archivist to hear",
                 "When 「exactly」?", "the archivist asked.", False),
                ("Beside “wait”, the archivist put down the catalogue and asked me the following question",
                 "When 「exactly」?", "the archivist asked.", True),
                ("The comic depicts the school nurse beside “ready”. The ward nurse leaned closer and turned to me",
                 "When 「exactly」?", "the ward nurse asked.", True),
                ("The ward nurse left the comic open beside “ready”. The comic depicts the school nurse with the following question in a bubble",
                 "When 「exactly」?", "the school nurse asked.", False),
                ("The card is labelled Léonie Tremblay. Listen to Léonie Dubois beside “wait”",
                 "Did you take 「this」?", "Léonie Dubois asked.", True),
                ("The nurse élodie herself has already left. Read the screen named “élodie”",
                 "Did you take 「this」?", "élodie asked.", False),
                ("Consult the tour guide, a curator who heard “wait”",
                 "Did you take 「this」?", "the tour guide asked.", True),
                ("The tour guide is a leaflet with questions beside “wait”",
                 "Did you take 「this」?", "the tour guide asked.", False),
                ("Look beside “wait”", "Why 「now」?", "asked the nurse and the usher.", True),
                ("Look beside “wait”", "Why 「now」?", "asked the nurse and the placard.", False),
                ("Look beside “wait”", "Why 「now」?", "a pair of ushers asked.", True),
                ("Look beside “wait”", "Why 「now」?", "a pair of placards asked.", False),
                # Eponymous sign named after distant nurse vs live person & active wall painting
                ("The sign is named “dénis” after the nurse, who is miles away. Read the question printed on the sign",
                 "Did you take 「this」?", "dénis asked.", False),
                ("The plaque is titled “léonie” after the baker léonie, who lives abroad. Read the warning carved on the plaque",
                 "Did you take 「this」?", "léonie asked.", False),
                ("The sign is named “dénis” after the nurse. The nurse dénis himself is here and wants to ask you something",
                 "Did you take 「this」?", "dénis asked.", True),
                ("Look for the nurse dénis himself beside the card bearing the word “dénis”",
                 "Did you take 「this」?", "dénis asked.", True),
                ("If dénis painted on the wall again, tell him that “wait” means the mural is unfinished",
                 "Did you take 「this」?", "dénis asked.", True),
                ("Look at the letters dénis painted on the wall to mean “wait”",
                 "Did you take 「this」?", "dénis asked.", False),
                ("If dénis printed on the wall again, remind him that “wait” means stay here",
                 "Did you take 「this」?", "dénis asked.", True),
                ("The letters “wait” tell you to read the word dénis printed on the wall",
                 "Did you take 「this」?", "dénis asked.", False),
                ("In this legend the placard is labelled écriteau, which means “sign”",
                 "Take 「this」…", "écriteau said.", False),
                # Explicit booklet outweighs museum/tour guide wording vs live person
                ("Read the museum guide, a printed booklet whose next line bears the question after “wait”",
                 "Did you take 「this」?", "the museum guide asked.", False),
                ("Read the tour guide, a pocket pamphlet whose second page prints the prompt after “wait”",
                 "Did you take 「this」?", "the tour guide asked.", False),
                ("Consult the museum guide; it is a folded brochure listing questions after “wait”",
                 "Did you take 「this」?", "the museum guide asked.", False),
                ("Listen to the museum guide. She has a question after “wait”",
                 "Did you take 「this」?", "the museum guide asked.", True),
                ("The museum guide nodded and turned toward us after “wait”",
                 "Did you take 「this」?", "the museum guide asked.", True),
                ("Our live guide says “wait”, so close the doors",
                 "Did you take 「this」?", "the guide asked.", True),
                ("The audio guide is muted, so read the caption that follows “wait”",
                 "Did you take 「this」?", "the guide asked.", False),
                # Long-NP comic/mural depiction vs live nurse painted blue for a parade
                ("The comic depicts the three tall young apprentices, each drawn with a speech bubble after “wait”",
                 "Did you take 「this」?", "the apprentices asked.", False),
                ("The mural portrays the four tired young carpenters, each sketched with a word balloon after “wait”",
                 "Did you take 「this」?", "the carpenters asked.", False),
                ("Read the caption above the three tall older midwives after “wait”",
                 "Did you take 「this」?", "the midwives asked.", False),
                ("The nurse was painted blue for the parade, then walked up to me to ask a question after “wait”",
                 "Did you take 「this」?", "the nurse asked.", True),
                ("The nurse was painted onto a board with a speech bubble. Read the question after “wait”",
                 "Did you take 「this」?", "the nurse asked.", False),
                ("The portrait of the nurse fell off the wall. The nurse caught it in front of me and asked me a question",
                 "Did you take 「this」?", "the nurse asked.", True),
                ("The portrait of the nurse has a speech bubble. Read its printed question after “wait”",
                 "Did you take 「this」?", "the nurse asked.", False),
                ("The comic shows an illustrated nurse beside “wait”, while the attending nurse checks the tray",
                 "Did you take 「this」?", "the attending nurse asked.", True),
                # Digit numerals & pre-determiner quantifiers vs printed/zero/illustrated negatives
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "the 2 apprentices asked.", True),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "2 apprentices asked.", True),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "both the apprentices asked.", True),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "both of the apprentices asked.", True),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "all the clerks asked.", True),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "the 2 crosswords asked.", False),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "both the crosswords asked.", False),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "the 0 apprentices asked.", False),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "the 2 illustrated apprentices asked.", False),
                ("The notice says “wait”, so close the doors", "Did you take 「this」?", "both illustrated apprentices asked.", False),
                # Clipped inline guillemet must abstain
                ("If the notice says “wait”, close the doors", "Take «this…", "", False),
            ):
                tail_str = f" {tail}" if tail else ""
                chunk = f"{outer}{lead}{close} {inner}{reply}{end}{tail_str}"
                spoken = [{"type": "SPOKEN", "text": lead}, {"type": "SPOKEN", "text": reply}]
                if tail:
                    spoken.append({"type": "NARRATOR", "text": tail})
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])

    def test_scoped_quote_source_playback_and_compound_roles(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                ("The earpiece is called “Maëlle”. The interpreter Maëlle is here as a listener. The following question comes from the small silver earpiece behind the desk. Maëlle stops to listen",
                 "Where 「exactly」?", "Maëlle asked.", False),
                ("The monitor is named “Salomé”. The following question comes from the wall monitor. Salomé switches it off and asks her own question instead",
                 "Where 「exactly」?", "Salomé asked.", True),
                ("The recorder marked “ready” cannot replay the following question. The usher will ask it live",
                 "Where 「exactly」?", "the usher asked.", True),
                ("The usher waits beside the sign marked “ready”. The recorder, which is not wired to the intercom, will replay the following question through the earpiece",
                 "Where 「exactly」?", "the usher asked.", False),
                ("The clerk stood beside the console marked “ready”. The console will broadcast the following prerecorded question over the intercom",
                 "Where 「exactly」?", "the clerk asked.", False),
                ("The clerk stood beside the console marked “ready”. The clerk will broadcast the following question over the intercom, live from the studio",
                 "Where 「exactly」?", "the clerk asked.", True),
                ("The interpreter waits beside the sign marked “ready”. The recorder will not only play the following question but also repeat it a moment later",
                 "Where 「exactly」?", "the interpreter asked.", False),
                ("The poster depicts the north wing night shift guard beside “ready”. The south wing night shift guard stepped toward me to ask a question",
                 "Where 「exactly」?", "the south wing night shift guard asked.", True),
                ("The south wing night shift guard hung the poster marked “ready”. The poster depicts the north wing night shift guard with the following question in a bubble",
                 "Where 「exactly」?", "the north wing night shift guard asked.", False),
                ("The mural beside “ready” depicts the east gate guard. In the mural the east gate guard stepped closer to ask me the following question",
                 "Where 「exactly」?", "the east gate guard asked.", False),
                # Family 1: whole governing source phrase, pure listener preservation,
                # live-speaker override, and no paragraph-wide matching.
                ("The screen marked “Inès” is the blue one. The nurse Inès herself is here. The next question comes from the blue screen",
                 "Where 「exactly」?", "Inès asked.", False),
                ("The screen marked “Inès” is the blue one. The nurse Inès herself is here. The next question comes from the nurse by the blue screen",
                 "Where 「exactly」?", "Inès asked.", True),
                ("The screen is named “Inès”. The nurse Inès herself is here to listen. The following question comes from the screen. Inès leans in to listen",
                 "Where 「exactly」?", "Inès asked.", False),
                ("The screen is named “Inès”. The previous question came from the screen. The nurse Inès herself is here and leans in to ask the next question",
                 "Where 「exactly」?", "Inès asked.", True),
                ("The screen is named “Inès”. The nurse Inès herself is here. The following question comes from the screen. Instead, Inès steps in to ask her own question",
                 "Where 「exactly」?", "Inès asked.", True),
                ("The monitor marked “Chloé” is the grey one. The first question came from the grey monitor. The hall went quiet. The clerk Chloé herself stepped forward",
                 "Where 「exactly」?", "Chloé asked.", True),
                # Family 2: active/infinitival/paraphrased playback vs live capture and unrelated device.
                ("The clerk has come to listen beside the recorder marked “ready”. The recorder will play the following question for the clerk to hear",
                 "Where 「exactly」?", "the clerk asked.", False),
                ("The clerk came in beside the recorder marked “ready”. The recorder is running to capture the following question the clerk will ask",
                 "Where 「exactly」?", "the clerk asked.", True),
                ("The clerk stood beside the recorder marked “ready”. The recorder captures the clerk’s live question",
                 "Where 「exactly」?", "the clerk asked.", True),
                ("The usher waited beside the intercom marked “ready”. The intercom will broadcast the next prompt for the usher to hear",
                 "Where 「exactly」?", "the usher asked.", False),
                ("The curator stood beside the dictaphone marked “ready”. The curator waits for the dictaphone to replay the following question",
                 "Where 「exactly」?", "the curator asked.", False),
                ("The dictaphone on the shelf marked “ready” will play a chime. The curator turned toward me to ask the following question",
                 "Where 「exactly」?", "the curator asked.", True),
                ("The clerk stood beside the blue screen marked “ready”. The blue screen shows the following question for the clerk",
                 "Where 「exactly」?", "the clerk asked.", False),
                # Family 3: complete distinguishing role phrase with shared trailing modifiers,
                # same-role negatives, ambiguity, and distinct full personal names.
                ("The poster depicts the night shift porter beside “ready”. The day shift porter stepped closer and turned to ask me a question",
                 "Where 「exactly」?", "the day shift porter asked.", True),
                ("The day shift porter put up the poster marked “ready”. The poster depicts the night shift porter with the following question in a bubble",
                 "Where 「exactly」?", "the night shift porter asked.", False),
                ("The mural portrays the east wing guard beside “ready”. The west wing guard stepped closer and turned to ask me a question",
                 "Where 「exactly」?", "the west wing guard asked.", True),
                ("The west wing guard hung the mural marked “ready”. The mural portrays the east wing guard with the following question in a balloon",
                 "Where 「exactly」?", "the east wing guard asked.", False),
                ("Look at the east wing guard’s speech bubble beside “ready”. The west wing guard stepped closer and turned to ask me a question",
                 "Where 「exactly」?", "the west wing guard asked.", True),
                ("The west wing guard looked at the panel marked “ready”. Read the east wing guard’s speech bubble",
                 "Where 「exactly」?", "the east wing guard asked.", False),
                ("The poster depicts the east wing guard beside “ready”. The west wing guard stood quietly by the door",
                 "Where 「exactly」?", "the guard asked.", False),
                ("The screen is named “Inès Moreau”. The nurse Inès Laurent herself is here beside the blue screen after “ready”",
                 "Where 「exactly」?", "Inès Laurent asked.", True),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])

    def test_playback_source_persistence_across_listener_continuations(self):
        """Pin playback source persistence across consecutive listener-only clauses."""
        from types import SimpleNamespace
        import generate_script
        params = generate_script.LLMGenParams(structured_output="off")
        luc = "The display is called “Luc”. The docent Luc is here. "
        plaque = "The plaque reads “ready”. The docent Luc is here. "
        ines = "The screen marked “Inès” is the blue one. The nurse Inès herself is here. "
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                # Consecutive listener-only continuations (sentences, coordination, semicolons, appositive display)
                (luc + "The following question comes from the display. Luc leans closer to listen. The visitor also waits",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display. Luc leans closer to listen.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display. Luc leans closer to listen. The visitor also waits. The clerk watches quietly.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display, while Luc leans closer to listen and the visitor watches. The clerk also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display; Luc leans closer to listen; the visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                # Intentional later live speech & no global paragraph lookback
                (luc + "The following question comes from the display. Luc leans closer to listen. The visitor also waits. Then Luc steps in to ask his own question.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display. Luc interrupts and asks his own question instead. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display. Luc leans closer to listen, and then Luc speaks up instead.",
                 "Whose 「exactly」?", "Luc asked.", True),
                # Unreassigned media binding inside the adopted span persists across unrelated actions.
                (luc + "The following question comes from the display. The hall went quiet and the docent Luc stepped forward. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                # Changed question / source
                (luc + "The previous question came from the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display. Actually, the next question comes from the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display, but the next question comes from the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The recorded question comes from the display, and the next question comes from the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display. Luc leans closer to listen, and the next question comes from the docent Luc.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The first question came from the docent Luc, but the next question comes from the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                # Negation (direct, contrast, concessive)
                (luc + "The following question does not come from the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The display will not play the following question. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display, but the display is muted. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the docent Luc, not the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the display, not the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes not from the docent Luc, but from the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes not from the display, but from the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "Although the intercom is not wired, the display will play the following question. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                # Separate listener and speaker
                (luc + "The following question comes from the docent Luc. The visitor leans closer to listen. The clerk also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from the docent Luc. The visitor leans closer to listen. The clerk also waits.",
                 "Whose 「exactly」?", "the visitor asked.", False),
                (luc + "The following question comes from the usher. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "the usher asked.", True),
                (luc + "The following question comes from the usher. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (plaque + "The usher will ask the following question. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "the usher asked.", True),
                (plaque + "The usher will ask the following question. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (ines + "The next question comes from the nurse by the blue screen. The visitor leans closer to listen. The clerk also waits.",
                 "Where 「exactly」?", "Inès asked.", True),
                # Multiple or unresolved sources
                (luc + "The following question comes from the docent Luc or the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the display or the docent Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from either the docent Luc or the usher. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from the docent Luc and the display. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "Either the docent Luc or the display will ask the following question. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from Luc. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (plaque + "The following question comes from Luc. The visitor leans closer to listen. The clerk also waits.",
                 "Whose 「exactly」?", "Luc asked.", True),
                (luc + "The following question comes from somewhere in the gallery. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "The following question comes from an unknown source. Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
                (luc + "Does the following question come from the display? Luc leans closer to listen. The visitor also waits.",
                 "Whose 「exactly」?", "Luc asked.", False),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                    self.assertEqual(
                        expected,
                        tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                    )
                    self.assertFalse(
                        tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                    )
                    payload = json.dumps(spoken, ensure_ascii=False)
                    client = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(
                                create=lambda **_kw: SimpleNamespace(
                                    choices=[SimpleNamespace(
                                        message=SimpleNamespace(content=payload),
                                        finish_reason="stop",
                                    )],
                                    usage=None,
                                )
                            )
                        )
                    )
                    native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                    self.assertEqual(spoken if expected else [], native_rows)

            # Local-reader split/merged narration controls stay preserved
            for target_role, trailing, expected in (
                ("local reader", ("The remote reader was at home.", "The local reader stood right beside her."), True),
                ("remote reader", ("The remote reader was at home.", "Another reader stood right beside her."), False),
            ):
                report = f"the guide said, holding up {inner}Pass «B»{end} to the {target_role}{close}s attention."
                remainder = " ".join(trailing)
                chunk = f"{outer}Yes{close} {report} {remainder}"
                split = [{"type": "SPOKEN", "text": "Yes"}, {"type": "NARRATOR", "text": report}] + [
                    {"type": "NARRATOR", "text": part} for part in trailing
                ]
                merged = [{"type": "SPOKEN", "text": "Yes"}, {"type": "NARRATOR", "text": f"{report} {remainder}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(local_reader=chunk):
                    for rows in (split, merged):
                        for kwargs in ({}, {"quote_analysis": analysis}):
                            self.assertEqual(expected, validate_segment_quality(chunk, rows, **kwargs)["passed"])
                        self.assertEqual(
                            expected,
                            tp.validate_segment_for_params(chunk, rows, params, quote_analysis=analysis)["passed"],
                        )

    def test_playback_source_appositives_interrogatives_delivery_and_negation(self):
        """Pin premodified/postposed appositives, end-of-span interrogatives, delivery, relatives, ordinals, and observer negation."""
        from types import SimpleNamespace
        import generate_script
        params = generate_script.LLMGenParams(structured_output="off")
        disp = "The display is called “Ari”. The docent Ari is here. "
        intercom = "The hallway intercom is called “Ari”. The keeper Ari is here. "
        watchmaker = "The hallway intercom is called “Ari”. The watchmaker Ari is here. "
        notice = "The notice reads “closed”. The keeper Ari is here. "
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                # Premodified roles (known + open-class) vs wrong person / non-live / device / unresolved
                (disp + "The next question comes from the young docent Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (disp + "The next question comes from the young docent Niko. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The next question comes from the tall young docent Ari. The visitor listens.",
                 "When 「exactly」?", "the docent asked.", True),
                (disp + "The next question comes from the painted docent Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (watchmaker + "The next question comes from the young watchmaker Ari herself. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (watchmaker + "The next question comes from the young widget Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The next question comes from the small silver display Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                # Postposed appositives vs same-name device / non-live / wrong person / comma splice
                (disp + "The next question comes from Ari, the docent. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (disp + "The next question comes from Ari, the display. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The next question comes from Ari, the young docent.",
                 "When 「exactly」?", "the docent asked.", True),
                (intercom + "The next question comes from Ari, the intercom. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The next question comes from Niko, the docent. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The next question comes from Ari, the visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                # Terminal interrogatives and immediate vs listener-delayed delivery consistency
                (disp + "The next question comes from the docent Ari.",
                 "When 「exactly」?", "Ari asked.", True),
                (disp + "Does the next question come from the docent Ari?",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "Does the next question come from the docent Ari? The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The docent Ari will deliver the following question.",
                 "When 「exactly」?", "Ari asked.", True),
                (disp + "The docent Niko will deliver the following question.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The docent Niko will deliver the following question. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                # Passive delivery, intransitive playback, relative complements, and ordinal questions
                (intercom + "The following question will be delivered by the keeper Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (intercom + "The following question will be delivered by the intercom. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                (intercom + "The following question is playing from the intercom. Ari is reading silently nearby.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The visitor stands beside the docent Ari, from whom the following question will be heard. The cook waits.",
                 "When 「exactly」?", "Ari asked.", True),
                (intercom + "The keeper Ari stands beside the intercom, from which the following question will be heard. The cook waits.",
                 "When 「exactly」?", "Ari asked.", False),
                (disp + "The docent Ari stands beside the display, which will play the following question. The cook waits.",
                 "When 「exactly」?", "Ari asked.", False),
                (intercom + "The intercom posed the first question. The second question comes from the keeper Ari. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (intercom + "Ari asked the first question. The second question comes from the intercom. The visitor listens.",
                 "When 「exactly」?", "Ari asked.", False),
                # Observer-only negation vs source/device/refusal negation and named intercom eponym
                (intercom + "The next question will come from the intercom. Ari does not look up. The cook waits.",
                 "When 「exactly」?", "Ari asked.", False),
                (intercom + "The next question will not come from the intercom. Ari does not look up. The cook waits.",
                 "When 「exactly」?", "Ari asked.", True),
                (intercom + "The next question will come from the intercom. Ari refuses to wait. The cook listens.",
                 "When 「exactly」?", "Ari asked.", True),
                (intercom + "The next question comes from Ari. The cook listens and waits.",
                 "When 「exactly」?", "Ari asked.", False),
                (notice + "The next question comes from Ari. The cook listens and waits.",
                 "When 「exactly」?", "Ari asked.", True),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                    self.assertEqual(
                        expected,
                        tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                    )
                    self.assertFalse(
                        tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                    )
                    payload = json.dumps(spoken, ensure_ascii=False)
                    client = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(
                                create=lambda **_kw: SimpleNamespace(
                                    choices=[SimpleNamespace(
                                        message=SimpleNamespace(content=payload),
                                        finish_reason="stop",
                                    )],
                                    usage=None,
                                )
                            )
                        )
                    )
                    native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                    self.assertEqual(spoken if expected else [], native_rows)

    def test_playback_governed_role_head_uncertainty_and_device_delivery(self):
        """Pin governed role heads, modal/interrogative uncertainty, and device/voice/ordinal delivery."""
        from types import SimpleNamespace
        import generate_script
        params = generate_script.LLMGenParams(structured_output="off")
        mara = "The wall intercom is nicknamed “Mara”. The night usher Mara stood by it. "
        claire = "The hallway intercom is called “Claire”. The relief nurse Claire is here. "
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                # Governed role head vs depiction/device head (space, appositive, and U+2028)
                (mara + "The next question comes from the relief usher Mara. The guest waits.",
                 "Where 「now」?", "Mara asked.", True),
                (mara + "The next question comes from the sculpted relief. The guest waits.",
                 "Where 「now」?", "Mara asked.", False),
                (mara + "The next question comes from Mara, a relief usher, while the guest adjusts his coat.",
                 "Where 「now」?", "Mara asked.", True),
                (mara + "The next question comes from Mara, a carved relief, while the guest adjusts his coat.",
                 "Where 「now」?", "Mara asked.", False),
                (mara + "The relief usher Mara will ask the following question.\u2028The guest listened.",
                 "Where 「now」?", "Mara asked.", True),
                (mara + "The wall relief Mara will ask the following question.\u2028The guest listened.",
                 "Where 「now」?", "Mara asked.", False),
                (mara + "The next question comes from the portrait painter Mara. The guest waits.",
                 "Where 「now」?", "Mara asked.", True),
                (mara + "The next question comes from the painted painter Mara. The guest waits.",
                 "Where 「now」?", "Mara asked.", False),
                (mara + "The next question comes from the booth attendant Mara. The guest waits.",
                 "Where 「now」?", "Mara asked.", True),
                (mara + "The next question comes from the booth speaker Mara. The guest waits.",
                 "Where 「now」?", "Mara asked.", False),
                (mara + "The next question comes from Mara, the relief usher greets the guest.",
                 "Where 「now」?", "Mara asked.", False),
                # Modal / interrogative uncertainty carried through listener action vs live override
                (claire + "The guest confirmed that the following question will be delivered by the relief nurse Claire. The guest listens.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The guest wondered whether the following question would be delivered by the relief nurse Claire. The guest listens.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The guest knows that the relief nurse Claire will voice the following question. The guest waits.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The guest wonders whether the relief nurse Claire will voice the following question. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The guest wonders whether the following question will come from the relief nurse Claire. Then the relief nurse Claire speaks up and asks her own question.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The guest wonders whether the following question will come from the relief nurse Claire. The next question comes from the relief nurse Claire.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The guest asks if the following question will come from the relief nurse Claire. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The relief nurse Claire might deliver the following question. The guest listens.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "Perhaps the following question comes from the relief nurse Claire. The guest listens.",
                 "Where 「now」?", "Claire asked.", False),
                # Explicit device delivery: same-name voice, scheduled is-to-be, relative, elliptic ordinal, concession
                (claire + "The relief nurse Claire will voice the following question. The guest waits.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The lobby intercom Claire will voice the following question. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The forthcoming question is to be voiced by the relief nurse Claire. The guest waits.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The forthcoming question is to be voiced by the hallway intercom. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The intercom posed the first three questions. The fourth is to be delivered by the relief nurse Claire.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The relief nurse Claire posed the first three questions. The fourth is to be delivered by the intercom.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The intercom asked two questions. The third will be read aloud by the relief nurse Claire. The guest waits.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The relief nurse Claire asked two questions. The third will be read aloud by the intercom. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The guest faces the relief nurse Claire, who is to voice the next question. The guest waits.",
                 "Where 「now」?", "Claire asked.", True),
                (claire + "The relief nurse Claire faces the intercom, which is to voice the next question. The guest waits.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The following question will come from the intercom, although the relief nurse Claire asked me for a glass of water.",
                 "Where 「now」?", "Claire asked.", False),
                (claire + "The following question will come from the intercom, although the relief nurse Claire interrupts and asks her own question.",
                 "Where 「now」?", "Claire asked.", True),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                    self.assertEqual(
                        expected,
                        tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                    )
                    self.assertFalse(
                        tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                    )
                    payload = json.dumps(spoken, ensure_ascii=False)
                    client = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(
                                create=lambda **_kw: SimpleNamespace(
                                    choices=[SimpleNamespace(
                                        message=SimpleNamespace(content=payload),
                                        finish_reason="stop",
                                    )],
                                    usage=None,
                                )
                            )
                        )
                    )
                    native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                    self.assertEqual(spoken if expected else [], native_rows)

    def test_playback_source_persistence_adjuncts_greetings_cutin_and_scene_reset(self):
        """Pin span-local persistence across actions/greetings, whether-adjuncts, cut-in binding, and scene resets."""
        from types import SimpleNamespace
        import generate_script
        params = generate_script.LLMGenParams(structured_output="off")
        nadia = "The hall console is nicknamed “Nadia”. The shift clerk Nadia stood beside it. "
        iris = "The hall receiver is nicknamed “Iris”. The relief nurse Iris stood beside it. "
        zoe = "The answering machine is nicknamed “Zoë”. The night usher Zoë stood by it. "
        ines = "The intercom is called “Inès”. The relief nurse Inès is here. "
        renee = "The intercom is nicknamed “Renée”. The night usher Renée stood beside it. "

        def assert_paths(chunk, spoken, narrator, expected):
            analysis = analyze_outer_quote_regions(chunk)
            with self.subTest(chunk=chunk):
                self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                for kwargs in ({}, {"quote_analysis": analysis}):
                    self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                    self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                self.assertEqual(
                    expected,
                    tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                )
                self.assertFalse(
                    tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                )
                payload = json.dumps(spoken, ensure_ascii=False)
                client = SimpleNamespace(
                    chat=SimpleNamespace(
                        completions=SimpleNamespace(
                            create=lambda **_kw: SimpleNamespace(
                                choices=[SimpleNamespace(
                                    message=SimpleNamespace(content=payload),
                                    finish_reason="stop",
                                )],
                                usage=None,
                            )
                        )
                    )
                )
                native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                self.assertEqual(spoken if expected else [], native_rows)

        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                # Embedded whether / if / epistemic adverb through comma-delimited adjuncts
                (iris + "The technician established that, after the announcement, the next question would be voiced by the relief nurse Iris.",
                 "À midi 「précisément」?", "Iris asked.", True),
                (iris + "The technician tried to establish whether, after the announcement, the next question would be voiced by the relief nurse Iris.",
                 "À midi 「précisément」?", "Iris asked.", False),
                (nadia + "The director confirmed that, after the bell, the shift clerk Nadia would voice the next question.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The director wondered whether, after the bell, the shift clerk Nadia would voice the next question.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                (nadia + "The director proved that, after the bell, in the foyer, the next question comes from the shift clerk Nadia.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The director checked whether, after the bell, in the foyer, the next question comes from the shift clerk Nadia.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                (nadia + "Clearly, after the bell, the next question comes from the shift clerk Nadia.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "Perhaps, after the bell, the next question comes from the shift clerk Nadia.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                # Simultaneous unrelated greetings vs real interruption / cancellation
                (iris + "The relief nurse Iris will ask the next question herself, although the receptionist says hello to a visitor.",
                 "À midi 「précisément」?", "Iris asked.", True),
                (iris + "The receiver will play the next question while the relief nurse Iris says hello to an arriving visitor.",
                 "À midi 「précisément」?", "Iris asked.", False),
                (nadia + "The hall console starts its question while the shift clerk Nadia interrupts and asks her own question.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The hall console starts its question while the shift clerk Nadia whispers hello to an arriving guest.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                (zoe + "The answering machine starts its question. The usher Zoë interrupts it to ask this instead.",
                 "Where 「exactly」?", "Zoë asked.", True),
                (zoe + "The answering machine starts its question. The usher Zoë murmurs a greeting without interrupting it.",
                 "Where 「exactly」?", "Zoë asked.", False),
                (nadia + "The hall console will play the next question. The shift clerk Nadia unplugs the console.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The hall console will play the next question. The shift clerk Nadia did not unplug the console.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                # Persistence across unrelated guest/ambient actions & interrogatives vs genuine reassignment
                (zoe + "The next question comes from the relief usher Zoë. The guest relaxed.",
                 "Where 「exactly」?", "Zoë asked.", True),
                (zoe + "The next question comes from the desk unit Zoë. The guest relaxed.",
                 "Where 「exactly」?", "Zoë asked.", False),
                (zoe + "The next question comes from Zoë, our relief usher. The guest relaxed.",
                 "Where 「exactly」?", "Zoë asked.", True),
                (zoe + "The next question comes from Zoë, our answering machine. The guest relaxed.",
                 "Where 「exactly」?", "Zoë asked.", False),
                (zoe + "The guest faces the relief usher Zoë, who is to voice the next question. The hallway fell quiet.",
                 "Where 「exactly」?", "Zoë asked.", True),
                (zoe + "The relief usher Zoë faces the answering machine, which is to voice the next question. The hallway fell quiet.",
                 "Where 「exactly」?", "Zoë asked.", False),
                (ines + "The following question will come from the relief nurse Inès. Has the guest settled down?",
                 "Where 「exactly」?", "Inès asked.", True),
                (ines + "Will the following question come from the relief nurse Inès? The guest settles down.",
                 "Where 「exactly」?", "Inès asked.", False),
                (iris + "The receiver will play the next question. The guest hung up her coat. The relief nurse Iris took over and voiced that question herself.",
                 "À midi 「précisément」?", "Iris asked.", True),
                (iris + "The receiver will play the next question. The guest hung up her coat and pushed the empty chair aside.",
                 "À midi 「précisément」?", "Iris asked.", False),
                (iris + "The receiver is to voice the next question. Rain ticked on the window. The relief nurse Iris then voiced the next question in person.",
                 "À midi 「précisément」?", "Iris asked.", True),
                (iris + "The receiver is to voice the next question. Rain ticked on the window.",
                 "À midi 「précisément」?", "Iris asked.", False),
                # Cut-in delivery bound to actor & target utterance vs conflicting tag / unrelated cut-in / device
                (zoe + "The answering machine chirped, but the relief usher Zoë cut in with the next question.",
                 "Where 「exactly」?", "Zoë asked.", True),
                (zoe + "The relief usher Zoë spoke, but Noémie cut in with the next question.",
                 "Where 「exactly」?", "Zoë asked.", False),
                (nadia + "While the hall console queued the next question, the shift clerk Nadia cut in and asked that very question.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "While the hall console queued the next question, Camille cut in and asked that very question.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                (nadia + "The hall console will play the next question. The shift clerk Nadia cut in with the next question.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The hall console will play the next question. The shift clerk Nadia cut in with a laugh.",
                 "À quelle 「heure」?", "Nadia asked.", False),
                (nadia + "The next question will now be delivered by the shift clerk Nadia.",
                 "À quelle 「heure」?", "Nadia asked.", True),
                (nadia + "The next question will now be delivered by the hall console.",
                 "À quelle 「heure」?", "Nadia asked.", False),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                assert_paths(chunk, spoken, narrator, expected)

            # Canonical closed-scene reset controls with and without temporal adverb `now`,
            # plus a no-source second span confirming no cross-span lookback.
            transition = "she said.\n\n* * *\n\nThe next morning came."
            for prior, lead, expected in (
                ("The intercom will voice the next question.",
                 renee + "The next question comes from the night usher Renée.", True),
                ("The night usher Renée will voice the next question.",
                 renee + "The next question comes from the intercom.", False),
                ("The intercom will voice the next question.",
                 renee + "The next question now comes from the night usher Renée.", True),
                ("The night usher Renée will voice the next question.",
                 renee + "The next question now comes from the intercom.", False),
                ("The intercom will voice the next question.",
                 "The night usher Renée stood beside the hall door.", True),
            ):
                reply = "Où est 「Luc」?"
                tail = "Renée asked."
                quoted = f"{inner}{reply}{end}"
                chunk = f"{outer}{prior}{close} {transition}\n\n{outer}{lead}{close} {quoted} {tail}"
                prefix = [{"type": "SPOKEN", "text": prior},
                          {"type": "NARRATOR", "text": transition},
                          {"type": "SPOKEN", "text": lead}]
                spoken = prefix + [{"type": "SPOKEN", "text": reply},
                                   {"type": "NARRATOR", "text": tail}]
                narrator = prefix + [{"type": "NARRATOR", "text": f"{quoted} {tail}"}]
                assert_paths(chunk, spoken, narrator, expected)

    def test_clause_scoped_concession_same_device_repeat_and_depiction_location(self):
        from types import SimpleNamespace
        import generate_script
        params = generate_script.LLMGenParams(structured_output="off")
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, reply, tail, expected in (
                # Finding 1: fronted/causal/coord/trailing concession & unrelated negation
                # must not hide affirmative playback by another device; negated governing
                # playback still yields to a live speaker.
                ("The usher passed the sign marked “wait”. Even though the intercom has no power, the battery recorder will replay the following question",
                 "When 「precisely」?", "the usher asked.", False),
                ("The usher passed the sign marked “wait”. The battery recorder will not replay the following question. The usher will ask it herself",
                 "When 「precisely」?", "the usher asked.", True),
                ("The nurse saw “go”. Although the intercom is not wired, the recorder will play the following question",
                 "Where 「exactly」?", "the nurse asked.", False),
                ("The docent stood beside the plaque marked “ready”. Because the intercom is not connected, the next question comes from the backup player",
                 "When 「precisely」?", "the docent asked.", False),
                ("The docent stood beside the plaque marked “ready”. Because the backup player is muted, the next question does not come from the backup player. The docent will ask it herself",
                 "When 「precisely」?", "the docent asked.", True),
                ("The clerk waited by the sign marked “ready”. The main radio is not wired, so the desk speaker will broadcast the next prompt",
                 "When 「precisely」?", "the clerk asked.", False),
                ("The clerk waited by the sign marked “ready”. The main radio is wired, so the clerk stops the desk speaker from broadcasting the next prompt",
                 "When 「precisely」?", "the clerk asked.", True),
                ("The usher stood by the door marked “ready”. The battery recorder will replay the following question, although the intercom is not wired",
                 "When 「precisely」?", "the usher asked.", False),
                ("The usher stood by the door marked “ready”. The battery recorder tries to replay the following question, although the usher interrupts and asks her own question",
                 "When 「precisely」?", "the usher asked.", True),
                # Finding 2: same-device additive/coordinated repeat stays playback;
                # a live-subject second conjunct overrides.
                ("The usher saw “go”. The console not only replays the next prompt but also repeats it",
                 "Where 「exactly」?", "the usher asked.", False),
                ("The archivist stood near “ready”. The kiosk broadcasts the following prompt and announces it again",
                 "When 「precisely」?", "the archivist asked.", False),
                ("The archivist stood near “ready”. The kiosk broadcasts the following prompt while the archivist asks her own question",
                 "When 「precisely」?", "the archivist asked.", True),
                ("The usher stood near “ready”. The terminal not only chimes softly but also replays the next prompt",
                 "When 「precisely」?", "the usher asked.", False),
                ("The usher stood near “ready”. The usher not only silences the terminal but also asks the next prompt live",
                 "When 「precisely」?", "the usher asked.", True),
                # Finding 3: trailing, post-subject, and mid-predicate depiction locations
                # bind depicted speech; outside-artwork, object-location, and negated
                # trailing locations stay live.
                ("The mural depicts the nurse beside “go”. The nurse stepped forward and asked the next question inside the mural",
                 "Where 「exactly」?", "the nurse asked.", False),
                ("The mural depicts the nurse beside “go”. The nurse stepped forward and asked the next question outside the mural",
                 "Where 「exactly」?", "the nurse asked.", True),
                ("The mural depicts the curator beside “ready”. The curator inside the mural leaned forward and asked the next question",
                 "When 「precisely」?", "the curator asked.", False),
                ("The mural depicts a figure beside “ready”. The curator pointed at the figure inside the mural and asked me a question",
                 "When 「precisely」?", "the curator asked.", True),
                ("The comic portrays the apprentice beside “ready”. The apprentice leaned forward in the comic and spoke the next question",
                 "When 「precisely」?", "the apprentice asked.", False),
                ("The comic portrays the apprentice beside “ready”. The apprentice stepped past the frame and asked her own question outside the comic, not inside the comic",
                 "When 「precisely」?", "the apprentice asked.", True),
                ("The panel marked “wait” depicts the porter. The porter turned and asked the following question from inside the illustration",
                 "Which 「one」?", "the porter asked.", False),
                ("The panel marked “wait” depicts the porter. The porter outside the illustration asked me the following question while the porter in the illustration kept smiling",
                 "Which 「one」?", "the porter asked.", True),
                ("The panel marked “wait” depicts the porter. The porter inside the illustration asked me the following question while the porter outside the illustration kept smiling",
                 "Which 「one」?", "the porter asked.", False),
                ("The conductor noticed a sign marked “wait”. As the old receiver is working, the portable player will not replay the following question, and the conductor will ask it herself",
                 "Which 「one」?", "the conductor asked.", True),
                ("The placard reads “stand by”. The player will not replay the following question, and the archivist beside the cartographer will pose it himself",
                 "Which 「one」?", "the cartographer asked.", False),
                # Finding 4: depiction in the first conjunct does not suppress a physical
                # speaker stepping past it in the next conjunct; in-mural/relative stays depicted.
                ("The mural beside “go” depicts the nurse, but the nurse stepped past it and asked me her own question",
                 "Where 「exactly」?", "the nurse asked.", True),
                ("Although the mural beside “ready” depicts the usher, the usher stepped past it to ask me her own question",
                 "When 「precisely」?", "the usher asked.", True),
                ("The painting beside “ready” portrays the docent, and inside the painting the docent stepped forward and asked the next question",
                 "When 「precisely」?", "the docent asked.", False),
                ("The mural beside “ready” depicts the usher, who stepped forward and asked the next question",
                 "When 「precisely」?", "the usher asked.", False),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                    self.assertEqual(
                        expected,
                        tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                    )
                    self.assertFalse(
                        tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                    )
                    payload = json.dumps(spoken, ensure_ascii=False)
                    client = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(
                                create=lambda **_kw: SimpleNamespace(
                                    choices=[SimpleNamespace(
                                        message=SimpleNamespace(content=payload),
                                        finish_reason="stop",
                                    )],
                                    usage=None,
                                )
                            )
                        )
                    )
                    native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                    self.assertEqual(spoken if expected else [], native_rows)

    def test_role_subject_and_predicate_boundaries(self):
        import pass_quality as pq

        for clause, members, predicate in (
            ("The clerk and the porter guard the entrance", ("the clerk", "the porter"), "guard the entrance"),
            ("The clerk and the porter guard old doors", ("the clerk", "the porter"), "guard old doors"),
            ("The clerk and the porter guard at night", ("the clerk", "the porter"), "guard at night"),
            ("The clerk and the porter guard inspected doors", ("the clerk", "the porter guard"), "inspected doors"),
            ("The clerk and the porter guard at night waited", ("the clerk", "the porter guard"), "at night waited"),
            ("The clerk and the porter guard returned", ("the clerk", "the porter guard"), "returned"),
            ("The nurse and the coach nurse both patients", ("the nurse", "the coach"), "nurse both patients"),
            ("At dawn, the student night nurse and the clerk waited", ("the student night nurse", "the clerk"), "waited"),
            ("At dawn the clerk and the student night porter waited", ("the clerk", "the student night porter"), "waited"),
            ("In the hall the clerk and the student nurse both returned", ("the clerk", "the student nurse"), "both returned"),
            ("The clerk and the student nurse each carried parcels", ("the clerk", "the student nurse"), "each carried parcels"),
            ("The clerk and the student nurse seldom guard the exit", ("the clerk", "the student nurse"), "seldom guard the exit"),
            ("The clerk and the student nurse guard newly painted doors", ("the clerk", "the student nurse"), "guard newly painted doors"),
            ("The clerk and the porter guard both", ("the clerk", "the porter"), "guard both"),
            ("The clerk and the porter guard each of the exits", ("the clerk", "the porter"), "guard each of the exits"),
            ("The clerk and the porter guard both exits at night", ("the clerk", "the porter"), "guard both exits at night"),
            ("The clerk and the relief pilot guard both exits facing the street",
             ("the clerk", "the relief pilot"), "guard both exits facing the street"),
            ("The clerk and the ferry warden staff both counters reserved for residents",
             ("the clerk", "the ferry warden"), "staff both counters reserved for residents"),
            ("The clerk and the quay inspector guard both ramps built by dockworkers",
             ("the clerk", "the quay inspector"), "guard both ramps built by dockworkers"),
            ("The clerk and the quay inspector guard both pass close by dockworkers",
             ("the clerk", "the quay inspector guard"), "both pass close by dockworkers"),
            ("The clerk and the ferry warden staff both signed in after dawn",
             ("the clerk", "the ferry warden staff"), "both signed in after dawn"),
            ("Between the towers the clerk and the harbor scout staff all kiosks overlooking the river",
             ("the clerk", "the harbor scout"), "staff all kiosks overlooking the river"),
            ("Beside our pier the clerk and the harbor scout staff each delivered a parcel",
             ("the clerk", "the harbor scout staff"), "each delivered a parcel"),
            ("The clerk and the relief pilot regularly move heavy trunks",
             ("the clerk", "the relief pilot"), "regularly move heavy trunks"),
            ("A pair of tired porters returned", ("a pair of tired porters",), "returned"),
        ):
            with self.subTest(clause=clause):
                self.assertEqual((members, predicate), pq._get_plural_role_subject(clause))

        self.assertIsNone(pq._get_plural_role_subject("In the hall I saw the nurse and the porter leave"))
        # Either title can be the antecedent of "they" in "guard both cross paths".
        # A finite verb with a determiner or an object with a reduced relative
        # resolves which title the following distinction actually retracts.
        for title in ("the quay inspector", "the quay inspector guard"):
            claim = f"The clerk was also {title}"
            for predicate, equated in (
                ("both cross paths by the docks", False),
                ("both cross the bridge", title == "the quay inspector"),
                ("both crossings built by masons", title == "the quay inspector guard"),
            ):
                clause = "The clerk and the quay inspector guard " + predicate
                with self.subTest(title=title, predicate=predicate):
                    self.assertEqual(equated, pq._has_role_identity(
                        [claim, clause, "They were two distinct people"], "the clerk", title))
        claim = "The ward nurse was also the student nurse"
        ambiguous = "The ward nurse and the student nurse both guard dogs"
        distinct = "They were two different people"
        self.assertFalse(pq._has_role_identity([claim, ambiguous, distinct], "the ward nurse", "the student nurse"))
        self.assertTrue(pq._has_role_identity([claim, ambiguous, distinct, claim], "the ward nurse", "the student nurse"))
        for correction, equated in (
            ("The student nurse wasn’t even the ward nurse", False),
            ("The student nurse wasn’t even the head nurse", True),
            ("By noon, the student nurse was no longer the ward nurse", False),
            ("By noon, the student nurse was no longer the head nurse", True),
            ("At the winter meeting, the student nurse was no longer the ward nurse", False),
            ("During the winter recess, the student nurse was no longer the head nurse", True),
            ("The two nurses were two different people from the start", False),
            ("The two nurses were two separate people’s attendants", True),
            ("A pair of porters waited: they were two separate people", True),
            ("The ward nurse greeted a pair of porters: they were two separate people", False),
        ):
            with self.subTest(correction=correction):
                self.assertEqual(equated, pq._has_role_identity([claim, correction], "the ward nurse", "the student nurse"))

        for title in ("the river pilot", "the river pilot guard", "the station master"):
            statements = [f"The clerk was also {title}", "The clerk and the river pilot guard cracked crates", distinct]
            self.assertEqual(title == "the station master", pq._has_role_identity(statements, "the clerk", title))

        denied = [claim, "As of noon, the student nurse was by then no longer the ward nurse"]
        for latest, equated in (
            ("At dusk, the student nurse was again the ward nurse", True),
            ("The ward nurse is once more the student nurse", True),
            ("The ward nurse again helped the student nurse", False),
            ("The student nurse was again the other ward nurse", False),
            ("The head nurse was again the ward nurse", False),
            ("After the vote, the student nurse was once again the ward nurse", True),
            ("Under the unverified account, the student nurse was once again the ward nurse", False),
            ("Following the hearing, the student nurse was again the ward nurse", True),
            ("In the presence of both clerks, the student nurse was again the ward nurse", True),
            ("In the preliminary account of both clerks, the student nurse was again the ward nurse", False),
            ("On Tuesday, the student nurse was once again the ward nurse", True),
            ("Two days before the vote, the student nurse was once again the ward nurse", True),
            ("After Friday evening, allegedly, the student nurse was again the ward nurse", False),
            ("On the preliminary chart, the student nurse was once again the ward nurse", False),
            ("On paper, the student nurse was once again the ward nurse", False),
            ("After the vote, allegedly, the student nurse was again the ward nurse", False),
            ("Hypothetically, the student nurse was again the ward nurse", False),
            ("At dusk if the bell rang, the student nurse was again the ward nurse", False),
        ):
            with self.subTest(latest=latest):
                self.assertEqual(equated, pq._has_role_identity(
                    [*denied, latest], "the ward nurse", "the student nurse"))

        artwork = "The tapestry marked “wait” depicts the porter and the door."
        for gesture, location in (
            ("the door and the porter inside the tapestry", "the tapestry"),
            ("the door inside the tapestry and the porter", None),
        ):
            with self.subTest(gesture=gesture):
                report = pq._get_governing_role_report(
                    f"{artwork} The clerk looked at {gesture} once again quietly asked me the next question in person"
                )
                self.assertEqual("the porter", report["subject"])
                self.assertEqual(location, report["location"])
                self.assertEqual(bool(location), report["depicted_subject"])

        for modifier in ("for two minutes quietly", "at length quietly", "during the ceremony", "during that hearing"):
            for gesture, depicted in (("the door inside the tapestry, and the porter", False),
                                      ("the door, and the porter inside the tapestry", True)):
                with self.subTest(gesture=gesture, modifier=modifier):
                    report = pq._get_governing_role_report(
                        f"{artwork} The clerk looked at {gesture} {modifier} asked me the next question in person"
                    )
                    self.assertEqual("the porter", report["subject"])
                    self.assertEqual(depicted, report["depicted_subject"])
                    self.assertEqual(not depicted, report["external_report"])

        for qualifier in ("never", "allegedly", "will"):
            verb = "ask" if qualifier == "will" else "asked"
            context = (f"{artwork} The clerk looked at the door inside the tapestry, and the porter "
                       f"during the hearing {qualifier} {verb} me the next question in person")
            self.assertNotEqual("the porter", pq._get_governing_role_report(context)["subject"])

    def test_depicted_role_requires_an_asserted_report_from_the_live_subject(self):
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for predicate, allowed in (("with obvious delight asked", True), ("without pausing asked", True),
                                       ("during the ceremony quietly asked", True),
                                       ("with obvious delight never asked", False),
                                       ("with obvious delight allegedly asked", False),
                                       ("without speaking asked", False), ("with luck will ask", False)):
                lead = ("The fresco marked “hold” depicts a watchman and a bell. The guide pointed "
                        f"at the bell inside the fresco, and the watchman {predicate} me the next question in person")
                question, tag = "Who saw 『Rémi』?", "the watchman asked."
                source = f"{outer}{lead}{close} {inner}{question}{end} {tag}"
                rows = [{"type": "SPOKEN", "text": lead}, {"type": "SPOKEN", "text": question},
                        {"type": "NARRATOR", "text": tag}]
                with self.subTest(source=source):
                    self.assertEqual(allowed, validate_segment_quality(source, rows)["passed"])

    def test_mixed_sibling_depicted_origin_fronted_while_and_live_adverb(self):
        """Pin depicted speech origins, fronted while clauses, and live-adverb licensing."""
        from types import SimpleNamespace
        import generate_script
        import pass_quality as pq
        params = generate_script.LLMGenParams(structured_output="off")
        for unlisted in ("farrier", "cooper", "chandler"):
            self.assertNotIn(unlisted, pq._HUMAN_ROLE_NOUNS)
        for outer, close, inner, end in (
            ("\u2018", "\u2019", "'", "'"),
            ("'", "'", "\u2018", "\u2019"),
        ):
            for lead, reply, tail, expected in (
                ("The sign reads “go”. The west guard was also the east guard. They were two different people from the beginning. Two minutes after the east guard sat down, the west guard asked me the next question",
                 "Who took 『Noémie』 to «Liège»?", "the east guard asked.", False),
                ("The sign reads “go”. The west guard was also the east guard. Both of the porters waited. They were two different people from the beginning. Two minutes after the east guard sat down, the west guard asked me the next question",
                 "Who took 『Noémie』 to «Liège»?", "the east guard asked.", True),
                ("The sign reads “go”. The west guard was also the east guard. They were two different people: one wore green. Two minutes after the east guard sat down, the west guard asked me the next question",
                 "Who took 『Noémie』 to «Liège»?", "the east guard asked.", False),
                ("The sign reads “go”. The west guard was also the east guard. Both of the porters waited. They were two different people: one wore green. Two minutes after the east guard sat down, the west guard asked me the next question",
                 "Who took 『Noémie』 to «Liège»?", "the east guard asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. Together, the student nurse and the ward nurse returned. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", False),
                ("The dial reads “go”. The ward nurse was also the student nurse. Together, the student doctor and the ward nurse returned. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. Both of the nurses waited. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", False),
                ("The dial reads “go”. The ward nurse was also the student nurse. Both of the doctors waited. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. The two nurses were two separate people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", False),
                ("The dial reads “go”. The ward nurse was also the student nurse. The two doctors were two separate people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. The three nurses waited. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. The two village nurses waited. They were two distinct people. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. The student nurse wasn’t actually the ward nurse. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", False),
                ("The dial reads “go”. The ward nurse was also the student nurse. The student doctor wasn’t actually the ward nurse. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The dial reads “go”. The ward nurse was also the student nurse. Both of the nurses waited. They weren’t actually the same person. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", False),
                ("The dial reads “go”. The ward nurse was also the student nurse. Both of the doctors waited. They weren’t actually the same person. Three minutes after the student nurse sat down, the ward nurse asked me the following question",
                 "Who took 『Noémie』 to «Liège»?", "the student nurse asked.", True),
                ("The mosaic marked “go” depicts the porter and a door. The clerk looked at the door and the porter within the mosaic rather softly asked me the following question in person",
                 "Who took 『Noémie』 to «Liège»?", "the porter asked.", False),
                ("The mosaic marked “go” depicts the porter and a door. The clerk looked at the door within the mosaic and the porter rather softly asked me the following question in person",
                 "Who took 『Noémie』 to «Liège»?", "the porter asked.", True),
                ("The dial reads “wait”. Two and a half days before the porter returned, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The dial reads “wait”. Two and a half days before the porter returned, the weaver asked me the next question",
                 "Where 「exactly」?", "the weaver asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. Rain fell. The bell rang. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. They were not the same person after all. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. In fact, they were two separate people. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. In fact, the porter was not the weaver after all. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. The porter did not collect her coat. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. The porter was never the weaver. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. The porter was certainly not the weaver. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. The porter was certainly not the usher. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. The weaver was the porter’s twin sister. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The sign reads “wait”. The weaver is also the porter. The weaver greeted the porter’s twin sister. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. Two tired ushers arrived. They were two different people. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. Iris and René returned. They were two different people. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver is also the porter. Iris and René returned. The weaver and the porter waited. They were two different people. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The fresco marked “wait” depicts the midwife. The nurse looked at the clock and the midwife inside the old fresco now quietly asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", False),
                ("The fresco marked “wait” depicts the midwife. The nurse looked at the clock inside the old fresco and the midwife then quietly asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", True),
                ("The fresco marked “wait” depicts the midwife. The midwife inside the fresco looked at the lamp and then asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", False),
                ("The fresco marked “wait” depicts the midwife. The nurse looked at the lamp and the midwife inside the fresco asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", False),
                ("The fresco marked “wait” depicts the midwife. The midwife looked at the lamp inside the fresco and then asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", True),
                ("The fresco marked “wait” depicts the midwife. The midwife inside the fresco looked at the lamp and the nurse asked me the next question in person",
                 "Where 「exactly」?", "the nurse asked.", True),
                ("The panel marked “wait” depicts the midwife. The midwife pointed at the lamp in the panel and then asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", True),
                ("The panel marked “wait” depicts the midwife. The midwife inside the panel pointed at the lamp and then asked me the next question in person",
                 "Where 「exactly」?", "the midwife asked.", False),
                ("The sign reads “wait”. The weaver, also known as the porter, returned. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver and the porter are one and the same person. Rain fell. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", True),
                ("The sign reads “wait”. The weaver and the porter are not one and the same person. Just after dawn, the weaver asked me the next question",
                 "Where 「exactly」?", "the porter asked.", False),
                ("The panel marked “wait” depicts the weaver. The weaver asked me the next question while pointing to the shuttle in the panel",
                 "Where 「exactly」?", "the weaver asked.", True),
                ("The panel marked “wait” depicts the weaver. The weaver in the panel asked me the next question while pointing to the shuttle",
                 "Where 「exactly」?", "the weaver asked.", False),
                ("The dial reads “wait”. Half an hour after the usher returned, the clockmaker asked me the following question",
                 "Where 「exactly」?", "the usher asked.", False),
                ("The dial reads “wait”. Half an hour after the usher returned, the clockmaker asked me the following question",
                 "Where 「exactly」?", "the clockmaker asked.", True),
                ("The dial reads “wait”. Just after the east wing guard left, the west wing guard asked me the following question",
                 "Where 「exactly」?", "the east wing guard asked.", False),
                ("The dial reads “wait”. The east wing guard was also the nurse. Just after the bell rang, the west wing guard asked me the following question",
                 "Where 「exactly」?", "the nurse asked.", False),
                ("The dial reads “wait”. The west wing guard was also the nurse. Just after the bell rang, the west wing guard asked me the following question",
                 "Where 「exactly」?", "the nurse asked.", True),
                ("The painting marked “wait” depicts the clockmaker. The clockmaker asked me the next question after rather slowly inspecting the bell inside the painting",
                 "Where 「exactly」?", "the clockmaker asked.", True),
                ("The painting marked “wait” depicts the clockmaker. The clockmaker inside the painting asked me the next question after rather slowly inspecting the bell",
                 "Where 「exactly」?", "the clockmaker asked.", False),
                ("The notice reads “wait”. A few hours before the nurse left, the lantern keeper asked me the following question",
                 "Where 「exactly」?", "the lantern keeper asked.", True),
                ("The notice reads “wait”. A few hours before the nurse left, the lantern keeper asked me the following question",
                 "Where 「exactly」?", "the nurse asked.", False),
                ("The notice reads “wait”. Just before the bell rang, the watchmaker asked me the following question",
                 "Where 「exactly」?", "the watchmaker asked.", True),
                ("The drawing marked “wait” depicts the watchmaker. The watchmaker asked me the next question after very carefully inspecting the lantern keeper inside the drawing",
                 "Where 「exactly」?", "the watchmaker asked.", True),
                ("The drawing marked “wait” depicts the watchmaker. The watchmaker inside the drawing asked me the next question after very carefully inspecting the lantern keeper",
                 "Where 「exactly」?", "the watchmaker asked.", False),
                ("The sign reads “pause”. The clerk played the following question unusually slowly back from a recording of the miller",
                 "Where 「exactly」?", "the miller asked.", False),
                ("The sign reads “pause”. After the clerk played a greeting unusually slowly back from a recording of the miller, the miller asked me the following question personally",
                 "Where 「exactly」?", "the miller asked.", True),
                ("The sign reads “pause”. Shortly before noon, because the miller waited, the surveyor asked me the next question personally",
                 "Where 「exactly」?", "the surveyor asked.", True),
                ("The sign reads “pause”. Shortly before noon, because the miller waited, the surveyor asked me the next question personally",
                 "Where 「exactly」?", "the miller asked.", False),
                ("The etching marked “pause” depicts the surveyor. The surveyor asked me the following question after unusually carefully tracing the doorway inside the etching",
                 "Where 「exactly」?", "the surveyor asked.", True),
                ("The etching marked “pause” depicts the surveyor. The surveyor inside the etching asked me the following question after unusually carefully tracing the doorway",
                 "Where 「exactly」?", "the surveyor asked.", False),
                ("The notice reads “stop”. The potter is here. The clerk played the upcoming message back from the recording of the potter",
                 "Where 「exactly」?", "the potter asked.", False),
                ("The notice reads “stop”. After the clerk played a message back from the recording, the potter will ask me the next question in person",
                 "Where 「exactly」?", "the potter asked.", True),
                ("The mural marked “stop” depicts the carter. The carter asked me the next question after examining the arch inside the mural",
                 "Where 「exactly」?", "the carter asked.", True),
                ("The mural marked “stop” depicts the carter. The carter asked me the next question under the arch inside the mural",
                 "Where 「exactly」?", "the carter asked.", False),
                ("The poster marked “stop” depicts the guard. Before dawn, when the bell rang, the guard beside the poster asked me the next question",
                 "Where 「exactly」?", "the guard asked.", True),
                ("The poster marked “stop” depicts the guard. Before dawn, when the bell rang, the guard inside the poster asked me the next question",
                 "Where 「exactly」?", "the guard asked.", False),
                ("The board reads “stop”. Despite the drizzle, because the door stuck, the glassblower asked me the next question personally",
                 "Where 「exactly」?", "the glassblower asked.", True),
                ("The board reads “stop”. Despite the drizzle, because the door stuck, the glassblower asked me the next question personally",
                 "Where 「exactly」?", "the carter asked.", False),
                ("The mosaic marked “go” portrays the nurse. The nurse asked the following question at a table within the mosaic",
                 "Where 「exactly」?", "the nurse asked.", False),
                ("The mosaic marked “go” portrays the nurse. The nurse asked the following question at a table beside the mosaic",
                 "Where 「exactly」?", "the nurse asked.", True),
                ("The print marked “go” depicts the clerk. Before the clerk in the print waved, the clerk outside the print posed the next question",
                 "Where 「exactly」?", "the clerk asked.", True),
                ("The sketch marked “go” depicts the farrier. The farrier asked me the next question after looking at the lantern inside the sketch",
                 "Where 「exactly」?", "the farrier asked.", True),
                ("The sign reads “go”. The baker greeted me in person. The nurse played the next line from a tape of the baker",
                 "Where 「exactly」?", "the baker asked.", False),
                ("The sign reads “go”. The farrier will ask the following question personally before the nurse listens to a tape",
                 "Where 「exactly」?", "the farrier asked.", True),
                ("The sign reads “go”. The farrier will ask the following question personally before the nurse listens to a tape",
                 "Where 「exactly」?", "the clerk asked.", False),
                # (1) Depicted speech location vs physical near-art / incidental object / separate listener / negated
                ("The illustration labelled “quiet” depicts the porter. The porter asked me the next question from the doorway inside the illustration",
                 "Have you seen 「Élan」?", "the porter asked.", False),
                ("The illustration labelled “quiet” depicts the porter. The porter asked me the next question from beside the illustration",
                 "Have you seen 「Élan」?", "the porter asked.", True),
                ("The etching labelled “halt” portrays the watchman. The watchman pointed at the lantern inside the etching and asked me the next question",
                 "Did you bring 「Étoile」?", "the watchman asked.", True),
                ("The etching labelled “halt” portrays the watchman. The watchman turned from the sentry inside the etching and asked me the next question",
                 "Did you bring 「Étoile」?", "the watchman asked.", True),
                ("The drawing labelled “halt” depicts the clerk. The clerk asked me the next question from behind the counter inside the drawing",
                 "Did you bring 「Étoile」?", "the clerk asked.", False),
                ("The drawing labelled “halt” depicts the clerk. The clerk asked me the next question, not from behind the counter inside the drawing",
                 "Did you bring 「Étoile」?", "the clerk asked.", True),
                ("The illustration labelled “quiet” depicts the porter. The porter called out the next question from the doorway inside the illustration",
                 "Have you seen 「Élan」?", "the porter asked.", False),
                ("The illustration labelled “quiet” depicts the porter",
                 "Have you seen 「Élan」?", "the porter asked.", False),
                # (2) Fronted While clause retains matrix subject/predicate; paired depicted/playback/speech negatives refuse
                ("The mural labelled “quiet” portrays the porter. While the porter in the mural listened, the porter outside the mural asked me the next question",
                 "Have you seen 「Élan」?", "the porter asked.", True),
                ("The mural labelled “quiet” portrays the porter. While the porter outside the mural listened, the porter in the mural asked me the next question",
                 "Have you seen 「Élan」?", "the porter asked.", False),
                ("The mural labelled “quiet” portrays the porter. While the porter in the mural shouted, the porter outside the mural asked me the next question",
                 "Have you seen 「Élan」?", "the porter asked.", False),
                ("The sign says “quiet”. While the interpreter listened to a rehearsal, the farrier asked me the next question himself",
                 "Have you seen 「Élan」?", "the farrier asked.", True),
                ("The notice says “halt”. While the archivist listened to a rehearsal, the chandler will ask me the next question in person",
                 "Did you bring 「Étoile」?", "the chandler asked.", True),
                ("The sign says “quiet”. While the farrier listened to a rehearsal, the receiver replayed the next question in the voice of the farrier",
                 "Have you seen 「Élan」?", "the farrier asked.", False),
                # (3) Explicit live-person adverbial licenses unlisted subject without role-list growth
                ("The sign says “quiet”. The farrier will ask me the next question in person",
                 "Have you seen 「Élan」?", "the farrier asked.", True),
                ("The sign says “quiet”. The farrier will personally ask me the next question",
                 "Have you seen 「Élan」?", "the farrier asked.", True),
                ("The sign says “quiet”. The player will replay the farrier asking me the next question",
                 "Have you seen 「Élan」?", "the farrier asked.", False),
                ("The notice says “halt”. The cooper will not ask me the next question in person",
                 "Did you bring 「Étoile」?", "the cooper asked.", False),
                ("The notice says “halt”. The cooper will ask me the next question in person in a printed speech bubble",
                 "Did you bring 「Étoile」?", "the cooper asked.", False),
                ("The sign says “quiet”. The farrier will voice the next printed question himself",
                 "Have you seen 「Élan」?", "the farrier asked.", False),
                ("The notice says “halt”. The recorder will ask me the next question in person",
                 "Did you bring 「Étoile」?", "the recorder asked.", False),
                ("The notice says “halt”. The cooper will ask me the next question",
                 "Did you bring 「Étoile」?", "the cooper asked.", False),
            ):
                chunk = f"{outer}{lead}{close} {inner}{reply}{end} {tail}"
                spoken = [{"type": "SPOKEN", "text": lead},
                          {"type": "SPOKEN", "text": reply},
                          {"type": "NARRATOR", "text": tail}]
                narrator = [{"type": "SPOKEN", "text": lead},
                            {"type": "NARRATOR", "text": f"{inner}{reply}{end} {tail}"}]
                analysis = analyze_outer_quote_regions(chunk)
                with self.subTest(chunk=chunk):
                    self.assertEqual(not expected, bool(analysis.get("unresolved_single_boundary")))
                    for kwargs in ({}, {"quote_analysis": analysis}):
                        self.assertEqual(expected, validate_segment_quality(chunk, spoken, **kwargs)["passed"])
                        self.assertFalse(validate_segment_quality(chunk, narrator, **kwargs)["passed"])
                    self.assertEqual(
                        expected,
                        tp.validate_segment_for_params(chunk, spoken, params, quote_analysis=analysis)["passed"],
                    )
                    self.assertFalse(
                        tp.validate_segment_for_params(chunk, narrator, params, quote_analysis=analysis)["passed"],
                    )
                    payload = json.dumps(spoken, ensure_ascii=False)
                    client = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(
                                create=lambda **_kw: SimpleNamespace(
                                    choices=[SimpleNamespace(
                                        message=SimpleNamespace(content=payload),
                                        finish_reason="stop",
                                    )],
                                    usage=None,
                                )
                            )
                        )
                    )
                    native_rows = tp.segment_chunk(client, "mock-model", chunk, params, max_retries=0)
                    self.assertEqual(spoken if expected else [], native_rows)

    def test_a_no_terminator_nested_quotation_still_abstains(self):
        # The forced sibling reading above must not fire when the candidate
        # has no paired quote of its own: `‘The dogs’ “run” and ‘fort’ are
        # here,` has no later mark to close the continuing span either, but
        # forcing the sibling would close a span that holds no speech and
        # certify the analysis that head abstained from. Both unclosed shapes
        # keep head's measured behaviour: no span survives unadopted, the
        # failed range is uncertain, auto/lexical abstain and `quotes` stays
        # quote_forced on main's split.
        for chunk in (
                "\u2018The dogs\u2019 \u201crun\u201d and \u2018fort\u2019 are here,",
                "\u2018He said \u201crun\u201d, and the dogs\u2019 \u2018fort\u2019 "
                "is here,"):
            with self.subTest(chunk=chunk):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertEqual([], analysis.get("adopted_single_quote_spans"))
                self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
                for mode in ("auto", "lexical"):
                    self.assertEqual(
                        (None, None),
                        tp.quote_regions_decision(mode, chunk, analysis))
                _entries, resolution = tp.quote_regions_decision(
                    "quotes", chunk, analysis)
                self.assertEqual("quote_forced", resolution)

    def test_a_mixed_convention_sibling_pins_the_no_own_closer_branch(self):
        # Rev5 nit 3: keeping the `own == -1` branch. The straight opener of
        # the sibling has no closer of its own, so it is a sibling and `Yes’`
        # closes; the `Yes` span exists. Removing the branch drops that span,
        # so this assertion is the mutation's discriminator. Either way no
        # wrong split is certified: "quotes" stays quote_forced.
        analysis = analyze_outer_quote_regions(MIXED_CONVENTION_SIBLING)
        if get_single_quoted_speech_spans is not None:
            self.assertEqual(
                [(0, 1, 4, 4)],
                get_single_quoted_speech_spans(MIXED_CONVENTION_SIBLING))
        self.assertEqual([], analysis.get("adopted_single_quote_spans"))
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, MIXED_CONVENTION_SIBLING,
                                          analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", MIXED_CONVENTION_SIBLING, analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertEqual(MIXED_CONVENTION_SIBLING_REGIONS, entries)

    def test_the_gate_rejects_the_repeated_attribution_inside_out_row(self):
        # Rev4 finding 3: the speech's opening words recur in the attribution,
        # so the old role check found main's inside-out row inside the narrator
        # text and accepted it. The 32 chunks × 2 gate paths must now be
        # rejected, and the
        # truthful row must still pass on both gate paths.
        for pronoun in REPEATED_ATTRIBUTION_PRONOUNS:
            for verb in REPEATED_ATTRIBUTION_VERBS:
                for obj in REPEATED_ATTRIBUTION_OBJECTS:
                    with self.subTest(pronoun=pronoun, verb=verb, obj=obj):
                        chunk = ("\u2018%s %s \u201c%s\u201d,\u2019 %s %s. "
                                 "Ben left." % (pronoun.capitalize(), verb, obj,
                                                pronoun, verb))
                        analysis = analyze_outer_quote_regions(chunk)
                        open_mark = chunk.index("\u201c")
                        close_mark = chunk.index("\u201d")
                        inverted = [
                            {"type": "NARRATOR", "text": chunk[:open_mark]},
                            {"type": "SPOKEN", "text": obj},
                            {"type": "NARRATOR", "text": chunk[close_mark + 1:]},
                        ]
                        truthful = [
                            {"type": "SPOKEN",
                             "text": "%s %s \u201c%s\u201d," % (
                                 pronoun.capitalize(), verb, obj)},
                            {"type": "NARRATOR",
                             "text": "%s %s. Ben left." % (pronoun, verb)},
                        ]
                        for gate_label, kwargs in (
                                ("analysis-backed", {"quote_analysis": analysis}),
                                ("analysis-free", {})):
                            with self.subTest(gate=gate_label):
                                report = validate_segment_quality(
                                    chunk, inverted, **kwargs)
                                self.assertFalse(report["passed"],
                                                 "32 chunks × 2 gate paths must fail")
                                self.assertIn(
                                    "quote_region_misclassified",
                                    {finding["code"]
                                     for finding in report["findings"]})
                                good = validate_segment_quality(
                                    chunk, truthful, **kwargs)
                                self.assertTrue(good["passed"], good["findings"])
        # The review's exact repro.
        chunk = "\u2018She said \u201crun\u201d,\u2019 she said. Ben left."
        analysis = analyze_outer_quote_regions(chunk)
        inverted = [
            {"type": "NARRATOR", "text": "\u2018She said"},
            {"type": "SPOKEN", "text": "run"},
            {"type": "NARRATOR", "text": ",\u2019 she said. Ben left."},
        ]
        self.assertFalse(validate_segment_quality(
            chunk, inverted, quote_analysis=analysis)["passed"])

    def test_a_nested_failed_range_marks_the_chunk_uncertain(self):
        # Rev4 finding 6: the scan resumes at the outer failed range's end but
        # still records the openers that started inside it, so a pair in the
        # inner range is not hidden.
        self.assertEqual(543, len(NESTED_FAILED_RANGE))
        analysis = analyze_outer_quote_regions(NESTED_FAILED_RANGE)
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        self.assertFalse(analysis.get("nested_single_quoted_speech"))
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, NESTED_FAILED_RANGE, analysis))
        self.assertEqual(
            (analysis["regions"], "quote_forced"),
            tp.quote_regions_decision("quotes", NESTED_FAILED_RANGE, analysis))

    def test_the_uncertainty_net_ignores_a_stray_apostrophe_in_double_quoted_prose(self):
        # Rev4 finding 4: a straight `'` after sentence punctuation and before
        # `-`/`"` is not a speech opener. Check paragraph damage separately.
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        for name, index, key, crosses_narration in STRAY_APOSTROPHE_FIXTURES:
            with self.subTest(fixture=name, index=index):
                with open(os.path.join(root, "app", "fixtures", name),
                          encoding="utf-8") as handle:
                    text = json.load(handle)["entries"][index][key]
                analysis = analyze_outer_quote_regions(text)
                self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
                entries, resolution = tp.quote_regions_decision(
                    "auto", text, analysis, auto_quote_roles=False)
                if crosses_narration:
                    self.assertTrue(analysis.get("unverified_quote_split"))
                    self.assertTrue(tp.is_marks_split_unvouched(analysis))
                    self.assertEqual((None, None), (entries, resolution))
                    self.assertEqual("quote_forced", tp.quote_regions_decision("quotes", text, analysis)[1])
                else:
                    self.assertIsNotNone(entries)
                    self.assertTrue(str(resolution).startswith("quote_presegmented"))
        for chunk in _stray_apostrophe_chunks():
            with self.subTest(chunk=chunk[:24]):
                analysis = analyze_outer_quote_regions(chunk)
                self.assertFalse(analysis.get("uncertain_single_quoted_speech"))
                self.assertIsNotNone(
                    tp.quote_regions_decision(
                        "auto", chunk, analysis, auto_quote_roles=False)[0])
                if not analysis.get("repairs"):
                    self.assertIsNotNone(
                        tp.quote_regions_decision("auto", chunk, analysis)[0])

    def test_a_targeted_chunk_can_also_be_uncertain(self):
        # Rev4 finding 10: one adopted span plus one unresolved range that
        # nests a pair. The gate uses the adopted span, so this is not main's
        # result; only the report's "gate stays main's for uncertain chunks"
        # sentence was wrong.
        analysis = analyze_outer_quote_regions(NESTED_AND_UNCERTAIN)
        self.assertTrue(analysis.get("nested_single_quoted_speech"))
        self.assertTrue(analysis.get("uncertain_single_quoted_speech"))
        self.assertEqual(1, len(analysis.get("adopted_single_quote_spans")))
        for mode in ("auto", "lexical"):
            self.assertEqual(
                (None, None),
                tp.quote_regions_decision(mode, NESTED_AND_UNCERTAIN, analysis))
        entries, resolution = tp.quote_regions_decision(
            "quotes", NESTED_AND_UNCERTAIN, analysis)
        self.assertEqual("quote_forced", resolution)
        self.assertEqual(analysis["regions"], entries)
        # The adopted span is the gate's, so main's inside-out first speech is
        # rejected on both paths and the analysis row still passes.
        analysis_row = [{"type": entry["type"], "text": entry["text"]}
                        for entry in analysis["regions"]]
        for gate_label, kwargs in (
                ("analysis-backed", {"quote_analysis": analysis}),
                ("analysis-free", {})):
            with self.subTest(gate=gate_label):
                bad = validate_segment_quality(
                    NESTED_AND_UNCERTAIN, NESTED_AND_UNCERTAIN_INVERTED, **kwargs)
                self.assertFalse(bad["passed"])
                good = validate_segment_quality(
                    NESTED_AND_UNCERTAIN, analysis_row, **kwargs)
                self.assertTrue(good["passed"], good["findings"])

    def test_double_quoted_decisions_and_gate_are_unchanged(self):
        # Differential guard: 260 synthetic chunks plus the quote shapes the
        # repository already tests must produce byte-identical decisions and
        # gate reports to origin/main e71775d33 (the merged base; the digest
        # was produced from that tree, with the British/split-head family held
        # out because rev3 deliberately makes it abstain). Both the
        # analysis-backed gate and the analysis-free gate are hashed.
        # The 22 unpaired chunks and 38 quoted mentions defer. Keep the
        # original digest for every other decision and gate result. One line was
        # replaced with a made-up one, which e71775d33 reads the same way.
        digest, deferred = _differential_digest()
        self.assertEqual(
            [(chunk, reason) for chunk in _differential_corpus()
             if (reason := _expected_auto_deferral_reason(chunk)) is not None],
            deferred)
        self.assertEqual(60, len(deferred))
        self.assertEqual(
            22, sum(reason == "auto_quote_unverified" for _, reason in deferred))
        self.assertEqual(
            38, sum(reason == "auto_quote_role_undecided" for _, reason in deferred))
        self.assertEqual(
            "a6c3133b6c35e2cf9ba53222799a6254fec9494a51ac14904dbbdf36f30caea1", digest)


if __name__ == "__main__":
    unittest.main()
