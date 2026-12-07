"""#2709 and #2708: the single-quote walkers must not certify a split they cannot settle.

Three chunks were certified with a wrong split on main:

- `‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces.` read `Yes’`
  as a possessive, because the pair inside the quoted exhibit label counted
  as nested speech and the span could close at the word-final `jurors’`.
- `‘He said “run” an’ went ’ome,’ she said.` closed the speech at the dialect
  elision `an’`, leaving the real closer `,’` with no opener.
- `‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. “Run!” Mara
  yelled.` made the exhibit's `«Q»` speech, because the later double-quoted
  speech kept the single-quoted span from being adopted and the walker's
  recorded ambiguity was ignored.

Each walker now records the mark whose two readings both fit, and the analysis
marks the chunk uncertain: Auto and lexical ask the model, "quotes" keeps the
split `quote_forced`, and Skip refuses it (#2700). The splits the marks do
settle are certified as before. All text is synthetic.
"""
import contextlib
import io
import unittest

from pass_quality import analyze_outer_quote_regions
from three_pass_generate import is_marks_split_unvouched, quote_regions_decision

ISSUE_2709_EXHIBIT = "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara left."
ISSUE_2709_ELISION = "‘He said “run” an’ went ’ome,’ she said."
ISSUE_2708 = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. “Run!” Mara yelled."

# Chunks main certified with a wrong split. Each now abstains.
UNSETTLED = {
    "2709 exhibit": ISSUE_2709_EXHIBIT,
    "2709 exhibit, double-quoted label": (
        "‘Yes’ she said, holding up ‘Exhibit “Q”’ to the jurors’ faces. Mara left."),
    "2709 exhibit, straight quotes": (
        "'Yes' she said, holding up 'Exhibit \"Q\"' to the jurors' faces. Mara left."),
    "2709 exhibit, closer after a name": (
        "‘Yes’ she said, holding up ‘Exhibit «Q»’ to Tom’ he said."),
    "2709 exhibit, plural possessive speech": (
        "‘The dogs’ ‘game “fetch”’ is for the boys’ she said."),
    "2709 elision": ISSUE_2709_ELISION,
    "2709 elision, goin’": "‘He said “run” so I was goin’ home,’ she said.",
    "2709 elision, sentence end": "‘He said “run” an’ went ’ome.’ She left.",
    "2709 elision, after a paired closer": "‘He said “run” an’ went to “the inn”’ she said.",
    "2709 elision, dropped opener": "‘He said “run” and left’ she said. Go home,’ he said.",
    "2708": ISSUE_2708,
    "2708, double-quoted label": (
        "‘Yes’ she said, holding up 'Exhibit “Q”' to the jurors’ faces. “Run!” Mara yelled."),
    "2708, curly label": (
        "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. “Run!” Mara yelled."),
}

# Splits the marks settle. Main certifies each, and so does the fix.
SETTLED = {
    # The continuing span closes after punctuation, so `dogs’` can only be a
    # possessive: the closer reading would leave `fun,’` with no opener.
    "closed nested quotation, punctuation closer": "‘The dogs’ ‘game “fetch”’ is fun,’ she said.",
    # The other convention closes its quotation before the span's closer.
    "other-convention quotation, later possessive": (
        "‘The dogs’ 'game “run”' was fun,’ Anna said to the boys’ mother."),
    # `boys’` is a possessive in narration, not a closer the speech left behind.
    "closer after a name, later possessive": (
        "‘He said “run” and Tom’ she said, and the boys’ bikes were gone."),
    # The later `,’` closes the sibling speech that opens before it.
    "closer after a name, sibling speech": (
        "‘He said “run” to Tom’ she said. ‘She said “go”,’ he said."),
    # `Hamlet’` closes the inner quotation; the outer speech goes on.
    "inner quotation closer": "‘He said “run” after reading ‘Hamlet’,’ she said.",
    "elision inside the speech": "‘He said “run” and got ’em out,’ she said.",
    # `.’s` is a possessive after an abbreviation, not a closer left behind.
    "closer after a name, abbreviation possessive": (
        "‘He said “run” to Tom’ she said of the U.S.’s army."),
    # A double-quoted book keeps its analysis: the single-quoted song title
    # holds no paired quote, so its elision doubt does not reach the chunk.
    "double-quoted book, elided title": (
        "“Go,” he said. Later she sang ‘Goin’ ’ome,’ the old song."),
}

# Known limits: main's certification is kept, and it is wrong. Each is a
# leftover of #2709, pinned so a later change is noticed.
KNOWN_LIMITS = {
    # The orphan check runs only after a word-final closer. After `!’` the
    # dropped opener before `Go home,’` leaves the speech in narration.
    "dropped opener after punctuation": "‘He said “run”!’ she said. Go home,’ he said.",
    # The recorded sibling mark opens the second span instead of lying inside
    # one, and the later double-quoted speech keeps both spans unadopted.
    "sibling mark with later double-quoted speech": (
        "‘Yes’ she said. ‘He said “run”,’ he said. “Go,” Ben said."),
}


def _decide(source):
    analysis = analyze_outer_quote_regions(source)
    with contextlib.redirect_stdout(io.StringIO()):
        decisions = {mode: quote_regions_decision(mode, source, analysis)
                     for mode in ("auto", "lexical", "quotes")}
    return analysis, decisions


class QuoteWalkerAmbiguityTests(unittest.TestCase):
    def test_a_split_the_walkers_cannot_settle_is_not_certified(self):
        for label, source in UNSETTLED.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertTrue(analysis["uncertain_single_quoted_speech"])
                self.assertEqual((None, None), decisions["auto"])
                self.assertEqual((None, None), decisions["lexical"])
                rows, resolution = decisions["quotes"]
                self.assertEqual("quote_forced", resolution)
                # "quotes" still returns what the marks say, uncertified.
                self.assertEqual(analysis["regions"], rows)
                self.assertTrue(is_marks_split_unvouched(analysis))

    def test_the_issue_splits_are_the_marks_own(self):
        # The fix records doubt; it does not move a boundary. The regions are
        # main's, so the gate and the model see the same chunk as before.
        expected = {
            ISSUE_2709_EXHIBIT: [("SPOKEN", "Yes’ she said, holding up ‘Exhibit Q’ to the jurors"),
                                 ("NARRATOR", "faces. Mara left.")],
            ISSUE_2709_ELISION: [("SPOKEN", "He said run an"),
                                 ("NARRATOR", "went ’ome,’ she said.")],
            ISSUE_2708: [("NARRATOR", "‘Yes’ she said, holding up 'Exhibit"), ("SPOKEN", "Q"),
                         ("NARRATOR", "' to the jurors’ faces."), ("SPOKEN", "Run!"),
                         ("NARRATOR", "Mara yelled.")],
        }
        for source, regions in expected.items():
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertEqual(regions, [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_a_split_the_marks_settle_is_still_certified(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_presegmented", decisions["quotes"][1])
                self.assertFalse(is_marks_split_unvouched(analysis))

    def test_known_limits_keep_mains_certification(self):
        for label, source in KNOWN_LIMITS.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_presegmented", decisions["quotes"][1])


if __name__ == "__main__":
    unittest.main()
