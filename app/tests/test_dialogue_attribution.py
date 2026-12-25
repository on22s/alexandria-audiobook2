"""The spoken-line detector, checked against lines whose answer is known.

Synthetic lines include both whole quotations and narration with quoted words.
"""
import unittest

from experiments.measure_dialogue_attribution import (classify, is_spoken_line,
                                                      measurable, quote_coverage)

SPOKEN = [
    '"What? I left it by the fountain!"',
    '"Check the label on the smallest bottle."',
    '"Everyone, step away from the scale."',
    '"Unit seven?"',
    '"......?"',
    '“We can’t store the paint outside.”',
]

NARRATION = [
    'Did anybody remember which cabinet had the word "Paint" on its label?',
    'The meter settled on the mark labeled "Low".',
    'A note above the switch read: "Turn this off before leaving."',
    'She said, “Try the green handle.” We had already tested every handle on the north wall.',
]


class SpokenLineTest(unittest.TestCase):
    def test_whole_dialogue_is_detected(self):
        missed = [t for t in SPOKEN if not is_spoken_line(t)]
        self.assertEqual([], missed)

    def test_narration_holding_a_quote_is_rejected(self):
        """THE CASES THAT FOOLED THE FIRST VERSION."""
        wrong = [t for t in NARRATION if is_spoken_line(t)]
        self.assertEqual([], wrong)

    def test_the_naive_rule_would_fail_these(self):
        """Keeps the fixtures honest: if they stop discriminating, this fails.

        The retired rule was "contains a quotation mark", and it accepted every
        line in NARRATION - which is exactly how 74% got quoted at someone.
        """
        naive = lambda t: '"' in t or "“" in t
        self.assertTrue(all(naive(t) for t in NARRATION))

    def test_an_entry_with_no_quote_is_not_a_spoken_line(self):
        self.assertFalse(is_spoken_line("The painter backed away."))
        self.assertEqual(0.0, quote_coverage(""))

    def test_coverage_is_a_share_not_a_count(self):
        # A long narration with one short quote must score low even though the
        # quote is present; a bare line of dialogue must score ~1.
        self.assertLess(quote_coverage(NARRATION[0]), 0.5)
        self.assertGreater(quote_coverage(SPOKEN[1]), 0.9)


class ClassifyTest(unittest.TestCase):
    def test_it_separates_narrator_attributed_dialogue(self):
        entries = ([{"speaker": "NARRATOR", "text": t} for t in SPOKEN[:4]] +
                   [{"speaker": "TEVA", "text": t} for t in SPOKEN[4:]] +
                   [{"speaker": "NARRATOR", "text": t} for t in NARRATION])
        out = classify(entries)
        self.assertEqual(6, out["spoken_lines"])   # narration excluded
        self.assertEqual(4, out["left_with_narrator"])

    def test_curly_quoted_lines_are_reported_separately(self):
        """First-person thought belongs to the narrator, so it cannot be
        counted as a misattribution without a reader who knows the book."""
        entries = [{"speaker": "NARRATOR", "text": '“The shelf is crooked.”'},
                   {"speaker": "NARRATOR", "text": '"Hold still!"'}]
        out = classify(entries)
        self.assertEqual(2, out["left_with_narrator"])
        self.assertEqual(1, out["straight_quoted_only"]["left_with_narrator"])


class MeasurabilityTest(unittest.TestCase):
    """A book that does not quote its dialogue must be refused, not scored.

    set7_part01 writes dialogue with no quotation marks at all, so the
    detector found 22 spoken lines in 6,173 entries and reported 59.1% - a
    number about the instrument, not the book.
    """

    def test_an_unquoted_book_is_refused(self):
        entries = [{"speaker": "TEVA", "text": "Is the hinge loose, Vela?"},
                   {"speaker": "VELA", "text": "Which hinge do you mean, Teva?"}] * 50
        ok, why = measurable(entries)
        self.assertFalse(ok)
        self.assertIn("quotation marks", why)

    def test_a_quoting_book_is_measured(self):
        entries = ([{"speaker": "TEVA", "text": '"Hold still!"'}] * 10 +
                   [{"speaker": "NARRATOR", "text": "She moved."}] * 40)
        ok, why = measurable(entries)
        self.assertTrue(ok, why)

    def test_no_entries_is_refused_rather_than_divided_by_zero(self):
        self.assertFalse(measurable([])[0])


class ApostropheTest(unittest.TestCase):
    """An apostrophe is not a quotation mark.

    A naive pair of straight quotes also matches two contractions.
    """

    APOSTROPHES = [
        "We can't reach the latch if it's above the door.",
        "Wait… isn't the lamp still lit?",
        "I don't mind if you're late.",
    ]

    def test_apostrophes_do_not_make_a_line_look_quoted(self):
        for line in self.APOSTROPHES:
            self.assertEqual(0.0, quote_coverage(line), line)
            self.assertFalse(is_spoken_line(line), line)

    def test_a_book_written_this_way_is_refused(self):
        entries = [{"speaker": "TEVA", "text": t} for t in self.APOSTROPHES] * 40
        ok, why = measurable(entries)
        self.assertFalse(ok, why)


class JapaneseQuoteFormTest(unittest.TestCase):
    """『』 is dialogue too, and this corpus uses it heavily.

    205 entries of seriesa18 and 155 of seriesa23 quote with 『』 - telepathy
    and quoted concepts. All 67 lines under the split speaker name were 『』
    speech, and a detector blind to the mark saw one of them.
    """

    def test_a_double_cornered_line_counts_as_spoken(self):
        self.assertTrue(is_spoken_line("『Vela-sama.』"))
        self.assertTrue(is_spoken_line("『I can see the signal now.』"))

    def test_narration_quoting_a_concept_still_does_not(self):
        # Same rule as every other mark: the quote must be the whole entry.
        self.assertFalse(is_spoken_line(
            "The notice 『Keep dry.』 appeared on every box in the "
            "warehouse, including the empty ones."))

    def test_single_cornered_brackets_still_count(self):
        self.assertTrue(is_spoken_line("「そうですね」"))


class RecordedSpokenFieldTest(unittest.TestCase):
    """When the script says whether a line was spoken, believe it.

    Quote coverage was only ever a reconstruction of something generation had
    thrown away, and it was wrong three times in one day: apostrophes counted
    as quotes, 『』 was invisible, and a book whose source holds 6,925 quote
    marks was called unmarked because our own pipeline stripped them.
    """

    def test_the_recorded_field_wins_over_the_punctuation_guess(self):
        # No quotes at all, yet marked spoken - exactly set7's situation.
        entries = [{"speaker": "NARRATOR", "text": "Is the hinge loose?",
                    "spoken": True}]
        self.assertEqual(1, classify(entries)["spoken_lines"])

    def test_a_line_recorded_as_narration_is_not_counted_despite_quotes(self):
        entries = [{"speaker": "NARRATOR", "text": '"Caution," he read aloud.',
                    "spoken": False}]
        self.assertEqual(0, classify(entries)["spoken_lines"])

    def test_older_scripts_still_fall_back_to_the_guess(self):
        entries = [{"speaker": "TEVA", "text": '"Hold still!"'}]
        self.assertEqual(1, classify(entries)["spoken_lines"])
