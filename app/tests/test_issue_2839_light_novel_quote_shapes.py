"""#2839: light-novel quote shapes, pinned in the existing quote walkers.

Each shape runs through the three walkers: `dialogue_spans.spoken_spans`,
`pass_quality._paired_quote_intervals` (strict, and with the continuation
reading) and `pass_quality.analyze_outer_quote_regions`. Shapes 1 to 5 already
read as the issue asks on main, so they are pinned as they are. Shape 6, a
single-quoted thought with a tag, is left to the model: the walkers pair
nothing, Auto asks the model, and the gate accepts SPOKEN or NARRATOR for the
quotation, as it does for a nested quotation in narration (#2861). All text and
names are made up.
"""
import unittest

import pass_quality as pq
import three_pass_generate as tp
from dialogue_spans import BLANK_LINE, spoken_spans
from generate_script import LLMGenParams

AUTO = LLMGenParams(segmentation="auto")


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def walk(text):
    """-> (spoken_spans texts, strict intervals, continuation intervals, marks, regions)."""
    spans = [text[start:end] for start, end in spoken_spans(text, "paired_quotes")]
    strict = pq._paired_quote_intervals(text, 0, len(text))
    marks = []
    continued = pq._paired_quote_intervals(text, 0, len(text), marks)
    regions = [(region["type"], region["text"])
               for region in pq.analyze_outer_quote_regions(text)["regions"]]

    def bodies(intervals):
        return None if intervals is None else [text[start + 1:end] for start, end in intervals]

    return spans, bodies(strict), bodies(continued), marks, regions


class LightNovelQuoteShapeTests(unittest.TestCase):
    def test_an_interruption_across_three_paragraphs(self):
        # Shape 1. The issue's text holds four quotations, not five (owner).
        text = ('"W-Wait! Don\'t—"\n\n"Too late," she cut in. "If you—"\n\n'
                'He lunged forward. "—even think about running, I\'ll freeze the floor."')
        speech = ["W-Wait! Don't—", "Too late,", "If you—",
                  "—even think about running, I'll freeze the floor."]
        spans, strict, continued, marks, regions = walk(text)
        self.assertEqual(speech, spans)
        self.assertEqual(speech, strict)
        self.assertEqual(speech, continued)
        self.assertEqual([], marks)
        self.assertEqual([("SPOKEN", speech[0]), ("SPOKEN", speech[1]),
                          ("NARRATOR", "she cut in."), ("SPOKEN", speech[2]),
                          ("NARRATOR", "He lunged forward."), ("SPOKEN", speech[3])], regions)
        for _role, region in regions:
            self.assertIsNone(BLANK_LINE.search(region))

    def test_square_brackets_inside_a_speech(self):
        # Shape 2: the brackets are words of the speech, not a quotation.
        text = '"Did it just say [Appraisal]? Check [Status] now!"'
        body = "Did it just say [Appraisal]? Check [Status] now!"
        spans, strict, continued, marks, regions = walk(text)
        self.assertEqual(([body], [body], [body], []), (spans, strict, continued, marks))
        self.assertEqual([("SPOKEN", body)], regions)

    def test_a_nested_pair_in_a_speech_that_reopens_a_paragraph(self):
        # Shape 3: the 『』 pair stays inside the speech. The strict pairing
        # cannot balance the reopening mark; the continuation reading records
        # it and pairs one speech over both paragraphs. The analysis gives one
        # SPOKEN region per paragraph, as for every continued speech (#2735).
        text = '"If the 『Ashen Order』 shows up, run.\n\n"Do not look back."'
        spans, strict, continued, marks, regions = walk(text)
        self.assertEqual(['If the 『Ashen Order』 shows up, run.\n\n"Do not look back.'], spans)
        self.assertIsNone(strict)
        self.assertEqual(['If the 『Ashen Order』 shows up, run.\n\n"Do not look back.'], continued)
        self.assertEqual([text.index('"Do')], marks)
        self.assertEqual([("SPOKEN", "If the Ashen Order shows up, run."),
                          ("SPOKEN", "Do not look back.")], regions)
        good = [spoken("If the Ashen Order shows up, run."), spoken("Do not look back.")]
        self.assertTrue(tp.validate_segment_for_params(text, good, AUTO)["passed"])
        split = [spoken("If the"), narrator("Ashen Order"), spoken("shows up, run."),
                 spoken("Do not look back.")]
        self.assertFalse(tp.validate_segment_for_params(text, split, AUTO)["passed"])

    def test_corner_brackets_with_a_nested_pair(self):
        # Shape 4: one speech, then its tag.
        text = "「わかったか？『絶対に』振り返るなよ」と彼は言った。"
        spans, strict, continued, marks, regions = walk(text)
        self.assertEqual(["わかったか？『絶対に』振り返るなよ"], spans)
        self.assertEqual(["わかったか？『絶対に』振り返るなよ"], strict)
        self.assertEqual(strict, continued)
        self.assertEqual([], marks)
        self.assertEqual([("SPOKEN", "わかったか？絶対に振り返るなよ"),
                          ("NARRATOR", "と彼は言った。")], regions)

    def test_a_quotation_and_a_contraction_inside_a_straight_speech(self):
        # Shape 5: the inner single quotes and `You're` stay in one speech.
        text = '"And then Ren told me, \'You\'re on your own,\' right before leaving!"'
        body = "And then Ren told me, 'You're on your own,' right before leaving!"
        spans, strict, continued, marks, regions = walk(text)
        self.assertEqual(([body], [body], [body], []), (spans, strict, continued, marks))
        self.assertEqual([("SPOKEN", body)], regions)

    def test_a_single_quoted_thought_with_a_tag_is_left_to_the_model(self):
        # Shape 6 (owner, 2026-12-11): the gate accepts SPOKEN or NARRATOR for
        # the thought, like a nested quotation in narration (#2861).
        for opener, closer in (("'", "'"), ("‘", "’")):
            thought = f"{opener}Why is it unlocked?{closer}"
            text = f"{thought} he wondered."
            with self.subTest(text=text):
                spans, strict, continued, marks, regions = walk(text)
                self.assertEqual(([], [], [], [], []),
                                 (spans, strict, continued, marks, regions))
                analysis = pq.analyze_outer_quote_regions(text)
                self.assertEqual([(0, len(thought) - 1, None)], analysis["auto_quote_spans"])
                self.assertEqual((None, None), tp.quote_regions_decision("auto", text, analysis))
                for rows in ([spoken("Why is it unlocked?"), narrator("he wondered.")],
                             [narrator(text)],
                             [narrator(thought), narrator("he wondered.")]):
                    self.assertTrue(tp.validate_segment_for_params(text, rows, AUTO)["passed"],
                                    rows)
                for rows in ([spoken(text)],
                             [spoken("Why is it unlocked?"), spoken("he wondered.")],
                             [spoken("Why is it locked?"), narrator("he wondered.")]):
                    self.assertFalse(tp.validate_segment_for_params(text, rows, AUTO)["passed"],
                                     rows)


if __name__ == "__main__":
    unittest.main()
