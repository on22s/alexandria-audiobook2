"""A straight closer can be the first character after a Step 1 cut (#4329)."""
import unittest

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3784_long_single_quotes import read_rows


class CarriedStraightCloserTests(unittest.TestCase):
    def test_an_immediate_closer_leaves_the_sign_narrated_and_the_answer_spoken(self):
        chunk = '" She left. The sign read "Closed". "Yes" was the answer.'
        chunks = ['"Wait,', chunk]
        params = LLMGenParams(segmentation="auto")
        first, analysis = pq.iter_chunk_quote_analyses(chunks)
        self.assertEqual((1, 1, 0), (first["final_depth"], analysis["initial_depth"], analysis["final_depth"]))
        self.assertEqual(0, analysis["outer_quote_closers"][0])
        self.assertFalse(analysis["repairs"])
        self.assertFalse(any("source_label" in row for row in analysis["regions"]))
        rows = read_rows('-She left. The sign read "Closed".', "+Yes", "-was the answer.")
        self.assertEqual(rows, worker.get_settled_marks_regions(chunk, analysis))
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
        for wrong in (read_rows("-She left. The sign read", "+Closed", "-.", "+Yes", "-was the answer."),
                      read_rows("-" + chunk[2:])):
            with self.subTest(wrong=wrong):
                report = worker.validate_segment_for_params(chunk, wrong, params, analysis)
                self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])
        marks = worker.get_step1_quote_resolutions(chunks, params)
        for reply, reason in ((rows, "clean"), (read_rows("-Other words."), "quote_continuation_fallback")):
            with self.subTest(reason=reason):
                labels = []
                saved = worker.segment_chunk_adaptively(get_client(reply), "stub", chunk, params,
                                                        quote_analysis=analysis, resolution_sink=labels)
                self.assertEqual([reason], labels)
                self.assertEqual(rows, saved)
                self.assertTrue(pq.is_completed_prefix_matching(
                    read_rows("+Wait,") + saved, chunks, 2, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=marks, resolutions=[worker.get_missing_resolutions(marks)[0], *labels],
                    segment_chunk_counts=[1, len(saved)]))

    def test_a_closer_needs_no_second_pair_and_cannot_borrow_one_in_the_next_paragraph(self):
        for text in ('" She left.', '" She left.\n\n" Bonjour " she said.', '" She left. " Goodbye " she said.',
                     '"', '＂ She left.'):
            with self.subTest(text=text):
                _, analysis = pq.iter_chunk_quote_analyses([text[0] + "Wait,", text])
                self.assertEqual([0], analysis.get("outer_quote_closers", [])[:1])
                self.assertFalse(analysis["repairs"])
                if len(text) > 1:
                    self.assertEqual(read_rows("-She left.")[0], analysis["regions"][0])

    def test_the_next_opener_can_start_a_turn_that_ends_in_another_chunk(self):
        _, middle, last = pq.iter_chunk_quote_analyses(['"Wait,', '" She left. "Goodbye,', 'my friend."'])
        self.assertEqual(read_rows("-She left.", "+Goodbye,"), middle["regions"])
        self.assertEqual(read_rows("+my friend."), last["regions"])

    def test_a_repeated_opener_keeps_the_turn_with_or_without_inner_spaces(self):
        for mark, gap in (('"', ''), ('"', ' '), ('"', '\u202f'), ('＂', '\u3000')):
            body = "Bonjour" if gap else "And then she left."
            quote = mark + gap + body + gap + mark
            for chunks in ([mark + "Wait,", quote + " she said."], [mark + "Wait,\n\n" + quote + " she said."]):
                with self.subTest(chunks=chunks):
                    analysis = list(pq.iter_chunk_quote_analyses(chunks))[-1]
                    self.assertFalse(analysis["repairs"])
                    self.assertEqual(chunks[-1].rindex(mark), analysis["outer_quote_closers"][0])
                    self.assertEqual(read_rows("+" + body, "-she said."), analysis["regions"][-2:])

    def test_a_spaced_closer_can_touch_a_tag_or_precede_a_measurement(self):
        for text, speech, rest in (('" Bonjour " The board was 6" wide.', "Bonjour", 'The board was 6" wide.'),
                                   ('" 你好 "她说。', "你好", "她说。")):
            with self.subTest(text=text):
                _, analysis = pq.iter_chunk_quote_analyses(['"Wait,', text])
                self.assertEqual(read_rows("+" + speech, "-" + rest), analysis["regions"])
                self.assertFalse(analysis["repairs"])

    def test_explicit_labels_can_introduce_a_pause_and_colonless_labels_can_introduce_words(self):
        for text, speech in (('MIRA: "..."', "..."), ('MIRA： "!"', "!"), ("MIRA「…」", "…"),
                             ("MIRA『…』", "…"), ('MIRA "7!"', "7!"), ('MIRA "...Yes!"', "...Yes!")):
            with self.subTest(text=text):
                self.assertEqual([{"type": "SPOKEN", "text": speech, "source_label": "MIRA"}],
                                 pq.analyze_outer_quote_regions(text)["regions"])
