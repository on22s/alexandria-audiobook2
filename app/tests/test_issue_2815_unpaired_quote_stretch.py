"""#2815: the mirror typo, and the quote stretch Auto cannot pair.

A paragraph that opens with `”` where `“` belongs (`is_paragraph_initial_opener`)
is read as an opener by both walkers and by the Pass 1 repair split. Only
when that reading fails too, and neither Auto pairing balances, is the
stretch the pairings cannot pair left to the model: a row inside it is
exempt by position, and every row outside it keeps full region validation.
The spaced closer of #2816 and the dash and nested closers of #2817 reach the
model this way. Synthetic text only (Rule 27).
"""
import contextlib
import io
import json
import unittest
from types import SimpleNamespace

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams
import sylphiette_segment_step


PLAN = "parse_agreement_quote_roles_bounded_splits"
# The issue's repro: `”That` should have been `“That`.
MIRROR = "“They differ,” she said.\n\n”That you think they cannot be compared.”\n\n“To be sure,” he said."
MIRROR_TRUTH = [("SPOKEN", "They differ,"), ("NARRATOR", "she said."),
                ("SPOKEN", "That you think they cannot be compared."),
                ("SPOKEN", "To be sure,"), ("NARRATOR", "he said.")]
# Closers printed as openers that #2807 does not read (#2816, #2817). Each
# leaves a stretch neither pairing can pair, then a closed speech.
STRETCH = {
    "2816 spaced": ("She sang “Fall down, fall down . . . “", "Fall down, fall down . . ."),
    "2817 dash": ("She called “Wait—“", "Wait—"),
    "2817 nested": ("She said “He told me ‘Run.’“", "He told me ‘Run.’"),
}
AFTER = "\n\nThe lights went down.\n\n“We close at ten,” Mara said."


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


def auto_params():
    params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
    params.auto_quote_roles = tp.get_auto_quote_policy(PLAN)
    return params


def analyze(text):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=tp.get_segment_auto_quote_policy(auto_params()))


def validate(text, rows):
    return tp.validate_segment_for_params(text, _rows(*rows), auto_params(), quote_analysis=analyze(text))


def codes(report):
    return [(finding["code"], finding.get("entry_number")) for finding in report["findings"]]


def _stretch_source(label):
    head, _speech = STRETCH[label]
    return head + AFTER


def _stretch_truth(label):
    head, speech = STRETCH[label]
    lead = head[:head.index("“")].strip()
    return [("NARRATOR", lead), ("SPOKEN", speech), ("NARRATOR", "The lights went down."),
            ("SPOKEN", "We close at ten,"), ("NARRATOR", "Mara said.")]


def _stub_client(rows):
    answer = json.dumps(_rows(*rows), ensure_ascii=False)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=answer), finish_reason="stop")], usage=None))))


class MirrorOpenerTests(unittest.TestCase):
    """The mirror of #2807: a `”` that opens a paragraph opens the speech."""

    def test_the_issue_repro_pairs_and_certifies_the_truthful_reading(self):
        analysis = analyze(MIRROR)
        self.assertNotIn("auto_quote_unverified", analysis)
        self.assertEqual([], analysis["repairs"])
        self.assertEqual(_rows(*MIRROR_TRUTH), analysis["regions"])
        self.assertTrue(validate(MIRROR, MIRROR_TRUTH)["passed"])

    def test_a_reply_that_narrates_the_mirrored_speech_is_rejected(self):
        rows = [MIRROR_TRUTH[0], MIRROR_TRUTH[1],
                ("NARRATOR", "”That you think they cannot be compared.”"), *MIRROR_TRUTH[3:]]
        self.assertEqual([("mixed_quote_region", 3)], codes(validate(MIRROR, rows)))

    def test_only_that_shape_reads_as_an_opener(self):
        mirror = MIRROR.index("\n\n”") + 2
        for text, index, expected in (
                (MIRROR, mirror, True),
                # Indentation before the mark is still the paragraph start.
                ("Tom left.\n\n  ”Hi,” she said.", 13, True),
                # The start of the text may be a chunk cut: nothing is known before it.
                ("”Hi,” she said.", 0, False),
                # Mid-paragraph, the mark closes a speech whose opener was lost.
                ("Tom left. ”Hi,” she said.", 10, False),
                (MIRROR, MIRROR.index("”"), False),
                # Only a closing-shaped mark is read.
                (MIRROR, MIRROR.index("“", 1), False),
                # No later `”` in the paragraph can close it.
                ("Tom left.\n\n”Hi, she said.\n\n“Ok,” he said.", 11, False),
                # The next curly mark is an opener.
                ("Tom left.\n\n”Hi “there.”", 11, False)):
            with self.subTest(text=text, index=index):
                self.assertIs(expected, pq.is_paragraph_initial_opener(text, index))

    def test_an_inch_mark_is_skipped_on_the_way_to_the_closer(self):
        text = "Tom left.\n\n”It was 8” long, she said.”\n\n“Ok,” he said."
        self.assertTrue(pq.is_paragraph_initial_opener(text, text.index("”")))
        self.assertEqual(("SPOKEN", "It was 8” long, she said."),
                         tuple(analyze(text)["regions"][1].values()))

    def test_both_pairings_read_the_mark_as_an_opener(self):
        self.assertEqual([(0, 13), (26, 66), (69, 81)],
                         pq._paired_quote_intervals(MIRROR, 0, len(MIRROR)))
        self.assertEqual([(0, 13), (26, 66), (69, 81)],
                         pq._paired_quote_intervals(MIRROR, 0, len(MIRROR), []))

    def test_the_repair_splits_a_narrator_row_at_the_mark(self):
        """The Pass 1 repair split reads the mark as the walkers do (Rule 15)."""
        reply = [MIRROR_TRUTH[0], ("NARRATOR", "she said.\n\n”That you think they cannot be compared.”"),
                 *MIRROR_TRUTH[3:]]
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk(_stub_client(reply), "stub", MIRROR, auto_params(), max_retries=0,
                                    quote_analysis=analyze(MIRROR))
        self.assertEqual(_rows(*MIRROR_TRUTH), [{"type": row["type"], "text": row["text"]} for row in rows])

    def test_the_repair_helper_takes_the_mirror_predicate(self):
        row = "”That you think so.”"
        chunk = f"She said.\n\n{row}\n\nEnd."
        self.assertTrue(sylphiette_segment_step._is_row_mark_paragraph_final_closer(chunk, row, 0, pq.is_paragraph_initial_opener))
        self.assertFalse(sylphiette_segment_step._is_row_mark_paragraph_final_closer(chunk, row, 0))
        # A copy that is not at a paragraph start fails the predicate.
        chunk = f"She said.\n\n{row}\n\nShe said {row}"
        self.assertFalse(sylphiette_segment_step._is_row_mark_paragraph_final_closer(chunk, row, 0, pq.is_paragraph_initial_opener))


class UnpairedStretchTests(unittest.TestCase):
    """When the typo readings fail, Auto leaves the unpairable stretch to the model."""

    def test_the_stretch_is_left_to_the_model(self):
        for label in STRETCH:
            source = _stretch_source(label)
            with self.subTest(source=label):
                # Base refused the truthful reply: quote_region_misclassified.
                self.assertEqual([], codes(validate(source, _stretch_truth(label))))
                analysis = analyze(source)
                self.assertTrue(analysis["auto_quote_unverified"])
                ranges = analysis.get("auto_quote_unpaired_ranges")
                self.assertTrue(ranges)
                # The stretch ends before the closed speech, which stays checked.
                self.assertLessEqual(max(end for _begin, end in ranges), source.index("“We close"))

    def test_rows_outside_the_stretch_keep_full_validation(self):
        for label in STRETCH:
            source = _stretch_source(label)
            truth = _stretch_truth(label)
            with self.subTest(source=label, reply="later speech narrated"):
                rows = [*truth[:2], ("NARRATOR", "The lights went down. “We close at ten,” Mara said.")]
                self.assertEqual([("mixed_quote_region", 3)], codes(validate(source, rows)))
            with self.subTest(source=label, reply="everything narrated"):
                self.assertEqual([("mixed_quote_region", 1)], codes(validate(source, [("NARRATOR", source)])))

    def test_no_stretch_when_a_pairing_balances(self):
        for text in (MIRROR, "“We walked.\n\n“Then we ran,” Tom said.", "“Hi,” Tom said. “Bye.”"):
            with self.subTest(text=text):
                self.assertNotIn("auto_quote_unpaired_ranges", analyze(text))
                self.assertEqual([], pq._get_unpaired_quote_stretches(text))

    def test_the_walk_records_each_stretch_and_keeps_the_pairs_after_it(self):
        for text, stretches, pairs in (
                # A closer with nothing open: from its paragraph start through it.
                ("Tom left. Bye.” She waved.\n\n“Hi,” he said.", ["Tom left. Bye.”"], [(28, 32)]),
                # An opener that never closes stops before the next opener.
                ("She said “Go\n\nand “Hi,” he said.", ["“Go\n\nand "], [(18, 22)]),
                ("“A” and “B and “C” end.", ["“B and "], [(0, 2), (15, 17)])):
            with self.subTest(text=text):
                sink = []
                self.assertIsNone(pq._paired_quote_intervals(text, 0, len(text)))
                self.assertEqual(pairs, pq._paired_quote_intervals(text, 0, len(text), unpaired=sink))
                self.assertEqual(stretches, [text[begin:end] for begin, end in sink])

    def test_a_closer_after_a_number_cannot_exempt_the_speech_or_its_tag(self):
        for source in ('"I am 12" he said.', '„Ich bin 12" sagte er.',
                       '"We leave at 5" she said. The shelf was 15" deep.'):
            with self.subTest(source=source):
                analysis = analyze(source)
                self.assertNotIn("auto_quote_unpaired_ranges", analysis)
                rows = analysis["regions"]
                self.assertEqual(["SPOKEN", "NARRATOR"], [row["type"] for row in rows])
                inverted = [dict(rows[0], type="NARRATOR"), dict(rows[1], type="SPOKEN")]
                for supplied in (analysis, None):
                    self.assertTrue(pq.validate_segment_quality(source, rows, quote_analysis=supplied)["passed"])
                    report = pq.validate_segment_quality(source, inverted, quote_analysis=supplied)
                    self.assertEqual([("quote_region_misclassified", 1), ("quote_region_misclassified", 2)],
                                     codes(report))

    def test_a_number_closer_inside_a_nested_quote_keeps_the_outer_stretch(self):
        # Only a closer at the outer level can be a number's inch mark.
        text = "“It is \"5\" now.\n\n“Fine.”"
        self.assertEqual([(0, 7)], analyze(text).get("auto_quote_unpaired_ranges"))

    def test_the_stretch_needs_the_whole_chunk(self):
        # A chunk that starts or ends inside a speech is not paired here.
        source = _stretch_source("2817 dash")
        self.assertNotIn("auto_quote_unpaired_ranges",
                         pq.analyze_outer_quote_regions(source, initial_depth=1, auto_quote_roles=tp.get_segment_auto_quote_policy(auto_params())))


if __name__ == "__main__":
    unittest.main()
