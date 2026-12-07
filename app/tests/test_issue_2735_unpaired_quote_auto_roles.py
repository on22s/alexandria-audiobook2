"""#2735: Auto quote roles accept multi-paragraph speech and never certify unverified chunks."""
import unittest

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams


TAIL = 'He was known as “the Butcher” in the north. “Run,” Mara said.'
REPRO_LONG = '“We walked for days.\n\n“Then we stopped,” Tom said.\n\n' + TAIL
WRONG_WAY_REPAIRED = 'He said “wait,” and then “stop.“\n\n' + TAIL
WRONG_WAY_ZERO_REPAIRS = 'He said “stop.“ and “Run,” Mara said.'


class UnpairedQuoteAutoRolesTests(unittest.TestCase):
    def test_issue_2735_repro_short_and_long_never_certified_by_old_rule(self):
        policy = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)
        params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
        for label, text in (("short", TAIL), ("long_multi_paragraph", REPRO_LONG)):
            with self.subTest(case=label):
                analysis = tp.analyze_outer_quote_regions(text, auto_quote_roles=policy)
                self.assertFalse(analysis.get("auto_quote_unverified"))
                spans = analysis.get("auto_quote_spans") or []
                roles = [(text[s + 1:e], role) for s, e, role in spans]
                self.assertIn(("the Butcher", "NARRATOR"), roles)
                self.assertIn(("Run,", "SPOKEN"), roles)
                self.assertEqual(
                    (None, None),
                    tp.quote_regions_decision("auto", text, analysis, auto_quote_roles=policy),
                )
                # Literal regions put "the Butcher" in SPOKEN and must fail validation.
                self.assertFalse(
                    tp.validate_segment_for_params(text, analysis["regions"], params, analysis)["passed"]
                )

        # Truthful model output for the long multi-paragraph repro passes in both
        # 2-row (per-paragraph) and 1-row spoken splits.
        analysis = tp.analyze_outer_quote_regions(REPRO_LONG, auto_quote_roles=policy)
        two_row_truth = [
            {"type": "SPOKEN", "text": "We walked for days."},
            {"type": "SPOKEN", "text": "Then we stopped,"},
            {"type": "NARRATOR", "text": "Tom said.\n\nHe was known as “the Butcher” in the north."},
            {"type": "SPOKEN", "text": "Run,"},
            {"type": "NARRATOR", "text": "Mara said."},
        ]
        one_row_truth = [
            {"type": "SPOKEN", "text": "We walked for days.\n\nThen we stopped,"},
            {"type": "NARRATOR", "text": "Tom said.\n\nHe was known as “the Butcher” in the north."},
            {"type": "SPOKEN", "text": "Run,"},
            {"type": "NARRATOR", "text": "Mara said."},
        ]
        for truth in (two_row_truth, one_row_truth):
            self.assertTrue(
                tp.validate_segment_for_params(REPRO_LONG, truth, params, analysis)["passed"]
            )

    def test_multi_paragraph_convention_gets_correct_spans_in_2_and_3_paragraph_forms(self):
        styles = (
            ("curly", "“", "”"),
            ("straight", '"', '"'),
            ("guillemet", "«", "»"),
            ("corner", "「", "」"),
            ("german", "„", "“"),
            ("polish", "„", "”"),
        )
        for name, o, c in styles:
            two_para = f"{o}First paragraph.\n\n{o}Second paragraph,{c} Tom said."
            three_para = f"{o}First paragraph.\n\n{o}Second paragraph.\n\n  {o}Third paragraph,{c} Tom said."
            for form, speech in (("2-para", two_para), ("3-para", three_para)):
                with self.subTest(style=name, form=form):
                    close_pos = speech.rindex(c)
                    self.assertEqual([(0, close_pos)], pq._paired_quote_intervals(speech, 0, len(speech)))

                    # All-SPOKEN multi-paragraph speech is analyzed and still certifies cleanly.
                    plain_analysis = pq.analyze_outer_quote_regions(speech)
                    self.assertFalse(plain_analysis.get("auto_quote_unverified"))
                    self.assertNotIn("auto_quote_spans", plain_analysis)
                    regions, resolution = tp.quote_regions_decision("auto", speech, plain_analysis)
                    self.assertEqual("quote_presegmented", resolution)
                    self.assertEqual(plain_analysis["regions"], regions)

                    # Followed by a quoted modifier/term, Auto inspects every quote and defers.
                    with_term = speech + "\n\n" + TAIL
                    analysis = pq.analyze_outer_quote_regions(with_term)
                    self.assertFalse(analysis.get("auto_quote_unverified"))
                    spans = analysis.get("auto_quote_spans") or []
                    self.assertEqual((0, close_pos, "SPOKEN"), spans[0])
                    roles = [(with_term[s + 1:e], role) for s, e, role in spans]
                    self.assertIn(("the Butcher", "NARRATOR"), roles)
                    self.assertEqual((None, None), tp.quote_regions_decision("auto", with_term, analysis))

        # Negative cases: single newline, text before opener, and unclosed speech do NOT pair.
        for bad in (
            '“First line.\n“Second line,” Tom said.',
            '“First paragraph.\n\nHe added “Second paragraph,” Tom said.',
            '“First paragraph.\n\n“Second paragraph without closer.',
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(pq._paired_quote_intervals(bad, 0, len(bad)))
                analysis = pq.analyze_outer_quote_regions(bad)
                self.assertEqual((None, None), tp.quote_regions_decision("auto", bad, analysis))

    def test_wrong_way_closer_and_crossing_boundaries_defer_to_model(self):
        cases = (
            ("repaired_wrong_way", WRONG_WAY_REPAIRED, False),
            ("zero_repair_wrong_way", WRONG_WAY_ZERO_REPAIRS, False),
            ("wrong_way_plus_double_closer", 'He said “stop.“\n\n“Run,”” Mara said.', False),
            ("wrong_way_open_end_with_prior_quotes", TAIL + '\n\nHe said “wait,” and then “stop.“', True),
            ("wrong_way_open_end_alone", 'He said “stop.“', True),
            ("crossing_single_double", '‘Hello “world’ there” Tom said.', False),
            ("repaired_narrator_only_regions", 'First. “   ” Second. “', False),
        )
        for label, text, allow_open in cases:
            with self.subTest(case=label):
                analysis = pq.analyze_outer_quote_regions(text, allow_open_end=allow_open)
                self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertEqual((None, None), tp.quote_regions_decision("auto", text, analysis))

        # Non-auto modes and auto_quote_roles=False stay unchanged for wrong-way closer.
        analysis = pq.analyze_outer_quote_regions(WRONG_WAY_REPAIRED)
        self.assertEqual(
            (analysis["regions"], "quote_presegmented_repaired"),
            tp.quote_regions_decision("quotes", WRONG_WAY_REPAIRED, analysis),
        )
        self.assertEqual(
            (analysis["regions"], "quote_presegmented_repaired"),
            tp.quote_regions_decision("auto", WRONG_WAY_REPAIRED, analysis, auto_quote_roles=False),
        )
        self.assertEqual(
            (None, None),
            tp.quote_regions_decision("llm", WRONG_WAY_REPAIRED, analysis),
        )

    def test_chunks_with_no_quote_marks_behave_as_on_main(self):
        plain_chunks = (
            "Alice stood by the window. Rain tapped against the shutter.",
            "It wasn't clear who had left first.\n\nThe harbor bells fell silent.",
            "He waited by the door -- and watched the road.",
        )
        for text in plain_chunks:
            with self.subTest(text=text):
                analysis_on = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                analysis_off = pq.analyze_outer_quote_regions(text, auto_quote_roles=False)
                self.assertEqual(analysis_off, analysis_on)
                self.assertNotIn("auto_quote_unverified", analysis_on)
                self.assertNotIn("auto_quote_spans", analysis_on)
                self.assertEqual((None, None), tp.quote_regions_decision("auto", text, analysis_on))
                self.assertEqual(
                    ([{"type": "NARRATOR", "text": text}], "quote_forced"),
                    tp.quote_regions_decision("quotes", text, analysis_on),
                )

        # Strong dash dialogue (no quote marks) keeps exact main certification.
        dash_text = "— Buenos días, señor.\n— Buenos días.\n"
        dash_analysis = pq.analyze_outer_quote_regions(dash_text, auto_quote_roles=True)
        self.assertEqual(
            pq.analyze_outer_quote_regions(dash_text, auto_quote_roles=False),
            dash_analysis,
        )
        self.assertEqual(
            "quote_presegmented",
            tp.quote_regions_decision("auto", dash_text, dash_analysis)[1],
        )

    def test_chunk_size_independence_with_unpaired_mark(self):
        plain_para = '“Walk slowly,” Kara said. “Stay close,” Mara replied. The road was quiet.\n\n'
        term_para = 'He was known as “the Butcher” in the north. “Run,” Mara said.\n\n'
        multi_para = '“We walked for days.\n\n“Then we stopped,” Tom said.\n\n'
        bad_para = 'He said “wait,” and then “stop.“\n\n'

        # Book 1: one unpaired wrong-way closer plus clean quoted-term paragraphs.
        book_unpaired = (plain_para * 20) + term_para + bad_para + (plain_para * 20) + term_para + (plain_para * 10)
        for chunk_size in (3000, 50000):
            records = tp.split_into_chunk_records(book_unpaired, max_size=chunk_size)
            chunks = [rec["text"] for rec in records]
            analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
            if chunk_size == 3000:
                self.assertGreater(len(chunks), 1)
            else:
                self.assertEqual(1, len(chunks))
            for idx, (chunk, analysis) in enumerate(zip(chunks, analyses)):
                regions, resolution = tp.quote_regions_decision("auto", chunk, analysis)
                with self.subTest(chunk_size=chunk_size, chunk=idx):
                    # No chunk holding the unpaired mark or "the Butcher" may be certified.
                    if "“stop.“" in chunk or "the Butcher" in chunk:
                        self.assertIsNone(regions)
                        self.assertIsNone(resolution)
                    # No chunk may ever be certified via repaired fallback in Auto.
                    self.assertNotEqual("quote_presegmented_repaired", resolution)

        # Book 2: multi-paragraph speech + quoted term, no typo.
        book_multi = (plain_para * 20) + multi_para + term_para + (plain_para * 20)
        for chunk_size in (3000, 50000):
            records = tp.split_into_chunk_records(book_multi, max_size=chunk_size)
            chunks = [rec["text"] for rec in records]
            analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
            for idx, (chunk, analysis) in enumerate(zip(chunks, analyses)):
                regions, resolution = tp.quote_regions_decision("auto", chunk, analysis)
                with self.subTest(book="multi", chunk_size=chunk_size, chunk=idx):
                    if "the Butcher" in chunk:
                        spans = analysis.get("auto_quote_spans") or []
                        self.assertIn(
                            ("the Butcher", "NARRATOR"),
                            [(chunk[s + 1:e], r) for s, e, r in spans],
                        )
                        self.assertIsNone(regions)
                        self.assertIsNone(resolution)

    def test_cross_chunk_continuation_distinguishes_pure_monologue_from_extra_quotes(self):
        # Pure monologue continuation still certifies as quote_presegmented_continuation.
        for chunk, init_depth, allow_open in (
            ("Still speaking here.” Then she left.", 1, False),
            ("Still speaking here.", 1, True),
            ("Narrator “Alice speaks across this boundary", 0, True),
        ):
            with self.subTest(chunk=chunk):
                analysis = pq.analyze_outer_quote_regions(
                    chunk, initial_depth=init_depth, allow_open_end=allow_open
                )
                self.assertFalse(analysis.get("auto_quote_unverified"))
                _, resolution = tp.quote_regions_decision("auto", chunk, analysis)
                self.assertEqual("quote_presegmented_continuation", resolution)

        # A carried-depth chunk that also holds complete quotes defers instead of skipping Auto.
        chunk_with_term = 'Still speaking here.” ' + TAIL
        analysis = pq.analyze_outer_quote_regions(chunk_with_term, initial_depth=1)
        self.assertTrue(analysis.get("auto_quote_unverified"))
        self.assertEqual((None, None), tp.quote_regions_decision("auto", chunk_with_term, analysis))


if __name__ == "__main__":
    unittest.main()
