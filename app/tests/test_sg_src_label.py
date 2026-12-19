"""Regression tests for #3367, #3482, #3483, #3417, and #3466 in pass_quality."""

import unittest

import pass_quality as pq
import three_pass_generate as tp


def _seg(text, role="NARRATOR", **extra):
    return {"type": role, "text": text, **extra}


class SourceLabelGateTests3367(unittest.TestCase):
    """#3367: Live gate, exact recovery, and counted recovery must refuse invented/mismatched source_label."""

    def test_invented_source_label_beside_pause_refused_in_live_and_both_recoveries(self):
        chunk = "‘\u2009！…\u2009’\n\n(The surveyor sighed.) “Hold, hold!” she called from the quay."
        bad_rows = [
            _seg("！…", "SPOKEN"),
            _seg("(The surveyor sighed.)"),
            _seg("Hold, hold!", "SPOKEN", source_label="Rin"),
            _seg("she called from the quay."),
        ]
        good_rows = [
            _seg("！…", "SPOKEN"),
            _seg("(The surveyor sighed.)"),
            _seg("Hold, hold!", "SPOKEN"),
            _seg("she called from the quay."),
        ]
        for auto in (True, False):
            for model_system in (True, False):
                with self.subTest(auto=auto, model_system=model_system):
                    qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=auto)
                    bad = pq.validate_segment_quality(
                        chunk, bad_rows, qa, auto_quote_roles=auto, model_system=model_system
                    )
                    self.assertFalse(bad["passed"], bad["findings"])
                    self.assertIn("quote_region_misclassified", [f["code"] for f in bad["findings"]])
                    self.assertFalse(
                        pq._matches_exact_completed_prefix(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system
                        )
                    )
                    self.assertFalse(
                        pq._matches_accepted_completed_prefix(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system
                        )
                    )
                    good = pq.validate_segment_quality(
                        chunk, good_rows, qa, auto_quote_roles=auto, model_system=model_system
                    )
                    self.assertTrue(good["passed"], good["findings"])

    def test_invented_source_label_on_ordinary_chunk_refused_in_all_paths(self):
        chunk = "She looked up. “Move now!”"
        bad_rows = [
            _seg("She looked up."),
            _seg("Move now!", "SPOKEN", source_label="Rin"),
        ]
        for auto in (True, False):
            for model_system in (True, False):
                with self.subTest(auto=auto, model_system=model_system):
                    qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=auto)
                    report = pq.validate_segment_quality(
                        chunk, bad_rows, qa, auto_quote_roles=auto, model_system=model_system
                    )
                    self.assertFalse(report["passed"], report["findings"])
                    self.assertFalse(
                        pq._matches_exact_completed_prefix(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system
                        )
                    )
                    self.assertFalse(
                        pq._matches_accepted_completed_prefix(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system
                        )
                    )

    def test_invented_source_label_on_narration_only_chunk_refused(self):
        chunk = "The rain fell steadily on the quay."
        bad_rows = [_seg(chunk, "NARRATOR", source_label="Rin")]
        for auto in (True, False):
            with self.subTest(auto=auto):
                qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=auto)
                self.assertFalse(
                    pq.validate_segment_quality(chunk, bad_rows, qa, auto_quote_roles=auto)["passed"]
                )
                self.assertFalse(
                    pq._matches_exact_completed_prefix(bad_rows, [chunk], 1, auto_quote_roles=auto)
                )
                self.assertFalse(
                    pq._matches_accepted_completed_prefix(bad_rows, [chunk], 1, auto_quote_roles=auto)
                )

    def test_genuine_source_backed_label_passes_and_non_string_or_wrong_label_refused(self):
        chunk = "Nia: “Turn it now!”\n\nShe stepped back."
        qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        for valid_label in ("Nia", "NIA", "Nia:"):
            rows = [_seg("Turn it now!", "SPOKEN", source_label=valid_label), _seg("She stepped back.")]
            with self.subTest(valid_label=valid_label):
                report = pq.validate_segment_quality(chunk, rows, qa, auto_quote_roles=False)
                self.assertTrue(report["passed"], report["findings"])
                self.assertEqual(
                    "NIA", tp.get_deterministic_named_entry(rows[0])["speaker"]
                )
        for bad_label in ("Rin", "Bea", True, 42):
            rows = [_seg("Turn it now!", "SPOKEN", source_label=bad_label), _seg("She stepped back.")]
            with self.subTest(bad_label=bad_label):
                report = pq.validate_segment_quality(chunk, rows, qa, auto_quote_roles=False)
                self.assertFalse(report["passed"], report["findings"])
                self.assertFalse(
                    pq._matches_exact_completed_prefix(rows, [chunk], 1, auto_quote_roles=False)
                )
                self.assertFalse(
                    pq._matches_accepted_completed_prefix(rows, [chunk], 1, auto_quote_roles=False)
                )

    def test_multi_turn_labeled_and_unlabeled_turns_refuse_invented_or_swapped_labels(self):
        # One labeled turn + one unlabeled turn: invented label on unlabeled turn must fail.
        mixed = "Nia: “Open the gate!”\n\n“Right away!” she called."
        qa_mixed = pq.analyze_outer_quote_regions(mixed, auto_quote_roles=False)
        good_mixed = [
            _seg("Open the gate!", "SPOKEN", source_label="Nia"),
            _seg("Right away!", "SPOKEN"),
            _seg("she called."),
        ]
        self.assertTrue(pq.validate_segment_quality(mixed, good_mixed, qa_mixed, auto_quote_roles=False)["passed"])
        invented_on_second = [
            _seg("Open the gate!", "SPOKEN", source_label="Nia"),
            _seg("Right away!", "SPOKEN", source_label="Rin"),
            _seg("she called."),
        ]
        self.assertFalse(
            pq.validate_segment_quality(mixed, invented_on_second, qa_mixed, auto_quote_roles=False)["passed"]
        )
        moved_label = [
            _seg("Open the gate!", "SPOKEN"),
            _seg("Right away!", "SPOKEN", source_label="Nia"),
            _seg("she called."),
        ]
        self.assertFalse(
            pq.validate_segment_quality(mixed, moved_label, qa_mixed, auto_quote_roles=False)["passed"]
        )

        # Two labeled turns: swapped labels must fail.
        both = "Nia: “Open the gate!”\n\nTala: “Lock the latch!”"
        qa_both = pq.analyze_outer_quote_regions(both, auto_quote_roles=False)
        good_both = [
            _seg("Open the gate!", "SPOKEN", source_label="Nia"),
            _seg("Lock the latch!", "SPOKEN", source_label="Tala"),
        ]
        self.assertTrue(pq.validate_segment_quality(both, good_both, qa_both, auto_quote_roles=False)["passed"])
        swapped_both = [
            _seg("Open the gate!", "SPOKEN", source_label="Tala"),
            _seg("Lock the latch!", "SPOKEN", source_label="Nia"),
        ]
        self.assertFalse(
            pq.validate_segment_quality(both, swapped_both, qa_both, auto_quote_roles=False)["passed"]
        )
        self.assertFalse(
            pq._matches_exact_completed_prefix(swapped_both, [both], 1, auto_quote_roles=False)
        )
        self.assertFalse(
            pq._matches_accepted_completed_prefix(swapped_both, [both], 1, auto_quote_roles=False)
        )

    def test_split_system_continuation_keeps_backed_label_but_refuses_mismatched_continuation(self):
        source = "Bob nodded.\n\nQuest 「go— ''em'. now, acquired.」"
        qa = pq.analyze_outer_quote_regions(source, auto_quote_roles=False)
        good = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now, acquired.", "SYSTEM", source_label="Quest"),
        ]
        self.assertTrue(
            pq.validate_segment_quality(source, good, qa, auto_quote_roles=False, model_system=True)["passed"]
        )
        bad_cont = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now, acquired.", "SYSTEM", source_label="Rin"),
        ]
        self.assertFalse(
            pq.validate_segment_quality(source, bad_cont, qa, auto_quote_roles=False, model_system=True)["passed"]
        )
        # An intervening unlabeled row resets active_region, so a later re-labeled row is refused.
        gap = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'.", "SYSTEM"),
            _seg("now, acquired.", "SYSTEM", source_label="Quest"),
        ]
        self.assertFalse(
            pq.validate_segment_quality(source, gap, qa, auto_quote_roles=False, model_system=True)["passed"]
        )
        self.assertEqual(3, pq._get_source_label_mismatch(gap, qa["regions"], model_system=True)[0])

    def test_pause_mismatch_directly_refuses_invented_label_without_cut(self):
        chunk = "‘\u2009！…\u2009’\n\n(The surveyor sighed.) “Hold, hold!” she called from the quay."
        qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=True)
        bad_rows = [
            _seg("！…", "SPOKEN"),
            _seg("(The surveyor sighed.)"),
            _seg("Hold, hold!", "SPOKEN", source_label="Rin"),
            _seg("she called from the quay."),
        ]
        self.assertEqual(
            2,
            pq._get_pause_mismatch(chunk, bad_rows, qa.get("auto_quote_pauses") or [(0, 6, "SPOKEN")], True, qa["regions"]),
        )


class QuoteGateLetterLeadsTests3482(unittest.TestCase):
    """#3482: Quoted letters after reading/writing leads accept both SPOKEN and NARRATOR in both modes."""

    def test_reading_and_writing_leads_accept_both_roles_in_auto_and_non_auto(self):
        leads = (
            "The note read:",
            "The letter read:",
            "The ancient scroll read:",
            "Mr. Hale's letter read:",
            "He opened the letter and read:",
            "He read:",
        )
        for lead in leads:
            for opener, closer in (('"', '"'), ("“", "”")):
                for para_count in (1, 2, 3, 4, 5):
                    paras = [f"Paragraph {i} of the letter." for i in range(1, para_count + 1)]
                    quoted = (
                        f"{opener}{paras[0]}{closer}"
                        if para_count == 1
                        else "\n\n".join(f"{opener}{p}" for p in paras[:-1]) + f"\n\n{opener}{paras[-1]}{closer}"
                    )
                    text = f"{lead}\n\n{quoted}"
                    spoken_many = [_seg(lead)] + [_seg(p, "SPOKEN") for p in paras]
                    narr_many = [_seg(lead)] + [_seg(p, "NARRATOR") for p in paras]
                    narr_one = [_seg(text)]
                    for auto in (True, False):
                        with self.subTest(lead=lead, opener=opener, para_count=para_count, auto=auto):
                            qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=auto)
                            for label, entries in (
                                ("spoken_many", spoken_many),
                                ("narr_many", narr_many),
                                ("narr_one", narr_one),
                            ):
                                report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=auto)
                                self.assertTrue(report["passed"], f"{label}: {report['findings']}")
        # Inline colon (no blank line before opener) with multi-paragraph letter also accepts both roles in Auto.
        inline_multi = 'The note read: "First paragraph.\n\n"Second paragraph."'
        qa_inline = pq.analyze_outer_quote_regions(inline_multi, auto_quote_roles=True)
        self.assertTrue(
            pq.validate_segment_quality(
                inline_multi,
                [_seg("The note read:"), _seg("First paragraph.", "SPOKEN"), _seg("Second paragraph.", "SPOKEN")],
                qa_inline,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertTrue(
            pq.validate_segment_quality(inline_multi, [_seg(inline_multi)], qa_inline, auto_quote_roles=True)["passed"]
        )

    def test_speech_leads_stay_spoken_only_and_unquoted_lead_cannot_be_spoken(self):
        for lead in ("He said:", "She shouted:", "Holding up the letter, he said to them all:"):
            for opener, closer in (('"', '"'), ("“", "”")):
                text = f"{lead}\n\n{opener}First line.\n\n{opener}Second line.{closer}"
                for auto in (True, False):
                    with self.subTest(lead=lead, opener=opener, auto=auto):
                        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=auto)
                        spoken = [_seg(lead), _seg("First line.", "SPOKEN"), _seg("Second line.", "SPOKEN")]
                        narr = [_seg(lead), _seg("First line.", "NARRATOR"), _seg("Second line.", "NARRATOR")]
                        self.assertTrue(
                            pq.validate_segment_quality(text, spoken, qa, auto_quote_roles=auto)["passed"]
                        )
                        self.assertFalse(
                            pq.validate_segment_quality(text, narr, qa, auto_quote_roles=auto)["passed"]
                        )
        # In non-Auto mode, an unquoted reading lead itself still cannot be marked SPOKEN,
        # and a following speech quote outside the letter still cannot be swallowed into NARRATOR.
        mixed = 'The note read:\n\n"First line.\n\n"Second line." "Run!" she said.'
        qa = pq.analyze_outer_quote_regions(mixed, auto_quote_roles=False)
        bad_lead = [
            _seg("The note read:", "SPOKEN"),
            _seg("First line.", "SPOKEN"),
            _seg("Second line.", "SPOKEN"),
            _seg("Run!", "SPOKEN"),
            _seg("she said."),
        ]
        self.assertFalse(pq.validate_segment_quality(mixed, bad_lead, qa, auto_quote_roles=False)["passed"])
        swallow_speech = [_seg(mixed)]
        self.assertFalse(pq.validate_segment_quality(mixed, swallow_speech, qa, auto_quote_roles=False)["passed"])
        swallow_speech_unquoted = [_seg("The note read:\n\nFirst line.\n\nSecond line. Run! she said.")]
        self.assertFalse(
            pq.validate_segment_quality(mixed, swallow_speech_unquoted, qa, auto_quote_roles=False)["passed"]
        )


class QuoteGateWrittenMimicryTests3483(unittest.TestCase):
    """#3483: Written objects repeating words/phrases stay NARRATOR; people mimicking still accept SPOKEN."""

    def test_written_objects_repeating_words_keep_narrator_and_refuse_spoken(self):
        cases = (
            ("Posters repeated the phrase", "Buy Now", "on every wall."),
            ("Signs repeated the words", "Keep Out", "along the fence."),
            ("Posters repeated the phrase", "Buy Now!", "on every wall."),
            ("Signs repeated the words", "Keep Out!", "along the fence."),
            ("Banners echoed the word", "Victory!", "in red letters."),
            ("Headlines repeated the phrase", "Crisis!", "all week."),
            ("Placards repeated the words", "No Entry", "by the gate."),
            ("Notices repeated the phrase", "Closed", "on every door."),
            ("Billboards repeated the words", "Sale Today", "along the highway."),
            ("The red poster repeated the phrase", "Buy Now", "on every wall."),
            ("The wooden sign repeated the words", "Keep Out", "along the fence."),
        )
        for lead, quoted, tail in cases:
            for opener, closer in (('"', '"'), ("“", "”")):
                text = f"{lead} {opener}{quoted}{closer} {tail}"
                with self.subTest(text=text):
                    qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                    self.assertTrue(
                        pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                    )
                    self.assertFalse(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(quoted, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                        )["passed"]
                    )

    def test_person_mimicking_speech_still_accepts_spoken(self):
        for lead, quoted, tail in (
            ("She repeated the phrase", "Buy Now", "in a mocking tone."),
            ("He repeated the words", "Keep Out", "twice."),
            ("Marianne repeated the phrase", "Buy Now!", "in a sharp tone."),
            ("Anne echoed the words", "Never again!", "under her breath."),
        ):
            for opener, closer in (('"', '"'), ("“", "”")):
                text = f"{lead} {opener}{quoted}{closer} {tail}"
                with self.subTest(text=text):
                    qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                    self.assertTrue(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(quoted, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                        )["passed"]
                    )


class CombiningMarkTagEvidenceTests3417(unittest.TestCase):
    """#3417: get_attribution_tag_evidence matches names containing Unicode combining marks."""

    def test_combining_mark_names_in_direct_tags(self):
        cases = (
            ("ИВАН", "ИВАН"),
            ("ИВА\u0301Н", "ИВА\u0301Н"),
            ("ΘΕΟΔΩΡΟΣ\u0301", "ΘΕΟΔΩΡΟΣ\u0301"),
            ("Jose\u0301", "Jose\u0301"),
            ("José", "Jose\u0301"),
            ("Jose\u0301", "José"),
        )
        for known, tag in cases:
            with self.subTest(known=known, tag=tag):
                evidence = pq.get_attribution_tag_evidence(
                    [_seg("Yes,", "SPOKEN")],
                    f"“Yes,” said {tag}.",
                    {known},
                    {},
                )
                self.assertEqual({0: known}, evidence)


class KoreanAttestationSuffixTests3466(unittest.TestCase):
    """#3466: Pass 2 get_name_attestation_verdict recognizes Korean copula 인 and honorific 님 forms."""

    def test_korean_in_and_nim_forms_count_as_attestation(self):
        # Issue #3466 repro: two occurrences -> unverifiable (never unattested); three -> attested.
        self.assertEqual(
            pq.NAME_ATTESTATION_UNVERIFIABLE,
            pq.get_name_attestation_verdict("여학생", "여학생인 ... 여학생님이신", 1),
        )
        self.assertEqual(
            pq.NAME_ATTESTATION_ATTESTED,
            pq.get_name_attestation_verdict("여학생", "여학생인 ... 여학생님이신 ... 여학생님은", 1),
        )
        for form in (
            "여학생인",
            "여학생님",
            "여학생님이신",
            "여학생님이시다",
            "여학생님은",
            "여학생님이",
            "여학생님을",
            "여학생님의",
            "여학생님께",
            "여학생님께서",
            "여학생님도",
            "여학생님만",
            "여학생님과",
            "여학생님하고",
        ):
            with self.subTest(form=form):
                self.assertEqual(
                    pq.NAME_ATTESTATION_ATTESTED,
                    pq.get_name_attestation_verdict("여학생", f"{form} {form} {form}", 1),
                )

    def test_name_inside_longer_unrelated_hangul_word_stays_unattested(self):
        for unrelated in ("여학생인물", "여학생회장", "여학생인척", "여학생기숙사"):
            with self.subTest(unrelated=unrelated):
                self.assertEqual(
                    pq.NAME_ATTESTATION_UNATTESTED,
                    pq.get_name_attestation_verdict("여학생", f"{unrelated} {unrelated} {unrelated}", 1),
                )


if __name__ == "__main__":
    unittest.main()
