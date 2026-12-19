"""Regression tests for #3367, #3482, #3483, #3417, and #3466 in pass_quality."""

import unittest

from generate_script import LLMGenParams
import pass_quality as pq
import three_pass_generate as tp


def _seg(text, role="NARRATOR", **extra):
    return {"type": role, "text": text, **extra}


def _counted_controls(chunks, counts, *, auto=True, model_system=False):
    params = LLMGenParams(
        segmentation="auto" if auto else "standard",
        quoted_must_be_spoken=True,
        unquoted_must_be_narrator=True,
        model_system=model_system,
    )
    decisions = [d[1] for d in tp.get_step1_quote_decisions(chunks, params)]
    return dict(
        segment_controls=params,
        quote_resolutions=decisions,
        resolutions=[d or "clean" for d in decisions],
        segment_chunk_counts=counts,
    )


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
                    controls = _counted_controls([chunk], [len(bad_rows)], auto=auto, model_system=model_system)
                    valid_rows = good_rows if (auto or model_system) else [
                        _seg("‘\u2009！…\u2009’", "NARRATOR"),
                        _seg("(The surveyor sighed.)"),
                        _seg("Hold, hold!", "SPOKEN"),
                        _seg("she called from the quay."),
                    ]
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
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    self.assertFalse(
                        pq.is_completed_prefix_matching(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    good = pq.validate_segment_quality(
                        chunk, valid_rows, qa, auto_quote_roles=auto, model_system=model_system
                    )
                    self.assertTrue(good["passed"], good["findings"])
                    self.assertTrue(
                        pq._matches_accepted_completed_prefix(
                            valid_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    self.assertTrue(
                        pq.is_completed_prefix_matching(
                            valid_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )

    def test_invented_source_label_on_ordinary_chunk_refused_in_all_paths(self):
        chunk = "She looked up. “Move now!”"
        bad_rows = [
            _seg("She looked up."),
            _seg("Move now!", "SPOKEN", source_label="Rin"),
        ]
        good_rows = [
            _seg("She looked up."),
            _seg("Move now!", "SPOKEN"),
        ]
        for auto in (True, False):
            for model_system in (True, False):
                with self.subTest(auto=auto, model_system=model_system):
                    qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=auto)
                    controls = _counted_controls([chunk], [len(bad_rows)], auto=auto, model_system=model_system)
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
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    self.assertFalse(
                        pq.is_completed_prefix_matching(
                            bad_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    self.assertTrue(
                        pq._matches_accepted_completed_prefix(
                            good_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )
                    self.assertTrue(
                        pq.is_completed_prefix_matching(
                            good_rows, [chunk], 1, auto_quote_roles=auto, model_system=model_system, **controls
                        )
                    )

    def test_invented_source_label_on_narration_only_chunk_refused(self):
        chunk = "The rain fell steadily on the quay."
        bad_rows = [_seg(chunk, "NARRATOR", source_label="Rin")]
        good_rows = [_seg(chunk, "NARRATOR")]
        for auto in (True, False):
            with self.subTest(auto=auto):
                qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=auto)
                controls = _counted_controls([chunk], [1], auto=auto)
                self.assertFalse(
                    pq.validate_segment_quality(chunk, bad_rows, qa, auto_quote_roles=auto)["passed"]
                )
                self.assertFalse(
                    pq._matches_exact_completed_prefix(bad_rows, [chunk], 1, auto_quote_roles=auto)
                )
                self.assertFalse(
                    pq._matches_accepted_completed_prefix(bad_rows, [chunk], 1, auto_quote_roles=auto, **controls)
                )
                self.assertFalse(
                    pq.is_completed_prefix_matching(bad_rows, [chunk], 1, auto_quote_roles=auto, **controls)
                )
                self.assertTrue(
                    pq._matches_accepted_completed_prefix(good_rows, [chunk], 1, auto_quote_roles=auto, **controls)
                )
                self.assertTrue(
                    pq.is_completed_prefix_matching(good_rows, [chunk], 1, auto_quote_roles=auto, **controls)
                )

    def test_genuine_source_backed_label_passes_and_non_string_or_wrong_label_refused(self):
        chunk = "Nia: “Turn it now!”\n\nShe stepped back."
        qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        controls = _counted_controls([chunk], [2], auto=False)
        for valid_label in ("Nia", "NIA", "Nia:"):
            rows = [_seg("Turn it now!", "SPOKEN", source_label=valid_label), _seg("She stepped back.")]
            exact_rows = [_seg("Nia: Turn it now!", "SPOKEN", source_label=valid_label), _seg("She stepped back.")]
            with self.subTest(valid_label=valid_label):
                report = pq.validate_segment_quality(chunk, rows, qa, auto_quote_roles=False)
                self.assertTrue(report["passed"], report["findings"])
                self.assertEqual(
                    "NIA", tp.get_deterministic_named_entry(rows[0])["speaker"]
                )
                self.assertTrue(
                    pq._matches_accepted_completed_prefix(exact_rows, [chunk], 1, auto_quote_roles=False, **controls)
                )
                self.assertTrue(
                    pq.is_completed_prefix_matching(exact_rows, [chunk], 1, auto_quote_roles=False, **controls)
                )
        for bad_label in ("Rin", "Bea", True, 42):
            rows = [_seg("Nia: Turn it now!", "SPOKEN", source_label=bad_label), _seg("She stepped back.")]
            with self.subTest(bad_label=bad_label):
                report = pq.validate_segment_quality(chunk, rows, qa, auto_quote_roles=False)
                self.assertFalse(report["passed"], report["findings"])
                self.assertFalse(
                    pq._matches_exact_completed_prefix(rows, [chunk], 1, auto_quote_roles=False)
                )
                self.assertFalse(
                    pq._matches_accepted_completed_prefix(rows, [chunk], 1, auto_quote_roles=False, **controls)
                )
                self.assertFalse(
                    pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=False, **controls)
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
        controls_both = dict(
            segment_controls=LLMGenParams(
                segmentation="standard", quoted_must_be_spoken=True, unquoted_must_be_narrator=True, model_system=False
            ),
            quote_resolutions=[None],
            resolutions=["clean"],
            segment_chunk_counts=[2],
        )
        good_both = [
            _seg("Open the gate!", "SPOKEN", source_label="Nia"),
            _seg("Lock the latch!", "SPOKEN", source_label="Tala"),
        ]
        self.assertTrue(pq.validate_segment_quality(both, good_both, qa_both, auto_quote_roles=False)["passed"])
        self.assertTrue(
            pq._matches_accepted_completed_prefix(good_both, [both], 1, auto_quote_roles=False, **controls_both)
        )
        self.assertTrue(
            pq.is_completed_prefix_matching(good_both, [both], 1, auto_quote_roles=False, **controls_both)
        )
        swapped_both = [
            _seg("Open the gate!", "SPOKEN", source_label="Tala"),
            _seg("Lock the latch!", "SPOKEN", source_label="Nia"),
        ]
        exact_swapped_both = [
            _seg("Nia: Open the gate!", "SPOKEN", source_label="Tala"),
            _seg("Tala: Lock the latch!", "SPOKEN", source_label="Nia"),
        ]
        self.assertFalse(
            pq.validate_segment_quality(both, swapped_both, qa_both, auto_quote_roles=False)["passed"]
        )
        self.assertFalse(
            pq._matches_exact_completed_prefix(exact_swapped_both, [both], 1, auto_quote_roles=False)
        )
        self.assertFalse(
            pq._matches_accepted_completed_prefix(swapped_both, [both], 1, auto_quote_roles=False, **controls_both)
        )
        self.assertFalse(
            pq.is_completed_prefix_matching(swapped_both, [both], 1, auto_quote_roles=False, **controls_both)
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

    def test_source_label_survivor_boundaries_and_finding_metadata(self):
        # Exact entry_number (1-based), message, and no duplicate quote_region_misclassified finding.
        chunk = "She looked up. “Move now!”"
        bad_rows = [_seg("She looked up."), _seg("Move now!", "SPOKEN", source_label="Rin")]
        qa = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=False)
        report = pq.validate_segment_quality(chunk, bad_rows, qa, auto_quote_roles=False)
        qfindings = [f for f in report["findings"] if f["code"] == "quote_region_misclassified"]
        self.assertEqual(1, len(qfindings))
        self.assertEqual(2, qfindings[0]["entry_number"])
        self.assertEqual(
            "Preserve the source text and order, keeping spoken quotations separate from narration.",
            qfindings[0]["message"],
        )
        # When quote_region_misclassified already exists, do not duplicate it.
        both_bad = [_seg("She looked up.", "SPOKEN"), _seg("Move now!", "SPOKEN", source_label="Rin")]
        report_dup = pq.validate_segment_quality(chunk, both_bad, qa, auto_quote_roles=False)
        self.assertEqual(1, sum(1 for f in report_dup["findings"] if f["code"] == "quote_region_misclassified"))

        # Malformed rows in _get_source_label_mismatch return their index.
        regions = [{"type": "SPOKEN", "text": "Hi!", "source_label": "Nia"}]
        self.assertEqual(1, pq._get_source_label_mismatch([_seg("Hi!", "SPOKEN", source_label="Nia"), "bad"], regions)[0])
        self.assertEqual(
            1,
            pq._get_source_label_mismatch([_seg("Hi!", "SPOKEN", source_label="Nia"), {"type": "SPOKEN", "text": None}], regions)[0],
        )

        # Equivalent deterministic label normalizes to printed label; nonverbal text refuses different spelling.
        mismatch, normalized = pq._get_source_label_mismatch(
            [_seg("Hi!", "SPOKEN", source_label="NIA")], regions
        )
        self.assertIsNone(mismatch)
        self.assertEqual("Nia", normalized[0]["source_label"])
        nonverbal_regions = [{"type": "SPOKEN", "text": "…？", "source_label": "Nia"}]
        self.assertEqual(
            0,
            pq._get_source_label_mismatch([_seg("…？", "SPOKEN", source_label="NIA")], nonverbal_regions)[0],
        )

        # Multiple 0-word labeled pause regions at the same word offset pick by exact text.
        zero_regions = [
            {"type": "SPOKEN", "text": "…？", "source_label": "Nia"},
            {"type": "SPOKEN", "text": "…！", "source_label": "Tala"},
        ]
        self.assertIsNone(
            pq._get_source_label_mismatch(
                [_seg("…！", "SPOKEN", source_label="Tala"), _seg("…？", "SPOKEN", source_label="Nia")],
                zero_regions,
            )[0]
        )

        # Multi-chunk exact recovery with cursor > 0 and end < len(rows) (ordinary checkpoint & range end).
        chunks = ["Rain fell.", "She said “Go!”", "Wind blew."]
        good_multi = [
            _seg("Rain fell."),
            _seg("She said"),
            _seg("Go!", "SPOKEN"),
            _seg("Wind blew."),
        ]
        bad_multi = [
            _seg("Rain fell."),
            _seg("She said"),
            _seg("Go!", "SPOKEN", source_label="Rin"),
            _seg("Wind blew."),
        ]
        self.assertTrue(pq._matches_exact_completed_prefix(good_multi, chunks, 3, auto_quote_roles=False))
        self.assertFalse(pq._matches_exact_completed_prefix(bad_multi, chunks, 3, auto_quote_roles=False))
        # Direct _get_ordinary_checkpoint_end with cursor > 0 and trailing rows (even when row 0 has a label).
        sys_analysis = pq.analyze_outer_quote_regions(chunks[1], auto_quote_roles=False)
        self.assertEqual(3, pq._get_ordinary_checkpoint_end(good_multi, 1, chunks[1], system_analysis=sys_analysis))
        self.assertIsNone(pq._get_ordinary_checkpoint_end(bad_multi, 1, chunks[1], system_analysis=sys_analysis))
        prior_labeled = [_seg("Rain fell.", source_label="Earlier"), *good_multi[1:]]
        self.assertEqual(3, pq._get_ordinary_checkpoint_end(prior_labeled, 1, chunks[1], system_analysis=sys_analysis))
        # Direct _get_ordinary_checkpoint_end with cursor > 0 on a labeled chunk where row 0 has words.
        lbl_chunk = "Nia: “Go!”"
        lbl_rows = [_seg("Rain fell."), _seg("Nia: Go!", "SPOKEN", source_label="Nia"), _seg("Wind blew.")]
        lbl_sys = pq.analyze_outer_quote_regions(lbl_chunk, auto_quote_roles=False)
        self.assertEqual(2, pq._get_ordinary_checkpoint_end(lbl_rows, 1, lbl_chunk, system_analysis=lbl_sys))

        # S01: default model_system=False must reject split SYSTEM continuations.
        sys_src = "Bob nodded.\n\nQuest 「go— ''em'. now, acquired.」"
        sys_qa = pq.analyze_outer_quote_regions(sys_src, auto_quote_roles=False)
        sys_rows = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now, acquired.", "SYSTEM", source_label="Quest"),
        ]
        self.assertEqual(2, pq._get_source_label_mismatch(sys_rows, sys_qa["regions"])[0])
        self.assertIsNone(pq._get_source_label_mismatch(sys_rows, sys_qa["regions"], model_system=True)[0])

        # S02: row_offset == active_region[0] (strictly `<`, not `<=`) must reject a continuation label.
        eq_regions = [
            {"type": "NARRATOR", "text": "Bob nodded."},
            {"type": "SYSTEM", "text": "go— now.", "source_label": "Quest"},
            {"type": "NARRATOR", "text": "Wait."},
        ]
        eq_rows = [
            _seg("Bob nodded."),
            _seg("go— now.", "SYSTEM", source_label="Quest"),
            _seg("Wait.", "SYSTEM", source_label="Quest"),
        ]
        self.assertEqual(2, pq._get_source_label_mismatch(eq_rows, eq_regions, model_system=True)[0])

        # S03: _get_pause_mismatch must forward model_system=True to _get_source_label_mismatch.
        pause_sys_src = "‘\u2009！…\u2009’\n\nQuest 「go— ''em'. now, acquired.」"
        pause_sys_qa = pq.analyze_outer_quote_regions(pause_sys_src, auto_quote_roles=True)
        pause_sys_rows = [
            _seg("！…", "SPOKEN"),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now, acquired.", "SYSTEM", source_label="Quest"),
        ]
        self.assertIsNone(
            pq._get_pause_mismatch(
                pause_sys_src,
                pause_sys_rows,
                pause_sys_qa.get("auto_quote_pauses") or [(0, 6, "SPOKEN")],
                True,
                pause_sys_qa["regions"],
            )
        )

        # S04: _get_ordinary_checkpoint_end must pass model_system=True when system_analysis is given.
        sys_cp_rows = [
            _seg("Bob nodded."),
            _seg("Quest go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now, acquired.", "SYSTEM", source_label="Quest"),
        ]
        self.assertEqual(3, pq._get_ordinary_checkpoint_end(sys_cp_rows, 0, sys_src, system_analysis=sys_qa))

        # S05: _get_ordinary_checkpoint_end must slice rows[cursor:end], not rows[cursor:].
        trailing_bad = [*lbl_rows[:2], _seg("Wind blew.", "NARRATOR", source_label="Rin")]
        self.assertEqual(2, pq._get_ordinary_checkpoint_end(trailing_bad, 1, lbl_chunk, system_analysis=lbl_sys))

        # S06: _check_ordinary_range_labels / _get_ordinary_range_end must slice rows[cursor:end], not rows[:end].
        range_rows = [_seg("Earlier.", "NARRATOR", source_label="Earlier"), _seg("Nia: Go!", "SPOKEN", source_label="Nia"), _seg("Wind blew.")]
        self.assertEqual(
            2,
            pq._get_ordinary_range_end(range_rows, 1, [lbl_chunk], [lbl_sys], final=False),
        )

        # S07: identical 0-word texts at the same offset must break on the first matching candidate.
        dup_zero_regions = [
            {"type": "SPOKEN", "text": "…？", "source_label": "Nia"},
            {"type": "SPOKEN", "text": "…？", "source_label": "Tala"},
        ]
        self.assertIsNone(
            pq._get_source_label_mismatch(
                [_seg("…？", "SPOKEN", source_label="Nia"), _seg("…？", "SPOKEN", source_label="Tala")],
                dup_zero_regions,
            )[0]
        )

        # S08: non-string source_label must be refused even when equal to printed label.
        num_regions = [{"type": "SPOKEN", "text": "Hi!", "source_label": 42}]
        self.assertEqual(0, pq._get_source_label_mismatch([_seg("Hi!", "SPOKEN", source_label=42)], num_regions)[0])

    def test_f1_trailing_ordinary_chunk_after_pause_refuses_invented_label(self):
        # F1 (#3367): fallback tail path in _get_ordinary_range_end must validate source_label.
        c_p = "‘\u2009！…\u2009’\n\nHe sighed."
        c_inv = "She looked up. “Move now!”"
        bad_2 = [
            _seg("！…", "SPOKEN"),
            _seg("He sighed."),
            _seg("She looked up."),
            _seg("Move now!", "SPOKEN", source_label="Rin"),
        ]
        good_2 = [
            _seg("！…", "SPOKEN"),
            _seg("He sighed."),
            _seg("She looked up."),
            _seg("Move now!", "SPOKEN"),
        ]
        controls_2 = _counted_controls([c_p, c_inv], [2, 2], auto=True, model_system=False)
        self.assertFalse(pq._matches_exact_completed_prefix(bad_2, [c_p, c_inv], 2, auto_quote_roles=True, model_system=False))
        self.assertFalse(
            pq.is_completed_prefix_matching(bad_2, [c_p, c_inv], 2, auto_quote_roles=True, model_system=False, **controls_2)
        )
        self.assertTrue(
            pq.is_completed_prefix_matching(good_2, [c_p, c_inv], 2, auto_quote_roles=True, model_system=False, **controls_2)
        )
        # 3-chunk variant and narration trailing chunk.
        bad_3 = [_seg("Alice nodded."), *bad_2]
        self.assertFalse(
            pq._matches_exact_completed_prefix(bad_3, ["Alice nodded.", c_p, c_inv], 3, auto_quote_roles=True, model_system=False)
        )
        bad_narr = [_seg("！…", "SPOKEN"), _seg("He sighed."), _seg("Rain fell steadily.", "NARRATOR", source_label="Rin")]
        self.assertFalse(
            pq._matches_exact_completed_prefix(bad_narr, [c_p, "Rain fell steadily."], 2, auto_quote_roles=True, model_system=False)
        )

    def test_f2_multi_chunk_genuine_labeled_exact_recovery_final_false_and_n1_unknown_labels(self):
        # F2 (#3367): multi-chunk genuine labeled exact recovery with final=False must not lose paragraph-start labels.
        chunks = ["Alice sighed.", "Nia: “Turn it now!”", 'The sign read "Keep Out" by the gate.']
        rows = [
            _seg("Alice sighed."),
            _seg("Nia: Turn it now!", "SPOKEN", source_label="Nia"),
            _seg('The sign read "Keep Out" by the gate.'),
        ]
        self.assertTrue(pq._matches_exact_completed_prefix(rows, chunks, 3, auto_quote_roles=True))

        # N1 (#3367): whitespace-only and colon-only labels (ASCII and fullwidth) must be rejected even on `???:`.
        unk_chunk = "???: “Who goes there?”"
        unk_qa = pq.analyze_outer_quote_regions(unk_chunk, auto_quote_roles=False)
        for bad_label in ("   ", ":", "::", " : ", "\t\n", "：", " ： "):
            with self.subTest(bad_label=bad_label):
                bad_rows = [_seg("Who goes there?", "SPOKEN", source_label=bad_label)]
                self.assertEqual(0, pq._get_source_label_mismatch(bad_rows, unk_qa["regions"])[0])
        self.assertIsNone(
            pq._get_source_label_mismatch([_seg("Who goes there?", "SPOKEN", source_label="???")], unk_qa["regions"])[0]
        )

    def test_hf_mutation_survivor_kills_for_source_label_and_range_paths(self):
        # 6842 / 6844: _get_saved_range_end defaults check_labels=True and refuses invented labels on final=False.
        ord_chunk = "She looked up. “Move now!”"
        ord_bad = [_seg("She looked up."), _seg("Move now!", "SPOKEN", source_label="Rin")]
        self.assertIsNone(pq._get_saved_range_end(ord_bad, 0, ord_chunk, False))

        # 6861: _check_ordinary_range_labels must slice rows[cursor:end], not rows[cursor:].
        lbl_chunk = "Nia: “Go!”"
        lbl_sys = pq.analyze_outer_quote_regions(lbl_chunk, auto_quote_roles=False)
        lbl_rows = [
            _seg("Rain fell."),
            _seg("Nia: Go!", "SPOKEN", source_label="Nia"),
            _seg("Wind blew.", "NARRATOR", source_label="Rin"),
        ]
        self.assertEqual(2, pq._check_ordinary_range_labels(lbl_rows, 1, 2, [lbl_chunk], [lbl_sys]))

        # 6883 / 6886 / 6896: multi-chunk intervening AND trailing ordinary labeled ranges around pause chunks
        # with final=False (exercises start > 0, space-joining, check_labels=False, and per-chunk label check).
        c_p = "‘\u2009！…\u2009’\n\nHe sighed."
        c1 = "Alice sighed."
        c2 = "Nia: “Turn it now!”"
        c3 = "Bob nodded."
        c4 = "Tala: “Lock it!”"
        chunks_multi = [c_p, c1, c2, c_p, c3, c4]
        analyses_multi = list(pq.iter_chunk_quote_analyses(chunks_multi, auto_quote_roles=True))
        good_multi = [
            _seg("！…", "SPOKEN"),
            _seg("He sighed."),
            _seg("Alice sighed."),
            _seg("Nia: Turn it now!", "SPOKEN", source_label="Nia"),
            _seg("！…", "SPOKEN"),
            _seg("He sighed."),
            _seg("Bob nodded."),
            _seg("Tala: Lock it!", "SPOKEN", source_label="Tala"),
        ]
        self.assertEqual(
            len(good_multi),
            pq._get_ordinary_range_end(good_multi, 0, chunks_multi, analyses_multi, final=False),
        )
        # Invented label in the intervening range (between the two pause chunks) must fail.
        bad_mid = list(good_multi)
        bad_mid[3] = _seg("Nia: Turn it now!", "SPOKEN", source_label="Rin")
        self.assertIsNone(pq._get_ordinary_range_end(bad_mid, 0, chunks_multi, analyses_multi, final=False))

        # 6452: pick=0 fallback when two 0-word labeled regions share offset 0 and row text matches neither.
        zero_two = [
            {"type": "SPOKEN", "text": "…？", "source_label": "Nia"},
            {"type": "SPOKEN", "text": "…！", "source_label": "Tala"},
        ]
        self.assertIsNone(
            pq._get_source_label_mismatch([_seg("…", "SPOKEN", source_label="Nia")], zero_two)[0]
        )

        # 6453: count == 0 guard prevents matching a worded row against the second bucket entry at offset 0.
        mixed_zero = [
            {"type": "SPOKEN", "text": "…？", "source_label": "Nia"},
            {"type": "SPOKEN", "text": "Go!", "source_label": "Tala"},
        ]
        self.assertEqual(
            0,
            pq._get_source_label_mismatch([_seg("Go!", "SPOKEN", source_label="Tala")], mixed_zero)[0],
        )

        # 8077: validate_segment_quality with quote_analysis=None still enforces source_label via source_text.
        rep_no_qa = pq.validate_segment_quality(ord_chunk, ord_bad, quote_analysis=None, auto_quote_roles=False)
        self.assertFalse(rep_no_qa["passed"], rep_no_qa["findings"])

        # R2-F3 (#3367) — kill all 5 misclassified non-equivalent HF mutation survivors:
        # 1. 6438 (offset + count -> offset | count / offset ^ count): offset=2, count=3 -> 2+3=5 vs 2|3=3, 2^3=1.
        sys_add_regions = [
            {"type": "NARRATOR", "text": "Bob nodded."},
            {"type": "SYSTEM", "text": "go— ''em'. now.", "source_label": "Quest"},
        ]
        sys_add_rows = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now.", "SYSTEM", source_label="Quest"),
        ]
        self.assertIsNone(pq._get_source_label_mismatch(sys_add_rows, sys_add_regions, model_system=True)[0])

        # 2. 6455 (cand["text"] == row["text"] -> <=): U+FF01 ('！') < U+FF1F ('？') at offset 0.
        zero_order_regions = [
            {"type": "SPOKEN", "text": "…！", "source_label": "Tala"},
            {"type": "SPOKEN", "text": "…？", "source_label": "Nia"},
        ]
        zero_order_rows = [
            _seg("…？", "SPOKEN", source_label="Nia"),
            _seg("…！", "SPOKEN", source_label="Tala"),
        ]
        self.assertIsNone(pq._get_source_label_mismatch(zero_order_rows, zero_order_regions)[0])

        # 3. 6461 (row_offset < active_region[0] -> !=): split SYSTEM row overshoots active_region[0]=5 to 6.
        overshoot_regions = [
            {"type": "NARRATOR", "text": "Bob nodded."},
            {"type": "SYSTEM", "text": "go— ''em'. now.", "source_label": "Quest"},
            {"type": "NARRATOR", "text": "Later on."},
        ]
        overshoot_rows = [
            _seg("Bob nodded."),
            _seg("go—", "SYSTEM", source_label="Quest"),
            _seg("''em'. now. extra", "SYSTEM", source_label="Quest"),
            _seg("Later on.", "SYSTEM", source_label="Quest"),
        ]
        self.assertEqual(
            3,
            pq._get_source_label_mismatch(overshoot_rows, overshoot_regions, model_system=True)[0],
        )

        # 4. 8156 ("entry_number": label_mismatch + 1 -> label_mismatch << 1): row 0 mismatch must report entry_number=1.
        idx0_chunk = "“Move now!” she called."
        idx0_rows = [_seg("Move now!", "SPOKEN", source_label="Rin"), _seg("she called.")]
        idx0_qa = pq.analyze_outer_quote_regions(idx0_chunk, auto_quote_roles=False)
        idx0_rep = pq.validate_segment_quality(idx0_chunk, idx0_rows, idx0_qa, auto_quote_roles=False)
        self.assertFalse(idx0_rep["passed"])
        self.assertEqual(
            [1],
            [f["entry_number"] for f in idx0_rep["findings"] if f["code"] == "quote_region_misclassified"],
        )

        # 5. 5889 (dropping "text": source in fallback region dict): empty system_analysis regions=[] must not KeyError.
        self.assertIsNone(
            pq._get_ordinary_checkpoint_end(
                [_seg("Hello.", "NARRATOR", source_label="Rin")],
                0,
                "Hello.",
                system_analysis={"regions": []},
            )
        )

        # Phase-2 HF survivor kills (test-only):
        # 5934 / 6471 / 6900: non-dict rows must not raise AttributeError when checking source_label.
        self.assertEqual((None, [None]), pq._get_source_label_mismatch([None], [{"type": "NARRATOR", "text": "Hi."}]))
        self.assertIsNone(pq._get_ordinary_checkpoint_end([None], 0, "Hi."))
        self.assertEqual(1, pq._check_ordinary_range_labels([None], 0, 1, ["Hi."], [{"regions": []}]))

        # 6514: fullwidth colon-only source_label ("：") must be rejected even when printed normalizes to the same key.
        self.assertEqual(
            0,
            pq._get_source_label_mismatch(
                [_seg("Hi!", "SPOKEN", source_label="：")],
                [{"type": "SPOKEN", "text": "Hi!", "source_label": "： "}],
            )[0],
        )

        # 6917 / 6933 / 6944: _get_ordinary_range_end must forward caller `analyses` (not None) in all 3 branches.
        custom_label_analysis = {"regions": [{"type": "SPOKEN", "text": "Hello.", "source_label": "Rin"}]}
        self.assertEqual(
            1,
            pq._get_ordinary_range_end(
                [_seg("Hello.", "SPOKEN", source_label="Rin")],
                0,
                ["Hello."],
                [custom_label_analysis],
                final=True,
            ),
        )
        pause_chunk = "‘\u2009！…\u2009’\n\nHe sighed."
        pause_analysis = pq.analyze_outer_quote_regions(pause_chunk, auto_quote_roles=True)
        # Pre-pause (6933) and post-pause tail (6944) branches when pause triggers fallback loop.
        self.assertEqual(
            4,
            pq._get_ordinary_range_end(
                [
                    _seg("Hello.", "SPOKEN", source_label="Rin"),
                    _seg("！…", "SPOKEN"),
                    _seg("He sighed.", "NARRATOR"),
                    _seg("Hello.", "SPOKEN", source_label="Rin"),
                ],
                0,
                ["Hello.", pause_chunk, "Hello."],
                [custom_label_analysis, pause_analysis, custom_label_analysis],
                final=True,
            ),
        )

        # 8198: pre-existing finding with code < or > "quote_region_misclassified" must NOT suppress source_label check.
        short_chunk = "“Move now, everyone, right away!” she called."
        short_qa = pq.analyze_outer_quote_regions(short_chunk, auto_quote_roles=False)
        rep_lt = pq.validate_segment_quality(
            short_chunk,
            [_seg("Move now!", "SPOKEN", source_label="Rin"), _seg("she called.")],
            short_qa,
            auto_quote_roles=False,
        )
        lt_codes = [f["code"] for f in rep_lt["findings"]]
        self.assertIn("low_source_token_recall", lt_codes)
        self.assertIn("quote_region_misclassified", lt_codes)
        qa_sys_unv = {
            **pq.analyze_outer_quote_regions("“Move now!” she called.", auto_quote_roles=False),
            "system_unverified_rows": [0],
        }
        rep_gt = pq.validate_segment_quality(
            "“Move now!” she called.",
            [_seg("Move now!", "SYSTEM", source_label="Rin"), _seg("she called.")],
            qa_sys_unv,
            auto_quote_roles=False,
            model_system=True,
        )
        gt_codes = [f["code"] for f in rep_gt["findings"]]
        self.assertIn("system_marks_unverified", gt_codes)
        self.assertIn("quote_region_misclassified", gt_codes)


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

    def test_letter_lead_survivor_boundaries_auto_and_non_auto(self):
        # Inline single-paragraph read: (even with an earlier blank line) keeps NARRATOR-only in Auto and SPOKEN-only in non-Auto.
        for src in ('The note read: "Move!"', 'Chapter 1.\n\nThe note read: "Move!"'):
            with self.subTest(inline_single=src):
                qa_auto = pq.analyze_outer_quote_regions(src, auto_quote_roles=True)
                self.assertTrue(pq.validate_segment_quality(src, [_seg(src)], qa_auto, auto_quote_roles=True)["passed"])
                lead_part = src.split('"')[0].strip()
                self.assertFalse(
                    pq.validate_segment_quality(
                        src, [_seg(lead_part), _seg("Move!", "SPOKEN")], qa_auto, auto_quote_roles=True
                    )["passed"]
                )
                qa_non = pq.analyze_outer_quote_regions(src, auto_quote_roles=False)
                self.assertFalse(pq.validate_segment_quality(src, [_seg(src)], qa_non, auto_quote_roles=False)["passed"])

        # Multi-paragraph letter after `The note read:` containing a nested paired quote keeps NARRATOR-only in Auto.
        nested = 'The note read:\n\n"She cried “Stop!” at the gate.\n\n"We left."'
        qa_nested = pq.analyze_outer_quote_regions(nested, auto_quote_roles=True)
        self.assertTrue(pq.validate_segment_quality(nested, [_seg(nested)], qa_nested, auto_quote_roles=True)["passed"])
        self.assertFalse(
            pq.validate_segment_quality(
                nested,
                [_seg("The note read:"), _seg("She cried “Stop!” at the gate.", "SPOKEN"), _seg("We left.", "SPOKEN")],
                qa_nested,
                auto_quote_roles=True,
            )["passed"]
        )

        # Non-Auto mode with `_is_auto_letter_lead` (not `_AUTO_BARE_READ`) and combined SPOKEN / quoted NARRATOR rows.
        ran_thus = 'The letter ran thus:\n\n"First paragraph.\n\n"Second paragraph."'
        qa_ran = pq.analyze_outer_quote_regions(ran_thus, auto_quote_roles=False)
        self.assertTrue(pq.validate_segment_quality(ran_thus, [_seg(ran_thus)], qa_ran, auto_quote_roles=False)["passed"])
        self.assertTrue(
            pq.validate_segment_quality(
                ran_thus,
                [_seg("The letter ran thus:"), _seg("First paragraph.\n\nSecond paragraph.", "SPOKEN")],
                qa_ran,
                auto_quote_roles=False,
            )["passed"]
        )

        # Non-Auto mode with quote at index 0 before letter AND speech quote after letter.
        surrounded = '"Wait!" she said. The note read:\n\n"First line.\n\n"Second line." "Run!" he cried.'
        qa_sur = pq.analyze_outer_quote_regions(surrounded, auto_quote_roles=False)
        valid_sur = [
            _seg("Wait!", "SPOKEN"),
            _seg('she said. The note read:\n\n"First line.\n\n"Second line."'),
            _seg("Run!", "SPOKEN"),
            _seg("he cried."),
        ]
        self.assertTrue(pq.validate_segment_quality(surrounded, valid_sur, qa_sur, auto_quote_roles=False)["passed"])
        # Swallowing the leading quote at index 0 into NARRATOR must fail.
        swallow_lead = [
            _seg('Wait! she said. The note read:\n\nFirst line.\n\nSecond line.'),
            _seg("Run!", "SPOKEN"),
            _seg("he cried."),
        ]
        self.assertFalse(pq.validate_segment_quality(surrounded, swallow_lead, qa_sur, auto_quote_roles=False)["passed"])

        # F4 (#3482): segmentation="lexical" chunk with both a lexical quote and a quoted letter keeps NARRATOR lexical row valid.
        lex_src = 'He called the skill "Flame" at once.\n\nThe note read:\n\n"First line.\n\n"Second line."'
        lex_qa = pq.classify_lexical_quote_regions(lex_src, pq.analyze_outer_quote_regions(lex_src, auto_quote_roles=False))
        for letter_role in ("SPOKEN", "NARRATOR"):
            with self.subTest(lexical_letter_role=letter_role):
                lex_rows = [
                    _seg("He called the skill"),
                    _seg("Flame"),
                    _seg("at once.\n\nThe note read:"),
                    _seg("First line.", letter_role),
                    _seg("Second line.", letter_role),
                ]
                rep = pq.validate_segment_quality(lex_src, lex_rows, lex_qa, auto_quote_roles=False)
                self.assertTrue(rep["passed"], rep["findings"])

        # S10: two letters in one chunk (1-paragraph read: followed by a second letter) both pass as NARRATOR.
        two_letters = 'The note read:\n\n"First note."\n\nThe letter read:\n\n"Line one.\n\n"Line two."'
        qa_two = pq.analyze_outer_quote_regions(two_letters, auto_quote_roles=False)
        self.assertTrue(pq.validate_segment_quality(two_letters, [_seg(two_letters)], qa_two, auto_quote_roles=False)["passed"])

        # S11: _get_reopened_letter_ranges returns exact (start, end + 1) span ending at the closing quote.
        adjacent = 'The note read:\n\n"First line.\n\n"Second line." x'
        adj_ranges = pq._get_reopened_letter_ranges(adjacent)
        self.assertEqual([(16, adjacent.rindex('"') + 1)], adj_ranges)
        qa_adj = pq.analyze_outer_quote_regions(adjacent, auto_quote_roles=False)
        bad_adj = [
            _seg('The note read:\n\n"First line.\n\n"Second line."'),
            _seg("x", "SPOKEN"),
        ]
        self.assertFalse(pq.validate_segment_quality(adjacent, bad_adj, qa_adj, auto_quote_roles=False)["passed"])

        # S12: identical text in an earlier non-letter quote and a later letter requires cursor placement via letter_ranges.
        repeated_src = '"Line one." he said. The note read:\n\n"Line one."'
        qa_rep = pq.analyze_outer_quote_regions(repeated_src, auto_quote_roles=False)
        rep_rows = [
            _seg("Line one.", "SPOKEN"),
            _seg("he said. The note read:"),
            _seg('"Line one."', "NARRATOR"),
        ]
        self.assertTrue(pq.validate_segment_quality(repeated_src, rep_rows, qa_rep, auto_quote_roles=False)["passed"])

        # S13: SPOKEN row spanning lead + letter must get mixed_quote_region (uses spoken_ranges, not narrator_ranges).
        one_para = 'The note read:\n\n"First line."'
        qa_one = pq.analyze_outer_quote_regions(one_para, auto_quote_roles=False)
        rep_s13 = pq.validate_segment_quality(one_para, [_seg(one_para, "SPOKEN")], qa_one, auto_quote_roles=False)
        self.assertFalse(rep_s13["passed"])
        self.assertIn("mixed_quote_region", [f["code"] for f in rep_s13["findings"]])

        # S14: Auto mode must keep SPOKEN (not free to None) when a reporting tag follows a letter-lead quote (`role == "SPOKEN"`, not `"NARRATOR"`).
        tagged_letter = 'The letter ran thus:\n\n"First line.\n\n"Second line." he said.'
        qa_tag = pq.analyze_outer_quote_regions(tagged_letter, auto_quote_roles=True)
        self.assertIsNone(qa_tag.get("auto_quote_spans"))

        # S15: quoted_must_be_spoken=False must not populate letter_ranges into unverified_ranges for SPOKEN quote checks.
        rep_s15 = pq.validate_segment_quality(
            one_para,
            [_seg("The note read:"), _seg('"First line."', "SPOKEN")],
            qa_one,
            quoted_must_be_spoken=False,
            unquoted_must_be_narrator=True,
            auto_quote_roles=False,
        )
        self.assertFalse(rep_s15["passed"])
        self.assertIn("mixed_quote_region", [f["code"] for f in rep_s15["findings"]])

        # 4139 / 4883: inline bare read (`He opened the paper and read: "Move now!"`) allows NARRATOR in Auto via allow_inline_read=True.
        inline_bare = 'He opened the paper and read: "Move now!"'
        qa_inline_bare = pq.analyze_outer_quote_regions(inline_bare, auto_quote_roles=True)
        self.assertTrue(
            pq.validate_segment_quality(inline_bare, [_seg(inline_bare)], qa_inline_bare, auto_quote_roles=True)["passed"]
        )

        # R2-F1 (#3482): _get_narrator_outside_with_letters merges only NARRATOR + letter-SPOKEN regions from source_analysis.
        self.assertEqual(
            ["mid"],
            pq._get_narrator_outside_with_letters(
                '"Wait!" mid "Go!"',
                [
                    {"type": "SPOKEN", "text": "Wait!"},
                    {"type": "NARRATOR", "text": "mid"},
                    {"type": "SPOKEN", "text": "Go!"},
                ],
                [],
            ),
        )
        letter_src = '"Wait!" she said. The note read:\n\n"First."'
        self.assertEqual(
            ["she said. The note read: First."],
            pq._get_narrator_outside_with_letters(
                letter_src,
                [
                    {"type": "SPOKEN", "text": "Wait!"},
                    {"type": "NARRATOR", "text": "she said. The note read:"},
                    {"type": "SPOKEN", "text": "First."},
                ],
                pq._get_reopened_letter_ranges(letter_src),
            ),
        )
        # M11 / M12: exact inclusive letter_ranges bounds and run flush across non-letter SPOKEN.
        self.assertEqual(
            ["First."],
            pq._get_narrator_outside_with_letters(
                "First.",
                [{"type": "SPOKEN", "text": "First."}],
                [(0, 6)],
            ),
        )
        self.assertEqual(
            ["Before.", "After."],
            pq._get_narrator_outside_with_letters(
                'Before. "Wait!" After.',
                [
                    {"type": "NARRATOR", "text": "Before."},
                    {"type": "SPOKEN", "text": "Wait!"},
                    {"type": "NARRATOR", "text": "After."},
                ],
                [],
            ),
        )

        # Phase-2 HF survivor kills for _is_quoted_letter_span, _get_reopened_letter_ranges, and _get_narrator_outside_with_letters:
        # 4900 / 4907 / 4924: strict interior cont_set bounds and exact return types False / [].
        self.assertIs(False, pq._is_quoted_letter_span('The letter ran thus:\n\n"One."', 22, 27, {22}))
        self.assertIs(False, pq._is_quoted_letter_span('The letter ran thus:\n\n"One."', 22, 27, {27}))
        self.assertIs(False, pq._is_quoted_letter_span('The note read:\n\n"He said “hi”."', 16, 30, set()))
        self.assertEqual([], pq._get_reopened_letter_ranges("Plain text without quotes."))
        # 4939: empty region text stays empty (not "fermut").
        self.assertEqual(
            ["Hi."],
            pq._get_narrator_outside_with_letters(
                "Hi.",
                [{"type": "NARRATOR", "text": ""}, {"type": "NARRATOR", "text": "Hi."}],
                [],
            ),
        )
        # 4943 / 4949: cursor advances past placed letter so a later non-letter SPOKEN repeating a word is excluded.
        rep_word_src = 'The note read:\n\n"Wait! First." "Wait!" he said.'
        self.assertEqual(
            ["The note read: Wait! First.", "he said."],
            pq._get_narrator_outside_with_letters(
                rep_word_src,
                [
                    {"type": "NARRATOR", "text": "The note read:"},
                    {"type": "SPOKEN", "text": "Wait! First."},
                    {"type": "SPOKEN", "text": "Wait!"},
                    {"type": "NARRATOR", "text": "he said."},
                ],
                pq._get_reopened_letter_ranges(rep_word_src),
            ),
        )
        # 4944-4948: multi-line stripped-continuation letter advances cursor through the final line (not earlier lines),
        # while a verbatim multi-line NARRATOR region does NOT overshoot into a following letter with the same tail.
        multi_letter_src = (
            'The note read:\n\n"First line here.\n\n"Second line here.\n\n"Wait! Third line."\n\n"Wait!" he yelled.'
        )
        self.assertEqual(
            ["The note read: First line here.\n\nSecond line here.\n\nWait! Third line.", "he yelled."],
            pq._get_narrator_outside_with_letters(
                multi_letter_src,
                [
                    {"type": "NARRATOR", "text": "The note read:"},
                    {"type": "SPOKEN", "text": "First line here.\n\nSecond line here.\n\nWait! Third line."},
                    {"type": "SPOKEN", "text": "Wait!"},
                    {"type": "NARRATOR", "text": "he yelled."},
                ],
                pq._get_reopened_letter_ranges(multi_letter_src),
            ),
        )
        verbatim_tail_src = 'Lead.\nNote:\n\n"Note:"'
        self.assertEqual(
            ["Lead.\nNote: Note:"],
            pq._get_narrator_outside_with_letters(
                verbatim_tail_src,
                [
                    {"type": "NARRATOR", "text": "Lead.\nNote:"},
                    {"type": "SPOKEN", "text": "Note:"},
                ],
                [(13, 20)],
            ),
        )
        # 4950 / 4954: partial overlap with letter_ranges (start before l_start, or end after l_end) must be excluded.
        self.assertEqual(
            [],
            pq._get_narrator_outside_with_letters("abc def", [{"type": "SPOKEN", "text": "abc def"}], [(3, 7)]),
        )
        self.assertEqual(
            [],
            pq._get_narrator_outside_with_letters("abc def", [{"type": "SPOKEN", "text": "abc def"}], [(0, 4)]),
        )
        # 4951 / 4952: non-NARRATOR / non-SPOKEN region types (both < "NARRATOR" and > "SPOKEN") must be excluded.
        self.assertEqual(
            [],
            pq._get_narrator_outside_with_letters("First.", [{"type": "SYSTEM", "text": "First."}], [(0, 6)]),
        )
        self.assertEqual(
            [],
            pq._get_narrator_outside_with_letters("First.", [{"type": "ACTION", "text": "First."}], [(0, 6)]),
        )

        # R2-F1 (#3482): adopted single-quoted speech beside a quoted letter must NOT leak into narrator_outside.
        adopted_letter = "‘Don't say “yes” to him!’ she cried.\n\nThe note read:\n\n“First line.\n\n“Second line.”"
        for letter_role in ("SPOKEN", "NARRATOR"):
            bad_prefix_rows = [
                _seg("Don't say", "NARRATOR"),
                _seg("yes to him!", "SPOKEN"),
                _seg("she cried.\n\nThe note read:", "NARRATOR"),
                _seg("First line.", letter_role),
                _seg("Second line.", letter_role),
            ]
            bad_tail_rows = [
                _seg("Don't say yes", "SPOKEN"),
                _seg("to him!", "NARRATOR"),
                _seg("she cried.\n\nThe note read:", "NARRATOR"),
                _seg("First line.", letter_role),
                _seg("Second line.", letter_role),
            ]
            good_rows = [
                _seg("Don't say “yes” to him!", "SPOKEN"),
                _seg("she cried.\n\nThe note read:", "NARRATOR"),
                _seg("First line.", letter_role),
                _seg("Second line.", letter_role),
            ]
            for auto in (False, True):
                with self.subTest(letter_role=letter_role, auto=auto):
                    qa_al = pq.analyze_outer_quote_regions(adopted_letter, auto_quote_roles=auto)
                    self.assertTrue(
                        pq.validate_segment_quality(adopted_letter, good_rows, qa_al, auto_quote_roles=auto)["passed"]
                    )
                    rep_pref = pq.validate_segment_quality(adopted_letter, bad_prefix_rows, qa_al, auto_quote_roles=auto)
                    self.assertFalse(rep_pref["passed"], f"prefix leak passed: {rep_pref}")
                    self.assertIn("quote_region_misclassified", [f["code"] for f in rep_pref["findings"]])
                    rep_tail = pq.validate_segment_quality(adopted_letter, bad_tail_rows, qa_al, auto_quote_roles=auto)
                    self.assertFalse(rep_tail["passed"], f"tail leak passed: {rep_tail}")
                    self.assertIn("quote_region_misclassified", [f["code"] for f in rep_tail["findings"]])

        # R2-F1 (#3482): lexical quote and dash speech beside a quoted letter stay strictly governed by source_analysis.
        lex_letter = 'He called it "magic". The note read:\n\n"First line.\n\n"Second line."'
        qa_lex_auto = pq.analyze_outer_quote_regions(lex_letter, auto_quote_roles=True)
        self.assertTrue(
            pq.validate_segment_quality(lex_letter, [_seg(lex_letter)], qa_lex_auto, auto_quote_roles=True)["passed"]
        )
        qa_lex_non = pq.analyze_outer_quote_regions(lex_letter, auto_quote_roles=False)
        self.assertFalse(
            pq.validate_segment_quality(
                lex_letter,
                [_seg("He called it"), _seg("magic", "NARRATOR"), _seg(". The note read:\n\nFirst line.\n\nSecond line.")],
                qa_lex_non,
                auto_quote_roles=False,
            )["passed"]
        )
        dash_letter = '— Run away! she said.\n\nThe note read:\n\n"First line.\n\n"Second line."'
        qa_dash = pq.analyze_outer_quote_regions(dash_letter, auto_quote_roles=False)
        if qa_dash.get("regions") and any(r["type"] == "SPOKEN" and "Run away" in r["text"] for r in qa_dash["regions"]):
            self.assertFalse(
                pq.validate_segment_quality(
                    dash_letter,
                    [_seg("Run away! she said."), _seg("The note read:\n\nFirst line.\n\nSecond line.")],
                    qa_dash,
                    auto_quote_roles=False,
                )["passed"]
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
            ("Each page repeated the words", "Keep Out", "at the top."),
            ("The front page repeated the phrase", "Crisis!", "all week."),
            ("The title page repeated the words", "Part One", "in bold."),
            ("The signboard repeated the words", "No Entry", "by the gate."),
            ("The noticeboard echoed the phrase", "Closed", "in the hall."),
            ("The signboards repeated the words", "Sale Today", "along the road."),
            ("The noticeboards echoed the phrase", "Closed", "in the hall."),
            # N3 (#3483): simple prepositional phrase between written noun and verb.
            ("Signs along the fence repeated the words", "Keep Out", "for a mile."),
            ("Posters on every wall repeated the phrase", "Buy Now", "all week."),
            # R2-F2 & R3-F1 (#3483): inanimate written-surface controls with closed positive adjectives & bare adj+plural.
            ("The sign repeated the words", "Keep Out", "along the fence."),
            ("Posters along the fence repeated the phrase", "Buy Now", "all week."),
            ("Signs on every wall repeated the words", "No Entry", "by the gate."),
            ("A large banner repeated the phrase", "Victory!", "over the square."),
            ("The old noticeboard repeated the words", "Closed", "in the hall."),
            ("The flashing sign repeated", "Stop!", "at the corner."),
            ("The glowing screen echoed", "Error!", "all night."),
            ("The hanging sign repeated", "Keep out!", "by the gate."),
            ("The warning sign repeated", "Danger!", "in red."),
            ("The large red banner repeated", "Victory!", "over the square."),
            ("Torn posters repeated", "Join today!", "along the alley."),
            ("Torn red posters repeated", "Join today!", "along the alley."),
            ("Old signs repeated", "Keep out!", "by the fence."),
            ("Faded banners echoed", "Glory!", "in the wind."),
            ("Every page repeated the words", "Draft", "at the top."),
            ("The front pages repeated the phrase", "Crisis!", "all week."),
            ("Turning around, posters repeated the phrase", "Buy Now", "on every wall."),
            ("Turning around, torn posters repeated", "Buy Now", "on every wall."),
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
            # F5 (#3483): human speakers with surnames, titles, or role nouns must keep SPOKEN.
            ("Mr. Page repeated the words", "Wait!", "loudly."),
            ("Mr. Sign repeated the words", "Wait!", "loudly."),
            ("The young page repeated the words", "Your Grace!", "nervously."),
            ("John Wall repeated the phrase", "Hold on!", "sharply."),
            ("Tom Card echoed the words", "Never!", "bitterly."),
            ("The board repeated the words", "No!", "in unison."),
            ("Lady Banner repeated the phrase", "Stop!", "angrily."),
            # R2-F2 (#3483): prepositional/participial human subjects and bare singular/title/initial surnames.
            ("John with the banner repeated the phrase", "Forward!", "loudly."),
            ("Workers with the posters repeated the phrase", "Buy now!", "all day."),
            ("John waving a banner repeated the phrase", "Victory!", "loudly."),
            ("Alice behind the wall repeated the words", "Help!", "quietly."),
            ("Alice at the wall repeated the words", "Help!", "quietly."),
            ("Alice by the sign repeated the words", "Wait!", "loudly."),
            ("Alice on the screen repeated the words", "Hello!", "clearly."),
            ("Guards on the wall repeated the words", "Halt!", "loudly."),
            ("Soldiers near the banner repeated the phrase", "Charge!", "together."),
            ("Men by the signs repeated the words", "Move!", "sharply."),
            ("He behind the wall repeated the words", "Stop!", "softly."),
            ("Someone behind the screen repeated the words", "Leave!", "coldly."),
            ("Voices behind the wall repeated the phrase", "Come in!", "softly."),
            ("Tom holding a card repeated the words", "Check!", "quickly."),
            ("Mary reading the notice repeated the words", "Closed!", "aloud."),
            ("The guard on the wall repeated the words", "Halt!", "loudly."),
            ("The man behind walls repeated the words", "Wait!", "loudly."),
            ("The man holding signs repeated the phrase", "Buy now!", "all day."),
            ("Capt. Wall repeated the words", "Hold on!", "sharply."),
            ("Sgt. Banner repeated the phrase", "Forward!", "loudly."),
            ("Lt. Card repeated the words", "Stop!", "firmly."),
            ("Gen. Sign repeated the phrase", "Attack!", "loudly."),
            ("Col. Wall repeated the words", "Stand down!", "calmly."),
            ("A. Wall repeated the words", "Hold on!", "sharply."),
            ("J. Card repeated the words", "Never!", "bitterly."),
            ("Capt. Walls repeated the words", "Hold on!", "sharply."),
            ("A. Signs repeated the words", "Wait!", "loudly."),
            # R3-F1 (#3483): human-role plurals (pages/boards), unlisted prepositions, past participles,
            # unlisted dotted abbreviations, unlisted titles, post-comma capitalized surnames, and capitalized nicknames.
            ("The young pages repeated", "Yes, my lord!", "together."),
            ("The royal pages echoed", "Long live the king!", "loudly."),
            ("The two pages repeated", "Right away!", "promptly."),
            ("The local boards repeated", "Approved!", "unanimously."),
            ("The school boards echoed", "No funding!", "all autumn."),
            ("Pages repeated", "Yes, my lord!", "together."),
            ("Boards echoed", "Approved!", "unanimously."),
            ("The actor off screen repeated", "Cut!", "sharply."),
            ("The workers without badges repeated", "Let us in!", "loudly."),
            ("The soldiers within walls echoed", "Hold the gate!", "fiercely."),
            ("The guard atop walls repeated", "Halt!", "loudly."),
            ("The boy despite signs repeated the words", "Enter!", "boldly."),
            ("The guard via screen repeated the words", "Cleared!", "flatly."),
            ("The boy given badges repeated", "Thanks!", "brightly."),
            ("The man handed cards echoed", "Deal!", "eagerly."),
            ("The officer shown labels repeated", "Check!", "sternly."),
            ("He turned. Fr. Walls repeated the words", "Amen!", "softly."),
            ("He paused. Insp. Walls repeated the words", "Freeze!", "loudly."),
            ("She nodded. Det. Cards echoed", "Guilty!", "coldly."),
            ("He stood. Pres. Signs repeated", "Order!", "firmly."),
            ("Inspector Walls repeated", "Freeze!", "loudly."),
            ("Judge Cards repeated", "Order!", "firmly."),
            ("He paused, Walls repeated", "Hold on!", "sharply."),
            ("Red Walls repeated", "Stop!", "loudly."),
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

    def test_written_mimicry_gated_by_allow_ambiguous_and_returns_lexical_quote(self):
        prefix, body, suffix = "Posters repeated the phrase ", "Buy Now", " on every wall."
        self.assertEqual("LEXICAL_QUOTE", pq._get_quote_role(prefix, body, suffix, allow_ambiguous=True))
        self.assertIsNone(pq._get_quote_role(prefix, body, suffix, allow_ambiguous=False))
        # R3-F1 (#3483): capitalized surname after physical adjective or comma must NOT match _WRITTEN_MIMIC_PREFIX.
        self.assertIsNone(pq._get_quote_role("Red Walls repeated ", "Stop.", " loudly.", allow_ambiguous=True))
        self.assertIsNone(pq._get_quote_role("He paused, Walls repeated ", "Hold on.", " sharply.", allow_ambiguous=True))
        # R2-F2 & R3-F1 (#3483): post-quote singular and plural surnames must NOT be LEXICAL_QUOTE.
        for post_quote, rows in (
            (
                '"Wait," Wall repeated the words "Hold on!" sharply.',
                [_seg("Wait,", "SPOKEN"), _seg("Wall repeated the words"), _seg("Hold on!", "SPOKEN"), _seg("sharply.")],
            ),
            (
                '"Wait," Walls repeated the words "Hold on!" sharply.',
                [_seg("Wait,", "SPOKEN"), _seg("Walls repeated the words"), _seg("Hold on!", "SPOKEN"), _seg("sharply.")],
            ),
            (
                '"No!" Signs echoed "Never!" bitterly.',
                [_seg("No!", "SPOKEN"), _seg("Signs echoed"), _seg("Never!", "SPOKEN"), _seg("bitterly.")],
            ),
        ):
            with self.subTest(post_quote=post_quote):
                qa_pq = pq.analyze_outer_quote_regions(post_quote, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(post_quote, rows, qa_pq, auto_quote_roles=True)["passed"]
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
            # S21: U+0300 combining grave accent at start of range.
            ("Adèle", "Ade\u0300le"),
            # S22: Me (U+20DD) and Mc (U+0903) combining marks.
            ("A\u20ddB", "A\u20ddB"),
            ("A\u0903B", "A\u0903B"),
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
        # S24: NFC normalization on direct speech tag title lookup when a period separates an NFD name from a sentence.
        self.assertEqual(
            {0: "José"},
            pq.get_attribution_tag_evidence(
                [_seg("Yes,", "SPOKEN")],
                "“Yes,” said Jose\u0301. The door closed.",
                {"José"},
                {},
            ),
        )
        # S25: genuine NFC normalization in undotted (NFD in prose, NFC in tag, and vice versa).
        src_nfd_prose = "“Yes,” said José. Jose\u0301 smiled. Jose\u0301 nodded. Jose\u0301 waved."
        self.assertEqual(
            {0: "JOSÉ"},
            pq.get_attribution_tag_evidence([_seg("Yes,", "SPOKEN")], src_nfd_prose, set(), {}),
        )
        src_nfc_prose = "“Yes,” said Jose\u0301. José smiled. José nodded. José waved."
        self.assertEqual(
            {0: "JOSE\u0301"},
            pq.get_attribution_tag_evidence([_seg("Yes,", "SPOKEN")], src_nfc_prose, set(), {}),
        )
        # F6 (#3417 / #2918): NFD lone letters (Mn/Mc/Me, precomposable and non-precomposable) must stay blocked,
        # while a 2-letter undotted name (`Jo`) still resolves (kills > 1 -> > 2 on 18396).
        for lone in ("A\u0301", "И\u0301", "Á", "A\u0903", "A\u20dd"):
            with self.subTest(lone=lone):
                src_lone = f"“Yes,” said {lone}. {lone} smiled. {lone} nodded. {lone} waved."
                self.assertEqual({}, pq.get_attribution_tag_evidence([_seg("Yes,", "SPOKEN")], src_lone, set(), {}))
        self.assertEqual(
            {0: "JO"},
            pq.get_attribution_tag_evidence(
                [_seg("Yes,", "SPOKEN")],
                "“Yes,” said Jo. Jo smiled. Jo nodded. Jo waved.",
                set(),
                {},
            ),
        )
        # S23 & N5 & 8960 & 9012/9019: combining-mark class matches exact Unicode Mn/Mc/Me set (no non-mark leakage).
        self.assertIn("\U000e0100", pq._COMBINING_MARK_CHARS)
        self.assertIn("\U000e01ef", pq._COMBINING_MARK_CHARS)
        self.assertIn("\U000101fd", pq._COMBINING_MARK_CHARS)
        import re as _re
        import unicodedata as _ud
        cm_re = _re.compile(f"[{pq._COMBINING_MARK_CHARS}]")
        self.assertIsNone(cm_re.fullmatch("A"))
        self.assertIsNone(cm_re.fullmatch("\u0370"))  # Greek Heta (Lu) right after U+0300..U+036F
        self.assertIsNone(cm_re.fullmatch("\u05be"))  # Hebrew Maqaf (Pd) between U+05BD and U+05BF (kills cp == end + 2)
        self.assertIsNotNone(cm_re.fullmatch("\u0300"))
        self.assertIsNotNone(cm_re.fullmatch("\u036f"))
        for cp in range(0x0300, 0x0500):
            expected_cm = _ud.category(chr(cp)) in ("Mn", "Mc", "Me")
            self.assertEqual(expected_cm, cm_re.fullmatch(chr(cp)) is not None, f"U+{cp:04X}")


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
            "여학생님이셨다",
            "여학생님이셔서",
            "여학생님이시며",
            "여학생님이시고",
            "여학생님이시라",
            "여학생님이시",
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
        for unrelated in (
            "여학생인물", "여학생회장", "여학생인척", "여학생기숙사",
            "여학생인도", "여학생인은", "여학생인만",
            # R2-N1 (#3466): 이시 must not combine with [은는도만].
            "여학생님이시도", "여학생이시도",
        ):
            with self.subTest(unrelated=unrelated):
                self.assertEqual(
                    pq.NAME_ATTESTATION_UNATTESTED,
                    pq.get_name_attestation_verdict("여학생", f"{unrelated} {unrelated} {unrelated}", 1),
                )
        # N2 (#3466): adnominal 인 must not combine with [은는도만] (`한국인도`, `민수인도`).
        for base, form in (("한국", "한국인도"), ("민수", "민수인도")):
            with self.subTest(base=base, form=form):
                self.assertEqual(
                    pq.NAME_ATTESTATION_UNATTESTED,
                    pq.get_name_attestation_verdict(base, f"{form} {form} {form}", 1),
                )


class Round4MutationCoverageTests(unittest.TestCase):
    """R3-F2 & R3-N2: targeted regressions for non-equivalent HF survivors and multi-line letter placement."""

    def test_4161_letter_span_role_stays_none_for_first_role_divergence(self):
        src = 'The note read:\n\n“First line.\n\n“Second line.”\n\n“Stop now!” she yelled.'
        qa = pq.analyze_outer_quote_regions(src, auto_quote_roles=True)
        self.assertIsNone(qa["auto_quote_spans"][0][2])
        rows = [
            _seg("The note read:"),
            _seg("First line.", "SPOKEN"),
            _seg("Second line.", "SPOKEN"),
            _seg("Stop now!", "NARRATOR"),
            _seg("she yelled."),
        ]
        rep = pq.validate_segment_quality(src, rows, qa, auto_quote_roles=True)
        self.assertFalse(rep["passed"])
        self.assertEqual(4, rep["findings"][0]["entry_number"])

    def test_4168_cross_chunk_before_prefix_allows_inline_read_letter_as_narrator(self):
        src = '"Hello there."'
        qa = pq.analyze_outer_quote_regions(
            src, auto_quote_roles=pq.GROUNDED_AUTO_QUOTE_ROLES, previous_tail="He read:"
        )
        self.assertEqual([(0, 13, None)], qa["auto_quote_spans"])
        self.assertTrue(
            pq.validate_segment_quality(src, [_seg(src)], qa, auto_quote_roles=pq.GROUNDED_AUTO_QUOTE_ROLES)["passed"]
        )

    def test_5928_5932_5938_ordinary_checkpoint_end_system_analysis_boundaries(self):
        # 5928: omitted system_analysis defaults to None (never raises AttributeError on mismatching SYSTEM row).
        self.assertIsNone(
            pq._get_ordinary_checkpoint_end([_seg("Nope.", "SYSTEM")], 0, "Different.")
        )
        # 5932: system checkpoint fallback succeeds when word checkpoint returns None.
        src_5932 = "He paused! [Level Up!]"
        rows_5932 = [_seg("He paused."), _seg("[Level Up!]", "SYSTEM")]
        qa_5932 = pq.analyze_outer_quote_regions(src_5932, auto_quote_roles=False)
        self.assertEqual(2, pq._get_ordinary_checkpoint_end(rows_5932, 0, src_5932, system_analysis=qa_5932))
        self.assertTrue(
            pq._matches_exact_completed_prefix(
                rows_5932, [src_5932, "Next."], 1, auto_quote_roles=False, model_system=True
            )
        )
        # 5938: system_analysis=None keeps model_system=False so split SYSTEM continuation is rejected.
        src_5938 = "Quest: “Level up now!”"
        rows_5938 = [
            _seg("Quest: Level", "SYSTEM", source_label="Quest"),
            _seg("up now!", "SYSTEM", source_label="Quest"),
        ]
        self.assertIsNone(
            pq._get_ordinary_checkpoint_end(rows_5938, 0, src_5938, system_analysis=None)
        )

    def test_6502_zero_word_source_label_mismatch_uses_value_equality_not_identity(self):
        t_a = "…！"
        t_b1 = "".join(["…", "？"])
        t_b2 = "".join(["…", "？"])
        self.assertIsNot(t_b1, t_b2)
        self.assertEqual(t_b1, t_b2)
        mismatch, _ = pq._get_source_label_mismatch(
            [_seg(t_b2, "SPOKEN", source_label="Nia")],
            [
                {"type": "SPOKEN", "text": t_a, "source_label": "Rin"},
                {"type": "SPOKEN", "text": t_b1, "source_label": "Nia"},
            ],
        )
        self.assertIsNone(mismatch)

    def test_8124_truthy_quote_analysis_without_regions_still_enforces_source_label_mismatch(self):
        src = '“Hello.”'
        rep = pq.validate_segment_quality(
            src,
            [_seg("Hello.", "SPOKEN", source_label="Rin")],
            {"system_unverified_rows": []},
        )
        self.assertFalse(rep["passed"])
        self.assertIn("quote_region_misclassified", [f["code"] for f in rep["findings"]])

    def test_4946_and_r3_n2_multiline_letter_region_advances_cursor_past_repeated_tail(self):
        # Kills R3_F1_4946_tail_zero (start=0 instead of end) and verifies R3-N2 (repeated final line after word 6).
        src_early = 'Tail. The note read:\n\n“One two three four five six.\n\n“Tail.”\n\n“Outside!” she yelled.'
        lr_early = pq._get_reopened_letter_ranges(src_early)
        regions_early = [
            {"type": "NARRATOR", "text": "Tail. The note read:"},
            {"type": "SPOKEN", "text": "One two three four five six.\n\nTail."},
            {"type": "SPOKEN", "text": "Outside!"},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        outside_early = pq._get_narrator_outside_with_letters(src_early, regions_early, lr_early)
        self.assertEqual(
            ["Tail. The note read: One two three four five six.\n\nTail.", "she yelled."],
            outside_early,
        )
        # R3-N2: pre-merged multi-line SPOKEN region whose final line repeats an earlier line after word 6.
        src_n2 = 'The note read:\n\n“One two three four five six. Alpha.\n\n“Secret!\n\n“Alpha.”\n\n“Secret!” she yelled.'
        lr_n2 = pq._get_reopened_letter_ranges(src_n2)
        regions_n2 = [
            {"type": "NARRATOR", "text": "The note read:"},
            {"type": "SPOKEN", "text": "One two three four five six. Alpha.\n\nSecret!\n\nAlpha."},
            {"type": "SPOKEN", "text": "Secret!"},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        outside_n2 = pq._get_narrator_outside_with_letters(src_n2, regions_n2, lr_n2)
        self.assertEqual(
            ["The note read: One two three four five six. Alpha.\n\nSecret!\n\nAlpha.", "she yelled."],
            outside_n2,
        )

    def test_phase2_hf_survivor_kills_multiline_ranges_types_and_combining_compaction(self):
        # 4975 (#68 < -> is not, #95 end - placed[0] -> end >> placed[0]): >256-char region where diff == len.
        big_word = "a" * 260
        src_256 = f'The note read:\n\n“{big_word}\nDup!”\n\n“Dup!” she yelled.'
        lr_256 = pq._get_reopened_letter_ranges(src_256)
        t_256 = f"{big_word}\nDup!"
        regs_256 = [
            {"type": "NARRATOR", "text": "The note read:"},
            {"type": "SPOKEN", "text": t_256},
            {"type": "SPOKEN", "text": "Dup!"},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        self.assertEqual(
            [f"The note read: {t_256}", "she yelled."],
            pq._get_narrator_outside_with_letters(src_256, regs_256, lr_256),
        )
        # 4975 (< -> !=): end - placed[0] > len(text.strip()) when source has extra internal spaces.
        src_gt = 'The note read:\n\n“One   two\nDup!”\n\n“Dup!” she yelled.'
        lr_gt = pq._get_reopened_letter_ranges(src_gt)
        regs_gt = [
            {"type": "NARRATOR", "text": "The note read:"},
            {"type": "SPOKEN", "text": "One two\nDup!"},
            {"type": "SPOKEN", "text": "Dup!"},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        self.assertEqual(
            ["The note read: One two\nDup!", "she yelled."],
            pq._get_narrator_outside_with_letters(src_gt, regs_gt, lr_gt),
        )
        # 4976 (splitlines()[1:] -> [2:]): single-newline synthetic region over reopened letter (index 1 is 'Secret!').
        src_1nl = 'The note read:\n\n“One two three four five six. Alpha.\n\n“Secret!\n\n“Alpha.”\n\n“Secret!” she yelled.'
        lr_1nl = pq._get_reopened_letter_ranges(src_1nl)
        regs_1nl = [
            {"type": "NARRATOR", "text": "The note read:"},
            {"type": "SPOKEN", "text": "One two three four five six. Alpha.\nSecret!\nAlpha."},
            {"type": "SPOKEN", "text": "Secret!"},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        self.assertEqual(
            ["The note read: One two three four five six. Alpha.\nSecret!\nAlpha.", "she yelled."],
            pq._get_narrator_outside_with_letters(src_1nl, regs_1nl, lr_1nl),
        )
        # 4976 (splitlines()[1:] -> [0:] / [:]): line 0 repeats outside the letter (with reopened quote so diff < len).
        src_0 = 'The note read:\n\n“One two three four five six.\n\n“End.”\n\n“One two three four five six.” she yelled.'
        lr_0 = pq._get_reopened_letter_ranges(src_0)
        regs_0 = [
            {"type": "NARRATOR", "text": "The note read:"},
            {"type": "SPOKEN", "text": "One two three four five six.\nEnd."},
            {"type": "SPOKEN", "text": "One two three four five six."},
            {"type": "NARRATOR", "text": "she yelled."},
        ]
        self.assertEqual(
            ["The note read: One two three four five six.\nEnd.", "she yelled."],
            pq._get_narrator_outside_with_letters(src_0, regs_0, lr_0),
        )
        # 4983 & 4984 (== "NARRATOR"/"SPOKEN" -> is): non-interned type strings.
        nar_ni = "".join(["NAR", "RATOR"])
        spk_ni = "".join(["SPO", "KEN"])
        self.assertIsNot(nar_ni, "NARRATOR")
        self.assertIsNot(spk_ni, "SPOKEN")
        regs_ni = [
            {"type": nar_ni, "text": "The note read:"},
            {"type": spk_ni, "text": "One two three four five six.\nEnd."},
            {"type": spk_ni, "text": "One two three four five six."},
            {"type": nar_ni, "text": "she yelled."},
        ]
        self.assertEqual(
            ["The note read: One two three four five six.\nEnd.", "she yelled."],
            pq._get_narrator_outside_with_letters(src_0, regs_ni, lr_0),
        )
        # 5193 & 5195 (== "SPOKEN" -> >= "SPOKEN" / is "SPOKEN"): SYSTEM with model_system=False and non-interned SPOKEN.
        src_sys = 'The note read:\n\n“First line.\n\n“Second line.”'
        qa_sys = pq.analyze_outer_quote_regions(src_sys, auto_quote_roles=False)
        f_sys_plain, _ = pq._quote_region_findings(
            src_sys,
            [{"type": "SYSTEM", "text": "The note read:\n\nFirst line.\n\nSecond line."}],
            qa_sys,
            model_system=False,
        )
        self.assertEqual([], f_sys_plain)
        f_sys_marks, _ = pq._quote_region_findings(
            src_sys,
            [{"type": "SYSTEM", "text": 'The note read:\n\n“First line.\n\n“Second line.”'}],
            qa_sys,
            model_system=False,
        )
        self.assertEqual([], f_sys_marks)
        f_spk_ni, _ = pq._quote_region_findings(
            src_sys,
            [{"type": spk_ni, "text": 'The note read:\n\n“First line.\n\n“Second line.”'}],
            qa_sys,
            model_system=False,
        )
        self.assertIn("mixed_quote_region", [f["code"] for f in f_spk_ni])
        # 6532 (len(bucket) > 1 -> >= 1 / > 0 / > -1 / dropped): single 0-word bucket accepts differing punctuation text.
        m_6532, _ = pq._get_source_label_mismatch(
            [_seg("…", "SPOKEN", source_label="Rin")],
            [{"type": "SPOKEN", "text": "…！", "source_label": "Rin"}],
        )
        self.assertIsNone(m_6532)
        # 9044 & 9051 (_build_combining_mark_chars): verify compact range merging and singleton emission.
        self.assertTrue(pq._COMBINING_MARK_CHARS.startswith("\u0300-\u036f"))
        self.assertNotIn("\u05bf-\u05bf", pq._COMBINING_MARK_CHARS)
        self.assertLess(len(pq._COMBINING_MARK_CHARS), 1000)


if __name__ == "__main__":
    unittest.main()
