"""Focused regressions for Drain Mode lane DR-TurnSlip (#4766, #4867, #4868, #4869).

All passages are synthetic.
"""
import copy
import unittest

import lilia_turn_slip as slips
from tests import test_lilia_turn_slip as pages


class FixpointSplitRepairTests(pages.PageCase):
    """#4766: split-paragraph repairs converge in a single pass when earlier turns depend on later ones."""

    REPRO_PAGE = (
        "“Come,” he said, “quickly!” Olaf went on packing. "
        "“Stay,” he said, “still,” said Olaf quietly, “please.”\n"
    )

    def test_dependent_earlier_split_converges_in_one_plan_and_one_repair_call(self):
        page = pages.SplitRepairTests.GENDERS + self.REPRO_PAGE
        spoken = pages.SplitRepairTests.KNOWN + ["NITA", "OLAF", "NITA", "OLAF", "OLAF"]
        entries = pages.get_page_entries(page)
        speakers = pages.get_speakers(entries, spoken)
        before = copy.deepcopy(speakers)

        plan = slips.build_recheck_plan(entries, speakers, page, asks=False)
        self.assertEqual(before, speakers)
        self.assertEqual({12: "OLAF", 16: "OLAF"}, plan["repairs"])
        after = plan["found"]["speakers"]
        self.assertEqual({}, slips.build_recheck_plan(entries, after, page, asks=False)["repairs"])

        # Direct get_split_repairs call converges identically without mutating found["speakers"].
        record, found, _ = self.build(page, spoken)
        found_before = copy.deepcopy(found["speakers"])
        direct = slips.get_split_repairs(record, found)
        self.assertEqual(found_before, found["speakers"])
        self.assertEqual({12: "OLAF", 16: "OLAF"}, direct)

    def test_two_step_cascade_across_paragraphs_converges_with_aliases_and_narrator(self):
        # Pass 1 repairs p2 ("Stay," from OLAF to MARA via "said Mara"), raising OLAF's "he" ratio
        # past 2:1 (2 "he", 0 "she").
        # Pass 2 then repairs p1 ("Come," from ILSE to OLAF via "he said"), which requires BOTH
        # alias_groups (("ILSE", "NITA")) AND narrator="NITA" to remain intact on pass 2 so that
        # ILSE resolves as the first-person teller (ruling out "he said" for ILSE).
        he_lines = "".join(f"“He line {n},” he said.\n\nA pause.\n\n" for n in range(2))
        she_lines = "".join(f"“She line {n},” she said.\n\nA pause.\n\n" for n in range(2))
        p1 = "“Come,” he said, “now.”\n\nA pause.\n\n"
        p2 = "“Stay,” she said, “still,” said Mara, “please.”\n"
        page = he_lines + she_lines + p1 + p2
        spoken = ["OLAF", "OLAF"] + ["MARA", "MARA"] + ["ILSE", "OLAF"] + ["OLAF", "MARA", "MARA"]
        entries = pages.get_page_entries(page)
        speakers = pages.get_speakers(entries, spoken)
        aliases = (("ILSE", "NITA"),)
        spoken_idx = [i for i, e in enumerate(entries) if e["type"] == "SPOKEN"]

        plan = slips.build_recheck_plan(
            entries, speakers, page, alias_groups=aliases, narrator="NITA", asks=False
        )
        self.assertEqual({spoken_idx[4]: "OLAF", spoken_idx[6]: "MARA"}, plan["repairs"])
        self.assertEqual({}, slips.build_recheck_plan(
            entries, plan["found"]["speakers"], page, alias_groups=aliases, narrator="NITA", asks=False
        )["repairs"])

        # Direct get_split_repairs preserves alias_groups and narrator across passes.
        record = slips.build_page(entries, page)
        found = slips.find_turn_slips(record, list(speakers), alias_groups=aliases, narrator="NITA")
        self.assertEqual({spoken_idx[4]: "OLAF", spoken_idx[6]: "MARA"}, slips.get_split_repairs(record, found))


class AlternatingRunSliceTests(pages.PageCase):
    """#4867: build_slices extends across untagged alternating two-speaker runs."""

    def test_six_line_flipped_untagged_run_after_anchor_builds_one_slice_and_accepts_repair(self):
        # Anchor at 0 (NITA), bounce at (0, 1), then 6 untagged alternating lines flipped from truth.
        page = pages.SliceTests.get_exchange(7, {0: "Nita"})
        spoken = ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        truth = ["NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA"]
        record, found, indexes = self.build(page, spoken)

        slices = slips.build_slices(record, found)
        self.assertEqual(1, len(slices))
        piece = slices[0]
        self.assertEqual((0, 6), (piece["left"], piece["right"]))
        self.assertEqual(indexes, piece["targets"])

        after = slips.get_checked_speakers(record, found, piece, truth, ("NITA", "OLAF"))
        self.assertIsNot(found, after)
        self.assertEqual(0, slips.count_contradictions(record, after, piece))
        self.assertEqual(truth, [after["speakers"][i] for i in indexes])

    def test_flipped_untagged_run_before_trailing_anchor_extends_left(self):
        # 6 untagged alternating lines before a trailing anchor at 6 (OLAF) that bounces with 5.
        page = pages.SliceTests.get_exchange(7, {6: "Olaf"})
        spoken = ["NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "OLAF"]
        truth = ["OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)

        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 6), (piece["left"], piece["right"]))
        self.assertEqual(indexes, piece["targets"])

        after = slips.get_checked_speakers(record, found, piece, truth, ("NITA", "OLAF"))
        self.assertIsNot(found, after)
        self.assertEqual(0, slips.count_contradictions(record, after, piece))
        self.assertEqual(truth, [after["speakers"][i] for i in indexes])

    def test_tag_seeded_flipped_untagged_run_extends_to_chain_end(self):
        # Wrong tag on line 0 only (no initial bounce), followed by 6 untagged alternating lines.
        page = pages.SliceTests.get_exchange(7, {0: "Nita"})
        spoken = ["OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        truth = ["NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA"]
        record, found, indexes = self.build(page, spoken)

        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes, piece["targets"])
        after = slips.get_checked_speakers(record, found, piece, truth, ("NITA", "OLAF"))
        self.assertIsNot(found, after)
        self.assertEqual(0, slips.count_contradictions(record, after, piece))

    def test_extension_stops_at_next_anchor_and_excludes_it_from_targets(self):
        # Right extension stops at clean anchor 7 (NITA) and excludes it from targets.
        page = pages.SliceTests.get_exchange(9, {0: "Nita", 7: "Nita"})
        spoken = ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)

        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 7), (piece["left"], piece["right"]))
        self.assertEqual(indexes[:7], piece["targets"])

        # Left extension stops at clean anchor 1 (OLAF) and excludes it from targets.
        page = pages.SliceTests.get_exchange(9, {1: "Olaf", 7: "Nita"})
        spoken = ["NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual((1, 8), (piece["left"], piece["right"]))
        self.assertEqual(indexes[2:], piece["targets"])

    def test_two_bounces_across_short_alternating_run_merge_into_one_slice(self):
        # Bounces at (1, 2) and (10, 11) with untagged alternating lines between merge cleanly.
        page = pages.SliceTests.get_exchange(14)
        spoken = ["NITA", "OLAF", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 13), (piece["left"], piece["right"]))
        self.assertEqual(indexes, piece["targets"])

    def test_extension_respects_max_units_and_prefers_nearer_anchor(self):
        # 30-line untagged alternating run with an anchor at 0, bounce at (8, 9), chain end at 29.
        # Symmetric extension reaches anchor 0 first, then fills up to MAX_UNITS (24).
        page = pages.SliceTests.get_exchange(30, {0: "Nita"})
        spoken = [("NITA", "OLAF")[n % 2] for n in range(9)] + [("NITA", "OLAF")[(n + 1) % 2] for n in range(9, 30)]
        record, found, indexes = self.build(page, spoken)

        piece, = slips.build_slices(record, found)
        self.assertEqual(0, piece["left"])
        self.assertEqual(slips.MAX_UNITS, piece["right"] - piece["left"] + 1)
        self.assertLessEqual(len(piece["targets"]), slips.MAX_UNITS)

    def test_two_far_bounces_in_long_alternating_run_do_not_overlap_excessively(self):
        # 30 untagged lines: bounce at (1, 2) and bounce at (27, 28), alternating between them.
        page = pages.SliceTests.get_exchange(30)
        spoken = []
        who = 0
        for n in range(30):
            who = who if n in (2, 28) else 1 - who
            spoken.append(("NITA", "OLAF")[who])
        record, found, indexes = self.build(page, spoken)

        slices = slips.build_slices(record, found)
        self.assertEqual(2, len(slices))
        self.assertEqual((0, 23), (slices[0]["left"], slices[0]["right"]))
        self.assertEqual((24, 29), (slices[1]["left"], slices[1]["right"]))
        for piece in slices:
            self.assertLessEqual(piece["right"] - piece["left"] + 1, slips.MAX_UNITS)

    def test_extension_stops_at_non_alternating_narration_tags_and_settled_lines(self):
        # Non-anchor gender tag ("she said") stops extension at unit 4 (unit 5 is tagged).
        lines = [f"“Line {n}.”" for n in range(9)]
        lines[0] = "“Line 0,” said Nita."
        lines[5] = "“Line 5,” she said."
        page = pages.SplitRepairTests.GENDERS + "\n\n".join(lines) + "\n"
        spoken = pages.SplitRepairTests.KNOWN + ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[6:11], piece["targets"])

        # Leading narration on unit 5 breaks bounce adjacency and stops extension at unit 4.
        lines = [f"“Line {n}.”" for n in range(9)]
        lines[0] = "“Line 0,” said Nita."
        lines[5] = "She looked up. “Line 5.”"
        page = "\n\n".join(lines) + "\n"
        spoken = ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])

        # A settled line (e.g. user-edited) stops extension before it.
        page = pages.SliceTests.get_exchange(9, {0: "Nita"})
        record, found, indexes = self.build(page, spoken, settled={5})
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])

        # A third speaker stops two-speaker alternation at unit 4.
        spoken_three = ["NITA", "NITA", "OLAF", "NITA", "OLAF", "PETER", "OLAF", "NITA", "OLAF"]
        record, found, indexes = self.build(page, spoken_three)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])

        # A long narrative tail (> BEAT_WORDS) on unit 4 breaks bounce adjacency to unit 5.
        lines = [f"“Line {n}.”" for n in range(9)]
        lines[0] = "“Line 0,” said Nita."
        lines[4] = "“Line 4.” " + " ".join(["quiet"] * 9) + "."
        page = "\n\n".join(lines) + "\n"
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])

        # An unclosed quotation on unit 4 breaks bounce adjacency to unit 5.
        lines = [f"“Line {n}.”" for n in range(9)]
        lines[0] = "“Line 0,” said Nita."
        lines[4] = "“Line 4."
        page = "\n\n".join(lines) + "\n"
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])

    def test_clamped_second_run_reclaims_budget_for_right_extension(self):
        # 44-line exchange: anchor at 0, bounce at (1, 2) fills [0, 23], bounce at (26, 27)
        # has 17 remaining untagged alternating lines (27..43) so [24, 43] fits inside MAX_UNITS (24).
        # Clamping left at 24 must reclaim that budget so the right side is not truncated at 38.
        page = pages.SliceTests.get_exchange(44, {0: "Nita"})
        spoken = (
            ["NITA", "OLAF"]
            + [("OLAF", "NITA")[(n - 2) % 2] for n in range(2, 27)]
            + [("OLAF", "NITA")[(n - 27) % 2] for n in range(27, 44)]
        )
        truth_tail = ["OLAF", "NITA", "OLAF"] + [("NITA", "OLAF")[(n - 27) % 2] for n in range(27, 44)]

        record, found, indexes = self.build(page, spoken)
        slices = slips.build_slices(record, found)
        self.assertEqual(2, len(slices))
        self.assertEqual((0, 23), (slices[0]["left"], slices[0]["right"]))
        self.assertEqual((24, 43), (slices[1]["left"], slices[1]["right"]))
        self.assertEqual(indexes[24:], slices[1]["targets"])

        after = slips.get_checked_speakers(record, found, slices[1], truth_tail, ("NITA", "OLAF"))
        self.assertIsNot(found, after)
        self.assertEqual(0, slips.count_contradictions(record, after, slices[1]))

        # When base_left (26) > min_left (24), left still extends down to 24 without crossing into [0, 23]
        # and right uses the remaining budget up to 47 (24 units total).
        page48 = pages.SliceTests.get_exchange(48, {0: "Nita"})
        spoken48 = (
            ["NITA", "OLAF"]
            + [("OLAF", "NITA")[(n - 2) % 2] for n in range(2, 29)]
            + [("OLAF", "NITA")[(n - 29) % 2] for n in range(29, 48)]
        )
        record48, found48, _ = self.build(page48, spoken48)
        slices48 = slips.build_slices(record48, found48)
        self.assertEqual([(0, 23), (24, 47)], [(piece["left"], piece["right"]) for piece in slices48])

    def test_extension_stops_at_split_paragraphs_unknown_speakers_and_likely_tags(self):
        # Multi-quotation same-speaker paragraph continues extension; unseeded two-speaker paragraph stops it.
        lines = [f"“Line {n}.”" for n in range(9)]
        lines[0] = "“Line 0,” said Nita."
        lines[5] = "“Line 5a.” " + " ".join(["quiet"] * 9) + ". “Line 5b.”"
        page = "\n\n".join(lines) + "\n"
        spoken_same = ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "NITA", "OLAF", "NITA", "OLAF"]
        record, found, _ = self.build(page, spoken_same)
        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 8), (piece["left"], piece["right"]))

        # Test both parities before unit 5 so set iteration order cannot mask a split-speaker unit.
        for head_tag, split_spoken in (
            ("Nita", ["NITA", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA"]),
            ("Olaf", ["OLAF", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]),
        ):
            lines_sp = list(lines)
            lines_sp[0] = f"“Line 0,” said {head_tag}."
            record, found, _ = self.build("\n\n".join(lines_sp) + "\n", split_spoken)
            piece, = slips.build_slices(record, found)
            self.assertEqual((0, 4), (piece["left"], piece["right"]))

        # An UNKNOWN speaker at the base edge cannot seed two-speaker alternation.
        page_plain = pages.SliceTests.get_exchange(9, {0: "Nita"})
        spoken_unknown = ["NITA", "NITA", "UNKNOWN", "NITA", "UNKNOWN", "NITA", "UNKNOWN", "NITA", "UNKNOWN"]
        record, found, _ = self.build(page_plain, spoken_unknown)
        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 3), (piece["left"], piece["right"]))

        # A non-anchor likely-speaker action paragraph (tag is None, likely is "Nita") stops extension.
        lines_likely = [f"“Line {n}.”" for n in range(9)]
        lines_likely[0] = "“Line 0,” said Olaf."
        lines_likely[5] = "“Line 5!” Nita began to pack."
        page_likely = "\n\n".join(lines_likely) + "\n"
        spoken_likely = ["OLAF", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA", "OLAF", "NITA"]
        record, found, indexes = self.build(page_likely, spoken_likely)
        self.assertNotIn(indexes[5], found["anchors"])
        piece, = slips.build_slices(record, found)
        self.assertEqual((0, 4), (piece["left"], piece["right"]))


class CheckedSpeakersGuardTests(pages.PageCase):
    """#4868: get_checked_speakers rejects new tag cues or new bounces on previously clean anchors."""

    def test_rejects_answer_that_creates_bounce_on_previously_clean_anchor(self):
        # Mirrors the real anchor-bounce failure shape:
        # 0: anchor OLAF (clean, no bounce)
        # 1: PETER (untagged, clean)
        # 2..5: OLAF repeated (4 bounce contradictions)
        # 6: anchor NITA (clean, no bounce)
        # Trial assigns 1 -> OLAF (new bounce on clean anchor 0!) and alternates 2..5 -> NITA/PETER/NITA/PETER.
        # Contradictions drop from 4 to 2, yet the edit corrupts clean anchor 0 and must be rejected.
        page = pages.SliceTests.get_exchange(7, {0: "Olaf", 6: "Nita"})
        spoken = ["OLAF", "PETER", "OLAF", "OLAF", "OLAF", "OLAF", "NITA"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[1:6], piece["targets"])
        self.assertEqual(4, slips.count_contradictions(record, found, piece))

        bad_answer = ["OLAF", "NITA", "PETER", "NITA", "PETER"]
        after_bad = slips.get_checked_speakers(record, found, piece, bad_answer, ("OLAF", "NITA", "PETER"))
        self.assertIs(found, after_bad)

        good_answer = ["PETER", "OLAF", "NITA", "OLAF", "PETER"]
        after_good = slips.get_checked_speakers(record, found, piece, good_answer, ("OLAF", "NITA", "PETER"))
        self.assertIsNot(found, after_good)
        self.assertEqual(0, slips.count_contradictions(record, after_good, piece))

    def test_rejects_answer_that_creates_bounce_on_trailing_clean_anchor(self):
        page = pages.SliceTests.get_exchange(7, {0: "Nita", 6: "Olaf"})
        spoken = ["NITA", "OLAF", "OLAF", "OLAF", "OLAF", "PETER", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[1:6], piece["targets"])

        bad_answer = ["PETER", "NITA", "PETER", "NITA", "OLAF"]
        self.assertIs(found, slips.get_checked_speakers(record, found, piece, bad_answer, ("OLAF", "NITA", "PETER")))

    def test_rejects_answer_that_introduces_new_tag_contradiction_in_window(self):
        # Line 1 has "he said" (matches OLAF, bounces with 2, 3, 4 -> 4 contradictions).
        # Assigning [1, 2, 3, 4] -> [NITA, OLAF, NITA, OLAF] drops total contradictions from 4 to 1,
        # but introduces a brand-new "tag" contradiction on line 1 ("he said" vs NITA).
        lines = ["“Line 0.”", "“Line 1,” he said.", "“Line 2.”", "“Line 3.”", "“Line 4.”"]
        page = pages.SplitRepairTests.GENDERS + "\n\n".join(lines) + "\n"
        spoken = pages.SplitRepairTests.KNOWN + ["NITA", "OLAF", "OLAF", "OLAF", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[6:], piece["targets"])
        self.assertEqual(4, slips.count_contradictions(record, found, piece))

        bad_answer = ["OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        # Actually put NITA on line 1 ("he said") and OLAF on line 0: 0=OLAF, 1=NITA (tag!), 2=OLAF, 3=NITA, 4=OLAF.
        # Total cues drop from 4 (bounces on 1..4) to 1 (tag on 1), must be rejected.
        self.assertIs(found, slips.get_checked_speakers(record, found, piece, bad_answer, ("NITA", "OLAF", "PETER")))

        good_answer = ["NITA", "OLAF", "NITA", "OLAF", "NITA"]
        after = slips.get_checked_speakers(record, found, piece, good_answer, ("NITA", "OLAF", "PETER"))
        self.assertIsNot(found, after)
        self.assertEqual(0, slips.count_contradictions(record, after, piece))

    def test_accepts_answer_when_anchor_already_had_bounce_before_edit(self):
        # Anchor at 0 ALREADY had a bounce before the edit (0=OLAF, 1=OLAF, 2=OLAF, 3=OLAF).
        # An answer that fixes 2..3 (dropping contradictions from 4 to 2 while keeping the pre-existing
        # bounce on 0) is not introducing a NEW bounce on a clean anchor.
        page = pages.SliceTests.get_exchange(5, {0: "Olaf", 4: "Nita"})
        spoken = ["OLAF", "OLAF", "OLAF", "OLAF", "NITA"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertIn("bounce", found["cues"].get(indexes[0], ()))

        partial = ["OLAF", "OLAF", "NITA", "PETER"]
        after = slips.get_checked_speakers(record, found, piece, partial, ("OLAF", "NITA", "PETER"))
        self.assertIsNot(found, after)
        self.assertEqual(2, slips.count_contradictions(record, after, piece))

    def test_accepts_answer_when_tag_contradiction_already_existed_before_edit(self):
        # Line 1 ALREADY has a "tag" contradiction ("he said" on NITA) plus bounces on 2..4.
        # Clearing the bounces while leaving line 1's pre-existing "tag" untouched is allowed.
        lines = ["“Line 0.”", "“Line 1,” he said.", "“Line 2.”", "“Line 3.”", "“Line 4.”"]
        page = pages.SplitRepairTests.GENDERS + "\n\n".join(lines) + "\n"
        spoken = pages.SplitRepairTests.KNOWN + ["OLAF", "NITA", "OLAF", "OLAF", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertIn("tag", found["cues"].get(indexes[7], ()))
        self.assertEqual(4, slips.count_contradictions(record, found, piece))

        answer = ["OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        after = slips.get_checked_speakers(record, found, piece, answer, ("NITA", "OLAF", "PETER"))
        self.assertIsNot(found, after)
        self.assertEqual(1, slips.count_contradictions(record, after, piece))

    def test_accepts_fixing_wrong_tag_beside_untagged_same_speaker_line(self):
        # Line 1 ("said Olaf") was misattributed to NITA beside untagged OLAF on line 0.
        # Fixing line 1 to OLAF turns line 1 into an anchor in `after` that bounces with line 0,
        # while dropping total contradictions from 4 to 2. Because line 1 was not in before["anchors"],
        # the repair must be accepted.
        page = (
            "“Line 0.”\n\n"
            "“Line 1,” said Olaf.\n\n"
            "“Line 2.”\n\n"
            "“Line 3.”\n\n"
            "“Line 4.”\n"
        )
        spoken = ["OLAF", "NITA", "OLAF", "OLAF", "OLAF"]
        record, found, indexes = self.build(page, spoken)
        self.assertNotIn(indexes[1], found["anchors"])
        piece, = slips.build_slices(record, found)

        answer = ["OLAF", "OLAF", "NITA", "OLAF", "NITA"]
        after = slips.get_checked_speakers(record, found, piece, answer, ("OLAF", "NITA"))
        self.assertIsNot(found, after)
        self.assertIn(indexes[1], after["anchors"])
        self.assertEqual(2, slips.count_contradictions(record, after, piece))


class LongTrailingTagParaSplitTests(pages.PageCase):
    """#4869: find_turn_slips flags para_split across a single long trailing-tag sentence."""

    def test_single_trailing_tag_clause_flags_para_split_up_to_cap(self):
        # 11-word single trailing-tag clause (verb-first and name-first).
        verb_first = (
            "“There is something strange here,” said he, more moved than anyone had ever seen before. "
            "“What do you make of it?”\n"
        )
        name_first = (
            "“There is something strange here,” Olaf said, more moved than anyone had ever seen before. "
            "“What do you make of it?”\n"
        )
        for page in (verb_first, name_first):
            with self.subTest(page=page[:45]):
                self.assertEqual([["para_split"], ["para_split"]], self.get_cues(page, ["OLAF", "NITA"]))
                # Free auto-repair still stays strictly <= BEAT_WORDS and comma-joined.
                self.assertEqual(["OLAF", "NITA"], self.get_repaired(page, ["OLAF", "NITA"]))

    def test_trailing_tag_clause_boundary_at_tag_beat_words(self):
        # Exact boundary at TAG_BEAT_WORDS (24) vs 25 words.
        for total_words, expected in ((24, ["para_split"]), (25, [])):
            # "said Olaf" = 2 words, filler = total_words - 2 words.
            filler = " ".join(["quietly"] * (total_words - 2))
            page = f"“One,” said Olaf, {filler}. “Two.”\n"
            with self.subTest(total_words=total_words):
                self.assertEqual([expected, expected], self.get_cues(page, ["OLAF", "NITA"]))

    def test_multi_sentence_beat_and_other_speaker_tag_do_not_flag_para_split(self):
        # Free-standing narration > 8 words (rest is None) still does not flag.
        free_beat = "“One.” " + " ".join(["quiet"] * 9) + ". “Two.”\n"
        self.assertEqual([[], []], self.get_cues(free_beat, ["OLAF", "NITA"]))

        # Trailing tag followed by a second sentence of narration (> 8 words total) does not flag.
        two_sentences = "“One,” said Olaf softly. The wind rattled every shutter along the hall. “Two.”\n"
        self.assertEqual([[], []], self.get_cues(two_sentences, ["OLAF", "NITA"]))

        # Long trailing tag where another named speaker speaks (_OTHER_SPEAKS) without comma-and does not flag.
        other_named = (
            "“Stay here,” said Nita quietly while Olaf interposed loudly from the hall. “Never.”\n"
        )
        self.assertEqual([[], []], self.get_cues(other_named, ["NITA", "OLAF"]))

        # Long trailing tag with a pronoun lead-in speech tag (_TAG_BEFORE) without comma-and does not flag.
        other_pronoun = (
            "“Stay here,” said Nita to the boy standing near the door when he answered, “Never.”\n"
        )
        self.assertEqual([[], []], self.get_cues(other_pronoun, ["NITA", "OLAF"]))

        # Compound clause (", and ...", ", but ...", or "; <word>") after trailing tag does not flag.
        for compound in (
            "“Wait,” said Olaf, and from the doorway there came a sudden loud shout. “Stop!”\n",
            "“Wait,” said Olaf, but a dark figure stepped forward from the shadow. “Stop!”\n",
            "“Wait,” said Olaf; a dark figure stepped forward from the shadow. “Stop!”\n",
        ):
            with self.subTest(compound=compound[:40]):
                self.assertEqual([[], []], self.get_cues(compound, ["OLAF", "NITA"]))

        # A trailing semicolon right before the second quotation (no second narrative clause) still flags.
        semi_end = (
            "“Wait here,” said Olaf, looking toward the open window at the end of the hall; “it is late.”\n"
        )
        self.assertEqual([["para_split"], ["para_split"]], self.get_cues(semi_end, ["OLAF", "NITA"]))

        # Quote-edge dash still suppresses para_split even with a long trailing tag.
        dashed = (
            "“Wait here,” said Olaf, more moved than anyone in the house had seen, “—Never!”\n"
        )
        self.assertEqual([[], []], self.get_cues(dashed, ["OLAF", "NITA"]))


if __name__ == "__main__":
    unittest.main()
