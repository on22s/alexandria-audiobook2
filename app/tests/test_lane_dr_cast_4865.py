"""Regression and property tests for Cast-in-Parts unclosed group alias leaks (#4865).

All sentences and character names are synthetic.
"""

import unittest

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import paul_cast_identity
import paul_cast_parsing
from speaker_identity import get_speaker_identity_key as get_key
from tests.test_cast_identity_graph import build_parts, build_whole, get_groups, is_one_row, write_text
from tests.test_issue_4630_4594_4622_4626_cast_core import CROWD, GUARD, TALL, UNSPACED, WITH_CROWD, get_rows


BOOK_4865 = "Toby passed the guard. The tall man nodded. The crowd roared. Thecrowd cheered."


class Issue4865UnclosedGroupAliasTests(unittest.TestCase):
    """Reverse/forward part order, description leads, name aliases, and punctuation variants (#4865)."""

    def test_reverse_order_thecrowd_before_toby_drops_crowd_alias(self):
        cast, _, _, report = build_parts(
            [[(UNSPACED, [CROWD, TALL])], [("TOBY", [UNSPACED])]],
            BOOK_4865,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

    def test_forward_reverse_and_intervening_window_parity(self):
        for windows in (
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, TALL])]],
            [[(UNSPACED, [CROWD, TALL])], [("TOBY", [UNSPACED])]],
            [[("TOBY", [UNSPACED]), (UNSPACED, [CROWD, TALL])]],
            [[(UNSPACED, [CROWD, TALL]), ("TOBY", [UNSPACED])]],
        ):
            with self.subTest(windows=windows):
                cast, dropped, _, report = build_parts(windows, BOOK_4865)
                self.assertEqual({"completed"}, {w["status"] for w in report})
                self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))
                if windows == [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, TALL])]]:
                    self.assertIn((UNSPACED, "TOBY", paul_cast_parsing._SEPARATE_SPEAKER_REASON), dropped)

        gap_cast, _, _, gap_report = build_parts(
            [[(UNSPACED, [CROWD, TALL])], [("MILES", [])], [("TOBY", [UNSPACED])]],
            WITH_CROWD,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in gap_report])
        self.assertEqual([("MILES",), (CROWD,), ("TOBY",)], get_rows(gap_cast))

        # Whole-book build keeps TOBY separate from THECROWD and THE TALL MAN in both row orders.
        for rows in (
            [(UNSPACED, [CROWD, TALL]), ("TOBY", [UNSPACED])],
            [("TOBY", [UNSPACED]), (UNSPACED, [CROWD, TALL])],
        ):
            with self.subTest(whole_rows=rows):
                whole_cast, _ = build_whole(rows, BOOK_4865)
                self.assertFalse(is_one_row(whole_cast, "TOBY", UNSPACED), whole_cast)
                self.assertFalse(is_one_row(whole_cast, "TOBY", TALL), whole_cast)

    def test_reverse_order_name_alias_miles_does_not_stay_on_thecrowd(self):
        cast, _, _, report = build_parts(
            [[(UNSPACED, [CROWD, "MILES"])], [("TOBY", [UNSPACED])]],
            WITH_CROWD,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, UNSPACED, "MILES"), cast)
        self.assertFalse(is_one_row(cast, CROWD, "MILES"), cast)
        self.assertEqual([("MILES",), (CROWD,), ("TOBY",)], get_rows(cast))

        # A standalone prior canonical THECROWD [] is not another person's prior alias.
        prior_canon, _, _, canon_report = build_parts(
            [[(UNSPACED, [])], [(UNSPACED, [CROWD, "MILES"])], [("TOBY", [UNSPACED])]],
            WITH_CROWD,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in canon_report])
        self.assertEqual([("MILES",), (CROWD,), ("TOBY",)], get_rows(prior_canon))

    def test_forward_and_reverse_description_leads_drop_unspaced_crowd(self):
        for pair, expected in (
            ((GUARD, [UNSPACED, "MILES"]), [(CROWD,), (GUARD, "MILES")]),
            ((GUARD, [UNSPACED]), [(CROWD,), (GUARD,)]),
        ):
            for windows in (
                [[pair], [(UNSPACED, [CROWD, TALL])]],
                [[(UNSPACED, [CROWD, TALL])], [pair]],
            ):
                with self.subTest(windows=windows):
                    cast, dropped, _, report = build_parts(windows, WITH_CROWD)
                    self.assertEqual(["completed", "completed"], [w["status"] for w in report])
                    self.assertEqual(expected, get_rows(cast))
                    if windows[0] == [pair]:
                        self.assertIn((UNSPACED, GUARD, paul_cast_parsing._SEPARATE_SPEAKER_REASON), dropped)

    def test_closed_cast_row_is_not_absorbed_when_later_row_names_both_labels(self):
        cast, _, _, report = build_parts(
            [[(UNSPACED, [CROWD, TALL])], [("TOBY", [TALL, UNSPACED])]],
            BOOK_4865,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

        # Direct _get_cast_for_merge guard: a closed cast row is never dropped even if not in first_keys.
        kept = paul_cast_identity._get_cast_for_merge(
            [{"name": CROWD, "aliases": []}],
            [{"name": "TOBY", "aliases": [UNSPACED]}],
            [(2, ["toby", "thecrowd"])],
            (),
            {"toby": "TOBY", "thecrowd": UNSPACED},
            BOOK_4865,
        )
        self.assertEqual([{"name": CROWD, "aliases": []}], kept)

    def test_bare_unspaced_row_before_closed_group_row_stays_clean(self):
        cast, _, _, report = build_parts(
            [[(UNSPACED, [])], [(UNSPACED, [CROWD, TALL])], [("TOBY", [UNSPACED])]],
            BOOK_4865,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

    def test_unspaced_row_with_description_before_closed_group_drops_stale_row(self):
        cast, _, _, report = build_parts(
            [[(UNSPACED, [TALL])], [(UNSPACED, [CROWD, GUARD])], [("TOBY", [UNSPACED])]],
            WITH_CROWD,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, CROWD, TALL), cast)
        self.assertFalse(is_one_row(cast, CROWD, GUARD), cast)
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

    def test_group_mention_row_before_closed_group_stays_clean(self):
        text = WITH_CROWD + write_text("a man in the crowd")
        cast, _, _, report = build_parts(
            [[("A MAN IN THE CROWD", [UNSPACED])], [(UNSPACED, [CROWD, TALL])], [("TOBY", [UNSPACED])]],
            text,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, "A MAN IN THE CROWD", UNSPACED), cast)

    def test_punctuation_accent_and_spaced_closed_variants_keep_individuals_separate(self):
        variants = (
            ("THÉCROWD", "THE-CROWD", "Toby met the tall man. ThéCrowd and the-crowd cheered."),
            ("T. HECROWD", "THE.CROWD", "Toby met the tall man. T. Hecrowd and the.crowd cheered."),
            ("EVERY ONE", "EVERYONE", "Toby met the tall man. Every One and everyone cheered."),
            ("THETWINS", "THE TWINS", "Toby met the tall man. Thetwins and the twins cheered."),
        )
        for unclosed, closed, text in variants:
            for windows in (
                [[(unclosed, [closed, TALL])], [("TOBY", [unclosed])]],
                [[("TOBY", [unclosed])], [(unclosed, [closed, TALL])]],
            ):
                with self.subTest(unclosed=unclosed, closed=closed, windows=windows):
                    cast, _, _, report = build_parts(windows, text)
                    self.assertEqual(["completed", "completed"], [w["status"] for w in report])
                    self.assertFalse(is_one_row(cast, "TOBY", unclosed), cast)
                    self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
                    self.assertEqual([(closed,), ("TOBY",)], get_rows(cast))

    def test_plural_group_unspaced_before_individual_drops_alias(self):
        text = "Toby met the tall man, the guard, and the cook. Themen and the men shouted."
        cast, _, _, report = build_parts(
            [[("THEMEN", ["THE MEN", TALL])], [("TOBY", ["THEMEN"])]],
            text,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", "THEMEN"), cast)
        self.assertTrue(any(row["name"] == "TOBY" and row["aliases"] == [] for row in cast), cast)

        # Earlier unspaced THEMEN [THE TALL MAN] row is cleared when THEMEN [THE MEN, THE GUARD] reveals the plural group.
        cleared_cast, _, _, cleared_report = build_parts(
            [[("THEMEN", [TALL])], [("THEMEN", ["THE MEN", GUARD])], [("TOBY", ["THEMEN"])]],
            text,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in cleared_report])
        self.assertEqual([("THE MEN", GUARD), ("TOBY",)], get_rows(cleared_cast))

        # Updating labels to THE MEN keeps the closed-group 1-alias cap active in later windows.
        capped_cast, _, _, capped_report = build_parts(
            [[("THEMEN", [])], [("THEMEN", ["THE MEN", TALL])], [("THE COOK", ["THE MEN"])]],
            text,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in capped_report])
        self.assertEqual([("THE COOK",), ("THE MEN",)], get_rows(capped_cast))

    def test_legitimate_aliases_and_self_echoes_remain_preserved(self):
        # Pure self-echo (THECROWD [THE CROWD]) is not group evidence against another person.
        echo_cast, _, _, echo_report = build_parts(
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD])]],
            BOOK_4865,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in echo_report])
        self.assertEqual([("TOBY", UNSPACED)], get_rows(echo_cast))

        # Established prior alias adding a named person with a protected self-echo stays intact (#3577).
        prior_text = (
            "Alice, called Thecrowd, waited at the market. "
            "Then Alice, Thecrowd and Carol met. Later THE CROWD spoke."
        )
        prior_cast, _, _, prior_report = build_parts(
            [[("ALICE", [UNSPACED])], [(UNSPACED, [CROWD, "CAROL"])]],
            prior_text,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in prior_report])
        self.assertEqual({frozenset({"ALICE", UNSPACED, "CAROL"})}, get_groups(prior_cast))

        # Separate closed row without THE CROWD inside THECROWD's own row keeps THECROWD [THE TALL MAN].
        sep_cast, _, _, sep_report = build_parts([[(UNSPACED, [TALL]), (GUARD, [CROWD])]], WITH_CROWD)
        self.assertEqual(["completed"], [w["status"] for w in sep_report])
        self.assertEqual([(GUARD,), (UNSPACED, TALL)], get_rows(sep_cast))

        # Leading unclosed alias later exposed as a closed group does not raise a one-person question.
        q_text = WITH_CROWD + " The guard met Toby and Miles."
        q_cast, _, model, q_report = build_parts(
            [[(UNSPACED, [CROWD, TALL])], [("TOBY", [UNSPACED])], [("MILES", [UNSPACED])]],
            q_text,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in q_report])
        self.assertEqual([], model.questions)
        self.assertEqual([("MILES",), (CROWD,), ("TOBY",)], get_rows(q_cast))

    def test_group_claims_ignore_empty_lead_and_record_distinct_other_keys(self):
        claims = paul_cast_identity._get_group_claims(
            [{"name": UNSPACED, "aliases": [CROWD, TALL, "..."]}, {"name": "", "aliases": [CROWD]}]
        )
        self.assertIn((get_key(CROWD), get_key(TALL), True, True), claims)
        self.assertNotIn((get_key(CROWD), get_key(UNSPACED), False, False), claims)
        self.assertFalse(any(key == "" for key, *_ in claims), claims)
        self.assertEqual({get_key(CROWD): {get_key(TALL)}}, paul_cast_identity._get_group_owners(claims))

    @given(
        first_first=st.booleans(),
        person_row=st.sampled_from([
            ("TOBY", [UNSPACED]),
            ("TOBY", [UNSPACED, "MILES"]),
            ("TOBY", [UNSPACED, GUARD]),
            (GUARD, [UNSPACED]),
            (GUARD, [UNSPACED, "MILES"]),
            ("MILES", [UNSPACED, "CLARA HART"]),
        ]),
        crowd_other=st.sampled_from([TALL, GUARD, "MILES"]),
        split_windows=st.booleans(),
    )
    @example(first_first=True, person_row=("TOBY", [UNSPACED]), crowd_other=TALL, split_windows=True)
    @example(first_first=False, person_row=("TOBY", [UNSPACED]), crowd_other=TALL, split_windows=True)
    @example(first_first=False, person_row=(GUARD, [UNSPACED, "MILES"]), crowd_other=TALL, split_windows=True)
    @example(first_first=True, person_row=("TOBY", [UNSPACED]), crowd_other="MILES", split_windows=True)
    def test_property_unclosed_crowd_with_distinct_label_never_joins_other_person(
        self, first_first, person_row, crowd_other, split_windows
    ):
        crowd_row = (UNSPACED, [CROWD, crowd_other])
        ordered = [crowd_row, person_row] if first_first else [person_row, crowd_row]
        windows = [[ordered[0]], [ordered[1]]] if split_windows else [ordered]
        cast, _, _, report = build_parts(windows, WITH_CROWD)
        if {w["status"] for w in report} != {"completed"}:
            return
        group = get_key(CROWD)
        other_key = get_key(crowd_other)
        for row in cast:
            own = {*map(get_key, (row["name"], *row["aliases"]))}
            if group in own and get_key(row["name"]) != group:
                self.assertIn(other_key, own, (windows, cast))

    def test_closed_desc_groups_clears_stale_repeated_and_restated_leads(self):
        # Stale repeated_leads pointing at THECROWD must not attach THE GUARD to THE CROWD
        # or cause Window 4 (THE GUARD [MILES]) to be refused.
        for window4 in ([(GUARD, ["MILES"])], [("MILES", [GUARD])]):
            with self.subTest(window4=window4):
                cast, _, _, report = build_parts(
                    [
                        [("TOBY", [UNSPACED])],
                        [(UNSPACED, [GUARD]), (GUARD, [UNSPACED])],
                        [(UNSPACED, [CROWD, TALL])],
                        window4,
                    ],
                    WITH_CROWD,
                )
                self.assertEqual(["completed"] * 4, [w["status"] for w in report])
                self.assertEqual([(CROWD,), (GUARD, "MILES"), ("TOBY",)], get_rows(cast))

    def test_preposition_and_compound_closed_group_stays_separate_in_both_orders(self):
        closed = "GUARD AT THE GATE AND THE CAPTAIN"
        unclosed = "GUARDATTHEGATEANDTHECAPTAIN"
        text = (
            "Toby met the tall man and the guard. "
            "Guardatthegateandthecaptain waited. Guard at the gate and the captain shouted."
        )
        for windows in (
            [[("TOBY", [unclosed])], [(unclosed, [closed, TALL])]],
            [[(unclosed, [closed, TALL])], [("TOBY", [unclosed])]],
        ):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, text)
                self.assertEqual(["completed", "completed"], [w["status"] for w in report])
                self.assertEqual([(closed,), ("TOBY",)], get_rows(cast))

    def test_prior_alias_paired_with_other_established_or_lead_character_closes_group(self):
        for windows in (
            [[("TOBY", [UNSPACED]), ("MILES", [])], [(UNSPACED, [CROWD, "MILES"])], [(UNSPACED, [TALL])]],
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, "MILES"]), ("MILES", [])], [(UNSPACED, [TALL])]],
        ):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, WITH_CROWD)
                self.assertEqual(["completed"] * 3, [w["status"] for w in report])
                self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
                self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
                self.assertEqual([("MILES",), (CROWD,), ("TOBY",)], get_rows(cast))


if __name__ == "__main__":
    unittest.main()
