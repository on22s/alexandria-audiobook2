"""Asymmetric name and description claims in Cast in Parts (#4467, #4522)."""

import itertools
import unittest

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

from tests.test_cast_identity_graph import (
    ENGLISH,
    GUARD,
    ONE_HART,
    TALL,
    build_parts,
    get_groups,
    is_one_row,
    write_text,
)


CLARA, HART, TOBY = "CLARA HART", "HART", "TOBY HART"
SPLIT = [(CLARA, []), (HART, [])]


class AliasPairTests(unittest.TestCase):
    def check_reply(self, first, rows, *groups, text=ONE_HART):
        for reply in itertools.permutations(rows):
            with self.subTest(reply=reply):
                cast, drops, model, report = build_parts([first, reply], text)
                self.assertEqual([("completed", 1)] * 2, [(w["status"], w["attempts"]) for w in report])
                self.assertEqual(set(map(frozenset, groups)), get_groups(cast))
                self.assertEqual(([], []), (drops, model.questions))

    def test_the_full_name_can_lead_the_pair(self):
        for names in ([CLARA], [CLARA, HART]):
            self.check_reply([(CLARA, [HART])], [(CLARA, [GUARD]), (GUARD, names)], {CLARA, HART, GUARD})
        self.check_reply([(CLARA, [HART])], [(HART, [GUARD]), (GUARD, [HART, TALL])], {CLARA, HART, GUARD, TALL})

    def test_a_lone_description_can_add_another_description(self):
        self.check_reply([(CLARA, [HART, GUARD])], [(GUARD, [TALL])], {CLARA, HART, GUARD, TALL})
        cast, _, _, _ = build_parts([[(CLARA, [HART, GUARD])], [(GUARD, [TALL])], [("MILES", [TALL])]], ONE_HART)
        self.assertEqual({frozenset({CLARA, HART, GUARD}), frozenset({"MILES"})}, get_groups(cast))

    def test_an_extra_name_cannot_take_the_established_alias(self):
        for other in ([], [("MILES", [])]):
            for reply in itertools.permutations([(HART, [GUARD]), (GUARD, [HART, "MILES"])]):
                with self.subTest(other=other, reply=reply):
                    cast, drops, _, report = build_parts([[(CLARA, [HART, GUARD]), *other], reply], ONE_HART)
                    self.assertEqual("completed", report[1]["status"])
                    self.assertTrue(is_one_row(cast, CLARA, HART))
                    self.assertIn(frozenset({"MILES"}), get_groups(cast))
                    self.assertFalse(any(alias == HART and name == CLARA for alias, name, _ in drops))
                    self.assertIn(frozenset({GUARD}), get_groups(cast))

    def test_two_harts_and_a_new_description(self):
        for previous, name in (([HART, GUARD], HART), ([HART], CLARA)):
            self.check_reply([(CLARA, previous), (TOBY, [])], [(name, [GUARD]), (GUARD, [name, TALL])],
                             {CLARA, HART, GUARD, TALL}, {TOBY}, text=ENGLISH)

    def test_bare_forms_of_one_established_name_keep_the_descriptions(self):
        self.check_reply([(CLARA, [HART, GUARD, TALL])], SPLIT, {CLARA, HART, GUARD, TALL})

    def test_a_new_short_name_can_point_back_to_the_full_name(self):
        for rows in ([(HART, [CLARA])], [(CLARA, [HART])]):
            self.check_reply([(CLARA, [])], rows, {CLARA, HART})

    def test_distinct_names_and_relatives_stay_apart(self):
        for first, reply in (
                ([(CLARA, [HART])], SPLIT),
                ([(CLARA, [])], [(HART, [CLARA]), (TOBY, [])]),
                ([(CLARA, []), (HART, [])], [(HART, [CLARA])]),
                ([(CLARA, [])], [(HART, [CLARA, "MILES"])])):
            with self.subTest(first=first, reply=reply):
                cast, _, _, report = build_parts([first, reply], ENGLISH)
                self.assertEqual(["completed"] * 2, [w["status"] for w in report])
                self.assertIn(frozenset({CLARA}), get_groups(cast))
                self.assertTrue(any(HART in group for group in get_groups(cast)))
        cast, _, _, _ = build_parts([[(CLARA, [])], [("MILES", [CLARA])]], ONE_HART)
        self.assertEqual({frozenset({CLARA}), frozenset({"MILES"})}, get_groups(cast))

    def test_a_separate_row_cannot_assign_the_guard_by_elimination(self):
        for one, other in ((HART, CLARA), (CLARA, HART)):
            cast, _, _, report = build_parts([[(one, [other, GUARD])], SPLIT, [(other, [GUARD]), (GUARD, [])]], ENGLISH)
            self.assertEqual(["completed"] * 3, [w["status"] for w in report])
            self.assertEqual({frozenset({name}) for name in (CLARA, HART, GUARD)}, get_groups(cast))

    def test_an_independent_claim_still_counts_after_the_pair(self):
        pair = [(CLARA, [GUARD]), (GUARD, [CLARA])]
        for later in ([(HART, [GUARD])], [(GUARD, [HART, CLARA])]):
            cast, _, _, report = build_parts([[(HART, [CLARA, GUARD])], SPLIT, pair, later], ENGLISH)
            self.assertEqual(["completed"] * 4, [w["status"] for w in report])
            self.assertEqual({frozenset({name}) for name in (CLARA, HART, GUARD)}, get_groups(cast))

    def test_a_rival_claim_on_a_canonical_name_cannot_break_the_pair(self):
        first = [(CLARA, [HART, GUARD]), ("TOBY", [])]
        cast, drops, _, _ = build_parts([first, [(CLARA, ["TOBY"]), (GUARD, [CLARA])]], ENGLISH)
        self.assertEqual({frozenset({CLARA, HART, GUARD}), frozenset({"TOBY"})}, get_groups(cast))
        self.assertEqual([("TOBY", CLARA)], [drop[:2] for drop in drops])
        for reply in itertools.permutations([(CLARA, [GUARD]), (GUARD, [CLARA]), ("TOBY", [CLARA])]):
            with self.subTest(reply=reply):
                cast, drops, _, report = build_parts([first, reply], ENGLISH)
                self.assertEqual("completed", report[1]["status"])
                self.assertEqual({frozenset({CLARA, HART, GUARD}), frozenset({"TOBY"})}, get_groups(cast))
                self.assertEqual([(CLARA, "TOBY")], [drop[:2] for drop in drops])

    @given(first=st.booleans(), target=st.booleans(), reverse=st.booleans(), order=st.permutations(SPLIT),
           description=st.sampled_from([GUARD, TALL, "THE COOK"]), extra=st.booleans())
    @example(first=True, target=False, reverse=False, order=SPLIT, description=GUARD, extra=False)
    def test_after_a_split_only_the_named_hart_can_get_the_guard(self, first, target, reverse, order, description, extra):
        """#4522. The lead of the old joint row cannot decide which Hart owns the description."""
        one, other = (HART, CLARA) if first else (CLARA, HART)
        named = one if target else other
        more = ["THE OLD MAN"] if extra else []
        pair = [(named, [description]), (description, [named, *more])]
        cast, _, _, report = build_parts([[(one, [other, description])], order, pair[::-1] if reverse else pair], ENGLISH)
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertEqual({frozenset({named, description, *more}), frozenset({CLARA, HART} - {named})}, get_groups(cast))

    def test_lone_description_retracts_when_later_window_disputes_its_anchor(self):
        """Retract a nameless lone-description link if another character later claims the anchor description."""
        cast, _, _, report = build_parts(
            [[(CLARA, [HART, GUARD])], [(GUARD, [TALL])], [("MILES", [GUARD])]],
            ONE_HART,
            people=[[CLARA, HART], ["MILES", GUARD, TALL]],
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertEqual({frozenset({CLARA, HART}), frozenset({"MILES", TALL}), frozenset({GUARD})}, get_groups(cast))
        cast2, _, _, report2 = build_parts(
            [[(CLARA, [HART, GUARD])], [(GUARD, [TALL])], [(TALL, ["THE COOK"])], [("MILES", [GUARD])]],
            ONE_HART,
            people=[[CLARA, HART], ["MILES"]],
        )
        self.assertEqual(["completed"] * 4, [w["status"] for w in report2])
        self.assertIn(frozenset({CLARA, HART}), get_groups(cast2))
        self.assertIn(frozenset({"MILES"}), get_groups(cast2))
        self.assertIn(frozenset({TALL, "THE COOK"}), get_groups(cast2))

    def test_shared_surname_lead_with_other_name_still_stays_unclear(self):
        """A shared surname that leads a row with another name cannot claim a description while a relative exists."""
        for alias in (CLARA, "MABEL"):
            with self.subTest(alias=alias):
                cast, _, _, report = build_parts(
                    [[(HART, [alias]), (TOBY, [])], [(HART, [GUARD]), (GUARD, [HART])]],
                    ENGLISH,
                )
                self.assertEqual(["completed"] * 2, [w["status"] for w in report])
                self.assertEqual({frozenset({HART, alias}), frozenset({TOBY}), frozenset({GUARD})}, get_groups(cast))
        cast, _, _, report = build_parts(
            [[(HART, [CLARA]), (TOBY, [])], [(HART, [GUARD]), (GUARD, [HART])], [(TOBY, [GUARD])]],
            ENGLISH,
            people=[[CLARA], [TOBY]],
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in report])
        self.assertEqual({frozenset({CLARA, HART}), frozenset({TOBY, GUARD})}, get_groups(cast))

    def test_extra_name_never_splits_established_alias_under_any_owner_lead(self):
        """Case 3 holds whether CLARA HART or HART leads the row and whether both appear on the guard row."""
        for owner_lead, guard_aliases in (
                (CLARA, [HART, "MILES"]),
                (CLARA, [CLARA, HART, "MILES"]),
                (HART, [CLARA, HART, "MILES"])):
            for other in ([], [("MILES", [])]):
                for reply in itertools.permutations([(owner_lead, [GUARD]), (GUARD, guard_aliases)]):
                    with self.subTest(owner_lead=owner_lead, guard_aliases=guard_aliases, other=other, reply=reply):
                        cast, drops, _, report = build_parts([[(CLARA, [HART, GUARD]), *other], reply], ONE_HART)
                        self.assertEqual(["completed"] * 2, [w["status"] for w in report])
                        self.assertEqual({frozenset({CLARA, HART}), frozenset({"MILES"}), frozenset({GUARD})}, get_groups(cast))
                        self.assertFalse(any(alias == HART and name == CLARA for alias, name, _ in drops))

    def test_titled_alias_does_not_block_bare_or_reversed_short_name(self):
        """A person's own titled alias (such as Miss Hart or Dr. Watson) is not a competing relative."""
        one_clara = write_text("Clara Hart, Miss Hart, Hart, the guard, the tall man")
        self.check_reply([(CLARA, ["MISS HART", HART, GUARD])], SPLIT, {CLARA, "MISS HART", HART, GUARD}, text=one_clara)
        one_watson = write_text("John Watson, Dr. Watson, Watson, the guard")
        self.check_reply([("JOHN WATSON", ["DR. WATSON"])], [("WATSON", ["JOHN WATSON"])],
                         {"JOHN WATSON", "DR. WATSON", "WATSON"}, text=one_watson)
        self.check_reply([(CLARA, [])], [(HART, [CLARA, CLARA])], {CLARA, HART}, text=ONE_HART)

    def test_non_reciprocal_extra_and_prior_extra_guards(self):
        """Non-reciprocal pairs, existing extra descriptions, and disputed near-names stay conservative."""
        cast, _, _, report = build_parts([[(CLARA, [HART])], [(CLARA, [TALL]), (GUARD, [CLARA])]], ONE_HART)
        self.assertEqual(["completed"] * 2, [w["status"] for w in report])
        self.assertEqual({frozenset({CLARA, HART, TALL}), frozenset({GUARD})}, get_groups(cast))
        cast, _, _, report = build_parts(
            [[(CLARA, [HART])], [(HART, [TALL]), (GUARD, [HART])], [("MILES", [GUARD])]],
            ONE_HART,
            people=[[CLARA, HART, TALL], ["MILES", GUARD]],
        )
        self.assertEqual("refused", report[1]["status"])
        self.assertEqual({frozenset({CLARA, HART}), frozenset({"MILES", GUARD})}, get_groups(cast))
        cast, _, _, report = build_parts(
            [[(CLARA, [HART]), ("MILES", [TALL])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])]],
            ONE_HART,
        )
        self.assertEqual({frozenset({CLARA, HART}), frozenset({"MILES"}), frozenset({GUARD})}, get_groups(cast))
        cast, _, _, report = build_parts(
            [[(CLARA, []), ("MILES", [])], [(GUARD, [CLARA])], [(GUARD, ["MILES"])], [(HART, [CLARA]), (GUARD, [])]],
            ONE_HART,
            people=[[CLARA], ["MILES"]],
        )
        self.assertIn(frozenset({CLARA}), get_groups(cast))
        self.assertIn(frozenset({HART}), get_groups(cast))
        self.assertIn(frozenset({"MILES"}), get_groups(cast))

    @given(first_reversed=st.booleans(), pair_reversed=st.booleans(),
           extra=st.sampled_from([TALL, "THE COOK", "THE OLD MAN"]))
    @example(first_reversed=False, pair_reversed=False, extra=TALL)
    def test_a_separate_guard_keeps_his_own_description(self, first_reversed, pair_reversed, extra):
        first = [(CLARA, [GUARD]), (GUARD, [CLARA])]
        pair = [(CLARA, [GUARD]), (GUARD, [CLARA, extra])]
        if first_reversed:
            first.reverse()
        if pair_reversed:
            pair.reverse()
        for earlier, groups in (
                ([first], [{CLARA}, {GUARD, extra}]),
                ([[(CLARA, [])], [(GUARD, [])]], [{CLARA, GUARD, extra}])):
            windows = [*earlier, pair, [(GUARD, [extra])]]
            cast, _, _, report = build_parts(windows, ONE_HART)
            self.assertEqual(["completed"] * len(windows), [w["status"] for w in report])
            self.assertEqual(set(map(frozenset, groups)), get_groups(cast), windows)
