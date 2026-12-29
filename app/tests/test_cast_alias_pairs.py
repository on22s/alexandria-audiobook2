"""Asymmetric name and description claims in Cast in Parts (#4467, #4522, #4563, #4579)."""

import collections
import itertools
import unittest

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

from speaker_identity import get_speaker_identity_key as get_key
from tests.test_cast_identity_graph import (
    CONTESTED,
    CROWD,
    ENGLISH,
    GUARD,
    ONE_HART,
    TALL,
    WOMAN,
    build_parts,
    get_groups,
    is_one_row,
    write_text,
)


CLARA, HART, TOBY = "CLARA HART", "HART", "TOBY HART"
SPLIT = [(CLARA, []), (HART, [])]
HER_CLAIMS = [[(CLARA, [GUARD])], [(GUARD, [CLARA])], [(CLARA, [GUARD]), (GUARD, [CLARA])]]
# Replies that never say in a name's own row that HART is MILES.
OTHER_REPLIES = [[("MILES", [GUARD])], [(GUARD, ["MILES"])], [("MILES", [])], [(HART, [])], [(GUARD, [HART])], [(GUARD, [])], [(CLARA, [])],
                 [("MILES", [GUARD]), (GUARD, ["MILES"])], [("MILES", [TALL])], [(TALL, [GUARD])], [(GUARD, [TALL])], [(HART, [GUARD])],
                 [(CLARA, []), (GUARD, []), ("MILES", [])], [(GUARD, [CLARA, "MILES"])], [(CLARA, [HART])], [(GUARD, [HART, TALL])]]


class AliasPairTests(unittest.TestCase):
    def check_reply(self, first, rows, *groups, text=ONE_HART):
        for reply in itertools.permutations(rows):
            with self.subTest(reply=reply):
                cast, drops, model, report = build_parts([first, reply], text)
                self.assertEqual([("completed", 1)] * 2, [(w["status"], w["attempts"]) for w in report])
                self.assertEqual(set(map(frozenset, groups)), get_groups(cast))
                self.assertEqual(([], []), (drops, model.questions))

    def check_windows(self, windows, *groups, text=ONE_HART, questions=0):
        """The same people for each order of the rows in the last reply."""
        for last in itertools.permutations(windows[-1]):
            with self.subTest(windows=windows[:-1], last=last):
                cast, _, model, report = build_parts([*windows[:-1], last], text)
                self.assertEqual([("completed", 1)] * len(windows), [(w["status"], w["attempts"]) for w in report])
                self.assertEqual(set(map(frozenset, groups)), get_groups(cast))
                self.assertEqual(questions, len(model.questions))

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

    def test_a_row_must_name_the_guard_unless_an_alias_leads_it(self):
        """CLARA HART [HART] says nothing about the guard. HART [THE TALL MAN] repeats what the cast knows about Clara."""
        self.check_windows([[(CLARA, [HART])], [(CLARA, [HART]), (GUARD, [CLARA])]], {CLARA, HART}, {GUARD})
        self.check_windows([[(CLARA, [HART])], [(HART, [TALL])], [(HART, [TALL]), (GUARD, [HART])]], {CLARA, HART, GUARD, TALL})

    def test_only_a_row_that_names_the_guard_keeps_the_short_name(self):
        """CLARA HART [THE GUARD] is a claim on the guard, so THE GUARD [HART, MILES] doesn't take HART from her. Without that claim,
        THE GUARD [HART, TOBY HART] can use Toby's family name."""
        first = [(CLARA, [HART, GUARD])]
        self.check_windows([first, [(CLARA, [GUARD, TALL]), (GUARD, [HART, "MILES"])]], {CLARA, HART, TALL}, {"MILES"}, {GUARD})
        for aliases in ([], [TALL]):
            self.check_windows([first, [(CLARA, aliases), (GUARD, [HART, TOBY])]], {CLARA, *aliases}, {TOBY}, {GUARD}, text=ENGLISH)

    def test_a_description_that_an_earlier_reply_gave_her_stays_after_a_split(self):
        """The tall man is Clara's if the cast already had the guard with her, or if only the guard's row names her."""
        self.check_windows([[(CLARA, [HART, GUARD])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])], [(CLARA, []), (GUARD, [])]],
                           {CLARA, HART, TALL}, {GUARD})
        self.check_windows([[(CLARA, []), (GUARD, [])], [(GUARD, [CLARA, TALL])]], {CLARA, TALL}, {GUARD})

    def test_a_second_name_on_the_guards_row_retracts_the_tall_man(self):
        """THE GUARD [CLARA HART, MILES] leaves two people for the guard, so nobody gets what depends on him."""
        self.check_windows([[(CLARA, [HART, GUARD]), ("MILES", [])], [(GUARD, [TALL])], [(GUARD, [CLARA, "MILES"])]],
                           {CLARA, HART}, {"MILES"}, {GUARD}, {TALL}, questions=2)

    def test_the_link_of_a_pair_is_the_guard_and_not_his_other_description(self):
        """HART [CLARA HART] next to THE GUARD [HART, THE TALL MAN] proves that a later THE GUARD [CLARA HART, THE COOK] is about her."""
        self.check_windows([[(CLARA, [HART])], [(HART, [CLARA]), (GUARD, [HART, TALL])], [(GUARD, [CLARA, "THE COOK"])]],
                           {CLARA, HART, GUARD, TALL, "THE COOK"})

    def test_a_pair_after_a_split_counts_for_each_place_in_the_row(self):
        for aliases in ([GUARD, TALL], [TALL, GUARD]):
            self.check_windows([[(HART, [CLARA, GUARD])], SPLIT, [(CLARA, aliases), (GUARD, [CLARA])]], {CLARA, GUARD, TALL}, {HART})

    def test_an_alias_with_its_own_row_next_to_the_full_name_is_somebody_else(self):
        """TOBY [THE CAPTAIN] next to TOBY HART [TOBY] is another Toby. A third row for the same person changes nothing."""
        miss = write_text("Clara Hart, Miss Hart, Hart, the guard, the tall man")
        for first, rows, text in (
                ((TOBY, ["TOBY"]), [("TOBY", ["THE CAPTAIN"]), (TOBY, ["TOBY"])], ENGLISH),
                ((CLARA, ["MISS HART", HART]), [(CLARA, ["MISS HART", HART]), ("MISS HART", [TALL])], miss),
                ((CLARA, ["MISS HART", HART]), [(CLARA, ["MISS HART", HART]), ("MISS HART", [TALL]), (HART, [])], miss)):
            self.check_windows([[first], rows], {first[0], *first[1]}, text=text)

    @given(names=st.sampled_from([(CLARA, HART), (HART, CLARA), ("MILES",)]), lead=st.integers(0, 1), apart=st.integers(0, 1),
           extra=st.lists(st.sampled_from([TALL, "THE COOK", "THE OLD MAN"]), min_size=1, max_size=3, unique=True),
           order=st.sampled_from([(0, 1), (1, 0), (1, 0, 0)]), reverse=st.booleans())
    @example(names=(HART, CLARA), lead=0, apart=1, extra=[TALL], order=(0, 1), reverse=False)
    @example(names=(HART, CLARA), lead=0, apart=1, extra=[TALL], order=(1, 0, 0), reverse=False)
    def test_a_split_does_not_drop_the_guards_other_descriptions(self, names, lead, apart, extra, order, reverse):
        """A reply that sets the guard apart overrules his pair with her. His own descriptions stay with him."""
        pair = [(names[lead % len(names)], [GUARD]), (GUARD, [names[lead % len(names)], *extra])]
        split = [(names[apart % len(names)], []), (GUARD, [])]
        later = [(pair, split)[number] for number in order]
        windows = [[(names[0], [*names[1:]])], *(rows[::-1] if reverse else rows for rows in later)]
        cast, drops, _, report = build_parts(windows, ONE_HART)
        self.assertEqual(["completed"] * len(windows), [w["status"] for w in report])
        self.assertEqual({frozenset(names), frozenset({GUARD, *extra})}, get_groups(cast), windows)
        self.assertEqual([], [drop for drop in drops if drop[0] in extra])
        self.assertEqual({1}, {*collections.Counter(label for row in cast for label in (row["name"], *row["aliases"])).values()})

    def test_only_a_description_without_another_claim_goes_back_to_the_guard(self):
        """After the split, a later row can say whose label THE TALL MAN is, or that this is not clear."""
        split, pair, cook, lady = [(CLARA, []), (GUARD, [])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])], "THE COOK", "THE LANDLADY"
        for later, groups, questions in (
                ([[(CLARA, [TALL]), (TALL, [CLARA])]], [{CLARA, TALL}, {GUARD}], 0),
                ([[(GUARD, [CLARA, TALL])]], [{CLARA, TALL}, {GUARD}], 0),
                ([[(GUARD, [CLARA, "MILES", TALL])]], [{CLARA}, {"MILES"}, {GUARD}], 1),
                ([[("MILES", [GUARD])]], [{CLARA}, {"MILES", GUARD}], 0),
                ([[("MILES", []), (cook, [])], [("MILES", [cook]), (cook, ["MILES", TALL])]], [{CLARA}, {GUARD}, {"MILES"}, {cook}], 0),
                ([[("MILES", [cook]), ("TOBY", [lady])], [(cook, [TALL]), (lady, [TALL])]], [{CLARA}, {GUARD}, {"MILES", cook}, {"TOBY", lady}], 0)):
            self.check_windows([split, pair, *later], *groups, questions=questions)

    def test_a_row_for_somebody_in_the_crowd_is_another_claim(self):
        """A MAN IN THE CROWD [THE TALL MAN] keeps the tall man. ONE OF THE CROWD can have no alias, but the row still disputes him."""
        split, pair, old, one = [(CLARA, []), (GUARD, [])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])], "THE OLD MAN", "ONE OF THE CROWD"
        for row, *groups in (((CROWD, [TALL]), {GUARD}, {CROWD, TALL}), ((one, [TALL]), {GUARD}, {one}),
                             ((WOMAN, [old, TALL]), {GUARD}, {WOMAN, old, TALL}), ((WOMAN, [TALL, old]), {GUARD}, {WOMAN, old, TALL}),
                             ((CROWD, []), {GUARD, TALL}, {CROWD}), ((CROWD, [old]), {GUARD, TALL}, {CROWD, old})):
            for windows in ([[row], split, pair], [split, [row], pair], [split, pair, [row]]):
                self.check_windows(windows, {CLARA}, *groups)
            self.check_windows([split, [*pair, row]], {CLARA}, *groups)

    def test_a_description_in_two_other_rows_does_not_go_back_to_the_guard(self):
        """THE COOK [THE GUARD, THE TALL MAN] names the guard, but it is a row for the cook."""
        split, pair, cook, lady = [(CLARA, []), (GUARD, [])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])], "THE COOK", "THE LANDLADY"
        self.check_windows([split, pair, [("MILES", [cook]), ("TOBY", [lady])], [(cook, [GUARD, TALL]), (lady, [GUARD, TALL])]],
                           {CLARA}, {GUARD}, {"MILES", cook}, {"TOBY", lady})
        self.check_windows([split, pair, [(CLARA, []), (TALL, [CLARA, GUARD])]], {CLARA}, {GUARD}, {TALL})

    def test_only_a_row_of_the_same_person_keeps_the_short_name(self):
        """Edward was the guard before. CLARA HART [THE GUARD] is no claim of Edward's, so THE GUARD [EDWARD, TED] is still him."""
        self.check_windows([[(CLARA, []), (GUARD, [])], [("EDWARD", [GUARD])], [(CLARA, [GUARD]), (GUARD, ["EDWARD", "TED"])]],
                           {CLARA}, {"EDWARD", "TED", GUARD}, text=write_text("Clara Hart, Edward, Ted, the guard"))

    def test_a_name_in_the_guards_row_does_not_go_back_to_the_guard(self):
        """Only the guard's rows have CLARA HART, so she has no row in the cast yet. She is still a person and no description."""
        self.check_windows([[(GUARD, [HART, CLARA])], [(HART, []), (GUARD, [])], [(HART, [GUARD]), (GUARD, [HART, CLARA, TALL])]],
                           {CLARA, HART}, {GUARD, TALL})

    def test_a_description_that_named_people_can_own_does_not_go_back_to_the_guard(self):
        """Rows of the guard give the tall man to Miles, or to Miles and Toby alike."""
        first = [[(CLARA, []), (GUARD, [])], [(CLARA, [GUARD]), (GUARD, [CLARA, TALL])], [(GUARD, ["MILES", TALL])]]
        self.check_windows([*first, [(GUARD, [TOBY, TALL])], [(GUARD, ["MILES", TOBY, TALL])]], {CLARA}, {"MILES"}, {GUARD}, {TOBY},
                           text=ENGLISH, questions=1)
        self.check_windows([*first, [(GUARD, ["MILES", TALL]), ("MILES", [])]], {CLARA}, {"MILES", TALL}, {GUARD}, text=ENGLISH)

    def test_a_family_name_does_not_join_another_person_through_the_guard(self):
        """#4563. CLARA HART had the guard too, so HART in THE GUARD [HART, MILES] can be Clara. Saying it twice proves no more."""
        apart = {frozenset({name}) for name in (CLARA, HART, "MILES", GUARD)}
        for her, him in itertools.product(HER_CLAIMS, ([("MILES", [GUARD])], [(GUARD, ["MILES"])], [("MILES", [])], None)):
            # After MILES [THE GUARD], the build refuses the reply with Clara's two rows, so the cast doesn't have her.
            for first in [[her]] if him is None else [[her, him]] if len(her) > 1 else [[her, him], [him, her]]:
                for names, times, text, clear in itertools.product(([HART, "MILES"], ["MILES", HART]), (1, 2), (ONE_HART, ENGLISH), (True, False)):
                    windows = [*first, *[[(GUARD, names)]] * times]
                    with self.subTest(windows=windows, one_hart=text is ONE_HART, clear=clear):
                        cast, _, _, report = build_parts(windows, text, clear=clear)
                        self.assertEqual({"completed"}, {w["status"] for w in report})
                        self.assertEqual(apart, get_groups(cast))

    def test_the_guard_can_be_hart_before_miles_comes(self):
        """The order of the two names makes no difference, and neither does a claim of Clara's in the same reply."""
        self.check_windows([HER_CLAIMS[2], [(GUARD, [HART])], [(GUARD, [HART, "MILES"])]], {CLARA}, {HART}, {"MILES"}, {GUARD}, questions=1)
        for first in ([("MILES", [])], [("MILES", []), ("TOBY", [])]):
            self.check_windows([first, [(CLARA, [GUARD]), (GUARD, [HART, "MILES"])]],
                               {CLARA}, {HART}, {GUARD}, *({name} for name, _ in first), questions=1)

    def test_only_the_family_name_leaves_the_row(self):
        """MILO is nobody else's name, so he is still Miles. HART and BELL are two names in dispute, and no row says that they are one."""
        guard = [("MILES", [GUARD])]
        self.check_windows([HER_CLAIMS[2], guard, [(GUARD, [HART, "MILO", "MILES"])]], {CLARA}, {HART}, {"MILES", "MILO"}, {GUARD}, questions=1)
        self.check_windows([[(CLARA, [GUARD]), ("HARRIET BELL", [GUARD])], [(GUARD, [HART, "BELL"])]],
                           {CLARA}, {"HARRIET BELL"}, {HART}, {"BELL"}, {GUARD}, questions=5)

    def test_a_family_name_still_joins_if_the_replies_say_whose_it_is(self):
        """An answer, a row of his own, a full name next to it, or no claim of Clara's: then HART goes where it went before #4563."""
        guard, both = [("MILES", [GUARD])], [(GUARD, [HART, "MILES"])]
        cast, _, model, _ = build_parts([HER_CLAIMS[2], guard, both], ONE_HART, people=[[HART, "MILES"]])
        self.assertEqual({frozenset({CLARA}), frozenset({HART, "MILES", GUARD})}, get_groups(cast))
        self.assertEqual(1, len(model.questions))
        self.check_windows([[(CLARA, [])], guard, both], {CLARA}, {HART, "MILES", GUARD})
        self.check_windows([HER_CLAIMS[2], guard, [("MILES", [HART, GUARD])]], {CLARA}, {HART, "MILES", GUARD})
        self.check_windows([HER_CLAIMS[2], [(TOBY, [GUARD])], [(GUARD, [HART, TOBY])]], {CLARA}, {HART, TOBY, GUARD}, text=ENGLISH)
        self.check_windows([HER_CLAIMS[2], guard, [(GUARD, [HART, TOBY, "MILES"])]], {CLARA}, {HART, TOBY, "MILES", GUARD}, text=ENGLISH)
        # HART leads the new row, as in the reply. So a later CLARA HART [HART] doesn't take the name from Toby.
        self.check_windows([HER_CLAIMS[0], [(GUARD, ["MILES"])], [(GUARD, [HART, TOBY])], [(CLARA, [HART])]],
                           {CLARA}, {"MILES"}, {HART, TOBY}, {GUARD}, text=ENGLISH, questions=3)

    def test_a_claim_under_another_name_or_in_the_same_reply_counts(self):
        """CLARA HART [CLARA] and THE GUARD [CLARA] say that CLARA HART had the guard. So does a second row of the reply with HART and MILES."""
        text, both = ONE_HART + write_text("Clara"), (GUARD, [HART, "MILES"])
        for claim, questions in ((("CLARA", [GUARD]), 3), ((GUARD, ["CLARA"]), 2)):
            self.check_windows([[(CLARA, ["CLARA"])], [claim], [both]], {CLARA, "CLARA"}, {HART}, {"MILES"}, {GUARD}, text=text, questions=questions)
        for row in (both, (GUARD, [HART, CLARA, "MILES"])):
            self.check_windows([[(CLARA, [GUARD]), row]], {CLARA}, {HART}, {"MILES"}, {GUARD}, questions=1)

    def test_who_else_is_in_the_row(self):
        """HART doesn't go with Miles because the row has Toby, whom the build knows. A group label goes with the first person of the row."""
        self.check_windows([[(TOBY, []), ("MILES", [GUARD])], [(CLARA, [GUARD])], [(GUARD, ["MILES", TOBY, HART])]],
                           {CLARA}, {TOBY}, {HART}, {"MILES"}, {GUARD}, text=ENGLISH, questions=5)
        self.check_windows([[(GUARD, [TOBY, CROWD])], [("MILES", [GUARD])]], {TOBY, CROWD}, {"MILES"}, {GUARD}, text=ENGLISH, questions=1)
        self.check_windows([[(CLARA, [GUARD])], [("MILES", [GUARD])], [(GUARD, [HART, "MILES", CROWD])]],
                           {CLARA}, {HART}, {"MILES", CROWD}, {GUARD}, questions=3)
        # THE HART BOY is a description, and Miles can be the Hart boy. So this is no full name of another Hart.
        self.check_windows([[("THE HART BOY", [GUARD])], [(GUARD, [HART, "MILES"])]], {"THE HART BOY"}, {HART, "MILES"}, {GUARD},
                           text=ONE_HART + write_text("the Hart boy"), questions=1)

    @given(her=st.sampled_from(HER_CLAIMS), before=st.lists(st.sampled_from(OTHER_REPLIES), max_size=2), names=st.permutations([HART, "MILES"]),
           extra=st.sampled_from([(), (TALL,), ("MILO",)]), later=st.lists(st.sampled_from([*OTHER_REPLIES, None]), max_size=2),
           text=st.sampled_from([ONE_HART, ENGLISH]), clear=st.booleans())
    @example(her=HER_CLAIMS[2], before=[[("MILES", [GUARD])]], names=[HART, "MILES"], extra=(), later=[], text=ONE_HART, clear=True)
    @example(her=HER_CLAIMS[0], before=[], names=["MILES", HART], extra=(TALL,), later=[None], text=ENGLISH, clear=False)
    def test_the_guard_never_makes_hart_and_miles_one_person(self, her, before, names, extra, later, text, clear):
        """#4563. Whatever the other replies say about the guard, he doesn't give HART to MILES. CLARA HART [HART] can still give her the name,
        and THE GUARD [CLARA HART, MILES] can say that she is Miles."""
        both = [(GUARD, [*names, *extra])]
        windows = [her, *before, both, *(both if reply is None else reply for reply in later)]
        cast, _, _, _ = build_parts(windows, text, clear=clear)
        self.assertEqual([], [group for group in get_groups(cast) if {HART, "MILES"} <= group and CLARA not in group], windows)

    def test_a_label_with_a_row_is_not_in_dispute(self):
        """#4579. MILES is no alias of CLARA HART, but he has a row of his own. THE TALL MAN has none, so he stays in the list."""
        contested = {}
        cast, drops, _, _ = build_parts([[(HART, [GUARD]), (GUARD, [HART, TALL])], [(GUARD, [CLARA, "MILES"])],
                                         [(CLARA, []), (GUARD, []), ("MILES", [])]], ONE_HART, contested_out=contested)
        self.assertEqual({frozenset({name}) for name in (HART, GUARD, CLARA, "MILES")}, get_groups(cast))
        self.assertEqual({get_key(TALL): TALL}, contested)
        self.assertIn(("MILES", CLARA, CONTESTED), drops)

    def test_an_alias_of_a_row_is_not_in_dispute(self):
        """#4579. HART is an alias of the guard here, so he isn't in the list. A name without a row is there as the first reply spells it."""
        for windows, text, group, expected in (
                ([[(CLARA, [HART])], [("MILES", [HART]), (GUARD, [])], [(HART, [GUARD])]], ONE_HART, {GUARD, HART}, []),
                ([[("MILES", ["JOSÉ HART"])], [(CLARA, ["JOSE HART"])]], ONE_HART + write_text("José Hart, Jose Hart"), {CLARA}, ["JOSÉ HART"])):
            with self.subTest(windows=windows):
                contested = {}
                cast, drops, _, _ = build_parts(windows, text, contested_out=contested)
                self.assertIn(group, get_groups(cast))
                self.assertEqual({"MILES", CLARA}, {name for _, name, reason in drops if reason == CONTESTED})
                self.assertEqual({get_key(label): label for label in expected}, contested)

    @given(windows=st.lists(st.sampled_from([*OTHER_REPLIES, *HER_CLAIMS, [(GUARD, [HART, "MILES"])], [("MILES", [HART])],
                                             [(HART, [GUARD]), (GUARD, [HART, TALL])]]), min_size=2, max_size=5), clear=st.booleans())
    @example(windows=[[(HART, [GUARD]), (GUARD, [HART, TALL])], [(GUARD, [CLARA, "MILES"])], [(CLARA, []), (GUARD, []), ("MILES", [])]], clear=True)
    def test_the_list_of_disputes_has_each_disputed_label_without_a_row(self, windows, clear):
        """#4579. No label is in the cast and in the list, and a label that nobody got because of a dispute is never missing."""
        contested = {}
        cast, drops, _, _ = build_parts(windows, ONE_HART, clear=clear, contested_out=contested)
        placed = {get_key(label) for group in get_groups(cast) for label in group}
        self.assertEqual({get_key(alias) for alias, _, reason in drops if reason == CONTESTED} - placed, {*contested}, (windows, cast))
