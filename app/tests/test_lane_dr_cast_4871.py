"""Regression and property tests for group labels that rejoin a person or that the book doesn't have (#4871).

All sentences and character names are synthetic.
"""

import unittest
from unittest import mock

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import paul_cast_identity
import paul_cast_parts
from paul_cast_names import get_cast_label_attestation
from paul_cast_parsing import _SEPARATE_SPEAKER_REASON
from speaker_identity import get_speaker_identity_key as get_key
from tests.test_cast_identity_graph import build_parts, get_groups, is_one_row, write_text
from tests.test_issue_4630_4594_4622_4626_cast_core import CROWD, GUARD, TALL, UNSPACED, WITH_CROWD, get_rows

MENTION = "A MAN IN THE CROWD"
ONLY_UNSPACED = "Toby met the tall man. The guard slept. Miles sang. Thecrowd waited."      # Never "the crowd".


class HeldGroupAliasTests(unittest.TestCase):
    """THECROWD stays out of the row that lost it, also if the finished cast has no row for THE CROWD."""

    def test_the_crowd_does_not_rejoin_a_person(self):
        his, mention = (TALL, [UNSPACED, CROWD]), (MENTION, [CROWD])
        for windows in ([[his], [mention]], [[mention], [his]], [[his, mention]], [[mention, his]],
                        [[his], [("MILES", [])], [mention]]):
            with self.subTest(windows=windows):
                cast, dropped, _, report = build_parts(windows, WITH_CROWD)
                self.assertEqual({"completed"}, {part["status"] for part in report})
                self.assertEqual([(MENTION,), (TALL,)], [row for row in get_rows(cast) if row != ("MILES",)])
                self.assertIn((UNSPACED, TALL, _SEPARATE_SPEAKER_REASON), dropped)

    def test_the_last_step_asks_who_has_the_group(self):
        cast, dropped = [{"name": TALL, "aliases": []}], [(UNSPACED, TALL, _SEPARATE_SPEAKER_REASON)]
        his = {"name": TALL, "aliases": [UNSPACED, CROWD]}
        for others, expected in (([], [UNSPACED]), ([{"name": MENTION, "aliases": [CROWD]}], []),
                                 ([{"name": CROWD, "aliases": []}], [])):
            with self.subTest(others=others):
                joined, left = paul_cast_identity.get_cast_with_held_aliases(cast, dropped, [[his], others], WITH_CROWD)
                self.assertEqual([{"name": TALL, "aliases": expected}], joined)
                self.assertEqual([] if expected else dropped, left)

    def test_a_crowd_that_gets_no_row_still_keeps_its_label(self):
        """The book has no "the crowd", so the build refuses that row. His row can't have the label then."""
        his = (GUARD, ["MILES", UNSPACED])
        for windows in ([[(CROWD, [])], [his]], [[(CROWD, []), his]]):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, ONLY_UNSPACED)
                self.assertEqual({"completed"}, {part["status"] for part in report})
                self.assertEqual([(GUARD, "MILES")], get_rows(cast))

    def test_a_held_alias_that_is_no_group_still_joins(self):
        cast = build_parts([[("TOBY", [MENTION])], [(GUARD, [CROWD])]], WITH_CROWD)[0]
        self.assertTrue(is_one_row(cast, "TOBY", MENTION), cast)

    def test_an_unclosed_group_row_does_not_absorb_a_person_via_group_mention(self):
        text = WITH_CROWD + " A man in the crowd met Miss Hart."
        for person in ("TOBY", "MISS HART", TALL):
            with self.subTest(person=person):
                cast, _, _, report = build_parts(
                    [[(UNSPACED, [MENTION])], [(MENTION, [CROWD, person])]], text)
                self.assertEqual(["completed", "completed"], [part["status"] for part in report])
                self.assertFalse(is_one_row(cast, UNSPACED, person), cast)
                self.assertFalse(is_one_row(cast, UNSPACED, MENTION), cast)
                self.assertEqual([(MENTION, person), (UNSPACED,)], get_rows(cast))

    @given(rows=st.lists(st.tuples(st.sampled_from([TALL, GUARD, "TOBY", MENTION]),
                                   st.lists(st.sampled_from([UNSPACED, CROWD, GUARD, "MILES"]), max_size=3, unique=True)),
                         min_size=2, max_size=4),
           size=st.integers(1, 2))
    @example(rows=[(TALL, [UNSPACED, CROWD]), (MENTION, [CROWD])], size=1)
    def test_property_a_group_of_two_rows_names_nobody(self, rows, size):
        """If rows of two people have THE CROWD, no row but its own has a label with that key."""
        rows = [(name, [alias for alias in aliases if alias != name]) for name, aliases in rows]
        cast, _, _, report = build_parts([rows[start:start + size] for start in range(0, len(rows), size)], WITH_CROWD)
        if {part["status"] for part in report} != {"completed"}:
            return
        owners = {get_key(name) for name, aliases in rows if CROWD in aliases}
        for row in cast:
            own = {*map(get_key, (row["name"], *row["aliases"]))}
            if get_key(CROWD) in own and get_key(row["name"]) != get_key(CROWD):
                self.assertLessEqual(owners, own, (rows, cast))

    @given(before=st.lists(st.sampled_from([MENTION, TALL, GUARD, "MILES"]), max_size=2, unique=True),
           other=st.sampled_from([MENTION, GUARD, "TOBY"]),
           people=st.lists(st.sampled_from(["TOBY", "MILES", "CLARA HART", TALL]), max_size=2, unique=True),
           crowd_first=st.booleans(), split=st.booleans())
    @example(before=[MENTION], other=MENTION, people=["TOBY"], crowd_first=True, split=True)
    @example(before=[MENTION], other=MENTION, people=[TALL], crowd_first=True, split=True)
    def test_property_the_crowd_takes_nobody_from_another_row(self, before, other, people, crowd_first, split):
        """THECROWD [A MAN IN THE CROWD] and A MAN IN THE CROWD [THE CROWD, TOBY]: no reply calls Toby the crowd."""
        rows = [(UNSPACED, before), (other, [CROWD, *(label for label in people if label != other)])]
        rows = rows if crowd_first else rows[::-1]
        cast, _, _, report = build_parts([[row] for row in rows] if split else [rows], WITH_CROWD)
        if {part["status"] for part in report} != {"completed"}:
            return
        for row in cast:
            if get_key(row["name"]) == get_key(CROWD):
                self.assertLessEqual({*row["aliases"]}, {*before}, (rows, cast))


class UnattestedGroupLabelTests(unittest.TestCase):
    """THECROWD [THE CROWD, THE TALL MAN] still shows a group, but the cast gets the spelling that the book has."""

    def test_the_cast_has_the_spelling_of_the_book(self):
        row = (UNSPACED, [CROWD, TALL])
        for windows, expected in (
            ([[row]], [(UNSPACED,)]),
            ([[row], [("TOBY", [UNSPACED])]], [(UNSPACED,), ("TOBY",)]),
            ([[("TOBY", [UNSPACED])], [row]], [(UNSPACED,), ("TOBY",)]),
            ([[row], [(UNSPACED, [GUARD])]], [(UNSPACED,)]),
            ([[row], [(CROWD, [])]], [(UNSPACED,)]),
            ([[row], [(GUARD, [CROWD])]], [(UNSPACED,), (GUARD,)]),
        ):
            with self.subTest(windows=windows):
                cast, dropped, _, report = build_parts(windows, ONLY_UNSPACED)
                self.assertEqual({"completed"}, {part["status"] for part in report})
                self.assertEqual(sorted(expected), get_rows(cast))
                self.assertIn((TALL, UNSPACED, _SEPARATE_SPEAKER_REASON), dropped)
                self.assertNotIn(CROWD, {name for _, name, _ in dropped})

    def test_a_group_word_with_a_small_letter_is_in_the_book(self):
        text = "Toby met the tall man. Every One and everyone cheered."
        cast = build_parts([[("EVERY ONE", ["EVERYONE", TALL])], [("TOBY", [])]], text)[0]
        self.assertEqual([("EVERYONE",), ("TOBY",)], get_rows(cast))

    def test_a_group_that_a_particle_follows_is_in_the_book(self):
        """A text in Chinese has no spaces. Only get_cast_label_attestation finds 士兵们 in 士兵们喊道."""
        cast = build_parts([[("士兵 们", ["士兵们", "张三"])]], "张三来了。张三说道。士兵 们 来了。士兵们喊道。")[0]
        self.assertEqual([("士兵们",), ("张三",)], get_rows(cast))

    def test_a_row_name_that_the_book_does_not_have_is_no_better_spelling(self):
        text = "Toby met the tall man. T. Hecrowd waited."
        cast = build_parts([[("TOBY", ["T. HECROWD"])], [(UNSPACED, [CROWD, TALL])]], text)[0]
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

    def test_a_label_anywhere_in_the_book_is_attested(self):
        first = "Toby met the tall man. Thecrowd waited. Nobody else came at all."
        later = "Toby met the tall man. The crowd waited. Nobody else came at al."
        cast, _, _, report = build_parts([[(UNSPACED, [CROWD, TALL])], [("TOBY", [])]], [first, later])
        self.assertEqual(["completed"] * 2, [part["status"] for part in report])
        self.assertEqual([(CROWD,), ("TOBY",)], get_rows(cast))

    def test_the_next_prompt_has_the_spelling_of_the_book(self):
        with mock.patch.object(paul_cast_parts, "build_incremental_prompt",
                               wraps=paul_cast_parts.build_incremental_prompt) as build:
            build_parts([[(UNSPACED, [CROWD, TALL])], [("TOBY", [])]], ONLY_UNSPACED)
        self.assertEqual([[], [UNSPACED]], [[row["name"] for row in call.args[1]] for call in build.call_args_list])

    @given(windows=st.lists(st.lists(st.tuples(
        st.sampled_from([UNSPACED, "TOBY", "MILES", GUARD, TALL]),
        st.lists(st.sampled_from([CROWD, UNSPACED, TALL, GUARD, "MILES"]), max_size=3, unique=True)),
        min_size=1, max_size=2), min_size=1, max_size=3))
    @example(windows=[[(UNSPACED, [CROWD, TALL])]])
    @example(windows=[[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, TALL])], [("TOBY", [])]])
    def test_property_the_book_has_each_label_of_the_cast(self, windows):
        windows = [[(name, [alias for alias in aliases if alias != name]) for name, aliases in rows] for rows in windows]
        cast = build_parts(windows, ONLY_UNSPACED)[0]
        for label in (label for row in cast for label in (row["name"], *row["aliases"])):
            self.assertTrue(get_cast_label_attestation(label, ONLY_UNSPACED), (label, windows, cast))


class PriorAliasGroupTests(unittest.TestCase):
    """TOBY [THECROWD] keeps the label only if the later row with THE CROWD can be about him."""

    TEXT = WITH_CROWD + write_text("Bob, Alice, Carol, David, Mr. Hart, Miss Hart")

    def test_a_name_that_another_row_claims_closes_the_group(self):
        cast, _, _, report = build_parts(
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, "MILES"]), ("BOB", ["MILES"])], [(UNSPACED, [TALL])]], self.TEXT)
        self.assertEqual(["completed"] * 3, [part["status"] for part in report])
        self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)

    def test_a_title_of_a_relative_closes_the_group(self):
        cast, _, _, report = build_parts(
            [[("MR. HART", [UNSPACED])], [(UNSPACED, [CROWD, "MISS HART"])], [(UNSPACED, [TALL])]], self.TEXT)
        self.assertEqual(["completed"] * 3, [part["status"] for part in report])
        self.assertFalse(is_one_row(cast, "MR. HART", TALL), cast)
        self.assertFalse(is_one_row(cast, "MR. HART", UNSPACED), cast)

    def test_same_window_relatives_close_the_group(self):
        for windows in (
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, "MR. HART", "MISS HART"])], [(UNSPACED, [TALL])]],
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, "MISS HART"]), ("TOBY", ["MR. HART"])], [(UNSPACED, [TALL])]],
        ):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, self.TEXT)
                self.assertEqual(["completed"] * 3, [part["status"] for part in report])
                self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
                self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
                self.assertFalse(is_one_row(cast, UNSPACED, TALL), cast)

    def test_a_name_that_only_his_own_rows_claim_stays_his(self):
        text = ("Alice, called Thecrowd, waited at the market. Then Alice, Thecrowd and Carol met. Later THE CROWD spoke. "
                "David sang, and Carol saw David.")
        for first, later in ((("ALICE", [UNSPACED]), [(UNSPACED, [CROWD, "CAROL"])]),
                             (("ALICE", [UNSPACED, "DAVID"]), [(UNSPACED, [CROWD, "CAROL"]), ("DAVID", ["CAROL"])])):
            with self.subTest(later=later):
                cast, _, _, report = build_parts([[first], later], text)
                self.assertEqual(["completed"] * 2, [part["status"] for part in report])
                self.assertEqual({frozenset({first[0], *first[1], "CAROL"})}, get_groups(cast))


if __name__ == "__main__":
    unittest.main()
