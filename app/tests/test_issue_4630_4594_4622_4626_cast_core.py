"""Known people, family names and group labels in Cast in Parts (#4630, #4594, #4622), and family cues for Step 2 (#4626).

All sentences are invented. The names are invented or come from public-domain novels.
"""
import itertools
import json
import os
import tempfile
import unittest

import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import example, given
from hypothesis import strategies as st

import paul_cast_identity
import paul_cast_names
from speaker_identity import get_speaker_identity_key as get_key
from sylphiette_annotate_steps import get_attribute_sizing_request
from tests.test_cast_identity_graph import ENGLISH, ONE_HART, build_parts, build_whole, get_groups, write_text
from three_pass_generate import LLMGenParams, get_cast_from_data, load_cast

CLARA, HART, GUARD, TALL = "CLARA HART", "HART", "THE GUARD", "THE TALL MAN"
TITLED = write_text("Clara, Miss Hart, Mr. Toby Hart, Mrs. Toby Hart")
CROWD, UNSPACED = "THE CROWD", "THECROWD"
WITH_CROWD = ENGLISH + write_text("the crowd, Thecrowd, the soldiers")
RESTATED = [(CLARA, [GUARD, TALL]), (GUARD, [TALL]), (TALL, [GUARD]), ("MILES", ["MILES VANE"])]


def get_rows(cast):
    return sorted((row["name"], *sorted(row["aliases"])) for row in cast)


class KnownPersonTests(unittest.TestCase):
    """#4630. The first label of a known person can be a description."""

    def check(self, first, later, *groups, text=ENGLISH):
        cast, _, model, report = build_parts([[first], later], text)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertEqual({*map(frozenset, groups)}, get_groups(cast))
        self.assertEqual([], model.questions)

    def test_a_reply_that_only_restates_her_keeps_the_part(self):
        for (lead, *more), later in itertools.product(itertools.permutations([CLARA, GUARD, TALL]), itertools.permutations(RESTATED)):
            with self.subTest(lead=lead, later=later):
                self.check((lead, more), later, {CLARA, GUARD, TALL}, {"MILES", "MILES VANE"})

    @given(labels=st.permutations([CLARA, GUARD, TALL]), later=st.permutations(RESTATED), hers=st.sampled_from([GUARD, TALL]),
           extra=st.sampled_from([None, "THE COOK", "THE OLD MAN"]), new=st.sampled_from([("TOBY", []), ("EDWARD", ["EDWARD BELL"])]))
    @example(labels=[TALL, CLARA, GUARD], later=RESTATED, hers=GUARD, extra=None, new=("TOBY", []))
    def test_the_order_of_her_labels_makes_no_difference(self, labels, later, hers, extra, new):
        """A new person, or a new description in her own row, changes nothing either."""
        later = [(name, [*aliases, extra] if extra and name == hers else aliases) for name, aliases in [*later, new]]
        self.check((labels[0], labels[1:]), later, {CLARA, GUARD, TALL} | ({extra} - {None}), {"MILES", "MILES VANE"}, {new[0], *new[1]})

    def test_a_chain_of_rows_is_one_person(self):
        """No row says that CLARA HART is the tall man, but THE GUARD is in both rows. She keeps all her labels, and MILES gets his row."""
        for own, later in (([TALL, CLARA, GUARD], [(GUARD, [TALL]), (CLARA, [GUARD]), (TALL, [])]),
                           ([GUARD, CLARA, HART], [(CLARA, [HART]), (HART, [GUARD]), (GUARD, [])]),
                           ([GUARD, CLARA, HART], [(HART, [CLARA, GUARD]), (CLARA, [GUARD]), (GUARD, [CLARA])]),
                           ([GUARD, CLARA, "MISS HART"], [(CLARA, ["MISS HART"]), ("MISS HART", [GUARD]), (GUARD, [])]),
                           (["CLARA", CLARA, HART], [(HART, ["CLARA"]), (CLARA, [HART]), ("CLARA", [])])):
            with self.subTest(own=own, later=later):
                self.check((own[0], own[1:]), [*later, ("MILES", ["MILES VANE"])], {*own}, {"MILES", "MILES VANE"}, text=ENGLISH + TITLED)

    def test_a_reply_that_can_be_about_two_people_is_still_refused(self):
        """Then the model must say whose label it is, as before."""
        chain = [(GUARD, [TALL]), (CLARA, [GUARD]), (TALL, [])]
        for own, later in (([TALL, CLARA, GUARD], [*RESTATED, ("TOBY", [GUARD])]), ([TALL, CLARA, GUARD], [*chain, ("TOBY", [CLARA])]),
                           ([TALL, CLARA, GUARD], [chain[0], (CLARA, [GUARD, "MABEL"]), chain[2]]),
                           ([GUARD, CLARA, "MILES"], [(CLARA, ["MILES"]), ("MILES", [GUARD]), (GUARD, [])]),
                           (["CLARA", CLARA, HART], [(HART, [CLARA]), ("CLARA", []), (CLARA, ["THE COOK"])])):
            with self.subTest(own=own, later=later):
                _, _, _, report = build_parts([[(own[0], own[1:]), ("MABEL", [])], later], ENGLISH + TITLED)
                self.assertEqual([("completed", 1), ("refused", 3)], [(part["status"], part["attempts"]) for part in report])

    def test_a_reply_that_fits_is_read_as_it_is(self):
        """As one row, THE HARTS [CLARA, MILES] would be a group with two people, and the part would be refused."""
        report = build_parts([[("THE HARTS", ["CLARA"])], [("CLARA", ["THE HARTS", "MILES"]), ("THE HARTS", [])]], ENGLISH + TITLED + write_text("the Harts"))[3]
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        # With her name first, this reply always passed, and each row became a speaker of its own.
        self.check((CLARA, [GUARD, TALL]), [(TALL, [GUARD]), (GUARD, []), (CLARA, [TALL])], {CLARA}, {GUARD}, {TALL})

    def test_which_rows_are_one_person(self):
        text = ENGLISH + write_text("Clara")

        def get_rows(*rows, people=((TALL, CLARA, GUARD), ("MABEL", "THE COOK")), contested=()):
            keys = [[*map(get_key, labels)] for labels in people]
            prior = {key: (own[0], frozenset(own[1:]), labels) for own, labels in zip(keys, people, strict=True) for key in own}
            rows = [{"name": name, "aliases": [*aliases]} for name, *aliases in rows]
            return [(row["name"], *row["aliases"]) for row in paul_cast_identity._get_rows_per_known_person(rows, prior, text, {*contested})]

        toby, chain = ("TOBY", "TOBY HART"), [(CLARA, GUARD), (GUARD, TALL)]
        for rows, expected in (([toby, *chain, (TALL, GUARD)], [toby, (TALL, CLARA, GUARD)]),
                               ([chain[0], toby, (GUARD, "THE OLD MAN")], [(CLARA, GUARD, "THE OLD MAN"), toby]),
                               ([chain[0], (TALL, "THE OLD MAN"), chain[1]], [(TALL, CLARA, GUARD, "THE OLD MAN")])):
            self.assertEqual(expected, get_rows(*rows))
        for rows in ([(GUARD, TALL)], [(CLARA,), (GUARD, TALL)], [(CLARA, "THE OLD MAN"), (GUARD, "THE OLD MAN")],        # Her rows share no label of hers.
                     [*chain, ("TOBY", GUARD)], [*chain, ("THE OLD MAN", GUARD)], [*chain, ("MABEL", TALL)], [(CLARA, GUARD, "THE COOK"), chain[1]], [*chain, (GUARD, "MILES")]):
            self.assertEqual(rows, get_rows(*rows))
        self.assertEqual(chain, get_rows(*chain, contested=[get_key(TALL)]))
        long = [*chain, (TALL, "THE FAT MAN"), ("THE FAT MAN",)]
        self.assertEqual([(CLARA, GUARD, TALL, "THE FAT MAN")], get_rows(*long, people=[(CLARA, TALL, GUARD, "THE FAT MAN")]))
        # CLARA and HART are one person if the cast or the reply has CLARA HART.
        self.assertEqual([(GUARD, "CLARA", HART)], get_rows(("CLARA", GUARD), (HART, GUARD), people=[(GUARD, CLARA, "CLARA", HART)]))
        self.assertEqual([(GUARD, "CLARA", CLARA)], get_rows(("CLARA", CLARA, GUARD), (GUARD, "CLARA"), people=[(GUARD, "CLARA")]))

    def test_a_second_claim_still_counts(self):
        """TOBY claims the tall man too. That is a dispute, whichever label leads her first row."""
        for labels in itertools.permutations([CLARA, GUARD, TALL]):
            with self.subTest(labels=labels):
                cast, _, _, _ = build_parts([[(labels[0], labels[1:])], [*RESTATED, ("TOBY", [TALL])]], ENGLISH)
                self.assertFalse([group for group in get_groups(cast) if {"TOBY", CLARA} <= group])


class FamilyClaimTests(unittest.TestCase):
    """#4594. MISS HART can be CLARA HART, and CLARA [THE GUARD] is a claim of CLARA HART's if a row has both names."""

    def check(self, windows, *groups, text=ENGLISH + TITLED):
        for clear in (True, False):
            with self.subTest(windows=windows, clear=clear):
                cast, _, model, report = build_parts(windows, text, clear=clear)
                self.assertEqual({"completed"}, {part["status"] for part in report})
                self.assertEqual({*map(frozenset, groups)}, get_groups(cast))
                self.assertLessEqual(len(model.questions), 5)

    def test_a_titled_family_name_does_not_go_to_another_person(self):
        for names, text in itertools.product((["MISS HART", "MILES"], ["MILES", "MISS HART"]), (ENGLISH, ONE_HART)):
            self.check([[(CLARA, [GUARD])], [("MILES", [GUARD])], [(GUARD, names)]], {CLARA}, {"MISS HART"}, {"MILES"}, {GUARD}, text=text + TITLED)

    def test_a_titled_family_name_stays_with_its_own_person(self):
        for names in (["MISS HART", CLARA], [CLARA, "MISS HART"]):
            self.check([[(CLARA, [GUARD])], [(GUARD, names)]], {CLARA, "MISS HART", GUARD})
        self.check([[(CLARA, [GUARD])], [("TOBY HART", [GUARD])], [(GUARD, ["MISS HART", "TOBY HART"])]],
                   {CLARA}, {"TOBY HART", "MISS HART"}, {GUARD})
        self.check([[(CLARA, [GUARD])], [("TOBY HART", ["MR. HART", GUARD])], [(GUARD, ["MISS HART", "TOBY HART"])]],
                   {CLARA}, {"TOBY HART", "MR. HART"}, {"MISS HART"}, {GUARD})
        for names in (["MISS HART", "TOBY HART"], ["TOBY HART", "MISS HART"]):      # She is known by this title, so nothing says that it is his.
            self.check([[("MISS CLARA HART", [GUARD])], [(GUARD, names)]], {"MISS CLARA HART", CLARA}, {"TOBY HART"}, {"MISS HART"}, {GUARD},
                       text=ENGLISH + TITLED + write_text("Miss Clara Hart"))

    def test_a_title_that_the_claimant_does_not_have_proves_nothing(self):
        """MISS HART is not MR. TOBY HART, so the row still says that she is MABEL."""
        for him in (("MR. TOBY HART", [GUARD]), ("TOBY HART", ["MR. HART", GUARD])):
            self.check([[him], [("MABEL", [GUARD])], [(GUARD, ["MISS HART", "MABEL"])]],
                       {"TOBY HART", him[0], *him[1]} - {GUARD}, {"MABEL", "MISS HART"}, {GUARD})

    def test_only_a_name_is_a_claim_on_her_family_name(self):
        """THE HART COUSIN is a description of MILES. It doesn't say that HART is his name."""
        self.check([[("MILES", [GUARD, "THE HART COUSIN"])], [(GUARD, [HART, "TOBY"])]], {"MILES", "THE HART COUSIN"}, {HART, "TOBY"}, {GUARD},
                   text=ENGLISH + write_text("the Hart cousin"))

    def test_which_titled_names_can_be_the_same_person(self):
        for label, other, more, expected in (
                ("MISS HART", CLARA, (), True), ("MISS CLARA", CLARA, (), True), ("MRS. HART", CLARA, (), True), ("DOCTOR HART", CLARA, (), True),
                ("SEÑORA ORTEGA", "LUCÍA ORTEGA", (), True), ("FRAU KELLER", "ANNA KELLER", (), True), ("MR. ST. CLARE", "AUGUSTINE ST. CLARE", (), True),
                ("MISS HART", "DR. CLARA HART", (), False), ("MISS HART", "TOBY HART", ("MR. HART",), False), ("MISS HART", CLARA, ("MISS CLARA HART",), True),
                ("MRS. TOBY", "TOBY HART", (), False), ("MRS. TOBY HART", "TOBY HART", (), False), ("ST. CLARE", "EVA CLARE", (), False),
                (HART, CLARA, (), False), ("THE HART", CLARA, (), False), ("THE CAPTAIN", CLARA, (), False), ("MISS VANE", CLARA, (), False), ("MISS HART", "THE CAPTAIN", (), False)):
            with self.subTest(label=label, other=other, more=more):
                self.assertIs(expected, paul_cast_names._is_titled_name_of(label, other, more))

    def test_a_claim_under_her_short_name_counts_before_the_full_name_comes(self):
        claim, link, his = [("CLARA", [GUARD])], [(CLARA, ["CLARA"])], [("MILES", [GUARD])]
        for names in ([HART, "MILES"], ["MILES", HART]):
            for first in ([claim, link, his], [claim, his, link]):
                self.check([*first, [(GUARD, names)]], {"CLARA"}, {CLARA}, {HART}, {"MILES"}, {GUARD})
            self.check([link, claim, his, [(GUARD, names)]], {"CLARA", CLARA}, {HART}, {"MILES"}, {GUARD})

    def test_only_a_row_that_a_name_leads_links_two_names(self):
        """THE TALL MAN [CLARA, TOBY HART] can be about two people, and TOBY HART [THE TALL MAN] has no name in common with CLARA."""
        for link in ([("CLARA", [GUARD])], [(TALL, ["CLARA", "TOBY HART"])]), ([("CLARA", [GUARD, TALL])], [("TOBY HART", [TALL])]):
            groups = get_groups(build_parts([*link, [(GUARD, [HART, "MILES"])]], ENGLISH + TITLED)[0])
            self.assertIn({HART, "MILES"}, groups)

    def test_her_family_name_still_goes_with_her_short_name(self):
        """CLARA HART [CLARA] says whose name CLARA is, so HART in THE GUARD [HART, CLARA] is no stranger's."""
        for names in ([HART, "CLARA"], ["CLARA", HART]):
            self.check([[("CLARA", [GUARD])], [(CLARA, ["CLARA"])], [(GUARD, names)]], {"CLARA", HART, GUARD}, {CLARA})

    def test_a_person_with_another_row_does_not_get_the_other_names(self):
        """MR. HART leaves the row of the guard. CLARA HART is the old man here, so TOBY is not hers."""
        reply = [(GUARD, [CLARA, "MR. HART", "TOBY"]), ("THE OLD MAN", [CLARA, "THE COOK"])]
        for last in (reply, reply[::-1]):
            self.check([[(GUARD, [CLARA])], last], {CLARA}, {"MR. HART"}, {"TOBY"}, {GUARD}, {"THE OLD MAN", "THE COOK"})

    @given(name=st.sampled_from([HART, "MISS HART"]), claim=st.sampled_from([[(CLARA, [GUARD])], [("CLARA", [GUARD])], [(GUARD, ["CLARA"])], [(GUARD, [CLARA])]]),
           first=st.permutations([[(CLARA, ["CLARA"])], [("MILES", [GUARD])], None]), swap=st.booleans(), extra=st.sampled_from([(), (TALL,)]),
           later=st.sampled_from([[], [[("MILES", [])]], [[(TALL, [])]]]), clear=st.booleans())
    @example(name="MISS HART", claim=[(CLARA, [GUARD])], first=[None, [("MILES", [GUARD])], [(CLARA, ["CLARA"])]], swap=False, extra=(), later=[], clear=True)
    @example(name=HART, claim=[("CLARA", [GUARD])], first=[None, [(CLARA, ["CLARA"])], [("MILES", [GUARD])]], swap=False, extra=(), later=[], clear=True)
    def test_the_guard_never_gives_her_name_to_miles(self, name, claim, first, swap, extra, later, clear):
        names = ["MILES", name] if swap else [name, "MILES"]
        windows = [*(claim if reply is None else reply for reply in first), [(GUARD, [*names, *extra])], *later]
        cast, _, model, _ = build_parts(windows, ENGLISH + TITLED, clear=clear)
        self.assertFalse(any({name, "MILES"} <= group for group in get_groups(cast)), (windows, cast))
        self.assertLessEqual(len(model.questions), 20)


class GroupNameTests(unittest.TestCase):
    """#4622. THECROWD has the same key as THE CROWD, so it names nobody if another row has the group."""

    def check(self, rows, *expected):
        expected = sorted(tuple(row) for row in expected)
        self.assertEqual(expected, get_rows(build_whole(rows, WITH_CROWD)[0]))
        for windows in ([rows], [rows[::-1]], [[row] for row in rows], [[row] for row in rows[::-1]]):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, WITH_CROWD)
                self.assertEqual({"completed"}, {part["status"] for part in report})
                self.assertEqual(expected, get_rows(cast))

    def test_both_builds_keep_the_description_as_the_name(self):
        self.check([(GUARD, [CROWD]), (TALL, [UNSPACED])], (GUARD,), (TALL,))

    def test_a_person_does_not_get_the_lines_of_the_crowd(self):
        self.check([(GUARD, [CROWD]), ("TOBY", [UNSPACED, "MILES"])], (GUARD,), ("TOBY", "MILES"))
        self.check([(CROWD, []), (TALL, [UNSPACED])], (CROWD,), (TALL,))
        self.check([(CROWD, []), ("TOBY", [UNSPACED])], (CROWD,), ("TOBY",))
        self.check([(GUARD, [UNSPACED]), (TALL, [UNSPACED, CROWD])], (GUARD,), (TALL,))
        self.check([(UNSPACED, []), (GUARD, [CROWD]), ("TOBY", [UNSPACED])], (UNSPACED,), (GUARD,), ("TOBY",))

    def test_a_later_part_remembers_the_group(self):
        """The merge would get MILES as a name of the crowd, and he would be in no row."""
        for between in ([], [[("THE SOLDIERS", [])]]):
            cast, _, _, _ = build_parts([[(CROWD, [])], *between, [(GUARD, [UNSPACED, "MILES"])]], WITH_CROWD)
            self.assertEqual({(CROWD,), (GUARD, "MILES")}, {*get_rows(cast)} - {("THE SOLDIERS",)})

    def test_the_drop_names_the_reason(self):
        for windows in ([[(GUARD, [CROWD]), (TALL, [UNSPACED])]], [[(TALL, [UNSPACED])], [(GUARD, [CROWD])]]):
            dropped = build_parts(windows, WITH_CROWD)[1]
            self.assertIn((UNSPACED, TALL, paul_cast_names._SEPARATE_SPEAKER_REASON), dropped)

    def test_a_label_that_nobody_disputes_stays(self):
        """Only one row has it, or it leads a row of its own. Both builds did this before."""
        self.check([(TALL, [UNSPACED])], (TALL, UNSPACED))
        self.check([(UNSPACED, [TALL]), (GUARD, [CROWD])], (UNSPACED, TALL), (GUARD,))

    def test_the_group_does_not_take_a_person(self):
        """THE CROWD in one row and THECROWD [THE GUARD] in another gave the group an alias that no book accepts, or gave it to a person."""
        for windows in ([[("TOBY", [TALL])], [(CROWD, [TALL]), (UNSPACED, [GUARD])]],
                        [[("THE OLD MAN", ["MILES", UNSPACED])], [(UNSPACED, [TALL]), ("THE OLD MAN", [UNSPACED])], [("MILES", []), (CROWD, [])]]):
            with self.subTest(windows=windows):
                rows = get_rows(build_parts(windows, WITH_CROWD)[0])
                self.assertEqual([(CROWD,)], [row for row in rows if get_key(CROWD) in map(get_key, row)], rows)

    @given(rows=st.lists(st.tuples(st.sampled_from([GUARD, TALL, "TOBY", "MILES", CROWD, UNSPACED]),
                                   st.lists(st.sampled_from([CROWD, UNSPACED, TALL, GUARD, "MILES", CLARA]), max_size=2, unique=True)), min_size=2, max_size=5),
           size=st.integers(1, 3))
    @example(rows=[(GUARD, [CROWD]), (TALL, [UNSPACED])], size=2)
    @example(rows=[(TALL, [UNSPACED]), (GUARD, [CROWD])], size=1)
    @example(rows=[("TOBY", []), (CROWD, [TALL]), (UNSPACED, [GUARD])], size=3)
    def test_nobody_is_the_crowd(self, rows, size):
        """The finished cast is always one that a book accepts. ``build_parts`` checks that."""
        rows = [(name, [alias for alias in aliases if alias != name]) for name, aliases in rows]
        cast, _, _, report = build_parts([rows[start:start + size] for start in range(0, len(rows), size)], WITH_CROWD)
        group = get_key(CROWD)
        said = [{get_key(name), *map(get_key, aliases)} for name, aliases in rows if CROWD in (name, *aliases)]
        if {part["status"] for part in report} != {"completed"} or not said:
            return
        for row in cast:
            own = {*map(get_key, (row["name"], *row["aliases"]))}
            if group in own and get_key(row["name"]) != group:
                self.assertFalse([other for other in said if own.isdisjoint(other - {group}) and other != {group}], (rows, cast))


class FamilyCueTests(unittest.TestCase):
    """#4626. Step 2 sees the given name of each person who shares a family name with somebody else in the cast."""

    def load(self, *rows):
        cast = [{"name": name, "aliases": aliases} for name, *aliases in rows]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "cast.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"cast": cast, "provenance": {}}, stream)
            return load_cast(path)

    def get_cues(self, *rows):
        """{name: new labels} for the rows that got one."""
        found = self.load(*rows)
        self.assertEqual([row[0] for row in rows], found["names"])
        return {group[0]: group[len(row):] for row, group in zip(rows, found["alias_groups"], strict=True) if group[len(row):]}

    def test_the_prompt_says_which_lebrun_robert_is(self):
        cast = self.load(["ROBERT LEBRUN", "LEBRUN"], ["MADAME LEBRUN"], ["EDNA PONTELLIER", "MRS. PONTELLIER"], ["LÉONCE PONTELLIER", "MR. PONTELLIER"])
        batch = [{"type": "SPOKEN", "text": "Are you coming?"}]
        for variant in ("default", "michel2"):
            with self.subTest(variant=variant):
                _, prompt = get_attribute_sizing_request(batch, LLMGenParams(cast_aliases=True), cast["names"], None, None, variant=variant, cast=cast)
                rows = {row["name"]: row["aliases"] for row in json.loads(prompt.split("keep narration, UNKNOWN and groups separate):\n")[1])}
                self.assertEqual({"ROBERT LEBRUN": ["LEBRUN", "ROBERT"], "MADAME LEBRUN": [], "EDNA PONTELLIER": ["MRS. PONTELLIER", "EDNA"],
                                  "LÉONCE PONTELLIER": ["MR. PONTELLIER", "LÉONCE"]}, rows)
        self.assertEqual("ROBERT LEBRUN", cast["alias_to_name"]["ROBERT"])
        self.assertIn("ROBERT", cast["known_names"])

    def test_the_editor_and_a_cast_without_a_family_see_no_change(self):
        rows = [{"name": "ROBERT LEBRUN", "aliases": []}, {"name": "MADAME LEBRUN", "aliases": []}]
        self.assertEqual([["ROBERT LEBRUN"], ["MADAME LEBRUN"]], get_cast_from_data(rows)["alias_groups"])
        self.assertEqual({}, self.get_cues(["ROBERT LEBRUN"], ["ADÈLE RATIGNOLLE"], ["VICTOR"]))

    def test_a_title_comes_with_the_given_name(self):
        self.assertEqual({"MR. THADDEUS SHOLTO": ["THADDEUS", "MR. THADDEUS"], "BARTHOLOMEW SHOLTO": ["BARTHOLOMEW"]},
                         self.get_cues(["MR. THADDEUS SHOLTO"], ["BARTHOLOMEW SHOLTO"]))
        self.assertEqual({"MISS BINGLEY": ["CAROLINE"], "CHARLES BINGLEY": ["CHARLES"]},
                         self.get_cues(["MISS BINGLEY", "CAROLINE BINGLEY"], ["CHARLES BINGLEY", "MR. BINGLEY"]))

    def test_a_name_that_tells_nobody_apart_is_no_cue(self):
        for rows in ([["MR. PONTELLIER"], ["MRS. PONTELLIER"]],                         # The titles are in the prompt already.
                     [["CHARLES HAYTER"], ["CHARLES MUSGROVE"], ["MISS MUSGROVE"]],     # two people named Charles
                     [["MR. JOHN DASHWOOD"], ["MRS. JOHN DASHWOOD"]],                   # his wife
                     [["LADY JOHN RUSSELL"], ["MR. RUSSELL"]],
                     [["TOBY HART"], ["MISS HART"], ["COUSIN TOBY"]],
                     [["TOBY HART"], ["TOBY"], ["MISS HART"]], [["MARY-ANN HART"], ["MARYANN"], ["MISS HART"]], [["TOBY HART", "TOBY"], ["MISS HART"]],
                     [["EDWARD REED", "CHARLES REED"], ["MISS REED"]],                  # one person with two given names
                     [["OLD MAN"], ["TALL MAN"]], [["FIRST GUARD"], ["SECOND GUARD"]], [["THE OLD MAN"], ["THE TALL MAN"]],
                     [["OLD SALLY"], ["YOUNG SALLY"]], [["FRAU KELLER"], ["HERR KELLER"]], [["MADAME LEBRUN"], ["MONSIEUR LEBRUN"]],
                     [["KING OF HEARTS"], ["KNAVE OF HEARTS"]], [["J. HART"], ["MISS HART"]], [["VOICE A"], ["MAN A"]], [["ST. CLARE"], ["MISS CLARE"]],
                     [["BRIG. HART"], ["MISS HART"]], [["TOBY/MILES HART"], ["MISS HART"]], [["* TOBY HART"], ["MISS HART"]], [["HART, TOBY"], ["VANE, TOBY"]],
                     [["NARRATOR HART"], ["MISS HART"]], [["TWINS HART"], ["MISS HART"]]):       # A cast with the alias NARRATOR doesn't load.
            with self.subTest(rows=rows):
                self.assertEqual({}, self.get_cues(*rows))

    @given(rows=st.lists(st.tuples(st.sampled_from(["", "", "MR. ", "MRS. ", "MISS ", "SIR ", "LADY ", "OLD ", "THE "]),
                                   st.sampled_from(["CLARA ", "TOBY ", "JOHN ", "MARY-ANN ", ""]), st.sampled_from(["HART", "VANE", "ST. CLARE", "CLARA", "BAKER"])),
                         min_size=2, max_size=6, unique=True), joined=st.booleans())
    @example(rows=[("", "TOBY ", "HART"), ("MRS. ", "", "HART")], joined=False)
    def test_a_cue_never_fits_two_people(self, rows, joined):
        labels = ["".join(row) for row in rows]
        groups = [labels[:2], *([label] for label in labels[2:])] if joined else [[label] for label in labels]
        before = get_cast_from_data([{"name": name, "aliases": aliases} for name, *aliases in groups])
        after = self.load(*groups)
        self.assertEqual(before["names"], after["names"])
        self.assertLessEqual(before["alias_to_name"].items(), after["alias_to_name"].items())
        for group, more in zip(groups, after["alias_groups"], strict=True):
            self.assertEqual(group, more[:len(group)])
            others = {word for other in groups if other is not group for label in other for word in label.split()}
            for cue in more[len(group):]:
                self.assertNotIn(cue.split()[-1], others)
                self.assertTrue(any(label.startswith(cue + " ") or f" {cue} " in label for label in group), (cue, group))
                self.assertFalse(cue.startswith(("MRS.", "OLD", "THE")), cue)


if __name__ == "__main__":
    unittest.main()
