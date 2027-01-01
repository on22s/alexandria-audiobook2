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
from luke_group_labels import _EU_PERSONAL_TITLES
from roxy_quote_vocabulary import NAME_TITLE_PREFIXES
from speaker_identity import get_speaker_identity_key as get_key
from sylphiette_annotate_steps import _get_speaker_sieve, get_attribute_sizing_request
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

    def test_an_existing_family_title_separates_opposite_titles(self):
        examples = (
            ("TOBY HART", "MR. HART", "MISS HART"),
            ("CLARA HART", "MISS HART", "MR. HART"),
            ("RAÚL VEGA", "SEÑOR VEGA", "SEÑORA VEGA"),
        )
        text = ENGLISH + TITLED + write_text("Raúl Vega, Señor Vega, Señora Vega")
        for full, own, other in examples:
            for aliases in ([full, other], [other, full]):
                self.check([[(full, [own, GUARD])], [(GUARD, aliases)]],
                           {full, own}, {other}, {GUARD}, text=text)

    def test_a_bare_repetition_keeps_established_title_evidence(self):
        first = [("TOBY HART", ["MR. HART", GUARD])]
        last = [("TOBY HART", []), (GUARD, ["MISS HART", "MABEL"])]
        for rows in (last, last[::-1]):
            self.check([first, [("MABEL", [GUARD])], rows],
                       {"TOBY HART", "MR. HART"}, {"MABEL", "MISS HART"}, {GUARD})

    def test_a_professional_title_leaves_the_rival_claim_open(self):
        self.check([[("DR. CLARA HART", [GUARD])], [("MILES", [GUARD])], [(GUARD, ["MISS HART", "MILES"])]],
                   {"DR. CLARA HART", CLARA}, {"MISS HART"}, {"MILES"}, {GUARD},
                   text=ENGLISH + TITLED + write_text("Dr. Clara Hart"))

    def test_only_a_name_is_a_claim_on_her_family_name(self):
        """THE HART COUSIN is a description of MILES. It doesn't say that HART is his name."""
        self.check([[("MILES", [GUARD, "THE HART COUSIN"])], [(GUARD, [HART, "TOBY"])]], {"MILES", "THE HART COUSIN"}, {HART, "TOBY"}, {GUARD},
                   text=ENGLISH + write_text("the Hart cousin"))

    def test_which_titled_names_can_be_the_same_person(self):
        for label, other, more, expected in (
                ("MISS HART", CLARA, (), True), ("MISS CLARA", CLARA, (), True), ("MRS. HART", CLARA, (), True), ("DOCTOR HART", CLARA, (), True),
                ("SEÑORA ORTEGA", "LUCÍA ORTEGA", (), True), ("FRAU KELLER", "ANNA KELLER", (), True), ("MR. ST. CLARE", "AUGUSTINE ST. CLARE", (), True),
                ("MISS HART", "DR. CLARA HART", (), True), ("MISS HART", "TOBY HART", ("MR. HART",), False), ("MISS HART", CLARA, ("MISS CLARA HART",), True),
                ("DR. HART", CLARA, ("MISS HART",), True), ("CAPTAIN HART", "DR. TOBY HART", ("MR. HART",), True), ("MR. HART", "SIR TOBY HART", (), True),
                ("LADY HART", "SIR TOBY HART", (), False), ("LADY HART", CLARA, ("MISS HART",), True), ("MISS HART", CLARA, ("MRS. HART",), False),
                ("MRS. HART", CLARA, ("MISS HART", "MRS. HART"), True), ("KING HART", CLARA, ("QUEEN HART",), False),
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


class TwoOfAFamilyTests(unittest.TestCase):
    """#4594. MR. HART and MISS HART never get one voice, in whatever order the replies come."""

    PAIRS = (("TOBY HART", "MR. HART", "MISS HART"), ("CLARA HART", "MRS. HART", "MR. HART"), ("SIR TOBY HART", "MR. HART", "LADY HART"),
             ("KARL KELLER", "HERR KELLER", "FRAU KELLER"), ("ANNA KELLER", "FRÄULEIN KELLER", "HERR KELLER"),
             ("ROBERT LEBRUN", "MONSIEUR LEBRUN", "MADAME LEBRUN"), ("RAÚL VEGA", "SEÑOR VEGA", "SEÑORITA VEGA"),
             ("PIETRO CONTI", "SIGNOR CONTI", "SIGNORA CONTI"), ("RUI COSTA", "SENHOR COSTA", "SENHORA COSTA"),
             ("ИВАН ПЕТРОВ", "ГОСПОДИН ПЕТРОВ", "ГОСПОЖА ПЕТРОВ"))
    TEXT = ENGLISH + TITLED + write_text("Dr. Clara Hart, Captain Hart, Dr. Hart, " + ", ".join(
        " ".join(word if word.endswith(".") and len(word) < 3 else word.capitalize() for word in label.split()) for labels in PAIRS for label in labels))
    TITLES = ("MR. HART", "MISS HART", "MRS. HART", "LADY HART", "SIR TOBY HART", "MR. TOBY HART", "MISS CLARA HART")
    MENS = {"MR. HART", "SIR TOBY HART", "MR. TOBY HART"}

    def check(self, windows, *groups):
        cast, _, _, report = build_parts(windows, self.TEXT)
        self.assertEqual({"completed"}, {part["status"] for part in report})
        self.assertEqual({*map(frozenset, groups)}, get_groups(cast))

    def test_the_other_title_leaves_the_row_in_each_language(self):
        """Who THE GUARD is depends on the order. The names don't."""
        for name, own, other in self.PAIRS:
            first, last = (name, [own, GUARD]), (GUARD, [name, other])
            for windows in ([[first], [last]], [[last], [first]], [[first, last]], [[last, first]]):
                for cast in (build_parts(windows, self.TEXT)[0], build_whole([row for window in windows for row in window], self.TEXT)[0]):
                    with self.subTest(windows=windows):
                        self.assertEqual({frozenset({name, own}), frozenset({other})}, {group - {GUARD} for group in get_groups(cast)} - {frozenset()})

    def test_a_row_that_a_name_leads_cannot_have_both_titles(self):
        """No reply says which title is his. So he gets none, and both people stay in the cast. One reply with only his title is enough."""
        self.check([[("TOBY HART", ["MR. HART"])], [("TOBY HART", ["MR. HART", "MISS HART"])]], {"TOBY HART", "MR. HART"}, {"MISS HART"})
        for windows in ([[("TOBY HART", ["MR. HART", "MISS HART"])]], [[("TOBY HART", ["MR. HART"])], [("TOBY HART", ["MISS HART"])]]):
            self.check(windows, {"TOBY HART"}, {"MR. HART"}, {"MISS HART"})
        self.check([[("TOBY HART", ["MR. HART"])], [("TOBY HART", ["MR. TOBY HART", "MISS HART"])]], {"TOBY HART", "MR. HART", "MR. TOBY HART"}, {"MISS HART"})
        self.check([[("TOBY HART", ["MR. HART", "MISS HART"])], [("MISS HART", [])]], {"TOBY HART"}, {"MR. HART"}, {"MISS HART"})
        self.check([[("MILES", ["SIR TOBY HART"])], [("MILES", ["LADY HART"])]], {"MILES"}, {"SIR TOBY HART"}, {"LADY HART"})
        self.check([[("MR. HART", ["MISS HART"])]], {"MR. HART"}, {"MISS HART"})
        self.check([[("MR. HART", ["MISS HART", "TOBY HART"])]], {"MR. HART", "TOBY HART"}, {"MISS HART"})
        self.check([[("MR. HART", [GUARD])], [(GUARD, ["MR. HART", "MISS HART"])]], {"MR. HART"}, {"MISS HART"}, {GUARD})

    def test_the_report_says_who_left_the_row(self):
        windows = [[("TOBY HART", ["MR. HART"])], [("TOBY HART", ["MR. HART", "MISS HART"])]]
        self.assertIn(("MISS HART", "TOBY HART", paul_cast_identity._FAMILY_TITLES_REASON), build_parts(windows, self.TEXT)[1])
        dropped = build_parts([[(GUARD, [CROWD]), (TALL, [UNSPACED])], *windows], WITH_CROWD + self.TEXT)[1]       # The report keeps the other drops.
        self.assertLessEqual({("MISS HART", "TOBY HART", paul_cast_identity._FAMILY_TITLES_REASON), (UNSPACED, TALL, paul_cast_names._SEPARATE_SPEAKER_REASON)},
                             {*dropped})

    def test_which_labels_are_two_people_of_one_family(self):
        for label, other, expected in (("MR. HART", "MISS HART", True), ("MR. TOBY HART", "MISS CLARA HART", True), ("LORD JOHN", "LADY JOHN RUSSELL", True),
                                       ("MISS HART", "MRS. HART", False), ("MR. HART", "DR. HART", False), ("MR. HART", "MISS VANE", False),
                                       ("MR. TOBY SMITH-JONES", "MISS CLARA SMITH JONES", True), ("MR. SMITH-JONES-LEE", "MISS CLARA SMITH-JONES LEE", True),
                                       ("MR. TOBY HART", "MISS TOBY VANE", False), ("MR. MCKAY", "MISS KAY", False), ("MR. HART", "THE QUEEN", False),
                                       ("MR. HART", CLARA, False), ("THE KING", "THE QUEEN", False)):       # A title without a name is a description.
            with self.subTest(label=label, other=other):
                self.assertEqual([expected] * 2, [paul_cast_names._are_two_of_a_family(*pair) for pair in ((label, other), (other, label))])

    def test_a_person_is_no_rival_of_herself(self):
        """DR. CLARA HART is known with THE GUARD. In THE GUARD [DR. CLARA HART, MISS HART], that is still her."""
        for name, title, short in (("DR. CLARA HART", "MISS HART", CLARA), ("SIR TOBY HART", "MR. HART", "TOBY HART")):
            for more in (title, "MILES"):
                for aliases in ([name, more], [more, name]):
                    self.check([[(name, [GUARD])], [(GUARD, aliases)]], {name, short, more, GUARD})

    def test_a_rank_or_a_job_goes_with_any_form_of_address(self):
        for name, own, title in (("TOBY HART", "CAPTAIN HART", "MR. HART"), (CLARA, "DR. HART", "MISS HART"), ("TOBY HART", "MR. HART", "CAPTAIN HART"),
                                 (CLARA, "MISS HART", "MRS. HART")):
            self.check([[(name, [own, GUARD])], [(GUARD, [name, title])]], {name, own, title, GUARD})
            if own != "MISS HART":          # The same title is a claim. So it doesn't go to MILES.
                self.check([[(name, [own, GUARD])], [("MILES", [GUARD])], [(GUARD, [title, "MILES"])]], {name, own}, {title}, {"MILES"}, {GUARD})

    def test_a_relative_with_a_row_of_her_own_keeps_her_labels(self):
        """THE GUARD [TOBY HART, MR. HART, MISS HART] is wrong about her. The row MISS HART [THE TALL MAN] is not."""
        for hers in (("MISS HART", [TALL]), (CLARA, ["MISS HART", TALL])):
            her, wrong = {hers[0], *hers[1]}, (GUARD, ["TOBY HART", "MR. HART", "MISS HART"])
            for rows in ([wrong, hers], [hers, wrong]):
                self.check([[("TOBY HART", [GUARD])], rows], {"TOBY HART", "MR. HART", GUARD}, her)

    def test_a_wrong_row_of_a_description_takes_no_title_from_its_owner(self):
        him, her, wrong = ("TOBY HART", ["MR. HART"]), (CLARA, ["MISS HART"]), (GUARD, ["MR. HART", "MISS HART"])
        for windows in ([[him, her, wrong]], [[wrong, her, him]], [[him, her], [wrong]],
                        [[her], [("TOBY HART", ["MR. HART", GUARD])], [(GUARD, [CLARA, "MISS HART", "MR. HART"]), ("TOBY HART", [])]]):
            self.check(windows, {"TOBY HART", "MR. HART"}, {CLARA, "MISS HART"}, {GUARD})

    def test_a_row_about_two_relatives_says_nothing_about_a_third_name(self):
        """MILES can be Mr. Hart or somebody else, so he gets a row. If TOBY HART is known as MR. TOBY HART, DR. CLARA HART stays with him as on base."""
        self.check([[(GUARD, ["MR. HART", "LADY HART", "MILES"])]], {"MR. HART"}, {"LADY HART"}, {"MILES"}, {GUARD})
        self.check([[(GUARD, ["SIR TOBY HART", "CAPTAIN HART", "MISS HART"])]], {"SIR TOBY HART"}, {"CAPTAIN HART"}, {"MISS HART"}, {GUARD})
        self.check([[(GUARD, ["TOBY HART", "MR. TOBY HART"])], [(GUARD, ["LADY HART", "DR. CLARA HART", "MR. TOBY HART"])]],
                   {"TOBY HART", "MR. TOBY HART", "DR. CLARA HART"}, {"LADY HART"}, {GUARD})

    def test_a_claim_in_the_same_reply_counts(self):
        """THE GUARD [MILES, TOBY HART] can be about SIR TOBY HART, who has THE GUARD in the same reply. So Miles doesn't get his name."""
        self.check([[(GUARD, ["MILES", "TOBY HART"]), ("SIR TOBY HART", [GUARD])]], {"SIR TOBY HART"}, {"MILES"}, {"TOBY HART"}, {GUARD})

    def test_a_second_family_in_the_row_is_separated_too(self):
        rows = [("TOBY HART", ["MR. HART", "MISS HART", "HERR KELLER", "FRAU KELLER"])]
        self.check([rows], *({label} for label in ("TOBY HART", "MR. HART", "MISS HART", "HERR KELLER", "FRAU KELLER")))
        self.check([[("TOBY HART", ["MR. HART"])], rows], {"TOBY HART", "MR. HART"}, *({label} for label in ("MISS HART", "HERR KELLER", "FRAU KELLER")))

    def test_recovering_held_aliases_keeps_family_titles_apart(self):
        man, woman, crowd = "MR. HART", "MISS HART", "A MAN IN THE CROWD"
        for aliases in ([man, woman], [woman, man]):
            first, second = [(crowd, aliases)], [(man, [])]
            for windows in ([first, second], [second, first]):
                with self.subTest(windows=windows):
                    cast, _, _, report = build_parts(windows, self.TEXT)
                    groups = get_groups(cast)
                    self.assertEqual({"completed"}, {part["status"] for part in report})
                    self.assertTrue({man, woman} <= set().union(*groups), groups)
                    self.assertFalse(any({man, woman} <= group for group in groups), groups)
        cast, _, _, _ = build_parts([[(crowd, [man])], [(man, [])]], self.TEXT)
        self.assertIn({man, crowd}, get_groups(cast))

    def test_a_held_alias_does_not_bring_her_back_to_his_row(self):
        woman, text = "A WOMAN IN THE CROWD", self.TEXT + write_text("a woman in the crowd")
        for windows in ([[("TOBY HART", ["MR. HART", "MISS HART"])], [("MISS HART", [woman])]],
                        [[("MR. HART", ["MISS HART"])], [("THE LANDLADY", [woman, "MISS HART"])]]):
            with self.subTest(windows=windows):
                groups = get_groups(build_parts(windows, text)[0])
                self.assertFalse(any({woman, "MISS HART"} & group and {"TOBY HART", "MR. HART"} & group for group in groups), groups)

    def test_the_check_after_held_aliases_uses_the_replies_and_reports_each_name(self):
        crowd, reason = "A MAN IN THE CROWD", paul_cast_identity._FAMILY_TITLES_REASON
        self.check([[(crowd, ["MISS HART", "TOBY HART"])], [("TOBY HART", ["MR. HART"])]], {"TOBY HART", "MR. HART", crowd}, {"MISS HART"})
        cast, dropped, _, _ = build_parts([[(crowd, ["MISS HART", "MR. HART"]), (crowd, [CLARA])]], self.TEXT)
        self.assertEqual({frozenset({label}) for label in (crowd, "MISS HART", "MR. HART", CLARA)}, get_groups(cast))
        self.assertLessEqual({("MISS HART", crowd, reason), ("MR. HART", crowd, reason), (CLARA, crowd, paul_cast_names._SEPARATE_SPEAKER_REASON)}, {*dropped})

    def test_a_compound_surname_keeps_opposite_titles_apart(self):
        for his, hers in itertools.combinations(("SMITH-JONES", "SMITH JONES", "SMITHJONES"), 2):
            man, woman = f"MR. TOBY {his}", f"MISS CLARA {hers}"
            text = self.TEXT + write_text(f"{man.title()}, {woman.title()}")
            for aliases in ([man, woman], [woman, man]):
                rows = [(GUARD, aliases)]
                for cast in (build_parts([rows], text)[0], build_whole(rows, text)[0]):
                    with self.subTest(aliases=aliases):
                        groups = get_groups(cast)
                        self.assertTrue({man, woman} <= set().union(*groups), groups)
                        self.assertFalse(any({man, woman} <= group for group in groups), groups)

    def test_the_title_sets_have_only_titles_that_the_app_knows(self):
        men, women = paul_cast_names._MENS_TITLES, paul_cast_names._WOMENS_TITLES
        self.assertEqual(frozenset(), men & women)
        self.assertEqual(frozenset(), (men | women) - NAME_TITLE_PREFIXES - _EU_PERSONAL_TITLES)
        for title in men | women:
            with self.subTest(title=title):
                self.assertEqual(({title}, "HART"), paul_cast_names._get_personal_titles_and_name(f"{title.upper()} HART"))

    @given(rows=st.lists(st.tuples(st.sampled_from([GUARD, "TOBY HART", CLARA, "MR. HART", "MISS HART"]),
                                   st.lists(st.sampled_from([GUARD, TALL, "TOBY HART", CLARA, *TITLES]), min_size=1, max_size=3, unique=True)),
                         min_size=2, max_size=4), cut=st.integers(0, 3))
    @example(rows=[("TOBY HART", ["MR. HART", GUARD]), (GUARD, ["TOBY HART", "MISS HART"])], cut=1)
    @example(rows=[(GUARD, ["TOBY HART", "MR. HART"]), (GUARD, ["TOBY HART", "MISS HART"])], cut=1)
    @example(rows=[("A MAN IN THE CROWD", ["MR. HART", "MISS HART"]), ("MR. HART", [])], cut=1)
    def test_no_row_ever_has_both_titles(self, rows, cut):
        rows = [(name, [alias for alias in aliases if alias != name]) for name, aliases in rows]
        for cast in (build_parts([window for window in (rows[:cut], rows[cut:]) if window], self.TEXT)[0], build_whole(rows, self.TEXT)[0]):
            for group in get_groups(cast):
                titled = group.intersection(self.TITLES)
                self.assertTrue(titled <= self.MENS or titled.isdisjoint(self.MENS), group)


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
    @example(rows=[(UNSPACED, [CROWD, TALL]), ("TOBY", [UNSPACED])], size=1)
    @example(rows=[(GUARD, [UNSPACED, "MILES"]), (UNSPACED, [CROWD, TALL])], size=1)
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

    def test_a_row_with_only_the_family_name_is_no_second_person_with_a_full_name(self):
        self.assertEqual({}, self.get_cues(["ROBERT LEBRUN"], ["LEBRUN"]))
        self.assertEqual({"ROBERT LEBRUN": ["ROBERT"]}, self.get_cues(["ROBERT LEBRUN"], ["LEBRUN"], ["MADAME LEBRUN"]))

    def test_the_editor_and_a_cast_without_a_family_see_no_change(self):
        rows = [{"name": "ROBERT LEBRUN", "aliases": []}, {"name": "MADAME LEBRUN", "aliases": []}]
        self.assertEqual([["ROBERT LEBRUN"], ["MADAME LEBRUN"]], get_cast_from_data(rows)["alias_groups"])
        self.assertEqual({}, self.get_cues(["ROBERT LEBRUN"], ["ADÈLE RATIGNOLLE"], ["VICTOR"]))

    def test_a_title_comes_with_the_given_name(self):
        self.assertEqual({"MR. THADDEUS SHOLTO": ["THADDEUS", "MR. THADDEUS"], "BARTHOLOMEW SHOLTO": ["BARTHOLOMEW"]},
                         self.get_cues(["MR. THADDEUS SHOLTO"], ["BARTHOLOMEW SHOLTO"]))
        self.assertEqual({"MISS BINGLEY": ["CAROLINE"], "CHARLES BINGLEY": ["CHARLES"]},
                         self.get_cues(["MISS BINGLEY", "CAROLINE BINGLEY"], ["CHARLES BINGLEY", "MR. BINGLEY"]))

    def test_ambiguous_compound_name_cannot_supply_a_cast_alias(self):
        for one, other, tag, expected in (("ÁNNE-MARIE", "ANNEMARIE", "Annemarie", {}),
                                          ("ANNE-MARIE", "ANNE MARIE", "Anne-Marie", {}),
                                          ("ANNE", "ANNE-MARIE", "Anne", {"ANNE-MARIE": "ANNE-MARIE REED"})):
            groups = ([f"{one} HART"], ["MISS HART"], [f"{other} REED"], ["MISS REED"])
            cast = self.load(*groups)
            with self.subTest(groups=groups):
                self.assertEqual(expected, cast["alias_to_name"])
                batch = [{"type": "SPOKEN", "text": "We can wait,"}]
                fixed, _ = _get_speaker_sieve(batch, [], {"source_text": f'"We can wait," {tag} said.', "cast": cast})
                self.assertEqual({}, fixed)

    @given(names=st.lists(st.tuples(st.sampled_from(["ANNE", "MARIE", "ANNE-MARIE", "ANNE MARIE", "ANNEMARIE", "ÁNNE-MARIE", "RAÚL", "RAUL", "D'ARCY", "DARCY"]),
                                    st.sampled_from(["HART", "REED"])), min_size=2, max_size=5, unique=True))
    @example(names=[("ÁNNE-MARIE", "HART"), ("ANNEMARIE", "REED")])
    @example(names=[("RAÚL", "HART"), ("ANNE", "HART")])
    def test_a_cue_has_one_person_whatever_the_spelling(self, names):
        """The key of a cue is in no other row, neither as a word nor as words in a row: ANNE MARIE is ANNEMARIE."""
        groups = list({get_key(label): [label] for label in map(" ".join, names)}.values())
        runs = []
        for [label] in groups:
            parts = [get_key(part) for part in label.replace("-", " ").split()]
            runs.append({"".join(parts[start:end]) for start, end in itertools.combinations(range(len(parts) + 1), 2)})
        for number, (group, more) in enumerate(zip(groups, self.load(*groups)["alias_groups"], strict=True)):
            for cue in more[len(group):]:
                self.assertFalse([other for other, its in enumerate(runs) if other != number and get_key(cue) in its], (cue, groups))

    def test_a_role_or_description_is_not_a_given_name(self):
        self.assertEqual({"SOPHIA CROFT": ["SOPHIA"]},
                         self.get_cues(["ADMIRAL CROFT"], ["SOPHIA CROFT"], ["ANOTHER ENEMY"], ["THIRD ENEMY"]))
        for label in ("SECOND CROFT", "SOMEONE CROFT", "SOMEONE ELSE", "UNNAMED CROFT", "SHE DEVIL", "SHE CROFT", "GOVERNOR CROFT",
                      "MALE VOICE", "MALE CROFT", "FEMALE CROFT", "GOD EMPEROR"):
            with self.subTest(label=label):
                self.assertEqual({}, self.get_cues([label], ["MISS " + label.split()[-1]]))
        for name in ("DAWN", "SUMMER", "GRACE", "ED"):      # They are words too, but also given names.
            self.assertEqual({f"{name} CROFT": [name]}, self.get_cues([f"{name} CROFT"], ["MISS CROFT"]))

    @given(name=st.sampled_from(["TOBY", "LÚCIA", "ÉVA", "ANNE-MARIE"]), surname=st.sampled_from(["HART", "VEGA", "REED"]),
           reverse=st.booleans())
    def test_each_unambiguous_given_name_is_exposed(self, name, surname, reverse):
        full = f"{name} {surname}"
        rows = [[full], [f"MISS {surname}"]]
        if reverse:
            rows.reverse()
        self.assertEqual({full: [name]}, self.get_cues(*rows))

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
