"""A reply in Cast in Parts that calls a known person by a new short or titled name, and labels that one reply uses as a group (#4679).

The tests write a reply as the issue does. "CLARA [CLARA HART]; THE GUARD []" has a row for CLARA with the alias CLARA HART and a row for
THE GUARD. All sentences are invented. The names are invented or come from public-domain novels.
"""
import itertools
import re
import unittest

import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import example, given
from hypothesis import strategies as st

import cast_list
import paul_cast_identity
import paul_cast_parts
from speaker_identity import get_speaker_identity_key as get_key
from tests.test_cast_identity_graph import ENGLISH, ONE_HART, build_parts, get_groups, is_one_row, write_text

FULL, GUARD, TALL = "CLARA HART", "THE GUARD", "THE TALL MAN"
HERS = (FULL, GUARD, TALL)
CROWD, UNSPACED = "THE CROWD", "THECROWD"
MILES, JIRO, ZHANG = ("MILES", ["MILES VANE"]), ("次郎", ["山本次郎"]), ("张三", ["张三丰"])
SENTENCES = {"MILES": "Now {} spoke. ", "次郎": "今日は{}が来た。", "张三": "{}说道。"}
TEXT = ENGLISH + write_text("Clara, Miss Clara, Miss Hart, Miss Clara Hart, Mr. Toby Hart, Nell, the crowd, Thecrowd, the Harts")

# What the first part says about one person, and replies of the next part about her. No reply gives her two rows for two people.
ONE_PERSON = {
    "CLARA HART [THE GUARD]": (
        # CLARA [MISS HART] says whose name CLARA is only with MISS HART [CLARA HART].
        "CLARA [MISS HART]; MISS HART [CLARA HART]", "CLARA [MISS CLARA]; MISS CLARA [CLARA HART]",
        "CLARA [MISS HART]; MISS HART [CLARA HART]; CLARA HART [THE GUARD]", "MISS CLARA [CLARA HART]; CLARA [CLARA HART]",
        "CLARA [CLARA HART]; THE GUARD [CLARA HART]", "MISS HART [CLARA HART]; THE GUARD [CLARA HART]", "MISS HART [CLARA HART]; THE GUARD [CLARA]",
        "THE GUARD [CLARA, MISS HART]; CLARA [CLARA HART]", "CLARA HART [THE GUARD]; THE GUARD [CLARA]",
        "CLARA HART [THE GUARD]; THE GUARD [CLARA, CLARA HART]", "CLARA HART [MISS HART]; CLARA [THE GUARD]; THE GUARD [CLARA]",
        # Two rows have the new name, and one of them has a new name or description more.
        "MISS HART [CLARA]; THE GUARD [CLARA]", "MISS CLARA [CLARA]; CLARA HART [CLARA]", "CLARA [CLARA HART]; MISS CLARA [CLARA]",
        "CLARA [MISS HART]; CLARA HART [MISS HART]", "CLARA HART [CLARA, THE GUARD]; THE GUARD [CLARA]", "THE TALL MAN [CLARA]; THE GUARD [CLARA]",
        "CLARA HART [CLARA]; THE GUARD [CLARA, THE TALL MAN]"),
    "CLARA HART [THE GUARD, THE TALL MAN]": (
        "CLARA [CLARA HART]; THE GUARD [CLARA]", "CLARA [CLARA HART]; THE GUARD [THE TALL MAN]", "MISS HART [CLARA HART]; THE GUARD [THE TALL MAN]",
        "MISS HART [CLARA HART]; THE GUARD [THE TALL MAN]; THE TALL MAN [MISS HART]",
        # Only her descriptions say whose name CLARA is.
        "CLARA [THE GUARD]; THE GUARD [CLARA HART]", "CLARA [THE GUARD]; THE GUARD [CLARA]", "CLARA [THE GUARD]; THE GUARD [THE TALL MAN]",
        "CLARA [THE GUARD]; THE GUARD [THE TALL MAN]; THE TALL MAN [CLARA HART]"),
    "CLARA HART [CLARA, THE GUARD]": (
        "MISS HART [CLARA HART]; CLARA [THE GUARD]", "MISS CLARA [CLARA HART]; CLARA [CLARA HART]", "MISS CLARA [CLARA]; CLARA [MISS CLARA]",
        # No new name.
        "CLARA HART []; THE GUARD [CLARA]", "CLARA [CLARA HART]; THE GUARD []", "CLARA [CLARA HART]; THE TALL MAN [CLARA]"),
    "CLARA HART [MISS HART, THE GUARD]": ("CLARA [MISS HART]; CLARA HART [THE GUARD]", "CLARA HART [MISS HART]; CLARA [THE GUARD]; THE GUARD [CLARA]"),
    "CLARA [CLARA HART, THE GUARD]": (
        "MISS HART [CLARA]; CLARA HART [THE GUARD]", "MISS HART [CLARA]; CLARA [MISS HART]", "MISS CLARA [CLARA]; CLARA [MISS CLARA]",
        "MISS CLARA [THE GUARD]; CLARA [MISS CLARA]", "MISS HART [CLARA HART, THE GUARD]; CLARA [THE GUARD]"),
    "MISS HART [CLARA HART, THE GUARD]": ("CLARA [MISS HART]; CLARA HART [THE GUARD]", "CLARA [MISS HART]; CLARA HART [CLARA]"),
    "THE GUARD [CLARA HART]": ("CLARA HART [THE GUARD]; THE GUARD [CLARA]", "CLARA [THE GUARD]; MISS HART [CLARA HART]"),
    "THE TALL MAN [CLARA HART, THE GUARD]": (
        "CLARA HART [THE GUARD]; THE GUARD [CLARA]", "CLARA [CLARA HART]; THE TALL MAN [THE GUARD]",
        "THE TALL MAN [CLARA]; MISS HART [THE GUARD]; THE GUARD [CLARA]",
        "THE TALL MAN [MISS CLARA]; CLARA [THE GUARD]; THE GUARD [MISS CLARA]"),
    # NELL doesn't fit CLARA HART. That says nothing against CLARA.
    "CLARA HART [NELL, THE GUARD]": (
        "CLARA [CLARA HART]; CLARA HART [THE GUARD, NELL]", "MISS HART [CLARA HART]; CLARA HART [THE GUARD, NELL]",
        "MISS CLARA HART [CLARA HART]; CLARA HART [THE GUARD]"),
    "THE GUARD [NELL, CLARA, MISS CLARA HART]": ("CLARA [MISS HART]; THE GUARD [NELL, CLARA HART]",),
    "CLARA HART [MISS HART]": ("MISS HART [CLARA HART]; THE GUARD [MISS HART]",),
    "CLARA HART [MISS CLARA, THE GUARD]": ("MISS CLARA [THE GUARD]; MISS HART [MISS CLARA, THE GUARD]",),
}


def read(reply):
    """[("CLARA", ["CLARA HART"]), ("THE GUARD", [])] for "CLARA [CLARA HART]; THE GUARD []"."""
    return [(name, [*filter(None, aliases.split(", "))]) for name, aliases in re.findall(r"([^;\s][^;]*?) \[(.*?)\]", reply)]


def write(rows):
    return "; ".join(f"{row['name']} [{', '.join(row['aliases'])}]" for row in rows)


def write_labels(*replies, other=MILES):
    """A text in the language of ``other``, with each label of that person and of the ``replies``. "the guard" has small letters: it is no name."""
    labels = dict.fromkeys(label for name, aliases in [*itertools.chain(*map(read, replies)), other] for label in (name, *aliases))
    return write_text(", ".join(label.lower() if re.match("THE |EL ", label) else label.title() for label in labels), SENTENCES[other[0]])


def get_rows(cast):
    return sorted((row["name"], *sorted(row["aliases"])) for row in cast)


def get_known(people, spellings=frozenset):
    """``prior`` as request_incremental_cast makes it: each key of a person gives her first key, her other keys and her labels."""
    labels = [(name, *aliases) for name, aliases in read(people)]
    keys = [[*map(get_key, its)] for its in labels]
    return {key: (own[0], frozenset(own[1:]), spellings(its)) for own, its in zip(keys, labels, strict=True) for key in own}


def get_first(labels):
    """An older ``prior`` has only the label that leads the person's row, as a string."""
    return labels[0]


class NewNameTests(unittest.TestCase):
    def check(self, first, *later, text=TEXT, questions=0, other=MILES):
        """Each part passes the first time, and all labels are one person's. Only the ``other`` one, whom each later reply has too, is somebody else."""
        hers = frozenset(label for reply in (first, *later) for name, aliases in reply for label in (name, *aliases))
        cast, _, model, report = build_parts([first, *([*reply, other] for reply in later)], text, people=[hers])
        self.assertEqual([("completed", 1)] * (len(later) + 1), [(part["status"], part["attempts"]) for part in report])
        self.assertEqual({hers, frozenset({other[0], *other[1]})}, get_groups(cast))
        self.assertLessEqual(len(model.questions), questions)

    def test_a_reply_with_a_new_name_keeps_the_part(self):
        """Both replies of the issue, in each order. The part was refused three times and MILES was lost, or CLARA got a row of her own."""
        for name, (one, two, three) in itertools.product(("CLARA", "MISS HART", "MISS CLARA HART"), itertools.permutations(HERS)):
            for later in (f"{name} [{FULL}]; {FULL} [{GUARD}]", f"{FULL} [{name}]; {name} [{FULL}]", f"{FULL} [{name}]; {name} [{FULL}, {TALL}]; {TALL} [{GUARD}]"):
                for reply in itertools.permutations(read(later)):
                    with self.subTest(lead=one, reply=reply):
                        # MISS CLARA HART has the full name in it, so THE TALL MAN [CLARA HART] can need a question, as in a reply with one row.
                        self.check([(one, [two, three])], reply, questions=name == "MISS CLARA HART")

    @given(rows=st.lists(st.tuples(st.sampled_from(["CLARA", "MISS HART", FULL]), st.lists(st.sampled_from([GUARD, TALL]), max_size=2, unique=True)),
                         min_size=1, max_size=4),
           hers=st.permutations(HERS), full_first=st.booleans(), times=st.integers(1, 3))
    @example(rows=[("CLARA", []), (FULL, [GUARD])], hers=[TALL, FULL, GUARD], full_first=True, times=1)
    @example(rows=[(FULL, []), ("MISS HART", [])], hers=[GUARD, FULL, TALL], full_first=False, times=2)
    @example(rows=[("CLARA", [GUARD]), ("CLARA", [TALL]), ("MISS HART", [GUARD])], hers=[FULL, GUARD, TALL], full_first=True, times=3)
    def test_each_row_with_her_full_name_is_about_her(self, rows, hers, full_first, times):
        """However many rows she has, whatever leads her saved row, and wherever the full name stands.

        If the reply comes back and CLARA HART leads no row, one question can ask if CLARA and THE TALL MAN are one person, as before.
        """
        later = [(name, [*aliases] if name == FULL else [FULL, *aliases] if full_first else [*aliases, FULL]) for name, aliases in rows]
        if len(later) == 1 and len(later[0][1]) == 1:       # A single row CLARA [CLARA HART] is for _get_reply_rows (#3973).
            later.append((FULL, []))
        questions = times > 1 and hers[0] != FULL and FULL not in (name for name, _ in later)
        self.check([(hers[0], [*hers[1:]])], *[later] * times, questions=questions)

    def test_other_replies_about_her(self):
        """The rows can stand in any order. When the reply comes back, its names are known, but it still says the same."""
        for first, replies in ONE_PERSON.items():
            for later in map(read, replies):
                for reply in itertools.permutations(later):
                    with self.subTest(first=first, reply=reply):
                        self.check(read(first), reply)
                for times in (2, 3):
                    with self.subTest(first=first, reply=later, times=times):
                        self.check(read(first), *[later] * times)

    def test_a_single_row_with_her_title(self):
        """MISS HART [CLARA HART] alone works as CLARA [CLARA HART] did: after THE TALL MAN [CLARA HART], the model says if she is one person."""
        for name, (one, two, three) in itertools.product(("CLARA", "MISS HART"), itertools.permutations(HERS)):
            with self.subTest(name=name, lead=one):
                self.check([(one, [two, three])], [(name, [FULL])], questions=one != FULL)

    def test_a_title_and_a_family_name_are_one_person(self):
        """MISS HART can be two sisters, but LADY HART and MRS. HART alone say nothing about a second woman. The first part had them already."""
        for first, *later in (("MRS. HART [LADY HART]", "LADY HART [ANNE HART, MRS. HART]"), ("MISS HART [NAN]", "MISS HART [ANNE HART]"),
                              ("MR. HART [CAPTAIN HART]", "MR. HART [CAPTAIN HART, TOBY HART]"),
                              ("MR. HART [CAPTAIN HART]; MR. HART [TOBY HART]", "TOBY HART [MR. HART]"),
                              # One row with a known name and a new one, whichever is the longer.
                              ("HART [MR. HART]", "MR. HART [CAPTAIN HART]"), ("HART [TOBY HART]", "TOBY HART [HART, MR. TOBY HART]"),
                              ("TOBY [MR. TOBY HART]", "MR. TOBY HART [TOBY HART]"), ("NELL [MISS CLARA HART, HART]", "MISS CLARA HART [HART, CLARA HART]"),
                              ("CLARA HART [NELL]", "CLARA HART [MISS CLARA HART]"), ("MISS CLARA HART [NELL]", "MISS CLARA HART [CLARA HART]"),
                              # BELL and MR. BELL in one row are one name. They say nothing about a second Bell.
                              ("CROW [MR. BELL, BELL, EDWARD BELL]", "BELL [MR. BELL]; CROW [BELL]"),
                              ("MISS BELL [BELL, ROSE BELL]", "ROSE BELL []; BELL [MISS BELL]"),
                              ("HART [EMMA HART, LADY HART, EMMA]", "HART [EMMA HART]; HART [THE WIDOW, LADY HART]"),
                              ("MARY ANNE HART [THE GUARD, THE TALL MAN]", "MARY [MARY ANNE HART]; THE GUARD [MARY ANNE]; THE TALL MAN [THE GUARD]")):
            for times in (1, 2):
                with self.subTest(first=first, later=later, times=times):
                    self.check(read(first), *map(read, later * times), text=write_labels(first, *later))

    def test_other_languages(self):
        for first, later, other in (
                ("田中花子 [守衛, 背の高い男]", "花子 [田中花子]; 田中花子 [守衛]", JIRO), ("守衛 [背の高い男, 田中花子]", "田中さん [田中花子]; 守衛 [背の高い男]", JIRO),
                ("王小明 [守卫, 高个子男人]", "小明 [王小明]; 王小明 [守卫]", ZHANG), ("守卫 [高个子男人, 王小明]", "王先生 [王小明]; 王小明 [守卫]", ZHANG),
                ("CLARA MOLINA [EL GUARDIA]", "SEÑORITA MOLINA [CLARA MOLINA]; CLARA MOLINA [EL GUARDIA]", MILES),
                ("EL HOMBRE ALTO [CLARA MOLINA, EL GUARDIA]", "CLARA MOLINA [CLARA]; CLARA [CLARA MOLINA]", MILES),
                ("佐藤先生 [佐藤蓮]", "佐藤先生 [蓮]", JIRO), ("守卫 [高个子男人, 王小明]", "王小明 [守卫]; 高个子男人 [小明, 王小明]; 守卫 [小明]", ZHANG)):
            for reply, times in itertools.product(itertools.permutations(read(later)), (1, 2)):
                with self.subTest(first=first, reply=reply, times=times):
                    self.check(read(first), *[reply] * times, text=write_labels(first, later, other=other), other=other)

    def test_a_title_after_the_name(self):
        """HANA-SAN and SATO-SENSEI are HANA SATO, as MISS HART is CLARA HART. 花子さん is 田中花子 too, but 店員さん is any shop clerk."""
        for full, names, others, guard, other in (
                ("HANA SATO", ("HANA-SAN", "SATO-SENSEI", "HANA SATO-SAN"), ("NORA-SAN", "THE LANDLADY"), GUARD, MILES),
                ("田中花子", ("花子さん", "田中先生", "花子君"), ("店員さん", "鈴木先生"), "守衛", JIRO),
                ("王小明", ("王先生", "小明先生"), ("李先生", "老师"), "守卫", ZHANG)):
            first = f"{full} [{guard}]"
            text = write_labels(first, *(f"{name} []" for name in (*names, *others)), other=other)
            for name in (*names, *others):
                later = f"{name} [{full}]; {full} [{guard}]"
                with self.subTest(name=name):
                    self.assertEqual(f"{full} [{guard}, {name}]" if name in names else later, self.get_new_rows(later, first, text=text))
                    if name in names:
                        self.check(read(first), read(later), text=text, other=other)

    def test_hart_can_be_toby_hart_too(self):
        """HART [CLARA HART] gives her the family name only if nobody else in the book has it, or if the reply has no other reading."""
        later = [("HART", [FULL]), (FULL, [GUARD])]
        for times in (1, 2):
            self.check([(FULL, [TALL, GUARD])], *[later] * times, text=ONE_HART)
        self.check([(TALL, [FULL, GUARD])], later)
        cast, _, _, _ = build_parts([[(FULL, [TALL, GUARD]), ("TOBY HART", [])], [*later, MILES]], TEXT)
        self.assertFalse(is_one_row(cast, FULL, "HART"), cast)

    def test_two_people_never_get_one_row(self):
        """A name or a description of hers can be in a row about somebody else. The part passes, so the people whom only this part has stay."""
        for first, later, one, two, other in (
                # MISS BENNET is each sister in turn. ANNE HART can be the sister of MARY ANNE HART.
                ("JANE BENNET [THE GUARD]", ("MISS BENNET [JANE BENNET]", "MISS BENNET [ELIZABETH BENNET]"), "JANE BENNET", "ELIZABETH BENNET", MILES),
                ("PABLO ORTEGA [EL GUARDIA]", ("SEÑOR ORTEGA [PABLO ORTEGA]", "SEÑOR ORTEGA [LUIS ORTEGA]"), "PABLO ORTEGA", "LUIS ORTEGA", MILES),
                ("ANNE [MISS HART, NAN]", ("MISS HART [THE COOK, MISS CLARA HART]",), "ANNE", "MISS CLARA HART", MILES),
                # TOBY HART is a Hart too, so HART doesn't say that LADY HART is the captain.
                ("CAPTAIN HART [HART]; TOBY HART []", ("LADY HART [HART, THE WIDOW]",), "CAPTAIN HART", "LADY HART", MILES),
                ("THE TALL MAN [HART, CAPTAIN HART]; TOBY HART []", ("MISS HART [THE COOK, HART]",), "CAPTAIN HART", "MISS HART", MILES),
                ("MARY ANNE HART [MISS HART]", ("MARY [MISS HART]; ANNE HART [MISS HART]",), "MARY ANNE HART", "ANNE HART", MILES),
                ("MARY ANNE HART [MISS HART, THE GUARD]", ("ANNE HART [MISS HART]; MARY ANNE HART [THE GUARD]",), "MARY ANNE HART", "ANNE HART", MILES),
                ("佐藤蓮子 [佐藤君]", ("蓮子 [佐藤君]; 佐藤蓮 [佐藤君]",), "佐藤蓮子", "佐藤蓮", JIRO),
                # The reply has a row for CLARA HART and one for another MISS HART.
                ("CLARA HART [MISS HART, THE GUARD]", ("CLARA [CLARA HART]; MISS HART [THE COOK]",), FULL, "THE COOK", MILES),
                ("CLARA HART [MISS HART, THE GUARD]", ("MR. HART [CLARA HART]; CLARA HART [THE GUARD]",), FULL, "MR. HART", MILES),
                ("CLARA HART [MISS HART, THE GUARD]", ("CLARA [CLARA HART]; MR. HART [THE GUARD]",), FULL, "MR. HART", MILES),
                ("CLARA HART [MISS HART, THE GUARD]", ("CLARA [CLARA HART]; THE GUARD [MRS. HART]",), FULL, "MRS. HART", MILES),
                ("CLARA HART [MISS HART]", ("MR. HART [CLARA HART]",), FULL, "MR. HART", MILES),
                ("CLARA HART [THE GUARD]", ("CLARA [CLARA HART]; CLARA HART [THE GUARD]; MR. HART []",), FULL, "MR. HART", MILES),
                ("CLARA HART [THE GUARD]; TOBY HART [THE COOK]", ("CLARA [CLARA HART]; HART [THE GUARD]",), FULL, "HART", MILES),
                # THE STRANGER and THE TALL MAN say who a new first name is, but a family name can be a relative's.
                ("THE STRANGER [ANNE HART, MRS. HART]", ("ANNE HART [THE STRANGER]; THE STRANGER [CAPTAIN HART]",), "ANNE HART", "CAPTAIN HART", MILES),
                ("CLARA HART [THE GUARD]", ("CLARA HART [THE GUARD]; THE GUARD [MR. HART]",), FULL, "MR. HART", MILES),
                # HART is a name of his, but in the last row it is hers.
                *(("SPIDER [THE CAPTAIN, HART, MR. HART]", (f"{later}; HART [NELL, CLARA HART]",), "MR. HART", FULL, MILES)
                  for later in ("CAPTAIN HART [MR. HART]; MR. HART [THE CAPTAIN]", "MR. HART [THE CAPTAIN, CAPTAIN HART]")),
                # In these languages, no capital says that 太郎さん and 张医生 are names.
                ("田中花子 [守衛]", ("花子 [守衛]; 守衛 [太郎さん]",), "花子", "太郎さん", JIRO),
                ("田中花子 [守衛]", ("田中さん [田中花子]; 田中さん [太郎さん]",), "田中花子", "太郎さん", JIRO),
                ("王小明 [守卫]", ("小明 [守卫]; 守卫 [张医生]",), "王小明", "张医生", ZHANG),
                # "?" and "…" have no letters, so they are not one name.
                *(("CLARA HART [THE GUARD]", (f"{label} [CLARA HART]; {label} [THE LANDLADY]",), FULL, "THE LANDLADY", MILES) for label in "?…")):
            for reply in itertools.permutations(read(later[-1])):
                with self.subTest(first=first, later=later[:-1], reply=reply):
                    windows = [read(first), *map(read, later[:-1]), [*reply, other]]
                    cast, _, _, report = build_parts(windows, write_labels(first, *later, other=other))
                    self.assertFalse(is_one_row(cast, one, two), cast)
                    self.assertTrue(is_one_row(cast, *other[1], other[0]), cast)
                    self.assertEqual(["completed"] * len(windows), [part["status"] for part in report])

    def test_mr_hart_takes_no_name_from_clara_hart(self):
        """MR. HART [CLARA HART] is about another Hart, so MISS HART stays with CLARA HART."""
        for first in ("CLARA HART [MISS HART]", "CLARA HART [MISS HART, THE GUARD]"):
            cast, _, _, _ = build_parts([read(first), read("MR. HART [CLARA HART]")], write_labels(first, "MR. HART []"))
            hers = frozenset(label for name, aliases in read(first) for label in (name, *aliases))
            self.assertEqual({hers, frozenset({"MR. HART"})}, get_groups(cast))

    def test_two_known_names_of_one_person(self):
        """If only TOBY became TOBY HART, the reply would have a row for him and one for MR. HART. That would be two people."""
        first, later = "TOBY HART [TOBY, MR. HART]", "MR. HART [THE COOK]; TOBY [THE COOK, TOBY HART]"
        for reply in itertools.permutations(read(later)):
            with self.subTest(reply=reply):
                cast, _, _, _ = build_parts([read(first), [*reply, MILES]], write_labels(first, later))
                self.assertTrue(is_one_row(cast, "TOBY HART", "TOBY") and is_one_row(cast, "TOBY HART", "MR. HART"), cast)

    def test_a_second_claim_joins_nobody(self):
        """TOBY HART claims CLARA too, or MABEL claims the guard. Neither of them, and not MILES, gets a row with CLARA HART or CLARA."""
        for claim in ("TOBY HART [CLARA]", "MABEL [THE GUARD]", "MABEL [CLARA, THE TALL MAN]", "MILES [THE GUARD]"):
            for one, two, three in itertools.permutations(HERS):
                with self.subTest(claim=claim, lead=one):
                    first = [(one, [two, three]), ("TOBY HART", []), ("MABEL", [])]
                    cast, _, _, _ = build_parts([first, [*read(f"CLARA [CLARA HART]; CLARA HART [THE GUARD]; {claim}"), MILES]], TEXT)
                    for other in ("TOBY HART", "MABEL", "MILES"):
                        self.assertFalse(is_one_row(cast, FULL, other) or is_one_row(cast, "CLARA", other), cast)

    def test_a_row_without_her_name_is_about_somebody_else(self):
        """MRS. DASHWOOD [MAMA] next to MRS. JOHN DASHWOOD [MRS. DASHWOOD] is the other Mrs. Dashwood. Real replies have such rows."""
        text = TEXT + write_text("Mrs. John Dashwood, Mrs. Dashwood, Fanny, Mama")
        for full, name, more, his in (("MRS. JOHN DASHWOOD", "MRS. DASHWOOD", "FANNY", "MAMA"), ("TOBY HART", "TOBY", "MR. HART", "THE OLD MAN")):
            for later in itertools.permutations([(full, [more, name]), (name, [his])]):
                with self.subTest(later=later):
                    cast, _, _, report = build_parts([[(full, [more])], [*later]], text)
                    self.assertEqual({frozenset({full, more}), frozenset({name, his})}, get_groups(cast))
                    self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])

    def test_an_independent_title_does_not_drop_an_established_description(self):
        first = read("CLARA HART [THE TALL WOMAN, THE GUARD, CLARA]")
        later = read("THE COOK []; CLARA [CLARA HART, THE GUARD, THE TALL WOMAN]; "
                     "CLARA HART [THE TALL WOMAN, CLARA, MISS CLARA]; MRS. HART []; MISS HART []; "
                     "MRS. ANNE HART [MRS. HART, THE COOK, ANNE HART]; MISS CLARA []")
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara, the guard, the tall woman, Anne Hart, Anne, "
                          "Mrs. Hart, Mrs. Anne Hart, the cook, the old woman, Miles, Miles Vane")
        for reply in (later, later[::-1]):
            with self.subTest(reply=reply):
                cast, _, _, report = build_parts([first, [*reply, MILES]], text)
                self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                self.assertTrue(is_one_row(cast, FULL, GUARD), cast)
                self.assertFalse(is_one_row(cast, FULL, "MISS CLARA"), cast)
                self.assertTrue(is_one_row(cast, *MILES[1], MILES[0]), cast)

    def test_a_separate_family_title_preserves_the_cast_in_both_orders(self):
        first = read("ANNE [ANNE HART]; THE GUARD [CLARA HART]")
        later = read("THE OLD WOMAN []; MISS HART []; CLARA HART []; CLARA HART [CLARA, MISS HART]; "
                     "MISS CLARA [THE GUARD, THE TALL WOMAN, CLARA]")
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara, the guard, the tall woman, Anne Hart, Anne, "
                          "Mrs. Hart, Mrs. Anne Hart, the cook, the old woman, Miles, Miles Vane")
        casts = []
        for reply in (later, later[::-1]):
            cast, _, _, report = build_parts([first, [*reply, MILES]], text)
            self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
            self.assertTrue(is_one_row(cast, "MISS CLARA", "THE TALL WOMAN"), cast)
            casts.append(get_groups(cast))
        self.assertEqual(*casts)

    @given(order=st.permutations(range(7)))
    @example(order=list(range(7)))
    @example(order=list(reversed(range(7))))
    def test_a_new_title_cannot_split_an_established_name_and_description(self, order):
        """Two names claim the guard. Moving MISS HART must not detach CLARA or THE TALL WOMAN from CLARA HART."""
        first = read("CLARA HART [THE TALL WOMAN, CLARA]")
        later = read("THE COOK []; CLARA [THE GUARD]; MISS HART [CLARA HART]; THE COOK [THE OLD WOMAN]; "
                     "MISS CLARA [THE GUARD]; ANNE [MRS. ANNE HART]; ANNE [THE OLD WOMAN, MRS. HART]")
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara, the guard, the tall woman, Anne Hart, Anne, "
                          "Mrs. Hart, Mrs. Anne Hart, the cook, the old woman, Miles, Miles Vane")
        cast, _, _, report = build_parts([first, [*(later[i] for i in order), MILES]], text)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertEqual({frozenset({FULL, "CLARA", "THE TALL WOMAN"}), frozenset({"THE COOK"}),
                          frozenset({"MISS HART"}), frozenset({"MISS CLARA"}), frozenset({"MILES", "MILES VANE"}),
                          frozenset({"ANNE", "MRS. ANNE HART", "MRS. HART"})}, get_groups(cast))

    @given(order=st.permutations(range(5)))
    @example(order=list(range(5)))
    @example(order=list(reversed(range(5))))
    def test_a_restatement_preserves_a_title_claimed_by_other_rows(self, order):
        first = read("ANNE HART [MS. HART]; MISS HART [THE GUARD, MARY ANNE HART, MARY]")
        later = read("MS. HART [MISS ANNE HART, THE OLD WOMAN]; MARY ANNE HART [THE TALL WOMAN, THE GUARD, MARY]; "
                     "THE GUARD [MARY ANNE, MARY ANNE HART]; ANNE HART [ANNE, THE COOK, MISS ANNE HART]; THE OLD WOMAN []")
        people = (("Mary Anne Hart", "Mary", "Miss Hart", "Mary Anne", "the guard", "the tall woman"),
                  ("Anne Hart", "Anne", "Ms. Hart", "Miss Anne Hart", "the cook", "the old woman"))
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        cast, _, _, report = build_parts([first, [*(later[i] for i in order), MILES]], text, people=people)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertTrue(is_one_row(cast, "MISS ANNE HART", "ANNE"), cast)
        self.assertFalse(is_one_row(cast, "MISS ANNE HART", "MARY ANNE HART"), cast)
        self.assertTrue(is_one_row(cast, "MILES", "MILES VANE"), cast)

    @given(order=st.permutations(range(4)))
    @example(order=list(range(4)))
    @example(order=list(reversed(range(4))))
    def test_a_restatement_preserves_a_title_claimed_by_an_earlier_person(self, order):
        first = read("MARY ANNE HART [MARY, THE GUARD, THE TALL WOMAN]; ANNE [THE COOK, MISS ANNE HART]; "
                     "MISS HART [THE TALL WOMAN, MARY ANNE HART, MARY]; THE TALL WOMAN [MARY ANNE, THE GUARD]; "
                     "MS. HART [ANNE, ANNE HART]")
        later = read("ANNE HART [THE OLD WOMAN, ANNE, MISS ANNE HART]; MARY ANNE [THE GUARD]; "
                     "THE GUARD [MARY ANNE, MARY, MARY ANNE HART]; THE TALL WOMAN [MARY ANNE, MARY]")
        people = (("Mary Anne Hart", "Mary", "Miss Hart", "Mary Anne", "the guard", "the tall woman"),
                  ("Anne Hart", "Anne", "Ms. Hart", "Miss Anne Hart", "the cook", "the old woman"))
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        cast, _, _, report = build_parts([first, [*(later[i] for i in order), MILES]], text, people=people)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertTrue(is_one_row(cast, "MISS ANNE HART", "ANNE"), cast)
        self.assertTrue(is_one_row(cast, "THE OLD WOMAN", "ANNE"), cast)
        self.assertFalse(is_one_row(cast, "MISS ANNE HART", "MARY ANNE HART"), cast)
        self.assertTrue(is_one_row(cast, "MILES", "MILES VANE"), cast)

    @given(order=st.permutations(range(3)))
    @example(order=list(range(3)))
    @example(order=list(reversed(range(3))))
    def test_a_restatement_preserves_an_earlier_disputed_japanese_title(self, order):
        first = read("太郎 [山田太郎さん]; 山田さん []; 太郎くん [山田太郎, 山田太郎さん]; "
                     "花子さん [山田花子, 山田さん]; 太郎 []; 山田花子 [花子]")
        later = read("太郎くん [山田太郎]; 山田太郎さん [山田太郎]; 花子 [花子さん, 山田さん]")
        people = (("山田花子", "花子", "花子さん", "山田さん"), ("山田太郎", "太郎", "太郎くん", "山田太郎さん"))
        text = write_text(", ".join(itertools.chain(*people, ("次郎", "山本次郎"))), SENTENCES["次郎"])
        cast, _, _, report = build_parts([first, [*(later[i] for i in order), JIRO]], text, people=people)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertIn(frozenset({"山田太郎さん"}), get_groups(cast))
        self.assertTrue(is_one_row(cast, "太郎くん", "山田太郎"), cast)
        self.assertFalse(is_one_row(cast, "山田太郎さん", "山田花子"), cast)
        self.assertTrue(is_one_row(cast, "次郎", "山本次郎"), cast)
        # Skip an earlier-disputed title without blocking another person's restatement in the same reply.
        prior = get_known("太郎くん [山田太郎]; 山田花子 [守衛]")
        mixed = [{"name": n, "aliases": a} for n, a in read("太郎くん [山田太郎]; 山田太郎さん [山田太郎]; 花子 [山田花子]; 山田花子 [守衛]")]
        self.assertEqual(
            "太郎くん [山田太郎]; 山田太郎さん [山田太郎]; 山田花子 [守衛, 花子]",
            write(paul_cast_identity._get_rows_with_known_names(
                mixed, prior, write_labels("太郎くん [山田太郎]; 山田太郎さん [山田太郎]; 山田花子 [守衛, 花子]", other=JIRO),
                contested={get_key("山田太郎さん")})),
        )

    @given(order=st.permutations(range(4)))
    @example(order=list(range(4)))
    @example(order=list(reversed(range(4))))
    def test_an_earlier_disputed_title_does_not_block_another_restatement(self, order):
        """花子 [山田花子] joins her, although 山田太郎さん in the same reply is in dispute since the first part."""
        first = read("太郎 [山田太郎さん]; 太郎くん [山田太郎, 山田太郎さん]; 山田花子 [守衛]")
        later = read("太郎くん [山田太郎]; 山田太郎さん [山田太郎]; 花子 [山田花子]; 山田花子 [守衛]")
        people = (("山田花子", "花子", "守衛"), ("山田太郎", "太郎", "太郎くん", "山田太郎さん"))
        text = write_text(", ".join(itertools.chain(*people, ("次郎", "山本次郎"))), SENTENCES["次郎"])
        cast, _, _, report = build_parts([first, [*(later[i] for i in order), JIRO]], text, people=people)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertIn(frozenset({"山田花子", "花子", "守衛"}), get_groups(cast))
        self.assertIn(frozenset({"山田太郎さん"}), get_groups(cast))

    def test_a_disputed_title_keeps_its_row_when_the_same_person_gets_a_new_name(self):
        for prior, reply, title, expected, other in (
                ("CLARA HART [THE GUARD]", "CLARA [CLARA HART]; MISS CLARA HART [CLARA HART]; CLARA HART [THE GUARD]", "MISS CLARA HART",
                 "CLARA HART [THE GUARD, CLARA]; MISS CLARA HART [CLARA HART]", MILES),
                ("太郎くん [山田太郎]", "太郎 [山田太郎]; 山田太郎さん [山田太郎]; 太郎くん [山田太郎]", "山田太郎さん",
                 "山田太郎 [太郎, 太郎くん]; 山田太郎さん [山田太郎]", JIRO)):
            with self.subTest(title=title):
                rows = [{"name": name, "aliases": aliases} for name, aliases in read(reply)]
                self.assertEqual(expected, write(paul_cast_identity._get_rows_with_known_names(
                    rows, get_known(prior), write_labels(prior, reply, other=other), contested={get_key(title)})))

    def test_a_group_with_her_short_name_does_not_dispute_it(self):
        """THE CROWD [CLARA] only says that somebody in the crowd has the name. The next part can still say that CLARA is CLARA HART."""
        first = read("CLARA HART [THE GUARD]; THE CROWD [CLARA]")
        for later in ("CLARA [CLARA HART]; THE GUARD [CLARA]", "CLARA HART [THE GUARD]; CLARA [CLARA HART]"):
            for reply in itertools.permutations(read(later)):
                with self.subTest(reply=reply):
                    cast, _, _, report = build_parts([first, [*reply, MILES]], TEXT, people=[{FULL, "CLARA", GUARD}])
                    self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                    self.assertEqual({frozenset({FULL, "CLARA", GUARD}), frozenset({CROWD}), frozenset({"MILES", "MILES VANE"})}, get_groups(cast))

    def test_a_title_from_an_earlier_part_survives_a_row_with_another_full_name(self):
        """ANNE HART has the title MISS ANNE HART already. A later row of hers with MARY ANNE HART must not lose it."""
        people = (("Anne Hart", "Miss Anne Hart", "the cook"), ("Mary Anne Hart", "Mary", "the guard"))
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        for first, later in (("ANNE HART [MISS ANNE HART]; MARY ANNE HART [THE GUARD]", "ANNE HART [MISS ANNE HART, MARY ANNE HART]"),
                             ("ANNE HART [MISS ANNE HART, THE COOK]", "ANNE HART [MISS ANNE HART, MARY ANNE HART, THE GUARD]; MARY ANNE HART [MARY]")):
            for reply in itertools.permutations(read(later)):
                with self.subTest(first=first, reply=reply):
                    cast, _, _, report = build_parts([read(first), [*reply, MILES]], text, people=people)
                    self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                    self.assertTrue(is_one_row(cast, "MISS ANNE HART", "ANNE HART"), cast)
                    self.assertFalse(is_one_row(cast, "MARY ANNE HART", "ANNE HART"), cast)

    def test_a_single_row_for_an_earlier_disputed_title_keeps_its_cast_row(self):
        """MISS CLARA HART was disputed in part 1, so a single later row with CLARA HART must not drop its cast row."""
        people = (("Clara Hart", "Clara", "Miss Clara Hart", "the guard"),)
        text = write_text(", ".join(itertools.chain(*people, ("the crowd", "Miles", "Miles Vane"))))
        first = read("CLARA [MISS CLARA HART, THE GUARD]; CLARA HART [MISS CLARA HART]")
        second = read("MISS CLARA HART [CLARA HART]")
        third = read("CLARA HART [CLARA, THE GUARD]; CLARA [CLARA HART, THE GUARD]")
        for reply in (third, third[::-1]):
            with self.subTest(lang="en", reply=reply):
                cast, _, _, report = build_parts([first, second, [*reply, MILES]], text, people=people)
                self.assertEqual([("completed", 1)] * 3, [(part["status"], part["attempts"]) for part in report])
                self.assertEqual({frozenset({FULL, "CLARA", "MISS CLARA HART", GUARD}), frozenset({"MILES", "MILES VANE"})}, get_groups(cast))
        # Same companion path in Spanish with a shared family name and an unrelated established person.
        es_people = (("Juan Pablo Ortega", "Juan", "Don Juan Pablo Ortega", "el hombre viejo"),
                     ("Pablo Ortega", "Pablo", "Señor Ortega", "Don Pablo", "Don Pablo Ortega", "el guardia"))
        es_text = write_text(", ".join(itertools.chain(*es_people, ("Miles", "Miles Vane"))))
        es_first = read("JUAN [DON JUAN PABLO ORTEGA, EL HOMBRE VIEJO]; JUAN PABLO ORTEGA [DON JUAN PABLO ORTEGA]; "
                        "DON PABLO ORTEGA [SEÑOR ORTEGA, PABLO ORTEGA, EL GUARDIA]")
        es_second = read("PABLO ORTEGA []; DON JUAN PABLO ORTEGA [JUAN PABLO ORTEGA]")
        es_third = read("DON PABLO ORTEGA [SEÑOR ORTEGA, PABLO ORTEGA, EL GUARDIA]; "
                        "EL GUARDIA [PABLO ORTEGA, SEÑOR ORTEGA, DON PABLO ORTEGA]; "
                        "JUAN PABLO ORTEGA [EL HOMBRE VIEJO]; JUAN PABLO ORTEGA [JUAN, EL HOMBRE VIEJO]; "
                        "JUAN [JUAN PABLO ORTEGA, EL HOMBRE VIEJO]")
        cast, _, _, report = build_parts([es_first, es_second, [*es_third, MILES]], es_text, people=es_people)
        self.assertEqual([("completed", 1)] * 3, [(part["status"], part["attempts"]) for part in report])
        self.assertIn(frozenset({"JUAN", "JUAN PABLO ORTEGA", "DON JUAN PABLO ORTEGA", "EL HOMBRE VIEJO"}), get_groups(cast))
        # Positive guard: a crowd mention does not dispute the title.
        crowd_cast, _, crowd_model, crowd_rep = build_parts(
            [read("CLARA HART [THE GUARD]; THE CROWD [MISS CLARA HART]"), [*second, MILES]], text, people=people)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in crowd_rep])
        self.assertEqual([], crowd_model.questions)
        self.assertTrue(is_one_row(crowd_cast, FULL, "MISS CLARA HART"), crowd_cast)

    def test_an_earlier_dispute_counts_in_any_row_of_the_part(self):
        """MISS CLARA HART keeps her row, and the next part can ask about her name, wherever the first part has the two claims."""
        first = [*read("CLARA [MISS CLARA HART, THE GUARD]; CLARA HART [MISS CLARA HART]"), MILES]
        later = read("CLARA HART [CLARA, THE GUARD]; CLARA [CLARA HART, THE GUARD]")
        hers = frozenset({FULL, "CLARA", "MISS CLARA HART", GUARD})
        for reply in itertools.permutations(first):
            with self.subTest(reply=reply):
                cast, _, _, report = build_parts([[*reply], read("MISS CLARA HART [CLARA HART]"), [*later, MILES]], TEXT, people=[hers])
                self.assertEqual([("completed", 1)] * 3, [(part["status"], part["attempts"]) for part in report])
                self.assertEqual({hers, frozenset({"MILES", "MILES VANE"})}, get_groups(cast))

    def test_an_accent_does_not_move_a_title_between_established_people(self):
        first = read("JOSE MORENO [EL HOMBRE VIEJO]; SEÑOR DE LEÓN [JOSÉ DE LEÓN]")
        later = read("JOSE [DON JOSE, JOSE MORENO]; JOSE [DON JOSE, JOSE MORENO, EL HOMBRE VIEJO]; "
                     "EL HOMBRE VIEJO []; EL HOMBRE ALTO [EL GUARDIA, JOSÉ DE LEÓN, SEÑOR DE LEÓN]; "
                     "EL GUARDIA [JOSÉ DE LEÓN]; EL GUARDIA [EL HOMBRE ALTO, JOSÉ DE LEÓN, JOSÉ]")
        text = write_text("José de León, José, Señor de León, Don José, el guardia, el hombre alto, Jose Moreno, "
                          "Jose, Señor Moreno, Don Jose, el cocinero, el hombre viejo, Miles, Miles Vane")
        cast, _, _, report = build_parts([first, [*later, MILES]], text)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertTrue(is_one_row(cast, "DON JOSE", "JOSE"), cast)
        self.assertFalse(is_one_row(cast, "DON JOSE", "JOSÉ"), cast)
        self.assertTrue(is_one_row(cast, "SEÑOR DE LEÓN", "JOSÉ DE LEÓN"), cast)
        prior = get_known("JOSE MORENO [EL HOMBRE VIEJO]; SEÑOR DE LEÓN [JOSÉ DE LEÓN]")
        for reply in (later, later[::-1]):
            rows = [{"name": name, "aliases": aliases} for name, aliases in reply]
            self.assertEqual(rows, paul_cast_identity._get_rows_with_known_names(rows, prior, text))

    def test_a_shared_first_name_is_not_a_family_name(self):
        first = read("JOSÉ DE LEÓN [DON JOSÉ, SEÑOR DE LEÓN]; JOSE MORENO [SEÑOR MORENO]")
        later = read("DON JOSE [JOSE MORENO]; EL HOMBRE VIEJO [JOSE MORENO]; JOSE MORENO []; SEÑOR DE LEÓN []; "
                     "EL GUARDIA []; EL HOMBRE ALTO []; JOSE MORENO [EL HOMBRE VIEJO, EL COCINERO]")
        text = write_text("José de León, José, Señor de León, Don José, el guardia, el hombre alto, Jose Moreno, "
                          "Jose, Señor Moreno, Don Jose, el cocinero, el hombre viejo, Miles, Miles Vane")
        for reply in (later, later[::-1]):
            cast, _, _, report = build_parts([first, [*reply, MILES]], text)
            self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
            self.assertTrue(is_one_row(cast, "DON JOSÉ", "JOSÉ DE LEÓN"), cast)
            self.assertFalse(is_one_row(cast, "DON JOSÉ", "JOSE MORENO"), cast)

    def test_tied_rows_give_the_same_proposal_in_either_order(self):
        """The cook and the old man tie for the new alias. The preview must keep both original claims."""
        prior = get_known("CLARA HART [THE GUARD, THE TALL MAN]")
        later = read("CLARA [CLARA HART, THE OLD MAN]; CLARA HART [THE COOK]; THE GUARD [THE TALL MAN]")
        proposals = []
        for reply in (later, later[::-1]):
            rows = [{"name": name, "aliases": aliases} for name, aliases in reply]
            proposed = paul_cast_identity._get_rows_with_known_names(rows, prior, TEXT)
            self.assertNotEqual(rows, proposed)
            proposals.append(get_rows(proposed))
            accepted, preview = paul_cast_parts._get_rows_and_preview(rows, TEXT, set(prior), prior, frozenset())
            self.assertIsNone(preview[3])
            self.assertEqual(rows, accepted)
        self.assertEqual(*proposals)

    def test_a_restatement_cannot_resolve_a_previous_dispute(self):
        prior = get_known("CLARA HART [THE GUARD]")
        rows = [{"name": "CLARA", "aliases": [FULL]}, {"name": FULL, "aliases": [GUARD]}]
        for reply in (rows, rows[::-1]):
            accepted, preview = paul_cast_parts._get_rows_and_preview(reply, TEXT, set(prior), prior, {get_key("CLARA")})
            self.assertIsNone(preview[3])
            self.assertEqual(reply, accepted)

    def test_a_proposal_must_leave_independent_claims_alone(self):
        prior = get_known("CLARA HART [THE GUARD]; TOBY HART [THE COOK]")

        def fits(reply, proposal, people=prior, *, refused=False):
            rows, proposed = ([{"name": name, "aliases": aliases} for name, aliases in read(part)] for part in (reply, proposal))
            return paul_cast_parts._is_restatement(rows, proposed, people, TEXT, TEXT, frozenset(), is_refused=refused)

        reply = "CLARA [CLARA HART]; CLARA HART [THE GUARD, MISS CLARA]"
        proposal = "CLARA HART [CLARA, THE GUARD, MISS CLARA]"
        self.assertTrue(fits(reply, proposal))
        self.assertFalse(fits(reply + "; MISS CLARA []", proposal))

        reply = "CLARA [CLARA HART]; CLARA HART [THE GUARD, THE COOK]"
        proposal = "CLARA HART [THE GUARD, THE COOK, CLARA]"
        self.assertTrue(fits(reply, proposal, get_known("CLARA HART [THE GUARD, THE COOK]")))
        self.assertFalse(fits(reply, proposal))

        # A change to Clara's rows alone can't vouch for an unnamed cook in a refused part.
        reply = "CLARA [CLARA HART]; CLARA HART [THE GUARD]; THE COOK [THE TALL MAN]"
        proposal = "CLARA HART [THE GUARD, CLARA]; THE COOK [THE TALL MAN]"
        self.assertTrue(fits(reply, proposal))
        self.assertFalse(fits(reply, proposal, refused=True))

        people = get_known("CLARA HART [THE GUARD, THE TALL MAN]")
        proposal = "THE GUARD [CLARA HART, CLARA, THE TALL MAN]"
        self.assertTrue(fits("THE GUARD [CLARA]; THE TALL MAN [CLARA]", proposal, people))
        self.assertFalse(fits("THE GUARD [CLARA]; THE TALL MAN []", proposal, people))

    def test_a_description_cannot_collect_new_labels_from_a_named_claim(self):
        first = read("CLARA HART [MISS CLARA HART, THE GUARD, THE TALL WOMAN]")
        later = read("THE TALL WOMAN [MISS HART, MISS CLARA HART]; THE TALL WOMAN [CLARA HART, THE GUARD]")
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara Hart, the guard, the tall woman, Edward Bell, "
                          "Edward, Mr. Bell, Dr. Bell, the cook, the old man, Miles, Miles Vane")
        for reply in (later, later[::-1]):
            cast, _, _, report = build_parts([first, [*reply, MILES]], text)
            self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
            self.assertEqual({frozenset({FULL, "MISS CLARA HART", GUARD}), frozenset({"THE TALL WOMAN"}),
                              frozenset({"MISS HART"}), frozenset({"MILES", "MILES VANE"})}, get_groups(cast))

    def test_the_new_description_cannot_take_over_an_earlier_row(self):
        text = write_text("Jane Bennet, Jane, Miss Bennet, Miss Jane, the guard, the tall woman, Elizabeth Bennet, "
                          "Elizabeth, Miss Elizabeth, Lizzy, the cook, the old woman, Miles, Miles Vane")
        first = read("JANE BENNET [THE TALL WOMAN, MISS JANE]")
        later = read("ELIZABETH []; LIZZY []; THE GUARD [JANE BENNET, MISS JANE]; THE TALL WOMAN [MISS BENNET, JANE, JANE BENNET]")
        for reply in (later, later[::-1]):
            with self.subTest(reply=reply):
                cast, _, _, report = build_parts([first, [*reply, MILES]], text)
                self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                self.assertIn(frozenset({"THE TALL WOMAN"}), get_groups(cast))
                self.assertTrue(is_one_row(cast, "JANE BENNET", "MISS JANE"), cast)

    def test_a_second_claim_preserves_the_description_in_both_orders(self):
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara Hart, Miss Clara, the guard, the tall woman, Miles, Miles Vane")
        for first, later, kept in (
                ("CLARA HART [THE TALL WOMAN, CLARA]", "CLARA [THE GUARD]; MISS HART [CLARA HART]", "THE TALL WOMAN"),
                ("MISS CLARA [CLARA HART, THE TALL WOMAN]",
                 "THE GUARD [MISS HART]; CLARA HART [CLARA]; CLARA [MISS HART]; MISS CLARA [CLARA HART, THE TALL WOMAN]", "THE TALL WOMAN"),
                ("CLARA HART [THE TALL WOMAN, THE GUARD, MISS CLARA HART]",
                 "THE GUARD []; THE TALL WOMAN [CLARA HART, MISS HART, THE GUARD]", GUARD)):
            for reply in (read(later), read(later)[::-1]):
                with self.subTest(first=first, reply=reply):
                    cast, _, _, report = build_parts([read(first), [*reply, MILES]], text)
                    self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                    self.assertIn(kept, set().union(*get_groups(cast)))

    def test_a_title_leaves_the_other_descriptions_in_the_cast(self):
        first = read("田中花子 [花子, 背の高い女]")
        later = read("背の高い女 [田中花子, 守衛, 花子]; 太郎 [料理人, 老人]; 田中さん [田中花子]")
        text = write_text("田中花子, 花子, 田中さん, 花子さん, 守衛, 背の高い女, 鈴木太郎, 太郎, 鈴木先生, 太郎さん, 料理人, 老人, 次郎, 山本次郎", SENTENCES["次郎"])
        for reply in (later, later[::-1]):
            cast, _, _, report = build_parts([first, [*reply, JIRO]], text)
            self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
            self.assertTrue(is_one_row(cast, "田中花子", "守衛"), cast)

    def test_rescuing_one_person_cannot_cost_another_person_a_name(self):
        first = read("MISS CLARA [MISS HART, CLARA HART, THE GUARD]; MRS. HART [THE COOK, ANNE, ANNE HART]")
        later = read("CLARA [CLARA HART]; CLARA HART [THE GUARD]; MRS. ANNE HART [ANNE HART, MRS. HART]; "
                     "CLARA HART [MISS HART, CLARA, THE GUARD]; MRS. HART [ANNE, MRS. ANNE HART, ANNE HART]; "
                     "THE OLD WOMAN [MRS. ANNE HART, THE COOK, MRS. HART]")
        text = write_text("Clara Hart, Clara, Miss Hart, Miss Clara, the guard, the tall woman, Anne Hart, Anne, "
                          "Mrs. Hart, Mrs. Anne Hart, the cook, the old woman, Miles, Miles Vane")
        for reply in (later, later[::-1]):
            cast, _, _, _ = build_parts([first, [*reply, MILES]], text)
            self.assertTrue(is_one_row(cast, "ANNE HART", "THE COOK"), cast)

    def test_a_reply_that_fits_only_as_it_is_stays_as_it_is(self):
        """With CLARA HART first, another row with her name would be a dispute about her. The part would be refused, and MILES would be lost."""
        for first, later in (("CLARA [CLARA HART]", "MISS CLARA HART [CLARA HART]; THE TALL MAN [CLARA HART]"),
                             ("THE TALL MAN [CLARA HART, THE GUARD]", "CLARA [CLARA HART]; THE OLD MAN [CLARA]")):
            for reply in itertools.permutations([*read(later), MILES]):
                with self.subTest(first=first, reply=reply):
                    cast, _, _, report = build_parts([read(first), [*reply]], TEXT)
                    self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                    self.assertTrue(is_one_row(cast, *MILES[1], MILES[0]), cast)

    def test_one_row_gets_the_new_name(self):
        """The row of CLARA HART gets the new name and what her other rows with only her labels say. A row with a new description stays."""
        for reply, new, *more in (
                ("CLARA [CLARA HART]; CLARA HART [THE GUARD]", "CLARA HART [THE GUARD, CLARA]"),
                ("CLARA [CLARA HART, THE GUARD]", "CLARA HART [THE GUARD, CLARA]"),
                ("THE GUARD [CLARA]; CLARA [CLARA HART]", "CLARA HART [THE GUARD, CLARA]"),
                ("CLARA HART [CLARA]; CLARA [THE GUARD]", "CLARA HART [THE GUARD, CLARA]"),
                ("THE GUARD [CLARA, CLARA HART]; CLARA [THE TALL MAN]", "CLARA HART [THE TALL MAN, THE GUARD, CLARA]"),
                ("CLARA [CLARA HART]; THE OLD MAN [CLARA]", "CLARA HART [CLARA]; THE OLD MAN [CLARA HART]"),
                ("CLARA [CLARA HART]; THE OLD MAN [CLARA HART]", "CLARA HART [CLARA]; THE OLD MAN [CLARA HART]"),
                ("CLARA HART [CLARA]; THE OLD MAN [CLARA]", "CLARA HART [CLARA]; THE OLD MAN [CLARA HART]"),
                ("ANNE [MARY ANNE HART]; MARY ANNE []", "MARY ANNE HART [ANNE]; MARY ANNE []",
                 {"known": "MARY ANNE HART [THE GUARD]", "text": write_labels("MARY ANNE HART [THE GUARD]", "ANNE [MARY ANNE]")}),
                ("CLARA [CLARA HART]; THE GUARD [CLARA]", "CLARA HART [THE GUARD, CLARA]", {"known": "THE GUARD [MISS CLARA HART, CLARA HART]"}),
                ("THE OLD MAN [CLARA]; MISS HART [CLARA]", "THE OLD MAN [CLARA HART]; CLARA HART [CLARA, MISS HART]", {"known": "CLARA [CLARA HART]"}),
                ("CLARA [CLARA HART]; EDWARD [EDWARD BELL]; CLARA HART [THE GUARD]; EDWARD BELL [THE COOK]",
                 "CLARA HART [THE GUARD, CLARA]; EDWARD BELL [THE COOK, EDWARD]"),
                ("MISS HART [CLARA HART]; CLARA HART [CLARA]; THE GUARD [THE TALL MAN]", "CLARA HART [CLARA, THE GUARD, THE TALL MAN, MISS HART]"),
                ("HART [CLARA HART]; CLARA HART [THE GUARD]", "CLARA HART [THE GUARD, HART]", {"text": ONE_HART}),
                ("DR. CLARA HART [MISS CLARA HART, CLARA HART]", "CLARA HART [MISS CLARA HART, DR. CLARA HART]",
                 {"text": TEXT + write_text("Dr. Clara Hart")}),
                # Whatever leads her saved row, and however it is spelled.
                ("THE GUARD [CLARA]; HART [CLARA HART, CLARA]", "CLARA HART [THE GUARD, CLARA, HART]", {"known": "CLARA HART [HART, THE GUARD]"}),
                ("CLARA [CLARA HART]; CLARA HART [THE GUARD]", "CLARA HART [THE GUARD, CLARA]", {"known": "THE GUARD [CLARA HART, CLARA]"}),
                ("CLARA [CLARA HART]; CLARA HART [THE GUARD]", "CLARA HART [THE GUARD, CLARA]", {"known": "CLARAHART [THE GUARD]"}),
                ("CLARA [MISS HART]; CLARA HART [THE GUARD]", "MISS HART [THE GUARD, CLARA, CLARA HART]", {"known": "MISS HART [CLARA HART, THE GUARD]"})):
            for is_refused in (False, True):
                with self.subTest(reply=reply, is_refused=is_refused):
                    self.assertEqual(new, self.get_new_rows(reply, is_refused=is_refused, **dict(*more)))

    def test_a_new_name_in_a_refused_reply(self):
        """A reply that doesn't fit can say with a description of hers whose name CLARA is. In a reply that fits, CLARA can be somebody else."""
        for reply, new, *more in (
                ("CLARA [THE GUARD]; THE GUARD [THE TALL MAN]", "CLARA HART [THE GUARD, THE TALL MAN, CLARA]"),
                ("CLARA [THE GUARD]; THE GUARD [THE TALL MAN]", "CLARA HART [THE GUARD, THE TALL MAN, CLARA]",
                 {"known": "CLARA HART [THE GUARD, THE TALL MAN]", "spellings": get_first}),
                ("CLARA [THE OLD MAN, THE GUARD]; THE GUARD [THE TALL MAN]", "CLARA HART [THE OLD MAN, THE GUARD, THE TALL MAN, CLARA]"),
                ("CLARA [THE GUARD]; TOBY [THE GUARD]", "CLARA HART [THE GUARD, CLARA]; TOBY [THE GUARD]"),
                ("MISS HART [THE GUARD]; CLARA [THE GUARD]", "CLARA HART [THE GUARD, MISS HART, CLARA]"),
                # The book has TOBY HART and MISS CLARA HART too, but this reply doesn't.
                ("HART [CLARA HART]; CLARA HART [THE GUARD]", "CLARA HART [THE GUARD, HART]"),
                ("CLARA [HART]; HART [CLARA HART]", "CLARA HART [CLARA, HART]"),
                ("MISS CLARA [CLARA]; CLARA [THE GUARD]", "CLARA [THE GUARD, MISS CLARA]", {"known": "CLARA [THE GUARD]"}),
                ("MISS CLARA [CLARA]; HART [CLARA HART]", "MISS CLARA [CLARA]; CLARA HART [HART]"),
                # CLARA is a known name.
                *((reply, new, {"known": "CLARA HART [CLARA, THE GUARD]"}) for reply, new in (
                    ("CLARA [CLARA HART]", "CLARA HART [CLARA]"), ("THE GUARD []; THE GUARD [CLARA]", "THE GUARD [CLARA HART, CLARA]"),
                    ("CLARA [MISS HART]; NELL [CLARA]", "CLARA HART [CLARA, MISS HART]; NELL [CLARA HART]"),
                    ("CLARA [MISS HART, HART]; HART []", "CLARA HART [HART, CLARA, MISS HART]; HART []")))):
            for is_refused in (False, True):
                with self.subTest(reply=reply, is_refused=is_refused):
                    self.assertEqual(new if is_refused else reply, self.get_new_rows(reply, is_refused=is_refused, **dict(*more)))

    def test_the_rows_stay_if_the_name_can_be_somebody_elses(self):
        """Also in a refused reply. Then the model must say whose name it is."""
        her_row, her_rows, with_anne = "CLARA HART [THE GUARD]", "THE GUARD [THE TALL MAN]", {"text": TEXT + write_text("Anne Hart, Mary Anne Hart")}
        for reply, options in (
                # Another row says who else CLARA is.
                (f"CLARA [CLARA HART]; CLARA [MILES]; {her_row}", {}), (f"CLARA [CLARA HART]; CLARA [MABEL]; {her_row}", {}),
                (f"CLARA [CLARA HART]; EDWARD BELL [CLARA]; {her_row}", {}), (f"CLARA [CLARA HART, THE COOK]; {her_row}", {}),
                (f"CLARA [CLARA HART]; CLARA [THE OLD MAN]; {her_row}", {}),
                ("CLARA HART [CLARA]; CLARA []", {}), ("CLARA HART [CLARA]; CLARA [THE OLD MAN]", {}), (f"CLARA []; {her_rows}", {}),
                ("CLARA HART [CLARA]; THE COOK [CLARA, THE OLD MAN]", {}), (f"? [CLARA HART]; {her_row}", {}),
                (f"CLARA [THE GUARD, THE COOK]; {her_rows}", {}),
                # The name doesn't fit hers, or it is no name of one person.
                (f"TOBY [CLARA HART]; {her_row}", {}), (f"TOBY [THE GUARD]; {her_rows}", {}), (f"THE LANDLADY [CLARA HART]; {her_row}", {}),
                (f"THE OLD MAN [THE GUARD]; {her_rows}", {}), (f"HART & CLARA [CLARA HART]; {her_row}", {}), (f"HART & CLARA [THE GUARD]; {her_rows}", {}),
                (f"MR. HART [CLARA HART]; {her_row}", {"known": "CLARA HART [MISS HART, THE GUARD]"}),
                (f"MR. HART [THE GUARD]; {her_rows}", {"known": "CLARA HART [MISS HART, THE GUARD, THE TALL MAN]"}),
                (f"HART [THE GUARD]; {her_rows}", {"text": write_text("Clara Hart, hart, the guard, the tall man")}),
                # A description doesn't say whose family name it is.
                (f"MISS HART [THE GUARD]; {her_row}", {}), ("MISS HART [THE GUARD]; MR. HART [THE GUARD]", {}),
                ("ANNE HART [THE GUARD]; MARY ANNE HART [THE GUARD]", {"known": "MARY ANNE HART [THE GUARD]", **with_anne}),
                # The new name is the longer one, or the saved row has two full names.
                ("CLARA HART [CLARA]; CLARA [THE GUARD]", {"known": "CLARA [THE GUARD]"}),
                ("ANNE HART [MISS HART]; MISS HART [THE GUARD]", {"known": "MISS HART [THE GUARD]", **with_anne}),
                (f"CLARA [CLARA HART]; {her_row}", {"known": "CLARA HART [ANNE HART, THE GUARD]", **with_anne}),
                # ANNE can be ANNE HART or MARY ANNE HART.
                ("MARY ANNE HART [ANNE HART]; ANNE [ANNE HART, MISS HART]",
                 {"known": "MARY ANNE HART [MARY, THE GUARD]", "text": write_labels("MARY ANNE HART [MARY, THE GUARD]", "ANNE [ANNE HART, MISS HART]")}),
                # No new name, but a new description.
                ("CLARA [THE OLD MAN, CLARA HART]", {"known": "CLARA HART [CLARA, THE GUARD]"}),
                # The cast has somebody else with that name.
                ("MISS HART [CLARA HART]; MISS HART [ANNE HART]", {"known": f"{her_row}; ANNE HART []", **with_anne}),
                (f"MISS HART [THE GUARD]; {her_rows}", {"known": f"{her_row}; ANNE HART []", **with_anne}),
                ("CLARA [THE GUARD]; THE GUARD [CLARA HART]", {"known": f"{her_row}; CLARA []"}),
                ("MISS HART [CLARA HART]; CLARA [THE GUARD]", {"known": f"{her_row}; CLARA [THE COOK]"}),
                # _get_reply_rows and _get_rows_per_known_person judge these.
                ("CLARA [CLARA HART]", {}), (f"CLARA HART [CLARA]; {her_row}", {}), (f"{her_row}; {her_rows}", {}),
                (f"CLARA HART [CLARA, THE GUARD]; {her_rows}", {})):
            for is_refused in (False, True):
                with self.subTest(reply=reply, is_refused=is_refused, **options):
                    self.assertEqual(reply, self.get_new_rows(reply, is_refused=is_refused, **options))

    def get_new_rows(self, reply, known="CLARA HART [THE GUARD, THE TALL MAN]; EDWARD BELL [THE COOK]; MABEL []", *,
                     text=TEXT, spellings=frozenset, **options):
        """The rows that take the place of the ``reply`` after the replies that said ``known``."""
        rows = [{"name": name, "aliases": aliases} for name, aliases in read(reply)]
        return write(paul_cast_identity._get_rows_with_known_names(rows, get_known(known, spellings), text, **options))


class BookTextTests(unittest.TestCase):
    """The text of one part can't say whose name HART is. The rest of the book can."""

    def test_a_title_from_another_part_cannot_join_two_people(self):
        first = write_text("Clara Hart, Miss Clara, the guard")
        later = write_text("Clara, the guard, Miles, Miles Vane")
        rows = read("CLARA [MISS CLARA]; MISS CLARA [CLARA HART]; CLARA HART [THE GUARD]")
        for title_is_here, reply in itertools.product((False, True), (rows, rows[::-1])):
            with self.subTest(title_is_here=title_is_here, reply=reply):
                second = later + write_text("Miss Clara") if title_is_here else later
                width = max(len(first), len(second))
                cast, _, _, report = build_parts(
                    [read("CLARA HART [THE GUARD]"), [*reply, MILES]],
                    [first.ljust(width), second.ljust(width)],
                )
                self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
                if title_is_here:
                    expected = {frozenset({FULL, GUARD, "CLARA", "MISS CLARA"})}
                else:
                    expected = {frozenset({FULL, GUARD}), frozenset({"CLARA"})}
                expected.add(frozenset({MILES[0], *MILES[1]}))
                self.assertEqual(expected, get_groups(cast))

    def build(self, first, later, last, *names):
        """(groups of the cast, status of each part). Each part has its own text: the labels that all parts have, and its own entry of ``names``."""
        texts = [write_text(f"Clara Hart, the guard, the tall man, Miles, Miles Vane, {more}") for more in names]
        windows = [read(first), [*read(later), MILES], read(last)]
        cast, _, _, report = build_parts(windows, [text.ljust(max(map(len, texts))) for text in texts])
        return get_groups(cast), [part["status"] for part in report]

    def test_the_whole_book_shows_another_hart(self):
        """The second part has only one Hart, so its text alone would give Clara the lines of HART."""
        groups, status = self.build("CLARA HART [THE TALL MAN, THE GUARD]", "HART [CLARA HART]; CLARA HART [THE GUARD]", "TOBY HART []",
                                    "Hart", "Hart", "Toby Hart, Hart")
        self.assertEqual(["completed"] * 3, status)
        self.assertEqual({frozenset(HERS), frozenset({"HART"}), frozenset({"TOBY HART"}), frozenset({"MILES", "MILES VANE"})}, groups)

    def test_the_whole_book_says_that_porter_is_a_name(self):
        """The second part has "the porter" as often as "Porter", so its text alone would put PORTER in Clara's row."""
        unclear = "the porter, Porter"
        later = "CLARA HART [THE GUARD, THE TALL MAN]; THE GUARD [THE TALL MAN, PORTER]; THE TALL MAN [THE GUARD]"
        groups, status = self.build("THE TALL MAN [CLARA HART, THE GUARD]", later, "PORTER []", unclear, unclear, ", ".join(["Porter"] * 6))
        self.assertEqual(["completed", "refused", "completed"], status)
        self.assertEqual({frozenset(HERS), frozenset({"PORTER"})}, groups)

    def test_the_text_of_the_part_counts_without_a_book_text(self):
        """With a book text, only that one counts. HART [CLARA HART] is about her if the text has one Hart."""
        rows, prior = [{"name": "HART", "aliases": [FULL]}, {"name": FULL, "aliases": [GUARD]}], get_known("CLARA HART [THE GUARD, THE TALL MAN]")
        two = ONE_HART + write_text("Toby Hart")
        for part, book, name in ((ONE_HART, None, FULL), (two, None, "HART"), (ONE_HART, two, "HART"), (two, ONE_HART, FULL)):
            with self.subTest(part=part is two, book=book and book is two):
                read_rows, _ = paul_cast_parts._get_rows_and_preview(rows, part, set(prior), prior, frozenset(), book_text=book)
                self.assertEqual(name, read_rows[0]["name"])

    def test_a_reply_that_never_fits_stays_as_the_model_wrote_it(self):
        """MILES claims the guard too. CLARA HART in the place of CLARA doesn't help, so the log has the names of the reply."""
        rows = [{"name": name, "aliases": aliases} for name, aliases in read("CLARA [CLARA HART]; THE GUARD [CLARA HART]; MILES [THE GUARD]")]
        prior = get_known("CLARA HART [THE GUARD, THE TALL MAN]")
        known = (TEXT, set(prior), prior, frozenset())
        preview = paul_cast_parts._preview_cast_window(rows, *known)
        self.assertIsNotNone(preview[3])
        self.assertEqual((rows, preview), paul_cast_parts._get_rows_and_preview(rows, *known))

    def test_a_failed_second_preview_keeps_the_original_reply(self):
        """Restating Clara's name cannot fix the separate group row that tries to join Miles and Toby."""
        prior = get_known("CLARA HART [THE GUARD]")
        reply = read("CLARA [CLARA HART]; CLARA HART [THE GUARD]; THE CROWD [MILES, TOBY HART]")
        rows = [{"name": name, "aliases": aliases} for name, aliases in reply]
        known = (TEXT, set(prior), prior, frozenset())
        proposal = paul_cast_identity._get_rows_with_known_names(rows, prior, TEXT, is_refused=True)
        self.assertNotEqual(rows, proposal)
        self.assertTrue(paul_cast_parts._is_restatement(rows, proposal, prior, TEXT, TEXT, frozenset(), is_refused=True))
        preview = paul_cast_parts._preview_cast_window(rows, *known)
        self.assertIsNotNone(preview[3])
        self.assertEqual((rows, preview), paul_cast_parts._get_rows_and_preview(rows, *known))


class GroupInOneReplyTests(unittest.TestCase):
    """One reply says THE CROWD, and another writes the same label as THECROWD."""

    def test_a_group_in_one_reply_is_a_group_in_the_next(self):
        """THE GUARD was in no row of the cast: he was a second claim on the crowd that TOBY had."""
        for last in ([(UNSPACED, []), ("TOBY", [GUARD, UNSPACED])], [("TOBY", [GUARD, UNSPACED]), (UNSPACED, [])]):
            with self.subTest(last=last):
                cast, _, _, _ = build_parts([[("TOBY", [CROWD])], last], TEXT)
                self.assertEqual([(UNSPACED,), ("TOBY", GUARD)], get_rows(cast))
        cast, _, model, _ = build_parts([[("TOBY", [CROWD])], [(GUARD, ["TOBY", UNSPACED]), ("MILES", [UNSPACED])]], TEXT)
        self.assertEqual(({frozenset({"TOBY", GUARD}), frozenset({"MILES"})}, []), (get_groups(cast), model.questions))
        cast, _, _, _ = build_parts([[(GUARD, [CROWD])], [(TALL, [GUARD, UNSPACED]), (UNSPACED, [GUARD])]], TEXT)
        self.assertEqual([(GUARD,), (TALL,), (UNSPACED,)], get_rows(cast))

    @given(replies=st.lists(st.lists(st.tuples(st.sampled_from(["TOBY", GUARD, CROWD, UNSPACED]),
                                               st.lists(st.sampled_from(["MILES", GUARD, CROWD, UNSPACED]), max_size=3)), max_size=3), max_size=4))
    @example(replies=[[("TOBY", [UNSPACED])], [(GUARD, [CROWD])]])
    @example(replies=[[(UNSPACED, [])], [(UNSPACED, [CROWD])]])
    @example(replies=[[(UNSPACED, [CROWD, GUARD])], [("TOBY", [UNSPACED])]])
    def test_the_order_and_the_cut_of_the_replies_make_no_difference(self, replies):
        """The claims of each reply give the owners of all replies together."""
        rows = [[{"name": name, "aliases": aliases} for name, aliases in reply] for reply in replies]
        claims = set().union(*map(paul_cast_identity._get_group_claims, rows))
        self.assertEqual(paul_cast_identity._get_group_claims([row for reply in rows for row in reply]), claims)
        owners, said = paul_cast_identity._get_group_owners(claims), [(name, aliases) for reply in replies for name, aliases in reply]
        crowd_key = get_key(CROWD)
        is_said = any(CROWD in (name, *aliases) for name, aliases in said)
        is_group = False
        expected_owners = set()
        for name, aliases in said:
            if not ({CROWD, UNSPACED} & {name, *aliases}):
                continue
            other_keys = {get_key(alias) for alias in aliases} - {crowd_key}
            if name == UNSPACED and CROWD in aliases and other_keys:
                is_group = True
                expected_owners |= other_keys
            else:
                if CROWD == name or (CROWD in aliases and name != UNSPACED):
                    is_group = True
                expected_owners.add(get_key(name))
        self.assertEqual({crowd_key: expected_owners if is_group else set()} if is_said else {}, owners)


class BuilderVersionTests(unittest.TestCase):
    def test_a_cast_from_before_these_fixes_is_old(self):
        """The same book and the same replies can give another cast now. So the cast view says that an older version built a cast of version 5."""
        self.assertTrue(cast_list.is_cast_from_older_builder({"written": "then", "builder_version": 5}))


if __name__ == "__main__":
    unittest.main()
