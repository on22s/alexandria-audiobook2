"""The names that a finished cast has for each person (#4610).

MR. JOHN DASHWOOD also answers to JOHN DASHWOOD, and his wife MRS. JOHN DASHWOOD doesn't. CHARLES is CHARLES MUSGROVE
if the cast has another Charles. All names come from public-domain novels or are invented, and so are the sentences.
"""
import itertools
import json
import unittest
from types import SimpleNamespace

import cast_list
import paul_cast_parts
from three_pass_generate import get_cast_from_data


class Replies:
    """A stand-in model with one prepared reply for each part of the book. A retry gets the same reply."""

    def __init__(self, windows):
        self.windows = windows
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        number = int(request["messages"][0]["content"].rsplit("Part ", 1)[1].split(".", 1)[0])
        content = json.dumps([{"name": name, "aliases": aliases} for name, aliases in self.windows[number]])
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def build_parts(windows, texts):
    """(cast, dropped) of a build in parts. The ``texts`` of the parts have one length."""
    parts = [f"Part {number}. {text}\n\n" for number, text in enumerate(texts)]
    cast, _, dropped = cast_list.request_incremental_cast(Replies(windows), "fixture", "".join(parts), len(parts[0]), 8000)
    get_cast_from_data(cast, saved=False)
    return cast, dropped


def build_whole(rows, text):
    """(cast, dropped) of a whole-book build after the reply ``rows``."""
    cast, dropped, _, _ = paul_cast_parts._finalize_whole_book_cast([{"name": name, "aliases": aliases} for name, aliases in rows], text)
    get_cast_from_data(cast, saved=False)
    return cast, dropped


def write_book(*labels):
    """A text that has each label as the book spells it, in the middle of a sentence."""
    return "".join(f"Then {label} spoke. " for label in labels) * 3


def build_both(rows, *labels):
    """{name: aliases} of the finished cast. A build in parts and a whole-book build must agree on it."""
    text = write_book(*labels)
    parts, whole = build_parts([rows], [text])[0], build_whole(rows, text)[0]
    parts, whole = ({row["name"]: row["aliases"] for row in cast} for cast in (parts, whole))
    assert parts == whole, (parts, whole)
    return parts


class PlainFullNameTest(unittest.TestCase):
    def test_a_husband_gets_his_plain_name_and_his_wife_does_not(self):
        rows = [("MRS. JOHN DASHWOOD", ["FANNY"]), ("MR. JOHN DASHWOOD", ["HER HUSBAND"]), ("MRS. DASHWOOD", [])]
        book = ("Mrs. John Dashwood", "Fanny", "Mr. John Dashwood", "her husband", "Mrs. Dashwood")
        for order in itertools.permutations(rows):
            with self.subTest(order=[name for name, _ in order]):
                self.assertEqual({"MRS. JOHN DASHWOOD": ["FANNY"], "MR. JOHN DASHWOOD": ["HER HUSBAND", "JOHN DASHWOOD"],
                                  "MRS. DASHWOOD": []}, build_both(order, *book))

    def test_a_title_before_a_first_name_and_a_surname_comes_off(self):
        for label, plain in (
                ("Dr. Henry Jekyll", "HENRY JEKYLL"), ("Doctor Henry Jekyll", "HENRY JEKYLL"), ("Mister John Reed", "JOHN REED"),
                ("Captain Frederick Wentworth", "FREDERICK WENTWORTH"), ("Miss Jane Fairfax", "JANE FAIRFAX"),
                ("Sir Percival Glyde", "PERCIVAL GLYDE"), ("Lady Catherine de Bourgh", "CATHERINE DE BOURGH"),
                ("Dr. Abraham van Helsing", "ABRAHAM VAN HELSING"), ("Mr. Henry van der Luyden", "HENRY VAN DER LUYDEN"), ("Major General John Reed", "JOHN REED"),
                ("the Reverend John Reed", "JOHN REED"), ("Mr. J. B. Reed", "J. B. REED")):
            with self.subTest(label=label):
                self.assertEqual({label.upper(): [plain], "ELINOR": []},
                                 build_both([(label.upper(), []), ("ELINOR", [])], label, "Elinor"))

    def test_a_label_that_is_no_title_with_a_full_name_stays_as_it_is(self):
        for label in ("Colonel Brandon", "Sir John", "Mrs. John Dashwood", "Missus John Dashwood", "Mr. van der Luyden", "Mr. de Winter",
                      "Mr. St. Clare", "Mr. Saint Clare", "St. John Rivers", "Mr. Le Blanc", "Mr. Smith-Jones", "the White Rabbit", "Anne Elliot",
                      "Queen of Hearts", "Captain of the Guard", "Mr. Darcy's valet"):
            with self.subTest(label=label):
                self.assertEqual({label.upper(): [], "ELINOR": []},
                                 build_both([(label.upper(), []), ("ELINOR", [])], label, "Elinor"))

    def test_a_chapter_title_in_capitals_does_not_turn_a_description_into_a_name(self):
        self.assertEqual({"QUEEN OF HEARTS": []}, build_both([("QUEEN OF HEARTS", [])], "Queen of Hearts", "the QUEEN OF HEARTS"))

    def test_a_book_in_capitals_only_still_has_names(self):
        self.assertEqual({"MR. JOHN DASHWOOD": ["JOHN DASHWOOD"]}, build_both([("MR. JOHN DASHWOOD", [])], "MR. JOHN DASHWOOD"))

    def test_a_couple_in_one_row_is_no_person_with_a_title(self):
        rows = [("MR. AND MRS. REED", []), ("ELINOR", [])]
        self.assertEqual(dict(rows), build_both(rows, "MR. AND MRS. REED", "ELINOR"))

    def test_a_plain_name_that_fits_somebody_else_goes_to_nobody(self):
        for other, aliases in (("JOHN REED", []), ("SAILOR", ["JOHN REED"]), ("DR. JOHN REED", []), ("SAILOR", ["MR. JOHN REED"])):
            rows = [("CAPTAIN JOHN REED", []), (other, aliases)]
            for order in (rows, rows[::-1]):
                with self.subTest(order=order):
                    self.assertEqual(dict(rows), build_both(
                        order, "Captain John Reed", "John Reed", "Dr. John Reed", "Mr. John Reed", "Sailor"))

    def test_a_plain_name_that_two_people_claimed_stays_out(self):
        text = write_book("Mr. John Dashwood", "Mrs. John Dashwood", "John Dashwood", "Fanny")
        rows = [("MR. JOHN DASHWOOD", ["JOHN DASHWOOD"]), ("MRS. JOHN DASHWOOD", ["JOHN DASHWOOD"])]
        for cast, dropped in (build_whole(rows, text), build_parts([rows], [text]), build_parts([rows[:1], rows[1:]], [text, text])):
            self.assertIn("JOHN DASHWOOD", [alias for alias, _, _ in dropped])
            self.assertEqual([], [row for row in cast if "JOHN DASHWOOD" in row["aliases"]])

    def test_an_alias_that_one_part_did_not_have_is_no_dispute(self):
        # The second reply repeats a name from the roster. Its part of the book has no John, so the build drops the alias there.
        first, second = "Then Mr. John Reed spoke to Ann. ", "Then nobody else spoke to Ann. "
        rows = [[("MR. JOHN REED", []), ("ANN", [])], [("MR. JOHN REED", ["JOHN REED"]), ("ANN", [])]]
        cast, dropped = build_parts(rows, [first.ljust(40), second.ljust(40)])
        self.assertEqual([("JOHN REED", "MR. JOHN REED", "not attested in source text")], dropped)
        self.assertEqual({"MR. JOHN REED": ["JOHN REED"], "ANN": []}, {row["name"]: row["aliases"] for row in cast})
        # Here the reply gives his name to Ann. That is a dispute, even if this part of the book doesn't have the name.
        cast, dropped = build_parts([rows[0], [("ANN", ["JOHN REED"])]], [first.ljust(40), second.ljust(40)])
        self.assertEqual([("JOHN REED", "ANN", "not attested in source text")], dropped)
        self.assertEqual({"MR. JOHN REED": [], "ANN": []}, {row["name"]: row["aliases"] for row in cast})


class FullNameForSharedFirstNameTest(unittest.TestCase):
    BOOK = ("Charles", "Charles Musgrove", "Charles Hayter", "cousin Charles", "Mr. Charles Musgrove", "Mr. Musgrove",
            "Edward Reed", "Charles Edward Musgrove", "Mrs. Charles", "Charles the butler", "Charles the Elder", "Hayter", "Sailor", "Mr. Charles Hayter")

    def test_the_full_name_leads_if_two_people_have_the_first_name(self):
        for other in (("CHARLES HAYTER", ["COUSIN CHARLES"]), ("HAYTER", ["CHARLES HAYTER"]), ("MR. CHARLES HAYTER", ["CHARLES HAYTER"])):
            rows = [("CHARLES", ["CHARLES MUSGROVE"]), other]
            for order in (rows, rows[::-1]):
                with self.subTest(order=order):
                    self.assertEqual({"CHARLES MUSGROVE": ["CHARLES"], other[0]: other[1]}, build_both(order, *self.BOOK))

    def test_a_title_does_not_hide_the_shared_first_name(self):
        rows = [("CHARLES", ["CHARLES MUSGROVE"]), ("MR. CHARLES HAYTER", [])]
        self.assertEqual({"CHARLES MUSGROVE": ["CHARLES"], "MR. CHARLES HAYTER": ["CHARLES HAYTER"]}, build_both(rows, *self.BOOK))

    def test_the_other_aliases_stay_and_a_title_makes_no_second_full_name(self):
        rows = [("CHARLES", ["MR. MUSGROVE", "CHARLES MUSGROVE", "MR. CHARLES MUSGROVE", "COUSIN CHARLES"]), ("CHARLES HAYTER", [])]
        for book in (self.BOOK, (*self.BOOK, "Cousin Charles", "Cousin Charles", "Cousin Charles")):
            self.assertEqual({"CHARLES MUSGROVE": ["CHARLES", "MR. MUSGROVE", "MR. CHARLES MUSGROVE", "COUSIN CHARLES"],
                              "CHARLES HAYTER": []}, build_both(rows, *book))

    def test_the_first_name_leads_otherwise(self):
        full = ["CHARLES MUSGROVE"]
        for aliases, *others in (
                (full, ("ANNE", [])),                                               # nobody shares the first name
                (full, ("MRS. CHARLES", [])),                                       # that is her husband's name
                (["CHARLES MUSGROVE", "CHARLES EDWARD MUSGROVE"], ("CHARLES HAYTER", [])),
                (["CHARLES MUSGROVE", "EDWARD REED"], ("CHARLES HAYTER", [])),
                (["EDWARD REED"], ("CHARLES HAYTER", [])),
                (["CHARLES THE BUTLER"], ("CHARLES HAYTER", [])),                   # a description
                (["CHARLES THE ELDER"], ("CHARLES HAYTER", [])),
                (["MR. MUSGROVE"], ("CHARLES HAYTER", [])),
                (full, ("CHARLES HAYTER", []), ("MR. CHARLES MUSGROVE", []))):      # his father, perhaps
            with self.subTest(aliases=aliases, others=others):
                rows = [("CHARLES", aliases), *others]
                self.assertEqual(dict(rows), build_both(rows, *self.BOOK, "Anne"))

    def test_a_canonical_name_of_two_words_stays(self):
        rows = [("CHARLES MUSGROVE", ["CHARLES EDWARD MUSGROVE"]), ("CHARLES HAYTER", [])]
        self.assertEqual(dict(rows), build_both(rows, *self.BOOK))


if __name__ == "__main__":
    unittest.main()
