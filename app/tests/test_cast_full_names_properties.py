"""Two rules for the names of a finished cast, on casts that Hypothesis makes up (#4610). The examples are in test_issue_4610_cast_canonical_aliases."""
import unittest

import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import assume, example, given
from hypothesis import strategies as st

from paul_cast_names import get_cast_with_full_names
from speaker_identity import get_speaker_identity_key
from tests.test_issue_4610_cast_canonical_aliases import build_both, write_book

TITLES, FIRST, LAST = ("", "Mr.", "Mrs.", "Lady", "Captain"), ("John", "Charles", "Anne"), ("Reed", "Musgrove", "Hayter")
PEOPLE = st.lists(st.tuples(st.sampled_from(TITLES), st.sampled_from(FIRST), st.sampled_from(LAST), st.booleans()),
                  min_size=1, max_size=5, unique_by=lambda person: person[:3])
# A key has no spaces and periods. So MR. ED WOOD and M. REDWOOD have one key, and so have DR. ED WOOD and D. REDWOOD.
LOOKALIKES = st.lists(st.tuples(st.sampled_from(("", "Mr.", "Dr.", "Captain")), st.sampled_from(("M.", "D.", "Ed")),
                                st.sampled_from(("Wood", "Redwood")), st.sampled_from(("full", "bare", "isolated", "dropped"))),
                      min_size=2, max_size=5, unique_by=lambda person: person[:3])


class FullNamesPropertyTest(unittest.TestCase):
    @given(PEOPLE, st.randoms(use_true_random=False))
    @example([("Mrs.", "John", "Reed", False), ("Mr.", "John", "Reed", False)], None)
    @example([("", "Charles", "Musgrove", True), ("", "Charles", "Hayter", False)], None)
    @example([("Mr.", "Charles", "Musgrove", True), ("", "Charles", "Hayter", False)], None)
    @example([("Lady", "Anne", "Reed", True), ("Lady", "John", "Reed", False), ("Mr.", "Anne", "Hayter", False)], None)
    def test_each_person_gets_the_name_that_only_this_person_can_have(self, people, rng):
        """A full name leads or joins only the one person who can have it, in every order of the rows. Nobody gains or loses a label else."""
        people = [(title, first, last, is_bare and title != "Mrs.") for title, first, last, is_bare in people]
        bare = [first for _, first, _, is_bare in people if is_bare]
        assume(len(bare) == len({*bare}))
        # MRS. JOHN REED has her husband's name. So can LADY JOHN REED, unless the cast also calls her JOHN.
        named = [person[1:3] for person in people if person[0] not in ("Mrs.", "Lady") or person[3]]
        rows, expected = [], {}
        for title, first, last, is_bare in people:
            label, plain = f"{title} {first} {last}".strip().upper(), f"{first} {last}".upper()
            is_only = named.count((first, last)) == 1
            if is_bare:
                rows.append((first.upper(), [label]))
                if is_only and [name for name, _ in named].count(first) > 1:
                    expected[plain] = [first.upper(), *([label] if title else [])]
                else:
                    expected[first.upper()] = [label]
            else:
                rows.append((label, []))
                expected[label] = [plain] if title not in ("", "Mrs.", "Lady") and is_only else []
        if rng:
            rng.shuffle(rows)
        book = [f"{title} {first} {last}".strip() for title, first, last, _ in people] + [first for _, first, _, _ in people]
        self.assertEqual(expected, build_both(rows, *book))

    @given(LOOKALIKES)
    @example([("Mr.", "Ed", "Wood", "full"), ("Captain", "M.", "Redwood", "full")])
    @example([("Mr.", "Ed", "Wood", "isolated"), ("Captain", "M.", "Redwood", "bare"), ("", "M.", "Wood", "full")])
    @example([("Mr.", "Ed", "Wood", "dropped"), ("Captain", "M.", "Redwood", "full")])
    def test_no_row_gains_the_key_of_somebody_else(self, people):
        """A key that another row or a dropped alias has, with or without its title, never gets a second owner."""
        def get_keys(row):
            return {get_speaker_identity_key(label) for label in (row["name"], *row["aliases"])}

        places = {"full": [], "bare": [], "isolated": [], "dropped": []}
        for title, first, last, place in people:
            label = f"{title} {first} {last}".strip().upper()
            places[place].append({"name": first.upper(), "aliases": [label]} if place == "bare" else {"name": label, "aliases": []})
        cast, isolated = places["full"] + places["bare"], places["isolated"]
        before = [get_keys(row) for row in (*cast, *isolated)]
        assume(sum(map(len, before)) == len(set().union(*before)))      # The build has given each key to one row.
        dropped = [(row["name"], "ANN", "not attested in source text") for row in places["dropped"]]
        book = write_book(*(part for title, first, last, _ in people for part in (f"{title} {first} {last}".strip(), first)))
        done = get_cast_with_full_names(cast, dropped, book, isolated=isolated)
        after = [get_keys(row) for row in (*done, *isolated)]
        self.assertEqual(sum(map(len, after)), len(set().union(*after)), done)
        for old, new in zip(before, after, strict=True):
            self.assertLessEqual(old, new)
            self.assertFalse((new - old) & {get_speaker_identity_key(alias) for alias, _, _ in dropped}, done)


if __name__ == "__main__":
    unittest.main()
