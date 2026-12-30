"""One rule for the names of a finished cast, on casts that Hypothesis makes up (#4610). The examples are in test_issue_4610_cast_canonical_aliases."""
import unittest

import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import assume, example, given
from hypothesis import strategies as st

from tests.test_issue_4610_cast_canonical_aliases import build_both

TITLES, FIRST, LAST = ("", "Mr.", "Mrs.", "Lady", "Captain"), ("John", "Charles", "Anne"), ("Reed", "Musgrove", "Hayter")
PEOPLE = st.lists(st.tuples(st.sampled_from(TITLES), st.sampled_from(FIRST), st.sampled_from(LAST), st.booleans()),
                  min_size=1, max_size=5, unique_by=lambda person: person[:3])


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


if __name__ == "__main__":
    unittest.main()
