"""One more part of a book never costs a person a name, in five languages (#4792).

`build_parts` runs the real cast build in parts with a model that only makes true replies about invented people. No two of
them share a label. So a later part can bring labels and people, but if it says nothing new, no earlier row may get shorter.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_cast_identity_graph import CASED, UNCASED, build_parts, get_groups

# language: (a sentence of the book, the labels of each person with the main name first)
BOOKS = {
    "English": (CASED, (("CLARA HART", "CLARA", "MISS HART", "THE LANDLADY"), ("TOBIAS REED", "TOBIAS", "TOBY", "THE PORTER"),
                        ("MILES VANE", "MILES", "MR. VANE", "THE TALL MAN"), ("EDWARD BELL", "EDWARD", "NED", "THE COLONEL"))),
    "Spanish": ("Entonces {} habló. ", (("JOSÉ MORENO", "JOSÉ", "DON JOSÉ", "EL HOMBRE ALTO"), ("LUCÍA VARGAS", "LUCÍA", "LA COCINERA"),
                                        ("ANDRÉS PEÑA", "ANDRÉS", "EL GUARDIA"), ("INÉS ROCA", "INÉS"))),
    "Russian": ("Тут {} ответил. ", (("ОЛЕГ ПЕТРОВ", "ОЛЕГ", "ПЕТРОВ"), ("МАРИЯ СОКОЛОВА", "МАРИЯ", "МАША"),
                                     ("ИВАН ЛЕБЕДЕВ", "ИВАН"), ("АННА ВОЛКОВА", "АННА"))),
    "Japanese": (UNCASED, (("田中一郎", "田中", "一郎"), ("鈴木花子", "鈴木", "花子"), ("佐藤健", "佐藤"), ("高橋アヤ", "アヤ"))),
    "Chinese": ("{}说道。", (("张三丰", "三丰"), ("李小龙", "小龙"), ("王明月", "明月"), ("赵子云", "子云"))),
}


def write_label(label):
    """A description starts with an article, and the book has it in small letters."""
    return label.lower() if label.startswith(("THE ", "EL ", "LA ")) else label.title()


def get_cast_groups(case, language, parts):
    """Build the cast. -> its rows as sets of labels. Every label is in the text of every part."""
    sentence, people = BOOKS[language]
    text = "".join(sentence.format(write_label(label)) for person in people for label in person) * 3
    cast, _, _, report = build_parts(parts, text, people)
    case.assertEqual({"completed"}, {part["status"] for part in report})
    return get_groups(cast)


@st.composite
def replies(draw, *, main_name_first):
    """-> (language, a true reply for each part). A row can start with any label of the person, or always with the main name."""
    language = draw(st.sampled_from(sorted(BOOKS)))
    parts = []
    for _ in range(draw(st.integers(1, 4))):
        rows = []
        for person in draw(st.permutations(BOOKS[language][1]))[:draw(st.integers(1, 3))]:
            labels = draw(st.permutations(person))[:draw(st.integers(1, len(person)))]
            if main_name_first:
                labels = [person[0], *(label for label in labels if label != person[0])]
            rows.append((labels[0], labels[1:]))
        parts.append(rows)
    return language, parts


class CastPartsProperties(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)

    @example(("Japanese", [[("田中一郎", ["田中"])], [("鈴木花子", []), ("田中一郎", ["一郎"])], [("鈴木花子", ["花子"])]]))
    @given(replies(main_name_first=True))
    def test_each_part_only_adds_what_it_says(self, reply):
        """After each part, a person has exactly the labels that the replies gave them so far."""
        language, parts = reply
        for order in (parts, parts[::-1]):
            known = {}
            for count, rows in enumerate(order, 1):
                for name, aliases in rows:
                    known.setdefault(name, {name}).update(aliases)
                self.assertEqual({frozenset(labels) for labels in known.values()}, get_cast_groups(self, language, order[:count]))

    @example(("English", [[("THE LANDLADY", ["CLARA", "MISS HART"])], [("CLARA HART", ["MISS HART"])]]), 0)
    @example(("Russian", [[("МАША", ["МАРИЯ СОКОЛОВА"]), ("АННА", [])], [("МАРИЯ", ["МАРИЯ СОКОЛОВА"])]]), 0)
    @given(replies(main_name_first=False), st.integers(0, 3))
    def test_a_part_without_news_about_a_person_costs_the_row_nothing(self, reply, repeated):
        """The replies start with different labels, so one person can have two rows, and a label that both rows claim goes to
        neither. A part that repeats a reply can only give such a label back. One that only brings somebody new changes no row."""
        language, parts = reply
        people = BOOKS[language][1]
        groups = get_cast_groups(self, language, parts)
        again = get_cast_groups(self, language, [*parts, parts[repeated % len(parts)]])
        for group in groups | again:
            self.assertEqual(1, sum(not group.isdisjoint(person) for person in people), group)
        for group in groups:
            self.assertTrue(any(group <= later for later in again), (group, again))
        said = {label for rows in parts for name, aliases in rows for label in (name, *aliases)}
        for new in [person for person in people if said.isdisjoint(person)][:1]:
            self.assertEqual({*groups, frozenset(new)}, get_cast_groups(self, language, [*parts, [(new[0], [*new[1:]])]]))


if __name__ == "__main__":
    unittest.main()
