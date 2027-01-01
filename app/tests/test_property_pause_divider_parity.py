"""Pauses and scene dividers of a book give the same rows in every quotation style, and after a stop (#4792).

One invented book is printed with six pairs of quotation marks. Some turns are only a pause such as `…`, and a scene
divider can stand anywhere between them. The marks are all that differs, so Step 1 must save the same rows, and the
listener must hear each pause at the same place.
"""
import re
import sys
import unittest

from hypothesis import example, given, strategies as st

from pass_quality import get_divider_reconciled_rows
from tests import hypothesis_profile
from tests import test_property_step1_save_resume_parity as runs
from tests.test_issue_3271_divider_rewrites import _get_pauses

STYLES = ("“”", '""', "「」", "『』", "«»", "„“")
MODES = ("auto", "lexical", "quotes", "llm")
PAUSES = ("…", "……", "...", "…?", "?!")
DIVIDERS = ("***", "* * *", "---", "◇", "⁂")
stops = st.sets(st.integers(1, 4), min_size=1, max_size=1)
edits = st.sampled_from((None, "***", "**_", "* * *", "---", "◆"))


@st.composite
def plans(draw):
    """-> (kind, text, whether words of the narrator follow in the same paragraph) for each paragraph."""
    texts = {"turn": lambda number: f"Bring lamp {number} to the pier.", "plain": lambda number: f"Mara walked past gate {number}.",
             "pause": lambda _: draw(st.sampled_from(PAUSES)), "divider": lambda _: draw(st.sampled_from(DIVIDERS))}
    kinds = draw(st.lists(st.sampled_from(("turn", "turn", "pause", "divider", "plain")), min_size=2, max_size=6))
    return [(kind, texts[kind](number), kind in ("turn", "pause") and draw(st.booleans())) for number, kind in enumerate(kinds)]


def get_book(plan, marks):
    """-> the paragraphs of `runs.get_page` with these quotation marks."""
    tag = [("NARRATOR", "Tomas looked over.", "")]
    return [[("SPOKEN", f"{marks[0]}{text}{marks[1]}", text), *(tag if tagged else [])] if kind in ("turn", "pause")
            else [("NARRATOR", text, "")] for kind, text, tagged in plan]


def get_pause_places(rows):
    """-> how many words the listener hears before each pause. Its length depends on how the rows were joined."""
    return [words for words, _ in _get_pauses(rows)]


class DividerModel(runs.Model):
    """Reads every line right, but types each scene divider as `edit`, or leaves it out."""

    def __init__(self, chunks, edit):
        super().__init__(chunks, False)
        self.edit = edit

    def get_split(self, message):
        rows = super().get_split(message)
        kept = [{**row, "text": self.edit or ""} if row["text"] in DIVIDERS else row for row in rows]
        kept = [row for row in kept if row["text"]]
        return kept if any(re.search(r"\w", row["text"].replace("_", "")) for row in kept) else rows


class PauseDividerProperties(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)

    @example([("turn", "Go on.", False), ("pause", "…", False), ("divider", "***", False), ("pause", "…?", True), ("plain", "It rained.", False)], "auto", {1})
    @given(plans(), st.sampled_from(MODES), stops)
    def test_the_marks_of_a_book_change_neither_its_rows_nor_its_pauses(self, plan, mode, stops):
        saved = {marks: runs.check_stopped_run(self, get_book(plan, marks), (mode, "ordinary", False), stops, lambda chunks: runs.Model(chunks, False))
                 for marks in STYLES}
        truth = runs.get_rows(get_book(plan, STYLES[0]), False)
        for marks, found in saved.items():
            self.assertEqual(saved[STYLES[0]], found, marks)
            self.assertEqual(runs.get_voices(truth), runs.get_voices(found["segmented"]), marks)
            self.assertEqual(get_pause_places(truth), get_pause_places(found["segmented"]), marks)

    @example([("turn", "Go on.", False), ("divider", "***", False), ("plain", "It rained.", False), ("divider", "◇", False), ("pause", "…", False)], "“”", None, {1})
    @given(plans(), st.sampled_from(STYLES), edits, stops)
    def test_a_divider_that_the_model_changes_comes_back_at_its_place(self, plan, marks, edit, stops):
        book = get_book(plan, marks)
        rows = runs.check_stopped_run(self, book, ("llm", "ordinary", False), stops, lambda chunks: DividerModel(chunks, edit))["segmented"]
        truth = runs.get_rows(book, False)
        self.assertEqual(runs.get_voices(truth), runs.get_voices(rows))
        self.assertEqual(get_pause_places(truth), get_pause_places(rows))
        self.assertEqual(rows, get_divider_reconciled_rows("\n\n".join(map(runs.get_page, book)), rows))


if __name__ == "__main__":
    unittest.main()
