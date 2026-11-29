"""Chunks split between sentences, never at a comma or an abbreviation (#2465)."""

import unittest

from project import group_into_chunks


def chunk_texts(text, max_chars):
    return [chunk["text"] for chunk in group_into_chunks(
        [{"speaker": "NARRATOR", "text": text, "instruct": ""}],
        max_chars=max_chars)]


class SentenceChunkBoundaryTests(unittest.TestCase):
    def test_last_sentence_boundary_is_used_instead_of_the_last_space(self):
        text = ("The rain fell hard against the window while the old house "
                "settled. Mara counted every drop on the glass and waited for "
                "the storm to pass. Then she left.")
        self.assertEqual([
            "The rain fell hard against the window while the old house settled.",
            "Mara counted every drop on the glass and waited for the storm to pass.",
            "Then she left.",
        ], [chunk.strip() for chunk in chunk_texts(text, 80)])

    def test_abbreviation_period_is_not_a_sentence_end(self):
        for title in ('Mr.', 'Mrs.', 'Ms.', 'Dr.'):
            with self.subTest(title=title):
                self.assertEqual([
                    f"{title} Vale waited by the gate.",
                    "The rain kept falling.",
                ], [chunk.strip() for chunk in chunk_texts(
                    f"{title} Vale waited by the gate. The rain kept falling.",
                    35)])

    def test_commas_semicolons_and_colons_are_not_boundaries(self):
        chunks = chunk_texts(
            "She waited, listening; the house was quiet: no one moved. "
            "Then she left.", 60)
        self.assertEqual([
            "She waited, listening; the house was quiet: no one moved.",
            "Then she left.",
        ], [chunk.strip() for chunk in chunks])

    def test_question_and_exclamation_marks_end_sentences(self):
        self.assertEqual([
            "Who goes there?",
            "Nobody answered!",
            "The door closed.",
        ], [text.strip() for text in chunk_texts(
            "Who goes there? Nobody answered! The door closed.", 20)])

    def test_a_single_overlong_sentence_still_uses_the_bounded_fallback(self):
        # The issue prefers sentence boundaries, but a single sentence longer
        # than the TTS budget cannot be left unbounded. The fallback stays at
        # a word edge and never exceeds the limit.
        text = "word " * 30 + "end."
        chunks = chunk_texts(text, 40)
        self.assertTrue(len(chunks) > 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 40)
        self.assertEqual(" ".join(text.split()),
                         " ".join(" ".join(chunks).split()))


if __name__ == "__main__":
    unittest.main()
