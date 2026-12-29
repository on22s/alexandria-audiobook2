"""Lexical reads a single-quoted turn with its own dash tag as speech (#4466)."""
import unittest

from hypothesis import example, given, strategies as st

import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _stub_client
from tests.test_issue_4311_plain_dash_beside_quotation import _get_decision, _get_params, _passes_gate, _resumes
from tests.test_nested_dash_dialogue import _rows


DOUBLE = "—They ran. “Stop!”—cried Ann."
CURLY = "—He left. ‘Go!’—said Paul."
STRAIGHT = "—He left. 'Go!'—said Paul."
LABEL = "quote_presegmented"


class LexicalDashSinglesTests(unittest.TestCase):
    def test_step_one_separates_the_quote_and_keeps_the_old_checkpoint(self):
        for source, expected, saved in (
                (CURLY + "\n" + DOUBLE,
                 _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\n—They ran."),
                       ("S", "Stop!"), ("N", "—cried Ann.")),
                 _rows(("N", CURLY + "\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))),
                (STRAIGHT, _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.")),
                 _rows(("S", "He left. 'Go!'"), ("N", "said Paul.")))):
            with self.subTest(source=source):
                labels = []
                rows = tp.segment_chunk_adaptively(
                    _stub_client([]), "stub", source, _get_params("lexical"), resolution_sink=labels)
                self.assertEqual((expected, [LABEL]), (rows, labels))
                self.assertTrue(_passes_gate(source, rows, "lexical"))
                self.assertFalse(_passes_gate(source, saved, "lexical"))
                self.assertTrue(_resumes(source, rows, "lexical", LABEL))
                self.assertTrue(_resumes(source, saved, "lexical", LABEL))
                for reading in (rows, saved):
                    wrong = [*reading[:-1], dict(reading[-1], type="SPOKEN")]
                    self.assertFalse(_resumes(source, wrong, "lexical", LABEL))

    @given(st.sampled_from(("‘’", "''")), st.sampled_from(("He left.", "They turned!", "No.")),
           st.sampled_from(("Go!", "Don't move!", "Is it over?", "Wait,", "I won’t.")),
           st.sampled_from(("—said Paul.", " — she said.", "—asked Tom.")),
           st.sampled_from(("", "before", "after")), st.sampled_from(("\n", "\n\n", "\r\n")))
    @example("''", "No.", "Go!", " — she said.", "before", "\r\n")
    @example("‘’", "He left.", "Go!", "—said Paul.", "after", "\n")
    @example("''", "He left.", "Go!", "—said Paul.", "", "\n")
    def test_only_the_words_between_the_marks_are_spoken(self, pair, lead, speech, tag, neighbor, gap):
        source = f"—{lead} {pair[0]}{speech}{pair[1]}{tag}"
        before, after = "—" + lead, tag.strip()
        if neighbor == "before":
            source = DOUBLE + gap + source
            before = "—cried Ann." + gap + before
        if neighbor == "after":
            source += gap + DOUBLE
            after += gap + "—They ran."
        rows = _rows(("N", before), ("S", speech), ("N", after))
        if neighbor == "before":
            rows = _rows(("N", "—They ran."), ("S", "Stop!")) + rows
        if neighbor == "after":
            rows += _rows(("S", "Stop!"), ("N", "—cried Ann."))
        self.assertEqual((rows, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, rows, "lexical", LABEL))

    def test_a_plain_turn_or_credit_beside_single_marks_still_needs_the_reply(self):
        for source in (CURLY, STRAIGHT):
            for line in ("—I stay.", "—Alexander Pope"):
                text = line + "\n" + source
                self.assertEqual((None, None), _get_decision(text, "lexical"))
                for role, body in (("S", line[1:]), ("N", line)):
                    rows = _rows((role, body), ("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
                    self.assertTrue(_passes_gate(text, rows, "lexical"))
                    self.assertTrue(_resumes(text, rows, "lexical", "clean"))

    def test_a_second_tagged_single_keeps_its_own_role_in_older_saves(self):
        source = CURLY + "\n‘Hello!’ Bob said.\n" + DOUBLE
        rest = (("S", "Hello!"), ("N", "Bob said.\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))
        older = _rows(("N", CURLY), *rest)
        current = _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."), *rest)
        self.assertEqual((current, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, older, "lexical", LABEL))
        self.assertFalse(_resumes(source, [*older[:-1], dict(older[-1], type="SPOKEN")], "lexical", LABEL))

        title = CURLY + "\n‘Hello!’ Bob said.\nIt was named “Go!”"
        saved = _rows(("N", CURLY), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("N", "Go!"))
        self.assertTrue(_resumes(title, saved, "lexical", LABEL))
        self.assertFalse(_resumes(title, [*saved[:-1], dict(saved[-1], type="SPOKEN")], "lexical", LABEL))

    def test_two_single_quoted_turns_use_their_own_offsets(self):
        source = STRAIGHT + "\n—She stood. ‘Go!’—cried Mrs. Brown."
        rows = _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\n—She stood."),
                     ("S", "Go!"), ("N", "—cried Mrs. Brown."))
        self.assertEqual((rows, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, rows, "lexical", LABEL))

    def test_repeated_words_keep_the_role_at_each_occurrence(self):
        source = STRAIGHT + "\nIt was named “Go!”"
        rows, label = _get_decision(source, "lexical")
        self.assertEqual(LABEL, label)
        self.assertEqual(_rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\nIt was named")),
                         rows[:-1])
        self.assertEqual({"type": "NARRATOR", "text": "Go!", "quote_role": "LEXICAL_QUOTE"}, rows[-1])
        self.assertTrue(_resumes(source, rows, "lexical", label))

    def test_a_tag_does_not_settle_another_quotation_or_an_earlier_dash_clause(self):
        for source in (CURLY + "\n‘Is that all?’", "—I will wait—she said. 'Stay!'—said Paul.",
                       "—He left. ‘Go!’—said the sign.", "—He left. ‘Go!’—said Paul. Then he waved.",
                       "—He left. ‘Go!’—said Paul.\n—We stay—said Ann.", "—He paused. ‘Go!’ said Paul.",
                       "—Mr. ‘Go!’—said Paul.", "—He studied “The Gate” there. ‘Go!’—said Paul.",
                       "He left\n—her dog ran. ‘Go!’—said Paul."):
            with self.subTest(source=source):
                self.assertEqual((None, None), _get_decision(source, "lexical"))

        # A second dash with its own tag leaves the first line to the reply.
        # The lexical reading must not split the first quote out of that line.
        source = CURLY + "\n—We stay—said Ann."
        analysis = tp.get_segment_analysis(source, _get_params("lexical"))
        self.assertEqual(_rows(("N", CURLY), ("S", "We stay"), ("N", "said Ann.")),
                         tp.classify_lexical_quote_regions(source, analysis)["regions"])
        self.assertTrue(_passes_gate(
            source, _rows(("S", "He left. ‘Go!’"), ("N", "said Paul."), ("S", "We stay"), ("N", "said Ann.")),
            "lexical"))

    def test_a_quoted_word_in_a_dash_speech_stays_in_that_speech(self):
        for speech in ("I said 'Go!'", "I said, ‘Go!’", "Tell 'em to go!", "It's the boys' turn.", "I mentioned 'Emma'"):
            source = f"—{speech}—said Paul."
            self.assertEqual((_rows(("S", speech), ("N", "said Paul.")), LABEL), _get_decision(source, "lexical"))

    def test_auto_still_asks_and_resumes_its_saved_reply(self):
        for source, saved in (
                (CURLY + "\n" + DOUBLE,
                 _rows(("N", CURLY + "\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))),
                (STRAIGHT, _rows(("S", "He left. 'Go!"), ("N", "said Paul.")))):
            self.assertEqual((None, None), _get_decision(source, "auto"))
            self.assertTrue(_resumes(source, saved, "auto", "clean"))


if __name__ == "__main__":
    unittest.main()
