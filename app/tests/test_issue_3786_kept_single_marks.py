"""A speech row that keeps its quote marks is saved without them, for ‘…’ as for “…” (#3786)."""
import unittest
from unittest.mock import patch

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3784_long_single_quotes import read_rows
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

PAIRS = ("‘’", "''", "“”", '""', "„“", "„”", "«»", "»«", "「」", "『』", "＂＂")


class KeptSingleMarksTests(unittest.TestCase):
    params = LLMGenParams(segmentation="auto")

    def run_step1(self, chunk, rows, before="", after=""):
        """-> (the saved rows, was the first reply accepted?) for a chunk between two others"""
        client = get_client(rows)
        analyses = list(pq.iter_chunk_quote_analyses([part for part in (before, chunk, after) if part]))
        saved = worker.segment_chunk_adaptively(client, "stub", chunk, self.params, quote_analysis=analyses[bool(before)])
        return saved, client.chat.completions.create.call_count == 1

    def repair(self, chunk, rows):
        """-> what Step 1 makes of a reply before it checks it"""
        results = []

        def reply(*args, transform_entries, **kwargs):
            results.append(transform_entries(read_rows(*rows)))
            return results[0]["entries"]

        with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=reply):
            worker.segment_chunk(None, "stub", chunk, self.params, quote_analysis=next(pq.iter_chunk_quote_analyses([chunk])))
        return results[0]

    def assert_saved(self, chunk, reply, saved, **around):
        self.assertEqual((read_rows(*saved), True), self.run_step1(chunk, read_rows(*reply), **around))

    def test_the_marks_around_a_speech_are_not_saved(self):
        for left, right in PAIRS:
            def mark(text, left=left, right=right):
                return left + text + right

            with self.subTest(marks=left + right):
                # The name makes Step 1 ask the model.
                name = f"They called it {mark('the long walk')} at home."
                self.assert_saved(f"{name}\n\n{mark('Look, a sail.')} said Mara. {mark('It is late!')}",
                                  ("-" + name, "+" + mark("Look, a sail."), "-said Mara.", "+" + mark("It is late!")),
                                  ("-" + name, "+Look, a sail.", "-said Mara.", "+It is late!"))

    def test_a_mark_that_reopens_a_speech_is_not_saved(self):
        for left, right in PAIRS:
            if left == "»":
                continue  # `»` also closes here, so a paragraph that starts with it does not show a reopened speech.
            name = f"They called it {left}the long walk{right} at home."
            chunk = f"{name}\n\n{left}The tide came in.\n\n{left}The wind rose.\n\n{left}Then it rained,{right} said Idris."
            with self.subTest(marks=left + right):
                self.assert_saved(
                    chunk, ("-" + name, f"+{left}The tide came in.", f"+{left}The wind rose.", f"+{left}Then it rained,{right}",
                            "-said Idris."),
                    ("-" + name, "+The tide came in.", "+The wind rose.", "+Then it rained,", "-said Idris."))

    def test_a_row_that_keeps_one_mark_loses_that_one(self):
        chunk = "‘Look, a sail!’ said Mara. ‘It is late.’"
        for first, last in (("‘Look, a sail!", "It is late.’"), ("Look, a sail!’", "‘It is late.")):
            with self.subTest(first=first):
                self.assert_saved(chunk, ("+" + first, "-said Mara.", "+" + last),
                                  ("+Look, a sail!", "-said Mara.", "+It is late."))

    def test_a_row_is_found_behind_the_rows_before_it(self):
        self.assert_saved("He met the boys’ dog. ‘He met the boys’ said Idris.",
                          ("-He met the boys’ dog.", "+He met the boys’", "-said Idris."),
                          ("-He met the boys’ dog.", "+He met the boys", "-said Idris."))

    def test_a_row_that_is_not_in_the_text_moves_no_other_row(self):
        # The third row has one space where the source has two. A search that starts again too early finds the narrated boys.
        chunk = "Idris saw it all. He met the boys’ dog. The  dog ran. ‘He met the boys’ said Idris."
        rows = ("-Idris saw it all. He met the boys’ dog.", "-The dog ran.", "+He met the boys’", "-said Idris.")
        self.assert_saved(chunk, rows, (*rows[:2], "+He met the boys", rows[3]))
        # An empty row is dropped.
        self.assert_saved("‘Go home,’ said Mara. ‘Go home,’ said Idris.",
                          ("+‘Go home,’", "-said Mara.", "+", "-", "+‘Go home,’", "-said Idris."),
                          ("+Go home,", "-said Mara.", "+Go home,", "-said Idris."))

    def test_a_speech_of_one_letter_loses_its_marks(self):
        self.assert_saved("‘Who won?’ said Mara. ‘I’ said Idris.",
                          ("+‘Who won?’", "-said Mara.", "+‘I’", "-said Idris."),
                          ("+Who won?", "-said Mara.", "+I", "-said Idris."))

    def test_an_apostrophe_at_the_edge_of_a_row_is_text(self):
        for chunk, *rows in (
                ("“‘Tis a boat for the boys’” said Mara.", "+‘Tis a boat for the boys’", "-said Mara."),
                ("\"'Tis a boat for the boys'\" said Mara.", "+'Tis a boat for the boys'", "-said Mara."),
                ("‘’Tis a boat for the lads!’ said Mara.", "+’Tis a boat for the lads!", "-said Mara."),
                ("“‘Hamlet’” said Mara. “Go!”", "+‘Hamlet’", "-said Mara.", "+Go!"),
                ("“‘Hamlet’ is long!” said Mara.", "+‘Hamlet’ is long!", "-said Mara."),
                ("It was the boys’ boat.\n\n“Go!” said Mara.", "-It was the boys’ boat.", "+Go!", "-said Mara.")):
            name = "They called it “the long walk” at home." if "“" in chunk else "They called it 'the long walk' at home."
            with self.subTest(chunk=chunk):
                self.assert_saved(f"{name}\n\n{chunk}", ("-" + name, *rows), ("-" + name, *rows))

    def test_the_last_apostrophe_of_an_open_paragraph_is_text(self):
        # The speech may have lost its closer, so the last mark can be the apostrophe of the word.
        for speech in ("We were goin’", "It is the boys’"):
            with self.subTest(speech=speech):
                self.assert_saved(f"‘{speech}\n\n‘Swallow’ was her name.", (f"+‘{speech}", "-‘Swallow’ was her name."),
                                  ("+" + speech, "-‘Swallow’ was her name."))

    def test_a_kept_mark_does_not_hide_a_wrong_role(self):
        chunk = "‘Look, a sail!’ said Mara.\n\n‘It is late!’ said Idris."
        self.assertTrue(self.run_step1(chunk, read_rows("+‘Look, a sail!’", "-said Mara.", "+‘It is late!’", "-said Idris."))[1])
        for rows in (("+‘Look, a sail!’", "+said Mara.", "+‘It is late!’", "-said Idris."),
                     ("+‘Look, a sail!’ said Mara.", "+‘It is late!’", "-said Idris."),
                     ("+‘Look, a sail!’", "-said Mara.", "-‘It is late!’ said Idris."),
                     ("+‘Look, a boat!’", "-said Mara.", "+‘It is late!’", "-said Idris.")):
            with self.subTest(rows=rows):
                self.assertFalse(self.run_step1(chunk, read_rows(*rows))[1])

    def test_the_marks_of_a_pause_stay_with_it(self):
        chunk = "‘Look, a sail!’ said Mara.\n\n‘…’\n\n‘It is late!’ said Idris."
        for pause in ("‘…’", "…"):
            with self.subTest(pause=pause):
                self.assert_saved(
                    chunk, ("+‘Look, a sail!’", "-said Mara.", "+" + pause, "+‘It is late!’", "-said Idris."),
                    ("+Look, a sail!", "-said Mara.", "+" + pause, "+It is late!", "-said Idris."))

    def test_a_quotation_inside_a_speech_keeps_its_marks(self):
        lead = "‘Look, a sail!’ said Mara.\n\n"
        for speech in ("“Go,” he said, “now.”", "“Go,” he said, and wept.", "He wept and said, “Go.”"):
            for tag in ("", " said Idris."):
                rows = ("-" + tag.strip(),) if tag else ()
                with self.subTest(speech=speech, tag=tag):
                    self.assert_saved(f"{lead}‘{speech}’{tag}", ("+‘Look, a sail!’", "-said Mara.", f"+‘{speech}’", *rows),
                                      ("+Look, a sail!", "-said Mara.", "+" + speech, *rows))

        # Also where a neighbour chunk holds the other half of a speech, or of this one.
        self.assert_saved("the house,” said Idris.\n\n‘He wept and said, “Go.”’ He left.",
                          ("+the house,", "-said Idris.", "+‘He wept and said, “Go.”’", "-He left."),
                          ("+the house,", "-said Idris.", "+He wept and said, “Go.”", "-He left."), before="“Then he left")
        self.assert_saved("‘“Go,” he said, and wept.’ He left.\n\n“Then he left",
                          ("+‘“Go,” he said, and wept.’", "-He left.", "+Then he left"),
                          ("+“Go,” he said, and wept.", "-He left.", "+Then he left"), after="the house,” said Idris.")
        self.assert_saved("‘“Look, a sail!”", ("+‘“Look, a sail!”",), ("+“Look, a sail!”",), after="‘Then it rained,’ said Idris.")

    def test_a_speech_that_can_end_later_loses_both_marks(self):
        self.assert_saved("‘It is late!’ said Idris.\n\n‘I went home’ was all. The boys’ dog ran.",
                          ("+It is late!", "-said Idris.", "+‘I went home’", "-was all. The boys’ dog ran."),
                          ("+It is late!", "-said Idris.", "+I went home", "-was all. The boys’ dog ran."))

    def test_a_doubled_opener_does_not_stay_in_the_text(self):
        result = self.repair("“It is late!” said Idris.\n\n““Look, a sail!” said Mara.",
                             ("+It is late!", "-said Idris.", "+“Look, a sail!”", "-said Mara."))
        self.assertEqual(read_rows("+It is late!", "-said Idris.", "+Look, a sail!", "-said Mara."), result["entries"])

    def test_the_run_records_the_marks_it_removes(self):
        result = self.repair("‘Look, a sail!’ said Mara. ‘It is late.’", ("+‘Look, a sail!’", "-said Mara.", "+It is late."))
        self.assertEqual([{"entry_number": 1, "code": "stripped_dialogue_delimiters"}], result["changes"])

    def test_an_older_quote_policy_reads_a_reply_as_before(self):
        chunk, rows = "‘Look, a sail!’ said Mara. ‘It is late!’", read_rows("+‘Look, a sail!’", "-said Mara.", "+‘It is late!’")
        client = get_client(rows)
        self.assertEqual([], worker.segment_chunk_adaptively(
            client, "stub", chunk, LLMGenParams(segmentation="auto", auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES)))

    def test_a_quotation_inside_a_speech_without_a_closer_keeps_its_marks(self):
        lead, end = "‘Look, a sail!’ said Mara.\n\n", "\n\n‘It is late!’ said Idris."
        rows = ("+Look, a sail!", "-said Mara.", None, "+It is late!", "-said Idris.")
        for speech in ("“Go home,” said the porter, and he wept.", "The porter wept and said, “Go home.”",
                       "The boys’ porter wept and said, “Go home.”", "“Go home,” said the boys’ porter, and he wept."):
            for kept in ("", "‘"):
                with self.subTest(speech=speech, kept=kept):
                    self.assert_saved(f"{lead}‘{speech}{end}", [row or f"+{kept}{speech}" for row in rows],
                                      [row or "+" + speech for row in rows])

    def test_a_book_saved_without_the_marks_resumes(self):
        chunks = ["‘Look, a sail!’ said Mara. ‘It is late!’", "‘Go home,’ said Idris."]
        rows = self.run_step1(chunks[0], read_rows("+‘Look, a sail!’", "-said Mara.", "+‘It is late!’"))[0]
        for counts in (None, [len(rows)]):
            with self.subTest(counts=counts):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, chunks, 1, auto_quote_roles=True, segment_controls=self.params, resolutions=["clean"],
                    quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, 1),
                    segment_chunk_counts=counts))


if __name__ == "__main__":
    unittest.main()
