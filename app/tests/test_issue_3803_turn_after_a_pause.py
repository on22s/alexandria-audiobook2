"""A ‘…’ speech that opens after a pause cut by a chunk edge is read as in a book without the pause (#3803)."""
import unittest

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_3784_long_single_quotes import read_rows

STORY = "‘She said, “Stay here.” “Put the boys’ lamp down.”"
FEAST = "‘The witches’ feast was over."
END = "‘Then the door shut.’ He looked up."
CUTS = (("«…", "—»"), ("“…", "—”"), ("„…", "—“"), ("「…", "—」"), ("‘…", "—’"))


class TurnAfterAPauseTests(unittest.TestCase):
    params = LLMGenParams(segmentation="auto")

    def is_accepted(self, chunks, number, *rows):
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[number]
        return worker.validate_segment_for_params(chunks[number], read_rows(*rows), self.params, analysis)["passed"]

    def test_a_story_that_opens_after_the_pause_is_no_narration(self):
        for first, second in (("", ""), *CUTS):
            for lead in ("Mara left. ", "Mara left.\n\n"):
                chunks = ["He stopped. " + first, f"{second} {lead}{STORY}".strip(), FEAST, FEAST, END]
                for number in (2, 3):
                    with self.subTest(pause=first + second, lead=lead, number=number):
                        self.assertTrue(self.is_accepted(chunks, number, "+" + FEAST))
                        self.assertFalse(self.is_accepted(chunks, number, "-" + FEAST))

    def test_a_speech_that_opens_later_is_not_the_one_that_runs_in(self):
        # The dropped letter leaves a turn open in the reading of the pause's chunk. The search knows that it ended there.
        story = "‘He says, “Tom stole it.” I said, “I knew him sin’ he came.” That was it.’"
        chunk = "Mara opened the gate. ‘Good morning,’ she said."
        for first, second in (("", ""), *CUTS):
            for lead in ("", "Mara left. ", "Mara left.\n\n"):
                chunks = ["He stopped. " + first, f"{second} {lead}{story}".strip(), chunk]
                with self.subTest(pause=first + second, lead=lead):
                    self.assertTrue(self.is_accepted(
                        chunks, 2, "-Mara opened the gate.", "+Good morning,", "-she said."))

    def test_a_speech_after_the_pause_is_not_the_one_that_the_reading_left_open(self):
        # The missing ” leaves a turn open in the reading, and the cut pause carries it into its second half.
        chunks = ["‘He says, “Tom stole it. I knew him sin’ he came.’ He stopped. ‘…",
                  "—’ Mara opened the gate. ‘Good morning,’ she said."]
        self.assertEqual(1, list(pq.iter_chunk_quote_analyses(chunks))[1]["initial_depth"])
        self.assertTrue(self.is_accepted(chunks, 1, "+—’", "-Mara opened the gate.", "+Good morning,", "-she said."))

    def test_the_search_goes_on_for_the_speech_that_the_pause_leads_into(self):
        text = "by the guards’ gate and the boys’ room. Idris nodded."
        for before in (["‘Come in «…", "—» and wait"], ["«…", "—» ‘Come in and wait"], ["«…", "—» Then ‘Stay quiet.\n\n‘Meet me"]):
            chunks = [*before, text, "The gulls cried."]
            for rows in (("+by the guards’", "-gate and the boys’ room. Idris nodded."),
                         ("+by the guards’ gate and the boys’", "-room. Idris nodded."),
                         ("+by the guards’ gate and the boys’ room.", "-Idris nodded.")):
                with self.subTest(before=before, rows=rows):
                    self.assertTrue(self.is_accepted(chunks, 2, *rows))

    def test_a_book_that_stopped_before_this_change_resumes(self):
        # Main accepted the story as narration, so a saved book can hold it. A new reply can't.
        chunks = ["He stopped. «…", "—» Mara left. " + STORY, FEAST, END]
        opening = [read_rows("-He stopped.", "+«…"), read_rows("+—»", "-Mara left.", "+She said, Stay here. Put the boys’ lamp down.")]
        for mark in "+-":
            batches = [*opening, read_rows(mark + FEAST)]
            for counts in (None, list(map(len, batches))):
                with self.subTest(mark=mark, counts=counts):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        sum(batches, []), chunks, 3, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, 3),
                        resolutions=["clean"] * 3, segment_chunk_counts=counts))
        # The cuts of a saved book come from the earlier reading, so it keeps the earlier search.
        earlier = list(pq.iter_chunk_quote_analyses(chunks, earlier_reading=True))
        self.assertEqual([False, True, False, True], [pq.is_turn_after_pause(analysis) for analysis in earlier])
        self.assertEqual([False, True, False, False],
                         [pq.is_turn_after_pause(analysis) for analysis in pq.iter_chunk_quote_analyses(chunks)])

    def test_a_double_quoted_speech_after_the_pause_ends_the_search(self):
        chunks = ["He stopped. «…", "—» “Go home", "now.” Mara left. " + STORY, FEAST, END]
        self.assertTrue(self.is_accepted(chunks, 3, "+" + FEAST))
        self.assertFalse(self.is_accepted(chunks, 3, "-" + FEAST))

    def test_replies_after_the_pause(self):
        lamp = "‘She said, “Stay here.” “Put the boys’ lamp down.”"
        tom = "‘He says, “Tom stole it. I knew him sin’ he came.’ He stopped. ‘…"
        for chunks, rows in (
                ([lamp, tom, "—’ and ran.\n\n‘Go home,’ he said. Mara left."], ("+—’ and ran.", "+Go home,’ he said. Mara left.")),
                (["He stopped. “…", f"—” {lamp}", "‘And so it was.’"], ("-‘And so it was.",)),
                (["«…", f"—»\n\n{lamp}\n\nand wait’ he said.", END], ("+" + END[1:],))):
            with self.subTest(chunk=chunks[2]):
                self.assertTrue(self.is_accepted(chunks, 2, *rows))
        # A saved book is read as before, and there this reply was refused.
        chunks = ["«…", f"—»\n\n{lamp}\n\n‘Go home,’ he said.", "he said. ‘Run,’ she said."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, earlier_reading=True))[2]
        self.assertFalse(worker.validate_segment_for_params(
            chunks[2], read_rows("-he said.", "+Run,’ she said."), self.params, analysis)["passed"])


if __name__ == "__main__":
    unittest.main()
