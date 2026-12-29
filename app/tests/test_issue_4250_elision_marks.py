"""#4250: `‘em`, as automatic quotes leave it, is a word with an apostrophe and opens no quotation.

Its mark took part in the search for the end of a British speech. Right rows were then refused, or the quoted name in
`The ‘Swallow’ was an old boat.` was split off as speech, paragraphs away from the elision. The text is invented.
"""
import contextlib
import io
import re
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_quote_region_match as match
import three_pass_generate as worker
from generate_script import LLMGenParams
from roxy_quote_region_match import _iter_term_paragraphs, _quote_region_findings
from roxy_single_quote_spans import _get_marks_without_elisions, _get_single_turns, get_copy_apostrophes
from tests import hypothesis_profile  # noqa: F401 - register the shared profile
from tests.refactor_patch_helpers import patch_family
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_property_british_replies import SWALLOW, TOLD, get_continued, get_rows, run_step1, straighten
from tests.three_pass_family import THREE_PASS_FAMILY

ELISIONS = ("‘em", "‘tis", "‘twas", "‘cause", "‘til", "‘round", "‘bout", "‘90s", "rock ‘n’ roll")


def get_analysis(chunk):
    return next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))


class ElisionInBritishSpeechTests(unittest.TestCase):
    def assert_saved_whole(self, cases, spell=str):
        rows = [(role, spell(text)) for role, text in get_rows(cases)]
        self.assertEqual(rows, run_step1(cases, rows, spell, str))
        return get_analysis(spell("\n\n".join(text for text, _ in cases)))

    def test_a_quoted_name_in_narration_is_not_split_off_beside_an_elision(self):
        for elision in ELISIONS:
            speech = get_continued("Now Mara again", f"Now Mara {elision} again", "Now Mara the boys’ again")
            for name, cases in (("a tag before", [TOLD, SWALLOW, speech]), ("between two names", [SWALLOW, speech, SWALLOW])):
                for spell in (str, straighten):
                    with self.subTest(elision=elision, place=name, spell=spell.__name__):
                        self.assertTrue(self.assert_saved_whole(cases, spell).get("auto_quote_spans"))

    def test_right_rows_pass_where_an_elision_stands_behind_a_possessive(self):
        doubled = get_continued("Now Mara the boys’ again", "Now ‘em the boys’ Mara ‘em again", "Now the boys’ the boys’ again")
        for name, cases in (("read directly", [TOLD, doubled]),
                            ("read through a copy", [TOLD, TOLD, get_continued(
                                "Now Mara the boys’ again", "Now ‘em ‘em the boys’ again", "Now the boys’ the boys’ again")])):
            with self.subTest(name):
                self.assertEqual(name == "read through a copy", bool(self.assert_saved_whole(cases).get("marks")))

    def test_an_opener_that_its_closer_asks_for_stays_one(self):
        # The same words, where they do open a quotation.
        cases = {
            "a speech": [("He said ‘round the corner,’ and sat down.",
                          [("NARRATOR", "He said"), ("SPOKEN", "round the corner,"), ("NARRATOR", "and sat down.")]), TOLD],
            "a speech behind another": [TOLD, ("Then Idris called ‘till tomorrow!’ and left.", [
                ("NARRATOR", "Then Idris called"), ("SPOKEN", "till tomorrow!"), ("NARRATOR", "and left.")])],
            "a quotation in a speech": [("‘He called “till tomorrow” and gave ‘em the boys’ boat,’ said Mara.", [
                ("SPOKEN", "He called “till tomorrow” and gave ‘em the boys’ boat,"), ("NARRATOR", "said Mara.")]), TOLD, SWALLOW],
            "a reopened speech": [("‘Now Mara again.\n\n‘Cause it’s late,’ said Mara.", [
                ("SPOKEN", "Now Mara again."), ("SPOKEN", "Cause it’s late,"), ("NARRATOR", "said Mara.")])],
        }
        for name, case in cases.items():
            with self.subTest(name):
                self.assert_saved_whole(case)

    def test_wrong_rows_beside_an_elision_are_not_saved(self):
        speech = get_continued("Now Mara again", "Now Mara ‘em again", "Now Mara the boys’ again")
        cases = [TOLD, SWALLOW, speech]
        right = get_rows(cases)
        for index, (role, text) in enumerate(right):
            swapped = [*right[:index], ("NARRATOR" if role == "SPOKEN" else "SPOKEN", text), *right[index + 1:]]
            with self.subTest(text=text):
                self.assertIn(run_step1(cases, swapped), (None, right))


class ElisionMarkTests(unittest.TestCase):
    def test_the_marks_of_a_copy_that_are_apostrophes(self):
        # `[‘]` is a mark that the function names.
        for marked in (
                "“Give [‘]em all,” he said. “The boys’ boat is gone.”",
                "He gave [‘]em the boat. “The boys’ boat is gone.”",
                "“He said ‘till then’ and left,” he said.",
                "“He said ‘go home’ and gave [‘]em all,” he said.",
                "“The ‘Swallow’ took [‘]em home.”",
                "The ‘Swallow’ took it home.",
                "“We like rock [‘]n’ roll,” he said.",
                "“[‘]Tis late,” he said. ‘Go home’ was on the wall.",
                "“He said 'go home' and left,” he said.",
                "He was late [‘]cause “the boys’ boat” sank.",
                "[‘]Cause it rained, he sat down.",
                "“He left [‘]cause it isn’t ours,” he said.",
                "“He said ‘till then’",
                "“He called ‘Mara and left,” he said.",
                "“Don’t give [‘]em the boat, it isn’t ours,” he said."):
            copy, places = "", []
            for part in re.split(r"(\[‘\])", marked):
                if part == "[‘]":
                    places.append(len(copy))
                    part = "‘"
                copy += part
            with self.subTest(copy):
                self.assertEqual(places, sorted(get_copy_apostrophes(copy)))

    def test_the_marks_that_the_search_for_a_closer_leaves_out(self):
        for name, kinds, stops, left in (
                ("every closer has its opener", "open word close", [], "open close"),
                ("no closer at all", "open word", [], "open"),
                ("a closer is left over", "word close", [], "word close"),
                ("a closer behind the pair is left over", "open word close close", [], "open word close close"),
                ("the opener stands behind the closer", "word close open", [], "word close open"),
                ("a closer in another paragraph asks for nothing here", "open word close", [15], "open close"),
                ("a leftover closer in another paragraph", "open word close close", [25], "open close close"),
                ("a reopened speech starts a new count", "word close reopen word close", [], "word close reopen close"),
                ("so does the edge of the text", "word edge word close", [], "edge close"),
                ("a closer behind the edge asks for nothing before it", "open word close edge close close", [], "open close edge close close"),
                ("letters count for nothing", "open letter word close", [], "open letter close")):
            marks = [(10 * at, kind) for at, kind in enumerate(kinds.split())]
            with self.subTest(name):
                found = _get_marks_without_elisions(marks, stops)
                self.assertEqual(left, " ".join(kind for _, kind in found))
                self.assertLessEqual(set(found), set(marks))

    def test_the_earlier_reading_of_a_saved_book_stays(self):
        text = "'the boys' 'em to.' He sat."
        self.assertEqual([(0, 9, 18, False)], _get_single_turns([text]))
        self.assertEqual([(0, 18, 18, True)], _get_single_turns([text], scanned={}))


class NarratorRowInAnUncertainChunkTests(unittest.TestCase):
    """The marks of `‘Mara … boys’` cross two speeches here, so Auto cannot verify the chunk."""

    CHUNK = "“I called ‘Mara home,” he said. “The boys’ boat is gone.”\n\nThe “Swallow” was an old boat."
    ROWS = (("SPOKEN", "I called ‘Mara home,"), ("NARRATOR", "he said."), ("SPOKEN", "The boys’ boat is gone."),
            ("NARRATOR", "The “Swallow” was an old boat."))

    def get_repaired(self, chunk, rows, **options):
        """-> ([(role, text)] behind the repair, its change codes, the codes of the gate)"""
        sent = {}
        with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=lambda *args, **kwargs: sent.update(kwargs)), \
                contextlib.redirect_stdout(io.StringIO()):
            worker.segment_chunk(None, "stub", chunk, LLMGenParams(segmentation="auto", **options),
                                 quote_analysis=get_analysis(chunk))
            repaired = sent["transform_entries"]([{"type": role, "text": text} for role, text in rows])
            report = sent["validate_entries"](repaired["entries"])
        return ([(row["type"], row["text"]) for row in repaired["entries"]],
                [change["code"] for change in repaired.get("changes", ())], [found["code"] for found in report["findings"]])

    def test_a_narrator_row_is_not_split_by_guess(self):
        analysis = get_analysis(self.CHUNK)
        self.assertEqual((True, None), (analysis.get("auto_quote_unverified"), analysis.get("auto_quote_spans")))
        merged = [("NARRATOR", "“I called ‘Mara home,” he said."), *self.ROWS[2:]]
        for name, rows in (("right rows", list(self.ROWS)), ("a speech in the row of its tag", merged)):
            with self.subTest(name):
                repaired, changes, codes = self.get_repaired(self.CHUNK, rows)
                self.assertEqual((rows, []), (repaired, changes))
        # The row with the speech in it goes back to the model.
        self.assertIn("mixed_quote_region", codes)

    def test_marks_that_are_sure_or_that_the_user_calls_speech_still_split_a_row(self):
        plain = "“I went home,” he said.\n\nThe tide came in."
        self.assertFalse(get_analysis(plain).get("auto_quote_unverified"))
        split = [("SPOKEN", "I went home,"), ("NARRATOR", "he said."), ("NARRATOR", "The tide came in.")]
        rows = [("NARRATOR", "“I went home,” he said."), split[-1]]
        self.assertEqual((split, ["split_mixed_quote_regions"], []), self.get_repaired(plain, rows))
        # Every quotation is speech in this mode, so there is nothing to guess.
        repaired, changes, codes = self.get_repaired(self.CHUNK, self.ROWS, unquoted_must_be_narrator=False)
        self.assertEqual([*self.ROWS[:3], ("NARRATOR", "The"), ("SPOKEN", "Swallow"), ("NARRATOR", "was an old boat.")], repaired)
        self.assertEqual((["split_mixed_quote_regions"], []), (changes, codes))


class TermParagraphInAnUncertainChunkTests(unittest.TestCase):
    """The gate takes a narrator row whole in a paragraph whose quotations are all terms, and in no other one."""

    UNSURE = "“I called ‘Mara home,” he said. “The boys’ boat is gone.”"  # Auto cannot verify a chunk with this paragraph.
    TERM = "The “Swallow” was an old boat."
    CARRIED = "“I went home. It was late. It was cold."

    def get_analysis(self, chunk, before=(), **options):
        analysis = list(pq.iter_chunk_quote_analyses([*before, chunk], **{"auto_quote_roles": True, **options}))[-1]
        self.assertFalse(analysis.get("auto_quote_spans"))
        return analysis

    def is_refused(self, chunk, row, role="NARRATOR", **options):
        analysis = self.get_analysis(chunk, **options)
        self.assertTrue(analysis.get("auto_quote_unverified"))
        source = analysis["marks"].copy if analysis.get("marks") else chunk
        return bool(_quote_region_findings(source, [{"type": role, "text": row}], analysis)[0])

    def run_step1(self, chunk, rows, **options):
        """-> (the saved rows, the number of requests, the labels) with a model that always answers with `rows`"""
        client, labels = get_client([{"type": role, "text": text} for role, text in rows]), []
        with contextlib.redirect_stdout(io.StringIO()):
            saved = worker.segment_chunk_adaptively(
                client, "stub", chunk, LLMGenParams(segmentation="auto"), quote_analysis=self.get_analysis(chunk, **options),
                resolution_sink=labels)
        return [(row["type"], row["text"]) for row in saved], client.chat.completions.create.call_count, labels

    def test_a_whole_run_saves_the_row_on_the_first_request_and_no_speech_in_a_narrator_row(self):
        unsure = NarratorRowInAnUncertainChunkTests.ROWS[:3]
        rows = [*unsure, ("NARRATOR", self.TERM)]
        self.assertEqual((rows, 1, ["clean"]), self.run_step1(f"{self.UNSURE}\n\n{self.TERM}", rows))
        for paragraph in ("“Go home,” he said.", "The “Swallow” was “old.", "The “Swallow” was old. “Go home,” he said."):
            with self.subTest(paragraph):
                saved, _, labels = self.run_step1(f"{self.UNSURE}\n\n{paragraph}", [*unsure, ("NARRATOR", paragraph)])
                self.assertEqual(([], ["fail"]), (saved, labels))

    def test_a_whole_run_of_a_british_chunk(self):
        rows = [("SPOKEN", "Yes,"), ("NARRATOR", "he said."), ("NARRATOR", "The word ‘stop’ was red."),
                ("NARRATOR", "He sat."), ("SPOKEN", "Go home,"), ("NARRATOR", "he said.")]
        chunk = "‘Yes,’ he said.\n\nThe word ‘stop’ was red.\n\nHe sat. “Go home, he said."
        self.assertIn("The word “stop” was red.", self.get_analysis(chunk, style="‘’")["marks"].copy)
        self.assertEqual((rows, 1, ["clean"]), self.run_step1(chunk, rows, style="‘’"))
        merged = [*rows[:3], ("NARRATOR", "He sat. “Go home, he said.")]
        self.assertEqual([], self.run_step1(chunk, merged, style="‘’")[0])

    def test_a_term_paragraph_anywhere_in_the_chunk(self):
        term, unsure = self.TERM, self.UNSURE
        for end in ("\n\n", "\r\n\r\n", "\r\r", "\u2029", "\n \t\n", "\n\n\n\n", "\r\n\r\n\r\n\r\n"):
            for name, parts in (("last", [unsure, term]), ("first", [term, unsure]), ("between", [unsure, term, unsure]),
                                ("between spaces", ["", f"  {term}\t", unsure, " "]), ("twice", [term, unsure, term])):
                with self.subTest(end=end, place=name):
                    chunk = end.join(parts)
                    self.assertFalse(self.is_refused(chunk, term))
                    self.assertEqual([term] * sum(term in part for part in parts), [
                        chunk[start:stop].strip() for start, stop in _iter_term_paragraphs(chunk, self.get_analysis(chunk))])

    def test_the_words_of_a_term_paragraph(self):
        for paragraph in ("The “Swallow”\r\nwas an old boat.", "The “Swallow” met the “Tern” at sea.", "The word “stop” was red.",
                          "The sign said “No entry”.", "The \"Swallow\" was an old boat.", "The word “stop!” was red."):
            with self.subTest(paragraph):
                self.assertFalse(self.is_refused(f"{self.UNSURE}\n\n{paragraph}", paragraph))

    def test_a_paragraph_with_speech_or_with_marks_that_do_not_pair_is_still_refused(self):
        for name, paragraph in {
                "speech and a tag": "“Go home,” he said.",
                "speech alone": "“Go home.”",
                "speech behind a verb": "He said “go home” and left.",
                "speech that Auto would guess": "She heard “go home” and left.",
                "a cry that Auto leaves undecided": "The “Go home!” was loud.",
                "a remark that Auto leaves undecided": "The “Yes, Mara” was loud.",
                "a term and a cry": "The “Swallow” met the “Go home!” at sea.",
                "a term and speech": "The “Swallow” was old. “Go home,” he said.",
                "a term and speech without a tag": "The “Swallow” was old. “Go home.”",
                "a term and single-quoted speech": "The “Swallow” was old. ‘Go home,’ he said.",
                "a term and an undecided speech in single quotes": "He took the “Swallow”. ‘Go home!’",
                "a term and a single-quoted speech without a closer": "He took the “Swallow”. ‘Go home, he said.",
                "a term and a single-quoted speech that ends at an apostrophe": "He took the “Swallow”. ‘Go home, the boys’ boat, he said.",
                "a term and speech in guillemets": "The “Swallow” was old. «Go home,» he said.",
                "a term in speech behind a dash": "—The “Swallow” is mine, he said.",
                "a term and an opener": "The “Swallow” was “old.",
                "a term and a closer": "The “Swallow” was old.”",
                "a term and a mark that can open speech": "The “Swallow” was the boys' 'boat.",
                "straight marks that do not pair": "Swallow\" \"and\" Mara went home\"."}.items():
            for place in ("{0}\n\n{1}", "{1}\n\n{0}"):
                with self.subTest(name, place=place):
                    self.assertTrue(self.is_refused(place.format(self.UNSURE, paragraph), paragraph))

    def test_a_term_in_a_speech_that_is_still_open_belongs_to_the_speaker(self):
        term, unsure = self.TERM, self.UNSURE
        closed = "It was cold,” he said."
        for name, refused, before, parts in (
                ("carried into the chunk", True, [self.CARRIED], [term, unsure]),
                ("carried behind a German opener", True, ["„I went home. It was late."], ["He called it “old” then.", term]),
                ("carried past a paragraph without marks", True, [self.CARRIED], ["It was dark.", term, unsure]),
                ("carried and closed", False, [self.CARRIED], [closed, unsure, term]),
                ("opened in the paragraph before", True, [], [unsure, "“I went home.", term]),
                ("opened, reopened and closed", False, [], [unsure, "“I went home.", f"“{closed}", term])):
            with self.subTest(name):
                self.assertEqual(refused, self.is_refused("\n\n".join(parts), term, before=before))

    def test_many_single_quoted_speeches_do_not_change_the_marks_of_the_book(self):
        # The gate gets the chunk in American marks, so a `“` without its closer still opens a speech.
        speeches = ["‘Go home,’ he said.", "‘Yes,’ said Mara. ‘No.’"] * 2
        chunk = "\n\n".join([self.UNSURE, *speeches, "‘He took the “Swallow.’", self.TERM, "‘I went home."])
        self.assertTrue(self.is_refused(chunk, self.TERM, style=""))

    def test_a_paragraph_is_read_with_one_break_behind_it(self):
        # The time to read a paragraph grows with the square of the blank lines that it ends with.
        chunk = "\n" * 50 + f"  {self.UNSURE}" + "\r\n" * 50 + self.TERM + "\n" * 50
        with mock.patch("roxy_quote_region_match.iter_chunk_quote_analyses", wraps=pq.iter_chunk_quote_analyses) as read:
            self.assertEqual([chunk[chunk.index(self.TERM):]],
                             [chunk[start:end] for start, end in _iter_term_paragraphs(chunk, self.get_analysis(chunk))])
        self.assertEqual(["\n\n", f"  {self.UNSURE}\n\n", f"{self.TERM}\n\n"], read.call_args.args[0])

    def test_only_a_narrator_row_inside_one_paragraph_is_taken(self):
        chunk = f"{self.UNSURE}\n\n{self.TERM}\n\nThe “Tern” was new.\n\nShe sat."
        for name, refused, role, row in (
                ("the paragraph", False, "NARRATOR", self.TERM), ("a part of it", False, "NARRATOR", "The “Swallow” was"),
                ("the paragraph as speech", True, "SPOKEN", self.TERM),
                ("speech and the paragraph", True, "NARRATOR", f"The boys’ boat is gone.”\n\n{self.TERM}"),
                ("two paragraphs", True, "NARRATOR", f"{self.TERM}\n\nThe “Tern” was new.")):
            with self.subTest(name):
                self.assertEqual(refused, self.is_refused(chunk, row, role))

    def test_a_row_without_words_keeps_its_check(self):
        for pause in ("“…”", "“?”", "“—”"):
            for parts in ([self.UNSURE, pause, self.TERM], [self.TERM, pause, self.UNSURE], [self.UNSURE, pause]):
                with self.subTest(pause=pause, parts=parts):
                    self.assertTrue(self.is_refused("\n\n".join(parts), pause))

    @example(row="not a dict", position=0)
    @given(row=st.one_of(st.none(), st.booleans(), st.integers(), st.text(), st.lists(st.text(), max_size=3)),
           position=st.integers(0, len(NarratorRowInAnUncertainChunkTests.ROWS)))
    def test_non_object_rows_keep_their_entry_number(self, row, position):
        chunk = NarratorRowInAnUncertainChunkTests.CHUNK
        analysis = self.get_analysis(chunk)
        self.assertTrue(analysis.get("auto_quote_unverified"))
        rows = [{"type": role, "text": text} for role, text in NarratorRowInAnUncertainChunkTests.ROWS]
        rows.insert(position, row)
        self.assertEqual(([], "ran"), _quote_region_findings(chunk, rows, analysis))
        for report in (pq.validate_segment_for_controls(chunk, rows, quote_analysis=analysis, auto_quote_roles=True),
                       pq.get_segment_chunk_quality(chunk, rows, analysis, {"auto_quote_roles": True})):
            self.assertFalse(report["passed"])
            self.assertEqual([("invalid_entry", position + 1)],
                             [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_null_and_missing_text_do_not_count_as_the_word_none(self):
        chunk = f"{self.UNSURE}\n\n“?”\n\n{self.TERM}"
        rows = [{"type": "NARRATOR", "text": None}, {"type": "NARRATOR"},
                {"type": "NARRATOR", "text": "“?”"}, {"type": "NARRATOR", "text": self.TERM}]
        # Empty text gives no quote finding either way. Observe which rows still get the delimiter check (#4492).
        with mock.patch.object(match, "_has_quote_delimiter", wraps=match._has_quote_delimiter) as check:
            report = pq.get_segment_chunk_quality(chunk, rows, self.get_analysis(chunk), {"auto_quote_roles": True})
        self.assertFalse(report["passed"])
        self.assertEqual("ran", report["quote_gate"])
        self.assertEqual([("empty_text", 1), ("missing_fields", 2), ("empty_text", 2), ("mixed_quote_region", 3)],
                         [(f["code"], f["entry_number"]) for f in report["findings"] if "entry_number" in f])
        self.assertEqual(["", "", "“?”"], [call.args[0] for call in check.call_args_list])

    def test_a_pause_that_the_edge_of_the_chunk_cuts_keeps_the_check_beside_it(self):
        # As in the live checks of #3305. A speech with words does not change the paragraph beside it.
        for refused, first, last in ((True, "“…", "?”"), (True, "“. .", ". .”"), (True, "«…", "!»"), (False, "“I went", "home.”")):
            for space in ("", " \n"):
                for slot, chunks in enumerate(([f"{self.UNSURE}\n\n{self.TERM}\n\n{first}{space}", last],
                                               [first, f"{space}{last}\n\n{self.TERM}\n\n{self.UNSURE}"])):
                    with self.subTest(chunks=chunks):
                        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[slot]
                        self.assertEqual((True, None), (analysis["auto_quote_unverified"], analysis.get("auto_quote_spans")))
                        self.assertEqual(refused, bool(_quote_region_findings(
                            chunks[slot], [{"type": "NARRATOR", "text": self.TERM}], analysis)[0]))
        # The space behind this closer is no pause.
        self.assertFalse(self.is_refused(f'{self.UNSURE}\n\nShe read "Tern" \n', 'She read "Tern"'))

    def test_what_the_gate_knows_from_elsewhere_stays(self):
        # The roles of this chunk are known, although a speech runs into it.
        chunk = f"It was cold,” he said.\n\n{self.TERM}\n\n“Go home,” she said."
        analysis = list(pq.iter_chunk_quote_analyses([self.CARRIED, chunk], auto_quote_roles=True))[-1]
        self.assertEqual((True, 3), (analysis["auto_quote_unverified"], len(analysis["auto_quote_spans"])))
        self.assertTrue(_quote_region_findings(chunk, [{"type": "NARRATOR", "text": self.TERM}], analysis)[0])
        # The words behind a remark between dashes were the model's choice before.
        chunk = f"«Go home, — he said. — It is late.»\n\n{self.UNSURE}\n\n{self.TERM}"
        for row in ("It is late.", self.TERM):
            with self.subTest(row):
                self.assertFalse(self.is_refused(chunk, row))

    def test_a_reading_without_the_policy_of_the_run_gives_no_exemption(self):
        chunk = f"{self.UNSURE}\n\n{self.TERM}"
        row = [{"type": "NARRATOR", "text": self.TERM}]
        self.assertTrue(_quote_region_findings(chunk, row)[0])
        self.assertTrue(_quote_region_findings(chunk, row, self.get_analysis(chunk, auto_quote_roles=False))[0])


if __name__ == "__main__":
    unittest.main()
