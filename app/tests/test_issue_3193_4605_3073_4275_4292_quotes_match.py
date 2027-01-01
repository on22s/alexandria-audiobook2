"""Right Step 1 replies that the quote gate refused, or splits that voiced a reporting clause, each beside wrong ones.

Synthetic text only (Rule 27). #3193: a row that joins two lines of the source. #3073: a speech whose inner mark lost its
partner. #4275: a thought in single quotes beside double-quoted speech. #4292: a name in Chinese, Japanese or Korean
letters in a Western dash turn. #4605: credits, cut speeches, the lexical question beside a dash line, and three gaps in
the tests of the gate.
"""
import re
import unittest
from unittest import mock

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_quote_region_match
import roxy_system_quotes
import three_pass_generate as tp
from roxy_quote_region_match import _get_narrated_term_dash_index, _get_term_mark_positions, _place_row
from routers import script
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3080_4221_4269_4471_3295_gate_rows import GateRowTests, _get_analysis, _get_params
from tests.test_nested_dash_dialogue import _rows
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from tests.test_support import assert_linear_time

AUTO, LLM, LEXICAL, QUOTES = ALL = ("auto", "llm", "lexical", "quotes")
MA = (("S", "Yes,"), ("N", "Ma said."))


def _get_resumed(chunks, batches, mode, *, system=False, resolutions=None, pass1_format="ordinary", with_counts=True):
    """-> does (the live gate, the exact resume, the counted resume, the recovery route) take these rows?"""
    params = _get_params(mode)
    params.model_system, params.pass1_format = system, pass1_format
    policy = tp.get_segment_auto_quote_policy(params)
    analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
    live = all(pq.get_segment_chunk_quality(chunk, rows, analysis, params)["passed"]
               for chunk, rows, analysis in zip(chunks, batches, analyses, strict=True))
    decisions = [label for _, label, _ in tp.get_step1_quote_decisions(chunks, params)]
    resolutions = resolutions or [label or "clean" for label in decisions]
    saved, counts = sum(batches, []), list(map(len, batches)) if with_counts else None
    options = dict(auto_quote_roles=policy, model_system=system)
    exact = pq.is_completed_prefix_matching(saved, chunks, len(chunks), **options)
    counted = pq.is_completed_prefix_matching(
        saved, chunks, len(chunks), segment_controls=params, quote_resolutions=decisions, resolutions=resolutions,
        segment_chunk_counts=counts, **options)
    records = [{"text": chunk} for chunk in chunks]
    spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
    checkpoint = dict(stage="segment", chunks_done=len(chunks), segmented=saved, resolutions=resolutions,
                      segment_chunk_counts=counts)
    try:
        script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=False)
        recovered = True
    except HTTPException:
        recovered = False
    return live, bool(exact), bool(counted), recovered


class QuotesMatchTests(GateRowTests):
    def get_split(self, chunk, mode, **around):
        """-> (the resolution of the quote rules or None, the rows of the marks) for one chunk."""
        chunks = [*around.get("before", ()), chunk, *around.get("after", ())]
        rows, label, _ = tp.get_step1_quote_decisions(chunks, _get_params(mode))[len(around.get("before", ()))]
        rows = rows or _get_analysis(chunk, _get_params(mode), **around)["regions"]
        return label, [(row["type"][0], row["text"]) for row in rows]

    def check_saves(self, chunks, batches, modes=ALL, resolutions=None, want=(True, None, True, True), systems=(False, True), **options):
        """The live gate, both resume checks and the recovery route give the verdicts `want`, also with System rows on.

        A model reply need not have the exact words of the marks' split, so the exact check has None there.
        """
        for mode in modes:
            for system in systems:
                with self.subTest(chunks=chunks, mode=mode, system=system, batches=batches):
                    found = _get_resumed(chunks, [_rows(*rows) for rows in batches], mode, system=system, resolutions=resolutions, **options)
                    self.assertEqual(want, tuple(None if value is None else took for value, took in zip(want, found, strict=True)))


class WrappedTermTests(QuotesMatchTests):
    """The source wraps a line inside a term, and the row joins it (#3193)."""

    SOURCE = "‘I said “go\nhome” before dawn.’ Ma left."

    def test_a_row_can_join_the_lines_that_the_source_wraps(self):
        end = ("S", "before dawn."), ("N", "Ma left.")
        for source in (self.SOURCE, self.SOURCE.replace("\n", "\r\n"), self.SOURCE.replace("\n", " \n  "), self.SOURCE.replace("\n", "  ")):
            self.check(source, modes=ALL, right=[
                (("S", "I said"), ("S", "“go home”"), *end),
                (("S", "I said"), ("S", "“go\nhome”"), *end),
                (("S", "I said “go home” before dawn."), end[1]),
                (("S", "I said “go   home” before dawn."), end[1]),
                (("S", "I said"), ("S", "“go home” before dawn."), end[1])])
            self.check(source, modes=ALL, wrong=[
                (("S", "“go home”"), ("S", "I said"), *end),                      # another order
                (("N", "I said “go home” before dawn."), end[1]),
                (("S", "I said “go home” before dawn. Ma left."),)])
            self.check(source, modes=(AUTO, LEXICAL), wrong=[(("S", "I said “go home” before dawn.’"), end[1])])  # the closer of the speech

    def test_the_run_and_the_resume_take_the_reply(self):
        rows = (("S", "I said"), ("S", "“go home”"), ("S", "before dawn."), ("N", "Ma left."))
        self.check_run(self.SOURCE, rows, AUTO)
        # The run without Auto takes the marks around a whole row away first, so the term stays in its sentence here.
        self.check_run(self.SOURCE, (("S", "I said “go home” before dawn."), rows[-1]), LLM,
                       wrong=(("N", "I said “go home” before dawn."), rows[-1]))
        self.check_saves([self.SOURCE, "“Yes,” Ma said."], [rows, MA], modes=(AUTO, LLM, LEXICAL))

    @given(st.lists(st.sampled_from((" ", "\n", "\r\n", "  ", " \n ", "\t")), min_size=8, max_size=8), st.sampled_from(ALL),
           st.integers(0, 3))
    @example([" ", " ", "\n", " ", " ", " ", " ", " "], AUTO, 0)
    @example([" ", " ", "\n", " ", " ", " ", " ", " "], LLM, 1)
    def test_the_line_ends_of_the_source_never_change_a_verdict(self, spaces, mode, cut):
        words = "‘I said “go home” before dawn.’ Ma left.".split(" ")
        source = "".join(word + space for word, space in zip(words, [*spaces, ""], strict=False)).strip()
        said = ("I said “go home” before dawn.",), ("I said", "“go home” before dawn."), ("I said", "“go home”", "before dawn."), (
            "I said “go home”", "before dawn.")
        rows = *(("S", text) for text in said[cut]), ("N", "Ma left.")
        self.assertTrue(self.passes(source, rows, mode))
        for other in ((("N", rows[0][1]), *rows[1:]), (("S", f"{rows[0][1]}’"), *rows[1:]), (*rows[:-1], ("S", "Ma left."))):
            self.assertEqual(self.passes(" ".join(words), other, mode), self.passes(source, other, mode), other)

    def test_a_second_copy_of_the_term_changes_nothing(self):
        wrapped, said = "‘I said “go\nhome” before dawn.’ Ma wrote “go home” there.", ("S", "I said “go home” before dawn.")
        verdicts = set()
        for end in ((("N", "Ma wrote “go home” there."),), *(
                (("N", "Ma wrote"), (kind, term), ("N", "there.")) for kind in "SN" for term in ("go home", "“go home”"))):
            for mode in ALL:
                verdict = self.passes(wrapped, (said, *end), mode)
                with self.subTest(end=end, mode=mode):
                    self.assertEqual(self.passes(wrapped.replace("\n", " "), (said, *end), mode), verdict)
                verdicts.add(verdict)
        self.assertEqual({True, False}, verdicts)

    def test_a_row_stands_at_its_first_copy(self):
        source = "He said go\nhome. Then he said go home. Go."
        self.assertEqual((8, 16), _place_row(source, "go home."))
        self.assertEqual((8, 16), _place_row(source, "“go home.”"))
        self.assertEqual((30, 38), _place_row(source, "go home.", 9))
        self.assertEqual((39, 42), _place_row(source, "Go."))
        self.assertIsNone(_place_row(source, ""))
        self.assertEqual((0, 8), _place_row("a+b (c)d", "a+b (c)d"))

    def test_the_time_grows_with_the_text(self):
        assert_linear_time(self, lambda source: _place_row(source, "go home."), lambda count: "go away. " * count + "go\nhome.", 2000)


class DamagedInnerMarkTests(QuotesMatchTests):
    """An inner mark lost its partner and takes the closer of the speech, so the split voiced the clause behind it (#3073)."""

    WIDE = "“It is 6” wide Ma said."
    WIDE_ROWS = (("S", "It is 6” wide"), ("N", "Ma said."))
    WIDE_OLD = (("S", "It is 6"), ("N", "wide Ma said."))  # the split that a `quotes` run saved before
    ALONE = "“We read «Home again,” Jem called."
    CALLED = f"{ALONE} “Yes,” Ma said."
    CALLED_ROWS = (("S", "We read «Home again,"), ("N", "Jem called."), *MA)
    WOJNA = "„Then “Big Wojna “Home“, sagte Ma."
    WOJNA_ROWS = (("S", "Then “Big Wojna “Home"), ("N", "sagte Ma."))
    CASES = (
        (WIDE, WIDE_ROWS, [WIDE_OLD, (("S", "It is 6” wide Ma said."),), (("N", "It is 6” wide"), ("N", "Ma said."))]),
        ("«It is 6” wide! – Jo said.", (("S", "It is 6” wide!"), ("N", "– Jo said.")), [
            (("S", "It is 6"), ("N", "wide! – Jo said.")), (("S", "It is 6” wide! – Jo said."),)]),
        (CALLED, CALLED_ROWS, [
            (("S", "We read Home again, Jem called. Yes,"), ("N", "Ma said.")),
            (("S", "We read «Home again,"), ("N", "Jem called."), ("N", "Yes,"), ("N", "Ma said.")),
            (("S", "We read «Home again,"), ("N", "Jem called."), ("S", "Yes, Ma said."))]),
        ("«We read “Home again, it is 6” wide,» Jem called. “Yes,” Ma said.",
         (("S", "We read “Home again, it is 6” wide,"), ("N", "Jem called."), *MA), [
             (("S", "We read Home again, it is 6” wide, Jem called. Yes,"), ("N", "Ma said."))]),
        ("«We read “Home again, and “Old Days” too,» Jem called. “Yes,” Ma said.",
         (("S", "We read “Home again, and “Old Days” too,"), ("N", "Jem called."), *MA), [
             (("S", "We read Home again, and Old Days too, Jem called. Yes,"), ("N", "Ma said."))]),
        ("“We read «Home again,” Jem called. «Yes,» Ma said.",
         (("S", "We read «Home again,"), ("N", "Jem called."), *MA), [
             (("S", "We read «Home again, Jem called. Yes, Ma said."),)]),
        (WOJNA, WOJNA_ROWS, [
            (("S", "Then"), ("N", "Big Wojna"), ("S", "Home, sagte Ma.")), (("S", "Then “Big Wojna “Home“, sagte Ma."),)]))

    def test_the_clause_behind_a_damaged_speech_is_narration(self):
        for chunk, right, wrong in self.CASES:
            self.check(chunk, modes=ALL, right=[right], wrong=wrong)
            # Every sign keeps its place also in another paragraph of the chunk.
            self.check(f"Idris left.\n\n{chunk}", modes=ALL, right=[(("N", "Idris left."), *right)])

    def test_a_quotes_run_splits_at_the_clause(self):
        for chunk, right, _ in self.CASES:
            with self.subTest(chunk=chunk):
                label, rows = self.get_split(chunk, QUOTES)
                self.assertEqual("quote_forced", label)  # as before, nobody vouches for this split
                self.assertEqual(list(right), [(kind, text.removeprefix(", ")) for kind, text in rows])

    def test_a_chunk_edge_beside_a_damaged_speech(self):
        """Speech and narration around it can be cut, and the damaged speech can go on from the paragraph before."""
        rain, cut, end = "It rained all day.", "“We should go", "to the mill.” Idris left."
        for speech, rows in ((self.WIDE, self.WIDE_ROWS), (self.ALONE, self.CALLED_ROWS[:2])):
            for chunk, before, after, lead, tail in (
                    (speech, [], [rain], (), ()),
                    (speech, [speech], [], (), ()),
                    (f"{speech}\n\n{cut}", [], [end], (), (("S", "We should go"),)),
                    (f"{speech}\n\n{cut}", [], [], (), (("S", "We should go"),)),
                    (f"there.” Idris left.\n\n{speech}", ["“We go"], [], (("S", "there."), ("N", "Idris left.")), ()),
                    (speech, ["“We went home."], [rain], (), ()),
                    (f"“We went home.\n\n{speech}", [], [rain], (("S", "We went home."),), ())):
                self.check(chunk, modes=ALL, before=before, after=after, right=[(*lead, *rows, *tail)], wrong=[
                    (*lead, ("S", f"{rows[0][1]} {rows[1][1]}"), *tail)])
            for mode in ALL:  # The next chunk does not begin inside that speech.
                self.assertEqual(0, _get_analysis(rain, _get_params(mode), before=[speech])["initial_depth"])

    def test_a_dash_line_beside_a_damaged_speech(self):
        chunk, line = f"{self.ALONE}\n\n— Go home, Jem.", "— Go home, Jem."
        self.check(chunk, modes=ALL, right=[(self.CALLED_ROWS[0], ("N", f"Jem called.\n\n{line}"))], wrong=[
            (("S", "We read «Home again, Jem called."), ("N", line)), (("S", "We read Home again, Jem called."), ("N", line))])

    def test_skip_can_read_a_damaged_speech_behind_a_cut_one(self):
        """Skip and the fallback of the worker take the rows of the marks. In Auto they looked for roles that such a chunk has not."""
        for speech, rows in ((self.ALONE, self.CALLED_ROWS[:2]), (self.WIDE, self.WIDE_ROWS)):
            chunk = f"there.” Idris left.\n\n{speech}"
            for mode in ALL:
                analysis = _get_analysis(chunk, _get_params(mode), before=["“We go"])
                with self.subTest(speech=speech, mode=mode):
                    self.assertEqual([("S", "there."), ("N", "Idris left."), *rows],
                                     [(row["type"][0], row["text"]) for row in tp.get_settled_marks_regions(chunk, analysis)])
                    self.assertTrue(tp.is_marks_split_unvouched(analysis))  # so neither of them saves the rows

    def test_a_quotes_run_splits_beside_a_speech_that_never_closes(self):
        old = ("S", "We read Home again, Jem called.")
        for middle, open_rows in (("It rained.\n\n“We should go", (("N", "It rained."), ("S", "We should go"))),
                                  ("‘We must go.’\n\n“We should go", (("N", "‘We must go.’"), ("S", "We should go"))),
                                  ("The “old", (("N", "The"), ("S", "old")))):
            chunk, (kind, words), rest = f"{self.ALONE}\n\n{middle}", open_rows[0], open_rows[1:]
            rows = self.CALLED_ROWS[0], (kind, f"Jem called.\n\n{words}"), *rest
            with self.subTest(chunk=chunk):
                self.assertEqual(("quote_forced", list(rows)), self.get_split(chunk, QUOTES))
            for saved in (rows, (old, *open_rows)):  # also the split of a run before
                self.check_saves([chunk], [saved], modes=(QUOTES,), resolutions=["quote_forced"], want=(saved == rows, None, True, True))

    def test_the_model_still_splits_the_chunk(self):
        for chunk, right, _ in self.CASES:
            for mode in (AUTO, LLM, LEXICAL):
                self.assertIsNone(self.get_split(chunk, mode)[0], chunk)
            for mode in (AUTO, LLM):  # Resume also takes a wrong reply that Auto took before.
                self.check_run(chunk, right, mode)

    def test_rows_that_were_saved_with_the_old_split_still_resume(self):
        wide, yes = (self.WIDE, self.WIDE_OLD, "quote_forced"), ("“Yes,” Ma said.", MA, "quote_presegmented")
        for saved in ([wide], [wide, yes], [yes, wide]):
            chunks, batches, labels = map(list, zip(*saved, strict=True))
            self.check_saves(chunks, batches, modes=(QUOTES,), resolutions=labels, want=(False, True, True, True))
            # An Auto run saved the same rows as a reply of the model.
            labels = [label.replace("quote_forced", "clean") for label in labels]
            self.check_saves(chunks, batches, modes=(AUTO,), resolutions=labels, want=(False, None, True, True), systems=(False,))
            self.check_saves(chunks, batches, modes=(AUTO,), resolutions=["clean"] * len(labels), want=(False, None, True, True),
                             systems=(True,))
        self.check_saves([self.WIDE, "“Yes,” Ma said."], [self.WIDE_ROWS, MA], modes=(QUOTES,), want=(True,) * 4)
        # Rows that no version saved are refused as before.
        self.check_saves([self.WIDE], [(("N", "It is 6” wide"), ("S", "Ma said."))], modes=(LLM, QUOTES),
                         want=(False, None, False, False))

    def test_the_reply_ends_a_speech_that_lost_its_only_closer(self):
        chunk = "„Go home he said.\n\n„Yes!” Ma said."
        yes = ("S", "Yes!"), ("N", "Ma said.")
        self.check(chunk, modes=ALL, right=[
            (("S", "Go home"), ("N", "he said."), *yes),
            (("S", "Go home he said."), *yes)])  # The next paragraph can go on with this speech.
        # Auto leaves the roles of marks in doubt to the reply, and lexical asks what Auto asks.
        self.check(chunk, modes=(LLM, QUOTES), wrong=[
            (("S", "Go"), ("N", "home he said."), *yes),        # The clause begins behind a word of the speech.
            (("N", "Go home"), ("N", "he said."), *yes),
            (("S", "Go home"), ("N", "he said."), ("N", "Yes!"), ("N", "Ma said.")),
            (("S", "Go home he said. Yes!"), ("N", "Ma said."))])
        self.check("„Go home he said.\n\n„„Home“!” Ma said.", modes=ALL, right=[
            (("S", "Go home"), ("N", "he said."), ("S", "Home!"), ("N", "Ma said."))], wrong=[
            (("S", "Go home he said. Home!"), ("N", "Ma said."))])
        self.check("„We went home.\n\n„Then we slept,” he said.", modes=ALL, wrong=[
            (("S", "We went"), ("N", "home."), ("S", "Then we slept,"), ("N", "he said."))])  # no clause
        courting = "«An’ ‘courtin’! Jem called."
        self.check(courting, modes=ALL, right=[(("S", "An’ ‘courtin’!"), ("N", "Jem called."))])
        self.check(courting, modes=(LLM, QUOTES), wrong=[(("N", "An’ ‘courtin’!"), ("N", "Jem called."))])

    def test_a_closer_changes_no_word_before_its_paragraph(self):
        chunk = "“Then we slept,” Idris said.\n\n„Go home he said."
        self.check(chunk, modes=ALL, before=["„We went home."], wrong=[
            (("S", "Then we slept,"), ("S", "Idris said."), ("S", "Go home"), ("N", "he said."))])

    def test_a_mark_that_opens_no_speech_proves_no_end(self):
        for chunk in ("„Come in «now?!» and wait!“ Idris said.", "?!» and wait!“ Idris said."):
            words, clause = chunk.rsplit(" Idris", 1)
            wrong = words.lstrip("„").replace("“", "")
            for mode in ALL:
                base = self.passes(chunk, (("S", wrong), ("N", f"Idris{clause}")), mode)
                with self.subTest(chunk=chunk, mode=mode):
                    self.assertEqual(chunk[0] == "„", base)

    def test_a_save_that_voices_the_clause_is_refused(self):
        """These rows have the exact words, so the resume has to compare their roles. Beside a settled chunk Lexical does too."""
        yes = "“Yes,” Ma said."
        for chunks, modes in (([self.WIDE], (AUTO, LLM)), ([self.WIDE, yes], (AUTO, LLM, LEXICAL))):
            for rows in ((("S", "It is 6” wide"), ("S", "Ma said.")), (("S", "It is 6 wide"), ("S", "Ma said.")),
                         (("S", "It is 6” wide Ma said."),)):
                self.check_saves(chunks, [rows, MA][:len(chunks)], modes=modes, want=(False, None, False, False))
            self.check_saves(chunks, [self.WIDE_ROWS, MA][:len(chunks)], modes=modes)

    def test_an_earlier_refusal_of_a_voiced_clause_still_holds(self):
        for chunk, rows, mode in (
                (self.WOJNA, (("S", "Then Big Wojna Home, sagte Ma."),), AUTO),
                (self.WIDE, (("S", "It is 6” wide"), ("S", "Ma said.")), LEXICAL)):
            self.check_saves([chunk], [rows], modes=(mode,), want=(False, None, False, False))

    def test_an_earlier_auto_save_that_narrates_the_whole_measurement_still_resumes(self):
        self.check_saves([self.WIDE], [(("N", self.WIDE[1:]),)], modes=(AUTO,), systems=(False,),
                         want=(False, None, True, True))

    def test_a_speech_with_all_its_marks_keeps_its_split(self):
        for chunk, rows in (
                ("“We left at 6” she said.", (("S", "We left at 6"), ("N", "she said."))),
                ("“The board is 6” wide,” Ma said.", (("S", "The board is 6” wide,"), ("N", "Ma said."))),
                ("«We read “Home again,” today,» Jem called.", (("S", "We read Home again, today,"), ("N", "Jem called."))),
                ("“I never forgot what he said.\n\n“It was cold,” Ma said.",
                 (("S", "I never forgot what he said."), ("S", "It was cold,"), ("N", "Ma said.")))):
            self.check(chunk, modes=ALL, right=[rows])
        # `home he said` holds a word of the speech, and `wide` alone is no reporting clause.
        for chunk in ("“It is 6” wide.", "“It is 6” wide and Ma left.", "“It is 6” home Ma said."):
            with self.subTest(chunk=chunk):
                self.assertNotIn("reads_settled_marks", _get_analysis(chunk, _get_params(LLM)))

    def test_the_ends_of_the_speeches(self):
        def read(text):
            return roxy_system_quotes._get_damaged_speeches(text, 0, len(text))

        self.assertEqual([(0, 0, 14, len(self.WIDE), [8], 8)], read(self.WIDE))
        self.assertEqual([(0, 0, 21, 35, [9], None)], read(self.CALLED))  # The next speech opens at 35.
        self.assertEqual([], read("“Yes,” Ma said. “It is 6” wide,” Ann said."))
        self.assertEqual([], read("He left."))
        for text in ("“It is 6” home Ma said.",      # no unit
                     "“It is 6” wide and dark.",     # no clause
                     "“Go home Ma said.",            # no inch mark
                     "«We read “Home again,» today.",
                     "Yes,” Ma said.",               # no opener
                     "“Yes,” ” Ma said."):           # two closers
            with self.subTest(text=text):
                self.assertIsNone(read(text))

    @given(st.integers(1, 99), st.sampled_from(("wide", "long", "deep")), st.sampled_from(("", ",", "!", "?")),
           st.sampled_from(("Ma said.", "she said.", "he asked quietly.")), st.sampled_from(ALL))
    @example(6, "wide", "", "Ma said.", QUOTES)
    @example(6, "wide", "", "Ma said.", AUTO)
    def test_a_measurement_never_ends_a_speech_before_its_unit(self, size, unit, stop, clause, mode):
        speech = f"It is {size}” {unit}{stop}"
        self.assertTrue(self.passes(f"“{speech} {clause}", (("S", speech), ("N", clause)), mode))
        self.assertFalse(self.passes(f"“{speech} {clause}", (("S", f"It is {size}"), ("N", f"{unit}{stop} {clause}")), mode))

    def test_the_time_grows_with_the_text(self):
        assert_linear_time(
            self, lambda text: roxy_system_quotes._get_damaged_speeches(text, 0, len(text)),
            lambda count: "«We read “Home again,» Jem called. " * count, 200)

    def test_the_time_to_judge_a_reply_grows_with_the_text(self):
        """The reply can end each speech that lost its closer, and it can voice each thought (#4275)."""
        thought = "“Go now.” She thought, ‘I am doomed!’", (("S", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))
        for speech, rows in (("„Go home he said.", (("S", "Go home"), ("N", "he said."))), (self.ALONE, self.CALLED_ROWS[:2]), thought):
            params = _get_params(LLM)
            with self.subTest(speech=speech):
                assert_linear_time(
                    self, lambda case, params=params: self.assertTrue(pq.get_segment_chunk_quality(*case, params)["passed"]),
                    lambda count, speech=speech, rows=rows, params=params: (
                        chunk := "\n\n".join([speech] * count), _rows(*rows * count), _get_analysis(chunk, params)), 50)


class SingleQuotedThoughtTests(QuotesMatchTests):
    """Double marks elsewhere in the chunk made a single-quoted thought narration outside Auto (#4275)."""

    CASES = (
        ("“Go now.” She thought, ‘I am doomed!’", (("S", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))),
        ("‘Am I late?’ he wondered. “Yes,” Ma said.", (("S", "Am I late?"), ("N", "he wondered."), *MA)),
        ('The board was 6" long. ‘Go home!’', (("N", 'The board was 6" long.'), ("S", "Go home!"))),
        ("The board was 6” by 8” long. ‘Go home!’ She ran.",
         (("N", "The board was 6” by 8” long."), ("S", "Go home!"), ("N", "She ran."))),
        ("«Go now.» She thought, ‘I am doomed!’", (("S", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))),
        ("„Go now.“ She thought, ‘I am doomed!’", (("S", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))),
        ("\"Go now.\" She thought, 'I am doomed!'", (("S", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))),
        ("“Go now.” She thought, ‘I don’t know the boys’ names.’ He left.",
         (("S", "Go now."), ("N", "She thought,"), ("S", "I don’t know the boys’ names."), ("N", "He left."))))

    def test_a_reply_can_voice_a_thought(self):
        for chunk, rows in self.CASES:
            self.check(chunk, modes=ALL, right=[rows])

    def test_the_words_around_a_thought_stay_narration(self):
        for chunk, rows in self.CASES:
            at = next(at for at, (kind, _) in enumerate(rows) if kind == "N")
            self.check(chunk, modes=ALL, wrong=[
                (*rows[:at], ("S", rows[at][1]), *rows[at + 1:]),
                *[(*rows[:at], (first, f"{rows[at][1]} {rows[at + 1][1]}"), *rows[at + 2:]) for first in "S" if len(rows) > at + 1]])
        self.check(self.CASES[0][0], modes=ALL, wrong=[
            (("S", "Go now."), ("N", "She thought,"), ("S", "I am"), ("N", "doomed!"))])  # half of a thought
        self.check(self.CASES[0][0], modes=(LLM, QUOTES), wrong=[  # Auto lets a reply narrate an utterance that no verb reports.
            (("N", "Go now."), ("N", "She thought,"), ("S", "I am doomed!"))])

    def test_a_thought_beside_a_speech_that_is_cut_or_damaged(self):
        thought, rows = "He thought, ‘This is bad.’", (("N", "He thought,"), ("S", "This is bad."))
        damaged = ((DamagedInnerMarkTests.ALONE, DamagedInnerMarkTests.CALLED_ROWS[:2]),
                   (DamagedInnerMarkTests.WIDE, DamagedInnerMarkTests.WIDE_ROWS),
                   ("„Go home he said.", (("S", "Go home"), ("N", "he said."))))
        for chunk, around, right in (
                (f"{thought}\n\n“We should go", dict(after=["to the mill.” Idris left."]), (*rows, ("S", "We should go"))),
                (f"there.” Idris left.\n\n{thought}", dict(before=["“We go"]), (("S", "there."), ("N", "Idris left."), *rows)),
                *((f"{speech}\n\n{thought}", {}, (*said, *rows)) for speech, said in damaged),
                *((f"{thought}\n\n{speech}", dict(after=["It rained."]), (*rows, *said)) for speech, said in damaged)):
            at = right.index(rows[0])
            # Auto by itself still refuses it before a speech that the chunk edge cuts. The issue is about the other modes.
            self.check(chunk, modes=ALL if right[-1] != ("S", "We should go") else (LLM, LEXICAL, QUOTES), **around, right=[right])
            self.check(chunk, modes=(LLM, QUOTES), **around, wrong=[(*right[:at], ("S", rows[0][1]), *right[at + 1:])])
        self.check(f"“She said, ‘Go.’” {thought}", modes=ALL, right=[(("S", "She said, ‘Go.’"), *rows)])

    def test_a_thought_gives_no_role_to_a_dash_turn(self):
        self.check("— Come in —said Ann.\n\nHe thought, ‘This is bad.’", modes=(LLM, LEXICAL, QUOTES), wrong=[
            (("N", "Come in"), ("N", "said Ann."), ("N", "He thought,"), ("S", "This is bad."))])

    def test_a_term_or_a_title_in_single_quotes_stays_narration(self):
        for sentence, term in (("The ‘hero’ had left.", "hero"), ("She read ‘The Lost Road’ twice.", "The Lost Road"),
                               ("They called it ‘the long way’ then.", "the long way")):
            lead, tail = re.split(f" ‘{term}’ ", sentence)
            go, chunk = ("S", "Go,"), f"“Go,” Ma said. {sentence}"
            self.check(chunk, modes=ALL, right=[(go, ("N", f"Ma said. {sentence}"))])
            self.check(chunk, modes=(LLM, LEXICAL, QUOTES), wrong=[(go, ("N", f"Ma said. {lead}"), ("S", term), ("N", tail))])

    def test_a_lexical_run_asks_about_the_thought(self):
        for chunk, _ in self.CASES[:2]:
            label, _ = self.get_split(chunk, LEXICAL)
            self.assertIsNone(label, chunk)
        for chunk in ("“Go,” Ma said. The ‘hero’ had left.", "“Go,” Ma said. She read ‘The Lost Road’ twice."):
            self.assertEqual("quote_presegmented", self.get_split(chunk, LEXICAL)[0], chunk)

    def test_the_run_and_the_resume_take_the_reply(self):
        for mode in (AUTO, LLM):
            self.check_run(*self.CASES[0], mode, wrong=(("S", "Go now."), ("S", "She thought, I am doomed!")))
        self.check_saves([self.CASES[0][0], "“Yes,” Ma said."], [self.CASES[0][1], MA], modes=(AUTO, LLM, LEXICAL))

    def test_rows_that_narrate_the_thought_still_resume(self):
        """A quotes and a lexical run saved this split without a question."""
        chunks = [self.CASES[0][0], "“Yes,” Ma said."]
        narrated = (("S", "Go now."), ("N", "She thought, ‘I am doomed!’"))
        self.check_saves(chunks, [narrated, MA], modes=(QUOTES, LEXICAL), resolutions=["quote_presegmented"] * 2, want=(True,) * 4,
                         systems=(False,))
        self.check_saves(chunks, [narrated, MA])

    @given(st.sampled_from(("‘’", "''")), st.sampled_from(("“”", "«»", '""')), st.sampled_from((".", "!", "?", ",")),
           st.sampled_from(("I am doomed", "They will come", "What a day")), st.sampled_from(ALL))
    @example("‘’", "“”", "!", "I am doomed", LLM)
    @example("‘’", "“”", "!", "I am doomed", QUOTES)
    def test_the_marks_of_the_other_speech_do_not_change_the_answer(self, single, double, stop, words, mode):
        chunk = f"{double[0]}Go now.{double[1]} She thought, {single[0]}{words}{stop}{single[1]} Then she left."
        rows = (("S", "Go now."), ("N", "She thought,"), ("S", f"{words}{stop}"), ("N", "Then she left."))
        self.assertTrue(self.passes(chunk, rows, mode))
        self.assertFalse(self.passes(chunk, (*rows[:2], ("S", f"{words}{stop} Then she left.")), mode))


class CjkNameInDashTurnTests(QuotesMatchTests):
    """A place name in Chinese, Japanese or Korean letters does not make a Western dash turn a pause (#4292)."""

    def test_the_turn_is_speech_as_with_a_latin_name(self):
        for chunk in ("— 渋谷 was “big.”", "— Is 東京 “big”?", "— 서울 was “big.”", "– 渋谷 was “big.”", "— Tom went to 上海 “twice.”"):
            words = chunk[2:]
            self.check(chunk, modes=ALL, right=[(("S", words),), (("S", chunk),), (("S", re.sub("[“”]", "", words)),)],
                       wrong=[(("N", chunk),), (("N", words),)])
        self.check("Idris left.\n\n— 渋谷 was “big.”", modes=ALL, right=[(("N", "Idris left."), ("S", "渋谷 was “big.”"))],
                   wrong=[(("N", "Idris left."), ("N", "— 渋谷 was “big.”"))])

    def test_a_pause_in_their_own_prose_stays_a_pause(self):
        for chunk, lead, speech in (("——Tom说：“走吧。”", "——Tom说：", "走吧。"), ("— iPhone 说 “go.”", "— iPhone 说", "go."),
                                    ("— 제목 e-mail: “안녕.”", "— 제목 e-mail:", "안녕.")):
            self.check(chunk, modes=ALL, right=[(("N", lead), ("S", speech))])
            self.assertEqual([], roxy_system_quotes._get_western_line_names(chunk))

    def test_which_words_are_names(self):
        self.assertEqual([(2, 4)], roxy_system_quotes._get_western_line_names("— 渋谷 was “big.”"))
        self.assertEqual([(5, 7)], roxy_system_quotes._get_western_line_names("— Is 東京 “big”?"))
        for text in ("— Paris was “big.”", "渋谷 was “big.”", "— 渋谷 “big.”", "— 渋谷は was “大きい。”", "— 渋谷was “big.”",
                     "彼は駅へ行った。\n\n— 渋谷 was “big.”"):
            with self.subTest(text=text):
                self.assertEqual([], roxy_system_quotes._get_western_line_names(text))

    def test_the_analysis_holds_the_letters_of_the_source(self):
        for mode in ALL:
            analysis = _get_analysis("— 渋谷 was “big.”", _get_params(mode))
            self.assertEqual([("SPOKEN", "渋谷 was “big.”")], [(row["type"], row["text"]) for row in analysis["regions"]])
            self.assertTrue(analysis["reads_settled_marks"])

    def test_the_run_and_the_resume_take_the_reply(self):
        chunk, right = "— 渋谷 was “big.”", (("S", "渋谷 was “big.”"),)
        self.check_run(chunk, right, AUTO)  # Auto let a reply narrate the turn before.
        self.check_run(chunk, right, LLM, wrong=(("N", chunk),))
        self.check_saves([chunk, "“Yes,” Ma said."], [right, MA])
        # A quotes run saved the pause before.
        self.check_saves([chunk, "“Yes,” Ma said."], [(("N", "— 渋谷 was"), ("S", "big.")), MA], modes=(QUOTES,),
                         resolutions=["quote_presegmented"] * 2, want=(False, True, True, True))

    def test_skip_saves_the_turn(self):
        """Skip saves the split of the marks where the model failed. It narrated the name before."""
        for config in ({}, {"force_segment_llm": True}):
            harness = _Harness({}, config=_config(custom_prompts=True, **config), source_text="— 渋谷 was “big.”")
            self.addCleanup(harness.close)
            command, *_ = harness.admit()
            self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
            self.assertEqual(200, harness.api("post", "/api/generate_script/skip", {"chunk": 1}).status_code)
            saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])["segmented"]
            self.assertEqual([("SPOKEN", "渋谷 was “big.”")], [(row["type"], row["text"]) for row in saved])

    @given(st.text(st.characters(min_codepoint=0x4e00, max_codepoint=0x9ffc) | st.characters(min_codepoint=0xac00, max_codepoint=0xd7a3),
                   min_size=1, max_size=4),
           st.sampled_from(("— {} was “big.”", "— Is {} “big”?", "— We left {} for the “big” town.")), st.sampled_from(ALL))
    @example("渋谷", "— {} was “big.”", AUTO)
    @example("東京", "— Is {} “big”?", LLM)
    def test_the_letters_of_a_name_never_change_the_verdict(self, name, line, mode):
        for rows in ((("S", line[2:]),), (("N", line),)):
            verdicts = [self.passes(line.format(word), [(kind, text.format(word)) for kind, text in rows], mode)
                        for word in (name, "Berlin")]
            self.assertEqual(verdicts[1], verdicts[0], rows)
            self.assertEqual(rows[0][0] == "S", verdicts[0], rows)


class CreditTests(QuotesMatchTests):
    """A line that only names a source is narration, also beside a quoted word (#4605)."""

    CHUNK = "The word “closed” hung there.\n\n— Excerpt from “War and Peace”."
    TERM, CREDIT = ("N", "The word “closed” hung there."), ("N", "— Excerpt from “War and Peace”.")

    def test_a_credit_is_narration(self):
        voiced = ("S", "Excerpt from “War and Peace”.")
        self.check(self.CHUNK, modes=(AUTO, LLM, QUOTES), right=[(self.TERM, self.CREDIT)], wrong=[(self.TERM, voiced)])
        # A lexical run narrates `The word “closed”` by its rules, and it asks about a term that they do not know.
        self.assertEqual(("quote_presegmented", [("N", "The word"), ("N", "closed"), ("N", f"hung there.\n\n{self.CREDIT[1]}")]),
                         self.get_split(self.CHUNK, LEXICAL))
        sailed = ("N", "The “Tern” sailed.")
        self.assertIsNone(self.get_split(f"{sailed[1]}\n\n{self.CREDIT[1]}", LEXICAL)[0])
        self.check(f"{sailed[1]}\n\n{self.CREDIT[1]}", modes=ALL, right=[(sailed, self.CREDIT)], wrong=[(sailed, voiced)])
        self.check(f"{sailed[1]}\n\n{WrappedTermTests.SOURCE}\n\n{self.CREDIT[1]}", modes=ALL, right=[
            (sailed, ("S", "I said “go home” before dawn."), ("N", "Ma left."), self.CREDIT)])
        go = "“Go,” Ma said.\n\n— Excerpt from “War and Peace”."
        said = ("S", "Go,"), ("N", "Ma said.")
        self.check(go, modes=ALL, right=[(*said, self.CREDIT)], wrong=[(*said, voiced)])
        for mode in (QUOTES, LEXICAL):
            self.assertEqual(("N", f"hung there.\n\n{self.CREDIT[1]}"), self.get_split(self.CHUNK, mode)[1][-1], mode)

    def test_a_credit_behind_a_speech_that_began_before_the_chunk(self):
        """There the first mark of the chunk is a closer, and it shows as well how the book marks its speech."""
        before, said = "“We should go", (("S", "to the mill."), ("N", "Idris left."))
        chunk = f"to the mill.” Idris left.\n\n{self.CREDIT[1]}"
        self.check(chunk, modes=ALL, before=[before], right=[(*said, self.CREDIT)], wrong=[
            (*said, ("S", "Excerpt from “War and Peace”.")), (("N", "to the mill."), said[1], self.CREDIT)])
        self.check_saves([before, chunk], [(("S", "We should go"),), (*said, self.CREDIT)], modes=(AUTO, LLM, LEXICAL))

    def test_a_credit_beside_single_quoted_speech(self):
        """There Auto has a role for each quotation and checks every word, as beside `It rained.` in the place of the credit."""
        go, said = "‘Go home,’ Ann said.", (("S", "Go home,"), ("N", "Ann said."))
        for lead, rows in (("", ()), ("“Yes,” Ma said.\n\n", MA)):
            self.check(f"{lead}{go}\n\n{self.CREDIT[1]}", modes=(AUTO,), right=[
                (*rows, *said, ("N", credit)) for credit in (
                    self.CREDIT[1], self.CREDIT[1][2:], "— Excerpt from War and Peace.", "Excerpt from War and Peace.")],
                wrong=[(*rows, *said, ("S", credit)) for credit in (self.CREDIT[1][2:], "Excerpt from War and Peace.")])
            verdicts = set()
            for reply in (said, (("N", "Go home,"), said[1]), (("S", "Go home,"), ("S", "Ann said.")), (("N", go),), (("S", "Go home, Ann said."),)):
                verdict = self.passes(f"{lead}{go}\n\nIt rained.", (*rows, *reply, ("N", "It rained.")), AUTO)
                with self.subTest(lead=lead, reply=reply):
                    self.assertEqual(verdict, self.passes(f"{lead}{go}\n\n{self.CREDIT[1]}", (*rows, *reply, self.CREDIT), AUTO))
                verdicts.add(verdict)
            self.assertEqual({True, False}, verdicts)

    def test_a_credit_behind_a_speech_without_a_closer(self):
        """The marks of its title close no speech, so a run without a model ends that speech at its own paragraph."""
        went = ("S", "We went home.")
        for chunk, lead in ((f"“We went home.\n\n{self.CREDIT[1]}", ()), (f"“Yes,” Ma said.\n\n„We went home.\n\n{self.CREDIT[1]}", MA)):
            self.assertEqual(("quote_forced", [*lead, went, self.CREDIT]), self.get_split(chunk, QUOTES))
            self.check(chunk, modes=ALL, right=[(*lead, went, self.CREDIT)])
            # Auto and lexical leave the roles in a speech that never closes to the reply, as in every other chunk.
            self.check(chunk, modes=(LLM,), wrong=[(*lead, ("N", went[1]), self.CREDIT), (*lead, ("S", f"{went[1]} {self.CREDIT[1]}"))])

    def test_an_llm_reply_that_narrates_every_dash_line_keeps_its_verdict(self):
        """Beside a dash line that can be a turn, nothing settles the credit. Then such a reply can voice the title, as before."""
        chunk = f"— Go home, Jem.\n\n{self.CREDIT[1]}\n\nThe “Tern” sailed."
        self.check_saves([chunk], [(("N", "— Go home, Jem.\n\n— Excerpt from"), ("S", "War and Peace"), ("N", ".\n\nThe “Tern” sailed."))], modes=(LLM,))

    def test_the_run_and_the_resume_take_the_reply(self):
        self.check_run(self.CHUNK, (self.TERM, self.CREDIT), LLM)
        self.check_saves([self.CHUNK, "“Yes,” Ma said."], [(self.TERM, self.CREDIT), MA], modes=(AUTO, LLM))
        # A quotes run saved this split before, and an llm run a reply that voices the credit.
        old = ("N", "The word"), ("S", "closed"), ("N", "hung there.\n\n— Excerpt from"), ("S", "War and Peace"), ("N", ".")
        self.check_saves([self.CHUNK, "“Yes,” Ma said."], [old, MA], modes=(QUOTES,), resolutions=["quote_forced", "quote_presegmented"],
                         want=(False, True, True, True))
        self.check_saves([self.CHUNK, "“Yes,” Ma said."], [(self.TERM, ("S", "Excerpt from “War and Peace”.")), MA], modes=(LLM,),
                         want=(False, None, True, True))

    def test_which_lines_are_credits(self):
        get_lines = roxy_system_quotes.get_settled_credit_lines
        self.assertEqual([(31, 62)], get_lines(self.CHUNK))
        for chunk in ("The word hung there.\n\n— Excerpt from “War and Peace”.",             # Nothing shows how the book marks speech.
                      f"{self.CHUNK}\n\n— Come here!",                                      # another dash line, which can be a turn
                      "The word “closed” hung there.\n\n— From “Emma”.",                    # A turn can hold these words.
                      "The word “closed” hung there.\n\n— Excerpt from “Emma” is short.",   # More words follow the title.
                      "The word “closed” hung there."):
            with self.subTest(chunk=chunk):
                self.assertEqual([], get_lines(chunk))
        # Only Auto has a role for each single-quoted speech. An apostrophe shows no speech.
        single, late = f"‘Go home,’ Ann said.\n\n{self.CREDIT[1]}", f"It’s late.\n\n{self.CREDIT[1]}"
        self.assertEqual([], get_lines(single))
        self.assertEqual([(22, len(single))], get_lines(single, reads_single_quotes=True))
        self.assertEqual([], get_lines(late, reads_single_quotes=True))

    def test_a_turn_with_the_words_of_a_credit_stays_speech(self):
        for line in ("— From “Emma”.", "— Excerpt from “Emma” is short.", "— I read “Emma”."):
            self.check(f"The word “closed” hung there.\n\n{line}\n\n— Come here!", modes=(AUTO, LLM), right=[
                (self.TERM, ("S", line[2:]), ("S", "Come here!"))])

    def test_one_helper_knows_a_finished_sentence(self):
        """The marks reader and the gate ask the same function (#4605, Rule 15)."""
        text = "— Go home, Jem."
        self.assertTrue(roxy_system_quotes.is_finished_dash_sentence(text, 0, len(text)))
        self.assertTrue(roxy_system_quotes.is_certain_dash_turn(text, 0, 2, len(text)))
        for line in ("— a fine ship.", "— Alexander Pope, 1815.", "— Go home, Jem"):
            with self.subTest(line=line):
                self.assertFalse(roxy_system_quotes.is_certain_dash_turn(line, 0, 2, len(line)))
        self.assertIs(roxy_system_quotes.is_certain_dash_turn, roxy_quote_region_match.is_certain_dash_turn)
        with mock.patch.object(roxy_system_quotes, "is_finished_dash_sentence", return_value=False) as helper:
            self.assertFalse(roxy_system_quotes.is_certain_dash_turn(text, 0, 2, len(text)))
            helper.reset_mock()
            pq.analyze_outer_quote_regions("—I stay.\n—He left. “Go!”—said Paul.")
            self.assertTrue(helper.called)

    def test_nobody_can_change_the_cached_index(self):
        chunk = "The “Tern” sailed.\n\n—Go home, Jem."
        _get_narrated_term_dash_index.cache_clear()
        _, (words, indexes), terms, readings = _get_narrated_term_dash_index(chunk)
        for value in (words, terms.first_words, readings):
            self.assertIsInstance(value, tuple)
        for value in (indexes, terms.marks, terms.dashes, *(part for found in readings if found for part in found)):
            with self.assertRaises(TypeError):
                value[0] = 0
        self.assertTrue(all(isinstance(at, tuple) for at in indexes.values()))


class SpeechBetweenCutsTests(QuotesMatchTests):
    """Auto keeps a single-quoted speech between two chunk edges that cut a speech (#4605)."""

    CHUNK = "there.” Idris walked to the horse.\n\n‘Go home,’ Ann said.\n\n“Go now"
    CUT = dict(before=["“We go"], after=["to the mill.” Ann left."])
    ROWS = (("S", "there."), ("N", "Idris walked to the horse."), ("S", "Go home,"), ("N", "Ann said."), ("S", "Go now"))

    def test_the_speech_is_no_narration(self):
        self.check(self.CHUNK, modes=ALL, **self.CUT, right=[self.ROWS])
        self.check(self.CHUNK, modes=(AUTO, QUOTES), **self.CUT, wrong=[
            (*self.ROWS[:2], ("N", "‘Go home,’"), *self.ROWS[3:]),
            (*self.ROWS[:2], ("N", "‘Go home,’ Ann said."), self.ROWS[4]),
            (*self.ROWS[:4], ("N", "Go now"))])

    def test_a_single_quoted_speech_that_runs_out_of_the_chunk_is_speech(self):
        chunk = "Idris left. “Yes,” Ma said.\n\n‘Go home,’ Ann said.\n\n‘Go now"
        rows = (("N", "Idris left."), *MA, ("S", "Go home,"), ("N", "Ann said."), ("S", "Go now"))
        for around in ({}, dict(after=["to the mill,’ Ann said."])):
            self.check(chunk, modes=(AUTO,), **around, right=[rows], wrong=[(*rows[:-1], ("N", "‘Go now")), (*rows[:-1], ("N", "Go now"))])
        # An elision at the start of a line opens nothing.
        elided = chunk.replace("‘Go now", "’Twas late.")
        self.check(elided, modes=(AUTO,), right=[(*rows[:-1], ("N", "’Twas late."))])

    def test_rows_that_narrate_the_speech_still_resume(self):
        """An Auto run could save them before, because no speech there had a role."""
        chunks = [*self.CUT["before"], self.CHUNK, *self.CUT["after"]]
        around = (("S", "We go"),), (("S", "to the mill."), ("N", "Ann left."))
        self.check_saves(chunks, [around[0], self.ROWS, around[1]], modes=(AUTO,))
        for old in ((*self.ROWS[:2], ("N", "Go home,"), *self.ROWS[3:]), (*self.ROWS[:2], ("N", "‘Go home,’ Ann said."), self.ROWS[4])):
            self.check_saves(chunks, [around[0], old, around[1]], modes=(AUTO,), want=(False, None, True, True))
            self.check_saves(chunks, [around[0], old, around[1]], modes=(LEXICAL,), want=(None, None, True, True))


class LexicalQuestionBesideDashTests(QuotesMatchTests):
    """Only a dash line that is certainly a turn stops the question about a term (#4605)."""

    def ask(self, chunk):
        return roxy_system_quotes.get_lexical_question(chunk, _get_analysis(chunk, _get_params(LEXICAL)))

    def test_a_wrapped_line_does_not_stop_the_question(self):
        for chunk in ("The so-called “hero” had left.\n— a fine man, they said, and a brave one",
                      "The “Tern” sailed.\n— a fine ship."):
            with self.subTest(chunk=chunk):
                self.assertEqual(self.ask(chunk) is None, self.get_split(chunk, LEXICAL)[0] is not None)
        self.assertIsNotNone(self.ask("The “Tern” sailed.\n— a fine ship."))
        self.check("The “Tern” sailed.\n— a fine ship.", modes=(LEXICAL,), right=[(("N", "The “Tern” sailed."), ("N", "— a fine ship."))])

    def test_a_turn_or_a_speech_still_stops_it(self):
        for chunk in ("The “Tern” sailed.\n\n—Go home, Jem.", "The “hero” had left.\n\n—Let’s go, Tom said.",
                      "“Go,” Ma said.\n— a fine ship.", "“Go,” Ma said. The “Tern” sailed.\n— a fine ship."):
            with self.subTest(chunk=chunk):
                self.assertIsNone(self.ask(chunk))

    def test_a_split_that_was_saved_without_the_question_still_resumes(self):
        chunks = ["The “Tern” sailed.\n— a fine ship.", "“Yes,” Ma said."]
        old = (("N", "The"), ("S", "Tern"), ("N", "sailed.\n— a fine ship."))
        self.check_saves(chunks, [old, MA], modes=(LEXICAL,), resolutions=["quote_presegmented"] * 2, systems=(False,))

    def test_a_credit_does_not_stop_the_question(self):
        credit = "— Excerpt from “War and Peace”."
        chunk = f"The “Tern” sailed.\n\n{credit}"
        self.assertIsNotNone(self.ask(chunk))
        self.assertIsNone(self.ask(f"{chunk}\n\n— Go home, Jem."))
        self.check_saves([chunk, "“Yes,” Ma said."], [(("N", "The “Tern” sailed."), ("N", credit)), MA], modes=(LEXICAL,))
        # A lexical run voiced the term before, without a question or as the reply of the model.
        old = ("N", "The"), ("S", "Tern"), ("N", f"sailed.\n\n{credit}")
        for label in ("quote_presegmented", "clean"):
            self.check_saves([chunk, "“Yes,” Ma said."], [old, MA], modes=(LEXICAL,), resolutions=[label, "quote_presegmented"],
                             want=(None, None, True, True), systems=(False,))


class OlderReadingTests(QuotesMatchTests):
    """A chunk keeps its reading from right before these rules, for the rows that were saved with it."""

    def test_lexical_resume_keeps_the_earlier_unasked_reading(self):
        chunks = [
            "「Go home,」 Ma said.\n\n“I am ‘the boss,” Ma said. ‘No.’\n\n[Level up]\n\n— Go on, “now",
            "or never.”\n\n“We read «Home again,” Jem called.",
            '6" of snow fell. ‘Go home,’ Ann said.',
        ]
        rows = [
            (("S", "Go home,"), ("N", "Ma said."), ("S", "I am ‘the boss,"),
             ("N", "Ma said. ‘No.’\n\n[Level up]\n\n— Go on,"), ("N", "now")),
            (("S", "or never."), ("S", "We read Home again, Jem called.")),
            (("S", "6"), ("N", "of snow fell."), ("S", "Go home,"), ("N", "Ann said.")),
        ]
        self.check_saves(chunks, rows, modes=(LEXICAL,), systems=(True,), resolutions=["clean"] * 3,
                         want=(False, None, True, True))

    def test_a_quotes_save_keeps_the_older_split_after_a_carried_speech(self):
        chunks = ["'Go home,' Ann said.\n\n“We go", f"there,” Ann said. ‘Good.’\n\n‘Go home,’ Ann said.\n\n{DamagedInnerMarkTests.WIDE}"]
        first = (("S", "Go home,"), ("N", "Ann said."), ("S", "We go"))
        last = (("S", "there,"), ("N", "Ann said. ‘Good.’\n\n‘Go home,’ Ann said."), *DamagedInnerMarkTests.WIDE_OLD)
        labels = ["quote_presegmented_continuation", "quote_forced"]
        self.check_saves(chunks, [first, last], modes=(QUOTES,), resolutions=labels, want=(False, False, True, True))
        for wrong in ((("N", "there,"), *last[1:]), (*last[:-1], ("S", "wide Ma said."))):
            self.check_saves(chunks, [first, wrong], modes=(QUOTES,), resolutions=labels, want=(False,) * 4)

    def test_saved_term_stretches_keep_the_earlier_marks(self):
        chunk = "— Is 東京 “big”?"
        now = _get_analysis(chunk, _get_params(AUTO))
        before = now[roxy_system_quotes.UNSETTLED_READING_KEY]
        self.assertEqual([(0, len(chunk))], list(roxy_quote_region_match._iter_term_paragraphs(chunk, before)))
        self.assertEqual([], list(roxy_quote_region_match._iter_term_paragraphs(chunk, now)))

    def test_lexical_resume_keeps_the_roles_of_an_older_marks_decision(self):
        chunk = "— Is 서울 “big”?\n\nInez thought, ‘Never again!’"
        tail = "?\n\nInez thought, ‘Never again!’"
        prior = (("N", "— Is 서울"), ("S", "big"), ("N", tail))
        wrong = (
            (("S", "— Is 서울 big ?\n\nInez thought, ‘Never again!’"),),
            (*prior[:2], ("S", tail)),
        )
        for with_counts in (True, False):
            options = dict(modes=(LEXICAL,), systems=(False,), resolutions=["quote_presegmented"],
                           with_counts=with_counts)
            self.check_saves([chunk], [prior], want=(True, None, True, True), **options)
            for rows in wrong:
                self.check_saves([chunk], [rows], want=(False, None, False, False), **options)

    def test_reopened_lexical_chunk_still_checks_each_historical_split(self):
        chunk = "— Is 京都 “open”?\n\nMina whispered, ‘Come in.’"
        question = (("N", "— Is 京都"), ("S", "open"))
        tag = ("N", "?\n\nMina whispered,")
        spoken = (*question, tag, ("S", "Come in."))
        older = (*question, ("N", "?\n\nMina whispered, ‘Come in.’"))
        wrong = ((*question, tag, ("N", "Come in.")), (*question, ("N", "?\n\nMina whispered, Come in.")))
        for with_counts in (True, False):
            options = dict(modes=(LEXICAL,), systems=(False,), resolutions=["quote_presegmented"],
                           with_counts=with_counts)
            self.check_saves([chunk], [spoken], **options)
            self.check_saves([chunk], [older], want=(False, None, True, True), **options)
            for rows in wrong:
                self.check_saves([chunk], [rows], want=(False, None, False, False), **options)

    def test_equal_auto_readings_keep_the_pre_carry_split(self):
        """Read the same line on its own and with a saved split where a doubled closer started another speech."""
        chunk = "— Is 東京 “big”?"
        plain = _get_analysis(chunk, _get_params(AUTO))[roxy_system_quotes.UNSETTLED_READING_KEY]
        saved = _get_analysis(chunk, _get_params(AUTO), before=['"No."" she said.'])[roxy_system_quotes.UNSETTLED_READING_KEY]
        self.assertEqual(plain["regions"], saved["regions"])
        self.assertEqual([None], pq._get_earlier_analyses([chunk], [plain]))
        earlier, = pq._get_earlier_analyses([chunk], [saved])
        self.assertIsNotNone(earlier)
        self.assertEqual(1, earlier["initial_depth"])
        self.assertEqual([("SPOKEN", "— Is 東京 big"), ("NARRATOR", "?")], [(row["type"], row["text"]) for row in earlier["regions"]])

    def test_the_older_reading_has_none_of_the_rules(self):
        for chunk in (DamagedInnerMarkTests.WIDE, CreditTests.CHUNK, "— 渋谷 was “big.”"):
            for policy in (True, False):
                older = next(iter(pq.iter_chunk_quote_analyses(
                    [chunk], auto_quote_roles=policy, earlier_reading=roxy_system_quotes.BEFORE_SETTLED_MARKS)))
                now = next(iter(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy)))
                with self.subTest(chunk=chunk, policy=policy):
                    self.assertNotIn("reads_settled_marks", older)
                    self.assertTrue(older["chunk_quote_context"][roxy_system_quotes.BEFORE_SETTLED_MARKS])
                    self.assertTrue(now["reads_settled_marks"])
                    self.assertEqual(older["regions"], now["unsettled_quote_analysis"]["regions"])

    def test_a_chunk_without_such_marks_keeps_its_analysis(self):
        for chunk in ("“Yes,” Ma said.", "He left.", "— Go home, Jem.", "“We go"):
            for policy in (True, False):
                analysis = next(iter(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy)))
                self.assertTrue({"reads_settled_marks", "unsettled_quote_analysis"}.isdisjoint(analysis), chunk)
                self.assertNotIn(roxy_system_quotes.BEFORE_SETTLED_MARKS, analysis["chunk_quote_context"])

    def test_an_older_auto_policy_can_read_its_chunk_again(self):
        """A saved run keeps the Auto policy that it began with. Its marks have no new reading, also when a System row
        hides some of them and the chunk is read once more."""
        chunk = f"[Level “up]\n\n{DamagedInnerMarkTests.ALONE}"
        entries = [{"type": "SYSTEM", "text": "[Level “up]"}, *_rows(*DamagedInnerMarkTests.CALLED_ROWS[:2])]
        for policy in (pq.LEGACY_AUTO_QUOTE_ROLES, "main_clause_v1"):
            with self.subTest(policy=policy):
                analysis = next(iter(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy)))
                self.assertNotIn("reads_settled_marks", analysis)
                self.assertTrue(roxy_system_quotes.is_before_settled_marks(analysis))
                again = roxy_system_quotes.get_system_quote_analysis(chunk, entries, analysis, auto_quote_roles=policy)
                self.assertIn("system_masked_source", again)
                self.assertNotIn("reads_settled_marks", again)

    def test_rows_that_an_even_older_reading_took_still_resume(self):
        """Its place in the check of a saved chunk went to the reading from right before these rules."""
        chunks = ["The ‘hero’ left.\n\n'Go home,' Ann said.\n\n— Excerpt from “War and Peace”.\n\n«We go", "there.» Ma left."]
        credit = ("N", "Ann said.\n\n— Excerpt from"), ("S", "War and Peace"), ("N", "."), ("S", "We go")
        for first in ((("N", "The ‘hero’ left."), ("N", "Go home,"), *credit),
                      (("N", "The ‘hero’ left.\n\n'Go home,' Ann said.\n\n— Excerpt from"), *credit[1:])):
            self.check_saves(chunks, [first, (("S", "there."), ("N", "Ma left."))], modes=(LLM,), want=(False, None, True, True),
                             systems=(False,))

    def test_the_next_chunk_of_a_save_keeps_the_open_speech(self):
        """A damaged speech ran on into the next chunk before, and now it ends in its own paragraph."""
        old = ("S", "We read Home again, Jem called.")
        chunks = [f"— Go home, Jem.\n\n{DamagedInnerMarkTests.ALONE}\n\n— Go on, “now", "or never.”"]
        self.check_saves(chunks, [(("N", "— Go home, Jem."), old, ("S", "Go on, “now")), (("N", "or never."),)], modes=(QUOTES,),
                         resolutions=["quote_forced"] * 2, want=(False, None, True, True))
        chunks = [f"{DamagedInnerMarkTests.ALONE}\n\n‘Go now", "to the mill,’ Ann said.\n\nHe said, ‘Go.’ Then he left.\n\nIt rained."]
        self.check_saves(chunks, [(old, ("S", "‘Go now")), (("N", "to the mill,’ Ann said. He said, ‘Go.’ Then he left."), ("S", "It rained."))],
                         modes=(LLM,), want=(False, None, True, True), systems=(False,))

    def test_rows_beside_a_tagged_single_quoted_speech_still_resume(self):
        """The check of a saved LLM-only chunk with such a speech asks no older reading at all."""
        chunk = f"'Go home,' Ann said.\n\n{DamagedInnerMarkTests.ALONE}"
        said = ("S", "Go home,"), ("N", "Ann said.")
        self.check_saves([chunk], [(*said, *DamagedInnerMarkTests.CALLED_ROWS[:2])], modes=(AUTO, LLM, LEXICAL))
        self.check_saves([chunk], [(*said, ("S", "We read Home again, Jem called."))], modes=(LLM,), want=(False, None, True, True))

    def test_a_tag_that_an_open_speech_hid_before(self):
        """Where a tag settles a single-quoted speech, the check of a saved LLM-only chunk asks no older reading.

        The damaged speech ran on behind the tag before, so that check did ask one, and it still does.
        """
        chunks, rain = [f"He said, ‘Go.’ Then he left.\n\n{DamagedInnerMarkTests.ALONE}", "It rained."], (("N", "It rained."),)
        go, old = (("N", "He said,"), ("S", "Go."), ("N", "Then he left.")), ("S", "We read Home again, Jem called.")
        self.check_saves(chunks, [(*go, *DamagedInnerMarkTests.CALLED_ROWS[:2]), rain], modes=(AUTO, LLM, LEXICAL))
        for saved in (go, (go[0], ("N", "Go. Then he left."))):
            self.check_saves(chunks, [(*saved, old), rain], modes=(LLM,), want=(False, None, True, True))
        self.check_saves(chunks, [(("S", "He said,"), *go[1:], old), rain], modes=(LLM,), want=(False, None, False, False))

    def test_a_quotes_save_from_before_the_paragraph_ended_a_speech(self):
        """Before #3244 a speech without a closer ran on in a quotes run, also into the next chunk."""
        chunks = [f"‘Go home,’ Ann said.\n\n{DamagedInnerMarkTests.ALONE}", "He said, ‘Go.’ Then he left.\n\n“We should go"]
        said, old = (("S", "Go home,"), ("N", "Ann said.")), ("S", "We read Home again, Jem called.")
        labels, go = ["quote_presegmented_continuation", "quote_forced"], ("S", "We should go")
        self.check_saves(chunks, [(*said, old), (("S", "He said, ‘Go.’ Then he left."), go)], modes=(QUOTES,), resolutions=labels,
                         want=(False, None, True, True))
        rows = ("N", "He said,"), ("S", "Go."), ("N", "Then he left."), go
        self.assertEqual(("quote_forced", list(rows)), self.get_split(chunks[1], QUOTES, before=chunks[:1]))  # the label stays
        saved = [(*said, *DamagedInnerMarkTests.CALLED_ROWS[:2]), rows]
        self.check_saves(chunks, saved, modes=(QUOTES,))
        self.check_saves(chunks, saved, modes=(QUOTES,), want=(True,) * 4, systems=(False,))

    def test_a_quotes_save_with_a_nested_split_behind_a_damaged_speech(self):
        """Its rows are the split of a reading from before #3244, in a chunk that the damaged speech ran into then."""
        chunks = [DamagedInnerMarkTests.ALONE, f"{WrappedTermTests.SOURCE}\n\nHe said, ‘Go.’ Then he left."]
        rows = (("S", "‘I said go\nhome"), ("N", "before dawn.’ Ma left.\n\nHe said,"), ("S", "Go."), ("N", "Then he left."))
        self.check_saves(chunks, [(("S", "We read Home again, Jem called."),), rows], modes=(QUOTES,),
                         resolutions=["quote_presegmented_continuation", "quote_forced"], want=(False, None, True, True))

    def test_the_gate_asks_the_even_older_reading_too(self):
        """An LLM-only run from before #3215 could narrate a tagged single-quoted speech."""
        chunks = [f"He said, ‘Go.’ Then he left.\n\n‘We must go.’\n\n{DamagedInnerMarkTests.ALONE}", "It rained."]
        old, rain = ("S", "We read Home again, Jem called."), (("N", "It rained."),)
        narrated = ("N", "He said,"), ("N", "Go."), ("N", "Then he left.\n\n‘We must go.’"), old
        self.check_saves(chunks, [narrated, rain], modes=(LLM,), want=(False, None, True, True))
        for wrong in ((*narrated[:3], ("N", old[1])), (("S", "He said,"), *narrated[1:])):
            self.check_saves(chunks, [wrong, rain], modes=(LLM,), want=(False, None, False, False))

    def test_a_settled_tag_keeps_the_even_older_reading_out(self):
        """The check of an LLM-only chunk where a tag settles a single-quoted speech never asked that one."""
        for damaged, old in ((DamagedInnerMarkTests.ALONE, "We read Home again, Jem called."), (DamagedInnerMarkTests.WIDE, "It is 6” wide Ma said.")):
            for rows in ((("N", "Go home,"), ("N", "Ann said.")), (("N", "Go home, Ann said."),)):
                self.check_saves([f"‘Go home,’ Ann said.\n\n{damaged}"], [(*rows, ("S", old))], modes=(LLM,), want=(False, None, False, False))

    def test_a_compact_save_behind_a_damaged_speech(self):
        chunks = [DamagedInnerMarkTests.ALONE, "‘Go home,’ Ann said.\n\n— Come in —said Ann.\n\n‘Go now"]
        rows = (("N", "‘Go home,’ Ann said."), ("S", "Come in"), ("N", "said Ann. ‘Go now"))
        self.check_saves(chunks, [(("S", "We read Home again, Jem called."),), rows], modes=(LLM,), resolutions=["compact"] * 2,
                         want=(None, None, True, True), systems=(False,), pass1_format="compact")

    def test_an_auto_save_that_narrates_what_somebody_asked_her(self):
        """The model could do so before #4305, also behind a damaged speech."""
        chunks = [f"{DamagedInnerMarkTests.ALONE}\n\n“We go", "there.” Ma asked her “Ready?” and left."]
        asked = ("S", "there."), ("N", "Ma asked her “Ready?” and left.")
        self.check_saves(chunks, [(("S", "We read Home again, Jem called."), ("S", "We go")), asked], modes=(AUTO,), want=(False, None, True, True))
        self.check_saves(chunks, [(*DamagedInnerMarkTests.CALLED_ROWS[:2], ("S", "We go")), asked], modes=(AUTO,))

    def test_pasted_text_has_the_reading_of_a_chunk(self):
        wide, rows = DamagedInnerMarkTests.WIDE, DamagedInnerMarkTests.WIDE_ROWS
        self.assertTrue(pq.validate_segment_quality(wide, _rows(*rows))["passed"])
        self.assertFalse(pq.validate_segment_quality(wide, _rows(("S", "It is 6” wide Ma said.")))["passed"])
        self.assertTrue(pq.validate_segment_quality(
            WrappedTermTests.SOURCE, _rows(("S", "I said “go home” before dawn."), ("N", "Ma left.")))["passed"])


class GateCoverageTests(QuotesMatchTests):
    """Branches of the gate that no test reached (#4605). They pass on the code before it too."""

    TITLE = "Idris hummed “The Old Grey Mare” to the horse."

    def test_a_term_beside_a_speech_in_a_chunk_that_opens_inside_a_speech(self):
        cut = dict(before=["“We sat"], after=["and stay.” He left."])
        for middle, rows in ((f"Ann said, “Come in.” {self.TITLE}", (("N", "Ann said,"), ("S", "Come in."), ("N", self.TITLE))),
                             (f"{self.TITLE} Ann said, “Come in.”", (("N", f"{self.TITLE} Ann said,"), ("S", "Come in.")))):
            chunk, ends = f"there.” {middle} “Go now", (("S", "there."), ("S", "Go now"))
            self.check(chunk, modes=(AUTO, LEXICAL), **cut, right=[(ends[0], *rows, ends[1])], wrong=[
                (ends[0], *((("N", text) if text == "Come in." else (kind, text)) for kind, text in rows), ends[1])])
            stretches = [chunk[start:end] for start, end in roxy_quote_region_match._iter_term_paragraphs(
                chunk, _get_analysis(chunk, _get_params(AUTO), **cut))]
            self.assertEqual(1, len(stretches), chunk)
            self.assertIn(self.TITLE, stretches[0])
            self.assertNotIn("Come in", stretches[0])

    def test_only_the_paragraph_of_the_term_is_read_beside_marks_in_doubt(self):
        chunk = f"{self.TITLE}\n\n“We went on. ”So“ he said."
        analysis = _get_analysis(chunk, _get_params(AUTO))
        self.assertTrue(analysis.get("auto_quote_unverified"))
        self.assertEqual([self.TITLE], [
            chunk[start:end].strip() for start, end in roxy_quote_region_match._iter_term_paragraphs(chunk, analysis)])

    def test_the_marks_before_the_first_word_belong_to_the_row(self):
        source = "Il lut « closed » hier."
        marks = {at: 7 for at, char in enumerate(source) if char in "«»"}
        row = "« closed » hier."
        self.assertEqual({0, 9}, _get_term_mark_positions(row, source, source.index("closed"), marks, {7: 2}))
        self.assertEqual(set(), _get_term_mark_positions(row[1:], source, source.index("closed"), marks, {7: 2}))

    def test_a_retold_speech_behind_a_closed_quotation(self):
        first = "“I will tell you how the argument began."
        told = "“Yes,” Ma said.\n\n“Ready, came the reply. I put down the lantern.\n\n“Come inside,” I said."
        rows = (("S", "Ready,"), ("N", "came the reply."), ("S", "I put down the lantern."), ("S", "Come inside,"), ("N", "I said."))
        self.check(told, modes=(AUTO,), right=[(*MA, *rows)], wrong=[(("S", "Yes,"), ("S", "Ma said."), *rows)])
        self.check(f"{first}\n\n{told}", modes=(AUTO,), wrong=[(("S", first[1:]), ("S", "Yes,"), ("S", "Ma said."), *rows)])


if __name__ == "__main__":
    unittest.main()
