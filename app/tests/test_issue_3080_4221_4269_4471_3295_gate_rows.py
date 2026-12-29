"""Right Step 1 replies that the quote gate refused, each beside wrong replies that it must go on refusing.

Synthetic text only (Rule 27). #3080: marks of a term inside a speech. #4221: a printed name in a narrator row. #4269: a
narrated title in a chunk that ends inside a speech. #4471: a narrated term beside a dash turn. #3295: a narrated
reporting clause inside a retold speech.
"""
import unicodedata
import unittest

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp
from routers import script
from roxy_quote_region_match import _get_narrated_term_dash_index, _get_term_mark_positions
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _auto_params, _llm_params, _stub_client
from tests.test_nested_dash_dialogue import _rows
from tests.test_support import assert_linear_time


def _get_params(mode):
    if mode == "auto":
        return _auto_params()
    if mode == "llm":
        params = _llm_params()
        params.auto_quote_roles = tp.get_segment_auto_quote_policy(params)
        return params
    return gs.LLMGenParams(segmentation=mode, quoted_must_be_spoken=True, unquoted_must_be_narrator=True)


def _get_analysis(chunk, params, before=(), after=()):
    return list(pq.iter_chunk_quote_analyses(
        [*before, chunk, *after], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[len(before)]


class GateRowTests(unittest.TestCase):
    def passes(self, chunk, rows, mode, **around):
        params = _get_params(mode)
        return pq.get_segment_chunk_quality(chunk, _rows(*rows), _get_analysis(chunk, params, **around), params)["passed"]

    def check(self, chunk, right=(), wrong=(), modes=("auto", "llm"), **around):
        for mode in modes:
            for want, replies in ((True, right), (False, wrong)):
                for rows in replies:
                    with self.subTest(chunk=chunk, mode=mode, rows=rows):
                        self.assertEqual(want, self.passes(chunk, rows, mode, **around))

    def check_run(self, chunk, right, mode, wrong=None, before=()):
        """The worker saves the right reply unchanged at the first request, and resume takes it and refuses the wrong one.

        Where Auto only guesses a role, resume takes either role, so there is no wrong reply to refuse. `before` holds each
        earlier chunk and its rows.
        """
        params, truth, labels = _get_params(mode), _rows(*right), []
        analysis = _get_analysis(chunk, params, before=[text for text, _ in before])
        self.assertEqual(truth, tp.segment_chunk_adaptively(
            _stub_client([truth]), "stub", chunk, params, quote_analysis=analysis, resolution_sink=labels))
        self.assertEqual(["clean"], labels)
        records = [{"text": text} for text in (*(text for text, _ in before), chunk)]
        decisions = tp.get_step1_quote_decisions([record["text"] for record in records], params)
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        for rows, taken in ((truth, True), *([(_rows(*wrong), False)] if wrong else ())):
            batches = [*(_rows(*earlier) for _, earlier in before), rows]
            checkpoint = dict(stage="segment", chunks_done=len(records), segmented=sum(batches, []),
                              resolutions=[label or "clean" for _, label, *_ in decisions],
                              segment_chunk_counts=list(map(len, batches)))
            with self.subTest(mode=mode, rows=rows):
                if taken:
                    script._get_verified_checkpoint_cut(checkpoint, records, spec)
                else:
                    with self.assertRaises(HTTPException) as caught:
                        script._get_verified_checkpoint_cut(checkpoint, records, spec)
                    self.assertEqual(409, caught.exception.status_code)


class InnerTermMarkTests(GateRowTests):
    """A row is judged by its own marks at its own place, whatever the other rows look like (#3080)."""

    SOURCE = '"He said "go" now," she said. “So” Ma said. “«Old Days» we read.” – Jo said.'
    REST = (("N", "she said."), ("S", "So"), ("N", "Ma said."), ("S", "«Old Days» we read."), ("N", "– Jo said."))
    MODES = ("auto", "llm", "lexical")

    def test_a_term_keeps_its_marks_beside_rows_that_the_analysis_splits_elsewhere(self):
        self.check(self.SOURCE, modes=self.MODES, right=[
            (("S", 'He said "go" now,'), *self.REST),
            (("S", "He said"), ("S", '"go" now,'), *self.REST),
            (("S", "He said go now,"), *self.REST),
            (("S", 'He said "go" now!'), *self.REST)])  # As without the marks, the last sign can differ.
        self.check(self.SOURCE.replace('said "go" now', 'said\n"go"  now'), modes=self.MODES,
                   right=[(("S", 'He said "go" now,'), *self.REST)])

    def test_other_marks_and_other_roles_are_still_refused(self):
        self.check(self.SOURCE, modes=self.MODES, wrong=[
            (("S", 'He said "go" now,"'), *self.REST),          # the closer of the speech
            (("S", '"He said "go" now,'), *self.REST),          # its opener
            (("S", 'He said "go now,'), *self.REST),            # one mark of the term
            (("S", 'He said go" now,'), *self.REST),
            (("S", 'He said "go! now,'), *self.REST),           # one mark, and then another sign
            (("S", "He said"), ("S", 'go" now,'), *self.REST),
            (("S", "He said"), ("S", '"go'), ("S", "now,"), *self.REST),
            (("S", 'He "said" go now,'), *self.REST),           # marks around another word
            (("N", 'He said "go" now,'), *self.REST),
            (("S", 'He said "go" now, she said.'), *self.REST[1:])])

    def test_a_term_is_found_sign_by_sign(self):
        source = 'He said - "go" now.'
        marks = {at: 0 for at, char in enumerate(source) if char == '"'}
        self.assertEqual({10, 13}, _get_term_mark_positions(source, source, 0, marks, {0: 2}))
        self.assertEqual(set(), _get_term_mark_positions(source.replace("-", "+"), source, 0, marks, {0: 2}))
        # The row can leave out the marks of other words.
        self.assertEqual({10, 13}, _get_term_mark_positions(
            source, source.replace("said", "«said»"), 0, {at + 2: term for at, term in marks.items()}, {0: 2}))

    def test_a_narrator_row_gets_no_right_to_the_marks(self):
        rows = _rows(("N", 'He said "go" now,'), *self.REST)
        report = pq.get_segment_chunk_quality(self.SOURCE, rows, _get_analysis(self.SOURCE, _get_params("llm")), _get_params("llm"))
        self.assertIn(("mixed_quote_region", 1), [(finding["code"], finding["entry_number"]) for finding in report["findings"]])

    def test_an_equal_speech_elsewhere_keeps_no_marks(self):
        source, first = f'{self.SOURCE} "go" he said.', ("S", 'He said "go" now,')
        self.check(source, modes=self.MODES, right=[(first, *self.REST, ("S", "go"), ("N", "he said."))],
                   wrong=[(first, *self.REST, ("S", '"go"'), ("N", "he said."))])

    def test_the_run_and_the_resume_take_the_reply(self):
        rows = (("S", 'He said "go" now,'), *self.REST)
        self.check_run(self.SOURCE, rows, "auto")
        self.check_run(self.SOURCE, rows, "llm", wrong=(("N", 'He said "go" now,'), *self.REST))

    def test_a_term_of_more_words_keeps_both_marks_or_none(self):
        for term, wrong in (("Old Mill", ((("S", 'He said "Old'), ("S", "Mill now,")), (("S", "He said Old"), ("S", 'Mill" now,')),
                                          (("S", 'He said "Old! Mill now,'),), (("S", 'He said Old! Mill" now,'),),
                                          (("S", 'He said "Old'), ("S", 'Mill" now,')))),
                            ("go,", ((("S", 'He said "go! now,'),), (("S", 'He said go!" now,'),)))):
            self.check(self.SOURCE.replace("go", term), modes=self.MODES,
                       right=[(("S", f'He said "{term}" now,'), *self.REST), (("S", f"He said {term} now,"), *self.REST),
                              (("S", "He said"), ("S", f'"{term}" now,'), *self.REST)],
                       wrong=[(*rows, *self.REST) for rows in wrong])

    def test_an_apostrophe_can_have_another_form(self):
        for shown, typed in (("’", "'"), ("'", "’"), ("’", "’")):
            source = self.SOURCE.replace("He said", f"He didn{shown}t say")
            rows = (("S", f'He didn{typed}t say "go" now,'), *self.REST)
            self.check(source, modes=self.MODES, right=[rows], wrong=[
                (("S", f'He didn{typed}t say "go now,'), *self.REST), (("N", rows[0][1]), *self.REST)])
            self.check_run(source, rows, "auto")
            self.check_run(source, rows, "llm", wrong=(("N", rows[0][1]), *self.REST))

    @given(st.lists(st.sampled_from(("Old", "Mill", "don’t", "rain,")), min_size=1, max_size=3), st.integers(1, 3),
           st.booleans(), st.sampled_from(("auto", "llm", "lexical")))
    @example(["Old", "Mill"], 1, False, "auto")
    @example(["Old", "Mill"], 1, False, "llm")
    @example(["don’t"], 1, True, "llm")
    def test_every_row_has_both_marks_of_a_term_or_none(self, words, cut, is_straight, mode):
        def get_rows(*texts):
            return (*(("S", text.replace("’", "'") if is_straight else text) for text in texts), *self.REST)

        term, source = " ".join(words), self.SOURCE.replace("go", " ".join(words))
        for text in (f'He said "{term}" now,', f"He said {term} now,"):
            self.assertTrue(self.passes(source, get_rows(text), mode))
        head, tail = " ".join(words[:cut]), " ".join(words[cut:])
        for texts in ((f'He said "{term} now,',), (f'He said {term}" now,',), (f'He said "{head}', f'{tail} now,'.strip()),
                      (f"He said {head}", f'{tail}" now,')):
            self.assertFalse(self.passes(source, get_rows(*texts), mode), texts)

    def test_the_time_grows_with_the_text(self):
        def get_input(count):
            source = " ".join([self.SOURCE] * count)
            rows = _rows(*((("S", 'He said "go" now,'), *self.REST) * count))
            return source, rows, pq.analyze_outer_quote_regions(source, auto_quote_roles=False)

        def read(found):
            self.assertTrue(pq._quote_region_findings(*found)[1])

        assert_linear_time(self, read, get_input, 12)


class PrintedNameRowTests(GateRowTests):
    """`Mara:` is narration at its own place, also when no other narration has the name (#4221)."""

    SOURCE = "The rain fell.\n\nMara: “Mara?”\n\nTomas: “No.”\n\nIt was late."
    REST = (("N", "Tomas:"), ("S", "No."), ("N", "It was late."))

    def test_a_printed_name_is_a_narrator_row(self):
        for name in ("Mara:", "Mara", "Mara："):
            source = f"{'Mara：' if name.endswith('：') else 'Mara:'} “Wait here.”\n\nThe rain fell."
            self.check(source, right=[(("N", name), ("S", "Wait here."), ("N", "The rain fell."))])
        self.check(self.SOURCE, right=[
            (("N", "The rain fell."), ("N", "Mara:"), ("S", "Mara?"), *self.REST),
            (("N", "The rain fell. Mara:"), ("S", "Mara?"), *self.REST)])

    def test_a_speech_beside_a_printed_name_is_not_narration(self):
        self.check("Mara: “Wait here.”\n\nThe rain fell.", wrong=[
            (("N", "Mara:"), ("N", "Wait here."), ("N", "The rain fell.")),
            (("N", "Mara: Wait here."), ("N", "The rain fell.")),
            (("S", "Mara:"), ("S", "Wait here."), ("N", "The rain fell.")),
            (("N", "Mara:"), ("S", "Wait here."), ("S", "The rain fell."))])
        self.check(self.SOURCE, wrong=[
            (("N", "The rain fell."), ("N", "Mara:"), ("N", "Mara?"), *self.REST),
            (("N", "The rain fell."), ("N", "Mara?"), *self.REST),
            (("N", "The rain fell. Mara?"), *self.REST),
            (("N", "The rain fell."), ("S", "Mara?"), ("N", "Mara:"), *self.REST)])

    def test_a_lost_name_or_speech_gives_no_role_to_the_other(self):
        # In a long chunk the check of the words lets one of them go.
        lead = "The rain fell on the old mill all day long, and the river rose slowly to the edge of the lane."
        tail = "Nobody in the village went out that night, because the wind had taken half the roof of the inn."
        self.check(f"{lead}\n\nMara: “Mara, come.”\n\n{tail}", wrong=[
            (("N", lead), ("N", "Mara,"), ("S", "come."), ("N", tail))])
        self.check(f"{lead}\n\nMara: “Mara?”\n\n{tail}", wrong=[
            (("N", lead), ("N", "Mara?"), ("N", tail)), (("N", lead), ("N", "Mara?"), ("S", "Mara:"), ("N", tail))])
        self.check(f"{lead}\n\n“Stop!”\n\nMara: “Wait.”\n\n{tail}", wrong=[
            (("N", f"{lead}\n\nMara:"), ("S", "Wait."), ("N", tail))])
        self.check(f"{lead}\n\nMara: “Mara—”\n\n{tail}", right=[(("N", lead), ("N", "Mara:"), ("S", "Mara—"), ("N", tail))],
                   wrong=[(("N", lead), ("N", "Mara—"), ("N", tail)), (("N", f"{lead} Mara—"), ("N", tail))])

    def test_a_printed_name_can_have_another_form(self):
        for shown, typed in (("MARA:", "Mara:"), ("Mara:", "MARA"), ("Old  Ben:", "Old Ben:"), ("O’Brien:", "O'Brien:"),
                             ("Jose\u0301:", "Jos\u00e9:"), ("Mara—", "Mara—"), ("Mara—", "MARA"), ("Old  Ben —", "Old Ben—")):
            self.check(f"{shown} “Wait here.”\n\nThe rain fell.",
                       right=[(("N", typed), ("S", "Wait here."), ("N", "The rain fell."))],
                       wrong=[(("N", typed), ("N", "Wait here."), ("N", "The rain fell.")),
                              (("S", typed), ("S", "Wait here."), ("N", "The rain fell."))])

    def test_the_run_and_the_resume_take_the_reply(self):
        source = "Mara: “Wait here.”\n\nThe rain fell."
        self.check_run(source, (("N", "Mara:"), ("S", "Wait here."), ("N", "The rain fell.")), "llm",
                       wrong=(("N", "Mara:"), ("N", "Wait here."), ("N", "The rain fell.")))

    @given(st.lists(st.tuples(st.sampled_from(("Mara", "Tomas", "Old Ben", "MARA")),
                              st.sampled_from(("Wait here.", "No!", "Mara?", "Is it late?"))), min_size=1, max_size=4),
           st.integers(0, 3), st.sampled_from(("auto", "llm")))
    @example([("Mara", "Wait here.")], 0, "auto")
    @example([("Mara", "Wait here.")], 0, "llm")
    def test_each_printed_name_is_narration_and_each_speech_is_speech(self, turns, at, mode):
        source = "\n\n".join([*(f"{name}: “{speech}”" for name, speech in turns), "The rain fell."])
        rows = [row for name, speech in turns for row in (("N", f"{name}:"), ("S", speech))] + [("N", "The rain fell.")]
        self.assertTrue(self.passes(source, rows, mode))
        speech = 2 * (at % len(turns)) + 1
        self.assertFalse(self.passes(source, [*rows[:speech], ("N", rows[speech][1]), *rows[speech + 1:]], mode))


class NarratedTitleAtAChunkEdgeTests(GateRowTests):
    """The marks between two speeches that the chunk edges cut are as certain as in a chunk of their own (#4269)."""

    TITLE = "Idris hummed “The Old Grey Mare” to the horse."
    CUT = dict(before=["“We sat"], after=["and stay.” He left."])
    MODES = ("auto", "lexical")

    def test_a_title_beside_a_cut_speech_is_narration(self):
        chunk, rows = f"there.” {self.TITLE} “Go now", (("S", "there."), ("N", self.TITLE), ("S", "Go now"))
        for around in ({}, self.CUT, dict(before=self.CUT["before"])):
            self.check(chunk, [rows, (rows[0], ("N", self.TITLE.translate({0x201c: None, 0x201d: None})), rows[2])],
                       modes=self.MODES, **around)
        self.check(f"{self.TITLE} “Go now", [rows[1:]], modes=self.MODES, after=self.CUT["after"])
        self.check(f"“Yes,” he said. {self.TITLE}\n\n“Go now", modes=self.MODES, after=self.CUT["after"],
                   right=[(("S", "Yes,"), ("N", f"he said. {self.TITLE}"), rows[2])])
        straight = str.maketrans("“”", '""')
        self.check(chunk.translate(straight), [tuple((kind, text.translate(straight)) for kind, text in rows)],
                   modes=self.MODES, before=['"We sat'], after=['and stay." He left.'])

    def test_the_cut_speech_and_every_other_speech_stay_speech(self):
        chunk = f"there.” {self.TITLE} “Go now"
        self.check(chunk, modes=self.MODES, **self.CUT, wrong=[
            (("S", "there."), ("N", self.TITLE), ("N", "Go now")),
            (("S", "there."), ("N", f"{self.TITLE} “Go now")),
            (("N", "there.”"), ("N", self.TITLE), ("S", "Go now"))])
        for speech in ("Idris said “go home” to the horse.", "“Go home,” Idris said to the horse.", "“Go home.” Idris left.",
                       "Idris said, “Go home,” to the horse.", "Idris shouted “Stop” to the horse."):
            self.check(f"there.” {speech} “Go now", modes=self.MODES, **self.CUT,
                       wrong=[(("S", "there."), ("N", speech), ("S", "Go now"))])

    def test_a_title_inside_the_cut_speech_belongs_to_the_speaker(self):
        self.check(f"{self.TITLE} It was late", modes=self.MODES, before=["“We sat."], after=["then.” He left."],
                   wrong=[(("N", self.TITLE), ("S", "It was late"))])
        self.check(f"{self.TITLE} “Go home!” “Go now", modes=self.MODES, **self.CUT,
                   wrong=[(("N", self.TITLE), ("S", "Go home!"), ("S", "Go now"))])

    def test_a_stretch_ends_at_a_speech(self):
        self.check(f"there.” {self.TITLE}\n\nAnn said, “Come in.”\n\nHe sat.”", modes=self.MODES, before=self.CUT["before"], wrong=[
            (("S", "there."), ("N", self.TITLE), ("N", "Ann said,"), ("S", "Come in."), ("N", "He sat.”"))])

    def test_a_speech_without_an_end_is_no_chunk_edge(self):
        self.check("“We went on.\n“Go now", modes=self.MODES, after=self.CUT["after"], right=[(("S", "We went on."), ("S", "Go now"))])

    def test_the_run_and_the_resume_take_the_reply(self):
        self.check_run(f"there.” {self.TITLE} “Go now", (("S", "there."), ("N", self.TITLE), ("S", "Go now")), "auto")


class NarratedTermBesideDashTurnTests(GateRowTests):
    """The marks of a word that the narrator says do not turn dash dialogue into narration (#4471)."""

    TERM = "Il lut le mot « fermé » sur la porte."
    TURN = "— Partons, dit Luc."

    def test_the_term_is_narration_and_the_turn_is_speech(self):
        turn = (("S", "Partons,"), ("N", "dit Luc."))
        for source, rows in (
                (f"{self.TERM}\n\n{self.TURN}", (("N", self.TERM), *turn)),
                (f"{self.TERM}\n\n{self.TURN}", (("N", self.TERM), ("S", "— Partons,"), ("N", "dit Luc."))),
                (f"{self.TERM}\n\n{self.TURN}", (("N", "Il lut le mot fermé sur la porte."), *turn)),
                (f"{self.TERM}\n{self.TURN}", (("N", self.TERM), *turn)),
                (f"{self.TURN}\n\n{self.TERM}", (*turn, ("N", self.TERM))),
                (f"{self.TERM}\n\n— Partons !", (("N", self.TERM), ("S", "— Partons !"))),
                (f"{self.TERM}\n\n{self.TURN}\n\n— Non.", (("N", self.TERM), *turn, ("S", "Non."))),
                (f"{self.TERM}\n\n— Il a dit « jamais », répondit Marie.",
                 (("N", self.TERM), ("S", "Il a dit « jamais »,"), ("N", "répondit Marie."))),
                ("The word “closed” hung there.\n\n—Come on, said Luke.",
                 (("N", "The word “closed” hung there."), ("S", "Come on,"), ("N", "said Luke."))),
                ("Leyó la palabra «cerrado» allí.\n\n—Vámonos —dijo Luis.",
                 (("N", "Leyó la palabra «cerrado» allí."), ("S", "Vámonos"), ("N", "—dijo Luis."))),
                ("На двери висела табличка «Закрыто».\n\n— Идём, — сказал Лев.",
                 (("N", "На двери висела табличка «Закрыто»."), ("S", "Идём,"), ("N", "— сказал Лев.")))):
            self.check(source, right=[rows])

    def test_wrong_roles_beside_the_term_are_still_refused(self):
        self.check(f"{self.TERM}\n\nLuc sortit.\n\n{self.TURN}\n\n— Non, dit Marie.", wrong=[
            (("N", self.TERM), ("N", "Luc sortit."), ("S", "Partons, dit Luc."), ("S", "Non,"), ("N", "dit Marie.")),
            (("N", self.TERM), ("N", "Luc sortit."), ("S", "Partons,"), ("N", "dit Luc."), ("N", "— Non,"), ("N", "dit Marie.")),
            (("N", self.TERM), ("S", "Luc sortit."), ("S", "Partons,"), ("N", "dit Luc."), ("S", "Non,"), ("N", "dit Marie."))])

    def test_the_marks_of_a_real_speech_still_decide(self):
        for speech in ("« Entrez ! » cria Anne.", "“Come in,” Anne said.", "Anne said “come in” to him."):
            self.check(f"{speech}\n\n{self.TURN}", wrong=[(("N", speech), ("S", "Partons,"), ("N", "dit Luc."))])

    def test_a_dash_line_has_the_role_that_it_has_in_a_chunk_without_the_term(self):
        turn = (("S", "Come on,"), ("N", "said Luke."))
        for term in ("The word closed hung there.", "The word “closed” hung there."):
            for line in ("Leo Tolstoy", "No.", "Come with me to the old", "Come here."):
                self.check(f"{term}\n\n—Come on, said Luke.\n\n— {line}", right=[(("N", term), *turn, ("S", line))],
                           wrong=[(("N", term), *turn, ("N", f"— {line}"))])

    def test_a_line_that_need_not_be_speech_does_not_show_dash_dialogue(self):
        term = "The word “closed” hung there."
        for line in ("Leo Tolstoy", "Homer.", "Come with me to the old", "two lamps."):
            self.check(f"{term}\n\n— {line}", wrong=[(("N", term), ("S", line))])
        self.check(f"{term}\n\nThen came the Count\n—Fosco himself.", wrong=[
            (("N", term), ("N", "Then came the Count"), ("S", "Fosco himself."))])
        # A reporting clause shows dash dialogue without a full stop.
        self.check(f"{term}\n\n— Come on, said Luke", right=[(("N", term), ("S", "Come on,"), ("N", "said Luke"))])

    def test_a_chunk_that_the_gate_cannot_read_stays_refused(self):
        # The free apostrophes leave the roles open, and a check of no role at all would let the wrong reply pass too.
        first, last = "The word “closed” hung there.", "The 'phone rang. It was the dogs' bowl."
        self.check(f"{first}\n\n— Come on, said Luke.\n\n{last}", wrong=[
            (("N", first), ("S", "Come on, said Luke."), ("N", last))])

    def test_the_run_and_the_resume_take_the_reply(self):
        rows = (("N", self.TERM), ("S", "— Partons,"), ("N", "dit Luc."))
        for mode in ("auto", "llm"):
            self.check_run(f"{self.TERM}\n\n{self.TURN}", rows, mode, wrong=(rows[0], ("S", "Partons, dit Luc.")))

    def test_a_reply_can_narrate_every_dash_line_as_beside_a_speech(self):
        self.check(f"{self.TERM}\n\n— C’était fini.", right=[(("N", self.TERM), ("N", "— C’était fini."))])
        self.check(f"{self.TERM}\n\nLuc sortit.\n\n{self.TURN}",
                   wrong=[(("N", self.TERM), ("S", "Luc sortit."), ("N", self.TURN))])
        self.check(f"« Entrez ! » cria Anne.\n\n{self.TURN}",
                   right=[(("S", "Entrez !"), ("N", "cria Anne."), ("N", self.TURN))])
        # The marks of a speech go on deciding, also on a dash line of its own.
        self.check(f"“Come in,” Anne said.\n\n{self.TERM}\n\n{self.TURN}",
                   right=[(("S", "Come in,"), ("N", "Anne said."), ("N", self.TERM), ("N", self.TURN))],
                   wrong=[(("N", "“Come in,” Anne said."), ("N", self.TERM), ("N", self.TURN))])
        self.check(f"{self.TERM}\n\n{self.TURN}\n\n— « Entrez ! » cria Anne.", modes=("llm",),
                   right=[(("N", self.TERM), ("N", self.TURN), ("S", "Entrez !"), ("N", "cria Anne."))],
                   wrong=[(("N", self.TERM), ("N", self.TURN), ("N", "— « Entrez ! » cria Anne."))])
        self.check(f"{self.TERM}\n\n— Il a dit « jamais », répondit Marie.", wrong=[
            (("N", self.TERM), ("N", "— Il a dit « jamais », répondit Marie."))])

    def test_a_quotation_in_a_dash_turn_decides_as_without_the_term(self):
        told = "— Il a dit « jamais » — répondit Marie."
        turn = (("S", "Il a dit « jamais »"), ("N", "répondit Marie."))
        for term in ("Il lut le mot fermé.", "Il lut le mot « fermé »."):
            self.check(f"{term}\n{told}", right=[(("N", term), *turn)], wrong=[
                (("N", term), ("N", "— Il a dit"), ("S", "jamais"), ("N", "— répondit Marie."))])
            self.check(f"{term}\n— Non !\n{told}", right=[(("N", term), ("S", "Non !"), *turn)])
            # Beside a term, Auto takes this reply by its own check, as before #4471.
            self.check(f"{term}\n— Non !\n{told}", modes=("llm",), wrong=[
                (("N", term), ("N", "— Non !"), *turn),
                (("N", term), ("N", "— Non !"), ("N", "— Il a dit"), ("S", "jamais"), ("N", "— répondit Marie."))])
        cry = (("S", "— “Come in!”"), ("N", "cried Ann."))
        self.check("The “old” mill stood.\n\n— “Come in!” cried Ann.", right=[(("N", "The “old” mill stood."), *cry)])
        self.check("The “old” and the “new” mill stood.\n\n— Come here.\n\n— “Come in!” cried Ann.", modes=("auto",), wrong=[
            (("N", "The “old” and the “new” mill stood."), ("N", "— Come here."), *cry)])

    def test_only_llm_can_narrate_every_dash_line(self):
        chunk = "He read «closed» there.\n— Come here."
        rows = (("N", "He read «closed» there."), ("N", "— Come here."))
        self.check(chunk, right=[rows], modes=("llm",))
        params = _get_params("lexical")
        params.auto_quote_roles = False
        self.assertFalse(pq.get_segment_chunk_quality(chunk, _rows(*rows), _get_analysis(chunk, params), params)["passed"])
        # Pasted text has no analysis.
        paste, term = "He read “closed” there.\n— Come here.", ("N", "He read “closed” there.")
        self.assertFalse(pq.validate_segment_quality(paste, _rows(term, ("N", "— Come here.")))["passed"])
        self.assertTrue(pq.validate_segment_quality(paste, _rows(term, ("S", "— Come here.")))["passed"])

    def test_the_marks_of_an_html_attribute_are_no_term(self):
        html = '<div class="box">\n<p>Note</p>\n</div>'
        chunk = f"{html}\n— Come here."
        for mode in ("auto", "llm"):
            params = _get_params(mode)
            params.bracket_roles = {"angle": "skip"}
            analysis = tp.get_segment_analysis(chunk, params)
            self.assertTrue(analysis["html_lines"])
            for role, passed in (("S", True), ("N", False)):
                with self.subTest(mode=mode, role=role):
                    self.assertIs(passed, pq.get_segment_chunk_quality(
                        chunk, _rows(*[("N", line) for line in html.splitlines()], (role, "— Come here.")), analysis, params)["passed"])

    def test_the_run_still_saves_a_right_reply_beside_a_single_quoted_speech(self):
        rows = _rows(("S", "— Yes."), ("S", "Come in,"), ("N", "Ann said."), ("N", "The « old » mill stood."),
                     ("S", "— He said: « Don’t go »,"), ("N", "— said Luke."))
        params, labels = _get_params("llm"), []
        chunk = "— Yes.\n\n‘Come in,’ Ann said.\n\nThe « old » mill stood.\n\n— He said: « Don’t go », — said Luke."
        saved = tp.segment_chunk_adaptively(
            _stub_client([rows]), "stub", chunk, params, quote_analysis=_get_analysis(chunk, params), resolution_sink=labels)
        self.assertEqual(["clean"], labels)
        self.assertEqual((rows[:3], rows[-2:]), (saved[:3], saved[-2:]))

    def test_the_term_keeps_both_marks_or_none(self):
        for marks in ("“”", "«»", '""'):
            quotes = str.maketrans("<>", marks)
            for turn, said in (("—Come on, said Luke.", (("S", "Come on,"), ("N", "said Luke."))), ("— No!", (("S", "No!"),))):
                for term, right, wrong in (
                        ("The sign <Old Mill> hung there.",
                         [["The sign Old Mill hung there."], ["The sign", "<Old Mill> hung there."]],
                         [["The sign <Old", "Mill hung there."], ["The sign <Old", "Mill> hung there."],
                          ["The sign <Old! Mill hung there."], ["The sign <Old Mill hung there."],
                          ["The! sign Old Mill> hung there."], ["The <sign Old Mill hung there."]]),
                        ("A <red> and a <blue> door.", [["A <red> and a blue door."]],
                         [["A <red! and a <blue> door."], ["A <red> and a blue> door."]])):
                    self.check(f"{term.translate(quotes)}\n\n{turn}", **{
                        kind: [(*(("N", text.translate(quotes)) for text in rows), *said) for rows in replies]
                        for kind, replies in (("right", [[term], *right]), ("wrong", wrong))})

    def test_other_guillemets_in_the_narration_stay_pairs_too(self):
        source = f"{self.TERM}\n\n— Partons, dit Luc en lisant « Va ! » sur le mur."
        rows = (("N", self.TERM), ("S", "Partons,"))
        self.check(source, right=[(*rows, ("N", "dit Luc en lisant « Va ! » sur le mur."))], wrong=[
            (*rows, ("N", "dit Luc en lisant « Va ! sur le mur.")), (*rows, ("N", "dit Luc en lisant Va ! » sur le mur.")),
            (*rows, ("N", "dit Luc en lisant « Va"), ("N", "! » sur le mur.")),
            (*rows, ("N", "dit « Luc » en lisant Va ! sur le mur."))])

    def test_the_row_can_spell_the_book_in_another_way(self):
        turn = (("S", "Partons,"), ("N", "dit Luc."))
        for shown, form in (("Il n’a pas lu le mot « fermé ».", "NFC"), ("Il n'a pas lu le mot « ferme\u0301 ».", "NFC"),
                            ("Il n’a pas lu le mot « ferm\u00e9 ».", "NFD")):
            typed = unicodedata.normalize(form, shown).translate({ord("’"): "'", ord("'"): "’"})
            source, rows = f"{shown}\n\n{self.TURN}", (("N", typed), *turn)
            self.check(source, right=[rows], wrong=[(rows[0], ("S", "Partons, dit Luc."))])
            self.assertTrue(pq.is_displayed_object_narrator_row(source, typed))
            self.check_run(source, rows, "llm", wrong=(rows[0], ("S", "Partons, dit Luc.")))

    def test_the_repair_reads_a_chunk_once_for_all_its_rows(self):
        def get_input(count):
            rows = [f"Il lut le mot « fermé{number} » sur la porte." for number in range(count)]
            return "\n\n".join((*rows, self.TURN)), rows

        def read(found):
            _get_narrated_term_dash_index.cache_clear()
            source, rows = found
            self.assertTrue(all(pq.is_displayed_object_narrator_row(source, row) for row in rows))
            self.assertEqual(1, _get_narrated_term_dash_index.cache_info().misses)

        assert_linear_time(self, read, get_input, 20)

    def test_the_repair_splits_every_other_narrator_row_with_quotation_marks(self):
        turn = f"\n\n{self.TURN}"
        for source, row, kept in (
                (self.TERM + turn, self.TERM, True),
                (f"{self.TERM}\n\n— C’est l’heure, dit Luc.", self.TERM, True),
                (f"{self.TERM}\n\n—Il sortit. ‘Va !’ —dit Luc.", self.TERM, False),
                (self.TERM + turn, self.TERM.replace("»", ""), False),
                (self.TERM + turn, "Il lut le mot « fermé » sur le mur.", False),
                # `llm` can narrate every dash line, with its dash or without it.
                (f"Luc sortit.{turn}\n\n{self.TERM}", f"Luc sortit. Partons, dit Luc. {self.TERM}", True),
                (f"{self.TURN}\n\nLuc sortit.\n\n— Non !\n\n{self.TERM}", f"Luc sortit. Non ! {self.TERM}", False),
                (self.TERM, self.TERM, False),                                    # no dash turn
                (self.TERM + turn, "", False),
                (f"{self.TERM}\n\n— Leo Tolstoy", self.TERM, False),              # only a credit
                (f"{self.TERM} « Entrez ! » cria Anne.{turn}", f"{self.TERM} « Entrez ! » cria Anne.", False),
                (f"« Entrez ! » cria Anne.{turn}", "« Entrez ! » cria Anne.", False)):
            with self.subTest(source=source):
                self.assertIs(kept, pq.is_displayed_object_narrator_row(source, row))

    @given(st.lists(st.sampled_from(("— Partons, dit Luc.", "— Non !", "— Tu viens ? demanda Marie.", "— Non.")), min_size=1,
                    max_size=4).filter(lambda turns: set(turns) != {"— Non."}),  # Alone it can be a credit.
           st.integers(0, 4), st.sampled_from(("«  »", "“”")), st.sampled_from(("auto", "llm")))
    @example(["— Partons, dit Luc."], 0, "«  »", "auto")
    @example(["— Partons, dit Luc."], 0, "«  »", "llm")
    def test_no_turn_changes_its_role_beside_a_term(self, turns, at, marks, mode):
        split = {"— Partons, dit Luc.": (("S", "Partons,"), ("N", "dit Luc.")),
                 "— Tu viens ? demanda Marie.": (("S", "Tu viens ?"), ("N", "demanda Marie.")),
                 "— Non !": (("S", "Non !"),), "— Non.": (("S", "Non."),)}
        half = len(marks) // 2
        term, at = f"Il lut le mot {marks[:half]}fermé{marks[half:]} sur la porte.", at % (len(turns) + 1)
        parts = [split[turn] for turn in turns]
        rows = [row for part in (*parts[:at], (("N", term),), *parts[at:]) for row in part]
        source = "\n\n".join([*turns[:at], term, *turns[at:]])
        self.assertTrue(self.passes(source, rows, mode))
        for number, (kind, text) in enumerate(rows):
            wrong = [*rows[:number], ("N" if kind == "S" else "S", text), *rows[number + 1:]]
            if text != term and any(role == "S" for role, _ in wrong):
                self.assertFalse(self.passes(source, wrong, mode), wrong)


class RetoldReportingClauseTests(GateRowTests):
    """In Auto, the clause in a retold speech can be narration or a part of the speech (#3295, owner decision 2026-12-15)."""

    FIRST = "“I will tell you how the argument began."
    END = (("S", "Come inside,"), ("N", "I said. It was cold."))

    def get_told(self, turn):
        return f"“{turn} I put down the lantern.\n\n“Come inside,” I said. It was cold."

    def test_the_clause_can_have_either_role(self):
        for clause in ("came the reply.", "was his answer.", "said I.", "said the old man.", "replied my uncle.", "I said."):
            turn = f"Ready, {clause}"
            self.check(self.get_told(turn), modes=("auto",), before=[self.FIRST], right=[
                (("S", "Ready,"), ("N", clause), ("S", "I put down the lantern."), *self.END),
                (("S", f"{turn} I put down the lantern."), *self.END)])
        self.check(f"{self.FIRST}\n\n{self.get_told('Ready, came the reply.')}", modes=("auto",), right=[
            (("S", self.FIRST[1:]), ("S", "Ready,"), ("N", "came the reply."), ("S", "I put down the lantern."), *self.END)])

    def test_a_retold_turn_without_a_clause_is_speech(self):
        for rest in ("we went home.", "came the rain.", "was the end.", "said nothing more.", "I put on my hat."):
            turn = f"Ready, {rest}"
            self.check(self.get_told(turn), before=[self.FIRST], modes=("auto", "llm"),
                       right=[(("S", f"{turn} I put down the lantern."), *self.END)],
                       wrong=[(("S", "Ready,"), ("N", rest), ("S", "I put down the lantern."), *self.END)])

    def test_only_the_clause_itself_can_be_narration(self):
        self.check(self.get_told("Ready, came the reply."), modes=("auto",), before=[self.FIRST], wrong=[
            (("S", "Ready,"), ("N", "came the reply. I put down the lantern."), *self.END),
            (("N", "Ready,"), ("S", "came the reply. I put down the lantern."), *self.END),
            (("N", "Ready, came the reply."), ("S", "I put down the lantern."), *self.END)])
        self.check(self.get_told("Ready, said I."), modes=("auto",), before=[self.FIRST], wrong=[
            (("S", "Ready,"), ("N", "said I. I put down the lantern."), *self.END)])
        # Without a stop in front of it, the same words end a plain sentence.
        self.check(self.get_told("The word we sent was his answer."), modes=("auto",), before=[self.FIRST], wrong=[
            (("S", "The word we sent"), ("N", "was his answer."), ("S", "I put down the lantern."), *self.END)])
        # Inner quotation marks show which words are the turn.
        self.check(self.get_told("‘Ready,’ came the reply."), modes=("auto",), before=[self.FIRST], wrong=[
            (("S", "‘Ready,’"), ("N", "came the reply."), ("S", "I put down the lantern."), *self.END)])

    def test_a_clause_in_the_narration_stays_narration(self):
        self.check(f"{self.get_told('Ready, came the reply.')[:-1]}, said the old man.", modes=("auto",), before=[self.FIRST], right=[
            (("S", "Ready,"), ("N", "came the reply."), ("S", "I put down the lantern."), self.END[0],
             ("N", "I said. It was cold,"), ("N", "said the old man."))])

    def test_the_marks_decide_in_a_speech_that_ends_in_its_paragraph(self):
        self.check("“Stop, I said!” He left.", wrong=[(("S", "Stop,"), ("N", "I said!"), ("N", "He left."))])

    def test_the_rows_can_spell_the_book_in_another_way(self):
        rows = (("S", "R\u00e9ady,"), ("N", "came the reply."), ("S", "I put down the lantern."), *self.END)
        self.check(self.get_told("Re\u0301ady, came the reply."), modes=("auto",), before=[self.FIRST], right=[rows],
                   wrong=[(("N", "R\u00e9ady,"), *rows[1:])])
        # The other forms of the marks need the spelling of the book, and the clause a role of its own.
        rows = (("S", "Ready—"), ("N", "came the reply."), ("S", "I put down the lantern."),
                ("S", "Don't 'go' inside—come,"), ("N", "I said. It was “cold.”"))
        source = "“Ready—came the reply. I put down the lantern.\n\n“Don’t ‘go’ inside—come,” I said. It was “cold.”"
        self.check(source, modes=("auto",), before=[self.FIRST], right=[rows, (rows[0], ("S", rows[1][1]), *rows[2:])],
                   wrong=[(("N", "Ready—"), *rows[1:]), (*rows[:3], ("N", rows[3][1]), rows[4])])

    def test_the_run_and_the_resume_take_the_reply(self):
        rows = (("S", "Ready,"), ("N", "came the reply."), ("S", "I put down the lantern."), *self.END)
        self.check_run(self.get_told("Ready, came the reply."), rows, "auto", before=[(self.FIRST, (("S", self.FIRST[1:]),))])

    def test_the_other_modes_keep_the_marks(self):
        self.check(self.get_told("Ready, came the reply."), modes=("llm",), before=[self.FIRST], wrong=[
            (("S", "Ready,"), ("N", "came the reply."), ("S", "I put down the lantern."), *self.END)])


if __name__ == "__main__":
    unittest.main()
