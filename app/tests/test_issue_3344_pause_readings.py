"""Quotes beside a pause that a chunk edge cuts: shared rows, hearing verbs, blank chunks and guillemet directions.

#3344, #3354, #3355, #3457, and the reply of #3325 that is refused already. All text is synthetic.
"""
import itertools
import unittest

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import lara_pause_readings
import pass_quality as pq
import three_pass_generate as worker
from tests.test_issue_3358_split_pause_roles import (
    ALL,
    NONE,
    get_params,
    get_split,
    get_verdicts,
    narrated,
    spoken,
)

COMMAND = "Close the hatch! Start the pumps!"
PAUSES = ("…", "…!", "?…", "— …", "...?")


def get_live(chunks, rows, target, system=False):
    """-> does the live gate take `rows` for `chunks[target]`?"""
    analysis = list(pq.iter_chunk_quote_analyses(chunks))[target]
    return worker.validate_segment_for_params(chunks[target], rows, get_params(system), analysis)["passed"]


def get_shared(closed, half, gap, after, keep):
    """-> (chunks, build): a closed single pause beside the half of a cut one. `build(rows)` is the whole reply."""
    first, last = half
    if after:
        chunks = [f"He waited. ‘{first}", f"{last}’{gap}‘{closed}’ he said."]
        mine = [last + ("’" if keep else ""), closed]
        return chunks, mine, lambda rows: [[*narrated("He waited."), spoken(first)], [*rows, *narrated("he said.")]]
    chunks = [f"He waited. ‘{closed}’{gap}‘{first}", f"{last}’ He left."]
    mine = [closed, ("‘" if keep else "") + first]
    return chunks, mine, lambda rows: [[*narrated("He waited."), *rows], [spoken(last), *narrated("He left.")]]


class SharedPauseRowTests(unittest.TestCase):
    """#3344: a cut single-quoted pause and the closed one beside it can share a spoken row, as in double quotes."""

    @example(closed="…!", half=("…", "?"), gap=" ", after=False, keep=False, join=" ", system=False)
    @example(closed="…!", half=("?", "…"), gap="", after=True, keep=True, join="", system=True)
    @example(closed="— …", half=("…", "?"), gap="\n\n", after=False, keep=True, join="  ", system=False)
    @given(closed=st.sampled_from(PAUSES), half=st.sampled_from((("…", "?"), ("?", "…"), ("...", "!"))),
           gap=st.sampled_from((" ", "", "\n\n")), after=st.booleans(), keep=st.booleans(),
           join=st.sampled_from((" ", "", "  ")), system=st.booleans())
    def test_the_shared_row_passes_on_every_path(self, closed, half, gap, after, keep, join, system):
        chunks, mine, build = get_shared(closed, half, gap, after, keep)
        text = join.join(mine)
        self.assertEqual(ALL, get_verdicts(chunks, build([spoken(text)]), system))
        self.assertEqual(ALL, get_verdicts(chunks, build([spoken(part) for part in mine]), system))
        # The role still counts for each half of the row, and so does every mark in its order.
        for rows in (narrated(text), [*narrated(mine[0]), spoken(mine[1])], [spoken(mine[0]), *narrated(mine[1])],
                     [spoken(mine[0])], [spoken(mine[1])], [spoken(text + "…")], [spoken("!" + text)]):
            self.assertEqual(NONE, get_verdicts(chunks, build(rows), system), rows)

    def test_a_row_can_hold_a_longer_run_that_the_edge_cuts(self):
        for system in (False, True):
            for chunks, rows, last in (
                    (["He waited. ‘…!’ ‘…’ ‘…", "?’ He left."], (["…! … …"], ["…!", "… …"], ["…! …", "…"]), False),
                    (["He waited. ‘…", "?’ ‘…!’ ‘…’ he said."], (["? …! …"], ["?", "…! …"], ["? …!", "…"]), True)):
                for texts in rows:
                    turn = [spoken(text) for text in texts]
                    batches = ([[*narrated("He waited."), spoken("…")], [*turn, *narrated("he said.")]] if last
                               else [[*narrated("He waited."), *turn], [spoken("?"), *narrated("He left.")]])
                    with self.subTest(chunks=chunks, texts=texts, system=system):
                        self.assertEqual(ALL, get_verdicts(chunks, batches, system))

    def test_only_pauses_with_nothing_between_them_share_a_row(self):
        for left, texts in (("‘Go!’ ‘…", "Go! …"), ("‘…!’ he said. ‘…", "…! …"), ("‘…!’ — ‘…", "…! …"),
                            ("‘…!’ — ‘…", "…! — …"), ("‘…!’ ‘Go…", "…! Go…")):
            chunks = [f"He waited. {left}", "?’ He left."]
            for system in (False, True):
                with self.subTest(left=left, texts=texts, system=system):
                    self.assertEqual(NONE, get_verdicts(
                        chunks, [[*narrated("He waited."), spoken(texts)], [spoken("?"), *narrated("He left.")]], system))

    def test_a_closed_pause_drops_its_own_marks_in_a_shared_row(self):
        # The live gate refuses these spellings in double quotes as well.
        for quote in ("‘’", "“”"):
            closed = f"{quote[0]}…!{quote[1]}"
            for target, chunks, texts in (
                    (0, [f"He waited. {closed} ‘…", "?’ He left."], (f"{closed} ‘…", f"{closed} …")),
                    (1, ["He waited. ‘…", f"?’ {closed} he said."], (f"?’ {closed}", f"? {closed}"))):
                for text, system in itertools.product(texts, (False, True)):
                    rows = [spoken(text), *narrated("he said.")] if target else [*narrated("He waited."), spoken(text)]
                    with self.subTest(chunks=chunks, text=text, system=system):
                        self.assertFalse(get_live(chunks, rows, target, system))

    def test_a_row_that_cannot_be_read_is_refused(self):
        for target, chunks in ((0, ["He waited. ‘…!’ ‘…", "?’ He left."]), (1, ["He waited. ‘…", "?’ ‘…!’ he said."])):
            for row in ("a string", None, {"type": "SPOKEN"}, {"type": "SPOKEN", "text": None}, {"text": "…! …"}):
                for rows in ([row], [*narrated("He waited."), row], [spoken("?"), row]):
                    with self.subTest(target=target, rows=rows):
                        self.assertFalse(get_live(chunks, rows, target))

    def test_only_the_space_between_the_pauses_is_free(self):
        last = [spoken("?"), *narrated("He left.")]
        for system in (False, True):
            for text, verdict in (("…! — …", ALL), ("…!— …", ALL), ("…! —…", NONE), ("…!—…", NONE)):
                with self.subTest(text=text, system=system):
                    self.assertEqual(verdict, get_verdicts(
                        ["He waited. ‘…!’ ‘— …", "?’ He left."], [[*narrated("He waited."), spoken(text)], last], system))

    def test_a_cut_further_on_does_not_join_two_closed_pauses(self):
        chunks, last = ["‘…!’ ‘…?’ he said. ‘…", "?’ He left."], [spoken("?"), *narrated("He left.")]
        for system in (False, True):
            for pair, verdict in (([spoken("…!"), spoken("…?")], ALL), ([spoken("…! …?")], NONE)):
                with self.subTest(pair=pair, system=system):
                    self.assertEqual(verdict, get_verdicts(
                        chunks, [[*pair, *narrated("he said."), spoken("…")], last], system))

    def test_a_system_row_still_needs_the_marks_of_the_source(self):
        chunks, last = ["He waited. ‘…!’ ‘…", "?’ He left."], [spoken("?"), *narrated("He left.")]
        for text, verdict in (("‘…!’ ‘…", ALL), ("…!…", NONE), ("…! …", NONE)):
            rows = [*narrated("He waited."), {"type": "SYSTEM", "text": text}]
            with self.subTest(text=text):
                self.assertEqual(NONE, get_verdicts(chunks, [rows, last], False))
                self.assertEqual(verdict, get_verdicts(chunks, [rows, last], True))


class HearingVerbTests(unittest.TestCase):
    """#3354: `caught` and `made out` are hearing verbs where the sentence says that the words made a sound."""

    def assert_only(self, role, lead, tail):
        for before, system in itertools.product((False, True), (False, True)):
            for kind in ("SPOKEN", "NARRATOR"):
                with self.subTest(lead=lead, tail=tail, kind=kind, before=before, system=system):
                    chunks, batches = get_split(("‘…", "?’"), lead, COMMAND, tail, kind, before=before)
                    self.assertEqual(ALL if kind == role else NONE, get_verdicts(chunks, batches, system))

    def test_a_command_that_somebody_caught_or_made_out_is_speech(self):
        for lead in ("I caught the", "He catches the", "Mara could make out the", "She made out the",
                     "They were making out the"):
            for tail in ("that came from the bridge.", "which echoed off the stairwell."):
                self.assert_only("SPOKEN", lead, tail)

    def get_role(self, lead, tail):
        text = f"{lead} “{COMMAND}” {tail}"
        start = text.index("“")
        return lara_pause_readings._get_governing_verb_role(text, start, text.index("”"))

    def test_the_verb_alone_proves_no_sound(self):
        for lead in ("I caught the", "Mara could make out the"):
            for tail in ("that came from the sign.", "that came from the back page.", "that was printed on the sign.",
                         "that was painted on the wall.", "on the wall.", "twice.", "and turned."):
                with self.subTest(lead=lead, tail=tail):
                    self.assertIsNone(self.get_role(lead, tail))
        for lead in ("I never caught the", "She recaught the", "She could not make out the", "She made up the", "He made the",
                     "Mara made out the notice", "I caught the sign"):
            with self.subTest(lead=lead):
                self.assertIsNone(self.get_role(lead, "that came from the bridge."))

    def test_a_cry_is_a_sound_by_itself(self):
        for lead in ("Mara caught the cry", "Mara made out the shouts"):
            self.assertEqual("SPOKEN", self.get_role(lead, "twice."))

    def test_a_clause_can_say_that_somebody_uttered_the_words(self):
        for lead in ("I caught the", "Mara could make out the"):
            self.assertEqual("SPOKEN", self.get_role(lead, "that somebody shouted."))

    def test_a_copied_notice_stays_narration_beside_the_new_verbs(self):
        for lead in ("She caught and copied the notice", "He made out the sign and copied the notice"):
            self.assert_only("NARRATOR", lead, "twice.")


class BlankNeighbourTests(unittest.TestCase):
    """#3457: speech can cross a blank chunk, so the chunk before it gives an elided-looking word no certain reading."""

    def test_a_blank_neighbour_may_carry_speech(self):
        bounds = lara_pause_readings._get_pause_bounds
        text = "Give ‘em a hand."
        for blank in (" ", "\n", " \n ", "\t"):
            with self.subTest(blank=blank):
                self.assertEqual((False, True), bounds("", text, blank))
                self.assertEqual((False, True), bounds("", text + "\n\n", blank))
                self.assertEqual((True, False), bounds(blank, text, ""))
        # A blank chunk that ends a paragraph still ends it. Speech can open again behind it.
        self.assertEqual((False, True), bounds("", text, "\n\n"))
        self.assertEqual((False, False), bounds("\n\n", text, ""))

    def test_the_live_gate_takes_the_same_replies_with_and_without_the_blank_chunk(self):
        # Counted resume refuses every plan with a blank chunk, also one of plain narration, so only the live gate can agree.
        for lead, start in (("he shouted", "em lads are coming up the lane."), ("He stammered", "n no, not now.")):
            for body, blank, system in itertools.product(("…?", "— …"), ("   ", " \n ", "\n\n"), (False, True)):
                head = f"{lead} ‘{start} She asked"
                chunk, end = f"{head} ‘{body}’ and left", "and that was all.’ He nodded."
                for rows in ([*narrated(lead), spoken(f"{start} She asked ‘{body}’ and left")],
                             [*narrated(head), spoken(body), *narrated("and left")], narrated(chunk)):
                    with self.subTest(chunk=chunk, blank=blank, rows=rows, system=system):
                        self.assertTrue(get_live([chunk, end], rows, 0, system))
                        self.assertTrue(get_live([chunk, blank, end], rows, 0, system))


class GuillemetDirectionTests(unittest.TestCase):
    """#3355: each guillemet pair has its own direction, also beside a cut pause that points the other way."""

    LEADS = (("Tess heard the gate swing and copied the label", "that covered the switch.", "NARRATOR"),
             ("Tess heard the", "that came from the bridge.", "SPOKEN"))

    def test_the_verb_decides_in_both_directions_at_both_edges(self):
        for cut, pair, before, system in itertools.product(
                (("«…", "！»"), ("»…", "！«")), ("«»", "»«"), (False, True), (False, True)):
            for lead, tail, role in self.LEADS:
                for kind in ("SPOKEN", "NARRATOR"):
                    with self.subTest(cut=cut, pair=pair, before=before, lead=lead, kind=kind, system=system):
                        chunks, batches = get_split(cut, lead, "Lock the windows!", tail, kind, pair=pair, before=before)
                        self.assertEqual(ALL if kind == role else NONE, get_verdicts(chunks, batches, system))

    def test_the_cut_pause_itself_stays_speech(self):
        lead, tail, role = self.LEADS[0]
        for cut, pair in ((("«…", "！»"), "»«"), (("»…", "！«"), "«»")):
            chunks, batches = get_split(cut, lead, "Lock the windows!", tail, role, pair=pair, before=True)
            batches[0][-1] = narrated("…")[0]
            for system in (False, True):
                self.assertEqual(NONE, get_verdicts(chunks, batches, system))

    def test_one_mark_cannot_close_one_pause_and_open_the_next(self):
        # `»` would close `«…！»` and open `»…？«`.
        for chunks in (["«…", "！» …", "？«"], ["»…", "！« …", "？»"]):
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
            self.assertIsNone(analysis.get("auto_quote_spans"))
            self.assertIsNone(analysis.get("auto_quote_pauses"))

    def test_a_later_speech_of_the_same_direction_is_no_part_of_the_pause(self):
        lead, tail, _ = self.LEADS[0]
        for before, system in itertools.product((False, True), (False, True)):
            for kind in ("SPOKEN", "NARRATOR"):
                line = [*narrated(lead), {"type": kind, "text": "Lock the windows!"}, *narrated(tail)]
                speech = [spoken("Stop!"), *narrated("she said.")]
                text = f"{lead} »Lock the windows!« {tail} »Stop!« she said."
                chunks = [f"{text}\n\n«…", "！»"] if before else ["«…", f"！»\n\n{text}"]
                batches = ([[*line, *speech, spoken("…")], [spoken("！")]] if before
                           else [[spoken("…")], [spoken("！"), *line, *speech]])
                with self.subTest(before=before, kind=kind, system=system):
                    self.assertEqual(ALL if kind == "NARRATOR" else NONE, get_verdicts(chunks, batches, system))


class InventedPauseRowTests(unittest.TestCase):
    """#3325: an invented spoken row does not stand in for a pause that the reply narrates."""

    def test_the_pause_is_bound_at_its_own_place(self):
        chunks = ["He waited. “…?” she asked."]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*narrated("He waited."), spoken("…?"), *narrated("she asked.")]], system))
            for text in ("…", "…?"):
                self.assertEqual(NONE, get_verdicts(
                    chunks, [[spoken(text), *narrated("He waited. …? she asked.")]], system))


if __name__ == "__main__":
    unittest.main()
