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

        # The later transitions in the run must also work in the positional walk.
        lead = "He stopped."
        text = lead + " ‘…!’ ‘…?’ ‘…"
        start = len(lead) + 1
        spans = [(start, start + 3, "SPOKEN"), (start + 5, start + 8, "SPOKEN"),
                 (start + 10, len(text), "SPOKEN")]
        for system in (False, True):
            with self.subTest(system=system):
                self.assertEqual((2, None), pq._walk_auto_quote_rows(
                    text, [*narrated(lead), spoken("…! …? …")], spans, 0, model_system=system))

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
        last = [spoken("?"), *narrated("He left.")]
        for lead, system in itertools.product(("", "He waited."), (False, True)):
            chunks = [f"{lead} ‘…!’ ‘…?’ he said. ‘…".strip(), "?’ He left."]
            for pair, verdict in (([spoken("…!"), spoken("…?")], ALL), ([spoken("…! …?")], NONE)):
                with self.subTest(lead=lead, pair=pair, system=system):
                    self.assertEqual(verdict, get_verdicts(
                        chunks, [[*narrated(lead), *pair, *narrated("he said."), spoken("…")], last], system))
        # Only the run at the cut shares a row. The pause before it is a run of its own.
        chunks = ["He waited. ‘…!’ he said. ‘…?’ ‘…", "?’ He left."]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*narrated("He waited."), spoken("…!"), *narrated("he said."), spoken("…? …")], last], system))

    def test_a_row_without_a_shared_pause_keeps_the_space_of_the_source(self):
        text, spans = "He saw … it. “Go … now!”", [(13, 23, "SPOKEN")]
        for narration, speech, end in (("He saw … it.", "Go … now!", (2, None)), ("He saw… it.", "Go … now!", (None, (0, 7))),
                                       ("He saw … it.", "Go… now!", (None, (1, 17)))):
            with self.subTest(narration=narration, speech=speech):
                self.assertEqual(end, pq._walk_auto_quote_rows(text, [*narrated(narration), spoken(speech)], spans, 0))

    def test_a_system_row_still_needs_the_marks_of_the_source(self):
        chunks, last = ["He waited. ‘…!’ ‘…", "?’ He left."], [spoken("?"), *narrated("He left.")]
        for text, verdict in (("‘…!’ ‘…", ALL), ("…!…", NONE), ("…! …", NONE)):
            rows = [*narrated("He waited."), {"type": "SYSTEM", "text": text}]
            with self.subTest(text=text):
                self.assertEqual(NONE, get_verdicts(chunks, [rows, last], False))
                self.assertEqual(verdict, get_verdicts(chunks, [rows, last], True))


class HearingVerbTests(unittest.TestCase):
    """#3354: a command that somebody caught or made out can be speech, and a text that somebody made out can be narration.

    `caught` and `made out` can mean eyes or ears. Only an object that is a cry proves ears (`caught the cry “…”`), unless
    the text behind the quote says that it was painted or never spoken. A relative clause proves nothing. Words can echo off
    a stairwell or in a mind, and English can put a letter, a report, a doubt or a correction behind a speaker or an origin.
    Guessing that grammar with patterns failed four times. So all these clauses stay "AMBIGUOUS": both replies pass, and the
    model decides. Without such a clause the quote keeps the reading that it has without the two verbs.
    """

    OPEN = (
        # Speakers and origins, heard or read
        "that came from the bridge.", "THAT CAME FROM THE BRIDGE.", "that came from London.", "that came from the captain.",
        "that came from the mouth of the guard.", "that came from the mouth of the cave.", "that came from the radio.",
        "that the guard shouted by the wall.", "that she whispered.", "that the captain said on the radio.",
        "THAT MARA HEARD OVER THE RADIO.", "that he shouted to copy the radio operator.",
        # Texts
        "that came from posters.", "that came from the paper pinned above the hatch.", "that was printed on the sign.",
        "THAT WAS PRINTED ON THE SIGN.", "that the poster said.", "that the captain said in that letter.",
        "that she said in a signed and dated letter.", "that he said at the foot of the page.", "that he said via telegram.",
        # Reports about the words
        "that the guard said the sign reads.", "that the captain said had been printed on the card.",
        "that Tom said Mara should copy.", "that Tom asked, rather timidly, for the printer to copy.",
        "that Mara heard of as a child.", "that was heard of as a child.",
        # Doubts and corrections
        "that he almost said.", "that he never said out loud.", "that he didn't shout.",
        "that the captain said, or rather never said, out loud.", "which, to my knowledge, nobody spoke.",
        "that, to my knowledge, the captain said.",
        # Sounds, in a room or in a mind
        "which echoed off the stairwell.", "WHICH ECHOED OFF THE STAIRWELL.", "that rang out.", "that almost rang out.",
        "which rang out from a room that nobody could see.", "which rang out after the engine did not start.",
        "which echoed loudly off the steel walls.", "which echoed, word for word, the old motto.",
        "which echoed back the old motto.", "that echoed the old motto.", "which echoed in her mind.",
        "that echoed through his letters.", "that was shouted.",
    )

    def get_role(self, lead, tail):
        text = f"{lead} “{COMMAND}” {tail}"
        start = text.index("“")
        return lara_pause_readings._get_governing_verb_role(text, start, text.index("”"))

    def assert_verdicts(self, roles, lead, tail):
        """Every path takes the quoted words in each of `roles` and in no other role."""
        for cut, before, system, kind in itertools.product(
                (("‘…", "?’"), ("“…", "?”")), (False, True), (False, True), ("SPOKEN", "NARRATOR")):
            with self.subTest(lead=lead, tail=tail, cut=cut, before=before, system=system, kind=kind):
                chunks, rows = get_split(cut, lead, COMMAND, tail, kind, before=before)
                self.assertEqual(ALL if kind in roles else NONE, get_verdicts(chunks, rows, system))

    def test_a_cry_is_speech_by_itself(self):
        for lead, tail in (("Mara caught the cry", "twice."), ("Mara made out the shouts", "that came from the bridge."),
                           ("Mara caught the muffled CRY", "on deck."), ("I made out the muffled shouts", "across the yard."),
                           ("He catches the cry", "and copied the card."),
                           ("I caught the cry", "then wrote it down."),
                           ("I caught the cry", ", then copied it down."),
                           ("I caught the cry", ", copied it down, and left."),
                           ("I caught the cry", "that rang out though nobody answered."),
                           ("I caught the cry", "that nobody could mistake for the wind."),
                           ("I caught the cry", "that nobody answered."),
                           # A new sentence and a new paragraph
                           ("Mara caught the cry", "Printed orders lay on the desk."),
                           ("Mara caught the cry", "\n\nPrinted orders lay on the desk."),
                           ("Mara caught the cry", "\n\nprinted orders lay on the desk.")):
            self.assert_verdicts(("SPOKEN",), lead, tail)
        # Only the clause itself can deny the cry. `without` denies nothing here.
        for tail in ("that rang out. Nobody moved.", "that rang out, but nobody moved.", "that rang out without warning.",
                     "that rang out from a room that nobody could see.", "and nobody moved.", "never to be forgotten.",
                     "that rang out, but nobody spoke.", "THAT RANG OUT THOUGH NOBODY SPOKE.", "that rang out if nobody spoke.",
                     "in a hall where nobody spoke.", "that he gave without speaking.", "that nobody stopped shouting.",
                     "that nobody replied to.", "that nobody rejoined.", "that nobody retorted.",
                     # A later action of the listener
                     "then copied the card.", ", copying the card.", ", copied them down, and left."):
            with self.subTest(tail=tail):
                self.assertEqual("SPOKEN", self.get_role("Mara caught the cry", tail))

    def test_a_painted_or_denied_cry_leaves_the_role_to_the_reply(self):
        for lead, tail in (("Mara made out the shouts", "that were painted on the wall."),
                           ("Mara made out the shouts", "painted on the wall."),
                           ("Mara made out the oath", "that nobody spoke."),
                           ("Mara made out the cries", "that, despite the message, nobody ever uttered."),
                           ("Mara made out the cry", "that was not, in fact, ever spoken.")):
            self.assert_verdicts(("SPOKEN", "NARRATOR"), lead, tail)
        for tail in ("PAINTED ON THE WALL.", ", printed on the card.", "hastily written on the wall.", "THAT NOBODY SPOKE.",
                     "which he didn’t speak.", ", which Mr. Page never spoke.", "rewritten on the wall.",
                     "that, to my knowledge, were painted on the wall.", "that never rang out.", "that nobody heard.",
                     "that nobody shouted.", "that nobody voiced.", "THAT NOBODY HAD EVER SPOKEN.", "that nobody really spoke.",
                     "that nobody even spoke.", "that they never do speak.", "that she never does speak.",
                     "that he never did speak.", "that should never be spoken.", "that was not being spoken.",
                     "that had never even been spoken."):
            with self.subTest(tail=tail):
                self.assertEqual("AMBIGUOUS", self.get_role("Mara caught the cry", tail))

    def test_a_relative_clause_leaves_the_role_to_the_reply(self):
        for tail in self.OPEN:
            for lead in ("I caught the", "He catches the words", "Mara could make out the phrase", "Mara made out the"):
                with self.subTest(lead=lead, tail=tail):
                    self.assertEqual("AMBIGUOUS", self.get_role(lead, tail))
            self.assert_verdicts(("SPOKEN", "NARRATOR"), "I caught the", tail)

    def test_the_lead_cannot_settle_an_open_clause(self):
        for lead, tail in (("Through binoculars, Mara could make out the", "that came from the side of the van."),
                           ("By turning the letter toward the lamp, Mara made out the words", "that came from the captain.")):
            self.assert_verdicts(("SPOKEN", "NARRATOR"), lead, tail)

    def test_a_clause_that_denies_the_words_leaves_the_role_to_the_reply(self):
        for tail in ("that nobody believed.", "THAT NOBODY BELIEVED.", "which Mr. Page never believed.",
                     "that made sense without a key."):
            with self.subTest(tail=tail):
                self.assertEqual("AMBIGUOUS", self.get_role("I caught the words", tail))

    def test_without_such_a_clause_the_two_verbs_change_nothing(self):
        for lead in ("I caught the", "Mara could make out the words"):
            for tail in ("on the wall.", "twice.", "and turned.", "without turning.", "that hung on the wall.",
                         "printed on the card.", "that hung on the wall. Nobody moved.", "that hung there, but nobody moved."):
                with self.subTest(lead=lead, tail=tail):
                    self.assertIsNone(self.get_role(lead, tail))
        for lead in ("I never caught the", "She recaught the", "She could not make out the", "She made up the", "He made the",
                     "Mara made out the notice", "I caught the notice", "I caught the sign"):
            for tail in ("that came from the bridge.", "that rang out.", "that was printed on the card."):
                with self.subTest(lead=lead, tail=tail):
                    self.assertIsNone(self.get_role(lead, tail))

    def test_heard_and_copied_words_keep_their_role(self):
        for tail in ("that came from the bridge.", "that the captain said.", "that rang out.", "on the wall."):
            for lead, role in (("I heard the words", "SPOKEN"), ("I overheard the words", "SPOKEN"),
                               ("I listened to the words", "SPOKEN")):
                with self.subTest(lead=lead, tail=tail):
                    self.assertEqual(role, self.get_role(lead, tail))
        self.assertIsNone(self.get_role("I heard the words", "that were printed on the card."))
        self.assertEqual("SPOKEN", self.get_role("I listened to the wind:", "and nodded."))
        self.assertIsNone(self.get_role("I listened to the wind", "and nodded."))
        for lead in ("I copied the notice", "She caught and copied the notice", "He made out the sign and copied the notice"):
            self.assert_verdicts(("NARRATOR",), lead, "twice.")

    def test_an_open_quote_leaves_the_role_of_the_next_one_alone(self):
        for kind, copied, system in itertools.product(("SPOKEN", "NARRATOR"), ("SPOKEN", "NARRATOR"), (False, True)):
            chunks = ["“…", f"?”\n\nI caught the “{COMMAND}” that came from the bridge. I copied the notice “Return!” twice."]
            rows = [[spoken("…")], [spoken("?"), *narrated("I caught the"), {"type": kind, "text": COMMAND},
                                    *narrated("that came from the bridge. I copied the notice"),
                                    {"type": copied, "text": "Return!"}, *narrated("twice.")]]
            with self.subTest(kind=kind, copied=copied, system=system):
                self.assertEqual(ALL if copied == "NARRATOR" else NONE, get_verdicts(chunks, rows, system))


class BlankNeighbourTests(unittest.TestCase):
    """A blank chunk alone supplies no evidence that an open speech continues."""

    def test_a_blank_neighbour_supplies_no_evidence_of_speech(self):
        bounds = lara_pause_readings._get_pause_bounds
        text = "Give ‘em a hand."
        for blank in ("", " ", "\n", " \n ", "\t", "\n\n"):
            with self.subTest(blank=blank):
                self.assertEqual((False, False), bounds("", text, blank))
                self.assertEqual((False, False), bounds("", text + "\n\n", blank))
                self.assertEqual((False, False), bounds(blank, text, ""))

    def test_a_blank_with_no_closer_cannot_erase_the_pause(self):
        head, tail = "he shouted ‘em lads are coming up the lane. She asked", "and left"
        chunk = f"{head} ‘…?’ {tail}"
        for blank, system in itertools.product(("", "   ", " \n ", "\n\n"), (False, True)):
            with self.subTest(blank=blank, system=system):
                end = "Nothing more happened.\n\nNo one moved."
                chunks = [chunk, blank, end]
                literal = narrated(chunk)
                with_pause = [*narrated(head), spoken("…?"), *narrated(tail)]
                saved_tail = [[{"type": "NARRATOR", "text": blank}], narrated(end)]
                self.assertFalse(get_live(chunks, literal, 0, system))
                self.assertTrue(get_live(chunks, with_pause, 0, system))
                self.assertEqual(NONE, get_verdicts(chunks, [literal, *saved_tail], system))
                if blank:
                    self.assertEqual((False, True, True, True),
                                     get_verdicts(chunks, [with_pause, *saved_tail], system))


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

        # A chunk can have both a restored prefix and a trailing cut.
        lead, words, tail = "Tess copied the label", "Lock the windows!", "that covered the brown switch."
        chunks = ["«…", f"！»\n\n{lead} »{words}« {tail}\n\n«…", "！»"]
        for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
            with self.subTest(system=system, kind=kind):
                batches = [[spoken("…")], [spoken("！"), *narrated(lead), {"type": kind, "text": words},
                                          *narrated(tail), spoken("…")], [spoken("！")]]
                self.assertEqual(ALL if kind == "NARRATOR" else NONE, get_verdicts(chunks, batches, system))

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
