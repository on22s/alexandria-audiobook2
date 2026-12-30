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
            for tail in ("that came from the guard's mouth.", "which echoed off the stairwell.",
                         "WHICH ECHOED OFF THE STAIRWELL."):
                self.assert_only("SPOKEN", lead, tail)

    def test_an_origin_without_a_medium_leaves_both_replies_open(self):
        for lead, tail in (
                ("I caught the", "that came from the bridge."),
                ("I caught the words", "that came from London."),
                ("Mara could make out the words", "that the clock said."),
                ("She made out the", "that said it all."),
                ("Through binoculars, Mara could make out the", "that came from the side of the van.")):
            for before, system, kind in itertools.product((False, True), (False, True), ("SPOKEN", "NARRATOR")):
                with self.subTest(lead=lead, before=before, system=system, kind=kind):
                    chunks, rows = get_split(("‘…", "?’"), lead, COMMAND, tail, kind, before=before)
                    self.assertEqual(ALL, get_verdicts(chunks, rows, system))

    def test_a_written_source_with_an_attachment_does_not_force_speech(self):
        for lead, tail in (
                ("I caught the words", "that came from the paper pinned above the hatch."),
                ("Mara could make out the words", "that came from the card stuck to the van.")):
            self.assertEqual("AMBIGUOUS", self.get_role(lead, tail))
            for before, system in itertools.product((False, True), repeat=2):
                with self.subTest(lead=lead, before=before, system=system):
                    chunks, rows = get_split(("‘…", "?’"), lead, COMMAND, tail, "NARRATOR", before=before)
                    self.assertEqual(ALL, get_verdicts(chunks, rows, system))

    def test_the_role_follows_who_said_the_words_or_where_they_came_from(self):
        for tail, role in (("that the captain had shouted.", "SPOKEN"), ("that she whispered.", "SPOKEN"),
                           ("that Mara said.", "SPOKEN"), ("that came from the captain.", "AMBIGUOUS"),
                           ("that everyone shouted.", "SPOKEN"), ("that someone shouted.", "SPOKEN"),
                           ("that SOMEBODY shouted.", "SPOKEN"), ("that the captain HAD shouted.", "SPOKEN"),
                           ("that came from the MEN.", "AMBIGUOUS"), ("that a note for guards said.", "AMBIGUOUS"),
                           ("that the captain shouted, but Mara did not move.", "SPOKEN"),
                           ("that the poster said.", "AMBIGUOUS"), ("that the old sign said in red paint.", "AMBIGUOUS"),
                           ("that came from a note the captain left.", "AMBIGUOUS"),
                           ("that the van said.", "AMBIGUOUS"), ("that asked for silence.", "AMBIGUOUS"),
                           ("that came from the faded ink.", "AMBIGUOUS"), ("that came from posters.", "AMBIGUOUS"),
                           ("that came from their throats.", "SPOKEN"), ("that came from the loudspeakers.", "SPOKEN")):
            for lead in ("I caught the", "Mara made out the words"):
                with self.subTest(lead=lead, tail=tail):
                    self.assertEqual(role, self.get_role(lead, tail))
        # The base takes the narrated reply here, and so must every path now.
        for system in (False, True):
            chunks, rows = get_split(("‘…", "?’"), "I caught the words", COMMAND, "that the poster said.", "NARRATOR")
            self.assertEqual(ALL, get_verdicts(chunks, rows, system))

    def test_a_colon_introduces_the_words_of_any_source(self):
        self.assertEqual("SPOKEN", self.get_role("I listened to the wind:", "and nodded."))
        self.assertIsNone(self.get_role("I listened to the wind", "and nodded."))

    def test_an_open_quote_leaves_the_role_of_the_next_one_alone(self):
        for kind, copied, system in itertools.product(("SPOKEN", "NARRATOR"), ("SPOKEN", "NARRATOR"), (False, True)):
            chunks = ["“…", f"?”\n\nI caught the “{COMMAND}” that came from the bridge. I copied the notice “Return!” twice."]
            rows = [[spoken("…")], [spoken("?"), *narrated("I caught the"), {"type": kind, "text": COMMAND},
                                    *narrated("that came from the bridge. I copied the notice"),
                                    {"type": copied, "text": "Return!"}, *narrated("twice.")]]
            with self.subTest(kind=kind, copied=copied, system=system):
                self.assertEqual(ALL if copied == "NARRATOR" else NONE, get_verdicts(chunks, rows, system))

    def test_a_negated_speech_relative_is_not_audible_evidence(self):
        for lead in ("I caught the phrase", "Mara made out the phrase"):
            for never in ("never", "NEVER"):
                with self.subTest(lead=lead, never=never):
                    self.assertEqual("AMBIGUOUS", self.get_role(lead, f"that he {never} said out loud."))

    def test_a_relative_needs_a_sound_event_bound_to_the_words(self):
        narrated_cases = (
            ("I caught the words", "that came from the paper pinned above the hatch."),
            ("I caught the words", "that the poster said."),
            ("I caught the phrase", "that he never said out loud."),
            ("By turning the letter toward the lamp, Mara made out the words", "that came from the captain."),
            ("Mara made out the words", "that the captain said had been printed on the card."),
            ("Mara made out the words", "that the captain said in his letter."),
            ("I caught the words", "that Mara heard of as a child."),
            ("I caught the words", "that Mara listened for every night."),
            ("Mara made out the words", "that came from the mouth of the cave."),
            ("Mara made out the words", "that the captain said he had painted there."),
            ("Mara made out the words", "that Tom asked me to copy."),
            ("I caught the words", "that Mara heard about later."),
            ("Mara made out the words", "that the captain replied by letter."),
        )
        spoken_tails = (
            "which echoed off the stairwell.",
            "that came from the guard's mouth.",
            "that the captain had shouted.",
            "that he quietly whispered.",
            "that he and his sister whispered.",
            "that Mara heard over the radio.",
            "that the captain said on the radio.",
            "that he whispered that morning.",
            "that the captain shouted. Nobody moved.",
            "that he whispered in a hushed voice.",
        )
        cuts = (("‘…", "?’"), ("“…", "?”"))
        for cut, before, system in itertools.product(cuts, (False, True), (False, True)):
            for lead, tail in narrated_cases:
                with self.subTest(cut=cut, before=before, system=system, lead=lead, tail=tail):
                    chunks, rows = get_split(cut, lead, COMMAND, tail, "NARRATOR", before=before)
                    self.assertEqual(ALL, get_verdicts(chunks, rows, system))
            for tail, kind in itertools.product(spoken_tails, ("SPOKEN", "NARRATOR")):
                with self.subTest(cut=cut, before=before, system=system, kind=kind, tail=tail):
                    chunks, rows = get_split(cut, "I caught the words", COMMAND, tail, kind, before=before)
                    self.assertEqual(ALL if kind == "SPOKEN" else NONE, get_verdicts(chunks, rows, system))

    def test_the_words_belong_to_the_verb_that_sounds_them(self):
        for tail in ("that Mara said she had written.", "that he said the old crew had painted.", "that Mara said Tom wrote.",
                     "that he asked whether the crew had painted.", "that he asked if she wrote.",
                     "that Mara heard had been painted there.", "that he had asked her to write down.",
                     "that the captain said to copy.", "that Tom asked me to read.", "that Tom asked\nme to read.",
                     "that Mara asked for.", "that Mara asked about.", "that Mara hears of.", "that he listens for.",
                     "that he said to Mara in his letter.", "that he said on the page.", "that he said through the note.",
                     "that he answered in writing.", "that he answered in red ink.", "that he and the poster said.",
                     "that he said on Mr. Page's boat in his letter.", "that he didn't shout."):
            with self.subTest(tail=tail):
                self.assertEqual("AMBIGUOUS", self.get_role("I caught the words", tail))
        for tail in ("that he whispered to her.", "that he shouted to the crew.", "that he said about the note.",
                     "that he said of the note.", "that he shouted for the crew.", "that he shouted each time he passed.",
                     "that he shouted that morning when he was late.", "that he whispered again in a raised voice.",
                     "that he said, and the crew painted the van.", "that he whispered. The crew had painted the van.",
                     "that he shouted, and Mara put it in the letter.", "that he had quietly whispered.",
                     "that came from the captain's lips. He never moved.", "that came from the RADIO.",
                     "that came from his lips at the end of the watch."):
            with self.subTest(tail=tail):
                self.assertEqual("SPOKEN", self.get_role("I caught the words", tail))

    def get_role(self, lead, tail):
        text = f"{lead} “{COMMAND}” {tail}"
        start = text.index("“")
        return lara_pause_readings._get_governing_verb_role(text, start, text.index("”"))

    def test_the_verb_alone_proves_no_sound(self):
        for lead in ("I caught the", "Mara could make out the"):
            for tail in ("that came from the sign.", "that came from the back page.", "that was printed on the sign.",
                         "that was painted on the wall."):
                with self.subTest(lead=lead, tail=tail):
                    self.assertEqual("AMBIGUOUS", self.get_role(lead, tail))
            for tail in ("on the wall.", "twice.", "and turned.", "without turning."):
                with self.subTest(lead=lead, tail=tail):
                    self.assertIsNone(self.get_role(lead, tail))
        self.assertIsNone(self.get_role("I heard the words", "that were printed on the card."))
        for lead in ("I never caught the", "She recaught the", "She could not make out the", "She made up the", "He made the",
                     "Mara made out the notice", "I caught the sign"):
            with self.subTest(lead=lead):
                self.assertIsNone(self.get_role(lead, "that came from the bridge."))

    def test_a_cry_is_a_sound_by_itself(self):
        for lead in ("Mara caught the cry", "Mara made out the shouts",
                     "Mara caught the muffled cry", "Mara made out the distant shouts"):
            self.assertEqual("SPOKEN", self.get_role(lead, "twice."))

    def test_a_clause_can_say_that_somebody_uttered_the_words(self):
        for lead in ("I caught the", "Mara could make out the"):
            self.assertEqual("SPOKEN", self.get_role(lead, "that somebody shouted."))

    def test_a_copied_notice_stays_narration_beside_the_new_verbs(self):
        for lead in ("She caught and copied the notice", "He made out the sign and copied the notice"):
            self.assert_only("NARRATOR", lead, "twice.")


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
