"""The quotation beside a pause that a chunk edge cuts has one role: live, on both resume checks and in recovery (#3358)."""
import itertools
import unittest

from fastapi import HTTPException
import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import lara_pause_readings
import pass_quality as pq
import roxy_checkpoint_prefix
import three_pass_generate as worker
from generate_script import LLMGenParams
from routers import script

CUTS = (("‘…", "?’"), ("“...", "?”"), ('"…', '?"'), ("「…", "？」"))
PAIRS = ("“”", '""', "「」")
ALL, NONE = (True,) * 4, (False,) * 4


def narrated(*texts):
    return [{"type": "NARRATOR", "text": text} for text in texts if text]


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def get_params(system=False):
    params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
    params.auto_quote_roles = worker.get_auto_quote_policy(worker.AUTO_QUOTE_CUT_PLAN)
    params.model_system = system
    return params


def get_decisions(chunks, system=False):
    return [resolution for _, resolution, _ in worker.get_step1_quote_decisions(chunks, get_params(system))]


def get_verdicts(chunks, batches, system=False):
    """-> does (the live gate, the exact resume, the counted resume, the recovery route) take these rows?"""
    params = get_params(system)
    live = all(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"]
               for chunk, rows, analysis in zip(chunks, batches, pq.iter_chunk_quote_analyses(chunks), strict=True))
    decisions = get_decisions(chunks, system)
    saved, counts = sum(batches, []), [len(rows) for rows in batches]
    resolutions = [decision or "clean" for decision in decisions]
    options = dict(auto_quote_roles=True, model_system=system)
    exact = pq.is_completed_prefix_matching(saved, chunks, len(chunks), **options)
    counted = pq.is_completed_prefix_matching(
        saved, chunks, len(chunks), segment_controls=params, quote_resolutions=decisions, resolutions=resolutions,
        segment_chunk_counts=counts, **options)
    records = [{"text": chunk} for chunk in chunks]
    spec = dict(chunk_digests=worker.get_segment_chunk_digests(records), params=vars(params),
                **worker.get_saved_plan_fields(worker.NATIVE_AUTO_QUOTE_PLAN, params=params))
    try:
        script._get_verified_checkpoint_cut(
            dict(stage="segment", chunks_done=len(chunks), segmented=saved, resolutions=resolutions,
                 segment_chunk_counts=counts), records, spec, legacy=False)
        recovered = True
    except HTTPException:
        recovered = False
    return live, exact, counted, recovered


def get_split(cut, lead, words, tail, role, *, pair="“”", before=False, keep=False):
    """-> (chunks, batches): the quotation behind the pause that `cut` splits, or with `before` in front of it."""
    line = f"{lead} {pair[0]}{words}{pair[1]} {tail}"
    first, last = (spoken(half) for half in (cut if keep else (cut[0][1:], cut[1][:-1])))
    rows = [*narrated(lead), {"type": role, "text": words}, *narrated(tail)]
    if before:
        return [f"{line}\n\n{cut[0]}", cut[1]], [[*rows, first], [last]]
    return [cut[0], f"{cut[1]}\n\n{line}"], [[first], [last, *rows]]


class SplitPauseNeighbourTests(unittest.TestCase):
    def assert_role(self, role, cut, lead, words, tail, **options):
        """Only `role` passes, and it passes on every path."""
        for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
            chunks, batches = get_split(cut, lead, words, tail, kind, **options)
            with self.subTest(chunks=chunks, kind=kind, system=system, **options):
                self.assertEqual(ALL if kind == role else NONE, get_verdicts(chunks, batches, system))

    def test_the_verb_of_the_quote_decides_on_every_path(self):
        single, double = CUTS[:2]
        for role, cut, keep, pair, lead, words, tail in (
                # 1. A copied notice, behind a hearing verb in another clause.
                ("NARRATOR", single, False, "“”", "I heard the latch click, but I copied the notice", "Return by dawn!",
                 "which I remembered all week."),
                # 2. A heard command.
                ("SPOKEN", single, False, '""', "She heard the", "The courier has arrived! Bring the blue ledger at once!",
                 "which burst from the doorway."),
                ("SPOKEN", single, False, '""', "She listened to the", "Turn the valve! Let the steam out!",
                 "which echoed off the stairwell."),
                # 3. A photocopied text whose pause keeps its marks.
                ("NARRATOR", double, True, '""', "Nela photocopied the", "Keep these panes shut!",
                 "which occupied the center of the card."),
                # 4. Each quote follows the verb of its own clause.
                ("NARRATOR", single, False, "“”", "I heard the latch click, but I photocopied the", "Go past the gate!",
                 "which occupied the center of the card."),
                ("SPOKEN", single, False, "“”", "I photocopied the card, but I heard the", "Go past the gate!",
                 "which occupied the center of the card."),
                ("SPOKEN", single, False, "“”", "I copied the label, then heard the warning", "Return by dawn!",
                 "which I remembered all week."),
                ("NARRATOR", single, False, "“”", "I heard the bell and copied the warning", "Return by dawn!",
                 "which I remembered all week.")):
            for before in (False, True):
                self.assert_role(role, cut, lead, words, tail, pair=pair, keep=keep, before=before)

    def test_the_marks_do_not_change_the_role(self):
        for cut, pair, before in itertools.product(CUTS, (*PAIRS, "‘’"), (False, True)):
            for lead, tail, role in (("I heard the", "that filled the hall.", "SPOKEN"),
                                     ("I copied the notice", "which I remembered all week.", "NARRATOR")):
                self.assert_role(role, cut, lead, "Return by dawn!", tail, pair=pair, before=before)
                if role == "NARRATOR":
                    # The marks alone cannot settle a chunk with a copied quote, so the model is asked.
                    chunks, _ = get_split(cut, lead, "Return by dawn!", tail, role, pair=pair, before=before)
                    self.assertIsNone(get_decisions(chunks)[not before], chunks)

    def test_a_copied_warning_behind_a_complete_pause_is_narration(self):
        # 5. The chunk also holds a whole pause.
        chunks = ["‘…", "?’\n\n“...?” he said. I copied the warning “Turn back!” twice."]
        for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
            rows = [spoken("?"), spoken("...?"), *narrated("he said. I copied the warning"),
                    {"type": kind, "text": "Turn back!"}, *narrated("twice.")]
            with self.subTest(kind=kind, system=system):
                self.assertEqual(ALL if kind == "NARRATOR" else NONE, get_verdicts(chunks, [[spoken("…")], rows], system))
                rows[1] = dict(rows[1], type="NARRATOR")
                self.assertEqual(NONE, get_verdicts(chunks, [[spoken("…")], rows], system))

    def test_a_straight_single_pause_half_has_no_role_on_resume(self):
        # The case in the issue's comment. The live gate takes the lone `'` as speech or as narration.
        turn = [*narrated("Mara left."), spoken("Go home,"), *narrated("he said.")]
        line = "Mara left. “Go home,” he said."
        for half, system in itertools.product(("'", "?'", "’"), (False, True)):
            pause = "‘..." if half == "’" else "'..."
            chunks = [f"Idris looked up. {pause}", f"{half} {line}"]
            for rows in ([spoken(half), *turn], [*narrated(half), *turn], [*narrated(f"{half} Mara left."), *turn[1:]]):
                with self.subTest(half=half, rows=rows, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, [[*narrated("Idris looked up."), spoken("...")], rows], system))
            # The words keep the roles that the marks give them.
            for wrong in ([spoken(half), spoken("Mara left."), *turn[1:]], [spoken(f"{half} Mara left."), *turn[1:]],
                          [spoken(half), *narrated("Mara left.", "Go home,", "he said.")]):
                with self.subTest(half=half, wrong=wrong, system=system):
                    verdicts = get_verdicts(chunks, [[*narrated("Idris looked up."), spoken("...")], wrong], system)
                    self.assertFalse(verdicts[0])
                    self.assertFalse(system is False and any(verdicts[1:]))
        # The rows of the comment, mark for mark. Without the fix, no saved check took them with SYSTEM off. The live gate
        # still wants the first chunk's `'...` without its mark.
        chunks = ["Idris looked up. '...", f"' {line}"]
        for system in (False, True):
            self.assertEqual((False, True, True, True), get_verdicts(
                chunks, [[*narrated("Idris looked up."), spoken("'...")], [spoken("'"), *turn]], system))
        chunks = [f"{line}\n\n'…", "?' Idris looked up."]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*turn, spoken("'…")], [spoken("?'"), *narrated("Idris looked up.")]], system))

    def test_only_a_spoken_half_is_free(self):
        for kind, role, text, passes in (("SPOKEN", "NARRATOR", "'", True), ("SPOKEN", "NARRATOR", "?'", True),
                                         ("NARRATOR", "SPOKEN", "'", False), ("SYSTEM", "NARRATOR", "’", False),
                                         ("SPOKEN", "NARRATOR", "' Mara", False), ("SPOKEN", "NARRATOR", None, False)):
            with self.subTest(kind=kind, role=role, text=text):
                self.assertIs(passes, roxy_checkpoint_prefix._row_matches_slice_role({"type": kind, "text": text}, [role]))

    def test_ordinary_dialogue_beside_the_pause_resumes(self):
        for cut, pair, before, system in itertools.product(CUTS, PAIRS, (False, True), (False, True)):
            for lead, tail in (("Mara left the room.", "The door closed."), ("Mara looked at him:", "The door closed."),
                               ("Mara left the room.", "she said.")):
                chunks, batches = get_split(cut, lead, "Go home!", tail, "SPOKEN", pair=pair, before=before)
                with self.subTest(chunks=chunks, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, batches, system))
        # The marks still settle this chunk without the model.
        chunks, _ = get_split(CUTS[0], "Mara left the room.", "Go home!", "The door closed.", "SPOKEN")
        self.assertEqual("quote_presegmented", get_decisions(chunks)[1])

    def test_a_single_quoted_book_is_not_stuck_beside_the_pause(self):
        # Both roles were refused on every path, so no reply could pass.
        for lead, tail in (("Mara left the room.", "The door closed."), ("Mara looked at him:", "The door closed.")):
            for system, keep in itertools.product((False, True), repeat=2):
                chunks, batches = get_split(CUTS[0], lead, "Go home!", tail, "SPOKEN", pair="‘’", keep=keep)
                with self.subTest(chunks=chunks, system=system, keep=keep):
                    self.assertEqual(ALL, get_verdicts(chunks, batches, system))

    def test_another_quote_in_the_chunk_keeps_its_own_role(self):
        notice = ("I copied the notice", "Return by dawn!", "twice.", "NARRATOR")
        heard = ("She heard the", "Close the hatch!", "that came from the bridge.", "SPOKEN")
        talk = ("Mara left.", "Go home!", "The door closed.", "SPOKEN")
        word = ("She wrote the word", "sorry", "twice.", "NARRATOR")
        for cut, pair, quotes, system in itertools.product(CUTS[:2], PAIRS[:2], (
                (notice, talk), (talk, notice), (notice, heard), (heard, notice), (notice, word), (word, notice),
                (heard, word), (word, heard)), (False, True)):
            chunks = [cut[0], cut[1] + "\n\n" + " ".join(f"{a} {pair[0]}{b}{pair[1]} {c}" for a, b, c, _ in quotes)]
            passed = []
            for roles in itertools.product(("SPOKEN", "NARRATOR"), repeat=2):
                rows = [spoken(cut[1][:-1])]
                for (lead, words, tail, _), role in zip(quotes, roles, strict=True):
                    rows += [*narrated(lead), {"type": role, "text": words}, *narrated(tail)]
                verdicts = get_verdicts(chunks, [[spoken(cut[0][1:])], rows], system)
                with self.subTest(chunks=chunks, roles=roles, system=system):
                    self.assertIn(verdicts, (ALL, NONE))
                if verdicts == ALL:
                    passed.append(roles)
            with self.subTest(chunks=chunks, system=system):
                right = tuple(quote[3] for quote in quotes)
                if notice in quotes or word not in quotes or cut[0][0] == "‘":
                    # Without a copied quote, the marks still voice a term beside a double-quoted pause.
                    self.assertIn(right, passed)
                for index, quote in enumerate(quotes):
                    if quote is word and notice in quotes and cut[0][0] != "‘":
                        # The rules narrate this term and its marks voice it, so the reply decides.
                        self.assertEqual({"SPOKEN", "NARRATOR"}, {roles[index] for roles in passed})
                    if quote is not word:
                        # A guess of the other quote's marks cannot free the role that a verb gives.
                        self.assertEqual({quote[3]}, {roles[index] for roles in passed})

    def test_a_single_quote_beside_a_copied_quote_follows_the_ordinary_rules(self):
        for cut, (lead, words, tail, roles) in itertools.product(CUTS[:2], (
                ("He turned.", "...?", "The door closed.", "S"), ("Mara left.", "Go home,", "he said.", "S"),
                ("She wrote the word", "sorry", "twice.", "N"),
                # The rules leave a whole quoted sentence to the reply.
                ("Mara left.", "Go home!", "The door closed.", "SN"))):
            chunks = [cut[0], f"{cut[1]}\n\n{lead} ‘{words}’ {tail} I copied the warning “Turn back!” twice."]
            for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
                rows = [spoken(cut[1][:-1]), *narrated(lead), {"type": kind, "text": words},
                        *narrated(f"{tail} I copied the warning", "Turn back!", "twice.")]
                with self.subTest(chunks=chunks, kind=kind, system=system):
                    self.assertEqual(ALL if kind[0] in roles else NONE,
                                     get_verdicts(chunks, [[spoken(cut[0][1:])], rows], system))

    def test_a_term_beside_a_heard_quote_stays_narration(self):
        for cut, pair in itertools.product(CUTS[:2], PAIRS[:2]):
            chunks = [cut[0], f"{cut[1]}\n\nShe heard the {pair[0]}Close the hatch!{pair[1]} that came from the bridge. "
                              "She wrote the word ‘sorry’ twice."]
            for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
                rows = [spoken(cut[1][:-1]), *narrated("She heard the"), spoken("Close the hatch!"),
                        *narrated("that came from the bridge. She wrote the word"), {"type": kind, "text": "sorry"},
                        *narrated("twice.")]
                with self.subTest(chunks=chunks, kind=kind, system=system):
                    self.assertEqual(ALL if kind == "NARRATOR" else NONE,
                                     get_verdicts(chunks, [[spoken(cut[0][1:])], rows], system))

    def test_a_speech_that_the_next_edge_cuts_does_not_hide_the_verb(self):
        for cut, pair in itertools.product(CUTS[:2], PAIRS[:2]):
            for lead, words, tail, role in (("I copied the notice", "Return by dawn!", "twice.", "NARRATOR"),
                                            ("She heard the", "Close the hatch!", "that came from the bridge.", "SPOKEN")):
                chunks = [cut[0], f"{cut[1]}\n\n{lead} {pair[0]}{words}{pair[1]} {tail} Mara cried, {pair[0]}Wait for",
                          f"me!{pair[1]} She ran."]
                for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
                    batches = [[spoken(cut[0][1:])],
                               [spoken(cut[1][:-1]), *narrated(lead), {"type": kind, "text": words},
                                *narrated(tail, "Mara cried,"), spoken("Wait for")],
                               [spoken("me!"), *narrated("She ran.")]]
                    with self.subTest(chunks=chunks, kind=kind, system=system):
                        self.assertEqual(ALL if kind == role else NONE, get_verdicts(chunks, batches, system))
                    # The cut speech itself stays speech.
                    for text in ("Wait for", f"{pair[0]}Wait for"):
                        batches[1] = [*batches[1][:-1], *narrated(text)]
                        with self.subTest(chunks=chunks, kind=kind, system=system, narrated=text):
                            self.assertEqual(NONE, get_verdicts(chunks, batches, system))

    @given(cut=st.sampled_from(CUTS), pair=st.sampled_from((*PAIRS, "‘’")), before=st.booleans(), keep=st.booleans(),
           system=st.booleans(), other=st.sampled_from(("", "I heard the latch click, but ", "I copied the card, then ",
                                                       "After I heard the bell, ", "At noon ")),
           lead=st.sampled_from((
               ("I heard the", "SPOKEN"), ("we overheard the order", "SPOKEN"), ("they listened to his", "SPOKEN"),
               ("I copied the notice", "NARRATOR"), ("she typed the", "NARRATOR"), ("he stopped to copy the words", "NARRATOR"),
               ("Mara left.", None), ("Mara turned to him:", None), ("I heard but did not copy the warning", None))),
           words=st.sampled_from(("Return by dawn!", "Lock it. Go!", "Is it shut?")),
           tail=st.sampled_from(("which I remembered all week.", "that filled the hall.", "Then the light went out.")))
    @example(cut=CUTS[0], pair="“”", before=False, keep=False, system=False, other="I heard the latch click, but ",
             lead=("I copied the notice", "NARRATOR"), words="Return by dawn!", tail="which I remembered all week.")
    @example(cut=CUTS[0], pair='""', before=False, keep=False, system=False, other="",
             lead=("I heard the", "SPOKEN"), words="Return by dawn!", tail="that filled the hall.")
    @example(cut=CUTS[2], pair='""', before=False, keep=False, system=False, other="",
             lead=("I heard the", "SPOKEN"), words="Return by dawn!", tail="that filled the hall.")
    @example(cut=CUTS[1], pair="‘’", before=True, keep=False, system=False, other="",
             lead=("I heard the", "SPOKEN"), words="Is it shut?", tail="which I remembered all week.")
    @example(cut=CUTS[1], pair='""', before=False, keep=True, system=True, other="",
             lead=("she typed the", "NARRATOR"), words="Is it shut?", tail="that filled the hall.")
    @example(cut=CUTS[0], pair="“”", before=True, keep=False, system=False, other="",
             lead=("Mara left.", None), words="Return by dawn!", tail="Then the light went out.")
    def test_a_reply_that_passes_live_also_resumes(self, cut, pair, before, keep, system, other, lead, words, tail):
        lead, role = lead
        if pair == "‘’" and not role:
            cut = CUTS[0]  # Beside a double-quoted pause, a plain `‘…’` can be a term. There, exact resume still differs.
        verdicts = {kind: get_verdicts(*get_split(cut, other + lead, words, tail, kind, pair=pair, before=before, keep=keep),
                                       system) for kind in ("SPOKEN", "NARRATOR")}
        for kind, (live, *saved) in verdicts.items():
            self.assertTrue(all(saved) or not live, (kind, verdicts))
        if role:
            self.assertEqual({role: ALL, ({"SPOKEN", "NARRATOR"} - {role}).pop(): NONE}, verdicts)


class GoverningVerbTests(unittest.TestCase):
    def assert_verb_role(self, role, lead, tail):
        text = f"{lead} “Go past the gate!”{tail if tail.startswith(',') else ' ' + tail}"
        start = text.rindex("“Go past")
        with self.subTest(lead=lead, tail=tail):
            self.assertEqual(role, lara_pause_readings._get_governing_verb_role(text, start, text.index("”", start)))

    def test_the_nearest_verb_with_its_own_object_decides(self):
        for role, lead, tail in (
                ("SPOKEN", "She heard the voice shout the", "which echoed."), ("SPOKEN", "Mr. Vane heard the order:", "and ran."),
                ("SPOKEN", "She did not move. I heard the", "that rang out."),
                ("SPOKEN", "I heard the", ", and I ran."), ("SPOKEN", "She was listening for the", "that carried."),
                ("NARRATOR", "She stopped to copy the notice", "twice."), ("NARRATOR", "He was typing the", "which was late."),
                ("NARRATOR", "She copied down the notice on the wall:", "Then she left."),
                ("NARRATOR", "He writes the words", "on the slate."), ("NARRATOR", "She scans the label", "twice."),
                ("NARRATOR", "He never heard the bell, so he copied the notice", "twice."),
                ("NARRATOR", "He printed and pasted the notice", "twice."),
                ("NARRATOR", "He copied but did not print the notice", "twice.")):
            self.assert_verb_role(role, lead, tail)

    def test_an_unclear_verb_leaves_the_role_open(self):
        for lead, tail in (
                # Negated, or shared by a hearing and a copying verb.
                ("I never heard the", "which occupied the card."), ("Nobody heard the", "that rang out."),
                ("Nobody near Mr. Vane heard the", "that rang out."), ("She failed to copy the notice", "twice."),
                ("She did not copy the notice", "twice."), ("She did not hear or overhear the", "that rang out."),
                ("I heard and copied the warning", "twice."), ("I heard but did not copy the warning", "which I recalled."),
                # The relative clause names the other medium.
                ("She heard the", "that was printed on the sign."), ("She copied the order", "which he had shouted."),
                ("She typed the words", "echoed through the hall."),
                # The quote is not the object of the verb.
                ("On the glass she wrote", "which I could read."), ("I copied the notice.", "Mara cried."),
                ("I copied the notice and opened the", "door slowly."), ("I heard the", "sign fall over."),
                ("I heard the door below the notice", "twice."), ("I copied the name after the shout", "twice."),
                ("I copied the name beside the shout", "twice."), ("Mara left the room.", "The door closed."),
                ("“Well,” she said, pinning the notice,", "Then she left."), ("‘I copied the notice’", "she said."),
                # No verb of hearing or writing. `past` is no form of `pasted`.
                ("She noticed the", "which echoed."), ("She noted the", "which rang out."), ("I caught the", "that came."),
                ("She walked past the", "that hung there."), ("It was not the", "that I wanted."), ("She read the notice", "twice.")):
            self.assert_verb_role(None, lead, tail)


if __name__ == "__main__":
    unittest.main()
