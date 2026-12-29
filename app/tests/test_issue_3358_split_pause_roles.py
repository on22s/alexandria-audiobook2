"""The quotation beside a pause that a chunk edge cuts has one role: live, on both resume checks and in recovery (#3358)."""
import itertools
import unittest

from fastapi import HTTPException
import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import lara_pause_readings
import pass_quality as pq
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
            # Stripping `'` from the cut pause halves also passes every check.
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*turn, spoken("…")], [spoken("?"), *narrated("Idris looked up.")]], system))
        chunks = ["Idris looked up. '...", f"?' {line}"]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*narrated("Idris looked up."), spoken("...")], [spoken("?"), *turn]], system))
        chunks = ["Idris looked up. '", f"...' {line}"]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(
                chunks, [[*narrated("Idris looked up."), spoken("'")], [spoken("..."), *turn]], system))
        chunks = [f"[SYSTEM: Ready] {line}\n\n'...", "?' [SYSTEM: Done] Idris looked up."]
        self.assertEqual(ALL, get_verdicts(
            chunks,
            [[{"type": "SYSTEM", "text": "[SYSTEM: Ready]"}, *turn, spoken("...")],
             [spoken("?"), {"type": "SYSTEM", "text": "[SYSTEM: Done]"}, *narrated("Idris looked up.")]],
            True))
        # Outside a cut pause (or outside auto mode), a stray apostrophe or straight mark is never free on resume.
        for chunks_bad, bad_batches, mode in (
                (["The mark '? sat alone."], [[*narrated("The mark"), spoken("'?"), *narrated("sat alone.")]], "quotes"),
                (["Idris looked up. '...", "?' Mara left."],
                 [[*narrated("Idris looked up."), spoken("'...")], [spoken("?'"), *narrated("Mara left.")]], "quotes"),
                (["“Hi,” he said. The mark '? fell."],
                 [[spoken("Hi,"), *narrated("he said. The mark"), spoken("'?"), *narrated("fell.")]], "auto"),
                (["“Hi,” he said. The mark ’ fell."],
                 [[spoken("Hi,"), *narrated("he said. The mark"), spoken("’"), *narrated("fell.")]], "auto")):
            params = get_params(False)
            params.segmentation = mode
            aq = params.auto_quote_roles if mode == "auto" else False
            decisions = [res for _, res, _ in worker.get_step1_quote_decisions(chunks_bad, params)]
            resolutions = [d or "clean" for d in decisions]
            saved_bad = sum(bad_batches, [])
            counts_bad = [len(b) for b in bad_batches]
            with self.subTest(chunks=chunks_bad, mode=mode):
                self.assertFalse(pq.is_completed_prefix_matching(
                    saved_bad, chunks_bad, len(chunks_bad), auto_quote_roles=aq, segment_controls=params,
                    quote_resolutions=decisions, resolutions=resolutions, segment_chunk_counts=counts_bad))

    def test_a_cut_single_half_resumes_with_or_without_its_mark(self):
        # The live gate takes each of these spellings, so every resume has to take them too.
        talk, tag = spoken("Go home,"), narrated("he said.")
        for cut, quoted in itertools.product((("'…", "?'"), ("'...", "'"), ("'", "...'"), ("‘...", "’"), ("'", "—'")),
                                             ("first", "second", None)):
            before, after = narrated("Idris looked up."), narrated("Mara left.")
            chunks = [f"Idris looked up.{' “Go home,” he said.' if quoted == 'first' else ''} {cut[0]}",
                      f"{cut[1]} Mara left.{' “Go home,” he said.' if quoted == 'second' else ''}"]
            firsts, lasts = ([[spoken(half)], narrated(half), *([[spoken(bare)], narrated(bare)] if bare else [[]])]
                             for half, bare in ((half, half.strip("'‘’")) for half in cut))
            for first, last, system in itertools.product(firsts, lasts, (False, True)):
                right, wrong = ([[*before, *(words if quoted == "first" else []), *first],
                                 [*last, *after, *(words if quoted == "second" else [])]]
                                for words in ([talk, *tag], narrated("Go home,", "he said.")))
                with self.subTest(chunks=chunks, first=first, last=last, system=system):
                    verdicts = get_verdicts(chunks, right, system)
                    self.assertTrue(all(verdicts[1:]) or not verdicts[0], verdicts)
                    # The words beside a free half are not free. With SYSTEM on, a resume of a half that keeps its mark
                    # never read their roles.
                    half = first if quoted == "first" else last
                    if quoted and not (system and half and half[0]["text"] in cut):
                        self.assertEqual(NONE, get_verdicts(chunks, wrong, system))

    def test_a_lost_mark_stays_an_error_outside_a_cut_pause(self):
        turn = [spoken("Go home,"), *narrated("he said.")]
        for chunks, batches in (
                # A pause without its closing mark, one with a word in it, a lone apostrophe, a whole pause with a wrong
                # role behind it or before it, and a whole pause at either edge that keeps its marks as speech.
                (["Idris looked up. '...", "? Mara left. “Go home,” he said."],
                 [[*narrated("Idris looked up."), spoken("...")], [spoken("?"), *narrated("Mara left."), *turn]]),
                (["Idris looked up. '... well", "' Mara left. “Go home,” he said."],
                 [narrated("Idris looked up. '... well"), [*narrated("Mara left."), *turn]]),
                (["Mara left.", "' Idris looked up. “Go home,” he said."],
                 [narrated("Mara left."), [*narrated("Idris looked up."), *turn]]),
                (["“Go home,” he said. '...' Mara left.", "Idris ran."],
                 [[*turn, spoken("..."), spoken("Mara left.")], narrated("Idris ran.")]),
                (["Mara left. '...' Idris ran. “Go home,” he said.", "Mara sat."],
                 [[spoken("Mara left."), spoken("..."), *narrated("Idris ran."), *turn], narrated("Mara sat.")]),
                (["'...' Mara left. “Go home,” he said.", "Mara sat."],
                 [[spoken("'...'"), *narrated("Mara left."), *turn], narrated("Mara sat.")]),
                (["Mara left. “Go home,” he said. '...'", "Mara sat."],
                 [[*narrated("Mara left."), *turn, spoken("'...'")], narrated("Mara sat.")]),
                (["“…", "” Mara left. ‘...’ Idris ran."],
                 [[spoken("…")], [*narrated("Mara left."), spoken("..."), spoken("Idris ran.")]])):
            # With SYSTEM on, resume compares only the words of these chunks.
            with self.subTest(chunks=chunks):
                self.assertFalse(any(get_verdicts(chunks, batches)[1:]))
        # The apostrophe of a word beside the half is no mark of the pause.
        chunks = ["Up the boys' hall. '...", "?' Mara left. “Go home,” he said."]
        for words, passes in (("Up the boys' hall.", True), ("Up the boys hall.", False)):
            rows = [*narrated(words), spoken("..."), spoken("?"), *narrated("Mara left."), *turn]
            with self.subTest(words=words):
                self.assertIs(passes, pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))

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

    def test_dialogue_behind_a_written_noun_stays_speech(self):
        for lead, words, tail in (
                ("Behind the post a man turned:", "Go home!", "Then he left."),
                ("Beside the letter her mother smiled:", "Come in!", "She opened the door."),
                ("In earlier eras the priest prayed:", "Beware!", "All knelt."),
                ("She taps the door", "Come in!", "The latch clicked."),
                ("When she copied the file Mara froze:", "Stop!", "The door shut."),
                ("She folded the letter her father smiled:", "Welcome home!", "He hugged her."),
                ("From the painted post a voice:", "Halt!", "He stopped."),
                ("As she typed a voice called", "Stop!", "and the lamp went out."),
                ("He pinned the guard:", "Stay down!", "He held him."),
                ("He copied the file:", "Done!", "He stood."),
                ("At the hearing the judge rose:", "Order!", "They sat.")):
            for before in (False, True):
                self.assert_role("SPOKEN", CUTS[0], lead, words, tail, before=before)

    def test_a_sign_beside_the_pause_is_left_to_the_reply(self):
        for lead in ("On the bark a sign read:", "With a sigh the sign read:"):
            for kind, system in itertools.product(("SPOKEN", "NARRATOR"), (False, True)):
                chunks, batches = get_split(CUTS[0], lead, "Keep out!", "The paint peeled.", kind)
                with self.subTest(lead=lead, kind=kind, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, batches, system))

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
                self.assertEqual([right], passed)
        # Other quotes beside a heard or copied double quote also keep their own rules on double cuts.
        for chunks, good, bad in (
                (["“...", "?”\n\nShe heard the “Close the hatch!” that came from the bridge. ‘Go home,’ he said."],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge."), spoken("Go home,"), *narrated("he said.")],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge.", "Go home,", "he said.")]),
                (["“...", "?”\n\nI copied the notice “Return by dawn!” twice. The sign read “Keep out!” on the door."],
                 [spoken("?"), *narrated("I copied the notice", "Return by dawn!", "twice. The sign read",
                                          "Keep out!", "on the door.")],
                 [spoken("?"), *narrated("I copied the notice", "Return by dawn!", "twice. The sign read"),
                  spoken("Keep out!"), *narrated("on the door.")]),
                (["“...", "?”\n\nShe heard the “Close the hatch!” that came from the bridge. The sign read “Keep out!” on the door."],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge. The sign read", "Keep out!", "on the door.")],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge. The sign read"), spoken("Keep out!"), *narrated("on the door.")]),
                (["“...", "?”\n\nI copied the notice “Return!” twice. ‘Sorry’ she said, “Go home.”"],
                 [spoken("?"), *narrated("I copied the notice", "Return!", "twice.", "Sorry", "she said,"),
                  spoken("Go home.")],
                 [spoken("?"), *narrated("I copied the notice", "Return!", "twice."), spoken("Sorry"),
                  *narrated("she said,"), spoken("Go home.")]),
                (["“...", "?”\n\nI copied the notice “Return!” twice. ‘Sorry’ she said."],
                 [spoken("?"), *narrated("I copied the notice", "Return!", "twice."), spoken("Sorry"),
                  *narrated("she said.")],
                 [spoken("?"), *narrated("I copied the notice", "Return!", "twice.", "Sorry", "she said.")]),
                (["“...", "?”\n\nShe heard the “Close the hatch!” that came from the bridge. "
                  "She noticed the “Go past the gate!” which echoed off the stairwell."],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge. She noticed the", "Go past the gate!",
                            "which echoed off the stairwell.")],
                 [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge. She noticed the"), spoken("Go past the gate!"),
                  *narrated("which echoed off the stairwell.")])):
            for system in (False, True):
                with self.subTest(chunks=chunks, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, [[spoken("...")], good], system))
                    self.assertEqual(NONE, get_verdicts(chunks, [[spoken("...")], bad], system))
        # Adjacent quotes clip prefix and suffix in positional binding, matching standalone analysis.
        for chunks, make_rows in (
                (["“...", "?”\n\nI copied the notice “Return!” ‘Sorry’ The door closed."],
                 lambda kind: [spoken("?"), *narrated("I copied the notice", "Return!"),
                               {"type": kind, "text": "Sorry"}, *narrated("The door closed.")]),
                (["“...", "?”\n\nI copied the notice “Return!” twice. ‘Sorry’ “Go!”"],
                 lambda kind: [spoken("?"), *narrated("I copied the notice", "Return!", "twice."),
                               {"type": kind, "text": "Sorry"}, spoken("Go!")]),
                (["“...", "?”\n\nShe heard the “Close the hatch!” that came from the bridge. "
                  "She noticed the “Stand clear!” on the wall."],
                 lambda kind: [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                               *narrated("that came from the bridge. She noticed the"),
                               {"type": kind, "text": "Stand clear!"}, *narrated("on the wall.")])):
            for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
                with self.subTest(chunks=chunks, system=system, kind=kind):
                    self.assertEqual(ALL, get_verdicts(chunks, [[spoken("...")], make_rows(kind)], system))
        # Reversed guillemets opposing a cut pause stay unattributed (#3355).
        rev_guil = list(pq.iter_chunk_quote_analyses(
            ["»…", "!«\n\nI copied the notice «Return by dawn!» twice."]))[1]
        self.assertIsNone(rev_guil.get("auto_quote_spans"))
        # The half of the next pause is no quote behind the tag.
        chunks = ["I copied the notice “Return!” twice. ‘Sorry’ she said „…", "?“"]
        for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
            rows = [*narrated("I copied the notice", "Return!", "twice."), {"type": kind, "text": "Sorry"},
                    *narrated("she said"), spoken("…")]
            with self.subTest(chunks=chunks, system=system, kind=kind):
                self.assertEqual(ALL if kind == "SPOKEN" else NONE, get_verdicts(chunks, [rows, [spoken("?")]], system))
        # Leading non-ASCII cut marks do not leak into a following sign's prefix in positional binding.
        for open_cut, close_cut, pause_body, close_body in (
                ("„…", "?“", "…", "?"), ("「…", "？」", "…", "？")):
            chunks = [open_cut, f"{close_cut} The sign read “Keep out!” on the door. "
                      "She heard the “Close the hatch!” that came from the bridge."]
            good = [spoken(close_body), *narrated("The sign read", "Keep out!", "on the door. She heard the"),
                    spoken("Close the hatch!"), *narrated("that came from the bridge.")]
            bad = [spoken(close_body), *narrated("The sign read"), spoken("Keep out!"),
                   *narrated("on the door. She heard the"), spoken("Close the hatch!"),
                   *narrated("that came from the bridge.")]
            for system in (False, True):
                with self.subTest(chunks=chunks, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, [[spoken(pause_body)], good], system))
                    self.assertEqual(NONE, get_verdicts(chunks, [[spoken(pause_body)], bad], system))
        # A heard quote beside a noticed quote on a single-quoted cut binds positionally instead of deadlocking.
        heard_noticed = ["‘…", "?’\n\nShe heard the “Close the hatch!” that came from the bridge. "
                         "She noticed the “Go past the gate!” which echoed off the stairwell."]
        hn_good = [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                   *narrated("that came from the bridge. She noticed the", "Go past the gate!",
                             "which echoed off the stairwell.")]
        hn_bad = [spoken("?"), *narrated("She heard the"), spoken("Close the hatch!"),
                  *narrated("that came from the bridge. She noticed the"), spoken("Go past the gate!"),
                  *narrated("which echoed off the stairwell.")]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(heard_noticed, [[spoken("…")], hn_good], system))
            self.assertEqual(NONE, get_verdicts(heard_noticed, [[spoken("…")], hn_bad], system))
        # A literal cut beside an article-led non-governed quote keeps its pause edge enforced.
        literal_chunks = ["‘…", "?’\n\nShe noticed the “Return by dawn!” on the wall."]
        bad_pause_rows = [[spoken("…")], [*narrated("?’ She noticed the"), spoken("Return by dawn!"), *narrated("on the wall.")]]
        self.assertEqual(NONE, get_verdicts(literal_chunks, bad_pause_rows, False))
        # A trailing single-quoted cut beside a bare writing lead splits the trailing pause region cleanly.
        trailing_cut = list(pq.iter_chunk_quote_analyses(["She wrote “Go home!” today.\n\n‘…", "?’"]))[0]
        self.assertTrue(trailing_cut.get("auto_quote_literal_cut"))
        self.assertIsNone(trailing_cut.get("auto_quote_unverified"))
        self.assertEqual({"type": "SPOKEN", "text": "‘…"}, trailing_cut["regions"][-1])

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

    def test_a_whole_pause_beside_a_heard_quote_and_a_cut_speech_resumes(self):
        for cut, system, kind in itertools.product(CUTS[:2], (False, True), ("SPOKEN", "NARRATOR")):
            chunks = [cut[0], f"{cut[1]} She heard the “Close the hatch!” that rang out. He turned. ‘...?’ The door closed. "
                              "Mara cried, “Wait for", "me!” She ran."]
            rows = [spoken(cut[1][:-1]), *narrated("She heard the"), {"type": kind, "text": "Close the hatch!"},
                    *narrated("that rang out. He turned."), spoken("...?"), *narrated("The door closed. Mara cried,"),
                    spoken("Wait for")]
            with self.subTest(chunks=chunks, system=system, kind=kind):
                self.assertEqual(ALL if kind == "SPOKEN" else NONE, get_verdicts(
                    chunks, [[spoken(cut[0][1:])], rows, [spoken("me!"), *narrated("She ran.")]], system))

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
                ("NARRATOR", "He copied but did not print the notice", "twice."),
                ("NARRATOR", "She copied those words", "into her book."), ("NARRATOR", "She copied these words", "twice."),
                ("NARRATOR", "She erases the notice", "twice."),
                ("NARRATOR", "She embosses the label", "twice."),
                ("NARRATOR", "Copied the notice", "twice."),
                ("NARRATOR", "Mara turned\nand copied the notice", "twice."),
                ("NARRATOR", "By copying the notice", "twice."),
                ("NARRATOR", "She had written a story called", "twice."),
                ("NARRATOR", "They post the notice", "on every door."),
                ("NARRATOR", "At noon he had to post the order", "on every door."),
                ("NARRATOR", "At dawn they post the notice", "on every door."),
                ("NARRATOR", "He had to quickly post the notice", "on every door."),
                ("NARRATOR", "She saw in print the words", "twice."),
                ("NARRATOR", "She had painted in white letters the words", "on the door."),
                ("NARRATOR", "She wrote an essay called", "in May."), ("NARRATOR", "She copied the leaflet", "twice."),
                ("NARRATOR", "In pencil she had written the following words:", "Then she left."),
                ("NARRATOR", "It was printed in white letters: he copied the words:", "Then he left."),
                ("NARRATOR", "These letters\nspell the end. He typed its title", "twice."),
                ("NARRATOR", "“First,” copied the", "which was late."),
                ("NARRATOR", "She copied that notice", "twice."),
                ("NARRATOR", "The clerk that copied the notice", "left early."),
                ("SPOKEN", "He heard those commands", "from the tower."),
                ("SPOKEN", "She heard the most urgent", "from the bridge."),
                ("SPOKEN", "The guard that heard the order", "opened the gate."),
                ("SPOKEN", "He heard its warning", "across the bay."),
                ("SPOKEN", "She heard that", "which rang out."),
                ("SPOKEN", "She heard that", "that rang out."), ("SPOKEN", "She heard that order", "and ran."),
                ("SPOKEN", "She heard a muffled", "from the cellar."), ("SPOKEN", "He heard a loudly shouted", "from the cellar."),
                ("SPOKEN", "SHE HEARD THE", "THAT RANG OUT."), ("SPOKEN", "They cried the word", "in the square."),
                ("SPOKEN", "He said the words", "aloud.")):
            self.assert_verb_role(role, lead, tail)

    def test_an_unclear_verb_leaves_the_role_open(self):
        for lead, tail in (
                # Negated, or shared by a hearing and a copying verb.
                ("I never heard the", "which occupied the card."), ("Nobody heard the", "that rang out."),
                ("Nobody near Mr. Vane heard the", "that rang out."), ("She failed to copy the notice", "twice."),
                ("She did not copy the notice", "twice."), ("She left without copying the notice", "twice."),
                ("She did not hear or overhear the", "that rang out."),
                ("I heard and copied the warning", "twice."), ("I copied and heard the warning", "twice."),
                ("I heard but did not copy the warning", "which I recalled."),
                # The relative clause names the other medium.
                ("She heard the", "that was printed on the sign."), ("She copied the order", "which he had shouted."),
                ("She typed the words", "echoed through the hall."),
                # The quote is not the object of the verb.
                ("On the glass she wrote", "which I could read."), ("I copied the notice.", "Mara cried."),
                ("I copied the notice and opened the", "door slowly."), ("I heard the", "sign fall over."),
                ("I heard the door below the notice", "twice."), ("I copied the name after the shout", "twice."),
                ("I copied the notice beside the shout", "twice."),
                ("I copied the name beside the shout", "twice."), ("Mara left the room.", "The door closed."),
                ("“Well,” she said, pinning the notice,", "Then she left."), ("‘I copied the notice’", "she said."),
                # Noun homographs, non-writing verbs, subordinate clauses, inverted tags, and complementizer `that`.
                ("At that letter the old man signified", "Then he bowed."),
                ("Near the post a lone guard:", "Then he ran."),
                ("Behind the post a man turned:", "Then he left."),
                ("Beside the letter her mother smiled:", "She opened the door."),
                ("Under the picture the boy nodded:", "He ran outside."),
                ("With a tap the host bowed:", "The latch clicked."),
                ("In earlier eras the priest prayed:", "All knelt."),
                ("She taps the door", "The latch clicked."), ("She taps the notice", "twice."),
                ("One more car the notice", "left early."),  # `car` is no form of `carved`.
                ("She heard the song he sang", "at noon."),
                ("Mara prepared to mount the aforesaid", "in the yard."),
                ("When she copied the file Mara froze:", "The door shut."),
                ("As he typed the report Tom grinned:", "He stood up."),
                ("As I copied the note I said:", "We left."),
                ("When she copied the file Mara called:", "The door shut."),
                ("She heard the guard called", "from the gate."),
                ("On the bark a sign read:", "The paint peeled."),
                ("With a sigh the sign read:", "We turned back."),
                ("Without a cry his sister wrote:", "She left it."),
                ("“Headline,” said the", "The crowd stirred."),
                ("“Headline,” said the", "which ran it."),
                ("“Headline,” shouted the", "The crowd stirred."),
                ("Said the", "which ran it."),
                ("They heard that neither", "was at home."),
                ("They heard that", "and left."), ("They heard that neither", "that rang out."),
                ("She heard that nobody left", "at dawn."),
                ("Nela wrote that they", "went ahead."),
                ("Nela wrote that", "which was late."),
                ("He heard his aunt say about", "in the hall."),
                # The object is no text, or the colon follows a finished act.
                ("He pinned the guard", "to the wall."), ("She sketched the boy:", "He froze."),
                ("He copied the file:", "He stood."), ("He pasted the poster:", "He stood."),
                ("From the painted post a voice:", "He stopped."), ("As she typed a voice called", "and ran."),
                ("At the hearing the judge rose:", "They sat."), ("At the next cry the guard", "ran off."),
                ("At the hearing the judge", "stood."), ("In the writing the words", "were clear."),
                ("The post the notice", "hung on fell over."), ("Its post the notice", "hung on fell over."),
                # A contraction is no possessive, and `the man read` has the quote as its own object.
                ("He copied what's", "on the slate."), ("She copied that's", "on the slate."),
                ("She heard the man read", "from the page."), ("She heard the clerk copy", "from the page."),
                # No verb of hearing or writing. `past` is no form of `pasted`.
                ("She noticed the", "which echoed."), ("She noted the", "which rang out."), ("I caught the", "that came."),
                ("She walked past the", "that hung there."), ("It was not the", "that I wanted."), ("She read the notice", "twice.")):
            self.assert_verb_role(None, lead, tail)


if __name__ == "__main__":
    unittest.main()
