"""The quotation beside a pause that a chunk edge cuts has one role: live, on both resume checks and in recovery (#3358)."""
import itertools
import unittest
from unittest import mock

from fastapi import HTTPException
import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import lara_pause_readings
import pass_quality as pq
import roxy_checkpoint_prefix
import roxy_system_quotes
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

    def test_a_half_without_its_mark_resumes_as_the_live_gate_takes_it(self):
        # The mark of a cut `'…` can be left out, also beside a whole `“…?”`, a lone mark or a chunk that only holds dots.
        turned = [*narrated("She turned."), spoken("…?"), *narrated("He left.")]
        first, last = [*narrated("Mara sat."), spoken("...")], [spoken("?"), *narrated("Mara sat.")]
        line = "She turned. “…?” He left."
        for chunks, batches in (
                ([f"{line} '...", "?' Mara sat."], [[*turned, spoken("...")], last]),
                (["Mara sat. '...", f"?' {line}"], [first, [spoken("?"), *turned]]),
                (["Mara sat. '...", "...", f"?' {line}"], [first, [spoken("...")], [spoken("?"), *turned]]),
                (["Mara sat. '...", "...", "?' Mara sat."], [first, narrated("..."), last]),
                (["It rained.", f"{line} '...", "?' Mara sat.", "It rained.", "“Go,” he said."],
                 [narrated("It rained."), [*turned, spoken("...")], last, narrated("It rained."),
                  [spoken("Go,"), *narrated("he said.")]]),
                # A row with only a mark belongs to the chunk that ends in it, or else to the next one.
                ([f"{line} '", "...' Mara sat."], [turned, [spoken("..."), *narrated("Mara sat.")]]),
                ([f"{line} '", "...' Mara sat."], [[*turned, spoken("'")], [spoken("..."), *narrated("Mara sat.")]]),
                (["“Yes?” '...", "'"], [[spoken("Yes?"), spoken("...")], [spoken("'")]]),
                (["“Yes?” '...", "'"], [[spoken("Yes?"), spoken("...")], narrated("'")]),
                (["Mara sat. '...", "?'"], [first, [spoken("?"), spoken("'")]]),
                (["Mara sat. '...", "?'", "It rained."], [first, [spoken("?"), spoken("'")], narrated("It rained.")])):
            for system in (False, True):
                with self.subTest(chunks=chunks, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, batches, system))
        # The left-out mark frees nothing else: not a role, a mark that was kept or added, or a lost word.
        chunks = [f"{line} '...", "?' Mara sat."]
        for rows in ([*narrated("She turned.", "…?", "He left.")], [spoken("She turned."), *turned[1:]],
                     [turned[0], spoken("“…?”"), turned[2]], [*turned[:2], *narrated("“He” left.")],
                     [*turned[:2], *narrated("He.")]):
            for system in (False, True):
                with self.subTest(rows=rows, system=system):
                    self.assertEqual(NONE, get_verdicts(chunks, [[*rows, spoken("...")], last], system))
        # A paragraph that the book's bracket choice voices keeps the rows of that choice.
        chunks = [f"[Come here.]\n\n{line} '...", "?' Mara sat."]
        for row, choice, passes in ((spoken("[Come here.]"), "speech", True), (*narrated("[Come here.]"), "system", True),
                                    (spoken("[Come here.]"), "system", False)):
            with self.subTest(row=row, choice=choice):
                self.assertIs(passes, pq.is_completed_prefix_matching(
                    [row, *turned, spoken("..."), *last], chunks, 2, auto_quote_roles=True, bracket_roles={"square": choice}))

        # Curly marks stay in two places, as before: beside a complete `‘…’`, whose mark it could be, and beside `she wrote “…”`.
        for chunks, batches in (
                (["Mara sat. ‘...", "?’ She ran. ‘...", "’ He left."],
                 [first, [spoken("?"), *narrated("She ran."), spoken("...")], narrated("He left.")]),
                (["‘…", "’ “Go,” he said."], [[spoken("…")], [spoken("Go,"), *narrated("he said.")]]),
                (["‘…", "’ He said, “the ‘old’ man.”"], [[spoken("…")], [*narrated("He said,"), spoken("the ‘old’ man.")]]),
                # A complete curly pause cannot take the straight mark.
                (["Mara sat. '...", "?' ‘…?’ “Wait for"], [first, [spoken("?"), spoken("…?"), spoken("Wait for")]]),
                # A complete straight pause cannot take the curly one.
                (["Mara sat. ‘...", "?’ '...' “Wait for"], [first, [spoken("?"), spoken("..."), spoken("Wait for")]]),
                (["Mara sat. ‘...", "?’ She ran. '...' He left."],
                 [first, [spoken("?"), *narrated("She ran."), spoken("..."), *narrated("He left.")]])):
            with self.subTest(chunks=chunks):
                self.assertEqual(ALL, get_verdicts(chunks, batches))
        for chunks, batches in (
                (["‘…", "—’‘…—’‘?Owners’ lamps flicker.’"], [[spoken("…")], [spoken("—’…—?Owners’ lamps flicker.")]]),
                (["‘…", "?’ She wrote “Go home!” today."],
                 [[spoken("…")], [spoken("?"), *narrated("She wrote"), spoken("Go home!"), *narrated("today.")]])):
            with self.subTest(chunks=chunks):
                self.assertEqual((True, False), get_verdicts(chunks, batches)[:2])
        # A run that was saved without a quotation style is read without one, also if the book uses single quotes. Without a
        # style, the live gate refuses these rows.
        yes, run = [spoken("Yes,"), *narrated("she said.")], [spoken("Run!"), *narrated("he said.")]
        chunks = ["'Yes,' she said.", "'Run!' he said."] * 2 + ["'Yes,' she said. '...", "?' 'Run!' he said."]
        batches = [yes, run] * 2 + [[*yes, spoken("...")], [spoken("?"), *run]]
        live = [worker.validate_segment_for_params(chunk, rows, get_params(), analysis)["passed"]
                for chunk, rows, analysis in zip(chunks, batches, pq.iter_chunk_quote_analyses(chunks, style=""), strict=True)]
        self.assertFalse(all(live))
        self.assertFalse(pq.is_completed_prefix_matching(sum(batches, []), chunks, len(chunks), auto_quote_roles=True))
        # A curly literal cut on one edge still allows stripping a straight-single pause on the other edge,
        # while keeping the curly mark required.
        both_chunks = ["‘...", "?’ She wrote “Go home!” today. '...", "?' Mara sat."]
        both_good = [[spoken("...")],
                     [spoken("?’"), *narrated("She wrote"), spoken("Go home!"), *narrated("today."), spoken("...")],
                     [spoken("?"), *narrated("Mara sat.")]]
        both_stripped_curly = [[spoken("...")],
                               [spoken("?"), *narrated("She wrote"), spoken("Go home!"), *narrated("today."), spoken("...")],
                               [spoken("?"), *narrated("Mara sat.")]]
        for system in (False, True):
            with self.subTest(both_chunks=both_chunks, system=system):
                self.assertEqual(ALL, get_verdicts(both_chunks, both_good, system))
                self.assertFalse(get_verdicts(both_chunks, both_stripped_curly, system)[1])
        # A lone trailing mark row belonging to the next chunk is not stolen greedily by a cut pause ending in `'`.
        steal_chunks = ["Mara sat. '...", "?'", "' Mara left. “Go home,” he said."]
        steal_batches = [[*narrated("Mara sat."), spoken("...")],
                         [spoken("?")],
                         [*narrated("'", "Mara left."), spoken("Go home,"), *narrated("he said.")]]
        for system in (False, True):
            with self.subTest(steal_chunks=steal_chunks, system=system):
                self.assertEqual(ALL, get_verdicts(steal_chunks, steal_batches, system))
        # The other place for that row has the same check behind it.
        steal_batches[2][1] = spoken("Mara left.")
        self.assertEqual(NONE, get_verdicts(steal_chunks, steal_batches))
        # Behind a chunk that ends in a letter or a stop, such a row can only begin the next chunk.
        chunks = ["“Go!”\n\nThen rain. '...", "' “Go!”\n\nThen rain."]
        batches = [[spoken("Go!"), *narrated("Then rain."), spoken("...")],
                   [spoken("'"), spoken("“Go!”"), *narrated("Then rain.")]]
        self.assertEqual(NONE, get_verdicts(chunks, batches))
        # A run can stop in the middle of a pause that is cut twice.
        chunks = ["Mara left. “Go.” '...", "...", "?' “Go home,” she said."]
        rows = [*narrated("Mara left."), spoken("Go."), spoken("..."), spoken("..."), spoken("?"), spoken("Go home,"),
                *narrated("she said.")]
        for done, count in ((1, 3), (2, 4), (3, 7)):
            with self.subTest(done=done):
                self.assertTrue(pq.is_completed_prefix_matching(rows[:count], chunks, done, auto_quote_roles=True))

    def test_a_long_book_with_a_mark_row_at_every_edge_resumes(self):
        # Each lone `'` row can end its chunk or begin the next, so every edge has two readings.
        def get_book(size):
            chunks = ["Mara sat. '", *["...' He ran. '"] * size, "...' She left."]
            return chunks, [*narrated("Mara sat.", "'"), *[spoken("..."), *narrated("He ran.", "'")] * size, spoken("...")]

        chunks, rows = get_book(1100)
        self.assertTrue(pq.is_completed_prefix_matching(
            [*rows, *narrated("She left.")], chunks, len(chunks), auto_quote_roles=True))
        # A word that is wrong at the end refuses all of them. No reading is tried twice.
        chunks, rows = get_book(12)
        with mock.patch("roxy_checkpoint_prefix._match_completed_rows",
                        wraps=roxy_checkpoint_prefix._match_completed_rows) as match:
            self.assertFalse(pq.is_completed_prefix_matching(
                [*rows, *narrated("She stayed.")], chunks, len(chunks), auto_quote_roles=True))
        self.assertGreater(match.call_count, 12)
        self.assertLess(match.call_count, 60)
        # Two places are the same one only with the same chunk, the same number of rows left and the same first row.
        rows, split = narrated("One.", "Two.", "Two."), narrated("One.", "Three.", "Two.")
        places = [(rows, 1, 1, None), (rows, 2, 1, None), (rows, 1, 2, None), (split, 1, 1, None), (rows, 1, 1, None)]
        with mock.patch("roxy_checkpoint_prefix._match_completed_rows", side_effect=[places, *[False] * 5]) as match:
            self.assertFalse(roxy_checkpoint_prefix._matches_exact_completed_prefix(rows, ["One.", "Two.", "Two."], 3))
        self.assertEqual(5, match.call_count)

    def test_a_run_that_resumed_without_the_live_gate_still_does(self):
        # The live gate takes the first chunk alone. The older check compares the words of both chunks together, also with a
        # narrated pause.
        rows = [spoken("'. . ."), *narrated("?!'", "…?")]
        self.assertTrue(pq.is_completed_prefix_matching(rows, ["'. . .", '?!\' "…?"'], 2, auto_quote_roles=True))

    def test_only_a_cut_single_quoted_pause_asks_the_live_gate_on_resume(self):
        # The rows lack a word, so the older check refuses them before the live gate could take them.
        whole = [*narrated("Mara."), spoken("...")]
        for chunks, batches, controls, auto in (
                (["Mara sat. '...'", "It rained."], [whole, narrated("It rained.")], None, True),
                (["Mara sat. “...", "?” Mara sat."], [whole, [spoken("?"), *narrated("Mara sat.")]], None, True),
                (["Mara sat. '...", "?' Mara sat."], [whole, [spoken("?"), *narrated("Mara sat.")]], None, False),
                (["Mara sat. '...", "?' Mara sat."], [whole, [spoken("?"), *narrated("Mara sat.")]],
                 {"segmentation": "quotes"}, True)):
            with self.subTest(chunks=chunks, auto=auto), mock.patch(
                    "roxy_checkpoint_prefix._get_live_gate_end", return_value=None) as gate:
                pq.is_completed_prefix_matching(sum(batches, []), chunks, 2, auto_quote_roles=auto, segment_controls=controls)
                gate.assert_not_called()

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
        # Spaced single-quoted pause halves and cut single pauses inside open speech keep live/saved parity.
        for chunks_p, good_p, bad_p in (
                (["Idris looked up. '...", "? ' Mara left. “Go home,” he said."],
                 [[*narrated("Idris looked up."), spoken("...")], [*narrated("? Mara left."), *turn]],
                 [[*narrated("Idris looked up."), spoken("...")], [*narrated("? “Mara” left."), *turn]]),
                (["Idris looked up. ' . . .", "?' Mara left. “Go home,” he said."],
                 [narrated("Idris looked up. . . ."), [spoken("?"), *narrated("Mara left."), *turn]],
                 None),
                (["Idris said, “Well, '...", "?' he finished.”"],
                 [[*narrated("Idris said,"), spoken("Well, ...")], [spoken("? he finished.")]],
                 [[*narrated("Idris said,"), *narrated("Well, ...")], [spoken("? he finished.")]])):
            for system in (False, True):
                with self.subTest(chunks=chunks_p, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks_p, good_p, system))
                    if bad_p is not None and not system:
                        self.assertEqual(NONE, get_verdicts(chunks_p, bad_p, system))
        # A standalone punctuation pause half inside open speech keeps live/saved parity too.
        in_speech = ["Idris said, “Well, '...", "?' he finished.”"]
        in_speech_rows = [[*narrated("Idris said,"), spoken("Well,"), *narrated("...")], [spoken("? he finished.")]]
        for system in (False, True):
            self.assertEqual(ALL, get_verdicts(in_speech, in_speech_rows, system))
        # Adding double quotes inside narration joined with a stripped cut half stays refused on every path.
        tampered = ["Idris looked up. '...", "?' Mara left. “Go home,” he said."]
        tampered_rows = [[*narrated("Idris looked up."), spoken("'...")], [*narrated("? “Mara” left."), *turn]]
        for system in (False, True):
            with self.subTest(tampered=tampered, system=system):
                self.assertEqual(NONE, get_verdicts(tampered, tampered_rows, system))

    def test_a_row_can_keep_one_mark_and_leave_out_another(self):
        go = [spoken("Go home,"), *narrated("he said.")]
        chunks = ["The rain fell. '...", "?' Idris looked up. '", "...' “Go home,” he said."]
        for first, second, third, system in itertools.product(
                ("?' Idris", "? Idris"), ("up. '", "up."), ("...'", "..."), (False, True)):
            batches = [narrated("The rain fell. '..."), narrated(f"{first} looked {second}"), [*narrated(third), *go]]
            with self.subTest(batches=batches, system=system):
                self.assertEqual(ALL, get_verdicts(chunks, batches, system))
        # Behind a half, a chunk with no quotes of its own is compared as it is on its own: by its words.
        chunks, rows = ["“Go home,” he said. '...", "?' Mara left."], [*go, spoken("'...")]
        self.assertEqual(ALL, get_verdicts(chunks, [rows, narrated("? “Mara” left.")]))
        self.assertEqual(ALL, get_verdicts(["Idris ran.", "Mara left."], [narrated("Idris ran."), narrated("“Mara” left.")]))
        self.assertEqual(NONE, get_verdicts(chunks, [rows, narrated("? “Mara” ran.")]))

    def test_a_cut_pause_inside_open_speech_resumes_with_system_rows(self):
        for opener, closer in ("‘’", "''"):
            chunks = [f"Idris said, “Well, {opener}...", f"?{closer} he finished.”"]
            for first, second, system in itertools.product(
                    ([spoken("Well, ...")], [spoken("Well,"), spoken("...")], [spoken(f"Well, {opener}...")]),
                    ([spoken("? he finished.")], [spoken("?"), spoken("he finished.")]), (False, True)):
                with self.subTest(chunks=chunks, first=first, second=second, system=system):
                    self.assertEqual(ALL, get_verdicts(chunks, [[*narrated("Idris said,"), *first], second], system))
            wrong = [[*narrated("Idris said,"), spoken("Well, ...")], narrated("? he finished.")]
            self.assertFalse(any(get_verdicts(chunks, wrong, True)[:2]))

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
                ("At the hearing the judge rose:", "Order!", "They sat."),
                ("As she typed the radio crackled", "Mayday!", "and went dead."),
                ("When he copied the monitor buzzed", "Alert!", "in the dark."),
                ("When he typed the file vanished", "No!", "he groaned."),
                ("While she copied the paper burned", "Watch out!", "she gasped."),
                ("In earlier eras the story", "Beware!", "was sung aloud."),
                ("Before the red printing the command:", "Fire!", "sounded."),
                ("She peeled the tape", "Ouch!", "she gasped.")):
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
        # The verb also decides for guillemets that run against those of the cut pause (#3355).
        rev_guil = list(pq.iter_chunk_quote_analyses(
            ["»…", "!«\n\nI copied the notice «Return by dawn!» twice."]))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (24, 40, "NARRATOR")], rev_guil.get("auto_quote_spans"))
        # The half of the next pause is no quote behind the tag, even when original spans were already present.
        for chunks, make_rows, right_role in (
                (["I copied the notice “Return!” twice. ‘Sorry’ she said „…", "?“"],
                 lambda kind: [[*narrated("I copied the notice", "Return!", "twice."), {"type": kind, "text": "Sorry"},
                                *narrated("she said"), spoken("…")], [spoken("?")]],
                 "SPOKEN"),
                (["The sign read “Keep out!” on the door. I copied the notice “Return!” twice. ‘Sorry’ she said, ‘…", "?’"],
                 lambda kind: [[*narrated("The sign read", "Keep out!", "on the door. I copied the notice", "Return!", "twice."),
                                {"type": kind, "text": "Sorry"}, *narrated("she said,"), spoken("…")], [spoken("?")]],
                 "SPOKEN"),
                (["“...", "?”\n\nI copied the notice “Return!” twice. ‘Sorry’ she said, “Wait for", "me!” She ran."],
                 lambda kind: [[spoken("...")], [spoken("?"), *narrated("I copied the notice", "Return!", "twice."),
                               {"type": kind, "text": "Sorry"}, *narrated("she said,"), spoken("Wait for")],
                               [spoken("me!"), *narrated("She ran.")]],
                 "NARRATOR"),
                (["“...", "?”\n\nI copied the notice “Return!” twice. ‘Go home,’", "she said."],
                 lambda kind: [[spoken("...")], [spoken("?"), *narrated("I copied the notice", "Return!", "twice."),
                               {"type": kind, "text": "Go home,"}], narrated("she said.")],
                 "SPOKEN")):
            for system, kind in itertools.product((False, True), ("SPOKEN", "NARRATOR")):
                with self.subTest(chunks=chunks, system=system, kind=kind):
                    self.assertEqual(ALL if kind == right_role else NONE, get_verdicts(chunks, make_rows(kind), system))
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

    def test_every_other_quote_reads_as_it_does_without_the_cut(self):
        notice = "I copied the notice ‘Return!’ twice."

        def get_reading(chunks, number, shift):
            """-> the spans and the guesses of the chunk, without the pause and the notice"""
            analysis, text = list(pq.iter_chunk_quote_analyses(chunks))[number], chunks[number]
            at, end = text.index(notice), len(text)
            return [[(a - shift, b - shift, role) for a, b, role in analysis.get(key) or ()
                     if b >= shift and b < end and not at <= a < at + len(notice) and text[a + 1:b] not in ("…", "...")]
                    for key in ("auto_quote_spans", "auto_quote_defaults")]

        guessed = 0
        for line in ("The infamous “Hell” mode returned.", "‘Sorry’ she said.", "“Go home!” The door closed.",
                     "The sign read “Keep out!” on the door.", "He turned to the ‘door’ and left.", "‘Go home,’ he said.",
                     "'Go to the Smiths' house.'"):
            for (first, last), whole in itertools.product(CUTS[:2], (f"{line} {notice}", f"{notice} {line}")):
                for before, after in (("She said,", "The bell rang."), ("The sign read", "she said."), ("", "")):
                    plain = get_reading([text for text in (before, whole, after) if text], bool(before), 0)
                    guessed += bool(plain[1])
                    with self.subTest(whole=whole, cut=first, before=before, after=after):
                        self.assertEqual(plain if not before else get_reading([whole, *filter(None, [after])], 0, 0),
                                         get_reading([first, f"{last} {whole}", *filter(None, [after])], 1, len(last) + 1))
                        self.assertEqual(plain if not after else get_reading([*filter(None, [before]), whole], bool(before), 0),
                                         get_reading([*filter(None, [before]), f"{whole} {first}", last], bool(before), 0))
        self.assertGreater(guessed, 10)
        # The reply still decides a guess, as it does in the same chunk without a cut.
        for (first, last), kind, system in itertools.product(CUTS[:2], ("SPOKEN", "NARRATOR"), (False, True)):
            rows = [*narrated("The infamous"), {"type": kind, "text": "Hell"},
                    *narrated("mode returned. I copied the notice", "Return!", "twice.")]
            chunks = [first, f"{last} The infamous “Hell” mode returned. {notice}"]
            with self.subTest(chunks=chunks, kind=kind, system=system):
                self.assertEqual(ALL, get_verdicts(chunks, [[spoken(first[1:])], [spoken(last[:-1]), *rows]], system))
        # An apostrophe closes no quote, and the next chunk can still close a speech.
        for (first, last), (line, quotes) in itertools.product(CUTS[:2], (
                ("‘The boys’ dog ran.\n\n‘He met the girls’ dog.\n\n‘Then he left the boys’ room.\n\n‘He ran.’ Mara left.",
                 ["‘The boys’", "‘Then he left the boys’", "‘He ran.’"]),
                ("She ordered ‘fish an’ chips’ and said “thanks” while whittlin’.", ["‘fish an’", "“thanks”"]))):
            text = f"{last} I copied the notice “Return!” twice. {line}"
            spans = list(pq.iter_chunk_quote_analyses([first, text, "she said."]))[1]["auto_quote_spans"]
            with self.subTest(cut=first, line=line):
                self.assertEqual(["“Return!”", *quotes], [text[a:b + 1] for a, b, _ in spans if a > 0])
        # Where no rule reads the other quotes, a whole pause is still speech.
        for (first, last), kind, system in itertools.product(CUTS[:2], ("SPOKEN", "NARRATOR"), (False, True)):
            chunks = [first, f"{last} Rain.\n\nGive ‘em a hand. ‘…?’ I copied the notice “Return!” twice."]
            rows = [spoken(last[:-1]), *narrated("Rain.", "Give ‘em a hand."), {"type": kind, "text": "…?"},
                    *narrated("I copied the notice", "Return!", "twice.")]
            with self.subTest(chunks=chunks, kind=kind, system=system):
                self.assertEqual(ALL if kind == "SPOKEN" else NONE, get_verdicts(chunks, [[spoken(first[1:])], rows], system))
        # A speech that runs into the chunk is no quote of the rest.
        chunks = ['He said, "Wait for', f'me," he added. The letter said:\n\n"Dear Tom"\n\n{notice} ‘…', "?’"]
        letter = chunks[1].index('"Dear Tom"')
        self.assertEqual([[(letter, letter + 9, "SPOKEN")], []], get_reading(chunks, 1, 0))
        for line, rows in (("‘Go home,’ he said.", [spoken("Go home,"), *narrated("he said.")]),
                           ("The sign read “Keep out!” on the door.", narrated("The sign read", "Keep out!", "on the door."))):
            chunks = ["He said, “Wait for", f"me,” he added. {line} {notice} ‘…", "?’"]
            rows = [spoken("me,"), *narrated("he added."), *rows, *narrated("I copied the notice", "Return!", "twice."), spoken("…")]
            with self.subTest(chunks=chunks):
                self.assertEqual(ALL, get_verdicts(chunks, [[*narrated("He said,"), spoken("Wait for")], rows, [spoken("?")]]))
        # Inside an unclosed carried double-quoted speech, a nested single-quoted pause never narrates the spoken words.
        unclosed = ["He said, “Wait for", "me. I copied the notice ‘Return!’ twice. ‘…", "?’\n\nHe finished.”"]
        self.assertIsNone(list(pq.iter_chunk_quote_analyses(unclosed))[1].get("auto_quote_spans"))
        b0, b2 = [*narrated("He said,"), spoken("Wait for")], [spoken("?"), spoken("He finished.")]
        self.assertTrue(get_verdicts(unclosed, [b0, [spoken("me. I copied the notice ‘Return!’ twice. …")], b2])[0])
        self.assertTrue(get_verdicts(unclosed, [b0, [spoken("me. I copied the notice ‘Return!’ twice."), spoken("…")], b2])[0])
        # So its words are not the narrator's, and the pause is not left out.
        for system in (False, True):
            for rows, verdicts in (([spoken("me. I copied the notice ‘Return!’ twice."), spoken("…")], ALL),
                                   (narrated("me. I copied the notice ‘Return!’ twice."), NONE)):
                with self.subTest(rows=rows, system=system):
                    self.assertEqual(verdicts, get_verdicts(unclosed, [b0, rows, b2], system))
        # A leading single-quoted pause inside a carried speech that closes after a nested quote also keeps speech spoken.
        carry_inner = ["He said, “Wait for ‘...", "?’ I copied the notice ‘Return!’ twice.”"]
        self.assertIsNone(list(pq.iter_chunk_quote_analyses(carry_inner))[1].get("auto_quote_spans"))

    def test_the_reading_without_the_cut_has_the_options_of_the_chunk(self):
        notice = "I copied the notice “Return!” twice."

        def get_reading(chunks, number, shift, options):
            """-> the spans and the guesses in the text behind `shift`, up to the last quote of the line"""
            context = list(pq.iter_chunk_quote_analyses(chunks))[number]["chunk_quote_context"]
            analysis = roxy_system_quotes._analyze_chunk_quotes(chunks[number], {**context, **options}, True, None, None)
            return [[(a - shift, b - shift, role) for a, b, role in analysis.get(key) or ()
                     if len(notice) < a - shift < len(notice) + 14]
                    for key in ("auto_quote_spans", "auto_quote_defaults")]

        for line, options, tails in (
                ("‘We met “Old Tom” by the steps’", {}, (" “…", "?”")),
                ("‘a dogs’ 'b “c”'", {"mixed_siblings": False}, (" “…", "?”")),
                ("‘The Old Mill’ stood there.", {"is_copy": True}, (" “…", "?”")),
                ("‘It is late.’", {"is_copy": True}, (" She said, “Wait", "for me.” He left."))):
            text = f"{notice} {line}"
            with self.subTest(line=line):
                if tails[1] == "?”":
                    plain, cut = get_reading([text], 0, 0, options), get_reading([text + tails[0], tails[1]], 0, 0, options)
                else:
                    plain = get_reading([text + tails[0], tails[1]], 0, 0, options)
                    cut = get_reading(["“…", f"?” {text}{tails[0]}", tails[1]], 1, 3, options)
                self.assertTrue(plain[0])
                self.assertEqual(plain, cut)
        # Each option that a chunk can have goes with it, also `before_asked_her`, which no chunk has before #4305.
        options = dict(mixed_siblings=True, earlier_reading=True, is_copy=True, before_post_carry=True, before_asked_her=True)
        with mock.patch("roxy_quote_regions.analyze_outer_quote_regions") as analyze:
            lara_pause_readings._get_uncut_reading(
                f"?” {notice}", "“…", "", "?”", "", None, {"chunk_quote_context": {**options, "previous_tail": "x"}})
        self.assertEqual({**options, "auto_quote_roles": True, "next_head": "", "allow_open_end": False}, analyze.call_args.kwargs)
        # A speech that runs out of the chunk is not a part of the rest, and the quotes in it bind nothing there.
        chunks = ["“…", f"?” {notice} Mara yelled ‘Run!’ Tom said. She said, “The ‘old’ man", "me.’” She ran."]
        spans = list(pq.iter_chunk_quote_analyses(chunks))[1]["auto_quote_spans"]
        self.assertIn("SPOKEN", [role for a, _, role in spans if a == chunks[1].index("‘Run!’")])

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
                ("NARRATOR", "On Monday he wrote a letter titled", "and left."),
                ("NARRATOR", "When she sat down, she wrote a story called", "twice."),
                ("NARRATOR", "She wrote an article entitled", "in May."),
                ("NARRATOR", "In pencil she had written the following words:", "Then she left."),
                ("NARRATOR", "It was printed in white letters: he copied the words:", "Then he left."),
                ("NARRATOR", "These letters\nspell the end. He typed its title", "twice."),
                ("NARRATOR", "“First,” copied the", "which was late."),
                ("NARRATOR", "She copied that notice", "twice."),
                ("NARRATOR", "The clerk that copied the notice", "left early."),
                ("NARRATOR", "The clerk that copies the notice", "left early."),
                ("NARRATOR", "The clerk that types the notice", "left early."),
                ("SPOKEN", "The guard that shouts the order", "opened the gate."),
                ("SPOKEN", "He heard those commands", "from the tower."),
                ("SPOKEN", "She heard the most urgent", "from the bridge."),
                ("SPOKEN", "The guard that heard the order", "opened the gate."),
                ("SPOKEN", "He heard its warning", "across the bay."),
                ("SPOKEN", "She heard that", "which rang out."),
                ("SPOKEN", "She heard that", "that rang out."), ("SPOKEN", "She heard that order", "and ran."),
                ("SPOKEN", "She heard a muffled", "from the cellar."), ("SPOKEN", "He heard a loudly shouted", "from the cellar."),
                ("SPOKEN", "SHE HEARD THE", "THAT RANG OUT."), ("SPOKEN", "They cried the word", "in the square."),
                ("SPOKEN", "He said the words", "aloud."),
                # The words before a form that is also a noun prove the verb.
                ("NARRATOR", "Nela copies the notice", "twice."), ("NARRATOR", "The boys paint the sign", "every spring."),
                ("NARRATOR", "She sat copying the notice", "by the lamp."), ("NARRATOR", "Did she copy the notice", "or not?"),
                ("NARRATOR", "They were printing the notice", "in red."), ("NARRATOR", "In chalk the message", "glowed."),
                ("SPOKEN", "The boy shouts the word", "all day."), ("SPOKEN", "The guards shout the word", "all day."),
                ("SPOKEN", "On hearing the call", "she froze."), ("SPOKEN", "She keeps hearing the words", "in her sleep."),
                ("SPOKEN", "You hear a voice shouting this name:", "It fades."),
                ("SPOKEN", "I hear the guard shout out the word", "at every stop."),
                ("SPOKEN", "Mara heard a voice whisper", "in the dark."), ("SPOKEN", "He heard Tom’s", "from the hall."),
                ("SPOKEN", "She heard a man say", "twice."), ("SPOKEN", "She heard a voice shouting", "twice."),
                ("SPOKEN", "She heard a voice softly", "from the hall."),
                ("SPOKEN", "She heard the voices", "all night."), ("SPOKEN", "Listen to my", "for once."),
                ("SPOKEN", "He heard the crowd:", "They ran."),
                ("SPOKEN", "A guard near the gate who shouts the order", "ran."), ("NARRATOR", "Who copies the notice", "twice?"),
                ("NARRATOR", "At noon she copies the notice", "twice."), ("NARRATOR", "At noon they emboss the label", "in gold."),
                ("NARRATOR", "Mara e-mailed the notice", "twice."), ("NARRATOR", "The clerk was copying the notice", "twice."),
                ("NARRATOR", "He had been copying the notice", "all day."), ("NARRATOR", "He was quietly copying the notice", "twice."),
                ("NARRATOR", "Copying the notice", "took an hour."), ("NARRATOR", "As she copied the notice", "twice."),
                ("NARRATOR", "She copied the notice", "the man had pinned up there."),
                # The negated verb is another one, and this one has its own subject or needs none.
                ("SPOKEN", "Not until she heard the", "from the bridge did she run."),
                ("SPOKEN", "Not until Mara heard the", "from the bridge did she run."),
                ("SPOKEN", "Not until the old guard heard the", "from the bridge did she run."),
                ("SPOKEN", "He had never slept before Mara heard the", "from the bridge."),
                ("SPOKEN", "She did not stir until the old guard heard the", "from the bridge."),
                ("NARRATOR", "It was not late yet he copied the notice", "twice."),
                ("NARRATOR", "He did not wait before copying the notice", "twice."),
                ("NARRATOR", "She never spoke as she copied the notice", "twice."),
                # Another clause, another sentence or the writer of the quote is no tag.
                ("NARRATOR", "She copied the notice", "and Tom shouted for her."),
                ("NARRATOR", "She copied the notice", "twice and shouted for Tom."),
                ("NARRATOR", "She copied the notice", "twice. Tom shouted for her."),
                ("NARRATOR", "She copied the notice", "He shouted for Tom."),
                ("NARRATOR", "She copied the notice", "The guard shouted for Tom."),
                ("NARRATOR", "She copied the notice", "for the guards who shouted."),
                ("NARRATOR", "She copied the notice", "her brother had printed on the card."),
                # What follows describes the quote, or the clause before it is not fronted.
                ("NARRATOR", "They copy the notice", "printed on the card."),
                ("NARRATOR", "While he slept she copied the notice", "posted by the door."),
                ("NARRATOR", "In the hall she sat copying the notice", "hung there by Tom."),
                ("NARRATOR", "The man who copied the notice", "left the room."),
                ("NARRATOR", "He smiled as he copied the notice", "hung there by Tom."),
                ("NARRATOR", "He sat down as he copied the notice", "hung there by Tom."),
                ("SPOKEN", "It was a year before we heard the words", "mentioned again.")):
            self.assert_verb_role(role, lead, tail)

    def test_a_verb_has_only_its_own_forms(self):
        # The stem gets its silent `e` back, loses its doubled consonant or takes `-es`, and `-ied` comes from `-y`.
        for pattern, forms, others in (
                (lara_pause_readings._WRITING_VERB,
                 "print prints printed printing type types typed typing copy copies copied copying jot jots jotted jotting "
                 "emboss embosses embossed embossing sketch sketches sketched sketching fax faxes erase erases erased erasing "
                 "tape tapes taped paste pastes pasted carve carves smudge smudges scribble scribbles italicize italicises "
                 "engrave engraves edit edits edited editing letter letters paint paints e-mails emailed post posts "
                 "write writes wrote written writing rewrote",
                 "typ typs eras tap taps past pasts carv smudg scribbl engrav copi copys copyed jott jotts jote pine pines "
                 "embosse sketchs faxs edite edites lettere paintes poste note noted noting glue glued mount mounted nail nails "
                 "bolded fade faded peel peeled picture pictured mail postman printer"),
                (lara_pause_readings._UTTERING_VERB,
                 "cry cries cried crying reply replies replied replying shout shouts shouted shouting ask asks said",
                 "crie cryed crys repli replys say says saying shouter")):
            for form in forms.split():
                with self.subTest(form=form):
                    self.assertRegex(form, rf"^{pattern}$")
            for form in others.split():
                with self.subTest(other=form):
                    self.assertNotRegex(form, rf"^{pattern}$")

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
                ("She copied who's", "on the slate."), ("He copied where's", "on the slate."),
                ("She heard the man read", "from the page."), ("She heard the clerk copy", "from the page."),
                ("She heard the man slowly read", "from the sign."),
                ("She heard the clerk quietly copy", "onto the card."),
                ("She heard the guard read aloud", "from the wall."),
                ("She heard her read", "from the page."),
                ("You should have heard her recite", "at the hall."),
                # Finite verbs after text nouns, fronted nominal gerunds, non-writing verbs, and `in <word>` nouns.
                ("As she typed the radio crackled", "and went dead."),
                ("When he copied the monitor buzzed", "in the dark."),
                ("When he typed the file vanished", "he groaned."),
                ("While he wrote the show started", "someone hissed."),
                ("At the public hearing a sign", "hung over the door."),
                ("During a brief hearing the banner", "fell down."),
                ("Before the red printing the command:", "sounded."),
                ("In earlier eras the story", "was sung aloud."),
                ("In past eras the warning:", "was spoken."),
                ("In one cry a sign", "fell down."),
                ("In one letter the order:", "he shouted."),
                ("Very bold the notice", "sounded."),
                ("Old fads the magazine", "mocked."),
                ("Rain faded the banner", "she sighed."),
                ("She peeled the tape", "she gasped."),
                ("He mounted the wall", "he yelled."),
                # A noun before its own relative clause, in every form that a verb can share.
                ("The last cry the crowd", "roared."), ("Her cries the neighbours", "ignored."),
                ("The boy's shouts the", "wind took."), ("The letters the postman", "brought."),
                ("The copy the boy", "dropped."), ("The two prints the dealer", "sold."), ("Red paint the colour", "of rust."),
                ("On the hearing the judge", "ruled."), ("In letters the king", "begged."), ("In prints the dealer", "excelled."),
                ("After the first printing the editor", "laughed."), ("The hearing aid the", "brand sold."),
                ("The boy's shouts the order", "drowned."), ("The man of letters the notice", "had angered left."),
                ("James posts the notice", "twice."), ("The boy post the notice", "fell."),  # Either form could be a noun.
                ("On Monday letters the word", "stood out."), ("In the letters the words", "stood out."),
                ("In its letters the words", "stood out."), ("In bold print the words", "stood out."),
                ("In loud cries the order", "rang out."),
                # A second clause, or a speech with its own tag, behind the copied text.
                ("As she typed the notice called", "twice."), ("She copied the notice", "cried the man."),
                ("She copied the notice", "everyone cheered."), ("She copied the notice", "someone gasped."),
                ("She copied the notice", "he groaned softly."), ("She heard the man read:", "They sat."),
                ("She heard the clerk copy:", "They sat."), ("She heard the clerk write down:", "They sat."),
                ("She heard the guard read aloud:", "They sat."), ("She heard the guards came:", "They sat."),
                ("He heard the song she sang:", "They sat."), ("She heard her shout about words", "all day."),
                ("While they painted the captain yelled:", "and pointed."), ("If you post the letter the clerk", "nods."),
                ("As he painted the sign called", "the crowd cheered."), ("She copied the notice", "he groaned."),
                ("She copied the notice", "the crowd cheered."), ("She copied the sign:", "Then she left."),
                # Somebody or something heard, with its name or title.
                ("He heard the singer", "on the radio."), ("She heard the sergeant", "leave the room."),
                ("He heard the song", "twice."), ("They heard the crowd sing", "all night."),
                ("She heard the children play", "outside."), ("He listened to the wind", "in the trees."),
                # Negated verb with an adverb (`never before`, `not yet`, `not then`) still negates the verb.
                ("The poor girl had never before heard the", "in her life."),
                ("She had not yet copied the notice", "at dawn."),
                ("He did not then copy the notice", "onto the card."),
                ("She hadn't yet copied the notice", "at noon."),
                # Physical written carriers are no spoken utterances behind hearing or speech verbs.
                ("She heard the sign", "rattle in the wind."),
                ("She heard the notice", "flutter in the wind."),
                ("She heard the plaque", "crack in the cold."),
                ("He heard the board", "creak under his feet."),
                ("She heard the card", "slide under the door."),
                ("He heard the page", "tear in half."),
                ("She heard the inscription", "scrape against the rock."), ("She heard the passage", "tear."),
                ("She heard the text", "crackle in the fire."), ("She heard the posting", "flap."),
                ("When he shouted the sign", "fell from the door."),
                ("As she whispered the plaque", "dropped to the floor."),
                ("While he yelled the placard", "blew away."),
                ("After he replied the notice", "slipped off the door."),
                ("When he cried the notice", "hung above him."),
                ("While she whispered the inscription", "glowed on the stone."),
                ("After hearing the sign", "fell from the wall."),
                ("Hearing the sign", "creak, she stopped."),
                # Non-writing physical or state verbs stay open even without a short trailing tag.
                ("She peeled the tape", "off the wooden crate."),
                ("She peeled the tape", "she gasped in pain."),
                ("She peeled the label", "from the glass jar."),
                ("He mounted the wall", "and leaped down."),
                ("He mounted the board", "and jumped off."),
                ("She pictured the story", "in her mind."),
                ("He nailed the board", "to the wooden shed."),
                ("He glued the plate", "back together."),
                # Adjective+noun, possessive, and container `in` phrases are no proven verb subjects or media.
                ("The loud cries the notice", "provoked all night."),
                ("The sudden shouts the sign", "caused in the yard."),
                ("The angry yells the plaque", "drew from the mob."),
                ("Two letters the command", "carried in the dark."),
                ("Old posts the order", "shook in the wind."),
                ("The wooden posts the warning", "shook all night."),
                ("The boy's shout the sign", "drew from the crowd."),
                ("The guard's post the order", "reached at dawn."),
                ("The king's letter the command", "followed at noon."),
                ("The brass post the command", "shook in the yard."),
                ("The glass frame the order", "shattered at once."),
                ("The endless cry the sign", "drew from the mob."),
                ("The nervous whisper the plaque", "drew from the room."),
                ("In old tapes the order", "played back aloud."),
                ("In old letters the command", "reached the tower."),
                ("In bold the command", "rang from the roof."),
                ("In brief texts the order", "came from the bridge."),
                # Own tags with `I`, proper names, or prepositional tails, and fronted/zero-relative finite tails.
                ("When she copied the notice", "he shouted at her."),
                ("When she copied the notice", "he gasped in fear."),
                ("As she typed the letter", "I gasped."),
                ("She copied the notice", "I froze."),
                ("While he copied the note", "Mara shouted."),
                ("While she painted the sign", "Tom yelled."),
                ("When he shouted the message", "fell from the door."),
                ("Loud cries the order", "provoked all night."),
                ("When he wrote the warning", "came from the roof."),
                ("While he copied the words", "burst from the doorway."),
                ("As she typed the message", "blared from the horn."),
                ("In printing the order", "came from the yard."),
                ("During printing the command", "came from outside."),
                # The negated verb is still to come behind any run of adverbs, with or without commas.
                ("She had not ever before heard the", "in her life."), ("She had not as yet heard the", "in her life."),
                ("She had never until then heard the", "in her life."), ("She had never, until that day, heard the", "in her life."),
                ("She had never before this evening heard the", "in her life."),
                ("She had never so much as heard the", "in her life."), ("She had never once before copied the notice", "by hand."),
                ("She did not even then copy the notice", "by hand."), ("She was not then copying the notice", "by hand."),
                ("She could no longer so easily copy the notice", "by hand."),
                ("She left without so much as copying the notice", "by hand."),
                ("No one had before heard the", "in her life."), ("Nobody could have until then heard the", "in her life."),
                ("She failed even then to copy the notice", "by hand."), ("He cannot yet have copied the notice", "by hand."),
                # A tag can have any subject, a verb before its speaker, or an auxiliary.
                ("She copied the notice", "Mrs. Reed cried."), ("She copied the notice", "Capt. Hale shouted from the stairs."),
                ("She copied the notice", "Mara and Tom shouted."), ("She copied the notice", "he and Mara shouted."),
                ("She copied the notice", "Mara and he shouted."), ("She copied the notice", "the guard was screaming."),
                ("She copied the notice", "both men shouted."), ("She copied the notice", "one of the guards shouted."),
                ("She copied the notice", "the man in the hall bellowed."), ("She copied the notice", "her mother called from the hall."),
                ("She copied the notice", "her brother suddenly yelled."), ("She copied the notice", "the guard was shouting."),
                ("She copied the notice", "came a cry from the hall."), ("She copied the notice", "everyone was cursing."),
                ("She copied the notice", "I was crying."), ("She copied the notice", "his old aunt from the farm sobbed."),
                ("She copied the notice", "came the reply."), ("She copied the notice", "was the answer."),
                # The quote is the subject of the clause behind a fronted one, whatever stands before `when`.
                ("But when he copied the notice", "fell off the wall."), ("That night when he copied the notice", "fell off the wall."),
                ("When he copied the notice", "suddenly fell off the wall."), ("In letters the words", "again and again."),
                ("If he copied the notice", "would ring out."), ("Unless he copied the notice", "would be lost."),
                ("By copying the notice", "was saved."), ("Upon quickly copying the notice", "fell off the wall."),
                ("That night as she typed the radio called", "crackled in the hall."),
                # No verb of hearing or writing. `past` is no form of `pasted`.
                ("She noticed the", "which echoed."), ("She noted the", "which rang out."), ("I caught the", "that came."),
                ("She walked past the", "that hung there."), ("It was not the", "that I wanted."), ("She read the notice", "twice.")):
            self.assert_verb_role(None, lead, tail)


if __name__ == "__main__":
    unittest.main()
