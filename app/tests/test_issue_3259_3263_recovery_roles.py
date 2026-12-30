"""Step 1 recovery must preserve the roles settled by quote marks."""

import json
import re
import unittest

import bracket_roles
import pass_quality as pq
import three_pass_generate as worker
from tests.test_issue_3250_3098_step1_recovery import (
    CHUNK1_QUOTED, PARA_A, PARA_B, _Step1CancelHarness, _drop_comma, _exact_regions, _refusal_fields,
)
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY


def _flip(rows, index):
    changed = list(rows)
    changed[index] = dict(rows[index], type="NARRATOR" if rows[index]["type"] == "SPOKEN" else "SPOKEN")
    return changed


def _options(chunks, mode="auto", **settings):
    controls = dict(segmentation=mode, auto_quote_roles=True, quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True, **settings)
    resolutions = worker.get_step1_quote_resolutions(chunks, controls)
    return dict(segment_controls=controls, quote_resolutions=resolutions, resolutions=[r or "clean" for r in resolutions],
                auto_quote_roles=worker.get_segment_auto_quote_policy(controls), **settings)


class RecoveryRolesTests(unittest.TestCase):
    def test_single_and_double_speech_keep_their_exact_roles(self):
        for text, spoken in (
                ("‘He said run to me,’ she said. Then she left.", "He said run to me,"),
                ("‘He said “run” to me,’ she said. Then she left.", "He said run to me,"),
                ("“He said ‘run’ to me,” she said. Then she left.", "He said ‘run’ to me,"),
                ("‘Don’t say “go” if she’s here,’ he said. The boys’ coats hung there.",
                 "Don’t say go if she’s here,")):
            rows = pq.split_outer_quote_regions(text)
            self.assertEqual(["SPOKEN", "NARRATOR"], [r["type"] for r in rows])
            self.assertEqual(spoken, rows[0]["text"])
            for auto in (True, False):
                with self.subTest(text=text, auto=auto):
                    def matches(saved, text=text, auto=auto):
                        return pq.is_completed_prefix_matching(saved, [text], 1, auto_quote_roles=auto)

                    self.assertTrue(matches(rows))
                    self.assertFalse(matches([]))
                    for i in range(2):
                        self.assertFalse(matches(_flip(rows, i)))
                        self.assertFalse(matches([dict(r, text=r["text"] + " changed") if j == i else r
                                                  for j, r in enumerate(rows)]))
                        if "’" in rows[i]["text"]:
                            self.assertFalse(matches([dict(r, text=r["text"].replace("’", "")) for r in rows]))

    def test_single_quote_mentions_and_possessives_keep_literal_marks(self):
        for text in ("The boys’ coats don’t fit.", "He cast ‘Ice Bolt’ at the wall. ‘Run!’ she said."):
            self.assertEqual([], pq.split_outer_quote_regions(text))
            self.assertTrue(pq.is_completed_prefix_matching([dict(type="NARRATOR", text=text)], [text], 1))
            self.assertFalse(pq.is_completed_prefix_matching(
                [dict(type="NARRATOR", text=text.replace("’", ""))], [text], 1))

    def test_cancelled_auto_run_refuses_each_changed_type_even_with_a_stale_label(self):
        harness = _Step1CancelHarness(CHUNK1_QUOTED + "\n\n" + PARA_B)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertEqual(["quote_presegmented"], checkpoint["resolutions"])
        for labels in (checkpoint["resolutions"], ["clean"], []):
            saved = dict(checkpoint, resolutions=labels)
            self.assertEqual([], _refusal_fields(harness, saved))
            for i in range(len(saved["segmented"])):
                with self.subTest(index=i, labels=labels):
                    altered = dict(saved, segmented=_flip(saved["segmented"], i))
                    self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, altered))

    def test_settled_roles_bind_beside_exact_and_accepted_model_rows(self):
        for chunks in ([CHUNK1_QUOTED, PARA_A], [PARA_A, CHUNK1_QUOTED]):
            options = _options(chunks)
            index = chunks.index(CHUNK1_QUOTED)
            self.assertEqual("quote_presegmented", options["quote_resolutions"][index])
            for model in (_exact_regions, _drop_comma):
                batches = [model(t) if t == PARA_A else _exact_regions(t) for t in chunks]
                rows = sum(batches, [])
                for counts in (None, list(map(len, batches))):
                    with self.subTest(index=index, counts=counts, model=model):
                        def matches(saved, chunks=chunks, counts=counts, options=options):
                            return pq.is_completed_prefix_matching(saved, chunks, 2, segment_chunk_counts=counts,
                                                                   **options)

                        self.assertTrue(matches(rows))
                        for offset in range(len(batches[index])):
                            self.assertFalse(matches(_flip(rows, offset + (len(batches[0]) if index else 0))))

    def test_model_only_recovery_keeps_required_roles(self):
        text = "“Stop!” Lena said. Then she waited."
        rows = _exact_regions(text)
        for system in (False, True):
            options = _options([text], "llm", model_system=system)
            self.assertEqual([None], options["quote_resolutions"])
            for counted in (False, True):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, [text], 1, segment_chunk_counts=[2] if counted else None, **options))
                for body in (text, " ".join(row["text"] for row in rows)):
                    for role in ("NARRATOR", "SPOKEN"):
                        with self.subTest(system=system, counted=counted, body=body, role=role):
                            self.assertFalse(pq.is_completed_prefix_matching(
                                [dict(type=role, text=body)], [text], 1,
                                segment_chunk_counts=[1] if counted else None, **options))

    def test_llm_retry_and_interrupted_worker_keep_tagged_single_speech(self):
        from itertools import product

        from fastapi import HTTPException
        from generate_script import LLMGenParams
        from routers import script
        from tests.test_recovery_validation_matrix import ReviewRegressionTests

        # An unresolved cut after the saved speech makes the interrupted
        # worker check the prefix before reporting the cut.
        helper = ReviewRegressionTests()
        lead = helper.PLAQUE.format("Cade") + " " + helper.LEAD
        suffix = helper._records(lead + " Cade, who had brought the records.", len(lead))
        tag = "Inez said. Then she waited."
        flags = (False, True)
        for marks, retain, system, strict, joined in product(("‘’", "''"), flags, flags, flags, flags):
            quote = f"{marks[0]}Stop now!{marks[1]}"
            text = f"{quote} {tag}"
            records = [dict(text=text, continues_paragraph_to_next=False), *suffix]
            analysis = next(pq.iter_chunk_quote_analyses([r["text"] for r in records], auto_quote_roles=False))
            params = LLMGenParams(segmentation="llm", model_system=system, quoted_must_be_spoken=strict)
            spec = dict(params=vars(params), chunk_digests=worker.get_segment_chunk_digests(records))
            body = quote if retain else "Stop now!"
            rows = ([dict(type="NARRATOR", text=f"{body} {tag}")] if joined else
                    [dict(type="SPOKEN", text=body), dict(type="NARRATOR", text=tag)])
            live = worker.validate_segment_for_params(text, rows, params, analysis)
            self.assertEqual(not (joined and strict), live["passed"], live["findings"])
            if not live["passed"]:
                self.assertIn(("quote_region_misclassified", "settled_single_quote"),
                              [(f["code"], f.get("rule")) for f in live["findings"]])
            for counted in flags:
                saved = dict(stage="segment", chunks_done=2, resolutions=["clean", "clean"],
                             segmented=[*rows, dict(type="NARRATOR", text=suffix[0]["text"])])
                if counted:
                    saved["segment_chunk_counts"] = [len(rows), 1]
                case = dict(marks=marks, retain=retain, joined=joined, system=system, strict=strict, counted=counted)
                with self.subTest(path="retry", **case):
                    if live["passed"]:
                        cut = script._get_verified_checkpoint_cut(saved, records, spec)
                        self.assertEqual("unresolved_source_cut", cut["code"])
                    else:
                        with self.assertRaises(HTTPException) as err:
                            script._get_verified_checkpoint_cut(saved, records, spec)
                        self.assertEqual(409, err.exception.status_code)
                with self.subTest(path="worker", **case):
                    if live["passed"]:
                        cut = worker.get_interrupted_checkpoint_cut(records, saved, vars(params))
                        self.assertEqual("unresolved_source_cut", cut["code"])
                    else:
                        with self.assertRaisesRegex(ValueError, "interrupted source prefix"):
                            worker.get_interrupted_checkpoint_cut(records, saved, vars(params))

    def test_model_only_resume_checks_both_forms_of_settled_single_quote_evidence(self):
        for opener, closer in (("‘", "’"), ("'", "'")):
            stop = f"{opener}Stop now!{closer}"
            word = f"{opener}stop{closer}"
            mixed = f"{stop} Inez said. “Ready?” Ada asked."
            term = f"He saw the word {word} on the wall."
            separate = [dict(type="SPOKEN", text="Stop now!"), dict(type="NARRATOR", text="Inez said."),
                        dict(type="SPOKEN", text="Ready?"), dict(type="NARRATOR", text="Ada asked.")]
            for chunk, good, bad in (
                    (mixed, separate, [dict(type="NARRATOR", text="Stop now! Inez said."), *separate[2:]]),
                    (mixed, separate, [dict(type="NARRATOR", text=f"{stop} Inez said."), *separate[2:]]),
                    (term, [dict(type="NARRATOR", text=term)],
                     [dict(type="NARRATOR", text="He saw the word"), dict(type="SPOKEN", text=word),
                      dict(type="NARRATOR", text="on the wall.")])):
                for system in (False, True):
                    options = _options([chunk], "llm", model_system=system)
                    for rows, accepted in ((good, True), (bad, False)):
                        for counts in (None, [len(rows)]):
                            with self.subTest(chunk=chunk, system=system, counts=counts, accepted=accepted):
                                self.assertEqual(accepted, pq.is_completed_prefix_matching(
                                    rows, [chunk], 1, segment_chunk_counts=counts, **options))

    def test_cancelled_llm_run_cannot_resume_a_narrated_single_quote(self):
        tag = "Inez said. Then she waited. " + PARA_A
        text = "‘Stop now!’ " + tag
        harness = _Step1CancelHarness(text + "\n\n" + PARA_B,
                                      config_overrides={"three_pass_segmentation": "llm"})
        self.addCleanup(harness.close)
        split = [dict(type="SPOKEN", text="Stop now!"), dict(type="NARRATOR", text=tag)]
        receipt, checkpoint, cancelled = harness.run_and_cancel(lambda _: split)
        self.assertTrue(cancelled)
        self.assertEqual("llm", receipt["spec"]["params"]["segmentation"])
        self.assertEqual(split, checkpoint["segmented"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        joined = dict(checkpoint, segmented=[dict(type="NARRATOR", text=text)], segment_chunk_counts=[1])
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, joined))

    def test_retry_keeps_a_compact_reply_that_the_worker_accepted(self):
        text = "‘Keep going,’ Inez said. Then she waited."
        harness = _Step1CancelHarness(
            text + "\n\n" + PARA_A + "\n\n" + PARA_B, chunk_size=400, state_extra={"model_system": True},
            config_overrides={"three_pass_segmentation": "llm", "three_pass_pass1_format": "compact"})
        self.addCleanup(harness.close)

        def narrate(prompt):
            return [dict(n=int(number), type="NARRATOR") for number in re.findall(r"^N(\d+): ", prompt, re.M)]

        # Recreate the pre-#4419 reading only when writing the legacy checkpoint.
        analyze = worker.iter_chunk_quote_analyses
        with patch_family(THREE_PASS_FAMILY, "iter_chunk_quote_analyses",
                          side_effect=lambda *a, **kw: analyze(*a, **{**kw, "earlier_reading": True})):
            _, checkpoint, cancelled = harness.run_and_cancel(narrate)
        self.assertTrue(cancelled)
        self.assertEqual(["compact"], checkpoint["resolutions"])
        self.assertEqual(["NARRATOR"], [row["type"] for row in checkpoint["segmented"]])
        self.assertTrue(checkpoint["segmented"][0]["text"].startswith(text))
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, dict(checkpoint, resolutions=["clean"])))

    def test_retry_refuses_a_compact_dash_tag_changed_to_speech(self):
        harness = _Step1CancelHarness(
            "— Va, dit-il.\n\n" + PARA_A + "\n\n" + PARA_B, chunk_size=400, state_extra={"model_system": True},
            config_overrides={"three_pass_segmentation": "llm", "three_pass_pass1_format": "compact"})
        self.addCleanup(harness.close)

        def narrate(prompt):
            return [dict(n=int(number), type="NARRATOR") for number in re.findall(r"^N(\d+): ", prompt, re.M)]

        _, checkpoint, cancelled = harness.run_and_cancel(narrate)
        self.assertTrue(cancelled)
        self.assertEqual(["compact"], checkpoint["resolutions"])
        speech, narration = checkpoint["segmented"]
        self.assertEqual(dict(type="SPOKEN", text="Va,"), speech)
        self.assertTrue(narration["text"].startswith("dit-il. "))
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        # The compact worker keeps the split of a unit that holds speech and its tag.
        edited = [speech, dict(type="SPOKEN", text="dit-il."),
                  dict(narration, text=narration["text"].removeprefix("dit-il. "))]
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(
            harness, dict(checkpoint, segmented=edited, segment_chunk_counts=[3])))

    def test_quotes_only_and_lexical_use_the_worker_split(self):
        pause = "“…” Lena said nothing."
        for mode, text in (("quotes", "No speech here."),
                           ("quotes", "‘He said “run” to me,’ she said. Then she left."),
                           ("lexical", "The word “pause” means a break. “Go!” she said."),
                           ("quotes", pause),
                           ("lexical", pause)):
            options = _options([text], mode)
            rows, label, _ = worker.get_step1_quote_decisions([text], options["segment_controls"])[0]
            self.assertIsNotNone(label)
            with self.subTest(mode=mode, text=text):
                self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, **options))
                for i in range(len(rows)):
                    self.assertFalse(pq.is_completed_prefix_matching(_flip(rows, i), [text], 1, **options))
                if text == pause:
                    self.assertEqual([dict(type="SPOKEN", text="…"), dict(type="NARRATOR", text="Lena said nothing.")], rows)
                    for counted in (False, True):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            rows, [text], 1, segment_chunk_counts=[2] if counted else None, **options))
                        retained = [dict(rows[0], text="“…”"), rows[1]]
                        for variant, want in ((retained, True), (_flip(retained, 0), False)):
                            self.assertEqual(want, pq.is_completed_prefix_matching(
                                variant, [text], 1, segment_chunk_counts=[2] if counted else None, **options))
                        for merged in (pause, " ".join(row["text"] for row in rows)):
                            with self.subTest(counted=counted, merged=merged):
                                self.assertFalse(pq.is_completed_prefix_matching(
                                    [dict(type="NARRATOR", text=merged)], [text], 1,
                                    segment_chunk_counts=[1] if counted else None, **options))

    def test_pause_and_model_continuation_do_not_hide_other_type_edits(self):
        for chunks in (["“Go!” she said. “…” he added."], ["“We left", "the pier,” she said."],
                       ["“Go!” she said.", "‘He said “run” to me,’ she said."]):
            opts = _options(chunks)
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertIsNotNone(opts["quote_resolutions"][0])
            batches = [a["regions"] for a in analyses]
            saved = sum(batches, [])
            for counts in (None, list(map(len, batches))):
                with self.subTest(chunks=chunks, counts=counts):
                    def matches(rows, chunks=chunks, counts=counts, opts=opts):
                        return pq.is_completed_prefix_matching(rows, chunks, len(chunks),
                                                               segment_chunk_counts=counts, **opts)

                    self.assertTrue(matches(saved))
                    for index in range(len(batches[0])):
                        self.assertFalse(matches(_flip(saved, index)))

    def test_forced_quotes_with_system_enabled_still_use_the_book_roles(self):
        text = "[Open]\n\n“Go!” she said."
        roles = bracket_roles.get_bracket_roles({"square": "system"})
        opts = _options([text], "quotes", model_system=True, bracket_roles=roles)
        rows = [dict(type="NARRATOR", text="[Open]", bracket_role="system"),
                dict(type="SPOKEN", text="Go!"), dict(type="NARRATOR", text="she said.")]
        self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, **opts))
        for i in range(len(rows)):
            self.assertFalse(pq.is_completed_prefix_matching(_flip(rows, i), [text], 1, **opts))

    def test_retained_model_marks_cannot_hide_a_neighboring_role_change(self):
        settled = "“The rain stopped,” she said."
        model = "“Stay.”"
        for chunks in ([model, settled], [settled, model]):
            opts = _options(chunks)
            self.assertIsNone(opts["quote_resolutions"][chunks.index(model)])
            for model_role in ("NARRATOR", "SPOKEN"):
                saved = [dict(type=model_role, text=model)]
                start = chunks.index(settled)
                saved[start:start] = pq.split_outer_quote_regions(settled)
                # The marks show that the model's chunk is one speech, so its narration does not resume (#4595).
                self.assertEqual(model_role == "SPOKEN", pq.is_completed_prefix_matching(saved, chunks, 2, **opts))
                for i in (start, start + 1):
                    self.assertFalse(pq.is_completed_prefix_matching(_flip(saved, i), chunks, 2, **opts))

    def test_model_and_guessed_roles_stay_free(self):
        for mode, text in (("llm", "“Go!” she said."), ("auto", "She studied “The road home” yesterday.")):
            options = _options([text], mode)
            if mode == "llm":
                options["segment_controls"] = dict(
                    options["segment_controls"], quoted_must_be_spoken=False, unquoted_must_be_narrator=False)
            self.assertEqual([None], options["quote_resolutions"])
            self.assertTrue(pq.is_completed_prefix_matching([dict(type="NARRATOR", text=text)], [text], 1, **options))
        text = "“Level up!”"
        saved = bracket_roles.get_model_system_rows([dict(type="SYSTEM", text="Level up!")])
        options = _options([text], model_system=True)
        self.assertTrue(pq.is_completed_prefix_matching(saved, [text], 1, **options))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(saved, 0), [text], 1, **options))

    def test_bracket_role_survives_narration_splits_but_cannot_hide_a_type_edit(self):
        text = "He waited.\n\n[Hello?]\n\nNothing moved. “Go!” she said."
        for choice in ("speech", "system"):
            roles = bracket_roles.get_bracket_roles({"square": choice})
            options = _options([text], bracket_roles=roles)
            analysis = next(pq.iter_chunk_quote_analyses([text], bracket_roles=roles))
            rows, counts = bracket_roles.get_bracket_role_rows(
                text, analysis["regions"], bracket_roles.get_bracket_paragraphs(text, analysis, roles))
            self.assertEqual(1, counts["applied"])
            self.assertIsNotNone(options["quote_resolutions"][0])
            self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, **options))
            for i in range(len(rows)):
                with self.subTest(choice=choice, index=i):
                    self.assertFalse(pq.is_completed_prefix_matching(_flip(rows, i), [text], 1, **options))

    def test_split_requires_complete_rows_and_backed_labels(self):
        text = "Nia: “Go!”\n\nShe looked back."
        rows = pq.split_outer_quote_regions(text)
        self.assertEqual("Nia", rows[0]["source_label"])
        options = _options([text])
        self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, **options))
        for bad in (rows[:-1], rows + [rows[-1]], [None], [dict(rows[0], text=None), rows[1]],
                    [dict(rows[0], text=""), rows[1]], [dict(rows[0], source_label="Dan"), rows[1]]):
            with self.subTest(rows=bad):
                self.assertFalse(pq.is_completed_prefix_matching(bad, [text], 1, **options))

    def test_retained_marks_and_joined_rows_still_enforce_single_role_rows(self):
        chunks = [CHUNK1_QUOTED, PARA_A]
        options = _options(chunks)
        exact = _exact_regions(CHUNK1_QUOTED)
        self.assertEqual("SPOKEN", exact[1]["type"])
        self.assertEqual("NARRATOR", exact[2]["type"])
        self.assertEqual("SPOKEN", exact[3]["type"])
        retained = [dict(r, text=f"“{r['text']}”") if i == 3 else dict(r) for i, r in enumerate(exact)]
        joined = exact[:2] + [dict(type="NARRATOR", text=exact[2]["text"] + " " + exact[3]["text"])] + exact[4:]
        joined_marks = (exact[:2]
                        + [dict(type="NARRATOR", text=exact[2]["text"] + f" “{exact[3]['text']}”")]
                        + exact[4:])
        exact_opts = _options([CHUNK1_QUOTED])
        for label, rows, expected in (
                ("retained_only", retained, True),
                ("retained_speech_flip", _flip(retained, 1), False),
                ("retained_narration_flip", _flip(retained, 2), False),
                ("retained_same_row_flip", _flip(retained, 3), False),
                ("joined_only", joined, False),
                ("joined_speech_flip", _flip(joined, 1), False),
                ("joined_marks_only", joined_marks, False),
                ("joined_marks_speech_flip", _flip(joined_marks, 1), False)):
            with self.subTest(path="exact", label=label):
                self.assertEqual(expected, pq.is_completed_prefix_matching(rows, [CHUNK1_QUOTED], 1, **exact_opts))
        tail = _drop_comma(PARA_A)
        for counts_on in (True, False):
            for label, head, expected in (
                    ("retained_only", retained, True),
                    ("retained_speech_flip", _flip(retained, 1), False),
                    ("retained_narration_flip", _flip(retained, 2), False),
                    ("retained_same_row_flip", _flip(retained, 3), False),
                    ("joined_only", joined, False),
                    ("joined_speech_flip", _flip(joined, 1), False),
                    ("joined_marks_only", joined_marks, False),
                    ("joined_marks_speech_flip", _flip(joined_marks, 1), False)):
                counts = [len(head), len(tail)] if counts_on else None
                with self.subTest(path="fallback", counts=counts, label=label):
                    self.assertEqual(expected, pq.is_completed_prefix_matching(
                        head + tail, chunks, 2, segment_chunk_counts=counts, **options))

    def test_route_and_worker_refuse_retained_marks_with_any_role_flip(self):
        harness = _Step1CancelHarness(CHUNK1_QUOTED + "\n\n" + PARA_B)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        rows = checkpoint["segmented"]
        retained = [dict(r, text=f"“{r['text']}”") if i == 3 else dict(r) for i, r in enumerate(rows)]
        self.assertEqual([], _refusal_fields(harness, dict(checkpoint, segmented=retained)))
        for index in (1, 2, 3):
            with self.subTest(path="route_exact", index=index):
                self.assertEqual(["checkpoint.segmented"], _refusal_fields(
                    harness, dict(checkpoint, segmented=_flip(retained, index))))

        fb_harness = _Step1CancelHarness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B)
        self.addCleanup(fb_harness.close)
        _, fb_cp, fb_cancelled = fb_harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertTrue(fb_cancelled)
        fb_rows = fb_cp["segmented"]
        fb_ret = [dict(r, text=f"“{r['text']}”") if i == 3 else dict(r) for i, r in enumerate(fb_rows)]
        for counted in (True, False):
            base = dict(fb_cp)
            if not counted:
                base.pop("segment_chunk_counts")
            self.assertEqual([], _refusal_fields(fb_harness, dict(base, segmented=fb_ret)))
            for index in (1, 2, 3):
                with self.subTest(path="route_fallback", counted=counted, index=index):
                    self.assertEqual(["checkpoint.segmented"], _refusal_fields(
                        fb_harness, dict(base, segmented=_flip(fb_ret, index))))

        from tests.test_recovery_validation_matrix import ReviewRegressionTests
        case = ReviewRegressionTests()
        lead = case.PLAQUE.format("Cade") + " " + case.LEAD
        tail_records = case._records(lead + " Cade, who had brought the records.", len(lead))
        records = [{"text": CHUNK1_QUOTED, "continues_paragraph_to_next": False}, *tail_records]
        texts = [r["text"] for r in records]
        controls = dict(segmentation="auto", auto_quote_roles=True,
                        quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        decisions = worker.get_step1_quote_decisions(texts, controls, count=2)
        w_rows = decisions[0][0] + _drop_comma(texts[1])
        w_ret = [dict(r, text=f"“{r['text']}”") if i == 3 else dict(r) for i, r in enumerate(w_rows)]
        w_cp = dict(stage="segment", chunks_done=2, resolutions=["quote_presegmented", "clean"])
        for counted in (True, False):
            state = dict(w_cp)
            if counted:
                state["segment_chunk_counts"] = [len(decisions[0][0]), 1]
            cut = worker.get_interrupted_checkpoint_cut(records, dict(state, segmented=w_ret), controls)
            self.assertEqual("unresolved_source_cut", cut["code"])
            for index in (1, 2, 3):
                with self.subTest(path="worker", counted=counted, index=index):
                    with self.assertRaises(ValueError):
                        worker.get_interrupted_checkpoint_cut(
                            records, dict(state, segmented=_flip(w_ret, index)), controls)

    def test_retained_symbols_keep_their_spoken_role(self):
        for symbol in ("⚑", "★", "♪", "♥", "+", "$"):
            source = CHUNK1_QUOTED.replace("Beside the cellar door,", symbol)
            options = _options([source])
            rows = _exact_regions(source)
            self.assertEqual(dict(type="SPOKEN", text=symbol), rows[3])
            rows[3] = dict(rows[3], text=f"“{symbol}”")
            for counts in (None, [len(rows)]):
                with self.subTest(symbol=symbol, counts=counts):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        rows, [source], 1, segment_chunk_counts=counts, **options))
                    self.assertFalse(pq.is_completed_prefix_matching(
                        _flip(rows, 3), [source], 1, segment_chunk_counts=counts, **options))

    def test_legacy_cut_requires_the_source_opener_on_the_saved_row(self):
        for pair, sample, tail in (
                ("“”", "Check the latch.", "Then wait."),
                ("«»", "Check the latch.", "Then wait."),
                ("「」", "門を閉めて。", "待って。"),
                ("„“", "Check the latch.", "Then wait."),
                ('""', "Check the latch.", "Then wait.")):
            left, right = pair
            first = left + sample
            last = tail + right
            chunks = [first, last]
            options = _options(chunks)
            analysis = next(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
            wrong = "«" if left != "«" else "“"
            cases = (
                ("verbatim", first, True),
                ("trailing-whitespace", first + " \t", True),
                ("leading-space", " " + first, True),
                ("leading-tab", "\t" + first, True),
                ("leading-nbsp", "\u00a0" + first, True),
                ("leading-newline", "\n" + first, True),
                ("leading-ideographic-space", "\u3000" + first, True),
                ("leading-and-trailing", " \t" + first + " \n", True),
                ("missing-opener", sample, False),
                ("closer-only", sample + right, False),
                ("wrong-opener", wrong + sample, False),
                ("misplaced-opener", sample + left, False),
                ("padded-missing-opener", " " + sample, False),
                ("padded-misplaced-opener", "\t" + sample + left, False),
                ("padded-wrong-opener", "\u00a0" + wrong + sample, False),
            )
            for label, text, expected in cases:
                rows = [dict(type="NARRATOR", text=text)]
                with self.subTest(pair=pair, label=label):
                    self.assertEqual(1 if expected else None, pq._get_exact_chunk_end(
                        rows, 0, first, analysis, auto_quote_roles=True, segmentation="auto"))
                    for counts in (None, [1]):
                        self.assertEqual(expected, pq.is_completed_prefix_matching(
                            rows, chunks, 1, segment_chunk_counts=counts, **options))

    def test_route_and_worker_accept_padded_cut_opener_and_refuse_missing_or_misplaced(self):
        from fastapi import HTTPException
        from routers import script
        from tests.test_recovery_validation_matrix import ReviewRegressionTests

        helper = ReviewRegressionTests()
        lead = helper.PLAQUE.format("Lea") + " " + helper.LEAD
        suffix = helper._records(lead + " Lea, who had brought the records.", len(lead))
        controls = dict(segmentation="auto", auto_quote_roles=True,
                        quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        for pair in ("“”", "«»", "「」", "„“", '""'):
            left, right = pair
            first = f"{left}Leave the lantern lit."
            body = f"Keep it by the door.{right} Ada waited."
            records = [dict(text=first, continues_paragraph_to_next=True),
                       dict(text=body, continues_paragraph_to_next=False), *suffix]
            texts = [r["text"] for r in records]
            resolutions = [item or "clean" for item in worker.get_step1_quote_resolutions(texts, controls, 3)]
            spec = dict(params=controls, relocate_source_cuts=worker.AUTO_QUOTE_CUT_PLAN,
                        chunk_digests=worker.get_segment_chunk_digests(records))
            r1 = [dict(type="SPOKEN", text="Keep it by the door."), dict(type="NARRATOR", text="Ada waited.")]
            r2 = _drop_comma(texts[2])
            wrong = "«" if left != "«" else "“"
            for label, text, expected in (
                    ("verbatim", first, True),
                    ("trailing-whitespace", first + " \t", True),
                    ("leading-space", " " + first, True),
                    ("leading-tab", "\t" + first, True),
                    ("leading-nbsp", "\u00a0" + first, True),
                    ("leading-newline", "\n" + first, True),
                    ("leading-ideographic-space", "\u3000" + first, True),
                    ("missing-opener", first[1:], False),
                    ("misplaced-opener", first[1:] + left, False),
                    ("padded-missing-opener", " " + first[1:], False),
                    ("padded-misplaced-opener", "\t" + first[1:] + left, False),
                    ("padded-wrong-opener", "\u00a0" + wrong + first[1:], False)):
                r0 = [dict(type="NARRATOR", text=text)]
                for counted in (True, False):
                    route_cp = dict(stage="segment", segmented=r0, chunks_done=1, resolutions=resolutions[:1])
                    worker_groups = [r0, r1, r2]
                    worker_cp = dict(stage="segment", segmented=sum(worker_groups, []), chunks_done=3,
                                     resolutions=resolutions[:3])
                    if counted:
                        route_cp["segment_chunk_counts"] = [1]
                        worker_cp["segment_chunk_counts"] = [len(rs) for rs in worker_groups]
                    with self.subTest(pair=pair, label=label, counted=counted):
                        if expected:
                            self.assertIsNone(script._get_verified_checkpoint_cut(
                                route_cp, records, spec, legacy=True))
                            cut = worker.get_interrupted_checkpoint_cut(records, worker_cp, controls)
                            self.assertEqual("unresolved_source_cut", cut["code"])
                        else:
                            with patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal",
                                              wraps=script.record_recovery_refusal) as refusal:
                                with self.assertRaises(HTTPException) as err:
                                    script._get_verified_checkpoint_cut(route_cp, records, spec, legacy=True)
                                self.assertEqual(409, err.exception.status_code)
                                self.assertEqual(["checkpoint.segmented"],
                                                 [call.args[1] for call in refusal.call_args_list])
                            with self.assertRaises(ValueError):
                                worker.get_interrupted_checkpoint_cut(records, worker_cp, controls)

    def test_completed_count_cannot_exceed_admitted_chunks(self):
        source = "She stopped. “Wait!” He turned."
        rows = _exact_regions(source)
        options = _options([source], "quotes")
        self.assertTrue(pq.is_completed_prefix_matching(rows, [source], 1, segment_chunk_counts=[3], **options))
        for done, counts in ((2, None), (2, [2, 1]), (1, [2, 1]), (-1, None)):
            with self.subTest(done=done, counts=counts):
                self.assertFalse(pq.is_completed_prefix_matching(
                    rows, [source], done, segment_chunk_counts=counts, **options))

    def test_empty_checkpoint_needs_a_list_and_an_integer_zero(self):
        chunks = ["She stopped."]
        self.assertTrue(pq.is_completed_prefix_matching([], chunks, 0))
        self.assertTrue(pq.is_completed_prefix_matching([], chunks, 0, segment_chunk_counts=[]))
        for rows, done in (((), 0), ([], False), ([], 0.0), ([], -1)):
            with self.subTest(rows=rows, done=done):
                self.assertFalse(pq.is_completed_prefix_matching(rows, chunks, done))

    def test_malformed_and_unhashable_row_types_return_false_without_raising(self):
        options = _options([CHUNK1_QUOTED])
        rows = _exact_regions(CHUNK1_QUOTED)
        retained = [dict(r, text=f"“{r['text']}”") if i == 3 else dict(r) for i, r in enumerate(rows)]
        for bad_type in ([], ["SPOKEN"], {}, {"type": "SPOKEN"}, None, 1, "", "DIALOGUE"):
            for path, base in (("exact", rows), ("legacy", retained)):
                edited = [dict(r, type=bad_type) if i == 1 else dict(r) for i, r in enumerate(base)]
                with self.subTest(path=path, bad_type=bad_type):
                    self.assertIs(False, pq.is_completed_prefix_matching(edited, [CHUNK1_QUOTED], 1, **options))

    def test_legacy_spellings_pauses_labels_and_folded_system_still_enforce_roles(self):
        # Repeated identical text across roles must advance the source cursor.
        repeat = "“Go!” Go!"
        repeat_opts = _options([repeat])
        repeat_rows = [dict(type="SPOKEN", text="“Go!”"), dict(type="NARRATOR", text="Go!")]
        self.assertTrue(pq.is_completed_prefix_matching(repeat_rows, [repeat], 1, **repeat_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(repeat_rows, 0), [repeat], 1, **repeat_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(repeat_rows, 1), [repeat], 1, **repeat_opts))

        # Closer before punctuation joined onto speech cannot disable later role checks.
        punct = "“Go”. “Stop!” she said."
        punct_opts = _options([punct])
        punct_rows = [dict(type="SPOKEN", text="Go."), dict(type="SPOKEN", text="Stop!"),
                      dict(type="NARRATOR", text="she said.")]
        self.assertTrue(pq.is_completed_prefix_matching(punct_rows, [punct], 1, **punct_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(punct_rows, 1), [punct], 1, **punct_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(punct_rows, 2), [punct], 1, **punct_opts))

        # CJK marks without spaces keep role checks on both rows.
        cjk = "「走れ」。彼は逃げた。"
        cjk_opts = _options([cjk])
        cjk_rows = [dict(type="SPOKEN", text="「走れ」"), dict(type="NARRATOR", text="。彼は逃げた。")]
        self.assertTrue(pq.is_completed_prefix_matching(cjk_rows, [cjk], 1, **cjk_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(cjk_rows, 0), [cjk], 1, **cjk_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(cjk_rows, 1), [cjk], 1, **cjk_opts))

        # Retained single curly marks on #3263 still enforce the speech role.
        single = "‘He said run to me,’ she said. Then she left."
        single_ret = [dict(type="SPOKEN", text="‘He said run to me,’"),
                      dict(type="NARRATOR", text="she said. Then she left.")]
        self.assertTrue(pq.is_completed_prefix_matching(single_ret, [single], 1))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(single_ret, 0), [single], 1))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(single_ret, 1), [single], 1))

        # A printed speaker label identical to the speech text must not shift the role map.
        labeled = "Nia: “Nia”\n\nShe looked back."
        labeled_opts = _options([labeled], "quotes")
        labeled_rows = [dict(type="NARRATOR", text="Nia:"), dict(type="SPOKEN", text="“Nia”"),
                        dict(type="NARRATOR", text="She looked back.")]
        self.assertTrue(pq.is_completed_prefix_matching(labeled_rows, [labeled], 1, **labeled_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(labeled_rows, 1), [labeled], 1, **labeled_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(labeled_rows, 2), [labeled], 1, **labeled_opts))

        # A complete pause chunk with retained marks still enforces surrounding roles.
        paused = "“Go!” she said. “…” he added."
        paused_opts = _options([paused])
        paused_rows = [dict(type="SPOKEN", text="“Go!”"), dict(type="NARRATOR", text="she said."),
                       dict(type="SPOKEN", text="…"), dict(type="NARRATOR", text="he added.")]
        self.assertTrue(pq.is_completed_prefix_matching(paused_rows, [paused], 1, **paused_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(paused_rows, 1), [paused], 1, **paused_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(paused_rows, 3), [paused], 1, **paused_opts))

        # Quotes mode with model_system enabled folds ellipsis while preserving role checks.
        folded = "“Wait…” she said."
        folded_opts = _options([folded], "quotes", model_system=True)
        folded_rows = [dict(type="SPOKEN", text="“Wait...”"), dict(type="NARRATOR", text="she said.")]
        self.assertTrue(pq.is_completed_prefix_matching(folded_rows, [folded], 1, **folded_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(folded_rows, 0), [folded], 1, **folded_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(folded_rows, 1), [folded], 1, **folded_opts))


class RecoveryBoundaryTests(unittest.TestCase):
    """Check the boundaries between quote analysis, saved rows and the legacy reader."""

    def test_cut_exception_is_local_to_one_complete_saved_region(self):
        chunks = ["“Go!”", "“Run", "now!”"]
        rows = json.loads('[{"type":"SPOKEN","text":"Go!"},{"type":"NARRATOR","text":"“Run"}]')
        options = _options(chunks)
        # Check the offset across chunks before the fallback retries each chunk separately.
        self.assertTrue(pq._matches_exact_completed_prefix(
            rows, chunks, 2, auto_quote_roles=True, expected=options["quote_resolutions"][:2]))
        for counts in (None, [1, 1]):
            with self.subTest(counts=counts):
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, chunks, 2, segment_chunk_counts=counts, **options))

        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        regions = pq._get_checkpoint_regions(chunks[1], analysis, "auto")
        for kind, text, accepted in (("SPOKEN", "Run", True), ("NARRATOR", "Run”", False),
                                     ("SYSTEM", "“Run", False)):
            with self.subTest(kind=kind, text=text):
                self.assertIs(accepted, pq._are_legacy_region_roles_matching(
                    [dict(type=kind, text=text)], chunks[1], regions, False))

        mixed = ["“Go!” she said. “Wait.", "Please.”"]
        analysis = next(pq.iter_chunk_quote_analyses(mixed))
        self.assertEqual(["SPOKEN", "NARRATOR", "SPOKEN"], [
            region["type"] for region in pq._get_checkpoint_regions(mixed[0], analysis, "auto")])

    def test_delimiter_alone_has_no_punctuation_role(self):
        regions = [dict(type="SPOKEN", text="Go!")]
        rows = [dict(type="NARRATOR", text="“"), dict(type="SPOKEN", text="Go!”")]
        self.assertTrue(pq._are_legacy_region_roles_matching(rows, "“Go!”", regions, False))
        self.assertFalse(pq._are_legacy_region_roles_matching(_flip(rows, 1), "“Go!”", regions, False))

    def test_legacy_role_walk_only_runs_for_a_matched_word_range_without_an_exact_split(self):
        chunk = "“…” he said. “Go!”"
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        regions = pq._get_checkpoint_regions(chunk, analysis, "auto")
        analyses = [dict(analysis, checkpoint_regions=regions)]
        self.assertTrue(analysis["auto_quote_pauses"])
        wrong = [dict(type="NARRATOR", text="Missing.")]
        with patch_family(PASS_QUALITY_FAMILY, "_are_legacy_region_roles_matching",
                          wraps=pq._are_legacy_region_roles_matching) as walk:
            self.assertIsNone(pq._get_exact_chunk_end(wrong, 0, chunk, analysis, segmentation="auto"))
            self.assertIsNone(pq._check_legacy_range(wrong, 0, None, [chunk], analyses))
            self.assertEqual(3, pq._get_ordinary_range_end(regions, 0, [chunk], analyses, final=True))
            walk.assert_not_called()
            retained = [*regions[:2], dict(regions[2], text="“Go!”")]
            self.assertEqual(3, pq._get_ordinary_range_end(retained, 0, [chunk], analyses, final=True))
            walk.assert_called_once()

    def test_only_complete_verified_speech_spans_can_supply_missing_regions(self):
        text = "He said, ‘Go now!’ she said."
        expected = [dict(type="NARRATOR", text="He said,"), dict(type="SPOKEN", text="Go now!"),
                    dict(type="NARRATOR", text="she said.")]
        self.assertEqual(expected, pq.split_outer_quote_regions(text))
        span = (text.index("‘"), text.index("’"), json.loads('"SPOKEN"'))
        # Supply the span reader's boundary cases without making the parser
        # infer a cross-chunk continuation from a standalone string.
        for start, end in ((-1, 17), (9, len(text)), (9, 9), (17, 9), (9, len(text) + 1)):
            analysis = dict(regions=[], auto_quote_spans=[(start, end, "SPOKEN")])
            with self.subTest(start=start, end=end), patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions",
                                                                 return_value=analysis):
                self.assertEqual([], pq.split_outer_quote_regions(text))
        for extra, result in (({}, expected), (dict(auto_quote_unverified=True), []),
                              (dict(auto_quote_defaults=[span]), []),
                              (dict(regions=[dict(type="NARRATOR", text=text)]), [dict(type="NARRATOR", text=text)])):
            analysis = {"regions": [], "auto_quote_spans": [span], **extra}
            with self.subTest(extra=extra), patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", return_value=analysis):
                self.assertEqual(result, pq.split_outer_quote_regions(text))

    def test_lexical_and_carried_roles_use_the_saved_mode_and_depth(self):
        text = "The word “pause” means a break."
        analysis = pq.analyze_outer_quote_regions(text)
        for mode in ("auto", "quotes", json.loads('"lexical"')):
            regions = pq._get_checkpoint_regions(text, analysis, mode)
            self.assertEqual("NARRATOR" if mode == "lexical" else "SPOKEN", regions[1]["type"])
        self.assertEqual([dict(type="SPOKEN", text="Still talking")], pq._get_checkpoint_regions(
            "Still talking", dict(regions=[], initial_depth=1), "quotes"))

    def test_word_cursor_refuses_malformed_empty_skipped_or_out_of_order_rows(self):
        region = dict(type="SPOKEN", text="Go")
        for invalid in (None, {}, dict(type="SPOKEN", text=None), dict(type="SPOKEN", text=""),
                        dict(type="SPOKEN", text="Stop")):
            with self.subTest(invalid=invalid):
                self.assertEqual((None, False), pq._get_region_checkpoint_match([invalid, region], 0, [region]))
        self.assertEqual((None, False), pq._get_region_checkpoint_match([region], 0, []))
        self.assertEqual((None, False), pq._get_region_checkpoint_match(
            [dict(type="SPOKEN", text="Stop")], 0, [region]))
        self.assertEqual((1, False), pq._get_region_checkpoint_match([dict(region, type="NARRATOR")], 0, [region]))
        self.assertEqual((None, False), pq._get_region_checkpoint_match(
            [dict(type="SPOKEN", text="“Go”")], 0, [region]))
        # Only the model SYSTEM gate can exempt a row from the region roles.
        self.assertEqual((1, False), pq._get_region_checkpoint_match(
            [dict(type="SYSTEM", text="Go now")], 0, [region, dict(type="NARRATOR", text="now")]))

    def test_large_word_and_row_counts_match_by_value(self):
        rows = [dict(type="SPOKEN", text="word") for _ in range(300)]
        text = " ".join(r["text"] for r in rows)
        regions = [dict(type="SPOKEN", text=text)]
        chunk = f"“{text}”"
        analysis = dict(regions=regions, checkpoint_regions=regions)
        self.assertEqual((300, True), pq._get_region_checkpoint_match(rows, 0, regions))
        self.assertEqual(300, pq._get_ordinary_range_end(rows, 0, [chunk], [analysis], final=True))
        self.assertTrue(pq._matches_accepted_segment_chunk(rows, chunk, analysis, quote_settled=True))
        self.assertFalse(pq._matches_accepted_segment_chunk(_flip(rows, 299), chunk, analysis, quote_settled=True))

    def test_exact_chunk_checks_only_the_current_labels_and_keeps_old_spellings(self):
        chunk = "Nia: “Go!”"
        regions = [dict(type="SPOKEN", text="Go!", source_label="Nia")]
        analysis = dict(regions=regions)
        other = dict(type="SPOKEN", text="Wait!", source_label="Rae")
        rows = [other, *regions, other]
        self.assertEqual(2, pq._get_exact_chunk_end(rows, 1, chunk, analysis, segmentation="auto"))
        self.assertIsNone(pq._get_exact_chunk_end([dict(regions[0], source_label="Rae")], 0, chunk, analysis,
                                                   segmentation="auto"))
        # Retained marks still check the settled role on the legacy path.
        self.assertEqual(1, pq._get_exact_chunk_end(
            rows=[dict(type="SPOKEN", text="“Go!”")], cursor=0, chunk="“Go!”",
            analysis=dict(regions=regions), segmentation="auto"))
        self.assertIsNone(pq._get_exact_chunk_end(
            rows=[dict(type="NARRATOR", text="“Go!”")], cursor=0, chunk="“Go!”",
            analysis=dict(regions=regions), segmentation="auto"))
        plain = [dict(type="NARRATOR", text="Go!")]
        self.assertEqual(1, pq._get_exact_chunk_end(plain, 0, "“Go!”", analysis))

    def test_bound_spans_and_complete_pauses_keep_their_own_gate(self):
        text = "The word “pause” means a break."
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertIsNone(pq._get_exact_chunk_end(analysis["regions"], 0, text, analysis,
                                                  auto_quote_roles=True, segmentation="auto"))
        text = "“…” he said."
        analysis = pq.analyze_outer_quote_regions(text)
        rows = [dict(type="NARRATOR", text="… he said.")]
        self.assertIsNone(pq._get_exact_chunk_end(rows, 0, text, analysis,
                                                  auto_quote_roles=True, segmentation="auto"))
        self.assertIsNone(pq._get_ordinary_range_end(rows, 0, [text], [
            dict(analysis, checkpoint_regions=analysis["regions"])], final=True))

    def test_range_keeps_the_source_analysis_and_stops_before_the_next_chunk(self):
        row = dict(type="SPOKEN", text="Go!", source_label="Nia")
        analysis = dict(regions=[row], checkpoint_regions=[row])
        rows = [dict(row, source_label="Rae"), row, dict(type="NARRATOR", text="Later.")]
        # The printed label came from the admitted analysis, not from a fresh
        # parse of the already separated utterance.
        self.assertEqual(2, pq._get_ordinary_range_end(rows, 1, ["Go!"], [analysis]))
        self.assertIsNone(pq._get_ordinary_range_end(rows, 1, ["Go!"], [analysis], final=True))
        with self.assertRaises(ValueError):
            pq._get_ordinary_range_end([dict(type="SPOKEN", text="Go!")], 0, ["Go!", "More."], [analysis])
        self.assertEqual(1, pq._get_ordinary_range_end(
            [dict(type="SPOKEN", text="“Go!”")], 0, ["“Go!”"], [analysis], final=True))
        self.assertIsNone(pq._get_ordinary_range_end(
            [dict(type="NARRATOR", text="“Go!”")], 0, ["“Go!”"], [analysis], final=True))

    def test_legacy_region_role_helper_guards_and_pause_retry_paths(self):
        # _row_matches_slice_role handles 0, 1, and 2 distinct roles plus unhashable types.
        self.assertTrue(pq._row_matches_slice_role(dict(type=[]), [None, None]))
        self.assertFalse(pq._row_matches_slice_role(dict(type=[]), ["SPOKEN", "NARRATOR"]))
        self.assertTrue(pq._row_matches_slice_role(dict(type="SPOKEN"), [None, "SPOKEN"]))
        self.assertFalse(pq._row_matches_slice_role(dict(type=[]), ["SPOKEN"]))
        self.assertFalse(pq._row_matches_slice_role(dict(type={}), ["NARRATOR"]))

        # Direct boundary guards on _are_legacy_region_roles_matching.
        regions = [dict(type="SPOKEN", text="Go!"), dict(type="NARRATOR", text="she said.")]
        valid = [dict(type="SPOKEN", text="“Go!”"), dict(type="NARRATOR", text="she said.")]
        self.assertIs(True, pq._are_legacy_region_roles_matching(valid, "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching([None, valid[1]], "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="SPOKEN", text=None), valid[1]], "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="SPOKEN", text="Go!")], "“Go!”", [dict(type="SPOKEN", text="Missing")], False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="SPOKEN", text="No!"), valid[1]], "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="SPOKEN", text="Ao!"), valid[1]], "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [valid[0]], "“Go!” she said.", regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="NARRATOR", text="“Go!”"), valid[1]], "“Go!” she said.", regions, False))
        # Folded ellipsis matches only when model_system is enabled.
        ell_regions = [dict(type="SPOKEN", text="Wait…")]
        ell_rows = [dict(type="SPOKEN", text="“Wait...”")]
        self.assertIs(False, pq._are_legacy_region_roles_matching(ell_rows, "“Wait…”", ell_regions, False))
        self.assertIs(True, pq._are_legacy_region_roles_matching(ell_rows, "“Wait…”", ell_regions, True))

        # Stripped-pause retry in _get_ordinary_range_end enforces roles on intervening,
        # pause, and trailing settled chunks.
        c0 = "“Stay,” she said."
        c_cut = "He said ‘…"
        c_pause = "“Go!” she said. “…” he added."
        c2 = "“Leave,” he whispered."
        a0 = dict(pq.analyze_outer_quote_regions(c0), checkpoint_regions=pq.analyze_outer_quote_regions(c0)["regions"])
        a_cut = next(pq.iter_chunk_quote_analyses([c_cut, "?’ he added."], auto_quote_roles=True))
        a_pause = next(pq.iter_chunk_quote_analyses([c_pause], auto_quote_roles=True))
        a_pause = dict(a_pause, checkpoint_regions=pq._get_checkpoint_regions(c_pause, a_pause, "auto"))
        a2 = dict(pq.analyze_outer_quote_regions(c2), checkpoint_regions=pq.analyze_outer_quote_regions(c2)["regions"])
        r0 = [dict(type="SPOKEN", text="“Stay,”"), dict(type="NARRATOR", text="she said.")]
        r_cut = [dict(type="NARRATOR", text="He said"), dict(type="SPOKEN", text="…")]
        r_pause = [dict(type="SPOKEN", text="“Go!”"), dict(type="NARRATOR", text="she said."),
                   dict(type="SPOKEN", text="…"), dict(type="NARRATOR", text="he added.")]
        r2 = [dict(type="SPOKEN", text="“Leave,”"), dict(type="NARRATOR", text="he whispered.")]
        chunks = [c0, c_cut, c_pause, c2]
        analyses = [a0, a_cut, a_pause, a2]
        full = r0 + r_cut + r_pause + r2
        self.assertEqual(len(full), pq._get_ordinary_range_end(full, 0, chunks, analyses, final=True))
        self.assertIsNone(pq._get_ordinary_range_end(_flip(full, 0), 0, chunks, analyses, final=True))
        self.assertIsNone(pq._get_ordinary_range_end(_flip(full, 5), 0, chunks, analyses, final=True))
        self.assertIsNone(pq._get_ordinary_range_end(_flip(full, 8), 0, chunks, analyses, final=True))
        # Cursor offset slicing in _get_exact_chunk_end and _check_legacy_range.
        prefix = [dict(type="NARRATOR", text="Before.")]
        self.assertEqual(3, pq._get_exact_chunk_end(
            prefix + r0, 1, c0, pq.analyze_outer_quote_regions(c0), segmentation="auto"))
        self.assertIsNone(pq._get_exact_chunk_end(
            prefix + _flip(r0, 0), 1, c0, pq.analyze_outer_quote_regions(c0), segmentation="auto"))

    def test_legacy_one_mark_cut_and_labelled_pause_contracts_preserve_other_role_checks(self):
        # #3320: a single non-pause punctuation mark retaining outer marks resumes,
        # while surrounding rows, multi-mark quotes, word quotes, bare marks and
        # non-narrator labels still enforce settled roles.
        one_mark = "“…” he said. “・” she said."
        one_opts = _options([one_mark])
        one_rows = [dict(type="SPOKEN", text="…"), dict(type="NARRATOR", text="he said."),
                    dict(type="NARRATOR", text="“・”"), dict(type="NARRATOR", text="she said.")]
        self.assertTrue(pq.is_completed_prefix_matching(one_rows, [one_mark], 1, **one_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(one_rows, 1), [one_mark], 1, **one_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(one_rows, 3), [one_mark], 1, **one_opts))
        self.assertFalse(pq.is_completed_prefix_matching(
            [*one_rows[:2], dict(type="NARRATOR", text="・"), one_rows[3]], [one_mark], 1, **one_opts))
        self.assertFalse(pq.is_completed_prefix_matching(
            [*one_rows[:2], dict(type="SYSTEM", text="“・”"), one_rows[3]], [one_mark], 1, **one_opts))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [dict(type="NARRATOR", text="・")], "“・”", [dict(type="SPOKEN", text="・")], False))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [dict(type="NARRATOR", text="“A”")], "“A”", [dict(type="SPOKEN", text="A")], False))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [dict(type="NARRATOR", text="“・・”")], "“・・”", [dict(type="SPOKEN", text="・・")], False))

        # #3320: an unclosed single-region cut half retaining its opener resumes,
        # while closed quotes, dropped openers, and multi-region cut chunks refuse flips.
        cut_chunks = ["“Fine。", "。”"]
        cut_opts = _options(cut_chunks)
        self.assertTrue(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="“Fine。")], cut_chunks, 1, segment_chunk_counts=[1], **cut_opts))
        self.assertTrue(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="“Fine。"), dict(type="SPOKEN", text="。")], cut_chunks, 2, **cut_opts))
        self.assertFalse(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="Fine。")], cut_chunks, 1, segment_chunk_counts=[1], **cut_opts))
        closed = "“Fine。”"
        self.assertFalse(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text=closed)], [closed], 1, **_options([closed], "quotes")))
        multi_cut = ["He paused. “Fine。", "。”"]
        self.assertFalse(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="He paused."), dict(type="NARRATOR", text="“Fine。")],
            multi_cut, 1, segment_chunk_counts=[2], **_options(multi_cut)))

        # A labelled pause already verified by the region matcher does not re-fail
        # when the legacy pause check runs on the same rows.
        lp_chunk = "Intro.\n\nMara「…？」\n\nShe left."
        lp_opts = _options([lp_chunk])
        lp_rows = next(pq.iter_chunk_quote_analyses([lp_chunk]))["regions"]
        for counts in (None, [3]):
            with self.subTest(counts=counts):
                self.assertTrue(pq.is_completed_prefix_matching(
                    lp_rows, [lp_chunk], 1, segment_chunk_counts=counts, **lp_opts))
                self.assertFalse(pq.is_completed_prefix_matching(
                    _flip(lp_rows, 0), [lp_chunk], 1, segment_chunk_counts=counts, **lp_opts))

        # Without segment controls, unsettled single-quote guesses and unverified cuts
        # keep the legacy word rule.
        self.assertTrue(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="“..?”")], ["“..?”"], 1, auto_quote_roles=True))
        self.assertTrue(pq.is_completed_prefix_matching(
            [dict(type="NARRATOR", text="…?"), dict(type="NARRATOR", text="— Mara shut the door.")],
            ["«…?»— Mara", "shut the", "door."], 3, auto_quote_roles=True))

    def test_a_run_saved_before_3908_keeps_its_narrated_guillemet_pause(self):
        # The old version read no direction in `«…?»— Mara`, so the model chose the role.
        glued = "«…?»— Mara shut the door."
        rows = [dict(type="NARRATOR", text="…?"), dict(type="NARRATOR", text="— Mara shut the door.")]
        for counted in (False, True):
            for chunk, saved, accepted in (
                    (glued, rows, True),
                    (glued, _flip(rows, 0), True),
                    (glued, _flip(rows, 1), False),
                    (glued.replace("…?", "!"), [dict(rows[0], text="!"), rows[1]], True),
                    (glued + " «…»— Tom left.", [
                        *rows, dict(type="NARRATOR", text="…"), dict(type="NARRATOR", text="— Tom left.")], True),
                    ("«…?» — Mara shut the door.", rows, False),
                    ("«…?»— Mara shut the door. «Non.» Rain fell.", [
                        *rows, dict(type="SPOKEN", text="Non."), dict(type="NARRATOR", text="Rain fell.")], False),
                    ("«Non.»— Mara shut the door.", [dict(rows[0], text="Non."), rows[1]], False)):
                with self.subTest(counted=counted, chunk=chunk, saved=saved):
                    self.assertIs(accepted, pq.is_completed_prefix_matching(
                        saved, [chunk], 1, segment_chunk_counts=[len(saved)] if counted else None,
                        **{**_options([chunk]), "resolutions": ["clean"]}))

    def test_exact_and_legacy_role_alignment_invariants(self):
        # Unclosed single-region cut continuation directly on exact prefix and exact chunk end.
        cut_chunks = ["“Fine。", "。”"]
        cut_analysis = next(pq.iter_chunk_quote_analyses(cut_chunks, auto_quote_roles=True))
        self.assertEqual(1, pq._get_exact_chunk_end(
            [dict(type="NARRATOR", text="“Fine。")], 0, cut_chunks[0], cut_analysis,
            auto_quote_roles=True, segmentation="auto"))
        self.assertTrue(pq._matches_exact_completed_prefix(
            [dict(type="NARRATOR", text="“Fine。"), dict(type="SPOKEN", text="。")], cut_chunks, 2,
            auto_quote_roles=True, expected=["quote_presegmented_continuation", None], segmentation="auto"))

        # Printed speaker label after preceding narration advances pos past index 0.
        prefixed = "Intro.\n\nNia: “Nia”\n\nShe looked back."
        prefixed_opts = _options([prefixed], "quotes")
        prefixed_rows = [dict(type="NARRATOR", text="Intro."), dict(type="NARRATOR", text="Nia:"),
                         dict(type="SPOKEN", text="“Nia”"), dict(type="NARRATOR", text="She looked back.")]
        self.assertTrue(pq.is_completed_prefix_matching(prefixed_rows, [prefixed], 1, **prefixed_opts))
        self.assertFalse(pq.is_completed_prefix_matching(_flip(prefixed_rows, 2), [prefixed], 1, **prefixed_opts))

        # Regions with gaps and empty text pin exact slice width (found + len(part)) against -, *, **, //, %.
        self.assertIs(True, pq._are_legacy_region_roles_matching(
            [dict(type="SPOKEN", text="Go!")], "“Go!”",
            [dict(type="SPOKEN", text=""), dict(type="SPOKEN", text="Go!")], False))
        gap_sub_source = "‘ab’ Nia: “cd”"
        gap_sub_regions = [dict(type="SPOKEN", text="ab"), dict(type="NARRATOR", text="cd", source_label="Nia")]
        gap_sub_rows = [dict(type="SPOKEN", text="‘ab’"), dict(type="NARRATOR", text="Nia:"),
                        dict(type="NARRATOR", text="“cd”")]
        self.assertIs(True, pq._are_legacy_region_roles_matching(gap_sub_rows, gap_sub_source, gap_sub_regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            _flip(gap_sub_rows, 2), gap_sub_source, gap_sub_regions, False))
        gap_mul_source = "WXY ‘abcd’ Nia: “de”"
        gap_mul_regions = [dict(type="NARRATOR", text="WXY"), dict(type="SPOKEN", text="abcd"),
                           dict(type="NARRATOR", text="de", source_label="Nia")]
        gap_mul_rows = [dict(type="NARRATOR", text="WXY"), dict(type="SPOKEN", text="‘abcd’"),
                        dict(type="NARRATOR", text="Nia:"), dict(type="NARRATOR", text="“de”")]
        self.assertIs(True, pq._are_legacy_region_roles_matching(gap_mul_rows, gap_mul_source, gap_mul_regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            _flip(gap_mul_rows, 3), gap_mul_source, gap_mul_regions, False))

        # Repeated identical text after a 3-char prefix (found=3, len=3: 3|3=3, 3^3=0) pins pos = found + len.
        rep_source = "abc “Go!” Go!"
        rep_regions = [dict(type="NARRATOR", text="abc"), dict(type="SPOKEN", text="Go!"),
                       dict(type="NARRATOR", text="Go!")]
        rep_rows = [dict(type="NARRATOR", text="abc"), dict(type="SPOKEN", text="“Go!”"),
                    dict(type="NARRATOR", text="Go!")]
        self.assertIs(True, pq._are_legacy_region_roles_matching(rep_rows, rep_source, rep_regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(_flip(rep_rows, 1), rep_source, rep_regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(_flip(rep_rows, 2), rep_source, rep_regions, False))

        # Non-interned NARRATOR string passes on one-mark quote; lexicographically smaller string fails.
        one_mark_regions = [dict(type="SPOKEN", text="・")]
        self.assertIs(True, pq._are_legacy_region_roles_matching(
            [dict(type=json.loads('"NARRATOR"'), text="“・”")], "“・”", one_mark_regions, False))
        self.assertIs(False, pq._are_legacy_region_roles_matching(
            [dict(type="DIALOGUE", text="“・”")], "“・”", one_mark_regions, False))

        # Direct _get_region_checkpoint_match on a model (None) region strips paired marks.
        self.assertEqual((1, True), pq._get_region_checkpoint_match(
            [dict(type="NARRATOR", text="“Stay.”")], 0, [dict(type=None, text="“Stay.”")]))

        # Direct _check_legacy_range pins cursor slice, analyses passthrough, multi-chunk join, and model_system=False.
        row_nia = dict(type="SPOKEN", text="“Go!”", source_label="Nia")
        an_nia = dict(regions=[dict(type="SPOKEN", text="Go!", source_label="Nia")],
                      checkpoint_regions=[dict(type="SPOKEN", text="Go!", source_label="Nia")])
        bogus_prefix = dict(type="SPOKEN", text="Bad!", source_label="Rae")
        self.assertEqual(2, pq._check_legacy_range([bogus_prefix, row_nia], 1, 2, ["“Go!”"], [an_nia]))
        self.assertEqual(2, pq._get_ordinary_range_end(
            [bogus_prefix, row_nia, dict(type="NARRATOR", text="Later.")], 1, ["“Go!”"], [an_nia], final=False))
        two_a = [dict(regions=[dict(type="SPOKEN", text="Go!")], checkpoint_regions=[dict(type="SPOKEN", text="Go!")]),
                 dict(regions=[dict(type="NARRATOR", text="she said.")],
                      checkpoint_regions=[dict(type="NARRATOR", text="she said.")])]
        two_rows = [dict(type="SPOKEN", text="“Go!”"), dict(type="NARRATOR", text="she said.")]
        self.assertEqual(2, pq._check_legacy_range(two_rows, 0, 2, ["“Go!”", "she said."], two_a))
        ell_a = [dict(regions=[dict(type="SPOKEN", text="Wait…")],
                      checkpoint_regions=[dict(type="SPOKEN", text="Wait…")])]
        self.assertIsNone(pq._check_legacy_range([dict(type="SPOKEN", text="“Wait...”")], 0, 1, ["“Wait…”"], ell_a))

        # Synthetic labelled pause with split narration row, cursor=1 and bogus prefix pins
        # cursor/end/chunks/analyses on region_matched (where the stripped-pause retry cannot rescue).
        sp_chunk = "“…” he added. “Go!”"
        sp_analysis = next(pq.iter_chunk_quote_analyses([sp_chunk], auto_quote_roles=True))
        sp_regions = [*sp_analysis["regions"][:2], dict(sp_analysis["regions"][2], source_label="Nia")]
        sp_with_cp = dict(sp_analysis, regions=sp_regions, checkpoint_regions=sp_regions)
        sp_split_rows = [sp_regions[0], dict(type="NARRATOR", text="he"),
                         dict(type="NARRATOR", text="added."), sp_regions[2]]
        self.assertEqual(5, pq._get_ordinary_range_end(
            [bogus_prefix, *sp_split_rows], 1, [sp_chunk], [sp_with_cp], final=True))

        # Explicit expected=[None] (model chunk) must stay free under _matches_exact_completed_prefix.
        model_chunk = "“Go!” she said."
        flipped_model = [dict(type="NARRATOR", text="Go!"), dict(type="NARRATOR", text="she said.")]
        self.assertTrue(pq._matches_exact_completed_prefix(
            flipped_model, [model_chunk], 1, auto_quote_roles=True, expected=[None], segmentation="auto"))

    def test_json_bracket_roles_validate_the_stored_type_before_conversion(self):
        for choice, kind in (("speech", "SPOKEN"), ("system", "NARRATOR")):
            row = json.loads(json.dumps(dict(type=kind, text="[Ready]", bracket_role=choice)))
            self.assertIs(True, pq.is_completed_prefix_matching([row], ["[Ready]"], 1))
            for wrong in ("SYSTEM", "", None):
                with self.subTest(choice=choice, wrong=wrong):
                    self.assertIs(False, pq.is_completed_prefix_matching([dict(row, type=wrong)], ["[Ready]"], 1))

    def test_system_mask_only_runs_for_model_chunks_with_the_option_on(self):
        text = "“Level up!”"
        row = dict(type="NARRATOR", text="Level up!", bracket_role="system")
        for mode, enabled, settled in (("auto", True, False), ("standard", True, False),
                                       (json.loads('"quotes"'), True, True), ("auto", False, False)):
            options = dict(model_system=enabled, auto_quote_roles=not enabled, segment_controls=dict(segmentation=mode),
                           quote_resolutions=[pq.QUOTE_FORCED if settled else None])
            with self.subTest(mode=mode, enabled=enabled), patch_family(
                    PASS_QUALITY_FAMILY, "get_system_quote_analysis", wraps=pq.get_system_quote_analysis) as mask:
                result = pq.is_completed_prefix_matching([row], [text], 1, **options)
                self.assertEqual(not settled, result)
                self.assertEqual(enabled and not settled, mask.called)
                if mask.called:
                    self.assertEqual("SYSTEM", mask.call_args.args[1][0]["type"])
        # A saved quotes-only mode is decoded from JSON. Its bracket notice
        # stays narration even if model SYSTEM was enabled in the settings.
        notice = "[Open]"
        options = _options([notice], json.loads('"quotes"'), model_system=True,
                           bracket_roles=bracket_roles.get_bracket_roles({"square": "system"}))
        self.assertTrue(pq.is_completed_prefix_matching([dict(row, text=notice)], [notice], 1, **options))
        system = bracket_roles.get_model_system_rows([dict(type="SYSTEM", text="HP +5")])
        self.assertTrue(pq.is_completed_prefix_matching(system, ["HP+5"], 1, model_system=True))

    def test_no_controls_cannot_attach_a_model_decision_or_reparse_unrelated_chunks(self):
        chunk = "“Go!” she said."
        changed = _flip(pq.split_outer_quote_regions(chunk), 0)
        self.assertFalse(pq.is_completed_prefix_matching(changed, [chunk], 1, quote_resolutions=[None]))
        self.assertFalse(pq._matches_exact_completed_prefix(changed, [chunk], 1))
        with patch_family(PASS_QUALITY_FAMILY, "split_outer_quote_regions", wraps=pq.split_outer_quote_regions) as split:
            for text in ("She paused.", "‘He said “go” now,’ she said."):
                rows = pq.analyze_outer_quote_regions(text)["regions"] or [dict(type="NARRATOR", text=text)]
                self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1))
            split.assert_not_called()
        # The admitted Auto context leaves this elision open to the model.
        chunks = ["Give ‘em room. She turned. ‘…?’ He left.", "The watch continued."]
        rows = [dict(type="NARRATOR", text="Give ‘em room. She turned."), dict(type="SPOKEN", text="…?"),
                dict(type="NARRATOR", text="He left."), dict(type="NARRATOR", text=chunks[1])]
        self.assertFalse(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))

    def test_exact_and_legacy_paths_forward_the_admitted_controls(self):
        text = "“Go!” she said."
        rows = pq.split_outer_quote_regions(text)
        roles = bracket_roles.get_bracket_roles({"square": "speech"})
        with patch_family(PASS_QUALITY_FAMILY, "iter_chunk_quote_analyses", wraps=pq.iter_chunk_quote_analyses) as reader, \
                patch_family(PASS_QUALITY_FAMILY, "_get_checkpoint_regions", wraps=pq._get_checkpoint_regions) as regions:
            self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, bracket_roles=roles,
                                                           segment_controls={}, quote_resolutions=[pq.QUOTE_PRESEGMENTED]))
            self.assertEqual(roles, reader.call_args.kwargs["bracket_roles"])
            self.assertEqual("auto", regions.call_args.args[2])
        for counts in (None, [2, 2]):
            with self.subTest(counts=counts), patch_family(
                    PASS_QUALITY_FAMILY, "_get_exact_chunk_end", wraps=pq._get_exact_chunk_end) as read:
                self.assertTrue(pq._matches_accepted_completed_prefix(
                    rows * 2, [text] * 2, 2, auto_quote_roles=True, model_system=True,
                    quote_resolutions=[pq.QUOTE_PRESEGMENTED] * 2, resolutions=[pq.QUOTE_PRESEGMENTED] * 2,
                    segment_chunk_counts=counts))
                self.assertEqual(2, read.call_count)
                for call in read.call_args_list:
                    self.assertIs(True, call.kwargs.get("auto_quote_roles"))
                    self.assertIs(True, call.kwargs.get("model_system"))

    def test_legacy_reader_uses_auto_and_system_only_when_enabled(self):
        text = "‘Go,’ she said."
        rows = [dict(type="NARRATOR", text=text)]
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertEqual(1, pq._get_exact_chunk_end(rows, 0, text, analysis))
        self.assertIsNone(pq._get_exact_chunk_end(rows, 0, text, analysis, auto_quote_roles=True))
        self.assertFalse(pq.is_completed_prefix_matching(rows, [text], 1, auto_quote_roles=True,
                                                         segment_controls={}, quote_resolutions=[None]))
        message = [dict(type="SYSTEM", text="HP +5")]
        analysis = pq.analyze_outer_quote_regions("HP+5")
        self.assertIsNone(pq._get_exact_chunk_end(message, 0, "HP+5", analysis))
        self.assertEqual(1, pq._get_exact_chunk_end(message, 0, "HP+5", analysis, model_system=True))
        self.assertFalse(pq._matches_exact_completed_prefix(message, ["HP+5"], 1))
        self.assertTrue(pq._matches_exact_completed_prefix(message, ["HP+5"], 1, model_system=True))
