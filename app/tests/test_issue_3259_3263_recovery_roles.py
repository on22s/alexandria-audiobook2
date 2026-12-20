"""Step 1 recovery must preserve the roles settled by quote marks."""

import unittest

import bracket_roles
import pass_quality as pq
import three_pass_generate as worker
from tests.test_issue_3250_3098_step1_recovery import (
    CHUNK1_QUOTED, PARA_A, PARA_B, _Step1CancelHarness, _drop_comma, _exact_regions, _refusal_fields,
)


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

    def test_quotes_only_and_lexical_use_the_worker_split(self):
        for mode, text in (("quotes", "No speech here."),
                           ("quotes", "‘He said “run” to me,’ she said. Then she left."),
                           ("lexical", "The word “pause” means a break. “Go!” she said.")):
            options = _options([text], mode)
            rows, label, _ = worker.get_step1_quote_decisions([text], options["segment_controls"])[0]
            self.assertIsNotNone(label)
            with self.subTest(mode=mode, text=text):
                self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, **options))
                for i in range(len(rows)):
                    self.assertFalse(pq.is_completed_prefix_matching(_flip(rows, i), [text], 1, **options))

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
            saved = [dict(type="NARRATOR", text=model)]
            start = chunks.index(settled)
            saved[start:start] = pq.split_outer_quote_regions(settled)
            self.assertTrue(pq.is_completed_prefix_matching(saved, chunks, 2, **opts))
            for i in (start, start + 1):
                self.assertFalse(pq.is_completed_prefix_matching(_flip(saved, i), chunks, 2, **opts))

    def test_model_and_guessed_roles_stay_free(self):
        for mode, text in (("llm", "“Go!” she said."), ("auto", "She studied “The road home” yesterday.")):
            options = _options([text], mode)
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
