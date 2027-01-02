"""Step 1 uses the saved reading marker to choose a validator (#4872)."""

from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
import io
import itertools
import sys
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from bracket_roles import get_bracket_paragraphs, get_bracket_role_rows
import compact_pass1
import roxy_checkpoint_legacy as legacy
import roxy_checkpoint_prefix as prefix
from sieg_chunk_analysis import ChunkAnalysis
import sylphiette_segment_step as segment_step
from sylphiette_three_pass_checkpoint import get_interrupted_checkpoint_cut
import three_pass_generate as worker
from tests import hypothesis_profile
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3244_unclosed_and_quoted_terms import get_params
from tests.test_issue_3784_long_single_quotes import WALK
from tests.test_issue_3250_3098_step1_recovery import PARA_A, _near_miss_missing_run
from tests.test_older_source_label_resume import _get_rows
from tests.test_quote_reading_versions import DAMAGED, DAMAGED_NEW, DAMAGED_OLD


def _resume(chunks, batches, marker, *, mode="llm", counted=True, compact=False):
    params = worker.LLMGenParams(segmentation=mode, pass1_format="compact" if compact else "ordinary")
    expected = worker.get_step1_quote_resolutions(chunks, params)
    return prefix.is_completed_prefix_matching(
        sum(batches, []), chunks, len(chunks), segment_controls=params,
        auto_quote_roles=worker.get_segment_auto_quote_policy(params),
        quote_resolutions=expected, resolutions=[label or ("compact" if compact else "clean") for label in expected],
        segment_chunk_counts=list(map(len, batches)) if counted else None, step1_reading=marker)


class CheckpointDispatchTests(unittest.TestCase):
    def test_current_replies_use_only_the_worker_gate(self):
        params = worker.LLMGenParams(segmentation="llm")
        cases = (
            ("The bell rang.", ("-The bell rang.",)),
            ("“…” she said.", ("+…", "-she said.")),
            ("“Come home,” she said.", ("+Come home,", "-she said.")),
            (DAMAGED, DAMAGED_NEW),
        )
        with ExitStack() as stack:
            for name in ("matches_legacy_prefix", "_matches_exact_completed_prefix", "_iter_older_name_choices",
                         "_matches_older_dash_rows", "_get_legacy_exact_chunk_end", "_are_legacy_region_roles_matching",
                         "_check_legacy_range", "_iter_older_saves", "_validate_legacy_quality"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError(name)))
            for chunk, parts in cases:
                analysis = next(worker.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style=""))
                rows = _get_rows([parts])
                self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
                for reply in (rows, [{"type": "NARRATOR", "text": "The ferry sank."}]):
                    live = worker.validate_segment_for_params(chunk, reply, params, analysis)["passed"]
                    for marker in ("v1", ["v1"]):
                        with (self.subTest(chunk=chunk, marker=marker, live=live),
                              patch.object(prefix, "validate_segment_quality", wraps=prefix.validate_segment_quality) as gate):
                            self.assertEqual(live, _resume([chunk], [reply], marker))
                            gate.assert_called_once()
                            self.assertIsInstance(gate.call_args.kwargs["quote_analysis"], ChunkAnalysis)
                            self.assertTrue(gate.call_args.kwargs["check_added_runs"])

    def test_dash_tag_can_share_narration_without_retrying_an_older_reading(self):
        chunk = "—“Wait,”—said Jo.\nThe ferry left."
        rows = _get_rows([("-—", "+Wait,", "-—said Jo.\nThe ferry left.")])
        for role, accepted in (("NARRATOR", True), ("SPOKEN", False)):
            with (self.subTest(role=role),
                  patch.object(prefix, "validate_segment_quality", wraps=prefix.validate_segment_quality) as gate):
                rows[-1]["type"] = role
                self.assertEqual(accepted, _resume([chunk], [rows], "v1"))
                gate.assert_called_once()

    def test_speech_in_two_dash_lines_cannot_share_a_row(self):
        chunk = '—"Come home."—said Jo.—"Come home."\n\n— Are you sure? — said Jo.'
        for speech, accepted in ((("+Come home.", "+Are you sure?"), True), (("+Come home. Are you sure?",), False)):
            with self.subTest(speech=speech):
                rows = _get_rows([("+Come home.", "-—said Jo.—", *speech, "-said Jo.")])
                self.assertIs(accepted, _resume([chunk], [rows], "v1"))

    def test_interrupted_worker_checks_marked_rows_even_at_a_clean_cut(self):
        chunk = "The tide turned."
        records = [{"text": chunk}]
        rows = [{"type": "NARRATOR", "text": chunk}]
        controls = vars(worker.LLMGenParams(segmentation="llm"))
        checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, step1_reading="v1",
                          segment_chunk_counts=[1], resolutions=["clean"])
        with (patch.object(legacy, "has_impossible_compact_rows", side_effect=AssertionError),
              patch.object(legacy, "has_required_llm_single_quote_roles", side_effect=AssertionError),
              patch.object(legacy, "matches_legacy_prefix", side_effect=AssertionError)):
            empty = dict(checkpoint, chunks_done=0, segmented=[], segment_chunk_counts=[], resolutions=[])
            self.assertIsNone(get_interrupted_checkpoint_cut(records, empty, controls))
            self.assertIsNone(get_interrupted_checkpoint_cut(records, checkpoint, controls))
            rows[0]["text"] = "The ferry left."
            with self.assertRaisesRegex(ValueError, "Saved segmentation"):
                get_interrupted_checkpoint_cut(records, checkpoint, controls)

    def test_only_unmarked_chunks_accept_the_old_split(self):
        old, now = (_get_rows([parts]) for parts in (DAMAGED_OLD, DAMAGED_NEW))
        with patch.object(legacy, "matches_legacy_prefix", wraps=legacy.matches_legacy_prefix) as read:
            for marker in (None, [None]):
                self.assertTrue(_resume([DAMAGED], [old], marker, mode="quotes"))
            self.assertEqual(2, read.call_count)
            with patch.object(legacy, "_get_legacy_exact_chunk_end", side_effect=AssertionError):
                self.assertFalse(_resume([DAMAGED], [old], "v1", mode="quotes"))
                self.assertTrue(_resume([DAMAGED], [now], "v1", mode="quotes"))
            self.assertEqual(2, read.call_count)

    def test_mixed_save_checks_each_marked_chunk_with_the_current_gate(self):
        chunks = ["The tide turned.", "The ferry left."]
        rows = [[{"type": "NARRATOR", "text": chunk}] for chunk in chunks]
        for i in range(2):
            marker = [None, None]
            marker[i] = "v1"
            for counted in (True, False):
                with (self.subTest(marker=marker, counted=counted),
                      patch.object(legacy, "_matches_exact_completed_prefix", side_effect=AssertionError),
                      patch.object(prefix, "validate_segment_for_controls",
                                   wraps=prefix.validate_segment_for_controls) as gate):
                    self.assertTrue(_resume(chunks, rows, marker, counted=counted))
                    self.assertIn(chunks[i], [call.args[0] for call in gate.call_args_list])
                    gate.side_effect = lambda source, *a, target=chunks[i], **kw: {"passed": source != target}
                    self.assertFalse(_resume(chunks, rows, marker, counted=counted))

    def test_an_older_split_is_refused_on_the_marked_chunk_of_a_mixed_save(self):
        chunks = ["The tide turned.", "— Va, dit-il.\nIl sourit."]
        for mode, counted in itertools.product(("quotes", "lexical", "auto"), (True, False)):
            for split, marker, taken in ((("+Va,", "-dit-il. Il sourit."), None, True),
                                         (("+Va,", "-dit-il. Il sourit."), [None, "v1"], False),
                                         (("+Va,", "-dit-il.", "-Il sourit."), [None, "v1"], True)):
                with self.subTest(mode=mode, counted=counted, split=split, marker=marker):
                    self.assertIs(taken, _resume(chunks, [_get_rows([("-The tide turned.",)]), _get_rows([split])],
                                                 marker, mode=mode, counted=counted))

    def test_a_marked_chunk_does_not_lose_the_older_rows_before_it(self):
        # An older split of this verse (#3091). Only the whole-prefix check of an unmarked save takes it.
        chunks = ['"Verse one\n"Verse two" she sang.', "The tide turned."]
        older, now = _get_rows([("+Verse one", "-Verse two", "+she sang.")]), _get_rows([("-The tide turned.",)])
        for counted in (True, False):
            with self.subTest(counted=counted):
                self.assertTrue(_resume(chunks, [older, now], None, mode="quotes", counted=counted))
                self.assertTrue(_resume(chunks, [older, now], [None, "v1"], mode="quotes", counted=counted))
                for wrong in ("+The tide turned.", "-The ferry left.", "-The tide turned. The ferry left."):
                    self.assertFalse(_resume(chunks, [older, _get_rows([(wrong,)])], [None, "v1"],
                                             mode="quotes", counted=counted))
                self.assertFalse(_resume(chunks, [older, now], ["v1", None], mode="quotes", counted=counted))

    def test_a_clean_restart_keeps_older_rows_and_checks_the_marked_ones(self):
        chunks = ["“Come home,” she said.", "The tide turned."]
        older = {"type": "NARRATOR", "text": "Come home, she said."}
        controls = vars(worker.LLMGenParams(segmentation="llm"))

        def restart(last, marker=(None, "v1"), counts=(1, 1)):
            return get_interrupted_checkpoint_cut([{"text": chunk} for chunk in chunks], dict(
                stage="segment", chunks_done=2, segmented=[older, {"type": "NARRATOR", "text": last}],
                step1_reading=list(marker), segment_chunk_counts=list(counts), resolutions=["clean", "clean"]), controls)

        self.assertFalse(_resume(chunks, [[older], [{"type": "NARRATOR", "text": chunks[1]}]], None))
        self.assertIsNone(restart(chunks[1]))
        for changed in ({"last": "The ferry left."}, {"last": chunks[1], "marker": ("v1", "v1")},
                        {"last": chunks[1], "marker": ("v1", None)}, {"last": chunks[1], "counts": (1, 2)}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Saved segmentation"):
                restart(**changed)

    def test_a_clean_restart_checks_compact_units_and_settled_single_quotes(self):
        # Compact units (#4424) and settled single quotes are checked at a clean cut, whatever marker the save has.
        cases = (("compact", "compact", "Il sourit. — Va, dit-il.", ("-Il sourit.", "+Va,", "-dit-il."),
                  ("-Il sourit.", "+Va, dit-il.")),
                 ("ordinary", "clean", "‘Come home,’ she said.", ("+Come home,", "-she said."), ("-Come home,", "+she said.")))
        for form, label, chunk, kept, refused in cases:
            controls = vars(worker.LLMGenParams(segmentation="llm", pass1_format=form))
            for rows, taken in ((kept, True), (refused, False)):
                for marker in (None, [None, "v1"], "v1"):
                    saved = dict(stage="segment", chunks_done=2, segmented=_get_rows([(*rows, "-The tide turned.")]),
                                 segment_chunk_counts=[len(rows), 1], resolutions=[label] * 2)
                    if marker:
                        saved["step1_reading"] = marker
                    records = [{"text": text} for text in (chunk, "The tide turned.")]
                    with self.subTest(form=form, rows=rows, marker=marker):
                        if taken:
                            self.assertIsNone(get_interrupted_checkpoint_cut(records, saved, controls))
                        else:
                            with self.assertRaisesRegex(ValueError, "Saved segmentation"):
                                get_interrupted_checkpoint_cut(records, saved, controls)

    def test_a_marked_near_miss_restarts_only_under_its_own_label(self):
        controls = vars(worker.LLMGenParams(segmentation="llm"))
        near, full = _near_miss_missing_run(PARA_A), [{"type": "NARRATOR", "text": PARA_A}]
        for rows, label, taken in ((near, "near_miss", True), (near, "clean", False), (full, "clean", True), (full, "fail", False)):
            saved = dict(stage="segment", chunks_done=1, segmented=rows, segment_chunk_counts=[1],
                         resolutions=[label], step1_reading="v1")
            with self.subTest(label=label, taken=taken):
                if taken:
                    self.assertIsNone(get_interrupted_checkpoint_cut([{"text": PARA_A}], saved, controls))
                else:
                    with self.assertRaisesRegex(ValueError, "Saved segmentation"):
                        get_interrupted_checkpoint_cut([{"text": PARA_A}], saved, controls)

    def test_compact_reply_uses_the_worker_compact_gate(self):
        chunk = "The tide turned."
        with (patch.object(legacy, "_iter_unit_readings", side_effect=AssertionError),
              patch.object(compact_pass1, "validate_compact_entries", return_value={"passed": False}) as gate):
            self.assertFalse(_resume([chunk], [[{"type": "NARRATOR", "text": chunk}]], "v1", compact=True))
            gate.assert_called_once()

    def test_invalid_marker_never_reaches_either_reader_even_at_a_clean_cut(self):
        chunk = "The tide turned."
        rows = [{"type": "NARRATOR", "text": chunk}]
        controls = vars(worker.LLMGenParams(segmentation="llm"))
        with (patch.object(legacy, "matches_legacy_prefix", side_effect=AssertionError),
              patch.object(legacy, "has_impossible_compact_rows", side_effect=AssertionError),
              patch.object(prefix, "iter_chunk_quote_analyses", side_effect=AssertionError)):
            for marker in ("v2", "", 1, False, {}, [], ["future"], [["v1"]], [None, "v1"]):
                with self.subTest(marker=marker):
                    self.assertFalse(_resume([chunk], [rows], marker))
                    checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, step1_reading=marker)
                    with self.assertRaisesRegex(ValueError, "Saved segmentation"):
                        get_interrupted_checkpoint_cut([{"text": chunk}], checkpoint, controls)
            self.assertFalse(prefix.is_completed_prefix_matching([], [], 0, step1_reading="v2"))
            diagnostic = dict(stage="segment", chunks_done=1, segmented=rows, step1_reading=["future"],
                              diagnostic_failures=[{"pass": "segment"}], diagnostic_segment_resume={"chunks_done": 0})
            with self.assertRaisesRegex(ValueError, "Saved segmentation"):
                get_interrupted_checkpoint_cut([{"text": chunk}], diagnostic, controls)

    @given(st.integers(0, 100), st.booleans())
    @example(50, True)
    def test_added_run_is_only_grandfathered_without_a_marker(self, at, counted):
        words = [f"word{i}" for i in range(100)]
        chunk = " ".join(words)
        words.insert(at, "The ferry crossed the empty bay before sunrise.")
        rows = [{"type": "NARRATOR", "text": " ".join(words)}]
        self.assertFalse(_resume([chunk], [rows], "v1", counted=counted))
        self.assertTrue(_resume([chunk], [rows], None, counted=counted))

    def test_v1_and_mixed_resume_accept_lexical_and_auto_quote_continuation_fallbacks(self):
        filler = "The harbour fog drifted slowly past the iron pier while the bells rang. "
        c0 = 'The sign read "NO ENTRY". "Go back," Mara said.'
        r0 = [
            {"type": "NARRATOR", "text": 'The sign read "NO ENTRY".'},
            {"type": "SPOKEN", "text": "Go back,"},
            {"type": "NARRATOR", "text": "Mara said."},
        ]
        c1 = "\n\n".join([
            'Each page repeated "DRAFT" in red.',
            (filler * 80).strip(),
            "“Wait here,” Mara said.",
        ])
        lex_params = get_params("lexical", max_tokens=1024, hard_max_tokens=1024, context_length=4096)
        labels_lex = []
        with redirect_stdout(io.StringIO()):
            r1 = worker.segment_chunk_adaptively(get_client("no answer"), "stub", c1, lex_params, resolution_sink=labels_lex)
        self.assertEqual(["quote_continuation_fallback"], labels_lex)
        exp_lex = worker.get_step1_quote_resolutions([c0, c1], lex_params)
        for marker in ("v1", [None, "v1"]):
            for counted in (True, False):
                counts = [len(r0), len(r1)] if counted else None
                with (self.subTest(case="lexical_overflow", marker=marker, counted=counted),
                      patch.object(segment_step, "_get_unasked_marks_split",
                                   wraps=segment_step._get_unasked_marks_split) as fallback):
                    self.assertTrue(prefix.is_completed_prefix_matching(
                        r0 + r1, [c0, c1], 2, auto_quote_roles=False, segment_controls=lex_params,
                        quote_resolutions=exp_lex, resolutions=["clean", "quote_continuation_fallback"],
                        segment_chunk_counts=counts, step1_reading=marker))
                    # A mixed save must preserve the budget on the first attempt, too.
                    self.assertEqual({4096}, {call.args[2].context_length for call in fallback.call_args_list
                                              if call.args[0] == c1})
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        r0 + r1, [c0, c1], 2, auto_quote_roles=False, segment_controls=lex_params,
                        quote_resolutions=exp_lex, resolutions=["clean", "clean"],
                        segment_chunk_counts=counts, step1_reading=marker))

        auto_ov_chunk = "\n\n".join([
            "‘I was goin’ home,’ Mara said.",
            (WALK * 300).strip(),
            "“Go!” Mara said.",
        ])
        auto_ov_params = worker.LLMGenParams(
            segmentation="auto", auto_quote_roles=True, max_tokens=2048, hard_max_tokens=2048, context_length=8192)
        labels_ov = []
        with redirect_stdout(io.StringIO()):
            auto_ov_rows = worker.segment_chunk_adaptively(
                get_client("no answer"), "stub", auto_ov_chunk, auto_ov_params, resolution_sink=labels_ov)
        self.assertEqual(["quote_continuation_fallback"], labels_ov)
        exp_ov = worker.get_step1_quote_resolutions([auto_ov_chunk], auto_ov_params)
        with patch.object(legacy, "matches_legacy_prefix", side_effect=AssertionError):
            self.assertTrue(prefix.is_completed_prefix_matching(
                auto_ov_rows, [auto_ov_chunk], 1, auto_quote_roles=True, segment_controls=auto_ov_params,
                quote_resolutions=exp_ov, resolutions=labels_ov,
                segment_chunk_counts=[len(auto_ov_rows)], step1_reading="v1"))
            self.assertFalse(prefix.is_completed_prefix_matching(
                auto_ov_rows, [auto_ov_chunk], 1, auto_quote_roles=True, segment_controls=auto_ov_params,
                quote_resolutions=exp_ov, resolutions=["clean"],
                segment_chunk_counts=[len(auto_ov_rows)], step1_reading="v1"))

        agree_chunk = "Over the door ran the old motto, “We never close” in blue.\n\n「彼は『走れ』と言った」"
        agree_params = worker.LLMGenParams(segmentation="auto", auto_quote_roles=True)
        labels_ag = []
        with redirect_stdout(io.StringIO()):
            agree_rows = worker.segment_chunk_adaptively(
                get_client("no answer"), "stub", agree_chunk, agree_params, resolution_sink=labels_ag)
        self.assertEqual(["quote_continuation_fallback"], labels_ag)
        exp_ag = worker.get_step1_quote_resolutions([agree_chunk], agree_params)
        with patch.object(legacy, "matches_legacy_prefix", side_effect=AssertionError):
            self.assertTrue(prefix.is_completed_prefix_matching(
                agree_rows, [agree_chunk], 1, auto_quote_roles=True, segment_controls=agree_params,
                quote_resolutions=exp_ag, resolutions=labels_ag,
                segment_chunk_counts=[len(agree_rows)], step1_reading="v1"))
            self.assertFalse(prefix.is_completed_prefix_matching(
                agree_rows, [agree_chunk], 1, auto_quote_roles=True, segment_controls=agree_params,
                quote_resolutions=exp_ag, resolutions=["clean"],
                segment_chunk_counts=[len(agree_rows)], step1_reading="v1"))

    def test_v1_decided_rows_preserve_source_labels_across_bracket_splits(self):
        chunk = "[System notice]\n\n[Second notice]\n\nALICE: “Come inside.”"
        roles = {"square": "speech"}
        params = worker.LLMGenParams(segmentation="quotes", auto_quote_roles=False, bracket_roles=roles)
        analysis = next(worker.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, bracket_roles=roles, style=""))
        decided, res = worker.quote_regions_decision("quotes", chunk, analysis, True, True, auto_quote_roles=False)
        rows, _ = get_bracket_role_rows(
            chunk, decided, get_bracket_paragraphs(chunk, analysis, roles, auto_quote_roles=False), origin="marks")
        exp = worker.get_step1_quote_resolutions([chunk], params)
        with patch.object(legacy, "matches_legacy_prefix", side_effect=AssertionError):
            self.assertTrue(prefix.is_completed_prefix_matching(
                rows, [chunk], 1, auto_quote_roles=False, bracket_roles=roles, segment_controls=params,
                quote_resolutions=exp, resolutions=[res], segment_chunk_counts=[len(rows)], step1_reading="v1"))
            dropped = [*rows[:-1], {k: v for k, v in rows[-1].items() if k != "source_label"}]
            self.assertFalse(prefix.is_completed_prefix_matching(
                dropped, [chunk], 1, auto_quote_roles=False, bracket_roles=roles, segment_controls=params,
                quote_resolutions=exp, resolutions=[res], segment_chunk_counts=[len(dropped)], step1_reading="v1"))
            forged = [{**rows[0], "source_label": "BOB"}, *rows[1:]]
            self.assertFalse(prefix.is_completed_prefix_matching(
                forged, [chunk], 1, auto_quote_roles=False, bracket_roles=roles, segment_controls=params,
                quote_resolutions=exp, resolutions=[res], segment_chunk_counts=[len(forged)], step1_reading="v1"))

    def test_mixed_save_keeps_verbatim_stale_label_and_uncontrolled_parity(self):
        chunks = ["“Hello,” she said.", "The rain fell slowly on the iron pier."]
        rows = [
            {"type": "SPOKEN", "text": "Hello,"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "NARRATOR", "text": chunks[1]},
        ]
        params = worker.LLMGenParams(segmentation="auto", auto_quote_roles=True)
        exp = worker.get_step1_quote_resolutions(chunks, params)
        with (patch.object(legacy, "_matches_exact_completed_prefix", side_effect=AssertionError),
              patch.object(prefix, "validate_segment_for_controls",
                           wraps=prefix.validate_segment_for_controls) as gate):
            for resolutions in (["clean", "clean"], [exp[0]], [], None):
                for counted in (True, False):
                    with self.subTest(resolutions=resolutions, counted=counted):
                        self.assertTrue(prefix.is_completed_prefix_matching(
                            rows, chunks, 2, auto_quote_roles=True, segment_controls=params,
                            quote_resolutions=exp, resolutions=resolutions,
                            segment_chunk_counts=[2, 1] if counted else None, step1_reading=[None, "v1"]))
            self.assertIn(chunks[1], [call.args[0] for call in gate.call_args_list])
            self.assertFalse(prefix.is_completed_prefix_matching(
                rows, chunks, 2, auto_quote_roles=True, segment_controls=params,
                quote_resolutions=exp, resolutions=7, segment_chunk_counts=[2, 1], step1_reading=[None, "v1"]))
            non_verbatim = [*rows[:-1], {"type": "NARRATOR", "text": "The rain fell on the iron pier."}]
            self.assertFalse(prefix.is_completed_prefix_matching(
                non_verbatim, chunks, 2, auto_quote_roles=True, segment_controls=params,
                quote_resolutions=exp, resolutions=["clean", "clean"],
                segment_chunk_counts=[2, 1], step1_reading=[None, "v1"]))
            for marker in ([None, "v1"], ["v1", None]):
                self.assertTrue(prefix.is_completed_prefix_matching(
                    rows, chunks, 2, segment_controls=None, segment_chunk_counts=[2, 1], step1_reading=marker))

    def test_v1_decided_auto_cut_delimiter_returns_directly_and_wrong_speech_end_refuses(self):
        chunks = ["Mara paused. “We walked for days", "until the storm broke,” Mara said."]
        params = worker.LLMGenParams(segmentation="auto", auto_quote_roles=True, pass1_format="compact")
        exp = worker.get_step1_quote_resolutions(chunks, params, count=1)
        retained = [{"type": "NARRATOR", "text": "Mara paused."}, {"type": "SPOKEN", "text": "“We walked for days"}]
        with patch.object(compact_pass1, "validate_compact_entries", side_effect=AssertionError):
            self.assertTrue(prefix.is_completed_prefix_matching(
                retained, chunks, 1, auto_quote_roles=True, segment_controls=params,
                quote_resolutions=exp, resolutions=["compact"],
                segment_chunk_counts=[2], step1_reading="v1"))
        brit = "‘Come inside,’ she said. ‘It is cold.’"
        brit_params = worker.LLMGenParams(segmentation="auto", auto_quote_roles=True, quotation_style="‘’")
        brit_exp = worker.get_step1_quote_resolutions([brit], brit_params)
        brit_rows = [
            {"type": "SPOKEN", "text": "Come inside,"},
            {"type": "NARRATOR", "text": "she said."},
            {"type": "SPOKEN", "text": "It is cold."},
        ]
        real_read = prefix.get_marks_reading

        def wrong_end(source, entries, analysis):
            copy, converted, read_analysis = real_read(source, entries, analysis)
            return copy, converted, replace(read_analysis, wrong_speech_end=1)

        with patch.object(prefix, "get_marks_reading", side_effect=wrong_end):
            self.assertFalse(prefix.is_completed_prefix_matching(
                brit_rows, [brit], 1, auto_quote_roles=True, segment_controls=brit_params,
                quote_resolutions=brit_exp, resolutions=brit_exp,
                segment_chunk_counts=[len(brit_rows)], step1_reading="v1"))

    def test_dash_narration_stops_on_both_sides_of_a_printed_label(self):
        chunk = "—“Wait,”—said Jo.\nThe ferry left."
        analysis = next(worker.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style=""))
        regions = [*analysis.region_rows()[:2],
                   {"type": "NARRATOR", "text": "The ferry left.", "source_label": "JO"},
                   {"type": "NARRATOR", "text": "The pier was empty."}]
        self.assertEqual(regions, prefix._join_dash_narration(replace(analysis, regions=regions)).region_rows())

    def test_compact_unit_roles_are_checked_before_a_passing_reply_gate(self):
        chunk = "Il sourit. — Va, dit-il."
        rows = _get_rows([("-Il sourit.", "+Va, dit-il.")])
        with patch.object(compact_pass1, "validate_compact_entries", return_value={"passed": True}) as gate:
            self.assertFalse(_resume([chunk], [rows], "v1", compact=True))
            gate.assert_not_called()

    def test_a_missing_label_requires_verbatim_words_even_if_the_worker_accepts_an_omission(self):
        words = [f"word{i}" for i in range(100)]
        chunk = " ".join(words)
        params = worker.LLMGenParams(segmentation="llm")
        for text, exact in ((chunk, True), (" ".join(words[1:]), False)):
            rows = [{"type": "NARRATOR", "text": text}]
            with self.subTest(exact=exact):
                self.assertTrue(_resume([chunk], [rows], "v1"))
                self.assertIs(exact, prefix.is_completed_prefix_matching(
                    rows, [chunk], 1, segment_controls=params, quote_resolutions=[None],
                    resolutions=[], segment_chunk_counts=[1], step1_reading="v1"))

    def test_mixed_save_refuses_an_added_run_on_the_marked_chunk_with_or_without_counts(self):
        words = [f"word{i}" for i in range(100)]
        chunk = " ".join(words)
        words.insert(50, "The ferry crossed the empty bay before sunrise.")
        changed = [{"type": "NARRATOR", "text": " ".join(words)}]
        other = "The tide turned."
        rows = [{"type": "NARRATOR", "text": other}]
        for counted, first in itertools.product((True, False), (True, False)):
            chunks, batches = ([chunk, other], [changed, rows]) if first else ([other, chunk], [rows, changed])
            marker = ["v1", None] if first else [None, "v1"]
            with self.subTest(counted=counted, first=first):
                self.assertTrue(_resume(chunks, batches, None, counted=counted))
                with (patch.object(legacy, "_matches_current_chunk", wraps=legacy._matches_current_chunk) as check,
                      patch.object(legacy, "_match_current_rows", wraps=legacy._match_current_rows) as walk):
                    self.assertFalse(_resume(chunks, batches, marker, counted=counted))
                    self.assertIn(chunk, [call.args[0] for call in check.call_args_list])
                    if not counted:
                        self.assertIn(marker.index("v1"), [call.args[0] for call in walk.call_args_list])

    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)
