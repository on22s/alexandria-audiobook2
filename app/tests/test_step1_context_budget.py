import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import three_pass_generate as tp
from tests.test_three_pass_generate import _answering_client
from generate_script import LLMGenParams
from lmstudio_settings import TokenBudgetError
from three_pass_run_spec import canonical_spec
from tests.test_step1_plan_and_reasoning import _synthetic_cjk_book, _synthetic_english_book


class BatchConfigTests(unittest.TestCase):
    def run_batch(self, *, stale):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source, snapshot, output = root / "book.txt", root / "snapshot.txt", root / "script.json"
        source.write_text("The river ran past the orchard.", encoding="utf-8")
        snapshot.write_bytes(source.read_bytes())
        config = {"llm_mode": "local", "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                  "generation": {"max_tokens": 4096}}
        digest = tp.get_batch_config_digest(config)
        if stale:
            config["generation"]["max_tokens"] = 2048
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        argv = ["three_pass_generate", str(source), "--output", str(output), "--segmentation", "quotes",
                "--batch-source-snapshot", str(snapshot), hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                "--batch-config-sha256", digest]
        client = _answering_client()
        calls = client.chat.completions
        errors = io.StringIO()
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp.name}), patch.object(sys, "argv", argv), \
                patch.object(tp, "ensure_ideal_settings", return_value=(False, {"context_length": 32768, "parallel": 1}, "fixture")), \
                patch.object(calls, "create", wraps=calls.create) as create, \
                contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            try:
                tp.main(client_factory=lambda *_: client)
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, errors.getvalue(), create.call_count, output

    def test_matching_batch_config_generates_script(self):
        code, error, calls, output = self.run_batch(stale=False)
        self.assertEqual(0, code, error)
        self.assertGreater(calls, 0)
        self.assertEqual("The river ran past the orchard.", json.loads(output.read_bytes())[0]["text"])

    def test_changed_batch_config_refuses_before_llm_or_output(self):
        code, error, calls, output = self.run_batch(stale=True)
        self.assertNotEqual(0, code)
        self.assertIn("Batch generation settings changed after sizing. Run preflight again.", error)
        self.assertEqual(0, calls)
        self.assertFalse(output.exists())


class Step1ContextTests(unittest.TestCase):
    def test_saved_binary_scores_reconstruct_the_issued_chunk_boundaries(self):
        # Known cuts from the pre-context binary planner. Replaying the
        # historical score must never authorize a real rescue request.
        book = _synthetic_english_book(96)
        for mode, stored in (("llm", "binary_tail_event_phrase_rank_bounded_splits"),
                             ("auto", "binary_tail_parse_agreement_quote_roles_bounded_splits")):
            params = LLMGenParams(context_length=8192, segmentation=mode)
            plan = tp.get_source_cut_plan({"relocate_source_cuts": stored})
            self.assertEqual(stored, plan)
            self.assertEqual(mode == "auto", tp.get_auto_quote_policy(plan))
            replay = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=plan)
            self.assertEqual([4957, 4966, 3310], [len(r["text"]) for r in replay])
            self.assertEqual(plan, tp.get_context_cut_plan(True, 40000, params))

    def test_all_targets_fit_tight_context_and_replay(self):
        params = LLMGenParams(context_length=8192, max_tokens=8192)
        for book in (_synthetic_english_book(240), _synthetic_cjk_book(460)):
            counts = []
            for size in (12000, 30000, 30001):
                with self.subTest(size=size, prefix=book[:2]):
                    admitted = canonical_spec(prepared_text=book, model_name="fixture",
                                              chunk_size=size, params=params, options={},
                                              relocate_source_cuts=True)
                    spec = admitted["spec"]
                    self.assertEqual(tp.BINARY_TAIL_RANK_CUT_PLAN, tp.get_source_cut_plan(spec))
                    records = tp.get_segment_chunk_records(
                        book, size, params, relocate_source_cuts=tp.get_source_cut_plan(spec))
                    self.assertEqual(spec["chunk_digests"], tp.get_segment_chunk_digests(records))
                    counts.append(len(records))
                    self.assertEqual(book.split(), " ".join(r["text"] for r in records).split())
                    for record in records:
                        text = record["text"]
                        system, template = tp.get_segment_request_prompts(params, chunk=text)
                        prompt = (len(system) + len(template.format(chunk=text)) + 2) // 3
                        visible = tp.resolve_completion_ceiling(len(text.split()), params, source_text=text)
                        self.assertLessEqual(prompt + visible + 512, 8192)
                        self.assertLessEqual(len(text), size)
            self.assertLessEqual(counts[2], counts[1])
            self.assertLessEqual(counts[1], counts[0])

    def test_fitting_small_target_keeps_user_cuts_and_saved_plans_keep_their_layout(self):
        book = _synthetic_english_book(125)
        params = LLMGenParams(context_length=32768)
        previous = tp.get_segment_chunk_records(book, 12000, params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN)
        self.assertEqual(2, len(previous))
        self.assertEqual(previous, tp.get_segment_chunk_records(book, 12000, params, relocate_source_cuts=True))
        tight = replace(params, context_length=8192)
        self.assertEqual(previous, tp.get_segment_chunk_records(
            book, 12000, tight, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN))
        for plan in (True, False, tp.NATIVE_AUTO_QUOTE_PLAN):
            with self.subTest(plan=plan):
                self.assertGreater(len(tp.get_segment_chunk_records(
                    book, 12000, tight, relocate_source_cuts=plan)), len(previous))
                with self.assertRaisesRegex(TokenBudgetError, "Pass-1"):
                    tp.get_segment_chunk_records(book, 500, replace(params, context_length=400),
                                                 relocate_source_cuts=plan)

    def test_small_target_with_no_context_keeps_the_unscaled_layout(self):
        params = LLMGenParams()
        self.assertIs(True, tp.get_context_cut_plan(True, 12000, params))
        self.assertEqual(1, len(tp.get_segment_chunk_records(
            _synthetic_cjk_book(140), 12000, params, relocate_source_cuts=True)))


class RescueBudgetTests(unittest.TestCase):
    def test_preflight_and_worker_agree_at_exact_context_and_input_limits(self):
        chunk = _synthetic_english_book(19)
        user = tp._CONTEXT_SEGMENT_USER.format(
            before="(start of book)", after="(end of book)", chunk=chunk)
        for effort, learned, expected in ((None, 0, 0), ("high", 0, 1024), ("high", 1577, 1577)):
            params = LLMGenParams(max_tokens=4096, reasoning_allowance=learned, reasoning_effort=effort)
            system, _ = tp.get_segment_request_prompts(params, chunk=chunk)
            prompt = (len(system) + len(user) + 2) // 3
            completion = tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk) + expected
            total = prompt + completion + 512
            settings = dict(chunk_size=6000, segmentation="llm", segment_output_ratio=3.0, max_tokens=4096)
            for context, limit, fits in ((32768, None, True), (total, prompt, True),
                                         (total - 1, prompt, False), (32768, prompt - 1, False)):
                with self.subTest(context=context, limit=limit, effort=effort, learned=learned):
                    p = replace(params, context_length=context, max_input_tokens=limit)
                    report = tp.build_three_pass_request_preflight(chunk, settings, context, 1, [500], params=p)
                    rows = [r for r in report["requests"] if r["stage"] == "segment_context_rescue"]
                    self.assertEqual([dict(stage="segment_context_rescue", prompt_tokens=prompt,
                                           predicted_completion_tokens=completion, predicted_total_tokens=total)]
                                     if fits else [], rows)
                    self.assertEqual(rows, list(tp._iter_planned_rescue_requests(
                        [chunk], 0, system, p, [500])))
                    with patch.object(tp, "_call_segment", return_value=[]) as send, \
                            contextlib.redirect_stdout(io.StringIO()):
                        tp.rescue_chunk_with_context(None, "fixture", [chunk], 0, p, windows=[500])
                    self.assertEqual(int(fits), send.call_count)
                    if fits:
                        self.assertEqual((system, user), send.call_args.args[3:5])

    def test_settings_only_preflight_honors_reserve_and_reasoning(self):
        settings = dict(chunk_size=12000, segmentation="llm", segment_output_ratio=3.0,
                        max_tokens=4096, reasoning_effort="high")
        chunk = "A lamp stood on the table."
        for allowance in (0, 1600):
            report = tp.build_three_pass_request_preflight(
                chunk, dict(settings, reasoning_allowance=allowance), 8192, 1, [500], reserve=768)
            row, = [r for r in report["requests"] if r["stage"] == "segment_context_rescue"]
            self.assertEqual(512 + max(1024, allowance), row["predicted_completion_tokens"])
            self.assertEqual(row["prompt_tokens"] + row["predicted_completion_tokens"] + 768,
                             row["predicted_total_tokens"])

    def test_window_uses_real_neighbors_and_max_tokens_plus_reasoning_once(self):
        chunk = "言葉" * 800
        params = LLMGenParams(max_tokens=700, reasoning_allowance=300)
        before, after = "B" * 80, "A" * 51
        user = tp._CONTEXT_SEGMENT_USER.format(before=before, after=after, chunk=chunk)
        prompt = (len("Segment.") + len(user) + 2) // 3
        overhead = len("Segment.") + len(tp._CONTEXT_SEGMENT_USER)
        for delta in (-1, 0):
            p = replace(params, context_length=prompt + 1000 + 512 + delta)
            self.assertEqual(delta == 0, tp._rescue_prompt_fits(chunk, before, after, overhead, p))


class PlannerBoundaryTests(unittest.TestCase):
    def test_only_explicit_fresh_plans_upgrade_and_quotes_keep_small_cuts(self):
        params = LLMGenParams(context_length=8192, segmentation=json.loads('"quotes"'))
        for size in (12000, 30000):
            self.assertIs(True, tp.get_context_cut_plan(True, size, params))
        self.assertEqual(tp.BINARY_TAIL_RANK_CUT_PLAN, tp.get_context_cut_plan(True, 30001, params))
        self.assertIs(type(tp.get_context_cut_plan(1, 30001, params)), int)

    def test_small_targets_leave_output_only_overflow_to_preflight(self):
        source = _synthetic_english_book(18)
        params = LLMGenParams(context_length=32768, max_tokens=700, hard_max_tokens=700)
        for plan in (False, True):
            small = tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=plan)
            large = tp.get_segment_chunk_records(source, 30001, params, relocate_source_cuts=plan)
            self.assertEqual(1, len(small))
            self.assertGreater(len(large), 1)

    def test_native_large_layout_retains_historical_prompt_selection(self):
        source = _synthetic_english_book(4)
        params = LLMGenParams(context_length=8192, system_prompt="S" * 27000)
        with self.assertRaises(TokenBudgetError):
            tp.get_segment_chunk_records(source, 30000, params)
        self.assertEqual(1, len(tp.get_segment_chunk_records(source, 30001, params)))

    def test_saved_rank_relocation_does_not_reanalyze_quote_tails(self):
        left = ("Her badge read Rev. Alder. “Go!” she said. "
                + "Mira saw the dog sleeping by the old gate in the dark " * 23
                + "again. Mira ran past the Rev.")
        source = left + " Alder. “Stop!” she cried."
        with patch.object(tp, "iter_chunk_quote_analyses", wraps=tp.iter_chunk_quote_analyses) as tails:
            records = tp.get_segment_chunk_records(source, len(left), LLMGenParams(context_length=8192),
                                                   relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN)
        self.assertIn("Rev. Alder.", records[1]["text"])
        tails.assert_not_called()

    def test_continuation_is_budgeted_in_native_and_binary_layouts(self):
        source = "Mira turned. “Go home. " + " ".join(
            f"Walk past gate {i} and count the stones." for i in range(60)) + "”"
        for plan in (False, True):
            with patch.object(tp, "does_request_fit_context", wraps=tp.does_request_fit_context) as fit:
                tp.get_segment_chunk_records(source, 600, LLMGenParams(context_length=8192),
                                             relocate_source_cuts=plan)
            self.assertTrue(any("The previous passage ended inside a quotation." in call.args[1]
                                for call in fit.call_args_list), plan)

    def test_binary_ranking_uses_configured_windows_and_saved_estimate(self):
        params = LLMGenParams(context_length=32768, reasoning_effort="high")
        source = "言葉" * 425
        with patch.object(tp, "_get_rescue_request_budget", wraps=tp._get_rescue_request_budget) as budget:
            tp.get_segment_chunk_records(source, 12000, params, relocate_source_cuts=True, context_windows=[17, 31])
        self.assertEqual(2, budget.call_count)
        for call in budget.call_args_list:
            row = tp._get_rescue_request_budget(*call.args, **call.kwargs)
            expected = tp.resolve_completion_ceiling(1, params, source_text=source)
            self.assertEqual(expected, row["predicted_completion_tokens"])

    def test_rescue_rejection_stops_scoring_and_large_target_searches_alternatives(self):
        source = _synthetic_english_book(12)
        params = LLMGenParams(context_length=32768)
        for size in (30000, 30001):
            with patch.object(tp, "_get_rescue_request_budget", return_value=None) as budget, \
                    patch.object(tp, "split_into_chunk_records", wraps=tp.split_into_chunk_records) as split:
                tp.get_segment_chunk_records(source, size, params, relocate_source_cuts=True, context_windows=[10, 20])
            self.assertEqual(size > 30000, split.call_count > 1)
            self.assertEqual(split.call_count, budget.call_count)

    def test_large_target_checks_attribution_before_accepting_top_layout(self):
        source = _synthetic_english_book(12)
        params = LLMGenParams(context_length=32768)
        with patch.object(tp, "does_attribute_layout_fit", side_effect=lambda text, entries, p: len(entries) > 1):
            small = tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=True)
            large = tp.get_segment_chunk_records(source, 30001, params, relocate_source_cuts=True)
        self.assertEqual(1, len(small))
        self.assertGreater(len(large), 1)

    def test_preflight_carries_bracket_roles_without_a_learned_allowance(self):
        settings = dict(chunk_size=12000, segmentation="llm", segment_output_ratio=3.0, max_tokens=4096,
                        bracket_roles={"square": "speech"})
        with patch.object(tp, "_get_three_pass_quote_plan", wraps=tp._get_three_pass_quote_plan) as plan:
            tp.build_three_pass_request_preflight("[Wait here.]", settings, 8192, 1)
        params = plan.call_args.args[2]
        self.assertEqual(settings["bracket_roles"], params.bracket_roles)
        self.assertEqual(0, params.reasoning_allowance)


class RescueWindowTests(unittest.TestCase):
    def test_saved_layout_window_thresholds_preserve_legacy_rounding(self):
        # Issued layouts included the unformatted template and a half-chunk echo plus 64 tokens.
        system = "S" * 511
        for size in (1001, 1003):
            chunk = "x" * size
            chunks = ["B" * 121, chunk, "A" * 86]
            expected = tp._CONTEXT_SEGMENT_USER.format(before="B" * 63, after="A" * 63, chunk=chunk)
            prompt = (len(system) + len(tp._CONTEXT_SEGMENT_USER) + size + 126 + 2) // 3
            total = prompt + (size + 1) // 2 + 64
            for context, limit, fits in ((total - 1, None, False), (total, None, True),
                                         (32768, prompt - 1, False), (32768, prompt, True),
                                         (32768, prompt + 1, True)):
                with self.subTest(size=size, context=context, limit=limit):
                    params = LLMGenParams(context_length=context, max_input_tokens=limit)
                    self.assertEqual([expected] if fits else [], list(
                        tp._iter_layout_rescue_windows(chunks, 1, system, params, [63])))

    def test_saved_allowance_is_clamped_and_prompt_rounds_up(self):
        for learned in (-1, 0, 1577):
            params = LLMGenParams(max_input_tokens=9999, reasoning_effort="high", reasoning_allowance=learned)
            for length in range(6, 12):
                row = tp._get_rescue_request_budget(chunk="Hello.", system_chars=3, user_prompt="U" * length,
                                                    params=params, saved_estimate=True)
                self.assertEqual(1 + (length + 2) // 3, row["prompt_tokens"])
                self.assertEqual(512 + max(0, learned), row["predicted_completion_tokens"])

    def test_default_windows_are_used_for_ranking_and_requests(self):
        params = LLMGenParams(context_length=32768)
        chunks = ["A lamp stood on the table."]
        self.assertEqual(3, len(list(tp._iter_layout_rescue_windows(chunks, 0, "Segment.", params))))
        self.assertEqual(3, len(list(tp._iter_planned_rescue_requests(
            chunks=chunks, index=0, segment_system="Segment.", params=params))))

    def test_worker_sends_exact_neighbors_and_budgets_carried_quote_policy(self):
        chunks = ["The gate was open. " * 8, "Wait for the boat.", "The rain stopped. " * 7]
        analysis = {"auto_quote_spans": [(0, len(chunks[1]))]}
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True, segment_system_prompt="Segment.")
        system = tp.get_auto_segment_prompt("Segment.")
        windows = [47, 63]
        users = [tp._CONTEXT_SEGMENT_USER.format(before=chunks[0][-width:], after=chunks[2][:width],
                                                chunk=chunks[1]) for width in windows]
        totals = [(len(system) + len(user) + 2) // 3 + 512 + 512 for user in users]
        for limit, count in ((totals[0] - 1, 0), (totals[0], 1), (totals[1], 2)):
            p = replace(params, context_length=limit)
            rows = list(tp._iter_planned_rescue_requests(chunks, 1, system, p, windows))
            self.assertEqual(totals[:count], [row["predicted_total_tokens"] for row in rows])
            with patch.object(tp, "_call_segment", return_value=[]) as send, contextlib.redirect_stdout(io.StringIO()):
                tp.rescue_chunk_with_context(None, "fixture", chunks, 1, p, windows=windows, quote_analysis=analysis)
            self.assertEqual([(system, user) for user in users[:count]], [c.args[3:5] for c in send.call_args_list])

    def test_mismatched_window_and_context_counts_fail_loudly(self):
        with patch.object(tp, "_iter_rescue_contexts", return_value=iter(())), self.assertRaises(ValueError):
            tp.rescue_chunk_with_context(None, "fixture", ["Wait."], 0, LLMGenParams(), windows=[47])
