import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from fastapi import HTTPException

import three_pass_generate as tp
from tests.test_three_pass_generate import _answering_client
from generate_script import LLMGenParams
from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
from llm_request_budget import get_prompt_token_estimate
from lmstudio_settings import TokenBudgetError
from routers import script
from three_pass_run_spec import canonical_spec
from tests.test_step1_plan_and_reasoning import _synthetic_cjk_book, _synthetic_english_book
import ruijerd_batch_script_jobs
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_cut_plan
import sylphiette_segment_step
import sylphiette_three_pass_preflight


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
        for mode, stored, fresh in (
                ("llm", "binary_tail_event_phrase_rank_bounded_splits", tp.CONTEXT_BINARY_RANK_CUT_PLAN),
                ("auto", "binary_tail_parse_agreement_quote_roles_bounded_splits", tp.CONTEXT_BINARY_AUTO_CUT_PLAN)):
            params = LLMGenParams(context_length=8192, segmentation=mode)
            plan = tp.get_source_cut_plan({"relocate_source_cuts": stored})
            self.assertEqual(stored, plan)
            self.assertEqual(mode == "auto", tp.get_auto_quote_policy(plan))
            replay = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=plan)
            self.assertEqual([4957, 4966, 3310], [len(r["text"]) for r in replay])
            # Saved pre-#3480 binary plans also stay unscaled at <= 30,000 and ignore reasoning seeding.
            small_replay = tp.get_segment_chunk_records(
                book, 12000, replace(params, reasoning_effort="high"), relocate_source_cuts=plan)
            self.assertEqual(2, len(small_replay))
            self.assertEqual(fresh, tp.get_context_cut_plan(True, 40000, params))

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
                    self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, tp.get_source_cut_plan(spec))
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
        for saved_plan in (tp.EVENT_PHRASE_RANK_CUT_PLAN, False, tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN):
            with self.subTest(saved_plan=saved_plan):
                self.assertEqual(len(previous), len(tp.get_segment_chunk_records(
                    book, 12000, tight, relocate_source_cuts=saved_plan)))
        for plan in (True, tp.NATIVE_CONTEXT_CUT_PLAN, tp.NATIVE_AUTO_QUOTE_PLAN):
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
        user = sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(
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
                    self.assertEqual(rows, list(sylphiette_segment_step._iter_planned_rescue_requests(
                        [chunk], 0, system, p, [500])))
                    with patch_family(THREE_PASS_FAMILY, "_call_segment", return_value=[]) as send, \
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
        user = sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(before=before, after=after, chunk=chunk)
        prompt = (len("Segment.") + len(user) + 2) // 3
        overhead = len("Segment.") + len(sylphiette_segment_step._CONTEXT_SEGMENT_USER)
        for delta in (-1, 0):
            p = replace(params, context_length=prompt + 1000 + 512 + delta)
            self.assertEqual(delta == 0, sylphiette_segment_step._rescue_prompt_fits(chunk, before, after, overhead, p))


class PlannerBoundaryTests(unittest.TestCase):
    def test_only_explicit_fresh_plans_upgrade_and_quotes_keep_small_cuts(self):
        params = LLMGenParams(context_length=8192, segmentation=json.loads('"quotes"'))
        for size in (12000, 30000):
            self.assertIs(True, tp.get_context_cut_plan(True, size, params))
        self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, tp.get_context_cut_plan(True, 30001, params))
        self.assertIs(type(tp.get_context_cut_plan(1, 30001, params)), int)

    def test_small_targets_leave_output_only_overflow_to_preflight(self):
        source = _synthetic_english_book(18)
        params = LLMGenParams(context_length=32768, max_tokens=700, hard_max_tokens=700)
        for plan in (tp.NATIVE_CONTEXT_CUT_PLAN, True):
            small = tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=plan)
            large = tp.get_segment_chunk_records(source, 30001, params, relocate_source_cuts=plan)
            self.assertEqual(1, len(small))
            self.assertGreater(len(large), 1)

    def test_native_large_layout_retains_historical_prompt_selection(self):
        source = _synthetic_english_book(4)
        params = LLMGenParams(context_length=8192, system_prompt="S" * 27000)
        with self.assertRaises(TokenBudgetError):
            tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN)
        self.assertEqual(1, len(tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=False)))
        self.assertEqual(1, len(tp.get_segment_chunk_records(source, 30001, params)))

    def test_saved_rank_relocation_does_not_reanalyze_quote_tails(self):
        left = ("Her badge read Rev. Alder. “Go!” she said. "
                + "Mira saw the dog sleeping by the old gate in the dark " * 23
                + "again. Mira ran past the Rev.")
        source = left + " Alder. “Stop!” she cried."
        with patch_family(THREE_PASS_FAMILY, "iter_chunk_quote_analyses", wraps=tp.iter_chunk_quote_analyses) as tails:
            records = tp.get_segment_chunk_records(source, len(left), LLMGenParams(context_length=8192),
                                                   relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN)
        self.assertIn("Rev. Alder.", records[1]["text"])
        tails.assert_not_called()

    def test_continuation_is_budgeted_in_native_and_binary_layouts(self):
        source = "Mira turned. “Go home. " + " ".join(
            f"Walk past gate {i} and count the stones." for i in range(60)) + "”"
        for plan in (tp.NATIVE_CONTEXT_CUT_PLAN, True):
            with patch_family(THREE_PASS_FAMILY, "does_request_fit_context", wraps=tp.does_request_fit_context) as fit:
                tp.get_segment_chunk_records(source, 600, LLMGenParams(context_length=8192),
                                             relocate_source_cuts=plan)
            self.assertTrue(any("The previous passage ended inside a quotation." in call.args[1]
                                for call in fit.call_args_list), plan)

    def test_binary_ranking_uses_configured_windows_and_saved_estimate(self):
        params = LLMGenParams(context_length=32768, reasoning_effort="high")
        source = "言葉" * 425
        expected_visible = tp.resolve_completion_ceiling(1, params, source_text=source)
        for plan, expected_extra in ((tp.BINARY_TAIL_RANK_CUT_PLAN, 0), (True, 1024)):
            with self.subTest(plan=plan):
                with patch_family(THREE_PASS_FAMILY, "_get_rescue_request_budget", wraps=sylphiette_segment_step._get_rescue_request_budget) as budget:
                    tp.get_segment_chunk_records(
                        source, 40000 if plan != True else 12000, params,
                        relocate_source_cuts=plan, context_windows=[17, 31])
                self.assertEqual(2, budget.call_count)
                for call in budget.call_args_list:
                    row = sylphiette_segment_step._get_rescue_request_budget(*call.args, **call.kwargs)
                    self.assertEqual(expected_visible + expected_extra, row["predicted_completion_tokens"])

    def test_rescue_rejection_stops_scoring_and_large_target_searches_alternatives(self):
        source = _synthetic_english_book(12)
        params = LLMGenParams(context_length=32768)
        for size in (30000, 30001):
            with patch_family(THREE_PASS_FAMILY, "_get_rescue_request_budget", return_value=None) as budget, \
                    patch_family(THREE_PASS_FAMILY, "split_into_chunk_records", wraps=tp.split_into_chunk_records) as split:
                tp.get_segment_chunk_records(source, size, params, relocate_source_cuts=True, context_windows=[10, 20])
            self.assertEqual(size > 30000, split.call_count > 1)
            self.assertEqual(split.call_count, budget.call_count)

    def test_large_target_checks_attribution_before_accepting_top_layout(self):
        source = _synthetic_english_book(12)
        params = LLMGenParams(context_length=32768)
        with patch_family(THREE_PASS_FAMILY, "does_attribute_layout_fit", side_effect=lambda text, entries, p: len(entries) > 1):
            small = tp.get_segment_chunk_records(source, 30000, params, relocate_source_cuts=True)
            large = tp.get_segment_chunk_records(source, 30001, params, relocate_source_cuts=True)
        self.assertEqual(1, len(small))
        self.assertGreater(len(large), 1)

    def test_preflight_carries_bracket_roles_without_a_learned_allowance(self):
        settings = dict(chunk_size=12000, segmentation="llm", segment_output_ratio=3.0, max_tokens=4096,
                        bracket_roles={"square": "speech"})
        with patch_family(THREE_PASS_FAMILY, "_get_three_pass_quote_plan", wraps=sylphiette_three_pass_preflight._get_three_pass_quote_plan) as plan:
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
            expected = sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(before="B" * 63, after="A" * 63, chunk=chunk)
            prompt = (len(system) + len(sylphiette_segment_step._CONTEXT_SEGMENT_USER) + size + 126 + 2) // 3
            total = prompt + (size + 1) // 2 + 64
            for context, limit, fits in ((total - 1, None, False), (total, None, True),
                                         (32768, prompt - 1, False), (32768, prompt, True),
                                         (32768, prompt + 1, True)):
                with self.subTest(size=size, context=context, limit=limit):
                    params = LLMGenParams(context_length=context, max_input_tokens=limit)
                    self.assertEqual([expected] if fits else [], list(
                        sylphiette_segment_step._iter_layout_rescue_windows(chunks, 1, system, params, [63])))

    def test_saved_allowance_is_clamped_and_prompt_rounds_up(self):
        for learned in (-1, 0, 1577):
            params = LLMGenParams(max_input_tokens=9999, reasoning_effort="high", reasoning_allowance=learned)
            for length in range(6, 12):
                row = sylphiette_segment_step._get_rescue_request_budget(chunk="Hello.", system_chars=3, user_prompt="U" * length,
                                                    params=params, saved_estimate=True)
                self.assertEqual(1 + (length + 2) // 3, row["prompt_tokens"])
                self.assertEqual(512 + max(0, learned), row["predicted_completion_tokens"])

    def test_default_windows_are_used_for_ranking_and_requests(self):
        params = LLMGenParams(context_length=32768)
        chunks = ["A lamp stood on the table."]
        self.assertEqual(3, len(list(sylphiette_segment_step._iter_layout_rescue_windows(chunks, 0, "Segment.", params))))
        self.assertEqual(3, len(list(sylphiette_segment_step._iter_planned_rescue_requests(
            chunks=chunks, index=0, segment_system="Segment.", params=params))))

    def test_worker_sends_exact_neighbors_and_budgets_carried_quote_policy(self):
        chunks = ["The gate was open. " * 8, "Wait for the boat.", "The rain stopped. " * 7]
        analysis = {"auto_quote_spans": [(0, len(chunks[1]))]}
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True, segment_system_prompt="Segment.")
        system = tp.get_auto_segment_prompt("Segment.")
        windows = [47, 63]
        users = [sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(before=chunks[0][-width:], after=chunks[2][:width],
                                                chunk=chunks[1]) for width in windows]
        totals = [(len(system) + len(user) + 2) // 3 + 512 + 512 for user in users]
        for limit, count in ((totals[0] - 1, 0), (totals[0], 1), (totals[1], 2)):
            p = replace(params, context_length=limit)
            rows = list(sylphiette_segment_step._iter_planned_rescue_requests(chunks, 1, system, p, windows))
            self.assertEqual(totals[:count], [row["predicted_total_tokens"] for row in rows])
            with patch_family(THREE_PASS_FAMILY, "_call_segment", return_value=[]) as send, contextlib.redirect_stdout(io.StringIO()):
                tp.rescue_chunk_with_context(None, "fixture", chunks, 1, p, windows=windows, quote_analysis=analysis)
            self.assertEqual([(system, user) for user in users[:count]], [c.args[3:5] for c in send.call_args_list])

    def test_mismatched_window_and_context_counts_fail_loudly(self):
        with patch_family(THREE_PASS_FAMILY, "_iter_rescue_contexts", return_value=iter(())), self.assertRaises(ValueError):
            tp.rescue_chunk_with_context(None, "fixture", ["Wait."], 0, LLMGenParams(), windows=[47])


class NativeResumeParityTests(unittest.TestCase):
    def _synthetic_gate_book(self):
        return "\n\n".join(
            f"Mira visited gate {i}. "
            + "The river rose above the stone bridge before the fox came back. " * 6
            for i in range(78)
        ).strip()

    def _run_cli(self, root, source, output, mode, *, interrupt_at_chunk=None, extra_args=(),
                 omit_output=False, chunk_size=12000, reply=None):
        args = ["three_pass_generate", str(source)]
        if not omit_output:
            args += ["--output", str(output)]
        args += ["--segmentation", mode, "--chunk-size", str(chunk_size), *extra_args]
        client = _answering_client()
        top = tp.segment_chunk_adaptively
        seen_chunks = 0

        def part_reply(client_, model, chunk, params, **kw):
            return [{"type": "NARRATOR", "text": chunk}] if len(chunk) <= 7500 else []

        def segment(client_, model, chunk, params, **kw):
            nonlocal seen_chunks
            if kw.get("resolution_sink") is not None:
                seen_chunks += 1
                if interrupt_at_chunk is not None and seen_chunks == interrupt_at_chunk:
                    raise KeyboardInterrupt
            return top(client_, model, chunk, params, **kw)

        stdout = io.StringIO()
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                patch.object(sys, "argv", args), \
                patch.object(tp, "ensure_ideal_settings",
                             return_value=(False, {"context_length": 8192, "parallel": 1}, "fixture")), \
                patch_family(THREE_PASS_FAMILY, "segment_chunk", side_effect=reply or part_reply), \
                patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=segment), \
                contextlib.redirect_stdout(stdout):
            try:
                tp.main(client_factory=lambda *_: client)
            except KeyboardInterrupt:
                if interrupt_at_chunk is None:
                    raise
        return stdout.getvalue()

    def test_legacy_native_cli_checkpoints_resume_to_publication_with_exact_source_parity(self):
        book = self._synthetic_gate_book()
        for mode, legacy_plan, expect_policy_key in (
                ("llm", False, None),
                ("auto", tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "book.txt", root / "book.json"
                source.write_text(book, encoding="utf-8")
                cfg = {
                    "llm_mode": "local",
                    "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                    "generation": {"max_tokens": 8192},
                }
                (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                # Interrupt while creating a pre-#3480 native checkpoint (1 of 3 chunks accepted).
                with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=legacy_plan):
                    self._run_cli(root, source, output, mode, interrupt_at_chunk=2)
                cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(output)))
                self.assertEqual(1, cp["chunks_done"])
                self.assertEqual(["adaptive_split"], cp["resolutions"])
                self.assertNotIn("relocate_source_cuts", cp["fingerprint"])
                self.assertEqual(expect_policy_key, cp["fingerprint"].get("auto_quote_policy"))
                self.assertFalse(output.exists())
                # Resume under the current code through full CLI publication.
                log = self._run_cli(root, source, output, mode)
                self.assertIn("1/3 chunks already split", log)
                rows = json.loads(output.read_text(encoding="utf-8"))
                joined = " ".join(row["text"] for row in rows)
                self.assertEqual(len(book.split()), len(joined.split()))
                self.assertEqual(book.split(), joined.split())
                self.assertEqual(1, joined.count("visited gate 15."))

    def test_legacy_binary_cli_resumes_all_saved_cuts_with_learned_reasoning(self):
        book = self._synthetic_gate_book()
        paragraphs = [p.strip() for p in book.split("\n\n")]
        cuts = ["\n\n".join(paragraphs[i:i + 16]).strip() for i in range(0, 78, 16)]
        self.assertEqual(5928, len(book.split()))
        requests = []

        def reply(client, model, chunk, params, **kw):
            requests.append((chunk, params.reasoning_allowance))
            if observer := kw.get("attempt_observer"):
                observer({"reasoning_tokens": 1600})
            return [{"type": "NARRATOR", "text": chunk}]

        for mode, plan in (("auto", tp.BINARY_TAIL_AUTO_CUT_PLAN), ("llm", tp.BINARY_TAIL_RANK_CUT_PLAN)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "book.txt", root / "book.json"
                source.write_text(book, encoding="utf-8")
                cfg = {"llm_mode": "local",
                       "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                       "generation": {"max_tokens": 8192}}
                (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                requests.clear()
                options = dict(chunk_size=30001, reply=reply,
                               extra_args=("--relocate-source-cuts", "--reasoning-effort", "high"))
                # Issue the old plan without running the new preview. Resume with both patches removed.
                with patch.object(tp, "get_output_source_cut_plan", return_value=(plan, None, None)), \
                        patch.object(tp, "get_three_pass_planned_calls", return_value={1: 5, 2: 1, 3: 1}):
                    self._run_cli(root, source, output, mode, interrupt_at_chunk=2, **options)
                cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(output)))
                self.assertEqual(plan, cp["fingerprint"]["relocate_source_cuts"])
                self.assertEqual((1, 1600), (cp["chunks_done"], cp["reasoning_allowance"]))
                self.assertEqual([(cuts[0], 1024)], requests)
                self.assertFalse(output.exists())
                try:
                    log = self._run_cli(root, source, output, mode, **options)
                except TokenBudgetError as error:
                    self.fail(f"Saved layout refused before publication: {error}")
                self.assertIn("1/5 chunks already split", log)
                self.assertEqual([(chunk, 1600) for chunk in cuts[1:]], requests[1:])
                rows = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(book.split(), " ".join(row["text"] for row in rows).split())

    def test_fresh_native_cli_pins_context_cut_policy_fits_context_and_resumes_cleanly(self):
        book = self._synthetic_gate_book()
        for mode, expected_field in (
                ("llm", (tp.NATIVE_CUT_PLAN_KEY, tp.NATIVE_CONTEXT_CUT_PLAN)),
                ("auto", ("auto_quote_policy", tp.NATIVE_AUTO_QUOTE_PLAN))):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "book.txt", root / "book.json"
                source.write_text(book, encoding="utf-8")
                cfg = {
                    "llm_mode": "local",
                    "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                    "generation": {"max_tokens": 8192},
                }
                (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                with patch.object(tp, "get_three_pass_planned_calls", wraps=tp.get_three_pass_planned_calls) as plan:
                    self._run_cli(root, source, output, mode, interrupt_at_chunk=2)
                self.assertFalse(plan.call_args.args[1]["saved_layout"])
                cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(output)))
                self.assertEqual(expected_field[1], cp["fingerprint"].get(expected_field[0]))
                self.assertEqual(1, cp["chunks_done"])
                self.assertEqual(["clean"], cp["resolutions"])
                log = self._run_cli(root, source, output, mode)
                self.assertIn("1/6 chunks already split", log)
                rows = json.loads(output.read_text(encoding="utf-8"))
                joined = " ".join(row["text"] for row in rows)
                self.assertEqual(book.split(), joined.split())
                self.assertEqual(1, joined.count("visited gate 15."))

    def test_default_output_cli_resumes_legacy_native_checkpoint_without_duplication(self):
        book = self._synthetic_gate_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            output = root / "annotated_script.json"
            source.write_text(book, encoding="utf-8")
            cfg = {
                "llm_mode": "local",
                "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                "generation": {"max_tokens": 8192},
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False):
                self._run_cli(root, source, output, "llm", interrupt_at_chunk=2, omit_output=True)
            log = self._run_cli(root, source, output, "llm", omit_output=True)
            self.assertIn("1/3 chunks already split", log)
            rows = json.loads(output.read_text(encoding="utf-8"))
            joined = " ".join(row["text"] for row in rows)
            self.assertEqual(book.split(), joined.split())
            self.assertEqual(1, joined.count("visited gate 15."))
        # Fresh default-output CLI saves NATIVE_CONTEXT_CUT_PLAN and resumes on its 6-chunk plan.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            output = root / "annotated_script.json"
            source.write_text(book, encoding="utf-8")
            cfg = {
                "llm_mode": "local",
                "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                "generation": {"max_tokens": 8192},
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            self._run_cli(root, source, output, "llm", interrupt_at_chunk=2, omit_output=True)
            log = self._run_cli(root, source, output, "llm", omit_output=True)
            self.assertIn("Plan: Step 1 ~ 6 chunks", log)
            self.assertIn("1/6 chunks already split", log)
            rows = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(book.split(), " ".join(row["text"] for row in rows).split())

    def test_admitted_receipt_keeps_saved_false_cut_plan_in_main(self):
        book = self._synthetic_gate_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            output = root / "annotated_script.json"
            source.write_text(book, encoding="utf-8")
            cfg = {
                "llm_mode": "local",
                "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                "generation": {"max_tokens": 8192, "three_pass_segmentation": "llm", "three_pass_chunk_size": 12000},
            }
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            params = tp.get_three_pass_run_params(cfg, {"context_length": 8192})
            spec_bundle = canonical_spec(
                prepared_text=book, model_name="fixture", chunk_size=12000, params=params,
                options={}, settings=tp.resolve_three_pass_generation_settings(cfg),
                llm_profile=cfg["llm_local"], relocate_source_cuts=False,
            )
            self.assertEqual(3, spec_bundle["chunk_count"])
            import run_spec_receipt
            receipt_file = root / "receipt.json"
            receipt = {"schema": 1, "run_id": "a" * 32, "spec": spec_bundle["spec"],
                       "fingerprint": spec_bundle["fingerprint"], "chunk_count": spec_bundle["chunk_count"],
                       "prepared_text_sha256": hashlib.sha256(book.encode("utf-8")).hexdigest(),
                       "sha256": "b" * 64}
            receipt_file.write_text(json.dumps(receipt), encoding="utf-8")
            with patch.object(run_spec_receipt, "load_receipt_file", return_value=receipt):
                log = self._run_cli(
                    root, source, output, "llm", omit_output=True,
                    extra_args=("--run-spec-receipt", str(receipt_file), "--run-spec-digest", "b" * 64),
                )
            self.assertIn("Plan: Step 1 ~ 3 chunks", log)
            rows = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(book.split(), " ".join(row["text"] for row in rows).split())

    def test_get_fresh_native_cut_plan_rules(self):
        self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, tp.get_fresh_native_cut_plan(
            12000, LLMGenParams(segmentation="auto", context_length=8192)))
        self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, tp.get_fresh_native_cut_plan(
            12000, LLMGenParams(segmentation="llm", context_length=8192)))
        self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, tp.get_fresh_native_cut_plan(
            30000, LLMGenParams(segmentation="llm", context_length=8192)))
        self.assertIs(False, tp.get_fresh_native_cut_plan(
            30001, LLMGenParams(segmentation="llm", context_length=8192)))
        self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, tp.get_fresh_native_cut_plan(
            40000, LLMGenParams(segmentation="llm", context_length=8192, reasoning_effort="high")))
        # NATIVE_CONTEXT_CUT_PLAN and NATIVE_AUTO_QUOTE_PLAN size without relocating cuts,
        # including when passed as fresh non-interned strings.
        left = ("Her badge read Rev. Alder. “Go!” she said. "
                + "Mira saw the dog sleeping by the old gate in the dark " * 23
                + "again. Mira ran past the Rev.")
        source = left + " Alder. “Stop!” she cried."
        for plan in (json.loads(f'"{tp.NATIVE_CONTEXT_CUT_PLAN}"'), tp.NATIVE_AUTO_QUOTE_PLAN):
            native_recs = tp.get_segment_chunk_records(
                source, len(left), LLMGenParams(context_length=32768),
                relocate_source_cuts=plan)
            self.assertTrue(native_recs[0]["text"].endswith("Rev."), plan)
        self.assertIs(False, tp.get_source_cut_plan(None))
        self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, tp.get_source_cut_plan(
            {tp.NATIVE_CUT_PLAN_KEY: tp.NATIVE_CONTEXT_CUT_PLAN}))
        for bad_spec in (
                {tp.NATIVE_CUT_PLAN_KEY: "a_unknown_plan"},
                {tp.NATIVE_CUT_PLAN_KEY: "unknown_plan"},
                {tp.NATIVE_CUT_PLAN_KEY: tp.NATIVE_CONTEXT_CUT_PLAN,
                 "relocate_source_cuts": tp.CONTEXT_BINARY_RANK_CUT_PLAN}):
            with self.assertRaisesRegex(
                    ValueError, r"^Saved generation checkpoint has an unknown or conflicting cut plan\.$"):
                tp.get_source_cut_plan(bad_spec)
        for bad_auto in (
                {"auto_quote_policy": tp.NATIVE_AUTO_QUOTE_PLAN,
                 tp.NATIVE_CUT_PLAN_KEY: tp.NATIVE_CONTEXT_CUT_PLAN},
                {"auto_quote_policy": tp.NATIVE_AUTO_QUOTE_PLAN,
                 "relocate_source_cuts": tp.CONTEXT_BINARY_RANK_CUT_PLAN}):
            with self.assertRaisesRegex(
                    ValueError, r"^Saved generation checkpoint has an unknown or conflicting quote policy\.$"):
                tp.get_source_cut_plan(bad_auto)
        self.assertIs(False, tp.get_fresh_native_cut_plan(
            40000, LLMGenParams(segmentation="llm", context_length=8192)))
        self.assertIs(False, tp.get_fresh_native_cut_plan(
            12000, LLMGenParams(segmentation=json.loads('"quotes"'), context_length=8192)))
        self.assertIs(False, tp.get_fresh_native_cut_plan(
            12000, LLMGenParams(segmentation="llm", context_length=None)))
        self.assertEqual(
            tp.CONTEXT_BINARY_AUTO_CUT_PLAN,
            tp.get_context_cut_plan(
                True, 12000, LLMGenParams(segmentation="auto", context_length=8192, auto_quote_roles=False)),
        )
        self.assertFalse(tp.is_verified_split_plan(tp.NATIVE_CONTEXT_CUT_PLAN))
        self.assertFalse(tp.get_auto_quote_policy(tp.NATIVE_CONTEXT_CUT_PLAN))
        self.assertTrue(tp.get_auto_quote_policy(tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN))
        self.assertTrue(tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN))
        self.assertEqual(
            {tp.NATIVE_CUT_PLAN_KEY: tp.NATIVE_CONTEXT_CUT_PLAN},
            tp.get_saved_plan_fields(tp.NATIVE_CONTEXT_CUT_PLAN, params=LLMGenParams(segmentation="llm")),
        )

    def test_direct_run_three_pass_handles_fresh_legacy_and_corrupt_native_checkpoints(self):
        book = self._synthetic_gate_book()
        params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        # In-memory fresh run (output_path=None) uses NATIVE_CONTEXT_CUT_PLAN and sizes to 6 chunks.
        seen_chunks = []
        def stub_seg(_c, _m, chunk, _p, **_kw):
            seen_chunks.append(chunk)
            return [{"type": "NARRATOR", "text": chunk}]
        with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=stub_seg), \
                patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                    [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                    [{**row, "instruct": "Calm."} for row in b])), \
                contextlib.redirect_stdout(io.StringIO()):
            tp.run_three_pass(None, "fixture", book, params, 12000)
        self.assertEqual(6, len(seen_chunks))
        self.assertEqual(book.split(), " ".join(seen_chunks).split())
        # Direct run_three_pass with output_path resumes a pre-#3480 native checkpoint on its 3-chunk layout.
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "legacy.json")
            old_recs = tp.get_segment_chunk_records(book, 12000, params, relocate_source_cuts=False)
            self.assertEqual(3, len(old_recs))
            fp = tp.three_pass_fingerprint(book, "fixture", 12000, params, on_exhaustion="fail", keep_scope="line")
            tp._save_three_pass_checkpoint(
                out, fp, "segment", [{"type": "NARRATOR", "text": old_recs[0]["text"]}],
                1, [], [], ["adaptive_split"],
            )
            resumed_seen = []
            def stub_resume(_c, _m, chunk, _p, **_kw):
                resumed_seen.append(chunk)
                return [{"type": "NARRATOR", "text": chunk}]
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=stub_resume), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                out_rows = tp.run_three_pass(None, "fixture", book, params, 12000, output_path=out)
            self.assertEqual([r["text"] for r in old_recs[1:]], resumed_seen)
            self.assertEqual(book.split(), " ".join(r["text"] for r in out_rows).split())
        # Fresh direct run_three_pass with output_path saves NATIVE_CONTEXT_CUT_PLAN and 6 chunks.
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "fresh.json")
            fresh_seen = []
            def stub_fresh(_c, _m, chunk, _p, **_kw):
                fresh_seen.append(chunk)
                return [{"type": "NARRATOR", "text": chunk}]
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=stub_fresh), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", book, params, 12000, output_path=out)
            cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(out))
            self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, cp["fingerprint"].get(tp.NATIVE_CUT_PLAN_KEY))
            self.assertEqual(6, len(fresh_seen))
        # When fresh_native is False (chunk_size=40000, no reasoning), direct run_three_pass does not
        # read a saved native_cut_plan from output_path.
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "large.json")
            with patch.object(tp, "get_output_source_cut_plan") as lookup, \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=stub_seg), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", book, params, 40000, output_path=out)
            lookup.assert_not_called()
        # Direct Auto run_three_pass with output_path saves NATIVE_AUTO_QUOTE_PLAN and replays a
        # pre-#3433 CJK checkpoint's output estimate (count_unspaced_scripts=False).
        cjk_book = _synthetic_cjk_book(180)
        auto_params = LLMGenParams(
            context_length=32768, max_tokens=4096, hard_max_tokens=4096,
            segmentation="auto", auto_quote_roles=True,
        )
        old_cjk = tp.get_segment_chunk_records(
            cjk_book, 40000, auto_params, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
            count_unspaced_scripts=False,
        )
        fresh_cjk = tp.get_segment_chunk_records(
            cjk_book, 40000, auto_params, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
            count_unspaced_scripts=True,
        )
        self.assertNotEqual(len(old_cjk), len(fresh_cjk))
        with tempfile.TemporaryDirectory() as tmp:
            out_fresh = str(Path(tmp) / "auto_fresh.json")
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=lambda _c, _m, ch, _p, **_kw: [{"type": "NARRATOR", "text": ch}]), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", cjk_book, auto_params, 40000, output_path=out_fresh)
            cp_auto, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(out_fresh))
            self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, cp_auto["fingerprint"].get("auto_quote_policy"))
            self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE, cp_auto["fingerprint"].get(tp.OUTPUT_ESTIMATE_KEY))
            self.assertEqual(len(fresh_cjk), cp_auto["chunks_done"])
            # Pre-#3433 saved Auto checkpoint (no OUTPUT_ESTIMATE_KEY) replays old_cjk layout.
            out_old = str(Path(tmp) / "auto_old.json")
            fp_old = {
                **tp.three_pass_fingerprint(cjk_book, "fixture", 40000, auto_params, on_exhaustion="fail", keep_scope="line"),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=auto_params),
            }
            tp._save_three_pass_checkpoint(
                out_old, fp_old, "segment", [{"type": "NARRATOR", "text": old_cjk[0]["text"]}],
                1, [], [], ["clean"],
            )
            replayed_cjk = []
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=lambda _c, _m, ch, _p, **_kw: (replayed_cjk.append(ch), [{"type": "NARRATOR", "text": ch}])[1]), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", cjk_book, auto_params, 40000, output_path=out_old)
            self.assertEqual([r["text"] for r in old_cjk[1:]], replayed_cjk)
            # Post-#3433 saved Auto checkpoint (with OUTPUT_ESTIMATE_KEY) replays fresh_cjk layout.
            out_new = str(Path(tmp) / "auto_new.json")
            fp_new = {**fp_old, tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE}
            tp._save_three_pass_checkpoint(
                out_new, fp_new, "segment", [{"type": "NARRATOR", "text": fresh_cjk[0]["text"]}],
                1, [], [], ["clean"],
            )
            replayed_new = []
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=lambda _c, _m, ch, _p, **_kw: (replayed_new.append(ch), [{"type": "NARRATOR", "text": ch}])[1]), \
                    patch.object(tp, "attribute_batch_voted", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "speaker": "NARRATOR"} for row in b], [1.0] * len(b))), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda _c, _m, b, *_a, **_kw: (
                        [{**row, "instruct": "Calm."} for row in b])), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", cjk_book, auto_params, 40000, output_path=out_new)
            self.assertEqual([r["text"] for r in fresh_cjk[1:]], replayed_new)
        # Corrupt checkpoint on output_path still passes fresh_native to layout planning before
        # failing loudly via checkpoint loader.
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "out.json")
            Path(tp.three_pass_checkpoint_path(out)).write_text("{corrupt", encoding="utf-8")
            with patch.object(tp, "get_segment_chunk_records", wraps=tp.get_segment_chunk_records) as plan_spy, \
                    self.assertRaisesRegex(RuntimeError, "Invalid three-pass checkpoint"), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(None, "fixture", book, params, 12000, output_path=out)
            self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, plan_spy.call_args.kwargs["relocate_source_cuts"])


class BatchReasoningPreflightTests(unittest.TestCase):
    def _config(self, **llm_overrides):
        return {
            "llm_mode": "local",
            "llm_local": {
                "model_name": "fixture",
                "base_url": "http://localhost:1234/v1",
                **llm_overrides,
            },
            "generation": {
                "three_pass_segmentation": "llm",
                "max_tokens": 4096,
                "three_pass_attribute_context_chars": 0,
            },
        }

    def test_script_sizing_settings_and_identities_bind_effective_reasoning_effort(self):
        plain_cfg = self._config()
        high_cfg = self._config(reasoning_effort="high")
        extra_cfg = self._config(provider_extra_body={"reasoning_effort": "medium"})
        override_cfg = self._config(reasoning_effort="none", provider_extra_body={"reasoning_effort": "high"})

        plain = script.get_script_sizing_settings(plain_cfg)
        high = script.get_script_sizing_settings(high_cfg)
        extra = script.get_script_sizing_settings(extra_cfg)
        override = script.get_script_sizing_settings(override_cfg)

        self.assertNotIn("reasoning_effort", plain)
        self.assertEqual("high", high.get("reasoning_effort"))
        self.assertEqual("medium", extra.get("reasoning_effort"))
        self.assertEqual("none", override.get("reasoning_effort"))

        text = "A lamp stood on the north pier."
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, plain, [500], 2126),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, high, [500], 2126),
        )
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, high, [500], 2126),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, extra, [500], 2126),
        )
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, high, [500], 0),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, high, [500], 2126),
        )
        # A target as large as the book can still need a smaller cut or lose a rescue.
        eq_settings = {"chunk_size": len(text)}
        gt_settings = {"chunk_size": len(text) - 1}
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, eq_settings, [500], 4096),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, eq_settings, [500], 32768),
        )
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, gt_settings, [500], 4096),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, gt_settings, [500], 32768),
        )
        self.assertNotEqual(
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, {"instruct_context_chars": 25000}, [500], 4096),
            ruijerd_batch_script_jobs.get_batch_script_sizing_identity(text, {"instruct_context_chars": 25000}, [500], 32768),
        )
        # Speaker traits flag is forwarded only when enabled on the active prompt.
        self.assertNotIn("speaker_traits", plain)
        traits_cfg = json.loads(json.dumps(plain_cfg))
        traits_cfg["generation"]["three_pass_speaker_traits"] = True
        traits_settings = script.get_script_sizing_settings(traits_cfg)
        self.assertIs(True, traits_settings.get("speaker_traits"))
        self.assertNotEqual(tp.get_batch_config_digest(plain_cfg), tp.get_batch_config_digest(high_cfg))
        self.assertNotEqual(tp.get_batch_config_digest(high_cfg), tp.get_batch_config_digest(extra_cfg))

    def test_only_historical_layouts_keep_the_original_indexed_admission_budget(self):
        cfg = self._config(reasoning_effort="high")
        settings = script.get_script_sizing_settings(cfg)
        text = "A lamp stood on the north pier."
        saved = {"stage": "segment", "chunks_done": 0, "segmented": [], "reasoning_allowance": 1600}
        for plan in (False, tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, tp.BINARY_TAIL_RANK_CUT_PLAN):
            with self.subTest(plan=plan):
                legacy = dict(settings, relocate_source_cuts=plan)
                report = tp.build_three_pass_request_preflight(text, legacy, 1850, 1, interrupted_checkpoint=saved)
                totals = {r["stage"]: r["predicted_completion_tokens"] for r in report["requests"]}
                self.assertEqual({"segment": 2112, "attribute": 1856, "instruct": 1856}, totals)
                with self.assertRaisesRegex(TokenBudgetError, "One attribute"):
                    tp.build_three_pass_request_preflight(text, legacy, 1500, 1, interrupted_checkpoint=saved)
        # Fresh native quotes also use False. A saved context-sized plan already budgets reasoning.
        for plan, checkpoint in ((False, None), (True, saved), (tp.NATIVE_CONTEXT_CUT_PLAN, saved), (None, saved)):
            with self.subTest(plan=plan), self.assertRaisesRegex(TokenBudgetError, "One instruct"):
                tp.build_three_pass_request_preflight(
                    text, dict(settings, segmentation="quotes", **(
                        {"relocate_source_cuts": plan} if plan is not None else {})),
                    1850, 1, interrupted_checkpoint=checkpoint)

    def test_resume_sizing_marks_the_saved_layout_during_admission(self):
        from tests.test_issue_3250_3098_step1_recovery import (
            PARA_A, PARA_B, _Step1CancelHarness, _exact_regions)

        harness = _Step1CancelHarness(PARA_A + "\n\n" + PARA_B, config_overrides={"three_pass_segmentation": "llm"})
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])
        with patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight",
                          wraps=tp.build_three_pass_request_preflight) as preview:
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        self.assertTrue(preview.call_args.args[1].get("saved_layout"))
        self.assertEqual(2, len(harness.scheduled))

    def test_partial_sizing_inputs_bind_context_only_for_active_controls(self):
        def identity(settings, context):
            try:
                return ruijerd_batch_script_jobs.get_batch_script_sizing_identity("Text.", settings, None, context)
            except TypeError as error:
                self.fail(f"Optional sizing fields should have numeric defaults: {error}")

        self.assertEqual(identity({}, 0), identity({}, 4096))
        for field, value in (("reasoning_effort", "high"), ("attribute_context_chars", 20001),
                             ("attribute_target_chars", 1000), ("instruct_target_chars", 1000)):
            with self.subTest(field=field):
                self.assertNotEqual(identity({field: value}, 0), identity({field: value}, 4096))

    def test_sizing_uses_one_profile_snapshot_for_settings_and_worker_prompts(self):
        with patch_family(THREE_PASS_FAMILY, "load_default_model_profiles", wraps=tp.load_default_model_profiles) as load:
            settings = script.get_script_sizing_settings(self._config(reasoning_effort="high"))
        self.assertEqual("high", settings["reasoning_effort"])
        load.assert_called_once_with()

    def test_checkpoint_sizing_identity_binds_output_and_digest(self):
        settings = script.get_script_sizing_settings(self._config())
        text = "A bell rang."
        checkpoint = {"fingerprint": {}, "stage": "segment", "chunks_done": 0, "segmented": []}
        with patch.object(ruijerd_batch_script_jobs, "get_output_source_cut_plan", return_value=(False, checkpoint, "a" * 64)):
            try:
                _, identity = script.get_batch_script_sizing(
                    {"output_path": "book.json"}, text, settings, 8192, [500], NO_CAST_YET)
            except KeyError as error:
                self.fail(f"Valid checkpoint job rejected: {error}")
        self.assertEqual(("book.json", "a" * 64), identity[1:])

    def test_cached_sizing_matches_fresh_capacity_and_checks_rescue_windows(self):
        settings = script.get_script_sizing_settings(self._config())
        text = "A bell rang."
        report, identity = script.get_batch_script_sizing({}, text, settings, 8192, [500], NO_CAST_YET)
        job = {"prepared_source": {"preflight": {"report": report, "identity": identity}}}
        with patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight",
                          wraps=tp.build_three_pass_request_preflight) as scan:
            cached, key = script.get_batch_script_sizing(job, text, settings, 8192, [500], NO_CAST_YET)
            self.assertEqual((report, identity), (cached, key))
            scan.assert_not_called()
            changed, new_key = script.get_batch_script_sizing(job, text, settings, 8192, [250, 500], NO_CAST_YET)
            self.assertNotEqual(identity, new_key)
            self.assertEqual(1, scan.call_count)
            self.assertEqual(2, sum(r["stage"] == "segment_context_rescue" for r in changed["requests"]))

    def test_deterministic_cache_reuse_requires_a_single_fitting_chunk_and_matching_inputs(self):
        settings = dict(script.get_script_sizing_settings(self._config()), segmentation="quotes", chunk_size=600)
        text = '"Come home."'

        def check(source, delta, old_windows, new_windows, reuse):
            report, key = script.get_batch_script_sizing({}, source, settings, 0, old_windows, NO_CAST_YET)
            context = report["worst_predicted_tokens"] + delta
            job = {"prepared_source": {"preflight": {"report": report, "identity": key}}}
            with patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight",
                              wraps=tp.build_three_pass_request_preflight) as scan:
                try:
                    result, _ = script.get_batch_script_sizing(job, source, settings, context, new_windows, NO_CAST_YET)
                except KeyError as error:
                    self.fail(f"Complete sizing receipt rejected: {error}")
                except TokenBudgetError:
                    self.assertLess(delta, 0)
                else:
                    self.assertEqual(context, result["context_length"])
                    self.assertGreaterEqual(delta, 0)
                self.assertEqual(int(not reuse), scan.call_count)

        for delta in (-1, 0, 1):
            with self.subTest(delta=delta):
                check(text, delta, [500], [500], delta >= 0)
        check("", 8192, [500], [500], False)
        check((text + "\n\n") * 80, 8192, [500], [500], False)
        for before, after in (([500], [250]), ([250], [500])):
            check(text, 8192, before, after, False)

    def test_batch_dispatch_replans_cuts_and_rescues_after_context_discovery(self):
        cfg = self._config()
        cfg["generation"].update(three_pass_chunk_size=12000, context_rescue_windows=[500])
        long_text = "\n\n".join(
            f"Gate {i}. " + "An owl saw the river before the moon rose. " * 6 for i in range(42)).strip()
        for text, context, initial, chunks, worst in (
                (long_text, 8192, 9251, 2, 7226),
                ("A lamp stood on the north pier.", 1850, 1929, 1, 1791)):
            with self.subTest(context=context), tempfile.TemporaryDirectory() as tmp, \
                    patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value=cfg), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context", return_value={
                        "context": context, "parallel": 2, "known": True}):
                Path(tmp, "book.txt").write_text(text, encoding="utf-8")
                request = script.BatchScriptRequest(tasks=[{"filename": "book.txt"}])
                jobs = script.get_prepared_batch_script_jobs(request)
                prepared = jobs[0]["prepared_source"]["preflight"]["report"]
                self.assertFalse(prepared["context_length"])
                self.assertEqual((1, initial), (prepared["chunk_count"], prepared["worst_predicted_tokens"]))
                dispatched = script.build_batch_script_preflight(jobs, config=cfg)
                fresh = asyncio.run(script.generate_script_batch_preflight(request))
                self.assertEqual((chunks, worst), (fresh["books"][0]["chunk_count"], fresh["worst_request_tokens"]))
                self.assertEqual(fresh, dispatched)

    def test_batch_preflight_and_worker_agree_on_rescue_with_profile_reasoning(self):
        # 1. Context between plain rescue total (1929) and reasoning total (2953):
        # with high reasoning enabled, even primary Step 1 exceeds 2129, so both
        # preflight and digest-bound batch CLI refuse before any rescue call.
        target = "A lamp stood on the north pier."
        cfg = self._config(reasoning_effort="high")
        settings = script.get_script_sizing_settings(cfg)
        worker = tp.get_three_pass_run_params(cfg, {"context_length": 8192}, "high")
        system, _ = tp.get_segment_request_prompts(worker, chunk=target)
        rescue_user = sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(
            before="(start of book)", after="(end of book)", chunk=target)
        plain_total = (len(system) + len(rescue_user) + 2) // 3 + 512 + 512
        tight_context = plain_total + 200  # 2129
        with self.assertRaisesRegex(TokenBudgetError, "Pass-1"):
            script.get_batch_script_source_preflight({}, target, settings, tight_context, [500], NO_CAST_YET)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, snap, out = root / "book.txt", root / "snap.txt", root / "out.json"
            source.write_text(target, encoding="utf-8")
            snap.write_bytes(source.read_bytes())
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            argv = [
                "three_pass_generate", str(source), "--output", str(out), "--relocate-source-cuts",
                "--batch-source-snapshot", str(snap), hashlib.sha256(snap.read_bytes()).hexdigest(),
                "--batch-config-sha256", tp.get_batch_config_digest(cfg),
            ]
            client = _answering_client()
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(tp, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": tight_context, "parallel": 1}, "fixture")), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_with_context") as rescue_call, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(TokenBudgetError):
                    tp.main(client_factory=lambda *_: client)
            rescue_call.assert_not_called()

        # 2. Context where primary Step 1 WITH reasoning fits, plain rescue fits,
        # and reasoning rescue is right at the boundary: preflight and batch CLI
        # worker agree 100% both one token below and at the exact boundary.
        cfg_multi = self._config(reasoning_effort="high")
        cfg_multi["generation"]["three_pass_chunk_size"] = 600
        cfg_multi["generation"]["context_rescue_windows"] = [500]
        settings_multi = script.get_script_sizing_settings(cfg_multi)
        book = "\n\n".join([
            "Before context sentence on the pier. " * 16,
            target,
            "After context sentence by the boat. " * 16,
        ])
        chunks = [r["text"] for r in tp.get_segment_chunk_records(
            book, 600, tp.get_three_pass_run_params(cfg_multi, {"context_length": 8192}, "high"),
            relocate_source_cuts=True, context_windows=[500])]
        self.assertEqual(3, len(chunks))
        mid = chunks[1]
        self.assertEqual(target, mid)
        worker_multi = tp.get_three_pass_run_params(cfg_multi, {"context_length": 8192}, "high")
        sys_mid, _ = tp.get_segment_request_prompts(worker_multi, chunk=mid)
        mid_rescue_user = sylphiette_segment_step._CONTEXT_SEGMENT_USER.format(
            before=chunks[0][-500:], after=chunks[2][:500], chunk=mid)
        exact_mid_rescue = (
            (len(sys_mid) + len(mid_rescue_user) + 2) // 3
            + tp.resolve_completion_ceiling(len(mid.split()), worker_multi, source_text=mid)
            + 1024 + 512
        )
        for ctx, expect_mid_rescue in ((exact_mid_rescue - 1, 0), (exact_mid_rescue, 1)):
            with self.subTest(ctx=ctx, expect_mid_rescue=expect_mid_rescue):
                rep = script.get_batch_script_source_preflight({}, book, settings_multi, ctx, [500], NO_CAST_YET)
                mid_prompt = (len(sys_mid) + len(mid_rescue_user) + 2) // 3
                mid_rows = [
                    r for r in rep["requests"]
                    if r["stage"] == "segment_context_rescue" and r["prompt_tokens"] == mid_prompt
                ]
                self.assertEqual(expect_mid_rescue, len(mid_rows))
                w = replace(worker_multi, context_length=ctx, reasoning_allowance=1024)
                with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", return_value=[]) as send, \
                        contextlib.redirect_stdout(io.StringIO()):
                    tp.rescue_chunk_with_context(None, "fixture", chunks, 1, w, windows=[500], max_retries=0)
                self.assertEqual(expect_mid_rescue, send.call_count)
                # Full digest-bound batch CLI agrees on the middle chunk's rescue dispatch too.
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    source, snap, out = root / "book.txt", root / "snap.txt", root / "out.json"
                    source.write_text(book, encoding="utf-8")
                    snap.write_bytes(source.read_bytes())
                    (root / "config.json").write_text(json.dumps(cfg_multi), encoding="utf-8")
                    argv = [
                        "three_pass_generate", str(source), "--output", str(out), "--relocate-source-cuts",
                        "--batch-source-snapshot", str(snap), hashlib.sha256(snap.read_bytes()).hexdigest(),
                        "--batch-config-sha256", tp.get_batch_config_digest(cfg_multi),
                    ]
                    client = _answering_client()
                    def segment_reply(_c, _m, ch, _p, **kw):
                        if ch == target:
                            if kw.get("failure_sink") is not None:
                                kw["failure_sink"].append({"context_required"})
                            return []
                        return [{"type": "NARRATOR", "text": ch}]
                    with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp}), \
                            patch.object(sys, "argv", argv), \
                            patch.object(tp, "ensure_ideal_settings",
                                         return_value=(False, {"context_length": ctx, "parallel": 1}, "fixture")), \
                            patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=segment_reply), \
                            patch_family(THREE_PASS_FAMILY, "segment_chunk_with_context", return_value=[]) as cli_rescue, \
                            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as caught:
                            tp.main(client_factory=lambda *_, c=client: c)
                    self.assertNotEqual(0, caught.exception.code)
                    self.assertEqual(expect_mid_rescue, cli_rescue.call_count)

    def test_initial_step1_layout_sizing_seeds_reasoning_allowance_at_8192_context(self):
        english = "\n\n".join(
            f"{i}. " + "Mira walked past the orchard before the river rose. " * 7
            for i in range(95)
        )
        params = LLMGenParams(
            context_length=8192, max_tokens=8192, hard_max_tokens=32768,
            segmentation="llm", segment_output_ratio=3.0, reasoning_effort="high",
        )
        allowance = tp.get_initial_reasoning_allowance(params)
        self.assertEqual(1024, allowance)
        for plan in (True, tp.NATIVE_CONTEXT_CUT_PLAN):
            with self.subTest(plan=plan):
                records = tp.get_segment_chunk_records(english, 12000, params, relocate_source_cuts=plan)
                self.assertEqual(english.split(), " ".join(r["text"] for r in records).split())
                largest = 0
                for rec in records:
                    chunk = rec["text"]
                    sys_p, tmpl = tp.get_segment_request_prompts(params, chunk=chunk)
                    usr_p = tp.get_segment_user_prompt(tmpl.format(chunk=chunk), None)
                    p_tok = get_prompt_token_estimate([{"content": sys_p}, {"content": usr_p}])
                    c_tok = tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk)
                    largest = max(largest, p_tok + c_tok + allowance + 512)
                self.assertLessEqual(largest, 8192)
        # Preflight reports segment totals including the 1024 reasoning allowance and all fit <= 8192.
        quoted = "\n\n".join(
            f'{i}. "Wait by the arch," Mira said. ' + "The river rose above the stone bridge. " * 6
            for i in range(95)
        )
        cfg = self._config(reasoning_effort="high")
        cfg["generation"].update({
            "three_pass_chunk_size": 12000,
            "max_tokens": 8192,
            "three_pass_attribute_batch_size": 5,
        })
        settings = script.get_script_sizing_settings(cfg)
        report = script.get_batch_script_source_preflight({}, quoted, settings, 8192, [500], NO_CAST_YET)
        seg_rows = [r for r in report["requests"] if r["stage"] == "segment"]
        self.assertTrue(seg_rows)
        self.assertLessEqual(max(r["predicted_total_tokens"] for r in seg_rows), 8192)
        for row in seg_rows:
            self.assertGreaterEqual(row["predicted_completion_tokens"], 512 + 1024)
        # Interrupted checkpoint's learned reasoning_allowance is also honored by preflight,
        # unless reasoning_effort is explicitly disabled ("none").
        saved_cp = {"stage": "segment", "chunks_done": 0, "segmented": [], "reasoning_allowance": 1600}
        plain_settings = script.get_script_sizing_settings(self._config())
        cp_report = tp.build_three_pass_request_preflight(
            "A lamp stood on the north pier.", plain_settings, 8192, 1, [500],
            interrupted_checkpoint=saved_cp)
        cp_seg = [r for r in cp_report["requests"] if r["stage"] == "segment"][0]
        self.assertEqual(512 + 1600, cp_seg["predicted_completion_tokens"])
        off_settings = script.get_script_sizing_settings(self._config(reasoning_effort="none"))
        off_report = tp.build_three_pass_request_preflight(
            "A lamp stood on the north pier.", off_settings, 8192, 1, [500],
            interrupted_checkpoint=saved_cp)
        off_seg = [r for r in off_report["requests"] if r["stage"] == "segment"][0]
        self.assertEqual(512, off_seg["predicted_completion_tokens"])

    def test_batch_cli_refuses_when_profile_reasoning_changes_after_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, snap, out = root / "book.txt", root / "snap.txt", root / "script.json"
            source.write_text("The river ran past the orchard.", encoding="utf-8")
            snap.write_bytes(source.read_bytes())
            cfg = self._config(reasoning_effort="high")
            digest = tp.get_batch_config_digest(cfg)
            cfg["llm_local"]["reasoning_effort"] = "low"
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            argv = [
                "three_pass_generate", str(source), "--output", str(out), "--segmentation", "quotes",
                "--batch-source-snapshot", str(snap), hashlib.sha256(snap.read_bytes()).hexdigest(),
                "--batch-config-sha256", digest,
            ]
            errors = io.StringIO()
            factory_calls = 0

            def factory(*_args):
                nonlocal factory_calls
                factory_calls += 1
                return _answering_client()

            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(tp, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": 32768, "parallel": 1}, "fixture")), \
                    contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    tp.main(client_factory=factory)
            self.assertNotEqual(0, caught.exception.code)
            self.assertIn("Batch generation settings changed after sizing. Run preflight again.", errors.getvalue())
            self.assertEqual(0, factory_calls)
            self.assertFalse(out.exists())

    def test_batch_routes_accept_context_sized_resume_with_learned_reasoning_allowance(self):
        text = "\n\n".join(
            f"Mira counted gate {n}. " + "The lantern shone along the pier. " * 14
            for n in range(8)
        ).strip()
        context = 4100
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            source.write_text(text, encoding="utf-8")
            config = {
                "llm_mode": "local",
                "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1",
                              "reasoning_effort": "high", "context_length": context},
                "generation": {"max_tokens": 8192, "three_pass_segmentation": "llm",
                               "three_pass_chunk_size": 600, "three_pass_instruct_target_chars": 500},
            }
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            request = script.BatchScriptRequest(tasks=[{"filename": source.name}], strip_front_matter=False)

            def call_batch_routes(active_config, planned_context):
                with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value=active_config), \
                        patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                                     return_value={"context": planned_context, "known": True, "parallel": 1}):
                    preview = asyncio.run(script.generate_script_batch_preflight(request))
                    bg = script.BackgroundTasks()
                    with patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
                            patch_family(SCRIPT_ROUTER_FAMILY, "schedule_claimed_background_task") as scheduled:
                        started = asyncio.run(script.generate_script_batch_start(request, bg))
                    return preview, started, scheduled.call_count

            fresh_preview, fresh_start, fresh_scheduled = call_batch_routes(config, context)
            self.assertEqual("started", fresh_start["status"])
            self.assertEqual(1, fresh_scheduled)

            with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value=config):
                job, = script.get_batch_script_request_jobs(request, config)
            output = job["output_path"]
            checkpoint_path = tp.three_pass_checkpoint_path(output)

            def run_worker(*, interrupt):
                command = script.build_generate_script_command(
                    str(source), output_path=output, strip_front_matter=False)[2:]
                calls = []
                real_adaptive = tp.segment_chunk_adaptively

                def adaptive(client, model, chunk, params, **kwargs):
                    if kwargs.get("resolution_sink") is not None:
                        calls.append(params.reasoning_allowance)
                        if interrupt and len(calls) == 2:
                            raise KeyboardInterrupt
                    return real_adaptive(client, model, chunk, params, **kwargs)

                def answer(_client, _model, chunk, _params, **kwargs):
                    kwargs["attempt_observer"]({"reasoning_tokens": 1900})
                    return [{"type": "NARRATOR", "text": row} for row in chunk.split()]

                with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                        patch.object(sys, "argv", command), \
                        patch.object(tp, "ensure_ideal_settings",
                                     return_value=(False, {"context_length": context, "parallel": 1}, "stub")), \
                        patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=adaptive), \
                        patch_family(THREE_PASS_FAMILY, "segment_chunk", side_effect=answer), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if interrupt:
                        with self.assertRaises(KeyboardInterrupt):
                            tp.main(client_factory=lambda *_: _answering_client())
                    else:
                        tp.main(client_factory=lambda *_: _answering_client())
                return calls

            first_allowances = run_worker(interrupt=True)
            self.assertEqual([1024, 1900], first_allowances)
            checkpoint, before_digest = get_generation_checkpoint_snapshot(checkpoint_path)
            self.assertEqual(1, checkpoint["chunks_done"])
            self.assertEqual(1900, checkpoint["reasoning_allowance"])
            self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, tp.get_source_cut_plan(checkpoint["fingerprint"]))

            # Same settings with learned allowance must be accepted by both batch routes,
            # while still reporting the learned allowance in worst_request_tokens.
            try:
                resumed_preview, resumed_start, resumed_scheduled = call_batch_routes(config, context)
            except HTTPException as exc:
                self.fail(f"Valid context-sized resume was refused: {exc.status_code} {exc.detail}")
            self.assertEqual("started", resumed_start["status"])
            self.assertEqual(1, resumed_scheduled)
            self.assertGreater(resumed_preview["worst_request_tokens"], fresh_preview["worst_request_tokens"])
            self.assertEqual(before_digest, get_generation_checkpoint_snapshot(checkpoint_path)[1])

            # Genuine context or extra-context refusals must still reject the resumed checkpoint.
            with self.assertRaises(HTTPException) as small_ctx:
                call_batch_routes({**config, "llm_local": {**config["llm_local"], "context_length": 3000}}, 3000)
            self.assertEqual(400, small_ctx.exception.status_code)
            with self.assertRaises(HTTPException) as tight_input:
                call_batch_routes(
                    {**config, "llm_local": {**config["llm_local"], "max_input_tokens": 1500}},
                    context)
            self.assertEqual(400, tight_input.exception.status_code)

            # Unset reasoning effort with learned allowance keeps initial 0 admission,
            # reports 1900 in completion tokens, and still refuses when context drops below 0-allowance fit.
            unset_settings = script.get_resume_sizing_settings(
                script.get_script_sizing_settings({
                    **config, "llm_local": {**config["llm_local"], "reasoning_effort": None}}),
                None, checkpoint)
            try:
                unset_report = tp.build_three_pass_request_preflight(
                    text, unset_settings, 3500, 1, interrupted_checkpoint=checkpoint)
            except TokenBudgetError as exc:
                self.fail(f"Unset reasoning resume should fit initial 0 allowance: {exc}")
            unset_attr = [r for r in unset_report["requests"] if r["stage"] == "attribute"]
            self.assertTrue(unset_attr)
            self.assertEqual(256 + 1900, unset_attr[0]["predicted_completion_tokens"])
            with self.assertRaisesRegex(TokenBudgetError, "One attribute"):
                tp.build_three_pass_request_preflight(
                    text, unset_settings, 2200, 1, interrupted_checkpoint=checkpoint)

            # Pass 3 (instruct) tight context with learned 1900 allowance fits initial 1024,
            # while refusing when lowered below initial 1024 fit.
            instruct_settings = script.get_resume_sizing_settings(
                script.get_script_sizing_settings({
                    **config, "generation": {**config["generation"],
                                             "three_pass_attribute_context_chars": 0,
                                             "three_pass_instruct_context_chars": 2500}}),
                None, checkpoint)
            try:
                instruct_report = tp.build_three_pass_request_preflight(
                    text, instruct_settings, 4100, 1, interrupted_checkpoint=checkpoint)
            except TokenBudgetError as exc:
                self.fail(f"Instruct resume should fit initial 1024 allowance: {exc}")
            instruct_rows = [r for r in instruct_report["requests"] if r["stage"] == "instruct"]
            self.assertTrue(instruct_rows)
            self.assertEqual(256 + 1900, instruct_rows[0]["predicted_completion_tokens"])
            with self.assertRaisesRegex(TokenBudgetError, "One instruct"):
                tp.build_three_pass_request_preflight(
                    text, instruct_settings, 3200, 1, interrupted_checkpoint=checkpoint)

            resumed_allowances = run_worker(interrupt=False)
            self.assertEqual([1900] * 7, resumed_allowances)
            rows = json.loads(Path(output).read_text(encoding="utf-8"))
            self.assertEqual(text.split(), " ".join(row["text"] for row in rows).split())

    def test_unmarked_checkpoint_refuses_mismatched_context_layout_and_allows_legacy_layout(self):
        text = "\n\n".join(
            f"Mira visited gate {i}. "
            + "The river rose above the stone bridge before the fox came back. " * 6
            for i in range(78)
        ).strip()
        params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm", reasoning_effort="high")

        def run_direct(output, *, interrupt=False, strict=False, relocate_source_cuts=None):
            dispatched = []
            status = []

            def adaptive(_client, _model, chunk, _params, **_kw):
                dispatched.append(chunk)
                if interrupt and len(dispatched) == 2:
                    raise KeyboardInterrupt
                return [{"type": "NARRATOR", "text": s} for s in re.split(r"(?<=\.)\s+", chunk)]

            def instruct(_client, _model, batch, *_args, **_kw):
                return [{**entry, "instruct": "Clear and direct."} for entry in batch]

            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=adaptive), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=instruct), \
                    contextlib.redirect_stdout(io.StringIO()):
                rows = tp.run_three_pass(
                    _answering_client(), "fixture", text, params, 12000,
                    output_path=str(output), require_matching_checkpoint=strict,
                    instruct_target_chars=500, relocate_source_cuts=relocate_source_cuts,
                    on_run_start=lambda *label: status.append(label))
            return rows, dispatched, status

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_out = root / "book.json"
            seed_cp = Path(tp.three_pass_checkpoint_path(str(seed_out)))
            with self.assertRaises(KeyboardInterrupt):
                run_direct(seed_out, interrupt=True)
            snapshot, _ = get_generation_checkpoint_snapshot(seed_cp)
            self.assertEqual(1, snapshot["chunks_done"])
            self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, snapshot["fingerprint"].get(tp.NATIVE_CUT_PLAN_KEY))

            # Intact context-sized checkpoint resumes and preserves all 5,928 words.
            intact_out = root / "intact.json"
            Path(tp.three_pass_checkpoint_path(str(intact_out))).write_text(json.dumps(snapshot), encoding="utf-8")
            rows, dispatched, status = run_direct(intact_out, strict=True)
            self.assertEqual([("resumed", tp.NATIVE_CONTEXT_CUT_PLAN)], status)
            self.assertEqual([5696, 5696, 5696, 5696, 3254], [len(c) for c in dispatched])
            self.assertEqual(text.split(), " ".join(r["text"] for r in rows).split())

            # Stripping native_cut_plan must refuse cleanly in both strict and non-strict direct calls,
            # preserving checkpoint bytes intact and dispatching zero chunks.
            stripped = json.loads(json.dumps(snapshot))
            stripped["fingerprint"].pop(tp.NATIVE_CUT_PLAN_KEY)
            for strict in (True, False):
                stripped_out = root / f"stripped_{strict}.json"
                stripped_cp = Path(tp.three_pass_checkpoint_path(str(stripped_out)))
                stripped_cp.write_text(json.dumps(stripped), encoding="utf-8")
                digest_before = get_generation_checkpoint_snapshot(stripped_cp)[1]
                dispatched_calls = []
                statuses = []
                with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively",
                                  side_effect=lambda *_a, calls=dispatched_calls, **_k: calls.append(1)), \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "does not match this cut plan"):
                        tp.run_three_pass(
                            _answering_client(), "fixture", text, params, 12000,
                            output_path=str(stripped_out), require_matching_checkpoint=strict,
                            instruct_target_chars=500,
                            on_run_start=lambda *label, sink=statuses: sink.append(label))
                self.assertEqual([], dispatched_calls)
                self.assertEqual([], statuses)
                self.assertEqual(digest_before, get_generation_checkpoint_snapshot(stripped_cp)[1])
                self.assertFalse(stripped_out.exists())

            # Preflight / batch admission on the stripped checkpoint also refuses before scheduling a worker.
            cfg_12k = self._config(reasoning_effort="high")
            cfg_12k["generation"]["three_pass_chunk_size"] = 12000
            cfg_12k["generation"]["max_tokens"] = 8192
            settings = script.get_resume_sizing_settings(
                script.get_script_sizing_settings(cfg_12k), None, stripped)
            with self.assertRaisesRegex(ValueError, "does not match this cut plan"):
                tp.build_three_pass_request_preflight(
                    text, settings, 8192, 1, interrupted_checkpoint=stripped)

            # Default CLI (without --require-matching-checkpoint) refuses a stripped checkpoint
            # with exit 1, zero chunks sent, no publication, and checkpoint bytes preserved intact.
            source = root / "book.txt"
            source.write_text(text, encoding="utf-8")
            (root / "config.json").write_text(json.dumps({
                "llm_mode": "local",
                "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
                "generation": {"max_tokens": 8192},
            }), encoding="utf-8")
            cli_out = root / "cli.json"
            cli_cp = Path(tp.three_pass_checkpoint_path(str(cli_out)))
            cli_args = ["three_pass_generate", str(source), "--output", str(cli_out),
                        "--segmentation", "llm", "--chunk-size", "12000", "--reasoning-effort", "high"]
            cli_seed_seen = []
            real_adaptive = tp.segment_chunk_adaptively

            def seed_adaptive(client, model, chunk, call_params, **kw):
                if kw.get("resolution_sink") is not None:
                    cli_seed_seen.append(chunk)
                    if len(cli_seed_seen) == 2:
                        raise KeyboardInterrupt
                return real_adaptive(client, model, chunk, call_params, **kw)

            def seed_answer(_client, _model, chunk, _params, **_kw):
                return [{"type": "NARRATOR", "text": s} for s in re.split(r"(?<=\.)\s+", chunk)]

            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", cli_args), \
                    patch.object(tp, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": 8192, "parallel": 1}, "stub")), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk", side_effect=seed_answer), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=seed_adaptive), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    tp.main(client_factory=lambda *_: _answering_client())
            cli_snap, _ = get_generation_checkpoint_snapshot(cli_cp)
            self.assertEqual(tp.NATIVE_CONTEXT_CUT_PLAN, cli_snap["fingerprint"].pop(tp.NATIVE_CUT_PLAN_KEY))
            cli_cp.write_text(json.dumps(cli_snap), encoding="utf-8")
            cli_digest = get_generation_checkpoint_snapshot(cli_cp)[1]
            cli_seen = []
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", cli_args), \
                    patch.object(tp, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": 8192, "parallel": 1}, "stub")), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=lambda *_a, **_k: cli_seen.append(1)), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as exited:
                    tp.main(client_factory=lambda *_: _answering_client())
            self.assertEqual(1, exited.exception.code)
            self.assertEqual([], cli_seen)
            self.assertFalse(cli_out.exists())
            self.assertEqual(cli_digest, get_generation_checkpoint_snapshot(cli_cp)[1])

            # Legitimate pre-#3480 legacy unmarked checkpoint (11,791-char chunk 0) still resumes cleanly,
            # both with resolutions present and with pre-resolutions key omitted.
            legacy_out = root / "legacy.json"
            legacy_cp = Path(tp.three_pass_checkpoint_path(str(legacy_out)))
            with self.assertRaises(KeyboardInterrupt):
                run_direct(legacy_out, interrupt=True, relocate_source_cuts=False)
            legacy_snap, _ = get_generation_checkpoint_snapshot(legacy_cp)
            self.assertNotIn(tp.NATIVE_CUT_PLAN_KEY, legacy_snap["fingerprint"])
            self.assertEqual(1, legacy_snap["chunks_done"])
            for label, payload in (
                    ("with_resolutions", legacy_snap),
                    ("without_resolutions", {k: v for k, v in legacy_snap.items() if k != "resolutions"})):
                with self.subTest(label=label):
                    out_path = root / f"legacy_{label}.json"
                    Path(tp.three_pass_checkpoint_path(str(out_path))).write_text(
                        json.dumps(payload), encoding="utf-8")
                    try:
                        rows, dispatched, status = run_direct(out_path, strict=True)
                    except RuntimeError as exc:
                        self.fail(f"Legacy unmarked checkpoint ({label}) should resume cleanly: {exc}")
                    self.assertEqual([("resumed", False)], status)
                    self.assertEqual([11801, 8138], [len(c) for c in dispatched])
                    self.assertEqual(text.split(), " ".join(r["text"] for r in rows).split())

    def test_unmarked_checkpoint_layout_guard_covers_failures_auto_and_identical_layouts(self):
        text = "\n\n".join(
            f"Mira visited gate {i}. "
            + "The river rose above the stone bridge before the fox came back. " * 6
            for i in range(78)
        ).strip()
        params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm", reasoning_effort="high")
        legacy_records = tp.get_segment_chunk_records(text, 12000, params, relocate_source_cuts=False)
        context_records = tp.get_segment_chunk_records(text, 12000, params, relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN)
        self.assertEqual(3, len(legacy_records))
        self.assertEqual(6, len(context_records))

        def seg_rows(chunk):
            return [{"type": "NARRATOR", "text": s} for s in re.split(r"(?<=\.)\s+", chunk)]

        def assert_accepts(src, size, call_params, recs, cp):
            try:
                tp._verify_unmarked_checkpoint_layout(src, size, call_params, recs, cp)
            except (ValueError, TokenBudgetError) as exc:
                self.fail(f"Expected unmarked checkpoint layout to be accepted: {exc}")

        # segment_failed with chunks_done=0: mismatched chunks_total, source, or chunk number refuses; matching passes.
        base_failed = {"stage": "segment_failed", "chunks_done": 0, "segmented": [], "resolutions": []}
        for bad_failed in (
                {"pass": "segment", "chunk": 1, "chunks_total": 6, "source": legacy_records[0]["text"]},
                {"pass": "segment", "chunk": 1, "chunks_total": 6, "source": context_records[0]["text"]},
                {"pass": "segment", "chunk": 1, "chunks_total": 3, "source": context_records[0]["text"]},
                {"pass": "segment", "chunk": True, "chunks_total": 3, "source": legacy_records[0]["text"]},
                {"pass": "segment", "chunk": 0, "chunks_total": 3, "source": legacy_records[0]["text"]},
                {"pass": "segment", "chunk": 4, "chunks_total": 3, "source": legacy_records[0]["text"]}):
            with self.subTest(bad_failed=bad_failed), self.assertRaisesRegex(ValueError, "does not match this cut plan"):
                tp._verify_unmarked_checkpoint_layout(
                    text, 12000, params, legacy_records, {**base_failed, "failed": bad_failed})
        assert_accepts(
            text, 12000, params, legacy_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 1, "chunks_total": 3,
                                       "source": legacy_records[0]["text"]}})

        # diagnostic_failures + diagnostic_segment_resume: mismatched failure source or prefix refuses; matching passes.
        legacy_seg0 = seg_rows(legacy_records[0]["text"])
        context_seg0 = seg_rows(context_records[0]["text"])
        diag_bad_source = {
            "stage": "segment_incomplete", "chunks_done": 1, "segmented": [], "resolutions": ["fail"],
            "diagnostic_failures": [{"pass": "segment", "chunk": 1, "source": context_records[0]["text"]}],
            "diagnostic_segment_resume": {"chunks_done": 0, "segmented_entries": 0},
        }
        with self.assertRaisesRegex(ValueError, "does not match this cut plan"):
            tp._verify_unmarked_checkpoint_layout(text, 12000, params, legacy_records, diag_bad_source)
        diag_bad_prefix = {
            "stage": "segment_incomplete", "chunks_done": 2, "segmented": context_seg0,
            "resolutions": ["clean", "fail"], "segment_chunk_counts": [len(context_seg0), 0],
            "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
            "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(context_seg0)},
        }
        with self.assertRaisesRegex(ValueError, "does not match this cut plan"):
            tp._verify_unmarked_checkpoint_layout(text, 12000, params, legacy_records, diag_bad_prefix)
        diag_ok = {
            "stage": "segment_incomplete", "chunks_done": 2, "segmented": legacy_seg0,
            "resolutions": ["clean", "fail"], "segment_chunk_counts": [len(legacy_seg0), 0],
            "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
            "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(legacy_seg0)},
        }
        assert_accepts(text, 12000, params, legacy_records, diag_ok)

        # Auto mode with params.auto_quote_roles=False (overwritten on unmarked resume) still detects
        # NATIVE_AUTO_QUOTE_PLAN divergence and refuses mismatched context-sized prefix.
        auto_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="auto",
                                   reasoning_effort="high", auto_quote_roles=False)
        with self.assertRaisesRegex(ValueError, "does not match this cut plan"):
            tp._verify_unmarked_checkpoint_layout(
                text, 12000, auto_params, legacy_records,
                {"stage": "segment", "chunks_done": 1, "segmented": context_seg0,
                 "resolutions": ["clean"], "segment_chunk_counts": [len(context_seg0)]})

        # Non-context-sized (quotes mode), zero-progress (without replanning), and identical-layout short texts return cleanly.
        quotes_params = replace(params, segmentation="quotes")
        assert_accepts(
            text, 12000, quotes_params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": context_seg0, "resolutions": ["clean"]})
        with patch_family(THREE_PASS_FAMILY, "_get_segment_chunk_plan",
                          side_effect=AssertionError("zero-progress unmarked checkpoint should not replan")):
            assert_accepts(
                text, 12000, params, legacy_records,
                {"stage": "segment", "chunks_done": 0, "segmented": [], "resolutions": []})
        # Pre-resolutions legacy checkpoint whose model chunk uses the gate path (not exact quote match)
        # still resumes cleanly by normalizing missing resolutions to ["resumed"].
        gate_seg0 = list(legacy_seg0)
        gate_seg0[0] = {"type": "NARRATOR", "text": gate_seg0[0]["text"].replace("visited", "approached", 1)}
        assert_accepts(
            text, 12000, params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": gate_seg0,
             "segment_chunk_counts": [len(gate_seg0)]})
        short = "Mira stood at the harbor gate."
        short_records = tp.get_segment_chunk_records(short, 12000, params, relocate_source_cuts=False)
        assert_accepts(
            short, 12000, params, short_records,
            {"stage": "segment", "chunks_done": 1, "segmented": [{"type": "NARRATOR", "text": "placeholder"}],
             "resolutions": ["clean"]})

        # When fresh context planning raises TokenBudgetError (tight context), still validate saved prefix.
        tight_params = replace(params, context_length=1500)
        assert_accepts(
            text, 12000, tight_params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": legacy_seg0,
             "resolutions": ["clean"], "segment_chunk_counts": [len(legacy_seg0)]})
        with self.assertRaisesRegex(ValueError, "does not match this cut plan"):
            tp._verify_unmarked_checkpoint_layout(
                text, 12000, tight_params, legacy_records,
                {"stage": "segment", "chunks_done": 1, "segmented": context_seg0,
                 "resolutions": ["clean"], "segment_chunk_counts": [len(context_seg0)]})

    def test_phase2_survivor_edge_guards_and_receipt_resume_sizing(self):
        from tests.test_issue_3250_3098_step1_recovery import (
            PARA_A, PARA_B, _Step1CancelHarness, _exact_regions)

        # 1. Single-book resume sizing forwards saved_receipt and saved_checkpoint to get_resume_sizing_settings.
        harness = _Step1CancelHarness(PARA_A + "\n\n" + PARA_B, config_overrides={"three_pass_segmentation": "llm"})
        self.addCleanup(harness.close)
        _, _, cancelled = harness.run_and_cancel(_exact_regions)
        self.assertTrue(cancelled)
        fake_receipt = {"spec": {"relocate_source_cuts": tp.BINARY_TAIL_RANK_CUT_PLAN}}
        with patch_family(SCRIPT_ROUTER_FAMILY, "_load_recovery_receipt", return_value=fake_receipt), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_get_recovery_provenance"), \
                patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight",
                             wraps=tp.build_three_pass_request_preflight) as preview, \
                contextlib.suppress(script.AppError):
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        self.assertTrue(preview.called)
        self.assertEqual(tp.BINARY_TAIL_RANK_CUT_PLAN, preview.call_args.args[1].get("relocate_source_cuts"))

        fake_cp = {"stage": "segment", "chunks_done": 1, "segmented": [],
                   "fingerprint": {"relocate_source_cuts": tp.BINARY_TAIL_RANK_CUT_PLAN}}
        with patch_family(SCRIPT_ROUTER_FAMILY, "_load_recovery_receipt", return_value=None), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_current_generation_checkpoint", return_value=fake_cp), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_get_recovery_provenance"), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_get_interrupted_legacy_cut", return_value=None), \
                patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight",
                             wraps=tp.build_three_pass_request_preflight) as preview, \
                contextlib.suppress(script.AppError):
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        self.assertTrue(preview.called)
        self.assertEqual(tp.BINARY_TAIL_RANK_CUT_PLAN, preview.call_args.args[1].get("relocate_source_cuts"))

        # 2. Exact refusal messages, stage/pass comparisons, failure bounds, and non-interned strings.
        text = "\n\n".join(
            f"Mira visited gate {i}. "
            + "The river rose above the stone bridge before the fox came back. " * 6
            for i in range(78)
        ).strip()
        params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm", reasoning_effort="high")
        legacy_records = tp.get_segment_chunk_records(text, 12000, params, relocate_source_cuts=False)
        context_records = tp.get_segment_chunk_records(text, 12000, params, relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN)
        legacy_seg0 = [{"type": "NARRATOR", "text": s} for s in re.split(r"(?<=\.)\s+", legacy_records[0]["text"])]
        context_seg0 = [{"type": "NARRATOR", "text": s} for s in re.split(r"(?<=\.)\s+", context_records[0]["text"])]
        gate_seg0 = list(legacy_seg0)
        gate_seg0[0] = {"type": "NARRATOR", "text": gate_seg0[0]["text"].replace("visited", "approached", 1)}

        def assert_accepts(src, size, call_params, recs, cp, **kw):
            try:
                tp._verify_unmarked_checkpoint_layout(src, size, call_params, recs, cp, **kw)
            except (ValueError, TokenBudgetError, TypeError) as exc:
                self.fail(f"Expected unmarked checkpoint layout to be accepted: {exc}")

        def assert_refuses_exact(src, size, call_params, recs, cp, expected_msg, **kw):
            try:
                tp._verify_unmarked_checkpoint_layout(src, size, call_params, recs, cp, **kw)
            except ValueError as exc:
                self.assertEqual(expected_msg, str(exc))
            except (TypeError, IndexError, KeyError, RuntimeError, TokenBudgetError) as exc:
                self.fail(f"Expected ValueError({expected_msg!r}), got {type(exc).__name__}: {exc}")
            else:
                self.fail(f"Expected ValueError({expected_msg!r}) was not raised")

        msg_cp = "Saved checkpoint does not match this cut plan; saved progress was preserved."
        msg_seg = "Saved segmentation does not match this cut plan; saved progress was preserved."

        # Exact error strings + chunks_total < len(chunks) + chunks_total > 256 (non-cached int identity)
        # + chunk=0 with source==chunks[-1] + chunk==len(chunks) (upper bound & chunk_num - 1 vs >> 1)
        # + equal non-identical source string + source > chunks[0].
        base_failed = {"stage": "segment_failed", "chunks_done": 0, "segmented": [], "resolutions": []}
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 1, "chunks_total": 2,
                                       "source": legacy_records[0]["text"]}},
            msg_cp)
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 0, "chunks_total": 3,
                                       "source": legacy_records[-1]["text"]}},
            msg_cp)
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 1, "chunks_total": 3,
                                       "source": legacy_records[0]["text"] + " extra"}},
            msg_cp)
        assert_accepts(
            text, 12000, params, legacy_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 3, "chunks_total": 3,
                                       "source": "".join(list(legacy_records[2]["text"]))}})
        # Non-cached int (>256) kills `chunks_total is not len(chunks)`.
        many_records = [{"text": f"Chunk {i}."} for i in range(260)]
        assert_accepts(
            text, 12000, params, many_records,
            {**base_failed, "failed": {"pass": "segment", "chunk": 1, "chunks_total": int("260"),
                                       "source": many_records[0]["text"]}})

        # Stage and pass string equality (<, >, is) and `and isinstance(failed, dict)` vs `or`.
        for non_failed_stage in ("segment", "segment_incomplete"):
            assert_accepts(
                text, 12000, params, legacy_records,
                {"stage": non_failed_stage, "chunks_done": 0, "segmented": [], "resolutions": [],
                 "failed": {"pass": "segment", "chunks_total": 99}})
        non_interned_stage = "".join(["segment", "_failed"])
        non_interned_pass = "".join(["seg", "ment"])
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": non_interned_stage, "chunks_done": 0, "segmented": [], "resolutions": [],
             "failed": {"pass": non_interned_pass, "chunks_total": 99}},
            msg_cp)
        for non_seg_pass in ("attribute", "step2"):
            assert_accepts(
                text, 12000, params, legacy_records,
                {**base_failed, "failed": {"pass": non_seg_pass, "chunks_total": 99}})
            assert_accepts(
                text, 12000, params, legacy_records,
                {"stage": "segment", "chunks_done": 0, "segmented": [], "resolutions": [],
                 "diagnostic_failures": [{"pass": non_seg_pass, "chunk": 1, "source": "bad"}]})
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 1, "segmented": [], "resolutions": ["fail"],
             "diagnostic_failures": [{"pass": non_interned_pass, "chunk": 1, "source": "bad"}],
             "diagnostic_segment_resume": {"chunks_done": 0, "segmented_entries": 0}},
            msg_cp)

        # Gate-path resolutions, segment_chunk_counts, missing/invalid resolutions, and diagnostic rollback defaults.
        assert_accepts(
            text, 12000, params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": gate_seg0,
             "resolutions": ["clean"], "segment_chunk_counts": [len(gate_seg0)]})
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": gate_seg0,
             "resolutions": ["fail"], "segment_chunk_counts": [len(gate_seg0)]},
            msg_seg)
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": gate_seg0,
             "resolutions": None, "segment_chunk_counts": [len(gate_seg0)]},
            msg_seg)
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment", "chunks_done": 1, "segmented": legacy_seg0,
             "resolutions": ["clean"], "segment_chunk_counts": [len(legacy_seg0) + 1]},
            msg_seg)

        # diagnostic_segment_resume omitted (defaults to 0/0), partial (missing segmented_entries), trailing entry slice,
        # gate-path resolutions, mismatched segment_chunk_counts, and resolutions=None.
        assert_accepts(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 1, "segmented": legacy_seg0,
             "resolutions": ["fail"], "diagnostic_failures": [{"pass": "segment", "chunk": 1,
                                                               "source": legacy_records[0]["text"]}],
             "diagnostic_segment_resume": None})
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 2,
             "segmented": [{"type": "NARRATOR", "text": legacy_records[0]["text"]},
                           {"type": "NARRATOR", "text": "trailing"}],
             "resolutions": ["clean", "fail"],
             "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
             "diagnostic_segment_resume": {"chunks_done": 1}},
            msg_seg)
        assert_accepts(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 2,
             "segmented": gate_seg0 + [{"type": "NARRATOR", "text": "trailing"}],
             "resolutions": ["clean", "fail"], "segment_chunk_counts": [len(gate_seg0), 1],
             "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
             "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(gate_seg0)}})
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 2, "segmented": legacy_seg0,
             "resolutions": ["clean", "fail"], "segment_chunk_counts": [len(legacy_seg0) + 1, 0],
             "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
             "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(legacy_seg0)}},
            msg_seg)
        assert_refuses_exact(
            text, 12000, params, legacy_records,
            {"stage": "segment_incomplete", "chunks_done": 2, "segmented": gate_seg0,
             "resolutions": None,
             "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": legacy_records[1]["text"]}],
             "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(gate_seg0)}},
            msg_seg)

        # chunks < fresh_chunks (strict prefix) must still run validation and refuse mismatched rows (kills == -> <=).
        assert_refuses_exact(
            text, 12000, params, [{"text": context_records[0]["text"]}],
            {"stage": "segment", "chunks_done": 1, "segmented": [{"type": "NARRATOR", "text": "wrong"}],
             "resolutions": ["clean"]},
            msg_seg)

        # 3. NATIVE_AUTO_QUOTE_PLAN branch when chunk_size > 30000 and reasoning_effort is unset.
        auto_large = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="auto", auto_quote_roles=False)
        auto_large_legacy = tp.get_segment_chunk_records(text, 35000, auto_large, relocate_source_cuts=False)
        with patch_family(THREE_PASS_FAMILY, "_get_segment_chunk_plan", wraps=sylphiette_segment_cut_plan._get_segment_chunk_plan) as plan_spy:
            assert_refuses_exact(
                text, 35000, auto_large, [{"text": "short prefix"}],
                {"stage": "segment", "chunks_done": 1, "segmented": [{"type": "NARRATOR", "text": "wrong"}],
                 "resolutions": ["clean"]},
                msg_seg)
            self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, plan_spy.call_args.kwargs["relocate_source_cuts"])
        llm_large = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        with patch_family(THREE_PASS_FAMILY, "_get_segment_chunk_plan",
                          side_effect=AssertionError("llm >30k without reasoning has no fresh native plan")):
            assert_accepts(
                text, 35000, llm_large, auto_large_legacy,
                {"stage": "segment", "chunks_done": 1, "segmented": context_seg0, "resolutions": ["clean"]})

        # 4. Prefix matcher kwarg forwarding (auto_quote_roles, bracket_roles, model_system, segment_chunk_counts).
        ctrl_params = LLMGenParams(
            context_length=8192, max_tokens=8192, segmentation="auto", reasoning_effort="high",
            auto_quote_roles=True, bracket_roles={"square": "narrator"}, model_system=True)
        with patch_family(THREE_PASS_FAMILY, "is_completed_prefix_matching", wraps=tp.is_completed_prefix_matching) as match_spy:
            assert_accepts(
                text, 12000, ctrl_params, legacy_records,
                {"stage": "segment", "chunks_done": 1, "segmented": legacy_seg0,
                 "resolutions": ["clean"], "segment_chunk_counts": [len(legacy_seg0)]})
        kw = match_spy.call_args.kwargs
        self.assertIs(True, kw.get("auto_quote_roles"))
        self.assertEqual({"square": "narrator"}, kw.get("bracket_roles"))
        self.assertIs(True, kw.get("model_system"))
        self.assertEqual([len(legacy_seg0)], kw.get("segment_chunk_counts"))

        # 5. count_unspaced_scripts default and forwarding in helper, preflight, and run_three_pass.
        cjk = _synthetic_cjk_book(30)
        cjk_params = LLMGenParams(context_length=4500, max_tokens=8192, segmentation="llm")
        cjk_legacy = tp.get_segment_chunk_records(cjk, 12000, cjk_params, relocate_source_cuts=False,
                                                  count_unspaced_scripts=False)
        cjk_unspaced = tp.get_segment_chunk_records(cjk, 12000, cjk_params,
                                                    relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN,
                                                    count_unspaced_scripts=True)
        cjk_spaced = tp.get_segment_chunk_records(cjk, 12000, cjk_params,
                                                  relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN,
                                                  count_unspaced_scripts=False)
        self.assertEqual(len(cjk_legacy), len(cjk_spaced))
        self.assertGreater(len(cjk_unspaced), len(cjk_legacy))
        bad_cjk_cp = {"stage": "segment", "chunks_done": 1,
                      "segmented": [{"type": "NARRATOR", "text": cjk_unspaced[0]["text"]}],
                      "resolutions": ["clean"]}
        assert_refuses_exact(cjk, 12000, cjk_params, cjk_legacy, bad_cjk_cp, msg_seg)
        assert_accepts(cjk, 12000, cjk_params, cjk_legacy, bad_cjk_cp, count_unspaced_scripts=False)
        cjk_settings = script.get_script_sizing_settings(self._config())
        cjk_settings.update(chunk_size=12000, max_tokens=8192, relocate_source_cuts=False)
        with self.assertRaises(ValueError) as caught_cjk:
            tp.build_three_pass_request_preflight(cjk, cjk_settings, 4500, 1, interrupted_checkpoint=bad_cjk_cp)
        self.assertEqual(msg_seg, str(caught_cjk.exception))
        try:
            tp.build_three_pass_request_preflight(
                cjk, {**cjk_settings, "count_unspaced_scripts": False}, 4500, 1, interrupted_checkpoint=bad_cjk_cp)
        except ValueError as exc:
            self.fail(f"Preflight with count_unspaced_scripts=False should skip identical-layout check: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for count_flag, expect_refusal in ((True, True), (False, False)):
                out = root / f"cjk_{count_flag}.json"
                fp = tp.get_native_three_pass_fingerprint(
                    cjk, "fixture", 12000, replace(cjk_params, auto_quote_roles=False),
                    {"attribute_batch_size": tp.BATCH_SIZE, "attribute_context_chars": 0,
                     "attribute_target_chars": 0, "instruct_target_chars": 0, "instruct_context_chars": 0},
                    keep_scope="line")
                fp.update(tp.get_output_estimate_fields(count_flag, cjk))
                Path(tp.three_pass_checkpoint_path(str(out))).write_text(
                    json.dumps({**bad_cjk_cp, "fingerprint": fp, "named": [], "annotated": []}), encoding="utf-8")
                with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively",
                                  side_effect=lambda _c, _m, chunk, _p, **_k: [{"type": "NARRATOR", "text": chunk}]), \
                        patch_family(THREE_PASS_FAMILY, "instruct_batch",
                                     side_effect=lambda _c, _m, batch, *_a, **_k: [{**e, "instruct": "Ok."} for e in batch]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if expect_refusal:
                        with self.assertRaises(RuntimeError) as caught_run:
                            tp.run_three_pass(_answering_client(), "fixture", cjk, cjk_params, 12000,
                                              output_path=str(out), relocate_source_cuts=False,
                                              count_unspaced_scripts=True)
                        self.assertEqual(msg_seg, str(caught_run.exception))
                    else:
                        try:
                            tp.run_three_pass(_answering_client(), "fixture", cjk, cjk_params, 12000,
                                              output_path=str(out), relocate_source_cuts=False,
                                              count_unspaced_scripts=False)
                        except RuntimeError as exc:
                            self.fail(f"run_three_pass with count_unspaced_scripts=False should accept: {exc}")

            # 6. run_three_pass guard runs ONLY when run_spec_receipt is None and not plan.
            marked_out = root / "marked.json"
            marked_fp = tp.get_native_three_pass_fingerprint(
                text, "fixture", 12000, replace(params, auto_quote_roles=False),
                {"attribute_batch_size": tp.BATCH_SIZE, "attribute_context_chars": 0,
                 "attribute_target_chars": 0, "instruct_target_chars": 0, "instruct_context_chars": 0},
                keep_scope="line")
            marked_fp.update(tp.get_saved_plan_fields(tp.NATIVE_CONTEXT_CUT_PLAN, params=params))
            Path(tp.three_pass_checkpoint_path(str(marked_out))).write_text(
                json.dumps({"fingerprint": marked_fp, "stage": "segment", "chunks_done": 1,
                            "segmented": context_seg0, "named": [], "annotated": [], "resolutions": ["clean"]}),
                encoding="utf-8")
            with patch_family(THREE_PASS_FAMILY, "_verify_unmarked_checkpoint_layout",
                              side_effect=AssertionError("must not run on marked plan")), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively",
                                 side_effect=lambda _c, _m, chunk, _p, **_k: [{"type": "NARRATOR", "text": chunk}]), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch",
                                 side_effect=lambda _c, _m, batch, *_a, **_k: [{**e, "instruct": "Ok."} for e in batch]), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(_answering_client(), "fixture", text, params, 12000,
                                  output_path=str(marked_out), relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN)

            receipt_out = root / "receipt.json"
            receipt_fp = tp.get_native_three_pass_fingerprint(
                text, "fixture", 12000, replace(params, auto_quote_roles=False),
                {"attribute_batch_size": tp.BATCH_SIZE, "attribute_context_chars": 0,
                 "attribute_target_chars": 0, "instruct_target_chars": 0, "instruct_context_chars": 0},
                keep_scope="line")
            receipt_obj = {
                "run_id": "a" * 32,
                "fingerprint": receipt_fp,
                "prepared_text_sha256": receipt_fp["source_sha256"],
                "chunk_count": len(legacy_records),
                "spec": {"relocate_source_cuts": False,
                         "chunk_digests": tp.get_segment_chunk_digests(legacy_records)},
            }
            Path(tp.three_pass_checkpoint_path(str(receipt_out))).write_text(
                json.dumps({"fingerprint": receipt_fp, tp.CHECKPOINT_DIGEST: tp.get_checkpoint_spec_digest(receipt_obj),
                            "stage": "segment", "chunks_done": 1, "segmented": legacy_seg0,
                            "named": [], "annotated": [], "resolutions": ["clean"]}),
                encoding="utf-8")
            with patch_family(THREE_PASS_FAMILY, "_verify_unmarked_checkpoint_layout",
                              side_effect=AssertionError("must not run on receipt-bound plan")), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively",
                                 side_effect=lambda _c, _m, chunk, _p, **_k: [{"type": "NARRATOR", "text": chunk}]), \
                    patch_family(THREE_PASS_FAMILY, "instruct_batch",
                                 side_effect=lambda _c, _m, batch, *_a, **_k: [{**e, "instruct": "Ok."} for e in batch]), \
                    contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(_answering_client(), "fixture", text, params, 12000,
                                  output_path=str(receipt_out), run_spec_receipt=receipt_obj)
