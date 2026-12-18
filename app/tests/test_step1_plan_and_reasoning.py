"""Regression tests for Step 1 chunk-planner monotonicity (#3447) and
first-call / resumed reasoning allowance (#3438)."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import generate_script as gs
from generate_script import LLMGenParams
from llm_provider import SERVING_EFFORT_LEVELS
from lmstudio_settings import TokenBudgetError
import three_pass_generate as tp
import three_pass_run_spec as run_spec


def _synthetic_mixed_dialogue_book(speakers, unquoted_run, rounds):
    names = [f"Name{chr(65 + i % 26)}{chr(65 + (i // 26) % 26)}ox" for i in range(600)]
    rows = []
    k = 0
    for r in range(rounds):
        for _ in range(speakers):
            rows.append(f"\u201cThe bridge is closed tonight,\u201d said {names[k % len(names)]}.")
            k += 1
        for u in range(unquoted_run):
            rows.append(
                f"Round {r} line {u} follows the stone road past the quiet orchard and counts every "
                f"lantern hanging along the wooden bridge before dusk settles over the valley floor."
            )
    return "\n\n".join(rows)


def _synthetic_english_book(paragraphs=90):
    return "\n\n".join(
        f"Paragraph {i} follows the stone road past the quiet orchard and counts "
        f"every lantern hanging along the wooden bridge before dusk settles."
        for i in range(1, paragraphs + 1)
    )


def _synthetic_cjk_book(paragraphs=160):
    # Pure synthetic CJK text (Rule 27): ~45 chars per paragraph -> ~7,200+ chars.
    # Use a longer passage so chunk_size > 30000 triggers context/ceiling halving.
    return "\n\n".join(
        f"第{i}段沿着河岸慢慢向前走过木桥，看着水面上的灯影轻轻摇晃，风吹过安静的树林。"
        f"远处传来钟声，行人停下脚步听了一会儿，又继续沿着石阶往山上走去。"
        for i in range(1, paragraphs + 1)
    )


def _fake_segment_client(entries_for_chunk, reasoning_tokens=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        user_content = kwargs["messages"][-1]["content"]
        entries = entries_for_chunk(user_content, len(calls))
        if entries is None:
            raise RuntimeError("simulated stop after first chunk")
        details = (
            {"reasoning_tokens": reasoning_tokens}
            if reasoning_tokens is not None
            else {}
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(entries, ensure_ascii=False),
                        reasoning_content=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=50,
                completion_tokens=100 + (reasoning_tokens or 0),
                total_tokens=150 + (reasoning_tokens or 0),
                completion_tokens_details=SimpleNamespace(**details) if details else None,
            ),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


class Step1PlannerMonotonicityTest(unittest.TestCase):
    """#3447: a larger chunk-size setting must never produce more chunks."""

    def test_chunk_count_is_non_increasing_for_cjk_output_ceiling(self):
        # Synthetic CJK text (~10,000+ chars) with output ceiling 16,384 where
        # halving from 100,000 lands on 6,250 while halving from 40,000 lands on 10,000.
        book = _synthetic_cjk_book(paragraphs=700)  # ~49,000 CJK chars
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=131072,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        sizes = [35000, 40000, 50000, 60000, 80000, 100000, 150000]
        counts = []
        layouts = []
        for size in sizes:
            records = tp.get_segment_chunk_records(
                book, size, params, relocate_source_cuts=True
            )
            counts.append(len(records))
            layouts.append([r["text"] for r in records])
            for record in records:
                text = record["text"]
                ceiling = tp.resolve_completion_ceiling(
                    len(text.split()), params, source_text=text
                )
                self.assertLessEqual(ceiling, params.hard_max_tokens)
        for i in range(len(counts) - 1):
            self.assertGreaterEqual(
                counts[i],
                counts[i + 1],
                f"chunk count grew from {counts[i]} at {sizes[i]} to {counts[i + 1]} at {sizes[i + 1]}",
            )
        # All settings above the fitting ceiling converge to the exact same layout.
        self.assertEqual(layouts[1], layouts[5])  # 40,000 vs 100,000
        self.assertEqual(layouts[5], layouts[6])  # 100,000 vs 150,000

    def test_chunk_count_is_non_increasing_for_spaced_context_limit(self):
        book = _synthetic_english_book(paragraphs=450)  # ~60,000 chars
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=16000,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        sizes = [35000, 40000, 60000, 100000]
        counts = [
            len(tp.get_segment_chunk_records(book, size, params, relocate_source_cuts=True))
            for size in sizes
        ]
        for i in range(len(counts) - 1):
            self.assertGreaterEqual(
                counts[i],
                counts[i + 1],
                f"chunk count grew from {counts[i]} at {sizes[i]} to {counts[i + 1]} at {sizes[i + 1]}",
            )

    def test_saved_old_halving_plan_replays_unchanged_on_resume(self):
        book = _synthetic_cjk_book(paragraphs=700)
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=131072,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        old_records = tp.get_segment_chunk_records(
            book, 60000, params, relocate_source_cuts=tp.TAIL_RANK_CUT_PLAN
        )
        new_records = tp.get_segment_chunk_records(
            book, 60000, params, relocate_source_cuts=True
        )
        self.assertGreater(
            len(old_records),
            len(new_records),
            "fixture must separate the old halving layout from the new binary-search layout",
        )
        # Resume a receipt sealed under the old TAIL_RANK_CUT_PLAN: must keep
        # the old chunk count and digests without mismatch.
        old_resolved = run_spec.canonical_spec(
            prepared_text=book,
            model_name="fixture-model",
            chunk_size=60000,
            params=params,
            options={},
            settings={"chunk_size": 60000, "segmentation": "llm"},
            relocate_source_cuts=tp.TAIL_RANK_CUT_PLAN,
        )
        self.assertEqual(len(old_records), old_resolved["spec"]["chunk_count"])
        self.assertEqual(
            tp.TAIL_RANK_CUT_PLAN,
            old_resolved["spec"]["relocate_source_cuts"],
        )
        # Resume a checkpoint sealed under TAIL_RANK_CUT_PLAN via get_output_source_cut_plan.
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "book.json")
            fp = tp.get_native_three_pass_fingerprint(
                book, "fixture-model", 60000, params,
                {"attribute_batch_size": 25, "attribute_context_chars": 0,
                 "attribute_target_chars": 0, "instruct_target_chars": 0,
                 "instruct_context_chars": 0},
                keep_scope="line",
            )
            fp.update(tp.get_saved_plan_fields(tp.TAIL_RANK_CUT_PLAN, params=params))
            fp.update(tp.get_output_estimate_fields(True, book))
            tp._save_three_pass_checkpoint(
                out_path, fp, "segment",
                [{"type": "NARRATOR", "text": old_records[0]["text"]}],
                1, [], [], resolutions=["llm"],
                segment_chunk_counts=[1],
            )
            plan, saved, _ = tp.get_output_source_cut_plan(out_path, book, True)
            self.assertEqual(tp.TAIL_RANK_CUT_PLAN, plan)
            self.assertIsNotNone(saved)
            replayed = tp.get_segment_chunk_records(
                book, 60000, params, relocate_source_cuts=plan
            )
            self.assertEqual(
                [r["text"] for r in old_records],
                [r["text"] for r in replayed],
            )

    def test_auto_mode_uses_binary_auto_plan_and_resumes_cleanly(self):
        book = _synthetic_cjk_book(paragraphs=700)
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=131072,
            segmentation="auto",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        self.assertEqual(
            tp.BINARY_TAIL_AUTO_CUT_PLAN,
            tp.get_context_cut_plan(True, 60000, params),
        )
        self.assertTrue(tp.get_auto_quote_policy(tp.BINARY_TAIL_AUTO_CUT_PLAN))
        old_records = tp.get_segment_chunk_records(
            book, 60000, params, relocate_source_cuts=tp.TAIL_AUTO_CUT_PLAN
        )
        new_records = tp.get_segment_chunk_records(
            book, 60000, params, relocate_source_cuts=True
        )
        self.assertGreaterEqual(len(old_records), len(new_records))
        spec_resolved = run_spec.canonical_spec(
            prepared_text=book,
            model_name="fixture-model",
            chunk_size=60000,
            params=params,
            options={},
            settings={"chunk_size": 60000, "segmentation": "auto"},
            relocate_source_cuts=True,
        )
        self.assertEqual(
            tp.BINARY_TAIL_AUTO_CUT_PLAN,
            spec_resolved["spec"]["relocate_source_cuts"],
        )
        self.assertEqual(len(new_records), spec_resolved["spec"]["chunk_count"])

    def test_batch_sizing_and_worker_plan_identical_chunks(self):
        book = _synthetic_cjk_book(paragraphs=700)
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=131072,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        settings = {
            "chunk_size": 100000,
            "segmentation": "llm",
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        sizing_chunks, _, _, _ = tp._get_three_pass_quote_plan(book, settings, params)
        worker_records = tp.get_segment_chunk_records(
            book, 100000, params, relocate_source_cuts=True
        )
        spec_resolved = run_spec.canonical_spec(
            prepared_text=book,
            model_name="fixture-model",
            chunk_size=100000,
            params=params,
            options={},
            settings=settings,
            relocate_source_cuts=True,
        )
        self.assertEqual([r["text"] for r in worker_records], sizing_chunks)
        self.assertEqual(len(worker_records), spec_resolved["spec"]["chunk_count"])
        self.assertEqual(
            tp.get_segment_chunk_digests(worker_records),
            spec_resolved["spec"]["chunk_digests"],
        )

    def test_binary_search_raises_when_minimum_size_does_not_fit(self):
        book = _synthetic_english_book(paragraphs=20)
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=400,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        with self.assertRaises(TokenBudgetError):
            tp.get_segment_chunk_records(book, 50000, params, relocate_source_cuts=True)

    def test_unquoted_binary_search_layout_still_fits_pass2_preflight(self):
        # Unquoted prose at tight context (4,096) must not pack Pass 1 chunks so
        # tightly that Pass 2 preflight refuses a single unresolved chunk plus
        # its neighbor contexts and estimated roster.
        book = _synthetic_english_book(paragraphs=220)
        settings = {
            "chunk_size": 40000,
            "segmentation": "auto",
            "max_tokens": 10000,
            "segment_output_ratio": 3.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        counts = []
        for size in (40000, 50000, 100000):
            report = tp.build_three_pass_request_preflight(
                book, {**settings, "chunk_size": size}, 4096, 1
            )
            counts.append(report["segmentation"]["chunks"])
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[1], counts[2])

    def test_auto_mode_mixed_text_is_non_increasing_and_uses_preflight_entries(self):
        # M1 + T2: in Auto mode, quote-presegmented chunks do not reach Pass 2
        # whole. Chunk count must be non-increasing from 30,001 to 100,000 and
        # must not explode into unnecessary Step 1 calls.
        book = _synthetic_mixed_dialogue_book(10, 60, 20)
        base_settings = {
            "segmentation": "auto",
            "max_tokens": 3072,
            "segment_output_ratio": 3.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        sizes = (30001, 40000, 60000, 100000)
        counts = []
        llm_calls = []
        for size in sizes:
            report = tp.build_three_pass_request_preflight(
                book, {**base_settings, "chunk_size": size}, 6144, 1
            )
            counts.append(report["segmentation"]["chunks"])
            llm_calls.append(report["segmentation"]["llm_chunks"])
        for i in range(len(counts) - 1):
            self.assertGreaterEqual(
                counts[i],
                counts[i + 1],
                f"Auto chunk count grew from {counts[i]} at {sizes[i]} to {counts[i + 1]} at {sizes[i + 1]}",
            )
        # Main jumped to 42 chunks at 40,000; round-1 head jumped to 47 chunks
        # and 24 Step 1 calls at 100,000. Both must stay low.
        self.assertLessEqual(counts[1], 7)
        self.assertLessEqual(counts[-1], 4)
        self.assertLessEqual(llm_calls[-1], 1)

    def test_tight_context_many_named_speakers_admitted_like_main(self):
        # M2: shared Pass 2 check uses the real seeded roster from deterministic
        # names, so tight-context runs with many named speakers are admitted
        # wherever main admits them, and chunk count stays non-increasing.
        book = _synthetic_mixed_dialogue_book(300, 25, 6)
        base_settings = {
            "segmentation": "llm",
            "max_tokens": 2048,
            "segment_output_ratio": 3.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        sizes = (30001, 60000, 100000)
        counts = []
        for size in sizes:
            report = tp.build_three_pass_request_preflight(
                book, {**base_settings, "chunk_size": size}, 4096, 1
            )
            counts.append(report["segmentation"]["chunks"])
        for i in range(len(counts) - 1):
            self.assertGreaterEqual(counts[i], counts[i + 1])

    def test_pass2_seeded_roster_bounds_chunks_even_when_rescue_fits(self):
        # M1 + M2: when many distinct named speakers bloat the seeded Pass 2
        # roster, Pass 1 + rescue alone would over-pack unquoted chunks and get
        # refused by Pass 2 preflight. The shared Pass 2 helper (with seeded
        # roster) must bound the layout so preflight admits it.
        names = [
            f"Lady{chr(65 + i % 26)}{chr(97 + (i // 26) % 26)}thorn"
            for i in range(600)
        ]
        dialogue = "\n\n".join(
            f"{name} paused while {name} listened. \u201cWatch the lantern,\u201d said {name}."
            for name in names
        )
        unquoted = "\n\n".join(
            f"Paragraph {i} walks along the quiet river road past the stone bridge "
            f"and counts every wooden post before night settles over the valley."
            for i in range(90)
        )
        book = dialogue + "\n\n" + unquoted
        settings = {
            "chunk_size": 50000,
            "segmentation": "llm",
            "max_tokens": 2560,
            "segment_output_ratio": 3.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": False,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        report = tp.build_three_pass_request_preflight(book, settings, 4600, 1)
        self.assertGreater(report["segmentation"]["chunks"], 1)
        # Verify the shared Pass 2 helper accounts for the seeded roster: an
        # entry that fits without a roster fails once the cast roster is
        # seeded through get_seeded_attribution_roster.
        tight_params = LLMGenParams(
            max_tokens=2048,
            hard_max_tokens=2048,
            context_length=4600,
            segmentation="llm",
        )
        big_cast = {"names": names}
        big_entries = [{"type": "SPOKEN", "text": "x " * 3000}]
        self.assertTrue(tp.does_attribute_layout_fit("", big_entries, tight_params))
        self.assertFalse(tp.does_attribute_layout_fit("", big_entries, tight_params, cast=big_cast))
        # In Auto mode, a long narration stretch next to an unattributed quote
        # is quote-presegmented (so Pass 1 and rescue accept it whole), while
        # Pass 2 carries the whole narration entry as previous_context. The
        # shared Pass 2 check must bound the chunk so preflight admits it.
        auto_book = (
            _synthetic_english_book(paragraphs=160)
            + "\n\n\u201cWho is at the gate?\u201d\n\n"
            + _synthetic_english_book(paragraphs=160)
        )
        auto_report = tp.build_three_pass_request_preflight(
            auto_book,
            {**settings, "segmentation": "auto", "max_tokens": 3072,
             "unquoted_must_be_narrator": True},
            6144,
            1,
        )
        self.assertGreater(auto_report["segmentation"]["chunks"], 1)

    def test_binary_plan_falls_back_when_rescue_window_cannot_fit_even_at_min_size(self):
        # M2 fallback: if context is so tight that even 500-char chunks cannot
        # fit a 2,000-char rescue window, head still admits any layout main admits.
        book = _synthetic_english_book(paragraphs=90)
        params = LLMGenParams(
            max_tokens=2048,
            hard_max_tokens=2048,
            context_length=2500,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        old_records = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=tp.TAIL_RANK_CUT_PLAN
        )
        new_records = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=True
        )
        self.assertTrue(old_records)
        self.assertTrue(new_records)

    def test_binary_plan_preserves_smallest_context_rescue_retry(self):
        # M3 (Rule 9): every unresolved chunk under a binary plan must keep at
        # least the smallest context-rescue window (2,000 chars each side).
        book = _synthetic_mixed_dialogue_book(20, 4, 20)
        settings = {
            "chunk_size": 75000,
            "segmentation": "llm",
            "max_tokens": 4096,
            "segment_output_ratio": 3.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        report = tp.build_three_pass_request_preflight(book, settings, 8192, 1)
        llm_chunks = report["segmentation"]["llm_chunks"]
        rescue_reqs = [r for r in report["requests"] if r["stage"] == "segment_context_rescue"]
        self.assertGreaterEqual(len(rescue_reqs), llm_chunks)
        self.assertTrue(report["predicted_fits"])
        self.assertLessEqual(report["worst_predicted_tokens"], 8192)

    def test_auto_mode_dialogue_prose_converges_without_chunk_growth(self):
        # L1: public-domain-shaped dialogue + narration prose at 16k Auto must
        # not gain a chunk when chunk_size grows from 35,000 to 100,000.
        book = _synthetic_mixed_dialogue_book(15, 20, 25)
        params = LLMGenParams(
            max_tokens=8192,
            hard_max_tokens=tp.resolve_hard_max_tokens(8192),
            context_length=16000,
            segment_output_ratio=3.0,
            segmentation="auto",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        r35 = tp.get_segment_chunk_records(book, 35000, params, relocate_source_cuts=True)
        r100 = tp.get_segment_chunk_records(book, 100000, params, relocate_source_cuts=True)
        self.assertGreaterEqual(len(r35), len(r100))


class Step1ReasoningAllowanceTest(unittest.TestCase):
    """#3438: seed first Step 1 call and persist learned allowance in checkpoint."""

    CHUNK = _synthetic_english_book(paragraphs=6)

    def _run_first_call_allowance(self, params):
        seen = []

        def fake_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                      label, max_retries, near_miss_sink, validate=None,
                      attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
            seen.append(call_params.reasoning_allowance)
            if attempt_observer:
                attempt_observer({"finish_reason": "stop", "reasoning_tokens": None, "failure_codes": []})
            return [{"type": "NARRATOR", "text": chunk}]

        with patch.object(tp, "_call_segment", side_effect=fake_call), \
             patch.object(tp, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
             patch.object(tp, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
             contextlib.redirect_stdout(io.StringIO()):
            tp.run_three_pass(None, "fixture-model", self.CHUNK, params, chunk_size=6000)
        return seen

    def test_first_step1_call_seeded_when_reasoning_effort_enabled(self):
        enabled_levels = tuple(
            level for level in SERVING_EFFORT_LEVELS if level not in ("none", "off")
        )
        self.assertIn("minimal", enabled_levels)
        self.assertIn("max", enabled_levels)
        for effort in enabled_levels:
            with self.subTest(effort=effort):
                params = LLMGenParams(
                    max_tokens=4096,
                    hard_max_tokens=4096,
                    temperature=0,
                    segmentation="llm",
                    reasoning_effort=effort,
                )
                seen = self._run_first_call_allowance(params)
                self.assertTrue(seen)
                self.assertEqual(tp.REASONING_ALLOWANCE_FLOOR, seen[0])
                # Rule 17: caller's params must not be mutated.
                self.assertEqual(0, params.reasoning_allowance)

        # Also works when reasoning_effort (including minimal/max) is carried via provider_extra_body.
        for effort in ("minimal", "medium", "max"):
            with self.subTest(extra_body_effort=effort):
                params = LLMGenParams(
                    max_tokens=4096,
                    hard_max_tokens=4096,
                    temperature=0,
                    segmentation="llm",
                    provider_extra_body={"reasoning_effort": effort},
                )
                seen = self._run_first_call_allowance(params)
                self.assertTrue(seen)
                self.assertEqual(tp.REASONING_ALLOWANCE_FLOOR, seen[0])

    def test_non_reasoning_model_gets_exact_main_budget(self):
        for effort in (None, "none", "off"):
            with self.subTest(effort=effort), tempfile.TemporaryDirectory() as tmp:
                out_path = str(Path(tmp) / "script.json")
                params = LLMGenParams(
                    max_tokens=4096,
                    hard_max_tokens=4096,
                    temperature=0,
                    segmentation="llm",
                    reasoning_effort=effort,
                )
                seen = []

                def fake_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                              label, max_retries, near_miss_sink, validate=None,
                              attempt_observer=None, retry_decider=None, quote_analysis=None,
                              piece_start=0, _seen=seen):
                    _seen.append(call_params.reasoning_allowance)
                    if attempt_observer:
                        attempt_observer({"finish_reason": "stop", "reasoning_tokens": 0, "failure_codes": []})
                    return [{"type": "NARRATOR", "text": chunk}]

                with patch.object(tp, "_call_segment", side_effect=fake_call), \
                     patch.object(tp, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
                     patch.object(tp, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
                     contextlib.redirect_stdout(io.StringIO()):
                    tp.run_three_pass(
                        None, "fixture-model", self.CHUNK, params,
                        chunk_size=6000, output_path=out_path,
                    )
                self.assertEqual([0], seen)
                ckpt = json.loads(Path(tp.three_pass_checkpoint_path(out_path)).read_text(encoding="utf-8"))
                self.assertNotIn("reasoning_allowance", ckpt)

    def test_checkpoint_saves_and_restores_learned_reasoning_allowance_on_resume(self):
        # Two chunks (~1,200 chars each with chunk_size=1200).
        book = _synthetic_english_book(paragraphs=16)
        params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=4096,
            temperature=0,
            segmentation="llm",
            reasoning_effort=None,  # e.g. local reasoning server that thinks by default
        )
        records = tp.get_segment_chunk_records(book, 1200, params)
        self.assertGreaterEqual(len(records), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "script.json")
            run1_seen = []

            def run1_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
                run1_seen.append(call_params.reasoning_allowance)
                if len(run1_seen) == 1:
                    if attempt_observer:
                        attempt_observer({"finish_reason": "stop", "reasoning_tokens": 1800, "failure_codes": []})
                    return [{"type": "NARRATOR", "text": chunk}]
                raise RuntimeError("stop after chunk 1")

            with patch.object(tp, "_call_segment", side_effect=run1_call), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    tp.run_three_pass(
                        None, "fixture-model", book, params,
                        chunk_size=1200, output_path=out_path,
                    )
            self.assertEqual([0, 1800], run1_seen)
            from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
            ckpt, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(out_path))
            self.assertEqual(1800, ckpt.get("reasoning_allowance"))
            tp.validate_three_pass_checkpoint(ckpt)

            # Resume: first Step 1 call (chunk 2) must immediately receive 1800.
            run2_seen = []

            def run2_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
                run2_seen.append(call_params.reasoning_allowance)
                if attempt_observer:
                    attempt_observer({"finish_reason": "stop", "reasoning_tokens": 900, "failure_codes": []})
                return [{"type": "NARRATOR", "text": chunk}]

            with patch.object(tp, "_call_segment", side_effect=run2_call), \
                 patch.object(tp, "attribute_batch", side_effect=lambda c, m, b, *a, **kw: [
                     {"speaker": "NARRATOR", "text": e["text"]} for e in b]), \
                 patch.object(tp, "instruct_batch", side_effect=lambda c, m, b, *a, **kw: [
                     {"speaker": e["speaker"], "text": e["text"], "instruct": "Calm."} for e in b]), \
                 contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(
                    None, "fixture-model", book, params,
                    chunk_size=1200, output_path=out_path,
                )
            self.assertTrue(run2_seen)
            self.assertEqual(1800, run2_seen[0])
            # Caller's params remained untouched.
            self.assertEqual(0, params.reasoning_allowance)

    def test_seeding_leaves_context_fit_and_output_ceiling_unchanged(self):
        book = _synthetic_english_book(paragraphs=20)
        base = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=4096,
            context_length=16384,
            segmentation="llm",
        )
        with_effort = replace(base, reasoning_effort="high")
        self.assertEqual(
            tp.get_segment_chunk_records(book, 50000, base, relocate_source_cuts=True),
            tp.get_segment_chunk_records(book, 50000, with_effort, relocate_source_cuts=True),
        )
        # First call still obeys request_output_ceiling cap even when seeded.
        capped = replace(with_effort, max_tokens=1200, hard_max_tokens=1200)
        client, calls = _fake_segment_client(
            lambda _u, _n: [{"type": "NARRATOR", "text": self.CHUNK}]
        )
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(gs, "get_response_log_path", side_effect=lambda name: str(Path(tmp) / name)), \
             patch.object(tp, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
             patch.object(tp, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
             contextlib.redirect_stdout(io.StringIO()):
            tp.run_three_pass(client, "fixture-model", self.CHUNK, capped, chunk_size=6000)
        self.assertEqual(1, len(calls))
        self.assertLessEqual(calls[0]["max_tokens"], 1200)

    def test_validate_checkpoint_rejects_invalid_reasoning_allowance(self):
        base_ckpt = {
            "stage": "segment",
            "chunks_done": 1,
            "segmented": [{"type": "NARRATOR", "text": "Hello."}],
            "named": [],
            "annotated": [],
            "resolutions": ["llm"],
        }
        tp.validate_three_pass_checkpoint({**base_ckpt, "reasoning_allowance": 1024})
        for bad in (True, -1, "1024", 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tp.validate_three_pass_checkpoint({**base_ckpt, "reasoning_allowance": bad})

    def test_resume_without_new_reasoning_preserves_saved_allowance_in_checkpoint(self):
        # L4 (S7): resuming a checkpoint with saved reasoning_allowance must
        # re-observe it so a resumed run that sees no new reasoning (or a lower
        # value) still persists the saved allowance in its next checkpoint.
        book = _synthetic_english_book(paragraphs=24)
        params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=4096,
            temperature=0,
            segmentation="llm",
            reasoning_effort=None,
        )
        records = tp.get_segment_chunk_records(book, 1200, params)
        self.assertGreaterEqual(len(records), 3)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "script.json")

            def run1_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
                if attempt_observer:
                    attempt_observer({"finish_reason": "stop", "reasoning_tokens": 1800, "failure_codes": []})
                if chunk == records[0]["text"]:
                    return [{"type": "NARRATOR", "text": chunk}]
                raise RuntimeError("stop after chunk 1")

            with patch.object(tp, "_call_segment", side_effect=run1_call), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    tp.run_three_pass(
                        None, "fixture-model", book, params,
                        chunk_size=1200, output_path=out_path,
                    )

            # Resume: chunk 2 reports no reasoning_tokens, then chunk 3 stops.
            # Saved checkpoint must STILL carry reasoning_allowance=1800.
            def run2_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
                if attempt_observer:
                    attempt_observer({"finish_reason": "stop", "reasoning_tokens": None, "failure_codes": []})
                if chunk == records[1]["text"]:
                    return [{"type": "NARRATOR", "text": chunk}]
                raise RuntimeError("stop after chunk 2")

            with patch.object(tp, "_call_segment", side_effect=run2_call), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    tp.run_three_pass(
                        None, "fixture-model", book, params,
                        chunk_size=1200, output_path=out_path,
                    )
            from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
            ckpt, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(out_path))
            self.assertEqual(1800, ckpt.get("reasoning_allowance"))

    def test_seeded_effort_without_observations_omits_checkpoint_allowance(self):
        # L4 (S8): a reasoning_effort="high" run whose server reports no
        # reasoning_tokens must NOT write reasoning_allowance into checkpoint.
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "script.json")
            params = LLMGenParams(
                max_tokens=4096,
                hard_max_tokens=4096,
                temperature=0,
                segmentation="llm",
                reasoning_effort="high",
            )
            seen = []

            def fake_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
                seen.append(call_params.reasoning_allowance)
                if attempt_observer:
                    attempt_observer({"finish_reason": "stop", "reasoning_tokens": None, "failure_codes": []})
                return [{"type": "NARRATOR", "text": chunk}]

            with patch.object(tp, "_call_segment", side_effect=fake_call), \
                 patch.object(tp, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
                 patch.object(tp, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
                 contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(
                    None, "fixture-model", self.CHUNK, params,
                    chunk_size=6000, output_path=out_path,
                )
            self.assertEqual([tp.REASONING_ALLOWANCE_FLOOR], seen)
            ckpt = json.loads(Path(tp.three_pass_checkpoint_path(out_path)).read_text(encoding="utf-8"))
            self.assertNotIn("reasoning_allowance", ckpt)

    def test_reasoning_effort_normalization_whitespace_and_case(self):
        # L4 (S9): mixed-case / whitespace effort values in provider_extra_body
        # or reasoning_effort are normalized before matching SERVING_EFFORT_LEVELS.
        for params in (
            LLMGenParams(segmentation="llm", provider_extra_body={"reasoning_effort": " High "}),
            LLMGenParams(segmentation="llm", reasoning_effort=" MAX "),
        ):
            self.assertEqual(
                tp.REASONING_ALLOWANCE_FLOOR,
                tp.get_initial_reasoning_allowance(params),
            )

    def test_typed_reasoning_effort_overrides_provider_extra_body(self):
        # L4 (S11): typed params.reasoning_effort takes precedence over
        # provider_extra_body["reasoning_effort"], matching build_extra_body.
        disabled_over_enabled = LLMGenParams(
            segmentation="llm",
            reasoning_effort="none",
            provider_extra_body={"reasoning_effort": "high"},
        )
        self.assertEqual(0, tp.get_initial_reasoning_allowance(disabled_over_enabled))
        enabled_over_disabled = LLMGenParams(
            segmentation="llm",
            reasoning_effort="high",
            provider_extra_body={"reasoning_effort": "none"},
        )
        self.assertEqual(
            tp.REASONING_ALLOWANCE_FLOOR,
            tp.get_initial_reasoning_allowance(enabled_over_disabled),
        )


if __name__ == "__main__":
    unittest.main()
