"""Regression tests for Step 1 chunk-planner monotonicity (#3447) and
first-call / resumed reasoning allowance (#3438)."""
import contextlib
from dataclasses import replace
import io
import json
import math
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
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_cut_plan
import sylphiette_segment_step
import sylphiette_three_pass_preflight
import badigadi_artifacts
import badigadi_llm
import generate_script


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
            tp.CONTEXT_BINARY_AUTO_CUT_PLAN,
            tp.get_context_cut_plan(True, 60000, params),
        )
        self.assertTrue(tp.get_auto_quote_policy(tp.CONTEXT_BINARY_AUTO_CUT_PLAN))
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
            tp.CONTEXT_BINARY_AUTO_CUT_PLAN,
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
        sizing_chunks, _, _, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(book, settings, params)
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
        self.assertGreaterEqual(counts[0], counts[1])
        self.assertGreaterEqual(counts[1], counts[2])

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

    def test_binary_plan_never_exceeds_main_chunks_or_step1_calls(self):
        # M-A: binary planning must never produce more chunks or Step 1 calls
        # than main's halving layout for the same setting and context.
        en_quoted = "\n\n".join(
            (
                f"\u201cWe should cross the bridge before the lamps go out,\u201d said Mara, "
                f"glancing at lantern {i}. \u201cThe river rises fast after dusk.\u201d"
                if i % 3 == 0
                else f"Paragraph {i} follows the stone road past the quiet orchard and counts every "
                f"lantern hanging along the wooden bridge before dusk settles over the valley."
            )
            for i in range(450)
        )
        for ctx, mx in ((4096, 2048), (8192, 4096)):
            for seg in ("llm", "auto"):
                for size in (40000, 75000):
                    with self.subTest(ctx=ctx, seg=seg, size=size):
                        base_settings = {
                            "chunk_size": size,
                            "segmentation": seg,
                            "max_tokens": mx,
                            "segment_output_ratio": 3.0,
                            "pass1_format": "ordinary",
                            "quoted_must_be_spoken": True,
                            "unquoted_must_be_narrator": True,
                            "attribute_batch_size": 25,
                            "attribute_context_chars": 0,
                            "attribute_target_chars": 0,
                            "instruct_target_chars": 0,
                            "instruct_context_chars": 0,
                            "count_unspaced_scripts": True,
                        }
                        main_plan = (
                            tp.TAIL_AUTO_CUT_PLAN if seg == "auto" else tp.TAIL_RANK_CUT_PLAN
                        )
                        main_report = tp.build_three_pass_request_preflight(
                            en_quoted,
                            {**base_settings, "relocate_source_cuts": main_plan},
                            ctx,
                            1,
                        )
                        head_report = tp.build_three_pass_request_preflight(
                            en_quoted,
                            {**base_settings, "relocate_source_cuts": True},
                            ctx,
                            1,
                        )
                        self.assertLessEqual(
                            head_report["segmentation"]["chunks"],
                            main_report["segmentation"]["chunks"],
                        )
                        self.assertLessEqual(
                            head_report["segmentation"]["llm_chunks"],
                            main_report["segmentation"]["llm_chunks"],
                        )

    def test_binary_plan_uses_configured_context_rescue_windows(self):
        # L-A (Rule 15): the planner uses get_context_rescue_windows(context_windows)
        # rather than hardcoding the default 2,000-char window.
        book = _synthetic_mixed_dialogue_book(40, 20, 10)
        settings = {
            "chunk_size": 40000,
            "segmentation": "llm",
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
        main_report = tp.build_three_pass_request_preflight(
            book,
            {**settings, "relocate_source_cuts": tp.TAIL_RANK_CUT_PLAN},
            6144,
            1,
            context_windows=[8000],
        )
        head_report = tp.build_three_pass_request_preflight(
            book, settings, 6144, 1, context_windows=[8000]
        )
        self.assertLessEqual(
            head_report["segmentation"]["chunks"],
            main_report["segmentation"]["chunks"],
        )
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=6144,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        worker_records = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=True, context_windows=[8000]
        )
        spec_resolved = run_spec.canonical_spec(
            prepared_text=book,
            model_name="fixture-model",
            chunk_size=40000,
            params=params,
            options={},
            settings=settings,
            context_rescue={"context_rescue_windows": [8000]},
            relocate_source_cuts=True,
        )
        self.assertEqual(len(worker_records), head_report["segmentation"]["chunks"])
        self.assertEqual(len(worker_records), spec_resolved["spec"]["chunk_count"])
        # Confirm get_context_rescue_windows is actually consulted with the configured windows.
        seen_windows = []
        orig_get_windows = tp.get_context_rescue_windows

        def spy_windows(w=None):
            seen_windows.append(w)
            return orig_get_windows(w)

        with patch_family(THREE_PASS_FAMILY, "get_context_rescue_windows", side_effect=spy_windows):
            tp.get_segment_chunk_records(
                book, 40000, params, relocate_source_cuts=True, context_windows=[8000]
            )
        self.assertIn([8000], seen_windows)

    def test_binary_plan_never_turns_predicted_fits_false_where_main_fits(self):
        # L-B: sweep-shaped check across English quoted, English plain, and
        # Japanese quoted texts: head must never turn predicted_fits False
        # where main's halving layout has predicted_fits True.
        en_quoted = "\n\n".join(
            (
                f"\u201cWe should cross the bridge before the lamps go out,\u201d said Mara, "
                f"glancing at lantern {i}. \u201cThe river rises fast after dusk.\u201d"
                if i % 3 == 0
                else f"Paragraph {i} follows the stone road past the quiet orchard and counts every "
                f"lantern hanging along the wooden bridge before dusk settles over the valley."
            )
            for i in range(360)
        )
        en_plain = "\n\n".join(
            f"Paragraph {i} follows the stone road past the quiet orchard and counts every lantern "
            f"hanging along the wooden bridge before dusk settles."
            + (" The wind turned cold." * (i % 7))
            for i in range(320)
        )
        ja_quoted = "\n\n".join(
            (
                f"「暗くなる前に橋を渡ろう」と{i}番目の旅人が言った。"
                if i % 3 == 0
                else f"第{i}の段落では、石の道を歩きながら静かな果樹園を過ぎ、橋の灯りを数えていく。"
            )
            for i in range(600)
        )
        cases = (
            ("en_plain", en_plain, 8192, 4096, "llm", 40000),
            ("en_quoted", en_quoted, 8192, 4096, "llm", 75000),
            ("en_quoted", en_quoted, 4096, 2048, "llm", 40000),
            ("ja_quoted", ja_quoted, 16000, 8192, "llm", 40000),
            ("en_quoted", en_quoted, 16000, 8192, "auto", 75000),
        )
        for name, text, ctx, mx, seg, size in cases:
            with self.subTest(name=name, ctx=ctx, seg=seg, size=size):
                base_settings = {
                    "chunk_size": size,
                    "segmentation": seg,
                    "max_tokens": mx,
                    "segment_output_ratio": 3.0,
                    "pass1_format": "ordinary",
                    "quoted_must_be_spoken": True,
                    "unquoted_must_be_narrator": True,
                    "attribute_batch_size": 25,
                    "attribute_context_chars": 0,
                    "attribute_target_chars": 0,
                    "instruct_target_chars": 0,
                    "instruct_context_chars": 0,
                    "count_unspaced_scripts": True,
                }
                main_plan = (
                    tp.TAIL_AUTO_CUT_PLAN if seg == "auto" else tp.TAIL_RANK_CUT_PLAN
                )
                main_rep = tp.build_three_pass_request_preflight(
                    text, {**base_settings, "relocate_source_cuts": main_plan}, ctx, 1
                )
                head_rep = tp.build_three_pass_request_preflight(
                    text, {**base_settings, "relocate_source_cuts": True}, ctx, 1
                )
                if main_rep["predicted_fits"]:
                    self.assertTrue(
                        head_rep["predicted_fits"],
                        f"{name} {ctx}/{seg}/{size}: main predicted_fits=True ({main_rep['worst_predicted_tokens']}), "
                        f"head predicted_fits=False ({head_rep['worst_predicted_tokens']})",
                    )
                self.assertLessEqual(
                    head_rep["segmentation"]["chunks"],
                    main_rep["segmentation"]["chunks"],
                )
                self.assertLessEqual(
                    head_rep["segmentation"]["llm_chunks"],
                    main_rep["segmentation"]["llm_chunks"],
                )

    def test_binary_refinement_prefers_fewest_chunks_over_largest_target(self):
        # L-C (kills H1): if a larger fitting mid produces more chunks than the
        # smaller fitting best_size (e.g. from a relocated seam), binary
        # refinement must keep the layout with fewer chunks.
        book = _synthetic_cjk_book(paragraphs=700)
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=16384,
            context_length=131072,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        orig_split = tp.split_into_chunk_records
        baseline_at_12000 = orig_split(
            book, max_size=12000, relocate_source_cuts=True, allow_split=True, verify_relocated_seams=True
        )
        # At chunk_size=60000, main halves 60000 -> 30000 -> 15000 -> 7500 (7 chunks),
        # while mid=12000 fits in 5 chunks. If a larger fitting mid (>12000) yields
        # 6 chunks (more than 5, still <= main's 7), refinement must keep 5.
        main_at_60000 = tp.get_segment_chunk_records(
            book, 60000, params, relocate_source_cuts=tp.TAIL_RANK_CUT_PLAN
        )
        self.assertGreater(len(main_at_60000), len(baseline_at_12000) + 1)
        extra_triggered = []

        def inflated_mid_split(text, *args, max_size=None, **kwargs):
            recs = orig_split(text, *args, max_size=max_size, **kwargs)
            if max_size is not None and 12000 < max_size < 16000:
                extra_triggered.append(max_size)
                # Return 6 chunks (> 5 at 12000, < 7 on main) that all fit Pass 1.
                first = baseline_at_12000[0]["text"]
                half = len(first) // 2
                return [
                    {**baseline_at_12000[0], "text": first[:half]},
                    {**baseline_at_12000[0], "text": first[half:]},
                    *baseline_at_12000[1:],
                ]
            return recs

        with patch_family(THREE_PASS_FAMILY, "split_into_chunk_records", side_effect=inflated_mid_split):
            chosen = tp.get_segment_chunk_records(
                book, 60000, params, relocate_source_cuts=True
            )
        self.assertTrue(extra_triggered, "fixture must exercise mid > 12000 refinement")
        self.assertEqual(len(chosen), len(baseline_at_12000))

    def test_binary_fallback_prefers_pass2_admitted_layout(self):
        # L-C (kills H3): when no binary layout passes rescue-preflight down to
        # 500 AND main's largest Pass-1 halved layout fails Pass 2, the fallback
        # must prefer the smaller halved layout that Pass 2 admits.
        names = [
            f"Lady{chr(65 + i % 26)}{chr(97 + (i // 26) % 26)}thorn"
            for i in range(550)
        ]
        dialogue = "\n\n".join(
            f"{n} paused while {n} listened. \u201cWatch the lantern,\u201d said {n}."
            for n in names
        )
        unquoted = "\n\n".join(
            f"Paragraph {i} walks along the quiet river road past the stone bridge "
            f"and counts every wooden post."
            for i in range(60)
        )
        book = dialogue + "\n\n" + unquoted
        settings = {
            "chunk_size": 40000,
            "segmentation": "llm",
            "max_tokens": 2560,
            "segment_output_ratio": 1.0,
            "pass1_format": "ordinary",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": False,
            "attribute_batch_size": 25,
            "attribute_context_chars": 0,
            "attribute_target_chars": 0,
            "instruct_target_chars": 0,
            "instruct_context_chars": 0,
            "count_unspaced_scripts": True,
        }
        # Main's largest Pass-1 halved layout fails Pass 2 preflight here.
        with self.assertRaises(TokenBudgetError):
            tp.build_three_pass_request_preflight(
                book, {**settings, "relocate_source_cuts": tp.TAIL_RANK_CUT_PLAN}, 3400, 1
            )
        # Head's fallback tries require_pass2=True first and admits the run.
        head_report = tp.build_three_pass_request_preflight(
            book, {**settings, "relocate_source_cuts": True}, 3400, 1
        )
        self.assertGreater(head_report["segmentation"]["chunks"], 23)

    def test_does_attribute_layout_fit_matches_full_iterator_near_threshold(self):
        # L-C (kills H6, H7, H8): does_attribute_layout_fit (check_only=True)
        # must agree with iter_planned_attribute_requests (full iterator) on
        # near-threshold cases.
        def full_fits(src, entries, params, **kwargs):
            try:
                for _ in tp.iter_planned_attribute_requests(src, entries, params, **kwargs):
                    pass
                return True
            except TokenBudgetError:
                return False

        p_big = LLMGenParams(
            max_tokens=4096, hard_max_tokens=4096, context_length=20000, segmentation="llm"
        )

        # Subtest 1 (kills H7): singleton needs 256 output tokens, not 24.
        with self.subTest(case="H7_singleton_256_output"):
            entry = {"type": "SPOKEN", "text": "word " * 100}
            entries = [entry]
            sp, up, out = list(tp.iter_planned_attribute_requests(entry["text"], entries, p_big))[0]
            self.assertEqual(256, out)
            import math
            pt = math.ceil((len(sp) + len(up)) / 3)
            # Fits with 24 + 512, overflows with 256 + 512.
            ctx_h7 = pt + 100 + 512
            p_h7 = LLMGenParams(
                max_tokens=4096, hard_max_tokens=4096, context_length=ctx_h7, segmentation="llm"
            )
            self.assertFalse(full_fits(entry["text"], entries, p_h7))
            self.assertFalse(tp.does_attribute_layout_fit(entry["text"], entries, p_h7))

        # Subtest 2 (kills H8): roster grown by earlier batches overflows later singleton.
        with self.subTest(case="H8_grown_roster_snapshot"):
            batch0 = [{"type": "SPOKEN", "text": f"Short line {i}."} for i in range(25)]
            batch1 = [{"type": "SPOKEN", "text": "word " * 100}]
            e_h8 = batch0 + batch1
            src_h8 = "\n\n".join(e["text"] for e in e_h8)
            sp_empty, up_empty = tp.get_attribute_sizing_request(
                batch1, p_big, [], {}, "", "default", None, None
            )
            import math
            pt_empty = math.ceil((len(sp_empty) + len(up_empty)) / 3)
            # Fits with established=[] (pt_empty + 256 + 512), overflows with grown roster (+260 tokens).
            ctx_h8 = pt_empty + 256 + 512 + 50
            p_h8 = LLMGenParams(
                max_tokens=4096, hard_max_tokens=4096, context_length=ctx_h8, segmentation="llm"
            )
            self.assertFalse(full_fits(src_h8, e_h8, p_h8, attribute_batch_size=25))
            self.assertFalse(tp.does_attribute_layout_fit(src_h8, e_h8, p_h8, attribute_batch_size=25))

        # Subtest 3 (kills H6): second candidate has score within 256 of max_score
        # but a larger actual prompt (due to surrounding context) that overflows.
        with self.subTest(case="H6_near_max_score_candidate"):
            e_h6 = [
                {"type": "NARRATOR", "text": "a" * 200},
                {"type": "SPOKEN", "text": "b" * 1000},
                {"type": "NARRATOR", "text": "c" * 10},
                {"type": "SPOKEN", "text": "d" * 1050},
                {"type": "NARRATOR", "text": "e" * 1500},
            ]
            src_h6 = "\n\n".join(e["text"] for e in e_h6)
            # Batch 0 ([0, 1]): score for idx 1 = 1000 + 200 = 1200; surround has only 200 before.
            # Batch 1 ([2, 3]): score for idx 3 = 1050 + 10 + 32 (roster) = 1092 (< 1200, within 256!);
            # surround with attribute_context_chars=1500 has 1210 before + 1500 after -> much larger prompt!
            ctxs1 = tp.get_missing_attribute_contexts(e_h6, [1], 2, None)
            sur1 = tp.build_window_surround(e_h6, [1], 1500)
            sp1, up1 = tp.get_attribute_sizing_request([e_h6[1]], p_big, [], ctxs1, sur1, "default", None, None)
            ctxs3 = tp.get_missing_attribute_contexts(e_h6, [3], 2, None)
            sur3 = tp.build_window_surround(e_h6, [3], 1500)
            sp3, up3 = tp.get_attribute_sizing_request([e_h6[3]], p_big, ["R" * 32], ctxs3, sur3, "default", None, None)
            import math
            pt1 = math.ceil((len(sp1) + len(up1)) / 3)
            pt3 = math.ceil((len(sp3) + len(up3)) / 3)
            self.assertGreater(pt3, pt1)
            ctx_h6 = pt1 + 256 + 512 + 20
            self.assertGreater(pt3 + 256 + 512, ctx_h6)
            p_h6 = LLMGenParams(
                max_tokens=4096, hard_max_tokens=4096, context_length=ctx_h6, segmentation="llm"
            )
            self.assertFalse(
                full_fits(src_h6, e_h6, p_h6, attribute_batch_size=2, attribute_context_chars=1500)
            )
            self.assertFalse(
                tp.does_attribute_layout_fit(
                    src_h6, e_h6, p_h6, attribute_batch_size=2, attribute_context_chars=1500
                )
            )

    def test_anchor_ladder_doubles_above_120000(self):
        # N-a (kills H17): settings above 120,000 use the doubling anchor ladder
        # (60,000 -> 120,000 -> 240,000) and stay non-increasing.
        book = _synthetic_english_book(paragraphs=2000)  # ~265,000 chars
        params = LLMGenParams(
            max_tokens=65536,
            hard_max_tokens=65536,
            context_length=131072,
            segment_output_ratio=1.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        seen_targets = []
        orig_split = tp.split_into_chunk_records

        def record_split(text, *args, max_size=None, **kwargs):
            seen_targets.append(max_size)
            return orig_split(text, *args, max_size=max_size, **kwargs)

        with patch_family(THREE_PASS_FAMILY, "split_into_chunk_records", side_effect=record_split):
            r250 = tp.get_segment_chunk_records(
                book, 250000, params, relocate_source_cuts=True
            )
        r300 = tp.get_segment_chunk_records(
            book, 300000, params, relocate_source_cuts=True
        )
        self.assertGreaterEqual(len(r250), len(r300))
        self.assertIn(120000, seen_targets)
        self.assertIn(240000, seen_targets)

    def test_configured_rescue_windows_consistent_across_recovery_cli_sizing_and_worker(self):
        # M-B (Rule 15, kills S12): non-default context_rescue_windows must produce
        # one identical layout across canonical_spec, recovery (_get_admitted_chunk_records
        # / _get_verified_checkpoint_cut), get_three_pass_planning_entries,
        # get_three_pass_planned_calls (both direct and preflight branches),
        # get_accepted_chunk_size, and run_three_pass.
        import routers.script as script

        book = _synthetic_mixed_dialogue_book(40, 20, 10)
        for win in ([500], [2000, 4000, 6000]):
            params = LLMGenParams(
                max_tokens=3072,
                hard_max_tokens=tp.resolve_hard_max_tokens(3072),
                context_length=4096,
                segment_output_ratio=3.0,
                segmentation="llm",
                quoted_must_be_spoken=True,
                unquoted_must_be_narrator=True,
            )
            res = run_spec.canonical_spec(
                prepared_text=book,
                model_name="m",
                chunk_size=40000,
                params=params,
                options={},
                settings={},
                context_rescue={"context_rescue_windows": win},
                relocate_source_cuts=True,
            )
            spec = res["spec"]
            expected_chunks = len(spec["chunk_digests"])

            # Recovery path must verify the receipt without 409.
            checkpoint = {"chunks_done": 0, "stage": "segment", "segmented": [], "resolutions": []}
            admitted = script._get_admitted_chunk_records(book, spec)
            self.assertEqual(tp.get_segment_chunk_digests(admitted), spec["chunk_digests"])
            script._get_verified_checkpoint_cut(checkpoint, admitted, spec)

            # CLI planning helpers must read context_windows from settings.
            planning_settings = {
                "chunk_size": 40000,
                "max_tokens": 3072,
                "segment_output_ratio": 3.0,
                "segmentation": "llm",
                "quoted_must_be_spoken": True,
                "unquoted_must_be_narrator": True,
                "relocate_source_cuts": True,
                "count_unspaced_scripts": True,
                "context_windows": win,
            }
            chunks_p, _, unresolved_p, _ = tp.get_three_pass_planning_entries(
                book, planning_settings, params
            )
            self.assertEqual(len(chunks_p), expected_chunks)
            self.assertEqual(len(unresolved_p), expected_chunks)

            planned_direct = tp.get_three_pass_planned_calls(book, planning_settings, params)
            self.assertEqual(planned_direct[1], expected_chunks)

            planned_preflight = tp.get_three_pass_planned_calls(
                book, {**planning_settings, "attribute_context_chars": 200}, params
            )
            self.assertEqual(planned_preflight[1], expected_chunks)

            # Explicit context_windows (without settings["context_windows"]) must also
            # thread through build_three_pass_request_preflight (kills S10) and
            # get_three_pass_planned_calls's preflight branch (kills G3).
            settings_no_win = {k: v for k, v in planning_settings.items() if k != "context_windows"}
            preflight_explicit = tp.build_three_pass_request_preflight(
                book, settings_no_win, 4096, 1, context_windows=win, params=params
            )
            self.assertEqual(preflight_explicit["segmentation"]["chunks"], expected_chunks)
            planned_explicit = tp.get_three_pass_planned_calls(
                book, {**settings_no_win, "attribute_context_chars": 200}, params,
                context_windows=win,
            )
            self.assertEqual(planned_explicit[1], expected_chunks)

            # Worker (run_three_pass) must plan with context_windows and accept the receipt (kills S12).
            seen_chunks = []

            def fake_call(client, model_name, chunk, sys_prompt, user_prompt, call_params,
                          label, max_retries, near_miss_sink, validate=None,
                          attempt_observer=None, retry_decider=None, quote_analysis=None,
                          piece_start=0, _sink=seen_chunks):
                _sink.append(chunk)
                raise RuntimeError("stop-after-first-chunk")

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=fake_call), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "stop-after-first-chunk"):
                    tp.run_three_pass(
                        None, "m", book, params, chunk_size=40000,
                        relocate_source_cuts=True, context_windows=win,
                        run_spec_receipt={**res, "prepared_text_sha256": "fixture"},
                    )
            self.assertEqual(len(seen_chunks), 1)
            self.assertEqual(seen_chunks[0], admitted[0]["text"])

            # get_accepted_chunk_size must forward explicit context_windows even when
            # settings omits context_windows (kills G7).
            seen_windows = []
            orig_quote_plan = sylphiette_three_pass_preflight._get_three_pass_quote_plan

            def spy_quote_plan(src, cfg, p, _sink=seen_windows, _orig=orig_quote_plan, **kw):
                _sink.append(kw.get("context_windows") if kw.get("context_windows") is not None else cfg.get("context_windows"))
                return _orig(src, cfg, p, **kw)

            with patch_family(THREE_PASS_FAMILY, "_get_three_pass_quote_plan", side_effect=spy_quote_plan):
                tp.get_accepted_chunk_size(
                    book, settings_no_win, params, output_ceiling=128,
                    open_chunks=[admitted[0]["text"]], context_windows=win,
                )
            self.assertTrue(seen_windows)
            self.assertTrue(all(w == win for w in seen_windows))

        # Live-settings recovery path (spec=None) must read generation.context_rescue_windows.
        live_seen = []
        with patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"generation": {"context_rescue_windows": [500]}}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "resolve_three_pass_generation_settings", return_value={"chunk_size": 40000}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"context_length": 4096}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "get_three_pass_run_params", return_value=params), \
             patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
             patch.object(ruijerd_script_recovery_admission, "get_segment_chunk_records", side_effect=lambda *a, **kw: live_seen.append(kw.get("context_windows")) or []):
            script._get_admitted_chunk_records(book, None)
        self.assertEqual(live_seen, [(500,)])

    def test_binary_plan_preserves_main_rescue_coverage_share(self):
        # M-C (Rule 9): head's layout must cover at least as large a share of Step 1
        # text with a fitting context-rescue window as main's layout does.
        en_quoted = "\n\n".join(
            f'\u201cParagraph {i} says the river path is still clear tonight,\u201d said Mara.'
            for i in range(1, 2000)
        )
        for ctx, mx, size in (
            (4096, 3072, 30001),
            (6144, 4096, 35000),
            (8192, 4096, 40000),
            (16000, 8192, 40000),
        ):
            with self.subTest(ctx=ctx, size=size):
                params = LLMGenParams(
                    max_tokens=mx,
                    hard_max_tokens=tp.resolve_hard_max_tokens(mx),
                    context_length=ctx,
                    segment_output_ratio=3.0,
                    segmentation="llm",
                    quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True,
                )
                shares = {}
                for label, plan in (("main", tp.TAIL_AUTO_CUT_PLAN), ("head", True)):
                    settings = {
                        "chunk_size": size,
                        "segmentation": "llm",
                        "relocate_source_cuts": plan,
                        "count_unspaced_scripts": True,
                    }
                    chunks, _, unresolved, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(
                        en_quoted, settings, params
                    )
                    p = replace(params, auto_quote_roles=tp.get_auto_quote_policy(True))
                    cov = tot = 0
                    for i, analysis in unresolved.items():
                        chunk = chunks[i]
                        sys_p, _ = tp.get_segment_request_prompts(p, chunk=chunk, quote_analysis=analysis)
                        has_rescue = any(
                            True for _ in sylphiette_segment_step._iter_layout_rescue_windows(chunks, i, sys_p, p)
                        )
                        tot += len(chunk)
                        if has_rescue:
                            cov += len(chunk)
                    shares[label] = (cov, tot, len(chunks), len(unresolved))
                main_cov, main_tot, main_chunks, main_step1 = shares["main"]
                head_cov, head_tot, head_chunks, head_step1 = shares["head"]
                self.assertLessEqual(head_chunks, main_chunks)
                self.assertLessEqual(head_step1, main_step1)
                self.assertGreaterEqual(head_cov * main_tot, main_cov * head_tot)

    def test_binary_plan_avoids_monotonic_growth_when_smaller_layout_is_valid(self):
        # L-D: increasing chunk_size must not increase chunk count when main does not
        # tighten predicted_fits or rescue coverage (e.g. en_plain 4,096 Auto 35k->40k
        # and zh_plain 4,096 Model-only 50k->60k, both avoidable growth steps in round 3).
        en_plain = _synthetic_english_book(paragraphs=600)
        p_auto = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=4096,
            segment_output_ratio=3.0,
            segmentation="auto",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        r35 = tp.get_segment_chunk_records(en_plain, 35000, p_auto, relocate_source_cuts=True)
        r40 = tp.get_segment_chunk_records(en_plain, 40000, p_auto, relocate_source_cuts=True)
        self.assertLessEqual(len(r40), len(r35))

        zh_plain = _synthetic_cjk_book(paragraphs=600)
        p_llm = replace(p_auto, segmentation="llm")
        z50 = tp.get_segment_chunk_records(zh_plain, 50000, p_llm, relocate_source_cuts=True)
        z60 = tp.get_segment_chunk_records(zh_plain, 60000, p_llm, relocate_source_cuts=True)
        self.assertLessEqual(len(z60), len(z50))

        zh_8k = "\n\n".join(
            f"第{i}段沿着河岸慢慢向前走过木桥，看着水面上的灯影轻轻摇晃，风吹过安静的树林。"
            + "远处传来钟声。" * (i % 5)
            for i in range(1500)
        )
        p_8k = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=tp.resolve_hard_max_tokens(4096),
            context_length=8192,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        z8_35 = tp.get_segment_chunk_records(zh_8k, 35000, p_8k, relocate_source_cuts=True)
        z8_40 = tp.get_segment_chunk_records(zh_8k, 40000, p_8k, relocate_source_cuts=True)
        self.assertLessEqual(len(z8_40), len(z8_35))

    def test_main_emulation_stops_at_first_pass1_fitting_halving(self):
        # N-d (kills S3): main emulation must stop at the first halving size that fits
        # Pass 1 (matching main's actual layout), not keep halving for Pass 2. If main's
        # true Pass-1 layout fails Pass 2, main would refuse the run, so head must not
        # impose a smaller halving's rescue_ok cap on the binary search.
        book = _synthetic_mixed_dialogue_book(40, 20, 10)
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=4096,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        # Main halves 40000 -> 20000 -> 10000 -> 5000 -> 2500. Make Pass 2 fail only at
        # layouts with <= 25 chunks (so 2500 fails Pass 2 while smaller halving 1250 passes
        # Pass 2 AND has rescue_ok=True). With true Pass-1-only main emulation, main_pass2_ok
        # is False -> main_rescue_ok is False -> head does NOT restrict binary search to
        # rescue_ok=True, picking fewer chunks than if S3 halved again to 1250.
        main_recs = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=tp.TAIL_AUTO_CUT_PLAN
        )
        main_max_chunk = max(len(r["text"]) for r in main_recs)

        def fail_only_main_size(src, entries, p, **kw):
            # Fail Pass 2 when any entry could come from the main_recs layout (~2500 chars),
            # but allow slightly smaller or different layouts.
            return len(entries) > len(main_recs) * 4

        with patch_family(THREE_PASS_FAMILY, "does_attribute_layout_fit", side_effect=fail_only_main_size):
            recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
        self.assertGreater(len(recs), 0)
        self.assertLessEqual(max(len(r["text"]) for r in recs), main_max_chunk * 2)

    def test_pass2_only_failure_returns_main_layout_for_pass2_refusal_message(self):
        # N-e (kills S6): when Pass 1 fits (main_records exists) but Pass 2 fails even at
        # 500 chars (best_records is None), get_segment_chunk_records returns main_records
        # so preflight raises the Pass 2 attribution refusal rather than a Pass 1 error.
        book = _synthetic_mixed_dialogue_book(40, 2, 1)
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=4096,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        settings = {
            "chunk_size": 40000,
            "max_tokens": 3072,
            "segment_output_ratio": 3.0,
            "segmentation": "llm",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        main_recs = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=tp.TAIL_AUTO_CUT_PLAN
        )
        with patch_family(THREE_PASS_FAMILY, "does_attribute_layout_fit", return_value=False) as mock_fit:
            recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
            self.assertEqual(recs, main_recs)
            mock_fit.assert_called()
            with patch_family(
                THREE_PASS_FAMILY, "iter_planned_attribute_requests",
                side_effect=TokenBudgetError("One attribute entry plus context/output does not fit; reduce extra context or use a capable endpoint."),
            ):
                with self.assertRaisesRegex(TokenBudgetError, "One attribute entry"):
                    tp.build_three_pass_request_preflight(book, settings, 4096, 1)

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

    def test_upper_bound_soundness_rejects_oversized_real_singleton_both_ctx_and_max_input(self):
        # M-1: 150 short dialogue lines (driving estimated_roster to 4,096 chars)
        # followed by 50 unique 975-char unquoted paragraphs (~52,000 chars).
        # At ctx=4646 (pure context_length) and ctx=16000/max_input_tokens=3878,
        # the 27-chunk layout fails real Pass 2 preflight; the planner must
        # reject it and return a layout that passes preflight with zero errors.
        short_b1 = " ".join(f"\u201cS{i} ok,\u201d said Mara." for i in range(75))
        short_b2 = " ".join(f"\u201cT{i} ok,\u201d said Mara." for i in range(75))
        paras = []
        for i in range(50):
            prefix = f"Section {i:02d}. "
            body = "The cold wind moved along the stone bridge past the dark harbor. " * 20
            paras.append((prefix + body)[:974] + ".")
        book = short_b1 + "\n\n" + short_b2 + "\n\n" + "\n\n".join(paras)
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
        for label, ctx, max_in in (
            ("pure_context_length", 4646, None),
            ("pure_context_length_mid_gap", 4656, None),
            ("max_input_tokens", 16000, 3878),
            ("max_input_tokens_mid_gap", 16000, 3888),
        ):
            with self.subTest(label=label, ctx=ctx, max_in=max_in):
                params = LLMGenParams(
                    max_tokens=10000,
                    hard_max_tokens=16384,
                    context_length=ctx,
                    max_input_tokens=max_in,
                    segment_output_ratio=3.0,
                    segmentation="auto",
                    quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True,
                )
                recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
                self.assertGreater(len(recs), 27)
                rep = tp.build_three_pass_request_preflight(book, settings, ctx, 1, params=params)
                self.assertEqual(rep["segmentation"]["chunks"], len(recs))

    def test_check_only_soundness_json_escaped_same_and_diff_batch(self):
        # M-2: check_only=True must score JSON-escaped lengths and neighbor
        # framing so an entry heavy in \n / \" / \\ is never dropped by a longer
        # raw-length plain entry in the same batch or another batch.
        e_plain = {"type": "SPOKEN", "text": "a" * 4000}
        e_escaped = {"type": "SPOKEN", "text": "a\n" * 1700}
        e_quotes = {"type": "SPOKEN", "text": 'a\\"b' * 900}
        cases = [
            ("same_batch_newline", [e_plain, {"type": "NARRATOR", "text": "s1"}, {"type": "NARRATOR", "text": "s2"}, e_escaped]),
            ("diff_batch_newline", [e_plain] + [{"type": "NARRATOR", "text": f"sep{i}"} for i in range(30)] + [e_escaped]),
            ("same_batch_quote_backslash", [e_plain, {"type": "NARRATOR", "text": "s1"}, e_quotes]),
        ]
        for label, entries in cases:
            with self.subTest(label=label):
                source = "\n\n".join(e["text"] for e in entries)
                params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=2690)
                self.assertFalse(tp.does_attribute_layout_fit(source, entries, params))
                with self.assertRaises(TokenBudgetError):
                    list(tp.iter_planned_attribute_requests(source, entries, params, check_only=False))

    def test_check_only_soundness_tracks_growing_roster_across_batches(self):
        # M-2 (kills M39): check_only=True must include estimated_roster growth
        # in the candidate score so a slightly shorter entry in a later batch
        # with a large accumulated roster is not hidden by an earlier batch.
        entries = [{"type": "SPOKEN", "text": "a" * 2000}]
        entries.extend({"type": "SPOKEN", "text": f"d{i}"} for i in range(130))
        entries.append({"type": "SPOKEN", "text": "z" * 1800})
        source = "\n\n".join(e["text"] for e in entries)
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=2800)
        self.assertFalse(tp.does_attribute_layout_fit(source, entries, params))
        with self.assertRaises(TokenBudgetError):
            list(tp.iter_planned_attribute_requests(source, entries, params, check_only=False))

    def test_check_only_soundness_nonzero_attribute_context_chars(self):
        # M-2: check_only=True must account for surround text when
        # attribute_context_chars > 0 so a book-start entry cannot hide a
        # mid-book entry with full before+after surround.
        entries = [
            {"type": "SPOKEN", "text": "a" * 2400},
            {"type": "NARRATOR", "text": "b" * 1900},
            {"type": "SPOKEN", "text": "c" * 2300},
            {"type": "NARRATOR", "text": "d" * 1900},
        ]
        source = "\n\n".join(e["text"] for e in entries)
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=3125)
        self.assertFalse(
            tp.does_attribute_layout_fit(source, entries, params, attribute_context_chars=2000)
        )
        with self.assertRaises(TokenBudgetError):
            list(
                tp.iter_planned_attribute_requests(
                    source, entries, params, attribute_context_chars=2000, check_only=False
                )
            )

    def test_check_only_soundness_e2e_plain_and_newline_verse_book(self):
        # M-2 E2E: mixed plain prose + newline-heavy verse book at tight
        # max_input_tokens=2680; planner and preflight must agree with 0 errors.
        plain_half = [f"P{i:02d} " + ("Stone lantern road harbor. " * 34)[:895] + "." for i in range(44)]
        verse_half = [f"V{i:02d}\n" + ("a\n" * 370) + "end." for i in range(12)]
        book = "\n\n".join(plain_half[:22] + verse_half + plain_half[22:])
        params = LLMGenParams(
            max_tokens=10000,
            hard_max_tokens=16384,
            context_length=16000,
            max_input_tokens=2680,
            segment_output_ratio=3.0,
            segmentation="auto",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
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
        recs = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=True, context_windows=[500]
        )
        rep = tp.build_three_pass_request_preflight(
            book, settings, 16000, 1, context_windows=[500], params=params
        )
        self.assertEqual(rep["segmentation"]["chunks"], len(recs))

    def test_lexical_mode_title_context_default_matches_worker(self):
        # L-1: _forecast_quote_plan_entries must default title_context=True so
        # lexical-mode planning classifies titled works as NARRATOR (0 Pass 2
        # calls), matching quote_regions_decision and run_three_pass.
        text = 'The book was titled "The Quiet Harbor" on the shelf.'
        params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=4096,
            context_length=16000,
            segmentation="lexical",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        settings = {
            "chunk_size": 3000,
            "segmentation": "lexical",
            "max_tokens": 4096,
            "segment_output_ratio": 3.0,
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
        entries, unresolved, _ = sylphiette_segment_cut_plan._forecast_quote_plan_entries([text], params)
        self.assertEqual({}, unresolved)
        self.assertTrue(all(e["type"] == "NARRATOR" for e in entries))
        calls = tp.get_three_pass_planned_calls(text, settings, params)
        self.assertEqual(0, calls[1])
        self.assertEqual(0, calls[2])

    def test_quote_plan_reuses_cached_plan_meta_without_reforecasting_auto(self):
        # L-2 (kills M23): on a binary-search Auto plan, _get_segment_chunk_plan
        # returns reusable plan_meta and _get_three_pass_quote_plan must NOT
        # re-run _forecast_quote_plan_entries after planning completes.
        book = _synthetic_mixed_dialogue_book(20, 15, 15)
        params = LLMGenParams(
            max_tokens=8192,
            hard_max_tokens=tp.resolve_hard_max_tokens(8192),
            context_length=16000,
            segment_output_ratio=3.0,
            segmentation="auto",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        settings = {
            "chunk_size": 40000,
            "segmentation": "auto",
            "max_tokens": 8192,
            "segment_output_ratio": 3.0,
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
        }
        _, plan_meta = sylphiette_segment_cut_plan._get_segment_chunk_plan(
            book, 40000, params, relocate_source_cuts=True
        )
        self.assertIsNotNone(plan_meta)
        self.assertIsNotNone(plan_meta.get("forecast"))
        self.assertTrue(plan_meta.get("auto_quote_roles"))

        # Spy on _forecast_quote_plan_entries after _get_segment_chunk_plan returns.
        orig_plan = sylphiette_segment_cut_plan._get_segment_chunk_plan
        after_plan_calls = []
        in_plan = [False]
        orig_forecast = sylphiette_segment_cut_plan._forecast_quote_plan_entries

        def wrapped_plan(*args, **kwargs):
            in_plan[0] = True
            try:
                return orig_plan(*args, **kwargs)
            finally:
                in_plan[0] = False

        def wrapped_forecast(*args, **kwargs):
            if not in_plan[0]:
                after_plan_calls.append(True)
            return orig_forecast(*args, **kwargs)

        with patch_family(THREE_PASS_FAMILY, "_get_segment_chunk_plan", side_effect=wrapped_plan), \
             patch_family(THREE_PASS_FAMILY, "_forecast_quote_plan_entries", side_effect=wrapped_forecast):
            sylphiette_three_pass_preflight._get_three_pass_quote_plan(book, settings, params)
        self.assertEqual([], after_plan_calls)

    def test_zh_dense_quote_high_context_monotonic_75k_to_200k(self):
        # L-3 (kills M15): uniform step = max(32, low // 32) eliminates
        # avoidable growth steps for low > 4000 (zh_dense_quote at ctx=32000,
        # 75k->100k and 150k->200k).
        book = "\n\n".join(
            f"「第{i}段河边石桥上的灯笼在风里微微摇晃。」林远轻轻说道。"
            + ("远处钟声响起。" * (i % 4))
            for i in range(650)
        )
        params = LLMGenParams(
            max_tokens=16384,
            hard_max_tokens=tp.resolve_hard_max_tokens(16384),
            context_length=32000,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        r75 = tp.get_segment_chunk_records(book, 75000, params, relocate_source_cuts=True)
        r100 = tp.get_segment_chunk_records(book, 100000, params, relocate_source_cuts=True)
        r150 = tp.get_segment_chunk_records(book, 150000, params, relocate_source_cuts=True)
        r200 = tp.get_segment_chunk_records(book, 200000, params, relocate_source_cuts=True)
        self.assertLessEqual(len(r100), len(r75))
        self.assertLessEqual(len(r200), len(r150))

    def test_planning_context_windows_uses_context_rescue_windows_fallback(self):
        # L-4 (kills M05): _get_planning_context_windows falls back to
        # settings["context_rescue_windows"] when "context_windows" is absent.
        self.assertEqual([500], sylphiette_three_pass_preflight._get_planning_context_windows({"context_rescue_windows": [500]}))
        self.assertEqual([700], sylphiette_three_pass_preflight._get_planning_context_windows({"context_windows": [700], "context_rescue_windows": [500]}))
        book = _synthetic_mixed_dialogue_book(20, 15, 15)
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=8192,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        base_settings = {
            "chunk_size": 40000,
            "segmentation": "llm",
            "max_tokens": 3072,
            "segment_output_ratio": 3.0,
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "relocate_source_cuts": True,
            "count_unspaced_scripts": True,
            "context_rescue_windows": [],
        }
        with self.assertRaises(ValueError):
            tp.build_three_pass_request_preflight(book, base_settings, 8192, 1, params=params)

    def test_planned_calls_direct_branch_threads_explicit_context_windows(self):
        # L-4 (kills M06): get_three_pass_planned_calls direct branch (no
        # target_chars/context_chars) must forward explicit context_windows to
        # get_three_pass_planning_entries when settings omits context_windows.
        book = _synthetic_mixed_dialogue_book(20, 15, 15)
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=8192,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        settings = {
            "chunk_size": 3000,
            "segmentation": "llm",
            "max_tokens": 3072,
            "segment_output_ratio": 3.0,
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
        with patch_family(THREE_PASS_FAMILY, "get_three_pass_planning_entries", wraps=tp.get_three_pass_planning_entries) as spy:
            tp.get_three_pass_planned_calls(book, settings, params, context_windows=[500])
        self.assertEqual([500], spy.call_args.kwargs.get("context_windows"))

    def test_rescue_coverage_fallback_admits_when_main_fails_pass2(self):
        # L-4 (kills M13): when main_metrics passes Pass 1 with positive
        # main_rescue_share, fails Pass 2 (main_pass2_ok=False), and no layout
        # meeting main_rescue_share passes Pass 2, planner must fall back to
        # find_best(False, None) instead of returning failing main_records.
        book = _synthetic_english_book(paragraphs=60)
        params = LLMGenParams(
            max_tokens=3072,
            hard_max_tokens=tp.resolve_hard_max_tokens(3072),
            context_length=4096,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        main_recs = tp.get_segment_chunk_records(
            book, 40000, params, relocate_source_cuts=tp.TAIL_AUTO_CUT_PLAN
        )
        # Fail Pass 2 for any layout with <= len(main_recs) chunks, and make
        # rescue requests only fit on chunks larger than 1,500 chars so smaller
        # layouts have 0 rescue_cov while main_recs has positive rescue_cov.
        orig_rescue = sylphiette_segment_step._iter_layout_rescue_windows

        def large_chunk_only_rescue(chunks, index, segment_system, p, cw):
            if len(chunks[index]) <= 1500:
                return iter(())
            return orig_rescue(chunks, index, segment_system, p, cw)

        def small_layout_only_pass2(src, entries, p, **kw):
            return len(entries) > len(main_recs) and max(len(e["text"]) for e in entries) <= 1500

        with patch_family(THREE_PASS_FAMILY, "_iter_layout_rescue_windows", side_effect=large_chunk_only_rescue), \
             patch_family(THREE_PASS_FAMILY, "does_attribute_layout_fit", side_effect=small_layout_only_pass2):
            recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
        self.assertGreater(len(recs), len(main_recs))

    def test_iter_planned_rescue_requests_continues_past_oversized_window(self):
        # L-4 (kills M14): _iter_planned_rescue_requests must skip an oversized
        # window with `continue` (not `break`) so a later smaller window in an
        # unsorted list like [6000, 500] still yields its rescue request.
        chunks = ["A" * 3000, "B" * 1000, "C" * 3000]
        params = LLMGenParams(
            max_tokens=1024,
            hard_max_tokens=1024,
            context_length=2500,
            segmentation="llm",
        )
        sys_prompt = "Segment."
        reqs = list(sylphiette_segment_step._iter_planned_rescue_requests(chunks, 1, sys_prompt, params, [6000, 500]))
        self.assertEqual(1, len(reqs))

    def test_pass2_planner_calls_exact_does_attribute_layout_fit_directly(self):
        # M-1R: get_pass2_ok always delegates directly to exact
        # does_attribute_layout_fit (which calls iter_planned_attribute_requests
        # with check_only=True), both for plain dialogue and with bracket_roles.
        book = _synthetic_english_book(paragraphs=8)
        for bracket_roles in (None, {"square": "system"}):
            with self.subTest(bracket_roles=bracket_roles):
                params = LLMGenParams(
                    max_tokens=4096,
                    hard_max_tokens=4096,
                    context_length=32000,
                    segment_output_ratio=3.0,
                    segmentation="auto",
                    quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True,
                    bracket_roles=bracket_roles,
                )
                with patch_family(THREE_PASS_FAMILY, "iter_planned_attribute_requests", wraps=tp.iter_planned_attribute_requests) as spy:
                    tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
                self.assertTrue(any(call.kwargs.get("check_only") is True for call in spy.call_args_list))

    def test_pass2_planner_source_label_exact_fit_both_ctx_and_max_input(self):
        # M-1R: attested printed speaker labels (source_label without
        # source_label_hints) grow the established roster on top of the 4,096-char
        # cap. At tight context_length=4673 and ctx=16000/max_input_tokens=3905,
        # the planner must pick a layout whose preflight succeeds with 0 errors.
        names = [f"CAPTAIN_SPEAKER_{i:02d}_LONGNAME" for i in range(40)]
        lines = [
            f'{nm}: "Line {rep} from {nm} is ready."'
            for rep in range(3)
            for nm in names
        ]
        label_blocks = []
        cur = []
        for ln in lines:
            cand = "\n".join(cur + [ln])
            if len(cand) > 1500 and cur:
                label_blocks.append("\n".join(cur))
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            label_blocks.append("\n".join(cur))
        short_b1 = " ".join(f"\u201cS{i} ok,\u201d said Mara." for i in range(75))
        short_b2 = " ".join(f"\u201cT{i} ok,\u201d said Mara." for i in range(75))
        paras = []
        for i in range(50):
            prefix = f"Section {i:02d}. "
            body = "The cold wind moved along the stone bridge past the dark harbor. " * 20
            paras.append((prefix + body)[:974] + ".")
        book = "\n\n".join(label_blocks) + "\n\n" + short_b1 + "\n\n" + short_b2 + "\n\n" + "\n\n".join(paras)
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
        for label, ctx, max_in in (
            ("pure_context_length", 4673, None),
            ("max_input_tokens", 16000, 3905),
        ):
            with self.subTest(label=label, ctx=ctx, max_in=max_in):
                params = LLMGenParams(
                    max_tokens=10000,
                    hard_max_tokens=16384,
                    context_length=ctx,
                    max_input_tokens=max_in,
                    segment_output_ratio=3.0,
                    segmentation="auto",
                    quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True,
                )
                recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
                self.assertGreater(len(recs), 34)
                rep = tp.build_three_pass_request_preflight(book, settings, ctx, 1, params=params)
                self.assertEqual(rep["segmentation"]["chunks"], len(recs))

    def test_pass2_planner_lexical_quote_role_exact_fit_both_ctx_and_max_input(self):
        # M-1R: lexical mode with titled works attaches quote_role="LEXICAL_QUOTE"
        # to neighbor dicts. At tight context_length=4669 and
        # ctx=16000/max_input_tokens=3901, the planner must pick a layout whose
        # preflight succeeds with 0 TokenBudgetError.
        short_b1 = " ".join(f"\u201cS{i} ok,\u201d said Mara." for i in range(75))
        short_b2 = " ".join(f"\u201cT{i} ok,\u201d said Mara." for i in range(75))

        def make_body(tag, target_len):
            s = f"{tag} " + ("Warm rain fell over the old stone harbor bridge tonight. " * 40)
            return s[: target_len - 1] + "."

        triplets = []
        for i in range(12):
            p_prev = "was titled \u201c" + make_body(f"Prev{i:02d}", 1937) + "\u201d"
            p_mid = "\u201c" + make_body(f"Spoken{i:02d}", 1948) + "\u201d"
            p_next = make_body(f"Next{i:02d}", 1950)
            triplets.extend([p_prev, p_mid, p_next])
        book = short_b1 + "\n\n" + short_b2 + "\n\n" + "\n\n".join(triplets)
        settings = {
            "chunk_size": 40000,
            "segmentation": "lexical",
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
        for label, ctx, max_in in (
            ("pure_context_length", 4669, None),
            ("max_input_tokens", 16000, 3901),
        ):
            with self.subTest(label=label, ctx=ctx, max_in=max_in):
                params = LLMGenParams(
                    max_tokens=10000,
                    hard_max_tokens=16384,
                    context_length=ctx,
                    max_input_tokens=max_in,
                    segment_output_ratio=3.0,
                    segmentation="lexical",
                    quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True,
                )
                recs = tp.get_segment_chunk_records(book, 40000, params, relocate_source_cuts=True)
                self.assertGreater(len(recs), 38)
                rep = tp.build_three_pass_request_preflight(book, settings, ctx, 1, params=params)
                self.assertEqual(rep["segmentation"]["chunks"], len(recs))

    def test_check_only_non_default_variant_uses_exact_per_entry_check(self):
        # L-5 (kills N10): non-default variant must bypass the default-template
        # max-score shortcut and check every pending entry with build_variant_request.
        entries = [{"type": "SPOKEN", "text": "a" * 2400}]
        entries.extend({"type": "SPOKEN", "text": f"d{i}"} for i in range(130))
        entries.append({"type": "SPOKEN", "text": "z" * 1600})
        source = "\n\n".join(e["text"] for e in entries)
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=2500)

        def fake_variant_request(variant, batch, p, roster, **kwargs):
            # Omit roster and triple batch text so entry 0 (~7200 chars) exceeds
            # ctx=2500 while entry N (~4800 chars, higher default score) fits.
            return ("sys", "".join(e["text"] * 3 for e in batch))

        import attribution_prompt_variants
        with patch.object(attribution_prompt_variants, "build_variant_request", side_effect=fake_variant_request):
            self.assertFalse(tp.does_attribute_layout_fit(source, entries, params, variant="non_default_test"))
            with self.assertRaises(TokenBudgetError):
                list(tp.iter_planned_attribute_requests(source, entries, params, variant="non_default_test", check_only=False))

    def test_check_only_custom_attribute_user_template_uses_exact_per_entry_check(self):
        # L-5 (kills N11): custom params.attribute_user_prompt_template must
        # bypass the default-template max-score shortcut and check every entry.
        entries = [{"type": "SPOKEN", "text": "a" * 2400}]
        entries.extend({"type": "SPOKEN", "text": f"d{i}"} for i in range(130))
        entries.append({"type": "SPOKEN", "text": "z" * 1600})
        source = "\n\n".join(e["text"] for e in entries)
        # Repeat {batch} twice and omit {roster}: entry 0 (~5000+ chars) exceeds
        # budget while entry N (higher default score due to 4096-char roster) fits.
        custom_tpl = "Assign speakers.\n{batch}\nRepeat:\n{batch}"
        params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=16384,
            context_length=2600,
            attribute_user_prompt_template=custom_tpl,
        )
        self.assertFalse(tp.does_attribute_layout_fit(source, entries, params))
        with self.assertRaises(TokenBudgetError):
            list(tp.iter_planned_attribute_requests(source, entries, params, check_only=False))

    def test_check_only_surround_before_alone_breaks_tie_with_batch_size_1(self):
        # L-5 (kills N16): with attribute_batch_size=1 (no previous_context or
        # next_context), surround["before"] alone must make entry 2 outscore
        # entry 0 (which has slightly longer text and empty surround["before"]).
        entries = [
            {"type": "SPOKEN", "text": "a" * 1260},
            {"type": "NARRATOR", "text": "n" * 1800},
            {"type": "SPOKEN", "text": "b" * 1200},
            {"type": "NARRATOR", "text": "m" * 1800},
        ]
        source = "\n\n".join(e["text"] for e in entries)
        params_probe = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=32000)
        reqs = list(
            tp.iter_planned_attribute_requests(
                source, entries, params_probe,
                attribute_batch_size=1, attribute_context_chars=1800, check_only=False,
            )
        )
        self.assertEqual(2, len(reqs))
        tok0 = tp.get_prompt_token_estimate([{"role": "system", "content": reqs[0][0]}, {"role": "user", "content": reqs[0][1]}])
        tok2 = tp.get_prompt_token_estimate([{"role": "system", "content": reqs[1][0]}, {"role": "user", "content": reqs[1][1]}])
        self.assertGreater(tok2, tok0 + 50)
        # Set context_length strictly between entry 0's need and entry 2's need.
        mid_ctx = tok0 + 256 + 512 + (tok2 - tok0) // 2
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=mid_ctx)
        self.assertFalse(
            tp.does_attribute_layout_fit(
                source, entries, params, attribute_batch_size=1, attribute_context_chars=1800
            )
        )
        with self.assertRaises(TokenBudgetError):
            list(
                tp.iter_planned_attribute_requests(
                    source, entries, params,
                    attribute_batch_size=1, attribute_context_chars=1800, check_only=False,
                )
            )

    def test_check_only_surround_after_alone_breaks_tie_with_batch_size_1(self):
        # L-5 (kills N17): with attribute_batch_size=1 (no previous_context or
        # next_context), surround["after"] alone must make entry 1 outscore
        # entry 3 (which has longer text, larger roster, and empty surround["after"]).
        entries = [
            {"type": "NARRATOR", "text": "n" * 1800},
            {"type": "SPOKEN", "text": "a" * 1200},
            {"type": "NARRATOR", "text": "m" * 1800},
            {"type": "SPOKEN", "text": "b" * 1260},
        ]
        source = "\n\n".join(e["text"] for e in entries)
        params_probe = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=32000)
        reqs = list(
            tp.iter_planned_attribute_requests(
                source, entries, params_probe,
                attribute_batch_size=1, attribute_context_chars=1800, check_only=False,
            )
        )
        self.assertEqual(2, len(reqs))
        tok1 = tp.get_prompt_token_estimate([{"role": "system", "content": reqs[0][0]}, {"role": "user", "content": reqs[0][1]}])
        tok3 = tp.get_prompt_token_estimate([{"role": "system", "content": reqs[1][0]}, {"role": "user", "content": reqs[1][1]}])
        self.assertGreater(tok1, tok3 + 50)
        # Set context_length strictly between entry 3's need and entry 1's need.
        mid_ctx = tok3 + 256 + 512 + (tok1 - tok3) // 2
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, context_length=mid_ctx)
        self.assertFalse(
            tp.does_attribute_layout_fit(
                source, entries, params, attribute_batch_size=1, attribute_context_chars=1800
            )
        )
        with self.assertRaises(TokenBudgetError):
            list(
                tp.iter_planned_attribute_requests(
                    source, entries, params,
                    attribute_batch_size=1, attribute_context_chars=1800, check_only=False,
                )
            )

    def test_rescue_max_input_tokens_limits_rescue_preflight_in_planner(self):
        # L-4 (kills M27): on_unresolved must enforce params.max_input_tokens
        # on rescue prompts even when context_length is large.
        book = _synthetic_mixed_dialogue_book(30, 15, 15)
        tight_params = LLMGenParams(
            max_tokens=12000,
            hard_max_tokens=12000,
            context_length=32000,
            max_input_tokens=3000,
            segment_output_ratio=3.0,
            segmentation="llm",
            quoted_must_be_spoken=True,
            unquoted_must_be_narrator=True,
        )
        main_recs = tp.get_segment_chunk_records(
            book, 40000, tight_params, relocate_source_cuts=tp.TAIL_AUTO_CUT_PLAN
        )
        main_max = max(len(r["text"]) for r in main_recs)

        def fake_rescue(chunks, idx, seg_sys, p, cw):
            # Chunks at or below main's size fit max_input_tokens; larger chunks
            # exceed max_input_tokens (still well below context_length=32000).
            if len(chunks[idx]) <= main_max:
                return iter(["x" * 1000])
            return iter(["x" * (p.max_input_tokens * 3 + 600)])

        with patch_family(THREE_PASS_FAMILY, "_iter_layout_rescue_windows", side_effect=fake_rescue):
            recs = tp.get_segment_chunk_records(
                book, 40000, tight_params, relocate_source_cuts=True, context_windows=[500]
            )
        self.assertLessEqual(max(len(r["text"]) for r in recs), main_max)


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

        with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=fake_call), \
             patch_family(THREE_PASS_FAMILY, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
             patch_family(THREE_PASS_FAMILY, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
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

                with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=fake_call), \
                     patch_family(THREE_PASS_FAMILY, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
                     patch_family(THREE_PASS_FAMILY, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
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

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=run1_call), \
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

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=run2_call), \
                 patch_family(THREE_PASS_FAMILY, "attribute_batch", side_effect=lambda c, m, b, *a, **kw: [
                     {"speaker": "NARRATOR", "text": e["text"]} for e in b]), \
                 patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=lambda c, m, b, *a, **kw: [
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
             patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name: str(Path(tmp) / name)), \
             patch_family(THREE_PASS_FAMILY, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
             patch_family(THREE_PASS_FAMILY, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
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

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=run1_call), \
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

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=run2_call), \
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

            with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=fake_call), \
                 patch_family(THREE_PASS_FAMILY, "attribute_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK}]), \
                 patch_family(THREE_PASS_FAMILY, "instruct_batch", return_value=[{"speaker": "NARRATOR", "text": self.CHUNK, "instruct": "Calm."}]), \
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

    def test_saved_reasoning_allowance_ignored_when_effort_disabled(self):
        # L-4 (kills M30): _get_saved_reasoning_allowance must return 0 when
        # reasoning_effort is disabled ("none"/"off"), even with a positive
        # saved checkpoint allowance.
        ckpt = {"reasoning_allowance": 2048}
        for effort in ("none", "off"):
            with self.subTest(effort=effort):
                self.assertEqual(
                    0,
                    tp._get_saved_reasoning_allowance(
                        LLMGenParams(segmentation="llm", reasoning_effort=effort), ckpt
                    ),
                )
                self.assertEqual(
                    0,
                    tp._get_saved_reasoning_allowance(
                        LLMGenParams(segmentation="llm", provider_extra_body={"reasoning_effort": effort}), ckpt
                    ),
                )
        self.assertEqual(
            2048,
            tp._get_saved_reasoning_allowance(
                LLMGenParams(segmentation="llm", reasoning_effort=None), ckpt
            ),
        )


if __name__ == "__main__":
    unittest.main()
