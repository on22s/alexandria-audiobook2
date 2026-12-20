"""Regression pins for #3454 (canonical_spec defaults and cut-plan plumbing)
and #3455 (resumed Step 1 sizing source precedence and direct Auto resume).

All fixture texts are synthetic English and Chinese passages written for these
tests. Every wiring test calls real downstream planners, preflight, command
builders, receipt resolvers, or run_three_pass with a scripted LLM client.
"""
import contextlib
from dataclasses import replace
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
from generate_script import LLMGenParams, split_into_chunk_records
from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
from pass_quality import split_outer_quote_regions
from routers import script
import run_spec_receipt
from script_selection_binding import _digest, capture_generation_selection
import three_pass_generate as tp
import three_pass_run_spec as run_spec
from utils import atomic_json_write


class _CancelStep1(BaseException):
    """Sentinel exception to stop a scripted worker cleanly after chunk 1."""


def _rank_book():
    """Synthetic English text whose unrelocated cut splits 'Rev. Alder.'."""
    left = (
        "Her badge read Rev. Alder. \u201cGo!\u201d she said. "
        + "Mira saw the dog sleeping by the old gate in the dark " * 23
        + "again. Mira ran past the Rev."
    )
    return left + " Alder. \u201cStop!\u201d she cried.", len(left)


def _gate_book():
    """Synthetic English book separating False (3), True (5) and native (6) at 12k/8192."""
    return "\n\n".join(
        f"Mira visited gate {i}. "
        + "The river rose above the stone bridge before the fox came back. " * 6
        for i in range(78)
    ).strip()


def _cjk_quoted_book():
    """Synthetic Chinese book with quoted modifiers triggering Step 1 LLM calls in Auto."""
    return "\n\n".join(
        f"\u7b2c{i}\u6bb5\u201c\u706f\u5f71\u201d\u6cbf\u7740\u6cb3\u5cb8\u5411\u524d\u8d70\u8fc7\u6728\u6865\u3002"
        f"\u8fdc\u5904\u4f20\u6765\u949f\u58f0\uff0c\u4ed6\u770b\u7740\u6c34\u9762\uff0c\u98ce\u5439\u8fc7\u5b89\u9759\u7684\u6811\u6797\u3002"
        f"\u884c\u4eba\u505c\u4e0b\u811a\u6b65\u542c\u4e86\u4e00\u4f1a\u513f\uff0c\u53c8\u7ee7\u7eed\u6cbf\u7740\u77f3\u9636\u5f80\u5c71\u4e0a\u8d70\u53bb\u3002"
        for i in range(180)
    )


def _exact_regions(chunk):
    out = []
    for para in chunk.split("\n\n"):
        if not para.strip():
            continue
        rows = [
            {"type": row["type"], "text": row["text"]}
            for row in split_outer_quote_regions(para)
            if row.get("text", "").strip()
        ]
        out.extend(rows or [{"type": "NARRATOR", "text": para}])
    return out or [{"type": "NARRATOR", "text": chunk}]


def _iter_schema_nodes(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _iter_schema_nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_schema_nodes(item)


def _scripted_client():
    """Scripted OpenAI-compatible client answering Pass 1, 2 and 3 verbatim."""
    sent_chunks = []

    def create(**kwargs):
        messages = kwargs.get("messages") or []
        user_content = str(messages[-1].get("content", "")) if messages else ""
        response_format = kwargs.get("response_format")
        source_match = re.search(r"SOURCE TEXT:\s*(.*)", user_content, re.DOTALL)
        if source_match is not None:
            chunk = source_match.group(1).strip()
            sent_chunks.append(chunk)
            payload = _exact_regions(chunk)
        elif response_format is None:
            batch = json.loads(user_content[user_content.index("["):])
            payload = [{"n": entry["n"], "instruct": "Neutral."} for entry in batch]
        else:
            answer = {}
            for node in _iter_schema_nodes(response_format["json_schema"]["schema"]):
                properties = node.get("properties") if isinstance(node, dict) else None
                if not properties or "n" not in properties:
                    continue
                speaker = properties.get("speaker")
                instruct = properties.get("instruct")
                for index in properties["n"].get("enum") or []:
                    if speaker is not None:
                        answer[index] = {
                            "n": index,
                            "speaker": speaker.get("const") or "UNKNOWN",
                        }
                    elif instruct is not None:
                        answer[index] = {"n": index, "instruct": "Neutral."}
            payload = [answer[index] for index in sorted(answer)]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(payload, ensure_ascii=False),
                        reasoning_content=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client, sent_chunks


def _norm_ws(text):
    return " ".join(text.split())


def _norm_cjk_chars(text):
    return re.sub(r"[\s\u201c\u201d]+", "", text)


def _default_fp_settings():
    return {
        "attribute_batch_size": tp.BATCH_SIZE,
        "attribute_context_chars": 0,
        "attribute_target_chars": 0,
        "instruct_target_chars": 0,
        "instruct_context_chars": 0,
    }


def _write_config(root, *, context_length=8192, max_tokens=8192, chunk_size=12000,
                  segmentation="llm", quoted_must_be_spoken=True,
                  unquoted_must_be_narrator=True, profile_output_ceiling=None):
    llm_local = {
        "model_name": "fixture-model",
        "base_url": "http://localhost:1234/v1",
        "context_length": context_length,
        "retry_initial_delay_seconds": 0,
        "retry_multiplier": 1,
        "retry_max_delay_seconds": 0.01,
        "retry_jitter": 0,
    }
    if profile_output_ceiling is not None:
        llm_local["max_output_tokens"] = profile_output_ceiling
    cfg = {
        "llm_mode": "local",
        "llm_local": llm_local,
        "generation": {
            "max_tokens": max_tokens,
            "three_pass_chunk_size": chunk_size,
            "three_pass_segmentation": segmentation,
            "three_pass_quoted_must_be_spoken": quoted_must_be_spoken,
            "three_pass_unquoted_must_be_narrator": unquoted_must_be_narrator,
            "three_pass_attribute_context_chars": 0,
            "three_pass_delivery_direction": "off",
        },
    }
    atomic_json_write(cfg, root / "config.json", allow_nonatomic_fallback=False)
    return cfg


class CanonicalSpecDefaultsTests(unittest.TestCase):
    """#3454: canonical_spec defaults, explicit round-trips and digest sensitivity."""

    def test_canonical_spec_defaults_are_false_and_round_trip(self):
        sig = inspect.signature(run_spec.canonical_spec)
        self.assertIs(False, sig.parameters["legacy_runtime"].default)
        self.assertIs(False, sig.parameters["relocate_source_cuts"].default)
        self.assertIs(True, sig.parameters["count_unspaced_scripts"].default)

        book = _gate_book()
        params = LLMGenParams(
            context_length=8192, max_tokens=8192, segmentation="llm",
            literal_source_preserving=False,
        )
        options = {"literal_source_preserving": True}
        common = dict(
            prepared_text=book, model_name="fixture-model", chunk_size=12000,
            params=params, options=options, settings={"chunk_size": 12000},
        )
        default_bundle = run_spec.canonical_spec(**common)
        explicit_false = run_spec.canonical_spec(
            legacy_runtime=False, relocate_source_cuts=False, **common,
        )
        legacy_true = run_spec.canonical_spec(
            legacy_runtime=True, relocate_source_cuts=False, **common,
        )
        relocate_true = run_spec.canonical_spec(
            legacy_runtime=False, relocate_source_cuts=True, **common,
        )
        both_true = run_spec.canonical_spec(
            legacy_runtime=True, relocate_source_cuts=True, **common,
        )
        legacy_plan = run_spec.canonical_spec(
            relocate_source_cuts=tp.LEGACY_CUT_PLAN, **common,
        )
        native_auto = run_spec.canonical_spec(
            relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN, **common,
        )

        # Default omitted equals explicit (False, False) in full structure and digest.
        self.assertEqual(explicit_false, default_bundle)
        self.assertEqual(
            run_spec.spec_digest(explicit_false["spec"]),
            run_spec.spec_digest(default_bundle["spec"]),
        )
        default_spec = default_bundle["spec"]
        self.assertNotIn("legacy_runtime", default_spec)
        self.assertNotIn("relocate_source_cuts", default_spec)
        self.assertNotIn(tp.NATIVE_CUT_PLAN_KEY, default_spec)
        self.assertNotIn("auto_quote_policy", default_spec)
        self.assertIs(False, default_spec.get("params", {}).get("literal_source_preserving"))
        expected_unrelocated = split_into_chunk_records(
            book, max_size=12000, relocate_source_cuts=False,
            allow_split=False, verify_relocated_seams=False,
        )
        self.assertEqual(expected_unrelocated, default_bundle["chunk_records"])
        self.assertEqual(3, default_bundle["chunk_count"])

        # Explicit True values emit their fields, update layout/options, and change digests.
        self.assertIs(True, legacy_true["spec"].get("legacy_runtime"))
        self.assertEqual(default_bundle["chunk_records"], legacy_true["chunk_records"])
        self.assertEqual(
            tp.CONTEXT_BINARY_RANK_CUT_PLAN,
            relocate_true["spec"].get("relocate_source_cuts"),
        )
        self.assertIs(True, relocate_true["spec"].get("params", {}).get("literal_source_preserving"))
        self.assertEqual(5, relocate_true["chunk_count"])
        self.assertNotEqual(default_bundle["chunk_records"], relocate_true["chunk_records"])
        self.assertIs(True, both_true["spec"].get("legacy_runtime"))
        self.assertEqual(
            tp.CONTEXT_BINARY_RANK_CUT_PLAN,
            both_true["spec"].get("relocate_source_cuts"),
        )

        digests = [
            run_spec.spec_digest(bundle["spec"])
            for bundle in (default_bundle, legacy_true, relocate_true, both_true)
        ]
        self.assertEqual(4, len(set(digests)))

        # Historical LEGACY_CUT_PLAN and NATIVE_QUOTE_PLANS must not override literal_source_preserving.
        self.assertIs(True, legacy_plan["spec"].get("relocate_source_cuts"))
        self.assertIs(False, legacy_plan["spec"].get("params", {}).get("literal_source_preserving"))
        self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, native_auto["spec"].get("auto_quote_policy"))
        self.assertIs(False, native_auto["spec"].get("params", {}).get("literal_source_preserving"))

        # Rank relocation book confirms default False splits 'Rev. Alder.' while True keeps it.
        rank_book, rank_size = _rank_book()
        rank_params = LLMGenParams(context_length=32768, max_tokens=8192, segmentation="llm")
        rank_default = run_spec.canonical_spec(
            prepared_text=rank_book, model_name="fixture-model", chunk_size=rank_size,
            params=rank_params, options={}, settings={},
        )
        rank_true = run_spec.canonical_spec(
            prepared_text=rank_book, model_name="fixture-model", chunk_size=rank_size,
            params=rank_params, options={}, settings={}, relocate_source_cuts=True,
        )
        rank_none = run_spec.canonical_spec(
            prepared_text=rank_book, model_name="fixture-model", chunk_size=rank_size,
            params=rank_params, options={}, settings={}, relocate_source_cuts=None,
        )
        self.assertTrue(rank_default["chunk_records"][0]["text"].endswith("Rev."))
        self.assertIn("Rev. Alder.", rank_true["chunk_records"][1]["text"])
        self.assertEqual(rank_default["chunk_records"], rank_none["chunk_records"])
        self.assertNotIn("relocate_source_cuts", rank_none["spec"])

        # Unspaced CJK book confirms default count_unspaced_scripts=True persists OUTPUT_ESTIMATE_KEY.
        cjk = _cjk_quoted_book()
        cjk_params = LLMGenParams(
            context_length=32768, max_tokens=4096, hard_max_tokens=4096,
            segmentation="auto", auto_quote_roles=True,
        )
        cjk_default = run_spec.canonical_spec(
            prepared_text=cjk, model_name="fixture-model", chunk_size=40000,
            params=cjk_params, options={}, settings={},
            relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
        )
        cjk_old = run_spec.canonical_spec(
            prepared_text=cjk, model_name="fixture-model", chunk_size=40000,
            params=cjk_params, options={}, settings={},
            relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN, count_unspaced_scripts=False,
        )
        self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE, cjk_default["spec"].get(tp.OUTPUT_ESTIMATE_KEY))
        self.assertNotIn(tp.OUTPUT_ESTIMATE_KEY, cjk_old["spec"])
        self.assertEqual((5, 3), (cjk_default["chunk_count"], cjk_old["chunk_count"]))
        self.assertNotEqual(
            run_spec.spec_digest(cjk_default["spec"]),
            run_spec.spec_digest(cjk_old["spec"]),
        )


class ThreePassGenerateCutPlanPlumbingTests(unittest.TestCase):
    """#3454: real cut-plan plumbing through three_pass_generate planners, worker and CLI."""

    def test_segment_chunk_records_and_internal_planner_honor_relocate_source_cuts(self):
        book = _gate_book()
        tight_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        self.assertEqual(3, len(tp.get_segment_chunk_records(book, 12000, tight_params, relocate_source_cuts=False)))
        self.assertEqual(5, len(tp.get_segment_chunk_records(book, 12000, tight_params, relocate_source_cuts=True)))
        self.assertEqual(
            3,
            len(tp.get_segment_chunk_records(
                book, 12000, tight_params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN
            )),
        )
        self.assertEqual(
            6,
            len(tp.get_segment_chunk_records(
                book, 12000, tight_params, relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN
            )),
        )

        rank_book, rank_size = _rank_book()
        wide_params = LLMGenParams(context_length=32768, max_tokens=8192, segmentation="llm")
        unrelocated = tp.get_segment_chunk_records(rank_book, rank_size, wide_params, relocate_source_cuts=False)
        relocated = tp.get_segment_chunk_records(rank_book, rank_size, wide_params, relocate_source_cuts=True)
        saved_rank = tp.get_segment_chunk_records(
            rank_book, rank_size, wide_params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN
        )
        legacy_rank = tp.get_segment_chunk_records(
            rank_book, rank_size, wide_params, relocate_source_cuts=tp.LEGACY_CUT_PLAN
        )
        native_ctx = tp.get_segment_chunk_records(
            rank_book, rank_size, wide_params, relocate_source_cuts=tp.NATIVE_CONTEXT_CUT_PLAN
        )
        self.assertTrue(unrelocated[0]["text"].endswith("Rev."))
        self.assertIn("Rev. Alder.", relocated[1]["text"])
        self.assertEqual(relocated, saved_rank)
        self.assertIn("Rev. Alder.", legacy_rank[1]["text"])
        # Native context plans must keep original cuts instead of relocating 'Rev. Alder.'.
        self.assertTrue(native_ctx[0]["text"].endswith("Rev."))

    def test_quote_plan_and_preflight_forward_relocate_source_cuts(self):
        rank_book, rank_size = _rank_book()
        wide_params = LLMGenParams(context_length=32768, max_tokens=8192, segmentation="llm")
        base_settings = {"chunk_size": rank_size, "segmentation": "llm", "max_tokens": 4096,
                         "segment_output_ratio": 3.0}

        # Omitted relocate_source_cuts defaults to True (relocated).
        default_chunks, _, _, _ = tp._get_three_pass_quote_plan(rank_book, base_settings, wide_params)
        true_chunks, _, _, _ = tp._get_three_pass_quote_plan(
            rank_book, {**base_settings, "relocate_source_cuts": True}, wide_params,
        )
        false_chunks, _, _, _ = tp._get_three_pass_quote_plan(
            rank_book, {**base_settings, "relocate_source_cuts": False}, wide_params,
        )
        self.assertIn("Rev. Alder.", default_chunks[1])
        self.assertEqual(true_chunks, default_chunks)
        self.assertTrue(false_chunks[0].endswith("Rev."))

        book = _gate_book()
        tight_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        gate_settings = {"chunk_size": 12000, "segmentation": "llm", "max_tokens": 8192,
                         "segment_output_ratio": 3.0}
        self.assertEqual(
            5, len(tp._get_three_pass_quote_plan(book, {**gate_settings, "relocate_source_cuts": True}, tight_params)[0])
        )
        self.assertEqual(
            3, len(tp._get_three_pass_quote_plan(book, {**gate_settings, "relocate_source_cuts": False}, tight_params)[0])
        )

        # Auto-mode CJK book separates NATIVE_AUTO_QUOTE_PLAN (9), PARSE_AGREEMENT (2), True (8), False (2 / 0 llm).
        cjk = _cjk_quoted_book()
        auto_params = LLMGenParams(
            context_length=4500, max_tokens=4096, hard_max_tokens=4096,
            segmentation="auto", auto_quote_roles=True,
        )
        auto_settings = {
            "chunk_size": 12000, "segmentation": "auto", "max_tokens": 4096,
            "segment_output_ratio": 3.0, "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True, "count_unspaced_scripts": True,
        }
        for plan, expected_chunks, expected_llm in (
            (tp.NATIVE_AUTO_QUOTE_PLAN, 9, 9),
            (tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, 2, 2),
            (True, 8, 8),
            (False, 2, 0),
        ):
            with self.subTest(plan=plan):
                chunks, _, _, _ = tp._get_three_pass_quote_plan(
                    cjk, {**auto_settings, "relocate_source_cuts": plan}, auto_params,
                )
                self.assertEqual(expected_chunks, len(chunks))
                report = tp.build_three_pass_request_preflight(
                    cjk, {**auto_settings, "relocate_source_cuts": plan}, 4500, 1,
                )
                self.assertEqual(expected_chunks, report["segmentation"]["chunks"])
                self.assertEqual(expected_llm, report["segmentation"]["llm_chunks"])

        # Preflight must apply settings["relocate_source_cuts"] onto params.auto_quote_roles
        # for the Step 1 prompt budget (not just inside _get_three_pass_quote_plan).
        auto_off_params = replace(auto_params, auto_quote_roles=False)
        rep_with_plan = tp.build_three_pass_request_preflight(
            cjk, {**auto_settings, "relocate_source_cuts": tp.NATIVE_AUTO_QUOTE_PLAN},
            4500, 1, params=auto_off_params,
        )
        rep_without_key = tp.build_three_pass_request_preflight(
            cjk, auto_settings, 4500, 1, params=auto_off_params,
        )
        seg_with = [r["prompt_tokens"] for r in rep_with_plan["requests"] if r["stage"] == "segment"]
        seg_without = [r["prompt_tokens"] for r in rep_without_key["requests"] if r["stage"] == "segment"]
        self.assertTrue(seg_with and seg_without)
        self.assertGreater(seg_with[0], seg_without[0])

    def test_run_three_pass_forwards_plan_and_receipt_plan_to_worker(self):
        book = _gate_book()
        tight_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        relocated = [r["text"] for r in tp.get_segment_chunk_records(
            book, 12000, tight_params, relocate_source_cuts=True
        )]
        unrelocated = [r["text"] for r in tp.get_segment_chunk_records(
            book, 12000, tight_params, relocate_source_cuts=False
        )]
        self.assertEqual((5, 3), (len(relocated), len(unrelocated)))

        rank_book, rank_size = _rank_book()
        wide_params = LLMGenParams(context_length=32768, max_tokens=8192, segmentation="llm")
        rank_relocated = [r["text"] for r in tp.get_segment_chunk_records(
            rank_book, rank_size, wide_params, relocate_source_cuts=True
        )]
        rank_unrelocated = [r["text"] for r in tp.get_segment_chunk_records(
            rank_book, rank_size, wide_params, relocate_source_cuts=False
        )]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Explicit True vs False without receipt.
            for flag, expected, expected_key in (
                (True, relocated, tp.CONTEXT_BINARY_RANK_CUT_PLAN),
                (False, unrelocated, None),
            ):
                out = root / f"direct_{flag}.json"
                client, sent = _scripted_client()
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.run_three_pass(
                        client, "fixture-model", book, tight_params, 12000,
                        output_path=str(out), relocate_source_cuts=flag,
                    )
                self.assertEqual(expected, sent)
                self.assertEqual(_norm_ws(book), _norm_ws(" ".join(r["text"] for r in rows)))
                cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(out)))
                self.assertEqual(expected_key, cp["fingerprint"].get("relocate_source_cuts"))
                self.assertNotIn(tp.NATIVE_CUT_PLAN_KEY, cp["fingerprint"])

            # Rank book confirms relocation behavior under explicit True vs False.
            client, sent = _scripted_client()
            with contextlib.redirect_stdout(io.StringIO()):
                tp.run_three_pass(
                    client, "fixture-model", rank_book, wide_params, rank_size,
                    relocate_source_cuts=True,
                )
            self.assertEqual(rank_relocated, sent)
            client, sent = _scripted_client()
            with contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, "unresolved_source_cut"):
                tp.run_three_pass(
                    client, "fixture-model", rank_book, wide_params, rank_size,
                    relocate_source_cuts=False,
                )
            self.assertEqual([], sent)

            # Admitted receipt plan overrides conflicting caller relocate_source_cuts argument.
            for receipt_flag, caller_flag, expected in (
                (True, False, relocated),
                (False, True, unrelocated),
            ):
                out = root / f"receipt_{receipt_flag}.json"
                bundle = run_spec.canonical_spec(
                    prepared_text=book, model_name="fixture-model", chunk_size=12000,
                    params=tight_params, options={}, settings={}, relocate_source_cuts=receipt_flag,
                )
                receipt = {
                    "schema": 1,
                    "run_id": "c" * 32,
                    "spec": bundle["spec"],
                    "fingerprint": bundle["fingerprint"],
                    "chunk_count": bundle["chunk_count"],
                    "prepared_text_sha256": hashlib.sha256(book.encode("utf-8")).hexdigest(),
                    "sha256": "d" * 64,
                }
                client, sent = _scripted_client()
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.run_three_pass(
                        client, "fixture-model", book, tight_params, 12000,
                        output_path=str(out), relocate_source_cuts=caller_flag,
                        run_spec_receipt=receipt,
                    )
                self.assertEqual(expected, sent)
                self.assertEqual(_norm_ws(book), _norm_ws(" ".join(r["text"] for r in rows)))

    def _run_cli_main(self, root, source, argv, client, *, context_length=8192):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                patch.object(sys, "argv", argv), \
                patch.object(
                    tp, "ensure_ideal_settings",
                    return_value=(False, {"context_length": context_length, "parallel": 1}, "fixture-model"),
                ), \
                contextlib.redirect_stdout(stdout_buf), \
                contextlib.redirect_stderr(stderr_buf):
            tp.main(client_factory=lambda *_args, **_kwargs: client)
        return stdout_buf.getvalue()

    def _save_real_event_phrase_checkpoint(self, root, source, output):
        """Create a genuine 1-of-3 EVENT_PHRASE_RANK_CUT_PLAN checkpoint via tp.main."""
        real_seg = tp.segment_chunk_adaptively
        seen = 0

        def interrupt_at_2(client, model, chunk, params, **kw):
            nonlocal seen
            if kw.get("resolution_sink") is not None:
                seen += 1
                if seen == 2:
                    raise KeyboardInterrupt
                return _exact_regions(chunk)
            return real_seg(client, model, chunk, params, **kw)

        client0, _ = _scripted_client()
        argv0 = ["three_pass_generate", str(source), "--output", str(output),
                 "--segmentation", "llm", "--chunk-size", "12000"]
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                patch.object(sys, "argv", argv0), \
                patch.object(
                    tp, "ensure_ideal_settings",
                    return_value=(False, {"context_length": 8192, "parallel": 1}, "fixture-model"),
                ), \
                patch.object(tp, "get_fresh_native_cut_plan", return_value=tp.EVENT_PHRASE_RANK_CUT_PLAN), \
                patch.object(tp, "segment_chunk_adaptively", side_effect=interrupt_at_2), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                tp.main(client_factory=lambda *_args, **_kwargs: client0)
            except KeyboardInterrupt:
                pass
        cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(output)))
        self.assertEqual(1, cp["chunks_done"])
        self.assertEqual(tp.EVENT_PHRASE_RANK_CUT_PLAN, cp["fingerprint"].get("relocate_source_cuts"))

    def test_cli_main_forwards_relocate_flag_receipt_plan_and_saved_checkpoint_plan(self):
        book = _gate_book()
        tight_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        relocated = [r["text"] for r in tp.get_segment_chunk_records(
            book, 12000, tight_params, relocate_source_cuts=True
        )]
        unrelocated = [r["text"] for r in tp.get_segment_chunk_records(
            book, 12000, tight_params, relocate_source_cuts=False
        )]
        self.assertEqual((5, 3), (len(relocated), len(unrelocated)))

        # (a) CLI --relocate-source-cuts without receipt sends 5 relocated chunks.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_config(root)
            source, output = root / "book.txt", root / "out.json"
            source.write_text(book, encoding="utf-8")
            client, sent = _scripted_client()
            argv = ["three_pass_generate", str(source), "--output", str(output),
                    "--segmentation", "llm", "--chunk-size", "12000", "--relocate-source-cuts"]
            self._run_cli_main(root, source, argv, client)
            self.assertEqual(relocated, sent)

        # (b) & (c) Admitted --run-spec-receipt overrides absent or conflicting --relocate-source-cuts.
        for receipt_flag, pass_cli_flag, expected in (
            (True, False, relocated),
            (False, True, unrelocated),
        ):
            with self.subTest(receipt_flag=receipt_flag, pass_cli_flag=pass_cli_flag), \
                    tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = _write_config(root)
                source, output = root / "book.txt", root / "annotated_script.json"
                source.write_text(book, encoding="utf-8")
                params = tp.get_three_pass_run_params(cfg, {"context_length": 8192})
                bundle = run_spec.canonical_spec(
                    prepared_text=book, model_name="fixture-model", chunk_size=12000,
                    params=params, options={}, settings=tp.resolve_three_pass_generation_settings(cfg),
                    llm_profile=cfg["llm_local"], relocate_source_cuts=receipt_flag,
                    provider_request_sha256=run_spec.get_provider_request_digest(cfg["llm_local"], None),
                )
                source_sha = hashlib.sha256(book.encode("utf-8")).hexdigest()
                receipt = run_spec_receipt.build_receipt(
                    book_token="tok-cli",
                    source_path=str(source),
                    source_sha256=source_sha,
                    prepared_sha256=source_sha,
                    options={
                        "strip_front_matter": True,
                        "first_person_narrator": None,
                        "cast_sha256": None,
                    },
                    settings={"digest": run_spec.spec_digest(bundle["spec"])},
                    fingerprint=bundle["fingerprint"],
                    chunk_count=bundle["chunk_count"],
                    run_id="a" * 32,
                    spec=bundle["spec"],
                )
                receipt_path = root / "receipt.json"
                receipt_path.write_bytes(run_spec_receipt.receipt_bytes(receipt))
                client, sent = _scripted_client()
                argv = ["three_pass_generate", str(source), "--segmentation", "llm",
                        "--chunk-size", "12000", "--run-spec-receipt", str(receipt_path),
                        "--run-spec-digest", receipt["sha256"]]
                if pass_cli_flag:
                    argv.append("--relocate-source-cuts")
                cli_stdout = self._run_cli_main(root, source, argv, client)
                self.assertIn(f"Plan: Step 1 ~ {len(expected)} chunks", cli_stdout)
                self.assertEqual(expected, sent)

        # (d) Explicit --output without receipt reads saved EVENT_PHRASE_RANK_CUT_PLAN checkpoint.
        with self.subTest(case="explicit_output_saved_plan"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _write_config(root)
            source, output = root / "book.txt", root / "out.json"
            source.write_text(book, encoding="utf-8")
            params = tp.get_three_pass_run_params(cfg, {"context_length": 8192})
            saved_recs = tp.get_segment_chunk_records(
                book, 12000, params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN
            )
            self.assertEqual(3, len(saved_recs))
            self._save_real_event_phrase_checkpoint(root, source, output)
            client, sent = _scripted_client()
            argv = ["three_pass_generate", str(source), "--output", str(output),
                    "--segmentation", "llm", "--chunk-size", "12000"]
            self._run_cli_main(root, source, argv, client)
            self.assertEqual([r["text"] for r in saved_recs[1:]], sent)

        # (e) App-run branch (--active-book-token, no receipt, no --relocate-source-cuts) reads saved plan.
        with self.subTest(case="active_book_token_saved_plan"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _write_config(root)
            source, output = root / "book.txt", root / "annotated_script.json"
            source.write_text(book, encoding="utf-8")
            params = tp.get_three_pass_run_params(cfg, {"context_length": 8192})
            saved_recs = tp.get_segment_chunk_records(
                book, 12000, params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN
            )
            self._save_real_event_phrase_checkpoint(root, source, output)
            atomic_json_write(
                {"input_file_path": str(source)},
                root / "state.json",
                allow_nonatomic_fallback=False,
            )
            selection = capture_generation_selection(str(root), str(source))
            atomic_json_write(
                {
                    "input_file_path": str(source),
                    "script_generation_input_file": str(source),
                    "script_generation_options": {
                        "strip_front_matter": True,
                        "first_person_narrator": None,
                        "cast_sha256": None,
                    },
                    "script_generation_selection": selection,
                    "script_generation_base_sha256": None,
                    "script_generation_run_id": "f" * 32,
                },
                root / "state.json",
                allow_nonatomic_fallback=False,
            )
            client, sent = _scripted_client()
            argv = [
                "three_pass_generate", str(source), "--segmentation", "llm", "--chunk-size", "12000",
                "--active-book-token", _digest(selection["book_token"]),
                "--active-source-sha256", _digest(selection["source_sha256"]),
                "--active-run-id", "f" * 32,
            ]
            self._run_cli_main(root, source, argv, client)
            self.assertEqual([r["text"] for r in saved_recs[1:]], sent)


class ScriptRouterCutPlanPlumbingTests(unittest.TestCase):
    """#3454: cut-plan plumbing inside app/routers/script.py."""

    def test_build_generate_script_command_includes_relocate_flag_only_with_output(self):
        with_out = script.build_generate_script_command("/tmp/book.txt", output_path="/tmp/out.json")
        without_out = script.build_generate_script_command("/tmp/book.txt", output_path=None)
        self.assertIn("--relocate-source-cuts", with_out)
        self.assertNotIn("--relocate-source-cuts", without_out)

    def test_admitted_chunk_records_forwards_spec_plan(self):
        book = _gate_book()
        tight_params = LLMGenParams(context_length=8192, max_tokens=8192, segmentation="llm")
        for plan, expected_count in (
            (tp.CONTEXT_BINARY_RANK_CUT_PLAN, 5),
            (False, 3),
            (tp.NATIVE_CONTEXT_CUT_PLAN, 6),
        ):
            with self.subTest(plan=plan):
                spec = {
                    "params": vars(tight_params),
                    "chunk_size": 12000,
                    **tp.get_saved_plan_fields(plan, params=tight_params),
                }
                records = script._get_admitted_chunk_records(book, spec)
                self.assertEqual(expected_count, len(records))

        rank_book, rank_size = _rank_book()
        wide_params = LLMGenParams(context_length=32768, max_tokens=8192, segmentation="llm")
        reloc_spec = {
            "params": vars(wide_params),
            "chunk_size": rank_size,
            **tp.get_saved_plan_fields(tp.EVENT_PHRASE_RANK_CUT_PLAN, params=wide_params),
        }
        plain_spec = {"params": vars(wide_params), "chunk_size": rank_size}
        self.assertIn("Rev. Alder.", script._get_admitted_chunk_records(rank_book, reloc_spec)[1]["text"])
        self.assertTrue(script._get_admitted_chunk_records(rank_book, plain_spec)[0]["text"].endswith("Rev."))

    def test_resolve_authoritative_run_spec_forwards_plan_across_all_branches(self):
        book = _gate_book()
        rank_book, rank_size = _rank_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text(book, encoding="utf-8")
            _write_config(root, context_length=8192, max_tokens=8192, chunk_size=12000, segmentation="llm")
            captured = {
                "book_token": "tok-1",
                "source_sha256": hashlib.sha256(book.encode("utf-8")).hexdigest(),
            }
            options = {"strip_front_matter": True, "first_person_narrator": None}
            with patch.object(script, "DATA_DIR", str(root)), \
                    patch.object(script, "CONFIG_PATH", str(root / "config.json")), \
                    patch.object(script, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch.object(script, "get_active_reasoning_effort", return_value=None), \
                    patch.object(script, "get_planned_request_context", return_value={"known": True, "context": 8192}):
                # (a) Fresh admission defaults to relocated plan (5 chunks).
                fresh = script.resolve_authoritative_run_spec(
                    book, str(source), options, captured, "1" * 32,
                )
                self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, fresh["spec"].get("relocate_source_cuts"))
                self.assertEqual(5, fresh["chunk_count"])

                # (b) Saved receipt with unrelocated plan (3 chunks) is preserved.
                saved_false = script.resolve_authoritative_run_spec(
                    book, str(source), options, captured, "2" * 32,
                    saved_receipt={
                        "spec": {
                            "params": {"context_length": 8192},
                            "relocate_source_cuts": False,
                        },
                        "fingerprint": fresh["fingerprint"],
                    },
                )
                self.assertNotIn("relocate_source_cuts", saved_false["spec"])
                self.assertEqual(3, saved_false["chunk_count"])

                # (c) Saved receipt overrides native_plan even when legacy_runtime=True.
                saved_wins = script.resolve_authoritative_run_spec(
                    book, str(source), options, captured, "3" * 32,
                    legacy_runtime=True, native_plan=False,
                    saved_receipt={
                        "spec": {
                            "params": {"context_length": 8192},
                            "relocate_source_cuts": tp.CONTEXT_BINARY_RANK_CUT_PLAN,
                        },
                        "fingerprint": fresh["fingerprint"],
                    },
                )
                self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, saved_wins["spec"].get("relocate_source_cuts"))
                self.assertEqual(5, saved_wins["chunk_count"])
                self.assertIs(True, saved_wins["spec"].get("legacy_runtime"))

            # (d) & (e) legacy_runtime=True and legacy_layout=True honor native_plan.
            _write_config(root, context_length=32768, max_tokens=8192, chunk_size=rank_size, segmentation="llm")
            rank_source = root / "rank.txt"
            rank_source.write_text(rank_book, encoding="utf-8")
            rank_captured = {
                "book_token": "tok-rank",
                "source_sha256": hashlib.sha256(rank_book.encode("utf-8")).hexdigest(),
            }
            with patch.object(script, "DATA_DIR", str(root)), \
                    patch.object(script, "CONFIG_PATH", str(root / "config.json")), \
                    patch.object(script, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch.object(script, "get_active_reasoning_effort", return_value=None), \
                    patch.object(script, "get_planned_request_context", return_value={"known": True, "context": 32768}):
                for kw in (
                    {"legacy_runtime": True, "legacy_layout": False},
                    {"legacy_runtime": False, "legacy_layout": True},
                ):
                    with self.subTest(**kw):
                        resolved = script.resolve_authoritative_run_spec(
                            rank_book, str(rank_source), options, rank_captured, "4" * 32,
                            native_plan=tp.EVENT_PHRASE_RANK_CUT_PLAN, **kw,
                        )
                        self.assertEqual(
                            tp.EVENT_PHRASE_RANK_CUT_PLAN,
                            resolved["spec"].get("relocate_source_cuts"),
                        )
                        admitted_recs = script._get_admitted_chunk_records(rank_book, resolved["spec"])
                        self.assertEqual(
                            tp.get_segment_chunk_digests(admitted_recs),
                            resolved["spec"].get("chunk_digests"),
                        )
                        self.assertIn("Rev. Alder.", admitted_recs[1]["text"])

    def test_batch_script_sizing_forwards_fresh_and_saved_plan(self):
        cjk = _cjk_quoted_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _write_config(
                root, context_length=4500, max_tokens=4096, chunk_size=12000, segmentation="auto",
                profile_output_ceiling=16384,
            )
            settings = script.get_script_sizing_settings(cfg)
            output = root / "batch.json"
            job = {"filename": "book.txt", "output_path": str(output)}

            with patch.object(script, "DATA_DIR", str(root)):
                fresh_report, fresh_identity = script.get_batch_script_sizing(
                    job, cjk, settings, 4500, None, None,
                )
            self.assertEqual(8, fresh_report["segmentation"]["chunks"])
            self.assertEqual(8, fresh_report["segmentation"]["llm_chunks"])
            self.assertEqual(
                script.get_batch_script_sizing_identity(
                    cjk, {**settings, "relocate_source_cuts": True}, None, 4500,
                ),
                fresh_identity,
            )
            self.assertNotEqual(
                script.get_batch_script_sizing_identity(cjk, settings, None, 4500),
                fresh_identity,
            )

            # Save a PARSE_AGREEMENT_NATIVE_QUOTE_PLAN checkpoint (2 chunks vs 8 fresh, 9 NATIVE_AUTO).
            params = tp.get_three_pass_run_params(cfg, {"context_length": 4500})
            saved_recs = tp.get_segment_chunk_records(
                cjk, 12000, params, relocate_source_cuts=tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN,
                count_unspaced_scripts=False,
            )
            fp = {
                **tp.get_native_three_pass_fingerprint(
                    cjk, "fixture-model", 12000, replace(params, auto_quote_roles=True),
                    _default_fp_settings(), keep_scope="line", endpoint="http://localhost:1234/v1",
                ),
                **tp.get_saved_plan_fields(tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, params=params),
            }
            tp._save_three_pass_checkpoint(
                str(output), fp, "segment", _exact_regions(saved_recs[0]["text"]),
                1, [], [], ["clean"],
            )
            with patch.object(script, "DATA_DIR", str(root)):
                saved_report, _ = script.get_batch_script_sizing(
                    job, cjk, settings, 4500, None, None,
                )
            self.assertEqual(2, saved_report["segmentation"]["chunks"])
            self.assertEqual(2, saved_report["segmentation"]["llm_chunks"])


class ResumeSizingPrecedenceTests(unittest.TestCase):
    """#3455: single-run resume sizing prefers run receipt over checkpoint and falls back cleanly."""

    def test_get_resume_sizing_settings_receipt_precedence_and_checkpoint_fallback(self):
        base = {"chunk_size": 12000}
        receipt_binary = {
            "spec": {
                "relocate_source_cuts": tp.BINARY_TAIL_RANK_CUT_PLAN,
                tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE,
            }
        }
        receipt_false = {"spec": {"relocate_source_cuts": False}}
        cp_event = {
            "chunks_done": 1,
            "fingerprint": {"relocate_source_cuts": tp.EVENT_PHRASE_RANK_CUT_PLAN},
        }
        cp_binary = {
            "chunks_done": 1,
            "fingerprint": {
                "relocate_source_cuts": tp.BINARY_TAIL_RANK_CUT_PLAN,
                tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE,
            },
        }
        cp_parse_auto = {
            "chunks_done": 1,
            "fingerprint": {"auto_quote_policy": tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN},
        }

        cases = (
            ("receipt_binary_beats_cp_event", receipt_binary, cp_event, tp.BINARY_TAIL_RANK_CUT_PLAN, True),
            ("receipt_false_beats_cp_binary", receipt_false, cp_binary, False, False),
            ("cp_binary_fallback", None, cp_binary, tp.BINARY_TAIL_RANK_CUT_PLAN, True),
            ("cp_parse_auto_fallback", None, cp_parse_auto, tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, False),
            ("both_none", None, None, False, False),
        )
        for label, receipt, cp, exp_plan, exp_cu in cases:
            with self.subTest(label=label):
                sized = script.get_resume_sizing_settings(base, receipt, cp)
                self.assertEqual(
                    {"chunk_size": 12000, "relocate_source_cuts": exp_plan,
                     "count_unspaced_scripts": exp_cu},
                    sized,
                )

        # Unknown estimate and unknown auto_quote_policy fail loudly with AppError(409).
        with self.assertRaises(script.AppError) as est_err:
            script.get_resume_sizing_settings(
                base, None, {"fingerprint": {tp.OUTPUT_ESTIMATE_KEY: "unspaced_v9"}},
            )
        self.assertEqual(409, est_err.exception.status_code)
        with self.assertRaises(script.AppError) as plan_err:
            script.get_resume_sizing_settings(
                base, None, {"fingerprint": {"auto_quote_policy": "unknown_policy"}},
            )
        self.assertEqual(409, plan_err.exception.status_code)

    def _run_start_script_gen_sizing_probe(self, cjk, *, receipt_plan, receipt_cu, cp_plan, cp_cu,
                                           write_receipt, valid_selection=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text(cjk, encoding="utf-8")
            script_path = root / "annotated_script.json"
            cfg = _write_config(
                root, context_length=4500, max_tokens=4096, chunk_size=12000, segmentation="auto",
                profile_output_ceiling=16384,
            )
            params = tp.get_three_pass_run_params(cfg, {"context_length": 4500})
            cp_recs = tp.get_segment_chunk_records(
                cjk, 12000, params, relocate_source_cuts=cp_plan, count_unspaced_scripts=cp_cu,
            )
            cp_fp = {
                **tp.get_native_three_pass_fingerprint(
                    cjk, "fixture-model", 12000, replace(params, auto_quote_roles=True),
                    _default_fp_settings(), keep_scope="line", endpoint="http://localhost:1234/v1",
                ),
                **tp.get_saved_plan_fields(cp_plan, params=params),
                **tp.get_output_estimate_fields(cp_cu, cjk),
            }
            tp._save_three_pass_checkpoint(
                str(script_path), cp_fp, "segment",
                _exact_regions(cp_recs[0]["text"]),
                1, [], [], ["clean"],
            )
            state = {"input_file_path": str(source)}
            if valid_selection:
                atomic_json_write(state, root / "state.json", allow_nonatomic_fallback=False)
                selection = capture_generation_selection(str(root), str(source))
                state.update({
                    "script_generation_input_file": str(source),
                    "script_generation_selection": selection,
                    "script_generation_base_sha256": None,
                })
            if write_receipt:
                spec_fields = {
                    **tp.get_saved_plan_fields(receipt_plan, params=params),
                    **tp.get_output_estimate_fields(receipt_cu, cjk),
                }
                source_sha = hashlib.sha256(cjk.encode("utf-8")).hexdigest()
                spec = {"params": {"context_length": 4500}, **spec_fields}
                real_receipt = run_spec_receipt.build_receipt(
                    book_token="tok-probe",
                    source_path=str(source),
                    source_sha256=source_sha,
                    prepared_sha256=source_sha,
                    options={"strip_front_matter": True, "first_person_narrator": None, "cast_sha256": None},
                    settings={"digest": run_spec.spec_digest(spec)},
                    fingerprint=cp_fp,
                    chunk_count=1,
                    run_id="a" * 32,
                    spec=spec,
                )
                Path(run_spec_receipt.receipt_path(root)).write_bytes(
                    run_spec_receipt.receipt_bytes(real_receipt)
                )
                state[run_spec_receipt.STATE_DIGEST] = real_receipt["sha256"]
            atomic_json_write(state, root / "state.json", allow_nonatomic_fallback=False)
            seen = []
            scheduled = []
            real_preflight = tp.build_three_pass_request_preflight

            def spy_preflight(*args, **kwargs):
                report = real_preflight(*args, **kwargs)
                seen.append((dict(args[1]), report))
                return report

            def reserve(*_args, **_kwargs):
                core._task_claims["script"] = {"id": "c" * 32, "phase": "pending"}
                return "c" * 32

            def register(*args, **_kwargs):
                scheduled.append(args)
                claim = core._task_claims.get("script")
                if isinstance(claim, dict):
                    claim["phase"] = "done"

            states = {name: dict(value, running=False) for name, value in core.process_state.items()}
            api = FastAPI()
            api.add_exception_handler(core.AppError, core.handle_app_error)
            api.include_router(script.router)
            with patch.object(script, "DATA_DIR", str(root)), \
                    patch.object(script, "SCRIPT_PATH", str(script_path)), \
                    patch.object(script, "CONFIG_PATH", str(root / "config.json")), \
                    patch.object(script, "process_state", states), \
                    patch.object(core, "process_state", states), \
                    patch.object(script, "check_global_gpu_lock"), \
                    patch.object(script, "get_active_reasoning_effort", return_value=None), \
                    patch.object(script, "get_planned_request_context",
                                 return_value={"known": True, "context": 4500}), \
                    patch.object(script, "reserve_background_task", side_effect=reserve), \
                    patch.object(script, "register_claimed_background_task", side_effect=register), \
                    patch.object(core, "_task_claims", {}), \
                    patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=None), \
                    patch.object(script, "build_three_pass_request_preflight", side_effect=spy_preflight):
                response = TestClient(api).post("/api/generate_script")
            return seen, response, scheduled

    def test_start_script_generation_resume_sizing_prefers_receipt_and_falls_back_to_checkpoint(self):
        cjk = _cjk_quoted_book()

        # (a) Receipt (PARSE_AGREEMENT, cu=False -> 2 chunks) beats checkpoint (NATIVE_AUTO, cu=True -> 9 chunks).
        # The deliberate receipt-vs-checkpoint conflict is refused with HTTP 409 downstream.
        seen, response, scheduled = self._run_start_script_gen_sizing_probe(
            cjk,
            receipt_plan=tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, receipt_cu=False,
            cp_plan=tp.NATIVE_AUTO_QUOTE_PLAN, cp_cu=True,
            write_receipt=True,
        )
        self.assertEqual(1, len(seen))
        settings, report = seen[0]
        self.assertIs(True, settings.get("saved_layout"))
        self.assertEqual(tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, settings.get("relocate_source_cuts"))
        self.assertIs(False, settings.get("count_unspaced_scripts"))
        self.assertEqual(2, report["segmentation"]["chunks"])
        self.assertIs(False, report["exceeds_output_ceiling"])
        self.assertEqual(409, response.status_code)
        self.assertEqual([], scheduled)

        # (b) Reversed: Receipt (NATIVE_AUTO, cu=True -> 9 chunks) beats checkpoint (PARSE_AGREEMENT, cu=False -> 2 chunks).
        seen, response, scheduled = self._run_start_script_gen_sizing_probe(
            cjk,
            receipt_plan=tp.NATIVE_AUTO_QUOTE_PLAN, receipt_cu=True,
            cp_plan=tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, cp_cu=False,
            write_receipt=True,
        )
        self.assertEqual(1, len(seen))
        settings, report = seen[0]
        self.assertIs(True, settings.get("saved_layout"))
        self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, settings.get("relocate_source_cuts"))
        self.assertIs(True, settings.get("count_unspaced_scripts"))
        self.assertEqual(9, report["segmentation"]["chunks"])
        self.assertEqual(409, response.status_code)
        self.assertEqual([], scheduled)

        # (c) No receipt: checkpoint (PARSE_AGREEMENT, cu=True -> 2 chunks, exceeds ceiling -> HTTP 400).
        seen, response, scheduled = self._run_start_script_gen_sizing_probe(
            cjk,
            receipt_plan=None, receipt_cu=False,
            cp_plan=tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, cp_cu=True,
            write_receipt=False,
        )
        self.assertEqual(1, len(seen))
        settings, report = seen[0]
        self.assertIs(True, settings.get("saved_layout"))
        self.assertEqual(tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, settings.get("relocate_source_cuts"))
        self.assertIs(True, settings.get("count_unspaced_scripts"))
        self.assertEqual(2, report["segmentation"]["chunks"])
        self.assertIs(True, report["exceeds_output_ceiling"])
        self.assertEqual(400, response.status_code)
        self.assertEqual([], scheduled)

        # (d) No receipt: checkpoint (NATIVE_AUTO, cu=True -> 9 chunks vs fresh 8) admits cleanly (HTTP 200).
        seen, response, scheduled = self._run_start_script_gen_sizing_probe(
            cjk,
            receipt_plan=None, receipt_cu=False,
            cp_plan=tp.NATIVE_AUTO_QUOTE_PLAN, cp_cu=True,
            write_receipt=False, valid_selection=True,
        )
        self.assertEqual(1, len(seen))
        settings, report = seen[0]
        self.assertIs(True, settings.get("saved_layout"))
        self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, settings.get("relocate_source_cuts"))
        self.assertIs(True, settings.get("count_unspaced_scripts"))
        self.assertEqual(9, report["segmentation"]["chunks"])
        self.assertEqual(200, response.status_code)
        self.assertEqual(1, len(scheduled))
        command = scheduled[0][4]
        self.assertIn("--require-matching-checkpoint", command)
        self.assertNotIn("--run-spec-receipt", command)


class RouteToWorkerReceiptSeamTests(unittest.TestCase):
    """End-to-end route -> saved receipt -> worker CLI dispatch, resume and mismatch refusal."""

    @contextlib.contextmanager
    def _route_env(self, root, source, script_path, *, context_length=32768, preflight_sink=None):
        claim_seq = iter(["1" * 32, "2" * 32, "3" * 32, "4" * 32])
        scheduled = []

        def reserve(*_args, **_kwargs):
            claim_id = next(claim_seq)
            core._task_claims["script"] = {"id": claim_id, "phase": "pending"}
            return claim_id

        def register(*args, **_kwargs):
            scheduled.append(args)
            claim = core._task_claims.get("script")
            if isinstance(claim, dict):
                claim["phase"] = "done"

        states = {name: dict(value, running=False) for name, value in core.process_state.items()}
        api = FastAPI()
        api.add_exception_handler(core.AppError, core.handle_app_error)
        api.include_router(script.router)

        real_preflight = tp.build_three_pass_request_preflight

        def spy_preflight(*args, **kwargs):
            report = real_preflight(*args, **kwargs)
            if preflight_sink is not None:
                preflight_sink.append((dict(args[1]), report))
            return report

        with patch.object(script, "DATA_DIR", str(root)), \
                patch.object(script, "SCRIPT_PATH", str(script_path)), \
                patch.object(script, "CONFIG_PATH", str(root / "config.json")), \
                patch.object(script, "process_state", states), \
                patch.object(core, "process_state", states), \
                patch.object(script, "check_global_gpu_lock"), \
                patch.object(script, "get_active_reasoning_effort", return_value=None), \
                patch.object(script, "get_planned_request_context",
                             return_value={"known": True, "context": context_length}), \
                patch.object(script, "reserve_background_task", side_effect=reserve), \
                patch.object(script, "register_claimed_background_task", side_effect=register), \
                patch.object(core, "_task_claims", {}), \
                patch.object(core, "_gpu_leases", {}), \
                patch.object(core, "acquire_gpu_lock", return_value=None), \
                patch.object(script, "build_three_pass_request_preflight", side_effect=spy_preflight):
            yield TestClient(api), scheduled

    def _dispatch_captured_worker(self, root, command, client, *, context_length=32768):
        argv = [command[0]] + list(command[3:])
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                patch.object(sys, "argv", argv), \
                patch.object(
                    tp, "ensure_ideal_settings",
                    return_value=(False, {"context_length": context_length, "parallel": 1}, "fixture-model"),
                ), \
                contextlib.redirect_stdout(stdout_buf), \
                contextlib.redirect_stderr(stderr_buf):
            tp.main(client_factory=lambda *_args, **_kwargs: client)
        return stdout_buf.getvalue(), stderr_buf.getvalue()

    def test_route_admission_writes_receipt_dispatches_worker_and_resumes_end_to_end(self):
        cjk = _cjk_quoted_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text(cjk, encoding="utf-8")
            script_path = root / "annotated_script.json"
            cfg = _write_config(
                root, context_length=32768, max_tokens=4096, chunk_size=40000,
                segmentation="auto", profile_output_ceiling=4096,
            )
            atomic_json_write({"input_file_path": str(source)}, root / "state.json",
                              allow_nonatomic_fallback=False)

            params = tp.get_three_pass_run_params(cfg, {"context_length": 32768})
            expected_chunks = [
                r["text"] for r in tp.get_segment_chunk_records(
                    cjk, 40000, params,
                    relocate_source_cuts=True, count_unspaced_scripts=True,
                )
            ]
            old_estimate_chunks = tp.get_segment_chunk_records(
                cjk, 40000, params,
                relocate_source_cuts=True, count_unspaced_scripts=False,
            )
            self.assertEqual((5, 2), (len(expected_chunks), len(old_estimate_chunks)))

            preflight_seen = []
            with self._route_env(root, source, script_path, context_length=32768,
                                 preflight_sink=preflight_seen) as (http_client, scheduled):
                # 1. Fresh POST /api/generate_script -> HTTP 200, writes real receipt on disk.
                resp1 = http_client.post("/api/generate_script")
                self.assertEqual(200, resp1.status_code, resp1.text)
                self.assertEqual("started", resp1.json()["status"])
                self.assertEqual(1, len(scheduled))
                cmd1 = scheduled[0][4]
                expected_receipt_path = run_spec_receipt.receipt_path(str(root))
                self.assertIn("--run-spec-receipt", cmd1)
                self.assertIn("--run-spec-digest", cmd1)
                self.assertEqual(expected_receipt_path, cmd1[cmd1.index("--run-spec-receipt") + 1])

                receipt1 = run_spec_receipt.load_receipt(str(root))
                self.assertIsNotNone(receipt1)
                self.assertEqual(receipt1["sha256"], cmd1[cmd1.index("--run-spec-digest") + 1])
                self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE,
                                 receipt1["spec"].get(tp.OUTPUT_ESTIMATE_KEY))
                self.assertEqual(len(expected_chunks), receipt1["chunk_count"])
                state1 = json.loads((root / "state.json").read_text(encoding="utf-8"))
                self.assertEqual(receipt1["sha256"], state1.get(run_spec_receipt.STATE_DIGEST))

                # 2. Dispatch captured worker command against the real saved receipt; stop after chunk 1.
                cp_path = tp.three_pass_checkpoint_path(str(script_path))
                base_client1, sent1 = _scripted_client()

                def cancel_after_first(**kwargs):
                    if Path(cp_path).exists():
                        saved = tp.load_generation_delta_checkpoint(cp_path)
                        if saved and saved.get("chunks_done", 0) >= 1:
                            raise _CancelStep1("cancel after chunk 1")
                    return base_client1.chat.completions.create(**kwargs)

                cancel_client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=cancel_after_first))
                )
                with self.assertRaises(_CancelStep1):
                    self._dispatch_captured_worker(root, cmd1, cancel_client, context_length=32768)
                self.assertEqual([expected_chunks[0]], sent1)

                cp1, _ = get_generation_checkpoint_snapshot(cp_path)
                self.assertEqual(1, cp1["chunks_done"])
                self.assertEqual(receipt1["fingerprint"], cp1["fingerprint"])
                self.assertEqual(run_spec_receipt.get_checkpoint_spec_digest(receipt1),
                                 cp1.get(run_spec_receipt.CHECKPOINT_DIGEST))

                # 3. Revoke active run ownership (matching cancel_script_generation) and resume via route.
                state_after_cancel = json.loads((root / "state.json").read_text(encoding="utf-8"))
                revoked_run_id = state_after_cancel.pop("script_generation_run_id")
                state_after_cancel["script_generation_cancel_requested_run_id"] = revoked_run_id
                atomic_json_write(state_after_cancel, root / "state.json", allow_nonatomic_fallback=False)

                preflight_seen.clear()
                resp2 = http_client.post("/api/generate_script")
                self.assertEqual(200, resp2.status_code, resp2.text)
                self.assertEqual("started", resp2.json()["status"])
                self.assertEqual(2, len(scheduled))
                self.assertEqual(1, len(preflight_seen))
                resume_settings, resume_report = preflight_seen[0]
                self.assertIs(True, resume_settings.get("saved_layout"))
                self.assertIs(True, resume_settings.get("count_unspaced_scripts"))
                self.assertEqual(len(expected_chunks), resume_report["segmentation"]["chunks"])

                cmd2 = scheduled[1][4]
                self.assertIn("--require-matching-checkpoint", cmd2)
                self.assertIn("--run-spec-receipt", cmd2)
                self.assertIn("--run-spec-digest", cmd2)
                self.assertEqual(expected_receipt_path, cmd2[cmd2.index("--run-spec-receipt") + 1])

                receipt2 = run_spec_receipt.load_receipt(str(root))
                self.assertIsNotNone(receipt2)
                self.assertNotEqual(receipt1["run_id"], receipt2["run_id"])
                self.assertNotEqual(receipt1["sha256"], receipt2["sha256"])
                self.assertEqual(receipt2["sha256"], cmd2[cmd2.index("--run-spec-digest") + 1])
                self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE,
                                 receipt2["spec"].get(tp.OUTPUT_ESTIMATE_KEY))
                self.assertEqual(len(expected_chunks), receipt2["chunk_count"])

                # 4. Dispatch captured resume worker command to completion against the real rebound receipt.
                client2, sent2 = _scripted_client()
                resume_stdout, _ = self._dispatch_captured_worker(
                    root, cmd2, client2, context_length=32768,
                )
                self.assertIn(f"Plan: Step 1 ~ {len(expected_chunks)} chunks", resume_stdout)
                self.assertEqual(expected_chunks[1:], sent2)

                published = json.loads(script_path.read_text(encoding="utf-8"))
                self.assertEqual(_norm_cjk_chars(cjk),
                                 _norm_cjk_chars("".join(r["text"] for r in published)))
                cp2, _ = get_generation_checkpoint_snapshot(cp_path)
                self.assertEqual(len(expected_chunks), cp2["chunks_done"])
                self.assertEqual(receipt2["fingerprint"], cp2["fingerprint"])
                self.assertEqual(run_spec_receipt.get_checkpoint_spec_digest(receipt2),
                                 cp2.get(run_spec_receipt.CHECKPOINT_DIGEST))

    def test_receipt_seam_refuses_digest_mismatch_tampering_and_plan_drift(self):
        cjk = _cjk_quoted_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text(cjk, encoding="utf-8")
            script_path = root / "annotated_script.json"
            _write_config(
                root, context_length=32768, max_tokens=4096, chunk_size=40000,
                segmentation="auto", profile_output_ceiling=4096,
            )
            atomic_json_write({"input_file_path": str(source)}, root / "state.json",
                              allow_nonatomic_fallback=False)

            with self._route_env(root, source, script_path, context_length=32768) as (http_client, scheduled):
                resp = http_client.post("/api/generate_script")
                self.assertEqual(200, resp.status_code, resp.text)
                cmd = list(scheduled[0][4])
                self.assertIn("--run-spec-receipt", cmd)
                self.assertIn("--run-spec-digest", cmd)
                receipt_path = Path(cmd[cmd.index("--run-spec-receipt") + 1])
                self.assertTrue(receipt_path.is_file())
                original_bytes = receipt_path.read_bytes()
                original_receipt = run_spec_receipt.load_receipt_file(str(receipt_path))

                # (a) CLI refuses mismatched --run-spec-digest before any LLM call.
                bad_digest_cmd = list(cmd)
                bad_digest_cmd[bad_digest_cmd.index("--run-spec-digest") + 1] = "0" * 64
                client, sent = _scripted_client()
                with self.assertRaises(SystemExit) as raised:
                    self._dispatch_captured_worker(root, bad_digest_cmd, client, context_length=32768)
                self.assertEqual(2, raised.exception.code)
                self.assertEqual([], sent)

                # (b) Worker and router both refuse a tampered receipt on disk.
                tampered = dict(original_receipt, chunk_count=original_receipt["chunk_count"] + 1)
                receipt_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
                client, sent = _scripted_client()
                with self.assertRaises(SystemExit) as raised_tamper:
                    self._dispatch_captured_worker(root, cmd, client, context_length=32768)
                self.assertEqual(2, raised_tamper.exception.code)
                self.assertEqual([], sent)

                resp_tamper = http_client.post("/api/generate_script")
                self.assertEqual(409, resp_tamper.status_code)
                self.assertEqual(1, len(scheduled))

                # (c) Router refuses when the committed receipt file is missing (STATE_DIGEST mismatch).
                receipt_path.unlink()
                resp_missing = http_client.post("/api/generate_script")
                self.assertEqual(409, resp_missing.status_code)
                self.assertEqual(1, len(scheduled))

                # (d) Restore receipt and verify plan-drift refusal when spec drops OUTPUT_ESTIMATE_KEY.
                receipt_path.write_bytes(original_bytes)
                drifted_spec = dict(original_receipt["spec"])
                drifted_spec.pop(tp.OUTPUT_ESTIMATE_KEY, None)
                drifted_body = {
                    k: v for k, v in original_receipt.items() if k != "sha256"
                }
                drifted_body["spec"] = drifted_spec
                drifted_receipt = run_spec_receipt._sign_receipt(drifted_body)
                receipt_path.write_bytes(run_spec_receipt.receipt_bytes(drifted_receipt))
                drifted_cmd = list(cmd)
                drifted_cmd[drifted_cmd.index("--run-spec-digest") + 1] = drifted_receipt["sha256"]

                client, sent = _scripted_client()
                with self.assertRaises(SystemExit) as raised_drift:
                    self._dispatch_captured_worker(root, drifted_cmd, client, context_length=32768)
                self.assertEqual(1, raised_drift.exception.code)
                self.assertEqual([], sent)


class DirectAutoResumePost3433Tests(unittest.TestCase):
    """#3455: direct Auto-mode run_three_pass resuming from post-#3433 and pre-#3433 checkpoints."""

    def test_direct_auto_run_three_pass_resumes_post_3433_checkpoint_via_scripted_transport(self):
        cjk = _cjk_quoted_book()
        auto_wide = LLMGenParams(
            context_length=32768, max_tokens=4096, hard_max_tokens=4096,
            segmentation="auto", auto_quote_roles=True,
        )
        post_wide = tp.get_segment_chunk_records(
            cjk, 40000, auto_wide, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
            count_unspaced_scripts=True,
        )
        pre_wide = tp.get_segment_chunk_records(
            cjk, 40000, auto_wide, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
            count_unspaced_scripts=False,
        )
        self.assertEqual((5, 3), (len(post_wide), len(pre_wide)))

        # (a) Post-#3433 NATIVE_AUTO_QUOTE_PLAN checkpoint resumed via direct Auto run_three_pass.
        for caller_cu in (True, False):
            with self.subTest(case="post_3433_native_auto", caller_cu=caller_cu), \
                    tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "post_auto.json"
                fp = {
                    **tp.three_pass_fingerprint(
                        cjk, "fixture-model", 40000, auto_wide,
                        on_exhaustion="fail", keep_scope="line",
                    ),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=auto_wide),
                    tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE,
                }
                tp._save_three_pass_checkpoint(
                    str(out), fp, "segment",
                    _exact_regions(post_wide[0]["text"]),
                    1, [], [], ["clean"],
                )
                client, sent = _scripted_client()
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.run_three_pass(
                        client, "fixture-model", cjk, auto_wide, 40000,
                        output_path=str(out), count_unspaced_scripts=caller_cu,
                    )
                self.assertEqual([r["text"] for r in post_wide[1:]], sent)
                self.assertEqual(_norm_cjk_chars(cjk), _norm_cjk_chars("".join(r["text"] for r in rows)))
                cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(out)))
                self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, cp["fingerprint"].get("auto_quote_policy"))
                self.assertEqual(
                    tp.UNSPACED_OUTPUT_ESTIMATE,
                    cp["fingerprint"].get(tp.OUTPUT_ESTIMATE_KEY),
                )
                self.assertEqual(len(post_wide), cp["chunks_done"])

        # (b) Post-#3433 PARSE_AGREEMENT_NATIVE_QUOTE_PLAN checkpoint at 12000/4500 (2 vs 9 fresh).
        auto_tight = LLMGenParams(
            context_length=4500, max_tokens=4096, hard_max_tokens=4096,
            segmentation="auto", auto_quote_roles=True,
        )
        saved_parse_auto = tp.get_segment_chunk_records(
            cjk, 12000, auto_tight, relocate_source_cuts=tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN,
            count_unspaced_scripts=True,
        )
        fresh_native_auto = tp.get_segment_chunk_records(
            cjk, 12000, auto_tight, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN,
            count_unspaced_scripts=True,
        )
        self.assertEqual((2, 9), (len(saved_parse_auto), len(fresh_native_auto)))
        with self.subTest(case="post_3433_parse_agreement_auto"), \
                tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "post_parse_auto.json"
            fp = {
                **tp.three_pass_fingerprint(
                    cjk, "fixture-model", 12000, auto_tight,
                    on_exhaustion="fail", keep_scope="line",
                ),
                **tp.get_saved_plan_fields(tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, params=auto_tight),
                tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE,
            }
            tp._save_three_pass_checkpoint(
                str(out), fp, "segment",
                _exact_regions(saved_parse_auto[0]["text"]),
                1, [], [], ["clean"],
            )
            client, sent = _scripted_client()
            with contextlib.redirect_stdout(io.StringIO()):
                rows = tp.run_three_pass(
                    client, "fixture-model", cjk, auto_tight, 12000,
                    output_path=str(out),
                )
            self.assertEqual([r["text"] for r in saved_parse_auto[1:]], sent)
            self.assertEqual(_norm_cjk_chars(cjk), _norm_cjk_chars("".join(r["text"] for r in rows)))
            cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(out)))
            self.assertEqual(
                tp.PARSE_AGREEMENT_NATIVE_QUOTE_PLAN,
                cp["fingerprint"].get("auto_quote_policy"),
            )
            self.assertEqual(
                tp.UNSPACED_OUTPUT_ESTIMATE,
                cp["fingerprint"].get(tp.OUTPUT_ESTIMATE_KEY),
            )
            self.assertEqual(len(saved_parse_auto), cp["chunks_done"])

        # (c) Pre-#3433 NATIVE_AUTO_QUOTE_PLAN checkpoint (no OUTPUT_ESTIMATE_KEY) keeps 3-chunk layout.
        with self.subTest(case="pre_3433_native_auto"), tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pre_auto.json"
            fp = {
                **tp.three_pass_fingerprint(
                    cjk, "fixture-model", 40000, auto_wide,
                    on_exhaustion="fail", keep_scope="line",
                ),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=auto_wide),
            }
            tp._save_three_pass_checkpoint(
                str(out), fp, "segment",
                _exact_regions(pre_wide[0]["text"]),
                1, [], [], ["clean"],
            )
            client, sent = _scripted_client()
            with contextlib.redirect_stdout(io.StringIO()):
                rows = tp.run_three_pass(
                    client, "fixture-model", cjk, auto_wide, 40000,
                    output_path=str(out), count_unspaced_scripts=True,
                )
            self.assertEqual([r["text"] for r in pre_wide[1:]], sent)
            self.assertEqual(_norm_cjk_chars(cjk), _norm_cjk_chars("".join(r["text"] for r in rows)))
            cp, _ = get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(out)))
            self.assertNotIn(tp.OUTPUT_ESTIMATE_KEY, cp["fingerprint"])
            self.assertEqual(len(pre_wide), cp["chunks_done"])


if __name__ == "__main__":
    unittest.main()
