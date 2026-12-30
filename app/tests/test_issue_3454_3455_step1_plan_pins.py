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
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
from generate_script import LLMGenParams, split_into_chunk_records
from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
from pass_quality import split_outer_quote_regions
from routers import script
import run_spec_receipt
from script_selection_binding import (
    BINDING_NAME,
    _digest,
    capture_generation_selection,
    check_binding_source,
    parse_script_binding,
    saved_binding_matches,
)
import three_pass_generate as tp
import three_pass_run_spec as run_spec
from utils import atomic_json_write
import ruijerd_batch_script_jobs
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_three_pass_preflight


class _CancelStep1(BaseException):
    """Sentinel exception to stop a scripted worker cleanly after a checkpoint."""


PLAN_DRIFT_MESSAGE = "The loaded chunk plan differs from admission; saved progress was preserved."
MISSING_CHECKPOINT_MESSAGE = "The saved checkpoint does not match this source and settings; it was preserved."
STARTUP_MANIFEST_MESSAGE = "The admitted startup manifest is missing or changed; saved progress was preserved."
PREDECESSOR_MANIFEST_MESSAGE = "The admitted predecessor manifest is missing or changed; saved progress was preserved."
SOURCE_CHANGED_MESSAGE = "Selected source changed before it was read for generation"
RECEIPT_DIGEST_MESSAGE = "Run-spec receipt does not match the admitted digest"
RECEIPT_CONTENTS_MESSAGE = "Run-spec receipt digest does not match its contents"


class _fail_on_unexpected_error:
    """Turn an unexpected exception from production code into a test failure.

    A test's own AssertionError passes through. Any other exception, including
    SystemExit and RunRefusal, fails the test with its type and message, so a
    changed error type shows up as a failed assertion and not a unittest error.
    KeyboardInterrupt and the test's interrupt sentinels pass through unchanged.
    """

    def __init__(self, test, action):
        self.test = test
        self.action = action

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, _traceback):
        if exc_type is None or issubclass(exc_type, AssertionError):
            return False
        if issubclass(exc_type, (Exception, SystemExit)):
            raise self.test.failureException(
                f"{self.action} raised unexpected {exc_type.__name__}: {error!r}"
            ) from error
        return False


class _WorkerOutcome:
    """How one in-process worker run ended, with its captured output."""

    def __init__(self, kind, detail, stdout, stderr):
        self.kind = kind
        self.detail = detail
        self.stdout = stdout
        self.stderr = stderr


def _describe_outcome(kind, detail):
    if kind == "exit":
        return f"SystemExit({detail!r})"
    if kind == "refusal":
        return f"RunRefusal({detail!r})"
    return {"completed": "worker completion", "interrupted": "the test's interrupt"}[kind]


def _run_worker_main(test, root, argv, client, *, context_length, interrupt=_CancelStep1):
    """Run tp.main in-process with a scripted client and return how it ended.

    A SystemExit, a RunRefusal and the test's own interrupt are outcomes for
    the caller to assert. Any other exception fails the test.
    """
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    kind, detail = "completed", None
    with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
            patch.object(sys, "argv", list(argv)), \
            patch.object(
                tp, "ensure_ideal_settings",
                return_value=(False, {"context_length": context_length, "parallel": 1}, "fixture-model"),
            ), \
            contextlib.redirect_stdout(stdout_buf), \
            contextlib.redirect_stderr(stderr_buf), \
            _fail_on_unexpected_error(test, "Worker"):
        try:
            tp.main(client_factory=lambda *_args, **_kwargs: client)
        except interrupt:
            kind = "interrupted"
        except tp.RunRefusal as error:
            kind, detail = "refusal", error.reason
        except SystemExit as error:
            kind, detail = "exit", error.code
    return _WorkerOutcome(kind, detail, stdout_buf.getvalue(), stderr_buf.getvalue())


def _assert_worker_outcome(test, outcome, kind, detail=None):
    """Fail unless the worker ended as expected; show its output tail on failure."""
    if (outcome.kind, outcome.detail) != (kind, detail):
        test.fail(
            f"Expected {_describe_outcome(kind, detail)}, got {_describe_outcome(outcome.kind, outcome.detail)}\n"
            f"stdout tail: {outcome.stdout[-1500:]}\nstderr tail: {outcome.stderr[-1500:]}"
        )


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
        "retry_initial_delay_seconds": 0.0,
        "retry_multiplier": 1.0,
        "retry_max_delay_seconds": 0.01,
        "retry_jitter": 0.0,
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
        default_chunks, _, _, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(rank_book, base_settings, wide_params)
        true_chunks, _, _, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(
            rank_book, {**base_settings, "relocate_source_cuts": True}, wide_params,
        )
        false_chunks, _, _, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(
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
            5, len(sylphiette_three_pass_preflight._get_three_pass_quote_plan(book, {**gate_settings, "relocate_source_cuts": True}, tight_params)[0])
        )
        self.assertEqual(
            3, len(sylphiette_three_pass_preflight._get_three_pass_quote_plan(book, {**gate_settings, "relocate_source_cuts": False}, tight_params)[0])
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
                chunks, _, _, _ = sylphiette_three_pass_preflight._get_three_pass_quote_plan(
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
                with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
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
            with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
                tp.run_three_pass(
                    client, "fixture-model", rank_book, wide_params, rank_size,
                    relocate_source_cuts=True,
                )
            self.assertEqual(rank_relocated, sent)
            client, sent = _scripted_client()
            with contextlib.redirect_stdout(io.StringIO()), \
                    _fail_on_unexpected_error(self, "run_three_pass"), \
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
                with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
                    rows = tp.run_three_pass(
                        client, "fixture-model", book, tight_params, 12000,
                        output_path=str(out), relocate_source_cuts=caller_flag,
                        run_spec_receipt=receipt,
                    )
                self.assertEqual(expected, sent)
                self.assertEqual(_norm_ws(book), _norm_ws(" ".join(r["text"] for r in rows)))

    def _run_cli_main(self, root, source, argv, client, *, context_length=8192):
        outcome = _run_worker_main(self, root, argv, client, context_length=context_length)
        _assert_worker_outcome(self, outcome, "completed")
        return outcome.stdout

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
        with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=tp.EVENT_PHRASE_RANK_CUT_PLAN), \
                patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=interrupt_at_2):
            outcome = _run_worker_main(self, root, argv0, client0, context_length=8192, interrupt=KeyboardInterrupt)
        _assert_worker_outcome(self, outcome, "interrupted")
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


def _assert_worker_entrypoint(test, command):
    test.assertEqual(sys.executable, command[0])
    test.assertTrue(Path(command[0]).is_file() and os.access(command[0], os.X_OK))
    test.assertEqual("-u", command[1])
    test.assertEqual(Path(tp.__file__).resolve(), Path(command[2]).resolve())
    test.assertTrue(Path(command[2]).is_file())


class ScriptRouterCutPlanPlumbingTests(unittest.TestCase):
    """#3454: cut-plan plumbing inside app/routers/script.py."""

    def test_build_generate_script_command_includes_relocate_flag_only_with_output(self):
        with_out = script.build_generate_script_command("/tmp/book.txt", output_path="/tmp/out.json")
        without_out = script.build_generate_script_command("/tmp/book.txt", output_path=None)
        for command in (with_out, without_out):
            _assert_worker_entrypoint(self, command)
        common = ["/tmp/book.txt", "--pass2-on-exhaustion", "keep"]
        self.assertEqual(common + ["--output", "/tmp/out.json", "--relocate-source-cuts"], with_out[3:])
        self.assertEqual(common, without_out[3:])

    def test_builder_forwards_optional_flags_and_active_selection(self):
        roles = {"square": "speech", "angle": "narration",
                 "double_angle": "narration", "lenticular": "system"}
        binding = {"book_token": "a" * 64, "source_path": "book.txt",
                   "source_sha256": "b" * 64, "run_id": "c" * 32}
        for aliases, flag in ((True, "--cast-aliases"), (False, "--no-cast-aliases")):
            command = script.build_generate_script_command(
                "book.txt", reasoning_effort="high", strip_front_matter=False,
                first_person_narrator="Mira", cast_file="cast.json", cast_aliases=aliases,
                literal_source_preserving=True, model_system=True, bracket_roles=roles,
                selection_binding=binding)
            _assert_worker_entrypoint(self, command)
            self.assertEqual([
                "book.txt", "--pass2-on-exhaustion", "keep", "--reasoning-effort", "high",
                "--no-strip-front-matter", "--first-person-narrator", "MIRA",
                "--cast-file", "cast.json", flag, "--literal-source-preserving", "--model-system",
                "--bracket-roles", json.dumps(roles, sort_keys=True),
                "--active-book-token", "a" * 64, "--active-source-sha256", "b" * 64,
                "--active-run-id", "c" * 32,
            ], command[3:])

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
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context", return_value={"known": True, "context": 8192}):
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
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context", return_value={"known": True, "context": 32768}):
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

            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)):
                fresh_report, fresh_identity = script.get_batch_script_sizing(
                    job, cjk, settings, 4500, None, NO_CAST_YET,
                )
            self.assertEqual(8, fresh_report["segmentation"]["chunks"])
            self.assertEqual(8, fresh_report["segmentation"]["llm_chunks"])
            self.assertEqual(
                ruijerd_batch_script_jobs.get_batch_script_sizing_identity(
                    cjk, {**settings, "relocate_source_cuts": True}, None, 4500,
                ),
                fresh_identity,
            )
            self.assertNotEqual(
                ruijerd_batch_script_jobs.get_batch_script_sizing_identity(cjk, settings, None, 4500),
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
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)):
                saved_report, _ = script.get_batch_script_sizing(
                    job, cjk, settings, 4500, None, NO_CAST_YET,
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
                     "count_unspaced_scripts": exp_cu, "quotation_style": ""},
                    sized,
                )

        # Unknown estimate and unknown auto_quote_policy fail loudly with AppError(409).
        with _fail_on_unexpected_error(self, "get_resume_sizing_settings"), \
                self.assertRaises(script.AppError) as est_err:
            script.get_resume_sizing_settings(
                base, None, {"fingerprint": {tp.OUTPUT_ESTIMATE_KEY: "unspaced_v9"}},
            )
        self.assertEqual(409, est_err.exception.status_code)
        with _fail_on_unexpected_error(self, "get_resume_sizing_settings"), \
                self.assertRaises(script.AppError) as plan_err:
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
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states), \
                    patch.object(core, "process_state", states), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                                 return_value={"known": True, "context": 4500}), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task", side_effect=register), \
                    patch.object(core, "_task_claims", {}), \
                    patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=None), \
                    patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight", side_effect=spy_preflight):
                # A server exception becomes a 500 response, which the caller's status check fails.
                response = TestClient(api, raise_server_exceptions=False).post("/api/generate_script")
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
            self.assertEqual({}, _kwargs)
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

        with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states), \
                patch.object(core, "process_state", states), \
                patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                             return_value={"known": True, "context": context_length}), \
                patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve), \
                patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task", side_effect=register), \
                patch.object(core, "_task_claims", {}), \
                patch.object(core, "_gpu_leases", {}), \
                patch.object(core, "acquire_gpu_lock", return_value=None), \
                patch.object(ruijerd_batch_script_jobs, "build_three_pass_request_preflight", side_effect=spy_preflight):
            # A server exception becomes a 500 response, which every status check fails.
            yield TestClient(api, raise_server_exceptions=False), scheduled

    def _dispatch_worker(self, root, command, client, *, context_length=32768):
        _assert_worker_entrypoint(self, command)
        # Python consumes the interpreter and -u before the worker sees sys.argv.
        return _run_worker_main(self, root, command[2:], client, context_length=context_length)

    def _run_successful_worker(self, root, command, client, *, context_length=32768):
        outcome = self._dispatch_worker(root, command, client, context_length=context_length)
        _assert_worker_outcome(self, outcome, "completed")
        return outcome.stdout, outcome.stderr

    def _assert_run_refusal(self, root, command, client, expected_reason, *, context_length=32768):
        outcome = self._dispatch_worker(root, command, client, context_length=context_length)
        _assert_worker_outcome(self, outcome, "refusal", expected_reason)
        return outcome

    def _assert_worker_exit(self, root, command, client, expected_code, *, context_length=32768, message=None):
        outcome = self._dispatch_worker(root, command, client, context_length=context_length)
        _assert_worker_outcome(self, outcome, "exit", expected_code)
        if message is not None:
            self.assertIn(message, outcome.stdout + outcome.stderr)
        return outcome

    def _assert_published_binding(self, root, selection, published_bytes):
        path = root / BINDING_NAME
        self.assertTrue(path.is_file())
        raw = path.read_bytes()
        digest = hashlib.sha256(published_bytes).hexdigest()
        try:
            binding = parse_script_binding(raw)
            selected_digest = check_binding_source(
                raw, selection["book_token"], selection["source_sha256"], source_path=selection["source_path"],
            )
        except ValueError as error:
            self.fail(f"Published binding rejected by reader: {error}")
        self.assertEqual(digest, binding["published_script_sha256"])
        self.assertEqual(digest, selected_digest)
        self.assertTrue(saved_binding_matches(binding, script_sha256=digest, entries=json.loads(published_bytes)))

    def _expected_receipt(self, cfg, params, text, chunks, selection, claim, *, resumed):
        # Build the wire document independently of the router and receipt writer.
        options = {"strip_front_matter": True, "first_person_narrator": None, "cast_sha256": None}
        settings = tp.resolve_three_pass_generation_settings(cfg)
        profile = cfg["llm_local"]
        attribution = {key: settings[key] for key in (
            "attribute_batch_size", "attribute_context_chars", "attribute_target_chars",
            "instruct_target_chars", "instruct_context_chars", "attribute_prompt_variant",
            "delivery_direction")}
        fingerprint = tp.three_pass_fingerprint(
            text, "fixture-model", 40000, params, on_exhaustion="keep", endpoint=profile["base_url"],
            attribute_prompt_variant=settings["attribute_prompt_variant"])
        spec = {
            **selection, "run_id": claim, "model_name": "fixture-model", "chunk_size": 40000,
            "params": {k: v for k, v in vars(params).items()
                       if not isinstance(v, set) and k not in (
                           "auto_quote_roles", "bracket_roles", "model_system", "prompt_language",
                           "provider_extra_body", "quotation_style")},
            "options": options, "settings": settings, "llm_profile": profile,
            "prompts": dict.fromkeys(("segment_system", "segment_user", "instruct_system", "instruct_user")),
            "model_binding": {}, "cast_sha256": None, "keep_scope": "line",
            "secondary_model": None, "secondary_endpoint": None,
            "attribution": dict(attribution, attribute_prompt_texts=None),
            "provider_request_sha256": run_spec.get_provider_request_digest(profile, {}),
            "overrides": {"reasoning_effort": None, "strip_front_matter": True,
                          "literal_source_preserving": None},
            "chunk_count": len(chunks),
            **tp.get_saved_plan_fields(tp.get_context_cut_plan(True, 40000, params), params=params),
            "segment_output_estimate": "unspaced_v1",
            "chunk_digests": [hashlib.sha256(chunk.encode()).hexdigest() for chunk in chunks],
        }
        body = {
            "schema": 1, "book_token": selection["book_token"], "run_id": claim,
            "source_path_sha256": hashlib.sha256(selection["source_path"].encode()).hexdigest(),
            "source_sha256": selection["source_sha256"],
            "prepared_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "options": options, "spec": spec, "fingerprint": fingerprint, "chunk_count": len(chunks),
            "settings": {"digest": run_spec.spec_digest(spec), "chunk_size": 40000, "context_length": 32768},
            "manifest_at_start": None,
        }
        if resumed:
            body["pending_manifest_recovery"] = True
        return dict(body, sha256=run_spec.spec_digest(body))

    def _interrupt_after_chunk(self, root, command, cp_path, target):
        client, sent = _scripted_client()
        create = client.chat.completions.create

        def interrupt(**kwargs):
            if Path(cp_path).exists():
                saved = tp.load_generation_delta_checkpoint(cp_path)
                if saved and saved.get("chunks_done", 0) >= target:
                    raise _CancelStep1()
            return create(**kwargs)

        client.chat.completions.create = interrupt
        outcome = self._dispatch_worker(root, command, client)
        _assert_worker_outcome(self, outcome, "interrupted")
        return sent

    def _cancel_via_http(self, http, root, state):
        # The scripted worker has no child PID. Exercise the queued cancellation path.
        task = core.process_state["script"]
        task.update(running=True, pid=None, process=None, paused=False, cancel=False)
        endpoint = "/api/generate_script/cancel"
        stale = http.post(endpoint, json={"expected_claim_id": "f" * 32})
        self.assertEqual(409, stale.status_code, stale.text)
        self.assertFalse(task["cancel"])
        self.assertEqual(state, json.loads((root / "state.json").read_bytes()))
        response = http.post(endpoint)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual({"status": "cancel queued"}, response.json())
        self.assertIs(True, task["cancel"])
        task["running"] = False
        idle = http.post(endpoint)
        self.assertEqual(400, idle.status_code, idle.text)
        cancelled = dict(state)
        cancelled["script_generation_cancel_requested_run_id"] = cancelled.pop("script_generation_run_id")
        self.assertEqual(cancelled, json.loads((root / "state.json").read_bytes()))

    @contextlib.contextmanager
    def _admitted_cjk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_bytes(_cjk_quoted_book().encode())
            output = root / "annotated_script.json"
            _write_config(root, context_length=65536, max_tokens=4096, chunk_size=40000,
                          segmentation="auto", profile_output_ceiling=4096)
            atomic_json_write({"input_file_path": str(source)}, root / "state.json",
                              allow_nonatomic_fallback=False)
            with self._route_env(root, source, output, context_length=32768) as (http, scheduled):
                response = http.post("/api/generate_script")
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, len(scheduled))
                receipt = run_spec_receipt.load_receipt(str(root))
                self.assertEqual(32768, receipt["spec"]["params"]["context_length"])
                yield root, output, http, scheduled, receipt

    def _assert_refused_before_send(self, root, output, command, *, message, expected_code=1, context_length=32768):
        """Assert the named guard refused: exit code, its message, no LLM request and nothing published."""
        client, sent = _scripted_client()
        self._assert_worker_exit(root, command, client, expected_code, context_length=context_length, message=message)
        self.assertEqual([], sent)
        self.assertFalse(output.exists())
        self.assertFalse((root / BINDING_NAME).exists())
        self.assertNotIn("script_generation_published_run_id", json.loads((root / "state.json").read_bytes()))

    def _get_chunk_plan_drift_cases(self, book, records):
        """Return every boundary shift, an endpoint swap and each single-chunk edit.

        Each case is (label, records, unchanged positions, changed positions).
        Every chunk position is unchanged in some case and changed in another,
        so a plan check that compares any proper subset of the digests, their
        set or their sorted order accepts at least one case.
        """
        count = len(records)

        def shift_boundary(index):
            left, right = records[index], records[index + 1]
            self.assertFalse(left["continues_paragraph_to_next"])
            self.assertFalse(right["continues_paragraph_from_previous"])
            before, separator, moved = left["text"].rpartition("\n\n")
            self.assertTrue(before and separator and moved)
            shifted = [
                *records[:index],
                dict(left, text=before),
                dict(right, text=moved + separator + right["text"]),
                *records[index + 2:],
            ]
            self.assertEqual(book, "\n\n".join(row["text"] for row in shifted))
            return shifted

        cases = []
        for index in range(count - 1):
            unchanged = tuple(pos for pos in range(count) if pos not in (index, index + 1))
            cases.append((f"shift_{index + 1}_to_{index + 2}", shift_boundary(index), unchanged, (index, index + 1)))
        swapped = [records[-1], *records[1:-1], records[0]]
        cases.append((f"swap_1_and_{count}", swapped, tuple(range(1, count - 1)), (0, count - 1)))
        for index in range(count):
            altered = [*records[:index], dict(records[index], text=records[index]["text"] + "!"), *records[index + 1:]]
            unchanged = tuple(pos for pos in range(count) if pos != index)
            cases.append((f"single_chunk_{index}", altered, unchanged, (index,)))
        return cases

    def _assert_chunk_plan_matrix_refused(self, root, output, command, receipt, *, resume):
        """Run the whole chunk-plan drift matrix through one admitted worker command.

        Each case changes only the worker's chunk plan. The source, receipt and
        command stay as admitted. The worker must stop at the plan check with
        exit 1 and no LLM request, keep every saved file byte for byte, and
        publish nothing. Fresh and Resume run the same cases.
        """
        book = _cjk_quoted_book()
        records = script._get_admitted_chunk_records(book, receipt["spec"])
        digests = receipt["spec"]["chunk_digests"]
        self.assertEqual(digests, tp.get_segment_chunk_digests(records))
        self.assertEqual(5, len(records))
        self.assertEqual(5, receipt["chunk_count"])
        self.assertEqual(len(digests), len(set(digests)))
        self.assertIs(resume, "--require-matching-checkpoint" in command)
        checkpoint = Path(tp.three_pass_checkpoint_path(str(output)))
        self.assertIs(resume, checkpoint.is_file())
        manifest = Path(tp.three_pass_manifest_path(str(output)))
        self.assertFalse(manifest.exists())
        initial_files = {
            path.relative_to(root): path.read_bytes()
            for path in root.rglob("*") if path.is_file()
        }
        # Empty folders such as the checkpoint shard folder belong to the saved state too.
        initial_dirs = {path.relative_to(root) for path in root.rglob("*") if path.is_dir()}
        # Every refusal appends to the diagnostics log; every other saved file is pinned.
        pinned_files = {rel: content for rel, content in initial_files.items() if rel.parts[0] != "logs"}
        self.assertTrue({"state.json", "script_run_spec.json", "book.txt", "config.json"}
                        <= {str(rel) for rel in pinned_files})
        self.assertIs(resume, checkpoint.relative_to(root) in pinned_files)
        cases = self._get_chunk_plan_drift_cases(book, records)
        self.assertEqual([
            "shift_1_to_2", "shift_2_to_3", "shift_3_to_4", "shift_4_to_5", "swap_1_and_5",
            "single_chunk_0", "single_chunk_1", "single_chunk_2", "single_chunk_3", "single_chunk_4",
        ], [case[0] for case in cases])
        for label, candidate_records, unchanged_indices, changed_indices in cases:
            with self.subTest(resume=resume, case=label):
                candidate_digests = tp.get_segment_chunk_digests(candidate_records)
                self.assertEqual(receipt["chunk_count"], len(candidate_digests))
                self.assertNotEqual(digests, candidate_digests)
                for idx in unchanged_indices:
                    self.assertEqual(digests[idx], candidate_digests[idx])
                for idx in changed_indices:
                    self.assertNotEqual(digests[idx], candidate_digests[idx])
                if label.startswith("swap_"):
                    self.assertEqual(set(digests), set(candidate_digests))
                    self.assertEqual(sorted(digests), sorted(candidate_digests))

                # Change only the worker plan. Keep the CLI preflight and receipt intact.
                real_worker = tp.run_three_pass
                planner = Mock(return_value=candidate_records)

                def run_with_changed_plan(*args, _planner=planner, _run=real_worker, **kwargs):
                    self.assertIs(resume, kwargs.get("require_matching_checkpoint", False))
                    with patch.object(tp, "get_segment_chunk_records", _planner):
                        return _run(*args, **kwargs)

                try:
                    with patch.object(tp, "run_three_pass", side_effect=run_with_changed_plan):
                        self._assert_refused_before_send(root, output, command, message=PLAN_DRIFT_MESSAGE)
                    planner.assert_called_once()
                    self.assertFalse(manifest.exists())
                    self.assertEqual([], [
                        str(rel) for rel, content in pinned_files.items()
                        if not (root / rel).is_file() or (root / rel).read_bytes() != content
                    ])
                    self.assertEqual([], sorted(str(rel) for rel in initial_dirs if not (root / rel).is_dir()))
                finally:
                    for path in sorted(root.rglob("*"), reverse=True):
                        rel = path.relative_to(root)
                        if path.is_file() and rel not in initial_files:
                            path.unlink()
                        elif path.is_dir() and rel not in initial_dirs and not any(path.iterdir()):
                            path.rmdir()
                    for rel, content in initial_files.items():
                        dest = root / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(content)
                    for rel in initial_dirs:
                        (root / rel).mkdir(parents=True, exist_ok=True)

    def test_worker_refuses_moved_paragraph_with_same_source_and_chunk_count(self):
        with self._admitted_cjk() as (root, output, _, scheduled, receipt):
            self.assertNotIn("--require-matching-checkpoint", scheduled[0][4])
            self._assert_chunk_plan_matrix_refused(root, output, scheduled[0][4], receipt, resume=False)

    def test_worker_refuses_manifest_created_after_fresh_admission(self):
        with self._admitted_cjk() as (root, output, _, scheduled, receipt):
            self.assertIsNone(receipt["manifest_at_start"])
            manifest = Path(tp.three_pass_manifest_path(str(output)))
            self.assertFalse(manifest.exists())
            content = b'{"status":"failed","synthetic_fixture":true}'
            manifest.write_bytes(content)
            self._assert_refused_before_send(root, output, scheduled[0][4], message=STARTUP_MANIFEST_MESSAGE)
            self.assertTrue(manifest.is_file())
            self.assertEqual(content, manifest.read_bytes())

    def test_resume_worker_refuses_plan_drift_receipt_tampering_and_startup_manifest(self):
        with self._admitted_cjk() as (root, output, http, scheduled, original):
            source = root / "book.txt"
            source_bytes = source.read_bytes()
            state_path = root / "state.json"
            initial_state = json.loads(state_path.read_bytes())
            checkpoint = Path(tp.three_pass_checkpoint_path(str(output)))
            manifest = Path(tp.three_pass_manifest_path(str(output)))
            first = self._interrupt_after_chunk(root, scheduled[0][4], str(checkpoint), 1)
            self.assertEqual(1, len(first))
            self._cancel_via_http(http, root, initial_state)

            response = http.post("/api/generate_script")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(2, len(scheduled))
            command = list(scheduled[1][4])
            self.assertIn("--require-matching-checkpoint", command)
            self.assertIn("--run-spec-receipt", command)
            self.assertIn("--run-spec-digest", command)

            receipt_path = Path(run_spec_receipt.receipt_path(str(root)))
            receipt = run_spec_receipt.load_receipt_file(str(receipt_path))
            self.assertIsNone(receipt["manifest_at_start"])
            self.assertIs(True, receipt.get("pending_manifest_recovery"))
            self.assertEqual(original["spec"]["chunk_digests"], receipt["spec"]["chunk_digests"])
            pinned = (state_path, receipt_path, checkpoint)
            saved_before = [path.read_bytes() for path in pinned]
            self.assertFalse(manifest.exists())

            # The same drift matrix as Fresh, dispatched as the admitted Resume.
            self._assert_chunk_plan_matrix_refused(root, output, command, receipt, resume=True)
            self.assertFalse(manifest.exists())
            self.assertEqual(saved_before, [path.read_bytes() for path in pinned])

            # Startup manifest created after Resume admission must refuse before any LLM call.
            rogue_manifest = b'{"status":"failed","synthetic_fixture":true}'
            manifest.write_bytes(rogue_manifest)
            try:
                self._assert_refused_before_send(root, output, command, message=STARTUP_MANIFEST_MESSAGE)
                self.assertEqual(rogue_manifest, manifest.read_bytes())
                self.assertEqual(saved_before, [path.read_bytes() for path in pinned])
            finally:
                manifest.unlink()

            # Resume CLI must refuse mismatched --run-spec-digest and tampered receipt on disk.
            bad_digest_cmd = list(command)
            bad_digest_cmd[bad_digest_cmd.index("--run-spec-digest") + 1] = "0" * 64
            self._assert_refused_before_send(root, output, bad_digest_cmd, expected_code=2,
                                             message=RECEIPT_DIGEST_MESSAGE)
            self.assertFalse(manifest.exists())
            self.assertEqual(saved_before, [path.read_bytes() for path in pinned])

            tampered = dict(receipt, chunk_count=receipt["chunk_count"] + 1)
            receipt_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            try:
                self._assert_refused_before_send(root, output, command, expected_code=2,
                                                 message=RECEIPT_CONTENTS_MESSAGE)
                self.assertFalse(manifest.exists())
                self.assertEqual(saved_before[0], state_path.read_bytes())
                self.assertEqual(saved_before[2], checkpoint.read_bytes())
            finally:
                receipt_path.write_bytes(saved_before[1])

            # Resume CLI must refuse a source file altered after admission before any LLM call.
            source.write_bytes(source_bytes + b"\n")
            try:
                self._assert_refused_before_send(root, output, command, message=SOURCE_CHANGED_MESSAGE)
                self.assertFalse(manifest.exists())
                self.assertEqual(saved_before, [path.read_bytes() for path in pinned])
            finally:
                source.write_bytes(source_bytes)

    def test_resume_keeps_admitted_context_and_chunk_digests_when_server_grows(self):
        with self._admitted_cjk() as (root, output, http, scheduled, receipt):
            state_path = root / "state.json"
            state = json.loads(state_path.read_bytes())
            cp = Path(tp.three_pass_checkpoint_path(str(output)))
            manifest = Path(tp.three_pass_manifest_path(str(output)))
            first = self._interrupt_after_chunk(root, scheduled[0][4], str(cp), 1)
            self.assertEqual(1, len(first))
            self._cancel_via_http(http, root, state)
            with patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context", return_value={"known": True, "context": 8192}):
                refused = http.post("/api/generate_script")
            self.assertEqual(409, refused.status_code, refused.text)
            self.assertEqual(1, len(scheduled))
            self.assertEqual(receipt, run_spec_receipt.load_receipt(str(root)))

            with patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context", return_value={"known": True, "context": 65536}):
                response = http.post("/api/generate_script")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(2, len(scheduled))
            command = scheduled[1][4]
            self.assertIn("--require-matching-checkpoint", command)
            receipt_path = Path(run_spec_receipt.receipt_path(str(root)))
            resumed = run_spec_receipt.load_receipt(str(root))
            self.assertEqual(32768, resumed["spec"]["params"]["context_length"])
            self.assertEqual(receipt["spec"]["chunk_digests"], resumed["spec"]["chunk_digests"])

            pinned = (state_path, receipt_path, cp)
            before_shrink = [path.read_bytes() for path in pinned]
            shrink_client, shrink_sent = _scripted_client()
            self._assert_run_refusal(
                root, command, shrink_client, "context_below_admission", context_length=8192,
            )
            self.assertEqual([], shrink_sent)
            self.assertFalse(output.exists())
            self.assertFalse((root / BINDING_NAME).exists())
            self.assertFalse(manifest.exists())
            self.assertEqual(before_shrink, [path.read_bytes() for path in pinned])

            client, sent = _scripted_client()
            with patch.object(tp, "run_three_pass", wraps=tp.run_three_pass) as worker:
                self._run_successful_worker(root, command, client, context_length=65536)
            worker.assert_called_once()
            self.assertEqual(32768, worker.call_args.args[3].context_length)
            self.assertEqual(receipt["spec"]["chunk_digests"],
                             [hashlib.sha256(chunk.encode()).hexdigest() for chunk in first + sent])
            self.assertTrue(output.is_file())
            published_bytes = output.read_bytes()
            self._assert_published_binding(root, resumed["spec"], published_bytes)
            self.assertEqual(
                resumed["run_id"],
                json.loads(state_path.read_bytes()).get("script_generation_published_run_id"),
            )

    def test_worker_keeps_five_admitted_chunks_when_server_grows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_bytes(_gate_book().encode())
            output = root / "annotated_script.json"
            _write_config(root, context_length=32768, profile_output_ceiling=8192)
            state_path = root / "state.json"
            atomic_json_write({"input_file_path": str(source)}, state_path,
                              allow_nonatomic_fallback=False)
            with self._route_env(root, source, output, context_length=8192) as (http, scheduled):
                response = http.post("/api/generate_script")
                self.assertEqual(200, response.status_code, response.text)
                receipt_path = Path(run_spec_receipt.receipt_path(str(root)))
                receipt = run_spec_receipt.load_receipt(str(root))
                self.assertEqual(8192, receipt["spec"]["params"]["context_length"])
                self.assertEqual(5, receipt["chunk_count"])
                command = scheduled[0][4]
                before_shrink = (state_path.read_bytes(), receipt_path.read_bytes())
                client, sent = _scripted_client()
                self._assert_run_refusal(
                    root, command, client, "context_below_admission", context_length=4096,
                )
                self.assertEqual([], sent)
                self.assertFalse(output.exists())
                self.assertFalse((root / BINDING_NAME).exists())
                self.assertEqual(before_shrink, (state_path.read_bytes(), receipt_path.read_bytes()))

                self._run_successful_worker(root, command, client, context_length=32768)
                self.assertEqual(receipt["spec"]["chunk_digests"],
                                 [hashlib.sha256(chunk.encode()).hexdigest() for chunk in sent])
                self.assertTrue(output.is_file())
                published_bytes = output.read_bytes()
                self._assert_published_binding(root, receipt["spec"], published_bytes)
                self.assertEqual(
                    receipt["run_id"],
                    json.loads(state_path.read_bytes()).get("script_generation_published_run_id"),
                )
                published = json.loads(published_bytes)
                self.assertEqual(_norm_ws(_gate_book()), _norm_ws(" ".join(row["text"] for row in published)))

    def test_route_admission_writes_receipt_dispatches_worker_and_resumes_end_to_end(self):
        cjk = _cjk_quoted_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            # CRLF makes the raw source digest distinct from the prepared text digest.
            source.write_bytes(cjk.replace("\n", "\r\n").encode())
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
                selection = capture_generation_selection(str(root), str(source))
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), selection["source_sha256"])
                self.assertEqual(str(source), selection["source_path"])
                self.assertNotEqual(hashlib.sha256(cjk.encode()).hexdigest(), selection["source_sha256"])
                cp_path = tp.three_pass_checkpoint_path(str(script_path))
                manifest_path = Path(tp.three_pass_manifest_path(str(script_path)))
                receipt_path = root / "script_run_spec.json"
                previous_digest = None
                for done in range(3):
                    claim = str(done + 1) * 32
                    self.assertFalse(manifest_path.exists())
                    expected = self._expected_receipt(
                        cfg, params, cjk, expected_chunks, selection, claim, resumed=bool(done))
                    preflight_seen.clear()
                    response = http_client.post("/api/generate_script")
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual({"status": "started", "task_claim_id": claim}, response.json())
                    self.assertEqual(done + 1, len(scheduled))
                    self.assertEqual(1, len(preflight_seen))
                    settings, report = preflight_seen[0]
                    if done:
                        self.assertIs(True, settings.get("saved_layout"))
                        self.assertIs(True, settings.get("count_unspaced_scripts"))
                    self.assertEqual(len(expected_chunks), report["segmentation"]["chunks"])

                    self.assertTrue(receipt_path.is_file())
                    receipt = run_spec_receipt.load_receipt(str(root))
                    self.assertEqual(expected, receipt)
                    self.assertEqual(expected, json.loads(receipt_path.read_bytes()))
                    self.assertNotEqual(previous_digest, receipt["sha256"])
                    state = json.loads((root / "state.json").read_bytes())
                    self.assertEqual(receipt["sha256"], state.get(run_spec_receipt.STATE_DIGEST))
                    self.assertEqual({
                        "input_file_path": str(source), "script_generation_input_file": str(source),
                        "script_generation_selection": selection, "script_generation_options": expected["options"],
                        "script_generation_run_id": claim, "script_generation_last_admitted_run_id": claim,
                        "script_generation_base_sha256": None, "script_generation_receipt_sha256": expected["sha256"],
                    }, state)
                    previous_digest = receipt["sha256"]
                    command = scheduled[done][4]
                    self.assertEqual(("script", claim, core.run_process, command, "script"), scheduled[done][1:])
                    self.assertEqual([
                        str(source), "--pass2-on-exhaustion", "keep",
                        "--active-book-token", selection["book_token"],
                        "--active-source-sha256", selection["source_sha256"], "--active-run-id", claim,
                        *(["--require-matching-checkpoint"] if done else []),
                        "--run-spec-receipt", str(receipt_path), "--run-spec-digest", expected["sha256"],
                    ], command[3:])

                    if done < 2:
                        target = done + 1
                        sent = self._interrupt_after_chunk(root, command, cp_path, target)
                        self.assertFalse(script_path.exists())
                        self._cancel_via_http(http_client, root, state)
                    else:
                        target = len(expected_chunks)
                        client, sent = _scripted_client()
                        stdout, _ = self._run_successful_worker(root, command, client)
                        self.assertIn(f"Plan: Step 1 ~ {target} chunks", stdout)
                    self.assertEqual(expected_chunks[done:target], sent)
                    checkpoint, _ = get_generation_checkpoint_snapshot(cp_path)
                    self.assertEqual(target, checkpoint["chunks_done"])
                    self.assertEqual(expected["fingerprint"], checkpoint["fingerprint"])
                    self.assertEqual(run_spec_receipt.get_checkpoint_spec_digest(expected),
                                     checkpoint.get(run_spec_receipt.CHECKPOINT_DIGEST))
                    self.assertEqual(expected, json.loads(receipt_path.read_bytes()))

                state["script_generation_published_run_id"] = state.pop("script_generation_run_id")
                del state["script_generation_base_sha256"]
                state["script_binding_required"] = True
                state["script_bracket_choice"] = {}  # This run's choice is the default (#3403).
                self.assertEqual(state, json.loads((root / "state.json").read_bytes()))
                published_bytes = script_path.read_bytes()
                published = json.loads(published_bytes)
                self.assertEqual(_norm_cjk_chars(cjk),
                                 _norm_cjk_chars("".join(r["text"] for r in published)))
                self.assertTrue(manifest_path.is_file())
                completed_manifest = json.loads(manifest_path.read_bytes())
                self.assertEqual("complete", completed_manifest["status"])
                self.assertEqual("complete", completed_manifest["completion"]["status"])
                self.assertEqual(
                    {"run_id": claim, "script_sha256": hashlib.sha256(published_bytes).hexdigest()},
                    completed_manifest["publication"],
                )
                self._assert_published_binding(root, selection, published_bytes)

    def test_resume_worker_refuses_missing_checkpoint_without_llm_requests_or_publication(self):
        cjk = _cjk_quoted_book()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_bytes(cjk.replace("\n", "\r\n").encode())
            script_path = root / "annotated_script.json"
            _write_config(
                root, context_length=32768, max_tokens=4096, chunk_size=40000,
                segmentation="auto", profile_output_ceiling=4096,
            )
            atomic_json_write({"input_file_path": str(source)}, root / "state.json",
                              allow_nonatomic_fallback=False)
            cp_path = Path(tp.three_pass_checkpoint_path(str(script_path)))
            manifest_path = Path(tp.three_pass_manifest_path(str(script_path)))

            with self._route_env(root, source, script_path, context_length=32768) as (http_client, scheduled):
                first_resp = http_client.post("/api/generate_script")
                self.assertEqual(200, first_resp.status_code, first_resp.text)
                first_cmd = list(scheduled[0][4])
                self.assertNotIn("--require-matching-checkpoint", first_cmd)
                first_state = json.loads((root / "state.json").read_bytes())

                first_sent = self._interrupt_after_chunk(root, first_cmd, str(cp_path), 1)
                self.assertEqual(1, len(first_sent))
                self.assertTrue(cp_path.is_file())
                self.assertFalse(script_path.exists())
                self._cancel_via_http(http_client, root, first_state)

                resume_resp = http_client.post("/api/generate_script")
                self.assertEqual(200, resume_resp.status_code, resume_resp.text)
                self.assertEqual(2, len(scheduled))
                resume_cmd = list(scheduled[1][4])
                self.assertIn("--require-matching-checkpoint", resume_cmd)
                self.assertIn("--run-spec-receipt", resume_cmd)
                admitted_state = json.loads((root / "state.json").read_bytes())

                cp_path.unlink()
                self.assertFalse(cp_path.exists())

                self._assert_refused_before_send(root, script_path, resume_cmd, message=MISSING_CHECKPOINT_MESSAGE)
                self.assertFalse(manifest_path.exists())
                self.assertEqual(admitted_state, json.loads((root / "state.json").read_bytes()))

    def test_scheduled_worker_command_runs_cli_entrypoint_in_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("Mira greeted Jun by the stone bridge.", encoding="utf-8")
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
                command = list(scheduled[0][4])
                _assert_worker_entrypoint(self, command)

            sub_env = {k: v for k, v in os.environ.items() if k != "ARGV0"}
            sub_env["ALEXANDRIA_DATA_DIR"] = str(root)

            help_proc = subprocess.run(
                [*command[:3], "--help"], capture_output=True, text=True, env=sub_env, timeout=30,
            )
            self.assertEqual(0, help_proc.returncode, help_proc.stderr)
            self.assertIn("usage: three_pass_generate.py", help_proc.stdout)
            self.assertIn("Three-pass annotated script generation.", help_proc.stdout)
            self.assertIn("--pass2-on-exhaustion", help_proc.stdout)
            self.assertIn("--segmentation", help_proc.stdout)
            self.assertIn("--literal-source-preserving", help_proc.stdout)

            bad_digest_cmd = list(command)
            bad_digest_cmd[bad_digest_cmd.index("--run-spec-digest") + 1] = "0" * 64
            refusal_proc = subprocess.run(
                bad_digest_cmd, capture_output=True, text=True, env=sub_env, timeout=30,
            )
            self.assertEqual(2, refusal_proc.returncode, refusal_proc.stdout + refusal_proc.stderr)
            self.assertIn("Run-spec receipt does not match the admitted digest", refusal_proc.stderr)
            self.assertFalse(script_path.exists())

    def test_route_retries_failed_manifest_with_saved_worker_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("Mira saw Mira greet Mira. " + _cjk_quoted_book()[:500], encoding="utf-8")
            output = root / "annotated_script.json"
            output.write_bytes(b"[]")
            base_digest = hashlib.sha256(output.read_bytes()).hexdigest()
            _write_config(root, context_length=32768, max_tokens=4096, chunk_size=40000,
                          segmentation="auto", profile_output_ceiling=4096)
            roles = {"square": "speech", "angle": "narration",
                     "double_angle": "narration", "lenticular": "system"}
            initial = {"input_file_path": str(source), "three_pass_bracket_roles": roles, "model_system": True}
            atomic_json_write(initial, root / "state.json", allow_nonatomic_fallback=False)
            cast = Path(script.get_cast_list_path(str(source), str(root)))
            cast.parent.mkdir(exist_ok=True)
            cast.write_bytes(b'[{"name":"MIRA"}]')
            request = {"first_person_narrator": "Mira", "strip_front_matter": False,
                       "literal_source_preserving": True}
            options = dict(request, first_person_narrator="MIRA", model_system=True,
                           bracket_roles=roles, cast_sha256=hashlib.sha256(cast.read_bytes()).hexdigest())
            selection = capture_generation_selection(str(root), str(source))
            with self._route_env(root, source, output) as (http, scheduled), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value="high"):
                for index, endpoint in enumerate(("/api/generate_script", "/api/generate_script/retry")):
                    claim = str(index + 1) * 32
                    response = http.post(endpoint, json=request if not index else None)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual({"status": "resuming" if index else "started", "task_claim_id": claim},
                                     response.json())
                    self.assertEqual(index + 1, len(scheduled))
                    command = scheduled[index][4]
                    _assert_worker_entrypoint(self, command)
                    receipt = run_spec_receipt.load_receipt(str(root))
                    self.assertEqual(options, receipt["options"])
                    self.assertEqual(options, receipt["spec"]["options"])
                    self.assertEqual(cast.read_bytes(), (root / "script_run_cast.json").read_bytes())
                    self.assertEqual({
                        **initial, "script_generation_input_file": str(source),
                        "script_generation_options": options, "script_generation_selection": selection,
                        "script_generation_base_sha256": base_digest, "script_generation_run_id": claim,
                        "script_generation_last_admitted_run_id": claim,
                        "script_generation_receipt_sha256": receipt["sha256"],
                    }, json.loads((root / "state.json").read_bytes()))
                    self.assertEqual([
                        str(source), "--pass2-on-exhaustion", "keep", "--reasoning-effort", "high",
                        "--no-strip-front-matter", "--first-person-narrator", "MIRA",
                        "--cast-file", str(root / "script_run_cast.json"),
                        "--literal-source-preserving", "--model-system",
                        "--bracket-roles", json.dumps(roles, sort_keys=True),
                        "--active-book-token", selection["book_token"],
                        "--active-source-sha256", selection["source_sha256"], "--active-run-id", claim,
                        *(["--require-matching-checkpoint", "--run-intent", "retry"] if index else []),
                        "--run-spec-receipt", str(root / "script_run_spec.json"), "--run-spec-digest", receipt["sha256"],
                    ], command[3:])
                    if not index:
                        first = receipt
                        client, sent = _scripted_client()
                        create = client.chat.completions.create

                        def invalid_answer(create=create, **kwargs):
                            answer = create(**kwargs)
                            answer.choices[0].message.content = "[]"
                            return answer

                        client.chat.completions.create = invalid_answer
                        self._assert_worker_exit(root, command, client, 1)
                        self.assertTrue(sent)
                        manifest = Path(tp.three_pass_manifest_path(str(output))).read_bytes()
                        self.assertEqual("failed", json.loads(manifest)["status"])
                    else:
                        spec = dict(first["spec"], run_id=claim)
                        body = dict(first, run_id=claim, spec=spec,
                                    settings=dict(first["settings"], digest=run_spec.spec_digest(spec)),
                                    manifest_at_start=hashlib.sha256(manifest).hexdigest(),
                                    prior_manifest_sha256=run_spec.spec_digest(json.loads(manifest)))
                        del body["sha256"]
                        self.assertEqual(dict(body, sha256=run_spec.spec_digest(body)), receipt)
                        # A whitespace-only rewrite keeps the parsed predecessor but breaks the byte pin.
                        manifest_path = Path(tp.three_pass_manifest_path(str(output)))
                        changed = manifest + b"\n"
                        manifest_path.write_bytes(changed)
                        client, sent = _scripted_client()
                        self._assert_worker_exit(root, command, client, 1, message=PREDECESSOR_MANIFEST_MESSAGE)
                        self.assertEqual([], sent)
                        self.assertEqual(changed, manifest_path.read_bytes())
                        self.assertEqual(b"[]", output.read_bytes())

                        manifest_path.write_bytes(manifest)
                        client, sent = _scripted_client()
                        self._run_successful_worker(root, command, client)
                        self.assertEqual([source.read_text(encoding="utf-8").strip()], sent)
                        self.assertTrue(output.is_file())
                        published_bytes = output.read_bytes()
                        self.assertNotEqual(b"[]", published_bytes)
                        published = json.loads(published_bytes)
                        self.assertIsInstance(published, list)
                        self.assertTrue(published)
                        self.assertEqual(
                            _norm_cjk_chars(source.read_text(encoding="utf-8")),
                            _norm_cjk_chars("".join(row["text"] for row in published)),
                        )
                        self.assertTrue(manifest_path.is_file())
                        completed_manifest = json.loads(manifest_path.read_bytes())
                        self.assertEqual("complete", completed_manifest["status"])
                        self.assertEqual("complete", completed_manifest["completion"]["status"])
                        self.assertEqual(
                            {"run_id": claim, "script_sha256": hashlib.sha256(published_bytes).hexdigest()},
                            completed_manifest["publication"],
                        )
                        self.assertEqual({
                            **initial, "script_generation_input_file": str(source),
                            "script_generation_options": options, "script_generation_selection": selection,
                            "script_generation_published_run_id": claim,
                            "script_generation_last_admitted_run_id": claim,
                            "script_generation_receipt_sha256": receipt["sha256"],
                            "script_binding_required": True,
                            "script_bracket_choice": {"three_pass_bracket_roles": roles, "model_system": True},
                        }, json.loads((root / "state.json").read_bytes()))
                        self._assert_published_binding(root, selection, published_bytes)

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

                state_path = root / "state.json"
                state = json.loads(state_path.read_bytes())
                stale = dict(state, script_generation_receipt_sha256="0" * 64)
                atomic_json_write(stale, state_path, allow_nonatomic_fallback=False)
                refused = http_client.post("/api/generate_script")
                self.assertEqual(409, refused.status_code, refused.text)
                self.assertEqual(1, len(scheduled))
                self.assertEqual(original_bytes, receipt_path.read_bytes())
                self.assertEqual(stale, json.loads(state_path.read_bytes()))
                atomic_json_write(state, state_path, allow_nonatomic_fallback=False)

                # (a) CLI refuses mismatched --run-spec-digest before any LLM call.
                bad_digest_cmd = list(cmd)
                bad_digest_cmd[bad_digest_cmd.index("--run-spec-digest") + 1] = "0" * 64
                self._assert_refused_before_send(root, script_path, bad_digest_cmd, expected_code=2,
                                                 message=RECEIPT_DIGEST_MESSAGE)

                # (b) Worker and router both refuse a tampered receipt on disk.
                tampered = dict(original_receipt, chunk_count=original_receipt["chunk_count"] + 1)
                receipt_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
                self._assert_refused_before_send(root, script_path, cmd, expected_code=2,
                                                 message=RECEIPT_CONTENTS_MESSAGE)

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
                self._assert_refused_before_send(root, script_path, drifted_cmd, message=PLAN_DRIFT_MESSAGE)

                # (e) Fresh worker refuses a source file altered after admission before any LLM call.
                receipt_path.write_bytes(original_bytes)
                source_bytes = source.read_bytes()
                source.write_bytes(source_bytes + b"\n")
                try:
                    self._assert_refused_before_send(root, script_path, cmd, message=SOURCE_CHANGED_MESSAGE)
                finally:
                    source.write_bytes(source_bytes)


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
                with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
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
            with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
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
            with contextlib.redirect_stdout(io.StringIO()), _fail_on_unexpected_error(self, "run_three_pass"):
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
