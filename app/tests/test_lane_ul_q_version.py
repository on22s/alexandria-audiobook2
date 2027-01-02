"""Regression tests for lane UL-Q-Version (#4781, #4784, #4785).

Synthetic text only (Rule 27). Covers:
- #4781: Persisted Step 1 reading-policy version marker (`step1_reading`), strict
  validation of marked saves, backward-compatible legacy pre-marker resume, and
  zero leakage into Pass 2, Pass 3, final script JSON, manifest, or API payloads.
- #4784: Per-chunk quote-analysis memoization keyed by immutable reading policy
  inside `is_completed_prefix_matching`, and non-blocking read-only
  `/api/generate_script/recovery` verification outside `ensure_book_state` with
  digest-based caching and fresh recomputation on file changes.
- #4785: Explicit immutable `QuoteReadingPolicy` threaded through quote region
  matching and cache keys (`_get_narrated_term_dash_index`), eliminating ambient
  `ContextVar` and `str`-subclass (`EarlierText`) policy markers.
"""

import concurrent.futures
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import badigadi_artifacts
import badigadi_llm
import book_state_transaction as books
import generate_script
from generate_script import LLMGenParams
from generation_checkpoint_deltas import (
    GenerationCheckpointDeltas,
    get_generation_checkpoint_snapshot,
    load_generation_delta_checkpoint,
)
import lara_auto_quote_spans
import pass_quality as pq
from routers import script
import roxy_checkpoint_legacy as legacy
import roxy_checkpoint_prefix as prefix
import roxy_quote_region_match as region_match
import roxy_quote_regions as quote_regions
import roxy_quote_vocabulary as vocab
import roxy_single_quote_spans as single_spans
import roxy_system_quotes as system_quotes
import ruijerd_script_recovery_admission as recovery_admission
import three_pass_generate as tp
import three_pass_run_spec
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_combined_reading_resume import CUE, NAMED, UNNAMED
from tests.test_issue_3250_3098_step1_recovery import (
    CHUNK1_QUOTED,
    CHUNK2,
    _Step1CancelHarness,
    _drop_comma,
)
from tests.test_issue_4693_4695_4696_source_labels import _get_params
from tests.test_older_source_label_resume import _get_rows
from tests.test_quote_reading_versions import (
    DAMAGED,
    DAMAGED_NEW,
    DAMAGED_OLD,
    NEW_SPLIT,
)
from tests.test_single_quote_boundaries import JOINED, OLD_SPLIT
from tests import test_script_recovery_transaction as transactions


class _StopAfterSave(BaseException):
    """Stop a run right after a checkpoint save without triggering error handlers."""


def _extract_json_batch(text):
    start = text.find("[{")
    if start < 0:
        return []
    end = text.rfind("}]")
    if end < start:
        return []
    return json.loads(text[start:end + 2])


def _make_scripted_three_pass_client(chunk_replies):
    """Simple synthetic client for Pass 1, Pass 2, and Pass 3."""
    def create(**kwargs):
        messages = kwargs.get("messages") or []
        prompt = "\n".join(str(msg.get("content") or "") for msg in messages)
        user_msg = str(messages[-1].get("content") or "") if messages else ""
        if "SOURCE TEXT:" in prompt or "N1:" in prompt:
            for chunk, reply in chunk_replies.items():
                if chunk in prompt:
                    content = json.dumps(reply, ensure_ascii=False)
                    break
            else:
                units = [line.split(": ", 1)[1] for line in prompt.splitlines() if line.startswith("N") and ": " in line]
                if units:
                    content = json.dumps([{"n": i, "type": "NARRATOR"} for i in range(1, len(units) + 1)])
                else:
                    content = json.dumps([{"type": "NARRATOR", "text": "Fallback."}])
        elif '"speaker"' in prompt or "speaker" in prompt.lower():
            # Pass 2 attribution
            items = _extract_json_batch(user_msg)
            content = json.dumps([
                {"n": item["n"], "speaker": "NARRATOR" if item.get("type") == "NARRATOR" else "Ma"}
                for item in items
            ])
        else:
            # Pass 3 instruct
            items = _extract_json_batch(user_msg)
            content = json.dumps([{"n": item["n"], "instruct": "Calmly."} for item in items])
        return SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class Step1ReadingPolicyMarkerTests(unittest.TestCase):
    """#4781: Persisted `step1_reading` marker, strict marked checks, legacy resume, zero leakage."""

    def test_worker_persists_step1_reading_in_deltas_snapshots_and_never_leaks(self):
        chunk1 = "“It is 6” wide Ma said."
        chunk2 = "Huh? “I left it here.”"
        source = f"{chunk1}\n\n{chunk2}"
        params = LLMGenParams(max_tokens=2000, segmentation="quotes", structured_output="off")
        client = _make_scripted_three_pass_client({})
        real_save = GenerationCheckpointDeltas.save_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "book.json")
            cp_path = Path(tp.three_pass_checkpoint_path(output))

            def stop_after_first(self_writer, checkpoint, **kwargs):
                real_save(self_writer, checkpoint, **kwargs)
                if checkpoint["stage"] == "segment" and checkpoint["chunks_done"] == 1:
                    raise _StopAfterSave

            with (contextlib.redirect_stdout(io.StringIO()),
                  patch_family((badigadi_artifacts, badigadi_llm, generate_script),
                               "get_response_log_path", return_value=output + ".log"),
                  mock.patch.object(GenerationCheckpointDeltas, "save_checkpoint", stop_after_first)):
                with self.assertRaises(_StopAfterSave):
                    tp.run_three_pass(client, "fixture", source, params, 30, output_path=output)

            loaded_partial = load_generation_delta_checkpoint(cp_path)
            snap_partial, _ = get_generation_checkpoint_snapshot(cp_path)
            self.assertEqual(loaded_partial, snap_partial)
            self.assertEqual(vocab.STEP1_READING_CURRENT, loaded_partial.get("step1_reading"))

            # Resume and finish all 3 passes.
            with (contextlib.redirect_stdout(io.StringIO()),
                  patch_family((badigadi_artifacts, badigadi_llm, generate_script),
                               "get_response_log_path", return_value=output + ".log")):
                final_entries = tp.run_three_pass(client, "fixture", source, params, 30, output_path=output)

            loaded_done = load_generation_delta_checkpoint(cp_path)
            snap_done, _ = get_generation_checkpoint_snapshot(cp_path)
            self.assertEqual(loaded_done, snap_done)
            self.assertEqual(vocab.STEP1_READING_CURRENT, loaded_done.get("step1_reading"))

            # Zero marker leakage into segmented/named/annotated rows, final script JSON, or manifest.
            for bucket in (loaded_done["segmented"], loaded_done["named"], loaded_done["annotated"], final_entries):
                for entry in bucket:
                    self.assertNotIn("step1_reading", entry)
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text(encoding="utf-8"))
            self.assertNotIn("step1_reading", manifest)
            self.assertTrue(final_entries)
            self.assertNotIn("step1_reading", json.dumps(final_entries))

    def test_marked_checkpoint_strictly_refuses_hand_edited_older_readings_without_fallback_loops(self):
        cases = [
            ("quotes", [JOINED], [NEW_SPLIT], [OLD_SPLIT], ["quote_presegmented"]),
            ("quotes", [DAMAGED], [DAMAGED_NEW], [DAMAGED_OLD], ["quote_forced"]),
            ("quotes", [CUE], [UNNAMED], [NAMED], ["quote_presegmented"]),
            ("auto", [JOINED], [NEW_SPLIT], [OLD_SPLIT], ["clean"]),
            ("lexical", [DAMAGED], [DAMAGED_NEW], [DAMAGED_OLD], ["clean"]),
            ("llm", [CUE], [UNNAMED], [NAMED], ["clean"]),
        ]
        for mode, chunks, current_parts, edited_old_parts, labels in cases:
            params = _get_params(mode)
            policy = tp.get_segment_auto_quote_policy(params)
            expected = tp.get_step1_quote_resolutions(chunks, params)
            current_rows = _get_rows(current_parts)
            edited_rows = _get_rows(edited_old_parts)
            counts = [len(part) for part in current_parts]
            edited_counts = [len(part) for part in edited_old_parts]
            with self.subTest(mode=mode, chunk=chunks[0][:24]):
                # Pre-marker legacy checkpoint (step1_reading=None) still accepts older-build rows.
                self.assertTrue(prefix.is_completed_prefix_matching(
                    edited_rows, chunks, 1, auto_quote_roles=policy, segment_controls=params,
                    quote_resolutions=expected, resolutions=labels, segment_chunk_counts=edited_counts,
                ))
                # Marked current save is accepted cleanly with only 1 reading pass.
                with mock.patch.object(prefix, "iter_chunk_quote_analyses",
                                       wraps=prefix.iter_chunk_quote_analyses) as read_ok:
                    self.assertTrue(prefix.is_completed_prefix_matching(
                        current_rows, chunks, 1, auto_quote_roles=policy, segment_controls=params,
                        quote_resolutions=expected, resolutions=labels, segment_chunk_counts=counts,
                        step1_reading=[vocab.STEP1_READING_CURRENT],
                    ))
                    self.assertEqual(1, read_ok.call_count)
                # Hand-edited marked save disguised as an older reading is strictly refused in 1 pass.
                with (mock.patch.object(prefix, "iter_chunk_quote_analyses",
                                        wraps=prefix.iter_chunk_quote_analyses) as read_bad,
                      mock.patch.object(legacy, "_iter_older_saves",
                                        wraps=legacy._iter_older_saves) as older_saves,
                      mock.patch.object(legacy, "_iter_older_name_choices",
                                        wraps=legacy._iter_older_name_choices) as older_names):
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        edited_rows, chunks, 1, auto_quote_roles=policy, segment_controls=params,
                        quote_resolutions=expected, resolutions=labels, segment_chunk_counts=edited_counts,
                        step1_reading=[vocab.STEP1_READING_CURRENT],
                    ))
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        edited_rows, chunks, 1, auto_quote_roles=policy, segment_controls=params,
                        quote_resolutions=expected, resolutions=labels, segment_chunk_counts=edited_counts,
                        step1_reading=vocab.STEP1_READING_CURRENT,
                    ))
                    older_saves.assert_not_called()
                    older_names.assert_not_called()
                    self.assertEqual(2, read_bad.call_count)
                    for call in read_bad.call_args_list:
                        self.assertFalse(call.kwargs.get("before_paragraph_join", False))
                        self.assertFalse(call.kwargs.get("before_label_doubts", False))
                        self.assertFalse(call.kwargs.get("earlier_reading", False))

    def test_marked_lexical_refuses_pre_4305_asked_her_edit(self):
        chunk = 'She asked her “Ready?” and smiled.'
        params = _get_params("lexical")
        expected = tp.get_step1_quote_resolutions([chunk], params)
        current_rows = [
            {"type": "NARRATOR", "text": "She asked her"},
            {"type": "SPOKEN", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
        ]
        old_rows = [
            {"type": "NARRATOR", "text": "She asked her"},
            {"type": "NARRATOR", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
        ]
        label = [expected[0] or "clean"]
        # Legacy pre-marker accepts pre-#4305 reading.
        self.assertTrue(prefix.is_completed_prefix_matching(
            old_rows, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=label, segment_chunk_counts=[len(old_rows)],
        ))
        # Marked save accepts current rows, refuses hand-edited pre-#4305 rows.
        self.assertTrue(prefix.is_completed_prefix_matching(
            current_rows, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=label, segment_chunk_counts=[len(current_rows)],
            step1_reading=[vocab.STEP1_READING_CURRENT],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            old_rows, [chunk], 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=label, segment_chunk_counts=[len(old_rows)],
            step1_reading=[vocab.STEP1_READING_CURRENT],
        ))
        # Exact matcher itself enforces strict_reading on marked lexical chunks (#4781).
        self.assertFalse(legacy._matches_exact_completed_prefix(
            old_rows, [chunk], 1, auto_quote_roles=False, expected=expected,
            segmentation="lexical", marked_chunks=frozenset({0}),
        ))
        # When an open cut asks the model in lexical mode (expected=[None]), marked chunks must
        # stay on the live gate (_are_asked_chunks_settled) and refuse inverted roles just like legacy.
        open_chunks = ["She asked her “Ready?” and smiled. “Wait", "here,” Mara said."]
        open_expected = tp.get_step1_quote_resolutions(open_chunks, params)
        self.assertEqual([None, None], open_expected)
        open_cur = [*current_rows, {"type": "SPOKEN", "text": "Wait"}]
        open_old = [*old_rows, {"type": "SPOKEN", "text": "Wait"}]
        open_cut_narrated = [*current_rows, {"type": "NARRATOR", "text": "Wait"}]
        open_all_spoken = [{**row, "type": "SPOKEN"} for row in open_cur]
        self.assertTrue(prefix.is_completed_prefix_matching(
            open_cur, open_chunks, 1, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=open_expected, resolutions=["clean"],
            segment_chunk_counts=[len(open_cur)], step1_reading=[vocab.STEP1_READING_CURRENT],
        ))
        for bad_open in (open_old, open_cut_narrated, open_all_spoken):
            self.assertFalse(prefix.is_completed_prefix_matching(
                bad_open, open_chunks, 1, auto_quote_roles=False, segment_controls=params,
                quote_resolutions=open_expected, resolutions=["clean"],
                segment_chunk_counts=[len(bad_open)], step1_reading=[vocab.STEP1_READING_CURRENT],
            ))
        # Direct model_system=True lexical exact-row check must also refuse pre-#4305 roles under v1.
        params_sys = LLMGenParams(max_tokens=2000, segmentation="lexical", model_system=True)
        sys_chunk = "[Quest Updated]\n\nReady? She asked her “Ready?” and smiled."
        sys_expected = tp.get_step1_quote_resolutions([sys_chunk], params_sys)
        sys_old = [
            {"type": "SYSTEM", "text": "[Quest Updated]"},
            {"type": "NARRATOR", "text": "Ready? She asked her"},
            {"type": "NARRATOR", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
        ]
        sys_cur = [
            {"type": "SYSTEM", "text": "[Quest Updated]"},
            {"type": "NARRATOR", "text": "Ready? She asked her"},
            {"type": "SPOKEN", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
        ]
        self.assertTrue(prefix.is_completed_prefix_matching(
            sys_cur, [sys_chunk], 1, auto_quote_roles=False, model_system=True, segment_controls=params_sys,
            quote_resolutions=sys_expected, resolutions=["clean"],
            segment_chunk_counts=[len(sys_cur)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            sys_old, [sys_chunk], 1, auto_quote_roles=False, model_system=True, segment_controls=params_sys,
            quote_resolutions=sys_expected, resolutions=["clean"],
            segment_chunk_counts=[len(sys_old)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        self.assertFalse(legacy._matches_exact_completed_prefix(
            sys_old, [sys_chunk], 1, auto_quote_roles=False, model_system=True, expected=sys_expected,
            segmentation="lexical", marked_chunks=frozenset({0}),
        ))
        # Non-exact model-resolved lexical edit also fails closed under strict_reading.
        non_exact_old_rows = [
            {"type": "NARRATOR", "text": "She asked her"},
            {"type": "NARRATOR", "text": "Ready"},
            {"type": "NARRATOR", "text": "and smiled."},
        ]
        self.assertTrue(legacy._matches_accepted_segment_chunk(
            non_exact_old_rows, chunk, next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", marks=None)),
            quote_settled=False, segmentation="lexical", strict_reading=False,
        ))
        self.assertFalse(legacy._matches_accepted_segment_chunk(
            non_exact_old_rows, chunk, next(system_quotes.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", marks=None)),
            quote_settled=False, segmentation="lexical", strict_reading=True,
        ))

    def test_mixed_legacy_and_marked_chunks_accept_legacy_prefix_and_enforce_strict_new_chunk(self):
        chunks = [DAMAGED, CUE]
        params = _get_params("quotes")
        expected = tp.get_step1_quote_resolutions(chunks, params)
        labels = ["quote_forced", "quote_presegmented"]
        # Chunk 0 is legacy (None, old split), chunk 1 is marked ("v1", current split).
        valid_mixed = _get_rows([DAMAGED_OLD, UNNAMED])
        self.assertTrue(prefix.is_completed_prefix_matching(
            valid_mixed, chunks, 2, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=labels,
            segment_chunk_counts=[len(DAMAGED_OLD), len(UNNAMED)],
            step1_reading=[None, vocab.STEP1_READING_CURRENT],
        ))
        # Hand-editing marked chunk 1 back to old NAMED split must be refused even beside legacy chunk 0.
        bad_marked_chunk = _get_rows([DAMAGED_OLD, NAMED])
        self.assertFalse(prefix.is_completed_prefix_matching(
            bad_marked_chunk, chunks, 2, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=labels,
            segment_chunk_counts=[len(DAMAGED_OLD), len(NAMED)],
            step1_reading=[None, vocab.STEP1_READING_CURRENT],
        ))
        # Glued guillemet pause rewrite must protect marked chunks inside mixed [None, "v1"] saves.
        glued_chunks = ["Mara checked the pier.", "«…?»— Mara stared at the fog."]
        auto_params = _get_params("auto")
        auto_policy = tp.get_segment_auto_quote_policy(auto_params)
        glued_expected = tp.get_step1_quote_resolutions(glued_chunks, auto_params)
        glued_labels = [glued_expected[0] or "clean", glued_expected[1] or "clean"]
        glued_tampered = [
            {"type": "NARRATOR", "text": glued_chunks[0]},
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara stared at the fog."},
        ]
        self.assertTrue(prefix.is_completed_prefix_matching(
            glued_tampered, glued_chunks, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=glued_expected, resolutions=glued_labels, segment_chunk_counts=[1, 2],
            step1_reading=None,
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            glued_tampered, glued_chunks, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=glued_expected, resolutions=glued_labels, segment_chunk_counts=[1, 2],
            step1_reading=[None, vocab.STEP1_READING_CURRENT],
        ))
        # Uncounted mixed [None, "v1"] saves (resumed pre-#3273 checkpoints) with shared glued
        # pauses in both chunks must still rewrite unmarked chunk 0 while protecting marked chunk 1.
        both_glued = ["«…?»— Mara walked to the pier.", "«…?»— Mara stared at the fog."]
        both_expected = tp.get_step1_quote_resolutions(both_glued, auto_params)
        both_labels = [both_expected[0] or "clean", both_expected[1] or "clean"]
        c0_tampered = [
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara walked to the pier."},
            {"type": "SPOKEN", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara stared at the fog."},
        ]
        c1_tampered = [
            {"type": "SPOKEN", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara walked to the pier."},
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara stared at the fog."},
        ]
        c1_tampered_nonexact_c0 = [
            {"type": "SPOKEN", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara walked to the pier"},
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara stared at the fog."},
        ]
        self.assertTrue(prefix.is_completed_prefix_matching(
            c0_tampered, both_glued, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=both_expected, resolutions=both_labels, segment_chunk_counts=None,
            step1_reading=[None, vocab.STEP1_READING_CURRENT],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            c1_tampered, both_glued, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=both_expected, resolutions=both_labels, segment_chunk_counts=None,
            step1_reading=[None, vocab.STEP1_READING_CURRENT],
        ))
        self.assertIsNone(legacy._get_rows_with_spoken_glued_pauses(
            c1_tampered_nonexact_c0, both_glued, marked_chunks=frozenset({1}), counts=None,
        ))
        # Exact-mark counts also keep unmarked chunk 1 rewritable when marked chunk 0 precedes it (["v1", None]).
        self.assertTrue(prefix.is_completed_prefix_matching(
            c1_tampered, both_glued, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=both_expected, resolutions=both_labels, segment_chunk_counts=None,
            step1_reading=[vocab.STEP1_READING_CURRENT, None],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            c0_tampered, both_glued, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
            quote_resolutions=both_expected, resolutions=both_labels, segment_chunk_counts=None,
            step1_reading=[vocab.STEP1_READING_CURRENT, None],
        ))
        # Opposing exact-mark punctuation drift ("..." <-> "…" and "--" <-> "—") across an uncounted
        # [None, "v1"] boundary must not fool exact-mark counting into rewriting marked chunk 1.
        for pause, c0_src, c0_row, c1_src, c1_row in (
                ("…?", "pier...", "pier…", "fog…", "fog..."),
                ("…", "walked--slowly.", "walked—slowly.", "stared—quietly.", "stared--quietly."),
        ):
            drift_chunks = [
                f"«{pause}»— Mara {c0_src}\n\nHe read the word “Closed” and left.",
                f"«{pause}»— Mara {c1_src}\n\nShe read the word “Open” and stayed.",
            ]
            drift_expected = tp.get_step1_quote_resolutions(drift_chunks, auto_params)
            drift_labels = [drift_expected[0] or "clean", drift_expected[1] or "clean"]
            drift_ok = [
                {"type": "SPOKEN", "text": pause},
                {"type": "NARRATOR", "text": f"— Mara {c0_row}"},
                {"type": "NARRATOR", "text": "He read the word “Closed” and left."},
                {"type": "SPOKEN", "text": pause},
                {"type": "NARRATOR", "text": f"— Mara {c1_row}"},
                {"type": "NARRATOR", "text": "She read the word “Open” and stayed."},
            ]
            drift_c0_legacy = [{**drift_ok[0], "type": "NARRATOR"}, *drift_ok[1:]]
            drift_c1_tampered = [*drift_ok[:3], {**drift_ok[3], "type": "NARRATOR"}, *drift_ok[4:]]
            for chunk_counts in ([3, 3], None):
                self.assertTrue(prefix.is_completed_prefix_matching(
                    drift_ok, drift_chunks, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
                    quote_resolutions=drift_expected, resolutions=drift_labels, segment_chunk_counts=chunk_counts,
                    step1_reading=[None, vocab.STEP1_READING_CURRENT],
                ))
                self.assertTrue(prefix.is_completed_prefix_matching(
                    drift_c0_legacy, drift_chunks, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
                    quote_resolutions=drift_expected, resolutions=drift_labels, segment_chunk_counts=chunk_counts,
                    step1_reading=[None, vocab.STEP1_READING_CURRENT],
                ))
                self.assertFalse(prefix.is_completed_prefix_matching(
                    drift_c1_tampered, drift_chunks, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
                    quote_resolutions=drift_expected, resolutions=drift_labels, segment_chunk_counts=chunk_counts,
                    step1_reading=[None, vocab.STEP1_READING_CURRENT],
                ))
        # Opposing alnum-count drift on uncounted saves fails closed; valid explicit counts still rewrite unmarked chunk 0 only.
        alnum_drift_chunks = ["«…?»— Mara saw the colour.", "«…?»— I saw the color."]
        alnum_drift_rows = [
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— Mara saw the color."},
            {"type": "NARRATOR", "text": "…?"},
            {"type": "NARRATOR", "text": "— I"},
            {"type": "NARRATOR", "text": "saw the colour."},
        ]
        self.assertIsNone(legacy._get_rows_with_spoken_glued_pauses(
            alnum_drift_rows, alnum_drift_chunks, marked_chunks=frozenset({1}), counts=None,
        ))
        explicit_rewritten = legacy._get_rows_with_spoken_glued_pauses(
            alnum_drift_rows, alnum_drift_chunks, marked_chunks=frozenset({1}), counts=[2, 3],
        )
        self.assertIsNotNone(explicit_rewritten)
        self.assertEqual("SPOKEN", explicit_rewritten[0]["type"])
        self.assertEqual("NARRATOR", explicit_rewritten[2]["type"])
        # Invalid explicit counts fail closed as None without raising TypeError.
        for bad_counts in ("2,2", [1, 1], [0, 4], [-1, 5], [True, True], ["2", "2"]):
            self.assertIsNone(legacy._get_rows_with_spoken_glued_pauses(
                c0_tampered, both_glued, marked_chunks=frozenset({1}), counts=bad_counts,
            ))
        # Malformed rows in mixed [None, "v1"] saves fail closed as False instead of raising AttributeError/TypeError.
        for bad_rows in (
                [None, {"type": "NARRATOR", "text": "Two."}],
                [{"type": "NARRATOR", "text": 123}, {"type": "NARRATOR", "text": "— Mara stared at the fog."}],
        ):
            self.assertFalse(prefix.is_completed_prefix_matching(
                bad_rows, both_glued, 2, auto_quote_roles=auto_policy, segment_controls=auto_params,
                quote_resolutions=both_expected, resolutions=both_labels, segment_chunk_counts=None,
                step1_reading=[None, vocab.STEP1_READING_CURRENT],
            ))

    def test_invalid_or_unknown_step1_reading_fails_closed(self):
        base_cp = {
            "stage": "segment",
            "chunks_done": 1,
            "segmented": [{"type": "NARRATOR", "text": "Mara left."}],
            "named": [],
            "annotated": [],
            "resolutions": ["clean"],
            "segment_chunk_counts": [1],
        }
        # Legacy absent key is valid; current marker is valid.
        tp.validate_three_pass_checkpoint(copy.deepcopy(base_cp), 2)
        tp.validate_three_pass_checkpoint({**base_cp, "step1_reading": [vocab.STEP1_READING_CURRENT]}, 2)
        tp.validate_three_pass_checkpoint({**base_cp, "step1_reading": vocab.STEP1_READING_CURRENT}, 2)

        params = _get_params("llm")
        expected = tp.get_step1_quote_resolutions(["Mara left."], params)
        for bad_marker in ("future_v9", "", None, 123, True, {}, ["future_v9"], [""], [1], [True],
                           [vocab.STEP1_READING_CURRENT, vocab.STEP1_READING_CURRENT], []):
            with self.subTest(bad_marker=bad_marker):
                with self.assertRaisesRegex(ValueError, "step1_reading"):
                    tp.validate_three_pass_checkpoint({**base_cp, "step1_reading": bad_marker}, 2)
                if bad_marker is not None:
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        base_cp["segmented"], ["Mara left."], 1, auto_quote_roles=False,
                        segment_controls=params, quote_resolutions=expected, resolutions=["clean"],
                        segment_chunk_counts=[1], step1_reading=bad_marker,
                    ))

        # Diagnostic segment failures require None at each failed chunk slot (scalar "v1" and list ["v1", "v1"] both refused).
        diag_cp = {
            **base_cp,
            "stage": "segment_incomplete",
            "chunks_done": 2,
            "diagnostic_failures": [{"pass": "segment", "chunk": 2, "source": "Second chunk."}],
            "resolutions": ["clean", "fail"],
            "segment_chunk_counts": [1, 0],
        }
        tp.validate_three_pass_checkpoint({**diag_cp, "step1_reading": [vocab.STEP1_READING_CURRENT, None]}, 2)
        for bad_diag_marker in (vocab.STEP1_READING_CURRENT, [vocab.STEP1_READING_CURRENT, vocab.STEP1_READING_CURRENT]):
            with self.subTest(bad_diag_marker=bad_diag_marker):
                with self.assertRaisesRegex(ValueError, "step1_reading failed chunks"):
                    tp.validate_three_pass_checkpoint({**diag_cp, "step1_reading": bad_diag_marker}, 2)

    def test_manual_recovery_stamps_step1_reading_without_api_leakage(self):
        with transactions.ScriptRecoveryTransactionTests().fixture() as (_root, path):
            result = script.apply_manual_recovery(transactions.ScriptRecoveryTransactionTests.entries(), "manual")
            self.assertTrue(result["accepted"])
            self.assertNotIn("step1_reading", result)
            cp = load_generation_delta_checkpoint(Path(script.three_pass_checkpoint_path(path)))
            self.assertEqual(vocab.STEP1_READING_CURRENT, cp.get("step1_reading"))
            manifest = json.loads(Path(script.three_pass_manifest_path(path)).read_text(encoding="utf-8"))
            self.assertNotIn("step1_reading", manifest)

    def test_manual_recovery_on_older_auto_policy_omits_null_step1_reading_and_stays_valid(self):
        chunk2_text = (
            'Mara read the word “Closed” aloud. “Come in,” she said. '
            + 'She stepped through the doorway and listened. ' * 5
        )
        harness = _Step1CancelHarness(
            CHUNK2 + "\n\n" + chunk2_text,
            config_overrides={
                "three_pass_segmentation": "auto",
                "three_pass_quoted_must_be_spoken": True,
                "three_pass_unquoted_must_be_narrator": True,
            },
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        receipt, cp, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        prepared, verified = recovery_admission._get_verified_recovery_source(state, receipt)
        admitted = [r["text"] for r in recovery_admission._get_admitted_chunk_records(prepared, verified["spec"])]
        cp_path = Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH))
        man_path = Path(script.three_pass_manifest_path(script.SCRIPT_PATH))
        cp_failed = copy.deepcopy(cp)
        cp_failed.pop("step1_reading", None)
        cp_failed["stage"] = "segment_failed"
        cp_failed["failed"] = {
            "pass": "segment",
            "chunk": 2,
            "chunks_total": len(admitted),
            "source": admitted[1],
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "auto_quote_roles": True,
            "failure_codes": ["api_error"],
            "reason": "test failure",
            "attempts": [{"attempt": 1, "outcome": "error", "error_category": "api_error"}],
        }
        cp_failed["resolutions"] = list(cp_failed.get("resolutions") or ["clean"]) + ["fail"]
        cp_path.write_text(json.dumps(cp_failed), encoding="utf-8")
        man_path.write_text(json.dumps({
            "run_id": receipt["run_id"],
            "run_spec_sha256": receipt["sha256"],
            "fingerprint": receipt["fingerprint"],
            "status": "failed",
            "failed_pass": "segment",
            "failed_chunk": 2,
            "progress": {
                "chunks_total": len(admitted),
                "chunks_attempted": 1,
                "chunks_completed": 1,
                "segmented_entries": len(cp_failed["segmented"]),
                "attributed_entries": 0,
                "instructed_entries": 0,
            },
            "chunks": [
                {"chunk": 1, "resolution": cp_failed["resolutions"][0]},
                {"chunk": 2, "resolution": "fail"},
            ],
        }), encoding="utf-8")
        manual_entries = [
            {"type": "NARRATOR", "text": 'Mara read the word “Closed” aloud.'},
            {"type": "SPOKEN", "text": "Come in,"},
            {"type": "NARRATOR", "text": admitted[1].split("“Come in,”", 1)[1].strip()},
        ]
        real_get_controls = recovery_admission.get_spec_segment_controls

        def older_controls(spec):
            controls = dict(real_get_controls(spec))
            controls["auto_quote_roles"] = "grounded_v1"
            return controls

        with mock.patch.object(recovery_admission, "get_spec_segment_controls", side_effect=older_controls):
            result = script.apply_manual_recovery(manual_entries, "manual")
            self.assertTrue(result["accepted"])
            saved = load_generation_delta_checkpoint(cp_path)
            self.assertNotIn("step1_reading", saved)
            tp.validate_three_pass_checkpoint(saved, len(admitted))
            follow_up = script.ensure_script_recovery_response(include_detail=True)
            self.assertTrue(follow_up["recoverable"])

    def test_marked_auto_checkpoint_accepts_retained_cut_crossing_quotes_and_refuses_tampered_pause(self):
        chunks = [
            "Mira waited by the harbor wall. «...",
            "—»‘?…’ Dana crossed the wet cobbles. Then “Wait",
            "here!” he said. The lantern swung above the pier.",
            "The tide turned toward the outer rocks.",
        ]
        good = [
            [{"type": "NARRATOR", "text": "Mira waited by the harbor wall."}, {"type": "SPOKEN", "text": "«..."}],
            [
                {"type": "SPOKEN", "text": "—»"},
                {"type": "SPOKEN", "text": "‘?…’"},
                {"type": "NARRATOR", "text": "Dana crossed the wet cobbles."},
                {"type": "NARRATOR", "text": "Then"},
                {"type": "SPOKEN", "text": "“Wait"},
            ],
            [
                {"type": "SPOKEN", "text": "here!”"},
                {"type": "NARRATOR", "text": "he said. The lantern swung above the pier."},
            ],
        ]
        bad = [
            good[0],
            [
                {"type": "SPOKEN", "text": "—»"},
                {"type": "NARRATOR", "text": "‘?…’"},
                {"type": "NARRATOR", "text": "Dana crossed the wet cobbles."},
                {"type": "NARRATOR", "text": "Then"},
                {"type": "SPOKEN", "text": "“Wait"},
            ],
            good[2],
        ]
        params = _get_params("auto")
        expected = tp.get_step1_quote_resolutions(chunks, params)
        resolutions = ["clean", "clean", "clean"]
        for model_system in (False, True):
            for counts in ([len(batch) for batch in good], None):
                with self.subTest(model_system=model_system, counted=counts is not None):
                    self.assertTrue(prefix.is_completed_prefix_matching(
                        sum(good, []), chunks, 3, auto_quote_roles=True, model_system=model_system,
                        segment_controls=params, quote_resolutions=expected, resolutions=resolutions,
                        segment_chunk_counts=counts, step1_reading=vocab.STEP1_READING_CURRENT,
                    ))
                    self.assertFalse(prefix.is_completed_prefix_matching(
                        sum(bad, []), chunks, 3, auto_quote_roles=True, model_system=model_system,
                        segment_controls=params, quote_resolutions=expected, resolutions=resolutions,
                        segment_chunk_counts=counts, step1_reading=vocab.STEP1_READING_CURRENT,
                    ))

    def test_marked_auto_checkpoint_refuses_pre_2735_unbalanced_edit_while_legacy_resumes(self):
        chunk = (
            '“We walked for days.\n\n“Then we stopped,” Tom said.\n\n'
            'He was known as “the Butcher” in the north. “Run,” Mara said.'
        )
        analysis = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=True)
        self.assertTrue(analysis.get("auto_quote_strict_unbalanced"))
        old_rows = [
            {"type": "SPOKEN", "text": "We walked for days."},
            {"type": "SPOKEN", "text": "Then we stopped,"},
            {"type": "NARRATOR", "text": "Tom said.\n\nHe was known as"},
            {"type": "SPOKEN", "text": "the Butcher"},
            {"type": "NARRATOR", "text": "in the north."},
            {"type": "SPOKEN", "text": "Run,"},
            {"type": "NARRATOR", "text": "Mara said."},
        ]
        current_rows = [
            {"type": "SPOKEN", "text": "We walked for days.\n\nThen we stopped,"},
            {"type": "NARRATOR", "text": "Tom said.\n\nHe was known as “the Butcher” in the north."},
            {"type": "SPOKEN", "text": "Run,"},
            {"type": "NARRATOR", "text": "Mara said."},
        ]
        params = _get_params("auto")
        expected = tp.get_step1_quote_resolutions([chunk], params)
        # Pre-marker legacy checkpoint still accepts the pre-#2735 split.
        self.assertTrue(prefix.is_completed_prefix_matching(
            old_rows, [chunk], 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=expected, resolutions=["quote_presegmented"],
            segment_chunk_counts=[len(old_rows)],
        ))
        # Marked v1 checkpoint accepts current rows and strictly refuses pre-#2735 rows.
        for marker in (vocab.STEP1_READING_CURRENT, [vocab.STEP1_READING_CURRENT]):
            with self.subTest(marker=marker):
                self.assertTrue(prefix.is_completed_prefix_matching(
                    current_rows, [chunk], 1, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=expected, resolutions=["clean"],
                    segment_chunk_counts=[len(current_rows)], step1_reading=marker,
                ))
                self.assertFalse(prefix.is_completed_prefix_matching(
                    old_rows, [chunk], 1, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=expected, resolutions=["quote_presegmented"],
                    segment_chunk_counts=[len(old_rows)], step1_reading=marker,
                ))
        # Unbalanced chunk with a single-quoted pause enters _get_exact_chunk_end -> _get_original_chunk_end;
        # marked v1 must still refuse pre-#2735 spanless rows while pre-marker legacy resumes.
        pause_chunk = f"{chunk} ‘...’"
        pause_expected = tp.get_step1_quote_resolutions([pause_chunk], params)
        pause_old = [*old_rows, {"type": "SPOKEN", "text": "‘...’"}]
        pause_cur = [*current_rows, {"type": "SPOKEN", "text": "‘...’"}]
        self.assertTrue(prefix.is_completed_prefix_matching(
            pause_old, [pause_chunk], 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=pause_expected, resolutions=["clean"],
            segment_chunk_counts=[len(pause_old)],
        ))
        for marker in (vocab.STEP1_READING_CURRENT, [vocab.STEP1_READING_CURRENT]):
            with self.subTest(pause_marker=marker):
                self.assertTrue(prefix.is_completed_prefix_matching(
                    pause_cur, [pause_chunk], 1, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=pause_expected, resolutions=["clean"],
                    segment_chunk_counts=[len(pause_cur)], step1_reading=marker,
                ))
                self.assertFalse(prefix.is_completed_prefix_matching(
                    pause_old, [pause_chunk], 1, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=pause_expected, resolutions=["clean"],
                    segment_chunk_counts=[len(pause_old)], step1_reading=marker,
                ))
        # Exact-row plausibility under marked v1 drops pre-#3273 uncounted opener exemptions
        # and pre-#3938 repeated-text exemptions while keeping legacy checkpoints resumable.
        guil_chunks = ["She asked her «Ready?» and smiled. «Wait", "here,» Mara said."]
        guil_expected = tp.get_step1_quote_resolutions(guil_chunks, params)
        guil_bad = [
            {"type": "NARRATOR", "text": "She asked her"},
            {"type": "NARRATOR", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
            {"type": "SPOKEN", "text": "Wait"},
        ]
        self.assertTrue(prefix.is_completed_prefix_matching(
            guil_bad, guil_chunks, 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=guil_expected, resolutions=["clean"],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            guil_bad, guil_chunks, 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=guil_expected, resolutions=["clean"],
            step1_reading=vocab.STEP1_READING_CURRENT,
        ))
        repeat_chunks = ["Ready? She asked her “Ready?” and smiled. “Wait", "here,” Mara said."]
        repeat_expected = tp.get_step1_quote_resolutions(repeat_chunks, params)
        repeat_bad = [
            {"type": "NARRATOR", "text": "Ready? She asked her"},
            {"type": "NARRATOR", "text": "Ready?"},
            {"type": "NARRATOR", "text": "and smiled."},
            {"type": "SPOKEN", "text": "Wait"},
        ]
        self.assertTrue(prefix.is_completed_prefix_matching(
            repeat_bad, repeat_chunks, 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=repeat_expected, resolutions=["clean"],
            segment_chunk_counts=[len(repeat_bad)],
        ))
        self.assertFalse(prefix.is_completed_prefix_matching(
            repeat_bad, repeat_chunks, 1, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=repeat_expected, resolutions=["clean"],
            segment_chunk_counts=[len(repeat_bad)], step1_reading=vocab.STEP1_READING_CURRENT,
        ))


class MemoizationAndRecoveryLockTests(unittest.TestCase):
    """#4784: Memoize per-chunk analyses inside prefix check; release book lock during read-only recovery."""

    def test_is_completed_prefix_matching_shares_memoized_analyses_across_compact_and_prefix_checks(self):
        chunks = [
            "Mara checked the lantern on the pier.",
            "“Go home,” Tomas said quietly.",
            "The river rose above the stone bridge.",
        ]
        params = LLMGenParams(
            max_tokens=2000, segmentation="llm", pass1_format="compact", structured_output="off",
        )
        rows = [
            {"type": "NARRATOR", "text": chunks[0]},
            {"type": "SPOKEN", "text": "Go home,"},
            {"type": "NARRATOR", "text": "Tomas said quietly."},
            {"type": "NARRATOR", "text": chunks[2]},
        ]
        counts = [1, 2, 1]
        resolutions = ["compact", "compact", "compact"]
        expected = tp.get_step1_quote_resolutions(chunks, params)

        with mock.patch.object(legacy, "iter_chunk_quote_analyses",
                               wraps=legacy.iter_chunk_quote_analyses) as read_calls:
            self.assertTrue(prefix.is_completed_prefix_matching(
                rows, chunks, 3, auto_quote_roles=False, segment_controls=params,
                quote_resolutions=expected, resolutions=resolutions,
                segment_chunk_counts=counts,
            ))
            # Both has_impossible_compact_rows and prefix checks need (auto_quote_roles=False, default policy):
            # memoization must compute that stream only once.
            self.assertEqual(1, read_calls.call_count)

    def test_compact_prefix_memoization_does_not_poison_saved_single_quote_roles(self):
        c0 = "Mara checked the door."
        c1 = "'Go now,' said Mara.\n\n“It is 6” wide Ma said."
        params = LLMGenParams(
            max_tokens=2000, segmentation="llm", pass1_format="compact", structured_output="off",
        )
        rows = [
            {"type": "NARRATOR", "text": c0},
            {"type": "SPOKEN", "text": "Go now"},
            {"type": "NARRATOR", "text": "said Mara."},
            {"type": "SPOKEN", "text": "It is 6"},
            {"type": "NARRATOR", "text": "wide Ma said."},
        ]
        expected = tp.get_step1_quote_resolutions([c0, c1], params)
        self.assertTrue(prefix.is_completed_prefix_matching(
            rows, [c0, c1], 2, auto_quote_roles=False, segment_controls=params,
            quote_resolutions=expected, resolutions=["compact", "clean"],
            segment_chunk_counts=[1, 4],
        ))

    def test_equivalent_reading_policy_options_share_single_memo_entry(self):
        chunks = [CUE, "Mara left."]
        params = _get_params("quotes")
        expected = tp.get_step1_quote_resolutions(chunks, params)
        rows = _get_rows([NAMED, ("-Mara left.",)])
        counts = [len(NAMED), 1]
        resolutions = ["quote_forced", "quote_forced"]
        # Wrap underlying iter_chunk_quote_analyses and verify no duplicate canonical policies are created.
        seen_policies = []
        real_iter = system_quotes.iter_chunk_quote_analyses

        def spy(*args, **kwargs):
            seen_policies.append((
                kwargs.get("auto_quote_roles"),
                vocab.normalize_iter_reading_policy(
                    reading_policy=kwargs.get("reading_policy"),
                    earlier_reading=kwargs.get("earlier_reading", False),
                    before_paragraph_join=kwargs.get("before_paragraph_join", False),
                    before_label_doubts=kwargs.get("before_label_doubts", False),
                ),
            ))
            return real_iter(*args, **kwargs)

        with (mock.patch.object(legacy, "iter_chunk_quote_analyses", side_effect=spy),
              mock.patch.object(system_quotes, "iter_chunk_quote_analyses", side_effect=spy)):
            self.assertTrue(prefix.is_completed_prefix_matching(
                rows, chunks, 2, auto_quote_roles=False, segment_controls=params,
                quote_resolutions=expected, resolutions=resolutions,
                segment_chunk_counts=counts,
            ))
        self.assertEqual(len(seen_policies), len(set(seen_policies)), seen_policies)

    def test_recovery_get_does_not_hold_book_lock_across_slow_verification(self):
        harness = _Step1CancelHarness(
            CHUNK1_QUOTED + "\n\n" + CHUNK2,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        _receipt, checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])

        entered = threading.Event()
        release = threading.Event()
        real_matches = recovery_admission._completed_prefix_matches

        def slow_matches(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise AssertionError("slow verification was not released")
            return real_matches(*args, **kwargs)

        api = FastAPI()
        api.include_router(script.router)

        with (TestClient(api) as client,
              patch_family(SCRIPT_ROUTER_FAMILY, "_completed_prefix_matches", side_effect=slow_matches),
              concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool):
            future = pool.submit(client.get, "/api/generate_script/recovery?include_detail=true")
            try:
                self.assertTrue(entered.wait(5), "recovery verification did not start")
                # While slow verification is in progress, ensure_book_state(timeout=0) MUST succeed!
                with books.ensure_book_state(str(harness.root), timeout=0):
                    pass
            finally:
                release.set()
            response = future.result(timeout=5)

        self.assertEqual(200, response.status_code)
        payload = response.json()
        self.assertTrue(payload["recoverable"])
        self.assertNotIn("step1_reading", payload)
        self.assertNotIn("step1_reading", payload.get("detail") or {})

    def test_recovery_get_caches_unchanged_reads_and_recomputes_when_checkpoint_or_source_changes(self):
        harness = _Step1CancelHarness(
            CHUNK1_QUOTED + "\n\n" + CHUNK2,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        _receipt, _checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        cp_path = Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH))
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        source_path = Path(state["input_file_path"])

        recovery_admission.clear_recovery_read_cache()
        with (mock.patch.object(prefix, "iter_chunk_quote_analyses",
                                wraps=prefix.iter_chunk_quote_analyses) as iter_spy,
              mock.patch.object(three_pass_run_spec, "canonical_spec",
                                wraps=three_pass_run_spec.canonical_spec) as spec_spy):
            first = script.ensure_script_recovery_response(include_detail=True)
            first_iter_calls = iter_spy.call_count
            first_spec_calls = spec_spy.call_count
            second = script.ensure_script_recovery_response(include_detail=True)
            self.assertEqual(first, second)
            self.assertTrue(first["recoverable"])
            self.assertGreaterEqual(first_iter_calls, 1)
            self.assertEqual(1, first_spec_calls)
            self.assertEqual(first_iter_calls, iter_spy.call_count)
            self.assertEqual(first_spec_calls, spec_spy.call_count)

            # Mutating checkpoint must miss the cache and recompute fresh!
            loaded_cp = load_generation_delta_checkpoint(cp_path)
            damaged = copy.deepcopy(loaded_cp)
            damaged["segmented"] = [
                {**row, "type": "NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN"}
                for row in damaged["segmented"]
            ]
            cp_path.write_text(json.dumps(damaged), encoding="utf-8")
            with self.assertRaises(HTTPException) as cp_err:
                script.ensure_script_recovery_response(include_detail=True)
            self.assertEqual(409, cp_err.exception.status_code)
            self.assertGreater(iter_spy.call_count, first_iter_calls)
            self.assertEqual(2, spec_spy.call_count)

            # Restoring checkpoint and mutating source must miss cache and refuse immediately.
            cp_path.write_text(json.dumps(loaded_cp), encoding="utf-8")
            original_source = source_path.read_text(encoding="utf-8")
            source_path.write_text(original_source + "\nExtra tampered line.", encoding="utf-8")
            with self.assertRaises(HTTPException) as src_err:
                script.ensure_script_recovery_response(include_detail=True)
            self.assertEqual(409, src_err.exception.status_code)

            # Restoring source and replacing checkpoint with a symlink must refuse cleanly.
            source_path.write_text(original_source, encoding="utf-8")
            decoy = harness.root / "decoy_checkpoint.json"
            decoy.write_text(json.dumps(loaded_cp), encoding="utf-8")
            cp_path.unlink()
            try:
                cp_path.symlink_to(decoy)
                ctx = contextlib.nullcontext()
            except OSError:
                cp_path.write_text(json.dumps(loaded_cp), encoding="utf-8")
                ctx = mock.patch("project_scope_files.is_plain_path", return_value=False)
            with ctx, self.assertRaises(HTTPException) as link_err:
                script.ensure_script_recovery_response(include_detail=True)
            self.assertEqual(409, link_err.exception.status_code)

    def test_recovery_get_refuses_symlink_run_cast_when_no_cast_was_admitted(self):
        harness = _Step1CancelHarness(
            CHUNK1_QUOTED + "\n\n" + CHUNK2,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        receipt, cp, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        prepared, verified = recovery_admission._get_verified_recovery_source(state, receipt)
        admitted = [r["text"] for r in recovery_admission._get_admitted_chunk_records(prepared, verified["spec"])]
        cp_path = Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH))
        man_path = Path(script.three_pass_manifest_path(script.SCRIPT_PATH))
        cp_failed = copy.deepcopy(cp)
        cp_failed["stage"] = "segment_failed"
        cp_failed["failed"] = {
            "pass": "segment",
            "chunk": 2,
            "chunks_total": len(admitted),
            "source": admitted[1],
            "quoted_must_be_spoken": False,
            "unquoted_must_be_narrator": True,
            "failure_codes": ["api_error"],
            "reason": "test",
            "attempts": [{"attempt": 1, "outcome": "error", "error_category": "api_error"}],
        }
        cp_failed["resolutions"] = list(cp_failed.get("resolutions") or ["clean"]) + ["fail"]
        cp_path.write_text(json.dumps(cp_failed), encoding="utf-8")
        man_path.write_text(json.dumps({
            "run_id": receipt["run_id"],
            "run_spec_sha256": receipt["sha256"],
            "fingerprint": receipt["fingerprint"],
            "status": "failed",
            "failed_pass": "segment",
            "failed_chunk": 2,
            "progress": {
                "chunks_total": len(admitted),
                "chunks_attempted": 1,
                "chunks_completed": 1,
                "segmented_entries": len(cp_failed["segmented"]),
                "attributed_entries": 0,
                "instructed_entries": 0,
            },
            "chunks": [
                {"chunk": 1, "resolution": cp_failed["resolutions"][0]},
                {"chunk": 2, "resolution": "fail"},
            ],
        }), encoding="utf-8")
        decoy = harness.root / "decoy_cast.json"
        decoy.write_text('{"characters": [{"name": "Mara"}]}', encoding="utf-8")
        cast_path = Path(recovery_admission.get_run_cast_path())
        try:
            cast_path.symlink_to(decoy)
            ctx = contextlib.nullcontext()
        except OSError:
            cast_path.write_text('{"characters": [{"name": "Mara"}]}', encoding="utf-8")
            ctx = mock.patch("project_scope_files.is_plain_path", return_value=False)
        recovery_admission.clear_recovery_read_cache()
        with ctx, self.assertRaises(HTTPException) as cast_err:
            script.ensure_script_recovery_response(include_detail=True)
        self.assertEqual(409, cast_err.exception.status_code)


class ExplicitReadingPolicyOptionsTests(unittest.TestCase):
    """#4785: Immutable `QuoteReadingPolicy`, zero ContextVar/str-subclass markers, isolated cache keys."""

    def test_no_ambient_contextvar_or_str_subclass_reading_markers_remain(self):
        self.assertFalse(hasattr(quote_regions, "_applies_older_reading"))
        self.assertFalse(hasattr(quote_regions, "apply_older_quote_reading"))
        self.assertFalse(hasattr(quote_regions, "is_older_quote_reading_applied"))
        self.assertFalse(hasattr(prefix, "apply_older_quote_reading"))
        self.assertFalse(hasattr(system_quotes, "is_older_quote_reading_applied"))
        self.assertFalse(hasattr(lara_auto_quote_spans, "EarlierText"))
        self.assertFalse(hasattr(single_spans, "EarlierText"))
        self.assertFalse(hasattr(quote_regions, "EarlierText"))
        self.assertFalse(hasattr(system_quotes, "EarlierText"))

        # QuoteReadingPolicy is immutable and hashable.
        policy = vocab.QuoteReadingPolicy(before_paragraph_join=True)
        self.assertEqual(hash(policy), hash(vocab.QuoteReadingPolicy(before_paragraph_join=True)))
        self.assertEqual({policy: "ok"}[vocab.QuoteReadingPolicy(before_paragraph_join=True)], "ok")
        with self.assertRaises(AttributeError):
            policy.before_paragraph_join = False  # type: ignore[misc]

    def test_explicit_reading_policy_threads_through_readers_and_gate(self):
        chunk = f"{JOINED}\n\n{DAMAGED}"
        old_policy = vocab.QuoteReadingPolicy(before_paragraph_join=True, before_settled_marks=True)
        unsettled_policy = vocab.QuoteReadingPolicy(before_settled_marks=True)
        current_policy = vocab.DEFAULT_QUOTE_READING_POLICY

        now = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", reading_policy=current_policy))
        unsettled = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", reading_policy=unsettled_policy))
        oldest = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", reading_policy=old_policy))

        self.assertTrue(now.get("reads_settled_marks"))
        self.assertTrue(now.get("joined_single_quote_paragraphs"))
        self.assertFalse(unsettled.get("reads_settled_marks"))
        self.assertTrue(unsettled.get("joined_single_quote_paragraphs"))
        self.assertFalse(oldest.get("reads_settled_marks"))
        self.assertFalse(oldest.get("joined_single_quote_paragraphs"))

        # Explicit policy flows into _iter_reply_readings / _quote_region_findings without any ContextVar.
        reply_rows = _get_rows([DAMAGED_NEW])
        settled_paste = list(region_match._iter_reply_readings(
            DAMAGED, reply_rows, None, reading_policy=current_policy))
        older_paste = list(region_match._iter_reply_readings(
            DAMAGED, reply_rows, None, reading_policy=old_policy))
        self.assertTrue(any(analysis.get("reads_settled_marks") for _, analysis in settled_paste))
        self.assertFalse(any(analysis.get("reads_settled_marks") for _, analysis in older_paste))
        # Explicit reading_policy also governs _iter_reply_readings when analysis is already supplied.
        reply_text = "“Go now.”\n\n‘Stay,’ she said."
        reply_entries = [
            {"type": "SPOKEN", "text": "Go now."},
            {"type": "SPOKEN", "text": "Stay,"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        reply_analysis = next(pq.iter_chunk_quote_analyses([reply_text], auto_quote_roles=False, style=""))
        self.assertTrue(list(region_match._iter_reply_readings(
            reply_text, reply_entries, reply_analysis, reading_policy=current_policy)))
        self.assertEqual([], list(region_match._iter_reply_readings(
            reply_text, reply_entries, reply_analysis, reading_policy=unsettled_policy)))

        # Explicit reading_policy flows through validate_segment_quality and validate_segment_for_controls even when quote_analysis is None.
        named_rows = _get_rows([NAMED])
        old_label_policy = vocab.QuoteReadingPolicy(before_label_doubts=True)
        self.assertFalse(pq.validate_segment_quality(
            CUE, named_rows, quote_analysis=None, reading_policy=current_policy)["passed"])
        self.assertTrue(pq.validate_segment_quality(
            CUE, named_rows, quote_analysis=None, reading_policy=old_label_policy)["passed"])
        self.assertTrue(prefix.validate_segment_for_controls(
            CUE, named_rows, quote_analysis=None, reading_policy=old_label_policy)["passed"])

    def test_narrated_term_dash_index_cache_isolates_different_reading_policies(self):
        # Credit line beside a quoted term: current policy treats the credit as a credit line
        # (`has_turn=False`, including the credit's quote/dash marks), while
        # `before_settled_marks=True` treats it as an older dash turn (`has_turn=True`, fewer marks).
        chunk = "The word “closed” hung there.\n\n— Excerpt from “War and Peace”."
        default_policy = vocab.DEFAULT_QUOTE_READING_POLICY
        older_policy = vocab.QuoteReadingPolicy(before_settled_marks=True)

        region_match._get_narrated_term_dash_index.cache_clear()
        first = region_match._get_narrated_term_dash_index(chunk, default_policy)
        self.assertIsNotNone(first)
        self.assertFalse(first[2].has_turn)
        self.assertEqual(1, region_match._get_narrated_term_dash_index.cache_info().misses)

        second = region_match._get_narrated_term_dash_index(chunk, older_policy)
        self.assertIsNotNone(second)
        self.assertTrue(second[2].has_turn)
        self.assertNotEqual(first, second)
        self.assertGreater(len(first[2].marks), len(second[2].marks))
        self.assertEqual(2, region_match._get_narrated_term_dash_index.cache_info().misses)

        # Re-querying default_policy hits its own cache entry cleanly (no poisoning from older_policy).
        third = region_match._get_narrated_term_dash_index(chunk, default_policy)
        self.assertEqual(first, third)
        self.assertEqual(2, region_match._get_narrated_term_dash_index.cache_info().misses)
        self.assertEqual(1, region_match._get_narrated_term_dash_index.cache_info().hits)

        # Public helper honors reading_policy too.
        credit_row = "— Excerpt from “War and Peace”."
        self.assertTrue(region_match.is_narrated_term_beside_dash_row(chunk, credit_row, reading_policy=default_policy))
        self.assertFalse(region_match.is_narrated_term_beside_dash_row(chunk, credit_row, reading_policy=older_policy))


if __name__ == "__main__":
    unittest.main()
